"""Model training, chronological benchmarking, calibration, and artifact persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data.historical_loader import load_historical_matches
from src.features.feature_builder import FEATURE_COLUMNS, build_training_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


def _multiclass_brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute multi-class Brier score across {H, D, A}."""
    one_hot = np.zeros_like(y_prob)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((y_prob - one_hot) ** 2, axis=1)))


def _most_likely_score(lam_h: float, lam_a: float, max_goals: int = 6) -> tuple[int, int]:
    """Return (home_goals, away_goals) with highest joint Poisson probability."""
    lam_h = max(0.05, float(lam_h))
    lam_a = max(0.05, float(lam_a))
    best_p = -1.0
    best_score = (1, 1)
    h_probs = [poisson.pmf(i, lam_h) for i in range(max_goals + 1)]
    a_probs = [poisson.pmf(j, lam_a) for j in range(max_goals + 1)]
    for i, ph in enumerate(h_probs):
        for j, pa in enumerate(a_probs):
            p = ph * pa
            if p > best_p:
                best_p = p
                best_score = (i, j)
    return best_score


def train_and_evaluate(force_refresh: bool = False) -> dict[str, Any]:
    """Run full training, chronological model comparison, and save best models."""
    matches_df = load_historical_matches(num_seasons=6, include_live_completed=True, force_refresh=force_refresh)
    if len(matches_df) < 100:
        raise RuntimeError(f"Insufficient historical matches ({len(matches_df)}) to train models.")

    dataset = build_training_dataset(matches_df)
    # Drop initial 30 warm-up matches so rolling form & Elo stabilize
    dataset = dataset.iloc[30:].reset_index(drop=True)

    X = dataset[FEATURE_COLUMNS].astype(float)
    y_cls = dataset["target_result"].astype(int).to_numpy()
    y_hg = dataset["home_goals"].astype(float).to_numpy()
    y_ag = dataset["away_goals"].astype(float).to_numpy()

    n = len(dataset)
    split_idx = int(n * 0.80)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_cls_train, y_cls_test = y_cls[:split_idx], y_cls[split_idx:]
    y_hg_train, y_hg_test = y_hg[:split_idx], y_hg[split_idx:]
    y_ag_train, y_ag_test = y_ag[:split_idx], y_ag[split_idx:]

    # --- 1. Win Probability Model Benchmark ---
    cls_candidates = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=0.5)),
        ]),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=250, max_depth=7, min_samples_leaf=12, random_state=42, n_jobs=-1
        ),
        "XGBClassifier": XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            n_estimators=220,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            random_state=42,
            n_jobs=-1,
        ),
    }

    cls_results: dict[str, dict[str, float]] = {}
    best_cls_name = ""
    best_cls_logloss = float("inf")

    for name, model in cls_candidates.items():
        calibrated = CalibratedClassifierCV(model, method="sigmoid", cv=TimeSeriesSplit(n_splits=3))
        calibrated.fit(X_train, y_cls_train)
        probs = calibrated.predict_proba(X_test)
        preds = np.argmax(probs, axis=1)

        ll = float(log_loss(y_cls_test, probs))
        bs = _multiclass_brier(y_cls_test, probs)
        acc = float(accuracy_score(y_cls_test, preds))
        cls_results[name] = {
            "log_loss": round(ll, 4),
            "brier_score": round(bs, 4),
            "accuracy": round(acc, 4),
        }
        if ll < best_cls_logloss:
            best_cls_logloss = ll
            best_cls_name = name

    # --- 2. Scoreline (Expected Goals) Model Benchmark ---
    reg_candidates = {
        "RidgeRegression": (
            Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=10.0))]),
            Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=10.0))]),
        ),
        "RandomForestRegressor": (
            RandomForestRegressor(n_estimators=250, max_depth=7, min_samples_leaf=12, random_state=42, n_jobs=-1),
            RandomForestRegressor(n_estimators=250, max_depth=7, min_samples_leaf=12, random_state=42, n_jobs=-1),
        ),
        "PoissonHistGradientBoosting": (
            HistGradientBoostingRegressor(
                loss="poisson", max_depth=4, learning_rate=0.04, max_iter=200, min_samples_leaf=20, random_state=42
            ),
            HistGradientBoostingRegressor(
                loss="poisson", max_depth=4, learning_rate=0.04, max_iter=200, min_samples_leaf=20, random_state=42
            ),
        ),
    }

    reg_results: dict[str, dict[str, float]] = {}
    best_reg_name = ""
    best_reg_mae = float("inf")

    for name, (m_h, m_a) in reg_candidates.items():
        m_h.fit(X_train, y_hg_train)
        m_a.fit(X_train, y_ag_train)
        pred_h = np.clip(m_h.predict(X_test), 0.05, 6.0)
        pred_a = np.clip(m_a.predict(X_test), 0.05, 6.0)

        mae_h = float(mean_absolute_error(y_hg_test, pred_h))
        mae_a = float(mean_absolute_error(y_ag_test, pred_a))
        rmse_h = float(np.sqrt(mean_squared_error(y_hg_test, pred_h)))
        rmse_a = float(np.sqrt(mean_squared_error(y_ag_test, pred_a)))
        avg_mae = (mae_h + mae_a) / 2.0

        exact_hits = sum(
            1
            for lh, la, ah, aa in zip(pred_h, pred_a, y_hg_test, y_ag_test)
            if _most_likely_score(lh, la) == (int(ah), int(aa))
        )
        exact_rate = exact_hits / float(len(y_hg_test))

        reg_results[name] = {
            "home_mae": round(mae_h, 4),
            "away_mae": round(mae_a, 4),
            "avg_mae": round(avg_mae, 4),
            "home_rmse": round(rmse_h, 4),
            "away_rmse": round(rmse_a, 4),
            "exact_score_rate": round(exact_rate, 4),
        }
        if avg_mae < best_reg_mae:
            best_reg_mae = avg_mae
            best_reg_name = name

    # --- 3. Refit Winning Models on Full Dataset ---
    final_cls_base = cls_candidates[best_cls_name]
    final_win_model = CalibratedClassifierCV(final_cls_base, method="sigmoid", cv=TimeSeriesSplit(n_splits=3))
    final_win_model.fit(X, y_cls)

    # Fit an uncalibrated reference XGBoost/RF or Logistic for feature importance inspection
    importance_model = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=200,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    importance_model.fit(X, y_cls)
    importances = {
        col: round(float(val), 4)
        for col, val in sorted(
            zip(FEATURE_COLUMNS, importance_model.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    final_hg_model, final_ag_model = reg_candidates[best_reg_name]
    final_hg_model.fit(X, y_hg)
    final_ag_model.fit(X, y_ag)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_win_model, MODELS_DIR / "win_model.joblib")
    joblib.dump(final_hg_model, MODELS_DIR / "home_goals_model.joblib")
    joblib.dump(final_ag_model, MODELS_DIR / "away_goals_model.joblib")

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "total_matches": int(len(matches_df)),
        "training_rows": int(n),
        "train_rows": int(split_idx),
        "test_rows": int(n - split_idx),
        "date_range": {
            "start": str(dataset["date"].min().date()),
            "end": str(dataset["date"].max().date()),
        },
        "best_win_model": best_cls_name,
        "best_score_model": best_reg_name,
        "win_benchmarks": cls_results,
        "score_benchmarks": reg_results,
        "feature_importances": importances,
        "feature_columns": FEATURE_COLUMNS,
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    meta = train_and_evaluate()
    print(json.dumps(meta, indent=2))
