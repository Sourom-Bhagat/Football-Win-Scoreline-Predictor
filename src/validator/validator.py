"""Prediction logging, post-match validation, and continuous model retraining."""

from __future__ import annotations

import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.data.espn_client import get_completed_fixtures_multi
from src.data.historical_loader import append_validated_results
from src.models.train import train_and_evaluate

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "predictions.db"


class SQLitePredictionStore:
    """SQLite-backed prediction log (designed for easy swap to cloud Postgres/Supabase later)."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    fixture_id INTEGER PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    kickoff_time TEXT NOT NULL,
                    home_team TEXT NOT NULL,
                    away_team TEXT NOT NULL,
                    pred_home_win REAL NOT NULL,
                    pred_draw REAL NOT NULL,
                    pred_away_win REAL NOT NULL,
                    expected_home_goals REAL NOT NULL,
                    expected_away_goals REAL NOT NULL,
                    pred_home_goals INTEGER NOT NULL,
                    pred_away_goals INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    actual_home_goals INTEGER,
                    actual_away_goals INTEGER,
                    actual_result TEXT,
                    outcome_correct INTEGER,
                    exact_score_correct INTEGER,
                    brier_score REAL,
                    log_loss REAL,
                    score_mae REAL,
                    validated_at TEXT
                )
                """
            )
            conn.commit()

    def log_predictions(self, predictions: list[dict[str, Any]]) -> int:
        """Insert or update pending predictions before kickoff."""
        if not predictions:
            return 0
        now = datetime.now(timezone.utc).isoformat()
        count = 0
        with self._connect() as conn:
            for p in predictions:
                # Only overwrite if still PENDING so validated history is preserved
                existing = conn.execute(
                    "SELECT status FROM predictions WHERE fixture_id = ?",
                    (int(p["fixture_id"]),),
                ).fetchone()
                if existing and existing[0] == "VALIDATED":
                    continue

                conn.execute(
                    """
                    INSERT OR REPLACE INTO predictions (
                        fixture_id, created_at, kickoff_time, home_team, away_team,
                        pred_home_win, pred_draw, pred_away_win,
                        expected_home_goals, expected_away_goals,
                        pred_home_goals, pred_away_goals, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING')
                    """,
                    (
                        int(p["fixture_id"]),
                        now,
                        str(p["kickoff_time"]),
                        str(p["home_team"]),
                        str(p["away_team"]),
                        float(p["home_win_prob"]),
                        float(p["draw_prob"]),
                        float(p["away_win_prob"]),
                        float(p["expected_home_goals"]),
                        float(p["expected_away_goals"]),
                        int(p["predicted_home_goals"]),
                        int(p["predicted_away_goals"]),
                    ),
                )
                count += 1
            conn.commit()
        return count

    def get_all_predictions(self) -> pd.DataFrame:
        """Return all logged predictions as a DataFrame."""
        with self._connect() as conn:
            df = pd.read_sql_query("SELECT * FROM predictions ORDER BY kickoff_time DESC", conn)
        return df

    def validate_completed_matches(
        self, completed_fixtures: Optional[list[dict[str, Any]]] = None
    ) -> dict[str, Any]:
        """Match PENDING predictions against completed match scores and compute accuracy metrics."""
        completed = (
            completed_fixtures
            if completed_fixtures is not None
            else get_completed_fixtures_multi(force_refresh=True)
        )
        by_id = {int(fx["fixture_id"]): fx for fx in completed}

        now = datetime.now(timezone.utc).isoformat()
        newly_validated: list[dict[str, Any]] = []

        with self._connect() as conn:
            pending = conn.execute(
                """
                SELECT fixture_id, kickoff_time, home_team, away_team,
                       pred_home_win, pred_draw, pred_away_win,
                       pred_home_goals, pred_away_goals
                FROM predictions
                WHERE status = 'PENDING'
                """
            ).fetchall()

            for row in pending:
                fid, kickoff, h_team, a_team, p_h, p_d, p_a, pred_hg, pred_ag = row
                fx = by_id.get(int(fid))
                if not fx:
                    continue

                act_hg = int(fx["home_goals"])
                act_ag = int(fx["away_goals"])
                act_res = "H" if act_hg > act_ag else ("A" if act_ag > act_hg else "D")

                pred_res = "H" if p_h >= max(p_d, p_a) else ("D" if p_d >= max(p_h, p_a) else "A")
                outcome_correct = int(pred_res == act_res)
                exact_correct = int(int(pred_hg) == act_hg and int(pred_ag) == act_ag)

                y_vec = (1.0 if act_res == "H" else 0.0, 1.0 if act_res == "D" else 0.0, 1.0 if act_res == "A" else 0.0)
                brier = (p_h - y_vec[0]) ** 2 + (p_d - y_vec[1]) ** 2 + (p_a - y_vec[2]) ** 2

                actual_prob = max(1e-6, p_h if act_res == "H" else (p_d if act_res == "D" else p_a))
                ll = -math.log(actual_prob)
                score_mae = (abs(int(pred_hg) - act_hg) + abs(int(pred_ag) - act_ag)) / 2.0

                conn.execute(
                    """
                    UPDATE predictions
                    SET status = 'VALIDATED',
                        actual_home_goals = ?,
                        actual_away_goals = ?,
                        actual_result = ?,
                        outcome_correct = ?,
                        exact_score_correct = ?,
                        brier_score = ?,
                        log_loss = ?,
                        score_mae = ?,
                        validated_at = ?
                    WHERE fixture_id = ?
                    """,
                    (
                        act_hg,
                        act_ag,
                        act_res,
                        outcome_correct,
                        exact_correct,
                        round(brier, 4),
                        round(ll, 4),
                        round(score_mae, 4),
                        now,
                        int(fid),
                    ),
                )
                newly_validated.append(
                    {
                        "date": str(fx.get("kickoff_time", kickoff))[:10],
                        "home_team": h_team,
                        "away_team": a_team,
                        "home_goals": act_hg,
                        "away_goals": act_ag,
                    }
                )
            conn.commit()

        if newly_validated:
            append_validated_results(newly_validated)

        return {
            "newly_validated_count": len(newly_validated),
            "newly_validated": newly_validated,
        }

    def get_summary_metrics(self) -> dict[str, Any]:
        """Compute aggregate validation metrics across all validated predictions."""
        df = self.get_all_predictions()
        if df.empty:
            return {"total": 0, "pending": 0, "validated": 0}

        val_df = df[df["status"] == "VALIDATED"]
        pending_count = int((df["status"] == "PENDING").sum())

        if val_df.empty:
            return {"total": len(df), "pending": pending_count, "validated": 0}

        return {
            "total": int(len(df)),
            "pending": pending_count,
            "validated": int(len(val_df)),
            "outcome_accuracy": round(float(val_df["outcome_correct"].mean()), 4),
            "exact_score_rate": round(float(val_df["exact_score_correct"].mean()), 4),
            "avg_brier_score": round(float(val_df["brier_score"].mean()), 4),
            "avg_log_loss": round(float(val_df["log_loss"].mean()), 4),
            "avg_score_mae": round(float(val_df["score_mae"].mean()), 4),
        }

    def incorporate_and_retrain(self) -> dict[str, Any]:
        """Validate any newly finished matches, incorporate results, and retrain ML models."""
        val_report = self.validate_completed_matches()
        metadata = train_and_evaluate(force_refresh=True)
        return {
            "validation": val_report,
            "training_metadata": metadata,
        }
