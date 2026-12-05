"""Unified prediction engine combining ML base models, Poisson scorelines, and live context."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
from scipy.stats import poisson

from src.data.espn_client import get_upcoming_fixtures_multi
from src.data.fpl_client import get_team_injuries
from src.data.historical_loader import load_historical_matches
from src.data.managers import get_manager_match_stats, load_managers
from src.data.news_scraper import get_team_news
from src.data.team_mapping import normalize_team_name
from src.features.feature_builder import build_upcoming_feature_vector
from src.models.train import train_and_evaluate

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


def load_trained_artifacts() -> tuple[Any, Any, Any, dict[str, Any]]:
    """Load trained models and metadata, training first if missing."""
    win_path = MODELS_DIR / "win_model.joblib"
    hg_path = MODELS_DIR / "home_goals_model.joblib"
    ag_path = MODELS_DIR / "away_goals_model.joblib"
    meta_path = MODELS_DIR / "metadata.json"

    if not (win_path.exists() and hg_path.exists() and ag_path.exists() and meta_path.exists()):
        train_and_evaluate()

    win_model = joblib.load(win_path)
    hg_model = joblib.load(hg_path)
    ag_model = joblib.load(ag_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return win_model, hg_model, ag_model, metadata


def _apply_contextual_adjustments(
    base_probs: np.ndarray,
    lam_h: float,
    lam_a: float,
    home_injury_impact: float,
    away_injury_impact: float,
    home_mgr: dict[str, Any],
    away_mgr: dict[str, Any],
    home_news: dict[str, Any],
    away_news: dict[str, Any],
) -> tuple[np.ndarray, float, float, dict[str, float]]:
    """Apply transparent, bounded log-odds & expected-goal adjustments from live context."""
    # Injury differential: losing key players lowers win log-odds and expected goals
    inj_diff = away_injury_impact - home_injury_impact  # positive favors home
    mgr_h2h_diff = float(home_mgr["manager_win_pct_vs_opp"]) - float(away_mgr["manager_win_pct_vs_opp"])
    new_mgr_diff = 0.08 * float(home_mgr["is_new_manager"] - away_mgr["is_new_manager"])
    news_diff = float(home_news["news_sentiment_score"]) - float(away_news["news_sentiment_score"])

    # Bounded log-odds shift applied to Home vs Away
    shift = (
        0.10 * np.clip(inj_diff, -3.0, 3.0)
        + 0.35 * np.clip(mgr_h2h_diff, -0.5, 0.5)
        + new_mgr_diff
        + 0.12 * np.clip(news_diff, -1.0, 1.0)
    )

    eps = 1e-6
    probs = np.clip(base_probs, eps, 1.0)
    log_p = np.log(probs)
    log_p[0] += shift          # Home win
    log_p[2] -= shift          # Away win
    adj_probs = np.exp(log_p)
    adj_probs = adj_probs / np.sum(adj_probs)

    # Adjust expected goals symmetrically (bounded multiplicative factor)
    h_goal_factor = float(np.clip(
        1.0 - 0.04 * home_injury_impact + 0.08 * mgr_h2h_diff + 0.03 * home_news["news_sentiment_score"],
        0.70,
        1.30,
    ))
    a_goal_factor = float(np.clip(
        1.0 - 0.04 * away_injury_impact - 0.08 * mgr_h2h_diff + 0.03 * away_news["news_sentiment_score"],
        0.70,
        1.30,
    ))
    adj_lam_h = max(0.15, lam_h * h_goal_factor)
    adj_lam_a = max(0.15, lam_a * a_goal_factor)

    details = {
        "injury_shift": round(0.10 * float(np.clip(inj_diff, -3.0, 3.0)), 4),
        "manager_h2h_shift": round(0.35 * float(np.clip(mgr_h2h_diff, -0.5, 0.5)), 4),
        "new_manager_shift": round(new_mgr_diff, 4),
        "news_sentiment_shift": round(0.12 * float(np.clip(news_diff, -1.0, 1.0)), 4),
        "total_log_odds_shift": round(float(shift), 4),
    }
    return adj_probs, adj_lam_h, adj_lam_a, details


def compute_scoreline_distribution(
    lam_h: float,
    lam_a: float,
    max_goals: int = 6,
    favored_outcome: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Return probable scorelines sorted by Poisson probability.

    If `favored_outcome` ('H', 'D', or 'A') is provided, filters to scorelines
    consistent with that outcome; falls back to the full grid if empty.
    """
    h_probs = [poisson.pmf(i, max(0.05, lam_h)) for i in range(max_goals + 1)]
    a_probs = [poisson.pmf(j, max(0.05, lam_a)) for j in range(max_goals + 1)]
    grid: list[dict[str, Any]] = []
    for i, ph in enumerate(h_probs):
        for j, pa in enumerate(a_probs):
            if favored_outcome == "H" and not (i > j):
                continue
            if favored_outcome == "D" and not (i == j):
                continue
            if favored_outcome == "A" and not (i < j):
                continue
            grid.append({"home_goals": i, "away_goals": j, "scoreline": f"{i} - {j}", "prob": float(ph * pa)})
    if not grid and favored_outcome is not None:
        return compute_scoreline_distribution(lam_h, lam_a, max_goals=max_goals, favored_outcome=None)
    grid.sort(key=lambda x: x["prob"], reverse=True)
    return grid


def predict_next_matches(
    team: str,
    limit: int = 5,
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    """Predict Win/Draw/Loss probabilities and scorelines for a club's next `limit` fixtures."""
    canonical = normalize_team_name(team)
    win_model, hg_model, ag_model, _ = load_trained_artifacts()
    matches_df = load_historical_matches(num_seasons=6, include_live_completed=True, force_refresh=force_refresh)
    fixtures = get_upcoming_fixtures_multi(canonical, limit=limit, force_refresh=force_refresh)
    injuries = get_team_injuries(force_refresh=force_refresh)
    managers_registry = load_managers(force_refresh=force_refresh)

    news_cache: dict[str, dict[str, Any]] = {}

    def _news(t: str) -> dict[str, Any]:
        if t not in news_cache:
            news_cache[t] = get_team_news(t, force_refresh=force_refresh)
        return news_cache[t]

    predictions: list[dict[str, Any]] = []
    for fx in fixtures:
        h_team = fx["home_team"]
        a_team = fx["away_team"]
        is_home = fx["is_home"]

        X_row, feats = build_upcoming_feature_vector(
            h_team, a_team, fx["kickoff_time"], matches_df
        )

        base_probs = win_model.predict_proba(X_row)[0]  # [H, D, A]
        lam_h = float(np.clip(hg_model.predict(X_row)[0], 0.1, 5.0))
        lam_a = float(np.clip(ag_model.predict(X_row)[0], 0.1, 5.0))

        h_news = _news(h_team)
        a_news = _news(a_team)
        h_inj = injuries.get(
            h_team,
            {
                "injured_count": int(h_news.get("injury_news", 0)),
                "injury_impact_score": 0.4 * float(h_news.get("injury_news", 0)),
                "key_absences": [],
            },
        )
        a_inj = injuries.get(
            a_team,
            {
                "injured_count": int(a_news.get("injury_news", 0)),
                "injury_impact_score": 0.4 * float(a_news.get("injury_news", 0)),
                "key_absences": [],
            },
        )
        h_mgr = get_manager_match_stats(h_team, a_team, matches_df, managers_registry=managers_registry)
        a_mgr = get_manager_match_stats(a_team, h_team, matches_df, managers_registry=managers_registry)

        adj_probs, adj_lam_h, adj_lam_a, adj_details = _apply_contextual_adjustments(
            base_probs,
            lam_h,
            lam_a,
            h_inj["injury_impact_score"],
            a_inj["injury_impact_score"],
            h_mgr,
            a_mgr,
            h_news,
            a_news,
        )

        favored_idx = int(np.argmax(adj_probs))
        favored_outcome = ("H", "D", "A")[favored_idx]
        consistent_grid = compute_scoreline_distribution(adj_lam_h, adj_lam_a, favored_outcome=favored_outcome)
        overall_grid = compute_scoreline_distribution(adj_lam_h, adj_lam_a)
        top_score = consistent_grid[0]

        team_win_prob = float(adj_probs[0] if is_home else adj_probs[2])
        team_draw_prob = float(adj_probs[1])
        team_loss_prob = float(adj_probs[2] if is_home else adj_probs[0])

        predictions.append(
            {
                "fixture_id": fx["fixture_id"],
                "competition": fx.get("competition", ""),
                "event": fx["event"],
                "kickoff_time": fx["kickoff_time"],
                "selected_team": canonical,
                "opponent": fx["opponent"],
                "is_home": is_home,
                "home_team": h_team,
                "away_team": a_team,
                "home_win_prob": round(float(adj_probs[0]), 4),
                "draw_prob": round(float(adj_probs[1]), 4),
                "away_win_prob": round(float(adj_probs[2]), 4),
                "team_win_prob": round(team_win_prob, 4),
                "team_draw_prob": round(team_draw_prob, 4),
                "team_loss_prob": round(team_loss_prob, 4),
                "expected_home_goals": round(adj_lam_h, 2),
                "expected_away_goals": round(adj_lam_a, 2),
                "predicted_home_goals": int(top_score["home_goals"]),
                "predicted_away_goals": int(top_score["away_goals"]),
                "predicted_scoreline": top_score["scoreline"],
                "top_scorelines": overall_grid[:3],
                "features": feats,
                "home_injuries": h_inj,
                "away_injuries": a_inj,
                "home_manager": h_mgr,
                "away_manager": a_mgr,
                "home_news": h_news,
                "away_news": a_news,
                "context_adjustments": adj_details,
            }
        )

    return predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--team", type=str, default="Arsenal")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    preds = predict_next_matches(args.team, limit=args.limit)
    for p in preds:
        print(
            f"{p['kickoff_time']} | {p['home_team']} vs {p['away_team']} | "
            f"Win: {p['team_win_prob']:.1%} Draw: {p['team_draw_prob']:.1%} Loss: {p['team_loss_prob']:.1%} | "
            f"Pred Score: {p['predicted_scoreline']} (xG: {p['expected_home_goals']}-{p['expected_away_goals']})"
        )
