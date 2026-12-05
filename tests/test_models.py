"""Tests for scoreline distribution and contextual probability adjustments."""

import numpy as np

from src.data.team_mapping import CLUB_LEAGUE, TOP_POPULAR_CLUBS
from src.models.predict import _apply_contextual_adjustments, compute_scoreline_distribution


def test_top_popular_clubs_alphabetical_and_top5() -> None:
    assert TOP_POPULAR_CLUBS == sorted(TOP_POPULAR_CLUBS)
    allowed = {"Premier League", "La Liga", "Serie A", "Bundesliga", "Ligue 1"}
    for club in TOP_POPULAR_CLUBS:
        assert CLUB_LEAGUE[club] in allowed


def test_scoreline_distribution_valid() -> None:
    grid = compute_scoreline_distribution(1.85, 1.05, max_goals=6)
    assert len(grid) == 49
    assert grid[0]["prob"] >= grid[1]["prob"]
    total_prob = sum(item["prob"] for item in grid)
    assert 0.98 <= total_prob <= 1.0001
    assert isinstance(grid[0]["home_goals"], int)
    assert isinstance(grid[0]["away_goals"], int)

    away_grid = compute_scoreline_distribution(1.12, 1.31, favored_outcome="A")
    assert away_grid[0]["away_goals"] > away_grid[0]["home_goals"]


def test_contextual_adjustments_normalize_and_shift() -> None:
    base = np.array([0.45, 0.25, 0.30])
    mgr_strong = {"manager_win_pct_vs_opp": 0.70, "is_new_manager": 0}
    mgr_weak = {"manager_win_pct_vs_opp": 0.20, "is_new_manager": 0}
    news_pos = {"news_sentiment_score": 0.6}
    news_neg = {"news_sentiment_score": -0.4}

    adj_probs, adj_lh, adj_la, details = _apply_contextual_adjustments(
        base_probs=base,
        lam_h=1.6,
        lam_a=1.2,
        home_injury_impact=0.1,
        away_injury_impact=1.4,
        home_mgr=mgr_strong,
        away_mgr=mgr_weak,
        home_news=news_pos,
        away_news=news_neg,
    )
    assert np.isclose(np.sum(adj_probs), 1.0, atol=1e-6)
    # Away injuries + strong home manager + positive home news should increase Home win probability
    assert adj_probs[0] > base[0]
    assert adj_lh > 0 and adj_la > 0
    assert details["total_log_odds_shift"] > 0
