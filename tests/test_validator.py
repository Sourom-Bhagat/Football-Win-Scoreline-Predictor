"""Tests for the SQLite prediction validator store."""

from pathlib import Path

from src.validator.validator import SQLitePredictionStore


def test_validator_logging_and_scoring(tmp_path: Path) -> None:
    db_file = tmp_path / "test_predictions.db"
    store = SQLitePredictionStore(db_path=db_file)

    preds = [
        {
            "fixture_id": 1001,
            "kickoff_time": "2026-12-05T15:00:00Z",
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "home_win_prob": 0.55,
            "draw_prob": 0.25,
            "away_win_prob": 0.20,
            "expected_home_goals": 1.8,
            "expected_away_goals": 1.0,
            "predicted_home_goals": 2,
            "predicted_away_goals": 1,
        }
    ]
    inserted = store.log_predictions(preds)
    assert inserted == 1

    summary_before = store.get_summary_metrics()
    assert summary_before["pending"] == 1
    assert summary_before["validated"] == 0

    completed = [
        {
            "fixture_id": 1001,
            "kickoff_time": "2026-12-05T15:00:00Z",
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "home_goals": 2,
            "away_goals": 1,
        }
    ]
    res = store.validate_completed_matches(completed_fixtures=completed)
    assert res["newly_validated_count"] == 1

    summary_after = store.get_summary_metrics()
    assert summary_after["validated"] == 1
    assert summary_after["pending"] == 0
    assert summary_after["outcome_accuracy"] == 1.0
    assert summary_after["exact_score_rate"] == 1.0
    assert summary_after["avg_score_mae"] == 0.0
