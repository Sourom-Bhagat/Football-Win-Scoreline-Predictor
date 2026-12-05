"""Tests for chronological, leak-free feature engineering."""

import pandas as pd

from src.features.feature_builder import FEATURE_COLUMNS, build_training_dataset


def _make_matches(n_rounds: int = 12) -> pd.DataFrame:
    rows = []
    base_date = pd.Timestamp("2025-08-10")
    for i in range(n_rounds):
        dt = base_date + pd.Timedelta(days=7 * i)
        hg = 2 if i % 2 == 0 else 1
        ag = 1 if i % 2 == 0 else 2
        res = "H" if hg > ag else "A"
        rows.append(
            {
                "date": dt,
                "season": "2526",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "home_goals": hg,
                "away_goals": ag,
                "result": res,
                "home_shots": 14,
                "away_shots": 9,
                "home_sot": 6,
                "away_sot": 3,
            }
        )
    return pd.DataFrame(rows)


def test_no_future_leakage() -> None:
    df1 = _make_matches(6)
    df2 = df1.copy()
    # Flip the last match result dramatically
    df2.loc[5, "home_goals"] = 0
    df2.loc[5, "away_goals"] = 5
    df2.loc[5, "result"] = "A"

    feat1 = build_training_dataset(df1)
    feat2 = build_training_dataset(df2)

    # All features for matches 0..4 must be identical
    pd.testing.assert_frame_equal(
        feat1.loc[:4, FEATURE_COLUMNS],
        feat2.loc[:4, FEATURE_COLUMNS],
    )


def test_last_8_window_cap() -> None:
    df = _make_matches(12)
    feats = build_training_dataset(df)
    last_row = feats.iloc[-1]
    assert last_row["h2h_meetings_count"] == 8.0
    total_form = (
        last_row["home_form_wins_8"]
        + last_row["home_form_draws_8"]
        + last_row["home_form_losses_8"]
    )
    assert total_form == 8.0
