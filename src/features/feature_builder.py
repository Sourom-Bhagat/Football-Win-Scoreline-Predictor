"""Chronological, leak-free feature engineering for Premier League matches."""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.data.team_mapping import normalize_team_name

FEATURE_COLUMNS: list[str] = [
    "home_elo",
    "away_elo",
    "elo_diff",
    "home_form_wins_8",
    "home_form_draws_8",
    "home_form_losses_8",
    "home_form_ppg_8",
    "away_form_wins_8",
    "away_form_draws_8",
    "away_form_losses_8",
    "away_form_ppg_8",
    "form_ppg_diff_8",
    "home_gf_avg_8",
    "home_ga_avg_8",
    "away_gf_avg_8",
    "away_ga_avg_8",
    "home_shots_avg_8",
    "home_sot_avg_8",
    "away_shots_avg_8",
    "away_sot_avg_8",
    "home_venue_ppg_8",
    "away_venue_ppg_8",
    "h2h_home_win_rate_8",
    "h2h_draw_rate_8",
    "h2h_away_win_rate_8",
    "h2h_avg_goal_diff_8",
    "h2h_avg_total_goals_8",
    "h2h_meetings_count",
    "home_rest_days",
    "away_rest_days",
    "rest_days_diff",
    "home_season_ppg",
    "away_season_ppg",
    "season_ppg_diff",
]


def _compute_form_stats(history: deque[dict[str, Any]]) -> dict[str, float]:
    """Compute last-N match form stats from a team's prior match deque."""
    if not history:
        return {
            "wins": 0.0,
            "draws": 0.0,
            "losses": 0.0,
            "ppg": 1.2,
            "gf_avg": 1.3,
            "ga_avg": 1.3,
            "shots_avg": 12.0,
            "sot_avg": 4.0,
        }
    n = len(history)
    wins = sum(1 for m in history if m["points"] == 3)
    draws = sum(1 for m in history if m["points"] == 1)
    losses = sum(1 for m in history if m["points"] == 0)
    ppg = sum(m["points"] for m in history) / float(n)
    gf_avg = sum(m["gf"] for m in history) / float(n)
    ga_avg = sum(m["ga"] for m in history) / float(n)
    shots_vals = [m["shots"] for m in history if m["shots"] is not None and not np.isnan(m["shots"])]
    sot_vals = [m["sot"] for m in history if m["sot"] is not None and not np.isnan(m["sot"])]
    return {
        "wins": float(wins),
        "draws": float(draws),
        "losses": float(losses),
        "ppg": float(ppg),
        "gf_avg": float(gf_avg),
        "ga_avg": float(ga_avg),
        "shots_avg": float(np.mean(shots_vals)) if shots_vals else 12.0,
        "sot_avg": float(np.mean(sot_vals)) if sot_vals else 4.0,
    }


def _compute_h2h_stats(
    h2h_history: deque[dict[str, Any]], home_team: str
) -> dict[str, float]:
    """Compute last-8 head-to-head stats from the perspective of `home_team`."""
    if not h2h_history:
        return {
            "home_win_rate": 0.38,
            "draw_rate": 0.25,
            "away_win_rate": 0.37,
            "avg_goal_diff": 0.0,
            "avg_total_goals": 2.6,
            "count": 0.0,
        }
    n = len(h2h_history)
    h_wins = 0
    draws = 0
    a_wins = 0
    goal_diffs: list[int] = []
    total_goals: list[int] = []

    for m in h2h_history:
        if m["winner"] == "DRAW":
            draws += 1
        elif m["winner"] == home_team:
            h_wins += 1
        else:
            a_wins += 1

        if m["home_team"] == home_team:
            gd = m["home_goals"] - m["away_goals"]
        else:
            gd = m["away_goals"] - m["home_goals"]
        goal_diffs.append(gd)
        total_goals.append(m["home_goals"] + m["away_goals"])

    return {
        "home_win_rate": h_wins / float(n),
        "draw_rate": draws / float(n),
        "away_win_rate": a_wins / float(n),
        "avg_goal_diff": float(np.mean(goal_diffs)),
        "avg_total_goals": float(np.mean(total_goals)),
        "count": float(n),
    }


def _expected_elo_score(home_elo: float, away_elo: float, home_adv: float = 65.0) -> float:
    return 1.0 / (1.0 + 10.0 ** ((away_elo - (home_elo + home_adv)) / 400.0))


def _extract_feature_row(
    home_team: str,
    away_team: str,
    match_date: pd.Timestamp,
    season: str,
    elo: dict[str, float],
    recent_all: dict[str, deque],
    recent_home: dict[str, deque],
    recent_away: dict[str, deque],
    h2h_map: dict[tuple[str, str], deque],
    last_played: dict[str, pd.Timestamp],
    season_points: dict[tuple[str, str], list[int]],
) -> dict[str, float]:
    """Build a single feature dictionary using only state prior to `match_date`."""
    h_elo = elo[home_team]
    a_elo = elo[away_team]

    h_form = _compute_form_stats(recent_all[home_team])
    a_form = _compute_form_stats(recent_all[away_team])
    h_venue = _compute_form_stats(recent_home[home_team])
    a_venue = _compute_form_stats(recent_away[away_team])

    pair_key = tuple(sorted((home_team, away_team)))
    h2h = _compute_h2h_stats(h2h_map[pair_key], home_team)

    h_rest = float(min(14, max(2, (match_date - last_played[home_team]).days))) if home_team in last_played else 7.0
    a_rest = float(min(14, max(2, (match_date - last_played[away_team]).days))) if away_team in last_played else 7.0

    h_s_pts = season_points[(season, home_team)]
    a_s_pts = season_points[(season, away_team)]
    h_season_ppg = float(np.mean(h_s_pts)) if h_s_pts else h_form["ppg"]
    a_season_ppg = float(np.mean(a_s_pts)) if a_s_pts else a_form["ppg"]

    return {
        "home_elo": h_elo,
        "away_elo": a_elo,
        "elo_diff": h_elo - a_elo,
        "home_form_wins_8": h_form["wins"],
        "home_form_draws_8": h_form["draws"],
        "home_form_losses_8": h_form["losses"],
        "home_form_ppg_8": h_form["ppg"],
        "away_form_wins_8": a_form["wins"],
        "away_form_draws_8": a_form["draws"],
        "away_form_losses_8": a_form["losses"],
        "away_form_ppg_8": a_form["ppg"],
        "form_ppg_diff_8": h_form["ppg"] - a_form["ppg"],
        "home_gf_avg_8": h_form["gf_avg"],
        "home_ga_avg_8": h_form["ga_avg"],
        "away_gf_avg_8": a_form["gf_avg"],
        "away_ga_avg_8": a_form["ga_avg"],
        "home_shots_avg_8": h_form["shots_avg"],
        "home_sot_avg_8": h_form["sot_avg"],
        "away_shots_avg_8": a_form["shots_avg"],
        "away_sot_avg_8": a_form["sot_avg"],
        "home_venue_ppg_8": h_venue["ppg"],
        "away_venue_ppg_8": a_venue["ppg"],
        "h2h_home_win_rate_8": h2h["home_win_rate"],
        "h2h_draw_rate_8": h2h["draw_rate"],
        "h2h_away_win_rate_8": h2h["away_win_rate"],
        "h2h_avg_goal_diff_8": h2h["avg_goal_diff"],
        "h2h_avg_total_goals_8": h2h["avg_total_goals"],
        "h2h_meetings_count": h2h["count"],
        "home_rest_days": h_rest,
        "away_rest_days": a_rest,
        "rest_days_diff": h_rest - a_rest,
        "home_season_ppg": h_season_ppg,
        "away_season_ppg": a_season_ppg,
        "season_ppg_diff": h_season_ppg - a_season_ppg,
    }


def _init_state() -> tuple[dict, dict, dict, dict, dict, dict, dict]:
    elo: dict[str, float] = defaultdict(lambda: 1500.0)
    recent_all: dict[str, deque] = defaultdict(lambda: deque(maxlen=8))
    recent_home: dict[str, deque] = defaultdict(lambda: deque(maxlen=8))
    recent_away: dict[str, deque] = defaultdict(lambda: deque(maxlen=8))
    h2h_map: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=8))
    last_played: dict[str, pd.Timestamp] = {}
    season_points: dict[tuple[str, str], list[int]] = defaultdict(list)
    return elo, recent_all, recent_home, recent_away, h2h_map, last_played, season_points


def _advance_state(
    row: pd.Series,
    elo: dict[str, float],
    recent_all: dict[str, deque],
    recent_home: dict[str, deque],
    recent_away: dict[str, deque],
    h2h_map: dict[tuple[str, str], deque],
    last_played: dict[str, pd.Timestamp],
    season_points: dict[tuple[str, str], list[int]],
) -> None:
    """Update rolling state after observing a completed match."""
    h_team = normalize_team_name(row["home_team"])
    a_team = normalize_team_name(row["away_team"])
    hg = int(row["home_goals"])
    ag = int(row["away_goals"])
    res = row["result"]
    dt = pd.Timestamp(row["date"]).tz_localize(None)
    season = str(row["season"])

    h_pts = 3 if res == "H" else (1 if res == "D" else 0)
    a_pts = 3 if res == "A" else (1 if res == "D" else 0)

    # Update Elo
    exp_h = _expected_elo_score(elo[h_team], elo[a_team])
    actual_h = 1.0 if res == "H" else (0.5 if res == "D" else 0.0)
    gd_mult = 1.0 + 0.15 * max(0, abs(hg - ag) - 1)
    delta = 20.0 * gd_mult * (actual_h - exp_h)
    elo[h_team] += delta
    elo[a_team] -= delta

    h_shots = row.get("home_shots", np.nan)
    a_shots = row.get("away_shots", np.nan)
    h_sot = row.get("home_sot", np.nan)
    a_sot = row.get("away_sot", np.nan)

    h_rec = {"points": h_pts, "gf": hg, "ga": ag, "shots": h_shots, "sot": h_sot}
    a_rec = {"points": a_pts, "gf": ag, "ga": hg, "shots": a_shots, "sot": a_sot}

    recent_all[h_team].append(h_rec)
    recent_all[a_team].append(a_rec)
    recent_home[h_team].append(h_rec)
    recent_away[a_team].append(a_rec)

    pair_key = tuple(sorted((h_team, a_team)))
    winner = h_team if res == "H" else (a_team if res == "A" else "DRAW")
    h2h_map[pair_key].append(
        {
            "home_team": h_team,
            "away_team": a_team,
            "home_goals": hg,
            "away_goals": ag,
            "winner": winner,
        }
    )

    last_played[h_team] = dt
    last_played[a_team] = dt
    season_points[(season, h_team)].append(h_pts)
    season_points[(season, a_team)].append(a_pts)


def build_training_dataset(matches_df: pd.DataFrame) -> pd.DataFrame:
    """Build leak-free feature matrix + targets from historical matches sorted chronologically."""
    df = matches_df.sort_values("date").reset_index(drop=True)
    elo, recent_all, recent_home, recent_away, h2h_map, last_played, season_points = _init_state()

    rows: list[dict[str, Any]] = []
    target_map = {"H": 0, "D": 1, "A": 2}

    for _, row in df.iterrows():
        h_team = normalize_team_name(row["home_team"])
        a_team = normalize_team_name(row["away_team"])
        dt = pd.Timestamp(row["date"]).tz_localize(None)
        season = str(row["season"])

        feats = _extract_feature_row(
            h_team, a_team, dt, season,
            elo, recent_all, recent_home, recent_away, h2h_map, last_played, season_points
        )
        feats["date"] = dt
        feats["season"] = season
        feats["home_team"] = h_team
        feats["away_team"] = a_team
        feats["target_result"] = target_map[row["result"]]
        feats["home_goals"] = int(row["home_goals"])
        feats["away_goals"] = int(row["away_goals"])
        rows.append(feats)

        _advance_state(row, elo, recent_all, recent_home, recent_away, h2h_map, last_played, season_points)

    return pd.DataFrame(rows)


def build_upcoming_feature_vector(
    home_team: str,
    away_team: str,
    kickoff_time: str | datetime,
    matches_df: pd.DataFrame,
    current_season: Optional[str] = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Replay historical state up to now and extract features + human-readable context for an upcoming match."""
    df = matches_df.sort_values("date").reset_index(drop=True)
    elo, recent_all, recent_home, recent_away, h2h_map, last_played, season_points = _init_state()

    for _, row in df.iterrows():
        _advance_state(row, elo, recent_all, recent_home, recent_away, h2h_map, last_played, season_points)

    h_team = normalize_team_name(home_team)
    a_team = normalize_team_name(away_team)
    dt = pd.Timestamp(kickoff_time).tz_localize(None)
    season = current_season or (str(df["season"].iloc[-1]) if not df.empty else "2627")

    feats = _extract_feature_row(
        h_team, a_team, dt, season,
        elo, recent_all, recent_home, recent_away, h2h_map, last_played, season_points
    )
    X_row = pd.DataFrame([feats])[FEATURE_COLUMNS]
    return X_row, feats
