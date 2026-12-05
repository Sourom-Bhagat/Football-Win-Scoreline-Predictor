"""Manager tenure tracking and historical win-rate vs. opponent calculation."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.data.team_mapping import normalize_team_name

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANAGERS_PATH = PROJECT_ROOT / "data" / "managers.json"
WIKI_MANAGERS_URL = "https://en.wikipedia.org/wiki/List_of_current_Premier_League_and_English_Football_League_managers"
USER_AGENT = "PremierLeagueWinPredictor/1.0"

# Default seed for Top-5-League catalog clubs (auto-synced with Wikipedia for PL + editable via UI)
DEFAULT_MANAGERS: dict[str, dict[str, Any]] = {
    "AC Milan": {"manager": "Rúben Amorim", "start_date": "2026-06-01"},
    "Arsenal": {"manager": "Mikel Arteta", "start_date": "2019-12-22"},
    "AS Roma": {"manager": "Gian Piero Gasperini", "start_date": "2025-06-06"},
    "Atlético Madrid": {"manager": "Diego Simeone", "start_date": "2011-12-23"},
    "Bayern Munich": {"manager": "Vincent Kompany", "start_date": "2024-05-29"},
    "Borussia Dortmund": {"manager": "Niko Kovač", "start_date": "2025-02-02"},
    "Chelsea": {"manager": "Xabi Alonso", "start_date": "2026-07-01"},
    "FC Barcelona": {"manager": "Hansi Flick", "start_date": "2024-05-29"},
    "Inter Milan": {"manager": "Cristian Chivu", "start_date": "2025-06-09"},
    "Juventus": {"manager": "Luciano Spalletti", "start_date": "2026-06-01"},
    "Liverpool": {"manager": "Andoni Iraola", "start_date": "2026-06-04"},
    "Manchester City": {"manager": "Enzo Maresca", "start_date": "2026-06-29"},
    "Manchester United": {"manager": "Mauricio Pochettino", "start_date": "2026-11-18"},
    "Paris Saint-Germain": {"manager": "Luis Enrique", "start_date": "2023-07-05"},
    "Real Madrid": {"manager": "José Mourinho", "start_date": "2026-06-01"},
    "Tottenham Hotspur": {"manager": "Roberto De Zerbi", "start_date": "2026-03-31"},
}


def sync_managers_from_wikipedia(force_refresh: bool = False) -> dict[str, dict[str, Any]]:
    """Fetch current Premier League managers and appointment dates from Wikipedia."""
    if not force_refresh and MANAGERS_PATH.exists():
        age_hours = (time.time() - MANAGERS_PATH.stat().st_mtime) / 3600.0
        if age_hours < 24.0:
            try:
                data = json.loads(MANAGERS_PATH.read_text(encoding="utf-8"))
                return {normalize_team_name(k): v for k, v in data.items()}
            except Exception:
                pass

    try:
        resp = requests.get(WIKI_MANAGERS_URL, headers={"User-Agent": USER_AGENT}, timeout=15)
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.text, "html.parser")
            table = soup.find("table", class_="wikitable")
            if table:
                existing = {}
                if MANAGERS_PATH.exists():
                    try:
                        existing = json.loads(MANAGERS_PATH.read_text(encoding="utf-8"))
                    except Exception:
                        existing = {}
                updated = dict(existing) if existing else dict(DEFAULT_MANAGERS)

                for tr in table.find_all("tr")[1:]:
                    cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
                    if len(cells) < 6:
                        continue
                    manager_name, _nat, _dob, club, division, appt_date = cells[:6]
                    if "Premier League" not in division:
                        continue
                    canonical_club = normalize_team_name(club)
                    parsed_dt = pd.to_datetime(appt_date, errors="coerce")
                    start_str = parsed_dt.strftime("%Y-%m-%d") if not pd.isna(parsed_dt) else "2025-01-01"
                    updated[canonical_club] = {
                        "manager": manager_name.strip(),
                        "start_date": start_str,
                    }

                MANAGERS_PATH.parent.mkdir(parents=True, exist_ok=True)
                MANAGERS_PATH.write_text(json.dumps(updated, indent=2, ensure_ascii=False), encoding="utf-8")
                return updated
    except Exception:
        pass

    return {}


def load_managers(force_refresh: bool = False) -> dict[str, dict[str, Any]]:
    """Load manager registry, syncing live from Wikipedia if stale or missing."""
    MANAGERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    synced = sync_managers_from_wikipedia(force_refresh=force_refresh)
    if synced:
        return synced
    if not MANAGERS_PATH.exists():
        MANAGERS_PATH.write_text(json.dumps(DEFAULT_MANAGERS, indent=2), encoding="utf-8")
        return dict(DEFAULT_MANAGERS)
    try:
        data = json.loads(MANAGERS_PATH.read_text(encoding="utf-8"))
        return {normalize_team_name(k): v for k, v in data.items()}
    except Exception:
        return dict(DEFAULT_MANAGERS)


def save_manager_override(team: str, manager_name: str, start_date: str) -> None:
    """Update a club's current manager and tenure start date."""
    managers = load_managers()
    canonical = normalize_team_name(team)
    managers[canonical] = {"manager": manager_name.strip(), "start_date": start_date.strip()}
    MANAGERS_PATH.write_text(json.dumps(managers, indent=2), encoding="utf-8")


def get_manager_match_stats(
    team: str,
    opponent: str,
    matches_df: pd.DataFrame,
    ref_date: Optional[datetime] = None,
    managers_registry: Optional[dict[str, dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Compute manager tenure, new-manager flag, and win % vs. specific opponent from 5-year history."""
    canonical_team = normalize_team_name(team)
    canonical_opp = normalize_team_name(opponent)
    registry = managers_registry or load_managers()
    info = registry.get(canonical_team, {"manager": "Unknown", "start_date": "2024-01-01"})

    manager_name = info.get("manager", "Unknown")
    start_dt = pd.to_datetime(info.get("start_date", "2024-01-01"), errors="coerce")
    if pd.isna(start_dt):
        start_dt = pd.Timestamp("2024-01-01")

    ref_ts = pd.Timestamp(ref_date or datetime.now()).tz_localize(None)
    tenure_days = max(0, int((ref_ts - start_dt).days))

    if matches_df.empty:
        return {
            "manager": manager_name,
            "is_new_manager": int(tenure_days <= 60),
            "tenure_days": tenure_days,
            "manager_matches": 0,
            "manager_win_pct": 0.40,
            "manager_win_pct_vs_opp": 0.40,
            "h2h_manager_meetings": 0,
        }

    # Filter matches during this manager's tenure at `canonical_team` before `ref_ts`
    df = matches_df
    tenure_mask = (
        (df["date"] >= start_dt)
        & (df["date"] < ref_ts)
        & ((df["home_team"] == canonical_team) | (df["away_team"] == canonical_team))
    )
    tenure_matches = df.loc[tenure_mask]

    def _is_win(row: pd.Series) -> int:
        if row["home_team"] == canonical_team and row["result"] == "H":
            return 1
        if row["away_team"] == canonical_team and row["result"] == "A":
            return 1
        return 0

    n_matches = len(tenure_matches)
    is_new = int(n_matches <= 8 or tenure_days <= 60)

    if n_matches > 0:
        overall_wins = int(tenure_matches.apply(_is_win, axis=1).sum())
        overall_win_pct = overall_wins / float(n_matches)
    else:
        overall_win_pct = 0.40

    vs_opp = tenure_matches[
        (tenure_matches["home_team"] == canonical_opp) | (tenure_matches["away_team"] == canonical_opp)
    ]
    n_vs_opp = len(vs_opp)
    if n_vs_opp > 0:
        opp_wins = int(vs_opp.apply(_is_win, axis=1).sum())
        # Smooth slightly with overall win % when sample size is small (e.g. 1-2 matches)
        win_pct_vs_opp = (opp_wins + 1.0 * overall_win_pct) / (n_vs_opp + 1.0)
    else:
        win_pct_vs_opp = overall_win_pct

    return {
        "manager": manager_name,
        "is_new_manager": is_new,
        "tenure_days": tenure_days,
        "manager_matches": n_matches,
        "manager_win_pct": round(overall_win_pct, 4),
        "manager_win_pct_vs_opp": round(win_pct_vs_opp, 4),
        "h2h_manager_meetings": n_vs_opp,
    }
