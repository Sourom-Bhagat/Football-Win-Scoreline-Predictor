"""Fantasy Premier League (FPL) API client for fixtures, live scores, and injuries."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import requests

from src.data.team_mapping import normalize_team_name

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "cache"

FPL_BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FPL_FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/"
USER_AGENT = "PremierLeagueWinPredictor/1.0"

POS_MAP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


def _fetch_json_cached(url: str, cache_name: str, ttl_minutes: int = 30, force_refresh: bool = False) -> Optional[Any]:
    """Fetch JSON endpoint with local file caching and offline fallback."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / cache_name

    if not force_refresh and cache_path.exists():
        age_mins = (time.time() - cache_path.stat().st_mtime) / 60.0
        if age_mins < ttl_minutes:
            try:
                return json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                pass

    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            cache_path.write_text(json.dumps(data), encoding="utf-8")
            return data
    except Exception:
        pass

    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _team_id_map(bootstrap: dict[str, Any]) -> dict[int, str]:
    """Map FPL team ID -> canonical team name."""
    mapping: dict[int, str] = {}
    for team in bootstrap.get("teams", []):
        mapping[int(team["id"])] = normalize_team_name(team.get("name", ""))
    return mapping


def get_current_teams(force_refresh: bool = False) -> list[str]:
    """Return sorted list of the 20 current Premier League teams."""
    bootstrap = _fetch_json_cached(FPL_BOOTSTRAP_URL, "fpl_bootstrap.json", ttl_minutes=60, force_refresh=force_refresh)
    if not bootstrap:
        return [
            "Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton",
            "Chelsea", "Crystal Palace", "Everton", "Fulham", "Ipswich",
            "Leicester", "Liverpool", "Man City", "Man United", "Newcastle",
            "Nott'm Forest", "Southampton", "Tottenham", "West Ham", "Wolves",
        ]
    return sorted(_team_id_map(bootstrap).values())


def get_upcoming_fixtures(team: str, limit: int = 5, force_refresh: bool = False) -> list[dict[str, Any]]:
    """Return the next `limit` scheduled Premier League fixtures for `team`."""
    canonical = normalize_team_name(team)
    bootstrap = _fetch_json_cached(FPL_BOOTSTRAP_URL, "fpl_bootstrap.json", ttl_minutes=30, force_refresh=force_refresh)
    fixtures = _fetch_json_cached(FPL_FIXTURES_URL, "fpl_fixtures.json", ttl_minutes=30, force_refresh=force_refresh)
    if not bootstrap or not fixtures:
        return []

    id_to_team = _team_id_map(bootstrap)
    upcoming: list[dict[str, Any]] = []

    for fx in fixtures:
        if fx.get("finished") or fx.get("finished_provisional"):
            continue
        kickoff = fx.get("kickoff_time")
        if not kickoff:
            continue
        home_team = id_to_team.get(int(fx["team_h"]), "")
        away_team = id_to_team.get(int(fx["team_a"]), "")
        if canonical not in (home_team, away_team):
            continue

        upcoming.append(
            {
                "fixture_id": int(fx["id"]),
                "event": fx.get("event"),
                "kickoff_time": kickoff,
                "home_team": home_team,
                "away_team": away_team,
                "is_home": canonical == home_team,
                "opponent": away_team if canonical == home_team else home_team,
            }
        )

    upcoming.sort(key=lambda x: x["kickoff_time"])
    return upcoming[:limit]


def get_completed_fixtures(force_refresh: bool = False) -> list[dict[str, Any]]:
    """Return all finished fixtures from the current FPL season."""
    bootstrap = _fetch_json_cached(FPL_BOOTSTRAP_URL, "fpl_bootstrap.json", ttl_minutes=30, force_refresh=force_refresh)
    fixtures = _fetch_json_cached(FPL_FIXTURES_URL, "fpl_fixtures.json", ttl_minutes=30, force_refresh=force_refresh)
    if not bootstrap or not fixtures:
        return []

    id_to_team = _team_id_map(bootstrap)
    completed: list[dict[str, Any]] = []
    for fx in fixtures:
        if not fx.get("finished"):
            continue
        h_score = fx.get("team_h_score")
        a_score = fx.get("team_a_score")
        if h_score is None or a_score is None:
            continue
        completed.append(
            {
                "fixture_id": int(fx["id"]),
                "event": fx.get("event"),
                "kickoff_time": fx.get("kickoff_time"),
                "home_team": id_to_team.get(int(fx["team_h"]), ""),
                "away_team": id_to_team.get(int(fx["team_a"]), ""),
                "home_goals": int(h_score),
                "away_goals": int(a_score),
            }
        )
    return completed


def get_team_injuries(force_refresh: bool = False) -> dict[str, dict[str, Any]]:
    """Compute per-team injury counts, weighted impact scores, and key absences from FPL."""
    bootstrap = _fetch_json_cached(FPL_BOOTSTRAP_URL, "fpl_bootstrap.json", ttl_minutes=30, force_refresh=force_refresh)
    if not bootstrap:
        return {}

    id_to_team = _team_id_map(bootstrap)
    team_totals: dict[str, float] = {name: 0.0 for name in id_to_team.values()}
    elements = bootstrap.get("elements", [])

    for p in elements:
        t_name = id_to_team.get(int(p.get("team", 0)))
        if t_name:
            team_totals[t_name] += max(float(p.get("total_points", 0)), 0.0)

    injuries: dict[str, dict[str, Any]] = {
        name: {"injured_count": 0, "injury_impact_score": 0.0, "key_absences": []}
        for name in id_to_team.values()
    }

    for p in elements:
        status = p.get("status", "a")
        chance = p.get("chance_of_playing_next_round")
        if status == "a" and (chance is None or chance == 100):
            continue

        t_name = id_to_team.get(int(p.get("team", 0)))
        if not t_name:
            continue

        # Weight unavailability: 0% chance = 1.0, 25% = 0.75, 50% = 0.5, 75% = 0.25
        miss_prob = 1.0 if chance is None else max(0.0, min(1.0, (100.0 - float(chance)) / 100.0))
        if status in ("i", "s", "u", "n") and chance is None:
            miss_prob = 1.0

        pts = max(float(p.get("total_points", 0)), 1.0)
        denom = max(team_totals.get(t_name, 100.0), 100.0)
        impact = (pts / denom) * miss_prob * 10.0  # scaled 0..~2 per star player

        injuries[t_name]["injured_count"] += 1
        injuries[t_name]["injury_impact_score"] += impact
        injuries[t_name]["key_absences"].append(
            {
                "name": p.get("web_name", "Unknown"),
                "position": POS_MAP.get(int(p.get("element_type", 0)), ""),
                "status": status,
                "chance": chance,
                "news": p.get("news", ""),
                "impact": round(impact, 3),
            }
        )

    for t_name, info in injuries.items():
        info["injury_impact_score"] = round(info["injury_impact_score"], 3)
        info["key_absences"].sort(key=lambda x: x["impact"], reverse=True)
        info["key_absences"] = info["key_absences"][:6]

    return injuries
