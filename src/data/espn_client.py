"""ESPN Public Soccer API client for Top-5 Domestic Leagues & UEFA European Competitions."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import requests

from src.data.team_mapping import normalize_team_name

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
USER_AGENT = "Top5ClubWinPredictor/1.0"

COMPETITIONS: dict[str, str] = {
    "eng.1": "Premier League",
    "esp.1": "La Liga",
    "ita.1": "Serie A",
    "ger.1": "Bundesliga",
    "fra.1": "Ligue 1",
    "uefa.champions": "UEFA Champions League",
    "uefa.europa": "UEFA Europa League",
    "uefa.europa.conf": "UEFA Conference League",
}

EUROPEAN_SLUGS = ("uefa.champions", "uefa.europa", "uefa.europa.conf")

CLUB_ESPN_INFO: dict[str, tuple[str, str]] = {
    "AC Milan": ("ita.1", "103"),
    "Arsenal": ("eng.1", "359"),
    "AS Roma": ("ita.1", "104"),
    "Atlético Madrid": ("esp.1", "1068"),
    "Bayern Munich": ("ger.1", "132"),
    "Borussia Dortmund": ("ger.1", "124"),
    "Chelsea": ("eng.1", "363"),
    "FC Barcelona": ("esp.1", "83"),
    "Inter Milan": ("ita.1", "110"),
    "Juventus": ("ita.1", "111"),
    "Liverpool": ("eng.1", "364"),
    "Manchester City": ("eng.1", "382"),
    "Manchester United": ("eng.1", "360"),
    "Paris Saint-Germain": ("fra.1", "160"),
    "Real Madrid": ("esp.1", "86"),
    "Tottenham Hotspur": ("eng.1", "367"),
}

ESPN_SCHEDULE_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/teams/{team_id}/schedule"


def _fetch_team_schedule(
    slug: str,
    team_id: str,
    upcoming: bool,
    ttl_minutes: int = 30,
    force_refresh: bool = False,
) -> Optional[dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mode = "upcoming" if upcoming else "results"
    cache_path = CACHE_DIR / f"espn_{slug}_{team_id}_{mode}.json"

    if not force_refresh and cache_path.exists():
        age_mins = (time.time() - cache_path.stat().st_mtime) / 60.0
        if age_mins < ttl_minutes:
            try:
                return json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                pass

    params = {"fixture": "true"} if upcoming else {}
    try:
        resp = requests.get(
            ESPN_SCHEDULE_URL.format(slug=slug, team_id=team_id),
            params=params,
            headers={"User-Agent": USER_AGENT},
            timeout=15,
        )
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


def _parse_schedule_event(ev: dict[str, Any], comp_name: str, slug: str) -> Optional[dict[str, Any]]:
    comps = ev.get("competitions", [])
    if not comps:
        return None
    comp = comps[0]
    competitors = comp.get("competitors", [])
    if len(competitors) != 2:
        return None

    home_c = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
    away_c = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])

    home_team = normalize_team_name(home_c.get("team", {}).get("displayName", ""))
    away_team = normalize_team_name(away_c.get("team", {}).get("displayName", ""))

    status_obj = comp.get("status", {}).get("type", {})
    completed = bool(status_obj.get("completed", False))
    state = status_obj.get("state", "pre")

    def _extract_score(c_obj: dict[str, Any]) -> Optional[int]:
        sc = c_obj.get("score")
        if isinstance(sc, dict):
            val = sc.get("value")
            return int(val) if val is not None else None
        if sc is not None and str(sc).isdigit():
            return int(sc)
        return None

    h_score = _extract_score(home_c) if completed else None
    a_score = _extract_score(away_c) if completed else None

    return {
        "fixture_id": int(ev["id"]),
        "competition": comp_name,
        "competition_slug": slug,
        "event": comp.get("matchday") or ev.get("week", {}).get("number") or "",
        "kickoff_time": ev.get("date", ""),
        "home_team": home_team,
        "away_team": away_team,
        "completed": completed,
        "state": state,
        "home_goals": h_score,
        "away_goals": a_score,
    }


def get_upcoming_fixtures_multi(
    team: str,
    limit: int = 5,
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    """Return the next `limit` scheduled matches for `team` across domestic + European competitions."""
    canonical = normalize_team_name(team)
    info = CLUB_ESPN_INFO.get(canonical)
    if not info:
        return []

    dom_slug, team_id = info
    slugs_to_query = [dom_slug, *EUROPEAN_SLUGS]

    upcoming: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    for slug in slugs_to_query:
        comp_name = COMPETITIONS.get(slug, slug)
        data = _fetch_team_schedule(slug, team_id, upcoming=True, ttl_minutes=30, force_refresh=force_refresh)
        if not data:
            continue
        for ev in data.get("events", []):
            parsed = _parse_schedule_event(ev, comp_name, slug)
            if not parsed or parsed["completed"]:
                continue
            if parsed["fixture_id"] in seen_ids:
                continue
            if canonical not in (parsed["home_team"], parsed["away_team"]):
                continue
            seen_ids.add(parsed["fixture_id"])
            is_home = canonical == parsed["home_team"]
            upcoming.append(
                {
                    **parsed,
                    "is_home": is_home,
                    "opponent": parsed["away_team"] if is_home else parsed["home_team"],
                }
            )

    upcoming.sort(key=lambda x: x["kickoff_time"])
    return upcoming[:limit]


def get_completed_fixtures_multi(
    teams: Optional[list[str]] = None,
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    """Return completed matches across domestic + European competitions for catalog clubs."""
    target_teams = [normalize_team_name(t) for t in teams] if teams else list(CLUB_ESPN_INFO.keys())
    completed: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    for team in target_teams:
        info = CLUB_ESPN_INFO.get(team)
        if not info:
            continue
        dom_slug, team_id = info
        for slug in [dom_slug, *EUROPEAN_SLUGS]:
            comp_name = COMPETITIONS.get(slug, slug)
            data = _fetch_team_schedule(slug, team_id, upcoming=False, ttl_minutes=30, force_refresh=force_refresh)
            if not data:
                continue
            for ev in data.get("events", []):
                parsed = _parse_schedule_event(ev, comp_name, slug)
                if not parsed or not parsed["completed"]:
                    continue
                if parsed["home_goals"] is None or parsed["away_goals"] is None:
                    continue
                if parsed["fixture_id"] in seen_ids:
                    continue
                seen_ids.add(parsed["fixture_id"])
                completed.append(parsed)

    completed.sort(key=lambda x: x["kickoff_time"])
    return completed
