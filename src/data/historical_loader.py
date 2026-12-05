"""Historical Top-5 European Leagues match loader using football-data.co.uk and ESPN API."""

from __future__ import annotations

import io
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from src.data.team_mapping import normalize_team_name

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
CUSTOM_RESULTS_PATH = PROJECT_ROOT / "data" / "custom_results.csv"

FOOTBALL_DATA_URL = "https://www.football-data.co.uk/mmz4281/{season_code}/{league_code}.csv"
LEAGUE_CODES: tuple[str, ...] = ("E0", "SP1", "I1", "D1", "F1")
USER_AGENT = "Top5ClubWinPredictor/1.0 (+https://github.com)"


def get_recent_season_codes(num_seasons: int = 6, ref_date: Optional[datetime] = None) -> list[str]:
    """Return season codes like ['2122', '2223', ..., '2627'] for the last N seasons."""
    now = ref_date or datetime.now()
    current_start_year = now.year if now.month >= 8 else now.year - 1
    codes: list[str] = []
    for offset in range(num_seasons - 1, -1, -1):
        y1 = (current_start_year - offset) % 100
        y2 = (current_start_year - offset + 1) % 100
        codes.append(f"{y1:02d}{y2:02d}")
    return codes


def _download_season_csv(
    league_code: str,
    season_code: str,
    is_current: bool,
    cache_ttl_hours: int = 12,
) -> Optional[pd.DataFrame]:
    """Download a single league-season CSV from football-data.co.uk with local caching."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{league_code}_{season_code}.csv"

    use_cache = False
    if cache_file.exists():
        if not is_current:
            use_cache = True
        else:
            age_hours = (time.time() - cache_file.stat().st_mtime) / 3600.0
            if age_hours < cache_ttl_hours:
                use_cache = True

    if use_cache:
        try:
            return pd.read_csv(cache_file, encoding="utf-8", on_bad_lines="skip")
        except Exception:
            pass

    url = FOOTBALL_DATA_URL.format(season_code=season_code, league_code=league_code)
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=20)
        if resp.status_code == 200 and len(resp.text) > 100:
            cache_file.write_text(resp.text, encoding="utf-8")
            return pd.read_csv(io.StringIO(resp.text), on_bad_lines="skip")
    except Exception:
        if cache_file.exists():
            try:
                return pd.read_csv(cache_file, encoding="utf-8", on_bad_lines="skip")
            except Exception:
                return None
    return None


def _parse_football_data_df(df: pd.DataFrame, season_code: str) -> pd.DataFrame:
    """Standardize columns from a football-data.co.uk DataFrame."""
    required = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}
    if not required.issubset(df.columns):
        return pd.DataFrame()

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    out["season"] = season_code
    out["home_team"] = df["HomeTeam"].astype(str).map(normalize_team_name)
    out["away_team"] = df["AwayTeam"].astype(str).map(normalize_team_name)
    out["home_goals"] = pd.to_numeric(df["FTHG"], errors="coerce")
    out["away_goals"] = pd.to_numeric(df["FTAG"], errors="coerce")
    out["result"] = df["FTR"].astype(str).str.strip()

    optional_map = {
        "HS": "home_shots",
        "AS": "away_shots",
        "HST": "home_sot",
        "AST": "away_sot",
        "HC": "home_corners",
        "AC": "away_corners",
        "HY": "home_yellow",
        "AY": "away_yellow",
        "HR": "home_red",
        "AR": "away_red",
    }
    for src_col, dst_col in optional_map.items():
        if src_col in df.columns:
            out[dst_col] = pd.to_numeric(df[src_col], errors="coerce")
        else:
            out[dst_col] = pd.NA

    out = out.dropna(subset=["date", "home_team", "away_team", "home_goals", "away_goals"])
    out = out[out["result"].isin(["H", "D", "A"])].copy()
    out["home_goals"] = out["home_goals"].astype(int)
    out["away_goals"] = out["away_goals"].astype(int)
    return out


def load_historical_matches(
    num_seasons: int = 6,
    include_live_completed: bool = True,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load 5+ years of Top-5 European League matches sorted chronologically."""
    season_codes = get_recent_season_codes(num_seasons=num_seasons)
    frames: list[pd.DataFrame] = []

    for league_code in LEAGUE_CODES:
        for idx, code in enumerate(season_codes):
            is_current = idx == len(season_codes) - 1
            ttl = 0 if (force_refresh and is_current) else 12
            raw = _download_season_csv(league_code, code, is_current=is_current, cache_ttl_hours=ttl)
            if raw is not None and not raw.empty:
                parsed = _parse_football_data_df(raw, code)
                if not parsed.empty:
                    frames.append(parsed)

    if include_live_completed:
        try:
            from src.data.espn_client import get_completed_fixtures_multi

            espn_done = get_completed_fixtures_multi(force_refresh=force_refresh)
            if espn_done:
                espn_df = pd.DataFrame(espn_done)
                espn_df["date"] = pd.to_datetime(espn_df["kickoff_time"], errors="coerce").dt.tz_localize(None).dt.normalize()
                espn_df["season"] = season_codes[-1]
                espn_df = espn_df.dropna(subset=["date", "home_team", "away_team", "home_goals", "away_goals"])
                if not espn_df.empty:
                    espn_df["home_goals"] = espn_df["home_goals"].astype(int)
                    espn_df["away_goals"] = espn_df["away_goals"].astype(int)
                    espn_df["result"] = espn_df.apply(
                        lambda r: "H" if r["home_goals"] > r["away_goals"] else ("A" if r["away_goals"] > r["home_goals"] else "D"),
                        axis=1,
                    )
                    frames.append(
                        espn_df[["date", "season", "home_team", "away_team", "home_goals", "away_goals", "result"]]
                    )
        except Exception:
            pass

    if CUSTOM_RESULTS_PATH.exists():
        try:
            custom_df = pd.read_csv(CUSTOM_RESULTS_PATH)
            custom_df["date"] = pd.to_datetime(custom_df["date"], errors="coerce")
            custom_df = custom_df.dropna(subset=["date", "home_team", "away_team", "home_goals", "away_goals"])
            if not custom_df.empty:
                frames.append(custom_df)
        except Exception:
            pass

    if not frames:
        return pd.DataFrame(
            columns=["date", "season", "home_team", "away_team", "home_goals", "away_goals", "result"]
        )

    combined = pd.concat(frames, ignore_index=True)
    combined["date_key"] = combined["date"].dt.strftime("%Y-%m-%d")
    combined = combined.sort_values(["date", "home_team", "away_team"])
    combined = combined.drop_duplicates(subset=["date_key", "home_team", "away_team"], keep="first")
    combined = combined.drop(columns=["date_key"]).reset_index(drop=True)
    return combined


def append_validated_results(new_matches: list[dict]) -> int:
    """Append newly validated match results to custom_results.csv for immediate incorporation."""
    if not new_matches:
        return 0

    CUSTOM_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(new_matches)
    new_df["date"] = pd.to_datetime(new_df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    new_df["home_team"] = new_df["home_team"].map(normalize_team_name)
    new_df["away_team"] = new_df["away_team"].map(normalize_team_name)
    new_df["home_goals"] = new_df["home_goals"].astype(int)
    new_df["away_goals"] = new_df["away_goals"].astype(int)
    new_df["result"] = new_df.apply(
        lambda r: "H" if r["home_goals"] > r["away_goals"] else ("A" if r["away_goals"] > r["home_goals"] else "D"),
        axis=1,
    )
    if "season" not in new_df.columns:
        new_df["season"] = get_recent_season_codes(1)[0]

    if CUSTOM_RESULTS_PATH.exists():
        existing = pd.read_csv(CUSTOM_RESULTS_PATH)
        merged = pd.concat([existing, new_df], ignore_index=True)
    else:
        merged = new_df

    merged = merged.drop_duplicates(subset=["date", "home_team", "away_team"], keep="last")
    merged.to_csv(CUSTOM_RESULTS_PATH, index=False)
    return len(new_df)
