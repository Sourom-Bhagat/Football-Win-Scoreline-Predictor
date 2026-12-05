"""Google News RSS scraper for contextual Premier League club news."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import feedparser
import requests

from src.data.team_mapping import get_full_club_name, normalize_team_name

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "cache"

GOOGLE_NEWS_RSS = "https://news.google.com/rss/search?q={query}&hl=en-GB&gl=GB&ceid=GB:en"
USER_AGENT = "PremierLeagueWinPredictor/1.0"

POSITIVE_WORDS = {
    "win", "wins", "victory", "unbeaten", "boost", "returns", "fit", "signing",
    "signed", "signs", "impressive", "thrash", "dominates", "confident", "surge",
    "clean sheet", "contract", "extension", "strong", "comeback", "momentum",
}
NEGATIVE_WORDS = {
    "loss", "lose", "lost", "defeat", "injury", "injured", "ruled out", "sacked",
    "crisis", "slump", "struggle", "struggling", "blow", "setback", "suspended",
    "ban", "relegation", "poor", "dismal", "concern", "doubt", "sidelined", "chaos",
}

EVENT_KEYWORDS = {
    "new_manager": ["new manager", "appointed", "sacked", "head coach", "interim", "part ways", "replaces"],
    "new_signing": ["signing", "signs", "signed", "transfer", "loan", "joins", "deal agreed"],
    "ownership_change": ["ownership", "takeover", "new owner", "board", "chairman", "sporting director", "leadership"],
    "injury_alert": ["injury", "injured", "ruled out", "sidelined", "hamstring", "acl", "fitness", "doubt"],
}


def _score_headline(title: str) -> float:
    """Compute a simple lexicon polarity score in [-1, 1] for a headline."""
    lower = title.lower()
    pos = sum(1 for w in POSITIVE_WORDS if w in lower)
    neg = sum(1 for w in NEGATIVE_WORDS if w in lower)
    total = pos + neg
    if total == 0:
        return 0.0
    return (pos - neg) / float(total)


def get_team_news(team: str, max_items: int = 8, ttl_minutes: int = 60, force_refresh: bool = False) -> dict[str, Any]:
    """Fetch recent Google News RSS headlines and contextual event flags for a club."""
    canonical = normalize_team_name(team)
    full_name = get_full_club_name(canonical)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_slug = canonical.lower().replace(" ", "_").replace("'", "")
    cache_path = CACHE_DIR / f"news_{safe_slug}.json"

    if not force_refresh and cache_path.exists():
        age_mins = (time.time() - cache_path.stat().st_mtime) / 60.0
        if age_mins < ttl_minutes:
            try:
                return json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                pass

    query = quote_plus(f'"{full_name}" (football OR soccer) (injury OR signing OR manager OR ownership OR form)')
    url = GOOGLE_NEWS_RSS.format(query=query)

    headlines: list[dict[str, str]] = []
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=12)
        if resp.status_code == 200:
            feed = feedparser.parse(resp.text)
            for entry in feed.entries[:max_items]:
                headlines.append(
                    {
                        "title": entry.get("title", ""),
                        "link": entry.get("link", ""),
                        "published": entry.get("published", ""),
                    }
                )
    except Exception:
        if cache_path.exists():
            try:
                return json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                pass

    events = {k: 0 for k in EVENT_KEYWORDS}
    sentiments: list[float] = []
    for item in headlines:
        lower = item["title"].lower()
        sentiments.append(_score_headline(lower))
        for flag, kws in EVENT_KEYWORDS.items():
            if any(kw in lower for kw in kws):
                events[flag] = 1

    avg_sentiment = round(sum(sentiments) / len(sentiments), 3) if sentiments else 0.0
    result = {
        "team": canonical,
        "headlines": headlines,
        "news_sentiment_score": avg_sentiment,
        "new_manager_news": events["new_manager"],
        "new_signing_news": events["new_signing"],
        "ownership_change_news": events["ownership_change"],
        "injury_news": events["injury_alert"],
    }

    if headlines:
        try:
            cache_path.write_text(json.dumps(result), encoding="utf-8")
        except Exception:
            pass

    return result
