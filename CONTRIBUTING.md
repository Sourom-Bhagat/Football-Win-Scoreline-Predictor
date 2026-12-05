# Contributing to Football Win Predictor & Scoreline Forecaster

Thank you for your interest in contributing! This guide covers how the repository is organized and how to safely extend clubs, data sources, features, and tests.

## Development Setup

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python -m pytest -v
```

## Common Ways to Contribute

### 1. Adding a New Club
To add a club from one of the Top 5 European Leagues:
1. Add the canonical club name to `TOP_POPULAR_CLUBS`, `CLUB_LEAGUE`, and `FULL_CLUB_NAMES` in `src/data/team_mapping.py`, along with any API/CSV aliases in `TEAM_ALIASES`.
2. Add the club's domestic league slug and ESPN team ID to `CLUB_ESPN_INFO` in `src/data/espn_client.py`.
3. Add a default manager entry in `DEFAULT_MANAGERS` in `src/data/managers.py` (and `data/managers.json`).
4. Run `python -m pytest -v` to verify `test_top_popular_clubs_alphabetical_and_top5` passes.

### 2. Adding New Features
- Keep all training features in `src/features/feature_builder.py` strictly chronological: compute state using only matches played **before** `match_date` (`_extract_feature_row` before `_advance_state`).
- Register new feature names in `FEATURE_COLUMNS` and retrain via `python -m src.models.train` to regenerate `models/*.joblib` and `models/metadata.json`.
- Verify zero future leakage with `tests/test_features.py`.

### 3. Pull Request Checklist
- [ ] All unit tests pass (`python -m pytest -v`).
- [ ] New clubs or features include corresponding test coverage in `tests/`.
- [ ] No local caches (`data/cache/`), SQLite databases (`data/predictions.db`), or `.streamlit/secrets.toml` are committed.
- [ ] Documentation in `README.md` is updated if UI tabs, CLI flags, or supported competitions change.
