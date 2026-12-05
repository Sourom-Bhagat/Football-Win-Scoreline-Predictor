# Football Win Predictor & Scoreline Forecaster

An end-to-end Python machine learning web application built with **Streamlit**, **Scikit-Learn**, **XGBoost**, **SciPy**, and **Plotly** that forecasts **Win / Draw / Loss probabilities**, **expected goals (xG)**, and **most likely scorelines** for the next 5 upcoming domestic and UEFA European fixtures of 16 major European football clubs.

Designed for practical matchweek analysis, the app pairs leak-free chronological modeling across 5+ seasons of Top-5 European League data with live fixture schedules, injury reports, manager head-to-head records, news sentiment, and a built-in SQLite post-match validation and retraining loop.

---

## Table of Contents

- [Practicality & Key Capabilities](#practicality--key-capabilities)
- [Supported Clubs & Competitions](#supported-clubs--competitions)
- [Web App Walkthrough](#web-app-walkthrough)
- [Machine Learning Pipeline & Benchmarks](#machine-learning-pipeline--benchmarks)
- [Project Structure](#project-structure)
- [Quick Start (Local Setup)](#quick-start-local-setup)
- [CLI Usage & Testing](#cli-usage--testing)
- [Deploying to Streamlit Community Cloud](#deploying-to-streamlit-community-cloud)
- [Contributing & License](#contributing--license)

---

## Practicality & Key Capabilities

- **One-Click Matchweek Forecasting:** Pick any supported club from the sidebar to instantly retrieve its next 5 scheduled matches across domestic league and UEFA European competitions.
- **Actionable Probabilistic & Scoreline Outputs:** View calibrated Win / Draw / Loss probabilities alongside expected goals (xG), the most probable consistent scoreline, top 3 Poisson scoreline candidates, and projected 5-match points totals.
- **Transparent Match Context:** Every fixture card includes an expandable breakdown of Last-8 form, Last-8 head-to-head history, Fantasy Premier League (FPL) injury absences, manager tenure and opponent win rate, and live Google News RSS headlines with sentiment scores.
- **Manual Manager Override:** Immediately update a club's manager and appointment date directly from the sidebar if a mid-season managerial change occurs before external sources update.
- **Built-In Post-Match Accountability:** Every prediction is automatically logged to a local SQLite database (`data/predictions.db`). Once matches finish, validate predictions against official scores, inspect Outcome Accuracy and Brier Score, export logs to CSV, and retrain the models on the latest results with one click.

---

## Supported Clubs & Competitions

### Covered Clubs (16 Top-5 European League Clubs)

| League | Clubs |
| :--- | :--- |
| **Premier League** | Arsenal, Chelsea, Liverpool, Manchester City, Manchester United, Tottenham Hotspur |
| **La Liga** | Atlético Madrid, FC Barcelona, Real Madrid |
| **Serie A** | AC Milan, AS Roma, Inter Milan, Juventus |
| **Bundesliga** | Bayern Munich, Borussia Dortmund |
| **Ligue 1** | Paris Saint-Germain |

### Covered Competitions (via ESPN Public Soccer API)

- **Domestic Leagues:** Premier League, La Liga, Serie A, Bundesliga, Ligue 1
- **European Competitions:** UEFA Champions League, UEFA Europa League, UEFA Conference League

---

## Web App Walkthrough

### Sidebar Controls
- **Club Selection:** Alphabetical selector (`A–Z`) with automatic domestic league detection.
- **Refresh Toggle:** Optional checkbox (`Refresh live fixtures, injuries & news`) to bypass local cache (`data/cache/`) and fetch fresh API/RSS data.
- **Manager Override (Optional):** Edit and persist a club's active manager and start date to `data/managers.json`.

### Tab 1: Next 5 Matches Predictor
- **5-Match Summary KPIs:** Average Win Probability, Expected Points (Probabilistic: $\sum (3 \times \text{Win\%} + 1 \times \text{Draw\%})$), Projected Points from predicted scorelines, and count of matches favored to win.
- **Interactive Probability Chart:** Grouped Plotly bar chart comparing Win %, Draw %, and Loss % across all 5 fixtures.
- **Fixture Cards & Context Expanders:** Detailed cards showing competition, venue (`HOME`/`AWAY`), kickoff time (UTC), predicted scoreline, xG, top 3 probable scorelines, and contextual log-odds adjustments.

### Tab 2: Validator & Self-Improvement
- **Check Actual Scores & Validate:** Matches `PENDING` predictions in `data/predictions.db` against completed ESPN fixtures and computes Outcome Accuracy, Exact Score Rate, Brier Score, Log Loss, and Score MAE.
- **Incorporate Results & Retrain Models:** Appends newly validated results to `data/custom_results.csv` and retrains the Win and Scoreline models on the updated dataset.
- **Export Log (CSV):** Download the full prediction and validation history directly from the UI.

### Tab 3: Model Insights & Benchmarks
- Displays the active training window, total matches, selected Win and Scoreline models, side-by-side chronological benchmark tables, and a horizontal bar chart of the **Top 15 Independent Variables** by feature importance.

---

## Machine Learning Pipeline & Benchmarks

### 1. Data Sources
- **Historical Match Results & Shot Stats:** 6 recent seasons across Top-5 European divisions (`E0`, `SP1`, `I1`, `D1`, `F1`) from `football-data.co.uk`, supplemented by completed current-season fixtures from ESPN and validated results in `data/custom_results.csv`.
- **Upcoming & Completed Fixtures:** ESPN Public Soccer API (`src/data/espn_client.py`).
- **Player Injuries & Availability Impact:** Official Fantasy Premier League (FPL) API (`src/data/fpl_client.py`), with news-based injury fallback for non-Premier League clubs.
- **Manager Records:** Auto-synced Premier League appointments from Wikipedia (`src/data/managers.py`) plus curated defaults and UI overrides.
- **Club News & Sentiment:** Google News RSS (`src/data/news_scraper.py`) with lexicon polarity scoring and event flags (new manager, new signing, ownership change, injury alert).

### 2. Chronological, Leak-Free Feature Engineering (`34` Features)
All features in `src/features/feature_builder.py` are computed strictly from matches played **before** each fixture's kickoff date:
- **Dynamic Elo Ratings:** `home_elo`, `away_elo`, `elo_diff` (with home-advantage offset and goal-difference multiplier)
- **Last-8 Overall & Venue Form:** W/D/L counts, PPG, goals for/against, shots, shots on target, and home/away venue PPG
- **Last-8 Head-to-Head:** Home win rate, draw rate, away win rate, average goal difference, average total goals, and meeting count
- **Schedule & Season Strength:** Rest days (`home_rest_days`, `away_rest_days`, `rest_days_diff`) and season-to-date PPG

### 3. Dual-Model Architecture & Latest Chronological Benchmarks
Models are trained chronologically with an 80/20 time-ordered split (`9,550` rows from `2021-08-14` to `2026-12-05`: `7,640` train / `1,910` test, after dropping 30 warm-up matches) and probability calibration (`CalibratedClassifierCV` with `TimeSeriesSplit`):

**Win Probability Candidates** *(selected by lowest Log Loss)*

| Model | Log Loss | Brier Score | Accuracy |
| :--- | :---: | :---: | :---: |
| **LogisticRegression** *(Selected)* | **0.9842** | **0.5853** | 0.5257 |
| RandomForestClassifier | 0.9891 | 0.5892 | **0.5319** |
| XGBClassifier | 0.9898 | 0.5896 | 0.5257 |

**Scoreline (Expected Goals) Candidates** *(selected by lowest Avg MAE)*

| Model | Home MAE | Away MAE | Avg MAE | Exact Score Rate |
| :--- | :---: | :---: | :---: | :---: |
| **RidgeRegression** *(Selected)* | **0.9770** | **0.8782** | **0.9276** | **0.1267** |
| RandomForestRegressor | 0.9840 | 0.8812 | 0.9326 | 0.1204 |
| PoissonHistGradientBoosting | 0.9896 | 0.8817 | 0.9356 | 0.1147 |

At inference time, `src/models/predict.py` applies bounded log-odds and expected-goal adjustments from live injury impact, manager H2H win rate, and news sentiment, then computes the joint Poisson scoreline grid (`0–6` goals per side).

---

## Project Structure

```text
Football Win Predictor/
├── app.py                          # Streamlit web application (Predictor, Validator, Insights)
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── CONTRIBUTING.md                 # Guidelines for extending clubs, features, and tests
├── LICENSE                         # MIT License
├── data/
│   ├── custom_results.csv          # Validated match results incorporated into training
│   ├── managers.json               # Club manager registry & tenure start dates
│   ├── predictions.db              # Local SQLite prediction log (git-ignored)
│   └── cache/                      # Cached API/CSV/RSS responses (git-ignored)
├── models/
│   ├── win_model.joblib            # Trained & calibrated win probability model
│   ├── home_goals_model.joblib     # Trained home expected-goals regressor
│   ├── away_goals_model.joblib     # Trained away expected-goals regressor
│   └── metadata.json               # Training window, benchmarks, and feature importances
├── src/
│   ├── data/
│   │   ├── espn_client.py          # ESPN schedules & completed matches (Top 5 + UEFA)
│   │   ├── fpl_client.py           # FPL injuries & weighted availability impact
│   │   ├── historical_loader.py    # football-data.co.uk loader + custom result merging
│   │   ├── managers.py             # Wikipedia manager sync, overrides, and H2H stats
│   │   ├── news_scraper.py         # Google News RSS scraper & sentiment scorer
│   │   └── team_mapping.py         # Canonical club names, aliases, and league mappings
│   ├── features/
│   │   └── feature_builder.py      # 34 chronological, leak-free match features
│   ├── models/
│   │   ├── train.py                # Chronological benchmarking, calibration & persistence
│   │   └── predict.py              # Inference engine, context shifts & Poisson scorelines
│   └── validator/
│       └── validator.py            # SQLitePredictionStore & continuous retraining loop
└── tests/
    ├── test_features.py            # Leak-free & rolling window unit tests
    ├── test_models.py              # Club catalog, Poisson grid & context shift tests
    └── test_validator.py           # SQLite prediction logging & scoring tests
```

---

## Quick Start (Local Setup)

### Prerequisites
- **Python 3.10+** (tested on Python 3.13)
- Internet access for initial historical CSV downloads and live fixture/injury/news updates (cached responses in `data/cache/` provide offline fallback once populated)

### Installation & Launch

```bash
# 1. Clone the repository
git clone <your-github-repo-url>
cd "Football Win Predictor"

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Retrain models locally with the latest match data
python -m src.models.train

# 5. Launch the Streamlit web app
streamlit run app.py
```

The pre-trained artifacts in `models/` allow you to run `streamlit run app.py` immediately after installing dependencies. If `models/` artifacts are absent, the app automatically triggers `train_and_evaluate()` on first prediction.

---

## CLI Usage & Testing

### Predict from the Command Line

```bash
python -m src.models.predict --team "Arsenal" --limit 5
```

### Run the Test Suite

Run tests using Python's module flag so the repository root is on `sys.path`:

```bash
python -m pytest -v
```

---

## Deploying to Streamlit Community Cloud

1. Push the repository (including `app.py`, `requirements.txt`, `src/`, `models/`, `data/managers.json`, and `data/custom_results.csv`) to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io), connect your GitHub repository, and set `app.py` as the main file path.
3. *(Optional for Cloud Persistence)*: Because Streamlit Community Cloud uses an ephemeral filesystem, swap `SQLitePredictionStore` in `src/validator/validator.py` with a managed PostgreSQL/Supabase backend configured via `.streamlit/secrets.toml` if you want prediction logs to persist across app restarts.

---

## Contributing & License

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for instructions on adding clubs, expanding competitions, and running tests.

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

> **Disclaimer:** Match probabilities and scorelines are statistical estimates generated for educational, analytical, and portfolio purposes only.
