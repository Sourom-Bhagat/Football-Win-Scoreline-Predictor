"""Premier League Win Predictor — Streamlit Web Application."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data.managers import load_managers, save_manager_override
from src.data.team_mapping import CLUB_LEAGUE, TOP_POPULAR_CLUBS
from src.models.predict import load_trained_artifacts, predict_next_matches
from src.validator.validator import SQLitePredictionStore

st.set_page_config(
    page_title="European Club Win Predictor",
    page_icon="⚽",
    layout="wide",
)

st.title("⚽ Football Win Predictor & Scoreline Forecaster")
st.caption(
    "Dual-model ML predictor covering the world's most-followed clubs in the Top 5 European Leagues "
    "(Premier League, La Liga, Serie A, Bundesliga, Ligue 1) across domestic & UEFA European matches."
)

store = SQLitePredictionStore()

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Club Selection")
    teams = TOP_POPULAR_CLUBS
    selected_team = st.selectbox("Choose a club (Top 5 Leagues, A–Z)", teams, index=0)
    st.caption(f"Domestic League: **{CLUB_LEAGUE.get(selected_team, '')}**")
    force_refresh = st.checkbox("Refresh live fixtures, injuries & news", value=False)
    predict_clicked = st.button("Predict Next 5 Matches", type="primary", use_container_width=True)

    st.divider()
    with st.expander("Manager Override (Optional)"):
        managers_reg = load_managers()
        curr_mgr = managers_reg.get(selected_team, {"manager": "", "start_date": "2024-06-01"})
        mgr_name = st.text_input("Current Manager", value=curr_mgr.get("manager", ""))
        mgr_start = st.text_input("Start Date (YYYY-MM-DD)", value=curr_mgr.get("start_date", "2024-06-01"))
        if st.button("Save Manager Info", use_container_width=True):
            save_manager_override(selected_team, mgr_name, mgr_start)
            st.success(f"Updated manager for {selected_team} to {mgr_name}.")

if "predictions" not in st.session_state:
    st.session_state["predictions"] = None
if "predicted_team" not in st.session_state:
    st.session_state["predicted_team"] = None

if predict_clicked:
    with st.spinner(f"Gathering 5-year history, injuries, manager H2H & news for {selected_team}..."):
        preds = predict_next_matches(selected_team, limit=5, force_refresh=force_refresh)
        store.log_predictions(preds)
        st.session_state["predictions"] = preds
        st.session_state["predicted_team"] = selected_team

tab_pred, tab_val, tab_insights = st.tabs(
    ["🔮 Next 5 Matches Predictor", "✅ Validator & Self-Improvement", "📊 Model Insights & Benchmarks"]
)

# --- Tab 1: Predictor ---
with tab_pred:
    preds = st.session_state.get("predictions")
    pred_team = st.session_state.get("predicted_team")

    if not preds:
        st.info("Select a Premier League club in the sidebar and click **Predict Next 5 Matches**.")
    else:
        st.subheader(f"Next {len(preds)} Fixtures for {pred_team}")

        avg_win = sum(p["team_win_prob"] for p in preds) / len(preds)
        exp_pts = sum(3.0 * p["team_win_prob"] + 1.0 * p["team_draw_prob"] for p in preds)
        scoreline_pts = sum(
            3
            if (
                (p["is_home"] and p["predicted_home_goals"] > p["predicted_away_goals"])
                or (not p["is_home"] and p["predicted_away_goals"] > p["predicted_home_goals"])
            )
            else (1 if p["predicted_home_goals"] == p["predicted_away_goals"] else 0)
            for p in preds
        )
        likely_wins = sum(
            1 for p in preds if p["team_win_prob"] >= max(p["team_draw_prob"], p["team_loss_prob"])
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Avg Win Probability", f"{avg_win:.1%}")
        c2.metric(
            "Expected Points (Probabilistic)",
            f"{exp_pts:.1f} / {3 * len(preds)}",
            help="Weighted average across all outcomes: Σ (3 × Win% + 1 × Draw%)",
        )
        c3.metric(
            "Projected Points (Scorelines)",
            f"{scoreline_pts} / {3 * len(preds)}",
            help="Points if each match finishes with its Predicted Scoreline",
        )
        c4.metric("Favored to Win", f"{likely_wins} of {len(preds)} matches")

        # Probability Chart
        chart_df = pd.DataFrame(
            [
                {
                    "Match": f"{'vs' if p['is_home'] else '@'} {p['opponent']}",
                    "Win %": round(p["team_win_prob"] * 100, 1),
                    "Draw %": round(p["team_draw_prob"] * 100, 1),
                    "Loss %": round(p["team_loss_prob"] * 100, 1),
                }
                for p in preds
            ]
        )
        fig = go.Figure(
            data=[
                go.Bar(name="Win %", x=chart_df["Match"], y=chart_df["Win %"], marker_color="#16a34a"),
                go.Bar(name="Draw %", x=chart_df["Match"], y=chart_df["Draw %"], marker_color="#94a3b8"),
                go.Bar(name="Loss %", x=chart_df["Match"], y=chart_df["Loss %"], marker_color="#dc2626"),
            ]
        )
        fig.update_layout(
            barmode="group",
            yaxis_title="Probability (%)",
            yaxis_range=[0, 100],
            height=340,
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Match Cards
        for idx, p in enumerate(preds, start=1):
            venue_label = "HOME" if p["is_home"] else "AWAY"
            kickoff_str = str(p["kickoff_time"]).replace("T", " ").replace("Z", " UTC")
            with st.container(border=True):
                col_a, col_b, col_c, col_d = st.columns([2.2, 1.5, 1.5, 1.8])
                with col_a:
                    st.markdown(f"### {idx}. {p['home_team']} vs {p['away_team']}")
                    comp_label = p.get("competition") or "Match"
                    st.caption(f"**{comp_label}** • {venue_label} for {pred_team} • {kickoff_str}")
                with col_b:
                    st.metric(f"{pred_team} Win Prob", f"{p['team_win_prob']:.1%}")
                    st.caption(f"Draw: {p['team_draw_prob']:.1%} | Loss: {p['team_loss_prob']:.1%}")
                with col_c:
                    st.metric("Predicted Scoreline", p["predicted_scoreline"])
                    st.caption(f"xG: {p['expected_home_goals']} - {p['expected_away_goals']}")
                with col_d:
                    top3 = ", ".join(f"{s['scoreline']} ({s['prob']:.0%})" for s in p["top_scorelines"])
                    st.markdown("**Top Probable Scorelines**")
                    st.caption(top3)

                with st.expander("Context: Form (Last 8), H2H (Last 8), Injuries, Manager & News"):
                    feats = p["features"]
                    m1, m2, m3 = st.columns(3)
                    with m1:
                        st.markdown("**Last 8 Matches Form**")
                        st.write(
                            f"- **{p['home_team']}**: {int(feats['home_form_wins_8'])}W-"
                            f"{int(feats['home_form_draws_8'])}D-{int(feats['home_form_losses_8'])}L "
                            f"({feats['home_form_ppg_8']:.2f} PPG)"
                        )
                        st.write(
                            f"- **{p['away_team']}**: {int(feats['away_form_wins_8'])}W-"
                            f"{int(feats['away_form_draws_8'])}D-{int(feats['away_form_losses_8'])}L "
                            f"({feats['away_form_ppg_8']:.2f} PPG)"
                        )
                        st.markdown("**Last 8 Head-to-Head**")
                        st.write(
                            f"Meetings: {int(feats['h2h_meetings_count'])} | "
                            f"{p['home_team']} Win: {feats['h2h_home_win_rate_8']:.0%} | "
                            f"Draw: {feats['h2h_draw_rate_8']:.0%}"
                        )

                    with m2:
                        st.markdown("**Manager Matchup**")
                        hm = p["home_manager"]
                        am = p["away_manager"]
                        st.write(
                            f"- **{p['home_team']}**: {hm['manager']} "
                            f"(Win vs Opp: {hm['manager_win_pct_vs_opp']:.0%}, "
                            f"{'New Manager' if hm['is_new_manager'] else f'{hm['manager_matches']} matches'})"
                        )
                        st.write(
                            f"- **{p['away_team']}**: {am['manager']} "
                            f"(Win vs Opp: {am['manager_win_pct_vs_opp']:.0%}, "
                            f"{'New Manager' if am['is_new_manager'] else f'{am['manager_matches']} matches'})"
                        )
                        st.markdown("**Contextual Log-Odds Shift**")
                        adj = p["context_adjustments"]
                        st.caption(
                            f"Injury: {adj['injury_shift']:+.3f} | Manager H2H: {adj['manager_h2h_shift']:+.3f} | "
                            f"News: {adj['news_sentiment_shift']:+.3f}"
                        )

                    with m3:
                        st.markdown("**Key Injuries (FPL)**")
                        for side_name, inj_data in [(p["home_team"], p["home_injuries"]), (p["away_team"], p["away_injuries"])]:
                            absences = ", ".join(a["name"] for a in inj_data.get("key_absences", [])[:3]) or "None reported"
                            st.write(f"- **{side_name}** ({inj_data['injured_count']} flagged): {absences}")

                    st.markdown("**Recent News Headlines (Google News RSS)**")
                    n_col1, n_col2 = st.columns(2)
                    with n_col1:
                        st.caption(f"{p['home_team']} (Sentiment: {p['home_news']['news_sentiment_score']:+.2f})")
                        for item in p["home_news"].get("headlines", [])[:3]:
                            st.markdown(f"- [{item['title']}]({item['link']})")
                    with n_col2:
                        st.caption(f"{p['away_team']} (Sentiment: {p['away_news']['news_sentiment_score']:+.2f})")
                        for item in p["away_news"].get("headlines", [])[:3]:
                            st.markdown(f"- [{item['title']}]({item['link']})")

# --- Tab 2: Validator ---
with tab_val:
    st.subheader("Post-Match Validator & Continuous Learning")
    st.write(
        "Every prediction generated in Tab 1 is logged locally to `data/predictions.db`. "
        "After matches finish, validate against official scores and retrain the models."
    )

    b1, b2, b3 = st.columns([1.2, 1.5, 1.0])
    with b1:
        if st.button("Check Actual Scores & Validate", use_container_width=True):
            with st.spinner("Checking completed Premier League scores..."):
                res = store.validate_completed_matches()
                st.success(f"Validated {res['newly_validated_count']} newly completed match(es).")
    with b2:
        if st.button("Incorporate Results & Retrain Models", type="primary", use_container_width=True):
            with st.spinner("Validating scores, updating Elo/form, and retraining ML models..."):
                out = store.incorporate_and_retrain()
                st.success(
                    f"Validated {out['validation']['newly_validated_count']} match(es) and retrained on "
                    f"{out['training_metadata']['total_matches']} historical matches."
                )

    summary = store.get_summary_metrics()
    all_df = store.get_all_predictions()

    with b3:
        if not all_df.empty:
            st.download_button(
                "Export Log (CSV)",
                data=all_df.to_csv(index=False),
                file_name="pl_prediction_log.csv",
                mime="text/csv",
                use_container_width=True,
            )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Logged", summary.get("total", 0))
    k2.metric("Pending", summary.get("pending", 0))
    k3.metric("Validated", summary.get("validated", 0))
    k4.metric("Outcome Accuracy", f"{summary.get('outcome_accuracy', 0.0):.1%}" if summary.get("validated") else "N/A")
    k5.metric("Avg Brier Score", f"{summary.get('avg_brier_score', 0.0):.3f}" if summary.get("validated") else "N/A")

    if not all_df.empty:
        display_cols = [
            "kickoff_time", "home_team", "away_team",
            "pred_home_win", "pred_draw", "pred_away_win",
            "pred_home_goals", "pred_away_goals",
            "actual_home_goals", "actual_away_goals",
            "status", "outcome_correct", "brier_score", "score_mae",
        ]
        st.dataframe(all_df[display_cols], use_container_width=True, hide_index=True)
    else:
        st.info("No predictions logged yet. Generate predictions in Tab 1 to start tracking.")

# --- Tab 3: Model Insights ---
with tab_insights:
    st.subheader("Chronological Model Benchmarks & Independent Variables")
    _, _, _, meta = load_trained_artifacts()

    st.write(
        f"**Training Window:** {meta['date_range']['start']} to {meta['date_range']['end']} "
        f"({meta['total_matches']} matches) | "
        f"**Selected Win Model:** `{meta['best_win_model']}` | "
        f"**Selected Scoreline Model:** `{meta['best_score_model']}`"
    )

    col_w, col_s = st.columns(2)
    with col_w:
        st.markdown("#### Win Probability Benchmarks (Lower Log Loss / Brier is Better)")
        st.dataframe(pd.DataFrame(meta["win_benchmarks"]).T, use_container_width=True)
    with col_s:
        st.markdown("#### Scoreline Benchmarks (Lower MAE / RMSE is Better)")
        st.dataframe(pd.DataFrame(meta["score_benchmarks"]).T, use_container_width=True)

    st.markdown("#### Top 15 Independent Variables (Feature Importance)")
    imp_items = list(meta["feature_importances"].items())[:15]
    imp_df = pd.DataFrame(imp_items, columns=["Feature", "Importance"]).sort_values("Importance", ascending=True)
    fig_imp = px.bar(imp_df, x="Importance", y="Feature", orientation="h", height=420)
    st.plotly_chart(fig_imp, use_container_width=True)
