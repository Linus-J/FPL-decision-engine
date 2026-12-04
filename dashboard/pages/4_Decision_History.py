import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt
import pandas as pd
import streamlit as st

from config.settings import settings
from config.strategy import TRANSFERS
from dashboard.data.decisions import get_decision_history, get_projected_vs_actual
from data.db import get_session

SEASON = "2026-27"

st.set_page_config(page_title="Decision History — FPL Bot", page_icon="⚽", layout="wide")
st.title("Decision History")

db = get_session()
try:
    history = get_decision_history(db)
    per_gw = get_projected_vs_actual(
        db, SEASON, settings.fpl_team_id, abs(TRANSFERS.hit_cost_points),
    )
finally:
    db.close()

if history.empty:
    st.info("No decisions logged yet.")
    st.stop()

if not per_gw.empty:
    st.subheader("Projected vs actual points, by gameweek")
    st.caption(
        "One point per gameweek: the decision that stood at the deadline, net of "
        "hits, against FPL's own score for the entry, net of transfer costs. "
        "Hollow points are Triple Captain / Bench Boost weeks, whose actual "
        "includes chip points the projection leaves out."
    )
    long = per_gw.melt(
        id_vars=["gameweek", "chip"], value_vars=["projected", "actual"],
        var_name="series", value_name="points",
    ).dropna(subset=["points"])
    long["series"] = long["series"].map({"projected": "Projected", "actual": "Actual"})
    long["chip_week"] = long["chip"].isin(["3xc", "bboost"]) & (long["series"] == "Actual")
    long["chip"] = long["chip"].fillna("")
    base = alt.Chart(long).encode(
        x=alt.X("gameweek:O", title="Gameweek"),
        y=alt.Y("points:Q", title="Points"),
        color=alt.Color(
            "series:N", title=None,
            scale=alt.Scale(domain=["Projected", "Actual"], range=["#8c8c8c", "#1f77b4"]),
        ),
        tooltip=["gameweek", "series", alt.Tooltip("points:Q", format=".1f"), "chip"],
    )
    chart = base.mark_line() + base.mark_point(size=60).encode(
        fill=alt.condition("datum.chip_week", alt.value("white"), alt.Color("series:N")),
    )
    st.altair_chart(chart, width="stretch")
    if per_gw["projected"].isna().any():
        missing = per_gw.loc[per_gw["projected"].isna(), "gameweek"].tolist()
        st.caption(f"No logged decision for GW {', '.join(map(str, missing))}.")
    if per_gw["actual"].isna().any():
        st.caption("Actual points appear once FPL has scored the gameweek.")

st.subheader("Full decision log")
for gw, group in history.groupby("gameweek", sort=False):
    with st.expander(f"Gameweek {gw}"):
        for _, row in group.iterrows():
            line = f"**{row['decision_type']}** — projected: {row['projected_gain']:.2f}"
            if pd.notna(row["actual_outcome"]):
                line += f", actual: {row['actual_outcome']:.0f}"
            line += " (dry run)" if row["dry_run"] else " (live)"
            st.write(line)
            st.json(row["details"])
