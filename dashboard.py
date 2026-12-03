from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import yaml

from dashboard_helpers import chain_dot
from screener import settings

st.set_page_config(page_title="KYC Screening Lab", layout="wide")

OUT = Path("outputs")
needed = ["alert_queue.csv", "validation_summary.csv",
          "recall_by_period_block.csv", "error_taxonomy_summary.csv"]
missing = [f for f in needed if not (OUT / f).exists()]
if missing:
    st.error("Missing files in outputs/: " + ", ".join(missing)
             + ". Run  python run_validation_report.py  first.")
    st.stop()


@st.cache_data
def load():
    return {
        "alerts": pd.read_csv(OUT / "alert_queue.csv"),
        "summary": pd.read_csv(OUT / "validation_summary.csv"),
        "blocks": pd.read_csv(OUT / "recall_by_period_block.csv"),
        "taxonomy": pd.read_csv(OUT / "error_taxonomy_summary.csv"),
        "companies": pd.read_csv("data/companies.csv"),
        "links": pd.read_csv("data/ownership_links.csv"),
        "persons": pd.read_csv("data/persons.csv", dtype={"date_of_birth": str}),
        "high_risk": set(pd.read_csv("data/high_risk_countries.csv")["country"]),
        "cfg": yaml.safe_load(Path("config/config.yaml").read_text()),
    }


d = load()
alerts, summary, blocks = d["alerts"], d["summary"], d["blocks"]
companies, links, persons = d["companies"], d["links"], d["persons"]
evasion_period = d["cfg"]["evasion_period"]
clients = companies[companies["is_client"]]

st.title("KYC Screening Lab: detection dashboard")
st.caption(f"{len(clients)} client companies | {len(alerts)} alerts | "
           f"evasion event from period {evasion_period} | "
           f"tracing depth cap {settings.DEPTH_CAP}")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Detection and false alarms", "Evasion event", "Ownership chain view", "Alert queue"])

with tab1:
    st.subheader("Detection and false-alarm rates by flag type")
    st.bar_chart(summary.set_index("flag")[["recall", "precision"]])
    st.dataframe(
        summary[["flag", "planted", "alerted", "true_positives", "missed", "false_alarms",
                 "recall", "precision", "planted_rate_pct", "detected_rate_pct",
                 "diff_pp", "within_2pp"]].round(3),
        hide_index=True)
    st.subheader("Why cases were missed or falsely raised (error taxonomy)")
    st.dataframe(d["taxonomy"], hide_index=True)

with tab2:
    st.subheader("Recall per block of periods")
    long = blocks.melt("block_start", var_name="flag", value_name="recall").dropna()
    line = alt.Chart(long).mark_line(point=True, interpolate="step-after").encode(
        x=alt.X("block_start:Q", title="Period (first period of each 4-period block)"),
        y=alt.Y("recall:Q", scale=alt.Scale(domain=[0, 1])),
        color="flag:N")
    rule = alt.Chart(pd.DataFrame({"x": [evasion_period]})).mark_rule(
        strokeDash=[5, 5], color="red").encode(x="x:Q")
    st.altair_chart(line + rule)
    st.caption(f"Dashed line: the evasion event starts at period {evasion_period}.")

    st.subheader("Alerts per period")
    per_period = alerts.pivot_table(index="period", columns="flag_type",
                                    values="alert_id", aggfunc="count", fill_value=0)
    st.bar_chart(per_period)

    signals = alerts[alerts["flag_type"] == "untraceable_structure"]
    if len(signals):
        st.write(f"First 'untraceable structure' alert: period {int(signals['period'].min())}. "
                 f"{signals['company_id'].nunique()} clients have chains deeper than the "
                 f"tracing cap.")
    else:
        st.write("No clients have chains deeper than the tracing cap.")

with tab3:
    st.subheader("Ownership chain above a client")
    interesting = alerts[alerts["flag_type"].isin(
        ["hidden_owner", "high_risk_location", "untraceable_structure"])]["company_id"].unique()
    options = sorted(interesting) or sorted(clients["company_id"])[:50]
    client = st.selectbox("Client company", options)
    st.graphviz_chart(chain_dot(client, links, companies, persons, alerts, d["high_risk"]))
    st.caption("Gold: person flagged as hidden owner. Red: company registered in a "
               "high-risk country. Blue: the client.")
    st.dataframe(alerts[alerts["company_id"] == client][["flag_type", "subject_id", "reason"]],
                 hide_index=True)

with tab4:
    st.subheader("Alert queue")
    flags = sorted(alerts["flag_type"].unique())
    chosen = st.multiselect("Flag types", flags, default=flags)
    last = int(alerts["period"].max())
    low, high = st.slider("Period range", 1, last, (1, last))
    view = alerts[alerts["flag_type"].isin(chosen) & alerts["period"].between(low, high)]
    st.write(f"{len(view)} alerts")
    st.dataframe(view[["alert_id", "period", "company_id", "flag_type", "subject_id", "reason"]],
                 hide_index=True)