import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import yaml

from dashboard_helpers import chain_dot
from screener import settings

st.set_page_config(page_title="KYC Screening Lab", layout="wide")

OUT = Path("outputs")
NEEDED = ["alert_queue.csv", "validation_summary.csv", "recall_by_period_block.csv",
          "recall_by_phase.csv", "error_taxonomy_summary.csv", "evasion_check.json"]
missing = [f for f in NEEDED if not (OUT / f).exists()]
if missing:
    st.error("Missing files in outputs/: " + ", ".join(missing)
             + ".  Run  python run_validation_report.py  first.")
    st.stop()

FLAG_NAMES = {
    "sanctions_match": "Sanctions match",
    "hidden_owner": "Hidden owner",
    "document_mismatch": "Document mismatch",
    "high_risk_location": "High-risk location",
    "untraceable_structure": "Untraceable structure (evasion signal)",
}


def nice(name):
    """Plain-language label. Unknown flag types still get a readable label."""
    return FLAG_NAMES.get(name, str(name).replace("_", " ").capitalize())


def optional_csv(name):
    path = OUT / name
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def load():
    return {
        "alerts": pd.read_csv(OUT / "alert_queue.csv"),
        "summary": pd.read_csv(OUT / "validation_summary.csv"),
        "phase": pd.read_csv(OUT / "recall_by_phase.csv"),
        "blocks": pd.read_csv(OUT / "recall_by_period_block.csv"),
        "taxonomy": pd.read_csv(OUT / "error_taxonomy_summary.csv"),
        "evasion": json.loads((OUT / "evasion_check.json").read_text()),
        "sweep": optional_csv("name_threshold_sweep.csv"),
        "ml_cv": optional_csv("ml_vs_rules_cv.csv"),
        "ml_time": optional_csv("ml_vs_rules_evasion.csv"),
        "companies": pd.read_csv("data/companies.csv"),
        "links": pd.read_csv("data/ownership_links.csv"),
        "persons": pd.read_csv("data/persons.csv", dtype={"date_of_birth": str}),
        "high_risk": set(pd.read_csv("data/high_risk_countries.csv")["country"]),
        "cfg": yaml.safe_load(Path("config/config.yaml").read_text()),
    }


d = load()
alerts, summary, blocks = d["alerts"], d["summary"], d["blocks"]
phase_table, evasion = d["phase"], d["evasion"]
companies, links, persons = d["companies"], d["links"], d["persons"]
evasion_period = d["cfg"]["evasion_period"]
clients = companies[companies["is_client"]]
summary = summary.assign(flag_nice=summary["flag"].map(nice))

with st.sidebar:
    st.header("About this dashboard")
    st.write("All people, companies and sanctions entries are fictional. Every red flag "
             "was planted on purpose, so the right answer is known and the screener can be scored.")
    st.write("**Recall**: the share of real cases the screener caught.")
    st.write("**Precision**: the share of its alerts that were real.")
    st.caption("After any change to the data or settings, rerun the report scripts "
               "and press R in the browser.")

st.title("KYC Screening Lab: detection dashboard")
st.caption(f"{len(clients)} client companies | {len(alerts)} alerts | "
           f"evasion event from period {evasion_period} | "
           f"tracing depth cap {settings.DEPTH_CAP}")


def one(flag):
    return summary[summary["flag"] == flag].iloc[0]


sanc, doc, loc = one("sanctions_match"), one("document_mismatch"), one("high_risk_location")
hid = phase_table[(phase_table["flag"] == "hidden_owner")
                  & (phase_table["phase"] == "before evasion")].iloc[0]
delay = evasion.get("delay_in_periods")
if delay is None:
    noticed = "Not noticed"
elif delay == 0:
    noticed = "Same period"
else:
    noticed = f"{delay} period(s) later"

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Sanctions matches caught", f"{sanc['recall']:.0%}",
          f"{int(sanc['true_positives'])} of {int(sanc['planted'])}", delta_color="off")
k2.metric("Hidden owners found (within tracing depth)", f"{hid['recall']:.0%}",
          f"{int(hid['caught'])} of {int(hid['planted'])}", delta_color="off")
k3.metric("Document mismatches caught", f"{doc['recall']:.0%}",
          f"{int(doc['true_positives'])} of {int(doc['planted'])}", delta_color="off")
k4.metric("High-risk locations caught", f"{loc['recall']:.0%}",
          f"{int(loc['true_positives'])} of {int(loc['planted'])}", delta_color="off")
k5.metric("Evasion event noticed", noticed,
          f"{evasion.get('deep_chains_flagged')} of {evasion.get('deep_chains_planted')} "
          f"deep chains flagged", delta_color="off")

tab_over, tab_sweep, tab_evasion, tab_chain, tab_ml, tab_queue = st.tabs([
    "Overview", "Name threshold trade-off", "Evasion event",
    "Ownership chain view", "Rules vs ML", "Alert queue"])

with tab_over:
    st.subheader("What was planted, what was caught, what was falsely raised")
    show = summary[["flag_nice", "planted", "alerted", "true_positives", "missed",
                    "false_alarms", "recall", "precision", "planted_rate_pct",
                    "detected_rate_pct", "diff_pp", "within_2pp"]].rename(columns={
        "flag_nice": "Flag type", "planted": "Planted", "alerted": "Alerts raised",
        "true_positives": "Correct alerts", "missed": "Missed",
        "false_alarms": "False alarms", "recall": "Caught (recall)",
        "precision": "Alerts that were real (precision)",
        "planted_rate_pct": "Planted rate (%)", "detected_rate_pct": "Detected rate (%)",
        "diff_pp": "Difference (points)", "within_2pp": "Within 2 points?"})
    st.bar_chart(show.set_index("Flag type")[["Caught (recall)",
                                              "Alerts that were real (precision)"]])
    st.dataframe(show.round(3), hide_index=True)

    st.subheader("Why cases were missed or falsely raised")
    tax = d["taxonomy"].assign(flag=lambda t: t["flag"].map(nice))
    st.dataframe(tax.rename(columns={"flag": "Flag type", "outcome": "Outcome",
                                     "reason": "Reason", "count": "Cases"}),
                 hide_index=True)

with tab_sweep:
    st.subheader("How strict should name matching be?")
    sweep = d["sweep"]
    if sweep is None:
        st.info("Run  python run_name_screening.py  to create the threshold sweep.")
    else:
        st.caption("Each point is one name threshold. Higher means more real matches caught. "
                   "Further right means more innocent look-alikes wrongly flagged. "
                   "'Name + DOB' also uses the date of birth as evidence.")
        curve = alt.Chart(sweep).mark_line(point=True).encode(
            x=alt.X("lookalike_false_alarms:Q", title="Look-alikes wrongly flagged (share)",
                    scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("recall:Q", title="Real matches caught (recall)",
                    scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("rule:N", title="Rule"),
            order="threshold:Q",
            tooltip=["rule", "threshold", "recall", "precision",
                     "lookalike_false_alarms", "other_false_alarms"])
        st.altair_chart(curve, use_container_width=True)

        pick = st.slider("Name threshold", int(sweep["threshold"].min()),
                         int(sweep["threshold"].max()), settings.NAME_THRESHOLD)
        at = sweep[sweep["threshold"] == pick][
            ["rule", "alerts", "caught", "recall", "precision",
             "lookalike_false_alarms", "other_false_alarms"]]
        st.dataframe(at.rename(columns={
            "rule": "Rule", "alerts": "Alerts", "caught": "Real matches caught",
            "recall": "Recall", "precision": "Precision",
            "lookalike_false_alarms": "Look-alikes flagged (share)",
            "other_false_alarms": "Other false alarms"}).round(3), hide_index=True)

with tab_evasion:
    st.subheader("Recall per block of periods")
    renamed = blocks.rename(columns={c: nice(c) for c in blocks.columns if c != "block_start"})
    long = renamed.melt("block_start", var_name="flag_type", value_name="recall").dropna()
    line = alt.Chart(long).mark_line(point=True, interpolate="step-after").encode(
        x=alt.X("block_start:Q", title="Period (first period of each block)"),
        y=alt.Y("recall:Q", title="Real cases caught (recall)",
                scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("flag_type:N", title="Flag type"))
    rule = alt.Chart(pd.DataFrame({"x": [evasion_period]})).mark_rule(
        strokeDash=[5, 5], color="red").encode(x="x:Q")
    st.altair_chart(line + rule, use_container_width=True)
    st.caption(f"Dashed line: the evasion event starts at period {evasion_period}. "
               f"Before it, the screener finds every hidden owner. From it, criminals use "
               f"longer ownership chains than the screener follows, and recall falls.")

    st.subheader("Alerts per period")
    per_period = alerts.pivot_table(index="period", columns="flag_type", values="alert_id",
                                    aggfunc="count", fill_value=0).rename(columns=nice)
    st.bar_chart(per_period)

    first_deep, first_signal = evasion.get("first_deep_chain_period"), evasion.get("first_signal_period")
    if first_deep is not None and first_signal is not None:
        st.write(f"The first client with an over-long chain was onboarded in period "
                 f"{first_deep}. The 'untraceable structure' alert first fired in period "
                 f"{first_signal}. {evasion['deep_chains_flagged']} of "
                 f"{evasion['deep_chains_planted']} such chains were flagged.")
    else:
        st.write("No clients have chains deeper than the tracing cap.")

with tab_chain:
    st.subheader("Ownership chain above a client")
    interesting = alerts[alerts["flag_type"].isin(
        ["hidden_owner", "high_risk_location", "untraceable_structure"])]["company_id"].unique()
    options = sorted(interesting) or sorted(clients["company_id"])[:50]
    client = st.selectbox("Client company", options)
    st.graphviz_chart(chain_dot(client, links, companies, persons, alerts, d["high_risk"]))
    st.caption("Gold: person flagged as a hidden owner. Red: company registered in a "
               "high-risk country. Blue: the client. Arrows show who owns whom, with the "
               "ownership percentage.")
    st.dataframe(alerts[alerts["company_id"] == client][["flag_type", "subject_id", "reason"]]
                 .assign(flag_type=lambda t: t["flag_type"].map(nice)), hide_index=True)

with tab_ml:
    st.subheader("Does a machine-learning model beat the rules?")
    ml = d["ml_cv"]
    if ml is None:
        st.info("Run  python run_ml_comparison.py  to create the comparison.")
    else:
        ml = ml.assign(flag_nice=ml["flag"].map(nice))
        st.caption("Tested on companies the model had not seen (5-fold cross-validation).")
        for metric, title in [("recall", "Real cases caught (recall)"),
                              ("precision", "Alerts that were real (precision)")]:
            st.markdown(f"**{title}**")
            chart = alt.Chart(ml).mark_bar().encode(
                column=alt.Column("flag_nice:N", title=None),
                x=alt.X("method:N", title=None, axis=None),
                y=alt.Y(f"{metric}:Q", title=None, scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("method:N", title="Method"))
            st.altair_chart(chart)
        st.warning("Hidden owner: the model leans on 'has a holding company', which in this "
                   "synthetic data only happens for planted cases. The fair comparison is "
                   "the rules plus the untraceable-structure signal.")
        st.dataframe(ml[["flag_nice", "method", "tp", "fp", "fn", "recall", "precision"]]
                     .rename(columns={"flag_nice": "Flag type", "method": "Method",
                                      "tp": "Correct", "fp": "False alarms", "fn": "Missed",
                                      "recall": "Recall", "precision": "Precision"}).round(3),
                     hide_index=True)
        t = d["ml_time"]
        if t is not None:
            with st.expander("Learn before the evasion period, test after it"):
                st.dataframe(t.assign(flag=t["flag"].map(nice)).round(3), hide_index=True)

fair = optional_csv("fair_comparison_curves.csv")
if fair is not None:
    with tab_ml:
        st.subheader("Sanctions at the same strictness")
        st.caption("Each point is one setting of the rules (name threshold) or of the ML "
                   "model (probability cut-off). Further up and to the right is better.")
        curve = alt.Chart(fair.dropna(subset=["precision"])).mark_line(point=True).encode(
            x=alt.X("recall:Q", title="Real matches caught (recall)",
                    scale=alt.Scale(domain=[0.5, 1])),
            y=alt.Y("precision:Q", title="Alerts that were real (precision)",
                    scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("method:N", title="Method"),
            order="setting:Q",
            tooltip=["method", "setting", "alerts", "recall", "precision"])
        st.altair_chart(curve, use_container_width=True)


with tab_queue:
    st.subheader("Alert queue")
    flags = sorted(alerts["flag_type"].unique())
    chosen = st.multiselect("Flag types", flags, default=flags, format_func=nice)
    last = int(alerts["period"].max())
    p_low, p_high = st.slider("Period range", 1, last, (1, last))
    view = alerts[alerts["flag_type"].isin(chosen)
                  & alerts["period"].between(p_low, p_high)].copy()
    view["flag_type"] = view["flag_type"].map(nice)
    st.write(f"{len(view)} alerts")
    st.dataframe(view[["alert_id", "period", "company_id", "flag_type", "subject_id", "reason"]]
                 .rename(columns={"alert_id": "Alert", "period": "Period",
                                  "company_id": "Company", "flag_type": "Flag type",
                                  "subject_id": "Person or company", "reason": "Reason"}),
                 hide_index=True)