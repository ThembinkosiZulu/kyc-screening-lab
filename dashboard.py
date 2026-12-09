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
    "untraceable_structure": "Untraceable structure (long chain)",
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
        "holdout": optional_csv("holdout_results.csv"),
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


def phase_row(name):
    return phase_table[(phase_table["flag"] == "hidden_owner")
                       & (phase_table["phase"] == name)].iloc[0]


sanc, hid = one("sanctions_match"), one("hidden_owner")
doc, loc = one("document_mismatch"), one("high_risk_location")
before, after = phase_row("before evasion"), phase_row("from evasion period")
alarm = evasion.get("alarm_period")
first_deep = evasion.get("first_deep_chain_period")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Sanctions matches caught",
          f"{int(sanc['true_positives'])} of {int(sanc['planted'])}",
          f"{int(sanc['false_alarms'])} false alarms", delta_color="off")
k2.metric("Hidden owners found",
          f"{int(hid['true_positives'])} of {int(hid['planted'])}",
          f"{int(before['caught'])} of {int(before['planted'])} within tracing depth, "
          f"{int(after['caught'])} of {int(after['planted'])} after the evasion event",
          delta_color="off")
k3.metric("Document mismatches caught",
          f"{int(doc['true_positives'])} of {int(doc['planted'])}",
          f"{int(doc['false_alarms'])} false alarms", delta_color="off")
k4.metric("High-risk locations caught",
          f"{int(loc['true_positives'])} of {int(loc['planted'])}",
          f"{int(loc['false_alarms'])} false alarms", delta_color="off")
if alarm is None:
    k5.metric("Evasion alarm", "None raised", "the monitor did not fire", delta_color="off")
else:
    gap = None if first_deep is None else int(alarm) - int(first_deep)
    k5.metric("Evasion alarm", f"Period {int(alarm)}",
              None if gap is None else f"{gap} period(s) after the first deep chain",
              delta_color="off")

tab_over, tab_sweep, tab_evasion, tab_chain, tab_ml, tab_queue = st.tabs([
    "Overview", "Name threshold trade-off", "Evasion event",
    "Ownership chain view", "Rules vs ML", "Alert queue"])

with tab_over:
    st.subheader("Detailed numbers")
    detail = summary.assign(
        recall_ok=summary["recall"].ge(0.95).map({True: "✔", False: "✘"}),
        rate_ok=summary["within_2pp"].map({True: "✔", False: "✘"}))
    show = detail[["flag_nice", "planted", "true_positives", "missed", "false_alarms",
                   "recall", "precision", "planted_rate_pct", "detected_rate_pct",
                   "recall_ok", "rate_ok"]].rename(columns={
        "flag_nice": "Flag type", "planted": "Planted", "true_positives": "Caught",
        "missed": "Missed", "false_alarms": "False alarms", "recall": "Recall",
        "precision": "Precision", "planted_rate_pct": "Planted rate (%)",
        "detected_rate_pct": "Detected rate (%)",
        "recall_ok": "Recall of at least 95%?", "rate_ok": "Rate within 2 points?"})
    st.dataframe(show.round(3), hide_index=True)
    st.caption("✔ meets the target, ✘ does not. Hidden owners fall short only because "
               "criminals use chains longer than the screener follows from the evasion "
               "period onwards.")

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

        rule_options = sorted(sweep["rule"].unique())
        chosen_rule = st.selectbox("Show recall and precision for", rule_options,
                                   index=len(rule_options) - 1)
        one_rule = (sweep[sweep["rule"] == chosen_rule]
                    .melt(id_vars="threshold", value_vars=["recall", "precision"],
                          var_name="measure", value_name="value"))
        trend = alt.Chart(one_rule).mark_line(point=True).encode(
            x=alt.X("threshold:Q", title="Name threshold"),
            y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("measure:N", title=None),
            tooltip=["threshold", "measure", "value"])
        st.altair_chart(trend, use_container_width=True)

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

    base = evasion.get("baseline_alerts_per_period", 0)
    if alarm is not None and first_deep is not None:
        st.write(f"Before the event, ordinary clients with long chains raised about {base} "
                 f"'untraceable structure' alerts per period. The monitor raised an alarm "
                 f"in period {int(alarm)}. The first planted deep chain was onboarded in "
                 f"period {int(first_deep)}, so the alarm came "
                 f"{int(alarm) - int(first_deep)} period(s) later.")
    else:
        st.write("The monitor did not raise an alarm.")
    st.write(f"{evasion.get('deep_chains_flagged', 0)} of "
             f"{evasion.get('deep_chains_planted', 0)} planted deep chains were flagged for "
             f"manual review, together with ordinary long chains "
             f"({evasion.get('untraceable_alerts_total', 0)} clients in all).")

with tab_chain:
    depth = optional_csv("depth_sweep.csv")
    if depth is not None:
        st.subheader("How deep must the screener look?")
        depth_line = alt.Chart(depth).mark_line(point=True).encode(
            x=alt.X("depth_cap:Q", title="Tracing depth cap (links followed)",
                    axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("recall:Q", title="Hidden owners found (recall)",
                    scale=alt.Scale(domain=[0, 1])),
            tooltip=["depth_cap", "caught", "recall"])
        agreed = alt.Chart(pd.DataFrame({"x": [settings.DEPTH_CAP]})).mark_rule(
            strokeDash=[5, 5], color="red").encode(x="x:Q")
        st.altair_chart(depth_line + agreed, use_container_width=True)
        st.caption("Dashed line: the agreed depth of 4. A chain is found only if the cap "
                   "reaches its depth.")
        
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
    hold = d["holdout"]
    if hold is None:
        st.info("Run  python run_holdout_evaluation.py  to create this comparison.")
    else:
        st.caption(f"Every setting was chosen on one dataset, then tested on "
                   f"{int(hold['datasets'].iloc[0])} new datasets built with different "
                   f"random seeds. Numbers are pooled over those datasets.")
        view = hold.assign(flag=hold["flag"].map(nice)).rename(columns={
            "flag": "Flag type", "method": "Method", "recall": "Recall",
            "precision": "Precision", "recall_min": "Lowest recall (one dataset)",
            "recall_max": "Highest recall (one dataset)",
            "false_alarms_per_dataset": "False alarms per dataset",
            "missed_per_dataset": "Missed per dataset", "datasets": "Datasets"})
        st.dataframe(view.round(3), hide_index=True)
        st.warning("Hidden owner: the model can lean on how the holding structure looks. "
                   "The fairer baseline is the rules plus the long-chain alert.")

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