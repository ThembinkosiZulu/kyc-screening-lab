import numpy as np
import pandas as pd

from screener import settings
from screener.name_match import CONSISTENT, EXACT, UNKNOWN, rule_b_mask, score_names
from screener.ownership_trace import build_graph, hidden_owner_alerts
from shared.normalise import normalise_name
from screener.evasion import untraceable_clients

ALERT_COLUMNS = ["company_id", "flag_type", "subject_id", "reason"]

DOB_TEXT = {
    EXACT: "date of birth matches exactly",
    CONSISTENT: "date of birth is consistent (same year or one digit slip)",
    UNKNOWN: "date of birth missing on one side",
}


def sanctions_alerts(data):
    ns = score_names(data, normalise_name)
    passing = rule_b_mask(ns, settings.NAME_THRESHOLD, settings.DOB_STEP)
    sanctions = data["sanctions_list"].reset_index(drop=True)

    rows = []
    for i in np.flatnonzero(passing.any(axis=1)):
        scores = np.where(passing[i], ns.scores[i], -1.0)
        j = int(scores.argmax())
        person = ns.people.iloc[i]
        rows.append({
            "company_id": person["company_id"],
            "flag_type": "sanctions_match",
            "subject_id": person["person_id"],
            "reason": (f"{person['full_name']} resembles sanctions entry {ns.sanction_ids[j]} "
                       f"'{sanctions.at[j, 'full_name']}' (name score {ns.scores[i, j]:.0f}; "
                       f"{DOB_TEXT[int(ns.dob_class[i, j])]})"),
        })
    return pd.DataFrame(rows, columns=ALERT_COLUMNS)


def ownership_alerts(graph, clients):
    found = hidden_owner_alerts(graph, clients, settings.DEPTH_CAP,
                                settings.OWNERSHIP_THRESHOLD)
    return pd.DataFrame({
        "company_id": found["company_id"],
        "flag_type": "hidden_owner",
        "subject_id": found["person_id"],
        "reason": found["reason"],
    }, columns=ALERT_COLUMNS)


def document_alerts(data, clients):
    """Compare the application with the registration certificate."""
    docs = data["documents"]
    rows = []
    for cid, group in docs[docs["company_id"].isin(clients)].groupby("company_id"):
        app = group[group["doc_type"] == "application"]
        cert = group[group["doc_type"] == "certificate"]
        if app.empty or cert.empty:
            continue
        a, c = app.iloc[0], cert.iloc[0]

        problems = []
        if str(a["registration_number"]).strip().lower() != str(c["registration_number"]).strip().lower():
            problems.append(f"registration number ({a['registration_number']} vs {c['registration_number']})")
        if str(a["address"]).strip().lower() != str(c["address"]).strip().lower():
            problems.append(f"address ({a['address']} vs {c['address']})")
        if problems:
            rows.append({
                "company_id": cid,
                "flag_type": "document_mismatch",
                "subject_id": cid,
                "reason": "Application and certificate disagree on " + " and ".join(problems),
            })
    return pd.DataFrame(rows, columns=ALERT_COLUMNS)


def location_alerts(data, graph, clients):
    """A company in the client's ownership chain (the client itself, or a holding
    company up to the depth cap) registered in a high-risk country."""
    companies = data["companies"].set_index("company_id")
    high = set(data["high_risk_countries"]["country"])

    rows = []
    for client in clients:
        levels = {client: 0}
        frontier = [client]
        for level in range(1, settings.DEPTH_CAP + 1):
            next_frontier = []
            for node in frontier:
                if node not in graph:
                    continue
                for owner in graph.predecessors(node):
                    if graph.nodes[owner]["kind"] == "company" and owner not in levels:
                        levels[owner] = level
                        next_frontier.append(owner)
            frontier = next_frontier

        for entity, level in levels.items():
            country = companies.at[entity, "country_of_registration"]
            if country in high:
                where = ("the client itself" if level == 0
                         else f"{level} link(s) above the client")
                rows.append({
                    "company_id": client,
                    "flag_type": "high_risk_location",
                    "subject_id": client,
                    "reason": f"{entity} is registered in {country} (high-risk), {where}",
                })
                break
    return pd.DataFrame(rows, columns=ALERT_COLUMNS)


def run_pipeline(data):
    """Run all four detectors and return one alert queue."""
    companies = data["companies"]
    clients = companies.loc[companies["is_client"], "company_id"].tolist()
    graph = build_graph(data["ownership_links"])

    alerts = pd.concat([
        sanctions_alerts(data),
        ownership_alerts(graph, clients),
        document_alerts(data, clients),
        location_alerts(data, graph, clients),
        untraced_alerts(graph, clients),
    ], ignore_index=True)

    alerts["period"] = alerts["company_id"].map(companies.set_index("company_id")["period"])
    alerts.insert(0, "alert_id", [f"AL-{i + 1:05d}" for i in range(len(alerts))])
    return alerts

def untraced_alerts(graph, clients):
    """Operational signal: the ownership chain is deeper than the tracer can follow."""
    found = untraceable_clients(graph, clients, settings.DEPTH_CAP)
    return pd.DataFrame({
        "company_id": found["company_id"],
        "flag_type": "untraceable_structure",
        "subject_id": found["company_id"],
        "reason": found["reason"],
    }, columns=ALERT_COLUMNS)