import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from screener import settings
from screener.evasion import untraceable_clients
from screener.name_match import CONSISTENT, EXACT, UNKNOWN, score_names
from screener.ownership_trace import build_graph, trace_client
from shared.normalise import normalise_name


def _levels(graph, client, cap):
    """The client (level 0) and the holding companies up to `cap` links above it."""
    levels = {client: 0}
    frontier = [client]
    for level in range(1, cap + 1):
        next_frontier = []
        for node in frontier:
            for owner in graph.predecessors(node):
                if graph.nodes[owner]["kind"] == "company" and owner not in levels:
                    levels[owner] = level
                    next_frontier.append(owner)
        frontier = next_frontier
    return levels


def build_features(data):
    """One row per client company, built only from the detector's inputs.
    Everything is computed within the same depth cap that the rules use."""
    companies = data["companies"]
    clients = companies.loc[companies["is_client"], "company_id"].tolist()
    country = companies.set_index("company_id")["country_of_registration"]
    high = set(data["high_risk_countries"]["country"])
    graph = build_graph(data["ownership_links"])
    cap = settings.DEPTH_CAP

    # name and date-of-birth features: best score against the sanctions list,
    # split by how well the dates of birth agree
    ns = score_names(data, normalise_name)
    people = ns.people[["company_id"]].copy()
    people["score_any"] = ns.scores.max(axis=1)
    for name, code in [("exact", EXACT), ("consistent", CONSISTENT), ("unknown", UNKNOWN)]:
        people[f"score_dob_{name}"] = np.where(ns.dob_class == code, ns.scores, 0).max(axis=1)
    name_features = people.groupby("company_id").max()
    name_features["n_people"] = people.groupby("company_id").size()

    beyond = set(untraceable_clients(graph, clients, cap)["company_id"])
    docs = data["documents"]

    rows = []
    for client in clients:
        owners = list(graph.predecessors(client))
        direct_persons = {o for o in owners if graph.nodes[o]["kind"] == "person"}
        holding_share = sum(graph[o][client]["pct"] for o in owners
                            if graph.nodes[o]["kind"] == "company")
        direct_share = sum(graph[o][client]["pct"] for o in direct_persons)
        levels = _levels(graph, client, cap)
        chain_people = [p for p in trace_client(graph, client, cap) if p not in direct_persons]

        group = docs[docs["company_id"] == client]
        app = group[group["doc_type"] == "application"]
        cert = group[group["doc_type"] == "certificate"]
        if len(app) and len(cert):
            reg_sim = fuzz.ratio(str(app.iloc[0]["registration_number"]),
                                 str(cert.iloc[0]["registration_number"]))
            addr_sim = fuzz.ratio(str(app.iloc[0]["address"]), str(cert.iloc[0]["address"]))
        else:
            reg_sim = addr_sim = 0.0

        rows.append({
            "company_id": client,
            "holding_share_pct": holding_share,
            "direct_person_pct": direct_share,
            "n_holdings_within_cap": len(levels) - 1,
            "max_depth_within_cap": max(levels.values()),
            "n_chain_people_within_cap": len(chain_people),
            "chain_continues_beyond_cap": int(client in beyond),
            "registration_similarity": reg_sim,
            "address_similarity": addr_sim,
            "client_high_risk": int(country[client] in high),
            "n_high_risk_within_cap": sum(country[e] in high for e in levels),
        })

    features = pd.DataFrame(rows).set_index("company_id")
    return features.join(name_features).fillna(0.0)