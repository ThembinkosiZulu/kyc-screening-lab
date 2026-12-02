import pandas as pd

from evaluation.evaluate_all import evaluate_alerts
from screener.ownership_trace import build_graph
from screener.pipeline import document_alerts, location_alerts


def test_document_mismatch_is_flagged_only_where_documents_differ():
    docs = pd.DataFrame({
        "company_id": ["C1", "C1", "C2", "C2"],
        "doc_type": ["application", "certificate"] * 2,
        "registration_number": ["R1", "R1", "R2", "R2"],
        "address": ["1 Main Street, Eastport", "1 Main Street, Eastport",
                    "2 Mill Street, Lakeview", "2 Mill Street, Highmoor"]})
    found = document_alerts({"documents": docs}, ["C1", "C2"])
    assert found["company_id"].tolist() == ["C2"]


def _location_data(chain_length):
    """C1 is owned by H1, H1 by H2, and so on. The top holding company is high-risk."""
    holdings = [f"H{i}" for i in range(1, chain_length + 1)]
    rows, owned = [], "C1"
    for h in holdings:
        rows.append({"owner_type": "company", "owner_id": h,
                     "owned_company_id": owned, "pct": 100.0})
        owned = h
    countries = {"C1": "Norvia", **{h: "Norvia" for h in holdings}}
    countries[holdings[-1]] = "Zavria"
    data = {
        "companies": pd.DataFrame({"company_id": list(countries),
                                   "country_of_registration": list(countries.values())}),
        "high_risk_countries": pd.DataFrame({"country": ["Zavria"]}),
    }
    return data, build_graph(pd.DataFrame(rows))


def test_high_risk_holding_within_the_depth_cap_is_found():
    data, graph = _location_data(2)
    found = location_alerts(data, graph, ["C1"])
    assert found["company_id"].tolist() == ["C1"]
    assert "2 link(s) above" in found["reason"].iloc[0]


def test_high_risk_holding_beyond_the_depth_cap_is_missed():
    data, graph = _location_data(5)
    assert location_alerts(data, graph, ["C1"]).empty


def test_evaluate_alerts_counts_traps():
    key = pd.DataFrame({
        "company_id": ["C1", "C2"], "flag_type": ["sanctions_match", "look_alike"],
        "is_red_flag": [True, False], "person_id": ["P1", "P2"], "details": ["{}", "{}"]})
    alerts = pd.DataFrame({
        "company_id": ["C1", "C2", "C3"], "flag_type": ["sanctions_match"] * 3,
        "subject_id": ["P1", "P2", "P3"], "reason": ["", "", ""]})
    rates = {"sanctions_match": 0.1, "hidden_owner": 0.1,
             "document_mismatch": 0.1, "high_risk_location": 0.1}

    table, traps = evaluate_alerts(alerts, key, 10, rates)
    row = table[table["flag"] == "sanctions_match"].iloc[0]
    assert row["true_positives"] == 1 and row["recall"] == 1.0
    assert abs(row["precision"] - 1 / 3) < 1e-9
    assert traps["look_alike_false_alarm_rate"] == 1.0