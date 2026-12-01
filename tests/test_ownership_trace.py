import pandas as pd
import pytest

from evaluation.ownership_metrics import ownership_metrics
from screener.ownership_trace import build_graph, hidden_owner_alerts, trace_client


def _links():
    # P1 owns 60% of S1, S1 owns 75% of S2, S2 owns 70% of C1 (60 x 75 x 70 = 31.5%)
    # D1 is a declared direct owner of C1
    return pd.DataFrame({
        "owner_type": ["person", "company", "company", "person"],
        "owner_id": ["P1", "S1", "S2", "D1"],
        "owned_company_id": ["S1", "S2", "C1", "C1"],
        "pct": [60.0, 75.0, 70.0, 30.0],
    })


def test_stake_is_the_product_along_the_chain():
    graph = build_graph(_links())
    share, path = trace_client(graph, "C1", 5)["P1"][0]
    assert abs(share - 31.5) < 1e-9
    assert path == ["P1", "S1", "S2", "C1"]


def test_depth_cap_hides_a_deep_owner():
    graph = build_graph(_links())
    assert hidden_owner_alerts(graph, ["C1"], 2, 25).empty
    found = hidden_owner_alerts(graph, ["C1"], 3, 25)
    assert found["person_id"].tolist() == ["P1"]


def test_declared_owner_is_not_hidden():
    graph = build_graph(_links())
    found = hidden_owner_alerts(graph, ["C1"], 3, 25)
    assert "D1" not in found["person_id"].tolist()


def test_multiple_paths_add_up():
    links = pd.concat([_links(), pd.DataFrame({
        "owner_type": ["person", "company"], "owner_id": ["P1", "T1"],
        "owned_company_id": ["T1", "C1"], "pct": [50.0, 10.0]})], ignore_index=True)
    graph = build_graph(links)
    found = hidden_owner_alerts(graph, ["C1"], 3, 25)
    assert found["effective_stake"].tolist() == [36.5]     # 31.5 + 50% x 10%


def test_loops_are_rejected():
    links = pd.DataFrame({
        "owner_type": ["company", "company"], "owner_id": ["A", "B"],
        "owned_company_id": ["B", "A"], "pct": [50.0, 50.0]})
    with pytest.raises(ValueError):
        build_graph(links)


def test_ownership_metrics():
    planted = pd.DataFrame({
        "company_id": ["C1", "C2", "C3"], "person_id": ["P1", "P2", "P3"],
        "flag_type": ["hidden_owner", "hidden_owner", "near_miss_chain"],
        "depth": [2, 5, 3], "after_evasion": [False, True, False]})
    alerts = pd.DataFrame({"company_id": ["C1", "C3", "C9"],
                           "person_id": ["P1", "P3", "P9"]})
    m = ownership_metrics(alerts, planted)
    assert m["caught"] == 1 and m["recall"] == 0.5
    assert m["near_miss_false_alarms"] == 1 and m["other_false_alarms"] == 1
    assert abs(m["precision"] - 1 / 3) < 1e-9