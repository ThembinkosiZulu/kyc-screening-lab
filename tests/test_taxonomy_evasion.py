import pandas as pd

from evaluation.report_tables import build_taxonomy, evasion_check
from screener.evasion import untraceable_clients
from screener.ownership_trace import build_graph


def _chain(n):
    rows, owned = [], "C1"
    for i in range(1, n + 1):
        rows.append({"owner_type": "company", "owner_id": f"H{i}",
                     "owned_company_id": owned, "pct": 100.0})
        owned = f"H{i}"
    return build_graph(pd.DataFrame(rows))


def test_chain_longer_than_the_cap_is_flagged_as_untraceable():
    assert untraceable_clients(_chain(5), ["C1"], 4)["company_id"].tolist() == ["C1"]
    assert untraceable_clients(_chain(4), ["C1"], 4).empty


def test_taxonomy_labels_missed_and_false_alarms():
    key = pd.DataFrame({
        "company_id": ["C1", "C2"],
        "flag_type": ["hidden_owner", "look_alike"],
        "is_red_flag": [True, False],
        "person_id": ["P1", "P2"],
        "details": ['{"depth": 6, "after_evasion": true}', "{}"]})
    alerts = pd.DataFrame({
        "company_id": ["C2"], "flag_type": ["sanctions_match"], "subject_id": ["P2"],
        "reason": ["P2 resembles SL-0001 (name score 80; date of birth matches exactly)"]})
    data = {"persons": pd.DataFrame({"person_id": [], "date_of_birth": []}),
            "sanctions_list": pd.DataFrame({"sanction_id": [], "date_of_birth": []})}

    cases = build_taxonomy(alerts, key, data)
    reasons = {(r.flag, r.outcome): r.reason for r in cases.itertuples()}
    assert reasons[("hidden_owner", "missed")] == "chain deeper than the tracing cap"
    assert reasons[("sanctions_match", "false_alarm")] == "look-alike (trap) flagged"


def test_evasion_check_measures_the_delay():
    key = pd.DataFrame({
        "company_id": ["C1", "C2"],
        "flag_type": ["hidden_owner", "near_miss_chain"],
        "is_red_flag": [True, False], "person_id": ["P1", "P2"],
        "details": ['{"depth": 6, "after_evasion": true}',
                    '{"depth": 3, "after_evasion": false}']})
    companies = pd.DataFrame({"company_id": ["C1", "C2"], "period": [30, 5]})
    alerts = pd.DataFrame({"company_id": ["C1"], "flag_type": ["untraceable_structure"],
                           "subject_id": ["C1"], "reason": [""], "period": [31]})

    check = evasion_check(alerts, key, companies, 4)
    assert check["first_deep_chain_period"] == 30
    assert check["first_signal_period"] == 31
    assert check["delay_in_periods"] == 1