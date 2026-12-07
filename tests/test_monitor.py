import pandas as pd

from evaluation.report_tables import evasion_monitor


def test_monitor_raises_an_alarm_after_the_rate_jumps():
    rows = []
    for p in range(1, 21):
        n = 2 if p > 13 else (1 if p % 2 == 1 else 0)
        rows += [{"company_id": f"C{p}-{i}", "flag_type": "untraceable_structure", "period": p}
                 for i in range(n)]
    alerts = pd.DataFrame(rows)
    companies = pd.DataFrame({"company_id": ["X1", "X2"], "period": [14, 20]})
    key = pd.DataFrame({
        "company_id": ["X1"], "flag_type": ["hidden_owner"], "is_red_flag": [True],
        "person_id": ["P1"], "details": ['{"depth": 6, "after_evasion": true}']})

    out = evasion_monitor(alerts, key, companies, 4)
    assert out["first_deep_chain_period"] == 14
    assert out["alarm_period"] is not None and 14 <= out["alarm_period"] <= 18