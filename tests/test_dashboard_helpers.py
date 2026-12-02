import pandas as pd

from dashboard_helpers import chain_dot


def test_chain_dot_marks_hidden_owner_and_high_risk_company():
    links = pd.DataFrame({
        "owner_type": ["person", "company"], "owner_id": ["P1", "H1"],
        "owned_company_id": ["H1", "C1"], "pct": [60.0, 70.0]})
    companies = pd.DataFrame({
        "company_id": ["C1", "H1"], "name": ["Client Ltd", "Holding Ltd"],
        "country_of_registration": ["Norvia", "Zavria"]})
    persons = pd.DataFrame({"person_id": ["P1"], "full_name": ["Thandi Dlamini"]})
    alerts = pd.DataFrame({"company_id": ["C1"], "flag_type": ["hidden_owner"],
                           "subject_id": ["P1"]})

    dot = chain_dot("C1", links, companies, persons, alerts, {"Zavria"})
    assert "gold" in dot and "lightcoral" in dot
    assert "60%" in dot and "70%" in dot