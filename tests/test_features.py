import pandas as pd

from screener.features import build_features


def _data():
    return {
        "companies": pd.DataFrame({
            "company_id": ["C1", "H1"], "is_client": [True, False],
            "country_of_registration": ["Norvia", "Zavria"], "period": [1, 1]}),
        "directors": pd.DataFrame({"company_id": ["C1"], "person_id": ["P1"]}),
        "ownership_links": pd.DataFrame({
            "owner_type": ["person", "company", "person"],
            "owner_id": ["P1", "H1", "P2"],
            "owned_company_id": ["C1", "C1", "H1"],
            "pct": [40.0, 60.0, 100.0]}),
        "persons": pd.DataFrame({
            "person_id": ["P1", "P2"],
            "full_name": ["Thandi Dlamini", "Sipho Nkosi"],
            "date_of_birth": ["1980-01-01", "1970-02-02"],
            "country": ["Norvia", "Norvia"]}),
        "sanctions_list": pd.DataFrame({
            "sanction_id": ["SL-0001"], "full_name": ["Thandi Dlamini"],
            "date_of_birth": ["1980-01-01"], "country": ["Norvia"]}),
        "documents": pd.DataFrame({
            "company_id": ["C1", "C1"], "doc_type": ["application", "certificate"],
            "registration_number": ["R1", "R1"],
            "address": ["1 A Street, X", "1 A Street, X"]}),
        "high_risk_countries": pd.DataFrame({"country": ["Zavria"]}),
    }


def test_features_for_a_small_company():
    f = build_features(_data()).loc["C1"]
    assert f["holding_share_pct"] == 60 and f["direct_person_pct"] == 40
    assert f["n_holdings_within_cap"] == 1
    assert f["n_chain_people_within_cap"] == 1
    assert f["n_high_risk_within_cap"] == 1 and f["client_high_risk"] == 0
    assert f["score_dob_exact"] == 100
    assert f["registration_similarity"] == 100