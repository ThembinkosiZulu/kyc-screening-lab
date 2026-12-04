import random
from functools import lru_cache

from generator.chains import plant_chains
from generator.clean import build_clean_dataset
from generator.collisions import fix_collisions
from generator.config import load_config
from generator.harmless import add_harmless_holdings
from generator.inject import Injector
from generator.location_mismatch import plant_document_mismatches, plant_high_risk_locations
from generator.ownership import (
    chain_companies, check_ownership, effective_stakes, links_by_owned_from_table)
from generator.sanctions import build_sanctions_list


def _build(seed):
    cfg = load_config()
    tables = build_clean_dataset(cfg, random.Random(seed))
    sanctions = build_sanctions_list(cfg, random.Random(seed + 1))
    tables["persons"], _ = fix_collisions(
        tables["persons"], sanctions, cfg, random.Random(seed + 2))
    injector = Injector(tables, sanctions, cfg, random.Random(seed + 3))
    injector.plant_sanctions_matches()
    injector.plant_lookalikes()
    plant_chains(injector, tables, cfg, random.Random(seed + 4))
    plant_high_risk_locations(injector, tables, cfg, random.Random(seed + 5))
    plant_document_mismatches(injector, tables, cfg, random.Random(seed + 6))
    add_harmless_holdings(injector, tables, cfg, random.Random(seed + 7))
    _, key = injector.results()
    return cfg, tables, key


_cached = lru_cache(maxsize=None)(_build)


def test_the_configured_share_of_eligible_clients_gets_a_harmless_holding():
    cfg, tables, key = _cached(1)
    companies = tables["companies"]
    clients = set(companies.loc[companies["is_client"], "company_id"])
    links = tables["ownership_links"]
    with_holding = set(links.loc[links["owner_type"] == "company", "owned_company_id"]) & clients
    chain_cases = set(key.loc[key["flag_type"].isin(["hidden_owner", "near_miss_chain"]),
                              "company_id"])
    harmless = with_holding - chain_cases
    eligible = len(clients) - len(chain_cases)
    assert len(harmless) == round(cfg["harmless_holdings"]["share"] * eligible)


def test_harmless_holdings_create_no_hidden_owners():
    cfg, tables, key = _cached(1)
    check_ownership(tables)
    links = links_by_owned_from_table(tables["ownership_links"])
    linksdf = tables["ownership_links"]
    direct = {}
    for row in linksdf[linksdf["owner_type"] == "person"].itertuples():
        direct.setdefault(row.owned_company_id, set()).add(row.owner_id)

    planted = {}
    for row in key[key["flag_type"] == "hidden_owner"].itertuples():
        planted.setdefault(row.company_id, set()).add(row.person_id)

    companies = tables["companies"]
    for cid in companies[companies["is_client"]]["company_id"]:
        stakes = effective_stakes(links, cid)
        found = {p for p, v in stakes.items()
                 if v >= cfg["ownership_threshold_pct"] and p not in direct.get(cid, set())}
        assert found == planted.get(cid, set())


def test_harmless_holdings_do_not_change_the_high_risk_definition():
    cfg, tables, key = _cached(1)
    links = links_by_owned_from_table(tables["ownership_links"])
    companies = tables["companies"]
    country = dict(zip(companies["company_id"], companies["country_of_registration"]))
    high = set(cfg["high_risk_countries"])
    found = {cid for cid in companies[companies["is_client"]]["company_id"]
             if any(country[c] in high for c in chain_companies(links, cid))}
    planted = set(key[key["flag_type"] == "high_risk_location"]["company_id"])
    assert found == planted