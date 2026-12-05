import pandas as pd
import math

from generator.chains import HOLDING_WORDS
from generator.clean import SUFFIX, WORD_A, _pct_split, _random_dob, _unique_reg_number
from generator.collisions import _worst_score
from generator.names import make_name
from generator.ownership import effective_stakes, links_by_owned_from_table


def add_harmless_holdings(inj, tables, cfg, rng):
    """Give some ordinary clients a holding structure that is NOT a red flag.
    Everyone behind it stays well under the ownership threshold."""
    hh = cfg["harmless_holdings"]
    threshold = cfg["ownership_threshold_pct"]
    limit = cfg["collision_max_similarity"]
    low_risk = cfg["low_risk_countries"]
    cultures = list(cfg["cultures"].keys())
    weights = list(cfg["cultures"].values())
    sanction_list = sorted(inj.sanction_names)

    companies = tables["companies"].to_dict("records")
    period_of = {c["company_id"]: c["period"] for c in companies}
    links = links_by_owned_from_table(tables["ownership_links"])
    used_names = {c["name"] for c in companies}
    used_regs = {c["registration_number"] for c in companies}

    # clients that so far have only direct person owners
    eligible = sorted(
        c["company_id"] for c in companies
        if c["is_client"] and all(kind == "person" for kind, _, _ in links[c["company_id"]]))
    chosen = rng.sample(eligible, round(hh["share"] * len(eligible)))

    new_persons, new_companies = [], []
    base_persons, base_companies = len(inj.persons), len(companies)

    def new_person():
        for _ in range(500):
            culture = rng.choices(cultures, weights=weights, k=1)[0]
            parts = make_name(culture, rng)
            if _worst_score(parts["full_name"], sanction_list) < limit:
                break
        else:
            raise RuntimeError("Could not make a name that avoids the sanctions list")
        pid = f"PE-{base_persons + len(new_persons) + 1:06d}"
        new_persons.append({
            "person_id": pid, **parts, "culture": culture,
            "date_of_birth": _random_dob(rng), "country": rng.choice(low_risk),
        })
        return pid

    def new_holding(period):
        for _ in range(100):
            name = f"{rng.choice(WORD_A)} {rng.choice(HOLDING_WORDS)} {rng.choice(SUFFIX)}"
            if name not in used_names:
                break
        else:
            name = f"{rng.choice(WORD_A)} {rng.choice(HOLDING_WORDS)} {len(used_names) + 1} Ltd"
        used_names.add(name)
        country = rng.choice(low_risk)
        cid = f"CO-{base_companies + len(new_companies) + 1:06d}"
        new_companies.append({
            "company_id": cid, "name": name,
            "registration_number": _unique_reg_number(country, rng, used_regs),
            "country_of_registration": country, "period": period, "is_client": False,
        })
        return cid

    level_values = list(hh["levels"].keys())
    level_weights = list(hh["levels"].values())
    low_stake, high_stake = hh["stake_pct"]

    for client in chosen:
        period = period_of[client]
        n_levels = rng.choices(level_values, weights=level_weights, k=1)[0]
        stake = round(rng.uniform(low_stake, high_stake), 1)

        # split the top holding between enough people that nobody gets near the threshold
        for _ in range(500):
            n_owners = max(2, math.ceil(stake / 10)) + rng.choice([0, 1])
            split = _pct_split(n_owners, rng)
            if max(split) * stake / 100 < threshold - 5:
                break
        else:
            raise RuntimeError("Could not split a harmless holding")

        holdings = [new_holding(period) for _ in range(n_levels)]   # holdings[0] touches the client

        # make room on the client's register for the holding company
        declared = links[client]
        declared_ids = {d[1] for d in declared}
        room = round(100 - stake, 1)
        scaled = [round(d[2] * room / 100, 1) for d in declared]
        scaled[-1] = round(room - sum(scaled[:-1]), 1)
        assert all(s > 0 for s in scaled), "declared owners squeezed to zero"
        for d, pct in zip(declared, scaled):
            d[2] = pct

        links[client].append(["company", holdings[0], stake])
        for i in range(1, n_levels):
            links.setdefault(holdings[i - 1], []).append(["company", holdings[i], 100.0])
        for pct in split:
            links.setdefault(holdings[-1], []).append(["person", new_person(), pct])

        # self-check: nobody behind the holding reaches the threshold
        for pid, value in effective_stakes(links, client).items():
            if pid not in declared_ids:
                assert value < threshold, "a harmless holding created a hidden owner"

    rows = [
        {"owner_type": t, "owner_id": o, "owned_company_id": cid, "pct": p}
        for cid, owners in links.items() for t, o, p in owners
    ]
    tables["ownership_links"] = pd.DataFrame(rows)
    tables["companies"] = pd.DataFrame(companies + new_companies)
    inj.persons = pd.DataFrame(inj.persons.to_dict("records") + new_persons)