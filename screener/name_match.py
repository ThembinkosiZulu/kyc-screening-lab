from dataclasses import dataclass

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

# how well two dates of birth agree
CONTRADICT, UNKNOWN, CONSISTENT, EXACT = 0, 1, 2, 3


@dataclass
class NameScores:
    people: pd.DataFrame      # one row per screened person
    sanction_ids: list
    scores: np.ndarray        # people x sanctions entries, name similarity 0-100
    dob_class: np.ndarray     # people x sanctions entries: CONTRADICT/UNKNOWN/CONSISTENT/EXACT


def screened_people(data):
    """Every director and declared person-owner of every client company."""
    companies = data["companies"]
    clients = set(companies.loc[companies["is_client"], "company_id"])

    directors = data["directors"][["company_id", "person_id"]].assign(role="director")
    links = data["ownership_links"]
    owners = (links.loc[links["owner_type"] == "person", ["owned_company_id", "owner_id"]]
              .rename(columns={"owned_company_id": "company_id", "owner_id": "person_id"})
              .assign(role="owner"))

    both = pd.concat([directors, owners])
    both = both[both["company_id"].isin(clients)]
    roles = (both.groupby(["company_id", "person_id"])["role"]
             .agg(lambda s: "+".join(sorted(set(s)))).reset_index())
    people = roles.merge(
        data["persons"][["person_id", "full_name", "date_of_birth"]], on="person_id")
    return people.sort_values(["company_id", "person_id"]).reset_index(drop=True)


def _one_swap(a, b):
    """True if two full dates differ only by two neighbouring digits swapped."""
    if len(a) != 10 or len(b) != 10:
        return False
    x, y = a.replace("-", ""), b.replace("-", "")
    diff = [i for i in range(len(x)) if x[i] != y[i]]
    return (len(diff) == 2 and diff[1] == diff[0] + 1
            and x[diff[0]] == y[diff[1]] and x[diff[1]] == y[diff[0]])


def dob_agreement(person_dob, sanction_dob):
    """Compare two dates of birth that may be blank, year-only or complete."""
    p = person_dob if isinstance(person_dob, str) else ""
    s = sanction_dob if isinstance(sanction_dob, str) else ""
    if not p or not s:
        return UNKNOWN
    if p == s:
        return EXACT if len(p) == 10 else CONSISTENT
    if len(p) == 4 or len(s) == 4:
        return CONSISTENT if p[:4] == s[:4] else CONTRADICT
    return CONSISTENT if _one_swap(p, s) else CONTRADICT


def score_names(data, normalise):
    """Score every screened person against every sanctions entry."""
    people = screened_people(data)
    sanctions = data["sanctions_list"]

    queries = [normalise(n) for n in people["full_name"]]
    choices = [normalise(n) for n in sanctions["full_name"]]
    scores = process.cdist(queries, choices, scorer=fuzz.token_sort_ratio, dtype=np.float32)

    person_dob = people["date_of_birth"].tolist()
    sanction_dob = sanctions["date_of_birth"].tolist()
    dob_class = np.empty((len(person_dob), len(sanction_dob)), dtype=np.int8)
    for i, p in enumerate(person_dob):
        for j, s in enumerate(sanction_dob):
            dob_class[i, j] = dob_agreement(p, s)

    return NameScores(people, sanctions["sanction_id"].tolist(), scores, dob_class)


def rule_a(ns, threshold):
    """Name only: alert if the best name score reaches the threshold."""
    return ns.scores.max(axis=1) >= threshold


def rule_b_mask(ns, threshold, step=10):
    """People x sanctions entries: True where the name score is high enough for
    the strength of the date-of-birth evidence.
      exact date of birth:           threshold
      same year or one digit slip:   threshold + step
      date of birth missing:         threshold + 2 * step
      date of birth contradicts:     never"""
    needed = np.select(
        [ns.dob_class == EXACT, ns.dob_class == CONSISTENT, ns.dob_class == UNKNOWN],
        [threshold, threshold + step, threshold + 2 * step],
        default=np.inf,
    )
    return ns.scores >= needed


def rule_b(ns, threshold, step=10):
    """Name plus date of birth: alert if any sanctions entry passes."""
    return rule_b_mask(ns, threshold, step).any(axis=1)