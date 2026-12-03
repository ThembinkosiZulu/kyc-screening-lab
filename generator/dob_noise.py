import json
from datetime import date


def swap_adjacent_digits(iso, rng, valid_only=False):
    """Swap two neighbouring different digits of a date like 1962-02-20."""
    digits = iso.replace("-", "")
    spots = [i for i in range(len(digits) - 1) if digits[i] != digits[i + 1]]
    rng.shuffle(spots)
    for i in spots:
        swapped = digits[:i] + digits[i + 1] + digits[i] + digits[i + 2:]
        text = f"{swapped[:4]}-{swapped[4:6]}-{swapped[6:]}"
        if valid_only:
            try:
                date.fromisoformat(text)
            except ValueError:
                continue
        return text
    return iso


def degrade_dob(value, mix, rng, kind=None):
    """Return (text, kind) for one date of birth. `kind` can be forced."""
    if kind is None:
        kind = rng.choices(list(mix.keys()), weights=list(mix.values()), k=1)[0]
    iso = value.isoformat()
    if kind == "blank":
        return "", kind
    if kind == "year_only":
        return iso[:4], kind
    if kind == "typo":
        return swap_adjacent_digits(iso, rng), kind
    return iso, "complete"

def _exact_kinds(n, mix, rng):
    """A shuffled list of n damage kinds that follows the mix as closely as possible."""
    kinds = []
    for kind, share in mix.items():
        kinds += [kind] * int(share * n)
    while len(kinds) < n:
        kinds.append(rng.choices(list(mix.keys()), weights=list(mix.values()), k=1)[0])
    rng.shuffle(kinds)
    return kinds

def apply_dob_noise(persons, sanctions, key, cfg, rng):
    """Make filed and listed dates of birth messy, and record it in the answer key."""
    persons, sanctions = persons.copy(), sanctions.copy()

    match_ids = key.loc[key["flag_type"] == "sanctions_match", "person_id"].tolist()
    forced = dict(zip(match_ids, _exact_kinds(len(match_ids), cfg["dob_noise"]["persons"], rng)))

    person_text, person_kind = [], {}
    for pid, value in zip(persons["person_id"], persons["date_of_birth"]):
        text, kind = degrade_dob(value, cfg["dob_noise"]["persons"], rng, forced.get(pid))
        person_text.append(text)
        person_kind[pid] = kind
    persons["date_of_birth"] = person_text

    sanction_text, sanction_kind = [], {}
    for sid, value in zip(sanctions["sanction_id"], sanctions["date_of_birth"]):
        text, kind = degrade_dob(value, cfg["dob_noise"]["sanctions"], rng)
        sanction_text.append(text)
        sanction_kind[sid] = kind
    sanctions["date_of_birth"] = sanction_text

    key = key.copy()
    details = []
    for row in key.itertuples():
        d = json.loads(row.details)
        if row.flag_type in ("sanctions_match", "look_alike"):
            d["person_dob_filed"] = person_kind[row.person_id]
            d["sanction_dob_listed"] = sanction_kind[d["sanction_id"]]
        details.append(json.dumps(d, ensure_ascii=False))
    key["details"] = details
    return persons, sanctions, key