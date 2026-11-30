from generator.clean import _random_dob
from generator.names import make_name
from generator.variants import _has
from rapidfuzz import fuzz

from shared.normalise import normalise_name
from datetime import date

from generator.dob_noise import swap_adjacent_digits


def _compose(culture, p):
    """Put name parts together the way each culture writes them."""
    given, family = p["given_name"], p["family_name"]
    second = p.get("second_surname")
    prefix = p["name_prefix"] if _has(p, "name_prefix") else None

    if culture == "chinese":
        return f"{family} {given}"
    if culture == "spanish":
        return f"{given} {family} {second}"
    if culture == "arabic":
        return f"{given} {prefix}{family}" if prefix else f"{given} {family}"
    # german and south_african
    return f"{given} {prefix} {family}" if prefix else f"{given} {family}"


def _lookalike_dob(true_dob, cfg, rng):
    """Date of birth for a look-alike: far away, same year, or one digit slip away."""
    modes = list(cfg["lookalike_dob_mix"].keys())
    weights = list(cfg["lookalike_dob_mix"].values())
    mode = rng.choices(modes, weights=weights, k=1)[0]

    if mode == "same_year":
        start = date(true_dob.year, 1, 1).toordinal()
        for _ in range(200):
            candidate = date.fromordinal(start + rng.randrange(365))
            if abs((candidate - true_dob).days) > 30:
                return candidate, mode
    if mode == "near_typo":
        text = swap_adjacent_digits(true_dob.isoformat(), rng, valid_only=True)
        if text != true_dob.isoformat():
            return date.fromisoformat(text), mode

    candidate = _random_dob(rng)
    while abs((candidate - true_dob).days) <= 365:
        candidate = _random_dob(rng)
    return candidate, "far"


def make_lookalike(entry, cfg, rng, sanction_names):
    """An innocent person with a name similar to a sanctioned person,
    but a different name, a different date of birth, and no real link."""
    culture = entry["culture"]

    for _ in range(200):
        other = make_name(culture, rng)
        parts = {
            "given_name": entry["given_name"],
            "family_name": entry["family_name"],
            "second_surname": entry["second_surname"] if _has(entry, "second_surname") else None,
            "name_prefix": entry["name_prefix"] if _has(entry, "name_prefix") else None,
        }

        if rng.random() < 0.5:
            parts["given_name"] = other["given_name"]
            kind = "same_family_new_given"
        else:
            for key in ("family_name", "second_surname", "name_prefix"):
                parts[key] = other[key]
            kind = "same_given_new_family"

        full = _compose(culture, parts)
        if full == entry["full_name"] or full in sanction_names:
            continue
        if fuzz.token_sort_ratio(full, entry["full_name"],
                                 processor=normalise_name) >= cfg["collision_max_similarity"]:
            continue

        dob, dob_mode = _lookalike_dob(entry["date_of_birth"], cfg, rng)

        return {
            **parts,
            "full_name": full,
            "culture": culture,
            "date_of_birth": dob,
            "country": rng.choice(cfg["low_risk_countries"]),
            "lookalike_of": entry["sanction_id"],
            "lookalike_kind": kind,
            "dob_mode": dob_mode,
        }

    raise RuntimeError("Could not build a look-alike name")