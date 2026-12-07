import json

import pandas as pd
from rapidfuzz import fuzz

from screener import settings
from screener.name_match import CONSISTENT, CONTRADICT, EXACT, UNKNOWN, dob_agreement
from shared.normalise import normalise_name

FLAGS = ["sanctions_match", "hidden_owner", "document_mismatch", "high_risk_location"]
DOB_LABEL = {EXACT: "exact", CONSISTENT: "consistent", UNKNOWN: "missing",
             CONTRADICT: "contradicting"}
EXTRA_STEPS = {EXACT: 0, CONSISTENT: 1, UNKNOWN: 2}


def _subject(row):
    return row.person_id if isinstance(row.person_id, str) else row.company_id


def _missed_reason(flag, d, person_id, persons_dob, sanctions_dob):
    if flag == "sanctions_match":
        score = fuzz.token_sort_ratio(d["planted_name"], d["sanctioned_name"],
                                      processor=normalise_name)
        level = dob_agreement(persons_dob.get(person_id), sanctions_dob.get(d["sanction_id"]))
        if level == CONTRADICT:
            return "date of birth contradicts the sanctions entry (damaged by a typo)"
        if score < settings.NAME_THRESHOLD:
            return "name changed too much (score below the name threshold)"
        if score < settings.NAME_THRESHOLD + EXTRA_STEPS[level] * settings.DOB_STEP:
            return (f"weak date-of-birth evidence ({DOB_LABEL[level]}) "
                    f"required a higher name score")
        return "other"
    if flag == "hidden_owner":
        return "chain deeper than the tracing cap" if d["depth"] > settings.DEPTH_CAP else "other"
    if flag == "high_risk_location":
        return ("high-risk holding company beyond the tracing cap"
                if d["level"] > settings.DEPTH_CAP else "other")
    return "other"


def _false_reason(flag, reason_text, pair, look, near):
    if flag == "sanctions_match":
        if pair in look:
            return "look-alike (trap) flagged"
        if "matches exactly" in reason_text:
            return "clean person: close name and the same date of birth"
        if "consistent" in reason_text:
            return "clean person: close name and a consistent date of birth"
        if "missing" in reason_text:
            return "clean person: close name and a missing date of birth"
        return "clean person: other"
    if flag == "hidden_owner":
        return "near-miss chain flagged" if pair in near else "unplanted person flagged"
    return "alert on an unplanted company"


def build_taxonomy(alerts, key, data):
    """One row per missed case and per false alarm, with a reason."""
    persons_dob = dict(zip(data["persons"]["person_id"], data["persons"]["date_of_birth"]))
    sanctions_dob = dict(zip(data["sanctions_list"]["sanction_id"],
                             data["sanctions_list"]["date_of_birth"]))
    look = {(r.company_id, r.person_id)
            for r in key[key["flag_type"] == "look_alike"].itertuples()}
    near = {(r.company_id, r.person_id)
            for r in key[key["flag_type"] == "near_miss_chain"].itertuples()}

    rows = []
    for flag in FLAGS:
        planted = {}
        for r in key[(key["flag_type"] == flag) & key["is_red_flag"]].itertuples():
            planted[(r.company_id, _subject(r))] = json.loads(r.details)
        found = alerts[alerts["flag_type"] == flag]
        alerted = set(zip(found["company_id"], found["subject_id"]))

        for (company, subject), d in planted.items():
            if (company, subject) not in alerted:
                rows.append({
                    "flag": flag, "outcome": "missed",
                    "company_id": company, "subject_id": subject,
                    "reason": _missed_reason(flag, d, subject, persons_dob, sanctions_dob)})
        for r in found.itertuples():
            pair = (r.company_id, r.subject_id)
            if pair not in planted:
                rows.append({
                    "flag": flag, "outcome": "false_alarm",
                    "company_id": r.company_id, "subject_id": r.subject_id,
                    "reason": _false_reason(flag, r.reason, pair, look, near)})
    return pd.DataFrame(rows, columns=["flag", "outcome", "company_id", "subject_id", "reason"])


def recall_by_period(alerts, key, companies, evasion_period, block=4):
    """Recall per flag, before and from the evasion period, and per block of periods."""
    period_of = dict(zip(companies["company_id"], companies["period"]))
    rows = []
    for flag in FLAGS:
        found = alerts[alerts["flag_type"] == flag]
        alerted = set(zip(found["company_id"], found["subject_id"]))
        for r in key[(key["flag_type"] == flag) & key["is_red_flag"]].itertuples():
            period = int(period_of[r.company_id])
            rows.append({
                "flag": flag,
                "phase": "from evasion period" if period >= evasion_period else "before evasion",
                "block_start": max(1, (period - evasion_period) // block * block + evasion_period),
                "caught": (r.company_id, _subject(r)) in alerted,
            })
    df = pd.DataFrame(rows)
    phase = df.groupby(["flag", "phase"])["caught"].agg(caught="sum", planted="count")
    phase["recall"] = (phase["caught"] / phase["planted"]).round(3)
    blocks = df.groupby(["block_start", "flag"])["caught"].mean().unstack("flag").round(2)
    return phase.reset_index(), blocks


def evasion_check(alerts, key, companies, cap):
    """Was the evasion event (chains deeper than the cap) noticed, and how fast?"""
    period_of = dict(zip(companies["company_id"], companies["period"]))
    chains = key[key["flag_type"].isin(["hidden_owner", "near_miss_chain"])]
    deep = {r.company_id for r in chains.itertuples() if json.loads(r.details)["depth"] > cap}
    signals = alerts[alerts["flag_type"] == "untraceable_structure"]
    flagged = set(signals["company_id"])

    first_deep = min(period_of[c] for c in deep) if deep else None
    first_signal = int(signals["period"].min()) if len(signals) else None
    delay = (first_signal - first_deep) if first_deep is not None and first_signal is not None else None
    return {
        "first_deep_chain_period": first_deep,
        "first_signal_period": first_signal,
        "delay_in_periods": delay,
        "deep_chains_planted": len(deep),
        "deep_chains_flagged": len(deep & flagged),
        "signals_total": len(flagged),
    }

def evasion_monitor(alerts, key, companies, cap,
                    baseline_periods=13, allowance=0.5, limit=3.0):
    """Watch the number of 'untraceable structure' alerts per period and raise an
    alarm when it climbs above its early level (a one-sided CUSUM).
    The monitor uses only the alerts. The answer key is used afterwards, to say
    when the evasion really began."""
    period_of = dict(zip(companies["company_id"], companies["period"]))
    last = int(companies["period"].max())
    signals = alerts[alerts["flag_type"] == "untraceable_structure"]
    counts = signals.groupby("period").size().reindex(range(1, last + 1), fill_value=0)
    baseline = float(counts.loc[1:baseline_periods].mean())

    total, alarm = 0.0, None
    for period, count in counts.items():
        total = max(0.0, total + count - baseline - allowance)
        if period > baseline_periods and total > limit:
            alarm = int(period)
            break

    chains = key[key["flag_type"].isin(["hidden_owner", "near_miss_chain"])]
    deep = {r.company_id for r in chains.itertuples() if json.loads(r.details)["depth"] > cap}
    first_deep = int(min(period_of[c] for c in deep)) if deep else None
    delay = alarm - first_deep if alarm is not None and first_deep is not None else None
    return {
        "baseline_alerts_per_period": round(baseline, 2),
        "alarm_period": alarm,
        "first_deep_chain_period": first_deep,
        "alarm_delay_in_periods": delay,
        "deep_chains_planted": len(deep),
        "deep_chains_flagged": len(deep & set(signals["company_id"])),
        "untraceable_alerts_total": int(signals["company_id"].nunique()),
    }