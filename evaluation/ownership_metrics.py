import json

import pandas as pd


def planted_chains(key):
    """Hidden owners and near-misses from the answer key."""
    rows = []
    chains = key[key["flag_type"].isin(["hidden_owner", "near_miss_chain"])]
    for row in chains.itertuples():
        d = json.loads(row.details)
        rows.append({
            "company_id": row.company_id, "person_id": row.person_id,
            "flag_type": row.flag_type, "depth": d["depth"],
            "after_evasion": d["after_evasion"],
        })
    return pd.DataFrame(rows)


def _hidden_with_caught(alerts, planted):
    hidden = planted[planted["flag_type"] == "hidden_owner"].copy()
    alerted = set(zip(alerts["company_id"], alerts["person_id"]))
    hidden["caught"] = [(c, p) in alerted
                        for c, p in zip(hidden["company_id"], hidden["person_id"])]
    return hidden


def ownership_metrics(alerts, planted):
    hidden = planted[planted["flag_type"] == "hidden_owner"]
    near = planted[planted["flag_type"] == "near_miss_chain"]
    alerted = set(zip(alerts["company_id"], alerts["person_id"]))
    hidden_pairs = set(zip(hidden["company_id"], hidden["person_id"]))
    near_pairs = set(zip(near["company_id"], near["person_id"]))

    caught = len(alerted & hidden_pairs)
    near_hit = len(alerted & near_pairs)
    return {
        "alerts": len(alerted),
        "caught": caught,
        "recall": caught / max(len(hidden_pairs), 1),
        "precision": caught / len(alerted) if alerted else float("nan"),
        "near_miss_false_alarms": near_hit,
        "other_false_alarms": len(alerted) - caught - near_hit,
    }


def recall_by_depth(alerts, planted):
    return _hidden_with_caught(alerts, planted).groupby("depth")["caught"].mean()


def recall_within_depth(alerts, planted, depth):
    h = _hidden_with_caught(alerts, planted)
    h = h[h["depth"] <= depth]
    return h["caught"].mean(), len(h)


def recall_by_phase(alerts, planted):
    h = _hidden_with_caught(alerts, planted)
    return h.groupby("after_evasion")["caught"].agg(caught="sum", total="count")