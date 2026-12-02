import pandas as pd

FLAGS = ["sanctions_match", "hidden_owner", "document_mismatch", "high_risk_location"]


def _pairs(df, subject_col):
    return set(zip(df["company_id"], df[subject_col]))


def evaluate_alerts(alerts, key, n_clients, rates):
    """Compare the alert queue with the answer key, per flag type.
    A case is (company, subject): the person for person flags, the company otherwise."""
    rows = []
    for flag in FLAGS:
        planted = key[(key["flag_type"] == flag) & key["is_red_flag"]]
        subject = planted["person_id"].fillna(planted["company_id"])
        planted_pairs = set(zip(planted["company_id"], subject))

        found = alerts[alerts["flag_type"] == flag]
        alerted_pairs = _pairs(found, "subject_id")
        tp = alerted_pairs & planted_pairs

        configured = rates[flag] * 100
        detected = found["company_id"].nunique() / n_clients * 100
        rows.append({
            "flag": flag,
            "planted": len(planted_pairs),
            "alerted": len(alerted_pairs),
            "true_positives": len(tp),
            "missed": len(planted_pairs) - len(tp),
            "false_alarms": len(alerted_pairs) - len(tp),
            "recall": len(tp) / max(len(planted_pairs), 1),
            "precision": len(tp) / len(alerted_pairs) if alerted_pairs else float("nan"),
            "planted_rate_pct": round(configured, 2),
            "detected_rate_pct": round(detected, 2),
            "diff_pp": round(detected - configured, 2),
            "within_2pp": abs(detected - configured) <= 2,
        })

    def trap_rate(trap_flag, alert_flag):
        trap = key[key["flag_type"] == trap_flag]
        trap_pairs = set(zip(trap["company_id"], trap["person_id"]))
        alerted = _pairs(alerts[alerts["flag_type"] == alert_flag], "subject_id")
        return len(alerted & trap_pairs) / len(trap_pairs) if trap_pairs else float("nan")

    traps = {
        "look_alike_false_alarm_rate": trap_rate("look_alike", "sanctions_match"),
        "near_miss_false_alarm_rate": trap_rate("near_miss_chain", "hidden_owner"),
    }
    return pd.DataFrame(rows), traps