import json

import pandas as pd

from evaluation.name_metrics import load_key
from screener.data import load_data
from screener.name_match import rule_b, score_names
from shared.normalise import normalise_name

THRESHOLD = 60

data, key = load_data(), load_key()
ns = score_names(data, normalise_name)
alerted = pd.Series(rule_b(ns, THRESHOLD), index=ns.people["person_id"])

rows = []
for row in key[key["flag_type"].isin(["sanctions_match", "look_alike"])].itertuples():
    d = json.loads(row.details)
    rows.append({
        "flag": row.flag_type,
        "person_dob": d.get("person_dob_filed"),
        "sanction_dob": d.get("sanction_dob_listed"),
        "lookalike_dob_mode": d.get("dob_mode"),
        "alerted": bool(alerted[row.person_id]),
    })
df = pd.DataFrame(rows)

print(f"Rule B at threshold {THRESHOLD}")
matches = df[df["flag"] == "sanctions_match"]
print("\nSANCTIONS MATCHES caught, by how the person's date of birth was filed")
print(matches.groupby("person_dob")["alerted"].agg(caught="sum", total="count").to_string())
print("\nSANCTIONS MATCHES caught, by how the sanctions entry's date was listed")
print(matches.groupby("sanction_dob")["alerted"].agg(caught="sum", total="count").to_string())
look = df[df["flag"] == "look_alike"]
print("\nLOOK-ALIKES wrongly flagged, by how their date of birth was built")
print(look.groupby("lookalike_dob_mode")["alerted"].agg(flagged="sum", total="count").to_string())