import json

from evaluation.name_metrics import load_key
from screener.data import load_data
from screener.name_match import rule_b, score_names
from screener.normalise import normalise_baseline

data, key = load_data(), load_key()
ns = score_names(data, normalise_baseline)
alerted = rule_b(ns, 60)

position = {pid: i for i, pid in enumerate(ns.people["person_id"])}
matches = key[key["flag_type"] == "sanctions_match"]
for row in matches.itertuples():
    i = position[row.person_id]
    if not alerted[i]:
        d = json.loads(row.details)
        print(f"MISSED {row.person_id}: '{d['planted_name']}' vs '{d['sanctioned_name']}' "
              f"| best score {ns.scores[i].max():.1f} | changes {d['changes']}")python show_misses.py