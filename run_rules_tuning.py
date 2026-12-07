import pandas as pd

from evaluation.name_metrics import load_key
from screener.data import load_data
from screener.name_match import rule_b, score_names
from shared.normalise import normalise_name

data, key = load_data(), load_key()
companies = data["companies"]
index = pd.Index(companies.loc[companies["is_client"], "company_id"].tolist())
planted = set(key.loc[(key["flag_type"] == "sanctions_match") & key["is_red_flag"], "company_id"])
y = index.isin(planted)

ns = score_names(data, normalise_name)
company_of = ns.people["company_id"].to_numpy()

rows = []
for step in [0, 5, 10, 15, 20, 25, 30, 40]:
    for t in range(40, 91):
        pred = index.isin(list(set(company_of[rule_b(ns, t, step)])))
        tp = int((y & pred).sum())
        fp = int((~y & pred).sum())
        rows.append({"step": step, "threshold": t, "alerts": tp + fp, "tp": tp, "fp": fp,
                     "recall": tp / y.sum(), "precision": tp / (tp + fp) if tp + fp else 0.0})
table = pd.DataFrame(rows)

for target in [0.90, 0.95]:
    ok = table[table["recall"] >= target]
    best = ok.sort_values(["precision", "recall"], ascending=False).groupby("step").head(1)
    print(f"\nBEST PRECISION AT RECALL OF {target:.2f} OR MORE, for each date-of-birth step")
    print(best.sort_values("step").round(3).to_string(index=False))