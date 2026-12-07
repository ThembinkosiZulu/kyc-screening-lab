import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from evaluation.name_metrics import load_key
from screener.data import load_data
from screener.name_match import rule_b, score_names
from shared.normalise import normalise_name

data, key = load_data(), load_key()
companies = data["companies"]
index = pd.Index(companies.loc[companies["is_client"], "company_id"].tolist())
planted = set(key.loc[(key["flag_type"] == "sanctions_match") & key["is_red_flag"], "company_id"])
y = np.asarray(index.isin(planted))

ns = score_names(data, normalise_name)
company_of = ns.people["company_id"].to_numpy()

grid, flags = [], []
for step in [0, 5, 10, 15, 20, 25, 30]:
    for t in range(40, 91):
        grid.append((step, t))
        flags.append(np.asarray(index.isin(list(set(company_of[rule_b(ns, t, step)])))))
P = np.array(flags)                       # settings x companies


def choose(train, target):
    """The (step, threshold) with the best precision that still reaches the target recall."""
    tp = (P[:, train] & y[train]).sum(axis=1)
    fp = (P[:, train] & ~y[train]).sum(axis=1)
    recall = tp / y[train].sum()
    precision = tp / np.maximum(tp + fp, 1)
    if (recall >= target).any():
        return int(np.argmax(np.where(recall >= target, precision + 1e-6 * recall, -1.0)))
    return int(np.argmax(recall))


print("Rules tuned on part of the data and scored on the rest (5 folds x 5 repeats)")
for target in [0.90, 0.95]:
    tp = fp = fn = 0
    used = []
    for seed in range(1, 6):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for train, test in cv.split(index, y):
            k = choose(train, target)
            used.append(grid[k])
            pred = P[k, test]
            tp += int((pred & y[test]).sum())
            fp += int((pred & ~y[test]).sum())
            fn += int((~pred & y[test]).sum())
    print(f"\ntuned for recall of {target:.2f} or more on the training part")
    print(f"  recall {tp / (tp + fn):.3f} | precision {tp / (tp + fp):.3f} | "
          f"alerts per run {(tp + fp) / 5:.0f} | false alarms per run {fp / 5:.0f}")
    print("  steps chosen:", dict(pd.Series([s for s, _ in used]).value_counts().sort_index()))