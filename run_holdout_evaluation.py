from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from evaluation.name_metrics import load_key
from screener.data import load_data
from screener.features import build_features
from screener.name_match import rule_b, score_names
from screener.pipeline import run_pipeline
from shared.normalise import normalise_name

FLAGS = ["sanctions_match", "hidden_owner", "document_mismatch", "high_risk_location"]
STEPS = [0, 5, 10, 15, 20, 25, 30]
TARGET_RECALL = 0.95


def counts(y, pred):
    return {"tp": int((y & pred).sum()), "fp": int((~y & pred).sum()),
            "fn": int((y & ~pred).sum())}


def planted(key, flag, index):
    ids = set(key.loc[(key["flag_type"] == flag) & key["is_red_flag"], "company_id"])
    return np.asarray(index.isin(list(ids)))


def load_world(data_dir, key_path):
    data, key = load_data(data_dir), load_key(key_path)
    companies = data["companies"]
    index = pd.Index(companies.loc[companies["is_client"], "company_id"].tolist())
    ns = score_names(data, normalise_name)
    return {
        "key": key, "index": index, "ns": ns,
        "company_of": ns.people["company_id"].to_numpy(),
        "X": build_features(data).reindex(index),
        "alerts": run_pipeline(data),
    }


def rule_flags(w, threshold, step):
    flagged = set(w["company_of"][rule_b(w["ns"], threshold, step)])
    return np.asarray(w["index"].isin(list(flagged)))


def alerted(w, flag_types):
    a = w["alerts"]
    ids = set(a.loc[a["flag_type"].isin(flag_types), "company_id"])
    return np.asarray(w["index"].isin(list(ids)))


def new_model(seed=42):
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                  class_weight="balanced_subsample", random_state=seed)


def pick(recalls, precisions):
    """Best precision among the settings that reach the target recall."""
    recalls, precisions = np.asarray(recalls), np.asarray(precisions)
    ok = recalls >= TARGET_RECALL
    if ok.any():
        return int(np.argmax(np.where(ok, precisions + 1e-6 * recalls, -1.0)))
    return int(np.argmax(recalls))


test_runs = sorted(Path("runs").glob("seed*"))
if not test_runs:
    raise SystemExit("No test datasets found. Run generate.py with --seed and --out first.")

# step 1: choose every setting on the development data (the default seed) only
dev = load_world("data", "answer_key/answer_key.csv")
y_dev = planted(dev["key"], "sanctions_match", dev["index"])

grid = [(s, t) for s in STEPS for t in range(40, 91)]
rec, prec = [], []
for s, t in grid:
    c = counts(y_dev, rule_flags(dev, t, s))
    rec.append(c["tp"] / y_dev.sum())
    prec.append(c["tp"] / max(c["tp"] + c["fp"], 1))
best_step, best_threshold = grid[pick(rec, prec)]

oof = np.mean([
    cross_val_predict(new_model(s), dev["X"], y_dev,
                      cv=StratifiedKFold(5, shuffle=True, random_state=s),
                      method="predict_proba")[:, 1]
    for s in (1, 2, 3)], axis=0)
cuts = np.round(np.arange(0.05, 0.96, 0.05), 2)
rec, prec = [], []
for cut in cuts:
    c = counts(y_dev, oof >= cut)
    rec.append(c["tp"] / y_dev.sum())
    prec.append(c["tp"] / max(c["tp"] + c["fp"], 1))
best_cut = float(cuts[pick(rec, prec)])

models = {flag: new_model().fit(dev["X"], planted(dev["key"], flag, dev["index"]))
          for flag in FLAGS}
print(f"Chosen on the development data only: rules step {best_step}, threshold "
      f"{best_threshold}; ML cut-off {best_cut}")

# step 2: score everything on datasets built with different seeds
rows = []


def add(seed, flag, method, y, pred):
    rows.append({"seed": seed, "flag": flag, "method": method, **counts(y, pred)})


for run in test_runs:
    w = load_world(f"{run}/data", f"{run}/answer_key/answer_key.csv")
    for flag in FLAGS:
        y = planted(w["key"], flag, w["index"])
        add(run.name, flag, "rules (settings 60 / step 10)", y, alerted(w, [flag]))
        add(run.name, flag, "ML (cut-off 0.5)", y,
            models[flag].predict_proba(w["X"])[:, 1] >= 0.5)
        if flag == "sanctions_match":
            add(run.name, flag, "rules tuned on the development data", y,
                rule_flags(w, best_threshold, best_step))
            add(run.name, flag, "ML tuned on the development data", y,
                models[flag].predict_proba(w["X"])[:, 1] >= best_cut)
        if flag == "hidden_owner":
            add(run.name, flag, "rules + untraceable alert", y,
                alerted(w, ["hidden_owner", "untraceable_structure"]))

res = pd.DataFrame(rows)
summary = []
for (flag, method), g in res.groupby(["flag", "method"], sort=False):
    tp, fp, fn = g["tp"].sum(), g["fp"].sum(), g["fn"].sum()
    per_dataset = g["tp"] / (g["tp"] + g["fn"])
    summary.append({
        "flag": flag, "method": method,
        "recall": tp / (tp + fn),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall_min": per_dataset.min(), "recall_max": per_dataset.max(),
        "false_alarms_per_dataset": fp / len(g), "missed_per_dataset": fn / len(g),
        "datasets": len(g),
    })
summary = pd.DataFrame(summary)

Path("outputs").mkdir(exist_ok=True)
summary.to_csv("outputs/holdout_results.csv", index=False)
res.to_csv("outputs/holdout_by_dataset.csv", index=False)

print(f"\nRESULTS ON {len(test_runs)} NEW DATASETS (pooled, company level)")
print(summary.round(3).to_string(index=False))