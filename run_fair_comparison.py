import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from evaluation.name_metrics import load_key
from screener import settings
from screener.data import load_data
from screener.features import build_features
from screener.name_match import rule_b, score_names
from shared.normalise import normalise_name


def scores(y_true, pred):
    tp = int((y_true & pred).sum())
    fp = int((~y_true & pred).sum())
    fn = int((y_true & ~pred).sum())
    return {
        "alerts": tp + fp, "tp": tp, "fp": fp, "fn": fn,
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
    }


data, key = load_data(), load_key()
X = build_features(data)
planted = set(key.loc[(key["flag_type"] == "sanctions_match") & key["is_red_flag"], "company_id"])
y = X.index.isin(planted)

# rules: sweep the name threshold (company level)
ns = score_names(data, normalise_name)
company_of = ns.people["company_id"].to_numpy()
rows = []
for t in range(30, 91):
    flagged = set(company_of[rule_b(ns, t, settings.DOB_STEP)])
    rows.append({"method": "rules", "setting": t,
                 **scores(y, X.index.isin(list(flagged)))})


# ML: sweep the probability cut-off, using predictions from models that never saw the company
def out_of_fold(seed):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    model = RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                   class_weight="balanced_subsample", random_state=seed)
    return cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]


prob = np.mean([out_of_fold(s) for s in (1, 2, 3)], axis=0)
for cut in np.arange(0.05, 0.96, 0.05):
    rows.append({"method": "ML", "setting": round(float(cut), 2),
                 **scores(y, prob >= cut)})

curves = pd.DataFrame(rows)
curves.to_csv("outputs/fair_comparison_curves.csv", index=False)


def best_precision(method, target):
    ok = curves[(curves["method"] == method) & (curves["recall"] >= target)]
    return None if ok.empty else ok.sort_values(["precision", "recall"], ascending=False).iloc[0]


def best_recall(method, budget):
    ok = curves[(curves["method"] == method) & (curves["alerts"] <= budget)]
    return None if ok.empty else ok.sort_values(["recall", "precision"], ascending=False).iloc[0]


def show(row):
    if row is None:
        return "not reachable"
    return (f"setting {row['setting']:>5g} | alerts {int(row['alerts']):4d} | "
            f"recall {row['recall']:.3f} | precision {row['precision']:.3f}")


print(f"{int(y.sum())} planted sanctions companies out of {len(y)} clients")

print("\n1. SAME RECALL: the best precision each method reaches at or above the target recall")
for target in [0.80, 0.85, 0.90, 0.95]:
    print(f"\ntarget recall {target:.2f}")
    print("  rules:", show(best_precision("rules", target)))
    print("  ML:   ", show(best_precision("ML", target)))

print("\n2. SAME WORKLOAD: the best recall each method reaches within an alert budget")
for budget in [50, 60, 75, 100, 125]:
    print(f"\nat most {budget} alerts")
    print("  rules:", show(best_recall("rules", budget)))
    print("  ML:   ", show(best_recall("ML", budget)))

print("\n3. RULES AT DIFFERENT NAME THRESHOLDS (company level)")
look = curves[(curves["method"] == "rules")
              & curves["setting"].isin([45, 50, 55, 60, 65, 70, 75, 80])]
print(look.round(3).to_string(index=False))