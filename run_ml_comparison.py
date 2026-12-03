import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from evaluation.name_metrics import load_key
from generator.config import load_config
from screener.data import load_data
from screener.features import build_features
from screener.pipeline import run_pipeline

FLAGS = ["sanctions_match", "hidden_owner", "document_mismatch", "high_risk_location"]


def scores(y_true, y_pred):
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
    }


def new_model():
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                  class_weight="balanced_subsample", random_state=42)


data, key, cfg = load_data(), load_key(), load_config()
X = build_features(data)
alerts = run_pipeline(data)
period = data["companies"].set_index("company_id").loc[X.index, "period"].to_numpy()
after = period >= cfg["evasion_period"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_rows, time_rows, importances = [], [], {}
probs = {}
for flag in FLAGS:
    planted = set(key.loc[(key["flag_type"] == flag) & key["is_red_flag"], "company_id"])
    y = X.index.isin(planted)
    rules = X.index.isin(set(alerts.loc[alerts["flag_type"] == flag, "company_id"]))

    if flag == "hidden_owner":
        combined = X.index.isin(set(alerts.loc[
            alerts["flag_type"].isin(["hidden_owner", "untraceable_structure"]), "company_id"]))
        cv_rows.append({"flag": flag, "method": "rules + untraceable signal",
                        **scores(y, combined)})
        time_rows.append({"flag": flag, "method": "rules + untraceable signal",
                          "test_positives": int(y[after].sum()),
                          **scores(y[after], combined[after])})

    # test 1: every prediction comes from a model that never saw that company
    prob = cross_val_predict(new_model(), X, y, cv=cv, method="predict_proba")[:, 1]
    probs[flag] = (y, prob)
    for who, pred in [("rules", rules), ("ML", prob >= 0.5)]:
        cv_rows.append({"flag": flag, "method": who, **scores(y, pred)})

    # test 2: learn before the evasion period, test from the evasion period
    model = new_model().fit(X[~after], y[~after])
    for who, pred in [("rules", rules[after]), ("ML", model.predict(X[after]))]:
        time_rows.append({"flag": flag, "method": who,
                          "test_positives": int(y[after].sum()),
                          **scores(y[after], pred)})

    full = new_model().fit(X, y)
    importances[flag] = pd.Series(full.feature_importances_, index=X.columns).nlargest(3)

cv_table = pd.DataFrame(cv_rows)
time_table = pd.DataFrame(time_rows)
cv_table.to_csv("outputs/ml_vs_rules_cv.csv", index=False)
time_table.to_csv("outputs/ml_vs_rules_evasion.csv", index=False)

print("1. RULES vs ML on companies the model has not seen (5-fold, company level)")
print(cv_table.round(3).to_string(index=False))

print(f"\n2. LEARN BEFORE PERIOD {cfg['evasion_period']}, TEST FROM PERIOD {cfg['evasion_period']}")
print(time_table.round(3).to_string(index=False))

print("\n3. WHAT THE ML MODEL RELIES ON (top 3 features per flag)")
for flag, imp in importances.items():
    print(f"\n{flag}")
    print(imp.round(3).to_string())

print("\n4. ML AT DIFFERENT PROBABILITY THRESHOLDS (5-fold, company level)")
rows = []
for flag, (y, prob) in probs.items():
    for t in [0.1, 0.2, 0.3, 0.4, 0.5]:
        rows.append({"flag": flag, "prob_threshold": t, **scores(y, prob >= t)})
print(pd.DataFrame(rows).round(3).to_string(index=False))