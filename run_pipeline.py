from pathlib import Path

from evaluation.evaluate_all import evaluate_alerts
from evaluation.name_metrics import load_key
from generator.config import load_config
from screener import settings
from screener.data import load_data
from screener.pipeline import run_pipeline

data = load_data()
alerts = run_pipeline(data)

Path("outputs").mkdir(exist_ok=True)
alerts.to_csv("outputs/alert_queue.csv", index=False)
print(f"settings: name threshold {settings.NAME_THRESHOLD}, depth cap {settings.DEPTH_CAP}")
print(f"{len(alerts)} alerts written to outputs/alert_queue.csv")
print(alerts["flag_type"].value_counts().to_string())

key = load_key()
rates = load_config()["rates"]
n_clients = int(data["companies"]["is_client"].sum())
table, traps = evaluate_alerts(alerts, key, n_clients, rates)

print("\nCAUGHT, MISSED AND FALSELY RAISED, per flag type")
print(table[["flag", "planted", "alerted", "true_positives", "missed",
             "false_alarms", "recall", "precision"]].round(3).to_string(index=False))

print("\nDETECTED RATE vs PLANTED RATE (success criterion: within 2 points)")
print(table[["flag", "planted_rate_pct", "detected_rate_pct",
             "diff_pp", "within_2pp"]].to_string(index=False))

print("\nTRAPS")
print(f"look-alikes wrongly flagged:      {traps['look_alike_false_alarm_rate']:.3f}")
print(f"near-miss chains wrongly flagged: {traps['near_miss_false_alarm_rate']:.3f}")

print("\nEXAMPLE ALERTS")
for flag in ["sanctions_match", "hidden_owner", "document_mismatch", "high_risk_location"]:
    for row in alerts[alerts["flag_type"] == flag].head(1).itertuples():
        print(f" - [{flag}] {row.reason}")