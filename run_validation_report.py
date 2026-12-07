import json
from pathlib import Path

from evaluation.evaluate_all import evaluate_alerts
from evaluation.name_metrics import load_key
from evaluation.report_tables import build_taxonomy, evasion_check, recall_by_period, evasion_monitor
from generator.config import load_config
from screener import settings
from screener.data import load_data
from screener.pipeline import run_pipeline

cfg = load_config()
data, key = load_data(), load_key()
alerts = run_pipeline(data)
companies = data["companies"]
n_clients = int(companies["is_client"].sum())
Path("outputs").mkdir(exist_ok=True)
alerts.to_csv("outputs/alert_queue.csv", index=False)

print(f"settings: name threshold {settings.NAME_THRESHOLD}, depth cap {settings.DEPTH_CAP}")

table, traps = evaluate_alerts(alerts, key, n_clients, cfg["rates"])
table.to_csv("outputs/validation_summary.csv", index=False)
print("\n1. INJECTED vs DETECTED")
print(table.round(3).to_string(index=False))
print(f"look-alikes wrongly flagged: {traps['look_alike_false_alarm_rate']:.3f} | "
      f"near-miss chains wrongly flagged: {traps['near_miss_false_alarm_rate']:.3f}")

cases = build_taxonomy(alerts, key, data)
cases.to_csv("outputs/error_taxonomy_cases.csv", index=False)
summary = cases.groupby(["flag", "outcome", "reason"]).size().reset_index(name="count")
summary.to_csv("outputs/error_taxonomy_summary.csv", index=False)
print("\n2. ERROR TAXONOMY (why cases were missed or falsely raised)")
print(summary.to_string(index=False))

phase, blocks = recall_by_period(alerts, key, companies, cfg["evasion_period"])
phase.to_csv("outputs/recall_by_phase.csv", index=False)
blocks.to_csv("outputs/recall_by_period_block.csv")
print(f"\n3. RECALL BEFORE AND FROM THE EVASION PERIOD (period {cfg['evasion_period']})")
print(phase.to_string(index=False))
print("\n   Recall per block of 4 periods (row label = first period of the block)")
print(blocks.to_string())

check = evasion_check(alerts, key, companies, settings.DEPTH_CAP)
monitor = evasion_monitor(alerts, key, companies, settings.DEPTH_CAP)
print("\n4. EVASION EVENT DETECTION")
for name, value in {**check, **monitor}.items():
    print(f"   {name}: {value}")

Path("outputs/evasion_check.json").write_text(json.dumps({**check, **monitor}, default=int))