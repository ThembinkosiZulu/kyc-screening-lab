import pandas as pd

from evaluation.name_metrics import load_key
from evaluation.ownership_metrics import (
    ownership_metrics, planted_chains, recall_by_depth,
    recall_by_phase, recall_within_depth)
from screener.data import load_data
from screener.ownership_trace import build_graph, hidden_owner_alerts
from pathlib import Path


THRESHOLD = 25       # ownership threshold from public guidance
AGREED_DEPTH = 4     # agreed tracing depth

data, key = load_data(), load_key()
graph = build_graph(data["ownership_links"])
companies = data["companies"]
clients = companies.loc[companies["is_client"], "company_id"].tolist()
planted = planted_chains(key)

rows, by_depth = [], {}
for cap in range(1, 9):
    alerts = hidden_owner_alerts(graph, clients, cap, THRESHOLD)
    rows.append({"depth_cap": cap, **ownership_metrics(alerts, planted)})
    by_depth[cap] = recall_by_depth(alerts, planted)

print("OVERALL, by tracing depth cap")
print(pd.DataFrame(rows).round(3).to_string(index=False))

Path("outputs").mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv("outputs/depth_sweep.csv", index=False)

print("\nHIDDEN-OWNER RECALL by planted chain depth (rows) and depth cap (columns)")
print(pd.DataFrame(by_depth).round(2).to_string())

alerts = hidden_owner_alerts(graph, clients, AGREED_DEPTH, THRESHOLD)
recall, n = recall_within_depth(alerts, planted, AGREED_DEPTH)
print(f"\nAT THE AGREED DEPTH ({AGREED_DEPTH}): recall on hidden owners planted "
      f"up to that depth = {recall:.3f} ({n} cases)")
print("\nAT THE AGREED DEPTH, by period (after_evasion = chains from the evasion period)")
print(recall_by_phase(alerts, planted).to_string())

print("\nEXAMPLE ALERTS")
for row in alerts.head(3).itertuples():
    print(" -", row.reason)