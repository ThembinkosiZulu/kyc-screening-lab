import pandas as pd


def untraceable_clients(graph, clients, cap):
    """Clients whose ownership chain continues beyond the depth cap."""
    rows = []
    for client in clients:
        if client not in graph:
            continue
        frontier = [client]
        for _ in range(cap):
            frontier = [owner for node in frontier
                        for owner in graph.predecessors(node)
                        if graph.nodes[owner]["kind"] == "company"]
        if any(graph.in_degree(node) > 0 for node in frontier):
            rows.append({
                "company_id": client,
                "reason": (f"Ownership chain continues beyond the {cap}-link tracing cap, "
                           f"so owners above that level were not checked"),
            })
    return pd.DataFrame(rows, columns=["company_id", "reason"])