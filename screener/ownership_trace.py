import networkx as nx
import pandas as pd

ALERT_COLUMNS = ["company_id", "person_id", "effective_stake", "depth", "path", "reason"]


def build_graph(links):
    """One arrow per link: owner -> owned company, labelled with the percentage."""
    graph = nx.DiGraph()
    for row in links.itertuples():
        graph.add_node(row.owner_id, kind=row.owner_type)
        graph.add_node(row.owned_company_id, kind="company")
        graph.add_edge(row.owner_id, row.owned_company_id, pct=float(row.pct))
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("The ownership links contain a loop")
    return graph


def trace_client(graph, client, max_depth):
    """Walk up from a client, following at most max_depth links.
    Returns {person_id: [(share_in_percent, path), ...]}, one entry per path."""
    found = {}

    def walk(node, factor, path):
        if len(path) > max_depth:        # no more links may be followed
            return
        for owner in graph.predecessors(node):
            share = factor * graph[owner][node]["pct"] / 100
            new_path = [owner] + path
            if graph.nodes[owner]["kind"] == "person":
                found.setdefault(owner, []).append((share, new_path))
            else:
                walk(owner, share, new_path)

    walk(client, 100.0, [client])
    return found


def hidden_owner_alerts(graph, clients, max_depth, threshold):
    """People who own at least `threshold` percent of a client through chains
    of companies, but are not declared as direct owners."""
    rows = []
    for client in clients:
        if client not in graph:
            continue
        direct = {o for o in graph.predecessors(client)
                  if graph.nodes[o]["kind"] == "person"}
        for person, paths in trace_client(graph, client, max_depth).items():
            total = sum(share for share, _ in paths)
            if total >= threshold and person not in direct:
                _, best = max(paths, key=lambda item: item[0])
                depth = len(best) - 1
                rows.append({
                    "company_id": client,
                    "person_id": person,
                    "effective_stake": round(total, 2),
                    "depth": depth,
                    "path": " -> ".join(best),
                    "reason": (f"{person} owns {total:.1f}% of {client} through {depth} "
                               f"ownership links ({' -> '.join(best)}) "
                               f"but is not declared as an owner"),
                })
    return pd.DataFrame(rows, columns=ALERT_COLUMNS)