import networkx as nx


def chain_dot(client, links, companies, persons, alerts, high_risk):
    """Graphviz text for the ownership chain above one client."""
    graph = nx.DiGraph()
    for r in links.itertuples():
        graph.add_edge(r.owner_id, r.owned_company_id, pct=float(r.pct))

    nodes = nx.ancestors(graph, client) | {client}
    sub = graph.subgraph(nodes)
    comp = companies.set_index("company_id")
    person = persons.set_index("person_id")
    hidden = set(alerts[(alerts["company_id"] == client)
                        & (alerts["flag_type"] == "hidden_owner")]["subject_id"])

    lines = ["digraph G {", "rankdir=BT;", 'node [shape=box, style=filled, fontsize=10];']
    for node in sub.nodes:
        if node in comp.index:
            row = comp.loc[node]
            label = f"{row['name']}\\n{node}\\n{row['country_of_registration']}"
            if row["country_of_registration"] in high_risk:
                color = "lightcoral"
            elif node == client:
                color = "lightblue"
            else:
                color = "lightgrey"
        else:
            name = person.loc[node, "full_name"] if node in person.index else node
            label = f"{name}\\n{node}"
            color = "gold" if node in hidden else "white"
        label = label.replace('"', "'")
        lines.append(f'"{node}" [label="{label}", fillcolor="{color}"];')
    for u, v, data in sub.edges(data=True):
        lines.append(f'"{u}" -> "{v}" [label="{data["pct"]:g}%"];')
    lines.append("}")
    return "\n".join(lines)