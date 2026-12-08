"""
STEP 4 — GRAPH STORAGE

The same knowledge graph is stored in two places:

* Neo4j Aura (cloud graph database) via LangChain's Neo4jGraph.
  Each chunk is also stored as a (:Document) node with [:MENTIONS] links to its entities,
  so answers can be traced back to the original text. Query it with Cypher.

* NetworkX (in-memory Python graph) saved to data/graph.json.
  Works offline, lets you run graph algorithms (centrality, connected components),
  and draws the graph as data/graph.html (interactive) and data/graph.png.
"""

import json
from collections import Counter

import networkx as nx

import config
from pipeline.schema import NODE_COLORS


def node_key(type_: str, name: str) -> str:
    return f"{type_}:{name}"


# ---------------- NetworkX ----------------

def build_networkx(entities: list[dict], relationships: list[dict]) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    for e in entities:
        graph.add_node(node_key(e["type"], e["name"]), name=e["name"], type=e["type"],
                       description=e["description"], chunk_ids=list(e["chunk_ids"]))
    for r in relationships:
        src, tgt = node_key(r["source_type"], r["source"]), node_key(r["target_type"], r["target"])
        if graph.has_edge(src, tgt, key=r["relation"]):
            graph.edges[src, tgt, r["relation"]]["chunk_ids"].append(r["chunk_id"])
        else:
            graph.add_edge(src, tgt, key=r["relation"], type=r["relation"], chunk_ids=[r["chunk_id"]])
    return graph


def save_networkx(graph: nx.MultiDiGraph, path=config.GRAPH_FILE) -> None:
    data = nx.node_link_data(graph, edges="edges")
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_networkx(path=config.GRAPH_FILE) -> nx.MultiDiGraph:
    if not path.exists():
        raise SystemExit(f"{path} not found — run `python build_graph.py` first.")
    data = json.loads(path.read_text(encoding="utf-8"))
    return nx.node_link_graph(data, directed=True, multigraph=True, edges="edges")


def graph_stats(graph: nx.MultiDiGraph, top_n: int = 10) -> dict:
    """Simple graph analytics — handy for the assignment report."""
    centrality = nx.degree_centrality(graph) if graph.number_of_nodes() > 1 else {}
    hubs = sorted(centrality.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "node_types": dict(Counter(d["type"] for _, d in graph.nodes(data=True))),
        "relationship_types": dict(Counter(d["type"] for *_, d in graph.edges(data=True))),
        "connected_components": nx.number_weakly_connected_components(graph) if graph else 0,
        "top_hubs": [(graph.nodes[n]["name"], graph.nodes[n]["type"], graph.degree(n)) for n, _ in hubs],
    }


def graph_html(graph: nx.MultiDiGraph, height: str = "650px") -> str:
    """Interactive drag-and-zoom picture of the graph (pyvis)."""
    from pyvis.network import Network

    net = Network(height=height, width="100%", directed=True, cdn_resources="remote")
    for node, d in graph.nodes(data=True):
        net.add_node(node, label=d["name"][:40], title=f"{d['type']}\n{d.get('description', '')}",
                     color=NODE_COLORS.get(d["type"], "#888888"), size=12 + 2 * min(graph.degree(node), 10))
    for u, v, d in graph.edges(data=True):
        net.add_edge(u, v, label=d["type"], title=d["type"], font={"size": 9}, color="#9ca3af")
    net.force_atlas_2based(spring_length=120)
    return net.generate_html()


def save_png(graph: nx.MultiDiGraph, path=config.GRAPH_PNG) -> None:
    """Static picture for your report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(14, 10))
    layout = nx.spring_layout(graph, k=0.8, seed=42)
    colors = [NODE_COLORS.get(d["type"], "#888888") for _, d in graph.nodes(data=True)]
    nx.draw_networkx_nodes(graph, layout, node_color=colors, node_size=300, ax=ax)
    nx.draw_networkx_edges(graph, layout, edge_color="#bbbbbb", arrows=True, arrowsize=10, ax=ax)
    labels = {n: d["name"][:25] for n, d in graph.nodes(data=True) if d["type"] in ("Scheme", "Department", "BeneficiaryGroup")}
    nx.draw_networkx_labels(graph, layout, labels=labels, font_size=7, ax=ax)
    ax.legend(handles=[Patch(color=c, label=t) for t, c in NODE_COLORS.items()], loc="lower left", fontsize=8)
    ax.set_title("Tamil Nadu Government Schemes — Knowledge Graph")
    ax.axis("off")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------- Neo4j Aura ----------------

def get_neo4j_graph():
    from langchain_neo4j import Neo4jGraph
    return Neo4jGraph(url=config.NEO4J_URI, username=config.NEO4J_USERNAME,
                      password=config.NEO4J_PASSWORD, database=config.NEO4J_DATABASE)


def store_in_neo4j(graph_documents, clear: bool = False) -> dict:
    graph = get_neo4j_graph()
    if clear:
        graph.query("MATCH (n) DETACH DELETE n")
    # include_source=True  -> (:Document)-[:MENTIONS]->(entity) links back to the text
    # baseEntityLabel=True -> every entity also gets an __Entity__ label (makes searching easy)
    graph.add_graph_documents(graph_documents, include_source=True, baseEntityLabel=True)
    graph.refresh_schema()
    counts = graph.query("""
        MATCH (n:__Entity__) WITH count(n) AS entities
        OPTIONAL MATCH (:__Entity__)-[r]->(:__Entity__) RETURN entities, count(r) AS relationships
    """)
    return counts[0] if counts else {}
