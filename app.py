"""
Streamlit app: chat with the knowledge graph and explore it visually.

    streamlit run app.py
"""

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import config
from pipeline.step4_graph_storage import graph_html, graph_stats, load_networkx
from pipeline.step5_graph_query import GraphRAG, triples_to_graph

st.set_page_config(page_title="TN Schemes Knowledge Graph", page_icon="🕸️", layout="wide")
st.title("🕸️ Tamil Nadu Government Schemes — Knowledge Graph RAG")
st.caption("LangChain · Neo4j Aura · NetworkX · OpenAI")

if not config.GRAPH_FILE.exists():
    st.error("No graph yet. Run `python build_graph.py` first.")
    st.stop()


@st.cache_resource
def get_rag(backend: str) -> GraphRAG:
    return GraphRAG(backend)


@st.cache_data
def get_full_graph_html(selected_types: tuple) -> str:
    graph = load_networkx()
    keep = [n for n, d in graph.nodes(data=True) if d["type"] in selected_types]
    return graph_html(graph.subgraph(keep))


with st.sidebar:
    st.header("Settings")
    options = ["NetworkX (local)"] + (["Neo4j Aura (Cypher)"] if config.neo4j_configured() else [])
    choice = st.radio("Graph backend", options)
    backend = "neo4j" if choice.startswith("Neo4j") else "networkx"
    if not config.neo4j_configured():
        st.info("Add NEO4J_URI and NEO4J_PASSWORD to .env to enable Neo4j Aura.")

    st.header("Try asking")
    for example in [
        "Which schemes are available for farmers?",
        "What benefits does each scheme provide?",
        "Who is eligible and what is the income limit?",
        "Which documents do I need to apply?",
        "Where do I submit the application?",
    ]:
        if st.button(example, use_container_width=True):
            st.session_state.pending = example
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

chat_tab, graph_tab = st.tabs(["💬 Chat", "🕸️ Explore the graph"])

# ---------------- Chat ----------------
with chat_tab:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    def show_details(result):
        with st.expander(f"🔍 How the graph answered ({result['backend']})"):
            st.write("**Search terms:**", ", ".join(result["terms"]) or "—")
            st.write("**Matched entities:**", ", ".join(result["matched_entities"]) or "—")
            if result["cypher"]:
                st.write("**Generated Cypher:**")
                st.code(result["cypher"], language="cypher")
                if result["cypher_result"]:
                    st.dataframe(pd.DataFrame(result["cypher_result"]), use_container_width=True)
            if result["triples"]:
                st.write(f"**Graph facts used ({len(result['triples'])}):**")
                st.dataframe(pd.DataFrame(result["triples"])[["source", "relation", "target"]],
                             use_container_width=True, hide_index=True)
                components.html(graph_html(triples_to_graph(result["triples"]), height="380px"), height=400)
            for url, title in result["sources"]:
                if url:
                    st.markdown(f"- Source: [{title or url}]({url})")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "result" in message:
                show_details(message["result"])

    question = st.chat_input("Ask about a Tamil Nadu government scheme…") or st.session_state.pop("pending", None)
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching the knowledge graph…"):
                history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
                result = get_rag(backend).ask(question, history)
            st.markdown(result["answer"])
            show_details(result)
        st.session_state.messages += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": result["answer"], "result": result},
        ]

# ---------------- Graph explorer ----------------
with graph_tab:
    graph = load_networkx()
    stats = graph_stats(graph)

    c1, c2, c3 = st.columns(3)
    c1.metric("Entities (nodes)", stats["nodes"])
    c2.metric("Relationships (edges)", stats["edges"])
    c3.metric("Connected groups", stats["connected_components"])

    left, right = st.columns(2)
    with left:
        st.write("**Entities by type**")
        st.bar_chart(pd.Series(stats["node_types"], name="count"))
    with right:
        st.write("**Most connected entities** (degree centrality, NetworkX)")
        st.dataframe(pd.DataFrame(stats["top_hubs"], columns=["Entity", "Type", "Connections"]),
                     use_container_width=True, hide_index=True)

    all_types = sorted(stats["node_types"])
    selected = st.multiselect("Show node types", all_types, default=all_types)
    components.html(get_full_graph_html(tuple(selected)), height=670)
    st.caption("Drag nodes to move them, scroll to zoom, hover for details.")
