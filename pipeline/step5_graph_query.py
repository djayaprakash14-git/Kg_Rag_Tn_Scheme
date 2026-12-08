"""
STEP 5 — GRAPH QUERY (the "RAG" part)

question
  │
  ├─ 1. LLM pulls out search terms ("farmers", "pension", scheme names…)
  │
  ├─ 2a. Neo4j backend:  LLM writes a Cypher query (GraphCypherQAChain)  ──┐
  │      + neighbourhood search around matching entities                   │
  ├─ 2b. NetworkX backend: fuzzy-match entities, walk their neighbours     │
  │                                                                        ▼
  ├─ 3. Graph facts (triples) + the source text of those entities = context
  │
  └─ 4. LLM answers using only that context
"""

import json
from collections import Counter
from difflib import SequenceMatcher

import networkx as nx
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from pydantic import BaseModel, Field

import config
from pipeline.step3_relationship_mapping import normalize
from pipeline.step4_graph_storage import get_neo4j_graph, load_networkx

# ---------------- prompts ----------------

class QuestionTerms(BaseModel):
    terms: list[str] = Field(description="2-6 short English search terms from the question")


TERMS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Pull out the key things to look up in a knowledge graph of Tamil Nadu Government schemes:
scheme names, beneficiary groups (farmers, women, students, widows…), benefit kinds (pension, loan,
scholarship…), document names, departments, offices. Return short English terms; translate Tamil.
If the question says "it" or "that scheme", use the previous question to work out what it means.
Previous question: {previous}"""),
    ("human", "{question}"),
])

CYPHER_TEMPLATE = """You write Neo4j Cypher queries for a knowledge graph of Tamil Nadu Government schemes.

Schema:
{schema}

Rules:
- Use only the node labels, relationship types and directions in the schema.
- Every entity's name is in the `id` property and its details are in `description`.
- Ignore Document nodes and MENTIONS relationships.
- Match names loosely, e.g. WHERE toLower(b.id) CONTAINS 'farmer'
- Return names and descriptions (e.g. s.id, s.description), never whole nodes. Add LIMIT 25.
- Reply with the Cypher query only: no explanation, no backticks.

Examples:
# Which schemes are for farmers?
MATCH (s:Scheme)-[:TARGETS]->(b:BeneficiaryGroup) WHERE toLower(b.id) CONTAINS 'farmer' RETURN s.id AS scheme, s.description AS details LIMIT 25
# What documents are needed for the marriage assistance scheme?
MATCH (s:Scheme)-[:REQUIRES_DOCUMENT]->(d:RequiredDocument) WHERE toLower(s.id) CONTAINS 'marriage' RETURN s.id AS scheme, collect(d.id) AS documents LIMIT 25
# Which department runs the most schemes?
MATCH (d:Department)-[:IMPLEMENTS]->(s:Scheme) RETURN d.id AS department, count(s) AS schemes ORDER BY schemes DESC LIMIT 5

Question: {question}
Cypher query:"""

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You answer questions about Tamil Nadu Government schemes using ONLY the knowledge-graph
information below.
- Graph facts show how things connect; the source text has details such as amounts and steps.
- If the answer isn't there, say you couldn't find it in the knowledge graph and suggest tn.gov.in.
  Never invent schemes, amounts or eligibility rules.
- Name the schemes you used. Use bullet points for eligibility, benefits and documents.
- Reply in the same language as the question (Tamil or English).

Conversation so far:
{history}

Cypher query result:
{cypher_result}

Knowledge graph facts:
{facts}

Source text:
{sources}"""),
    ("human", "{question}"),
])


# ---------------- NetworkX graph search (plain Python, no database) ----------------

def match_score(term: str, name: str) -> float:
    t, n = normalize(term), normalize(name)
    if not t or not n:
        return 0.0
    if t == n:
        return 1.0
    if t in n or n in t:
        return 0.9 if min(len(t), len(n)) >= 4 else 0.5
    term_words = set(t.split())
    overlap = len(term_words & set(n.split())) / len(term_words)
    return max(SequenceMatcher(None, t, n).ratio(), overlap * 0.85)


def find_matching_nodes(graph: nx.MultiDiGraph, terms: list[str], top_n=8, threshold=0.7) -> list[str]:
    scores = {}
    for node, data in graph.nodes(data=True):
        best = max((match_score(term, data["name"]) for term in terms), default=0)
        if best >= threshold:
            scores[node] = best
    return sorted(scores, key=scores.get, reverse=True)[:top_n]


def neighbourhood(graph: nx.MultiDiGraph, seeds: list[str], hops=2, max_nodes=60) -> list[str]:
    """Walk outwards from the matched nodes. After the first hop we only keep expanding
    through Scheme nodes: "farmers" -> schemes for farmers -> those schemes' benefits/rules."""
    undirected = graph.to_undirected(as_view=True)
    visited, frontier = list(dict.fromkeys(seeds)), list(seeds)
    for hop in range(hops):
        next_frontier = []
        for node in frontier:
            if hop > 0 and graph.nodes[node]["type"] != "Scheme":
                continue
            for neighbour in undirected.neighbors(node):
                if neighbour not in visited and len(visited) < max_nodes:
                    visited.append(neighbour)
                    next_frontier.append(neighbour)
        frontier = next_frontier
    return visited


def networkx_triples(graph: nx.MultiDiGraph, nodes: list[str]) -> list[dict]:
    triples = []
    for u, v, data in graph.subgraph(nodes).edges(data=True):
        a, b = graph.nodes[u], graph.nodes[v]
        triples.append({"source": a["name"], "source_type": a["type"], "source_description": a["description"],
                        "relation": data["type"],
                        "target": b["name"], "target_type": b["type"], "target_description": b["description"]})
    return triples


def facts_text(triples: list[dict], extra_entities: list[dict] = ()) -> str:
    if not triples and not extra_entities:
        return "(none found)"
    lines = [f"- {t['source']} ({t['source_type']}) -[{t['relation']}]-> {t['target']} ({t['target_type']})"
             for t in triples]
    details = {}
    for t in triples:
        details[t["source"]] = (t["source_type"], t.get("source_description"))
        details[t["target"]] = (t["target_type"], t.get("target_description"))
    for e in extra_entities:
        details[e["name"]] = (e["type"], e.get("description"))
    lines.append("\nEntity details:")
    lines += [f"- {name} ({type_}): {desc}" for name, (type_, desc) in details.items() if desc]
    return "\n".join(lines)


def triples_to_graph(triples: list[dict]) -> nx.MultiDiGraph:
    """Small graph of just the facts used for an answer (for drawing)."""
    graph = nx.MultiDiGraph()
    for t in triples:
        for side in ("source", "target"):
            graph.add_node(f"{t[side + '_type']}:{t[side]}", name=t[side], type=t[side + "_type"],
                           description=t.get(side + "_description") or "")
        graph.add_edge(f"{t['source_type']}:{t['source']}", f"{t['target_type']}:{t['target']}",
                       key=t["relation"], type=t["relation"])
    return graph


# ---------------- Neo4j graph search ----------------

NEIGHBOURHOOD_CYPHER = """
MATCH (n:__Entity__)
WHERE any(term IN $terms WHERE toLower(n.id) CONTAINS toLower(term))
WITH n LIMIT 10
MATCH (n)-[r]-(m:__Entity__)
WITH DISTINCT startNode(r) AS a, r, endNode(r) AS b
RETURN a.id AS source, [l IN labels(a) WHERE l <> '__Entity__'][0] AS source_type,
       a.description AS source_description, type(r) AS relation,
       b.id AS target, [l IN labels(b) WHERE l <> '__Entity__'][0] AS target_type,
       b.description AS target_description
LIMIT 80
"""

SOURCE_TEXT_CYPHER = """
MATCH (d:Document)-[:MENTIONS]->(n:__Entity__)
WHERE n.id IN $names
RETURN d.text AS text, d.title AS title, d.url AS url, count(n) AS hits
ORDER BY hits DESC LIMIT 3
"""


# ---------------- the question-answering class ----------------

class GraphRAG:
    def __init__(self, backend: str = "networkx"):
        self.backend = backend
        llm = config.get_llm()
        self.terms_chain = TERMS_PROMPT | llm.with_structured_output(QuestionTerms)
        self.answer_chain = ANSWER_PROMPT | llm | StrOutputParser()

        if backend == "neo4j":
            from langchain_neo4j import GraphCypherQAChain
            self.neo4j = get_neo4j_graph()
            self.neo4j.refresh_schema()
            self.cypher_chain = GraphCypherQAChain.from_llm(
                llm=llm, graph=self.neo4j,
                cypher_prompt=PromptTemplate.from_template(CYPHER_TEMPLATE),
                validate_cypher=True,           # fixes relationship directions
                allow_dangerous_requests=True,  # required flag: the LLM writes queries, so use a read-only user in production
                return_direct=True,             # give us the raw rows; we write the answer ourselves
                return_intermediate_steps=True, # so we can show the Cypher
                top_k=25,
            )
        else:
            self.graph = load_networkx()
            chunks = json.loads(config.CHUNKS_FILE.read_text(encoding="utf-8"))
            self.chunks = {c["chunk_id"]: c for c in chunks}

    def _search_networkx(self, terms):
        seeds = find_matching_nodes(self.graph, terms)
        nodes = neighbourhood(self.graph, seeds)
        triples = networkx_triples(self.graph, nodes)
        lonely = [self.graph.nodes[n] for n in seeds if self.graph.degree(n) == 0]

        votes = Counter()
        for n in nodes:
            weight = 2 if n in seeds else 1
            votes.update({cid: weight for cid in self.graph.nodes[n]["chunk_ids"]})
        sources = [self.chunks[cid] for cid, _ in votes.most_common(3) if cid in self.chunks]
        matched = [self.graph.nodes[n]["name"] for n in seeds]
        return matched, triples, lonely, sources, None, None

    def _search_neo4j(self, question, terms):
        cypher, cypher_result = None, None
        try:
            result = self.cypher_chain.invoke({"query": question})
            cypher = result["intermediate_steps"][0]["query"]
            cypher_result = result["result"]
        except Exception as error:  # a bad generated query shouldn't break the chat
            cypher = f"(Cypher generation failed: {error})"

        triples = self.neo4j.query(NEIGHBOURHOOD_CYPHER, params={"terms": terms})
        names = list({t["source"] for t in triples} | {t["target"] for t in triples})
        sources = self.neo4j.query(SOURCE_TEXT_CYPHER, params={"names": names}) if names else []
        matched = sorted({t[side] for t in triples for side in ("source", "target")
                          if any(term.lower() in (t[side] or "").lower() for term in terms)})
        return matched, triples, [], sources, cypher, cypher_result

    def ask(self, question: str, history: list[dict] | None = None) -> dict:
        history = history or []
        previous = next((m["content"] for m in reversed(history) if m["role"] == "user"), "none")
        terms = self.terms_chain.invoke({"question": question, "previous": previous}).terms

        if self.backend == "neo4j":
            matched, triples, lonely, sources, cypher, cypher_result = self._search_neo4j(question, terms)
        else:
            matched, triples, lonely, sources, cypher, cypher_result = self._search_networkx(terms)

        answer = self.answer_chain.invoke({
            "question": question,
            "history": "\n".join(f"{m['role']}: {m['content']}" for m in history[-4:]) or "(new conversation)",
            "cypher_result": json.dumps(cypher_result, ensure_ascii=False) if cypher_result else "(not used)",
            "facts": facts_text(triples, lonely),
            "sources": "\n\n---\n\n".join(s["text"] for s in sources) or "(none)",
        })
        return {
            "answer": answer, "backend": self.backend, "terms": terms, "matched_entities": matched,
            "cypher": cypher, "cypher_result": cypher_result, "triples": triples,
            "sources": [(s.get("url", ""), s.get("title", "")) for s in sources],
        }
