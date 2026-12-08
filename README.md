# 🕸️ Tamil Nadu Government Schemes — Knowledge Graph RAG

A chatbot that answers questions about Tamil Nadu government schemes by building a
**knowledge graph** from [tn.gov.in](https://www.tn.gov.in/scheme_list.php?dep_id=Mg==) and
querying it. Built with **LangChain**, **Neo4j Aura**, **NetworkX** and **OpenAI**.

## Pipeline

```
 Document loader ─▶ Entity extraction ─▶ Relationship mapping ─▶ Graph storage ─▶ Graph query
   (step 1)            (step 2)              (step 3)              (step 4)        (step 5)
 tn.gov.in pages    LLM finds Schemes,    LLM links them:        Neo4j Aura  +    Cypher / graph
 + PDFs → chunks    Benefits, Groups…     Scheme─PROVIDES─▶…     NetworkX         walk → LLM answer
```

| Step | File | What happens | Output you can open |
|---|---|---|---|
| 1. Document loader | `pipeline/step1_loader.py` | Custom LangChain `BaseLoader` downloads the scheme list page, follows every scheme page / PDF (`PyPDFLoader`), removes menus, splits into 2000-char chunks | `data/chunks.json` |
| 2. Entity extraction | `pipeline/step2_entity_extraction.py` | LLM + `with_structured_output` returns typed entities for each chunk | `data/entities.json` |
| 3. Relationship mapping | `pipeline/step3_relationship_mapping.py` | LLM links the entities; duplicates merged ("Farmers" = "the farmers"); reversed relationships flipped; anything outside the schema dropped; packed into LangChain `GraphDocument`s | `data/relationships.json` |
| 4. Graph storage | `pipeline/step4_graph_storage.py` | `Neo4jGraph.add_graph_documents()` into Aura, and a NetworkX `MultiDiGraph` saved locally with pictures | Neo4j Aura, `data/graph.json`, `graph.html`, `graph.png` |
| 5. Graph query | `pipeline/step5_graph_query.py` | Question → search terms → **Neo4j**: `GraphCypherQAChain` writes Cypher + neighbourhood search; **NetworkX**: fuzzy entity match + 2-hop walk → graph facts + source text → LLM answer | answers |

The graph schema (`pipeline/schema.py`):

```
(Department)-[:IMPLEMENTS]->(Scheme)
(Scheme)-[:TARGETS]->(BeneficiaryGroup)
(Scheme)-[:PROVIDES]->(Benefit)
(Scheme)-[:HAS_ELIGIBILITY]->(EligibilityCriterion)
(Scheme)-[:REQUIRES_DOCUMENT]->(RequiredDocument)
(Scheme)-[:APPLY_AT]->(Office)
(Scheme)-[:RELATED_TO]->(Scheme)
```
In Neo4j each chunk is also a `(:Document)` node with `[:MENTIONS]` links to its entities, so every fact can be traced back to its source text.

### Why two graph stores?
| | Neo4j Aura | NetworkX |
|---|---|---|
| Where | Cloud database | Python memory / a JSON file |
| Query with | Cypher (LLM-generated) | Python code (graph walk) |
| Good for | Real apps, large graphs, the Aura browser | Offline use, graph algorithms (centrality, components), quick experiments |

## 1. Create a free Neo4j Aura database
1. Go to **console.neo4j.io** and sign up.
2. **Create instance → AuraDB Free**.
3. **Download the credentials .txt file** when it's shown. The password is shown only once.
4. Wait until the instance says **Running** (1–2 minutes).
5. Copy `NEO4J_URI`, `NEO4J_USERNAME` and `NEO4J_PASSWORD` from that file into `.env`.

Free instances pause after a few days without use. Resume them from the console if the connection fails.

## 2. Setup (VS Code terminal)
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env          # Windows   (Mac/Linux: cp .env.example .env)
# open .env and paste your OpenAI, Neo4j and LangSmith keys
```

## 3. Build the graph
```bash
python build_graph.py --limit 5      # cheap test run on 5 chunks first
python build_graph.py --clear-neo4j  # full run, starting from an empty database
```
Check `data/chunks.json` after the first run. If it has only menu text, save the page in
your browser (Ctrl+S, "Webpage, HTML only") and run `python build_graph.py --html saved.html`.

Other options: `--dep-ids 1 2 4` (more departments; `Mg==` in the URL is just `2` in base64),
`--reuse` (skip downloading), `--skip-neo4j` (NetworkX only).

## 4. Ask questions
```bash
streamlit run app.py              # chat + interactive graph explorer
python ask.py                     # terminal, NetworkX
python ask.py --backend neo4j     # terminal, Neo4j (prints the generated Cypher)
```
Each answer has a **"How the graph answered"** panel: search terms, matched entities, the
generated Cypher, the graph facts used, and a mini graph of just those facts.

Sample questions:
- Which schemes are available for farmers?
- What documents do I need for the scheme?
- Who is eligible and what is the income limit?
- விவசாயிகளுக்கு என்ன திட்டங்கள் உள்ளன?

## 5. Explore in the Neo4j Aura browser
Open your instance → **Query**, and try:
```cypher
// whole graph (without the source Document nodes)
MATCH (a:__Entity__)-[r]->(b:__Entity__) RETURN a, r, b LIMIT 150

// every scheme with its benefits
MATCH (s:Scheme)-[:PROVIDES]->(b:Benefit) RETURN s.id AS scheme, collect(b.id) AS benefits

// which beneficiary groups are served by the most schemes
MATCH (s:Scheme)-[:TARGETS]->(g:BeneficiaryGroup)
RETURN g.id AS group, count(s) AS schemes ORDER BY schemes DESC

// trace a fact back to the original text
MATCH (d:Document)-[:MENTIONS]->(s:Scheme) RETURN s.id, d.url, left(d.text, 200) LIMIT 5
```

## LangSmith
With `LANGSMITH_TRACING=true`, every extraction call, generated Cypher query and answer
appears in the LangSmith project `tn-schemes-kg-rag`. This is useful for showing the pipeline in your report.

## Push to GitHub
```bash
git init
git add .
git commit -m "Knowledge Graph RAG for Tamil Nadu government schemes"
git branch -M main
git remote add origin https://github.com/<your-username>/tn-schemes-kg-rag.git
git push -u origin main
```
`.gitignore` keeps `.env` (your API keys and Neo4j password) out of GitHub. Run `git status` before committing.

## Ideas to extend
- Swap the custom steps 2–3 for LangChain's one-shot `LLMGraphTransformer`
  (`langchain_experimental.graph_transformers`) and compare the graphs.
- Add vector embeddings to `Document` nodes (`Neo4jVector`) for hybrid graph + vector RAG.
- Run community detection (`nx.community.louvain_communities`) to group related schemes.
- Rebuild the query step as a LangGraph agent that chooses between Cypher and a graph walk.
