"""
Runs Steps 1-4: load documents -> extract entities -> map relationships -> store the graph.

    python build_graph.py                    # assignment page (dep_id=Mg==)
    python build_graph.py --dep-ids 1 2 4    # several departments (plain numbers)
    python build_graph.py --html page.html   # a page you saved from your browser
    python build_graph.py --limit 5          # only the first 5 chunks (cheap test run)
    python build_graph.py --reuse            # skip downloading, reuse data/chunks.json
    python build_graph.py --clear-neo4j      # wipe the Aura database before loading
    python build_graph.py --skip-neo4j       # NetworkX only
"""

import argparse

import config
from pipeline import step4_graph_storage as storage
from pipeline.step1_loader import encode_dep_id, load_and_split, read_saved_chunks
from pipeline.step2_entity_extraction import extract_entities
from pipeline.step3_relationship_mapping import map_relationships, to_graph_documents


def main():
    parser = argparse.ArgumentParser(description="Build the TN schemes knowledge graph")
    parser.add_argument("--dep-ids", nargs="*", help="Department numbers, e.g. 1 2 4")
    parser.add_argument("--html", help="Use a saved HTML page instead of downloading")
    parser.add_argument("--limit", type=int, help="Only process the first N chunks")
    parser.add_argument("--reuse", action="store_true", help="Reuse data/chunks.json")
    parser.add_argument("--clear-neo4j", action="store_true", help="Delete everything in Neo4j first")
    parser.add_argument("--skip-neo4j", action="store_true", help="Only build the NetworkX graph")
    args = parser.parse_args()

    print("\n[1/4] Document loader")
    if args.reuse:
        chunks = read_saved_chunks()
        print(f"  Reusing {len(chunks)} chunks from {config.CHUNKS_FILE}")
    else:
        dep_ids = [encode_dep_id(d) for d in args.dep_ids] if args.dep_ids else None
        chunks = load_and_split(dep_ids, args.html)
    if args.limit:
        chunks = chunks[: args.limit]
    if not chunks:
        raise SystemExit("No text was loaded — check the URL or try --html with a saved page.")

    llm = config.get_llm()

    print("\n[2/4] Entity extraction")
    extraction = extract_entities(chunks, llm)

    print("\n[3/4] Relationship mapping")
    entities, relationships = map_relationships(chunks, extraction, llm)
    if not entities:
        raise SystemExit("No entities found. Open data/chunks.json and check the text has scheme details.")

    print("\n[4/4] Graph storage")
    graph = storage.build_networkx(entities, relationships)
    storage.save_networkx(graph)
    storage.save_png(graph)
    config.GRAPH_HTML.write_text(storage.graph_html(graph), encoding="utf-8")
    stats = storage.graph_stats(graph)
    print(f"  NetworkX: {stats['nodes']} nodes, {stats['edges']} edges -> {config.GRAPH_FILE}")
    print(f"  Node types: {stats['node_types']}")
    print(f"  Pictures: {config.GRAPH_HTML} (open in a browser) and {config.GRAPH_PNG}")

    if args.skip_neo4j:
        print("  Neo4j: skipped (--skip-neo4j)")
    elif not config.neo4j_configured():
        print("  Neo4j: skipped — add NEO4J_URI and NEO4J_PASSWORD to .env to use Aura")
    else:
        counts = storage.store_in_neo4j(to_graph_documents(chunks, entities, relationships),
                                        clear=args.clear_neo4j)
        print(f"  Neo4j Aura: {counts.get('entities')} entities, {counts.get('relationships')} relationships")

    print("\nDone! Next: `streamlit run app.py` or `python ask.py`")


if __name__ == "__main__":
    main()
