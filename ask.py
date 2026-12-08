"""
Ask the knowledge graph questions in the terminal.

    python ask.py                    # NetworkX (local)
    python ask.py --backend neo4j    # Neo4j Aura (shows the generated Cypher)
"""

import argparse

from pipeline.step5_graph_query import GraphRAG


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["networkx", "neo4j"], default="networkx")
    args = parser.parse_args()

    rag = GraphRAG(args.backend)
    history = []
    print(f"TN Schemes Knowledge Graph chatbot ({args.backend}) — type 'exit' to quit\n")
    while (question := input("You: ").strip()).lower() not in {"exit", "quit"}:
        if not question:
            continue
        result = rag.ask(question, history)
        print(f"\nSearch terms: {result['terms']}")
        print(f"Matched entities: {result['matched_entities']}")
        if result["cypher"]:
            print(f"Cypher:\n{result['cypher']}")
        print(f"Graph facts used: {len(result['triples'])}")
        print(f"\nBot: {result['answer']}\n")
        history += [{"role": "user", "content": question},
                    {"role": "assistant", "content": result["answer"]}]


if __name__ == "__main__":
    main()
