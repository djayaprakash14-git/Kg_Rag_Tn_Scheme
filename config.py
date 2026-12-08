"""Settings shared by every step. Values come from the .env file."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Files written by each pipeline step (open them to see what each step produced) ---
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
CHUNKS_FILE = DATA_DIR / "chunks.json"                # Step 1 output
ENTITIES_FILE = DATA_DIR / "entities.json"            # Step 2 output
RELATIONSHIPS_FILE = DATA_DIR / "relationships.json"  # Step 3 output
GRAPH_FILE = DATA_DIR / "graph.json"                  # Step 4 output (NetworkX)
GRAPH_HTML = DATA_DIR / "graph.html"                  # Step 4 interactive picture
GRAPH_PNG = DATA_DIR / "graph.png"                    # Step 4 static picture

# --- Models ---
CHAT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# --- Neo4j Aura ---
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")


def neo4j_configured() -> bool:
    return bool(NEO4J_URI and NEO4J_PASSWORD)


def get_llm():
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=CHAT_MODEL, temperature=0)
