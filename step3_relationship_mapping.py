"""
STEP 3 — RELATIONSHIP MAPPING

1. The LLM receives each chunk again, plus the entities found in Step 2, and states
   how they connect, e.g. (Scheme)-[:PROVIDES]->(Benefit).
2. Entity resolution: "Farmers", "farmers" and "The Farmers" become one node.
3. Validation: relationships must follow the schema (reversed ones are flipped,
   invalid ones and ones pointing at unknown entities are dropped).
4. Everything is packed into LangChain `GraphDocument`s, ready for Neo4j.

Output: data/relationships.json  (and the merged entity list back in data/entities.json)
"""

import json
import re
from typing import Literal

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

import config
from pipeline.schema import RELATIONSHIP_SCHEMA, relationship_guide
from pipeline.step2_entity_extraction import NodeType

try:  # newer home of GraphDocument
    from langchain_neo4j.graphs.graph_document import GraphDocument, Node, Relationship
except ImportError:
    from langchain_community.graphs.graph_document import GraphDocument, Node, Relationship

RelationType = Literal["IMPLEMENTS", "TARGETS", "PROVIDES", "HAS_ELIGIBILITY",
                       "REQUIRES_DOCUMENT", "APPLY_AT", "RELATED_TO"]
ALLOWED = set(RELATIONSHIP_SCHEMA)


class RelationshipItem(BaseModel):
    source: str
    source_type: NodeType
    relation: RelationType
    target: str
    target_type: NodeType


class RelationshipList(BaseModel):
    relationships: list[RelationshipItem]


RELATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You map relationships between entities extracted from a text about Tamil Nadu Government schemes.
Allowed relationships (direction matters):
{schema_guide}

Rules:
- Use the entity names exactly as they appear in the entity list.
- Only add relationships the text supports.
- If a Department isn't named but the scheme clearly belongs to one in the list, you may link them."""),
    ("human", "Entities:\n{entities}\n\nText:\n{text}"),
]).partial(schema_guide=relationship_guide())


def normalize(name: str) -> str:
    """Key used to decide whether two names mean the same entity."""
    text = name.lower().replace("&", " and ")
    text = re.sub(r"[^\w\s஀-௿]", " ", text)  # keep Tamil letters
    text = re.sub(r"\b(the|a|an)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------- entity resolution ----------

def resolve_entities(extraction: list[dict]) -> dict:
    """Merge duplicate entities from all chunks into one registry keyed by (type, normalized name)."""
    registry = {}
    for item in extraction:
        for entity in item["entities"]:
            key = (entity["type"], normalize(entity["name"]))
            if not key[1]:
                continue
            record = registry.setdefault(key, {
                "name": entity["name"].strip(), "type": entity["type"],
                "description": "", "chunk_ids": [],
            })
            if len(entity.get("description", "")) > len(record["description"]):
                record["description"] = entity["description"].strip()
            if item["chunk_id"] not in record["chunk_ids"]:
                record["chunk_ids"].append(item["chunk_id"])
    return registry


def _find(registry: dict, chunk_keys: set, name: str, type_: str):
    key = (type_, normalize(name))
    if key in registry:
        return key
    # The LLM sometimes gets the type wrong; accept a unique name match within the chunk
    same_name = [k for k in chunk_keys if k[1] == normalize(name)]
    return same_name[0] if len(same_name) == 1 else None


def validate_relationships(raw: list[dict], registry: dict, extraction: list[dict]) -> tuple[list[dict], int]:
    """Keep only relationships between known entities that fit the schema."""
    chunk_keys = {
        item["chunk_id"]: {(e["type"], normalize(e["name"])) for e in item["entities"]}
        for item in extraction
    }
    clean, seen, dropped = [], set(), 0
    for rel in raw:
        keys = chunk_keys.get(rel["chunk_id"], set())
        src = _find(registry, keys, rel["source"], rel["source_type"])
        tgt = _find(registry, keys, rel["target"], rel["target_type"])
        if not src or not tgt or src == tgt:
            dropped += 1
            continue
        if (src[0], rel["relation"], tgt[0]) not in ALLOWED:
            if (tgt[0], rel["relation"], src[0]) in ALLOWED:
                src, tgt = tgt, src  # the LLM had the direction backwards
            else:
                dropped += 1
                continue
        signature = (src, rel["relation"], tgt)
        if signature in seen:
            continue
        seen.add(signature)
        clean.append({
            "source": registry[src]["name"], "source_type": src[0],
            "relation": rel["relation"],
            "target": registry[tgt]["name"], "target_type": tgt[0],
            "chunk_id": rel["chunk_id"],
        })
    return clean, dropped


# ---------- LLM relationship mapping ----------

def map_relationships(chunks: list[Document], extraction: list[dict], llm):
    chain = RELATION_PROMPT | llm.with_structured_output(RelationshipList)
    jobs = []
    for chunk, item in zip(chunks, extraction):
        if len(item["entities"]) >= 2:  # need at least two entities to relate
            entity_list = "\n".join(f"- {e['name']} ({e['type']})" for e in item["entities"])
            jobs.append((item["chunk_id"], {"entities": entity_list, "text": chunk.page_content}))

    print(f"  Asking the LLM for relationships in {len(jobs)} chunks…")
    results = chain.batch([inputs for _, inputs in jobs],
                          config={"max_concurrency": 4}, return_exceptions=True)
    raw = []
    for (chunk_id, _), result in zip(jobs, results):
        if isinstance(result, Exception):
            print(f"    ✗ {chunk_id}: {result}")
            continue
        raw += [{**r.model_dump(), "chunk_id": chunk_id} for r in result.relationships]

    registry = resolve_entities(extraction)
    relationships, dropped = validate_relationships(raw, registry, extraction)
    entities = list(registry.values())
    print(f"  {len(entities)} unique entities, {len(relationships)} relationships "
          f"({dropped} dropped by schema validation)")

    config.ENTITIES_FILE.write_text(json.dumps(entities, ensure_ascii=False, indent=2), encoding="utf-8")
    config.RELATIONSHIPS_FILE.write_text(json.dumps(relationships, ensure_ascii=False, indent=2), encoding="utf-8")
    return entities, relationships


def to_graph_documents(chunks: list[Document], entities: list[dict], relationships: list[dict]) -> list[GraphDocument]:
    """One GraphDocument per chunk, so Neo4j can link every entity back to its source text."""
    nodes_by_name = {
        (e["type"], e["name"]): Node(id=e["name"], type=e["type"], properties={"description": e["description"]})
        for e in entities
    }
    graph_docs = []
    for chunk in chunks:
        chunk_id = chunk.metadata["chunk_id"]
        nodes = [nodes_by_name[(e["type"], e["name"])] for e in entities if chunk_id in e["chunk_ids"]]
        rels = [
            Relationship(source=nodes_by_name[(r["source_type"], r["source"])],
                         target=nodes_by_name[(r["target_type"], r["target"])],
                         type=r["relation"])
            for r in relationships if r["chunk_id"] == chunk_id
        ]
        if nodes:
            source = Document(page_content=chunk.page_content,
                              metadata={"id": chunk_id, "title": chunk.metadata.get("title", ""),
                                        "url": chunk.metadata.get("url", "")})
            graph_docs.append(GraphDocument(nodes=nodes, relationships=rels, source=source))
    return graph_docs
