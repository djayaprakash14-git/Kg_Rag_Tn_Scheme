"""
STEP 2 — ENTITY EXTRACTION

For every chunk, the LLM reads the text and returns a typed list of entities
(Scheme, BeneficiaryGroup, Benefit, ...). `with_structured_output` makes the model
answer in the exact Pydantic shape below, so there's no messy text parsing.

Output: data/entities.json  (raw entities per chunk)
"""

import json
from typing import Literal

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

import config
from pipeline.schema import node_type_guide

NodeType = Literal["Scheme", "Department", "BeneficiaryGroup", "Benefit",
                   "EligibilityCriterion", "RequiredDocument", "Office"]


class Entity(BaseModel):
    name: str = Field(description="Short canonical English name, written the same way every time")
    type: NodeType
    description: str = Field(description="One sentence of key facts from the text (amounts, ages, limits)")


class EntityList(BaseModel):
    entities: list[Entity]


ENTITY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You build a knowledge graph of Tamil Nadu Government welfare schemes.
Extract the entities in the text. Allowed entity types:
{type_guide}

Rules:
- Only extract things the text actually describes. Skip website menus, headers, links and contact boilerplate.
- Use short canonical English names, e.g. "Farmers", "Income certificate", "District Collector".
- Use the scheme's full official name for Scheme entities.
- If the text mentions no schemes or scheme details, return an empty list."""),
    ("human", "Text:\n{text}"),
]).partial(type_guide=node_type_guide())


def extract_entities(chunks: list[Document], llm) -> list[dict]:
    chain = ENTITY_PROMPT | llm.with_structured_output(EntityList)
    print(f"  Asking the LLM for entities in {len(chunks)} chunks…")
    results = chain.batch([{"text": c.page_content} for c in chunks],
                          config={"max_concurrency": 4}, return_exceptions=True)

    extraction = []
    for chunk, result in zip(chunks, results):
        if isinstance(result, Exception):
            print(f"    ✗ {chunk.metadata['chunk_id']}: {result}")
            entities = []
        else:
            entities = [e.model_dump() for e in result.entities]
        extraction.append({"chunk_id": chunk.metadata["chunk_id"], "entities": entities})

    total = sum(len(item["entities"]) for item in extraction)
    print(f"  Extracted {total} entities (before merging duplicates)")
    config.ENTITIES_FILE.write_text(json.dumps(extraction, ensure_ascii=False, indent=2), encoding="utf-8")
    return extraction
