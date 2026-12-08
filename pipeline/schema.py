"""
The graph schema: which kinds of nodes and relationships the knowledge graph may contain.

Giving the LLM a fixed schema keeps the graph clean. Without it, the same idea
shows up under many names (HAS_BENEFIT, GIVES, OFFERS...) and queries get unreliable.
"""

NODE_TYPES = {
    "Scheme": "A government scheme or programme, e.g. 'Chief Minister's Girl Child Protection Scheme'",
    "Department": "The government department that runs a scheme, e.g. 'Agriculture Department'",
    "BeneficiaryGroup": "Who the scheme is for, e.g. 'Farmers', 'Girl children', 'Widows', 'SC/ST students'",
    "Benefit": "What the beneficiary gets, e.g. 'Rs. 50,000 fixed deposit', 'Free bicycle', 'Monthly pension of Rs. 1,000'",
    "EligibilityCriterion": "A condition to qualify, e.g. 'Annual family income below Rs. 72,000', 'Age 18 to 40'",
    "RequiredDocument": "A document needed to apply, e.g. 'Income certificate', 'Aadhaar card'",
    "Office": "Where or to whom to apply, e.g. 'District Collector', 'Village Administrative Officer'",
}

# (source type, RELATIONSHIP, target type)
RELATIONSHIP_SCHEMA = [
    ("Department", "IMPLEMENTS", "Scheme"),
    ("Scheme", "TARGETS", "BeneficiaryGroup"),
    ("Scheme", "PROVIDES", "Benefit"),
    ("Scheme", "HAS_ELIGIBILITY", "EligibilityCriterion"),
    ("Scheme", "REQUIRES_DOCUMENT", "RequiredDocument"),
    ("Scheme", "APPLY_AT", "Office"),
    ("Scheme", "RELATED_TO", "Scheme"),
]

RELATIONSHIP_TYPES = sorted({rel for _, rel, _ in RELATIONSHIP_SCHEMA})

# Colours used when drawing the graph
NODE_COLORS = {
    "Scheme": "#2563eb",
    "Department": "#7c3aed",
    "BeneficiaryGroup": "#16a34a",
    "Benefit": "#ea580c",
    "EligibilityCriterion": "#dc2626",
    "RequiredDocument": "#0891b2",
    "Office": "#a16207",
}


def node_type_guide() -> str:
    return "\n".join(f"- {name}: {desc}" for name, desc in NODE_TYPES.items())


def relationship_guide() -> str:
    return "\n".join(f"- ({s})-[:{r}]->({t})" for s, r, t in RELATIONSHIP_SCHEMA)
