"""Knowledge Graph RAG pipeline:

step1_loader               Document loader      -> data/chunks.json
step2_entity_extraction    Entity extraction    -> data/entities.json
step3_relationship_mapping Relationship mapping -> data/relationships.json
step4_graph_storage        Graph storage        -> Neo4j Aura + data/graph.json (NetworkX)
step5_graph_query          Graph query          -> answers
"""
