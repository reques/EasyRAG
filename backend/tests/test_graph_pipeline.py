import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.rag.graph_cache import GraphCache
from backend.services import graph_service
from backend.storage.postgres.models_knowledge import KnowledgeEntity, KnowledgeRelation


@pytest.mark.asyncio
async def test_malformed_model_output_does_not_discard_valid_chunks(monkeypatch):
    outputs = [
        {'entities': [{'name': 'A', 'type': 'method'}, ['bad'], {'name': 'B'}],
         'relations': [['bad'], {'source': 'A', 'target': 'B', 'relation': 'uses'}]},
        ['unexpected top-level list'],
        {'entities': 'wrong type', 'relations': None},
    ]
    llm = MagicMock()
    llm.chat_json = AsyncMock(side_effect=outputs)
    monkeypatch.setattr('app.llm.client.get_llm_client', lambda: llm)
    monkeypatch.setattr(graph_service.cfg, 'GRAPH_LLM_CONCURRENCY', 1)
    session = MagicMock()
    kb = uuid.uuid4()
    chunks = [('meaningful text ' * 6, {'chunk_index': i}) for i in range(3)]
    result = await graph_service._extract_graph_llm(session, kb, chunks, 'test.pdf')
    items = [call.args[0] for call in session.add.call_args_list]
    assert sum(isinstance(item, KnowledgeEntity) for item in items) == 2
    assert sum(isinstance(item, KnowledgeRelation) for item in items) == 1
    assert result['failed_chunks'] == 3


def test_graph_cache_matches_neighbors_for_named_source():
    cache = GraphCache()
    cache.upsert_entity('A', kb_id='owned', source_file='a.pdf')
    cache.add_relation('A', 'B', 'uses', kb_id='owned', source_file='a.pdf')
    assert len(cache.get_neighbor_relations('A', knowledge_base_ids=['owned'])) == 1
    assert cache.get_neighbor_relations('A', knowledge_base_ids=['other']) == []
