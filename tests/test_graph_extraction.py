"""Tests for unified graph extraction: every document goes through the same LLM path."""

from __future__ import annotations

import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.services import graph_service as gs
from backend.storage.postgres.models_knowledge import KnowledgeEntity, KnowledgeRelation


KB_ID = uuid.uuid4()


def _fake_llm(payload):
    class FakeLLM:
        async def chat_json(self, _messages):
            return payload

    return FakeLLM()


def _run_extraction(chunks, payload, monkeypatch):
    monkeypatch.setattr("app.llm.client.get_llm_client", lambda: _fake_llm(payload))
    session = MagicMock()
    session.execute = AsyncMock(return_value=[])  # 库级去重预查：无已有数据
    result = asyncio.run(gs.extract_graph_from_chunks(session, KB_ID, chunks, "doc.txt"))
    return session, result


@pytest.mark.parametrize(
    "chunks",
    [
        # 法律条文样式文本
        [
            (
                "[第十二章 借款合同]\n第六百七十五条　【借款人返还借款的期限】 借款人应当按约定期限返还借款。",
                {"chunk_index": 0},
            ),
            (
                "[第十二章 借款合同]\n第六百七十六条　【借款合同的内容】 借款合同的内容一般包括借款种类、数额、利率、期限等。",
                {"chunk_index": 1},
            ),
        ],
        # 普通技术文档
        [
            ("Machine Learning uses neural networks and GPU for training large models.", {"chunk_index": 0}),
            ("The retrieval pipeline combines vector search with BM25 lexical matching.", {"chunk_index": 1}),
        ],
    ],
)
def test_all_documents_use_the_same_llm_path(chunks, monkeypatch):
    """不按内容判定领域：条文样式文本与普通文本得到完全一致的抽取结果。"""
    payload = {
        "entities": [{"name": "示例实体", "type": "concept", "description": "示例描述"}],
        "relations": [
            {"source": "示例实体", "target": "另一实体", "relation": "属于", "description": ""}
        ],
    }
    session, result = _run_extraction(chunks, payload, monkeypatch)

    assert result == {"entities": 1, "relations": 1}
    added = [c.args[0] for c in session.add.call_args_list]
    assert sum(isinstance(item, KnowledgeEntity) for item in added) == 1
    assert sum(isinstance(item, KnowledgeRelation) for item in added) == 1
    # 不再有规则/结构层额外注入 article/chapter 实体
    assert not any(
        isinstance(item, KnowledgeEntity) and item.entity_type in {"article", "chapter"}
        for item in added
    )


def test_llm_entities_and_relations_are_persisted_with_source(monkeypatch):
    chunks = [("一段足够长的文本内容用于触发图谱抽取流程。" * 4, {"chunk_index": 0})]
    payload = {
        "entities": [
            {"name": "借款合同", "type": "concept", "description": "约定借款权利义务的合同"}
        ],
        "relations": [
            {
                "source": "借款合同",
                "target": "利息",
                "relation": "包含",
                "description": "借款合同通常约定利息",
            }
        ],
    }
    session, result = _run_extraction(chunks, payload, monkeypatch)

    assert result == {"entities": 1, "relations": 1}
    entity = next(
        c.args[0] for c in session.add.call_args_list if isinstance(c.args[0], KnowledgeEntity)
    )
    relation = next(
        c.args[0] for c in session.add.call_args_list if isinstance(c.args[0], KnowledgeRelation)
    )
    assert entity.name == "借款合同"
    assert entity.entity_type == "concept"
    assert entity.source_file == "doc.txt"
    assert entity.description == "约定借款权利义务的合同"
    assert relation.source_entity == "借款合同"
    assert relation.target_entity == "利息"
    assert relation.relation_type == "包含"
    assert relation.source_file == "doc.txt"


def test_malformed_llm_items_are_skipped_without_dropping_valid(monkeypatch):
    chunks = [("一段足够长的文本内容用于触发图谱抽取流程。" * 4, {"chunk_index": 0})]
    payload = {
        "entities": [
            {"name": "A", "type": "method", "description": "有效实体"},
            ["bad"],
            {"name": ""},
            {"name": "B", "type": None, "description": None},
        ],
        "relations": [
            ["bad"],
            {"source": "A", "target": "B", "relation": "uses", "description": "有效关系"},
            {"source": "", "target": "B", "relation": "uses"},
        ],
    }
    session, result = _run_extraction(chunks, payload, monkeypatch)

    assert result == {"entities": 2, "relations": 1}
    added = [c.args[0] for c in session.add.call_args_list]
    assert sum(isinstance(item, KnowledgeEntity) for item in added) == 2
    assert sum(isinstance(item, KnowledgeRelation) for item in added) == 1


def test_short_chunks_are_not_sent_to_llm(monkeypatch):
    calls = []

    class FakeLLM:
        async def chat_json(self, _messages):
            calls.append(1)
            return {"entities": [], "relations": []}

    monkeypatch.setattr("app.llm.client.get_llm_client", lambda: FakeLLM())
    session = MagicMock()
    session.execute = AsyncMock(return_value=[])
    result = asyncio.run(
        gs.extract_graph_from_chunks(
            session,
            KB_ID,
            [("too short", {"chunk_index": 0}), ("also short", {"chunk_index": 1})],
            "notes.md",
        )
    )

    assert calls == []
    assert result == {"entities": 0, "relations": 0}
