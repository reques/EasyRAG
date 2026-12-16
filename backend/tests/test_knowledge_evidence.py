"""Regression tests for retrieval scope, evidence retention and tool handoff."""
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.agents.context import ChatContext
from app.agents.events import use_request_trace
from app.rag.enhanced_retriever import CandidateDoc, EnhancedRetriever, KnowledgeBlock, format_blocks_for_prompt
from app.rag.hybrid import excerpt, fuse
from app.services.evidence import evidence_scope, resolved_query
from app.services.knowledge_context import use_authorised_kb_ids
from app.tools.kb_read import read
from app.tools.kb_search import _kb_search
from backend.server.routers.chat_router import KnowledgeScope, resolve_knowledge_scope


KB, OTHER, FILE = [str(uuid4()) for _ in range(3)]
META = {"source": "contract.pdf", "knowledge_base_id": KB}
CATALOG = [{"id": KB, "name": "Orion", "files": [{"id": FILE, "filename": "contract.pdf"}]}]


def context():
    return ChatContext(thread_id="test", knowledge_base_ids=(KB,), knowledge_catalog=tuple(CATALOG),
                       knowledge_mode="selected", knowledge_file_id=FILE)


def test_scope_is_fail_closed():
    for args in ({"base_id": OTHER}, {"base_id": KB, "file_id": OTHER}, {}):
        with pytest.raises(HTTPException):
            resolve_knowledge_scope(KnowledgeScope(mode="selected", **args), CATALOG)
    assert resolve_knowledge_scope(KnowledgeScope(mode="off"), CATALOG) == ([], [])
    with pytest.raises(HTTPException):
        resolve_knowledge_scope(KnowledgeScope(mode="all"), CATALOG, SimpleNamespace(tool_names=()))
    assert resolve_knowledge_scope(KnowledgeScope(mode="selected", base_id=KB, file_id=FILE), CATALOG)[0] == [KB]


def test_long_tail_distinct_across_versions_and_scopes():
    prefix = "a" * 520
    a = CandidateDoc(prefix + " SLA=4h", META)
    b = CandidateDoc(prefix + " SLA=8h", {**META, "knowledge_base_id": OTHER})
    assert EnhancedRetriever._dedup_key(a) != EnhancedRetriever._dedup_key(b)
    assert len(EnhancedRetriever._extract_sources([a, b])) == 2
    text = format_blocks_for_prompt([KnowledgeBlock("a", docs=[a]), KnowledgeBlock("b", docs=[b])])
    assert "4h" in text and "8h" in text and text.count("[1]") == 1 and "[2]" in text
    assert "SLA" in excerpt(prefix * 4 + " SLA=4h " + prefix * 4, "SLA", 200)


def test_fusion_is_scoped_and_votes_once():
    hit = {"content": "deadline", "metadata": META}
    wrong = {"content": "secret", "metadata": {**META, "knowledge_base_id": OTHER}}
    docs = fuse({"semantic": [hit, hit, wrong], "bm25": [hit]}, [KB])
    assert len(docs) == 1
    assert docs[0].score == pytest.approx(2/61)
    assert docs[0].metadata["ranks"] == {"semantic": 1, "bm25": 1}


def test_preflight_and_tool_share_verified_ids(monkeypatch):
    def search(query, ids, source):
        assert ids == [KB] and source == "contract.pdf"
        return [CandidateDoc("SLA=4h", META), CandidateDoc("other", {**META, "source": "other.pdf"})]
    monkeypatch.setattr("app.services.evidence.hybrid_search", search)
    with evidence_scope(context(), "SLA") as ledger, use_authorised_kb_ids([KB]), use_request_trace() as trace:
        assert ledger.mandatory and "SLA=4h" in ledger.prompt()
        assert "[K1]" in _kb_search("deadline")
        assert "上限" in _kb_search("deadline")
        hits = [e["metadata"] for e in trace.events if e["stage"] == "retrieve"]
        assert [(m["retrieval_status"], m["hit_count"]) for m in hits] == [("hit", 1), ("hit", 1)]
        assert all(m["hit_files"] == ["contract.pdf"] and m["file_count"] == 1 for m in hits)
        result = {"final_answer": "4h [K1] [K12]"}
        ledger.finish(result)
        assert "[K12]" not in result["final_answer"]
        assert result["retrieved_docs_count"] == 1
        assert result["sources"][0]["file_id"] == FILE and result["sources"][0]["cited"]
        assert not ledger.web_allowed()


def test_followup_and_empty_answer():
    assert "Orion" in resolved_query("升级版呢？", [{"role": "user", "content": "Orion 标准版"}])
    with evidence_scope(context(), "test") as ledger:
        result = {"final_answer": ""}
        ledger.finish(result)
        assert result["error_message"] == "empty_response" and result["final_answer"]


def test_read_tool_rejects_wrong_file_and_scope(monkeypatch):
    assert "未授权" in read(FILE)
    store = SimpleNamespace(scan_chunks=lambda kb, name: iter([
        {"content": "deadline", "metadata": {**META, "section_path": "SLA", "file_id": FILE}},
        {"content": "secret", "metadata": {**META, "file_id": OTHER}},
    ]))
    monkeypatch.setattr("app.rag.retriever.get_retriever", lambda: store)
    with evidence_scope(context(), "SLA"), use_authorised_kb_ids([KB]):
        assert "无法访问" in read(OTHER)
        assert FILE in read()
        page = json.loads(read(FILE, section="SLA"))
        assert "deadline" in page["excerpts"][0]
        assert page["filename"] == "contract.pdf" and page["returned"] == 1
        assert "secret" not in read(FILE)


def test_chunk_sidecar_revision_roundtrip(tmp_path, monkeypatch):
    from app.rag import chunk_metadata
    monkeypatch.setattr(chunk_metadata, "get_settings", lambda: SimpleNamespace(MILVUS_DATA_DIR=tmp_path))
    v = chunk_metadata.generation()
    chunk_metadata.update(["one"], [{"file_id": FILE, "section_path": "A", "page_start": 7}])
    assert chunk_metadata.load(["one", "old"])["one"]["file_id"] == FILE
    assert chunk_metadata.generation() != v
    chunk_metadata.update(["one"])
    assert not chunk_metadata.load(["one"])


def test_model_arithmetic_is_verified_through_registered_tool(monkeypatch):
    calls = []
    def invoke(name, expression):
        calls.append(name)
        return expression + " = 75"
    monkeypatch.setattr("app.tools.registry.get_tool_registry", lambda: SimpleNamespace(invoke=invoke))
    with evidence_scope(context(), "请使用 calculator 计算差异") as ledger:
        ledger.add(CandidateDoc("4小时 1小时", META), "差异")
        result = {"final_answer": "两种时限 [K1]\n(4 - 1) ÷ 4 × 100% = 80%"}
        ledger.finish(result)
        assert calls == ["calculator"]
        assert "80%" not in result["final_answer"] and "75%" in result["final_answer"]


def test_lexical_refresh_after_add_delete(monkeypatch):
    from app.rag import chunk_metadata, retriever
    import threading
    rows, revision = [], [0]
    monkeypatch.setattr(retriever, "get_retriever", lambda: SimpleNamespace(scan_chunks=lambda: iter(rows)))
    monkeypatch.setattr(chunk_metadata, "generation", lambda: revision[0])
    engine = EnhancedRetriever.__new__(EnhancedRetriever)
    engine._index_lock = threading.Lock()
    engine._index_generation = None
    engine._refresh_index = True
    assert engine.lexical_index().doc_count == 0
    rows.append({"id": FILE, "content": "Orion SLA", "metadata": META})
    revision[0] += 1
    assert engine.lexical_index().search("Orion", knowledge_base_ids=[KB])
    rows.clear()
    revision[0] += 1
    assert not engine.lexical_index().search("Orion", knowledge_base_ids=[KB])


def test_ambiguous_legacy_file_is_not_attributed():
    ctx = context()
    ctx.knowledge_catalog = ({"id": KB, "files": [{**CATALOG[0]["files"][0], "ambiguous": True}]},)
    with evidence_scope(ctx, "SLA") as ledger:
        assert not ledger.add(CandidateDoc("SLA", META), "SLA")
        assert ledger.add(CandidateDoc("SLA", {**META, "file_id": FILE}), "SLA")
