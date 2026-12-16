"""检索评估服务（阶段 2D）— 量化检索质量。

核心思路：
- 每条测试用例包含问题、预期文件 ID、预期 chunk ID 和参考答案；
- 每条问题走真实 retriever.retrieve，并同时记录文件级与 chunk 级命中；
- 聚合指标：chunk HitRate@k、chunk MRR@k、文件级指标和 avg_score；
- 每次评估以命名运行（EvaluationRun）落库，可横向对比不同分块策略/参数的效果。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import uuid
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logger import get_logger
from backend.services.ragas_evaluator import (
    RagasEvaluationSample,
    get_ragas_evaluator,
)
from backend.services.evaluation_generation import generate_evaluation_answer
from backend.services.retrieval_metrics import calculate_ranking_metrics
from backend.storage.postgres.models_knowledge import EvaluationRun, KnowledgeBase

logger = get_logger(__name__)
cfg = get_settings()

@dataclass(frozen=True)
class EvaluationCase:
    """A reusable retrieval/RAG evaluation example."""

    question: str
    expected_file_id: str
    expected_chunk_id: Optional[str] = None
    expected_chunk_ids: Tuple[str, ...] = ()
    reference_answer: str = ""
    # Internal lookup value used for legacy stores that do not persist file_id.
    expected_source: str = ""
    # 负样本：为 True 时该用例期望「不命中」该文件，用于评估误报率。
    expect_miss: bool = False


def _file_chunk_ids(
    retriever,
    knowledge_base_id: str,
    file_id: str,
    source: str,
) -> List[str]:
    """Expand a file into its stable chunk IDs for file-level evaluation.

    Falls back to an empty relevance set when the store cannot list chunks by
    source (e.g. test doubles) so metrics degrade gracefully instead of raising.
    """
    from app.rag.retriever import get_document_chunk_id

    try:
        if callable(getattr(type(retriever), "scan_chunks", None)):
            return [
                get_document_chunk_id(knowledge_base_id, row["content"], row["metadata"])
                for row in retriever.scan_chunks(knowledge_base_id, source)
                if not row["metadata"].get("file_id") or row["metadata"]["file_id"] == file_id
            ]
        contents = retriever.list_chunks_by_source(knowledge_base_id, source)
    except (AttributeError, NotImplementedError):
        contents = []
    return [
        get_document_chunk_id(knowledge_base_id, content, {"source": source})
        for content in (contents or [])
    ]


def build_run_metadata(
    k: int,
    *,
    score_threshold: Optional[float] = None,
    retrieval_mode: str = "basic",
) -> Dict[str, Any]:
    """运行环境快照 - 保证实验结果可复现、可横向对比。

    记录 embedding / 分块策略 / 检索参数，便于识别指标变化来自哪个环节。
    """
    return {
        "k": k,
        "embedding_type": getattr(cfg, "EMBEDDING_TYPE", ""),
        "embedding_model": (
            getattr(cfg, "EMBEDDING_MODEL_NAME", "")
            or getattr(cfg, "EMBEDDING_MODEL_PATH", "")
        ),
        "chunk_strategy": getattr(cfg, "CHUNK_STRATEGY", ""),
        "score_threshold": (
            getattr(cfg, "RAG_SCORE_THRESHOLD", 0.0)
            if score_threshold is None
            else score_threshold
        ),
        "retrieval_mode": retrieval_mode,
        "enhanced_retrieval": retrieval_mode == "enhanced",
        "graph_enabled": bool(getattr(cfg, "GRAPH_ENABLED", False)),
    }


def build_failure_analysis(details: List[Dict[str, Any]]) -> Dict[str, Any]:
    """把逐条结果归类为三类失败模式，便于定位检索瓶颈。

    - missed: 完全未命中（相关上下文一条都没召回）
    - low_recall: 命中但召回不足（相关上下文召回 < 50%）
    - false_positive: 负样本被误召回（本不该命中的文件命中了）
    """
    missed = [
        {"question": d["question"], "top_score": d.get("top_score")}
        for d in details
        if not d.get("expect_miss")
        and d.get("chunk_hit_rank") is None
        and d.get("file_hit_rank") is None
    ]
    low_recall = [
        {
            "question": d["question"],
            "recall_at_k": d.get("chunk_metrics", {}).get("recall_at_k", 0.0),
        }
        for d in details
        if not d.get("expect_miss")
        and 0.0 < d.get("chunk_metrics", {}).get("recall_at_k", 0.0) < 0.5
    ]
    false_positives = [
        {"question": d["question"], "top_score": d.get("top_score")}
        for d in details
        if d.get("expect_miss") and d.get("false_positive")
    ]
    return {
        "missed_count": len(missed),
        "low_recall_count": len(low_recall),
        "false_positive_count": len(false_positives),
        "missed": missed[:20],
        "low_recall": low_recall[:20],
        "false_positives": false_positives[:20],
    }


def run_evaluation(
    cases: List[EvaluationCase],
    top_k: Optional[int] = None,
    *,
    knowledge_base_id: uuid.UUID | str,
    ragas_metrics: Optional[List[str]] = None,
    score_threshold: Optional[float] = None,
    run_ragas: Optional[bool] = None,
    generate_answers: bool = False,
    retrieval_mode: str = "basic",
) -> Dict[str, Any]:
    """对评估集逐条检索并计算指标（同步，直接调 retriever 单例）。

    主指标为严格 chunk 级 HitRate/MRR/Recall/Precision/nDCG@K；同时
    返回文件级指标和逐条明细。仅在 ``generate_answers`` 开启时调用 LLM，
    用于 Faithfulness 评测。
    """
    from app.rag.retriever import get_document_chunk_id, get_retriever

    execution_started_at = datetime.now(timezone.utc)
    k = top_k or cfg.RETRIEVER_TOP_K
    scoped_kb_id = str(uuid.UUID(str(knowledge_base_id)))
    retriever = get_retriever()

    details: List[Dict[str, Any]] = []
    ragas_samples: List[RagasEvaluationSample] = []
    chunk_metric_rows = []
    file_metric_rows = []
    file_chunk_ids: Dict[str, List[str]] = {}
    score_sum = 0.0
    scored = 0

    from app.observability.experiments import current_experiment, evaluation_case_scope
    experiment = current_experiment()
    for case_index, case in enumerate(cases):
        with evaluation_case_scope(experiment, case_index, case) as case_link:
            retrieval_error = ""
            try:
                from app.rag.retrieval_modes import retrieve_docs
                docs = retrieve_docs(case.question, top_k=k, knowledge_base_ids=[scoped_kb_id],
                                     score_threshold=score_threshold, mode=retrieval_mode, store=retriever)
            except Exception as exc:
                logger.warning(
                    "[eval] retrieve failed for %r: %s",
                    case.question[:50],
                    exc,
                )
                docs = []
                retrieval_error = type(exc).__name__

            top_score = (
                (docs[0].get("metadata") or {}).get("score", 0.0)
                if docs
                else 0.0
            )
            retrieved_chunk_ids: List[str] = []
            retrieved_file_ids: List[str] = []
            for d in docs:
                metadata = d.get("metadata") or {}
                source = str(metadata.get("source") or "")
                returned_file_id = str(metadata.get("file_id") or "")
                returned_chunk_id = get_document_chunk_id(
                    scoped_kb_id,
                    str(d.get("content") or ""),
                    metadata,
                )
                # Legacy Milvus collections do not persist file_id. The filename
                # was ownership-checked before evaluation, so an exact source match
                # can safely recover the expected public file ID for local metrics.
                if (
                    not returned_file_id
                    and case.expected_source
                    and source == case.expected_source
                ):
                    returned_file_id = case.expected_file_id
                retrieved_file_ids.append(returned_file_id or f"source:{source}")
                retrieved_chunk_ids.append(returned_chunk_id)

            if case.expect_miss:
                chunk_relevant: List[str] = []
                reference_mode = "negative"
                expected_chunk_count = 0
                false_positive = 1 if case.expected_file_id in retrieved_file_ids else 0
            elif case.expected_chunk_ids:
                chunk_relevant = list(case.expected_chunk_ids)
                reference_mode = "chunk_ids"
                expected_chunk_count = len(chunk_relevant)
                false_positive = 0
            elif case.expected_chunk_id:
                chunk_relevant = [case.expected_chunk_id]
                reference_mode = "chunk"
                expected_chunk_count = 1
                false_positive = 0
            else:
                chunk_relevant = file_chunk_ids.get(case.expected_file_id)
                if chunk_relevant is None:
                    chunk_relevant = _file_chunk_ids(
                        retriever, scoped_kb_id,
                        case.expected_file_id, case.expected_source,
                    )
                    file_chunk_ids[case.expected_file_id] = chunk_relevant
                reference_mode = "file"
                expected_chunk_count = len(chunk_relevant)
                false_positive = 0

            chunk_metrics = calculate_ranking_metrics(
                retrieved_chunk_ids,
                chunk_relevant,
                k,
            )
            file_metrics = calculate_ranking_metrics(
                retrieved_file_ids,
                [case.expected_file_id],
                k,
            )
            chunk_metric_rows.append(chunk_metrics)
            file_metric_rows.append(file_metrics)
            generated_answer = ""
            generation_error = ""
            if generate_answers:
                try:
                    generated_answer = generate_evaluation_answer(case.question, docs)
                except Exception as exc:
                    generation_error = str(exc)[:500]
                    logger.warning("[eval] answer generation failed for %r: %s", case.question[:50], exc)
            ragas_samples.append(RagasEvaluationSample(
                question=case.question,
                retrieved_context_ids=retrieved_chunk_ids,
                reference_context_ids=chunk_relevant,
                retrieved_contexts=[
                    str(doc.get("content") or "")
                    for doc in docs
                ],
                reference_answer=case.reference_answer,
                response=generated_answer,
            ))
            if docs:
                score_sum += float(top_score)
                scored += 1

            details.append({
                "question": case.question,
                "expected_file_id": case.expected_file_id,
                "expected_chunk_id": case.expected_chunk_id,
                "expected_chunk_count": expected_chunk_count,
                "reference_mode": reference_mode,
                "expect_miss": case.expect_miss,
                "false_positive": false_positive,
                "reference_answer": case.reference_answer,
                "generated_answer": generated_answer,
                **({"retrieval_error": retrieval_error} if retrieval_error else {}),
                **({"observability": case_link} if case_link else {}),
                **({"generation_error": generation_error} if generation_error else {}),
                "file_hit_rank": file_metrics.first_relevant_rank,
                "chunk_hit_rank": chunk_metrics.first_relevant_rank,
                # Backward-compatible alias; the strict chunk match is canonical.
                "hit_rank": chunk_metrics.first_relevant_rank,
                "top_score": round(float(top_score), 4),
                "returned": len(docs),
                "chunk_metrics": chunk_metrics.to_dict(),
                "file_metrics": file_metrics.to_dict(),
            })

            if case_link:
                from app.observability.context import current_observation
                from app.observability.redaction import selected_content
                from app.observability.retrieval import documents_for_observation
                root = current_observation()
                root.update(output=generated_answer if generate_answers else selected_content(contexts=documents_for_observation(docs)))
                if retrieval_error or generation_error:
                    root.error(reason="evaluation_case_failed")

    def mean(rows, attribute: str) -> float:
        if not rows:
            return 0.0
        return round(sum(getattr(row, attribute) for row in rows) / len(rows), 4)

    hit_rate_at_k = mean(chunk_metric_rows, "hit_rate_at_k")
    mrr_at_k = mean(chunk_metric_rows, "reciprocal_rank_at_k")
    file_hit_rate_at_k = mean(file_metric_rows, "hit_rate_at_k")
    file_mrr_at_k = mean(file_metric_rows, "reciprocal_rank_at_k")
    result = {
        "metrics_version": "local-v2",
        "k": k,
        "run_metadata": build_run_metadata(
            k,
            score_threshold=score_threshold,
            retrieval_mode=retrieval_mode,
        ),
        "analysis": build_failure_analysis(details),
        "hit_rate_at_k": hit_rate_at_k,
        "mrr_at_k": mrr_at_k,
        "recall_at_k": mean(chunk_metric_rows, "recall_at_k"),
        "precision_at_k": mean(chunk_metric_rows, "precision_at_k"),
        "ndcg_at_k": mean(chunk_metric_rows, "ndcg_at_k"),
        "file_hit_rate_at_k": file_hit_rate_at_k,
        "file_mrr_at_k": file_mrr_at_k,
        "file_recall_at_k": mean(file_metric_rows, "recall_at_k"),
        "file_precision_at_k": mean(file_metric_rows, "precision_at_k"),
        "file_ndcg_at_k": mean(file_metric_rows, "ndcg_at_k"),
        # Compatibility aliases for existing database columns and clients.
        "hit_rate": hit_rate_at_k,
        "mrr": mrr_at_k,
        "file_hit_rate": file_hit_rate_at_k,
        "file_mrr": file_mrr_at_k,
        "avg_score": round(score_sum / scored, 4) if scored else 0.0,
        "details": details,
    }
    should_run_ragas = cfg.RAGAS_ENABLED if run_ragas is None else run_ragas
    if should_run_ragas:
        result["ragas"] = get_ragas_evaluator(cfg, ragas_metrics).evaluate(ragas_samples)
    else:
        result["ragas"] = {
            "status": "disabled",
            "execution_mode": cfg.RAGAS_EXECUTION_MODE,
            "metrics": {},
        }
    if experiment:
        from backend.services.evaluation_observability import experiment_navigation
        from app.observability.langfuse_client import state
        linked = sum(bool(row.get("observability")) for row in details)
        result["observability"] = {
            "experiment_id": experiment["id"], "experiment_name": experiment["name"],
            "dataset_id": experiment["dataset_id"], "dataset_source": "local_snapshot",
            "linked_items": linked, "total_items": len(cases),
            "state": ("queued" if linked == len(cases) else "partial") if linked else state(),
            "visibility": "not_confirmed",
            "url": experiment_navigation(experiment) if linked else None,
        }
    result["execution_started_at"] = execution_started_at.isoformat()
    result["execution_finished_at"] = datetime.now(timezone.utc).isoformat()
    return result


async def save_run(
    session: AsyncSession,
    name: str,
    metrics: Dict[str, Any],
    top_k: int,
    kb_id: Optional[uuid.UUID] = None,
    dataset_id: Optional[uuid.UUID] = None,
    benchmark_id: Optional[uuid.UUID] = None,
    benchmark_version: Optional[int] = None,
    benchmark_snapshot: Optional[Dict[str, Any]] = None,
) -> EvaluationRun:
    """把一次评估结果落库为命名运行。"""
    def recorded_time(key, fallback):
        try:
            value = datetime.fromisoformat(metrics[key].replace("Z", "+00:00"))
            return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value
        except (KeyError, AttributeError, TypeError, ValueError):
            return fallback

    finished_at = recorded_time("execution_finished_at", datetime.now(timezone.utc))
    started_at = min(recorded_time("execution_started_at", finished_at), finished_at)
    experiment_id = (metrics.get("observability") or {}).get("experiment_id")
    run = EvaluationRun(
        id=uuid.UUID(experiment_id) if experiment_id else uuid.uuid4(),
        name=name,
        knowledge_base_id=kb_id,
        dataset_id=dataset_id,
        benchmark_id=benchmark_id,
        benchmark_version=benchmark_version,
        benchmark_snapshot_json=(
            json.dumps(benchmark_snapshot, ensure_ascii=False)
            if benchmark_snapshot is not None
            else None
        ),
        status="completed",
        top_k=top_k,
        query_count=len(metrics.get("details", [])),
        hit_rate=metrics["hit_rate"],
        mrr=metrics["mrr"],
        avg_score=metrics["avg_score"],
        metrics_json=json.dumps(metrics, ensure_ascii=False),
        started_at=started_at,
        finished_at=finished_at,
    )
    session.add(run)
    await session.flush()
    logger.info(
        "[eval] run '%s' saved: hit_rate=%.2f mrr=%.2f n=%d",
        name, run.hit_rate, run.mrr, run.query_count,
    )
    return run


async def list_runs(
    session: AsyncSession,
    owner_id: uuid.UUID,
) -> List[EvaluationRun]:
    """列出当前用户有权访问的评估运行（按时间倒序）。"""
    stmt = (
        select(EvaluationRun)
        .join(
            KnowledgeBase,
            EvaluationRun.knowledge_base_id == KnowledgeBase.id,
        )
        .where(KnowledgeBase.owner_id == owner_id)
        .order_by(EvaluationRun.created_at.desc())
    )
    return list((await session.execute(stmt)).scalars().all())


async def get_run(
    session: AsyncSession,
    run_id: uuid.UUID,
    owner_id: uuid.UUID,
) -> Optional[EvaluationRun]:
    """按 ID 获取当前用户有权访问的评估运行。"""
    stmt = (
        select(EvaluationRun)
        .join(
            KnowledgeBase,
            EvaluationRun.knowledge_base_id == KnowledgeBase.id,
        )
        .where(
            EvaluationRun.id == run_id,
            KnowledgeBase.owner_id == owner_id,
        )
    )
    return (await session.execute(stmt)).scalar_one_or_none()
