"""知识图谱服务（阶段 2C）— 实体/关系抽取 + 图谱查询。

设计取舍：
- 存储用 PostgreSQL 两张表（entities/relations），不引入 Neo4j — 阶段 2 先验证价值，
  子图查询用 SQL 递归即可覆盖 1-2 跳邻居场景；
- 抽取走 LLM JSON 模式，逐 chunk 调用，失败 chunk 跳过不阻塞上传主链路；
- 所有文档一视同仁：不按内容判定领域，也不走规则/结构抽取分支；
- GRAPH_ENABLED=False 时一切旁路，上传与检索行为与阶段 1 完全一致。
"""
from __future__ import annotations

import asyncio
import re
import uuid
from typing import Any, Awaitable, Callable, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logger import get_logger
from backend.storage.postgres.models_knowledge import KnowledgeEntity, KnowledgeRelation
from app.rag.graph_cache import graph_cache

logger = get_logger(__name__)
cfg = get_settings()

_EXTRACT_PROMPT = """从下面的文本中抽取知识图谱元素（实体与关系），支持中英文。

实体类型（选择最贴切的一类，都不贴切用 Other）：
- person（人物）/ organization（机构）/ location（地点）/ event（事件）
- concept（抽象概念）/ method（方法·流程）/ artifact（产品·工具）/ data（数据·指标）

要求：
1. 实体：只抽取明确、有意义的实体。对每个实体给出：
   - name：实体名，用原文表述，全文保持命名一致（同一实体不要用不同名字）
   - type：上述类型之一
   - description：一句话描述实体的属性/作用（仅基于文本，不臆造）
2. 关系：只抽取实体之间明确、直接的关系。对每个关系给出：
   - source：源实体名（须与实体 name 一致）
   - target：目标实体名（须与实体 name 一致）
   - relation：关系类型（如"属于"/"使用"/"导致"/"依赖"/"对比"/"引用"等）
   - description：一句话说明关系本质（可含检索关键词）
3. 只抽取文本中明确表达的信息，不要臆造；没有可抽取内容时返回空数组。
4. 输出语言与输入文本一致（中文文本输出中文，英文文本输出英文；专有名词保留原文）。

严格输出 JSON（不要输出其他内容）：
{{"entities": [{{"name": "...", "type": "...", "description": "..."}}],
  "relations": [{{"source": "...", "target": "...", "relation": "...", "description": "..."}}]}}

文本：
{chunk}"""


async def extract_graph_from_chunks(
    session: AsyncSession,
    kb_id: uuid.UUID,
    chunks: List[tuple],
    source_name: str,
    progress_callback: Optional[
        Callable[[int, int, str], Awaitable[None]]
    ] = None,
) -> Dict[str, int]:
    """对一组 chunk 统一走 LLM 抽取实体/关系并入库，返回 {"entities": n, "relations": m}。

    所有文档一视同仁：不按内容判定领域、不走规则/结构抽取分支，实体与关系全部
    来自 LLM 语义抽取（_extract_graph_llm）。库级去重防止同文件多次处理重复入库。
    """
    # 库级去重（2026-08-27）：查该知识库已存在的实体/关系 key，防止同文件
    # 重复处理/多次抽取时插入重复行（与图谱查询接口的去重口径一致：
    # 实体=(name, source_file)，关系=(source, relation_type, target, source_file)）。
    from sqlalchemy import select as _select

    existing_entities = set()
    existing_relations = set()
    rows = await session.execute(
        _select(KnowledgeEntity.name, KnowledgeEntity.source_file).where(
            KnowledgeEntity.knowledge_base_id == kb_id
        )
    )
    for name, sf in rows:
        existing_entities.add((name, sf or ""))
    rows = await session.execute(
        _select(
            KnowledgeRelation.source_entity,
            KnowledgeRelation.relation_type,
            KnowledgeRelation.target_entity,
            KnowledgeRelation.source_file,
        ).where(KnowledgeRelation.knowledge_base_id == kb_id)
    )
    for s, rel, t, sf in rows:
        existing_relations.add((s, rel, t, sf or ""))

    return await _extract_graph_llm(
        session, kb_id, chunks, source_name, progress_callback,
        existing_entities, existing_relations,
    )


async def _extract_graph_llm(
    session: AsyncSession,
    kb_id: uuid.UUID,
    chunks: List[tuple],
    source_name: str,
    progress_callback: Optional[
        Callable[[int, int, str], Awaitable[None]]
    ] = None,
    existing_entities: Optional[set] = None,
    existing_relations: Optional[set] = None,
) -> Dict[str, int]:
    """LLM 并发抽取：入库串行（AsyncSession 非并发安全），单 chunk 失败只记日志。"""
    from app.llm.client import get_llm_client

    llm = get_llm_client()
    sampled = chunks[: cfg.GRAPH_MAX_CHUNKS_PER_FILE]
    # 过滤太短的 chunk（没有抽取价值）
    valid = [
        (i, text, meta)
        for i, (text, meta) in enumerate(sampled)
        if len(text.strip()) >= 50
    ]
    total = len(valid)
    if not valid:
        logger.info("[graph] '%s' -> 0 chunks worth extracting", source_name)
        return {"entities": 0, "relations": 0, "failed_chunks": 0}

    concurrency = max(1, cfg.GRAPH_LLM_CONCURRENCY)
    sem = asyncio.Semaphore(concurrency)

    async def extract_one(idx: int, text: str):
        async with sem:
            try:
                return idx, await llm.chat_json(
                    [{"role": "user", "content": _EXTRACT_PROMPT.format(chunk=text[:2000])}]
                )
            except Exception as exc:
                logger.warning(
                    "[graph] extract failed for chunk %d of '%s': %s", idx, source_name, exc
                )
                return idx, {}

    # 并发调 LLM，按完成顺序推进进度
    done = 0
    extracted: Dict[int, dict] = {}
    if progress_callback:
        await progress_callback(0, total, f"正在抽取知识图谱 0/{total}")
    coros = [extract_one(i, text) for i, text, _ in valid]
    for coro in asyncio.as_completed(coros):
        idx, raw = await coro
        extracted[idx] = raw
        done += 1
        if progress_callback:
            await progress_callback(done, total, f"正在抽取知识图谱 {done}/{total}")

    # 串行入库（AsyncSession 非并发安全）
    total_entities = 0
    total_relations = 0
    # 库级 + 批内去重（实体 (name, source_file)；关系 (source, type, target, source_file)）
    seen_entities: set = set(existing_entities or ())
    seen_relations: set = set(existing_relations or ())
    failed_chunks = 0
    for i, text, meta in valid:
        raw = extracted.get(i)
        if not isinstance(raw, dict):
            failed_chunks += 1
            continue
        entities = raw.get("entities")
        relations = raw.get("relations")
        malformed = not isinstance(entities, list) or not isinstance(relations, list)
        entities = entities if isinstance(entities, list) else []
        relations = relations if isinstance(relations, list) else []
        chunk_ref = f"{source_name}#{meta.get('chunk_index', i)}"

        for e in entities[:20]:
            if not isinstance(e, dict) or not all(
                isinstance(e.get(field) or "", str) for field in ("name", "type", "description")
            ):
                malformed = True
                continue
            name = (e.get("name") or "").strip()
            if not name:
                malformed = True
                continue
            name = e.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            name = name.strip()
            if (name, source_name) in seen_entities:
                continue
            seen_entities.add((name, source_name))
            raw_type = e.get("type")
            ent_type = (
                raw_type[:64]
                if isinstance(raw_type, str) and raw_type.strip()
                else "concept"
            )
            raw_desc = e.get("description")
            description = raw_desc[:1024] if isinstance(raw_desc, str) else ""
            session.add(KnowledgeEntity(
                knowledge_base_id=kb_id,
                name=name,
                entity_type=ent_type,
                description=description,
                source_chunks=chunk_ref,
                source_file=source_name,
            ))
            graph_cache.upsert_entity(
                name=name,
                entity_type=ent_type,
                description=description,
                kb_id=str(kb_id),
                source_file=source_name,
            )
            total_entities += 1

        for r in relations[:20]:
            if not isinstance(r, dict) or not all(
                isinstance(r.get(field) or "", str) for field in ("source", "target", "relation", "description")
            ):
                malformed = True
                continue
            src = (r.get("source") or "").strip()
            tgt = (r.get("target") or "").strip()
            rel = (r.get("relation") or "").strip()
            if not (src and tgt and rel):
                malformed = True
                continue
            src = r.get("source")
            tgt = r.get("target")
            rel = r.get("relation")
            if not (
                isinstance(src, str) and src.strip()
                and isinstance(tgt, str) and tgt.strip()
                and isinstance(rel, str) and rel.strip()
            ):
                continue
            src, tgt, rel = src.strip(), tgt.strip(), rel.strip()
            rel_key = (src, rel, tgt, source_name)
            if rel_key in seen_relations:
                continue
            seen_relations.add(rel_key)
            raw_desc = r.get("description")
            description = raw_desc[:1024] if isinstance(raw_desc, str) else ""
            session.add(KnowledgeRelation(
                knowledge_base_id=kb_id,
                source_entity=src,
                target_entity=tgt,
                relation_type=rel[:128],
                description=description,
                source_file=source_name,
            ))
            graph_cache.add_relation(
                source=src,
                target=tgt,
                relation_type=rel,
                description=description,
                kb_id=str(kb_id),
                source_file=source_name,
            )
            total_relations += 1
        if malformed:
            failed_chunks += 1

    logger.info(
        "[graph] '%s' -> %d entities, %d relations (from %d chunks)",
        source_name, total_entities, total_relations, total,
    )
    return {"entities": total_entities, "relations": total_relations, "failed_chunks": failed_chunks}


async def query_related(
    session: AsyncSession,
    kb_id: uuid.UUID,
    query: str,
    top_entities: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """图谱检索：query 关键词匹配实体 → 拉 1 跳邻居关系，返回结构化子图。

    返回 [{"entity": str, "relations": [{"source","relation","target","description"}]}]
    供 prompt 注入使用。匹配策略：实体名包含 query 任一连贯子串（长度≥2）。
    """
    top = top_entities or cfg.GRAPH_QUERY_TOP_ENTITIES

    # 关键词粗匹配：query 中的连续中文/英文片段（≥2 字）逐个 LIKE
    keywords = [w for w in re.findall(r"[一-鿿]{2,}|[A-Za-z0-9_]{2,}", query)][:5]
    if not keywords:
        return []

    stmt = select(KnowledgeEntity).where(KnowledgeEntity.knowledge_base_id == kb_id)
    all_entities = (await session.execute(stmt)).scalars().all()
    matched = [
        e for e in all_entities
        if any(k in e.name or e.name in k for k in keywords)
    ][:top]
    if not matched:
        return []

    names = {e.name for e in matched}
    rel_stmt = select(KnowledgeRelation).where(
        KnowledgeRelation.knowledge_base_id == kb_id,
    )
    all_rels = (await session.execute(rel_stmt)).scalars().all()

    sub_graphs: List[Dict[str, Any]] = []
    for e in matched:
        rels = [
            {
                "source": r.source_entity,
                "relation": r.relation_type,
                "target": r.target_entity,
                "description": r.description or "",
            }
            for r in all_rels
            if r.source_entity == e.name or r.target_entity == e.name
        ][:6]
        sub_graphs.append({
            "entity": e.name,
            "type": e.entity_type,
            "description": e.description or "",
            "relations": rels,
        })
    return sub_graphs


def format_subgraph_for_prompt(sub_graphs: List[Dict[str, Any]]) -> str:
    """把子图格式化为可注入 prompt 的文本。"""
    lines = ["【知识图谱相关信息】"]
    for g in sub_graphs:
        lines.append(f"实体「{g['entity']}」({g['type']}): {g['description']}")
        for r in g["relations"]:
            lines.append(f"  - {r['source']} --[{r['relation']}]--> {r['target']}: {r['description']}")
    return "\n".join(lines)
