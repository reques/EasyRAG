"""Fast, scoped first pass. No generation model required for retrieval."""
import hashlib
from itertools import islice
import logging
import re
from app.rag.bm25 import tokenize
from app.rag.retriever import get_retriever, normalize_knowledge_base_ids
from app.observability.retrieval import observe_retrieval

logger = logging.getLogger(__name__)


def identity(text, metadata):
    fields = ("knowledge_base_id", "file_id", "source", "version", "chunk_index", "chunk_id")
    return hashlib.sha256(repr((*(metadata.get(k) for k in fields), None if metadata.get("chunk_id") else text)).encode()).hexdigest()


def excerpt(text, query="", limit=1000):
    """Prefer a passage surrounding the most matching terms. Keep both ends on a miss."""
    if len(text) <= limit:
        return text
    terms = set(tokenize(query.lower())) if query else set()
    width = limit - 2
    if terms:
        lower = text.lower()
        starts = {max(0, min(len(text) - width, m.start() - width // 3))
                  for t in sorted(terms, key=len, reverse=True)[:24]
                  for m in islice(re.finditer(re.escape(t), lower), 6)}
        if starts:
            start = max(sorted(starts), key=lambda i: sum(
                len(t) for t in terms if t in lower[i:i + width]))
            return ("…" if start else "") + text[start:start + width] + ("…" if start + width < len(text) else "")
    return text[:width//2] + "…" + text[-(width//2):]


def fuse(paths, ids, source=None):
    """RRF with one vote per path per chunk. Preserve original ranks for diagnosis."""
    from app.rag.enhanced_retriever import CandidateDoc
    docs = {}
    for name, rows in paths.items():
        for rank, row in enumerate(rows, 1):
            meta = row["metadata"]
            if meta.get("knowledge_base_id") not in ids or (source and meta.get("source") != source):
                continue
            content = row["content"]
            key = identity(content, meta)
            if key not in docs:
                docs[key] = CandidateDoc(content=content, metadata={**meta, "ranks": {}}, cross_path_hits=0)
            doc = docs[key]
            ranks = doc.metadata["ranks"]
            if name in ranks:
                continue
            ranks[name] = rank
            doc.cross_path_hits += 1
            doc.retrieval_path = "+".join(ranks)
            doc.score += 1 / (60 + rank)
    return sorted(docs.values(), key=lambda d: d.score, reverse=True)


def hybrid_search(query, knowledge_base_ids, top_k=8, source=None, score_threshold=0.0):
    return _retrieve(None, query, knowledge_base_ids=knowledge_base_ids, top_k=top_k,
                     source=source, score_threshold=score_threshold)


@observe_retrieval("retrieval.hybrid")
def _retrieve(_self, query, *, knowledge_base_ids, top_k, source, score_threshold):
    from app.rag.enhanced_retriever import get_enhanced_retriever
    ids = normalize_knowledge_base_ids(knowledge_base_ids)
    if not ids:
        return []
    store = get_retriever()
    enhanced = get_enhanced_retriever()
    pool = max(30, top_k * 2)
    paths = {}
    try:
        filters = {"source": source} if source else {}
        paths["semantic"] = store.retrieve(query, top_k=pool, knowledge_base_ids=ids,
                                            score_threshold=score_threshold, **filters)
    except Exception:
        logger.warning("Dense retrieval failed", exc_info=True)
    try:
        paths["bm25"] = enhanced.lexical_index().search(
            query, top_k=pool, knowledge_base_ids=ids, source=source)
    except Exception:
        logger.warning("Lexical retrieval failed", exc_info=True)
    if not paths:
        raise RuntimeError("No retrieval path available")
    docs = fuse(paths, ids, source)
    ranked = enhanced._apply_reranker(query, docs)
    return ranked[:top_k]
