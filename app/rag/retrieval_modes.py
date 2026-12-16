"""Comparable results for the retrieval inspector and benchmark runner."""


def retrieve_docs(query, *, knowledge_base_ids, top_k, score_threshold=None, mode="basic", store=None):
    if mode == "basic":
        from app.rag.retriever import get_retriever
        return (store or get_retriever()).retrieve(
            query, top_k=top_k, knowledge_base_ids=knowledge_base_ids,
            score_threshold=-1.0 if score_threshold == 0 else score_threshold)
    if mode == "hybrid":
        from app.rag.hybrid import hybrid_search
        docs = hybrid_search(query, knowledge_base_ids, top_k=top_k, score_threshold=score_threshold or 0)
    elif mode == "enhanced":
        from app.rag.enhanced_retriever import get_enhanced_retriever
        result = get_enhanced_retriever().retrieve(
            query, knowledge_base_ids=knowledge_base_ids, top_k=top_k)
        docs = [doc for block in result.knowledge_blocks
                if not score_threshold or block.block_score >= score_threshold
                for doc in block.docs][:top_k]
    else:
        raise ValueError("Unknown retrieval mode")
    return [{"content": d.content, "metadata": {**d.metadata, "score": d.score,
             "retrieval_path": d.retrieval_path}} for d in docs]
