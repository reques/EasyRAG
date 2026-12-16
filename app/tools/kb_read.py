"""Authorised document enumeration and section reading. No filesystem paths."""
import json
from app.tools.registry import ToolDefinition


def read(file_id="", offset=0, section=""):
    from app.services.evidence import active_evidence
    from app.services.knowledge_context import get_authorised_kb_ids
    from app.rag.retriever import get_retriever
    from app.rag.enhanced_retriever import CandidateDoc

    ledger = active_evidence()
    allowed = set(get_authorised_kb_ids() or ())
    if not ledger or not allowed or allowed != set(ledger.ids):
        return "未授权知识库。"
    start = max(0, int(offset or 0))
    if not file_id:
        files = list(ledger.files.values())
        return json.dumps({"total": len(files), "files": files[start:start+30]}, ensure_ascii=False)
    file = ledger.files.get(file_id)
    if not file or file["kb"] not in allowed:
        return "无法访问此文件。"
    store = get_retriever()
    if hasattr(store, "scan_chunks"):
        rows = store.scan_chunks(file["kb"], file["filename"])
    elif not file.get("ambiguous"):
        rows = ({"content": t, "metadata": {"source": file["filename"], "knowledge_base_id": file["kb"]}}
                for t in store.list_chunks_by_source(file["kb"], file["filename"]))
    else:
        return "同名文件缺少定位信息。"
    docs = []
    for row in rows:
        meta = row["metadata"]
        if meta.get("file_id") and str(meta["file_id"]) != file_id:
            continue
        if section and section not in str(meta.get("section_path", "")):
            continue
        docs.append((meta.get("chunk_index") or 0, row["content"], meta))
    docs.sort(key=lambda row: row[:2])
    docs = [CandidateDoc(content=text[i:i+1000], metadata={**meta, "offset": i}, retrieval_path="read")
            for _, text, meta in docs for i in range(0, len(text), 1000)]
    lines = [ledger.add(doc, ledger.query) for doc in docs[start:start+5]]
    if not all(lines):
        return "片段无法定位或已达证据上限，未完成阅读。"
    end = start + len(lines)
    return json.dumps({"total": len(docs), "offset": start, "returned": len(lines),
                       "filename": file["filename"], "next": end if end < len(docs) else None,
                       "excerpts": lines}, ensure_ascii=False)


TOOL = ToolDefinition(
    name="kb_read",
    description="列出授权文件，或按文件 ID 分页读取片段及来源。可按章节路径筛选。未提供 ID 时每页列 30 份文件，提供时每页 5 个片段。长片段切成连续小段，next 为空才表示读完。",
    fn=read,
    arg_schema={
        "file_id": ("string", "文件 ID，留空列出文件", False),
        "offset": ("integer", "起始位置，从 0 开始", False),
        "section": ("string", "章节名，可省略", False),
    },
    metadata={"public": True, "capabilities": ["kb.read"]},
)
