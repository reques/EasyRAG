"""Request-scoped event bus and canonical execution trace events.

The public contract is independent from LangGraph. Existing
``kind/stage/title/content`` fields remain so older observers keep working,
while persistence and the UI consume:
``id, parent_id, type, status, timestamp, input, output, metadata``.
"""
from __future__ import annotations

import contextvars
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterator, List, Optional

EVENT_TYPES = frozenset({
    "agent_start", "planning", "reasoning_summary", "tool_call", "tool_result",
    "file_operation", "code_execution", "error", "final_response",
})
_RESERVED_KEYS = frozenset({
    "id", "parent_id", "type", "status", "timestamp", "input", "output",
    "metadata", "trace_id", "span", "session_id", "kind", "stage", "title",
    "content", "ts",
})
_FILE_TOOLS = frozenset({
    "read_file", "write_file", "edit_file", "delete_file", "move_file",
    "copy_file", "search_file", "list_files", "apply_patch", "create_file",
})
_CODE_TOOLS = frozenset({
    "execute_python", "execute_code", "execute_shell", "run_command", "shell",
    "terminal", "python",
})


@dataclass(frozen=True)
class TraceInfo:
    trace_id: str
    span: str = "main"
    session_id: str = ""


@dataclass
class RequestTrace:
    trace: TraceInfo
    events: List[Dict[str, Any]]


_current_trace: ContextVar[Optional[TraceInfo]] = ContextVar("agent_current_trace", default=None)
_event_sinks: ContextVar[tuple] = ContextVar("agent_event_sinks", default=())
_event_log: ContextVar[Optional[List[Dict[str, Any]]]] = ContextVar("agent_event_log", default=None)
_trace_root: ContextVar[str] = ContextVar("agent_trace_root", default="")
_open_events: ContextVar[Optional[Dict[str, str]]] = ContextVar("agent_open_events", default=None)
_stream_events: ContextVar[Optional[dict]] = ContextVar("agent_stream_events", default=None)
_tool_call_id: ContextVar[str] = ContextVar("agent_tool_call_id", default="")


@contextmanager
def use_tool_call_id(call_id: str):
    """Correlate model, registry and retrieval events across worker threads."""
    token = _tool_call_id.set(call_id)
    try:
        yield
    finally:
        _tool_call_id.reset(token)


def new_trace_id() -> str:
    return uuid.uuid4().hex[:16]


def get_trace() -> Optional[TraceInfo]:
    return _current_trace.get()


def get_trace_id() -> str:
    trace = _current_trace.get()
    return trace.trace_id if trace else ""


@contextmanager
def use_request_trace(session_id: str = "", span: str = "main", *, trace_id: str = "", reuse: bool = False) -> Iterator[RequestTrace]:
    """Create one in-memory trace. Sinks stream events during execution."""
    active = _current_trace.get()
    if reuse and active is not None and active.session_id == session_id:
        yield RequestTrace(trace=active, events=_event_log.get() if _event_log.get() is not None else [])
        return
    trace = TraceInfo(trace_id=trace_id or new_trace_id(), span=span, session_id=session_id)
    log: List[Dict[str, Any]] = []
    trace_token = _current_trace.set(trace)
    log_token = _event_log.set(log)
    root_token = _trace_root.set("")
    open_token = _open_events.set({})
    stream_token = _stream_events.set({})
    try:
        yield RequestTrace(trace=trace, events=log)
    finally:
        _stream_events.reset(stream_token)
        _open_events.reset(open_token)
        _trace_root.reset(root_token)
        _event_log.reset(log_token)
        _current_trace.reset(trace_token)


@contextmanager
def use_span(span: str) -> Iterator[None]:
    parent = _current_trace.get()
    if parent is None:
        parent = TraceInfo(trace_id=new_trace_id(), span=span)
    token = _current_trace.set(replace(parent, span=span))
    try:
        yield
    finally:
        _current_trace.reset(token)


@contextmanager
def use_event_sink(sink: Callable[[Dict[str, Any]], None]) -> Iterator[None]:
    token = _event_sinks.set(_event_sinks.get() + (sink,))
    try:
        yield
    finally:
        _event_sinks.reset(token)


def _tool_event_type(tool: str, ending: bool) -> str:
    name = (tool or "").lower()
    if name in _FILE_TOOLS or any(part in name for part in ("file", "filesystem")):
        return "file_operation"
    if name in _CODE_TOOLS or any(part in name for part in ("python", "execute_code", "shell")):
        return "code_execution"
    return "tool_result" if ending else "tool_call"


def _canonical_type(kind: str, stage: str, artifact_kind: str, tool: str) -> str:
    if kind in EVENT_TYPES:
        return kind
    if kind == "agent":
        return "agent_start" if stage == "agent_start" else "final_response"
    if kind == "tool":
        return _tool_event_type(tool, stage in {"tool_end", "tool_error"})
    if kind == "artifact":
        if artifact_kind == "thought":
            return "reasoning_summary"
        if artifact_kind in {"tool", "delegate"}:
            return _tool_event_type(tool, False)
        if artifact_kind == "tool_result":
            return _tool_event_type(tool, True)
    if kind == "error" or stage in {"error", "tool_error", "task_error", "fallback"}:
        return "error"
    return "planning"


def _canonical_status(event_type: str, stage: str, explicit: Any) -> str:
    if explicit:
        return str(explicit)
    if event_type == "error" or stage.endswith("_error"):
        return "error"
    if stage.endswith("_start") or stage in {"progress", "understand", "reason", "tool", "generate"}:
        return "running"
    if stage.endswith("_end") or stage.endswith("_done") or event_type == "final_response":
        return "completed"
    return "info"


def _parent_for(event_type: str, stage: str, tool: str, event_id: str) -> str | None:
    opened = _open_events.get()
    root = _trace_root.get()
    span = get_trace().span if get_trace() else ""
    key = f"{span}:tool:{tool}:{_tool_call_id.get()}"
    span_key = f"{span}:root"
    if event_type == "agent_start":
        _trace_root.set(event_id)
        return None
    if opened is not None and stage == "task_start":
        opened[span_key] = event_id
        return root or None
    if opened is not None and stage == "tool_start":
        opened[key] = event_id
        return opened.get(span_key) or root or None
    if opened is not None and stage in {"tool_end", "tool_error"}:
        return opened.pop(key, None) or opened.get(span_key) or root or None
    if opened is not None and stage in {"task_end", "task_error", "task_skip"}:
        return opened.pop(span_key, None) or root or None
    return (opened or {}).get(span_key) or root or None


def emit(kind: str, stage: str, title: str, content: str = "", **extra: Any) -> Dict[str, Any] | None:
    """Emit one event; no active trace/sink remains a zero-cost no-op."""
    from app.agents.cancellation import check_run_cancelled
    check_run_cancelled()
    trace = _current_trace.get()
    sinks = _event_sinks.get()
    log = _event_log.get()
    if trace is None and not sinks and log is None:
        return None

    if _tool_call_id.get() and (kind == "tool" or stage in {"retrieve", "progress"}):
        extra.setdefault("tool_call_id", _tool_call_id.get())
    artifact_kind = str(extra.get("artifact_kind") or "")
    tool = str(extra.get("tool") or "")
    event_type = _canonical_type(kind, stage, artifact_kind, tool)
    # A public progress stream is one logical event, even when the provider
    # sends a single character at a time. Scope its source ID to this run/span.
    streams = _stream_events.get()
    stream_key = (
        trace.span if trace else "", event_type, str(extra.get("id") or "")
    ) if extra.get("id") and "streaming" in extra else None
    saved = streams.get(stream_key) if streams is not None and stream_key else None
    previous = saved[1] if saved else None
    event_id = previous["id"] if previous else uuid.uuid4().hex
    parent_id = previous["parent_id"] if previous else (
        extra.get("parent_id") or _parent_for(event_type, stage, tool, event_id)
    )
    status = _canonical_status(event_type, stage, extra.get("status"))
    if stream_key and not extra.get("status"):
        status = "running" if extra["streaming"] else "completed"
    timestamp = previous["timestamp"] if previous else datetime.now(timezone.utc).isoformat()
    if previous:
        content = previous["content"] + (content or "")
    supplied_input = extra.get("input")
    supplied_output = extra.get("output")
    is_finished = stage in {"tool_end", "tool_error"}
    if supplied_input is None and (
        event_type in {"agent_start", "tool_call"}
        or (event_type in {"file_operation", "code_execution"} and not is_finished)
    ):
        supplied_input = content or None
    if supplied_output is None and (
        event_type in {"planning", "reasoning_summary", "tool_result", "final_response", "error"}
        or (event_type in {"file_operation", "code_execution"} and is_finished)
    ):
        supplied_output = content or None
    metadata = {
        "span": trace.span if trace else "",
        "session_id": trace.session_id if trace else "",
        "legacy_kind": kind,
        "stage": stage,
        "title": str(title)[:80],
    }
    for key, value in extra.items():
        if key not in _RESERVED_KEYS and key != "artifact_kind":
            metadata[key] = value
    if artifact_kind:
        metadata["artifact_kind"] = artifact_kind
    if extra.get("id"):
        metadata["source_event_id"] = str(extra["id"])
    if stream_key:
        # SSE consumers replace by ID; persisted history contains the same
        # complete snapshot, never an extra row for each delta/end marker.
        metadata["stream_mode"] = "snapshot"

    event: Dict[str, Any] = {
        "id": event_id,
        "parent_id": parent_id,
        "type": event_type,
        "status": status,
        "timestamp": timestamp,
        "input": supplied_input,
        "output": supplied_output,
        "metadata": metadata,
        "trace_id": trace.trace_id if trace else "",
        "span": trace.span if trace else "",
        "session_id": trace.session_id if trace else "",
        "kind": kind,
        "stage": stage,
        "title": str(title)[:80],
        "content": content or "",
        "ts": round(time.time(), 3),
    }
    for key, value in extra.items():
        if key not in _RESERVED_KEYS:
            event[key] = value
    if log is not None:
        if saved:
            log[saved[0]] = event
        else:
            log.append(event)
    if streams is not None and stream_key:
        streams[stream_key] = (saved[0] if saved else len(log or []) - 1, event)
    for sink in sinks:
        try:
            sink(dict(event))
        except Exception:
            pass
    return event


def public_event(event: Dict[str, Any]) -> Dict[str, Any]:
    """Project an event onto the stable SSE/API contract."""
    return {
        key: event.get(key)
        for key in ("id", "parent_id", "type", "status", "timestamp", "input", "output", "metadata", "trace_id")
    }


def token_usage_from_message(message: Any) -> Dict[str, int]:
    """Normalize LangChain/OpenAI usage metadata across providers."""
    usage = getattr(message, "usage_metadata", None) or {}
    response = getattr(message, "response_metadata", None) or {}
    if not usage:
        usage = response.get("token_usage") or response.get("usage") or {}
    input_tokens = int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0)
    output_tokens = int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0)
    total_tokens = int(usage.get("total_tokens", input_tokens + output_tokens) or 0)
    return {"input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": total_tokens}


def add_token_usage(
    total: Dict[str, int], message: Any, seen: set[str],
    last_call: Optional[Dict[str, int]] = None,
) -> None:
    """Add usage once per AI message (stream and value modes may repeat it)."""
    usage = token_usage_from_message(message)
    if not any(usage.values()):
        return
    key = str(getattr(message, "id", "") or id(message))
    if key in seen:
        return
    seen.add(key)
    for name, value in usage.items():
        total[name] = int(total.get(name, 0)) + value
    if last_call is not None:
        last_call.clear()
        last_call.update(usage)
        meter = (getattr(message, "response_metadata", None) or {}).get("context_meter")
        if isinstance(meter, dict):
            last_call.update({name: meter.get(name) for name in (
                "api_model", "profile_id", "context_window", "context_source", "breakdown",
            )})
        last_call["model_call_id"] = key
        emit(
            "planning", "model_usage", "模型用量",
            token_usage=dict(total), context_usage=dict(last_call),
            status="completed",
        )


def snapshot_request_context() -> "contextvars.Context":
    return contextvars.copy_context()


def clear_trace_context() -> None:
    """Detach background work from the completed chat's event log and sinks."""
    for variable, empty in (
        (_current_trace, None), (_event_log, None), (_event_sinks, ()),
        (_trace_root, ""), (_open_events, None), (_stream_events, None),
    ):
        variable.set(empty)


def run_with_request_context(
    context: "contextvars.Context", fn: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    return context.run(fn, *args, **kwargs)
