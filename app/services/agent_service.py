"""Agent service layer - Agent routing (dynamic / deepagents).

路由说明（2026-10 收口）：``select_agent_mode`` 是**唯一**的路由决策入口。
``run()``（非流式）与 ``run_stream()``（流式）都消费它的结论，路由层
（chat_router）也只消费它 —— 不允许任何调用方自行推导"本次该走哪条路径"，
否则两个入口会各自长出一套判断并逐渐分叉。
"""
from __future__ import annotations
import json
import time
from typing import Any, Dict, List, Literal, Optional, Tuple
from app.agents.context import ChatContext
from app.services.evidence import evidence_scope, active_evidence
from app.core.config import get_settings
from app.core.logger import get_logger

logger = get_logger(__name__)
cfg = get_settings()

#: 本次 Run 的执行路径。``run()`` / ``run_stream()`` / 路由层共用同一裁决结果。
AgentMode = Literal["dynamic", "deepagents"]


_LEGACY_RUN_KEYS = (
    "session_id",
    "history",
    "user_id",
    "knowledge_base_ids",
    "knowledge_catalog",
    "image_data",
)


def _merge_legacy_kwargs(
    context: Optional[ChatContext], legacy: Dict[str, Any]
) -> ChatContext:
    """阶段 2 过渡：把散装 run() 关键字参数合入 ChatContext（迁移期兼容）。

    context 已给出时散装参数仅允许出现在 context 里为空的字段（显式传入
    优先）；未知关键字直接报错，避免拼写错误静默丢失。
    """
    extra = {k: v for k, v in legacy.items() if k not in _LEGACY_RUN_KEYS}
    if extra:
        raise TypeError(f"unexpected keyword arguments: {sorted(extra)}")
    if context is None:
        return ChatContext(
            thread_id=str(legacy.get("session_id") or "default"),
            user_id=(
                str(legacy["user_id"])
                if legacy.get("user_id") is not None
                else None
            ),
            knowledge_base_ids=tuple(legacy.get("knowledge_base_ids") or ()),
            knowledge_catalog=tuple(legacy.get("knowledge_catalog") or ()),
            image_data=legacy.get("image_data"),
            history=tuple(legacy.get("history") or ()),
        )
    for key in ("session_id", "history", "user_id", "knowledge_base_ids",
                "knowledge_catalog", "image_data"):
        if key not in legacy or legacy[key] is None:
            continue
        value = legacy[key]
        if key == "session_id":
            context.thread_id = str(value)
        elif key == "user_id":
            context.user_id = str(value)
        elif key == "history":
            context.history = tuple(value or ())
        elif key == "knowledge_base_ids":
            context.knowledge_base_ids = tuple(value or ())
        elif key == "knowledge_catalog":
            context.knowledge_catalog = tuple(value or ())
        elif key == "image_data":
            context.image_data = value
    return context


class SessionStore:
    """Lightweight in-memory session history with TTL expiry."""

    def __init__(self, ttl: int = 3600):
        self._ttl = ttl
        # {session_id: {"history": [...], "last_access": float}}
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def _evict_expired(self) -> None:
        now = time.time()
        expired = [sid for sid, s in self._sessions.items()
                   if now - s["last_access"] > self._ttl]
        for sid in expired:
            del self._sessions[sid]
            logger.debug("[session] evicted expired session: %s", sid)

    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        """Return the conversation history for *session_id* (may be empty)."""
        self._evict_expired()
        session = self._sessions.get(session_id)
        if session:
            session["last_access"] = time.time()
            return list(session["history"])
        return []

    def append(self, session_id: str, query: str, answer: str) -> None:
        """Append a (query, answer) turn to the session history."""
        if session_id not in self._sessions:
            self._sessions[session_id] = {"history": [], "last_access": time.time()}
        session = self._sessions[session_id]
        session["history"].append({"role": "user",      "content": query})
        session["history"].append({"role": "assistant", "content": answer})
        session["last_access"] = time.time()
        # Keep last 20 turns (40 messages) to bound memory
        if len(session["history"]) > 40:
            session["history"] = session["history"][-40:]

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


class AgentService:
    def __init__(self):
        self._sessions = SessionStore(ttl=cfg.SESSION_TTL)

    # ── 智能路由：auto 模式下判断是否走多智能体 ──────────────────────────────
    # 领域 → 关键词（2026-08-15 修订：从"围绕法律手工列举的组合"改为领域字典，
    # 保证知识库类型多样时跨领域查询仍能触发多智能体。新增领域只需加一行）。
    _DOMAIN_KEYWORDS: Dict[str, Tuple[str, ...]] = {
        "法律": ("法律", "法条", "合同", "劳动", "赔偿", "安全生产", "民法典",
                 "刑法", "行政处罚", "诉讼", "合规", "仲裁", "条款"),
        "代码/计算": ("代码", "脚本", "python", "计算", "程序", "算法", "开发",
                     "调试", "接口", "部署", "实现"),
        "写作/整理": ("写", "生成", "创作", "编写", "撰写", "起草", "整理",
                     "总结", "报告", "摘要"),
        "检索/查询": ("查询", "检索", "搜索", "查一下", "查找", "了解", "调研"),
        "分析/解读": ("分析", "解读", "解释", "说明", "比较", "对比", "评估", "研究"),
        "金融/财经": ("股票", "基金", "投资", "理财", "汇率", "利率", "税务",
                     "保险", "贷款", "财务"),
        "医疗/健康": ("医院", "医生", "药品", "症状", "诊断", "治疗", "健康",
                     "饮食", "营养", "运动"),
        "科技/互联网": ("人工智能", "机器学习", "大模型", "芯片", "互联网",
                       "软件", "硬件", "数据"),
        "职场/人力": ("简历", "面试", "职场", "加班", "裁员", "晋升", "绩效", "沟通"),
        "生活/消费": ("菜谱", "做饭", "装修", "旅游", "机票", "酒店", "攻略", "购物"),
        "教育/学术": ("考试", "学习", "课程", "论文", "考研", "留学", "培训", "教材"),
        "历史/人文": ("历史", "文化", "朝代", "文物", "哲学", "名著", "人物"),
    }

    @staticmethod
    def _should_use_multi(query: str, history: Optional[List[Dict[str, str]]] = None) -> bool:
        """auto 模式下按查询特征判断是否走多智能体路径。

        2026-08-26（阶段 3）：命中后路由到 DeepAgents（主 Agent + SubAgent +
        spawn_tasks DAG），Orchestrator-Worker 已退役。规则本身不变：

        规则（轻量，不调用 LLM）：
        1. 查询命中 ≥2 个**不同领域**的关键词 → multi
           （领域来自 _DOMAIN_KEYWORDS 字典，法律/代码/金融/医疗/教育/生活…
           任意跨领域组合都命中，不再围绕单一领域列举 pair）
        2. 查询长度 > 80 字符且含「然后」「再」「并且」「同时」等连词 → multi
        3. 其余 → single（快速路径）
        """
        q = query.lower()
        hit_domains = {
            name
            for name, keywords in AgentService._DOMAIN_KEYWORDS.items()
            if any(k in q for k in keywords)
        }
        if len(hit_domains) >= 2:
            return True

        # 长查询 + 连词
        connectors = ("然后", "接着", "再", "并且", "同时", "以及", "之后")
        if len(query) > 80 and any(c in query for c in connectors):
            return True

        return False

    def select_agent_mode(
        self,
        query: str,
        context: Optional[ChatContext] = None,
    ) -> AgentMode:
        """裁决本次 Run 走哪条 Agent 路径 —— 唯一路由决策点。

        返回 ``"deepagents"`` 或 ``"dynamic"``。``AgentService.run``（非流式）、
        ``AgentService.run_stream``（流式）与路由层都调用本方法；**任何调用方都
        不得再自行推导路径**，否则同一次请求在两个入口可能被判定成不同模式。

        规则（顺序即优先级）：

        1. ``AGENT_MODE=deepagents``，或请求显式 ``deep_research`` → deepagents；
        2. ``AGENT_MODE=multi``（deepagents 的兼容别名，已废弃）→ deepagents；
        3. ``AGENT_MODE=auto`` 且查询命中复杂特征（``_should_use_multi``）→ deepagents；
        4. 其余（auto 普通问题 / dynamic）→ dynamic。

        ``AGENT_MODE=single`` 已退役：记一条 warning 后按 dynamic 处理。历史代码
        的注释写的是"按 auto 处理"，但实际分支只是打印警告、**没有**再走 auto 的
        复杂判定 —— 本方法按实际行为保留该语义（改动需要单独评估，不混在收口里）。
        """
        if context is not None and context.agent_config is not None:
            return context.agent_config.mode
        if cfg.AGENT_MODE == "deepagents" or (context is not None and context.deep_research):
            return "deepagents"

        if cfg.AGENT_MODE == "multi":
            logger.warning(
                "[agent_service] AGENT_MODE=multi 已废弃（deepagents 别名），"
                "建议改用 AGENT_MODE=deepagents"
            )
            return "deepagents"

        # 退役配置容错：只警告，不参与 auto 的复杂判定（与原实现一致）
        if cfg.AGENT_MODE == "single":
            logger.warning(
                "[agent_service] AGENT_MODE=single 已退役（固定管线删除），按 auto 处理；"
                "请更新配置为 auto / dynamic / deepagents"
            )
            return "dynamic"

        history = list(context.history) if context is not None else []
        if cfg.AGENT_MODE == "auto" and self._should_use_multi(query, history):
            logger.info(
                "[agent_service] auto 判定复杂任务，路由至 deepagents（主 Agent 自行拆解/委派）"
            )
            return "deepagents"

        return "dynamic"

    def run(self, query: str, context: Optional[ChatContext] = None, **legacy) -> Dict[str, Any]:
        """智能路由入口（阶段 2：请求参数收拢为 ChatContext）。

        context: 声明式请求上下文（thread_id/user/model/skills/KB 授权/历史/
        流式回调），见 ``app/agents/context.py``。**legacy 兼容期**：阶段 2
        过渡保留散装关键字参数（session_id/history/user_id/knowledge_base_ids/
        knowledge_catalog/image_data），内部合入 context —— 调用方迁移完成后
        删除（阶段 6 前端适配时一并清理）。
        """
        context = _merge_legacy_kwargs(context, legacy)
        session_id = context.thread_id
        logger.info("[agent_service] session=%s query=%r", session_id, query[:80])

        # ── 唯一路由决策：run() 与 run_stream() 消费同一结论 ────────────────
        if self.select_agent_mode(query, context) == "deepagents":
            return self._run_deep(query, context=context)

        # ── 轻量动态 Agent（auto 普通问题 / AGENT_MODE=dynamic）──
        # 模型每轮自行决策：直接回答 / 调工具（web_search、calculator…）/ 检索
        # 知识库（kb_search）；简单问题只消耗一次 LLM 调用。
        # （阶段 0，2026-09-02：AGENT_MODE=single 与 app/graph 固定管线已退役，
        #  auto/dynamic/deepagents 之外不再有兜底分支。）
        logger.info("[agent_service] 路由至 dynamic agent（动态工具/检索决策）")
        return self._run_dynamic(query, context=context)

    # ── 流式入口（SSE 路由调用；与 run() 消费同一路由裁决）──────────────
    def run_stream(
        self,
        query: str,
        context: Optional[ChatContext] = None,
        *,
        event_sink=None,
        **legacy,
    ) -> Dict[str, Any]:
        """流式入口 —— 路由层**唯一**允许调用的 Agent 执行入口。

        与 ``run()`` 的差别只在流式通道：``run_stream`` 额外接受
        ``event_sink``（``app.agents.events.use_event_sink`` 的接收端），
        让路由层把统一事件流桥接成 SSE；``context.on_step`` /
        ``context.on_artifact`` 仍由调用方按老方式挂在 context 上。

        为什么要这个方法（2026-10）：此前 SSE 路由直接调用 ``agent._run_deep``
        / ``agent._run_dynamic`` 两个私有方法，因为 "run() 的签名没有给它
        event_sink"。于是同一条 deep 路径出现两个入口，且**只有 run() 那条**
        包了 request trace（``events`` / ``trace_id``）—— 流式入口要靠路由层
        自己补齐委派持久化所需的 events，两条链路的语义已经开始分叉。
        把流式需要的能力提升为公开契约后，执行期上下文（trace / 授权 /
        观察者 / 事件 sink）统一在本方法内建立，路由层不再需要知道有哪几条
        私有路径。

        参数：
        - ``event_sink``：可选 ``Callable[[dict], None]``，收到统一事件流事件。
        - ``legacy``：阶段 2 过渡期的散装关键字参数，语义同 ``run()``。
        """
        from contextlib import nullcontext

        from app.agents.events import use_event_sink

        mode = self.select_agent_mode(query, context)

        if event_sink is None:
            sink_scope = nullcontext()
        else:
            sink_scope = use_event_sink(event_sink)

        with sink_scope:
            if mode == "deepagents":
                return self._run_deep(query, context=context, **legacy)
            return self._run_dynamic(query, context=context, **legacy)

    # ── DeepAgents 模式（AGENT_MODE=deepagents）──────────────────────────
    def _run_dynamic(
        self,
        query: str,
        context: Optional[ChatContext] = None,
        **legacy,
    ) -> Dict[str, Any]:
        """轻量动态 Agent 入口：请求级 trace + 统一事件流。

        复用 ``app/agents/dynamic.run_dynamic_agent``：模型通过函数调用自行决定
        是否调工具、是否检索、是否直接回答；返回与单 Agent 兼容的响应结构。
        """
        from app.agents.context import ChatContext as _Ctx
        from app.agents.dynamic import run_dynamic_agent
        from app.agents.events import emit, use_request_trace
        from app.observability.context import observation_scope

        context = context or _Ctx(thread_id="default")
        if legacy:
            context = _merge_legacy_kwargs(context, legacy)
        mode = "dynamic"
        with (
            use_request_trace(session_id=context.thread_id, trace_id=context.local_trace_id,
                              reuse=bool(context.execution_id)) as request_trace,
            observation_scope(f"agent.{mode}.main", kind="agent",
                              metadata={"agentId": f"{mode}/main", "agentMode": mode}),
        ):
            emit(
                "agent", "agent_start", "Agent 开始执行", query,
                input=query, mode="dynamic", model_id=context.model_id,
            )
            try:
                history = list(context.history)
                if not history and self._sessions is not None:
                    history = self._sessions.get_history(context.thread_id)
                context.history = tuple(history)
                with evidence_scope(context, query) as ledger:
                    result = run_dynamic_agent(query, context=context)
                    ledger.finish(result)
                emit(
                    "agent", "final_response", "Agent 执行完成",
                    result.get("final_answer", ""),
                    output=result.get("final_answer", ""),
                    status="completed",
                    mode="dynamic",
                    elapsed_ms=round(float(result.get("elapsed_seconds", 0)) * 1000, 1),
                    token_usage=result.get("token_usage") or {},
                    context_usage=result.get("context_usage") or {},
                )
            except Exception as exc:
                emit("error", "error", "Agent 执行失败", str(exc), output=str(exc), status="error")
                raise
            result["trace_id"] = request_trace.trace.trace_id
            result["events"] = list(request_trace.events)
            return result


    def _run_deep(
        self,
        query: str,
        context: Optional[ChatContext] = None,
        **legacy,
    ) -> Dict[str, Any]:
        """DeepAgents 入口：建立请求级 trace（统一事件流，2026-08-26 阶段 1）。

        作用域内所有结构化事件（步骤/工具调用/委派）进入同一事件流，随响应
        返回 ``trace_id`` + ``events``（内存级执行轨迹，供诊断/前端消费；
        持久化在后续阶段接入）。SSE 步骤透传行为不变（见 _run_deep_inner）。
        """
        from app.agents.context import ChatContext as _Ctx
        from app.agents.events import emit, use_request_trace
        from app.observability.context import observation_scope

        context = context or _Ctx(thread_id="default")
        if legacy:
            context = _merge_legacy_kwargs(context, legacy)
        mode = "deepagents"
        with (
            use_request_trace(session_id=context.thread_id, trace_id=context.local_trace_id,
                              reuse=bool(context.execution_id)) as request_trace,
            observation_scope(f"agent.{mode}.main", kind="agent",
                              metadata={"agentId": f"{mode}/main", "agentMode": mode}),
        ):
            emit(
                "agent", "agent_start", "Agent 开始执行", query,
                input=query, mode="deepagents", model_id=context.model_id,
            )
            try:
                with evidence_scope(context, query) as ledger:
                    result = self._run_deep_inner(query, context=context)
                    ledger.finish(result)
                emit(
                    "agent", "final_response", "Agent 执行完成",
                    result.get("final_answer", ""),
                    output=result.get("final_answer", ""),
                    status="completed",
                    mode="deepagents",
                    elapsed_ms=round(float(result.get("elapsed_seconds", 0)) * 1000, 1),
                    token_usage=result.get("token_usage") or {},
                    context_usage=result.get("context_usage") or {},
                )
            except Exception as exc:
                emit("error", "error", "Agent 执行失败", str(exc), output=str(exc), status="error")
                raise
            result["trace_id"] = request_trace.trace.trace_id
            result["events"] = list(request_trace.events)
            return result

    def _run_deep_inner(
        self,
        query: str,
        context: Optional[ChatContext] = None,
        **legacy,
    ) -> Dict[str, Any]:
        """DeepAgents 风格：主 Agent（create_agent + task 工具）→ SubAgent。

        同步执行（子 Agent 内联在 task 工具中，无异步任务系统）。
        context.on_step: 可选回调 fn(step, detail)，供 SSE 流式端点实时透传
        阶段状态。context.on_artifact: 可选回调 fn(dict)，推送 ReAct 每轮推理
        思考 / 工具输入输出等中间产出（{kind, stage, title, content}），实时
        透传给前端。返回与单 Agent 兼容的响应结构。（由 _run_deep 包裹统一事件流。）
        """
        from app.agents.context import ChatContext as _Ctx
        from app.agents.checkpointing import (
            abandon_checkpoint_run,
            checkpoint_run_config,
            checkpoint_turn_message_id,
            prepare_checkpoint_input,
        )
        from app.agents.deep.agent import get_main_agent
        from app.agents.events import add_token_usage, emit
        from app.agents.run_context import assemble_base_run_context
        from app.services.knowledge_context import use_authorised_kb_ids
        from langgraph.errors import GraphRecursionError

        context = context or _Ctx(thread_id="default")
        if legacy:
            context = _merge_legacy_kwargs(context, legacy)
        session_id = context.thread_id
        on_step = context.on_step
        on_artifact = context.on_artifact
        knowledge_base_ids = list(context.knowledge_base_ids)

        start = time.perf_counter()
        steps: List[str] = []
        artifacts: List[Dict[str, Any]] = []

        def _step(step: str, detail: str = ""):
            steps.append(f"{step}: {detail}")
            emit("step", step, step, detail)
            if on_step:
                try:
                    on_step(step, detail)
                except Exception:
                    pass

        def _artifact(kind: str, stage: str, title: str, content: str):
            if not content and kind != "answer":
                return
            ev = {"kind": kind, "stage": stage, "title": title[:80], "content": content}
            # answer 是逐 token 正文流（正文随 done 整段下发/进气泡），
            # 只透传 SSE，不落 artifacts —— 落了会在历史回放里每个 token 刷一行"回答"
            if content and kind != "answer":
                artifacts.append(ev)
            # Token chunks remain on the response stream; the request wrapper
            # records one complete final_response node after the graph ends.
            if kind != "answer":
                emit("artifact", stage, title, content, artifact_kind=kind)
            if on_artifact:
                try:
                    on_artifact(dict(ev))
                except Exception:
                    pass

        # ── 组装消息（复用 prepare_context 的注入链，保证行为一致）──────
        # 2026-09-04 Skill 重构：Skill 区块由 SkillsMiddleware 按 activated_skills
        # 每轮动态渲染，不在此手工注入（见 app/skills/middleware.py）。
        # 先向流式客户端报告研究规划，再进入可能较慢的知识库检索，避免
        # 深度研究启动后长时间没有任何高层进度反馈。
        _step("understand", "DeepAgents 主 Agent 开始处理...")

        # ── 公共装配（2026-10 收口）：知识库目录 → 记忆 → 本轮提问 ────────
        # deep 与 dynamic 此前各写一遍同一段装配、靠注释对齐；现共用
        # app.agents.run_context。deep 特有部分是下面的知识库前置检索。
        _session_history = self._sessions.get_history(session_id) if self._sessions is not None else None
        assembled = assemble_base_run_context(
            query=query,
            context=context,
            checkpoint_kind="deep",
            session_history=_session_history,
        )
        history = assembled.history
        has_checkpoint = assembled.has_checkpoint
        resumed = False
        messages: List[Dict[str, Any]] = assembled.messages
        # 检索块插入位置：追加在记忆块之后、本轮 user 消息之前。
        _retrieval_insert_at = len(messages)

        # ── 知识库前置检索（2026-08-21, S1：此前 DeepAgents 从不检索知识库，
        #    系统提示却声称"检索结果会作为上下文提供"——知识库问答退化成纯 LLM
        #    生成。此处与 prepare_context 对齐：生成前检索并注入上下文）────
        sources: List[Dict[str, str]] = []
        token_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        context_usage: dict[str, int] = {}
        usage_message_ids: set[str] = set()
        ledger = active_evidence()
        if knowledge_base_ids and ledger and context.knowledge_catalog:
            _step("retrieve", "正在检索授权知识库")
            messages.insert(_retrieval_insert_at, {
                "role": "system", "id": "context:retrieval", "content": ledger.prompt(deep=True),
            })
            _step("retrieve_done", f"知识库命中 {len(ledger.sources)} 条")
        elif not knowledge_base_ids and has_checkpoint:
            messages.insert(_retrieval_insert_at, {
                "role": "system", "id": "context:retrieval", "content": "本轮未授权知识库检索。",
            })
        elif knowledge_base_ids:
            try:
                from app.rag.enhanced_retriever import (
                    format_blocks_for_prompt,
                    format_flat_for_prompt,
                    get_enhanced_retriever,
                )

                _kb_result = get_enhanced_retriever().retrieve(
                    query,
                    history=history,
                    knowledge_base_ids=list(knowledge_base_ids),
                )
                _kb_context = ""
                if _kb_result.knowledge_blocks:
                    _kb_context = format_blocks_for_prompt(_kb_result.knowledge_blocks)
                elif _kb_result.raw_docs:
                    _kb_context = format_flat_for_prompt(_kb_result.raw_docs)
                if _kb_context:
                    messages.insert(_retrieval_insert_at, {
                        "role": "system",
                        "id": "context:retrieval",
                        "content": (
                            "以下是知识库检索到的相关内容（回答时优先采用，并标注来源）：\n"
                            + _kb_context
                        ),
                    })
                    _step("retrieve", f"知识库命中 {len(_kb_result.raw_docs)} 条")
                    for _doc in _kb_result.raw_docs[:4]:
                        _src = (_doc.metadata or {}).get("source") or "知识片段"
                        _doc_text = str(_doc.content or "").strip()
                        if _doc_text:
                            _snippet = " ".join(_doc_text.split())[:90]
                            _artifact(
                                "retrieve", "retrieve", _src,
                                _snippet + ("…" if len(_doc_text) > 90 else ""),
                            )
                else:
                    _step("retrieve_done", "知识库无相关内容")
                    if has_checkpoint:
                        messages.insert(_retrieval_insert_at, {
                            "role": "system",
                            "id": "context:retrieval",
                            "content": "本轮知识库检索没有找到相关内容。",
                        })
                for _s in _kb_result.sources:
                    if _s not in sources:
                        sources.append(_s)
            except Exception as exc:
                logger.warning("[run_deep] kb retrieval failed: %s", exc)
                _step("retrieve_done", f"检索失败: {str(exc)[:50]}")

        messages.append({
            "role": "user",
            "content": query,
            "id": checkpoint_turn_message_id(
                session_id, query, history, context.input_message_id
            ),
        })

        # 请求级知识库授权：作用域内 kb_search 工具（含 task 委派的 SubAgent）
        # 都能读取当前用户授权范围，避免越权；contextvars 对同线程同步调用链可见
        # S3 步骤透传：task 工具读取该观察者，把子 Agent 中间步骤透传 SSE
        from app.agents.deep.observe import use_task_observers

        with (
            use_authorised_kb_ids(knowledge_base_ids),
            use_task_observers(_step, _artifact),
        ):
            agent = get_main_agent()
            run_config = checkpoint_run_config(
                session_id, "deep", cfg.DEEP_MAIN_RECURSION_LIMIT
            )
            from app.observability.langchain import with_model_callback
            run_config = with_model_callback(run_config)
            graph_input, _processed_count, resumed = prepare_checkpoint_input(
                agent,
                run_config,
                messages,
                resume=context.resume_checkpoint,
            )
            tool_called: Optional[str] = None
            final_state: Optional[Dict[str, Any]] = None
            recursion_hit = False
            # 最终回答逐 token 流式（2026-09-04）：stream_mode 混用 values +
            # messages。values 维持逐轮 step/artifact 解析；messages 吐出 LLM
            # token，只透传最终轮纯文本（tool_call_chunks / reasoning_content
            # 不是正文）。degraded / error 路径在收尾处补发流结束标记。
            streamed_any = False
            try:
                # stream_mode 混用：values 的 payload 是全量 state，messages
                # 的 payload 是 (token, metadata) 二元组。真实 langgraph 产出
                # (mode, payload)；测试 fake 可能直接产出 values chunk（旧契约），
                # 一并兼容。
                for stream_item in agent.stream(
                    graph_input,
                    config=run_config,
                    stream_mode=["values", "messages"],
                ):
                    from app.agents.cancellation import check_run_cancelled
                    check_run_cancelled()
                    if isinstance(stream_item, tuple) and len(stream_item) == 2:
                        mode, payload = stream_item
                    else:
                        mode, payload = "values", stream_item
                    if mode == "messages":
                        token_msg, _meta = payload
                        text = str(getattr(token_msg, "content", "") or "")
                        if not text:
                            continue
                        if getattr(token_msg, "tool_call_chunks", None):
                            continue
                        if (getattr(token_msg, "additional_kwargs", None) or {}).get(
                            "reasoning_content"
                        ):
                            continue
                        streamed_any = True
                        _artifact(
                            "answer", "generate", "回答", text,
                        )
                        continue
                    chunk = payload
                    final_state = chunk
                    msgs = chunk.get("messages") or []
                    if not msgs:
                        continue
                    last = msgs[-1]
                    mtype = getattr(last, "type", "")
                    if mtype == "ai":
                        add_token_usage(token_usage, last, usage_message_ids, context_usage)
                    tc = getattr(last, "tool_calls", None)
                    if tc:
                        # ReAct 一步：AI 消息正文 = 这一步的推理思考，tool_calls = 动作
                        # （act and reasoning：思考内容直接透出到步骤流，而非固定短语）
                        tool_called = tc[0].get("name", "")
                        _ai_thought = str(getattr(last, "content", "") or "").strip()
                        if _ai_thought:
                            # 思考过长时截断，避免刷屏（主对话框只展示思考要点）
                            _thought_snippet = " ".join(_ai_thought.split())[:400]
                            if len(_ai_thought) > 400:
                                _thought_snippet += "…"
                            _step("agent_reasoning", _thought_snippet)
                            _artifact("thought", "reason", "推理", _thought_snippet)
                        _args = tc[0].get("args") or {}
                        try:
                            _args_text = json.dumps(_args, ensure_ascii=False)[:800]
                        except Exception:
                            _args_text = str(_args)[:800]
                        _args_short = " ".join(_args_text.split())[:160]
                        if len(_args_text) > 160:
                            _args_short += "…"
                        _step("tool", f"调用 {tool_called} {_args_short}".rstrip())
                        _artifact(
                            "delegate" if tool_called == "task" else "tool",
                            "tool",
                            f"调用 {tool_called}",
                            _args_text,
                        )
                    elif mtype == "tool":
                        _t_content = str(getattr(last, "content", "") or "")
                        _step("tool_done", f"工具返回: {_t_content[:120]}")
                        # 工具返回 → 总结性截断（全文只在需要时可用，不进入主对话框）
                        _tool_flat = " ".join(_t_content.split())
                        _artifact(
                            "tool_result", "tool", "工具返回",
                            _tool_flat[:300] + ("…" if len(_tool_flat) > 300 else ""),
                        )
                        _step("agent_reasoning_done", "推理完成")
                    elif mtype == "ai" and getattr(last, "content", ""):
                        # 无 tool_calls 的 AI 消息 = 最终回答（循环末尾），不是中间思考
                        _step("generate", "主 Agent 生成回答中...")
            except GraphRecursionError:
                abandon_checkpoint_run(session_id, "deep")
                # S4 超限降级（2026-08-26，阶段 1）：基于已积累的 messages 强制收尾，
                # 对齐单 Agent 图的 "max iterations, forced answer"——不再直接返回错误。
                # final_state 保留了最后一个成功 chunk（部分执行状态）。
                recursion_hit = True
                steps.append("deep agent hit recursion limit, forced answer from partial state")
                _step("fallback", "已达推理步数上限，基于已有信息收尾")
            except Exception as exc:
                abandon_checkpoint_run(session_id, "deep")
                logger.error("[run_deep] deep agent error: %s", exc)
                steps.append(f"deep agent error: {exc}")
                _step("fallback", "深度研究执行失败，准备返回可用结果")
                return {
                    "query": query,
                    "session_id": session_id,
                    "final_answer": f"处理请求时发生错误: {exc}",
                    "intent": "deepagents",
                    "intent_confidence": 0.0,
                    "retrieval_triggered": False,
                    "retrieved_docs_count": 0,
                    "tool_triggered": False,
                    "tool_name": None,
                    "tool_result": None,
                    "tool_error": str(exc),
                    "sub_tasks": [],
                    "steps": steps,
                    "artifacts": artifacts,
                    "sources": sources,
                    "is_fallback": True,
                    "degraded": False,
                    "resumed": resumed,
                    "error_message": str(exc),
                    "elapsed_seconds": round(time.perf_counter() - start, 3),
                    "token_usage": token_usage,
                    "context_usage": context_usage,
                }

        msgs = (final_state or {}).get("messages") or []
        answer = ""
        answer_is_final_ai = False
        for m in reversed(msgs):
            content = getattr(m, "content", "") or ""
            if getattr(m, "type", "") == "ai" and content:
                answer = content if isinstance(content, str) else str(content)
                answer_is_final_ai = True
                break
        if not answer and msgs:
            answer = str(getattr(msgs[-1], "content", "") or "")

        # 正文流收尾：已流过 token 时补一个 streaming=False 标记（前端把
        # "回答"行折叠为完成态）。降级回答与已流正文不一致时，前端以 done
        # 的整段 delta 为准覆盖气泡（chat_router 补发整段 delta 的既有逻辑）。
        if streamed_any:
            _artifact("answer", "generate", "回答", "")

        if recursion_hit:
            # S4：部分状态里通常没有最终 AI 消息——用已收集的工具结果拼接
            # forced answer（与单 Agent 图 agent_reasoning 的收尾一致）。
            tool_texts = [
                str(getattr(m, "content", "") or "")
                for m in msgs
                if getattr(m, "type", "") == "tool"
            ]
            observations = "\n".join(t for t in tool_texts if t.strip())
            if not answer_is_final_ai:
                if observations:
                    answer = f"基于已有信息：\n{observations[:600]}"
                else:
                    # 无 AI 回答也无工具产出：answer 只是残留的原始消息文本，不可用
                    answer = "（已达推理步数上限，未能收集到足够信息；请尝试简化问题后重新提问。）"
            _step("generate_done", "超限收尾完成（降级回答）")
        else:
            _step("generate_done", f"回答完成（{len(answer)} 字符）")
        return {
            "query": query,
            "session_id": session_id,
            "final_answer": answer,
            "intent": "deepagents",
            "intent_confidence": 0.0,
            "retrieval_triggered": False,
            "retrieved_docs_count": 0,
            "tool_triggered": bool(tool_called),
            "tool_name": tool_called,
            "tool_result": None,
            "tool_error": None,
            "sub_tasks": [],
            "steps": steps,
            "artifacts": artifacts,
            "sources": sources,
            "is_fallback": False,
            "degraded": recursion_hit,
            "resumed": resumed,
            "elapsed_seconds": round(time.perf_counter() - start, 3),
            "token_usage": token_usage,
            "context_usage": context_usage,
        }

    # ── 流式路径 (SSE) ────────────────────────────────────────────────────
    def prepare_context(
        self,
        query: str,
        context: Optional[ChatContext] = None,
        **legacy,
    ) -> Dict[str, Any]:
        """同步检索 + 构建生成消息, 为流式生成准备上下文。

        阶段 2：请求参数收拢为 ChatContext（legacy 散装参数兼容同 run()）。
        编排流程（每一步都可通过 context.on_step 回调透传到前端实时展示）:
          0. 查询改写  — 追问/指代结合历史还原成自包含问题（"今天呢"→"无锡今天天气"）
          1. 意图识别  — 带历史分类, 决定走哪条编排分支
          2. 分支执行:
             chitchat      — 跳过检索/工具, 直接对话
             tool_use      — tool_selection + tool_execution, 工具结果注入上下文
             knowledge_qa  — 向量检索知识库
             complex_task  — 工具 + 检索组合
        返回 dict 含: messages / sources / intent / tool_result / resolved_query。
        context.on_step: 可选回调 fn(step, detail)，在关键步骤调用。
        context.on_artifact: 可选回调 fn(dict)，推送检索片段/工具结果等中间产出
          （{kind, stage, title, content}），供 SSE 实时透传给前端。
        """
        from app.graph.nodes import (
            intent_recognition, knowledge_retrieval, tool_selection, tool_execution,
            rewrite_query_with_history,
        )
        from app.prompts.templates import (
            ANSWER_NO_CONTEXT, ANSWER_WITH_CONTEXT,
            ANSWER_WITH_ENHANCED_CONTEXT,
        )
        from app.memory.context import assemble_memory_context

        context = context or ChatContext(thread_id="default")
        if legacy:
            context = _merge_legacy_kwargs(context, legacy)
        history = list(context.history)
        user_id = context.user_id
        knowledge_base_ids = list(context.knowledge_base_ids)
        knowledge_catalog = list(context.knowledge_catalog)
        image_data = context.image_data
        on_step = context.on_step
        on_artifact = context.on_artifact
        def _step(step: str, detail: str = ""):
            if on_step:
                try:
                    on_step(step, detail)
                except Exception:
                    pass

        def _artifact(kind: str, stage: str, title: str, content: str):
            if not on_artifact or not content:
                return
            try:
                on_artifact({
                    "kind": kind, "stage": stage,
                    "title": title[:80], "content": content,
                })
            except Exception:
                pass

        def _summarize_tool_result(tool: str, text: str) -> str:
            """工具返回 → 总结性描述（不贴全文，主对话框只展示要点）。"""
            # web_search 返回 JSON：提取结果条数与标题做总结
            if tool == "web_search":
                try:
                    data = json.loads(text)
                    results = data.get("results") or []
                    if isinstance(results, list) and results:
                        titles = [
                            str(r.get("title") or r.get("url") or "")
                            for r in results if isinstance(r, dict)
                        ]
                        titles = [t for t in titles if t][:3]
                        tail = "…" if len(results) > 3 else ""
                        return f"搜索到 {len(results)} 条结果：" + "、".join(titles) + tail
                except Exception:
                    pass
            flat = " ".join(text.split())
            return flat[:200] + ("…" if len(flat) > 200 else "")

        # 0. 查询改写：把"今天呢"这类追问结合历史还原成自包含问题
        _step("understand", "理解问题中...")
        resolved_query = rewrite_query_with_history(query, history)
        if resolved_query != query:
            _step("understand_done", f"理解为：{resolved_query}")
        else:
            _step("understand_done", query[:60])

        state: Dict[str, Any] = {
            "query": resolved_query, "steps": [], "user_id": user_id,
            "knowledge_base_ids": list(knowledge_base_ids or []),
            "knowledge_catalog": list(knowledge_catalog or []),
            "history": history,
        }

        # 1. 意图识别（带历史）
        _step("intent", "判断问题类型...")
        state.update(intent_recognition(state))
        intent = state.get("intent", "knowledge_qa")
        intent_label = {
            "knowledge_qa": "知识库问答", "tool_use": "联网/工具查询",
            "complex_task": "复杂任务", "chitchat": "闲聊", "direct": "直接回答",
        }.get(intent, intent)
        _step("intent_done", f"{intent_label}（置信度 {state.get('intent_confidence', 0):.0%}）")
        logger.info("[prepare_context] intent=%s conf=%.2f", intent, state.get("intent_confidence", 0))

        sources: List[Dict[str, Any]] = []
        tool_result_text = "N/A"

        # 2. 工具路径: tool_use 或 requires_tool 时执行工具
        if state.get("requires_tool") or intent == "tool_use":
            state.update(tool_selection(state))
            tool_name = state.get("tool_name")
            if tool_name:
                _step("tool", f"调用工具 {tool_name}...")
            state.update(tool_execution(state))
            if state.get("tool_triggered") and state.get("tool_result") is not None:
                tool_result_text = str(state["tool_result"])
                # 结果摘要进 detail，前端可直接展示工具返回了什么
                _tool_summary = tool_result_text.strip().replace("\n", " ")
                if len(_tool_summary) > 60:
                    _tool_summary = _tool_summary[:60] + "…"
                _step("tool_done", f"{tool_name} 返回：{_tool_summary}" if _tool_summary else f"{tool_name} 返回结果")
                # 工具返回 → 总结性要点（主对话框不贴全文）
                _artifact("tool_result", "tool", f"{tool_name} 返回", _summarize_tool_result(tool_name, tool_result_text))
            elif state.get("tool_error"):
                _step("tool_done", f"{tool_name} 失败：{state['tool_error'][:50]}")
                _artifact("tool_result", "tool", f"{tool_name} 失败", " ".join(str(state["tool_error"]).split())[:200])
            sources.extend(state.get("sources") or [])  # web_search 的引用

        # 3. 检索路径: 需要检索时做向量检索(chitchat 通常 requires_retrieval=False)
        docs = []
        if state.get("requires_retrieval", True) or intent in ("knowledge_qa", "complex_task"):
            _kb_count = len(list(knowledge_base_ids or []))
            _step(
                "retrieve",
                f"在 {_kb_count} 个知识库中检索..." if _kb_count else "检索知识库...",
            )
            state.update(knowledge_retrieval(state))
            docs = state.get("retrieved_docs") or []
            if docs:
                # 来源文件名摘要（最多 3 个），让"命中 N 条"落到具体文件上
                _src_titles: List[str] = []
                for _s in (state.get("kb_sources") or []):
                    _t = _s.get("title") or ""
                    if _t and _t not in _src_titles:
                        _src_titles.append(_t)
                    if len(_src_titles) >= 3:
                        break
                _retrieve_detail = f"命中 {len(docs)} 条知识"
                if _src_titles:
                    _retrieve_detail += "，来源：" + "、".join(_src_titles)
                _step("retrieve_done", _retrieve_detail)
                # 检索命中 → 推送总结性摘要（来源名 + 首句），不贴全文
                for _doc in docs[:4]:
                    _doc_meta = _doc.get("metadata") or {}
                    _doc_title = (
                        _doc.get("source")
                        or _doc.get("title")
                        or _doc.get("filename")
                        or _doc_meta.get("source")
                        or _doc_meta.get("title")
                        or _doc_meta.get("filename")
                        or "知识片段"
                    )
                    _doc_content = str(_doc.get("content") or "").strip()
                    # 取首句（前 90 字）作为一句话摘要
                    _doc_snippet = " ".join(_doc_content.split())[:90]
                    if _doc_snippet:
                        _tail = "…" if len(_doc_content) > 90 else ""
                        _artifact("retrieve", "retrieve", f"{_doc_title}", _doc_snippet + _tail)
            else:
                _step("retrieve_done", "知识库无相关内容")
            sources.extend(state.get("kb_sources") or [])
            # knowledge_retrieval 内 web fallback 的 sources 也合并
            for s in (state.get("sources") or []):
                if s not in sources:
                    sources.append(s)

        # 4. 拼装生成消息（语义记忆: 注入用户 facts 到 system prompt）
        #    生成步骤 detail 带上当前模型名，前端"生成回答"节点更具体
        try:
            from app.llm.client import get_active_chat_model_profile
            _active_profile = get_active_chat_model_profile()
            _gen_model = _active_profile.name if _active_profile else ""
        except Exception:
            _gen_model = ""
        _step("generate", "生成回答中..." + (f"（{_gen_model}）" if _gen_model else ""))
        memory_context = assemble_memory_context(
            history,
            user_id,
            query=resolved_query,
            exclude_trailing_user=True,
        )
        history = [dict(item) for item in memory_context.history]
        state["history"] = history
        messages = memory_context.as_dict_messages()

        from app.services.knowledge_catalog import format_knowledge_catalog
        # Skill 指令注入（2026-09-04 重构）：prepare_context 是**非 Agent 路径**
        # （固定编排 + 单次生成调用，无 read_skill、无多轮循环），渐进式披露在
        # 这里无从发生，因此 eager=True 直接展开全文。Agent 路径（dynamic /
        # deep）由 SkillsMiddleware 按 activated_skills 渐进渲染。
        from app.skills.runtime import get_active_skill_context

        skill_prompt = get_active_skill_context().render_prompt(eager=True)
        if skill_prompt:
            messages.insert(0, {"role": "system", "content": skill_prompt})

        messages.insert(0, {
            "role": "system",
            "content": format_knowledge_catalog(state.get("knowledge_catalog")),
        })

        knowledge_blocks = state.get("knowledge_blocks")
        if knowledge_blocks and docs:
            from app.rag.enhanced_retriever import format_blocks_for_prompt
            from app.graph.nodes import _rebuild_blocks
            context = format_blocks_for_prompt(_rebuild_blocks(knowledge_blocks, docs))
            # 截断保护：防止超大 context 导致 LLM 流式输出为空
            MAX_CONTEXT_CHARS = 8000
            if len(context) > MAX_CONTEXT_CHARS:
                logger.warning(
                    "[prepare_context] context too long (%d chars), truncating to %d",
                    len(context), MAX_CONTEXT_CHARS,
                )
                context = context[:MAX_CONTEXT_CHARS] + "\n\n[... context truncated ...]"
            messages.append({
                "role": "user",
                "content": (
                    [
                        {"type": "text", "text": ANSWER_WITH_ENHANCED_CONTEXT.format(
                            query=resolved_query, context=context, tool_result=tool_result_text
                        )},
                        {"type": "image_url", "image_url": {"url": image_data}},
                    ]
                    if image_data else
                    ANSWER_WITH_ENHANCED_CONTEXT.format(
                        query=resolved_query, context=context, tool_result=tool_result_text
                    )
                ),
            })
        elif docs:
            context = "\n\n".join(
                "[" + str(i + 1) + "] " + d["content"] for i, d in enumerate(docs)
            )
            messages.append({
                "role": "user",
                "content": (
                    [
                        {"type": "text", "text": ANSWER_WITH_CONTEXT.format(
                            query=resolved_query, context=context, tool_result=tool_result_text
                        )},
                        {"type": "image_url", "image_url": {"url": image_data}},
                    ]
                    if image_data else
                    ANSWER_WITH_CONTEXT.format(
                        query=resolved_query, context=context, tool_result=tool_result_text
                    )
                ),
            })
        else:
            messages.append({
                "role": "user",
                "content": (
                    [
                        {"type": "text", "text": ANSWER_NO_CONTEXT.format(
                            query=resolved_query, tool_result=tool_result_text
                        )},
                        {"type": "image_url", "image_url": {"url": image_data}},
                    ]
                    if image_data else
                    ANSWER_NO_CONTEXT.format(query=resolved_query, tool_result=tool_result_text)
                ),
            })

        return {
            "messages": messages,
            "sources": sources,
            "intent": intent,
            "tool_result": state.get("tool_result"),
            "resolved_query": resolved_query,
        }


_service: Optional[AgentService] = None


def get_agent_service() -> AgentService:
    global _service
    if _service is None:
        _service = AgentService()
    return _service
