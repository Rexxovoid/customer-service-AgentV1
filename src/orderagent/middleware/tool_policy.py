import re
import time
from dataclasses import replace
from threading import Lock
from uuid import uuid4

from langchain.agents.middleware import AgentMiddleware, ModelResponse, hook_config
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.config import get_config
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict

from orderagent.diagnostics import emit_diagnostic
from orderagent.repositories.issue_repository import issue_facts
from orderagent.schemas.order_schema import OrderQuery, ToolContext, ToolResult
from orderagent.schemas.product_schema import PresalesRecommendQuery, ProductQuery
from orderagent.schemas.return_schema import ReturnAgentState, ReturnQuery
from orderagent.schemas.support_schema import HandoffQuery, SupportQuery
from orderagent.support_symptoms import (
    CANCEL_RETURN_PHRASES,
    END_CONSULTATION_PHRASES,
    EXPLICIT_HANDOFF_SHORT_PHRASES,
    UNRESOLVED_QUALITY_SHORT_PHRASES,
    extract_explicit_environment,
    has_safety_risk_term,
    match_clarification_answer,
    match_environment_supplement,
    match_explicit_handoff_request,
    match_followup_safety_risk,
    match_single_category_quality,
    match_troubleshooting_feedback,
)
from orderagent.tools.issue_event_policy import (
    RESOLUTION_PHRASES,
    save_resolution_before_end,
    validate_issue_event,
)
from orderagent.tools.issue_tools import IssueMemoryQuery
from orderagent.tools.session_policy import (
    AUTO_HANDOFF_FROM,
    HANDOFF_SUGGESTION,
    SUGGEST_HANDOFF_FROM,
    advance_question,
    reset_consultation,
)
from orderagent.tools.support_tools import displayed_advice_text, support_reply, transfer_support
from orderagent.tools.tool_execution_policy import (
    evaluate_batch,
    refresh_dependencies,
    tool_call_key,
    tool_payload,
)


class EndSessionQuery(BaseModel):
    """结束会话无业务输入，不允许模型携带订单状态或退款参数。"""

    model_config = ConfigDict(extra="forbid")


# 明确售前导购/选品意图守卫：避免含特性词的购前问句被售后快路由误拦截，同时放行真实故障。
_PRESALES_SHOPPING_RE = re.compile(
    r"想买|要买|打算买|准备买|求买|推荐|(?:想|要|打算|准备|求)入手|"
    r"(?:想|要|打算|准备)换一?[个款把副只]|"
    r"(?<!上次)(?<!之前)(?<!昨天)(?<!前天)(?<![刚新已曾])买(?![了的过回])一?[个款把副只]|"
    r"(?:^|[，,。！？!?;；\s]|想|要|打算|准备|求)入(?![了的过回])一?[个款把副只]|"
    r"(?:帮我|给我|帮忙)?找一?[个款把副只]|"
    r"(?:想|要|打算|准备)看(?:看|一下|下)?|"
    r"^看看(?!我|这|那).{0,12}(?:耳机|耳麦|耳塞|鼠标|键盘)|"
    r"帮我挑|帮我选|给我选|挑一?[个款把副只]|选一?[款把副只]|挑选|选购|导购|种草|安利|求推|性价比|预算|"
    r"(?:块|元)钱?(?:以内|以下|左右|上下|之内|出头|封顶|档)|"
    r"(?:美元|美金|刀|usd)\s*(?:以内|以下|左右|上下|之内|出头|封顶)|"
    r"买哪[个款把副只]|哪款.{0,6}(?:好|合适|适合|值得)|"
    r"(?:有没有|求).{0,10}(?:适合|好用|推荐|值得|性价比|"
    r"(?:带|支持|有)?(?:降噪|麦克风|麦|背光|rgb|静音|无线|蓝牙|机械|防水|长续航))",
    re.I,
)


def _is_presales_shopping_intent(text: str) -> bool:
    """保守识别购前选品意图，让含特性词的售前咨询回退主模型走 recommend_products。"""
    src = (text or "").strip()
    return bool(src and _PRESALES_SHOPPING_RE.search(src))


class BusinessToolPolicyMiddleware(AgentMiddleware):
    """复用官方生命周期做工具边界校验与确定性结果展示，不登记质量咨询。"""

    state_schema = ReturnAgentState
    argument_schemas = {
        "recall_issue_memory": IssueMemoryQuery,
        "record_issue_memory": IssueMemoryQuery,
        "query_order": OrderQuery,
        "query_products": ProductQuery,
        "recommend_products": PresalesRecommendQuery,
        "query_quality_support": SupportQuery,
        "handoff_to_human": HandoffQuery,
        "handle_return": ReturnQuery,
        "end_support_session": EndSessionQuery,
    }

    def __init__(
        self,
        handoff_gateway,
        order_repository=None,
        after_sales=None,
        issue_repository=None,
        *,
        deterministic_quality_routing: bool = False,
    ):
        self.handoff_gateway = handoff_gateway
        self.order_repository = order_repository
        self.after_sales = after_sales
        self.issue_repository = issue_repository
        self.deterministic_quality_routing = deterministic_quality_routing
        self._safety_fast_handoff_calls: dict[str, tuple[str, str]] = {}
        self._safety_calls_lock = Lock()

    def _register_safety_fast_handoff_call(self, call_id: str, thread_id: str, user_id: str):
        """登记多轮安全确定性路由签发的一次性工具调用令牌，限制容量防内存增长。"""
        with self._safety_calls_lock:
            if len(self._safety_fast_handoff_calls) >= 1024:
                oldest = next(iter(self._safety_fast_handoff_calls))
                self._safety_fast_handoff_calls.pop(oldest, None)
            self._safety_fast_handoff_calls[call_id] = (thread_id, user_id)

    def _consume_safety_fast_handoff_call(
        self, call_id: str, thread_id: str, user_id: str
    ) -> bool:
        """一次性核销并校验令牌归属，仅当前线程与同用户的受控调用可获得快速安全通道。"""
        with self._safety_calls_lock:
            expected = self._safety_fast_handoff_calls.pop(call_id, None)
        return bool(expected and thread_id and user_id and expected == (thread_id, user_id))

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        """展示工具回复；完整结束短句清零，完整人工请求交接，其余语义交给模型工具。"""
        last = state["messages"][-1]
        execution = refresh_dependencies(
            state, runtime.context, get_config().get("configurable", {}).get("thread_id", "")
        )
        if isinstance(last, ToolMessage) and last.artifact and last.name != "recommend_products":
            data = last.artifact.get("data") or {}
            if data.get("action") in {
                "return_result",
                "advice",
                "clarification",
                "handoff",
                "session_ended",
            }:
                message = data.get("message") or support_reply(state)
                return {
                    "messages": [AIMessage(content=message)],
                    "jump_to": "end",
                    "tool_execution": {} if data.get("action") == "session_ended" else execution,
                }
        if not isinstance(last, HumanMessage):
            return {"tool_execution": execution}
        text = last.text.strip().rstrip("。！？.!?")
        if (
            (text in RESOLUTION_PHRASES or text in END_CONSULTATION_PHRASES)
            and "?" not in last.text
            and "？" not in last.text
        ):
            memory = save_resolution_before_end(
                self.issue_repository, runtime.context, state["messages"], config=get_config()
            )
            message = "本次咨询已结束。如果还有新问题，可以开启新的咨询。已有退货申请不会因此取消。"
            if memory["memory_status"] == "write_failed":
                message += "部分历史记录暂未保存。"
            return {
                **reset_consultation(),
                "messages": [AIMessage(content=message)],
                "jump_to": "end",
            }
        if text in CANCEL_RETURN_PHRASES:
            order_id = state.get("return_order_id")
            if order_id and runtime.context and self.order_repository and self.after_sales:
                if self.order_repository.find_owned(order_id, runtime.context.user_id):
                    self.after_sales.record(
                        runtime.context.user_id, order_id, "退货引导已取消", str(last.id)
                    )
            return {
                **reset_consultation(),
                "messages": [
                    AIMessage(
                        content="已结束本次退货引导。这不会撤销已有的平台或模拟申请，如需撤销，请通过对应申请入口处理。"
                    )
                ],
                "jump_to": "end",
            }
        if (
            state.get("active_support_topic") == "quality"
            and state.get("support_question_scope")
            and text in UNRESOLVED_QUALITY_SHORT_PHRASES
        ):
            cached = state.get("support_handoff_history", {}).get(
                f"quality:{state.get('support_problem_key', '')}"
            )
            if cached:
                return {
                    "messages": [AIMessage(content=cached["message"])],
                    "jump_to": "end",
                    "tool_execution": execution,
                }
            progress = advance_question(state, "quality", state["support_question_scope"])
            combined = {**state, **progress}
            if progress["support_question_count"] >= AUTO_HANDOFF_FROM:
                update = transfer_support(
                    combined,
                    runtime.context,
                    get_config().get("configurable", {}).get("thread_id", ""),
                    "同一质量问题第6次明确未解决反馈，自动转人工",
                    self.handoff_gateway,
                )
                return {
                    "tool_execution": execution,
                    **progress,
                    **update,
                    "messages": [AIMessage(content=update["support_handoff"]["message"])],
                    "jump_to": "end",
                }
            # 先记次数再交模型处理；后续工具通过同一消息ID去重，直接补问也不会漏数。
            return {**progress, "tool_execution": execution}
        if text not in EXPLICIT_HANDOFF_SHORT_PHRASES:
            return {"tool_execution": execution}
        topic = state.get("active_support_topic") or (
            "return" if state.get("return_stage") else "quality"
        )
        issue = (
            f"退货订单={state.get('return_order_id', '')}；原因={state.get('return_reason', '')}"
            if topic == "return"
            else state.get("support_issue") or last.text
        )
        update = transfer_support(
            {**state, "support_issue": issue},
            runtime.context,
            get_config().get("configurable", {}).get("thread_id", ""),
            "用户明确要求人工",
            self.handoff_gateway,
            topic=topic,
        )
        if topic == "return":
            update["return_stage"] = "handoff"
        return {
            "tool_execution": execution,
            **update,
            "messages": [AIMessage(content=update["support_handoff"]["message"])],
            "jump_to": "end",
        }

    def after_model(self, state, runtime):
        """模型直接补问而无工具时，仍补齐已计数第4—5次的人工建议。"""
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and not last.tool_calls and not last.text.strip():
            finish = last.response_metadata.get("finish_reason")
            code = "MODEL_OUTPUT_TRUNCATED" if finish == "length" else "MODEL_EMPTY_RESPONSE"
            emit_diagnostic(
                "model_output_diagnostic",
                {
                    "stage": "model_response_invalid",
                    "error_code": code,
                    "finish_reason": finish,
                    "usage": last.usage_metadata,
                },
            )
            # 不能把空白当成功回复，不自动重跑模型或补造未执行的记忆。
            raise RuntimeError(code)
        if isinstance(last, AIMessage) and last.tool_calls:
            started = time.perf_counter()
            decision = evaluate_batch(
                state,
                runtime.context,
                get_config().get("configurable", {}).get("thread_id", ""),
                self.argument_schemas,
            )
            emit_diagnostic(
                "tool_execution_diagnostic",
                {
                    "stage": "batch_preflight",
                    "policy_version": decision["policy_version"],
                    "scope_id": decision["scope_id"],
                    "batch_id": decision["batch_id"],
                    "tool_names": decision["tool_names"],
                    "allowed": decision["allowed"],
                    "errors": [
                        {"call_id": key, "code": error["code"], "fields": error.get("fields")}
                        for key, error in decision["errors"].items()
                    ],
                    "next_tools": decision["next_tools"],
                    "dependency_stage": decision["stage"],
                    "history_status": decision["history_status"],
                    "memory_status": decision["memory_status"],
                    "memory_saved": decision["memory_saved"],
                    "policy_seconds": time.perf_counter() - started,
                },
            )
            return {"tool_execution": decision}
        latest = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
        topic = state.get("active_support_topic")
        count = state.get(
            "support_question_count" if topic == "quality" else "return_request_count", 0
        )
        counted = bool(
            latest and state.get("question_processed_messages", {}).get(latest.id) == topic
        )
        if (
            isinstance(last, AIMessage)
            and not last.tool_calls
            and counted
            and SUGGEST_HANDOFF_FROM <= count < AUTO_HANDOFF_FROM
            and "建议转人工" not in last.text
        ):
            return {
                "messages": [last.model_copy(update={"content": last.text + HANDOFF_SUGGESTION})]
            }
        return None

    def _has_linked_issue(self, context, user_id: str) -> bool | None:
        conversation_id = getattr(context, "conversation_id", None)
        if not conversation_id or self.issue_repository is None:
            return False
        try:
            return bool(self.issue_repository.linked(user_id, conversation_id))
        except Exception:
            return None

    def _linked_single_snapshot(
        self, context, user_id: str, incoming_text: str
    ) -> tuple[str, dict] | None:
        """核验本人会话唯一关联问题且无既有或新增事实冲突，跨用户或异常返回 None。"""
        conversation_id = getattr(context, "conversation_id", None)
        if (
            not conversation_id
            or self.issue_repository is None
            or not isinstance(context, ToolContext)
        ):
            return None
        try:
            linked_id = self.issue_repository.linked(user_id, conversation_id)
            if not linked_id:
                return None
            with self.issue_repository.connect() as db:
                if self.issue_repository.has_multiple_issues(db, user_id, conversation_id):
                    return None
            snapshot = self.issue_repository.get(user_id, linked_id)
        except Exception:
            return None
        if snapshot.get("conflicts"):
            return None
        prospective = [
            *snapshot.get("events", ()),
            {
                "kind": "supplement",
                "payload": {"text": incoming_text, "quote": incoming_text},
            },
        ]
        if issue_facts(prospective)["conflicts"]:
            return None
        return linked_id, snapshot

    @staticmethod
    def _active_quality_context(state) -> tuple[str, str] | None:
        if (
            state.get("active_support_topic") != "quality"
            or state.get("return_stage")
            or state.get("return_has_request")
            or state.get("support_handoff")
            or state.get("support_question_count", 0) >= AUTO_HANDOFF_FROM
        ):
            return None
        problem_key = state.get("support_problem_key", "")
        if state.get("support_handoff_history", {}).get(f"quality:{problem_key}"):
            return None
        category = (state.get("support_question_scope") or "").split(":", 1)[0]
        issue_text = (state.get("support_issue") or "").strip()
        if category not in {"headphones", "mice", "keyboards"} or not issue_text:
            return None
        return category, issue_text

    @staticmethod
    def _is_correction_or_reopen(raw_text: str, text: str, snapshot: dict) -> bool:
        return (
            validate_issue_event(raw_text, text, "correction", "correction", snapshot)[
                "validated_event_type"
            ]
            == "correction"
            or validate_issue_event(raw_text, text, "reopen", "recurrence", snapshot)[
                "validated_event_type"
            ]
            == "reopen"
        )

    @staticmethod
    def _match_clarify_environment(
        state, text: str, active: tuple[str, str], *, require_clarification_action: bool
    ) -> str | None:
        active_category, active_issue = active
        support_result = state.get("support_result") or {}
        if state.get("support_phase") == "awaiting_information" and (
            not require_clarification_action or support_result.get("action") == "clarification"
        ):
            clarify_hints = [
                *(support_result.get("missing_information") or ()),
                str(support_result.get("message") or ""),
            ]
            return match_clarification_answer(
                text,
                active_category,
                missing_slot=str(support_result.get("missing_slot") or ""),
                missing_information=clarify_hints,
            )
        if state.get("support_phase") == "advised":
            problem_key = state.get("support_problem_key", "")
            known_env = " ".join(
                part
                for part in (
                    active_issue,
                    (state.get("support_environment_history") or {}).get(problem_key, ""),
                )
                if part
            )
            return match_environment_supplement(text, active_category, known_env=known_env)
        return None

    def _validate_deterministic_memory_return(
        self, messages, last, tool_set
    ) -> tuple[str, str] | None:
        if not (
            self.issue_repository is not None
            and "query_quality_support" in tool_set
            and isinstance(last, ToolMessage)
            and last.name == "record_issue_memory"
            and len(messages) >= 3
        ):
            return None
        prev = messages[-2]
        if not (
            isinstance(prev, AIMessage)
            and prev.name
            in {
                "deterministic_quality_memory",
                "deterministic_quality_clarify_memory",
                "deterministic_quality_feedback_memory",
                "deterministic_quality_safety_memory",
            }
            and prev.tool_calls
            and prev.tool_calls[0]["id"] == last.tool_call_id
        ):
            return None
        payload = tool_payload(last)
        if (
            payload.get("memory_status") not in {"saved", "already_saved", "write_failed"}
            or payload.get("conflicts")
            or payload.get("needs_clarification")
        ):
            return None
        current = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        if current is None:
            return None
        return prev.name, current.text.strip()

    def _build_quality_query_response(
        self, query_args: dict, ai_name: str, thread_id: str, user_id: str
    ) -> ModelResponse:
        call_id = f"qry-{uuid4().hex}"
        if ai_name == "deterministic_quality_safety_query":
            self._register_safety_fast_handoff_call(call_id, thread_id, user_id)
        return ModelResponse(
            result=[
                AIMessage(
                    content="",
                    id=f"dqq-{uuid4().hex}",
                    name=ai_name,
                    tool_calls=[
                        {
                            "name": "query_quality_support",
                            "args": query_args,
                            "id": call_id,
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )

    def _deterministic_first_turn(
        self,
        state,
        context,
        user_id: str,
        thread_id: str,
        *,
        text: str,
        raw_text: str = "",
        next_tools=(),
        tool_set=(),
        prev_name: str | None = None,
    ) -> ModelResponse | None:
        """首轮确定性通道：极明确主动人工直达，或首轮单品类质量问句先记记忆再查方案。"""
        if prev_name is not None:
            matched = match_single_category_quality(text)
            if matched is None:
                return None
            category, environment = matched
            query_args = {
                "category": category,
                "issue": text,
                "environment": environment,
                "is_question": True,
                "new_issue": False,
            }
            return self._build_quality_query_response(
                query_args, "deterministic_quality_query", thread_id, user_id
            )
        if (
            next_tools
            or state.get("active_support_topic")
            or state.get("return_stage")
            or state.get("return_has_request")
            or state.get("support_question_count", 0)
            or state.get("support_advice")
            or state.get("support_handoff")
            or getattr(context, "issue_id", None)
        ):
            return None
        if (
            "handoff_to_human" in tool_set
            and isinstance(context, ToolContext)
            and thread_id
            and match_explicit_handoff_request(text)
        ):
            if self._has_linked_issue(context, user_id) is not False:
                return None
            return ModelResponse(
                result=[
                    AIMessage(
                        content="",
                        id=f"dqh-{uuid4().hex}",
                        name="deterministic_explicit_handoff",
                        tool_calls=[
                            {
                                "name": "handoff_to_human",
                                "args": {
                                    "reason": "用户明确要求人工",
                                    "topic": "quality",
                                    "request_human": True,
                                },
                                "id": f"hnd-{uuid4().hex}",
                                "type": "tool_call",
                            }
                        ],
                    )
                ]
            )
        if self.issue_repository is None or "record_issue_memory" not in tool_set:
            return None
        if match_single_category_quality(text) is None:
            return None
        if validate_issue_event(raw_text, text, "statement", "new", None)["validation_code"]:
            return None
        if self._has_linked_issue(context, user_id) is not False:
            return None
        return ModelResponse(
            result=[
                AIMessage(
                    content="",
                    id=f"dqm-{uuid4().hex}",
                    name="deterministic_quality_memory",
                    tool_calls=[
                        {
                            "name": "record_issue_memory",
                            "args": {
                                "text": text,
                                "quote": text,
                                "event_type": "statement",
                                "relation": "new",
                            },
                            "id": f"mem-{uuid4().hex}",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )

    def _deterministic_clarify_turn(
        self,
        state,
        context,
        user_id: str,
        thread_id: str,
        *,
        text: str,
        active: tuple[str, str],
        raw_text: str = "",
        memory_only_next: bool = False,
        prev_name: str | None = None,
    ) -> ModelResponse | None:
        """多轮补答确定性通道：明确补答缺项或 advised 状态补充明确环境条件。"""
        active_category, active_issue = active
        if prev_name is not None:
            environment = self._match_clarify_environment(
                state, text, active, require_clarification_action=False
            )
            if environment is None:
                return None
            query_args = {
                "category": active_category,
                "issue": active_issue,
                "environment": environment,
                "is_question": False,
                "new_issue": False,
            }
            order_id = state.get("support_order_id", "")
            if order_id:
                query_args["order_id"] = order_id
            return self._build_quality_query_response(
                query_args, "deterministic_quality_clarify_query", thread_id, user_id
            )
        verified = self._linked_single_snapshot(context, user_id, text)
        if verified is None:
            return None
        linked_id, snapshot = verified
        if memory_only_next and self._is_correction_or_reopen(raw_text, text, snapshot):
            return None
        if validate_issue_event(raw_text, text, "supplement", "same", snapshot)["validation_code"]:
            return None
        return ModelResponse(
            result=[
                AIMessage(
                    content="",
                    id=f"dqc-{uuid4().hex}",
                    name="deterministic_quality_clarify_memory",
                    tool_calls=[
                        {
                            "name": "record_issue_memory",
                            "args": {
                                "issue_id": linked_id,
                                "text": text,
                                "quote": text,
                                "event_type": "supplement",
                                "relation": "same",
                                "association_quote": text,
                            },
                            "id": f"mem-{uuid4().hex}",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )

    def _deterministic_feedback_turn(
        self,
        state,
        context,
        user_id: str,
        thread_id: str,
        *,
        text: str,
        active: tuple[str, str],
        raw_text: str = "",
        memory_only_next: bool = False,
        prev_name: str | None = None,
    ) -> ModelResponse | None:
        """多轮步骤反馈确定性通道：已执行具体排查步骤仍未解决时先记记忆再查方案。"""
        active_category, active_issue = active
        if prev_name is not None:
            if not match_troubleshooting_feedback(text, active_category, active_issue):
                return None
            query_args = {
                "category": active_category,
                "issue": active_issue,
                "environment": extract_explicit_environment(text),
                "is_question": True,
                "new_issue": False,
            }
            order_id = state.get("support_order_id", "")
            if order_id:
                query_args["order_id"] = order_id
            return self._build_quality_query_response(
                query_args, "deterministic_quality_feedback_query", thread_id, user_id
            )
        verified = self._linked_single_snapshot(context, user_id, text)
        if verified is None:
            return None
        linked_id, snapshot = verified
        if memory_only_next and self._is_correction_or_reopen(raw_text, text, snapshot):
            return None
        if (
            validate_issue_event(raw_text, text, "feedback", "same", snapshot)["validation_code"]
            is None
        ):
            event_type = "feedback"
        elif (
            validate_issue_event(raw_text, text, "supplement", "same", snapshot)["validation_code"]
            is None
        ):
            event_type = "supplement"
        else:
            return None
        return ModelResponse(
            result=[
                AIMessage(
                    content="",
                    id=f"dqf-{uuid4().hex}",
                    name="deterministic_quality_feedback_memory",
                    tool_calls=[
                        {
                            "name": "record_issue_memory",
                            "args": {
                                "issue_id": linked_id,
                                "text": text,
                                "quote": text,
                                "event_type": event_type,
                                "relation": "same",
                                "association_quote": text,
                            },
                            "id": f"mem-{uuid4().hex}",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )

    def _deterministic_safety_turn(
        self,
        state,
        context,
        user_id: str,
        thread_id: str,
        *,
        text: str,
        active: tuple[str, str],
        raw_text: str = "",
        prev_name: str | None = None,
    ) -> ModelResponse | None:
        """多轮安全风险确定性通道：先走原记忆校验，再签发一次性令牌直达原质量工具。"""
        active_category, _ = active
        if prev_name is not None:
            if (
                not thread_id
                or state.get("support_phase") not in {"advised", "awaiting_information"}
                or not match_followup_safety_risk(text, active_category)
            ):
                return None
            query_args = {
                "category": active_category,
                "issue": text,
                "environment": extract_explicit_environment(text),
                "is_question": True,
                "new_issue": False,
            }
            order_id = state.get("support_order_id", "")
            if order_id:
                query_args["order_id"] = order_id
            return self._build_quality_query_response(
                query_args, "deterministic_quality_safety_query", thread_id, user_id
            )
        verified = self._linked_single_snapshot(context, user_id, text)
        if verified is None:
            return None
        linked_id, snapshot = verified
        if getattr(context, "issue_id", None) and context.issue_id != linked_id:
            return None
        if self._is_correction_or_reopen(raw_text, text, snapshot):
            return None
        if validate_issue_event(raw_text, text, "supplement", "same", snapshot)["validation_code"]:
            return None
        return ModelResponse(
            result=[
                AIMessage(
                    content="",
                    id=f"dqs-{uuid4().hex}",
                    name="deterministic_quality_safety_memory",
                    tool_calls=[
                        {
                            "name": "record_issue_memory",
                            "args": {
                                "issue_id": linked_id,
                                "text": text,
                                "quote": text,
                                "event_type": "supplement",
                                "relation": "same",
                                "association_quote": text,
                            },
                            "id": f"mem-{uuid4().hex}",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )

    def _deterministic_quality_response(
        self, state, context, thread_id, execution=None, allowed_tools=None
    ):
        """对首轮人工/质量问句及多轮补答、步骤反馈与安全风险发官方 ModelResponse 直达原工具。"""
        if not self.deterministic_quality_routing:
            return None
        user_id = getattr(context, "user_id", None)
        if not user_id:
            return None
        messages = state.get("messages") or []
        if not messages:
            return None
        last = messages[-1]
        if execution is None:
            execution = refresh_dependencies(state, context, thread_id)
        next_tools = execution.get("next_tools") or []
        memory_only_next = (
            next_tools == ["record_issue_memory"] and not execution.get("requirements")
        )
        if next_tools and not (isinstance(last, HumanMessage) and memory_only_next):
            return None
        tool_set = self.argument_schemas if allowed_tools is None else allowed_tools

        # 阶段 1：处理首轮直达人工/质量问句，或复用当前质量上下文的多轮补答/步骤反馈/安全风险。
        if isinstance(last, HumanMessage):
            if not last.id:
                return None
            text = last.text.strip()
            if _is_presales_shopping_intent(text) and not has_safety_risk_term(text):
                return None
            has_prior_human = any(isinstance(m, HumanMessage) for m in messages[:-1])
            if not has_prior_human:
                return self._deterministic_first_turn(
                    state,
                    context,
                    user_id,
                    thread_id,
                    text=text,
                    raw_text=last.text,
                    next_tools=next_tools,
                    tool_set=tool_set,
                )
            if (
                self.issue_repository is None
                or "record_issue_memory" not in tool_set
                or "query_quality_support" not in tool_set
            ):
                return None
            active = self._active_quality_context(state)
            if active is None:
                return None
            active_category, active_issue = active
            if (
                self._match_clarify_environment(
                    state, text, active, require_clarification_action=True
                )
                is not None
            ):
                return self._deterministic_clarify_turn(
                    state,
                    context,
                    user_id,
                    thread_id,
                    text=text,
                    active=active,
                    raw_text=last.text,
                    memory_only_next=memory_only_next,
                )
            last_advice = state.get("support_advice") or {}
            has_prior_advice = bool(displayed_advice_text(last_advice))
            if (
                has_prior_advice
                and state.get("support_phase") in {"advised", "awaiting_information"}
                and match_troubleshooting_feedback(text, active_category, active_issue)
            ):
                return self._deterministic_feedback_turn(
                    state,
                    context,
                    user_id,
                    thread_id,
                    text=text,
                    active=active,
                    raw_text=last.text,
                    memory_only_next=memory_only_next,
                )
            if (
                thread_id
                and state.get("support_phase") in {"advised", "awaiting_information"}
                and match_followup_safety_risk(text, active_category)
            ):
                return self._deterministic_safety_turn(
                    state,
                    context,
                    user_id,
                    thread_id,
                    text=text,
                    active=active,
                    raw_text=last.text,
                )
            return None

        # 阶段 2：紧接确定性记忆写入返回且无冲突/待澄清 -> 直接走原 query_quality_support。
        returned = self._validate_deterministic_memory_return(messages, last, tool_set)
        if returned is None:
            return None
        prev_name, text = returned
        if prev_name == "deterministic_quality_memory":
            return self._deterministic_first_turn(
                state, context, user_id, thread_id, text=text, prev_name=prev_name
            )
        active = self._active_quality_context(state)
        if active is None:
            return None
        if prev_name == "deterministic_quality_clarify_memory":
            return self._deterministic_clarify_turn(
                state, context, user_id, thread_id, text=text, active=active, prev_name=prev_name
            )
        if prev_name == "deterministic_quality_safety_memory":
            return self._deterministic_safety_turn(
                state, context, user_id, thread_id, text=text, active=active, prev_name=prev_name
            )
        return self._deterministic_feedback_turn(
            state, context, user_id, thread_id, text=text, active=active, prev_name=prev_name
        )

    def wrap_model_call(self, request, handler):
        """严格待确认指令用官方ModelResponse短路；其余调用白名单模型，工具仍经原节点。"""
        state = request.state
        last = state["messages"][-1]
        if isinstance(last, HumanMessage):
            # 仅确定性确认省去主模型；执行仍经官方tools节点和现有业务工具。
            confirmation = last.text.strip()
            if confirmation.endswith(("。", ".", "！", "!")):
                confirmation = confirmation[:-1]
            order_id = state.get("return_order_id", "")
            product_id = state.get("return_target_product_id", "")
            reason = state.get("return_reason", "")
            facts = state.get("return_reported_facts", {})
            valid_facts = isinstance(facts, dict) and all(
                isinstance(fact, dict)
                and isinstance(fact.get("value"), str)
                and fact.get("status") in {"explicit", "missing", "ambiguous", "conflict"}
                for fact in facts.values()
            )
            binding = {
                "order_id": order_id,
                "product_id": product_id,
                "reason": reason,
                "facts": {
                    key: {"value": fact["value"], "status": fact["status"]}
                    for key, fact in (facts.items() if valid_facts else [])
                },
            }
            if "revision" in state.get("return_confirmation_payload", {}):
                binding["revision"] = state.get("return_application_revision", 0)
            if (
                state.get("return_stage") == "awaiting_confirmation"
                and state.get("return_has_request")
                and not state.get("return_reason_update_pending")
                and not state.get("return_information_pending")
                and order_id
                and product_id
                and reason
                and valid_facts
                and state.get("return_confirmation_payload") == binding
                and confirmation == f"确认退货 {order_id}"
            ):
                return ModelResponse(
                    result=[
                        AIMessage(
                            content="",
                            name="deterministic_return_confirmation",
                            tool_calls=[
                                {
                                    "name": "handle_return",
                                    "args": {
                                        "order_id": order_id,
                                        "reason": reason,
                                        "target_product_id": product_id,
                                        "turn_kind": "confirm",
                                        "is_return_request": False,
                                    },
                                    "id": f"confirm-{uuid4().hex}",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    ]
                )
        thread_id = get_config().get("configurable", {}).get("thread_id", "")
        tools = [t for t in request.tools if getattr(t, "name", None) in self.argument_schemas]
        execution = refresh_dependencies(
            state,
            request.runtime.context,
            thread_id,
        )
        shortcut = self._deterministic_quality_response(
            state,
            request.runtime.context,
            thread_id,
            execution=execution,
            allowed_tools={t.name for t in tools},
        )
        if shortcut is not None:
            return shortcut
        if execution["next_tools"]:
            tools = [t for t in tools if t.name in execution["next_tools"]]
        return handler(request.override(tools=tools))

    def wrap_tool_call(self, request, handler):
        """仅执行整批预检允许的原调用，真实执行仍交官方handler，不重排或重放。"""
        decision = request.state.get("tool_execution", {})
        last = request.state["messages"][-1]
        thread_id = request.runtime.config.get("configurable", {}).get("thread_id", "")
        context = request.runtime.context
        user_id = context.user_id if isinstance(context, ToolContext) else ""
        fast_safety_authorized = self._consume_safety_fast_handoff_call(
            request.tool_call["id"], thread_id, user_id
        )
        if decision.get("batch_id") != last.id:
            decision = evaluate_batch(
                request.state,
                context,
                thread_id,
                self.argument_schemas,
            )
        error = decision["errors"].get(request.tool_call["id"])
        if decision["allowed"] and decision["call_keys"].get(
            request.tool_call["id"]
        ) != tool_call_key(request.tool_call):
            error = {
                "code": "TOOL_BATCH_STATE_CHANGED",
                "message": "调用与预检不一致，请重新核对当前状态。",
            }
        if error is None and decision["allowed"]:
            started = time.perf_counter()
            outcome = "exception"
            code, error_type, memory_status = None, None, None
            exec_request = request
            if (
                fast_safety_authorized
                and request.tool_call["name"] == "query_quality_support"
                and isinstance(context, ToolContext)
            ):
                fast_context = context.model_copy(update={"fast_safety_handoff": True})
                exec_request = replace(
                    request, runtime=replace(request.runtime, context=fast_context)
                )
            try:
                result = handler(exec_request)
                message = result
                if isinstance(result, Command):
                    message = next(
                        (
                            m
                            for m in (result.update or {}).get("messages", [])
                            if isinstance(m, ToolMessage)
                            and m.tool_call_id == request.tool_call["id"]
                        ),
                        None,
                    )
                payload = tool_payload(message) if isinstance(message, ToolMessage) else {}
                outcome = (
                    "success"
                    if payload.get("ok") is True
                    else ("business_error" if payload.get("ok") is False else "unknown")
                )
                code = (payload.get("error") or {}).get("code") or payload.get("code")
                memory_status = payload.get("memory_status")
                return result
            except Exception as exc:
                error_type = type(exc).__name__
                raise
            finally:
                emit_diagnostic(
                    "tool_execution_diagnostic",
                    {
                        "stage": "tool_execution",
                        "scope_id": decision["scope_id"],
                        "batch_id": decision["batch_id"],
                        "tool": request.tool_call["name"],
                        "call_id": request.tool_call["id"],
                        "executed": True,
                        "outcome": outcome,
                        "error_code": code,
                        "error_type": error_type,
                        "memory_status": memory_status,
                        "seconds": time.perf_counter() - started,
                    },
                    config=request.runtime.config,
                )
        error = error or {
            "code": "TOOL_BATCH_REJECTED",
            "message": "本批尚未执行，请按前置要求处理。",
        }
        result = ToolResult.failure(error["code"], error["message"])
        if error.get("fields"):
            result = result.model_copy(update={"data": {"validation_fields": error["fields"]}})
        emit_diagnostic(
            "tool_execution_diagnostic",
            {
                "stage": "tool_rejected",
                "scope_id": decision["scope_id"],
                "batch_id": decision["batch_id"],
                "tool": request.tool_call["name"],
                "call_id": request.tool_call["id"],
                "executed": False,
                "error_code": error["code"],
                "seconds": None,
            },
            config=request.runtime.config,
        )
        return ToolMessage(
            content=result.model_dump_json(),
            artifact=result.model_dump(mode="json"),
            tool_call_id=request.tool_call["id"],
            name=request.tool_call["name"],
            status="error",
        )
