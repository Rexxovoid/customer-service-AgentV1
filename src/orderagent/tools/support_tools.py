import json
import re
import sqlite3
import time
from uuid import NAMESPACE_URL, uuid5

from langchain.tools import ToolRuntime, tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.types import Command

from orderagent.diagnostics import emit_diagnostic
from orderagent.integrations.handoff import HandoffGateway, HandoffRequest, HandoffResponse
from orderagent.integrations.ragflow import RAG_ERROR_MESSAGES, rag_error_code
from orderagent.schemas.order_schema import ToolContext, ToolResult
from orderagent.schemas.support_schema import HandoffQuery, SupportQuery
from orderagent.tools.issue_event_policy import save_resolution_before_end
from orderagent.tools.session_policy import (
    AUTO_HANDOFF_FROM,
    HANDOFF_SUGGESTION,
    SUGGEST_HANDOFF_FROM,
    advance_question,
    reset_consultation,
)


def transfer_support(state, context, thread_id, reason, gateway, *, topic="quality") -> dict:
    """按主题和问题复用交接结果，不写订单状态，不静默重试失败交接。"""
    prefix = "return" if topic == "return" else "support"
    scope = state.get(f"{prefix}_problem_key") or state.get(f"{prefix}_order_id", "")
    key = f"{topic}:{scope}"
    history = dict(state.get("support_handoff_history", {}))
    result = history.get(key)
    if result is None:
        user_id = context.user_id if isinstance(context, ToolContext) else ""
        epoch = state.get("consultation_id", "initial")
        request_id = (
            "HANDOFF-" + uuid5(NAMESPACE_URL, f"{thread_id}:{user_id}:{epoch}:{key}").hex[:16]
        )
        response = HandoffResponse(request_id=request_id, status="error", simulated=True)
        if isinstance(context, ToolContext) and thread_id:
            try:
                response = HandoffResponse.model_validate(
                    gateway.transfer(
                        HandoffRequest(
                            request_id=request_id,
                            user_id=user_id,
                            issue=state.get("support_issue") or reason,
                            reason=reason,
                            attempted_solution=state.get("support_advice", {})
                            if topic == "quality"
                            else {},
                        )
                    )
                )
                if response.request_id != request_id:
                    raise ValueError("交接身份不匹配")
            except Exception:
                response = HandoffResponse(request_id=request_id, status="error", simulated=False)
        connected = response.status == "connected" and bool(response.agent_id)
        if not connected:
            response = response.model_copy(update={"status": "error", "agent_id": None})
        label = "【模拟客服】" if response.simulated else ""
        message = (
            f"{label}对接人工客服成功，由工号{response.agent_id}为你服务。"
            if connected
            else f"{label}转人工错误，请稍后重试或联系平台客服。"
        )
        # 只展示固定的用户提示，不回显供应商报错、内部代码或模型填写的原因。
        code = state.get("return_error_code" if topic == "return" else "support_error_code")
        if code in {"RAG_AUTH_ERROR", "RAG_SELECTION_AUTH_ERROR"}:
            message = "客服系统暂时无法访问售后资料，您无需修改商城账号。" + message
        elif code in {"RAG_RETRIEVAL_TIMEOUT", "RAG_SELECTION_TIMEOUT", "RAG_CONNECTION_ERROR"}:
            message = "售后资料查询暂时没有响应。" + message
        elif code in {"KNOWLEDGE_NO_RULE", "RAG_NO_CANDIDATES", "RAG_NO_APPLICABLE_RULE"}:
            message = "暂时没有找到适合您当前情况的处理方案。" + message
        elif code in RAG_ERROR_MESSAGES:
            message = "暂时无法核实可靠的售后处理依据。" + message
        result = {**response.model_dump(mode="json"), "message": message, "reason": reason}
        result["code"] = code or None
        if not isinstance(context, ToolContext) or not thread_id:
            result["message"] = "【模拟客服】转人工错误：缺少可信用户身份或会话标识。"
        history[key] = result
    return {
        "support_phase": "transferred" if result["status"] == "connected" else "transfer_failed",
        "support_handoff": result,
        "support_handoff_topic": topic,
        "support_handoff_history": history,
    }


def quality_question(fields: list[str]) -> str:
    """一次只展示一个必要问题，完整缺项仍留在结构化结果供后续核对。"""
    text = next((s.strip() for s in fields if s.strip()), "")
    text = re.sub(r"^(?:还需要确认|请确认|请问|需核对的条件)[：:，, ]*", "", text)
    text = re.split(r"[？?]", text, maxsplit=1)[0].strip(" ，,、。；;！!")
    if not text:
        return ""
    if text.startswith("设备型号、系统或连接环境；"):
        return "这款设备的具体型号是什么？"
    if " / " in text:
        return f"你用的是{text.replace(' / ', '或')}吗？"
    if text in {"系统", "使用系统", "操作系统", "设备系统"}:
        return "你用的设备是什么系统？"
    if text in {"型号", "品牌型号", "设备型号", "产品型号"}:
        return "这款设备的具体型号是什么？"
    if text in {"连接方式", "当前连接方式"}:
        return "你是怎么连接这台设备的？"
    return text + "？"


def support_reply(state) -> str:
    """展示当前主题的确定性回复，不混用其他问题的旧结果。"""
    if state.get("support_handoff"):
        return state["support_handoff"]["message"]
    if state.get("support_result"):
        return state["support_result"]["message"]
    advice = state["support_advice"]
    # 不将原始RAG摘录回退为用户答案；诊断证据保存在state与工具artifact。
    return advice.get("customer_reply") or (
        advice["answer"]
        if advice.get("data_origin") != "ragflow_retrieval"
        else "暂时无法整理可靠的排查方案，请联系人工客服。"
    )


def create_support_tools(
    repository, gateway: HandoffGateway, *, order_repository=None, issue_repository=None
) -> list[BaseTool]:
    """通过官方工具和Command实现咨询、交接与结束，不持久化质量登记。"""

    def command(runtime, update, result, *, allow_advice_write=True):
        """提交官方状态增量和对应的工具消息。"""
        name = next(
            c["name"]
            for c in runtime.state["messages"][-1].tool_calls
            if c["id"] == runtime.tool_call_id
        )
        # 统一记录实际已提供方案，避免只有网页入口保存、CLI和测评缺少同一事件。
        # 沿用已校验的本人会话关联；不由方案创建问题，不把建议当成已尝试。
        if (
            issue_repository is not None
            and result.ok
            and (result.data or {}).get("action") == "advice"
        ):
            started = time.perf_counter()
            memory_status = "not_linked"
            try:
                context = runtime.context
                conversation = getattr(context, "conversation_id", None)
                current = next(
                    (m for m in reversed(runtime.state["messages"]) if isinstance(m, HumanMessage)),
                    None,
                )
                selected = (
                    issue_repository.linked(context.user_id, conversation)
                    if conversation and allow_advice_write
                    else None
                )
                if selected and current and current.id:
                    issue_repository.append(
                        context.user_id,
                        selected,
                        "advice",
                        {
                            "text": result.data["answer"],
                            "customer_reply": result.data["message"],
                            "knowledge_id": result.data.get("id"),
                            "category": result.data.get("category"),
                        },
                        "tool_result",
                        f"advice:{conversation}:{current.id}",
                        conversation,
                        current.id,
                    )
                    memory_status = "saved"
            except Exception:
                memory_status = "write_failed"
            finally:
                emit_diagnostic(
                    "memory_diagnostic",
                    {
                        "operation": "provided_advice",
                        "status": memory_status,
                        "seconds": time.perf_counter() - started,
                    },
                    config=runtime.config,
                )
        visible_result = result
        if result.data and result.data.get("action") in {"advice", "clarification"}:
            visible_result = result.model_copy(
                update={
                    "data": {
                        k: result.data[k]
                        for k in ("action", "message", "request_count", "missing_information")
                        if k in result.data
                    }
                }
            )
        return Command(
            update={
                **update,
                "messages": [
                    ToolMessage(
                        content=visible_result.model_dump_json(),
                        artifact=result.model_dump(mode="json"),
                        tool_call_id=runtime.tool_call_id,
                        name=name,
                        status="success" if result.ok else "error",
                    )
                ],
            }
        )

    def handoff(runtime, state, reason, *, topic="quality"):
        """业务已确定交接条件后请求客服，保留原因供测评核查。"""
        update = transfer_support(
            state,
            runtime.context,
            runtime.config.get("configurable", {}).get("thread_id", ""),
            reason,
            gateway,
            topic=topic,
        )
        if topic == "return":
            update["return_stage"] = "handoff"
        return command(
            runtime,
            {**state, **update},
            ToolResult(
                ok=update["support_phase"] == "transferred",
                data={
                    "action": "handoff",
                    "topic": topic,
                    "code": state.get(
                        "return_error_code" if topic == "return" else "support_error_code"
                    )
                    or None,
                    **update["support_handoff"],
                },
            ),
        )

    @tool("query_quality_support")
    def query_quality_support(
        category: str,
        issue: str,
        runtime: ToolRuntime[ToolContext],
        environment: str = "",
        order_id: str = "",
        is_question: bool = True,
        new_issue: bool = False,
    ) -> Command:
        """查询耳机、鼠标、键盘故障规则，允许多次有依据排查，不登记订单售后。

        用户问“之前那个问题还有别的办法吗”仍是继续求解：从当前上下文或记忆读取症状、环境及
        已给方案后调用本工具，不以列出问题档案代替处理，不重复询问是否需要排查。
        只有曾提供方案不代表用户试过；已明确无效步骤不要当作新方案，不能编造替代维修动作。

        category只能headphones/mice/keyboards；issue写具体症状；environment只填用户明确提供
        的型号、系统、连接方式，禁止猜测。订单号可选，可来自本会话用户原文、成功订单查询，
        或已读取且程序能复核的本人历史引用；历史只是候选，仍核验当前归属。
        多个候选先确认目标或读取明确关联的问题详情，不默认最近一笔；来源不足先核对，不编造来源。
        同一故障未解决时继续用本工具，不能仅因已给方案就人工；不能用商品工具找维修方案。
        首次问题及同问题继续求解is_question=true；只补信息或查询进度为false。
        独立新故障先单独用record_issue_memory登记本轮statement，未关联时不沿用旧故障方案。
        明确换成新的独立故障才令new_issue=true，不清楚先询问，禁止为规避次数伪造新问题。
        程序计数：第4、5次建议人工，第6次自动人工；补信息不增加次数。
        用户历史陈述冲突先请本人明确纠正；规则缺信息时只问缺项。
        无适用规则、规则冲突或异常立即人工，不凭常识编方案。
        用户只看整理后的步骤和必要提醒；原文、文档名、分块ID及内部流程仅供诊断，不向用户展示。
        明确要人工用handoff_to_human(request_human=true)；明确退货用handle_return。
        已解决或结束咨询用end_support_session。本工具单独调用；已无效的方案不重复推荐。
        """
        query = SupportQuery(
            category=category,
            issue=issue,
            environment=environment,
            order_id=order_id,
            is_question=is_question,
            new_issue=new_issue,
        )
        state = dict(runtime.state)
        # 保留最近原始表述供规则选择核对，不另起问题分析模型。
        query = query.model_copy(
            update={
                "original_statements": [
                    m.text for m in state["messages"] if isinstance(m, HumanMessage)
                ][-2:]
            }
        )
        binding = order_id or ("" if new_issue else state.get("support_order_id", ""))
        if binding and order_repository is not None:
            # 来源与归属分开：只认可真实工具消息，再回读当前用户数据库，不信模型自报来源。
            order_pattern = re.compile(
                r"(?<![A-Za-z0-9_-])" + re.escape(binding) + r"(?![A-Za-z0-9_-])"
            )
            source = (
                "current_user_message"
                if any(
                    isinstance(m, HumanMessage) and order_pattern.search(m.text)
                    for m in state["messages"]
                )
                else None
            )
            error_code = "ORDER_SOURCE_REQUIRED"
            calls = {
                call["id"]: call
                for message in state["messages"]
                if isinstance(message, AIMessage)
                for call in message.tool_calls
            }
            user = runtime.context.user_id if isinstance(runtime.context, ToolContext) else None
            if source is None and any(
                isinstance(m, ToolMessage)
                and m.name == "query_order"
                and m.status != "error"
                and calls.get(m.tool_call_id, {}).get("name") == "query_order"
                and calls[m.tool_call_id].get("args", {}).get("order_id") == binding
                and isinstance(m.artifact, dict)
                and m.artifact.get("ok") is True
                and (m.artifact.get("data") or {}).get("order_id") == binding
                for m in state["messages"]
            ):
                source = "order_query_result"
            for message in reversed(state["messages"]):
                if source or not user:
                    break
                if not isinstance(message, ToolMessage) or message.status == "error":
                    continue
                call = calls.get(message.tool_call_id, {})
                if call.get("name") != message.name:
                    continue
                if message.name == "recall_issue_memory" and issue_repository is not None:
                    try:
                        payload = json.loads(message.content)
                    except (TypeError, ValueError):
                        continue
                    if not isinstance(payload, dict) or payload.get("ok") is not True:
                        continue
                    data = payload.get("data") or {}
                    if not isinstance(data, dict):
                        continue
                    if data.get("id") and call.get("args", {}).get("issue_id") != data["id"]:
                        continue
                    candidates = data.get("issues", [])
                    orders = data.get("orders", [])
                    if len(candidates) > 1 or len(orders) > 1:
                        error_code = "ORDER_SOURCE_AMBIGUOUS"
                        break
                    try:
                        if any(row.get("order_id") == binding for row in orders) and any(
                            row.get("order_id") == binding
                            and row.get("source") == "owned_order_query"
                            for row in issue_repository.orders(user)
                        ):
                            source = "remembered_order"
                        for candidate in [data] if data.get("id") else candidates:
                            if source:
                                break
                            saved = issue_repository.get(user, candidate["id"])
                            visible_ids = (
                                {e["id"] for e in data.get("events", []) if isinstance(e, dict)}
                                if data.get("id")
                                else None
                            )
                            if visible_ids is None and (
                                candidate.get("title") != saved["title"]
                                or not order_pattern.search(saved["title"])
                            ):
                                continue
                            if any(
                                e["source"] == "user_statement"
                                and e.get("message_id")
                                and (visible_ids is None or e["id"] in visible_ids)
                                and order_pattern.search(e["payload"].get("quote", ""))
                                for e in saved["events"]
                            ):
                                source = "historical_user_reference"
                    except LookupError:
                        # 历史引用已失效或不属于当前用户，不能使用旧工具快照放行。
                        continue
                    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError):
                        error_code = "ORDER_SOURCE_UNAVAILABLE"
            if not user:
                error_code = "CONTEXT_REQUIRED"
            owned = order_repository.find_owned(binding, user) if source and user else None
            if source and user and owned is None:
                error_code = "ORDER_NOT_FOUND"
            emit_diagnostic(
                "order_source_diagnostic",
                {
                    "stage": "order_source_validation",
                    "source": source,
                    "error_code": None if owned is not None else error_code,
                    "ownership_verified": owned is not None,
                },
                config=runtime.config,
            )
            if owned is None:
                message = {
                    "ORDER_SOURCE_REQUIRED": "暂时无法确认订单来源，请提供订单号或核对之前的订单。",
                    "ORDER_SOURCE_AMBIGUOUS": "之前问过多个问题或订单，请先确认这次要查哪一笔。",
                    "ORDER_SOURCE_UNAVAILABLE": "暂时无法核对之前的订单记录，请提供订单号。",
                    "CONTEXT_REQUIRED": "登录状态暂时无法确认，请重新登录后查询。",
                }.get(error_code, "订单不存在或不属于当前用户。")
                return command(
                    runtime,
                    {},
                    ToolResult.failure(error_code, message),
                )
            prefix = {"headphones": "HP-P-", "mice": "MS-P-", "keyboards": "KB-P-"}[category]
            if not any(item.product_id.startswith(prefix) for item in owned.items):
                return command(
                    runtime,
                    {},
                    ToolResult.failure("ORDER_PRODUCT_MISMATCH", "订单与商品品类不符。"),
                )
        state.update(
            advance_question(
                state,
                "quality",
                f"{category}:{binding or '__unbound__'}",
                new_issue=new_issue,
                countable=is_question,
            )
        )
        state.update(
            support_order_id=binding,
            support_issue=issue,
            support_handoff={},
            support_result={},
        )
        allow_advice_write = True
        conversation = getattr(runtime.context, "conversation_id", None)
        if new_issue and issue_repository is not None and conversation:
            current = next(
                (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None
            )
            try:
                issue_repository.start_independent_issue(
                    runtime.context.user_id, conversation, current.id if current else None
                )
            except Exception:
                # 不能确定新问题的归属时继续业务，但不读取或写入上一个问题的方案。
                allow_advice_write = False
        key = state["support_problem_key"]
        if key != runtime.state.get("support_problem_key"):
            state["support_advice"] = {}
        snapshot = None
        if allow_advice_write and issue_repository is not None and conversation:
            try:
                selected = issue_repository.linked(runtime.context.user_id, conversation)
                if selected:
                    snapshot = issue_repository.get(runtime.context.user_id, selected)
            except Exception:
                snapshot = None
        if state.get("support_handoff_history", {}).get(f"quality:{key}"):
            return handoff(runtime, state, "当前问题已转人工，复用交接结果")
        if state["support_question_count"] >= AUTO_HANDOFF_FROM:
            return handoff(runtime, state, "同一质量问题第6次有效求解仍未解决，自动转人工")
        history = {k: list(v) for k, v in state.get("support_advice_history", {}).items()}
        if snapshot and snapshot.get("conflicts"):
            fields = list(snapshot["conflicts"])
            message = (
                "你前后提到的"
                + "、".join(fields)
                + "不一致，请说明这次的情况。如果前面说错了，请明确指出要更正的内容。"
            )
            result = {
                "action": "clarification",
                "message": message,
                "missing_information": fields,
                "request_count": state["support_question_count"],
            }
            state.update(
                support_phase="awaiting_information",
                support_result=result,
                support_advice={},
                support_error_code="ISSUE_FACT_CONFLICT",
            )
            return command(runtime, state, ToolResult(ok=True, data=result))
        historical = getattr(runtime.context, "historical_attempts", ())
        if new_issue:
            historical = ()
        if issue_repository is not None and conversation:
            historical = tuple(
                item["text"]
                for item in (snapshot or {}).get("provided_solutions", [])
                if item.get("text")
            )
        attempts = list(dict.fromkeys([*historical, *history.get(key, [])]))
        query = query.model_copy(update={"attempted_solutions": attempts})
        state["support_error_code"] = ""
        try:
            knowledge = repository.find(query)
        except Exception as exc:
            code = rag_error_code(exc)
            state["support_error_code"] = code
            reason = RAG_ERROR_MESSAGES.get(code, "知识服务异常，无法核实适用规则")
            return handoff(runtime, state, f"{code}：{reason}")
        if knowledge is None:
            state["support_error_code"] = "KNOWLEDGE_NO_RULE"
            return handoff(runtime, state, "未查询到适用的故障知识")
        handling = knowledge.source.get("handling", "basic_troubleshooting")
        if handling not in {"basic_troubleshooting", "clarify"}:
            return handoff(runtime, state, "规则冲突或知识不支持自动排查")
        advice = knowledge.model_dump(mode="json")
        if handling == "clarify":
            message = quality_question(knowledge.missing_information)
            if not message:
                return handoff(runtime, state, "相关规则缺少可核实的澄清条件")
            phase = "awaiting_information"
        elif knowledge.answer in attempts:
            message = "刚才的办法先不用重复试了。"
            if state["support_question_count"] < SUGGEST_HANDOFF_FROM:
                message += "需要我帮你转人工继续看看吗？"
            phase = "awaiting_information"
        else:
            message = knowledge.customer_reply.strip()
            if not message:
                if knowledge.data_origin == "ragflow_retrieval":
                    state["support_error_code"] = "RAG_REPLY_INVALID"
                    return handoff(runtime, state, "知识缺少可可靠展示的用户排查方案")
                # 本地摘要已有可直接使用的条件/安全步骤，不额外调用模型。
                message = knowledge.answer
            history[key] = [*attempts, knowledge.answer]
            phase = "advised"
        if SUGGEST_HANDOFF_FROM <= state["support_question_count"] < AUTO_HANDOFF_FROM:
            message += HANDOFF_SUGGESTION
        result = {
            "action": "advice" if phase == "advised" else "clarification",
            "message": message,
            "request_count": state["support_question_count"],
            **advice,
        }
        state.update(
            support_advice=advice,
            support_advice_history=history,
            support_phase=phase,
            support_result=result,
        )
        return command(
            runtime, state, ToolResult(ok=True, data=result), allow_advice_write=allow_advice_write
        )

    @tool("handoff_to_human")
    def handoff_to_human(
        reason: str,
        runtime: ToolRuntime[ToolContext],
        topic: str = "auto",
        request_human: bool = False,
    ) -> Command:
        """用户明确要求人工时立即交接，或复用当前问题已触发的交接。

        reason概括真实交接原因；topic为quality/return/auto，auto优先当前活动主题。
        明确要求人工或同意先前建议才request_human=true；未解决、坚持退货不等于同意。
        第6次阈值与无规则交接由质量/退货工具核实，不能仅填原因绕过业务工具。
        交接仅复用相同主题/问题；接口失败不说成功，不自动业务重试；单独调用、不执行退款。
        """
        args = HandoffQuery(reason=reason, topic=topic, request_human=request_human)
        state = dict(runtime.state)
        selected = (
            args.topic
            if args.topic != "auto"
            else state.get("active_support_topic")
            or ("return" if state.get("return_stage") else "quality")
        )
        count = state.get(
            "return_request_count" if selected == "return" else "support_question_count", 0
        )
        prefix = "return" if selected == "return" else "support"
        scope = state.get(f"{prefix}_problem_key") or state.get(f"{prefix}_order_id", "")
        key = f"{selected}:{scope}"
        if (
            not args.request_human
            and count < AUTO_HANDOFF_FROM
            and not state.get("support_handoff_history", {}).get(key)
        ):
            return command(
                runtime,
                {},
                ToolResult.failure(
                    "HANDOFF_NOT_READY",
                    "尚未满足人工条件，请调用质量/退货工具核实规则；未解决不等于请求人工。",
                ),
            )
        if selected == "return":
            state["support_issue"] = (
                f"退货订单={state.get('return_order_id', '')}；"
                f"原因={state.get('return_reason', '')}"
            )
        return handoff(runtime, state, args.reason, topic=selected)

    @tool("end_support_session")
    def end_support_session(runtime: ToolRuntime[ToolContext]) -> Command:
        """仅在用户明确表示已解决、结束咨询或不再需要帮助时结束当前咨询。

        引用、假设、否定的结束话术不能触发；单纯沉默、断网不能调用。
        清空问题计数、咨询上下文和待确认引导，绝不删除退货台账、不标记退款完成、不撤销平台申请。
        明确解决短句由程序先尝试保存当前唯一问题的解决事件；普通结束不标记解决，记忆失败不阻断结束。
        """
        memory = save_resolution_before_end(
            issue_repository, runtime.context, runtime.state["messages"], config=runtime.config
        )
        message = "本次咨询已结束。如果还有新问题，可以开启新的咨询。已有退货申请不会因此取消。"
        if memory["memory_status"] == "write_failed":
            message += "部分历史记录暂未保存。"
        return command(
            runtime,
            reset_consultation(),
            ToolResult(
                ok=True,
                data={
                    "action": "session_ended",
                    "message": message,
                    "memory_status": memory["memory_status"],
                    "memory_code": memory.get("code"),
                },
            ),
        )

    return [query_quality_support, handoff_to_human, end_support_session]
