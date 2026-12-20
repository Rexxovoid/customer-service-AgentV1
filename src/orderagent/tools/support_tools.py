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
from orderagent.repositories.issue_repository import issue_facts
from orderagent.repositories.support_repository import (
    extract_ordered_troubleshooting_actions,
    extract_tried_actions,
    extract_troubleshooting_actions,
    has_safety_risk_term,
    is_solution_attempted,
)
from orderagent.schemas.order_schema import ToolContext, ToolResult
from orderagent.schemas.support_schema import HandoffQuery, SupportQuery
from orderagent.support_symptoms import (
    adapt_experience_reply,
    extract_action_spans,
    has_explicit_model_code,
    has_known_connection,
    has_known_model,
    has_known_system,
    has_positive_term,
    is_known_single_side_audio,
    pick_low_risk_clarification,
    symptom_label,
)
from orderagent.tools.issue_event_policy import save_resolution_before_end
from orderagent.tools.session_policy import (
    AUTO_HANDOFF_FROM,
    HANDOFF_SUGGESTION,
    SUGGEST_HANDOFF_FROM,
    advance_question,
    reset_consultation,
)

SAFETY_HANDOFF_PREFIX = "请立即停止充电和使用，断开电源并不要拆机。"
NO_RULE_CLARIFY_REASON = "low_risk_no_applicable_rule_missing_context"
_NO_RULE_CLARIFY_MARKER = "__no_rule_clarified__"
OFFER_HANDOFF_AFTER_TRIED_REASON = "low_risk_post_advice_tried_no_applicable_rule"
_OFFER_HANDOFF_AFTER_TRIED_MARKER = "__offered_handoff_after_tried__"
POST_CLARIFY_MODEL_REASON = "补充条件后仍无适用规则；已核对但缺对应型号可验证步骤"
POST_CLARIFY_GENERAL_REASON = "补充条件后仍无适用规则；已核对但缺对应型号或条件可验证步骤"
ASK_LAST_ADVICE_RESULT = (
    "刚才给你的排查步骤你试过了吗？方便告诉我结果，"
    "如果都试过还是不行我可以帮你转人工处理。"
)
_ASK_LAST_RESULT_MARKER = "__asked_last_advice_result__"
_ACTION_LABELS: dict[str, str] = {
    "channel_balance": "检查左右声道平衡",
    "output_device": "核对系统默认输出设备",
    "battery_power": "确认电量或供电",
    "repair_bluetooth": "取消配对后重连蓝牙",
    "switch_device": "换另一台设备",
    "replug_usb": "重插或直连电脑 USB 口",
    "switch_usb_port": "更换其他 USB 接口",
    "clean_sensor": "清理底部传感器遮挡",
    "backlight_brightness": "调节背光亮度",
    "mute_input_mic": "检查静音与麦克风权限",
    "switch_app": "换个播放软件或页面",
    "anc_mode": "切换降噪/通透模式并检查佩戴",
    "charge_cable": "更换充电线或充电口",
}
_ALT_JOIN_RE = re.compile(r"^\s*(?:或者|或)\s*$")
_ALL_DONE_RE = re.compile(
    r"都试过|都试了|全试过|全试了|全做了|照着做了|照着做完|"
    r"按你说的试|按刚才的试|刚才那个试|刚才的都试|前面说的都试|步骤都试|方案无效"
)
_OUTCOME_REPORTED_RE = re.compile(
    r"都试过|都试了|全试过|全试了|全做了|试过了|试了没用|试了还是|试了都不行|"
    r"照着做了|照着做完|按你说的试|按刚才的试|刚才那个试|刚才的都试|前面说的都试|"
    r"步骤都试|方案无效|不管用|没用|无效"
)


def displayed_advice_text(last_advice: dict | None) -> str:
    """仅返回实际向用户展示过的排查建议正文，不读取澄清、重复拦截或未展示 RAG 原文。"""
    if not isinstance(last_advice, dict) or not last_advice:
        return ""
    handling = (last_advice.get("source") or {}).get("handling")
    if handling and handling != "basic_troubleshooting":
        return ""
    reply = (last_advice.get("customer_reply") or "").strip()
    if reply:
        return reply
    if last_advice.get("data_origin") == "ragflow_retrieval":
        return ""
    return (last_advice.get("answer") or "").strip()


def _last_advice_display_text(last_advice: dict) -> str:
    """兼容内部调用：仅从实际展示过的排查建议提取文本。"""
    return displayed_advice_text(last_advice)


def _unconfirmed_last_advice_actions(
    last_advice: dict, user_statements: tuple[str, ...] | list[str]
) -> tuple[str, ...]:
    """按原顺序挑出上次展示建议中尚未确认的具体步骤；“A或B”备选满足任一即不再追问。"""
    last_text = _last_advice_display_text(last_advice)
    spans = extract_action_spans(last_text)
    if not spans:
        return ()
    tried = extract_tried_actions(user_statements)
    groups: list[list[str]] = []
    prev_end: int | None = None
    for start, end, name in spans:
        if (
            groups
            and prev_end is not None
            and start >= prev_end
            and _ALT_JOIN_RE.match(last_text[prev_end:start])
        ):
            groups[-1].append(name)
        else:
            groups.append([name])
        prev_end = end
    remaining: list[str] = []
    for group in groups:
        if any(action in tried for action in group):
            continue
        remaining.extend(group)
    return tuple(remaining)


def _format_unconfirmed_steps_question(remaining_actions: tuple[str, ...]) -> tuple[str, list[str]]:
    """直接以自然单问点名尚未确认的具体关键步骤，去掉机械前缀；无标签时回退通用追问。"""
    labels = [_ACTION_LABELS[a] for a in remaining_actions if a in _ACTION_LABELS][:3]
    if not labels:
        return ASK_LAST_ADVICE_RESULT, ["上次建议排查步骤的执行结果"]
    if len(labels) == 1:
        msg = f"{labels[0]}试过了吗？方便告诉我结果，试过还是不行我可以帮你转人工。"
    else:
        steps_text = "、".join(labels)
        msg = (
            f"{steps_text}这几步试过了吗？"
            "方便告诉我结果，都试过还是不行我可以帮你转人工。"
        )
    return msg, labels


def _reported_last_advice_outcome(
    user_text: str, last_advice: dict, all_user_statements: tuple[str, ...] | list[str] = ()
) -> bool:
    """判断用户是否已明确反馈上次展示建议中关键步骤的执行结果，区分部分反馈与全部已试。"""
    text = (user_text or "").strip()
    if not text:
        return False
    if _ALL_DONE_RE.search(text):
        return True
    last_text = _last_advice_display_text(last_advice)
    last_actions = extract_ordered_troubleshooting_actions(last_text)
    if not last_actions:
        return bool(_OUTCOME_REPORTED_RE.search(text))
    statements = tuple(all_user_statements) if all_user_statements else (text,)
    remaining = _unconfirmed_last_advice_actions(last_advice, statements)
    if not remaining:
        return True
    latest_tried = extract_tried_actions([text])
    if latest_tried:
        return False
    return bool(_OUTCOME_REPORTED_RE.search(text))


def transfer_support(
    state, context, thread_id, reason, gateway, *, topic="quality", safety_risk: bool = False
) -> dict:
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
            tail = "，无需重复描述刚才的情况。" if connected else "。"
            if POST_CLARIFY_MODEL_REASON in reason:
                message = f"已核对您补充的信息，目前缺少对应型号的可验证排查步骤{tail}" + message
            elif POST_CLARIFY_GENERAL_REASON in reason:
                message = (
                    f"已核对您补充的信息，目前缺少对应型号或当前条件的可验证排查步骤{tail}"
                    + message
                )
            else:
                message = "暂时没有找到适合您当前情况的处理方案。" + message
        elif code in RAG_ERROR_MESSAGES:
            message = "暂时无法核实可靠的售后处理依据。" + message
        is_risky = topic == "quality" and (
            safety_risk or has_safety_risk_term(state.get("support_issue", ""))
        )
        if is_risky and not message.startswith(SAFETY_HANDOFF_PREFIX):
            message = SAFETY_HANDOFF_PREFIX + message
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


def _merge_problem_environment(
    previous_env: str, current_env: str, snapshot: dict | None
) -> str:
    """在同一问题内保留无冲突的已说明环境，避免多轮补信息后重复追问。"""
    prev = (previous_env or "").strip()
    curr = (current_env or "").strip()
    if prev and curr:
        conflict = issue_facts(
            [
                {"kind": "statement", "payload": {"text": prev}},
                {"kind": "supplement", "payload": {"text": curr}},
            ]
        )["conflicts"]
        if conflict:
            merged = curr
        elif prev.casefold() in curr.casefold():
            merged = curr
        elif curr.casefold() in prev.casefold():
            merged = prev
        else:
            merged = f"{prev} {curr}"
    else:
        merged = curr or prev
    facts = (snapshot or {}).get("current_facts") or {}
    if facts and not (snapshot or {}).get("conflicts"):
        for field_name in ("当前系统", "当前连接"):
            val = facts.get(field_name)
            if not val or val.casefold() in merged.casefold():
                continue
            if merged:
                conflict = issue_facts(
                    [
                        {"kind": "statement", "payload": {"text": merged}},
                        {"kind": "supplement", "payload": {"text": val}},
                    ]
                )["conflicts"]
                if conflict:
                    continue
                merged = f"{merged} {val}"
            else:
                merged = val
    return merged[:200].strip()


def _snapshot_matches_category(snapshot: dict | None, category: str) -> bool:
    """仅当历史快照与当前咨询品类一致时才参考其无冲突事实，防止换商品串用环境。"""
    if not snapshot:
        return False
    for item in snapshot.get("provided_solutions") or ():
        if item.get("category"):
            return item["category"] == category
    text = " ".join(
        [
            str(snapshot.get("title") or ""),
            *(
                str(e.get("payload", {}).get("text") or "")
                for e in (snapshot.get("events") or ())
                if e.get("kind") in {"statement", "supplement", "correction"}
            ),
        ]
    ).casefold()
    hints = {
        "headphones": ("耳机", "左耳", "右耳", "耳麦", "降噪", "headphone", "earbud"),
        "mice": ("鼠标", "滚轮", "左键", "右键", "dpi", "mouse"),
        "keyboards": ("键盘", "轴体", "键帽", "空格键", "背光", "keyboard"),
    }
    matched = [cat for cat, words in hints.items() if any(w in text for w in words)]
    return matched == [category]


def _field_already_answered(
    field: str,
    known_text: str,
    known_facts: dict[str, str],
    tried_actions: frozenset[str] = frozenset(),
) -> bool:
    """仅当用户已明确给出该缺项答案或已执行该步骤时跳过重复追问，绝不跳过未满足条件。"""
    raw = (field or "").strip()
    low = raw.casefold()
    known_low = (known_text or "").casefold()
    if raw.startswith("需核对的条件："):
        options = [
            part.strip()
            for part in raw.removeprefix("需核对的条件：").split(" / ")
            if part.strip()
        ]
        return bool(options) and any(has_positive_term(known_text, opt) for opt in options)
    if any(k in low for k in ("一边", "单耳", "单侧", "哪一侧", "哪边", "左耳还是右耳", "两边")):
        if is_known_single_side_audio(known_text) or any(
            k in known_low for k in ("两边", "双耳", "两只")
        ):
            return True
    cleaned = re.sub(r"^(?:还需要确认|请确认|请问)[：:，, ]*", "", raw).strip("？?。！! ")
    if ("当前系统" in known_facts or has_known_system(known_text)) and cleaned in {
        "系统",
        "当前系统",
        "使用系统",
        "操作系统",
        "设备系统",
        "你用的是什么系统",
        "你用的设备是什么系统",
    }:
        return True
    if ("当前连接" in known_facts or has_known_connection(known_text)) and cleaned in {
        "连接方式",
        "当前连接方式",
        "你是怎么连接这台设备的",
    }:
        return True
    if "型号" in cleaned and has_explicit_model_code(known_text):
        return True
    if "品牌" in cleaned and "型号" not in cleaned and has_known_model(known_text):
        return True
    field_actions = extract_troubleshooting_actions(raw)
    if field_actions and field_actions <= tried_actions:
        return True
    return False


def _select_clarification_message(
    fields: list[str],
    known_text: str,
    asked_questions: list[str],
    tried_actions: frozenset[str] = frozenset(),
    *,
    last_advice_text: str = "",
    category: str = "",
) -> tuple[str, bool]:
    """优先提出首个未回答且未重复的必要问题；无新项时给出上下文追问或人工征询。"""
    raw_questions = [quality_question([item]) for item in fields]
    if not any(raw_questions):
        return "", False
    known_facts = issue_facts(
        [{"kind": "statement", "payload": {"text": known_text}}]
    )["current_facts"]
    unanswered_asked: list[str] = []
    for item in fields:
        if _field_already_answered(item, known_text, known_facts, tried_actions):
            continue
        question = quality_question([item])
        if question and question not in asked_questions:
            return question, True
        cleaned = re.sub(
            r"^(?:还需要确认|请确认|请问|需核对的条件)[：:，, ]*", "", (item or "").strip()
        ).strip("？?。！! ")
        if cleaned:
            unanswered_asked.append(cleaned)
    # 若上次展示给用户的建议提及型号且尚未提供、未单独追问过，优先单问具体型号一次。
    if (
        "型号" in (last_advice_text or "")
        and not has_explicit_model_code(known_text)
        and not any("型号" in q for q in asked_questions)
    ):
        cat_names = {"headphones": "耳机", "mice": "鼠标", "keyboards": "键盘"}
        cat_noun = cat_names.get(category, "设备")
        return f"请问这款{cat_noun}的具体品牌和型号是什么？", True
    # 其余无可问项：区分仍未提供的具体条件与已全部核对完成，不笼统说“缺关键条件”。
    if unanswered_asked:
        label = unanswered_asked[0]
        if len(label) <= 16 and "？" not in label and "?" not in label:
            return (
                f"目前还缺少{label}，暂时没法直接套用对应排查步骤；"
                "如果不方便核对，可以直接告诉我转人工处理。",
                False,
            )
        return (
            "前面提到的必要条件暂未确认，没法继续套用排查步骤；"
            "如果不方便核对，可以直接告诉我转人工处理。",
            False,
        )
    return (
        "你刚才提到的信息和步骤已核对，目前没有其他可直接套用的排查步骤；"
        "需要我帮你转人工继续处理吗？",
        False,
    )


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

    def handoff(runtime, state, reason, *, topic="quality", safety_risk: bool = False):
        """业务已确定交接条件后请求客服，保留原因供测评核查。"""
        update = transfer_support(
            state,
            runtime.context,
            runtime.config.get("configurable", {}).get("thread_id", ""),
            reason,
            gateway,
            topic=topic,
            safety_risk=safety_risk,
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
        规则冲突、高风险或异常立即人工；低风险无适用规则且缺关键条件时先补问1次，仍无规则再人工。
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
        env_history = dict(state.get("support_environment_history", {}))
        clarification_history = {
            k: list(v) for k, v in state.get("support_clarification_history", {}).items()
        }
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
        prev_key = runtime.state.get("support_problem_key")
        switched_problem = bool(prev_key and prev_key != key) or new_issue
        previous_env = "" if new_issue else env_history.get(key, "")
        env_snapshot = (
            snapshot
            if not switched_problem and _snapshot_matches_category(snapshot, query.category)
            else None
        )
        effective_env = _merge_problem_environment(previous_env, query.environment, env_snapshot)
        if effective_env:
            env_history[key] = effective_env
        historical = getattr(runtime.context, "historical_attempts", ())
        if new_issue:
            historical = ()
        if issue_repository is not None and conversation:
            historical = tuple(
                text
                for item in (snapshot or {}).get("provided_solutions", [])
                for text in (item.get("text"), item.get("customer_reply"))
                if text
            )
        attempts = list(dict.fromkeys([*historical, *history.get(key, [])]))
        query = query.model_copy(
            update={"environment": effective_env, "attempted_solutions": attempts}
        )
        latest_user = query.original_statements[-1] if query.original_statements else ""
        snapshot_user_texts = (
            tuple(
                str(e.get("payload", {}).get("text") or "")
                for e in (snapshot or {}).get("events", ())
                if e.get("kind") in {"statement", "supplement", "feedback"}
                and e.get("payload", {}).get("text")
            )
            if not switched_problem and not new_issue and snapshot
            else ()
        )
        all_user_statements = tuple(
            dict.fromkeys(
                part
                for part in (
                    *snapshot_user_texts,
                    *(query.original_statements if not switched_problem else (latest_user,)),
                    query.issue,
                )
                if part
            )
        )
        safety_risk = has_safety_risk_term(" ".join([query.issue, query.environment, latest_user]))
        last_advice = {} if switched_problem else dict(state.get("support_advice") or {})
        has_prior_advice = bool(_last_advice_display_text(last_advice))
        remaining_last_actions = (
            _unconfirmed_last_advice_actions(last_advice, all_user_statements)
            if has_prior_advice
            else ()
        )
        reported_last = _reported_last_advice_outcome(
            latest_user, last_advice, all_user_statements
        )
        asked_for_key = clarification_history.get(key, [])
        already_asked_last = (
            _ASK_LAST_RESULT_MARKER in asked_for_key or ASK_LAST_ADVICE_RESULT in asked_for_key
        )
        can_ask_last_result = (
            query.is_question
            and has_prior_advice
            and not safety_risk
            and not reported_last
            and not already_asked_last
        )

        def ask_last_advice_result():
            msg, missing_items = _format_unconfirmed_steps_question(remaining_last_actions)
            clarification_history[key] = [
                *clarification_history.get(key, []),
                _ASK_LAST_RESULT_MARKER,
                msg,
            ]
            if SUGGEST_HANDOFF_FROM <= state["support_question_count"] < AUTO_HANDOFF_FROM:
                msg += HANDOFF_SUGGESTION
            res = {
                "action": "clarification",
                "message": msg,
                "missing_information": missing_items,
                "request_count": state["support_question_count"],
            }
            state.update(
                support_advice=last_advice,
                support_advice_history=history,
                support_environment_history=env_history,
                support_clarification_history=clarification_history,
                support_phase="awaiting_information",
                support_result=res,
                support_error_code="",
            )
            return command(
                runtime,
                state,
                ToolResult(ok=True, data=res),
                allow_advice_write=allow_advice_write,
            )

        state["support_error_code"] = ""
        caller = runtime.state["messages"][-1] if runtime.state.get("messages") else None
        if (
            safety_risk
            and isinstance(caller, AIMessage)
            and caller.name == "deterministic_quality_safety_query"
        ):
            return handoff(
                runtime,
                state,
                "用户反馈发烫/异味等安全风险，不放行普通排查，直接转人工",
                safety_risk=True,
            )
        try:
            knowledge = repository.find(query)
        except Exception as exc:
            code = rag_error_code(exc)
            if code in {"RAG_NO_APPLICABLE_RULE", "RAG_NO_CANDIDATES"} and can_ask_last_result:
                return ask_last_advice_result()
            state["support_error_code"] = code
            rag_decision = getattr(exc, "rag_decision", None)
            asked_list = clarification_history.get(key, [])
            already_clarified_no_rule = _NO_RULE_CLARIFY_MARKER in asked_list
            already_offered_after_tried = _OFFER_HANDOFF_AFTER_TRIED_MARKER in asked_list
            if (
                code == "RAG_NO_APPLICABLE_RULE"
                and rag_decision == "not_applicable"
                and not safety_risk
                and query.is_question
                and has_prior_advice
                and reported_last
                and bool(extract_tried_actions([latest_user]))
                and not already_asked_last
                and not already_offered_after_tried
                and state["support_question_count"] < SUGGEST_HANDOFF_FROM
            ):
                msg = (
                    "刚才给你的排查步骤先不用重复试了，目前没有其他可直接套用的安全方案。"
                    "需要我帮你转人工继续看看吗？"
                )
                clarification_history[key] = [*asked_list, _OFFER_HANDOFF_AFTER_TRIED_MARKER]
                emit_diagnostic(
                    "rag_diagnostic",
                    {
                        "stage": "no_applicable_rule_clarification",
                        "error_code": code,
                        "clarification_reason": OFFER_HANDOFF_AFTER_TRIED_REASON,
                        "missing_slot": None,
                    },
                    config=runtime.config,
                )
                res = {
                    "action": "clarification",
                    "message": msg,
                    "code": code,
                    "clarification_reason": OFFER_HANDOFF_AFTER_TRIED_REASON,
                    "missing_information": ["是否需要转人工处理"],
                    "request_count": state["support_question_count"],
                }
                state.update(
                    support_advice=last_advice,
                    support_advice_history=history,
                    support_environment_history=env_history,
                    support_clarification_history=clarification_history,
                    support_phase="awaiting_information",
                    support_result=res,
                )
                return command(
                    runtime,
                    state,
                    ToolResult(ok=True, data=res),
                    allow_advice_write=allow_advice_write,
                )
            if (
                code == "RAG_NO_APPLICABLE_RULE"
                and rag_decision == "not_applicable"
                and not safety_risk
                and not has_prior_advice
                and not already_clarified_no_rule
            ):
                known_text = " ".join([query.issue, effective_env, latest_user])
                label = symptom_label(query.category, known_text)
                picked = pick_low_risk_clarification(
                    query.category, label, known_text, asked_list
                )
                if picked is not None:
                    slot_key, question, field_label = picked
                    msg = question
                    clarification_history[key] = [*asked_list, _NO_RULE_CLARIFY_MARKER, question]
                    if SUGGEST_HANDOFF_FROM <= state["support_question_count"] < AUTO_HANDOFF_FROM:
                        msg += HANDOFF_SUGGESTION
                    emit_diagnostic(
                        "rag_diagnostic",
                        {
                            "stage": "no_applicable_rule_clarification",
                            "error_code": code,
                            "clarification_reason": NO_RULE_CLARIFY_REASON,
                            "missing_slot": slot_key,
                        },
                        config=runtime.config,
                    )
                    res = {
                        "action": "clarification",
                        "message": msg,
                        "code": code,
                        "clarification_reason": NO_RULE_CLARIFY_REASON,
                        "missing_slot": slot_key,
                        "missing_information": [field_label],
                        "request_count": state["support_question_count"],
                    }
                    state.update(
                        support_advice={},
                        support_advice_history=history,
                        support_environment_history=env_history,
                        support_clarification_history=clarification_history,
                        support_phase="awaiting_information",
                        support_result=res,
                    )
                    return command(
                        runtime,
                        state,
                        ToolResult(ok=True, data=res),
                        allow_advice_write=allow_advice_write,
                    )
            reason = RAG_ERROR_MESSAGES.get(code, "知识服务异常，无法核实适用规则")
            if code == "RAG_NO_APPLICABLE_RULE" and rag_decision == "not_applicable":
                if already_clarified_no_rule:
                    known_text = " ".join([query.issue, effective_env, latest_user])
                    has_model = "型号" in " ".join(asked_list) or has_known_model(known_text)
                    reason = (
                        POST_CLARIFY_MODEL_REASON if has_model else POST_CLARIFY_GENERAL_REASON
                    )
                elif already_offered_after_tried:
                    reason = "已完成已给排查步骤且仍无其他适用规则"
            return handoff(runtime, state, f"{code}：{reason}", safety_risk=safety_risk)
        if hasattr(repository, "explain_skipped_experience") and (
            knowledge is None or knowledge.data_origin != "evolved_experience"
        ):
            explained = repository.explain_skipped_experience(query)
            if explained is not None:
                skip_reason, skipped_target = explained
                emit_diagnostic(
                    "rag_diagnostic",
                    {
                        "stage": "experience_linkage",
                        "experience_id": None,
                        "experience_mode": None,
                        "target_knowledge_id": skipped_target,
                        "skip_reason": skip_reason,
                    },
                    config=runtime.config,
                )
        if knowledge is None:
            if can_ask_last_result:
                return ask_last_advice_result()
            state["support_error_code"] = "KNOWLEDGE_NO_RULE"
            return handoff(runtime, state, "未查询到适用的故障知识", safety_risk=safety_risk)
        handling = knowledge.source.get("handling", "basic_troubleshooting")
        if safety_risk:
            return handoff(
                runtime,
                state,
                "用户反馈发烫/异味等安全风险，不放行普通排查，直接转人工",
                safety_risk=True,
            )
        if handling not in {"basic_troubleshooting", "clarify"}:
            return handoff(
                runtime, state, "规则冲突或知识不支持自动排查", safety_risk=safety_risk
            )
        advice = knowledge.model_dump(mode="json")
        user_statements = all_user_statements
        if handling == "clarify":
            known_text = " ".join([*all_user_statements, effective_env])
            asked = clarification_history.get(key, [])
            tried_actions = extract_tried_actions(all_user_statements)
            message, is_new_question = _select_clarification_message(
                knowledge.missing_information,
                known_text,
                asked,
                tried_actions,
                last_advice_text=_last_advice_display_text(last_advice),
                category=query.category,
            )
            if not message:
                return handoff(runtime, state, "相关规则缺少可核实的澄清条件")
            if is_new_question:
                clarification_history[key] = [*asked, message]
            phase = "awaiting_information"
        elif is_solution_attempted(
            knowledge.answer,
            attempts,
            adapt_experience_reply(knowledge, query),
            user_statements=user_statements,
        ):
            if can_ask_last_result:
                return ask_last_advice_result()
            message = "刚才给你的排查步骤先不用重复试了，目前没有其他可直接套用的安全方案。"
            if state["support_question_count"] < SUGGEST_HANDOFF_FROM:
                message += "需要我帮你转人工继续看看吗？"
            phase = "awaiting_information"
        else:
            message = adapt_experience_reply(knowledge, query)
            if not message:
                if knowledge.data_origin == "ragflow_retrieval":
                    state["support_error_code"] = "RAG_REPLY_INVALID"
                    return handoff(runtime, state, "知识缺少可可靠展示的用户排查方案")
                # 本地摘要已有可直接使用的条件/安全步骤，不额外调用模型。
                message = knowledge.answer
            advice["customer_reply"] = message
            history[key] = list(dict.fromkeys([*attempts, knowledge.answer, message]))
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
            support_advice=advice if phase == "advised" else last_advice,
            support_advice_history=history,
            support_environment_history=env_history,
            support_clarification_history=clarification_history,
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
        latest_user = next(
            (m.text for m in reversed(state.get("messages", [])) if isinstance(m, HumanMessage)),
            "",
        )
        safety_risk = selected == "quality" and has_safety_risk_term(latest_user)
        return handoff(runtime, state, args.reason, topic=selected, safety_risk=safety_risk)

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
