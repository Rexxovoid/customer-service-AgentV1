import json
import re
import sqlite3
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Literal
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
from orderagent.schemas.support_schema import HandoffQuery, SupportKnowledge, SupportQuery
from orderagent.support_symptoms import (
    ALL_DONE_RE,
    BOTH_SIDES_CORE_TERMS,
    CLARIFY_FIELD_PREFIX_RE,
    CLARIFY_PREFIX_RE,
    OUTCOME_REPORTED_RE,
    QUESTION_SPLIT_RE,
    SNAPSHOT_CATEGORY_HINTS,
    adapt_experience_reply,
    advice_is_bluetooth_only,
    advice_is_usb_or_wired_only,
    authoritative_connection_mode,
    build_connection_clarification_question,
    detect_assumed_unstated_mouse_usb_connection,
    extract_action_spans,
    extract_explicit_environment,
    has_ambiguous_wireless_without_mode,
    has_excluded_bluetooth,
    has_explicit_model_code,
    has_known_connection,
    has_known_model,
    has_known_system,
    has_positive_bluetooth_connection,
    has_positive_term,
    has_positive_usb_or_wired_connection,
    is_known_single_side_audio,
    is_prior_advice_connection_superseded,
    normalize_connection_clarification,
    pick_low_risk_clarification,
    strip_connection_tokens,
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
SAFETY_RISK_HANDOFF_REASON = "用户反馈发烫/异味等安全风险，不放行普通排查，直接转人工"
NO_RULE_CLARIFY_REASON = "low_risk_no_applicable_rule_missing_context"
OFFER_HANDOFF_AFTER_TRIED_REASON = "low_risk_post_advice_tried_no_applicable_rule"
POST_CLARIFY_MODEL_REASON = "补充条件后仍无适用规则；已核对但缺对应型号可验证步骤"
POST_CLARIFY_GENERAL_REASON = "补充条件后仍无适用规则；已核对但缺对应型号或条件可验证步骤"
BLUETOOTH_MOUSE_NO_RULE_REASON = (
    "蓝牙鼠标当前故障暂无自助排查资料覆盖（有别于USB有线/接收器排查）"
)
ASK_LAST_ADVICE_RESULT = (
    "刚才给你的排查步骤你试过了吗？方便告诉我结果，"
    "如果都试过还是不行我可以帮你转人工处理。"
)
# 结构化问题级状态标记（写入 SupportAgentState.support_flags[problem_key]）
FLAG_ASKED_LAST_ADVICE_RESULT = "asked_last_advice_result"
FLAG_NO_RULE_CLARIFIED = "no_rule_clarified"
FLAG_OFFERED_HANDOFF_AFTER_TRIED = "offered_handoff_after_tried"
# 旧检查点混合列表哨兵，仅保留用于兼容读取，不再写入 support_clarification_history
_NO_RULE_CLARIFY_MARKER = "__no_rule_clarified__"
_OFFER_HANDOFF_AFTER_TRIED_MARKER = "__offered_handoff_after_tried__"
_ASK_LAST_RESULT_MARKER = "__asked_last_advice_result__"
_LEGACY_CLARIFICATION_MARKERS: dict[str, str] = {
    _ASK_LAST_RESULT_MARKER: FLAG_ASKED_LAST_ADVICE_RESULT,
    _NO_RULE_CLARIFY_MARKER: FLAG_NO_RULE_CLARIFIED,
    _OFFER_HANDOFF_AFTER_TRIED_MARKER: FLAG_OFFERED_HANDOFF_AFTER_TRIED,
}
_ORDER_ERROR_MESSAGES: dict[str, str] = {
    "ORDER_SOURCE_REQUIRED": "暂时无法确认订单来源，请提供订单号或核对之前的订单。",
    "ORDER_SOURCE_AMBIGUOUS": "之前问过多个问题或订单，请先确认这次要查哪一笔。",
    "ORDER_SOURCE_UNAVAILABLE": "暂时无法核对之前的订单记录，请提供订单号。",
    "CONTEXT_REQUIRED": "登录状态暂时无法确认，请重新登录后查询。",
    "ORDER_PRODUCT_MISMATCH": "订单与商品品类不符。",
}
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
_ALL_DONE_RE = ALL_DONE_RE
_OUTCOME_REPORTED_RE = OUTCOME_REPORTED_RE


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


def _format_step_labels_question(labels: list[str] | tuple[str, ...]) -> tuple[str, list[str]]:
    """以自然单问点名尚未确认的具体步骤名（最多 3 项）；无标签时回退通用追问。"""
    picked = [str(item).strip() for item in labels if str(item).strip()][:3]
    if not picked:
        return ASK_LAST_ADVICE_RESULT, ["上次建议排查步骤的执行结果"]
    if len(picked) == 1:
        msg = f"{picked[0]}试过了吗？方便告诉我结果，试过还是不行我可以帮你转人工。"
    else:
        steps_text = "、".join(picked)
        msg = (
            f"{steps_text}这几步试过了吗？"
            "方便告诉我结果，都试过还是不行我可以帮你转人工。"
        )
    return msg, picked


def _format_unconfirmed_steps_question(remaining_actions: tuple[str, ...]) -> tuple[str, list[str]]:
    """按动作标签映射自然单问；无结构化标签时回退通用追问。"""
    labels = [_ACTION_LABELS[a] for a in remaining_actions if a in _ACTION_LABELS][:3]
    return _format_step_labels_question(labels)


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
            if BLUETOOTH_MOUSE_NO_RULE_REASON in reason:
                if POST_CLARIFY_GENERAL_REASON in reason:
                    message = (
                        "已核对您补充的信息，"
                        "当前知识库暂未覆盖蓝牙鼠标该故障的自助排查步骤（不套用USB鼠标排查）"
                        f"{tail}"
                    ) + message
                else:
                    message = (
                        "当前知识库暂未覆盖蓝牙鼠标该故障的自助排查步骤（不套用USB鼠标排查）"
                        f"{tail}"
                    ) + message
            elif POST_CLARIFY_MODEL_REASON in reason:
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
    text = CLARIFY_PREFIX_RE.sub("", text)
    text = QUESTION_SPLIT_RE.split(text, maxsplit=1)[0].strip(" ，,、。；;！!")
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
    previous_env: str,
    current_env: str,
    snapshot: dict | None,
    *,
    latest_user: str = "",
) -> str:
    """在同一问题内保留无冲突的已说明环境；最新明确连接方式优先覆盖冲突旧连接并保留系统等无冲突事实。"""
    prev = (previous_env or "").strip()
    curr = (current_env or "").strip()
    latest_mode = authoritative_connection_mode(latest_user)
    if latest_mode is None and not (
        has_positive_bluetooth_connection(latest_user)
        or has_positive_usb_or_wired_connection(latest_user)
    ):
        latest_mode = authoritative_connection_mode(curr)
    if latest_mode == "bluetooth":
        prev = strip_connection_tokens(prev, mode="usb_wired")
        curr = strip_connection_tokens(curr, mode="usb_wired")
        if not has_positive_bluetooth_connection(curr):
            curr = f"{curr} 蓝牙".strip() if curr else "蓝牙"
    elif latest_mode == "usb_wired":
        prev = strip_connection_tokens(prev, mode="bluetooth")
        curr = strip_connection_tokens(curr, mode="bluetooth")
        if latest_user and not has_positive_usb_or_wired_connection(curr):
            if "接收器" in latest_user or "2.4" in latest_user.casefold():
                curr = f"{curr} USB接收器".strip() if curr else "USB接收器"
            elif "有线" in latest_user or "插线" in latest_user or "插着" in latest_user:
                curr = f"{curr} 有线".strip() if curr else "有线"
            elif "usb" in latest_user.casefold():
                curr = f"{curr} USB".strip() if curr else "USB"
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
    snap_conflicts = (snapshot or {}).get("conflicts") or {}
    if facts:
        for field_name in ("当前系统", "当前连接"):
            if field_name in snap_conflicts:
                continue
            if field_name == "当前连接" and latest_mode is not None:
                continue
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


def _sanitize_ungrounded_mouse_context(
    query: SupportQuery,
    effective_env: str,
    grounded_user_text: str,
) -> tuple[str, str]:
    """当鼠标故障的真实用户原话未确认连接方式且未排除蓝牙时，剥离模型臆测的具体连接词。"""
    if query.category != "mice" or not (grounded_user_text or "").strip():
        return query.issue, effective_env
    if (
        has_known_connection(grounded_user_text)
        or has_positive_usb_or_wired_connection(grounded_user_text)
        or has_positive_bluetooth_connection(grounded_user_text)
        or has_excluded_bluetooth(grounded_user_text)
    ):
        return query.issue, effective_env
    clean_env = strip_connection_tokens(effective_env, mode="all")
    if has_ambiguous_wireless_without_mode(grounded_user_text) and "无线" not in clean_env:
        clean_env = f"{clean_env} 无线".strip() if clean_env else "无线"
    clean_issue = strip_connection_tokens(query.issue, mode="all") or query.issue
    return clean_issue, clean_env[:200].strip()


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
    matched = [
        cat for cat, words in SNAPSHOT_CATEGORY_HINTS.items() if any(w in text for w in words)
    ]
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
            k in known_low for k in BOTH_SIDES_CORE_TERMS
        ):
            return True
    cleaned = CLARIFY_FIELD_PREFIX_RE.sub("", raw).strip("？?。！! ")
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
        question = normalize_connection_clarification(
            quality_question([item]),
            category=category,
            known_text=known_text,
        )
        if question and question not in asked_questions:
            return question, True
        cleaned = CLARIFY_PREFIX_RE.sub("", (item or "").strip()).strip("？?。！! ")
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


class QualityAction(str, Enum):
    """质量咨询显式状态机动作枚举。"""

    FAIL_ORDER = "fail_order"
    RETRIEVE = "retrieve"
    ADVISE = "advise"
    CLARIFY = "clarify"
    ASK_LAST_RESULT = "ask_last_result"
    OFFER_HANDOFF = "offer_handoff"
    HANDOFF = "handoff"


@dataclass(frozen=True)
class QualityDecisionContext:
    """质量咨询纯函数决策层只读上下文（无 IO、无外部可变状态）。"""

    retrieved: bool = False
    order_error_code: str | None = None
    query: SupportQuery | None = None
    question_count: int = 1
    has_cached_handoff: bool = False
    conflict_fields: tuple[str, ...] = ()
    effective_env: str = ""
    current_turn_env: str = ""
    attempts: tuple[str, ...] = ()
    latest_user: str = ""
    all_user_statements: tuple[str, ...] = ()
    grounded_user_statements: tuple[str, ...] = ()
    safety_risk: bool = False
    fast_safety_handoff: bool = False
    last_advice: dict[str, Any] = field(default_factory=dict)
    asked_questions: tuple[str, ...] = ()
    flags: frozenset[str] = frozenset()
    knowledge: SupportKnowledge | None = None
    retrieval_error_code: str | None = None
    rag_decision: str | None = None
    selector_last_advice_feedback: str | None = None
    selector_unconfirmed_steps: tuple[str, ...] = ()
    selector_clarifying_question: str = ""
    selector_clarifying_slot: str | None = None


@dataclass(frozen=True)
class QualityDecision:
    """纯函数决策输出，完整描述动作、分支标识、文案、状态写入意图与诊断事件。"""

    action: QualityAction
    branch: str
    message: str = ""
    reason: str = ""
    error_code: str | None = ""
    safety_risk: bool = False
    preserve_error_code: bool = False
    reset_advice: bool = False
    persist_histories: bool = True
    append_clarification: str | None = None
    add_flags: frozenset[str] = frozenset()
    advice: dict[str, Any] | None = None
    new_advice_entries: tuple[str, ...] = ()
    result_extras: dict[str, Any] = field(default_factory=dict)
    diagnostic: tuple[str, dict[str, Any]] | None = None


def extract_clarification_and_flags(
    state: dict[str, Any], key: str
) -> tuple[dict[str, list[str]], dict[str, set[str]], tuple[str, ...], frozenset[str]]:
    """读取用户可见澄清历史与结构化状态标记，兼容旧检查点里的混合列表。"""
    clarification_history = {
        k: list(v) for k, v in (state.get("support_clarification_history") or {}).items()
    }
    flags_history = {k: set(v) for k, v in (state.get("support_flags") or {}).items()}
    visible: list[str] = []
    flags = set(flags_history.get(key, set()))
    for item in clarification_history.get(key, ()):
        mapped = _LEGACY_CLARIFICATION_MARKERS.get(item)
        if mapped is not None:
            flags.add(mapped)
            continue
        visible.append(item)
        if item == ASK_LAST_ADVICE_RESULT:
            flags.add(FLAG_ASKED_LAST_ADVICE_RESULT)
    if key in clarification_history:
        clarification_history[key] = list(visible)
    if flags:
        flags_history[key] = set(flags)
    return clarification_history, flags_history, tuple(visible), frozenset(flags)


def _already_asked_connection(asked_questions: tuple[str, ...] | list[str]) -> bool:
    """检查当前问题是否已经追问过连接方式，避免反复澄清死循环。"""
    return any(
        any(token in q.casefold() for token in ("连接方式", "蓝牙", "接收器", "怎么连", "如何连"))
        for q in (asked_questions or ())
    )


def _with_handoff_suggestion(message: str, question_count: int) -> str:
    if SUGGEST_HANDOFF_FROM <= question_count < AUTO_HANDOFF_FROM:
        return message + HANDOFF_SUGGESTION
    return message


_SLOT_FIELD_LABELS: dict[str, str] = {
    "side": "单侧还是双侧无声",
    "connection": "当前连接方式",
    "system": "当前系统",
    "model": "设备品牌和型号",
    "other": "关键排查条件",
}


def _pick_selector_clarification(
    question: str,
    slot: str | None,
    known_text: str,
    asked_questions: tuple[str, ...],
    *,
    category: str = "",
) -> tuple[str, str, str] | None:
    """复用选规生成的单句低风险补问；若已追问过或对应已知槽位已回答则拒绝。"""
    text = (question or "").strip()
    if not text:
        return None
    valid_slot = slot if slot in _SLOT_FIELD_LABELS else "other"
    known_low = (known_text or "").casefold()
    if valid_slot == "side" and (
        is_known_single_side_audio(known_text)
        or any(term in known_low for term in (*BOTH_SIDES_CORE_TERMS, "左右耳"))
    ):
        return None
    if valid_slot == "connection" and has_known_connection(known_text):
        return None
    if valid_slot == "system" and has_known_system(known_text):
        return None
    if valid_slot == "model" and has_known_model(known_text):
        return None
    text = normalize_connection_clarification(
        text,
        category=category,
        known_text=known_text,
        force_connection_slot=(valid_slot == "connection"),
    )
    if any(text in asked for asked in asked_questions):
        return None
    return valid_slot, text, _SLOT_FIELD_LABELS[valid_slot]


_REDUNDANT_BT_CONN_CLARIFY_RE = re.compile(
    r"连接方式|怎么连|如何连|纯蓝牙|"
    r"(?:usb|2\.4\s?g|接收器|有线|插线)|"
    r"蓝牙.{0,12}(?:还是|或|或者).{0,12}(?:接收器|有线|usb|2\.4\s?g)",
    re.I,
)
_NON_CONN_CLARIFY_SLOT_RE = re.compile(r"系统|操作系统|windows|macos|型号|品牌", re.I)


def _is_redundant_bt_connection_clarify(missing_information: list[str] | tuple[str, ...]) -> bool:
    """判断澄清列表是否全部在重复追问连接方式/是否支持USB接收器（而非系统或型号）。"""
    items = [str(item or "").strip() for item in missing_information if str(item or "").strip()]
    if not items:
        return False
    return all(
        bool(_REDUNDANT_BT_CONN_CLARIFY_RE.search(item))
        and not _NON_CONN_CLARIFY_SLOT_RE.search(item)
        for item in items
    )


def _make_ask_last_result_decision(
    branch: str,
    remaining_last_actions: tuple[str, ...],
    question_count: int,
    *,
    selector_steps: tuple[str, ...] = (),
) -> QualityDecision:
    if selector_steps:
        base_msg, missing_items = _format_step_labels_question(selector_steps)
    else:
        base_msg, missing_items = _format_unconfirmed_steps_question(remaining_last_actions)
    return QualityDecision(
        action=QualityAction.ASK_LAST_RESULT,
        branch=branch,
        message=_with_handoff_suggestion(base_msg, question_count),
        error_code="",
        append_clarification=base_msg,
        add_flags=frozenset({FLAG_ASKED_LAST_ADVICE_RESULT}),
        result_extras={"missing_information": missing_items},
    )


def decide_quality_action(ctx: QualityDecisionContext) -> QualityDecision:
    """质量咨询显式状态机纯决策函数（无 IO、无副作用，按对照契约表 B01–B20 判定）。"""
    # 阶段 1：订单来源/归属/品类校验失败（不计次、不写业务状态）
    if ctx.order_error_code is not None:
        branch = (
            "B02_ORDER_PRODUCT_MISMATCH"
            if ctx.order_error_code == "ORDER_PRODUCT_MISMATCH"
            else "B01_ORDER_VALIDATION_FAILED"
        )
        return QualityDecision(
            action=QualityAction.FAIL_ORDER,
            branch=branch,
            error_code=ctx.order_error_code,
            message=_ORDER_ERROR_MESSAGES.get(
                ctx.order_error_code, "订单不存在或不属于当前用户。"
            ),
            persist_histories=False,
        )

    # 阶段 3：检索前门禁决策
    if not ctx.retrieved:
        if ctx.has_cached_handoff:
            return QualityDecision(
                action=QualityAction.HANDOFF,
                branch="B03_CACHED_HANDOFF_REUSE",
                reason="当前问题已转人工，复用交接结果",
                error_code=None,
                preserve_error_code=True,
                persist_histories=False,
            )
        if ctx.question_count >= AUTO_HANDOFF_FROM:
            return QualityDecision(
                action=QualityAction.HANDOFF,
                branch="B04_AUTO_HANDOFF_LIMIT",
                reason="同一质量问题第6次有效求解仍未解决，自动转人工",
                error_code=None,
                preserve_error_code=True,
                persist_histories=False,
            )
        if ctx.conflict_fields:
            fields = list(ctx.conflict_fields)
            message = (
                "你前后提到的"
                + "、".join(fields)
                + "不一致，请说明这次的情况。如果前面说错了，请明确指出要更正的内容。"
            )
            return QualityDecision(
                action=QualityAction.CLARIFY,
                branch="B05_ISSUE_FACT_CONFLICT",
                message=message,
                error_code="ISSUE_FACT_CONFLICT",
                reset_advice=True,
                persist_histories=False,
                result_extras={"missing_information": fields},
            )
        if ctx.safety_risk and ctx.fast_safety_handoff:
            return QualityDecision(
                action=QualityAction.HANDOFF,
                branch="B06_FAST_SAFETY_HANDOFF",
                reason=SAFETY_RISK_HANDOFF_REASON,
                error_code="",
                safety_risk=True,
                persist_histories=False,
            )
        return QualityDecision(
            action=QualityAction.RETRIEVE,
            branch="PRE_RETRIEVE",
            error_code="",
        )

    # 阶段 5：检索后纯决策
    query = ctx.query
    if query is None:
        raise ValueError("retrieved=True 时必须提供 query")
    last_advice_text = _last_advice_display_text(ctx.last_advice)
    prior_advice_superseded = is_prior_advice_connection_superseded(
        last_advice_text,
        ctx.latest_user,
        ctx.current_turn_env or query.environment,
    )
    has_prior_advice = bool(last_advice_text) and not prior_advice_superseded
    remaining_last_actions = (
        _unconfirmed_last_advice_actions(ctx.last_advice, ctx.all_user_statements)
        if has_prior_advice
        else ()
    )
    if not has_prior_advice:
        reported_last = False
    elif ctx.selector_last_advice_feedback in {
        "not_reported",
        "partially_tried",
        "not_tried",
        "all_tried_failed",
    }:
        reported_last = ctx.selector_last_advice_feedback == "all_tried_failed"
    else:
        reported_last = _reported_last_advice_outcome(
            ctx.latest_user, ctx.last_advice, ctx.all_user_statements
        )
    already_asked_last = (
        FLAG_ASKED_LAST_ADVICE_RESULT in ctx.flags
        or ASK_LAST_ADVICE_RESULT in ctx.asked_questions
    )
    already_clarified_no_rule = FLAG_NO_RULE_CLARIFIED in ctx.flags
    already_offered_after_tried = FLAG_OFFERED_HANDOFF_AFTER_TRIED in ctx.flags
    can_ask_last_result = (
        query.is_question
        and has_prior_advice
        and not ctx.safety_risk
        and not reported_last
        and not already_asked_last
    )
    grounded_user_text = " ".join(
        part
        for part in (
            ctx.grounded_user_statements
            or query.original_statements
            or ((ctx.latest_user,) if ctx.latest_user else ())
        )
        if part
    )
    sanitized_issue, sanitized_env = _sanitize_ungrounded_mouse_context(
        query, ctx.effective_env, grounded_user_text
    )
    latest_conn_mode = authoritative_connection_mode(ctx.latest_user)
    if latest_conn_mode == "bluetooth":
        sanitized_issue = (
            strip_connection_tokens(sanitized_issue, mode="usb_wired") or sanitized_issue
        )
        sanitized_env = strip_connection_tokens(sanitized_env, mode="usb_wired")
        if not has_positive_bluetooth_connection(sanitized_env):
            sanitized_env = f"{sanitized_env} 蓝牙".strip() if sanitized_env else "蓝牙"
    elif latest_conn_mode == "usb_wired":
        sanitized_issue = (
            strip_connection_tokens(sanitized_issue, mode="bluetooth") or sanitized_issue
        )
        sanitized_env = strip_connection_tokens(sanitized_env, mode="bluetooth")
    grounded_non_conn_text = (
        strip_connection_tokens(grounded_user_text, mode="all") if grounded_user_text else ""
    )

    # 5A：知识检索抛出异常
    if ctx.retrieval_error_code is not None:
        code = ctx.retrieval_error_code
        if code in {"RAG_NO_APPLICABLE_RULE", "RAG_NO_CANDIDATES"} and can_ask_last_result:
            return _make_ask_last_result_decision(
                "B07_RAG_ERROR_ASK_LAST_RESULT",
                remaining_last_actions,
                ctx.question_count,
                selector_steps=ctx.selector_unconfirmed_steps,
            )
        has_tried_feedback = (
            bool(extract_tried_actions([ctx.latest_user]))
            or ctx.selector_last_advice_feedback == "all_tried_failed"
        )
        if (
            code == "RAG_NO_APPLICABLE_RULE"
            and ctx.rag_decision == "not_applicable"
            and not ctx.safety_risk
            and query.is_question
            and has_prior_advice
            and reported_last
            and has_tried_feedback
            and not already_asked_last
            and not already_offered_after_tried
            and ctx.question_count < SUGGEST_HANDOFF_FROM
        ):
            msg = (
                "刚才给你的排查步骤先不用重复试了，目前没有其他可直接套用的安全方案。"
                "需要我帮你转人工继续看看吗？"
            )
            return QualityDecision(
                action=QualityAction.OFFER_HANDOFF,
                branch="B08_POST_ADVICE_TRIED_OFFER_HANDOFF",
                message=msg,
                error_code=code,
                add_flags=frozenset({FLAG_OFFERED_HANDOFF_AFTER_TRIED}),
                result_extras={
                    "code": code,
                    "clarification_reason": OFFER_HANDOFF_AFTER_TRIED_REASON,
                    "missing_information": ["是否需要转人工处理"],
                },
                diagnostic=(
                    "rag_diagnostic",
                    {
                        "stage": "no_applicable_rule_clarification",
                        "error_code": code,
                        "clarification_reason": OFFER_HANDOFF_AFTER_TRIED_REASON,
                        "missing_slot": None,
                    },
                ),
            )
        if (
            code == "RAG_NO_APPLICABLE_RULE"
            and ctx.rag_decision in {"not_applicable", "missing_information"}
            and not ctx.safety_risk
            and not has_prior_advice
            and not already_clarified_no_rule
        ):
            known_text = " ".join(
                part
                for part in (
                    sanitized_issue,
                    sanitized_env,
                    ctx.latest_user,
                    grounded_non_conn_text,
                )
                if part
            )
            skip_bt_mouse_reclarify = (
                query.category == "mice"
                and has_positive_bluetooth_connection(known_text)
                and has_known_system(known_text)
                and (_already_asked_connection(ctx.asked_questions) or prior_advice_superseded)
            )
            picked = (
                None
                if skip_bt_mouse_reclarify
                else _pick_selector_clarification(
                    ctx.selector_clarifying_question,
                    ctx.selector_clarifying_slot,
                    known_text,
                    ctx.asked_questions,
                    category=query.category,
                )
            )
            if picked is None and not skip_bt_mouse_reclarify:
                label = symptom_label(query.category, known_text)
                picked = pick_low_risk_clarification(
                    query.category, label, known_text, ctx.asked_questions
                )
            if picked is not None:
                slot_key, question, field_label = picked
                return QualityDecision(
                    action=QualityAction.CLARIFY,
                    branch="B09_NO_RULE_LOW_RISK_CLARIFY",
                    message=_with_handoff_suggestion(question, ctx.question_count),
                    error_code=code,
                    reset_advice=True,
                    append_clarification=question,
                    add_flags=frozenset({FLAG_NO_RULE_CLARIFIED}),
                    result_extras={
                        "code": code,
                        "clarification_reason": NO_RULE_CLARIFY_REASON,
                        "missing_slot": slot_key,
                        "missing_information": [field_label],
                    },
                    diagnostic=(
                        "rag_diagnostic",
                        {
                            "stage": "no_applicable_rule_clarification",
                            "error_code": code,
                            "clarification_reason": NO_RULE_CLARIFY_REASON,
                            "missing_slot": slot_key,
                        },
                    ),
                )
        reason = RAG_ERROR_MESSAGES.get(code, "知识服务异常，无法核实适用规则")
        bt_diagnostic: tuple[str, dict[str, Any]] | None = None
        if (
            code == "RAG_NO_APPLICABLE_RULE"
            and ctx.rag_decision in {"not_applicable", "missing_information"}
            and not ctx.safety_risk
        ):
            known_text = " ".join(
                part for part in (sanitized_issue, sanitized_env, ctx.latest_user) if part
            )
            is_bluetooth_mouse = (
                query.category == "mice" and has_positive_bluetooth_connection(known_text)
            )
            if already_clarified_no_rule:
                has_model = "型号" in " ".join(ctx.asked_questions) or has_known_model(known_text)
                if is_bluetooth_mouse and not has_model:
                    reason = f"{POST_CLARIFY_GENERAL_REASON}；{BLUETOOTH_MOUSE_NO_RULE_REASON}"
                    bt_diagnostic = (
                        "rag_diagnostic",
                        {
                            "stage": "no_applicable_rule_handoff",
                            "error_code": code,
                            "failure_reasons": ["BLUETOOTH_MOUSE_KB_GAP"],
                        },
                    )
                else:
                    reason = POST_CLARIFY_MODEL_REASON if has_model else POST_CLARIFY_GENERAL_REASON
            elif already_offered_after_tried and not prior_advice_superseded:
                reason = "已完成已给排查步骤且仍无其他适用规则"
            elif is_bluetooth_mouse:
                if _already_asked_connection(ctx.asked_questions) or prior_advice_superseded:
                    reason = f"{POST_CLARIFY_GENERAL_REASON}；{BLUETOOTH_MOUSE_NO_RULE_REASON}"
                else:
                    reason = BLUETOOTH_MOUSE_NO_RULE_REASON
                bt_diagnostic = (
                    "rag_diagnostic",
                    {
                        "stage": "no_applicable_rule_handoff",
                        "error_code": code,
                        "failure_reasons": ["BLUETOOTH_MOUSE_KB_GAP"],
                    },
                )
        return QualityDecision(
            action=QualityAction.HANDOFF,
            branch="B10_RETRIEVAL_ERROR_HANDOFF",
            reason=f"{code}：{reason}",
            error_code=code,
            safety_risk=ctx.safety_risk,
            persist_histories=False,
            diagnostic=bt_diagnostic,
        )

    # 5B：本地知识检索返回 None
    knowledge = ctx.knowledge
    if knowledge is None:
        if can_ask_last_result:
            return _make_ask_last_result_decision(
                "B11_NO_KNOWLEDGE_ASK_LAST_RESULT",
                remaining_last_actions,
                ctx.question_count,
                selector_steps=ctx.selector_unconfirmed_steps,
            )
        return QualityDecision(
            action=QualityAction.HANDOFF,
            branch="B12_NO_KNOWLEDGE_HANDOFF",
            reason="未查询到适用的故障知识",
            error_code="KNOWLEDGE_NO_RULE",
            safety_risk=ctx.safety_risk,
            persist_histories=False,
        )

    # 5C：检索命中知识记录
    handling = knowledge.source.get("handling", "basic_troubleshooting")
    if ctx.safety_risk:
        return QualityDecision(
            action=QualityAction.HANDOFF,
            branch="B13_POST_RETRIEVAL_SAFETY_HANDOFF",
            reason=SAFETY_RISK_HANDOFF_REASON,
            error_code="",
            safety_risk=True,
            persist_histories=False,
        )
    if handling not in {"basic_troubleshooting", "clarify"}:
        return QualityDecision(
            action=QualityAction.HANDOFF,
            branch="B14_UNSUPPORTED_HANDLING_HANDOFF",
            reason="规则冲突或知识不支持自动排查",
            error_code="",
            safety_risk=False,
            persist_histories=False,
        )

    bt_known_text = " ".join(
        part for part in (sanitized_issue, sanitized_env, ctx.latest_user) if part
    )
    confirmed_bt_mouse = (
        query.category == "mice" and authoritative_connection_mode(bt_known_text) == "bluetooth"
    )
    if confirmed_bt_mouse and knowledge.data_origin == "ragflow_retrieval":
        rule_text = " ".join(
            part
            for part in (knowledge.applicability, knowledge.answer, knowledge.customer_reply)
            if part
        )
        redundant_bt_clarify = handling == "clarify" and _is_redundant_bt_connection_clarify(
            knowledge.missing_information
        )
        if advice_is_usb_or_wired_only(rule_text) or redundant_bt_clarify:
            bt_reason = (
                f"{POST_CLARIFY_GENERAL_REASON}；{BLUETOOTH_MOUSE_NO_RULE_REASON}"
                if _already_asked_connection(ctx.asked_questions) or prior_advice_superseded
                else BLUETOOTH_MOUSE_NO_RULE_REASON
            )
            return QualityDecision(
                action=QualityAction.HANDOFF,
                branch="B10_RETRIEVAL_ERROR_HANDOFF",
                reason=f"RAG_NO_APPLICABLE_RULE：{bt_reason}",
                error_code="RAG_NO_APPLICABLE_RULE",
                safety_risk=False,
                persist_histories=False,
                diagnostic=(
                    "rag_diagnostic",
                    {
                        "stage": "no_applicable_rule_handoff",
                        "error_code": "RAG_NO_APPLICABLE_RULE",
                        "failure_reasons": ["BLUETOOTH_MOUSE_KB_GAP"],
                    },
                ),
            )

    advice = knowledge.model_dump(mode="json")
    if handling == "clarify":
        known_text = " ".join([*ctx.all_user_statements, ctx.effective_env])
        tried_actions = extract_tried_actions(ctx.all_user_statements)
        normalized_missing: list[str] = []
        for raw_field in knowledge.missing_information:
            raw_q = quality_question([raw_field])
            norm_q = normalize_connection_clarification(
                raw_q,
                category=query.category,
                known_text=known_text,
            )
            normalized_missing.append(norm_q if norm_q != raw_q else raw_field)
        advice["missing_information"] = normalized_missing
        base_msg, is_new_question = _select_clarification_message(
            normalized_missing,
            known_text,
            list(ctx.asked_questions),
            tried_actions,
            last_advice_text=_last_advice_display_text(ctx.last_advice),
            category=query.category,
        )
        if not base_msg:
            return QualityDecision(
                action=QualityAction.HANDOFF,
                branch="B15_EMPTY_CLARIFY_HANDOFF",
                reason="相关规则缺少可核实的澄清条件",
                error_code="",
                safety_risk=False,
                persist_histories=False,
            )
        return QualityDecision(
            action=QualityAction.CLARIFY,
            branch="B16_RULE_CLARIFY",
            message=_with_handoff_suggestion(base_msg, ctx.question_count),
            error_code="",
            append_clarification=base_msg if is_new_question else None,
            advice=advice,
        )

    adapted_reply = adapt_experience_reply(knowledge, query)
    if is_solution_attempted(
        knowledge.answer,
        ctx.attempts,
        adapted_reply,
        user_statements=ctx.all_user_statements,
    ):
        if can_ask_last_result:
            return _make_ask_last_result_decision(
                "B17_ATTEMPTED_SOLUTION_ASK_LAST_RESULT",
                remaining_last_actions,
                ctx.question_count,
                selector_steps=ctx.selector_unconfirmed_steps,
            )
        base_msg = "刚才给你的排查步骤先不用重复试了，目前没有其他可直接套用的安全方案。"
        if ctx.question_count < SUGGEST_HANDOFF_FROM:
            base_msg += "需要我帮你转人工继续看看吗？"
        return QualityDecision(
            action=QualityAction.OFFER_HANDOFF,
            branch="B18_ATTEMPTED_SOLUTION_OFFER_HANDOFF",
            message=_with_handoff_suggestion(base_msg, ctx.question_count),
            error_code="",
            advice=advice,
        )

    if not adapted_reply:
        if knowledge.data_origin == "ragflow_retrieval":
            return QualityDecision(
                action=QualityAction.HANDOFF,
                branch="B19_EMPTY_RAG_REPLY_HANDOFF",
                reason="知识缺少可可靠展示的用户排查方案",
                error_code="RAG_REPLY_INVALID",
                safety_risk=False,
                persist_histories=False,
            )
        # 本地摘要已有可直接使用的条件/安全步骤，不额外调用模型。
        adapted_reply = knowledge.answer
    known_text = " ".join(
        part
        for part in (
            sanitized_issue,
            sanitized_env,
            ctx.latest_user,
            *(
                ctx.grounded_user_statements
                if ctx.grounded_user_statements
                else ctx.all_user_statements
            ),
        )
        if part
    )
    if (
        query.category == "mice"
        and not _already_asked_connection(ctx.asked_questions)
        and detect_assumed_unstated_mouse_usb_connection(adapted_reply, known_text)
    ):
        conn_q = build_connection_clarification_question("mice", known_text)
        clarify_advice = {
            **advice,
            "customer_reply": "",
            "source": {**(advice.get("source") or {}), "handling": "clarify"},
            "missing_information": [conn_q],
        }
        return QualityDecision(
            action=QualityAction.CLARIFY,
            branch="B16_RULE_CLARIFY",
            message=_with_handoff_suggestion(conn_q, ctx.question_count),
            error_code="",
            reset_advice=prior_advice_superseded,
            append_clarification=conn_q,
            advice=clarify_advice,
            result_extras={
                "clarification_reason": "unstated_mouse_connection_usb_only",
                "missing_slot": "connection",
                "missing_information": [conn_q],
            },
            diagnostic=(
                "rag_diagnostic",
                {
                    "stage": "reply_downgraded_to_clarify",
                    "chunk_id": knowledge.id,
                    "handling": "clarify",
                    "failure_reasons": ["UNSTATED_MOUSE_CONNECTION_USB_ONLY"],
                },
            ),
        )
    advice["customer_reply"] = adapted_reply
    return QualityDecision(
        action=QualityAction.ADVISE,
        branch="B20_ADVISE",
        message=_with_handoff_suggestion(adapted_reply, ctx.question_count),
        error_code="",
        advice=advice,
        new_advice_entries=(knowledge.answer, adapted_reply),
    )


def _validate_quality_order_binding(
    state: dict[str, Any],
    context: Any,
    config: Any,
    binding: str,
    category: str,
    order_repository,
    issue_repository,
) -> str | None:
    """校验待绑定订单的来源、当前归属与商品品类；通过返回 None，失败返回稳定错误码。"""
    if not binding or order_repository is None:
        return None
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
    user = context.user_id if isinstance(context, ToolContext) else None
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
                    row.get("order_id") == binding and row.get("source") == "owned_order_query"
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
        config=config,
    )
    if owned is None:
        return error_code
    prefix = {"headphones": "HP-P-", "mice": "MS-P-", "keyboards": "KB-P-"}[category]
    if not any(item.product_id.startswith(prefix) for item in owned.items):
        return "ORDER_PRODUCT_MISMATCH"
    return None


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
        category: Literal["headphones", "mice", "keyboards"],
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

        仅支持category/issue/environment/order_id/is_question/new_issue六个参数，不接受
        issue_id或null；可选字符串无值请留空""或省略，environment不超过200字。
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
        order_error = _validate_quality_order_binding(
            state,
            runtime.context,
            runtime.config,
            binding,
            category,
            order_repository,
            issue_repository,
        )
        if order_error is not None:
            decision = decide_quality_action(QualityDecisionContext(order_error_code=order_error))
            return command(
                runtime,
                {},
                ToolResult.failure(decision.error_code or order_error, decision.message),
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

        history = {k: list(v) for k, v in state.get("support_advice_history", {}).items()}
        env_history = dict(state.get("support_environment_history", {}))
        clarification_history, flags_history, visible_asked, active_flags = (
            extract_clarification_and_flags(state, key)
        )
        prev_key = runtime.state.get("support_problem_key")
        switched_problem = bool(prev_key and prev_key != key) or new_issue
        latest_user = query.original_statements[-1] if query.original_statements else ""
        previous_env = "" if new_issue else env_history.get(key, "")
        env_snapshot = (
            snapshot
            if not switched_problem and _snapshot_matches_category(snapshot, query.category)
            else None
        )
        snapshot_user_texts = (
            tuple(
                str(e.get("payload", {}).get("text") or "")
                for e in (snapshot or {}).get("events", ())
                if e.get("kind") in {"statement", "supplement", "feedback", "correction"}
                and e.get("payload", {}).get("text")
            )
            if not switched_problem and not new_issue and snapshot
            else ()
        )
        same_active_problem = bool(prev_key) and not switched_problem and not new_issue
        if same_active_problem:
            reset_idx = -1
            for idx, msg in enumerate(state["messages"]):
                if (isinstance(msg, ToolMessage) and msg.name == "end_support_session") or (
                    isinstance(msg, AIMessage) and msg.text.startswith("本次咨询已结束。")
                ):
                    reset_idx = idx
            problem_user_texts = tuple(
                m.text
                for m in state["messages"][reset_idx + 1 :]
                if isinstance(m, HumanMessage) and m.text
            )
        else:
            problem_user_texts = (latest_user,) if latest_user else ()
        grounded_user_statements = tuple(
            dict.fromkeys(
                part
                for part in (
                    *snapshot_user_texts,
                    *problem_user_texts,
                )
                if part
            )
        )
        grounded_user_text = " ".join(grounded_user_statements)
        raw_current_env = query.environment
        effective_env = _merge_problem_environment(
            previous_env, raw_current_env, env_snapshot, latest_user=latest_user
        )
        sanitized_issue, effective_env = _sanitize_ungrounded_mouse_context(
            query, effective_env, grounded_user_text
        )
        if effective_env:
            env_history[key] = effective_env
        elif key in env_history:
            env_history.pop(key, None)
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
        last_advice = {} if switched_problem else dict(state.get("support_advice") or {})
        last_advice_text = _last_advice_display_text(last_advice)
        prior_superseded = is_prior_advice_connection_superseded(
            last_advice_text, latest_user, raw_current_env
        )
        if prior_superseded:
            latest_mode = (
                authoritative_connection_mode(latest_user)
                or authoritative_connection_mode(raw_current_env)
            )
            if latest_mode == "bluetooth":
                attempts = [item for item in attempts if not advice_is_usb_or_wired_only(item)]
            elif latest_mode == "usb_wired":
                attempts = [item for item in attempts if not advice_is_bluetooth_only(item)]
            if not has_known_system(effective_env) and has_known_system(grounded_user_text):
                os_tokens = strip_connection_tokens(
                    extract_explicit_environment(grounded_user_text), mode="all"
                )
                if os_tokens and os_tokens.casefold() not in effective_env.casefold():
                    effective_env = f"{os_tokens} {effective_env}".strip()[:200]
                    env_history[key] = effective_env
        query = query.model_copy(
            update={
                "issue": sanitized_issue,
                "environment": effective_env,
                "attempted_solutions": attempts,
                "last_displayed_advice": "" if prior_superseded else last_advice_text,
            }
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
        fast_safety_handoff = bool(
            isinstance(runtime.context, ToolContext) and runtime.context.fast_safety_handoff
        )

        def apply_decision(decision: QualityDecision) -> Command:
            if decision.diagnostic is not None:
                diag_name, diag_payload = decision.diagnostic
                emit_diagnostic(diag_name, diag_payload, config=runtime.config)
            if not decision.preserve_error_code and decision.error_code is not None:
                state["support_error_code"] = decision.error_code
            if decision.action == QualityAction.HANDOFF:
                return handoff(
                    runtime,
                    state,
                    decision.reason,
                    safety_risk=decision.safety_risk,
                )
            if decision.append_clarification:
                clarification_history[key] = [*visible_asked, decision.append_clarification]
            if decision.add_flags:
                flags_history[key] = set(active_flags) | set(decision.add_flags)
            if decision.new_advice_entries:
                history[key] = list(dict.fromkeys([*attempts, *decision.new_advice_entries]))
            is_advice = decision.action == QualityAction.ADVISE
            result = {
                "action": "advice" if is_advice else "clarification",
                "message": decision.message,
                "request_count": state["support_question_count"],
                **decision.result_extras,
                **(decision.advice or {}),
            }
            update_fields: dict[str, Any] = {
                "support_phase": "advised" if is_advice else "awaiting_information",
                "support_result": result,
                "support_advice": (
                    decision.advice
                    if is_advice
                    else ({} if decision.reset_advice else last_advice)
                ),
            }
            if decision.persist_histories:
                update_fields.update(
                    support_advice_history=history,
                    support_environment_history=env_history,
                    support_clarification_history=clarification_history,
                    support_flags=flags_history,
                )
            state.update(update_fields)
            return command(
                runtime,
                state,
                ToolResult(ok=True, data=result),
                allow_advice_write=allow_advice_write,
            )

        pre_ctx = QualityDecisionContext(
            retrieved=False,
            query=query,
            question_count=state["support_question_count"],
            has_cached_handoff=bool(
                state.get("support_handoff_history", {}).get(f"quality:{key}")
            ),
            conflict_fields=tuple(snapshot["conflicts"])
            if snapshot and snapshot.get("conflicts")
            else (),
            effective_env=effective_env,
            current_turn_env=raw_current_env,
            attempts=tuple(attempts),
            latest_user=latest_user,
            all_user_statements=all_user_statements,
            grounded_user_statements=grounded_user_statements,
            safety_risk=safety_risk,
            fast_safety_handoff=fast_safety_handoff,
            last_advice=last_advice,
            asked_questions=visible_asked,
            flags=active_flags,
        )
        pre_decision = decide_quality_action(pre_ctx)
        if pre_decision.action != QualityAction.RETRIEVE:
            return apply_decision(pre_decision)

        state["support_error_code"] = ""
        knowledge = None
        retrieval_error_code = None
        rag_decision = None
        selector_feedback = None
        selector_unconfirmed: tuple[str, ...] = ()
        selector_clarify_q = ""
        selector_clarify_slot = None
        try:
            knowledge = repository.find(query)
        except Exception as exc:
            retrieval_error_code = rag_error_code(exc)
            rag_decision = getattr(exc, "rag_decision", None)
            selector_feedback = getattr(exc, "rag_last_advice_feedback", None)
            selector_unconfirmed = tuple(getattr(exc, "rag_unconfirmed_steps", ()) or ())
            selector_clarify_q = str(getattr(exc, "rag_clarifying_question", "") or "")
            selector_clarify_slot = getattr(exc, "rag_clarifying_slot", None)
        else:
            if knowledge is not None:
                selector_feedback = getattr(knowledge, "selection_feedback", None)
                selector_unconfirmed = tuple(
                    getattr(knowledge, "selection_unconfirmed_steps", ()) or ()
                )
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

        post_decision = decide_quality_action(
            replace(
                pre_ctx,
                retrieved=True,
                knowledge=knowledge,
                retrieval_error_code=retrieval_error_code,
                rag_decision=rag_decision,
                selector_last_advice_feedback=selector_feedback,
                selector_unconfirmed_steps=selector_unconfirmed,
                selector_clarifying_question=selector_clarify_q,
                selector_clarifying_slot=selector_clarify_slot,
            )
        )
        return apply_decision(post_decision)

    @tool("handoff_to_human")
    def handoff_to_human(
        reason: str,
        runtime: ToolRuntime[ToolContext],
        topic: Literal["auto", "quality", "return"] = "auto",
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
        latest_user = next(
            (m.text for m in reversed(state.get("messages", [])) if isinstance(m, HumanMessage)),
            "",
        )
        if selected == "return":
            order_ref = state.get("return_order_id", "")
            reason_ref = state.get("return_reason", "")
            if order_ref or reason_ref:
                state["support_issue"] = f"退货订单={order_ref}；原因={reason_ref}"
            else:
                state["support_issue"] = latest_user or args.reason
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
