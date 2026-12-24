"""工具批次预检与依赖摘要；不调用工具、不拆批、不重排、不创建执行器。"""

import hashlib
import json
import re

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import ValidationError

from orderagent.tools.issue_event_policy import validate_issue_event

POLICY_VERSION = "tool-execution-v2"
STATEFUL = frozenset(
    {
        "record_issue_memory",
        "query_quality_support",
        "handle_return",
        "handoff_to_human",
        "end_support_session",
    }
)
BUSINESS = STATEFUL - {"record_issue_memory"}
MEMORY_ATTEMPTS = frozenset(
    {
        "saved",
        "already_saved",
        "write_failed",
        "not_saved",
        "needs_clarification",
    }
)
POLICY_REJECTION_CODES = frozenset(
    {
        "INVALID_ARGUMENTS",
        "TOOL_ALREADY_COMPLETED",
        "DUPLICATE_TOOL_CALL",
        "TOOL_PARALLEL_CONFLICT",
        "TOOL_DEPENDENCY_REQUIRED",
        "TOOL_BATCH_REJECTED",
        "UNKNOWN_TOOL",
    }
)
# 对模型暴露的公共参数白名单；仅用于参数纠错提示，避免泄露 SupportQuery 等内部上下文字段。
_TOOL_PUBLIC_FIELDS: dict[str, tuple[str, ...]] = {
    "query_quality_support": (
        "category",
        "issue",
        "environment",
        "order_id",
        "is_question",
        "new_issue",
    ),
    "recall_issue_memory": ("issue_id",),
    "record_issue_memory": (
        "issue_id",
        "text",
        "quote",
        "event_type",
        "relation",
        "association_quote",
    ),
    "handoff_to_human": ("reason", "topic", "request_human"),
    "end_support_session": (),
}


def _invalid_arguments_message(tool_name: str, schema, fields: list[dict]) -> str:
    """生成清晰、脱敏的参数修正提示，明确列出合法字段与类型要求以防模型重复试错。"""
    allowed = _TOOL_PUBLIC_FIELDS.get(tool_name, tuple(schema.model_fields))
    error_types = {item.get("type", "") for item in fields}
    hints: list[str] = ["请修正字段格式；不要删除合法订单或来源。"]
    if "extra_forbidden" in error_types:
        if allowed:
            hints.append(f"存在未声明参数，本工具仅允许字段：{', '.join(allowed)}。")
        else:
            hints.append("本工具不接受任何参数。")
    if "string_type" in error_types:
        hints.append('字符串字段请传文本，可选字段无值请留空""或省略，勿传 null。')
    if "bool_type" in error_types:
        hints.append("布尔字段请传 true 或 false。")
    if "literal_error" in error_types:
        if tool_name == "query_quality_support":
            hints.append("category 仅支持 headphones、mice、keyboards。")
        elif tool_name == "handoff_to_human":
            hints.append("topic 仅支持 auto、quality、return。")
    if "string_too_long" in error_types:
        hints.append("部分文本字段超过长度上限（如 environment≤200字、issue≤500字），请精简。")
    if "missing" in error_types:
        hints.append("缺少必填字段，请补齐后重试。")
    if tool_name == "query_quality_support" and "extra_forbidden" not in error_types:
        hints.append(
            f"允许字段：{', '.join(allowed)}；category 仅限 headphones/mice/keyboards，"
            '可选字符串无值留空""或省略，勿传 issue_id 或 null。'
        )
    return "".join(hints)


def turn_tool_state(state) -> dict:
    """统计本轮工具执行与重复失败状态（仅读取当前 HumanMessage 之后消息，不跨轮复用）。"""
    messages = state.get("messages") or []
    index = next(
        (i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], HumanMessage)), -1
    )
    rounds: list[tuple[AIMessage, list[tuple[dict, ToolMessage, dict]]]] = []
    call_to_round: dict[str, tuple[int, dict]] = {}
    has_mutating_execution = False
    has_readonly_success = False
    for message in messages[index + 1 :]:
        if isinstance(message, AIMessage) and message.tool_calls:
            round_idx = len(rounds)
            rounds.append((message, []))
            for call in message.tool_calls:
                call_to_round[call["id"]] = (round_idx, call)
        elif isinstance(message, ToolMessage) and message.tool_call_id in call_to_round:
            round_idx, call = call_to_round[message.tool_call_id]
            payload = tool_payload(message)
            rounds[round_idx][1].append((call, message, payload))
            err_code = (payload.get("error") or {}).get("code") or payload.get("code") or ""
            if message.name in STATEFUL:
                if err_code not in POLICY_REJECTION_CODES:
                    has_mutating_execution = True
            elif payload.get("ok") is True:
                has_readonly_success = True

    completed = [(ai, items) for ai, items in rounds if items]
    tool_rounds = len(completed)
    last_round_failed = False
    last_round_tool = None
    if completed:
        _, last_items = completed[-1]
        last_round_tool = last_items[-1][0]["name"]
        last_round_failed = all(
            msg.status == "error" or payload.get("ok") is False for _, msg, payload in last_items
        )

    # 统计尾连续同工具 INVALID_ARGUMENTS 次数。
    consecutive_invalid_tool = None
    consecutive_invalid_count = 0
    for _, items in reversed(completed):
        invalid_tools = [
            call["name"]
            for call, _, payload in items
            if (payload.get("error") or {}).get("code") == "INVALID_ARGUMENTS"
        ]
        if not invalid_tools:
            break
        tool_name = invalid_tools[0]
        if consecutive_invalid_tool is None:
            consecutive_invalid_tool = tool_name
            consecutive_invalid_count = 1
        elif tool_name == consecutive_invalid_tool:
            consecutive_invalid_count += 1
        else:
            break

    # 统计本轮 recall_issue_memory 读取与重复无进展次数。
    recall_total_rounds = 0
    recall_succeeded = False
    recall_redundant_rounds = 0
    seen_recall_targets: set[str] = set()
    for _, items in completed:
        recall_items = [item for item in items if item[0]["name"] == "recall_issue_memory"]
        if not recall_items:
            continue
        recall_total_rounds += 1
        round_redundant = False
        for call, _, payload in recall_items:
            err_code = (payload.get("error") or {}).get("code") or ""
            target_id = str((call.get("args") or {}).get("issue_id") or "").strip()
            if err_code == "TOOL_ALREADY_COMPLETED" or target_id in seen_recall_targets:
                round_redundant = True
            if payload.get("ok") is True:
                recall_succeeded = True
                seen_recall_targets.add(target_id)
                data = payload.get("data") or {}
                if not target_id:
                    issues = data.get("issues") or []
                    if (
                        len(issues) == 1
                        and isinstance(issues[0], dict)
                        and issues[0].get("id")
                        and "events" in issues[0]
                    ):
                        seen_recall_targets.add(str(issues[0]["id"]).strip())
        if round_redundant:
            recall_redundant_rounds += 1

    # 统计尾连续整轮被策略拒绝的轮数（允许前置依赖恢复，防无限循环撞递归上限）。
    consecutive_rejected_rounds = 0
    for _, items in reversed(completed):
        if all(
            ((payload.get("error") or {}).get("code") or "") in POLICY_REJECTION_CODES
            for _, _, payload in items
        ):
            consecutive_rejected_rounds += 1
        else:
            break

    suppress_recall_tool = recall_succeeded and (
        recall_redundant_rounds >= 1 or recall_total_rounds >= 3
    )
    break_reason = None
    break_tool = None
    if consecutive_invalid_count >= 2 and consecutive_invalid_tool:
        break_reason = "repeated_invalid_arguments"
        break_tool = consecutive_invalid_tool
    elif recall_redundant_rounds >= 2:
        break_reason = "repeated_memory_recall"
        break_tool = "recall_issue_memory"
    elif consecutive_rejected_rounds >= 4:
        break_reason = "repeated_tool_rejections"
        break_tool = last_round_tool
    elif tool_rounds >= 5 and last_round_failed:
        break_reason = "recursion_guard"
        break_tool = last_round_tool

    return {
        "has_mutating_execution": has_mutating_execution,
        "has_readonly_success": has_readonly_success,
        "tool_rounds": tool_rounds,
        "last_round_failed": last_round_failed,
        "last_round_tool": last_round_tool,
        "consecutive_invalid_tool": consecutive_invalid_tool,
        "consecutive_invalid_count": consecutive_invalid_count,
        "recall_total_rounds": recall_total_rounds,
        "recall_succeeded": recall_succeeded,
        "recall_redundant_rounds": recall_redundant_rounds,
        "consecutive_rejected_rounds": consecutive_rejected_rounds,
        "suppress_recall_tool": suppress_recall_tool,
        "break_reason": break_reason,
        "break_tool": break_tool,
    }


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def tool_call_key(call):
    return _digest([call["name"], call["args"]])


def tool_payload(message):
    """仅解码官方工具结果，未知格式留空；不修复或解释模型JSON。"""
    if isinstance(message.artifact, dict):
        return message.artifact
    try:
        value = json.loads(message.content)
        return value if isinstance(value, dict) else {}
    except (TypeError, ValueError):
        return {}


def refresh_dependencies(state, context, thread_id):
    """从当前消息的实际工具结果推进阶段，旧用户／线程／消息的标志不复用。"""
    messages = state["messages"]
    index = next(
        (i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], HumanMessage)), -1
    )
    current = messages[index] if index >= 0 else None
    scope = _digest(
        [
            getattr(context, "user_id", None),
            thread_id,
            current.id if current else None,
            current.text if current else None,
        ]
    )
    old = state.get("tool_execution", {})
    previous = old if old.get("scope_id") == scope else {}
    evidence_start = previous.get("evidence_start", index)
    if old and not previous and current and old.get("message_id") == current.id:
        evidence_start = len(messages) - 1
    result = {
        "policy_version": POLICY_VERSION,
        "scope_id": scope,
        "message_id": current.id if current else None,
        "evidence_start": evidence_start,
        "requirements": previous.get("requirements", []),
        "target_key": previous.get("target_key"),
        "next_tools": [],
        "stage": "ready",
        "history_status": "not_attempted",
        "history_target": "unknown",
        "memory_status": "not_attempted",
        "memory_saved": False,
        "order_status": "not_attempted",
        "known_issue_ids": [context.issue_id] if getattr(context, "issue_id", None) else [],
    }
    barrier = max(
        (
            i
            for i, m in enumerate(messages)
            if any(r["since"] == m.id for r in result["requirements"])
        ),
        default=evidence_start,
    )
    barrier = max(barrier, evidence_start)
    calls = {}
    observations = []
    snapshot = None
    for pos, message in enumerate(messages[index + 1 :], index + 1):
        if isinstance(message, AIMessage):
            calls.update({c["id"]: (c, pos) for c in message.tool_calls})
        elif isinstance(message, ToolMessage) and message.tool_call_id in calls:
            call, call_pos = calls[message.tool_call_id]
            if call["name"] != message.name:
                continue
            payload = tool_payload(message)
            observations.append((call, call_pos, payload))
            if call_pos <= barrier:
                continue
            if message.name == "recall_issue_memory" and (
                payload.get("ok") is True or payload.get("code") == "ISSUE_MEMORY_UNAVAILABLE"
            ):
                result["history_status"] = "read" if payload.get("ok") is True else "failed"
                data = payload.get("data") or {}
                candidates = data.get("issues", [])
                order_candidates = data.get("orders", [])
                result["known_issue_ids"] = sorted(
                    set(result["known_issue_ids"])
                    | {c["id"] for c in candidates if c.get("id")}
                    | ({data["id"]} if data.get("id") else set())
                )
                result["history_target"] = (
                    "single"
                    if data.get("id")
                    else (
                        "ambiguous"
                        if len(candidates) > 1 or len(order_candidates) > 1
                        else ("single" if candidates or order_candidates else "none")
                    )
                )
                if result["history_status"] == "failed":
                    result["history_target"] = "unknown"
                if data.get("id"):
                    snapshot = data
                elif len(data.get("issues", [])) == 1:
                    snapshot = data["issues"][0]
            if (
                message.name == "record_issue_memory"
                and payload.get("memory_status") in MEMORY_ATTEMPTS
            ):
                result["memory_status"] = payload["memory_status"]
                result["memory_saved"] = payload.get("ok") is True and payload["memory_status"] in {
                    "saved",
                    "already_saved",
                }
                if result["memory_saved"] and payload.get("issue_id"):
                    result["known_issue_ids"].append(payload["issue_id"])
            if (
                message.name == "query_order"
                and payload.get("ok") is not None
                and not (payload.get("error") or {})
                .get("code", "")
                .startswith(("TOOL_", "INVALID_", "DUPLICATE_"))
            ):
                result["order_status"] = "completed" if payload.get("ok") is True else "failed"
    for requirement in result["requirements"]:
        start = next(
            (i for i, m in enumerate(messages) if m.id == requirement["since"]), len(messages)
        )
        done = False
        for call, pos, payload in observations:
            if pos <= start or call["name"] != requirement["tool"]:
                continue
            if requirement["tool"] == "recall_issue_memory":
                done = (
                    payload.get("ok") is True or payload.get("code") == "ISSUE_MEMORY_UNAVAILABLE"
                )
            elif requirement["tool"] == "record_issue_memory":
                args = call["args"]
                done = (
                    payload.get("memory_status") in MEMORY_ATTEMPTS
                    and args.get("event_type", "statement")
                    == requirement.get("event_type", "statement")
                    and (
                        not requirement.get("issue_id")
                        or requirement["issue_id"]
                        in {args.get("issue_id"), payload.get("issue_id")}
                    )
                )
            else:
                error = (payload.get("error") or {}).get("code", "")
                done = payload.get("ok") is not None and not error.startswith(
                    ("TOOL_", "INVALID_", "DUPLICATE_")
                )
            if done:
                break
        if not done:
            result["next_tools"] = [requirement["tool"]]
            result["stage"] = (
                "awaiting_history"
                if requirement["tool"] == "recall_issue_memory"
                else (
                    "awaiting_memory"
                    if requirement["tool"] == "record_issue_memory"
                    else "awaiting_order"
                )
            )
            if (
                requirement["tool"] == "record_issue_memory"
                and result["history_target"] == "ambiguous"
            ):
                result["next_tools"].append("recall_issue_memory")
            break
    # 明确指向历史已解决问题的复发先读取，不让模型把查单与读历史无效地混在同批。
    if (
        current
        and not result["next_tools"]
        and result["history_status"] == "not_attempted"
        and re.search(
            r"(?:上次|之前|先前|此前).{0,20}(?:解决|恢复|好了).{0,20}(?:又|再次|复发)", current.text
        )
    ):
        result.update(stage="awaiting_history", next_tools=["recall_issue_memory"])
    # 有实际解决历史才允许复发；这只是依赖控制，不替代事件校验或授权。
    if snapshot is None and getattr(context, "issue_id", None):
        snapshot = {"id": context.issue_id, "provided_solutions": []}
    if (
        not result["next_tools"]
        and current
        and snapshot
        and result["memory_status"] == "not_attempted"
    ):
        for kind, relation in (
            ("correction", "correction"),
            ("feedback", "same"),
            ("reopen", "recurrence"),
        ):
            checked = validate_issue_event(current.text, current.text, kind, relation, snapshot)
            if checked["validated_event_type"] == kind:
                result.update(stage="awaiting_memory", next_tools=["record_issue_memory"])
                break
    return result


def evaluate_batch(state, context, thread_id, schemas):
    """整批决定在副作用前固定；允许批次仍由官方ToolNode执行。"""
    decision = refresh_dependencies(state, context, thread_id)
    last = state["messages"][-1]
    calls = last.tool_calls if isinstance(last, AIMessage) else []
    decision.update(
        batch_id=last.id,
        allowed=True,
        errors={},
        tool_names=[c["name"] for c in calls],
        call_keys={c["id"]: tool_call_key(c) for c in calls},
    )
    validated = {}

    def reject(code, message, next_tools=None):
        decision.update(
            allowed=False, errors={c["id"]: {"code": code, "message": message} for c in calls}
        )
        if next_tools is not None:
            decision["next_tools"] = next_tools
            decision["stage"] = (
                {
                    "recall_issue_memory": "awaiting_history",
                    "record_issue_memory": "awaiting_memory",
                    "query_order": "awaiting_order",
                }.get(next_tools[0], "ready")
                if next_tools
                else "ready"
            )
        return decision

    if len({c["id"] for c in calls}) != len(calls):
        return reject("DUPLICATE_TOOL_CALL", "本批调用标识重复，尚未执行，请重新组织调用。")
    for call in calls:
        schema = schemas.get(call["name"])
        if schema is None:
            decision["errors"][call["id"]] = {
                "code": "UNKNOWN_TOOL",
                "message": "请使用已注册工具。",
            }
            continue
        try:
            validated[call["id"]] = schema.model_validate(call["args"]).model_dump(mode="json")
        except (ValidationError, TypeError, ValueError) as exc:
            safe_fields = set(schema.model_fields) | {
                "user_id",
                "runtime",
                "context",
                "password",
                "api_key",
                "field",
                "value",
                "quote",
                "status",
                "relation",
                "normalized_description",
                "replaces_quote",
                "issue_id",
                "memory_id",
            }
            fields = (
                [
                    {
                        "field": ".".join(
                            str(v)
                            if isinstance(v, int) and 0 <= v < 1000 or v in safe_fields
                            else "<extra_field>"
                            for v in e["loc"]
                        ),
                        "type": e["type"],
                    }
                    for e in exc.errors(include_input=False, include_context=False)
                ][:10]
                if (isinstance(exc, ValidationError))
                else []
            )
            decision["errors"][call["id"]] = {
                "code": "INVALID_ARGUMENTS",
                "message": _invalid_arguments_message(call["name"], schema, fields),
                "fields": fields,
            }
    if decision["errors"]:
        decision["allowed"] = False
        for call in calls:
            decision["errors"].setdefault(
                call["id"],
                {"code": "TOOL_BATCH_REJECTED", "message": "同批其他调用不合法，整批尚未执行。"},
            )
        return decision
    if not calls:
        return decision
    fingerprints = [_digest([c["name"], validated[c["id"]]]) for c in calls]
    if len(set(fingerprints)) != len(calls):
        return reject("DUPLICATE_TOOL_CALL", "本批有相同调用，尚未执行，请只提交一次。")
    # 本轮成功结果不可因同批其他失败而被重复执行；新用户消息仍可重新查询。
    current_id = decision["message_id"]
    start = max(
        decision["evidence_start"],
        next((i for i, m in enumerate(state["messages"]) if m.id == current_id), -1),
    )
    issued = {}
    recalled_issue_ids: set[str] = set()
    for m in state["messages"][start + 1 :]:
        if isinstance(m, AIMessage):
            issued.update({c["id"]: c for c in m.tool_calls})
        elif isinstance(m, ToolMessage) and m.tool_call_id in issued:
            prior = issued[m.tool_call_id]
            payload = tool_payload(m)
            if m.name == prior["name"] and payload.get("ok") is True:
                previous_args = (
                    schemas[prior["name"]].model_validate(prior["args"]).model_dump(mode="json")
                )
                if m.name == "recall_issue_memory":
                    prior_id = (previous_args.get("issue_id") or "").strip()
                    recalled_issue_ids.add(prior_id)
                    if not prior_id:
                        issues = (payload.get("data") or {}).get("issues") or []
                        if (
                            len(issues) == 1
                            and isinstance(issues[0], dict)
                            and issues[0].get("id")
                            and "events" in issues[0]
                        ):
                            recalled_issue_ids.add(str(issues[0]["id"]).strip())
                if (
                    _digest([prior["name"], previous_args]) in fingerprints
                    and m.name not in STATEFUL
                ):
                    return reject(
                        "TOOL_ALREADY_COMPLETED",
                        "本轮已有成功结果，请使用原结果，不要重复执行成功项。",
                    )
    for call in calls:
        if call["name"] == "recall_issue_memory":
            req_id = (validated[call["id"]].get("issue_id") or "").strip()
            if req_id in recalled_issue_ids:
                return reject(
                    "TOOL_ALREADY_COMPLETED",
                    "本轮已读取过该历史记录（含事件与已给方案），"
                    "请直接使用已有结果继续记录反馈或调用业务工具，不要重复读取。",
                )
    business = next((c for c in calls if c["name"] in BUSINESS), None)
    target = decision["target_key"]
    if business:
        args = validated[business["id"]]
        keys = {"order_id", "target_product_id", "category", "new_issue"}
        if business["name"] == "handle_return":
            keys |= {"reason", "reported_facts", "reason_update"}
        if args.get("new_issue"):
            keys.add("issue")
        target = _digest([business["name"], {k: args.get(k) for k in sorted(keys)}])
    if (
        business
        and decision["target_key"]
        and target != decision["target_key"]
        and (decision["requirements"] or decision["memory_status"] != "not_attempted")
    ):
        decision["requirements"] = [{"tool": "recall_issue_memory", "since": last.id}]
        decision["target_key"] = target
        return reject(
            "TOOL_DEPENDENCY_REQUIRED",
            "目标或关键参数改变，旧前置结果失效，请重新核对目标。",
            ["recall_issue_memory"],
        )
    if decision["next_tools"] and any(c["name"] not in decision["next_tools"] for c in calls):
        return reject("TOOL_DEPENDENCY_REQUIRED", "请先单独调用前置工具并等待结果，再继续业务。")
    if len(calls) > 1 and any(c["name"] in STATEFUL for c in calls):
        requirements = []
        for name in ("recall_issue_memory", "record_issue_memory"):
            for call in calls:
                if call["name"] == name:
                    requirements.append(
                        {
                            "tool": name,
                            "since": last.id,
                            "event_type": call["args"].get("event_type", "statement"),
                            "issue_id": call["args"].get("issue_id", "")
                            if name == "record_issue_memory"
                            and call["args"].get("issue_id") in decision["known_issue_ids"]
                            else "",
                        }
                    )
        if requirements:
            decision.update(requirements=requirements, target_key=target)
            return reject(
                "TOOL_DEPENDENCY_REQUIRED",
                "历史读取、记忆写入和业务判断须依次单独调用。",
                [requirements[0]["tool"]],
            )
        return reject("TOOL_PARALLEL_CONFLICT", "本批包含共享状态操作，请每次只调用一个。")
    if len(calls) > 1:
        current = state["messages"][start].text.casefold() if start >= 0 else ""
        names = {c["name"] for c in calls}
        if not names <= {
            "query_order",
            "query_products",
            "recommend_products",
            "recall_issue_memory",
        }:
            return reject("TOOL_PARALLEL_CONFLICT", "工具读写性质未声明，请顺序调用。")
        if "query_order" in names and any(
            c["name"] == "recall_issue_memory" and not c["args"].get("issue_id") for c in calls
        ):
            decision["requirements"] = [{"tool": "recall_issue_memory", "since": last.id}]
            return reject(
                "TOOL_DEPENDENCY_REQUIRED",
                "先读取历史列表，再根据实际结果决定是否需要查单。",
                ["recall_issue_memory"],
            )
        if "query_order" in names and ("query_products" in names or "recommend_products" in names):
            dependent = bool(
                re.search(r"订单.{0,30}(?:里的|中的|内的)|其中|里面|买的|买过的", current)
            )
            for call in calls:
                if call["name"] == "query_products":
                    query = call["args"]["query"]
                    literal = re.sub(r"\s+", "", query.casefold()) in re.sub(r"\s+", "", current)
                    if (
                        dependent
                        or not literal
                        or query in {"耳机", "鼠标", "键盘", "headphones", "mice", "keyboards"}
                    ):
                        decision["requirements"] = [{"tool": "query_order", "since": last.id}]
                        return reject(
                            "TOOL_DEPENDENCY_REQUIRED",
                            "商品目标可能依赖本批订单结果，请先单独查订单。",
                            ["query_order"],
                        )
                elif call["name"] == "recommend_products" and dependent:
                    decision["requirements"] = [{"tool": "query_order", "since": last.id}]
                    return reject(
                        "TOOL_DEPENDENCY_REQUIRED",
                        "商品推荐可能依赖本批订单结果，请先单独查订单。",
                        ["query_order"],
                    )
    decision["target_key"] = target
    return decision
