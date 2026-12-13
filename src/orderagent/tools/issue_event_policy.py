"""有限的记忆事件校验及结束前保存；不执行模型或任何售后业务操作。"""

import hashlib
import json
import re
import time

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from orderagent.diagnostics import emit_diagnostic
from orderagent.schemas.order_schema import ToolContext

RESOLUTION_PHRASES = frozenset(
    {
        "已经恢复正常",
        "这个问题解决了",
        "问题已经解决",
        "已经解决了",
        "现在正常了",
        "解决了",
        "已解决",
        "问题解决了",
    }
)
POLICY_VERSION = "issue-event-v1"
# 仓储抛出的可公开写入失败码；其余ValueError统一为ISSUE_MEMORY_WRITE_FAILED。
ISSUE_WRITE_ERROR_CODES = frozenset(
    {"ISSUE_NOT_RESOLVED", "ISSUE_EVENT_KEY_CONFLICT", "ISSUE_ID_REQUIRED"}
)


def memory_event_key(conversation, message_id, kind):
    """消息 ID 只在会话内唯一。无会话的旧调用仍使用原格式。"""
    if not conversation:
        return f"auto:{message_id}:{kind}"
    return "auto-v2:" + json.dumps([conversation, message_id, kind], separators=(",", ":"))


def issue_write_error_code(exc: Exception) -> str:
    """将问题记忆写入异常映射为稳定诊断码，不暴露异常正文。"""
    return str(exc) if str(exc) in ISSUE_WRITE_ERROR_CODES else "ISSUE_MEMORY_WRITE_FAILED"


def validate_issue_event(message, quote, event_type, relation, issue=None):
    """检查明确矛盾及有限表达；不确定时不把受保护事件当作已验证事实。"""
    result = {
        "policy_version": POLICY_VERSION,
        "proposed_event_type": event_type,
        "validated_event_type": None,
        "classification_status": "uncertain",
        "validation_code": None,
        "suggested_event_type": None,
    }
    if event_type == "resolved":
        if message.strip().rstrip("。.!！") not in RESOLUTION_PHRASES:
            result["validation_code"] = "RESOLUTION_CONFIRMATION_REQUIRED"
            return result
    if relation == "recurrence" and issue and issue.get("status") != "user_confirmed_resolved":
        result["validation_code"] = "ISSUE_NOT_RESOLVED"
        return result
    expected = {"correction": "correction", "recurrence": "reopen"}.get(relation)
    if expected and event_type != expected:
        result.update(
            classification_status="rejected",
            validation_code="EVENT_RELATION_CONFLICT",
            suggested_event_type=expected,
        )
        return result
    if (
        (event_type == "correction" and relation != "correction")
        or (event_type == "reopen" and relation != "recurrence")
        or (event_type == "statement" and relation != "new")
    ):
        result.update(classification_status="rejected", validation_code="EVENT_RELATION_CONFLICT")
        return result
    if event_type in {"supplement", "correction", "feedback", "signal", "resolved", "reopen"}:
        if issue is None:
            result["validation_code"] = "ISSUE_ID_REQUIRED"
            return result
    # 检查引用前同一分句的引导语，不能从“他说：我试过了”截出第一人称冒充用户行动。
    prefix = re.split(r"[。！？；;\n]", message[: message.find(quote)])[-1]
    scope = prefix + quote
    non_actual = re.search(
        r"如果|假如|假设|要是|的话|若是|准备|打算|计划|他说|她说|朋友说|别人说|有人说|例如|比如|[“「『\"]",
        scope,
    )
    negated_correction = re.search(r"没说错|没有说错|不是纠正|不是更正|不要纠正|并非纠正", scope)
    correction = (
        None
        if negated_correction
        else re.search(r"说错了|说反了|讲错了|更正|纠正|不是.+而是", quote)
    )
    if event_type in {"statement", "feedback", "correction", "reopen", "signal"} and non_actual:
        result["validation_code"] = "EVENT_NON_ACTUAL_OR_QUOTED"
        return result
    if event_type in {"feedback", "correction", "reopen"} and re.search(
        r"吗|是否|会不会|[？?]", quote
    ):
        result["validation_code"] = "EVENT_CLASSIFICATION_UNCERTAIN"
        return result
    if correction and event_type != "correction":
        result.update(
            classification_status="rejected",
            validation_code="EVENT_CLASSIFICATION_CONFLICT",
            suggested_event_type="correction",
        )
        return result
    if event_type == "correction":
        if not correction or not re.search(
            r"是.+|改成.+|应为.+|更正[为：:].+|纠正[为：:].+", quote
        ):
            result["validation_code"] = "EVENT_CLASSIFICATION_UNCERTAIN"
            return result
        if re.search(r"试过|试了|还没|没有尝试|调到|仍然|还是没用", quote):
            result["validation_code"] = "EVENT_MIXED_QUOTE"
            return result
    if event_type == "feedback":
        if re.search(r"(?:还没|尚未|没有|没)(?:有)?(?:试|尝试|调|换|做|恢复|操作)", scope):
            result.update(
                classification_status="rejected",
                validation_code="EVENT_NOT_ATTEMPTED",
                suggested_event_type="supplement",
            )
            return result
        action = re.search(
            r"试过|试了|尝试过|尝试了|换过|换了|调过|调了|做过|做了|重启过|重启了|恢复过|恢复了"
            r"|(?:已经|已|刚刚?|之前|上次).{0,24}(?:调整|调到|换|重启|恢复|插|连接)"
            r"|(?:把|将).{0,30}(?:调到|调整|换成|拔|插)"
            r"|(?:换|调|重启|插).{0,16}(?:后|以后|之后|还是|仍然|还不|也不|没用)",
            quote,
        )
        outcome = re.search(
            r"没用|无效|未解决|没解决|没有解决|不行|没声|没有声|恢复正常|正常了|好了|改善", quote
        )
        named_action = re.search(
            r"声道|平衡|接口|USB|端口|充电|重启|重置|恢复|换|调整|连接|拔|插", quote
        )
        if (
            not action
            or not outcome
            or (not named_action and len((issue or {}).get("provided_solutions", [])) != 1)
        ):
            result["validation_code"] = "EVENT_FEEDBACK_UNCLEAR"
            return result
    if event_type == "reopen":
        history = (issue or {}).get("events", [])
        resolved = any(
            e["kind"] == "resolved"
            and (
                e["source"] == "user_action"
                or (
                    e["source"] == "user_statement"
                    and e["payload"].get("resolution_validated") is True
                )
            )
            for e in history
        )
        if (issue or {}).get("status") != "user_confirmed_resolved" or not resolved:
            result["validation_code"] = "ISSUE_NOT_RESOLVED"
            return result
        if not re.search(
            r"(?:又|再次|重新).{0,16}(?:出现|发生|没声音|无声|不响|失灵|不行)|复发", quote
        ) or (re.search(r"没有再|没再|不再|没有复发|没复发", scope)):
            result["validation_code"] = "EVENT_RECURRENCE_UNCLEAR"
            return result
    result.update(classification_status="accepted", validated_event_type=event_type)
    return result


def save_resolution_before_end(repository, context, messages, *, config=None):
    """仅为明确解决短句保存当前唯一问题；失败仍由调用方正常结束，不重试业务。"""
    started = time.perf_counter()
    status, code, saved_type, validated_type = "not_applicable", None, None, None
    request_id = ((config or {}).get("metadata") or {}).get("request_id")
    try:
        current = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        if current is None or current.text.strip().rstrip("。.!！") not in RESOLUTION_PHRASES:
            return {"memory_status": status}
        if repository is None or not isinstance(context, ToolContext) or not current.id:
            status, code = "not_saved", "SOURCE_ID_REQUIRED"
            return {"memory_status": status, "code": code}
        user, conversation = context.user_id, context.conversation_id
        target = repository.linked(user, conversation) if conversation else None
        target = target or context.issue_id
        if conversation:
            with repository.connect() as db:
                ids = {
                    r[0]
                    for r in db.execute(
                        "SELECT DISTINCT issue_id FROM issue_events "
                        "WHERE user_id=? AND conversation_id=?",
                        (user, conversation),
                    )
                }
            if len(ids) > 1:
                status, code = "needs_clarification", "ISSUE_ASSOCIATION_AMBIGUOUS"
                return {"memory_status": status, "code": code}
        if not target and not conversation:
            # CLI没有聊天库会话ID时，只认可本线程真实工具结果，不从全用户列表选“最近问题”。
            calls = {c["id"]: c for m in messages if isinstance(m, AIMessage) for c in m.tool_calls}
            targets = set()
            for m in messages:
                if (
                    not isinstance(m, ToolMessage)
                    or m.name not in {"record_issue_memory", "recall_issue_memory"}
                    or calls.get(m.tool_call_id, {}).get("name") != m.name
                ):
                    continue
                try:
                    result = json.loads(m.content)
                except (TypeError, ValueError):
                    continue
                if result.get("ok") is True:
                    candidate = result.get("issue_id") or (result.get("data") or {}).get("id")
                    if candidate:
                        targets.add(candidate)
            if len(targets) == 1:
                target = targets.pop()
        if not target:
            status, code = "needs_clarification", "ISSUE_ASSOCIATION_AMBIGUOUS"
            return {"memory_status": status, "code": code}
        issue = repository.get(user, target)
        key = memory_event_key(conversation, current.id, "resolved")
        digest = hashlib.sha256(current.text.encode()).hexdigest()
        keys = {key, memory_event_key(None, current.id, "resolved")}
        old = next(
            (
                e
                for e in issue["events"]
                if e["conversation_id"] == conversation and e["event_key"] in keys
            ),
            None,
        )
        if old:
            if (
                old["kind"] != "resolved"
                or old["source"] != "user_statement"
                or old["payload"].get("source_message_sha256") != digest
                or old["payload"].get("resolution_validated") is not True
            ):
                status, code = "not_saved", "ISSUE_EVENT_KEY_CONFLICT"
                return {"memory_status": status, "code": code}
            status, saved_type = "already_saved", "resolved"
            validated_type = "resolved"
            return {"memory_status": status, "issue_id": target}
        validation = validate_issue_event(current.text, current.text, "resolved", "same", issue)
        if validation["validation_code"]:
            status, code = "needs_clarification", validation["validation_code"]
            return {"memory_status": status, "code": code}
        validated_type = "resolved"
        repository.append(
            user,
            target,
            "resolved",
            {
                "text": current.text,
                "quote": current.text,
                "verified": False,
                "relation": "same",
                "association_quote": current.text,
                "auto_link": True,
                "resolution_validated": True,
                "source_message_sha256": digest,
                "event_validation": {
                    **validation,
                    "saved_event_type": "resolved",
                    "proposed_event_type": None,
                    "classification_origin": "deterministic_end",
                },
                "request_id": request_id,
            },
            "user_statement",
            key,
            conversation,
            current.id,
        )
        status, saved_type = "saved", "resolved"
        return {"memory_status": status, "issue_id": target}
    except LookupError:
        status, code = "not_saved", "ISSUE_NOT_FOUND"
        return {"memory_status": status, "code": code}
    except ValueError as exc:
        status = "not_saved"
        code = issue_write_error_code(exc)
        return {"memory_status": status, "code": code}
    except Exception:
        status, code = "write_failed", "ISSUE_MEMORY_WRITE_FAILED"
        return {"memory_status": status, "code": code}
    finally:
        emit_diagnostic(
            "memory_diagnostic",
            {
                "operation": "resolve_before_end",
                "policy_version": POLICY_VERSION,
                "status": status,
                "proposed_event_type": None,
                "classification_origin": "deterministic_end",
                "validated_event_type": validated_type,
                "saved_event_type": saved_type,
                "classification_status": "accepted" if validated_type else "uncertain",
                "validation_code": code,
                "request_id": request_id,
                "seconds": time.perf_counter() - started,
            },
            config=config,
        )
