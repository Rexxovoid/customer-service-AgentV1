import json
import re
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from typing import Literal
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, uuid5

from langchain.tools import ToolRuntime, tool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.types import Command

from orderagent.integrations.handoff import HandoffGateway
from orderagent.integrations.ragflow import (
    RAG_ERROR_MESSAGES,
    rag_error_code,
    sanitize_policy_text,
)
from orderagent.integrations.returns import ReturnGateway
from orderagent.repositories.after_sales_repository import AfterSalesRepository
from orderagent.repositories.order_repository import OrderRepository
from orderagent.schemas.order_schema import StoredOrder, ToolContext, ToolResult
from orderagent.schemas.return_schema import (
    RETURN_COMPLETED_STATUSES,
    RETURN_PROCESSING_STATUSES,
    ReturnLinkRequest,
    ReturnLinkResponse,
    ReturnOperation,
    ReturnQuery,
)
from orderagent.schemas.support_schema import ReportedFact, SupportQuery
from orderagent.tools.session_policy import (
    AUTO_HANDOFF_FROM,
    HANDOFF_SUGGESTION,
    SUGGEST_HANDOFF_FROM,
    advance_question,
)
from orderagent.tools.support_tools import support_reply, transfer_support

CST = timezone(timedelta(hours=8))

_REASON_REPLACE_HARD_BLOCK_RE = re.compile(
    r"(?:不要|别|不用|不必|并非|不是)(?:把)?(?:这次|本次)?(?:退货|申请)?原因(?:改|换|变更|修改)|"
    r"(?:他说|她说|别人说|有人说|朋友说|引用|举例)"
)
_REASON_REPLACE_QUOTE_CHAR_RE = re.compile(r"[“”‘’「」『』\"']")
_EXPLICIT_REASON_REPLACE_RE = re.compile(
    r"(?:(?:退货|申请)?原因|理由)?(?:改为|改成|换成|换为|变更为|修改为|更改为|改写成)|"
    r"(?:修改|更改|变更|换一下|改一下)(?:这次|本次|该)?(?:申请|退货原因|原因)|"
    r"(?:按|按照|用|以).{1,24}(?:这个原因|作为(?:新的?)?(?:退货)?原因|办理)"
)


def _resolve_reason_update_quote(latest_user: str, reason: str, reason_quote: str) -> str | None:
    """校验本轮明确修改退货原因的原文依据，防止引用/否定误改，同时容忍模型省略中间字段。"""
    src = (latest_user or "").strip()
    new_reason = (reason or "").strip()
    quote = (reason_quote or "").strip()
    if not src or not new_reason or _REASON_REPLACE_HARD_BLOCK_RE.search(src):
        return None
    if quote and quote in src and new_reason in quote:
        return quote
    if new_reason not in src or _REASON_REPLACE_QUOTE_CHAR_RE.search(src):
        return None
    if quote and quote in src:
        q_idx = src.find(quote)
        r_idx = src.find(new_reason)
        if q_idx != -1 and r_idx != -1:
            start = min(q_idx, r_idx)
            end = max(q_idx + len(quote), r_idx + len(new_reason))
            span = src[start:end]
            if _EXPLICIT_REASON_REPLACE_RE.search(span) or _EXPLICIT_REASON_REPLACE_RE.search(src):
                return span[:500]
    if not _EXPLICIT_REASON_REPLACE_RE.search(src):
        return None
    if quote:
        segments = [
            seg.strip() for seg in re.split(r"[：:，,。！？!?;；\s]+", quote) if seg.strip()
        ]
        if not segments or not any(seg in src for seg in segments):
            return None
    return src[:500]


def _format_missing_questions(items: list[str]) -> str:
    """合并多项待补充问题，去掉项尾标点以免出现“？、”并保留问句或句末标点。"""
    cleaned: list[str] = []
    has_question = False
    for raw in items:
        text = raw.strip()
        if not text:
            continue
        if text.rstrip("。").endswith(("？", "?")):
            has_question = True
        stripped = text.rstrip("？?。").strip()
        if stripped:
            cleaned.append(stripped)
    if not cleaned:
        return ""
    return "、".join(cleaned) + ("？" if has_question else "。")


def return_handoff(
    state: dict,
    context: ToolContext | None,
    thread_id: str,
    gateway: HandoffGateway,
    reason: str = "同一退货问题第6次有效求解仍未解决或用户明确要求人工",
) -> dict:
    """将达到次数阈值或明确要求人工的退货诉求交接，保留订单和原因摘要。"""
    issue = (
        f"退货订单={state.get('return_order_id') or '未提供'}；"
        f"原因={state.get('return_reason') or '未提供'}"
    )
    update = transfer_support(
        {**state, "support_issue": issue},
        context,
        thread_id,
        reason + "；" + issue,
        gateway,
        topic="return",
    )
    return {**update, "support_issue": issue, "return_stage": "handoff"}


def check_return_operation(
    order: StoredOrder, context: ToolContext, store: AfterSalesRepository, now: datetime
) -> tuple[str, str, ReturnOperation | None]:
    """核验当前订单幂等状态；只接受可信记录，用户文本和RAG不能写入退货终态。

    调用方须先通过find_owned定位订单；本函数再次核对用户，防止误传他人订单。
    返回new/reuse/pending/blocked/expired，不负责判断质量或生成入口。
    """
    if order.user_id != context.user_id:
        return "blocked", "订单不存在或不属于当前用户。", None
    operation = store.get_return_operation(context.user_id, order.id)
    if operation and (operation.user_id != context.user_id or operation.order_id != order.id):
        raise ValueError("退货记录身份不一致")
    statuses = {
        order.order_status.casefold(),
        order.after_sales_status.casefold(),
        store.get_status(context.user_id, order.id).casefold(),
    }
    if operation:
        statuses.add(operation.status)
    if statuses & RETURN_COMPLETED_STATUSES:
        return "blocked", "该订单已退货或已退款，拒绝重复办理退货。", operation
    if statuses & (RETURN_PROCESSING_STATUSES | {"processing"}):
        return "pending", "该订单已有退货/退款正在处理中，不重复发起。", operation
    if operation:
        if operation.status == "failed":
            return "pending", "退货入口明确失败，请后台核查或联系人工，不自动重试。", operation
        if operation.status in {"creating", "uncertain"}:
            return "pending", "该订单的退货操作正在执行或结果待核查，不重复调用接口。", operation
        response = operation.response
        if response is None or response.expires_at is None:
            return "pending", "已有退货记录，但入口结果无法核实，请通过后台核查。", operation
        if response.expires_at.tzinfo is None or response.expires_at <= now:
            return "expired", "原退货入口已过期，不重复创建，请通过后台查看原申请。", operation
        return "reuse", "复用该订单已有入口，不重复办理。", operation
    if statuses & {"已提供退货测试入口", "已提供退货入口", "退货操作待核查"}:
        return "pending", "已有旧版退货入口记录但无可核验响应，请后台核查，不重复创建。", None
    return "new", "尚无退货操作，可继续按用户描述查询规则。", None


def validate_return_link(
    response: ReturnLinkResponse, operation: ReturnOperation, gateway: ReturnGateway, now: datetime
) -> None:
    """验证新生成或复用的入口身份、域名、模拟标记和有效期，失败时禁止展示链接。"""
    parsed = urlsplit(response.url or "")
    if (
        response.status != "ready"
        or response.request_id != operation.request_id
        or response.order_id != operation.order_id
        or response.user_id != operation.user_id
        or response.expires_at is None
        or response.expires_at.tzinfo is None
        or response.expires_at <= now
        or response.simulated != operation.simulated
        or parsed.scheme != "https"
        or parsed.hostname not in gateway.allowed_hosts
        or parsed.username
        or parsed.password
        or parsed.port not in {None, 443}
    ):
        raise ValueError("退货入口响应不合法")


def create_return_tool(
    repository: OrderRepository,
    gateway: ReturnGateway,
    handoff_gateway: HandoffGateway,
    self_service_entry: str,
    *,
    clock: Callable[[], datetime] | None = None,
    rule_repository=None,
) -> BaseTool:
    """创建官方退货工具；依赖可替换平台接口和可注入时钟，不执行真实退款。"""

    @tool("handle_return")
    def handle_return(
        runtime: ToolRuntime[ToolContext],
        order_id: str = "",
        reason: str = "",
        request_human: bool = False,
        is_return_request: bool = True,
        new_issue: bool = False,
        target_product_id: str = "",
        turn_kind: Literal[
            "request", "provide_information", "confirm", "progress", "policy_question"
        ] = "request",
        reported_facts: list[ReportedFact] | None = None,
        reason_update: Literal["keep", "replace", "uncertain"] = "keep",
        reason_quote: str = "",
        category: Literal["headphones", "mice", "keyboards"] | None = None,
    ) -> Command:
        """处理明确退货、退货信息补充及规则咨询；无需先查订单或强制质量排查。

        order_id仅用用户已提供/确认的订单；reason仅核心原因，缺失可留空，由工具补问。
        target_product_id选择订单内目标商品，多商品先确认；不把多个型号、日期拼入reason。
        turn_kind：request明确申请/重申，provide_information补信息，confirm确认，progress查进度，policy_question问规则。
        仅request令is_return_request=true；其余false，不计次数。仅明确新独立问题才new_issue=true，不确定先问。
        reported_facts含field/value/status/逐字quote，status为explicit/missing/ambiguous/conflict；value来自用户原文。
        型号用product_model，激活activation，磨损wear，购买时例外确认exception_acknowledgement，店铺承诺store_promise；商品ID只用target_product_id，不放other。
        同单同问题仅重申退货时不必重传事实；历史症状须引用含该症状的真实历史原文，不能用退货意图充当症状证据。
        relation描述陈述关系：supplement补充/新增可共存症状，correction纠正，new_problem新独立问题，uncertain关系不明。
        correction的quote须来自本轮；多个旧症状时用replaces_quote选择被纠正原文。日期/资格差异不能仅以文字不同判冲突。
        明确修改申请原因用reason_update=replace、reason填新原因、reason_quote逐字引用本轮修改意图与原因；不确定用uncertain。
        补症状默认reason_update=keep，不替换申请原因；修改申请用provide_information，不代表确认，不设new_issue。
        purchase_date/receipt_date/notice_date不可替代；仅symptom可填normalized_description用于检索，不补造资格。
        category仅用于无订单的规则咨询，缺失先补问；有订单以归属校验后的订单品类为准。咨询不创建申请。request_human仅明确人工请求为true。
        工具校验可信身份、归属、确认绑定及幂等；无规则/冲突/异常人工，缺必要信息先补问。
        规则支持后须确认“确认退货 订单号”，允许首尾空白及单个句末。 . ！ !。
        引用、否定或混杂指令不执行。
        格式错误仍填confirm且不重写原消息/原因；有效确认有待确认记录时可能由框架直接路由本工具。
        不传user_id、runtime、状态、URL或计数；不与其他工具并行。当前只生成模拟入口，不批准退货或执行退款。
        """
        args = ReturnQuery(
            order_id=order_id,
            reason=reason,
            request_human=request_human,
            is_return_request=is_return_request,
            new_issue=new_issue,
            target_product_id=target_product_id,
            turn_kind=turn_kind,
            reported_facts=reported_facts or [],
            reason_update=reason_update,
            reason_quote=reason_quote,
            category=category,
        )
        # 原因修订/关系待澄清不能借new_issue清零；新增症状本身也不是独立问题。
        symptom_relations = [f.relation for f in args.reported_facts if f.field == "symptom"]
        new_issue = (
            args.new_issue
            and args.reason_update == "keep"
            and not any(f.relation in {"correction", "uncertain"} for f in args.reported_facts)
            and (not symptom_relations or "new_problem" in symptom_relations)
        )
        state = dict(runtime.state)
        previous_order = state.get("return_order_id", "")
        switching = bool(args.order_id and previous_order and args.order_id != previous_order)
        current_order = args.order_id or previous_order
        current_reason = args.reason or (
            "" if switching or new_issue else state.get("return_reason", "")
        )
        if not switching and not new_issue and state.get("return_has_request"):
            current_reason = state.get("return_reason") or args.reason
        update = {
            "return_order_id": current_order,
            "return_reason": current_reason,
            "return_error_code": "",
        }
        user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        latest = user_messages[-1] if user_messages else None
        latest_user = latest.text.strip() if latest else ""
        normalized_confirmation = (
            latest_user[:-1] if latest_user.endswith(("。", ".", "！", "!")) else latest_user
        )
        confirmation_attempt = args.turn_kind == "confirm" or (
            state.get("return_stage") == "awaiting_confirmation" and "确认退货" in latest_user
        )
        facts = {} if switching or new_issue else dict(state.get("return_reported_facts", {}))
        fact_diagnostics = []
        invalid_fact = False
        information_history = list(state.get("return_information_history", []))
        pending_information = (
            {} if switching or new_issue else dict(state.get("return_information_pending", {}))
        )
        pending_reason = (
            False if switching or new_issue else state.get("return_reason_update_pending", False)
        )
        reason_replaced_this_turn = False
        if args.reason_update == "keep" and args.reason_quote and args.reason_quote in latest_user:
            pending_reason = False
        if args.reason_update == "uncertain":
            pending_reason = True
        elif args.reason_update == "replace":
            resolved_reason_quote = (
                _resolve_reason_update_quote(latest_user, args.reason, args.reason_quote)
                if latest
                else None
            )
            if latest and resolved_reason_quote:
                reason_event = {
                    "kind": "reason_update",
                    "order_id": current_order,
                    "before": state.get("return_reason", ""),
                    "after": args.reason,
                    "quote": resolved_reason_quote,
                    "message_id": latest.id,
                    "source": "user_statement",
                    "verified": False,
                }
                if not any(
                    event.get("kind") == "reason_update"
                    and event.get("message_id") == latest.id
                    and event.get("after") == args.reason
                    for event in information_history
                ):
                    information_history.append(reason_event)
                current_reason = args.reason
                update["return_reason"] = current_reason
                pending_reason = False
                reason_replaced_this_turn = True
            else:
                invalid_fact = True
                pending_reason = True
                fact_diagnostics.append({"field": "reason", "change": "unsupported_reason_update"})
        new_pending_fields: set[str] = set()
        for fact in args.reported_facts:
            source = next(
                (m for m in reversed(user_messages) if fact.quote and fact.quote in m.text), None
            )
            if source is None:
                invalid_fact = True
                fact_diagnostics.append({"field": fact.field, "change": "unsupported_quote"})
                continue
            previous_fact = facts.get(fact.field)
            if (
                fact.field == "symptom"
                and fact.status == "explicit"
                and previous_fact
                and previous_fact.get("status") == "explicit"
                and fact.value == previous_fact.get("value")
                and fact.value not in fact.quote
                and current_reason == state.get("return_reason")
                and previous_fact.get("quote")
                and fact.value in previous_fact["quote"]
                and any(previous_fact["quote"] in m.text for m in user_messages)
            ):
                # 同一申请重申时沿用已有可核对症状，不将退货意图改写成新症状。
                # 换单/新问题已清空facts；新的资格事实不适用此分支。
                fact_diagnostics.append({"field": "symptom", "change": "reused_supported_symptom"})
                continue
            raw_value = fact.value
            search_description = fact.normalized_description if fact.field == "symptom" else ""
            if fact.field == "symptom" and fact.value and fact.value not in fact.quote:
                # 兼容旧症状参数：原文仍用quote，概括只作为检索提示，不用于条件绑定。
                raw_value = fact.quote
                search_description = search_description or fact.value
            if fact.status == "explicit" and (not raw_value or raw_value not in fact.quote):
                invalid_fact = True
                fact_diagnostics.append({"field": fact.field, "change": "unsupported_value"})
                continue
            # 症状可共存；仅显式纠正选择旧陈述，不以新旧字符串不同判症状冲突。
            fact_key = (
                "other:" + sha256(raw_value.encode("utf-8")).hexdigest()[:24]
                if fact.field == "other"
                else fact.field
            )
            same_field = [(k, v) for k, v in facts.items() if v.get("field") == fact.field]
            if fact.field == "symptom":
                matches = [(k, v) for k, v in same_field if v.get("value") == raw_value]
                if fact.relation == "correction":
                    if not same_field and source is latest and not fact.replaces_quote:
                        matches = []
                    else:
                        matches = [
                            (k, v)
                            for k, v in same_field
                            if not fact.replaces_quote or v.get("quote") == fact.replaces_quote
                        ]
                        if source is not latest or len(matches) != 1:
                            pending_information[fact.field] = {
                                "reason": "correction_target_uncertain"
                            }
                            new_pending_fields.add(fact.field)
                            fact_diagnostics.append(
                                {"field": "symptom", "change": "correction_target_uncertain"}
                            )
                            continue
                if matches:
                    fact_key = matches[0][0]
                elif same_field:
                    fact_key = "symptom:" + sha256(raw_value.encode("utf-8")).hexdigest()[:24]
            previous_fact = facts.get(fact_key)
            if fact.relation == "uncertain":
                pending_information[fact.field] = {"reason": "information_relation_uncertain"}
                new_pending_fields.add(fact.field)
                fact_diagnostics.append(
                    {"field": fact.field, "change": "information_relation_uncertain"}
                )
                continue
            correction = fact.relation == "correction" and source is latest
            if source is latest:
                pending_information.pop(fact.field, None)
            if (
                previous_fact
                and previous_fact.get("status") in {"ambiguous", "conflict"}
                and fact.status == "explicit"
                and source is not latest
            ):
                fact_diagnostics.append(
                    {
                        "field": fact.field,
                        "status": previous_fact["status"],
                        "change": "awaiting_current_user_clarification",
                    }
                )
                continue
            facts[fact_key] = {
                **fact.model_dump(),
                "value": raw_value,
                "normalized_description": search_description,
                "source": "user_statement",
                "message_id": source.id,
                "verified": False,
            }
            if (
                fact.field not in {"other", "symptom"}
                and previous_fact
                and previous_fact["status"] == "explicit"
                and fact.status == "explicit"
                and previous_fact["value"] != raw_value
                and not correction
            ):
                # 非同文不等于语义矛盾：保留两个陈述，默认待澄清；不同ISO日期可确定不一致。
                facts[fact_key]["status"] = "ambiguous"
                if fact.field in {"purchase_date", "receipt_date", "notice_date"}:
                    try:
                        before_date = datetime.strptime(previous_fact["value"], "%Y-%m-%d").date()
                        after_date = datetime.strptime(raw_value, "%Y-%m-%d").date()
                        if before_date != after_date:
                            facts[fact_key]["status"] = "conflict"
                    except ValueError:
                        pass
                facts[fact_key]["previous_value"] = previous_fact["value"]
            if source is latest:
                history_event = {
                    "kind": "fact",
                    "order_id": current_order,
                    "field": fact.field,
                    "relation": fact.relation,
                    "before": previous_fact,
                    "after": dict(facts[fact_key]),
                    "message_id": source.id,
                    "source": "user_statement",
                    "verified": False,
                }
                if history_event not in information_history:
                    information_history.append(history_event)
            fact_diagnostics.append(
                {
                    "field": fact.field,
                    "input_status": fact.status,
                    "status": facts[fact_key]["status"],
                    "previous_status": previous_fact.get("status") if previous_fact else None,
                    "change": "statement_corrected"
                    if correction
                    else "same_field_value_changed"
                    if "previous_value" in facts[fact_key]
                    else "repeated"
                    if previous_fact
                    else "added",
                }
            )
        if reason_replaced_this_turn and "symptom" not in new_pending_fields:
            pending_information.pop("symptom", None)
        statements = (
            [] if switching or new_issue else list(state.get("return_original_statements", []))
        )
        if latest_user and (not statements or statements[-1] != latest_user):
            statements.append(latest_user)
        target = args.target_product_id or (
            "" if switching else state.get("return_target_product_id", "")
        )
        update.update(
            return_reported_facts=facts,
            return_fact_diagnostics=fact_diagnostics,
            return_original_statements=statements[-20:],
            return_target_product_id=target,
            return_information_history=information_history,
            return_reason_update_pending=pending_reason,
            return_information_pending=pending_information,
        )
        previous_business = {
            k: {"value": v["value"], "status": v["status"]}
            for k, v in state.get("return_reported_facts", {}).items()
        }
        current_business = {
            k: {"value": v["value"], "status": v["status"]} for k, v in facts.items()
        }
        changed = (
            switching
            or new_issue
            or current_reason != state.get("return_reason", "")
            or target != state.get("return_target_product_id", "")
            or previous_business != current_business
        )
        update["return_application_revision"] = state.get("return_application_revision", 0) + int(
            changed
        )
        if changed or pending_reason or pending_information:
            update["return_confirmation_payload"] = {}
        has_request = (not switching and state.get("return_has_request", False)) or (
            args.is_return_request and args.turn_kind == "request"
        )
        update["return_has_request"] = has_request
        update.update(
            advance_question(
                state,
                "return",
                current_order or "__unbound__",
                new_issue=new_issue,
                countable=is_return_request
                and args.turn_kind == "request"
                and not confirmation_attempt,
            )
        )
        for event in information_history:
            if latest and event.get("message_id") == latest.id:
                event["problem_key"] = update["return_problem_key"]
        entry = {"count": update["return_request_count"]}
        update["support_handoff"] = {}
        combined = {**state, **update}
        thread_id = runtime.config.get("configurable", {}).get("thread_id", "")

        def finish(message: str, stage: str, *, ok: bool = True, **details) -> Command:
            """把确定的用户回复和状态作为官方Command返回，不再让模型续写解释。"""
            if SUGGEST_HANDOFF_FROM <= entry["count"] < AUTO_HANDOFF_FROM and stage != "handoff":
                message += HANDOFF_SUGGESTION
            if (
                current_order
                and has_request
                and args.turn_kind != "policy_question"
                and isinstance(runtime.context, ToolContext)
                and (
                    state.get("return_stage")
                    or (args.is_return_request and latest_user != f"确认退货 {current_order}")
                )
                and getattr(repository, "after_sales", None)
                and repository.find_owned(current_order, runtime.context.user_id)
            ):
                progress = {
                    "collecting": "退货申请待补充",
                    "guided": "退货申请待核查",
                    "awaiting_confirmation": "退货申请待确认",
                    "link_ready": "已提供退货测试入口",
                    "handoff": "退货已转人工（模拟）",
                    "rejected": "退货请求被拒绝",
                }[stage]
                repository.after_sales.record(
                    runtime.context.user_id, current_order, progress, runtime.tool_call_id
                )
            data = {
                "action": "return_result",
                "message": message,
                "request_count": entry["count"],
                "code": update.get("return_error_code") or None,
                **details,
            }
            result = ToolResult(ok=ok, data=data)
            return Command(
                update={
                    **update,
                    "return_stage": stage,
                    "return_result": data,
                    "messages": [
                        ToolMessage(
                            content=result.model_dump_json(),
                            artifact=result.model_dump(mode="json"),
                            tool_call_id=runtime.tool_call_id,
                            name="handle_return",
                            status="success" if ok else "error",
                        )
                    ],
                }
            )

        def handoff(reason: str = "同一退货问题第6次有效求解仍未解决") -> Command:
            """达到计数阈值或明确请求时复用现有交接接口。"""
            nonlocal update
            update = {
                **update,
                **return_handoff(
                    {**combined, **update}, runtime.context, thread_id, handoff_gateway, reason
                ),
            }
            update["return_error_code"] = (update.get("support_handoff") or {}).get(
                "code"
            ) or update.get("return_error_code", "")
            merged = {**combined, **update}
            return finish(
                support_reply(merged), "handoff", ok=merged.get("support_phase") == "transferred"
            )

        if not isinstance(runtime.context, ToolContext):
            return finish(
                "缺少可信用户身份，无法核查退货订单。" + self_service_entry, "guided", ok=False
            )
        prior_stage = None if switching or new_issue else state.get("return_stage")
        if args.request_human:
            return handoff("用户明确要求人工")
        if args.turn_kind == "policy_question":
            policy_category = args.category
            if current_order:
                policy_order = repository.find_owned(current_order, runtime.context.user_id)
                if policy_order is None:
                    return finish(
                        "订单不存在或不属于当前用户。", "guided", ok=False, code="ORDER_NOT_FOUND"
                    )
                prefixes = {item.product_id.split("-", 1)[0] for item in policy_order.items}
                policy_category = (
                    {"HP": "headphones", "MS": "mice", "KB": "keyboards"}.get(next(iter(prefixes)))
                    if len(prefixes) == 1
                    else None
                )
            if not policy_category:
                return finish("请说明要咨询的商品品类；规则咨询不代表申请退货。", "guided")
            policy_question_text = latest_user
            if args.reason and args.reason not in latest_user:
                policy_question_text = (
                    f"{args.reason}；{latest_user}" if latest_user else args.reason
                )
            try:
                rule = (
                    rule_repository.find(
                        SupportQuery(
                            category=policy_category,
                            task="return_policy",
                            issue=f"退货规则与适用条件：{policy_question_text}"[:500],
                            original_statements=[latest_user],
                        )
                    )
                    if rule_repository
                    else None
                )
            except Exception as exc:
                update["return_error_code"] = (
                    str(exc) if str(exc) in RAG_ERROR_MESSAGES else "KNOWLEDGE_SERVICE_ERROR"
                )
                return handoff("退货规则咨询无法可靠处理")
            if rule is None:
                return handoff("未找到适用退货规则")
            policy_reply = (
                sanitize_policy_text(rule.customer_reply)
                if (rule.customer_reply or "").strip()
                else ""
            ) or sanitize_policy_text(rule.answer)
            if not policy_reply:
                update["return_error_code"] = "RAG_REPLY_INVALID"
                return handoff("退货规则内容不可可靠展示")
            # 仅知识咨询，不写订单进度，不把guided当作已申请。
            return finish(
                "退货规则说明（未申请退货）：" + policy_reply, "guided", rule_source=rule.source
            )
        if not has_request:
            return finish(
                "尚未收到明确退货申请，不创建入口。如需退货请明确说明订单和原因。"
                + self_service_entry,
                "guided",
            )
        missing = [
            label
            for label, value in (("订单号", current_order), ("退货原因", current_reason))
            if not value
        ]
        if missing:
            if entry["count"] >= AUTO_HANDOFF_FROM or prior_stage == "handoff":
                return handoff()
            return finish(
                "办理退货还需补充："
                + "、".join(missing)
                + "。如希望自行申请，"
                + self_service_entry,
                "collecting",
                missing_fields=missing,
            )
        order = repository.find_owned(current_order, runtime.context.user_id)
        if order is None:
            return finish(
                "订单不存在或不属于当前用户，无法核查退货。" + self_service_entry,
                "guided",
                ok=False,
                code="ORDER_NOT_FOUND",
            )
        now = clock() if clock is not None else datetime.now(CST)
        store = getattr(repository, "after_sales", None)
        if store is None:
            return handoff("缺少持久退货记录，无法确保幂等")
        try:
            action, explanation, existing = check_return_operation(
                order, runtime.context, store, now
            )
        except Exception:
            return handoff("退货记录无法核实，停止自动办理以防重复操作")
        if action == "blocked":
            return finish(explanation, "rejected", ok=False, code="RETURN_ALREADY_COMPLETED")

        def not_actionable() -> Command:
            """已有处理中或入口过期：说明原因并给自助入口，不创建新入口。"""
            return finish(
                explanation + self_service_entry,
                "guided",
                ok=False,
                code="RETURN_IN_PROGRESS" if action == "pending" else "RETURN_LINK_EXPIRED",
            )

        if action not in {"new", "reuse"}:
            return not_actionable()
        if invalid_fact:
            return finish(
                "部分信息缺少可核对的用户原文，请重新说明相关条件。",
                "collecting",
                code="UNSUPPORTED_USER_FACT",
            )
        if pending_reason or pending_information:
            return finish(
                "请确认这次是在补充已有问题、纠正之前的描述，还是修改本次退货原因；"
                "如修改，请说明新的退货原因。当前未执行退货操作。",
                "collecting",
                missing_fields=["本轮信息与当前申请的关系"],
            )
        selected_items = (
            [item for item in order.items if item.product_id == target] if target else order.items
        )
        if len(selected_items) != 1:
            fact_diagnostics.append(
                {
                    "field": "target_product_id",
                    "change": "not_matched"
                    if target and not selected_items
                    else "ambiguous_match"
                    if target
                    else "selection_required",
                    "candidate_items": len(order.items),
                }
            )
            return finish(
                "商品ID未匹配或目标尚未明确。请从该订单中选择要退货的商品ID："
                + "、".join(dict.fromkeys(item.product_id for item in order.items))
                + "。",
                "collecting",
                missing_fields=["目标商品"],
                items=[item.model_dump() for item in order.items],
            )
        target = selected_items[0].product_id
        update["return_target_product_id"] = target
        for event in information_history:
            if latest and event.get("message_id") == latest.id:
                event["product_id"] = target
        uncertain = [
            key for key, fact in facts.items() if fact["status"] in {"ambiguous", "conflict"}
        ]
        if uncertain:
            labels = {
                "symptom": "故障表现",
                "purchase_date": "购买时间",
                "receipt_date": "签收时间",
                "notice_date": "提出退货的时间",
                "condition": "商品状态",
                "exception": "适用例外",
                "product_model": "商品型号",
                "activation": "激活情况",
                "wear": "使用磨损情况",
                "exception_acknowledgement": "购买时的例外确认",
                "store_promise": "店铺承诺",
                "other": "尚未分类的补充信息",
            }
            questions = []
            for key in uncertain:
                fact = facts[key]
                fact_diagnostics.append(
                    {
                        "field": fact.get("field", key),
                        "status": fact["status"],
                        "change": "awaiting_clarification",
                    }
                )
                label = labels.get(fact.get("field", key), "补充信息")
                if fact.get("previous_value"):
                    questions.append(
                        f"{label}的两次描述不同：先前为“{fact['previous_value']}”，"
                        f"后来为“{fact['value']}”。请明确哪一项准确。"
                    )
                else:
                    questions.append(f"{label}“{fact['value']}”还不够明确，请具体说明。")
            return finish(
                "需要核对以下信息：\n" + "\n".join(questions),
                "collecting",
                missing_fields=uncertain,
            )
        # 只对用户逐字提供的ISO日期做确定性一致性检查；不把模糊自然语言换算为日期。
        dates = {}
        for key in ("purchase_date", "receipt_date", "notice_date"):
            fact = facts.get(key)
            if fact and fact["status"] == "explicit":
                try:
                    dates[key] = datetime.strptime(fact["value"], "%Y-%m-%d").date()
                except ValueError:
                    pass
        date_conflict = any(value > now.date() for value in dates.values())
        date_conflict = (
            date_conflict
            or (
                "purchase_date" in dates
                and "receipt_date" in dates
                and dates["purchase_date"] > dates["receipt_date"]
            )
            or (
                "receipt_date" in dates
                and "notice_date" in dates
                and dates["receipt_date"] > dates["notice_date"]
            )
        )
        if date_conflict:
            return finish(
                "日期存在未来时间或先后矛盾，请核对购买、签收和退货通知日期。",
                "collecting",
                code="DATE_CONFLICT",
            )

        def show_link(operation: ReturnOperation) -> Command:
            """统一展示经过验证的原入口或新入口，不把入口生成描述为退货完成。"""
            response = operation.response
            validate_return_link(response, operation, gateway, now)
            prefix = "【模拟退货】" if response.simulated else ""
            notice = (
                "此为测试链接，不可提交真实平台申请。"
                if response.simulated
                else "请进入平台核对后自行提交。"
            )
            return finish(
                prefix
                + "根据用户描述及适用规则提供申请入口："
                + response.url
                + "\n"
                + notice
                + "仅提供入口，不代表申请已提交、质量已鉴定、退货获批或退款完成。",
                "link_ready",
                rule_supported=True,
                url=response.url,
                simulated=response.simulated,
                request_id=response.request_id,
                expires_at=response.expires_at.isoformat(),
            )

        if (
            entry["count"] >= AUTO_HANDOFF_FROM or prior_stage == "handoff"
        ) and not confirmation_attempt:
            return handoff()
        if action == "reuse":
            try:
                return show_link(existing)
            except Exception:
                return handoff("已存退货入口响应无法验证，禁止重复创建")
        if action != "new":
            return not_actionable()
        business_facts = {
            key: {"value": fact["value"], "status": fact["status"]} for key, fact in facts.items()
        }
        binding = {
            "order_id": current_order,
            "product_id": target,
            "reason": current_reason,
            "facts": business_facts,
        }
        if "revision" in state.get("return_confirmation_payload", {}):
            binding["revision"] = update["return_application_revision"]
        binding_unchanged = state.get("return_confirmation_payload") == binding
        if (
            prior_stage == "awaiting_confirmation"
            and binding_unchanged
            and normalized_confirmation != f"确认退货 {current_order}"
        ):
            if confirmation_attempt:
                return finish(
                    "确认格式未通过校验，未生成入口。请单独回复以下指令（允许末尾一个句号或感叹号）：\n"
                    f"确认退货 {current_order}",
                    "awaiting_confirmation",
                    code="RETURN_CONFIRMATION_INVALID",
                )
        if entry["count"] >= AUTO_HANDOFF_FROM or prior_stage == "handoff":
            return handoff()
        confirmed = (
            prior_stage == "awaiting_confirmation"
            and normalized_confirmation == f"确认退货 {current_order}"
            and current_order == previous_order
            and current_reason == state.get("return_reason")
            and binding_unchanged
        )
        if rule_repository is None:
            return handoff("未配置可用的售后规则知识库")
        if rule_repository is not None:
            product_ids = [item.product_id.upper() for item in selected_items]
            category = (
                "headphones"
                if all(value.startswith("HP-P-") for value in product_ids)
                else "mice"
                if all(value.startswith("MS-P-") for value in product_ids)
                else "keyboards"
                if all(value.startswith("KB-P-") for value in product_ids)
                else None
            )
            if category is None:
                return finish(
                    "订单品类无法自动匹配规则，请通过后台核查。" + self_service_entry,
                    "guided",
                    ok=False,
                )
            try:
                rule = rule_repository.find(
                    SupportQuery(
                        category=category,
                        issue=f"退货规则与适用条件：用户报告：{current_reason[:470]}",
                        environment=selected_items[0].name[:200],
                        task="return",
                        reported_facts=[
                            {
                                key: value
                                for key, value in fact.items()
                                if key != "normalized_description"
                            }
                            for fact in facts.values()
                        ],
                        search_description="；".join(
                            fact.get("normalized_description", "")
                            for fact in facts.values()
                            if fact["field"] == "symptom"
                        )[:500],
                        original_statements=list(
                            dict.fromkeys(
                                [fact["quote"] for fact in facts.values()] + statements[-2:]
                            )
                        ),
                    )
                )
            except Exception as exc:
                code = rag_error_code(exc)
                update["return_error_code"] = code
                return handoff(f"{code}：{RAG_ERROR_MESSAGES.get(code, '售后规则知识服务异常')}")
            if rule and rule.source.get("handling") == "clarify" and rule.missing_information:
                return finish(
                    "已找到相关退货规则，还需补充："
                    + _format_missing_questions(rule.missing_information),
                    "collecting",
                    missing_fields=rule.missing_information,
                )
            if rule is None or rule.source.get("handling") != "return_eligible":
                update["return_error_code"] = "KNOWLEDGE_NO_RETURN_RULE"
                return handoff("未命中适用退货方案或规则不支持自动处理")
            update["return_rule_source"] = rule.model_dump(mode="json")
        if not confirmed:
            update["return_confirmation_payload"] = {
                "order_id": current_order,
                "product_id": target,
                "reason": current_reason,
                "facts": business_facts,
                "revision": update["return_application_revision"],
            }
            return finish(
                f"请确认是否为订单 {current_order} 的商品 {target} 申请退货，"
                f"原因：{current_reason}。"
                f"\n如确认，请单独回复以下指令：\n确认退货 {current_order}"
                "\n目前仅登记待确认引导，未生成链接或提交申请，仍未完成售后；如不退货可直接说明。",
                "awaiting_confirmation",
            )
        request = ReturnLinkRequest(
            request_id="RETURN-"
            + uuid5(
                NAMESPACE_URL,
                json.dumps([runtime.context.user_id, current_order], ensure_ascii=False),
            ).hex,
            order_id=current_order,
            user_id=runtime.context.user_id,
            reason=current_reason,
        )
        operation = ReturnOperation(
            user_id=runtime.context.user_id,
            order_id=current_order,
            request_id=request.request_id,
            status="creating",
            simulated=getattr(gateway, "simulated", True),
        )
        try:
            claimed = store.claim_return_operation(operation)
        except Exception:
            return handoff("无法原子检查退货记录，禁止调用创建接口")
        if not claimed:
            try:
                action, explanation, existing = check_return_operation(
                    order, runtime.context, store, now
                )
                if action == "reuse":
                    return show_link(existing)
                return finish(
                    explanation,
                    "rejected" if action == "blocked" else "guided",
                    ok=False,
                    code="RETURN_ALREADY_COMPLETED"
                    if action == "blocked"
                    else "RETURN_IN_PROGRESS",
                )
            except Exception:
                return handoff("并发退货结果无法核实，停止重复调用")
        try:
            response = ReturnLinkResponse.model_validate(gateway.create_link(request, now))
            if (
                response.status == "error"
                and response.request_id == operation.request_id
                and response.user_id == operation.user_id
                and response.order_id == operation.order_id
                and response.simulated == operation.simulated
            ):
                store.update_return_operation(operation.model_copy(update={"status": "failed"}))
                return finish(
                    "退货入口生成失败：接口明确返回失败，已登记，不自动重试。" + self_service_entry,
                    "guided",
                    ok=False,
                    code="RETURN_CREATE_FAILED",
                )
            validate_return_link(response, operation, gateway, now)
            completed = operation.model_copy(update={"status": "link_ready", "response": response})
            store.update_return_operation(completed)
        except Exception:
            # 接口可能已经执行，不能删除占用后盲目重试；即使记录更新失败也保留creating。
            try:
                store.update_return_operation(operation.model_copy(update={"status": "uncertain"}))
            except Exception:
                pass
            return finish(
                "退货入口生成失败或结果无法确认，已保留待核查记录，不重复办理。"
                + self_service_entry,
                "guided",
                ok=False,
                code="RETURN_RESULT_UNCERTAIN",
            )
        return show_link(completed)

    return handle_return
