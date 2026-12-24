"""商城、聊天、会话历史与遗忘记忆路由（从 web.py 纯移动拆分，使用官方 FastAPI APIRouter）。"""

import json
import logging
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langsmith import tracing_context
from pydantic import BaseModel, ConfigDict, Field

from orderagent.evaluation.runner import Collector
from orderagent.integrations.handoff import HandoffResponse
from orderagent.repositories.chat_repository import ChatConflict
from orderagent.web_routes import (
    COOKIE_NAME,
    BrowserSession,
    LoginRequest,
    WebRuntime,
    acquire_or_conflict,
    is_cross_site,
)
from orderagent.web_routes.diagnostics import (
    MEMORY_DIAGNOSTIC_FIELDS,
    MODEL_OUTPUT_FIELDS,
    ORDER_SOURCE_FIELDS,
    TOOL_EXECUTION_FIELDS,
    error_metadata,
    event_fields,
    summarize_quality_decision,
    summarize_rag,
    summarize_steps,
)

MAX_ORDER_CARDS = 3
MAX_PRODUCT_CARDS = 2
MAX_CATALOG_HIGHLIGHTS = 6


def load_catalog(path: Path) -> list[dict] | None:
    """读取商城展示用的只读商品目录（WEB-SHOP-01）。

    字段白名单：不含图片外链、源链接或原始归档；价格为历史标价，非当前售价/库存。
    加载失败返回None，只让/api/catalog返回503，不影响聊天启动。
    """
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        items = []
        for row in raw:
            price = row.get("historical_price") or {}
            specs = {
                name: group.get("evidence")[:MAX_CATALOG_HIGHLIGHTS]
                for name, group in (row.get("evidence_groups") or {}).items()
                if isinstance(group, dict) and group.get("evidence")
            }
            items.append(
                {
                    **{
                        k: row[k]
                        for k in ("id", "name", "brand", "model", "category", "category_name")
                    },
                    "description": str(row.get("description") or "")[:600],
                    "historical_price": price.get("amount"),
                    "currency": price.get("currency"),
                    "specs": specs,
                }
            )
        return items
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def _build_product_card(tool_name: str, data: dict) -> dict | None:
    """从单个成功的 query_products / recommend_products 结果提取白名单商品卡片。"""
    if tool_name == "query_products":
        raw_products = data.get("products")
        if not isinstance(raw_products, list) or not raw_products:
            return None
        products = [
            {k: p.get(k) for k in ("id", "name", "brand", "model", "category_name")}
            for p in raw_products[:5]
            if isinstance(p, dict) and p.get("id")
        ]
        if not products:
            return None
        return {
            "type": "products",
            "needs_clarification": bool(data.get("needs_clarification")),
            "total_matches": data.get("total_matches"),
            "notice": data.get("notice"),
            "products": products,
        }
    if tool_name == "recommend_products":
        raw_candidates = data.get("candidates")
        if not isinstance(raw_candidates, list) or not raw_candidates:
            return None
        products = [
            {
                "id": p.get("product_id"),
                "name": p.get("name"),
                "brand": p.get("brand"),
                "model": p.get("model"),
                "category_name": p.get("category_name"),
            }
            for p in raw_candidates[:5]
            if isinstance(p, dict) and p.get("product_id")
        ]
        if not products:
            return None
        total_matches = data.get("total_strict_matches")
        return {
            "type": "products",
            "needs_clarification": False,
            "total_matches": (
                total_matches
                if isinstance(total_matches, int)
                and not isinstance(total_matches, bool)
                and total_matches > 0
                else len(products)
            ),
            "notice": data.get("price_and_stock_notice"),
            "products": products,
        }
    return None


def _dedupe_product_cards(raw_cards: list[dict]) -> list[dict]:
    """跨卡片严格按 product_id 去重并限制最多输出 MAX_PRODUCT_CARDS 张商品卡片。"""
    result: list[dict] = []
    seen_product_ids: set[str] = set()
    for card in raw_cards:
        if len(result) >= MAX_PRODUCT_CARDS:
            break
        unique_products: list[dict] = []
        removed = 0
        for product in card["products"]:
            pid = product.get("id")
            if not pid or pid in seen_product_ids:
                removed += 1
                continue
            seen_product_ids.add(pid)
            unique_products.append(product)
        if not unique_products:
            continue
        total_matches = card["total_matches"]
        if (
            removed > 0
            and isinstance(total_matches, int)
            and not isinstance(total_matches, bool)
        ):
            total_matches = max(len(unique_products), total_matches - removed)
        result.append(
            {
                **card,
                "total_matches": total_matches,
                "products": unique_products,
            }
        )
    return result


def turn_cards(messages, message_id: str) -> list[dict]:
    """从本轮成功的订单/商品工具artifact提取页面卡片字段。

    只读取当前HumanMessage之后、工具ok=True的结构化结果，不解析模型正文；
    订单归属已由query_order校验，失败或无权订单不出卡片。字段白名单，不含user_id。
    若单轮内多步调用了商品查询/推荐工具，仅保留最后一次成功的商品工具批次并严格按 product_id 去重，
    防止已被纠偏覆盖的旧工具候选或重复商品泄漏到页面卡片。
    """
    start = next(
        (
            i
            for i in range(len(messages) - 1, -1, -1)
            if isinstance(messages[i], HumanMessage) and messages[i].id == message_id
        ),
        None,
    )
    if start is None:
        return []

    order_cards: list[dict] = []
    seen_orders: set[str] = set()
    call_to_batch: dict[str, int] = {}
    batch_seq = 0
    has_ai_batches = False
    # 每条记录：(batch_id, card_or_none, applied_category_name)
    product_events: list[tuple[int, dict | None, str | None]] = []

    for message in messages[start + 1 :]:
        if isinstance(message, AIMessage):
            tool_calls = getattr(message, "tool_calls", None) or []
            if tool_calls:
                has_ai_batches = True
                for call in tool_calls:
                    if isinstance(call, dict) and call.get("id"):
                        call_to_batch[call["id"]] = batch_seq
                batch_seq += 1
            continue
        if not isinstance(message, ToolMessage) or message.status == "error":
            continue
        artifact = message.artifact if isinstance(message.artifact, dict) else {}
        data = artifact.get("data") if artifact.get("ok") is True else None
        if not isinstance(data, dict):
            continue
        if message.name == "query_order" and data.get("order_id"):
            order_id = data["order_id"]
            if order_id in seen_orders or len(order_cards) >= MAX_ORDER_CARDS:
                continue
            seen_orders.add(order_id)
            order_cards.append(
                {
                    "type": "order",
                    **{
                        k: data.get(k)
                        for k in (
                            "order_id",
                            "order_status_label",
                            "shipping_status",
                            "logistics_status",
                            "tracking_number",
                            "snapshot_at",
                            "synthetic",
                            "after_sales_progress",
                        )
                    },
                    "items": [
                        {k: item.get(k) for k in ("name", "model", "quantity")}
                        for item in (data.get("items") or [])[:10]
                        if isinstance(item, dict)
                    ],
                }
            )
        elif message.name in {"query_products", "recommend_products"}:
            card = _build_product_card(message.name, data)
            applied = data.get("applied_constraints")
            applied_cat = (
                applied.get("category_name")
                if isinstance(applied, dict) and isinstance(applied.get("category_name"), str)
                else None
            )
            if has_ai_batches:
                call_batch = call_to_batch.get(message.tool_call_id)
                if call_batch is None:
                    call_batch = batch_seq
                    batch_seq += 1
            else:
                call_batch = len(product_events)
            product_events.append((call_batch, card, applied_cat))

    if not product_events:
        return order_cards

    if has_ai_batches:
        # 多轮工具调用中，后一次成功的商品工具批次覆盖前序批次（即使最新批次合法返回 0 候选）。
        latest_batch = max(batch_id for batch_id, _, _ in product_events)
        active_cards = [
            card for batch_id, card, _ in product_events if batch_id == latest_batch and card
        ]
        return order_cards + _dedupe_product_cards(active_cards)

    # 无 AIMessage 上下文（如单测直接传 ToolMessage 列表）时：同品类后发覆盖前发。
    kept: list[tuple[frozenset[str], dict]] = []
    for _, card, applied_cat in product_events:
        if card is None:
            if applied_cat:
                kept = [(cats, c) for cats, c in kept if applied_cat not in cats]
            else:
                kept = []
            continue
        cat_sig = frozenset(
            p["category_name"] for p in card["products"] if p.get("category_name")
        )
        if cat_sig:
            kept = [(cats, c) for cats, c in kept if cats != cat_sig]
        kept.append((cat_sig, card))
    selected_cards = [c for _, c in kept[-MAX_PRODUCT_CARDS:]]
    return order_cards + _dedupe_product_cards(selected_cards)


class ChatRequest(BaseModel):
    """页面仅提交消息，不接受客户端指定身份、线程或业务终态。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=4000)
    message_id: str = Field(default_factory=lambda: uuid4().hex, pattern=r"^[A-Za-z0-9_-]{1,100}$")
    conversation_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")


class ForgetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirm: Literal["forget_my_memory"]


def build_shop_router(ctx: WebRuntime) -> APIRouter:
    router = APIRouter()

    def current_session(request: Request) -> BrowserSession:
        return ctx.authenticated_session(request, ctx.shop)

    @router.get("/")
    def index():
        return FileResponse(ctx.static_dir / "index.html")

    @router.get("/api/catalog")
    def catalog_list(request: Request):
        """商城浏览无需登录；只读目录，店铺由前端按品牌分组，客服均接同一Agent。"""
        if is_cross_site(request):
            raise HTTPException(403, "请从本地商城页面发起请求。")
        if ctx.catalog is None:
            raise HTTPException(503, "商品目录暂时无法加载，请检查商品数据文件。")
        return {"items": ctx.catalog, "price_notice": "历史参考价，非当前售价；库存未知。"}

    @router.get("/api/session")
    def session_info(request: Request, response: Response):
        return ctx.session_info(request, response)

    @router.post("/api/login")
    def login(body: LoginRequest, request: Request, response: Response):
        return ctx.login(body, request, response)

    @router.post("/api/logout")
    def logout(request: Request, response: Response):
        return ctx.logout(request, response)

    @router.post("/api/chat")
    def chat(
        body: ChatRequest, request: Request, session: BrowserSession = Depends(current_session)
    ):
        acquire_or_conflict(session.lock, "上一条消息仍在处理中，请勿重复发送。")
        with ctx.shop.registry_lock:
            active = ctx.shop.sessions.get(request.cookies.get(COOKIE_NAME, "")) is session
        if not active:
            session.lock.release()
            raise HTTPException(401, "会话已退出，请重新登录。")
        collector = Collector()
        result = None
        reserved = False
        agent_invoked = False
        chat_started = time.perf_counter()
        try:
            if session.conversation_id is None:
                if body.conversation_id is not None:
                    raise ChatConflict("当前会话已切换或重置，请刷新后重试。")
                ctx.new_conversation(session)
            conversation = session.conversation_id
            if body.conversation_id is not None and body.conversation_id != conversation:
                raise ChatConflict("当前会话已切换，请刷新后确认目标会话")
            if (
                ctx.agent is None
                and ctx.chats.get(session.user_id, conversation)["channel"] != "human"
            ):
                raise HTTPException(
                    503,
                    "模型密钥尚未配置，当前仅支持页面、目录、健康检查与离线演化调试；"
                    "如需客服对话，请配置 DEEP_API_KEY 后重启服务。",
                )
            row, replay = ctx.chats.reserve(
                session.user_id,
                conversation,
                session.log_id,
                body.message_id,
                body.message,
                request.state.request_id,
            )
            if replay:
                return {**replay, "conversation_id": conversation}
            reserved = True
            if row["channel"] == "human":
                response = ctx.human_gateway.send(
                    handoff_id=row["handoff_id"],
                    agent_id=row["agent_id"],
                    user_id=session.user_id,
                    message_id=body.message_id,
                    text=body.message,
                )
                if response.status != "received":
                    raise ValueError("模拟人工消息发送失败")
                ctx.chats.complete(
                    session.user_id,
                    conversation,
                    body.message_id,
                    response.message,
                    "simulated_agent",
                    request.state.request_id,
                    closed=response.event == "conversation_closed",
                    waiting_user=response.waiting_user,
                )
                if response.event == "conversation_closed":
                    ctx.record_service_end(session, conversation, request.state.request_id)
                return {
                    "answer": response.message,
                    "role": "simulated_agent",
                    "request_id": request.state.request_id,
                    "conversation_id": conversation,
                }
            with (
                tracing_context(enabled=False),
                ctx.observability.request(
                    source="web_chat",
                    session_id=session.log_id,
                    request_id=request.state.request_id,
                    knowledge_source=(
                        "configured_rag" if ctx.settings.ragflow_api_url else "local_json"
                    ),
                ) as tracking,
            ):
                try:
                    agent_invoked = True
                    result = ctx.agent.invoke(
                        {
                            "messages": [
                                {"role": "user", "content": body.message, "id": body.message_id}
                            ]
                        },
                        config={
                            **session.config,
                            **tracking,
                            "callbacks": [collector, *tracking.get("callbacks", [])],
                        },
                        context=ctx.memory_context(session, conversation),
                    )
                finally:
                    ctx.observability.diagnostics(collector.events, result, collector.traced_runs)
            answer = result["messages"][-1].text
            cards = turn_cards(result["messages"], body.message_id)
            handoff = (
                HandoffResponse.model_validate(result["support_handoff"])
                if result.get("support_handoff")
                else None
            )
            ctx.chats.complete(
                session.user_id,
                conversation,
                body.message_id,
                answer,
                "assistant",
                request.state.request_id,
                handoff=handoff,
                cards=cards,
            )
            try:
                issue = ctx.issues.linked(session.user_id, conversation)
                if issue:
                    # 检查点可能残留上轮澄清。只记录本轮真实质量工具结果和成功的质量交接。
                    kind = None
                    support = {}
                    if handoff:
                        if (
                            handoff.status == "connected"
                            and result.get("support_handoff_topic") == "quality"
                        ):
                            kind = "handoff"
                    else:
                        for msg in reversed(result["messages"]):
                            if isinstance(msg, HumanMessage):
                                break
                            if isinstance(msg, ToolMessage) and msg.name == "query_quality_support":
                                artifact = msg.artifact or {}
                                if artifact.get("ok"):
                                    support = artifact.get("data") or {}
                                    if support.get("action") == "clarification":
                                        kind = "clarification"
                                break
                    if kind in {"handoff", "clarification"}:
                        ctx.issues.append(
                            session.user_id,
                            issue,
                            kind,
                            {
                                "text": (support.get("message") or answer)[:1800],
                                "handoff_id": handoff.request_id if handoff else None,
                            },
                            "tool_result",
                            f"result:{conversation}:{body.message_id}",
                            conversation,
                            body.message_id,
                        )
            except Exception:
                return {
                    "answer": answer,
                    "cards": cards,
                    "request_id": request.state.request_id,
                    "conversation_id": conversation,
                    "memory_status": "write_failed",
                }
            return {
                "answer": answer,
                "cards": cards,
                "request_id": request.state.request_id,
                "conversation_id": conversation,
            }
        except (ChatConflict, LookupError, HTTPException):
            raise
        except Exception as exc:
            if reserved:
                try:
                    ctx.chats.uncertain(session.user_id, session.conversation_id, body.message_id)
                except Exception:
                    pass  # 保留processing，不因状态落盘失败重跑业务。
            request.state.error = error_metadata(exc)
            # 不重试整轮，避免已执行工具后重复办理；底层SDK仍遵循原有配置。
            raise HTTPException(
                502, "本轮未能完整返回。操作结果可能已保存，请先查询进度，勿重复确认退货。"
            ) from None
        finally:
            try:
                if agent_invoked:
                    created_at = datetime.now(timezone.utc).isoformat()
                    steps_summary = summarize_steps(collector.traced_runs)
                    rag_summary = summarize_rag(collector.events)
                    tool_exec_summary = event_fields(
                        collector.events, "tool_execution_diagnostic", TOOL_EXECUTION_FIELDS
                    )
                    state_summary = (
                        {
                            k: result.get(k)
                            for k in (
                                "active_support_topic",
                                "support_phase",
                                "support_error_code",
                                "return_stage",
                                "return_error_code",
                                "support_question_count",
                                "return_request_count",
                                "return_fact_diagnostics",
                                "return_application_revision",
                                "return_reason_update_pending",
                                "return_information_pending",
                            )
                        }
                        if result is not None
                        else None
                    )
                    decision = summarize_quality_decision(
                        request.state.request_id,
                        created_at,
                        steps_summary,
                        rag_summary,
                        tool_exec_summary,
                        state_summary,
                        time.perf_counter() - chat_started,
                    )
                    if decision is not None:
                        with ctx.decisions_lock:
                            ctx.recent_decisions.appendleft(decision)
                    ctx.write_record(
                        "agent",
                        {
                            "request_id": request.state.request_id,
                            "created_at": created_at,
                            "session_id": session.log_id,
                            "steps": steps_summary,
                            "rag_diagnostics": rag_summary,
                            "memory_diagnostics": event_fields(
                                collector.events, "memory_diagnostic", MEMORY_DIAGNOSTIC_FIELDS
                            ),
                            "model_output_diagnostics": event_fields(
                                collector.events, "model_output_diagnostic", MODEL_OUTPUT_FIELDS
                            ),
                            "order_source_diagnostics": event_fields(
                                collector.events, "order_source_diagnostic", ORDER_SOURCE_FIELDS
                            ),
                            "tool_execution_diagnostics": tool_exec_summary,
                            "state": state_summary,
                            "error": getattr(request.state, "error", None),
                        },
                    )
            except Exception:
                print("Agent日志摘要生成失败；请求结果不受影响。")
            finally:
                session.lock.release()

    @router.post("/api/reset")
    def reset(request: Request, session: BrowserSession = Depends(current_session)):
        acquire_or_conflict(session.lock, "消息仍在处理中，暂时不能新建会话。")
        try:
            with ctx.shop.registry_lock:
                if ctx.shop.sessions.get(request.cookies.get(COOKIE_NAME, "")) is not session:
                    raise HTTPException(401, "会话已退出，请重新登录。")
            ctx.new_conversation(session)
            return {"ok": True}
        finally:
            session.lock.release()

    @router.get("/api/conversations")
    def conversation_list(
        offset: int = Query(0, ge=0),
        limit: int = Query(20, ge=1, le=100),
        session: BrowserSession = Depends(current_session),
    ):
        rows = ctx.chats.list(session.user_id, offset, limit + 1)
        return {
            "items": [
                {k: r[k] for k in ("id", "title", "channel", "status", "updated_at")}
                for r in rows[:limit]
            ],
            "has_more": len(rows) > limit,
        }

    @router.get("/api/conversations/{key}")
    def history(
        key: str,
        before: int | None = Query(None, ge=1),
        session: BrowserSession = Depends(current_session),
    ):
        return ctx.view(session, key, before)

    @router.post("/api/conversations/{key}/select")
    def select_conversation(
        key: str, request: Request, session: BrowserSession = Depends(current_session)
    ):
        acquire_or_conflict(session.lock, "消息仍在处理中，暂不能切换会话")
        try:
            with ctx.shop.registry_lock:
                if ctx.shop.sessions.get(request.cookies.get(COOKIE_NAME, "")) is not session:
                    raise HTTPException(401, "未登录或会话已过期")
            snapshot = ctx.view(session, key)
            session.conversation_id = key
            session.thread_id = ctx.agent_threads.get(key, uuid4().hex)
            return snapshot
        finally:
            session.lock.release()

    @router.post("/api/conversations/{key}/close")
    def close_conversation(
        key: str, request: Request, session: BrowserSession = Depends(current_session)
    ):
        ctx.chats.close(session.user_id, key, request.state.request_id)
        return {
            **ctx.view(session, key),
            "memory_status": ctx.record_service_end(session, key, request.state.request_id),
        }

    @router.post("/api/memory/forget")
    def forget_memory(body: ForgetRequest, session: BrowserSession = Depends(current_session)):
        """按服务端身份清除长期记忆，使同账号旧图线程不再可续聊。"""
        with ExitStack() as locks:
            acquire_or_conflict(ctx.evolution_lock, "正在分析经验，请稍后再试。")
            locks.callback(ctx.evolution_lock.release)
            with ctx.shop.registry_lock:
                owned = [
                    (token, s)
                    for token, s in ctx.shop.sessions.items()
                    if s.user_id == session.user_id
                ]
                if not any(s is session for _, s in owned):
                    raise HTTPException(401, "请重新登录")
                for _, s in owned:
                    acquire_or_conflict(s.lock, "该账号正在处理消息，请稍后再试。")
                    locks.callback(s.lock.release)
                counts = ctx.issues.forget(user=session.user_id, expired_only=False, apply=True)
                for token, _ in owned:
                    ctx.shop.sessions.pop(token, None)
            try:
                ctx.evolution_engine.run_evolution(trigger="forget")
            except Exception as exc:
                logging.getLogger(__name__).warning("遗忘后聚合待刷新 (%s)", type(exc).__name__)
                return {**counts, "recomputed": False}
            return {**counts, "recomputed": True}

    return router
