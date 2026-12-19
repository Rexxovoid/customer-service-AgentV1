"""本地聊天页面接入：HTTP会话连接现有官方Agent图，不重新定义业务规则。"""

import argparse
import asyncio
import json
import logging
import re
import secrets
import time
from collections import deque
from contextlib import ExitStack, asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import uuid4

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage, ToolMessage
from langsmith import tracing_context
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from orderagent.accounts import DEFAULT_DB, AccountStore
from orderagent.agents.agent_factory import create_order_agent
from orderagent.diagnostics import redact_json_text
from orderagent.evaluation.runner import Collector, flatten_runs
from orderagent.evolution.engine import EvolutionEngine
from orderagent.evolution.rehearsal import preview_cases, rehearse
from orderagent.evolution.repository import EvolutionRepository
from orderagent.integrations.handoff import HandoffResponse, MockHumanChatGateway
from orderagent.models import create_deepseek_model
from orderagent.observability import get_observability
from orderagent.repositories.chat_repository import ChatConflict, ChatRepository
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.repositories.support_repository import JsonSupportRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.schemas.support_schema import SupportQuery
from orderagent.settings import PROJECT_ROOT, Settings

STATIC_DIR = Path(__file__).with_name("static")
COOKIE_NAME = "orderagent_session"
ADMIN_COOKIE_NAME = "orderagent_admin_session"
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


# 本轮agent日志各类诊断事件的白名单字段；只记录摘要，不含原文或参数。
RAG_DIAGNOSTIC_FIELDS = (
    "stage",
    "error_code",
    "error_type",
    "failure_reasons",
    "seconds",
    "debug_status",
    "debug_record",
    "chunk_id",
    "document",
    "candidate_count",
    "weighted_count",
    "status_code",
    "endpoint_template",
    "selection_thinking",
    "reasoning_effort",
    "order_changed",
    "completed",
    "raw_candidate_count",
    "nonempty_candidate_count",
    "filtered_candidate_count",
    "handling",
    "applicable",
    "excerpt_valid",
    "selection_source",
    "proposal_id",
    "target_knowledge_id",
    "experience_id",
    "experience_mode",
    "skip_reason",
    "cached",
    "clarification_reason",
    "missing_slot",
)
MEMORY_DIAGNOSTIC_FIELDS = (
    "operation",
    "status",
    "seconds",
    "proposed_event_type",
    "validated_event_type",
    "saved_event_type",
    "classification_status",
    "validation_code",
    "request_id",
    "policy_version",
    "suggested_event_type",
    "classification_origin",
    "source_failure_reasons",
    "source_range_aligned",
)
MODEL_OUTPUT_FIELDS = ("stage", "error_code", "finish_reason", "usage")
ORDER_SOURCE_FIELDS = ("stage", "source", "error_code", "ownership_verified")
TOOL_EXECUTION_FIELDS = (
    "stage",
    "policy_version",
    "scope_id",
    "batch_id",
    "tool_names",
    "allowed",
    "errors",
    "next_tools",
    "dependency_stage",
    "history_status",
    "memory_status",
    "memory_saved",
    "tool",
    "call_id",
    "executed",
    "outcome",
    "error_code",
    "error_type",
    "seconds",
    "policy_seconds",
)


def event_fields(events, name: str, keys) -> list[dict]:
    """按事件名筛选官方自定义事件，仅保留白名单字段，缺失字段记为None。"""
    return [{k: e["data"].get(k) for k in keys} for e in events if e["name"] == name]


def summarize_steps(traced_runs) -> list[dict]:
    """提取执行耗时、异常类型和工具结果码，避免记录原始输入和堆栈。"""
    steps = []
    for run in flatten_runs(traced_runs):
        item = {k: run[k] for k in ("id", "parent_id", "name", "type", "seconds")}
        # 官方trace错误可能带正文/堆栈，只提取异常类名。
        error = re.search(r"\b(\w+(?:Error|Exception))\b", run["error"] or "")
        item["error_type"] = error.group(1) if error else None
        output = (run["outputs"] or {}).get("output")
        artifact = getattr(output, "artifact", None)
        if artifact is None and isinstance(getattr(output, "update", None), dict):
            artifacts = [getattr(m, "artifact", None) for m in output.update.get("messages", [])]
            artifact = next((a for a in artifacts if isinstance(a, dict)), None)
        if isinstance(artifact, dict):
            data = artifact.get("data") or {}
            item.update(
                ok=artifact.get("ok"),
                code=(artifact.get("error") or {}).get("code") or data.get("code"),
                action=data.get("action"),
            )
            if data.get("id") and data.get("data_origin"):
                knowledge_info = {
                    "id": data["id"],
                    "data_origin": data["data_origin"],
                }
                src = data.get("source") if isinstance(data.get("source"), dict) else {}
                if data["data_origin"] == "evolved_experience":
                    if src.get("selection_source"):
                        knowledge_info["selection_source"] = src["selection_source"]
                    if src.get("target_knowledge_id"):
                        knowledge_info["target_knowledge_id"] = src["target_knowledge_id"]
                item["knowledge"] = knowledge_info
        steps.append(item)
    return steps


def summarize_rag(events) -> list[dict]:
    """仅保留本地日志允许的检索字段和前五条来源摘要。"""
    rag = []
    for event in events:
        if event["name"] != "rag_diagnostic":
            continue
        data = event["data"]
        summary = {"elapsed_seconds": event["elapsed_seconds"]}
        summary.update({k: data[k] for k in RAG_DIAGNOSTIC_FIELDS if k in data})
        if isinstance(data.get("selection"), dict):
            summary["selection"] = {
                k: data["selection"][k]
                for k in ("chunk_id", "handling", "applicable", "decision")
                if k in data["selection"]
            }
        if isinstance(data.get("candidates"), list):
            summary["sources"] = [
                {k: candidate[k] for k in ("id", "document", "similarity") if k in candidate}
                for candidate in data["candidates"][:5]
            ]
        rag.append(summary)
    return rag


def summarize_quality_decision(
    request_id: str,
    created_at: str,
    steps: list[dict],
    rag_diagnostics: list[dict],
    tool_diagnostics: list[dict],
    state: dict | None,
    turn_seconds: float | None,
) -> dict | None:
    """从已脱敏的同请求诊断提炼单条只读质量决策摘要；不含对话正文、证据或身份。"""
    quality_step = next(
        (
            s
            for s in reversed(steps)
            if s.get("type") == "tool" and s.get("name") == "query_quality_support"
        ),
        None,
    )
    if quality_step is None and not rag_diagnostics:
        return None
    linkage = next(
        (d for d in reversed(rag_diagnostics) if d.get("stage") == "experience_linkage"), {}
    )
    selected = next((d for d in reversed(rag_diagnostics) if d.get("stage") == "selected"), {})
    rejected = next(
        (d for d in reversed(rag_diagnostics) if d.get("stage") == "selection_rejected"), {}
    )
    rerank = next(
        (d for d in reversed(rag_diagnostics) if d.get("stage") == "experience_rerank"), {}
    )
    clarify = next(
        (
            d
            for d in reversed(rag_diagnostics)
            if d.get("stage") == "no_applicable_rule_clarification"
        ),
        {},
    )
    binding = next(
        (d for d in reversed(rag_diagnostics) if d.get("stage") == "binding_metrics"), {}
    )
    knowledge = (quality_step or {}).get("knowledge") or {}
    action = (quality_step or {}).get("action")
    data_origin = knowledge.get("data_origin")
    knowledge_id = knowledge.get("id") or (selected.get("selection") or {}).get("chunk_id") or None
    selection_source = knowledge.get("selection_source") or selected.get("selection_source")
    target_id = (
        knowledge.get("target_knowledge_id")
        or selected.get("target_knowledge_id")
        or linkage.get("target_knowledge_id")
        or None
    )
    proposal_id = selected.get("proposal_id") or (
        knowledge_id if data_origin == "evolved_experience" else None
    )
    if action == "handoff":
        answer_source = "handoff"
    elif action == "clarification":
        answer_source = "clarification"
    elif selection_source in {
        "ragflow_chunk",
        "evolved_new_solution",
        "evolved_target_optimization",
    }:
        answer_source = selection_source
    elif data_origin == "evolved_experience":
        answer_source = "evolved_target_optimization" if target_id else "evolved_new_solution"
    elif data_origin == "ragflow_retrieval":
        answer_source = "ragflow_chunk"
    elif data_origin:
        answer_source = "local_static"
    else:
        answer_source = "none"

    skip_reason = linkage.get("skip_reason")
    if skip_reason is None and "INVALID_OR_STALE_EXPERIENCE" in (
        rejected.get("failure_reasons") or []
    ):
        skip_reason = "stale_or_rolled_back"
    elif (
        skip_reason is None
        and linkage.get("experience_id")
        and answer_source == "ragflow_chunk"
    ):
        skip_reason = "selector_chose_original"

    def stage_seconds(stage: str) -> float | None:
        item = next((d for d in reversed(rag_diagnostics) if d.get("stage") == stage), None)
        val = item.get("seconds") if item else None
        return round(float(val), 4) if isinstance(val, (int, float)) else None

    tool_exec = next(
        (
            d
            for d in reversed(tool_diagnostics)
            if d.get("stage") == "tool_execution" and d.get("tool") == "query_quality_support"
        ),
        None,
    )
    tool_sec = tool_exec.get("seconds") if tool_exec else (quality_step or {}).get("seconds")
    rag_error = next(
        (d.get("error_code") for d in reversed(rag_diagnostics) if d.get("error_code")),
        None,
    )
    error_code = (
        (state or {}).get("support_error_code")
        or (quality_step or {}).get("code")
        or rag_error
        or None
    )
    return {
        "request_id": request_id,
        "created_at": created_at,
        "answer_source": answer_source,
        "knowledge_id": knowledge_id,
        "data_origin": data_origin,
        "proposal_id": proposal_id,
        "candidate_experience_id": linkage.get("experience_id"),
        "target_knowledge_id": target_id,
        "experience_mode": linkage.get("experience_mode"),
        "skip_reason": skip_reason,
        "clarification_reason": clarify.get("clarification_reason"),
        "missing_slot": clarify.get("missing_slot"),
        "binding_cached": binding.get("cached") if "cached" in binding else None,
        "rerank_order_changed": rerank.get("order_changed") if rerank else None,
        "action": action,
        "error_code": error_code,
        "timings": {
            "binding_seconds": stage_seconds("binding_metrics"),
            "retrieval_seconds": stage_seconds("retrieval_metrics"),
            "selection_seconds": stage_seconds("selection_metrics"),
            "rag_total_seconds": stage_seconds("rag_finished"),
            "tool_seconds": round(float(tool_sec), 4)
            if isinstance(tool_sec, (int, float))
            else None,
            "turn_seconds": round(float(turn_seconds), 4)
            if isinstance(turn_seconds, (int, float))
            else None,
        },
    }


def is_cross_site(request: Request) -> bool:
    """浏览器声明跨站发起的请求一律拒绝。"""
    return request.headers.get("sec-fetch-site") == "cross-site"


def origin_mismatch(request: Request) -> bool:
    """带Origin且与本服务地址不一致时视为来源不匹配。"""
    origin = request.headers.get("origin")
    return bool(origin) and origin != str(request.base_url).rstrip("/")


def acquire_or_conflict(lock: Lock, message: str) -> None:
    """非阻塞获取会话锁；处理中返回409，调用方负责在finally中释放。"""
    if not lock.acquire(blocking=False):
        raise HTTPException(409, message)


def turn_cards(messages, message_id: str) -> list[dict]:
    """从本轮成功的订单/商品工具artifact提取页面卡片字段。

    只读取当前HumanMessage之后、工具ok=True的结构化结果，不解析模型正文；
    订单归属已由query_order校验，失败或无权订单不出卡片。字段白名单，不含user_id。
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
    cards, seen = [], set()
    for message in messages[start + 1 :]:
        if not isinstance(message, ToolMessage) or message.status == "error":
            continue
        artifact = message.artifact if isinstance(message.artifact, dict) else {}
        data = artifact.get("data") if artifact.get("ok") is True else None
        if not isinstance(data, dict):
            continue
        if message.name == "query_order" and data.get("order_id"):
            key = ("order", data["order_id"])
            if key in seen or sum(c["type"] == "order" for c in cards) >= MAX_ORDER_CARDS:
                continue
            cards.append(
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
        elif message.name == "query_products" and data.get("products"):
            products = [
                {k: p.get(k) for k in ("id", "name", "brand", "model", "category_name")}
                for p in data["products"][:5]
                if isinstance(p, dict)
            ]
            key = ("products", tuple(p["id"] for p in products))
            if key in seen or sum(c["type"] == "products" for c in cards) >= MAX_PRODUCT_CARDS:
                continue
            cards.append(
                {
                    "type": "products",
                    "needs_clarification": bool(data.get("needs_clarification")),
                    "total_matches": data.get("total_matches"),
                    "notice": data.get("notice"),
                    "products": products,
                }
            )
        else:
            continue
        seen.add(key)
    return cards


class ChatRequest(BaseModel):
    """页面仅提交消息，不接受客户端指定身份、线程或业务终态。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=4000)
    message_id: str = Field(default_factory=lambda: uuid4().hex, pattern=r"^[A-Za-z0-9_-]{1,100}$")
    conversation_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=1, max_length=256)


class ForgetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirm: Literal["forget_my_memory"]


class EvolutionRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_frequency: int = Field(default=2, ge=1, le=100)
    use_llm: bool = False


class ProposalReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["preview", "publish", "reject", "rollback", "update"]
    review_note: str = Field(default="", max_length=500)
    question: str | None = Field(default=None, max_length=200)
    answer: str | None = Field(default=None, max_length=2000)
    customer_reply: str | None = Field(default=None, max_length=1800)
    applicability: str | None = Field(default=None, max_length=300)
    aliases: list[str] | None = Field(default=None, max_length=20)
    required_context: list[list[str]] | None = Field(default=None, max_length=10)
    missing_information: list[str] | None = Field(default=None, max_length=10)


class WeightResetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    weight: float = Field(default=1.0, ge=0.5, le=1.5)
    lock: bool = False


class EvolutionSimulateRequest(BaseModel):
    """管理员只读沙盒试查：测试当前经验库与权重对给定症状的命中结果，不写业务状态。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    category: Literal["headphones", "mice", "keyboards"]
    issue: str = Field(min_length=1, max_length=500)
    environment: str = Field(default="", max_length=200)


@dataclass
class BrowserSession:
    """服务端会话信息；锁覆盖聊天、读取和重置，避免同线程交叉更新。"""

    thread_id: str = field(default_factory=lambda: uuid4().hex)
    csrf: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    log_id: str = field(default_factory=lambda: uuid4().hex)
    lock: Lock = field(default_factory=Lock)
    username: str | None = None
    user_id: str | None = None
    role: str = "user"
    account_version: int = 0
    conversation_id: str | None = None
    expires_at: float = field(default_factory=lambda: time.time() + 3600)

    @property
    def config(self):
        return {"configurable": {"thread_id": self.thread_id}, "recursion_limit": 40}


@dataclass
class LoginArea:
    """同一账号库按入口限定角色，浏览器令牌、限流和会话容量各自独立。"""

    role: Literal["user", "admin"]
    cookie: str
    path: str
    sessions: dict[str, BrowserSession] = field(default_factory=dict)
    failures: dict[str, tuple[int, float]] = field(default_factory=dict)
    auth_lock: Lock = field(default_factory=Lock)
    registry_lock: Lock = field(default_factory=Lock)

    def accepts(self, account, session):
        return bool(
            account
            and account["enabled"]
            and account["version"] == session.account_version
            and account.get("role", "user") == session.role == self.role
        )


def create_web_app(
    settings: Settings,
    *,
    graph=None,
    log_dir=None,
    accounts=None,
    secure_cookie=False,
    chats=None,
    development=False,
    human_scenario="reply",
) -> FastAPI:
    """已认证身份绑定服务端会话；聊天状态仍只在单进程内存中。"""
    accounts = accounts if accounts is not None else AccountStore(DEFAULT_DB)
    chats = (
        chats
        if chats is not None
        else ChatRepository(settings.after_sales_db_path.parent / "chat" / "chat.sqlite3")
    )
    human_gateway = MockHumanChatGateway(human_scenario, development)
    issues = IssueRepository(chats.path, retention_days=settings.memory_retention_days)
    evolution_repo = EvolutionRepository(
        settings.resolved_evolution_db_path(),
        support_path=settings.support_path,
        min_users=settings.evolution_min_users,
    )
    evolution_engine = EvolutionEngine(
        issues, evolution_repo, support_knowledge_path=settings.support_path
    )
    evolution_lock = Lock()
    decisions_lock = Lock()
    recent_decisions: deque[dict] = deque(maxlen=20)
    agent_threads = {}
    catalog = load_catalog(settings.products_path)
    if graph is not None:
        agent = graph
    else:
        if settings.ragflow_api_url and not settings.ragflow_api_key.get_secret_value().strip():
            raise ValueError("缺少RAGFLOW_API_KEY")
        agent = (
            create_order_agent(
                settings, issue_repository=issues, evolution_repository=evolution_repo
            )
            if settings.api_key.get_secret_value().strip()
            else None
        )
    observability = get_observability(settings)
    shop = LoginArea("user", COOKIE_NAME, "/")
    admin = LoginArea("admin", ADMIN_COOKIE_NAME, "/api/admin")

    def login_area(request: Request):
        return admin if request.scope["route"].path.startswith("/api/admin/") else shop

    log_dir = Path(log_dir) if log_dir is not None else PROJECT_ROOT / "runtime" / "logs"
    log_lock = Lock()
    log_secrets = settings.secret_values()

    def set_session_cookie(area, response, token, max_age):
        """会话Cookie统一HttpOnly/SameSite=Strict，HTTPS部署由--secure-cookie开启Secure。"""
        response.set_cookie(
            area.cookie,
            token,
            path=area.path,
            httponly=True,
            samesite="strict",
            secure=secure_cookie,
            max_age=max_age,
        )

    def write_record(name, record):
        """每请求一份格式化JSON，原子替换；保留每类20MiB额度，失败不改变业务。"""
        temporary = None
        try:
            text = redact_json_text(
                json.dumps(record, ensure_ascii=False, indent=2) + "\n", log_secrets
            )
            with log_lock:
                directory = log_dir / name
                directory.mkdir(parents=True, exist_ok=True)
                target = directory / f"{record['request_id']}.json"
                temporary = directory / f".{uuid4().hex}.tmp"
                temporary.write_text(text, encoding="utf-8")
                temporary.replace(target)
                # 只清理本模块生成的编号JSON；旧JSONL及无关文件均不动。
                files = sorted(
                    (p for p in directory.glob("*.json") if re.fullmatch(r"[a-f0-9]{32}", p.stem)),
                    key=lambda p: p.stat().st_mtime_ns,
                )
                total = sum(p.stat().st_size for p in files)
                for old in files:
                    if total <= 20 * 1024 * 1024:
                        break
                    if old != target:
                        size = old.stat().st_size
                        old.unlink()
                        total -= size
        except Exception:
            print("Web本地日志写入失败；请求结果不受影响。")
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def error_metadata(exc):
        """异常仅记录类型和分类，避免任意异常正文带入用户消息/密钥/模型正文。"""
        cause = exc.__cause__ or exc.__context__
        root = exc
        seen = set()
        while id(root) not in seen:
            seen.add(id(root))
            next_cause = root.__cause__ or root.__context__
            if next_cause is None:
                break
            root = next_cause
        name = type(root).__name__
        return {
            "error_type": type(exc).__name__,
            "cause_type": type(cause).__name__ if cause is not None else None,
            "root_cause_type": name,
            "cause_category": "timeout" if "Timeout" in name else "execution_error",
        }

    def automatic_analysis():
        if not evolution_lock.acquire(blocking=False):
            return
        try:
            evolution_engine.run_if_changed()
        except Exception as exc:
            logging.getLogger(__name__).warning("自动演化失败，下周期重试 (%s)", type(exc).__name__)
        finally:
            evolution_lock.release()

    @asynccontextmanager
    async def lifespan(app):
        interval = settings.evolution_interval_seconds
        stop = asyncio.Event()

        async def periodic():
            while not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), timeout=interval)
                except TimeoutError:
                    await asyncio.to_thread(automatic_analysis)

        task = asyncio.create_task(periodic()) if interval else None
        try:
            yield
        finally:
            stop.set()
            if task:
                await task

    app = FastAPI(
        lifespan=lifespan,
        title="OrderAgent 本地聊天",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"])

    @app.exception_handler(LookupError)
    async def missing_conversation(request, exc):
        return JSONResponse(
            {"detail": "会话不存在或无权访问", "request_id": request.state.request_id},
            status_code=404,
        )

    @app.exception_handler(ChatConflict)
    async def conflicting_chat(request, exc):
        return JSONResponse(
            {"detail": str(exc), "request_id": request.state.request_id}, status_code=409
        )

    def memory_context(session, conversation):
        try:
            issue = issues.linked(session.user_id, conversation)
            events = issues.get(session.user_id, issue)["events"] if issue else []
            attempts = tuple(e["payload"]["text"] for e in events[-30:] if e["kind"] == "advice")[
                -5:
            ]
            return ToolContext(
                user_id=session.user_id,
                conversation_id=conversation,
                issue_id=issue,
                historical_attempts=attempts,
            )
        except Exception:
            return ToolContext(user_id=session.user_id, conversation_id=conversation)

    def record_service_end(session, conversation, request_id):
        try:
            issue = issues.linked(session.user_id, conversation)
            if issue:
                issues.append(
                    session.user_id,
                    issue,
                    "service_closed",
                    {"text": "人工服务结束，不代表问题解决"},
                    "service_result",
                    f"closed:{conversation}",
                    conversation,
                    request_id,
                )
            return "saved"
        except Exception:
            return "write_failed"

    def new_conversation(session):
        """新咨询与登录分离；不删除历史或结束旧人工。"""
        key = chats.create(session.user_id, session.log_id)
        session.conversation_id = key
        session.thread_id = uuid4().hex
        agent_threads[key] = session.thread_id

    def view(session, key, before=None):
        row = chats.get(session.user_id, key)
        writable = row["status"] != "closed" and (
            row["channel"] == "human"
            or (
                row["owner"] == session.log_id
                and key in agent_threads
                and row["status"] != "transfer_failed"
            )
        )
        safe = {
            k: row[k]
            for k in (
                "id",
                "title",
                "channel",
                "status",
                "created_at",
                "updated_at",
                "closed_at",
                "closed_by",
                "close_reason",
                "agent_id",
            )
        }
        return {
            "conversation": safe,
            "writable": writable,
            "messages": chats.messages(session.user_id, key, before=before),
        }

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request, exc):
        request.state.error = {
            "error_type": "RequestValidationError",
            "cause_type": None,
            "root_cause_type": None,
            "cause_category": "invalid_input",
        }
        return JSONResponse(
            {
                "detail": "请求字段不合法，请检查输入；不得附加身份或线程参数。",
                "request_id": request.state.request_id,
            },
            status_code=422,
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request, exc):
        if not getattr(request.state, "error", None):
            request.state.error = {
                "error_type": type(exc).__name__,
                "cause_type": None,
                "root_cause_type": None,
                "cause_category": "http_rejected",
            }
        return JSONResponse(
            {"detail": exc.detail, "request_id": request.state.request_id},
            status_code=exc.status_code,
            headers=exc.headers,
        )

    @app.middleware("http")
    async def response_headers(request, call_next):
        request.state.request_id = uuid4().hex
        request.state.log_session = None
        started = time.perf_counter()
        created_at = datetime.now(timezone.utc).isoformat()
        status = None
        try:
            response = await call_next(request)
            status = response.status_code
        except Exception as exc:
            request.state.error = error_metadata(exc)
            status = 500
            response = JSONResponse(
                {
                    "detail": "服务暂时无法完成请求，请保留问题编号。",
                    "request_id": request.state.request_id,
                },
                status_code=500,
            )
        finally:
            if request.url.path.startswith("/api/") and request.url.path != "/api/health":
                write_record(
                    "requests",
                    {
                        "request_id": request.state.request_id,
                        "created_at": created_at,
                        "session_id": request.state.log_session,
                        "method": request.method,
                        "endpoint": request.url.path
                        if request.url.path in {"/api/chat", "/api/reset", "/api/session"}
                        else "/api/other",
                        "seconds": time.perf_counter() - started,
                        "http_status": status,
                        **getattr(
                            request.state,
                            "error",
                            {
                                "error_type": None,
                                "cause_type": None,
                                "root_cause_type": None,
                                "cause_category": None,
                            },
                        ),
                    },
                )
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'self'"
        )
        return response

    def authenticated_session(request: Request, area: LoginArea) -> BrowserSession:
        with area.registry_lock:
            session = area.sessions.get(request.cookies.get(area.cookie, ""))
        if session is None or session.expires_at <= time.time():
            raise HTTPException(401, "会话已失效，请重新登录。")
        request.state.log_session = session.log_id
        if is_cross_site(request):
            raise HTTPException(403, "请从本地聊天页面发起请求。")
        if origin_mismatch(request):
            raise HTTPException(403, "请求来源不匹配。")
        if not secrets.compare_digest(request.headers.get("x-csrf-token", ""), session.csrf):
            raise HTTPException(403, "会话校验失败，请刷新页面。")
        account = accounts.get(session.username) if session.username else None
        if not area.accepts(account, session):
            raise HTTPException(401, "请重新登录。")
        return session

    def current_session(request: Request) -> BrowserSession:
        return authenticated_session(request, shop)

    def current_admin(request: Request) -> BrowserSession:
        return authenticated_session(request, admin)

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/admin")
    def admin_page():
        """独立的Agent经验演化调试台页面，与购物商城前端完全分离。"""
        return FileResponse(STATIC_DIR / "admin.html")

    @app.get("/api/health")
    def health_check():
        """无真实模型密钥也可验证的健康检查；核对本地SQLite连接，不暴露密钥或路径。"""
        storage_ok = True
        try:
            for store in (accounts, chats, evolution_repo):
                with store.connect() as db:
                    db.execute("SELECT 1").fetchone()
        except Exception:
            storage_ok = False
        payload = {
            "status": "ok" if storage_ok else "degraded",
            "storage": "ok" if storage_ok else "error",
            "catalog_loaded": catalog is not None,
            "model_configured": agent is not None,
            "rag_mode": "remote" if settings.ragflow_api_url else "local",
            "single_instance": True,
        }
        return JSONResponse(payload, status_code=200 if storage_ok else 503)

    @app.get("/api/catalog")
    def catalog_list(request: Request):
        """商城浏览无需登录；只读目录，店铺由前端按品牌分组，客服均接同一Agent。"""
        if is_cross_site(request):
            raise HTTPException(403, "请从本地商城页面发起请求。")
        if catalog is None:
            raise HTTPException(503, "商品目录暂时无法加载，请检查商品数据文件。")
        return {"items": catalog, "price_notice": "历史参考价，非当前售价；库存未知。"}

    @app.get("/api/admin/session")
    @app.get("/api/session")
    def session_info(request: Request, response: Response):
        if is_cross_site(request):
            raise HTTPException(403, "请从本地聊天页面发起请求。")
        area = login_area(request)
        sessions = area.sessions
        with area.registry_lock:
            token = request.cookies.get(area.cookie, "")
            session = sessions.get(token)
            if session and session.expires_at <= time.time():
                sessions.pop(token, None)
                session = None
            if session is None:
                for old in [k for k, v in sessions.items() if v.expires_at <= time.time()]:
                    sessions.pop(old, None)
                if len(sessions) >= 1024:
                    raise HTTPException(503, "本地演示会话已满，请等待旧会话过期后再试。")
                token = secrets.token_urlsafe(32)
                session = BrowserSession()
                sessions[token] = session
        request.state.log_session = session.log_id
        acquire_or_conflict(session.lock, "该会话仍在处理中，请稍后刷新。")
        try:
            account = accounts.get(session.username) if session.username else None
            authenticated = area.accepts(account, session)
            snapshot = {}
            if area is shop:
                if authenticated and not session.conversation_id:
                    new_conversation(session)
                snapshot = (
                    view(session, session.conversation_id) if authenticated else {"messages": []}
                )
            set_session_cookie(area, response, token, max(0, int(session.expires_at - time.time())))
            return {
                "authenticated": authenticated,
                "username": session.username if authenticated else None,
                "user_id": session.user_id if authenticated else None,
                "role": session.role if authenticated else None,
                "csrf_token": session.csrf,
                **snapshot,
            }
        finally:
            session.lock.release()

    @app.post("/api/admin/login")
    @app.post("/api/login")
    def login(body: LoginRequest, request: Request, response: Response):
        area = login_area(request)
        sessions, failures = area.sessions, area.failures
        with area.registry_lock:
            token = request.cookies.get(area.cookie, "")
            previous = sessions.get(token)
        if not previous or previous.expires_at <= time.time():
            raise HTTPException(401, "请刷新登录页面。")
        if (
            is_cross_site(request)
            or origin_mismatch(request)
            or not secrets.compare_digest(request.headers.get("x-csrf-token", ""), previous.csrf)
        ):
            raise HTTPException(403, "请求来源或会话校验失败。")
        # 有界并发哈希验证；按账号及客户端分别限制失败，避免一个账号拖垮进程。
        now = time.time()
        keys = [
            "user:" + body.username,
            "ip:" + (request.client.host if request.client else "unknown"),
        ]
        with area.auth_lock:
            for key in list(failures):
                if failures[key][1] <= now:
                    failures.pop(key)
            if any(failures.get(k, (0, 0))[0] >= limit for k, limit in zip(keys, (10, 100))):
                raise HTTPException(429, "登录尝试过于频繁，请稍后再试。")
            if len(failures) > 4096:
                raise HTTPException(429, "登录暂时繁忙，请稍后再试。")
            account = accounts.authenticate(body.username, body.password)
            if not account or account.get("role", "user") != area.role:
                for k in keys:
                    count, until = failures.get(k, (0, now + 300))
                    failures[k] = (count + 1, until)
                raise HTTPException(401, "账号或密码错误，或账号不可用。")
            failures.pop(keys[0], None)
        acquire_or_conflict(previous.lock, "消息仍在处理中，请稍后登录。")
        try:
            with area.registry_lock:
                if sessions.get(token) is not previous:
                    raise HTTPException(401, "登录页面已失效，请刷新。")
                sessions.pop(token)
                fresh = BrowserSession(
                    username=account["username"],
                    user_id=account["user_id"],
                    role=account.get("role", "user"),
                    account_version=account["version"],
                )
                new_token = secrets.token_urlsafe(32)
                sessions[new_token] = fresh
            set_session_cookie(area, response, new_token, 3600)
            return {"ok": True}
        finally:
            previous.lock.release()

    @app.post("/api/admin/logout")
    @app.post("/api/logout")
    def logout(request: Request, response: Response):
        area = login_area(request)
        session = authenticated_session(request, area)
        acquire_or_conflict(session.lock, "消息仍在处理中，请稍后退出。")
        try:
            with area.registry_lock:
                area.sessions.pop(request.cookies.get(area.cookie, ""), None)
            response.delete_cookie(
                area.cookie, path=area.path, secure=secure_cookie, httponly=True, samesite="strict"
            )
            return {"ok": True}
        finally:
            session.lock.release()

    @app.post("/api/chat")
    def chat(
        body: ChatRequest, request: Request, session: BrowserSession = Depends(current_session)
    ):
        acquire_or_conflict(session.lock, "上一条消息仍在处理中，请勿重复发送。")
        with shop.registry_lock:
            active = shop.sessions.get(request.cookies.get(COOKIE_NAME, "")) is session
        if not active:
            session.lock.release()
            raise HTTPException(401, "会话已退出，请重新登录。")
        collector = Collector()
        result = None
        reserved = False
        chat_started = time.perf_counter()
        try:
            if session.conversation_id is None:
                new_conversation(session)
            conversation = session.conversation_id
            if body.conversation_id is not None and body.conversation_id != conversation:
                raise ChatConflict("当前会话已切换，请刷新后确认目标会话")
            if agent is None and chats.get(session.user_id, conversation)["channel"] != "human":
                raise HTTPException(
                    503,
                    "模型密钥尚未配置，当前仅支持页面、目录、健康检查与离线演化调试；"
                    "如需客服对话，请配置 DEEP_API_KEY 后重启服务。",
                )
            row, replay = chats.reserve(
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
                response = human_gateway.send(
                    handoff_id=row["handoff_id"],
                    agent_id=row["agent_id"],
                    user_id=session.user_id,
                    message_id=body.message_id,
                    text=body.message,
                )
                if response.status != "received":
                    raise ValueError("模拟人工消息发送失败")
                chats.complete(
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
                    record_service_end(session, conversation, request.state.request_id)
                return {
                    "answer": response.message,
                    "role": "simulated_agent",
                    "request_id": request.state.request_id,
                    "conversation_id": conversation,
                }
            with (
                tracing_context(enabled=False),
                observability.request(
                    source="web_chat",
                    session_id=session.log_id,
                    request_id=request.state.request_id,
                    knowledge_source="configured_rag" if settings.ragflow_api_url else "local_json",
                ) as tracking,
            ):
                try:
                    result = agent.invoke(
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
                        context=memory_context(session, conversation),
                    )
                finally:
                    observability.diagnostics(collector.events, result, collector.traced_runs)
            answer = result["messages"][-1].text
            cards = turn_cards(result["messages"], body.message_id)
            handoff = (
                HandoffResponse.model_validate(result["support_handoff"])
                if result.get("support_handoff")
                else None
            )
            chats.complete(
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
                issue = issues.linked(session.user_id, conversation)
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
                        issues.append(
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
                    chats.uncertain(session.user_id, session.conversation_id, body.message_id)
                except Exception:
                    pass  # 保留processing，不因状态落盘失败重跑业务。
            request.state.error = error_metadata(exc)
            # 不重试整轮，避免已执行工具后重复办理；底层SDK仍遵循原有配置。
            raise HTTPException(
                502, "本轮未能完整返回。操作结果可能已保存，请先查询进度，勿重复确认退货。"
            ) from None
        finally:
            try:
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
                    with decisions_lock:
                        recent_decisions.appendleft(decision)
                write_record(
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

    @app.post("/api/reset")
    def reset(request: Request, session: BrowserSession = Depends(current_session)):
        acquire_or_conflict(session.lock, "消息仍在处理中，暂时不能新建会话。")
        try:
            with shop.registry_lock:
                if shop.sessions.get(request.cookies.get(COOKIE_NAME, "")) is not session:
                    raise HTTPException(401, "会话已退出，请重新登录。")
            new_conversation(session)
            return {"ok": True}
        finally:
            session.lock.release()

    @app.get("/api/conversations")
    def conversation_list(
        offset: int = Query(0, ge=0),
        limit: int = Query(20, ge=1, le=100),
        session: BrowserSession = Depends(current_session),
    ):
        rows = chats.list(session.user_id, offset, limit + 1)
        return {
            "items": [
                {k: r[k] for k in ("id", "title", "channel", "status", "updated_at")}
                for r in rows[:limit]
            ],
            "has_more": len(rows) > limit,
        }

    @app.get("/api/conversations/{key}")
    def history(
        key: str,
        before: int | None = Query(None, ge=1),
        session: BrowserSession = Depends(current_session),
    ):
        return view(session, key, before)

    @app.post("/api/conversations/{key}/select")
    def select_conversation(key: str, session: BrowserSession = Depends(current_session)):
        if not session.lock.acquire(blocking=False):
            raise ChatConflict("消息仍在处理中，暂不能切换会话")
        try:
            snapshot = view(session, key)
            session.conversation_id = key
            session.thread_id = agent_threads.get(key, uuid4().hex)
            return snapshot
        finally:
            session.lock.release()

    @app.post("/api/conversations/{key}/close")
    def close_conversation(
        key: str, request: Request, session: BrowserSession = Depends(current_session)
    ):
        chats.close(session.user_id, key, request.state.request_id)
        return {
            **view(session, key),
            "memory_status": record_service_end(session, key, request.state.request_id),
        }

    @app.post("/api/memory/forget")
    def forget_memory(body: ForgetRequest, session: BrowserSession = Depends(current_session)):
        """按服务端身份清除长期记忆，使同账号旧图线程不再可续聊。"""
        with ExitStack() as locks:
            acquire_or_conflict(evolution_lock, "正在分析经验，请稍后再试。")
            locks.callback(evolution_lock.release)
            with shop.registry_lock:
                owned = [
                    (token, s) for token, s in shop.sessions.items() if s.user_id == session.user_id
                ]
                if not any(s is session for _, s in owned):
                    raise HTTPException(401, "请重新登录")
                for _, s in owned:
                    acquire_or_conflict(s.lock, "该账号正在处理消息，请稍后再试。")
                    locks.callback(s.lock.release)
                counts = issues.forget(user=session.user_id, expired_only=False, apply=True)
                for token, _ in owned:
                    shop.sessions.pop(token, None)
            try:
                evolution_engine.run_evolution(trigger="forget")
            except Exception as exc:
                logging.getLogger(__name__).warning("遗忘后聚合待刷新 (%s)", type(exc).__name__)
                return {**counts, "recomputed": False}
            return {**counts, "recomputed": True}

    def admin_overview():
        snapshot = evolution_engine.overview()
        snapshot["metrics"].update(
            auto_interval=settings.evolution_interval_seconds,
            remote_rerank=bool(settings.ragflow_api_url and settings.ragflow_experience_rerank),
        )
        with decisions_lock:
            snapshot["recent_decisions"] = list(recent_decisions)
        return snapshot

    # ---------- 管理员：Agent 经验演化可视化后台 API ----------
    @app.get("/api/admin/evolution/overview")
    def admin_evolution_overview(_: BrowserSession = Depends(current_admin)):
        return admin_overview()

    @app.post("/api/admin/evolution/rehearse")
    def admin_evolution_rehearse(_: BrowserSession = Depends(current_admin)):
        acquire_or_conflict(evolution_lock, "经验演化分析正在运行中，请稍候。")
        try:
            return {"run": rehearse(evolution_engine), "overview": admin_overview()}
        finally:
            evolution_lock.release()

    @app.post("/api/admin/evolution/run")
    def admin_evolution_run(body: EvolutionRunRequest, _: BrowserSession = Depends(current_admin)):
        acquire_or_conflict(evolution_lock, "经验演化分析正在运行中，请稍候。")
        try:
            llm_used = False
            model = None
            if body.use_llm and settings.api_key.get_secret_value().strip():
                try:
                    model = create_deepseek_model(settings)
                    llm_used = True
                except Exception:
                    model = None
            runner = EvolutionEngine(
                issues,
                evolution_repo,
                support_knowledge_path=settings.support_path,
                model=model,
            )
            result = runner.run_evolution(
                min_frequency=body.min_frequency, use_llm=llm_used, trigger="web_admin"
            )
            refinement = result["run"]["summary"]["refinement"]
            return {
                "run": result["run"],
                "llm_fallback": bool(body.use_llm and not llm_used)
                or refinement["attempted"] > refinement["succeeded"]
                or result["run"]["summary"]["semantic"]["failed"],
                "overview": admin_overview(),
            }
        finally:
            evolution_lock.release()

    @app.post("/api/admin/evolution/proposals/{proposal_id}/review")
    def admin_evolution_review(
        proposal_id: str,
        body: ProposalReviewRequest,
        _: BrowserSession = Depends(current_admin),
    ):
        edits = {
            k: getattr(body, k)
            for k in (
                "question",
                "answer",
                "customer_reply",
                "applicability",
                "aliases",
                "required_context",
                "missing_information",
            )
            if getattr(body, k) is not None
        }
        acquire_or_conflict(evolution_lock, "正在分析经验，请稍后再试。")
        try:
            proposal = evolution_repo.review_proposal(
                proposal_id,
                body.action,
                edits=edits or None,
                review_note=body.review_note,
                preview_cases=preview_cases() if body.action == "preview" else None,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        finally:
            evolution_lock.release()
        result = {"proposal": proposal, "overview": admin_overview()}
        if body.action == "preview" and "holdout_preview" in proposal["comparison"]:
            result["holdout_preview"] = proposal["comparison"].pop("holdout_preview")
        return result

    @app.post("/api/admin/evolution/weights/{knowledge_id}/reset")
    def admin_evolution_weight_reset(
        knowledge_id: str,
        body: WeightResetRequest,
        _: BrowserSession = Depends(current_admin),
    ):
        try:
            stat = evolution_repo.reset_weight(knowledge_id, weight=body.weight, lock=body.lock)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        return {"stat": stat, "overview": admin_overview()}

    @app.post("/api/admin/evolution/export-ragflow")
    def admin_evolution_export(_: BrowserSession = Depends(current_admin)):
        return evolution_engine.export_ragflow(
            settings.resolved_evolution_db_path().parent / "ragflow_export"
        )

    @app.post("/api/admin/evolution/simulate")
    def admin_evolution_simulate(
        body: EvolutionSimulateRequest, _: BrowserSession = Depends(current_admin)
    ):
        """只读模拟本地质量知识检索（融合已发布经验与权重），供管理员即时验证演化效果。"""
        repo = JsonSupportRepository([settings.support_path], evolution_repository=evolution_repo)
        query = SupportQuery(
            category=body.category,
            issue=body.issue,
            environment=body.environment,
            task="quality",
        )
        matched = repo.find(query)
        weights = evolution_repo.weight_map()
        explained = (
            repo.explain_skipped_experience(query)
            if matched is None or matched.data_origin != "evolved_experience"
            else None
        )
        skip_reason = explained[0] if explained else None
        skipped_target = explained[1] if explained else None
        if matched is None:
            return {
                "matched": False,
                "result": None,
                "skip_reason": skip_reason,
                "skipped_target_knowledge_id": skipped_target,
            }
        target_id = matched.source.get("target_knowledge_id") or None
        selection_source = (
            ("evolved_target_optimization" if target_id else "evolved_new_solution")
            if matched.data_origin == "evolved_experience"
            else "local_static"
        )
        return {
            "matched": True,
            "skip_reason": skip_reason,
            "skipped_target_knowledge_id": skipped_target,
            "result": {
                "id": matched.id,
                "category": matched.category,
                "question": matched.question,
                "answer": matched.answer,
                "customer_reply": matched.customer_reply,
                "applicability": matched.applicability,
                "data_origin": matched.data_origin,
                "selection_source": selection_source,
                "target_knowledge_id": target_id,
                "handling": matched.source.get("handling", "basic_troubleshooting"),
                "weight": weights.get(matched.id, 1.0),
                "missing_information": matched.missing_information,
            },
        }

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def create_app() -> FastAPI:
    """供容器内 uvicorn --factory 启动的单一进程入口，不改变 orderagent-web 本机入口。"""
    return create_web_app(Settings.load())


def main() -> int:
    """启动单进程本地账号演示；账号需先显式初始化。"""
    parser = argparse.ArgumentParser(description="OrderAgent 本地聊天页面")
    parser.add_argument("--secure-cookie", action="store_true", help="HTTPS部署启用Secure Cookie")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--human-scenario", choices=["reply", "error", "close"], default="reply")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port须在1—65535之间")
    try:
        app = create_web_app(
            Settings.load(),
            secure_cookie=args.secure_cookie,
            development=args.development,
            human_scenario=args.human_scenario,
        )
    except Exception:
        print("启动失败，请检查账号库、数据路径及模型/RAG配置；敏感详情不会展示。")
        return 1
    print(f"聊天页面：http://127.0.0.1:{args.port}（人工与退货均为模拟）")
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
