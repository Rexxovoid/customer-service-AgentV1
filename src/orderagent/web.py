"""本地聊天页面接入：HTTP会话连接现有官方Agent图，不重新定义业务规则。"""

import argparse
import asyncio
import logging
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4

import uvicorn
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from orderagent.accounts import DEFAULT_DB, AccountStore
from orderagent.agents.agent_factory import create_order_agent
from orderagent.evolution.engine import EvolutionEngine
from orderagent.evolution.repository import EvolutionRepository
from orderagent.integrations.handoff import MockHumanChatGateway
from orderagent.observability import get_observability
from orderagent.repositories.chat_repository import ChatConflict, ChatRepository
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.settings import Settings
from orderagent.web_routes import (
    ADMIN_COOKIE_NAME,
    COOKIE_NAME,
    BrowserSession,
    LoginArea,
    LoginRequest,
    WebRuntime,
    acquire_or_conflict,
    is_cross_site,
    origin_mismatch,
)
from orderagent.web_routes.admin import (
    EvolutionRunRequest,
    EvolutionSimulateRequest,
    ProposalReviewRequest,
    WeightResetRequest,
    build_admin_router,
)
from orderagent.web_routes.diagnostics import (
    MEMORY_DIAGNOSTIC_FIELDS,
    MODEL_OUTPUT_FIELDS,
    ORDER_SOURCE_FIELDS,
    RAG_DIAGNOSTIC_FIELDS,
    TOOL_EXECUTION_FIELDS,
    error_metadata,
    event_fields,
    summarize_quality_decision,
    summarize_rag,
    summarize_steps,
)
from orderagent.web_routes.health import build_health_router
from orderagent.web_routes.shop import (
    MAX_CATALOG_HIGHLIGHTS,
    MAX_ORDER_CARDS,
    MAX_PRODUCT_CARDS,
    ChatRequest,
    ForgetRequest,
    build_shop_router,
    load_catalog,
    turn_cards,
)

STATIC_DIR = Path(__file__).with_name("static")
DEFAULT_TRUSTED_HOSTS = ("127.0.0.1", "localhost", "[::1]", "orderagent", "host.docker.internal")

__all__ = [
    "ADMIN_COOKIE_NAME",
    "BrowserSession",
    "COOKIE_NAME",
    "ChatRequest",
    "EvolutionRunRequest",
    "EvolutionSimulateRequest",
    "ForgetRequest",
    "LoginArea",
    "LoginRequest",
    "MAX_CATALOG_HIGHLIGHTS",
    "MAX_ORDER_CARDS",
    "MAX_PRODUCT_CARDS",
    "MEMORY_DIAGNOSTIC_FIELDS",
    "MODEL_OUTPUT_FIELDS",
    "ORDER_SOURCE_FIELDS",
    "ProposalReviewRequest",
    "RAG_DIAGNOSTIC_FIELDS",
    "STATIC_DIR",
    "TOOL_EXECUTION_FIELDS",
    "WeightResetRequest",
    "acquire_or_conflict",
    "create_app",
    "create_web_app",
    "event_fields",
    "is_cross_site",
    "load_catalog",
    "main",
    "origin_mismatch",
    "summarize_quality_decision",
    "summarize_rag",
    "summarize_steps",
    "turn_cards",
]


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
    log_dir = (
        Path(log_dir) if log_dir is not None else settings.after_sales_db_path.parent / "logs"
    )
    ctx = WebRuntime(
        settings=settings,
        static_dir=STATIC_DIR,
        accounts=accounts,
        chats=chats,
        human_gateway=human_gateway,
        issues=issues,
        evolution_repo=evolution_repo,
        evolution_engine=evolution_engine,
        evolution_lock=evolution_lock,
        decisions_lock=decisions_lock,
        recent_decisions=recent_decisions,
        agent_threads=agent_threads,
        catalog=catalog,
        agent=agent,
        observability=observability,
        shop=shop,
        admin=admin,
        secure_cookie=secure_cookie,
        log_dir=log_dir,
        log_lock=Lock(),
        log_secrets=settings.secret_values(),
    )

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
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(DEFAULT_TRUSTED_HOSTS))

    @app.exception_handler(LookupError)
    async def missing_conversation(request, exc):
        request.state.error = {
            "error_type": type(exc).__name__,
            "cause_type": None,
            "root_cause_type": None,
            "cause_category": "not_found",
        }
        return JSONResponse(
            {"detail": "会话不存在或无权访问", "request_id": request.state.request_id},
            status_code=404,
        )

    @app.exception_handler(ChatConflict)
    async def conflicting_chat(request, exc):
        request.state.error = {
            "error_type": type(exc).__name__,
            "cause_type": None,
            "root_cause_type": None,
            "cause_category": "conflict",
        }
        return JSONResponse(
            {"detail": str(exc), "request_id": request.state.request_id}, status_code=409
        )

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
                ctx.write_record(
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

    app.include_router(build_health_router(ctx))
    app.include_router(build_shop_router(ctx))
    app.include_router(build_admin_router(ctx))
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
