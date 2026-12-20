"""Web 路由拆分共享上下文、会话与通用请求守卫（从 web.py 纯移动拆分）。"""

import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Literal
from uuid import uuid4

from fastapi import HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from orderagent.accounts import AccountStore
from orderagent.evolution.engine import EvolutionEngine
from orderagent.evolution.repository import EvolutionRepository
from orderagent.integrations.handoff import MockHumanChatGateway
from orderagent.repositories.chat_repository import ChatRepository
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.settings import Settings
from orderagent.web_routes.diagnostics import write_record as _write_record

COOKIE_NAME = "orderagent_session"
ADMIN_COOKIE_NAME = "orderagent_admin_session"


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


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=1, max_length=256)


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


@dataclass
class WebRuntime:
    """单进程 Web 实例共享运行时依赖与会话/认证辅助，供各官方 APIRouter 复用。"""

    settings: Settings
    static_dir: Path
    accounts: AccountStore
    chats: ChatRepository
    human_gateway: MockHumanChatGateway
    issues: IssueRepository
    evolution_repo: EvolutionRepository
    evolution_engine: EvolutionEngine
    evolution_lock: Lock
    decisions_lock: Lock
    recent_decisions: deque[dict]
    agent_threads: dict[str, str]
    catalog: list[dict] | None
    agent: Any
    observability: Any
    shop: LoginArea
    admin: LoginArea
    secure_cookie: bool
    log_dir: Path
    log_lock: Lock
    log_secrets: Any

    def login_area(self, request: Request) -> LoginArea:
        return self.admin if request.scope["route"].path.startswith("/api/admin/") else self.shop

    def set_session_cookie(
        self, area: LoginArea, response: Response, token: str, max_age: int
    ) -> None:
        """会话Cookie统一HttpOnly/SameSite=Strict，HTTPS部署由--secure-cookie开启Secure。"""
        response.set_cookie(
            area.cookie,
            token,
            path=area.path,
            httponly=True,
            samesite="strict",
            secure=self.secure_cookie,
            max_age=max_age,
        )

    def write_record(self, name: str, record: dict) -> None:
        _write_record(self.log_dir, self.log_lock, self.log_secrets, name, record)

    def memory_context(self, session: BrowserSession, conversation: str) -> ToolContext:
        try:
            issue = self.issues.linked(session.user_id, conversation)
            events = self.issues.get(session.user_id, issue)["events"] if issue else []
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

    def record_service_end(self, session: BrowserSession, conversation: str, request_id: str):
        try:
            issue = self.issues.linked(session.user_id, conversation)
            if issue:
                self.issues.append(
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

    def new_conversation(self, session: BrowserSession) -> None:
        """新咨询与登录分离；不删除历史或结束旧人工。"""
        key = self.chats.create(session.user_id, session.log_id)
        session.conversation_id = key
        session.thread_id = uuid4().hex
        self.agent_threads[key] = session.thread_id

    def view(self, session: BrowserSession, key: str, before=None) -> dict:
        row = self.chats.get(session.user_id, key)
        writable = row["status"] != "closed" and (
            row["channel"] == "human"
            or (
                row["owner"] == session.log_id
                and key in self.agent_threads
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
            "messages": self.chats.messages(session.user_id, key, before=before),
        }

    def authenticated_session(self, request: Request, area: LoginArea) -> BrowserSession:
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
        account = self.accounts.get(session.username) if session.username else None
        if not area.accepts(account, session):
            raise HTTPException(401, "请重新登录。")
        return session

    def session_info(self, request: Request, response: Response) -> dict:
        if is_cross_site(request):
            raise HTTPException(403, "请从本地聊天页面发起请求。")
        area = self.login_area(request)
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
            account = self.accounts.get(session.username) if session.username else None
            authenticated = area.accepts(account, session)
            snapshot = {}
            if area is self.shop:
                if authenticated and not session.conversation_id:
                    self.new_conversation(session)
                snapshot = (
                    self.view(session, session.conversation_id)
                    if authenticated
                    else {"messages": []}
                )
            self.set_session_cookie(
                area, response, token, max(0, int(session.expires_at - time.time()))
            )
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

    def login(self, body: LoginRequest, request: Request, response: Response) -> dict:
        area = self.login_area(request)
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
            account = self.accounts.authenticate(body.username, body.password)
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
            self.set_session_cookie(area, response, new_token, 3600)
            return {"ok": True}
        finally:
            previous.lock.release()

    def logout(self, request: Request, response: Response) -> dict:
        area = self.login_area(request)
        session = self.authenticated_session(request, area)
        acquire_or_conflict(session.lock, "消息仍在处理中，请稍后退出。")
        try:
            with area.registry_lock:
                area.sessions.pop(request.cookies.get(area.cookie, ""), None)
            response.delete_cookie(
                area.cookie,
                path=area.path,
                secure=self.secure_cookie,
                httponly=True,
                samesite="strict",
            )
            return {"ok": True}
        finally:
            session.lock.release()
