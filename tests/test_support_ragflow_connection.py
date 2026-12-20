"""RAGFlow HTTP 连接复用、有界质量绑定缓存与失败清理离线回归测试。

纯移动自 test_support_latency_and_handoff.py，全部断言保持不变。
"""

import time
from threading import Event

import requests

from orderagent.integrations.ragflow import RagflowKnowledge, TimeoutRAGFlow
from orderagent.schemas.support_schema import SupportQuery
from orderagent.settings import Settings
from tests.test_ragflow_after_sales import FakeRagClient, Selector


def test_ragflow_reuses_http_session_and_bounded_quality_binding_only(monkeypatch):
    """TimeoutRAGFlow 复用连接且禁重试；仅普通质量查询按短 TTL 复用已校验绑定。"""
    # 1) 连接复用与零重试（保持原 timeout）。
    seen_sessions = []
    seen_timeouts = []

    class DummyResponse:
        def raise_for_status(self):
            return None

    def fake_get(self, url, **kwargs):
        seen_sessions.append(id(self))
        seen_timeouts.append(kwargs["timeout"])
        return DummyResponse()

    def fake_post(self, url, **kwargs):
        seen_sessions.append(id(self))
        seen_timeouts.append(kwargs["timeout"])
        return DummyResponse()

    monkeypatch.setattr(requests.Session, "get", fake_get)
    monkeypatch.setattr(requests.Session, "post", fake_post)
    client_http = TimeoutRAGFlow("k", "http://127.0.0.1:9380", 45)
    client_http.get("/datasets")
    client_http.post("/retrieval", json={})
    assert len(seen_sessions) == 2 and seen_sessions[0] == seen_sessions[1]
    assert seen_timeouts == [45, 45]
    assert client_http._session().get_adapter("https://").max_retries.total == 0

    # 支持显式注入自定义 session，不依赖 monkeypatch 检测。
    injected_calls = []

    class CustomSession:
        def __init__(self):
            self.cookies = {}

        def get(self, url, **kwargs):
            injected_calls.append(("GET", url, kwargs["timeout"]))
            return DummyResponse()

        def post(self, url, **kwargs):
            injected_calls.append(("POST", url, kwargs["timeout"]))
            return DummyResponse()

    client_inj = TimeoutRAGFlow("k", "http://127.0.0.1:9380", 12, session=CustomSession())
    client_inj.get("/datasets")
    client_inj.post("/retrieval", json={})
    assert [c[0] for c in injected_calls] == ["GET", "POST"]
    assert all(c[2] == 12 for c in injected_calls)

    # 2) 有界绑定 TTL：仅普通 quality 复用，退货/纯检索/过期/故障后必须实时核验。
    clock = [100.0]
    monkeypatch.setattr("orderagent.integrations.ragflow.time.monotonic", lambda: clock[0])

    class CountingClient(FakeRagClient):
        def __init__(self):
            super().__init__()
            self.dataset_calls = 0
            self.chat_calls = 0
            self.retrieve_calls = 0
            self.fail_retrieve = None

        def list_datasets(self, **kwargs):
            self.dataset_calls += 1
            return super().list_datasets(**kwargs)

        def list_chats(self, **kwargs):
            self.chat_calls += 1
            return super().list_chats(**kwargs)

        def retrieve(self, **kwargs):
            self.retrieve_calls += 1
            if self.fail_retrieve is not None:
                raise self.fail_retrieve
            return super().retrieve(**kwargs)

    settings = Settings(ragflow_binding_cache_ttl_seconds=30)
    repo = RagflowKnowledge(settings, None)
    client = CountingClient()
    repo.client = client
    repo.selector = Selector(
        {
            "applicable": True,
            "chunk_id": "chunk",
            "paragraph_start": 1,
            "paragraph_end": 1,
            "handling": "basic_troubleshooting",
            "customer_reply": "请检查声道平衡。",
        }
    )
    events = []
    repo._diagnostic = events.append
    q = SupportQuery(category="headphones", issue="左耳没声音")

    repo.find(q)
    repo.find(q)
    assert client.dataset_calls == 1 and client.chat_calls == 1
    assert client.retrieve_calls == 2  # 检索结果绝不缓存
    bm = [e for e in events if e["stage"] == "binding_metrics"]
    assert bm[0]["cached"] is False and bm[1]["cached"] is True

    # 退货与纯检索始终实时核验绑定。
    repo.find(SupportQuery(category="headphones", issue="能退货吗", task="return"))
    repo.find(q, retrieval_only=True)
    assert client.dataset_calls == 3 and client.chat_calls == 3

    # 过期后重新核验。
    clock[0] = 135.0
    repo.find(q)
    assert client.dataset_calls == 4 and client.chat_calls == 4

    # 检索发生 HTTP 鉴权错误时立即清空缓存。
    resp = requests.Response()
    resp.status_code = 401
    client.fail_retrieve = requests.HTTPError(response=resp)
    try:
        repo.find(q)
    except ValueError as exc:
        assert str(exc) == "RAG_AUTH_ERROR"
    client.fail_retrieve = None
    repo.find(q)
    assert client.dataset_calls == 5 and client.chat_calls == 5


def test_ragflow_binding_failure_non_blocking_and_clears_cache_and_session():
    """绑定失败不阻塞等 list_chats；非 requests 检索异常亦清缓存并关闭临时连接。"""
    started = Event()
    release = Event()
    closed_sessions = []

    class FakeSession:
        def __init__(self, tag):
            self.tag = tag
            self.cookies = {}

        def close(self):
            closed_sessions.append(self.tag)

    injected = FakeSession("injected")
    client_inj = TimeoutRAGFlow("k", "http://127.0.0.1:9380", 10, session=injected)
    client_inj.close_thread_session()
    assert "injected" not in closed_sessions

    class BlockingClient(FakeRagClient):
        def __init__(self):
            super().__init__()
            self.dataset_calls = 0
            self.chat_calls = 0
            self.fail_datasets = False
            self.fail_retrieve_exc = None
            self.session_closed = Event()

        def close_thread_session(self):
            self.session_closed.set()

        def list_datasets(self, **kwargs):
            self.dataset_calls += 1
            if self.fail_datasets:
                started.wait(timeout=1.0)
                resp = requests.Response()
                resp.status_code = 401
                raise requests.HTTPError(response=resp)
            return super().list_datasets(**kwargs)

        def list_chats(self, **kwargs):
            self.chat_calls += 1
            if self.fail_datasets:
                started.set()
                release.wait(timeout=5)
            return super().list_chats(**kwargs)

        def retrieve(self, **kwargs):
            if self.fail_retrieve_exc is not None:
                raise self.fail_retrieve_exc
            return super().retrieve(**kwargs)

    repo = RagflowKnowledge(Settings(ragflow_binding_cache_ttl_seconds=30), None)
    client = BlockingClient()
    repo.client = client
    repo.selector = Selector(
        {
            "applicable": True,
            "chunk_id": "chunk",
            "paragraph_start": 1,
            "paragraph_end": 1,
            "handling": "basic_troubleshooting",
            "customer_reply": "请检查声道平衡。",
        }
    )
    q = SupportQuery(category="headphones", issue="左耳没声音")
    # 1) 正常调用后一次性工作线程会关闭 session，且绑定被缓存。
    repo.find(q)
    assert client.session_closed.wait(timeout=1.0)
    assert client.dataset_calls == 1 and client.chat_calls == 1

    # 2) 非 requests 异常（如 SDK HTTP 200 业务错）也立即清空绑定缓存。
    client.fail_retrieve_exc = RuntimeError("dataset deleted")
    try:
        repo.find(q)
    except ValueError as exc:
        assert str(exc) == "RAG_RETRIEVAL_ERROR"
    client.fail_retrieve_exc = None
    assert repo._binding_cache is None

    # 3) list_datasets 秒级失败时不得阻塞等待挂起的 list_chats。
    client.session_closed.clear()
    client.fail_datasets = True
    t0 = time.perf_counter()
    try:
        repo.find(q)
    except ValueError as exc:
        assert str(exc) == "RAG_AUTH_ERROR"
    elapsed = time.perf_counter() - t0
    try:
        assert elapsed < 1.5
        assert repo._binding_cache is None
    finally:
        release.set()
    assert client.session_closed.wait(timeout=1.5)
