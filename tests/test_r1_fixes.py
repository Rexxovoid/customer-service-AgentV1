"""Round 1 R3 修复的黑盒回归测试。"""

import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from orderagent.accounts import AccountStore, initialize
from orderagent.agents.agent_factory import create_order_agent
from orderagent.evolution.engine import DraftRefinement, EvolutionEngine
from orderagent.evolution.rehearsal import rehearse
from orderagent.evolution.repository import EvolutionRepository
from orderagent.integrations.ragflow import RuleSelection
from orderagent.repositories.chat_repository import ChatRepository
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.repositories.support_repository import normalize_issue
from orderagent.settings import Settings
from orderagent.web import COOKIE_NAME, create_web_app
from tests.fake_chat_model import ScriptedChatModel, tool_call


def _base_rule_selection(**overrides):
    payload = {
        "applicable": True,
        "chunk_id": "HP-01",
        "paragraph_start": 1,
        "paragraph_end": 2,
        "handling": "basic_troubleshooting",
    }
    payload.update(overrides)
    return payload


def _read_log(log_dir, bucket: str, request_id: str) -> dict:
    path = log_dir / bucket / f"{request_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _setup_accounts(tmp_path):
    accounts = AccountStore(tmp_path / "accounts.sqlite3")
    initialize(
        accounts,
        {
            "DEMO-U-004": {"order_count": 1, "example_order_ids": []},
            "OTHER": {"order_count": 0, "example_order_ids": []},
        },
        tmp_path / "credentials.json",
        True,
    )
    accounts.reset("demo_demo-u-004", "test-password")
    accounts.reset("demo_other", "other-password")
    accounts.ensure_admin("admin", "admin-pass-123")
    return accounts


def _login_shop(
    client: TestClient, username: str = "demo_demo-u-004", password: str = "test-password"
):
    anon = client.get("/api/session").json()
    client.headers["X-CSRF-Token"] = anon["csrf_token"]
    assert (
        client.post("/api/login", json={"username": username, "password": password}).status_code
        == 200
    )
    snap = client.get("/api/session").json()
    client.headers["X-CSRF-Token"] = snap["csrf_token"]
    return snap


def _login_admin(client: TestClient, username: str = "admin", password: str = "admin-pass-123"):
    anon = client.get("/api/admin/session").json()
    client.headers["X-CSRF-Token"] = anon["csrf_token"]
    assert (
        client.post(
            "/api/admin/login", json={"username": username, "password": password}
        ).status_code
        == 200
    )
    snap = client.get("/api/admin/session").json()
    client.headers["X-CSRF-Token"] = snap["csrf_token"]
    return snap


# ---------- 1. RuleSelection 归一化与严格校验 ----------


@pytest.mark.parametrize(
    ("field", "raw_value"),
    [
        ("clarifying_slot", ""),
        ("clarifying_slot", "   "),
        ("last_advice_feedback", ""),
        ("last_advice_feedback", " \t "),
    ],
)
def test_rule_selection_blank_optional_literals_normalize_to_none(field, raw_value):
    selection = RuleSelection.model_validate(_base_rule_selection(**{field: raw_value}))
    assert getattr(selection, field) is None


def test_rule_selection_null_strings_lists_and_step_truncation():
    selection = RuleSelection.model_validate(
        _base_rule_selection(
            clarifying_question=None,
            customer_reply=None,
            missing_information=None,
            unconfirmed_steps=None,
        )
    )
    assert selection.clarifying_question == ""
    assert selection.customer_reply == ""
    assert selection.missing_information == []
    assert selection.unconfirmed_steps == []

    truncated = RuleSelection.model_validate(
        _base_rule_selection(
            unconfirmed_steps=["重启耳机", "重置充电盒", "重新配对蓝牙", "换台手机再试"]
        )
    )
    assert truncated.unconfirmed_steps == ["重启耳机", "重置充电盒", "重新配对蓝牙"]


@pytest.mark.parametrize(
    "bad_overrides",
    [
        {"clarifying_slot": "invalid"},
        {"last_advice_feedback": "invalid"},
        {"unexpected_field": "禁止额外字段"},
    ],
)
def test_rule_selection_rejects_invalid_literals_and_extra_fields(bad_overrides):
    with pytest.raises(ValidationError):
        RuleSelection.model_validate(_base_rule_selection(**bad_overrides))


# ---------- 2. 商城 Web 路由与诊断日志边界 ----------


def test_shop_pre_agent_rejections_and_human_channel_skip_agent_logs(tmp_path):
    log_dir = tmp_path / "logs"
    settings = Settings(after_sales_db_path=tmp_path / "after_sales.sqlite3")
    model = ScriptedChatModel(responses=[AIMessage(content="收到")])
    graph = create_order_agent(settings, model=model)
    accounts = _setup_accounts(tmp_path)
    app = create_web_app(settings, graph=graph, log_dir=log_dir, accounts=accounts)

    with TestClient(app, base_url="http://127.0.0.1") as client:
        _login_shop(client)

        # 409 会话 ID 不匹配（Agent 前拒绝）
        r409 = client.post(
            "/api/chat",
            json={
                "message": "我刚买的耳机左耳突然没声音了",
                "conversation_id": "0" * 32,
            },
        )
        assert r409.status_code == 409
        rid409 = r409.json()["request_id"]
        assert not (log_dir / "agent" / f"{rid409}.json").exists()
        log409 = _read_log(log_dir, "requests", rid409)
        assert log409["http_status"] == 409
        assert log409["error_type"] == "ChatConflict"
        assert log409["cause_category"] == "conflict"

        # 404 会话不存在（Agent 前拒绝）
        r404 = client.get(f"/api/conversations/{'f' * 32}")
        assert r404.status_code == 404
        rid404 = r404.json()["request_id"]
        assert not (log_dir / "agent" / f"{rid404}.json").exists()
        log404 = _read_log(log_dir, "requests", rid404)
        assert log404["http_status"] == 404
        assert log404["error_type"] == "LookupError"
        assert log404["cause_category"] == "not_found"

        # 人工渠道对话不写空 agent/<request_id>.json
        model.responses = [
            tool_call(
                "handoff_to_human",
                {"request_human": True, "topic": "quality", "reason": "耳机一直没声"},
            )
        ]
        r_handoff = client.post(
            "/api/chat", json={"message": "刚才试了重新配对还是左耳没声，转人工吧"}
        )
        assert r_handoff.status_code == 200
        assert (log_dir / "agent" / f"{r_handoff.json()['request_id']}.json").exists()

        r_human = client.post("/api/chat", json={"message": "你好，我这边耳机还是没声音"})
        assert r_human.status_code == 200
        assert r_human.json()["role"] == "simulated_agent"
        rid_human = r_human.json()["request_id"]
        assert not (log_dir / "agent" / f"{rid_human}.json").exists()
        assert _read_log(log_dir, "requests", rid_human)["http_status"] == 200

    # 503 未配置模型（Agent 前拒绝）
    keyless_log_dir = tmp_path / "keyless_logs"
    keyless_settings = Settings(
        after_sales_db_path=tmp_path / "keyless.sqlite3",
        evolution_interval_seconds=0,
    )
    keyless_app = create_web_app(keyless_settings, log_dir=keyless_log_dir, accounts=accounts)
    with TestClient(keyless_app, base_url="http://127.0.0.1") as kclient:
        _login_shop(kclient)
        r503 = kclient.post("/api/chat", json={"message": "那键盘充电老充不进去怎么办"})
        assert r503.status_code == 503
        rid503 = r503.json()["request_id"]
        assert not (keyless_log_dir / "agent" / f"{rid503}.json").exists()
        log503 = _read_log(keyless_log_dir, "requests", rid503)
        assert log503["http_status"] == 503
        assert log503["error_type"] == "HTTPException"


def test_mismatched_conversation_id_when_session_none_returns_409_without_orphan(
    tmp_path, monkeypatch
):
    log_dir = tmp_path / "logs"
    settings = Settings(after_sales_db_path=tmp_path / "after_sales.sqlite3")
    chats = ChatRepository(settings.after_sales_db_path.parent / "chat" / "chat.sqlite3")
    graph = create_order_agent(
        settings, model=ScriptedChatModel(responses=[AIMessage(content="ok")])
    )
    accounts = _setup_accounts(tmp_path)
    app = create_web_app(settings, graph=graph, log_dir=log_dir, accounts=accounts, chats=chats)

    with TestClient(app, base_url="http://127.0.0.1") as client:
        anon = client.get("/api/session").json()
        client.headers["X-CSRF-Token"] = anon["csrf_token"]
        monkeypatch.setattr(
            "orderagent.web_routes.secrets.token_urlsafe", lambda n=32: "fixed-token"
        )
        assert (
            client.post(
                "/api/login",
                json={"username": "demo_demo-u-004", "password": "test-password"},
            ).status_code
            == 200
        )
        # 跳过 GET /api/session，使 session.conversation_id 保持为 None
        client.headers["X-CSRF-Token"] = "fixed-token"
        res = client.post(
            "/api/chat",
            json={
                "message": "我刚买的耳机左耳突然没声音了",
                "conversation_id": "a" * 32,
            },
        )
        assert res.status_code == 409
        rid = res.json()["request_id"]
        assert chats.list("DEMO-U-004") == []
        assert not (log_dir / "agent" / f"{rid}.json").exists()
        assert _read_log(log_dir, "requests", rid)["cause_category"] == "conflict"


def test_memory_write_failed_response_includes_conversation_id(tmp_path, monkeypatch):
    settings = Settings(after_sales_db_path=tmp_path / "after_sales.sqlite3")
    model = ScriptedChatModel(responses=[])
    graph = create_order_agent(settings, model=model)
    accounts = _setup_accounts(tmp_path)
    app = create_web_app(settings, graph=graph, log_dir=tmp_path / "logs", accounts=accounts)

    with TestClient(app, base_url="http://127.0.0.1") as client:
        snap = _login_shop(client)
        conv_id = snap["conversation"]["id"]
        issues = IssueRepository(settings.after_sales_db_path.parent / "chat" / "chat.sqlite3")
        iid = issues.append(
            "DEMO-U-004",
            None,
            "statement",
            {"text": "我刚买的耳机左耳突然没声音了"},
            "user_statement",
            "seed-s1",
            conversation=conv_id,
        )
        issues.link("DEMO-U-004", iid, conv_id)

        def fail_append(*args, **kwargs):
            raise RuntimeError("simulated memory failure")

        monkeypatch.setattr(IssueRepository, "append", fail_append)
        model.responses = [
            tool_call(
                "handoff_to_human",
                {"request_human": True, "topic": "quality", "reason": "耳机左耳没声音"},
            )
        ]
        res = client.post(
            "/api/chat",
            json={"message": "刚才试了重新配对还是左耳没声，帮我转人工吧"},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["memory_status"] == "write_failed"
        assert data["conversation_id"] == conv_id


def test_select_conversation_valid_and_invalidated_before_lock(tmp_path, monkeypatch):
    import orderagent.web_routes.shop as shop_mod

    settings = Settings(after_sales_db_path=tmp_path / "after_sales.sqlite3")
    graph = create_order_agent(
        settings, model=ScriptedChatModel(responses=[AIMessage(content="好的")])
    )
    accounts = _setup_accounts(tmp_path)
    app = create_web_app(settings, graph=graph, log_dir=tmp_path / "logs", accounts=accounts)

    with TestClient(app, base_url="http://127.0.0.1") as client:
        snap = _login_shop(client)
        first_conv = snap["conversation"]["id"]
        assert (
            client.post("/api/chat", json={"message": "我刚买的耳机左耳突然没声音了"}).status_code
            == 200
        )
        assert client.post("/api/reset", json={}).status_code == 200

        # 正常切换会话
        selected = client.post(f"/api/conversations/{first_conv}/select", json={})
        assert selected.status_code == 200
        assert selected.json()["conversation"]["id"] == first_conv

        # 模拟在等待/进入锁体前会话已被另一请求登出失效
        cookie_val = client.cookies.get(COOKIE_NAME)
        csrf_val = client.headers["X-CSRF-Token"]
        orig_acquire = shop_mod.acquire_or_conflict

        def invalidate_before_lock(lock, message):
            if message == "消息仍在处理中，暂不能切换会话":
                with TestClient(app, base_url="http://127.0.0.1") as other:
                    other.cookies.set(COOKIE_NAME, cookie_val)
                    other.headers["X-CSRF-Token"] = csrf_val
                    assert other.post("/api/logout", json={}).status_code == 200
            return orig_acquire(lock, message)

        monkeypatch.setattr(shop_mod, "acquire_or_conflict", invalidate_before_lock)
        res = client.post(f"/api/conversations/{first_conv}/select", json={})
        assert res.status_code == 401


# ---------- 3. 管理端路由与经验演化仓储/引擎 ----------


def test_admin_review_proposal_fixes_and_error_responses(tmp_path):
    settings = Settings(
        after_sales_db_path=tmp_path / "after_sales.sqlite3",
        evolution_interval_seconds=0,
    )
    accounts = _setup_accounts(tmp_path)
    app = create_web_app(settings, graph=object(), log_dir=tmp_path / "logs", accounts=accounts)
    issues = IssueRepository(settings.after_sales_db_path.parent / "chat" / "chat.sqlite3")
    for idx, text in enumerate(["那键盘充电老充不进去怎么办", "键盘充不上电咋办呀"]):
        issues.append(f"U-KB-{idx}", None, "statement", {"text": text}, "user_statement", f"k{idx}")
    for idx, text in enumerate(["我刚买的耳机左耳突然没声音了", "耳机左边没声右边正常怎么办"]):
        issues.append(f"U-HP-{idx}", None, "statement", {"text": text}, "user_statement", f"h{idx}")

    with TestClient(app, base_url="http://127.0.0.1") as client:
        _login_admin(client)
        run_res = client.post(
            "/api/admin/evolution/run", json={"min_frequency": 2, "use_llm": False}
        )
        assert run_res.status_code == 200
        proposals = run_res.json()["overview"]["proposals"]
        kb_prop = next(p for p in proposals if p["category"] == "keyboards")
        hp_prop = next(p for p in proposals if p["category"] == "headphones")
        kb_url = f"/api/admin/evolution/proposals/{kb_prop['id']}/review"
        hp_url = f"/api/admin/evolution/proposals/{hp_prop['id']}/review"

        # review_note 省略保留原值，空字符串清除原值
        r1 = client.post(kb_url, json={"action": "update", "review_note": "初审待复核"})
        assert r1.status_code == 200
        assert r1.json()["proposal"]["review_note"] == "初审待复核"

        r2 = client.post(kb_url, json={"action": "update", "question": "键盘充不上电怎么排查？"})
        assert r2.status_code == 200
        assert r2.json()["proposal"]["review_note"] == "初审待复核"

        r3 = client.post(kb_url, json={"action": "update", "review_note": ""})
        assert r3.status_code == 200
        assert r3.json()["proposal"]["review_note"] == ""

        # publish 重复发布返回 400；对已 publish 执行 reject 返回 400
        pub = client.post(kb_url, json={"action": "publish"})
        assert pub.status_code == 200
        assert pub.json()["proposal"]["status"] == "published"
        assert pub.json()["proposal"]["comparison"]
        assert client.post(kb_url, json={"action": "publish"}).status_code == 400
        assert client.post(kb_url, json={"action": "reject"}).status_code == 400

        # rollback 后再 update 清空过期的 comparison
        rb = client.post(kb_url, json={"action": "rollback"})
        assert rb.status_code == 200
        assert rb.json()["proposal"]["status"] == "rolled_back"
        upd_rb = client.post(
            kb_url, json={"action": "update", "customer_reply": "先换根原装充电线连电脑口试试。"}
        )
        assert upd_rb.status_code == 200
        assert upd_rb.json()["proposal"]["status"] == "rolled_back"
        assert upd_rb.json()["proposal"]["comparison"] == {}

        # reject 已驳回的草案返回 400
        rej = client.post(hp_url, json={"action": "reject"})
        assert rej.status_code == 200
        assert rej.json()["proposal"]["status"] == "rejected"
        assert client.post(hp_url, json={"action": "reject"}).status_code == 400

        # 缺失草案 ID 或缺失权重 ID 返回演化域 404 文案（非商城会话 404 文案）
        miss_p = client.post(
            "/api/admin/evolution/proposals/EVO-MISSING/review", json={"action": "update"}
        )
        assert miss_p.status_code == 404
        assert miss_p.json()["detail"] == "经验草案不存在"
        assert miss_p.json()["detail"] != "会话不存在或无权访问"

        miss_w = client.post(
            "/api/admin/evolution/weights/MISSING-KID/reset",
            json={"weight": 1.0, "lock": False},
        )
        assert miss_w.status_code == 404
        assert miss_w.json()["detail"] == "知识统计记录不存在"
        assert miss_w.json()["detail"] != "会话不存在或无权访问"

        # ValidationError 转为友好 400 文案，不泄露 Pydantic 错误链接
        evo_repo = EvolutionRepository(
            settings.resolved_evolution_db_path(), support_path=settings.support_path
        )
        _, bad_prop = evo_repo.upsert_proposal(
            fingerprint="manual:bad-empty-answer",
            kind="new_solution",
            category="mice",
            target_knowledge_id=None,
            question="鼠标左键点不动怎么办",
            answer="",
            customer_reply="先换个 USB 口试试看。",
            applicability="通用低风险",
            aliases=["鼠标点不动"],
            required_context=[],
            missing_information=[],
            evidence_summary=["鼠标左键点不动"],
            sample_count=2,
            metrics={},
        )
        bad_res = client.post(
            f"/api/admin/evolution/proposals/{bad_prop['id']}/review",
            json={"action": "publish"},
        )
        assert bad_res.status_code == 400
        assert bad_res.json()["detail"] == "经验字段格式不合法，请检查标题、回复及条件格式。"
        assert "pydantic" not in bad_res.text.lower()
        assert "http" not in bad_res.text.lower()


def test_run_if_changed_ignores_synthetic_rehearsal_runs(tmp_path):
    issues = IssueRepository(tmp_path / "chat.sqlite3")
    evo = EvolutionRepository(tmp_path / "experience.sqlite3")
    support_path = Settings().support_path
    for idx, text in enumerate(
        ["我刚买的耳机左耳突然没声音了", "刚才试了重新配对还是左耳没声，右耳正常"]
    ):
        issues.append(f"U-R-{idx}", None, "statement", {"text": text}, "user_statement", f"s-{idx}")

    engine = EvolutionEngine(issues, evo, support_knowledge_path=support_path)
    first = engine.run_if_changed()
    assert first is not None
    assert first["run"]["trigger"] == "auto"

    rehearse(engine)
    latest = evo.list_runs(limit=1)[0]
    assert latest["trigger"] == "synthetic"
    count_before = evo.run_count()

    assert engine.run_if_changed() is None
    assert evo.run_count() == count_before


def test_refine_draft_filters_punctuation_only_llm_aliases(tmp_path):
    issues = IssueRepository(tmp_path / "chat.sqlite3")
    evo = EvolutionRepository(tmp_path / "experience.sqlite3")
    for idx, text in enumerate(["那键盘充电老充不进去怎么办", "我的键盘插上线也充不进电"]):
        issues.append(f"U-K-{idx}", None, "statement", {"text": text}, "user_statement", f"k-{idx}")

    model = Mock()
    model.with_structured_output.return_value.invoke.return_value = DraftRefinement(
        question="键盘充不进电怎么排查？",
        answer="若无发烫或异味，可更换原装线并直连电脑主板 USB 口充电测试。",
        customer_reply="如果没发烫，可以先换一根原装线直连电脑 USB 口试试看。",
        aliases=["", "   ", "？？", "！。", "键盘充不进电"],
    )
    engine = EvolutionEngine(
        issues, evo, support_knowledge_path=Settings().support_path, model=model
    )
    result = engine.run_evolution(min_frequency=2, use_llm=True)
    assert result["run"]["summary"]["refinement"]["succeeded"] == 1

    (proposal,) = evo.list_proposals(status="draft")
    assert all(normalize_issue(alias) for alias in proposal["aliases"])
    assert "键盘充不进电" in proposal["aliases"]
    assert "？？" not in proposal["aliases"]
    assert "！。" not in proposal["aliases"]

    published = evo.review_proposal(proposal["id"], "publish")
    assert published["status"] == "published"
