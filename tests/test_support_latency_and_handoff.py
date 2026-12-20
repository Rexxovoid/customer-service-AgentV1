"""首轮单品类质量链路提速、RAGFlow 连接/绑定复用与低风险无规则澄清的离线回归测试。

全部使用临时 SQLite、口语化用户提问与离线替身，不访问外部服务、真实知识库或 .env。
"""

import time
from threading import Event

import requests
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from orderagent.agents.agent_factory import create_order_agent
from orderagent.evaluation.runner import Collector, FixtureKnowledge
from orderagent.evolution.cli import build_engine
from orderagent.integrations.ragflow import RagflowKnowledge, RuleSelection, TimeoutRAGFlow
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.schemas.support_schema import SupportKnowledge, SupportQuery
from orderagent.settings import Settings
from orderagent.support_symptoms import (
    contains_contact_or_pii,
    detect_assumed_unstated_os,
    extract_explicit_environment,
    match_clarification_answer,
    match_environment_supplement,
    match_explicit_handoff_request,
    match_followup_safety_risk,
    match_single_category_quality,
    match_troubleshooting_feedback,
    pick_low_risk_clarification,
    symptom_label,
)
from orderagent.tools.support_tools import (
    ASK_LAST_ADVICE_RESULT,
    NO_RULE_CLARIFY_REASON,
    OFFER_HANDOFF_AFTER_TRIED_REASON,
    POST_CLARIFY_MODEL_REASON,
    SAFETY_HANDOFF_PREFIX,
    displayed_advice_text,
)
from tests.fake_chat_model import ScriptedChatModel, tool_call
from tests.test_ragflow_after_sales import FakeRagClient, Selector
from tests.test_support_tools import RecordingGateway


def _make_no_rule_rag(decision: str | None = "not_applicable"):
    rag = object.__new__(RagflowKnowledge)
    rag.client = FakeRagClient()
    rag.dataset_name = "售后规则知识库"
    rag.assistant_name = "售后助手"
    rag.selector = Selector(
        RuleSelection(
            applicable=False,
            chunk_id="",
            paragraph_start=0,
            paragraph_end=0,
            handling="human",
            decision=decision,
        )
    )
    return rag


def test_deterministic_first_turn_skips_two_model_waits_and_keeps_official_tools(
    tmp_path, monkeypatch
):
    """明确首轮单品类质量问句经 middleware 顺序走原记忆与查询工具，零主模型规划往返。"""
    memory = IssueRepository(tmp_path / "chat.sqlite3")
    real_stub = ScriptedChatModel(responses=[AIMessage(content="不应调用主模型")])
    monkeypatch.setattr(
        "orderagent.agents.agent_factory.create_deepseek_model",
        lambda settings: real_stub,
    )
    settings = Settings(
        after_sales_db_path=tmp_path / "state.sqlite3",
        support_deterministic_routing=True,
    )
    graph = create_order_agent(
        settings,
        issue_repository=memory,
        support_repository=FixtureKnowledge("basic_headphone_rule"),
    )
    collector = Collector()
    state = graph.invoke(
        {"messages": [HumanMessage(content="我的耳机左耳没有声音", id="m-first-1")]},
        config={"configurable": {"thread_id": "t-fast-1"}, "callbacks": [collector]},
        context=ToolContext(user_id="DEMO-U-004", conversation_id="conv-fast-1"),
    )
    # 省去 record_issue_memory 前后两次主模型等待，且最终回复仍走原工具。
    assert len(real_stub._requests) == 0
    assert state["support_phase"] == "advised"
    executed = [
        e["data"]["tool"]
        for e in collector.events
        if e["name"] == "tool_execution_diagnostic"
        and e["data"].get("stage") == "tool_execution"
        and e["data"].get("executed") is True
    ]
    assert executed == ["record_issue_memory", "query_quality_support"]
    ai_names = [m.name for m in state["messages"] if isinstance(m, AIMessage) and m.name]
    assert ai_names[:2] == ["deterministic_quality_memory", "deterministic_quality_query"]

    # 原文记忆已逐字写入 SQLite 并关联会话。
    issues = memory.list("DEMO-U-004")
    assert len(issues) == 1
    saved = memory.get("DEMO-U-004", issues[0]["id"])
    assert any(
        ev["kind"] == "statement"
        and ev["source"] == "user_statement"
        and ev["payload"]["text"] == "我的耳机左耳没有声音"
        for ev in saved["events"]
    )


def test_deterministic_routing_gate_rollback_and_safety_preserved(tmp_path, monkeypatch):
    """默认不影响注入假模型；配置开关可回退；充电很烫仍强制安全提醒转人工。"""
    # 1) 注入假模型时默认关闭确定性短路，兼容原有测试。
    injected = ScriptedChatModel(responses=[AIMessage(content="假模型答复")])
    g_fake = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "fake.sqlite3"),
        model=injected,
        issue_repository=IssueRepository(tmp_path / "fake_chat.sqlite3"),
    )
    res_fake = g_fake.invoke(
        {"messages": [HumanMessage(content="我的鼠标滚轮乱跳", id="m-f")]},
        config={"configurable": {"thread_id": "t-fake"}},
        context=ToolContext(user_id="DEMO-U-004", conversation_id="c-fake"),
    )
    assert len(injected._requests) == 1
    assert res_fake["messages"][-1].text == "假模型答复"

    # 2) SUPPORT_DETERMINISTIC_ROUTING=false 可立即回退到主模型规划。
    real_stub = ScriptedChatModel(responses=[AIMessage(content="回退主模型")])
    monkeypatch.setattr(
        "orderagent.agents.agent_factory.create_deepseek_model",
        lambda settings: real_stub,
    )
    g_off = create_order_agent(
        Settings(
            after_sales_db_path=tmp_path / "off.sqlite3",
            support_deterministic_routing=False,
        ),
        issue_repository=IssueRepository(tmp_path / "off_chat.sqlite3"),
    )
    res_off = g_off.invoke(
        {"messages": [HumanMessage(content="我的鼠标滚轮乱跳", id="m-off")]},
        config={"configurable": {"thread_id": "t-off"}},
        context=ToolContext(user_id="DEMO-U-004", conversation_id="c-off"),
    )
    assert len(real_stub._requests) == 1
    assert res_off["messages"][-1].text == "回退主模型"

    # 3) 安全风险问句走原工具链，绝不跳过停用断电与勿拆机提醒。
    gw = RecordingGateway()
    g_risk = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "risk.sqlite3"),
        model=ScriptedChatModel(responses=[AIMessage(content="不应直出")]),
        issue_repository=IssueRepository(tmp_path / "risk_chat.sqlite3"),
        handoff_gateway=gw,
        support_repository=_make_no_rule_rag(),
        deterministic_quality_routing=True,
    )
    res_risk = g_risk.invoke(
        {"messages": [HumanMessage(content="我的耳机充电的时候很烫。", id="m-risk")]},
        config={"configurable": {"thread_id": "t-risk"}},
        context=ToolContext(user_id="DEMO-U-004", conversation_id="c-risk"),
    )
    assert res_risk["support_phase"] == "transferred"
    assert res_risk["support_error_code"] == "RAG_NO_APPLICABLE_RULE"
    assert len(gw.requests) == 1
    assert res_risk["messages"][-1].text.startswith(SAFETY_HANDOFF_PREFIX)


def test_deterministic_routing_falls_back_on_complex_or_non_quality_turns(tmp_path):
    """多意图、退货、查单、续聊、纠正、转述与主动人工不走确定性质量快捷路径。"""
    cases = [
        "这个鼠标滚轮乱跳，能退货吗",
        "鼠标滚轮乱跳，想退了",
        "帮我查订单 DEMO-HP-O-0004 鼠标滚轮乱跳",
        "帮我查一下昨天下单的耳机",
        "我要找人工处理耳机没声音",
        "耳机和鼠标都连不上",
        "问两个问题：耳机没声且鼠标连击",
        "上次那个鼠标滚轮又乱跳了",
        "我说错了，是右耳没声音",
        "朋友说鼠标滚轮乱跳怎么办",
        "这款无线鼠标多少钱",
    ]
    for idx, text in enumerate(cases):
        model = ScriptedChatModel(responses=[AIMessage(content=f"模型处理-{idx}")])
        graph = create_order_agent(
            Settings(after_sales_db_path=tmp_path / f"c{idx}.sqlite3"),
            model=model,
            issue_repository=IssueRepository(tmp_path / f"chat{idx}.sqlite3"),
            deterministic_quality_routing=True,
        )
        res = graph.invoke(
            {"messages": [HumanMessage(content=text, id=f"mc-{idx}")]},
            config={"configurable": {"thread_id": f"tc-{idx}"}},
            context=ToolContext(user_id="DEMO-U-004", conversation_id=f"cc-{idx}"),
        )
        assert len(model._requests) == 1, f"未回退模型：{text}"
        assert res["messages"][-1].text == f"模型处理-{idx}"

    # 主动人工仍直接转人工，不进入质量快捷路径。
    gw = RecordingGateway()
    model_h = ScriptedChatModel(responses=[AIMessage(content="不应调用")])
    g_h = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "h.sqlite3"),
        model=model_h,
        issue_repository=IssueRepository(tmp_path / "chat_h.sqlite3"),
        handoff_gateway=gw,
        deterministic_quality_routing=True,
    )
    res_h = g_h.invoke(
        {"messages": [HumanMessage(content="转人工", id="mh-1")]},
        config={"configurable": {"thread_id": "th-1"}},
        context=ToolContext(user_id="DEMO-U-004", conversation_id="ch-1"),
    )
    assert res_h["support_phase"] == "transferred"
    assert len(gw.requests) == 1
    assert len(model_h._requests) == 0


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


def test_low_risk_no_applicable_rule_clarifies_once_then_honestly_escalates(tmp_path):
    """常见低风险首问无适用规则时先问一个未答关键条件；答复后重查仍无规则则诚实转人工。"""
    queries_seen = []

    class SequenceRag:
        def __init__(self, responses):
            self.responses = list(responses)

        def find(self, query):
            queries_seen.append(query)
            nxt = self.responses.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

    # A) 无线鼠标反复断连，换过电池 -> 先问蓝牙还是 USB 接收器，不重复问电池。
    err = ValueError("RAG_NO_APPLICABLE_RULE")
    err.rag_decision = "not_applicable"
    gw = RecordingGateway()
    collector = Collector()
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "lr_a.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {
                        "category": "mice",
                        "issue": "无线鼠标反复断连，换过电池",
                        "environment": "无线",
                    },
                    "a1",
                ),
                tool_call(
                    "query_quality_support",
                    {
                        "category": "mice",
                        "issue": "无线鼠标反复断连",
                        "environment": "USB接收器",
                        "is_question": False,
                    },
                    "a2",
                ),
            ]
        ),
        handoff_gateway=gw,
        support_repository=SequenceRag([err, err]),
    )
    cfg = {"configurable": {"thread_id": "lr-a"}, "callbacks": [collector]}
    ctx = ToolContext(user_id="DEMO-U-004")

    s1 = graph.invoke(
        {"messages": [{"role": "user", "content": "无线鼠标反复断连，换过电池"}]},
        config=cfg,
        context=ctx,
    )
    assert s1["support_phase"] == "awaiting_information"
    assert s1["support_error_code"] == "RAG_NO_APPLICABLE_RULE"  # 不掩盖 RAG 码
    assert not gw.requests
    msg1 = s1["messages"][-1].text
    assert "目前还没匹配到" not in msg1
    assert "为了继续帮你核对" not in msg1
    assert msg1.count("？") == 1
    assert "蓝牙" in msg1 and "接收器" in msg1
    assert "电池" not in msg1
    tmsg1 = next(
        m
        for m in s1["messages"]
        if isinstance(m, ToolMessage) and m.name == "query_quality_support"
    )
    assert tmsg1.artifact["data"]["clarification_reason"] == NO_RULE_CLARIFY_REASON
    assert tmsg1.artifact["data"]["missing_slot"] == "connection"
    assert any(
        e["name"] == "rag_diagnostic"
        and e["data"].get("stage") == "no_applicable_rule_clarification"
        and e["data"].get("clarification_reason") == NO_RULE_CLARIFY_REASON
        for e in collector.events
    )

    # 用户补充 USB 接收器后重试原检索链；仍无规则时诚实转人工，不无限追问。
    s2 = graph.invoke(
        {"messages": [{"role": "user", "content": "USB接收器"}]},
        config=cfg,
        context=ctx,
    )
    assert "USB接收器" in queries_seen[1].environment
    assert s2["support_phase"] == "transferred"
    assert s2["support_error_code"] == "RAG_NO_APPLICABLE_RULE"
    assert len(gw.requests) == 1
    assert "补充条件后仍无适用规则" in s2["support_handoff"]["reason"]

    # B) 补充条件后若命中真实规则，直接返回该规则，不转人工。
    gw_b = RecordingGateway()
    rule = SupportKnowledge(
        id="RAG-MS-USB",
        category="mice",
        question="USB 接收器断连",
        answer="将接收器插到电脑主板自带 USB 口，避开扩展坞。",
        customer_reply="请把 USB 接收器改插到电脑自带 USB 口，先避开扩展坞再试。",
        applicability="USB 接收器鼠标",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )
    graph_b = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "lr_b.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {"category": "mice", "issue": "无线鼠标反复断连，换过电池"},
                    "b1",
                ),
                tool_call(
                    "query_quality_support",
                    {
                        "category": "mice",
                        "issue": "无线鼠标反复断连",
                        "environment": "USB接收器",
                        "is_question": False,
                    },
                    "b2",
                ),
            ]
        ),
        handoff_gateway=gw_b,
        support_repository=SequenceRag([err, rule]),
    )
    cfg_b = {"configurable": {"thread_id": "lr-b"}}
    graph_b.invoke(
        {"messages": [{"role": "user", "content": "无线鼠标反复断连，换过电池"}]},
        config=cfg_b,
        context=ctx,
    )
    sb2 = graph_b.invoke(
        {"messages": [{"role": "user", "content": "是USB接收器"}]},
        config=cfg_b,
        context=ctx,
    )
    assert sb2["support_phase"] == "advised"
    assert "扩展坞" in sb2["messages"][-1].text
    assert not gw_b.requests

    # C) 其余常见低风险首问均只问一个关键缺项，且绝不调用未审核草案。
    engine = build_engine(Settings(after_sales_db_path=tmp_path / "draft_guard.sqlite3"))
    for idx, text in enumerate(["键盘能打字但背光不亮", "键盘背光灯灭了"]):
        engine.issues.append(
            f"U-DG-{idx}", None, "statement", {"text": text}, "user_statement", "q"
        )
    engine.run_evolution(min_frequency=2)
    assert engine.evolution.list_proposals(status="draft")

    prompts = [
        ("keyboards", "键盘能打字但背光不亮", "model"),
        ("mice", "滚轮乱跳", "connection"),
        ("keyboards", "键盘连击", "connection"),
        ("mice", "我的鼠标用 USB 接收器反复断连，换过电池", "system"),
    ]
    for idx, (cat, text, expected_slot) in enumerate(prompts):
        gw_c = RecordingGateway()
        g_c = create_order_agent(
            Settings(after_sales_db_path=tmp_path / f"lrc{idx}.sqlite3"),
            model=ScriptedChatModel(
                responses=[
                    tool_call(
                        "query_quality_support",
                        {"category": cat, "issue": text},
                        f"c{idx}",
                    )
                ]
            ),
            handoff_gateway=gw_c,
            support_repository=_make_no_rule_rag(),
            evolution_repository=engine.evolution,
        )
        sc = g_c.invoke(
            {"messages": [{"role": "user", "content": text}]},
            config={"configurable": {"thread_id": f"lrc-{idx}"}},
            context=ctx,
        )
        assert sc["support_phase"] == "awaiting_information"
        assert not gw_c.requests
        assert sc["messages"][-1].text.count("？") == 1
        assert "Fn+" not in sc["messages"][-1].text  # 不伪造步骤、不调用草案
        assert sc["support_result"]["missing_slot"] == expected_slot

    # D) 否定环境词提取：'不是蓝牙，是有线' 不得提取成蓝牙；仅否定蓝牙时仍追问连接方式。
    assert extract_explicit_environment("我的鼠标滚轮乱跳，不是蓝牙，是有线") == "有线"
    assert extract_explicit_environment("我的鼠标滚轮乱跳，不是蓝牙") == ""
    assert (
        extract_explicit_environment("不用Windows，用的是macOS，用USB接收器")
        == "macOS USB接收器"
    )
    neg_pick = pick_low_risk_clarification(
        "mice", "滚轮回滚或失灵", "无线鼠标滚轮乱跳，不是蓝牙", ()
    )
    assert neg_pick is not None and neg_pick[0] == "connection"
    wired_pick = pick_low_risk_clarification(
        "mice", "滚轮回滚或失灵", "不是蓝牙，是有线鼠标", ()
    )
    assert wired_pick is not None and wired_pick[0] == "system"

    # E) 条件已全、conflict、unreliable、无法判定(None)、远程超时、未识别症状均立即转人工。
    handoff_cases = [
        (
            "mice",
            "我的罗技 G304 无线鼠标在 Windows 11 用 USB 接收器反复断连",
            _make_no_rule_rag("not_applicable"),
            "RAG_NO_APPLICABLE_RULE",
        ),
        ("keyboards", "键盘连击", _make_no_rule_rag("conflict"), "RAG_NO_APPLICABLE_RULE"),
        ("keyboards", "键盘连击", _make_no_rule_rag("unreliable"), "RAG_NO_APPLICABLE_RULE"),
        ("keyboards", "键盘连击", _make_no_rule_rag(None), "RAG_NO_APPLICABLE_RULE"),
        (
            "mice",
            "滚轮乱跳",
            SequenceRag([ValueError("RAG_RETRIEVAL_TIMEOUT")]),
            "RAG_RETRIEVAL_TIMEOUT",
        ),
        (
            "headphones",
            "耳机外壳有点掉漆",
            _make_no_rule_rag("not_applicable"),
            "RAG_NO_APPLICABLE_RULE",
        ),
    ]
    for idx, (cat, text, repo_obj, expected_code) in enumerate(handoff_cases):
        gw_d = RecordingGateway()
        g_d = create_order_agent(
            Settings(after_sales_db_path=tmp_path / f"lrd{idx}.sqlite3"),
            model=ScriptedChatModel(
                responses=[
                    tool_call(
                        "query_quality_support",
                        {"category": cat, "issue": text},
                        f"d{idx}",
                    )
                ]
            ),
            handoff_gateway=gw_d,
            support_repository=repo_obj,
        )
        sd = g_d.invoke(
            {"messages": [{"role": "user", "content": text}]},
            config={"configurable": {"thread_id": f"lrd-{idx}"}},
            context=ctx,
        )
        assert sd["support_phase"] == "transferred"
        assert sd["support_error_code"] == expected_code
        assert len(gw_d.requests) == 1


def test_explicit_first_turn_handoff_shortcut_and_strict_guards(tmp_path):
    """极明确首轮主动找人工直达 handoff_to_human，免主模型与 RAG，保留安全提醒与权限。"""
    rag_calls = []

    class BoomRag:
        def find(self, query):
            rag_calls.append(query)
            raise AssertionError("主动转人工不应触发 RAG 检索")

    # 1) 极明确首轮主动人工直达既有人工工具，零主模型调用、零 RAG 调用。
    for idx, text in enumerate(
        [
            "我的耳机坏了，不用排查，请直接帮我转人工客服。",
            "麻烦直接转接人工客服，谢谢",
        ]
    ):
        gw = RecordingGateway()
        model = ScriptedChatModel(responses=[AIMessage(content="不应调用主模型")])
        collector = Collector()
        graph = create_order_agent(
            Settings(after_sales_db_path=tmp_path / f"eh{idx}.sqlite3"),
            model=model,
            issue_repository=IssueRepository(tmp_path / f"ehc{idx}.sqlite3"),
            handoff_gateway=gw,
            support_repository=BoomRag(),
            deterministic_quality_routing=True,
        )
        state = graph.invoke(
            {"messages": [HumanMessage(content=text, id=f"m-eh-{idx}")]},
            config={"configurable": {"thread_id": f"t-eh-{idx}"}, "callbacks": [collector]},
            context=ToolContext(user_id="DEMO-U-004", conversation_id=f"c-eh-{idx}"),
        )
        assert len(model._requests) == 0
        assert not rag_calls
        assert state["support_phase"] == "transferred"
        assert len(gw.requests) == 1
        assert "对接人工客服成功" in state["messages"][-1].text
        executed = [
            e["data"]["tool"]
            for e in collector.events
            if e["name"] == "tool_execution_diagnostic"
            and e["data"].get("stage") == "tool_execution"
            and e["data"].get("executed") is True
        ]
        assert executed == ["handoff_to_human"]

    # 2) 含发热/发烫等安全风险时直达人工仍必须在开头保留停用断电与勿拆机提醒。
    gw_r = RecordingGateway()
    model_r = ScriptedChatModel(responses=[AIMessage(content="不应调用")])
    g_r = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "ehr.sqlite3"),
        model=model_r,
        issue_repository=IssueRepository(tmp_path / "ehrc.sqlite3"),
        handoff_gateway=gw_r,
        support_repository=BoomRag(),
        deterministic_quality_routing=True,
    )
    sr = g_r.invoke(
        {
            "messages": [
                HumanMessage(
                    content="我的耳机充电很烫，不用排查，请直接帮我转人工客服。", id="m-ehr"
                )
            ]
        },
        config={"configurable": {"thread_id": "t-ehr"}},
        context=ToolContext(user_id="DEMO-U-004", conversation_id="c-ehr"),
    )
    assert len(model_r._requests) == 0
    assert sr["support_phase"] == "transferred"
    assert sr["messages"][-1].text.startswith(SAFETY_HANDOFF_PREFIX)

    # 3) 否定安全词不误加安全提醒；关闭开关或注入假模型默认、缺少可信身份均回原流程。
    gw_safe = RecordingGateway()
    g_safe = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "ehs.sqlite3"),
        model=ScriptedChatModel(responses=[AIMessage(content="不应调用")]),
        handoff_gateway=gw_safe,
        support_repository=BoomRag(),
        deterministic_quality_routing=True,
    )
    ss = g_safe.invoke(
        {
            "messages": [
                HumanMessage(
                    content="我的耳机充电不发烫，不用排查，请直接帮我转人工客服。", id="m-ehs"
                )
            ]
        },
        config={"configurable": {"thread_id": "t-ehs"}},
        context=ToolContext(user_id="DEMO-U-004", conversation_id="c-ehs"),
    )
    assert not ss["messages"][-1].text.startswith(SAFETY_HANDOFF_PREFIX)

    gw_off = RecordingGateway()
    model_off = ScriptedChatModel(responses=[AIMessage(content="开关关闭回退")])
    g_off = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "eho.sqlite3"),
        model=model_off,
        handoff_gateway=gw_off,
        deterministic_quality_routing=False,
    )
    handoff_prompt = "我的耳机坏了，不用排查，请直接帮我转人工客服。"
    so = g_off.invoke(
        {"messages": [HumanMessage(content=handoff_prompt, id="o")]},
        config={"configurable": {"thread_id": "t-eho"}},
        context=ToolContext(user_id="DEMO-U-004", conversation_id="c-eho"),
    )
    assert len(model_off._requests) == 1 and so["messages"][-1].text == "开关关闭回退"
    assert not gw_off.requests

    gw_nc = RecordingGateway()
    model_nc = ScriptedChatModel(responses=[AIMessage(content="缺身份回退")])
    g_nc = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "ehnc.sqlite3"),
        model=model_nc,
        handoff_gateway=gw_nc,
        deterministic_quality_routing=True,
    )
    snc = g_nc.invoke(
        {"messages": [HumanMessage(content=handoff_prompt, id="n")]},
        config={"configurable": {"thread_id": "t-ehnc"}},
        context=None,
    )
    assert len(model_nc._requests) == 1 and snc["messages"][-1].text == "缺身份回退"
    assert not gw_nc.requests

    # 4) 否定、条件、引用、反问、混合意图一律不命中直达。
    blocked = [
        "不用转人工，帮我看看耳机",
        "我不是要转人工，就是问问",
        "不用排查，先别转人工",
        "如果排查不行再转人工",
        "要是没用请直接转人工客服",
        "朋友说请直接转人工客服",
        "我引用“请直接转人工客服”",
        "能直接帮我转人工客服吗？",
        "为什么不直接转人工",
        "我要退货，请直接转人工客服",
        "顺便帮我查订单，直接转人工客服",
        "我要找人工处理耳机没声音",
        "请帮我取消账号，直接转人工",
    ]
    for sample in blocked:
        assert not match_explicit_handoff_request(sample), f"不应直达人工：{sample}"

    # 5) 多轮不触发首轮直达，仍回到原模型流程。
    gw_m = RecordingGateway()
    model_m = ScriptedChatModel(
        responses=[AIMessage(content="首轮普通回复"), AIMessage(content="次轮交模型")]
    )
    g_m = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "ehm.sqlite3"),
        model=model_m,
        handoff_gateway=gw_m,
        deterministic_quality_routing=True,
    )
    cfg_m = {"configurable": {"thread_id": "t-ehm"}}
    ctx_m = ToolContext(user_id="DEMO-U-004", conversation_id="c-ehm")
    g_m.invoke(
        {"messages": [HumanMessage(content="你好", id="m-ehm-1")]},
        config=cfg_m,
        context=ctx_m,
    )
    sm2 = g_m.invoke(
        {"messages": [HumanMessage(content="不用排查，请直接帮我转人工客服。", id="m-ehm-2")]},
        config=cfg_m,
        context=ctx_m,
    )
    assert len(model_m._requests) == 2
    assert sm2["messages"][-1].text == "次轮交模型"
    assert not gw_m.requests


def test_post_clarify_model_missing_handoff_wording_and_conflict_preserved(tmp_path):
    """补全型号（如 K800）后仍无依据时明确说明缺对应型号可验证步骤并提示无需重复描述。"""
    gw = RecordingGateway()
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "k800.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {"category": "keyboards", "issue": "键盘能打字但背光不亮"},
                    "k1",
                ),
                tool_call(
                    "query_quality_support",
                    {
                        "category": "keyboards",
                        "issue": "键盘能打字但背光不亮",
                        "environment": "罗技 K800",
                        "is_question": False,
                    },
                    "k2",
                ),
            ]
        ),
        handoff_gateway=gw,
        support_repository=_make_no_rule_rag("not_applicable"),
    )
    cfg = {"configurable": {"thread_id": "t-k800"}}
    ctx = ToolContext(user_id="DEMO-U-004")
    s1 = graph.invoke(
        {"messages": [{"role": "user", "content": "键盘能打字但背光不亮"}]},
        config=cfg,
        context=ctx,
    )
    assert s1["support_phase"] == "awaiting_information"
    assert s1["support_result"]["missing_slot"] == "model"
    s2 = graph.invoke(
        {"messages": [{"role": "user", "content": "罗技 K800"}]},
        config=cfg,
        context=ctx,
    )
    assert s2["support_phase"] == "transferred"
    assert s2["support_error_code"] == "RAG_NO_APPLICABLE_RULE"
    assert POST_CLARIFY_MODEL_REASON in s2["support_handoff"]["reason"]
    reply = s2["messages"][-1].text
    assert "对应型号的可验证排查步骤" in reply
    assert "无需重复描述" in reply
    assert "Fn+" not in reply and "保证" not in reply

    # 若次轮变为 conflict，仍直接转人工且不误标为“缺对应型号可验证步骤”。
    class SeqRag:
        def __init__(self, items):
            self.items = list(items)

        def find(self, query):
            return self.items.pop(0).find(query)

    gw_c = RecordingGateway()
    g_c = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "k800c.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {"category": "keyboards", "issue": "键盘能打字但背光不亮"},
                    "kc1",
                ),
                tool_call(
                    "query_quality_support",
                    {
                        "category": "keyboards",
                        "issue": "键盘能打字但背光不亮",
                        "environment": "罗技 K800",
                        "is_question": False,
                    },
                    "kc2",
                ),
            ]
        ),
        handoff_gateway=gw_c,
        support_repository=SeqRag(
            [_make_no_rule_rag("not_applicable"), _make_no_rule_rag("conflict")]
        ),
    )
    cfg_c = {"configurable": {"thread_id": "t-k800c"}}
    g_c.invoke(
        {"messages": [{"role": "user", "content": "键盘能打字但背光不亮"}]},
        config=cfg_c,
        context=ctx,
    )
    sc2 = g_c.invoke(
        {"messages": [{"role": "user", "content": "罗技 K800"}]},
        config=cfg_c,
        context=ctx,
    )
    assert sc2["support_phase"] == "transferred"
    assert "补充条件后仍无适用规则" not in sc2["support_handoff"]["reason"]
    assert "缺对应型号" not in sc2["support_handoff"]["reason"]


def test_contact_pii_guard_negation_and_fast_path_disambiguation():
    """联系方式不进快路径且检索/选择前脱敏；完善并列否定与单品类多症状/背光歧义。"""
    pii_samples = [
        "我的耳机左耳没声音，联系13812345678",
        "我的耳机左耳没声音，手机号 138-1234-5678",
        "我的耳机左耳没声音，邮箱 test@example.com",
        "我的耳机左耳没声音，身份证 11010119900101123X",
        "我的耳机左耳没声音，护照号 E12345678",
        "我的耳机左耳没声音，微信 abc_12345",
        "我的耳机左耳没声音，QQ 1234567",
        "我的耳机左耳没声音，地址：北京市朝阳区xx路1号",
    ]
    for sample in pii_samples:
        assert contains_contact_or_pii(sample), f"未检出联系方式：{sample}"
        assert match_single_category_quality(sample) is None, f"含联系方式不应走快路径：{sample}"

    # 正常口语含“手机/电话/微信语音/VXE”不得被误伤。
    for normal in [
        "苹果手机连不上蓝牙耳机",
        "戴耳机打电话对方听不到",
        "耳机微信语音没声音",
        "VXE 鼠标滚轮乱跳",
    ]:
        assert not contains_contact_or_pii(normal), f"误伤正常句：{normal}"
        assert match_single_category_quality(normal) is not None, f"误拦快路径：{normal}"

    # RagflowKnowledge 在调用 retrieve 与 selector 前脱敏联系方式/证件号。
    seen_questions = []
    seen_selector_payloads = []

    class CaptureClient(FakeRagClient):
        def retrieve(self, **kwargs):
            seen_questions.append(kwargs["question"])
            return super().retrieve(**kwargs)

    class CaptureSelector(Selector):
        def invoke(self, messages):
            seen_selector_payloads.append(messages[1][1])
            return super().invoke(messages)

    rag = object.__new__(RagflowKnowledge)
    rag.client = CaptureClient()
    rag.dataset_name = "售后规则知识库"
    rag.assistant_name = "售后助手"
    rag.selector = CaptureSelector(
        RuleSelection(
            applicable=True,
            chunk_id="chunk",
            paragraph_start=1,
            paragraph_end=1,
            handling="basic_troubleshooting",
            customer_reply="请检查声道平衡。",
        )
    )
    q = SupportQuery(
        category="headphones",
        issue="左耳没声音，联系13812345678，邮箱test@example.com，身份证11010119900101123X",
        environment="微信 abc_12345",
        original_statements=["我的耳机左耳没声音，QQ 1234567，地址：北京市朝阳区测试路1号"],
    )
    rag.find(q)
    for leaked in (
        "13812345678",
        "test@example.com",
        "11010119900101123X",
        "abc_12345",
        "1234567",
        "测试路1号",
    ):
        assert leaked not in seen_questions[0]
        assert leaked not in seen_selector_payloads[0]

    # 并列否定、缺失否定动词、短修饰词与 USB 充电语境。
    assert extract_explicit_environment("不是蓝牙和有线") == ""
    assert extract_explicit_environment("不是蓝牙或USB") == ""
    assert extract_explicit_environment("不是USB接收器和蓝牙") == ""
    assert extract_explicit_environment("不是Windows 11和macOS") == ""
    assert extract_explicit_environment("电脑不支持蓝牙") == ""
    assert extract_explicit_environment("没开蓝牙") == ""
    assert extract_explicit_environment("未连蓝牙") == ""
    assert extract_explicit_environment("不是用我的蓝牙") == ""
    assert extract_explicit_environment("用USB口充电") == ""
    assert extract_explicit_environment("用蓝牙连不上") == "蓝牙"

    # 背光正常不抢占空格键失灵；同品类多症状、否定症状与假设词回退主模型。
    assert symptom_label("keyboards", "键盘背光没问题，是空格键失灵") == "按键无响应或失灵"
    assert match_single_category_quality("耳机左耳没声音，麦克风也坏了") is None
    assert match_single_category_quality("耳机麦克风没声音") is not None
    assert match_single_category_quality("耳机不是没声音，是外壳裂了") is None
    assert match_single_category_quality("万一耳机进水怎么办") is None
    assert match_single_category_quality("耳机会不会漏电") is None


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


def test_multi_turn_clarification_answer_reuses_context_and_skips_model_planning(tmp_path):
    """多轮明确补答缺失条件时保守复用质量上下文，省主模型规划并保留官方工具、计数与记忆。"""
    # 1) 键盘背光首问 -> 补答“罗技 K800，通过 USB 接收器连接，Windows 11。”零主模型往返。
    seen_kb = []

    class RecordingNoRuleRag:
        def find(self, query):
            seen_kb.append(query)
            err = ValueError("RAG_NO_APPLICABLE_RULE")
            err.rag_decision = "not_applicable"
            raise err

    mem_kb = IssueRepository(tmp_path / "mt_kb_chat.sqlite3")
    gw_kb = RecordingGateway()
    model_kb = ScriptedChatModel(responses=[AIMessage(content="不应调用主模型")])
    collector_kb = Collector()
    g_kb = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "mt_kb.sqlite3"),
        model=model_kb,
        issue_repository=mem_kb,
        handoff_gateway=gw_kb,
        support_repository=RecordingNoRuleRag(),
        deterministic_quality_routing=True,
    )
    cfg_kb = {"configurable": {"thread_id": "t-mt-kb"}, "callbacks": [collector_kb]}
    ctx_kb = ToolContext(user_id="DEMO-U-004", conversation_id="conv-mt-kb")

    k1 = g_kb.invoke(
        {"messages": [HumanMessage(content="我的键盘背光不亮了，但是可以打字。", id="kb-1")]},
        config=cfg_kb,
        context=ctx_kb,
    )
    assert k1["support_phase"] == "awaiting_information"
    assert k1["support_question_count"] == 1
    assert k1["support_result"]["missing_slot"] == "model"

    k2 = g_kb.invoke(
        {
            "messages": [
                HumanMessage(content="罗技 K800，通过 USB 接收器连接，Windows 11。", id="kb-2")
            ]
        },
        config=cfg_kb,
        context=ctx_kb,
    )
    assert len(model_kb._requests) == 0
    assert k2["support_phase"] == "transferred"
    assert k2["support_question_count"] == 1  # 补答不增加有效提问次数
    assert k2["support_error_code"] == "RAG_NO_APPLICABLE_RULE"
    assert POST_CLARIFY_MODEL_REASON in k2["support_handoff"]["reason"]
    assert "无需重复描述" in k2["messages"][-1].text
    assert seen_kb[1].issue == "我的键盘背光不亮了，但是可以打字。"
    for token in ("Windows 11", "USB接收器", "罗技", "K800"):
        assert token in seen_kb[1].environment
    linked_kb = mem_kb.linked("DEMO-U-004", "conv-mt-kb")
    assert linked_kb is not None
    kb_events = mem_kb.get("DEMO-U-004", linked_kb)["events"]
    assert any(
        ev["kind"] == "supplement" and "K800" in ev["payload"]["text"] for ev in kb_events
    )

    # 2) 微软无线鼠标断连首问 -> 补答“通过 USB 接收器，电脑是 Windows 11。”零主模型拿到建议。
    seen_ms = []
    usb_rule = SupportKnowledge(
        id="RAG-MS-USB-MT",
        category="mice",
        question="USB 接收器断连",
        answer="拔下 USB 接收器后改插电脑自带 USB 口，避开扩展坞测试。",
        customer_reply="请把 USB 接收器改插到电脑自带 USB 接口，避开扩展坞再测试。",
        applicability="Windows 11 USB 接收器鼠标",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )

    class MouseSeqRag:
        def __init__(self):
            self.step = 0

        def find(self, query):
            seen_ms.append(query)
            self.step += 1
            if self.step == 1:
                err = ValueError("RAG_NO_APPLICABLE_RULE")
                err.rag_decision = "not_applicable"
                raise err
            return usb_rule

    mem_ms = IssueRepository(tmp_path / "mt_ms_chat.sqlite3")
    gw_ms = RecordingGateway()
    model_ms = ScriptedChatModel(responses=[AIMessage(content="不应调用主模型")])
    g_ms = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "mt_ms.sqlite3"),
        model=model_ms,
        issue_repository=mem_ms,
        handoff_gateway=gw_ms,
        support_repository=MouseSeqRag(),
        deterministic_quality_routing=True,
    )
    cfg_ms = {"configurable": {"thread_id": "t-mt-ms"}}
    ctx_ms = ToolContext(user_id="DEMO-U-004", conversation_id="conv-mt-ms")

    mouse_q1 = "我用 Windows 11，微软无线鼠标用着用着就断连，电池已经换新了，怎么排查？"
    m1 = g_ms.invoke(
        {"messages": [HumanMessage(content=mouse_q1, id="ms-1")]},
        config=cfg_ms,
        context=ctx_ms,
    )
    assert m1["support_phase"] == "awaiting_information"
    assert m1["support_result"]["missing_slot"] == "connection"

    mouse_q2 = "通过 USB 接收器，电脑是 Windows 11。"
    m2 = g_ms.invoke(
        {"messages": [HumanMessage(content=mouse_q2, id="ms-2")]},
        config=cfg_ms,
        context=ctx_ms,
    )
    assert len(model_ms._requests) == 0
    assert m2["support_phase"] == "advised"
    assert m2["support_question_count"] == 1
    assert not gw_ms.requests
    assert "扩展坞" in m2["messages"][-1].text
    assert "USB接收器" in seen_ms[1].environment and "Windows 11" in seen_ms[1].environment


def test_multi_turn_step_feedback_asks_unconfirmed_steps_and_skips_known_info(tmp_path):
    """反馈已做某步时点名尚未确认的具体关键步骤，不重问已给信息，全试过不再空泛追问。"""
    bt_advice = SupportKnowledge(
        id="RAG-HP-BT",
        category="headphones",
        question="蓝牙耳机无声",
        answer="请先确认电量，重新配对，换设备测试。",
        customer_reply="请先确认电量，重新配对，换设备测试。",
        applicability="蓝牙耳机无声",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )

    class HeadphoneSeqRag:
        def __init__(self, responses):
            self.responses = list(responses)
            self.seen = []

        def find(self, query):
            self.seen.append(query)
            nxt = self.responses.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

    no_rule = ValueError("RAG_NO_APPLICABLE_RULE")
    no_rule.rag_decision = "not_applicable"

    # 1) 耳机 3 轮口语：查声道平衡 -> 点名未确认三步；补电量/配对/换两台手机 -> 零主模型规划。
    mem_hp = IssueRepository(tmp_path / "mt_hp_chat.sqlite3")
    gw_hp = RecordingGateway()
    model_hp = ScriptedChatModel(responses=[AIMessage(content="不应调用主模型")])
    rag_hp = HeadphoneSeqRag([bt_advice, no_rule, no_rule])
    g_hp = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "mt_hp.sqlite3"),
        model=model_hp,
        issue_repository=mem_hp,
        handoff_gateway=gw_hp,
        support_repository=rag_hp,
        deterministic_quality_routing=True,
    )
    cfg_hp = {"configurable": {"thread_id": "t-mt-hp"}}
    ctx_hp = ToolContext(user_id="DEMO-U-004", conversation_id="conv-mt-hp")

    h1 = g_hp.invoke(
        {"messages": [HumanMessage(content="我的蓝牙耳机左耳没声音怎么办？", id="hp-1")]},
        config=cfg_hp,
        context=ctx_hp,
    )
    assert h1["support_phase"] == "advised"
    assert h1["support_question_count"] == 1

    hp_q2 = "我已经检查过声道平衡了，还是没有声音。"
    h2 = g_hp.invoke(
        {"messages": [HumanMessage(content=hp_q2, id="hp-2")]},
        config=cfg_hp,
        context=ctx_hp,
    )
    assert len(model_hp._requests) == 0
    assert h2["support_phase"] == "awaiting_information"
    assert h2["support_question_count"] == 2
    assert not gw_hp.requests
    reply2 = h2["messages"][-1].text
    assert reply2 != ASK_LAST_ADVICE_RESULT
    assert reply2.count("？") == 1
    assert "之前建议里尚未确认" not in reply2
    assert "确认电量或供电" in reply2
    assert "取消配对后重连蓝牙" in reply2
    assert "换另一台设备" in reply2
    assert "声道平衡" not in reply2

    h3 = g_hp.invoke(
        {
            "messages": [
                HumanMessage(
                    content="电量正常，已经重新配对，也换了两台手机测试，还是没有声音。",
                    id="hp-3",
                )
            ]
        },
        config=cfg_hp,
        context=ctx_hp,
    )
    assert len(model_hp._requests) == 0
    assert h3["support_phase"] == "transferred"
    assert h3["support_question_count"] == 3
    assert len(gw_hp.requests) == 1
    linked_hp = mem_hp.linked("DEMO-U-004", "conv-mt-hp")
    hp_events = mem_hp.get("DEMO-U-004", linked_hp)["events"]
    assert any(
        ev["kind"] == "feedback" and "换了两台手机" in ev["payload"]["text"]
        for ev in hp_events
    )

    # 2) 部分反馈：只确认过电量时，仅追问剩余两项，不重复问电量。
    mem_p = IssueRepository(tmp_path / "mt_partial_chat.sqlite3")
    gw_p = RecordingGateway()
    g_p = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "mt_partial.sqlite3"),
        model=ScriptedChatModel(responses=[AIMessage(content="不应调用")]),
        issue_repository=mem_p,
        handoff_gateway=gw_p,
        support_repository=HeadphoneSeqRag([bt_advice, no_rule]),
        deterministic_quality_routing=True,
    )
    cfg_p = {"configurable": {"thread_id": "t-mt-p"}}
    ctx_p = ToolContext(user_id="DEMO-U-004", conversation_id="conv-mt-p")
    g_p.invoke(
        {"messages": [HumanMessage(content="我的蓝牙耳机左耳没声音怎么办？", id="p-1")]},
        config=cfg_p,
        context=ctx_p,
    )
    p2 = g_p.invoke(
        {"messages": [HumanMessage(content="我已经确认过电量了，还是没有声音。", id="p-2")]},
        config=cfg_p,
        context=ctx_p,
    )
    assert p2["support_phase"] == "awaiting_information"
    assert "确认电量" not in p2["messages"][-1].text
    assert "取消配对后重连蓝牙" in p2["messages"][-1].text
    assert "换另一台设备" in p2["messages"][-1].text
    assert "之前建议里尚未确认" not in p2["messages"][-1].text

    # 3) 无结构化操作标签的定制方案回退通用追问；clarify 跳过已给型号与已做步骤。
    custom_advice = SupportKnowledge(
        id="RAG-CUSTOM-1",
        category="headphones",
        question="定制方案",
        answer="请长按充电盒背部按钮10秒重置耳机。",
        customer_reply="请长按充电盒背部按钮10秒重置耳机。",
        applicability="定制型号",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )
    g_cu = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "mt_cu.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {"category": "headphones", "issue": "左耳没声"},
                    "u1",
                ),
                tool_call(
                    "query_quality_support",
                    {"category": "headphones", "issue": "还是没声音"},
                    "u2",
                ),
            ]
        ),
        support_repository=HeadphoneSeqRag([custom_advice, no_rule]),
    )
    cfg_cu = {"configurable": {"thread_id": "t-mt-cu"}}
    g_cu.invoke(
        {"messages": [{"role": "user", "content": "左耳没声"}]},
        config=cfg_cu,
        context=ctx_p,
    )
    cu2 = g_cu.invoke(
        {"messages": [{"role": "user", "content": "还是没声音"}]}, config=cfg_cu, context=ctx_p
    )
    assert cu2["messages"][-1].text == ASK_LAST_ADVICE_RESULT

    clarify_rule = SupportKnowledge(
        id="RAG-CL-SKIP",
        category="keyboards",
        question="键盘背光排查",
        answer="需要确认型号与系统。",
        customer_reply="",
        applicability="键盘背光",
        source={"handling": "clarify"},
        data_origin="ragflow_retrieval",
        missing_information=["设备品牌和型号", "是否已更换电池", "当前系统"],
    )
    g_cl = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "mt_cl.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {
                        "category": "keyboards",
                        "issue": "罗技 K800 键盘背光不亮，电池已经换新了",
                        "environment": "罗技 K800",
                    },
                    "cl1",
                )
            ]
        ),
        support_repository=HeadphoneSeqRag([clarify_rule]),
    )
    scl = g_cl.invoke(
        {"messages": [{"role": "user", "content": "罗技 K800 键盘背光不亮，电池已经换新了"}]},
        config={"configurable": {"thread_id": "t-mt-cl"}},
        context=ToolContext(user_id="DEMO-U-004"),
    )
    assert scl["support_phase"] == "awaiting_information"
    assert "系统" in scl["messages"][-1].text
    assert "型号" not in scl["messages"][-1].text and "电池" not in scl["messages"][-1].text


def test_multi_turn_fast_path_guards_negative_cases_cross_user_and_rollback(tmp_path):
    """安全、拒转/主动人工、换话题、否定纠错、隐私、冲突、退货、跨用户与开关回退全走原链。"""
    # 1) 单元级负例：安全、拒转/要人工、换品类、同品类新症状、否定纠错、隐私、退货均拒绝。
    clarify_negatives = [
        ("mice", "connection", "通过 USB 接收器，不过鼠标充电很烫"),
        ("mice", "connection", "不要转人工，通过 USB 接收器"),
        ("mice", "connection", "不用了，请帮我转人工客服"),
        ("keyboards", "model", "换个问题，我耳机左耳也没声音了"),
        ("keyboards", "model", "罗技 K800，另外空格键也失灵了"),
        ("mice", "connection", "说错了，不是蓝牙，是有线"),
        ("keyboards", "model", "我不知道什么型号"),
        ("keyboards", "model", "罗技 K800，联系13812345678"),
        ("mice", "connection", "通过 USB 接收器，顺便帮我退货吧"),
        ("mice", "connection", "订单 DEMO-HP-O-0004，通过 USB 接收器"),
    ]
    for cat, slot, text in clarify_negatives:
        assert (
            match_clarification_answer(text, cat, missing_slot=slot) is None
        ), f"补答快路径应拒绝：{text}"

    feedback_negatives = [
        ("headphones", "蓝牙耳机左耳没声音", "我已经检查过声道平衡了，但是充电盒很烫"),
        ("headphones", "蓝牙耳机左耳没声音", "我已经检查过声道平衡了，请直接转人工"),
        ("headphones", "蓝牙耳机左耳没声音", "我已经检查过声道平衡了，不要转人工"),
        ("headphones", "蓝牙耳机左耳没声音", "我已经检查过声道平衡了，现在麦克风也没声音了"),
        ("headphones", "蓝牙耳机左耳没声音", "我已经检查过声道平衡了，鼠标滚轮也乱跳"),
        ("headphones", "蓝牙耳机左耳没声音", "说错了，我已经检查过声道平衡，不是左耳是右耳"),
        ("headphones", "蓝牙耳机左耳没声音", "我还没试重新配对，还是没有声音"),
        ("headphones", "蓝牙耳机左耳没声音", "我已经检查过声道平衡了，邮箱 test@example.com"),
        ("headphones", "蓝牙耳机左耳没声音", "我已经检查过声道平衡了，我要退货"),
    ]
    for cat, base_issue, text in feedback_negatives:
        assert not match_troubleshooting_feedback(
            text, cat, base_issue
        ), f"反馈快路径应拒绝：{text}"

    # 拒绝转人工首问绝不触发人工直达。
    refuse_q = "请不要转人工，我的蓝牙耳机左耳没声音怎么办？"
    assert not match_explicit_handoff_request(refuse_q)
    assert match_single_category_quality(refuse_q) is None

    # 2) 事实冲突回退原链：首轮明确蓝牙，次轮无纠正直接改说 USB 接收器 -> 交回主模型。
    no_rule = ValueError("RAG_NO_APPLICABLE_RULE")
    no_rule.rag_decision = "not_applicable"

    class AlwaysNoRule:
        def find(self, query):
            raise no_rule

    mem_cf = IssueRepository(tmp_path / "cf_chat.sqlite3")
    model_cf = ScriptedChatModel(responses=[AIMessage(content="冲突回原链")])
    g_cf = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "cf.sqlite3"),
        model=model_cf,
        issue_repository=mem_cf,
        support_repository=AlwaysNoRule(),
        deterministic_quality_routing=True,
    )
    cfg_cf = {"configurable": {"thread_id": "t-cf"}}
    ctx_cf = ToolContext(user_id="DEMO-U-004", conversation_id="conv-cf")
    # 首轮“我的蓝牙鼠标滚轮乱跳”缺系统条件进入 awaiting_information 并记录蓝牙事实。
    cf1 = g_cf.invoke(
        {"messages": [HumanMessage(content="我的蓝牙鼠标滚轮乱跳", id="cf-1")]},
        config=cfg_cf,
        context=ctx_cf,
    )
    assert cf1["support_phase"] == "awaiting_information"
    assert cf1["support_result"]["missing_slot"] == "system"
    # 次轮补“Windows 11，用 USB 接收器”与“蓝牙”冲突 -> 必须回退主模型。
    cf2 = g_cf.invoke(
        {"messages": [HumanMessage(content="Windows 11，用 USB 接收器", id="cf-2")]},
        config=cfg_cf,
        context=ctx_cf,
    )
    assert len(model_cf._requests) == 1
    assert cf2["messages"][-1].text == "冲突回原链"

    # 3) 跨用户隔离：另一用户带相同 conversation_id 不得复用原用户关联问题。
    mem_cu = IssueRepository(tmp_path / "cu_chat.sqlite3")
    model_cu = ScriptedChatModel(responses=[AIMessage(content="跨用户回原链")])
    g_cu = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "cu.sqlite3"),
        model=model_cu,
        issue_repository=mem_cu,
        support_repository=AlwaysNoRule(),
        deterministic_quality_routing=True,
    )
    cfg_cu = {"configurable": {"thread_id": "t-cross-u"}}
    g_cu.invoke(
        {"messages": [HumanMessage(content="我的键盘背光不亮了，但是可以打字。", id="cu-1")]},
        config=cfg_cu,
        context=ToolContext(user_id="DEMO-U-004", conversation_id="shared-conv"),
    )
    cu2 = g_cu.invoke(
        {"messages": [HumanMessage(content="罗技 K800，Windows 11", id="cu-2")]},
        config=cfg_cu,
        context=ToolContext(user_id="DEMO-U-001", conversation_id="shared-conv"),
    )
    assert len(model_cu._requests) == 1
    assert cu2["messages"][-1].text == "跨用户回原链"
    assert mem_cu.list("DEMO-U-001") == []

    # 4) 开关回退：SUPPORT_DETERMINISTIC_ROUTING=false 关闭多轮快路径。
    mem_rb = IssueRepository(tmp_path / "rb_chat.sqlite3")
    model_rb = ScriptedChatModel(
        responses=[
            tool_call(
                "query_quality_support",
                {"category": "mice", "issue": "无线鼠标反复断连，换过电池"},
                "rb-q1",
            ),
            AIMessage(content="开关关闭多轮回原链"),
        ]
    )
    g_rb = create_order_agent(
        Settings(
            after_sales_db_path=tmp_path / "rb.sqlite3",
            support_deterministic_routing=False,
        ),
        model=model_rb,
        issue_repository=mem_rb,
        support_repository=AlwaysNoRule(),
        deterministic_quality_routing=False,
    )
    cfg_rb = {"configurable": {"thread_id": "t-rb"}}
    ctx_rb = ToolContext(user_id="DEMO-U-004", conversation_id="conv-rb")
    rb1 = g_rb.invoke(
        {"messages": [HumanMessage(content="无线鼠标反复断连，换过电池", id="rb-1")]},
        config=cfg_rb,
        context=ctx_rb,
    )
    assert rb1["support_phase"] == "awaiting_information"
    rb_q2 = "通过 USB 接收器，电脑是 Windows 11。"
    rb2 = g_rb.invoke(
        {"messages": [HumanMessage(content=rb_q2, id="rb-2")]},
        config=cfg_rb,
        context=ctx_rb,
    )
    assert len(model_rb._requests) == 2
    assert rb2["messages"][-1].text == "开关关闭多轮回原链"


def test_real_web_issue_id_multiturn_advised_supplement_and_customer_reply_only(tmp_path):
    """复现 Web 带 issue_id 多轮追问、advised 环境补充与仅按展示回复识别步骤。"""
    no_rule = ValueError("RAG_NO_APPLICABLE_RULE")
    no_rule.rag_decision = "not_applicable"

    class SeqRag:
        def __init__(self, items):
            self.items = list(items)
            self.seen = []

        def find(self, query):
            self.seen.append(query)
            nxt = self.items.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

    # 1) 微软无线鼠标 3 轮（带真实 Web issue_id）：
    #    首轮口语 clarify -> 次轮补 USB+Win11 -> 三轮“我换了两个 USB 口直连，还是断。”
    #    全程零主模型往返；answer 里未展示的“换另一台电脑”不得被拿来追问。
    spoken_clarify = SupportKnowledge(
        id="RAG-MS-CL",
        category="mice",
        question="无线鼠标断连",
        answer="需先确认连接方式。",
        customer_reply="",
        applicability="无线鼠标",
        source={"handling": "clarify"},
        data_origin="ragflow_retrieval",
        missing_information=["请问是用哪种方式连电脑的？"],
    )
    usb_only_reply = SupportKnowledge(
        id="RAG-MS-USB-3",
        category="mice",
        question="USB 接收器断连",
        answer="请重插接收器、更换电脑自带USB口、避开扩展坞，或在另一台电脑上对照测试。",
        customer_reply="请把 USB 接收器改插到电脑自带 USB 口，更换接口并避开扩展坞再试。",
        applicability="Windows 11 USB 接收器鼠标",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )
    mem_m = IssueRepository(tmp_path / "web_ms_chat.sqlite3")
    gw_m = RecordingGateway()
    model_m = ScriptedChatModel(responses=[AIMessage(content="不应调用主模型")])
    g_m = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "web_ms.sqlite3"),
        model=model_m,
        issue_repository=mem_m,
        handoff_gateway=gw_m,
        support_repository=SeqRag([spoken_clarify, usb_only_reply, no_rule]),
        deterministic_quality_routing=True,
    )
    cfg_m = {"configurable": {"thread_id": "t-web-ms"}}
    q_m1 = "我用 Windows 11，微软无线鼠标用着用着就断连，电池已经换新了，怎么排查？"
    g_m.invoke(
        {"messages": [HumanMessage(content=q_m1, id="wm-1")]},
        config=cfg_m,
        context=ToolContext(user_id="DEMO-U-004", conversation_id="conv-web-ms"),
    )
    linked_m = mem_m.linked("DEMO-U-004", "conv-web-ms")
    assert linked_m is not None
    ctx_m_web = ToolContext(
        user_id="DEMO-U-004", conversation_id="conv-web-ms", issue_id=linked_m
    )
    wm2_text = "通过 USB 接收器，电脑是 Windows 11。"
    wm2 = g_m.invoke(
        {"messages": [HumanMessage(content=wm2_text, id="wm-2")]},
        config=cfg_m,
        context=ctx_m_web,
    )
    assert len(model_m._requests) == 0
    assert wm2["support_phase"] == "advised"
    wm3_text = "我换了两个 USB 口直连，还是断。"
    wm3 = g_m.invoke(
        {"messages": [HumanMessage(content=wm3_text, id="wm-3")]},
        config=cfg_m,
        context=ctx_m_web,
    )
    assert len(model_m._requests) == 0
    assert wm3["support_phase"] == "awaiting_information"
    assert wm3["support_error_code"] == "RAG_NO_APPLICABLE_RULE"
    assert wm3["support_result"]["clarification_reason"] == OFFER_HANDOFF_AFTER_TRIED_REASON
    assert "不用重复试" in wm3["messages"][-1].text
    assert "转人工" in wm3["messages"][-1].text
    assert "换另一台设备" not in wm3["messages"][-1].text
    assert "重插或直连" not in wm3["messages"][-1].text
    assert not gw_m.requests
    # 第四轮用户同意转人工走原工具直接转接。
    wm4 = g_m.invoke(
        {"messages": [HumanMessage(content="转人工", id="wm-4")]},
        config=cfg_m,
        context=ctx_m_web,
    )
    assert wm4["support_phase"] == "transferred"
    assert len(gw_m.requests) == 1

    # 2) 键盘背光首轮 advised（亮度建议）-> 次轮纯环境补充（带 issue_id）零主模型往返。
    kb_advice = SupportKnowledge(
        id="RAG-KB-BR",
        category="keyboards",
        question="键盘背光不亮",
        answer="请尝试通过快捷键调亮背光亮度。",
        customer_reply="先试着用键盘亮度快捷键把背光调亮看看。",
        applicability="通用键盘背光",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )
    mem_k = IssueRepository(tmp_path / "web_kb_chat.sqlite3")
    gw_k = RecordingGateway()
    model_k = ScriptedChatModel(responses=[AIMessage(content="不应调用主模型")])
    rag_k = SeqRag([kb_advice, no_rule])
    g_k = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "web_kb.sqlite3"),
        model=model_k,
        issue_repository=mem_k,
        handoff_gateway=gw_k,
        support_repository=rag_k,
        deterministic_quality_routing=True,
    )
    cfg_k = {"configurable": {"thread_id": "t-web-kb"}}
    wk1 = g_k.invoke(
        {"messages": [HumanMessage(content="我的键盘背光不亮了，但是可以打字。", id="wk-1")]},
        config=cfg_k,
        context=ToolContext(user_id="DEMO-U-004", conversation_id="conv-web-kb"),
    )
    assert wk1["support_phase"] == "advised"
    linked_k = mem_k.linked("DEMO-U-004", "conv-web-kb")
    ctx_k_web = ToolContext(
        user_id="DEMO-U-004", conversation_id="conv-web-kb", issue_id=linked_k
    )
    wk2_text = "罗技 K800，通过 USB 接收器连接，Windows 11。"
    wk2 = g_k.invoke(
        {"messages": [HumanMessage(content=wk2_text, id="wk-2")]},
        config=cfg_k,
        context=ctx_k_web,
    )
    assert len(model_k._requests) == 0
    assert wk2["support_question_count"] == 1
    assert wk2["support_phase"] == "transferred"
    for tok in ("Windows 11", "USB接收器", "罗技", "K800"):
        assert tok in rag_k.seen[1].environment
    # 重复已确认环境不得触发无意义重查。
    assert match_environment_supplement("Windows 11", "keyboards", known_env="Windows 11") is None

    # 3) 耳机三轮带 issue_id：“电量充足，我刚才重新配对，也换了两台手机，左耳还是没有声音。”
    bt_advice = SupportKnowledge(
        id="RAG-HP-BT-W",
        category="headphones",
        question="蓝牙耳机无声",
        answer="请先确认电量，重新配对，换设备测试。",
        customer_reply="请先确认电量，重新配对，换设备测试。",
        applicability="蓝牙耳机",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )
    mem_h = IssueRepository(tmp_path / "web_hp_chat.sqlite3")
    gw_h = RecordingGateway()
    model_h = ScriptedChatModel(responses=[AIMessage(content="不应调用主模型")])
    g_h = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "web_hp.sqlite3"),
        model=model_h,
        issue_repository=mem_h,
        handoff_gateway=gw_h,
        support_repository=SeqRag([bt_advice, no_rule, no_rule]),
        deterministic_quality_routing=True,
    )
    cfg_h = {"configurable": {"thread_id": "t-web-hp"}}
    g_h.invoke(
        {"messages": [HumanMessage(content="我的蓝牙耳机左耳没声音怎么办？", id="wh-1")]},
        config=cfg_h,
        context=ToolContext(user_id="DEMO-U-004", conversation_id="conv-web-hp"),
    )
    linked_h = mem_h.linked("DEMO-U-004", "conv-web-hp")
    ctx_h_web = ToolContext(
        user_id="DEMO-U-004", conversation_id="conv-web-hp", issue_id=linked_h
    )
    wh2_text = "我已经检查过声道平衡了，还是没有声音。"
    g_h.invoke(
        {"messages": [HumanMessage(content=wh2_text, id="wh-2")]},
        config=cfg_h,
        context=ctx_h_web,
    )
    wh3_text = "电量充足，我刚才重新配对，也换了两台手机，左耳还是没有声音。"
    wh3 = g_h.invoke(
        {"messages": [HumanMessage(content=wh3_text, id="wh-3")]},
        config=cfg_h,
        context=ctx_h_web,
    )
    assert len(model_h._requests) == 0
    assert wh3["support_phase"] == "transferred"
    assert len(gw_h.requests) == 1


def test_unstated_os_assumption_downgraded_to_clarify_without_affecting_return(tmp_path):
    """未提系统时擅自假设 Windows 测试须降级为只问系统；已提系统、条件式与退货不受影响。"""
    # 1) 单元测试 detect_assumed_unstated_os 边界。
    bad_reply = "请先在 Windows 声音设置里测试麦克风权限，再确认你用的是 Windows 还是 macOS。"
    mic_fb = "静音和输入设备都确认过了，还是不行。"
    assert detect_assumed_unstated_os(bad_reply, mic_fb) == "Windows"
    assert detect_assumed_unstated_os(bad_reply, "Windows 11 耳机麦克风没声音") is None
    assert (
        detect_assumed_unstated_os(
            "如果是 Windows 电脑，请打开声音设置检查录音权限。", "麦克风没声音"
        )
        is None
    )
    assert (
        detect_assumed_unstated_os(
            "在 Windows 或 macOS 系统设置里检查录音权限。", "麦克风没声音"
        )
        is None
    )

    # 2) RagflowKnowledge.find 对质量任务未提系统时自动降级为 clarify 只问系统。
    events = []
    rag = object.__new__(RagflowKnowledge)
    rag.client = FakeRagClient()
    rag.dataset_name = "售后规则知识库"
    rag.assistant_name = "售后助手"
    rag._diagnostic = events.append
    rag.selector = Selector(
        RuleSelection(
            applicable=True,
            chunk_id="chunk",
            paragraph_start=1,
            paragraph_end=1,
            handling="basic_troubleshooting",
            customer_reply=bad_reply,
            decision="applicable",
        )
    )
    mic_q = SupportQuery(
        category="headphones",
        issue="我的耳机麦克风没声音，对方听不到我说话。",
        original_statements=["静音和输入设备都确认过了，还是不行。"],
    )
    res = rag.find(mic_q)
    assert res.source["handling"] == "clarify"
    assert res.customer_reply == ""
    assert len(res.missing_information) == 1
    assert "系统" in res.missing_information[0]
    assert any(
        e.get("stage") == "reply_downgraded_to_clarify"
        and "UNSTATED_OS_ASSUMPTION" in (e.get("failure_reasons") or [])
        for e in events
    )

    # 已明确说明 Windows 11 时正常放行。
    res_known = rag.find(mic_q.model_copy(update={"environment": "Windows 11"}))
    assert res_known.source["handling"] == "basic_troubleshooting"
    assert "Windows" in res_known.customer_reply

    # 退货任务不受质量未提系统校验影响。
    rag_ret = object.__new__(RagflowKnowledge)
    rag_ret.client = FakeRagClient()
    rag_ret.dataset_name = "售后规则知识库"
    rag_ret.assistant_name = "售后助手"
    rag_ret.selector = Selector(
        RuleSelection(
            applicable=True,
            chunk_id="chunk",
            paragraph_start=1,
            paragraph_end=1,
            handling="return_eligible",
            customer_reply="",
            decision="applicable",
        )
    )
    ret_res = rag_ret.find(
        SupportQuery(category="headphones", issue="耳机想退货", task="return")
    )
    assert ret_res.source["handling"] == "return_eligible"


def test_clarify_fallback_asks_model_once_from_prior_advice_and_never_loops(tmp_path):
    """澄清缺项均已答时，若上次展示建议提及型号且未提供，单问型号一次并防循环。"""
    prior_advice = SupportKnowledge(
        id="RAG-HP-MODEL-HINT",
        category="headphones",
        question="蓝牙耳机左耳无声",
        answer="请先确认电量，重新配对，换设备测试；若仍无声请告诉我型号。",
        customer_reply="请先确认电量，重新配对，换设备测试；若仍无声请告诉我型号。",
        applicability="蓝牙耳机",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )
    redundant_clarify = SupportKnowledge(
        id="RAG-HP-CL-REDUNDANT",
        category="headphones",
        question="单侧无声核对",
        answer="需确认单侧还是双侧无声。",
        customer_reply="",
        applicability="蓝牙耳机",
        source={"handling": "clarify"},
        data_origin="ragflow_retrieval",
        missing_information=["是单边没声音还是两边都没声音？"],
    )

    class SeqRepo:
        def __init__(self, items):
            self.items = list(items)

        def find(self, query):
            return self.items.pop(0)

    mem = IssueRepository(tmp_path / "hp_model_chat.sqlite3")
    model = ScriptedChatModel(responses=[AIMessage(content="不应调用主模型")])
    g = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "hp_model.sqlite3"),
        model=model,
        issue_repository=mem,
        support_repository=SeqRepo([prior_advice, redundant_clarify, redundant_clarify]),
        deterministic_quality_routing=True,
    )
    cfg = {"configurable": {"thread_id": "t-hp-model"}}
    s1 = g.invoke(
        {"messages": [HumanMessage(content="我的蓝牙耳机左耳没声音怎么办？", id="hm-1")]},
        config=cfg,
        context=ToolContext(user_id="DEMO-U-004", conversation_id="conv-hp-model"),
    )
    assert s1["support_phase"] == "advised"
    linked = mem.linked("DEMO-U-004", "conv-hp-model")
    ctx_web = ToolContext(user_id="DEMO-U-004", conversation_id="conv-hp-model", issue_id=linked)
    fb_text = "电量充足，我刚才重新配对，也换了两台手机，左耳还是没有声音。"
    s2 = g.invoke(
        {"messages": [HumanMessage(content=fb_text, id="hm-2")]},
        config=cfg,
        context=ctx_web,
    )
    assert len(model._requests) == 0
    assert s2["support_phase"] == "awaiting_information"
    assert s2["messages"][-1].text == "请问这款耳机的具体品牌和型号是什么？"
    assert "目前仍缺少能确认对应方案的关键条件" not in s2["messages"][-1].text

    # 再次命中已答缺项时不再重复问型号，给出有上下文的简短下一步并征询人工。
    s3 = g.invoke(
        {"messages": [HumanMessage(content=fb_text, id="hm-3")]},
        config=cfg,
        context=ctx_web,
    )
    assert s3["support_phase"] == "awaiting_information"
    assert s3["messages"][-1].text != "请问这款耳机的具体品牌和型号是什么？"
    assert "目前仍缺少能确认对应方案的关键条件" not in s3["messages"][-1].text
    assert "转人工" in s3["messages"][-1].text


def test_post_advice_tried_offer_handoff_once_and_preserves_mandatory_escalations(tmp_path):
    """已给建议+低风险步骤反馈+not_applicable 且未问上次结果仅征询人工一次，不放宽强制转接。"""
    usb_advice = SupportKnowledge(
        id="RAG-MS-USB-OFFER",
        category="mice",
        question="USB 接收器断连",
        answer="请把 USB 接收器改插到电脑自带 USB 口，更换接口并避开扩展坞再试。",
        customer_reply="请把 USB 接收器改插到电脑自带 USB 口，更换接口并避开扩展坞再试。",
        applicability="Windows 11 USB 接收器鼠标",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )

    class SeqRag:
        def __init__(self, items):
            self.items = list(items)

        def find(self, query):
            nxt = self.items.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

    no_rule = ValueError("RAG_NO_APPLICABLE_RULE")
    no_rule.rag_decision = "not_applicable"

    # 1) 征询人工一次后，再次反馈仍无适用规则 -> 立即转人工，不无限征询。
    mem1 = IssueRepository(tmp_path / "off1_chat.sqlite3")
    gw1 = RecordingGateway()
    g1 = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "off1.sqlite3"),
        model=ScriptedChatModel(responses=[AIMessage(content="不应调用")]),
        issue_repository=mem1,
        handoff_gateway=gw1,
        support_repository=SeqRag([usb_advice, no_rule, no_rule]),
        deterministic_quality_routing=True,
    )
    cfg1 = {"configurable": {"thread_id": "t-off-1"}}
    q1 = "我用 Windows 11，微软无线鼠标通过 USB 接收器断连，电池已换新"
    g1.invoke(
        {"messages": [HumanMessage(content=q1, id="of-1")]},
        config=cfg1,
        context=ToolContext(user_id="DEMO-U-004", conversation_id="conv-off-1"),
    )
    linked1 = mem1.linked("DEMO-U-004", "conv-off-1")
    ctx1 = ToolContext(user_id="DEMO-U-004", conversation_id="conv-off-1", issue_id=linked1)
    o2 = g1.invoke(
        {"messages": [HumanMessage(content="我换了两个 USB 口直连，还是断。", id="of-2")]},
        config=cfg1,
        context=ctx1,
    )
    assert o2["support_phase"] == "awaiting_information"
    assert not gw1.requests
    assert "不用重复试" in o2["messages"][-1].text and "转人工" in o2["messages"][-1].text
    o3 = g1.invoke(
        {"messages": [HumanMessage(content="我又换了个 USB 口直连，还是断。", id="of-3")]},
        config=cfg1,
        context=ctx1,
    )
    assert o3["support_phase"] == "transferred"
    assert len(gw1.requests) == 1
    assert "已完成已给排查步骤" in o3["support_handoff"]["reason"]

    # 2) conflict、证据无效、超时与安全风险仍强制立即转人工，绝不放宽。
    conflict_err = ValueError("RAG_NO_APPLICABLE_RULE")
    conflict_err.rag_decision = "conflict"
    usb_fb = "我换了两个 USB 口直连，还是断。"
    usb_env = "Windows 11 USB接收器"
    mandatory_cases = [
        (conflict_err, usb_fb, "RAG_NO_APPLICABLE_RULE"),
        (ValueError("RAG_EVIDENCE_INVALID"), usb_fb, "RAG_EVIDENCE_INVALID"),
        (ValueError("RAG_RETRIEVAL_TIMEOUT"), usb_fb, "RAG_RETRIEVAL_TIMEOUT"),
        (no_rule, "我换了两个 USB 口直连，但鼠标发烫很严重。", "RAG_NO_APPLICABLE_RULE"),
    ]
    for idx, (err_obj, fb_msg, expected_code) in enumerate(mandatory_cases):
        gw_m = RecordingGateway()
        g_m = create_order_agent(
            Settings(after_sales_db_path=tmp_path / f"mand_{idx}.sqlite3"),
            model=ScriptedChatModel(
                responses=[
                    tool_call(
                        "query_quality_support",
                        {"category": "mice", "issue": q1, "environment": usb_env},
                        f"m1-{idx}",
                    ),
                    tool_call(
                        "query_quality_support",
                        {"category": "mice", "issue": fb_msg, "environment": usb_env},
                        f"m2-{idx}",
                    ),
                ]
            ),
            handoff_gateway=gw_m,
            support_repository=SeqRag([usb_advice, err_obj]),
        )
        cfg_m = {"configurable": {"thread_id": f"t-mand-{idx}"}}
        ctx_m = ToolContext(user_id="DEMO-U-004")
        g_m.invoke({"messages": [{"role": "user", "content": q1}]}, config=cfg_m, context=ctx_m)
        sm2 = g_m.invoke(
            {"messages": [{"role": "user", "content": fb_msg}]}, config=cfg_m, context=ctx_m
        )
        assert sm2["support_phase"] == "transferred", f"不应放宽强制转人工：{expected_code}"
        assert sm2["support_error_code"] == expected_code
        assert len(gw_m.requests) == 1
        if "发烫" in fb_msg:
            assert sm2["messages"][-1].text.startswith(SAFETY_HANDOFF_PREFIX)


def test_followup_safety_risk_fast_handoff_skips_llm_and_rag(tmp_path):
    """同质量会话多轮明确陈述发烫等安全风险时免主模型与 RAG，走原记忆与质量工具转人工。"""

    class OneShotThenBoomRag:
        def __init__(self, first_result):
            self.first_result = first_result
            self.calls = 0

        def find(self, query):
            self.calls += 1
            if self.calls == 1:
                if isinstance(self.first_result, Exception):
                    raise self.first_result
                return self.first_result
            raise AssertionError("多轮安全风险快路径不应再次触发 RAG 检索")

    # 1) 耳机已给方案（advised）后，第二轮“刚刚充电的时候特别烫。”零主模型、零 RAG 检索。
    hp_advice = SupportKnowledge(
        id="RAG-HP-SAFE-1",
        category="headphones",
        question="蓝牙耳机左耳无声",
        answer="请先确认电量，重新配对，换设备测试。",
        customer_reply="请先确认电量，重新配对，换设备测试。",
        applicability="蓝牙耳机",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )
    mem1 = IssueRepository(tmp_path / "safe_f1_chat.sqlite3")
    gw1 = RecordingGateway()
    rag1 = OneShotThenBoomRag(hp_advice)
    model1 = ScriptedChatModel(responses=[AIMessage(content="不应调用主模型")])
    g1 = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "safe_f1.sqlite3"),
        model=model1,
        issue_repository=mem1,
        handoff_gateway=gw1,
        support_repository=rag1,
        deterministic_quality_routing=True,
    )
    cfg1 = {"configurable": {"thread_id": "t-safe-f1"}}
    s1 = g1.invoke(
        {"messages": [HumanMessage(content="我的蓝牙耳机左耳没声音怎么办？", id="sf1-1")]},
        config=cfg1,
        context=ToolContext(user_id="DEMO-U-004", conversation_id="conv-safe-f1"),
    )
    assert s1["support_phase"] == "advised"
    assert rag1.calls == 1
    linked1 = mem1.linked("DEMO-U-004", "conv-safe-f1")
    assert linked1 is not None

    collector = Collector()
    cfg1_t2 = {"configurable": {"thread_id": "t-safe-f1"}, "callbacks": [collector]}
    ctx1_web = ToolContext(
        user_id="DEMO-U-004", conversation_id="conv-safe-f1", issue_id=linked1
    )
    s2 = g1.invoke(
        {"messages": [HumanMessage(content="刚刚充电的时候特别烫。", id="sf1-2")]},
        config=cfg1_t2,
        context=ctx1_web,
    )
    assert len(model1._requests) == 0
    assert rag1.calls == 1
    assert s2["support_phase"] == "transferred"
    assert s2["support_question_count"] == 2
    assert s2["support_error_code"] == ""
    assert s2["support_handoff"]["code"] is None
    assert len(gw1.requests) == 1
    assert gw1.requests[0].issue == "刚刚充电的时候特别烫。"
    reply2 = s2["messages"][-1].text
    assert reply2.startswith(SAFETY_HANDOFF_PREFIX)
    assert "不要拆机" in reply2 and "对接人工客服成功" in reply2
    executed = [
        e["data"]["tool"]
        for e in collector.events
        if e["name"] == "tool_execution_diagnostic"
        and e["data"].get("stage") == "tool_execution"
        and e["data"].get("executed") is True
    ]
    assert executed == ["record_issue_memory", "query_quality_support"]
    ai_names = [m.name for m in s2["messages"] if isinstance(m, AIMessage) and m.name]
    assert ai_names[-2:] == [
        "deterministic_quality_safety_memory",
        "deterministic_quality_safety_query",
    ]
    saved = mem1.get("DEMO-U-004", linked1)
    assert any(
        ev["kind"] == "supplement"
        and ev["source"] == "user_statement"
        and ev["payload"]["text"] == "刚刚充电的时候特别烫。"
        for ev in saved["events"]
    )

    # 2) 首轮 awaiting_information 曾带 RAG_NO_APPLICABLE_RULE 时，次轮发烫清空旧码直出提醒。
    no_rule = ValueError("RAG_NO_APPLICABLE_RULE")
    no_rule.rag_decision = "not_applicable"
    mem2 = IssueRepository(tmp_path / "safe_f2_chat.sqlite3")
    gw2 = RecordingGateway()
    rag2 = OneShotThenBoomRag(no_rule)
    model2 = ScriptedChatModel(responses=[AIMessage(content="不应调用主模型")])
    g2 = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "safe_f2.sqlite3"),
        model=model2,
        issue_repository=mem2,
        handoff_gateway=gw2,
        support_repository=rag2,
        deterministic_quality_routing=True,
    )
    cfg2 = {"configurable": {"thread_id": "t-safe-f2"}}
    a1 = g2.invoke(
        {"messages": [HumanMessage(content="我的键盘背光不亮了，但是可以打字。", id="sf2-1")]},
        config=cfg2,
        context=ToolContext(user_id="DEMO-U-004", conversation_id="conv-safe-f2"),
    )
    assert a1["support_phase"] == "awaiting_information"
    assert a1["support_error_code"] == "RAG_NO_APPLICABLE_RULE"
    linked2 = mem2.linked("DEMO-U-004", "conv-safe-f2")
    a2 = g2.invoke(
        {"messages": [HumanMessage(content="现在充电盒异常发热，烫手。", id="sf2-2")]},
        config=cfg2,
        context=ToolContext(
            user_id="DEMO-U-004", conversation_id="conv-safe-f2", issue_id=linked2
        ),
    )
    assert len(model2._requests) == 0
    assert rag2.calls == 1
    assert a2["support_phase"] == "transferred"
    assert a2["support_error_code"] == ""
    assert a2["messages"][-1].text.startswith(SAFETY_HANDOFF_PREFIX)
    assert "暂时没有找到" not in a2["messages"][-1].text
    assert len(gw2.requests) == 1


def test_followup_safety_risk_guards_fallback_to_original_chain(tmp_path):
    """不确定、假设、否定、引用、敏感、换题、纠错、混合意图、多问题、冲突与开关关回原链。"""
    # 1) 单元级正反匹配边界。
    for ok_text in (
        "刚刚充电的时候特别烫。",
        "充电的时候很烫手，还有焦味。",
        "现在电池鼓包了，充电特别烫。",
        "刚才耳机充电冒烟了！",
        "刚进水了，充电口异常发热。",
    ):
        assert match_followup_safety_risk(ok_text, "headphones"), f"应命中：{ok_text}"

    blocked_samples = [
        "充电的时候好像有点烫",
        "不确定是不是充电发烫",
        "充电的时候特别烫正常吗？",
        "如果充电的时候很烫怎么办",
        "万一充电发烫会起火吗",
        "刚刚充电的时候不发烫。",
        "没有充电发烫，只是左耳没声音",
        "不算烫手，就是有点温热",
        "朋友说他耳机充电的时候特别烫。",
        "他说：“刚刚充电的时候特别烫。”",
        "网上评论说这款充电特别烫",
        "刚刚充电的时候特别烫，联系我 13812345678",
        "刚刚充电的时候特别烫，我的密码是 123456",
        "我的鼠标刚刚充电的时候特别烫。",
        "另外一个耳机刚刚充电很烫",
        "说错了，不是左耳没声音，是刚刚充电特别烫",
        "刚刚充电的时候特别烫，我要退货。",
        "刚刚充电的时候特别烫，顺便查一下订单",
        "刚刚充电的时候特别烫，请直接转人工客服",
        "上次充电的时候特别烫",
    ]
    for bad_text in blocked_samples:
        assert not match_followup_safety_risk(bad_text, "headphones"), f"应回原链：{bad_text}"

    # 2) 端到端回退验证：开关关、不确定/否定/混合、多问题、事实冲突、跨用户、待办退货。
    hp_advice = SupportKnowledge(
        id="RAG-HP-GUARD",
        category="headphones",
        question="蓝牙耳机左耳无声",
        answer="请先确认电量，重新配对。",
        customer_reply="请先确认电量，重新配对。",
        applicability="蓝牙耳机",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )

    class FixedAdviceRag:
        def find(self, query):
            return hp_advice

    def _setup_advised(name: str, *, routing: bool = True):
        mem = IssueRepository(tmp_path / f"{name}_chat.sqlite3")
        gw = RecordingGateway()
        q1_text = "我的蓝牙耳机左耳没声音怎么办？"
        model = ScriptedChatModel(
            responses=(
                [AIMessage(content=f"回退-{name}")]
                if routing
                else [
                    tool_call(
                        "query_quality_support",
                        {"category": "headphones", "issue": q1_text},
                        f"{name}-q1",
                    ),
                    AIMessage(content=f"回退-{name}"),
                ]
            )
        )
        graph = create_order_agent(
            Settings(after_sales_db_path=tmp_path / f"{name}.sqlite3"),
            model=model,
            issue_repository=mem,
            handoff_gateway=gw,
            support_repository=FixedAdviceRag(),
            deterministic_quality_routing=routing,
        )
        cfg = {"configurable": {"thread_id": f"t-{name}"}}
        conv = f"conv-{name}"
        graph.invoke(
            {"messages": [HumanMessage(content=q1_text, id=f"{name}-1")]},
            config=cfg,
            context=ToolContext(user_id="DEMO-U-004", conversation_id=conv),
        )
        return graph, mem, gw, model, cfg, conv

    # 2a) 开关关闭回原链。
    g_off, _, gw_off, m_off, cfg_off, conv_off = _setup_advised("sf_off", routing=False)
    r_off = g_off.invoke(
        {"messages": [HumanMessage(content="刚刚充电的时候特别烫。", id="sf_off-2")]},
        config=cfg_off,
        context=ToolContext(user_id="DEMO-U-004", conversation_id=conv_off),
    )
    assert len(m_off._requests) == 2
    assert r_off["messages"][-1].text == "回退-sf_off"
    assert not gw_off.requests

    # 2b) 不确定/否定/引用/混合退货/换品类均回原链。
    for idx, sample in enumerate(
        (
            "充电的时候好像有点烫",
            "刚刚充电的时候不发烫。",
            "朋友说他耳机充电的时候特别烫。",
            "刚刚充电的时候特别烫，我要退货。",
            "我的鼠标刚刚充电的时候特别烫。",
        )
    ):
        g_b, mem_b, gw_b, m_b, cfg_b, conv_b = _setup_advised(f"sf_neg_{idx}")
        lid = mem_b.linked("DEMO-U-004", conv_b)
        rb = g_b.invoke(
            {"messages": [HumanMessage(content=sample, id=f"sf_neg_{idx}-2")]},
            config=cfg_b,
            context=ToolContext(user_id="DEMO-U-004", conversation_id=conv_b, issue_id=lid),
        )
        assert len(m_b._requests) == 1, f"未回原链：{sample}"
        assert rb["messages"][-1].text == f"回退-sf_neg_{idx}"
        assert not gw_b.requests

    # 2c) 同一会话存在多个问题（has_multiple_issues）回原链。
    g_mul, mem_mul, gw_mul, m_mul, cfg_mul, conv_mul = _setup_advised("sf_multi")
    mem_mul.append(
        "DEMO-U-004",
        None,
        "statement",
        {"text": "我的键盘背光不亮"},
        "user_statement",
        "multi-extra",
        conv_mul,
        "m-extra",
    )
    r_mul = g_mul.invoke(
        {"messages": [HumanMessage(content="刚刚充电的时候特别烫。", id="sf_multi-2")]},
        config=cfg_mul,
        context=ToolContext(user_id="DEMO-U-004", conversation_id=conv_mul),
    )
    assert len(m_mul._requests) == 1
    assert r_mul["messages"][-1].text == "回退-sf_multi"
    assert not gw_mul.requests

    # 2d) 关联问题已有事实冲突回原链。
    g_cf, mem_cf, gw_cf, m_cf, cfg_cf, conv_cf = _setup_advised("sf_cf")
    lid_cf = mem_cf.linked("DEMO-U-004", conv_cf)
    mem_cf.append(
        "DEMO-U-004",
        lid_cf,
        "supplement",
        {"text": "当前是蓝牙连接"},
        "user_statement",
        "cf-bt",
        conv_cf,
        "m-cf-bt",
    )
    mem_cf.append(
        "DEMO-U-004",
        lid_cf,
        "supplement",
        {"text": "我用的是有线连接"},
        "user_statement",
        "cf-wired",
        conv_cf,
        "m-cf-wired",
    )
    assert mem_cf.get("DEMO-U-004", lid_cf)["conflicts"]
    r_cf = g_cf.invoke(
        {"messages": [HumanMessage(content="刚刚充电的时候特别烫。", id="sf_cf-2")]},
        config=cfg_cf,
        context=ToolContext(user_id="DEMO-U-004", conversation_id=conv_cf, issue_id=lid_cf),
    )
    assert len(m_cf._requests) == 1
    assert r_cf["messages"][-1].text == "回退-sf_cf"
    assert not gw_cf.requests

    # 2e) 跨用户或 issue_id 不一致回原链。
    g_cu, _, gw_cu, m_cu, cfg_cu, conv_cu = _setup_advised("sf_cu")
    r_cu = g_cu.invoke(
        {"messages": [HumanMessage(content="刚刚充电的时候特别烫。", id="sf_cu-2")]},
        config=cfg_cu,
        context=ToolContext(user_id="DEMO-U-001", conversation_id=conv_cu),
    )
    assert len(m_cu._requests) == 1
    assert r_cu["messages"][-1].text == "回退-sf_cu"
    assert not gw_cu.requests

    g_mm, _, gw_mm, m_mm, cfg_mm, conv_mm = _setup_advised("sf_mm")
    r_mm = g_mm.invoke(
        {"messages": [HumanMessage(content="刚刚充电的时候特别烫。", id="sf_mm-2")]},
        config=cfg_mm,
        context=ToolContext(
            user_id="DEMO-U-004", conversation_id=conv_mm, issue_id="MISMATCH-ISSUE-ID"
        ),
    )
    assert len(m_mm._requests) == 1
    assert r_mm["messages"][-1].text == "回退-sf_mm"
    assert not gw_mm.requests

    # 2f) 存在待办退货（return_stage 非空）回原链。
    g_ret, mem_ret, gw_ret, m_ret, cfg_ret, conv_ret = _setup_advised("sf_ret")
    lid_ret = mem_ret.linked("DEMO-U-004", conv_ret)
    r_ret = g_ret.invoke(
        {
            "messages": [HumanMessage(content="刚刚充电的时候特别烫。", id="sf_ret-2")],
            "return_stage": "awaiting_information",
            "return_has_request": True,
        },
        config=cfg_ret,
        context=ToolContext(user_id="DEMO-U-004", conversation_id=conv_ret, issue_id=lid_ret),
    )
    assert len(m_ret._requests) == 1
    assert r_ret["messages"][-1].text == "回退-sf_ret"
    assert not gw_ret.requests


def test_clarify_and_duplicate_never_pollute_support_advice_or_followup_actions(tmp_path):
    """澄清与重复拦截分支不得用未展示文本覆盖 support_advice，下轮绝不追问隐藏步骤。"""
    # 1) displayed_advice_text 仅认实际展示建议；保留本地旧记录，拒绝澄清与空回复 RAG 原文。
    assert displayed_advice_text({}) == ""
    assert (
        displayed_advice_text(
            {
                "answer": "请检查左右声道平衡是否居中。",
                "customer_reply": "",
                "data_origin": "source_grounded_summary",
                "source": {"handling": "basic_troubleshooting"},
            }
        )
        == "请检查左右声道平衡是否居中。"
    )
    assert (
        displayed_advice_text(
            {
                "answer": "重插或直连电脑 USB 口，更换其他 USB 接口。",
                "customer_reply": "重插或直连电脑 USB 口。",
                "data_origin": "ragflow_retrieval",
                "source": {"handling": "clarify"},
            }
        )
        == ""
    )
    assert (
        displayed_advice_text(
            {
                "answer": "重插或直连电脑 USB 口，更换其他 USB 接口。",
                "customer_reply": "",
                "data_origin": "ragflow_retrieval",
                "source": {"handling": "basic_troubleshooting"},
            }
        )
        == ""
    )

    # 2) 还原真实 Edge 三轮耳机场景：首轮经验给三步 -> 次轮 RAG 澄清含隐藏 USB 原文 ->
    #    第三轮用户确认三步均已试过，绝不追问隐藏的 USB 口/接口步骤。
    exp_advice = SupportKnowledge(
        id="EXP-HP-BT-3STEP",
        category="headphones",
        question="蓝牙耳机左耳无声",
        answer="请先确认电量，重新配对，换设备测试。",
        customer_reply="请先确认电量，重新配对，换设备测试。",
        applicability="蓝牙耳机",
        source={"handling": "basic_troubleshooting"},
        data_origin="evolved_experience",
    )
    clarify_with_hidden_usb = SupportKnowledge(
        id="RAG-HP-CL-USB",
        category="headphones",
        question="耳机单侧无声排查",
        answer="有线耳机请重插或直连电脑 USB 口、更换其他 USB 接口；蓝牙耳机请换设备测试。",
        customer_reply="",
        applicability="耳机无声",
        source={"handling": "clarify"},
        data_origin="ragflow_retrieval",
        missing_information=["换到另一台手机或电脑后，左耳是否仍然没有声音？"],
    )
    no_rule = ValueError("RAG_NO_APPLICABLE_RULE")
    no_rule.rag_decision = "not_applicable"

    class SeqRepo:
        def __init__(self, items):
            self.items = list(items)

        def find(self, query):
            nxt = self.items.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

    mem1 = IssueRepository(tmp_path / "hp_cl_chat.sqlite3")
    gw1 = RecordingGateway()
    model1 = ScriptedChatModel(responses=[AIMessage(content="不应调用主模型")])
    g1 = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "hp_cl.sqlite3"),
        model=model1,
        issue_repository=mem1,
        handoff_gateway=gw1,
        support_repository=SeqRepo([exp_advice, clarify_with_hidden_usb, no_rule]),
        deterministic_quality_routing=True,
    )
    cfg1 = {"configurable": {"thread_id": "t-hp-cl-usb"}}
    s1 = g1.invoke(
        {"messages": [HumanMessage(content="我的蓝牙耳机左耳没声音怎么办？", id="hcl-1")]},
        config=cfg1,
        context=ToolContext(user_id="DEMO-U-004", conversation_id="conv-hp-cl-usb"),
    )
    assert s1["support_phase"] == "advised"
    assert s1["support_advice"]["id"] == "EXP-HP-BT-3STEP"
    linked1 = mem1.linked("DEMO-U-004", "conv-hp-cl-usb")
    ctx1 = ToolContext(user_id="DEMO-U-004", conversation_id="conv-hp-cl-usb", issue_id=linked1)

    t2_msg = "我已经检查过声道平衡了，还是没有声音。"
    s2 = g1.invoke(
        {"messages": [HumanMessage(content=t2_msg, id="hcl-2")]},
        config=cfg1,
        context=ctx1,
    )
    assert s2["support_phase"] == "awaiting_information"
    assert s2["messages"][-1].text == "换到另一台手机或电脑后，左耳是否仍然没有声音？"
    assert s2["support_advice"]["id"] == "EXP-HP-BT-3STEP"
    assert not gw1.requests
    advice_events = [
        ev for ev in mem1.get("DEMO-U-004", linked1)["events"] if ev["kind"] == "advice"
    ]
    assert len(advice_events) == 1

    t3_msg = "电量充足，我刚才重新配对，也换了两台手机，左耳还是没有声音。"
    s3 = g1.invoke(
        {"messages": [HumanMessage(content=t3_msg, id="hcl-3")]},
        config=cfg1,
        context=ctx1,
    )
    assert len(model1._requests) == 0
    reply3 = s3["messages"][-1].text
    assert "USB" not in reply3 and "重插" not in reply3 and "更换其他" not in reply3
    assert "不用重复试" in reply3 and "转人工" in reply3
    assert s3["support_result"]["clarification_reason"] == OFFER_HANDOFF_AFTER_TRIED_REASON
    assert not gw1.requests

    # 3) 重复拦截分支（邀请人工）不得把未展示候选的文案写入 support_advice。
    dup_hidden_usb = SupportKnowledge(
        id="RAG-HP-DUP-USB",
        category="headphones",
        question="蓝牙耳机无声重复候选",
        answer="请先确认电量，重新配对，换设备测试。",
        customer_reply="如为有线请重插或直连电脑 USB 口，并更换其他 USB 接口。",
        applicability="蓝牙耳机",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )
    mem2 = IssueRepository(tmp_path / "hp_dup_chat.sqlite3")
    gw2 = RecordingGateway()
    g2 = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "hp_dup.sqlite3"),
        model=ScriptedChatModel(responses=[AIMessage(content="不应调用主模型")]),
        issue_repository=mem2,
        handoff_gateway=gw2,
        support_repository=SeqRepo([exp_advice, dup_hidden_usb, no_rule]),
        deterministic_quality_routing=True,
    )
    cfg2 = {"configurable": {"thread_id": "t-hp-dup-usb"}}
    g2.invoke(
        {"messages": [HumanMessage(content="我的蓝牙耳机左耳没声音怎么办？", id="hdu-1")]},
        config=cfg2,
        context=ToolContext(user_id="DEMO-U-004", conversation_id="conv-hp-dup-usb"),
    )
    linked2 = mem2.linked("DEMO-U-004", "conv-hp-dup-usb")
    ctx2 = ToolContext(user_id="DEMO-U-004", conversation_id="conv-hp-dup-usb", issue_id=linked2)
    d2 = g2.invoke(
        {"messages": [HumanMessage(content=t3_msg, id="hdu-2")]},
        config=cfg2,
        context=ctx2,
    )
    assert d2["support_phase"] == "awaiting_information"
    assert "不用重复试" in d2["messages"][-1].text and "转人工" in d2["messages"][-1].text
    assert d2["support_advice"]["id"] == "EXP-HP-BT-3STEP"
    d3 = g2.invoke(
        {"messages": [HumanMessage(content=t3_msg, id="hdu-3")]},
        config=cfg2,
        context=ctx2,
    )
    assert "USB" not in d3["messages"][-1].text and "重插" not in d3["messages"][-1].text

    # 4) 首轮仅为澄清（从未展示排查建议）时，support_advice 保持为空，不把澄清当已给建议。
    first_clarify = SupportKnowledge(
        id="RAG-FIRST-CL",
        category="headphones",
        question="耳机无声",
        answer="请重插或直连电脑 USB 口，并更换其他 USB 接口。",
        customer_reply="",
        applicability="耳机",
        source={"handling": "clarify"},
        data_origin="ragflow_retrieval",
        missing_information=["你是怎么连接这台设备的？"],
    )
    gw3 = RecordingGateway()
    g3 = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "hp_fcl.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {"category": "headphones", "issue": "左耳无声"},
                    "fc1",
                ),
                tool_call(
                    "query_quality_support",
                    {"category": "headphones", "issue": "左耳无声", "environment": "蓝牙"},
                    "fc2",
                ),
            ]
        ),
        handoff_gateway=gw3,
        support_repository=SeqRepo([first_clarify, ValueError("RAG_EVIDENCE_INVALID")]),
    )
    cfg3 = {"configurable": {"thread_id": "t-hp-fcl"}}
    ctx3 = ToolContext(user_id="DEMO-U-004")
    f1 = g3.invoke(
        {"messages": [{"role": "user", "content": "我的耳机左耳没声音"}]},
        config=cfg3,
        context=ctx3,
    )
    assert f1["support_phase"] == "awaiting_information"
    assert f1["support_advice"] == {}
    # 严格保留 UNKNOWN_CHUNK / RAG_EVIDENCE_INVALID 立即转人工边界。
    f2 = g3.invoke(
        {"messages": [{"role": "user", "content": "蓝牙连接，还是没声音"}]},
        config=cfg3,
        context=ctx3,
    )
    assert f2["support_phase"] == "transferred"
    assert f2["support_error_code"] == "RAG_EVIDENCE_INVALID"
    assert "USB" not in f2["messages"][-1].text and len(gw3.requests) == 1
