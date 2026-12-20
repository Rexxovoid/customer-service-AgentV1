"""首轮确定性质量路由、主动人工直达与 PII/歧义守卫离线回归测试。

纯移动自 test_support_latency_and_handoff.py，全部断言保持不变。
"""

from langchain_core.messages import AIMessage, HumanMessage

from orderagent.agents.agent_factory import create_order_agent
from orderagent.evaluation.runner import Collector, FixtureKnowledge
from orderagent.integrations.ragflow import RagflowKnowledge, RuleSelection
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.schemas.support_schema import SupportQuery
from orderagent.settings import Settings
from orderagent.support_symptoms import (
    contains_contact_or_pii,
    extract_explicit_environment,
    match_explicit_handoff_request,
    match_single_category_quality,
    symptom_label,
)
from orderagent.tools.support_tools import SAFETY_HANDOFF_PREFIX
from tests.fake_chat_model import ScriptedChatModel
from tests.test_ragflow_after_sales import FakeRagClient, Selector
from tests.test_support_clarification_and_escalation import _make_no_rule_rag
from tests.test_support_tools import RecordingGateway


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
