"""低风险无规则澄清、OS 降级、型号兜底、已试征询人工与状态防污染离线回归测试。

纯移动自 test_support_latency_and_handoff.py，全部断言保持不变。
"""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from orderagent.agents.agent_factory import create_order_agent
from orderagent.evaluation.runner import Collector
from orderagent.evolution.cli import build_engine
from orderagent.integrations.ragflow import RagflowKnowledge, RuleSelection
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.schemas.support_schema import SupportKnowledge, SupportQuery
from orderagent.settings import Settings
from orderagent.support_symptoms import (
    detect_assumed_unstated_os,
    extract_explicit_environment,
    pick_low_risk_clarification,
)
from orderagent.tools.support_tools import (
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
