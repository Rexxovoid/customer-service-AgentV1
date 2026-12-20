"""多轮缺项补答、步骤反馈、Web issue_id 追问与多轮快路径守卫离线回归测试。

纯移动自 test_support_latency_and_handoff.py，全部断言保持不变。
"""

from langchain_core.messages import AIMessage, HumanMessage

from orderagent.agents.agent_factory import create_order_agent
from orderagent.evaluation.runner import Collector
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.schemas.support_schema import SupportKnowledge
from orderagent.settings import Settings
from orderagent.support_symptoms import (
    match_clarification_answer,
    match_environment_supplement,
    match_explicit_handoff_request,
    match_single_category_quality,
    match_troubleshooting_feedback,
)
from orderagent.tools.support_tools import (
    ASK_LAST_ADVICE_RESULT,
    OFFER_HANDOFF_AFTER_TRIED_REASON,
    POST_CLARIFY_MODEL_REASON,
)
from tests.fake_chat_model import ScriptedChatModel, tool_call
from tests.test_support_tools import RecordingGateway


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
