"""方案 A（RuleSelection 搭便车结构化输出）与方案 B（分层快路由门禁）的离线单测与端到端回归。

全部采用口语化用户提问与离线内存替身，不访问外部网络、真实知识库或 .env。
"""

import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from orderagent.agents.agent_factory import create_order_agent
from orderagent.integrations.ragflow import (
    RagflowKnowledge,
    RuleSelection,
    _sanitize_selector_clarifying_question,
    _sanitize_selector_unconfirmed_steps,
)
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.schemas.support_schema import SupportKnowledge, SupportQuery
from orderagent.settings import Settings
from orderagent.support_symptoms import (
    match_clarification_answer,
    match_environment_supplement,
    match_explicit_handoff_request,
    match_followup_safety_risk,
    match_single_category_quality,
    match_troubleshooting_feedback,
)
from orderagent.tools.support_tools import (
    FLAG_ASKED_LAST_ADVICE_RESULT,
    FLAG_NO_RULE_CLARIFIED,
    FLAG_OFFERED_HANDOFF_AFTER_TRIED,
    NO_RULE_CLARIFY_REASON,
    OFFER_HANDOFF_AFTER_TRIED_REASON,
    SAFETY_HANDOFF_PREFIX,
    QualityAction,
    QualityDecisionContext,
    decide_quality_action,
)
from tests.fake_chat_model import ScriptedChatModel, tool_call
from tests.test_ragflow_after_sales import FakeRagClient
from tests.test_support_tools import RecordingGateway


class _SeqSelector:
    def __init__(self, responses: list[RuleSelection]):
        self._responses = list(responses)
        self.payloads: list[dict] = []

    def invoke(self, messages):
        self.payloads.append(json.loads(messages[1][1]))
        return self._responses.pop(0)


def _make_seq_rag(
    selections: list[RuleSelection],
    *,
    content: str = "先重置一下耳机盒，再更新耳机固件，最后重启手机试试。",
):
    client = FakeRagClient()
    client.retrieve = lambda **kwargs: [
        SimpleNamespace(id="chunk", content=content, document_name="故障知识.md")
    ]
    rag = object.__new__(RagflowKnowledge)
    rag.client = client
    rag.dataset_name = "售后规则知识库"
    rag.assistant_name = "售后助手"
    rag.selector = _SeqSelector(selections)
    return rag


def test_plan_a_all_tried_failed_colloquial_offers_handoff_with_zero_extra_llm_calls(tmp_path):
    """口语反馈全部试过（不命中旧动作正则）由同次 RuleSelection 识别，+0 次 LLM，先征询后转人工。"""
    custom_reply = "先重置一下耳机盒，再更新耳机固件，最后重启手机试试。"
    rag = _make_seq_rag(
        [
            RuleSelection(
                applicable=True,
                chunk_id="chunk",
                paragraph_start=1,
                paragraph_end=1,
                handling="basic_troubleshooting",
                decision="applicable",
                customer_reply=custom_reply,
            ),
            RuleSelection(
                applicable=False,
                chunk_id="",
                paragraph_start=0,
                paragraph_end=0,
                handling="human",
                decision="not_applicable",
                last_advice_feedback="all_tried_failed",
            ),
            RuleSelection(
                applicable=False,
                chunk_id="",
                paragraph_start=0,
                paragraph_end=0,
                handling="human",
                decision="not_applicable",
                last_advice_feedback="all_tried_failed",
            ),
        ],
        content=custom_reply,
    )
    gw = RecordingGateway()
    model = ScriptedChatModel(
        responses=[
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "我的蓝牙耳机左耳一直没声音"},
                "pa-1",
            ),
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "你刚才说的那三样我挨个弄了一遍，左耳还是哑的"},
                "pa-2",
            ),
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "还是不行，左耳一点动静都没有"},
                "pa-3",
            ),
        ]
    )
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "pa_all.sqlite3"),
        model=model,
        handoff_gateway=gw,
        support_repository=rag,
        issue_repository=IssueRepository(tmp_path / "pa_all_chat.sqlite3"),
    )
    cfg = {"configurable": {"thread_id": "t-pa-all"}}
    ctx = ToolContext(user_id="DEMO-U-004", conversation_id="conv-pa-all")

    s1 = graph.invoke(
        {"messages": [HumanMessage(content="我的蓝牙耳机左耳一直没声音，怎么办？", id="pa-m1")]},
        config=cfg,
        context=ctx,
    )
    assert s1["support_phase"] == "advised"
    # 首轮无前置建议，selector_query 不带 last_displayed_advice
    assert "last_displayed_advice" not in rag.selector.payloads[0]["query"]

    # 第二轮：口语“那三样挨个弄了一遍”不命中旧正则，但选规在同次调用返回 all_tried_failed
    s2 = graph.invoke(
        {
            "messages": [
                HumanMessage(content="你刚才说的那三样我挨个弄了一遍，左耳还是哑的", id="pa-m2")
            ]
        },
        config=cfg,
        context=ctx,
    )
    assert len(rag.selector.payloads) == 2
    assert rag.selector.payloads[1]["query"]["last_displayed_advice"] == custom_reply
    assert s2["support_phase"] == "awaiting_information"
    assert s2["support_result"]["clarification_reason"] == OFFER_HANDOFF_AFTER_TRIED_REASON
    pkey = s2["support_problem_key"]
    assert FLAG_OFFERED_HANDOFF_AFTER_TRIED in s2["support_flags"][pkey]
    assert not gw.requests

    # 第三轮仍无适用规则 -> 诚实转人工并保留具体原因
    s3 = graph.invoke(
        {"messages": [HumanMessage(content="还是不行，左耳一点动静都没有", id="pa-m3")]},
        config=cfg,
        context=ctx,
    )
    assert len(rag.selector.payloads) == 3
    assert s3["support_phase"] == "transferred"
    assert len(gw.requests) == 1
    assert "已完成已给排查步骤且仍无其他适用规则" in gw.requests[0].reason


def test_plan_a_partially_tried_asks_selector_unconfirmed_steps_on_custom_advice(tmp_path):
    """自定义非标签方案下，选规返回 partially_tried + unconfirmed_steps 直接自然点名未试步骤。"""
    custom_reply = "先重置一下耳机盒，再更新耳机固件，最后重启手机试试。"
    rag = _make_seq_rag(
        [
            RuleSelection(
                applicable=True,
                chunk_id="chunk",
                paragraph_start=1,
                paragraph_end=1,
                handling="basic_troubleshooting",
                decision="applicable",
                customer_reply=custom_reply,
            ),
            RuleSelection(
                applicable=False,
                chunk_id="",
                paragraph_start=0,
                paragraph_end=0,
                handling="human",
                decision="not_applicable",
                last_advice_feedback="partially_tried",
                unconfirmed_steps=["更新耳机固件", "重启手机"],
            ),
        ],
        content=custom_reply,
    )
    gw = RecordingGateway()
    model = ScriptedChatModel(
        responses=[
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "我的耳机左耳一直没声音"},
                "pp-1",
            ),
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "我刚才只把耳机盒重置了一遍，左耳还是没声音"},
                "pp-2",
            ),
        ]
    )
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "pa_part.sqlite3"),
        model=model,
        handoff_gateway=gw,
        support_repository=rag,
        issue_repository=IssueRepository(tmp_path / "pa_part_chat.sqlite3"),
    )
    cfg = {"configurable": {"thread_id": "t-pa-part"}}
    ctx = ToolContext(user_id="DEMO-U-004", conversation_id="conv-pa-part")
    graph.invoke(
        {"messages": [HumanMessage(content="我的耳机左耳一直没声音", id="pp-m1")]},
        config=cfg,
        context=ctx,
    )
    s2 = graph.invoke(
        {
            "messages": [
                HumanMessage(content="我刚才只把耳机盒重置了一遍，左耳还是没声音", id="pp-m2")
            ]
        },
        config=cfg,
        context=ctx,
    )
    assert s2["support_phase"] == "awaiting_information"
    reply = s2["messages"][-1].text
    assert "更新耳机固件" in reply and "重启手机" in reply
    assert "重置" not in reply
    pkey = s2["support_problem_key"]
    assert FLAG_ASKED_LAST_ADVICE_RESULT in s2["support_flags"][pkey]
    assert not gw.requests


def test_plan_a_long_tail_low_risk_symptom_clarifies_once_then_handoffs(tmp_path):
    """不在固定症状词表里的低风险长尾故障，由选规单句补问一次（受 support_flags 限 1 次）。"""
    rag = _make_seq_rag(
        [
            RuleSelection(
                applicable=False,
                chunk_id="",
                paragraph_start=0,
                paragraph_end=0,
                handling="human",
                decision="not_applicable",
                clarifying_question="这款键盘目前是用蓝牙还是 USB 接收器连电脑的？",
                clarifying_slot="connection",
            ),
            RuleSelection(
                applicable=False,
                chunk_id="",
                paragraph_start=0,
                paragraph_end=0,
                handling="human",
                decision="not_applicable",
                clarifying_question="这款键盘具体是什么型号？",
                clarifying_slot="model",
            ),
        ]
    )
    gw = RecordingGateway()
    model = ScriptedChatModel(
        responses=[
            tool_call(
                "query_quality_support",
                {"category": "keyboards", "issue": "我这无线键盘的宏按键设置保存不了，咋回事"},
                "lt-1",
            ),
            tool_call(
                "query_quality_support",
                {
                    "category": "keyboards",
                    "issue": "我这无线键盘的宏按键设置保存不了，咋回事",
                    "environment": "USB接收器",
                    "is_question": False,
                },
                "lt-2",
            ),
        ]
    )
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "pa_lt.sqlite3"),
        model=model,
        handoff_gateway=gw,
        support_repository=rag,
        issue_repository=IssueRepository(tmp_path / "pa_lt_chat.sqlite3"),
    )
    cfg = {"configurable": {"thread_id": "t-pa-lt"}}
    ctx = ToolContext(user_id="DEMO-U-004", conversation_id="conv-pa-lt")

    s1 = graph.invoke(
        {
            "messages": [
                HumanMessage(content="我这无线键盘的宏按键设置保存不了，咋回事？", id="lt-m1")
            ]
        },
        config=cfg,
        context=ctx,
    )
    assert s1["support_phase"] == "awaiting_information"
    assert s1["messages"][-1].text == "这款键盘目前是用蓝牙还是 USB 接收器连电脑的？"
    assert s1["support_result"]["clarification_reason"] == NO_RULE_CLARIFY_REASON
    assert s1["support_result"]["missing_slot"] == "connection"
    pkey = s1["support_problem_key"]
    assert s1["support_flags"][pkey] == {FLAG_NO_RULE_CLARIFIED}
    assert not gw.requests

    # 第二轮补充后仍无适用规则 -> 受 support_flags 限制不再二次补问，诚实转人工
    s2 = graph.invoke(
        {"messages": [HumanMessage(content="我用的是 USB 接收器连电脑的", id="lt-m2")]},
        config=cfg,
        context=ctx,
    )
    assert s2["support_phase"] == "transferred"
    assert len(gw.requests) == 1


def test_plan_a_safety_sanitizers_and_non_applicable_hard_guards(tmp_path):
    """安全风险、冲突/不可靠判定、内部标记/PII 注入、已答槽位均被程序硬守卫拦截。"""
    # 1) 净化函数拒绝含内部标记、PII、安全词、多问句或超长的选规补问/步骤
    assert (
        _sanitize_selector_clarifying_question(
            "请核对 chunk-1 文档里的型号？", "model", forbidden_markers=("chunk-1",)
        )
        is None
    )
    assert (
        _sanitize_selector_clarifying_question("请提供手机号 13812345678 方便核实？", "other")
        is None
    )
    assert (
        _sanitize_selector_clarifying_question("你是蓝牙连的？还是系统是 Windows？", "connection")
        is None
    )
    assert (
        _sanitize_selector_clarifying_question("你充电的时候有没有发烫？", "other") is None
    )
    assert _sanitize_selector_unconfirmed_steps(
        ["重启手机", "查 chunk-1 原文", "联系 13812345678", "检查是否发烫", "更新固件"],
        forbidden_markers=("chunk-1",),
    ) == ("重启手机", "更新固件")

    # 2) safety_risk=True 时即使选规返回 clarifying_question 与 not_reported，仍强制安全转人工
    d_risk = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(category="headphones", issue="耳机充电的时候摸着特别烫"),
            latest_user="耳机充电的时候摸着特别烫",
            safety_risk=True,
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
            selector_last_advice_feedback="not_reported",
            selector_clarifying_question="你是蓝牙还是有线连的？",
            selector_clarifying_slot="connection",
        )
    )
    assert d_risk.action == QualityAction.HANDOFF
    assert d_risk.safety_risk is True

    # 3) decision="conflict" 即使带 clarifying_question 也必须立即转人工
    d_conflict = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(category="keyboards", issue="我这无线键盘宏按键保存不了"),
            latest_user="我这无线键盘宏按键保存不了",
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="conflict",
            selector_clarifying_question="你是用蓝牙还是接收器连的？",
            selector_clarifying_slot="connection",
        )
    )
    assert d_conflict.action == QualityAction.HANDOFF

    # 4) 对应槽位在用户原文中已明确给出时，拒绝选规重复追问
    d_answered = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="keyboards",
                issue="我这蓝牙键盘的宏按键保存不了",
                environment="蓝牙",
            ),
            effective_env="蓝牙",
            latest_user="我这蓝牙键盘的宏按键保存不了",
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
            selector_clarifying_question="你是通过蓝牙还是有线连的？",
            selector_clarifying_slot="connection",
        )
    )
    assert d_answered.action == QualityAction.HANDOFF

    # 5) 端到端安全红线：选规在发烫场景返回 clarifying_question，系统仍直出安全停用提醒并转人工
    rag_risk = _make_seq_rag(
        [
            RuleSelection(
                applicable=False,
                chunk_id="",
                paragraph_start=0,
                paragraph_end=0,
                handling="human",
                decision="not_applicable",
                clarifying_question="你是用原装线充的吗？",
                clarifying_slot="other",
            )
        ]
    )
    gw = RecordingGateway()
    g = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "pa_risk.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {"category": "headphones", "issue": "我的耳机充电的时候特别烫"},
                    "rk-1",
                )
            ]
        ),
        handoff_gateway=gw,
        support_repository=rag_risk,
        issue_repository=IssueRepository(tmp_path / "pa_risk_chat.sqlite3"),
    )
    sr = g.invoke(
        {"messages": [HumanMessage(content="我的耳机充电的时候特别烫", id="rk-m1")]},
        config={"configurable": {"thread_id": "t-pa-risk"}},
        context=ToolContext(user_id="DEMO-U-004"),
    )
    assert sr["support_phase"] == "transferred"
    assert sr["messages"][-1].text.startswith(SAFETY_HANDOFF_PREFIX)
    assert len(gw.requests) == 1

    # 6) 重复方案返回 SupportKnowledge（B17）时同样支持选规反馈与未确认步骤
    dup_knowledge = SupportKnowledge(
        id="K-DUP-1",
        category="headphones",
        question="耳机左耳无声",
        answer="先重置一下耳机盒，再更新耳机固件。",
        customer_reply="先重置一下耳机盒，再更新耳机固件。",
        applicability="通用",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
        selection_feedback="partially_tried",
        selection_unconfirmed_steps=["更新耳机固件"],
    )
    d_dup = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(category="headphones", issue="我只重置了耳机盒，还是没声音"),
            latest_user="我只重置了耳机盒，还是没声音",
            all_user_statements=("我的耳机左耳没声音", "我只重置了耳机盒，还是没声音"),
            attempts=("先重置一下耳机盒，再更新耳机固件。",),
            last_advice=dup_knowledge.model_dump(mode="json"),
            knowledge=dup_knowledge,
            selector_last_advice_feedback=dup_knowledge.selection_feedback,
            selector_unconfirmed_steps=tuple(dup_knowledge.selection_unconfirmed_steps),
        )
    )
    assert d_dup.action == QualityAction.ASK_LAST_RESULT
    assert d_dup.branch == "B17_ATTEMPTED_SOLUTION_ASK_LAST_RESULT"
    assert "更新耳机固件试过了吗？" in d_dup.message


@pytest.mark.parametrize(
    "utterance",
    [
        "我刚才是不是说反了，其实没试过重连蓝牙",
        "算了别管耳机了，顺便问下我昨天买的鼠标",
        "好像有点不太对劲，充电的时候似乎稍微有点烫",
        "朋友说他换了根线就好了，我还没试",
        "我的耳机左耳没声音，麻烦加我微信 wx_abc12345 联系",
        "不用转人工，帮我查下订单 DEMO-HP-O-0001 的进度",
    ],
)
def test_plan_b_complex_colloquial_utterances_fall_back_to_main_agent(utterance):
    """方案 B 分层快路由门禁：否定/换题/纠错/不确定/引用/PII/越界意图统一回退主 Agent。"""
    assert match_single_category_quality(utterance) is None
    assert match_explicit_handoff_request(utterance) is False
    assert match_followup_safety_risk(utterance, "headphones") is False
    assert match_clarification_answer(utterance, "headphones", missing_slot="connection") is None
    assert match_environment_supplement(utterance, "headphones", known_env="") is None
    assert match_troubleshooting_feedback(utterance, "headphones", "左耳没声音") is False


def test_plan_b_end_to_end_complex_followup_falls_back_to_main_agent(tmp_path):
    """端到端验证：复杂纠错/换题口语命中分层门禁后不走快路由，交回主 Agent 处理。"""
    advice = SupportKnowledge(
        id="RAG-PB-1",
        category="headphones",
        question="蓝牙耳机左耳没声音",
        answer="先确认电量，再重新配对蓝牙。",
        customer_reply="先确认电量，再重新配对蓝牙。",
        applicability="蓝牙耳机",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )

    class OneAdviceRag:
        def find(self, query):
            return advice

    mem = IssueRepository(tmp_path / "pb_chat.sqlite3")
    model = ScriptedChatModel(
        responses=[AIMessage(content="好的，我们先把刚才说反的情况核对清楚。")]
    )
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "pb.sqlite3"),
        model=model,
        issue_repository=mem,
        support_repository=OneAdviceRag(),
        deterministic_quality_routing=True,
    )
    cfg = {"configurable": {"thread_id": "t-pb-1"}}
    ctx = ToolContext(user_id="DEMO-U-004", conversation_id="conv-pb-1")
    s1 = graph.invoke(
        {"messages": [HumanMessage(content="我的蓝牙耳机左耳没声音怎么办？", id="pb-m1")]},
        config=cfg,
        context=ctx,
    )
    assert s1["support_phase"] == "advised"
    assert len(model._requests) == 0

    linked = mem.linked("DEMO-U-004", "conv-pb-1")
    s2 = graph.invoke(
        {
            "messages": [
                HumanMessage(content="不好意思我刚才讲错了，不是左耳，是右耳没声音", id="pb-m2")
            ]
        },
        config=cfg,
        context=ToolContext(user_id="DEMO-U-004", conversation_id="conv-pb-1", issue_id=linked),
    )
    # 复杂纠错回退主 Agent（1 次主模型调用），不强行走确定性快路由
    assert len(model._requests) == 1
    assert "核对清楚" in s2["messages"][-1].text
