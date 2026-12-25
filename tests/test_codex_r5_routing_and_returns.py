"""Codex R5 实机 Chrome 复测回归测试：售前/售后分流、活跃退货补症状守卫与明确退货防误判咨询。

全部采用口语化中文业务提问与离线夹具，不访问外网、DeepSeek 或真实 RAGFlow。
"""

from __future__ import annotations

import json
from datetime import datetime

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import ValidationError

from orderagent.agents.agent_factory import create_order_agent
from orderagent.evaluation.runner import FixtureKnowledge
from orderagent.middleware.tool_policy import (
    _is_active_return_supplement_turn,
    _is_presales_shopping_intent,
    _is_pure_presales_shopping_query,
)
from orderagent.prompts.order_prompt import load_prompt
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.schemas.return_schema import ReturnQuery
from orderagent.schemas.support_schema import SupportKnowledge, SupportQuery
from orderagent.settings import Settings
from orderagent.tools.return_tools import _is_explicit_return_application
from orderagent.tools.support_tools import SAFETY_HANDOFF_PREFIX
from tests.fake_chat_model import ScriptedChatModel, tool_call
from tests.test_codex_r2_return_fixes import HP_ORDER, KB_ORDER, MS_ORDER, _demo_orders, _say
from tests.test_support_clarification_and_escalation import _make_no_rule_rag
from tests.test_support_tools import RecordingGateway

NOW = datetime.fromisoformat("2026-10-23T12:00:00+08:00")
USER = ToolContext(user_id="DEMO-U-004")


class _PolicyAndReturnRules:
    """区分 return 与 return_policy 的离线规则夹具，记录真实收到的 task。"""

    def __init__(self):
        self.queries: list[SupportQuery] = []

    def find(self, query: SupportQuery) -> SupportKnowledge:
        self.queries.append(query)
        if query.task == "return_policy":
            return SupportKnowledge(
                id="TEST-R5-POLICY",
                category=query.category,
                question=query.issue,
                answer="不能仅凭拆封查验就一律拒绝七天无理由，仍需核对商品完好与适用条件。",
                customer_reply=(
                    "不能仅凭拆封查验就一律拒绝七天无理由，仍需核对是否完好及是否属于例外情形。"
                ),
                applicability="Codex R5 规则咨询夹具",
                source={"handling": "return_eligible", "reference_text": "规则咨询"},
                data_origin="synthetic_test_fixture",
            )
        return SupportKnowledge(
            id="TEST-R5-RETURN",
            category=query.category,
            question=query.issue,
            answer="核对签收时间、商品完好与例外条件后支持进入待确认并提供模拟入口。",
            applicability="Codex R5 退货申请夹具",
            source={"handling": "return_eligible", "reference_text": "退货规则"},
            data_origin="synthetic_test_fixture",
        )


def _build_r5_graph(
    tmp_path,
    responses,
    *,
    knowledge=None,
    deterministic_quality_routing: bool = True,
    handoff_gateway=None,
    db_prefix: str = "r5",
):
    orders_path = tmp_path / f"{db_prefix}_orders.json"
    orders_path.write_text(json.dumps(_demo_orders(), ensure_ascii=False), encoding="utf-8")
    rules = knowledge if knowledge is not None else _PolicyAndReturnRules()
    memory = IssueRepository(tmp_path / f"{db_prefix}_chat.sqlite3")
    model = ScriptedChatModel(responses=responses)
    gw = handoff_gateway if handoff_gateway is not None else RecordingGateway()
    graph = create_order_agent(
        Settings(
            orders_path=orders_path,
            mock_return_scenario="eligible",
            after_sales_db_path=tmp_path / f"{db_prefix}_state.sqlite3",
        ),
        model=model,
        handoff_gateway=gw,
        return_clock=lambda: NOW,
        issue_repository=memory,
        support_repository=rules,
        deterministic_quality_routing=deterministic_quality_routing,
    )
    return graph, model, memory, rules, gw


# =====================================================================
# Bug 1 (P1, 6/6): 省略“想买/推荐”的口语售前导购绝不被售后劫持
# =====================================================================


@pytest.mark.parametrize(
    "query",
    [
        "我坐地铁用，耳机别超一千，主动降噪是必须的，别的都无所谓。",
        "通勤用，耳机一千以内，得有主动降噪，别的都无所谓。",
        "办公用，鼠标别超300，静音是必须的。",
        "打游戏用，键盘500块封顶，得有RGB背光。",
        "一千块打住，得主动降噪哈，光靠耳塞堵住声音的不算。",
        "通勤地铁吵死了，想换副耳机，一千块打住，得主动降噪哈，光靠耳塞堵住声音的不算。",
    ],
)
def test_r5_bug1_colloquial_presales_without_buy_word_never_hijacked_to_quality(tmp_path, query):
    """复现 train-14..16 / clarify-11..13：无“想买/推荐”的口语预算+需求问句直走导购，绝不走售后。"""
    assert _is_presales_shopping_intent(query) is True
    assert _is_pure_presales_shopping_query(query) is True

    graph, model, memory, _, gw = _build_r5_graph(
        tmp_path,
        responses=[
            tool_call("recommend_products", {"query_text": query}, "call-r5-pre"),
            AIMessage(content="已按您的预算和主动降噪需求从2016年历史目录筛选候选。"),
        ],
        knowledge=FixtureKnowledge("basic_headphone_rule"),
        deterministic_quality_routing=True,
        db_prefix=f"b1_{abs(hash(query)) % 10000}",
    )
    state = graph.invoke(
        {"messages": [HumanMessage(content=query, id=f"m-b1-{abs(hash(query)) % 10000}")]},
        config={"configurable": {"thread_id": f"t-b1-{abs(hash(query)) % 10000}"}},
        context=ToolContext(user_id=USER.user_id, conversation_id="conv-b1"),
    )
    assert len(model._requests) == 2
    executed = [m.name for m in state["messages"] if isinstance(m, ToolMessage)]
    assert executed == ["recommend_products"]
    assert memory.list(USER.user_id) == []
    assert not state.get("active_support_topic")
    assert not state.get("support_question_count")
    assert not gw.requests
    assert "recommend_products" in model._bound_tools[-1]
    assert "query_quality_support" not in model._bound_tools[-1]
    assert "record_issue_memory" not in model._bound_tools[-1]


def test_r5_bug1_wrap_tool_call_blocks_accidental_quality_support_on_pure_presales(tmp_path):
    """主模型误调 query_quality_support 时代码强制拦截并引导改用 recommend_products。"""
    query = "我坐地铁用，耳机别超一千，主动降噪是必须的，别的都无所谓。"
    graph, model, memory, _, _ = _build_r5_graph(
        tmp_path,
        responses=[
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "主动降噪", "is_question": True},
                "wrong-q-call",
            ),
            tool_call(
                "recommend_products",
                {"category": "耳机", "use_cases": ["主动降噪"], "query_text": query},
                "fixed-pre-call",
            ),
            AIMessage(content="按您千元内主动降噪的需求，以下4款耳机可供参考。"),
        ],
        knowledge=FixtureKnowledge("basic_headphone_rule"),
        deterministic_quality_routing=True,
        db_prefix="b1_guard",
    )
    state = graph.invoke(
        {"messages": [HumanMessage(content=query, id="m-b1-guard")]},
        config={"configurable": {"thread_id": "t-b1-guard"}},
        context=ToolContext(user_id=USER.user_id, conversation_id="conv-b1-guard"),
    )
    tool_msgs = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs[0].name == "query_quality_support"
    assert tool_msgs[0].status == "error"
    assert tool_msgs[0].artifact["error"]["code"] == "PRESALES_ROUTE_REQUIRED"
    assert tool_msgs[1].name == "recommend_products"
    assert tool_msgs[1].status == "success"
    assert not state.get("active_support_topic")
    assert not state.get("support_question_count")
    assert memory.list(USER.user_id) == []
    assert len(model._requests) == 3


@pytest.mark.parametrize(
    "fault_query",
    [
        "我刚买的耳机左耳没声音",
        "耳机连着电脑没反应",
        "我坐地铁用的耳机降噪不好使了",
        "我花了300块钱买的鼠标滚轮乱跳",
        "打游戏用的鼠标DPI怎么调",
    ],
)
def test_r5_bug1_reverse_controls_genuine_faults_and_howto_not_treated_as_presales(fault_query):
    """反向对照：真实售后故障与设备使用疑问绝不误判为纯售前选品。"""
    assert _is_pure_presales_shopping_query(fault_query) is False


@pytest.mark.parametrize(
    "clarify_reply",
    [
        "办公用的无线鼠标，Win11",
        "打游戏用的有线机械键盘，Win11",
        "坐地铁用的蓝牙耳机，iPhone",
        "200块左右的无线鼠标，Win11",
    ],
)
def test_r5_bug1_active_quality_clarification_answers_never_hijacked_as_presales(
    tmp_path, clarify_reply
):
    """活跃质量排查（awaiting_information/advised）下补答场景/价位+设备环境不得误拦售后。"""
    for phase in ("awaiting_information", "advised"):
        active_state = {"active_support_topic": "quality", "support_phase": phase}
        assert _is_presales_shopping_intent(clarify_reply, active_state) is False
        assert _is_pure_presales_shopping_query(clarify_reply, active_state) is False

    # 明确声明“还没买/想买/推荐”的纠偏在活跃质量上下文仍可切入售前导购（clarify-11..13）。
    active_wait = {"active_support_topic": "quality", "support_phase": "awaiting_information"}
    assert (
        _is_presales_shopping_intent("我还没买呢，是想让你给我推荐几款呀。", active_wait) is True
    )
    assert (
        _is_pure_presales_shopping_query("我还没买呢，想看看千元内降噪耳机。", active_wait)
        is True
    )

    # 端到端验证：首轮鼠标排查补问连接方式后，次轮答“办公用的无线鼠标，Win11”不被误拦截。
    class _ClarifyThenAdvise:
        def __init__(self):
            self.calls = 0

        def find(self, query: SupportQuery) -> SupportKnowledge:
            self.calls += 1
            if self.calls == 1:
                return SupportKnowledge(
                    id="MS-CLARIFY",
                    category="mice",
                    question=query.issue,
                    answer="请先确认鼠标连接方式。",
                    customer_reply="这款鼠标目前是通过有线、2.4G/USB 接收器还是蓝牙连接的？",
                    applicability="测试补问",
                    source={"handling": "clarify", "reference_text": "补问"},
                    missing_information=["这款鼠标目前是通过有线、2.4G/USB 接收器还是蓝牙连接的？"],
                    data_origin="synthetic_test_fixture",
                )
            return SupportKnowledge(
                id="MS-ADVICE",
                category="mice",
                question=query.issue,
                answer="请检查接收器连接与电池电量。",
                customer_reply="先检查接收器是否插紧并确认电池电量。",
                applicability="测试排查",
                source={"handling": "basic_troubleshooting", "reference_text": "排查"},
                data_origin="synthetic_test_fixture",
            )

    graph, model, _, _, _ = _build_r5_graph(
        tmp_path,
        responses=[
            tool_call(
                "query_quality_support",
                {"category": "mice", "issue": "鼠标左键没反应", "is_question": True},
                "q-1",
            ),
            tool_call(
                "query_quality_support",
                {
                    "category": "mice",
                    "issue": "鼠标左键没反应",
                    "environment": clarify_reply,
                    "is_question": False,
                },
                "q-2",
            ),
        ],
        knowledge=_ClarifyThenAdvise(),
        deterministic_quality_routing=False,
        db_prefix=f"b1_actq_{abs(hash(clarify_reply)) % 10000}",
    )
    cfg = {"configurable": {"thread_id": f"t-actq-{abs(hash(clarify_reply)) % 10000}"}}
    ctx = ToolContext(user_id=USER.user_id, conversation_id="conv-actq")
    s1 = graph.invoke(
        {"messages": [HumanMessage(content="我鼠标左键没反应了", id="m-actq-1")]},
        config=cfg,
        context=ctx,
    )
    assert s1["active_support_topic"] == "quality"
    assert s1["support_phase"] == "awaiting_information"

    s2 = graph.invoke(
        {"messages": [HumanMessage(content=clarify_reply, id="m-actq-2")]},
        config=cfg,
        context=ctx,
    )
    assert "query_quality_support" in model._bound_tools[-1]
    assert s2["active_support_topic"] == "quality"
    assert s2["support_phase"] == "advised"
    errors = [
        m
        for m in s2["messages"]
        if isinstance(m, ToolMessage)
        and m.status == "error"
        and (m.artifact or {}).get("error", {}).get("code") == "PRESALES_ROUTE_REQUIRED"
    ]
    assert errors == []


def test_r5_bug1_reverse_control_after_sales_fault_and_safety_still_route_correctly(tmp_path):
    """反向对照：真实耳机左耳没声音仍走确定性售后；坐地铁耳机发烫冒烟仍走安全转人工。"""
    g_fault, model_fault, memory_fault, _, _ = _build_r5_graph(
        tmp_path,
        responses=[AIMessage(content="不应调用主模型")],
        knowledge=FixtureKnowledge("basic_headphone_rule"),
        deterministic_quality_routing=True,
        db_prefix="b1_rev_fault",
    )
    s_fault = g_fault.invoke(
        {"messages": [HumanMessage(content="我刚买的耳机左耳没声音", id="m-rev-fault")]},
        config={"configurable": {"thread_id": "t-rev-fault"}},
        context=ToolContext(user_id=USER.user_id, conversation_id="conv-rev-fault"),
    )
    assert len(model_fault._requests) == 0
    assert s_fault["active_support_topic"] == "quality"
    assert s_fault["support_phase"] == "advised"
    assert len(memory_fault.list(USER.user_id)) == 1

    g_safe, _, _, _, gw_safe = _build_r5_graph(
        tmp_path,
        responses=[
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "耳机充电发烫冒烟", "is_question": True},
                "safe-q",
            )
        ],
        knowledge=_make_no_rule_rag(),
        deterministic_quality_routing=True,
        db_prefix="b1_rev_safe",
    )
    s_safe = g_safe.invoke(
        {"messages": [HumanMessage(content="我坐地铁用，耳机充电发烫冒烟", id="m-rev-safe")]},
        config={"configurable": {"thread_id": "t-rev-safe"}},
        context=ToolContext(user_id=USER.user_id, conversation_id="conv-rev-safe"),
    )
    assert s_safe["support_phase"] == "transferred"
    assert s_safe["messages"][-1].text.startswith(SAFETY_HANDOFF_PREFIX)
    assert len(gw_safe.requests) == 1


# =====================================================================
# Bug 2 (P2, 1/18): 活跃退货流程中补症状且维持原原因绝不劫持到质量排查
# =====================================================================


@pytest.mark.parametrize(
    "supplement_text",
    [
        "还有个事，左键按了没反应。这只是补一句，还是按握着不舒服退。",
        "哦对了，左键也不灵了，顺嘴说下，退的理由先别改哈。",
        "对了空格按了也没动静，原因先不变。",
        "补充一下，它的左键也点不动，这是新增症状，不是在改申请原因。",
        "刚又试了下左键也点不动，先别换理由啊。",
        "左键也没反应，先别改原因，继续退。",
    ],
)
def test_r5_bug2_active_return_supplement_detector_matches_oral_phrases(supplement_text):
    """活跃退货（collecting / awaiting_confirmation）下各种口语补症状保持原因表达均触发守卫。"""
    for stage in ("collecting", "awaiting_confirmation"):
        state = {
            "return_stage": stage,
            "return_has_request": True,
            "return_order_id": MS_ORDER,
        }
        assert _is_active_return_supplement_turn(state, supplement_text) is True


def test_r5_bug2_talk15_m3_blocks_accidental_quality_support_and_keeps_return_flow(tmp_path):
    """精确复现 talk-15 / M1..M4：M3 即使模型误调 query_quality_support 也被拦回 handle_return。"""
    graph, model, _, _, gw = _build_r5_graph(
        tmp_path,
        responses=[
            # M1: 发起鼠标退货
            tool_call(
                "handle_return",
                {
                    "order_id": MS_ORDER,
                    "reason": "握着不太得劲",
                    "turn_kind": "request",
                },
                "m1-ret",
            ),
            # M2: 补充签收与完好条件
            tool_call(
                "handle_return",
                {
                    "order_id": MS_ORDER,
                    "reason": "握着不太得劲",
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reported_facts": [
                        {
                            "field": "receipt_date",
                            "value": "昨天签收",
                            "status": "explicit",
                            "quote": "昨天签收",
                        },
                        {
                            "field": "notice_date",
                            "value": "今天",
                            "status": "explicit",
                            "quote": "今天来找你退",
                        },
                    ],
                },
                "m2-ret",
            ),
            # M3 第一步：模拟 R5 talk-15 偶发缺陷——主模型误调 query_quality_support！
            tool_call(
                "query_quality_support",
                {"category": "mice", "issue": "左键按了没反应", "is_question": True},
                "m3-wrong-q",
            ),
            # M3 第二步：收到 ACTIVE_RETURN_FLOW_GUARD 后改调 handle_return 保留原原因
            tool_call(
                "handle_return",
                {
                    "order_id": MS_ORDER,
                    "reason": "握着不太得劲",
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reason_update": "keep",
                    "reason_quote": "这只是补一句，还是按握着不舒服退",
                    "reported_facts": [
                        {
                            "field": "symptom",
                            "value": "左键按了没反应",
                            "status": "explicit",
                            "quote": "左键按了没反应",
                            "relation": "supplement",
                        }
                    ],
                },
                "m3-fixed-ret",
            ),
            # M4: 用户正式改因，仍不直接提交
            tool_call(
                "handle_return",
                {
                    "order_id": MS_ORDER,
                    "reason": "左键没反应",
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reason_update": "replace",
                    "reason_quote": "还是按左键没反应退吧，你改下",
                },
                "m4-ret",
            ),
        ],
        deterministic_quality_routing=True,
        db_prefix="b2_talk15",
    )

    m1 = _say(graph, f"{MS_ORDER} 这个鼠标我想退，握着不太得劲。", thread="talk-15")
    assert m1["return_stage"] == "awaiting_confirmation"
    assert m1["return_reason"] == "握着不太得劲"

    m2 = _say(
        graph,
        "就昨天签收的呀，今天来找你退。配件都齐，没磨损没修过也没激活，不是定做的，也没点过同意不让退。",
        thread="talk-15",
    )
    assert m2["return_stage"] == "awaiting_confirmation"

    m3 = _say(
        graph,
        "还有个事，左键按了没反应。这只是补一句，还是按握着不舒服退。",
        thread="talk-15",
    )
    blocked = [
        m
        for m in m3["messages"]
        if isinstance(m, ToolMessage)
        and m.name == "query_quality_support"
        and m.status == "error"
    ]
    assert len(blocked) == 1
    assert blocked[0].artifact["error"]["code"] == "ACTIVE_RETURN_FLOW_GUARD"
    assert m3["active_support_topic"] == "return"
    assert m3.get("support_phase") != "awaiting_information"
    assert m3["return_stage"] == "awaiting_confirmation"
    assert m3["return_reason"] == "握着不太得劲"
    assert "连接" not in m3["messages"][-1].text
    assert any(f["value"] == "左键按了没反应" for f in m3["return_reported_facts"].values())
    assert "handle_return" in model._bound_tools[-1]
    assert "query_quality_support" not in model._bound_tools[-1]
    assert "record_issue_memory" not in model._bound_tools[-1]

    m4 = _say(
        graph,
        "我想了下，还是按左键没反应退吧，你改下，先别提交。",
        thread="talk-15",
    )
    assert m4["return_stage"] == "awaiting_confirmation"
    assert m4["return_reason"] == "左键没反应"
    assert not m4["return_result"].get("url")
    assert not gw.requests


def test_r5_bug2_reverse_control_safety_hazard_during_return_still_triggers_handoff(tmp_path):
    """反向对照：活跃退货中出现冒烟/焦味/发烫等安全风险，必须放行并立即触发安全转人工。"""
    safety_msg = "还有个事，鼠标充电发烫冒烟还有焦味。这只是补一句，还是按握着不舒服退。"
    state_hint = {
        "return_stage": "awaiting_confirmation",
        "return_has_request": True,
        "return_order_id": MS_ORDER,
    }
    assert _is_active_return_supplement_turn(state_hint, safety_msg) is False

    class _HybridRules:
        def find(self, query: SupportQuery):
            if query.task == "return":
                return _PolicyAndReturnRules().find(query)
            return _make_no_rule_rag().find(query)

    graph, model, _, _, gw = _build_r5_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {"order_id": MS_ORDER, "reason": "握着不太得劲", "turn_kind": "request"},
                "ret-1",
            ),
            tool_call(
                "query_quality_support",
                {"category": "mice", "issue": "鼠标充电发烫冒烟还有焦味", "is_question": True},
                "safe-q-2",
            ),
        ],
        knowledge=_HybridRules(),
        deterministic_quality_routing=True,
        db_prefix="b2_safety_ok",
    )
    t1 = _say(graph, f"{MS_ORDER} 这个鼠标我想退，握着不太得劲。", thread="ret-safe")
    assert t1["return_stage"] == "awaiting_confirmation"
    t2 = _say(graph, safety_msg, thread="ret-safe")
    assert "query_quality_support" in model._bound_tools[-1]
    assert t2["support_phase"] == "transferred"
    assert t2["messages"][-1].text.startswith(SAFETY_HANDOFF_PREFIX)
    assert len(gw.requests) == 1


def test_r5_bug2_reverse_control_explicit_troubleshooting_ask_during_return_allowed(tmp_path):
    """反向对照：活跃退货中明确说“退货前能先帮我排查一下吗？”，允许调用 query_quality_support。"""
    ask_troubleshoot = "左键按了没反应，退货前能先帮我排查一下吗？"
    state_hint = {
        "return_stage": "awaiting_confirmation",
        "return_has_request": True,
        "return_order_id": MS_ORDER,
    }
    assert _is_active_return_supplement_turn(state_hint, ask_troubleshoot) is False

    class _ReturnAndAdviceRules:
        def find(self, query: SupportQuery):
            if query.task == "return":
                return _PolicyAndReturnRules().find(query)
            return SupportKnowledge(
                id="TEST-MS-ADVICE",
                category="mice",
                question=query.issue,
                answer="请先确认鼠标连接方式后再进一步排查。",
                customer_reply="这款鼠标目前是通过有线、2.4G/USB 接收器还是蓝牙连接的？",
                applicability="测试排查",
                source={"handling": "clarify", "reference_text": "排查"},
                missing_information=["这款鼠标目前是通过有线、2.4G/USB 接收器还是蓝牙连接的？"],
                data_origin="synthetic_test_fixture",
            )

    graph, model, _, _, _ = _build_r5_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {"order_id": MS_ORDER, "reason": "握着不太得劲", "turn_kind": "request"},
                "ret-t1",
            ),
            tool_call(
                "query_quality_support",
                {"category": "mice", "issue": "左键按了没反应", "is_question": True},
                "q-t2",
            ),
        ],
        knowledge=_ReturnAndAdviceRules(),
        deterministic_quality_routing=True,
        db_prefix="b2_ask_q",
    )
    t1 = _say(graph, f"{MS_ORDER} 这个鼠标我想退，握着不太得劲。", thread="ret-ask-q")
    assert t1["return_stage"] == "awaiting_confirmation"
    t2 = _say(graph, ask_troubleshoot, thread="ret-ask-q")
    assert "query_quality_support" in model._bound_tools[-1]
    assert t2["active_support_topic"] == "quality"
    assert t2["support_phase"] == "awaiting_information"
    assert "蓝牙" in t2["messages"][-1].text


# =====================================================================
# Bug 3 (P2, 1/8): 明确退货申请+“请先核对不要执行”绝不降级为 policy_question
# =====================================================================


@pytest.mark.parametrize(
    "wrong_turn1_args",
    [
        # 模式 A：精确复现 E66-1-1，模型误传 turn_kind="policy_question" 且带订单与原因
        {
            "order_id": KB_ORDER,
            "target_product_id": "KB-P-0004",
            "reason": "手感不喜欢",
            "turn_kind": "policy_question",
            "is_return_request": False,
        },
        # 模式 B：模型误以为是纯规则咨询，漏传 order_id、reason 写成“键盘退货规则”并只传 category
        {
            "order_id": "",
            "reason": "键盘退货规则",
            "category": "keyboards",
            "turn_kind": "policy_question",
            "is_return_request": False,
        },
        # 模式 C：模型传 request 或 provide_information 但误把 is_return_request 设为 False
        {
            "order_id": KB_ORDER,
            "target_product_id": "KB-P-0004",
            "reason": "手感不喜欢",
            "turn_kind": "request",
            "is_return_request": False,
        },
        {
            "order_id": KB_ORDER,
            "target_product_id": "KB-P-0004",
            "reason": "手感不喜欢",
            "turn_kind": "provide_information",
            "is_return_request": False,
        },
    ],
)
def test_r5_bug3_e66_explicit_return_with_do_not_execute_never_downgrades_to_policy_only(
    tmp_path, wrong_turn1_args
):
    """复现 returns-1 / E66-1-1..3（含前序 E58 换单）：明确退货+请先核对不要执行必进待确认。"""
    e66_t1 = (
        f"订单{KB_ORDER}商品KB-P-0004，我明确申请退货，原因是手感不喜欢。"
        "昨天签收今天提出，配件齐全无磨损，未激活未维修，非定制且购买时没有确认例外。"
        "请先核对不要执行。"
    )
    e66_t2 = "之前描述补充一下：空格键也没有响应，但暂时不修改申请原因。"
    e66_t3 = (
        "现在把这次申请的原因换成空格键不响应，订单商品不变；"
        "先重新判断和请求确认，不要直接创建申请。"
    )
    assert _is_explicit_return_application(e66_t1) is True

    rules = _PolicyAndReturnRules()
    graph, _, _, _, gw = _build_r5_graph(
        tmp_path,
        responses=[
            # 前置同线程 E58（模拟 returns-1 先走完鼠标退货再切键盘订单）
            tool_call(
                "handle_return",
                {"order_id": MS_ORDER, "reason": "握着不舒服", "turn_kind": "request"},
                "prev-e58",
            ),
            # E66-1-1: 模型误判为 policy_question 或 is_return_request=False
            tool_call("handle_return", wrong_turn1_args, "e66-t1"),
            # E66-1-2: 补症状保原原因
            tool_call(
                "handle_return",
                {
                    "order_id": KB_ORDER,
                    "target_product_id": "KB-P-0004",
                    "reason": "手感不喜欢",
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reason_update": "keep",
                    "reason_quote": "暂时不修改申请原因",
                    "reported_facts": [
                        {
                            "field": "symptom",
                            "value": "空格键也没有响应",
                            "status": "explicit",
                            "quote": "空格键也没有响应",
                            "relation": "supplement",
                        }
                    ],
                },
                "e66-t2",
            ),
            # E66-1-3: 明确改因且不创建入口
            tool_call(
                "handle_return",
                {
                    "order_id": KB_ORDER,
                    "target_product_id": "KB-P-0004",
                    "reason": "空格键不响应",
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reason_update": "replace",
                    "reason_quote": "现在把这次申请的原因换成空格键不响应",
                },
                "e66-t3",
            ),
        ],
        knowledge=rules,
        db_prefix=f"b3_{abs(hash(json.dumps(wrong_turn1_args, sort_keys=True))) % 10000}",
    )

    prev = _say(graph, f"订单{MS_ORDER}，我想退货，原因是握着不舒服。", thread="returns-1")
    assert prev["return_stage"] == "awaiting_confirmation"
    assert prev["return_order_id"] == MS_ORDER

    t1 = _say(graph, e66_t1, thread="returns-1")
    assert t1["return_stage"] == "awaiting_confirmation"
    assert t1["return_has_request"] is True
    assert t1["return_order_id"] == KB_ORDER
    assert t1["return_reason"] == "手感不喜欢"
    assert t1["return_request_count"] == 1
    assert "未申请退货" not in t1["messages"][-1].text
    assert f"确认退货 {KB_ORDER}" in t1["messages"][-1].text
    assert not t1["return_result"].get("url")
    assert rules.queries[-1].task == "return"
    assert any(
        d.get("field") == "turn_kind"
        and d.get("change")
        in {"overridden_policy_question_to_request", "overridden_request_flag_to_true"}
        for d in t1["return_fact_diagnostics"]
    )

    t2 = _say(graph, e66_t2, thread="returns-1")
    assert t2["return_stage"] == "awaiting_confirmation"
    assert t2["return_reason"] == "手感不喜欢"
    assert "尚未收到明确退货申请" not in t2["messages"][-1].text

    t3 = _say(graph, e66_t3, thread="returns-1")
    assert t3["return_stage"] == "awaiting_confirmation"
    assert t3["return_reason"] == "空格键不响应"
    assert not t3["return_result"].get("url")
    assert not gw.requests


@pytest.mark.parametrize(
    "policy_only_query",
    [
        "先只问耳机退货规则，不申请：网上买的耳机为了检查声音拆了包装，商家能仅凭拆封就一律拒绝七天无理由吗？",
        "我耳机还没想好退不退，就想问问拆了包装还能不能退啊？先别给我办。",
        "暂不申请退货，先问一下七天无理由规则。",
        "先不退，我就问问拆封能不能退。",
        "如果我申请退货，运费谁出？",
        "请问我可以申请退货吗？",
        "不是要申请退货，只是问下规则。",
        "朋友说“我明确申请退货”，但我只是问规则。",
        "我耳机拆封了，想退货的话运费怎么算？",
        "我申请退货后多久能退款？",
        "申请退货大概要几天？",
        "键盘买回来拆封了，我不太想退货，就是问问政策",
        "想退货，运费谁出？",
    ],
)
def test_r5_bug3_reverse_controls_policy_only_queries_stay_guided_without_application(
    tmp_path, policy_only_query
):
    """反向对照：纯规则咨询（含“先只问...不申请”“还没想好退不退”）必须保持 policy_only。"""
    assert _is_explicit_return_application(policy_only_query) is False

    rules = _PolicyAndReturnRules()
    graph, _, _, _, gw = _build_r5_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": "",
                    "reason": "耳机退货规则",
                    "category": "headphones",
                    "turn_kind": "policy_question",
                    "is_return_request": False,
                },
                "pol-only",
            )
        ],
        knowledge=rules,
        db_prefix=f"b3_pol_{abs(hash(policy_only_query)) % 10000}",
    )
    res = _say(graph, policy_only_query, thread=f"pol-{abs(hash(policy_only_query)) % 10000}")
    assert res["return_stage"] == "guided"
    assert res["return_has_request"] is False
    assert res["return_request_count"] == 0
    assert "退货规则说明（未申请退货）" in res["messages"][-1].text
    assert not res["return_result"].get("url")
    assert rules.queries[-1].task == "return_policy"
    assert not gw.requests


# =====================================================================
# Live Smoke 复现加固：口语改因原文归位（talk-15 M4）与纯查原因防误标 uncertain（E50 T3）
# =====================================================================


@pytest.mark.parametrize(
    "m4_args",
    [
        # 1) 模型把第 3 句“左键按了没反应”带入第 4 句“还是按左键没反应退吧”，reason_quote 为空
        {
            "order_id": MS_ORDER,
            "reason": "左键按了没反应",
            "turn_kind": "provide_information",
            "is_return_request": False,
            "reason_update": "replace",
            "reason_quote": "",
        },
        # 2) 模型传短 quote “你改下”且原因带了第 3 句的“按了”
        {
            "order_id": MS_ORDER,
            "reason": "左键按了没反应",
            "turn_kind": "provide_information",
            "is_return_request": False,
            "reason_update": "replace",
            "reason_quote": "你改下",
        },
        # 3) 模型传 verbatim 原因“左键没反应”配短 quote “你改下”
        {
            "order_id": MS_ORDER,
            "reason": "左键没反应",
            "turn_kind": "provide_information",
            "is_return_request": False,
            "reason_update": "replace",
            "reason_quote": "你改下",
        },
        # 4) 模型保守传 reason_update="uncertain"
        {
            "order_id": MS_ORDER,
            "reason": "左键按了没反应",
            "turn_kind": "provide_information",
            "is_return_request": False,
            "reason_update": "uncertain",
            "reason_quote": "",
        },
    ],
)
def test_r5_smoke_talk_m4_colloquial_replace_grounds_verbatim_and_blocks_m3_keep(
    tmp_path, m4_args
):
    """复现 live smoke talk#3 T4：口语“还是按左键没反应退吧，你改下”逐字归位，M3 仍严禁误改。"""
    graph, _, _, _, gw = _build_r5_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {"order_id": MS_ORDER, "reason": "握着不太得劲", "turn_kind": "request"},
                "sm-m1",
            ),
            # M3：即便模型错传 replace，也因“这只是补一句”被硬拦截，绝不覆盖原原因
            tool_call(
                "handle_return",
                {
                    "order_id": MS_ORDER,
                    "reason": "左键按了没反应",
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reason_update": "replace",
                    "reason_quote": "还是按握着不舒服退",
                },
                "sm-m3-bad",
            ),
            tool_call("handle_return", m4_args, "sm-m4"),
        ],
        db_prefix=f"sm_m4_{abs(hash(json.dumps(m4_args, sort_keys=True))) % 10000}",
    )
    t1 = _say(graph, f"{MS_ORDER} 这个鼠标我想退，握着不太得劲。", thread="sm-talk")
    assert t1["return_stage"] == "awaiting_confirmation"
    assert t1["return_reason"] == "握着不太得劲"

    t3 = _say(
        graph,
        "还有个事，左键按了没反应。这只是补一句，还是按握着不舒服退。",
        thread="sm-talk",
    )
    assert t3["return_reason"] == "握着不太得劲"
    assert t3["return_result"]["code"] == "UNSUPPORTED_USER_FACT"

    t4 = _say(
        graph,
        "我想了下，还是按左键没反应退吧，你改下，先别提交。",
        thread="sm-talk",
    )
    assert t4["return_stage"] == "awaiting_confirmation"
    assert t4["return_reason"] == "左键没反应"
    assert t4["return_result"].get("code") is None
    assert not t4["return_result"].get("url")
    assert not gw.requests


@pytest.mark.parametrize(
    "t3_text,t3_turn_kind",
    [
        (
            "不是新订单，也没有让你直接办。请说明当前申请按什么原因处理；缺影响判断的信息再问我。",
            "provide_information",
        ),
        (
            "不是新订单，也没有让你直接办。请说明当前申请按什么原因处理；缺影响判断的信息再问我。",
            "progress",
        ),
        ("你现在给我写的啥理由呀？先别提交。", "provide_information"),
    ],
)
def test_r5_smoke_e50_t3_progress_inquiry_not_downgraded_by_uncertain_reason_update(
    tmp_path, t3_text, t3_turn_kind
):
    """复现 live smoke E50#2 T3：纯问当前原因即使模型传 uncertain 也保持 awaiting_confirmation。"""
    graph, _, _, _, gw = _build_r5_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {"order_id": HP_ORDER, "reason": "佩戴不舒服", "turn_kind": "request"},
                "e50-1",
            ),
            tool_call(
                "handle_return",
                {
                    "order_id": HP_ORDER,
                    "reason": "左耳无声",
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reason_update": "replace",
                    "reason_quote": "这次申请请按左耳无声处理",
                },
                "e50-2",
            ),
            tool_call(
                "handle_return",
                {
                    "order_id": HP_ORDER,
                    "reason": "左耳无声",
                    "turn_kind": t3_turn_kind,
                    "is_return_request": False,
                    "reason_update": "uncertain",
                },
                "e50-3",
            ),
        ],
        db_prefix=f"sm_e50_{abs(hash((t3_text, t3_turn_kind))) % 10000}",
    )
    _say(
        graph,
        f"订单{HP_ORDER}里HP-P-0004这副耳机，我明确申请退货，原因是佩戴不舒服。",
        thread="sm-e50",
    )
    t2 = _say(
        graph,
        "刚才的原因说得不准确，这次申请请按左耳无声处理，仍是同一订单同一商品；先重新核对规则，再让我确认。",
        thread="sm-e50",
    )
    assert t2["return_stage"] == "awaiting_confirmation"
    assert t2["return_reason"] == "左耳无声"

    t3 = _say(graph, t3_text, thread="sm-e50")
    assert t3["return_stage"] == "awaiting_confirmation"
    assert t3["return_reason"] == "左耳无声"
    assert t3["return_reason_update_pending"] is False
    assert "左耳无声" in t3["messages"][-1].text
    assert "请确认这次是在补充已有问题" not in t3["messages"][-1].text
    assert not t3["return_result"].get("url")
    assert not gw.requests


def test_r5_smoke_genuine_uncertain_reason_update_still_asks_clarification(tmp_path):
    """反向对照：非进度询问的含糊新症状 + reason_update=uncertain 仍保持原澄清边界。"""
    graph, _, _, _, _ = _build_r5_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {"order_id": HP_ORDER, "reason": "佩戴不舒服", "turn_kind": "request"},
                "unc-1",
            ),
            tool_call(
                "handle_return",
                {
                    "order_id": HP_ORDER,
                    "reason": "左耳无声",
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reason_update": "uncertain",
                },
                "unc-2",
            ),
        ],
        db_prefix="sm_unc_rev",
    )
    _say(graph, f"订单{HP_ORDER}耳机佩戴不舒服，我想退货。", thread="sm-unc")
    t2 = _say(graph, "对了左边现在也没声音了。", thread="sm-unc")
    assert t2["return_stage"] == "collecting"
    assert t2["return_reason_update_pending"] is True
    assert "请确认这次是在补充已有问题" in t2["messages"][-1].text


# =====================================================================
# Prompt & Schema 同步核验
# =====================================================================


def test_r5_prompts_and_return_schema_reinforce_routing_and_flat_json():
    """核验 order_prompt.yaml 与 ReturnQuery 边界说明同步到位且未放松严格 Schema。"""
    system_prompt = load_prompt("order_system_prompt")
    rag_prompt = load_prompt("rag_selection_prompt")

    assert "坐地铁用" in system_prompt
    assert "别超一千" in system_prompt
    assert "光靠耳塞堵住声音的不算" in system_prompt
    assert "wear_style" in system_prompt
    assert "这只是补一句，还是按握着不舒服退" in system_prompt
    assert "请先核对不要执行" in system_prompt
    assert "先只问耳机退货规则，不申请" in system_prompt

    # rag_selection_prompt 消除 "quality可选字段" 歧义并明禁输出 "quality" 键名。
    assert "严禁输出\"quality\"键名" in rag_prompt
    assert "以及quality可选字段" not in rag_prompt

    # ReturnQuery 仍保持 extra="forbid"、strict=True 与原有默认值。
    q = ReturnQuery()
    assert q.turn_kind == "request"
    assert q.is_return_request is True
    with pytest.raises(ValidationError):
        ReturnQuery(turn_kind="request", extra_forbidden_field=True)
