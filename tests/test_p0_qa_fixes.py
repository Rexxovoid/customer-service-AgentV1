"""P0 实机 QA 缺陷回归测试（P0-1 截断上限与恢复、P0-2 跨会话循环熔断、P0-3 退货直转人工优先）。"""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import SecretStr

from orderagent.agents.agent_factory import create_order_agent
from orderagent.evaluation.runner import Collector, FixtureKnowledge
from orderagent.integrations.handoff import MockHandoffGateway
from orderagent.models.deepseek_model import DEFAULT_MAIN_MODEL_MAX_TOKENS, create_deepseek_model
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.repositories.support_repository import JsonSupportRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.settings import Settings
from orderagent.tools.support_tools import create_support_tools
from tests.fake_chat_model import ScriptedChatModel, tool_call
from tests.test_support_tools import RecordingGateway


def _build_agent(
    tmp_path,
    responses,
    *,
    name="case",
    memory=None,
    gateway=None,
    deterministic_quality_routing=False,
    support_repository=None,
):
    model = ScriptedChatModel(responses=responses)
    settings = Settings(after_sales_db_path=tmp_path / f"{name}_business.sqlite3")
    issue_repo = memory or IssueRepository(tmp_path / f"{name}_chat.sqlite3")
    gw = gateway if gateway is not None else RecordingGateway()
    graph = create_order_agent(
        settings,
        model=model,
        issue_repository=issue_repo,
        handoff_gateway=gw,
        support_repository=(
            support_repository
            if support_repository is not None
            else FixtureKnowledge("basic_headphone_rule")
        ),
        deterministic_quality_routing=deterministic_quality_routing,
    )
    return graph, model, issue_repo, gw


def _invoke(graph, text, *, thread="t-p0", msg_id=None, collector=None, context="default"):
    ctx = (
        ToolContext(user_id="DEMO-U-004", conversation_id=thread)
        if context == "default"
        else context
    )
    cfg = {
        "configurable": {"thread_id": thread},
        "recursion_limit": 40,
        "callbacks": [collector] if collector else [],
    }
    return graph.invoke(
        {"messages": [HumanMessage(content=text, id=msg_id or f"msg-{thread}")]},
        config=cfg,
        context=ctx,
    )


# ---------------------------------------------------------------------------
# P0-1: 输出截断上限提升（1200 -> 4096）与非变更轮截断安全恢复（E50 / E58 / E38）
# ---------------------------------------------------------------------------


def test_deepseek_model_max_tokens_raised_to_4096():
    """主模型默认 max_tokens 提升至 4096，避免复杂退货参数或长回复触发 1200 截断 502。"""
    model = create_deepseek_model(Settings(api_key=SecretStr("fake-p0-key")))
    assert DEFAULT_MAIN_MODEL_MAX_TOKENS == 4096
    assert model.max_tokens == 4096
    assert model.max_retries == 1
    assert model.use_responses_api is False


def test_truncated_invalid_tool_call_on_non_mutating_return_recovers_without_502(tmp_path):
    """E50/E58：复杂退货工具 JSON 因 length 截断进入 invalid_tool_calls 时安全提示且不 502。"""
    truncated_ai = AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "name": "handle_return",
                "args": '{"order_id":"DEMO-HP-O-0004","reported_facts":[{"field":"symptom"',
                "id": "call-trunc-1",
                "error": "JSON truncated",
                "type": "invalid_tool_call",
            }
        ],
        response_metadata={"finish_reason": "length"},
        additional_kwargs={"reasoning_content": "PRIVATE-REASONING-DO-NOT-LOG"},
    )
    graph, model, _, _ = _build_agent(tmp_path, [truncated_ai], name="trunc_invalid")
    collector = Collector()
    state = _invoke(
        graph,
        "订单 DEMO-HP-O-0004 这副耳机刚签收没几天，左耳没声音还老断连，盒子里配件都齐，我要退货。",
        thread="t-trunc-1",
        collector=collector,
    )
    assert len(model._requests) == 1
    reply = state["messages"][-1].text
    assert "尚未执行任何操作" in reply
    assert not state.get("return_stage")
    diag = next(e["data"] for e in collector.events if e["name"] == "model_output_diagnostic")
    assert diag["error_code"] == "MODEL_OUTPUT_TRUNCATED"
    assert diag["finish_reason"] == "length"
    assert "PRIVATE-REASONING" not in json.dumps(diag)


def test_truncated_half_batch_tool_calls_never_executes_partial_mutation(tmp_path):
    """finish_reason=length 同时存在已解析 tool_calls 与被截断 invalid_tool_calls 时整批中止。"""
    half_truncated = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "handle_return",
                "args": {"order_id": "DEMO-HP-O-0004", "reason": "左耳没声音"},
                "id": "call-ok-half",
                "type": "tool_call",
            }
        ],
        invalid_tool_calls=[
            {
                "name": "record_issue_memory",
                "args": '{"text":"左耳',
                "id": "call-bad-half",
                "error": "JSON truncated",
                "type": "invalid_tool_call",
            }
        ],
        response_metadata={"finish_reason": "length"},
    )
    graph, _, _, _ = _build_agent(tmp_path, [half_truncated], name="trunc_half")
    state = _invoke(graph, "我这单耳机左耳没声音，帮我退货吧。", thread="t-half")
    assert "尚未执行任何操作" in state["messages"][-1].text
    assert not state.get("return_stage")
    assert not any(isinstance(m, ToolMessage) for m in state["messages"])


def test_truncated_summary_after_readonly_query_recovers_cleanly(tmp_path):
    """只读查单成功后总结被 length 截断为空白时，优雅恢复而不报 502。"""
    graph, _, _, _ = _build_agent(
        tmp_path,
        [
            tool_call("query_order", {"order_id": "DEMO-HP-O-0004"}, "ord-1"),
            AIMessage(content="", response_metadata={"finish_reason": "length"}),
        ],
        name="trunc_readonly",
    )
    collector = Collector()
    state = _invoke(
        graph,
        "帮我看看订单 DEMO-HP-O-0004 现在发货了没有",
        thread="t-ro",
        collector=collector,
    )
    assert "查询结果已获取" in state["messages"][-1].text
    assert "截断" in state["messages"][-1].text
    assert any(
        e["name"] == "model_output_diagnostic"
        and e["data"]["error_code"] == "MODEL_OUTPUT_TRUNCATED"
        for e in collector.events
    )


def test_truncated_usable_partial_text_keeps_content_and_emits_diagnostic(tmp_path):
    """非空正文因 length 截断时保留可用部分、附加诚实提示并记录诊断，不抛 502。"""
    graph, _, _, _ = _build_agent(
        tmp_path,
        [
            AIMessage(
                content="这几款无线鼠标里，M185 更偏向日常办公轻便使用，",
                response_metadata={"finish_reason": "length"},
            )
        ],
        name="trunc_partial",
    )
    collector = Collector()
    state = _invoke(
        graph, "我想买个平时办公用的鼠标，帮我讲讲区别", thread="t-partial", collector=collector
    )
    reply = state["messages"][-1].text
    assert "M185" in reply and "未展示完整" in reply
    diag = next(e["data"] for e in collector.events if e["name"] == "model_output_diagnostic")
    assert diag["stage"] == "model_response_truncated"
    assert diag["error_code"] == "MODEL_OUTPUT_TRUNCATED"


def test_truncated_after_mutating_tool_still_raises_error(tmp_path):
    """本轮已发生记忆写入等有副作用操作后再遇空截断，必须继续抛错而非掩盖不确定态。"""
    text = "我的耳机左耳一直没声音，麻烦先帮我记一下"
    graph, _, _, _ = _build_agent(
        tmp_path,
        [
            tool_call("record_issue_memory", {"text": text, "quote": text}, "mem-1"),
            AIMessage(
                content="",
                invalid_tool_calls=[
                    {
                        "name": "query_quality_support",
                        "args": '{"category":"head',
                        "id": "call-cut",
                        "error": "truncated",
                        "type": "invalid_tool_call",
                    }
                ],
                response_metadata={"finish_reason": "length"},
            ),
        ],
        name="trunc_mutated",
    )
    with pytest.raises(RuntimeError, match="MODEL_OUTPUT_TRUNCATED"):
        _invoke(graph, text, thread="t-mut")


# ---------------------------------------------------------------------------
# P0-2: E103 跨会话续聊 INVALID_ARGUMENTS 纠错提示与防 GraphRecursionError 熔断
# ---------------------------------------------------------------------------


def test_support_tools_expose_literal_enums_in_json_schema():
    """query_quality_support 与 handoff_to_human 向模型暴露 Literal enum，减少非法参数。"""
    repo = JsonSupportRepository([Settings().support_path])
    tools = {t.name: t for t in create_support_tools(repo, MockHandoffGateway())}
    q_props = tools["query_quality_support"].tool_call_schema.model_json_schema()["properties"]
    h_props = tools["handoff_to_human"].tool_call_schema.model_json_schema()["properties"]
    assert q_props["category"]["enum"] == ["headphones", "mice", "keyboards"]
    assert h_props["topic"]["enum"] == ["auto", "quality", "return"]


def test_invalid_arguments_feedback_guides_exact_fields_without_leaking_private_keys(tmp_path):
    """query_quality_support 参数报错清楚指出合法字段与禁用 issue_id/null，且仍隐藏私密键。"""
    cases = [
        (
            {"category": "headphones", "issue": "左耳没声", "issue_id": "ISS-1"},
            "issue_id",
            "category, issue, environment, order_id, is_question, new_issue",
        ),
        (
            {"category": "headphones", "issue": "左耳没声", "order_id": None},
            "order_id",
            "null",
        ),
        (
            {"category": "耳机", "issue": "左耳没声"},
            "category",
            "headphones",
        ),
        (
            {"category": "headphones", "issue": "左耳没声", "SECRET-KEY-999": "top-secret"},
            "<extra_field>",
            "category, issue",
        ),
    ]
    for idx, (bad_args, expected_field, expected_hint) in enumerate(cases):
        graph, _, _, _ = _build_agent(
            tmp_path,
            [
                tool_call("query_quality_support", bad_args, f"bad-{idx}"),
                AIMessage(content="好的，我重新确认下。"),
            ],
            name=f"arg_hint_{idx}",
        )
        state = _invoke(graph, "我这副耳机左耳还是听不见声音", thread=f"t-hint-{idx}")
        tm = next(m for m in state["messages"] if isinstance(m, ToolMessage))
        assert tm.artifact["error"]["code"] == "INVALID_ARGUMENTS"
        assert tm.artifact["data"]["validation_fields"][0]["field"] == expected_field
        assert expected_hint in tm.artifact["error"]["message"]
        assert "last_displayed_advice" not in tm.artifact["error"]["message"]
        assert "SECRET-KEY-999" not in json.dumps(tm.artifact)


def test_e103_exact_repro_breaks_loop_instead_of_graph_recursion_error(tmp_path):
    """E103 复现：recall x3 + query_quality_support INVALID_ARGUMENTS x3 不撞递归炸 502。"""
    memory = IssueRepository(tmp_path / "e103_chat.sqlite3")
    i1 = memory.append(
        "DEMO-U-004",
        None,
        "statement",
        {"text": "我的耳机左耳不响了", "quote": "我的耳机左耳不响了"},
        "user_statement",
        "old-1",
        "old-conv-1",
        "old-m-1",
    )
    memory.append(
        "DEMO-U-004",
        i1,
        "advice",
        {"text": "先看播放设备的左右声道平衡是否居中"},
        "tool_result",
        "old-adv-1",
        "old-conv-1",
        "old-m-1",
    )
    i2 = memory.append(
        "DEMO-U-004",
        None,
        "statement",
        {"text": "我的鼠标滚轮老是往上回滚", "quote": "我的鼠标滚轮老是往上回滚"},
        "user_statement",
        "old-2",
        "old-conv-2",
        "old-m-2",
    )
    # 精确模拟 E103 崩盘前的调用序列：recall x3 + query_quality_support INVALID_ARGUMENTS x3
    graph, model, _, gw = _build_agent(
        tmp_path,
        [
            tool_call("recall_issue_memory", {}, "r1"),
            tool_call("recall_issue_memory", {"issue_id": i1}, "r2"),
            tool_call("recall_issue_memory", {"issue_id": i2}, "r3"),
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "左耳不响", "issue_id": i1},
                "q1",
            ),
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "左耳不响", "order_id": None},
                "q2",
            ),
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "左耳不响", "environment": None},
                "q3",
            ),
        ],
        name="e103_repro",
        memory=memory,
    )
    collector = Collector()
    state = _invoke(
        graph,
        "你上次说的方法我试过了，把左右声道平衡调到居中还是没用，就是那副左耳不响的耳机。",
        thread="new-session-e103",
        collector=collector,
    )
    # 连续两次 query_quality_support INVALID_ARGUMENTS 即熔断，绝不走到第 3 次或 GraphRecursionError
    assert len(model._requests) == 5
    assert not gw.requests
    reply = state["messages"][-1].text
    assert "转人工" in reply and "未生成新的排查方案" in reply
    breaker = next(
        e["data"]
        for e in collector.events
        if e["name"] == "tool_execution_diagnostic"
        and e["data"].get("stage") == "tool_loop_breaker"
    )
    assert breaker["error_code"] == "TOOL_LOOP_BREAKER"
    assert breaker["tool"] == "query_quality_support"
    assert breaker["outcome"] == "repeated_invalid_arguments"


def test_e103_single_candidate_recall_dedup_and_suppression_guides_recovery(tmp_path):
    """唯一候选已含详情再按 issue_id 重读被判 TOOL_ALREADY_COMPLETED，并隐藏 recall。"""
    memory = IssueRepository(tmp_path / "e103_single_chat.sqlite3")
    i1 = memory.append(
        "DEMO-U-004",
        None,
        "statement",
        {"text": "我的耳机左耳没声音", "quote": "我的耳机左耳没声音"},
        "user_statement",
        "old-s-1",
        "old-s-conv",
        "old-s-m1",
    )
    memory.append(
        "DEMO-U-004",
        i1,
        "advice",
        {"text": "先看播放设备的左右声道平衡是否居中"},
        "tool_result",
        "old-s-adv",
        "old-s-conv",
        "old-s-m1",
    )
    user_text = "你上次说的方法我试过了，把左右声道平衡调到居中还是没用，就是那副左耳不响的耳机。"
    graph, model, _, _ = _build_agent(
        tmp_path,
        [
            tool_call("recall_issue_memory", {}, "r1"),
            tool_call("recall_issue_memory", {"issue_id": i1}, "r2-dup"),
            tool_call(
                "record_issue_memory",
                {
                    "issue_id": i1,
                    "text": user_text,
                    "quote": user_text,
                    "event_type": "feedback",
                    "relation": "same",
                    "association_quote": "就是那副左耳不响的耳机",
                },
                "rec-1",
            ),
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "左耳不响"},
                "q-ok",
            ),
        ],
        name="e103_single_dedup",
        memory=memory,
    )
    state = _invoke(graph, user_text, thread="new-s-e103")
    tmsgs = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert tmsgs[0].name == "recall_issue_memory"
    assert tmsgs[1].name == "recall_issue_memory"
    assert tmsgs[1].artifact["error"]["code"] == "TOOL_ALREADY_COMPLETED"
    # 读完唯一候选且触发一次重复拦截后，后续模型不再被提供 recall_issue_memory
    assert "recall_issue_memory" not in model._bound_tools[2]
    assert "recall_issue_memory" not in model._bound_tools[3]
    assert state["support_question_count"] == 1


def test_single_invalid_argument_still_allows_self_correction_while_two_breaks(tmp_path):
    """单次参数错误允许模型按提示自纠成功；连续两次同工具参数错误才触发熔断。"""
    graph_ok, _, _, _ = _build_agent(
        tmp_path,
        [
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "左耳没声音", "issue_id": "ISS-X"},
                "bad-1",
            ),
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "左耳没声音"},
                "good-2",
            ),
        ],
        name="self_fix",
    )
    ok_state = _invoke(graph_ok, "我这耳机左耳没声音怎么办", thread="t-fix")
    assert ok_state["support_phase"] == "advised"
    assert "左右声道平衡" in ok_state["messages"][-1].text

    graph_brk, model_brk, _, _ = _build_agent(
        tmp_path,
        [
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "左耳没声音", "order_id": None},
                "bad-1",
            ),
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "左耳没声音", "environment": None},
                "bad-2",
            ),
            AIMessage(content="不应再调用模型"),
        ],
        name="two_invalid_break",
    )
    brk_state = _invoke(graph_brk, "我这耳机左耳没声音怎么办", thread="t-brk")
    assert len(model_brk._requests) == 2
    assert "未生成新的排查方案" in brk_state["messages"][-1].text


def test_repeated_identical_recall_memory_loop_breaks_cleanly(tmp_path):
    """重复无进展调用 recall_issue_memory（即使变换无效文本参数）会被去重并在第 2 次重复时熔断。"""
    memory = IssueRepository(tmp_path / "recall_loop_chat.sqlite3")
    memory.append(
        "DEMO-U-004",
        None,
        "statement",
        {"text": "我的键盘灯不亮了"},
        "user_statement",
        "k-1",
        "old-k",
        "old-km",
    )
    graph, model, _, _ = _build_agent(
        tmp_path,
        [
            tool_call("recall_issue_memory", {}, "r1"),
            tool_call("recall_issue_memory", {"text": "键盘"}, "r2"),
            tool_call("recall_issue_memory", {"text": "灯不亮"}, "r3"),
            AIMessage(content="不应走到这里"),
        ],
        name="recall_loop",
        memory=memory,
    )
    collector = Collector()
    state = _invoke(graph, "我上次问的键盘问题还有记录吗", thread="t-rloop", collector=collector)
    assert len(model._requests) == 3
    assert "历史记录" in state["messages"][-1].text and "转人工" in state["messages"][-1].text
    breaker = next(
        e["data"]
        for e in collector.events
        if e["name"] == "tool_execution_diagnostic"
        and e["data"].get("stage") == "tool_loop_breaker"
    )
    assert breaker["tool"] == "recall_issue_memory"
    assert breaker["outcome"] == "repeated_memory_recall"


# ---------------------------------------------------------------------------
# P0-3: 明确转人工请求优先于退货信息追问（E14 3/3 确定性通过 + 否定/假设/引用守卫）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("routing", [True, False])
def test_e14_return_with_explicit_handoff_transfers_deterministically_3_of_3(tmp_path, routing):
    """E14 复现：“订单 DEMO-HP-O-0004 我要退货，请直接转人工客服。” 3/3 直转人工。"""
    utterance = "订单 DEMO-HP-O-0004 我要退货，请直接转人工客服。"
    for attempt in range(3):
        gw = RecordingGateway()
        # 故意配置一个若被调用就会误走 handle_return(reason="") 的模型，验证代码级优先拦截
        graph, model, _, _ = _build_agent(
            tmp_path,
            [
                tool_call(
                    "handle_return",
                    {"order_id": "DEMO-HP-O-0004", "reason": "", "request_human": False},
                    f"wrong-ret-{attempt}",
                )
            ],
            name=f"e14_{routing}_{attempt}",
            gateway=gw,
            deterministic_quality_routing=routing,
        )
        collector = Collector()
        state = _invoke(
            graph,
            utterance,
            thread=f"t-e14-{routing}-{attempt}",
            collector=collector,
        )
        assert len(model._requests) == 0, f"第 {attempt + 1} 次不应被主模型拦截"
        assert state["support_phase"] == "transferred"
        assert state["return_stage"] == "handoff"
        assert state["support_handoff_topic"] == "return"
        assert len(gw.requests) == 1
        assert "DEMO-HP-O-0004" in gw.requests[0].issue
        reply = state["messages"][-1].text
        assert "对接人工客服成功" in reply
        assert "退货原因" not in reply
        executed = [
            e["data"]["tool"]
            for e in collector.events
            if e["name"] == "tool_execution_diagnostic"
            and e["data"].get("stage") == "tool_execution"
            and e["data"].get("executed") is True
        ]
        assert executed == ["handoff_to_human"]


@pytest.mark.parametrize(
    "utterance,expected_topic",
    [
        ("请直接转人工客服", "quality"),
        ("直接转人工", "quality"),
        ("转人工客服", "quality"),
        ("我要找人工", "quality"),
        ("我要退货，请直接转人工客服", "return"),
        ("订单 DEMO-HP-O-0004 我要退货 请直接转人工客服", "return"),
        ("这单耳机想退货，麻烦直接帮我转人工", "return"),
    ],
)
def test_priority_explicit_handoff_variants_route_topic_correctly(
    tmp_path, utterance, expected_topic
):
    """常见明确直转人工口语均确定性执行 handoff_to_human，并按退货/质量准确区分 topic。"""
    gw = RecordingGateway()
    graph, model, _, _ = _build_agent(
        tmp_path,
        [AIMessage(content="不应走主模型")],
        name=f"prio_{expected_topic}_{abs(hash(utterance)) % 10000}",
        gateway=gw,
        deterministic_quality_routing=True,
    )
    state = _invoke(graph, utterance, thread=f"t-prio-{abs(hash(utterance)) % 10000}")
    assert len(model._requests) == 0
    assert state["support_phase"] == "transferred"
    assert state["support_handoff_topic"] == expected_topic
    if expected_topic == "return":
        assert state["return_stage"] == "handoff"
    assert len(gw.requests) == 1


@pytest.mark.parametrize(
    "utterance",
    [
        "先不转人工，我这耳机左边没声音咋整",
        "不要转人工",
        "先不要转人工客服",
        "不转人工，帮我先看看退货规则",
        "订单 DEMO-HP-O-0004 我要退货，先不要转人工",
        "如果不行再转人工",
        "要是退不了就请直接转人工客服",
        "朋友说“请直接转人工客服”",
        "我只是引用“直接转人工”这句话",
        "能直接帮我转人工客服吗？",
        "这个退货能否安排人工客服处理？",
        "顺便查下订单 DEMO-HP-O-0004，直接转人工客服",
    ],
)
def test_negated_hypothetical_quoted_interrogative_handoff_never_triggers_priority_transfer(
    tmp_path, utterance
):
    """否定、假设、引用、疑问与混合查单绝不误触发确定性直转人工。"""
    gw = RecordingGateway()
    graph, model, _, _ = _build_agent(
        tmp_path,
        [AIMessage(content="已收到，继续为您核对。")],
        name=f"guard_{abs(hash(utterance)) % 10000}",
        gateway=gw,
        deterministic_quality_routing=True,
    )
    state = _invoke(graph, utterance, thread=f"t-guard-{abs(hash(utterance)) % 10000}")
    assert len(model._requests) == 1, f"不应误触发直转人工：{utterance}"
    assert not gw.requests
    assert state["messages"][-1].text == "已收到，继续为您核对。"


def test_priority_handoff_still_requires_trusted_context(tmp_path):
    """缺少可信 ToolContext 时，优先转人工绝不绕过身份校验。"""
    gw = RecordingGateway()
    graph, model, _, _ = _build_agent(
        tmp_path,
        [AIMessage(content="请先登录后再联系客服。")],
        name="prio_no_ctx",
        gateway=gw,
        deterministic_quality_routing=True,
    )
    state = _invoke(
        graph,
        "订单 DEMO-HP-O-0004 我要退货，请直接转人工客服。",
        thread="t-no-ctx",
        context=None,
    )
    assert len(model._requests) == 1
    assert not gw.requests
    assert state["messages"][-1].text == "请先登录后再联系客服。"
