import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import ValidationError

from orderagent.agents.agent_factory import create_order_agent
from orderagent.integrations.handoff import HandoffResponse, MockHandoffGateway
from orderagent.repositories.order_repository import DataLoadError
from orderagent.repositories.support_repository import JsonSupportRepository
from orderagent.schemas.order_schema import OrderQuery, ToolContext
from orderagent.schemas.support_schema import HandoffQuery, SupportQuery
from orderagent.settings import ConfigurationError, Settings
from orderagent.tools.support_tools import create_support_tools
from tests.fake_chat_model import ScriptedChatModel, tool_call


class RecordingGateway:
    def __init__(self, *, fail=False, raises=False):
        self.requests = []
        self.fail = fail
        self.raises = raises

    def transfer(self, request):
        self.requests.append(request)
        if self.raises:
            raise RuntimeError("private-platform-key")
        return HandoffResponse(
            request_id=request.request_id,
            status="error" if self.fail else "connected",
            simulated=True,
            agent_id=None if self.fail else "001",
        )


@pytest.fixture
def repository():
    settings = Settings()
    return JsonSupportRepository([settings.support_path])


def ask(graph, text, thread="quality", *, context=ToolContext(user_id="DEMO-U-001")):
    return graph.invoke(
        {"messages": [{"role": "user", "content": text}]},
        config={"configurable": {"thread_id": thread}},
        context=context,
    )


def quality_call(issue="左耳没有声音", **kwargs):
    return tool_call("query_quality_support", {"category": "headphones", "issue": issue, **kwargs})


def test_quality_advice_is_source_based_and_program_rendered(
    build_agent,
):
    graph, model = build_agent([quality_call(), AIMessage(content="不应调用的第二套排查方案")])
    state = ask(graph, "我的耳机左耳没有声音了")
    assert state["support_phase"] == "advised"
    assert state["support_advice"]["id"] == "DEMO-HP-K-0001"
    assert "左右声道平衡" in state["messages"][-1].text
    assert "知识依据" not in state["messages"][-1].text
    assert "DEMO-HP-K-0001" not in state["messages"][-1].text
    assert len(model._requests) == 1
    message = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert message.artifact["data"]["action"] == "advice"
    assert message.artifact["data"]["source"]
    assert "reference_text" not in message.content


@pytest.mark.parametrize("feedback", ["没有解决", "还是没声音", "试了没用", "方案无效"])
def test_unsuccessful_feedback_continues_quality_and_counts(build_agent, feedback):
    gateway = RecordingGateway()
    graph, model = build_agent([quality_call()], gateway=gateway)
    ask(graph, "我的耳机左耳没有声音了")
    state = ask(graph, feedback)
    assert state["support_phase"] == "awaiting_information"
    assert state["support_question_count"] == 2
    assert state["support_advice"]["answer"] not in state["messages"][-1].text
    assert len(model._requests) == 2
    assert not gateway.requests


def test_unrecognized_feedback_can_be_routed_by_model_to_handoff(
    build_agent,
):
    gateway = RecordingGateway()
    graph, model = build_agent(
        [
            quality_call(),
            tool_call(
                "handoff_to_human", {"reason": "用户明确需要人工", "request_human": True}, "h-2"
            ),
        ],
        gateway=gateway,
    )
    ask(graph, "耳机左耳没有声音")
    state = ask(graph, "照着做完了，故障依旧")
    assert state["support_phase"] == "transferred"
    assert len(model._requests) == 2
    assert len(gateway.requests) == 1


@pytest.mark.parametrize(
    "scenario,phase,expected",
    [
        ("success", "transferred", "对接人工客服成功，由工号001"),
        ("error", "transfer_failed", "转人工错误"),
    ],
)
def test_no_knowledge_uses_configured_mock(build_agent, scenario, phase, expected):
    graph, model = build_agent([quality_call("不明故障XYZ")], mock_handoff_scenario=scenario)
    state = ask(graph, "耳机不明故障XYZ")
    assert state["support_phase"] == phase
    assert expected in state["messages"][-1].text
    assert "模拟客服" in state["messages"][-1].text
    assert not state.get("support_advice")
    assert len(model._requests) == 1


@pytest.mark.parametrize("fail,raises", [(True, False), (False, True)])
def test_failure_never_claims_success_or_retries(build_agent, fail, raises):
    gateway = RecordingGateway(fail=fail, raises=raises)
    graph, model = build_agent([quality_call()], gateway=gateway)
    ask(graph, "耳机左耳没有声音")
    state = ask(graph, "转人工")
    assert state["support_phase"] == "transfer_failed"
    assert "转人工错误" in state["messages"][-1].text
    assert "成功" not in state["messages"][-1].text
    assert "private-platform-key" not in str(state)
    again = ask(graph, "转人工")
    assert again["support_handoff"] == state["support_handoff"]
    assert len(gateway.requests) == 1
    assert len(model._requests) == 1


def test_successful_handoff_is_idempotent(
    build_agent,
):
    gateway = RecordingGateway()
    graph, _ = build_agent([quality_call()], gateway=gateway)
    ask(graph, "耳机左耳没有声音")
    first = ask(graph, "转人工")
    second = ask(graph, "转人工")
    assert first["support_handoff"] == second["support_handoff"]
    assert len(gateway.requests) == 1


def test_repeated_quality_lookup_does_not_repeat_failed_solution(
    build_agent,
):
    gateway = RecordingGateway()
    graph, model = build_agent([quality_call()], gateway=gateway)
    ask(graph, "耳机左耳没有声音")
    state = ask(graph, "还有别的方法吗")
    assert state["support_phase"] == "awaiting_information"
    assert not gateway.requests
    assert state["support_advice"]["answer"] not in state["messages"][-1].text
    assert len(model._requests) == 2


def test_after_handoff_quality_tool_stays_closed(
    build_agent,
):
    gateway = RecordingGateway()
    graph, _ = build_agent([quality_call("陌生问题"), quality_call()], gateway=gateway)
    ask(graph, "耳机有陌生问题")
    state = ask(graph, "再检查左耳没有声音")
    assert state["support_phase"] == "transferred"
    assert not state.get("support_advice")
    assert len(gateway.requests) == 1


def test_not_tried_and_resolved_feedback_do_not_transfer(
    build_agent,
):
    gateway = RecordingGateway()
    graph, model = build_agent(
        [
            quality_call(),
            AIMessage(content="可以先试刚才那一次方案。"),
            AIMessage(content="好的。"),
        ],
        gateway=gateway,
    )
    ask(graph, "耳机左耳没有声音")
    pending = ask(graph, "还没用这个办法")
    assert pending["support_phase"] == "advised"
    state = ask(graph, "已经解决了")
    assert state["support_phase"] is None and state["support_question_count"] == 0
    assert not gateway.requests
    assert len(model._requests) == 2


def test_explicit_handoff_needs_no_model_and_passes_issue(
    build_agent,
):
    gateway = RecordingGateway()
    graph, model = build_agent([AIMessage(content="不应调用")], gateway=gateway)
    state = ask(graph, "转人工")
    assert state["support_phase"] == "transferred"
    assert gateway.requests[0].issue == "转人工"
    assert not model._requests


def test_missing_context_never_contacts_gateway(
    build_agent,
):
    gateway = RecordingGateway()
    graph, _ = build_agent([quality_call("无匹配")], gateway=gateway)
    state = ask(graph, "耳机无匹配问题", context=None)
    assert state["support_phase"] == "transfer_failed"
    assert "缺少可信用户" in state["messages"][-1].text
    assert not gateway.requests


def test_new_thread_and_checkpoint_deletion_reset_attempt(
    build_agent,
):
    graph, _ = build_agent([quality_call()])
    ask(graph, "耳机左耳没有声音", thread="old")
    state = ask(graph, "耳机左耳没有声音", thread="fresh")
    assert state["support_phase"] == "advised"
    graph.checkpointer.delete_thread("old")
    state = ask(graph, "耳机左耳没有声音", thread="old")
    assert state["support_phase"] == "advised"
    assert len([m for m in state["messages"] if isinstance(m, ToolMessage)]) == 1


def test_runtime_identity_and_result_cannot_be_supplied_by_model(
    build_agent,
):
    graph, _ = build_agent(
        [
            tool_call(
                "handoff_to_human", {"reason": "故障", "user_id": "other", "status": "connected"}
            ),
            AIMessage(content="参数错误。"),
        ]
    )
    state = ask(graph, "耳机坏了")
    result = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert result.artifact["error"]["code"] == "INVALID_ARGUMENTS"
    assert "support_handoff" not in state


def test_parallel_quality_calls_are_rejected(
    build_agent,
):
    first = quality_call()
    second = quality_call()
    second.tool_calls[0]["id"] = "parallel-2"
    first.tool_calls.extend(second.tool_calls)
    graph, _ = build_agent([first, AIMessage(content="请逐个处理。")])
    state = ask(graph, "耳机左耳没有声音")
    assert not state.get("support_advice")
    results = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert len(results) == 2
    assert all(m.artifact["error"]["code"] == "DUPLICATE_TOOL_CALL" for m in results)


def test_model_schemas_hide_identity_and_mock_controls(repository):
    tools = create_support_tools(repository, MockHandoffGateway())
    assert set(tools[0].tool_call_schema.model_json_schema()["properties"]) == {
        "category",
        "issue",
        "environment",
        "order_id",
        "is_question",
        "new_issue",
    }
    assert set(tools[1].tool_call_schema.model_json_schema()["properties"]) == {
        "reason",
        "topic",
        "request_human",
    }


@pytest.mark.parametrize(
    "source,expected",
    [
        ("current", None),
        ("history_list", None),
        ("history_detail", None),
        ("remembered_order", None),
        ("query_result", None),
        ("missing", "ORDER_SOURCE_REQUIRED"),
        ("foreign_history", "ORDER_SOURCE_REQUIRED"),
        ("stale", "ORDER_SOURCE_REQUIRED"),
        ("unavailable", "ORDER_SOURCE_UNAVAILABLE"),
        ("ambiguous", "ORDER_SOURCE_AMBIGUOUS"),
        ("unowned_current", "ORDER_NOT_FOUND"),
        ("unowned_history", "ORDER_NOT_FOUND"),
        ("partial_number", "ORDER_SOURCE_REQUIRED"),
        ("no_context", "CONTEXT_REQUIRED"),
    ],
)
def test_quality_order_provenance_is_revalidated_without_old_user_messages(
    tmp_path, monkeypatch, source, expected
):
    import sqlite3

    from orderagent.evaluation.runner import Collector, FixtureKnowledge
    from orderagent.repositories import JsonOrderRepository
    from orderagent.repositories.issue_repository import IssueRepository
    from orderagent.tools.order_query_tool import query_order

    settings = Settings(after_sales_db_path=tmp_path / "business.sqlite3")
    memory = IssueRepository(tmp_path / "chat.sqlite3")
    order_id = "DEMO-HP-O-0001" if source.startswith("unowned") else "DEMO-HP-O-0004"
    original = f"订单{order_id}的耳机左耳没声音"
    responses = []
    if source in {
        "history_list",
        "history_detail",
        "foreign_history",
        "stale",
        "unavailable",
        "ambiguous",
        "unowned_history",
    }:
        issue = memory.append(
            "OTHER" if source == "foreign_history" else "DEMO-U-004",
            "",
            "statement",
            {"text": original, "quote": original},
            "user_statement",
            "old-event",
            "old-conversation",
            "old-message",
        )
        if source == "ambiguous":
            memory.append(
                "DEMO-U-004",
                "",
                "statement",
                {"text": "订单DEMO-HP-O-0008右耳无声", "quote": "订单DEMO-HP-O-0008右耳无声"},
                "user_statement",
                "another-event",
                "another-conversation",
                "another-message",
            )
        args = {} if source in {"history_list", "ambiguous"} else {"issue_id": issue}
        responses.append(tool_call("recall_issue_memory", args, "read-history"))
        if source in {"stale", "unavailable"}:
            get = memory.get
            reads = []

            def changed_after_read(*args):
                reads.append(1)
                if len(reads) > 1:
                    if source == "stale":
                        raise LookupError("reference removed")
                    raise sqlite3.OperationalError("private database error")
                return get(*args)

            monkeypatch.setattr(memory, "get", changed_after_read)
    elif source == "remembered_order":
        result = query_order(
            JsonOrderRepository(settings.orders_path),
            OrderQuery(order_id=order_id),
            ToolContext(user_id="DEMO-U-004"),
        )
        assert result.ok
        memory.remember_order("DEMO-U-004", result.data, "old-query")
        responses.append(tool_call("recall_issue_memory", {}, "read-orders"))
    elif source == "query_result":
        responses.append(tool_call("query_order", {"order_id": order_id}, "query-order"))
    responses.extend(
        [
            quality_call(order_id=order_id, environment="播放设备支持声道平衡"),
            AIMessage(content="请核对订单信息。"),
        ]
    )
    model = ScriptedChatModel(responses=responses)
    graph = create_order_agent(
        settings,
        model=model,
        issue_repository=memory,
        support_repository=FixtureKnowledge("basic_headphone_rule"),
    )
    collector = Collector()
    text = (
        original
        if source in {"current", "unowned_current", "no_context"}
        else (
            "订单DEMO-HP-O-00040耳机没声音"
            if source == "partial_number"
            else "之前那个耳机问题还是没声音，订单已经核验过了。"
        )
    )
    state = graph.invoke(
        {"messages": [{"role": "user", "content": text}]},
        {"configurable": {"thread_id": "new-thread"}, "callbacks": [collector]},
        context=None
        if source == "no_context"
        else ToolContext(user_id="DEMO-U-004", conversation_id="new-conversation"),
    )
    result = next(
        m.artifact
        for m in state["messages"]
        if isinstance(m, ToolMessage) and m.name == "query_quality_support"
    )
    assert result["ok"] is (expected is None)
    if expected:
        assert result["error"]["code"] == expected
        assert not state.get("support_question_count")
    else:
        assert state["support_order_id"] == order_id
        assert state["support_phase"] == "advised"
    diagnostic = next(e["data"] for e in collector.events if e["name"] == "order_source_diagnostic")
    assert diagnostic["error_code"] == expected
    assert diagnostic["ownership_verified"] is (expected is None)
    # 历史来源测试未向新线程复制原用户消息。
    if source not in {"current", "unowned_current", "no_context", "partial_number"}:
        assert all(order_id not in m.text for m in state["messages"] if m.type == "human")


def test_environment_constraints_and_specific_case_priority(repository):
    specific = repository.find(
        SupportQuery(category="headphones", issue="左耳没有声音", environment="AirPods iPhone")
    )
    assert specific.id == "DEMO-HP-K-0002"
    assert specific.data_origin == "source_grounded_summary"
    assert (
        repository.find(SupportQuery(category="mice", issue="USB鼠标没有反应", environment="macOS"))
        is None
    )
    assert (
        repository.find(
            SupportQuery(category="mice", issue="USB鼠标没有反应", environment="Windows 11")
        ).id
        == "DEMO-MS-K-0001"
    )


@pytest.mark.parametrize(
    "category,issue",
    [
        ("mice", "无线鼠标没反应"),
        ("keyboards", "无线键盘没反应"),
        ("headphones", "右耳没声音"),
    ],
)
def test_added_cases_cover_three_categories(repository, category, issue):
    assert repository.find(SupportQuery(category=category, issue=issue)) is not None


@pytest.mark.parametrize("raw", [{}, [{"id": "bad"}], None])
def test_invalid_knowledge_fails_safely(tmp_path, raw):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(DataLoadError, match="故障知识"):
        JsonSupportRepository([path])


def test_duplicate_knowledge_is_rejected():
    path = Settings().support_path
    with pytest.raises(DataLoadError):
        JsonSupportRepository([path, path])


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"category": "other", "issue": "x"},
        {"category": "headphones", "issue": " "},
        {"category": "mice", "issue": "x", "environment": "x", "user_id": "other"},
    ],
)
def test_support_parameters_are_strict(arguments):
    with pytest.raises(ValidationError):
        SupportQuery.model_validate(arguments)
    with pytest.raises(ValidationError):
        HandoffQuery(reason=" ")


def test_mock_scenario_configuration(tmp_path, monkeypatch):
    monkeypatch.delenv("MOCK_HANDOFF_SCENARIO", raising=False)
    env = tmp_path / ".env"
    env.write_text("MOCK_HANDOFF_SCENARIO=error\n", encoding="utf-8")
    assert Settings.load(env).mock_handoff_scenario == "error"
    monkeypatch.setenv("MOCK_HANDOFF_SCENARIO", "success")
    assert Settings.load(env).mock_handoff_scenario == "success"
    monkeypatch.setenv("MOCK_HANDOFF_SCENARIO", "invalid")
    with pytest.raises(ConfigurationError):
        Settings.load(env)


@pytest.mark.parametrize(
    "bad_result",
    [
        {"status": "connected", "simulated": False},
        {"request_id": "wrong-id", "status": "connected", "simulated": False, "agent_id": "999"},
    ],
)
def test_invalid_platform_response_is_a_failure(build_agent, bad_result):
    class InvalidGateway:
        def transfer(self, request):
            return bad_result

    graph, _ = build_agent([quality_call("无适用方案")], gateway=InvalidGateway())
    state = ask(graph, "耳机无适用方案")
    assert state["support_phase"] == "transfer_failed"
    assert "转人工错误" in state["messages"][-1].text
    assert "成功" not in state["messages"][-1].text


def test_handoff_requests_are_isolated_by_user_thread(
    build_agent,
):
    gateway = RecordingGateway()
    graph, _ = build_agent([quality_call("无适用方案")], gateway=gateway)
    for user in ("DEMO-U-001", "DEMO-U-002"):
        state = ask(graph, "耳机无适用方案", thread=user, context=ToolContext(user_id=user))
        assert state["support_phase"] == "transferred"
    assert {r.user_id for r in gateway.requests} == {"DEMO-U-001", "DEMO-U-002"}
    assert len({r.request_id for r in gateway.requests}) == 2
