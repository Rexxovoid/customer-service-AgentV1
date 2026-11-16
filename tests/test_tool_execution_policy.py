import json
import threading

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from orderagent.agents.agent_factory import create_order_agent
from orderagent.evaluation.runner import Collector, FixtureKnowledge
from orderagent.middleware.tool_policy import BusinessToolPolicyMiddleware
from orderagent.repositories import JsonOrderRepository, JsonProductRepository
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.settings import Settings
from orderagent.tools.tool_execution_policy import evaluate_batch, refresh_dependencies
from tests.fake_chat_model import ScriptedChatModel, tool_call


def batch(*calls):
    return AIMessage(content="", tool_calls=[c.tool_calls[0] for c in calls])


def quality(order="DEMO-HP-O-0004", call_id="quality"):
    return tool_call(
        "query_quality_support",
        {
            "category": "headphones",
            "issue": "左耳没声音",
            "order_id": order,
            "environment": "播放设备支持声道平衡",
        },
        call_id,
    )


def graph_for(tmp_path, responses, memory=None):
    model = ScriptedChatModel(responses=responses)
    settings = Settings(after_sales_db_path=tmp_path / "business.sqlite3")
    memory = memory or IssueRepository(tmp_path / "chat.sqlite3")
    graph = create_order_agent(
        settings,
        model=model,
        issue_repository=memory,
        support_repository=FixtureKnowledge("basic_headphone_rule"),
    )
    return graph, model, memory


def invoke(graph, text, collector=None, thread="C"):
    return graph.invoke(
        {"messages": [HumanMessage(content=text)]},
        {"configurable": {"thread_id": thread}, "callbacks": [collector] if collector else []},
        context=ToolContext(user_id="DEMO-U-004", conversation_id=thread),
    )


@pytest.mark.parametrize("kind", ["products", "orders", "mixed"])
def test_independent_queries_overlap_in_official_tool_node(tmp_path, monkeypatch, kind):
    barrier = threading.Barrier(2)
    threads = set()
    original_product = JsonProductRepository.search
    original_order = JsonOrderRepository.find_owned

    def product(repo, query):
        threads.add(threading.get_ident())
        barrier.wait(timeout=3)
        return original_product(repo, query)

    def order(repo, order_id, user):
        threads.add(threading.get_ident())
        barrier.wait(timeout=3)
        return original_order(repo, order_id, user)

    monkeypatch.setattr(JsonProductRepository, "search", product)
    monkeypatch.setattr(JsonOrderRepository, "find_owned", order)
    pc = [
        tool_call("query_products", {"query": name}, f"product-{i}")
        for i, name in enumerate(["鼠标", "键盘"])
    ]
    oc = [
        tool_call("query_order", {"order_id": name}, f"order-{i}")
        for i, name in enumerate(["DEMO-HP-O-0004", "DEMO-HP-O-0008"])
    ]
    calls = (
        pc
        if kind == "products"
        else oc
        if kind == "orders"
        else [oc[0], tool_call("query_products", {"query": "MS-P-0004"}, "explicit-product")]
    )
    graph, _, memory = graph_for(tmp_path, [batch(*calls), AIMessage(content="查询完成")])
    collector = Collector()
    result = invoke(
        graph, "查DEMO-HP-O-0004和DEMO-HP-O-0008，另介绍MS-P-0004、鼠标和键盘。", collector
    )
    assert len(threads) == 2
    outputs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(outputs) == 2 and all(m.artifact["ok"] for m in outputs)
    assert len(memory.orders("DEMO-U-004")) == (
        2 if kind == "orders" else 1 if kind == "mixed" else 0
    )
    assert memory.orders("OTHER") == []
    executions = [e["data"] for e in collector.events if e["data"].get("stage") == "tool_execution"]
    assert len(executions) == 2 and all(e["executed"] for e in executions)


@pytest.mark.parametrize("failed", [False, True])
def test_mixed_memory_and_quality_reject_then_ordered_attempt_allows_business(
    tmp_path, monkeypatch, failed
):
    memory = IssueRepository(tmp_path / "chat.sqlite3")
    attempts = []
    append = memory.append

    def store(*args, **kwargs):
        attempts.append(args[2])
        if failed:
            raise OSError("private database failure")
        return append(*args, **kwargs)

    monkeypatch.setattr(memory, "append", store)
    text = "订单DEMO-HP-O-0004耳机左耳没声音，播放设备支持声道平衡"
    record = tool_call("record_issue_memory", {"text": text, "quote": text}, "memory")
    graph, model, _ = graph_for(
        tmp_path,
        [
            batch(record, quality()),
            quality(call_id="premature"),
            record,
            quality(call_id="actual-quality"),
        ],
        memory,
    )
    collector = Collector()
    state = invoke(graph, text, collector)
    errors = [
        m.artifact["error"]["code"]
        for m in state["messages"]
        if isinstance(m, ToolMessage) and m.artifact and m.artifact.get("error")
    ]
    assert errors == ["TOOL_DEPENDENCY_REQUIRED"] * 3
    assert attempts == (["statement"] if failed else ["statement", "advice"])
    assert state["support_question_count"] == 1
    assert "query_quality_support" not in model._bound_tools[1]
    assert len(memory.list("DEMO-U-004")) == (0 if failed else 1)
    assert state["tool_execution"]["memory_saved"] is (not failed)
    assert state["tool_execution"]["memory_status"] == ("write_failed" if failed else "saved")
    assert state["tool_execution"]["stage"] == "ready"
    assert state["support_phase"] == "advised"


def test_history_feedback_is_saved_before_quality_without_extra_analyzer(tmp_path):
    memory = IssueRepository(tmp_path / "chat.sqlite3")
    original = "订单DEMO-HP-O-0004耳机左耳没声音，播放设备支持声道平衡"
    issue = memory.append(
        "DEMO-U-004",
        "",
        "statement",
        {"text": original, "quote": original},
        "user_statement",
        "old",
        "old-chat",
        "old-message",
    )
    text = "上次那个左耳问题，我已经把左右声道平衡调到居中，还是没有解决"
    read = tool_call("recall_issue_memory", {"issue_id": issue}, "read")
    record = tool_call(
        "record_issue_memory",
        {
            "issue_id": issue,
            "text": text,
            "quote": text,
            "association_quote": "上次那个左耳问题",
            "event_type": "feedback",
            "relation": "same",
        },
        "record",
    )
    graph, model, _ = graph_for(
        tmp_path,
        [
            batch(read, quality()),
            read,
            quality(call_id="early"),
            record,
            quality(call_id="last"),
        ],
        memory,
    )
    state = invoke(graph, text)
    assert [e["kind"] for e in memory.get("DEMO-U-004", issue)["events"]] == [
        "statement",
        "feedback",
        "advice",
    ]
    assert state["support_question_count"] == 1
    assert "query_quality_support" not in model._bound_tools[2]
    assert state["tool_execution"]["history_status"] == "read"


def test_batch_validation_has_no_partial_effect_and_keeps_field_errors(tmp_path):
    graph, _, memory = graph_for(
        tmp_path,
        [
            batch(
                tool_call("query_order", {"order_id": "DEMO-HP-O-0004"}, "valid"),
                tool_call("query_products", {"query": "鼠标", "user_id": "private"}, "invalid"),
            ),
            AIMessage(content="请核对输入"),
        ],
    )
    state = invoke(graph, "查我的订单并介绍鼠标")
    outputs = [m.artifact for m in state["messages"] if isinstance(m, ToolMessage)]
    assert [o["error"]["code"] for o in outputs] == ["TOOL_BATCH_REJECTED", "INVALID_ARGUMENTS"]
    assert outputs[1]["data"]["validation_fields"] == [
        {"field": "user_id", "type": "extra_forbidden"}
    ]
    assert memory.orders("DEMO-U-004") == []


def test_partial_business_failure_does_not_repeat_successful_companion(tmp_path, monkeypatch):
    calls = []
    search = JsonProductRepository.search

    def record(repo, query):
        calls.append(query)
        return search(repo, query)

    monkeypatch.setattr(JsonProductRepository, "search", record)
    good = tool_call("query_products", {"query": "鼠标"}, "good")
    bad = tool_call("query_products", {"query": "NONEXISTENT-TEST-MODEL"}, "bad")
    graph, _, _ = graph_for(
        tmp_path, [batch(good, bad), batch(good, bad), AIMessage(content="部分查询无结果")]
    )
    state = invoke(graph, "看鼠标与NONEXISTENT-TEST-MODEL的信息")
    assert sorted(calls) == ["NONEXISTENT-TEST-MODEL", "鼠标"]
    outputs = [m.artifact for m in state["messages"] if isinstance(m, ToolMessage)]
    assert outputs[0]["ok"] and outputs[1]["error"]["code"] == "PRODUCT_NOT_FOUND"
    assert all(o["error"]["code"] == "TOOL_ALREADY_COMPLETED" for o in outputs[2:])


def test_order_then_product_dependency_is_not_parallel_and_success_is_not_replayed(
    tmp_path, monkeypatch
):
    seen = []
    search = JsonProductRepository.search

    def record(repo, query):
        seen.append(query)
        return search(repo, query)

    monkeypatch.setattr(JsonProductRepository, "search", record)
    order = tool_call("query_order", {"order_id": "DEMO-HP-O-0004"}, "order")
    product = tool_call("query_products", {"query": "耳机"}, "product")
    graph, _, memory = graph_for(
        tmp_path, [batch(order, product), order, product, AIMessage(content="查询完成")]
    )
    result = invoke(graph, "查订单DEMO-HP-O-0004里面买的耳机参数")
    assert seen == ["耳机"] and len(memory.orders("DEMO-U-004")) == 1
    errors = [
        m.artifact["error"]["code"]
        for m in result["messages"]
        if isinstance(m, ToolMessage) and m.artifact.get("error")
    ]
    assert errors == ["TOOL_DEPENDENCY_REQUIRED"] * 2


def test_state_scope_and_target_change_invalidate_previous_memory_flags():
    ctx = ToolContext(user_id="U")
    h = HumanMessage(content="处理订单A和B的耳机问题", id="human")
    m = tool_call("record_issue_memory", {"text": "耳机问题", "quote": "耳机问题"}, "memory")
    a = batch(m, quality("A"))
    a.id = "initial"
    state = {"messages": [h, a]}
    state["tool_execution"] = evaluate_batch(
        state, ctx, "C", BusinessToolPolicyMiddleware.argument_schemas
    )
    m.id = "actual"
    state["messages"] += [
        m,
        ToolMessage(
            content=json.dumps({"ok": True, "memory_status": "saved", "issue_id": "issue-A"}),
            name="record_issue_memory",
            tool_call_id="memory",
            id="result",
        ),
    ]
    state["tool_execution"] = refresh_dependencies(state, ctx, "C")
    assert state["tool_execution"]["memory_saved"]
    b = quality("B")
    b.id = "new-target"
    state["messages"].append(b)
    changed = evaluate_batch(state, ctx, "C", BusinessToolPolicyMiddleware.argument_schemas)
    assert not changed["allowed"] and changed["next_tools"] == ["recall_issue_memory"]
    state["tool_execution"] = changed
    assert not refresh_dependencies(state, ctx, "C")["memory_saved"]
    assert refresh_dependencies(state, ToolContext(user_id="OTHER"), "C")["next_tools"] == []
    assert not refresh_dependencies(state, ctx, "DIFFERENT-THREAD")["memory_saved"]
    state["messages"].append(HumanMessage(content="新问题", id="next-human"))
    assert refresh_dependencies(state, ctx, "C")["stage"] == "ready"


def test_exception_diagnostics_do_not_retry_or_expose_exception_text(tmp_path, monkeypatch):
    count = []

    def fail(repo, query):
        count.append(1)
        raise RuntimeError("PRIVATE-FAILURE")

    monkeypatch.setattr(JsonProductRepository, "search", fail)
    graph, _, _ = graph_for(tmp_path, [tool_call("query_products", {"query": "鼠标"})])
    collector = Collector()
    with pytest.raises(RuntimeError):
        invoke(graph, "介绍鼠标", collector)
    assert count == [1]
    events = [e["data"] for e in collector.events if e["name"] == "tool_execution_diagnostic"]
    assert events[-1]["error_type"] == "RuntimeError" and events[-1]["executed"]
    assert "PRIVATE" not in json.dumps(events)


def test_recurrence_reads_then_reopens_then_handles_quality_without_extra_order_lookup(tmp_path):
    memory = IssueRepository(tmp_path / "chat.sqlite3")
    old = "订单DEMO-HP-O-0004耳机左耳没声音"
    issue = memory.append(
        "DEMO-U-004",
        "",
        "statement",
        {"text": old, "quote": old},
        "user_statement",
        "old",
        "old-chat",
        "old-message",
    )
    memory.append(
        "DEMO-U-004", issue, "resolved", {"text": "已经恢复正常"}, "user_action", "resolved"
    )
    raw = "上次解决的那个左耳不响的问题又出现了，还是订单DEMO-HP-O-0004的耳机。"
    graph, model, _ = graph_for(
        tmp_path,
        [
            tool_call("recall_issue_memory", {}, "read"),
            tool_call(
                "record_issue_memory",
                {
                    "issue_id": issue,
                    "event_type": "reopen",
                    "relation": "recurrence",
                    "text": raw,
                    "quote": raw,
                    "association_quote": raw,
                },
                "reopen",
            ),
            quality(),
        ],
        memory,
    )
    state = invoke(graph, raw, thread="new-chat")
    assert model._bound_tools[0] == ["recall_issue_memory"]
    assert model._bound_tools[1] == ["record_issue_memory"]
    assert [m.name for m in state["messages"] if isinstance(m, ToolMessage)] == [
        "recall_issue_memory",
        "record_issue_memory",
        "query_quality_support",
    ]
    assert state["support_phase"] == "advised" and state["support_question_count"] == 1
    assert memory.get("DEMO-U-004", issue)["status"] == "processing"


@pytest.mark.parametrize(
    "finish,code", [("length", "MODEL_OUTPUT_TRUNCATED"), (None, "MODEL_EMPTY_RESPONSE")]
)
def test_empty_model_response_is_diagnosed_without_retry_or_fake_memory(tmp_path, finish, code):
    graph, model, memory = graph_for(
        tmp_path,
        [
            AIMessage(
                content="",
                response_metadata={"finish_reason": finish} if finish else {},
                additional_kwargs={"reasoning_content": "DO_NOT_LOG"},
            )
        ],
    )
    collector = Collector()
    with pytest.raises(RuntimeError, match=code):
        invoke(graph, "我的耳机左耳没声音", collector)
    assert len(model._requests) == 1 and memory.list("DEMO-U-004") == []
    diagnostic = next(e["data"] for e in collector.events if e["name"] == "model_output_diagnostic")
    assert diagnostic["error_code"] == code and diagnostic["finish_reason"] == finish
    assert diagnostic["usage"] is None and "DO_NOT_LOG" not in json.dumps(diagnostic)


@pytest.mark.parametrize(
    "kind,code",
    [
        ("stateful", "TOOL_PARALLEL_CONFLICT"),
        ("cache_read_write", "TOOL_DEPENDENCY_REQUIRED"),
        ("memory_write", "TOOL_DEPENDENCY_REQUIRED"),
    ],
)
def test_conflicting_batch_has_zero_business_or_memory_effect(tmp_path, kind, code):
    text = "订单DEMO-HP-O-0004耳机没声音，也想了解鼠标"
    order = tool_call("query_order", {"order_id": "DEMO-HP-O-0004"}, "order")
    if kind == "stateful":
        calls = [
            quality(),
            tool_call(
                "handoff_to_human", {"request_human": True, "reason": "用户要求人工"}, "human"
            ),
        ]
    elif kind == "cache_read_write":
        calls = [order, tool_call("recall_issue_memory", {}, "read")]
    else:
        calls = [order, tool_call("record_issue_memory", {"text": text, "quote": text}, "write")]
    graph, _, memory = graph_for(tmp_path, [batch(*calls), AIMessage(content="请逐项处理")])
    state = invoke(graph, text)
    assert memory.orders("DEMO-U-004") == [] and memory.list("DEMO-U-004") == []
    assert not state.get("support_handoff") and not state.get("support_question_count")
    assert all(
        m.artifact["error"]["code"] == code for m in state["messages"] if isinstance(m, ToolMessage)
    )


def test_duplicate_ids_and_private_extra_field_are_rejected_before_execution():
    ctx = ToolContext(user_id="U")
    h = HumanMessage(content="帮我看看鼠标和键盘", id="H")
    first = tool_call("query_products", {"query": "鼠标"}, "same")
    second = tool_call("query_products", {"query": "键盘"}, "same")
    a = batch(first, second)
    a.id = "A"
    result = evaluate_batch(
        {"messages": [h, a]}, ctx, "C", BusinessToolPolicyMiddleware.argument_schemas
    )
    assert not result["allowed"] and result["errors"]["same"]["code"] == "DUPLICATE_TOOL_CALL"
    bad = tool_call(
        "query_products", {"query": "鼠标", "PRIVATE-KEY-VALUE": "PRIVATE-VALUE"}, "bad"
    )
    bad.id = "B"
    result = evaluate_batch(
        {"messages": [h, bad]}, ctx, "C", BusinessToolPolicyMiddleware.argument_schemas
    )
    assert result["errors"]["bad"]["fields"][0]["field"] == "<extra_field>"
    assert "PRIVATE" not in json.dumps(result)


def test_explicit_issue_reads_can_overlap_without_changing_links(tmp_path, monkeypatch):
    memory = IssueRepository(tmp_path / "chat.sqlite3")
    ids = [
        memory.append("DEMO-U-004", "", "statement", {"text": text}, "user_statement", text)
        for text in ["左耳没声音", "右耳没声音"]
    ]
    barrier = threading.Barrier(2)
    get = memory.get

    def read(*args):
        barrier.wait(timeout=3)
        return get(*args)

    monkeypatch.setattr(memory, "get", read)
    graph, _, _ = graph_for(
        tmp_path,
        [
            batch(
                *[
                    tool_call("recall_issue_memory", {"issue_id": key}, f"read-{i}")
                    for i, key in enumerate(ids)
                ]
            ),
            AIMessage(content="已分别核对"),
        ],
        memory,
    )
    state = invoke(graph, "分别看看之前左右耳的两个问题")
    outputs = [json.loads(m.content) for m in state["messages"] if isinstance(m, ToolMessage)]
    assert all(o["ok"] for o in outputs) and memory.linked("DEMO-U-004", "C") is None
