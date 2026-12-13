from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage

from orderagent.repositories.issue_repository import IssueRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.tools.issue_tools import create_issue_tools
from tests.test_web import web as web


def test_events_are_owned_idempotent_correctable_and_resolvable(tmp_path):
    repo = IssueRepository(tmp_path / "chat.sqlite3")
    issue = repo.append("U", "", "statement", {"text": "left button"}, "user_action", "first")
    assert (
        repo.append("U", "", "statement", {"text": "left button"}, "user_action", "first") == issue
    )
    with pytest.raises(ValueError):
        repo.append("U", issue, "statement", {"text": "different"}, "user_action", "first")
    with pytest.raises(LookupError):
        repo.get("OTHER", issue)
    with pytest.raises(ValueError):
        repo.append("U", issue, "resolved", {}, "model", "bad")
    repo.append("U", issue, "correction", {"text": "right button"}, "user_action", "fix")
    repo.append("U", issue, "resolved", {}, "user_action", "resolved")
    assert repo.get("U", issue)["status"] == "user_confirmed_resolved"
    repo.append("U", issue, "reopen", {"text": "again"}, "user_action", "again")
    assert repo.get("U", issue)["status"] == "processing"
    repo.link("U", issue, "C")
    assert IssueRepository(repo.path).linked("U", "C") == issue
    assert repo.linked("OTHER", "C") is None
    assert len(repo.get("U", issue)["events"]) == 4


def test_memory_tools_require_current_quote_and_selected_issue(tmp_path):
    repo = IssueRepository(tmp_path / "chat.sqlite3")
    read, write = create_issue_tools(repo)
    runtime = SimpleNamespace(
        context=ToolContext(user_id="U"),
        state={"messages": [HumanMessage(content="remember left button", id="M")]},
    )
    assert not write.func(runtime, text="refund complete", quote="remember left button")["ok"]
    result = write.func(runtime, text="left button", quote="remember left button")
    assert result["ok"]
    issue = result["issue_id"]
    assert not write.func(
        runtime, issue_id=issue, text="left button", quote="remember left button"
    )["ok"]
    assert read.func(runtime, issue_id=issue)["ok"]
    other = SimpleNamespace(context=ToolContext(user_id="OTHER"))
    assert not read.func(other, issue_id=issue)["ok"]


def test_automatic_write_links_without_web_selection_and_preserves_audit(tmp_path):
    repo = IssueRepository(tmp_path / "chat.sqlite3")
    _, write = create_issue_tools(repo)
    context = ToolContext(user_id="U", conversation_id="C")
    runtime = SimpleNamespace(
        context=context, state={"messages": [HumanMessage(content="左键没反应", id="A")]}
    )
    new = write.func(runtime, text="左键没反应", quote="左键没反应")
    issue = new["issue_id"]
    assert repo.linked("U", "C") == issue
    assert write.func(runtime, text="左键没反应", quote="左键没反应")["issue_id"] == issue
    runtime.state["messages"] = [HumanMessage(content="上次那个左键，换接口还不行", id="B")]
    result = write.func(
        runtime,
        issue_id=issue,
        event_type="feedback",
        relation="same",
        association_quote="上次那个左键",
        text="换接口还不行",
        quote="换接口还不行",
    )
    assert result["ok"] and repo.get("U", issue)["feedback_count"] == 1
    event = repo.get("U", issue)["events"][-1]
    assert event["payload"]["association_quote"] == "上次那个左键"
    assert event["message_id"] == "B" and event["conversation_id"] == "C"
    assert context.issue_id is None  # No web preselection was required.


@pytest.mark.parametrize(
    "text", ["谢谢", "还没解决", "如果这个问题解决了", "只好了一点", "他说已经恢复正常"]
)
def test_non_resolution_cannot_close_issue(tmp_path, text):
    repo = IssueRepository(tmp_path / "chat.sqlite3")
    issue = repo.append("U", "", "statement", {"text": "fault"}, "user_action", "initial")
    _, write = create_issue_tools(repo)
    runtime = SimpleNamespace(
        context=ToolContext(user_id="U"), state={"messages": [HumanMessage(content=text, id="M")]}
    )
    response = write.func(
        runtime,
        issue_id=issue,
        event_type="resolved",
        relation="same",
        association_quote=text,
        quote=text,
        text=text,
    )
    assert response["code"] == "RESOLUTION_CONFIRMATION_REQUIRED"
    assert repo.get("U", issue)["status"] == "processing"


def test_automatic_resolution_and_failure_do_not_require_business_retry(tmp_path, monkeypatch):
    repo = IssueRepository(tmp_path / "chat.sqlite3")
    issue = repo.append("U", "", "statement", {"text": "fault"}, "user_action", "initial")
    _, write = create_issue_tools(repo)
    runtime = SimpleNamespace(
        context=ToolContext(user_id="U"),
        state={"messages": [HumanMessage(content="已经恢复正常。", id="M")]},
    )
    args = dict(
        issue_id=issue,
        event_type="resolved",
        relation="same",
        association_quote="已经恢复正常",
        quote="已经恢复正常",
        text="已经恢复正常",
    )
    assert write.func(runtime, **args)["ok"]
    assert repo.get("U", issue)["status"] == "user_confirmed_resolved"
    calls = []

    def fail(*args):
        calls.append(1)
        raise OSError("disk failure")

    monkeypatch.setattr(repo, "append", fail)
    assert write.func(runtime, **args)["memory_status"] == "already_saved"
    assert calls == []
    runtime.state["messages"] = [HumanMessage(content="已经恢复正常。", id="M2")]
    assert write.func(runtime, **args)["memory_status"] == "write_failed"
    assert len(calls) == 1


def test_web_has_no_manual_issue_management_endpoints(web):
    client, _, _, _, _ = web
    assert client.get("/api/issues").status_code == 404
    assert client.get("/api/issues/any").status_code == 404
    assert client.post("/api/issues", json={"action": "create"}).status_code == 404
    page = client.get("/").text
    assert 'id="my-issues"' not in page
    assert 'id="create-issue"' not in page


def test_provided_advice_does_not_claim_user_attempted_it(tmp_path):
    repo = IssueRepository(tmp_path / "chat.sqlite3")
    issue = repo.append("U", "", "statement", {"text": "left ear"}, "user_statement", "first")
    repo.append("U", issue, "advice", {"text": "check balance"}, "tool_result", "advice")
    read, _ = create_issue_tools(repo)
    runtime = SimpleNamespace(context=ToolContext(user_id="U"))
    result = read.func(runtime, issue_id=issue)["data"]
    assert result["provided_solutions"] == [{"text": "check balance"}]
    assert "attempted_solutions" not in result
    assert result["feedback_count"] == 0
    repo.append("U", issue, "supplement", {"text": "not tried yet"}, "user_statement", "supplement")
    assert repo.get("U", issue)["events"][-1]["payload"]["text"] == "not tried yet"
    assert repo.get("U", issue)["feedback_count"] == 0


def test_feedback_rewrite_is_diagnosed_and_exact_quote_can_be_saved(tmp_path):
    repo = IssueRepository(tmp_path / "chat.sqlite3")
    issue = repo.append("U", "", "statement", {"text": "耳机左耳没声"}, "user_statement", "first")
    raw = "还是上次那个左耳没声音的问题，我已经把左右声道平衡调到居中，测试后还是没有解决。"
    quote = "我已经把左右声道平衡调到居中，测试后还是没有解决。"
    runtime = SimpleNamespace(
        context=ToolContext(user_id="U", conversation_id="C"),
        state={"messages": [HumanMessage(content=raw, id="feedback")]},
    )
    _, write = create_issue_tools(repo)
    args = dict(
        issue_id=issue,
        event_type="feedback",
        relation="same",
        quote=quote,
        association_quote="还是上次那个左耳没声音的问题",
    )
    rejected = write.func(runtime, text="用户已调整平衡，左耳仍无声", **args)
    assert rejected["code"] == "UNSUPPORTED_USER_FACT"
    assert rejected["failure_reasons"] == ["TEXT_NOT_IN_QUOTE"]
    assert repo.get("U", issue)["feedback_count"] == 0
    assert write.func(runtime, text=quote, **args)["memory_status"] == "saved"
    assert write.func(runtime, text=quote, **args)["memory_status"] == "already_saved"
    assert repo.get("U", issue)["feedback_count"] == 1


def test_verified_nested_source_ranges_use_the_selected_quote_only(tmp_path):
    repo = IssueRepository(tmp_path / "chat.sqlite3")
    issue = repo.append("U", "", "statement", {"text": "左耳没声音"}, "user_statement", "first")
    raw = "你上次说的方法我试过了，把左右声道平衡调到居中还是没用，就是那副左耳不响的耳机。"
    quote = "你上次说的方法我试过了，把左右声道平衡调到居中还是没用"
    runtime = SimpleNamespace(
        context=ToolContext(user_id="U", conversation_id="C"),
        state={"messages": [HumanMessage(content=raw, id="M")]},
    )
    _, write = create_issue_tools(repo)
    result = write.func(
        runtime,
        issue_id=issue,
        text=raw,
        quote=quote,
        event_type="feedback",
        relation="same",
        association_quote="就是那副左耳不响的耳机",
    )
    assert result["memory_status"] == "saved"
    saved = repo.get("U", issue)["events"][-1]
    assert saved["payload"]["text"] == saved["payload"]["quote"] == quote
    assert saved["payload"]["event_validation"]["source_range_aligned"]
    assert (
        write.func(
            runtime,
            issue_id=issue,
            text=quote,
            quote=quote,
            event_type="feedback",
            relation="same",
            association_quote="就是那副左耳不响的耳机",
        )["memory_status"]
        == "already_saved"
    )


def test_source_alignment_does_not_discard_denial_outside_the_short_quote(tmp_path):
    repo = IssueRepository(tmp_path / "chat.sqlite3")
    issue = repo.append("U", "", "statement", {"text": "左耳没声音"}, "user_statement", "first")
    quote = "我把声道平衡调到居中还是没用"
    raw = quote + "，这只是举例，我还没试过。"
    runtime = SimpleNamespace(
        context=ToolContext(user_id="U"), state={"messages": [HumanMessage(content=raw, id="M")]}
    )
    _, write = create_issue_tools(repo)
    result = write.func(
        runtime,
        issue_id=issue,
        text=raw,
        quote=quote,
        event_type="feedback",
        relation="same",
        association_quote=raw,
    )
    assert not result["ok"] and repo.get("U", issue)["feedback_count"] == 0


def test_unique_candidate_includes_bounded_history_without_automatic_link(tmp_path):
    repo = IssueRepository(tmp_path / "chat.sqlite3")
    issue = repo.append("U", "", "statement", {"text": "左耳没声音"}, "user_statement", "first")
    repo.append("U", issue, "advice", {"text": "检查声道平衡"}, "tool_result", "advice")
    read, _ = create_issue_tools(repo)
    runtime = SimpleNamespace(context=ToolContext(user_id="U", conversation_id="new"))
    result = read.func(runtime)["data"]
    assert result["issues"][0]["provided_solutions"] == [{"text": "检查声道平衡"}]
    assert result["current_issue_id"] is None and repo.linked("U", "new") is None
    repo.append("U", "", "statement", {"text": "另一副耳机"}, "user_statement", "second")
    candidates = read.func(runtime)["data"]["issues"]
    assert len(candidates) == 2 and all("events" not in i for i in candidates)


def test_public_memory_tool_enums_match_internal_validation(tmp_path):
    from orderagent.tools.issue_tools import IssueMemoryQuery

    for memory_tool in create_issue_tools(IssueRepository(tmp_path / "chat.sqlite3")):
        public = memory_tool.tool_call_schema.model_json_schema()["properties"]
        internal = IssueMemoryQuery.model_json_schema()["properties"]
        for field in ("event_type", "relation"):
            assert public[field]["enum"] == internal[field]["enum"]
        assert "runtime" not in public and "user_id" not in public


def test_official_memory_execution_preserves_context_without_serializer_warnings(tmp_path):
    import json
    import warnings

    from langchain_core.messages import AIMessage, ToolMessage

    from tests.fake_chat_model import tool_call
    from tests.test_tool_execution_policy import graph_for, invoke

    text = "我的耳机左耳没声音，播放设备支持声道平衡。"
    graph, _, repo = graph_for(
        tmp_path,
        [
            tool_call("record_issue_memory", {"text": text, "quote": text}, "write"),
            tool_call("recall_issue_memory", {}, "read"),
            AIMessage(content="你刚才说耳机左耳没声音，还没有你尝试后的反馈。"),
        ],
    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message="Pydantic serializer warnings", category=UserWarning
        )
        state = invoke(graph, text)
    issue = repo.linked("DEMO-U-004", "C")
    assert issue and len(repo.list("DEMO-U-004")) == 1
    assert repo.list("OTHER") == []
    event = repo.get("DEMO-U-004", issue)["events"][0]
    assert event["conversation_id"] == "C" and event["user_id"] == "DEMO-U-004"
    read = next(
        m
        for m in state["messages"]
        if isinstance(m, ToolMessage) and m.name == "recall_issue_memory"
    )
    assert json.loads(read.content)["data"]["current_issue_id"] == issue


def test_web_and_quality_tool_do_not_duplicate_advice_events(web):
    from tests.fake_chat_model import tool_call
    from tests.test_tool_execution_policy import quality

    client, _, _, model, settings = web
    text = "订单DEMO-HP-O-0004耳机左耳没声，播放设备支持声道平衡"
    model.responses = [tool_call("record_issue_memory", {"text": text, "quote": text}), quality()]
    response = client.post("/api/chat", json={"message": text})
    assert response.status_code == 200
    repo = IssueRepository(settings.after_sales_db_path.parent / "chat" / "chat.sqlite3")
    rows = repo.list("DEMO-U-004")
    assert len(rows) == 1
    events = repo.get("DEMO-U-004", rows[0]["id"])["events"]
    assert [e["kind"] for e in events] == ["statement", "advice"]
    assert events[1]["source"] == "tool_result" and events[1]["event_key"].startswith("advice:")


@pytest.mark.parametrize("failed", [False, True])
def test_quality_advice_is_saved_outside_web_without_changing_business(
    tmp_path, monkeypatch, failed
):
    from langchain_core.messages import AIMessage

    from orderagent.evaluation.runner import Collector
    from tests.fake_chat_model import tool_call
    from tests.test_tool_execution_policy import graph_for, invoke, quality

    repo = IssueRepository(tmp_path / "chat.sqlite3")
    issue = repo.append(
        "DEMO-U-004", "", "statement", {"text": "耳机左耳没声"}, "user_statement", "first"
    )
    repo.link("DEMO-U-004", issue, "C")
    original = repo.append
    attempts = []

    def append(*args, **kwargs):
        if args[2] == "advice":
            attempts.append(1)
            if failed:
                raise OSError("private write failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(repo, "append", append)
    graph, _, _ = graph_for(
        tmp_path,
        [
            quality(),
            tool_call("recall_issue_memory", {"issue_id": issue}),
            AIMessage(content="之前建议检查声道平衡，还没有你尝试后的反馈。"),
        ],
        repo,
    )
    collector = Collector()
    state = invoke(graph, "订单DEMO-HP-O-0004左耳没声，设备支持声道平衡", collector)
    assert state["support_phase"] == "advised" and state["support_question_count"] == 1
    assert "检查左右声道平衡" in state["messages"][-1].text
    saved = repo.get("DEMO-U-004", issue)
    assert len(saved["provided_solutions"]) == (0 if failed else 1)
    assert saved["feedback_count"] == 0 and attempts == [1]
    diagnostic = next(
        e["data"] for e in collector.events if e["data"].get("operation") == "provided_advice"
    )
    assert diagnostic["status"] == ("write_failed" if failed else "saved")
    if not failed:
        state = invoke(graph, "上次你建议检查哪里？我还没试。", thread="new-chat")
        result = next(
            m for m in state["messages"] if getattr(m, "name", None) == "recall_issue_memory"
        )
        import json

        data = json.loads(result.content)["data"]
        assert data["provided_solutions"] == saved["provided_solutions"]
        assert data["feedback_count"] == 0 and attempts == [1]


def test_memory_read_failure_returns_safe_code_without_retry(tmp_path, monkeypatch):
    repo = IssueRepository(tmp_path / "chat.sqlite3")
    calls = []

    def fail(*args):
        calls.append(1)
        raise OSError("private storage connection information")

    monkeypatch.setattr(repo, "list", fail)
    read, _ = create_issue_tools(repo)
    result = read.func(SimpleNamespace(context=ToolContext(user_id="U")))
    assert result == {"ok": False, "code": "ISSUE_MEMORY_UNAVAILABLE", "memory_status": "not_saved"}
    assert calls == [1]


def test_memory_read_is_not_terminal_reply_when_user_wants_solution(tmp_path):
    from langchain_core.messages import AIMessage

    from orderagent.agents.agent_factory import create_order_agent
    from orderagent.evaluation.runner import FixtureKnowledge
    from orderagent.settings import Settings
    from tests.fake_chat_model import ScriptedChatModel, tool_call

    repo = IssueRepository(tmp_path / "chat.sqlite3")
    repo.append(
        "DEMO-U-004",
        "",
        "statement",
        {"text": "left ear has no sound"},
        "user_statement",
        "first",
    )
    model = ScriptedChatModel(
        responses=[
            tool_call("recall_issue_memory", {}),
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "左耳没声音"},
                "quality-call",
            ),
            AIMessage(content="must not need a separate polishing call"),
        ]
    )
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "business.sqlite3"),
        model=model,
        support_repository=FixtureKnowledge("basic_headphone_rule"),
        issue_repository=repo,
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="刚才耳机登记的问题有没有别的解决办法", id="current")]},
        {"configurable": {"thread_id": "new-chat"}},
        context=ToolContext(user_id="DEMO-U-004", conversation_id="new-chat"),
    )
    assert "声道平衡" in result["messages"][-1].text
    assert "问题记忆里登记了" not in result["messages"][-1].text
    assert len(model._requests) == 2
    assert [m.name for m in result["messages"] if m.type == "tool"] == [
        "recall_issue_memory",
        "query_quality_support",
    ]


def test_same_message_id_is_scoped_to_conversation_and_legacy_events_replay(tmp_path):
    repo = IssueRepository(tmp_path / "chat.sqlite3")
    _, write = create_issue_tools(repo)

    def send(conversation, text):
        runtime = SimpleNamespace(
            context=ToolContext(user_id="u", conversation_id=conversation),
            state={"messages": [HumanMessage(content=text, id="1")]},
        )
        return write.func(runtime, text=text, quote=text)

    first = send("c1", "我的耳机左边没声了")
    with repo.connect() as db:
        db.execute("UPDATE issue_events SET event_key='auto:1:statement'")
    assert send("c1", "我的耳机左边没声了")["memory_status"] == "already_saved"
    second = send("c2", "我的鼠标老是双击")
    assert second["ok"] and first["issue_id"] != second["issue_id"]
    assert repo.linked("u", "c2") == second["issue_id"]
    assert send("c2", "我的鼠标老是双击")["memory_status"] == "already_saved"
    assert send("c2", "我的键盘没反应了")["code"] == "ISSUE_EVENT_KEY_CONFLICT"


def test_sensitive_quote_and_unverified_association_are_not_persisted(tmp_path):
    repo = IssueRepository(tmp_path / "chat.sqlite3")
    _, write = create_issue_tools(repo)
    text = "密码是测试值，我耳机没声了"
    runtime = SimpleNamespace(
        context=ToolContext(user_id="u", conversation_id="c"),
        state={"messages": [HumanMessage(content=text, id="1")]},
    )
    assert (
        write.func(runtime, text="我耳机没声了", quote=text)["code"]
        == "MEMORY_SENSITIVE_TEXT_REJECTED"
    )
    assert not write.func(
        runtime, text="我耳机没声了", quote="我耳机没声了", association_quote="另外一笔订单"
    )["ok"]
    assert not repo.list("u")


@pytest.mark.parametrize("record_new", [True, False])
def test_independent_quality_issue_never_writes_advice_to_old_problem(tmp_path, record_new):
    from tests.fake_chat_model import tool_call
    from tests.test_tool_execution_policy import graph_for, invoke, quality

    text = "另外一副耳机左耳没声音了，播放设备支持声道平衡"
    call = quality(order="")
    call.tool_calls[0]["args"]["new_issue"] = True
    responses = [call]
    if record_new:
        responses.insert(
            0, tool_call("record_issue_memory", {"text": text, "quote": text}, "write")
        )
    graph, _, repo = graph_for(tmp_path, responses)
    user = "DEMO-U-004"
    key = repo.append(
        user,
        None,
        "statement",
        {"text": "我的耳机有杂音", "auto_link": True},
        "user_statement",
        "old",
        "C",
        "old",
    )
    invoke(graph, text)
    assert not repo.get(user, key)["provided_solutions"]
    selected = repo.linked(user, "C")
    if record_new:
        assert selected != key and len(repo.get(user, selected)["provided_solutions"]) == 1
    else:
        assert selected is None


def test_service_close_without_issue_does_not_create_orphan(tmp_path):
    repo = IssueRepository(tmp_path / "chat.sqlite3")
    with pytest.raises(ValueError, match="ISSUE_ID_REQUIRED"):
        repo.append("u", None, "service_closed", {}, "service_result", "end")
    assert not repo.list("u")


def test_old_clarification_is_not_the_next_step_after_advice(tmp_path):
    repo = IssueRepository(tmp_path / "chat.sqlite3")
    issue = repo.append("u", None, "statement", {"text": "耳机没声音了"}, "user_statement", "q")
    repo.append("u", issue, "clarification", {"text": "连接手机还是电脑？"}, "tool_result", "ask")
    assert repo.get("u", issue)["next_step"]["text"] == "连接手机还是电脑？"
    repo.append("u", issue, "supplement", {"text": "我连的电脑"}, "user_statement", "details")
    repo.append("u", issue, "advice", {"text": "先看看左右声道平衡"}, "tool_result", "a")
    snapshot = repo.get("u", issue)
    assert snapshot["next_step"] is None and snapshot["status"] == "processing"
    assert [event["kind"] for event in snapshot["events"]] == [
        "statement",
        "clarification",
        "supplement",
        "advice",
    ]
