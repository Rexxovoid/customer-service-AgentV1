from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from orderagent.agents.agent_factory import create_order_agent
from orderagent.evaluation.runner import Collector, FixtureKnowledge
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.settings import Settings
from orderagent.tools.issue_event_policy import (
    save_resolution_before_end,
    validate_issue_event,
)
from orderagent.tools.issue_tools import create_issue_tools
from orderagent.tools.support_tools import create_support_tools
from tests.fake_chat_model import ScriptedChatModel, tool_call


@pytest.fixture
def issue(tmp_path):
    repo = IssueRepository(tmp_path / "chat.sqlite3")
    key = repo.append(
        "U",
        "",
        "statement",
        {"text": "左耳无声", "quote": "左耳无声", "auto_link": True},
        "user_statement",
        "first",
        "C",
        "M0",
    )
    return repo, key


@pytest.mark.parametrize(
    "text,quote,kind,relation,code",
    [
        (
            "刚才说错了，是右耳",
            "刚才说错了，是右耳",
            "feedback",
            "correction",
            "EVENT_RELATION_CONFLICT",
        ),
        (
            "刚才说错了，是右耳",
            "刚才说错了，是右耳",
            "feedback",
            "same",
            "EVENT_CLASSIFICATION_CONFLICT",
        ),
        ("刚才说错了，是右耳", "刚才说错了，是右耳", "correction", "correction", None),
        (
            "我没有说错，是左耳",
            "我没有说错，是左耳",
            "correction",
            "correction",
            "EVENT_CLASSIFICATION_UNCERTAIN",
        ),
        ("我说错了", "我说错了", "correction", "correction", "EVENT_CLASSIFICATION_UNCERTAIN"),
        (
            "朋友说：刚才说错了，是右耳",
            "刚才说错了，是右耳",
            "correction",
            "correction",
            "EVENT_NON_ACTUAL_OR_QUOTED",
        ),
        ("还没试声道平衡", "还没试声道平衡", "feedback", "same", "EVENT_NOT_ATTEMPTED"),
        ("准备试声道平衡", "准备试声道平衡", "feedback", "same", "EVENT_NON_ACTUAL_OR_QUOTED"),
        (
            "他说：我换接口还是不行",
            "我换接口还是不行",
            "feedback",
            "same",
            "EVENT_NON_ACTUAL_OR_QUOTED",
        ),
        (
            "已经把声道平衡调到居中，还是没有解决",
            "已经把声道平衡调到居中，还是没有解决",
            "feedback",
            "same",
            None,
        ),
        ("试过了还是没用", "试过了还是没用", "feedback", "same", "EVENT_FEEDBACK_UNCLEAR"),
        ("还没试声道平衡", "还没试声道平衡", "supplement", "same", None),
        (
            "如果左耳没有声音怎么办",
            "如果左耳没有声音怎么办",
            "statement",
            "new",
            "EVENT_NON_ACTUAL_OR_QUOTED",
        ),
        ("谢谢", "谢谢", "resolved", "same", "RESOLUTION_CONFIRMATION_REQUIRED"),
        (
            "左耳好了但右耳还没好",
            "左耳好了但右耳还没好",
            "resolved",
            "same",
            "RESOLUTION_CONFIRMATION_REQUIRED",
        ),
        ("如果已经解决了", "已经解决了", "resolved", "same", "RESOLUTION_CONFIRMATION_REQUIRED"),
    ],
)
def test_finite_classification_guards(issue, text, quote, kind, relation, code):
    repo, key = issue
    result = validate_issue_event(text, quote, kind, relation, repo.get("U", key))
    assert result["validation_code"] == code
    assert result["validated_event_type"] == (kind if code is None else None)


def test_feedback_requires_actual_operation_or_single_known_advice(issue):
    repo, key = issue
    repo.append("U", key, "advice", {"text": "检查声道平衡"}, "tool_result", "advice")
    result = validate_issue_event(
        "试过了还是没用", "试过了还是没用", "feedback", "same", repo.get("U", key)
    )
    assert result["validation_code"] is None


def test_mixed_events_need_separate_quotes_and_keep_idempotence(issue):
    repo, key = issue
    _, write = create_issue_tools(repo)
    correction = "刚才说错了，是右耳"
    feedback = "已经把声道平衡调到居中，还是没有解决"
    text = correction + "。" + feedback
    runtime = SimpleNamespace(
        context=ToolContext(user_id="U", conversation_id="C"),
        config={"metadata": {"request_id": "R1"}},
        state={"messages": [HumanMessage(content=text, id="M1")]},
    )
    common = {"issue_id": key, "association_quote": "刚才说错了"}
    mixed = write.func(
        runtime, **common, text=text, quote=text, event_type="correction", relation="correction"
    )
    assert mixed["code"] == "EVENT_MIXED_QUOTE"
    first = dict(
        common, text=correction, quote=correction, event_type="correction", relation="correction"
    )
    assert write.func(runtime, **first)["ok"]
    assert write.func(
        runtime, **common, text=feedback, quote=feedback, event_type="feedback", relation="same"
    )["ok"]
    runtime.config["metadata"]["request_id"] = "R2"
    assert write.func(runtime, **first)["memory_status"] == "already_saved"
    assert write.func(runtime, **{**first, "text": "右耳"})["code"] == "ISSUE_EVENT_KEY_CONFLICT"
    events = repo.get("U", key)["events"]
    assert [e["kind"] for e in events] == ["statement", "correction", "feedback"]
    assert events[-1]["payload"]["event_validation"]["saved_event_type"] == "feedback"
    assert events[-1]["payload"]["request_id"] == "R1"


@pytest.mark.parametrize("text", ["这个问题解决了", "解决了", "已经恢复正常", "结束咨询"])
@pytest.mark.parametrize("failure", [False, True])
def test_shortcut_saves_before_end_and_storage_failure_never_blocks(
    issue, tmp_path, monkeypatch, text, failure
):
    repo, key = issue
    calls = []
    if failure:

        def fail(*args):
            calls.append(1)
            raise OSError("private disk failure")

        monkeypatch.setattr(repo, "append", fail)
    model = ScriptedChatModel(responses=[AIMessage(content="must not run")])
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "business.sqlite3"),
        model=model,
        issue_repository=repo,
        support_repository=FixtureKnowledge("basic_headphone_rule"),
    )
    collector = Collector()
    state = graph.invoke(
        {"messages": [HumanMessage(content=text, id="M1")]},
        {
            "configurable": {"thread_id": "C"},
            "callbacks": [collector],
            "metadata": {"request_id": "R-end"},
        },
        context=ToolContext(user_id="U", conversation_id="C"),
    )
    assert not model._requests
    assert state["support_question_count"] == 0
    saved = text != "结束咨询" and not failure
    assert repo.get("U", key)["status"] == ("user_confirmed_resolved" if saved else "processing")
    assert len(calls) == (1 if failure and text != "结束咨询" else 0)
    diagnostic = next(e["data"] for e in collector.events if e["name"] == "memory_diagnostic")
    assert diagnostic["saved_event_type"] == ("resolved" if saved else None)
    assert diagnostic["proposed_event_type"] is None
    assert diagnostic["classification_origin"] == "deterministic_end"
    if saved:
        assert repo.get("U", key)["events"][-1]["payload"]["request_id"] == "R-end"


def test_tool_end_and_previous_model_save_share_one_event(issue):
    repo, key = issue
    message = HumanMessage(content="已经恢复正常", id="M1")
    runtime = SimpleNamespace(
        context=ToolContext(user_id="U", conversation_id="C"),
        config={},
        state={"messages": [message]},
    )
    _, write = create_issue_tools(repo)
    assert write.func(
        runtime,
        issue_id=key,
        event_type="resolved",
        relation="same",
        association_quote=message.text,
        quote=message.text,
        text=message.text,
    )["ok"]
    runtime.state["messages"].append(tool_call("end_support_session", {}, "end"))
    runtime.tool_call_id = "end"
    end = create_support_tools(
        FixtureKnowledge("basic_headphone_rule"), None, issue_repository=repo
    )[2]
    command = end.func(runtime)
    assert command.update["messages"][0].artifact["data"]["memory_status"] == "already_saved"
    assert sum(e["kind"] == "resolved" for e in repo.get("U", key)["events"]) == 1


def test_multiple_issues_and_foreign_context_cannot_close_wrong_target(issue):
    repo, key = issue
    other = repo.append(
        "U",
        "",
        "statement",
        {"text": "压耳", "auto_link": True},
        "user_statement",
        "other",
        "C",
        "M-other",
    )
    result = save_resolution_before_end(
        repo,
        ToolContext(user_id="U", conversation_id="C"),
        [HumanMessage(content="这个问题解决了", id="M1")],
    )
    assert result["code"] == "ISSUE_ASSOCIATION_AMBIGUOUS"
    assert repo.get("U", key)["status"] == repo.get("U", other)["status"] == "processing"
    result = save_resolution_before_end(
        repo,
        ToolContext(user_id="OTHER", issue_id=key),
        [HumanMessage(content="这个问题解决了", id="M2")],
    )
    assert result["code"] == "ISSUE_NOT_FOUND"
    assert repo.get("U", key)["status"] == "processing"


def test_reopen_requires_resolution_and_transaction_rechecks_concurrent_updates(issue):
    repo, key = issue
    snapshot = repo.get("U", key)
    quote = "之前左耳无声的问题又出现了"
    result = validate_issue_event(quote, quote, "reopen", "recurrence", snapshot)
    assert result["validation_code"] == "ISSUE_NOT_RESOLVED"
    repo.append("U", key, "resolved", {}, "user_action", "close")
    snapshot = repo.get("U", key)
    result = validate_issue_event(quote, quote, "reopen", "recurrence", snapshot)
    assert result["validation_code"] is None

    def reopen(number):
        try:
            return repo.append("U", key, "reopen", {"text": quote}, "user_action", str(number))
        except ValueError as exc:
            return str(exc)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(reopen, [1, 2]))
    assert results.count(key) == 1 and results.count("ISSUE_NOT_RESOLVED") == 1
    assert sum(e["kind"] == "reopen" for e in repo.get("U", key)["events"]) == 1


def test_successful_reopen_tool_replay_does_not_fail_after_status_changed(issue):
    repo, key = issue
    repo.append("U", key, "resolved", {}, "user_action", "close")
    _, write = create_issue_tools(repo)
    quote = "上次左耳无声的问题又出现了"
    runtime = SimpleNamespace(
        context=ToolContext(user_id="U"), state={"messages": [HumanMessage(content=quote, id="M1")]}
    )
    args = dict(
        issue_id=key,
        text=quote,
        quote=quote,
        association_quote=quote,
        event_type="reopen",
        relation="recurrence",
    )
    assert write.func(runtime, **args)["memory_status"] == "saved"
    assert write.func(runtime, **args)["memory_status"] == "already_saved"
    assert repo.get("U", key)["status"] == "processing"


def test_duplicate_request_metadata_does_not_change_event_or_first_audit(issue):
    repo, key = issue
    payload = {"text": "左耳没声音", "source_message_sha256": "same-message", "request_id": "R1"}
    assert repo.append("U", key, "supplement", payload, "user_statement", "same-event") == key
    assert (
        repo.append(
            "U", key, "supplement", {**payload, "request_id": "R2"}, "user_statement", "same-event"
        )
        == key
    )
    saved = repo.get("U", key)["events"][-1]
    assert saved["payload"]["request_id"] == "R1"
    with pytest.raises(ValueError, match="ISSUE_EVENT_KEY_CONFLICT"):
        repo.append(
            "U", key, "supplement", {**payload, "text": "different"}, "user_statement", "same-event"
        )
