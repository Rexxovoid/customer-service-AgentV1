"""长期记忆的隔离、冲突和演化回归。全部使用临时库和离线替身。"""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from orderagent.evolution.engine import EvolutionEngine, SemanticAssignments
from orderagent.evolution.repository import EvolutionRepository
from orderagent.integrations.ragflow import RagflowKnowledge, RuleSelection
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.schemas.support_schema import SupportQuery
from orderagent.tools.issue_event_policy import validate_issue_event
from tests.test_ragflow_after_sales import FakeRagClient


@pytest.fixture
def engine(tmp_path):
    return EvolutionEngine(
        IssueRepository(tmp_path / "chat.db", retention_days=1),
        EvolutionRepository(tmp_path / "experience.db"),
    )


def start(repo, user, text="我的耳机左耳没声音", key="q"):
    return repo.append(user, None, "statement", {"text": text}, "user_statement", key)


def negative(repo, user, key="q", kid="chunk"):
    issue = start(repo, user, key=key)
    repo.append(
        user,
        issue,
        "advice",
        {"knowledge_id": kid, "category": "headphones"},
        "tool_result",
        key + "a",
    )
    repo.append(
        user, issue, "feedback", {"text": "调了声道还是没声音"}, "user_statement", key + "f"
    )
    return issue


def test_repeated_user_neutral_until_independent_results_and_retraction(engine):
    repo, store = engine.issues, engine.evolution
    assert engine.run_if_changed() is None
    negative(repo, "u1")
    negative(repo, "u1", "again")
    run = engine.run_if_changed()
    assert run["run"]["trigger"] == "auto"
    assert engine.run_if_changed() is None
    assert store.weight_map() == {"chunk": 1}
    assert store.list_proposals() == []
    assert run["signals"]["frequent_clusters"][0]["user_count"] == 1
    negative(repo, "u2")
    engine.run_if_changed()
    (row,) = store.list_stats()
    assert row["advice_count"] == 3 and row["outcome_count"] == row["feedback_count"] == 2
    assert store.candidate_weights("headphones", ["chunk"])["chunk"] < 1
    assert store.candidate_weights("mice", ["chunk"]) == {}
    assert len(store.list_proposals()) == 2
    repo.forget(user="u2", expired_only=False, apply=True)
    engine.run_if_changed()
    assert store.weight_map() == {"chunk": 1}
    for p in store.list_proposals():
        assert not p["evidence_summary"] and not p["sample_count"]
        with pytest.raises(ValueError, match="独立用户"):
            store.review_proposal(p["id"], "publish")


def test_ttl_hides_before_pruning_and_recalculates(engine, monkeypatch):
    repo = engine.issues
    monkeypatch.setattr("orderagent.repositories.issue_repository.time.time", lambda: 100000)
    issue = negative(repo, "a")
    repo.link("a", issue, "c")
    repo.remember_order(
        "a", {"order_id": "order", "snapshot_at": 1, "items": [], "synthetic": True}, "q"
    )
    assert repo.orders("a") and repo.linked("a", "c") == issue
    engine.run_if_changed()
    monkeypatch.setattr("orderagent.repositories.issue_repository.time.time", lambda: 186400)
    assert engine.run_if_changed()["signals"]["scanned_issues"] == 0
    assert engine.evolution.list_stats() == []
    start(repo, "b")
    assert not repo.list("a") and not repo.orders("a") and not repo.linked("a", "c")
    with pytest.raises(LookupError):
        repo.get("a", issue)
    with pytest.raises(LookupError):
        repo.append("a", issue, "supplement", {"text": "还是没声音"}, "user_statement", "more")
    with pytest.raises(ValueError):
        repo.forget(expired_only=False, apply=True)
    assert repo.forget() == {"issues": 1, "remembered_orders": 1}
    assert repo.forget(apply=True) == {"issues": 1, "remembered_orders": 1}
    assert repo.forget(apply=True) == {"issues": 0, "remembered_orders": 0}
    assert len(repo.list("b")) == 1
    with repo.connect() as db:
        for table in ("issue_events", "issue_links"):
            assert db.execute(f"SELECT COUNT(*) FROM {table} WHERE user_id='a'").fetchone()[0] == 0


def test_conflict_blocks_resolution_and_learning_until_corrected(engine):
    repo = engine.issues
    issue = start(repo, "a", "我用蓝牙耳机，左耳没声音")
    repo.append("a", issue, "supplement", {"text": "是右耳听不见"}, "user_statement", "s")
    snapshot = repo.get("a", issue)
    assert snapshot["conflicts"] == {"故障侧": ["左耳", "右耳"]}
    assert snapshot["current_facts"] == {"当前连接": "蓝牙"}
    assert (
        validate_issue_event("解决了", "解决了", "resolved", "same", snapshot)["validation_code"]
        == "ISSUE_FACT_CONFLICT"
    )
    assert engine.analyze_signals()["frequent_clusters"] == []
    repo.append(
        "a",
        issue,
        "correction",
        {"text": "我说错了，不是左耳而是右耳没声音"},
        "user_statement",
        "fix",
    )
    fixed = repo.get("a", issue)
    assert not fixed["conflicts"] and fixed["current_facts"]["故障侧"] == "右耳"
    assert len(fixed["events"]) == 3
    assert engine.analyze_signals()["frequent_clusters"][0]["samples"] == ["右耳没声音"]


def test_preview_and_publish_compare_exact_edits_and_block_regressions(engine):
    store = engine.evolution
    start(engine.issues, "a", "我的键盘灯不亮了")
    start(engine.issues, "b", "键盘背光灯不亮了怎么办")
    engine.run_evolution()
    (p,) = store.list_proposals()

    def review(action, terms):
        return store.review_proposal(p["id"], action, edits={"aliases": terms})

    assert review("preview", ["灯不亮"])["comparison"]["candidate_hits"] == 2
    assert store.get_proposal(p["id"]) == p
    bad = review("preview", ["灯不亮", "订单"])["comparison"]
    assert not bad["passed"] and bad["regressions"] == 1
    with pytest.raises(ValueError, match="未通过"):
        review("publish", ["灯不亮", "订单"])
    with pytest.raises(ValueError, match="未命中"):
        review("publish", ["鼠标不动了"])
    good = review("publish", ["灯不亮"])
    assert good["comparison"]["passed"]
    with pytest.raises(ValueError, match="误覆盖"):
        review("update", ["灯不亮", "订单"])
    assert store.get_proposal(p["id"]) == good


def test_semantic_matching_is_optional_bounded_and_cached(engine):
    start(engine.issues, "a", "我的耳机只有一边能听到了")
    start(engine.issues, "b", "耳机像被按了静音，电话13812345678")
    start(engine.issues, "c", "这个键盘打字像在抽风")
    assert len(engine.analyze_signals()["frequent_clusters"]) == 3
    model = engine.model = Mock()
    invoke = model.with_structured_output.return_value.invoke
    invoke.return_value = SemanticAssignments(labels=[4, 4])
    result = engine.run_evolution(use_llm=True, min_frequency=4)
    assert result["run"]["summary"]["semantic"]["matched"] == 1
    assert "13812345678" not in invoke.call_args.args[0]
    clusters = engine.analyze_signals()["frequent_clusters"]
    assert len(clusters) == 2 and clusters[0]["user_count"] == 2
    assert clusters[0]["label"] == "单耳或整体无声音"
    invoke.side_effect = RuntimeError()
    assert (
        engine.run_evolution(use_llm=True, min_frequency=4)["run"]["summary"]["semantic"]["cached"]
        == 1
    )
    assert "静音" not in str(engine.evolution.semantic_labels())


def test_real_rag_selection_input_uses_local_weights_without_mutating_evidence(engine):
    negative(engine.issues, "a")
    negative(engine.issues, "b")
    engine.run_evolution()
    rag = object.__new__(RagflowKnowledge)
    rag.evolution = engine.evolution
    rag.client = FakeRagClient()
    rag.dataset_name = "售后规则知识库"
    rag.assistant_name = "售后助手"
    rag.selector = Mock()
    rag.selector.invoke.return_value = RuleSelection(
        applicable=True,
        chunk_id="chunk",
        paragraph_start=1,
        paragraph_end=1,
        handling="basic_troubleshooting",
        customer_reply="可以试试把左右声道的平衡调到中间。",
    )
    events = []
    rag._diagnostic = events.append
    rows = rag.client.retrieve(dataset_ids=["dataset"])
    rows[0].similarity = 0.91
    rows.append(
        SimpleNamespace(
            id="other", content="试试切换设备。", document_name="建议.md", similarity=0.90
        )
    )
    rag.client.retrieve = lambda **kwargs: rows
    query = SupportQuery(category="headphones", issue="我的耳机左耳没声音")
    assert rag.find(query).id == "chunk"
    evidence = json.loads(rag.selector.invoke.call_args.args[0][1][1])["evidence"]
    assert list(evidence) == ["other", "chunk"]
    assert evidence["chunk"]["paragraphs"][0]["text"] == rows[0].content
    assert next(e for e in events if e["stage"] == "retrieved")["filtered_candidate_ids"] == [
        "chunk",
        "other",
    ]
    rows[1].similarity = 0.6
    original = {"chunk": {}, "other": {}}
    assert list(rag._rank_quality(original, rows, "headphones")) == list(original)
    rows[0].similarity = float("nan")
    assert rag._rank_quality(original, rows, "headphones") is original
    rag.evolution = Mock()
    rag.find(query, retrieval_only=True)
    for task in ("return", "return_policy"):
        try:
            rag.find(query.model_copy(update={"task": task}))
        except ValueError:
            pass
    rag.evolution.candidate_weights.assert_not_called()


def test_new_semantic_group_cannot_merge_categories_or_publish_without_samples(engine):
    start(engine.issues, "a", "耳机夹得脑袋疼")
    start(engine.issues, "b", "戴上这个耳机头箍压得我难受")
    start(engine.issues, "c", "鼠标握着压手")
    engine.model = Mock()
    engine.model.with_structured_output.return_value.invoke.return_value = SemanticAssignments(
        labels=[-1, -1, -1]
    )
    signals = engine.run_evolution(use_llm=True)["signals"]
    assert [c["user_count"] for c in signals["frequent_clusters"]] == [2, 1]
    (p,) = engine.evolution.list_proposals()
    assert p["category"] == "headphones"
    assert not engine.evolution.review_proposal(p["id"], "preview")["comparison"]["passed"]


def test_expired_draft_cannot_be_published_between_ticks(engine, monkeypatch):
    start(engine.issues, "a")
    start(engine.issues, "b")
    engine.run_evolution()
    (p,) = engine.evolution.list_proposals()
    assert engine.evolution.review_proposal(p["id"], "preview")["comparison"]["passed"]
    monkeypatch.setattr(
        "orderagent.repositories.issue_repository.time.time", lambda: p["metrics"]["expires_at"]
    )
    with pytest.raises(ValueError, match="证据已到期"):
        engine.evolution.review_proposal(p["id"], "publish")


def test_real_agent_conflict_asks_instead_of_calling_retrieval(engine, tmp_path):
    from orderagent.agents.agent_factory import create_order_agent
    from orderagent.schemas.order_schema import ToolContext
    from orderagent.settings import Settings
    from tests.fake_chat_model import ScriptedChatModel
    from tests.test_support_tools import ask, quality_call

    issue = start(engine.issues, "a")
    engine.issues.append("a", issue, "supplement", {"text": "右耳听不到"}, "user_statement", "s")
    engine.issues.link("a", issue, "c")
    search = Mock()
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "state.db"),
        model=ScriptedChatModel(responses=[quality_call()]),
        issue_repository=engine.issues,
        support_repository=search,
    )
    state = ask(graph, "我的耳机还是没声音", context=ToolContext(user_id="a", conversation_id="c"))
    assert state["support_error_code"] == "ISSUE_FACT_CONFLICT"
    assert "故障侧" in state["messages"][-1].text
    search.find.assert_not_called()
    with pytest.raises(ValueError, match="ISSUE_FACT_CONFLICT"):
        engine.issues.append("a", issue, "resolved", {}, "user_action", "r")


def test_cli_expiry_dry_run_then_apply(tmp_path, monkeypatch, capsys):
    from orderagent.evolution import cli
    from orderagent.settings import Settings

    settings = Settings(after_sales_db_path=tmp_path / "state.db")
    monkeypatch.setattr(cli.Settings, "load", lambda: settings)
    repo = cli.build_engine(settings).issues
    start(repo, "u")
    with repo.connect() as db:
        db.execute("UPDATE issues SET updated_at=0")
    for apply in (False, True):
        monkeypatch.setattr(
            "sys.argv", ["orderagent-evolve", "prune"] + (["--apply"] if apply else [])
        )
        assert cli.main() == 0
        counts = json.loads(capsys.readouterr().out)
        assert counts["issues"] == 1 and counts["applied"] == apply
        assert repo.forget()["issues"] == int(not apply)


def test_manual_lock_kept_after_last_sample_expires(engine):
    negative(engine.issues, "a")
    negative(engine.issues, "b")
    engine.run_evolution()
    store = engine.evolution
    store.reset_weight("chunk", weight=1.2, lock=True)
    with engine.issues.connect() as db:
        db.execute("UPDATE issues SET updated_at=0")
    engine.run_if_changed()
    (row,) = store.list_stats()
    assert row["weight"] == 1.2 and row["independent_users"] == row["advice_count"] == 0
    assert store.candidate_weights("headphones", ["chunk"]) == {"chunk": 1.2}
