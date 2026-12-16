"""口语案例覆盖演化、发布、检索及客服话术。所有自动发布仅针对 pytest 临时库。"""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from orderagent.evolution.cli import build_engine
from orderagent.evolution.engine import cluster_symptom
from orderagent.evolution.rehearsal import load_cases, preview_cases, rehearse
from orderagent.integrations.ragflow import RagflowKnowledge, RuleSelection
from orderagent.repositories.support_repository import JsonSupportRepository
from orderagent.schemas.support_schema import SupportQuery
from orderagent.settings import Settings
from orderagent.tools.support_tools import quality_question
from tests.test_ragflow_after_sales import FakeRagClient


def make_engine(path):
    return build_engine(Settings(after_sales_db_path=path / "after_sales.sqlite3"))


def remote(engine):
    rag = object.__new__(RagflowKnowledge)
    rag.client = FakeRagClient()
    rag.dataset_name = "售后规则知识库"
    rag.assistant_name = "售后助手"
    rag.experiences = JsonSupportRepository(
        [engine.support_knowledge_path], evolution_repository=engine.evolution
    )
    rag.selector = Mock()
    return rag


def select_experience(messages):
    data = json.loads(messages[1][1])
    (key,) = [k for k, x in data["evidence"].items() if "reviewed_experience" in x]
    candidate = data["evidence"][key]
    assert set(candidate["reviewed_experience"]) == {"question", "applicability", "customer_reply"}
    assert "simulation-" not in messages[1][1] and "review_note" not in messages[1][1]
    return RuleSelection(
        applicable=True,
        chunk_id=key,
        paragraph_start=1,
        paragraph_end=len(candidate["paragraphs"]),
        handling="basic_troubleshooting",
        decision="applicable",
        customer_reply="未经审核的额外推断，不应展示。",
    )


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    engine = make_engine(tmp_path_factory.mktemp("batch"))
    run = rehearse(engine)
    assert run["proposals_created"] == run["summary"]["passed"] == 16
    assert run["summary"]["holdout_hits"] == run["summary"]["holdout_count"] == 64
    assert run["scanned_issues"] == 96
    assert engine.overview()["metrics"]["scanned_issues"] == 0
    assert not engine.evolution.list_stats()
    for row in engine.evolution.list_proposals():
        engine.evolution.review_proposal(row["id"], "publish")
    return engine


def test_separate_holdout_and_sample_sets():
    texts = [q for c in load_cases() for q in c["samples"] + c["holdout"]]
    assert len(set(texts)) == len(texts) == 160


@pytest.mark.parametrize(
    ("group", "text"), [(c, q) for c in load_cases() for q in c["samples"] + c["holdout"]]
)
def test_spoken_batch(published, group, text):
    query = SupportQuery(category=group["category"], issue=text)
    assert cluster_symptom(query.category, text)[0] == group["label"]
    rag = remote(published)
    rag.selector.invoke.side_effect = select_experience
    row = rag.find(query)
    assert row.source["symptom"] == group["label"]
    assert row.data_origin == "evolved_experience"
    assert row.source["proposal_id"] == row.id
    assert group["focus"] in row.customer_reply
    assert len(row.customer_reply) <= 90 and row.customer_reply.count("？") <= 1
    assert not any(
        x in row.customer_reply
        for x in ("高频", "还需要确认", "人工客服", "。。", "？。", "EVO-", "固件")
    )
    assert (
        rag.experiences.find_experience(
            query.model_copy(update={"attempted_solutions": [row.answer]})
        )
        is None
    )


@pytest.mark.parametrize("category", ["headphones", "mice", "keyboards"])
@pytest.mark.parametrize(
    "text", ["我这个连不上，能退吗", "充不进电能换吗", "老掉线我想退", "配对失败能退款吗"]
)
@pytest.mark.parametrize("task", ["return", "return_policy"])
def test_return_queries_never_read_experience(published, category, text, task):
    rag = remote(published)
    rag.experiences = Mock()
    rag.selector.invoke.return_value = RuleSelection(
        applicable=False, chunk_id="", paragraph_start=0, paragraph_end=0, handling="human"
    )
    with pytest.raises(ValueError, match="RAG_NO_APPLICABLE_RULE"):
        rag.find(SupportQuery(category=category, issue=text, task=task))
    rag.experiences.find_experience.assert_not_called()


@pytest.mark.parametrize("category", ["headphones", "mice", "keyboards"])
@pytest.mark.parametrize(
    "text",
    [
        "充不上电还烫得发烫",
        "连不上，电池好像鼓包了",
        "充不进电还有焦味",
        "进水之后老掉线",
        "充不满而且冒烟了",
        "快递啥时能到",
        "蓝牙的是多少钱",
        "支持蓝牙吗",
        "有接收器吗",
        "帮我看看物流",
    ],
)
def test_danger_or_unrelated_queries(published, category, text):
    assert (
        remote(published).experiences.find_experience(SupportQuery(category=category, issue=text))
        is None
    )


def test_remote_evidence_window_and_concurrent_rollback(published, tmp_path):
    engine = make_engine(tmp_path)
    rag = remote(engine)
    rehearse(engine)
    q = SupportQuery(category="headphones", issue="我耳机左耳没声音")
    assert rag.experiences.find_experience(q) is None
    p = next(p for p in engine.evolution.list_proposals() if "单耳" in p["question"])
    store = engine.evolution
    store.review_proposal(p["id"], "publish")
    rag.client.retrieve = lambda **kw: [
        SimpleNamespace(id=str(i), content="模拟候选", document_name="耳机.md") for i in range(9)
    ]
    rag.selector.invoke.side_effect = select_experience
    assert rag.find(q).id == p["id"]
    assert list(json.loads(rag.selector.invoke.call_args.args[0][1][1])["evidence"]) == [
        "0",
        "1",
        "2",
        "3",
        "4",
        p["id"],
    ]
    rag.client.retrieve = lambda **kw: []
    assert rag.find(q).id == p["id"]
    assert rag.find(q, retrieval_only=True) is None
    rag.client.bound = False
    with pytest.raises(ValueError, match="RAG_BINDING_MISMATCH"):
        rag.find(q)
    rag.client.bound = True

    def rollback(messages):
        store.review_proposal(p["id"], "rollback")
        return select_experience(messages)

    rag.selector.invoke.side_effect = rollback
    with pytest.raises(ValueError, match="RAG_EVIDENCE_INVALID"):
        rag.find(q)
    with pytest.raises(ValueError, match="RAG_NO_CANDIDATES"):
        rag.find(q)


def test_refresh_preserves_edits_and_does_not_resurrect(tmp_path):
    e = make_engine(tmp_path)
    rehearse(e)
    store = e.evolution
    a, b, c, *_ = store.list_proposals()
    store.review_proposal(a["id"], "update", edits={"customer_reply": "你是在哪个应用里碰到的？"})
    store.review_proposal(b["id"], "reject")
    store.review_proposal(c["id"], "publish")
    store.review_proposal(c["id"], "rollback")
    e.run_evolution()
    assert all(r["sample_count"] == 6 for r in store.list_proposals())
    again = rehearse(e)
    assert again["proposals_created"] == 0 and again["proposals_updated"] == 16
    assert store.get_proposal(a["id"])["customer_reply"] == "你是在哪个应用里碰到的？"
    assert store.get_proposal(b["id"])["status"] == "rejected"
    assert store.get_proposal(c["id"])["status"] == "rolled_back"
    assert len(store.list_proposals()) == 16 and not store.published_knowledge()
    with pytest.raises(ValueError, match="留出问法"):
        store.review_proposal(a["id"], "publish", edits={"aliases": [a["evidence_summary"][0]]})


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        (
            ["还需要确认：是一边没声还是两边没声？。", "连接方式", "型号"],
            "是一边没声还是两边没声？",
        ),
        (["", "请问，你用的是什么系统？品牌是什么？"], "你用的是什么系统？"),
        (["设备型号", "连接方式"], "这款设备的具体型号是什么？"),
        (["需核对的条件：Windows / Win11"], "你用的是Windows或Win11吗？"),
        (["", "  "], ""),
    ],
)
def test_one_question(fields, expected):
    assert quality_question(fields) == expected


def test_original_audio_experience_preview_uses_current_snapshot(tmp_path):
    engine = make_engine(tmp_path)
    for n, text in enumerate(["我耳机左耳没声音了", "新买的耳机没声音咋弄"]):
        engine.issues.append(str(n), None, "statement", {"text": text}, "user_statement", "q")
    engine.run_evolution()
    store = engine.evolution
    (draft,) = store.list_proposals()
    old = store.review_proposal(draft["id"], "publish", edits={"aliases": ["没声音", "没有声音"]})
    # 旧经验没有合成样本。参考集的结果不能改写它或干预真实样本门槛。
    questions = preview_cases()

    def preview(aliases):
        return store.review_proposal(
            old["id"], "preview", edits={"aliases": aliases}, preview_cases=questions
        )["comparison"]

    expanded = preview(draft["aliases"])
    detail = expanded["holdout_preview"]
    assert expanded["holdout_count"] == 0
    assert (detail["before_hits"], detail["after_hits"]) == (1, 4)
    assert [r["text"] for r in detail["rows"]] == questions[old["fingerprint"]]
    assert all(r["after"] for r in detail["rows"])
    assert store.get_proposal(old["id"]) == old
    new = store.review_proposal(
        old["id"], "update", edits={"aliases": draft["aliases"]}, preview_cases=questions
    )
    assert "holdout_preview" not in new["comparison"]
    narrowed = preview(old["aliases"])
    assert narrowed["passed"]
    assert (
        narrowed["holdout_preview"]["before_hits"],
        narrowed["holdout_preview"]["after_hits"],
    ) == (4, 1)
    assert store.get_proposal(old["id"]) == new


def test_preview_missing_cases_keeps_synthetic_gate(tmp_path, monkeypatch):
    engine = make_engine(tmp_path)
    rehearse(engine)
    store = engine.evolution
    item = store.list_proposals()[0]

    def unavailable():
        raise FileNotFoundError

    monkeypatch.setattr("orderagent.evolution.rehearsal.load_cases", unavailable)
    assert preview_cases() == {}
    result = store.review_proposal(
        item["id"], "preview", edits={"aliases": ["这句对不上呀"]}, preview_cases=preview_cases()
    )["comparison"]
    assert not result["passed"]
    assert [r["text"] for r in result["holdout_preview"]["rows"]] == item["metrics"]["holdout"]
    assert all(not row["before"] and not row["after"] for row in result["holdout_preview"]["rows"])
