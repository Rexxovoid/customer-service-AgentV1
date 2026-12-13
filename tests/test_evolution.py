"""测试售后经验自我进化闭环：脱敏聚合、权重自动排序、审核发布/回滚、退货边界隔离与RAGFlow导出。"""

import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from orderagent.evolution.engine import DraftRefinement, EvolutionEngine, sanitize_experience_text
from orderagent.evolution.repository import EvolutionRepository
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.repositories.support_repository import JsonSupportRepository
from orderagent.schemas.support_schema import SupportQuery


def _write_support(path, rows):
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


def test_sanitize_experience_text_strips_pii_and_order_ids():
    raw = (
        "我的订单 DEMO-HP-O-0001 用户 DEMO-U-004 账号 demo_demo-u-004 "
        "电话 13812345678 邮箱 a@b.com 左耳没声音"
    )
    cleaned = sanitize_experience_text(raw)
    assert "DEMO-HP-O-0001" not in cleaned
    assert "DEMO-U-004" not in cleaned
    assert "demo_demo-u-004" not in cleaned
    assert "13812345678" not in cleaned
    assert "a@b.com" not in cleaned
    assert "左耳没声音" in cleaned


def test_tier1_weight_auto_tuning_reorders_same_specificity_solutions(tmp_path):
    issues = IssueRepository(tmp_path / "chat.sqlite3")
    evo = EvolutionRepository(tmp_path / "experience.sqlite3")
    support_path = tmp_path / "support.json"
    _write_support(
        support_path,
        [
            {
                "id": "HP-LOW",
                "category": "headphones",
                "question": "耳机左耳没声音",
                "answer": "旧方案：重启蓝牙开关",
                "applicability": "通用低风险",
                "source": {"handling": "basic_troubleshooting"},
                "data_origin": "local",
                "aliases": ["左耳没声音"],
            },
            {
                "id": "HP-HIGH",
                "category": "headphones",
                "question": "耳机左耳没声音备用",
                "answer": "高有效方案：长按充电盒重置并重新配对",
                "applicability": "通用低风险",
                "source": {"handling": "basic_troubleshooting"},
                "data_origin": "local",
                "aliases": ["左耳没声音"],
            },
        ],
    )

    # 模拟 3 位用户：HP-LOW 均无效且转人工，HP-HIGH 均明确解决
    for i in range(3):
        iid_low = issues.append(
            f"U-L-{i}",
            None,
            "statement",
            {"text": "我的耳机左耳没声音了"},
            "user_statement",
            f"s-l-{i}",
        )
        issues.append(
            f"U-L-{i}",
            iid_low,
            "advice",
            {"knowledge_id": "HP-LOW", "category": "headphones", "text": "旧方案"},
            "tool_result",
            f"a-l-{i}",
        )
        issues.append(
            f"U-L-{i}", iid_low, "feedback", {"text": "试了没用"}, "user_statement", f"f-l-{i}"
        )
        issues.append(f"U-L-{i}", iid_low, "handoff", {"text": "转人工"}, "tool_result", f"h-l-{i}")

        iid_high = issues.append(
            f"U-H-{i}",
            None,
            "statement",
            {"text": "耳机左耳突然没声音"},
            "user_statement",
            f"s-h-{i}",
        )
        issues.append(
            f"U-H-{i}",
            iid_high,
            "advice",
            {"knowledge_id": "HP-HIGH", "category": "headphones", "text": "高有效方案"},
            "tool_result",
            f"a-h-{i}",
        )
        issues.append(
            f"U-H-{i}",
            iid_high,
            "resolved",
            {"text": "重置之后好了，谢谢", "resolution_validated": True},
            "user_statement",
            f"r-h-{i}",
        )

    engine = EvolutionEngine(issues, evo, support_knowledge_path=support_path)
    result = engine.run_evolution(min_frequency=2, use_llm=False)
    assert result["run"]["weights_updated"] >= 2
    weights = evo.weight_map()
    assert weights["HP-HIGH"] > weights["HP-LOW"]

    # 在线查询同一症状时，权重更高的 HP-HIGH 自动排在前面
    repo = JsonSupportRepository([support_path], evolution_repository=evo)
    found = repo.find(SupportQuery(category="headphones", issue="我的耳机左耳没声音"))
    assert found is not None
    assert found.id == "HP-HIGH"

    # 同时为高失效的 HP-LOW 生成了待审优化草案（不会自动生效）
    drafts = evo.list_proposals(status="draft")
    assert any(p["target_knowledge_id"] == "HP-LOW" for p in drafts)

    evo.reset_weight("HP-LOW", weight=1.2, lock=True)
    engine.run_evolution()
    assert evo.weight_map()["HP-LOW"] == 1.2


def test_tier2_proposal_review_publish_rollback_and_return_isolation(tmp_path):
    issues = IssueRepository(tmp_path / "chat.sqlite3")
    evo = EvolutionRepository(tmp_path / "experience.sqlite3")
    support_path = tmp_path / "support.json"
    _write_support(support_path, [])

    # 3 位不同用户反馈键盘背光不亮且均转人工（含敏感订单号/手机号）
    for i in range(3):
        iid = issues.append(
            f"U-KB-{i}",
            None,
            "statement",
            {"text": f"订单 DEMO-KB-O-000{i} 手机 1390000111{i}，键盘背光灯不亮了"},
            "user_statement",
            f"kb-s-{i}",
        )
        issues.append(
            f"U-KB-{i}", iid, "handoff", {"text": "未命中知识转人工"}, "tool_result", f"kb-h-{i}"
        )

    engine = EvolutionEngine(issues, evo, support_knowledge_path=support_path)
    engine.run_evolution(min_frequency=2)
    drafts = evo.list_proposals(status="draft")
    assert len(drafts) == 1
    draft = drafts[0]
    assert draft["category"] == "keyboards"
    # 脱敏核验：草案与样本中不能包含任何订单号、手机号或用户ID
    serialized = json.dumps(draft, ensure_ascii=False)
    assert "DEMO-KB-O-000" not in serialized
    assert "1390000111" not in serialized
    assert "U-KB-" not in serialized

    # 未发布前在线查询不到
    repo = JsonSupportRepository([support_path], evolution_repository=evo)
    assert repo.find(SupportQuery(category="keyboards", issue="键盘背光灯不亮")) is None

    # 管理员审核编辑并发布
    published = evo.review_proposal(
        draft["id"],
        "publish",
        edits={
            "question": "键盘背光不亮怎么排查",
            "answer": "先按 Fn+方向键 调节亮度，再检查是否开启了节能模式。",
            "customer_reply": "可以先按 Fn+上方向键调高亮度，并确认未处于省电模式。",
            "aliases": ["背光不亮", "灯不亮"],
        },
        review_note="人工审核通过",
    )
    assert published["status"] == "published"

    engine.run_evolution()
    refreshed = evo.get_proposal(draft["id"])
    assert refreshed["answer"] == published["answer"]
    assert refreshed["status"] == "published"

    # 发布后：质量排查立刻命中，且标记为 evolved_experience
    found = repo.find(SupportQuery(category="keyboards", issue="我的键盘背光不亮了"))
    assert found is not None
    assert found.id == draft["id"]
    assert found.data_origin == "evolved_experience"
    assert found.source["handling"] == "basic_troubleshooting"

    # 边界：退货/退货规则查询绝不读取经验库
    assert (
        repo.find(SupportQuery(category="keyboards", issue="我的键盘背光不亮了", task="return"))
        is None
    )
    assert (
        repo.find(
            SupportQuery(category="keyboards", issue="我的键盘背光不亮了", task="return_policy")
        )
        is None
    )

    # 导出 RAGFlow 文档
    exported = engine.export_ragflow(tmp_path / "ragflow_export")
    assert exported["count"] == 1
    assert draft["id"] in exported["preview"]

    # 一键回滚后立即在线下线
    rolled = evo.review_proposal(draft["id"], "rollback", review_note="发现边界问题，下线")
    assert rolled["status"] == "rolled_back"
    assert repo.find(SupportQuery(category="keyboards", issue="我的键盘背光不亮了")) is None

    with pytest.raises(ValueError):
        evo.review_proposal(draft["id"], "rollback")


def test_draft_refinement_preserves_defaults_and_falls_back_on_failure(tmp_path):
    model = Mock()
    engine = EvolutionEngine(
        IssueRepository(tmp_path / "chat.sqlite3"),
        EvolutionRepository(tmp_path / "experience.sqlite3"),
        model=model,
    )
    cluster = {
        "category_name": "耳机",
        "label": "左耳没声音",
        "samples": ["我的耳机左边怎么没声了？"],
        "issue_count": 2,
        "resolved_count": 0,
        "feedback_count": 1,
        "handoff_count": 1,
    }
    template = engine._draft_from_cluster(cluster, use_llm=False)
    model.with_structured_output.assert_not_called()
    invoke = model.with_structured_output.return_value.invoke
    invoke.side_effect = [
        RuntimeError,
        DraftRefinement(
            question="耳机左边没声了怎么办？",
            answer="检查左右声道平衡，再重新配对耳机。",
            customer_reply="可以先看看左右声道的音量是不是一样。",
            aliases=["左耳没声音", "只有右边有声音"],
        ),
    ]
    assert engine._draft_from_cluster(cluster, use_llm=True) == template
    draft = engine._draft_from_cluster(cluster, use_llm=True)
    assert draft["aliases"] == [*template["aliases"], "只有右边有声音"]
    assert draft["missing_information"] == template["missing_information"]
    assert draft["question"] == "耳机左边没声了怎么办？"


def test_concurrent_evolution_creates_one_draft_and_counts_later_feedback(tmp_path):
    issues = IssueRepository(tmp_path / "chat.sqlite3")
    evo = EvolutionRepository(tmp_path / "experience.sqlite3", min_users=1)
    engine = EvolutionEngine(issues, evo)
    issue = issues.append(
        "u", None, "statement", {"text": "我的耳机左边听不见了"}, "user_statement", "start"
    )
    for index, kid in enumerate(["HP-A", "HP-B", "HP-A"]):
        issues.append(
            "u",
            issue,
            "advice",
            {"knowledge_id": kid, "category": "headphones"},
            "tool_result",
            f"advice-{index}",
        )
        if index == 0:
            issues.append("u", issue, "feedback", {"text": "还是没声"}, "user_statement", "bad")
    stats = {r["knowledge_id"]: r for r in engine.analyze_signals()["knowledge_outcomes"]}
    assert stats["HP-A"]["advice_count"] == stats["HP-A"]["feedback_count"] == 1
    assert stats["HP-B"]["feedback_count"] == 0

    with ThreadPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(lambda _: engine.run_evolution(min_frequency=1)["run"], range(4)))
    drafts = evo.list_proposals()
    assert len(drafts) == 2
    assert sum(r["proposals_created"] for r in runs) == len(drafts)
    assert sum(r["proposals_updated"] for r in runs) == 3 * len(drafts)


@pytest.fixture
def evolution(tmp_path):
    return EvolutionEngine(
        IssueRepository(tmp_path / "chat.sqlite3"),
        EvolutionRepository(tmp_path / "experience.sqlite3", min_users=1),
    )


def test_credit_belongs_to_latest_solution_and_recurrence_revokes_success(evolution, monkeypatch):
    monkeypatch.setattr("orderagent.repositories.issue_repository.time.time", lambda: 1000)
    repo = evolution.issues
    issue = repo.append(
        "u", None, "statement", {"text": "我的耳机左边没声音"}, "user_statement", "1"
    )

    def add(kind, source, **data):
        repo.append("u", issue, kind, data, source, str(repo.get("u", issue)["version"] + 1))

    add("advice", "tool_result", knowledge_id="HP-A")
    add("feedback", "user_statement", text="调了声道还是没声音")
    add("advice", "tool_result", knowledge_id="HP-B")
    add("resolved", "user_action")
    rows = {r["knowledge_id"]: r for r in evolution.analyze_signals()["knowledge_outcomes"]}
    assert rows["HP-A"]["resolved_count"] == 0
    assert rows["HP-A"]["feedback_count"] == rows["HP-B"]["resolved_count"] == 1
    add("reopen", "user_statement", text="左边又没声音了")
    signals = evolution.analyze_signals()
    assert signals["resolved_issues"] == signals["frequent_clusters"][0]["resolved_count"] == 0
    rows = {r["knowledge_id"]: r for r in signals["knowledge_outcomes"]}
    assert rows["HP-A"]["reopen_count"] == rows["HP-B"]["resolved_count"] == 0
    assert rows["HP-B"]["reopen_count"] == 1
    add("advice", "tool_result", knowledge_id="HP-C")
    add("resolved", "user_action")
    signals = evolution.analyze_signals()
    assert signals["resolved_issues"] == 1
    assert [r["knowledge_id"] for r in signals["knowledge_outcomes"] if r["resolved_count"]] == [
        "HP-C"
    ]


def test_unknown_outcomes_are_neutral_and_handoff_does_not_earn_credit(evolution):
    repo = evolution.issues
    for n, feedback in enumerate(["", "重启后好了一些", "重启后恢复正常了", "试过了，没用"]):
        user = str(n)
        issue = repo.append(
            user, None, "statement", {"text": "耳机没声音了"}, "user_statement", "q"
        )
        repo.append(user, issue, "advice", {"knowledge_id": "HP-A"}, "tool_result", "a")
        if feedback:
            repo.append(user, issue, "feedback", {"text": feedback}, "user_statement", "f")
        if n == 2:
            row = evolution.analyze_signals()["knowledge_outcomes"][0]
            assert row["weight"] == 1 and row["feedback_count"] == row["resolved_count"] == 0
    repo.append(user, issue, "handoff", {}, "tool_result", "h")
    repo.append(user, issue, "resolved", {}, "user_action", "r")
    signals = evolution.analyze_signals()
    row = signals["knowledge_outcomes"][0]
    assert signals["resolved_issues"] == 1 and row["resolved_count"] == 0
    assert row["feedback_count"] == row["handoff_count"] == 1
    assert row["weight"] < 1


def test_chinese_adjacent_identifiers_never_enter_generated_experience(evolution, tmp_path):
    text = (
        "我的订单DEMO-HP-O-0004左耳没声音，账号demo_DEMO-U-004邮箱abc@example.com电话138-1234-5678"
    )
    evolution.issues.append("u", None, "statement", {"text": text}, "user_statement", "q")
    evolution.run_evolution(min_frequency=1)
    (proposal,) = evolution.evolution.list_proposals()
    evolution.evolution.review_proposal(proposal["id"], "publish")
    output = (
        json.dumps(evolution.overview(), ensure_ascii=False)
        + evolution.export_ragflow(tmp_path)["preview"]
    )
    for secret in ("DEMO-HP", "DEMO-U", "abc@", "138-1234"):
        assert secret not in output
    assert "左耳没声音" in output


def test_admin_draft_survives_reanalysis_and_blank_alias_cannot_match_everything(evolution):
    repo = evolution.issues
    repo.append("u", None, "statement", {"text": "我的鼠标滚轮老是回滚"}, "user_statement", "q")
    evolution.run_evolution(min_frequency=1)
    (item,) = evolution.evolution.list_proposals()
    store = evolution.evolution
    store.review_proposal(item["id"], "update", edits={"answer": "先换台电脑试一下。"})
    repo.append("v", None, "statement", {"text": "我的鼠标滚轮也老是回滚"}, "user_statement", "q")
    evolution.run_evolution(min_frequency=1)
    saved = EvolutionRepository(store.path).get_proposal(item["id"])
    assert saved["answer"] == "先换台电脑试一下。" and saved["sample_count"] == 2
    with pytest.raises(ValueError):
        store.review_proposal(item["id"], "publish", edits={"aliases": ["？？"]})
    assert store.get_proposal(item["id"])["status"] == "draft"


def test_optimized_experience_inherits_incompatible_context(evolution, tmp_path):
    path = tmp_path / "support.json"
    _write_support(
        path,
        [
            {
                "id": "MS-A",
                "category": "mice",
                "question": "鼠标左键没反应",
                "answer": "重新连接接收器",
                "applicability": "Windows 有线鼠标",
                "required_context": [["windows"]],
                "incompatible_context": ["蓝牙"],
                "source": {"handling": "basic_troubleshooting"},
                "data_origin": "local",
            }
        ],
    )
    evolution.support_knowledge_path = path
    repo = evolution.issues
    issue = repo.append("u", None, "statement", {"text": "鼠标左键没反应"}, "user_statement", "q")
    repo.append("u", issue, "advice", {"knowledge_id": "MS-A"}, "tool_result", "a")
    repo.append("u", issue, "feedback", {"text": "换了接口没用"}, "user_statement", "f")
    evolution.run_evolution(min_frequency=1)
    store = evolution.evolution
    proposal = next(p for p in store.list_proposals() if p["target_knowledge_id"])
    store.review_proposal(proposal["id"], "publish")
    lookup = JsonSupportRepository([path], evolution_repository=store)
    assert (
        lookup.find(
            SupportQuery(category="mice", issue="鼠标左键没反应", environment="Windows蓝牙")
        )
        is None
    )
    assert (
        lookup.find(
            SupportQuery(category="mice", issue="鼠标左键没反应", environment="Windows有线")
        ).id
        == proposal["id"]
    )


def test_protected_proposal_skips_model_and_failed_refinements_are_counted(evolution):
    evolution.issues.append(
        "u", None, "statement", {"text": "我的键盘背光灯不亮了"}, "user_statement", "q"
    )
    evolution.model = Mock()
    invoke = evolution.model.with_structured_output.return_value.invoke
    invoke.side_effect = RuntimeError
    run = evolution.run_evolution(min_frequency=1, use_llm=True)["run"]
    assert run["summary"]["refinement"] == {"attempted": 1, "succeeded": 0}
    (draft,) = evolution.evolution.list_proposals()
    evolution.evolution.review_proposal(draft["id"], "publish")
    run = evolution.run_evolution(min_frequency=1, use_llm=True)["run"]
    assert run["summary"]["refinement"] == {"attempted": 0, "succeeded": 0}
    assert invoke.call_count == 1


def test_old_schema_preserves_pending_review_and_totals_over_fifteen(evolution):
    repo = evolution.evolution
    evolution.issues.append(
        "u", None, "statement", {"text": "键盘背光不亮了"}, "user_statement", "q"
    )
    evolution.run_evolution(min_frequency=1)
    with repo.connect() as db:
        db.execute("ALTER TABLE experience_proposals DROP COLUMN manual_edit")
        db.execute("ALTER TABLE experience_proposals DROP COLUMN incompatible_context")
        db.execute("ALTER TABLE knowledge_stats DROP COLUMN outcome_count")
        db.execute("UPDATE experience_proposals SET answer='先调一下背光亮度。'")
    evolution.evolution = EvolutionRepository(repo.path)
    for _ in range(15):
        evolution.run_evolution(min_frequency=1)
    view = evolution.overview()
    assert len(view["runs"]) == 15 and view["metrics"]["run_count"] == 16
    assert view["proposals"][0]["answer"] == "先调一下背光亮度。"


def test_corrected_symptom_changes_cluster_and_invalid_resolution_is_ignored(evolution):
    repo = evolution.issues
    key = repo.append("u", None, "statement", {"text": "鼠标左键双击了"}, "user_statement", "q")
    repo.append(
        "u", key, "correction", {"text": "我说错了，是鼠标滚轮回滚"}, "user_statement", "fix"
    )
    repo.append("u", key, "resolved", {}, "user_action", "r")
    with repo.connect() as db:
        db.execute("UPDATE issue_events SET source='model' WHERE kind='resolved'")
    signals = evolution.analyze_signals()
    assert signals["resolved_issues"] == 0
    assert "滚轮" in signals["frequent_clusters"][0]["label"]


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("我耳机的麦克风没声音了", "麦克风"),
        ("我的左耳有电流声", "杂音"),
        ("右耳的降噪没反应", "降噪"),
    ],
)
def test_specific_symptom_takes_precedence_over_ear_position(evolution, text, label):
    evolution.issues.append("u", None, "statement", {"text": text}, "user_statement", "q")
    assert label in evolution.analyze_signals()["frequent_clusters"][0]["label"]
