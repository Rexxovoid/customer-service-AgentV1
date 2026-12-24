"""Codex Round 3 后台合成测试隔离回归测试。

覆盖场景：
1. 空库连续两次运行合成测试均稳定 64/64、16 条通过。
2. 已有真实待审草案（复现 R3 admin-1 耳机无声同主题 60/64 退化）时，连续两次合成测试均稳定 64/64，
   且不覆盖、不删除、不重复生成该主题真实草案，仍保留建议填充信息。
3. 同一库中同时预置待审（含人工编辑）、已驳回、已发布（含窄别名/自定义内容）与已回滚真实草案时，
   连续合成测试均稳定 64/64，全部既有真实草案逐字段保持原样。
4. 既有已编辑/已发布/已驳回/已回滚合成草案，叠加高权重要求与宽别名已发布真实经验时，
   重复运行合成测试仍稳定 64/64 且不污染任何已有草案或权重。
5. 管理台 HTTP API `/api/admin/evolution/rehearse` 在存在真实待审草案时连续两次均返回 64/64。
"""

from fastapi.testclient import TestClient

from orderagent.accounts import AccountStore
from orderagent.agents.agent_factory import create_order_agent
from orderagent.evolution.cli import build_engine
from orderagent.evolution.rehearsal import (
    _evaluate_isolated_draft,
    load_cases,
    rehearse,
    seed,
)
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.repositories.support_repository import JsonSupportRepository
from orderagent.settings import Settings
from orderagent.support_symptoms import symptom_fingerprint
from orderagent.web import create_web_app
from tests.fake_chat_model import ScriptedChatModel


def _make_engine(tmp_path):
    return build_engine(Settings(after_sales_db_path=tmp_path / "after_sales.sqlite3"))


def _add_real_topic(engine, prefix: str, statements: list[str]) -> None:
    for idx, text in enumerate(statements):
        engine.issues.append(
            f"{prefix}-{idx}",
            None,
            "statement",
            {"text": text},
            "user_statement",
            f"q-{prefix}-{idx}",
        )


def test_rehearse_empty_db_consecutive_runs_score_64_of_64(tmp_path):
    engine = _make_engine(tmp_path)

    first = rehearse(engine)
    assert first["proposals_created"] == 16
    assert first["proposals_updated"] == 0
    assert first["summary"]["skipped"] == 0
    assert first["summary"]["passed"] == 16
    assert first["summary"]["holdout_hits"] == 64
    assert first["summary"]["holdout_count"] == 64
    assert all(
        group["matched"] == group["total"] == 4 and group["passed"]
        for group in first["summary"]["groups"]
    )

    second = rehearse(engine)
    assert second["proposals_created"] == 0
    assert second["proposals_updated"] == 16
    assert second["summary"]["skipped"] == 0
    assert second["summary"]["passed"] == 16
    assert second["summary"]["holdout_hits"] == 64
    assert second["summary"]["holdout_count"] == 64
    assert len(engine.evolution.list_proposals()) == 16
    assert engine.overview()["metrics"]["scanned_issues"] == 0


def test_rehearse_with_existing_pending_audio_draft_scores_64_of_64_without_corruption(tmp_path):
    """复现 Round 3 admin-1：库内已有“耳机·单耳或整体无声音”真实待审草案时仍应稳定 64/64。"""
    engine = _make_engine(tmp_path)
    _add_real_topic(
        engine,
        "audio",
        [
            "我这耳机只有左边能听到，右边一点声音都没有，怎么处理？",
            "刚买的蓝牙耳机左耳没声音，右耳是好的，能自己调吗？",
        ],
    )
    engine.run_evolution(min_frequency=2, use_llm=False)

    store = engine.evolution
    (real_draft,) = store.list_proposals()
    audio_fp = symptom_fingerprint("headphones", "单耳或整体无声音")
    assert real_draft["fingerprint"] == audio_fp
    assert real_draft["status"] == "draft"

    # 管理员先对真实草案做人工保存编辑，确保合成测试绝不覆盖或清空人工内容。
    real_draft = store.review_proposal(
        real_draft["id"],
        "update",
        edits={"customer_reply": "你现在是用手机还是电脑连这副耳机的？"},
        review_note="待进一步确认常用排查顺序",
    )
    snapshot_before = store.get_proposal(real_draft["id"])

    run1 = rehearse(engine)
    run2 = rehearse(engine)

    for idx, run in enumerate((run1, run2), start=1):
        assert run["summary"]["holdout_hits"] == 64
        assert run["summary"]["holdout_count"] == 64
        assert run["summary"]["passed"] == 16
        assert run["summary"]["skipped"] == 1
        assert run["proposals_created"] == (15 if idx == 1 else 0)
        assert run["proposals_updated"] == (0 if idx == 1 else 15)

        audio_group = next(
            g
            for g in run["summary"]["groups"]
            if g["category"] == "headphones" and g["label"] == "单耳或整体无声音"
        )
        assert audio_group["matched"] == 4
        assert audio_group["total"] == 4
        assert audio_group["passed"] is True
        assert audio_group["existing"] is True
        assert audio_group["existing_status"] == "draft"
        assert audio_group["existing_matched"] == 0
        assert audio_group["proposal_id"] == real_draft["id"]
        assert audio_group["suggestion"] is not None
        assert audio_group["suggestion"]["aliases"]

    # 原真实草案逐字段完好无损，且未多生成同主题 synthetic 副本。
    assert store.get_proposal(real_draft["id"]) == snapshot_before
    all_proposals = store.list_proposals()
    assert len(all_proposals) == 16
    assert not any(p["fingerprint"] == "synthetic:" + audio_fp for p in all_proposals)


def test_rehearse_with_all_real_proposal_statuses_keeps_64_of_64_and_intact_records(tmp_path):
    """库内同时存在待审、已驳回、窄别名已发布、已回滚 4 类真实草案时，连续合成测试均 64/64。"""
    engine = _make_engine(tmp_path)
    _add_real_topic(
        engine,
        "audio",
        [
            "我耳机左耳突然没声音了，右边还能响",
            "新拆的耳机右边不出声，怎么弄呀",
        ],
    )
    _add_real_topic(
        engine,
        "kb-light",
        [
            "我的键盘背光灯不亮了，打字倒是正常",
            "电脑刚开机发现键盘灯不亮了，咋办",
        ],
    )
    _add_real_topic(
        engine,
        "mouse-dbl",
        [
            "这鼠标左键点一下总双击，烦死了",
            "我鼠标老是连击，点一次开俩窗口",
        ],
    )
    _add_real_topic(
        engine,
        "mouse-wheel",
        [
            "我这鼠标滚轮老是往回跳，页面抖得没法看",
            "鼠标滚轮失灵了，往下划一直上下跳",
        ],
    )
    engine.run_evolution(min_frequency=2, use_llm=False)

    store = engine.evolution
    by_fp = {p["fingerprint"]: p for p in store.list_proposals()}
    fp_draft = symptom_fingerprint("headphones", "单耳或整体无声音")
    fp_published = symptom_fingerprint("keyboards", "背光或指示灯异常")
    fp_rejected = symptom_fingerprint("mice", "按键双击/连击")
    fp_rolled = symptom_fingerprint("mice", "滚轮回滚或失灵")

    # 1) 待审（人工修改过）
    p_draft = store.review_proposal(
        by_fp[fp_draft]["id"],
        "update",
        edits={"customer_reply": "请问是哪一只耳机没有声音，目前连的什么设备？"},
    )
    # 2) 已发布（故意使用仅覆盖真实样本、不覆盖全部 4 条留出问法的窄别名）
    p_published = store.review_proposal(
        by_fp[fp_published]["id"],
        "publish",
        edits={"aliases": ["灯不亮了"]},
        review_note="仅发布窄别名版本",
    )
    # 3) 已驳回
    p_rejected = store.review_proposal(
        by_fp[fp_rejected]["id"], "reject", review_note="暂不采纳该草案"
    )
    # 4) 先发布再回滚
    store.review_proposal(by_fp[fp_rolled]["id"], "publish")
    p_rolled = store.review_proposal(
        by_fp[fp_rolled]["id"], "rollback", review_note="线上复盘后先回滚"
    )

    real_snapshots = {
        p["id"]: store.get_proposal(p["id"]) for p in (p_draft, p_published, p_rejected, p_rolled)
    }

    run1 = rehearse(engine)
    run2 = rehearse(engine)

    for idx, run in enumerate((run1, run2), start=1):
        assert run["summary"]["holdout_hits"] == 64
        assert run["summary"]["holdout_count"] == 64
        assert run["summary"]["passed"] == 16
        assert run["summary"]["skipped"] == 4
        assert run["proposals_created"] == (12 if idx == 1 else 0)
        assert run["proposals_updated"] == (0 if idx == 1 else 12)

        by_topic = {(g["category"], g["label"]): g for g in run["summary"]["groups"]}
        assert by_topic[("headphones", "单耳或整体无声音")]["existing_status"] == "draft"
        assert by_topic[("keyboards", "背光或指示灯异常")]["existing_status"] == "published"
        assert by_topic[("keyboards", "背光或指示灯异常")]["existing_matched"] == 0
        assert by_topic[("keyboards", "背光或指示灯异常")]["matched"] == 4
        assert by_topic[("mice", "按键双击/连击")]["existing_status"] == "rejected"
        assert by_topic[("mice", "滚轮回滚或失灵")]["existing_status"] == "rolled_back"
        assert all(g["matched"] == 4 and g["passed"] for g in run["summary"]["groups"])

    # 所有真实草案的状态与内容均未被修改或复活。
    for pid, expected in real_snapshots.items():
        assert store.get_proposal(pid) == expected
    assert [p.id for p in store.published_knowledge()] == [p_published["id"]]
    assert len(store.list_proposals()) == 16


def test_rehearse_isolated_from_edited_synthetic_drafts_competing_published_and_weights(tmp_path):
    """已有被改窄别名的合成草案、不同状态合成草案、高权重要求与宽别名已发布经验时仍稳定 64/64。"""
    engine = _make_engine(tmp_path)
    store = engine.evolution

    # 预置一条高 sample_count 的自定义已发布经验（宽别名可能抢占其他耳机留出问法）
    _, competing = store.upsert_proposal(
        fingerprint="cluster:headphones:custom999999",
        kind="new_solution",
        category="headphones",
        target_knowledge_id=None,
        question="自定义宽口径耳机排查",
        answer="请先检查设备连接与音量设置，再换一台设备确认。",
        customer_reply="可以先看看手机或电脑的音量和蓝牙连接有没有异常。",
        applicability="通用低风险排查",
        aliases=["耳机", "声音", "降噪", "电流声", "麦克风"],
        required_context=[],
        incompatible_context=[],
        missing_information=[],
        evidence_summary=["我的耳机声音不太对劲"],
        sample_count=50,
        metrics={"user_count": 50, "expires_at": 4_102_444_800.0},
    )
    # 将自定义竞争经验置为已发布并写入锁定高权重，模拟真实线上干扰环境。
    with store.connect() as db:
        db.execute(
            "UPDATE experience_proposals SET status='published' WHERE id=?",
            (competing["id"],),
        )
    store.invalidate_snapshot()
    store.upsert_stat(
        knowledge_id=competing["id"],
        category="headphones",
        title="自定义宽口径耳机排查",
        advice_count=50,
        outcome_count=50,
        resolved_count=48,
        feedback_count=0,
        reopen_count=0,
        handoff_count=0,
        weight=1.5,
    )
    store.reset_weight(competing["id"], weight=1.5, lock=True)

    # 第 1 次合成测试：即便线上已有高权重宽别名经验，也必须隔离得到 64/64。
    first = rehearse(engine)
    assert first["summary"]["holdout_hits"] == 64
    assert first["summary"]["holdout_count"] == 64
    assert first["summary"]["passed"] == 16
    assert first["proposals_created"] == 16

    # 模拟管理员把其中 4 条合成草案分别改为：窄别名人工编辑草案、已驳回、已发布、已回滚。
    synthetics = [p for p in store.list_proposals() if p["fingerprint"].startswith("synthetic:")]
    s_edited, s_rejected = synthetics[0], synthetics[1]
    store.review_proposal(
        s_edited["id"],
        "update",
        edits={
            "aliases": ["完全匹配不到任何留出问法的自定义词"],
            "customer_reply": "请先告诉我你用的是什么型号？",
        },
    )
    store.review_proposal(
        s_rejected["id"],
        "update",
        edits={"aliases": ["被驳回前改窄的别名"]},
    )
    store.review_proposal(s_rejected["id"], "reject")
    # 针对非耳机类合成草案进行真实发布和回滚测试（避开上面宽别名耳机记录的 live 冲突）
    non_hp_synth = [
        p
        for p in synthetics
        if p["id"] not in {s_edited["id"], s_rejected["id"]} and p["category"] != "headphones"
    ]
    s_published, s_rolled = non_hp_synth[0], non_hp_synth[1]
    store.review_proposal(s_published["id"], "publish")
    store.review_proposal(s_rolled["id"], "publish")
    store.review_proposal(s_rolled["id"], "rollback")

    # 第 2、3 次连续合成测试：仍稳定 64/64，且不破坏人工编辑、状态、自定义经验及锁定权重。
    for run in (rehearse(engine), rehearse(engine)):
        assert run["summary"]["holdout_hits"] == 64
        assert run["summary"]["holdout_count"] == 64
        assert run["summary"]["passed"] == 16
        assert run["proposals_created"] == 0
        assert run["proposals_updated"] == 16

    assert store.get_proposal(s_edited["id"])["aliases"] == ["完全匹配不到任何留出问法的自定义词"]
    assert store.get_proposal(s_edited["id"])["customer_reply"] == "请先告诉我你用的是什么型号？"
    assert store.get_proposal(s_rejected["id"])["status"] == "rejected"
    assert store.get_proposal(s_published["id"])["status"] == "published"
    assert store.get_proposal(s_rolled["id"])["status"] == "rolled_back"
    assert store.get_proposal(competing["id"])["status"] == "published"
    assert store.weight_map()[competing["id"]] == 1.5


def test_rehearse_after_prior_synthetic_plus_new_real_draft_stays_64_of_64(tmp_path):
    """先跑合成测试、再因真实用户生成同主题真实草案后再次跑合成测试，仍稳定 64/64 且均不损坏。"""
    engine = _make_engine(tmp_path)
    first = rehearse(engine)
    assert first["summary"]["holdout_hits"] == 64
    assert first["proposals_created"] == 16

    _add_real_topic(
        engine,
        "audio-later",
        [
            "我这耳机戴上后左边一直没声音，右边正常",
            "刚买的耳机单耳无声，怎么先自己查一下",
        ],
    )
    engine.run_evolution(min_frequency=2, use_llm=False)

    store = engine.evolution
    audio_fp = symptom_fingerprint("headphones", "单耳或整体无声音")
    real_before = next(p for p in store.list_proposals() if p["fingerprint"] == audio_fp)
    synth_before = next(
        p for p in store.list_proposals() if p["fingerprint"] == "synthetic:" + audio_fp
    )

    second = rehearse(engine)
    assert second["summary"]["holdout_hits"] == 64
    assert second["summary"]["holdout_count"] == 64
    assert second["summary"]["passed"] == 16
    assert second["summary"]["skipped"] == 1
    assert second["proposals_created"] == 0
    assert second["proposals_updated"] == 15
    assert store.get_proposal(real_before["id"]) == real_before
    assert store.get_proposal(synth_before["id"]) == synth_before


def test_admin_api_rehearse_with_existing_draft_returns_64_of_64_consecutively(tmp_path):
    """通过管理台真实 HTTP 接口复现 admin-1 顺序：先离线分析出 1 条草案，再连续两次合成测试。"""
    settings = Settings(
        after_sales_db_path=tmp_path / "after_sales.sqlite3",
        evolution_interval_seconds=0,
    )
    model = ScriptedChatModel(responses=[])
    graph = create_order_agent(settings, model=model)
    accounts = AccountStore(tmp_path / "accounts.sqlite3")
    accounts.ensure_admin("admin", "admin-pass-123")
    app = create_web_app(settings, graph=graph, log_dir=tmp_path / "logs", accounts=accounts)

    repo = IssueRepository(settings.after_sales_db_path.parent / "chat" / "chat.sqlite3")
    repo.append(
        "DEMO-U-001",
        None,
        "statement",
        {"text": "我的耳机只有左边能听到，右边一点声音都没有，怎么排查？"},
        "user_statement",
        "r3-1",
    )
    repo.append(
        "DEMO-U-002",
        None,
        "statement",
        {"text": "刚买的新耳机左耳没声音，右耳是正常的，怎么办？"},
        "user_statement",
        "r3-2",
    )

    with TestClient(app, base_url="http://127.0.0.1") as client:
        anon = client.get("/api/admin/session").json()
        client.headers["X-CSRF-Token"] = anon["csrf_token"]
        assert (
            client.post(
                "/api/admin/login", json={"username": "admin", "password": "admin-pass-123"}
            ).status_code
            == 200
        )
        session = client.get("/api/admin/session").json()
        client.headers["X-CSRF-Token"] = session["csrf_token"]

        # 1) 管理员先离线演化分析，生成 1 条真实待审草案
        evo_res = client.post(
            "/api/admin/evolution/run", json={"min_frequency": 2, "use_llm": False}
        )
        assert evo_res.status_code == 200
        assert evo_res.json()["run"]["proposals_created"] == 1
        real_draft = evo_res.json()["overview"]["proposals"][0]

        # 2) 连续两次点击“运行 160 条合成测试”
        first = client.post("/api/admin/evolution/rehearse", json={})
        second = client.post("/api/admin/evolution/rehearse", json={})
        assert first.status_code == 200
        assert second.status_code == 200

        for idx, resp in enumerate((first.json(), second.json()), start=1):
            run = resp["run"]
            assert run["summary"]["holdout_hits"] == 64
            assert run["summary"]["holdout_count"] == 64
            assert run["summary"]["passed"] == 16
            assert run["summary"]["skipped"] == 1
            assert run["proposals_created"] == (15 if idx == 1 else 0)
            assert run["proposals_updated"] == (0 if idx == 1 else 15)

            overview = resp["overview"]
            assert overview["metrics"]["scanned_issues"] == 2
            assert overview["metrics"]["draft"] == 16
            assert overview["rehearsal"]["summary"]["holdout_hits"] == 64
            reloaded_real = next(
                p for p in overview["proposals"] if p["id"] == real_draft["id"]
            )
            assert reloaded_real == real_draft


def test_seed_and_isolated_evaluation_wire_static_support_path_and_controls(tmp_path):
    """隔离演练库必须显式挂载目标库静态知识路径，完整执行静态对照项与回退校验。"""
    engine = _make_engine(tmp_path)
    assert engine.evolution.support_path is not None
    static_repo = JsonSupportRepository([engine.evolution.support_path])
    cases = load_cases()

    rehearsal = seed(tmp_path / "isolated_seed", cases, engine)
    assert rehearsal.evolution.support_path == engine.evolution.support_path

    drafts = {p["fingerprint"]: p for p in rehearsal.evolution.list_proposals()}
    for category in ("headphones", "mice", "keyboards"):
        case = next(c for c in cases if c["category"] == category)
        fp = symptom_fingerprint(case["category"], case["label"])
        static_count = sum(1 for row in static_repo.static_records if row.category == category)
        assert static_count > 0

        comparison = _evaluate_isolated_draft(
            rehearsal.evolution, fp, drafts[fp], case["holdout"]
        )
        assert comparison["passed"] is True
        assert comparison["holdout_hits"] == len(case["holdout"]) == 4
        assert comparison["control_count"] == 3 + static_count
        assert comparison["control_count"] > 3

    # 验证隔离库真实加载静态条目（含非精确标题匹配与对照项）并能拦截对照回退。
    audio_case = next(
        c for c in cases if c["category"] == "headphones" and c["label"] == "单耳或整体无声音"
    )
    audio_fp = symptom_fingerprint(audio_case["category"], audio_case["label"])
    broken_draft = {**drafts[audio_fp], "aliases": [*drafts[audio_fp]["aliases"], "订单"]}
    regressed = _evaluate_isolated_draft(
        rehearsal.evolution, audio_fp + ":regress", broken_draft, audio_case["holdout"]
    )
    assert regressed["passed"] is False
    assert regressed["regressions"] >= 1

    # 对照验证：若静态知识仅挂在 target.evolution.support_path 上，seed() 也必须原样继承。
    custom_static = tmp_path / "custom_support.json"
    custom_static.write_text(
        '[{"id":"CUSTOM-HP-1","category":"headphones","question":"耳机单侧无声排查",'
        '"aliases":["左耳单侧无声"],"answer":"先检查播放设备左右声道平衡是否居中。",'
        '"applicability":"通用低风险排查","data_origin":"local","source":{}}]',
        encoding="utf-8",
    )
    custom_engine = _make_engine(tmp_path / "custom")
    custom_engine.evolution.support_path = custom_static
    custom_rehearsal = seed(tmp_path / "custom_seed", cases, custom_engine)
    assert custom_rehearsal.evolution.support_path == custom_static
    custom_drafts = {p["fingerprint"]: p for p in custom_rehearsal.evolution.list_proposals()}
    custom_cmp = _evaluate_isolated_draft(
        custom_rehearsal.evolution, audio_fp, custom_drafts[audio_fp], audio_case["holdout"]
    )
    assert custom_cmp["control_count"] == 4
    assert custom_cmp["before_hits"] >= 1
    assert custom_cmp["passed"] is True

