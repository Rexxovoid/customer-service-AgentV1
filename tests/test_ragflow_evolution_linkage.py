"""RAGFlow 与自动演化联动的离线合成回归测试。

覆盖同目标、无目标、重复、回滚、风险、已知单侧短话术、多轮对话与热路径开销，
全部使用临时 SQLite、口语化用户提问与离线替身，不访问云端服务或真实知识库。
"""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests

from orderagent.agents.agent_factory import create_order_agent
from orderagent.evolution.cli import build_engine
from orderagent.evolution.engine import EvolutionEngine
from orderagent.evolution.rehearsal import rehearse
from orderagent.evolution.repository import EvolutionRepository
from orderagent.integrations.ragflow import RagflowKnowledge, RuleSelection
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.repositories.support_repository import JsonSupportRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.schemas.support_schema import SupportKnowledge, SupportQuery
from orderagent.settings import Settings
from orderagent.support_symptoms import AUDIO_NO_SOUND_DEFAULT_REPLY, AUDIO_SINGLE_SIDE_REPLY
from tests.fake_chat_model import ScriptedChatModel, tool_call
from tests.test_ragflow_after_sales import FakeRagClient
from tests.test_support_tools import RecordingGateway


def _build_remote_rag(engine: EvolutionEngine, chunks=None):
    rag = object.__new__(RagflowKnowledge)
    rag.client = FakeRagClient()
    if chunks is not None:
        rag.client.retrieve = lambda **kw: list(chunks)
    rag.dataset_name = "售后规则知识库"
    rag.assistant_name = "售后助手"
    rag.evolution = engine.evolution
    rag.experiences = JsonSupportRepository(
        [engine.support_knowledge_path] if engine.support_knowledge_path else [],
        evolution_repository=engine.evolution,
    )
    rag.selector = Mock()
    events = []
    rag._diagnostic = events.append
    return rag, events


def _seed_target_optimization(
    tmp_path,
    *,
    target_id: str = "RAG-HP-01",
    category: str = "headphones",
    user_utterances=("我这耳机左耳没声音咋整", "蓝牙耳机右边不出声了"),
    edits: dict | None = None,
    publish: bool = True,
):
    support_path = tmp_path / "support.json"
    support_path.write_text("[]", encoding="utf-8")
    issues = IssueRepository(tmp_path / "chat.sqlite3")
    evo = EvolutionRepository(tmp_path / "experience.sqlite3", support_path=support_path)
    for idx, text in enumerate(user_utterances):
        user = f"U-OPT-{idx}"
        iid = issues.append(user, None, "statement", {"text": text}, "user_statement", f"s-{idx}")
        issues.append(
            user,
            iid,
            "advice",
            {"knowledge_id": target_id, "category": category, "text": "旧云端排查步骤"},
            "tool_result",
            f"a-{idx}",
        )
        issues.append(
            user, iid, "feedback", {"text": "按那个试过了还是没用"}, "user_statement", f"f-{idx}"
        )
    engine = EvolutionEngine(issues, evo, support_knowledge_path=support_path)
    engine.run_evolution(min_frequency=2)
    proposal = next(p for p in evo.list_proposals() if p["target_knowledge_id"] == target_id)
    if publish:
        default_edits = {
            "question": "耳机单侧没声音优化排查",
            "aliases": ["左耳没声音", "右边不出声", "单侧无声", "耳机没声音"],
            "answer": "先确认蓝牙输出选的是这副耳机，再查看播放设备声道平衡是否居中。",
            "customer_reply": "先确认输出选的是这副耳机，再看左右声道平衡是否居中，找不到别乱改。",
        }
        if edits:
            default_edits.update(edits)
        proposal = evo.review_proposal(proposal["id"], "publish", edits=default_edits)
    return engine, proposal


def _select_candidate(chunk_id: str, *, reply: str = "按所选规则排查即可。"):
    def _invoke(messages):
        data = json.loads(messages[1][1])
        candidate = data["evidence"][chunk_id]
        return RuleSelection(
            applicable=True,
            chunk_id=chunk_id,
            paragraph_start=1,
            paragraph_end=len(candidate["paragraphs"]),
            handling="basic_troubleshooting",
            decision="applicable",
            customer_reply=reply,
        )

    return _invoke


def test_target_linked_optimization_participates_only_when_target_chunk_is_retrieved(tmp_path):
    engine, proposal = _seed_target_optimization(tmp_path, target_id="RAG-HP-01")
    cloud_text = "适用条件：蓝牙耳机。\n基础排查：先重启蓝牙开关后重新连接。"
    other_text = "适用条件：有线耳机。\n基础排查：检查插头是否插紧。"
    chunks_with_target = [
        SimpleNamespace(
            id="RAG-HP-01",
            content=cloud_text,
            document_name="HP_02_故障条件问答.md",
            similarity=0.91,
        ),
        SimpleNamespace(
            id="RAG-HP-02",
            content=other_text,
            document_name="HP_02_故障条件问答.md",
            similarity=0.82,
        ),
    ]
    rag, events = _build_remote_rag(engine, chunks_with_target)

    def pick_opt(messages):
        payload = json.loads(messages[1][1])
        assert payload["evidence"]["RAG-HP-01"]["paragraphs"][0]["text"] == cloud_text
        assert proposal["id"] in payload["evidence"]
        exp_node = payload["evidence"][proposal["id"]]
        assert exp_node["optimizes_chunk_id"] == "RAG-HP-01"
        assert set(exp_node["reviewed_experience"]) == {
            "question",
            "applicability",
            "customer_reply",
        }
        return _select_candidate(proposal["id"])(messages)

    rag.selector.invoke.side_effect = pick_opt
    query = SupportQuery(category="headphones", issue="我蓝牙耳机左耳没声音了咋办")
    result = rag.find(query)
    assert result.id == proposal["id"]
    assert result.data_origin == "evolved_experience"
    assert result.source["proposal_id"] == proposal["id"]
    assert result.source["target_knowledge_id"] == "RAG-HP-01"
    assert result.source["target_document"] == "HP_02_故障条件问答.md"
    assert result.source["selection_source"] == "evolved_target_optimization"
    assert "RAG-HP-01" in result.source["reference_text"]
    assert result.customer_reply == proposal["customer_reply"]
    selected_diag = next(e for e in events if e["stage"] == "selected")
    assert selected_diag["selection_source"] == "evolved_target_optimization"
    assert selected_diag["target_knowledge_id"] == "RAG-HP-01"

    # 原分块缺失时（检索只命中其他分块或为空），
    # 带 target_knowledge_id 的优化经验绝不套用，并给出跳过诊断。
    rag_missing, missing_events = _build_remote_rag(engine, [chunks_with_target[1]])

    def assert_no_opt(messages):
        payload = json.loads(messages[1][1])
        assert list(payload["evidence"]) == ["RAG-HP-02"]
        return _select_candidate("RAG-HP-02", reply="请先确认有线插头是否插紧。")(messages)

    rag_missing.selector.invoke.side_effect = assert_no_opt
    res_other = rag_missing.find(query)
    assert res_other.id == "RAG-HP-02"
    assert res_other.data_origin == "ragflow_retrieval"
    assert res_other.source["selection_source"] == "ragflow_chunk"
    missing_linkage = next(e for e in missing_events if e["stage"] == "experience_linkage")
    assert missing_linkage["skip_reason"] == "target_chunk_missing"
    assert missing_linkage["target_knowledge_id"] == "RAG-HP-01"

    rag_empty, _ = _build_remote_rag(engine, [])
    with pytest.raises(ValueError, match="RAG_NO_CANDIDATES"):
        rag_empty.find(query)

    # 原分块显式排除蓝牙环境时，不把优化经验混入不相容步骤。
    incompatible_chunk = [
        SimpleNamespace(
            id="RAG-HP-01",
            content="适用条件：有线耳机，不适用于蓝牙连接。\n排查：重新插紧音频线。",
            document_name="HP_02_故障条件问答.md",
            similarity=0.90,
        )
    ]
    rag_incompat, incompat_events = _build_remote_rag(engine, incompatible_chunk)

    def assert_skipped_incompat(messages):
        payload = json.loads(messages[1][1])
        assert list(payload["evidence"]) == ["RAG-HP-01"]
        return _select_candidate("RAG-HP-01", reply="该方案仅限有线连接，请先核对连接方式。")(
            messages
        )

    rag_incompat.selector.invoke.side_effect = assert_skipped_incompat
    rag_incompat.find(
        SupportQuery(
            category="headphones",
            issue="我蓝牙耳机左耳没声音了咋办",
            environment="蓝牙",
            original_statements=["我蓝牙耳机左耳没声音了咋办"],
        )
    )
    linkage = next(e for e in incompat_events if e["stage"] == "experience_linkage")
    assert linkage["skip_reason"] == "target_incompatible_environment"


def test_targetless_new_solution_keeps_independent_candidate_and_respects_boundaries(tmp_path):
    engine = build_engine(Settings(after_sales_db_path=tmp_path / "after_sales.sqlite3"))
    for idx, text in enumerate(["我这键盘背光不亮了怎么办", "键盘灯灭了字还能打咋整"]):
        engine.issues.append(
            f"U-NEW-{idx}", None, "statement", {"text": text}, "user_statement", "q"
        )
    engine.run_evolution(min_frequency=2)
    (draft,) = engine.evolution.list_proposals()
    assert not draft["target_knowledge_id"]

    # 未审核草案绝不参与检索。
    rag, events = _build_remote_rag(engine, [])
    query = SupportQuery(category="keyboards", issue="我的键盘背光不亮了怎么办")
    with pytest.raises(ValueError, match="RAG_NO_CANDIDATES"):
        rag.find(query)

    # 审核发布后，无目标新方案保留独立候选机制，即使远端空召回（绑定与检索成功后）仍可参与。
    published = engine.evolution.review_proposal(draft["id"], "publish")
    rag.selector.invoke.side_effect = _select_candidate(published["id"])
    res = rag.find(query)
    assert res.id == published["id"]
    assert res.data_origin == "evolved_experience"
    assert res.source["selection_source"] == "evolved_new_solution"
    assert res.source["target_knowledge_id"] == ""
    assert any(
        e["stage"] == "experience_linkage" and e["experience_mode"] == "independent"
        for e in events
    )

    # 退货、退货规则及远端故障均不能绕过或降级到经验。
    for task, issue in (
        ("return", "键盘背光不亮了我想退货"),
        ("return_policy", "键盘灯不亮拆封了能退吗"),
        ("quality", "退货规则与适用条件：键盘背光不亮"),
    ):
        with pytest.raises(ValueError, match="RAG_NO_CANDIDATES"):
            rag.find(SupportQuery(category="keyboards", issue=issue, task=task))

    rag.client.bound = False
    with pytest.raises(ValueError, match="RAG_BINDING_MISMATCH"):
        rag.find(query)
    rag.client.bound = True

    def fail_timeout(**kw):
        raise requests.Timeout("timeout")

    rag.client.retrieve = fail_timeout
    with pytest.raises(ValueError, match="RAG_RETRIEVAL_TIMEOUT"):
        rag.find(query)


def test_duplicate_remote_evidence_does_not_occupy_two_slots(tmp_path):
    same_steps = "先确认输出选的是这副耳机，再看左右声道平衡是否居中。"
    engine, proposal = _seed_target_optimization(
        tmp_path,
        target_id="RAG-HP-DUP",
        edits={
            "answer": same_steps,
            "customer_reply": same_steps,
        },
    )
    # 云端原文与经验正文在去除空白和标点后完全重复，不得在 evidence 中占两份。
    chunks = [
        SimpleNamespace(
            id="RAG-HP-DUP",
            content="先确认输出选的是这副耳机，  再看左右声道平衡是否居中！",
            document_name="HP_02_故障条件问答.md",
            similarity=0.93,
        )
    ]
    rag, events = _build_remote_rag(engine, chunks)

    def check_single_slot(messages):
        payload = json.loads(messages[1][1])
        assert list(payload["evidence"]) == ["RAG-HP-DUP"]
        assert proposal["id"] not in payload["evidence"]
        return _select_candidate("RAG-HP-DUP", reply=same_steps)(messages)

    rag.selector.invoke.side_effect = check_single_slot
    res = rag.find(SupportQuery(category="headphones", issue="我耳机左耳没声音咋办"))
    assert res.id == "RAG-HP-DUP"
    assert res.data_origin == "ragflow_retrieval"
    assert res.source["selection_source"] == "ragflow_chunk"
    linkage = next(e for e in events if e["stage"] == "experience_linkage")
    assert linkage["skip_reason"] == "duplicate_remote_evidence"

    # 若云端同时召回已给过与未给过的分块，未给过的分块排在前面，减少重复推荐。
    chunks_multi = [
        SimpleNamespace(
            id="RAG-HP-OLD",
            content="先确认输出选的是这副耳机，再看左右声道平衡是否居中。",
            document_name="HP_02_故障条件问答.md",
            similarity=0.95,
        ),
        SimpleNamespace(
            id="RAG-HP-NEW",
            content="再换一台手机或电脑试听，确认是否仅当前设备异常。",
            document_name="HP_02_故障条件问答.md",
            similarity=0.85,
        ),
    ]
    rag_multi, _ = _build_remote_rag(engine, chunks_multi)

    def assert_unattempted_first(messages):
        payload = json.loads(messages[1][1])
        assert list(payload["evidence"])[:2] == ["RAG-HP-NEW", "RAG-HP-OLD"]
        return _select_candidate("RAG-HP-NEW", reply="可以换另一台手机或电脑试听对比一下。")(
            messages
        )

    rag_multi.selector.invoke.side_effect = assert_unattempted_first
    res_next = rag_multi.find(
        SupportQuery(
            category="headphones",
            issue="我耳机左耳还是没声音",
            attempted_solutions=["先确认输出选的是这副耳机，再看左右声道平衡是否居中！"],
        )
    )
    assert res_next.id == "RAG-HP-NEW"


def test_hot_path_avoids_repeated_full_scans_while_live_recheck_catches_rollback_and_edit(
    tmp_path, monkeypatch
):
    engine = build_engine(Settings(after_sales_db_path=tmp_path / "after_sales.sqlite3"))
    rehearse(engine)
    store = engine.evolution
    for item in store.list_proposals():
        store.review_proposal(item["id"], "publish")
    target_p = next(p for p in store.list_proposals() if "滚轮" in p["question"])

    decode_calls = 0
    original_decode = store._decode_proposal

    def counting_decode(row):
        nonlocal decode_calls
        decode_calls += 1
        return original_decode(row)

    monkeypatch.setattr(store, "_decode_proposal", counting_decode)

    chunks = [
        SimpleNamespace(
            id="RAG-MS-1",
            content="适用条件：无线鼠标。\n基础排查：更换平整桌面测试。",
            document_name="MS_02_故障条件问答.md",
            similarity=0.88,
        )
    ]
    rag, _ = _build_remote_rag(engine, chunks)
    rag.selector.invoke.side_effect = _select_candidate(target_p["id"])

    # 第 1 次查询加载快照（16 条发布经验）+ 返回前单条主键复核（1 次）。
    q1 = SupportQuery(category="mice", issue="我这鼠标滚轮老是回滚")
    assert rag.find(q1).id == target_p["id"]
    first_count = decode_calls
    assert first_count == 17

    # 第 2、3 次换不同口语问法查询：命中快照，不再全量扫描 16 条已发布经验，
    # 每次只做 1 次单条主键实时复核（不缓存用户问题）。
    decode_calls = 0
    q2 = SupportQuery(category="mice", issue="鼠标滑轮失灵了咋整")
    q3 = SupportQuery(category="mice", issue="滚轮往下滑页面上下跳")
    assert rag.find(q2).id == target_p["id"]
    assert rag.find(q3).id == target_p["id"]
    assert decode_calls == 2

    # 并发回滚：复核必须实时生效并拒绝过期经验。
    def rollback_mid_flight(messages):
        store.review_proposal(target_p["id"], "rollback")
        return _select_candidate(target_p["id"])(messages)

    rag.selector.invoke.side_effect = rollback_mid_flight
    with pytest.raises(ValueError, match="RAG_EVIDENCE_INVALID"):
        rag.find(q1)

    # 回滚后后续请求也不再看到该经验。
    rag.selector.invoke.side_effect = _select_candidate("RAG-MS-1", reply="先换平整桌面试试。")
    after_rollback = rag.find(q1)
    assert after_rollback.id == "RAG-MS-1"

    # 重新发布后测试：并发编辑文案或直接改库也必须被实时复核拦住。
    republished = store.review_proposal(target_p["id"], "publish")

    def edit_mid_flight(messages):
        store.review_proposal(
            republished["id"],
            "update",
            edits={"customer_reply": "先换个网页慢慢滚一格，不要拆开鼠标。"},
        )
        return _select_candidate(republished["id"])(messages)

    rag.selector.invoke.side_effect = edit_mid_flight
    with pytest.raises(ValueError, match="RAG_EVIDENCE_INVALID"):
        rag.find(q1)

    def raw_sql_disable(messages):
        with store.connect() as db:
            db.execute(
                "UPDATE experience_proposals SET status='rolled_back' WHERE id=?",
                (republished["id"],),
            )
        return _select_candidate(republished["id"])(messages)

    rag.selector.invoke.side_effect = raw_sql_disable
    with pytest.raises(ValueError, match="RAG_EVIDENCE_INVALID"):
        rag.find(q1)

    # 直改 SQLite 正文且不改 user_version：实时复核拦截并立刻令快照失效。
    with store.connect() as db:
        db.execute(
            "UPDATE experience_proposals SET status='published' WHERE id=?",
            (republished["id"],),
        )
    store.invalidate_snapshot()

    def raw_sql_tamper_answer(messages):
        with store.connect() as db:
            db.execute(
                "UPDATE experience_proposals SET answer='已被直改的正文' WHERE id=?",
                (republished["id"],),
            )
        return _select_candidate(republished["id"])(messages)

    rag.selector.invoke.side_effect = raw_sql_tamper_answer
    with pytest.raises(ValueError, match="RAG_EVIDENCE_INVALID"):
        rag.find(q1)
    assert store._snapshot_token is None


def test_same_id_and_same_title_guards_protect_remote_and_static_authority(tmp_path):
    # 1) 无目标新方案与远端分块同 ID 时，绝不覆盖远端原文。
    engine = build_engine(Settings(after_sales_db_path=tmp_path / "same_id.sqlite3"))
    for idx, text in enumerate(["我这耳机左耳没声音咋整", "耳机单侧无声怎么办"]):
        engine.issues.append(
            f"U-SAME-{idx}", None, "statement", {"text": text}, "user_statement", "q"
        )
    engine.run_evolution(min_frequency=2)
    (draft,) = engine.evolution.list_proposals()
    published = engine.evolution.review_proposal(draft["id"], "publish")

    same_id_chunk = [
        SimpleNamespace(
            id=published["id"],
            content="云端原分块：请先核对原厂说明书。",
            document_name="HP_02_故障条件问答.md",
            similarity=0.92,
        )
    ]
    rag, _ = _build_remote_rag(engine, same_id_chunk)

    def assert_remote_kept(messages):
        payload = json.loads(messages[1][1])
        assert list(payload["evidence"]) == [published["id"]]
        assert "reviewed_experience" not in payload["evidence"][published["id"]]
        return _select_candidate(published["id"], reply="请先核对原厂说明书。")(messages)

    rag.selector.invoke.side_effect = assert_remote_kept
    res = rag.find(SupportQuery(category="headphones", issue="我耳机左耳没声音咋办"))
    assert res.data_origin == "ragflow_retrieval"
    assert res.source["selection_source"] == "ragflow_chunk"

    # 2) 无目标新方案不能抢占已有静态知识的精确问题标题（“耳机单侧无声”）。
    assert (
        rag.experiences.find_experience(
            SupportQuery(category="headphones", issue="耳机单侧无声"),
            candidate_ids={"RAG-OTHER"},
        )
        is None
    )


def test_risk_warnings_keep_original_authority_over_evolved_experience(tmp_path):
    engine, weak_opt = _seed_target_optimization(
        tmp_path,
        target_id="RAG-HP-RISK",
        user_utterances=("我这耳机充不上电咋整", "耳机充一晚上也充不进电"),
        edits={
            "question": "耳机充不进电排查",
            "aliases": ["充不进电", "充不上电", "充不满"],
            "answer": "换一根充电线插到电脑口上看看灯亮不亮。",
            "customer_reply": "先换根充电线插电脑口上看看指示灯有没有亮。",
        },
    )
    risk_chunk = [
        SimpleNamespace(
            id="RAG-HP-RISK",
            content=(
                "适用条件：无线耳机充电异常。\n"
                "安全警告：若充电时出现发烫、鼓包、漏液或异味，请立即停止使用并断电，切勿继续充电。\n"
                "基础排查：确认无异常后使用原装线测试。"
            ),
            document_name="HP_02_故障条件问答.md",
            similarity=0.92,
        )
    ]
    rag, events = _build_remote_rag(engine, risk_chunk)

    # 1) 目标云端原文带安全警告、优化经验漏掉停用提醒时，跳过优化经验保留原文权威。
    def assert_only_risk_chunk(messages):
        payload = json.loads(messages[1][1])
        assert list(payload["evidence"]) == ["RAG-HP-RISK"]
        return _select_candidate(
            "RAG-HP-RISK",
            reply="若发烫、鼓包或有异味请立即停止使用并断电；确认无异常后再换原装线试充。",
        )(messages)

    rag.selector.invoke.side_effect = assert_only_risk_chunk
    res = rag.find(SupportQuery(category="headphones", issue="我这耳机充不进电怎么办"))
    assert res.id == "RAG-HP-RISK"
    assert res.data_origin == "ragflow_retrieval"
    assert any(
        e["stage"] == "experience_linkage"
        and e["skip_reason"] == "target_risk_warning_authority"
        for e in events
    )

    # 2) 多条安全警告中哪怕只漏掉一条（如保留“摘下”或“请勿拆机”但漏掉“停止使用/断电”），
    #    或正文保留但短话术漏掉警告，均必须拦截并保留原文权威。
    two_warning_chunk = [
        SimpleNamespace(
            id="RAG-HP-RISK",
            content=(
                "安全警告：若出现发烫、鼓包或异味请立即停止使用并断电；"
                "同时请勿拆机或强行撬开外壳，声音刺耳请先摘下耳机。"
            ),
            document_name="HP_02_故障条件问答.md",
            similarity=0.92,
        )
    ]
    engine.evolution.review_proposal(
        weak_opt["id"],
        "update",
        edits={
            "answer": "声音刺耳请先摘下耳机，请勿拆机，再换原装线试充。",
            "customer_reply": "声音刺耳请先摘下耳机，请勿拆机，再换原装线试试。",
        },
    )
    rag_partial, partial_events = _build_remote_rag(engine, two_warning_chunk)
    rag_partial.selector.invoke.side_effect = assert_only_risk_chunk
    assert rag_partial.find(SupportQuery(category="headphones", issue="耳机充不上电咋办")).id == (
        "RAG-HP-RISK"
    )
    assert any(
        e["stage"] == "experience_linkage"
        and e["skip_reason"] == "target_risk_warning_authority"
        for e in partial_events
    )

    # 正文有安全警告但 90 字内短话术漏掉停用警告时，也必须拦截。
    engine.evolution.review_proposal(
        weak_opt["id"],
        "update",
        edits={
            "answer": "若发烫、鼓包请立即停止使用并断电，请勿拆机，刺耳先摘下；无异常换原装线。",
            "customer_reply": "换一根原装充电线插电脑口看看电量有没有变化。",
        },
    )
    rag_reply_gap, _ = _build_remote_rag(engine, two_warning_chunk)
    rag_reply_gap.selector.invoke.side_effect = assert_only_risk_chunk
    assert rag_reply_gap.find(SupportQuery(category="headphones", issue="耳机充不上电咋办")).id == (
        "RAG-HP-RISK"
    )

    # 3) 优化经验补齐全部安全警告（含漏液与停用断电）后允许参与；
    # 用户主动报告发烫/焦味/进水仍跳过经验。
    safe_opt = engine.evolution.review_proposal(
        weak_opt["id"],
        "update",
        edits={
            "answer": (
                "若发烫、鼓包、漏液或有异味请立即停止使用并断电；"
                "无异常时换原装充电线测试。"
            ),
            "customer_reply": (
                "若发烫、鼓包、漏液或有异味请立即停止使用并断电；"
                "无异常换原装线试试。"
            ),
        },
    )
    rag_safe, _ = _build_remote_rag(engine, risk_chunk)
    rag_safe.selector.invoke.side_effect = _select_candidate(safe_opt["id"])
    assert rag_safe.find(SupportQuery(category="headphones", issue="耳机充不上电咋办")).id == (
        safe_opt["id"]
    )

    for dangerous in (
        "我这耳机充不上电，摸着还直发烫",
        "耳机充电有股焦味怎么办",
        "耳机掉水里进水后充不进电了",
    ):
        assert (
            rag_safe.experiences.find_experience(
                SupportQuery(
                    category="headphones",
                    issue="耳机充不上电",
                    original_statements=[dangerous],
                ),
                candidate_ids={"RAG-HP-RISK"},
            )
            is None
        )


def test_single_side_audio_reply_focuses_on_balance_without_rewriting_custom_admin_reply(tmp_path):
    engine = build_engine(Settings(after_sales_db_path=tmp_path / "after_sales.sqlite3"))
    rehearse(engine)
    audio_proposal = next(
        p for p in engine.evolution.list_proposals() if "单耳或整体无声音" in p["question"]
    )
    published = engine.evolution.review_proposal(audio_proposal["id"], "publish")

    # 1) 已知单侧时只给声道平衡一步，保留“找不到就别乱改”提醒，不顺带讲两边无声。
    rag, _ = _build_remote_rag(engine, [])
    rag.selector.invoke.side_effect = _select_candidate(published["id"])
    single_q = SupportQuery(category="headphones", issue="蓝牙耳机左耳单侧无声，咋整")
    single_res = rag.find(single_q)
    assert single_res.customer_reply == AUDIO_SINGLE_SIDE_REPLY
    assert "声道平衡" in single_res.customer_reply
    assert "找不到就别乱改" in single_res.customer_reply
    assert "两边" not in single_res.customer_reply
    assert "输出设备" not in single_res.customer_reply

    # 本地质量工具链路与远端选择器行为一致。
    local_graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "after_sales.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {"category": "headphones", "issue": "蓝牙耳机左耳单侧无声，咋整"},
                )
            ]
        ),
        evolution_repository=engine.evolution,
    )
    local_state = local_graph.invoke(
        {"messages": [{"role": "user", "content": "蓝牙耳机左耳单侧无声，咋整"}]},
        config={"configurable": {"thread_id": "single-side"}},
        context=ToolContext(user_id="DEMO-U-004"),
    )
    assert local_state["messages"][-1].text == AUDIO_SINGLE_SIDE_REPLY
    assert local_state["support_advice"]["customer_reply"] == AUDIO_SINGLE_SIDE_REPLY
    assert "两边" not in local_state["messages"][-1].text
    tool_msg = next(m for m in local_state["messages"] if getattr(m, "type", "") == "tool")
    assert "reference_text" not in tool_msg.content
    assert published["id"] not in tool_msg.content

    # RAGFlow 经完整 Agent 链路返回给用户的最终回复同样生效且不附内部证据。
    rag_graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "rag_single.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {"category": "headphones", "issue": "蓝牙耳机左耳单侧无声，咋整"},
                )
            ]
        ),
        support_repository=rag,
    )
    rag_state = rag_graph.invoke(
        {"messages": [{"role": "user", "content": "蓝牙耳机左耳单侧无声，咋整"}]},
        config={"configurable": {"thread_id": "rag-single-side"}},
        context=ToolContext(user_id="DEMO-U-004"),
    )
    assert rag_state["messages"][-1].text == AUDIO_SINGLE_SIDE_REPLY
    assert "两边" not in rag_state["messages"][-1].text
    rag_tool = next(m for m in rag_state["messages"] if getattr(m, "type", "") == "tool")
    assert "reference_text" not in rag_tool.content
    assert published["id"] not in rag_tool.content

    # 前一轮曾说两边、本轮更正为左耳时，应按最新单侧陈述收敛。
    corrected_q = SupportQuery(
        category="headphones",
        issue="左耳没声音",
        original_statements=["耳机两边都没声音", "刚才说错了，只有左耳没声音"],
    )
    assert rag.find(corrected_q).customer_reply == AUDIO_SINGLE_SIDE_REPLY

    # 2) 未明确单侧或明确两边无声时，保留完整双分支默认话术。
    for both_text in ("连手机后耳机两边都没有声音", "我这耳机咋儿没声音怎么办"):
        both_res = rag.find(SupportQuery(category="headphones", issue=both_text))
        assert both_res.customer_reply == AUDIO_NO_SOUND_DEFAULT_REPLY
        assert "声道平衡" in both_res.customer_reply
        assert "两边" in both_res.customer_reply

    # 3) 管理员自定义话术不得被生硬截断或改写，原样保留。
    custom_reply = "管理员定制话术：单边先查声道，两边先看蓝牙连接，异常发热请立刻停用。"
    engine.evolution.review_proposal(
        published["id"], "update", edits={"customer_reply": custom_reply}
    )
    custom_res = rag.find(single_q)
    assert custom_res.customer_reply == custom_reply


def test_multiturn_colloquial_carries_environment_avoids_repeat_and_keeps_boundaries(tmp_path):
    support_path = tmp_path / "support.json"
    support_path.write_text(
        json.dumps(
            [
                {
                    "id": "MS-WIN-USB-1",
                    "category": "mice",
                    "question": "鼠标左键没反应",
                    "aliases": ["左键点不动", "左键没反应"],
                    "answer": "拔下鼠标USB线稍等几秒再直连电脑USB口测试，不要经过扩展坞。",
                    "customer_reply": "先把鼠标USB线拔下来等几秒，直接插到电脑USB口再试试。",
                    "applicability": "Windows 电脑 USB 有线鼠标",
                    "required_context": [["windows", "win10", "win11"], ["usb", "有线"]],
                    "clarify_on_partial_context": True,
                    "source": {"handling": "basic_troubleshooting"},
                    "data_origin": "local",
                },
                {
                    "id": "MS-WIN-USB-2",
                    "category": "mice",
                    "question": "鼠标左键没反应备用排查",
                    "aliases": ["左键点不动", "左键没反应"],
                    "answer": "换一个电脑自带的USB接口或在另一台电脑上对照测试，请勿拆机。",
                    "customer_reply": "再换一个电脑自带USB口或换台电脑对照测一下，请勿拆机。",
                    "applicability": "Windows 电脑 USB 有线鼠标",
                    "required_context": [["windows", "win10", "win11"], ["usb", "有线"]],
                    "clarify_on_partial_context": True,
                    "source": {"handling": "basic_troubleshooting"},
                    "data_origin": "local",
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    settings = Settings(
        support_path=support_path, after_sales_db_path=tmp_path / "after_sales.sqlite3"
    )
    gateway = RecordingGateway()
    model = ScriptedChatModel(
        responses=[
            # 第1轮：用户只说了 Windows 11，缺连接方式 -> 追问连接方式，不追问系统
            tool_call(
                "query_quality_support",
                {"category": "mice", "issue": "左键点不动", "environment": "Windows 11"},
                "c1",
            ),
            # 第2轮：用户只补了“插USB线用的”，模型未重传 Windows 11 -> 自动延续无冲突环境
            tool_call(
                "query_quality_support",
                {
                    "category": "mice",
                    "issue": "左键点不动",
                    "environment": "USB",
                    "is_question": False,
                },
                "c2",
            ),
            # 第3轮：用户说拔插了还不行 -> 切到第2条方案，不重复推第1条
            tool_call(
                "query_quality_support",
                {"category": "mice", "issue": "左键点不动", "environment": "USB"},
                "c3",
            ),
            # 第4轮：用户说换口还是不行 -> 两条都给过了，不重复推荐并提示不用重复试
            tool_call(
                "query_quality_support",
                {"category": "mice", "issue": "左键点不动", "environment": "USB"},
                "c4",
            ),
        ]
    )
    graph = create_order_agent(settings, model=model, handoff_gateway=gateway)
    ctx = ToolContext(user_id="DEMO-U-004", conversation_id="conv-multi")
    cfg = {"configurable": {"thread_id": "conv-multi"}}

    s1 = graph.invoke(
        {"messages": [{"role": "user", "content": "我这鼠标在Windows 11电脑上左键点不动了"}]},
        config=cfg,
        context=ctx,
    )
    assert s1["support_phase"] == "awaiting_information"
    assert "usb" in s1["messages"][-1].text.lower() or "有线" in s1["messages"][-1].text
    assert "Windows" not in s1["messages"][-1].text

    s2 = graph.invoke(
        {"messages": [{"role": "user", "content": "是插USB线直接连电脑的"}]},
        config=cfg,
        context=ctx,
    )
    assert s2["support_phase"] == "advised"
    assert s2["support_advice"]["id"] == "MS-WIN-USB-1"
    assert "直接插到电脑USB口" in s2["messages"][-1].text

    s3 = graph.invoke(
        {"messages": [{"role": "user", "content": "我拔下来重插了还是点不动，还有别的招吗"}]},
        config=cfg,
        context=ctx,
    )
    assert s3["support_phase"] == "advised"
    assert s3["support_advice"]["id"] == "MS-WIN-USB-2"
    assert s3["support_advice"]["id"] != s2["support_advice"]["id"]

    s4 = graph.invoke(
        {"messages": [{"role": "user", "content": "换了个接口还是不行"}]},
        config=cfg,
        context=ctx,
    )
    assert s4["support_phase"] == "awaiting_information"
    assert "不用重复试" in s4["messages"][-1].text
    assert s3["support_advice"]["customer_reply"] not in s4["messages"][-1].text
    assert not gateway.requests


def test_multiturn_does_not_repeat_same_unanswered_clarification_or_mix_conflicting_os(tmp_path):
    class FixedClarifyRepo:
        def __init__(self):
            self.queries = []

        def find(self, query):
            self.queries.append(query)
            return SupportKnowledge(
                id="NEED-MODEL",
                category=query.category,
                question=query.issue,
                answer="需要确认型号后按对应说明排查。",
                applicability="仅限特定型号",
                source={"handling": "clarify"},
                data_origin="synthetic_test_fixture",
                missing_information=["设备型号"],
            )

    repo = FixedClarifyRepo()
    model = ScriptedChatModel(
        responses=[
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "耳机连不上", "environment": "Windows 11"},
                "k1",
            ),
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "耳机连不上", "environment": "macOS"},
                "k2",
            ),
        ]
    )
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "after_sales.sqlite3"),
        model=model,
        support_repository=repo,
    )
    cfg = {"configurable": {"thread_id": "repeat-clarify"}}
    ctx = ToolContext(user_id="DEMO-U-004")

    first = graph.invoke(
        {"messages": [{"role": "user", "content": "我Windows电脑连不上耳机了"}]},
        config=cfg,
        context=ctx,
    )
    assert first["messages"][-1].text == "这款设备的具体型号是什么？"

    second = graph.invoke(
        {"messages": [{"role": "user", "content": "盒子早扔了不知道型号，换macOS也连不上"}]},
        config=cfg,
        context=ctx,
    )
    # 同一问题不机械重复原追问，且 Windows 与 macOS 冲突时不把 Windows 混入 macOS，
    # 不凭空补信息也不莫名转人工。
    assert second["support_phase"] == "awaiting_information"
    assert not second.get("support_handoff")
    assert second["messages"][-1].text != "这款设备的具体型号是什么？"
    assert "转人工" in second["messages"][-1].text
    assert repo.queries[1].environment == "macOS"


def test_product_switch_and_unmet_os_condition_are_strictly_isolated(tmp_path):
    """换商品/新问题必须隔离环境与澄清历史；用户是 macOS 时不得跳过 Windows 必要条件。"""
    memory = IssueRepository(tmp_path / "chat.sqlite3")
    old_issue = memory.append(
        "DEMO-U-004",
        None,
        "statement",
        {"text": "我的蓝牙耳机在macOS电脑上左耳没声音"},
        "user_statement",
        "hp-1",
        "conv-iso",
        "m1",
    )
    memory.link("DEMO-U-004", old_issue, "conv-iso")

    class RecordingClarifyRepo:
        def __init__(self):
            self.queries = []

        def find(self, query):
            self.queries.append(query)
            if query.category == "headphones":
                return SupportKnowledge(
                    id="HP-1",
                    category="headphones",
                    question=query.issue,
                    answer="检查声道平衡。",
                    customer_reply="先检查声道平衡是否居中。",
                    applicability="通用低风险",
                    source={"handling": "basic_troubleshooting"},
                    data_origin="synthetic_test_fixture",
                )
            return SupportKnowledge(
                id="MS-WIN-ONLY",
                category="mice",
                question=query.issue,
                answer="仅限Windows USB鼠标重插。",
                applicability="Windows USB鼠标",
                source={"handling": "clarify"},
                data_origin="synthetic_test_fixture",
                missing_information=["需核对的条件：Windows / Win10 / Win11"],
            )

    repo = RecordingClarifyRepo()
    gateway = RecordingGateway()
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "after_sales.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {"category": "headphones", "issue": "左耳没声音", "environment": "macOS 蓝牙"},
                    "p1",
                ),
                tool_call(
                    "query_quality_support",
                    {"category": "mice", "issue": "鼠标左键没反应", "environment": "macOS"},
                    "p2",
                ),
            ]
        ),
        issue_repository=memory,
        support_repository=repo,
        handoff_gateway=gateway,
    )
    cfg = {"configurable": {"thread_id": "conv-iso"}}
    ctx = ToolContext(user_id="DEMO-U-004", conversation_id="conv-iso")

    graph.invoke(
        {"messages": [{"role": "user", "content": "我的蓝牙耳机在macOS上左耳没声音"}]},
        config=cfg,
        context=ctx,
    )
    switched = graph.invoke(
        {"messages": [{"role": "user", "content": "另外问下我的鼠标在macOS上左键没反应"}]},
        config=cfg,
        context=ctx,
    )
    # 换品类到鼠标时，耳机“蓝牙”环境绝不串入鼠标查询；
    # macOS 不能跳过 Windows 必要条件，也不莫名转人工。
    assert "蓝牙" not in repo.queries[1].environment
    assert switched["support_phase"] == "awaiting_information"
    assert "Windows" in switched["messages"][-1].text
    assert not gateway.requests


def test_unrelated_writes_keep_snapshot_warm_while_serving_and_cross_instance_edits_sync(
    tmp_path, monkeypatch
):
    """普通对话/反馈/草案/日志写入不触发经验快照重建；影响在线服务的变动与跨实例回滚即时生效。"""
    settings = Settings(after_sales_db_path=tmp_path / "hotpath.sqlite3")
    engine = build_engine(settings)
    for idx, text in enumerate(["我这键盘背光不亮了怎么办", "键盘灯灭了字还能打咋整"]):
        engine.issues.append(
            f"U-HP-{idx}", None, "statement", {"text": text}, "user_statement", "q"
        )
    engine.run_evolution(min_frequency=2)
    (draft,) = engine.evolution.list_proposals()
    published = engine.evolution.review_proposal(draft["id"], "publish")

    store = engine.evolution
    repo = JsonSupportRepository([settings.support_path], evolution_repository=store)
    query = SupportQuery(category="keyboards", issue="我的键盘背光不亮了怎么办")
    assert repo.find(query).id == published["id"]

    # 预热快照后，统计反序列化调用次数；以下无关读写应保持 0 次重建。
    decode_calls = 0
    original_decode = store._decode_proposal

    def counted_decode(row):
        nonlocal decode_calls
        decode_calls += 1
        return original_decode(row)

    monkeypatch.setattr(store, "_decode_proposal", counted_decode)

    # 1) 普通对话与反馈写入独立 chat.sqlite3
    iid = engine.issues.append(
        "U-CHAT-1",
        None,
        "statement",
        {"text": "我这鼠标滚轮有点打滑咋回事"},
        "user_statement",
        "s1",
    )
    engine.issues.append(
        "U-CHAT-1", iid, "feedback", {"text": "再帮我看看还有啥办法"}, "user_statement", "f1"
    )
    # 2) 纯读 get_proposal、写 evolution_runs、增改/驳回未发布草案、写中性权重、仅刷新语义标签
    assert store.get_proposal(published["id"])["status"] == "published"
    decode_calls = 0  # get_proposal 自身按主键反序列化单条，不应失效在线快照
    store.record_run(
        trigger="scheduled",
        use_llm=False,
        min_frequency=2,
        scanned_issues=1,
        scanned_events=2,
        weights_updated=0,
        proposals_created=0,
        proposals_updated=0,
        summary={},
    )
    _, extra_draft = store.upsert_proposal(
        fingerprint="mice:scroll_test",
        kind="new_solution",
        category="mice",
        target_knowledge_id=None,
        question="鼠标滚轮打滑排查",
        answer="换个长网页慢慢滚动测试，请勿拆机。",
        customer_reply="先换个网页慢慢滚动测试，不要拆开鼠标。",
        applicability="通用低风险",
        aliases=["滚轮打滑"],
        required_context=[],
        missing_information=[],
        evidence_summary=["滚轮打滑"],
        sample_count=1,
        metrics={},
    )
    store.review_proposal(
        extra_draft["id"],
        "update",
        edits={"customer_reply": "可以先换个普通网页试试滚轮，请勿拆机。"},
    )
    store.review_proposal(extra_draft["id"], "reject", review_note="样本不足")
    store.upsert_stat(
        knowledge_id="DEMO-KB-STAT",
        category="keyboards",
        title="键盘示例",
        advice_count=1,
        outcome_count=1,
        resolved_count=0,
        feedback_count=0,
        reopen_count=0,
        handoff_count=0,
        weight=1.0,
    )
    store.reconcile(
        knowledge_ids={"DEMO-KB-STAT"},
        fingerprints={published["fingerprint"]},
        labels={"digest-1": "键盘背光"},
    )
    decode_calls = 0
    assert repo.find(query).id == published["id"]
    assert store.online_snapshot("keyboards")[0][0].id == published["id"]
    assert decode_calls == 0

    # 3) 影响在线排序的有效权重变动必须立刻触发快照刷新。
    store.upsert_stat(
        knowledge_id="DEMO-KB-STAT",
        category="keyboards",
        title="键盘示例",
        advice_count=3,
        outcome_count=3,
        resolved_count=3,
        feedback_count=0,
        reopen_count=0,
        handoff_count=0,
        weight=1.25,
    )
    _, weights, _ = store.online_snapshot("keyboards")
    assert weights["DEMO-KB-STAT"] == 1.25
    assert decode_calls > 0

    # 4) 管理员改权重、改已发布正文必须立刻生效。
    decode_calls = 0
    store.reset_weight("DEMO-KB-STAT", weight=0.8, lock=True)
    assert store.weight_map()["DEMO-KB-STAT"] == 0.8
    assert decode_calls > 0

    store.review_proposal(
        published["id"],
        "update",
        edits={"customer_reply": "请先按 Fn+上方向键调亮背光，确认未开启省电模式，不要拆机。"},
    )
    decode_calls = 0
    assert "Fn+上方向键" in repo.find(query).customer_reply
    assert decode_calls > 0

    # 5) 跨实例回滚（模拟 CLI 或独立连接）通过 SQLite user_version 即时同步到原在线实例。
    other_store = EvolutionRepository(
        store.path, support_path=settings.support_path, min_users=settings.evolution_min_users
    )
    other_store.review_proposal(published["id"], "rollback", review_note="跨实例下线")
    assert repo.find(query) is None


def test_charging_overheat_classifies_and_prepends_safety_warning_on_handoff(tmp_path):
    """充电很烫/烫手/异常发热归入充电异常，否定表达不误判；转人工保留错误码且首位强提醒。"""
    from orderagent.evolution.engine import cluster_symptom
    from orderagent.support_symptoms import has_safety_risk_term, symptom_label
    from orderagent.tools.support_tools import SAFETY_HANDOFF_PREFIX

    # 1) 风险识别与症状归类：正向进入充电异常，否定表达不误判为风险。
    for risky in (
        "我的耳机充电的时候很烫。",
        "耳机充电烫手怎么办",
        "我这耳机异常发热",
        "耳机充电的时候发热",
        "没进水，但充电很烫",
    ):
        assert has_safety_risk_term(risky) is True
        assert symptom_label("headphones", risky) == "充电异常/续航衰减"
        assert cluster_symptom("headphones", risky)[0] == "充电异常/续航衰减"

    for safe in (
        "我的耳机不发烫，就是左耳没声音",
        "我的耳机没有异常发热，就是充不进电",
        "耳机充电不发热也不烫手，就是充不上电",
        "没有鼓包和异味，左耳没声音",
    ):
        assert has_safety_risk_term(safe) is False
    assert (
        symptom_label("headphones", "我的耳机不发烫，就是左耳没声音") == "单耳或整体无声音"
    )

    # 2) 两次反馈“充电的时候很烫”演化聚类进入充电异常，不落入“其他故障”模板追问。
    engine = build_engine(Settings(after_sales_db_path=tmp_path / "heat_evo.sqlite3"))
    for idx, text in enumerate(["我的耳机充电的时候很烫。", "我的耳机充电的时候很烫"]):
        engine.issues.append(
            f"U-HEAT-{idx}", None, "statement", {"text": text}, "user_statement", "q"
        )
    engine.run_evolution(min_frequency=2)
    (heat_draft,) = engine.evolution.list_proposals()
    assert "充电异常" in heat_draft["question"]
    assert "其他故障" not in heat_draft["question"]
    assert "停止" in heat_draft["customer_reply"]

    # 3) RAG_NO_APPLICABLE_RULE 转人工保留交接与错误码，且最终回复开头必带安全提醒。
    class NoRuleRag:
        def find(self, query):
            raise ValueError("RAG_NO_APPLICABLE_RULE")

    gw_rag = RecordingGateway()
    m_rag = ScriptedChatModel(
        responses=[
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "我的耳机充电的时候很烫。"},
                "h1",
            )
        ]
    )
    g_rag = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "heat_rag.sqlite3"),
        model=m_rag,
        handoff_gateway=gw_rag,
        support_repository=NoRuleRag(),
    )
    s_rag = g_rag.invoke(
        {"messages": [{"role": "user", "content": "我的耳机充电的时候很烫。"}]},
        config={"configurable": {"thread_id": "heat-rag"}},
        context=ToolContext(user_id="DEMO-U-004"),
    )
    assert s_rag["support_phase"] == "transferred"
    assert s_rag["support_error_code"] == "RAG_NO_APPLICABLE_RULE"
    assert s_rag["support_handoff"]["code"] == "RAG_NO_APPLICABLE_RULE"
    assert len(gw_rag.requests) == 1
    assert len(m_rag._requests) == 1  # 工具后确定性直出，不可被模型二次改写丢失
    assert s_rag["messages"][-1].text.startswith(SAFETY_HANDOFF_PREFIX)
    assert "不要拆机" in s_rag["messages"][-1].text
    assert "对接人工客服成功" in s_rag["messages"][-1].text

    # 4) 即使检索返回普通排查，安全风险也不放行普通排查，直接带安全提醒转人工。
    class UnsafeAdviceRepo:
        def find(self, query):
            return SupportKnowledge(
                id="UNSAFE-1",
                category="headphones",
                question="耳机充不进电",
                answer="换根普通线再充一小时。",
                customer_reply="换根线再充一小时试试。",
                applicability="通用低风险",
                source={"handling": "basic_troubleshooting"},
                data_origin="synthetic_test_fixture",
            )

    gw_block = RecordingGateway()
    m_block = ScriptedChatModel(
        responses=[
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "耳机充电烫手"},
                "h2",
            )
        ]
    )
    g_block = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "heat_block.sqlite3"),
        model=m_block,
        handoff_gateway=gw_block,
        support_repository=UnsafeAdviceRepo(),
    )
    s_block = g_block.invoke(
        {"messages": [{"role": "user", "content": "耳机充电烫手怎么办"}]},
        config={"configurable": {"thread_id": "heat-block"}},
        context=ToolContext(user_id="DEMO-U-004"),
    )
    assert s_block["support_phase"] == "transferred"
    assert len(gw_block.requests) == 1
    assert len(m_block._requests) == 1
    assert s_block["messages"][-1].text.startswith(SAFETY_HANDOFF_PREFIX)
    assert "再充一小时" not in s_block["messages"][-1].text

    # 5) 明确否定“不发烫”时，正常走低风险排查，不误触发安全转人工。
    gw_safe = RecordingGateway()
    g_safe = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "heat_safe.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {"category": "headphones", "issue": "我的耳机不发烫，就是左耳没声音"},
                    "h3",
                )
            ]
        ),
        handoff_gateway=gw_safe,
    )
    s_safe = g_safe.invoke(
        {"messages": [{"role": "user", "content": "我的耳机不发烫，就是左耳没声音"}]},
        config={"configurable": {"thread_id": "heat-safe"}},
        context=ToolContext(user_id="DEMO-U-004"),
    )
    assert s_safe["support_phase"] == "advised"
    assert not gw_safe.requests
    assert SAFETY_HANDOFF_PREFIX not in s_safe["messages"][-1].text


def test_same_problem_dedups_reworded_actions_and_asks_last_result_before_handoff(tmp_path):
    """同问题同操作换文案不复读；无新步骤且未反馈刚给结果时先简短问一次，确认都试过再转人工。"""
    from orderagent.repositories.support_repository import is_solution_attempted

    engine = build_engine(Settings(after_sales_db_path=tmp_path / "dedup.sqlite3"))
    for idx, text in enumerate(["我蓝牙耳机没声音了咋整", "蓝牙耳机一点声音都没有"]):
        engine.issues.append(
            f"U-DD-{idx}", None, "statement", {"text": text}, "user_statement", "q"
        )
    engine.run_evolution(min_frequency=2)
    (draft,) = engine.evolution.list_proposals()
    # 发布一条文案不同但操作完全相同（电量+重新配对+换设备）的独立经验。
    reworded_exp = engine.evolution.review_proposal(
        draft["id"],
        "publish",
        edits={
            "answer": (
                "先检查耳机电量是否充足，取消蓝牙配对后重新配对，"
                "再换另一台手机测一下。"
            ),
            "customer_reply": "先看耳机有没有电，删掉蓝牙记录重新配对，再换台手机测一下。",
        },
    )
    cloud_chunk = SimpleNamespace(
        id="RAG-HP-CLOUD-1",
        content="若蓝牙耳机没有声音，请先确认电量，重新配对，换设备测试。",
        document_name="HP_02_故障条件问答.md",
        similarity=0.92,
    )
    rag, events = _build_remote_rag(engine, [cloud_chunk])

    turn_calls = 0

    def selector_turns(messages):
        nonlocal turn_calls
        turn_calls += 1
        payload = json.loads(messages[1][1])
        if turn_calls == 1:
            return _select_candidate(
                "RAG-HP-CLOUD-1", reply="请先确认电量，重新配对，换设备测试。"
            )(messages)
        # 第 2、3 轮同问题时，换文案但同操作的独立经验绝不能进入候选。
        assert reworded_exp["id"] not in payload["evidence"]
        return RuleSelection(
            applicable=False,
            chunk_id="",
            paragraph_start=0,
            paragraph_end=0,
            handling="human",
            decision="not_applicable",
        )

    rag.selector.invoke.side_effect = selector_turns
    gw = RecordingGateway()
    model = ScriptedChatModel(
        responses=[
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "我的蓝牙耳机没有声音"},
                "t1",
            ),
            tool_call(
                "query_quality_support",
                {"category": "headphones", "issue": "我已经检查过声道平衡了，还是没有声音。"},
                "t2",
            ),
            tool_call(
                "query_quality_support",
                {
                    "category": "headphones",
                    "issue": "确认电量、重新配对和换设备我都试过了，还是没有声音",
                },
                "t3",
            ),
        ]
    )
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "dedup_agent.sqlite3"),
        model=model,
        handoff_gateway=gw,
        support_repository=rag,
    )
    cfg = {"configurable": {"thread_id": "dedup-same-hp"}}
    ctx = ToolContext(user_id="DEMO-U-004")

    # 第 1 轮：云端原文建议确认电量、重新配对、换设备测试。
    s1 = graph.invoke(
        {"messages": [{"role": "user", "content": "我的蓝牙耳机没有声音"}]},
        config=cfg,
        context=ctx,
    )
    assert s1["support_phase"] == "advised"
    assert "确认电量" in s1["messages"][-1].text
    assert not gw.requests

    # 第 2 轮：用户只说检查过声道平衡，未反馈刚给的排查结果 ->
    # 不复读，简短问一次结果，不直接转人工。
    s2 = graph.invoke(
        {"messages": [{"role": "user", "content": "我已经检查过声道平衡了，还是没有声音。"}]},
        config=cfg,
        context=ctx,
    )
    assert s2["support_phase"] == "awaiting_information"
    assert not gw.requests
    reply2 = s2["messages"][-1].text
    assert reply2.count("？") == 1
    assert "确认电量或供电" in reply2
    assert "取消配对后重连蓝牙" in reply2
    assert "换另一台设备" in reply2
    assert "声道平衡" not in reply2
    assert "之前建议里尚未确认" not in reply2
    assert "重新配对" not in reply2
    assert len(model._requests) == 2  # 无额外模型调用
    assert any(
        e["stage"] == "experience_linkage" and e["skip_reason"] == "already_attempted"
        for e in events
    )

    # 第 3 轮：用户明确反馈刚才步骤都已试过仍无声 -> 照旧升级转人工。
    s3 = graph.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "确认电量、重新配对和换设备我都试过了，还是没有声音",
                }
            ]
        },
        config=cfg,
        context=ctx,
    )
    assert s3["support_phase"] == "transferred"
    assert len(gw.requests) == 1

    # 同问题下仅建议声道平衡的经验，在用户已明确检查过声道平衡时也会跳过；
    # 含新步骤或无操作标签的定制文案不受影响。
    assert is_solution_attempted(
        "请先检查左右声道平衡是否居中。",
        ["请先确认电量，重新配对，换设备测试。"],
        user_statements=["我已经检查过声道平衡了，还是没有声音。"],
    )
    assert not is_solution_attempted(
        "请长按充电盒背部按钮10秒重置耳机。",
        ["请先确认电量，重新配对，换设备测试。"],
        user_statements=["我已经检查过声道平衡了，还是没有声音。"],
    )
    assert not is_solution_attempted(
        "请先确认系统输出设备选的是这副耳机。",
        ["请先确认电量，重新配对，换设备测试。"],
        user_statements=["我已经检查过声道平衡了，还是没有声音。"],
    )


def test_underperforming_optimization_draft_uses_clean_symptom_title_and_keeps_published(tmp_path):
    """自动生成的优化草案使用简明品类+症状标题，不截断回复句，保留目标 ID 且不动已发布经验。"""
    engine = build_engine(Settings(after_sales_db_path=tmp_path / "opt_title.sqlite3"))
    long_reply = (
        "如果播放设备支持左右声道平衡，请先检查是否偏向一侧，恢复居中后测试；"
        "若设备不支持或找不到该设置，请不要修改其他未知选项，直接转人工。"
    )
    for idx, text in enumerate(["我耳机左耳没有声音了咋整", "蓝牙耳机右边听不见怎么办"]):
        iid = engine.issues.append(
            f"U-OPT-{idx}", None, "statement", {"text": text}, "user_statement", "q"
        )
        engine.issues.append(
            f"U-OPT-{idx}",
            iid,
            "advice",
            {
                "knowledge_id": "RAG-HP-LONG",
                "category": "headphones",
                "text": long_reply,
                "customer_reply": long_reply,
            },
            "tool_result",
            "a",
        )
        engine.issues.append(
            f"U-OPT-{idx}", iid, "feedback", {"text": "试了没用"}, "user_statement", "f"
        )

    engine.run_evolution(min_frequency=2)
    opt_draft = next(
        p for p in engine.evolution.list_proposals() if p["target_knowledge_id"] == "RAG-HP-LONG"
    )
    assert opt_draft["kind"] == "optimize_existing"
    assert opt_draft["question"] == "耳机单耳或整体无声音排查优化"
    assert "请不" not in opt_draft["question"]
    assert all("请不" not in alias for alias in opt_draft["aliases"])
    stat = next(
        s for s in engine.evolution.list_stats() if s["knowledge_id"] == "RAG-HP-LONG"
    )
    assert stat["title"] == "耳机单耳或整体无声音"
    assert "请不" not in stat["title"]

    # 已发布经验在后续重跑演化时保持原审核标题、正文与目标 ID 不被覆盖。
    published = engine.evolution.review_proposal(
        opt_draft["id"],
        "publish",
        edits={"question": "管理员审定标题：耳机单侧无声排查"},
    )
    engine.run_evolution(min_frequency=2)
    reloaded = engine.evolution.get_proposal(published["id"])
    assert reloaded["status"] == "published"
    assert reloaded["question"] == "管理员审定标题：耳机单侧无声排查"
    assert reloaded["target_knowledge_id"] == "RAG-HP-LONG"
