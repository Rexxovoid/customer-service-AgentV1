"""Round 3 修复的黑盒回归测试。"""

from pydantic import BaseModel, Field

from orderagent.evolution.engine import DraftRefinement, EvolutionEngine
from orderagent.evolution.repository import EvolutionRepository
from orderagent.integrations.ragflow import RuleSelection
from orderagent.prompts.order_prompt import load_prompt
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.settings import Settings


class _JsonModeModel(BaseModel):
    """继承 BaseModel 的轻量模型替身，支持 model_copy 与 method='json_mode'。"""

    max_tokens: int = 512
    reasoning_effort: str | None = "high"
    extra_body: dict = Field(default_factory=dict)
    calls: list = Field(default_factory=list)

    def with_structured_output(self, schema, *, method=None):
        self.calls.append((schema, method, self.max_tokens, self.reasoning_effort, self.extra_body))

        class _Runnable:
            def invoke(self, prompt):
                return DraftRefinement(
                    question="耳机单耳突然没声音怎么排查？",
                    answer="请先检查手机或电脑的左右声道平衡，再取消蓝牙配对后重新连接测试。",
                    customer_reply="可以先看看设备里的左右声道平衡有没有偏，再取消配对重新连一下试试。",
                    aliases=["左耳没声音", "单耳没声"],
                    missing_information=[],
                )

        return _Runnable()


class _BaseModelNoJsonMode(BaseModel):
    """继承 BaseModel 但 with_structured_output 不接受 method= 参数时的回退替身。"""

    max_tokens: int = 256
    reasoning_effort: str | None = "medium"
    extra_body: dict = Field(default_factory=dict)
    calls: list = Field(default_factory=list)

    def with_structured_output(self, schema):
        self.calls.append((schema, self.max_tokens, self.reasoning_effort, self.extra_body))

        class _Runnable:
            def invoke(self, prompt):
                return DraftRefinement(
                    question="耳机单耳无声怎么处理？",
                    answer="请先重启蓝牙并检查左右声道平衡，必要时换另一台设备对比。",
                    customer_reply="可以先重启下蓝牙，看看左右声道平衡是不是居中。",
                    aliases=["单耳无声"],
                    missing_information=[],
                )

        return _Runnable()


class _LegacySignatureModel:
    """不支持 model_copy 且 with_structured_output 不接受 method= 参数的旧式模型替身。"""

    def __init__(self):
        self.calls = []

    def with_structured_output(self, schema):
        self.calls.append(schema)

        class _Runnable:
            def invoke(self, prompt):
                return DraftRefinement(
                    question="耳机左耳突然没声音怎么办？",
                    answer="请先确认耳机电量充足，并重置充电盒后重新配对，若无改善可换设备对比。",
                    customer_reply="可以先给耳机充会儿电，长按充电盒重置后再重新配对试试看。",
                    aliases=["左耳听不见", "耳机一边没声"],
                    missing_information=[],
                )

        return _Runnable()


# ---------- 1. evolution/engine.py: 跳过 EVO-* 优化草案 + 保留 Tier 1 权重调优 ----------


def test_run_evolution_skips_evo_optimize_proposals_but_updates_tier1_weights(tmp_path):
    issues = IssueRepository(tmp_path / "chat.sqlite3")
    evo = EvolutionRepository(tmp_path / "experience.sqlite3", min_users=2)

    colloquial_queries = [
        "我刚买的耳机左耳突然没声音了",
        "刚才试了重新配对还是左耳没声，右耳正常",
    ]
    for idx, query in enumerate(colloquial_queries):
        uid = f"U-EVO-{idx}"
        iid = issues.append(uid, None, "statement", {"text": query}, "user_statement", f"s-{idx}")
        issues.append(
            uid,
            iid,
            "advice",
            {"knowledge_id": "EVO-DEAD0001", "category": "headphones", "text": "先重启蓝牙"},
            "tool_result",
            f"a-{idx}",
        )
        issues.append(
            uid,
            iid,
            "feedback",
            {"text": "按你说的试了还是没声音"},
            "user_statement",
            f"f-{idx}",
        )
        issues.append(
            uid,
            iid,
            "handoff",
            {"text": "一直没解决，帮我转人工客服"},
            "tool_result",
            f"h-{idx}",
        )

    engine = EvolutionEngine(issues, evo, support_knowledge_path=Settings().support_path)
    result = engine.run_evolution(min_frequency=2, use_llm=False)
    assert result["run"]["weights_updated"] >= 1

    stats = {s["knowledge_id"]: s for s in evo.list_stats()}
    assert "EVO-DEAD0001" in stats
    assert stats["EVO-DEAD0001"]["weight"] < 1.0
    assert stats["EVO-DEAD0001"]["feedback_count"] == 2
    assert stats["EVO-DEAD0001"]["handoff_count"] == 2

    proposals = evo.list_proposals()
    assert not any(
        p["kind"] == "optimize_existing"
        or p["target_knowledge_id"] == "EVO-DEAD0001"
        or p["fingerprint"].startswith("optimize:EVO-")
        for p in proposals
    )


# ---------- 2. evolution/engine.py: _structured_model json_mode 与回退 ----------


def test_structured_model_and_refine_draft_json_mode_and_fallback(tmp_path):
    issues = IssueRepository(tmp_path / "chat.sqlite3")
    evo = EvolutionRepository(tmp_path / "experience.sqlite3")

    # 模式一：支持 model_copy 与 method="json_mode"
    json_model = _JsonModeModel(max_tokens=512, reasoning_effort="high", extra_body={"foo": "bar"})
    engine_json = EvolutionEngine(issues, evo, model=json_model)
    draft_json = {
        "question": "原模板标题",
        "answer": "原模板方案内容足够长，供后续替换。",
        "customer_reply": "原模板口语回复足够长，供后续替换。",
        "aliases": ["左边没声"],
        "missing_information": [],
    }
    refinement_json = {"attempted": 0, "succeeded": 0}
    engine_json._refine_draft(
        draft_json,
        kind="new_solution",
        category_name="耳机",
        topic="单耳或整体无声音",
        samples=["我刚买的耳机左耳突然没声音了"],
        stats={"issue_count": 2},
        refinement=refinement_json,
    )
    assert refinement_json == {"attempted": 1, "succeeded": 1}
    assert json_model.max_tokens == 512
    assert json_model.reasoning_effort == "high"
    assert json_model.extra_body == {"foo": "bar"}
    assert json_model.calls == [
        (
            DraftRefinement,
            "json_mode",
            2048,
            None,
            {"foo": "bar", "thinking": {"type": "disabled"}},
        )
    ]
    assert draft_json["question"] == "耳机单耳突然没声音怎么排查？"
    assert "单耳没声" in draft_json["aliases"]

    # 模式二：BaseModel 子类但 with_structured_output 不支持 method= 时自动回退
    no_json_model = _BaseModelNoJsonMode()
    engine_no_json = EvolutionEngine(issues, evo, model=no_json_model)
    draft_no_json = {
        "question": "原模板标题",
        "answer": "原模板方案内容足够长，供后续替换。",
        "customer_reply": "原模板口语回复足够长，供后续替换。",
        "aliases": ["左边没声"],
        "missing_information": [],
    }
    refinement_no_json = {"attempted": 0, "succeeded": 0}
    engine_no_json._refine_draft(
        draft_no_json,
        kind="new_solution",
        category_name="耳机",
        topic="单耳或整体无声音",
        samples=["我刚买的耳机左耳突然没声音了"],
        stats={"issue_count": 2},
        refinement=refinement_no_json,
    )
    assert refinement_no_json == {"attempted": 1, "succeeded": 1}
    assert no_json_model.calls == [
        (
            DraftRefinement,
            2048,
            None,
            {"thinking": {"type": "disabled"}},
        )
    ]
    assert draft_no_json["question"] == "耳机单耳无声怎么处理？"

    # 模式三：非 BaseModel 替身/Mock 跳过 model_copy 并直接调用 with_structured_output(schema)
    legacy_model = _LegacySignatureModel()
    engine_legacy = EvolutionEngine(issues, evo, model=legacy_model)
    draft_legacy = {
        "question": "原模板标题",
        "answer": "原模板方案内容足够长，供后续替换。",
        "customer_reply": "原模板口语回复足够长，供后续替换。",
        "aliases": ["左边没声"],
        "missing_information": [],
    }
    refinement_legacy = {"attempted": 0, "succeeded": 0}
    engine_legacy._refine_draft(
        draft_legacy,
        kind="new_solution",
        category_name="耳机",
        topic="单耳或整体无声音",
        samples=["我刚买的耳机左耳突然没声音了"],
        stats={"issue_count": 2},
        refinement=refinement_legacy,
    )
    assert refinement_legacy == {"attempted": 1, "succeeded": 1}
    assert legacy_model.calls == [DraftRefinement]
    assert draft_legacy["question"] == "耳机左耳突然没声音怎么办？"
    assert "左耳听不见" in draft_legacy["aliases"]


# ---------- 3. integrations/ragflow.py & prompts/order_prompt.yaml ----------


def test_rule_selection_decision_schema_and_prompt_alignment():
    desc = RuleSelection.model_fields["decision"].description or ""
    for token in ("applicable", "missing_information", "clarify", "human"):
        assert token in desc

    prompt = load_prompt("rag_selection_prompt")
    for token in (
        "basic_troubleshooting",
        "return_eligible",
        "decision=applicable",
        "decision=missing_information",
        "handling=clarify",
        "human",
    ):
        assert token in prompt
