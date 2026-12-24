"""Codex R3 实机复测 RAG 稳定性、退货原文/日期校验与延迟回归测试（全部采用口语化中文提问）。"""

import json
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.output_parsers import PydanticOutputParser
from openai import LengthFinishReasonError
from openai.types.chat import ChatCompletion
from pydantic import ValidationError

from orderagent.agents.agent_factory import create_order_agent
from orderagent.integrations.ragflow import (
    RagflowKnowledge,
    RuleSelection,
    _can_use_fast_return_selector,
    _try_recover_raw_selection,
)
from orderagent.prompts.order_prompt import load_prompt
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.schemas.support_schema import SupportQuery
from orderagent.settings import Settings
from orderagent.tools.support_tools import (
    FLAG_NO_RULE_CLARIFIED,
    POST_CLARIFY_GENERAL_REASON,
    QualityAction,
    QualityDecisionContext,
    decide_quality_action,
)
from tests.fake_chat_model import ScriptedChatModel, tool_call
from tests.test_codex_r2_return_fixes import HP_ORDER, KB_ORDER, MS_ORDER, _build_graph, _say
from tests.test_ragflow_after_sales import FakeRagClient, Selector
from tests.test_support_tools import RecordingGateway

NOW = datetime.fromisoformat("2026-10-23T12:00:00+08:00")
USER = ToolContext(user_id="DEMO-U-004")

KB_POLICY_CHUNK = (
    "## R01 · 无理由退货适用范围\n\n"
    "网络生活消费购买的键盘在签收次日起七日内且商品完好、无定制等法定例外时，"
    "支持核对后进入待确认并提供模拟退货入口。"
)
MOUSE_CLARIFY_CHUNK = (
    "## RAG-MS-K-0001 · 鼠标左键失灵\n\n"
    "需先确认鼠标连接方式（有线、USB/2.4G接收器或蓝牙）后再给出对应安全排查步骤。"
)


def _make_repo(chunks, *, selector, fast_selector=None):
    repo = object.__new__(RagflowKnowledge)
    client = FakeRagClient()
    client.retrieve = lambda **kwargs: chunks
    repo.client = client
    repo.dataset_name = "售后规则知识库"
    repo.assistant_name = "售后助手"
    repo.selector = selector
    repo.fast_selector = fast_selector
    return repo


def _length_error() -> LengthFinishReasonError:
    completion = ChatCompletion(
        id="r3-trunc",
        created=0,
        model="deepseek-chat",
        object="chat.completion",
        choices=[
            {
                "index": 0,
                "finish_reason": "length",
                "message": {"role": "assistant", "content": '{"applicable":'},
            }
        ],
        usage={"prompt_tokens": 120, "completion_tokens": 4096, "total_tokens": 4216},
    )
    return LengthFinishReasonError(completion=completion)


# =====================================================================
# R3-1A: RAG_SELECTION_TRUNCATED（E66-4-1）安全单次非思考兜底
# =====================================================================


def test_r3_truncation_length_error_falls_back_once_to_fast_selector_with_strict_evidence():
    """E66-4-1 回归：思考模式因 LengthFinishReasonError 截断时，安全单次切非思考并严守证据校验。"""
    chunks = [
        SimpleNamespace(
            id="kb-r01",
            document_name="00_售后规则依据与能力边界.md",
            content=KB_POLICY_CHUNK,
        )
    ]
    thinking_selector = Mock()
    thinking_selector.invoke.side_effect = _length_error()
    fast_selector = Mock()
    fast_selector.invoke.return_value = RuleSelection(
        applicable=True,
        chunk_id="kb-r01",
        paragraph_start=1,
        paragraph_end=2,
        handling="return_eligible",
        decision="applicable",
    )
    repo = _make_repo(chunks, selector=thinking_selector, fast_selector=fast_selector)
    events = []
    repo._diagnostic = events.append

    # 裸退货查询（无 reported_facts）先走 thinking selector，截断后单次兜底 fast_selector 成功。
    kb = repo.find(
        SupportQuery(
            category="keyboards",
            task="return",
            issue="退货规则与适用条件：用户报告：手感不喜欢",
        )
    )
    assert kb is not None
    assert kb.id == "kb-r01"
    assert kb.source["handling"] == "return_eligible"
    assert thinking_selector.invoke.call_count == 1
    assert fast_selector.invoke.call_count == 1
    assert any(
        e.get("stage") == "selection_truncation_fallback"
        and e.get("fallback_thinking") == "disabled"
        for e in events
    )
    metrics = next(e for e in events if e.get("stage") == "selection_metrics")
    assert metrics["selection_thinking"] == "disabled"


def test_r3_truncation_finish_reason_length_raw_falls_back_and_still_rejects_bad_evidence():
    """finish_reason=length 的截断 raw 解析失败同样单次兜底；兜底产出非法证据仍严格拒斥。"""
    chunks = [
        SimpleNamespace(
            id="kb-r01",
            document_name="00_售后规则依据与能力边界.md",
            content=KB_POLICY_CHUNK,
        )
    ]
    truncated_raw = AIMessage(
        content='{"applicable": true, "chunk_id": "kb-r01"',
        response_metadata={"finish_reason": "length"},
    )
    try:
        PydanticOutputParser(pydantic_object=RuleSelection).parse(truncated_raw.content)
    except Exception as exc:
        parse_err = exc

    thinking_selector = Mock()
    thinking_selector.invoke.return_value = {
        "raw": truncated_raw,
        "parsed": None,
        "parsing_error": parse_err,
    }

    # 1) 兜底返回非法分块 ID -> 仍严格抛出 RAG_EVIDENCE_INVALID，不放松证据校验。
    bad_fast = Mock()
    bad_fast.invoke.return_value = RuleSelection(
        applicable=True,
        chunk_id="fabricated-chunk",
        paragraph_start=1,
        paragraph_end=1,
        handling="return_eligible",
        decision="applicable",
    )
    repo_bad = _make_repo(chunks, selector=thinking_selector, fast_selector=bad_fast)
    with pytest.raises(ValueError, match="RAG_EVIDENCE_INVALID"):
        repo_bad.find(
            SupportQuery(
                category="keyboards",
                task="return_policy",
                issue="退货规则与适用条件：键盘不想要了能七天无理由吗？",
            )
        )
    assert thinking_selector.invoke.call_count == 1
    assert bad_fast.invoke.call_count == 1

    # 2) fast_selector 也截断 -> 仍严格抛出 RAG_SELECTION_TRUNCATED（仅重试 1 次）。
    trunc_fast = Mock()
    trunc_fast.invoke.side_effect = _length_error()
    repo_both = _make_repo(chunks, selector=thinking_selector, fast_selector=trunc_fast)
    with pytest.raises(ValueError, match="RAG_SELECTION_TRUNCATED"):
        repo_both.find(
            SupportQuery(
                category="keyboards",
                task="return_policy",
                issue="退货规则与适用条件：键盘不想要了能七天无理由吗？",
            )
        )
    assert trunc_fast.invoke.call_count == 1

    # 3) fast_selector 为 None（例如显式开启 ragflow_quality_thinking）-> 直接抛截断码。
    repo_no_fast = _make_repo(chunks, selector=thinking_selector, fast_selector=None)
    with pytest.raises(ValueError, match="RAG_SELECTION_TRUNCATED"):
        repo_no_fast.find(
            SupportQuery(
                category="keyboards",
                task="return_policy",
                issue="退货规则与适用条件：键盘不想要了能七天无理由吗？",
            )
        )


# =====================================================================
# R3-1B: RAG_SELECTION_ERROR / OutputParserException 健壮恢复（E53-5-1）
# =====================================================================


@pytest.mark.parametrize(
    "raw_text,expected_handling,expected_decision,expected_slot",
    [
        # 字面字符串 "null" / "none" + 良性解释字段 "reason"
        (
            json.dumps(
                {
                    "applicable": True,
                    "chunk_id": "ms-c1",
                    "paragraph_start": 1,
                    "paragraph_end": 2,
                    "handling": "clarify",
                    "decision": "missing_information",
                    "missing_information": ["你的鼠标是有线、USB接收器还是蓝牙连接的？"],
                    "last_advice_feedback": "null",
                    "clarifying_slot": "连接方式",
                    "reason": "缺少鼠标连接方式",
                },
                ensure_ascii=False,
            ),
            "clarify",
            "missing_information",
            "connection",
        ),
        # decision/handling 笔误互换 + 尾逗号
        (
            "{\n"
            '  "applicable": true,\n'
            '  "chunk_id": "ms-c1",\n'
            '  "paragraph_start": 1,\n'
            '  "paragraph_end": 2,\n'
            '  "handling": "missing_information",\n'
            '  "decision": "clarify",\n'
            '  "missing_information": [{"question": "鼠标怎么连电脑的？"}],\n'
            '  "clarifying_slot": "connection_type",\n'
            "}",
            "clarify",
            "missing_information",
            "connection",
        ),
        # 单元素数组包裹 + applicable=false 缺省 handling
        (
            json.dumps(
                [
                    {
                        "applicable": False,
                        "decision": "missing_information",
                        "missing_information": ["你的鼠标是用有线、接收器还是蓝牙连的？"],
                        "clarifying_slot": "connection_mode",
                        "explanation": "未说明连接方式",
                    }
                ],
                ensure_ascii=False,
            ),
            "human",
            "missing_information",
            "connection",
        ),
        # applicable=true 但 chunk_id 为空、paragraph 为 null 的缺信息澄清
        (
            json.dumps(
                {
                    "applicable": True,
                    "chunk_id": None,
                    "paragraph_start": None,
                    "paragraph_end": None,
                    "handling": "clarify",
                    "decision": "missing_information",
                    "missing_information": ["鼠标是USB有线还是接收器还是蓝牙？"],
                    "clarifying_slot": "null",
                },
                ensure_ascii=False,
            ),
            "clarify",
            "missing_information",
            None,
        ),
    ],
)
def test_r3_e53_5_1_raw_selection_recovery_handles_deepseek_json_quirks(
    raw_text, expected_handling, expected_decision, expected_slot
):
    """E53-5-1 回归：受控恢复 DeepSeek json_mode 常见格式毛刺，避免误报 RAG_SELECTION_ERROR。"""
    recovered = _try_recover_raw_selection(raw_text)
    assert recovered is not None
    assert recovered.handling == expected_handling
    assert recovered.decision == expected_decision
    assert recovered.clarifying_slot == expected_slot


@pytest.mark.parametrize(
    "bad_raw",
    [
        '{"applicable":not-json}',
        json.dumps(
            {
                "applicable": True,
                "chunk_id": "ms-c1",
                "paragraph_start": 1,
                "paragraph_end": 1,
                "handling": "invalid-value",
            }
        ),
        json.dumps(
            {
                "applicable": True,
                "chunk_id": "ms-c1",
                "paragraph_start": 1,
                "paragraph_end": 1,
                "handling": "clarify",
                "missing_information": 123,
            }
        ),
        json.dumps(
            {
                "applicable": True,
                "chunk_id": "ms-c1",
                "paragraph_start": 1,
                "paragraph_end": 1,
                "handling": "clarify",
                "unexpected_injected_key": "forbidden",
            }
        ),
    ],
)
def test_r3_raw_selection_recovery_preserves_strict_rejection_invariants(bad_raw):
    """严格边界：非法 JSON、未知 handling 枚举、错误字段类型与未白名单额外键仍严格拒绝。"""
    assert _try_recover_raw_selection(bad_raw) is None
    with pytest.raises(ValidationError):
        RuleSelection.model_validate(
            {
                "applicable": True,
                "chunk_id": "ms-c1",
                "paragraph_start": 1,
                "paragraph_end": 1,
                "handling": "clarify",
                "reason": "direct validation must remain extra=forbid",
            }
        )


# =====================================================================
# R3-1C: 鼠标左键失灵 decision=missing_information 无有效规则时补问含蓝牙（E53-3-1）
# =====================================================================


@pytest.mark.parametrize(
    "selector_output",
    [
        # E53-3-1 实机复现模式 1：applicable=false + decision=missing_information（无缺项问句）
        RuleSelection(
            applicable=False,
            chunk_id="",
            paragraph_start=0,
            paragraph_end=0,
            handling="human",
            decision="missing_information",
            missing_information=[],
        ),
        # 模式 2：applicable=false + decision=missing_information + 遗漏蓝牙的问句
        RuleSelection(
            applicable=False,
            chunk_id="",
            paragraph_start=0,
            paragraph_end=0,
            handling="human",
            decision="missing_information",
            missing_information=["鼠标是有线USB还是USB接收器连接的？"],
        ),
        # 模式 3：applicable=true + decision=missing_information + clarify + 空 chunk_id/0..0
        RuleSelection(
            applicable=True,
            chunk_id="",
            paragraph_start=0,
            paragraph_end=0,
            handling="clarify",
            decision="missing_information",
            missing_information=["请问鼠标是有线还是接收器连接的？"],
        ),
    ],
)
def test_r3_e53_3_1_mouse_missing_information_without_chunk_clarifies_with_bluetooth(
    tmp_path, selector_output
):
    """E53-3-1 回归：选规标 missing_information 但无有效分块时先补问（含蓝牙），不误转人工。"""
    user_msg = "我的电脑是Windows 11，鼠标左键失灵了，先怎么检查？连接方式我还没说明。"
    chunks = [
        SimpleNamespace(
            id="ms-k1",
            document_name="MS_02_故障条件问答.md",
            content=MOUSE_CLARIFY_CHUNK,
        )
    ]
    repo = _make_repo(chunks, selector=Selector(selector_output))
    gw = RecordingGateway()
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "e53_r3.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {
                        "category": "mice",
                        "issue": "鼠标左键失灵",
                        "environment": "Windows 11",
                    },
                )
            ]
        ),
        handoff_gateway=gw,
        support_repository=repo,
        issue_repository=IssueRepository(tmp_path / "e53_r3_chat.sqlite3"),
    )
    state = graph.invoke(
        {"messages": [HumanMessage(content=user_msg, id="e53-r3-m1")]},
        config={"configurable": {"thread_id": "e53-r3-thread"}},
        context=ToolContext(user_id=USER.user_id, conversation_id="conv-e53-r3"),
    )
    assert state["support_phase"] == "awaiting_information"
    assert not gw.requests
    reply = state["messages"][-1].text
    assert "蓝牙" in reply and "有线" in reply and "接收器" in reply
    tmsg = next(
        m
        for m in state["messages"]
        if isinstance(m, ToolMessage) and m.name == "query_quality_support"
    )
    assert tmsg.artifact["data"]["code"] == "RAG_NO_APPLICABLE_RULE"


def test_r3_missing_information_still_respects_once_cap_and_safety_and_conflict_handoff():
    """防循环与安全不变式：已补问过 1 次、含安全风险、或 conflict/unreliable 均须立即转人工。"""
    user_msg = "我的电脑是Windows 11，鼠标左键失灵了，先怎么检查？"
    # 1) 第二轮仍无规则（已带 FLAG_NO_RULE_CLARIFIED）-> 立即转人工
    d_second = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice", issue="鼠标左键失灵", environment="Windows 11 蓝牙"
            ),
            effective_env="Windows 11 蓝牙",
            latest_user="我是蓝牙连电脑的",
            flags=frozenset({FLAG_NO_RULE_CLARIFIED}),
            asked_questions=("这款鼠标目前是通过有线、2.4G/USB 接收器还是蓝牙连接的？",),
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="missing_information",
        )
    )
    assert d_second.action == QualityAction.HANDOFF
    assert POST_CLARIFY_GENERAL_REASON in d_second.reason

    # 2) 含安全风险 -> 即使 decision=missing_information 也绝不补问，立即转人工
    d_risk = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(category="mice", issue="鼠标充电发烫还有焦味"),
            latest_user="鼠标充电发烫还有焦味",
            safety_risk=True,
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="missing_information",
        )
    )
    assert d_risk.action == QualityAction.HANDOFF
    assert d_risk.safety_risk is True

    # 3) conflict / unreliable / None -> 仍立即转人工
    for bad_decision in ("conflict", "unreliable", None):
        d_bad = decide_quality_action(
            QualityDecisionContext(
                retrieved=True,
                query=SupportQuery(category="mice", issue="鼠标左键失灵", environment="Windows 11"),
                latest_user=user_msg,
                retrieval_error_code="RAG_NO_APPLICABLE_RULE",
                rag_decision=bad_decision,
            )
        )
        assert d_bad.action == QualityAction.HANDOFF


# =====================================================================
# R3-1D: 退货检索锚词与 00_售后规则 保底晋升（E50-10-1 & date-10）
# =====================================================================


def test_r3_return_retrieval_anchors_no_reason_scope_and_promotes_general_policy_chunk():
    """E50-10-1/date-10 回归：5 条窄场景分块挤占前五时，自动将 00_售后规则 通用规则晋升入前五。"""
    narrow_chunks = [
        SimpleNamespace(
            id=f"kb-scene-{i}",
            document_name="KB_03_售后规则场景_01.md",
            content=f"## 窄场景 {i}\n\n特定例外情景描述。",
        )
        for i in range(1, 6)
    ]
    general_chunk = SimpleNamespace(
        id="general-r01",
        document_name="00_售后规则依据与能力边界.md",
        content=KB_POLICY_CHUNK,
    )
    captured_questions: list[str] = []
    seen_evidence_ids: list[list[str]] = []

    class _CrowdedPolicyClient(FakeRagClient):
        def retrieve(self, **kwargs):
            captured_questions.append(kwargs["question"])
            return [*narrow_chunks, general_chunk]

    def _select(messages):
        payload = json.loads(messages[1][1])
        seen_evidence_ids.append(list(payload["evidence"]))
        return RuleSelection(
            applicable=True,
            chunk_id="general-r01",
            paragraph_start=1,
            paragraph_end=2,
            handling="return_eligible",
            decision="applicable",
        )

    repo = object.__new__(RagflowKnowledge)
    repo.client = _CrowdedPolicyClient()
    repo.dataset_name = "售后规则知识库"
    repo.assistant_name = "售后助手"
    repo.selector = SimpleNamespace(invoke=_select)

    kb = repo.find(
        SupportQuery(
            category="keyboards",
            task="return",
            issue="退货规则与适用条件：用户报告：手感不喜欢",
            environment="Razer - DeathStalker Ultimate Gaming Keyboard - Black",
        )
    )
    assert kb is not None and kb.id == "general-r01"
    assert "无理由退货适用范围" in captured_questions[0]
    assert "DeathStalker" not in captured_questions[0]
    assert len(seen_evidence_ids[0]) == 5
    assert "general-r01" in seen_evidence_ids[0]


# =====================================================================
# R3-2: 复杂退货原文校验（E66-3-1 purchase_date & date-6 wear）+ 日期一致性
# =====================================================================


@pytest.mark.parametrize(
    "missing_purchase_fact",
    [
        {"field": "purchase_date", "value": "", "status": "missing", "quote": ""},
        {"field": "purchase_date", "value": "未提供", "status": "missing", "quote": "未提供"},
        {
            "field": "purchase_date",
            "value": "未说明",
            "status": "missing",
            "quote": "用户未提供购买日期",
        },
    ],
)
def test_r3_e66_3_1_unquoted_missing_purchase_date_does_not_fail_unsupported_fact(
    tmp_path, missing_purchase_fact
):
    """E66-3-1：未提购买日期而模型附 status=missing 占位项时跳过，不误报原文失败。"""
    e66_t1 = (
        f"订单{KB_ORDER}商品KB-P-0004，我明确申请退货，原因是手感不喜欢。"
        "昨天签收今天提出，配件齐全无磨损，未激活未维修，非定制且购买时没有确认例外。"
        "请先核对不要执行。"
    )
    graph, _ = _build_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": KB_ORDER,
                    "target_product_id": "KB-P-0004",
                    "reason": "手感不喜欢",
                    "turn_kind": "request",
                    "reported_facts": [
                        missing_purchase_fact,
                        {
                            "field": "receipt_date",
                            "value": "昨天签收",
                            "status": "explicit",
                            "quote": "昨天签收",
                        },
                        {
                            "field": "notice_date",
                            "value": "今天提出",
                            "status": "explicit",
                            "quote": "今天提出",
                        },
                        {
                            "field": "condition",
                            "value": "配件齐全无磨损",
                            "status": "explicit",
                            "quote": "配件齐全无磨损",
                        },
                        {
                            "field": "activation",
                            "value": "未激活",
                            "status": "explicit",
                            "quote": "未激活未维修",
                        },
                        {
                            "field": "exception",
                            "value": "非定制",
                            "status": "explicit",
                            "quote": "非定制",
                        },
                        {
                            "field": "exception_acknowledgement",
                            "value": "购买时没有确认例外",
                            "status": "explicit",
                            "quote": "购买时没有确认例外",
                        },
                    ],
                },
            )
        ],
    )
    res = _say(graph, e66_t1)
    assert res["return_stage"] == "awaiting_confirmation"
    assert res["return_result"].get("code") is None
    assert "purchase_date" not in res["return_reported_facts"]
    assert any(
        d.get("field") == "purchase_date" and d.get("change") == "skipped_missing_fact"
        for d in res["return_fact_diagnostics"]
    )


@pytest.mark.parametrize(
    "wear_quote,wear_value",
    [
        ("无外观磨损", "无外观磨损"),
        ("配件齐全，无外观磨损", "无磨损"),
        ("没有磨损", "没有磨损"),
        ("无使用磨损", "无使用磨损"),
    ],
)
def test_r3_date_6_wear_paraphrased_quote_grounds_to_verbatim_clause_and_allows_change(
    tmp_path, wear_quote, wear_value
):
    """date-6 实机复现：原文“配件齐全无磨损”而模型误填“无外观磨损”等时，同极性锚定用户逐字原文。"""
    date6_t1 = (
        f"订单{KB_ORDER}商品KB-P-0004，我明确申请退货，原因是手感不喜欢。"
        "2026年10月20日签收，2026年10月21日提出，配件齐全无磨损，未激活未维修，"
        "非定制且购买时没有确认例外。请先核对不要执行。"
    )
    date6_t2 = (
        "还是这笔键盘订单，这次退货原因从手感不喜欢改成空格键不响应，先重新核对规则，再让我确认。"
    )
    graph, _ = _build_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": KB_ORDER,
                    "target_product_id": "KB-P-0004",
                    "reason": "手感不喜欢",
                    "turn_kind": "request",
                    "reported_facts": [
                        # 同步验证公历格式 quote 偏差（2026-10-20签收 -> 2026年10月20日签收）
                        {
                            "field": "receipt_date",
                            "value": "2026-10-20",
                            "status": "explicit",
                            "quote": "2026-10-20签收",
                        },
                        {
                            "field": "notice_date",
                            "value": "2026-10-21",
                            "status": "explicit",
                            "quote": "2026年10月21日提出",
                        },
                        {
                            "field": "wear",
                            "value": wear_value,
                            "status": "explicit",
                            "quote": wear_quote,
                        },
                        {
                            "field": "activation",
                            "value": "未激活",
                            "status": "explicit",
                            "quote": "未激活未维修",
                        },
                        {
                            "field": "exception",
                            "value": "非定制",
                            "status": "explicit",
                            "quote": "不是定制",
                        },
                        {
                            "field": "exception_acknowledgement",
                            "value": "未确认例外",
                            "status": "explicit",
                            "quote": "购买时未确认例外",
                        },
                    ],
                },
            ),
            tool_call(
                "handle_return",
                {
                    "order_id": KB_ORDER,
                    "target_product_id": "KB-P-0004",
                    "reason": "空格键不响应",
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reason_update": "replace",
                    "reason_quote": "这次退货原因从手感不喜欢改成空格键不响应",
                },
            ),
        ],
    )
    t1 = _say(graph, date6_t1)
    assert t1["return_stage"] == "awaiting_confirmation"
    assert t1["return_result"].get("code") is None
    facts = t1["return_reported_facts"]
    # 全部落盘用户真实逐字原文，绝不保存模型改写字样。
    assert facts["wear"]["quote"] == "配件齐全无磨损"
    assert facts["wear"]["value"] in {"无磨损", "配件齐全无磨损"}
    assert facts["wear"]["value"] in date6_t1
    assert facts["receipt_date"]["quote"] == "2026年10月20日签收"
    assert facts["receipt_date"]["value"] == "2026-10-20"
    assert facts["exception"]["quote"] == "非定制且购买时没有确认例外"

    t2 = _say(graph, date6_t2)
    assert t2["return_stage"] == "awaiting_confirmation"
    assert t2["return_reason"] == "空格键不响应"


def test_r3_relative_date_synonym_and_month_day_inferred_year_stay_consistent(tmp_path):
    """昨日↔昨天 quote 同义词与“10月20日签收”臆测年份回退均保持确定性一致，绝不存假年份。"""
    # 1) 用户说“昨天签收今天提出”，模型写 quote=“昨日签收” -> 精准锚定到“昨天签收”
    g1, _ = _build_graph(
        tmp_path,
        db_name="r3_rel.sqlite3",
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": KB_ORDER,
                    "target_product_id": "KB-P-0004",
                    "reason": "手感不喜欢",
                    "turn_kind": "request",
                    "reported_facts": [
                        {
                            "field": "receipt_date",
                            "value": "昨日签收",
                            "status": "explicit",
                            "quote": "昨日签收",
                        },
                        {
                            "field": "notice_date",
                            "value": "今日提出",
                            "status": "explicit",
                            "quote": "今日提出",
                        },
                    ],
                },
            )
        ],
    )
    r1 = _say(g1, f"订单{KB_ORDER}键盘手感不喜欢想退货，昨天签收今天提出。")
    assert r1["return_stage"] == "awaiting_confirmation"
    assert r1["return_reported_facts"]["receipt_date"]["quote"] == "昨天签收"
    assert r1["return_reported_facts"]["notice_date"]["quote"] == "今天提出"

    # 2) 同分句重复相对词“昨天签收昨天提出”也能精准定位到“昨天提出”
    g_dup, _ = _build_graph(
        tmp_path,
        db_name="r3_rel_dup.sqlite3",
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": KB_ORDER,
                    "target_product_id": "KB-P-0004",
                    "reason": "手感不喜欢",
                    "turn_kind": "request",
                    "reported_facts": [
                        {
                            "field": "receipt_date",
                            "value": "昨日签收",
                            "status": "explicit",
                            "quote": "昨日签收",
                        },
                        {
                            "field": "notice_date",
                            "value": "昨日提出",
                            "status": "explicit",
                            "quote": "昨日提出",
                        },
                    ],
                },
            )
        ],
    )
    r_dup = _say(g_dup, f"订单{KB_ORDER}键盘手感不喜欢想退货，昨天签收昨天提出。")
    assert r_dup["return_stage"] == "awaiting_confirmation"
    assert r_dup["return_reported_facts"]["receipt_date"]["quote"] == "昨天签收"
    assert r_dup["return_reported_facts"]["notice_date"]["quote"] == "昨天提出"

    # 3) 用户说“10月20日签收”，模型臆测“2026-10-20” -> 回退保存原文“10月20日签收”
    g2, _ = _build_graph(
        tmp_path,
        db_name="r3_md.sqlite3",
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": HP_ORDER,
                    "target_product_id": "HP-P-0004",
                    "reason": "戴着不舒服",
                    "turn_kind": "request",
                    "reported_facts": [
                        {
                            "field": "receipt_date",
                            "value": "2026-10-20",
                            "status": "explicit",
                            "quote": "10月20日签收",
                        }
                    ],
                },
            )
        ],
    )
    r2 = _say(g2, f"我网购的耳机{HP_ORDER}戴着不舒服想退货，10月20日签收，配件都齐。")
    assert r2["return_stage"] == "awaiting_confirmation"
    assert r2["return_reported_facts"]["receipt_date"]["value"] == "10月20日签收"


@pytest.mark.parametrize(
    "user_text,bad_fact,expected_label",
    [
        # 极性反转：原文有明显磨损，模型编造 quote="无外观磨损" -> 严格拒绝！
        (
            f"订单{KB_ORDER}键盘手感不喜欢想退货，外壳有明显外观磨损。",
            {"field": "wear", "value": "无磨损", "status": "explicit", "quote": "无外观磨损"},
            "使用磨损情况",
        ),
        # 原文根本没提磨损，模型硬塞 quote="无外观磨损" -> 严格拒绝！
        (
            f"订单{KB_ORDER}键盘手感不喜欢想退货，配件齐全，未激活未维修。",
            {"field": "wear", "value": "无磨损", "status": "explicit", "quote": "无外观磨损"},
            "使用磨损情况",
        ),
        # 时间倒挂“今天签收昨天提出”，模型错把“昨天提出”锚成“昨日签收” -> 严格拒绝！
        (
            f"订单{KB_ORDER}键盘手感不喜欢想退货，今天签收昨天提出。",
            {
                "field": "receipt_date",
                "value": "昨日签收",
                "status": "explicit",
                "quote": "昨日签收",
            },
            "签收时间",
        ),
        # 跨角色：原文只有“2026年10月18日下单”，不能冒充签收日期 -> 严格拒绝！
        (
            f"订单{KB_ORDER}键盘手感不喜欢想退货，2026年10月18日下单的。",
            {
                "field": "receipt_date",
                "value": "2026-10-18",
                "status": "explicit",
                "quote": "2026-10-18签收",
            },
            "签收时间",
        ),
        # status=missing 但夹带具体日期数字 -> 不得跳过，严格拒绝！
        (
            f"订单{KB_ORDER}键盘手感不喜欢想退货，昨天签收。",
            {
                "field": "purchase_date",
                "value": "2026-10-18",
                "status": "missing",
                "quote": "2026-10-18购买",
            },
            "购买时间",
        ),
        # 混合公历+相对日：下单日不得冒充签收日
        (
            f"订单{KB_ORDER}键盘手感不喜欢想退货，2026年10月20日下单昨天签收。",
            {
                "field": "receipt_date",
                "value": "2026-10-20",
                "status": "explicit",
                "quote": "2026-10-20签收",
            },
            "签收时间",
        ),
        # 混合公历+相对日：今天提出不得冒充今日签收
        (
            f"订单{KB_ORDER}键盘手感不喜欢想退货，2026年10月20日签收今天提出。",
            {
                "field": "receipt_date",
                "value": "今日签收",
                "status": "explicit",
                "quote": "今日签收",
            },
            "签收时间",
        ),
        # 紧邻双公历日期：不得用回看窗口把 10月20日的“签收”偷给 10月21日
        (
            f"订单{KB_ORDER}键盘手感不喜欢想退货，2026年10月20日签收2026年10月21日提出。",
            {
                "field": "receipt_date",
                "value": "2026-10-21",
                "status": "explicit",
                "quote": "2026-10-21签收",
            },
            "签收时间",
        ),
        # 否定日期角色（还没签收 / 未签收 / 没收到）绝不能捏造签收日期
        (
            f"订单{KB_ORDER}键盘不想买了想退货，2026年10月20日下单还没签收。",
            {
                "field": "receipt_date",
                "value": "2026-10-20",
                "status": "explicit",
                "quote": "2026-10-20签收",
            },
            "签收时间",
        ),
        (
            f"订单{KB_ORDER}键盘不想买了想退货，昨天买了还没签收。",
            {
                "field": "receipt_date",
                "value": "昨日签收",
                "status": "explicit",
                "quote": "昨日签收",
            },
            "签收时间",
        ),
        # 跨分句极性矛盾：“配件齐全，但修过一次”绝不能放行“配件齐全未维修”
        (
            f"订单{KB_ORDER}键盘手感不喜欢想退货，配件齐全，但修过一次。",
            {
                "field": "condition",
                "value": "配件齐全未维修",
                "status": "explicit",
                "quote": "配件齐全未维修",
            },
            "商品状态",
        ),
    ],
)
def test_r3_anti_fabrication_invariants_reject_and_name_specific_field(
    tmp_path, user_text, bad_fact, expected_label
):
    """防编造与提示清晰度：极性反转、凭空编造、错配日期均严拒，并向用户点明具体缺失字段名。"""
    graph, _ = _build_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": KB_ORDER,
                    "reason": "手感不喜欢",
                    "turn_kind": "request",
                    "reported_facts": [bad_fact],
                },
            )
        ],
    )
    res = _say(graph, user_text)
    assert res["return_stage"] == "collecting"
    assert res["return_result"]["code"] == "UNSUPPORTED_USER_FACT"
    assert expected_label in res["messages"][-1].text
    assert expected_label in res["return_result"]["missing_fields"]


# =====================================================================
# R3-3: 复杂退货延迟优化（常规显式结构化退货走 fast_selector，复杂/风险保思考）
# =====================================================================


def test_r3_structured_clean_return_uses_fast_selector_while_risky_or_bare_keeps_thinking():
    """常规显式退货（E50/E58/E66/date-*）走非思考 fast_selector 降延迟；复杂或风险保留思考。"""
    clean_e66_query = SupportQuery(
        category="keyboards",
        task="return",
        issue="退货规则与适用条件：用户报告：手感不喜欢",
        environment="Razer - DeathStalker Ultimate Gaming Keyboard - Black",
        reported_facts=[
            {
                "field": "receipt_date",
                "value": "2026-10-20",
                "status": "explicit",
                "quote": "2026年10月20日签收",
            },
            {
                "field": "notice_date",
                "value": "2026-10-21",
                "status": "explicit",
                "quote": "2026年10月21日提出",
            },
            {
                "field": "wear",
                "value": "配件齐全无磨损",
                "status": "explicit",
                "quote": "配件齐全无磨损",
            },
            {
                "field": "activation",
                "value": "未激活未维修",
                "status": "explicit",
                "quote": "未激活未维修",
            },
            {"field": "exception", "value": "非定制", "status": "explicit", "quote": "非定制"},
            {
                "field": "exception_acknowledgement",
                "value": "购买时没有确认例外",
                "status": "explicit",
                "quote": "购买时没有确认例外",
            },
        ],
        original_statements=[
            f"订单{KB_ORDER}商品KB-P-0004，我明确申请退货，原因是手感不喜欢。2026年10月20日签收，2026年10月21日提出，配件齐全无磨损，未激活未维修，非定制且购买时没有确认例外。请先核对不要执行。"
        ],
    )
    assert _can_use_fast_return_selector(clean_e66_query) is True

    # E50 实机句（“购买时未确认不适用无理由”）同样走快速选规
    clean_e50_query = SupportQuery(
        category="headphones",
        task="return",
        issue="退货规则与适用条件：用户报告：佩戴不舒服",
        reported_facts=[
            {
                "field": "receipt_date",
                "value": "昨日签收",
                "status": "explicit",
                "quote": "昨日签收",
            },
            {
                "field": "notice_date",
                "value": "今天提出",
                "status": "explicit",
                "quote": "今天提出",
            },
            {
                "field": "wear",
                "value": "配件齐全无外观磨损",
                "status": "explicit",
                "quote": "配件齐全无外观磨损",
            },
            {"field": "exception", "value": "不是定制", "status": "explicit", "quote": "不是定制"},
            {
                "field": "exception_acknowledgement",
                "value": "购买时未确认不适用无理由",
                "status": "explicit",
                "quote": "购买时未确认不适用无理由",
            },
        ],
    )
    assert _can_use_fast_return_selector(clean_e50_query) is True

    # 验证真实 RagflowKnowledge.find 走 fast_selector 而非思考 selector
    chunks = [
        SimpleNamespace(
            id="kb-r01",
            document_name="00_售后规则依据与能力边界.md",
            content=KB_POLICY_CHUNK,
        )
    ]
    thinking_selector = Mock()
    fast_selector = Mock()
    fast_selector.invoke.return_value = RuleSelection(
        applicable=True,
        chunk_id="kb-r01",
        paragraph_start=1,
        paragraph_end=2,
        handling="return_eligible",
        decision="applicable",
    )
    repo = _make_repo(chunks, selector=thinking_selector, fast_selector=fast_selector)
    events = []
    repo._diagnostic = events.append
    kb = repo.find(clean_e66_query)
    assert kb is not None and kb.id == "kb-r01"
    assert fast_selector.invoke.call_count == 1
    assert thinking_selector.invoke.call_count == 0
    metrics = next(e for e in events if e.get("stage") == "selection_metrics")
    assert metrics["selection_thinking"] == "disabled"


@pytest.mark.parametrize(
    "query",
    [
        # 1) 裸退货（无结构化 reported_facts）-> 保持思考模式
        SupportQuery(category="headphones", task="return", issue="这个耳机能退吗"),
        # 2) 退货规则咨询 -> 保持思考模式
        SupportQuery(
            category="headphones",
            task="return_policy",
            issue="退货规则与适用条件：拆封查验能退吗？",
            reported_facts=[
                {"field": "wear", "value": "无磨损", "status": "explicit", "quote": "无磨损"}
            ],
        ),
        # 3) 超过 7 天公历跨度 -> 保持思考模式
        SupportQuery(
            category="mice",
            task="return",
            issue="退货规则与适用条件：用户报告：握着不舒服",
            reported_facts=[
                {
                    "field": "receipt_date",
                    "value": "2026-10-01",
                    "status": "explicit",
                    "quote": "2026-10-01签收",
                },
                {
                    "field": "notice_date",
                    "value": "2026-10-20",
                    "status": "explicit",
                    "quote": "2026-10-20提出",
                },
            ],
        ),
        # 4) 定制刻字例外 -> 保持思考模式
        SupportQuery(
            category="keyboards",
            task="return",
            issue="退货规则与适用条件：用户报告：手感不喜欢",
            reported_facts=[
                {
                    "field": "exception",
                    "value": "是定制刻字款",
                    "status": "explicit",
                    "quote": "是定制刻字款",
                }
            ],
        ),
        # 5) 含安全风险词 -> 保持思考模式
        SupportQuery(
            category="headphones",
            task="return",
            issue="退货规则与适用条件：用户报告：充电特别烫有焦味",
            reported_facts=[
                {
                    "field": "symptom",
                    "value": "充电特别烫有焦味",
                    "status": "explicit",
                    "quote": "充电特别烫有焦味",
                }
            ],
        ),
        # 6) 有外观磨损 -> 保持思考模式
        SupportQuery(
            category="mice",
            task="return",
            issue="退货规则与适用条件：用户报告：握着不舒服",
            reported_facts=[
                {
                    "field": "wear",
                    "value": "有明显磨损",
                    "status": "explicit",
                    "quote": "有明显磨损",
                }
            ],
        ),
        # 7) 含店铺承诺 -> 保持思考模式
        SupportQuery(
            category="headphones",
            task="return",
            issue="退货规则与适用条件：用户报告：佩戴不舒服",
            reported_facts=[
                {
                    "field": "store_promise",
                    "value": "店铺承诺30天可退",
                    "status": "explicit",
                    "quote": "店铺承诺30天可退",
                }
            ],
        ),
        # 8) 未被提取到 reported_facts 但出现在 original_statements 的中文超期/阻断词 -> 保持思考
        SupportQuery(
            category="keyboards",
            task="return",
            issue="退货规则与适用条件：用户报告：手感不喜欢",
            reported_facts=[
                {
                    "field": "wear",
                    "value": "配件齐全无磨损",
                    "status": "explicit",
                    "quote": "配件齐全无磨损",
                }
            ],
            original_statements=["这把键盘签收十天前了，配件齐全无磨损，我想退货。"],
        ),
        # 9) 原话出现中文数字“八天/十五天”或未提取的“刻字定制” -> 保持思考模式
        SupportQuery(
            category="keyboards",
            task="return",
            issue="退货规则与适用条件：用户报告：手感不喜欢",
            reported_facts=[
                {
                    "field": "receipt_date",
                    "value": "昨天签收",
                    "status": "explicit",
                    "quote": "昨天签收",
                }
            ],
            original_statements=["这把键盘是刻字定制款，昨天签收的，手感不喜欢想退货。"],
        ),
    ],
)
def test_r3_complex_or_disqualifying_returns_keep_thinking_selector(query):
    """复杂例外、超七天、定制、有磨损、安全风险、店铺承诺与规则咨询必须保持思考模式。"""
    assert _can_use_fast_return_selector(query) is False


def test_r3_prompts_sync_anc_return_and_strict_json_constraints():
    """验证提示词同步 @r3-presales-cards-fixer 的 ANC 强化及 R3 退货/选规约束。"""
    sys_prompt = load_prompt("order_system_prompt")
    rag_prompt = load_prompt("rag_selection_prompt")
    assert 'use_cases填"主动降噪"并原样保留query_text' in sys_prompt
    assert "绝不填status=missing或空quote" in sys_prompt
    assert "请先核对不要执行" in rag_prompt
    assert "模拟年份如2026年" in rag_prompt
    assert "禁止添加reason/explanation等额外字段" in rag_prompt
    assert MS_ORDER in f"订单{MS_ORDER}"
