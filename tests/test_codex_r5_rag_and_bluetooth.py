"""Codex R5 实机复测回归测试：fast_selector 恢复加固、蓝牙鼠标知识缺口转人工与 .gitignore 放行。

全部采用口语化中文业务提问与离线内存/本地夹具，不访问外网、DeepSeek 或真实 RAGFlow。
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import ValidationError

from orderagent.agents.agent_factory import create_order_agent
from orderagent.integrations.ragflow import (
    RagflowKnowledge,
    RuleSelection,
    _can_use_fast_return_selector,
    _try_recover_raw_selection,
)
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.schemas.support_schema import SupportKnowledge, SupportQuery
from orderagent.settings import Settings
from orderagent.support_symptoms import has_positive_bluetooth_connection
from orderagent.tools.support_tools import (
    BLUETOOTH_MOUSE_NO_RULE_REASON,
    FLAG_NO_RULE_CLARIFIED,
    POST_CLARIFY_GENERAL_REASON,
    SAFETY_HANDOFF_PREFIX,
    QualityAction,
    QualityDecisionContext,
    decide_quality_action,
)
from orderagent.web_routes.diagnostics import summarize_rag
from tests.fake_chat_model import ScriptedChatModel, tool_call
from tests.test_ragflow_after_sales import FakeRagClient
from tests.test_support_tools import RecordingGateway

USER = ToolContext(user_id="DEMO-U-004")

POLICY_CHUNK = (
    "## R01 · 无理由退货适用范围与质量退货区分\n\n"
    "网络生活消费购买的耳机、鼠标、键盘在签收次日起七日内且商品完好、无定制等法定例外时，"
    "支持核对后进入待确认并提供模拟退货入口；补充故障症状或改按质量原因申请同样支持待确认。"
)
USB_ONLY_MOUSE_REPLY = (
    "先拔下鼠标稍等再插回，换一个电脑USB端口；若经过集线器，改为直连电脑。"
    "此步骤仅适用于USB有线鼠标或USB接收器，不能保证解决左键硬件故障。"
)
BT_PAIRING_REPLY = (
    "在 Windows 蓝牙设置里删除该鼠标的旧配对记录，确认鼠标电量充足后重新配对连接试试。"
)


def _make_rag_repo(chunks, *, selector, fast_selector=None):
    repo = object.__new__(RagflowKnowledge)
    client = FakeRagClient()
    client.retrieve = lambda **kwargs: chunks
    repo.client = client
    repo.dataset_name = "售后规则知识库"
    repo.assistant_name = "售后助手"
    repo.selector = selector
    repo.fast_selector = fast_selector
    repo.selection_effort = "low"
    return repo


def _raw_error_response(raw_text: str, *, finish_reason: str = "stop") -> dict:
    try:
        PydanticOutputParser(pydantic_object=RuleSelection).parse(raw_text)
    except Exception as exc:
        parsing_error = exc
    else:
        raise AssertionError("expected PydanticOutputParser to fail on test fixture")
    return {
        "raw": AIMessage(
            content=raw_text,
            response_metadata={"finish_reason": finish_reason, "model_name": "deepseek-chat"},
            usage_metadata={"input_tokens": 130, "output_tokens": 50, "total_tokens": 180},
        ),
        "parsed": None,
        "parsing_error": parsing_error,
    }


def _clean_return_query(reason: str = "键盘敲起来不顺手") -> SupportQuery:
    return SupportQuery(
        category="keyboards",
        task="return",
        issue=f"退货规则与适用条件：用户报告：{reason}",
        reported_facts=[
            {
                "field": "receipt_date",
                "value": "昨天到的",
                "status": "explicit",
                "quote": "昨天到的",
            },
            {
                "field": "notice_date",
                "value": "今天找你退",
                "status": "explicit",
                "quote": "今天找你退",
            },
            {
                "field": "wear",
                "value": "东西都在，也没磕没碰",
                "status": "explicit",
                "quote": "东西都在，也没磕没碰",
            },
            {
                "field": "activation",
                "value": "没激活没修过",
                "status": "explicit",
                "quote": "没激活没修过",
            },
            {
                "field": "exception",
                "value": "买的普通款",
                "status": "explicit",
                "quote": "买的普通款",
            },
            {
                "field": "exception_acknowledgement",
                "value": "下单也没勾过啥不让退的",
                "status": "explicit",
                "quote": "下单也没勾过啥不让退的",
            },
        ],
        original_statements=[
            "昨天到的，今天找你退，东西都在，也没磕没碰。没激活没修过，买的普通款，下单也没勾过啥不让退的。"
        ],
    )


# =====================================================================
# 1. fast_selector 解析恢复加固（R5 21/169 parser_error 根因修复）
# =====================================================================


@pytest.mark.parametrize(
    "raw_text,expected_handling,expected_decision",
    [
        # 1) R5 实机确证根因：DeepSeek json_mode 误输出顶层 "quality": null
        (
            '{"applicable":true,"chunk_id":"pol-r01","paragraph_start":1,"paragraph_end":2,'
            '"handling":"return_eligible","missing_information":[],"decision":"applicable",'
            '"customer_reply":"","quality":null}',
            "return_eligible",
            "applicable",
        ),
        # 2) "quality": {} / "not_applicable" / false / "quality_fields": null
        (
            '{"applicable":true,"chunk_id":"pol-r01","paragraph_start":1,"paragraph_end":2,'
            '"handling":"return_eligible","missing_information":[],"decision":"applicable",'
            '"customer_reply":"","quality":{},"quality_fields":null,"quality_optional":[]}',
            "return_eligible",
            "applicable",
        ),
        # 3) 缺信息澄清返回同样携带 "quality": null（对应 talk-14-M1 collecting 触发）
        (
            '{"applicable":true,"chunk_id":"pol-r01","paragraph_start":1,"paragraph_end":2,'
            '"handling":"clarify","missing_information":["您是哪天签收的？"],'
            '"decision":"missing_information","customer_reply":"","quality":null}',
            "clarify",
            "missing_information",
        ),
        # 4) 外层单键包装 {"result": {...}} + UTF-8 BOM + 大小写/空白枚举 + 浮点整数段落
        (
            '\ufeff{"result":{"applicable":true,"chunk_id":"pol-r01",'
            '"paragraph_start":1.0,"paragraph_end":2.0,'
            '"handling":" Return_Eligible ","decision":" APPLICABLE ",'
            '"missing_information":{},"customer_reply":[],"quality":"not_applicable"}}',
            "return_eligible",
            "applicable",
        ),
        # 5) {"RuleSelection": {...}} 包装 + paragraph_range 字符串起止段 + 尾随逗号
        (
            '{"RuleSelection":{"applicable":true,"chunk_id":"pol-r01",'
            '"paragraph_range":"P1-P2","handling":"return_eligible",'
            '"decision":"applicable","missing_information":[],}}',
            "return_eligible",
            "applicable",
        ),
        # 6) 4 个质量可选字段被嵌套在 "quality" 对象下（return 场景空值同样可恢复）
        (
            '{"applicable":true,"chunk_id":"pol-r01","paragraph_start":1,"paragraph_end":2,'
            '"handling":"return_eligible","decision":"applicable","missing_information":[],'
            '"customer_reply":"","quality":{"last_advice_feedback":null,'
            '"unconfirmed_steps":[],"clarifying_question":"","clarifying_slot":null}}',
            "return_eligible",
            "applicable",
        ),
    ],
)
def test_r5_fast_selector_recovers_quality_null_and_wrapper_in_single_call(
    raw_text, expected_handling, expected_decision
):
    """R5 实机复现的 "quality": null 及常见非思考 JSON 毛刺在进程内单次恢复，零额外思考调用。"""
    chunks = [
        SimpleNamespace(
            id="pol-r01",
            document_name="00_售后规则依据与能力边界.md",
            content=POLICY_CHUNK,
        )
    ]
    fast_selector = Mock()
    fast_selector.invoke.return_value = _raw_error_response(raw_text)
    thinking_selector = Mock()
    repo = _make_rag_repo(chunks, selector=thinking_selector, fast_selector=fast_selector)
    events = []
    repo._diagnostic = events.append

    query = _clean_return_query()
    assert _can_use_fast_return_selector(query) is True
    kb = repo.find(query)
    assert kb is not None
    assert kb.id == "pol-r01"
    assert kb.source["handling"] == expected_handling
    assert kb.answer == POLICY_CHUNK
    assert fast_selector.invoke.call_count == 1
    assert thinking_selector.invoke.call_count == 0
    metrics = next(e for e in events if e.get("stage") == "selection_metrics")
    assert metrics["selector_tier"] == "fast"
    assert metrics["raw_recovered"] is True
    assert metrics["fallback_used"] is False
    selected = next(e for e in events if e.get("stage") == "selected")
    assert selected["selection"]["decision"] == expected_decision


def test_r5_recover_unwraps_nested_quality_optional_fields_and_discards_overlong_clarify():
    """嵌套在 quality 下的合法 4 项可选字段会被安全提升；超长 clarifying_question 置空不截断。"""
    nested_quality = json.dumps(
        {
            "applicable": False,
            "chunk_id": None,
            "paragraph_start": "",
            "paragraph_end": "null",
            "handling": "human",
            "decision": "not_applicable",
            "missing_information": [],
            "customer_reply": "",
            "quality": {
                "last_advice_feedback": "partially_tried",
                "unconfirmed_steps": [{"step": "换个USB口"}, {"name": "重插接收器"}],
                "clarifying_question": "请问这款鼠标是什么连接方式？",
                "clarifying_slot": "连接方式",
            },
        },
        ensure_ascii=False,
    )
    recovered = _try_recover_raw_selection(nested_quality)
    assert recovered is not None
    assert recovered.applicable is False
    assert recovered.paragraph_start == 0
    assert recovered.paragraph_end == 0
    assert recovered.last_advice_feedback == "partially_tried"
    assert recovered.unconfirmed_steps == ["换个USB口", "重插接收器"]
    assert recovered.clarifying_question == "请问这款鼠标是什么连接方式？"
    assert recovered.clarifying_slot == "connection"

    # 顶层字段优先，不被 quality 子对象覆盖
    precedence = json.dumps(
        {
            "applicable": False,
            "chunk_id": "",
            "paragraph_start": 0,
            "paragraph_end": 0,
            "handling": "human",
            "decision": "not_applicable",
            "clarifying_slot": "system",
            "quality": {"clarifying_slot": "connection"},
        },
        ensure_ascii=False,
    )
    recovered_prec = _try_recover_raw_selection(precedence)
    assert recovered_prec is not None
    assert recovered_prec.clarifying_slot == "system"

    # 超过 200 字的 clarifying_question 直接清空，避免触发 10s 降级且绝不展示半截问句
    overlong = json.dumps(
        {
            "applicable": False,
            "chunk_id": "",
            "paragraph_start": 0,
            "paragraph_end": 0,
            "handling": "human",
            "decision": "not_applicable",
            "clarifying_question": "请问" + "很多补充说明" * 40 + "？",
            "clarifying_slot": "model",
        },
        ensure_ascii=False,
    )
    recovered_long = _try_recover_raw_selection(overlong)
    assert recovered_long is not None
    assert recovered_long.clarifying_question == ""
    assert recovered_long.clarifying_slot is None


@pytest.mark.parametrize(
    "bad_payload",
    [
        # 1) quality 对象夹带未声明键 -> 严禁放行
        {
            "applicable": True,
            "chunk_id": "pol-r01",
            "paragraph_start": 1,
            "paragraph_end": 2,
            "handling": "return_eligible",
            "decision": "applicable",
            "quality": {"evil_key": "must_fail"},
        },
        # 2) quality 为任意非空字符串或数字 -> 严禁放行
        {
            "applicable": True,
            "chunk_id": "pol-r01",
            "paragraph_start": 1,
            "paragraph_end": 2,
            "handling": "return_eligible",
            "decision": "applicable",
            "quality": "arbitrary_text",
        },
        {
            "applicable": True,
            "chunk_id": "pol-r01",
            "paragraph_start": 1,
            "paragraph_end": 2,
            "handling": "return_eligible",
            "decision": "applicable",
            "quality": 123,
        },
        # 3) 未知顶层键或未知外层包装 -> 严禁放行
        {
            "applicable": True,
            "chunk_id": "pol-r01",
            "paragraph_start": 1,
            "paragraph_end": 2,
            "handling": "return_eligible",
            "decision": "applicable",
            "unexpected_field": "nope",
        },
        {
            "unknown_wrapper": {
                "applicable": True,
                "chunk_id": "pol-r01",
                "paragraph_start": 1,
                "paragraph_end": 2,
                "handling": "return_eligible",
                "decision": "applicable",
            }
        },
        # 4) 非整数浮点段落 / 倒序 paragraph_range / 非法枚举 -> 严禁放行
        {
            "applicable": True,
            "chunk_id": "pol-r01",
            "paragraph_start": 1.5,
            "paragraph_end": 2,
            "handling": "return_eligible",
            "decision": "applicable",
        },
        {
            "applicable": True,
            "chunk_id": "pol-r01",
            "paragraph_range": "3-1",
            "handling": "return_eligible",
            "decision": "applicable",
        },
        {
            "applicable": True,
            "chunk_id": "pol-r01",
            "paragraph_start": 1,
            "paragraph_end": 2,
            "handling": "invalid-value",
            "decision": "applicable",
        },
    ],
)
def test_r5_recovery_keeps_strict_rejection_for_unknown_keys_and_invalid_values(bad_payload):
    """非白名单键、畸形 quality 值、非整数段号、倒序范围和非法枚举仍必须严格拒绝。"""
    assert _try_recover_raw_selection(json.dumps(bad_payload, ensure_ascii=False)) is None


def test_r5_direct_rule_selection_still_enforces_extra_forbid_and_strict_bounds():
    """RuleSelection 直接实例化维持 extra='forbid'、strict int 与 max_length=200 不变。"""
    with pytest.raises(ValidationError):
        RuleSelection.model_validate(
            {
                "applicable": True,
                "chunk_id": "pol-r01",
                "paragraph_start": 1,
                "paragraph_end": 2,
                "handling": "return_eligible",
                "decision": "applicable",
                "quality": None,
            }
        )
    with pytest.raises(ValidationError):
        RuleSelection.model_validate(
            {
                "applicable": True,
                "chunk_id": "pol-r01",
                "paragraph_start": 1.0,
                "paragraph_end": 2,
                "handling": "return_eligible",
                "decision": "applicable",
            }
        )
    with pytest.raises(ValidationError):
        RuleSelection(
            applicable=False,
            chunk_id="",
            paragraph_start=0,
            paragraph_end=0,
            handling="human",
            clarifying_question="问" * 201,
        )


def test_r5_ungrounded_chunk_after_quality_null_recovery_still_raises_evidence_invalid():
    """恢复 "quality": null 后仍走完整分块/原文校验，编造 chunk_id 必抛 RAG_EVIDENCE_INVALID。"""
    chunks = [
        SimpleNamespace(
            id="pol-r01",
            document_name="00_售后规则依据与能力边界.md",
            content=POLICY_CHUNK,
        )
    ]
    fabricated = (
        '{"applicable":true,"chunk_id":"fake-chunk-999","paragraph_start":1,"paragraph_end":2,'
        '"handling":"return_eligible","missing_information":[],"decision":"applicable",'
        '"customer_reply":"","quality":null}'
    )
    fast_selector = Mock()
    fast_selector.invoke.return_value = _raw_error_response(fabricated)
    thinking_selector = Mock()
    repo = _make_rag_repo(chunks, selector=thinking_selector, fast_selector=fast_selector)

    with pytest.raises(ValueError, match="RAG_EVIDENCE_INVALID"):
        repo.find(_clean_return_query())
    assert fast_selector.invoke.call_count == 1
    assert thinking_selector.invoke.call_count == 0


# =====================================================================
# 2. 蓝牙鼠标知识缺口透明转人工与诊断（Case B，严格遵循 SUP-06 不编造步骤）
# =====================================================================


@pytest.mark.parametrize(
    "text,expected",
    [
        ("蓝牙连的，没有小接头。", True),
        ("我看了下，是蓝牙配对的。", True),
        ("我的蓝牙鼠标左键点不动了，电脑win11，咋弄？", True),
        ("win11，左键突然失灵了，没插线，也没插那个小头，蓝牙连的啊。", True),
        ("不是有线，是通过蓝牙连着电脑的", True),
        ("我的是 Windows 11，鼠标左键没反应，确定不是蓝牙的，还要告诉你啥？", False),
        ("这款鼠标不带蓝牙，排除了蓝牙连接", False),
        ("我还没说是不是蓝牙的", False),
        ("我用的有线鼠标，win11，左键点了没用咋办", False),
        ("鼠标左边按了没反应啊，我是win11，电脑上插了个小接收器。", False),
    ],
)
def test_r5_has_positive_bluetooth_connection_boundaries(text, expected):
    """核验正向蓝牙连接判定，排除“不是蓝牙/排除了蓝牙/是不是蓝牙/有线/接收器”等非蓝牙表述。"""
    assert has_positive_bluetooth_connection(text) is expected


def test_r5_bluetooth_mouse_left_click_kb_gap_handoff_transparent_and_no_hallucination(tmp_path):
    """复现 mouse-11..16（首句直说蓝牙 & 先问连接再答蓝牙）：诚实转人工且明确区分 USB 排查。"""
    usb_kb = SupportKnowledge(
        id="RAG-MS-K-LEFT-001",
        category="mice",
        question="鼠标左键没有反应",
        answer="Windows USB鼠标：拔下后稍等再插回，换电脑USB端口；经过集线器时改为直连电脑。",
        customer_reply=USB_ONLY_MOUSE_REPLY,
        applicability="Windows 10/11电脑的USB有线鼠标或USB接收器；不是蓝牙专用说明。",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )

    class RealKbGapMouseRepo:
        """模拟真实 RAGFlow KB 现状：有线/接收器命中 LEFT-001，蓝牙左键无适用规则。"""

        def find(self, query):
            combined = " ".join([query.issue, query.environment, *query.original_statements])
            if has_positive_bluetooth_connection(combined):
                err = ValueError("RAG_NO_APPLICABLE_RULE")
                err.rag_decision = "not_applicable"
                raise err
            return usb_kb

    # --- 入口 A（m4-1 / m7-1）：首句直接说明蓝牙鼠标左键失灵 -> 诚实转人工并透明说明知识缺口 ---
    gw_direct = RecordingGateway()
    g_direct = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "bt_direct.db"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {
                        "category": "mice",
                        "issue": "左键点不动了",
                        "environment": "Windows 11 蓝牙",
                    },
                )
            ]
        ),
        handoff_gateway=gw_direct,
        support_repository=RealKbGapMouseRepo(),
        issue_repository=IssueRepository(tmp_path / "bt_direct_chat.db"),
    )
    direct = g_direct.invoke(
        {
            "messages": [
                HumanMessage(
                    content="我的蓝牙鼠标左键点不动了，电脑win11，咋弄？", id="m4-1"
                )
            ]
        },
        config={"configurable": {"thread_id": "t-r5-bt-direct"}},
        context=ToolContext(user_id=USER.user_id, conversation_id="conv-r5-bt-direct"),
    )
    assert direct["support_phase"] == "transferred"
    assert direct["support_error_code"] == "RAG_NO_APPLICABLE_RULE"
    assert len(gw_direct.requests) == 1
    assert BLUETOOTH_MOUSE_NO_RULE_REASON in gw_direct.requests[0].reason
    reply_direct = direct["messages"][-1].text
    assert "知识库暂未覆盖蓝牙鼠标该故障的自助排查步骤" in reply_direct
    assert "不套用USB鼠标排查" in reply_direct
    assert "拔下" not in reply_direct and "重新配对" not in reply_direct

    # --- 入口 B（m0-1 -> m0-2）：首句未说明连接先三模补问，次轮答蓝牙后透明说明已核对并转人工 ---
    gw_two = RecordingGateway()
    g_two = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "bt_two.db"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {"category": "mice", "issue": "左键点了没反应", "environment": "Windows 11"},
                ),
                tool_call(
                    "query_quality_support",
                    {
                        "category": "mice",
                        "issue": "左键点了没反应",
                        "environment": "蓝牙",
                        "is_question": False,
                    },
                ),
            ]
        ),
        handoff_gateway=gw_two,
        support_repository=RealKbGapMouseRepo(),
        issue_repository=IssueRepository(tmp_path / "bt_two_chat.db"),
    )
    cfg_two = {"configurable": {"thread_id": "t-r5-bt-two"}}
    ctx_two = ToolContext(user_id=USER.user_id, conversation_id="conv-r5-bt-two")
    t1 = g_two.invoke(
        {
            "messages": [
                HumanMessage(
                    content="我这鼠标咋回事啊，左边点了跟没点一样，电脑是win11", id="m0-1"
                )
            ]
        },
        config=cfg_two,
        context=ctx_two,
    )
    assert t1["support_phase"] == "awaiting_information"
    assert "有线" in t1["messages"][-1].text
    assert "接收器" in t1["messages"][-1].text
    assert "蓝牙" in t1["messages"][-1].text
    assert not gw_two.requests

    t2 = g_two.invoke(
        {"messages": [HumanMessage(content="蓝牙连的，没有小接头。", id="m0-2")]},
        config=cfg_two,
        context=ctx_two,
    )
    assert t2["support_phase"] == "transferred"
    assert t2["support_error_code"] == "RAG_NO_APPLICABLE_RULE"
    assert len(gw_two.requests) == 1
    assert POST_CLARIFY_GENERAL_REASON in gw_two.requests[0].reason
    assert BLUETOOTH_MOUSE_NO_RULE_REASON in gw_two.requests[0].reason
    reply_t2 = t2["messages"][-1].text
    assert "已核对您补充的信息" in reply_t2
    assert "知识库暂未覆盖蓝牙鼠标该故障的自助排查步骤" in reply_t2
    assert "不套用USB鼠标排查" in reply_t2
    assert "无需重复描述" in reply_t2
    assert "拔下" not in reply_t2 and "重新配对" not in reply_t2

    # --- 入口 C（对照）：有线鼠标仍直接返回 USB 排查，不受影响 ---
    gw_wired = RecordingGateway()
    g_wired = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "wired.db"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {
                        "category": "mice",
                        "issue": "左键点了没用",
                        "environment": "Windows 11 有线",
                    },
                )
            ]
        ),
        handoff_gateway=gw_wired,
        support_repository=RealKbGapMouseRepo(),
        issue_repository=IssueRepository(tmp_path / "wired_chat.db"),
    )
    wired = g_wired.invoke(
        {
            "messages": [
                HumanMessage(content="我用的有线鼠标，win11，左键点了没用咋办", id="m6-1")
            ]
        },
        config={"configurable": {"thread_id": "t-r5-wired"}},
        context=ToolContext(user_id=USER.user_id, conversation_id="conv-r5-wired"),
    )
    assert wired["support_phase"] == "advised"
    assert "USB端口" in wired["messages"][-1].text
    assert not gw_wired.requests


def test_r5_bluetooth_mouse_decision_diagnostics_and_safety_conflict_controls():
    """校验蓝牙鼠标知识缺口诊断白名单、安全风险优先、冲突不误标及蓝牙断连有规则正常出方案。"""
    # 1) B10 蓝牙鼠标知识缺口发出可持久化脱敏诊断 BLUETOOTH_MOUSE_KB_GAP
    d_bt = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice", issue="左键失灵", environment="Windows 11 蓝牙"
            ),
            effective_env="Windows 11 蓝牙",
            latest_user="win11，左键突然失灵了，没插线，也没插那个小头，蓝牙连的啊。",
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
        )
    )
    assert d_bt.action == QualityAction.HANDOFF
    assert BLUETOOTH_MOUSE_NO_RULE_REASON in d_bt.reason
    assert d_bt.diagnostic == (
        "rag_diagnostic",
        {
            "stage": "no_applicable_rule_handoff",
            "error_code": "RAG_NO_APPLICABLE_RULE",
            "failure_reasons": ["BLUETOOTH_MOUSE_KB_GAP"],
        },
    )
    summarized = summarize_rag(
        [{"name": d_bt.diagnostic[0], "elapsed_seconds": 0.42, "data": d_bt.diagnostic[1]}]
    )
    assert summarized == [
        {
            "elapsed_seconds": 0.42,
            "stage": "no_applicable_rule_handoff",
            "error_code": "RAG_NO_APPLICABLE_RULE",
            "failure_reasons": ["BLUETOOTH_MOUSE_KB_GAP"],
        }
    ]

    # 2) 已经过 B09 低风险澄清后仍无规则 -> 同时保留 POST_CLARIFY_GENERAL_REASON 与蓝牙缺口说明
    d_bt_post = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice", issue="左键失灵", environment="Windows 11 蓝牙"
            ),
            effective_env="Windows 11 蓝牙",
            latest_user="蓝牙连的",
            flags=frozenset({FLAG_NO_RULE_CLARIFIED}),
            asked_questions=("这款鼠标目前是通过有线、2.4G/USB 接收器还是蓝牙连接的？",),
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
        )
    )
    assert d_bt_post.action == QualityAction.HANDOFF
    assert POST_CLARIFY_GENERAL_REASON in d_bt_post.reason
    assert BLUETOOTH_MOUSE_NO_RULE_REASON in d_bt_post.reason

    # 3) 蓝牙鼠标安全风险（发烫/焦味）优先按安全转人工，不误标为知识缺口
    d_risk = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice", issue="蓝牙鼠标充电特别烫还有焦味", environment="Windows 11 蓝牙"
            ),
            effective_env="Windows 11 蓝牙",
            latest_user="我的蓝牙鼠标充电特别烫还有焦味",
            safety_risk=True,
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
        )
    )
    assert d_risk.action == QualityAction.HANDOFF
    assert d_risk.safety_risk is True
    assert BLUETOOTH_MOUSE_NO_RULE_REASON not in d_risk.reason
    assert d_risk.diagnostic is None

    # 4) conflict / unreliable 不误标为知识缺口
    for decision_kind in ("conflict", "unreliable", None):
        d_bad = decide_quality_action(
            QualityDecisionContext(
                retrieved=True,
                query=SupportQuery(
                    category="mice", issue="左键失灵", environment="Windows 11 蓝牙"
                ),
                effective_env="Windows 11 蓝牙",
                latest_user="我的蓝牙鼠标左键失灵了",
                retrieval_error_code="RAG_NO_APPLICABLE_RULE",
                rag_decision=decision_kind,
            )
        )
        assert d_bad.action == QualityAction.HANDOFF
        assert BLUETOOTH_MOUSE_NO_RULE_REASON not in d_bad.reason
        assert d_bad.diagnostic is None

    # 5) 知识库已覆盖的蓝牙鼠标连接/配对故障（如 RAG-MS-K-0005）正常给出有依据排查
    bt_pair_kb = SupportKnowledge(
        id="RAG-MS-K-0005",
        category="mice",
        question="蓝牙鼠标已存但不连",
        answer="删除配对后重新添加。",
        customer_reply=BT_PAIRING_REPLY,
        applicability="Windows 蓝牙设备；具体配对键以型号手册为准。",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )
    d_pair = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice", issue="蓝牙鼠标连不上电脑了", environment="Windows 11 蓝牙"
            ),
            effective_env="Windows 11 蓝牙",
            latest_user="我的蓝牙鼠标记录还在但就是连不上win11",
            all_user_statements=("我的蓝牙鼠标记录还在但就是连不上win11",),
            knowledge=bt_pair_kb,
        )
    )
    assert d_pair.action == QualityAction.ADVISE
    assert "重新配对" in d_pair.message

    # 6) 安全风险文案常量仍在位
    assert "停止充电和使用" in SAFETY_HANDOFF_PREFIX


# =====================================================================
# 3. .gitignore R5 报告放行核验
# =====================================================================


def test_r5_gitignore_allows_codex_r5_report_right_below_r4():
    """验证 .gitignore 紧接 R4 报告放行 R5 报告，且 /docs/* 仍默认忽略。"""
    repo_root = Path(__file__).resolve().parents[1]
    lines = [
        line.strip()
        for line in (repo_root / ".gitignore").read_text(encoding="utf-8").splitlines()
    ]
    assert "/docs/*" in lines
    r4_idx = lines.index("!/docs/CODEX_R4_QA_FIXES_REPORT.md")
    assert lines[r4_idx + 1] == "!/docs/CODEX_R5_QA_FIXES_REPORT.md"
