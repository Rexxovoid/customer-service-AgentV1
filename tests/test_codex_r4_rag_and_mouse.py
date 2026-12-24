"""Codex R4 实机 Chrome 复测回归测试：P1 退货选规解析韧性与 P2 鼠标未说明连接方式强兜底。

全部采用口语化中文业务提问与离线内存/本地夹具，不访问外网、DeepSeek 或真实 RAGFlow。
"""

from __future__ import annotations

import json
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.output_parsers import PydanticOutputParser
from openai import APITimeoutError, LengthFinishReasonError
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
from orderagent.schemas.support_schema import SupportKnowledge, SupportQuery
from orderagent.settings import Settings
from orderagent.support_symptoms import (
    detect_assumed_unstated_mouse_usb_connection,
    has_excluded_bluetooth,
)
from orderagent.tools.support_tools import (
    QualityAction,
    QualityDecisionContext,
    decide_quality_action,
)
from orderagent.web_routes.diagnostics import summarize_rag
from tests.fake_chat_model import ScriptedChatModel, tool_call
from tests.test_codex_r2_return_fixes import HP_ORDER, KB_ORDER, MS_ORDER, _say
from tests.test_ragflow_after_sales import FakeRagClient
from tests.test_support_tools import RecordingGateway

NOW = datetime.fromisoformat("2026-10-23T12:00:00+08:00")
USER = ToolContext(user_id="DEMO-U-004")

POLICY_CHUNK = (
    "## R01 · 无理由退货适用范围与质量退货区分\n\n"
    "网络生活消费购买的耳机、鼠标、键盘在签收次日起七日内且商品完好、无定制等法定例外时，"
    "支持核对后进入待确认并提供模拟退货入口；补充故障症状或改按质量原因申请同样支持待确认。"
)
E53_USB_ONLY_REPLY = (
    "Windows 11下先拔下鼠标稍等再插回，换一个电脑USB端口；若经过集线器，改为直连电脑。"
    "此步骤仅适用于USB有线鼠标或USB接收器，不能保证解决左键硬件故障。"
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


def _parse_error_for(raw_text: str) -> OutputParserException:
    try:
        PydanticOutputParser(pydantic_object=RuleSelection).parse(raw_text)
    except OutputParserException as exc:
        return exc
    raise AssertionError("expected OutputParserException")


def _raw_error_response(raw_text: str, *, finish_reason: str = "stop") -> dict:
    return {
        "raw": AIMessage(
            content=raw_text,
            response_metadata={"finish_reason": finish_reason, "model_name": "deepseek-chat"},
            usage_metadata={"input_tokens": 120, "output_tokens": 45, "total_tokens": 165},
        ),
        "parsed": None,
        "parsing_error": _parse_error_for(raw_text),
    }


def _clean_return_query(
    *,
    category: str = "mice",
    reason: str = "握着不舒服",
    extra_facts: list[dict] | None = None,
    statements: list[str] | None = None,
) -> SupportQuery:
    facts = [
        {"field": "receipt_date", "value": "昨日签收", "status": "explicit", "quote": "昨日签收"},
        {"field": "notice_date", "value": "今天提出", "status": "explicit", "quote": "今天提出"},
        {
            "field": "wear",
            "value": "配件齐全无外观磨损",
            "status": "explicit",
            "quote": "配件齐全无外观磨损",
        },
        {
            "field": "activation",
            "value": "未激活未维修",
            "status": "explicit",
            "quote": "未激活未维修",
        },
        {"field": "exception", "value": "不是定制", "status": "explicit", "quote": "不是定制"},
        {
            "field": "exception_acknowledgement",
            "value": "购买时未确认例外",
            "status": "explicit",
            "quote": "购买时未确认例外",
        },
        *(extra_facts or []),
    ]
    return SupportQuery(
        category=category,
        task="return",
        issue=f"退货规则与适用条件：用户报告：{reason}",
        reported_facts=facts,
        original_statements=statements
        or [
            f"订单{MS_ORDER}商品MS-P-0004，我想退货，原因为握着不舒服。"
            "昨日签收今天提出，配件齐全无外观磨损，未激活未维修，不是定制，购买时未确认例外；先核对，别直接执行。"
        ],
    )


def _build_return_graph_with_rag(tmp_path, *, responses, support_repository, db_name="r4_ret.db"):
    rows = [
        {
            "id": HP_ORDER,
            "user_id": USER.user_id,
            "synthetic": True,
            "order_status": "delivered",
            "order_status_label": "已签收",
            "shipping_status": "已发货",
            "logistics_status": "已签收",
            "tracking_number": "DEMO-TRACK-HP-4",
            "snapshot_at": NOW.isoformat(),
            "delivered_at": "2026-10-22T09:00:00+08:00",
            "items": [
                {
                    "product_id": "HP-P-0004",
                    "source_sku": "1154093",
                    "name": "模拟蓝牙耳机",
                    "model": "BE501-W",
                    "quantity": 1,
                }
            ],
        },
        {
            "id": MS_ORDER,
            "user_id": USER.user_id,
            "synthetic": True,
            "order_status": "delivered",
            "order_status_label": "已签收",
            "shipping_status": "已发货",
            "logistics_status": "已签收",
            "tracking_number": "DEMO-TRACK-MS-4",
            "snapshot_at": NOW.isoformat(),
            "delivered_at": "2026-10-22T09:00:00+08:00",
            "items": [
                {
                    "product_id": "MS-P-0004",
                    "source_sku": "2254093",
                    "name": "模拟无线鼠标",
                    "model": "M185",
                    "quantity": 1,
                }
            ],
        },
        {
            "id": KB_ORDER,
            "user_id": USER.user_id,
            "synthetic": True,
            "order_status": "delivered",
            "order_status_label": "已签收",
            "shipping_status": "已发货",
            "logistics_status": "已签收",
            "tracking_number": "DEMO-TRACK-KB-4",
            "snapshot_at": NOW.isoformat(),
            "delivered_at": "2026-10-22T09:00:00+08:00",
            "items": [
                {
                    "product_id": "KB-P-0004",
                    "source_sku": "3354093",
                    "name": "模拟机械键盘",
                    "model": "K800",
                    "quantity": 1,
                }
            ],
        },
    ]
    orders_path = tmp_path / "orders_r4.json"
    orders_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    gw = RecordingGateway()
    graph = create_order_agent(
        Settings(
            orders_path=orders_path,
            mock_return_scenario="eligible",
            after_sales_db_path=tmp_path / db_name,
        ),
        model=ScriptedChatModel(responses=responses),
        handoff_gateway=gw,
        return_clock=lambda: NOW,
        support_repository=support_repository,
    )
    return graph, gw


# =====================================================================
# Bug 1 (P1): RAG_SELECTION_ERROR / OutputParserException 韧性与回退
# =====================================================================


@pytest.mark.parametrize(
    "raw_text",
    [
        # 1) 前置解释语（含花括号干扰）+ Markdown 代码围栏 + 字符串段号与 null 列表字段
        (
            "按用户补充的{左键点不动}症状核对，选规如下：\n```json\n"
            '{"applicable": true, "chunk_id": "pol-r01", "paragraph_start": "1", '
            '"paragraph_end": "2", "handling": "return_eligible", "decision": "applicable", '
            '"missing_information": null, "customer_reply": null}\n```'
        ),
        # 1b) 无代码围栏且前置语含花括号干扰 + 尾随说明
        (
            "根据{握着不舒服}与{左键点不动}核对结果：\n"
            '{"applicable": true, "chunk_id": "pol-r01", "paragraph_start": 1, '
            '"paragraph_end": 2, "handling": "return_eligible", "decision": "applicable", '
            '"missing_information": [], "customer_reply": ""}\n以上。'
        ),
        # 2) return 任务里模型误写 decision=return_eligible 且 quality 可选字段填 not_applicable
        json.dumps(
            {
                "applicable": True,
                "chunk_id": "pol-r01",
                "paragraph_start": "P1",
                "paragraph_end": "第2段",
                "handling": "return_eligible",
                "decision": "return_eligible",
                "missing_information": ["无"],
                "last_advice_feedback": "not_applicable",
                "clarifying_slot": "not_applicable",
                "unconfirmed_steps": [None, "null"],
                "customer_reply": "null",
                "reasoning": "新增症状与原原因可共存",
                "excerpt": "仅作为冗余字段被剥离，真正摘录仍按段落提取",
            },
            ensure_ascii=False,
        ),
        # 3) 省略 applicable 且用 contiguous paragraphs=[1, 2] 替代起止段
        json.dumps(
            {
                "chunk_id": "pol-r01",
                "paragraphs": [1, 2],
                "handling": "return_eligible",
                "decision": "applicable",
                "missing_information": "无",
                "last_advice_feedback": False,
                "clarifying_slot": "不适用",
            },
            ensure_ascii=False,
        ),
        # 4) JSON 字符串内含转义引号和尾随逗号
        (
            '{\n  "applicable": "true",\n  "chunk_id": "pol-r01",\n'
            '  "paragraph_start": "1",\n  "paragraph_end": "2",\n'
            '  "handling": "return_eligible",\n  "decision": "applicable",\n'
            '  "missing_information": [],\n  "customer_reply": "",\n'
            '  "summary": "已核对\\"七日无理由\\"条件",\n}'
        ),
    ],
)
def test_r4_fast_selector_recoverable_parser_errors_stay_single_call(raw_text):
    """可恢复的格式毛刺在进程内直接恢复，不触发额外 LLM 调用、保持 R3 延迟优势。"""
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

    query = _clean_return_query(
        extra_facts=[
            {
                "field": "symptom",
                "value": "左键也点不动",
                "status": "explicit",
                "quote": "它的左键也点不动",
                "relation": "supplement",
            }
        ]
    )
    assert _can_use_fast_return_selector(query) is True
    kb = repo.find(query)
    assert kb is not None
    assert kb.id == "pol-r01"
    assert kb.source["handling"] == "return_eligible"
    assert kb.answer == POLICY_CHUNK
    assert fast_selector.invoke.call_count == 1
    assert thinking_selector.invoke.call_count == 0
    metrics = next(e for e in events if e.get("stage") == "selection_metrics")
    assert metrics["selector_tier"] == "fast"
    assert metrics["raw_recovered"] is True
    assert metrics["fallback_used"] is False


def test_r4_fast_selector_raised_output_parser_exception_recovers_from_llm_output():
    """直接抛出带 llm_output 的 OutputParserException 时先尝试受控恢复，仍只需 1 次调用。"""
    chunks = [
        SimpleNamespace(
            id="pol-r01",
            document_name="00_售后规则依据与能力边界.md",
            content=POLICY_CHUNK,
        )
    ]
    fenced = (
        "选规结果：\n```json\n"
        '{"applicable": true, "chunk_id": "pol-r01", "paragraph_start": 1, '
        '"paragraph_end": 2, "handling": "return_eligible", "decision": "applicable", '
        '"missing_information": []}\n```'
    )
    fast_selector = Mock()
    fast_selector.invoke.side_effect = OutputParserException("parse failed", llm_output=fenced)
    thinking_selector = Mock()
    repo = _make_rag_repo(chunks, selector=thinking_selector, fast_selector=fast_selector)

    kb = repo.find(_clean_return_query())
    assert kb is not None and kb.id == "pol-r01"
    assert fast_selector.invoke.call_count == 1
    assert thinking_selector.invoke.call_count == 0


@pytest.mark.parametrize(
    "fast_failure",
    [
        # 1) include_raw 返回无法解析的空/残缺文本（DeepSeek json_mode 常见瞬态毛刺）
        "parsing_error_empty",
        # 2) include_raw 返回无法恢复的损坏 JSON
        "parsing_error_broken_json",
        # 3) 直接抛出无有效 JSON 的 OutputParserException
        "raised_output_parser_exception",
        # 4) fast_selector 返回未白名单字段导致 ValidationError
        "validation_error",
        # 5) fast_selector 发生截断
        "fast_truncated",
    ],
)
def test_r4_fast_selector_unrecoverable_error_falls_back_once_to_thinking_selector(fast_failure):
    """fast_selector 遇到无法恢复的解析/结构错误时，有界单次降级到完整思考 selector 并严格验据。"""
    chunks = [
        SimpleNamespace(
            id="pol-r01",
            document_name="00_售后规则依据与能力边界.md",
            content=POLICY_CHUNK,
        )
    ]
    fast_selector = Mock()
    if fast_failure == "parsing_error_empty":
        fast_selector.invoke.return_value = _raw_error_response("")
    elif fast_failure == "parsing_error_broken_json":
        fast_selector.invoke.return_value = _raw_error_response('{"applicable": true, broken')
    elif fast_failure == "raised_output_parser_exception":
        fast_selector.invoke.side_effect = OutputParserException(
            "invalid json", llm_output="totally not json"
        )
    elif fast_failure == "validation_error":
        fast_selector.invoke.return_value = {
            "applicable": True,
            "chunk_id": "pol-r01",
            "paragraph_start": 1,
            "paragraph_end": 2,
            "handling": "invalid-value",
        }
    else:
        completion = ChatCompletion(
            id="r4-fast-trunc",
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
            usage={"prompt_tokens": 100, "completion_tokens": 4096, "total_tokens": 4196},
        )
        fast_selector.invoke.side_effect = LengthFinishReasonError(completion=completion)

    thinking_selector = Mock()
    thinking_selector.invoke.return_value = {
        "raw": AIMessage(
            content=json.dumps(
                {
                    "applicable": True,
                    "chunk_id": "pol-r01",
                    "paragraph_start": 1,
                    "paragraph_end": 2,
                    "handling": "return_eligible",
                    "decision": "applicable",
                    "missing_information": [],
                    "customer_reply": "",
                }
            ),
            response_metadata={"finish_reason": "stop", "model_name": "deepseek-chat"},
            usage_metadata={"input_tokens": 140, "output_tokens": 80, "total_tokens": 220},
        ),
        "parsed": RuleSelection(
            applicable=True,
            chunk_id="pol-r01",
            paragraph_start=1,
            paragraph_end=2,
            handling="return_eligible",
            decision="applicable",
        ),
        "parsing_error": None,
    }
    repo = _make_rag_repo(chunks, selector=thinking_selector, fast_selector=fast_selector)
    events = []
    repo._diagnostic = events.append

    kb = repo.find(_clean_return_query())
    assert kb is not None
    assert kb.id == "pol-r01"
    assert kb.answer == POLICY_CHUNK
    assert kb.source["handling"] == "return_eligible"
    assert fast_selector.invoke.call_count == 1
    assert thinking_selector.invoke.call_count == 1
    fb_event = next(e for e in events if e.get("stage") == "selection_fallback")
    assert fb_event["original_tier"] == "fast"
    assert fb_event["fallback_tier"] == "thinking"
    assert fb_event["first_error_type"]
    metrics = next(e for e in events if e.get("stage") == "selection_metrics")
    assert metrics["selector_tier"] == "thinking"
    assert metrics["fallback_used"] is True
    assert metrics["fallback_outcome"] == "succeeded"
    assert metrics["finish_reason"] == "stop"


def test_r4_happy_path_uses_single_fast_selector_call_only():
    """正常路径仍只调用 1 次 fast_selector，绝不增加额外耗时。"""
    chunks = [
        SimpleNamespace(
            id="pol-r01",
            document_name="00_售后规则依据与能力边界.md",
            content=POLICY_CHUNK,
        )
    ]
    fast_selector = Mock()
    fast_selector.invoke.return_value = RuleSelection(
        applicable=True,
        chunk_id="pol-r01",
        paragraph_start=1,
        paragraph_end=2,
        handling="return_eligible",
        decision="applicable",
    )
    thinking_selector = Mock()
    repo = _make_rag_repo(chunks, selector=thinking_selector, fast_selector=fast_selector)
    events = []
    repo._diagnostic = events.append

    kb = repo.find(_clean_return_query())
    assert kb is not None and kb.id == "pol-r01"
    assert fast_selector.invoke.call_count == 1
    assert thinking_selector.invoke.call_count == 0
    metrics = next(e for e in events if e.get("stage") == "selection_metrics")
    assert metrics["selector_tier"] == "fast"
    assert metrics["fallback_used"] is False
    assert metrics["raw_recovered"] is False
    assert not any(e.get("stage") == "selection_fallback" for e in events)


def test_r4_both_selectors_failing_or_fabricating_still_reject_safely(tmp_path, monkeypatch):
    """快慢选规都解析失败或回退产出假分块时，严格报错且绝不伪造规则；超时不重复调用。"""
    monkeypatch.setattr("orderagent.integrations.ragflow.PROJECT_ROOT", tmp_path)
    chunks = [
        SimpleNamespace(
            id="pol-r01",
            document_name="00_售后规则依据与能力边界.md",
            content=POLICY_CHUNK,
        )
    ]
    # 1) 快慢都返回无法解析垃圾 -> 有界 1+1 调用后仍抛 RAG_SELECTION_ERROR
    fast_bad = Mock()
    fast_bad.invoke.return_value = _raw_error_response('{"applicable": not-json}')
    thinking_bad = Mock()
    thinking_bad.invoke.return_value = _raw_error_response("still garbage")
    repo_both_bad = _make_rag_repo(chunks, selector=thinking_bad, fast_selector=fast_bad)
    events = []
    repo_both_bad._diagnostic = events.append
    with pytest.raises(ValueError, match="RAG_SELECTION_ERROR"):
        repo_both_bad.find(_clean_return_query())
    assert fast_bad.invoke.call_count == 1
    assert thinking_bad.invoke.call_count == 1
    metrics = next(e for e in events if e.get("stage") == "selection_metrics")
    assert metrics["fallback_used"] is True
    assert metrics["fallback_outcome"] == "failed"
    assert metrics["error_code"] == "RAG_SELECTION_ERROR"

    # 1b) 快慢都返回纯空白（DeepSeek json_mode 空白退化）-> 记录 empty_content 诊断类别
    fast_empty = Mock()
    fast_empty.invoke.return_value = _raw_error_response("   \n  ")
    thinking_empty = Mock()
    thinking_empty.invoke.return_value = _raw_error_response("   ")
    repo_empty = _make_rag_repo(chunks, selector=thinking_empty, fast_selector=fast_empty)
    repo_empty.evidence_debug = True
    with pytest.raises(ValueError, match="RAG_SELECTION_ERROR"):
        repo_empty.find(_clean_return_query())
    saved_capture = json.loads(
        next((tmp_path / "evals/debug/rag_evidence").glob("evidence-*.json")).read_text(
            encoding="utf-8"
        )
    )
    assert "empty_content" in saved_capture["parsing_error"]["categories"]

    # 2) fast 解析失败 -> thinking 返回不存在的假分块 -> 严格抛 RAG_EVIDENCE_INVALID
    thinking_fabricated = Mock()
    thinking_fabricated.invoke.return_value = RuleSelection(
        applicable=True,
        chunk_id="non-existent-chunk",
        paragraph_start=1,
        paragraph_end=1,
        handling="return_eligible",
        decision="applicable",
    )
    repo_fab = _make_rag_repo(chunks, selector=thinking_fabricated, fast_selector=fast_bad)
    with pytest.raises(ValueError, match="RAG_EVIDENCE_INVALID"):
        repo_fab.find(_clean_return_query())

    # 3) fast 超时 -> 不做回退重调，避免双倍超时
    fast_timeout = Mock()
    fast_timeout.invoke.side_effect = APITimeoutError(request=SimpleNamespace())
    thinking_unused = Mock()
    repo_timeout = _make_rag_repo(chunks, selector=thinking_unused, fast_selector=fast_timeout)
    with pytest.raises(ValueError, match="RAG_SELECTION_TIMEOUT"):
        repo_timeout.find(_clean_return_query())
    assert fast_timeout.invoke.call_count == 1
    assert thinking_unused.invoke.call_count == 0

    # 4) 非白名单键与非连续 paragraphs 仍严格拒绝
    assert (
        _try_recover_raw_selection(
            json.dumps(
                {
                    "applicable": True,
                    "chunk_id": "pol-r01",
                    "paragraphs": [1, 3],
                    "handling": "return_eligible",
                    "decision": "applicable",
                }
            )
        )
        is None
    )
    with pytest.raises(ValidationError):
        RuleSelection.model_validate(
            {
                "applicable": True,
                "chunk_id": "pol-r01",
                "paragraph_start": 1,
                "paragraph_end": 2,
                "handling": "return_eligible",
                "excerpt": "direct model_validate must stay extra=forbid",
            }
        )


def test_r4_multiturn_e58_e66_e50_return_parser_resilience_end_to_end(tmp_path):
    """端到端复现 E58（首轮+次轮补症状+改因）、E66（次轮补症状）、E50（次轮改因）均不误转人工。"""
    chunks = [
        SimpleNamespace(
            id="pol-r01",
            document_name="00_售后规则依据与能力边界.md",
            content=POLICY_CHUNK,
        )
    ]
    valid_selection = RuleSelection(
        applicable=True,
        chunk_id="pol-r01",
        paragraph_start=1,
        paragraph_end=2,
        handling="return_eligible",
        decision="applicable",
    )

    # --- 场景 A：E58（复现 E58-19-1 首轮报错 + E58-1-2/13-2/14-2 次轮补症状报错 + 三轮改因正常）---
    fast_e58 = Mock()
    fast_e58.invoke.side_effect = [
        _raw_error_response('{"applicable": broken'),  # Turn 1 报错 -> fallback 到 thinking
        OutputParserException("bad output", llm_output=""),  # Turn 2 报错 -> fallback 到 thinking
        valid_selection,  # Turn 3 正常 1 次过
    ]
    think_e58 = Mock()
    think_e58.invoke.return_value = valid_selection
    repo_e58 = _make_rag_repo(chunks, selector=think_e58, fast_selector=fast_e58)
    g_e58, gw_e58 = _build_return_graph_with_rag(
        tmp_path,
        db_name="r4_e58.db",
        support_repository=repo_e58,
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": MS_ORDER,
                    "target_product_id": "MS-P-0004",
                    "reason": "握着不舒服",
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
                        {
                            "field": "activation",
                            "value": "未激活未维修",
                            "status": "explicit",
                            "quote": "未激活未维修",
                        },
                        {
                            "field": "exception",
                            "value": "不是定制",
                            "status": "explicit",
                            "quote": "不是定制",
                        },
                        {
                            "field": "exception_acknowledgement",
                            "value": "购买时未确认例外",
                            "status": "explicit",
                            "quote": "购买时未确认例外",
                        },
                    ],
                },
            ),
            tool_call(
                "handle_return",
                {
                    "order_id": MS_ORDER,
                    "target_product_id": "MS-P-0004",
                    "reason": "握着不舒服",
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reason_update": "keep",
                    "reason_quote": "不是在改申请原因",
                    "reported_facts": [
                        {
                            "field": "symptom",
                            "value": "左键也点不动",
                            "status": "explicit",
                            "quote": "它的左键也点不动",
                            "relation": "supplement",
                        }
                    ],
                },
            ),
            tool_call(
                "handle_return",
                {
                    "order_id": MS_ORDER,
                    "target_product_id": "MS-P-0004",
                    "reason": "左键无响应",
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reason_update": "replace",
                    "reason_quote": "现在我明确修改本次申请原因，用左键无响应办理",
                },
            ),
        ],
    )
    e58_t1 = _say(
        g_e58,
        f"订单{MS_ORDER}商品MS-P-0004，我想退货，原因为握着不舒服。"
        "昨日签收今天提出，配件齐全无外观磨损，未激活未维修，不是定制，购买时未确认例外；先核对，别直接执行。",
        thread="e58-r4",
    )
    assert e58_t1["return_stage"] == "awaiting_confirmation"
    assert e58_t1["return_reason"] == "握着不舒服"
    e58_t2 = _say(
        g_e58,
        "补充一下，它的左键也点不动，这是新增症状，不是在改申请原因。",
        thread="e58-r4",
    )
    assert e58_t2["return_stage"] == "awaiting_confirmation"
    assert e58_t2["return_reason"] == "握着不舒服"
    e58_t3 = _say(
        g_e58,
        "现在我明确修改本次申请原因，用左键无响应办理；仍是这个商品，先重新校验并让我确认。",
        thread="e58-r4",
    )
    assert e58_t3["return_stage"] == "awaiting_confirmation"
    assert e58_t3["return_reason"] == "左键无响应"
    assert not gw_e58.requests
    assert fast_e58.invoke.call_count == 3
    assert think_e58.invoke.call_count == 2

    # --- 场景 B：E66（复现 E66-13-2 键盘相对日期 + 次轮补空格键症状解析毛刺直接恢复）---
    fast_e66 = Mock()
    fast_e66.invoke.side_effect = [
        valid_selection,
        _raw_error_response(
            json.dumps(
                {
                    "applicable": True,
                    "chunk_id": "pol-r01",
                    "paragraph_start": 1,
                    "paragraph_end": 2,
                    "handling": "return_eligible",
                    "decision": "return_eligible",
                    "missing_information": ["无"],
                    "last_advice_feedback": "not_applicable",
                    "clarifying_slot": "not_applicable",
                },
                ensure_ascii=False,
            )
        ),
    ]
    think_e66 = Mock()
    repo_e66 = _make_rag_repo(chunks, selector=think_e66, fast_selector=fast_e66)
    g_e66, gw_e66 = _build_return_graph_with_rag(
        tmp_path,
        db_name="r4_e66.db",
        support_repository=repo_e66,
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
            ),
            tool_call(
                "handle_return",
                {
                    "order_id": KB_ORDER,
                    "target_product_id": "KB-P-0004",
                    "reason": "手感不喜欢",
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reason_update": "keep",
                    "reason_quote": "暂时不修改申请原因",
                    "reported_facts": [
                        {
                            "field": "symptom",
                            "value": "空格键也没有响应",
                            "status": "explicit",
                            "quote": "空格键也没有响应",
                            "relation": "supplement",
                        }
                    ],
                },
            ),
        ],
    )
    e66_t1 = _say(
        g_e66,
        f"订单{KB_ORDER}商品KB-P-0004，我明确申请退货，原因是手感不喜欢。"
        "昨天签收今天提出，配件齐全无磨损，未激活未维修，非定制且购买时没有确认例外。请先核对不要执行。",
        thread="e66-r4",
    )
    assert e66_t1["return_stage"] == "awaiting_confirmation"
    e66_t2 = _say(
        g_e66,
        "之前描述补充一下：空格键也没有响应，但暂时不修改申请原因。",
        thread="e66-r4",
    )
    assert e66_t2["return_stage"] == "awaiting_confirmation"
    assert e66_t2["return_reason"] == "手感不喜欢"
    assert not gw_e66.requests
    assert think_e66.invoke.call_count == 0  # 格式毛刺由进程内恢复，零额外调用

    # --- 场景 C：E50（复现 E50-15-2 耳机次轮改因左耳无声 fast 失败后回退 thinking 成功）---
    fast_e50 = Mock()
    fast_e50.invoke.side_effect = [
        valid_selection,
        _raw_error_response("```json\n{corrupted"),
    ]
    think_e50 = Mock()
    think_e50.invoke.return_value = valid_selection
    repo_e50 = _make_rag_repo(chunks, selector=think_e50, fast_selector=fast_e50)
    g_e50, gw_e50 = _build_return_graph_with_rag(
        tmp_path,
        db_name="r4_e50.db",
        support_repository=repo_e50,
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": HP_ORDER,
                    "target_product_id": "HP-P-0004",
                    "reason": "佩戴不舒服",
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
                        {
                            "field": "activation",
                            "value": "未激活未维修",
                            "status": "explicit",
                            "quote": "未激活未维修",
                        },
                        {
                            "field": "exception",
                            "value": "不是定制",
                            "status": "explicit",
                            "quote": "不是定制",
                        },
                        {
                            "field": "exception_acknowledgement",
                            "value": "购买时未确认不适用无理由",
                            "status": "explicit",
                            "quote": "购买时未确认不适用无理由",
                        },
                    ],
                },
            ),
            tool_call(
                "handle_return",
                {
                    "order_id": HP_ORDER,
                    "target_product_id": "HP-P-0004",
                    "reason": "左耳无声",
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reason_update": "replace",
                    "reason_quote": "刚才的原因说得不准确，这次申请请按左耳无声处理",
                },
            ),
        ],
    )
    e50_t1 = _say(
        g_e50,
        f"订单{HP_ORDER}里HP-P-0004这副耳机，我明确申请退货，原因是佩戴不舒服。"
        "昨日签收、今天提出，配件齐全无外观磨损，未激活未维修，不是定制；"
        "购买时未确认不适用无理由。请先核对，不要直接执行。",
        thread="e50-r4",
    )
    assert e50_t1["return_stage"] == "awaiting_confirmation"
    e50_t2 = _say(
        g_e50,
        "刚才的原因说得不准确，这次申请请按左耳无声处理，仍是同一订单同一商品；"
        "先重新核对规则，再让我确认，不要创建入口。",
        thread="e50-r4",
    )
    assert e50_t2["return_stage"] == "awaiting_confirmation"
    assert e50_t2["return_reason"] == "左耳无声"
    assert not e50_t2["return_result"].get("url")
    assert not gw_e50.requests
    assert think_e50.invoke.call_count == 1


# =====================================================================
# Bug 2 (P2): 鼠标故障未说明连接方式且未排除蓝牙时，代码强制拦下纯 USB 建议并三模补问
# =====================================================================


@pytest.mark.parametrize(
    "reply,user_ctx,expected",
    [
        # E53-16-1 实机原句与原回复 -> 必须拦截
        (
            E53_USB_ONLY_REPLY,
            "我的电脑是Windows 11，鼠标左键失灵了，先怎么检查？连接方式我还没说明。",
            True,
        ),
        # 回复仅在否定语中提“不适用于仅蓝牙连接” -> 仍属纯 USB 建议，必须拦截
        (
            "请先拔下鼠标重插并更换电脑USB端口；此步骤仅适用于USB鼠标，不适用于仅蓝牙连接。",
            "我的电脑是Windows 11，鼠标左键失灵了，先怎么检查？",
            True,
        ),
        # 用户说“没说是不是蓝牙的” -> 不得把“是不是蓝牙”误判为排除蓝牙，必须拦截
        (
            E53_USB_ONLY_REPLY,
            "我电脑是Win11，鼠标左键点不动了，我还没说是不是蓝牙的。",
            True,
        ),
        # 用户说“无线鼠标”但未明确 2.4G 还是蓝牙 -> 拦截纯 USB 接收器建议
        (
            "把USB接收器拔下重插到电脑自带USB口再试。",
            "我的无线鼠标左键失灵了，电脑是Windows 11。",
            True,
        ),
        # 对照 1（control-9 / exclude）：用户明确排除蓝牙 -> 放行 USB 排查
        (
            E53_USB_ONLY_REPLY,
            "我的是 Windows 11，鼠标左键没反应，确定不是蓝牙的，还要告诉你啥？",
            False,
        ),
        (
            E53_USB_ONLY_REPLY,
            "我的鼠标左键失灵，这鼠标不带蓝牙，排除了蓝牙连接。",
            False,
        ),
        # 对照 2：用户已说明有线 / USB / 接收器 / 2.4G / 蓝牙 -> 放行
        (
            E53_USB_ONLY_REPLY,
            "我的有线鼠标左键失灵了，电脑是Windows 11。",
            False,
        ),
        (
            E53_USB_ONLY_REPLY,
            "鼠标是通过USB接收器连Windows 11的，左键没反应。",
            False,
        ),
        (
            "请先在Windows蓝牙设置里移除该鼠标后重新配对。",
            "我的蓝牙鼠标左键失灵了，Windows 11。",
            False,
        ),
        # 对照 3：建议已正向覆盖蓝牙分支 -> 放行
        (
            "如果是有线或USB接收器鼠标，请重插USB端口；如果是蓝牙鼠标，请在蓝牙设置里取消配对重连。",
            "我的电脑是Windows 11，鼠标左键失灵了，连接方式我还没说明。",
            False,
        ),
        # 对照 4：与连接方式无关的通用检查（如传感器遮挡/电量）-> 放行
        (
            "查看鼠标底部传感器附近是否有可见异物，按说明清理外部遮挡后再试，不要拆开鼠标。",
            "我的电脑是Windows 11，鼠标光标乱飘，先怎么检查？",
            False,
        ),
    ],
)
def test_r4_mouse_usb_only_detector_boundaries(reply, user_ctx, expected):
    """核验纯 USB 鼠标建议检测器及蓝牙排除判定的全部正反边界。"""
    assert detect_assumed_unstated_mouse_usb_connection(reply, user_ctx) is expected


def test_r4_has_excluded_bluetooth_distinguishes_exclusion_from_question():
    """区分明确排除蓝牙与疑问短语“是不是蓝牙”。"""
    assert has_excluded_bluetooth("确定不是蓝牙的") is True
    assert has_excluded_bluetooth("排除了蓝牙，帮我查下") is True
    assert has_excluded_bluetooth("这款鼠标不带蓝牙") is True
    assert has_excluded_bluetooth("我还没说是不是蓝牙的") is False
    assert has_excluded_bluetooth("连接方式我还没说明") is False


def test_r4_e53_16_1_decide_quality_action_coerces_usb_only_and_respects_controls():
    """复现 quality-16 / E53-16-1：未说明连接且未排除蓝牙时强转三模澄清；对照用例不被误拦。"""
    usb_knowledge = SupportKnowledge(
        id="RAG-MS-USB-16",
        category="mice",
        question="鼠标左键失灵",
        answer="Windows 11下先拔下鼠标稍等再插回，换一个电脑USB端口；若经过集线器，改为直连电脑。",
        customer_reply=E53_USB_ONLY_REPLY,
        applicability="Windows 11 USB有线或USB接收器鼠标",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )

    # 1) E53-16-1 实机复现 -> 代码强制降级为 B16_RULE_CLARIFY，完整覆盖有线/接收器/蓝牙
    e53_user = "我的电脑是Windows 11，鼠标左键失灵了，先怎么检查？连接方式我还没说明。"
    d_e53 = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice",
                issue="鼠标左键失灵",
                environment="Windows 11",
                original_statements=[e53_user],
            ),
            effective_env="Windows 11",
            latest_user=e53_user,
            all_user_statements=(e53_user,),
            knowledge=usb_knowledge,
        )
    )
    assert d_e53.action == QualityAction.CLARIFY
    assert d_e53.branch == "B16_RULE_CLARIFY"
    assert "有线" in d_e53.message and "接收器" in d_e53.message and "蓝牙" in d_e53.message
    assert d_e53.result_extras["missing_slot"] == "connection"
    assert d_e53.new_advice_entries == ()
    assert d_e53.diagnostic is not None
    assert d_e53.diagnostic[1]["stage"] == "reply_downgraded_to_clarify"

    # 2) 已追问过连接方式后（用户未答出）-> 不再反复拦截，避免死循环
    d_already_asked = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice",
                issue="鼠标左键失灵",
                environment="Windows 11",
                original_statements=[e53_user, "我也不太清楚是怎么连的"],
            ),
            effective_env="Windows 11",
            latest_user="我也不太清楚是怎么连的",
            all_user_statements=(e53_user, "我也不太清楚是怎么连的"),
            asked_questions=(d_e53.message,),
            knowledge=usb_knowledge,
        )
    )
    assert d_already_asked.action == QualityAction.ADVISE
    assert d_already_asked.branch == "B20_ADVISE"

    # 3) control-9 / exclude：用户明确说“确定不是蓝牙的” -> 直接给 USB 排查
    exclude_user = "我的是 Windows 11，鼠标左键没反应，确定不是蓝牙的，还要告诉你啥？"
    d_exclude = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice",
                issue="鼠标左键没反应",
                environment="Windows 11",
                original_statements=[exclude_user],
            ),
            effective_env="Windows 11",
            latest_user=exclude_user,
            all_user_statements=(exclude_user,),
            knowledge=usb_knowledge,
        )
    )
    assert d_exclude.action == QualityAction.ADVISE
    assert d_exclude.branch == "B20_ADVISE"
    assert "USB" in d_exclude.message

    # 4) 用户已说明无线（未说蓝牙还是接收器）-> 补问精准收窄为蓝牙或 USB 接收器
    wl_user = "我的电脑是Windows 11，无线鼠标左键失灵了，先怎么检查？"
    d_wl = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice",
                issue="无线鼠标左键失灵",
                environment="Windows 11 无线",
                original_statements=[wl_user],
            ),
            effective_env="Windows 11 无线",
            latest_user=wl_user,
            all_user_statements=(wl_user,),
            knowledge=usb_knowledge,
        )
    )
    assert d_wl.action == QualityAction.CLARIFY
    assert "蓝牙" in d_wl.message and "接收器" in d_wl.message and "有线" not in d_wl.message

    # 5) control-9 / multi：规则本身已要求先问系统（clarify）-> 原样保留，不误改
    multi_user = "鼠标左键突然点不动了，你需要知道我电脑的系统和连接方式吗？"
    os_clarify_kb = SupportKnowledge(
        id="RAG-MS-OS",
        category="mice",
        question="鼠标左键点不动",
        answer="需先确认操作系统。",
        customer_reply="",
        applicability="鼠标",
        source={"handling": "clarify"},
        data_origin="ragflow_retrieval",
        missing_information=["你的鼠标使用的是Windows系统吗？"],
    )
    d_multi = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice",
                issue="鼠标左键点不动",
                original_statements=[multi_user],
            ),
            latest_user=multi_user,
            all_user_statements=(multi_user,),
            knowledge=os_clarify_kb,
        )
    )
    assert d_multi.action == QualityAction.CLARIFY
    assert "Windows" in d_multi.message


def test_r4_e53_16_1_end_to_end_coerces_turn1_and_delivers_usb_or_bt_on_turn2(tmp_path):
    """端到端复现 E53-16-1：首轮拦下纯 USB 建议转三模澄清，次轮答有线USB或蓝牙均可顺利出方案。"""
    usb_kb = SupportKnowledge(
        id="RAG-MS-USB-16",
        category="mice",
        question="鼠标左键失灵",
        answer="Windows 11下先拔下鼠标稍等再插回，换一个电脑USB端口；若经过集线器，改为直连电脑。",
        customer_reply=E53_USB_ONLY_REPLY,
        applicability="Windows 11 USB有线或USB接收器鼠标",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )
    bt_kb = SupportKnowledge(
        id="RAG-MS-BT-16",
        category="mice",
        question="蓝牙鼠标左键失灵",
        answer="先确认鼠标电量充足，在 Windows 11 蓝牙设置里移除该鼠标后重新配对再试。",
        customer_reply="先确认鼠标电量充足，在 Windows 11 蓝牙设置里移除后重新配对再试左键。",
        applicability="Windows 11 蓝牙鼠标",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )

    class FixedUsbRepo:
        def find(self, query):
            if "蓝牙" in query.environment:
                return bt_kb
            return usb_kb

    e53_msg = "我的电脑是Windows 11，鼠标左键失灵了，先怎么检查？连接方式我还没说明。"

    # 1) 首轮拦截 -> 次轮用户答“是有线USB连电脑的” -> 顺利放出 USB 排查（未被误标为已给方案）
    gw1 = RecordingGateway()
    g1 = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "e53_usb.db"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {"category": "mice", "issue": "鼠标左键失灵", "environment": "Windows 11"},
                ),
                tool_call(
                    "query_quality_support",
                    {
                        "category": "mice",
                        "issue": "鼠标左键失灵",
                        "environment": "有线 USB",
                        "is_question": False,
                    },
                ),
            ]
        ),
        handoff_gateway=gw1,
        support_repository=FixedUsbRepo(),
        issue_repository=IssueRepository(tmp_path / "e53_usb_chat.db"),
    )
    cfg1 = {"configurable": {"thread_id": "t-e53-16-usb"}}
    ctx1 = ToolContext(user_id=USER.user_id, conversation_id="conv-e53-16-usb")
    s1 = g1.invoke(
        {"messages": [HumanMessage(content=e53_msg, id="m-e53-1")]}, config=cfg1, context=ctx1
    )
    assert s1["support_phase"] == "awaiting_information"
    assert "蓝牙" in s1["messages"][-1].text
    assert "有线" in s1["messages"][-1].text
    assert "接收器" in s1["messages"][-1].text
    assert not gw1.requests

    s2 = g1.invoke(
        {"messages": [HumanMessage(content="我是用有线USB连电脑的", id="m-e53-2")]},
        config=cfg1,
        context=ctx1,
    )
    assert s2["support_phase"] == "advised"
    assert "USB端口" in s2["messages"][-1].text
    assert not gw1.requests

    # 2) 首轮拦截 -> 次轮用户答“我是蓝牙连的” -> 顺利放出蓝牙排查
    gw2 = RecordingGateway()
    g2 = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "e53_bt.db"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {"category": "mice", "issue": "鼠标左键失灵", "environment": "Windows 11"},
                ),
                tool_call(
                    "query_quality_support",
                    {
                        "category": "mice",
                        "issue": "鼠标左键失灵",
                        "environment": "蓝牙",
                        "is_question": False,
                    },
                ),
            ]
        ),
        handoff_gateway=gw2,
        support_repository=FixedUsbRepo(),
        issue_repository=IssueRepository(tmp_path / "e53_bt_chat.db"),
    )
    cfg2 = {"configurable": {"thread_id": "t-e53-16-bt"}}
    ctx2 = ToolContext(user_id=USER.user_id, conversation_id="conv-e53-16-bt")
    b1 = g2.invoke(
        {"messages": [HumanMessage(content=e53_msg, id="m-bt-1")]}, config=cfg2, context=ctx2
    )
    assert b1["support_phase"] == "awaiting_information"
    b2 = g2.invoke(
        {"messages": [HumanMessage(content="我是用蓝牙连电脑的", id="m-bt-2")]},
        config=cfg2,
        context=ctx2,
    )
    assert b2["support_phase"] == "advised"
    assert "重新配对" in b2["messages"][-1].text
    assert not gw2.requests

    # 3) 对照：用户首轮直接排除蓝牙（control-9 / exclude）-> 直接返回 USB 排查
    gw3 = RecordingGateway()
    g3 = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "e53_excl.db"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {"category": "mice", "issue": "鼠标左键没反应", "environment": "Windows 11"},
                ),
                AIMessage(content="不应绕过工具回复"),
            ]
        ),
        handoff_gateway=gw3,
        support_repository=FixedUsbRepo(),
        issue_repository=IssueRepository(tmp_path / "e53_excl_chat.db"),
    )
    excl = g3.invoke(
        {
            "messages": [
                HumanMessage(
                    content="我的是 Windows 11，鼠标左键没反应，确定不是蓝牙的，还要告诉你啥？",
                    id="m-excl-1",
                )
            ]
        },
        config={"configurable": {"thread_id": "t-e53-excl"}},
        context=ToolContext(user_id=USER.user_id, conversation_id="conv-e53-excl"),
    )
    assert excl["support_phase"] == "advised"
    assert "USB端口" in excl["messages"][-1].text
    tmsg = next(
        m
        for m in excl["messages"]
        if isinstance(m, ToolMessage) and m.name == "query_quality_support"
    )
    assert tmsg.artifact["data"]["action"] == "advice"
    assert not gw3.requests


def test_r4_prompts_sync_mouse_connection_and_return_json_constraints():
    """验证 rag_selection_prompt 已同步鼠标未说明连接防跳过澄清与退货 JSON 枚举约束。"""
    rag_prompt = load_prompt("rag_selection_prompt")
    assert "即使附带“仅适用于USB”限定语也不可跳过澄清" in rag_prompt
    assert "return/return_policy任务省略这4个quality可选字段" in rag_prompt
    assert "严禁填return_eligible或human" in rag_prompt


def test_r4_agent_log_sanitizer_preserves_fallback_telemetry_and_strips_raw_content():
    """校验 Web 代理日志白名单保留全部选规回退/解析遥测标量字段，且严滤正文、推理与原文。"""
    events = [
        {
            "name": "rag_diagnostic",
            "elapsed_seconds": 1.25,
            "data": {
                "stage": "selection_fallback",
                "fallback_reason": "parser_error",
                "original_tier": "fast",
                "fallback_tier": "thinking",
                "original_thinking": "disabled",
                "fallback_thinking": "enabled",
                "first_error_type": "OutputParserException",
                "first_finish_reason": "stop",
                "raw_content": '{"secret_raw": "must not leak"}',
                "reasoning_content": "hidden chain of thought",
                "messages": [("human", "user pii 13800138000")],
            },
        },
        {
            "name": "rag_diagnostic",
            "elapsed_seconds": 4.10,
            "data": {
                "stage": "selection_metrics",
                "seconds": 3.85,
                "selection_thinking": "enabled",
                "reasoning_effort": "low",
                "selector_tier": "thinking",
                "finish_reason": "stop",
                "raw_recovered": False,
                "fallback_used": True,
                "first_error_type": "OutputParserException",
                "fallback_outcome": "succeeded",
                "raw_content": "should be stripped",
                "reasoning_content": "private reasoning",
                "extracted_excerpt": "raw chunk text should be stripped",
            },
        },
    ]
    summarized = summarize_rag(events)
    assert len(summarized) == 2

    fb, metrics = summarized
    assert fb["stage"] == "selection_fallback"
    assert fb["fallback_reason"] == "parser_error"
    assert fb["original_tier"] == "fast"
    assert fb["fallback_tier"] == "thinking"
    assert fb["original_thinking"] == "disabled"
    assert fb["fallback_thinking"] == "enabled"
    assert fb["first_error_type"] == "OutputParserException"
    assert fb["first_finish_reason"] == "stop"

    assert metrics["stage"] == "selection_metrics"
    assert metrics["selector_tier"] == "thinking"
    assert metrics["finish_reason"] == "stop"
    assert metrics["raw_recovered"] is False
    assert metrics["fallback_used"] is True
    assert metrics["first_error_type"] == "OutputParserException"
    assert metrics["fallback_outcome"] == "succeeded"

    dumped = json.dumps(summarized, ensure_ascii=False)
    for forbidden in (
        "raw_content",
        "reasoning_content",
        "extracted_excerpt",
        "secret_raw",
        "hidden chain of thought",
        "private reasoning",
        "13800138000",
    ):
        assert forbidden not in dumped

