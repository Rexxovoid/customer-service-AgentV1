"""Round 2 后端修复的黑盒回归测试。"""

import json
from datetime import datetime

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from orderagent.agents.agent_factory import create_order_agent
from orderagent.repositories.support_repository import JsonSupportRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.schemas.support_schema import SupportKnowledge
from orderagent.settings import Settings
from orderagent.tools.return_tools import _format_missing_questions
from orderagent.web_routes.diagnostics import summarize_quality_decision
from tests.fake_chat_model import ScriptedChatModel, tool_call

NOW = datetime.fromisoformat("2026-10-23T12:00:00+08:00")
USER = ToolContext(user_id="R2-U-001")
ORDER = "R2-HP-O-0001"


# ---------- 1. web_routes/diagnostics.py: summarize_quality_decision ----------


def test_summarize_decision_return_policy_scope_tool_seconds_and_error_mapping():
    rag = [
        {"stage": "binding_metrics", "seconds": 0.011, "cached": True},
        {"stage": "retrieval_metrics", "seconds": 0.025},
        {"stage": "selection_metrics", "seconds": 0.039},
        {"stage": "rag_finished", "seconds": 0.082},
        {"stage": "no_applicable_rule", "error_code": "RAG_NO_APPLICABLE_RULE"},
    ]
    steps = [
        {
            "id": "s1",
            "parent_id": None,
            "name": "handle_return",
            "type": "tool",
            "seconds": 0.145,
            "error_type": None,
            "code": "STEP_FALLBACK_CODE",
        }
    ]
    tool_exec = [
        {
            "stage": "tool_execution",
            "tool": "handle_return",
            "seconds": 0.2345,
        }
    ]
    state = {
        "support_error_code": "SHOULD_NOT_USE_SUPPORT_CODE",
        "return_error_code": "KNOWLEDGE_NO_RETURN_RULE",
    }

    summary = summarize_quality_decision(
        "req-r2-ret-1",
        "2026-12-20T12:00:00+00:00",
        steps,
        rag,
        tool_exec,
        state,
        0.5123,
    )
    assert summary is not None
    assert summary["decision_scope"] == "return_policy"
    assert summary["error_code"] == "KNOWLEDGE_NO_RETURN_RULE"
    assert summary["timings"]["tool_seconds"] == 0.2345
    assert summary["timings"]["turn_seconds"] == 0.5123
    assert summary["timings"]["rag_total_seconds"] == 0.082

    # tool_execution 缺失时回退到 handle_return step 的耗时和错误码
    fallback = summarize_quality_decision(
        "req-r2-ret-2",
        "2026-12-20T12:00:00+00:00",
        steps,
        rag,
        [],
        {"return_error_code": ""},
        0.3,
    )
    assert fallback is not None
    assert fallback["decision_scope"] == "return_policy"
    assert fallback["error_code"] == "STEP_FALLBACK_CODE"
    assert fallback["timings"]["tool_seconds"] == 0.145

    dumped = json.dumps([summary, fallback], ensure_ascii=False)
    for forbidden in ("R2-U-001", "R2-HP-O-0001", "耳机", "退货"):
        assert forbidden not in dumped


def test_summarize_decision_quality_scope_and_legacy_empty_steps():
    rag = [
        {"stage": "binding_metrics", "seconds": 0.01, "cached": False},
        {
            "stage": "experience_linkage",
            "experience_id": "EVO-01",
            "experience_mode": "standalone",
            "target_knowledge_id": None,
            "skip_reason": None,
        },
        {
            "stage": "selected",
            "selection_source": "evolved_new_solution",
            "proposal_id": "EVO-01",
            "selection": {"chunk_id": "EVO-01", "handling": "basic_troubleshooting"},
        },
        {"stage": "rag_finished", "seconds": 0.09},
    ]
    steps = [
        {
            "id": "q1",
            "parent_id": None,
            "name": "query_quality_support",
            "type": "tool",
            "seconds": 0.18,
            "action": "advice",
            "knowledge": {"id": "EVO-01", "data_origin": "evolved_experience"},
        }
    ]
    tool_exec = [
        {"stage": "tool_execution", "tool": "query_quality_support", "seconds": 0.175},
    ]
    state = {"support_error_code": "", "return_error_code": "RETURN_CODE_IGNORED"}

    summary = summarize_quality_decision(
        "req-r2-q-1",
        "2026-12-20T12:00:00+00:00",
        steps,
        rag,
        tool_exec,
        state,
        0.4,
    )
    assert summary is not None
    assert summary["decision_scope"] == "quality"
    assert summary["answer_source"] == "evolved_new_solution"
    assert summary["proposal_id"] == "EVO-01"
    assert summary["error_code"] is None
    assert summary["timings"]["tool_seconds"] == 0.175

    # 兼容历史 steps=[] 但包含 rag_diagnostics 的记录
    legacy = summarize_quality_decision(
        "req-r2-q-legacy",
        "2026-12-20T12:00:00+00:00",
        [],
        [{"stage": "no_applicable_rule", "error_code": "RAG_NO_APPLICABLE_RULE"}],
        [],
        None,
        0.2,
    )
    assert legacy is not None
    assert legacy["decision_scope"] == "quality"
    assert legacy["error_code"] == "RAG_NO_APPLICABLE_RULE"
    assert legacy["timings"]["tool_seconds"] is None
    assert set(summary) == set(legacy)


# ---------- 2. tools/return_tools.py: _format_missing_questions & clarify flow ----------


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        (
            ["请问您是什么时候签收的？", "包装和配件目前是否完好？"],
            "请问您是什么时候签收的、包装和配件目前是否完好？",
        ),
        (
            ["请问是哪一天下的单?", "有保留外包装吗？"],
            "请问是哪一天下的单、有保留外包装吗？",
        ),
        (["签收时间。", "商品状态。"], "签收时间、商品状态。"),
        (["", "   "], ""),
    ],
)
def test_format_missing_questions_removes_inner_punctuation_sequence(items, expected):
    formatted = _format_missing_questions(items)
    assert formatted == expected
    assert "？、" not in formatted
    assert "?、" not in formatted


def test_handle_return_clarify_flow_avoids_question_pause_sequence(tmp_path):
    orders_path = tmp_path / "orders.json"
    orders_path.write_text(
        json.dumps(
            [
                {
                    "id": ORDER,
                    "user_id": USER.user_id,
                    "synthetic": True,
                    "order_status": "delivered",
                    "order_status_label": "已签收",
                    "shipping_status": "已发货",
                    "logistics_status": "已签收",
                    "tracking_number": "R2-TRACK-001",
                    "snapshot_at": NOW.isoformat(),
                    "delivered_at": "2026-10-22T09:00:00+08:00",
                    "items": [
                        {
                            "product_id": "HP-P-0001",
                            "source_sku": "1019184",
                            "name": "模拟头戴耳机",
                            "model": "R2-TEST",
                            "quantity": 1,
                        }
                    ],
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    class ClarifyReturnRules:
        def find(self, query):
            if query.task == "return":
                return SupportKnowledge(
                    id="R2-RETURN-CLARIFY",
                    category=query.category,
                    question=query.issue,
                    answer="需先核对签收时间及外包装完好情况。",
                    applicability="测试退货澄清规则",
                    source={"handling": "clarify", "reference_text": "测试澄清规则"},
                    data_origin="synthetic_test_fixture",
                    missing_information=[
                        "请问您是什么时候签收的？",
                        "包装和配件目前是否完好？",
                    ],
                )
            return JsonSupportRepository([Settings().support_path]).find(query)

    model = ScriptedChatModel(
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": ORDER,
                    "reason": "到货就想退货",
                    "turn_kind": "request",
                },
            ),
            AIMessage(content="收到，请问您是什么时候签收的、包装和配件目前是否完好？"),
        ]
    )
    graph = create_order_agent(
        Settings(
            orders_path=orders_path,
            after_sales_db_path=tmp_path / "state.sqlite3",
        ),
        model=model,
        return_clock=lambda: NOW,
        support_repository=ClarifyReturnRules(),
    )
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "我刚买的耳机到货就想退货"}]},
        config={"configurable": {"thread_id": "r2-clarify-thread"}},
        context=USER,
    )
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert "已找到相关退货规则，还需补充：" in tool_msg.content
    assert "请问您是什么时候签收的、包装和配件目前是否完好？" in tool_msg.content
    assert "？、" not in tool_msg.content
    assert result["return_stage"] == "collecting"
