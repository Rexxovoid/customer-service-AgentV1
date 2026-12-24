"""Codex R2 实机复测 5 项退货/原文校验/日期一致性/性能缺陷回归测试（全部采用口语化中文提问）。"""

import json
from datetime import datetime
from threading import Barrier
from types import SimpleNamespace

import pytest

from orderagent.agents.agent_factory import create_order_agent
from orderagent.integrations.ragflow import RagflowKnowledge, RuleSelection
from orderagent.prompts.order_prompt import load_prompt
from orderagent.schemas.order_schema import ToolContext
from orderagent.schemas.support_schema import SupportKnowledge, SupportQuery
from orderagent.settings import Settings
from tests.fake_chat_model import ScriptedChatModel, tool_call
from tests.test_ragflow_after_sales import FakeRagClient, Selector

NOW = datetime.fromisoformat("2026-10-23T12:00:00+08:00")
USER = ToolContext(user_id="DEMO-U-004")
HP_ORDER = "DEMO-HP-O-0004"
MS_ORDER = "DEMO-MS-O-0004"
KB_ORDER = "DEMO-KB-O-0004"


def _demo_orders():
    return [
        {
            "id": HP_ORDER,
            "user_id": USER.user_id,
            "synthetic": True,
            "order_status": "delivered",
            "order_status_label": "已签收",
            "shipping_status": "已发货",
            "logistics_status": "已签收",
            "tracking_number": "DEMO-TRACK-HP-0004",
            "snapshot_at": "2026-10-21T00:00:00+08:00",
            "delivered_at": "2026-10-20T09:00:00+08:00",
            "items": [
                {
                    "product_id": "HP-P-0004",
                    "source_sku": "1154093",
                    "name": "Life N Soul - Bluetooth Over-the-Ear Headphones - White",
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
            "tracking_number": "DEMO-TRACK-MS-0004",
            "snapshot_at": "2026-10-21T00:00:00+08:00",
            "delivered_at": "2026-10-20T09:00:00+08:00",
            "items": [
                {
                    "product_id": "MS-P-0004",
                    "source_sku": "1682513",
                    "name": "Razer - Ouroboros Gaming Mouse - Black",
                    "model": "RZ01-00770100-R3U1",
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
            "tracking_number": "DEMO-TRACK-KB-0004",
            "snapshot_at": "2026-10-21T00:00:00+08:00",
            "delivered_at": "2026-10-20T09:00:00+08:00",
            "items": [
                {
                    "product_id": "KB-P-0004",
                    "source_sku": "1310702",
                    "name": "Razer - DeathStalker Ultimate Gaming Keyboard - Black",
                    "model": "RZ03-00790100-R3M1",
                    "quantity": 1,
                }
            ],
        },
    ]


class _EligibleRules:
    """记录全部查询参数并返回可确认退货规则的轻量测试替身。"""

    def __init__(self):
        self.queries: list[SupportQuery] = []

    def find(self, query: SupportQuery) -> SupportKnowledge:
        self.queries.append(query)
        return SupportKnowledge(
            id="TEST-R2-RETURN-RULE",
            category=query.category,
            question=query.issue,
            answer="测试退货规则：支持核对后进入待确认并提供模拟申请入口。",
            applicability="Codex R2 回归测试夹具",
            source={"handling": "return_eligible", "reference_text": "测试退货规则"},
            data_origin="synthetic_test_fixture",
        )


def _build_graph(tmp_path, responses, *, knowledge=None, db_name="r2_state.sqlite3"):
    orders_path = tmp_path / "orders.json"
    orders_path.write_text(json.dumps(_demo_orders(), ensure_ascii=False), encoding="utf-8")
    rules = knowledge if knowledge is not None else _EligibleRules()
    graph = create_order_agent(
        Settings(
            orders_path=orders_path,
            mock_return_scenario="eligible",
            after_sales_db_path=tmp_path / db_name,
        ),
        model=ScriptedChatModel(responses=responses),
        return_clock=lambda: NOW,
        support_repository=rules,
    )
    return graph, rules


def _say(graph, text: str, thread: str = "r2-thread"):
    return graph.invoke(
        {"messages": [{"role": "user", "content": text}]},
        config={"configurable": {"thread_id": thread}},
        context=USER,
    )


# =====================================================================
# P0-1: 修改退货原因后不再反复要求澄清（E38 1/3 失败与 E50 改因）
# =====================================================================


@pytest.mark.parametrize(
    "turn1_facts,turn2_args",
    [
        # 模式 1：用户明确说“退货原因改为左耳无声”，模型保守传 reason_update="uncertain"
        (
            [],
            {
                "order_id": HP_ORDER,
                "reason": "左耳无声",
                "turn_kind": "provide_information",
                "is_return_request": False,
                "reason_update": "uncertain",
            },
        ),
        # 模式 2：用户明确改原因，模型传 reason_update="keep" 但给了新 reason
        (
            [],
            {
                "order_id": HP_ORDER,
                "reason": "左耳无声",
                "turn_kind": "provide_information",
                "is_return_request": False,
                "reason_update": "keep",
            },
        ),
        # 模式 3：首轮未记 symptom，次轮改因带 replaces_quote="佩戴不舒服"（防 target uncertain）
        (
            [],
            {
                "order_id": HP_ORDER,
                "reason": "左耳无声",
                "turn_kind": "provide_information",
                "is_return_request": False,
                "reason_update": "replace",
                "reason_quote": "退货原因改为左耳无声",
                "reported_facts": [
                    {
                        "field": "symptom",
                        "value": "左耳无声",
                        "status": "explicit",
                        "quote": "左耳无声",
                        "relation": "correction",
                        "replaces_quote": "佩戴不舒服",
                    }
                ],
            },
        ),
        # 模式 4：首轮 quote 为整句片段，次轮 replaces_quote 为其中短词
        (
            [
                {
                    "field": "symptom",
                    "value": "佩戴不舒服",
                    "status": "explicit",
                    "quote": f"订单{HP_ORDER}耳机佩戴不舒服",
                }
            ],
            {
                "order_id": HP_ORDER,
                "reason": "左耳无声",
                "turn_kind": "provide_information",
                "is_return_request": False,
                "reason_update": "replace",
                "reason_quote": "退货原因改为左耳无声",
                "reported_facts": [
                    {
                        "field": "symptom",
                        "value": "左耳无声",
                        "status": "explicit",
                        "quote": "左耳无声",
                        "relation": "correction",
                        "replaces_quote": "佩戴不舒服",
                    }
                ],
            },
        ),
        # 模式 5：次轮改因同时误将同值新症状 relation 标为 uncertain
        (
            [
                {
                    "field": "symptom",
                    "value": "佩戴不舒服",
                    "status": "explicit",
                    "quote": "佩戴不舒服",
                }
            ],
            {
                "order_id": HP_ORDER,
                "reason": "左耳无声",
                "turn_kind": "provide_information",
                "is_return_request": False,
                "reason_update": "replace",
                "reason_quote": "退货原因改为左耳无声",
                "reported_facts": [
                    {
                        "field": "symptom",
                        "value": "左耳无声",
                        "status": "explicit",
                        "quote": "左耳无声",
                        "relation": "uncertain",
                    }
                ],
            },
        ),
    ],
)
def test_p0_1_e38_explicit_reason_change_never_loops_in_clarification(
    tmp_path, turn1_facts, turn2_args
):
    """E38 回归：模型传 uncertain/keep 或部分 replaces_quote 时，明确改因均直接重绑并确认成功。"""
    t1_args = {"order_id": HP_ORDER, "reason": "佩戴不舒服", "turn_kind": "request"}
    if turn1_facts:
        t1_args["reported_facts"] = turn1_facts
    graph, _ = _build_graph(
        tmp_path,
        responses=[
            tool_call("handle_return", t1_args),
            tool_call("handle_return", turn2_args),
        ],
    )
    t1 = _say(graph, f"订单{HP_ORDER}耳机佩戴不舒服，我明确申请退货。")
    assert t1["return_stage"] == "awaiting_confirmation"
    old_binding = t1["return_confirmation_payload"]

    t2 = _say(
        graph,
        f"修改这次申请：订单仍是{HP_ORDER}，退货原因改为左耳无声。先不要执行，请按新原因重新让我确认。",
    )
    assert t2["return_stage"] == "awaiting_confirmation"
    assert t2["return_reason"] == "左耳无声"
    assert t2["return_reason_update_pending"] is False
    assert t2["return_information_pending"] == {}
    assert t2["return_confirmation_payload"] != old_binding
    assert t2["return_confirmation_payload"]["reason"] == "左耳无声"
    assert "请确认这次是在补充已有问题" not in t2["messages"][-1].text
    assert "左耳无声" in t2["messages"][-1].text

    t3 = _say(graph, f"确认退货 {HP_ORDER}")
    assert t3["return_stage"] == "link_ready"
    assert t3["return_reason"] == "左耳无声"
    assert t3["return_result"]["url"].startswith("https://returns.example.invalid/")


@pytest.mark.parametrize(
    "reason_update,reason_quote",
    [
        ("replace", ""),
        ("replace", "原因说得不准确，按左耳无声处理"),
        ("uncertain", "这次申请请按左耳无声处理"),
    ],
)
def test_p0_1_e50_phrase_qing_an_chuli_replaces_reason_cleanly(
    tmp_path, reason_update, reason_quote
):
    """E50 第二轮“刚才的原因说得不准确，这次申请请按左耳无声处理”稳定更新原因，不报错不澄清。"""
    graph, _ = _build_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {"order_id": HP_ORDER, "reason": "佩戴不舒服", "turn_kind": "request"},
            ),
            tool_call(
                "handle_return",
                {
                    "order_id": HP_ORDER,
                    "reason": "左耳无声",
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reason_update": reason_update,
                    "reason_quote": reason_quote,
                },
            ),
        ],
    )
    _say(graph, f"订单{HP_ORDER}里HP-P-0004这副耳机，我明确申请退货，原因是佩戴不舒服。")
    t2 = _say(
        graph,
        "刚才的原因说得不准确，这次申请请按左耳无声处理，仍是同一订单同一商品；先重新核对规则，再让我确认，不要创建入口。",
    )
    assert t2["return_stage"] == "awaiting_confirmation"
    assert t2["return_reason"] == "左耳无声"
    assert t2["return_result"].get("code") is None
    assert not t2["return_result"].get("url")


@pytest.mark.parametrize(
    "order_id,initial_reason,supplement_text,new_symptom",
    [
        (
            MS_ORDER,
            "握着不舒服",
            "补充一下，它的左键也点不动，这是新增症状，不是在改申请原因。",
            "左键也点不动",
        ),
        (
            KB_ORDER,
            "手感不喜欢",
            "之前描述补充一下：空格键也没有响应，但暂时不修改申请原因。",
            "空格键也没有响应",
        ),
    ],
)
def test_p0_1_supplement_only_guard_never_overwrites_reason(
    tmp_path, order_id, initial_reason, supplement_text, new_symptom
):
    """防误改不变式：用户明确说明“不是在改申请原因/暂时不修改申请原因”时绝不覆盖原退货原因。"""
    graph, _ = _build_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {"order_id": order_id, "reason": initial_reason, "turn_kind": "request"},
            ),
            tool_call(
                "handle_return",
                {
                    "order_id": order_id,
                    "reason": new_symptom,
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reason_update": "keep",
                    "reported_facts": [
                        {
                            "field": "symptom",
                            "value": new_symptom,
                            "status": "explicit",
                            "quote": new_symptom,
                            "relation": "supplement",
                        }
                    ],
                },
            ),
        ],
    )
    _say(graph, f"订单{order_id}，我想退货，原因是{initial_reason}。")
    t2 = _say(graph, supplement_text)
    assert t2["return_stage"] == "awaiting_confirmation"
    assert t2["return_reason"] == initial_reason
    assert any(f["value"] == new_symptom for f in t2["return_reported_facts"].values())


# =====================================================================
# P0-2: 复杂耳机退货原文校验异常（E50 与 date-5/6，兼守防编造不变式）
# =====================================================================


def test_p0_2_e50_complex_headphone_return_tolerates_punctuation_and_paraphrase_grounded_to_quote(
    tmp_path,
):
    """E50 实机句：容忍标点、同义简写与可信订单型号/推断日期，稳定通过且落盘真实原文。"""
    e50_t1 = (
        f"订单{HP_ORDER}里HP-P-0004这副耳机，我明确申请退货，原因是佩戴不舒服。"
        "昨日签收、今天提出，配件齐全无外观磨损，未激活未维修，不是定制；"
        "购买时未确认不适用无理由。请先核对，不要直接执行。"
    )
    e50_t2 = (
        "刚才的原因说得不准确，这次申请请按左耳无声处理，仍是同一订单同一商品；"
        "先重新核对规则，再让我确认，不要创建入口。"
    )
    e50_t3 = "不是新订单，也没有让你直接办。请说明当前申请按什么原因处理；缺影响判断的信息再问我。"

    graph, _ = _build_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": HP_ORDER,
                    "target_product_id": "HP-P-0004",
                    "reason": "佩戴不舒服",
                    "turn_kind": "request",
                    "reported_facts": [
                        # 模型把“昨日签收”误推算为 ISO（如 E50-4-1）-> 回退原文绝不采信假 ISO
                        {
                            "field": "receipt_date",
                            "value": "2026-10-20",
                            "status": "explicit",
                            "quote": "昨日签收",
                        },
                        {
                            "field": "notice_date",
                            "value": "今日",
                            "status": "explicit",
                            "quote": "今天提出",
                        },
                        # 模型在 quote 里加了逗号、在 value 里简写“配件齐全，无磨损”
                        {
                            "field": "condition",
                            "value": "配件齐全，未维修",
                            "status": "explicit",
                            "quote": "配件齐全，无外观磨损，未激活，未维修",
                        },
                        {
                            "field": "wear",
                            "value": "无磨损",
                            "status": "explicit",
                            "quote": "配件齐全，无外观磨损",
                        },
                        {
                            "field": "activation",
                            "value": "未激活",
                            "status": "explicit",
                            "quote": "未激活、未维修",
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
                            "quote": "购买时未确认不适用无理由",
                        },
                        # 先调 query_order 后模型误塞本人订单型号 BE501-W -> 跳过不报错不伪造
                        {
                            "field": "product_model",
                            "value": "BE501-W",
                            "status": "explicit",
                            "quote": "BE501-W",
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
                    "reason_quote": "这次申请请按左耳无声处理",
                    "reported_facts": [
                        {
                            "field": "symptom",
                            "value": "左耳无声",
                            "status": "explicit",
                            "quote": "左耳无声",
                            "relation": "correction",
                        }
                    ],
                },
            ),
            tool_call(
                "handle_return",
                {
                    "order_id": HP_ORDER,
                    "target_product_id": "HP-P-0004",
                    "reason": "左耳无声",
                    "turn_kind": "progress",
                    "is_return_request": False,
                },
            ),
        ],
    )
    t1 = _say(graph, e50_t1)
    assert t1["return_stage"] == "awaiting_confirmation"
    assert t1["return_result"].get("code") is None
    facts = t1["return_reported_facts"]
    # 绝不存储模型推算出的 ISO 2026-10-20，也绝不把本人订单型号伪造成用户陈述。
    assert facts["receipt_date"]["value"] == "昨日签收"
    assert facts["receipt_date"]["status"] == "explicit"
    assert facts["notice_date"]["value"] == "今天"
    assert facts["wear"]["quote"] == "配件齐全无外观磨损"
    assert facts["wear"]["value"] == "配件齐全无外观磨损"
    assert facts["exception"]["value"] == "不是定制"
    assert facts["exception_acknowledgement"]["value"] == "购买时未确认不适用无理由"
    assert "product_model" not in facts

    t2 = _say(graph, e50_t2)
    assert t2["return_stage"] == "awaiting_confirmation"
    assert t2["return_reason"] == "左耳无声"
    assert not t2["return_result"].get("url")

    t3 = _say(graph, e50_t3)
    assert t3["return_stage"] == "awaiting_confirmation"
    assert t3["return_reason"] == "左耳无声"
    assert "左耳无声" in t3["messages"][-1].text
    assert not t3["return_result"].get("url")


@pytest.mark.parametrize(
    "user_text,bad_fact",
    [
        # 极性翻转：有明显磨损 -> 编造无磨损
        (
            f"订单{HP_ORDER}耳机有明显外观磨损，我想退货。",
            {"field": "wear", "value": "无磨损", "status": "explicit", "quote": "有明显外观磨损"},
        ),
        # 极性翻转：已经激活 -> 编造未激活
        (
            f"订单{HP_ORDER}耳机已经激活了，我想退货。",
            {"field": "activation", "value": "未激活", "status": "explicit", "quote": "已经激活了"},
        ),
        # 极性翻转：是定制刻字款 -> 编造非定制
        (
            f"订单{HP_ORDER}耳机是定制刻字款，我想退货。",
            {
                "field": "exception",
                "value": "非定制",
                "status": "explicit",
                "quote": "是定制刻字款",
            },
        ),
        # 无关原文强挂条件
        (
            f"订单{HP_ORDER}耳机佩戴不舒服，我明确申请退货。",
            {
                "field": "condition",
                "value": "完好无损",
                "status": "explicit",
                "quote": "我明确申请退货",
            },
        ),
        # 捏造不存在的商品型号（既不在用户原文也不在本人订单）
        (
            f"订单{HP_ORDER}这副耳机我想退货。",
            {
                "field": "product_model",
                "value": "WH-1000XM5",
                "status": "explicit",
                "quote": "这副耳机",
            },
        ),
        # 用购买窗口捏造签收日期
        (
            f"订单{HP_ORDER}购买不到七天，我想退货。",
            {
                "field": "receipt_date",
                "value": "2026-10-22",
                "status": "explicit",
                "quote": "购买不到七天",
            },
        ),
        # 篡改明确公历日期
        (
            f"订单{HP_ORDER}耳机2026年10月20日签收，我想退货。",
            {
                "field": "receipt_date",
                "value": "2026-10-22",
                "status": "explicit",
                "quote": "2026年10月20日签收",
            },
        ),
        # 篡改相对日期天偏移（昨日 -> 今天）
        (
            f"订单{HP_ORDER}耳机昨日签收，我想退货。",
            {"field": "receipt_date", "value": "今天", "status": "explicit", "quote": "昨日签收"},
        ),
        # 跨句号拼凑 quote
        (
            f"订单{HP_ORDER}耳机佩戴不舒服。昨日签收，我想退货。",
            {
                "field": "other",
                "value": "佩戴不舒服昨日签收",
                "status": "explicit",
                "quote": "佩戴不舒服。昨日签收",
            },
        ),
    ],
)
def test_p0_2_anti_fabrication_invariants_still_reject_unsupported_facts(
    tmp_path, user_text, bad_fact
):
    """防编造边界：极性翻转、无关原文、捏造型号/日期、跨句拼接均须报 UNSUPPORTED_USER_FACT。"""
    graph, _ = _build_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": HP_ORDER,
                    "reason": "佩戴不舒服",
                    "turn_kind": "request",
                    "reported_facts": [bad_fact],
                },
            )
        ],
    )
    res = _say(graph, user_text)
    assert res["return_stage"] == "collecting"
    assert res["return_result"]["code"] == "UNSUPPORTED_USER_FACT"


# =====================================================================
# P1-3: 键盘退货修改原因后转人工（E66 与 date-4/5/6-change）
# =====================================================================


def test_p1_3_ragflow_return_filters_product_and_fault_docs_and_avoids_keyboard_crowding():
    """键盘退货（空格键不响应）检索去掉英文目录名、扩窗 page_size=12 并同时过滤 _01/_02 文档。"""
    kb_chunks = [
        SimpleNamespace(
            id="kb-fault-1",
            document_name="KB_02_故障条件问答.md",
            content="## RAG-KB-K-SPACE-001 · 键盘空格键没有反应",
        ),
        SimpleNamespace(
            id="kb-fault-2",
            document_name="KB_02_故障条件问答.md",
            content="## RAG-KB-K-SPACE-002 · 罗技键盘空格键或单键在某程序失效",
        ),
        SimpleNamespace(
            id="kb-prod-1",
            document_name="KB_01_商品事实问答.md",
            content="## RAG-KB-P-0004 · Razer DeathStalker Ultimate Gaming Keyboard - Black",
        ),
        SimpleNamespace(
            id="kb-prod-2",
            document_name="KB_01_商品事实问答.md",
            content="## RAG-KB-P-0059 · Razer Deathstalker Essential Membrane Gaming Keyboard",
        ),
        SimpleNamespace(
            id="kb-fault-3",
            document_name="KB_02_故障条件问答.md",
            content="## RAG-KB-K-0001 · USB键盘无响应",
        ),
        SimpleNamespace(
            id="kb-policy-1",
            document_name="KB_03_售后规则场景_01.md",
            content=(
                "## RAG-KB-A-0113 · 质量问题与无理由区分 / C08\n\n"
                "将质量不符合要求与单纯不喜欢分开处理。"
            ),
        ),
    ]
    retrieve_calls = []
    seen_evidence_ids = []

    class _KeyboardClient(FakeRagClient):
        def retrieve(self, **kwargs):
            retrieve_calls.append(kwargs)
            return kb_chunks[: kwargs["page_size"]]

    def _select(messages):
        payload = json.loads(messages[1][1])
        seen_evidence_ids.append(list(payload["evidence"]))
        return RuleSelection(
            applicable=True,
            chunk_id="kb-policy-1",
            paragraph_start=1,
            paragraph_end=2,
            handling="return_eligible",
            decision="applicable",
        )

    repo = object.__new__(RagflowKnowledge)
    repo.client = _KeyboardClient()
    repo.dataset_name = "售后规则知识库"
    repo.assistant_name = "售后助手"
    repo.selector = SimpleNamespace(invoke=_select)

    result = repo.find(
        SupportQuery(
            category="keyboards",
            task="return",
            issue="退货规则与适用条件：用户报告：空格键不响应",
            environment="Razer - DeathStalker Ultimate Gaming Keyboard - Black",
            search_description="键盘空格键无响应",
        )
    )
    assert result is not None
    assert result.id == "kb-policy-1"
    assert result.source["handling"] == "return_eligible"
    assert retrieve_calls[0]["page_size"] == 12
    # 英文目录名不再污染退货检索问句，从而不再把 KB_01 顶进前五挤掉政策规则。
    assert "DeathStalker" not in retrieve_calls[0]["question"]
    assert "退货规则" in retrieve_calls[0]["question"]
    assert seen_evidence_ids == [["kb-policy-1"]]


def test_p1_3_ragflow_return_fallback_retrieve_when_all_top_hits_are_fault_or_product_docs():
    """首轮召回全为 _01/_02 时触发政策锚词补检；知识库空返仍严格报 RAG_NO_CANDIDATES。"""
    calls = []

    class _CrowdedClient(FakeRagClient):
        def retrieve(self, **kwargs):
            calls.append(kwargs["question"])
            if len(calls) == 1:
                return [
                    SimpleNamespace(
                        id="only-fault",
                        document_name="KB_02_故障条件问答.md",
                        content="故障步骤",
                    ),
                    SimpleNamespace(
                        id="only-prod",
                        document_name="KB_01_商品事实问答.md",
                        content="商品参数",
                    ),
                ]
            return [
                SimpleNamespace(
                    id="kb-policy-fallback",
                    document_name="00_售后规则依据与能力边界.md",
                    content=(
                        "## R06 · 质量问题与无理由区分\n\n"
                        "将质量不符合要求与单纯不喜欢分开处理。"
                    ),
                )
            ]

    repo = object.__new__(RagflowKnowledge)
    repo.client = _CrowdedClient()
    repo.dataset_name = "售后规则知识库"
    repo.assistant_name = "售后助手"
    repo.selector = Selector(
        RuleSelection(
            applicable=True,
            chunk_id="kb-policy-fallback",
            paragraph_start=1,
            paragraph_end=2,
            handling="return_eligible",
            decision="applicable",
        )
    )
    res = repo.find(
        SupportQuery(
            category="keyboards",
            task="return",
            issue="退货规则与适用条件：用户报告：空格键不响应",
        )
    )
    assert res.id == "kb-policy-fallback"
    assert len(calls) == 2

    # 知识库直接返回空列表时不得触发补检，仍严格抛 RAG_NO_CANDIDATES。
    empty_calls = []
    empty_client = FakeRagClient()
    empty_client.retrieve = lambda **kwargs: (empty_calls.append(kwargs), [])[1]
    repo.client = empty_client
    with pytest.raises(ValueError, match="RAG_NO_CANDIDATES"):
        repo.find(
            SupportQuery(
                category="keyboards",
                task="return",
                issue="退货规则与适用条件：用户报告：空格键不响应",
            )
        )
    assert len(empty_calls) == 1


def test_p1_3_date_change_keyboard_return_proceeds_to_confirmation_not_handoff(tmp_path):
    """date-4/5/6 与 E66：键盘退货改因“从手感不喜欢改成空格键不响应”顺利待确认，不误转人工。"""
    t1_text = (
        f"订单{KB_ORDER}商品KB-P-0004，我明确申请退货，原因是手感不喜欢。"
        "2026年10月20日签收，2026年10月21日提出，配件齐全无磨损，未激活未维修，"
        "非定制且购买时没有确认例外。请先核对不要执行。"
    )
    t2_text = (
        "还是这笔键盘订单，这次退货原因从手感不喜欢改成空格键不响应，"
        "先重新核对规则，再让我确认。"
    )

    graph, rules = _build_graph(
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
                            "field": "condition",
                            "value": "配件齐全",
                            "status": "explicit",
                            "quote": "配件齐全无磨损",
                        },
                        {
                            "field": "wear",
                            "value": "无磨损",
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
                            "value": "没有确认例外",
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
                    "reason": "空格键不响应",
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reason_update": "replace",
                    "reason_quote": "这次退货原因从手感不喜欢改成空格键不响应",
                    "reported_facts": [
                        {
                            "field": "symptom",
                            "value": "空格键不响应",
                            "status": "explicit",
                            "quote": "空格键不响应",
                            "relation": "correction",
                            "replaces_quote": "手感不喜欢",
                        }
                    ],
                },
            ),
        ],
    )
    t1 = _say(graph, t1_text)
    assert t1["return_stage"] == "awaiting_confirmation"
    assert t1["return_reported_facts"]["receipt_date"]["value"] == "2026-10-20"
    assert t1["return_reported_facts"]["notice_date"]["value"] == "2026-10-21"

    t2 = _say(graph, t2_text)
    assert t2["return_stage"] == "awaiting_confirmation"
    assert t2["return_reason"] == "空格键不响应"
    assert not t2.get("support_handoff")
    assert "空格键不响应" in t2["messages"][-1].text
    assert len(rules.queries) == 2

    t3 = _say(graph, f"确认退货 {KB_ORDER}")
    assert t3["return_stage"] == "link_ready"
    assert t3["return_reason"] == "空格键不响应"


def test_p1_3_same_message_multiple_condition_facts_merge_and_route_custom_to_exception(tmp_path):
    """实机烟测回归（#60）：同句拆出多条 condition（配件齐全无磨损/未维修/非定制）不误判冲突。"""
    t1_text = (
        f"订单{KB_ORDER}商品KB-P-0004，我明确申请退货，原因是手感不喜欢。"
        "2026年10月20日签收，2026年10月21日提出，配件齐全无磨损，未激活未维修，"
        "非定制且购买时没有确认例外。请先核对不要执行。"
    )
    t2_text = (
        "还是这笔键盘订单，这次退货原因从手感不喜欢改成空格键不响应，"
        "先重新核对规则，再让我确认。"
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
                            "field": "condition",
                            "value": "配件齐全无磨损",
                            "status": "explicit",
                            "quote": "配件齐全无磨损",
                        },
                        {
                            "field": "condition",
                            "value": "未维修",
                            "status": "explicit",
                            "quote": "未维修",
                        },
                        # 模型把“非定制”误标到 condition -> 自动转入 exception，不覆盖 condition
                        {
                            "field": "condition",
                            "value": "非定制",
                            "status": "explicit",
                            "quote": "非定制",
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
    t1 = _say(graph, t1_text)
    assert t1["return_stage"] == "awaiting_confirmation"
    assert t1["return_reported_facts"]["condition"]["status"] == "explicit"
    assert "配件齐全无磨损" in t1["return_reported_facts"]["condition"]["value"]
    assert "未维修" in t1["return_reported_facts"]["condition"]["value"]
    assert t1["return_reported_facts"]["exception"]["value"] == "非定制"
    assert t1["return_reported_facts"]["exception"]["status"] == "explicit"

    t2 = _say(graph, t2_text)
    assert t2["return_stage"] == "awaiting_confirmation"
    assert t2["return_reason"] == "空格键不响应"


def test_p1_3_same_message_polarity_contradiction_and_cross_turn_change_still_clarify(tmp_path):
    """边界不变式：同句极性自相矛盾与跨轮未说明纠正的条件变化仍必须保留待澄清。"""
    # 1) 同句极性矛盾（配件齐全 vs 配件缺失）-> 仍判 ambiguous 要求澄清
    graph_contra, _ = _build_graph(
        tmp_path,
        db_name="r2_contra.sqlite3",
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": KB_ORDER,
                    "reason": "手感不喜欢",
                    "turn_kind": "request",
                    "reported_facts": [
                        {
                            "field": "condition",
                            "value": "配件齐全",
                            "status": "explicit",
                            "quote": "配件齐全",
                        },
                        {
                            "field": "condition",
                            "value": "配件缺失",
                            "status": "explicit",
                            "quote": "配件缺失",
                        },
                    ],
                },
            )
        ],
    )
    c1 = _say(graph_contra, f"订单{KB_ORDER}键盘配件齐全，但又好像配件缺失，想退货。")
    assert c1["return_stage"] == "collecting"
    assert c1["return_reported_facts"]["condition"]["status"] == "ambiguous"
    assert "两次描述不同" in c1["messages"][-1].text

    # 2) 跨轮不同陈述（未标 correction）-> 仍判 ambiguous 要求澄清
    graph_cross, _ = _build_graph(
        tmp_path,
        db_name="r2_cross.sqlite3",
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": KB_ORDER,
                    "reason": "手感不喜欢",
                    "turn_kind": "request",
                    "reported_facts": [
                        {
                            "field": "condition",
                            "value": "配件齐全无磨损",
                            "status": "explicit",
                            "quote": "配件齐全无磨损",
                        }
                    ],
                },
            ),
            tool_call(
                "handle_return",
                {
                    "order_id": KB_ORDER,
                    "reason": "手感不喜欢",
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reported_facts": [
                        {
                            "field": "condition",
                            "value": "外壳有明显划痕",
                            "status": "explicit",
                            "quote": "外壳有明显划痕",
                        }
                    ],
                },
            ),
        ],
    )
    _say(graph_cross, f"订单{KB_ORDER}键盘配件齐全无磨损，我想退货。")
    c2 = _say(graph_cross, "外壳有明显划痕")
    assert c2["return_stage"] == "collecting"
    assert c2["return_reported_facts"]["condition"]["status"] == "ambiguous"
    assert "两次描述不同" in c2["messages"][-1].text


# =====================================================================
# P1-4: 相同退货日期表达 100% 确定性一致处理
# =====================================================================


@pytest.mark.parametrize("llm_status", ["explicit", "ambiguous"])
@pytest.mark.parametrize(
    "receipt_text,notice_text",
    [
        ("昨日签收", "今天提出"),
        ("昨天签收", "今天提出"),
        ("昨天刚签收", "今天提出"),
        ("前天签收", "今日提出"),
    ],
)
def test_p1_4_concrete_relative_dates_are_100pct_consistent_regardless_of_llm_status(
    tmp_path, llm_status, receipt_text, notice_text
):
    """相同单日相对日期，无论模型标 explicit 还是 ambiguous，代码均一致放行待确认。"""
    graph, _ = _build_graph(
        tmp_path,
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
                            "value": receipt_text,
                            "status": llm_status,
                            "quote": receipt_text,
                        },
                        {
                            "field": "notice_date",
                            "value": notice_text,
                            "status": llm_status,
                            "quote": notice_text,
                        },
                    ],
                },
            )
        ],
    )
    res = _say(
        graph,
        f"订单{MS_ORDER}商品MS-P-0004，我想退货，原因为握着不舒服。{receipt_text}{notice_text}。",
    )
    assert res["return_stage"] == "awaiting_confirmation"
    assert res["return_reported_facts"]["receipt_date"]["status"] == "explicit"
    assert res["return_reported_facts"]["notice_date"]["status"] == "explicit"


@pytest.mark.parametrize("llm_status", ["explicit", "ambiguous"])
@pytest.mark.parametrize("vague_text", ["前几天收到", "前阵子签收", "大概昨天签收", "最近签收"])
def test_p1_4_vague_dates_always_require_clarification_even_if_llm_marks_explicit(
    tmp_path, llm_status, vague_text
):
    """真正模糊的时间表达（前几天/前阵子/大概昨天/最近）一律确定性归为 ambiguous 并要求澄清。"""
    graph, _ = _build_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": MS_ORDER,
                    "reason": "握着不舒服",
                    "turn_kind": "request",
                    "reported_facts": [
                        {
                            "field": "receipt_date",
                            "value": vague_text,
                            "status": llm_status,
                            "quote": vague_text,
                        }
                    ],
                },
            )
        ],
    )
    res = _say(graph, f"订单{MS_ORDER}鼠标{vague_text}，握着不舒服想退货。")
    assert res["return_stage"] == "collecting"
    assert res["return_reported_facts"]["receipt_date"]["status"] == "ambiguous"
    assert "还不够明确" in res["messages"][-1].text


@pytest.mark.parametrize(
    "date_fmt,val_fmt",
    [
        ("2026年10月20日签收", "2026-10-20"),
        ("2026年10月20日签收", "2026年10月20日"),
        ("2026年10月20号签收", "2026-10-20"),
        ("2026/10/20签收", "2026-10-20"),
        ("2026.10.20签收", "2026.10.20"),
    ],
)
def test_p1_4_calendar_date_formats_normalize_identically_and_catch_conflicts(
    tmp_path, date_fmt, val_fmt
):
    """多种明确公历日期写法统一规范化为 ISO 2026-10-20，并支持未来日期及倒挂冲突校验。"""
    graph, _ = _build_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": KB_ORDER,
                    "reason": "手感不喜欢",
                    "turn_kind": "request",
                    "reported_facts": [
                        {
                            "field": "receipt_date",
                            "value": val_fmt,
                            "status": "explicit",
                            "quote": date_fmt,
                        }
                    ],
                },
            )
        ],
    )
    res = _say(graph, f"订单{KB_ORDER}键盘{date_fmt}，手感不喜欢想退货。")
    assert res["return_stage"] == "awaiting_confirmation"
    assert res["return_reported_facts"]["receipt_date"]["value"] == "2026-10-20"

    # 相对日期倒挂与中文未来日期（2026年10月29日签收）均稳定拦截 DATE_CONFLICT。
    graph_rev, _ = _build_graph(
        tmp_path,
        db_name="r2_rev.sqlite3",
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": KB_ORDER,
                    "reason": "手感不喜欢",
                    "turn_kind": "request",
                    "reported_facts": [
                        {
                            "field": "receipt_date",
                            "value": "今天签收",
                            "status": "explicit",
                            "quote": "今天签收",
                        },
                        {
                            "field": "notice_date",
                            "value": "昨天提出",
                            "status": "explicit",
                            "quote": "昨天提出",
                        },
                    ],
                },
            )
        ],
    )
    rev = _say(graph_rev, f"订单{KB_ORDER}键盘今天签收昨天提出退货。")
    assert rev["return_stage"] == "collecting"
    assert rev["return_result"]["code"] == "DATE_CONFLICT"

    graph_future, _ = _build_graph(
        tmp_path,
        db_name="r2_future.sqlite3",
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": KB_ORDER,
                    "reason": "手感不喜欢",
                    "turn_kind": "request",
                    "reported_facts": [
                        {
                            "field": "receipt_date",
                            "value": "2026年10月29日",
                            "status": "explicit",
                            "quote": "2026年10月29日签收",
                        }
                    ],
                },
            )
        ],
    )
    fut = _say(graph_future, f"订单{KB_ORDER}键盘2026年10月29日签收，我要退货。")
    assert fut["return_stage"] == "collecting"
    assert fut["return_result"]["code"] == "DATE_CONFLICT"


def test_p1_4_relative_date_synonym_repeat_does_not_create_false_ambiguity(tmp_path):
    """首轮“昨日签收”与次轮“昨天签收”属同一相对日，不应误判冲突或模糊。"""
    graph, _ = _build_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {
                    "order_id": MS_ORDER,
                    "reason": "握着不舒服",
                    "turn_kind": "request",
                    "reported_facts": [
                        {
                            "field": "receipt_date",
                            "value": "昨日签收",
                            "status": "explicit",
                            "quote": "昨日签收",
                        }
                    ],
                },
            ),
            tool_call(
                "handle_return",
                {
                    "order_id": MS_ORDER,
                    "reason": "握着不舒服",
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reported_facts": [
                        {
                            "field": "receipt_date",
                            "value": "昨天签收",
                            "status": "explicit",
                            "quote": "昨天签收",
                        }
                    ],
                },
            ),
        ],
    )
    _say(graph, f"订单{MS_ORDER}鼠标昨日签收，握着不舒服想退货。")
    second = _say(graph, "就是昨天签收的")
    assert second["return_stage"] == "awaiting_confirmation"
    assert second["return_reported_facts"]["receipt_date"]["status"] == "explicit"


# =====================================================================
# P2-8: 退货咨询耗时优化（并发实时绑定、内容寻址选规缓存、progress 零 RAG）
# =====================================================================


def test_p2_8_return_binding_checks_run_concurrently_and_live():
    """退货任务仍实时核验绑定（不读旧缓存），但 list_datasets 与 list_chats 并发执行减半往返。"""
    barrier = Barrier(2, timeout=3)
    calls = []

    class _ConcurrentClient(FakeRagClient):
        def list_datasets(self, **kwargs):
            calls.append("datasets")
            barrier.wait()
            return super().list_datasets(**kwargs)

        def list_chats(self, **kwargs):
            calls.append("chats")
            barrier.wait()
            return super().list_chats(**kwargs)

    repo = object.__new__(RagflowKnowledge)
    repo.client = _ConcurrentClient()
    repo.dataset_name = "售后规则知识库"
    repo.assistant_name = "售后助手"
    repo.selector = Selector(
        RuleSelection(
            applicable=True,
            chunk_id="chunk",
            paragraph_start=1,
            paragraph_end=1,
            handling="return_eligible",
            decision="applicable",
        )
    )
    res = repo.find(
        SupportQuery(category="headphones", task="return", issue="退货规则与适用条件：佩戴不舒服")
    )
    assert res.source["handling"] == "return_eligible"
    assert calls.count("datasets") == 1 and calls.count("chats") == 1


def test_p2_8_confirm_turn_hits_content_addressed_selection_cache_and_revalidates_on_rule_change(
    tmp_path, monkeypatch
):
    """确认退货仍实时绑定与检索，分块与条件未变时命中选规缓存（0 次额外选规 LLM）。"""
    clock = [100.0]
    monkeypatch.setattr("orderagent.integrations.ragflow.time.monotonic", lambda: clock[0])

    chunk_text = ["## RAG-HP-A-0001 · 无理由退货适用范围\n\n支持核对后提供模拟退货入口。"]
    selector_calls = 0
    retrieve_calls = 0

    class _DynamicClient(FakeRagClient):
        def retrieve(self, **kwargs):
            nonlocal retrieve_calls
            retrieve_calls += 1
            return [
                SimpleNamespace(
                    id="hp-policy-1",
                    document_name="HP_03_售后规则场景_01.md",
                    content=chunk_text[0],
                )
            ]

    def _counting_select(messages):
        nonlocal selector_calls
        selector_calls += 1
        return RuleSelection(
            applicable=True,
            chunk_id="hp-policy-1",
            paragraph_start=1,
            paragraph_end=2,
            handling="return_eligible",
            decision="applicable",
        )

    repo = RagflowKnowledge(Settings(ragflow_binding_cache_ttl_seconds=30), None)
    repo.client = _DynamicClient()
    repo.selector = SimpleNamespace(invoke=_counting_select)
    events = []
    repo._diagnostic = events.append

    graph, _ = _build_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {"order_id": HP_ORDER, "reason": "戴着不舒服", "turn_kind": "request"},
            )
        ],
        knowledge=repo,
    )
    t1 = _say(graph, f"我网购的耳机 {HP_ORDER} 戴着不舒服，我想退货。")
    assert t1["return_stage"] == "awaiting_confirmation"
    assert selector_calls == 1 and retrieve_calls == 1

    # 发送“确认退货 DEMO-HP-O-0004”：仍做实时检索（retrieve_calls==2），命中选规缓存！
    t2 = _say(graph, f"确认退货 {HP_ORDER}")
    assert t2["return_stage"] == "link_ready"
    assert retrieve_calls == 2
    assert selector_calls == 1
    assert any(
        e.get("stage") == "selection_metrics"
        and e.get("cached") is True
        and e.get("seconds") == 0.0
        for e in events
    )

    # 若远端知识库分块正文发生变化，必须穿透缓存重新调用选规模型。
    chunk_text[0] = "## RAG-HP-A-0001 · 无理由退货适用范围（已更新）\n\n最新规则正文。"
    same_query = SupportQuery(
        category="headphones",
        task="return",
        issue="退货规则与适用条件：用户报告：戴着不舒服",
        environment="Life N Soul - Bluetooth Over-the-Ear Headphones - White",
        original_statements=[f"我网购的耳机 {HP_ORDER} 戴着不舒服，我想退货。"],
    )
    repo.find(same_query)
    assert selector_calls == 2

    # TTL 过期后必须穿透缓存重新选规。
    clock[0] = 200.0
    repo.find(same_query)
    assert selector_calls == 3


def test_p2_8_unchanged_progress_query_skips_rag_completely(tmp_path):
    """在待确认阶段仅查询当前申请原因/进度（turn_kind=progress）时零 RAG 耗时直接回显。"""
    graph, rules = _build_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {"order_id": HP_ORDER, "reason": "左耳无声", "turn_kind": "request"},
            ),
            tool_call(
                "handle_return",
                {
                    "order_id": HP_ORDER,
                    "reason": "左耳无声",
                    "turn_kind": "progress",
                    "is_return_request": False,
                },
            ),
        ],
    )
    _say(graph, f"订单{HP_ORDER}耳机左耳无声，我想退货。")
    assert len(rules.queries) == 1
    prog = _say(graph, "麻烦说说现在这单是按什么原因登记的？")
    assert prog["return_stage"] == "awaiting_confirmation"
    assert "左耳无声" in prog["messages"][-1].text
    assert len(rules.queries) == 1


def test_prompts_sync_all_r2_return_and_presales_wear_bluetooth_guards():
    """验证提示词完整同步本次 5 项退货优化以及 @presales-wear-fixer 的佩戴方式与蓝牙补问约束。"""
    sys_prompt = load_prompt("order_system_prompt")
    rag_prompt = load_prompt("rag_selection_prompt")
    assert "form_factor / form_factor_display" in sys_prompt
    assert "in_ear/earbud" in sys_prompt
    assert "无需先额外调用query_order或record_issue_memory" in sys_prompt
    assert "turn_kind=progress" in sys_prompt
    assert "有线、USB/2.4G接收器与蓝牙" in rag_prompt
    assert "仅针对return任务" in rag_prompt
    assert "空格键不响应" in rag_prompt
    assert "昨日签收/昨天签收/今天提出" in rag_prompt
