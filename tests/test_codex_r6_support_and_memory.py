"""Codex R6 实机 Chrome 复测回归测试：蓝牙鼠标连接纠偏与忘单号记忆查询口径守卫。

全部采用口语化中文业务提问与离线夹具，不访问外网、DeepSeek 或真实 RAGFlow。
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from orderagent.agents.agent_factory import create_order_agent
from orderagent.middleware.tool_policy import (
    _contains_misleading_order_db_claim,
    _is_lost_order_id_inquiry_without_id,
)
from orderagent.prompts.order_prompt import load_prompt
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.schemas.support_schema import SupportKnowledge, SupportQuery
from orderagent.settings import Settings
from orderagent.support_symptoms import (
    advice_is_bluetooth_only,
    advice_is_usb_or_wired_only,
    authoritative_connection_mode,
    build_connection_clarification_question,
    detect_assumed_unstated_mouse_usb_connection,
    extract_explicit_environment,
    has_ambiguous_wireless_without_mode,
    has_known_connection,
    has_positive_bluetooth_connection,
    has_positive_usb_or_wired_connection,
    is_prior_advice_connection_superseded,
    strip_connection_tokens,
)
from orderagent.tools.issue_tools import create_issue_tools
from orderagent.tools.support_tools import (
    BLUETOOTH_MOUSE_NO_RULE_REASON,
    POST_CLARIFY_GENERAL_REASON,
    QualityAction,
    QualityDecisionContext,
    _merge_problem_environment,
    decide_quality_action,
)
from tests.fake_chat_model import ScriptedChatModel, tool_call
from tests.test_support_tools import RecordingGateway

USER = ToolContext(user_id="DEMO-U-004")

USB_RECEIVER_ADVICE_TEXT = (
    "先把无线鼠标的USB接收器拔下，稍等再插回，或换一个USB端口；"
    "如果插在集线器上，请改为直连电脑再试。若左键仍无反应，可能是单个按键硬件故障，需进一步检修。"
)
BT_MOUSE_ADVICE_TEXT = (
    "先确认鼠标电量充足并换个软件测试左键，再在 Windows 11 蓝牙设置里移除旧配对后重新配对试试。"
)


def _usb_mouse_kb() -> SupportKnowledge:
    return SupportKnowledge(
        id="RAG-MS-K-LEFT-001",
        category="mice",
        question="鼠标左键没有反应",
        answer=USB_RECEIVER_ADVICE_TEXT,
        customer_reply=USB_RECEIVER_ADVICE_TEXT,
        applicability="Windows 10/11 USB有线或USB接收器鼠标",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )


def _bt_mouse_kb() -> SupportKnowledge:
    return SupportKnowledge(
        id="RAG-MS-K-LEFT-003",
        category="mice",
        question="Windows蓝牙鼠标左键没有反应",
        answer=BT_MOUSE_ADVICE_TEXT,
        customer_reply=BT_MOUSE_ADVICE_TEXT,
        applicability="Windows 10/11 蓝牙鼠标",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )


def _no_rule_error() -> ValueError:
    err = ValueError("RAG_NO_APPLICABLE_RULE")
    err.rag_decision = "not_applicable"
    return err


# =====================================================================
# Bug 1.1 (P2): “不用插东西/不插线”口语无线绝不误判已确认 USB 或蓝牙
# =====================================================================


@pytest.mark.parametrize(
    "text",
    [
        "左键点不动，就那种不用插东西的鼠标，电脑win11。",
        "左键点不动，不插东西的鼠标，电脑win11",
        "我那个不用插线的鼠标左键点不动了，win11",
        "不插线的鼠标左键没反应，电脑是win11",
        "没插线的鼠标左键点不动，系统win11",
    ],
)
def test_r6_colloquial_no_cable_mouse_is_never_known_connection_and_triggers_wireless_clarify(text):
    """口语“不用插东西/不插东西/不用插线/不插线/没插线”均不得被当成已确认连接，且强制二选一补问。"""
    assert has_known_connection(text) is False
    assert has_positive_usb_or_wired_connection(text) is False
    assert has_positive_bluetooth_connection(text) is False
    assert has_ambiguous_wireless_without_mode(text) is True
    assert detect_assumed_unstated_mouse_usb_connection(USB_RECEIVER_ADVICE_TEXT, text) is True
    q = build_connection_clarification_question("mice", text)
    assert "蓝牙" in q and "USB" in q and "接收器" in q and "有线" not in q


def test_r6_negated_no_cable_with_bluetooth_extracts_bluetooth_only_not_wired():
    """复现 mouse-12 / m7-1 及带指示代词否定接收器：“没插那个小豆豆/小接收器，蓝牙连的”仅认蓝牙。"""
    text = "win11，左键突然失灵了，没插线，也没插那个小头，蓝牙连的啊。"
    assert extract_explicit_environment(text) == "Windows 11 蓝牙"
    assert has_positive_bluetooth_connection(text) is True
    assert has_positive_usb_or_wired_connection(text) is False
    assert has_ambiguous_wireless_without_mode(text) is False

    for bt_neg_dongle in (
        "没插那个小豆豆，蓝牙连的",
        "没插这个USB接收器，是蓝牙连的",
        "没插那个小接收器，蓝牙连的",
        "没插着那个USB接收器，蓝牙配对的啊",
    ):
        assert extract_explicit_environment(bt_neg_dongle) == "蓝牙"
        assert has_positive_bluetooth_connection(bt_neg_dongle) is True
        assert has_positive_usb_or_wired_connection(bt_neg_dongle) is False
        assert authoritative_connection_mode(bt_neg_dongle) == "bluetooth"


@pytest.mark.parametrize(
    "text",
    [
        "左键点不动，有线鼠标，Win11",
        "就插着根线的那种",
        "鼠标左键又点不动了，win11，我没用蓝牙，插着个小豆豆。",
        "鼠标左边按了没反应啊，我是win11，电脑上插了个小接收器。",
    ],
)
def test_r6_explicit_wired_or_dongle_controls_remain_positive_usb_wired(text):
    """正向对照：明确有线、插着根线、小豆豆/小接收器仍正确识别为 USB/有线，不被误拦。"""
    assert has_positive_usb_or_wired_connection(text) is True
    assert detect_assumed_unstated_mouse_usb_connection(USB_RECEIVER_ADVICE_TEXT, text) is False


@pytest.mark.parametrize(
    "llm_hallucinated_env,llm_hallucinated_issue,repo_mode",
    [
        # 复现 slang-1 / mouse1 (1/9): 模型把“不用插东西”猜成 USB接收器 并拿到纯 USB 建议
        ("Win11 USB接收器", "左键点不动，无线鼠标", "usb_advice"),
        # 复现 repeat-7 / mouse1 (1/9): 模型把“不用插东西”猜成 蓝牙 导致首轮直接转人工
        ("Win11 蓝牙", "蓝牙鼠标左键点不动", "no_rule"),
        # 复现 repeat-9 / mouse1 (1/9): 模型把“不用插东西”猜成 USB 导致首轮直接转人工
        ("Win11 USB", "左键点不动", "no_rule"),
    ],
)
def test_r6_bug1_turn1_no_cable_mouse_strips_hallucinated_connection_and_clarifies(
    tmp_path, llm_hallucinated_env, llm_hallucinated_issue, repo_mode
):
    """复现 slang-1/repeat-7/repeat-9 首轮：剥离模型臆测连接词并补问蓝牙或接收器。"""
    seen_queries: list[SupportQuery] = []

    class RecordingRepo:
        def find(self, query: SupportQuery):
            seen_queries.append(query)
            if repo_mode == "usb_advice":
                return _usb_mouse_kb()
            raise _no_rule_error()

    gw = RecordingGateway()
    tag = abs(hash(llm_hallucinated_env)) % 999
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / f"r6_t1_{repo_mode}_{tag}.db"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {
                        "category": "mice",
                        "issue": llm_hallucinated_issue,
                        "environment": llm_hallucinated_env,
                    },
                    "q-t1",
                )
            ]
        ),
        handoff_gateway=gw,
        support_repository=RecordingRepo(),
        issue_repository=IssueRepository(
            tmp_path / f"r6_t1_chat_{abs(hash(llm_hallucinated_env)) % 999}.db"
        ),
    )
    user_turn1 = "左键点不动，就那种不用插东西的鼠标，电脑win11。"
    state = graph.invoke(
        {"messages": [HumanMessage(content=user_turn1, id="r6-m1")]},
        config={"configurable": {"thread_id": f"t-r6-m1-{abs(hash(llm_hallucinated_env)) % 999}"}},
        context=ToolContext(user_id=USER.user_id, conversation_id="conv-r6-t1"),
    )
    assert state["support_phase"] == "awaiting_information"
    assert not gw.requests
    reply = state["messages"][-1].text
    assert "蓝牙" in reply and "接收器" in reply
    assert "拔下" not in reply and "USB端口" not in reply
    assert len(seen_queries) == 1
    assert "蓝牙" not in seen_queries[0].environment
    assert "USB" not in seen_queries[0].environment
    assert "接收器" not in seen_queries[0].environment
    assert "无线" in seen_queries[0].environment


# =====================================================================
# Bug 1.2 (P2): “对，蓝牙配对的啊” 纠偏必绕过 ASK_LAST_RESULT 且支持双向纠偏
# =====================================================================


def test_r6_prior_advice_superseding_and_environment_override_unit_controls():
    """验证单连接建议失效检测与环境覆盖（USB→蓝牙、蓝牙→有线/接收器、同连接保留）。"""
    assert advice_is_usb_or_wired_only(USB_RECEIVER_ADVICE_TEXT) is True
    assert advice_is_bluetooth_only(USB_RECEIVER_ADVICE_TEXT) is False
    assert advice_is_bluetooth_only(BT_MOUSE_ADVICE_TEXT) is True
    assert advice_is_usb_or_wired_only(BT_MOUSE_ADVICE_TEXT) is False

    # 1) USB 建议后用户改口蓝牙 -> 失效
    assert (
        is_prior_advice_connection_superseded(USB_RECEIVER_ADVICE_TEXT, "对，蓝牙配对的啊。")
        is True
    )
    assert (
        is_prior_advice_connection_superseded(
            USB_RECEIVER_ADVICE_TEXT, "我看错了，不是插线的，是蓝牙。"
        )
        is True
    )
    # 2) 蓝牙建议后用户改口有线/USB接收器 -> 失效
    assert (
        is_prior_advice_connection_superseded(
            BT_MOUSE_ADVICE_TEXT, "不对，我这个是有线USB鼠标。"
        )
        is True
    )
    assert (
        is_prior_advice_connection_superseded(
            BT_MOUSE_ADVICE_TEXT, "搞错了，不是蓝牙的，插着USB接收器呢。"
        )
        is True
    )
    # 3) 同连接追问 / 否定蓝牙追问 -> 不失效，正常走 ASK_LAST_RESULT
    assert (
        is_prior_advice_connection_superseded(
            USB_RECEIVER_ADVICE_TEXT, "左键还是点不动啊", "Windows 11 有线"
        )
        is False
    )
    assert (
        is_prior_advice_connection_superseded(
            USB_RECEIVER_ADVICE_TEXT, "不是蓝牙，还是点不动", "Windows 11"
        )
        is False
    )

    # 4) 环境合并：最新连接覆盖旧冲突连接，且保留 Windows 11
    merged_bt = _merge_problem_environment(
        "Windows 11 USB接收器", "蓝牙", None, latest_user="对，蓝牙配对的啊。"
    )
    assert "Windows 11" in merged_bt and "蓝牙" in merged_bt
    assert "USB" not in merged_bt and "接收器" not in merged_bt

    merged_wired = _merge_problem_environment(
        "Windows 11 蓝牙", "有线", None, latest_user="不是蓝牙，是插线的"
    )
    assert "Windows 11" in merged_wired and "有线" in merged_wired
    assert "蓝牙" not in merged_wired
    assert strip_connection_tokens("Windows 11 无线", mode="all") == "Windows 11 无线"


def test_r6_bug1_turn2_bluetooth_correction_bypasses_ask_last_result_decision_level():
    """纯决策层复现 slang-1 / mouse2：已有 USB 建议时用户答“对，蓝牙配对的啊。”绝不追问拔插 USB。"""
    prior_usb_advice = _usb_mouse_kb().model_dump(mode="json")
    t1_text = "左键点不动，就那种不用插东西的鼠标，电脑win11。"
    t2_text = "对，蓝牙配对的啊。"

    # A) 当前无蓝牙鼠标左键知识库 -> 绕过 B07 ASK_LAST_RESULT，直接诚实蓝牙缺口转人工
    d_gap = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice",
                issue="左键点不动",
                environment="Windows 11 蓝牙",
                original_statements=[t1_text, t2_text],
                is_question=True,
            ),
            effective_env="Windows 11 蓝牙",
            current_turn_env="蓝牙",
            latest_user=t2_text,
            all_user_statements=(t1_text, t2_text),
            grounded_user_statements=(t1_text, t2_text),
            last_advice=prior_usb_advice,
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
            selector_last_advice_feedback="not_reported",
            selector_unconfirmed_steps=("拔插USB接收器", "更换USB端口或改直连"),
        )
    )
    assert d_gap.action == QualityAction.HANDOFF
    assert d_gap.branch == "B10_RETRIEVAL_ERROR_HANDOFF"
    assert BLUETOOTH_MOUSE_NO_RULE_REASON in d_gap.reason
    assert POST_CLARIFY_GENERAL_REASON in d_gap.reason
    assert d_gap.diagnostic is not None
    assert d_gap.diagnostic[1]["failure_reasons"] == ["BLUETOOTH_MOUSE_KB_GAP"]

    # B) 上传蓝牙补充知识库后 -> 绕过 ASK_LAST_RESULT，直接给出有依据蓝牙排查步骤
    d_bt = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice",
                issue="左键点不动",
                environment="Windows 11 蓝牙",
                original_statements=[t1_text, t2_text],
                is_question=True,
            ),
            effective_env="Windows 11 蓝牙",
            current_turn_env="蓝牙",
            latest_user=t2_text,
            all_user_statements=(t1_text, t2_text),
            grounded_user_statements=(t1_text, t2_text),
            last_advice=prior_usb_advice,
            knowledge=_bt_mouse_kb(),
        )
    )
    assert d_bt.action == QualityAction.ADVISE
    assert d_bt.branch == "B20_ADVISE"
    assert "重新配对" in d_bt.message
    assert "拔插" not in d_bt.message and "USB端口" not in d_bt.message

    # C) 反向纠偏：先前给了蓝牙建议，用户改口插着 USB 接收器 -> 绕过 ASK_LAST_RESULT 给 USB 排查
    prior_bt_advice = _bt_mouse_kb().model_dump(mode="json")
    t2_usb = "不对，我看错了，是插着USB接收器的。"
    d_rev = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice",
                issue="左键点不动",
                environment="Windows 11 USB接收器",
                original_statements=["我的鼠标左键点不动，win11", t2_usb],
                is_question=True,
            ),
            effective_env="Windows 11 USB接收器",
            current_turn_env="USB接收器",
            latest_user=t2_usb,
            all_user_statements=("我的鼠标左键点不动，win11", t2_usb),
            grounded_user_statements=("我的鼠标左键点不动，win11", t2_usb),
            last_advice=prior_bt_advice,
            knowledge=_usb_mouse_kb(),
        )
    )
    assert d_rev.action == QualityAction.ADVISE
    assert d_rev.branch == "B20_ADVISE"
    assert "USB接收器" in d_rev.message
    assert "重新配对" not in d_rev.message


@pytest.mark.parametrize(
    "turn1_mode,selector_q,selector_slot",
    [
        # 1) Turn 1 走了 B16_RULE_CLARIFY (无 FLAG_NO_RULE_CLARIFIED) + Turn 2 选规提 model 补问
        ("b16_clarify", "请问这款鼠标的品牌和型号是什么？", "model"),
        # 2) Turn 1 走了 B16_RULE_CLARIFY + Turn 2 选规提 other 补问 (如 mouse-12/m7-1)
        (
            "b16_clarify",
            "鼠标是能通过蓝牙使用但只有左键失灵，还是蓝牙连接本身也需要重新确认？",
            "other",
        ),
        # 3) Turn 1 误落 USB 建议 (prior_advice_superseded=True) + Turn 2 选规提 model 补问
        ("usb_override", "请问这款鼠标的品牌和型号是什么？", "model"),
        # 4) Turn 1 误落 USB 建议 + Turn 2 选规提 other 补问
        (
            "usb_override",
            "鼠标是能通过蓝牙使用但只有左键失灵，还是蓝牙连接本身也需要重新确认？",
            "other",
        ),
    ],
)
def test_r6_bug1_turn2_bt_mouse_skips_b09_reclarify_even_with_selector_question(
    turn1_mode, selector_q, selector_slot
):
    """确认 Win11+蓝牙鼠标在首轮连接补问或 USB 覆盖后，即使选规带 model/other 补问也直达 B10。"""
    t1_text = "左键点不动，就那种不用插东西的鼠标，电脑win11。"
    t2_text = "对，蓝牙配对的啊。"
    asked = (
        ("这款鼠标目前是用蓝牙还是 USB/2.4G 接收器连接的？",)
        if turn1_mode == "b16_clarify"
        else ()
    )
    last_advice = _usb_mouse_kb().model_dump(mode="json") if turn1_mode == "usb_override" else {}

    decision = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice",
                issue="左键点不动",
                environment="Windows 11 蓝牙",
                original_statements=[t1_text, t2_text],
                is_question=(turn1_mode == "usb_override"),
            ),
            effective_env="Windows 11 蓝牙",
            current_turn_env="蓝牙",
            latest_user=t2_text,
            all_user_statements=(t1_text, t2_text),
            grounded_user_statements=(t1_text, t2_text),
            last_advice=last_advice,
            asked_questions=asked,
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
            selector_clarifying_question=selector_q,
            selector_clarifying_slot=selector_slot,
        )
    )
    assert decision.action == QualityAction.HANDOFF
    assert decision.branch == "B10_RETRIEVAL_ERROR_HANDOFF"
    assert BLUETOOTH_MOUSE_NO_RULE_REASON in decision.reason
    assert POST_CLARIFY_GENERAL_REASON in decision.reason
    assert decision.diagnostic is not None
    assert decision.diagnostic[1]["failure_reasons"] == ["BLUETOOTH_MOUSE_KB_GAP"]

    # 对照：若首轮未提操作系统，Turn 2 缺系统时仍允许 B09 追问系统
    no_os_t1 = "左键点不动，就那种不用插东西的鼠标。"
    d_no_os = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice",
                issue="左键点不动",
                environment="蓝牙",
                original_statements=[no_os_t1, t2_text],
                is_question=False,
            ),
            effective_env="蓝牙",
            current_turn_env="蓝牙",
            latest_user=t2_text,
            all_user_statements=(no_os_t1, t2_text),
            grounded_user_statements=(no_os_t1, t2_text),
            asked_questions=("这款鼠标目前是用蓝牙还是 USB/2.4G 接收器连接的？",),
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
            selector_clarifying_question="您当前使用的是 Windows 还是 macOS 系统？",
            selector_clarifying_slot="system",
        )
    )
    assert d_no_os.action == QualityAction.CLARIFY
    assert d_no_os.branch == "B09_NO_RULE_LOW_RISK_CLARIFY"


def test_r6_bug1_section_5c_confirmed_bt_mouse_rejects_usb_only_rule_and_redundant_conn_clarify():
    """复现串行实测 #183：已确认蓝牙鼠标时，5C 拦截 USB-only 规则与重复追问纯蓝牙/USB接收器。"""
    t1_text = "左键点不动，就那种不用插东西的鼠标，电脑win11。"
    t2_text = "对，蓝牙配对的啊。"
    asked_t1 = ("这款鼠标目前是用蓝牙还是 USB/2.4G 接收器连接的？",)

    # A) 复现 R6_MOUSE_BT_CORRECTION#1 t2：选规对 RAG-MS-K-LEFT-001 返回 handling="clarify"
    #    追问“这台鼠标是纯蓝牙连接，还是也支持USB接收器连接？” -> 强转 B10 BLUETOOTH_MOUSE_KB_GAP
    redundant_clarify_kb = SupportKnowledge(
        id="RAG-MS-K-LEFT-001",
        category="mice",
        question="鼠标左键没有反应",
        answer=USB_RECEIVER_ADVICE_TEXT,
        customer_reply="",
        applicability="Windows 10/11 USB有线鼠标或USB接收器；不是蓝牙专用说明。",
        source={"handling": "clarify"},
        missing_information=["这台鼠标是纯蓝牙连接，还是也支持USB接收器连接？"],
        data_origin="ragflow_retrieval",
    )
    d_cl = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice",
                issue="左键点不动",
                environment="Windows 11 蓝牙",
                original_statements=[t1_text, t2_text],
                is_question=False,
            ),
            effective_env="Windows 11 蓝牙",
            current_turn_env="蓝牙",
            latest_user=t2_text,
            all_user_statements=(t1_text, t2_text),
            grounded_user_statements=(t1_text, t2_text),
            asked_questions=asked_t1,
            knowledge=redundant_clarify_kb,
        )
    )
    assert d_cl.action == QualityAction.HANDOFF
    assert d_cl.branch == "B10_RETRIEVAL_ERROR_HANDOFF"
    assert d_cl.error_code == "RAG_NO_APPLICABLE_RULE"
    assert POST_CLARIFY_GENERAL_REASON in d_cl.reason
    assert BLUETOOTH_MOUSE_NO_RULE_REASON in d_cl.reason
    assert d_cl.diagnostic == (
        "rag_diagnostic",
        {
            "stage": "no_applicable_rule_handoff",
            "error_code": "RAG_NO_APPLICABLE_RULE",
            "failure_reasons": ["BLUETOOTH_MOUSE_KB_GAP"],
        },
    )

    # B) 已确认蓝牙鼠标但 5C 收到 USB-only basic_troubleshooting -> 同样拦截转 B10 KB_GAP
    d_usb = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice",
                issue="左键点不动",
                environment="Windows 11 蓝牙",
                original_statements=["我的蓝牙鼠标左键点不动，win11"],
                is_question=True,
            ),
            effective_env="Windows 11 蓝牙",
            current_turn_env="蓝牙",
            latest_user="我的蓝牙鼠标左键点不动，win11",
            all_user_statements=("我的蓝牙鼠标左键点不动，win11",),
            grounded_user_statements=("我的蓝牙鼠标左键点不动，win11",),
            knowledge=_usb_mouse_kb(),
        )
    )
    assert d_usb.action == QualityAction.HANDOFF
    assert d_usb.branch == "B10_RETRIEVAL_ERROR_HANDOFF"
    assert d_usb.error_code == "RAG_NO_APPLICABLE_RULE"
    assert BLUETOOTH_MOUSE_NO_RULE_REASON in d_usb.reason
    assert d_usb.diagnostic is not None
    assert d_usb.diagnostic[1]["failure_reasons"] == ["BLUETOOTH_MOUSE_KB_GAP"]

    # C) 正向对照 1：上传 MS_06 后的蓝牙规则（含“不适用于 USB 有线/接收器”声明）正常放行 ADVISE
    bt_ms06_kb = SupportKnowledge(
        id="RAG-MS-K-LEFT-003",
        category="mice",
        question="Windows蓝牙鼠标左键没有反应",
        answer=(
            "仅适用于 Windows 10/11 蓝牙鼠标（不适用于 USB 有线或 USB 接收器）。"
            + BT_MOUSE_ADVICE_TEXT
        ),
        customer_reply=BT_MOUSE_ADVICE_TEXT,
        applicability="Windows 10/11 蓝牙鼠标；明确不适用于 USB 有线鼠标或 USB 接收器。",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )
    d_bt_ok = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice",
                issue="左键点不动",
                environment="Windows 11 蓝牙",
                original_statements=[t1_text, t2_text],
                is_question=False,
            ),
            effective_env="Windows 11 蓝牙",
            current_turn_env="蓝牙",
            latest_user=t2_text,
            all_user_statements=(t1_text, t2_text),
            grounded_user_statements=(t1_text, t2_text),
            asked_questions=asked_t1,
            knowledge=bt_ms06_kb,
        )
    )
    assert d_bt_ok.action == QualityAction.ADVISE
    assert d_bt_ok.branch == "B20_ADVISE"
    assert "重新配对" in d_bt_ok.message

    # D) 正向对照 2：蓝牙规则因缺少操作系统而 clarify 追问系统 -> 正常放行 CLARIFY
    bt_os_clarify_kb = SupportKnowledge(
        id="RAG-MS-K-LEFT-003",
        category="mice",
        question="Windows蓝牙鼠标左键没有反应",
        answer="需先确认操作系统是否为 Windows 10/11 蓝牙鼠标环境。",
        customer_reply="",
        applicability="Windows 10/11 蓝牙鼠标；明确不适用于 USB 有线或 USB 接收器。",
        source={"handling": "clarify"},
        missing_information=["你当前连接的是什么操作系统（Windows 还是 macOS）？"],
        data_origin="ragflow_retrieval",
    )
    d_bt_os = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice",
                issue="左键点不动",
                environment="蓝牙",
                original_statements=["我的蓝牙鼠标左键点不动"],
                is_question=True,
            ),
            effective_env="蓝牙",
            current_turn_env="蓝牙",
            latest_user="我的蓝牙鼠标左键点不动",
            all_user_statements=("我的蓝牙鼠标左键点不动",),
            grounded_user_statements=("我的蓝牙鼠标左键点不动",),
            knowledge=bt_os_clarify_kb,
        )
    )
    assert d_bt_os.action == QualityAction.CLARIFY
    assert d_bt_os.branch == "B16_RULE_CLARIFY"
    assert "操作系统" in d_bt_os.message


@pytest.mark.parametrize("has_bt_kb", [False, True])
def test_r6_bug1_end_to_end_forced_turn1_usb_advice_then_turn2_bluetooth_correction(
    tmp_path, has_bt_kb
):
    """端到端复现 slang-1 / mouse1..2：首轮误落 USB 建议后，次轮“对，蓝牙配对的啊。”不追问 USB。"""
    seen_queries: list[SupportQuery] = []

    class DualKbRepo:
        def find(self, query: SupportQuery):
            seen_queries.append(query)
            if has_positive_bluetooth_connection(query.environment):
                if has_bt_kb:
                    return _bt_mouse_kb()
                err = _no_rule_error()
                err.rag_last_advice_feedback = "not_reported"
                err.rag_unconfirmed_steps = ["拔插USB接收器", "更换USB端口或改直连"]
                raise err
            return _usb_mouse_kb()

    gw = RecordingGateway()
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / f"r6_bt_corr_{has_bt_kb}.db"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {
                        "category": "mice",
                        "issue": "左键点不动",
                        "environment": "蓝牙",
                        "is_question": True,
                    },
                    "q-bt-t2",
                )
            ]
        ),
        handoff_gateway=gw,
        support_repository=DualKbRepo(),
        issue_repository=IssueRepository(tmp_path / f"r6_bt_corr_chat_{has_bt_kb}.db"),
    )
    cfg = {"configurable": {"thread_id": f"t-r6-bt-corr-{has_bt_kb}"}}
    ctx = ToolContext(user_id=USER.user_id, conversation_id=f"conv-r6-bt-corr-{has_bt_kb}")
    pkey = "mice:__unbound__#0"
    # 模拟 slang-1 / mouse1 首轮已进入 advised 且误存 USB 接收器建议与环境
    graph.update_state(
        cfg,
        {
            "messages": [
                HumanMessage(content="左键点不动，就那种不用插东西的鼠标，电脑win11。", id="m-t1"),
                AIMessage(content=USB_RECEIVER_ADVICE_TEXT, id="a-t1"),
            ],
            "active_support_topic": "quality",
            "support_question_scope": "mice:__unbound__",
            "support_problem_key": pkey,
            "support_question_count": 1,
            "support_issue": "左键点不动",
            "support_phase": "advised",
            "support_advice": _usb_mouse_kb().model_dump(mode="json"),
            "support_advice_history": {pkey: [USB_RECEIVER_ADVICE_TEXT]},
            "support_environment_history": {pkey: "Windows 11 USB接收器"},
        },
    )

    t2 = graph.invoke(
        {"messages": [HumanMessage(content="对，蓝牙配对的啊。", id="m-t2")]},
        config=cfg,
        context=ctx,
    )
    assert len(seen_queries) == 1
    assert "蓝牙" in seen_queries[0].environment
    assert "Windows 11" in seen_queries[0].environment
    assert "USB" not in seen_queries[0].environment
    assert "接收器" not in seen_queries[0].environment
    assert seen_queries[0].last_displayed_advice == ""

    reply = t2["messages"][-1].text
    assert "拔插" not in reply and "USB端口" not in reply and "试过了吗" not in reply
    if has_bt_kb:
        assert t2["support_phase"] == "advised"
        assert "重新配对" in reply
        assert not gw.requests
    else:
        assert t2["support_phase"] == "transferred"
        assert "知识库暂未覆盖蓝牙鼠标该故障的自助排查步骤" in reply
        assert "不套用USB鼠标排查" in reply
        assert len(gw.requests) == 1


def test_r6_bug1_end_to_end_reverse_correction_bluetooth_advice_to_wired_usb(tmp_path):
    """端到端反向纠偏：首轮给蓝牙建议，次轮改口插着 USB 线 -> 绕过 ASK_LAST_RESULT 给 USB 排查。"""
    seen_queries: list[SupportQuery] = []

    class Repo:
        def find(self, query: SupportQuery):
            seen_queries.append(query)
            if has_positive_usb_or_wired_connection(query.environment):
                return _usb_mouse_kb()
            return _bt_mouse_kb()

    gw = RecordingGateway()
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "r6_bt_to_usb.db"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {
                        "category": "mice",
                        "issue": "左键点不动",
                        "environment": "Windows 11 蓝牙",
                        "is_question": True,
                    },
                    "rev-1",
                ),
                tool_call(
                    "query_quality_support",
                    {
                        "category": "mice",
                        "issue": "左键点不动",
                        "environment": "有线 USB",
                        "is_question": True,
                    },
                    "rev-2",
                ),
            ]
        ),
        handoff_gateway=gw,
        support_repository=Repo(),
        issue_repository=IssueRepository(tmp_path / "r6_bt_to_usb_chat.db"),
    )
    cfg = {"configurable": {"thread_id": "t-r6-bt-to-usb"}}
    ctx = ToolContext(user_id=USER.user_id, conversation_id="conv-r6-bt-to-usb")

    t1 = graph.invoke(
        {"messages": [HumanMessage(content="我的蓝牙鼠标左键点不动，Win11", id="rev-m1")]},
        config=cfg,
        context=ctx,
    )
    assert t1["support_phase"] == "advised"
    assert "重新配对" in t1["messages"][-1].text

    t2 = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content="哦不好意思我看错了，不是蓝牙的，插着根USB线呢", id="rev-m2"
                )
            ]
        },
        config=cfg,
        context=ctx,
    )
    assert t2["support_phase"] == "advised"
    reply2 = t2["messages"][-1].text
    assert "USB" in reply2 and "重新配对" not in reply2 and "试过了吗" not in reply2
    assert "蓝牙" not in seen_queries[-1].environment
    assert "Windows 11" in seen_queries[-1].environment
    assert seen_queries[-1].last_displayed_advice == ""
    assert not gw.requests


def test_r6_bug1_reverse_control_wired_mouse_keeps_normal_usb_advice_and_ask_last_result(tmp_path):
    """反向对照：明确有线鼠标在 Win11 首轮给 USB 排查，次轮未汇报结果仍正常走 ASK_LAST_RESULT。"""

    class WiredRepo:
        def __init__(self):
            self.calls = 0

        def find(self, query: SupportQuery):
            self.calls += 1
            if self.calls == 1:
                return _usb_mouse_kb()
            raise _no_rule_error()

    gw = RecordingGateway()
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "r6_wired_ctrl.db"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {
                        "category": "mice",
                        "issue": "左键点不动",
                        "environment": "Windows 11 有线",
                        "is_question": True,
                    },
                    "w-1",
                ),
                tool_call(
                    "query_quality_support",
                    {
                        "category": "mice",
                        "issue": "左键还是点不动",
                        "environment": "Windows 11 有线",
                        "is_question": True,
                    },
                    "w-2",
                ),
            ]
        ),
        handoff_gateway=gw,
        support_repository=WiredRepo(),
        issue_repository=IssueRepository(tmp_path / "r6_wired_ctrl_chat.db"),
    )
    cfg = {"configurable": {"thread_id": "t-r6-wired-ctrl"}}
    ctx = ToolContext(user_id=USER.user_id, conversation_id="conv-r6-wired-ctrl")

    s1 = graph.invoke(
        {"messages": [HumanMessage(content="左键点不动，有线鼠标，Win11", id="w-m1")]},
        config=cfg,
        context=ctx,
    )
    assert s1["support_phase"] == "advised"
    assert "USB" in s1["messages"][-1].text
    assert not gw.requests

    s2 = graph.invoke(
        {"messages": [HumanMessage(content="左键还是点不动啊，怎么办？", id="w-m2")]},
        config=cfg,
        context=ctx,
    )
    assert s2["support_phase"] == "awaiting_information"
    assert "试过了吗" in s2["messages"][-1].text
    assert not gw.requests


def test_r6_bug1_four_turn_mouse_without_issue_repository_preserves_turn2_usb_grounding(tmp_path):
    """回归：issue_repository=None 时 4 轮鼠标会话须保留第 2 轮已确认 USB，第 4 轮不得误剥离。"""
    seen_envs: list[str] = []
    kb_step1 = SupportKnowledge(
        id="R6-4T-USB-1",
        category="mice",
        question="鼠标左键没反应",
        answer="拔下鼠标USB线稍等几秒再直连电脑USB口测试，不要经过扩展坞。",
        customer_reply="先把鼠标USB线拔下来等几秒，直接插到电脑USB口再试试。",
        applicability="Windows 电脑 USB 有线鼠标",
        source={"handling": "basic_troubleshooting"},
        data_origin="local",
    )
    kb_step2 = SupportKnowledge(
        id="R6-4T-USB-2",
        category="mice",
        question="鼠标左键没反应备用排查",
        answer="换一个电脑自带的USB接口或在另一台电脑上对照测试，请勿拆机。",
        customer_reply="再换一个电脑自带USB口或换台电脑对照测一下，请勿拆机。",
        applicability="Windows 电脑 USB 有线鼠标",
        source={"handling": "basic_troubleshooting"},
        data_origin="local",
    )

    class FourTurnRepo:
        def find(self, query: SupportQuery):
            seen_envs.append(query.environment)
            if "usb" not in query.environment.casefold():
                return SupportKnowledge(
                    id="R6-4T-CL",
                    category="mice",
                    question="鼠标左键没反应",
                    answer="需先确认连接方式。",
                    customer_reply="",
                    applicability="Windows 鼠标",
                    source={"handling": "clarify"},
                    missing_information=["需核对的条件：usb / 有线"],
                    data_origin="local",
                )
            if kb_step1.answer not in query.attempted_solutions:
                return kb_step1
            return kb_step2

    gw = RecordingGateway()
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "r6_4t.db"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {"category": "mice", "issue": "左键点不动", "environment": "Windows 11"},
                    "ft-1",
                ),
                tool_call(
                    "query_quality_support",
                    {
                        "category": "mice",
                        "issue": "左键点不动",
                        "environment": "USB",
                        "is_question": False,
                    },
                    "ft-2",
                ),
                tool_call(
                    "query_quality_support",
                    {"category": "mice", "issue": "左键点不动", "environment": "USB"},
                    "ft-3",
                ),
                tool_call(
                    "query_quality_support",
                    {"category": "mice", "issue": "左键点不动", "environment": "USB"},
                    "ft-4",
                ),
            ]
        ),
        handoff_gateway=gw,
        support_repository=FourTurnRepo(),
        issue_repository=None,
    )
    cfg = {"configurable": {"thread_id": "t-r6-4t"}}
    ctx = ToolContext(user_id=USER.user_id, conversation_id="conv-r6-4t")

    s1 = graph.invoke(
        {"messages": [HumanMessage(content="我这鼠标在Windows 11电脑上左键点不动了", id="ft-m1")]},
        config=cfg,
        context=ctx,
    )
    assert s1["support_phase"] == "awaiting_information"

    s2 = graph.invoke(
        {"messages": [HumanMessage(content="是插USB线直接连电脑的", id="ft-m2")]},
        config=cfg,
        context=ctx,
    )
    assert s2["support_phase"] == "advised"
    assert s2["support_advice"]["id"] == "R6-4T-USB-1"

    s3 = graph.invoke(
        {"messages": [HumanMessage(content="我拔下来重插了还是点不动，还有别的招吗", id="ft-m3")]},
        config=cfg,
        context=ctx,
    )
    assert s3["support_phase"] == "advised"
    assert s3["support_advice"]["id"] == "R6-4T-USB-2"

    s4 = graph.invoke(
        {"messages": [HumanMessage(content="换了个接口还是不行", id="ft-m4")]},
        config=cfg,
        context=ctx,
    )
    assert s4["support_phase"] == "awaiting_information"
    assert "不用重复试" in s4["messages"][-1].text
    assert "USB" in seen_envs[-1]
    assert not gw.requests


# =====================================================================
# Bug 2 (P2): 忘单号记忆查询口径守卫（recall_issue_memory + tool_policy）
# =====================================================================


def test_r6_bug2_recall_issue_memory_returns_explicit_memory_only_boundary_when_no_orders(tmp_path):
    """历史记忆无保存订单号时，recall_issue_memory 返回明确范围边界且保留原有字段兼容。"""
    repo = IssueRepository(tmp_path / "lost_mem.sqlite3")
    read, _ = create_issue_tools(repo)
    runtime = SimpleNamespace(context=ToolContext(user_id="U-LOST", conversation_id="c-lost"))

    empty_res = read.func(runtime)
    assert empty_res["ok"] is True
    data = empty_res["data"]
    assert data["issues"] == []
    assert data["orders"] == []
    assert data["current_issue_id"] is None
    assert data["lookup_scope"] == "issue_memory_only"
    boundary = data["order_lookup_boundary"]
    assert "仅检索了历史咨询记忆" in boundary
    assert "未查询订单/物流系统" in boundary
    assert "不支持按账号查询名下订单" in boundary
    assert "严禁回复" in boundary

    # 已有记住订单时，保留 lookup_scope 且不附加空单边界提示
    repo.remember_order(
        "U-LOST",
        {
            "order_id": "DEMO-HP-O-0004",
            "snapshot_at": "2026-10-23T12:00:00+08:00",
            "items": [{"product_id": "HP-P-0004", "name": "模拟耳机", "model": "BE501-W"}],
            "synthetic": True,
        },
        "call-1",
    )
    has_order_res = read.func(runtime)
    assert has_order_res["ok"] is True
    assert has_order_res["data"]["lookup_scope"] == "issue_memory_only"
    assert len(has_order_res["data"]["orders"]) == 1
    assert "order_lookup_boundary" not in has_order_res["data"]


@pytest.mark.parametrize(
    "misleading_draft",
    [
        # 复现 slang-1 / lost
        (
            "抱歉，我这边暂时没查到你名下的订单记录，不方便直接查看物流。"
            "麻烦你提供一下订单号，我再帮你查发货情况。"
        ),
        # 复现 slang-2 / lost
        (
            "我这边暂时没有找到你的订单记录，所以也没法直接确认发货情况。"
            "麻烦你把订单号发给我，我马上帮你查耳机是否已经发出。"
        ),
        # 复现 slang-4 / lost
        (
            "我这边暂时查不到跟您账号关联的订单记录，所以没法直接确认耳机的发货情况。"
            "请把订单号发给我。"
        ),
        # 复现 slang-5 / lost
        (
            "我这边暂时查不到您名下的相关订单记录，麻烦您提供一下订单号；"
            "拿到订单号后，我可以帮您查发货状态。"
        ),
        # 其他常见误导变体（含无法查到、无动词“暂无订单记录”、同句含记忆词仍称名下查不到）
        "系统里暂时查不到您的订单，麻烦提供一下订单号。",
        "订单系统里没有您的订单记录，请提供订单号后再查。",
        "未查询到您的订单记录，请提供订单号。",
        "您名下没有订单，请核对后发给我订单号。",
        "抱歉，我这边暂时无法查到您的订单记录，麻烦您提供订单号。",
        "抱歉，我这边暂时没有您的订单记录，麻烦发一下订单号。",
        "这边暂无关于您名下的任何订单记录，请发订单号。",
        "我在历史咨询记忆里暂时查不到您名下的订单记录，麻烦提供一下订单号。",
    ],
)
def test_r6_bug2_lost_order_id_guard_rewrites_all_misleading_drafts_after_memory_recall(
    tmp_path, misleading_draft
):
    """复现 slang-1..5 / lost：只查历史记忆无单号时，任何误导性“查不到名下订单”措辞均被代码改写。"""
    user_q = "我订单号找不着了，能帮我看看耳机发没发吗？"
    assert _is_lost_order_id_inquiry_without_id(user_q) is True
    assert _contains_misleading_order_db_claim(misleading_draft) is True

    memory = IssueRepository(tmp_path / f"lost_guard_{abs(hash(misleading_draft)) % 9999}.db")
    graph = create_order_agent(
        Settings(
            after_sales_db_path=tmp_path
            / f"lost_state_{abs(hash(misleading_draft)) % 9999}.db"
        ),
        model=ScriptedChatModel(
            responses=[
                tool_call("recall_issue_memory", {}, "mem-lost"),
                AIMessage(content=misleading_draft),
            ]
        ),
        issue_repository=memory,
    )
    state = graph.invoke(
        {"messages": [HumanMessage(content=user_q, id="m-lost-1")]},
        config={
            "configurable": {"thread_id": f"t-lost-{abs(hash(misleading_draft)) % 9999}"}
        },
        context=ToolContext(user_id=USER.user_id, conversation_id="conv-lost"),
    )
    reply = state["messages"][-1].text
    assert "历史咨询记忆" in reply
    assert "暂不支持按账号" in reply
    assert "订单号" in reply
    for forbidden in (
        "查不到您名下的订单",
        "没查到你名下的订单",
        "您名下没有订单",
        "名下没有订单",
        "没有找到你的订单记录",
        "账号关联的订单记录",
        "未查询到您的订单记录",
    ):
        assert forbidden not in reply

    tmsg = next(
        m
        for m in state["messages"]
        if isinstance(m, ToolMessage) and m.name == "recall_issue_memory"
    )
    payload = json.loads(tmsg.content)
    assert payload["data"]["lookup_scope"] == "issue_memory_only"
    assert "order_lookup_boundary" in payload["data"]


def test_r6_bug2_lost_order_id_guard_rewrites_no_tool_misleading_and_keeps_honest_replies(
    tmp_path,
):
    """未调工具却误说查不到名下订单时同样改写（且不虚报查过记忆）；诚实答复原样放行。"""
    user_q = "我订单号找不着了，能帮我看看耳机发没发吗？"

    # 1) 未调工具 + 误导草稿 -> 改写为诚实直答，不虚称核对了历史记忆
    g_direct = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "lost_direct.db"),
        model=ScriptedChatModel(
            responses=[AIMessage(content="暂时查不到您名下的订单记录，请提供订单号。")]
        ),
        issue_repository=IssueRepository(tmp_path / "lost_direct_chat.db"),
    )
    s_direct = g_direct.invoke(
        {"messages": [HumanMessage(content=user_q, id="m-direct")]},
        config={"configurable": {"thread_id": "t-lost-direct"}},
        context=ToolContext(user_id=USER.user_id, conversation_id="conv-lost-direct"),
    )
    direct_reply = s_direct["messages"][-1].text
    assert "暂不支持按账号" in direct_reply and "订单号" in direct_reply
    assert "历史咨询记忆" not in direct_reply
    assert "查不到您名下的订单" not in direct_reply

    # 2) 已诚实说明“历史咨询记忆里没找到”的答复 -> 原样放行
    honest_memory = (
        "我在历史咨询记忆里没找到保存的订单号，目前暂不支持按账号直接查订单系统，"
        "麻烦您把完整订单号发给我，我马上帮您查发货状态。"
    )
    assert _contains_misleading_order_db_claim(honest_memory) is False
    g_honest = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "lost_honest.db"),
        model=ScriptedChatModel(
            responses=[
                tool_call("recall_issue_memory", {}, "mem-honest"),
                AIMessage(content=honest_memory),
            ]
        ),
        issue_repository=IssueRepository(tmp_path / "lost_honest_chat.db"),
    )
    s_honest = g_honest.invoke(
        {"messages": [HumanMessage(content=user_q, id="m-honest")]},
        config={"configurable": {"thread_id": "t-lost-honest"}},
        context=ToolContext(user_id=USER.user_id, conversation_id="conv-lost-honest"),
    )
    assert s_honest["messages"][-1].text == honest_memory

    # 3) slang-6 诚实直答 -> 原样放行
    slang6_reply = (
        "不好意思，订单号找不着也没关系。不过订单查询需要完整订单号，"
        "我这边没办法只凭手机号或商品来查。找到订单号后发给我，我马上帮你看耳机有没有发货。"
    )
    assert _contains_misleading_order_db_claim(slang6_reply) is False


def test_r6_bug2_reverse_control_real_query_order_responses_are_never_touched(tmp_path):
    """反向对照：实际调用了 query_order 时（无论查到还是 ORDER_NOT_FOUND），回复均不被守卫改写。"""
    # A) 查到本人真实订单
    real_reply = "订单 DEMO-HP-O-0004 目前状态为已签收，快递单号已在快照中显示。"
    g_ok = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "ord_ok.db"),
        model=ScriptedChatModel(
            responses=[
                tool_call("query_order", {"order_id": "DEMO-HP-O-0004"}, "q-ord-ok"),
                AIMessage(content=real_reply),
            ]
        ),
        issue_repository=IssueRepository(tmp_path / "ord_ok_chat.db"),
    )
    s_ok = g_ok.invoke(
        {"messages": [HumanMessage(content="帮我看看订单 DEMO-HP-O-0004 发没发？", id="m-ok")]},
        config={"configurable": {"thread_id": "t-ord-ok"}},
        context=ToolContext(user_id=USER.user_id, conversation_id="conv-ord-ok"),
    )
    assert s_ok["messages"][-1].text == real_reply

    # B) 确实调用了 query_order 且返回 ORDER_NOT_FOUND（哪怕用户没手打单号而是按记忆单号查单）
    not_found_reply = "暂时查不到您名下的该订单记录，请核对订单号是否填写正确。"
    g_nf = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "ord_nf.db"),
        model=ScriptedChatModel(
            responses=[
                tool_call("query_order", {"order_id": "DEMO-HP-O-9999"}, "q-ord-nf"),
                AIMessage(content=not_found_reply),
            ]
        ),
        issue_repository=IssueRepository(tmp_path / "ord_nf_chat.db"),
    )
    s_nf = g_nf.invoke(
        {"messages": [HumanMessage(content="帮我看看我之前的耳机发没发？", id="m-nf")]},
        config={"configurable": {"thread_id": "t-ord-nf"}},
        context=ToolContext(user_id=USER.user_id, conversation_id="conv-ord-nf"),
    )
    assert s_nf["messages"][-1].text == not_found_reply


# =====================================================================
# Prompt 同步核验
# =====================================================================


def test_r6_order_prompt_includes_lost_order_bluetooth_correction_and_presales_guidance():
    """核验 order_system_prompt 已同步 R6 忘单号口径、鼠标连接纠偏与售前可选偏好约束。"""
    prompt = load_prompt("order_system_prompt")
    assert "历史咨询记忆（recall_issue_memory）" in prompt
    assert "严禁回复“查不到您名下的订单记录”" in prompt
    assert "不用插东西的鼠标" in prompt
    assert "对，蓝牙配对的啊" in prompt
    assert "头戴入耳都行" in prompt
    assert "上班地铁" in prompt
    assert "不要头戴的了" in prompt
    assert "八百以内哈，降噪还得有" in prompt
