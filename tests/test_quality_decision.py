"""质量咨询显式状态机（decide_quality_action）、标记迁移与安全直达通道单测。

全部使用口语化用户提问与离线内存对象，不访问网络、外部服务或真实知识库。
"""

from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from orderagent.agents.agent_factory import create_order_agent
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.schemas.support_schema import SupportKnowledge, SupportQuery
from orderagent.settings import Settings
from orderagent.tools.session_policy import HANDOFF_SUGGESTION, reset_consultation
from orderagent.tools.support_tools import (
    ASK_LAST_ADVICE_RESULT,
    FLAG_ASKED_LAST_ADVICE_RESULT,
    FLAG_NO_RULE_CLARIFIED,
    FLAG_OFFERED_HANDOFF_AFTER_TRIED,
    NO_RULE_CLARIFY_REASON,
    OFFER_HANDOFF_AFTER_TRIED_REASON,
    POST_CLARIFY_GENERAL_REASON,
    POST_CLARIFY_MODEL_REASON,
    SAFETY_HANDOFF_PREFIX,
    QualityAction,
    QualityDecisionContext,
    decide_quality_action,
    extract_clarification_and_flags,
)
from tests.fake_chat_model import ScriptedChatModel, tool_call
from tests.test_support_tools import RecordingGateway

CONTRACT_BRANCHES = {
    "B01_ORDER_VALIDATION_FAILED",
    "B02_ORDER_PRODUCT_MISMATCH",
    "B03_CACHED_HANDOFF_REUSE",
    "B04_AUTO_HANDOFF_LIMIT",
    "B05_ISSUE_FACT_CONFLICT",
    "B06_FAST_SAFETY_HANDOFF",
    "PRE_RETRIEVE",
    "B07_RAG_ERROR_ASK_LAST_RESULT",
    "B08_POST_ADVICE_TRIED_OFFER_HANDOFF",
    "B09_NO_RULE_LOW_RISK_CLARIFY",
    "B10_RETRIEVAL_ERROR_HANDOFF",
    "B11_NO_KNOWLEDGE_ASK_LAST_RESULT",
    "B12_NO_KNOWLEDGE_HANDOFF",
    "B13_POST_RETRIEVAL_SAFETY_HANDOFF",
    "B14_UNSUPPORTED_HANDLING_HANDOFF",
    "B15_EMPTY_CLARIFY_HANDOFF",
    "B16_RULE_CLARIFY",
    "B17_ATTEMPTED_SOLUTION_ASK_LAST_RESULT",
    "B18_ATTEMPTED_SOLUTION_OFFER_HANDOFF",
    "B19_EMPTY_RAG_REPLY_HANDOFF",
    "B20_ADVISE",
}


def _hp_query(
    issue: str = "我的耳机左耳一直没声音",
    *,
    environment: str = "",
    is_question: bool = True,
) -> SupportQuery:
    return SupportQuery(
        category="headphones",
        issue=issue,
        environment=environment,
        is_question=is_question,
    )


def _kb_query(
    issue: str = "我的键盘背光不亮了，打字倒是正常",
    *,
    environment: str = "",
    is_question: bool = True,
) -> SupportQuery:
    return SupportQuery(
        category="keyboards",
        issue=issue,
        environment=environment,
        is_question=is_question,
    )


def _basic_knowledge(
    *,
    kid: str = "K-HP-1",
    answer: str = "先确认电量是否充足，再取消配对后重连蓝牙，最后换另一台设备试一下。",
    customer_reply: str = "先看下耳机电量够不够，再取消配对重连蓝牙，不行的话换另一台手机试试。",
    handling: str = "basic_troubleshooting",
    data_origin: str = "ragflow_retrieval",
    missing_information: list[str] | None = None,
) -> SupportKnowledge:
    return SupportKnowledge(
        id=kid,
        category="headphones",
        question="耳机单耳没声音",
        answer=answer,
        customer_reply=customer_reply,
        applicability="蓝牙耳机",
        source={"handling": handling},
        data_origin=data_origin,
        missing_information=missing_information or [],
    )


_PRIOR_ADVICE = {
    "id": "K-HP-PRIOR",
    "category": "headphones",
    "question": "耳机左耳没声音",
    "answer": "先确认电量，再取消配对后重连蓝牙，最后换另一台设备测试。",
    "customer_reply": "先确认电量，再取消配对后重连蓝牙，最后换另一台设备试试。",
    "source": {"handling": "basic_troubleshooting"},
    "data_origin": "ragflow_retrieval",
}


TABLE_CASES = [
    pytest.param(
        QualityDecisionContext(order_error_code="ORDER_SOURCE_REQUIRED"),
        QualityAction.FAIL_ORDER,
        "B01_ORDER_VALIDATION_FAILED",
        "ORDER_SOURCE_REQUIRED",
        False,
        id="B01-order-source-required",
    ),
    pytest.param(
        QualityDecisionContext(order_error_code="ORDER_SOURCE_AMBIGUOUS"),
        QualityAction.FAIL_ORDER,
        "B01_ORDER_VALIDATION_FAILED",
        "ORDER_SOURCE_AMBIGUOUS",
        False,
        id="B01-order-source-ambiguous",
    ),
    pytest.param(
        QualityDecisionContext(order_error_code="ORDER_SOURCE_UNAVAILABLE"),
        QualityAction.FAIL_ORDER,
        "B01_ORDER_VALIDATION_FAILED",
        "ORDER_SOURCE_UNAVAILABLE",
        False,
        id="B01-order-source-unavailable",
    ),
    pytest.param(
        QualityDecisionContext(order_error_code="CONTEXT_REQUIRED"),
        QualityAction.FAIL_ORDER,
        "B01_ORDER_VALIDATION_FAILED",
        "CONTEXT_REQUIRED",
        False,
        id="B01-context-required",
    ),
    pytest.param(
        QualityDecisionContext(order_error_code="ORDER_NOT_FOUND"),
        QualityAction.FAIL_ORDER,
        "B01_ORDER_VALIDATION_FAILED",
        "ORDER_NOT_FOUND",
        False,
        id="B01-order-not-found",
    ),
    pytest.param(
        QualityDecisionContext(order_error_code="ORDER_PRODUCT_MISMATCH"),
        QualityAction.FAIL_ORDER,
        "B02_ORDER_PRODUCT_MISMATCH",
        "ORDER_PRODUCT_MISMATCH",
        False,
        id="B02-order-product-mismatch",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=False,
            query=_hp_query(),
            has_cached_handoff=True,
        ),
        QualityAction.HANDOFF,
        "B03_CACHED_HANDOFF_REUSE",
        None,
        False,
        id="B03-cached-handoff-reuse",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=False,
            query=_hp_query("我的耳机左耳还是没声音"),
            question_count=6,
        ),
        QualityAction.HANDOFF,
        "B04_AUTO_HANDOFF_LIMIT",
        None,
        False,
        id="B04-auto-handoff-limit",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=False,
            query=_hp_query("我的耳机连着电脑没声音"),
            conflict_fields=("当前系统",),
        ),
        QualityAction.CLARIFY,
        "B05_ISSUE_FACT_CONFLICT",
        "ISSUE_FACT_CONFLICT",
        False,
        id="B05-issue-fact-conflict",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=False,
            query=_hp_query("刚刚充电的时候特别烫"),
            latest_user="刚刚充电的时候特别烫",
            safety_risk=True,
            fast_safety_handoff=True,
        ),
        QualityAction.HANDOFF,
        "B06_FAST_SAFETY_HANDOFF",
        "",
        True,
        id="B06-fast-safety-handoff",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=False,
            query=_hp_query("我的耳机左耳没声音怎么办"),
            latest_user="我的耳机左耳没声音怎么办",
        ),
        QualityAction.RETRIEVE,
        "PRE_RETRIEVE",
        "",
        False,
        id="PRE-retrieve-normal",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=False,
            query=_hp_query("我的耳机充电有点发烫怎么办"),
            latest_user="我的耳机充电有点发烫怎么办",
            safety_risk=True,
            fast_safety_handoff=False,
        ),
        QualityAction.RETRIEVE,
        "PRE_RETRIEVE",
        "",
        False,
        id="PRE-retrieve-safety-without-fast-token",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=False,
            query=_hp_query("我的耳机不发烫，就是左耳没声音"),
            latest_user="我的耳机不发烫，就是左耳没声音",
            safety_risk=False,
            fast_safety_handoff=True,
        ),
        QualityAction.RETRIEVE,
        "PRE_RETRIEVE",
        "",
        False,
        id="PRE-retrieve-fast-token-without-safety-risk",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("我刚检查过声道平衡了，左耳还是没声音"),
            latest_user="我刚检查过声道平衡了，左耳还是没声音",
            all_user_statements=("我刚检查过声道平衡了，左耳还是没声音",),
            last_advice=_PRIOR_ADVICE,
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
        ),
        QualityAction.ASK_LAST_RESULT,
        "B07_RAG_ERROR_ASK_LAST_RESULT",
        "",
        False,
        id="B07-rag-no-applicable-ask-last-result",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("我又听了一下左耳还是没声音"),
            latest_user="我又听了一下左耳还是没声音",
            all_user_statements=("我又听了一下左耳还是没声音",),
            last_advice=_PRIOR_ADVICE,
            retrieval_error_code="RAG_NO_CANDIDATES",
        ),
        QualityAction.ASK_LAST_RESULT,
        "B07_RAG_ERROR_ASK_LAST_RESULT",
        "",
        False,
        id="B07-rag-no-candidates-ask-last-result",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("电量正常，我也重新配对过，还换了两台手机试过，左耳还是没声音"),
            question_count=2,
            latest_user="电量正常，我也重新配对过，还换了两台手机试过，左耳还是没声音",
            all_user_statements=(
                "我的耳机左耳没声音",
                "电量正常，我也重新配对过，还换了两台手机试过，左耳还是没声音",
            ),
            last_advice=_PRIOR_ADVICE,
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
        ),
        QualityAction.OFFER_HANDOFF,
        "B08_POST_ADVICE_TRIED_OFFER_HANDOFF",
        "RAG_NO_APPLICABLE_RULE",
        False,
        id="B08-post-advice-tried-offer-handoff",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=True,
            query=_kb_query("我的键盘背光不亮了，但是可以正常打字"),
            latest_user="我的键盘背光不亮了，但是可以正常打字",
            all_user_statements=("我的键盘背光不亮了，但是可以正常打字",),
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
        ),
        QualityAction.CLARIFY,
        "B09_NO_RULE_LOW_RISK_CLARIFY",
        "RAG_NO_APPLICABLE_RULE",
        False,
        id="B09-no-rule-low-risk-clarify",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("我的耳机连不上手机了"),
            latest_user="我的耳机连不上手机了",
            retrieval_error_code="RAG_RETRIEVAL_TIMEOUT",
        ),
        QualityAction.HANDOFF,
        "B10_RETRIEVAL_ERROR_HANDOFF",
        "RAG_RETRIEVAL_TIMEOUT",
        False,
        id="B10-retrieval-timeout-handoff",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=True,
            query=_kb_query("我的键盘背光不亮，是罗技的"),
            effective_env="罗技",
            latest_user="是罗技的",
            flags=frozenset({FLAG_NO_RULE_CLARIFIED}),
            asked_questions=("请问这款键盘的具体品牌和型号是什么？",),
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
        ),
        QualityAction.HANDOFF,
        "B10_RETRIEVAL_ERROR_HANDOFF",
        "RAG_NO_APPLICABLE_RULE",
        False,
        id="B10-post-clarify-model-handoff",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("我的耳机充电发烫还冒焦味"),
            latest_user="我的耳机充电发烫还冒焦味",
            safety_risk=True,
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
        ),
        QualityAction.HANDOFF,
        "B10_RETRIEVAL_ERROR_HANDOFF",
        "RAG_NO_APPLICABLE_RULE",
        True,
        id="B10-retrieval-error-safety-handoff",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("刚才我只看了一下耳机盒，左耳还是没声音"),
            latest_user="刚才我只看了一下耳机盒，左耳还是没声音",
            all_user_statements=("刚才我只看了一下耳机盒，左耳还是没声音",),
            last_advice=_PRIOR_ADVICE,
            knowledge=None,
        ),
        QualityAction.ASK_LAST_RESULT,
        "B11_NO_KNOWLEDGE_ASK_LAST_RESULT",
        "",
        False,
        id="B11-no-knowledge-ask-last-result",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("我的耳机掉进水里后不响了"),
            latest_user="我的耳机掉进水里后不响了",
            safety_risk=True,
            knowledge=None,
        ),
        QualityAction.HANDOFF,
        "B12_NO_KNOWLEDGE_HANDOFF",
        "KNOWLEDGE_NO_RULE",
        True,
        id="B12-no-knowledge-handoff",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("我这耳机没声音，充电时还特别烫"),
            latest_user="我这耳机没声音，充电时还特别烫",
            safety_risk=True,
            knowledge=_basic_knowledge(),
        ),
        QualityAction.HANDOFF,
        "B13_POST_RETRIEVAL_SAFETY_HANDOFF",
        "",
        True,
        id="B13-post-retrieval-safety-handoff",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("我的耳机外壳裂开了怎么办"),
            latest_user="我的耳机外壳裂开了怎么办",
            knowledge=_basic_knowledge(handling="human"),
        ),
        QualityAction.HANDOFF,
        "B14_UNSUPPORTED_HANDLING_HANDOFF",
        "",
        False,
        id="B14-unsupported-handling-handoff",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("我的耳机听着断断续续的"),
            latest_user="我的耳机听着断断续续的",
            knowledge=_basic_knowledge(handling="clarify", missing_information=[]),
        ),
        QualityAction.HANDOFF,
        "B15_EMPTY_CLARIFY_HANDOFF",
        "",
        False,
        id="B15-empty-clarify-handoff",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("我的耳机连电脑老是没声音"),
            latest_user="我的耳机连电脑老是没声音",
            all_user_statements=("我的耳机连电脑老是没声音",),
            knowledge=_basic_knowledge(handling="clarify", missing_information=["系统"]),
        ),
        QualityAction.CLARIFY,
        "B16_RULE_CLARIFY",
        "",
        False,
        id="B16-rule-clarify",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("我的耳机左耳还是没声音"),
            latest_user="我的耳机左耳还是没声音",
            all_user_statements=("我的耳机左耳还是没声音",),
            attempts=(_PRIOR_ADVICE["answer"],),
            last_advice=_PRIOR_ADVICE,
            knowledge=_basic_knowledge(
                answer=_PRIOR_ADVICE["answer"],
                customer_reply=_PRIOR_ADVICE["customer_reply"],
            ),
        ),
        QualityAction.ASK_LAST_RESULT,
        "B17_ATTEMPTED_SOLUTION_ASK_LAST_RESULT",
        "",
        False,
        id="B17-attempted-solution-ask-last-result",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("刚才那些步骤我都试过了，还是没声音"),
            question_count=2,
            latest_user="刚才那些步骤我都试过了，还是没声音",
            all_user_statements=("刚才那些步骤我都试过了，还是没声音",),
            attempts=(_PRIOR_ADVICE["answer"],),
            last_advice=_PRIOR_ADVICE,
            knowledge=_basic_knowledge(
                answer=_PRIOR_ADVICE["answer"],
                customer_reply=_PRIOR_ADVICE["customer_reply"],
            ),
        ),
        QualityAction.OFFER_HANDOFF,
        "B18_ATTEMPTED_SOLUTION_OFFER_HANDOFF",
        "",
        False,
        id="B18-attempted-solution-offer-handoff",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("我的耳机左耳听不到声音"),
            latest_user="我的耳机左耳听不到声音",
            knowledge=_basic_knowledge(customer_reply="", data_origin="ragflow_retrieval"),
        ),
        QualityAction.HANDOFF,
        "B19_EMPTY_RAG_REPLY_HANDOFF",
        "RAG_REPLY_INVALID",
        False,
        id="B19-empty-rag-reply-handoff",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("我的耳机左耳听不到声音"),
            latest_user="我的耳机左耳听不到声音",
            knowledge=_basic_knowledge(),
        ),
        QualityAction.ADVISE,
        "B20_ADVISE",
        "",
        False,
        id="B20-advise-rag-reply",
    ),
    pytest.param(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("我的耳机左耳听不到声音"),
            latest_user="我的耳机左耳听不到声音",
            question_count=4,
            knowledge=_basic_knowledge(
                customer_reply="", data_origin="source_grounded_summary"
            ),
        ),
        QualityAction.ADVISE,
        "B20_ADVISE",
        "",
        False,
        id="B20-advise-local-fallback-with-suggest",
    ),
]


@pytest.mark.parametrize(
    "ctx,expected_action,expected_branch,expected_code,expected_safety",
    TABLE_CASES,
)
def test_decide_quality_action_covers_every_contract_row(
    ctx, expected_action, expected_branch, expected_code, expected_safety
):
    """表驱动验证 decide_quality_action 的每个分支动作、编号、错误码与安全标记。"""
    decision = decide_quality_action(ctx)
    assert decision.action == expected_action
    assert decision.branch == expected_branch
    assert decision.error_code == expected_code
    assert decision.safety_risk is expected_safety


def test_table_cases_cover_all_21_documented_contract_branches():
    """确保表驱动用例与 docs/quality-support-state-machine.md 中的 21 行契约 100% 对齐。"""
    covered = {case.values[2] for case in TABLE_CASES}
    assert covered == CONTRACT_BRANCHES


def test_decide_quality_action_branch_details_and_suggestions():
    """补充校验 B05/B08/B09/B10/B18/B20 的文案、标记、诊断与 4–5 次人工建议。"""
    # B05 事实冲突不附 4–5 次建议、清空 support_advice、不持久化历史
    d_conflict = decide_quality_action(
        QualityDecisionContext(
            retrieved=False,
            query=_hp_query("我换了台电脑还是没声音"),
            question_count=4,
            conflict_fields=("当前系统", "当前连接"),
        )
    )
    assert d_conflict.reset_advice is True
    assert d_conflict.persist_histories is False
    assert HANDOFF_SUGGESTION not in d_conflict.message
    assert d_conflict.result_extras["missing_information"] == ["当前系统", "当前连接"]

    # B08 写 offered_handoff_after_tried 标记且不污染可见问句，并附 rag_diagnostic
    d_offer = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("电量、配对、换两台手机我都试了，左耳还是没声音"),
            question_count=2,
            latest_user="电量、配对、换两台手机我都试了，左耳还是没声音",
            all_user_statements=("电量、配对、换两台手机我都试了，左耳还是没声音",),
            last_advice=_PRIOR_ADVICE,
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
        )
    )
    assert d_offer.add_flags == frozenset({FLAG_OFFERED_HANDOFF_AFTER_TRIED})
    assert d_offer.append_clarification is None
    assert d_offer.result_extras["clarification_reason"] == OFFER_HANDOFF_AFTER_TRIED_REASON
    assert d_offer.diagnostic is not None
    assert d_offer.diagnostic[0] == "rag_diagnostic"

    # B09 写 no_rule_clarified 标记、将可见问句写入 append_clarification，并在第 4 次追加建议
    d_clarify = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=_kb_query("我的键盘灯不亮了但能打字"),
            question_count=4,
            latest_user="我的键盘灯不亮了但能打字",
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
        )
    )
    assert d_clarify.add_flags == frozenset({FLAG_NO_RULE_CLARIFIED})
    assert d_clarify.append_clarification and "？" in d_clarify.append_clarification
    assert HANDOFF_SUGGESTION in d_clarify.message
    assert d_clarify.result_extras["clarification_reason"] == NO_RULE_CLARIFY_REASON

    # B10 分别区分：澄清过型号、澄清过非型号条件、以及征询过人工后仍无规则
    d_post_model = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=_kb_query("我的键盘灯不亮，型号是 K800"),
            effective_env="K800",
            latest_user="K800",
            flags=frozenset({FLAG_NO_RULE_CLARIFIED}),
            asked_questions=("请问这款键盘的具体品牌和型号是什么？",),
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
        )
    )
    assert POST_CLARIFY_MODEL_REASON in d_post_model.reason

    d_post_general = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("我的耳机杂音很大，是有线连接的"),
            effective_env="有线",
            latest_user="有线连接的",
            flags=frozenset({FLAG_NO_RULE_CLARIFIED}),
            asked_questions=("这款耳机目前是通过蓝牙、2.4G/USB 接收器还是有线连接的？",),
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
        )
    )
    assert POST_CLARIFY_GENERAL_REASON in d_post_general.reason

    d_post_offer = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=_hp_query("都试过了还是没声音"),
            latest_user="都试过了还是没声音",
            all_user_statements=("我的耳机左耳没声音", "都试过了还是没声音"),
            last_advice=_PRIOR_ADVICE,
            flags=frozenset({FLAG_OFFERED_HANDOFF_AFTER_TRIED}),
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
        )
    )
    assert "已完成已给排查步骤且仍无其他适用规则" in d_post_offer.reason

    # B18 重复方案拦截：第 2 次含"需要我帮你转人工继续看看吗？"，第 4 次改为 HANDOFF_SUGGESTION
    base_b18 = QualityDecisionContext(
        retrieved=True,
        query=_hp_query("都试过了还是没声音"),
        question_count=2,
        latest_user="都试过了还是没声音",
        all_user_statements=("都试过了还是没声音",),
        attempts=(_PRIOR_ADVICE["answer"],),
        last_advice=_PRIOR_ADVICE,
        knowledge=_basic_knowledge(
            answer=_PRIOR_ADVICE["answer"],
            customer_reply=_PRIOR_ADVICE["customer_reply"],
        ),
    )
    d_b18_early = decide_quality_action(base_b18)
    assert "需要我帮你转人工继续看看吗？" in d_b18_early.message
    assert HANDOFF_SUGGESTION not in d_b18_early.message

    d_b18_late = decide_quality_action(replace(base_b18, question_count=4))
    assert "需要我帮你转人工继续看看吗？" not in d_b18_late.message
    assert HANDOFF_SUGGESTION in d_b18_late.message


def test_support_flags_separated_from_clarification_history_and_legacy_compatible(tmp_path):
    """新状态把内部标记写入 support_flags，可见问句干净；旧检查点混合列表保持兼容读取。"""
    key = "keyboards:__unbound__#0"
    # 1) 旧检查点兼容读：仅在 support_clarification_history 中携带旧哨兵或旧完整句
    legacy_state = {
        "support_clarification_history": {
            key: [
                "__no_rule_clarified__",
                "请问这款键盘的具体品牌和型号是什么？",
                "__asked_last_advice_result__",
                "确认电量或供电试过了吗？",
                "__offered_handoff_after_tried__",
            ]
        }
    }
    clar_hist, flags_hist, visible, flags = extract_clarification_and_flags(legacy_state, key)
    assert flags == frozenset(
        {
            FLAG_NO_RULE_CLARIFIED,
            FLAG_ASKED_LAST_ADVICE_RESULT,
            FLAG_OFFERED_HANDOFF_AFTER_TRIED,
        }
    )
    assert visible == (
        "请问这款键盘的具体品牌和型号是什么？",
        "确认电量或供电试过了吗？",
    )
    assert clar_hist[key] == list(visible)
    assert flags_hist[key] == set(flags)

    # 旧检查点只有 ASK_LAST_ADVICE_RESULT 文本、没有哨兵时也识别 asked_last_advice_result
    oldest_state = {"support_clarification_history": {key: [ASK_LAST_ADVICE_RESULT]}}
    _, _, visible_old, flags_old = extract_clarification_and_flags(oldest_state, key)
    assert FLAG_ASKED_LAST_ADVICE_RESULT in flags_old
    assert visible_old == (ASK_LAST_ADVICE_RESULT,)

    # 2) reset_consultation 同步清零 support_flags
    reset = reset_consultation()
    assert reset["support_flags"] == {}
    assert reset["support_clarification_history"] == {}

    # 3) 端到端低风险无规则澄清：新状态不往 support_clarification_history 写内部哨兵
    no_rule = ValueError("RAG_NO_APPLICABLE_RULE")
    no_rule.rag_decision = "not_applicable"

    class AlwaysNoRuleRepo:
        def find(self, query):
            raise no_rule

    gw = RecordingGateway()
    model = ScriptedChatModel(
        responses=[
            tool_call(
                "query_quality_support",
                {"category": "keyboards", "issue": "我的键盘背光不亮了，能正常打字"},
                "q1",
            ),
            tool_call(
                "query_quality_support",
                {
                    "category": "keyboards",
                    "issue": "我的键盘背光不亮了，能正常打字",
                    "environment": "罗技 K800",
                    "is_question": False,
                },
                "q2",
            ),
        ]
    )
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "flags.sqlite3"),
        model=model,
        handoff_gateway=gw,
        support_repository=AlwaysNoRuleRepo(),
        issue_repository=IssueRepository(tmp_path / "flags_chat.sqlite3"),
    )
    cfg = {"configurable": {"thread_id": "t-flags-1"}}
    ctx = ToolContext(user_id="DEMO-U-004", conversation_id="conv-flags-1")
    s1 = graph.invoke(
        {"messages": [HumanMessage(content="我的键盘背光不亮了，能正常打字", id="mf-1")]},
        config=cfg,
        context=ctx,
    )
    assert s1["support_phase"] == "awaiting_information"
    pkey = s1["support_problem_key"]
    assert s1["support_flags"][pkey] == {FLAG_NO_RULE_CLARIFIED}
    assert all(not item.startswith("__") for item in s1["support_clarification_history"][pkey])
    assert len(s1["support_clarification_history"][pkey]) == 1

    # 次轮补充型号后仍无适用规则，基于 support_flags[pkey] 直接走转人工，不重复澄清
    s2 = graph.invoke(
        {"messages": [HumanMessage(content="是罗技 K800", id="mf-2")]},
        config=cfg,
        context=ctx,
    )
    assert s2["support_phase"] == "transferred"
    assert len(gw.requests) == 1
    assert POST_CLARIFY_MODEL_REASON in gw.requests[0].reason

    # 4) 端到端旧检查点兼容：把旧混合列表直接注入检查点且无 support_flags，次轮仍按已澄清处理
    gw_legacy = RecordingGateway()
    g_legacy = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "legacy.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {
                        "category": "keyboards",
                        "issue": "我的键盘背光不亮了，能正常打字",
                        "environment": "罗技 K800",
                        "is_question": False,
                    },
                    "leg-q2",
                )
            ]
        ),
        handoff_gateway=gw_legacy,
        support_repository=AlwaysNoRuleRepo(),
        issue_repository=IssueRepository(tmp_path / "legacy_chat.sqlite3"),
    )
    cfg_leg = {"configurable": {"thread_id": "t-legacy-1"}}
    ctx_leg = ToolContext(user_id="DEMO-U-004", conversation_id="conv-legacy-1")
    g_legacy.update_state(
        cfg_leg,
        {
            "messages": [HumanMessage(content="我的键盘背光不亮了，能正常打字", id="leg-m1")],
            "active_support_topic": "quality",
            "support_phase": "awaiting_information",
            "support_question_scope": "keyboards:__unbound__",
            "support_problem_key": key,
            "support_question_count": 1,
            "support_question_history": {
                "keyboards:__unbound__": {
                    "count": 1,
                    "message_ids": ["leg-m1"],
                    "generation": 0,
                    "problem_key": key,
                }
            },
            "support_clarification_history": {
                key: ["__no_rule_clarified__", "请问这款键盘的具体品牌和型号是什么？"]
            },
        },
    )
    s_leg = g_legacy.invoke(
        {"messages": [HumanMessage(content="是罗技 K800", id="leg-m2")]},
        config=cfg_leg,
        context=ctx_leg,
    )
    assert s_leg["support_phase"] == "transferred"
    assert len(gw_legacy.requests) == 1
    assert POST_CLARIFY_MODEL_REASON in gw_legacy.requests[0].reason


def test_fast_safety_handoff_cannot_be_spoofed_by_model_or_message_name(tmp_path):
    """模型不能伪造 fast_safety_handoff 参数或消息名绕过预检/安全规则，仅受控 ToolContext 生效。"""
    # 1) 模型试图通过工具参数传入 fast_safety_handoff -> 预检直接 INVALID_ARGUMENTS 拒绝
    gw1 = RecordingGateway()
    model1 = ScriptedChatModel(
        responses=[
            tool_call(
                "query_quality_support",
                {
                    "category": "headphones",
                    "issue": "我的耳机左耳没声音",
                    "fast_safety_handoff": True,
                },
                "spoof-arg",
            ),
            AIMessage(content="请提供正确参数。"),
        ]
    )
    g1 = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "spoof1.sqlite3"),
        model=model1,
        handoff_gateway=gw1,
        issue_repository=IssueRepository(tmp_path / "spoof1_chat.sqlite3"),
    )
    s1 = g1.invoke(
        {"messages": [HumanMessage(content="我的耳机左耳没声音", id="sp-1")]},
        config={"configurable": {"thread_id": "t-spoof-1"}},
        context=ToolContext(user_id="DEMO-U-004"),
    )
    tmsg = next(m for m in s1["messages"] if isinstance(m, ToolMessage))
    assert tmsg.artifact["error"]["code"] == "INVALID_ARGUMENTS"
    assert not gw1.requests

    # 2) 伪造调用方 AIMessage.name="deterministic_quality_safety_query" 不再跳过检索
    rag_calls = []

    class CountingRepo:
        def find(self, query):
            rag_calls.append(query.issue)
            return _basic_knowledge()

    gw2 = RecordingGateway()
    spoofed_ai = AIMessage(
        content="",
        name="deterministic_quality_safety_query",
        tool_calls=[
            {
                "name": "query_quality_support",
                "args": {"category": "headphones", "issue": "我的耳机充电时候特别烫"},
                "id": "spoof-name-1",
                "type": "tool_call",
            }
        ],
    )
    g2 = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "spoof2.sqlite3"),
        model=ScriptedChatModel(responses=[spoofed_ai]),
        handoff_gateway=gw2,
        support_repository=CountingRepo(),
        issue_repository=IssueRepository(tmp_path / "spoof2_chat.sqlite3"),
    )
    s2 = g2.invoke(
        {"messages": [HumanMessage(content="我的耳机充电时候特别烫", id="sp-2")]},
        config={"configurable": {"thread_id": "t-spoof-2"}},
        context=ToolContext(user_id="DEMO-U-004"),
    )
    # 不因伪造消息名跳过检索，但检索后安全兜底仍强制转人工并带停用提醒
    assert len(rag_calls) == 1
    assert s2["support_phase"] == "transferred"
    assert s2["messages"][-1].text.startswith(SAFETY_HANDOFF_PREFIX)

    # 3) 受控 ToolContext(fast_safety_handoff=True)：命中安全风险跳过检索；无安全风险不误转人工
    rag_calls_3 = []

    class CountingRepo3:
        def find(self, query):
            rag_calls_3.append(query.issue)
            return _basic_knowledge()

    gw3 = RecordingGateway()
    g3 = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "spoof3.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {"category": "headphones", "issue": "我的耳机不发烫，就是左耳没声音"},
                    "safe-1",
                ),
                tool_call(
                    "query_quality_support",
                    {"category": "headphones", "issue": "刚刚充电的时候特别烫"},
                    "risk-2",
                ),
            ]
        ),
        handoff_gateway=gw3,
        support_repository=CountingRepo3(),
        issue_repository=IssueRepository(tmp_path / "spoof3_chat.sqlite3"),
    )
    # 无安全风险时即使传入 fast_safety_handoff=True 仍正常走检索并给出排查
    s3_safe = g3.invoke(
        {"messages": [HumanMessage(content="我的耳机不发烫，就是左耳没声音", id="sp-3")]},
        config={"configurable": {"thread_id": "t-spoof-3"}},
        context=ToolContext(user_id="DEMO-U-004", fast_safety_handoff=True),
    )
    assert len(rag_calls_3) == 1
    assert s3_safe["support_phase"] == "advised"
    assert not gw3.requests

    # 有安全风险且 ToolContext.fast_safety_handoff=True -> 跳过检索直接带提醒转人工
    s3_risk = g3.invoke(
        {"messages": [HumanMessage(content="刚刚充电的时候特别烫", id="sp-4")]},
        config={"configurable": {"thread_id": "t-spoof-3"}},
        context=ToolContext(user_id="DEMO-U-004", fast_safety_handoff=True),
    )
    assert len(rag_calls_3) == 1
    assert s3_risk["support_phase"] == "transferred"
    assert s3_risk["messages"][-1].text.startswith(SAFETY_HANDOFF_PREFIX)
    assert len(gw3.requests) == 1
