"""P1 售后安全否定、退货规则元数据过滤与选规/改因稳定性回归测试（全部采用口语化用户提问）。"""

import json
from datetime import datetime
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import ValidationError

from orderagent.agents.agent_factory import create_order_agent
from orderagent.integrations.ragflow import (
    RagflowKnowledge,
    RuleSelection,
    has_internal_policy_markers,
    sanitize_policy_text,
)
from orderagent.prompts.order_prompt import load_prompt
from orderagent.schemas.order_schema import ToolContext
from orderagent.schemas.support_schema import SupportKnowledge, SupportQuery
from orderagent.settings import Settings
from orderagent.support_symptoms import has_charging_thermal_symptom, has_safety_risk_term
from orderagent.tools.support_tools import SAFETY_HANDOFF_PREFIX
from tests.fake_chat_model import ScriptedChatModel, tool_call
from tests.test_ragflow_after_sales import FakeRagClient, Selector
from tests.test_support_tools import RecordingGateway

NOW = datetime.fromisoformat("2026-10-23T12:00:00+08:00")
USER = ToolContext(user_id="DEMO-U-004")
ORDER = "DEMO-HP-O-0004"

E49_RAW_POLICY_CHUNK = (
    "## RAG-HP-A-0011 · 无理由退货适用范围 / C11\n\n"
    "**问题：**我的耳机能否不说明原因退货？当前情况：用户仅为查验打开包装并做必要调试，未说明损伤。\n\n"
    "**品类与条件：**耳机；中国境内网络生活消费的模拟场景；用户仅为查验打开包装并做必要调试，未说明损伤。\n\n"
    "**回答：**先按本场景处理：不能仅凭拆封拒绝，应核对是否保留原有品质功能外观及其他适用条件。"
    " 对于“无理由退货适用范围”，应结合下述有条件规则核查：先核对是否属于网络生活消费交易、"
    "收到商品的时间、商品完好情况及法定例外；不能仅按品类直接批准或拒绝。\n\n"
    "**项目处理方向：**核对完好；此方向是流程建议，不等于已执行工具、平台批准或最终法律结论。\n\n"
    "**规则与来源：**R01；[S13 · 中华人民共和国消费者权益保护法 · 第二十五条]"
    "(https://www.samr.gov.cn/zfjcj/tzgg/art/2023/art_615af9ed6bcd4974bf853dd2e02bc663.html)；"
    "核对日期：2026-10-23\n\n"
    "**边界：**缺少证据不猜测、不自动批准退款，不用统一店铺承诺替代法定规则；质量排查不因一次未解决直接交接，"
    "缺必要信息先补问，人工边界按当前多轮规则，模拟客服接入不是真人接入。\n\n"
    "**数据性质：**synthetic=true；project_authored_conditional_policy_case；场景族=R01/C11；"
    "这是一条条件式问答，不是新的独立法律条款。"
)

R03_RAW_POLICY_CHUNK = (
    "---\n"
    "title: 售后规则依据与项目边界\n"
    "category: shared\n"
    "knowledge_type: policy_reference\n"
    "version: EXP-20261023-V1\n"
    "updated_on: '2026-10-23'\n"
    "review_status: project_review_required\n"
    "---\n\n"
    "> 用于本项目RAG开发的整理材料；问句与情境为模拟，不是真实用户工单。\n\n"
    "## R03 · 开封与合理查验\n\n"
    "**规则摘要：**不能仅因拆封查验就拒绝。需核对是否为合理调试、是否影响原有品质功能外观，"
    "以及是否有其他适用条件。\n\n"
    "**依据：**[S15 · 中华人民共和国消费者权益保护法实施条例 · 第十九条]"
    "(https://www.samr.gov.cn/zw/zfxxgk/fdzdgknr/bgt/art/2024/art_0aea188276a44f0baf940ab95ee00e0a.html)；"
    "核对日期：2026-10-23"
)


def _build_rag(chunks, selector):
    repo = object.__new__(RagflowKnowledge)
    client = FakeRagClient()
    client.retrieve = lambda **kwargs: chunks
    repo.client = client
    repo.selector = selector
    repo.dataset_name = "售后规则知识库"
    repo.assistant_name = "售后助手"
    return repo


# =====================================================================
# P1-8: 显式安全否定（E44“没遇到发热进水”）与转折正例不变式
# =====================================================================


@pytest.mark.parametrize(
    "utterance",
    [
        "AirPods在iPhone上只有左边能听到，右边一点声音都没有；盒子电量充足，没遇到发热进水。有没有安全的初步办法？",
        "我的AirPods连着iPhone，右边完全听不见，左边正常。充电盒有电，没有发热或进水，现在先怎么检查？",
        "我这副耳机左耳没声音，平时用着未遇到发烫鼓包，能先怎么试一下？",
        "耳机连手机老断连，摸着没发现发热发烫，也没有异味。",
        "键盘突然打不出字，未发现冒烟焦味，灯倒还亮着。",
        "充电盒有电，没出现发热、进水，右边就是一点声音都没有。",
        "耳机充着电一切正常，未出现发热或进水，单纯麦克风收不到音。",
        "我这鼠标左键老双击，不存在发热和进水，是不是微动问题？",
        "我的蓝牙耳机右边没声，并没有发热进水异味，电也是满的。",
        "刚摸过耳机盒，均未发现发热进水，就是连不上电脑。",
        "耳机用了两天左边不响，均无发烫或漏液，想先排查下。",
        "我这耳机不发热也不烫手，就是声音特别小。",
        "充电盒没烫也没进水，只是右耳一直没声音。",
        "耳机充电盒并非发热，就是指示灯不怎么亮。",
        "刚才充了一会儿电，充电盒电量充足没遇到发热进水，右耳还是没声音。",
        "没有遇到发热、发烫、鼓包或进水，只是左耳突然听不见了。",
    ],
)
def test_p1_8_colloquial_safety_negations_do_not_trigger_risk(utterance):
    """P1-8：口语否定短语与无连词并列安全词均不得误判为物理/热安全风险。"""
    assert has_safety_risk_term(utterance) is False
    assert has_charging_thermal_symptom(utterance) is False


@pytest.mark.parametrize(
    "utterance,expected_thermal",
    [
        ("没进水但是充电发烫，我不敢戴了", True),
        ("没有摔过，就是充着电很烫，怎么办？", True),
        ("不漏液但有焦味，我先拔线了", False),
        ("以前没发热，今天突然发烫得厉害", True),
        ("没进水却发烫，摸着有点吓人", True),
        ("没进水充电发热，这样还敢继续充吗？", True),
        ("没进水很烫，刚拿出来手都差点烫到", True),
        ("没有遇到发热进水，不过充电口有烧焦味", False),
        ("没磕碰也没进水，但电池有点鼓包了", True),
        ("充电盒非常发热，放兜里都觉得烫", True),
        ("之前没发热进水，今天充电盒突然发烫冒烟了", True),
    ],
)
def test_p1_8_contrast_clauses_with_real_risk_still_trigger_safety(utterance, expected_thermal):
    """安全不变式：否定后的转折/后续真实风险必须始终触发安全判定。"""
    assert has_safety_risk_term(utterance) is True
    assert has_charging_thermal_symptom(utterance) is expected_thermal


def test_p1_8_e44_end_to_end_gives_troubleshooting_while_real_heat_hands_off(tmp_path):
    """E44 端到端回归：“没遇到发热进水”正常给排查建议；“没进水但是充电发烫”立即安全转人工。"""
    airpods_advice = SupportKnowledge(
        id="RAG-HP-K-0002",
        category="headphones",
        question="AirPods单耳无声",
        answer="确认充电盒有电，将两只AirPods放入盒中充电30秒；靠近iPhone打开盒盖查看充电状态并测试。",
        customer_reply="先把两只AirPods放回充电盒充30秒，再靠近iPhone开盖看两只是否都在充电，然后试下右边有没有声音。",
        applicability="AirPods连接iPhone",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )

    class FixedAdviceRag:
        def find(self, query):
            return airpods_advice

    # 1) E44 真实复现句：不得误触发安全转人工，必须正常给出排查建议。
    gw_safe = RecordingGateway()
    e44_user = (
        "AirPods在iPhone上只有左边能听到，右边一点声音都没有；"
        "盒子电量充足，没遇到发热进水。有没有安全的初步办法？"
    )
    g_safe = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "e44_safe.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {
                        "category": "headphones",
                        "issue": "右边一点声音都没有，没遇到发热进水",
                        "environment": "AirPods iPhone",
                    },
                )
            ]
        ),
        handoff_gateway=gw_safe,
        support_repository=FixedAdviceRag(),
    )
    state_safe = g_safe.invoke(
        {"messages": [("user", e44_user)]},
        config={"configurable": {"thread_id": "e44-safe"}},
        context=USER,
    )
    assert state_safe["support_phase"] == "advised"
    assert not gw_safe.requests
    assert "30秒" in state_safe["messages"][-1].text
    assert not state_safe["messages"][-1].text.startswith(SAFETY_HANDOFF_PREFIX)

    # 2) 转折真实风险句：“没进水但是充电发烫”必须立即安全转人工且带安全提醒。
    gw_risk = RecordingGateway()
    risk_user = "我的AirPods没进水但是充电发烫，右边也没声音，怎么办？"
    g_risk = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "e44_risk.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {
                        "category": "headphones",
                        "issue": "没进水但是充电发烫，右边没声音",
                        "environment": "AirPods",
                    },
                )
            ]
        ),
        handoff_gateway=gw_risk,
        support_repository=FixedAdviceRag(),
    )
    state_risk = g_risk.invoke(
        {"messages": [("user", risk_user)]},
        config={"configurable": {"thread_id": "e44-risk"}},
        context=USER,
    )
    assert state_risk["support_phase"] == "transferred"
    assert len(gw_risk.requests) == 1
    assert state_risk["messages"][-1].text.startswith(SAFETY_HANDOFF_PREFIX)


# =====================================================================
# P1-9: 退货规则咨询剥离内部元数据（E49）
# =====================================================================


def test_p1_9_sanitize_policy_text_strips_internal_kb_metadata_and_keeps_rule():
    """代码强制剥离 synthetic=true、project_authored_*、场景族=R01/C11 等元数据并保留核心规则。"""
    cleaned_e49 = sanitize_policy_text(E49_RAW_POLICY_CHUNK)
    assert "不能仅凭拆封拒绝" in cleaned_e49
    assert "原有品质功能外观" in cleaned_e49
    assert "法定例外" in cleaned_e49
    assert len(cleaned_e49) < 220
    for leaked in (
        "synthetic=",
        "project_authored_",
        "场景族=",
        "R01/C11",
        "RAG-HP-A-0011",
        "数据性质",
        "项目处理方向",
        "规则与来源",
        "核对日期",
        "模拟场景",
        "模拟客服接入",
    ):
        assert leaked not in cleaned_e49

    cleaned_r03 = sanitize_policy_text(R03_RAW_POLICY_CHUNK)
    assert "不能仅因拆封查验就拒绝" in cleaned_r03
    assert "合理调试" in cleaned_r03
    for leaked in ("knowledge_type", "review_status", "用于本项目RAG", "S15", "核对日期", "R03"):
        assert leaked not in cleaned_r03

    # 即使 RAGFlow 把多段压缩成单行，仍能精准剥离后半段内部元数据并保留规则正文。
    single_line = (
        "问题：耳机拆封能退吗？ "
        "回答：先按本场景处理：不能仅凭拆封拒绝，应核对是否保持原有品质功能外观。 "
        "项目处理方向：核对完好。 "
        "数据性质：synthetic=true；project_authored_conditional_policy_case；场景族=R01/C11。"
    )
    cleaned_single = sanitize_policy_text(single_line)
    assert cleaned_single == "不能仅凭拆封拒绝，应核对是否保持原有品质功能外观。"


def test_p1_9_ragflow_return_policy_keeps_raw_evidence_and_sanitizes_reply():
    """RagflowKnowledge 保留 raw excerpt 校验，同时确保用户可见 customer_reply 零元数据泄露。"""
    chunk = SimpleNamespace(
        id="chunk-e49",
        content=E49_RAW_POLICY_CHUNK,
        document_name="HP_03_售后规则场景_01.md",
    )
    # 场景 1：模型未填写 customer_reply -> 自动从摘录剥离元数据生成干净用户答复，raw answer 保留。
    repo_empty_reply = _build_rag(
        [chunk],
        Selector(
            RuleSelection(
                applicable=True,
                chunk_id="chunk-e49",
                paragraph_start=1,
                paragraph_end=8,
                handling="return_eligible",
                decision="applicable",
                customer_reply="",
            )
        ),
    )
    kb = repo_empty_reply.find(
        SupportQuery(
            category="headphones",
            task="return_policy",
            issue="退货规则与适用条件：网上买的耳机为了检查声音拆了包装，商家能仅凭拆封就一律拒绝七天无理由吗？",
        )
    )
    assert kb.answer == E49_RAW_POLICY_CHUNK
    assert "不能仅凭拆封拒绝" in kb.customer_reply
    assert not has_internal_policy_markers(kb.customer_reply)
    assert "synthetic=" not in kb.customer_reply
    assert "场景族=" not in kb.customer_reply

    # 场景 2：模型在 customer_reply 中泄露 synthetic=true / 场景族 -> 拒绝泄露并回退清洗原文。
    repo_leaked_reply = _build_rag(
        [chunk],
        Selector(
            RuleSelection(
                applicable=True,
                chunk_id="chunk-e49",
                paragraph_start=1,
                paragraph_end=8,
                handling="return_eligible",
                decision="applicable",
                customer_reply="按场景族=R01/C11（synthetic=true），不能仅凭拆封拒绝。",
            )
        ),
    )
    kb_clean = repo_leaked_reply.find(
        SupportQuery(
            category="headphones",
            task="return_policy",
            issue="退货规则与适用条件：耳机拆封查验能退吗？",
        )
    )
    assert "synthetic=" not in kb_clean.customer_reply
    assert "场景族=" not in kb_clean.customer_reply
    assert "不能仅凭拆封拒绝" in kb_clean.customer_reply

    # 场景 3：模型只选了末尾元数据段落（第 8 段数据性质）-> 拒绝为空政策证据。
    repo_meta_only = _build_rag(
        [chunk],
        Selector(
            RuleSelection(
                applicable=True,
                chunk_id="chunk-e49",
                paragraph_start=8,
                paragraph_end=8,
                handling="return_eligible",
                decision="applicable",
                customer_reply="",
            )
        ),
    )
    with pytest.raises(ValueError, match="RAG_EVIDENCE_INVALID"):
        repo_meta_only.find(
            SupportQuery(
                category="headphones",
                task="return_policy",
                issue="退货规则与适用条件：耳机拆封能退吗？",
            )
        )


def test_p1_9_e49_end_to_end_policy_question_clean_reply_and_preserves_user_query(tmp_path):
    """E49 端到端：退货规则咨询零元数据泄露、不建申请，且检索保留用户完整口语问题。"""
    chunk = SimpleNamespace(
        id="chunk-e49",
        content=E49_RAW_POLICY_CHUNK,
        document_name="HP_03_售后规则场景_01.md",
    )
    captured_questions: list[str] = []
    repo = _build_rag(
        [chunk],
        Selector(
            RuleSelection(
                applicable=True,
                chunk_id="chunk-e49",
                paragraph_start=1,
                paragraph_end=8,
                handling="return_eligible",
                decision="applicable",
                customer_reply=(
                    "商家不能仅凭拆封查验就一律拒绝七天无理由退货。为了检查耳机声音而合理拆封并做必要调试的，"
                    "具体仍需核对是否保持原有品质、功能和外观完好，以及收货时间和是否属于法定或购买时确认的例外情形。"
                ),
            )
        ),
    )
    orig_retrieve = repo.client.retrieve

    def spy_retrieve(**kwargs):
        captured_questions.append(kwargs["question"])
        return orig_retrieve(**kwargs)

    repo.client.retrieve = spy_retrieve

    e49_question = (
        "先只问耳机退货规则，不申请：网上买的耳机为了检查声音拆了包装，"
        "商家能仅凭拆封就一律拒绝七天无理由吗？"
    )
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "e49.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "handle_return",
                    {
                        "order_id": "",
                        "reason": "耳机退货规则",
                        "category": "headphones",
                        "turn_kind": "policy_question",
                        "is_return_request": False,
                    },
                )
            ]
        ),
        support_repository=repo,
    )
    state = graph.invoke(
        {"messages": [("user", e49_question)]},
        config={"configurable": {"thread_id": "e49-policy"}},
        context=USER,
    )
    reply = state["messages"][-1].text
    assert state["return_stage"] == "guided"
    assert state["return_has_request"] is False
    assert state["return_request_count"] == 0
    assert "未申请退货" in reply
    assert "不能仅凭拆封" in reply
    for forbidden in (
        "synthetic=",
        "project_authored_",
        "场景族=",
        "R01/C11",
        "RAG-HP-A-0011",
        "数据性质",
        "项目处理方向",
    ):
        assert forbidden not in reply
    # 即使模型把 reason 缩成“耳机退货规则”，检索问句仍须包含用户原话里的“拆了包装”“七天无理由”。
    assert captured_questions and "拆了包装" in captured_questions[0]
    assert "七天无理由" in captured_questions[0]


# =====================================================================
# P1-10: RuleSelection 健壮解析与 E38 退货改因稳定流转
# =====================================================================


def test_p1_10_rule_selection_validators_and_raw_recovery_preserve_strictness():
    """验证 RuleSelection 温和归一化与 raw JSON 恢复，同时不放宽严格契约与错误分类。"""
    # 1) 合法宽松形态归一化：单串 list 字段、null chunk_id、空白 decision。
    normalized = RuleSelection.model_validate(
        {
            "applicable": True,
            "chunk_id": " chunk-1 ",
            "paragraph_start": 1,
            "paragraph_end": 1,
            "handling": "clarify",
            "decision": "   ",
            "missing_information": "请问具体签收日期是什么时候？",
            "unconfirmed_steps": "重新配对蓝牙",
        }
    )
    assert normalized.chunk_id == "chunk-1"
    assert normalized.decision is None
    assert normalized.missing_information == ["请问具体签收日期是什么时候？"]
    assert normalized.unconfirmed_steps == ["重新配对蓝牙"]

    inapplicable = RuleSelection.model_validate(
        {
            "applicable": False,
            "chunk_id": None,
            "paragraph_start": 0,
            "paragraph_end": 0,
            "handling": "human",
        }
    )
    assert inapplicable.chunk_id == ""

    # 2) 直接实例化仍保持 paragraph_start strict int 与 extra='forbid' 契约。
    with pytest.raises(ValidationError):
        RuleSelection(
            applicable=True,
            chunk_id="chunk",
            paragraph_start="1",
            paragraph_end=1,
            handling="clarify",
        )
    with pytest.raises(ValidationError):
        RuleSelection.model_validate(
            {
                "applicable": True,
                "chunk_id": "chunk",
                "paragraph_start": 1,
                "paragraph_end": 1,
                "handling": "clarify",
                "missing_information": 123,
            }
        )

    chunk = SimpleNamespace(
        id="chunk-e49",
        content=E49_RAW_POLICY_CHUNK,
        document_name="HP_03_售后规则场景_01.md",
    )

    # 3) include_raw=True 返回带 Markdown 代码围栏和字符串段落号的 JSON -> 可恢复成功。
    fenced_content = (
        "以下是选规结果：\n```json\n"
        + json.dumps(
            {
                "applicable": True,
                "chunk_id": "chunk-e49",
                "paragraph_start": "1",
                "paragraph_end": "4",
                "handling": "return_eligible",
                "decision": "applicable",
                "missing_information": [],
                "customer_reply": "不能仅凭拆封拒绝七天无理由，需核对商品完好与适用条件。",
            },
            ensure_ascii=False,
        )
        + "\n```"
    )
    parse_err = None
    try:
        PydanticOutputParser(pydantic_object=RuleSelection).parse(fenced_content)
    except Exception as exc:
        parse_err = exc
    assert parse_err is not None
    raw_ok = AIMessage(content=fenced_content, response_metadata={"finish_reason": "stop"})
    repo_fenced = _build_rag(
        [chunk],
        SimpleNamespace(
            invoke=lambda messages: {"raw": raw_ok, "parsed": None, "parsing_error": parse_err}
        ),
    )
    recovered = repo_fenced.find(
        SupportQuery(
            category="headphones",
            task="return_policy",
            issue="退货规则与适用条件：拆封查验能退吗？",
        )
    )
    assert recovered.id == "chunk-e49"
    assert "不能仅凭拆封拒绝" in recovered.customer_reply

    # 4) applicable=false 省略 chunk_id/paragraph -> 归类 RAG_NO_APPLICABLE_RULE。
    missing_zero_json = json.dumps(
        {
            "applicable": False,
            "handling": "human",
            "decision": "not_applicable",
            "clarifying_question": "请问您是哪一款耳机？",
            "clarifying_slot": "model",
        },
        ensure_ascii=False,
    )
    raw_inapp = AIMessage(content=missing_zero_json, response_metadata={"finish_reason": "stop"})
    try:
        PydanticOutputParser(pydantic_object=RuleSelection).parse(missing_zero_json)
    except Exception as exc:
        inapp_err = exc
    repo_inapp = _build_rag(
        [chunk],
        SimpleNamespace(
            invoke=lambda messages: {
                "raw": raw_inapp,
                "parsed": None,
                "parsing_error": inapp_err,
            }
        ),
    )
    with pytest.raises(ValueError, match="RAG_NO_APPLICABLE_RULE") as raised_inapp:
        repo_inapp.find(SupportQuery(category="headphones", issue="我的耳机降噪好像不太灵"))
    assert getattr(raised_inapp.value, "rag_decision", None) == "not_applicable"
    assert getattr(raised_inapp.value, "rag_clarifying_slot", None) == "model"

    # 5) finish_reason="length" 截断 JSON -> 准确归类 RAG_SELECTION_TRUNCATED（非泛化 ERROR）。
    truncated_raw = AIMessage(
        content='{"applicable": true, "chunk_id": "chunk-e49"',
        response_metadata={"finish_reason": "length"},
    )
    try:
        PydanticOutputParser(pydantic_object=RuleSelection).parse(truncated_raw.content)
    except Exception as exc:
        trunc_err = exc
    repo_trunc = _build_rag(
        [chunk],
        SimpleNamespace(
            invoke=lambda messages: {
                "raw": truncated_raw,
                "parsed": None,
                "parsing_error": trunc_err,
            }
        ),
    )
    with pytest.raises(ValueError, match="RAG_SELECTION_TRUNCATED"):
        repo_trunc.find(SupportQuery(category="headphones", issue="我的耳机左边没声音"))


def _build_e38_graph(tmp_path, responses):
    order_rows = [
        {
            "id": ORDER,
            "user_id": USER.user_id,
            "synthetic": True,
            "order_status": "delivered",
            "order_status_label": "已签收",
            "shipping_status": "已发货",
            "logistics_status": "已签收",
            "tracking_number": "DEMO-TRACK-0004",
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
        }
    ]
    orders_path = tmp_path / "orders.json"
    orders_path.write_text(json.dumps(order_rows, ensure_ascii=False), encoding="utf-8")

    class AlwaysEligibleReturnRules:
        def find(self, query):
            return SupportKnowledge(
                id="TEST-E38-RULE",
                category=query.category,
                question=query.issue,
                answer="测试规则：支持提供模拟退货入口。",
                applicability="回归测试夹具",
                source={"handling": "return_eligible", "reference_text": "测试规则"},
                data_origin="synthetic_test_fixture",
            )

    return create_order_agent(
        Settings(
            orders_path=orders_path,
            mock_return_scenario="eligible",
            after_sales_db_path=tmp_path / "e38_state.sqlite3",
        ),
        model=ScriptedChatModel(responses=responses),
        return_clock=lambda: NOW,
        support_repository=AlwaysEligibleReturnRules(),
    )


@pytest.mark.parametrize(
    "turn2_args",
    [
        # 情况 A：首轮未登记 symptom，次轮改因带 relation="correction" -> 不应误报目标不明。
        {
            "order_id": ORDER,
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
                }
            ],
        },
        # 情况 B：模型省略了中间的“订单仍是DEMO-HP-O-0004，”子句 -> 仍应识别本轮明确改因。
        {
            "order_id": ORDER,
            "reason": "左耳无声",
            "turn_kind": "provide_information",
            "is_return_request": False,
            "reason_update": "replace",
            "reason_quote": "修改这次申请：退货原因改为左耳无声",
        },
        # 情况 C：模型漏传 reason_quote，但原话明确写出“退货原因改为左耳无声” -> 顺利更新。
        {
            "order_id": ORDER,
            "reason": "左耳无声",
            "turn_kind": "provide_information",
            "is_return_request": False,
            "reason_update": "replace",
            "reason_quote": "",
        },
    ],
)
def test_p1_10_e38_return_reason_update_succeeds_without_redundant_loop(tmp_path, turn2_args):
    """E38 回归：用户明确修改退货原因时直接更新并重新请求确认，随后按新原因生成模拟入口。"""
    graph = _build_e38_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {"order_id": ORDER, "reason": "佩戴不舒服", "turn_kind": "request"},
            ),
            tool_call("handle_return", turn2_args),
        ],
    )
    cfg = {"configurable": {"thread_id": "e38-flow"}}
    t1 = graph.invoke(
        {"messages": [("user", f"订单{ORDER}耳机佩戴不舒服，我明确申请退货。")]},
        config=cfg,
        context=USER,
    )
    assert t1["return_stage"] == "awaiting_confirmation"
    assert t1["return_reason"] == "佩戴不舒服"
    old_binding = t1["return_confirmation_payload"]

    t2 = graph.invoke(
        {
            "messages": [
                (
                    "user",
                    f"修改这次申请：订单仍是{ORDER}，退货原因改为左耳无声。"
                    "先不要执行，请按新原因重新让我确认。",
                )
            ]
        },
        config=cfg,
        context=USER,
    )
    assert t2["return_stage"] == "awaiting_confirmation"
    assert t2["return_reason"] == "左耳无声"
    assert t2["return_confirmation_payload"] != old_binding
    assert t2["return_confirmation_payload"]["reason"] == "左耳无声"
    assert "左耳无声" in t2["messages"][-1].text
    assert not t2["return_result"].get("url")

    t3 = graph.invoke(
        {"messages": [("user", f"确认退货 {ORDER}")]},
        config=cfg,
        context=USER,
    )
    assert t3["return_stage"] == "link_ready"
    assert t3["return_reason"] == "左耳无声"
    assert t3["return_result"]["url"].startswith("https://returns.example.invalid/")


@pytest.mark.parametrize(
    "blocked_text,reason_quote",
    [
        ("不要把退货原因改为左耳无声，先按原来的办", "退货原因改为左耳无声"),
        ("刚才朋友说“退货原因改为左耳无声”，我可没打算改", "退货原因改为左耳无声"),
        ("左耳无声", "不存在的修改意图"),
    ],
)
def test_p1_10_e38_negated_or_quoted_reason_change_is_still_rejected(
    tmp_path, blocked_text, reason_quote
):
    """防误改边界：否定、转述引用或无修改意图时，即使模型错传 replace 仍必须拒绝。"""
    graph = _build_e38_graph(
        tmp_path,
        responses=[
            tool_call(
                "handle_return",
                {"order_id": ORDER, "reason": "佩戴不舒服", "turn_kind": "request"},
            ),
            tool_call(
                "handle_return",
                {
                    "order_id": ORDER,
                    "reason": "左耳无声",
                    "turn_kind": "provide_information",
                    "is_return_request": False,
                    "reason_update": "replace",
                    "reason_quote": reason_quote,
                },
            ),
        ],
    )
    cfg = {"configurable": {"thread_id": "e38-block"}}
    graph.invoke(
        {"messages": [("user", f"订单{ORDER}耳机佩戴不舒服，我明确申请退货。")]},
        config=cfg,
        context=USER,
    )
    blocked = graph.invoke(
        {"messages": [("user", blocked_text)]},
        config=cfg,
        context=USER,
    )
    assert blocked["return_result"]["code"] == "UNSUPPORTED_USER_FACT"
    assert blocked["return_reason"] == "佩戴不舒服"


def test_prompts_align_with_return_policy_and_presales_sync():
    """校验提示词包含退货政策防元数据泄露、售前历史价/排除项与直接转人工/参数同步说明。"""
    sys_prompt = load_prompt("order_system_prompt")
    rag_prompt = load_prompt("rag_selection_prompt")
    assert "historical_price_display" in sys_prompt
    assert "excluded_brands" in sys_prompt
    assert "excluded_connections" in sys_prompt
    assert "请直接转人工客服" in sys_prompt
    assert "绝不传issue_id或null" in sys_prompt
    assert "synthetic=true" in sys_prompt
    assert "return_policy" in rag_prompt
    assert "synthetic=true" in rag_prompt
    assert "场景族" in rag_prompt
