"""Codex R2 实机复测回归测试：P1-5 耳机佩戴方式防误判 + P2-7 鼠标连接方式补问必含蓝牙。

全部使用口语化中文业务提问与离线内存/本地目录夹具，不访问外网或真实知识库。
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from orderagent.agents.agent_factory import create_order_agent
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.repositories.product_recommender import ProductRecommender
from orderagent.repositories.product_repository import JsonProductRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.schemas.product_schema import (
    UNRECORDED_HEADPHONE_FORM_FACTOR_NOTICE,
    ParameterEvidence,
    PresalesRecommendQuery,
    ProductQuery,
    ProductSource,
    StoredProduct,
    resolve_headphone_form_factor,
)
from orderagent.schemas.support_schema import SupportKnowledge, SupportQuery
from orderagent.settings import Settings
from orderagent.support_symptoms import (
    normalize_connection_clarification,
    pick_low_risk_clarification,
)
from orderagent.tools import PresalesRecommendTool, ProductQueryTool
from orderagent.tools.support_tools import (
    QualityAction,
    QualityDecisionContext,
    decide_quality_action,
)
from tests.fake_chat_model import ScriptedChatModel, tool_call
from tests.test_support_tools import RecordingGateway


@pytest.fixture(scope="module")
def repository() -> JsonProductRepository:
    return JsonProductRepository(Settings().products_path)


@pytest.fixture(scope="module")
def recommender(repository: JsonProductRepository) -> ProductRecommender:
    return ProductRecommender.from_repository(repository)


@pytest.fixture(scope="module")
def query_tool(repository: JsonProductRepository) -> ProductQueryTool:
    return ProductQueryTool(repository)


@pytest.fixture(scope="module")
def presales_tool(recommender: ProductRecommender) -> PresalesRecommendTool:
    return PresalesRecommendTool(recommender)


# =============================================================================
# 1. P1-5：全量 200 款耳机佩戴方式准确度校验与 Codex R2 实机复现用例
# =============================================================================


def test_all_200_headphones_form_factor_accuracy_and_zero_in_ear_as_over_ear(
    repository: JsonProductRepository,
    recommender: ProductRecommender,
    query_tool: ProductQueryTool,
):
    """核验 data/products.json 全量 200 款耳机：0 款入耳/耳塞被误标头戴式，0 款多形态冲突。"""
    headphones = [p for p in repository._products if p.category == "headphones"]
    assert len(headphones) == 200

    style_features = ("in_ear", "on_ear", "over_ear")
    in_ear_or_earbud_count = 0
    over_ear_count = 0
    on_ear_count = 0

    for product in headphones:
        indexed = recommender.get_indexed(product.id)
        assert indexed is not None
        form_factor, display, evidence = resolve_headphone_form_factor(product)
        assert indexed.form_factor == form_factor
        assert indexed.form_factor_display == display
        assert display, f"{product.id} 必须返回明确的佩戴方式或未记载说明"

        # 1) 互斥保证：单款耳机绝不同时拥有多个佩戴形态特征
        matched_styles = [feat for feat in style_features if feat in indexed.features]
        assert len(matched_styles) <= 1, f"{product.id} 出现冲突佩戴形态: {matched_styles}"

        # 2) 所有证据片段必须严格为原目录逐字子串
        ev_flat = {
            snippet.strip()
            for grp in product.evidence_groups.values()
            for snippet in grp.evidence
        }
        sc_set = set(product.source_categories)
        for quote in evidence:
            assert (
                quote in product.description
                or quote in ev_flat
                or quote in product.name
                or quote in sc_set
            ), f"{product.id} 佩戴方式证据非原文逐字子串: {quote!r}"

        # 3) 叶类目硬一致性：Earbud & In-Ear 绝不能标为 over_ear 或头戴式
        if "Earbud & In-Ear Headphones" in sc_set:
            assert form_factor in {"in_ear", "earbud"}, (
                f"{product.id} 为 Earbud & In-Ear 叶类目却被标为 {form_factor}"
            )
            assert "in_ear" in indexed.features
            assert "over_ear" not in indexed.features
            assert "on_ear" not in indexed.features
            assert "非头戴式" in display
            assert "头戴包耳式" not in display

        if "Over-Ear Headphones" in sc_set:
            assert form_factor == "over_ear"
            assert "over_ear" in indexed.features
            assert "in_ear" not in indexed.features
            assert "on_ear" not in indexed.features

        if "On-Ear Headphones" in sc_set:
            assert form_factor == "on_ear"
            assert "on_ear" in indexed.features
            assert "over_ear" not in indexed.features
            assert "in_ear" not in indexed.features

        if form_factor in {"in_ear", "earbud"}:
            in_ear_or_earbud_count += 1
            assert "over_ear" not in indexed.features
            assert "非头戴式" in display
        elif form_factor == "over_ear":
            over_ear_count += 1
            assert "头戴包耳式" in display
        elif form_factor == "on_ear":
            on_ear_count += 1
            assert "压耳式" in display
        else:
            assert display == UNRECORDED_HEADPHONE_FORM_FACTOR_NOTICE

    assert in_ear_or_earbud_count >= 70
    assert over_ear_count >= 65
    assert on_ear_count >= 28

    # 非耳机品类不输出耳机佩戴方式字段
    for non_hp in [p for p in repository._products if p.category != "headphones"]:
        assert resolve_headphone_form_factor(non_hp) == (None, None, ())
    m185_res = query_tool.execute(ProductQuery(query="MS-P-0002"))
    assert m185_res.ok
    assert "form_factor" not in m185_res.data["products"][0]


def test_codex_r2_p1_5_ps202nc_anc_recommend_and_query_ground_in_ear_not_over_ear(
    presales_tool: PresalesRecommendTool,
    query_tool: ProductQueryTool,
):
    """复现 Codex R2 buy-1/2/3 与 audit-2：PS202NC 标入耳式（非头戴式），Tumi 标头戴包耳式。"""
    # 1) Codex buy-1/2/3 口语问句：主动降噪 + 一千块以内
    rec_res = presales_tool.execute(
        PresalesRecommendQuery(
            category="耳机",
            use_cases=["主动降噪"],
            max_budget_cny=1000,
            query_text="想买个耳机，必须支持主动降噪，预算一千块以内",
            limit=5,
        )
    )
    assert rec_res.ok
    assert rec_res.data["action"] == "recommend"
    by_id = {c["product_id"]: c for c in rec_res.data["candidates"]}
    assert {"HP-P-0153", "HP-P-0152", "HP-P-0111", "HP-P-0069"} <= set(by_id)

    ps202 = by_id["HP-P-0153"]
    assert ps202["form_factor"] == "in_ear"
    assert "入耳式" in ps202["form_factor_display"]
    assert "Earbud & In-Ear Headphones" in ps202["form_factor_display"]
    assert "非头戴式" in ps202["form_factor_display"]
    assert "佩戴方式：" in ps202["known_specs_summary"]
    assert "非头戴式" in ps202["known_specs_summary"]

    tumi = by_id["HP-P-0152"]
    assert tumi["form_factor"] == "over_ear"
    assert "头戴包耳式" in tumi["form_factor_display"]
    assert "佩戴方式：头戴包耳式" in tumi["known_specs_summary"]

    spracht = by_id["HP-P-0111"]
    assert spracht["form_factor"] == "in_ear"
    assert "入耳式" in spracht["form_factor_display"]
    assert "非头戴式" in spracht["form_factor_display"]

    samson = by_id["HP-P-0069"]
    assert samson["form_factor"] == "over_ear"
    assert "头戴包耳式" in samson["form_factor_display"]

    # 2) Codex audit-2 单品追问：query_products 必须显式透出 PS202NC 的入耳式目录依据
    q_res = query_tool.execute(ProductQuery(query="Phiaton PS202NC"))
    assert q_res.ok
    assert q_res.data["match_type"] == "detail"
    prod = q_res.data["products"][0]
    assert prod["id"] == "HP-P-0153"
    assert prod["form_factor"] == "in_ear"
    assert "入耳式" in prod["form_factor_display"]
    assert "Earbud & In-Ear Headphones" in prod["form_factor_display"]
    assert "非头戴式" in prod["form_factor_display"]
    assert prod["form_factor_evidence"] == ["Earbud & In-Ear Headphones"]
    # 仍保持 StoredProduct.source_categories 默认不直接序列化外泄
    assert "source_categories" not in prod

    # 3) 仅按“头戴式”筛选主动降噪耳机时，绝不能混入入耳式 PS202NC 或 ANC-3010
    over_only = presales_tool.execute(
        PresalesRecommendQuery(
            category="耳机",
            use_cases=["主动降噪", "头戴式"],
            max_budget_cny=1000,
            query_text="想买个头戴式主动降噪耳机，预算一千块以内",
            limit=5,
        )
    )
    assert over_only.ok
    over_ids = {c["product_id"] for c in over_only.data["candidates"]}
    assert "HP-P-0153" not in over_ids
    assert "HP-P-0111" not in over_ids
    assert {"HP-P-0152", "HP-P-0069"} <= over_ids

    # 4) 按“入耳式”筛选主动降噪耳机时，必须命中 PS202NC 与 ANC-3010 且排除头戴式
    in_ear_only = presales_tool.execute(
        PresalesRecommendQuery(
            category="耳机",
            use_cases=["主动降噪", "入耳式"],
            max_budget_cny=1000,
            query_text="想买个入耳式主动降噪耳机，预算一千块以内",
            limit=5,
        )
    )
    assert in_ear_only.ok
    in_ear_ids = {c["product_id"] for c in in_ear_only.data["candidates"]}
    assert {"HP-P-0153", "HP-P-0111"} <= in_ear_ids
    assert "HP-P-0152" not in in_ear_ids
    assert "HP-P-0069" not in in_ear_ids

    # 5) 耳机横向对比必须单独列出“佩戴方式（原目录依据）”维度且按 product_id 隔离
    cmp_res = presales_tool.execute(
        PresalesRecommendQuery(
            compare_models=["HP-P-0153", "HP-P-0152"],
            query_text="帮我对比一下 Phiaton PS202NC 和 HP-P-0152，哪款是入耳哪款是头戴？",
        )
    )
    assert cmp_res.ok and cmp_res.data["action"] == "compare"
    rows = {row["dimension"]: row["values"] for row in cmp_res.data["comparison_rows"]}
    assert "佩戴方式（原目录依据）" in rows
    assert "非头戴式" in rows["佩戴方式（原目录依据）"]["HP-P-0153"]
    assert "头戴包耳式" in rows["佩戴方式（原目录依据）"]["HP-P-0152"]


def test_p1_5_form_factor_edge_cases_controls_on_the_ear_unrecorded_and_hooks(
    recommender: ProductRecommender,
    query_tool: ProductQueryTool,
):
    """核验 on-ear controls 不误标压耳、On-the-Ear 正确识别、未记载如实说明、耳挂不误判头戴。"""
    # HP-P-0014 / HP-P-0024 描述含 "on-ear controls"，必须纯 over_ear，绝不误标 on_ear
    for pid in ("HP-P-0014", "HP-P-0024"):
        item = recommender.get_indexed(pid)
        assert item is not None
        assert item.form_factor == "over_ear"
        assert "over_ear" in item.features
        assert "on_ear" not in item.features

    # HP-P-0120 (Logitech H600) 仅含 "on-ear controls" 且无形态叶类目，必须保持未记载
    h600 = recommender.get_indexed("HP-P-0120")
    assert h600 is not None
    assert h600.form_factor is None
    assert h600.form_factor_display == UNRECORDED_HEADPHONE_FORM_FACTOR_NOTICE
    assert "on_ear" not in h600.features

    # HP-P-0156 商品名含 "On-the-Ear"，必须准确识别为 on_ear
    hp156 = recommender.get_indexed("HP-P-0156")
    assert hp156 is not None
    assert hp156.form_factor == "on_ear"
    assert "on_ear" in hp156.features

    # HP-P-0008 (Logitech G930) 原目录无佩戴形态记载 -> query_products 诚实标注未记载
    g930_res = query_tool.execute(ProductQuery(query="HP-P-0008"))
    assert g930_res.ok
    g930 = g930_res.data["products"][0]
    assert g930["form_factor"] is None
    assert g930["form_factor_display"] == UNRECORDED_HEADPHONE_FORM_FACTOR_NOTICE
    assert g930["form_factor_evidence"] == []

    # 合成边界用例：带 "over-ear hooks" 耳挂描述的运动耳塞绝不误判为头戴式
    sport_earbud = StoredProduct(
        id="HP-TEST-HOOK",
        name="SportFit - Runner Wireless Earbuds - Black",
        brand="SportFit",
        model="SF-100",
        category="headphones",
        category_name="耳机",
        source_sku="9990001",
        description="Sweatproof earbud headphones with flexible over-ear hooks and microphone",
        evidence_groups={
            "音频特性": ParameterEvidence(
                evidence=["Sweatproof earbud headphones with flexible over-ear hooks"],
                note="test",
            )
        },
        source=ProductSource(source_id="S01", url="https://example.invalid/sf100"),
        source_last_updated="2016-05-09",
        source_categories=["Audio", "Headphones", "Earbud & In-Ear Headphones"],
    )
    ff, display, _ = resolve_headphone_form_factor(sport_earbud)
    assert ff == "earbud"
    assert display is not None and "非头戴式" in display


# =============================================================================
# 2. P2-7：鼠标连接方式补问必须包含蓝牙（覆盖售后规则澄清、无规则澄清、售前澄清）
# =============================================================================


@pytest.mark.parametrize(
    "incomplete_question",
    [
        "你的鼠标是通过USB有线连接，还是用USB接收器连接的？",  # Codex E53-2-1 原文
        "鼠标是有线USB连接，还是通过USB接收器连接？",  # Codex E53-3-1 原文
        "请问鼠标是用有线连接还是2.4G接收器连接的？",
        "连接方式",
        "需核对的条件：有线 / USB接收器",
    ],
)
def test_codex_r2_p2_7_e53_rule_clarify_always_includes_bluetooth(incomplete_question: str):
    """复现 Codex E53-2-1/3-1：规则澄清若遗漏蓝牙选项，代码确定性补全为三模询问（含蓝牙）。"""
    user_msg = "我的电脑是Windows 11，鼠标左键失灵了，先怎么检查？连接方式我还没说明。"
    decision = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice",
                issue="鼠标左键失灵",
                environment="Windows 11",
                original_statements=[user_msg],
            ),
            effective_env="Windows 11",
            latest_user=user_msg,
            all_user_statements=(user_msg,),
            knowledge=SupportKnowledge(
                id="RAG-MS-E53",
                category="mice",
                question="鼠标左键失灵",
                answer="按连接方式核对 USB 或无线连接。",
                customer_reply="",
                applicability="Windows 11 鼠标",
                source={"handling": "clarify"},
                data_origin="ragflow_retrieval",
                missing_information=[incomplete_question],
            ),
        )
    )
    assert decision.action == QualityAction.CLARIFY
    assert decision.branch == "B16_RULE_CLARIFY"
    assert "蓝牙" in decision.message
    assert "有线" in decision.message
    assert "接收器" in decision.message
    assert decision.message.count("？") == 1


def test_codex_r2_p2_7_e53_preserves_question_already_mentioning_bluetooth():
    """复现 Codex E53-1-1：若规则补问已包含蓝牙选项，原样保留不画蛇添足。"""
    user_msg = "我的电脑是Windows 11，鼠标左键失灵了，先怎么检查？连接方式我还没说明。"
    good_q = "你的鼠标是通过USB连接（有线或USB接收器），还是仅用蓝牙连接？"
    decision = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice",
                issue="鼠标左键失灵",
                environment="Windows 11",
                original_statements=[user_msg],
            ),
            effective_env="Windows 11",
            latest_user=user_msg,
            all_user_statements=(user_msg,),
            knowledge=SupportKnowledge(
                id="RAG-MS-E53-GOOD",
                category="mice",
                question="鼠标左键失灵",
                answer="按连接方式排查。",
                customer_reply="",
                applicability="Windows 11 鼠标",
                source={"handling": "clarify"},
                data_origin="ragflow_retrieval",
                missing_information=[good_q],
            ),
        )
    )
    assert decision.action == QualityAction.CLARIFY
    assert decision.message == good_q


def test_codex_r2_p2_7_no_rule_selector_and_fallback_clarify_include_bluetooth():
    """无适用规则分支（选规补问遗漏蓝牙 & 选规空补问兜底）对鼠标左键失灵均稳定包含蓝牙。"""
    user_msg = "我的电脑是Windows 11，鼠标左键失灵了，先怎么检查？连接方式我还没说明。"

    # 1) 选规返回 connection 槽位补问但遗漏蓝牙 -> 自动补全三模询问
    d_selector = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice",
                issue="鼠标左键失灵",
                environment="Windows 11",
                original_statements=[user_msg],
            ),
            effective_env="Windows 11",
            latest_user=user_msg,
            all_user_statements=(user_msg,),
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
            selector_clarifying_question="你的鼠标是通过USB有线连接，还是用USB接收器连接的？",
            selector_clarifying_slot="connection",
        )
    )
    assert d_selector.action == QualityAction.CLARIFY
    assert d_selector.branch == "B09_NO_RULE_LOW_RISK_CLARIFY"
    assert "蓝牙" in d_selector.message and "有线" in d_selector.message
    assert "接收器" in d_selector.message

    # 2) 选规未生成补问时，低风险兜底也能识别“鼠标左键失灵”并给出含蓝牙的单问
    d_fallback = decide_quality_action(
        QualityDecisionContext(
            retrieved=True,
            query=SupportQuery(
                category="mice",
                issue="鼠标左键失灵",
                environment="Windows 11",
                original_statements=[user_msg],
            ),
            effective_env="Windows 11",
            latest_user=user_msg,
            all_user_statements=(user_msg,),
            retrieval_error_code="RAG_NO_APPLICABLE_RULE",
            rag_decision="not_applicable",
        )
    )
    assert d_fallback.action == QualityAction.CLARIFY
    assert d_fallback.branch == "B09_NO_RULE_LOW_RISK_CLARIFY"
    assert d_fallback.result_extras["missing_slot"] == "connection"
    assert "蓝牙" in d_fallback.message and "有线" in d_fallback.message
    assert "接收器" in d_fallback.message

    # 3) 外观类无关描述仍直接转人工，不放宽未知症状兜底边界
    assert pick_low_risk_clarification("mice", None, "我的鼠标外壳蹭掉漆了", ()) is None


def test_p2_7_connection_clarify_guards_for_steps_wireless_and_excluded_bluetooth():
    """验证连接补问兜底的精确边界：不改写步骤追问、尊重用户排除蓝牙、无线款只问蓝牙/接收器。"""
    # 1) 排查步骤确认问题绝不被误改为连接方式询问
    step_q1 = "把USB接收器改插到电脑自带USB口试过了吗？"
    step_q2 = "拔下USB接收器重插后左键恢复了吗？"
    assert (
        normalize_connection_clarification(step_q1, category="mice", known_text="鼠标左键失灵")
        == step_q1
    )
    assert (
        normalize_connection_clarification(step_q2, category="mice", known_text="鼠标左键失灵")
        == step_q2
    )

    # 2) 用户明确排除蓝牙时，不强行再把蓝牙加回来
    no_bt_q = "你的鼠标是通过USB有线连接，还是用USB接收器连接的？"
    assert (
        normalize_connection_clarification(
            no_bt_q, category="mice", known_text="我这鼠标不是蓝牙的，左键点不动"
        )
        == no_bt_q
    )

    # 3) 用户已明确是无线鼠标但未说蓝牙还是接收器 -> 补全蓝牙与接收器二选一（不问有线）
    wl_q = normalize_connection_clarification(
        "你的无线鼠标是用USB接收器连接的吗？",
        category="mice",
        known_text="我的无线鼠标左键失灵了",
    )
    assert "蓝牙" in wl_q and "接收器" in wl_q and "有线" not in wl_q

    # 4) 复合多维度缺项（如“连接方式和设备系统？”）未列举局部连接方式时保持原样，不丢失其他维度
    multi_dim_q = "连接方式和设备系统？"
    assert (
        normalize_connection_clarification(
            multi_dim_q, category="headphones", known_text="左耳无声"
        )
        == multi_dim_q
    )
    multi_model_q = "请补充设备型号和连接方式？"
    assert (
        normalize_connection_clarification(
            multi_model_q, category="mice", known_text="鼠标左键失灵"
        )
        == multi_model_q
    )


def test_codex_r2_p2_7_e53_end_to_end_agent_and_presales_mouse_clarify(
    tmp_path, presales_tool: PresalesRecommendTool
):
    """端到端验证售后 E53 多轮补答蓝牙与售前鼠标澄清均包含蓝牙选项。"""
    clarify_missing_bt = SupportKnowledge(
        id="RAG-MS-E53-CL",
        category="mice",
        question="鼠标左键失灵",
        answer="需确认连接方式后给出排查步骤。",
        customer_reply="",
        applicability="鼠标",
        source={"handling": "clarify"},
        data_origin="ragflow_retrieval",
        missing_information=["鼠标是有线USB连接，还是通过USB接收器连接？"],
    )
    bt_advice = SupportKnowledge(
        id="RAG-MS-E53-BT",
        category="mice",
        question="蓝牙鼠标左键失灵",
        answer="在 Windows 11 蓝牙设置里移除该鼠标后重新配对，并确认电量充足。",
        customer_reply="先确认鼠标电量充足，在 Windows 11 蓝牙设置里移除后重新配对再试左键。",
        applicability="Windows 11 蓝牙鼠标",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )

    class SeqRepo:
        def __init__(self, items):
            self.items = list(items)
            self.seen_envs: list[str] = []

        def find(self, query):
            self.seen_envs.append(query.environment)
            return self.items.pop(0)

    repo = SeqRepo([clarify_missing_bt, bt_advice])
    gw = RecordingGateway()
    graph = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "e53.sqlite3"),
        model=ScriptedChatModel(
            responses=[
                tool_call(
                    "query_quality_support",
                    {
                        "category": "mice",
                        "issue": "鼠标左键失灵",
                        "environment": "Windows 11",
                    },
                    "e53-1",
                ),
                tool_call(
                    "query_quality_support",
                    {
                        "category": "mice",
                        "issue": "鼠标左键失灵",
                        "environment": "蓝牙",
                        "is_question": False,
                    },
                    "e53-2",
                ),
                AIMessage(content="不应绕过确定性回复"),
            ]
        ),
        handoff_gateway=gw,
        support_repository=repo,
        issue_repository=IssueRepository(tmp_path / "e53_chat.sqlite3"),
    )
    cfg = {"configurable": {"thread_id": "t-e53-r2"}}
    ctx = ToolContext(user_id="DEMO-U-004", conversation_id="conv-e53-r2")

    s1 = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "我的电脑是Windows 11，鼠标左键失灵了，先怎么检查？"
                        "连接方式我还没说明。"
                    ),
                    id="e53-m1",
                )
            ]
        },
        config=cfg,
        context=ctx,
    )
    assert s1["support_phase"] == "awaiting_information"
    reply1 = s1["messages"][-1].text
    assert "蓝牙" in reply1 and "有线" in reply1 and "接收器" in reply1
    tmsg1 = next(
        m
        for m in s1["messages"]
        if isinstance(m, ToolMessage) and m.name == "query_quality_support"
    )
    assert any("蓝牙" in item for item in tmsg1.artifact["data"]["missing_information"])
    assert not gw.requests

    s2 = graph.invoke(
        {"messages": [HumanMessage(content="我是用蓝牙连电脑的", id="e53-m2")]},
        config=cfg,
        context=ctx,
    )
    assert s2["support_phase"] == "advised"
    assert "蓝牙" in repo.seen_envs[1] and "Windows 11" in repo.seen_envs[1]
    assert "重新配对" in s2["messages"][-1].text
    assert not gw.requests

    # 售前鼠标宽泛求推荐澄清问句也明确包含有线、2.4G无线与蓝牙
    pre_clarify = presales_tool.execute(
        PresalesRecommendQuery(query_text="我想买个鼠标，有啥推荐吗？")
    )
    assert pre_clarify.ok
    assert pre_clarify.data["action"] == "clarify"
    q_text = pre_clarify.data["clarifying_question"]
    assert "有线" in q_text and "无线" in q_text and "蓝牙" in q_text
    assert any(
        isinstance(m, ToolMessage) and m.name == "query_quality_support" for m in s2["messages"]
    )
