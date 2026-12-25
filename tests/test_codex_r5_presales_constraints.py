"""Codex R5 浏览器复测回归测试：口语导购防误加佩戴/便携约束 + Marley Zion 卡片零泄漏。

全部使用口语化中文业务问句与离线本地目录夹具，覆盖：
1. 被动隔音否定短语（“光靠耳塞堵住声音的不算”等）不触发 in_ear 过滤；
2. “通勤/地铁/别的都无所谓”使用场景不触发 portable/in_ear 硬过滤；
3. 4 类通勤/主动降噪口语问法（含模型误填 use_cases 纠偏）均严格命中同一批 4 款真 ANC 耳机；
4. 正向对照（“我要入耳式主动降噪”、“轻巧便携的主动降噪耳机”、“头戴式主动降噪耳机”）仍精准生效；
5. 明确拒绝非主动降噪时，即使放宽兜底（no_match_relaxed）也不返回 Marley Zion 等无 ANC 款式；
6. `web_routes/shop.py` `turn_cards` 复现 R5 casual-12/casual-13 及“无主动降噪依据”等正文标注，
   确保 Marley Zion 绝不泄漏进页面卡片，并通过 FastAPI `/api/chat` 与 `/api/session` 端到端验证。
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from orderagent.accounts import AccountStore, initialize
from orderagent.agents.agent_factory import create_order_agent
from orderagent.repositories.product_recommender import (
    ProductRecommender,
    parse_presales_constraints,
    query_excludes_non_anc,
    query_requires_active_noise_cancelling,
)
from orderagent.repositories.product_repository import JsonProductRepository
from orderagent.schemas.product_schema import (
    CNY_TO_USD_REFERENCE_RATE,
    PresalesRecommendQuery,
)
from orderagent.settings import Settings
from orderagent.tools import PresalesRecommendTool
from orderagent.web import create_web_app
from orderagent.web_routes.shop import turn_cards
from tests.fake_chat_model import ScriptedChatModel, tool_call

EXPECTED_ANC_UNDER_1000_IDS = {"HP-P-0153", "HP-P-0152", "HP-P-0111", "HP-P-0069"}
MARLEY_ZION_ID = "HP-P-0103"


@pytest.fixture(scope="module")
def repository() -> JsonProductRepository:
    return JsonProductRepository(Settings().products_path)


@pytest.fixture(scope="module")
def recommender(repository: JsonProductRepository) -> ProductRecommender:
    return ProductRecommender.from_repository(repository)


@pytest.fixture(scope="module")
def presales_tool(recommender: ProductRecommender) -> PresalesRecommendTool:
    return PresalesRecommendTool(recommender)


# =============================================================================
# 1. 四类口语问法一致性：绝不误加 in_ear/portable，严格返回同一批 4 款真 ANC 耳机
# =============================================================================


@pytest.mark.parametrize(
    "utterance",
    [
        "通勤地铁吵死了，想换副耳机，一千块打住，得主动降噪哈，光靠耳塞堵住声音的不算。",
        "一千块打住，得主动降噪哈，光靠耳塞堵住声音的不算。",
        "想换副耳机，一千块打住，得主动降噪哈，光靠耳塞堵住声音的不算。",
        "千元内的主动降噪耳机，推荐几款呗",
        "我坐地铁用，耳机别超一千，主动降噪是必须的，别的都无所谓。",
        "想买副耳机坐地铁用，预算一千，得有主动降噪。帮我推荐几款呗，别的都无所谓。",
    ],
)
def test_r5_all_four_colloquial_anc_commute_phrasings_match_same_4_verified_anc_models(
    recommender: ProductRecommender,
    presales_tool: PresalesRecommendTool,
    utterance: str,
):
    """R5 casual/train/clarify：4 类问法必须严格命中相同的 4 款真 ANC 耳机。"""
    query = PresalesRecommendQuery(query_text=utterance, limit=5)
    parsed = parse_presales_constraints(query, known_brands=recommender._known_brands)
    assert parsed.category == "headphones"
    assert parsed.features == ("active_noise_cancelling",)
    assert "in_ear" not in parsed.features
    assert "portable" not in parsed.features
    assert parsed.raw_unmatched_use_cases == ()
    assert parsed.max_budget_usd == pytest.approx(round(1000 / CNY_TO_USD_REFERENCE_RATE, 2))

    result = recommender.recommend(query)
    assert result.action == "recommend"
    assert result.total_strict_matches == 4
    ids = {item.product_id for item in result.candidates}
    assert ids == EXPECTED_ANC_UNDER_1000_IDS
    assert MARLEY_ZION_ID not in ids
    assert "extra_requirements" not in result.applied_constraints
    assert result.applied_constraints["features"] == ["active_noise_cancelling"]
    for item in result.candidates:
        assert item.unverified_requirements == []
        assert any("主动降噪" in reason for reason in item.matched_reasons)

    tool_res = presales_tool.execute(query)
    assert tool_res.ok is True
    assert tool_res.data["action"] == "recommend"
    assert tool_res.data["total_strict_matches"] == 4
    assert {c["product_id"] for c in tool_res.data["candidates"]} == EXPECTED_ANC_UNDER_1000_IDS


@pytest.mark.parametrize(
    "utterance",
    [
        "想买个耳机，一千以内，不是靠耳塞堵住声音的那种，要主动降噪",
        "预算一千元内挑副耳机，不是靠耳塞堵，得带主动降噪",
        "一千元以内选耳机，被动隔音不算，要主动降噪",
        "一千块以内，光靠物理隔音的不算，要真主动降噪耳机",
        "预算一千块，没有主动降噪的不算，不要只有被动隔音的耳塞",
        "地铁通勤用，预算一千，光塞耳朵的不算，要主动降噪耳机",
    ],
)
def test_r5_passive_isolation_negation_variants_never_inject_in_ear_constraint(
    recommender: ProductRecommender,
    utterance: str,
):
    """各类被动隔音/耳塞堵音否定句式均在佩戴提取前剥离，且升级为非主动降噪硬排除。"""
    assert query_requires_active_noise_cancelling(utterance) is True
    assert query_excludes_non_anc(utterance) is True

    query = PresalesRecommendQuery(query_text=utterance, limit=5)
    parsed = parse_presales_constraints(query, known_brands=recommender._known_brands)
    assert parsed.features == ("active_noise_cancelling",)
    assert parsed.exclude_non_anc is True
    assert "in_ear" not in parsed.features
    assert "portable" not in parsed.features

    result = recommender.recommend(query)
    assert result.action == "recommend"
    assert result.total_strict_matches == 4
    assert {item.product_id for item in result.candidates} == EXPECTED_ANC_UNDER_1000_IDS


@pytest.mark.parametrize(
    "llm_use_cases,utterance",
    [
        (
            ["通勤", "主动降噪"],
            "我坐地铁用，耳机别超一千，主动降噪是必须的，别的都无所谓。",
        ),
        (
            ["地铁通勤", "便携", "主动降噪"],
            "我坐地铁用，耳机别超一千，主动降噪是必须的，别的都无所谓。",
        ),
        (
            ["主动降噪", "便携", "入耳式"],
            "通勤地铁吵死了，想换副耳机，一千块打住，得主动降噪哈，光靠耳塞堵住声音的不算。",
        ),
        (
            ["主动降噪", "入耳式"],
            "一千块打住，得主动降噪哈，光靠耳塞堵住声音的不算。",
        ),
        (
            ["主动降噪", "头戴式"],
            "我坐地铁用，耳机别超一千，主动降噪是必须的，别的都无所谓。",
        ),
        (
            ["通勤", "坐地铁用", "主动降噪", "光靠耳塞堵住声音的不算"],
            None,
        ),
    ],
)
def test_r5_tool_sanitizes_hallucinated_commute_portable_and_in_ear_use_cases(
    presales_tool: PresalesRecommendTool,
    llm_use_cases: list[str],
    utterance: str | None,
):
    """即使模型误将通勤/耳塞否定填入 use_cases（如便携、入耳式、通勤），工具与引擎仍自动纠偏。"""
    lc_tool = presales_tool.as_langchain_tool()
    msg = lc_tool.invoke(
        {
            "name": "recommend_products",
            "args": {
                "category": "耳机",
                "use_cases": llm_use_cases,
                "max_budget_cny": 1000,
                "query_text": utterance,
                "limit": 5,
            },
            "id": "call-r5-sanitize",
            "type": "tool_call",
        }
    )
    assert msg.artifact["ok"] is True
    data = msg.artifact["data"]
    assert data["action"] == "recommend"
    assert data["total_strict_matches"] == 4
    assert data["applied_constraints"]["features"] == ["active_noise_cancelling"]
    assert "extra_requirements" not in data["applied_constraints"]
    ids = {c["product_id"] for c in data["candidates"]}
    assert ids == EXPECTED_ANC_UNDER_1000_IDS
    assert MARLEY_ZION_ID not in ids
    for cand in data["candidates"]:
        assert cand["unverified_requirements"] == []


def test_r5_presales_tool_description_forbids_hallucinated_portable_and_in_ear(
    presales_tool: PresalesRecommendTool,
):
    """核对工具描述已明确禁止把通勤/地铁转成便携、把耳塞否定短语转成入耳式。"""
    desc = presales_tool.description
    assert "通勤" in desc and "便携" in desc
    assert "光靠耳塞堵住声音的不算" in desc and "入耳式" in desc
    assert "limit=5" in desc


# =============================================================================
# 2. 正向对照：用户明确要入耳式/头戴式/轻巧便携时仍精准过滤
# =============================================================================


def test_r5_explicit_wear_style_and_portable_positive_controls_still_filter(
    recommender: ProductRecommender,
):
    """正向对照：“我要入耳式主动降噪”等明确诉求必须继续精确过滤，绝不过度放宽。"""
    # 1) 裸句“我要入耳式主动降噪”（不带“耳机”二字）仍能识别耳机品类并只筛入耳式 ANC
    bare_in_ear = recommender.recommend(
        PresalesRecommendQuery(query_text="我要入耳式主动降噪", limit=5)
    )
    assert bare_in_ear.action == "recommend"
    assert bare_in_ear.applied_constraints["category"] == "headphones"
    assert set(bare_in_ear.applied_constraints["features"]) == {
        "active_noise_cancelling",
        "in_ear",
    }
    assert bare_in_ear.candidates
    for item in bare_in_ear.candidates:
        assert item.form_factor in {"in_ear", "earbud"}
        assert "active_noise_cancelling" in recommender.get_indexed(item.product_id).features

    # 2) 明确要入耳式 + 一千块打住 + 同时带被动隔音否定 -> 仍严格保留 in_ear 过滤（2 款）
    explicit_in_ear_with_neg = recommender.recommend(
        PresalesRecommendQuery(
            category="耳机",
            use_cases=["主动降噪", "入耳式"],
            max_budget_cny=1000,
            query_text="我要入耳式主动降噪耳机，一千块打住，光靠耳塞堵住声音的不算。",
            limit=5,
        )
    )
    assert explicit_in_ear_with_neg.action == "recommend"
    assert explicit_in_ear_with_neg.total_strict_matches == 2
    assert {c.product_id for c in explicit_in_ear_with_neg.candidates} == {
        "HP-P-0153",
        "HP-P-0111",
    }

    # 3) 明确要求“轻巧便携”+ 通勤 -> 仍保留 portable 过滤（仅带便携收纳件的 2 款）
    explicit_portable = recommender.recommend(
        PresalesRecommendQuery(
            category="耳机",
            use_cases=["主动降噪", "便携"],
            max_budget_cny=1000,
            query_text="通勤想买轻巧便携的主动降噪耳机，一千块以内",
            limit=5,
        )
    )
    assert explicit_portable.action == "recommend"
    assert explicit_portable.total_strict_matches == 2
    assert {c.product_id for c in explicit_portable.candidates} == {
        "HP-P-0152",
        "HP-P-0069",
    }

    # 4) 明确要求“头戴式” -> 仍保留 over_ear 过滤（2 款头戴包耳式 ANC）
    explicit_over_ear = recommender.recommend(
        PresalesRecommendQuery(
            query_text="想买副头戴式主动降噪耳机，千元以内",
            limit=5,
        )
    )
    assert explicit_over_ear.action == "recommend"
    assert explicit_over_ear.total_strict_matches == 2
    assert {c.product_id for c in explicit_over_ear.candidates} == {
        "HP-P-0152",
        "HP-P-0069",
    }


# =============================================================================
# 3. 放宽兜底（no_match_relaxed）防非 ANC 泄漏
# =============================================================================


def test_r5_explicit_non_anc_rejection_excludes_marley_zion_even_on_relaxed_fallback(
    recommender: ProductRecommender,
):
    """放宽兜底时，只要用户明确拒绝非主动降噪或要求必须主动降噪，绝不返回 Marley Zion。"""
    for utterance in (
        "通勤地铁吵死了，想换副耳机，一百块打住，得主动降噪哈，光靠耳塞堵住声音的不算。",
        "我坐地铁用，耳机别超一百块，主动降噪是必须的，别的都无所谓。",
    ):
        res = recommender.recommend(PresalesRecommendQuery(query_text=utterance, limit=5))
        assert res.action == "no_match_relaxed"
        assert res.total_strict_matches == 0
        assert res.candidates
        ids = {item.product_id for item in res.candidates}
        assert MARLEY_ZION_ID not in ids
        for item in res.candidates:
            indexed = recommender.get_indexed(item.product_id)
            assert indexed is not None
            assert "active_noise_cancelling" in indexed.features


# =============================================================================
# 4. web_routes/shop.py 卡片对齐与 Marley Zion 零泄漏（复现 R5 casual-12/13）
# =============================================================================


def _make_relaxed_tool_msg_with_marley_zion(call_id: str) -> ToolMessage:
    """构造与 R5 casual-12/13 相同的 3 款放宽卡片产物（PS202NC + Marley Zion + Tumi 00060）。"""
    artifact = {
        "ok": True,
        "data": {
            "action": "no_match_relaxed",
            "total_strict_matches": 0,
            "applied_constraints": {
                "category": "headphones",
                "category_name": "耳机",
                "features": ["active_noise_cancelling", "portable", "in_ear"],
                "max_budget_usd": 138.89,
            },
            "price_and_stock_notice": "商品资料来自2016年历史目录，所列价格均为2016年历史参考价。",
            "candidates": [
                {
                    "product_id": "HP-P-0153",
                    "name": "Phiaton - PS 202 NC Hands-Free Headset - Black",
                    "brand": "Phiaton",
                    "model": "PS202NC",
                    "category_name": "耳机",
                    "matched_reasons": [
                        "符合主动降噪（原文：Active Noise Cancelling technology）",
                        "符合入耳式/耳塞（原文：Earbud & In-Ear Headphones）",
                    ],
                    "relaxed_gaps": ["放宽了特性条件：资料未记载「便携/轻巧设计」证据"],
                },
                {
                    "product_id": MARLEY_ZION_ID,
                    "name": "Marley - Zion In-Ear Headphones - Midnight",
                    "brand": "Marley",
                    "model": "EM-FE023-MI",
                    "category_name": "耳机",
                    "matched_reasons": [
                        "符合入耳式/耳塞（原文：Earbud & In-Ear Headphones）",
                    ],
                    "relaxed_gaps": ["放宽了特性条件：资料未记载「主动降噪」证据"],
                },
                {
                    "product_id": "HP-P-0152",
                    "name": "Tumi T-Tech - Over-the-Ear Headphones - Black",
                    "brand": "Tumi T-Tech",
                    "model": "00060",
                    "category_name": "耳机",
                    "matched_reasons": [
                        "符合主动降噪（原文：active noise cancellation）",
                        "符合便携/轻巧设计（原文：carrying case included）",
                    ],
                    "relaxed_gaps": ["放宽了特性条件：资料未记载「入耳式/耳塞」证据"],
                },
            ],
        },
    }
    return ToolMessage(
        content="{}",
        artifact=artifact,
        tool_call_id=call_id,
        name="recommend_products",
    )


@pytest.mark.parametrize(
    "case_name,user_msg,assistant_reply",
    [
        (
            "r5-casual-12-verbatim",
            "千元内的主动降噪耳机，推荐几款呗",
            (
                "先说结论：2016年历史商品目录里没有找到完全满足全部条件的型号。\n\n"
                "1. Phiaton PS202NC — 入耳式/耳塞式，带主动降噪\n\n"
                "资料原文写明 Active Noise Cancelling technology（主动降噪），不是只靠耳塞堵音。\n"
                "未满足的条件：资料中没有记载「便携/轻巧设计」这一点。\n\n"
                "2. Marley Zion 入耳式 — 不建议优先考虑\n\n"
                "2016年历史参考价 99.99 美元（约 720 元），是入耳式、有线。\n"
                "未满足的条件：资料里没有主动降噪的记载，只能算普通入耳式，"
                "不符合你说的“光靠耳塞堵住不算”。\n\n"
                "3. Tumi T-Tech 头戴包耳式 — 有主动降噪，但佩戴方式不同\n\n"
                "资料写明 active noise cancellation（主动降噪），并附收纳盒。\n"
                "未满足的条件：它是头戴包耳式，不是入耳式/耳塞式。"
            ),
        ),
        (
            "r5-casual-13-verbatim",
            "千元内的主动降噪耳机，推荐几款呗",
            (
                "型号\t佩戴方式\t主动降噪\t2016 年历史参考价\n"
                "Phiaton PS202NC\t入耳式/耳塞式\t有（Active Noise Cancelling）\t约 641 元\n"
                "Tumi T-Tech 00060\t头戴包耳式\t有（active noise cancellation）\t约 900 元\n"
                "Marley Zion\t入耳式\t资料未记载主动降噪\t约 720 元\n\n"
                "几点说明：\n\n"
                "Phiaton PS202NC 是唯一同时满足主动降噪和预算内的入耳款。\n"
                "Marley Zion 只是普通入耳式，没有主动降噪的记载，"
                "按你的要求这不合适，列出来仅作对比。\n"
                "Tumi T-Tech 是头戴包耳式，有主动降噪，但佩戴方式不是入耳，所以被放宽了。"
            ),
        ),
        (
            "prose-no-anc-evidence",
            "千元内的主动降噪耳机，推荐几款呗",
            (
                "推荐 Phiaton PS202NC 和 Tumi T-Tech 00060（均明确支持主动降噪）。\n"
                "另外候选里的 Marley Zion 无主动降噪依据。"
            ),
        ),
        (
            "prose-lacks-anc-evidence",
            "千元内的主动降噪耳机，推荐几款呗",
            (
                "推荐 Phiaton PS202NC 和 Tumi T-Tech 00060。\n"
                "Marley Zion 缺少主动降噪依据。"
            ),
        ),
        (
            "prose-not-explicitly-labeled-anc",
            "千元内的主动降噪耳机，推荐几款呗",
            (
                "推荐 Phiaton PS202NC 和 Tumi T-Tech 00060。\n"
                "Marley Zion 未明确标注主动降噪。"
            ),
        ),
        (
            "prose-no-explicit-anc",
            "千元内的主动降噪耳机，推荐几款呗",
            (
                "推荐 Phiaton PS202NC 和 Tumi T-Tech 00060。\n"
                "Marley Zion 无明确主动降噪，仅作普通入耳式参考。"
            ),
        ),
        (
            "prose-non-anc-label",
            "千元内的主动降噪耳机，推荐几款呗",
            (
                "推荐 Phiaton PS202NC 和 Tumi T-Tech 00060。\n"
                "Marley Zion（非主动降噪）请留意区别。"
            ),
        ),
        (
            "prose-blank-line-before-missing-evidence",
            "千元内的主动降噪耳机，推荐几款呗",
            (
                "1. Phiaton PS202NC\n\n带主动降噪，约 641 元。\n\n"
                "2. Marley Zion\n\n2016年历史参考价约 720 元。\n"
                "未满足的条件：无主动降噪依据。\n\n"
                "3. Tumi T-Tech 00060\n\n带主动降噪，约 900 元。"
            ),
        ),
        (
            "user-excludes-non-anc-even-with-generic-prose",
            "通勤地铁吵死了，想换副耳机，一千块打住，得主动降噪哈，光靠耳塞堵住声音的不算。",
            "已根据您的需求为您列出目录里带主动降噪的相关耳机参考。",
        ),
    ],
)
def test_r5_turn_cards_strips_marley_zion_on_prose_disqualification_or_strict_anc(
    case_name: str,
    user_msg: str,
    assistant_reply: str,
):
    """复现 R5 casual-12/13 及各类“无主动降噪依据”标注，Marley Zion 绝不混入卡片。"""
    hid = f"h-r5-{case_name}"
    cid = f"c-r5-{case_name}"
    human = HumanMessage(content=user_msg, id=hid)
    ai_call = tool_call(
        "recommend_products",
        {"category": "耳机", "use_cases": ["主动降噪"], "max_budget_cny": 1000, "limit": 5},
        cid,
    )
    tool_msg = _make_relaxed_tool_msg_with_marley_zion(cid)
    ai_final = AIMessage(content=assistant_reply)

    cards = turn_cards([human, ai_call, tool_msg, ai_final], hid)
    assert len(cards) == 1
    ids = [p["id"] for p in cards[0]["products"]]
    assert MARLEY_ZION_ID not in ids
    assert ids == ["HP-P-0153", "HP-P-0152"]
    assert cards[0]["total_matches"] == 2


def test_r5_web_chat_e2e_commute_anc_returns_all_4_cards_without_marley_zion(tmp_path):
    """端到端验证 /api/chat 与刷新后的 /api/session 返回完整 4 款 ANC 卡片，0 Marley Zion 泄漏。"""
    settings = Settings(after_sales_db_path=tmp_path / "after_sales.sqlite3")
    utterance = "通勤地铁吵死了，想换副耳机，一千块打住，得主动降噪哈，光靠耳塞堵住声音的不算。"
    model = ScriptedChatModel(
        responses=[
            tool_call(
                "recommend_products",
                {
                    "category": "耳机",
                    "use_cases": ["主动降噪", "通勤", "入耳式"],
                    "max_budget_cny": 1000,
                    "query_text": utterance,
                    "limit": 5,
                },
                "web-r5-commute-1",
            ),
            AIMessage(
                content=(
                    "按您一千元以内、必须支持主动降噪的要求，在2016年历史目录中找到 4 款符合的耳机"
                    "（所列均为2016年历史参考价，当前售价和库存未知）：\n"
                    "1. Phiaton PS202NC（入耳式/耳塞式）— 89.00 USD（约 641 元）\n"
                    "2. Tumi T-Tech 00060（头戴包耳式）— 124.99 USD（约 900 元）\n"
                    "3. Spracht Konf-X-Buds ANC-3010（入耳式）— 79.99 USD（约 576 元）\n"
                    "4. Samson RTE X SARTEX（头戴包耳式）— 99.99 USD（约 720 元）"
                )
            ),
        ]
    )
    graph = create_order_agent(settings, model=model)
    accounts = AccountStore(tmp_path / "accounts.sqlite3")
    initialize(
        accounts,
        {"DEMO-U-004": {"order_count": 1, "example_order_ids": []}},
        tmp_path / "credentials.json",
        True,
    )
    accounts.reset("demo_demo-u-004", "test-password")
    app = create_web_app(settings, graph=graph, log_dir=tmp_path / "logs", accounts=accounts)

    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.headers["X-CSRF-Token"] = client.get("/api/session").json()["csrf_token"]
        assert (
            client.post(
                "/api/login",
                json={"username": "demo_demo-u-004", "password": "test-password"},
            ).status_code
            == 200
        )
        client.headers["X-CSRF-Token"] = client.get("/api/session").json()["csrf_token"]

        resp = client.post("/api/chat", json={"message": utterance})
        assert resp.status_code == 200
        payload = resp.json()
        assert len(payload["cards"]) == 1
        card = payload["cards"][0]
        assert card["total_matches"] == 4
        ids = {p["id"] for p in card["products"]}
        assert ids == EXPECTED_ANC_UNDER_1000_IDS
        assert MARLEY_ZION_ID not in ids

        session_msgs = client.get("/api/session").json()["messages"]
        assert session_msgs[-1]["cards"] == payload["cards"]


def test_r5_turn_cards_anc_filter_does_not_drop_parallel_mouse_card(
    presales_tool: PresalesRecommendTool,
):
    """同轮并行推荐主动降噪耳机与无线鼠标时，ANC 强排除兜底绝不误伤鼠标卡片。"""
    lc_tool = presales_tool.as_langchain_tool()
    user_msg = (
        "通勤地铁想买耳机，一千块打住得主动降噪，"
        "光靠耳塞堵住声音的不算，顺便推荐款罗技无线鼠标"
    )
    hid = "h-r5-par-anc-mouse"
    human = HumanMessage(content=user_msg, id=hid)
    c_hp = tool_call(
        "recommend_products",
        {"category": "耳机", "use_cases": ["主动降噪"], "max_budget_cny": 1000, "limit": 5},
        "r5-par-hp",
    )
    c_ms = tool_call(
        "recommend_products",
        {"category": "鼠标", "brand": "罗技", "connection": "无线", "limit": 2},
        "r5-par-ms",
    )
    ai_batch = AIMessage(content="", tool_calls=[c_hp.tool_calls[0], c_ms.tool_calls[0]])
    t_hp = _make_relaxed_tool_msg_with_marley_zion("r5-par-hp")
    t_ms = lc_tool.invoke(
        {
            "name": "recommend_products",
            "args": {"category": "鼠标", "brand": "罗技", "connection": "无线", "limit": 2},
            "id": "r5-par-ms",
            "type": "tool_call",
        }
    )
    cards = turn_cards(
        [human, ai_batch, t_hp, t_ms, AIMessage(content="已分别筛出主动降噪耳机与罗技无线鼠标。")],
        hid,
    )
    assert len(cards) == 2
    hp_ids = [p["id"] for p in cards[0]["products"]]
    assert MARLEY_ZION_ID not in hp_ids
    assert hp_ids == ["HP-P-0153", "HP-P-0152"]
    assert all(p["category_name"] == "鼠标" for p in cards[1]["products"])
    assert len(cards[1]["products"]) == 2

