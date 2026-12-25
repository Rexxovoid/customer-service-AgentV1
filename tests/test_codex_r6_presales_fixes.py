"""Codex R6 浏览器复测回归测试：任选戴法/上班通勤纠偏、预算下调零泄漏、否定戴法与追问4款稳定。

全部使用口语化中文业务问句与离线本地目录夹具，覆盖：
1. 任选/不限佩戴与连接偏好（“头戴入耳都行”“头戴或入耳都可以”“戴法不限”“不是说非要入耳哈，
   头戴的也可以”“有线无线都行”等）绝不误合并为互斥 AND 交集，且模型误填冲突 use_cases 时自动纠偏；
2. 通勤背景“上班地铁嗡嗡的”绝不注入未要求的“办公/人体工学”硬过滤，同时保留“人体工学鼠标”
   “办公人体工学鼠标”“我要头戴式主动降噪”“我要入耳式主动降噪”等正向对照；
3. “一千封顶”“1k以内”“八百以内哈”“得是真主动降噪”“不要光隔音的”均准确解析；
4. 预算下调第二轮（“改一下，八百以内哈，降噪还得有”）严格命中 3 款真 ANC 耳机（HP-P-0153、
   HP-P-0111、HP-P-0069），零放宽、零 Samsung Level U Wireless（HP-P-0094 / 60-5923-05-XP）泄漏；
5. `web_routes/shop.py` `turn_cards` 跨轮继承会话主动降噪强约束、修复 `⚠️` 详情行截断、
   强化正文缺少主动降噪依据/仅隔音排除、且不误杀“已排除头戴式型号，目录中共有 2 款…”正向引出标题；
6. 否定佩戴方式（“不要头戴的了，塞耳朵里的有吗”）仅排入 excluded_features 而绝不泄漏进正向约束，
   且“不限定戴法”/“不是说非要入耳哈，头戴的也可以”追问在默认 limit=3 下亦稳定返回全部 4 款真 ANC。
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
EXPECTED_ANC_UNDER_800_IDS = {"HP-P-0153", "HP-P-0111", "HP-P-0069"}
EXPECTED_IN_EAR_ANC_UNDER_1000_IDS = {"HP-P-0153", "HP-P-0111"}
EXPECTED_OVER_EAR_ANC_UNDER_1000_IDS = {"HP-P-0152", "HP-P-0069"}
SAMSUNG_LEVEL_U_ID = "HP-P-0094"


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
# 1. Bug 1 & Bug 2：任选戴法 + 上班通勤背景 + 口语预算/真主动降噪，严格命中同一批 4 款
# =============================================================================


@pytest.mark.parametrize(
    "utterance,expect_exclude_non_anc",
    [
        ("上班地铁嗡嗡的，想整副耳机，一千封顶，得是真主动降噪，头戴入耳都行", True),
        ("上班地铁嗡嗡的，想整副耳机，一千封顶，得是真主动降噪，戴法不限。", True),
        ("帮我挑耳机，主动降噪，1000块以内，头戴入耳都行。", False),
        ("帮我挑耳机，主动降噪，1000块以内，入耳头戴都行。", False),
        ("帮我挑耳机，主动降噪，1000块以内，头戴或入耳都可以。", False),
        ("帮我挑耳机，主动降噪，1000块以内，头戴/入耳都行。", False),
        ("帮我挑耳机，主动降噪，1000块以内，头戴或者入耳也行。", False),
        ("帮我挑耳机，主动降噪，1000块以内，头戴或入耳也可以。", False),
        ("帮我挑耳机，主动降噪，1000块以内，佩戴方式不限。", False),
        ("帮我挑耳机，主动降噪，1000块以内，不限定戴法。", False),
        ("上下班挤地铁用的耳机，1k以内，得有ANC，别的没啥要求，给瞅瞅呗", True),
        ("耳机，地铁上用。预算一千吧，主冻降噪那种，打错了，是主动降噪，推荐下呗。", False),
    ],
)
def test_r6_either_or_wear_and_commute_work_phrasings_match_all_4_verified_anc_models(
    recommender: ProductRecommender,
    presales_tool: PresalesRecommendTool,
    utterance: str,
    expect_exclude_non_anc: bool,
):
    """R6 全量口语变体：无论默认 limit=3 或 limit=5，均严格返回同一批 4 款真 ANC。"""
    assert query_requires_active_noise_cancelling(utterance) is True
    assert query_excludes_non_anc(utterance) is expect_exclude_non_anc

    for limit in (3, 5):
        query = PresalesRecommendQuery(query_text=utterance, limit=limit)
        parsed = parse_presales_constraints(query, known_brands=recommender._known_brands)
        assert parsed.category == "headphones"
        assert parsed.features == ("active_noise_cancelling",)
        assert "office_ergonomic" not in parsed.features
        assert "over_ear" not in parsed.features
        assert "in_ear" not in parsed.features
        assert parsed.excluded_features == ()
        assert parsed.exclude_non_anc is expect_exclude_non_anc
        assert parsed.max_budget_usd == pytest.approx(round(1000 / CNY_TO_USD_REFERENCE_RATE, 2))

        result = recommender.recommend(query)
        assert result.action == "recommend"
        assert result.total_strict_matches == 4
        ids = {c.product_id for c in result.candidates}
        assert ids == EXPECTED_ANC_UNDER_1000_IDS
        assert SAMSUNG_LEVEL_U_ID not in ids
        assert result.applied_constraints["features"] == ["active_noise_cancelling"]
        assert "extra_requirements" not in result.applied_constraints

        tool_res = presales_tool.execute(query)
        assert tool_res.ok is True
        assert tool_res.data["action"] == "recommend"
        assert tool_res.data["total_strict_matches"] == 4
        assert {c["product_id"] for c in tool_res.data["candidates"]} == EXPECTED_ANC_UNDER_1000_IDS


@pytest.mark.parametrize(
    "llm_use_cases,query_text",
    [
        (
            ["主动降噪", "头戴式", "入耳式"],
            "帮我挑耳机，主动降噪，1000块以内，头戴入耳都行。",
        ),
        (
            ["主动降噪", "办公", "人体工学", "头戴式", "入耳式"],
            "上班地铁嗡嗡的，想整副耳机，一千封顶，得是真主动降噪，头戴入耳都行",
        ),
        (
            ["主动降噪", "上班", "办公/人体工学", "戴法不限"],
            "上班地铁嗡嗡的，想整副耳机，一千封顶，得是真主动降噪，戴法不限。",
        ),
        (
            ["主动降噪", "头戴入耳都行", "上班地铁"],
            "上班地铁嗡嗡的，想整副耳机，一千封顶，得是真主动降噪，头戴入耳都行",
        ),
        (
            ["主动降噪", "over_ear", "in_ear"],
            None,
        ),
        (
            ["主动降噪", "头戴", "入耳"],
            "不是说非要入耳哈，头戴的也可以。不要光隔音的。",
        ),
    ],
)
def test_r6_tool_sanitizes_llm_hallucinated_either_or_wear_and_office_use_cases(
    presales_tool: PresalesRecommendTool,
    llm_use_cases: list[str],
    query_text: str | None,
):
    """即使模型误把头戴+入耳或办公/人体工学填入 use_cases，工具与引擎均纠偏并严格命中 4 款。"""
    lc_tool = presales_tool.as_langchain_tool()
    msg = lc_tool.invoke(
        {
            "name": "recommend_products",
            "args": {
                "category": "耳机",
                "use_cases": llm_use_cases,
                "max_budget_cny": 1000,
                "query_text": query_text,
            },
            "id": "call-r6-sanitize",
            "type": "tool_call",
        }
    )
    assert msg.artifact["ok"] is True
    data = msg.artifact["data"]
    assert data["action"] == "recommend"
    assert data["total_strict_matches"] == 4
    assert data["applied_constraints"]["features"] == ["active_noise_cancelling"]
    assert "extra_requirements" not in data["applied_constraints"]
    assert {c["product_id"] for c in data["candidates"]} == EXPECTED_ANC_UNDER_1000_IDS


@pytest.mark.parametrize(
    "utterance",
    [
        "帮我挑个耳机，预算一千以内，主动降噪，有线无线都行",
        "想买副主动降噪耳机，1000块以内，有线或蓝牙都可以",
        "一千元以内主动降噪耳机，连接方式不限",
    ],
)
def test_r6_either_or_connection_styles_never_and_intersect(
    recommender: ProductRecommender,
    utterance: str,
):
    """互斥连接方式任选（有线无线都行/有线或蓝牙都可以/连接方式不限）绝不误合并为 AND。"""
    parsed = parse_presales_constraints(
        PresalesRecommendQuery(query_text=utterance, limit=5),
        known_brands=recommender._known_brands,
    )
    assert parsed.connections == ()
    assert parsed.excluded_connections == ()
    assert parsed.features == ("active_noise_cancelling",)

    result = recommender.recommend(PresalesRecommendQuery(query_text=utterance, limit=5))
    assert result.action == "recommend"
    assert result.total_strict_matches == 4
    assert {c.product_id for c in result.candidates} == EXPECTED_ANC_UNDER_1000_IDS


def test_r6_positive_controls_ergonomic_mouse_and_explicit_wear_styles_still_work(
    recommender: ProductRecommender,
):
    """正向对照：明确要人体工学鼠标、办公人体工学鼠标、头戴式/入耳式主动降噪均严格生效。"""
    # 1) 人体工学鼠标 & 办公人体工学鼠标
    for utterance in ("人体工学鼠标", "办公人体工学鼠标", "想买个适合办公的人体工学无线鼠标"):
        res = recommender.recommend(PresalesRecommendQuery(query_text=utterance, limit=5))
        assert res.action == "recommend"
        assert res.applied_constraints["category"] == "mice"
        assert "office_ergonomic" in res.applied_constraints["features"]
        assert res.candidates
        for item in res.candidates:
            indexed = recommender.get_indexed(item.product_id)
            assert indexed is not None and "office_ergonomic" in indexed.features

    # 2) 我要头戴式主动降噪（裸句与千元内）
    over_ear_bare = recommender.recommend(
        PresalesRecommendQuery(query_text="我要头戴式主动降噪", limit=5)
    )
    assert over_ear_bare.action == "recommend"
    assert set(over_ear_bare.applied_constraints["features"]) == {
        "active_noise_cancelling",
        "over_ear",
    }
    assert all(c.form_factor == "over_ear" for c in over_ear_bare.candidates)

    over_ear_1k = recommender.recommend(
        PresalesRecommendQuery(query_text="我要头戴式主动降噪耳机，一千封顶", limit=5)
    )
    assert over_ear_1k.action == "recommend"
    assert over_ear_1k.total_strict_matches == 2
    assert {c.product_id for c in over_ear_1k.candidates} == EXPECTED_OVER_EAR_ANC_UNDER_1000_IDS

    # 3) 我要入耳式主动降噪（裸句与千元内）
    in_ear_bare = recommender.recommend(
        PresalesRecommendQuery(query_text="我要入耳式主动降噪", limit=5)
    )
    assert in_ear_bare.action == "recommend"
    assert set(in_ear_bare.applied_constraints["features"]) == {
        "active_noise_cancelling",
        "in_ear",
    }
    assert all(c.form_factor in {"in_ear", "earbud"} for c in in_ear_bare.candidates)

    in_ear_1k = recommender.recommend(
        PresalesRecommendQuery(query_text="我要入耳式主动降噪耳机，一千封顶", limit=5)
    )
    assert in_ear_1k.action == "recommend"
    assert in_ear_1k.total_strict_matches == 2
    assert {c.product_id for c in in_ear_1k.candidates} == EXPECTED_IN_EAR_ANC_UNDER_1000_IDS

    # 4) 显式 limit=2 仍严格受尊重
    limited = recommender.recommend(
        PresalesRecommendQuery(
            query_text="帮我挑耳机，主动降噪，1000块以内，头戴入耳都行。", limit=2
        )
    )
    assert limited.action == "recommend"
    assert limited.total_strict_matches == 4
    assert len(limited.candidates) == 2


# =============================================================================
# 2. Bug 3：第二轮预算下调至 800 元严格命中 3 款 ANC + shop.py 卡片零泄漏
# =============================================================================


def test_r6_turn2_budget_revision_to_800_cny_matches_3_true_anc_without_samsung_level_u(
    recommender: ProductRecommender,
    presales_tool: PresalesRecommendTool,
):
    """改预算至八百以内且保留主动降噪：严格命中 3 款真 ANC，绝不放宽或混入 Samsung。"""
    # 1) 预算改口文本解析优先取最新下调上限 800（即便前文带“一千块”）
    for text in (
        "我刚说一千对吧？改一下，八百以内哈，降噪还得有。",
        "我刚说一千块对吧？改一下，八百以内哈，降噪还得有。",
    ):
        parsed = parse_presales_constraints(
            PresalesRecommendQuery(category="耳机", use_cases=["主动降噪"], query_text=text),
            known_brands=recommender._known_brands,
        )
        assert parsed.max_budget_usd == pytest.approx(round(800 / CNY_TO_USD_REFERENCE_RATE, 2))
        assert parsed.features == ("active_noise_cancelling",)

    # 2) 即使 LLM 在第二轮仍错误沿用第一轮的 办公/头戴/入耳，仍严格返回 3 款真 ANC
    lc_tool = presales_tool.as_langchain_tool()
    msg = lc_tool.invoke(
        {
            "name": "recommend_products",
            "args": {
                "category": "耳机",
                "use_cases": ["主动降噪", "办公", "头戴式", "入耳式"],
                "max_budget_cny": 800,
                "query_text": "我刚说一千对吧？改一下，八百以内哈，降噪还得有。",
                "limit": 5,
            },
            "id": "call-r6-cut-800",
            "type": "tool_call",
        }
    )
    data = msg.artifact["data"]
    assert data["action"] == "recommend"
    assert data["total_strict_matches"] == 3
    ids = {c["product_id"] for c in data["candidates"]}
    assert ids == EXPECTED_ANC_UNDER_800_IDS
    assert SAMSUNG_LEVEL_U_ID not in ids
    assert "HP-P-0152" not in ids  # Tumi 00060 约 900 元，超出 800 预算


def _make_relaxed_800_tool_msg_with_samsung_level_u(call_id: str) -> ToolMessage:
    """构造复现 R6 slang-4/buy2 与 repeat-9/buy2 的放宽产物（含 Samsung Level U Wireless）。"""
    artifact = {
        "ok": True,
        "data": {
            "action": "no_match_relaxed",
            "total_strict_matches": 0,
            "applied_constraints": {
                "category": "headphones",
                "category_name": "耳机",
                "features": ["active_noise_cancelling", "office_ergonomic", "in_ear", "over_ear"],
                "max_budget_usd": 111.11,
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
                    "relaxed_gaps": ["放宽了特性条件：资料未记载「办公/人体工学设计」证据"],
                },
                {
                    "product_id": "HP-P-0111",
                    "name": "Spracht - Konf-X-Buds In-Ear Headphones - Black",
                    "brand": "Spracht",
                    "model": "ANC-3010",
                    "category_name": "耳机",
                    "matched_reasons": [
                        "符合主动降噪（原文：Active noise-canceling technology）",
                        "符合入耳式/耳塞（原文：Earbud & In-Ear Headphones）",
                    ],
                    "relaxed_gaps": ["放宽了特性条件：资料未记载「办公/人体工学设计」证据"],
                },
                {
                    "product_id": SAMSUNG_LEVEL_U_ID,
                    "name": "Samsung - Level U Wireless Headphones - Black Sapphire",
                    "brand": "Samsung",
                    "model": "60-5923-05-XP",
                    "category_name": "耳机",
                    "matched_reasons": [
                        "符合入耳式/耳塞（原文：Earbud & In-Ear Headphones）",
                        "符合办公/人体工学设计（原文：ergonomic design）",
                    ],
                    "relaxed_gaps": ["放宽了特性条件：资料未记载「主动降噪」证据"],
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
    "case_name,turn1_user,turn2_user,assistant_reply",
    [
        (
            "slang-4-buy2-verbatim",
            "上班地铁嗡嗡的，想整副耳机，一千封顶，得是真主动降噪，头戴入耳都行",
            "我刚说一千对吧？改一下，八百以内哈，降噪还得有。",
            (
                "Phiaton PS202NC（入耳式）：有 Active Noise Cancelling 主动降噪。"
                "2016 年历史参考价约 641 元。\n"
                "Spracht Konf-X-Buds ANC-3010（入耳式）：有主动降噪，3 颗 MEMS 麦克风。"
                "参考价约 576 元。\n"
                "Samsung Level U Wireless（入耳式，无线）：资料只写了隔音（Sound isolating）"
                "和人体工学设计，没有主动降噪的记载，这点跟你“降噪还得有”的要求对不上，"
                "只能算凑数候选。参考价约 504 元。"
            ),
        ),
        (
            "repeat-9-buy2-verbatim-warning-line",
            "上班地铁嗡嗡的，想整副耳机，一千封顶，得是真主动降噪，头戴入耳都行",
            "我刚说一千对吧？改一下，八百以内哈，降噪还得有。",
            (
                "Phiaton PS202NC（入耳式）— 约 641 元\n"
                "明确写了 Active Noise Cancelling 主动降噪。\n"
                "Spracht Konf-X-Buds ANC-3010（入耳式）— 约 576 元\n"
                "明确写了主动降噪技术。\n"
                "Samsung Level U（入耳式，无线）— 约 504 元\n"
                "⚠️ 资料里只写了 Sound isolating 隔音和人体工学设计，没有主动降噪的记载，"
                "如果你的降噪要求是必须的，这款就不太符合。\n\n"
                "提醒一下：以上都是 2016 年历史参考价。"
            ),
        ),
        (
            "multi-turn-generic-prose-inherits-strict-anc",
            "上班地铁嗡嗡的，想整副耳机，一千封顶，得是真主动降噪，头戴入耳都行",
            "我刚说一千对吧？改一下，八百以内哈，降噪还得有。",
            "已按 800 元以内预算为您重新筛出参考耳机。",
        ),
        (
            "turn1-soft-anc-plus-turn2-keep-nc-escalates",
            "帮我挑耳机，主动降噪，1000块以内，头戴入耳都行。",
            "我刚说一千对吧？改一下，八百以内哈，降噪还得有。",
            (
                "Phiaton PS202NC（入耳式）— 约 641 元，带主动降噪。\n"
                "Spracht Konf-X-Buds ANC-3010（入耳式）— 约 576 元，带主动降噪。\n"
                "Samsung Level U（入耳式）— 约 504 元，资料未记载主动降噪。"
            ),
        ),
        (
            "single-turn-relaxed-lacks-anc-record-bullet",
            None,
            "800块以内的降噪耳机看看",
            (
                "- Phiaton PS202NC：支持主动降噪，约 641 元\n"
                "- Spracht Konf-X-Buds ANC-3010：支持主动降噪，约 576 元\n"
                "- Samsung Level U Wireless（60-5923-05-XP）\n"
                "  - 价格：约 504 元\n"
                "  - 说明：缺少主动降噪记载，仅有隔音"
            ),
        ),
        (
            "single-turn-relaxed-markdown-table-passive-only",
            None,
            "800块以内的降噪耳机看看",
            (
                "| 型号 | 降噪情况 | 参考价 |\n"
                "| --- | --- | --- |\n"
                "| Phiaton PS202NC | 主动降噪 | 约 641 元 |\n"
                "| Spracht ANC-3010 | 主动降噪 | 约 576 元 |\n"
                "| Samsung Level U | 只有隔音（被动隔音） | 约 504 元 |"
            ),
        ),
        (
            "single-turn-relaxed-no-anc-evidence-phrase",
            None,
            "800块以内的降噪耳机看看",
            (
                "Phiaton PS202NC（有主动降噪，约 641 元）。\n"
                "Spracht Konf-X-Buds ANC-3010（有主动降噪，约 576 元）。\n"
                "Samsung Level U Wireless：无主动降噪依据，约 504 元。"
            ),
        ),
        (
            "single-turn-relaxed-passive-only-qualified",
            None,
            "800块以内的降噪耳机看看",
            (
                "Phiaton PS202NC（具备主动降噪（非被动隔音），约 641 元）。\n"
                "Spracht Konf-X-Buds ANC-3010（具备主动降噪（区别于被动隔音），约 576 元）。\n"
                "Samsung Level U Wireless：资料只写了被动隔音，"
                "属于被动隔音（非主动降噪），约 504 元。"
            ),
        ),
    ],
)
def test_r6_turn_cards_strips_samsung_level_u_across_multiturn_and_prose_layouts(
    case_name: str,
    turn1_user: str | None,
    turn2_user: str,
    assistant_reply: str,
):
    """复现 R6 slang-4/repeat-9 及跨轮/多行/⚠️/表格场景：Samsung Level U 绝不泄漏进卡片。"""
    messages: list = []
    if turn1_user is not None:
        messages.extend(
            [
                HumanMessage(content=turn1_user, id=f"h1-{case_name}"),
                AIMessage(content="为您找到 4 款千元以内带主动降噪的耳机。"),
            ]
        )
    hid = f"h2-{case_name}"
    cid = f"c2-{case_name}"
    messages.extend(
        [
            HumanMessage(content=turn2_user, id=hid),
            tool_call(
                "recommend_products",
                {"category": "耳机", "use_cases": ["主动降噪"], "max_budget_cny": 800, "limit": 5},
                cid,
            ),
            _make_relaxed_800_tool_msg_with_samsung_level_u(cid),
            AIMessage(content=assistant_reply),
        ]
    )
    cards = turn_cards(messages, hid)
    assert len(cards) == 1
    ids = [p["id"] for p in cards[0]["products"]]
    assert SAMSUNG_LEVEL_U_ID not in ids
    assert ids == ["HP-P-0153", "HP-P-0111"]
    assert cards[0]["total_matches"] == 2


def test_r6_turn_cards_controls_for_positive_exclusion_header_negated_passive_and_anc_cancel(
    presales_tool: PresalesRecommendTool,
):
    """零误杀校验：正向引出标题、并非只有被动隔音、次轮取消ANC、次轮切鼠标均不被误杀。"""
    lc_tool = presales_tool.as_langchain_tool()

    # 1) #160 正向引出标题（“已排除头戴式型号，目录中共有 2 款入耳式主动降噪耳机：”）绝不误杀第 1 款
    in_ear_tool = lc_tool.invoke(
        {
            "name": "recommend_products",
            "args": {
                "category": "耳机",
                "use_cases": ["主动降噪", "入耳式"],
                "max_budget_cny": 1000,
                "query_text": "不要头戴的了，塞耳朵里的有吗？预算和降噪别变啊。",
                "limit": 5,
            },
            "id": "call-in-ear-header",
            "type": "tool_call",
        }
    )
    cards_hdr = turn_cards(
        [
            HumanMessage(content="不要头戴的了，塞耳朵里的有吗？预算和降噪别变啊。", id="h-hdr-1"),
            tool_call("recommend_products", {"category": "耳机"}, "call-in-ear-header"),
            in_ear_tool,
            AIMessage(
                content=(
                    "已排除头戴式型号，目录中共有 2 款入耳式主动降噪耳机：\n"
                    "1. Phiaton PS202NC（入耳式，并非只有被动隔音，支持主动降噪）— 约 641 元\n"
                    "2. Spracht Konf-X-Buds ANC-3010（入耳式，支持主动降噪，不是被动隔音）"
                    "— 约 576 元"
                )
            ),
        ],
        "h-hdr-1",
    )
    assert len(cards_hdr) == 1
    assert [p["id"] for p in cards_hdr[0]["products"]] == ["HP-P-0153", "HP-P-0111"]

    # 2) 真正的纯排除小标题仍照常剥离被排除商品
    cards_pure_excl = turn_cards(
        [
            HumanMessage(content="800以内的主动降噪耳机", id="h-excl-hdr"),
            tool_call("recommend_products", {"category": "耳机"}, "call-excl-hdr"),
            _make_relaxed_800_tool_msg_with_samsung_level_u("call-excl-hdr"),
            AIMessage(
                content=(
                    "符合要求的有：\n"
                    "1. Phiaton PS202NC\n"
                    "2. Spracht Konf-X-Buds ANC-3010\n\n"
                    "以下款式不符合主动降噪条件，已排除：\n"
                    "- Samsung Level U Wireless"
                )
            ),
        ],
        "h-excl-hdr",
    )
    assert len(cards_pure_excl) == 1
    assert [p["id"] for p in cards_pure_excl[0]["products"]] == ["HP-P-0153", "HP-P-0111"]

    # 3) 次轮明确放宽/取消主动降噪（“被动隔音也行”）不继承首轮非ANC强排除
    cards_cancel = turn_cards(
        [
            HumanMessage(
                content="上班地铁嗡嗡的，想整副耳机，一千封顶，得是真主动降噪，头戴入耳都行",
                id="h-cancel-1",
            ),
            AIMessage(content="为您找到 4 款主动降噪耳机。"),
            HumanMessage(content="算了，不一定要主动降噪，被动隔音也行，800以内", id="h-cancel-2"),
            tool_call("recommend_products", {"category": "耳机"}, "call-cancel-2"),
            _make_relaxed_800_tool_msg_with_samsung_level_u("call-cancel-2"),
            AIMessage(content="已为您放宽筛选，提供 3 款 800 元以内的参考耳机。"),
        ],
        "h-cancel-2",
    )
    assert len(cards_cancel) == 1
    assert SAMSUNG_LEVEL_U_ID in [p["id"] for p in cards_cancel[0]["products"]]

    # 4) 首轮主动降噪耳机后，次轮转而挑选鼠标，绝不误伤鼠标卡片
    ms_tool = lc_tool.invoke(
        {
            "name": "recommend_products",
            "args": {"category": "鼠标", "brand": "罗技", "connection": "无线", "limit": 2},
            "id": "call-ms-t2",
            "type": "tool_call",
        }
    )
    cards_ms = turn_cards(
        [
            HumanMessage(
                content="上班地铁嗡嗡的，想整副耳机，一千封顶，得是真主动降噪，头戴入耳都行",
                id="h-ms-1",
            ),
            AIMessage(content="为您找到 4 款主动降噪耳机。"),
            HumanMessage(content="对了，顺便给我推荐款罗技无线鼠标", id="h-ms-2"),
            tool_call("recommend_products", {"category": "鼠标"}, "call-ms-t2"),
            ms_tool,
            AIMessage(content="已为您挑出两款罗技无线鼠标。"),
        ],
        "h-ms-2",
    )
    assert len(cards_ms) == 1
    assert len(cards_ms[0]["products"]) == 2
    assert all(p["category_name"] == "鼠标" for p in cards_ms[0]["products"])

    # 5) Gate 1A 零误杀：有效 ANC 卡片含“非被动隔音/区别于被动隔音/而非单纯被动隔音/不是靠被动隔音”
    #    以及未要求主动降噪时的“具备被动隔音设计”均必须保留；中文数词正向引出标题亦保留首款
    cards_anc_phrase_safe = turn_cards(
        [
            HumanMessage(content="帮我挑耳机，主动降噪，1000块以内，不要头戴", id="h-anc-safe"),
            tool_call("recommend_products", {"category": "耳机"}, "call-in-ear-header"),
            in_ear_tool,
            AIMessage(
                content=(
                    "已排除头戴式，目前有 2 款入耳式主动降噪耳机：\n"
                    "1. Phiaton PS202NC：具备主动降噪（非被动隔音），而非单纯被动隔音，约641元。\n"
                    "2. Spracht Konf-X-Buds ANC-3010：具备主动降噪（区别于被动隔音），"
                    "不是靠被动隔音，约576元。"
                )
            ),
        ],
        "h-anc-safe",
    )
    assert len(cards_anc_phrase_safe) == 1
    assert [p["id"] for p in cards_anc_phrase_safe[0]["products"]] == ["HP-P-0153", "HP-P-0111"]

    cards_cn_num_hdr = turn_cards(
        [
            HumanMessage(content="不要头戴的了，塞耳朵里的有吗", id="h-cn-hdr"),
            tool_call("recommend_products", {"category": "耳机"}, "call-in-ear-header"),
            in_ear_tool,
            AIMessage(
                content=(
                    "已排除头戴式，以下两款入耳式耳机：\n"
                    "1. Phiaton PS202NC — 约 641 元\n"
                    "2. Spracht Konf-X-Buds ANC-3010 — 约 576 元"
                )
            ),
        ],
        "h-cn-hdr",
    )
    assert len(cards_cn_num_hdr) == 1
    assert [p["id"] for p in cards_cn_num_hdr[0]["products"]] == ["HP-P-0153", "HP-P-0111"]

    cards_passive_ok = turn_cards(
        [
            HumanMessage(content="600块以内的无线入耳耳机推荐一款", id="h-passive-ok"),
            tool_call("recommend_products", {"category": "耳机"}, "call-passive-ok"),
            _make_relaxed_800_tool_msg_with_samsung_level_u("call-passive-ok"),
            AIMessage(
                content=(
                    "Phiaton PS202NC（有线，约 641 元）。\n"
                    "Spracht Konf-X-Buds ANC-3010（约 576 元）。\n"
                    "Samsung Level U Wireless：无线入耳式，具备被动隔音设计，约 504 元。"
                )
            ),
        ],
        "h-passive-ok",
    )
    assert len(cards_passive_ok) == 1
    assert SAMSUNG_LEVEL_U_ID in [p["id"] for p in cards_passive_ok[0]["products"]]


# =============================================================================
# 3. Bug 4：否定佩戴方式（不要头戴+塞耳朵里）与追问不限定戴法 4->4 稳定不掉款
# =============================================================================


@pytest.mark.parametrize(
    "llm_use_cases",
    [
        ["主动降噪"],
        ["主动降噪", "入耳式"],
        ["主动降噪", "头戴式", "入耳式"],
        ["主动降噪", "头戴式"],
    ],
)
def test_r6_negated_over_ear_with_colloquial_in_ear_never_leaks_over_ear_positively(
    recommender: ProductRecommender,
    presales_tool: PresalesRecommendTool,
    llm_use_cases: list[str],
):
    """复现 slang-2/5 buy2：“不要头戴的了，塞耳朵里的有吗”只排除头戴、正向筛入耳，严格命中 2 款。"""
    utterance = "不要头戴的了，塞耳朵里的有吗？预算和降噪别变啊。"
    query = PresalesRecommendQuery(
        category="耳机",
        use_cases=llm_use_cases,
        max_budget_cny=1000,
        query_text=utterance,
        limit=5,
    )
    parsed = parse_presales_constraints(query, known_brands=recommender._known_brands)
    assert set(parsed.features) == {"active_noise_cancelling", "in_ear"}
    assert "over_ear" not in parsed.features
    assert parsed.excluded_features == ("over_ear",)

    res = presales_tool.execute(query)
    assert res.ok is True
    data = res.data
    assert data["action"] == "recommend"
    assert data["total_strict_matches"] == 2
    assert set(data["applied_constraints"]["features"]) == {"active_noise_cancelling", "in_ear"}
    assert "over_ear" not in data["applied_constraints"]["features"]
    assert data["applied_constraints"]["excluded_features"] == ["over_ear"]
    assert {c["product_id"] for c in data["candidates"]} == EXPECTED_IN_EAR_ANC_UNDER_1000_IDS
    for cand in data["candidates"]:
        assert cand["form_factor"] in {"in_ear", "earbud"}


def test_r6_negated_over_ear_hard_exclusion_and_passive_earplug_non_interference(
    recommender: ProductRecommender,
):
    """单独“不要头戴的”即使放宽也不返回头戴款；“光塞耳朵的不算”不误触发入耳式过滤或排除。"""
    # 1) 单独否定头戴 + 极低预算进入放宽兜底 -> 绝不返回任何 over_ear 款式
    relaxed_no_over_ear = recommender.recommend(
        PresalesRecommendQuery(
            category="耳机",
            use_cases=["主动降噪"],
            max_budget_cny=100,
            query_text="不要头戴的了，一百块以内主动降噪耳机",
            limit=5,
        )
    )
    assert relaxed_no_over_ear.action == "no_match_relaxed"
    assert relaxed_no_over_ear.candidates
    assert "over_ear" not in relaxed_no_over_ear.applied_constraints.get("features", [])
    assert relaxed_no_over_ear.applied_constraints["excluded_features"] == ["over_ear"]
    for item in relaxed_no_over_ear.candidates:
        assert item.form_factor != "over_ear"

    # 2) “光塞耳朵的不算”仍按被动隔音否定剥离，既不强制入耳，也不排除入耳
    passive_plug = recommender.recommend(
        PresalesRecommendQuery(
            query_text="地铁通勤用，预算一千，光塞耳朵的不算，要主动降噪耳机",
            limit=5,
        )
    )
    assert passive_plug.action == "recommend"
    assert passive_plug.total_strict_matches == 4
    assert passive_plug.applied_constraints["features"] == ["active_noise_cancelling"]
    assert "excluded_features" not in passive_plug.applied_constraints
    assert {c.product_id for c in passive_plug.candidates} == EXPECTED_ANC_UNDER_1000_IDS


@pytest.mark.parametrize(
    "followup_text,llm_use_cases",
    [
        ("不是说非要入耳哈，头戴的也可以。不要光隔音的。", ["主动降噪"]),
        ("不是说非要入耳哈，头戴的也可以。不要光隔音的。", ["主动降噪", "入耳式", "头戴式"]),
        ("不限定戴法", ["主动降噪"]),
        ("戴法不限，预算一千以内，主动降噪", ["主动降噪"]),
        (None, ["主动降噪"]),
    ],
)
def test_r6_followup_open_wear_keeps_all_4_anc_models_even_with_default_limit(
    presales_tool: PresalesRecommendTool,
    followup_text: str | None,
    llm_use_cases: list[str],
):
    """复现 slang-3/6 buy2：追问放宽戴法（即便未传 limit=5）仍稳定返回全部 4 款真 ANC。"""
    lc_tool = presales_tool.as_langchain_tool()
    msg = lc_tool.invoke(
        {
            "name": "recommend_products",
            "args": {
                "category": "耳机",
                "use_cases": llm_use_cases,
                "max_budget_cny": 1000,
                "query_text": followup_text,
            },
            "id": "call-r6-followup-4",
            "type": "tool_call",
        }
    )
    assert msg.artifact["ok"] is True
    data = msg.artifact["data"]
    assert data["action"] == "recommend"
    assert data["total_strict_matches"] == 4
    assert len(data["candidates"]) == 4
    assert {c["product_id"] for c in data["candidates"]} == EXPECTED_ANC_UNDER_1000_IDS
    assert data["applied_constraints"]["features"] == ["active_noise_cancelling"]
    if followup_text and "光隔音" in followup_text:
        assert data["applied_constraints"].get("exclude_non_anc") is True


# =============================================================================
# 4. FastAPI /api/chat 与 /api/session 两轮端到端集成测试
# =============================================================================


def _setup_test_client(tmp_path, responses):
    settings = Settings(after_sales_db_path=tmp_path / "after_sales.sqlite3")
    model = ScriptedChatModel(responses=responses)
    graph = create_order_agent(settings, model=model)
    accounts = AccountStore(tmp_path / "accounts.sqlite3")
    initialize(
        accounts,
        {"DEMO-U-004": {"order_count": 1, "example_order_ids": []}},
        tmp_path / "credentials.json",
        True,
    )
    accounts.reset("demo_demo-u-004", "test-password")
    return create_web_app(settings, graph=graph, log_dir=tmp_path / "logs", accounts=accounts)


def test_r6_web_chat_e2e_commute_slang_and_budget_cut_to_800(tmp_path):
    """端到端验证 slang-1/4 Turn 1（4 款真 ANC）→ Turn 2 改 800（3 款真 ANC，0 Samsung 泄漏）。"""
    turn1 = "上班地铁嗡嗡的，想整副耳机，一千封顶，得是真主动降噪，头戴入耳都行"
    turn2 = "我刚说一千对吧？改一下，八百以内哈，降噪还得有。"
    app = _setup_test_client(
        tmp_path,
        [
            tool_call(
                "recommend_products",
                {
                    "category": "耳机",
                    "use_cases": ["主动降噪", "办公", "头戴式", "入耳式"],
                    "max_budget_cny": 1000,
                    "query_text": turn1,
                },
                "web-r6-t1",
            ),
            AIMessage(
                content=(
                    "按一千元以内、必须主动降噪、佩戴方式不限为您找到 4 款耳机"
                    "（2016年历史参考价，当前售价和库存未知）：\n"
                    "1. Phiaton PS202NC（入耳式）— 约 641 元\n"
                    "2. Tumi T-Tech 00060（头戴包耳式）— 约 900 元\n"
                    "3. Spracht Konf-X-Buds ANC-3010（入耳式）— 约 576 元\n"
                    "4. Samson RTE X（头戴包耳式）— 约 720 元"
                )
            ),
            tool_call(
                "recommend_products",
                {
                    "category": "耳机",
                    "use_cases": ["主动降噪", "办公", "头戴式", "入耳式"],
                    "max_budget_cny": 800,
                    "query_text": turn2,
                },
                "web-r6-t2",
            ),
            AIMessage(
                content=(
                    "预算调整为 800 元以内且保留主动降噪后，严格匹配 3 款耳机：\n"
                    "1. Phiaton PS202NC（入耳式）— 约 641 元\n"
                    "2. Spracht Konf-X-Buds ANC-3010（入耳式）— 约 576 元\n"
                    "3. Samson RTE X（头戴包耳式）— 约 720 元"
                )
            ),
        ],
    )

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

        r1 = client.post("/api/chat", json={"message": turn1})
        assert r1.status_code == 200
        p1 = r1.json()
        assert len(p1["cards"]) == 1
        assert p1["cards"][0]["total_matches"] == 4
        assert {p["id"] for p in p1["cards"][0]["products"]} == EXPECTED_ANC_UNDER_1000_IDS

        r2 = client.post("/api/chat", json={"message": turn2})
        assert r2.status_code == 200
        p2 = r2.json()
        assert len(p2["cards"]) == 1
        assert p2["cards"][0]["total_matches"] == 3
        ids2 = {p["id"] for p in p2["cards"][0]["products"]}
        assert ids2 == EXPECTED_ANC_UNDER_800_IDS
        assert SAMSUNG_LEVEL_U_ID not in ids2

        session_msgs = client.get("/api/session").json()["messages"]
        assert session_msgs[-1]["cards"] == p2["cards"]


def test_r6_web_chat_e2e_exclude_over_ear_keeps_both_in_ear_cards(tmp_path):
    """端到端验证 slang-2 Turn 2（不要头戴+塞耳朵里+正向引出标题）精确返回 2 款入耳式卡片。"""
    turn1 = "上下班挤地铁用的耳机，1k以内，得有ANC，别的没啥要求，给瞅瞅呗"
    turn2 = "不要头戴的了，塞耳朵里的有吗？预算和降噪别变啊。"
    app = _setup_test_client(
        tmp_path,
        [
            tool_call(
                "recommend_products",
                {
                    "category": "耳机",
                    "use_cases": ["主动降噪"],
                    "max_budget_cny": 1000,
                    "query_text": turn1,
                },
                "web-r6-ex-t1",
            ),
            AIMessage(
                content=(
                    "找到 4 款 1000 元以内的主动降噪耳机：\n"
                    "1. Phiaton PS202NC\n2. Tumi T-Tech 00060\n"
                    "3. Spracht Konf-X-Buds ANC-3010\n4. Samson RTE X"
                )
            ),
            tool_call(
                "recommend_products",
                {
                    "category": "耳机",
                    "use_cases": ["主动降噪", "头戴式", "入耳式"],
                    "max_budget_cny": 1000,
                    "query_text": turn2,
                },
                "web-r6-ex-t2",
            ),
            AIMessage(
                content=(
                    "已排除头戴式型号，目录中共有 2 款入耳式主动降噪耳机：\n"
                    "1. Phiaton PS202NC（入耳式/耳塞式）— 约 641 元\n"
                    "2. Spracht Konf-X-Buds ANC-3010（入耳式）— 约 576 元"
                )
            ),
        ],
    )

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

        r1 = client.post("/api/chat", json={"message": turn1})
        assert r1.status_code == 200
        assert {p["id"] for p in r1.json()["cards"][0]["products"]} == EXPECTED_ANC_UNDER_1000_IDS

        r2 = client.post("/api/chat", json={"message": turn2})
        assert r2.status_code == 200
        p2 = r2.json()
        assert len(p2["cards"]) == 1
        assert p2["cards"][0]["total_matches"] == 2
        assert {p["id"] for p in p2["cards"][0]["products"]} == EXPECTED_IN_EAR_ANC_UNDER_1000_IDS
