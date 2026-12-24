"""Codex R3 浏览器复测回归测试：主动降噪严格筛选精确度 + 回答正文与商品卡片一致性对齐。

全部使用口语化中文业务问句与离线本地目录夹具，覆盖：
1. 主动降噪（ANC）推荐引擎：中文数字预算、中英文/下划线/连字符 ANC 别名、被动隔音否定硬过滤；
2. `turn_cards` 正文-卡片对齐：复现 R3 buy-1/2/5 三类 Orcas（HP-P-0192）错配、前缀/后置/标题排除、
   仅推荐子集对齐、全部排除清卡、用户主动降噪兜底、无型号提及安全回退、佩戴方式/品牌排除/放宽推荐零误杀；
3. FastAPI `/api/chat` 与 `/api/session` 端到端卡片返回与历史持久化一致性。
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from orderagent.accounts import AccountStore, initialize
from orderagent.agents.agent_factory import create_order_agent
from orderagent.repositories.product_recommender import (
    ProductRecommender,
    parse_presales_constraints,
    query_requires_active_noise_cancelling,
)
from orderagent.repositories.product_repository import JsonProductRepository
from orderagent.schemas.product_schema import (
    CNY_TO_USD_REFERENCE_RATE,
    PresalesRecommendQuery,
)
from orderagent.settings import Settings
from orderagent.tools import PresalesRecommendTool, ProductQueryTool
from orderagent.web import create_web_app
from orderagent.web_routes.shop import MAX_PRODUCT_CARDS, turn_cards
from tests.fake_chat_model import ScriptedChatModel, tool_call

EXPECTED_ANC_UNDER_1000_IDS = {"HP-P-0153", "HP-P-0152", "HP-P-0111", "HP-P-0069"}
CARD_WHITELIST_KEYS = {"type", "needs_clarification", "total_matches", "notice", "products"}
PRODUCT_WHITELIST_KEYS = {"id", "name", "brand", "model", "category_name"}


def _batch(*calls):
    return AIMessage(content="", tool_calls=[c.tool_calls[0] for c in calls])


@pytest.fixture(scope="module")
def repository() -> JsonProductRepository:
    return JsonProductRepository(Settings().products_path)


@pytest.fixture(scope="module")
def recommender(repository: JsonProductRepository) -> ProductRecommender:
    return ProductRecommender.from_repository(repository)


@pytest.fixture(scope="module")
def presales_tool(recommender: ProductRecommender) -> PresalesRecommendTool:
    return PresalesRecommendTool(recommender)


@pytest.fixture(scope="module")
def query_tool(repository: JsonProductRepository) -> ProductQueryTool:
    return ProductQueryTool(repository)


# =============================================================================
# 1. 推荐引擎半边：主动降噪严格精确度、别名、被动隔音否定与中文数字预算
# =============================================================================


@pytest.mark.parametrize(
    "query",
    [
        PresalesRecommendQuery(
            query_text="想买个耳机，必须支持主动降噪，预算一千块以内",
            limit=5,
        ),
        PresalesRecommendQuery(
            category="headphones",
            query_text="想买个耳机，必须支持主动降噪，预算一千块以内",
            limit=5,
        ),
        PresalesRecommendQuery(
            category="耳机",
            use_cases=["主动降噪"],
            max_budget_cny=1000,
            limit=5,
        ),
        PresalesRecommendQuery(
            category="耳机",
            use_cases=["降噪"],
            max_budget_cny=1000,
            query_text="想买个耳机，必须支持主动降噪，预算一千块以内",
            limit=5,
        ),
        PresalesRecommendQuery(
            query_text="帮我推荐1000元内的耳机，必须有主动降噪，不要只有被动隔音的。",
            limit=5,
        ),
        PresalesRecommendQuery(
            query_text="想买千元内降噪耳机，预算一千元内，不要只有被动隔音的",
            limit=5,
        ),
    ],
)
def test_r3_exact_anc_under_1000_queries_return_only_4_true_anc_models(
    recommender: ProductRecommender, query: PresalesRecommendQuery
):
    """复现 R3 原句与口语变体：严格返回 4 款真主动降噪耳机，绝不混入 Orcas 等被动隔音款。"""
    result = recommender.recommend(query)
    assert result.action == "recommend"
    assert result.total_strict_matches == 4
    assert result.applied_constraints["features"] == ["active_noise_cancelling"]
    assert result.applied_constraints["max_budget_usd"] == pytest.approx(
        round(1000 / CNY_TO_USD_REFERENCE_RATE, 2)
    )
    returned_ids = {item.product_id for item in result.candidates}
    assert returned_ids == EXPECTED_ANC_UNDER_1000_IDS
    assert "HP-P-0192" not in returned_ids  # Outdoor Tech Orcas（仅 Sound isolating）
    assert "HP-P-0086" not in returned_ids  # Silver Label BSH560（被动降噪）
    assert "HP-P-0008" not in returned_ids  # Logitech G930（仅麦克风降噪）
    for item in result.candidates:
        indexed = recommender.get_indexed(item.product_id)
        assert indexed is not None
        assert "active_noise_cancelling" in indexed.features
        assert any("主动降噪" in reason for reason in item.matched_reasons)


@pytest.mark.parametrize(
    "use_cases",
    [
        ["active_noise_cancelling"],
        ["active_noise_canceling"],
        ["active_noise_cancellation"],
        ["active-noise-canceling"],
        ["active-noise-cancelling"],
        ["active noise cancelling"],
        ["active noise cancellation"],
        ["ANC"],
        ["主动消噪"],
        ["不要被动隔音"],
        ["降噪", "不要只有被动隔音的"],
        ["降噪", "排除被动降噪"],
    ],
)
def test_r3_anc_use_case_aliases_and_passive_negation_resolve_strictly(
    recommender: ProductRecommender, use_cases: list[str]
):
    """模型传入中英文/下划线/连字符 ANC 或否定被动隔音词时，均严格路由到主动降噪筛选。"""
    result = recommender.recommend(
        PresalesRecommendQuery(
            category="headphones",
            use_cases=use_cases,
            max_budget_cny=1000,
            limit=5,
        )
    )
    assert result.action == "recommend"
    assert result.total_strict_matches == 4
    assert {c.product_id for c in result.candidates} == EXPECTED_ANC_UNDER_1000_IDS
    assert "extra_requirements" not in result.applied_constraints
    assert result.applied_constraints["features"] == ["active_noise_cancelling"]


@pytest.mark.parametrize(
    "query_text,expected_min,expected_max",
    [
        ("想买个耳机，必须支持主动降噪，预算一千块以内", None, round(1000 / 7.2, 2)),
        ("帮我推荐1000元内的耳机，必须有主动降噪", None, round(1000 / 7.2, 2)),
        (
            "我不要有线的，要无线的，罗技的鼠标，预算三百块以内，有推荐吗？",
            None,
            round(300 / 7.2, 2),
        ),
        ("五百到一千块以内的主动降噪耳机", round(500 / 7.2, 2), round(1000 / 7.2, 2)),
        ("五十美元以内的无线鼠标", None, 50.0),
        ("不超过两百元的无线键盘，不要罗技", None, round(200 / 7.2, 2)),
        ("预算一千五百元以内的主动降噪耳机", None, round(1500 / 7.2, 2)),
    ],
)
def test_r3_chinese_numeral_budget_parsing_and_guards(
    recommender: ProductRecommender,
    query_text: str,
    expected_min: float | None,
    expected_max: float | None,
):
    """核验中文数字预算准确换算，且不误伤模糊问句、商品数量词或时长表达。"""
    parsed = parse_presales_constraints(
        PresalesRecommendQuery(query_text=query_text),
        known_brands=recommender._known_brands,
    )
    assert parsed.min_budget_usd == expected_min
    assert parsed.max_budget_usd == expected_max

    # 模糊无品类问句仍走 clarify；时长/件数不误当预算
    vague = recommender.recommend(PresalesRecommendQuery(query_text="预算三四百块，不知道买啥好"))
    assert vague.action == "clarify"
    non_budget = parse_presales_constraints(
        PresalesRecommendQuery(query_text="给我看两款支持主动降噪的耳机，7天内能发货的那种")
    )
    assert non_budget.min_budget_usd is None and non_budget.max_budget_usd is None


def test_r3_passive_nc_candidate_explicitly_labeled_non_anc_and_tool_desc_explicit(
    recommender: ProductRecommender, presales_tool: PresalesRecommendTool
):
    """泛“降噪”检索若带出被动隔音款须标明非主动降噪；Schema 与工具描述须强约束主动降噪传参。"""
    broad = recommender.recommend(
        PresalesRecommendQuery(
            category="headphones",
            use_cases=["降噪"],
            max_budget_cny=1000,
            limit=5,
        )
    )
    assert broad.total_strict_matches == 59
    orcas = next(c for c in broad.candidates if c.product_id == "HP-P-0192")
    assert any("非主动降噪" in reason for reason in orcas.matched_reasons)

    # 校验 query_requires_active_noise_cancelling 单一真源正反边界
    assert query_requires_active_noise_cancelling("想买个耳机，必须支持主动降噪，预算一千块以内")
    assert query_requires_active_noise_cancelling("不要只有被动隔音的耳机")
    assert query_requires_active_noise_cancelling("想挑款 ANC 耳机")
    assert not query_requires_active_noise_cancelling("200美元以内帮我挑款降噪耳机")
    assert not query_requires_active_noise_cancelling("我不要主动降噪的耳机，普通耳塞就行")

    # 校验 Schema 与 Tool 描述已显式提示“主动降噪”不可简写为“降噪”并保留 query_text
    schema = PresalesRecommendQuery.model_json_schema()
    assert "主动降噪" in schema["properties"]["use_cases"]["description"]
    assert "不要被动隔音" in schema["properties"]["query_text"]["description"]
    assert "主动降噪" in presales_tool.description
    assert "query_text" in presales_tool.description


# =============================================================================
# 2. 卡片-正文对齐半边：复现 R3 三类 Orcas 错配及通用排除/子集/兜底/零误杀
# =============================================================================


def _invoke_broad_nc_tool_msg(presales_tool: PresalesRecommendTool, call_id: str) -> ToolMessage:
    """模拟 R3 复测中模型漏传“主动”而调用泛“降噪”工具后返回 59 款/前 5 款（含 Orcas）的产物。"""
    lc_tool = presales_tool.as_langchain_tool()
    msg = lc_tool.invoke(
        {
            "name": "recommend_products",
            "args": {
                "category": "headphones",
                "use_cases": ["降噪"],
                "max_budget_cny": 1000,
                "limit": 5,
            },
            "id": call_id,
            "type": "tool_call",
        }
    )
    assert msg.artifact["data"]["total_strict_matches"] == 59
    assert [c["product_id"] for c in msg.artifact["data"]["candidates"]] == [
        "HP-P-0153",
        "HP-P-0152",
        "HP-P-0111",
        "HP-P-0069",
        "HP-P-0192",
    ]
    return msg


@pytest.mark.parametrize(
    "case_name,user_msg,assistant_reply",
    [
        (
            "buy-1-silent-omission",
            "想买个耳机，必须支持主动降噪，预算一千块以内",
            (
                "按“必须支持主动降噪、预算1000元以内”筛选，下面4款明确标注了主动降噪：\n"
                "Phiaton PS202NC（入耳式/耳塞式）— 89.00 USD（约641元）\n"
                "Spracht Konf-X-Buds ANC-3010（入耳式）— 79.99 USD（约576元）\n"
                "Tumi T-Tech 00060（头戴包耳式）— 124.99 USD（约900元）\n"
                "Samson RTE X SARTEX（头戴包耳式）— 99.99 USD（约720元）\n"
                "续航、延迟等参数未记载，无法确认。"
            ),
        ),
        (
            "buy-2-explicit-not-listed",
            "想买个耳机，必须支持主动降噪，预算一千块以内",
            (
                "根据你的要求，我找到了4款明确写明具备主动降噪的型号：\n"
                "Phiaton PS202NC（入耳式/耳塞式）— 约 641 元\n"
                "Tumi T-Tech 00060（头戴包耳式）— 约 900 元\n"
                "Spracht Konf-X-Buds ANC-3010（入耳式）— 约 576 元\n"
                "Samson RTE X（头戴包耳式）— 约 720 元\n\n"
                "另外，搜索中还出现Outdoor Tech Orcas（耳塞式，约 576 元），"
                "但它资料里只写了 Sound isolating（隔音、被动降噪），"
                "不满足你“必须主动降噪”的要求，所以不列入推荐。\n\n"
                "提示：这几款的续航时长、延迟等参数资料未记载，无法确认。"
            ),
        ),
        (
            "buy-5-explicit-not-recommended",
            "想买个耳机，必须支持主动降噪，预算一千块以内",
            (
                "为您找到几款支持主动降噪、参考价在千元内的耳机：\n"
                "Phiaton PS202NC — 约641元。佩戴方式为入耳式/耳塞式，非头戴式。\n"
                "Tumi T-Tech 00060 — 约900元。为头戴包耳式，非入耳式。\n"
                "Spracht Konf-X-Buds ANC-3010 — 约576元。为入耳式。\n"
                "Samson RTE X — 约720元。为头戴包耳式。\n\n"
                "另外列表中还有一款 Outdoor Tech Orcas（约576元），"
                "但它只标注了“隔音/Sound isolating”，"
                "属于被动隔音而非主动降噪，不符合您必须主动降噪的要求，因此不推荐。"
            ),
        ),
        (
            "prose-only-even-without-anc-keyword-in-human",
            "帮我挑几款千元以内降噪效果好点的耳机",
            (
                "这几款里面主要推荐 4 款带主动降噪的：\n"
                "1. Phiaton PS202NC\n"
                "2. Tumi T-Tech Over-the-Ear\n"
                "3. Spracht Konf-X-Buds\n"
                "4. Samson RTE X\n"
                "至于 Outdoor Tech Orcas（OT5200-B），它不是主动降噪，仅支持被动隔音，所以排除了。"
            ),
        ),
    ],
)
def test_r3_turn_cards_eliminates_excluded_or_omitted_orcas_and_syncs_count(
    presales_tool: PresalesRecommendTool,
    case_name: str,
    user_msg: str,
    assistant_reply: str,
):
    """复现 R3 buy-1/buy-2/buy-5 及通用正文排除：绝不展示 Orcas，且 total_matches 同步为 4。"""
    hid = f"h-{case_name}"
    cid = f"call-{case_name}"
    human = HumanMessage(content=user_msg, id=hid)
    ai_call = tool_call(
        "recommend_products",
        {"category": "headphones", "use_cases": ["降噪"], "max_budget_cny": 1000, "limit": 5},
        cid,
    )
    tool_msg = _invoke_broad_nc_tool_msg(presales_tool, cid)
    ai_final = AIMessage(content=assistant_reply)

    cards = turn_cards([human, ai_call, tool_msg, ai_final], hid)
    assert len(cards) == 1
    card = cards[0]
    assert set(card) == CARD_WHITELIST_KEYS
    assert card["type"] == "products"
    assert card["total_matches"] == 4
    ids = [p["id"] for p in card["products"]]
    assert ids == ["HP-P-0153", "HP-P-0152", "HP-P-0111", "HP-P-0069"]
    assert "HP-P-0192" not in ids
    for product in card["products"]:
        assert set(product) == PRODUCT_WHITELIST_KEYS


def test_r3_turn_cards_user_anc_safety_net_and_generic_fallback(
    presales_tool: PresalesRecommendTool,
):
    """用户明确要求主动降噪时即使正文泛泛而谈也剔除被动款；普通泛降噪问句则保持回退兼容。"""
    # 1) 用户明确要求主动降噪 + 正文未点名具体型号 -> 兜底仍剔除被动隔音款 HP-P-0192
    h_anc = HumanMessage(content="我想买个必须支持主动降噪的耳机，预算一千块以内", id="h-net-1")
    ai_call1 = tool_call(
        "recommend_products",
        {"category": "headphones", "use_cases": ["降噪"], "max_budget_cny": 1000, "limit": 5},
        "call-net-1",
    )
    t1 = _invoke_broad_nc_tool_msg(presales_tool, "call-net-1")
    cards_anc = turn_cards(
        [h_anc, ai_call1, t1, AIMessage(content="已按目录为您筛选出几款符合条件的耳机。")],
        "h-net-1",
    )
    assert len(cards_anc) == 1
    assert [p["id"] for p in cards_anc[0]["products"]] == [
        "HP-P-0153",
        "HP-P-0152",
        "HP-P-0111",
        "HP-P-0069",
    ]
    assert cards_anc[0]["total_matches"] == 4

    # 2) 用户只要求普通“降噪” + 正文未点名具体型号 -> 安全回退，保持原始 5 款与 total_matches=59
    h_gen = HumanMessage(content="想买个千元内降噪或隔音好点的耳机", id="h-net-2")
    ai_call2 = tool_call(
        "recommend_products",
        {"category": "headphones", "use_cases": ["降噪"], "max_budget_cny": 1000, "limit": 5},
        "call-net-2",
    )
    t2 = _invoke_broad_nc_tool_msg(presales_tool, "call-net-2")
    cards_gen = turn_cards(
        [
            h_gen,
            ai_call2,
            t2,
            AIMessage(content="已按2016年历史目录为您筛出几款带降噪记载的耳机。"),
        ],
        "h-net-2",
    )
    assert len(cards_gen) == 1
    assert len(cards_gen[0]["products"]) == 5
    assert cards_gen[0]["total_matches"] == 59


def test_r3_turn_cards_exclusion_syntax_variants_and_all_excluded_drops_card(
    presales_tool: PresalesRecommendTool,
):
    """覆盖前缀排除、同句跨商品边界、排除小标题、只排除不点名其余款、以及全部排除清卡。"""
    t_broad = _invoke_broad_nc_tool_msg(presales_tool, "call-var")
    ai_call = tool_call(
        "recommend_products",
        {"category": "headphones", "use_cases": ["降噪"], "max_budget_cny": 1000, "limit": 5},
        "call-var",
    )

    # 1) 前缀排除 + 只推荐子集（两款）
    h1 = HumanMessage(content="帮我挑千元内降噪耳机", id="h-var-1")
    c1 = turn_cards(
        [
            h1,
            ai_call,
            t_broad,
            AIMessage(
                content=(
                    "排除了 Outdoor Tech Orcas，只推荐 Phiaton PS202NC 和 Samson RTE X。"
                )
            ),
        ],
        "h-var-1",
    )
    assert [p["id"] for p in c1[0]["products"]] == ["HP-P-0153", "HP-P-0069"]
    assert c1[0]["total_matches"] == 2

    # 2) 同句连续推荐后紧跟“。此外排除了 C” -> 绝不误杀前一款 Samson RTE X
    h2 = HumanMessage(content="帮我挑千元内降噪耳机", id="h-var-2")
    c2 = turn_cards(
        [
            h2,
            ai_call,
            t_broad,
            AIMessage(
                content=(
                    "为您推荐两款：1. Phiaton PS202NC（支持主动降噪）"
                    " 2. Samson RTE X（支持主动降噪）。"
                    "此外排除了 Outdoor Tech Orcas，因为它不是主动降噪。"
                )
            ),
        ],
        "h-var-2",
    )
    assert [p["id"] for p in c2[0]["products"]] == ["HP-P-0153", "HP-P-0069"]
    assert c2[0]["total_matches"] == 2

    # 3) 多款前缀并列排除 + 未点名其余推荐款 -> 只移除被排除的两款，保留其余 3 款
    h3 = HumanMessage(content="帮我挑千元内降噪耳机", id="h-var-3")
    c3 = turn_cards(
        [
            h3,
            ai_call,
            t_broad,
            AIMessage(
                content="不推荐 Outdoor Tech Orcas 和 Tumi T-Tech 00060，其他三款都可以考虑。"
            ),
        ],
        "h-var-3",
    )
    assert [p["id"] for p in c3[0]["products"]] == ["HP-P-0153", "HP-P-0111", "HP-P-0069"]
    assert c3[0]["total_matches"] == 3

    # 4) 排除小标题 + 项目符号列表 + 多行说明
    h4 = HumanMessage(content="帮我挑千元内降噪耳机", id="h-var-4")
    c4 = turn_cards(
        [
            h4,
            ai_call,
            t_broad,
            AIMessage(
                content=(
                    "推荐以下两款：\n"
                    "- Phiaton PS202NC（入耳式，非头戴式）\n"
                    "- Samson RTE X（头戴包耳式）\n\n"
                    "以下款式不符合主动降噪条件，已排除：\n"
                    "- Outdoor Tech Orcas（OT5200-B）\n"
                    "  仅标注 Sound isolating。"
                )
            ),
        ],
        "h-var-4",
    )
    assert [p["id"] for p in c4[0]["products"]] == ["HP-P-0153", "HP-P-0069"]
    assert c4[0]["total_matches"] == 2

    # 5) 仅凭“不满足你“必须主动降噪”的要求”（不带“不推荐”）也能精准排除
    h5 = HumanMessage(content="帮我挑千元内降噪耳机", id="h-var-5")
    c5 = turn_cards(
        [
            h5,
            ai_call,
            t_broad,
            AIMessage(
                content=(
                    "推荐 Phiaton PS202NC。\n"
                    "Outdoor Tech Orcas 不满足你“必须主动降噪”的要求。"
                )
            ),
        ],
        "h-var-5",
    )
    assert [p["id"] for p in c5[0]["products"]] == ["HP-P-0153"]
    assert c5[0]["total_matches"] == 1

    # 6) 若工具返回的唯一候选在正文中被彻底排除，则整张卡片不显示
    lc_rec = presales_tool.as_langchain_tool()
    single_msg = lc_rec.invoke(
        {
            "name": "recommend_products",
            "args": {"query_text": "HP-P-0192"},
            "id": "call-single-orcas",
            "type": "tool_call",
        }
    )
    h6 = HumanMessage(content="HP-P-0192 是主动降噪耳机吗，能买吗", id="h-var-6")
    c6 = turn_cards(
        [
            h6,
            tool_call("recommend_products", {"query_text": "HP-P-0192"}, "call-single-orcas"),
            single_msg,
            AIMessage(
                content=(
                    "Outdoor Tech Orcas（HP-P-0192）只写了 Sound isolating，不是主动降噪，"
                    "不符合您的要求，因此不推荐。"
                )
            ),
        ],
        "h-var-6",
    )
    assert c6 == []


def test_r3_turn_cards_zero_false_exclusions_on_relaxed_brand_negation_series_and_parallel(
    presales_tool: PresalesRecommendTool,
    query_tool: ProductQueryTool,
):
    """核验零误杀：放宽推荐、排除他牌、佩戴方式否定、同系列多型号、并行双卡片及查询澄清。"""
    lc_rec = presales_tool.as_langchain_tool()
    lc_query = query_tool.as_langchain_tool()

    # 1) no_match_relaxed（复现 R3 buy-1-relax-1-1）：3 款透明放宽候选均应保留
    h_relax = HumanMessage(content="有没有100块钱以内的索尼主动降噪头戴耳机？", id="h-safe-1")
    ai_relax = tool_call(
        "recommend_products",
        {
            "category": "耳机",
            "brand": "索尼",
            "use_cases": ["主动降噪", "头戴式"],
            "max_budget_cny": 100,
        },
        "call-relax",
    )
    t_relax = lc_rec.invoke(
        {
            "name": "recommend_products",
            "args": {
                "category": "耳机",
                "brand": "索尼",
                "use_cases": ["主动降噪", "头戴式"],
                "max_budget_cny": 100,
            },
            "id": "call-relax",
            "type": "tool_call",
        }
    )
    relax_ids = [c["product_id"] for c in t_relax.artifact["data"]["candidates"]]
    assert relax_ids == ["HP-P-0138", "HP-P-0030", "HP-P-0028"]
    cards_relax = turn_cards(
        [
            h_relax,
            ai_relax,
            t_relax,
            AIMessage(
                content=(
                    "100元以内没有同时符合“索尼+主动降噪+头戴”的耳机，以下是放宽后的3款：\n"
                    "Sony MDR10RNC 头戴包耳式：支持数字降噪，参考价约1800元。\n"
                    "Sony MDR10R/BLK 头戴包耳式：资料未记载主动降噪，参考价约1080元。\n"
                    "JVC HAF14V 耳塞式（非头戴）：不是索尼也不是头戴，资料未记载主动降噪，约58元。"
                )
            ),
        ],
        "h-safe-1",
    )
    assert len(cards_relax) == 1
    assert [p["id"] for p in cards_relax[0]["products"]] == relax_ids

    # 2) 排除他牌（“不推荐罗技键盘”）绝不误杀已推荐的 Insignia NS-PNK6811
    h_kb = HumanMessage(content="我想买把无线键盘，200块以内，不要罗技的。", id="h-safe-2")
    ai_kb = tool_call(
        "recommend_products",
        {
            "category": "键盘",
            "connection": "无线",
            "excluded_brands": ["罗技"],
            "max_budget_cny": 200,
        },
        "call-kb-safe",
    )
    t_kb = lc_rec.invoke(
        {
            "name": "recommend_products",
            "args": {
                "category": "键盘",
                "connection": "无线",
                "excluded_brands": ["罗技"],
                "max_budget_cny": 200,
            },
            "id": "call-kb-safe",
            "type": "tool_call",
        }
    )
    cards_kb = turn_cards(
        [
            h_kb,
            ai_kb,
            t_kb,
            AIMessage(
                content=(
                    "为您推荐 Insignia NS-PNK6811 无线键盘，已按要求排除罗技，不推荐罗技键盘。"
                )
            ),
        ],
        "h-safe-2",
    )
    assert len(cards_kb) == 1
    assert [p["id"] for p in cards_kb[0]["products"]] == ["KB-P-0030"]

    # 3) 同系列多型号（Logitech M525 910-002696 vs M525）：排除 910-002696 不误杀 M525
    h_m525 = HumanMessage(content="罗技无线鼠标300以内推荐几款", id="h-safe-3")
    ai_m525 = tool_call(
        "recommend_products",
        {
            "category": "鼠标",
            "brand": "罗技",
            "connection": "无线",
            "max_budget_cny": 300,
            "limit": 5,
        },
        "call-m525",
    )
    t_m525 = lc_rec.invoke(
        {
            "name": "recommend_products",
            "args": {
                "category": "鼠标",
                "brand": "罗技",
                "connection": "无线",
                "max_budget_cny": 300,
                "limit": 5,
            },
            "id": "call-m525",
            "type": "tool_call",
        }
    )
    m525_cands = t_m525.artifact["data"]["candidates"]
    pid_910 = next(c["product_id"] for c in m525_cands if c["model"] == "910-002696")
    pid_m525 = next(c["product_id"] for c in m525_cands if c["model"] == "M525")
    cards_m525 = turn_cards(
        [
            h_m525,
            ai_m525,
            t_m525,
            AIMessage(
                content=(
                    "推荐 Logitech Wireless Mouse M525（蓝色，M525）。\n"
                    "不推荐 Logitech M525（黑色，910-002696）。"
                )
            ),
        ],
        "h-safe-3",
    )
    assert [p["id"] for p in cards_m525[0]["products"]] == [pid_m525]
    assert pid_910 not in [p["id"] for p in cards_m525[0]["products"]]

    # 4) 并行双卡片（鼠标 + 键盘）：正文排除其中一款键盘不跨卡片误杀鼠标，上限 MAX_PRODUCT_CARDS=2
    h_par = HumanMessage(content="帮我分别推荐无线鼠标和机械键盘", id="h-safe-4")
    c_ms = tool_call(
        "recommend_products",
        {"category": "鼠标", "brand": "罗技", "connection": "无线", "limit": 2},
        "par-ms",
    )
    c_kb = tool_call(
        "recommend_products",
        {"category": "键盘", "use_cases": ["机械"], "limit": 2},
        "par-kb",
    )
    t_ms = lc_rec.invoke(
        {
            "name": "recommend_products",
            "args": {"category": "鼠标", "brand": "罗技", "connection": "无线", "limit": 2},
            "id": "par-ms",
            "type": "tool_call",
        }
    )
    t_kb2 = lc_rec.invoke(
        {
            "name": "recommend_products",
            "args": {"category": "键盘", "use_cases": ["机械"], "limit": 2},
            "id": "par-kb",
            "type": "tool_call",
        }
    )
    ms_cands = t_ms.artifact["data"]["candidates"]
    kb_cands = t_kb2.artifact["data"]["candidates"]
    cards_par = turn_cards(
        [
            h_par,
            _batch(c_ms, c_kb),
            t_ms,
            t_kb2,
            AIMessage(
                content=(
                    f"鼠标推荐 {ms_cands[0]['brand']} {ms_cands[0]['model']} 和 "
                    f"{ms_cands[1]['brand']} {ms_cands[1]['model']}；"
                    f"键盘推荐 {kb_cands[0]['brand']} {kb_cands[0]['model']}，"
                    f"不推荐 {kb_cands[1]['brand']} {kb_cands[1]['model']}。"
                )
            ),
        ],
        "h-safe-4",
    )
    assert len(cards_par) == MAX_PRODUCT_CARDS == 2
    assert [p["id"] for p in cards_par[0]["products"]] == [
        ms_cands[0]["product_id"],
        ms_cands[1]["product_id"],
    ]
    assert [p["id"] for p in cards_par[1]["products"]] == [kb_cands[0]["product_id"]]
    assert cards_par[1]["total_matches"] == 1

    # 5) query_products needs_clarification=True：保留未排除澄清选项，仍过滤明确排除项
    h_q = HumanMessage(content="帮我查查罗技鼠标", id="h-safe-5")
    ai_q = tool_call("query_products", {"query": "罗技 鼠标"}, "call-q-clarify")
    t_q = lc_query.invoke(
        {
            "name": "query_products",
            "args": {"query": "罗技 鼠标"},
            "id": "call-q-clarify",
            "type": "tool_call",
        }
    )
    q_prods = t_q.artifact["data"]["products"]
    assert t_q.artifact["data"]["needs_clarification"] is True and len(q_prods) == 5
    cards_q = turn_cards(
        [
            h_q,
            ai_q,
            t_q,
            AIMessage(
                content=(
                    f"找到多款罗技鼠标，比如 {q_prods[0]['model']}，请确认您要看哪一款；"
                    f"另外排除了 {q_prods[-1]['model']}。"
                )
            ),
        ],
        "h-safe-5",
    )
    assert len(cards_q) == 1
    assert [p["id"] for p in cards_q[0]["products"]] == [p["id"] for p in q_prods[:-1]]
    assert q_prods[-1]["id"] not in [p["id"] for p in cards_q[0]["products"]]


# =============================================================================
# 3. Web /api/chat 与 /api/session 端到端集成测试
# =============================================================================


def test_r3_web_chat_e2e_anc_card_never_shows_prose_excluded_orcas(tmp_path):
    """端到端验证 /api/chat 与刷新后的 /api/session 均严格过滤正文排除的 Orcas 且计数为 4。"""
    settings = Settings(after_sales_db_path=tmp_path / "after_sales.sqlite3")
    model = ScriptedChatModel(
        responses=[
            tool_call(
                "recommend_products",
                {
                    "category": "headphones",
                    "use_cases": ["降噪"],
                    "max_budget_cny": 1000,
                    "limit": 5,
                },
                "web-r3-anc-1",
            ),
            AIMessage(
                content=(
                    "按“必须支持主动降噪、预算一千元以内”为您找到以下 4 款耳机"
                    "（均为2016年历史参考价，非当前售价）：\n"
                    "1. Phiaton PS202NC（入耳式/耳塞式，非头戴式）— 约 641 元\n"
                    "2. Tumi T-Tech 00060（头戴包耳式）— 约 900 元\n"
                    "3. Spracht Konf-X-Buds ANC-3010（入耳式）— 约 576 元\n"
                    "4. Samson RTE X（头戴包耳式）— 约 720 元\n\n"
                    "另外列表中还有一款 Outdoor Tech Orcas（OT5200-B），"
                    "但它只标注了 Sound isolating，属于被动隔音而非主动降噪，"
                    "不符合您必须主动降噪的要求，因此不推荐。"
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

        resp = client.post(
            "/api/chat",
            json={"message": "想买个耳机，必须支持主动降噪，预算一千块以内"},
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert len(payload["cards"]) == 1
        card = payload["cards"][0]
        assert set(card) == CARD_WHITELIST_KEYS
        assert card["total_matches"] == 4
        ids = [p["id"] for p in card["products"]]
        assert ids == ["HP-P-0153", "HP-P-0152", "HP-P-0111", "HP-P-0069"]
        assert "HP-P-0192" not in ids
        assert "user_id" not in json.dumps(card)

        # 刷新会话后读取持久化的历史卡片，仍完全一致且无 Orcas 残留
        session_msgs = client.get("/api/session").json()["messages"]
        assert session_msgs[-1]["cards"] == payload["cards"]
