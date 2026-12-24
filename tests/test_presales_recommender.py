"""售前多约束防幻觉选品引擎单元测试（口语化中文业务场景与表驱动防回归校验）。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from orderagent.repositories.product_recommender import (
    ProductRecommender,
    decide_presales_action,
    parse_presales_constraints,
)
from orderagent.repositories.product_repository import JsonProductRepository
from orderagent.schemas.product_schema import (
    CNY_TO_USD_REFERENCE_RATE,
    PresalesRecommendQuery,
    StoredProduct,
)
from orderagent.settings import Settings


@pytest.fixture(scope="module")
def repository() -> JsonProductRepository:
    return JsonProductRepository(Settings().products_path)


@pytest.fixture(scope="module")
def recommender(repository: JsonProductRepository) -> ProductRecommender:
    return ProductRecommender.from_repository(repository)


def _assert_quotes_are_verbatim(
    recommender: ProductRecommender, product_id: str, quotes: list[str]
):
    """断言每条 evidence_quote 均严格为该商品目录原文的逐字子串，杜绝捏造证据。"""
    indexed = recommender.get_indexed(product_id)
    assert indexed is not None
    product = indexed.product
    ev_flat = {
        snippet.strip()
        for grp in product.evidence_groups.values()
        for snippet in grp.evidence
    }
    sc_set = set(product.source_categories)
    assert quotes, f"{product_id} 应至少包含一条原文证据"
    for quote in quotes:
        assert (
            quote in product.description
            or quote in ev_flat
            or quote in product.name
            or quote in sc_set
        ), f"{product_id} 出现非原文证据片段: {quote!r}"


# =============================================================================
# 1. Schema 校验与 StoredProduct 向后兼容
# =============================================================================


@pytest.mark.parametrize(
    "payload",
    [
        {"category": "鼠标", "user_id": "attacker"},
        {"category": 123},
        {"use_cases": "办公"},
        {"use_cases": [123]},
        {"excluded_brands": "罗技"},
        {"excluded_brands": [123]},
        {"excluded_brands": [f"B{i}" for i in range(11)]},
        {"excluded_connections": "无线"},
        {"excluded_connections": [123]},
        {"excluded_connections": ["a", "b", "c", "d", "e"]},
        {"compare_models": ["A", "B", "C", "D", "E"]},
        {"limit": 0},
        {"limit": 6},
        {"limit": True},
        {"max_budget_usd": 0},
        {"max_budget_usd": -10},
        {"max_budget_usd": True},
        {"min_budget_usd": 100, "max_budget_usd": 50},
        {"min_budget_cny": 500, "max_budget_cny": 300},
        {"min_budget_usd": 100, "max_budget_cny": 300},
    ],
)
def test_presales_query_validation_rejects_invalid_and_extra_fields(payload):
    with pytest.raises(ValidationError):
        PresalesRecommendQuery.model_validate(payload)


def test_stored_product_keeps_historical_price_internally_without_breaking_dump(repository):
    found = repository.search("MS-P-0002")
    assert len(found) == 1
    product = found[0]
    assert isinstance(product, StoredProduct)
    assert product.historical_price is not None
    assert product.historical_price.amount == pytest.approx(14.99)
    assert product.historical_price.currency == "USD"
    assert product.historical_price.is_current is False
    assert "Wireless & Bluetooth Mice" in product.source_categories

    dumped = product.model_dump(mode="json")
    assert "historical_price" not in dumped
    assert "source_categories" not in dumped

    copied = product.model_copy(deep=True)
    assert copied.historical_price is not None
    assert copied.historical_price.amount == pytest.approx(14.99)


def test_recommender_constructors_load_identical_379_products(repository, recommender):
    from_json = ProductRecommender.from_json(Settings().products_path)
    assert recommender.product_count == 379
    assert from_json.product_count == 379
    assert len(repository._products) == 379


# =============================================================================
# 2. 全目录确定性索引与防误判/防幻觉硬约束
# =============================================================================


def test_all_379_indexed_trait_quotes_are_strictly_verbatim(recommender):
    for item in recommender._indexed:
        product = item.product
        ev_flat = {
            snippet.strip()
            for grp in product.evidence_groups.values()
            for snippet in grp.evidence
        }
        sc_set = set(product.source_categories)
        for trait, quotes in item.trait_evidence.items():
            for quote in quotes:
                assert (
                    quote in product.description
                    or quote in ev_flat
                    or quote in product.name
                    or quote in sc_set
                ), f"{product.id} ({trait}) 出现非原文子串: {quote!r}"


def test_anti_false_positive_catalog_traps(recommender):
    # Logitech M185：2.4GHz 无线鼠标，不误标为蓝牙（组合类目）或有线（wireless USB）
    m185 = recommender.get_indexed("MS-P-0002")
    assert m185 is not None
    assert "wireless" in m185.connection_types
    assert "bluetooth" not in m185.connection_types
    assert "wired" not in m185.connection_types
    assert "dpi" not in m185.spec_traits
    assert "silent" not in m185.spec_traits

    # AZIO PRISM：虽被源类目错分在 Wireless & Bluetooth Keyboards，但原文为纯 USB 有线键盘
    kb42 = recommender.get_indexed("KB-P-0042")
    assert kb42 is not None
    assert "wired" in kb42.connection_types
    assert "wireless" not in kb42.connection_types
    assert "bluetooth" not in kb42.connection_types

    # Verbatim Keyboard：虽被源类目错分在 Wired & USB Keyboards，但原文明确写明 Wireless - Bluetooth
    kb8 = recommender.get_indexed("KB-P-0008")
    assert kb8 is not None
    assert "bluetooth" in kb8.connection_types
    assert "wireless" in kb8.connection_types
    assert "wired" not in kb8.connection_types

    # Razer Ouroboros：双模有线/无线且 8200 DPI；"4G laser sensor" 不得误判为克重
    ouroboros = recommender.get_indexed("MS-P-0004")
    assert ouroboros is not None
    assert {"wired", "wireless"} <= ouroboros.connection_types
    assert ouroboros.dpi_max == 8200
    assert "high_dpi" in ouroboros.spec_traits
    assert "lightweight_spec" not in ouroboros.spec_traits

    # Logitech G930：仅麦克风降噪（noise-canceling microphone），不能误标为降噪耳机
    g930 = recommender.get_indexed("HP-P-0008")
    assert g930 is not None
    assert "microphone" in g930.features
    assert "active_noise_cancelling" not in g930.features
    assert "noise_cancelling" not in g930.features

    # Bose QC20：真正的主动降噪耳机，且保留完整 HTML 实体子串
    qc20 = recommender.get_indexed("HP-P-0059")
    assert qc20 is not None
    assert "active_noise_cancelling" in qc20.features
    assert qc20.trait_evidence["active_noise_cancelling"][0] in qc20.product.description

    # SleepPhones Quiet Lavender：颜色名里的 "Quiet" 绝不能误判为静音
    sleepphones = recommender.get_indexed("HP-P-0173")
    assert sleepphones is not None
    assert "silent" not in sleepphones.spec_traits

    # Corsair Strafe RGB MX Silent：真正有原文静音轴体证据
    strafe = recommender.get_indexed("KB-P-0010")
    assert strafe is not None
    assert "mechanical" in strafe.features
    assert "silent" in strafe.spec_traits

    # Stanton Over-Ear：不能从父级类目 "Over-Ear & On-Ear Headphones" 误判为 on_ear
    stanton = recommender.get_indexed("HP-P-0001")
    assert stanton is not None
    assert "over_ear" in stanton.features
    assert "on_ear" not in stanton.features

    # PSB M4U 2："tri-mode operation" 为音频模式，不能误判为三模无线连接
    psb = recommender.get_indexed("HP-P-0022")
    assert psb is not None
    assert "tri_mode" not in psb.spec_traits

    # Silver Label BSH560：被动降噪仅进 noise_cancelling，绝不误标主动降噪
    bsh560 = recommender.get_indexed("HP-P-0086")
    assert bsh560 is not None
    assert "noise_cancelling" in bsh560.features
    assert "active_noise_cancelling" not in bsh560.features

    # 仅写 rechargeable 而未标具体时长时，不得误判为已核验续航时长；明确写小时数才命中 battery_life
    for rechargeable_only_id in ("HP-P-0012", "HP-P-0038", "MS-P-0042"):
        item = recommender.get_indexed(rechargeable_only_id)
        assert item is not None
        assert "battery_life" not in item.spec_traits
    for with_duration_id in ("MS-P-0004", "MS-P-0080"):
        item = recommender.get_indexed(with_duration_id)
        assert item is not None
        assert "battery_life" in item.spec_traits


@pytest.mark.parametrize(
    "brand_input,expected_key",
    [
        ("罗技", "logitech"),
        ("Logitech", "logitech"),
        ("雷蛇", "razer"),
        ("海盗船", "corsair"),
        ("CORSAIR", "corsair"),
        ("索尼", "sony"),
        ("博士", "bose"),
        ("Bose®", "bose"),
        ("Beats", "beats by dr dre"),
        ("森海塞尔", "sennheiser"),
        ("铁三角", "audio technica"),
        ("赛睿", "steelseries"),
        ("微软", "microsoft"),
        ("苹果", "apple"),
        ("惠普", "hp"),
        ("戴尔", "dell"),
    ],
)
def test_brand_alias_normalization(brand_input, expected_key):
    parsed = parse_presales_constraints(PresalesRecommendQuery(brand=brand_input))
    assert parsed.brand_key == expected_key


# =============================================================================
# 3. 纯函数决策层 decide_presales_action 单元测试
# =============================================================================


@pytest.mark.parametrize(
    "query,strict_count,compare_count,expected_action",
    [
        (PresalesRecommendQuery(query_text="帮我推荐个东西吧"), None, None, "clarify"),
        (
            PresalesRecommendQuery(category="鼠标", query_text="有什么鼠标推荐吗"),
            None,
            None,
            "clarify",
        ),
        (PresalesRecommendQuery(query_text="预算300块以内有什么好用的"), None, None, "clarify"),
        (PresalesRecommendQuery(compare_models=["MS-P-0002"]), None, None, "clarify"),
        (PresalesRecommendQuery(compare_models=["MS-P-0002", "MS-P-0067"]), None, 2, "compare"),
        (
            PresalesRecommendQuery(compare_models=["MS-P-0002", "不存在型号"]),
            None,
            1,
            "no_match_relaxed",
        ),
        (
            PresalesRecommendQuery(query_text="推荐一台2000块以内的显示器"),
            None,
            None,
            "no_match_relaxed",
        ),
        (PresalesRecommendQuery(brand="罗技"), 10, None, "recommend"),
        (
            PresalesRecommendQuery(category="鼠标", brand="罗技", connection="无线"),
            5,
            None,
            "recommend",
        ),
        (
            PresalesRecommendQuery(category="键盘", brand="戴尔", max_budget_cny=50),
            0,
            None,
            "no_match_relaxed",
        ),
    ],
)
def test_decide_presales_action_pure_routing(query, strict_count, compare_count, expected_action):
    decision = decide_presales_action(
        query,
        strict_match_count=strict_count,
        resolved_compare_count=compare_count,
    )
    assert decision.action == expected_action


# =============================================================================
# 4. 口语化澄清（clarify）场景：不倾倒无关商品
# =============================================================================


@pytest.mark.parametrize(
    "query,expected_slot",
    [
        (PresalesRecommendQuery(query_text="最近想买点外设，有啥好推荐的吗"), "category"),
        (PresalesRecommendQuery(category="鼠标", query_text="有什么鼠标推荐吗"), "use_case"),
        (PresalesRecommendQuery(query_text="想入一把键盘，帮我看看"), "use_case"),
        (PresalesRecommendQuery(query_text="有没有耳机推荐呀"), "connection"),
        (PresalesRecommendQuery(query_text="预算三四百块，不知道买啥好"), "category"),
    ],
)
def test_clarify_asks_one_colloquial_question_with_empty_candidates(
    recommender, query, expected_slot
):
    result = recommender.recommend(query)
    assert result.action == "clarify"
    assert result.candidates == []
    assert result.clarifying_question is not None
    assert len(result.clarifying_question) <= 80
    assert expected_slot in result.clarifying_slots


# =============================================================================
# 5. 多约束推荐（recommend）与防幻觉原文证据绑定
# =============================================================================


def test_recommend_colloquial_logitech_office_mouse_with_unverified_silent_and_battery(recommender):
    query = PresalesRecommendQuery(
        query_text="平时上班办公用，想买个罗技无线鼠标，最好静音、续航久一点，300块以内"
    )
    result = recommender.recommend(query)
    assert result.action == "recommend"
    assert 1 <= len(result.candidates) <= 3
    assert result.total_strict_matches >= len(result.candidates)
    assert result.budget_conversion_note is not None
    assert str(CNY_TO_USD_REFERENCE_RATE) in result.budget_conversion_note

    max_usd = round(300 / CNY_TO_USD_REFERENCE_RATE, 2)
    for item in result.candidates:
        assert item.category == "mice"
        assert item.brand == "Logitech"
        assert item.historical_price_usd is not None
        assert item.historical_price_usd <= max_usd
        assert "2016年历史参考价，非当前售价" in item.historical_price_display
        assert "当前售价" in item.unknown_specs_notice and "库存" in item.unknown_specs_notice
        assert item.known_specs_summary
        assert any("静音" in note for note in item.unverified_requirements)
        _assert_quotes_are_verbatim(recommender, item.product_id, item.evidence_quotes)


def test_recommend_high_dpi_gaming_mouse_cites_real_dpi_evidence(recommender):
    query = PresalesRecommendQuery(
        query_text="平时打FPS游戏，想买个高DPI的游戏鼠标，预算50到100美元"
    )
    result = recommender.recommend(query)
    assert result.action == "recommend"
    assert len(result.candidates) == 3
    for item in result.candidates:
        assert item.category == "mice"
        assert item.historical_price_usd is not None
        assert 50.0 <= item.historical_price_usd <= 100.0
        assert any("DPI" in reason for reason in item.matched_reasons)
        assert not item.unverified_requirements
        _assert_quotes_are_verbatim(recommender, item.product_id, item.evidence_quotes)


def test_recommend_active_noise_cancelling_headphones_excludes_mic_only_headsets(recommender):
    query = PresalesRecommendQuery(query_text="经常坐飞机出差，想买个主动降噪的耳机")
    result = recommender.recommend(query)
    assert result.action == "recommend"
    assert len(result.candidates) >= 1
    returned_ids = {item.product_id for item in result.candidates}
    assert "HP-P-0008" not in returned_ids  # Logitech G930 仅有降噪麦克风，绝不能混入
    for item in result.candidates:
        assert item.category == "headphones"
        assert any("主动降噪" in reason for reason in item.matched_reasons)
        _assert_quotes_are_verbatim(recommender, item.product_id, item.evidence_quotes)


def test_recommend_silent_mechanical_keyboard_ranks_real_mx_silent_first(recommender):
    query = PresalesRecommendQuery(query_text="晚上在宿舍码字怕吵，有没有静音一点的机械键盘")
    result = recommender.recommend(query)
    assert result.action == "recommend"
    assert result.candidates[0].product_id == "KB-P-0010"
    assert result.candidates[0].unverified_requirements == []
    assert any("Silent" in q or "noise-reduced" in q for q in result.candidates[0].evidence_quotes)
    # 其余无静音原文记录的机械键盘必须显式标注静音未记载
    for other in result.candidates[1:]:
        assert any("静音" in u for u in other.unverified_requirements)


def test_recommend_bluetooth_headphones_with_structured_cny_budget(recommender):
    query = PresalesRecommendQuery(
        category="耳机",
        connection="蓝牙",
        max_budget_cny=400,
        limit=5,
    )
    result = recommender.recommend(query)
    assert result.action == "recommend"
    assert 1 <= len(result.candidates) <= 5
    assert result.budget_conversion_note is not None
    max_usd = round(400 / CNY_TO_USD_REFERENCE_RATE, 2)
    for item in result.candidates:
        assert item.category == "headphones"
        assert item.historical_price_usd is not None
        assert item.historical_price_usd <= max_usd
        assert any("蓝牙" in reason for reason in item.matched_reasons)
        _assert_quotes_are_verbatim(recommender, item.product_id, item.evidence_quotes)


def test_colloquial_win10_laptop_accessory_query_does_not_misfire_model_or_category(recommender):
    query = PresalesRecommendQuery(query_text="我用的是Win10笔记本，平时办公想配个无线鼠标")
    result = recommender.recommend(query)
    assert result.action == "recommend"
    assert len(result.candidates) == 3
    assert all(item.category == "mice" for item in result.candidates)


def test_arbitrary_unrecorded_use_cases_are_flagged_as_unverified(recommender):
    query = PresalesRecommendQuery(
        category="键盘",
        use_cases=["机械", "热插拔", "无线充电", "自带小屏幕"],
        limit=2,
    )
    result = recommender.recommend(query)
    assert result.action == "recommend"
    assert len(result.candidates) == 2
    for item in result.candidates:
        assert any("热插拔" in u for u in item.unverified_requirements)
        assert any("无线充电" in u for u in item.unverified_requirements)
        assert any("自带小屏幕" in u for u in item.unverified_requirements)


def test_recommendation_ranking_is_deterministic(recommender):
    query = PresalesRecommendQuery(
        category="鼠标", brand="罗技", connection="无线", max_budget_usd=80, limit=5
    )
    first = recommender.recommend(query).model_dump(mode="json")
    second = recommender.recommend(query).model_dump(mode="json")
    assert first == second


# =============================================================================
# 6. 横向对比（compare）：按型号严格隔离，绝不跨型号混合参数
# =============================================================================


def test_compare_three_logitech_mice_keeps_specs_strictly_isolated(recommender):
    query = PresalesRecommendQuery(compare_models=["MS-P-0002", "罗技 M535", "G502"])
    result = recommender.recommend(query)
    assert result.action == "compare"
    assert result.unresolved_compare_models == []
    ids = [c.product_id for c in result.candidates]
    assert ids == ["MS-P-0002", "MS-P-0067", "MS-P-0076"]

    rows_by_dim = {row.dimension: row.values for row in result.comparison_rows}
    for required_dim in (
        "品牌",
        "品类",
        "2016年历史参考价",
        "连接方式（原文证据）",
        "核心特性（原文证据）",
        "未记载/未知字段",
    ):
        assert required_dim in rows_by_dim
        assert set(rows_by_dim[required_dim].keys()) == set(ids)

    # 严格验证三款参数互不串台
    assert "wireless USB connectivity" in rows_by_dim["连接方式（原文证据）"]["MS-P-0002"]
    assert "Bluetooth" not in rows_by_dim["连接方式（原文证据）"]["MS-P-0002"]
    assert "Bluetooth" in rows_by_dim["连接方式（原文证据）"]["MS-P-0067"]
    assert "20 ips" not in rows_by_dim["已知参数摘要"]["MS-P-0067"]
    assert "RGB" not in rows_by_dim["核心特性（原文证据）"]["MS-P-0002"]
    assert "RGB" in rows_by_dim["核心特性（原文证据）"]["MS-P-0076"]
    assert "DPI switching" in rows_by_dim["已知参数摘要"]["MS-P-0076"]
    assert "DPI" not in rows_by_dim["已知参数摘要"]["MS-P-0002"]
    assert "2016年历史参考价" in rows_by_dim["2016年历史参考价"]["MS-P-0002"]


def test_compare_inferred_from_colloquial_chinese_query_text(recommender):
    query = PresalesRecommendQuery(query_text="帮我对比一下罗技M185和罗技M535，平时办公哪个合适")
    result = recommender.recommend(query)
    assert result.action == "compare"
    assert [c.product_id for c in result.candidates] == ["MS-P-0002", "MS-P-0067"]
    assert len(result.comparison_rows) >= 6


def test_compare_with_missing_model_never_fabricates_specs(recommender):
    query = PresalesRecommendQuery(compare_models=["MS-P-0002", "不存在的超级鼠标X999"])
    result = recommender.recommend(query)
    assert result.action == "no_match_relaxed"
    assert result.unresolved_compare_models == ["不存在的超级鼠标X999"]
    assert any("不存在的超级鼠标X999" in u for u in result.unmet_constraints)
    assert [c.product_id for c in result.candidates] == ["MS-P-0002"]


def test_compare_three_with_one_missing_still_compares_two_valid_honestly(recommender):
    query = PresalesRecommendQuery(compare_models=["MS-P-0002", "MS-P-0067", "幽灵型号999"])
    result = recommender.recommend(query)
    assert result.action == "compare"
    assert [c.product_id for c in result.candidates] == ["MS-P-0002", "MS-P-0067"]
    assert result.unresolved_compare_models == ["幽灵型号999"]


# =============================================================================
# 7. 无严格匹配透明放宽（no_match_relaxed）
# =============================================================================


@pytest.mark.parametrize(
    "query,expected_category,expected_unmet_keyword",
    [
        (
            PresalesRecommendQuery(query_text="想买戴尔无线机械键盘，50块以内"),
            "keyboards",
            "Dell",
        ),
        (
            PresalesRecommendQuery(query_text="给我来个10块钱以内的雷蛇无线游戏鼠标"),
            "mice",
            "低于同类最低",
        ),
        (
            PresalesRecommendQuery(query_text="晚上宿舍用不想吵室友，有什么静音鼠标推荐吗"),
            "mice",
            "静音",
        ),
        (
            PresalesRecommendQuery(category="键盘", brand="苹果", use_cases=["机械"]),
            "keyboards",
            "Apple",
        ),
    ],
)
def test_no_match_relaxed_reports_unmet_constraints_and_transparent_gaps(
    recommender, query, expected_category, expected_unmet_keyword
):
    result = recommender.recommend(query)
    assert result.action == "no_match_relaxed"
    assert result.total_strict_matches == 0
    assert result.unmet_constraints
    assert any(expected_unmet_keyword in u for u in result.unmet_constraints)
    assert 1 <= len(result.candidates) <= 3
    for item in result.candidates:
        assert item.category == expected_category
        assert item.relaxed_gaps
        assert "2016年历史参考价，非当前售价" in item.historical_price_display
        _assert_quotes_are_verbatim(recommender, item.product_id, item.evidence_quotes)


def test_unsupported_category_returns_no_match_relaxed_with_empty_candidates(recommender):
    query = PresalesRecommendQuery(query_text="有没有2000块以内的4K显示器推荐呀")
    result = recommender.recommend(query)
    assert result.action == "no_match_relaxed"
    assert result.candidates == []
    assert any("显示器" in u for u in result.unmet_constraints)
    assert any("耳机、鼠标、键盘" in u for u in result.unmet_constraints)


# =============================================================================
# 8. 独立审查回归测试（覆盖被动降噪、续航边界、品牌级对比防误触发、口语预算与中文相邻型号识别）
# =============================================================================


def test_passive_nc_excluded_from_active_nc_recommendations(recommender):
    result = recommender.recommend(
        PresalesRecommendQuery(query_text="坐地铁想买主动降噪耳机", limit=5)
    )
    assert result.action == "recommend"
    returned_ids = {item.product_id for item in result.candidates}
    assert "HP-P-0086" not in returned_ids
    for item in result.candidates:
        assert "active_noise_cancelling" in recommender.get_indexed(item.product_id).features


def test_rechargeable_only_items_flag_battery_life_as_unverified(recommender):
    result = recommender.recommend(
        PresalesRecommendQuery(
            category="鼠标",
            brand="罗技",
            connection="蓝牙",
            use_cases=["便携", "长续航"],
            limit=5,
        )
    )
    assert result.action == "recommend"
    t630 = next((c for c in result.candidates if c.product_id == "MS-P-0042"), None)
    assert t630 is not None
    assert any("续航" in u for u in t630.unverified_requirements)
    assert "续航" in t630.unknown_specs_notice


def test_brand_only_comparison_never_picks_arbitrary_models(recommender):
    text_res = recommender.recommend(PresalesRecommendQuery(query_text="罗技鼠标和雷蛇鼠标哪个好"))
    assert text_res.action != "compare"

    explicit_res = recommender.recommend(PresalesRecommendQuery(compare_models=["罗技", "雷蛇"]))
    assert explicit_res.action == "no_match_relaxed"
    assert explicit_res.unresolved_compare_models == ["罗技", "雷蛇"]


@pytest.mark.parametrize(
    "query_text,expected_min,expected_max",
    [
        ("预算50到100美元的游戏鼠标", 50.0, 100.0),
        ("不超过2款，50美元以内的鼠标", None, 50.0),
        ("至少20美元不超过50美元的鼠标", 20.0, 50.0),
        ("至少100块不超过300块的无线鼠标", round(100 / 7.2, 2), round(300 / 7.2, 2)),
        ("不超过2把，300块以内的机械键盘", None, round(300 / 7.2, 2)),
    ],
)
def test_colloquial_chinese_budget_parsing_edges(
    recommender, query_text, expected_min, expected_max
):
    parsed = parse_presales_constraints(PresalesRecommendQuery(query_text=query_text))
    assert parsed.min_budget_usd == expected_min
    assert parsed.max_budget_usd == expected_max
    result = recommender.recommend(PresalesRecommendQuery(query_text=query_text))
    assert result.action in {"recommend", "no_match_relaxed"}


def test_model_hint_adjacent_to_chinese_chars_and_unmatched_model_gap(recommender):
    by_id = recommender.recommend(PresalesRecommendQuery(query_text="想了解下MS-P-0002这款鼠标"))
    assert by_id.action == "recommend"
    assert [c.product_id for c in by_id.candidates] == ["MS-P-0002"]

    by_model = recommender.recommend(PresalesRecommendQuery(query_text="帮我看看罗技M185无线鼠标"))
    assert by_model.action == "recommend"
    assert [c.product_id for c in by_model.candidates] == ["MS-P-0002"]

    non_model = parse_presales_constraints(
        PresalesRecommendQuery(query_text="平时用Office365办公，预算CNY300无线鼠标")
    )
    assert non_model.model_hint is None

    missing_model = recommender.recommend(
        PresalesRecommendQuery(query_text="想买罗技MX9999无线鼠标")
    )
    assert missing_model.action == "no_match_relaxed"
    assert any("MX9999" in u for u in missing_model.unmet_constraints)
    assert missing_model.candidates
    for item in missing_model.candidates:
        assert any("MX9999" in g for g in item.relaxed_gaps)


# =============================================================================
# 9. P1-4 & P1-7 真实 Chrome QA 回归：品牌排除与连接方式否定硬约束
# =============================================================================


def test_p1_4_brand_negation_wireless_keyboard_under_200_cny_never_returns_logitech(recommender):
    query = PresalesRecommendQuery(query_text="我想买把无线键盘，200块以内，不要罗技的。")
    parsed = parse_presales_constraints(query, known_brands=recommender._known_brands)
    assert parsed.category == "keyboards"
    assert parsed.brand_key is None
    assert parsed.excluded_brand_keys == ("logitech",)
    assert parsed.connections == ("wireless",)
    assert parsed.max_budget_usd == round(200 / CNY_TO_USD_REFERENCE_RATE, 2)

    result = recommender.recommend(query)
    assert result.action == "recommend"
    assert result.candidates
    assert all(item.category == "keyboards" for item in result.candidates)
    assert all(item.brand != "Logitech" for item in result.candidates)
    assert any(item.product_id == "KB-P-0030" for item in result.candidates)
    assert result.applied_constraints["excluded_brands"] == ["Logitech"]
    for item in result.candidates:
        assert item.historical_price_usd is not None
        assert item.historical_price_usd <= parsed.max_budget_usd
        _assert_quotes_are_verbatim(recommender, item.product_id, item.evidence_quotes)


def test_p1_4_brand_negation_wireless_mouse_under_300_cny_and_multi_brand_phrases(recommender):
    mouse_res = recommender.recommend(
        PresalesRecommendQuery(query_text="给我推荐个无线鼠标，不要罗技，300以内。")
    )
    assert mouse_res.action == "recommend"
    assert mouse_res.candidates
    assert all(item.category == "mice" for item in mouse_res.candidates)
    assert all(item.brand != "Logitech" for item in mouse_res.candidates)
    assert all(
        item.historical_price_usd is not None
        and item.historical_price_usd <= round(300 / CNY_TO_USD_REFERENCE_RATE, 2)
        for item in mouse_res.candidates
    )

    for text, expected_excluded in [
        ("别推荐雷蛇和罗技，帮我挑个游戏鼠标", {"razer", "logitech"}),
        ("想买无线鼠标，不要罗技、微软，预算300块", {"logitech", "microsoft"}),
        ("除了罗技以外，有没有300块以内的无线鼠标", {"logitech"}),
        ("罗技不要，给我推荐个300块以内的无线鼠标", {"logitech"}),
        ("不想买罗技的无线鼠标，300以内", {"logitech"}),
        ("wireless mouse under 40 usd, no logitech", {"logitech"}),
    ]:
        parsed = parse_presales_constraints(
            PresalesRecommendQuery(query_text=text),
            known_brands=recommender._known_brands,
        )
        assert set(parsed.excluded_brand_keys) == expected_excluded
        assert parsed.brand_key is None
        res = recommender.recommend(PresalesRecommendQuery(query_text=text))
        assert res.action == "recommend"
        assert res.candidates
        for item in res.candidates:
            indexed = recommender.get_indexed(item.product_id)
            assert indexed is not None
            assert indexed.brand_key not in expected_excluded


def test_p1_4_brand_negation_with_positive_brand_and_misfilled_llm_args(recommender):
    # 排除罗技同时指定惠普：两者均可生效
    combo = recommender.recommend(
        PresalesRecommendQuery(query_text="别给我推荐罗技的，想看看惠普无线鼠标")
    )
    assert combo.action == "recommend"
    assert combo.candidates
    assert all(item.brand == "HP" for item in combo.candidates)

    # 即使模型误把被否定品牌填进 brand 或 use_cases，也以原文否定为准，绝不反转成推荐罗技
    misfilled_brand = recommender.recommend(
        PresalesRecommendQuery(
            category="键盘",
            brand="罗技",
            connection="无线",
            max_budget_cny=200,
            query_text="我想买把无线键盘，200块以内，不要罗技的。",
        )
    )
    assert misfilled_brand.action == "recommend"
    assert misfilled_brand.candidates
    assert all(item.brand != "Logitech" for item in misfilled_brand.candidates)
    assert any(item.product_id == "KB-P-0030" for item in misfilled_brand.candidates)

    neg_in_brand = recommender.recommend(
        PresalesRecommendQuery(category="鼠标", brand="不要罗技", connection="无线")
    )
    assert neg_in_brand.action == "recommend"
    assert all(item.brand != "Logitech" for item in neg_in_brand.candidates)

    neg_in_use_cases = parse_presales_constraints(
        PresalesRecommendQuery(category="鼠标", use_cases=["不要罗技", "办公"]),
        known_brands=recommender._known_brands,
    )
    assert neg_in_use_cases.excluded_brand_keys == ("logitech",)
    assert neg_in_use_cases.raw_unmatched_use_cases == ()

    # 防误判：正向品牌+“不超过预算”或“不要有线”绝不误排除正向品牌
    positive_logi = parse_presales_constraints(
        PresalesRecommendQuery(query_text="预算不超过300块的罗技无线鼠标"),
        known_brands=recommender._known_brands,
    )
    assert positive_logi.brand_key == "logitech"
    assert positive_logi.excluded_brand_keys == ()

    logi_no_wired = parse_presales_constraints(
        PresalesRecommendQuery(query_text="我想买罗技鼠标，不要有线的"),
        known_brands=recommender._known_brands,
    )
    assert logi_no_wired.brand_key == "logitech"
    assert logi_no_wired.excluded_brand_keys == ()
    assert logi_no_wired.excluded_connections == ("wired",)


def test_p1_4_brand_exclusion_is_hard_constraint_in_relaxed_and_zero_candidate_paths(recommender):
    # 预算过低进入 no_match_relaxed 时，也绝不能违规推荐罗技
    relaxed = recommender.recommend(
        PresalesRecommendQuery(query_text="我想买把无线键盘，50块以内，不要罗技的。")
    )
    assert relaxed.action == "no_match_relaxed"
    assert relaxed.candidates
    assert all(item.brand != "Logitech" for item in relaxed.candidates)

    # 显式冲突 brand="罗技" + excluded_brands=["罗技"]：严格执行排除，绝不返回罗技
    conflict = recommender.recommend(
        PresalesRecommendQuery(category="键盘", brand="罗技", excluded_brands=["罗技"])
    )
    assert conflict.action == "no_match_relaxed"
    assert all(item.brand != "Logitech" for item in conflict.candidates)
    assert any("冲突" in u for u in conflict.unmet_constraints)

    # 若排除后池中无任何商品，必须坦诚返回空候选，绝不退回被排除品牌
    only_logitech = [
        item.product
        for item in recommender._indexed
        if item.product.category == "keyboards" and item.brand_key == "logitech"
    ]
    small_recommender = ProductRecommender(only_logitech)
    empty_res = small_recommender.recommend(
        PresalesRecommendQuery(query_text="我想买把无线键盘，不要罗技的")
    )
    assert empty_res.action == "no_match_relaxed"
    assert empty_res.candidates == []
    assert any("Logitech" in u for u in empty_res.unmet_constraints)


def test_p1_7_connection_negation_wired_only_mouse_under_100_cny(recommender):
    query = PresalesRecommendQuery(
        query_text="我想买个鼠标，别给我推荐无线的，只要有线，预算100块。"
    )
    parsed = parse_presales_constraints(query, known_brands=recommender._known_brands)
    assert parsed.category == "mice"
    assert parsed.connections == ("wired",)
    assert parsed.excluded_connections == ("wireless",)
    assert parsed.max_budget_usd == round(100 / CNY_TO_USD_REFERENCE_RATE, 2)

    decision = decide_presales_action(query, strict_match_count=2)
    assert decision.resolved_connections == ["wired"]
    assert decision.excluded_connections == ["wireless"]

    result = recommender.recommend(query)
    assert result.action == "recommend"
    assert result.candidates
    assert result.applied_constraints["connections"] == ["wired"]
    assert result.applied_constraints["excluded_connections"] == ["wireless"]
    for item in result.candidates:
        indexed = recommender.get_indexed(item.product_id)
        assert indexed is not None
        assert "wired" in indexed.connection_types
        assert "wireless" not in indexed.connection_types
        assert "bluetooth" not in indexed.connection_types
        assert item.historical_price_usd is not None
        assert item.historical_price_usd <= parsed.max_budget_usd
        _assert_quotes_are_verbatim(recommender, item.product_id, item.evidence_quotes)


def test_p1_7_connection_negation_variants_dual_mode_exclusion_and_relaxed_hard_guard(recommender):
    # 排除蓝牙但允许 2.4G 无线
    no_bt = recommender.recommend(
        PresalesRecommendQuery(query_text="别推荐蓝牙的，给我看看2.4G无线鼠标，300块以内")
    )
    assert no_bt.action == "recommend"
    assert no_bt.candidates
    for item in no_bt.candidates:
        indexed = recommender.get_indexed(item.product_id)
        assert indexed is not None
        assert "wireless" in indexed.connection_types
        assert "bluetooth" not in indexed.connection_types

    # 排除有线（支持后置否定与英文表达）
    for text in (
        "只要有线鼠标，无线不要",
        "wired mouse, non-wireless, under 20 usd",
        "不要无线的，也不要蓝牙的，只要有线鼠标",
    ):
        parsed = parse_presales_constraints(PresalesRecommendQuery(query_text=text))
        assert parsed.connections == ("wired",)
        assert "wireless" in parsed.excluded_connections

    # 模型误填 connection="无线" 且原文说“别给我推荐无线的，只要有线”，以否定为准
    misfilled_conn = recommender.recommend(
        PresalesRecommendQuery(
            category="鼠标",
            connection="无线",
            max_budget_cny=100,
            query_text="我想买个鼠标，别给我推荐无线的，只要有线，预算100块。",
        )
    )
    assert misfilled_conn.action == "recommend"
    for item in misfilled_conn.candidates:
        indexed = recommender.get_indexed(item.product_id)
        assert indexed is not None
        assert "wireless" not in indexed.connection_types

    # 双模有线/无线鼠标（MS-P-0004）在排除无线时绝不得混入
    no_dual = recommender.recommend(
        PresalesRecommendQuery(
            category="鼠标",
            connection="有线",
            excluded_connections=["wireless"],
            use_cases=["游戏", "高DPI"],
            limit=5,
        )
    )
    assert "MS-P-0004" not in {c.product_id for c in no_dual.candidates}
    for item in no_dual.candidates:
        indexed = recommender.get_indexed(item.product_id)
        assert indexed is not None
        assert "wireless" not in indexed.connection_types

    # 预算过低进入 no_match_relaxed 时，也绝不能返回无线鼠标
    relaxed_wired = recommender.recommend(
        PresalesRecommendQuery(query_text="我想买个鼠标，别给我推荐无线的，只要有线，预算10块。")
    )
    assert relaxed_wired.action == "no_match_relaxed"
    assert relaxed_wired.candidates
    for item in relaxed_wired.candidates:
        indexed = recommender.get_indexed(item.product_id)
        assert indexed is not None
        assert "wireless" not in indexed.connection_types

    # 同时排除无线与有线后无已核验候选，必须坦诚返回空候选，绝不违背排除规则
    impossible = recommender.recommend(
        PresalesRecommendQuery(
            category="鼠标",
            excluded_connections=["wireless", "wired"],
        )
    )
    assert impossible.action == "no_match_relaxed"
    assert impossible.candidates == []
    assert any("无线连接" in u and "有线连接" in u for u in impossible.unmet_constraints)


def test_p1_4_and_p1_7_comma_contrast_clauses_preserve_wanted_brand_and_connection(recommender):
    # 1) 连接方式逗号转折：“不要无线，有线就行” 绝不能把有线一并排除
    conn_contrast_1 = recommender.recommend(
        PresalesRecommendQuery(query_text="我想买个鼠标，不要无线，有线就行，预算100块。")
    )
    assert conn_contrast_1.action == "recommend"
    assert conn_contrast_1.applied_constraints["connections"] == ["wired"]
    assert conn_contrast_1.applied_constraints["excluded_connections"] == ["wireless"]
    assert conn_contrast_1.candidates
    for item in conn_contrast_1.candidates:
        indexed = recommender.get_indexed(item.product_id)
        assert indexed is not None
        assert "wired" in indexed.connection_types
        assert "wireless" not in indexed.connection_types

    # 2) 连接方式后置否定逗号转折：“我要有线，无线不要”
    conn_contrast_2 = parse_presales_constraints(
        PresalesRecommendQuery(query_text="我要有线，无线不要，给我挑个鼠标"),
        known_brands=recommender._known_brands,
    )
    assert conn_contrast_2.connections == ("wired",)
    assert conn_contrast_2.excluded_connections == ("wireless",)

    # 3) 品牌逗号转折：“不要罗技，雷蛇就行” / “不要罗技，索尼的可以”
    brand_contrast_1 = parse_presales_constraints(
        PresalesRecommendQuery(query_text="我想买个游戏鼠标，不要罗技，雷蛇就行"),
        known_brands=recommender._known_brands,
    )
    assert brand_contrast_1.excluded_brand_keys == ("logitech",)
    assert brand_contrast_1.brand_key == "razer"
    razer_res = recommender.recommend(
        PresalesRecommendQuery(query_text="我想买个游戏鼠标，不要罗技，雷蛇就行")
    )
    assert razer_res.action == "recommend"
    assert razer_res.candidates
    assert all(item.brand == "Razer" for item in razer_res.candidates)

    brand_contrast_2 = parse_presales_constraints(
        PresalesRecommendQuery(query_text="想买个降噪耳机，不要罗技，索尼的可以"),
        known_brands=recommender._known_brands,
    )
    assert brand_contrast_2.excluded_brand_keys == ("logitech",)
    assert brand_contrast_2.brand_key == "sony"

    # 4) 品牌后置否定逗号转折：“我要雷蛇，罗技不要”
    brand_contrast_3 = parse_presales_constraints(
        PresalesRecommendQuery(query_text="我要雷蛇，罗技不要，推荐个鼠标"),
        known_brands=recommender._known_brands,
    )
    assert brand_contrast_3.excluded_brand_keys == ("logitech",)
    assert brand_contrast_3.brand_key == "razer"

    # 5) 纯逗号品牌排除清单（句末/标点收尾）仍可同时排除多个品牌
    comma_list_ex = parse_presales_constraints(
        PresalesRecommendQuery(query_text="给我推荐个无线鼠标，不要罗技，雷蛇"),
        known_brands=recommender._known_brands,
    )
    assert set(comma_list_ex.excluded_brand_keys) == {"logitech", "razer"}
    assert comma_list_ex.brand_key is None

    comma_list_mid = parse_presales_constraints(
        PresalesRecommendQuery(query_text="不要罗技，雷蛇，预算300以内的无线鼠标"),
        known_brands=recommender._known_brands,
    )
    assert set(comma_list_mid.excluded_brand_keys) == {"logitech", "razer"}
    assert comma_list_mid.brand_key is None
