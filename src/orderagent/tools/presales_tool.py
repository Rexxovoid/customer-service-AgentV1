from langchain.tools import tool
from langchain_core.tools import BaseTool

from orderagent.repositories.product_recommender import (
    _OPEN_PREF_RE,
    _RE_EXCLUDE_PASSIVE_NC,
    _SOFT_SCENE_CONTEXT_RE,
    _WEAR_STYLE_FEATURES,
    FEATURE_QUERY_ALIASES,
    ProductRecommender,
    _contains_term,
    _extract_negated_wear_styles,
    _mask_indifferent_connections,
    _mask_indifferent_wear_styles,
)
from orderagent.repositories.product_repository import JsonProductRepository
from orderagent.schemas.order_schema import ToolResult
from orderagent.schemas.product_schema import PresalesRecommendQuery


def _wear_keys_in_use_case(text: str) -> set[str]:
    """返回单个 use_cases 词条中正向命中的佩戴方式集合（已排除被动隔音否定、任选与否定短语）。"""
    lowered = _RE_EXCLUDE_PASSIVE_NC.sub(" ", text.casefold())
    _, after_indiff = _mask_indifferent_wear_styles(lowered)
    _, after_neg = _extract_negated_wear_styles(after_indiff)
    return {
        wear_key
        for wear_key in _WEAR_STYLE_FEATURES
        if any(_contains_term(after_neg, alias) for alias in FEATURE_QUERY_ALIASES[wear_key])
    }


def _normalize_presales_query(arguments: PresalesRecommendQuery) -> PresalesRecommendQuery:
    """在工具入口清洗通勤背景、任选戴法/连接与冲突佩戴词条，防止模型将其转为多余硬过滤条件。"""
    if not arguments.use_cases:
        return arguments
    negated_wears_in_query: set[str] = set()
    if arguments.query_text:
        passive_masked_q = _RE_EXCLUDE_PASSIVE_NC.sub(" ", arguments.query_text.casefold())
        _, masked_q = _mask_indifferent_wear_styles(passive_masked_q)
        neg_list, _ = _extract_negated_wear_styles(masked_q)
        negated_wears_in_query = set(neg_list)

    cleaned_use_cases: list[str] = []
    for uc in arguments.use_cases:
        stripped = uc.strip()
        if not stripped:
            continue
        if _SOFT_SCENE_CONTEXT_RE.fullmatch(stripped):
            continue
        lowered = stripped.casefold()
        wear_indiff, wear_rem = _mask_indifferent_wear_styles(lowered)
        conn_indiff, conn_rem = _mask_indifferent_connections(wear_rem)
        if (wear_indiff or conn_indiff or _OPEN_PREF_RE.fullmatch(lowered)) and not conn_rem.strip(
            " ，,。！？!?;；/、"
        ):
            continue
        uc_wears = _wear_keys_in_use_case(stripped)
        if uc_wears and uc_wears <= negated_wears_in_query:
            continue
        cleaned_use_cases.append(stripped)

    # 若清洗后 use_cases 中仍同时存在多种互斥佩戴方式（如同时填了头戴式与入耳式），移除冲突佩戴词条
    wear_union: set[str] = set()
    for uc in cleaned_use_cases:
        wear_union |= _wear_keys_in_use_case(uc)
    if len(wear_union) >= 2:
        cleaned_use_cases = [uc for uc in cleaned_use_cases if not _wear_keys_in_use_case(uc)]

    if cleaned_use_cases == arguments.use_cases:
        return arguments
    return arguments.model_copy(update={"use_cases": cleaned_use_cases})


class PresalesRecommendTool:
    """组织售前多约束选品、澄清与对比结果，并提供官方LangChain工具入口。"""

    name = "recommend_products"
    description = (
        "当用户寻求购物建议、按场景/预算/连接方式/品牌挑选耳机/鼠标/键盘，"
        "或要求对2至4款型号做横向对比时调用，公开只读，无需订单号。"
        "按需提取category、brand、excluded_brands、connection、excluded_connections、use_cases、"
        "min/max_budget_usd或min/max_budget_cny、query_text、compare_models、limit(1-5)；"
        "禁止传user_id或其他额外字段。"
        "用户说不要/别推荐/排除某品牌或连接方式（如不要罗技、别推荐无线的）时，"
        "必须填入excluded_brands/excluded_connections，绝不能填入brand或connection。"
        "用户明确要求“主动降噪/ANC”或排除“被动隔音/光靠耳塞堵住声音的不算”时，"
        "use_cases必须填入“主动降噪”（禁止简写为“降噪”）并原样保留query_text，避免混入仅被动隔音款式。"
        "仅当用户明确要求入耳式/头戴式/压耳式或明确要求便携/轻巧时才在use_cases填入佩戴方式或便携；"
        "禁止把“上班/通勤/地铁/上下班”等使用场景转为“办公/人体工学”或“便携/轻巧”，"
        "禁止把“头戴入耳都行/戴法不限/不是非要入耳，头戴也可以”等任选或不限表达同时填入“头戴式”和“入耳式”，"
        "禁止把用户否定的佩戴方式（如“不要头戴的了”）填入use_cases（应原样保留query_text并仅填正向需求如“入耳式”），"
        "禁止把“光靠耳塞堵住声音的不算/被动隔音不算/别的都无所谓”中的“耳塞”误填为“入耳式”。"
        "改预算或放宽戴法的追问轮（如“八百以内哈，降噪还得有”“不限定戴法”）必须继续保留“主动降噪”，"
        "用户希望推荐几款、换副耳机或声明“头戴入耳都行/戴法不限/别的都无所谓”时（含追问轮）建议传limit=5以完整展示所有严格匹配款式。"
        "严格遵循返回action：clarify时先按clarifying_question单轮澄清再筛选；"
        "recommend时仅依据matched_reasons、evidence_quotes和known_specs_summary推荐；"
        "耳机佩戴方式须严格遵循候选中的form_factor与form_factor_display，"
        "禁止将入耳式/耳塞式（in_ear/earbud）误描述为头戴式，未标注时须如实说明未记载；"
        "compare时按product_id隔离展示comparison_rows，禁止跨型号拼接参数；"
        "no_match_relaxed时先说明unmet_constraints，再说明放宽候选的relaxed_gaps（若候选为空则如实告知）。"
        "unverified_requirements与未记载参数(如DPI/静音/续航/回报率)必须如实说明未知，"
        "空证据分组不代表不支持；所列价格均为2016年历史参考价，当前售价和库存未知。"
        "查单个已知型号详情或历史参考价用query_products（两者均返回一致的2016年历史参考价）；"
        "查已购订单用query_order；实际设备故障排查必须用query_quality_support，"
        "退货用handle_return，本工具不处理售后。"
    )

    def __init__(self, recommender: ProductRecommender | JsonProductRepository):
        """注入只读推荐引擎或复用既有商品仓储，避免重复读取本地商品目录。"""
        if isinstance(recommender, JsonProductRepository):
            self.recommender = ProductRecommender.from_repository(recommender)
        else:
            self.recommender = recommender

    def execute(self, arguments: PresalesRecommendQuery) -> ToolResult:
        """执行确定性售前选品、澄清、对比或透明放宽兜底，并返回统一ToolResult。"""
        normalized = _normalize_presales_query(arguments)
        recommendation = self.recommender.recommend(normalized)
        return ToolResult(ok=True, data=recommendation.model_dump(mode="json"))

    def as_langchain_tool(self) -> BaseTool:
        """用官方@tool装饰器声明严格参数结构与artifact输出，生成可注册工具。"""

        @tool(
            self.name,
            description=self.description,
            args_schema=PresalesRecommendQuery,
            response_format="content_and_artifact",
        )
        def recommend_products(
            category: str | None = None,
            brand: str | None = None,
            excluded_brands: list[str] | None = None,
            connection: str | None = None,
            excluded_connections: list[str] | None = None,
            use_cases: list[str] | None = None,
            min_budget_usd: float | None = None,
            max_budget_usd: float | None = None,
            min_budget_cny: float | None = None,
            max_budget_cny: float | None = None,
            query_text: str | None = None,
            compare_models: list[str] | None = None,
            limit: int = 3,
        ) -> tuple[str, dict]:
            """将售前导购结果同时转换为模型可读JSON和结构化artifact。"""
            query = PresalesRecommendQuery(
                category=category,
                brand=brand,
                excluded_brands=excluded_brands or [],
                connection=connection,
                excluded_connections=excluded_connections or [],
                use_cases=use_cases or [],
                min_budget_usd=min_budget_usd,
                max_budget_usd=max_budget_usd,
                min_budget_cny=min_budget_cny,
                max_budget_cny=max_budget_cny,
                query_text=query_text,
                compare_models=compare_models or [],
                limit=limit,
            )
            result = self.execute(query)
            return result.model_dump_json(), result.model_dump(mode="json")

        return recommend_products
