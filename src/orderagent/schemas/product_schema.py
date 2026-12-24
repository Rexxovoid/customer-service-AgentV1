from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CNY_TO_USD_REFERENCE_RATE = 7.2
HISTORICAL_PRICE_NOTICE = "2016年历史参考价，非当前售价"
DEFAULT_UNKNOWN_SPECS_NOTICE = "当前售价、库存及未记载参数如DPI/回报率/续航均为未知"
CATALOG_PRICE_AND_STOCK_NOTICE = (
    "商品资料来自2016年历史目录，所列价格均为2016年历史参考价，非当前售价；"
    "当前售价、库存及未记载参数均未知。"
)


class ProductQuery(BaseModel):
    """商品实体关键词参数，不接受身份信息或其他额外字段。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    query: str = Field(
        min_length=1,
        max_length=200,
        description="品类、品牌、型号、商品名称或ID，例如鼠标、罗技 M185、MS-P-0002。",
    )


class ParameterEvidence(BaseModel):
    """商品参数的原文证据分组；空分组不能解释为商品不支持该功能。"""

    evidence: list[str]
    note: str
    complete: bool = False


class ProductSource(BaseModel):
    """商品资料的来源标识与可追溯链接。"""

    source_id: str
    url: str


class HistoricalPrice(BaseModel):
    """2016年历史目录参考标价，绝非当前售价或库存信息。"""

    amount: float = Field(gt=0)
    currency: str = Field(default="USD", min_length=1)
    is_current: bool = False


def format_historical_price_fields(
    price: HistoricalPrice | float | None,
    *,
    show_cny_approx: bool = False,
) -> tuple[float | None, float | None, str]:
    """统一格式化2016年历史参考价，返回 (usd, cny_approx, display)。"""
    if price is None:
        return None, None, "2016年历史参考价未记载（当前售价及库存未知）"
    if isinstance(price, HistoricalPrice):
        amount = float(price.amount)
        currency = price.currency.strip().upper()
    else:
        amount = float(price)
        currency = "USD"
    if currency != "USD":
        return None, None, f"{amount:.2f} {currency}（{HISTORICAL_PRICE_NOTICE}）"
    cny_approx = round(amount * CNY_TO_USD_REFERENCE_RATE, 2)
    if show_cny_approx:
        display = f"{amount:.2f} USD（约合人民币 {cny_approx:.0f} 元；{HISTORICAL_PRICE_NOTICE}）"
    else:
        display = f"{amount:.2f} USD（{HISTORICAL_PRICE_NOTICE}）"
    return amount, cny_approx, display


class StoredProduct(BaseModel):
    """仅保留商品查询所需字段，不将归档文本和图片等原始信息传给模型。"""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    brand: str = Field(min_length=1)
    model: str = Field(min_length=1)
    category: Literal["mice", "keyboards", "headphones"]
    category_name: str
    source_sku: str
    description: str
    evidence_groups: dict[str, ParameterEvidence]
    source: ProductSource
    source_last_updated: str
    current_price: dict[str, Any] | None = None
    stock: Any = None
    # 供售前推荐引擎建立结构化索引使用；序列化给既有 query_products 时默认排除，保持 100% 向后兼容。
    source_categories: list[str] = Field(default_factory=list, exclude=True)
    historical_price: HistoricalPrice | None = Field(default=None, exclude=True)


class PresalesRecommendQuery(BaseModel):
    """售前多约束选品、澄清与对比查询参数，不接受身份信息或其他额外字段。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    category: str | None = Field(
        default=None,
        max_length=64,
        description="目标品类，支持中英文别名：鼠标/mice、键盘/keyboards、耳机/headphones。",
    )
    brand: str | None = Field(
        default=None,
        max_length=80,
        description="偏好品牌，支持中英文别名，如罗技/Logitech、雷蛇/Razer、索尼/Sony、Bose等。",
    )
    excluded_brands: list[str] = Field(
        default_factory=list,
        max_length=10,
        description=(
            "需要排除的品牌列表，支持中英文别名，如['罗技']、['Logitech', 'Razer']。"
            "用户表示不要/别推荐/排除某品牌时必须填入此字段，禁止填入brand。"
        ),
    )
    connection: str | None = Field(
        default=None,
        max_length=64,
        description="连接方式要求，如无线/wireless、蓝牙/bluetooth、有线/wired/USB。",
    )
    excluded_connections: list[str] = Field(
        default_factory=list,
        max_length=4,
        description=(
            "需要排除的连接方式列表，如['wireless']、['无线']、['bluetooth']、['wired']。"
            "用户表示不要无线/别推荐蓝牙/不要有线时必须填入此字段，禁止填入connection。"
        ),
    )
    use_cases: list[str] = Field(
        default_factory=list,
        max_length=10,
        description=(
            "使用场景或功能需求列表，如办公、游戏、降噪、便携、机械、背光、带麦、"
            "入耳、头戴、防水、静音、高DPI、长续航等。"
        ),
    )
    min_budget_usd: float | None = Field(
        default=None,
        ge=0,
        le=10000,
        description="2016年历史参考价下限（美元 USD）。",
    )
    max_budget_usd: float | None = Field(
        default=None,
        gt=0,
        le=10000,
        description="2016年历史参考价上限（美元 USD）。",
    )
    min_budget_cny: float | None = Field(
        default=None,
        ge=0,
        le=100000,
        description="2016年历史参考价下限（人民币 CNY，按固定参考汇率 7.2 近似换算）。",
    )
    max_budget_cny: float | None = Field(
        default=None,
        gt=0,
        le=100000,
        description="2016年历史参考价上限（人民币 CNY，按固定参考汇率 7.2 近似换算）。",
    )
    query_text: str | None = Field(
        default=None,
        max_length=300,
        description="用户口语化选品诉求或补充关键词，用于补充识别品类、品牌、场景、预算和未记载需求。",
    )
    compare_models: list[str] = Field(
        default_factory=list,
        max_length=4,
        description="需横向对比的2至4款商品ID、型号或名称，例如['MS-P-0002', 'MS-P-0067']。",
    )
    limit: int = Field(
        default=3,
        ge=1,
        le=5,
        description="最多返回的推荐商品数量，默认3，最大5。",
    )

    @field_validator("category", "brand", "connection", "query_text", mode="before")
    @classmethod
    def _validate_optional_str(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("字符串参数仅接受文本类型。")
        cleaned = value.strip()
        return cleaned or None

    @field_validator(
        "use_cases",
        "compare_models",
        "excluded_brands",
        "excluded_connections",
        mode="before",
    )
    @classmethod
    def _validate_str_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("列表参数必须为字符串列表。")
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("列表元素必须为字符串。")
            stripped = item.strip()
            if stripped:
                if len(stripped) > 120:
                    raise ValueError("单个需求或型号词长度不能超过120字符。")
                cleaned.append(stripped)
        return cleaned

    @field_validator(
        "min_budget_usd", "max_budget_usd", "min_budget_cny", "max_budget_cny", mode="before"
    )
    @classmethod
    def _reject_bool_budget(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("预算必须为数值，不能为布尔值。")
        return value

    @field_validator("limit", mode="before")
    @classmethod
    def _reject_bool_limit(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("limit 必须为整数。")
        return value

    @model_validator(mode="after")
    def _validate_budget_bounds(self) -> "PresalesRecommendQuery":
        if (
            self.min_budget_usd is not None
            and self.max_budget_usd is not None
            and self.min_budget_usd > self.max_budget_usd
        ):
            raise ValueError("min_budget_usd 不能大于 max_budget_usd。")
        if (
            self.min_budget_cny is not None
            and self.max_budget_cny is not None
            and self.min_budget_cny > self.max_budget_cny
        ):
            raise ValueError("min_budget_cny 不能大于 max_budget_cny。")
        eff_min = (
            self.min_budget_usd
            if self.min_budget_usd is not None
            else (
                round(self.min_budget_cny / CNY_TO_USD_REFERENCE_RATE, 2)
                if self.min_budget_cny is not None
                else None
            )
        )
        eff_max = (
            self.max_budget_usd
            if self.max_budget_usd is not None
            else (
                round(self.max_budget_cny / CNY_TO_USD_REFERENCE_RATE, 2)
                if self.max_budget_cny is not None
                else None
            )
        )
        if eff_min is not None and eff_max is not None and eff_min > eff_max:
            raise ValueError("换算后的预算下限不能大于预算上限。")
        return self


class RecommendedProductItem(BaseModel):
    """单款带原文证据与未知边界标注的推荐商品结果。"""

    product_id: str = Field(min_length=1)
    brand: str = Field(min_length=1)
    name: str = Field(min_length=1)
    model: str = Field(min_length=1)
    category: Literal["mice", "keyboards", "headphones"]
    category_name: str
    historical_price_usd: float | None = None
    historical_price_cny_approx: float | None = None
    historical_price_display: str
    matched_reasons: list[str] = Field(default_factory=list)
    evidence_quotes: list[str] = Field(default_factory=list)
    unverified_requirements: list[str] = Field(default_factory=list)
    relaxed_gaps: list[str] = Field(default_factory=list)
    known_specs_summary: str
    unknown_specs_notice: str = DEFAULT_UNKNOWN_SPECS_NOTICE
    score: float = 0.0


class ComparisonRow(BaseModel):
    """横向对比表的单个维度行，values 按 product_id 隔离，禁止跨型号混合参数。"""

    dimension: str
    values: dict[str, str]


class PresalesDecision(BaseModel):
    """纯函数决策层输出的售前动作与结构化解析状态。"""

    action: Literal["clarify", "recommend", "compare", "no_match_relaxed"]
    reason: str
    clarifying_question: str | None = None
    clarifying_slots: list[str] = Field(default_factory=list)
    resolved_category: Literal["mice", "keyboards", "headphones"] | None = None
    unsupported_category: str | None = None
    resolved_brand: str | None = None
    excluded_brands: list[str] = Field(default_factory=list)
    resolved_connections: list[str] = Field(default_factory=list)
    excluded_connections: list[str] = Field(default_factory=list)
    resolved_features: list[str] = Field(default_factory=list)
    unrecorded_requested_traits: list[str] = Field(default_factory=list)
    effective_min_budget_usd: float | None = None
    effective_max_budget_usd: float | None = None
    budget_conversion_note: str | None = None


class PresalesRecommendationResult(BaseModel):
    """售前多约束选品、澄清、横向对比与透明放宽兜底的统一结构化输出。"""

    action: Literal["clarify", "recommend", "compare", "no_match_relaxed"]
    summary: str
    clarifying_question: str | None = None
    clarifying_slots: list[str] = Field(default_factory=list)
    candidates: list[RecommendedProductItem] = Field(default_factory=list)
    comparison_rows: list[ComparisonRow] = Field(default_factory=list)
    unresolved_compare_models: list[str] = Field(default_factory=list)
    unmet_constraints: list[str] = Field(default_factory=list)
    applied_constraints: dict[str, Any] = Field(default_factory=dict)
    total_strict_matches: int = 0
    budget_conversion_note: str | None = None
    data_source: str = "local_historical_product_json"
    price_and_stock_notice: str = CATALOG_PRICE_AND_STOCK_NOTICE
