import re

from langchain.tools import tool
from langchain_core.tools import BaseTool

from orderagent.repositories.product_repository import JsonProductRepository
from orderagent.schemas.order_schema import ToolResult
from orderagent.schemas.product_schema import (
    ProductQuery,
    StoredProduct,
    format_historical_price_fields,
    resolve_headphone_form_factor,
)

_PRICE_QUERY_STOP_RE = re.compile(
    r"历史参考价|历史标价|历史价格|参考价|多少钱|价格|售价|报价|帮我查查|帮我查|查一下|查查",
    re.I,
)


def _format_product_payload(row: StoredProduct) -> dict:
    """保留既有 StoredProduct 序列化边界，并显式附带历史参考价与耳机佩戴方式字段。"""
    payload = row.model_dump(mode="json")
    price_usd, price_cny_approx, price_display = format_historical_price_fields(
        row.historical_price
    )
    payload["historical_price_usd"] = price_usd
    payload["historical_price_cny_approx"] = price_cny_approx
    payload["historical_price_display"] = price_display
    if row.category == "headphones":
        form_factor, form_factor_display, form_factor_evidence = resolve_headphone_form_factor(
            row
        )
        payload["form_factor"] = form_factor
        payload["form_factor_display"] = form_factor_display
        payload["form_factor_evidence"] = list(form_factor_evidence)
    return payload


class ProductQueryTool:
    """组织商品查询结果，并提供官方LangChain工具入口。"""

    name = "query_products"
    description = (
        "当用户询问耳机、鼠标、键盘的型号、产品介绍、具体性能参数或2016年历史参考价时调用，无需订单号。"
        "query仅包含用户问题中的品类、品牌、型号、商品名或商品ID关键词，"
        "例如鼠标、罗技 M185、MS-P-0002，不把“历史参考价/价格”或整段问题当作检索词。"
        "唯一匹配返回详情；多条匹配最多返回5款候选及总匹配数，"
        "needs_clarification为true时先分别展示已有参数并请用户确认型号，禁止混合参数。"
        "根据description和evidence_groups解释性能，未记载的DPI、回报率或续航必须说明未知；"
        "空证据分组不表示不支持。"
        "耳机佩戴方式须严格以返回的form_factor/form_factor_display及原目录依据为准，"
        "禁止将入耳式/耳塞式（in_ear/earbud）误说为头戴式；未标注佩戴方式时须如实说明未记载。"
        "返回的historical_price_display与historical_price_usd仅为2016年历史参考价，"
        "回答价格时须明确注明为2016年历史参考价且非当前售价；当前售价和库存未知。"
        "查已购订单用query_order；实际故障排查用query_quality_support，"
        "用户反馈故障未解决时继续使用质量工具；明确要人工才使用交接工具，不用本工具找维修方案。"
    )

    def __init__(self, repository: JsonProductRepository):
        """注入只读商品仓储，避免工具内部重复创建数据访问对象。"""
        self.repository = repository

    def execute(self, arguments: ProductQuery) -> ToolResult:
        """匹配商品并组织详情或最多5款候选，同时附带资料时效、历史参考价和参数边界。"""
        matches = self.repository.search(arguments.query)
        if not matches:
            cleaned = _PRICE_QUERY_STOP_RE.sub(" ", arguments.query).strip()
            if cleaned and cleaned != arguments.query.strip():
                matches = self.repository.search(cleaned)
        if not matches:
            return ToolResult.failure(
                "PRODUCT_NOT_FOUND", "未找到匹配商品，请提供品类、品牌或准确型号。"
            )
        return ToolResult(
            ok=True,
            data={
                "query": arguments.query,
                "match_type": "detail" if len(matches) == 1 else "candidates",
                "needs_clarification": len(matches) > 1,
                "total_matches": len(matches),
                "returned_count": min(len(matches), 5),
                "products": [_format_product_payload(row) for row in matches[:5]],
                "data_source": "local_historical_product_json",
                "notice": (
                    "商品来自2016年历史目录；historical_price_display/historical_price_usd "
                    "仅为2016年历史参考价，非当前售价；当前售价和库存未知，不代表当前在售资料。"
                ),
                "parameter_scope": (
                    "参数证据分组不完整，空分组不代表不支持；完整description也须核对。"
                    "耳机佩戴方式以返回的form_factor/form_factor_display与原目录依据为准，"
                    "入耳式/耳塞式不得误述为头戴式。"
                    "不能补全未记载的DPI、回报率、续航等数值，不能跨型号混合。"
                ),
            },
        )

    def as_langchain_tool(self) -> BaseTool:
        """用官方装饰器声明参数结构和工具描述，生成可注册的商品查询工具。"""

        @tool(
            self.name,
            description=self.description,
            args_schema=ProductQuery,
            response_format="content_and_artifact",
        )
        def query_products(query: str) -> tuple[str, dict]:
            """将查询结果同时转换为模型可读JSON和结构化artifact。"""
            result = self.execute(ProductQuery(query=query))
            return result.model_dump_json(), result.model_dump(mode="json")

        return query_products
