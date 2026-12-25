from datetime import datetime
from typing import Literal, NotRequired

from pydantic import BaseModel, ConfigDict, Field

from orderagent.schemas.support_schema import ReportedFact, SupportAgentState

# 退货/退款已完成的终态（统一按casefold比较）；订单、台账、幂等校验共用。
RETURN_COMPLETED_STATUSES = frozenset(
    {"returned", "refunded", "已退货", "已退款", "退货完成", "退款完成"}
)
# 退货/退款处理中的状态；处于此类状态时不重复发起。
RETURN_PROCESSING_STATUSES = frozenset(
    {
        "returning",
        "return_processing",
        "refund_processing",
        "退货中",
        "退款中",
        "退货处理中",
        "退款处理中",
        "退货申请处理中",
    }
)


class ReturnQuery(BaseModel):
    """退货工具参数允许缺项，由业务流程提示补充；不接受用户自报资格或链接。"""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    order_id: str = Field(default="", max_length=100)
    reason: str = Field(default="", max_length=500)
    category: Literal["headphones", "mice", "keyboards"] | None = Field(
        default=None, description="仅无订单规则咨询使用；有订单时以可信订单品类为准"
    )
    request_human: bool = False
    is_return_request: bool = Field(
        default=True,
        description="仅turn_kind=request时为true；明确申请退货且要求“请先核对不要执行/先别提交”仍须传turn_kind=request且is_return_request=true",
    )
    new_issue: bool = False
    target_product_id: str = Field(default="", max_length=100)
    turn_kind: Literal[
        "request", "provide_information", "confirm", "progress", "policy_question"
    ] = Field(
        default="request",
        description="request明确申请/重申（含仅暂缓最终执行的“请先核对不要执行/先别提交”），provide_information补信息/改因，confirm确认，progress查进度，policy_question仅“只问规则不申请/先不退”的纯咨询",
    )
    reported_facts: list[ReportedFact] = Field(
        default_factory=list,
        max_length=20,
        description="仅填写用户实际提及的事实，quote须逐字取自用户原话；未提及的字段直接省略，不填status=missing或空quote",
    )
    reason_update: Literal["keep", "replace", "uncertain"] = Field(
        default="keep",
        description="保持申请原因(keep)、用户明确改原因(replace)或关系不明(uncertain)；补症状不改原因用keep",
    )
    reason_quote: str = Field(
        default="",
        max_length=500,
        description="本轮修改/澄清申请意图的逐字原文；replace须含修改意图与新原因",
    )


class ReturnLinkRequest(BaseModel):
    """仅请求申请入口，不执行正式提交、审批或退款。"""

    request_id: str
    order_id: str
    user_id: str
    reason: str


class ReturnLinkResponse(BaseModel):
    """申请入口响应必须与当前请求及订单对应，并声明模拟性质与有效期。"""

    request_id: str
    order_id: str
    user_id: str
    status: Literal["ready", "error"]
    simulated: bool
    url: str | None = None
    expires_at: datetime | None = None


class ReturnOperation(BaseModel):
    """独立于普通售后记录的幂等台账；终态只能由可信业务适配器写入。"""

    model_config = ConfigDict(extra="forbid")
    user_id: str
    order_id: str
    request_id: str
    status: Literal[
        "creating", "link_ready", "processing", "uncertain", "failed", "returned", "refunded"
    ]
    simulated: bool = True
    response: ReturnLinkResponse | None = None


class ReturnAgentState(SupportAgentState):
    """复用官方会话状态，记录退货诉求计数、当前阶段和工具结果。"""

    return_order_id: NotRequired[str]
    return_reason: NotRequired[str]
    return_stage: NotRequired[
        Literal[
            "collecting", "guided", "awaiting_confirmation", "link_ready", "handoff", "rejected"
        ]
        | None
    ]
    return_result: NotRequired[dict]
    return_rule_source: NotRequired[dict]
    return_request_count: NotRequired[int]
    return_request_history: NotRequired[dict[str, dict]]
    return_question_scope: NotRequired[str]
    return_problem_key: NotRequired[str]
    return_error_code: NotRequired[str]
    return_target_product_id: NotRequired[str]
    return_reported_facts: NotRequired[dict]
    return_fact_diagnostics: NotRequired[list[dict]]
    return_original_statements: NotRequired[list[str]]
    return_confirmation_payload: NotRequired[dict]
    return_has_request: NotRequired[bool]
    return_information_history: NotRequired[list[dict]]
    return_application_revision: NotRequired[int]
    return_reason_update_pending: NotRequired[bool]
    return_information_pending: NotRequired[dict]
