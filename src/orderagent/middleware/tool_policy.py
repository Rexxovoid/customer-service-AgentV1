import re
import time
from dataclasses import replace
from threading import Lock
from uuid import uuid4

from langchain.agents.middleware import AgentMiddleware, ModelResponse, hook_config
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.config import get_config
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict

from orderagent.diagnostics import emit_diagnostic
from orderagent.repositories.issue_repository import issue_facts
from orderagent.schemas.order_schema import OrderQuery, ToolContext, ToolResult
from orderagent.schemas.product_schema import PresalesRecommendQuery, ProductQuery
from orderagent.schemas.return_schema import ReturnAgentState, ReturnQuery
from orderagent.schemas.support_schema import HandoffQuery, SupportQuery
from orderagent.support_symptoms import (
    CANCEL_RETURN_PHRASES,
    END_CONSULTATION_PHRASES,
    EXPLICIT_HANDOFF_SHORT_PHRASES,
    UNRESOLVED_QUALITY_SHORT_PHRASES,
    extract_explicit_environment,
    has_safety_risk_term,
    match_clarification_answer,
    match_environment_supplement,
    match_explicit_handoff_request,
    match_followup_safety_risk,
    match_single_category_quality,
    match_troubleshooting_feedback,
)
from orderagent.tools.issue_event_policy import (
    RESOLUTION_PHRASES,
    save_resolution_before_end,
    validate_issue_event,
)
from orderagent.tools.issue_tools import IssueMemoryQuery
from orderagent.tools.session_policy import (
    AUTO_HANDOFF_FROM,
    HANDOFF_SUGGESTION,
    SUGGEST_HANDOFF_FROM,
    advance_question,
    reset_consultation,
)
from orderagent.tools.support_tools import displayed_advice_text, support_reply, transfer_support
from orderagent.tools.tool_execution_policy import (
    evaluate_batch,
    refresh_dependencies,
    tool_call_key,
    tool_payload,
    turn_tool_state,
)


class EndSessionQuery(BaseModel):
    """结束会话无业务输入，不允许模型携带订单状态或退款参数。"""

    model_config = ConfigDict(extra="forbid")


# 明确售前导购/选品意图守卫：避免含特性词的购前问句被售后快路由误拦截，同时放行真实故障。
_PRESALES_SHOPPING_RE = re.compile(
    r"想买|要买|打算买|准备买|求买|推荐|(?:想|要|打算|准备|求)入手|"
    r"(?:想|要|打算|准备)换一?[个款把副只]|"
    r"(?<!上次)(?<!之前)(?<!昨天)(?<!前天)(?<![刚新已曾])买(?![了的过回])一?[个款把副只]|"
    r"(?:^|[，,。！？!?;；\s]|想|要|打算|准备|求)入(?![了的过回])一?[个款把副只]|"
    r"(?:帮我|给我|帮忙)?找一?[个款把副只]|"
    r"(?:想|要|打算|准备)看(?:看|一下|下)?|"
    r"^看看(?!我|这|那).{0,12}(?:耳机|耳麦|耳塞|鼠标|键盘)|"
    r"帮我挑|帮我选|给我选|挑一?[个款把副只]|选一?[款把副只]|挑选|选购|导购|种草|安利|求推|性价比|预算|"
    r"(?:块|元)钱?(?:以内|以下|左右|上下|之内|出头|封顶|档)|"
    r"(?:美元|美金|刀|usd)\s*(?:以内|以下|左右|上下|之内|出头|封顶)|"
    r"买哪[个款把副只]|哪款.{0,6}(?:好|合适|适合|值得)|"
    r"(?:有没有|求).{0,10}(?:适合|好用|推荐|值得|性价比|"
    r"(?:带|支持|有)?(?:降噪|麦克风|麦|背光|rgb|静音|无线|蓝牙|机械|防水|长续航))",
    re.I,
)
_PRESALES_CATEGORY_RE = re.compile(r"耳机|耳麦|耳塞|头戴|鼠标|键盘|键鼠|外设", re.I)
_PRESALES_BUDGET_RE = re.compile(
    r"预算|价位|性价比|"
    r"(?:别超|不要超|不超过|不高于|不超)\s*(?:过)?\s*"
    r"(?:[一二两三四五六七八九十百千万\d]+(?:\.\d+)?)\s*"
    r"(?:块|块钱|元|人民币|rmb|美元|美金|刀|usd|百|千|k)?|"
    r"(?:[一二两三四五六七八九十百千万\d]+(?:\.\d+)?)\s*"
    r"(?:块|块钱|元|人民币|rmb|美元|美金|刀|usd)\s*"
    r"(?:以内|以下|之内|内|左右|上下|出头|封顶|打住|档|预算)|"
    r"(?:千元|百元)(?:以内|以下|之内|内|左右|档|级)|"
    r"(?:\d{2,5}|[一二两三四五六七八九十]+[百千])\s*"
    r"(?:块|块钱|元)?\s*(?:以内|以下|之内|内|打住|封顶)|"
    r"(?:控制在|压在|卡在)\s*(?:[一二两三四五六七八九十百千万\d]+(?:\.\d+)?)\s*"
    r"(?:块|块钱|元|百|千|k)?(?:以内|以下|左右)?",
    re.I,
)
_PRESALES_FEATURE_PREF_RE = re.compile(
    r"(?:是|为)?必须(?:的|要|得)|硬性(?:要求|条件)|刚需|必带|"
    r"(?:必须|一定)(?:要|得)?(?:带|有|支持)|"
    r"得(?:有|带|支持)?(?:主动)?(?:降噪|anc|麦克风|麦|背光|rgb|静音|无线|蓝牙|机械|防水|长续航|热插拔|三模|低延迟)|"
    r"别的都?无所谓|其他都?无所谓|其余都?无所谓|不挑别的|不看别的|没别的要求|"
    r"光靠.{0,10}(?:不算|不行)|被动隔音不算",
    re.I,
)
_PRESALES_USAGE_SCENARIO_RE = re.compile(
    r"(?:坐地铁|坐公交|通勤|上班|办公|打游戏|玩游戏|电竞|开会|上网课|学习|出差|跑步|运动|健身|剪辑|写代码|码字|宿舍|图书馆)用(?:的|途)?|"
    r"(?:用来|拿来|用于)(?:坐地铁|通勤|办公|打游戏|玩游戏|听歌|看剧|开会|学习|出差|运动|码字)",
    re.I,
)
_PRESALES_SCENARIO_FEATURE_RE = re.compile(
    r"(?:主动)?降噪|anc|静音|无线|蓝牙|有线|机械|背光|rgb|续航|便携|轻巧|入耳|头戴",
    re.I,
)
_PRESALES_AFTER_SALES_OR_FAULT_RE = re.compile(
    r"退(?:货|款|钱|掉|回)|换货|无理由|订单|单号|DEMO-|物流|快递|签收|收货|"
    r"保修|质保|发票|维修|寄修|返修|售后|人工|客服|规则|"
    r"坏了?|故障|失灵|没反应|无响应|没声|没声音|无声|没有声音|不出声|听不见|听不到|不响|"
    r"单耳|只有一边|断连|断开|连不上|配不上|掉线|搜不到|"
    r"双击|连击|串键|乱码|滚轮.{0,4}(?:跳|坏|失灵|卡|回滚)|回滚|漂移|卡顿|跳帧|丢帧|"
    r"光标不动|指针不动|杂音|电流声|啸叫|底噪|爆音|沙沙|滋滋|"
    r"充不进|充不上|充不满|掉电|耗电快|没电|不存电|灯不亮|背光不亮|灯灭|"
    r"按不动|点不动|打不出来|不灵敏|不好使|没效果|失效|异常|变差|减弱|不行了|用不了|不能用|"
    r"排查|怎么修|咋修|修好|怎么办|咋办|咋整|怎么解决|解决不了|还是不行|没用|无效|"
    r"怎么(?:调|设置|配对|连接|开启|关闭|切换)|"
    r"夹耳|戴着难受|戴着不舒服|硌手|握着不舒服|手感太差|手感不喜欢|"
    r"(?:我|这|那)(?:副|个|款|只|把|台)?(?:刚|新|之前|上次|昨天|前天)?(?:买的|入手的|用的)(?:耳机|鼠标|键盘)|"
    r"我的(?:耳机|鼠标|键盘)|刚买的|新买的|"
    r"(?:买了|用了)(?:[一二两三四五六七八九十\d]+[天周月年]|几天|半年)",
    re.I,
)
_EXPLICIT_TROUBLESHOOT_ASK_RE = re.compile(
    r"排查|怎么修|咋修|如何修|能修好|修得好|修一下|怎么解决|咋解决|"
    r"怎么弄好|咋弄好|怎么检查|怎么查|能不能修|"
    r"(?:先|能先|可以先)(?:帮我)?(?:看看怎么|修|调|测)|"
    r"教我怎么(?:修|调|连|排)"
)
_ACTIVE_RETURN_CONTINUATION_RE = re.compile(
    r"(?:还是|还|仍|仍然|依然|照旧|继续)(?:按|按照|用|以)[^，,。！？!?;；]{1,24}退|"
    r"(?:退货?|申请)?(?:的)?(?:原因|理由)(?:先)?(?:别|不要|不用|不|暂不|暂时不)(?:改|换|变|动|修改|变更|更换)|"
    r"(?:先)?(?:别|不要|不用|暂不|暂时不|不是在?|并不是在?)"
    r"(?:改|换|变|动|修改|变更|更换)(?:这次|本次|原|旧|申请|退货)?(?:的)?(?:申请)?(?:原因|理由)|"
    r"(?:这)?(?:只是|就是|仅|仅仅)?(?:补|补充)(?:一?句|一?下)|顺嘴说一?下|顺便补一?句|新增症状|"
    r"(?:继续|还是|照常|照旧)退(?:货|掉)?|继续(?:走|办)(?:退货|这个退货)|退货(?:继续|不变|照旧)|"
    r"(?:把)?(?:退货|申请)?(?:原因|理由)(?:改|换)(?:成|为)|"
    r"(?:改|换)成[^，,。！？!?;；]{1,20}(?:退|吧)|"
    r"(?:先)?(?:别|不要)(?:直接)?(?:提交|执行|办|创建入口|生成链接)"
)


_PRESALES_ACTIVE_QUALITY_OVERRIDE_RE = re.compile(
    r"还没买|没买过|还没入手|"
    r"想买|要买|打算买|准备买|求买|推荐|(?:想|要|打算|准备|求)入手|"
    r"(?:想|要|打算|准备)换一?[个款把副只]|"
    r"(?<!上次)(?<!之前)(?<!昨天)(?<!前天)(?<![刚新已曾])买(?![了的过回])一?[个款把副只]|"
    r"(?:^|[，,。！？!?;；\s]|想|要|打算|准备|求)入(?![了的过回])一?[个款把副只]|"
    r"(?:帮我|给我|帮忙)?找一?[个款把副只]|"
    r"帮我挑|帮我选|给我选|挑一?[个款把副只]|选一?[款把副只]|挑选|选购|导购|种草|安利|求推|"
    r"买哪[个款把副只]|哪款.{0,6}(?:好|合适|适合|值得)",
    re.I,
)


def _is_active_quality_session(state: dict | None) -> bool:
    """判断会话当前是否处于质量排查活跃上下文（待补问或已给排查建议）。"""
    return bool(
        state
        and state.get("active_support_topic") == "quality"
        and state.get("support_phase") in {"awaiting_information", "advised"}
    )


def _is_presales_shopping_intent(text: str, state: dict | None = None) -> bool:
    """保守识别购前选品意图，让含预算/特性偏好/场景的售前咨询走 recommend_products。"""
    src = (text or "").strip()
    if not src:
        return False
    if _is_active_quality_session(state):
        return bool(_PRESALES_ACTIVE_QUALITY_OVERRIDE_RE.search(src))
    if _PRESALES_SHOPPING_RE.search(src):
        return True
    if has_safety_risk_term(src) or _PRESALES_AFTER_SALES_OR_FAULT_RE.search(src):
        return False
    if not _PRESALES_CATEGORY_RE.search(src):
        return False
    return bool(
        _PRESALES_BUDGET_RE.search(src)
        or _PRESALES_FEATURE_PREF_RE.search(src)
        or (
            _PRESALES_USAGE_SCENARIO_RE.search(src)
            and _PRESALES_SCENARIO_FEATURE_RE.search(src)
        )
    )


def _is_pure_presales_shopping_query(text: str, state: dict | None = None) -> bool:
    """识别零故障/零售后/零安全信号的纯售前选品提问，用于代码强制拦截误走 query_quality_support。"""
    src = (text or "").strip()
    if not src or has_safety_risk_term(src) or _PRESALES_AFTER_SALES_OR_FAULT_RE.search(src):
        return False
    return _is_presales_shopping_intent(src, state=state)


def _is_active_return_supplement_turn(state: dict, text: str) -> bool:
    """识别活跃退货流程中补充症状并保持/调整退货流程的轮次（保留安全风险与显式求排查放行）。"""
    src = (text or "").strip()
    if not src:
        return False
    if state.get("return_stage") not in {"collecting", "awaiting_confirmation"}:
        return False
    if not (state.get("return_has_request") or state.get("return_order_id")):
        return False
    if has_safety_risk_term(src):
        return False
    if _EXPLICIT_TROUBLESHOOT_ASK_RE.search(src):
        return False
    return bool(_ACTIVE_RETURN_CONTINUATION_RE.search(src))


_PRIORITY_HANDOFF_SPLIT_RE = re.compile(
    r"[，,。！？!?;；、]+|"
    r"\s+(?=(?:请|麻烦|烦请|帮我|给我|我想|我要|直接|现在|立刻|马上|立即|就){0,5}"
    r"(?:转接|转到|转|接入|接通|接|联系|找|换|切换))"
)
_PRIORITY_HANDOFF_BLOCK_RE = re.compile(
    r"如果|假如|假设|要是|万一|的话|若是|除非|否则|不然|或者|等会|待会|一会|稍后|回头|"
    r"不行再|没用再|解决不了再|(?:办|处理|退)不了再|搞不定再|没解决再|实在不行|考虑|准备|打算|计划|"
    r"(?:他|她|他们|朋友|别人|有人|刚才|上次|之前)说|例如|比如|举例|引用|"
    r"[“”‘’「」『』\"'\n]|"
    r"[？?]|吗|么|呢|是否|能否|能不能|可不可以|可以不|行不行|好不好|对不对|算不算|会不会|"
    r"是不是|要不要|需不需要|怎么|如何|咋|为何|为什么|难道|干嘛|(?:什么|啥)意思|(?:哪里|在哪)看|"
    r"可能|大概|好像|应该|估计|也许|或许|似乎|仿佛|有点像|疑似|感觉像|"
    r"不太确定|不确定|不知道|不清楚|"
    r"先排查|先试试|自己先|帮我看|看[看下]|告诉我|问一?下|咨询一下|查一?下|查单|查订单|"
    r"有没有人工|投诉|取消|修改|[改换]地址|删除|注销|账号|解决了|已解决|恢复正常|结束咨询|顺便|"
    r"联系我|回电|打给我|api_key|password|bearer |cookie|token|secret|"
    r"密钥|验证码|银行卡|支付密码|密码",
    re.I,
)
_PRIORITY_HANDOFF_PII_RE = re.compile(
    r"(?<![a-z0-9._%+-])[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}|"
    r"(?<![\da-zA-Z])(?:\+?86[- ]?)?1[3-9]\d[- ]?\d{4}[- ]?\d{4}(?![\da-zA-Z])|"
    r"(?:微信号|加微信|加我微信|qq号|企鹅号|手机号|手机号码|电话号|电话号码|联系电话|联系方式|"
    r"身份证|证件号|护照号|收货地址|收件地址|寄件地址|家庭地址|联系地址)",
    re.I,
)
_PRIORITY_HANDOFF_NEGATION_RE = re.compile(
    r"(?:不用|不要|不必|无需|不需要|别|不想|没想|没打算|不打算|不准备|不愿意|暂不|先不|"
    r"不需|并非|不是|没要|没有要|还没要|千万别|千万不要|(?<![要])不)"
    r"(?:给我|帮我|直接|立刻|马上|要|去|给|帮){0,3}"
    r"(?:(?:转接|转到|转|接入|接通|接|找|联系|换|切换)?(?:一下|个|位)?(?:人工|客服|真人)|"
    r"转(?=$|[，,。！!;；]))"
)
_PRIORITY_HANDOFF_CLAUSE_RE = re.compile(
    r"^(?:请|麻烦|烦请|帮我|给我|我想|我要|直接|现在|立刻|马上|立即|就){0,5}"
    r"(?:转接|转到|转|接入|接通|接|联系|找|换|切换(?:到|成)?)"
    r"(?:一下|个|位)?"
    r"(?:人工客服|真人客服|人工服务|人工坐席|在线人工|人工|真人)"
    r"(?:吧|啊|呀|呗|谢谢|感谢|了)?$"
)
_PRIORITY_RETURN_INTENT_RE = re.compile(r"退(?:货|款|钱|掉|回)|(?:想|要|申请)退|无理由|退款")


def _match_priority_explicit_handoff(text: str, state: dict) -> str | None:
    """代码强制识别明确直接转人工诉求（含退货+转人工），严格排除否定/假设/引用/疑问。"""
    src = (text or "").strip()
    if not (2 <= len(src) <= 200):
        return None
    if _PRIORITY_HANDOFF_BLOCK_RE.search(src) or _PRIORITY_HANDOFF_PII_RE.search(src):
        return None
    clauses = [clause.strip() for clause in _PRIORITY_HANDOFF_SPLIT_RE.split(src) if clause.strip()]
    if not (1 <= len(clauses) <= 4):
        return None
    if any(_PRIORITY_HANDOFF_NEGATION_RE.search(clause) for clause in clauses):
        return None
    if not any(_PRIORITY_HANDOFF_CLAUSE_RE.match(clause) for clause in clauses):
        return None
    has_return_intent = bool(_PRIORITY_RETURN_INTENT_RE.search(src))
    if len(clauses) == 1:
        if (
            has_return_intent
            or state.get("active_support_topic") == "return"
            or state.get("return_stage")
        ):
            return "return"
        return "quality"
    if has_return_intent or state.get("return_stage"):
        return "return"
    return None


_ORDER_STATUS_INQUIRY_RE = re.compile(
    r"发没发|发了没|发了吗|发出来没|发出去|发货|寄出|物流|快递|运单|签收|到哪了|到货|"
    r"查单|查一下单|查订单|订单状态|订单进度|"
    r"(?:订单号|单号).{0,8}(?:找不[到着]|忘[了记]|丢了|没记住|没有)|"
    r"(?:找不[到着]|忘[了记]|没记住).{0,8}(?:订单号|单号)",
    re.I,
)
_EXPLICIT_ORDER_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:DEMO|RETURN)-[A-Z]{2}-O-\d+(?![A-Za-z0-9])|"
    r"(?<![A-Za-z0-9])[A-Z]{2,}-[A-Z0-9]+-[A-Z0-9-]{2,}(?![A-Za-z0-9])",
)
_REPLY_CLAUSE_SPLIT_RE = re.compile(r"[，,。！？!?;；\n]+")
_MEMORY_SCOPE_QUALIFIER_RE = re.compile(
    r"历史(?:咨询|对话|聊天)?(?:记忆|记录)|咨询(?:历史)?(?:记忆|记录)|聊天记录|对话记录"
)
_HARD_MISLEADING_ORDER_DB_CLAIM_RE = re.compile(
    r"(?:您|你)?名下(?:暂时)?(?:没|没有|无|暂无|未)(?:查到|找到|查询到|记录|有).{0,6}订单|"
    r"(?:查不到|查不出|没查到|没有查到|未查到|未查询到|未检索到|未能查到|无(?:法)?查(?:询)?到|"
    r"没找到|没有找到|未找到|找不到).{0,10}(?:您|你)?名下.{0,8}订单|"
    r"(?:订单系统|物流系统|系统里?|后台|数据库)(?:中|里)?(?:暂时)?(?:没|没有|无|暂无|未|查不|找不|无法查).{0,10}订单"
)
_UNQUALIFIED_NO_ORDER_FOUND_RE = re.compile(
    r"(?:查不到|查不出|没查到|没有查到|未查到|未查询到|未检索到|未能查到|无(?:法)?查(?:询)?到|"
    r"没找到|没有找到|未找到|找不到).{0,16}(?:订单记录|订单信息|订单号|订单)|"
    r"(?:暂时(?:没有|无)|暂无|没有|无)(?:关于)?(?:您|你)?(?:的|名下的|相关)?(?:任何)?订单记录"
)
_HONEST_LOST_ORDER_ID_MEMORY_REPLY = (
    "目前仅核对了历史咨询记忆，历史咨询记忆中未保存您的订单号；"
    "当前暂不支持按账号直接检索订单和物流系统，需要完整订单号才能查询发货进度。"
    "麻烦您查看下单短信、邮件或购物平台的订单详情页，把订单号发给我，我拿到后立即为您查询。"
)
_HONEST_LOST_ORDER_ID_DIRECT_REPLY = (
    "当前暂不支持按账号或商品名称直接检索订单和物流系统，需要完整订单号才能查询发货进度。"
    "麻烦您查看下单短信、邮件或购物平台的订单详情页，把订单号发给我，我拿到后立即为您查询。"
)


def _is_lost_order_id_inquiry_without_id(text: str) -> bool:
    """判断用户是否在未提供订单号的情况下询问发货/物流/订单状态。"""
    src = (text or "").strip()
    if not src or _EXPLICIT_ORDER_ID_RE.search(src):
        return False
    return bool(_ORDER_STATUS_INQUIRY_RE.search(src))


def _contains_misleading_order_db_claim(reply: str) -> bool:
    """检测未调用 query_order 时的草稿回复是否把无记录说成查询过订单系统/名下无订单。"""
    src = (reply or "").strip()
    if not src:
        return False
    for clause in _REPLY_CLAUSE_SPLIT_RE.split(src):
        piece = clause.strip()
        if not piece:
            continue
        if _HARD_MISLEADING_ORDER_DB_CLAIM_RE.search(piece):
            return True
        if _UNQUALIFIED_NO_ORDER_FOUND_RE.search(piece) and not _MEMORY_SCOPE_QUALIFIER_RE.search(
            piece
        ):
            return True
    return False


def _rewrite_misleading_lost_order_reply(
    state: dict, latest: HumanMessage, reply: str
) -> str | None:
    """当用户未给单号查发货、本轮未调用 query_order 且回复含误导性查单口径时，确定性纠偏。"""
    if not _is_lost_order_id_inquiry_without_id(latest.text):
        return None
    messages = state.get("messages") or []
    start = next(
        (i for i in range(len(messages) - 1, -1, -1) if messages[i] is latest),
        -1,
    )
    if start < 0:
        return None
    turn_messages = messages[start + 1 :]
    called_tools: set[str] = set()
    for msg in turn_messages:
        if isinstance(msg, ToolMessage) and msg.name:
            called_tools.add(msg.name)
        elif isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                if call.get("name"):
                    called_tools.add(call["name"])
    if "query_order" in called_tools:
        return None
    if not called_tools <= {"recall_issue_memory", "record_issue_memory"}:
        return None
    if not _contains_misleading_order_db_claim(reply):
        return None
    if "recall_issue_memory" in called_tools:
        return _HONEST_LOST_ORDER_ID_MEMORY_REPLY
    return _HONEST_LOST_ORDER_ID_DIRECT_REPLY


def _loop_breaker_message(tool_name: str | None) -> str:
    """重复无效调用熔断后的安全回复：绝不伪造业务结果，引导精简重试或转人工。"""
    if tool_name == "query_quality_support":
        return (
            "抱歉，刚才未能正常发起售后排查查询，当前未生成新的排查方案。"
            "你可以简短补充设备品类、具体故障现象或连接方式/系统，"
            "也可以直接回复“转人工”由人工客服继续为你处理。"
        )
    if tool_name == "handle_return":
        return (
            "抱歉，刚才未能完整核对退货参数，当前尚未提交或变更任何退货申请。"
            "请分步告诉我订单号和主要退货原因，或直接回复“转人工”由人工客服协助处理。"
        )
    if tool_name == "recall_issue_memory":
        return (
            "抱歉，刚才读取历史记录时未能推进后续处理，当前未执行任何变更操作。"
            "请直接告诉我你本次要处理的问题或订单号，或回复“转人工”联系人工客服。"
        )
    return (
        "抱歉，刚才的查询未能正常完成，当前尚未执行任何变更操作。"
        "请换一种简短方式说明你的需求，或直接回复“转人工”联系人工客服。"
    )


class BusinessToolPolicyMiddleware(AgentMiddleware):
    """复用官方生命周期做工具边界校验与确定性结果展示，不登记质量咨询。"""

    state_schema = ReturnAgentState
    argument_schemas = {
        "recall_issue_memory": IssueMemoryQuery,
        "record_issue_memory": IssueMemoryQuery,
        "query_order": OrderQuery,
        "query_products": ProductQuery,
        "recommend_products": PresalesRecommendQuery,
        "query_quality_support": SupportQuery,
        "handoff_to_human": HandoffQuery,
        "handle_return": ReturnQuery,
        "end_support_session": EndSessionQuery,
    }

    def __init__(
        self,
        handoff_gateway,
        order_repository=None,
        after_sales=None,
        issue_repository=None,
        *,
        deterministic_quality_routing: bool = False,
    ):
        self.handoff_gateway = handoff_gateway
        self.order_repository = order_repository
        self.after_sales = after_sales
        self.issue_repository = issue_repository
        self.deterministic_quality_routing = deterministic_quality_routing
        self._safety_fast_handoff_calls: dict[str, tuple[str, str]] = {}
        self._safety_calls_lock = Lock()

    def _register_safety_fast_handoff_call(self, call_id: str, thread_id: str, user_id: str):
        """登记多轮安全确定性路由签发的一次性工具调用令牌，限制容量防内存增长。"""
        with self._safety_calls_lock:
            if len(self._safety_fast_handoff_calls) >= 1024:
                oldest = next(iter(self._safety_fast_handoff_calls))
                self._safety_fast_handoff_calls.pop(oldest, None)
            self._safety_fast_handoff_calls[call_id] = (thread_id, user_id)

    def _consume_safety_fast_handoff_call(
        self, call_id: str, thread_id: str, user_id: str
    ) -> bool:
        """一次性核销并校验令牌归属，仅当前线程与同用户的受控调用可获得快速安全通道。"""
        with self._safety_calls_lock:
            expected = self._safety_fast_handoff_calls.pop(call_id, None)
        return bool(expected and thread_id and user_id and expected == (thread_id, user_id))

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        """展示工具回复；完整结束短句清零，完整人工请求交接，其余语义交给模型工具。"""
        last = state["messages"][-1]
        execution = refresh_dependencies(
            state, runtime.context, get_config().get("configurable", {}).get("thread_id", "")
        )
        if isinstance(last, ToolMessage) and last.artifact and last.name != "recommend_products":
            data = last.artifact.get("data") or {}
            if data.get("action") in {
                "return_result",
                "advice",
                "clarification",
                "handoff",
                "session_ended",
            }:
                message = data.get("message") or support_reply(state)
                return {
                    "messages": [AIMessage(content=message)],
                    "jump_to": "end",
                    "tool_execution": {} if data.get("action") == "session_ended" else execution,
                }
        if not isinstance(last, HumanMessage):
            loop_state = turn_tool_state(state)
            if loop_state["break_reason"]:
                emit_diagnostic(
                    "tool_execution_diagnostic",
                    {
                        "stage": "tool_loop_breaker",
                        "policy_version": execution["policy_version"],
                        "scope_id": execution["scope_id"],
                        "tool": loop_state["break_tool"],
                        "executed": False,
                        "outcome": loop_state["break_reason"],
                        "error_code": "TOOL_LOOP_BREAKER",
                    },
                )
                return {
                    "messages": [
                        AIMessage(content=_loop_breaker_message(loop_state["break_tool"]))
                    ],
                    "jump_to": "end",
                    "tool_execution": execution,
                }
            return {"tool_execution": execution}
        text = last.text.strip().rstrip("。！？.!?")
        if (
            (text in RESOLUTION_PHRASES or text in END_CONSULTATION_PHRASES)
            and "?" not in last.text
            and "？" not in last.text
        ):
            memory = save_resolution_before_end(
                self.issue_repository, runtime.context, state["messages"], config=get_config()
            )
            message = "本次咨询已结束。如果还有新问题，可以开启新的咨询。已有退货申请不会因此取消。"
            if memory["memory_status"] == "write_failed":
                message += "部分历史记录暂未保存。"
            return {
                **reset_consultation(),
                "messages": [AIMessage(content=message)],
                "jump_to": "end",
            }
        if text in CANCEL_RETURN_PHRASES:
            order_id = state.get("return_order_id")
            if order_id and runtime.context and self.order_repository and self.after_sales:
                if self.order_repository.find_owned(order_id, runtime.context.user_id):
                    self.after_sales.record(
                        runtime.context.user_id, order_id, "退货引导已取消", str(last.id)
                    )
            return {
                **reset_consultation(),
                "messages": [
                    AIMessage(
                        content="已结束本次退货引导。这不会撤销已有的平台或模拟申请，如需撤销，请通过对应申请入口处理。"
                    )
                ],
                "jump_to": "end",
            }
        if (
            state.get("active_support_topic") == "quality"
            and state.get("support_question_scope")
            and text in UNRESOLVED_QUALITY_SHORT_PHRASES
        ):
            cached = state.get("support_handoff_history", {}).get(
                f"quality:{state.get('support_problem_key', '')}"
            )
            if cached:
                return {
                    "messages": [AIMessage(content=cached["message"])],
                    "jump_to": "end",
                    "tool_execution": execution,
                }
            progress = advance_question(state, "quality", state["support_question_scope"])
            combined = {**state, **progress}
            if progress["support_question_count"] >= AUTO_HANDOFF_FROM:
                update = transfer_support(
                    combined,
                    runtime.context,
                    get_config().get("configurable", {}).get("thread_id", ""),
                    "同一质量问题第6次明确未解决反馈，自动转人工",
                    self.handoff_gateway,
                )
                return {
                    "tool_execution": execution,
                    **progress,
                    **update,
                    "messages": [AIMessage(content=update["support_handoff"]["message"])],
                    "jump_to": "end",
                }
            # 先记次数再交模型处理；后续工具通过同一消息ID去重，直接补问也不会漏数。
            return {**progress, "tool_execution": execution}
        if text not in EXPLICIT_HANDOFF_SHORT_PHRASES:
            return {"tool_execution": execution}
        topic = state.get("active_support_topic") or (
            "return" if state.get("return_stage") else "quality"
        )
        issue = (
            f"退货订单={state.get('return_order_id', '')}；原因={state.get('return_reason', '')}"
            if topic == "return"
            else state.get("support_issue") or last.text
        )
        update = transfer_support(
            {**state, "support_issue": issue},
            runtime.context,
            get_config().get("configurable", {}).get("thread_id", ""),
            "用户明确要求人工",
            self.handoff_gateway,
            topic=topic,
        )
        if topic == "return":
            update["return_stage"] = "handoff"
        return {
            "tool_execution": execution,
            **update,
            "messages": [AIMessage(content=update["support_handoff"]["message"])],
            "jump_to": "end",
        }

    @hook_config(can_jump_to=["end"])
    def after_model(self, state, runtime):
        """校验模型输出截断/空白、批次预检，并在无工具补问时补齐第4—5次人工建议。"""
        last = state["messages"][-1]
        finish = (
            last.response_metadata.get("finish_reason") if isinstance(last, AIMessage) else None
        )
        invalid_calls = (
            (getattr(last, "invalid_tool_calls", None) or [])
            if isinstance(last, AIMessage)
            else []
        )
        if isinstance(last, AIMessage) and not last.tool_calls and not last.text.strip():
            code = "MODEL_OUTPUT_TRUNCATED" if finish == "length" else "MODEL_EMPTY_RESPONSE"
            emit_diagnostic(
                "model_output_diagnostic",
                {
                    "stage": "model_response_invalid",
                    "error_code": code,
                    "finish_reason": finish,
                    "usage": last.usage_metadata,
                },
            )
            if finish == "length":
                tstate = turn_tool_state(state)
                if not tstate["has_mutating_execution"]:
                    if invalid_calls:
                        return {
                            "messages": [
                                last.model_copy(
                                    update={
                                        "content": (
                                            "本次请求信息较长，未能完整生成处理指令，当前尚未执行任何操作。"
                                            "请将关键信息精简后分步告诉我，我继续为你处理。"
                                        ),
                                        "invalid_tool_calls": [],
                                    }
                                )
                            ],
                            "jump_to": "end",
                        }
                    if tstate["has_readonly_success"]:
                        return {
                            "messages": [
                                last.model_copy(
                                    update={
                                        "content": (
                                            "刚才的查询结果已获取，但回复内容因长度限制被截断，未能完整展示。"
                                            "你可以让我分项说明，或缩小查询范围后继续。"
                                        ),
                                        "invalid_tool_calls": [],
                                    }
                                )
                            ],
                            "jump_to": "end",
                        }
            # 不能把空白当成功回复，不自动重跑模型或补造未执行的记忆。
            raise RuntimeError(code)
        if isinstance(last, AIMessage) and last.tool_calls:
            if finish == "length" and invalid_calls:
                emit_diagnostic(
                    "model_output_diagnostic",
                    {
                        "stage": "model_response_invalid",
                        "error_code": "MODEL_OUTPUT_TRUNCATED",
                        "finish_reason": finish,
                        "usage": last.usage_metadata,
                    },
                )
                if not turn_tool_state(state)["has_mutating_execution"]:
                    return {
                        "messages": [
                            last.model_copy(
                                update={
                                    "content": (
                                        "本次请求信息较长，部分处理指令被截断，当前尚未执行任何操作。"
                                        "请将需求精简后分步告诉我，我继续为你处理。"
                                    ),
                                    "tool_calls": [],
                                    "invalid_tool_calls": [],
                                }
                            )
                        ],
                        "jump_to": "end",
                    }
                raise RuntimeError("MODEL_OUTPUT_TRUNCATED")
            started = time.perf_counter()
            decision = evaluate_batch(
                state,
                runtime.context,
                get_config().get("configurable", {}).get("thread_id", ""),
                self.argument_schemas,
            )
            emit_diagnostic(
                "tool_execution_diagnostic",
                {
                    "stage": "batch_preflight",
                    "policy_version": decision["policy_version"],
                    "scope_id": decision["scope_id"],
                    "batch_id": decision["batch_id"],
                    "tool_names": decision["tool_names"],
                    "allowed": decision["allowed"],
                    "errors": [
                        {"call_id": key, "code": error["code"], "fields": error.get("fields")}
                        for key, error in decision["errors"].items()
                    ],
                    "next_tools": decision["next_tools"],
                    "dependency_stage": decision["stage"],
                    "history_status": decision["history_status"],
                    "memory_status": decision["memory_status"],
                    "memory_saved": decision["memory_saved"],
                    "policy_seconds": time.perf_counter() - started,
                },
            )
            return {"tool_execution": decision}
        latest = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
        topic = state.get("active_support_topic")
        count = state.get(
            "support_question_count" if topic == "quality" else "return_request_count", 0
        )
        counted = bool(
            latest and state.get("question_processed_messages", {}).get(latest.id) == topic
        )
        if isinstance(last, AIMessage) and not last.tool_calls and last.text.strip():
            updated_text = last.text
            changed = False
            if latest is not None:
                guarded_reply = _rewrite_misleading_lost_order_reply(state, latest, updated_text)
                if guarded_reply is not None:
                    emit_diagnostic(
                        "tool_execution_diagnostic",
                        {
                            "stage": "lost_order_id_reply_guard",
                            "policy_version": (state.get("tool_execution") or {}).get(
                                "policy_version"
                            ),
                            "tool": "query_order",
                            "executed": False,
                            "outcome": "rewritten_misleading_order_lookup_claim",
                            "error_code": "ORDER_ID_REQUIRED_MEMORY_SCOPE",
                        },
                    )
                    updated_text = guarded_reply
                    changed = True
            if finish == "length":
                emit_diagnostic(
                    "model_output_diagnostic",
                    {
                        "stage": "model_response_truncated",
                        "error_code": "MODEL_OUTPUT_TRUNCATED",
                        "finish_reason": finish,
                        "usage": last.usage_metadata,
                    },
                )
                truncation_note = (
                    "\n\n（以上回复因篇幅限制可能未展示完整，如需继续了解其余内容请告诉我。）"
                )
                if "未展示完整" not in updated_text:
                    updated_text += truncation_note
                    changed = True
            if (
                counted
                and SUGGEST_HANDOFF_FROM <= count < AUTO_HANDOFF_FROM
                and "建议转人工" not in updated_text
            ):
                updated_text += HANDOFF_SUGGESTION
                changed = True
            if changed:
                return {"messages": [last.model_copy(update={"content": updated_text})]}
        return None

    def _has_linked_issue(self, context, user_id: str) -> bool | None:
        conversation_id = getattr(context, "conversation_id", None)
        if not conversation_id or self.issue_repository is None:
            return False
        try:
            return bool(self.issue_repository.linked(user_id, conversation_id))
        except Exception:
            return None

    def _linked_single_snapshot(
        self, context, user_id: str, incoming_text: str
    ) -> tuple[str, dict] | None:
        """核验本人会话唯一关联问题且无既有或新增事实冲突，跨用户或异常返回 None。"""
        conversation_id = getattr(context, "conversation_id", None)
        if (
            not conversation_id
            or self.issue_repository is None
            or not isinstance(context, ToolContext)
        ):
            return None
        try:
            linked_id = self.issue_repository.linked(user_id, conversation_id)
            if not linked_id:
                return None
            with self.issue_repository.connect() as db:
                if self.issue_repository.has_multiple_issues(db, user_id, conversation_id):
                    return None
            snapshot = self.issue_repository.get(user_id, linked_id)
        except Exception:
            return None
        if snapshot.get("conflicts"):
            return None
        prospective = [
            *snapshot.get("events", ()),
            {
                "kind": "supplement",
                "payload": {"text": incoming_text, "quote": incoming_text},
            },
        ]
        if issue_facts(prospective)["conflicts"]:
            return None
        return linked_id, snapshot

    @staticmethod
    def _active_quality_context(state) -> tuple[str, str] | None:
        if (
            state.get("active_support_topic") != "quality"
            or state.get("return_stage")
            or state.get("return_has_request")
            or state.get("support_handoff")
            or state.get("support_question_count", 0) >= AUTO_HANDOFF_FROM
        ):
            return None
        problem_key = state.get("support_problem_key", "")
        if state.get("support_handoff_history", {}).get(f"quality:{problem_key}"):
            return None
        category = (state.get("support_question_scope") or "").split(":", 1)[0]
        issue_text = (state.get("support_issue") or "").strip()
        if category not in {"headphones", "mice", "keyboards"} or not issue_text:
            return None
        return category, issue_text

    @staticmethod
    def _is_correction_or_reopen(raw_text: str, text: str, snapshot: dict) -> bool:
        return (
            validate_issue_event(raw_text, text, "correction", "correction", snapshot)[
                "validated_event_type"
            ]
            == "correction"
            or validate_issue_event(raw_text, text, "reopen", "recurrence", snapshot)[
                "validated_event_type"
            ]
            == "reopen"
        )

    @staticmethod
    def _match_clarify_environment(
        state, text: str, active: tuple[str, str], *, require_clarification_action: bool
    ) -> str | None:
        active_category, active_issue = active
        support_result = state.get("support_result") or {}
        if state.get("support_phase") == "awaiting_information" and (
            not require_clarification_action or support_result.get("action") == "clarification"
        ):
            clarify_hints = [
                *(support_result.get("missing_information") or ()),
                str(support_result.get("message") or ""),
            ]
            return match_clarification_answer(
                text,
                active_category,
                missing_slot=str(support_result.get("missing_slot") or ""),
                missing_information=clarify_hints,
            )
        if state.get("support_phase") == "advised":
            problem_key = state.get("support_problem_key", "")
            known_env = " ".join(
                part
                for part in (
                    active_issue,
                    (state.get("support_environment_history") or {}).get(problem_key, ""),
                )
                if part
            )
            return match_environment_supplement(text, active_category, known_env=known_env)
        return None

    def _validate_deterministic_memory_return(
        self, messages, last, tool_set
    ) -> tuple[str, str] | None:
        if not (
            self.issue_repository is not None
            and "query_quality_support" in tool_set
            and isinstance(last, ToolMessage)
            and last.name == "record_issue_memory"
            and len(messages) >= 3
        ):
            return None
        prev = messages[-2]
        if not (
            isinstance(prev, AIMessage)
            and prev.name
            in {
                "deterministic_quality_memory",
                "deterministic_quality_clarify_memory",
                "deterministic_quality_feedback_memory",
                "deterministic_quality_safety_memory",
            }
            and prev.tool_calls
            and prev.tool_calls[0]["id"] == last.tool_call_id
        ):
            return None
        payload = tool_payload(last)
        if (
            payload.get("memory_status") not in {"saved", "already_saved", "write_failed"}
            or payload.get("conflicts")
            or payload.get("needs_clarification")
        ):
            return None
        current = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        if current is None:
            return None
        return prev.name, current.text.strip()

    def _build_quality_query_response(
        self, query_args: dict, ai_name: str, thread_id: str, user_id: str
    ) -> ModelResponse:
        call_id = f"qry-{uuid4().hex}"
        if ai_name == "deterministic_quality_safety_query":
            self._register_safety_fast_handoff_call(call_id, thread_id, user_id)
        return ModelResponse(
            result=[
                AIMessage(
                    content="",
                    id=f"dqq-{uuid4().hex}",
                    name=ai_name,
                    tool_calls=[
                        {
                            "name": "query_quality_support",
                            "args": query_args,
                            "id": call_id,
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )

    def _deterministic_first_turn(
        self,
        state,
        context,
        user_id: str,
        thread_id: str,
        *,
        text: str,
        raw_text: str = "",
        next_tools=(),
        tool_set=(),
        prev_name: str | None = None,
    ) -> ModelResponse | None:
        """首轮确定性通道：极明确主动人工直达，或首轮单品类质量问句先记记忆再查方案。"""
        if prev_name is not None:
            matched = match_single_category_quality(text)
            if matched is None:
                return None
            category, environment = matched
            query_args = {
                "category": category,
                "issue": text,
                "environment": environment,
                "is_question": True,
                "new_issue": False,
            }
            return self._build_quality_query_response(
                query_args, "deterministic_quality_query", thread_id, user_id
            )
        if (
            next_tools
            or state.get("active_support_topic")
            or state.get("return_stage")
            or state.get("return_has_request")
            or state.get("support_question_count", 0)
            or state.get("support_advice")
            or state.get("support_handoff")
            or getattr(context, "issue_id", None)
        ):
            return None
        if (
            "handoff_to_human" in tool_set
            and isinstance(context, ToolContext)
            and thread_id
            and match_explicit_handoff_request(text)
        ):
            if self._has_linked_issue(context, user_id) is not False:
                return None
            return ModelResponse(
                result=[
                    AIMessage(
                        content="",
                        id=f"dqh-{uuid4().hex}",
                        name="deterministic_explicit_handoff",
                        tool_calls=[
                            {
                                "name": "handoff_to_human",
                                "args": {
                                    "reason": "用户明确要求人工",
                                    "topic": "quality",
                                    "request_human": True,
                                },
                                "id": f"hnd-{uuid4().hex}",
                                "type": "tool_call",
                            }
                        ],
                    )
                ]
            )
        if self.issue_repository is None or "record_issue_memory" not in tool_set:
            return None
        if match_single_category_quality(text) is None:
            return None
        if validate_issue_event(raw_text, text, "statement", "new", None)["validation_code"]:
            return None
        if self._has_linked_issue(context, user_id) is not False:
            return None
        return ModelResponse(
            result=[
                AIMessage(
                    content="",
                    id=f"dqm-{uuid4().hex}",
                    name="deterministic_quality_memory",
                    tool_calls=[
                        {
                            "name": "record_issue_memory",
                            "args": {
                                "text": text,
                                "quote": text,
                                "event_type": "statement",
                                "relation": "new",
                            },
                            "id": f"mem-{uuid4().hex}",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )

    def _deterministic_clarify_turn(
        self,
        state,
        context,
        user_id: str,
        thread_id: str,
        *,
        text: str,
        active: tuple[str, str],
        raw_text: str = "",
        memory_only_next: bool = False,
        prev_name: str | None = None,
    ) -> ModelResponse | None:
        """多轮补答确定性通道：明确补答缺项或 advised 状态补充明确环境条件。"""
        active_category, active_issue = active
        if prev_name is not None:
            environment = self._match_clarify_environment(
                state, text, active, require_clarification_action=False
            )
            if environment is None:
                return None
            query_args = {
                "category": active_category,
                "issue": active_issue,
                "environment": environment,
                "is_question": False,
                "new_issue": False,
            }
            order_id = state.get("support_order_id", "")
            if order_id:
                query_args["order_id"] = order_id
            return self._build_quality_query_response(
                query_args, "deterministic_quality_clarify_query", thread_id, user_id
            )
        verified = self._linked_single_snapshot(context, user_id, text)
        if verified is None:
            return None
        linked_id, snapshot = verified
        if memory_only_next and self._is_correction_or_reopen(raw_text, text, snapshot):
            return None
        if validate_issue_event(raw_text, text, "supplement", "same", snapshot)["validation_code"]:
            return None
        return ModelResponse(
            result=[
                AIMessage(
                    content="",
                    id=f"dqc-{uuid4().hex}",
                    name="deterministic_quality_clarify_memory",
                    tool_calls=[
                        {
                            "name": "record_issue_memory",
                            "args": {
                                "issue_id": linked_id,
                                "text": text,
                                "quote": text,
                                "event_type": "supplement",
                                "relation": "same",
                                "association_quote": text,
                            },
                            "id": f"mem-{uuid4().hex}",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )

    def _deterministic_feedback_turn(
        self,
        state,
        context,
        user_id: str,
        thread_id: str,
        *,
        text: str,
        active: tuple[str, str],
        raw_text: str = "",
        memory_only_next: bool = False,
        prev_name: str | None = None,
    ) -> ModelResponse | None:
        """多轮步骤反馈确定性通道：已执行具体排查步骤仍未解决时先记记忆再查方案。"""
        active_category, active_issue = active
        if prev_name is not None:
            if not match_troubleshooting_feedback(text, active_category, active_issue):
                return None
            query_args = {
                "category": active_category,
                "issue": active_issue,
                "environment": extract_explicit_environment(text),
                "is_question": True,
                "new_issue": False,
            }
            order_id = state.get("support_order_id", "")
            if order_id:
                query_args["order_id"] = order_id
            return self._build_quality_query_response(
                query_args, "deterministic_quality_feedback_query", thread_id, user_id
            )
        verified = self._linked_single_snapshot(context, user_id, text)
        if verified is None:
            return None
        linked_id, snapshot = verified
        if memory_only_next and self._is_correction_or_reopen(raw_text, text, snapshot):
            return None
        if (
            validate_issue_event(raw_text, text, "feedback", "same", snapshot)["validation_code"]
            is None
        ):
            event_type = "feedback"
        elif (
            validate_issue_event(raw_text, text, "supplement", "same", snapshot)["validation_code"]
            is None
        ):
            event_type = "supplement"
        else:
            return None
        return ModelResponse(
            result=[
                AIMessage(
                    content="",
                    id=f"dqf-{uuid4().hex}",
                    name="deterministic_quality_feedback_memory",
                    tool_calls=[
                        {
                            "name": "record_issue_memory",
                            "args": {
                                "issue_id": linked_id,
                                "text": text,
                                "quote": text,
                                "event_type": event_type,
                                "relation": "same",
                                "association_quote": text,
                            },
                            "id": f"mem-{uuid4().hex}",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )

    def _deterministic_safety_turn(
        self,
        state,
        context,
        user_id: str,
        thread_id: str,
        *,
        text: str,
        active: tuple[str, str],
        raw_text: str = "",
        prev_name: str | None = None,
    ) -> ModelResponse | None:
        """多轮安全风险确定性通道：先走原记忆校验，再签发一次性令牌直达原质量工具。"""
        active_category, _ = active
        if prev_name is not None:
            if (
                not thread_id
                or state.get("support_phase") not in {"advised", "awaiting_information"}
                or not match_followup_safety_risk(text, active_category)
            ):
                return None
            query_args = {
                "category": active_category,
                "issue": text,
                "environment": extract_explicit_environment(text),
                "is_question": True,
                "new_issue": False,
            }
            order_id = state.get("support_order_id", "")
            if order_id:
                query_args["order_id"] = order_id
            return self._build_quality_query_response(
                query_args, "deterministic_quality_safety_query", thread_id, user_id
            )
        verified = self._linked_single_snapshot(context, user_id, text)
        if verified is None:
            return None
        linked_id, snapshot = verified
        if getattr(context, "issue_id", None) and context.issue_id != linked_id:
            return None
        if self._is_correction_or_reopen(raw_text, text, snapshot):
            return None
        if validate_issue_event(raw_text, text, "supplement", "same", snapshot)["validation_code"]:
            return None
        return ModelResponse(
            result=[
                AIMessage(
                    content="",
                    id=f"dqs-{uuid4().hex}",
                    name="deterministic_quality_safety_memory",
                    tool_calls=[
                        {
                            "name": "record_issue_memory",
                            "args": {
                                "issue_id": linked_id,
                                "text": text,
                                "quote": text,
                                "event_type": "supplement",
                                "relation": "same",
                                "association_quote": text,
                            },
                            "id": f"mem-{uuid4().hex}",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )

    def _deterministic_quality_response(
        self, state, context, thread_id, execution=None, allowed_tools=None
    ):
        """对首轮人工/质量问句及多轮补答、步骤反馈与安全风险发官方 ModelResponse 直达原工具。"""
        if not self.deterministic_quality_routing:
            return None
        user_id = getattr(context, "user_id", None)
        if not user_id:
            return None
        messages = state.get("messages") or []
        if not messages:
            return None
        last = messages[-1]
        if execution is None:
            execution = refresh_dependencies(state, context, thread_id)
        next_tools = execution.get("next_tools") or []
        memory_only_next = (
            next_tools == ["record_issue_memory"] and not execution.get("requirements")
        )
        if next_tools and not (isinstance(last, HumanMessage) and memory_only_next):
            return None
        tool_set = self.argument_schemas if allowed_tools is None else allowed_tools

        # 阶段 1：处理首轮直达人工/质量问句，或复用当前质量上下文的多轮补答/步骤反馈/安全风险。
        if isinstance(last, HumanMessage):
            if not last.id:
                return None
            text = last.text.strip()
            if _is_presales_shopping_intent(text, state) and not has_safety_risk_term(text):
                return None
            if _is_active_return_supplement_turn(state, text):
                return None
            has_prior_human = any(isinstance(m, HumanMessage) for m in messages[:-1])
            if not has_prior_human:
                return self._deterministic_first_turn(
                    state,
                    context,
                    user_id,
                    thread_id,
                    text=text,
                    raw_text=last.text,
                    next_tools=next_tools,
                    tool_set=tool_set,
                )
            if (
                self.issue_repository is None
                or "record_issue_memory" not in tool_set
                or "query_quality_support" not in tool_set
            ):
                return None
            active = self._active_quality_context(state)
            if active is None:
                return None
            active_category, active_issue = active
            if (
                self._match_clarify_environment(
                    state, text, active, require_clarification_action=True
                )
                is not None
            ):
                return self._deterministic_clarify_turn(
                    state,
                    context,
                    user_id,
                    thread_id,
                    text=text,
                    active=active,
                    raw_text=last.text,
                    memory_only_next=memory_only_next,
                )
            last_advice = state.get("support_advice") or {}
            has_prior_advice = bool(displayed_advice_text(last_advice))
            if (
                has_prior_advice
                and state.get("support_phase") in {"advised", "awaiting_information"}
                and match_troubleshooting_feedback(text, active_category, active_issue)
            ):
                return self._deterministic_feedback_turn(
                    state,
                    context,
                    user_id,
                    thread_id,
                    text=text,
                    active=active,
                    raw_text=last.text,
                    memory_only_next=memory_only_next,
                )
            if (
                thread_id
                and state.get("support_phase") in {"advised", "awaiting_information"}
                and match_followup_safety_risk(text, active_category)
            ):
                return self._deterministic_safety_turn(
                    state,
                    context,
                    user_id,
                    thread_id,
                    text=text,
                    active=active,
                    raw_text=last.text,
                )
            return None

        # 阶段 2：紧接确定性记忆写入返回且无冲突/待澄清 -> 直接走原 query_quality_support。
        returned = self._validate_deterministic_memory_return(messages, last, tool_set)
        if returned is None:
            return None
        prev_name, text = returned
        if prev_name == "deterministic_quality_memory":
            return self._deterministic_first_turn(
                state, context, user_id, thread_id, text=text, prev_name=prev_name
            )
        active = self._active_quality_context(state)
        if active is None:
            return None
        if prev_name == "deterministic_quality_clarify_memory":
            return self._deterministic_clarify_turn(
                state, context, user_id, thread_id, text=text, active=active, prev_name=prev_name
            )
        if prev_name == "deterministic_quality_safety_memory":
            return self._deterministic_safety_turn(
                state, context, user_id, thread_id, text=text, active=active, prev_name=prev_name
            )
        return self._deterministic_feedback_turn(
            state, context, user_id, thread_id, text=text, active=active, prev_name=prev_name
        )

    def wrap_model_call(self, request, handler):
        """严格待确认指令用官方ModelResponse短路；其余调用白名单模型，工具仍经原节点。"""
        state = request.state
        last = state["messages"][-1]
        if isinstance(last, HumanMessage):
            # 仅确定性确认省去主模型；执行仍经官方tools节点和现有业务工具。
            confirmation = last.text.strip()
            if confirmation.endswith(("。", ".", "！", "!")):
                confirmation = confirmation[:-1]
            order_id = state.get("return_order_id", "")
            product_id = state.get("return_target_product_id", "")
            reason = state.get("return_reason", "")
            facts = state.get("return_reported_facts", {})
            valid_facts = isinstance(facts, dict) and all(
                isinstance(fact, dict)
                and isinstance(fact.get("value"), str)
                and fact.get("status") in {"explicit", "missing", "ambiguous", "conflict"}
                for fact in facts.values()
            )
            binding = {
                "order_id": order_id,
                "product_id": product_id,
                "reason": reason,
                "facts": {
                    key: {"value": fact["value"], "status": fact["status"]}
                    for key, fact in (facts.items() if valid_facts else [])
                },
            }
            if "revision" in state.get("return_confirmation_payload", {}):
                binding["revision"] = state.get("return_application_revision", 0)
            if (
                state.get("return_stage") == "awaiting_confirmation"
                and state.get("return_has_request")
                and not state.get("return_reason_update_pending")
                and not state.get("return_information_pending")
                and order_id
                and product_id
                and reason
                and valid_facts
                and state.get("return_confirmation_payload") == binding
                and confirmation == f"确认退货 {order_id}"
            ):
                return ModelResponse(
                    result=[
                        AIMessage(
                            content="",
                            name="deterministic_return_confirmation",
                            tool_calls=[
                                {
                                    "name": "handle_return",
                                    "args": {
                                        "order_id": order_id,
                                        "reason": reason,
                                        "target_product_id": product_id,
                                        "turn_kind": "confirm",
                                        "is_return_request": False,
                                    },
                                    "id": f"confirm-{uuid4().hex}",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    ]
                )
        thread_id = get_config().get("configurable", {}).get("thread_id", "")
        tools = [t for t in request.tools if getattr(t, "name", None) in self.argument_schemas]
        execution = refresh_dependencies(
            state,
            request.runtime.context,
            thread_id,
        )
        allowed_tools = {t.name for t in tools}
        if (
            isinstance(last, HumanMessage)
            and isinstance(request.runtime.context, ToolContext)
            and thread_id
            and "handoff_to_human" in allowed_tools
            and not execution["next_tools"]
        ):
            priority_topic = _match_priority_explicit_handoff(last.text, state)
            if priority_topic is not None:
                return ModelResponse(
                    result=[
                        AIMessage(
                            content="",
                            id=f"dqh-{uuid4().hex}",
                            name="deterministic_explicit_handoff",
                            tool_calls=[
                                {
                                    "name": "handoff_to_human",
                                    "args": {
                                        "reason": "用户明确要求人工",
                                        "topic": priority_topic,
                                        "request_human": True,
                                    },
                                    "id": f"hnd-{uuid4().hex}",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    ]
                )
        shortcut = self._deterministic_quality_response(
            state,
            request.runtime.context,
            thread_id,
            execution=execution,
            allowed_tools=allowed_tools,
        )
        if shortcut is not None:
            return shortcut
        if execution["next_tools"]:
            tools = [t for t in tools if t.name in execution["next_tools"]]
        else:
            if turn_tool_state(state)["suppress_recall_tool"]:
                tools = [t for t in tools if t.name != "recall_issue_memory"]
            latest_human = next(
                (m for m in reversed(state.get("messages") or []) if isinstance(m, HumanMessage)),
                None,
            )
            latest_text = latest_human.text.strip() if latest_human is not None else ""
            if latest_text:
                if (
                    "handle_return" in allowed_tools
                    and _is_active_return_supplement_turn(state, latest_text)
                ):
                    tools = [
                        t
                        for t in tools
                        if t.name not in {"query_quality_support", "record_issue_memory"}
                    ]
                elif (
                    "recommend_products" in allowed_tools
                    and _is_pure_presales_shopping_query(latest_text, state)
                ):
                    tools = [
                        t
                        for t in tools
                        if t.name not in {"query_quality_support", "record_issue_memory"}
                    ]
        return handler(request.override(tools=tools))

    def wrap_tool_call(self, request, handler):
        """仅执行整批预检允许的原调用，真实执行仍交官方handler，不重排或重放。"""
        decision = request.state.get("tool_execution", {})
        last = request.state["messages"][-1]
        thread_id = request.runtime.config.get("configurable", {}).get("thread_id", "")
        context = request.runtime.context
        user_id = context.user_id if isinstance(context, ToolContext) else ""
        fast_safety_authorized = self._consume_safety_fast_handoff_call(
            request.tool_call["id"], thread_id, user_id
        )
        if decision.get("batch_id") != last.id:
            decision = evaluate_batch(
                request.state,
                context,
                thread_id,
                self.argument_schemas,
            )
        error = decision["errors"].get(request.tool_call["id"])
        if decision["allowed"] and decision["call_keys"].get(
            request.tool_call["id"]
        ) != tool_call_key(request.tool_call):
            error = {
                "code": "TOOL_BATCH_STATE_CHANGED",
                "message": "调用与预检不一致，请重新核对当前状态。",
            }
        if (
            error is None
            and decision["allowed"]
            and request.tool_call["name"] == "query_quality_support"
        ):
            latest_human = next(
                (
                    m
                    for m in reversed(request.state.get("messages") or [])
                    if isinstance(m, HumanMessage)
                ),
                None,
            )
            latest_text = latest_human.text.strip() if latest_human is not None else ""
            if _is_active_return_supplement_turn(request.state, latest_text):
                error = {
                    "code": "ACTIVE_RETURN_FLOW_GUARD",
                    "message": (
                        "当前会话正处于进行中的退货流程，且用户本轮是在补充症状并维持或调整退货申请，并未请求故障排查。"
                        "请勿调用 query_quality_support，改用 handle_return"
                        "（turn_kind='provide_information', is_return_request=false；"
                        "若保持原原因用 reason_update='keep' 并通过 reported_facts 记录症状）"
                        "继续退货引导。"
                    ),
                }
            elif _is_pure_presales_shopping_query(latest_text, request.state):
                error = {
                    "code": "PRESALES_ROUTE_REQUIRED",
                    "message": (
                        "当前用户提问属于售前选品/导购需求（包含品类、预算或功能偏好且无设备故障描述），"
                        "请调用 recommend_products 进行商品推荐，不要调用 query_quality_support。"
                    ),
                }
        if error is None and decision["allowed"]:
            started = time.perf_counter()
            outcome = "exception"
            code, error_type, memory_status = None, None, None
            exec_request = request
            if (
                fast_safety_authorized
                and request.tool_call["name"] == "query_quality_support"
                and isinstance(context, ToolContext)
            ):
                fast_context = context.model_copy(update={"fast_safety_handoff": True})
                exec_request = replace(
                    request, runtime=replace(request.runtime, context=fast_context)
                )
            try:
                result = handler(exec_request)
                message = result
                if isinstance(result, Command):
                    message = next(
                        (
                            m
                            for m in (result.update or {}).get("messages", [])
                            if isinstance(m, ToolMessage)
                            and m.tool_call_id == request.tool_call["id"]
                        ),
                        None,
                    )
                payload = tool_payload(message) if isinstance(message, ToolMessage) else {}
                outcome = (
                    "success"
                    if payload.get("ok") is True
                    else ("business_error" if payload.get("ok") is False else "unknown")
                )
                code = (payload.get("error") or {}).get("code") or payload.get("code")
                memory_status = payload.get("memory_status")
                return result
            except Exception as exc:
                error_type = type(exc).__name__
                raise
            finally:
                emit_diagnostic(
                    "tool_execution_diagnostic",
                    {
                        "stage": "tool_execution",
                        "scope_id": decision["scope_id"],
                        "batch_id": decision["batch_id"],
                        "tool": request.tool_call["name"],
                        "call_id": request.tool_call["id"],
                        "executed": True,
                        "outcome": outcome,
                        "error_code": code,
                        "error_type": error_type,
                        "memory_status": memory_status,
                        "seconds": time.perf_counter() - started,
                    },
                    config=request.runtime.config,
                )
        error = error or {
            "code": "TOOL_BATCH_REJECTED",
            "message": "本批尚未执行，请按前置要求处理。",
        }
        result = ToolResult.failure(error["code"], error["message"])
        if error.get("fields"):
            result = result.model_copy(update={"data": {"validation_fields": error["fields"]}})
        emit_diagnostic(
            "tool_execution_diagnostic",
            {
                "stage": "tool_rejected",
                "scope_id": decision["scope_id"],
                "batch_id": decision["batch_id"],
                "tool": request.tool_call["name"],
                "call_id": request.tool_call["id"],
                "executed": False,
                "error_code": error["code"],
                "seconds": None,
            },
            config=request.runtime.config,
        )
        return ToolMessage(
            content=result.model_dump_json(),
            artifact=result.model_dump(mode="json"),
            tool_call_id=request.tool_call["id"],
            name=request.tool_call["name"],
            status="error",
        )
