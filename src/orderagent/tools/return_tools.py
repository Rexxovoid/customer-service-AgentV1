import json
import re
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from typing import Literal
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, uuid5

from langchain.tools import ToolRuntime, tool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.types import Command

from orderagent.integrations.handoff import HandoffGateway
from orderagent.integrations.ragflow import (
    RAG_ERROR_MESSAGES,
    rag_error_code,
    sanitize_policy_text,
)
from orderagent.integrations.returns import ReturnGateway
from orderagent.repositories.after_sales_repository import AfterSalesRepository
from orderagent.repositories.order_repository import OrderRepository
from orderagent.schemas.order_schema import StoredOrder, ToolContext, ToolResult
from orderagent.schemas.return_schema import (
    RETURN_COMPLETED_STATUSES,
    RETURN_PROCESSING_STATUSES,
    ReturnLinkRequest,
    ReturnLinkResponse,
    ReturnOperation,
    ReturnQuery,
)
from orderagent.schemas.support_schema import ReportedFact, SupportQuery
from orderagent.tools.session_policy import (
    AUTO_HANDOFF_FROM,
    HANDOFF_SUGGESTION,
    SUGGEST_HANDOFF_FROM,
    advance_question,
)
from orderagent.tools.support_tools import support_reply, transfer_support

CST = timezone(timedelta(hours=8))

_POLICY_ONLY_NO_APPLY_RE = re.compile(
    r"(?:先)?只(?:是)?(?:问|咨询|了解|看看|查|核对)(?:一?下)?[^，,。！？!?;；]{0,20}(?:规则|政策|条件|退货)?|"
    r"(?:就|只是)是?想?问一?[问下]|先问一?[下问](?:规则|政策|条件|退货|能不能退)|"
    r"(?:暂时?|先|并|还)?(?:不|不太|没打算|不想|没想好|未打算|不会)(?:太)?(?:想|要|打算)?(?:申请|办理|发起)?退货|"
    r"(?:^|[，,。！？!?;；、\s])(?:暂|先)?不申请(?=[，,。！？!?;；：:\s]|$)|"
    r"先不退|暂不退|不退货|不太想退|还没想好退不退|没决定(?:要?不?要|退不)退|"
    r"(?:不是|并非)(?:要|在)?(?:申请|办理)?退货|"
    r"不要(?:帮我)?(?:申请|办理|开|建)退货|"
    r"(?:如果|假如|假设|要是|万一)[^，,。！？!?;；]{0,16}(?:申请|要|想|办理)退|"
    r"(?:申请|想|要|办理|打算|准备)退(?:货|掉|了|回)?的话|"
    r"(?:他说|她说|朋友说|别人说|有人说|引用|举例)"
)
_RETURN_POLICY_QUERY_FOLLOW_PAT = (
    r"(?!的话|之后|后|需要|要什么|什么条件|条件|流程|规则|政策|期限|多久|几天|大概|"
    r"一般|通常|运费|邮费|退款|怎么|如何|谁出|谁承担|吗|么|呢|[？?])"
)
_EXPLICIT_RETURN_APPLY_RE = re.compile(
    r"(?<!能)(?<!可以)(?<!是否)(?<!能否)(?<!能不能)(?<!可不可以)"
    r"(?<!怎么)(?<!如何)(?<!咋)(?<!不)(?<!没)(?<!未)(?<!别)"
    r"(?:我)?(?:明确|正式|现在)?(?:申请|发起|办理|提交)退货"
    rf"{_RETURN_POLICY_QUERY_FOLLOW_PAT}|"
    r"(?<!不)(?<!没)(?<!未)(?<!别)(?:我)?(?:明确)?(?:想|要|打算|准备)(?:把[^，,。！？!?;；]{0,16})?"
    rf"(?:退货|退掉|退了|退回){_RETURN_POLICY_QUERY_FOLLOW_PAT}|"
    r"(?:这单|这个|这副|这把|该订单|订单[^，,。！？!?;；]{0,24})[^，,。！？!?;；]{0,24}"
    rf"(?<!不)(?<!没)(?:我要退|我想退|想退掉|想退了|申请退){_RETURN_POLICY_QUERY_FOLLOW_PAT}"
)
_POLICY_QUESTION_INTERROGATIVE_RE = re.compile(
    r"(?:运费|邮费|多久|几天|怎么算|谁出|谁承担|什么条件|怎么退|能退吗|可以退吗|退多少钱)"
)
_ORDER_ID_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9-])[A-Za-z]{2,}(?:-[A-Za-z0-9]+){2,}(?![A-Za-z0-9-])"
)
_GENERIC_POLICY_REASON_RE = re.compile(
    r"^(?:(?:耳机|鼠标|键盘)?退货(?:规则|政策|条件|期限|流程|说明)|规则咨询|咨询退货规则)$"
)
_EXPLICIT_REASON_EXTRACT_RE = re.compile(
    r"(?:退货)?原因(?:是|为|[：:])\s*([^，,。！？!?;；\r\n]{1,60})"
)


def _is_explicit_return_application(text: str) -> bool:
    """代码强制区分明确申请退货（含“请先核对不要执行”等暂缓最终执行表达）与纯规则咨询。"""
    src = (text or "").strip()
    if not src or _POLICY_ONLY_NO_APPLY_RE.search(src):
        return False
    if (
        ("？" in src or "?" in src)
        and _POLICY_QUESTION_INTERROGATIVE_RE.search(src)
        and "明确申请退货" not in src
        and "正式申请退货" not in src
        and not _ORDER_ID_CANDIDATE_RE.search(src)
    ):
        return False
    return bool(_EXPLICIT_RETURN_APPLY_RE.search(src))


def _extract_single_owned_order_id(
    text: str, repository: OrderRepository, user_id: str
) -> str:
    """仅从用户本轮原话字面出现的编码中核验唯一本人订单，绝不枚举或越权绑定。"""
    if not text or not user_id:
        return ""
    owned: list[str] = []
    for token in dict.fromkeys(_ORDER_ID_CANDIDATE_RE.findall(text)):
        order = repository.find_owned(token, user_id)
        if order is not None and order.id not in owned:
            owned.append(order.id)
    return owned[0] if len(owned) == 1 else ""


def _extract_explicit_reason_fallback(text: str) -> str:
    """当误判 policy_question 被纠偏为 request 且模型未传原因时，从原话提取逐字原因片段。"""
    match = _EXPLICIT_REASON_EXTRACT_RE.search(text or "")
    return match.group(1).strip() if match else ""


_REASON_REPLACE_HARD_BLOCK_RE = re.compile(
    r"(?:不要|别|不用|不必|并非|不是在?|暂时?不|先不|并没有|没打算|不打算)"
    r"(?:把)?(?:这次|本次|该)?(?:退货|申请)?(?:原因|理由)?(?:改|换|变更|修改|动)|"
    r"不(?:改|换|变更|修改)(?:这次|本次|该)?(?:退货|申请)?(?:原因|理由)|"
    r"(?:原因|理由)先不变|"
    r"这只是补一句|顺嘴说一?下|顺便补一?句|不过还按|"
    r"(?:他说|她说|别人说|有人说|朋友说|引用|举例)"
)
_REASON_REPLACE_QUOTE_CHAR_RE = re.compile(r"[“”‘’「」『』\"']")
_EXPLICIT_REASON_REPLACE_RE = re.compile(
    r"(?:(?:退货|申请)?原因|理由)?(?:从[^，,。！？!?;；]{1,24})?"
    r"(?:改为|改成|换成|换为|变更为|修改为|更改为|改写成)|"
    r"(?:修改|更改|变更|换一下|改一下)(?:这次|本次|该)?(?:申请|退货原因|原因)|"
    r"(?:你|帮我)?(?:改下|换下)|"
    r"(?:请)?(?:按|按照|用|以)(?!什么|啥|哪[个种项])[^，,。！？!?;；]{1,24}"
    r"(?:这个原因|作为(?:新的?)?(?:退货)?原因|办理|处理|申请|核对)|"
    r"(?:还是|直接)(?:按|按照|用|以)(?!什么|啥|哪[个种项])[^，,。！？!?;；]{1,24}退(?:吧|货|掉)?|"
    r"(?:刚才的?|之前的?|原先的?)(?:退货)?(?:原因|理由)(?:说得?不准确|说错了|填错了|写错了)"
)
_EXPLICIT_REPLACE_TARGET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:还是|直接|请)?(?:按|按照|用|以)(?!什么|啥|哪[个种项])"
        r"(?P<target>[^，,。！？!?;；]{1,24}?)"
        r"(?:退(?:吧|货|掉)?|这个原因|作为(?:新的?)?(?:退货)?原因|办理|处理|申请|核对)"
    ),
    re.compile(
        r"(?:改为|改成|换成|换为|变更为|修改为|更改为|改写成)(?!什么|啥|哪[个种项])"
        r"(?P<target>[^，,。！？!?;；]{1,24}?)(?:退(?:吧|货|掉)?|吧|了|哈|啊|$|[，,。！？!?;；])"
    ),
)
_INTERROGATIVE_TARGET_RE = re.compile(r"什么|啥|哪[个种项]")
_PURE_CURRENT_REASON_INQUIRY_RE = re.compile(
    r"(?:请说明|告诉我|问一?下|看看|查一?下)?(?:当前|现在|目前)[^，,。！？!?;；]{0,12}"
    r"(?:按什么|是什么|用的?[啥什]么?|写的?[啥什]么?)(?:退货)?(?:原因|理由)|"
    r"(?:你)?(?:现在|目前|当前)?(?:给我)?写的?[啥什]么?(?:退货)?(?:原因|理由)|"
    r"(?:当前|目前|现在)(?:的)?(?:申请|退货)?(?:原因|理由)(?:是|为)?(?:什么|啥)"
)
_BENIGN_SEP_RE = re.compile(r"[\s,，、；;：:]")
_SENTENCE_BREAK_CHARS = frozenset("。！？!?\r\n")
_DATE_FIELDS = frozenset({"purchase_date", "receipt_date", "notice_date"})
_CALENDAR_DATE_RE = re.compile(
    r"(?<!\d)(?P<y1>\d{4})\s*年\s*(?P<m1>\d{1,2})\s*月\s*(?P<d1>\d{1,2})\s*[日号]?|"
    r"(?<!\d)(?P<y2>\d{4})[-/.](?P<m2>\d{1,2})[-/.](?P<d2>\d{1,2})(?!\d)"
)
_MONTH_DAY_DATE_RE = re.compile(
    r"(?<!\d)(?P<m>\d{1,2})\s*月\s*(?P<d>\d{1,2})\s*[日号]"
)
_CLAUSE_BREAK_RE = re.compile(r"[，,。！？!?;；\r\n]+")
_MISSING_PLACEHOLDER_RE = re.compile(
    r"^(?:未提供|未说明|未提及|未告知|未填写|未给出|未注明|未知|不清楚|不详|"
    r"没有提供|没有说明|没有提及|无|空|none|null|n/a|unknown|missing|"
    r"(?:用户)?(?:暂)?(?:未|没有)(?:提供|说明|提及|告知|填写|给出)[^0-9]{0,12})$",
    re.I,
)
_DATE_ROLE_CUES: dict[str, re.Pattern[str]] = {
    "purchase_date": re.compile(r"购买|下单|买于|买的|买了"),
    "receipt_date": re.compile(r"签收|收到|收货|到货"),
    "notice_date": re.compile(r"提出|申请|通知|联系|要求退"),
}
_NEGATED_DATE_ROLE_PREFIX_RE = re.compile(
    r"(?:还未|还没|还没有|尚未|并未|暂未|未曾|没有|没|未|不)(?:完全|正式)?$"
)
_FORWARD_DATE_LINK_RE = re.compile(r"(?:于|在|为|是|[:：])\s*$")
_FACT_FIELD_LABELS: dict[str, str] = {
    "reason": "退货原因",
    "symptom": "故障表现",
    "purchase_date": "购买时间",
    "receipt_date": "签收时间",
    "notice_date": "提出退货的时间",
    "condition": "商品状态",
    "exception": "适用例外",
    "product_model": "商品型号",
    "activation": "激活情况",
    "wear": "使用磨损情况",
    "exception_acknowledgement": "购买时的例外确认",
    "store_promise": "店铺承诺",
    "other": "补充信息",
}
_VAGUE_DATE_RE = re.compile(
    r"前几天|前些天|前阵子|几天前|好几天|最近|不久前|大概|大约|左右|差不多|"
    r"好像|似乎|可能|应该|记不清|不太记得|忘了|不确定|上周|上个月|半个月|几周|一阵子|之前|以前|早些时候"
)
_CONCRETE_RELATIVE_DAY_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"大前天"), -3),
    (re.compile(r"前天|前日"), -2),
    (re.compile(r"昨天|昨日"), -1),
    (re.compile(r"今天|今日|当天|当日"), 0),
    (re.compile(r"([1-7])\s*天前"), -100),  # 动态负偏移
    (re.compile(r"签收后?第\s*([1-7])\s*[天日]"), -200),  # 签收后第N天
)
_JUST_RECEIVED_RE = re.compile(r"刚签收|刚收到")
_FACT_DOMAIN_CUES: dict[str, re.Pattern[str]] = {
    "condition": re.compile(
        r"配件|包装|外观|完好|齐全|损坏|破损|划痕|污渍|磨损|维修|修过|拆封|拆开|原装|完整|全新|功能|赠品|缺少|缺失"
    ),
    "wear": re.compile(r"磨损|划痕|磕碰|刮花|使用痕迹|痕迹|污渍|外观|完好|全新|成色|破损|损坏"),
    "activation": re.compile(r"激活|绑定|注册|开机|配对|通电|使用过|未用|没用"),
    "exception": re.compile(r"定制|定作|刻字|个性化|专属|特制|例外|无理由|拆封|不可退|不支持"),
    "exception_acknowledgement": re.compile(
        r"确认|例外|无理由|告知|提示|同意|勾选|协议|说明|不支持|不适用"
    ),
    "store_promise": re.compile(r"承诺|保证|答应|客服说|店铺|商家|包邮|延保|运费|质保|退换"),
}
_POLARITY_STEM_CHECKS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    # (negative_pattern, affirmative_pattern)
    (
        re.compile(r"(?:未|没|没有|未曾|无)(?:进行|任何|经过)?激活"),
        re.compile(r"(?:已|已经)(?:进行|完成)?激活|(?<!未)(?<!没)(?<!没有)激活(?:了|过)"),
    ),
    (
        re.compile(
            r"(?:无|未|没|没有)(?:外观|表面|使用|明显|轻微|严重|任何){0,3}"
            r"(?:磨损|划痕|磕碰|刮花|破损|损坏|痕迹)|完好(?:无损)?"
        ),
        re.compile(
            r"(?<!没)(?:有|存在|出现|已|已经)(?:外观|表面|使用|明显|轻微|严重|较多|一定){0,3}"
            r"(?:磨损|划痕|磕碰|刮花|破损|损坏|痕迹)|"
            r"(?<!无)(?<!未)(?<!没)(?<!没有)(?:轻微|明显|严重)(?:外观|表面|使用)?"
            r"(?:磨损|划痕|磕碰|刮花|破损|损坏)|"
            r"(?:磨损|划痕|磕碰|刮花|破损|损坏)(?:明显|严重)"
        ),
    ),
    (
        re.compile(r"(?:不是|非|未|没|没有)(?:私人|个性化|专属|消费者)?(?:定制|定作)"),
        re.compile(
            r"(?<!不)(?:属于|是)(?:私人|个性化|专属|消费者)?(?:定制|定作)|"
            r"(?<!不是)(?<!非)(?<!未)(?<!没)(?<!没有)(?:私人|个性化)?(?:定制|定作)(?:款|刻字|商品|版)|"
            r"(?<!不是)(?<!非)(?<!未)(?<!没)(?<!没有)刻字定制"
        ),
    ),
    (
        re.compile(r"(?:未|没|没有|无)(?:进行|经过|任何)?维修|没修过"),
        re.compile(
            r"(?:已|已经)(?:进行|经过)?维修|(?<!未)(?<!没)(?<!没有)维修过|(?<!没)修过"
        ),
    ),
    (
        re.compile(r"(?:未|没|没有)(?:勾选|签字|明确)?确认"),
        re.compile(
            r"(?:已|已经)(?:勾选|签字|明确)?确认|"
            r"(?<!未)(?<!没)(?<!没有)确认(?:过|了)|"
            r"(?<!未)(?<!没)(?<!没有)(?<!不)确认(?:不适用|例外)"
        ),
    ),
    (
        re.compile(r"配件(?:齐全|完整|都在|无缺|完好)"),
        re.compile(
            r"(?<!无)(?<!不)(?:缺|缺少|缺失|少了|丢了|遗失).{0,4}配件|"
            r"配件(?:缺失|不全|缺少|少了|不齐)"
        ),
    ),
)
# 字段到其允许匹配的极性词干索引映射（store_promise 自由文本不放宽逐字引用）。
_FIELD_POLARITY_STEM_INDICES: dict[str, tuple[int, ...]] = {
    "activation": (0,),
    "wear": (1,),
    "exception": (2,),
    "condition": (1, 3, 5),
    "exception_acknowledgement": (4,),
}


def _find_quote_in_text(quote: str, text: str) -> str | None:
    """在用户原文中查找逐字引用；仅容忍句内空白与逗号/顿号/分号等良性分隔符差异并返回真实原文切片。"""
    q = (quote or "").strip()
    src = text or ""
    if not q or not src:
        return None
    if q in src:
        return q
    if any(ch in _SENTENCE_BREAK_CHARS for ch in q):
        return None
    q_core = _BENIGN_SEP_RE.sub("", q)
    if not q_core:
        return None
    # 按句切分匹配，禁止跨越句号/问号/感叹号/换行拼接不同句子。
    seg_start = 0
    for idx, ch in enumerate(src + "\n"):
        if ch not in _SENTENCE_BREAK_CHARS and idx < len(src):
            continue
        segment = src[seg_start:idx]
        if segment:
            chars: list[str] = []
            positions: list[int] = []
            for pos, sch in enumerate(segment):
                if not _BENIGN_SEP_RE.fullmatch(sch):
                    chars.append(sch)
                    positions.append(seg_start + pos)
            joined = "".join(chars)
            hit = joined.find(q_core)
            if hit != -1:
                orig_start = positions[hit]
                orig_end = positions[hit + len(q_core) - 1] + 1
                return src[orig_start:orig_end]
        seg_start = idx + 1
    return None


def _extract_explicit_calendar_dates(text: str) -> list[date]:
    """仅解析显式公历年月日（ISO/斜杠/点分/中文年月日），不推算相对时间。"""
    found: list[date] = []
    for match in _CALENDAR_DATE_RE.finditer(text or ""):
        y_s = match.group("y1") or match.group("y2")
        m_s = match.group("m1") or match.group("m2")
        d_s = match.group("d1") or match.group("d2")
        try:
            parsed = date(int(y_s), int(m_s), int(d_s))
        except ValueError:
            continue
        if parsed not in found:
            found.append(parsed)
    return found


def _extract_concrete_relative_days(text: str) -> list[tuple[int, str]]:
    """提取明确单日相对日期（如昨日/昨天/今天/前天/N天前）及相对偏移，排除含模糊修饰语的表达。"""
    src = (text or "").strip()
    if not src or _VAGUE_DATE_RE.search(src):
        return []
    hits: list[tuple[int, str]] = []
    occupied: list[tuple[int, int]] = []
    for pattern, base_offset in _CONCRETE_RELATIVE_DAY_PATTERNS:
        for match in pattern.finditer(src):
            span = match.span()
            if any(not (span[1] <= a or span[0] >= b) for a, b in occupied):
                continue
            if base_offset == -100:
                offset = -int(match.group(1))
            elif base_offset == -200:
                offset = 100 + int(match.group(1))
            else:
                offset = base_offset
            occupied.append(span)
            hits.append((offset, match.group(0)))
    if not hits:
        just_match = _JUST_RECEIVED_RE.search(src)
        if just_match is not None:
            hits.append((0, just_match.group(0)))
    return hits


def _extract_month_days(text: str) -> list[tuple[int, int]]:
    """提取无年份的显式月日（如 10月20日），用于拦截并回退模型臆测年份。"""
    found: list[tuple[int, int]] = []
    for match in _MONTH_DAY_DATE_RE.finditer(text or ""):
        m, d = int(match.group("m")), int(match.group("d"))
        if 1 <= m <= 12 and 1 <= d <= 31 and (m, d) not in found:
            found.append((m, d))
    return found


def _locate_descriptive_clause(field: str, quote: str, value: str, text: str) -> str | None:
    """当描述性字段的 quote 有轻微同义措辞偏差（如原文“无磨损”模型写成“无外观磨损”）时，
    按分句匹配同域且同极性的用户逐字原句；严格拦截无关文本、跨句拼凑、极性反转与冲突分句。
    """
    q = (quote or "").strip()
    v = (value or "").strip()
    src = text or ""
    if not q or not src or any(ch in _SENTENCE_BREAK_CHARS for ch in q):
        return None
    stem_indices = _FIELD_POLARITY_STEM_INDICES.get(field)
    cue = _FACT_DOMAIN_CUES.get(field)
    if not stem_indices or cue is None or not cue.search(q):
        return None
    q_sides: dict[int, str] = {}
    for idx in stem_indices:
        neg_re, aff_re = _POLARITY_STEM_CHECKS[idx]
        q_neg = bool(neg_re.search(q)) or (bool(v) and bool(neg_re.search(v)))
        q_aff = bool(aff_re.search(q)) or (bool(v) and bool(aff_re.search(v)))
        if q_neg and q_aff:
            return None
        if q_neg:
            q_sides[idx] = "neg"
        elif q_aff:
            q_sides[idx] = "aff"
    if not q_sides:
        return None
    matched_clauses: list[str] = []
    for raw_clause in _CLAUSE_BREAK_RE.split(src):
        clause = raw_clause.strip()
        if not clause:
            continue
        # 先跨全部分句执行极性矛盾检查（防“配件齐全，但修过一次”等跨分句否定遗漏）。
        if _polarity_contradicts(q, clause) or (v and _polarity_contradicts(v, clause)):
            return None
        if not cue.search(clause):
            continue
        clause_same_side = False
        for idx, expected_side in q_sides.items():
            neg_re, aff_re = _POLARITY_STEM_CHECKS[idx]
            c_neg = bool(neg_re.search(clause))
            c_aff = bool(aff_re.search(clause))
            if c_neg and c_aff:
                return None
            if (expected_side == "neg" and c_neg) or (expected_side == "aff" and c_aff):
                clause_same_side = True
        if clause_same_side:
            matched_clauses.append(clause)
    if len(matched_clauses) == 1:
        return matched_clauses[0]
    if len(matched_clauses) > 1:
        # 全部候选分句已逐一通过极性一致性与无冲突校验，优先取与 quote 共享域关键词的片段。
        q_tokens = {m.group(0) for m in cue.finditer(q)}
        for clause in matched_clauses:
            if any(tok in clause for tok in q_tokens):
                return clause
        return matched_clauses[0]
    return None


def _scan_clause_date_tokens(clause: str) -> list[tuple[int, int, str, object]]:
    """按原文顺序提取分句内全部非重叠公历日期与单日相对日期位置。"""
    tokens: list[tuple[int, int, str, object]] = []
    occupied: list[tuple[int, int]] = []
    for match in _CALENDAR_DATE_RE.finditer(clause):
        y_s = match.group("y1") or match.group("y2")
        m_s = match.group("m1") or match.group("m2")
        d_s = match.group("d1") or match.group("d2")
        try:
            parsed = date(int(y_s), int(m_s), int(d_s))
        except ValueError:
            continue
        span = match.span()
        occupied.append(span)
        tokens.append((span[0], span[1], "cal", parsed))
    if not _VAGUE_DATE_RE.search(clause):
        for pattern, base_offset in _CONCRETE_RELATIVE_DAY_PATTERNS:
            for match in pattern.finditer(clause):
                span = match.span()
                if any(not (span[1] <= a or span[0] >= b) for a, b in occupied):
                    continue
                if base_offset == -100:
                    offset = -int(match.group(1))
                elif base_offset == -200:
                    offset = 100 + int(match.group(1))
                else:
                    offset = base_offset
                occupied.append(span)
                tokens.append((span[0], span[1], "rel", offset))
        if not any(kind == "rel" for _, _, kind, _ in tokens):
            just_match = _JUST_RECEIVED_RE.search(clause)
            if just_match is not None:
                span = just_match.span()
                if not any(not (span[1] <= a or span[0] >= b) for a, b in occupied):
                    occupied.append(span)
                    tokens.append((span[0], span[1], "rel", 0))
    tokens.sort(key=lambda item: item[0])
    return tokens


def _scan_role_cues(segment: str) -> list[tuple[int, int, str, bool]]:
    """提取片段内全部日期角色词及其是否被否定修饰（如“还没签收”“未签收”“没收到”）。"""
    found: list[tuple[int, int, str, bool]] = []
    for role_name, role_re in _DATE_ROLE_CUES.items():
        for match in role_re.finditer(segment):
            prefix = segment[: match.start()].rstrip()
            negated = bool(_NEGATED_DATE_ROLE_PREFIX_RE.search(prefix))
            found.append((match.start(), match.end(), role_name, negated))
    found.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    return found


def _locate_date_clause(field: str, quote: str, value: str, text: str) -> str | None:
    """当日期 quote 仅因公历格式差异（2026-10-20↔2026年10月20日）或单日相对同义词（昨日↔昨天）
    未逐字命中时，按单 token 紧邻非否定角色锚定用户真实片段；严禁跨日期、跨角色或放行未签收。
    """
    q = (quote or "").strip()
    src = text or ""
    if (
        field not in _DATE_FIELDS
        or not q
        or not src
        or any(ch in _SENTENCE_BREAK_CHARS for ch in q)
        or _VAGUE_DATE_RE.search(q)
    ):
        return None
    role_re = _DATE_ROLE_CUES.get(field)
    if role_re is None:
        return None
    q_dates = _extract_explicit_calendar_dates(q)
    q_rel = _extract_concrete_relative_days(q)
    if len(q_dates) == 1:
        target_kind: str = "cal"
        target_val: object = q_dates[0]
    elif len(q_rel) == 1 and not q_dates and role_re.search(q):
        target_kind = "rel"
        target_val = q_rel[0][0]
    else:
        return None
    # 若 quote 自身的角色词已被否定（如“还没签收”），不放宽匹配。
    q_roles = _scan_role_cues(q)
    if any(r == field and neg for _, _, r, neg in q_roles):
        return None
    hits: list[str] = []
    for raw_clause in _CLAUSE_BREAK_RE.split(src):
        clause = raw_clause.strip()
        if not clause:
            continue
        tokens = _scan_clause_date_tokens(clause)
        if not tokens:
            continue
        for idx, (tok_start, tok_end, kind, val) in enumerate(tokens):
            if kind != target_kind or val != target_val:
                continue
            prev_end = tokens[idx - 1][1] if idx > 0 else 0
            next_start = tokens[idx + 1][0] if idx + 1 < len(tokens) else len(clause)
            right_seg = clause[tok_end : min(next_start, tok_end + 8)]
            right_roles = _scan_role_cues(right_seg)
            if right_roles:
                r_start, r_end, r_name, r_neg = right_roles[0]
                if r_name == field and not r_neg:
                    hits.append(clause[tok_start : tok_end + r_end])
                continue
            # 右侧无任何角色词时，仅在无前驱日期或存在明确前向连接词（于/为/是/：）时检查左侧角色。
            left_seg = clause[prev_end:tok_start]
            if prev_end > 0 and not _FORWARD_DATE_LINK_RE.search(left_seg):
                continue
            left_window_start = max(0, len(left_seg) - 8)
            left_window = left_seg[left_window_start:]
            left_roles = _scan_role_cues(left_window)
            if left_roles:
                l_start, _, l_name, l_neg = left_roles[-1]
                if l_name == field and not l_neg:
                    abs_start = prev_end + left_window_start + l_start
                    hits.append(clause[abs_start:tok_end])
    if len(hits) == 1:
        return hits[0]
    return None


def _is_skippable_missing_fact(fact: ReportedFact) -> bool:
    """识别模型对用户未提及字段误传的占位 status=missing 项，避免假报 UNSUPPORTED_USER_FACT。"""
    if fact.status != "missing":
        return False
    q = (fact.quote or "").strip()
    v = (fact.value or "").strip()
    if any(ch.isdigit() for ch in q) or any(ch.isdigit() for ch in v):
        return False
    q_ok = not q or bool(_MISSING_PLACEHOLDER_RE.match(q))
    v_ok = not v or bool(_MISSING_PLACEHOLDER_RE.match(v))
    return q_ok and v_ok


def _ground_date_fact(
    raw_value: str, canonical_quote: str, input_status: str
) -> tuple[bool, str, str, str | None]:
    """对日期字段执行确定性原文校验与三层状态归一（明确公历 / 明确单日相对 / 模糊待澄清）。

    返回 (valid, normalized_value, normalized_status, diagnostic_change)。
    """
    value_dates = _extract_explicit_calendar_dates(raw_value)
    quote_dates = _extract_explicit_calendar_dates(canonical_quote)
    quote_vague = bool(_VAGUE_DATE_RE.search(canonical_quote))
    value_vague = bool(_VAGUE_DATE_RE.search(raw_value))
    quote_rel = _extract_concrete_relative_days(canonical_quote)
    value_rel = _extract_concrete_relative_days(raw_value)

    # 1) 用户原文含明确公历日期
    if quote_dates:
        if len(value_dates) == 1:
            if value_dates[0] in quote_dates:
                norm_status = "conflict" if input_status == "conflict" else (
                    "ambiguous" if (quote_vague or value_vague) else "explicit"
                )
                return True, value_dates[0].isoformat(), norm_status, None
            return False, raw_value, input_status, "unsupported_value"
        if len(quote_dates) == 1 and (
            _find_quote_in_text(raw_value, canonical_quote) is not None
            or input_status != "explicit"
        ):
            norm_status = "conflict" if input_status == "conflict" else (
                "ambiguous" if (quote_vague or value_vague) else "explicit"
            )
            return True, quote_dates[0].isoformat(), norm_status, None
        if input_status == "explicit":
            return False, raw_value, input_status, "unsupported_value"

    # 2) 用户原文无公历日期，但模型输出了公历日期：
    #    - 若原文为明确单日相对日期（如“昨日签收”），绝不采信模型推算ISO，回退保存用户原文；
    #    - 若原文为明确月日（如“10月20日签收”）且月日一致，绝不采信模型臆测年份，回退保存用户原文；
    #    - 否则（如“购买不到七天”捏造签收日期）严格拒绝 UNSUPPORTED_USER_FACT。
    if value_dates and not quote_dates:
        if quote_rel and not quote_vague:
            norm_status = "conflict" if input_status == "conflict" else "explicit"
            return True, canonical_quote, norm_status, "reverted_inferred_date_to_quote"
        quote_md = _extract_month_days(canonical_quote)
        if (
            len(value_dates) == 1
            and not quote_vague
            and (value_dates[0].month, value_dates[0].day) in quote_md
        ):
            norm_status = "conflict" if input_status == "conflict" else "explicit"
            return True, canonical_quote, norm_status, "reverted_inferred_year_to_quote"
        return False, raw_value, input_status, "unsupported_value"

    # 3) 明确单日相对日期（如昨日签收/昨天签收/今天提出/前天）：不推算ISO，但状态确定为explicit。
    if quote_rel and not quote_vague:
        quote_offsets = {off for off, _ in quote_rel}
        if value_rel and not any(off in quote_offsets for off, _ in value_rel):
            return False, raw_value, input_status, "unsupported_value"
        matched_span = _find_quote_in_text(raw_value, canonical_quote)
        if matched_span is not None:
            resolved_val = matched_span
        elif value_rel:
            resolved_val = next(
                (tok for off, tok in quote_rel if any(v_off == off for v_off, _ in value_rel)),
                canonical_quote,
            )
        elif input_status != "explicit":
            resolved_val = raw_value or canonical_quote
        else:
            return False, raw_value, input_status, "unsupported_value"
        norm_status = "conflict" if input_status == "conflict" else (
            "ambiguous" if value_vague else "explicit"
        )
        return True, resolved_val, norm_status, None

    # 4) 模糊日期（如“前几天”“最近”“大概一周前”）：一律确定性归为 ambiguous（除明确 conflict 外）。
    if quote_vague or value_vague:
        if input_status == "explicit":
            matched_span = _find_quote_in_text(raw_value, canonical_quote)
            if matched_span is None:
                return False, raw_value, input_status, "unsupported_value"
            raw_value = matched_span
        norm_status = "conflict" if input_status == "conflict" else "ambiguous"
        return True, raw_value or canonical_quote, norm_status, None

    # 5) 其余日期文本：沿用原文子串核验。
    if input_status == "explicit":
        matched_span = _find_quote_in_text(raw_value, canonical_quote)
        if matched_span is None:
            return False, raw_value, input_status, "unsupported_value"
        return True, matched_span, input_status, None
    return True, raw_value, input_status, None


def _date_values_equivalent(before_val: str, after_val: str) -> bool:
    """判断同一日期字段前后两值是否等价（如 2026年10月20日==2026-10-20，昨日签收==昨天签收）。"""
    if before_val == after_val:
        return True
    b_dates = _extract_explicit_calendar_dates(before_val)
    a_dates = _extract_explicit_calendar_dates(after_val)
    if len(b_dates) == 1 and len(a_dates) == 1:
        return b_dates[0] == a_dates[0]
    b_rel = _extract_concrete_relative_days(before_val)
    a_rel = _extract_concrete_relative_days(after_val)
    if len(b_rel) == 1 and len(a_rel) == 1 and not b_dates and not a_dates:
        return b_rel[0][0] == a_rel[0][0]
    return False


def _polarity_contradicts(value: str, quote: str) -> bool:
    """检查模型提炼的 value 是否与用户原文 quote 在关键状态极性上相反。"""
    for neg_re, aff_re in _POLARITY_STEM_CHECKS:
        v_neg = bool(neg_re.search(value))
        v_aff = bool(aff_re.search(value))
        q_neg = bool(neg_re.search(quote))
        q_aff = bool(aff_re.search(quote))
        if v_neg and q_aff and not q_neg:
            return True
        if v_aff and q_neg and not q_aff:
            return True
    return False


def _merge_same_message_text(first: str, second: str, *, limit: int) -> str:
    """合并同一条用户消息内互补条件短语，去重并保留原有次序。"""
    a = (first or "").strip()
    b = (second or "").strip()
    if not a:
        return b[:limit]
    if not b or b in a:
        return a[:limit]
    if a in b:
        return b[:limit]
    return f"{a}；{b}"[:limit]


def _ground_descriptive_fact(field: str, raw_value: str, canonical_quote: str) -> str | None:
    """在 quote 已通过逐字核验的前提下，容忍模型对条件类字段的同义简写，统一落盘用户真实原文。

    严格拒绝无领域相关线索或极性相反的编造值，绝不弱化防编造边界。
    """
    matched = _find_quote_in_text(raw_value, canonical_quote)
    if matched is not None:
        return matched
    cue = _FACT_DOMAIN_CUES.get(field)
    if cue is None:
        return None
    if not cue.search(canonical_quote):
        return None
    if _polarity_contradicts(raw_value, canonical_quote):
        return None
    return canonical_quote


def _extract_explicit_replace_reason(
    latest_user: str, reason_quote: str = ""
) -> tuple[str, str] | None:
    """在明确修改原因句中逐字提取用户原话里的新原因与引用片段，严守无否定/无引号/不编造。"""
    src = (latest_user or "").strip()
    quote = (reason_quote or "").strip()
    if (
        not src
        or _REASON_REPLACE_HARD_BLOCK_RE.search(src)
        or _REASON_REPLACE_QUOTE_CHAR_RE.search(src)
        or _PURE_CURRENT_REASON_INQUIRY_RE.search(src)
    ):
        return None
    if quote:
        segments = [
            seg.strip() for seg in re.split(r"[：:，,。！？!?;；\s]+", quote) if seg.strip()
        ]
        if not segments or not any(_find_quote_in_text(seg, src) for seg in segments):
            return None
    for pattern in _EXPLICIT_REPLACE_TARGET_PATTERNS:
        match = pattern.search(src)
        if match is None:
            continue
        target = match.group("target").strip()
        if target and not _INTERROGATIVE_TARGET_RE.search(target):
            return target, match.group(0)[:500]
    return None


def _resolve_reason_update_quote(latest_user: str, reason: str, reason_quote: str) -> str | None:
    """校验本轮明确修改退货原因的原文依据，防止引用/否定误改，同时容忍模型省略中间字段。"""
    src = (latest_user or "").strip()
    new_reason = (reason or "").strip()
    quote = (reason_quote or "").strip()
    if not src or not new_reason or _REASON_REPLACE_HARD_BLOCK_RE.search(src):
        return None
    canonical_quote = _find_quote_in_text(quote, src) if quote else None
    canonical_reason = _find_quote_in_text(new_reason, src)
    if canonical_quote and _find_quote_in_text(new_reason, canonical_quote):
        return canonical_quote
    if not canonical_reason or _REASON_REPLACE_QUOTE_CHAR_RE.search(src):
        return None
    if canonical_quote:
        q_idx = src.find(canonical_quote)
        r_idx = src.find(canonical_reason)
        if q_idx != -1 and r_idx != -1:
            start = min(q_idx, r_idx)
            end = max(q_idx + len(canonical_quote), r_idx + len(canonical_reason))
            span = src[start:end]
            if _EXPLICIT_REASON_REPLACE_RE.search(span) or _EXPLICIT_REASON_REPLACE_RE.search(src):
                return span[:500]
    if not _EXPLICIT_REASON_REPLACE_RE.search(src):
        return None
    if quote:
        segments = [
            seg.strip() for seg in re.split(r"[：:，,。！？!?;；\s]+", quote) if seg.strip()
        ]
        if not segments or not any(_find_quote_in_text(seg, src) for seg in segments):
            return None
    return src[:500]


def _format_missing_questions(items: list[str]) -> str:
    """合并多项待补充问题，去掉项尾标点以免出现“？、”并保留问句或句末标点。"""
    cleaned: list[str] = []
    has_question = False
    for raw in items:
        text = raw.strip()
        if not text:
            continue
        if text.rstrip("。").endswith(("？", "?")):
            has_question = True
        stripped = text.rstrip("？?。").strip()
        if stripped:
            cleaned.append(stripped)
    if not cleaned:
        return ""
    return "、".join(cleaned) + ("？" if has_question else "。")


def return_handoff(
    state: dict,
    context: ToolContext | None,
    thread_id: str,
    gateway: HandoffGateway,
    reason: str = "同一退货问题第6次有效求解仍未解决或用户明确要求人工",
) -> dict:
    """将达到次数阈值或明确要求人工的退货诉求交接，保留订单和原因摘要。"""
    issue = (
        f"退货订单={state.get('return_order_id') or '未提供'}；"
        f"原因={state.get('return_reason') or '未提供'}"
    )
    update = transfer_support(
        {**state, "support_issue": issue},
        context,
        thread_id,
        reason + "；" + issue,
        gateway,
        topic="return",
    )
    return {**update, "support_issue": issue, "return_stage": "handoff"}


def check_return_operation(
    order: StoredOrder, context: ToolContext, store: AfterSalesRepository, now: datetime
) -> tuple[str, str, ReturnOperation | None]:
    """核验当前订单幂等状态；只接受可信记录，用户文本和RAG不能写入退货终态。

    调用方须先通过find_owned定位订单；本函数再次核对用户，防止误传他人订单。
    返回new/reuse/pending/blocked/expired，不负责判断质量或生成入口。
    """
    if order.user_id != context.user_id:
        return "blocked", "订单不存在或不属于当前用户。", None
    operation = store.get_return_operation(context.user_id, order.id)
    if operation and (operation.user_id != context.user_id or operation.order_id != order.id):
        raise ValueError("退货记录身份不一致")
    statuses = {
        order.order_status.casefold(),
        order.after_sales_status.casefold(),
        store.get_status(context.user_id, order.id).casefold(),
    }
    if operation:
        statuses.add(operation.status)
    if statuses & RETURN_COMPLETED_STATUSES:
        return "blocked", "该订单已退货或已退款，拒绝重复办理退货。", operation
    if statuses & (RETURN_PROCESSING_STATUSES | {"processing"}):
        return "pending", "该订单已有退货/退款正在处理中，不重复发起。", operation
    if operation:
        if operation.status == "failed":
            return "pending", "退货入口明确失败，请后台核查或联系人工，不自动重试。", operation
        if operation.status in {"creating", "uncertain"}:
            return "pending", "该订单的退货操作正在执行或结果待核查，不重复调用接口。", operation
        response = operation.response
        if response is None or response.expires_at is None:
            return "pending", "已有退货记录，但入口结果无法核实，请通过后台核查。", operation
        if response.expires_at.tzinfo is None or response.expires_at <= now:
            return "expired", "原退货入口已过期，不重复创建，请通过后台查看原申请。", operation
        return "reuse", "复用该订单已有入口，不重复办理。", operation
    if statuses & {"已提供退货测试入口", "已提供退货入口", "退货操作待核查"}:
        return "pending", "已有旧版退货入口记录但无可核验响应，请后台核查，不重复创建。", None
    return "new", "尚无退货操作，可继续按用户描述查询规则。", None


def validate_return_link(
    response: ReturnLinkResponse, operation: ReturnOperation, gateway: ReturnGateway, now: datetime
) -> None:
    """验证新生成或复用的入口身份、域名、模拟标记和有效期，失败时禁止展示链接。"""
    parsed = urlsplit(response.url or "")
    if (
        response.status != "ready"
        or response.request_id != operation.request_id
        or response.order_id != operation.order_id
        or response.user_id != operation.user_id
        or response.expires_at is None
        or response.expires_at.tzinfo is None
        or response.expires_at <= now
        or response.simulated != operation.simulated
        or parsed.scheme != "https"
        or parsed.hostname not in gateway.allowed_hosts
        or parsed.username
        or parsed.password
        or parsed.port not in {None, 443}
    ):
        raise ValueError("退货入口响应不合法")


def create_return_tool(
    repository: OrderRepository,
    gateway: ReturnGateway,
    handoff_gateway: HandoffGateway,
    self_service_entry: str,
    *,
    clock: Callable[[], datetime] | None = None,
    rule_repository=None,
) -> BaseTool:
    """创建官方退货工具；依赖可替换平台接口和可注入时钟，不执行真实退款。"""

    @tool("handle_return")
    def handle_return(
        runtime: ToolRuntime[ToolContext],
        order_id: str = "",
        reason: str = "",
        request_human: bool = False,
        is_return_request: bool = True,
        new_issue: bool = False,
        target_product_id: str = "",
        turn_kind: Literal[
            "request", "provide_information", "confirm", "progress", "policy_question"
        ] = "request",
        reported_facts: list[ReportedFact] | None = None,
        reason_update: Literal["keep", "replace", "uncertain"] = "keep",
        reason_quote: str = "",
        category: Literal["headphones", "mice", "keyboards"] | None = None,
    ) -> Command:
        """处理明确退货、退货信息补充及规则咨询；无需先查订单或强制质量排查。

        order_id仅用用户已提供/确认的订单；reason仅核心原因，缺失可留空，由工具补问。
        target_product_id选择订单内目标商品，多商品先确认；不把多个型号、日期拼入reason。
        turn_kind：request明确申请/重申（含“请先核对不要执行/先别提交/不要创建入口”等仅暂缓最终执行的申请），provide_information补信息，confirm确认，progress查进度，policy_question仅“只问规则、不申请/先不退”的纯咨询。
        仅request令is_return_request=true；明确申请退货即使要求先核对不要执行仍须request且is_return_request=true（工具只进入待确认、绝不直接生成入口）；其余false，不计次数。仅明确新独立问题才new_issue=true，不确定先问。
        reported_facts含field/value/status/逐字quote，status为explicit/missing/ambiguous/conflict；value来自用户原文；用户未提及的字段直接省略，不传status=missing或空quote。
        型号用product_model，激活activation，磨损wear，购买时例外确认exception_acknowledgement，店铺承诺store_promise；商品ID只用target_product_id，不放other。
        同单同问题仅重申退货时不必重传事实；历史症状须引用含该症状的真实历史原文，不能用退货意图充当症状证据。
        relation描述陈述关系：supplement补充/新增可共存症状，correction纠正，new_problem新独立问题，uncertain关系不明。
        correction的quote须来自本轮；多个旧症状时用replaces_quote选择被纠正原文。日期/资格差异不能仅以文字不同判冲突。
        明确修改申请原因用reason_update=replace、reason填新原因、reason_quote逐字引用本轮修改意图与原因；不确定用uncertain。
        补症状默认reason_update=keep，不替换申请原因；修改申请用provide_information，不代表确认，不设new_issue。
        purchase_date/receipt_date/notice_date不可替代；仅symptom可填normalized_description用于检索，不补造资格。
        category仅用于无订单的规则咨询，缺失先补问；有订单以归属校验后的订单品类为准。咨询不创建申请。request_human仅明确人工请求为true。
        工具校验可信身份、归属、确认绑定及幂等；无规则/冲突/异常人工，缺必要信息先补问。
        规则支持后须确认“确认退货 订单号”，允许首尾空白及单个句末。 . ！ !。
        引用、否定或混杂指令不执行。
        格式错误仍填confirm且不重写原消息/原因；有效确认有待确认记录时可能由框架直接路由本工具。
        不传user_id、runtime、状态、URL或计数；不与其他工具并行。当前只生成模拟入口，不批准退货或执行退款。
        """
        args = ReturnQuery(
            order_id=order_id,
            reason=reason,
            request_human=request_human,
            is_return_request=is_return_request,
            new_issue=new_issue,
            target_product_id=target_product_id,
            turn_kind=turn_kind,
            reported_facts=reported_facts or [],
            reason_update=reason_update,
            reason_quote=reason_quote,
            category=category,
        )
        # 原因修订/关系待澄清不能借new_issue清零；新增症状本身也不是独立问题。
        symptom_relations = [f.relation for f in args.reported_facts if f.field == "symptom"]
        new_issue = (
            args.new_issue
            and args.reason_update == "keep"
            and not any(f.relation in {"correction", "uncertain"} for f in args.reported_facts)
            and (not symptom_relations or "new_problem" in symptom_relations)
        )
        state = dict(runtime.state)
        user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        latest = user_messages[-1] if user_messages else None
        latest_user = latest.text.strip() if latest else ""
        explicit_apply = bool(latest and _is_explicit_return_application(latest_user))
        overridden_policy_to_request = explicit_apply and args.turn_kind == "policy_question"
        effective_order_id = args.order_id
        if (
            overridden_policy_to_request
            and not effective_order_id
            and isinstance(runtime.context, ToolContext)
        ):
            effective_order_id = _extract_single_owned_order_id(
                latest_user, repository, runtime.context.user_id
            )
        effective_reason_arg = args.reason
        if overridden_policy_to_request and (
            not effective_reason_arg or _GENERIC_POLICY_REASON_RE.match(effective_reason_arg)
        ):
            extracted_reason = _extract_explicit_reason_fallback(latest_user)
            if extracted_reason:
                effective_reason_arg = extracted_reason
            elif _GENERIC_POLICY_REASON_RE.match(effective_reason_arg):
                effective_reason_arg = ""
        previous_order = state.get("return_order_id", "")
        switching = bool(
            effective_order_id and previous_order and effective_order_id != previous_order
        )
        prior_has_request = not switching and state.get("return_has_request", False)
        effective_turn_kind = args.turn_kind
        effective_is_return_request = args.is_return_request
        fact_diagnostics = []
        if overridden_policy_to_request:
            effective_turn_kind = "request"
            effective_is_return_request = True
            fact_diagnostics.append(
                {"field": "turn_kind", "change": "overridden_policy_question_to_request"}
            )
        elif (
            explicit_apply
            and not prior_has_request
            and effective_turn_kind in {"request", "provide_information"}
            and not effective_is_return_request
        ):
            effective_turn_kind = "request"
            effective_is_return_request = True
            fact_diagnostics.append(
                {"field": "turn_kind", "change": "overridden_request_flag_to_true"}
            )
        current_order = effective_order_id or previous_order
        current_reason = effective_reason_arg or (
            "" if switching or new_issue else state.get("return_reason", "")
        )
        if not switching and not new_issue and state.get("return_has_request"):
            current_reason = state.get("return_reason") or effective_reason_arg
        update = {
            "return_order_id": current_order,
            "return_reason": current_reason,
            "return_error_code": "",
        }
        normalized_confirmation = (
            latest_user[:-1] if latest_user.endswith(("。", ".", "！", "!")) else latest_user
        )
        confirmation_attempt = effective_turn_kind == "confirm" or (
            state.get("return_stage") == "awaiting_confirmation" and "确认退货" in latest_user
        )
        facts = {} if switching or new_issue else dict(state.get("return_reported_facts", {}))
        invalid_fact = False
        information_history = list(state.get("return_information_history", []))
        pending_information = (
            {} if switching or new_issue else dict(state.get("return_information_pending", {}))
        )
        pending_reason = (
            False if switching or new_issue else state.get("return_reason_update_pending", False)
        )
        reason_replaced_this_turn = False
        previous_reason = state.get("return_reason", "")
        effective_reason_update = args.reason_update
        effective_new_reason = args.reason
        # 当本轮原文明确要求更换退货原因（且无否定/引用阻断），即使模型传了 uncertain/keep，
        # 也按代码确定性识别为明确替换，避免反复陷入关系澄清死循环。
        if (
            latest
            and not switching
            and not new_issue
            and state.get("return_has_request")
            and effective_reason_update in {"uncertain", "keep"}
            and effective_turn_kind != "progress"
            and not confirmation_attempt
            and _EXPLICIT_REASON_REPLACE_RE.search(latest_user)
            and not _PURE_CURRENT_REASON_INQUIRY_RE.search(latest_user)
            and not _REASON_REPLACE_HARD_BLOCK_RE.search(latest_user)
            and not _REASON_REPLACE_QUOTE_CHAR_RE.search(latest_user)
        ):
            candidate_reason = args.reason.strip()
            if (not candidate_reason or candidate_reason == previous_reason) and (
                effective_reason_update == "uncertain"
            ):
                latest_symptoms = [
                    f.value.strip()
                    for f in args.reported_facts
                    if f.field == "symptom"
                    and f.value.strip()
                    and f.value.strip() != previous_reason
                    and _find_quote_in_text(f.value.strip(), latest_user)
                ]
                if len(latest_symptoms) == 1:
                    candidate_reason = latest_symptoms[0]
            if (
                candidate_reason
                and candidate_reason != previous_reason
                and _resolve_reason_update_quote(latest_user, candidate_reason, args.reason_quote)
            ):
                effective_reason_update = "replace"
                effective_new_reason = candidate_reason
            else:
                extracted = _extract_explicit_replace_reason(latest_user, args.reason_quote)
                if extracted is not None and extracted[0] != previous_reason:
                    effective_reason_update = "replace"
                    effective_new_reason = extracted[0]

        # 在待确认状态下，纯询问当前退货原因/进度且无新事实、无改因意图时，
        # 不应被模型保守传入的 reason_update="uncertain" 误打回 collecting 澄清态。
        if (
            latest
            and not switching
            and not new_issue
            and state.get("return_stage") == "awaiting_confirmation"
            and not state.get("return_reason_update_pending")
            and not state.get("return_information_pending")
            and effective_reason_update == "uncertain"
            and not args.reported_facts
            and not confirmation_attempt
            and not _EXPLICIT_REASON_REPLACE_RE.search(latest_user)
            and (
                effective_turn_kind == "progress"
                or _PURE_CURRENT_REASON_INQUIRY_RE.search(latest_user)
            )
        ):
            effective_reason_update = "keep"
            if effective_turn_kind != "progress" and _PURE_CURRENT_REASON_INQUIRY_RE.search(
                latest_user
            ):
                effective_turn_kind = "progress"
            fact_diagnostics.append(
                {"field": "reason", "change": "kept_reason_on_progress_inquiry"}
            )

        if (
            effective_reason_update == "keep"
            and args.reason_quote
            and _find_quote_in_text(args.reason_quote, latest_user)
        ):
            pending_reason = False
        if effective_reason_update == "uncertain":
            pending_reason = True
        elif effective_reason_update == "replace":
            resolved_reason_quote = (
                _resolve_reason_update_quote(latest_user, effective_new_reason, args.reason_quote)
                if latest
                else None
            )
            if latest and not resolved_reason_quote:
                extracted = _extract_explicit_replace_reason(latest_user, args.reason_quote)
                if extracted is not None and extracted[0] != previous_reason:
                    effective_new_reason, resolved_reason_quote = extracted
                    fact_diagnostics.append(
                        {"field": "reason", "change": "grounded_replace_reason_to_utterance"}
                    )
            if latest and resolved_reason_quote:
                reason_event = {
                    "kind": "reason_update",
                    "order_id": current_order,
                    "before": previous_reason,
                    "after": effective_new_reason,
                    "quote": resolved_reason_quote,
                    "message_id": latest.id,
                    "source": "user_statement",
                    "verified": False,
                }
                if not any(
                    event.get("kind") == "reason_update"
                    and event.get("message_id") == latest.id
                    and event.get("after") == effective_new_reason
                    for event in information_history
                ):
                    information_history.append(reason_event)
                current_reason = effective_new_reason
                update["return_reason"] = current_reason
                pending_reason = False
                reason_replaced_this_turn = True
            else:
                invalid_fact = True
                pending_reason = True
                fact_diagnostics.append({"field": "reason", "change": "unsupported_reason_update"})
        owned_order_for_facts = (
            repository.find_owned(current_order, runtime.context.user_id)
            if current_order and isinstance(runtime.context, ToolContext)
            else None
        )
        owned_model_tokens = (
            {
                token.strip().casefold()
                for item in owned_order_for_facts.items
                for token in (item.model, item.product_id, item.name)
                if token and token.strip()
            }
            if owned_order_for_facts is not None
            else set()
        )
        new_pending_fields: set[str] = set()
        for fact in args.reported_facts:
            source = None
            canonical_quote = None
            quote_grounding_change = None
            for msg in reversed(user_messages):
                matched_quote = _find_quote_in_text(fact.quote, msg.text)
                if matched_quote is not None:
                    source = msg
                    canonical_quote = matched_quote
                    break
            if source is None or canonical_quote is None:
                if _is_skippable_missing_fact(fact):
                    fact_diagnostics.append(
                        {"field": fact.field, "change": "skipped_missing_fact"}
                    )
                    continue
                # 若模型在先调用 query_order 后误把本人可信订单中的已知商品型号塞入 reported_facts，
                # 跳过该冗余项（不伪造用户陈述，也不因可信订单型号误报 UNSUPPORTED_USER_FACT）。
                if (
                    fact.field == "product_model"
                    and fact.value.strip().casefold() in owned_model_tokens
                ):
                    fact_diagnostics.append(
                        {"field": "product_model", "change": "skipped_trusted_order_model"}
                    )
                    continue
                if fact.field in _FIELD_POLARITY_STEM_INDICES and fact.status in {
                    "explicit",
                    "ambiguous",
                }:
                    for msg in reversed(user_messages):
                        located = _locate_descriptive_clause(
                            fact.field, fact.quote, fact.value, msg.text
                        )
                        if located is not None:
                            source = msg
                            canonical_quote = located
                            quote_grounding_change = "grounded_quote_to_clause"
                            break
                elif fact.field in _DATE_FIELDS and fact.status in {"explicit", "ambiguous"}:
                    for msg in reversed(user_messages):
                        located = _locate_date_clause(
                            fact.field, fact.quote, fact.value, msg.text
                        )
                        if located is not None:
                            source = msg
                            canonical_quote = located
                            quote_grounding_change = "grounded_date_quote_to_clause"
                            break
            if source is None or canonical_quote is None:
                invalid_fact = True
                fact_diagnostics.append({"field": fact.field, "change": "unsupported_quote"})
                continue
            if quote_grounding_change is not None:
                fact_diagnostics.append({"field": fact.field, "change": quote_grounding_change})
            effective_field = fact.field
            if (
                effective_field == "condition"
                and _FACT_DOMAIN_CUES["exception"].search(canonical_quote)
                and not _FACT_DOMAIN_CUES["condition"].search(canonical_quote)
            ):
                effective_field = "exception"
            previous_fact = facts.get(effective_field)
            if (
                effective_field == "symptom"
                and fact.status == "explicit"
                and previous_fact
                and previous_fact.get("status") == "explicit"
                and fact.value == previous_fact.get("value")
                and fact.value not in canonical_quote
                and current_reason == state.get("return_reason")
                and previous_fact.get("quote")
                and fact.value in previous_fact["quote"]
                and any(previous_fact["quote"] in m.text for m in user_messages)
            ):
                # 同一申请重申时沿用已有可核对症状，不将退货意图改写成新症状。
                # 换单/新问题已清空facts；新的资格事实不适用此分支。
                fact_diagnostics.append({"field": "symptom", "change": "reused_supported_symptom"})
                continue
            raw_value = fact.value
            normalized_status = fact.status
            search_description = fact.normalized_description if effective_field == "symptom" else ""
            if effective_field == "symptom" and fact.value and not _find_quote_in_text(
                fact.value, canonical_quote
            ):
                # 兼容旧症状参数：原文仍用quote，概括只作为检索提示，不用于条件绑定。
                raw_value = canonical_quote
                search_description = search_description or fact.value
            elif effective_field in _DATE_FIELDS:
                ok_date, raw_value, normalized_status, date_diag = _ground_date_fact(
                    raw_value, canonical_quote, fact.status
                )
                if date_diag:
                    fact_diagnostics.append({"field": effective_field, "change": date_diag})
                if not ok_date:
                    invalid_fact = True
                    continue
            elif fact.status == "explicit":
                if not raw_value:
                    invalid_fact = True
                    fact_diagnostics.append(
                        {"field": effective_field, "change": "unsupported_value"}
                    )
                    continue
                if effective_field == "product_model":
                    matched_model = _find_quote_in_text(raw_value, canonical_quote)
                    if matched_model is None:
                        if raw_value.strip().casefold() in owned_model_tokens:
                            fact_diagnostics.append(
                                {
                                    "field": "product_model",
                                    "change": "skipped_trusted_order_model",
                                }
                            )
                            continue
                        invalid_fact = True
                        fact_diagnostics.append(
                            {"field": effective_field, "change": "unsupported_value"}
                        )
                        continue
                    raw_value = matched_model
                elif effective_field in _FACT_DOMAIN_CUES:
                    grounded = _ground_descriptive_fact(
                        effective_field, raw_value, canonical_quote
                    )
                    if grounded is None:
                        invalid_fact = True
                        fact_diagnostics.append(
                            {"field": effective_field, "change": "unsupported_value"}
                        )
                        continue
                    if grounded != raw_value:
                        fact_diagnostics.append(
                            {"field": effective_field, "change": "grounded_to_quote"}
                        )
                    raw_value = grounded
                else:
                    matched_val = _find_quote_in_text(raw_value, canonical_quote)
                    if matched_val is None:
                        invalid_fact = True
                        fact_diagnostics.append(
                            {"field": effective_field, "change": "unsupported_value"}
                        )
                        continue
                    raw_value = matched_val
            # 症状可共存；仅显式纠正选择旧陈述，不以新旧字符串不同判症状冲突。
            fact_key = (
                "other:" + sha256(raw_value.encode("utf-8")).hexdigest()[:24]
                if effective_field == "other"
                else effective_field
            )
            same_field = [(k, v) for k, v in facts.items() if v.get("field") == effective_field]
            effective_relation = fact.relation
            if effective_field == "symptom":
                matches = [(k, v) for k, v in same_field if v.get("value") == raw_value]
                if (
                    effective_relation == "uncertain"
                    and reason_replaced_this_turn
                    and source is latest
                ):
                    if (
                        raw_value == current_reason
                        or raw_value in current_reason
                        or current_reason in raw_value
                    ):
                        effective_relation = "correction" if len(same_field) <= 1 else "supplement"
                if effective_relation == "correction":
                    if not same_field and source is latest and (
                        not fact.replaces_quote
                        or reason_replaced_this_turn
                        or fact.replaces_quote in previous_reason
                        or previous_reason in fact.replaces_quote
                    ):
                        matches = []
                    else:
                        if fact.replaces_quote:
                            matches = [
                                (k, v)
                                for k, v in same_field
                                if v.get("quote") == fact.replaces_quote
                            ]
                            if not matches:
                                matches = [
                                    (k, v)
                                    for k, v in same_field
                                    if v.get("value") == fact.replaces_quote
                                    or fact.replaces_quote in (v.get("quote") or "")
                                    or (v.get("quote") or "") in fact.replaces_quote
                                ]
                        else:
                            matches = list(same_field)
                            if len(matches) > 1 and reason_replaced_this_turn and previous_reason:
                                prev_matches = [
                                    (k, v)
                                    for k, v in same_field
                                    if v.get("value") == previous_reason
                                    or previous_reason in (v.get("quote") or "")
                                ]
                                if len(prev_matches) == 1:
                                    matches = prev_matches
                        if source is not latest or len(matches) != 1:
                            if reason_replaced_this_turn and source is latest:
                                # 本轮已明确更换核心退货原因，新症状不阻塞原因更新，按共存记录。
                                matches = [
                                    (k, v) for k, v in same_field if v.get("value") == raw_value
                                ]
                                effective_relation = "supplement"
                            else:
                                pending_information[effective_field] = {
                                    "reason": "correction_target_uncertain"
                                }
                                new_pending_fields.add(effective_field)
                                fact_diagnostics.append(
                                    {"field": "symptom", "change": "correction_target_uncertain"}
                                )
                                continue
                if matches:
                    fact_key = matches[0][0]
                elif same_field:
                    fact_key = "symptom:" + sha256(raw_value.encode("utf-8")).hexdigest()[:24]
            previous_fact = facts.get(fact_key)
            if effective_relation == "uncertain":
                pending_information[effective_field] = {"reason": "information_relation_uncertain"}
                new_pending_fields.add(effective_field)
                fact_diagnostics.append(
                    {"field": effective_field, "change": "information_relation_uncertain"}
                )
                continue
            correction = effective_relation == "correction" and source is latest
            if source is latest:
                pending_information.pop(effective_field, None)
            if (
                previous_fact
                and previous_fact.get("status") in {"ambiguous", "conflict"}
                and normalized_status == "explicit"
                and source is not latest
            ):
                fact_diagnostics.append(
                    {
                        "field": effective_field,
                        "status": previous_fact["status"],
                        "change": "awaiting_current_user_clarification",
                    }
                )
                continue
            same_message_complementary = (
                effective_field in _FACT_DOMAIN_CUES
                and previous_fact is not None
                and source.id is not None
                and previous_fact.get("message_id") == source.id
                and previous_fact.get("status") == "explicit"
                and normalized_status == "explicit"
                and not correction
                and not _polarity_contradicts(previous_fact["value"], raw_value)
                and not _polarity_contradicts(raw_value, previous_fact["value"])
            )
            if same_message_complementary:
                stored_value = _merge_same_message_text(
                    previous_fact["value"], raw_value, limit=300
                )
                stored_quote = _merge_same_message_text(
                    previous_fact.get("quote", ""), canonical_quote, limit=500
                )
            else:
                stored_value = raw_value
                stored_quote = canonical_quote
            facts[fact_key] = {
                **fact.model_dump(),
                "field": effective_field,
                "quote": stored_quote,
                "value": stored_value,
                "status": normalized_status,
                "relation": effective_relation,
                "normalized_description": search_description,
                "source": "user_statement",
                "message_id": source.id,
                "verified": False,
            }
            if (
                effective_field not in {"other", "symptom"}
                and previous_fact
                and previous_fact["status"] == "explicit"
                and normalized_status == "explicit"
                and not same_message_complementary
                and previous_fact["value"] != raw_value
                and not (
                    effective_field in _DATE_FIELDS
                    and _date_values_equivalent(previous_fact["value"], raw_value)
                )
                and not correction
            ):
                # 非同文不等于语义矛盾：保留两个陈述，默认待澄清；不同明确公历日期可确定不一致。
                facts[fact_key]["status"] = "ambiguous"
                if effective_field in _DATE_FIELDS:
                    b_dates = _extract_explicit_calendar_dates(previous_fact["value"])
                    a_dates = _extract_explicit_calendar_dates(raw_value)
                    if len(b_dates) == 1 and len(a_dates) == 1 and b_dates[0] != a_dates[0]:
                        facts[fact_key]["status"] = "conflict"
                facts[fact_key]["previous_value"] = previous_fact["value"]
            if source is latest:
                history_event = {
                    "kind": "fact",
                    "order_id": current_order,
                    "field": effective_field,
                    "relation": effective_relation,
                    "before": previous_fact,
                    "after": dict(facts[fact_key]),
                    "message_id": source.id,
                    "source": "user_statement",
                    "verified": False,
                }
                if history_event not in information_history:
                    information_history.append(history_event)
            fact_diagnostics.append(
                {
                    "field": effective_field,
                    "input_status": fact.status,
                    "status": facts[fact_key]["status"],
                    "previous_status": previous_fact.get("status") if previous_fact else None,
                    "change": "statement_corrected"
                    if correction
                    else "merged_same_message"
                    if same_message_complementary
                    else "same_field_value_changed"
                    if "previous_value" in facts[fact_key]
                    else "repeated"
                    if previous_fact
                    else "added",
                }
            )
        if reason_replaced_this_turn and "symptom" not in new_pending_fields:
            pending_information.pop("symptom", None)
        statements = (
            [] if switching or new_issue else list(state.get("return_original_statements", []))
        )
        is_exact_confirm_cmd = bool(
            current_order and normalized_confirmation == f"确认退货 {current_order}"
        )
        if latest_user and not is_exact_confirm_cmd and (
            not statements or statements[-1] != latest_user
        ):
            statements.append(latest_user)
        target = args.target_product_id or (
            "" if switching else state.get("return_target_product_id", "")
        )
        update.update(
            return_reported_facts=facts,
            return_fact_diagnostics=fact_diagnostics,
            return_original_statements=statements[-20:],
            return_target_product_id=target,
            return_information_history=information_history,
            return_reason_update_pending=pending_reason,
            return_information_pending=pending_information,
        )
        previous_business = {
            k: {"value": v["value"], "status": v["status"]}
            for k, v in state.get("return_reported_facts", {}).items()
        }
        current_business = {
            k: {"value": v["value"], "status": v["status"]} for k, v in facts.items()
        }
        changed = (
            switching
            or new_issue
            or current_reason != state.get("return_reason", "")
            or target != state.get("return_target_product_id", "")
            or previous_business != current_business
        )
        update["return_application_revision"] = state.get("return_application_revision", 0) + int(
            changed
        )
        if changed or pending_reason or pending_information:
            update["return_confirmation_payload"] = {}
        has_request = prior_has_request or (
            effective_is_return_request and effective_turn_kind == "request"
        )
        update["return_has_request"] = has_request
        update.update(
            advance_question(
                state,
                "return",
                current_order or "__unbound__",
                new_issue=new_issue,
                countable=effective_is_return_request
                and effective_turn_kind == "request"
                and not confirmation_attempt,
            )
        )
        for event in information_history:
            if latest and event.get("message_id") == latest.id:
                event["problem_key"] = update["return_problem_key"]
        entry = {"count": update["return_request_count"]}
        update["support_handoff"] = {}
        combined = {**state, **update}
        thread_id = runtime.config.get("configurable", {}).get("thread_id", "")

        def finish(message: str, stage: str, *, ok: bool = True, **details) -> Command:
            """把确定的用户回复和状态作为官方Command返回，不再让模型续写解释。"""
            if SUGGEST_HANDOFF_FROM <= entry["count"] < AUTO_HANDOFF_FROM and stage != "handoff":
                message += HANDOFF_SUGGESTION
            if (
                current_order
                and has_request
                and effective_turn_kind != "policy_question"
                and isinstance(runtime.context, ToolContext)
                and (
                    state.get("return_stage")
                    or (
                        effective_is_return_request
                        and latest_user != f"确认退货 {current_order}"
                    )
                )
                and getattr(repository, "after_sales", None)
                and repository.find_owned(current_order, runtime.context.user_id)
            ):
                progress = {
                    "collecting": "退货申请待补充",
                    "guided": "退货申请待核查",
                    "awaiting_confirmation": "退货申请待确认",
                    "link_ready": "已提供退货测试入口",
                    "handoff": "退货已转人工（模拟）",
                    "rejected": "退货请求被拒绝",
                }[stage]
                repository.after_sales.record(
                    runtime.context.user_id, current_order, progress, runtime.tool_call_id
                )
            data = {
                "action": "return_result",
                "message": message,
                "request_count": entry["count"],
                "code": update.get("return_error_code") or None,
                **details,
            }
            result = ToolResult(ok=ok, data=data)
            return Command(
                update={
                    **update,
                    "return_stage": stage,
                    "return_result": data,
                    "messages": [
                        ToolMessage(
                            content=result.model_dump_json(),
                            artifact=result.model_dump(mode="json"),
                            tool_call_id=runtime.tool_call_id,
                            name="handle_return",
                            status="success" if ok else "error",
                        )
                    ],
                }
            )

        def handoff(reason: str = "同一退货问题第6次有效求解仍未解决") -> Command:
            """达到计数阈值或明确请求时复用现有交接接口。"""
            nonlocal update
            update = {
                **update,
                **return_handoff(
                    {**combined, **update}, runtime.context, thread_id, handoff_gateway, reason
                ),
            }
            update["return_error_code"] = (update.get("support_handoff") or {}).get(
                "code"
            ) or update.get("return_error_code", "")
            merged = {**combined, **update}
            return finish(
                support_reply(merged), "handoff", ok=merged.get("support_phase") == "transferred"
            )

        if not isinstance(runtime.context, ToolContext):
            return finish(
                "缺少可信用户身份，无法核查退货订单。" + self_service_entry, "guided", ok=False
            )
        prior_stage = None if switching or new_issue else state.get("return_stage")
        if args.request_human:
            return handoff("用户明确要求人工")
        if effective_turn_kind == "policy_question":
            policy_category = args.category
            if current_order:
                policy_order = repository.find_owned(current_order, runtime.context.user_id)
                if policy_order is None:
                    return finish(
                        "订单不存在或不属于当前用户。", "guided", ok=False, code="ORDER_NOT_FOUND"
                    )
                prefixes = {item.product_id.split("-", 1)[0] for item in policy_order.items}
                policy_category = (
                    {"HP": "headphones", "MS": "mice", "KB": "keyboards"}.get(next(iter(prefixes)))
                    if len(prefixes) == 1
                    else None
                )
            if not policy_category:
                return finish("请说明要咨询的商品品类；规则咨询不代表申请退货。", "guided")
            policy_question_text = latest_user
            if args.reason and args.reason not in latest_user:
                policy_question_text = (
                    f"{args.reason}；{latest_user}" if latest_user else args.reason
                )
            try:
                rule = (
                    rule_repository.find(
                        SupportQuery(
                            category=policy_category,
                            task="return_policy",
                            issue=f"退货规则与适用条件：{policy_question_text}"[:500],
                            original_statements=[latest_user],
                        )
                    )
                    if rule_repository
                    else None
                )
            except Exception as exc:
                update["return_error_code"] = (
                    str(exc) if str(exc) in RAG_ERROR_MESSAGES else "KNOWLEDGE_SERVICE_ERROR"
                )
                return handoff("退货规则咨询无法可靠处理")
            if rule is None:
                return handoff("未找到适用退货规则")
            policy_reply = (
                sanitize_policy_text(rule.customer_reply)
                if (rule.customer_reply or "").strip()
                else ""
            ) or sanitize_policy_text(rule.answer)
            if not policy_reply:
                update["return_error_code"] = "RAG_REPLY_INVALID"
                return handoff("退货规则内容不可可靠展示")
            # 仅知识咨询，不写订单进度，不把guided当作已申请。
            return finish(
                "退货规则说明（未申请退货）：" + policy_reply, "guided", rule_source=rule.source
            )
        if not has_request:
            return finish(
                "尚未收到明确退货申请，不创建入口。如需退货请明确说明订单和原因。"
                + self_service_entry,
                "guided",
            )
        missing = [
            label
            for label, value in (("订单号", current_order), ("退货原因", current_reason))
            if not value
        ]
        if missing:
            if entry["count"] >= AUTO_HANDOFF_FROM or prior_stage == "handoff":
                return handoff()
            return finish(
                "办理退货还需补充："
                + "、".join(missing)
                + "。如希望自行申请，"
                + self_service_entry,
                "collecting",
                missing_fields=missing,
            )
        order = repository.find_owned(current_order, runtime.context.user_id)
        if order is None:
            return finish(
                "订单不存在或不属于当前用户，无法核查退货。" + self_service_entry,
                "guided",
                ok=False,
                code="ORDER_NOT_FOUND",
            )
        now = clock() if clock is not None else datetime.now(CST)
        store = getattr(repository, "after_sales", None)
        if store is None:
            return handoff("缺少持久退货记录，无法确保幂等")
        try:
            action, explanation, existing = check_return_operation(
                order, runtime.context, store, now
            )
        except Exception:
            return handoff("退货记录无法核实，停止自动办理以防重复操作")
        if action == "blocked":
            return finish(explanation, "rejected", ok=False, code="RETURN_ALREADY_COMPLETED")

        def not_actionable() -> Command:
            """已有处理中或入口过期：说明原因并给自助入口，不创建新入口。"""
            return finish(
                explanation + self_service_entry,
                "guided",
                ok=False,
                code="RETURN_IN_PROGRESS" if action == "pending" else "RETURN_LINK_EXPIRED",
            )

        if action not in {"new", "reuse"}:
            return not_actionable()
        if invalid_fact:
            invalid_fields = list(
                dict.fromkeys(
                    _FACT_FIELD_LABELS.get(d.get("field", ""), "相关条件")
                    for d in fact_diagnostics
                    if d.get("change")
                    in {"unsupported_quote", "unsupported_value", "unsupported_reason_update"}
                )
            )
            detail = f"（涉及：{'、'.join(invalid_fields)}）" if invalid_fields else ""
            return finish(
                f"部分信息缺少可核对的用户原文{detail}，请重新说明相关条件。",
                "collecting",
                code="UNSUPPORTED_USER_FACT",
                **({"missing_fields": invalid_fields} if invalid_fields else {}),
            )
        if pending_reason or pending_information:
            return finish(
                "请确认这次是在补充已有问题、纠正之前的描述，还是修改本次退货原因；"
                "如修改，请说明新的退货原因。当前未执行退货操作。",
                "collecting",
                missing_fields=["本轮信息与当前申请的关系"],
            )
        selected_items = (
            [item for item in order.items if item.product_id == target] if target else order.items
        )
        if len(selected_items) != 1:
            fact_diagnostics.append(
                {
                    "field": "target_product_id",
                    "change": "not_matched"
                    if target and not selected_items
                    else "ambiguous_match"
                    if target
                    else "selection_required",
                    "candidate_items": len(order.items),
                }
            )
            return finish(
                "商品ID未匹配或目标尚未明确。请从该订单中选择要退货的商品ID："
                + "、".join(dict.fromkeys(item.product_id for item in order.items))
                + "。",
                "collecting",
                missing_fields=["目标商品"],
                items=[item.model_dump() for item in order.items],
            )
        target = selected_items[0].product_id
        update["return_target_product_id"] = target
        for event in information_history:
            if latest and event.get("message_id") == latest.id:
                event["product_id"] = target
        uncertain = [
            key for key, fact in facts.items() if fact["status"] in {"ambiguous", "conflict"}
        ]
        if uncertain:
            labels = {**_FACT_FIELD_LABELS, "other": "尚未分类的补充信息"}
            questions = []
            for key in uncertain:
                fact = facts[key]
                fact_diagnostics.append(
                    {
                        "field": fact.get("field", key),
                        "status": fact["status"],
                        "change": "awaiting_clarification",
                    }
                )
                label = labels.get(fact.get("field", key), "补充信息")
                if fact.get("previous_value"):
                    questions.append(
                        f"{label}的两次描述不同：先前为“{fact['previous_value']}”，"
                        f"后来为“{fact['value']}”。请明确哪一项准确。"
                    )
                else:
                    questions.append(f"{label}“{fact['value']}”还不够明确，请具体说明。")
            return finish(
                "需要核对以下信息：\n" + "\n".join(questions),
                "collecting",
                missing_fields=uncertain,
            )
        # 对公历日期（含中文年月日）与明确单日相对日期做确定性一致性检查；不把相对时间换算为ISO。
        dates: dict[str, date] = {}
        rel_offsets: dict[str, int] = {}
        for key in ("purchase_date", "receipt_date", "notice_date"):
            fact = facts.get(key)
            if fact and fact["status"] == "explicit":
                parsed_dates = _extract_explicit_calendar_dates(fact["value"])
                if len(parsed_dates) == 1:
                    dates[key] = parsed_dates[0]
                else:
                    parsed_rel = _extract_concrete_relative_days(fact["value"])
                    if len(parsed_rel) == 1 and parsed_rel[0][0] <= 0:
                        rel_offsets[key] = parsed_rel[0][0]
        date_conflict = any(value > now.date() for value in dates.values())
        date_conflict = (
            date_conflict
            or (
                "purchase_date" in dates
                and "receipt_date" in dates
                and dates["purchase_date"] > dates["receipt_date"]
            )
            or (
                "receipt_date" in dates
                and "notice_date" in dates
                and dates["receipt_date"] > dates["notice_date"]
            )
            or (
                "purchase_date" in rel_offsets
                and "receipt_date" in rel_offsets
                and rel_offsets["purchase_date"] > rel_offsets["receipt_date"]
            )
            or (
                "receipt_date" in rel_offsets
                and "notice_date" in rel_offsets
                and rel_offsets["receipt_date"] > rel_offsets["notice_date"]
            )
        )
        if date_conflict:
            return finish(
                "日期存在未来时间或先后矛盾，请核对购买、签收和退货通知日期。",
                "collecting",
                code="DATE_CONFLICT",
            )

        def show_link(operation: ReturnOperation) -> Command:
            """统一展示经过验证的原入口或新入口，不把入口生成描述为退货完成。"""
            response = operation.response
            validate_return_link(response, operation, gateway, now)
            prefix = "【模拟退货】" if response.simulated else ""
            notice = (
                "此为测试链接，不可提交真实平台申请。"
                if response.simulated
                else "请进入平台核对后自行提交。"
            )
            return finish(
                prefix
                + "根据用户描述及适用规则提供申请入口："
                + response.url
                + "\n"
                + notice
                + "仅提供入口，不代表申请已提交、质量已鉴定、退货获批或退款完成。",
                "link_ready",
                rule_supported=True,
                url=response.url,
                simulated=response.simulated,
                request_id=response.request_id,
                expires_at=response.expires_at.isoformat(),
            )

        if (
            entry["count"] >= AUTO_HANDOFF_FROM or prior_stage == "handoff"
        ) and not confirmation_attempt:
            return handoff()
        if action == "reuse":
            try:
                return show_link(existing)
            except Exception:
                return handoff("已存退货入口响应无法验证，禁止重复创建")
        if action != "new":
            return not_actionable()
        business_facts = {
            key: {"value": fact["value"], "status": fact["status"]} for key, fact in facts.items()
        }
        binding = {
            "order_id": current_order,
            "product_id": target,
            "reason": current_reason,
            "facts": business_facts,
        }
        if "revision" in state.get("return_confirmation_payload", {}):
            binding["revision"] = update["return_application_revision"]
        binding_unchanged = state.get("return_confirmation_payload") == binding
        if (
            prior_stage == "awaiting_confirmation"
            and binding_unchanged
            and normalized_confirmation != f"确认退货 {current_order}"
        ):
            if confirmation_attempt:
                return finish(
                    "确认格式未通过校验，未生成入口。请单独回复以下指令（允许末尾一个句号或感叹号）：\n"
                    f"确认退货 {current_order}",
                    "awaiting_confirmation",
                    code="RETURN_CONFIRMATION_INVALID",
                )
            if effective_turn_kind == "progress" and state.get("return_rule_source"):
                return finish(
                    f"当前待确认退货申请：订单 {current_order} 的商品 {target}，"
                    f"退货原因：{current_reason}。"
                    f"\n如确认，请单独回复以下指令：\n确认退货 {current_order}"
                    "\n目前仅登记待确认引导，未生成链接或提交申请，仍未完成售后；如不退货可直接说明。",
                    "awaiting_confirmation",
                )
        if entry["count"] >= AUTO_HANDOFF_FROM or prior_stage == "handoff":
            return handoff()
        confirmed = (
            prior_stage == "awaiting_confirmation"
            and normalized_confirmation == f"确认退货 {current_order}"
            and current_order == previous_order
            and current_reason == state.get("return_reason")
            and binding_unchanged
        )
        if rule_repository is None:
            return handoff("未配置可用的售后规则知识库")
        if rule_repository is not None:
            product_ids = [item.product_id.upper() for item in selected_items]
            category = (
                "headphones"
                if all(value.startswith("HP-P-") for value in product_ids)
                else "mice"
                if all(value.startswith("MS-P-") for value in product_ids)
                else "keyboards"
                if all(value.startswith("KB-P-") for value in product_ids)
                else None
            )
            if category is None:
                return finish(
                    "订单品类无法自动匹配规则，请通过后台核查。" + self_service_entry,
                    "guided",
                    ok=False,
                )
            try:
                rule = rule_repository.find(
                    SupportQuery(
                        category=category,
                        issue=f"退货规则与适用条件：用户报告：{current_reason[:470]}",
                        environment=selected_items[0].name[:200],
                        task="return",
                        reported_facts=[
                            {
                                key: value
                                for key, value in fact.items()
                                if key
                                in {
                                    "field",
                                    "value",
                                    "status",
                                    "quote",
                                    "relation",
                                    "source",
                                    "verified",
                                    "previous_value",
                                }
                            }
                            for fact in facts.values()
                        ],
                        search_description="；".join(
                            fact.get("normalized_description", "")
                            for fact in facts.values()
                            if fact["field"] == "symptom"
                            and fact.get("normalized_description")
                        )[:500],
                        original_statements=list(
                            dict.fromkeys(
                                [fact["quote"] for fact in facts.values()] + statements[-2:]
                            )
                        ),
                    )
                )
            except Exception as exc:
                code = rag_error_code(exc)
                update["return_error_code"] = code
                return handoff(f"{code}：{RAG_ERROR_MESSAGES.get(code, '售后规则知识服务异常')}")
            if rule and rule.source.get("handling") == "clarify" and rule.missing_information:
                return finish(
                    "已找到相关退货规则，还需补充："
                    + _format_missing_questions(rule.missing_information),
                    "collecting",
                    missing_fields=rule.missing_information,
                )
            if rule is None or rule.source.get("handling") != "return_eligible":
                update["return_error_code"] = "KNOWLEDGE_NO_RETURN_RULE"
                return handoff("未命中适用退货方案或规则不支持自动处理")
            update["return_rule_source"] = rule.model_dump(mode="json")
        if not confirmed:
            update["return_confirmation_payload"] = {
                "order_id": current_order,
                "product_id": target,
                "reason": current_reason,
                "facts": business_facts,
                "revision": update["return_application_revision"],
            }
            return finish(
                f"请确认是否为订单 {current_order} 的商品 {target} 申请退货，"
                f"原因：{current_reason}。"
                f"\n如确认，请单独回复以下指令：\n确认退货 {current_order}"
                "\n目前仅登记待确认引导，未生成链接或提交申请，仍未完成售后；如不退货可直接说明。",
                "awaiting_confirmation",
            )
        request = ReturnLinkRequest(
            request_id="RETURN-"
            + uuid5(
                NAMESPACE_URL,
                json.dumps([runtime.context.user_id, current_order], ensure_ascii=False),
            ).hex,
            order_id=current_order,
            user_id=runtime.context.user_id,
            reason=current_reason,
        )
        operation = ReturnOperation(
            user_id=runtime.context.user_id,
            order_id=current_order,
            request_id=request.request_id,
            status="creating",
            simulated=getattr(gateway, "simulated", True),
        )
        try:
            claimed = store.claim_return_operation(operation)
        except Exception:
            return handoff("无法原子检查退货记录，禁止调用创建接口")
        if not claimed:
            try:
                action, explanation, existing = check_return_operation(
                    order, runtime.context, store, now
                )
                if action == "reuse":
                    return show_link(existing)
                return finish(
                    explanation,
                    "rejected" if action == "blocked" else "guided",
                    ok=False,
                    code="RETURN_ALREADY_COMPLETED"
                    if action == "blocked"
                    else "RETURN_IN_PROGRESS",
                )
            except Exception:
                return handoff("并发退货结果无法核实，停止重复调用")
        try:
            response = ReturnLinkResponse.model_validate(gateway.create_link(request, now))
            if (
                response.status == "error"
                and response.request_id == operation.request_id
                and response.user_id == operation.user_id
                and response.order_id == operation.order_id
                and response.simulated == operation.simulated
            ):
                store.update_return_operation(operation.model_copy(update={"status": "failed"}))
                return finish(
                    "退货入口生成失败：接口明确返回失败，已登记，不自动重试。" + self_service_entry,
                    "guided",
                    ok=False,
                    code="RETURN_CREATE_FAILED",
                )
            validate_return_link(response, operation, gateway, now)
            completed = operation.model_copy(update={"status": "link_ready", "response": response})
            store.update_return_operation(completed)
        except Exception:
            # 接口可能已经执行，不能删除占用后盲目重试；即使记录更新失败也保留creating。
            try:
                store.update_return_operation(operation.model_copy(update={"status": "uncertain"}))
            except Exception:
                pass
            return finish(
                "退货入口生成失败或结果无法确认，已保留待核查记录，不重复办理。"
                + self_service_entry,
                "guided",
                ok=False,
                code="RETURN_RESULT_UNCERTAIN",
            )
        return show_link(completed)

    return handle_return
