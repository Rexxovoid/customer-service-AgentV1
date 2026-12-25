"""质量咨询与经验审核共用的故障分类。保留标签顺序，语义归类按其编号返回。"""

import hashlib
import re
from collections.abc import Collection


def _join_terms(terms: Collection[str]) -> str:
    """将字面词表安全拼接为正则分支（去重保序），作为单一词表复用基础。"""
    return "|".join(re.escape(term) for term in dict.fromkeys(terms))


def _join_patterns(*groups: str | Collection[str]) -> str:
    """将多个正则片段或字面词表去重拼接为单一正则分支，避免跨规则复制粘贴。"""
    parts: list[str] = []
    seen: set[str] = set()
    for group in groups:
        items = (group,) if isinstance(group, str) else group
        for item in items:
            if item and item not in seen:
                seen.add(item)
                parts.append(item)
    return "|".join(parts)


# =====================================================================
# 单一来源规则词表（按 7 类用途收敛：安全词、否定、症状、环境、PII、引用/假设、尝试与短句）
# =====================================================================

# --- 1. 安全风险词表 ---
_THERMAL_SAFETY_TERMS: tuple[str, ...] = (
    "鼓包",
    "发烫",
    "很烫",
    "太烫",
    "好烫",
    "滚烫",
    "特别烫",
    "非常烫",
    "有点烫",
    "烫手",
    "烫得",
    "烫人",
    "烫到",
    "过热",
    "异常发热",
    "严重发热",
    "发热严重",
    "发热厉害",
    "发热明显",
    "发热发烫",
    "充电发热",
    "电池膨胀",
)
_NON_THERMAL_SAFETY_TERMS: tuple[str, ...] = (
    "冒烟",
    "烧糊",
    "焦糊",
    "焦味",
    "糊味",
    "烧焦",
    "烧坏",
    "异味",
    "漏液",
    "进水",
    "起火",
    "冒火花",
    "触电",
    "漏电",
)
SAFETY_RISK_TERMS: tuple[str, ...] = (*_THERMAL_SAFETY_TERMS, *_NON_THERMAL_SAFETY_TERMS)
_SAFETY_NEGATED_STEMS: tuple[str, ...] = (
    "烫",
    "发热",
    "过热",
    "鼓包",
    "冒烟",
    "焦味",
    "异味",
    "漏液",
    "进水",
    "起火",
    "漏电",
    "触电",
)
_SENTENCE_BREAK_CLASS = r"[，,。！？!?;；\n]+"
_CLAUSE_SPLIT_RE = re.compile(rf"{_SENTENCE_BREAK_CLASS}|但是|不过|可是|而是|反而|然而|但")
_SAFETY_TERM_PATTERN = "|".join(
    sorted((re.escape(term) for term in SAFETY_RISK_TERMS), key=len, reverse=True)
)
_CHARGING_HEAT_FRAGMENT = (
    r"(?:充电|电池|充电盒|充电仓)"
    r"(?:(?!不|没|无|未|并非)[^，,。！？!?;；]){0,6}发热"
)
_SAFETY_RISK_RE = re.compile(rf"(?:{_SAFETY_TERM_PATTERN}|{_CHARGING_HEAT_FRAGMENT})")
_SAFETY_NEGATION_PREFIX_TERMS: tuple[str, ...] = (
    "并没有",
    "谈不上",
    "从没有",
    "不存在",
    "没有",
    "并未",
    "并不",
    "并无",
    "并没",
    "不算",
    "绝无",
    "并非",
    "均未",
    "均无",
    "从未",
    "从没",
    "暂未",
    "暂无",
    "毫无",
    "未曾",
    "不",
    "没",
    "无",
    "未",
)
# 口语里常无连词并列否定的短安全词（如“没遇到发热进水/发烫鼓包/冒烟焦味”）；
# 不含“很烫/特别烫/充电发热”等程度或场景谓词，避免误吞无逗号转折句（如“没进水很烫”）。
_BARE_SAFETY_CHAIN_TERMS: tuple[str, ...] = (
    "发热发烫",
    "发热",
    "发烫",
    "过热",
    "烫手",
    "鼓包",
    "冒烟",
    "烧糊",
    "焦糊",
    "焦味",
    "糊味",
    "烧焦",
    "烧坏",
    "异味",
    "漏液",
    "进水",
    "起火",
    "触电",
    "漏电",
    "烫",
)
_BARE_SAFETY_CHAIN_SET: frozenset[str] = frozenset(_BARE_SAFETY_CHAIN_TERMS)
_NEGATION_STEM_PAT = (
    rf"(?:{_join_terms(_SAFETY_NEGATION_PREFIX_TERMS)})"
    r"(?:(?:怎么|太|会|也|都|还|再)?(?:遇到|碰到|出现|存在|发现|发生|产生|感觉到?|觉得|感到|闻到|看到|见|有)过?|"
    r"(?:怎么|太|会|什么|任何))?"
    r"(?:任何|什么|明显|异常|严重)?"
)
_NEGATION_CONJ_PAT = r"(?:[、和及与或]|或者|以及)"
_NEGATED_CONJ_ITEM_PAT = rf"(?:{_SAFETY_TERM_PATTERN}|发热|烫|受潮|沾水|进液)"
_NEGATED_BARE_ITEM_PAT = rf"(?:{_join_terms(_BARE_SAFETY_CHAIN_TERMS)}|受潮|沾水|进液)"
_NEGATION_PREFIX_RE = re.compile(
    rf"{_NEGATION_STEM_PAT}(?:{_NEGATED_CONJ_ITEM_PAT}{_NEGATION_CONJ_PAT}){{0,4}}$"
)
_NEGATION_ADJACENT_PREFIX_RE = re.compile(
    rf"{_NEGATION_STEM_PAT}(?:{_NEGATED_BARE_ITEM_PAT}{_NEGATION_CONJ_PAT}?){{0,4}}$"
)
_THERMAL_CHARGING_RE = re.compile(
    rf"{_join_terms(_THERMAL_SAFETY_TERMS)}|{_CHARGING_HEAT_FRAGMENT}"
)


def _has_positive_pattern(text: str, pattern: re.Pattern[str]) -> bool:
    """按分句识别未被否定词修饰的风险或发热词，避免将“不发烫/无异味/没遇到发热进水”误判为风险。"""
    low = (text or "").casefold()
    if not low:
        return False
    for clause in _CLAUSE_SPLIT_RE.split(low):
        if not clause:
            continue
        for match in pattern.finditer(clause):
            prefix = clause[: match.start()].rstrip()
            if _NEGATION_PREFIX_RE.search(prefix):
                continue
            if (
                match.group(0) in _BARE_SAFETY_CHAIN_SET
                and _NEGATION_ADJACENT_PREFIX_RE.search(prefix)
            ):
                continue
            return True
    return False


def has_safety_risk_term(text: str) -> bool:
    """检查文本是否含未被否定的物理或用电安全风险词（如很烫、烫手、异常发热等）。"""
    return _has_positive_pattern(text, _SAFETY_RISK_RE)


def has_charging_thermal_symptom(text: str) -> bool:
    """检查文本是否含未被否定的发热/发烫/鼓包等充电热异常症状。"""
    return _has_positive_pattern(text, _THERMAL_CHARGING_RE)

# 常见售后症状归一化规则：(品类或None, 规范标签, 触发关键词集合)
SYMPTOM_PATTERNS: list[tuple[str | None, str, tuple[str, ...]]] = [
    (
        "headphones",
        "麦克风无声或收音异常",
        ("麦克风", "麦没声", "收音", "话筒", "对方听不到", "别人听不见", "别人听不到", "听不到我"),
    ),
    (
        "headphones",
        "音频杂音/电流声/啸叫",
        ("杂音", "电流声", "啸叫", "底噪", "爆音", "沙沙", "滋滋", "噪音"),
    ),
    ("headphones", "降噪异常或通透失效", ("降噪", "通透", "耳压")),
    (
        "headphones",
        "单耳或整体无声音",
        (
            "没声",
            "没声音",
            "无声",
            "没有声音",
            "声音都没有",
            "不出声",
            "听不见",
            "听不到声音",
            "没音了",
            "只有一边响",
        ),
    ),
    (
        "mice",
        "按键双击/连击",
        ("双击", "连击", "点一下变两下", "点一次变两次", "点一下算两下", "点一下开两次"),
    ),
    ("mice", "滚轮回滚或失灵", ("滚轮", "回滚", "滑轮", "上下跳")),
    (
        "mice",
        "指针漂移/卡顿/跳帧",
        (
            "漂移",
            "卡顿",
            "跳帧",
            "丢帧",
            "传感器",
            "光头",
            "移动不了",
            "指针不动",
            "光标不动",
            "光标乱跑",
            "指针乱跳",
            "飘来飘去",
        ),
    ),
    (
        "keyboards",
        "按键无响应或失灵",
        (
            "失灵",
            "没反应",
            "按不动",
            "触发不了",
            "坏键",
            "不灵敏",
            "打不出来",
            "按了没用",
            "按了没反应",
        ),
    ),
    (
        "keyboards",
        "按键连击或串键",
        ("连击", "双击", "串键", "乱码", "自动输入", "敲一下出两个", "按一次出两个", "按一下出俩"),
    ),
    ("keyboards", "背光或指示灯异常", ("背光", "灯不亮", "rgb", "灯光", "指示灯", "灯灭了")),
    (
        None,
        "连接断开/无法配对",
        (
            "断连",
            "断开",
            "连不上",
            "配不上",
            "配对失败",
            "无法配对",
            "掉线",
            "搜不到",
            "老是断",
            "断了又连",
            "断断续续",
        ),
    ),
    (
        None,
        "充电异常/续航衰减",
        ("充不进", "充不上", "充不满", "掉电", "续航", "耗电", "没电", "不存电", "电量掉"),
    ),
]


_BACKLIGHT_WORDS = ("背光", "灯光", "指示灯", "rgb")
_BACKLIGHT_WORDS_ALT = _join_terms(_BACKLIGHT_WORDS)
_BACKLIGHT_OK_RE = re.compile(
    rf"(?:{_BACKLIGHT_WORDS_ALT}).{{0,4}}"
    r"(?:正常|没问题|好的|亮的|是亮的|可以亮|能亮|没坏|不坏)|"
    rf"(?:不是|并非|并没有|并不是|不是因为).{{0,2}}(?:{_BACKLIGHT_WORDS_ALT})"
)
_NEGATED_SYMPTOM_PREFIX_RE = re.compile(r"(?:不是|并非|并没有|并不是|不是因为|不算)$")
_MIC_WORDS = next(kws for _, label, kws in SYMPTOM_PATTERNS if label == "麦克风无声或收音异常")


def _clause_has_positive_keyword(clause: str, keywords: tuple[str, ...]) -> bool:
    for kw in keywords:
        start = clause.find(kw)
        while start != -1:
            prefix = clause[max(0, start - 6) : start].rstrip()
            if not _NEGATED_SYMPTOM_PREFIX_RE.search(prefix):
                return True
            start = clause.find(kw, start + len(kw))
    return False


def _matched_symptom_labels(category: str, text: str) -> list[str]:
    """按分句收集未被否定的症状标签，保留原有优先级顺序。"""
    low = (text or "").casefold()
    if not low:
        return []
    # 优先区分操作和现象组合，避免仅因提到“蓝牙”就归入断连。
    concepts = {
        "headphones": [
            (r"(只有|就|仅).{0,4}(一只|一边|一侧).{0,5}(响|听|出声)|听不见|听不到声音", "无声")
        ],
        "mice": [(r"(点|按).{0,3}(一|1).{0,6}(两|二|2|多次)", "双击")],
        "keyboards": [(r"(按|敲).{0,3}(一|1).{0,6}(两|二|2|多次)", "连击")],
    }
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(low) if c.strip()]
    for pattern, hint in concepts.get(category, []):
        if re.search(pattern, low):
            clauses.append(hint)
    labels: list[str] = []

    def _add(name: str) -> None:
        if name not in labels:
            labels.append(name)

    if category == "keyboards" and any(
        any(w in clause for w in _BACKLIGHT_WORDS) and not _BACKLIGHT_OK_RE.search(clause)
        for clause in clauses
    ):
        _add("背光或指示灯异常")
    for target_category, label, keywords in SYMPTOM_PATTERNS:
        if target_category is not None and target_category != category:
            continue
        if label in labels:
            continue
        for clause in clauses:
            if label == "背光或指示灯异常" and _BACKLIGHT_OK_RE.search(clause):
                continue
            if label == "单耳或整体无声音" and any(w in clause for w in _MIC_WORDS):
                continue
            if _clause_has_positive_keyword(clause, keywords):
                _add(label)
                break
    if has_charging_thermal_symptom(low):
        _add("充电异常/续航衰减")
    return labels


def symptom_label(category: str, text: str) -> str | None:
    labels = _matched_symptom_labels(category, text)
    return labels[0] if labels else None


def symptom_fingerprint(category: str, label: str) -> str:
    digest = hashlib.sha256(f"{category}:{label}".encode()).hexdigest()[:12]
    return f"cluster:{category}:{digest}"


KNOWN_SYMPTOMS = {
    symptom_fingerprint(cat, label): label
    for category, label, _ in SYMPTOM_PATTERNS
    for cat in ([category] if category else ["headphones", "mice", "keyboards"])
}

# 内置默认“单耳或整体无声音”双分支话术及已知单侧时的精简话术。
# 仅在命中该内置默认文本时按已知单侧收敛，绝不截断或改写管理员自定义内容。
AUDIO_NO_SOUND_DEFAULT_REPLY = (
    "单边没声先看播放设备的左右声道平衡是否居中，找不到就别乱改其他设置；"
    "两边都没声先确认输出设备选的是这副耳机，音量别开太大。"
)
AUDIO_SINGLE_SIDE_REPLY = (
    "先看播放设备的左右声道平衡是否居中，找不到就别乱改其他设置，音量别开太大。"
)
_SINGLE_SIDE_RE = re.compile(
    r"左耳|右耳|左边|右边|单耳|单侧|只有一边|就一边|仅一边|一边没声|一边不出声|一边听不"
)
BOTH_SIDES_CORE_TERMS: tuple[str, ...] = ("两边", "双耳", "两只")
_BOTH_SIDES_RE = re.compile(
    _join_patterns(_join_terms(BOTH_SIDES_CORE_TERMS), "左右耳", r"左耳.*右耳", r"右耳.*左耳")
)


def is_known_single_side_audio(text: str) -> bool:
    """判断用户文本是否明确仅指单侧耳机无声，排除明确提及双侧/两边的情况。"""
    low = (text or "").casefold()
    if _BOTH_SIDES_RE.search(low):
        return False
    return bool(_SINGLE_SIDE_RE.search(low))


def adapt_experience_reply(knowledge, query) -> str:
    """仅对内置双分支默认话术在已知单侧时只给声道平衡一步，不改写管理员定制文案。"""
    reply = (knowledge.customer_reply or "").strip()
    if (
        knowledge.data_origin == "evolved_experience"
        and knowledge.category == "headphones"
        and reply == AUDIO_NO_SOUND_DEFAULT_REPLY
    ):
        statements = getattr(query, "original_statements", ()) or ()
        latest = statements[-1] if statements else ""
        context_text = " ".join([query.issue, query.environment, latest])
        if is_known_single_side_audio(context_text):
            return AUDIO_SINGLE_SIDE_REPLY
    return reply


_CATEGORY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "headphones",
        re.compile(r"耳机|耳麦|耳塞|头戴|airpods|左耳|右耳|单耳|双耳|降噪|麦克风|听筒", re.I),
    ),
    ("mice", re.compile(r"鼠标|滚轮|滑轮|光标|指针|左键|右键|侧键|dpi|微动", re.I)),
    (
        "keyboards",
        re.compile(r"键盘|键帽|键轴|机械键|背光|rgb|空格键|回车键|键位", re.I),
    ),
)
SNAPSHOT_CATEGORY_HINTS: dict[str, tuple[str, ...]] = {
    "headphones": ("耳机", "左耳", "右耳", "耳麦", "降噪", "headphone", "earbud"),
    "mice": ("鼠标", "滚轮", "左键", "右键", "dpi", "mouse"),
    "keyboards": ("键盘", "轴体", "键帽", "空格键", "背光", "keyboard"),
}

# --- 2. 方案 B：分层快路由保守门禁（硬门禁共享 + 复杂长尾统一回退主 Agent） ---
_PII_CALLBACK_TERMS: tuple[str, ...] = ("联系我", "回电", "打给我")
_EXCLUDE_HANDOFF_AGENT_TERMS: tuple[str, ...] = ("人工", "客服", "真人", "换人", "投诉", "机器人")
_EXCLUDE_MULTI_INTENT_PAT = (
    r"顺便|还有|另外|以及|并且|而且|同时|问两个|两个问题|两件事|分别"
)
# 层 1：业务越界与敏感凭据门禁（退货/订单物流/商品政策/凭据，全快路由共享）
_FAST_GATE_OOS_RE = re.compile(
    r"退(?:货|款|钱|掉|了|回|个)|(?:能|可以|怎么|想|要|申请)退|换货|"
    r"无理由|不想要了|买错了|发错了|少发|漏发|破损|补发|赔|维修|寄修|返修|"
    r"订单|单号|下单|查单|查一下单|我的单|帮我查|demo-|物流|快递|发货|签收|收货|到货|"
    r"保修|质保|发票|售后政策|多少钱|价格|参数|推荐|买哪款|对比|介绍|库存|哪个好|怎么选|区别|"
    r"api_key|password|bearer |cookie|token|secret|密钥|验证码|银行卡|支付密码|密码",
    re.I,
)
# 层 2：非真实陈述与纠错门禁（假设/计划/引用/历史回溯/纠错/引号换行，全快路由共享）
_FAST_GATE_NON_ACTUAL_RE = re.compile(
    r"如果|假如|假设|要是|万一|的话|若是|准备|打算|计划|"
    r"(?:他|她|他们|朋友|别人|有人|刚才|上次|之前)说|例如|比如|举例|引用|"
    r"上次|之前|先前|此前|复发|(?:说|讲)[错反]了|更正|纠正|"
    r"[“”‘’「」『』\"'\n]",
    re.I,
)
# 层 3：疑问句门禁（主动人工与多轮补答/反馈/安全快路由共享；首轮故障问句允许问号）
_FAST_GATE_INTERROGATIVE_RE = re.compile(
    r"[？?]|吗|么|呢|是否|能否|能不能|可不可以|可以不|行不行|好不好|对不对|"
    r"是不是|要不要|需不需要|怎么|如何|咋|为何|为什么|难道|干嘛|(?:什么|啥)意思|(?:哪里|在哪)看"
)
# 层 4：不确定与推测门禁（主动人工与多轮快路由共享，疑难句直接回退主 Agent）
_FAST_GATE_UNCERTAINTY_RE = re.compile(
    r"可能|大概|好像|应该|估计|也许|或许|似乎|仿佛|有点像|疑似|感觉像|"
    r"不太确定|不确定|不知道|不清楚|错觉|忘[了记]|没注意|看不出|找不到"
)
# 各快路由极简增量门禁（仅保留各自特有边界）
_FIRST_TURN_EXTRA_EXCLUDE_RE = re.compile(
    _join_patterns(
        _EXCLUDE_HANDOFF_AGENT_TERMS,
        r"有没有货|支不支持|(?:支持|能用|兼容)吗|会不会",
        r"结束了|不用了|取消|解决了|已解决",
        r"还是|仍然|又|再次|不是.+而是|另一?个",
        _EXCLUDE_MULTI_INTENT_PAT,
    ),
    re.I,
)

# --- 3. 环境词表（操作系统 / 连接方式 / 品牌 / 型号，单一来源） ---
_OS_WINDOWS_FAMILY_PAT = r"windows|win\s?(?:10|11)"
_OS_MACOS_PAT = r"mac\s?os|macbook|苹果电脑"
_OS_IOS_BOUNDED_PAT = r"(?<![a-z])ios(?![a-z])|iphone|ipad|苹果手机"
_OS_ANDROID_EXTRACT_PAT = r"android|安卓"
_OS_ANDROID_KNOWN_PAT = r"android|安卓|鸿蒙"
_OS_LINUX_BOUNDED_PAT = r"(?<![a-z])linux(?![a-z])"

_OS_EXTRACTION_SPECS: tuple[tuple[str, str], ...] = (
    ("Windows 11", r"windows\s*11|win\s*11"),
    ("Windows 10", r"windows\s*10|win\s*10"),
    ("Windows", r"windows(?!\s*(?:10|11))"),
    ("macOS", _OS_MACOS_PAT),
    ("iOS", _OS_IOS_BOUNDED_PAT),
    ("Android", _OS_ANDROID_EXTRACT_PAT),
    ("Linux", _OS_LINUX_BOUNDED_PAT),
)
_OS_FAMILY_SPECS: tuple[tuple[str, str], ...] = (
    ("Windows", _OS_WINDOWS_FAMILY_PAT),
    ("macOS", _OS_MACOS_PAT),
    ("iOS", _OS_IOS_BOUNDED_PAT),
    ("Android", _OS_ANDROID_KNOWN_PAT),
    ("Linux", _OS_LINUX_BOUNDED_PAT),
)
_CONN_BLUETOOTH_PAT = r"蓝牙|bluetooth"
_CONN_RECEIVER_PAT = r"(?:usb\s*)?小?接收器|2\.4\s?g"
_CONN_WIRED_PAT = r"有线|插线|插(?:着|了)(?:一?根)?线"
_CONN_USB_EXTRACT_PAT = r"(?<![a-z])usb(?!\s*(?:小?接收器|口?充电|线充电|充电线?))"
_CONN_WIRELESS_PAT = r"无线"
_COLLOQUIAL_DONGLE_PAT = r"小豆豆|小接收器|小接头|\bdongle\b"
_COLLOQUIAL_WIRELESS_RE = re.compile(
    r"(?:不用|不要|不|没|没有|未|无)(?:用|去|需要?)?插(?:东西|线|usb|接口|电脑|接头|小头)|"
    r"(?:不用|不要|不|没|没有|未|无)(?:用|去|需要?)?接线",
    re.I,
)
_CONN_EXTRACTION_SPECS: tuple[tuple[str, str], ...] = (
    ("蓝牙", _CONN_BLUETOOTH_PAT),
    ("USB接收器", _CONN_RECEIVER_PAT),
    ("有线", _CONN_WIRED_PAT),
    ("USB", _CONN_USB_EXTRACT_PAT),
    ("无线", _CONN_WIRELESS_PAT),
)
_BRAND_SPECS: tuple[tuple[str, str], ...] = (
    ("罗技", r"罗技|logitech"),
    ("雷蛇", r"雷蛇|razer"),
    ("海盗船", r"海盗船|corsair"),
    ("索尼", r"索尼|sony"),
    ("AirPods", r"airpods"),
    ("苹果", r"苹果|apple"),
    ("微软", r"微软|microsoft|surface"),
    ("樱桃", r"樱桃|cherry"),
    ("赛睿", r"赛睿|steelseries"),
    ("冰豹", r"冰豹|roccat"),
    ("Keychron", r"keychron"),
    ("IKBC", r"ikbc"),
    ("华为", r"华为|huawei"),
    ("小米", r"小米|xiaomi"),
    ("JBL", r"(?<![a-z])jbl(?![a-z])"),
    ("Bose", r"(?<![a-z])bose(?![a-z])"),
    ("森海塞尔", r"森海塞尔|sennheiser"),
    ("铁三角", r"铁三角"),
    ("漫步者", r"漫步者"),
    ("Akko", r"(?<![a-z])akko(?![a-z])"),
    ("Filco", r"(?<![a-z])filco(?![a-z])"),
    ("Ducky", r"(?<![a-z])ducky(?![a-z])"),
    ("VGN", r"(?<![a-z])vgn(?![a-z])"),
    ("达尔优", r"达尔优"),
    ("雷柏", r"雷柏|rapoo"),
    ("HyperX", r"hyperx|极度未知"),
    ("ROG", r"(?<![a-z])rog(?![a-z])"),
    ("华硕", r"华硕"),
)
_EXPLICIT_ENV_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(pattern, re.I))
    for label, pattern in (*_OS_EXTRACTION_SPECS, *_CONN_EXTRACTION_SPECS, *_BRAND_SPECS)
)
_EXPLICIT_MODEL_CODE_RE = re.compile(
    r"(?<![a-z0-9-])(?:"
    r"mx\s*(?:master|anywhere|vertical|keys|mechanical)(?:\s*[a-z0-9]{1,4})?|"
    r"(?:wh|wf)-[a-z0-9-]{3,12}|"
    r"(?!win\d|ios\d)[a-z]{1,3}\d{2,4}[a-z]?"
    r")(?![a-z0-9-])",
    re.I,
)
_EXPLICIT_PRODUCT_LINE_RE = re.compile(r"(?<![a-z])(?:airpods|surface)(?![a-z])", re.I)
_WIRELESS_RE = re.compile(_CONN_WIRELESS_PAT)
_CONNECTION_KNOWN_RE = re.compile(
    _join_patterns(
        _CONN_BLUETOOTH_PAT,
        _CONN_WIRED_PAT,
        r"usb",
        _CONN_RECEIVER_PAT,
        r"type-?c",
        r"3\.5",
    ),
    re.I,
)
_ENV_TOKEN_ALT = _join_patterns(
    r"windows\s*(?:10|11)?|win\s*(?:10|11)",
    _OS_MACOS_PAT,
    _OS_IOS_BOUNDED_PAT,
    _OS_ANDROID_EXTRACT_PAT,
    _OS_LINUX_BOUNDED_PAT,
    _CONN_BLUETOOTH_PAT,
    _CONN_RECEIVER_PAT,
    _CONN_WIRED_PAT,
    r"usb",
    _CONN_WIRELESS_PAT,
)
_ENV_NEGATION_PREFIX_RE = re.compile(
    r"(?:(?:不是|非|并非|不用|没用|没有用|未用|从不用|从没用|没怎么用|不走|不连|没连|没有连|未连|"
    r"不接|没接|没有接|未接|不开|没开|没有开|未开|不插|没插|没有插|未插|"
    r"不支持|不带|排除(?:了|掉)?|没有|无|别|不要)"
    r"(?:通过|用|连|接|开|走|插|着|了|是|过)?(?:的|这|那|个|这个|那个|我的|你的)?|"
    r"(?:不|没|未)(?:用|走|连|接|开|插)?)"
    rf"(?:(?:{_ENV_TOKEN_ALT})(?:的)?\s*(?:[、和及与或]|或者|还是)\s*)?$",
    re.I,
)
_SYSTEM_KNOWN_RE = re.compile(
    _join_patterns(*(pattern for _, pattern in _OS_FAMILY_SPECS)),
    re.I,
)
_MODEL_KNOWN_RE = re.compile(
    _join_patterns(
        *(pattern for _, pattern in _BRAND_SPECS),
        r"(?<![a-z0-9-])(?:g\d{3}|mx\s?\w+|k\d{2,4}|wh-\w+|wf-\w+)(?![a-z0-9-])",
    ),
    re.I,
)
_LOW_RISK_CLARIFY_SLOTS: dict[str, tuple[str, ...]] = {
    "单耳或整体无声音": ("side", "connection", "system"),
    "麦克风无声或收音异常": ("connection", "system"),
    "音频杂音/电流声/啸叫": ("connection", "system"),
    "降噪异常或通透失效": ("model", "connection"),
    "按键双击/连击": ("connection", "system"),
    "滚轮回滚或失灵": ("connection", "system"),
    "指针漂移/卡顿/跳帧": ("connection", "system"),
    "按键无响应或失灵": ("connection", "system"),
    "按键连击或串键": ("connection", "model"),
    "背光或指示灯异常": ("model", "connection"),
    "连接断开/无法配对": ("connection", "system"),
    "充电异常/续航衰减": ("model",),
}

# --- 4. PII / 联系方式词表（单一来源） ---
_PII_PHONE_LABEL_PAT = r"手机号|手机号码|电话号|电话号码|联系电话|联系方式"
_PII_ID_HINT_PAT = r"身份证|证件号|护照号|银行卡"
_PII_ID_VALUE_LABEL_PAT = r"身份证号?|证件号?|护照号?|银行卡号?"
_PII_WECHAT_ALIAS_PAT = r"(?<![a-z])(?:vx|wx|wechat)(?![a-z])"
_PII_QQ_HINT_PAT = r"qq号|企鹅号"
_PII_QQ_VALUE_LABEL_PAT = r"(?<![a-z])(?:qq号?|企鹅号)"
_PII_ADDRESS_LABEL_PAT = r"收货地址|收件地址|寄件地址|家庭地址|联系地址|收件人|联系人"

_CONTACT_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(?<![a-z0-9._%+-])[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}"),
    re.compile(r"(?<![\da-zA-Z])(?:\+?86[- ]?)?1[3-9]\d[- ]?\d{4}[- ]?\d{4}(?![\da-zA-Z])"),
    re.compile(r"(?<![\da-zA-Z])0\d{2,3}[- ]?\d{7,8}(?![\da-zA-Z])"),
    re.compile(
        rf"(?i)(?:{_PII_ID_VALUE_LABEL_PAT})\s*(?:[:：=]|是|为)?\s*"
        r"[a-z]{0,2}\d[\da-z -]{4,22}[\da-z]"
    ),
    re.compile(rf"(?:{_PII_PHONE_LABEL_PAT})\s*(?:[:：=]|是|为)?\s*\+?\d[\d -]{{5,20}}\d"),
    re.compile(r"(?:手机|电话)\s*[:：=]\s*\+?\d[\d -]{5,20}\d"),
    re.compile(rf"(?i)(?:微信号?|{_PII_WECHAT_ALIAS_PAT})\s*(?:[:：=]|是|为)?\s*[a-z0-9_-]{{5,24}}"),
    re.compile(rf"(?i){_PII_QQ_VALUE_LABEL_PAT}\s*(?:[:：=]|是|为)?\s*\d{{5,12}}(?!\d)"),
    re.compile(rf"(?:{_PII_ADDRESS_LABEL_PAT}|地址)\s*[:：=]\s*[^，,。！？!?;；\n\"\\]{{1,60}}"),
    re.compile(r"(?<![\da-zA-Z])\d{8,}[Xx]?(?![\da-zA-Z])"),
)
_CONTACT_HINT_RE = re.compile(
    rf"(?i)微信号|{_PII_WECHAT_ALIAS_PAT}|{_PII_QQ_HINT_PAT}|加微信|加我微信|"
    rf"加qq|加我qq|{_PII_PHONE_LABEL_PAT}|{_PII_ID_HINT_PAT}|"
    rf"{_PII_ADDRESS_LABEL_PAT}|{_join_terms(_PII_CALLBACK_TERMS)}"
)
_EXTERNAL_CODE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2,}-[A-Z0-9]+-[A-Z0-9-]{2,}")
_HANDOFF_SPLIT_RE = re.compile(r"[，,。！？!?;；、]+")
_HANDOFF_EXTRA_EXCLUDE_RE = re.compile(
    _join_patterns(
        r"除非|否则|不然|或者|等会|待会|一会|稍后|回头|不行再|没用再|解决不了再|实在不行|考虑",
        r"先排查|先试试|自己先|帮我看|看[看下]|告诉我|问一?下|咨询一下|查一?下|有没有人工|能不",
        r"投诉|取消|修改|[改换]地址|删除|注销|账号|还是|仍然|又|再次|解决了|已解决|恢复正常|结束咨询",
        _EXCLUDE_MULTI_INTENT_PAT,
        _PII_CALLBACK_TERMS,
    ),
    re.I,
)
_HANDOFF_NEGATION_RE = re.compile(
    r"(?:不用|不要|不必|无需|不需要|别|不想|没想|没打算|不打算|不准备|不愿意|暂不|先不|"
    r"不需|并非|不是|没要|没有要|还没要|千万别|千万不要)"
    r"(?:给我|帮我|直接|要|去|给|帮){0,2}"
    r"(?:(?:转接|转到|转|接入|接通|接|找|联系|换|切换)?(?:一下|个|位)?(?:人工|客服|真人)|"
    r"转(?=$|[，,。！!;；]))"
)
_EXPLICIT_HANDOFF_CLAUSE_RE = re.compile(
    r"^(?:请|麻烦|烦请|帮我|给我|我想|我要|直接|现在|立刻|马上|立即|就){0,4}"
    r"(?:转接|转到|转|接入|接通|接|联系|找|换|切换(?:到|成)?)"
    r"(?:一下|个|位)?"
    r"(?:人工客服|真人客服|人工服务|人工坐席|在线人工|人工|真人)"
    r"(?:吧|啊|呀|呗|谢谢|感谢|了)?$"
)


def contains_contact_or_pii(text: str) -> bool:
    """有限正则检测手机号、邮箱、证件号、微信/QQ、地址等联系方式或敏感编号。"""
    src = (text or "").strip()
    if not src:
        return False
    if _CONTACT_HINT_RE.search(src) or _EXTERNAL_CODE_RE.search(src):
        return True
    return any(pattern.search(src) for pattern in _CONTACT_VALUE_PATTERNS)


def redact_contact_or_pii(text: str, *, placeholder: str = "") -> str:
    """脱敏常见联系方式、证件号与长数字，用于检索与选择输入防护。"""
    cleaned = str(text or "")
    if not cleaned:
        return ""
    for pattern in _CONTACT_VALUE_PATTERNS:
        cleaned = pattern.sub(placeholder, cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def has_known_model(text: str) -> bool:
    """判断文本是否包含未被否定的已知品牌或型号表达。"""
    src = (text or "").strip()
    return _has_positive_env(src, _MODEL_KNOWN_RE) or _has_positive_env(
        src, _EXPLICIT_MODEL_CODE_RE
    )


def has_explicit_model_code(text: str) -> bool:
    """判断文本是否包含未被否定的具体型号代号或独立产品线名。"""
    src = (text or "").strip()
    return _has_positive_env(src, _EXPLICIT_MODEL_CODE_RE) or _has_positive_env(
        src, _EXPLICIT_PRODUCT_LINE_RE
    )


_BLUETOOTH_ENV_RE = re.compile(_CONN_BLUETOOTH_PAT, re.I)
_USB_OR_WIRED_ENV_RE = re.compile(
    _join_patterns(
        _CONN_WIRED_PAT,
        _CONN_RECEIVER_PAT,
        _COLLOQUIAL_DONGLE_PAT,
        r"(?<![a-z])usb(?!\s*(?:口?充电|线充电|充电线?))",
        r"type-?c",
        r"3\.5",
    ),
    re.I,
)
_STRIP_USB_WIRED_CONN_RE = re.compile(
    r"(?:有线(?:鼠标|连接)?|插线|插(?:着|了)(?:一?根)?线|"
    r"(?:2\.4\s?g\s*[/、与和]?\s*)?(?:usb\s*)?接收器|"
    r"2\.4\s?g|\bdongle\b|"
    r"(?<![a-z])usb(?![a-z])(?:\s*(?:连接|接口|端口|有线))?|"
    r"type-?c|3\.5\s?mm?)",
    re.I,
)
_STRIP_BLUETOOTH_CONN_RE = re.compile(
    r"(?:蓝牙(?:配对|连接|鼠标)?|\bbluetooth\b)",
    re.I,
)


def has_known_connection(text: str) -> bool:
    """判断文本是否包含未被否定的连接方式表达。"""
    return _has_positive_env(text, _CONNECTION_KNOWN_RE)


def has_positive_bluetooth_connection(text: str) -> bool:
    """判断文本是否正向明确说明使用蓝牙连接，排除“不是蓝牙/未连蓝牙/排除了蓝牙”等表达。"""
    return _has_positive_env(text, _BLUETOOTH_ENV_RE)


def has_positive_usb_or_wired_connection(text: str) -> bool:
    """判断文本是否正向明确说明使用有线/USB/2.4G接收器连接，排除“不插线/没插线/不是USB”等表达。"""
    return _has_positive_env(text, _USB_OR_WIRED_ENV_RE)


def has_ambiguous_wireless_without_mode(text: str) -> bool:
    """判断文本是否仅用口语无线表述（如“不用插东西/不插线/无线”）且未明确蓝牙或接收器、未排除蓝牙。"""
    src = (text or "").strip()
    if not src:
        return False
    if (
        has_known_connection(src)
        or has_positive_bluetooth_connection(src)
        or has_positive_usb_or_wired_connection(src)
        or has_excluded_bluetooth(src)
    ):
        return False
    return bool(_has_positive_env(src, _WIRELESS_RE) or _COLLOQUIAL_WIRELESS_RE.search(src))


def authoritative_connection_mode(text: str) -> str | None:
    """提取文本中单一明确且无冲突的连接大类（bluetooth 或 usb_wired），含糊或并存返回 None。"""
    has_bt = has_positive_bluetooth_connection(text)
    has_usb = has_positive_usb_or_wired_connection(text)
    if has_bt and not has_usb:
        return "bluetooth"
    if has_usb and not has_bt:
        return "usb_wired"
    return None


def strip_connection_tokens(text: str, *, mode: str = "all") -> str:
    """从环境或文本中移除冲突/未证实的连接方式词，保留系统、品牌与型号等无冲突上下文。"""
    src = str(text or "")
    if not src.strip():
        return ""
    cleaned = src
    changed = False
    if mode in {"usb_wired", "all"}:
        next_val, count = _STRIP_USB_WIRED_CONN_RE.subn(" ", cleaned)
        if count:
            cleaned = next_val
            changed = True
    if mode in {"bluetooth", "all"}:
        next_val, count = _STRIP_BLUETOOTH_CONN_RE.subn(" ", cleaned)
        if count:
            cleaned = next_val
            changed = True
    if not changed:
        return src.strip()
    cleaned = re.sub(r"[/、,，;；]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def has_known_system(text: str) -> bool:
    """判断文本是否包含未被否定的系统/设备表达。"""
    return _has_positive_env(text, _SYSTEM_KNOWN_RE)


def has_positive_term(text: str, term: str) -> bool:
    """按分句判断文本中是否正向出现指定条件词（排除否定修饰）。"""
    token = (term or "").strip()
    if not token:
        return False
    return _has_positive_env(text, re.compile(re.escape(token), re.I))


def _passes_fast_route_gate(
    src: str,
    *,
    include_interrogative: bool = False,
    include_uncertainty: bool = False,
    extra_excludes: tuple[re.Pattern[str], ...] = (),
) -> bool:
    """统一快路由保守门禁：命中 PII、业务越界、非真实陈述或疑难特征即返回 False 回退主 Agent。"""
    if (
        contains_contact_or_pii(src)
        or _FAST_GATE_OOS_RE.search(src)
        or _FAST_GATE_NON_ACTUAL_RE.search(src)
    ):
        return False
    if include_interrogative and _FAST_GATE_INTERROGATIVE_RE.search(src):
        return False
    if include_uncertainty and _FAST_GATE_UNCERTAINTY_RE.search(src):
        return False
    return not any(pattern.search(src) for pattern in extra_excludes)


def match_explicit_handoff_request(text: str) -> bool:
    """极保守识别首轮明确主动转人工表达；否定、条件、引用、疑问与混合意图均返回 False。"""
    src = (text or "").strip()
    if not (2 <= len(src) <= 120):
        return False
    if not _passes_fast_route_gate(
        src,
        include_interrogative=True,
        include_uncertainty=True,
        extra_excludes=(_HANDOFF_EXTRA_EXCLUDE_RE,),
    ):
        return False
    clauses = [clause.strip() for clause in _HANDOFF_SPLIT_RE.split(src) if clause.strip()]
    if not clauses or len(clauses) > 4:
        return False
    if any(_HANDOFF_NEGATION_RE.search(clause) for clause in clauses):
        return False
    return any(_EXPLICIT_HANDOFF_CLAUSE_RE.match(clause) for clause in clauses)


def _has_positive_env(text: str, pattern: re.Pattern[str]) -> bool:
    """按分句识别未被否定的环境词，避免把“不是蓝牙，是有线”误判为蓝牙。"""
    src = (text or "").strip()
    if not src:
        return False
    for clause in _CLAUSE_SPLIT_RE.split(src):
        if not clause:
            continue
        for match in pattern.finditer(clause):
            prefix = clause[max(0, match.start() - 24) : match.start()].rstrip()
            if _ENV_NEGATION_PREFIX_RE.search(prefix):
                continue
            return True
    return False


def _extract_positive_matches(text: str, pattern: re.Pattern[str]) -> list[str]:
    """按分句提取未被否定的正则原文匹配，保持原顺序去重。"""
    src = (text or "").strip()
    if not src:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for clause in _CLAUSE_SPLIT_RE.split(src):
        if not clause:
            continue
        for match in pattern.finditer(clause):
            prefix = clause[max(0, match.start() - 24) : match.start()].rstrip()
            if _ENV_NEGATION_PREFIX_RE.search(prefix):
                continue
            token = re.sub(r"\s+", " ", match.group(0)).strip()
            key = token.casefold()
            if token and key not in seen:
                seen.add(key)
                found.append(token)
    return found


def extract_explicit_environment(text: str) -> str:
    """仅提取用户原文中明确且未被否定的系统、连接方式、常见品牌与型号代号，绝不猜测。"""
    src = (text or "").strip()
    if not src:
        return ""
    tokens: list[str] = []
    seen_low: set[str] = set()
    for label, pattern in _EXPLICIT_ENV_PATTERNS:
        if _has_positive_env(src, pattern) and label.casefold() not in seen_low:
            tokens.append(label)
            seen_low.add(label.casefold())
    for code in _extract_positive_matches(src, _EXPLICIT_MODEL_CODE_RE):
        if code.casefold() not in seen_low:
            tokens.append(code)
            seen_low.add(code.casefold())
    return " ".join(tokens)[:200]


_ACTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("channel_balance", re.compile(r"声道平衡|左右平衡|声道设置|平衡是否居中|声道调到|左右声道")),
    ("output_device", re.compile(r"输出设备|默认播放设备|默认音频设备|播放设备选")),
    (
        "battery_power",
        re.compile(
            r"(?:确认|检查|查看).{0,4}电量|剩余电量|"
            r"电量(?:是否|充足|够不够|不足|正常|满|够用|没问题)|"
            r"有没有电|是否有电|充满电|满电|充电盒有电|确认供电|更换电池|电池电量|"
            r"电池.{0,4}(?:换新|换过|换了|正常|有电)|换(?:过|了)?(?:新)?电池"
        ),
    ),
    (
        "repair_bluetooth",
        re.compile(
            r"重新配对|重连蓝牙|移除旧配对|取消.{0,4}配对|清除.{0,4}配对|删除.{0,4}配对|"
            r"删掉.{0,4}(?:蓝牙|配对)|忽略此设备|忘记此设备|配对记录.{0,4}重连|"
            r"重新连接蓝牙|蓝牙.{0,4}重连"
        ),
    ),
    (
        "switch_device",
        re.compile(
            r"换(?:过|了)?(?:一?台|两台|多台|另?一台|几个|个|其他|别的)?(?:设备|手机|电脑)|"
            r"(?:另一台|两台|其他|别的)(?:设备|手机|电脑)(?:上|对比)?测试"
        ),
    ),
    (
        "replug_usb",
        re.compile(
            r"拔下.*插|拔插|重新插|重插|插紧|直连(?:电脑|主机|\s*usb)?|"
            r"改插.{0,8}usb|避开.{0,6}(?:扩展坞|集线器)|绕开.{0,6}(?:扩展坞|集线器)|"
            r"不要经过.{0,4}(?:扩展坞|集线器)|不用(?:扩展坞|集线器)|usb\s*集线器"
        ),
    ),
    (
        "switch_usb_port",
        re.compile(
            r"换(?:了|过)?(?:一?个|两个|两?个|几个|多个|其他|别的|另?一个)?"
            r"\s*(?:电脑自带的?)?\s*(?:usb\s*)?(?:接口|端口|口)"
        ),
    ),
    ("clean_sensor", re.compile(r"底部光孔|清理.*遮挡|传感器.*异物|外部浮尘")),
    ("backlight_brightness", re.compile(r"调亮背光|调节亮度|背光亮度|调高亮度|fn\+")),
    ("mute_input_mic", re.compile(r"开静音|静音|输入设备|录音权限|麦克风权限")),
    ("switch_app", re.compile(r"换个播放软件|换个软件|换个网页|空白页面|空白记事本")),
    ("anc_mode", re.compile(r"降噪还是通透|通透模式|降噪模式|耳塞是否贴合")),
    ("charge_cable", re.compile(r"原装充电线|原装线|换.*充电线|常规充电口")),
)
# --- 5. 尝试标记、结果反馈、澄清前缀与中间件短句词表（单一来源） ---
_TRIED_CLAUSE_SPLIT_RE = re.compile(_SENTENCE_BREAK_CLASS)
_TRIED_MARKER_RE = re.compile(
    r"已经|已(?=确认|检查|排查|试|换|调|插|重|配对|直连|拔|清)|刚才|刚刚|"
    r"刚(?=换|重|插|试|查|确认|配对|直连)|试过|试了|检查过|检查了|查过|调过|"
    r"看过了|配对过|重连过|换过|换了|换新|插过|拔插过|重置过|确认过|确认了|排查过"
)
_EXPLICIT_BATTERY_VERIFIED_RE = re.compile(
    r"电量(?:正常|充足|满|够用|没问题)|满电|充满电|电池(?:正常|已经换新|刚换|换新了)|"
    r"换(?:过|了)?(?:新)?电池"
)
_UNTRIED_CORE_TERMS: tuple[str, ...] = ("还没", "尚未", "没试", "没检查", "未检查", "没有检查")
_UNTRIED_EXTRA_TERMS: tuple[str, ...] = ("没有试", "未试")
_UNTRIED_PREFIX_RE = re.compile(_join_terms((*_UNTRIED_CORE_TERMS, *_UNTRIED_EXTRA_TERMS)))

_ALL_DONE_TERMS: tuple[str, ...] = (
    "都试过",
    "都试了",
    "全试过",
    "全试了",
    "全做了",
    "照着做了",
    "照着做完",
    "按你说的试",
    "按刚才的试",
    "刚才那个试",
    "刚才的都试",
    "前面说的都试",
    "步骤都试",
    "方案无效",
)
_OUTCOME_REPORTED_EXTRA_TERMS: tuple[str, ...] = (
    "试过了",
    "试了没用",
    "试了还是",
    "试了都不行",
    "不管用",
    "没用",
    "无效",
)
ALL_DONE_RE = re.compile(_join_terms(_ALL_DONE_TERMS))
OUTCOME_REPORTED_RE = re.compile(_join_terms((*_ALL_DONE_TERMS, *_OUTCOME_REPORTED_EXTRA_TERMS)))

CLARIFY_PREFIX_RE = re.compile(r"^(?:还需要确认|请确认|请问|需核对的条件)[：:，, ]*")
CLARIFY_FIELD_PREFIX_RE = re.compile(r"^(?:还需要确认|请确认|请问)[：:，, ]*")
QUESTION_SPLIT_RE = re.compile(r"[？?]")

# 中间件确定性短句控制词表（与 tool_policy.before_model 共享）
END_CONSULTATION_PHRASES: frozenset[str] = frozenset(
    {"不用了", "结束咨询", "结束本次咨询", "不需要帮助了"}
)
CANCEL_RETURN_PHRASES: frozenset[str] = frozenset(
    {"不退了", "不用退货了", "不退货了", "取消退货", "取消退货申请"}
)
UNRESOLVED_QUALITY_SHORT_PHRASES: frozenset[str] = frozenset(
    {
        "未解决",
        "没有解决",
        "没解决",
        "不管用",
        "没用",
        "无效",
        "还是没声音",
        "仍然没声音",
        "还是没有声音",
        "还是不行",
        "还是不响",
        "试了没用",
        "方案无效",
    }
)
EXPLICIT_HANDOFF_SHORT_PHRASES: frozenset[str] = frozenset(
    {"转人工", "人工客服", "找客服", "请转人工"}
)


def extract_action_spans(text: str) -> tuple[tuple[int, int, str], ...]:
    """按原文顺序返回每个具体排查操作的首个字符区间 (start, end, name)。"""
    low = (text or "").casefold()
    if not low:
        return ()
    found: list[tuple[int, int, str]] = []
    for name, pattern in _ACTION_PATTERNS:
        match = pattern.search(low)
        if match is not None:
            found.append((match.start(), match.end(), name))
    found.sort(key=lambda item: item[0])
    return tuple(found)


def extract_ordered_troubleshooting_actions(text: str) -> tuple[str, ...]:
    """按原文出现顺序提取具体排查操作标签，不推断未知步骤。"""
    return tuple(name for _, _, name in extract_action_spans(text))


def extract_troubleshooting_actions(text: str) -> frozenset[str]:
    """提取文本中明确提到的具体排查操作标签，用于同操作去重，不推断未知步骤。"""
    return frozenset(extract_ordered_troubleshooting_actions(text))


def extract_user_tried_clauses(statements: Collection[str]) -> tuple[str, ...]:
    """仅提取用户明确表示已执行过的排查分句，忽略未尝试或否定表达。"""
    tried: list[str] = []
    for text in statements:
        for clause in _TRIED_CLAUSE_SPLIT_RE.split(text or ""):
            piece = clause.strip()
            if not piece:
                continue
            low = piece.casefold()
            if _UNTRIED_PREFIX_RE.search(low):
                continue
            if not (
                _TRIED_MARKER_RE.search(low) or _EXPLICIT_BATTERY_VERIFIED_RE.search(low)
            ):
                continue
            if extract_troubleshooting_actions(low):
                tried.append(piece)
    return tuple(dict.fromkeys(tried))


def extract_tried_actions(statements: Collection[str]) -> frozenset[str]:
    """汇总用户多轮表述中明确已执行的排查操作标签集合。"""
    actions: set[str] = set()
    for clause in extract_user_tried_clauses(statements):
        actions.update(extract_troubleshooting_actions(clause))
    return frozenset(actions)


_FOLLOWUP_EXTRA_EXCLUDE_RE = re.compile(
    _join_patterns(
        _EXCLUDE_HANDOFF_AGENT_TERMS,
        r"转接|解决了|已解决|恢复正常|正常了|不用了|结束咨询|取消",
        r"不是|并非|没用过|不用|没有用|未用|不走|不连|没连|不支持",
        r"(?:换一?|另一)个|顺便|还有个|再问|新问题",
    ),
    re.I,
)
_CLARIFY_EXTRA_EXCLUDE_RE = re.compile(
    _join_patterns(
        ("试过", "试了", "没用", "无效", "不管用", "还是", "仍然", "好了"),
        _UNTRIED_CORE_TERMS,
    )
)
_FEEDBACK_EXTRA_EXCLUDE_RE = re.compile(
    _join_patterns(
        _UNTRIED_CORE_TERMS,
        _UNTRIED_EXTRA_TERMS,
        r"(?:已经|现在|终于)?(?:变好了|修好了|好了)(?=$|[，,。！!])",
    )
)
_UNRESOLVED_FEEDBACK_RE = re.compile(
    r"还是|仍然|仍旧|依然|依旧|没声音|没有声音|无声|不出声|听不见|听不到|不响|"
    r"不行|没用|无效|不管用|断连|断开|连不上|配不上|掉线|不亮|灯灭|失灵|没反应|"
    r"乱跳|回滚|连击|双击|串键|卡顿|漂移|杂音|电流声"
)
_SAFETY_FOLLOWUP_EXTRA_EXCLUDE_RE = re.compile(
    _join_patterns(
        r"会不会|算不算|正常不|设想|假定|以后|将来|未来|待会儿|等会儿",
        r"朋友|同事|别人|人家|他人|家人|室友|同学|网上|评论|评测|听说|说明书|上面写|写着|比方",
        r"两件事|两个问题|另外|此外|还有一|再顺便|顺带|同时问|另买|新买的",
        r"(?:别的|其他)(?:耳机|鼠标|键盘|设备)|换了?(?:一只|一副|一台|一件|个新)",
        rf"(?:{_join_terms(_SAFETY_NEGATION_PREFIX_TERMS)})[^，,。！？!?;；]{{0,6}}"
        rf"(?:{_join_terms(_SAFETY_NEGATED_STEMS)})",
    ),
    re.I,
)


def match_followup_safety_risk(text: str, active_category: str) -> bool:
    """保守识别同质量问题下自身设备正在或刚发生的安全风险陈述；疑难或换题返回 False。"""
    src = (text or "").strip()
    if active_category not in {"headphones", "mice", "keyboards"} or not (2 <= len(src) <= 160):
        return False
    if not has_safety_risk_term(src):
        return False
    if not _passes_fast_route_gate(
        src,
        include_interrogative=True,
        include_uncertainty=True,
        extra_excludes=(_FOLLOWUP_EXTRA_EXCLUDE_RE, _SAFETY_FOLLOWUP_EXTRA_EXCLUDE_RE),
    ):
        return False
    other_cats = [
        cat for cat, pattern in _CATEGORY_PATTERNS if cat != active_category and pattern.search(src)
    ]
    return not other_cats


def _infer_clarify_slots(
    missing_slot: str, missing_information: Collection[str]
) -> set[str]:
    slots: set[str] = set()
    if missing_slot in {"side", "connection", "system", "model"}:
        slots.add(missing_slot)
    joined = " ".join(str(item or "") for item in missing_information).casefold()
    if any(k in joined for k in ("型号", "品牌", "哪款")):
        slots.add("model")
    if any(
        k in joined
        for k in (
            "连接",
            "蓝牙",
            "有线",
            "接收器",
            "usb",
            "2.4g",
            "无线",
            "怎么连",
            "连电脑",
            "连的",
            "哪种方式",
            "接口",
        )
    ):
        slots.add("connection")
    if any(k in joined for k in ("系统", "操作系统")):
        slots.add("system")
    if any(
        k in joined for k in ("单侧", "双侧", "单边", "两边", "左耳", "右耳", "哪边", "哪一侧")
    ):
        slots.add("side")
    return slots


def _side_token(text: str) -> str:
    low = (text or "").casefold()
    if _BOTH_SIDES_RE.search(low):
        return "双侧"
    if "左耳" in low or "左边" in low:
        return "左耳"
    if "右耳" in low or "右边" in low:
        return "右耳"
    if is_known_single_side_audio(low):
        return "单侧"
    return ""


def match_clarification_answer(
    text: str,
    active_category: str,
    *,
    missing_slot: str = "",
    missing_information: Collection[str] = (),
) -> str | None:
    """保守识别用户对上一轮明确缺项（型号/连接/系统/单双侧）的直接答复；不符返回 None。"""
    src = (text or "").strip()
    if active_category not in {"headphones", "mice", "keyboards"} or not (1 <= len(src) <= 160):
        return None
    if has_safety_risk_term(src) or not _passes_fast_route_gate(
        src,
        include_interrogative=True,
        include_uncertainty=True,
        extra_excludes=(_FOLLOWUP_EXTRA_EXCLUDE_RE, _CLARIFY_EXTRA_EXCLUDE_RE),
    ):
        return None
    other_cats = [
        cat for cat, pattern in _CATEGORY_PATTERNS if cat != active_category and pattern.search(src)
    ]
    if other_cats:
        return None
    asked_slots = _infer_clarify_slots(missing_slot, missing_information)
    if not asked_slots:
        return None
    if "side" not in asked_slots and _matched_symptom_labels(active_category, src):
        return None
    answered = (
        ("connection" in asked_slots and has_known_connection(src))
        or ("system" in asked_slots and has_known_system(src))
        or ("model" in asked_slots and has_known_model(src))
        or ("side" in asked_slots and bool(_side_token(src)))
    )
    if not answered:
        return None
    env = extract_explicit_environment(src)
    if "side" in asked_slots:
        side = _side_token(src)
        if side and side not in env:
            env = f"{side} {env}".strip()
    return env[:200] if env else None


def match_environment_supplement(
    text: str, active_category: str, known_env: str = ""
) -> str | None:
    """保守识别 advised 状态下补充新型号/连接/系统条件的纯环境短句；无新增或疑难返回 None。"""
    src = (text or "").strip()
    if active_category not in {"headphones", "mice", "keyboards"} or not (1 <= len(src) <= 160):
        return None
    if has_safety_risk_term(src) or not _passes_fast_route_gate(
        src,
        include_interrogative=True,
        include_uncertainty=True,
        extra_excludes=(_FOLLOWUP_EXTRA_EXCLUDE_RE, _CLARIFY_EXTRA_EXCLUDE_RE),
    ):
        return None
    other_cats = [
        cat for cat, pattern in _CATEGORY_PATTERNS if cat != active_category and pattern.search(src)
    ]
    if other_cats or _matched_symptom_labels(active_category, src):
        return None
    env = extract_explicit_environment(src)
    if not env:
        return None
    known_tokens = {
        tok.casefold() for tok in extract_explicit_environment(known_env).split() if tok
    }
    new_tokens = [tok for tok in env.split() if tok.casefold() not in known_tokens]
    if not new_tokens:
        return None
    return env[:200]


_OS_FAMILY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pattern, re.I)) for name, pattern in _OS_FAMILY_SPECS
)
_OS_CONDITIONAL_PREFIX_RE = re.compile(
    r"(?:如果|若|假如|假设|要是)(?:你|您)?(?:当前|现在)?"
    r"(?:用的|使用|连接|为|是)?[^，,。！？!?;；]{0,6}$"
)
_OS_QUESTION_CLAUSE_RE = re.compile(r"[？?]|还是|或者|是否|吗")


def detect_assumed_unstated_os(reply: str, user_context: str) -> str | None:
    """检测在用户未提操作系统时，回复是否无条件擅自假设单一操作系统（如 Windows）。"""
    if not (reply or "").strip() or has_known_system(user_context):
        return None
    unconditional: set[str] = set()
    for clause in _CLAUSE_SPLIT_RE.split(reply):
        piece = clause.strip()
        if not piece or _OS_QUESTION_CLAUSE_RE.search(piece):
            continue
        clause_hits = [
            (name, list(pattern.finditer(piece)))
            for name, pattern in _OS_FAMILY_PATTERNS
            if pattern.search(piece)
        ]
        if len(clause_hits) != 1:
            continue
        name, matches = clause_hits[0]
        if any(
            not _OS_CONDITIONAL_PREFIX_RE.search(
                piece[max(0, m.start() - 16) : m.start()].rstrip()
            )
            for m in matches
        ):
            unconditional.add(name)
    if len(unconditional) == 1:
        return next(iter(unconditional))
    return None


def match_troubleshooting_feedback(
    text: str, active_category: str, active_issue: str = ""
) -> bool:
    """保守识别同质量问题下已执行具体排查步骤仍未解决的口语反馈；疑难或换题返回 False。"""
    src = (text or "").strip()
    if active_category not in {"headphones", "mice", "keyboards"} or not (2 <= len(src) <= 160):
        return False
    if has_safety_risk_term(src) or not _passes_fast_route_gate(
        src,
        include_interrogative=True,
        include_uncertainty=True,
        extra_excludes=(_FOLLOWUP_EXTRA_EXCLUDE_RE, _FEEDBACK_EXTRA_EXCLUDE_RE),
    ):
        return False
    other_cats = [
        cat for cat, pattern in _CATEGORY_PATTERNS if cat != active_category and pattern.search(src)
    ]
    if other_cats:
        return False
    if not extract_tried_actions([src]) or not _UNRESOLVED_FEEDBACK_RE.search(src):
        return False
    new_labels = _matched_symptom_labels(active_category, src)
    if new_labels:
        base_labels = set(_matched_symptom_labels(active_category, active_issue))
        if not set(new_labels) <= base_labels:
            return False
    return True


def match_single_category_quality(text: str) -> tuple[str, str] | None:
    """保守识别明确的单品类单症状首轮质量问句；含多意图、退货、订单、联系方式等返回 None。"""
    src = (text or "").strip()
    if not (2 <= len(src) <= 200):
        return None
    if not _passes_fast_route_gate(src, extra_excludes=(_FIRST_TURN_EXTRA_EXCLUDE_RE,)):
        return None
    matched = [cat for cat, pattern in _CATEGORY_PATTERNS if pattern.search(src)]
    if len(matched) != 1:
        return None
    category = matched[0]
    labels = _matched_symptom_labels(category, src)
    if len(labels) != 1:
        return None
    return category, extract_explicit_environment(src)


_MOUSE_BUTTON_UNRESPONSIVE_RE = re.compile(
    r"(?:左键|右键|中键|侧键|按键).{0,6}(?:失灵|没反应|无响应|点不动|按不动|不灵|按了没用|按了没反应)|"
    r"(?:失灵|没反应|无响应|点不动|按不动).{0,4}(?:左键|右键|中键|侧键|按键)"
)
_CLARIFY_HAS_BLUETOOTH_RE = re.compile(r"蓝牙|bluetooth", re.I)
_CLARIFY_CONN_MODE_TOKEN_RE = re.compile(
    r"有线|插线|接收器|2\.4\s?g|dongle|无线|(?<![a-z])usb(?![a-z])|type-?c|3\.5\s?mm",
    re.I,
)
_CLARIFY_CONN_INTENT_RE = re.compile(
    r"连接方式|怎么连|如何连|哪种方式|通过.{0,14}连|用.{0,14}连|"
    r"(?:有线|usb|接收器|2\.4\s?g|无线).{0,10}(?:还是|或|或者).{0,10}(?:有线|usb|接收器|2\.4\s?g|无线)",
    re.I,
)
_CLARIFY_STEP_QUESTION_RE = re.compile(
    r"试过|试了|有没有试|是否试过|恢复|仍然|还是(?:没反应|不行|失灵|没声音|断连)|之后|以后|"
    r"换(?:一个|个|其他|别的).{0,6}(?:口|端口|接口|电脑|设备)|"
    r"拔下|重插|插紧|直连|避开.{0,4}(?:扩展坞|集线器)",
    re.I,
)
_CLARIFY_OTHER_DIMENSION_RE = re.compile(
    r"系统|操作系统|型号|品牌|单侧|双侧|单边|两边|哪边|哪一侧"
)
_USER_EXCLUDED_BLUETOOTH_RE = re.compile(
    r"(?:(?<!是)不是|非|并非|不用|没用|没有用|未用|不走|不连|没连|没有连|未连|"
    r"不支持|不带|没有|无|排除)"
    r"(?:通过|用|连|接|了)?(?:的)?\s*(?:蓝牙|bluetooth)",
    re.I,
)
_BLUETOOTH_EXCLUDED_IN_REPLY_RE = re.compile(
    r"(?:不适用(?:于)?|不支持|不含|不包含|不包括|排除|(?<!是)不是|非|仅限非|除外)"
    r"(?:仅|通过|用|连|接)?(?:的)?\s*(?:蓝牙|bluetooth)",
    re.I,
)
_MOUSE_USB_ONLY_ADVICE_RE = re.compile(
    r"(?<![a-z])usb(?![a-z])|"
    r"有线(?:鼠标|连接)?|"
    r"(?:2\.4\s?g\s*)?接收器|"
    r"\bdongle\b|"
    r"集线器|扩展坞|"
    r"拔下.{0,8}(?:插|重插|插回)|"
    r"插回|重新插(?:入|紧)|重插|"
    r"直连电脑|"
    r"换.{0,6}(?:端口|接口|插口)",
    re.I,
)


def has_excluded_bluetooth(text: str) -> bool:
    """判断用户文本是否明确排除了蓝牙连接（避免把“是不是蓝牙”误判为排除）。"""
    return bool(_USER_EXCLUDED_BLUETOOTH_RE.search(text or ""))


def _reply_positively_covers_bluetooth(reply: str) -> bool:
    """判断回复是否正向覆盖了蓝牙场景，而非仅在“不适用于蓝牙”等排除说明中提及。"""
    src = (reply or "").strip()
    if not src or not _CLARIFY_HAS_BLUETOOTH_RE.search(src):
        return False
    for clause in _CLAUSE_SPLIT_RE.split(src):
        piece = clause.strip()
        if not piece or not _CLARIFY_HAS_BLUETOOTH_RE.search(piece):
            continue
        for match in _CLARIFY_HAS_BLUETOOTH_RE.finditer(piece):
            prefix = piece[max(0, match.start() - 14) : match.start()].rstrip()
            if _BLUETOOTH_EXCLUDED_IN_REPLY_RE.search(prefix + match.group(0)):
                continue
            return True
    return False


_BLUETOOTH_ADVICE_ACTION_RE = re.compile(
    r"蓝牙|bluetooth|重新配对|取消.{0,4}配对|移除.{0,4}配对|删除.{0,4}配对|忽略此设备",
    re.I,
)


def advice_is_usb_or_wired_only(advice_text: str) -> bool:
    """判断既往展示建议是否仅面向 USB/有线/接收器排查（未正向覆盖蓝牙分支）。"""
    src = (advice_text or "").strip()
    if not src:
        return False
    return bool(_MOUSE_USB_ONLY_ADVICE_RE.search(src)) and not _reply_positively_covers_bluetooth(
        src
    )


def advice_is_bluetooth_only(advice_text: str) -> bool:
    """判断既往展示建议是否仅面向蓝牙排查（不含 USB/有线/接收器拔插步骤）。"""
    src = (advice_text or "").strip()
    if not src:
        return False
    if _MOUSE_USB_ONLY_ADVICE_RE.search(src):
        return False
    return _reply_positively_covers_bluetooth(src) or bool(
        _BLUETOOTH_ADVICE_ACTION_RE.search(src)
    )


def is_prior_advice_connection_superseded(
    last_advice_text: str, latest_user: str, current_env: str = ""
) -> bool:
    """判断最新用户表述/连接纠偏是否使既往单连接排查建议失效（USB→蓝牙 或 蓝牙→有线/USB接收器）。"""
    if not (last_advice_text or "").strip():
        return False
    mode = authoritative_connection_mode(latest_user)
    if mode is None and not (
        has_positive_bluetooth_connection(latest_user)
        or has_positive_usb_or_wired_connection(latest_user)
    ):
        mode = authoritative_connection_mode(current_env)
    if mode == "bluetooth" and advice_is_usb_or_wired_only(last_advice_text):
        return True
    if mode == "usb_wired" and advice_is_bluetooth_only(last_advice_text):
        return True
    return False


def detect_assumed_unstated_mouse_usb_connection(reply: str, user_context: str) -> bool:
    """检测鼠标故障在用户未说明连接方式且未排除蓝牙时，回复是否仅给出 USB/有线/接收器排查。"""
    src = (reply or "").strip()
    if not src:
        return False
    if (
        has_known_connection(user_context)
        or has_positive_usb_or_wired_connection(user_context)
        or has_excluded_bluetooth(user_context)
    ):
        return False
    if not _MOUSE_USB_ONLY_ADVICE_RE.search(src):
        return False
    if _reply_positively_covers_bluetooth(src):
        return False
    return True


def build_connection_clarification_question(category: str, known_text: str) -> str:
    """生成完整且口语化的连接方式单问，确保未排除蓝牙时始终涵盖蓝牙选项。"""
    cat_noun = {"headphones": "耳机", "mice": "鼠标", "keyboards": "键盘"}.get(category, "设备")
    low = (known_text or "").casefold()
    if _has_positive_env(low, _WIRELESS_RE) or _COLLOQUIAL_WIRELESS_RE.search(low):
        return f"这款{cat_noun}目前是用蓝牙还是 USB/2.4G 接收器连接的？"
    if category in {"mice", "keyboards"}:
        return f"这款{cat_noun}目前是通过有线、2.4G/USB 接收器还是蓝牙连接的？"
    return f"这款{cat_noun}目前是通过蓝牙、2.4G/USB 接收器还是有线连接的？"


def normalize_connection_clarification(
    question: str,
    *,
    category: str,
    known_text: str,
    force_connection_slot: bool = False,
) -> str:
    """兜底补全遗漏蓝牙选项的连接方式补问，绝不改写排查步骤追问或用户已排除蓝牙的场景。"""
    text = (question or "").strip()
    if not text or category not in {"headphones", "mice", "keyboards"}:
        return text
    if _CLARIFY_HAS_BLUETOOTH_RE.search(text):
        return text
    if has_known_connection(known_text) or _USER_EXCLUDED_BLUETOOTH_RE.search(known_text or ""):
        return text
    if _CLARIFY_STEP_QUESTION_RE.search(text) or extract_troubleshooting_actions(text):
        return text
    has_mode_token = bool(_CLARIFY_CONN_MODE_TOKEN_RE.search(text))
    if (
        not force_connection_slot
        and not has_mode_token
        and _CLARIFY_OTHER_DIMENSION_RE.search(text)
    ):
        return text
    is_conn_question = force_connection_slot or (
        bool(_CLARIFY_CONN_INTENT_RE.search(text))
        and (has_mode_token or any(k in text for k in ("连接方式", "怎么连", "如何连")))
    )
    if not is_conn_question:
        return text
    return build_connection_clarification_question(category, known_text)


def pick_low_risk_clarification(
    category: str,
    label: str | None,
    known_text: str,
    asked_questions: tuple[str, ...] | list[str] = (),
) -> tuple[str, str, str] | None:
    """为已识别的常见低风险无规则症状挑选首个未回答且未问过的关键条件。"""
    low = (known_text or "").casefold()
    if label and label in _LOW_RISK_CLARIFY_SLOTS:
        slots = _LOW_RISK_CLARIFY_SLOTS[label]
    elif category == "mice" and _MOUSE_BUTTON_UNRESPONSIVE_RE.search(low):
        slots = ("connection", "system")
    else:
        return None
    cat_noun = {"headphones": "耳机", "mice": "鼠标", "keyboards": "键盘"}.get(category, "设备")
    for slot in slots:
        if slot == "side":
            if is_known_single_side_audio(low) or _BOTH_SIDES_RE.search(low):
                continue
            question = "是单边（左耳或右耳）没声音，还是两边都没有声音？"
            field = "单侧还是双侧无声"
        elif slot == "connection":
            if _has_positive_env(low, _CONNECTION_KNOWN_RE):
                continue
            question = build_connection_clarification_question(category, low)
            field = "当前连接方式"
        elif slot == "system":
            if _has_positive_env(low, _SYSTEM_KNOWN_RE):
                continue
            question = (
                "你当前连接的是什么系统或设备"
                "（比如 Windows、macOS、iOS 还是 Android）？"
            )
            field = "当前系统"
        elif slot == "model":
            if _has_positive_env(low, _MODEL_KNOWN_RE):
                continue
            question = f"请问这款{cat_noun}的具体品牌和型号是什么？"
            field = "设备品牌和型号"
        else:
            continue
        if any(question in asked for asked in asked_questions):
            continue
        return slot, question, field
    return None
