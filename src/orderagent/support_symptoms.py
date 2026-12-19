"""质量咨询与经验审核共用的故障分类。保留标签顺序，语义归类按其编号返回。"""

import hashlib
import re

SAFETY_RISK_TERMS = (
    "鼓包",
    "冒烟",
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
    "电池膨胀",
)
_CLAUSE_SPLIT_RE = re.compile(r"[，,。！？!?;；\n]+|但是|不过|可是|而是|反而|但")
_SAFETY_TERM_PATTERN = "|".join(
    sorted((re.escape(term) for term in SAFETY_RISK_TERMS), key=len, reverse=True)
)
_CHARGING_HEAT_FRAGMENT = (
    r"(?:充电|电池|充电盒|充电仓)"
    r"(?:(?!不|没|无|未)[^，,。！？!?;；]){0,6}发热"
)
_SAFETY_RISK_RE = re.compile(rf"(?:{_SAFETY_TERM_PATTERN}|{_CHARGING_HEAT_FRAGMENT})")
_NEGATION_PREFIX_RE = re.compile(
    r"(?:不|没|没有|无|未|并未|并不|并无|不算|谈不上|绝无|并非)"
    r"(?:怎么|太|会|见|有|出现|存在|发现)?"
    rf"(?:(?:{_SAFETY_TERM_PATTERN}|发热|烫)[、和及与或])?$"
)
_THERMAL_CHARGING_RE = re.compile(
    r"发烫|很烫|太烫|好烫|滚烫|特别烫|非常烫|有点烫|烫手|烫得|烫人|烫到|过热|"
    r"异常发热|严重发热|发热严重|发热厉害|发热明显|发热发烫|充电发热|鼓包|电池膨胀|"
    + _CHARGING_HEAT_FRAGMENT
)


def _has_positive_pattern(text: str, pattern: re.Pattern[str]) -> bool:
    """按分句识别未被否定词修饰的风险或发热词，避免将“不发烫/无异味”误判为风险。"""
    low = (text or "").casefold()
    if not low:
        return False
    for clause in _CLAUSE_SPLIT_RE.split(low):
        if not clause:
            continue
        for match in pattern.finditer(clause):
            prefix = clause[max(0, match.start() - 12) : match.start()].rstrip()
            if _NEGATION_PREFIX_RE.search(prefix):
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
_BACKLIGHT_OK_RE = re.compile(
    r"(?:背光|灯光|指示灯|rgb).{0,4}"
    r"(?:正常|没问题|好的|亮的|是亮的|可以亮|能亮|没坏|不坏)|"
    r"(?:不是|并非|并没有|并不是|不是因为).{0,2}(?:背光|灯光|指示灯|rgb)"
)
_NEGATED_SYMPTOM_PREFIX_RE = re.compile(r"(?:不是|并非|并没有|并不是|不是因为|不算)$")
_MIC_WORDS = SYMPTOM_PATTERNS[0][2]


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
_BOTH_SIDES_RE = re.compile(r"两边|双耳|两只|左右耳|左耳.*右耳|右耳.*左耳")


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
_FAST_ROUTE_EXCLUDE_RE = re.compile(
    r"退货|退款|退钱|换货|退掉|退了|退回|能退|可以退|怎么退|想退|要退|申请退|"
    r"无理由|不想要了|买错了|发错了|少发|漏发|破损|补发|赔|维修|寄修|返修|"
    r"订单|单号|下单|查单|查一下单|我的单|帮我查|demo-|物流|快递|发货|签收|收货|"
    r"到货|保修|质保|发票|售后政策|多少钱|价格|参数|推荐|买哪款|对比|介绍|"
    r"有没有货|库存|支持吗|支不支持|能用吗|兼容吗|哪个好|怎么选|区别|"
    r"人工|客服|真人|换人|投诉|机器人|结束了|不用了|取消|解决了|已解决|"
    r"上次|之前|先前|此前|还是|仍然|又|再次|复发|说错了|说反了|讲错了|更正|纠正|"
    r"不是.+而是|另外一个|另一个|顺便|还有|另外|以及|并且|而且|同时|"
    r"问两个|两个问题|两件事|分别|"
    r"如果|假如|假设|要是|万一|的话|若是|会不会|准备|打算|计划|"
    r"他说|她说|朋友说|别人说|有人说|例如|比如|"
    r"api_key|password|bearer |cookie|密码|支付密码|[“「『\"\n]",
    re.I,
)
_EXPLICIT_ENV_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Windows 11", re.compile(r"windows\s*11|win\s*11", re.I)),
    ("Windows 10", re.compile(r"windows\s*10|win\s*10", re.I)),
    ("Windows", re.compile(r"windows(?!\s*(?:10|11))", re.I)),
    ("macOS", re.compile(r"mac\s?os|macbook|苹果电脑", re.I)),
    ("iOS", re.compile(r"ios|iphone|ipad|苹果手机", re.I)),
    ("Android", re.compile(r"android|安卓", re.I)),
    ("Linux", re.compile(r"linux", re.I)),
    ("蓝牙", re.compile(r"蓝牙|bluetooth", re.I)),
    ("USB接收器", re.compile(r"(?:usb\s*)?接收器|2\.4\s?g", re.I)),
    ("有线", re.compile(r"有线|插线", re.I)),
    ("USB", re.compile(r"(?<![a-z])usb(?!\s*(?:接收器|口?充电|线充电|充电))", re.I)),
    ("无线", re.compile(r"无线", re.I)),
    ("罗技", re.compile(r"罗技|logitech", re.I)),
    ("雷蛇", re.compile(r"雷蛇|razer", re.I)),
    ("海盗船", re.compile(r"海盗船|corsair", re.I)),
    ("索尼", re.compile(r"索尼|sony", re.I)),
    ("AirPods", re.compile(r"airpods", re.I)),
    ("苹果", re.compile(r"苹果|apple", re.I)),
    ("微软", re.compile(r"微软|microsoft|surface", re.I)),
    ("樱桃", re.compile(r"樱桃|cherry", re.I)),
    ("赛睿", re.compile(r"赛睿|steelseries", re.I)),
    ("冰豹", re.compile(r"冰豹|roccat", re.I)),
    ("Keychron", re.compile(r"keychron", re.I)),
    ("IKBC", re.compile(r"ikbc", re.I)),
)
_CONNECTION_KNOWN_RE = re.compile(
    r"蓝牙|bluetooth|有线|插线|usb|2\.4\s?g|接收器|type-?c|3\.5", re.I
)
_ENV_TOKEN_ALT = (
    r"windows\s*(?:10|11)?|win\s*(?:10|11)|mac\s?os|macbook|苹果电脑|ios|iphone|ipad|"
    r"苹果手机|android|安卓|linux|蓝牙|bluetooth|(?:usb\s*)?接收器|2\.4\s?g|有线|插线|usb|无线"
)
_ENV_NEGATION_PREFIX_RE = re.compile(
    r"(?:不是|非|并非|不用|没用|没有用|未用|从不用|从没用|没怎么用|不走|不连|没连|没有连|未连|"
    r"不接|没接|没有接|未接|不开|没开|没有开|未开|不支持|不带|没有|无|别|不要)"
    r"(?:通过|用|连|接|开|走|是|过)?(?:的|这|那|个|这个|那个|我的|你的)?"
    rf"(?:(?:{_ENV_TOKEN_ALT})(?:的)?\s*(?:[、和及与或]|或者|还是)\s*)?$",
    re.I,
)
_SYSTEM_KNOWN_RE = re.compile(
    r"windows|win\s?(?:10|11)|mac\s?os|macbook|苹果电脑|iphone|ipad|ios|android|安卓|鸿蒙|linux",
    re.I,
)
_MODEL_KNOWN_RE = re.compile(
    r"罗技|logitech|雷蛇|razer|海盗船|corsair|索尼|sony|苹果|apple|airpods|"
    r"微软|microsoft|surface|樱桃|cherry|赛睿|steelseries|roccat|冰豹|"
    r"华为|huawei|小米|xiaomi|jbl|bose|森海塞尔|sennheiser|铁三角|漫步者|"
    r"ikbc|keychron|akko|filco|ducky|vgn|达尔优|雷柏|rapoo|hyperx|极度未知|"
    r"rog|华硕|\bg\d{3}\b|\bmx\s?\w+|\bk\d{2,4}\b|\bwh-\w+|\bwf-\w+",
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


_CONTACT_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(?<![a-z0-9._%+-])[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}"),
    re.compile(r"(?<![\da-zA-Z])(?:\+?86[- ]?)?1[3-9]\d[- ]?\d{4}[- ]?\d{4}(?![\da-zA-Z])"),
    re.compile(r"(?<![\da-zA-Z])0\d{2,3}[- ]?\d{7,8}(?![\da-zA-Z])"),
    re.compile(
        r"(?i)(?:身份证号?|证件号?|护照号?|银行卡号?)\s*(?:[:：=]|是|为)?\s*"
        r"[a-z]{0,2}\d[\da-z -]{4,22}[\da-z]"
    ),
    re.compile(
        r"(?:手机号|手机号码|电话号|电话号码|联系电话|联系方式)\s*(?:[:：=]|是|为)?\s*"
        r"\+?\d[\d -]{5,20}\d"
    ),
    re.compile(r"(?:手机|电话)\s*[:：=]\s*\+?\d[\d -]{5,20}\d"),
    re.compile(
        r"(?i)(?:微信号?|(?<![a-z])(?:vx|wx|wechat)(?![a-z]))\s*(?:[:：=]|是|为)?\s*"
        r"[a-z0-9_-]{5,24}"
    ),
    re.compile(r"(?i)(?<![a-z])(?:qq号?|企鹅号)\s*(?:[:：=]|是|为)?\s*\d{5,12}(?!\d)"),
    re.compile(
        r"(?:收货地址|收件地址|寄件地址|家庭地址|联系地址|地址|收件人|联系人)"
        r"\s*[:：=]\s*[^，,。！？!?;；\n\"\\]{1,60}"
    ),
    re.compile(r"(?<![\da-zA-Z])\d{8,}[Xx]?(?![\da-zA-Z])"),
)
_CONTACT_HINT_RE = re.compile(
    r"(?i)微信号|(?<![a-z])(?:vx|wx|wechat)(?![a-z])|qq号|企鹅号|加微信|加我微信|"
    r"加qq|加我qq|手机号|手机号码|电话号|电话号码|联系电话|联系方式|身份证|证件号|"
    r"护照号|银行卡|收货地址|收件地址|寄件地址|家庭地址|联系地址|收件人|联系人|"
    r"联系我|回电|打给我"
)
_EXTERNAL_CODE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2,}-[A-Z0-9]+-[A-Z0-9-]{2,}")
_HANDOFF_SPLIT_RE = re.compile(r"[，,。！？!?;；、]+")
_HANDOFF_EXCLUDE_RE = re.compile(
    r"[？?]|吗|么|呢|是否|能不能|可不可以|可以吗|可以不|行不行|行吗|好不好|好吗|对不对|对吗|"
    r"能不|怎么转|如何转|有没有人工|有人工吗|是不是|要不要|需不需要|难道|干嘛|为什么|为何|"
    r"如果|假如|假设|要是|万一|的话|若是|除非|否则|不然|或者|等会|待会|一会|稍后|回头|"
    r"不行再|没用再|解决不了再|实在不行|可能|大概|或许|也许|考虑|打算|准备|计划|"
    r"他说|她说|他们说|朋友说|别人说|有人说|例如|比如|举例|引用|刚才说|上次说|之前说|"
    r"退货|退款|退钱|换货|退掉|退了|退回|退个|申请退|能退|可以退|怎么退|想退|要退|"
    r"无理由|不想要了|买错了|发错了|少发|漏发|补发|赔|维修|寄修|返修|"
    r"订单|单号|下单|查单|我的单|帮我查|查一下|查下|demo-|物流|快递|发货|签收|收货|到货|"
    r"保修|质保|发票|售后政策|多少钱|价格|参数|推荐|买哪款|对比|介绍|库存|"
    r"顺便|还有|另外|以及|并且|而且|同时|问两个|两个问题|两件事|分别|投诉|"
    r"取消|修改|改地址|换地址|删除|注销|账号|密码|"
    r"帮我看|看看|看下|告诉我|怎么解决|怎么办|咋办|咋整|怎么修|如何处理|怎么用|怎么连|"
    r"怎么配对|怎么开|怎么关|怎么调|怎么设置|问一下|问下|咨询一下|先排查|先试试|自己先|"
    r"上次|之前|先前|此前|还是|仍然|又|再次|复发|说错了|说反了|讲错了|更正|纠正|"
    r"解决了|已解决|恢复正常|结束咨询|不退了|联系我|回电|打给我|"
    r"[“”‘’「」『』\"'\n]",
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
    return _has_positive_env((text or "").casefold(), _MODEL_KNOWN_RE)


def match_explicit_handoff_request(text: str) -> bool:
    """极保守识别首轮明确主动转人工表达；否定、条件、引用、疑问与混合意图均返回 False。"""
    src = (text or "").strip()
    if not (2 <= len(src) <= 120):
        return False
    if _HANDOFF_EXCLUDE_RE.search(src):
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


def extract_explicit_environment(text: str) -> str:
    """仅提取用户原文中明确且未被否定的系统、连接方式与常见品牌，绝不猜测。"""
    src = (text or "").strip()
    if not src:
        return ""
    tokens: list[str] = []
    for label, pattern in _EXPLICIT_ENV_PATTERNS:
        if _has_positive_env(src, pattern) and label not in tokens:
            tokens.append(label)
    return " ".join(tokens)[:200]


def match_single_category_quality(text: str) -> tuple[str, str] | None:
    """保守识别明确的单品类单症状首轮质量问句；含多意图、退货、订单、联系方式等返回 None。"""
    src = (text or "").strip()
    if not (2 <= len(src) <= 200):
        return None
    if _FAST_ROUTE_EXCLUDE_RE.search(src) or contains_contact_or_pii(src):
        return None
    matched = [cat for cat, pattern in _CATEGORY_PATTERNS if pattern.search(src)]
    if len(matched) != 1:
        return None
    category = matched[0]
    labels = _matched_symptom_labels(category, src)
    if len(labels) != 1:
        return None
    return category, extract_explicit_environment(src)


def pick_low_risk_clarification(
    category: str,
    label: str | None,
    known_text: str,
    asked_questions: tuple[str, ...] | list[str] = (),
) -> tuple[str, str, str] | None:
    """为已识别的常见低风险无规则症状挑选首个未回答且未问过的关键条件。"""
    if not label or label not in _LOW_RISK_CLARIFY_SLOTS:
        return None
    low = (known_text or "").casefold()
    cat_noun = {"headphones": "耳机", "mice": "鼠标", "keyboards": "键盘"}.get(category, "设备")
    for slot in _LOW_RISK_CLARIFY_SLOTS[label]:
        if slot == "side":
            if is_known_single_side_audio(low) or _BOTH_SIDES_RE.search(low):
                continue
            question = "是单边（左耳或右耳）没声音，还是两边都没有声音？"
            field = "单侧还是双侧无声"
        elif slot == "connection":
            if _has_positive_env(low, _CONNECTION_KNOWN_RE):
                continue
            if _has_positive_env(low, re.compile(r"无线")):
                question = f"这款{cat_noun}目前是用蓝牙还是 USB 接收器连接的？"
            elif category == "keyboards":
                question = "这款键盘目前是通过有线、蓝牙还是 USB 接收器连接的？"
            else:
                question = f"这款{cat_noun}目前是通过蓝牙、2.4G/USB 接收器还是有线连接的？"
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
