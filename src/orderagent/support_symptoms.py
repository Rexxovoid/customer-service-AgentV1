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


def symptom_label(category: str, text: str) -> str | None:
    low = (text or "").casefold()
    # 优先区分操作和现象组合，避免仅因提到“蓝牙”就归入断连。
    concepts = {
        "headphones": [
            (r"(只有|就|仅).{0,4}(一只|一边|一侧).{0,5}(响|听|出声)|听不见|听不到声音", "无声")
        ],
        "mice": [(r"(点|按).{0,3}(一|1).{0,6}(两|二|2|多次)", "双击")],
        "keyboards": [(r"(按|敲).{0,3}(一|1).{0,6}(两|二|2|多次)", "连击")],
    }
    for pattern, hint in concepts.get(category, []):
        if re.search(pattern, low):
            low += hint
    if category == "keyboards" and any(word in low for word in ("背光", "灯光", "指示灯", "rgb")):
        return "背光或指示灯异常"
    for target_category, label, keywords in SYMPTOM_PATTERNS:
        if target_category is not None and target_category != category:
            continue
        if any(kw in low for kw in keywords):
            return label
    if has_charging_thermal_symptom(low):
        return "充电异常/续航衰减"
    return None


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
