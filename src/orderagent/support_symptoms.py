"""质量咨询与经验审核共用的故障分类。保留标签顺序，语义归类按其编号返回。"""

import hashlib
import re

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
    return None


def symptom_fingerprint(category: str, label: str) -> str:
    digest = hashlib.sha256(f"{category}:{label}".encode()).hexdigest()[:12]
    return f"cluster:{category}:{digest}"


KNOWN_SYMPTOMS = {
    symptom_fingerprint(cat, label): label
    for category, label, _ in SYMPTOM_PATTERNS
    for cat in ([category] if category else ["headphones", "mice", "keyboards"])
}
