"""售前多约束防幻觉选品引擎：基于本地2016年历史商品目录建立确定性证据索引与动作决策层。"""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from orderagent.repositories.json_records import load_records
from orderagent.repositories.product_repository import (
    BRAND_ALIASES as REPO_BRAND_ALIASES,
)
from orderagent.repositories.product_repository import (
    CATEGORY_ALIASES as REPO_CATEGORY_ALIASES,
)
from orderagent.repositories.product_repository import (
    JsonProductRepository,
    normalize,
)
from orderagent.schemas.product_schema import (
    CNY_TO_USD_REFERENCE_RATE,
    ComparisonRow,
    HeadphoneFormFactor,
    PresalesDecision,
    PresalesRecommendationResult,
    PresalesRecommendQuery,
    RecommendedProductItem,
    StoredProduct,
    format_historical_price_fields,
    resolve_headphone_form_factor,
)

CategoryLiteral = Literal["mice", "keyboards", "headphones"]

BUDGET_CONVERSION_NOTE_TEMPLATE = (
    "已按固定参考汇率 1 USD ≈ {rate:g} CNY 将人民币预算近似换算为美元历史参考价区间"
    "（仅用于2016年历史参考价筛选，非实时汇率及当前售价）。"
)

CATEGORY_DISPLAY_NAMES: dict[CategoryLiteral, str] = {
    "mice": "鼠标",
    "keyboards": "键盘",
    "headphones": "耳机",
}

CATEGORY_ALIASES: dict[str, CategoryLiteral] = {
    **REPO_CATEGORY_ALIASES,
    "earphone": "headphones",
    "earphones": "headphones",
    "earbud": "headphones",
    "耳麦": "headphones",
    "耳塞": "headphones",
    "头戴耳机": "headphones",
    "蓝牙耳机": "headphones",
    "游戏耳机": "headphones",
    "降噪耳机": "headphones",
    "电竞鼠标": "mice",
    "游戏鼠标": "mice",
    "办公鼠标": "mice",
    "无线鼠标": "mice",
    "机械键盘": "keyboards",
    "游戏键盘": "keyboards",
    "无线键盘": "keyboards",
}

UNSUPPORTED_CATEGORY_TERMS: tuple[str, ...] = (
    "显示器",
    "显卡",
    "笔记本",
    "电脑主机",
    "台式机",
    "手机",
    "平板",
    "音箱",
    "音响",
    "路由器",
    "摄像头",
    "手柄",
    "鼠标垫",
    "内存条",
    "固态硬盘",
    "充电宝",
    "monitor",
    "laptop",
    "smartphone",
    "tablet",
    "speaker",
    "router",
    "webcam",
    "mousepad",
)

# 规范化品牌键 -> (展示名, 中英文常见别名)。覆盖 data/products.json 常见品牌及外部常见询问品牌。
CANONICAL_BRAND_ALIASES: dict[str, tuple[str, tuple[str, ...]]] = {
    "logitech": ("Logitech", ("罗技", "logitech", "logi")),
    "razer": ("Razer", ("雷蛇", "razer", "灯厂")),
    "corsair": ("Corsair", ("海盗船", "美商海盗船", "corsair")),
    "roccat": ("ROCCAT", ("冰豹", "roccat")),
    "microsoft": ("Microsoft", ("微软", "microsoft")),
    "apple": ("Apple", ("苹果", "apple")),
    "sony": ("Sony", ("索尼", "sony")),
    "bose": ("Bose", ("博士", "bose")),
    "beats by dr dre": (
        "Beats by Dr. Dre",
        ("beats by dr. dre", "beats by dr dre", "魔声beats", "beats"),
    ),
    "sennheiser": ("Sennheiser", ("森海塞尔", "森海", "sennheiser")),
    "audio technica": ("Audio-Technica", ("铁三角", "audio-technica", "audio technica")),
    "skullcandy": ("Skullcandy", ("骷髅头", "skullcandy")),
    "hp": ("HP", ("惠普", "hp")),
    "lenovo": ("Lenovo", ("联想", "lenovo")),
    "samsung": ("Samsung", ("三星", "samsung")),
    "kensington": ("Kensington", ("肯辛通", "kensington")),
    "steelseries": ("SteelSeries", ("赛睿", "steelseries")),
    "hyperx": ("HyperX", ("极度未知", "hyperx")),
    "kingston": ("Kingston", ("金士顿", "kingston")),
    "cooler master": ("Cooler Master", ("酷冷至尊", "酷冷", "cooler master")),
    "jbl": ("JBL", ("jbl",)),
    "akg": ("AKG", ("爱科技", "akg")),
    "jabra": ("Jabra", ("捷波朗", "jabra")),
    "plantronics": ("Plantronics", ("缤特力", "plantronics")),
    "creative": ("Creative", ("创新", "creative")),
    "denon": ("Denon", ("天龙", "denon")),
    "klipsch": ("Klipsch", ("杰士", "klipsch")),
    "marshall": ("Marshall", ("马歇尔", "marshall")),
    "yamaha": ("Yamaha", ("雅马哈", "yamaha")),
    "panasonic": ("Panasonic", ("松下", "panasonic")),
    "pioneer": ("Pioneer", ("先锋", "pioneer")),
    "lg": ("LG", ("lg",)),
    "monster": ("Monster", ("魔声", "monster")),
    "koss": ("Koss", ("高斯", "koss")),
    "jvc": ("JVC", ("杰伟世", "jvc")),
    "bowers wilkins": ("Bowers & Wilkins", ("宝华韦健", "bowers & wilkins", "bowers wilkins")),
    "turtle beach": ("Turtle Beach", ("乌龟海岸", "turtle beach")),
    "astro gaming": ("Astro Gaming", ("astro gaming", "astro")),
    "thermaltake": ("Thermaltake", ("曜越", "thermaltake")),
    "aftershokz": ("AfterShokz", ("韶音", "aftershokz")),
    "v moda": ("V-MODA", ("v-moda", "v moda")),
    "blue microphones": ("Blue Microphones", ("blue microphones",)),
    "stanton": ("Stanton", ("stanton",)),
    "seal shield": ("Seal Shield", ("seal shield",)),
    "insignia": ("Insignia", ("insignia",)),
    "azio": ("AZIO", ("azio",)),
    "adesso": ("Adesso", ("adesso",)),
    "evga": ("EVGA", ("evga",)),
    "parrot": ("Parrot", ("parrot",)),
    "jaybird": ("JayBird", ("jaybird",)),
    "urbanears": ("Urbanears", ("urbanears",)),
    "westone": ("Westone", ("威士顿", "westone")),
    "audeze": ("Audeze", ("奥蒂兹", "audeze")),
    "kef": ("KEF", ("kef",)),
    "ultrasone": ("Ultrasone", ("极致", "ultrasone")),
    "m audio": ("M-Audio", ("m-audio", "m audio")),
    "polk audio": ("Polk Audio", ("普乐之声", "polk audio")),
    "dell": ("Dell", ("戴尔", "dell")),
    "huawei": ("Huawei", ("华为", "huawei")),
    "xiaomi": ("Xiaomi", ("小米", "xiaomi")),
    "philips": ("Philips", ("飞利浦", "philips")),
    "asus": ("ASUS", ("华硕", "败家之眼", "asus")),
    "filco": ("Filco", ("斐尔可", "filco")),
    "keychron": ("Keychron", ("keychron",)),
}

BRAND_ALIAS_LOOKUP: dict[str, tuple[str, str]] = {}
for _canonical_key, (_display, _aliases) in CANONICAL_BRAND_ALIASES.items():
    BRAND_ALIAS_LOOKUP[_canonical_key] = (_canonical_key, _display)
    for _alias in _aliases:
        BRAND_ALIAS_LOOKUP[_alias.casefold()] = (_canonical_key, _display)
for _cn_alias, _repo_brand in REPO_BRAND_ALIASES.items():
    if _cn_alias.casefold() not in BRAND_ALIAS_LOOKUP:
        BRAND_ALIAS_LOOKUP[_cn_alias.casefold()] = (_repo_brand, _repo_brand.title())

CONNECTION_LABELS: dict[str, str] = {
    "wireless": "无线连接",
    "bluetooth": "蓝牙连接",
    "wired": "有线连接",
}

CONNECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "bluetooth": ("蓝牙", "bluetooth", "bt"),
    "wireless": ("无线", "wireless", "2.4g", "2.4ghz", "优联", "接收器", "rf", "cordless"),
    "wired": ("有线", "插线", "带线", "wired", "corded", "usb有线", "3.5mm", "aux"),
}

FEATURE_LABELS: dict[str, str] = {
    "gaming": "游戏/电竞场景",
    "office_ergonomic": "办公/人体工学设计",
    "portable": "便携/轻巧设计",
    "active_noise_cancelling": "主动降噪",
    "noise_cancelling": "降噪/隔音设计",
    "dj_studio": "DJ/监听/录音室用途",
    "waterproof": "防水/防汗/运动或可水洗",
    "mechanical": "机械轴体",
    "backlit": "背光/RGB灯效",
    "microphone": "带麦克风/语音通话",
    "in_ear": "入耳式/耳塞",
    "over_ear": "头戴包耳式",
    "on_ear": "压耳/贴耳式",
    "mac_compatible": "支持 Mac/Apple 设备",
}

FEATURE_QUERY_ALIASES: dict[str, tuple[str, ...]] = {
    "active_noise_cancelling": (
        "主动降噪",
        "主动消噪",
        "anc",
        "active_noise_cancelling",
        "active_noise_canceling",
        "active_noise_cancellation",
        "active noise cancelling",
        "active noise canceling",
        "active noise cancellation",
        "active-noise-cancelling",
        "active-noise-canceling",
        "active-noise-cancellation",
        "active noise cancel",
        "adaptive noise canceling",
        "adaptive noise cancelling",
        "acoustic noise cancelling",
        "acoustic noise canceling",
        "digital noise canceling",
        "digital noise cancelling",
    ),
    "noise_cancelling": (
        "降噪",
        "隔音",
        "消噪",
        "noise_cancelling",
        "noise_canceling",
        "noise_cancellation",
        "noise cancelling",
        "noise canceling",
        "noise cancellation",
        "noise-cancelling",
        "noise-canceling",
        "noise-cancellation",
        "noise cancel",
        "sound isolating",
        "sound-isolating",
        "sound_isolating",
        "sound isolation",
        "noise isolating",
        "noise-isolating",
        "noise_isolating",
        "noise isolation",
    ),
    "gaming": (
        "打游戏",
        "游戏",
        "电竞",
        "开黑",
        "吃鸡",
        "fps",
        "moba",
        "mmo",
        "网游",
        "主机游戏",
        "ps4",
        "xbox",
        "gaming",
    ),
    "office_ergonomic": (
        "办公",
        "打字",
        "码字",
        "写代码",
        "编程",
        "人体工学",
        "工学",
        "护腕",
        "手腕",
        "商务",
        "学习",
        "生产力",
        "ergonomic",
        "office",
    ),
    "portable": (
        "便携",
        "出差",
        "随身",
        "轻便",
        "轻巧",
        "小巧",
        "迷你",
        "折叠",
        "好带",
        "portable",
        "travel",
        "compact",
        "mini",
        "foldable",
    ),
    "dj_studio": (
        "dj",
        "监听",
        "录音",
        "混音",
        "编曲",
        "录音棚",
        "发烧",
        "hifi",
        "studio",
        "audiophile",
    ),
    "waterproof": (
        "防水",
        "防汗",
        "水洗",
        "可水洗",
        "运动",
        "跑步",
        "健身",
        "锻炼",
        "waterproof",
        "sweatproof",
        "washable",
        "sport",
    ),
    "mechanical": (
        "机械",
        "机械轴",
        "青轴",
        "红轴",
        "茶轴",
        "黑轴",
        "樱桃轴",
        "cherry mx",
        "mechanical",
    ),
    "backlit": ("背光", "发光", "rgb", "炫彩", "灯效", "灯光", "带灯", "backlit", "illuminated"),
    "microphone": (
        "带麦",
        "麦克风",
        "话筒",
        "语音",
        "开会",
        "通话",
        "网课",
        "连麦",
        "耳麦",
        "mic",
        "microphone",
        "headset",
    ),
    "in_ear": (
        "入耳",
        "入耳式",
        "耳塞",
        "豆豆耳机",
        "塞进耳朵",
        "塞在耳朵",
        "塞耳朵",
        "塞耳",
        "in-ear",
        "in ear",
        "in_ear",
        "earbud",
    ),
    "over_ear": (
        "头戴",
        "头戴式",
        "包耳",
        "大耳",
        "罩耳",
        "over-ear",
        "over ear",
        "over_ear",
        "over-the-ear",
    ),
    "on_ear": ("贴耳", "压耳", "压耳式", "on-ear", "on ear", "on_ear"),
    "mac_compatible": (
        "mac",
        "macbook",
        "苹果电脑",
        "os x",
        "ipad",
        "iphone",
        "ios",
        "mac_compatible",
    ),
}

# 经常被用户口语询问、但2016年历史目录中大量商品未记载的参数/特性。
SPEC_TRAIT_META: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "silent": (
        "静音/低噪音",
        "商品历史资料未记载按键或微动噪音表现，无法确认是否静音",
        ("静音", "安静", "不吵", "声音小", "轻音", "低噪", "无声", "silent", "quiet"),
    ),
    "high_dpi": (
        "高DPI",
        "商品历史资料未记载DPI数值或未达到高DPI标准，无法确认",
        ("高dpi", "高灵敏度", "高分辨率传感器", "万级dpi", "high dpi"),
    ),
    "dpi": (
        "DPI参数",
        "商品历史资料未记载DPI数值，无法确认",
        ("dpi", "cpi", "灵敏度数值"),
    ),
    "battery_life": (
        "长续航/续航时长",
        "商品历史资料未记载具体续航时长，无法确认",
        ("长续航", "续航", "待机", "电量", "充一次电", "省电", "battery life"),
    ),
    "polling_rate": (
        "高回报率",
        "商品历史资料未记载回报率/轮询率数值，无法确认",
        ("回报率", "轮询率", "1000hz", "4k回报", "8k回报", "polling rate"),
    ),
    "low_latency": (
        "超低延迟",
        "商品历史资料未记载具体无线/音频延迟毫秒数，无法确认",
        ("低延迟", "无延迟", "零延迟", "延迟低", "音画同步", "low latency"),
    ),
    "lightweight_spec": (
        "超轻量化/具体重量",
        "商品历史资料未记载具体克重数据，无法确认",
        ("超轻", "轻量化", "克重", "多少克", "重不重", "ultralight"),
    ),
    "hot_swap": (
        "轴体热插拔",
        "商品历史资料未记载是否支持热插拔，无法确认",
        ("热插拔", "换轴", "hot-swap", "hot swap", "hotswap"),
    ),
    "tri_mode": (
        "三模连接",
        "商品历史资料未记载三模连接，无法确认",
        ("三模", "tri-mode", "trimode"),
    ),
    "bluetooth_5": (
        "蓝牙5.x版本",
        "商品历史资料未记载蓝牙5.x版本，无法确认",
        ("蓝牙5", "蓝牙5.0", "蓝牙5.1", "蓝牙5.2", "蓝牙5.3", "蓝牙5.4", "bluetooth 5"),
    ),
    "wireless_charging": (
        "无线充电",
        "商品历史资料未记载是否支持无线充电，无法确认",
        ("无线充电", "wireless charging", "qi充电"),
    ),
}

# === 精准原文特征正则（严格核对 data/products.json，避免组合类目与误报） ===
_RE_BLUETOOTH = re.compile(r"\bbluetooth\b", re.I)
_RE_WIRELESS = re.compile(
    r"\bwireless\b|2\.4\s*ghz|\brf\b|radio\s+frequency|"
    r"nano\s+(?:usb\s+)?(?:receiver|transceiver)|unifying\s+(?:usb\s+)?receiver|"
    r"\bcordless\b|wireless\s+range|\bbluetooth\b|link-5\s+wireless",
    re.I,
)
_RE_WIRED_EXPLICIT = re.compile(
    r"dual\s+wired\s*/\s*wireless|\bwired\b|\bcorded\b|ps/2|3\.5\s*mm|"
    r"\baux(?:iliary)?\s+(?:input|cable|cord|jack|port)|"
    r"1/4[\"']?\s*(?:adapter|plug|jack)|detachable\s+(?:audio\s+)?(?:cable|cord)|"
    r"\b\d+(?:\.\d+)?(?:'|′|\s*(?:ft|foot|feet|m))\s+(?:[\w-]+\s+){0,3}(?:cord|cable)\b|"
    r"\b(?:braided|tangle[- ]resistant|flat|retractable|coiled|audio|woven)\s+(?:cord|cable)\b",
    re.I,
)
_RE_WIRED_EXCLUDE = re.compile(
    r"charging\s+(?:cable|cord)|charge\s+(?:cable|cord)|usb[\s-]charging|"
    r"usb[\s-]rechargeable|\bcordless\b|cable[- ]free|without\s+(?:cords?|cables?)",
    re.I,
)
_RE_USB_PLAIN = re.compile(r"\busb\b", re.I)
_RE_USB_NON_WIRED = re.compile(
    r"wireless|nano|receiver|transceiver|dongle|charging|rechargeable|"
    r"pass-?through|hub|power|micro\s+usb|mini\s+usb",
    re.I,
)

_RE_MIC_ONLY_NC = re.compile(
    r"noise[\s-]cancel(?:l)?(?:ing|ation)\s+(?:boom\s+)?micro?phone|"
    r"noise[\s-]cancel(?:l)?(?:ing|ation)\s+mic\b|"
    r"\bmicrophone\b[^;,.]*noise[\s-]cancel|"
    r"noise[\s-]diffusing[^;,.]*micro?phone",
    re.I,
)
_RE_PASSIVE_NC = re.compile(r"\bpassive\b", re.I)
_RE_ACTIVE_NC = re.compile(
    r"(?:active|adaptive|acoustic|digital)[\s-]+noise[\s-]+cancel(?:l)?(?:ing|ation)|"
    r"\(\s*anc\s*\)|"
    r"\bnoise[\s-]+cancel(?:l)?(?:ing|ation)\s+(?:engine|circuitry|technology|modes?|design)\b",
    re.I,
)
_RE_GENERAL_NC = re.compile(
    r"(?:passive\s+)?noise[\s-]+cancel(?:l)?(?:ing|ation)|"
    r"sound[\s-]+isolat(?:ing|ion)|noise[\s-]+isolat(?:ing|ion)",
    re.I,
)

_FEATURE_PATTERNS: dict[str, re.Pattern[str]] = {
    "gaming": re.compile(
        r"\bgaming\b|\bgamer(?:s)?\b|\besports?\b|\bmmo\b|\bmoba\b|\bfps\b|"
        r"anti-?ghost(?:ing)?|n-key\s+rollover|\bxbox\b|\bplaystation\b|\bps4\b|\bps3\b|\bwii\s*u\b",
        re.I,
    ),
    "office_ergonomic": re.compile(
        r"\bergonomic(?:s|ally)?\b|\boffice\b|\bbusiness\b|\bproductivity\b|"
        r"\bcontoured\b|\bsculpted\b|wrist\s+rest|palm\s+rest|"
        r"\bvertical\b.*design|\btrackball\b|\bambidextrous\b|"
        r"multi-?device|easy-?switch|works\s+on\s+glass|tilt\s+wheel|"
        r"side-to-side\s+scrolling|natural\s+look\s+and\s+feel",
        re.I,
    ),
    "portable": re.compile(
        r"\bportable\b|\btravel\b|\bcompact\b|\bmini\b|\bultra-?thin\b|\bultra-?mini\b|"
        r"\bpocket\b|\bfoldable\b|\bfolding\b|\bfold-?flat\b|"
        r"carrying\s+(?:case|pouch|bag)|travel\s+(?:case|pouch|bag)|\blightweight\b",
        re.I,
    ),
    "dj_studio": re.compile(
        r"\bdj\b|\bstudio\b|\bmastering\b|\baudiophile\b|\bmixing\b|"
        r"monitor\s+headphones|earbud\s+monitor|studio\s+monitor",
        re.I,
    ),
    "waterproof": re.compile(
        r"\bwaterproof\b|water[\s-]resistant|sweat[\s-](?:resistant|proof)|"
        r"washable|dishwasher[\s-]safe|splash[\s-]resistant|\bipx\d\b|"
        r"\bsport(?:s)?\b|\bworkout\b|\brunning\b|\bexercise\b|\bfitness\b|moisture[\s-]wicking",
        re.I,
    ),
    "mechanical": re.compile(
        r"\bmechanical\b|cherry\s+mx|\bkailh\b|"
        r"razer\s+(?:green|orange|yellow)\s+(?:mechanical\s+)?switch|"
        r"romer-g|tactile\s+key\s+switch",
        re.I,
    ),
    "backlit": re.compile(
        r"\bbacklit\b|\bbacklight(?:ing)?\b|\billuminat(?:ed|ion)\b|"
        r"\brgb\b|\bchroma\b|color\s+lighting|led\s+(?:back)?light(?:ing|s)?",
        re.I,
    ),
    "microphone": re.compile(
        r"\bmicrophone\b|\bmic\b|in-line\s+(?:\d-button\s+)?(?:remote\s+and\s+)?mic|"
        r"boom\s+mic|hands[\s-]free|\bheadset\b|voice\s+chat|call\s+control",
        re.I,
    ),
    "mac_compatible": re.compile(
        r"\bmac\b|\bos\s*x\b|\bapple\b|\bios\b|\biphone\b|\bipad\b",
        re.I,
    ),
}

_SOURCE_CATEGORY_FEATURE_MAP: dict[str, tuple[str, ...]] = {
    "Gaming Mice": ("gaming",),
    "Gaming Keyboards": ("gaming",),
    "Gaming Headsets": ("gaming", "microphone"),
    "Xbox One Headsets": ("gaming", "microphone"),
    "PS4 Headsets": ("gaming", "microphone"),
    "Ergonomic Mice": ("office_ergonomic",),
    "Studio Headphones": ("dj_studio",),
    "Computer Headsets": ("microphone",),
    "Headsets & Microphones": ("microphone",),
}

# Spec-level patterns strictly run on description + evidence_groups (NEVER on color names in name)
_SPEC_PATTERNS: dict[str, re.Pattern[str]] = {
    "silent": re.compile(
        r"\bsilent\b|noise[\s-]reduced|whisper[\s-]quiet|"
        r"\bquiet\s+(?:key|click|typing|operation|switch|button|touch)|\bnoiseless\b",
        re.I,
    ),
    "dpi": re.compile(r"\b\d[\d,]*\s*(?:dpi|cpi)\b|\bdpi\b", re.I),
    "polling_rate": re.compile(
        r"polling\s+rate|report\s+rate|1000\s*hz|1\s*ms\s+response\s+rate",
        re.I,
    ),
    "battery_life": re.compile(
        r"battery\s+life|"
        r"\b\d+(?:\.\d+)?\s*(?:hours?|hrs?|months?|years?)\s+(?:of\s+)?"
        r"(?:battery|play(?:back|time)?|talk|listening|standby|continuous\s+use|use)\b|"
        r"(?:play(?:back|time)?|talk\s+time|standby\s+time)\s*(?:of\s+)?(?:up\s+to\s+)?\d+|"
        r"\bup\s+to\s+\d+(?:\.\d+)?\s*(?:hours?|hrs?|months?|years?)\b"
        r"(?:\s+(?:of\s+)?(?:battery|play(?:back|time)?|talk|listening|standby|use))?",
        re.I,
    ),
    "low_latency": re.compile(r"1\s*ms\s+response|low[\s-]latency|\baptx\b", re.I),
    "lightweight_spec": re.compile(
        r"\b\d+(?:\.\d+)?\s*(?:grams?|ounces?|oz)\b|\bultra-?light(?:weight)?\b",
        re.I,
    ),
    "hot_swap": re.compile(r"hot[\s-]?swap", re.I),
    "tri_mode": re.compile(r"(?:tri[\s-]?mode|3[\s-]?mode)\s+(?:connect|wireless|bluetooth)", re.I),
    "bluetooth_5": re.compile(r"bluetooth\s+5(?:\.\d)?", re.I),
    "wireless_charging": re.compile(r"wireless\s+charg(?:ing|er)|\bqi\s+charg", re.I),
}
_RE_DPI_VALUE = re.compile(r"\b(\d[\d,]*)\s*(?:dpi|cpi)\b", re.I)

# 口语化预算正则（兼容中英文相邻字符，不依赖 \b 在中文字符间的失效行为）
_USD_UNIT = r"(?:美元|美金|刀|usd(?![a-z]))"
_RE_USD_RANGE = re.compile(
    rf"(?:\$|usd\s*)?(\d+(?:\.\d+)?)\s*(?:-|~|到|至|to)\s*"
    rf"(?:\$|usd\s*)?(\d+(?:\.\d+)?)\s*{_USD_UNIT}|"
    r"\$\s*(\d+(?:\.\d+)?)\s*(?:-|~|到|至|to)\s*\$?\s*(\d+(?:\.\d+)?)",
    re.I,
)
_RE_USD_MAX = re.compile(
    rf"(?:不超过|最多|低于|小于|under|below|max(?:imum)?|<=)\s*"
    rf"(?:\$\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*{_USD_UNIT})|"
    rf"(?:\$\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*{_USD_UNIT})"
    r"\s*(?:以内|以下|封顶|左右以内|预算)?",
    re.I,
)
_RE_USD_MIN = re.compile(
    rf"(?:至少|(?<!不)(?:高于|大于|超过)|over|above|>=)\s*"
    rf"(?:\$\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*{_USD_UNIT})|"
    rf"(?:\$\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*{_USD_UNIT})\s*(?:以上|起)",
    re.I,
)
_RE_USD_APPROX = re.compile(
    rf"(?:\$\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*{_USD_UNIT})\s*(?:左右|上下)",
    re.I,
)

_RE_CNY_RANGE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:-|~|到|至)\s*(\d+(?:\.\d+)?)\s*(?:块钱|块|元|人民币|rmb|cny)(?!\s*(?:美元|美金|刀|usd))|"
    r"预算\s*(\d+(?:\.\d+)?)\s*(?:-|~|到|至)\s*(\d+(?:\.\d+)?)(?!\s*(?:美元|美金|刀|usd|dpi|hz|mm|ghz))",
    re.I,
)
_RE_CNY_APPROX = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:块钱|块|元|人民币|rmb|cny)\s*(?:左右|上下)|"
    r"(?:大概|差不多|约)\s*(\d+(?:\.\d+)?)\s*(?:块钱|块|元|人民币|rmb|cny)(?:\s*(?:左右|上下))?|"
    r"预算\s*(?:大概|差不多)?\s*(\d+(?:\.\d+)?)\s*(?:块钱|块|元)?\s*(?:左右|上下)",
    re.I,
)
_RE_CNY_MIN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:块钱|块|元|人民币|rmb|cny)\s*(?:以上|起)|"
    r"(?:至少|(?<!不)(?:高于|大于|超过))\s*(\d+(?:\.\d+)?)\s*(?:块钱|块|元|人民币|rmb|cny)",
    re.I,
)
_RE_CNY_MAX = re.compile(
    r"(?:不超过|不超|别超过|别超|不要超过|最多|低于|小于|<=)\s*(\d+(?:\.\d+)?)\s*"
    r"(?:块钱|块|元|人民币|rmb|cny)?"
    r"(?!\s*(?:美元|美金|刀|usd|dpi|hz|mm|ghz|键|小时|天|日|月|年|周|米|英尺|克|g|ms|款|个|只|台|把|副|对))|"
    r"(\d+(?:\.\d+)?)\s*(?:块钱|块|元|人民币|rmb|cny)\s*(?:以内|以下|内|封顶|打住|左右以内)?|"
    r"预算\s*(\d+(?:\.\d+)?)\s*(?:以内|以下|内|封顶|打住)?(?!\s*(?:美元|美金|刀|usd|dpi|hz|mm|ghz))|"
    r"(\d+(?:\.\d+)?)\s*(?:以内|以下|内|封顶|打住)"
    r"(?!\s*(?:美元|美金|刀|usd|dpi|hz|mm|ghz|克|g|ms|小时|天|日|月|年|周|米|英尺|款|个|只|台|把|副|对))",
    re.I,
)

# 口语化"靠耳塞堵住声音/靠物理隔音"类被动隔音否定短语，须在佩戴方式（in_ear）提取前先识别并掩码。
_PASSIVE_EARPLUG_BLOCK_PHRASE = (
    r"(?:(?:光|只|仅|纯|单纯|单单|只是|仅仅)?(?:靠|用|凭)"
    r"(?:(?:入耳式?)?耳塞|塞(?:进)?耳朵|物理|被动)?(?:物理|被动)?"
    r"(?:堵住?|闷住?|隔绝|挡住?|隔音|降噪)"
    r"(?:声音|噪音|噪声|外界声音|环境音)?|"
    r"(?:光|只|仅|纯|单纯)塞(?:进)?耳朵(?:堵住?|隔音)?(?:声音|噪音)?|"
    r"(?:被动(?:降噪|隔音|消噪)|(?:物理|单纯|纯|普通|仅|光|只)隔音)(?:的?(?:耳塞|耳机))?)"
)

_RE_EXCLUDE_PASSIVE_NC = re.compile(
    r"(?:不要|别推荐|别给我推荐|别给我推|别推|不推荐|不想买|不想要|不用|不接受|"
    r"排除|避开|去掉|剔除|拒绝|非|不是)"
    r"(?:那种|这种)?(?:只(?:有|是)?|仅(?:有|是)?|光(?:有|是)?|纯|单纯)?"
    rf"(?:{_PASSIVE_EARPLUG_BLOCK_PHRASE}"
    r"|passive[\s_-]*noise[\s_-]*cancel(?:l)?(?:ing|ation)|passive[\s_-]*isolat(?:ing|ion)"
    r"|sound[\s_-]*isolat(?:ing|ion))的?|"
    rf"(?:只(?:有|是)?|仅(?:有|是)?|光(?:有|是)?)?{_PASSIVE_EARPLUG_BLOCK_PHRASE}"
    r"(?:的)?(?:那种)?(?:不要|别推荐|别推|不行|排除|不算数?|不考虑|不接受|别算)|"
    r"(?:没有|无|非|不带|不支持)主动(?:降噪|消噪)的?"
    r"(?:不要|别推荐|别推|不行|排除|不算数?|不考虑|不接受|别算)|"
    r"(?<![a-z0-9])(?:no|not|without|exclude|excluding|avoid)\s+(?:only\s+)?"
    r"(?:passive[\s_-]*(?:noise[\s_-]*cancel(?:l)?(?:ing|ation)|isolat(?:ing|ion))"
    r"|sound[\s_-]*isolat(?:ing|ion))(?![a-z0-9])",
    re.I,
)

_RE_MANDATORY_ACTIVE_NC = re.compile(
    r"(?:(?<!不)(?:必须|一定|非得|务必)|(?<!记)(?<!觉)(?<!不)得)(?:要|有|带|支持|具备|是)?(?:真正?的?)?"
    r"(?:主动降噪|主动消噪|(?<![a-z0-9])anc(?![a-z0-9]))|"
    r"(?:要|想买|买|选|挑)?(?:真正?的)(?:主动降噪|主动消噪|(?<![a-z0-9])anc(?![a-z0-9]))|"
    r"(?<![不非没无])真(?:主动降噪|主动消噪)|"
    r"(?:主动降噪|主动消噪|(?<![a-z0-9])anc(?![a-z0-9]))(?:是)?(?:必须|刚需|底线|不能少|必不可少)",
    re.I,
)

# 仅描述使用场景或戴法/连接不限的口语词（避免误转为 portable/office_ergonomic 或未记载特性）。
_SOFT_SCENE_CONTEXT_RE = re.compile(
    r"^(?:日常)?(?:(?:坐|乘|搭|挤)?(?:地铁|公交|高铁|火车|通勤)|"
    r"通勤(?:地铁|听歌|使用|用)?|地铁(?:通勤|使用|用)?|"
    r"上下班(?:挤地铁|地铁|通勤|路上|使用|用)?|"
    r"上班(?:挤地铁|地铁|通勤|路上|听歌|使用|用)?|"
    r"日常(?:听歌|使用|用)?|听歌(?:通勤)?|"
    r"(?:佩戴方式|佩戴|戴法|连接方式)(?:都)?(?:不限|不限定|无所谓|不挑|都行|都可以)|"
    r"(?:不限|不限定)(?:佩戴方式|佩戴|戴法|连接方式)|"
    r"commut(?:e|ing)|subway|metro)(?:使用|用|场景|环境)?$",
    re.I,
)
_COMMUTE_SCENE_RE = re.compile(
    r"通勤|地铁|坐车|上下班|上班(?:地铁|通勤|路上|挤地铁|坐车|听歌)|公交|高铁|"
    r"(?<![a-z0-9])(?:commut(?:e|ing)|subway|metro)(?![a-z0-9])",
    re.I,
)
_OPEN_PREF_RE = re.compile(
    r"(?:别的|其他|其它|其余|佩戴方式|佩戴|戴法|形态|款式|外观)(?:都)?(?:无所谓|不挑|都可以|都行|随意|随便|不限|不限定|没啥要求|没要求|无要求)|"
    r"(?:不限|不限定|无所谓|不挑)(?:佩戴方式|佩戴|戴法|形态|款式)|"
    r"入耳(?:式)?(?:和|或|或者|还是|与|跟|/|、|,|，)?头戴(?:式)?都(?:行|可以|能接受|无所谓)|"
    r"头戴(?:式)?(?:和|或|或者|还是|与|跟|/|、|,|，)?入耳(?:式)?都(?:行|可以|能接受|无所谓)",
    re.I,
)
_WEAR_STYLE_FEATURES: tuple[str, ...] = ("in_ear", "over_ear", "on_ear")

_RE_NEGATED_ACTIVE_NC = re.compile(
    r"(?:不要|别推荐|别给我推荐|不需要|不想买|排除|非|不是|没有|无|"
    r"不一定(?:非)?要|不必(?:非)?要|不必须|不用(?:非要|非得|一定)?)"
    r"(?:带|支持|具备|是)?(?:真正?的?)?(?:主动降噪|主动消噪|anc|active[\s_-]*noise[\s_-]*cancel)|"
    r"(?<![a-z0-9])(?:no|not|without|exclude|avoid)\s+"
    r"(?:anc|active[\s_-]*noise[\s_-]*cancel(?:l)?(?:ing|ation))(?![a-z0-9])",
    re.I,
)

_CN_NUM_DIGITS: dict[str, int] = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_NUM_UNITS: dict[str, int] = {"十": 10, "百": 100, "千": 1000, "万": 10000}
_RE_K_BUDGET_NUM = re.compile(
    r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*k"
    r"(?=\s*(?:块钱|块|元|人民币|rmb|cny|以内|以下|内|以上|起|左右|上下|封顶|打住))",
    re.I,
)
_RE_CN_BUDGET_SHORTHAND = re.compile(
    r"(?<![零〇一二两三四五六七八九十百千万\d])(千|百)(?=\s*元\s*(?:以内|以下|内|左右|上下|封顶|打住))"
)
_RE_CN_BUDGET_NUM = re.compile(
    r"([零〇一二两三四五六七八九十百千万]+)"
    r"(?=(?:\s*(?:块钱|块|元|人民币|rmb|cny|美元|美金|刀|usd|以内|以下|内|以上|起|左右|上下|封顶|打住))"
    r"|(?:\s*(?:到|至|-|~)\s*[零〇一二两三四五六七八九十百千万\d]+\s*"
    r"(?:块钱|块|元|人民币|rmb|cny|美元|美金|刀|usd|以内|以下|内)))",
    re.I,
)
_RE_CN_BUDGET_PREFIX_NUM = re.compile(
    r"((?:预算|不超过|不超|别超过|别超|不要超过|最多|低于|小于|<=)\s*)"
    r"([零〇一二两三四五六七八九十百千万]+)"
    r"(?!\s*(?:美元|美金|刀|usd|dpi|hz|mm|ghz|键|小时|天|日|月|年|周|米|英尺|克|g|ms|款|个|只|台|把|副|对))",
    re.I,
)


def _parse_chinese_int(token: str) -> int | None:
    """将常见口语中文整数（如一千、五百、两百五、一千五百）转为阿拉伯整数；模糊区间如三四百返回None。"""
    if not any(ch in _CN_NUM_UNITS for ch in token):
        return None
    total = 0
    current: int | None = None
    last_unit: int | None = None
    for ch in token:
        if ch in _CN_NUM_DIGITS:
            digit = _CN_NUM_DIGITS[ch]
            if digit == 0:
                if current is not None:
                    return None
                last_unit = None
                continue
            if current is not None:
                return None
            current = digit
        elif ch in _CN_NUM_UNITS:
            unit = _CN_NUM_UNITS[ch]
            if current is None:
                if unit == 10 and total == 0:
                    current = 1
                else:
                    return None
            total += current * unit
            current = None
            last_unit = unit
        else:
            return None
    if current is not None:
        if (
            last_unit in (100, 1000, 10000)
            and len(token) >= 2
            and token[-2] in _CN_NUM_UNITS
        ):
            total += current * (last_unit // 10)
        else:
            total += current
    return total if total > 0 else None


def _normalize_chinese_budget_numbers(text: str) -> str:
    """仅将紧邻预算/币种词的明确中文数字（如“一千块打住”“别超一千”“千元内”）归一化为阿拉伯数字。"""

    def replace_k_budget(match: re.Match[str]) -> str:
        val = float(match.group(1)) * 1000
        return str(int(val)) if val.is_integer() else f"{val:g}"

    def replace_shorthand(match: re.Match[str]) -> str:
        return "1000" if match.group(1) == "千" else "100"

    def replace_num(match: re.Match[str]) -> str:
        val = _parse_chinese_int(match.group(1))
        return str(val) if val is not None else match.group(0)

    def replace_prefixed(match: re.Match[str]) -> str:
        val = _parse_chinese_int(match.group(2))
        return f"{match.group(1)}{val}" if val is not None else match.group(0)

    normalized = _RE_K_BUDGET_NUM.sub(replace_k_budget, text)
    normalized = _RE_CN_BUDGET_SHORTHAND.sub(replace_shorthand, normalized)
    normalized = _RE_CN_BUDGET_NUM.sub(replace_num, normalized)
    return _RE_CN_BUDGET_PREFIX_NUM.sub(replace_prefixed, normalized)


def query_excludes_non_anc(text: str | None) -> bool:
    """判断用户原话是否明确拒绝非主动降噪/仅被动隔音，或将主动降噪列为必须硬要求。"""
    if not text or not text.strip():
        return False
    lowered = text.casefold()
    if _RE_EXCLUDE_PASSIVE_NC.search(lowered):
        return True
    cleaned = _RE_NEGATED_ACTIVE_NC.sub(" ", lowered)
    return bool(_RE_MANDATORY_ACTIVE_NC.search(cleaned))


def query_requires_active_noise_cancelling(text: str | None) -> bool:
    """判断用户原话是否明确要求主动降噪/ANC或明确排除仅被动隔音（单一真源，供引擎与卡片校验共享）。"""
    if not text or not text.strip():
        return False
    lowered = text.casefold()
    if _RE_EXCLUDE_PASSIVE_NC.search(lowered):
        return True
    cleaned = _RE_NEGATED_ACTIVE_NC.sub(" ", lowered)
    return any(
        _contains_term(cleaned, alias)
        for alias in FEATURE_QUERY_ALIASES["active_noise_cancelling"]
    )

_RE_COMPARE_INTENT = re.compile(
    r"对比|比较|区别|差异|哪个好|哪款好|哪个合适|哪款合适|哪个更适合|\bvs\b|versus",
    re.I,
)


def canonicalize_brand_key(raw: str) -> str:
    """去除商标符号、重音和标点，统一为规范化品牌比较键。"""
    cleaned = unicodedata.normalize("NFKD", raw)
    cleaned = "".join(ch for ch in cleaned if not unicodedata.combining(ch))
    cleaned = cleaned.replace("®", " ").replace("™", " ").replace("©", " ")
    tokens = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", cleaned.casefold())
    return " ".join(tokens)


def resolve_brand_alias(
    raw: str, known_brands: Mapping[str, str] | None = None
) -> tuple[str, str]:
    """将用户输入或目录中的品牌名映射到 (canonical_key, display_name)。"""
    stripped = raw.strip()
    lowered = stripped.casefold()
    if lowered in BRAND_ALIAS_LOOKUP:
        return BRAND_ALIAS_LOOKUP[lowered]
    key = canonicalize_brand_key(stripped)
    if key in BRAND_ALIAS_LOOKUP:
        return BRAND_ALIAS_LOOKUP[key]
    if known_brands and key in known_brands:
        return key, known_brands[key]
    return key, stripped


_RE_DESC_CLAUSE = re.compile(r"(?:&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);|[^;\r\n])+")


def _extract_clauses(description: str) -> tuple[str, ...]:
    """将商品原文描述拆分为保留完整 HTML 实体和原文子串的子句列表。"""
    clauses: list[str] = []
    seen: set[str] = set()
    for match in _RE_DESC_CLAUSE.finditer(description):
        piece = match.group(0).strip()
        if piece and piece not in seen:
            seen.add(piece)
            clauses.append(piece)
    return tuple(clauses)


def _extract_name_segments(name: str) -> tuple[str, ...]:
    segments: list[str] = []
    seen: set[str] = set()
    for part in re.split(r"\s+-\s+|:\s+", name):
        piece = part.strip()
        if piece and piece not in seen:
            seen.add(piece)
            segments.append(piece)
    return tuple(segments) or ((name.strip(),) if name.strip() else ())


def _append_unique(target: list[str], value: str) -> None:
    if value and value not in target:
        target.append(value)


def _contains_term(text_lower: str, term: str) -> bool:
    """区分中文子串与英文词边界，避免短英文词在单词内部误命中。"""
    term_lower = term.casefold()
    if re.search(r"[\u4e00-\u9fff]", term_lower):
        return term_lower in text_lower
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(term_lower)}(?![a-z0-9])", text_lower))


@dataclass(frozen=True)
class IndexedProduct:
    """单款商品的确定性结构化特征索引，所有特征均附带可核验原文片段。"""

    product: StoredProduct
    brand_key: str
    brand_display: str
    historical_price_usd: float | None
    connection_types: frozenset[str]
    features: frozenset[str]
    spec_traits: frozenset[str]
    dpi_max: int | None
    trait_evidence: dict[str, tuple[str, ...]]
    description_clauses: tuple[str, ...]
    evidence_items: tuple[str, ...]
    searchable_tokens: frozenset[str]
    evidence_richness: int
    form_factor: HeadphoneFormFactor | None = None
    form_factor_display: str | None = None


@dataclass(frozen=True)
class ParsedPresalesConstraints:
    """合并结构化入参与口语化 query_text 后的标准化售前需求约束。"""

    category: CategoryLiteral | None = None
    unsupported_category: str | None = None
    brand_key: str | None = None
    brand_display: str | None = None
    excluded_brand_keys: tuple[str, ...] = ()
    excluded_brand_displays: tuple[str, ...] = ()
    connections: tuple[str, ...] = ()
    excluded_connections: tuple[str, ...] = ()
    features: tuple[str, ...] = ()
    excluded_features: tuple[str, ...] = ()
    exclude_non_anc: bool = False
    open_preference: bool = False
    spec_traits: tuple[str, ...] = ()
    raw_unmatched_use_cases: tuple[str, ...] = ()
    min_budget_usd: float | None = None
    max_budget_usd: float | None = None
    used_cny_conversion: bool = False
    budget_note: str | None = None
    compare_models: tuple[str, ...] = ()
    model_hint: str | None = None
    original_query_text: str | None = None
    applied_constraints_dict: dict[str, Any] = field(default_factory=dict)

    @property
    def has_verifiable_preferences(self) -> bool:
        return bool(
            self.brand_key
            or self.excluded_brand_keys
            or self.connections
            or self.excluded_connections
            or self.features
            or self.excluded_features
            or self.min_budget_usd is not None
            or self.max_budget_usd is not None
            or self.model_hint
        )

    @property
    def has_any_preference(self) -> bool:
        return bool(
            self.has_verifiable_preferences
            or self.spec_traits
            or self.raw_unmatched_use_cases
        )


def _index_product(product: StoredProduct) -> IndexedProduct:
    """严格基于商品原文 description、evidence_groups、name 与非歧义叶类目抽取特征与证据。"""
    brand_key, brand_display = resolve_brand_alias(product.brand)
    clauses = _extract_clauses(product.description)
    evidence_items_list: list[str] = []
    for group in product.evidence_groups.values():
        for snippet in group.evidence:
            cleaned = snippet.strip()
            if cleaned and cleaned not in evidence_items_list:
                evidence_items_list.append(cleaned)
    evidence_items = tuple(evidence_items_list)
    name_segments = _extract_name_segments(product.name)
    # 优先顺序：description 完整子句 -> 补充 evidence_groups 原文片段 -> name 片段
    primary_sources: list[tuple[str, str]] = [(clause, html.unescape(clause)) for clause in clauses]
    clause_norms = {c.rstrip(";").casefold() for c in clauses}
    for item in evidence_items:
        if item.rstrip(";").casefold() not in clause_norms:
            primary_sources.append((item, html.unescape(item)))
    name_sources: list[tuple[str, str]] = [(seg, html.unescape(seg)) for seg in name_segments]

    trait_evidence_mut: dict[str, list[str]] = {}

    def record_evidence(trait: str, quote: str) -> None:
        bucket = trait_evidence_mut.setdefault(trait, [])
        _append_unique(bucket, quote)

    connections: set[str] = set()
    # 1. 蓝牙（优先 evidence_groups/description，仅在原文缺失时回退商品名；绝不误信组合大类）
    bt_primary = False
    for raw, unescaped in primary_sources:
        if _RE_BLUETOOTH.search(unescaped):
            connections.add("bluetooth")
            record_evidence("bluetooth", raw)
            bt_primary = True
    if not bt_primary:
        for raw, unescaped in name_sources:
            if _RE_BLUETOOTH.search(unescaped):
                connections.add("bluetooth")
                record_evidence("bluetooth", raw)
                break

    # 2. 无线（优先 evidence_groups/description，仅在原文缺失时回退商品名；避免误分类 KB-P-0042）
    wl_primary = False
    for raw, unescaped in primary_sources:
        if _RE_WIRELESS.search(unescaped):
            connections.add("wireless")
            record_evidence("wireless", raw)
            wl_primary = True
    if not wl_primary:
        for raw, unescaped in name_sources:
            if _RE_WIRELESS.search(unescaped):
                connections.add("wireless")
                record_evidence("wireless", raw)
                break
    if "bluetooth" in connections and "wireless" not in connections:
        connections.add("wireless")
        for quote in trait_evidence_mut.get("bluetooth", ()):
            record_evidence("wireless", quote)

    # 3. 有线（优先识别明确有线/3.5mm/线缆描述，排除充电线与无线接收器）
    wired_primary = False
    for raw, unescaped in primary_sources:
        if _RE_WIRED_EXCLUDE.search(unescaped):
            continue
        if _RE_WIRED_EXPLICIT.search(unescaped):
            connections.add("wired")
            record_evidence("wired", raw)
            wired_primary = True
    if not wired_primary:
        for raw, unescaped in name_sources:
            if _RE_WIRED_EXCLUDE.search(unescaped):
                continue
            if _RE_WIRED_EXPLICIT.search(unescaped):
                connections.add("wired")
                record_evidence("wired", raw)
                break

    # 仅在商品无无线/蓝牙证据时，才将纯 USB 接口视为有线（避免把无线 USB 接收器误标为有线）
    if "wireless" not in connections and "bluetooth" not in connections:
        for raw, unescaped in primary_sources:
            if _RE_USB_PLAIN.search(unescaped) and not _RE_USB_NON_WIRED.search(unescaped):
                connections.add("wired")
                record_evidence("wired", raw)
        if "wired" not in connections:
            for sc in product.source_categories:
                if sc in {"Wired & USB Mice", "Wired & USB Keyboards"}:
                    connections.add("wired")
                    record_evidence("wired", sc)

    # 4. 场景与特性特征抽取
    features: set[str] = set()

    # 4a. 降噪/隔音（优先原文/描述，严格排除仅限麦克风降噪与被动降噪误标为主动降噪）
    nc_primary = False
    for raw, unescaped in primary_sources:
        if _RE_MIC_ONLY_NC.search(unescaped):
            continue
        if not _RE_PASSIVE_NC.search(unescaped) and _RE_ACTIVE_NC.search(unescaped):
            features.add("active_noise_cancelling")
            features.add("noise_cancelling")
            record_evidence("active_noise_cancelling", raw)
            record_evidence("noise_cancelling", raw)
            nc_primary = True
        elif _RE_GENERAL_NC.search(unescaped):
            features.add("noise_cancelling")
            record_evidence("noise_cancelling", raw)
            nc_primary = True
    if not nc_primary:
        for raw, unescaped in name_sources:
            if _RE_MIC_ONLY_NC.search(unescaped):
                continue
            if not _RE_PASSIVE_NC.search(unescaped) and _RE_ACTIVE_NC.search(unescaped):
                features.add("active_noise_cancelling")
                features.add("noise_cancelling")
                record_evidence("active_noise_cancelling", raw)
                record_evidence("noise_cancelling", raw)
                break
            if _RE_GENERAL_NC.search(unescaped):
                features.add("noise_cancelling")
                record_evidence("noise_cancelling", raw)
                break

    # 4b. 其他核心特征（先查原文与描述，再查名称，最后查非歧义叶类目）
    for feat, pattern in _FEATURE_PATTERNS.items():
        if feat == "dj_studio" and product.category != "headphones":
            continue
        matched_in_primary = False
        for raw, unescaped in primary_sources:
            if pattern.search(unescaped):
                features.add(feat)
                record_evidence(feat, raw)
                matched_in_primary = True
        if not matched_in_primary:
            for raw, unescaped in name_sources:
                if pattern.search(unescaped):
                    features.add(feat)
                    record_evidence(feat, raw)
                    break
        if feat not in features:
            for sc in product.source_categories:
                if feat in _SOURCE_CATEGORY_FEATURE_MAP.get(sc, ()):
                    features.add(feat)
                    record_evidence(feat, sc)

    # 4c. 耳机佩戴方式由 resolve_headphone_form_factor 互斥判定，防入耳误标头戴或控件误标压耳
    form_factor, form_factor_display, form_factor_evidence = resolve_headphone_form_factor(product)
    if form_factor in {"in_ear", "earbud"}:
        features.add("in_ear")
        for quote in form_factor_evidence:
            record_evidence("in_ear", quote)
    elif form_factor == "over_ear":
        features.add("over_ear")
        for quote in form_factor_evidence:
            record_evidence("over_ear", quote)
    elif form_factor == "on_ear":
        features.add("on_ear")
        for quote in form_factor_evidence:
            record_evidence("on_ear", quote)

    # 5. 高风险未记载参数核验（严格只看 evidence_groups 和 description，绝不看商品名颜色词）
    spec_traits: set[str] = set()
    dpi_values: list[int] = []
    for raw, unescaped in primary_sources:
        for trait, pattern in _SPEC_PATTERNS.items():
            if pattern.search(unescaped):
                spec_traits.add(trait)
                record_evidence(trait, raw)
        for num_str in _RE_DPI_VALUE.findall(unescaped):
            dpi_values.append(int(num_str.replace(",", "")))
    dpi_max = max(dpi_values) if dpi_values else None
    if dpi_max is not None and dpi_max >= 3000:
        spec_traits.add("high_dpi")
        for quote in trait_evidence_mut.get("dpi", ()):
            record_evidence("high_dpi", quote)

    searchable = normalize(
        " ".join([product.id, product.brand, brand_key, product.name, product.model])
    )
    richness = sum(1 for grp in product.evidence_groups.values() if grp.evidence)
    price_usd = product.historical_price.amount if product.historical_price else None

    return IndexedProduct(
        product=product,
        brand_key=brand_key,
        brand_display=product.brand,
        historical_price_usd=price_usd,
        connection_types=frozenset(connections),
        features=frozenset(features),
        spec_traits=frozenset(spec_traits),
        dpi_max=dpi_max,
        trait_evidence={k: tuple(v[:4]) for k, v in trait_evidence_mut.items()},
        description_clauses=clauses,
        evidence_items=evidence_items,
        searchable_tokens=frozenset(searchable.split()),
        evidence_richness=richness,
        form_factor=form_factor,
        form_factor_display=form_factor_display,
    )


def _parse_category(
    explicit_category: str | None, query_text: str | None
) -> tuple[CategoryLiteral | None, str | None]:
    """解析目标品类，区分三大受支持品类与明确不受支持的目录外品类。"""
    if explicit_category:
        lowered = explicit_category.casefold()
        for alias, cat in sorted(CATEGORY_ALIASES.items(), key=lambda kv: -len(kv[0])):
            if _contains_term(lowered, alias):
                return cat, None
        return None, explicit_category.strip()

    if query_text:
        lowered = query_text.casefold()
        for alias, cat in sorted(CATEGORY_ALIASES.items(), key=lambda kv: -len(kv[0])):
            if _contains_term(lowered, alias):
                return cat, None
        for unsupported in UNSUPPORTED_CATEGORY_TERMS:
            if _contains_term(lowered, unsupported):
                return None, unsupported
        if any(
            _contains_term(lowered, cue)
            for cue in (
                "入耳式",
                "入耳",
                "头戴式",
                "头戴",
                "压耳式",
                "压耳",
                "塞耳朵",
                "塞进耳朵",
                "戴法不限",
                "不限定戴法",
                "佩戴方式不限",
                "主动降噪",
                "主动消噪",
                "anc",
            )
        ) or _RE_EXCLUDE_PASSIVE_NC.search(lowered):
            return "headphones", None
    return None, None


_NOISY_BRAND_ALIASES = frozenset({"blue", "boss", "jam", "cad", "tt"})

_NEG_PREFIX_RE_PART = (
    r"(?:"
    r"(?:别|不要|不用|不想|不愿)(?:再)?(?:给我|帮我|向我)?(?:推荐|推|买|选|看|考虑|用)?|"
    r"(?<!是)不是|"
    r"不(?:推荐|考虑|想买|想要|喜欢|需要|要|看|选|买|用)|"
    r"排除|避开|除了|去掉|剔除|屏蔽|拒绝|非(?!常)|"
    r"(?<![a-z0-9])(?:exclude|excluding|except|without|avoid|not|no)(?![a-z0-9])|"
    r"(?<![a-z0-9])non-"
    r")"
)
_NEG_LIST_SEP_STRICT_RE_PART = r"\s*(?:、|/|和|与|跟|或者|或|以及|及|\band\b|\bor\b)\s*"
_NEG_POST_TRIGGER_RE_PART = (
    r"(?:除外|不要|不需要|别给我推荐|别推荐|别推|不推荐|不考虑|不想买|不喜欢|排除|不行|"
    r"(?<![a-z0-9])pass(?![a-z0-9]))"
    r"(?=$|[，,。！？!?;；\s]|了|哈|呀|啊|哦|呢)"
)


def _alias_regex_piece(alias: str) -> str:
    if alias == "apple":
        return r"(?<![a-z0-9])apple(?![a-z0-9])(?!\s*mac)"
    if alias == "苹果":
        return r"苹果(?!电脑)"
    if re.search(r"[\u4e00-\u9fff]", alias):
        return re.escape(alias)
    return rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"


def _build_brand_candidates(
    known_brands: Mapping[str, str] | None = None,
) -> list[tuple[str, str, str]]:
    candidates: list[tuple[str, str, str]] = [
        (alias, key, display)
        for alias, (key, display) in BRAND_ALIAS_LOOKUP.items()
        if alias not in _NOISY_BRAND_ALIASES
    ]
    if known_brands:
        for key, display in known_brands.items():
            if key not in BRAND_ALIAS_LOOKUP and key not in _NOISY_BRAND_ALIASES and len(key) >= 3:
                candidates.append((key, key, display))
    candidates.sort(key=lambda item: (-len(item[0]), item[0]))
    return candidates


def _mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    if not spans:
        return text
    chars = list(text)
    for start, end in spans:
        for idx in range(start, end):
            chars[idx] = " "
    return "".join(chars)


_RE_PRODUCT_ID_TOKEN = re.compile(r"(?<![a-z0-9])(?:HP|MS|KB)-P-\d{4}(?![a-z0-9])", re.I)


def _extract_negated_brands(
    text: str,
    known_brands: Mapping[str, str] | None = None,
) -> tuple[list[tuple[str, str]], str]:
    """在正向品牌识别前先抽取中文/英文品牌排除短语并掩码，防止“不要罗技”被反转。"""
    if not text:
        return [], text
    # 屏蔽商品ID（如 HP-P-0192）防止前缀 HP 被误识别为惠普品牌
    scan_text = _RE_PRODUCT_ID_TOKEN.sub(lambda m: " " * len(m.group(0)), text)
    candidates = _build_brand_candidates(known_brands)
    if not candidates:
        return [], text

    alias_to_pair: dict[str, tuple[str, str]] = {}
    pieces: list[str] = []
    for alias, key, display in candidates:
        alias_cf = alias.casefold()
        if alias_cf not in alias_to_pair:
            alias_to_pair[alias_cf] = (key, display)
            pieces.append(_alias_regex_piece(alias_cf))

    brand_unit = rf"(?:{'|'.join(pieces)})"
    brand_unit_re = re.compile(brand_unit, re.I)
    strict_brand_list = rf"{brand_unit}(?:{_NEG_LIST_SEP_STRICT_RE_PART}{brand_unit})*"
    comma_brand_list = rf"{strict_brand_list}(?:\s*[，,]\s*{strict_brand_list})+"

    # 逗号串联多品牌仅在逗号列表以句末/标点/全否定收尾时生效，避免吞掉“不要罗技，雷蛇就行”等转折句。
    prefix_re = re.compile(
        rf"{_NEG_PREFIX_RE_PART}\s*(?:"
        rf"(?P<brands_comma>{comma_brand_list})"
        r"(?:牌子?|品牌)?(?:以外|之外|除外)?(?:的|了)?"
        r"(?=$|[，,。！？!?;；]|都?(?:不要|不考虑|不行|排除|除外))|"
        rf"(?P<brands_strict>{strict_brand_list})"
        r"(?:牌子?|品牌)?(?:以外|之外|除外)?(?:的|了)?"
        r")",
        re.I,
    )
    post_re = re.compile(
        rf"(?P<brands>{strict_brand_list})(?:的|牌子?|品牌)?\s*{_NEG_POST_TRIGGER_RE_PART}",
        re.I,
    )

    excluded: list[tuple[str, str]] = []
    seen_keys: set[str] = set()
    spans: list[tuple[int, int]] = []

    def collect_brands(chunk: str) -> None:
        for bm in brand_unit_re.finditer(chunk):
            pair = alias_to_pair.get(bm.group(0).casefold())
            if pair and pair[0] not in seen_keys:
                seen_keys.add(pair[0])
                excluded.append(pair)

    for match in prefix_re.finditer(scan_text):
        collect_brands(match.group("brands_comma") or match.group("brands_strict"))
        spans.append(match.span())

    masked_scan = _mask_spans(scan_text, spans)
    post_spans: list[tuple[int, int]] = []
    for match in post_re.finditer(masked_scan):
        collect_brands(match.group("brands"))
        post_spans.append(match.span())

    return excluded, _mask_spans(text, [*spans, *post_spans])


def _build_connection_negation_patterns() -> tuple[
    re.Pattern[str], re.Pattern[str], re.Pattern[str], dict[str, str]
]:
    entries: list[tuple[str, str]] = []
    for conn_key, aliases in CONNECTION_ALIASES.items():
        for alias in aliases:
            entries.append((alias.casefold(), conn_key))
    entries.sort(key=lambda item: (-len(item[0]), item[0]))

    alias_to_conn: dict[str, str] = {}
    pieces: list[str] = []
    for alias_cf, conn_key in entries:
        if alias_cf not in alias_to_conn:
            alias_to_conn[alias_cf] = conn_key
            pieces.append(_alias_regex_piece(alias_cf))

    conn_unit = rf"(?:{'|'.join(pieces)})"
    conn_unit_re = re.compile(conn_unit, re.I)
    conn_list = rf"{conn_unit}(?:{_NEG_LIST_SEP_STRICT_RE_PART}{conn_unit})*"

    prefix_re = re.compile(
        rf"{_NEG_PREFIX_RE_PART}\s*(?P<conns>{conn_list})"
        r"(?:连接|方式|模式|接口)?(?:以外|之外|除外)?(?:的|了)?",
        re.I,
    )
    post_re = re.compile(
        rf"(?P<conns>{conn_list})(?:连接|方式|模式|接口)?(?:的)?\s*{_NEG_POST_TRIGGER_RE_PART}",
        re.I,
    )
    return prefix_re, post_re, conn_unit_re, alias_to_conn


(
    _RE_CONN_NEG_PREFIX,
    _RE_CONN_NEG_POST,
    _RE_CONN_UNIT,
    _CONN_ALIAS_TO_KEY,
) = _build_connection_negation_patterns()


def _extract_negated_connections(text: str) -> tuple[list[str], str]:
    """在正向连接方式识别前先抽取否定连接方式短语并掩码，防止“不要无线”被当成无线需求。"""
    if not text:
        return [], text
    excluded: list[str] = []
    spans: list[tuple[int, int]] = []

    def collect_conns(chunk: str) -> None:
        for cm in _RE_CONN_UNIT.finditer(chunk):
            conn_key = _CONN_ALIAS_TO_KEY.get(cm.group(0).casefold())
            if conn_key:
                _append_unique(excluded, conn_key)

    for match in _RE_CONN_NEG_PREFIX.finditer(text):
        collect_conns(match.group("conns"))
        spans.append(match.span())

    masked = _mask_spans(text, spans)
    post_spans: list[tuple[int, int]] = []
    for match in _RE_CONN_NEG_POST.finditer(masked):
        collect_conns(match.group("conns"))
        post_spans.append(match.span())

    return excluded, _mask_spans(masked, post_spans)


def _build_wear_and_indifferent_patterns() -> tuple[
    tuple[re.Pattern[str], ...],
    tuple[re.Pattern[str], ...],
    re.Pattern[str],
    re.Pattern[str],
    re.Pattern[str],
    dict[str, str],
]:
    wear_entries: list[tuple[str, str]] = []
    for wear_key in _WEAR_STYLE_FEATURES:
        for alias in FEATURE_QUERY_ALIASES[wear_key]:
            wear_entries.append((alias.casefold(), wear_key))
    wear_entries.sort(key=lambda item: (-len(item[0]), item[0]))

    alias_to_wear: dict[str, str] = {}
    wear_pieces: list[str] = []
    for alias_cf, wear_key in wear_entries:
        if alias_cf not in alias_to_wear:
            alias_to_wear[alias_cf] = wear_key
            wear_pieces.append(_alias_regex_piece(alias_cf))

    wear_unit = rf"(?:{'|'.join(wear_pieces)})"
    wear_unit_re = re.compile(wear_unit, re.I)
    wear_item = rf"{wear_unit}(?:式|耳机|的|里?的)?"
    wear_list = rf"{wear_unit}(?:{_NEG_LIST_SEP_STRICT_RE_PART}{wear_unit})*"

    indiff_suffix = (
        r"(?:都|全|皆|两者|两种|统统|也)?"
        r"(?:行|可以|可|成|能接受|都能接受|无所谓|不挑|不限|不限定|随便|随意|没问题|"
        r"(?<![a-z0-9])(?:ok|fine|either)(?![a-z0-9]))"
    )
    either_sep = r"(?:\s*(?:和|与|跟|或|或者|还是|/|、|,|，|\bor\b|\band\b)\s*|\s*)"

    wear_indiff_patterns = (
        # 1) 两种及以上互斥佩戴方式 + 任选/无所谓后缀（如“头戴入耳都行”“头戴/入耳都行”）
        re.compile(
            rf"{wear_item}(?:{either_sep}{wear_item})+\s*{indiff_suffix}[哈呀啊呢哦吧]?",
            re.I,
        ),
        # 2) 英文 either X or Y
        re.compile(
            rf"(?<![a-z0-9])either\s+{wear_unit}\s+or\s+{wear_unit}(?![a-z0-9])",
            re.I,
        ),
        # 3) 分句并列任选（如“头戴也行，入耳也可以”）
        re.compile(
            rf"{wear_item}[^，,。！？!?;；]{{0,4}}(?:也|都)(?:行|可以|能接受|无所谓|没问题)"
            rf"[，,、；;\s]+[^，,。！？!?;；]{{0,6}}{wear_item}[^，,。！？!?;；]{{0,4}}"
            r"(?:也|都)(?:行|可以|能接受|无所谓|没问题)[哈呀啊呢哦吧]?",
            re.I,
        ),
        # 4) 放宽非必须表述（如“不是说非要入耳哈”“不一定要头戴”“不限于入耳”）
        re.compile(
            r"(?:不是(?:说)?(?:非要|一定要|必须|只能|只看|只选)|不一定(?:非)?要|"
            r"不必(?:非)?要|不用(?:非要|非得|一定)|没说(?:非要|一定)|不限于|不局限于|不光要?)"
            rf"\s*(?:戴|选|买|看|是)?\s*{wear_item}[哈呀啊呢哦吧]?",
            re.I,
        ),
        # 5) 追加可选项（如“头戴的也可以”“入耳也行”，注意不含表唯一正向选择的“就行”）
        re.compile(
            rf"{wear_item}(?:也|同样|一样)(?:行|可以|能接受|没问题|成)[哈呀啊呢哦吧]?",
            re.I,
        ),
        # 6) 泛化不限戴法表述（如“戴法不限”“佩戴方式不限”“不限定戴法”）
        re.compile(
            r"(?:(?:佩戴(?:方式)?|戴法|形态|款式)(?:都)?(?:不限|不限定|无所谓|不挑|都可以|都行|随意|随便|没要求|无要求)|"
            r"(?:不限|不限定|无所谓|不挑)(?:佩戴(?:方式)?|戴法|形态|款式)|"
            r"(?:什么|啥|哪种|哪一种)(?:佩戴(?:方式)?|戴法)(?:都)?(?:行|可以|无所谓|不挑))",
            re.I,
        ),
    )

    conn_item = rf"{_RE_CONN_UNIT.pattern}(?:连接|方式|模式|接口)?(?:的)?"
    conn_indiff_patterns = (
        re.compile(
            rf"{conn_item}(?:{either_sep}{conn_item})+\s*{indiff_suffix}[哈呀啊呢哦吧]?",
            re.I,
        ),
        re.compile(
            rf"(?<![a-z0-9])either\s+{_RE_CONN_UNIT.pattern}\s+or\s+{_RE_CONN_UNIT.pattern}(?![a-z0-9])",
            re.I,
        ),
        re.compile(
            r"(?:不是(?:说)?(?:非要|一定要|必须|只能)|不一定(?:非)?要|"
            r"不必(?:非)?要|不用(?:非要|非得|一定)|不限于)"
            rf"\s*{conn_item}[哈呀啊呢哦吧]?",
            re.I,
        ),
        re.compile(
            rf"{conn_item}(?:也|同样|一样)(?:行|可以|能接受|没问题|成)[哈呀啊呢哦吧]?",
            re.I,
        ),
        re.compile(
            r"(?:连接(?:方式)?(?:都)?(?:不限|不限定|无所谓|不挑|都可以|都行|随意|随便)|"
            r"(?:不限|不限定|无所谓|不挑)连接(?:方式)?)",
            re.I,
        ),
    )

    wear_neg_prefix = re.compile(
        rf"(?:{_NEG_PREFIX_RE_PART}|不(?:想|喜欢)?戴)\s*(?P<wears>{wear_list})"
        r"(?:式|耳机|的|里?的|了|哈|呀|啊)*",
        re.I,
    )
    wear_neg_post = re.compile(
        rf"(?P<wears>{wear_list})(?:式|耳机|的)?\s*(?:{_NEG_POST_TRIGGER_RE_PART}|不戴)",
        re.I,
    )

    return (
        wear_indiff_patterns,
        conn_indiff_patterns,
        wear_neg_prefix,
        wear_neg_post,
        wear_unit_re,
        alias_to_wear,
    )


(
    _RE_WEAR_INDIFF_PATTERNS,
    _RE_CONN_INDIFF_PATTERNS,
    _RE_WEAR_NEG_PREFIX,
    _RE_WEAR_NEG_POST,
    _RE_WEAR_UNIT,
    _WEAR_ALIAS_TO_KEY,
) = _build_wear_and_indifferent_patterns()


def _mask_indifferent_wear_styles(text: str) -> tuple[bool, str]:
    """在佩戴方式抽取前掩码“头戴入耳都行/戴法不限/不是非要入耳，头戴也可以”等任选或不限短语。"""
    if not text:
        return False, text
    masked = text
    matched = False
    for pattern in _RE_WEAR_INDIFF_PATTERNS:
        spans = [m.span() for m in pattern.finditer(masked)]
        if spans:
            matched = True
            masked = _mask_spans(masked, spans)
    return matched, masked


def _mask_indifferent_connections(text: str) -> tuple[bool, str]:
    """在连接方式抽取前掩码“有线无线都行/有线或蓝牙都可以/连接方式不限”等任选或不限短语。"""
    if not text:
        return False, text
    masked = text
    matched = False
    for pattern in _RE_CONN_INDIFF_PATTERNS:
        spans = [m.span() for m in pattern.finditer(masked)]
        if spans:
            matched = True
            masked = _mask_spans(masked, spans)
    return matched, masked


def _extract_negated_wear_styles(text: str) -> tuple[list[str], str]:
    """在正向佩戴方式抽取前先抽取否定佩戴表达（如“不要头戴的了”）并掩码，防止反向泄漏为正向过滤。"""
    if not text:
        return [], text
    excluded: list[str] = []
    spans: list[tuple[int, int]] = []

    def collect_wears(chunk: str) -> None:
        for wm in _RE_WEAR_UNIT.finditer(chunk):
            wear_key = _WEAR_ALIAS_TO_KEY.get(wm.group(0).casefold())
            if wear_key:
                _append_unique(excluded, wear_key)

    for match in _RE_WEAR_NEG_PREFIX.finditer(text):
        collect_wears(match.group("wears"))
        spans.append(match.span())

    masked = _mask_spans(text, spans)
    post_spans: list[tuple[int, int]] = []
    for match in _RE_WEAR_NEG_POST.finditer(masked):
        collect_wears(match.group("wears"))
        post_spans.append(match.span())

    return excluded, _mask_spans(masked, post_spans)


def _parse_brand(
    explicit_brand: str | None,
    query_text: str | None,
    known_brands: Mapping[str, str] | None = None,
) -> tuple[str | None, str | None]:
    """解析品牌约束，优先使用显式 brand 字段，再从 query_text 中识别已知品牌。"""
    if explicit_brand:
        return resolve_brand_alias(explicit_brand, known_brands)

    if not query_text:
        return None, None
    # 屏蔽商品ID（如 HP-P-0192）防止其中的 HP 前缀误命中惠普品牌
    lowered = _RE_PRODUCT_ID_TOKEN.sub(" ", query_text).casefold()
    # 先匹配预置中英文品牌表（按长度降序避免短词抢占）
    candidates = _build_brand_candidates(known_brands)
    for alias, key, display in candidates:
        if alias == "apple" and re.search(r"苹果电脑|apple\s*mac", lowered):
            continue
        if alias == "苹果" and "苹果电脑" in lowered:
            continue
        if _contains_term(lowered, alias):
            return key, display
    return None, None


def _parse_budget_from_text(
    query_text: str,
) -> tuple[float | None, float | None, bool, str | None]:
    """从口语化 query_text 提取 USD 或 CNY 预算区间，返回 (min_usd, max_usd, used_cny, note)。"""
    query_text = _normalize_chinese_budget_numbers(query_text)
    # 1. 优先识别显式美元表达
    m = _RE_USD_RANGE.search(query_text)
    if m:
        nums = [float(x) for x in m.groups() if x is not None]
        lo, hi = min(nums[0], nums[1]), max(nums[0], nums[1])
        return round(lo, 2), round(hi, 2), False, None

    m = _RE_USD_APPROX.search(query_text)
    if m:
        val = float(next(x for x in m.groups() if x is not None))
        lo, hi = round(val * 0.7, 2), round(val * 1.3, 2)
        note = (
            f"口语预算约 {val:g} USD，按 ±30% 浮动区间"
            f"（{lo:.2f}~{hi:.2f} USD）筛选。"
        )
        return lo, hi, False, note

    usd_min: float | None = None
    usd_max: float | None = None
    usd_remaining = query_text
    m_min_usd = _RE_USD_MIN.search(query_text)
    if m_min_usd:
        usd_min = round(float(next(x for x in m_min_usd.groups() if x is not None)), 2)
        usd_remaining = query_text[: m_min_usd.start()] + " " + query_text[m_min_usd.end() :]

    usd_max_matches = list(_RE_USD_MAX.finditer(usd_remaining))
    if usd_max_matches:
        m_max_usd = usd_max_matches[-1]
        usd_max = round(float(next(x for x in m_max_usd.groups() if x is not None)), 2)

    if usd_min is not None or usd_max is not None:
        if usd_min is not None and usd_max is not None and usd_min > usd_max:
            usd_min, usd_max = usd_max, usd_min
        return usd_min, usd_max, False, None

    # 2. 识别人民币口语预算并按固定参考汇率换算
    cny_note = BUDGET_CONVERSION_NOTE_TEMPLATE.format(rate=CNY_TO_USD_REFERENCE_RATE)

    m = _RE_CNY_RANGE.search(query_text)
    if m:
        nums = [float(x) for x in m.groups() if x is not None]
        lo_cny, hi_cny = min(nums[0], nums[1]), max(nums[0], nums[1])
        return (
            round(lo_cny / CNY_TO_USD_REFERENCE_RATE, 2),
            round(hi_cny / CNY_TO_USD_REFERENCE_RATE, 2),
            True,
            cny_note,
        )

    m = _RE_CNY_APPROX.search(query_text)
    if m:
        val_cny = float(next(x for x in m.groups() if x is not None))
        lo_usd = round((val_cny * 0.7) / CNY_TO_USD_REFERENCE_RATE, 2)
        hi_usd = round((val_cny * 1.3) / CNY_TO_USD_REFERENCE_RATE, 2)
        return (
            lo_usd,
            hi_usd,
            True,
            f"口语预算约 {val_cny:g} CNY，按 ±30% 浮动区间并按固定参考汇率 1 USD ≈ "
            f"{CNY_TO_USD_REFERENCE_RATE:g} CNY 换算为约 {lo_usd:.2f}~{hi_usd:.2f} USD"
            "（2016年历史参考价）。",
        )

    cny_min: float | None = None
    cny_max: float | None = None
    cny_remaining = query_text
    m_min_cny = _RE_CNY_MIN.search(query_text)
    if m_min_cny:
        val_cny = float(next(x for x in m_min_cny.groups() if x is not None))
        cny_min = round(val_cny / CNY_TO_USD_REFERENCE_RATE, 2)
        cny_remaining = query_text[: m_min_cny.start()] + " " + query_text[m_min_cny.end() :]

    cny_max_matches = list(_RE_CNY_MAX.finditer(cny_remaining))
    if cny_max_matches:
        m_max_cny = cny_max_matches[-1]
        val_cny = float(next(x for x in m_max_cny.groups() if x is not None))
        cny_max = round(val_cny / CNY_TO_USD_REFERENCE_RATE, 2)

    if cny_min is not None or cny_max is not None:
        if cny_min is not None and cny_max is not None and cny_min > cny_max:
            cny_min, cny_max = cny_max, cny_min
        return cny_min, cny_max, True, cny_note

    return None, None, False, None


def parse_presales_constraints(
    query: PresalesRecommendQuery,
    known_brands: Mapping[str, str] | None = None,
) -> ParsedPresalesConstraints:
    """将结构化入参与口语化文本统一解析为确定性售前约束对象。"""
    category, unsupported_category = _parse_category(query.category, query.query_text)

    excluded_brand_keys: list[str] = []
    excluded_brand_displays: list[str] = []
    text_excluded_brand_keys: set[str] = set()

    def add_excluded_brand(key: str, display: str, *, from_text: bool = False) -> None:
        if key and key not in excluded_brand_keys:
            excluded_brand_keys.append(key)
            excluded_brand_displays.append(display)
        if from_text and key:
            text_excluded_brand_keys.add(key)

    # 1. 先解析显式 excluded_brands 列表（兼容单个别名或顿号/逗号分隔）
    for raw_ex_brand in query.excluded_brands:
        neg_from_item, remainder = _extract_negated_brands(raw_ex_brand, known_brands)
        if neg_from_item:
            for key, display in neg_from_item:
                add_excluded_brand(key, display)
            raw_clean = remainder.strip()
        else:
            raw_clean = raw_ex_brand.strip()
        if not raw_clean:
            continue
        if raw_clean.casefold() in BRAND_ALIAS_LOOKUP or canonicalize_brand_key(raw_clean) in (
            known_brands or {}
        ):
            key, display = resolve_brand_alias(raw_clean, known_brands)
            add_excluded_brand(key, display)
        else:
            parts = [
                p.strip()
                for p in re.split(r"[、，,/]|和|与|跟|或者|或|以及", raw_clean)
                if p.strip()
            ]
            for part in parts:
                key, display = resolve_brand_alias(part, known_brands)
                add_excluded_brand(key, display)

    # 2. 若模型误把否定品牌写进 query.brand（如 brand="不要罗技"），先剥离进 excluded_brands
    explicit_brand = query.brand
    if explicit_brand:
        neg_in_brand, brand_rem = _extract_negated_brands(explicit_brand, known_brands)
        if neg_in_brand:
            for key, display in neg_in_brand:
                add_excluded_brand(key, display, from_text=True)
            explicit_brand = brand_rem.strip() or None

    # 3. 在正向品牌抽取前，先从 query_text 抽取并掩码所有否定品牌短语
    brand_masked_query_text = query.query_text
    if query.query_text:
        neg_from_text, brand_masked_query_text = _extract_negated_brands(
            query.query_text, known_brands
        )
        for key, display in neg_from_text:
            add_excluded_brand(key, display, from_text=True)

    brand_key, brand_display = _parse_brand(explicit_brand, brand_masked_query_text, known_brands)
    # 若 query_text 明确否定了某品牌，但调用方仍误将其填入正向 brand，以用户原文否定为准
    if brand_key and brand_key in text_excluded_brand_keys:
        brand_key, brand_display = None, None

    connections: list[str] = []
    text_connections: set[str] = set()
    excluded_connections: list[str] = []
    text_excluded_connections: set[str] = set()
    features: list[str] = []
    excluded_features: list[str] = []
    text_excluded_features: set[str] = set()
    use_case_features: set[str] = set()
    text_features: set[str] = set()
    exclude_non_anc = False
    wear_style_open = False
    connection_open = False
    spec_traits: list[str] = []
    raw_unmatched_use_cases: list[str] = []

    def add_excluded_connection(conn_key: str, *, from_text: bool = False) -> None:
        _append_unique(excluded_connections, conn_key)
        if from_text:
            text_excluded_connections.add(conn_key)

    def add_excluded_feature(feat_key: str, *, from_text: bool = False) -> None:
        _append_unique(excluded_features, feat_key)
        if from_text:
            text_excluded_features.add(feat_key)

    # 先解析显式 excluded_connections 列表
    for raw_ex_conn in query.excluded_connections:
        conn_clean = re.sub(
            r"无线充电|wireless\s+charging", " ", raw_ex_conn.casefold(), flags=re.I
        )
        neg_conns, rem_conn = _extract_negated_connections(conn_clean)
        for conn_key in neg_conns:
            add_excluded_connection(conn_key)
        for conn_key, aliases in CONNECTION_ALIASES.items():
            if any(_contains_term(rem_conn, alias) for alias in aliases):
                add_excluded_connection(conn_key)

    def absorb_text(
        text: str, *, record_unmatched: bool = False, from_query_text: bool = False
    ) -> None:
        nonlocal exclude_non_anc, wear_style_open, connection_open
        lowered = text.casefold()
        matched_any = False

        # 若 use_cases 等字段中混入品牌排除表达，一并纳入 excluded_brands
        if record_unmatched:
            neg_brands, _ = _extract_negated_brands(text, known_brands)
            if neg_brands:
                for key, display in neg_brands:
                    add_excluded_brand(key, display, from_text=True)
                matched_any = True

        # 先剥离"无线充电"等复合词与任选连接短语，再抽取否定连接方式并掩码，最后抽取正向连接方式
        conn_text = re.sub(r"无线充电|wireless\s+charging", " ", lowered, flags=re.I)
        conn_indiff, conn_after_indiff = _mask_indifferent_connections(conn_text)
        if conn_indiff:
            connection_open = True
            matched_any = True
        neg_conns, positive_conn_text = _extract_negated_connections(conn_after_indiff)
        if neg_conns:
            for conn_key in neg_conns:
                add_excluded_connection(conn_key, from_text=True)
            matched_any = True

        for conn_key, aliases in CONNECTION_ALIASES.items():
            if any(_contains_term(positive_conn_text, alias) for alias in aliases):
                _append_unique(connections, conn_key)
                if from_query_text:
                    text_connections.add(conn_key)
                matched_any = True

        # Step 0: 先识别并掩码“不要被动隔音/光靠耳塞堵住声音的不算/不要光隔音的”等排他表达，
        # 既升级为主动降噪硬要求，又避免短语中的“耳塞/塞耳朵”被后续误识别为入耳式或否定入耳式。
        feat_text = lowered
        if _RE_EXCLUDE_PASSIVE_NC.search(feat_text):
            feat_text = _RE_EXCLUDE_PASSIVE_NC.sub(" ", feat_text)
            exclude_non_anc = True
            _append_unique(features, "active_noise_cancelling")
            _append_unique(features, "noise_cancelling")
            if from_query_text:
                text_features.add("active_noise_cancelling")
            else:
                use_case_features.add("active_noise_cancelling")
            matched_any = True

        # Step 1: 掩码任选/不限佩戴方式短语（如“头戴入耳都行”“戴法不限”“不是非要入耳，头戴也可以”）
        wear_indiff, feat_text = _mask_indifferent_wear_styles(feat_text)
        if wear_indiff:
            wear_style_open = True
            matched_any = True

        # Step 2: 在正向佩戴方式提取前抽取否定佩戴方式（如“不要头戴的了”）并掩码
        neg_wears, feat_text = _extract_negated_wear_styles(feat_text)
        if neg_wears:
            for wear_key in neg_wears:
                add_excluded_feature(wear_key, from_text=True)
            matched_any = True

        if _RE_MANDATORY_ACTIVE_NC.search(_RE_NEGATED_ACTIVE_NC.sub(" ", feat_text)):
            exclude_non_anc = True

        # Step 3: 先检查主动降噪再检查通用降噪及各正向特性
        for feat_key, aliases in FEATURE_QUERY_ALIASES.items():
            if any(_contains_term(feat_text, alias) for alias in aliases):
                _append_unique(features, feat_key)
                if from_query_text:
                    text_features.add(feat_key)
                else:
                    use_case_features.add(feat_key)
                if feat_key == "active_noise_cancelling":
                    _append_unique(features, "noise_cancelling")
                matched_any = True

        # 检查常未记载参数需求（先检查 high_dpi 再检查通用 dpi）
        for spec_key, (_, _, aliases) in SPEC_TRAIT_META.items():
            if any(_contains_term(lowered, alias) for alias in aliases):
                if spec_key == "dpi" and "high_dpi" in spec_traits:
                    continue
                _append_unique(spec_traits, spec_key)
                matched_any = True

        if record_unmatched and not matched_any:
            stripped_uc = text.strip()
            if (
                stripped_uc
                and not _SOFT_SCENE_CONTEXT_RE.fullmatch(stripped_uc)
                and not _OPEN_PREF_RE.search(stripped_uc)
            ):
                _append_unique(raw_unmatched_use_cases, stripped_uc)
        elif from_query_text:
            pass

    if query.connection:
        absorb_text(query.connection, record_unmatched=True)
    for uc in query.use_cases:
        absorb_text(uc, record_unmatched=True)
    if query.query_text:
        absorb_text(query.query_text, record_unmatched=False, from_query_text=True)

    # 纠偏：若原文或参数明确否定了某佩戴方式（如“不要头戴的了”），绝不保留在正向 features 中
    if text_excluded_features:
        features = [f for f in features if f not in text_excluded_features]

    # 纠偏：若用户原话为上班/通勤/地铁、否定被动隔音或声明戴法不限/头戴入耳都行，
    # 且未主动要求对应约束，则剔除调用方误填入 use_cases 的佩戴、便携或办公人体工学硬约束。
    has_open_pref = wear_style_open or connection_open
    if query.query_text:
        q_lower = query.query_text.casefold()
        has_passive_disclaimer = bool(_RE_EXCLUDE_PASSIVE_NC.search(q_lower))
        has_commute_scene = bool(_COMMUTE_SCENE_RE.search(q_lower))
        has_open_pref = has_open_pref or bool(_OPEN_PREF_RE.search(q_lower))
        if (
            "portable" in use_case_features
            and "portable" not in text_features
            and (has_commute_scene or has_open_pref)
        ):
            features = [f for f in features if f != "portable"]
        if (
            "office_ergonomic" in use_case_features
            and "office_ergonomic" not in text_features
            and (
                has_commute_scene
                or has_open_pref
                or "上班" in q_lower
                or category == "headphones"
            )
        ):
            features = [f for f in features if f != "office_ergonomic"]
        if (
            "in_ear" in use_case_features
            and "in_ear" not in text_features
            and (has_passive_disclaimer or has_open_pref)
        ):
            features = [f for f in features if f != "in_ear"]
        if has_open_pref:
            features = [
                f
                for f in features
                if f not in _WEAR_STYLE_FEATURES or f in text_features
            ]
        if connection_open:
            connections = [c for c in connections if c in text_connections]
    else:
        if wear_style_open:
            features = [f for f in features if f not in _WEAR_STYLE_FEATURES]
        if connection_open:
            connections = []

    # 物理互斥纠偏：单款耳机不可能同时属于两种佩戴方式（如 over_ear + in_ear）；
    # 若上游在追问轮仍同时传入多项互斥佩戴方式，视为任选偏好而非必选交集。
    wear_feats_in_query = [f for f in features if f in _WEAR_STYLE_FEATURES]
    if len(wear_feats_in_query) >= 2:
        features = [f for f in features if f not in _WEAR_STYLE_FEATURES]
        has_open_pref = True

    # 若原文已明确否定某连接方式（如“别给我推荐无线的”），剔除误入正向列表的同连接方式
    if text_excluded_connections:
        connections = [c for c in connections if c not in text_excluded_connections]

    # 若在 use_cases 中补充发现了品牌否定且与正向 brand 冲突，同样以否定为准
    if brand_key and brand_key in text_excluded_brand_keys:
        brand_key, brand_display = None, None

    # 如果同时出现 bluetooth 和 wireless，以 bluetooth 为更严格要求（所有蓝牙项都带有 wireless）
    if "bluetooth" in connections and "wireless" in connections:
        connections = [c for c in connections if c != "wireless"]
    # 如果同时出现 active_noise_cancelling 和 noise_cancelling，以 active_noise_cancelling 为准
    if "active_noise_cancelling" in features and "noise_cancelling" in features:
        features = [f for f in features if f != "noise_cancelling"]

    # 预算解析：显式结构化参数优先于 query_text
    min_usd: float | None = None
    max_usd: float | None = None
    used_cny = False
    budget_note: str | None = None

    if query.min_budget_usd is not None:
        min_usd = round(query.min_budget_usd, 2)
    elif query.min_budget_cny is not None:
        min_usd = round(query.min_budget_cny / CNY_TO_USD_REFERENCE_RATE, 2)
        used_cny = True

    if query.max_budget_usd is not None:
        max_usd = round(query.max_budget_usd, 2)
    elif query.max_budget_cny is not None:
        max_usd = round(query.max_budget_cny / CNY_TO_USD_REFERENCE_RATE, 2)
        used_cny = True

    if used_cny:
        budget_note = BUDGET_CONVERSION_NOTE_TEMPLATE.format(rate=CNY_TO_USD_REFERENCE_RATE)

    if min_usd is None and max_usd is None and query.query_text:
        min_usd, max_usd, used_cny, budget_note = _parse_budget_from_text(query.query_text)

    # 型号提示：在 query_text（掩码否定品牌后）中检测具体商品ID或典型型号码
    model_hint: str | None = None
    model_scan_text = brand_masked_query_text or ""
    if model_scan_text and not query.compare_models:
        id_match = re.search(
            r"(?<![a-z0-9])(?:HP|MS|KB)-P-\d{4}(?![a-z0-9])",
            model_scan_text,
            re.I,
        )
        if id_match:
            model_hint = id_match.group(0).upper()
        else:
            for code_match in re.finditer(
                r"(?<![a-z0-9])[a-z]{1,6}[-]?\d{2,4}[a-z0-9]{0,3}(?![a-z0-9])",
                model_scan_text,
                re.I,
            ):
                token = code_match.group(0)
                if re.fullmatch(
                    r"(?:win\d+|ios\d+|ipx?\d+|usb\d+|ps\d+|bt\d+|mp\d+|"
                    r"iphone\d+|ipad\d+|mac\d+|hdr\d+|uhd\d+|fhd\d+|"
                    r"usd\d+|cny\d+|rmb\d+|office\d+|xbox\d+)",
                    token,
                    re.I,
                ):
                    continue
                if re.search(
                    r"(?:dpi|hz|mm|ghz|ms|rgb|anc|cny|usd|rmb)$", token, re.I
                ):
                    continue
                model_hint = token
                break

    applied: dict[str, Any] = {}
    if category:
        applied["category"] = category
        applied["category_name"] = CATEGORY_DISPLAY_NAMES[category]
    if unsupported_category:
        applied["unsupported_category"] = unsupported_category
    if brand_display:
        applied["brand"] = brand_display
    if excluded_brand_displays:
        applied["excluded_brands"] = list(excluded_brand_displays)
    if connections:
        applied["connections"] = list(connections)
    if excluded_connections:
        applied["excluded_connections"] = list(excluded_connections)
    if features:
        applied["features"] = list(features)
    if excluded_features:
        applied["excluded_features"] = list(excluded_features)
    if exclude_non_anc:
        applied["exclude_non_anc"] = True
    if spec_traits:
        applied["requested_spec_traits"] = list(spec_traits)
    if raw_unmatched_use_cases:
        applied["extra_requirements"] = list(raw_unmatched_use_cases)
    if min_usd is not None:
        applied["min_budget_usd"] = min_usd
    if max_usd is not None:
        applied["max_budget_usd"] = max_usd
    if query.compare_models:
        applied["compare_models"] = list(query.compare_models)

    return ParsedPresalesConstraints(
        category=category,
        unsupported_category=unsupported_category,
        brand_key=brand_key,
        brand_display=brand_display,
        excluded_brand_keys=tuple(excluded_brand_keys),
        excluded_brand_displays=tuple(excluded_brand_displays),
        connections=tuple(connections),
        excluded_connections=tuple(excluded_connections),
        features=tuple(features),
        excluded_features=tuple(excluded_features),
        exclude_non_anc=exclude_non_anc,
        open_preference=has_open_pref,
        spec_traits=tuple(spec_traits),
        raw_unmatched_use_cases=tuple(raw_unmatched_use_cases),
        min_budget_usd=min_usd,
        max_budget_usd=max_usd,
        used_cny_conversion=used_cny,
        budget_note=budget_note,
        compare_models=tuple(query.compare_models),
        model_hint=model_hint,
        original_query_text=query.query_text,
        applied_constraints_dict=applied,
    )


def _build_clarifying_prompt(
    category: CategoryLiteral | None,
    has_other_hints: bool,
) -> tuple[str, list[str]]:
    """构造单轮、自然口语化的售前澄清问题与缺失槽位列表。"""
    if category is None:
        if has_other_hints:
            return (
                "您想看耳机、鼠标还是键盘呀？告诉我主要品类和大概用途，我马上按资料帮您筛。",
                ["category", "use_case"],
            )
        return (
            "您这边想看耳机、鼠标还是键盘呀？平时主要用来办公、打游戏还是听歌通勤，大概预算多少呢？",
            ["category", "use_case", "budget"],
        )
    if category == "mice":
        return (
            "想挑鼠标的话，您平时主要是办公还是打游戏用呀？更想要有线、2.4G无线还是蓝牙的，大概预算多少？",
            ["use_case", "connection", "budget"],
        )
    if category == "keyboards":
        return (
            "想看键盘的话，您平时主要是办公打字还是打游戏用呀？想要机械轴、无线还是带背光的，大概预算多少？",
            ["use_case", "connection", "budget"],
        )
    return (
        "选耳机的话，您平时主要听歌通勤、打游戏还是语音办公呀？偏好入耳式还是头戴式、需要蓝牙或降噪吗，大概预算多少？",
        ["use_case", "connection", "budget"],
    )


def decide_presales_action(
    query: PresalesRecommendQuery,
    *,
    strict_match_count: int | None = None,
    resolved_compare_count: int | None = None,
    parsed: ParsedPresalesConstraints | None = None,
    known_brands: Mapping[str, str] | None = None,
) -> PresalesDecision:
    """纯函数售前动作决策层：在 clarify / recommend / compare / no_match_relaxed 间确定性路由。"""
    constraints = parsed or parse_presales_constraints(query, known_brands=known_brands)

    common = {
        "resolved_category": constraints.category,
        "unsupported_category": constraints.unsupported_category,
        "resolved_brand": constraints.brand_display,
        "excluded_brands": list(constraints.excluded_brand_displays),
        "resolved_connections": list(constraints.connections),
        "excluded_connections": list(constraints.excluded_connections),
        "resolved_features": list(constraints.features),
        "unrecorded_requested_traits": [
            *constraints.spec_traits,
            *constraints.raw_unmatched_use_cases,
        ],
        "effective_min_budget_usd": constraints.min_budget_usd,
        "effective_max_budget_usd": constraints.max_budget_usd,
        "budget_conversion_note": constraints.budget_note,
    }

    # 1. 横向对比路径
    if constraints.compare_models:
        if len(constraints.compare_models) < 2:
            return PresalesDecision(
                action="clarify",
                reason="仅提供了1款型号，需要至少2款商品才能横向对比。",
                clarifying_question="目前只看到一款型号，您还想拿它和哪一款商品一起对比呢？",
                clarifying_slots=["compare_models"],
                **common,
            )
        if resolved_compare_count is not None and resolved_compare_count < 2:
            return PresalesDecision(
                action="no_match_relaxed",
                reason="待对比型号中在历史目录内可唯一匹配到的不同商品不足2款。",
                **common,
            )
        return PresalesDecision(
            action="compare",
            reason="已提供2至4款明确对比目标，进入按型号隔离的横向参数对比。",
            **common,
        )

    # 2. 明确目录外品类（如显示器/手机等）
    if constraints.unsupported_category and constraints.category is None:
        return PresalesDecision(
            action="no_match_relaxed",
            reason=f"目录仅收录耳机、鼠标、键盘，不包含「{constraints.unsupported_category}」。",
            **common,
        )

    # 3. 需求过宽时先单轮澄清，避免直接倾倒无关商品
    if constraints.category is None and not constraints.brand_key and not constraints.model_hint:
        question, slots = _build_clarifying_prompt(None, constraints.has_any_preference)
        return PresalesDecision(
            action="clarify",
            reason="缺少目标品类，且未指定品牌、型号或对比列表。",
            clarifying_question=question,
            clarifying_slots=slots,
            **common,
        )

    if constraints.category is not None and not constraints.has_any_preference:
        question, slots = _build_clarifying_prompt(constraints.category, False)
        return PresalesDecision(
            action="clarify",
            reason="仅指定了品类，缺少场景、连接方式、品牌或预算等任何偏好约束。",
            clarifying_question=question,
            clarifying_slots=slots,
            **common,
        )

    # 4. 严格筛选结果判定
    if strict_match_count == 0:
        return PresalesDecision(
            action="no_match_relaxed",
            reason="严格满足全部约束的商品数为0，进入透明放宽与差距说明。",
            **common,
        )

    return PresalesDecision(
        action="recommend",
        reason="具备有效约束且存在严格匹配候选，按证据匹配度与历史参考价贴合度排序推荐。",
        **common,
    )


def _format_historical_price(
    price_usd: float | None, *, show_cny_approx: bool = False
) -> tuple[str, float | None]:
    _, cny_approx, display = format_historical_price_fields(
        price_usd, show_cny_approx=show_cny_approx
    )
    return display, cny_approx


def _build_known_specs_summary(item: IndexedProduct) -> str:
    parts: list[str] = []
    if item.product.category == "headphones" and item.form_factor_display:
        parts.append(f"佩戴方式：{item.form_factor_display}")
    for group_name, group in item.product.evidence_groups.items():
        if group.evidence:
            joined = ", ".join(group.evidence[:3])
            parts.append(f"{group_name}：{joined}")
        if len(parts) >= (5 if item.product.category == "headphones" else 4):
            break
    if parts:
        return "；".join(parts)
    excerpt = item.product.description.strip()
    if len(excerpt) > 160:
        return excerpt[:157] + "..."
    return excerpt or "历史目录未记载详细规格"


def _build_unknown_specs_notice(item: IndexedProduct) -> str:
    cat = item.product.category
    if cat == "mice":
        missing = []
        if "dpi" not in item.spec_traits:
            missing.append("DPI")
        if "polling_rate" not in item.spec_traits:
            missing.append("回报率")
        if "battery_life" not in item.spec_traits:
            missing.append("续航")
        if not missing:
            return "当前售价、库存及未记载参数（如具体重量/微动寿命/售后政策）均为未知"
        return f"当前售价、库存及未记载参数如{'/'.join(missing)}均为未知"
    if cat == "keyboards":
        missing = []
        if "polling_rate" not in item.spec_traits:
            missing.append("回报率")
        if "battery_life" not in item.spec_traits:
            missing.append("续航")
        if "hot_swap" not in item.spec_traits:
            missing.append("热插拔/轴体细节")
        return f"当前售价、库存及未记载参数如{'/'.join(missing)}均为未知"
    missing = []
    if "battery_life" not in item.spec_traits:
        missing.append("续航")
    if "low_latency" not in item.spec_traits:
        missing.append("延迟")
    missing.append("完整声学/售后参数")
    return f"当前售价、库存及未记载参数如{'/'.join(missing)}均为未知"


def _match_raw_requirement(item: IndexedProduct, requirement: str) -> str | None:
    """在原文证据与描述子句中查找用户自由文本需求，有原文才算核验通过。"""
    lowered_req = requirement.casefold().strip()
    if not lowered_req:
        return None
    for quote in (*item.evidence_items, *item.description_clauses):
        if _contains_term(html.unescape(quote).casefold(), lowered_req):
            return quote
    return None


class ProductRecommender:
    """确定性、防幻觉售前选品推荐与横向对比引擎（纯 Python，零新增外部依赖）。"""

    def __init__(self, products: Sequence[StoredProduct]):
        self._indexed: tuple[IndexedProduct, ...] = tuple(_index_product(p) for p in products)
        self._by_id: dict[str, IndexedProduct] = {
            item.product.id.casefold(): item for item in self._indexed
        }
        self._known_brands: dict[str, str] = {}
        for item in self._indexed:
            self._known_brands.setdefault(item.brand_key, item.product.brand)

    @classmethod
    def from_json(cls, path: Path) -> ProductRecommender:
        """直接从本地商品 JSON 文件构建只读推荐索引。"""
        records = load_records(
            [path],
            StoredProduct,
            key=lambda row: row.id.casefold(),
            error="商品数据无法加载，请检查文件格式、必需字段与重复ID。",
        )
        return cls(list(records.values()))

    @classmethod
    def from_repository(cls, repository: JsonProductRepository) -> ProductRecommender:
        """复用既有 JsonProductRepository 已加载的只读商品列表，避免重复磁盘读取。"""
        return cls(repository._products)

    @property
    def product_count(self) -> int:
        return len(self._indexed)

    def get_indexed(self, product_id: str) -> IndexedProduct | None:
        return self._by_id.get(product_id.strip().casefold())

    def _infer_compare_models_from_text(self, query_text: str) -> list[str]:
        """当 query_text 明确表达多型号对比意图但未填 compare_models 时，尝试提取目录内型号。"""
        if not _RE_COMPARE_INTENT.search(query_text):
            return []
        for clause in re.split(r"[，。；！？!?]+", query_text):
            cleaned = re.sub(
                r"帮我|请问|一下|对比|比较|区别|差异|哪个好|哪款好|哪个合适|哪款合适|"
                r"哪个更适合|推荐|怎么样|有什么|看看|的|吗|呢",
                " ",
                clause,
            )
            parts = [
                seg.strip()
                for seg in re.split(
                    r"和|跟|与|还是|以及|\bvs\b|versus|/|、|,", cleaned, flags=re.I
                )
                if seg.strip()
            ]
            if len(parts) < 2 or len(parts) > 4:
                continue
            resolved_ids: set[str] = set()
            valid_parts: list[str] = []
            for part in parts:
                found = self._resolve_single_product(part)
                if found is None or found.product.id in resolved_ids:
                    valid_parts = []
                    break
                resolved_ids.add(found.product.id)
                valid_parts.append(part)
            if len(valid_parts) >= 2:
                return valid_parts
        return []

    def _resolve_single_product(self, target: str) -> IndexedProduct | None:
        """确定性地将单个商品ID、SKU、型号或品牌+型号解析为目录内唯一最佳商品。"""
        raw = target.strip()
        if not raw:
            return None
        key = raw.casefold()
        # 1. 精确 ID / model / source_sku
        if key in self._by_id:
            return self._by_id[key]
        for item in self._indexed:
            if key in {item.product.model.casefold(), item.product.source_sku.casefold()}:
                return item

        # 2. 品牌别名展开 + 词元子集匹配
        expanded = key
        for alias, (brand_key, _) in sorted(
            BRAND_ALIAS_LOOKUP.items(), key=lambda kv: -len(kv[0])
        ):
            if _contains_term(expanded, alias):
                expanded = re.sub(
                    re.escape(alias), f" {brand_key} ", expanded, flags=re.I
                )
        for alias, cat in sorted(CATEGORY_ALIASES.items(), key=lambda kv: -len(kv[0])):
            if re.search(r"[\u4e00-\u9fff]", alias) and alias in expanded:
                expanded = expanded.replace(alias, f" {cat} ")

        query_tokens = set(normalize(expanded).split())
        cat_filter = {CATEGORY_ALIASES[t] for t in query_tokens if t in CATEGORY_ALIASES}
        search_tokens = query_tokens - set(CATEGORY_ALIASES.keys())
        if not search_tokens:
            return None

        candidates: list[tuple[int, int, str, IndexedProduct]] = []
        for item in self._indexed:
            if cat_filter and item.product.category not in cat_filter:
                continue
            # 拒绝仅含品牌词而无具体型号/ID/SKU/商品特征词的目标（如"罗技鼠标"或"雷蛇"）
            if search_tokens <= set(item.brand_key.split()):
                continue
            if search_tokens <= item.searchable_tokens:
                model_tokens = set(normalize(item.product.model).split())
                exact_model_bonus = 2 if (search_tokens & model_tokens) else 0
                name_model_bonus = (
                    1
                    if any(
                        tok in normalize(item.product.name).split()
                        for tok in search_tokens
                        if tok != item.brand_key
                    )
                    else 0
                )
                candidates.append(
                    (
                        -(exact_model_bonus + name_model_bonus),
                        len(item.product.name),
                        item.product.id,
                        item,
                    )
                )
        if not candidates:
            return None
        candidates.sort(key=lambda row: (row[0], row[1], row[2]))
        return candidates[0][3]

    def _violates_hard_exclusions(
        self, item: IndexedProduct, constraints: ParsedPresalesConstraints
    ) -> bool:
        """品牌、连接方式、佩戴方式排除及明确拒绝非主动降噪属于硬约束，严格筛选与放宽兜底均不得违反。"""
        if constraints.excluded_brand_keys and item.brand_key in constraints.excluded_brand_keys:
            return True
        if constraints.excluded_connections:
            # 历史目录未记载连接方式时无法确认满足排除条件，不得将未标注款混入结果。
            if not item.connection_types:
                return True
            if any(conn in item.connection_types for conn in constraints.excluded_connections):
                return True
        if constraints.excluded_features:
            for ex_feat in constraints.excluded_features:
                if ex_feat in item.features:
                    return True
                if (
                    ex_feat in _WEAR_STYLE_FEATURES
                    and item.product.category == "headphones"
                    and item.form_factor is None
                ):
                    return True
        if constraints.exclude_non_anc and "active_noise_cancelling" not in item.features:
            return True
        return False

    def _matches_strict(
        self, item: IndexedProduct, constraints: ParsedPresalesConstraints
    ) -> bool:
        if self._violates_hard_exclusions(item, constraints):
            return False
        if constraints.category and item.product.category != constraints.category:
            return False
        if constraints.brand_key and item.brand_key != constraints.brand_key:
            return False
        for conn in constraints.connections:
            if conn not in item.connection_types:
                return False
        for feat in constraints.features:
            if feat not in item.features:
                return False
        if constraints.min_budget_usd is not None:
            if (
                item.historical_price_usd is None
                or item.historical_price_usd < constraints.min_budget_usd
            ):
                return False
        if constraints.max_budget_usd is not None:
            if (
                item.historical_price_usd is None
                or item.historical_price_usd > constraints.max_budget_usd
            ):
                return False
        if constraints.model_hint:
            hint_tokens = set(normalize(constraints.model_hint).split())
            if hint_tokens and not (hint_tokens <= item.searchable_tokens):
                return False

        # 如果用户除了品类外只提出了高风险未记载参数（如“静音鼠标”），则严格匹配必须具备该原文证据
        if not constraints.has_verifiable_preferences and (
            constraints.spec_traits or constraints.raw_unmatched_use_cases
        ):
            spec_ok = any(st in item.spec_traits for st in constraints.spec_traits)
            raw_ok = any(
                _match_raw_requirement(item, raw_req) is not None
                for raw_req in constraints.raw_unmatched_use_cases
            )
            if not (spec_ok or raw_ok):
                return False
        return True

    def _price_score_and_distance(
        self, price_usd: float | None, constraints: ParsedPresalesConstraints
    ) -> tuple[float, float]:
        min_b = constraints.min_budget_usd
        max_b = constraints.max_budget_usd
        if min_b is None and max_b is None:
            return 0.0, price_usd if price_usd is not None else 999999.0
        if price_usd is None:
            return -10.0, 999999.0

        if min_b is not None and max_b is not None:
            mid = (min_b + max_b) / 2.0
            span = max((max_b - min_b) / 2.0, 1.0)
            if min_b <= price_usd <= max_b:
                closeness = max(0.0, 1.0 - abs(price_usd - mid) / (span * 1.5))
                return 10.0 + 5.0 * closeness, abs(price_usd - mid)
            gap = (min_b - price_usd) if price_usd < min_b else (price_usd - max_b)
            return max(-25.0, -gap / max(mid, 10.0) * 15.0), gap

        if max_b is not None:
            if price_usd <= max_b:
                sweet_spot = max_b * 0.8
                closeness = max(0.0, 1.0 - abs(price_usd - sweet_spot) / max(max_b, 1.0))
                return 10.0 + 5.0 * closeness, abs(price_usd - sweet_spot)
            gap = price_usd - max_b
            return max(-25.0, -gap / max(max_b, 10.0) * 18.0), gap

        assert min_b is not None
        if price_usd >= min_b:
            target = min_b * 1.25
            closeness = max(0.0, 1.0 - abs(price_usd - target) / max(target, 1.0))
            return 10.0 + 5.0 * closeness, abs(price_usd - target)
        gap = min_b - price_usd
        return max(-25.0, -gap / max(min_b, 10.0) * 18.0), gap

    def _score_candidate(
        self, item: IndexedProduct, constraints: ParsedPresalesConstraints
    ) -> tuple[float, float]:
        score = 0.0
        if constraints.category and item.product.category == constraints.category:
            score += 30.0
        if constraints.brand_key and item.brand_key == constraints.brand_key:
            score += 25.0
        for conn in constraints.connections:
            if conn in item.connection_types:
                score += 20.0
        for feat in constraints.features:
            if feat in item.features:
                score += 18.0
                if feat == "noise_cancelling" and "active_noise_cancelling" in item.features:
                    score += 6.0
        for spec in constraints.spec_traits:
            if spec in item.spec_traits:
                score += 16.0
                if spec == "high_dpi" and item.dpi_max is not None and item.dpi_max >= 5000:
                    score += 4.0
        for raw_req in constraints.raw_unmatched_use_cases:
            if _match_raw_requirement(item, raw_req) is not None:
                score += 12.0

        price_bonus, price_dist = self._price_score_and_distance(
            item.historical_price_usd, constraints
        )
        score += price_bonus
        score += min(5.0, item.evidence_richness * 1.0)
        return round(score, 2), round(price_dist, 4)

    def _build_recommended_item(
        self,
        item: IndexedProduct,
        constraints: ParsedPresalesConstraints,
        score: float,
        *,
        relaxed_gaps: list[str] | None = None,
    ) -> RecommendedProductItem:
        reasons: list[str] = []
        quotes: list[str] = []
        unverified: list[str] = []

        def add_reason_with_evidence(label: str, trait_key: str) -> None:
            ev_list = item.trait_evidence.get(trait_key, ())
            if ev_list:
                for q in ev_list[:2]:
                    _append_unique(quotes, q)
                reasons.append(f"{label}（原文：{ev_list[0]}）")
            else:
                reasons.append(label)

        if constraints.brand_key and item.brand_key == constraints.brand_key:
            reasons.append(f"符合品牌要求：{item.product.brand}")
        if constraints.excluded_brand_displays:
            reasons.append(f"已排除品牌：{'、'.join(constraints.excluded_brand_displays)}")

        for conn in constraints.connections:
            if conn in item.connection_types:
                add_reason_with_evidence(f"支持{CONNECTION_LABELS[conn]}", conn)
        if constraints.excluded_connections:
            excluded_conn_labels = "、".join(
                CONNECTION_LABELS[c] for c in constraints.excluded_connections
            )
            reasons.append(f"已排除连接方式：{excluded_conn_labels}")
        if constraints.excluded_features:
            excluded_feat_labels = "、".join(
                FEATURE_LABELS[f] for f in constraints.excluded_features
            )
            reasons.append(f"已排除特性：{excluded_feat_labels}")

        for feat in constraints.features:
            if feat in item.features:
                if feat == "noise_cancelling" and "active_noise_cancelling" in item.features:
                    add_reason_with_evidence("具备主动降噪", "active_noise_cancelling")
                elif feat == "noise_cancelling":
                    add_reason_with_evidence(
                        "具备隔音/被动降噪设计（非主动降噪）", "noise_cancelling"
                    )
                else:
                    add_reason_with_evidence(f"符合{FEATURE_LABELS[feat]}", feat)

        # 核验用户请求的高风险参数（有原文才列为匹配，无原文必须明确写入 unverified_requirements）
        for spec in constraints.spec_traits:
            label, missing_msg, _ = SPEC_TRAIT_META[spec]
            if spec in item.spec_traits:
                if spec == "high_dpi" and item.dpi_max is not None:
                    add_reason_with_evidence(f"原文记载最高 {item.dpi_max} DPI", "high_dpi")
                else:
                    add_reason_with_evidence(f"原文记载支持{label}", spec)
            elif spec == "high_dpi" and item.dpi_max is not None:
                # 原文记载了DPI但低于3000，如实披露原文数值并列入未满足/待核实提示
                ev = item.trait_evidence.get("dpi", ())
                if ev:
                    _append_unique(quotes, ev[0])
                _append_unique(
                    unverified,
                    f"高DPI（原文仅记载 {item.dpi_max} DPI，未达到高DPI门槛，请按实际需求核对）",
                )
            else:
                _append_unique(unverified, f"{label}（{missing_msg}）")

        for raw_req in constraints.raw_unmatched_use_cases:
            quote = _match_raw_requirement(item, raw_req)
            if quote is not None:
                _append_unique(quotes, quote)
                reasons.append(f"原文提及「{raw_req}」（原文：{quote}）")
            else:
                _append_unique(
                    unverified, f"{raw_req}（商品历史资料未记载该特性，无法确认）"
                )

        # 预算贴合理由
        if (
            item.historical_price_usd is not None
            and (constraints.min_budget_usd is not None or constraints.max_budget_usd is not None)
        ):
            in_min = (
                constraints.min_budget_usd is None
                or item.historical_price_usd >= constraints.min_budget_usd
            )
            in_max = (
                constraints.max_budget_usd is None
                or item.historical_price_usd <= constraints.max_budget_usd
            )
            if in_min and in_max:
                reasons.append(
                    f"2016年历史参考价 {item.historical_price_usd:.2f} USD 在目标预算区间内"
                )

        # 若无显式特性命中（例如纯品牌+预算查询），补充该商品自身真实原文亮点作为依据
        if not quotes:
            for ev in item.evidence_items[:2]:
                _append_unique(quotes, ev)
            if not quotes and item.description_clauses:
                _append_unique(quotes, item.description_clauses[0])
        if not reasons:
            if quotes:
                reasons.append(f"目录原文特性：{quotes[0]}")
            else:
                reasons.append(f"属于{item.product.category_name}类历史目录商品")

        price_display, cny_approx = _format_historical_price(
            item.historical_price_usd, show_cny_approx=constraints.used_cny_conversion
        )

        return RecommendedProductItem(
            product_id=item.product.id,
            brand=item.product.brand,
            name=item.product.name,
            model=item.product.model,
            category=item.product.category,
            category_name=item.product.category_name,
            form_factor=item.form_factor,
            form_factor_display=item.form_factor_display,
            historical_price_usd=item.historical_price_usd,
            historical_price_cny_approx=cny_approx,
            historical_price_display=price_display,
            matched_reasons=reasons,
            evidence_quotes=quotes,
            unverified_requirements=unverified,
            relaxed_gaps=list(relaxed_gaps or ()),
            known_specs_summary=_build_known_specs_summary(item),
            unknown_specs_notice=_build_unknown_specs_notice(item),
            score=score,
        )

    def _diagnose_unmet_constraints(
        self, constraints: ParsedPresalesConstraints
    ) -> list[str]:
        unmet: list[str] = []
        if constraints.unsupported_category and constraints.category is None:
            return [
                f"当前商品目录仅收录耳机、鼠标、键盘三类历史商品，未收录「{constraints.unsupported_category}」品类。"
            ]

        cat_pool = [
            item
            for item in self._indexed
            if constraints.category is None or item.product.category == constraints.category
        ]
        eligible_pool = [
            item for item in cat_pool if not self._violates_hard_exclusions(item, constraints)
        ]
        cat_label = (
            CATEGORY_DISPLAY_NAMES[constraints.category] if constraints.category else "商品"
        )

        if constraints.brand_key and constraints.brand_key in constraints.excluded_brand_keys:
            unmet.append(
                f"品牌条件冲突：同时要求并排除了「{constraints.brand_display}」，已严格执行排除规则"
            )
        conflict_conns = [
            CONNECTION_LABELS[c]
            for c in constraints.connections
            if c in constraints.excluded_connections
        ]
        if conflict_conns:
            unmet.append(
                f"连接方式条件冲突：同时要求并排除了「{'、'.join(conflict_conns)}」，已严格执行排除规则"
            )
        conflict_feats = [
            FEATURE_LABELS[f]
            for f in constraints.features
            if f in constraints.excluded_features
        ]
        if conflict_feats:
            unmet.append(
                f"特性条件冲突：同时要求并排除了「{'、'.join(conflict_feats)}」，已严格执行排除规则"
            )

        if cat_pool and not eligible_pool:
            ex_parts: list[str] = []
            if constraints.excluded_brand_displays:
                ex_parts.append(f"品牌「{'、'.join(constraints.excluded_brand_displays)}」")
            if constraints.excluded_connections:
                ex_parts.append(
                    "连接方式「"
                    + "、".join(CONNECTION_LABELS[c] for c in constraints.excluded_connections)
                    + "」"
                )
            if constraints.excluded_features:
                ex_parts.append(
                    "特性「"
                    + "、".join(FEATURE_LABELS[f] for f in constraints.excluded_features)
                    + "」"
                )
            if constraints.exclude_non_anc:
                ex_parts.append("非主动降噪/仅被动隔音款式")
            ex_desc = "和".join(ex_parts) if ex_parts else "指定排除项"
            unmet.append(f"在严格排除{ex_desc}后，历史目录中已无可选的{cat_label}")
            return unmet

        if constraints.brand_key:
            brand_hits = [i for i in eligible_pool if i.brand_key == constraints.brand_key]
            if not brand_hits:
                all_brand_hits = [
                    i for i in self._indexed if i.brand_key == constraints.brand_key
                ]
                if not all_brand_hits:
                    unmet.append(f"历史目录中未收录品牌「{constraints.brand_display}」的商品")
                else:
                    unmet.append(
                        f"历史目录中未收录品牌「{constraints.brand_display}」的{cat_label}"
                    )

        for conn in constraints.connections:
            if not any(conn in i.connection_types for i in eligible_pool):
                unmet.append(f"历史目录中的{cat_label}均未记载「{CONNECTION_LABELS[conn]}」证据")

        for feat in constraints.features:
            if not any(feat in i.features for i in eligible_pool):
                unmet.append(f"历史目录中的{cat_label}均未记载「{FEATURE_LABELS[feat]}」证据")

        if not constraints.has_verifiable_preferences:
            for spec in constraints.spec_traits:
                label, _, _ = SPEC_TRAIT_META[spec]
                if not any(spec in i.spec_traits for i in eligible_pool):
                    unmet.append(
                        f"历史目录中的{cat_label}均未记载「{label}」相关参数，无法确认是否满足"
                    )
            for raw_req in constraints.raw_unmatched_use_cases:
                if not any(_match_raw_requirement(i, raw_req) is not None for i in eligible_pool):
                    unmet.append(f"历史目录中的{cat_label}均未记载「{raw_req}」相关证据")

        priced = [
            i.historical_price_usd for i in eligible_pool if i.historical_price_usd is not None
        ]
        if priced:
            min_avail, max_avail = min(priced), max(priced)
            if constraints.max_budget_usd is not None and constraints.max_budget_usd < min_avail:
                unmet.append(
                    f"目标预算上限 {constraints.max_budget_usd:.2f} USD 低于同类最低"
                    f"2016年历史参考价（{min_avail:.2f} USD）"
                )
            if constraints.min_budget_usd is not None and constraints.min_budget_usd > max_avail:
                unmet.append(
                    f"目标预算下限 {constraints.min_budget_usd:.2f} USD 高于同类最高"
                    f"2016年历史参考价（{max_avail:.2f} USD）"
                )

        if not unmet:
            parts: list[str] = []
            if constraints.brand_display:
                parts.append(f"品牌={constraints.brand_display}")
            if constraints.excluded_brand_displays:
                parts.append(f"排除品牌={'、'.join(constraints.excluded_brand_displays)}")
            for conn in constraints.connections:
                parts.append(f"连接={CONNECTION_LABELS[conn]}")
            if constraints.excluded_connections:
                parts.append(
                    "排除连接="
                    + "、".join(CONNECTION_LABELS[c] for c in constraints.excluded_connections)
                )
            for feat in constraints.features:
                parts.append(f"特性={FEATURE_LABELS[feat]}")
            if constraints.excluded_features:
                parts.append(
                    "排除特性="
                    + "、".join(FEATURE_LABELS[f] for f in constraints.excluded_features)
                )
            if constraints.min_budget_usd is not None or constraints.max_budget_usd is not None:
                lo = (
                    f"{constraints.min_budget_usd:.2f}"
                    if constraints.min_budget_usd is not None
                    else "0"
                )
                hi = (
                    f"{constraints.max_budget_usd:.2f}"
                    if constraints.max_budget_usd is not None
                    else "不限"
                )
                parts.append(f"2016历史参考价={lo}~{hi} USD")
            if constraints.model_hint:
                parts.append(f"型号关键词={constraints.model_hint}")
            combo = "、".join(parts) if parts else "当前组合条件"
            unmet.append(f"历史目录中未找到同时满足「{combo}」的{cat_label}")
        return unmet

    def _compute_relaxed_gaps(
        self, item: IndexedProduct, constraints: ParsedPresalesConstraints
    ) -> list[str]:
        gaps: list[str] = []
        if constraints.brand_key and item.brand_key != constraints.brand_key:
            gaps.append(
                f"放宽了品牌条件：期望「{constraints.brand_display}」，该款为「{item.product.brand}」"
            )
        for conn in constraints.connections:
            if conn not in item.connection_types:
                gaps.append(
                    f"放宽了连接方式条件：资料未记载「{CONNECTION_LABELS[conn]}」证据"
                )
        for feat in constraints.features:
            if feat not in item.features:
                gaps.append(f"放宽了特性条件：资料未记载「{FEATURE_LABELS[feat]}」证据")
        if (
            constraints.max_budget_usd is not None
            and item.historical_price_usd is not None
            and item.historical_price_usd > constraints.max_budget_usd
        ):
            gaps.append(
                f"放宽了预算上限：期望 ≤ {constraints.max_budget_usd:.2f} USD，"
                f"该款2016年历史参考价为 {item.historical_price_usd:.2f} USD"
            )
        if (
            constraints.min_budget_usd is not None
            and item.historical_price_usd is not None
            and item.historical_price_usd < constraints.min_budget_usd
        ):
            gaps.append(
                f"放宽了预算下限：期望 ≥ {constraints.min_budget_usd:.2f} USD，"
                f"该款2016年历史参考价为 {item.historical_price_usd:.2f} USD"
            )
        for spec in constraints.spec_traits:
            if spec not in item.spec_traits:
                label, _, _ = SPEC_TRAIT_META[spec]
                gaps.append(f"历史资料未记载「{label}」参数，已作为近似候选提供参考")
        for raw_req in constraints.raw_unmatched_use_cases:
            if _match_raw_requirement(item, raw_req) is None:
                gaps.append(f"历史资料未记载「{raw_req}」特性，已作为近似候选提供参考")
        if constraints.model_hint:
            hint_tokens = set(normalize(constraints.model_hint).split())
            if hint_tokens and not (hint_tokens <= item.searchable_tokens):
                gaps.append(
                    f"放宽了型号条件：目录中未找到型号「{constraints.model_hint}」，已提供同类近似参考"
                )
        if not gaps:
            gaps.append("组合条件已做近似放宽")
        return gaps

    def _build_compare_result(
        self,
        query: PresalesRecommendQuery,
        constraints: ParsedPresalesConstraints,
    ) -> PresalesRecommendationResult:
        resolved: list[IndexedProduct] = []
        seen_ids: set[str] = set()
        unresolved: list[str] = []

        for target in constraints.compare_models:
            found = self._resolve_single_product(target)
            if found is None:
                unresolved.append(target)
            elif found.product.id not in seen_ids:
                seen_ids.add(found.product.id)
                resolved.append(found)

        decision = decide_presales_action(
            query,
            resolved_compare_count=len(resolved),
            parsed=constraints,
            known_brands=self._known_brands,
        )

        if decision.action != "compare":
            unmet = [
                f"在历史目录中仅匹配到 {len(resolved)} 款不同商品，"
                "至少需要 2 款已收录商品才能进行横向对比。"
            ]
            if unresolved:
                unmet.append(f"未能匹配到的型号：{'、'.join(unresolved)}")
            fallback_items = [
                self._build_recommended_item(
                    item,
                    constraints,
                    score=100.0,
                    relaxed_gaps=["仅匹配到单款已收录商品，暂无法构成横向对比，以下仅列出已找到型号的原文资料"],
                )
                for item in resolved
            ]
            return PresalesRecommendationResult(
                action="no_match_relaxed",
                summary="未能匹配到至少2款目录内商品，无法完成横向对比；未捏造缺失型号的参数。",
                candidates=fallback_items,
                unresolved_compare_models=unresolved,
                unmet_constraints=unmet,
                applied_constraints=constraints.applied_constraints_dict,
                budget_conversion_note=constraints.budget_note,
            )

        # 按单个 product_id 严格隔离每个维度的取值，绝不跨型号混合参数
        candidates = [
            self._build_recommended_item(item, constraints, score=100.0 - idx)
            for idx, item in enumerate(resolved)
        ]

        def conn_cell(item: IndexedProduct) -> str:
            snippets: list[str] = []
            for conn in ("bluetooth", "wireless", "wired"):
                for q in item.trait_evidence.get(conn, ()):
                    _append_unique(snippets, q)
            group_ev = item.product.evidence_groups.get("连接方式")
            if group_ev:
                for q in group_ev.evidence:
                    _append_unique(snippets, q)
            if snippets:
                return "；".join(snippets[:3])
            return "历史资料未明确记载连接方式（空分组不能据此判定不支持）"

        def features_cell(item: IndexedProduct) -> str:
            parts: list[str] = []
            for feat in sorted(item.features):
                ev = item.trait_evidence.get(feat, ())
                if ev:
                    parts.append(f"{FEATURE_LABELS[feat]}（{ev[0]}）")
                else:
                    parts.append(FEATURE_LABELS[feat])
            if item.dpi_max is not None:
                parts.append(f"DPI记录（最高 {item.dpi_max} DPI）")
            if parts:
                return "；".join(parts[:5])
            return _build_known_specs_summary(item)

        def unknown_cell(item: IndexedProduct) -> str:
            empty_groups = [
                name for name, grp in item.product.evidence_groups.items() if not grp.evidence
            ]
            base = _build_unknown_specs_notice(item)
            if empty_groups:
                return f"{base}；未归类证据分组：{'、'.join(empty_groups)}（不代表不支持）"
            return base

        rows = [
            ComparisonRow(
                dimension="商品名称与型号",
                values={
                    item.product.id: f"{item.product.name}（型号：{item.product.model}）"
                    for item in resolved
                },
            ),
            ComparisonRow(
                dimension="品牌",
                values={item.product.id: item.product.brand for item in resolved},
            ),
            ComparisonRow(
                dimension="品类",
                values={item.product.id: item.product.category_name for item in resolved},
            ),
            *(
                [
                    ComparisonRow(
                        dimension="佩戴方式（原目录依据）",
                        values={
                            item.product.id: (
                                item.form_factor_display
                                if item.product.category == "headphones"
                                and item.form_factor_display
                                else "非耳机品类（不适用）"
                            )
                            for item in resolved
                        },
                    )
                ]
                if any(item.product.category == "headphones" for item in resolved)
                else []
            ),
            ComparisonRow(
                dimension="2016年历史参考价",
                values={
                    item.product.id: _format_historical_price(
                        item.historical_price_usd,
                        show_cny_approx=constraints.used_cny_conversion,
                    )[0]
                    for item in resolved
                },
            ),
            ComparisonRow(
                dimension="连接方式（原文证据）",
                values={item.product.id: conn_cell(item) for item in resolved},
            ),
            ComparisonRow(
                dimension="核心特性（原文证据）",
                values={item.product.id: features_cell(item) for item in resolved},
            ),
            ComparisonRow(
                dimension="已知参数摘要",
                values={item.product.id: _build_known_specs_summary(item) for item in resolved},
            ),
            ComparisonRow(
                dimension="未记载/未知字段",
                values={item.product.id: unknown_cell(item) for item in resolved},
            ),
        ]

        summary = f"已完成 {len(resolved)} 款商品的按型号隔离横向对比（均基于2016年历史目录原文）。"
        if unresolved:
            summary += f" 另有 {len(unresolved)} 款未在目录中匹配到：{'、'.join(unresolved)}。"

        return PresalesRecommendationResult(
            action="compare",
            summary=summary,
            candidates=candidates,
            comparison_rows=rows,
            unresolved_compare_models=unresolved,
            applied_constraints=constraints.applied_constraints_dict,
            total_strict_matches=len(resolved),
            budget_conversion_note=constraints.budget_note,
        )

    def recommend(self, query: PresalesRecommendQuery) -> PresalesRecommendationResult:
        """执行售前多约束澄清、推荐、对比或透明放宽兜底。"""
        effective_query = query
        if not query.compare_models and query.query_text:
            inferred_compare = self._infer_compare_models_from_text(query.query_text)
            if inferred_compare:
                effective_query = query.model_copy(update={"compare_models": inferred_compare})

        constraints = parse_presales_constraints(
            effective_query, known_brands=self._known_brands
        )

        # 1. 先检查无需检索即可决定的路径（clarify / compare / unsupported category）
        pre_decision = decide_presales_action(
            effective_query, parsed=constraints, known_brands=self._known_brands
        )

        if pre_decision.action == "compare":
            return self._build_compare_result(effective_query, constraints)

        if pre_decision.action == "clarify":
            return PresalesRecommendationResult(
                action="clarify",
                summary="需求条件尚不具体，先做一轮简短澄清后再按原文资料精准筛选。",
                clarifying_question=pre_decision.clarifying_question,
                clarifying_slots=pre_decision.clarifying_slots,
                candidates=[],
                applied_constraints=constraints.applied_constraints_dict,
                budget_conversion_note=constraints.budget_note,
            )

        if constraints.unsupported_category and constraints.category is None:
            unmet = self._diagnose_unmet_constraints(constraints)
            return PresalesRecommendationResult(
                action="no_match_relaxed",
                summary=unmet[0],
                candidates=[],
                unmet_constraints=unmet,
                applied_constraints=constraints.applied_constraints_dict,
                budget_conversion_note=constraints.budget_note,
            )

        # 2. 严格约束过滤与确定性排序
        strict_matches = [
            item for item in self._indexed if self._matches_strict(item, constraints)
        ]
        decision = decide_presales_action(
            effective_query,
            strict_match_count=len(strict_matches),
            parsed=constraints,
            known_brands=self._known_brands,
        )

        if decision.action == "recommend":
            scored = [
                (*self._score_candidate(item, constraints), item.product.id, item)
                for item in strict_matches
            ]
            scored.sort(key=lambda row: (-row[0], row[1], row[2]))
            effective_limit = effective_query.limit
            if (
                effective_limit == 3
                and 3 < len(strict_matches) <= 5
                and (
                    constraints.open_preference
                    or (
                        constraints.category == "headphones"
                        and "active_noise_cancelling" in constraints.features
                        and not any(f in _WEAR_STYLE_FEATURES for f in constraints.features)
                    )
                )
            ):
                effective_limit = len(strict_matches)
            top = scored[:effective_limit]
            candidates = [
                self._build_recommended_item(item, constraints, score=score)
                for score, _, _, item in top
            ]
            summary = (
                f"在2016年历史目录中找到 {len(strict_matches)} 款严格符合条件的商品，"
                f"已按原文证据匹配度与历史参考价贴合度展示前 {len(candidates)} 款。"
            )
            return PresalesRecommendationResult(
                action="recommend",
                summary=summary,
                candidates=candidates,
                applied_constraints=constraints.applied_constraints_dict,
                total_strict_matches=len(strict_matches),
                budget_conversion_note=constraints.budget_note,
            )

        # 3. 无严格匹配 -> 透明放宽（no_match_relaxed），绝不编造参数且绝不违背排除硬约束
        unmet_constraints = self._diagnose_unmet_constraints(constraints)
        relaxed_pool = [
            item
            for item in self._indexed
            if (constraints.category is None or item.product.category == constraints.category)
            and not self._violates_hard_exclusions(item, constraints)
        ]
        if not relaxed_pool:
            summary = (
                "严格遵守您的排除条件后，2016年历史目录中没有可推荐的候选商品；"
                "已列出未满足的具体约束，未推荐您明确排除的品牌或连接方式。"
            )
            return PresalesRecommendationResult(
                action="no_match_relaxed",
                summary=summary,
                candidates=[],
                unmet_constraints=unmet_constraints,
                applied_constraints=constraints.applied_constraints_dict,
                total_strict_matches=0,
                budget_conversion_note=constraints.budget_note,
            )
        scored_relaxed = [
            (*self._score_candidate(item, constraints), item.product.id, item)
            for item in relaxed_pool
        ]
        scored_relaxed.sort(key=lambda row: (-row[0], row[1], row[2]))
        relaxed_limit = min(effective_query.limit, 3)
        relaxed_candidates = [
            self._build_recommended_item(
                item,
                constraints,
                score=score,
                relaxed_gaps=self._compute_relaxed_gaps(item, constraints),
            )
            for score, _, _, item in scored_relaxed[:relaxed_limit]
        ]
        summary = (
            "未找到严格满足全部条件的商品；已列出未满足的具体约束，"
            f"并透明放宽部分条件提供 {len(relaxed_candidates)} 款最接近的2016年历史目录参考候选。"
        )
        return PresalesRecommendationResult(
            action="no_match_relaxed",
            summary=summary,
            candidates=relaxed_candidates,
            unmet_constraints=unmet_constraints,
            applied_constraints=constraints.applied_constraints_dict,
            total_strict_matches=0,
            budget_conversion_note=constraints.budget_note,
        )
