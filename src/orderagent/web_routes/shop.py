"""商城、聊天、会话历史与遗忘记忆路由（从 web.py 纯移动拆分，使用官方 FastAPI APIRouter）。"""

import json
import logging
import re
import time
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langsmith import tracing_context
from pydantic import BaseModel, ConfigDict, Field

from orderagent.evaluation.runner import Collector
from orderagent.integrations.handoff import HandoffResponse
from orderagent.repositories.chat_repository import ChatConflict
from orderagent.repositories.product_recommender import (
    CANONICAL_BRAND_ALIASES,
    canonicalize_brand_key,
    query_excludes_non_anc,
    query_requires_active_noise_cancelling,
)
from orderagent.web_routes import (
    COOKIE_NAME,
    BrowserSession,
    LoginRequest,
    WebRuntime,
    acquire_or_conflict,
    is_cross_site,
)
from orderagent.web_routes.diagnostics import (
    MEMORY_DIAGNOSTIC_FIELDS,
    MODEL_OUTPUT_FIELDS,
    ORDER_SOURCE_FIELDS,
    TOOL_EXECUTION_FIELDS,
    error_metadata,
    event_fields,
    summarize_quality_decision,
    summarize_rag,
    summarize_steps,
)

MAX_ORDER_CARDS = 3
MAX_PRODUCT_CARDS = 2
MAX_CATALOG_HIGHLIGHTS = 6

_GENERIC_PRODUCT_CATEGORY_RE = re.compile(
    r"\b(?:headphones?|headsets?|earbuds?|earphones?|mouse|mice|keyboards?)\b"
    r"|\b(?:for|with)\b.*$",
    re.I,
)
_GENERIC_STEM_NOISE_RE = re.compile(
    r"\b(?:wireless|wired|bluetooth|usb|optical|laser|stereo|gaming|hands[- ]free|"
    r"over[- ](?:the[- ])?ear|in[- ]ear|on[- ](?:the[- ])?ear|earbud(?:s)?|earphone(?:s)?|"
    r"headphone(?:s)?|headset(?:s)?|mouse|mice|keyboard(?:s)?|bluetrack|portable|compact|"
    r"mini|mobile|ergonomic|mechanical|backlit|rgb|illuminated|rechargeable|"
    r"noise[- ]cancel(?:l)?(?:ing|ation)|high|performance|professional|studio|"
    r"monitor(?:ing)?|communicator|adapter)\b|"
    r"\b(?:for|with)\b.*$",
    re.I,
)
_GENERIC_STEM_STOPWORDS = frozenset(
    {
        "pro",
        "max",
        "air",
        "one",
        "plus",
        "black",
        "white",
        "gray",
        "grey",
        "blue",
        "red",
        "green",
        "silver",
        "gold",
        "pink",
        "purple",
        "orange",
        "yellow",
        "clear",
        "edition",
        "series",
        "audio",
        "sound",
        "bass",
        "touch",
        "comfort",
        "classic",
        "essential",
    }
)
_GENERIC_BRAND_FIRST_WORD_STOPWORDS = frozenset(
    {
        "blue",
        "seal",
        "life",
        "sound",
        "audio",
        "outdoor",
        "silver",
        "american",
        "ultimate",
        "monster",
        "digital",
        "creative",
        "general",
        "direct",
        "modern",
        "urban",
        "mobile",
        "active",
        "power",
        "smart",
        "super",
        "ultra",
    }
)
_RE_POSITIVE_REC_CUE = re.compile(
    r"(?:为您推荐|为你推荐|推荐您|推荐你|给您推荐|给你推荐|只推荐|推荐以下|重点看|建议选|可以考虑|符合(?:您|你)?(?:的)?要求)",
    re.I,
)
_RE_EXCLUSION_HEADER = re.compile(
    r"(?:不推荐|不予推荐|不做推荐|暂不推荐|未推荐|不建议|不列入推荐|未列入推荐|"
    r"已排除|排除了?|剔除了?|不符合|不满足|以下.*不.*推荐)",
    re.I,
)
_RE_POSITIVE_HEADER_AFTER_EXCLUSION = re.compile(
    r"(?:为您推荐|为你推荐|推荐您|推荐你|给您推荐|给你推荐|只推荐|推荐以下|重点看|建议选|"
    r"可以考虑|(?:目前|当前|这里|共)?有\s*(?:\d+|两|三|四|几)\s*款|"
    r"找到\s*(?:\d+|两|三|四|几)\s*款|筛(?:选)?出\s*(?:\d+|两|三|四|几)\s*款|"
    r"(?<!不)符合(?:您|你)?(?:的)?(?:要求|条件|需求)|"
    r"(?<!不)满足(?:您|你)?(?:的)?(?:要求|条件|需求)|"
    r"可选(?:的)?(?:型号|款式|耳机|鼠标|键盘)?(?:有|如下)|"
    r"[，,；;。][^：:]{0,16}(?:以下|下面|如下|这)\s*(?:\d+|两|三|四|几)\s*款)",
    re.I,
)
_RE_PREFIX_EXCLUSION = re.compile(
    r"(?:不推荐|不予推荐|不做推荐|暂不推荐|未推荐|不建议(?:购买|选择|入手|考虑|推荐)?|"
    r"不列入推荐|未列入推荐|不纳入推荐|未纳入推荐|排除(?:了)?|已排除|先排除|"
    r"剔除(?:了)?|去掉(?:了)?|过滤掉(?:了)?|筛掉(?:了)?|筛除(?:了)?|"
    r"(?<![a-z])(?:not\s+recommend(?:ed|ing)?|exclud(?:ed|ing|e))(?![a-z]))"
    r"[\s：:以下如下这那该款只个副把台0-9、，,和与及或以及/（）()的]*(?:一款|型号|耳机|鼠标|键盘)?[\s是为你]*$",
    re.I,
)
_RE_POST_EXCLUSION_STRONG = re.compile(
    r"(?:不推荐|不予推荐|不做推荐|暂不推荐|未推荐|不建议)"
    r"(?:优先|重点|首选)?"
    r"(?:该款|这款|此款|它|其|该型号|该耳机|该鼠标|该键盘|购买|选择|入手|考虑|使用|作为推荐)?"
    r"(?=\s*(?:$|[，,。！？!?;；）)\r\n]))|"
    r"(?:不列入推荐|未列入推荐|不纳入推荐|未纳入推荐|不作推荐|不作为推荐|不计入推荐|不算在推荐|不适合推荐)|"
    r"(?:已|予以|先|直接|因此|所以|故|将(?:其|该款|这款|它)|把(?:它|该款|这款))?"
    r"(?:排除|剔除|过滤掉|筛掉|筛除)(?:了)?(?:该款|这款|此款|它|其|该型号|该耳机|该鼠标|该键盘)?"
    r"(?=\s*(?:$|[，,。！？!?;；）)\r\n]))|"
    r"排除在[^\n，,。！？!?;；]{0,12}外|"
    r"(?:不符合|不满足)(?:您|你|用户)?(?:所)?(?:说|提|要)?(?:的)?"
    r"(?:[“「\"][^”」\"]{0,24}[”」\"])(?:的?(?:要求|条件|需求|标准|限制))?|"
    r"(?:不符合|不满足)(?:您|你|用户)?(?:的)?(?:[“「\"][^”」\"]{0,24}[”」\"])?(?:的)?"
    r"(?:必须)?(?:主动降噪|降噪|预算|有线|无线|蓝牙|头戴|入耳|机械|品牌|筛选|全部)?(?:的)?"
    r"(?:要求|条件|需求|标准|限制)|"
    r"(?:按(?:您|你|用户)?(?:的)?(?:要求|条件|需求)[^，,。！？!?;；\r\n]{0,6})?"
    r"(?:不合适|不适用|不适合)(?=\s*(?:$|[，,。！？!?;；）)\r\n]))|"
    r"(?:列出|列出来|放出来|提到)?仅(?:作|作为|供)对比|"
    r"(?:无|缺少|缺乏|没有|并未|尚未)(?:明确)?(?:的)?主动降噪(?:的)?(?:依据|证据|记载|记录|标注|说明)|"
    r"(?:未|没有|无)明确(?:标注|标明|记载|写明)?主动降噪|"
    r"(?<!并非)(?<!不是)(?<!不属)(?<!绝)非主动降噪|"
    r"(?<!非)(?<!不是)(?<!并非)(?<!不只)(?<!不仅)(?<!而非)"
    r"(?:仅有|只有|仅支持|只支持|仅带|只带|(?:资料|原文|目录)?里?(?:仅|只)(?:写了?|标注了?|标明了?|记载了?|提到))"
    r"(?:[“「\"])?(?:(?:sound[\s-]*isolat(?:ing|ion)|noise[\s-]*isolat(?:ing|ion))\s*)?"
    r"(?:(?:物理|被动)(?:隔音|降噪)|隔音)|"
    r"(?<!非)(?<!不是)(?<!并非)(?<!不只)(?<!不仅)(?<!而非)"
    r"(?:属于|仅为|仅是|只是|仅靠|只靠|光靠)(?:[“「\"])?(?:物理|被动)(?:隔音|降噪)|"
    r"(?:物理|被动)(?:隔音|降噪)"
    r"(?:而非|而不是|[，,（(]\s*(?:非|不是|无|没有|未标注|缺少)主动降噪)|"
    r"(?:不太符合|不完全符合|(?:要求|条件)对不上|对不上(?:您|你)?(?:的)?(?:要求|条件)|"
    r"只能算凑数|凑数候选|不算推荐|不作推荐|不建议按降噪入手)|"
    r"(?<![a-z])(?:not\s+recommended|excluded\s+from|does\s+not\s+meet|doesn['’]t\s+meet)(?![a-z])",
    re.I,
)
_RE_POST_EXCLUSION_NON_RELAXED = re.compile(
    r"(?<!并非)(?<!不是)(?:不是|并非|非|不算|不属于|不支持|没有|无|不具备|缺少)主动降噪|"
    r"(?:未|没|没有)(?:明确)?(?:记载|标注|标明|写明|记录)主动降噪|"
    r"(?<!不是)(?<!并非)(?<!非)(?:属于|仅为|仅是|只是|只有|只标注了?|只写了?)(?:[“「\"])?"
    r"(?:被动(?:隔音|降噪)|隔音\s*/\s*sound\s*isolat|sound\s*isolat)|"
    r"被动(?:隔音|降噪)(?:而非|而不是|[，,]非|[，,]不是)主动降噪|"
    r"(?<![a-z])not\s+active\s+noise[\s-]*cancel",
    re.I,
)
_RE_SUMMARY_LINE_START = re.compile(
    r"^\s*(?:提示|注意|说明|提醒|总结|综上|补充|备注|需要说明|几点说明|另外|以上|"
    r"这几款|这两款|这\d+款|如果|您如果|你如果|需要的话|想戴|偏入耳|"
    r"⚠️\s*(?:提示|注意|说明|提醒|总结|综上|补充|备注|以上|这几款|这两款|这\d+款|所列|价格|以下价格))",
    re.I,
)
_RE_ITEM_DETAIL_CONTINUATION = re.compile(
    r"^\s*[-*•·⚠️\s]*(?:未满足的条件|2016\s*年?历史参考价|历史参考价|佩戴方式|主动降噪|"
    r"无主动降噪|缺少主动降噪|没有主动降噪|未记载|未明确标注|原文|资料)",
    re.I,
)
_RE_CANCEL_OR_RELAX_ANC = re.compile(
    r"(?:不要|不需要|不用|别推荐|别给我推荐|排除|不想要|非|不是)"
    r"(?:带|支持|具备|是)?(?:真正?的?)?(?:主动降噪|主动消噪|(?<![a-z0-9])anc(?![a-z0-9]))|"
    r"(?:不一定|不必|不用|不必须)(?:要|带|有)?(?:真正?的?)?(?:主动降噪|主动消噪|(?<![a-z0-9])anc(?![a-z0-9]))|"
    r"(?:被动隔音|普通隔音|纯隔音|普通降噪|光隔音)(?:也|就)(?:行|可以|够了)",
    re.I,
)
_RE_KEEP_NC_REQUIREMENT = re.compile(
    r"(?:降噪|消噪|(?<![a-z0-9])anc(?![a-z0-9]))[^，,。！？!?;；]{0,6}"
    r"(?:还得有|还要有|还得要|不能少|别变|不变|别去掉|保留|必须|一定要)|"
    r"(?:保留|还得有|还要有|必须有|一定要有)[^，,。！？!?;；]{0,4}"
    r"(?:降噪|消噪|(?<![a-z0-9])anc(?![a-z0-9]))",
    re.I,
)


@dataclass(frozen=True)
class _ProductCardEvent:
    """内部商品卡片事件，保留供本轮卡片一致性校验使用的只读元信息，不输出给前端。"""

    batch_id: int
    card: dict | None
    applied_category_name: str | None
    action: str | None
    applied_features: tuple[str, ...]
    candidate_reasons: dict[str, tuple[str, ...]]
    candidate_relaxed_gaps: dict[str, tuple[str, ...]]


def _message_text(message) -> str:
    """统一读取官方 LangChain 消息文本，兼容字符串与内容块列表。"""
    text = getattr(message, "text", None)
    if isinstance(text, str):
        return text
    content = getattr(message, "content", None)
    return content if isinstance(content, str) else ""


def _compile_phrase_pattern(
    phrase: str, *, allow_compact_cn: bool = False
) -> re.Pattern[str] | None:
    cleaned = re.sub(r"\s+", " ", phrase).strip()
    if not cleaned:
        return None
    parts = [re.escape(seg) for seg in re.split(r"[\s-]+", cleaned) if seg]
    if not parts:
        return None
    joiner = r"[\s-]*" if allow_compact_cn else r"[\s-]+"
    body = joiner.join(parts)
    prefix = r"(?<![a-z0-9])" if re.match(r"[a-z0-9]", cleaned[0], re.I) else ""
    suffix = r"(?![a-z0-9])" if re.match(r"[a-z0-9]", cleaned[-1], re.I) else ""
    return re.compile(f"{prefix}{body}{suffix}", re.I)


def _extract_name_stems(name: str) -> tuple[str, str, str]:
    """从 '<Brand> - <Title> [- <Color>]' 提取 (middle, middle_no_cat, stem)。"""
    parts = [re.sub(r"[™®©]", "", seg).strip() for seg in name.split(" - ") if seg.strip()]
    middle = parts[1] if len(parts) >= 2 else (parts[0] if parts else "")
    middle_no_cat = re.sub(r"\s+", " ", _GENERIC_PRODUCT_CATEGORY_RE.sub(" ", middle)).strip(" -")
    stem = re.sub(r"\s+", " ", _GENERIC_STEM_NOISE_RE.sub(" ", middle)).strip(" -")
    return middle, middle_no_cat, stem


def _build_product_matchers(
    products: list[dict],
) -> tuple[dict[str, list[tuple[int, re.Pattern[str]]]], dict[str, set[str]]]:
    """为卡片内每款商品构造分层正则（tier 3=精确ID/型号/全名，2=品牌+型号干，1=卡内唯一品牌）。"""
    brand_keys = [
        canonicalize_brand_key(re.sub(r"[™®©]", "", str(p.get("brand") or "")).strip())
        for p in products
    ]
    brand_counts: dict[str, int] = {}
    first_word_counts: dict[str, int] = {}
    model_counts: dict[str, int] = {}
    for p, bkey in zip(products, brand_keys, strict=False):
        if bkey:
            brand_counts[bkey] = brand_counts.get(bkey, 0) + 1
            first = bkey.split()[0]
            first_word_counts[first] = first_word_counts.get(first, 0) + 1
        mdl = str(p.get("model") or "").strip().casefold()
        if mdl:
            model_counts[mdl] = model_counts.get(mdl, 0) + 1

    matchers: dict[str, list[tuple[int, re.Pattern[str]]]] = {}
    unique_exact_tokens: dict[str, set[str]] = {}

    for p, bkey in zip(products, brand_keys, strict=False):
        pid = str(p.get("id") or "").strip()
        if not pid:
            continue
        model = str(p.get("model") or "").strip()
        clean_brand = re.sub(r"[™®©]", "", str(p.get("brand") or "")).strip()
        name = re.sub(r"[™®©]", "", str(p.get("name") or "")).strip()
        middle, middle_no_cat, stem = _extract_name_stems(name)

        patterns: list[tuple[int, re.Pattern[str]]] = []
        seen_regex: set[str] = set()
        exact_set: set[str] = {pid.casefold()}

        def add_pat(tier: int, pat: re.Pattern[str] | None) -> None:
            if pat is not None and pat.pattern not in seen_regex:
                seen_regex.add(pat.pattern)
                patterns.append((tier, pat))

        brand_aliases: list[str] = []
        if clean_brand:
            brand_aliases.append(clean_brand)
        if bkey in CANONICAL_BRAND_ALIASES:
            for alias in CANONICAL_BRAND_ALIASES[bkey][1]:
                if len(alias) >= 2 and alias.casefold() not in _GENERIC_BRAND_FIRST_WORD_STOPWORDS:
                    if alias not in brand_aliases:
                        brand_aliases.append(alias)

        # Tier 3: 精确商品 ID、品牌+型号、裸型号（含空格变体如 PS202NC <-> PS 202 NC）与完整商品名
        add_pat(3, _compile_phrase_pattern(pid))
        if model and len(model) >= 2 and not (model.isdigit() and len(model) <= 3):
            model_pat_check = _compile_phrase_pattern(model)
            shared_with_other_name = any(
                str(other.get("id") or "").strip() != pid
                and model_pat_check is not None
                and bool(model_pat_check.search(str(other.get("name") or "")))
                for other in products
            )
            model_tier = 2 if shared_with_other_name else 3
            if model_counts.get(model.casefold(), 0) == 1 and not shared_with_other_name:
                exact_set.add(model.casefold())
            prefix = r"(?<![a-z0-9])" if re.match(r"[a-z0-9]", model[0], re.I) else ""
            suffix = r"(?![a-z0-9])" if re.match(r"[a-z0-9]", model[-1], re.I) else ""
            add_pat(model_tier, re.compile(f"{prefix}{re.escape(model)}{suffix}", re.I))
            for b_alias in brand_aliases:
                is_cn = bool(re.search(r"[\u4e00-\u9fff]", b_alias))
                b_prefix = r"(?<![a-z0-9])" if re.match(r"[a-z0-9]", b_alias[0], re.I) else ""
                joiner = r"[\s-]*" if is_cn else r"[\s-]+"
                b_parts = joiner.join(re.escape(s) for s in re.split(r"[\s-]+", b_alias) if s)
                if b_parts:
                    add_pat(
                        model_tier,
                        re.compile(f"{b_prefix}{b_parts}{joiner}{re.escape(model)}{suffix}", re.I),
                    )
            if (
                len(model) >= 4
                and re.search(r"[a-z]", model, re.I)
                and re.search(r"\d", model)
                and " " not in model
            ):
                spaced = re.sub(
                    r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])",
                    r"\\s*",
                    re.escape(model),
                    flags=re.I,
                )
                add_pat(model_tier, re.compile(f"{prefix}{spaced}{suffix}", re.I))
        if name:
            add_pat(3, _compile_phrase_pattern(name))

        # Tier 2: 品牌（含常见中文别名）+ 型号干/商品主体，以及具备辨识度的独立型号干

        for b_alias in brand_aliases:
            is_cn = bool(re.search(r"[\u4e00-\u9fff]", b_alias))
            if stem:
                add_pat(2, _compile_phrase_pattern(f"{b_alias} {stem}", allow_compact_cn=is_cn))
            if middle_no_cat and middle_no_cat.casefold() != stem.casefold():
                add_pat(
                    2,
                    _compile_phrase_pattern(
                        f"{b_alias} {middle_no_cat}", allow_compact_cn=is_cn
                    ),
                )
            if middle and middle.casefold() not in {stem.casefold(), middle_no_cat.casefold()}:
                add_pat(2, _compile_phrase_pattern(f"{b_alias} {middle}", allow_compact_cn=is_cn))

        if (
            stem
            and len(stem) >= 3
            and re.search(r"[a-z]", stem, re.I)
            and stem.casefold() not in _GENERIC_STEM_STOPWORDS
        ):
            add_pat(2, _compile_phrase_pattern(stem))

        # Tier 1: 卡内唯一品牌回退（仅当该品牌在本卡片中只对应唯一商品时启用）
        if bkey and brand_counts.get(bkey) == 1:
            if (
                len(clean_brand) >= 2
                and clean_brand.casefold() not in _GENERIC_BRAND_FIRST_WORD_STOPWORDS
            ):
                add_pat(1, _compile_phrase_pattern(clean_brand))
            words = clean_brand.split()
            if (
                len(words) >= 2
                and len(words[0]) >= 4
                and words[0].casefold() not in _GENERIC_BRAND_FIRST_WORD_STOPWORDS
                and first_word_counts.get(words[0].casefold(), 0) == 1
            ):
                add_pat(1, _compile_phrase_pattern(words[0]))
            if bkey in CANONICAL_BRAND_ALIASES:
                for alias in CANONICAL_BRAND_ALIASES[bkey][1]:
                    if re.search(r"[\u4e00-\u9fff]", alias) and len(alias) >= 2:
                        add_pat(1, _compile_phrase_pattern(alias))

        matchers[pid] = patterns
        unique_exact_tokens[pid] = exact_set

    return matchers, unique_exact_tokens


def _locate_card_mentions(
    products: list[dict], answer_text: str
) -> list[tuple[int, int, int, str]]:
    """在最终助手正文中定位所有候选商品的提及位置，按精确度消歧重叠片段。"""
    matchers, unique_exact_tokens = _build_product_matchers(products)
    raw_hits: list[tuple[int, int, int, str]] = []
    for pid, pats in matchers.items():
        for tier, pat in pats:
            for match in pat.finditer(answer_text):
                raw_hits.append((match.start(), match.end(), tier, pid))

    if not raw_hits:
        return []

    # 1) 同商品重叠片段保留高优先级/更长片段
    by_pid: dict[str, list[tuple[int, int, int, str]]] = {}
    for hit in raw_hits:
        by_pid.setdefault(hit[3], []).append(hit)

    dedup_hits: list[tuple[int, int, int, str]] = []
    for pid_hits in by_pid.values():
        pid_hits.sort(key=lambda h: (-h[2], -(h[1] - h[0]), h[0]))
        kept_for_pid: list[tuple[int, int, int, str]] = []
        for s, e, tier, pid in pid_hits:
            if any(not (e <= ks or s >= ke) for ks, ke, _, _ in kept_for_pid):
                continue
            kept_for_pid.append((s, e, tier, pid))
        dedup_hits.extend(kept_for_pid)

    # 2) 跨商品重叠时保留更高 tier 或严格包含短词的更长精确匹配
    dedup_hits.sort(key=lambda h: (-h[2], -(h[1] - h[0]), h[0]))
    resolved: list[tuple[int, int, int, str]] = []
    for s, e, tier, pid in dedup_hits:
        blocked = any(
            rpid != pid
            and not (e <= rs or s >= re_)
            and (
                rtier > tier
                or (rtier == tier and rs <= s and re_ >= e and (re_ - rs) > (e - s))
            )
            for rs, re_, rtier, rpid in resolved
        )
        if not blocked:
            resolved.append((s, e, tier, pid))

    # 3) 邻近同品牌唯一型号消歧：如“Logitech M525（黑色，910-002696）”中紧邻出现 A 的
    # 唯一 ID/型号（910-002696）且与低优先级同系列命中（M525）之间无产品分隔词时，
    # 不把该处误归因给同品牌其他型号 B（不同品牌或分句并列商品互不影响）。
    brand_by_pid = {
        str(p.get("id") or ""): canonicalize_brand_key(
            re.sub(r"[™®©]", "", str(p.get("brand") or "")).strip()
        )
        for p in products
        if p.get("id")
    }
    unique_t3_hits = [
        (s, e, pid)
        for s, e, tier, pid in resolved
        if tier == 3
        and any(
            tok in answer_text[s:e].strip().casefold()
            for tok in unique_exact_tokens.get(pid, set())
        )
    ]

    def _same_product_ref_gap(gap_text: str) -> bool:
        sep_re = r"[。！？!?;；、]|和|与|及|以及|或者|或|\band\b|\bor\b"
        return (
            len(gap_text) <= 24
            and "\n" not in gap_text
            and not re.search(sep_re, gap_text, re.I)
        )

    final_hits: list[tuple[int, int, int, str]] = []
    for s, e, tier, pid in resolved:
        if tier < 3:
            bkey = brand_by_pid.get(pid, "")
            suppressed = False
            for os_, oe, opid in unique_t3_hits:
                if opid == pid or (bkey and brand_by_pid.get(opid, "") != bkey):
                    continue
                if os_ >= e and _same_product_ref_gap(answer_text[e:os_]):
                    suppressed = True
                    break
                if s >= oe and _same_product_ref_gap(answer_text[oe:s]):
                    suppressed = True
                    break
            if suppressed:
                continue
        final_hits.append((s, e, tier, pid))

    final_hits.sort(key=lambda h: (h[0], -h[2], -(h[1] - h[0])))
    return final_hits


def _is_mention_excluded(
    mention: tuple[int, int, int, str],
    all_mentions: list[tuple[int, int, int, str]],
    answer_text: str,
    *,
    is_relaxed_action: bool,
    enforce_strict_anc: bool = False,
) -> bool:
    """判断正文中某次商品提及是否处于明确排除/不推荐/不满足条件的语境中。"""
    start, end, _, pid = mention

    # 1) 检查上一非空行是否为独立排除小标题（如“以下款式不符合要求，不推荐：”）
    line_start = answer_text.rfind("\n", 0, start) + 1
    if line_start > 0:
        prev_block = answer_text[: line_start - 1]
        prev_line_start = prev_block.rfind("\n") + 1
        prev_line = prev_block[prev_line_start:].strip()
        if prev_line and prev_line.endswith(("：", ":")):
            prev_has_mention = any(
                prev_line_start <= ms < line_start - 1 for ms, _, _, _ in all_mentions
            )
            if not prev_has_mention:
                excl_matches = list(_RE_EXCLUSION_HEADER.finditer(prev_line))
                if excl_matches:
                    tail_after_excl = prev_line[excl_matches[-1].end() :]
                    if not _RE_POSITIVE_HEADER_AFTER_EXCLUSION.search(tail_after_excl):
                        return True

    # 2) 检查同句前缀排除（如“不推荐 Outdoor Tech Orcas”“排除了 A 和 B”）
    sent_start = max(
        answer_text.rfind(sep, 0, start) + 1
        for sep in ("。", "！", "？", "!", "?", "；", ";", "\n")
    )
    pre_raw = answer_text[sent_start:start]
    # 若句内已切换到正向推荐（如“已排除罗技，为您推荐 Insignia”），只看正向词之后的前缀
    pos_matches = list(_RE_POSITIVE_REC_CUE.finditer(pre_raw))
    if pos_matches:
        pre_offset = sent_start + pos_matches[-1].end()
        pre_raw = answer_text[pre_offset:start]
    else:
        pre_offset = sent_start

    # 剥离前缀中同句出现的其他候选商品片段，使“排除了 A 和 B”能同时识别 B
    pre_chars = list(pre_raw)
    for ms, me, _, _ in all_mentions:
        if ms >= pre_offset and me <= start:
            for idx in range(ms - pre_offset, me - pre_offset):
                pre_chars[idx] = " "
    pre_cleaned = "".join(pre_chars)
    if _RE_PREFIX_EXCLUSION.search(pre_cleaned):
        return True
    # 若商品型号/ID位于未闭合括号内（如“不推荐这款（黑色，910-002696）”），同步检查左括号前的前缀
    open_paren = max(pre_cleaned.rfind("（"), pre_cleaned.rfind("("))
    close_paren = max(pre_cleaned.rfind("）"), pre_cleaned.rfind(")"))
    if open_paren > close_paren and _RE_PREFIX_EXCLUSION.search(pre_cleaned[:open_paren]):
        return True

    # 3) 检查同商品作用域内的后置排除/不满足条件描述（截止至下一个不同商品、空行或总结段落）
    next_other_start = len(answer_text)
    for ms, _, _, mpid in all_mentions:
        if ms >= end and mpid != pid:
            next_other_start = ms
            break

    post_slice = answer_text[end:next_other_start]
    if next_other_start < len(answer_text):
        # 跨行时截断到下一个商品所在行之前，避免下一行的前缀排除词污染当前商品
        last_nl = post_slice.rfind("\n")
        if last_nl != -1:
            post_slice = post_slice[:last_nl]
        else:
            # 同行时剥离末尾属于下一个商品的前缀排除分句（如“。此外排除了 ”“，不推荐 ”）
            tail_sep = max(
                post_slice.rfind(sep) for sep in ("。", "！", "？", "!", "?", "；", ";", "，", ",")
            )
            tail = post_slice[tail_sep + 1 :] if tail_sep != -1 else post_slice
            if _RE_PREFIX_EXCLUSION.search(tail):
                post_slice = post_slice[: tail_sep + 1] if tail_sep != -1 else ""
    # 截断到空行（除非紧跟同商品明细段落且非总结/排除小标题）、通用总结行或下一段排除小标题之前
    blank_match = re.search(r"\r?\n\s*\r?\n", post_slice)
    if blank_match:
        after_blank = post_slice[blank_match.end() :]
        first_after_line = after_blank.splitlines()[0].strip() if after_blank.strip() else ""
        keep_detail_block = bool(
            first_after_line
            and not _RE_SUMMARY_LINE_START.match(first_after_line)
            and not (
                first_after_line.endswith(("：", ":"))
                and _RE_EXCLUSION_HEADER.search(first_after_line)
            )
            and (
                next_other_start < len(answer_text)
                or _RE_ITEM_DETAIL_CONTINUATION.match(first_after_line)
            )
        )
        if not keep_detail_block:
            post_slice = post_slice[: blank_match.start()]
        else:
            # 最多向后保留一个明细段落，遇到第二处空行仍截断，避免污染末尾总结
            second_blank = re.search(r"\r?\n\s*\r?\n", after_blank)
            if second_blank:
                post_slice = post_slice[: blank_match.end() + second_blank.start()]
    lines = post_slice.splitlines(keepends=True)
    scoped_parts: list[str] = []
    for idx, seg in enumerate(lines):
        if idx > 0:
            stripped = seg.strip()
            if _RE_SUMMARY_LINE_START.match(seg):
                break
            if stripped.endswith(("：", ":")) and _RE_EXCLUSION_HEADER.search(stripped):
                break
        scoped_parts.append(seg)
    scoped_post = "".join(scoped_parts)

    if _RE_POST_EXCLUSION_STRONG.search(scoped_post):
        return True
    if (not is_relaxed_action or enforce_strict_anc) and _RE_POST_EXCLUSION_NON_RELAXED.search(
        scoped_post
    ):
        return True
    return False


def _resolve_conversation_anc_constraints(messages, start: int) -> tuple[bool, bool]:
    """结合当前会话前序用户消息与本轮原话，判定主动降噪诉求与非主动降噪强排除边界。"""
    prior_wants_anc = False
    prior_excludes_non_anc = False
    for prev_msg in messages[:start]:
        if not isinstance(prev_msg, HumanMessage):
            continue
        prev_text = _message_text(prev_msg)
        if not prev_text.strip():
            continue
        if _RE_CANCEL_OR_RELAX_ANC.search(prev_text):
            prior_wants_anc = False
            prior_excludes_non_anc = False
            continue
        if query_requires_active_noise_cancelling(prev_text):
            prior_wants_anc = True
        if query_excludes_non_anc(prev_text):
            prior_excludes_non_anc = True
            prior_wants_anc = True

    human_text = _message_text(messages[start])
    if _RE_CANCEL_OR_RELAX_ANC.search(human_text):
        return False, False
    cur_wants_anc = query_requires_active_noise_cancelling(human_text)
    cur_excludes_non_anc = query_excludes_non_anc(human_text)

    wants_anc = cur_wants_anc or prior_wants_anc
    excludes_non_anc = (
        cur_excludes_non_anc
        or prior_excludes_non_anc
        or (prior_wants_anc and bool(_RE_KEEP_NC_REQUIREMENT.search(human_text)))
    )
    return wants_anc, excludes_non_anc


def _has_verified_anc_reason(reasons: tuple[str, ...]) -> bool:
    return any("主动降噪" in reason and "非主动降噪" not in reason for reason in reasons)


def _filter_card_for_user_anc_constraint(
    event: _ProductCardEvent,
    *,
    user_wants_anc: bool,
    user_excludes_non_anc: bool = False,
) -> dict | None:
    """兜底校验：用户要求主动降噪或明确拒绝非主动降噪时，剔除无主动降噪依据的候选。"""
    card = event.card
    if card is None:
        return None

    # 1) 用户明确拒绝非主动降噪/被动隔音或将主动降噪设为硬要求时，即使放宽结果也不透出无ANC耳机候选
    if (
        user_excludes_non_anc
        and event.action in {"recommend", "no_match_relaxed"}
        and (event.candidate_reasons or event.candidate_relaxed_gaps)
    ):
        kept = []
        for product in card["products"]:
            cat_name = product.get("category_name") or event.applied_category_name
            if cat_name and cat_name != "耳机":
                kept.append(product)
                continue
            pid = str(product.get("id") or "")
            gaps = event.candidate_relaxed_gaps.get(pid, ())
            reasons = event.candidate_reasons.get(pid, ())
            lacks_anc_in_gap = any("主动降噪" in gap for gap in gaps)
            if lacks_anc_in_gap:
                continue
            if reasons and not _has_verified_anc_reason(reasons):
                continue
            kept.append(product)
        if len(kept) != len(card["products"]):
            if not kept:
                return None
            return {
                **card,
                "total_matches": len(kept),
                "products": kept,
            }

    # 2) 用户明确要求主动降噪但工具误按泛“降噪”检索时，剔除仅被动隔音候选
    if (
        not user_wants_anc
        or event.action != "recommend"
        or "active_noise_cancelling" in event.applied_features
        or "noise_cancelling" not in event.applied_features
        or not event.candidate_reasons
    ):
        return card
    kept = [
        product
        for product in card["products"]
        if _has_verified_anc_reason(
            event.candidate_reasons.get(str(product.get("id") or ""), ())
        )
    ]
    if len(kept) == len(card["products"]):
        return card
    if not kept:
        return None
    return {
        **card,
        "total_matches": len(kept),
        "products": kept,
    }


def _align_card_with_answer(
    card: dict,
    answer_text: str,
    *,
    is_relaxed_action: bool,
    enforce_strict_anc: bool = False,
    all_batch_mentions: list[tuple[int, int, int, str]] | None = None,
) -> dict | None:
    """将商品卡片与最终助手正文对齐：剔除正文明确排除的商品，优先保留正文实际推荐子集。"""
    products = card.get("products") or []
    if not products or not answer_text.strip():
        return card

    card_pids = {str(p.get("id") or "") for p in products if p.get("id")}
    if all_batch_mentions is not None:
        mentions = [m for m in all_batch_mentions if m[3] in card_pids]
        boundary_mentions = all_batch_mentions
    else:
        mentions = _locate_card_mentions(products, answer_text)
        boundary_mentions = mentions

    if not mentions:
        # 正文未提及具体型号时安全回退到最新工具批次
        return card

    mentioned_pids: set[str] = set()
    excluded_pids: set[str] = set()
    for mention in mentions:
        pid = mention[3]
        mentioned_pids.add(pid)
        if _is_mention_excluded(
            mention,
            boundary_mentions,
            answer_text,
            is_relaxed_action=is_relaxed_action,
            enforce_strict_anc=enforce_strict_anc,
        ):
            excluded_pids.add(pid)

    recommended_pids = mentioned_pids - excluded_pids
    if recommended_pids:
        if card.get("needs_clarification"):
            kept = [p for p in products if str(p.get("id") or "") not in excluded_pids]
        else:
            kept = [p for p in products if str(p.get("id") or "") in recommended_pids]
    elif excluded_pids:
        kept = [p for p in products if str(p.get("id") or "") not in excluded_pids]
    else:
        return card

    if not kept:
        return None
    if len(kept) == len(products):
        return card
    return {
        **card,
        "total_matches": len(kept),
        "products": kept,
    }


def load_catalog(path: Path) -> list[dict] | None:
    """读取商城展示用的只读商品目录（WEB-SHOP-01）。

    字段白名单：不含图片外链、源链接或原始归档；价格为历史标价，非当前售价/库存。
    加载失败返回None，只让/api/catalog返回503，不影响聊天启动。
    """
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        items = []
        for row in raw:
            price = row.get("historical_price") or {}
            specs = {
                name: group.get("evidence")[:MAX_CATALOG_HIGHLIGHTS]
                for name, group in (row.get("evidence_groups") or {}).items()
                if isinstance(group, dict) and group.get("evidence")
            }
            items.append(
                {
                    **{
                        k: row[k]
                        for k in ("id", "name", "brand", "model", "category", "category_name")
                    },
                    "description": str(row.get("description") or "")[:600],
                    "historical_price": price.get("amount"),
                    "currency": price.get("currency"),
                    "specs": specs,
                }
            )
        return items
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def _build_product_card(tool_name: str, data: dict) -> dict | None:
    """从单个成功的 query_products / recommend_products 结果提取白名单商品卡片。"""
    if tool_name == "query_products":
        raw_products = data.get("products")
        if not isinstance(raw_products, list) or not raw_products:
            return None
        products = [
            {k: p.get(k) for k in ("id", "name", "brand", "model", "category_name")}
            for p in raw_products[:5]
            if isinstance(p, dict) and p.get("id")
        ]
        if not products:
            return None
        return {
            "type": "products",
            "needs_clarification": bool(data.get("needs_clarification")),
            "total_matches": data.get("total_matches"),
            "notice": data.get("notice"),
            "products": products,
        }
    if tool_name == "recommend_products":
        raw_candidates = data.get("candidates")
        if not isinstance(raw_candidates, list) or not raw_candidates:
            return None
        products = [
            {
                "id": p.get("product_id"),
                "name": p.get("name"),
                "brand": p.get("brand"),
                "model": p.get("model"),
                "category_name": p.get("category_name"),
            }
            for p in raw_candidates[:5]
            if isinstance(p, dict) and p.get("product_id")
        ]
        if not products:
            return None
        total_matches = data.get("total_strict_matches")
        return {
            "type": "products",
            "needs_clarification": False,
            "total_matches": (
                total_matches
                if isinstance(total_matches, int)
                and not isinstance(total_matches, bool)
                and total_matches > 0
                else len(products)
            ),
            "notice": data.get("price_and_stock_notice"),
            "products": products,
        }
    return None


def _dedupe_product_cards(raw_cards: list[dict]) -> list[dict]:
    """跨卡片严格按 product_id 去重并限制最多输出 MAX_PRODUCT_CARDS 张商品卡片。"""
    result: list[dict] = []
    seen_product_ids: set[str] = set()
    for card in raw_cards:
        if len(result) >= MAX_PRODUCT_CARDS:
            break
        unique_products: list[dict] = []
        removed = 0
        for product in card["products"]:
            pid = product.get("id")
            if not pid or pid in seen_product_ids:
                removed += 1
                continue
            seen_product_ids.add(pid)
            unique_products.append(product)
        if not unique_products:
            continue
        total_matches = card["total_matches"]
        if (
            removed > 0
            and isinstance(total_matches, int)
            and not isinstance(total_matches, bool)
        ):
            total_matches = max(len(unique_products), total_matches - removed)
        result.append(
            {
                **card,
                "total_matches": total_matches,
                "products": unique_products,
            }
        )
    return result


def turn_cards(messages, message_id: str) -> list[dict]:
    """从本轮成功的订单/商品工具artifact提取页面卡片字段，并与最终回复正文保持一致。

    只读取当前HumanMessage之后、工具ok=True的结构化结果作为卡片唯一数据来源；
    订单归属已由query_order校验，失败或无权订单不出卡片。字段白名单，不含user_id。
    若单轮内多步调用了商品查询/推荐工具，仅保留最后一次成功的商品工具批次并严格按 product_id 去重；
    同时结合本轮用户主动降噪硬要求与最终助手正文，剔除正文明确排除或未入选推荐的候选，
    正文未点名具体型号时安全回退到最新工具批次。
    """
    start = next(
        (
            i
            for i in range(len(messages) - 1, -1, -1)
            if isinstance(messages[i], HumanMessage) and messages[i].id == message_id
        ),
        None,
    )
    if start is None:
        return []

    user_wants_anc, user_excludes_non_anc = _resolve_conversation_anc_constraints(messages, start)
    order_cards: list[dict] = []
    seen_orders: set[str] = set()
    call_to_batch: dict[str, int] = {}
    batch_seq = 0
    has_ai_batches = False
    product_events: list[_ProductCardEvent] = []
    final_ai_text = ""

    for message in messages[start + 1 :]:
        if isinstance(message, AIMessage):
            tool_calls = getattr(message, "tool_calls", None) or []
            if tool_calls:
                has_ai_batches = True
                for call in tool_calls:
                    if isinstance(call, dict) and call.get("id"):
                        call_to_batch[call["id"]] = batch_seq
                batch_seq += 1
            else:
                text = _message_text(message).strip()
                if text:
                    final_ai_text = text
            continue
        if not isinstance(message, ToolMessage) or message.status == "error":
            continue
        artifact = message.artifact if isinstance(message.artifact, dict) else {}
        data = artifact.get("data") if artifact.get("ok") is True else None
        if not isinstance(data, dict):
            continue
        if message.name == "query_order" and data.get("order_id"):
            order_id = data["order_id"]
            if order_id in seen_orders or len(order_cards) >= MAX_ORDER_CARDS:
                continue
            seen_orders.add(order_id)
            order_cards.append(
                {
                    "type": "order",
                    **{
                        k: data.get(k)
                        for k in (
                            "order_id",
                            "order_status_label",
                            "shipping_status",
                            "logistics_status",
                            "tracking_number",
                            "snapshot_at",
                            "synthetic",
                            "after_sales_progress",
                        )
                    },
                    "items": [
                        {k: item.get(k) for k in ("name", "model", "quantity")}
                        for item in (data.get("items") or [])[:10]
                        if isinstance(item, dict)
                    ],
                }
            )
        elif message.name in {"query_products", "recommend_products"}:
            card = _build_product_card(message.name, data)
            applied = data.get("applied_constraints")
            applied_cat = (
                applied.get("category_name")
                if isinstance(applied, dict) and isinstance(applied.get("category_name"), str)
                else None
            )
            applied_features = (
                tuple(str(f) for f in applied.get("features") if isinstance(f, str))
                if isinstance(applied, dict) and isinstance(applied.get("features"), list)
                else ()
            )
            action = data.get("action") if isinstance(data.get("action"), str) else None
            candidate_reasons: dict[str, tuple[str, ...]] = {}
            candidate_relaxed_gaps: dict[str, tuple[str, ...]] = {}
            if message.name == "recommend_products" and isinstance(data.get("candidates"), list):
                for cand in data["candidates"][:5]:
                    if isinstance(cand, dict) and cand.get("product_id"):
                        pid = str(cand["product_id"])
                        reasons = cand.get("matched_reasons")
                        if isinstance(reasons, list):
                            candidate_reasons[pid] = tuple(
                                str(r) for r in reasons if isinstance(r, str)
                            )
                        gaps = cand.get("relaxed_gaps")
                        if isinstance(gaps, list):
                            candidate_relaxed_gaps[pid] = tuple(
                                str(g) for g in gaps if isinstance(g, str)
                            )
            if has_ai_batches:
                call_batch = call_to_batch.get(message.tool_call_id)
                if call_batch is None:
                    call_batch = batch_seq
                    batch_seq += 1
            else:
                call_batch = len(product_events)
            product_events.append(
                _ProductCardEvent(
                    batch_id=call_batch,
                    card=card,
                    applied_category_name=applied_cat,
                    action=action,
                    applied_features=applied_features,
                    candidate_reasons=candidate_reasons,
                    candidate_relaxed_gaps=candidate_relaxed_gaps,
                )
            )

    if not product_events:
        return order_cards

    if has_ai_batches:
        # 多轮工具调用中，后一次成功的商品工具批次覆盖前序批次（即使最新批次合法返回 0 候选）。
        latest_batch = max(ev.batch_id for ev in product_events)
        selected_events = [ev for ev in product_events if ev.batch_id == latest_batch and ev.card]
    else:
        # 无 AIMessage 上下文（如单测直接传 ToolMessage 列表）时：同品类后发覆盖前发。
        kept: list[tuple[frozenset[str], _ProductCardEvent]] = []
        for ev in product_events:
            if ev.card is None:
                if ev.applied_category_name:
                    kept = [
                        (cats, item) for cats, item in kept if ev.applied_category_name not in cats
                    ]
                else:
                    kept = []
                continue
            cat_sig = frozenset(
                p["category_name"] for p in ev.card["products"] if p.get("category_name")
            )
            if cat_sig:
                kept = [(cats, item) for cats, item in kept if cats != cat_sig]
            kept.append((cat_sig, ev))
        selected_events = [item for _, item in kept[-MAX_PRODUCT_CARDS:]]

    pre_aligned: list[tuple[_ProductCardEvent, dict]] = []
    for ev in selected_events:
        card = _filter_card_for_user_anc_constraint(
            ev,
            user_wants_anc=user_wants_anc,
            user_excludes_non_anc=user_excludes_non_anc,
        )
        if card is not None:
            pre_aligned.append((ev, card))

    all_batch_mentions: list[tuple[int, int, int, str]] | None = None
    if final_ai_text and pre_aligned:
        # 基于预过滤前的全量本批商品构造边界定位，避免已被 ANC 预过滤剔除的商品在正文中
        # 紧邻前一款商品时被当成前一款的后缀文本而引发误杀。
        combined_products: list[dict] = []
        seen_combined: set[str] = set()
        for ev in selected_events:
            if ev.card is None:
                continue
            for p in ev.card.get("products") or []:
                pid = str(p.get("id") or "")
                if pid and pid not in seen_combined:
                    seen_combined.add(pid)
                    combined_products.append(p)
        if combined_products:
            all_batch_mentions = _locate_card_mentions(combined_products, final_ai_text)

    aligned_cards: list[dict] = []
    for ev, card in pre_aligned:
        if final_ai_text:
            is_headphone_card = any(
                (p.get("category_name") or ev.applied_category_name) == "耳机"
                for p in (card.get("products") or [])
            )
            card = _align_card_with_answer(
                card,
                final_ai_text,
                is_relaxed_action=(ev.action == "no_match_relaxed"),
                enforce_strict_anc=(user_excludes_non_anc and is_headphone_card),
                all_batch_mentions=all_batch_mentions,
            )
        if card is not None:
            aligned_cards.append(card)

    return order_cards + _dedupe_product_cards(aligned_cards)


class ChatRequest(BaseModel):
    """页面仅提交消息，不接受客户端指定身份、线程或业务终态。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=4000)
    message_id: str = Field(default_factory=lambda: uuid4().hex, pattern=r"^[A-Za-z0-9_-]{1,100}$")
    conversation_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")


class ForgetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirm: Literal["forget_my_memory"]


def build_shop_router(ctx: WebRuntime) -> APIRouter:
    router = APIRouter()

    def current_session(request: Request) -> BrowserSession:
        return ctx.authenticated_session(request, ctx.shop)

    @router.get("/")
    def index():
        return FileResponse(ctx.static_dir / "index.html")

    @router.get("/api/catalog")
    def catalog_list(request: Request):
        """商城浏览无需登录；只读目录，店铺由前端按品牌分组，客服均接同一Agent。"""
        if is_cross_site(request):
            raise HTTPException(403, "请从本地商城页面发起请求。")
        if ctx.catalog is None:
            raise HTTPException(503, "商品目录暂时无法加载，请检查商品数据文件。")
        return {"items": ctx.catalog, "price_notice": "历史参考价，非当前售价；库存未知。"}

    @router.get("/api/session")
    def session_info(request: Request, response: Response):
        return ctx.session_info(request, response)

    @router.post("/api/login")
    def login(body: LoginRequest, request: Request, response: Response):
        return ctx.login(body, request, response)

    @router.post("/api/logout")
    def logout(request: Request, response: Response):
        return ctx.logout(request, response)

    @router.post("/api/chat")
    def chat(
        body: ChatRequest, request: Request, session: BrowserSession = Depends(current_session)
    ):
        acquire_or_conflict(session.lock, "上一条消息仍在处理中，请勿重复发送。")
        with ctx.shop.registry_lock:
            active = ctx.shop.sessions.get(request.cookies.get(COOKIE_NAME, "")) is session
        if not active:
            session.lock.release()
            raise HTTPException(401, "会话已退出，请重新登录。")
        collector = Collector()
        result = None
        reserved = False
        agent_invoked = False
        chat_started = time.perf_counter()
        try:
            if session.conversation_id is None:
                if body.conversation_id is not None:
                    raise ChatConflict("当前会话已切换或重置，请刷新后重试。")
                ctx.new_conversation(session)
            conversation = session.conversation_id
            if body.conversation_id is not None and body.conversation_id != conversation:
                raise ChatConflict("当前会话已切换，请刷新后确认目标会话")
            if (
                ctx.agent is None
                and ctx.chats.get(session.user_id, conversation)["channel"] != "human"
            ):
                raise HTTPException(
                    503,
                    "模型密钥尚未配置，当前仅支持页面、目录、健康检查与离线演化调试；"
                    "如需客服对话，请配置 DEEP_API_KEY 后重启服务。",
                )
            row, replay = ctx.chats.reserve(
                session.user_id,
                conversation,
                session.log_id,
                body.message_id,
                body.message,
                request.state.request_id,
            )
            if replay:
                return {**replay, "conversation_id": conversation}
            reserved = True
            if row["channel"] == "human":
                response = ctx.human_gateway.send(
                    handoff_id=row["handoff_id"],
                    agent_id=row["agent_id"],
                    user_id=session.user_id,
                    message_id=body.message_id,
                    text=body.message,
                )
                if response.status != "received":
                    raise ValueError("模拟人工消息发送失败")
                ctx.chats.complete(
                    session.user_id,
                    conversation,
                    body.message_id,
                    response.message,
                    "simulated_agent",
                    request.state.request_id,
                    closed=response.event == "conversation_closed",
                    waiting_user=response.waiting_user,
                )
                if response.event == "conversation_closed":
                    ctx.record_service_end(session, conversation, request.state.request_id)
                return {
                    "answer": response.message,
                    "role": "simulated_agent",
                    "request_id": request.state.request_id,
                    "conversation_id": conversation,
                }
            with (
                tracing_context(enabled=False),
                ctx.observability.request(
                    source="web_chat",
                    session_id=session.log_id,
                    request_id=request.state.request_id,
                    knowledge_source=(
                        "configured_rag" if ctx.settings.ragflow_api_url else "local_json"
                    ),
                ) as tracking,
            ):
                try:
                    agent_invoked = True
                    result = ctx.agent.invoke(
                        {
                            "messages": [
                                {"role": "user", "content": body.message, "id": body.message_id}
                            ]
                        },
                        config={
                            **session.config,
                            **tracking,
                            "callbacks": [collector, *tracking.get("callbacks", [])],
                        },
                        context=ctx.memory_context(session, conversation),
                    )
                finally:
                    ctx.observability.diagnostics(collector.events, result, collector.traced_runs)
            answer = result["messages"][-1].text
            cards = turn_cards(result["messages"], body.message_id)
            handoff = (
                HandoffResponse.model_validate(result["support_handoff"])
                if result.get("support_handoff")
                else None
            )
            ctx.chats.complete(
                session.user_id,
                conversation,
                body.message_id,
                answer,
                "assistant",
                request.state.request_id,
                handoff=handoff,
                cards=cards,
            )
            try:
                issue = ctx.issues.linked(session.user_id, conversation)
                if issue:
                    # 检查点可能残留上轮澄清。只记录本轮真实质量工具结果和成功的质量交接。
                    kind = None
                    support = {}
                    if handoff:
                        if (
                            handoff.status == "connected"
                            and result.get("support_handoff_topic") == "quality"
                        ):
                            kind = "handoff"
                    else:
                        for msg in reversed(result["messages"]):
                            if isinstance(msg, HumanMessage):
                                break
                            if isinstance(msg, ToolMessage) and msg.name == "query_quality_support":
                                artifact = msg.artifact or {}
                                if artifact.get("ok"):
                                    support = artifact.get("data") or {}
                                    if support.get("action") == "clarification":
                                        kind = "clarification"
                                break
                    if kind in {"handoff", "clarification"}:
                        ctx.issues.append(
                            session.user_id,
                            issue,
                            kind,
                            {
                                "text": (support.get("message") or answer)[:1800],
                                "handoff_id": handoff.request_id if handoff else None,
                            },
                            "tool_result",
                            f"result:{conversation}:{body.message_id}",
                            conversation,
                            body.message_id,
                        )
            except Exception:
                return {
                    "answer": answer,
                    "cards": cards,
                    "request_id": request.state.request_id,
                    "conversation_id": conversation,
                    "memory_status": "write_failed",
                }
            return {
                "answer": answer,
                "cards": cards,
                "request_id": request.state.request_id,
                "conversation_id": conversation,
            }
        except (ChatConflict, LookupError, HTTPException):
            raise
        except Exception as exc:
            if reserved:
                try:
                    ctx.chats.uncertain(session.user_id, session.conversation_id, body.message_id)
                except Exception:
                    pass  # 保留processing，不因状态落盘失败重跑业务。
            request.state.error = error_metadata(exc)
            # 不重试整轮，避免已执行工具后重复办理；底层SDK仍遵循原有配置。
            raise HTTPException(
                502, "本轮未能完整返回。操作结果可能已保存，请先查询进度，勿重复确认退货。"
            ) from None
        finally:
            try:
                if agent_invoked:
                    created_at = datetime.now(timezone.utc).isoformat()
                    steps_summary = summarize_steps(collector.traced_runs)
                    rag_summary = summarize_rag(collector.events)
                    tool_exec_summary = event_fields(
                        collector.events, "tool_execution_diagnostic", TOOL_EXECUTION_FIELDS
                    )
                    state_summary = (
                        {
                            k: result.get(k)
                            for k in (
                                "active_support_topic",
                                "support_phase",
                                "support_error_code",
                                "return_stage",
                                "return_error_code",
                                "support_question_count",
                                "return_request_count",
                                "return_fact_diagnostics",
                                "return_application_revision",
                                "return_reason_update_pending",
                                "return_information_pending",
                            )
                        }
                        if result is not None
                        else None
                    )
                    decision = summarize_quality_decision(
                        request.state.request_id,
                        created_at,
                        steps_summary,
                        rag_summary,
                        tool_exec_summary,
                        state_summary,
                        time.perf_counter() - chat_started,
                    )
                    if decision is not None:
                        with ctx.decisions_lock:
                            ctx.recent_decisions.appendleft(decision)
                    ctx.write_record(
                        "agent",
                        {
                            "request_id": request.state.request_id,
                            "created_at": created_at,
                            "session_id": session.log_id,
                            "steps": steps_summary,
                            "rag_diagnostics": rag_summary,
                            "memory_diagnostics": event_fields(
                                collector.events, "memory_diagnostic", MEMORY_DIAGNOSTIC_FIELDS
                            ),
                            "model_output_diagnostics": event_fields(
                                collector.events, "model_output_diagnostic", MODEL_OUTPUT_FIELDS
                            ),
                            "order_source_diagnostics": event_fields(
                                collector.events, "order_source_diagnostic", ORDER_SOURCE_FIELDS
                            ),
                            "tool_execution_diagnostics": tool_exec_summary,
                            "state": state_summary,
                            "error": getattr(request.state, "error", None),
                        },
                    )
            except Exception:
                print("Agent日志摘要生成失败；请求结果不受影响。")
            finally:
                session.lock.release()

    @router.post("/api/reset")
    def reset(request: Request, session: BrowserSession = Depends(current_session)):
        acquire_or_conflict(session.lock, "消息仍在处理中，暂时不能新建会话。")
        try:
            with ctx.shop.registry_lock:
                if ctx.shop.sessions.get(request.cookies.get(COOKIE_NAME, "")) is not session:
                    raise HTTPException(401, "会话已退出，请重新登录。")
            ctx.new_conversation(session)
            return {"ok": True}
        finally:
            session.lock.release()

    @router.get("/api/conversations")
    def conversation_list(
        offset: int = Query(0, ge=0),
        limit: int = Query(20, ge=1, le=100),
        session: BrowserSession = Depends(current_session),
    ):
        rows = ctx.chats.list(session.user_id, offset, limit + 1)
        return {
            "items": [
                {k: r[k] for k in ("id", "title", "channel", "status", "updated_at")}
                for r in rows[:limit]
            ],
            "has_more": len(rows) > limit,
        }

    @router.get("/api/conversations/{key}")
    def history(
        key: str,
        before: int | None = Query(None, ge=1),
        session: BrowserSession = Depends(current_session),
    ):
        return ctx.view(session, key, before)

    @router.post("/api/conversations/{key}/select")
    def select_conversation(
        key: str, request: Request, session: BrowserSession = Depends(current_session)
    ):
        acquire_or_conflict(session.lock, "消息仍在处理中，暂不能切换会话")
        try:
            with ctx.shop.registry_lock:
                if ctx.shop.sessions.get(request.cookies.get(COOKIE_NAME, "")) is not session:
                    raise HTTPException(401, "未登录或会话已过期")
            snapshot = ctx.view(session, key)
            session.conversation_id = key
            session.thread_id = ctx.agent_threads.get(key, uuid4().hex)
            return snapshot
        finally:
            session.lock.release()

    @router.post("/api/conversations/{key}/close")
    def close_conversation(
        key: str, request: Request, session: BrowserSession = Depends(current_session)
    ):
        ctx.chats.close(session.user_id, key, request.state.request_id)
        return {
            **ctx.view(session, key),
            "memory_status": ctx.record_service_end(session, key, request.state.request_id),
        }

    @router.post("/api/memory/forget")
    def forget_memory(body: ForgetRequest, session: BrowserSession = Depends(current_session)):
        """按服务端身份清除长期记忆，使同账号旧图线程不再可续聊。"""
        with ExitStack() as locks:
            acquire_or_conflict(ctx.evolution_lock, "正在分析经验，请稍后再试。")
            locks.callback(ctx.evolution_lock.release)
            with ctx.shop.registry_lock:
                owned = [
                    (token, s)
                    for token, s in ctx.shop.sessions.items()
                    if s.user_id == session.user_id
                ]
                if not any(s is session for _, s in owned):
                    raise HTTPException(401, "请重新登录")
                for _, s in owned:
                    acquire_or_conflict(s.lock, "该账号正在处理消息，请稍后再试。")
                    locks.callback(s.lock.release)
                counts = ctx.issues.forget(user=session.user_id, expired_only=False, apply=True)
                for token, _ in owned:
                    ctx.shop.sessions.pop(token, None)
            try:
                ctx.evolution_engine.run_evolution(trigger="forget")
            except Exception as exc:
                logging.getLogger(__name__).warning("遗忘后聚合待刷新 (%s)", type(exc).__name__)
                return {**counts, "recomputed": False}
            return {**counts, "recomputed": True}

    return router
