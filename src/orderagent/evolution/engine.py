"""售后经验自我进化引擎：跨用户脱敏聚合、效果权重调优、草案提炼与RAGFlow导出。"""

import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from orderagent.evolution.repository import EvolutionRepository
from orderagent.repositories.support_repository import normalize_issue

CATEGORY_LABELS = {"headphones": "耳机", "mice": "鼠标", "keyboards": "键盘"}

# 常见售后症状归一化规则：(品类或None, 规范标签, 触发关键词集合)
SYMPTOM_PATTERNS: list[tuple[str | None, str, tuple[str, ...]]] = [
    ("headphones", "麦克风无声或收音异常", ("麦克风", "麦没声", "收音", "话筒", "对方听不到")),
    ("headphones", "音频杂音/电流声/啸叫", ("杂音", "电流声", "啸叫", "底噪", "爆音", "沙沙")),
    ("headphones", "降噪异常或通透失效", ("降噪", "通透", "耳压")),
    (
        "headphones",
        "单耳或整体无声音",
        ("没声", "没声音", "无声", "没有声音", "左耳", "右耳", "单耳"),
    ),
    ("mice", "按键双击/连击", ("双击", "连击", "点一下变两下", "误触")),
    ("mice", "滚轮回滚或失灵", ("滚轮", "回滚", "滑轮", "上下跳")),
    ("mice", "指针漂移/卡顿/跳帧", ("漂移", "卡顿", "跳帧", "丢帧", "传感器", "光头", "移动不了")),
    ("keyboards", "按键无响应或失灵", ("失灵", "没反应", "按不动", "触发不了", "坏键", "不灵敏")),
    ("keyboards", "按键连击或串键", ("连击", "双击", "串键", "乱码", "自动输入")),
    ("keyboards", "背光或指示灯异常", ("背光", "灯不亮", "rgb", "灯光", "指示灯")),
    (
        None,
        "连接断开/无法配对",
        ("断连", "断开", "连不上", "配对", "蓝牙", "接收器", "2.4g", "掉线"),
    ),
    (None, "充电异常/续航衰减", ("充不进", "充电", "掉电", "续航", "电量", "开不了机", "没电")),
]


class DraftRefinement(BaseModel):
    """可选LLM对脱敏聚类生成的结构化经验草案；仅在管理员显式勾选use_llm时使用。"""

    question: str = Field(min_length=4, max_length=120)
    answer: str = Field(min_length=10, max_length=1000)
    customer_reply: str = Field(min_length=10, max_length=1000)
    aliases: list[str] = Field(default_factory=list, max_length=8)
    missing_information: list[str] = Field(default_factory=list, max_length=5)


def sanitize_experience_text(text: str, *, max_len: int = 120) -> str:
    """脱敏用户原话片段：剥离订单号、用户ID、手机号、邮箱和长数字，防止跨用户泄露。"""
    cleaned = str(text or "").strip()
    # 中文与拉丁字符都属于 Unicode 单词字符，不能依赖 \b 匹配紧贴中文的订单号。
    cleaned = re.sub(r"(?i)[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", "[邮箱]", cleaned)
    cleaned = re.sub(r"(?i)demo_[a-z0-9_-]+", "[账号]", cleaned)
    cleaned = re.sub(r"(?i)DEMO-[A-Z0-9-]+", "[订单/用户号]", cleaned)
    cleaned = re.sub(r"[A-Z]{2,}-[A-Z0-9]+-[A-Z0-9-]{2,}", "[编号]", cleaned)
    cleaned = re.sub(
        r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d[- ]?\d{4}[- ]?\d{4}(?!\d)", "[手机号]", cleaned
    )
    cleaned = re.sub(r"\d{8,}[Xx]?", "[数字编号]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_len]


def infer_category(
    text: str, knowledge_id: str | None = None, explicit: str | None = None
) -> Literal["headphones", "mice", "keyboards"] | None:
    """按显式字段、知识ID前缀或中文关键词推断数码品类。"""
    if explicit in CATEGORY_LABELS:
        return explicit
    kid = (knowledge_id or "").upper()
    if kid.startswith("HP-"):
        return "headphones"
    if kid.startswith("MS-"):
        return "mice"
    if kid.startswith("KB-"):
        return "keyboards"
    low = (text or "").casefold()
    if any(k in low for k in ("耳机", "左耳", "右耳", "耳麦", "降噪", "headphone", "earbud")):
        return "headphones"
    if any(k in low for k in ("鼠标", "滚轮", "左键", "右键", "dpi", "mouse", "mice")):
        return "mice"
    if any(k in low for k in ("键盘", "轴体", "键帽", "空格键", "背光", "keyboard")):
        return "keyboards"
    return None


def cluster_symptom(category: str, text: str) -> tuple[str, str]:
    """将口语化症状归类为规范标签和稳定指纹，用于跨用户高频聚合。"""
    low = (text or "").casefold()
    for target_category, label, keywords in SYMPTOM_PATTERNS:
        if target_category is not None and target_category != category:
            continue
        if any(kw in low for kw in keywords):
            digest = hashlib.sha256(f"{category}:{label}".encode("utf-8")).hexdigest()[:12]
            return label, f"cluster:{category}:{digest}"
    stem = normalize_issue(sanitize_experience_text(text, max_len=24))[:18] or "其他故障"
    digest = hashlib.sha256(f"{category}:{stem}".encode("utf-8")).hexdigest()[:12]
    return "其他故障（待审核命名）", f"cluster:{category}:{digest}"


def compute_weight(
    advice_count: int,
    resolved_count: int,
    feedback_count: int,
    reopen_count: int,
    handoff_count: int,
) -> float:
    """贝叶斯平滑计算方案排序权重（0.50—1.50，中性为1.00），分母只计有结果的方案，未知结果不降权。"""
    negatives = feedback_count + reopen_count * 1.2 + handoff_count * 0.8
    positive_rate = (resolved_count + 1.5) / (advice_count + 3.0)
    negative_rate = negatives / (advice_count + 3.0)
    raw = 1.0 + (positive_rate - 0.5) * 0.9 - negative_rate * 0.45
    return round(min(1.5, max(0.5, raw)), 4)


def _solution_outcomes(events: list[dict]) -> dict[str, set[str]]:
    """每个问题内同一知识只计一次。新方案、纠正或交接切断上一方案的归因窗口。"""
    outcomes: dict[str, set[str]] = {}
    active = solved_by = None
    for event in events:
        kind, payload = event["kind"], event["payload"]
        if kind == "advice":
            active = payload.get("knowledge_id")
            if active:
                outcomes.setdefault(active, set())
        elif kind == "resolved":
            if active:
                outcomes[active].add("resolved")
                solved_by = active
            active = None
        elif kind == "reopen":
            if solved_by:
                outcomes[solved_by].discard("resolved")
                outcomes[solved_by].add("reopen")
            solved_by = active = None
        elif kind == "correction":
            active = None
        elif kind == "handoff":
            if active:
                outcomes[active].add("handoff")
            active = None
        elif active and kind == "feedback" and event["negative"]:
            outcomes[active].add("feedback")
    return outcomes


class EvolutionEngine:
    """从IssueRepository读取脱敏售后信号，驱动权重调优、经验草案生成与RAGFlow导出。"""

    def __init__(
        self,
        issue_repository,
        evolution_repository: EvolutionRepository,
        *,
        support_knowledge_path: Path | None = None,
        model=None,
    ):
        self.issues = issue_repository
        self.evolution = evolution_repository
        self.support_knowledge_path = support_knowledge_path
        self.model = model

    def _load_static_knowledge_index(self) -> dict[str, dict]:
        if not self.support_knowledge_path or not Path(self.support_knowledge_path).exists():
            return {}
        try:
            rows = json.loads(Path(self.support_knowledge_path).read_text(encoding="utf-8-sig"))
            return {row["id"]: row for row in rows if isinstance(row, dict) and row.get("id")}
        except (OSError, ValueError):
            return {}

    def analyze_signals(self) -> dict:
        """扫描全量脱敏问题事件，返回总体演化度、高频问题聚类和已有方案效果。"""
        return self._analyze_signals(self._load_static_knowledge_index())

    def _analyze_signals(self, static_index: dict[str, dict]) -> dict:
        events_by_issue: dict[str, list[dict]] = defaultdict(list)
        with self.issues.connect() as db:
            # 同一次只读快照，避免分析过程中写入的新事件和旧问题状态混用。
            db.execute("BEGIN")
            issue_rows = db.execute("SELECT id, title FROM issues ORDER BY rowid").fetchall()
            scanned_events = 0
            for row in db.execute(
                "SELECT e.issue_id, e.kind, e.payload, e.source FROM issue_events e "
                "JOIN issues i ON i.id=e.issue_id AND i.user_id=e.user_id "
                "ORDER BY e.created_at, e.rowid"
            ):
                scanned_events += 1
                try:
                    payload = json.loads(row["payload"])
                except ValueError:
                    continue
                if not isinstance(payload, dict):
                    continue
                kind = row["kind"]
                if kind == "resolved" and not (
                    row["source"] == "user_action"
                    or (
                        row["source"] == "user_statement"
                        and payload.get("resolution_validated") is True
                    )
                ):
                    continue
                if kind in {"advice", "handoff"} and row["source"] != "tool_result":
                    continue
                negative = kind == "feedback" and bool(
                    re.search(
                        r"没用|无效|未解决|没解决|没有解决|不行|没声|没有声|没改善|没有改善|没效果|还是不|还不",
                        payload.get("quote") or payload.get("text") or "",
                    )
                )
                events_by_issue[row["issue_id"]].append(
                    {"kind": kind, "payload": payload, "negative": negative}
                )

        knowledge_acc: dict[str, dict] = {}
        cluster_acc: dict[str, dict] = {}
        resolved_issues = 0
        handoff_issues = 0
        feedback_total = 0

        for issue in issue_rows:
            evs = events_by_issue.get(issue["id"], [])
            # 问题解决状态取最后一次经验证的解决或复发，客服关闭不代表解决。
            last_event = {event["kind"]: i for i, event in enumerate(evs)}
            is_resolved = last_event.get("resolved", -1) > last_event.get("reopen", -1)
            is_handoff = "handoff" in last_event
            is_reopen = "reopen" in last_event
            issue_feedbacks = sum(e["negative"] for e in evs)
            feedback_total += issue_feedbacks
            if is_resolved:
                resolved_issues += 1
            if is_handoff:
                handoff_issues += 1

            # 收集本问题脱敏文本与品类
            statements = [
                e["payload"].get("text", "")
                for e in evs
                if e["kind"] in {"statement", "supplement", "correction"}
                and e["payload"].get("text")
            ]
            advice_events = [e for e in evs if e["kind"] == "advice"]
            first_advice = advice_events[0]["payload"] if advice_events else {}
            joined_text = " ".join([issue["title"], *statements])
            category = infer_category(
                joined_text,
                knowledge_id=first_advice.get("knowledge_id"),
                explicit=first_advice.get("category"),
            )

            outcomes = _solution_outcomes(evs)
            for ev in advice_events:
                kid = ev["payload"].get("knowledge_id")
                if not kid or kid in knowledge_acc:
                    continue
                meta = static_index.get(kid, {})
                item_cat = (
                    ev["payload"].get("category")
                    or meta.get("category")
                    or infer_category(joined_text, knowledge_id=kid)
                    or ""
                )
                knowledge_acc[kid] = {
                    "knowledge_id": kid,
                    "category": item_cat,
                    "title": meta.get("question")
                    or sanitize_experience_text(
                        ev["payload"].get("customer_reply") or ev["payload"].get("text") or kid,
                        max_len=60,
                    ),
                    "advice_count": 0,
                    "outcome_count": 0,
                    "resolved_count": 0,
                    "feedback_count": 0,
                    "reopen_count": 0,
                    "handoff_count": 0,
                }
            for kid, observed in outcomes.items():
                stat = knowledge_acc[kid]
                stat["advice_count"] += 1
                if observed:
                    stat["outcome_count"] += 1
                for kind in observed:
                    stat[f"{kind}_count"] += 1

            # 跨用户症状聚类（仅品类明确的问题）
            if category:
                primary_text = statements[0] if statements else issue["title"]
                # 明确纠正症状后按新描述聚类，单纯修正型号时保留故障线索。
                for event in reversed(evs):
                    if event["kind"] == "correction":
                        correction = event["payload"].get("quote") or event["payload"].get(
                            "text", ""
                        )
                        correction = re.split(r"而是|改成|应为|说错了[，, ]*是", correction)[-1]
                        if any(
                            kw in correction for _, _, words in SYMPTOM_PATTERNS for kw in words
                        ):
                            primary_text = correction
                            category = infer_category(correction) or category
                        break
                label, fp = cluster_symptom(category, primary_text)
                cluster = cluster_acc.setdefault(
                    fp,
                    {
                        "fingerprint": fp,
                        "category": category,
                        "category_name": CATEGORY_LABELS[category],
                        "label": label,
                        "issue_count": 0,
                        "advice_count": 0,
                        "resolved_count": 0,
                        "feedback_count": 0,
                        "reopen_count": 0,
                        "handoff_count": 0,
                        "samples": [],
                        "knowledge_ids": set(),
                    },
                )
                cluster["issue_count"] += 1
                if advice_events:
                    cluster["advice_count"] += 1
                if is_resolved:
                    cluster["resolved_count"] += 1
                if issue_feedbacks:
                    cluster["feedback_count"] += 1
                if is_reopen:
                    cluster["reopen_count"] += 1
                if is_handoff:
                    cluster["handoff_count"] += 1
                cluster["knowledge_ids"].update(outcomes)
                sample = sanitize_experience_text(primary_text, max_len=80)
                if sample and sample not in cluster["samples"] and len(cluster["samples"]) < 4:
                    cluster["samples"].append(sample)

        knowledge_outcomes = []
        for stat in knowledge_acc.values():
            weight = compute_weight(
                stat["outcome_count"],
                stat["resolved_count"],
                stat["feedback_count"],
                stat["reopen_count"],
                stat["handoff_count"],
            )
            knowledge_outcomes.append(
                {
                    **stat,
                    "resolution_rate": round(stat["resolved_count"] / stat["outcome_count"], 3)
                    if stat["outcome_count"]
                    else None,
                    "weight": weight,
                }
            )
        knowledge_outcomes.sort(key=lambda x: (-x["advice_count"], -x["weight"], x["knowledge_id"]))

        clusters = []
        for c in cluster_acc.values():
            res_rate = round(c["resolved_count"] / c["issue_count"], 3)
            handoff_rate = round(c["handoff_count"] / c["issue_count"], 3)
            blind_spot = (
                c["advice_count"] == 0
                or c["handoff_count"] * 2 >= c["issue_count"]
                or (
                    c["resolved_count"] * 5 < c["issue_count"] * 2
                    and bool(c["feedback_count"] or c["reopen_count"])
                )
            )
            clusters.append(
                {
                    **c,
                    "knowledge_ids": sorted(c["knowledge_ids"]),
                    "resolution_rate": res_rate,
                    "handoff_rate": handoff_rate,
                    "blind_spot": blind_spot,
                }
            )
        clusters.sort(key=lambda x: (-x["issue_count"], -x["handoff_count"], x["label"]))

        total_issues = len(issue_rows)
        return {
            "scanned_issues": total_issues,
            "scanned_events": scanned_events,
            "resolved_issues": resolved_issues,
            "handoff_issues": handoff_issues,
            "feedback_events": feedback_total,
            "overall_resolution_rate": round(resolved_issues / total_issues, 3)
            if total_issues
            else 0.0,
            "overall_handoff_rate": round(handoff_issues / total_issues, 3)
            if total_issues
            else 0.0,
            "knowledge_outcomes": knowledge_outcomes,
            "frequent_clusters": clusters,
        }

    def _draft_from_cluster(
        self, cluster: dict, *, use_llm: bool, refinement: dict | None = None
    ) -> dict:
        """为高频盲区症状生成标准排查经验草案；可选使用现有模型润色，失败自动回退模板。"""
        cat_name = cluster["category_name"]
        label = cluster["label"]
        samples = cluster["samples"]
        question = f"{cat_name}{label}怎么排查？"
        # 代表样本仅作为审核证据，不把截断的用户原话当作跨用户触发词。
        aliases = [label]
        for _, pattern_label, terms in SYMPTOM_PATTERNS:
            if pattern_label == label:
                aliases.extend(
                    term for term in terms if len(term) >= 3 and any(term in s for s in samples)
                )
                break
        aliases = list(dict.fromkeys(aliases))[:8]
        missing = [
            f"请确认具体{cat_name}型号、使用系统（Windows/macOS/手机）以及出现问题前的操作或连接方式"
        ]
        answer = (
            f"针对高频售后问题「{cat_name} - {label}」（基于 {cluster['issue_count']} 起脱敏案例，"
            f"转人工 {cluster['handoff_count']} 次），建议按顺序排查："
            f"1. 核对连接方式、电量与基础供电状态；"
            f"2. 在另一台设备或更换接口/线缆进行交叉测试以排除主机环境问题；"
            f"3. 尝试重置设备配对或恢复出厂设置；"
            f"4. 若跨设备复现仍无效，请记录型号与测试现象转人工或按售后规则处理。"
        )
        reply = (
            f"遇到{cat_name}「{label}」问题，可以先按这几步排查：\n"
            f"1. 先确认设备电量充足、接口插紧或蓝牙已重新配对；\n"
            f"2. 换一台电脑/手机或换一个 USB 口测试，确认是不是当前设备环境导致；\n"
            f"3. 尝试重置设备或重新安装/更新官方驱动；\n"
            f"如果换设备后还是同样问题，告诉我您的具体型号和刚才测试的结果，我帮您进一步判断或转接人工客服。"
        )
        draft = {
            "question": question,
            "answer": answer,
            "customer_reply": reply,
            "applicability": (
                f"通用低风险排查（来自 {cluster['issue_count']} 起脱敏案例，需管理员审核确认）"
            ),
            "aliases": aliases,
            "required_context": [],
            "missing_information": missing,
        }
        if use_llm and self.model is not None:
            self._refine_draft(
                draft,
                refinement=refinement,
                kind="new_solution",
                category_name=cat_name,
                topic=label,
                samples=samples,
                stats={
                    "issue_count": cluster["issue_count"],
                    "resolved_count": cluster["resolved_count"],
                    "feedback_count": cluster["feedback_count"],
                    "handoff_count": cluster["handoff_count"],
                },
            )
        return draft

    def _draft_from_underperforming(
        self, stat: dict, static_meta: dict | None, *, use_llm: bool, refinement: dict | None = None
    ) -> dict:
        """为高频失效的已有知识生成优化草案，重点补充缺失条件与替代排查路径。"""
        cat_name = CATEGORY_LABELS.get(stat["category"], "数码设备")
        base_q = (static_meta or {}).get("question") or stat["title"]
        base_a = (static_meta or {}).get("answer") or ""
        aliases = list(dict.fromkeys([base_q, *((static_meta or {}).get("aliases") or [])]))[:8]
        missing = [
            "请补充具体型号、连接模式（有线/2.4G/蓝牙）以及已尝试过的排查步骤，以便给出更精准方案"
        ]
        answer = (
            f"针对已有方案 {stat['knowledge_id']}（给出 {stat['advice_count']} 次、"
            f"解决 {stat['resolved_count']} 次、无效反馈 {stat['feedback_count']} 次、"
            f"转人工 {stat['handoff_count']} 次）的优化草案："
            f"在常规基础排查之外，优先核对连接模式与跨设备复现情况，避免重复无效建议；"
            f"如基础步骤无效，直接收集型号与现象摘要以便快速升级人工。"
            + (f"（原方案摘要：{base_a[:180]}）" if base_a else "")
        )
        reply = (
            f"关于「{base_q}」，为避免重复无效操作，建议先确认：\n"
            f"1. 您的设备具体型号和当前连接方式（有线 / 接收器 / 蓝牙）；\n"
            f"2. 换一台设备或接口后问题是否依然存在；\n"
            f"3. 如果常规重启/重配对已经试过仍未恢复，很可能是固件或硬件异常，"
            f"可以直接告诉我测试结果，我为您安排进一步处理。"
        )
        draft = {
            "question": base_q,
            "answer": answer,
            "customer_reply": reply,
            "applicability": (static_meta or {}).get("applicability")
            or f"通用低风险排查（优化自 {stat['knowledge_id']}，需管理员审核）",
            "aliases": aliases,
            "required_context": (static_meta or {}).get("required_context") or [],
            "incompatible_context": (static_meta or {}).get("incompatible_context") or [],
            "missing_information": missing,
        }
        if use_llm and self.model is not None:
            self._refine_draft(
                draft,
                refinement=refinement,
                kind="optimize_existing",
                category_name=cat_name,
                topic=base_q,
                samples=[base_a[:120]] if base_a else [],
                stats={
                    "knowledge_id": stat["knowledge_id"],
                    "advice_count": stat["advice_count"],
                    "resolved_count": stat["resolved_count"],
                    "feedback_count": stat["feedback_count"],
                    "reopen_count": stat["reopen_count"],
                    "handoff_count": stat["handoff_count"],
                },
            )
        return draft

    def _refine_draft(
        self,
        draft: dict,
        *,
        kind: str,
        category_name: str,
        topic: str,
        samples: list[str],
        stats: dict,
        refinement: dict | None = None,
    ) -> None:
        """用脱敏摘要润色草案，失败保留原模板，空缺失项沿用模板提示。"""
        prompt = (
            "你是数码售后知识工程师。请仅基于以下脱敏统计与症状摘要，生成一条保守、低风险、可核查的排查经验草案。"
            "禁止编造具体型号参数、禁止承诺退货退款资格或绕过售后政策。\n"
            f"类型：{kind}\n品类：{category_name}\n主题：{topic}\n"
            f"统计：{json.dumps(stats, ensure_ascii=False)}\n"
            f"脱敏用户症状样本：{json.dumps(samples, ensure_ascii=False)}"
        )
        if refinement is not None:
            refinement["attempted"] += 1
        try:
            structured = self.model.with_structured_output(DraftRefinement)
            refined = structured.invoke(prompt)
        except Exception:
            return
        if refined is None:
            return
        if refinement is not None:
            refinement["succeeded"] += 1
        draft.update(
            question=refined.question,
            answer=refined.answer,
            customer_reply=refined.customer_reply,
            aliases=list(dict.fromkeys([*draft["aliases"], *refined.aliases]))[:8],
            missing_information=refined.missing_information or draft["missing_information"],
        )

    def run_evolution(
        self, *, min_frequency: int = 2, use_llm: bool = False, trigger: str = "manual"
    ) -> dict:
        """执行一次完整演化：Tier1自动更新已有方案权重，Tier2生成/更新待审经验草案。"""
        min_frequency = max(1, int(min_frequency))
        static_index = self._load_static_knowledge_index()
        signals = self._analyze_signals(static_index)

        weights_updated = 0
        for outcome in signals["knowledge_outcomes"]:
            changed = self.evolution.upsert_stat(
                knowledge_id=outcome["knowledge_id"],
                category=outcome["category"],
                title=outcome["title"],
                advice_count=outcome["advice_count"],
                outcome_count=outcome["outcome_count"],
                resolved_count=outcome["resolved_count"],
                feedback_count=outcome["feedback_count"],
                reopen_count=outcome["reopen_count"],
                handoff_count=outcome["handoff_count"],
                weight=outcome["weight"],
            )
            if changed:
                weights_updated += 1

        created, updated = 0, 0
        refinement = {"attempted": 0, "succeeded": 0}
        protected = self.evolution.protected_fingerprints() if use_llm else set()
        # 1. 高频盲区 -> 新增方案草案
        for cluster in signals["frequent_clusters"]:
            if cluster["issue_count"] < min_frequency or not cluster["blind_spot"]:
                continue
            draft = self._draft_from_cluster(
                cluster,
                use_llm=use_llm and cluster["fingerprint"] not in protected,
                refinement=refinement,
            )
            action, _ = self.evolution.upsert_proposal(
                fingerprint=cluster["fingerprint"],
                kind="new_solution",
                category=cluster["category"],
                target_knowledge_id=None,
                **draft,
                evidence_summary=cluster["samples"],
                sample_count=cluster["issue_count"],
                metrics={
                    "issue_count": cluster["issue_count"],
                    "resolved_count": cluster["resolved_count"],
                    "feedback_count": cluster["feedback_count"],
                    "handoff_count": cluster["handoff_count"],
                    "resolution_rate": cluster["resolution_rate"],
                    "handoff_rate": cluster["handoff_rate"],
                },
            )
            if action == "created":
                created += 1
            else:
                updated += 1

        # 2. 高失效已有方案 -> 优化草案
        for outcome in signals["knowledge_outcomes"]:
            category = outcome["category"]
            if category not in CATEGORY_LABELS or outcome["outcome_count"] < min_frequency:
                continue
            negatives = (
                outcome["feedback_count"] + outcome["reopen_count"] + outcome["handoff_count"]
            )
            if outcome["resolved_count"] * 2 >= outcome["outcome_count"] or negatives < 1:
                continue
            fingerprint = f"optimize:{outcome['knowledge_id']}"
            draft = self._draft_from_underperforming(
                outcome,
                static_index.get(outcome["knowledge_id"]),
                use_llm=use_llm and fingerprint not in protected,
                refinement=refinement,
            )
            action, _ = self.evolution.upsert_proposal(
                fingerprint=fingerprint,
                kind="optimize_existing",
                category=category,
                target_knowledge_id=outcome["knowledge_id"],
                **draft,
                evidence_summary=[
                    f"目标知识 {outcome['knowledge_id']} 给出 {outcome['advice_count']} 次，"
                    f"解决 {outcome['resolved_count']} 次，"
                    f"无效反馈 {outcome['feedback_count']} 次，"
                    f"转人工 {outcome['handoff_count']} 次"
                ],
                sample_count=outcome["advice_count"],
                metrics={
                    "advice_count": outcome["advice_count"],
                    "outcome_count": outcome["outcome_count"],
                    "resolved_count": outcome["resolved_count"],
                    "feedback_count": outcome["feedback_count"],
                    "reopen_count": outcome["reopen_count"],
                    "handoff_count": outcome["handoff_count"],
                    "resolution_rate": outcome["resolution_rate"],
                    "weight": outcome["weight"],
                },
            )
            if action == "created":
                created += 1
            else:
                updated += 1

        run = self.evolution.record_run(
            trigger=trigger,
            use_llm=use_llm,
            min_frequency=min_frequency,
            scanned_issues=signals["scanned_issues"],
            scanned_events=signals["scanned_events"],
            weights_updated=weights_updated,
            proposals_created=created,
            proposals_updated=updated,
            summary={
                "refinement": refinement,
                "overall_resolution_rate": signals["overall_resolution_rate"],
                "overall_handoff_rate": signals["overall_handoff_rate"],
                "cluster_count": len(signals["frequent_clusters"]),
            },
        )
        return {"run": run, "signals": signals}

    def overview(self) -> dict:
        """生成管理员看板所需的完整状态快照（演化程度、统计、聚类、草案、历史运行）。"""
        signals = self.analyze_signals()
        stats = self.evolution.list_stats()
        proposals = self.evolution.list_proposals()
        runs = self.evolution.list_runs(limit=15)
        counts = {
            "draft": sum(1 for p in proposals if p["status"] == "draft"),
            "published": sum(1 for p in proposals if p["status"] == "published"),
            "rejected": sum(1 for p in proposals if p["status"] == "rejected"),
            "rolled_back": sum(1 for p in proposals if p["status"] == "rolled_back"),
        }
        return {
            "metrics": {
                "scanned_issues": signals["scanned_issues"],
                "scanned_events": signals["scanned_events"],
                "resolved_issues": signals["resolved_issues"],
                "handoff_issues": signals["handoff_issues"],
                "feedback_events": signals["feedback_events"],
                "overall_resolution_rate": signals["overall_resolution_rate"],
                "overall_handoff_rate": signals["overall_handoff_rate"],
                "tracked_knowledge": len(stats),
                "tuned_weights": sum(1 for s in stats if abs(float(s["weight"]) - 1.0) > 1e-4),
                **counts,
                "run_count": self.evolution.run_count(),
                "last_run_at": runs[0]["created_at"] if runs else None,
            },
            "frequent_clusters": signals["frequent_clusters"][:30],
            "knowledge_stats": stats,
            "proposals": proposals,
            "runs": runs,
        }

    def export_ragflow(self, output_dir: Path) -> dict:
        """将已发布（published）的进化经验导出为标准RAGFlow知识文档与清单。"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        published = self.evolution.list_proposals(status="published")
        exported_at = datetime.now(timezone.utc).isoformat()
        sections = [
            "# 售后演化经验知识库（已人工审核发布）",
            "",
            f"> 导出时间：{exported_at}",
            f"> 数据来源：evolved_experience（仅包含管理员审核通过的 {len(published)} 条经验；"
            "仅用于基础排查与补问，不替代退货资格或平台规则）",
            "",
        ]
        manifest = []
        for item in published:
            cat_name = CATEGORY_LABELS.get(item["category"], item["category"])
            kind_text = (
                f"优化已有方案 {item['target_knowledge_id']}"
                if item["target_knowledge_id"]
                else "高频盲区新增经验"
            )
            required = "；".join(" / ".join(g) for g in item["required_context"])
            sections.extend(
                [
                    f"## {item['id']}｜{cat_name}｜{item['question']}",
                    "",
                    f"- **品类**：{cat_name}（{item['category']}）",
                    f"- **版本**：v{item['version']}",
                    f"- **类型**：{kind_text}",
                    f"- **适用条件**：{item['applicability']}",
                    f"- **必要环境（组间均须满足）**：{required or '无'}",
                    f"- **排除环境**：{'、'.join(item['incompatible_context']) or '无'}",
                    f"- **口语别名**：{'、'.join(item['aliases']) or '无'}",
                    f"- **支撑脱敏案例数**：{item['sample_count']}",
                    f"- **建议补问项**：{'；'.join(item['missing_information']) or '无'}",
                    "",
                    "### 标准排查方案",
                    item["answer"],
                    "",
                    "### 客服建议回复",
                    item["customer_reply"],
                    "",
                ]
            )
            manifest.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "question": item["question"],
                    "version": item["version"],
                    "sample_count": item["sample_count"],
                    "published_at": item["published_at"],
                }
            )
        markdown = "\n".join(sections).strip() + "\n"
        md_path = output_dir / "evolved_after_sales_knowledge.md"
        manifest_path = output_dir / "evolved_manifest.json"
        md_path.write_text(markdown, encoding="utf-8")
        manifest_path.write_text(
            json.dumps(
                {"exported_at": exported_at, "count": len(manifest), "items": manifest},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return {
            "count": len(published),
            "markdown_path": str(md_path),
            "manifest_path": str(manifest_path),
            "preview": markdown[:4000],
        }
