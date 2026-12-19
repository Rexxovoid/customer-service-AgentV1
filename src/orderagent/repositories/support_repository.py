import re
from collections.abc import Collection
from pathlib import Path

from orderagent.repositories.json_records import load_records
from orderagent.schemas.support_schema import SupportKnowledge, SupportQuery
from orderagent.support_symptoms import (
    SAFETY_RISK_TERMS,
    adapt_experience_reply,
    has_safety_risk_term,
    symptom_label,
)

__all__ = [
    "SAFETY_RISK_TERMS",
    "JsonSupportRepository",
    "extract_troubleshooting_actions",
    "extract_user_tried_clauses",
    "has_safety_risk_term",
    "is_solution_attempted",
    "normalize_evidence_text",
    "normalize_issue",
]

_ACTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("channel_balance", re.compile(r"声道平衡|左右平衡|声道设置|平衡是否居中|声道调到|左右声道")),
    ("output_device", re.compile(r"输出设备|默认播放设备|默认音频设备|播放设备选")),
    (
        "battery_power",
        re.compile(
            r"(?:确认|检查|查看).{0,4}电量|剩余电量|电量(?:是否|充足|够不够|不足)|"
            r"有没有电|是否有电|充满电|充电盒有电|确认供电|更换电池|电池电量"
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
            r"换(?:一?台|另?一台|个|其他|别的)?(?:设备|手机|电脑)|"
            r"(?:另一台|其他|别的)(?:设备|手机|电脑)(?:上|对比)?测试"
        ),
    ),
    (
        "replug_usb",
        re.compile(r"拔下.*插|重新插|重插|插紧|直连电脑|不要经过扩展坞|usb集线器"),
    ),
    (
        "switch_usb_port",
        re.compile(
            r"换(?:了)?(?:一?个|其他|别的|另?一个)?"
            r"(?:电脑自带的)?(?:usb)?(?:接口|端口|口)"
        ),
    ),
    ("clean_sensor", re.compile(r"底部光孔|清理.*遮挡|传感器.*异物|外部浮尘")),
    ("backlight_brightness", re.compile(r"调亮背光|调节亮度|背光亮度|调高亮度|fn\+")),
    ("mute_input_mic", re.compile(r"开静音|输入设备|录音权限")),
    ("switch_app", re.compile(r"换个播放软件|换个软件|换个网页|空白页面|空白记事本")),
    ("anc_mode", re.compile(r"降噪还是通透|通透模式|降噪模式|耳塞是否贴合")),
    ("charge_cable", re.compile(r"原装充电线|原装线|换.*充电线|常规充电口")),
)
_TRIED_CLAUSE_SPLIT_RE = re.compile(r"[，,。！？!?;；\n]+")
_TRIED_MARKER_RE = re.compile(
    r"已经|试过|试了|检查过|查过|调过|看过了|配对过|重连过|换过|插过|拔插过|重置过|确认过"
)
_UNTRIED_PREFIX_RE = re.compile(r"还没|尚未|没试过|没检查|未检查|没有检查|没有试|没试")


def normalize_issue(text: str) -> str:
    """统一症状文本大小写并去除空白和常见标点，便于匹配有限别名。"""
    return re.sub(r"[\s，。！？、,.!?]", "", text.casefold())


def normalize_evidence_text(text: str) -> str:
    """归一化知识与排查正文（去空白与常见标点），用于重复证据与重复排查识别。"""
    return re.sub(r"[\s，。！？、；：,.!?;:·\-—（）()\[\]【】]+", "", (text or "").casefold())


def extract_troubleshooting_actions(text: str) -> frozenset[str]:
    """提取文本中明确提到的具体排查操作标签，用于同操作去重，不推断未知步骤。"""
    low = (text or "").casefold()
    if not low:
        return frozenset()
    return frozenset(name for name, pattern in _ACTION_PATTERNS if pattern.search(low))


def extract_user_tried_clauses(statements: Collection[str]) -> tuple[str, ...]:
    """仅提取用户明确表示已执行过的排查分句，忽略未尝试或否定表达。"""
    tried: list[str] = []
    for text in statements:
        for clause in _TRIED_CLAUSE_SPLIT_RE.split(text or ""):
            piece = clause.strip()
            if not piece:
                continue
            low = piece.casefold()
            if _UNTRIED_PREFIX_RE.search(low) or not _TRIED_MARKER_RE.search(low):
                continue
            if extract_troubleshooting_actions(low):
                tried.append(piece)
    return tuple(dict.fromkeys(tried))


def is_solution_attempted(
    answer: str,
    attempted_solutions: Collection[str],
    customer_reply: str = "",
    *,
    user_statements: Collection[str] = (),
) -> bool:
    """按原文、归一化正文及同问题已知操作集合检查方案是否已提供，避免换文案复读。"""
    if not attempted_solutions:
        return False
    if answer in attempted_solutions or (customer_reply and customer_reply in attempted_solutions):
        return True
    norm_attempts = {normalize_evidence_text(item) for item in attempted_solutions if item}
    norm_attempts.discard("")
    if not norm_attempts:
        return False
    norm_answer = normalize_evidence_text(answer)
    norm_reply = normalize_evidence_text(customer_reply)
    if (bool(norm_answer) and norm_answer in norm_attempts) or (
        bool(norm_reply) and norm_reply in norm_attempts
    ):
        return True
    candidate_actions = extract_troubleshooting_actions(customer_reply or answer)
    if not candidate_actions and customer_reply:
        candidate_actions = extract_troubleshooting_actions(answer)
    if not candidate_actions:
        return False
    attempted_actions: set[str] = set()
    for item in attempted_solutions:
        attempted_actions.update(extract_troubleshooting_actions(item))
    for clause in extract_user_tried_clauses(user_statements):
        attempted_actions.update(extract_troubleshooting_actions(clause))
    return candidate_actions <= attempted_actions


class JsonSupportRepository:
    """按症状及别名进行保守匹配，受知识来源声明的适用条件约束。"""

    def __init__(self, paths: list[Path], *, evolution_repository=None):
        """读取指定知识文件，校验记录结构及跨文件ID唯一性；可选挂载经验演化库。"""
        self._evolution = evolution_repository
        records = load_records(
            paths,
            SupportKnowledge,
            key=lambda row: row.id,
            error="故障知识无法加载，请检查文件、字段和重复ID。",
        )
        self._records = list(records.values())
        self._by_id = records
        self._by_category: dict[str, list[SupportKnowledge]] = {}
        self._static_terms: dict[str, tuple[str, ...]] = {}
        self._static_exact_by_category: dict[str, dict[str, set[str]]] = {}
        for row in self._records:
            self._by_category.setdefault(row.category, []).append(row)
            self._static_terms[row.id] = tuple(
                term
                for term in map(normalize_issue, [row.question, *row.aliases])
                if term
            )
            q_norm = normalize_issue(row.question)
            if q_norm:
                self._static_exact_by_category.setdefault(row.category, {}).setdefault(
                    q_norm, set()
                ).add(row.id)

    def _merge_target_constraints(self, item: SupportKnowledge) -> SupportKnowledge:
        """旧草案可能尚未保存排除项，当前静态知识收紧条件也必须立即生效。"""
        target = self._by_id.get(item.source.get("target_knowledge_id"))
        if not target:
            return item
        groups = item.required_context + [
            group for group in target.required_context if group not in item.required_context
        ]
        return item.model_copy(
            update={
                "required_context": groups,
                "incompatible_context": list(
                    dict.fromkeys([*target.incompatible_context, *item.incompatible_context])
                ),
            }
        )

    def _load_evolution(self, query: SupportQuery) -> tuple[Collection[SupportKnowledge], dict]:
        if self._evolution is None or query.task != "quality":
            return (), {}
        try:
            if hasattr(self._evolution, "online_snapshot"):
                published, weights, _ = self._evolution.online_snapshot(query.category)
                return published, weights
            return self._evolution.published_knowledge(), self._evolution.weight_map()
        except Exception:
            return (), {}

    def find(self, query: SupportQuery) -> SupportKnowledge | None:
        """优先匹配上下文条件更具体的知识，同具体度按经验权重排序，无适用记录返回None。"""
        published, weights = self._load_evolution(query)
        return self.match(query, published, weights)

    def find_experience(
        self,
        query: SupportQuery,
        *,
        candidate_ids: Collection[str] | None = None,
    ) -> SupportKnowledge | None:
        """只把同一检索规则选中的适用经验交给远端选择器，不复用澄清或已给方案。"""
        published, weights = self._load_evolution(query)
        row = self.match(query, published, weights, candidate_ids=candidate_ids)
        user_statements = (*query.original_statements, query.issue)
        if (
            row
            and row.data_origin == "evolved_experience"
            and row.id not in self._by_id
            and row.source.get("proposal_id") == row.id
            and row.source.get("handling") == "basic_troubleshooting"
            and not is_solution_attempted(
                row.answer,
                query.attempted_solutions,
                adapt_experience_reply(row, query),
                user_statements=user_statements,
            )
            and len(row.answer) <= 2500
        ):
            return row
        return None

    def verify_experience(
        self,
        experience: SupportKnowledge,
        query: SupportQuery,
        *,
        candidate_ids: Collection[str] | None = None,
        snapshot_rev: int | None = None,
    ) -> bool:
        """返回前实时复核已选经验：优先按主键校验，版本变更时回退完整重查。"""
        if self._evolution is not None and hasattr(self._evolution, "verify_published_experience"):
            live, unchanged = self._evolution.verify_published_experience(
                experience.id, snapshot_rev=snapshot_rev
            )
            if live is None:
                return False
            if self._merge_target_constraints(live) != experience:
                if hasattr(self._evolution, "invalidate_snapshot"):
                    self._evolution.invalidate_snapshot()
                return False
            if unchanged:
                return True
        return self.find_experience(query, candidate_ids=candidate_ids) == experience

    def explain_skipped_experience(
        self,
        query: SupportQuery,
        *,
        candidate_ids: Collection[str] | None = None,
    ) -> tuple[str, str | None] | None:
        """在缓存的同品类已发布经验中给出首个匹配但被跳过的原因（只读元数据，不扫描全库）。"""
        published, _ = self._load_evolution(query)
        if not published:
            return None
        issue = normalize_issue(query.issue)
        environment = query.environment.casefold()
        risk_signal = has_safety_risk_term(
            " ".join([query.issue, query.environment, *query.original_statements])
        )
        symptom = symptom_label(query.category, query.issue)
        exact_static = self._static_exact_by_category.get(query.category, {}).get(issue, set())
        for raw_item in published:
            if raw_item.category != query.category:
                continue
            item = self._merge_target_constraints(raw_item)
            terms = tuple(t for t in map(normalize_issue, [item.question, *item.aliases]) if t)
            if not any(term in issue for term in terms):
                continue
            if symptom and item.source.get("symptom") not in {None, "", symptom}:
                continue
            target_id = item.source.get("target_knowledge_id") or None
            if risk_signal:
                return "safety_risk_in_query", target_id
            if candidate_ids is not None and item.id in candidate_ids:
                return "id_conflict", target_id
            if candidate_ids is not None and target_id and target_id not in candidate_ids:
                return "target_chunk_missing", target_id
            is_remote_target = bool(
                candidate_ids is not None
                and target_id
                and target_id in candidate_ids
                and target_id not in self._by_id
            )
            if exact_static and not is_remote_target and (target_id or "") not in exact_static:
                return "exact_static_title", target_id
            if any(term.casefold() in environment for term in item.incompatible_context):
                return "incompatible_context", target_id
            if is_solution_attempted(
                item.answer,
                query.attempted_solutions,
                adapt_experience_reply(item, query),
                user_statements=(*query.original_statements, query.issue),
            ):
                return "already_attempted", target_id
            if item.required_context and not all(
                any(term.casefold() in environment for term in group)
                for group in item.required_context
            ):
                return "missing_required_context", target_id
            if not item.required_context and not self._legacy_applicable(
                item.applicability, environment
            ):
                return "missing_required_context", target_id
        return None

    @property
    def static_records(self):
        return tuple(self._records)

    def match(
        self,
        query,
        published,
        weights,
        *,
        candidate_ids: Collection[str] | None = None,
    ):
        """在线检索和离线回放共用匹配规则。快照由调用者提供，不修改知识。"""
        issue = normalize_issue(query.issue)
        environment = query.environment.casefold()
        risk_signal = has_safety_risk_term(
            " ".join([query.issue, query.environment, *query.original_statements])
        )
        related = None
        records = list(self._by_category.get(query.category, ()))
        if query.task != "quality":
            published, weights = (), {}
        symptom = symptom_label(query.category, query.issue) if published else None
        existing_ids = {r.id for r in records}
        exact_static = (
            self._static_exact_by_category.get(query.category, {}).get(issue, set())
            if published
            else set()
        )
        for item in published:
            if item.category != query.category:
                continue
            target_id = item.source.get("target_knowledge_id") or ""
            # 远端质量检索模式下，禁止与云端分块同 ID，
            # 且带 target_knowledge_id 仅在原分块命中时参与。
            if candidate_ids is not None and item.id in candidate_ids:
                continue
            if candidate_ids is not None and target_id and target_id not in candidate_ids:
                continue
            # 宽泛别名不能抢占另一条已有静态知识的完整问题标题；远端同目标优化不受静态标题压制。
            is_remote_target = bool(
                candidate_ids is not None
                and target_id
                and target_id in candidate_ids
                and target_id not in self._by_id
            )
            if exact_static and not is_remote_target and target_id not in exact_static:
                continue
            if item.id not in existing_ids:
                records.append(self._merge_target_constraints(item))
                existing_ids.add(item.id)
        ordered = sorted(
            records,
            key=lambda row: (
                len(row.required_context),
                weights.get(row.id, 1.0),
                2
                if (
                    candidate_ids is not None
                    and row.data_origin == "evolved_experience"
                    and bool(row.source.get("target_knowledge_id"))
                    and row.source.get("target_knowledge_id") in candidate_ids
                )
                else (1 if row.data_origin == "evolved_experience" else 0),
            ),
            reverse=True,
        )
        for row in ordered:
            if row.category != query.category:
                continue
            if row.data_origin == "evolved_experience":
                # 防止“麦克风没声音”触发播放无声经验，或将普通排查套到异常发热等高风险场景。
                if symptom and row.source.get("symptom") not in {None, "", symptom}:
                    continue
                if risk_signal:
                    continue
            if any(term.casefold() in environment for term in row.incompatible_context):
                continue
            terms = self._static_terms.get(row.id)
            if terms is None:
                terms = tuple(
                    t for t in map(normalize_issue, [row.question, *row.aliases]) if t
                )
            if not any(term in issue for term in terms):
                continue
            if row.required_context:
                applicable = all(
                    any(term.casefold() in environment for term in group)
                    for group in row.required_context
                )
            else:
                # 旧摘要没有显式条件组，按适用范围保守判断，不能视为通用方案。
                applicable = self._legacy_applicable(row.applicability, environment)
            if applicable:
                if not is_solution_attempted(
                    row.answer,
                    query.attempted_solutions,
                    adapt_experience_reply(row, query),
                    user_statements=(*query.original_statements, query.issue),
                ):
                    return row.model_copy(deep=True)
                related = related or row.model_copy(deep=True)
            elif (not environment or row.clarify_on_partial_context) and row.source.get(
                "handling", "basic_troubleshooting"
            ) in {
                "basic_troubleshooting",
                "return_eligible",
            }:
                # 已命中症状但环境未知，不假装适用，也不把已知不匹配当成缺项。
                related = related or row.model_copy(
                    deep=True,
                    update={
                        "source": {**row.source, "handling": "clarify"},
                        "missing_information": [
                            "需核对的条件：" + " / ".join(group)
                            for group in row.required_context
                            if not any(term.casefold() in environment for term in group)
                        ]
                        or ["设备型号、系统或连接环境；相关规则条件：" + row.applicability],
                    },
                )
        return related

    @staticmethod
    def _legacy_applicable(applicability: str, environment: str) -> bool:
        """按旧知识的适用说明核对环境；无法确认型号或范围时不套用该方案。"""
        if applicability.startswith("通用低风险"):
            return True
        for brand, aliases in {
            "Windows": ("windows", "win10", "win11"),
            "Logitech": ("logitech", "罗技"),
            "Corsair": ("corsair", "海盗船"),
            "Sony": ("sony", "索尼"),
            "Surface/Microsoft": ("surface", "microsoft", "微软"),
        }.items():
            if applicability.startswith(brand):
                # 需要具体型号等证据的旧记录无法在此可靠确认，交由人工处理。
                if "型号" in applicability or "配对键" in applicability or "限" in applicability:
                    return False
                return any(alias in environment for alias in aliases)
        return False
