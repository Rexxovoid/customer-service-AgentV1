import re
from pathlib import Path

from orderagent.repositories.json_records import load_records
from orderagent.schemas.support_schema import SupportKnowledge, SupportQuery
from orderagent.support_symptoms import symptom_label


def normalize_issue(text: str) -> str:
    """统一症状文本大小写并去除空白和常见标点，便于匹配有限别名。"""
    return re.sub(r"[\s，。！？、,.!?]", "", text.casefold())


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

    def find(self, query: SupportQuery) -> SupportKnowledge | None:
        """优先匹配上下文条件更具体的知识，同具体度按经验权重排序，无适用记录返回None。"""
        published, weights = [], {}
        if self._evolution is not None and query.task == "quality":
            try:
                published = self._evolution.published_knowledge()
                weights = self._evolution.weight_map()
            except Exception:
                published, weights = [], {}
        return self.match(query, published, weights)

    def find_experience(self, query: SupportQuery) -> SupportKnowledge | None:
        """只把同一检索规则选中的适用经验交给远端选择器，不复用澄清或已给方案。"""
        row = self.find(query)
        if (
            row
            and row.data_origin == "evolved_experience"
            and row.id not in self._by_id
            and row.source.get("proposal_id") == row.id
            and row.source.get("handling") == "basic_troubleshooting"
            and row.answer not in query.attempted_solutions
            and len(row.answer) <= 2500
        ):
            return row
        return None

    @property
    def static_records(self):
        return tuple(self._records)

    def match(self, query, published, weights):
        """在线检索和离线回放共用匹配规则。快照由调用者提供，不修改知识。"""
        issue = normalize_issue(query.issue)
        environment = query.environment.casefold()
        symptom = symptom_label(query.category, query.issue) if published else None
        related = None
        records = list(self._records)
        if query.task != "quality":
            published, weights = [], {}
        existing_ids = {r.id for r in records}
        exact_static = (
            {
                row.id
                for row in self._records
                if row.category == query.category and normalize_issue(row.question) == issue
            }
            if published
            else set()
        )
        for item in published:
            # 宽泛别名不能抢占另一条已有知识的完整问题标题。
            if exact_static and item.source.get("target_knowledge_id") not in exact_static:
                continue
            if item.id not in existing_ids:
                # 旧草案可能尚未保存排除项，当前静态知识收紧条件也必须立即生效。
                target = self._by_id.get(item.source.get("target_knowledge_id"))
                if target:
                    groups = item.required_context + [
                        group
                        for group in target.required_context
                        if group not in item.required_context
                    ]
                    item = item.model_copy(
                        update={
                            "required_context": groups,
                            "incompatible_context": list(
                                dict.fromkeys(
                                    [
                                        *target.incompatible_context,
                                        *item.incompatible_context,
                                    ]
                                )
                            ),
                        }
                    )
                records.append(item)
                existing_ids.add(item.id)
        ordered = sorted(
            records,
            key=lambda row: (
                len(row.required_context),
                weights.get(row.id, 1.0),
                1 if row.data_origin == "evolved_experience" else 0,
            ),
            reverse=True,
        )
        for row in ordered:
            if row.category != query.category:
                continue
            if row.data_origin == "evolved_experience":
                # 防止“麦克风没声音”触发播放无声经验，或将普通排查套到异常发热场景。
                if symptom and row.source.get("symptom") not in {None, "", symptom}:
                    continue
                if any(
                    term in issue + environment
                    for term in (
                        "鼓包",
                        "冒烟",
                        "发烫",
                        "过热",
                        "烫手",
                        "烧糊",
                        "焦味",
                        "烧焦",
                        "异味",
                        "漏液",
                        "进水",
                        "起火",
                    )
                ):
                    continue
            if any(term.casefold() in environment for term in row.incompatible_context):
                continue
            if not any(
                term and term in issue
                for term in map(normalize_issue, [row.question, *row.aliases])
            ):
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
                if row.answer not in query.attempted_solutions:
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
