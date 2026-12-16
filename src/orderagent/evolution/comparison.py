"""在同一知识快照上对比发布前后的检索结果，不接触用户会话或远程服务。"""

import time

from orderagent.repositories.support_repository import JsonSupportRepository, normalize_issue
from orderagent.schemas.support_schema import SupportQuery


def compare_retrieval(
    path, published, weights, candidate, item, min_users, rank, *, preview_cases=None
):
    repo = JsonSupportRepository([path] if path else [])
    category = candidate.category
    target_id = item["target_knowledge_id"]
    static = [row for row in repo.static_records if row.category == category]
    target = next((row for row in static if row.id == target_id), None)
    after = [row for row in published if row.id != candidate.id]
    after.insert(rank, candidate)
    groups = candidate.required_context + (target.required_context if target else [])
    environment = " ".join(dict.fromkeys(group[0] for group in groups if group))
    samples = item["metrics"].get("samples", []) if target_id else item["evidence_summary"]
    positives = list(dict.fromkeys(samples))
    controls = [("我想问一下快递什么时候到", ""), ("帮我看看订单到哪儿了", "")]
    generic = {"headphones": "耳机", "mice": "鼠标", "keyboards": "键盘"}[category]
    controls.append((f"我这款{generic}什么时候发货", environment))
    for row in static + published:
        if row.category == category and row.id not in {target_id, candidate.id}:
            controls.append((row.question, " ".join(g[0] for g in row.required_context if g)))
    for term in candidate.incompatible_context + (target.incompatible_context if target else []):
        controls.append((candidate.question, environment + " " + term))

    def lookup(text, env, records):
        query = SupportQuery(category=category, issue=text, environment=env)
        row = repo.match(query, records, weights)
        if row and row.source.get("handling") != "clarify":
            return row.id
        return None

    before_hits = after_hits = regressions = coverage = 0
    for text in positives:
        before = lookup(text, environment, published)
        new = lookup(text, environment, after)
        before_hits += before is not None
        after_hits += new == candidate.id
        coverage += new is not None
        regressions += before is not None and (
            new is None or (before == candidate.id and new != before)
        )
    for text, env in controls:
        before = lookup(text, env, published)
        new = lookup(text, env, after)
        regressions += new == candidate.id and before != candidate.id
    holdout = item["metrics"].get("holdout", [])

    # 合成草案的发布门槛只使用入库时绑定的问法。外部参考集只能影响只读展示。
    after_matches = {text: lookup(text, environment, after) == candidate.id for text in holdout}
    holdout_hits = sum(after_matches[text] for text in holdout)
    users = item["metrics"].get("user_count", 0)
    reasons = []
    if item["metrics"].get("expires_at", 0) <= time.time():
        reasons.append("证据已到期或待刷新，请重新分析")
    if any(len(normalize_issue(term)) < 2 for term in [candidate.question, *candidate.aliases]):
        reasons.append("问题或别名过短")
    if users < min_users:
        reasons.append("独立用户不足，请重新分析")
    if item["fingerprint"].startswith("synthetic:") and (
        not holdout or holdout_hits != len(holdout)
    ):
        reasons.append("合成测试未通过，请核对留出问法和别名")
    if not after_hits:
        reasons.append("未命中目标样本，请核对别名和环境")
    if regressions:
        reasons.append("存在检索回退或误覆盖，请收窄适用范围")
    result = {
        "passed": not reasons,
        "reasons": reasons,
        "user_count": users,
        "positive_count": len(positives),
        "holdout_hits": holdout_hits,
        "holdout_count": len(holdout),
        "control_count": len(controls),
        "before_hits": before_hits,
        "candidate_hits": after_hits,
        "after_hits": coverage,
        "regressions": regressions,
    }
    if preview_cases is not None:
        fingerprint = item["fingerprint"]
        questions = (
            holdout if fingerprint.startswith("synthetic:") else preview_cases.get(fingerprint)
        )
        if questions:
            rows = [
                {
                    "text": text,
                    "before": lookup(text, environment, published) == candidate.id,
                    "after": after_matches[text]
                    if text in after_matches
                    else lookup(text, environment, after) == candidate.id,
                }
                for text in questions
            ]
            result["holdout_preview"] = {
                "before_hits": sum(row["before"] for row in rows),
                "after_hits": sum(row["after"] for row in rows),
                "rows": rows,
            }
    return result
