"""在全新的演练目录中回放口语问题。只生成待审草案，绝不连接商城用户库。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from orderagent.evolution.engine import EvolutionEngine
from orderagent.evolution.repository import EvolutionRepository
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.repositories.support_repository import JsonSupportRepository
from orderagent.schemas.support_schema import SupportQuery
from orderagent.settings import PROJECT_ROOT
from orderagent.support_symptoms import symptom_fingerprint


def load_cases():
    return json.loads((PROJECT_ROOT / "evals/evolution_cases.json").read_text("utf8"))


def preview_cases() -> dict[str, list[str]]:
    """只有固定合成问法可用于网页预览。缺少案例文件时仍允许常规审核。"""
    try:
        return {
            symptom_fingerprint(case["category"], case["label"]): [
                SupportQuery(category=case["category"], issue=text).issue
                for text in case["holdout"]
            ]
            for case in load_cases()
            if isinstance(case["holdout"], list)
        }
    except (OSError, ValueError, TypeError, KeyError):
        return {}


def seed(folder: Path, cases, target: EvolutionEngine) -> EvolutionEngine:
    # 只允许新目录，拒绝复用真实库或叠加上一次演练的数据。
    folder.mkdir(parents=True, exist_ok=False)
    issues = IssueRepository(
        folder / "chat/chat.sqlite3", retention_days=target.issues.retention_days
    )
    store = EvolutionRepository(
        folder / "evolution/experience.sqlite3", min_users=target.evolution.min_users
    )
    engine = EvolutionEngine(issues, store, support_knowledge_path=target.support_knowledge_path)
    for i, group in enumerate(cases):
        for j, text in enumerate(group["samples"]):
            issues.append(
                f"simulation-{i}-{j}",
                None,
                "statement",
                {"text": text},
                "user_statement",
                f"question-{i}-{j}",
            )
    engine.run_if_changed()
    return engine


def rehearse(target: EvolutionEngine) -> dict:
    """回放固定案例，合成样本只留下有标记的草案和运行结果，不写入真实对话或权重。"""
    cases = load_cases()
    with TemporaryDirectory() as directory:
        rehearsal = seed(Path(directory) / "synthetic", cases, target)
        drafts = {p["fingerprint"]: p for p in rehearsal.evolution.list_proposals()}
    store = target.evolution
    existing = {p["fingerprint"]: p for p in store.list_proposals()}
    lookup = JsonSupportRepository(
        [target.support_knowledge_path] if target.support_knowledge_path else [],
        evolution_repository=store,
    )
    created = updated = skipped = hits = total = passed = 0
    groups = []
    for case in cases:
        category, label = case["category"], case["label"]
        fp = symptom_fingerprint(category, label)
        holdout = case["holdout"]
        total += len(holdout)
        draft = drafts.get(fp)
        if fp in existing or not draft:
            # 有真实草案或已发布经验时只验证当前命中，不用模拟证据刷新其状态。
            skipped += 1
            matched = 0
            for text in holdout:
                row = lookup.find_experience(SupportQuery(category=category, issue=text))
                matched += int(bool(row and row.id == existing.get(fp, {}).get("id")))
            groups.append(
                {
                    "category": category,
                    "label": label,
                    "matched": matched,
                    "total": len(holdout),
                    "existing": fp in existing,
                    "proposal_id": existing[fp]["id"] if fp in existing else None,
                    "suggestion": {
                        "answer": draft["answer"],
                        "customer_reply": draft["customer_reply"],
                        "aliases": draft["aliases"],
                    }
                    if draft and fp in existing
                    else None,
                }
            )
            hits += matched
            continue
        action, proposal = store.upsert_proposal(
            fingerprint="synthetic:" + fp,
            **{
                key: draft[key]
                for key in (
                    "kind",
                    "category",
                    "target_knowledge_id",
                    "question",
                    "answer",
                    "customer_reply",
                    "applicability",
                    "aliases",
                    "required_context",
                    "incompatible_context",
                    "missing_information",
                    "evidence_summary",
                    "sample_count",
                )
            },
            metrics={**draft["metrics"], "synthetic": True, "holdout": holdout},
        )
        created += action == "created"
        updated += action != "created"
        result = store.review_proposal(proposal["id"], "preview")["comparison"]
        hits += result["holdout_hits"]
        passed += result["passed"]
        groups.append(
            {
                "category": category,
                "label": label,
                "matched": result["holdout_hits"],
                "total": len(holdout),
                "passed": result["passed"],
            }
        )
    count = sum(len(group["samples"]) for group in cases)
    return store.record_run(
        trigger="synthetic",
        use_llm=False,
        min_frequency=2,
        scanned_issues=count,
        scanned_events=count,
        weights_updated=0,
        proposals_created=created,
        proposals_updated=updated,
        summary={
            "skipped": skipped,
            "passed": passed,
            "holdout_hits": hits,
            "holdout_count": total,
            "groups": groups,
        },
    )
