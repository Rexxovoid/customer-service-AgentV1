"""命令行入口 orderagent-evolve：运行经验演化、查看状态、审核草案与导出RAGFlow文档。"""

import argparse
import json

from orderagent.evolution.engine import EvolutionEngine
from orderagent.evolution.rehearsal import rehearse
from orderagent.evolution.repository import EvolutionRepository
from orderagent.models import create_deepseek_model
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.settings import Settings


def build_engine(settings: Settings, *, use_llm: bool = False) -> EvolutionEngine:
    issues = IssueRepository(
        settings.after_sales_db_path.parent / "chat" / "chat.sqlite3",
        retention_days=settings.memory_retention_days,
    )
    evolution = EvolutionRepository(
        settings.resolved_evolution_db_path(),
        support_path=settings.support_path,
        min_users=settings.evolution_min_users,
    )
    model = create_deepseek_model(settings) if use_llm else None
    return EvolutionEngine(
        issues,
        evolution,
        support_knowledge_path=settings.support_path,
        model=model,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="OrderAgent 售后经验演化管理工具")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="执行一次脱敏聚合、权重调优与草案生成")
    run_p.add_argument("--min-frequency", type=int, default=2)
    run_p.add_argument("--use-llm", action="store_true")

    prune = sub.add_parser("prune", help="预览已过期问题和订单记忆数量")
    prune.add_argument("--apply", action="store_true", help="实际删除已过期记忆并离线重算权重")
    sub.add_parser("rehearse", help="回放固定合成案例，写入有标记的待审草案和运行结果")
    sub.add_parser("status", help="查看当前演化概览指标")

    list_p = sub.add_parser("list", help="列出经验草案与已发布条目")
    list_p.add_argument("--status", choices=["draft", "published", "rejected", "rolled_back"])

    rev_p = sub.add_parser("review", help="审核发布、驳回或回滚经验草案")
    rev_p.add_argument("proposal_id")
    rev_p.add_argument(
        "--action", choices=["preview", "publish", "reject", "rollback"], required=True
    )
    rev_p.add_argument("--note", default="")

    exp_p = sub.add_parser("export", help="将已发布经验导出为RAGFlow标准Markdown")
    exp_p.add_argument("--out", default="")

    args = parser.parse_args()
    settings = Settings.load()
    if args.command == "run":
        engine = build_engine(settings, use_llm=args.use_llm)
        result = engine.run_evolution(
            min_frequency=args.min_frequency, use_llm=args.use_llm, trigger="cli"
        )
        print(json.dumps(result["run"], ensure_ascii=False, indent=2))
        return 0

    engine = build_engine(settings)
    if args.command == "rehearse":
        print(json.dumps(rehearse(engine), ensure_ascii=False, indent=2))
    elif args.command == "prune":
        counts = engine.issues.forget(apply=args.apply)
        if args.apply:
            engine.run_evolution(trigger="prune")
        print(json.dumps({**counts, "applied": args.apply}, ensure_ascii=False))
    elif args.command == "status":
        print(json.dumps(engine.overview()["metrics"], ensure_ascii=False, indent=2))
    elif args.command == "list":
        items = engine.evolution.list_proposals(status=args.status)
        summary = [
            {
                "id": p["id"],
                "status": p["status"],
                "kind": p["kind"],
                "category": p["category"],
                "question": p["question"],
                "sample_count": p["sample_count"],
                "version": p["version"],
            }
            for p in items
        ]
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.command == "review":
        updated = engine.evolution.review_proposal(
            args.proposal_id, args.action, review_note=args.note
        )
        print(
            json.dumps(
                {
                    "id": updated["id"],
                    "status": updated["status"],
                    "version": updated["version"],
                    "comparison": updated["comparison"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "export":
        out_dir = args.out or (settings.resolved_evolution_db_path().parent / "ragflow_export")
        exported = engine.export_ragflow(out_dir)
        print(
            json.dumps(
                {k: v for k, v in exported.items() if k != "preview"}, ensure_ascii=False, indent=2
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
