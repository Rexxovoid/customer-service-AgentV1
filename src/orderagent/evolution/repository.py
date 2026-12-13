"""独立SQLite经验演化库：保存方案效果权重、待审/已发布经验及演化历史，与业务台账隔离。"""

import json
import time
from pathlib import Path
from uuid import uuid4

from orderagent.repositories.sqlite import connect_sqlite
from orderagent.schemas.support_schema import SupportKnowledge

PROPOSAL_STATUSES = frozenset({"draft", "published", "rejected", "rolled_back"})
REVIEW_ACTIONS = frozenset({"publish", "reject", "rollback", "update"})


class EvolutionRepository:
    """管理售后经验权重与草案生命周期；不读写订单终态或用户私密信息。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS knowledge_stats (
                    knowledge_id TEXT PRIMARY KEY,
                    category TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL DEFAULT '',
                    advice_count INTEGER NOT NULL DEFAULT 0,
                    resolved_count INTEGER NOT NULL DEFAULT 0,
                    feedback_count INTEGER NOT NULL DEFAULT 0,
                    reopen_count INTEGER NOT NULL DEFAULT 0,
                    handoff_count INTEGER NOT NULL DEFAULT 0,
                    weight REAL NOT NULL DEFAULT 1.0,
                    manual_override INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS experience_proposals (
                    id TEXT PRIMARY KEY,
                    fingerprint TEXT UNIQUE NOT NULL,
                    kind TEXT NOT NULL,
                    category TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'draft',
                    target_knowledge_id TEXT,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    customer_reply TEXT NOT NULL,
                    applicability TEXT NOT NULL,
                    aliases TEXT NOT NULL DEFAULT '[]',
                    required_context TEXT NOT NULL DEFAULT '[]',
                    missing_information TEXT NOT NULL DEFAULT '[]',
                    evidence_summary TEXT NOT NULL DEFAULT '[]',
                    sample_count INTEGER NOT NULL DEFAULT 0,
                    metrics TEXT NOT NULL DEFAULT '{}',
                    version INTEGER NOT NULL DEFAULT 1,
                    review_note TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    published_at REAL
                );
                CREATE INDEX IF NOT EXISTS evo_proposals_status
                    ON experience_proposals(status, updated_at);
                CREATE TABLE IF NOT EXISTS evolution_runs (
                    id TEXT PRIMARY KEY,
                    trigger TEXT NOT NULL,
                    use_llm INTEGER NOT NULL DEFAULT 0,
                    min_frequency INTEGER NOT NULL DEFAULT 2,
                    scanned_issues INTEGER NOT NULL DEFAULT 0,
                    scanned_events INTEGER NOT NULL DEFAULT 0,
                    weights_updated INTEGER NOT NULL DEFAULT 0,
                    proposals_created INTEGER NOT NULL DEFAULT 0,
                    proposals_updated INTEGER NOT NULL DEFAULT 0,
                    summary TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                );
            """)

    def connect(self):
        return connect_sqlite(self.path)

    def _decode_proposal(self, row) -> dict:
        item = dict(row)
        for field in (
            "aliases",
            "required_context",
            "missing_information",
            "evidence_summary",
            "metrics",
        ):
            item[field] = json.loads(item[field])
        return item

    def list_stats(self) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM knowledge_stats "
                "ORDER BY advice_count DESC, weight DESC, knowledge_id"
            ).fetchall()
            return [dict(r) for r in rows]

    def weight_map(self) -> dict[str, float]:
        """返回知识ID到排序权重的映射；异常或空表返回空字典，不影响主查询。"""
        with self.connect() as db:
            rows = db.execute("SELECT knowledge_id, weight FROM knowledge_stats").fetchall()
            return {row["knowledge_id"]: float(row["weight"]) for row in rows}

    def upsert_stat(
        self,
        *,
        knowledge_id: str,
        category: str,
        title: str,
        advice_count: int,
        resolved_count: int,
        feedback_count: int,
        reopen_count: int,
        handoff_count: int,
        weight: float,
    ) -> bool:
        """更新已有知识条目的效果统计；若管理员锁定了权重，则只更新计数不覆盖权重。"""
        now = time.time()
        with self.connect() as db:
            existing = db.execute(
                "SELECT weight, manual_override FROM knowledge_stats WHERE knowledge_id=?",
                (knowledge_id,),
            ).fetchone()
            final_weight = (
                float(existing["weight"]) if existing and existing["manual_override"] else weight
            )
            db.execute(
                """
                INSERT INTO knowledge_stats(
                    knowledge_id, category, title, advice_count, resolved_count,
                    feedback_count, reopen_count, handoff_count, weight, manual_override, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,0,?)
                ON CONFLICT(knowledge_id) DO UPDATE SET
                    category=excluded.category,
                    title=excluded.title,
                    advice_count=excluded.advice_count,
                    resolved_count=excluded.resolved_count,
                    feedback_count=excluded.feedback_count,
                    reopen_count=excluded.reopen_count,
                    handoff_count=excluded.handoff_count,
                    weight=?,
                    updated_at=excluded.updated_at
                """,
                (
                    knowledge_id,
                    category,
                    title,
                    advice_count,
                    resolved_count,
                    feedback_count,
                    reopen_count,
                    handoff_count,
                    final_weight,
                    now,
                    final_weight,
                ),
            )
            return existing is None or abs(float(existing["weight"]) - final_weight) > 1e-6

    def reset_weight(self, knowledge_id: str, *, weight: float = 1.0, lock: bool = False) -> dict:
        """管理员重置或手工设定某知识条目的排序权重（范围0.5—1.5）。"""
        if not 0.5 <= weight <= 1.5:
            raise ValueError("权重须在0.5至1.5之间")
        now = time.time()
        with self.connect() as db:
            cursor = db.execute(
                "UPDATE knowledge_stats SET weight=?, manual_override=?, updated_at=? "
                "WHERE knowledge_id=?",
                (round(float(weight), 4), 1 if lock else 0, now, knowledge_id),
            )
            if cursor.rowcount != 1:
                raise LookupError("知识统计记录不存在")
            row = db.execute(
                "SELECT * FROM knowledge_stats WHERE knowledge_id=?", (knowledge_id,)
            ).fetchone()
            return dict(row)

    def list_proposals(self, status: str | None = None) -> list[dict]:
        with self.connect() as db:
            if status:
                if status not in PROPOSAL_STATUSES:
                    raise ValueError("无效的草案状态")
                rows = db.execute(
                    "SELECT * FROM experience_proposals WHERE status=? "
                    "ORDER BY sample_count DESC, updated_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM experience_proposals ORDER BY "
                    "CASE status WHEN 'draft' THEN 0 WHEN 'published' THEN 1 "
                    "WHEN 'rolled_back' THEN 2 ELSE 3 END, sample_count DESC, updated_at DESC"
                ).fetchall()
            return [self._decode_proposal(r) for r in rows]

    def get_proposal(self, proposal_id: str) -> dict:
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM experience_proposals WHERE id=?", (proposal_id,)
            ).fetchone()
            if row is None:
                raise LookupError("经验草案不存在")
            return self._decode_proposal(row)

    def upsert_proposal(
        self,
        *,
        fingerprint: str,
        kind: str,
        category: str,
        target_knowledge_id: str | None,
        question: str,
        answer: str,
        customer_reply: str,
        applicability: str,
        aliases: list[str],
        required_context: list[list[str]],
        missing_information: list[str],
        evidence_summary: list[str],
        sample_count: int,
        metrics: dict,
    ) -> tuple[str, dict]:
        """按指纹幂等写入或刷新草案；已发布条目只刷新统计指标，不覆盖人工审定正文。"""
        now = time.time()
        with self.connect() as db:
            existing = db.execute(
                "SELECT * FROM experience_proposals WHERE fingerprint=?", (fingerprint,)
            ).fetchone()
            if existing is None:
                proposal_id = f"EVO-{uuid4().hex[:8].upper()}"
                db.execute(
                    """
                    INSERT INTO experience_proposals(
                        id, fingerprint, kind, category, status, target_knowledge_id,
                        question, answer, customer_reply, applicability,
                        aliases, required_context, missing_information, evidence_summary,
                        sample_count, metrics, version, review_note,
                        created_at, updated_at, published_at
                    ) VALUES (?,?,?,?, 'draft', ?, ?,?,?,?, ?,?,?,?, ?,?, 1, '', ?,?, NULL)
                    """,
                    (
                        proposal_id,
                        fingerprint,
                        kind,
                        category,
                        target_knowledge_id,
                        question,
                        answer,
                        customer_reply,
                        applicability,
                        json.dumps(aliases, ensure_ascii=False),
                        json.dumps(required_context, ensure_ascii=False),
                        json.dumps(missing_information, ensure_ascii=False),
                        json.dumps(evidence_summary, ensure_ascii=False),
                        sample_count,
                        json.dumps(metrics, ensure_ascii=False),
                        now,
                        now,
                    ),
                )
                row = db.execute(
                    "SELECT * FROM experience_proposals WHERE id=?", (proposal_id,)
                ).fetchone()
                return "created", self._decode_proposal(row)

            if existing["status"] == "published":
                # 已发布条目保持人工审定内容，只刷新最新脱敏统计和样本计数。
                db.execute(
                    "UPDATE experience_proposals SET sample_count=?, metrics=?, "
                    "evidence_summary=?, updated_at=? WHERE id=?",
                    (
                        sample_count,
                        json.dumps(metrics, ensure_ascii=False),
                        json.dumps(evidence_summary, ensure_ascii=False),
                        now,
                        existing["id"],
                    ),
                )
            elif existing["status"] == "draft":
                db.execute(
                    """
                    UPDATE experience_proposals SET
                        question=?, answer=?, customer_reply=?, applicability=?,
                        aliases=?, required_context=?, missing_information=?,
                        evidence_summary=?, sample_count=?, metrics=?, updated_at=?
                    WHERE id=?
                    """,
                    (
                        question,
                        answer,
                        customer_reply,
                        applicability,
                        json.dumps(aliases, ensure_ascii=False),
                        json.dumps(required_context, ensure_ascii=False),
                        json.dumps(missing_information, ensure_ascii=False),
                        json.dumps(evidence_summary, ensure_ascii=False),
                        sample_count,
                        json.dumps(metrics, ensure_ascii=False),
                        now,
                        existing["id"],
                    ),
                )
            else:
                # rejected/rolled_back条目只更新统计，不自动复活为draft或published。
                db.execute(
                    "UPDATE experience_proposals SET sample_count=?, metrics=?, updated_at=? "
                    "WHERE id=?",
                    (sample_count, json.dumps(metrics, ensure_ascii=False), now, existing["id"]),
                )
            row = db.execute(
                "SELECT * FROM experience_proposals WHERE id=?", (existing["id"],)
            ).fetchone()
            return "updated", self._decode_proposal(row)

    def review_proposal(
        self,
        proposal_id: str,
        action: str,
        *,
        edits: dict | None = None,
        review_note: str = "",
    ) -> dict:
        """管理员审核/编辑/发布/回滚经验草案；发布前强校验SupportKnowledge结构。"""
        if action not in REVIEW_ACTIONS:
            raise ValueError("不支持的审核操作")
        now = time.time()
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM experience_proposals WHERE id=?", (proposal_id,)
            ).fetchone()
            if row is None:
                raise LookupError("经验草案不存在")
            item = self._decode_proposal(row)
            if edits:
                for text_field in ("question", "answer", "customer_reply", "applicability"):
                    if text_field in edits and edits[text_field] is not None:
                        value = str(edits[text_field]).strip()
                        if not value:
                            raise ValueError(f"字段 {text_field} 不能为空")
                        item[text_field] = value
                for list_field in ("aliases", "missing_information"):
                    if list_field in edits and edits[list_field] is not None:
                        item[list_field] = [
                            str(x).strip() for x in edits[list_field] if str(x).strip()
                        ]
                if "required_context" in edits and edits["required_context"] is not None:
                    item["required_context"] = [
                        [str(term).strip() for term in group if str(term).strip()]
                        for group in edits["required_context"]
                        if group
                    ]
                    item["required_context"] = [g for g in item["required_context"] if g]

            next_status = item["status"]
            published_at = item["published_at"]
            version = int(item["version"])
            if action == "publish":
                next_status = "published"
                published_at = now
                version += 1 if item["status"] != "draft" else 0
                # 发布前按在线知识Schema强校验，避免无效结构污染排查工具。
                self._to_support_knowledge({**item, "status": next_status, "version": version})
            elif action == "reject":
                next_status = "rejected"
            elif action == "rollback":
                if item["status"] != "published":
                    raise ValueError("仅已发布的经验支持回滚")
                next_status = "rolled_back"
            elif action == "update":
                if item["status"] == "published":
                    version += 1
                    self._to_support_knowledge({**item, "version": version})

            note = review_note.strip() if review_note else item["review_note"]
            db.execute(
                """
                UPDATE experience_proposals SET
                    status=?, question=?, answer=?, customer_reply=?, applicability=?,
                    aliases=?, required_context=?, missing_information=?,
                    version=?, review_note=?, updated_at=?, published_at=?
                WHERE id=?
                """,
                (
                    next_status,
                    item["question"],
                    item["answer"],
                    item["customer_reply"],
                    item["applicability"],
                    json.dumps(item["aliases"], ensure_ascii=False),
                    json.dumps(item["required_context"], ensure_ascii=False),
                    json.dumps(item["missing_information"], ensure_ascii=False),
                    version,
                    note,
                    now,
                    published_at,
                    proposal_id,
                ),
            )
            updated = db.execute(
                "SELECT * FROM experience_proposals WHERE id=?", (proposal_id,)
            ).fetchone()
            return self._decode_proposal(updated)

    @staticmethod
    def _to_support_knowledge(item: dict) -> SupportKnowledge:
        """将已发布经验转为受控SupportKnowledge；强制限定为basic_troubleshooting。"""
        return SupportKnowledge(
            id=item["id"],
            category=item["category"],
            question=item["question"],
            answer=item["answer"],
            customer_reply=item["customer_reply"],
            applicability=item["applicability"],
            source={
                "handling": "basic_troubleshooting",
                "proposal_id": item["id"],
                "version": f"v{item['version']}",
                "sample_count": str(item["sample_count"]),
            },
            data_origin="evolved_experience",
            aliases=item["aliases"],
            required_context=item["required_context"],
            missing_information=item["missing_information"],
            clarify_on_partial_context=bool(item["required_context"]),
        )

    def published_knowledge(self) -> list[SupportKnowledge]:
        """仅返回status='published'的经验记录，供在线排查动态融合。"""
        items = self.list_proposals(status="published")
        result = []
        for item in items:
            try:
                result.append(self._to_support_knowledge(item))
            except Exception:
                continue
        return result

    def record_run(
        self,
        *,
        trigger: str,
        use_llm: bool,
        min_frequency: int,
        scanned_issues: int,
        scanned_events: int,
        weights_updated: int,
        proposals_created: int,
        proposals_updated: int,
        summary: dict,
    ) -> dict:
        run_id = f"RUN-{uuid4().hex[:8].upper()}"
        now = time.time()
        with self.connect() as db:
            db.execute(
                """
                INSERT INTO evolution_runs(
                    id, trigger, use_llm, min_frequency, scanned_issues, scanned_events,
                    weights_updated, proposals_created, proposals_updated, summary, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    run_id,
                    trigger,
                    1 if use_llm else 0,
                    min_frequency,
                    scanned_issues,
                    scanned_events,
                    weights_updated,
                    proposals_created,
                    proposals_updated,
                    json.dumps(summary, ensure_ascii=False),
                    now,
                ),
            )
            row = db.execute("SELECT * FROM evolution_runs WHERE id=?", (run_id,)).fetchone()
            decoded = dict(row)
            decoded["use_llm"] = bool(decoded["use_llm"])
            decoded["summary"] = json.loads(decoded["summary"])
            return decoded

    def list_runs(self, limit: int = 20) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM evolution_runs ORDER BY created_at DESC LIMIT ?",
                (min(max(limit, 1), 100),),
            ).fetchall()
            result = []
            for row in rows:
                item = dict(row)
                item["use_llm"] = bool(item["use_llm"])
                item["summary"] = json.loads(item["summary"])
                result.append(item)
            return result
