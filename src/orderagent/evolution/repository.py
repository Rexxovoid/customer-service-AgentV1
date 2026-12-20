"""独立SQLite经验演化库：保存方案效果权重、待审/已发布经验及演化历史，与业务台账隔离。"""

import json
import time
from pathlib import Path
from threading import Lock
from uuid import uuid4

from orderagent.evolution.comparison import compare_retrieval
from orderagent.repositories.sqlite import connect_sqlite
from orderagent.repositories.support_repository import normalize_issue
from orderagent.schemas.support_schema import SupportKnowledge
from orderagent.support_symptoms import KNOWN_SYMPTOMS

PROPOSAL_STATUSES = frozenset({"draft", "published", "rejected", "rolled_back"})
REVIEW_ACTIONS = frozenset({"preview", "publish", "reject", "rollback", "update"})


class EvolutionRepository:
    """管理售后经验权重与草案生命周期；不读写订单终态或用户私密信息。"""

    def __init__(self, path: Path, *, support_path=None, min_users=2):
        self.support_path = support_path
        self.min_users = max(1, min_users)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._snapshot_lock = Lock()
        self._snapshot_token: tuple[int, int] | None = None
        self._published_all: tuple[SupportKnowledge, ...] = ()
        self._published_by_category: dict[str, tuple[SupportKnowledge, ...]] = {}
        self._weights_all: dict[str, float] = {}
        self._weights_by_category: dict[str, dict[str, float]] = {}
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS semantic_labels (
                    digest TEXT PRIMARY KEY, label TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS knowledge_stats (
                    knowledge_id TEXT PRIMARY KEY,
                    category TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL DEFAULT '',
                    advice_count INTEGER NOT NULL DEFAULT 0,
                    outcome_count INTEGER,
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
                    incompatible_context TEXT NOT NULL DEFAULT '[]',
                    manual_edit INTEGER NOT NULL DEFAULT 0,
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
                CREATE INDEX IF NOT EXISTS evo_proposals_published_cat
                    ON experience_proposals(status, category, sample_count DESC, updated_at DESC);
                CREATE INDEX IF NOT EXISTS evo_stats_cat
                    ON knowledge_stats(category, knowledge_id);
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

            # 老库没有手动编辑标记，保守保护已有草案，避免重新分析覆盖管理员保存的内容。
            db.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(experience_proposals)")}
            if "manual_edit" not in columns:
                db.execute(
                    "ALTER TABLE experience_proposals "
                    "ADD COLUMN manual_edit INTEGER NOT NULL DEFAULT 0"
                )
                db.execute("UPDATE experience_proposals SET manual_edit=1 WHERE status='draft'")
            if "incompatible_context" not in columns:
                db.execute(
                    "ALTER TABLE experience_proposals "
                    "ADD COLUMN incompatible_context TEXT NOT NULL DEFAULT '[]'"
                )
            if "outcome_count" not in {
                row["name"] for row in db.execute("PRAGMA table_info(knowledge_stats)")
            }:
                db.execute("ALTER TABLE knowledge_stats ADD COLUMN outcome_count INTEGER")

            if "comparison" not in columns:
                db.execute(
                    "ALTER TABLE experience_proposals ADD COLUMN comparison "
                    "TEXT NOT NULL DEFAULT '{}'"
                )
            if "independent_users" not in {
                r["name"] for r in db.execute("PRAGMA table_info(knowledge_stats)")
            }:
                db.execute(
                    "ALTER TABLE knowledge_stats ADD COLUMN independent_users "
                    "INTEGER NOT NULL DEFAULT 0"
                )
                db.execute("UPDATE knowledge_stats SET weight=1 WHERE manual_override=0")

    def connect(self):
        return connect_sqlite(self.path)

    @staticmethod
    def _bump_revision(db) -> int:
        """在写事务内递增SQLite头版本号，跨实例与进程内均可即时感知变更。"""
        current = int(db.execute("PRAGMA user_version").fetchone()[0])
        nxt = ((current + 1) & 0x7FFFFFFF) or 1
        db.execute(f"PRAGMA user_version = {nxt}")
        return nxt

    def invalidate_snapshot(self) -> None:
        with self._snapshot_lock:
            self._snapshot_token = None

    _invalidate_snapshot = invalidate_snapshot

    def _db_token(self, db) -> tuple[int, int]:
        rev = int(db.execute("PRAGMA user_version").fetchone()[0])
        try:
            stat = self.path.stat()
            return (rev, stat.st_ino)
        except OSError:
            return (rev, 0)

    def read_revision(self) -> int:
        """读取当前SQLite头版本号，仅用于热路径复核版本对照，不缓存用户问题。"""
        with self.connect() as db:
            return int(db.execute("PRAGMA user_version").fetchone()[0])

    def _ensure_snapshot(self) -> int:
        """仅按SQLite版本号+文件状态缓存已发布经验与权重，避免热路径重复全表反序列化。"""
        with self.connect() as db:
            db.execute("BEGIN")
            token = self._db_token(db)
            with self._snapshot_lock:
                hit = self._snapshot_token == token
            if hit:
                db.commit()
                return token[0]
            rows = db.execute(
                "SELECT * FROM experience_proposals WHERE status='published' "
                "ORDER BY sample_count DESC, updated_at DESC"
            ).fetchall()
            published_all: list[SupportKnowledge] = []
            by_cat: dict[str, list[SupportKnowledge]] = {}
            for row in rows:
                try:
                    knowledge = self._to_support_knowledge(self._decode_proposal(row))
                except Exception:
                    continue
                published_all.append(knowledge)
                by_cat.setdefault(knowledge.category, []).append(knowledge)
            weight_rows = db.execute(
                "SELECT category, knowledge_id, CASE WHEN manual_override=1 "
                "OR independent_users>=? THEN weight ELSE 1.0 END "
                "FROM knowledge_stats",
                (self.min_users,),
            ).fetchall()
            db.commit()
            weights_all: dict[str, float] = {}
            weights_by_cat: dict[str, dict[str, float]] = {}
            for cat, kid, weight in weight_rows:
                val = float(weight)
                weights_all[kid] = val
                if cat:
                    weights_by_cat.setdefault(cat, {})[kid] = val
            with self._snapshot_lock:
                self._snapshot_token = token
                self._published_all = tuple(published_all)
                self._published_by_category = {k: tuple(v) for k, v in by_cat.items()}
                self._weights_all = weights_all
                self._weights_by_category = weights_by_cat
            return token[0]

    def online_snapshot(
        self, category: str | None = None
    ) -> tuple[tuple[SupportKnowledge, ...], dict[str, float], int]:
        """返回指定品类已发布经验与权重快照，减少在线热路径重复全表扫描。"""
        rev = self._ensure_snapshot()
        with self._snapshot_lock:
            if category is None:
                return self._published_all, dict(self._weights_all), rev
            return (
                self._published_by_category.get(category, ()),
                dict(self._weights_all),
                rev,
            )

    def verify_published_experience(
        self, proposal_id: str, *, snapshot_rev: int | None = None
    ) -> tuple[SupportKnowledge | None, bool]:
        """按主键实时复核单条已发布经验，确保并发回滚或改稿立刻生效。"""
        with self.connect() as db:
            rev = int(db.execute("PRAGMA user_version").fetchone()[0])
            row = db.execute(
                "SELECT * FROM experience_proposals WHERE id=? AND status='published'",
                (proposal_id,),
            ).fetchone()
        if row is None:
            self._invalidate_snapshot()
            return None, False
        try:
            live = self._to_support_knowledge(self._decode_proposal(row))
        except Exception:
            self._invalidate_snapshot()
            return None, False
        unchanged = snapshot_rev is not None and rev == snapshot_rev
        if not unchanged:
            self._invalidate_snapshot()
        return live, unchanged

    def _decode_proposal(self, row) -> dict:
        item = dict(row)
        for field in (
            "aliases",
            "required_context",
            "incompatible_context",
            "missing_information",
            "evidence_summary",
            "metrics",
            "comparison",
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

    def semantic_labels(self):
        with self.connect() as db:
            return dict(db.execute("SELECT digest,label FROM semantic_labels").fetchall())

    def reconcile(self, knowledge_ids, fingerprints, labels):
        """只保留本轮有效证据，保留人工锁定和审核正文。"""
        serving_changed = False
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM semantic_labels")
            db.executemany("INSERT INTO semantic_labels VALUES(?,?)", labels.items())
            for row in db.execute(
                "SELECT knowledge_id,manual_override FROM knowledge_stats"
            ).fetchall():
                if row[0] in knowledge_ids:
                    continue
                if row[1]:
                    db.execute(
                        "UPDATE knowledge_stats SET title='',advice_count=0,"
                        "outcome_count=0,independent_users=0,"
                        "resolved_count=0,feedback_count=0,reopen_count=0,handoff_count=0 "
                        "WHERE knowledge_id=?",
                        (row[0],),
                    )
                else:
                    db.execute("DELETE FROM knowledge_stats WHERE knowledge_id=?", (row[0],))
                    serving_changed = True
            stale_rows = [
                (r[0], r[1])
                for r in db.execute(
                    "SELECT fingerprint, status FROM experience_proposals WHERE sample_count>0"
                )
                if r[0] not in fingerprints and not r[0].startswith("synthetic:")
            ]
            if any(status == "published" for _, status in stale_rows):
                serving_changed = True
            stale = [(fp,) for fp, _ in stale_rows]
            db.executemany(
                "UPDATE experience_proposals SET evidence_summary='[]', metrics='{}',"
                "sample_count=0 "
                "WHERE fingerprint=?",
                stale,
            )
            if serving_changed:
                self._bump_revision(db)
        if serving_changed:
            self._invalidate_snapshot()

    def candidate_weights(self, category, ids):
        if not ids:
            return {}
        self._ensure_snapshot()
        with self._snapshot_lock:
            cat_weights = self._weights_by_category.get(category, {})
            return {kid: cat_weights[kid] for kid in ids if kid in cat_weights}

    def _weights(self, db, clause="", args=()):
        return dict(
            db.execute(
                "SELECT knowledge_id, CASE WHEN manual_override=1 OR independent_users>=? "
                "THEN weight ELSE 1.0 END FROM knowledge_stats WHERE 1=1 " + clause,
                (self.min_users, *args),
            ).fetchall()
        )

    def weight_map(self) -> dict[str, float]:
        """读取可信样本权重和人工锁定值。查询异常由检索器降级。"""
        self._ensure_snapshot()
        with self._snapshot_lock:
            return dict(self._weights_all)

    def upsert_stat(
        self,
        *,
        knowledge_id: str,
        category: str,
        title: str,
        advice_count: int,
        outcome_count: int | None = None,
        resolved_count: int,
        feedback_count: int,
        reopen_count: int,
        handoff_count: int,
        weight: float,
    ) -> bool:
        """更新已有知识条目的效果统计；若管理员锁定了权重，则只更新计数不覆盖权重。"""
        now = time.time()
        serving_changed = False
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT category, weight, manual_override, independent_users "
                "FROM knowledge_stats WHERE knowledge_id=?",
                (knowledge_id,),
            ).fetchone()
            final_weight = (
                float(existing["weight"]) if existing and existing["manual_override"] else weight
            )
            new_users = outcome_count or 0
            old_effective = (
                (
                    float(existing["weight"])
                    if existing["manual_override"]
                    or existing["independent_users"] >= self.min_users
                    else 1.0
                )
                if existing is not None
                else 1.0
            )
            new_effective = (
                float(final_weight)
                if (existing and existing["manual_override"]) or new_users >= self.min_users
                else 1.0
            )
            serving_changed = abs(old_effective - new_effective) > 1e-6 or (
                existing is not None
                and abs(new_effective - 1.0) > 1e-6
                and existing["category"] != category
            )
            db.execute(
                """
                INSERT INTO knowledge_stats(
                    knowledge_id, category, title, advice_count, outcome_count, resolved_count,
                    feedback_count, reopen_count, handoff_count, weight,
                    manual_override, updated_at, independent_users
                ) VALUES (?,?,?,?,?,?,?,?,?,?,0,?,?)
                ON CONFLICT(knowledge_id) DO UPDATE SET
                    category=excluded.category,
                    title=excluded.title,
                    advice_count=excluded.advice_count,
                    outcome_count=excluded.outcome_count,
                    independent_users=excluded.independent_users,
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
                    outcome_count,
                    resolved_count,
                    feedback_count,
                    reopen_count,
                    handoff_count,
                    final_weight,
                    now,
                    new_users,
                    final_weight,
                ),
            )
            if serving_changed:
                self._bump_revision(db)
            changed = existing is None or abs(float(existing["weight"]) - final_weight) > 1e-6
        if serving_changed:
            self._invalidate_snapshot()
        return changed

    def reset_weight(self, knowledge_id: str, *, weight: float = 1.0, lock: bool = False) -> dict:
        """管理员重置或手工设定某知识条目的排序权重（范围0.5—1.5）。"""
        if not 0.5 <= weight <= 1.5:
            raise ValueError("权重须在0.5至1.5之间")
        now = time.time()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            cursor = db.execute(
                "UPDATE knowledge_stats SET weight=?, manual_override=?, updated_at=? "
                "WHERE knowledge_id=?",
                (round(float(weight), 4), 1 if lock else 0, now, knowledge_id),
            )
            if cursor.rowcount != 1:
                raise LookupError("知识统计记录不存在")
            self._bump_revision(db)
            row = db.execute(
                "SELECT * FROM knowledge_stats WHERE knowledge_id=?", (knowledge_id,)
            ).fetchone()
            result = dict(row)
        self._invalidate_snapshot()
        return result

    def protected_fingerprints(self) -> set[str]:
        """草案已由人工接管或已完成审核时，无需再调用模型生成正文。"""
        with self.connect() as db:
            return {
                row[0]
                for row in db.execute(
                    "SELECT fingerprint FROM experience_proposals "
                    "WHERE status!='draft' OR manual_edit=1"
                )
            }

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
            return self._read_proposal(db, proposal_id)

    def _read_proposal(self, db, proposal_id: str) -> dict:
        """在调用方的事务内读取当前草案，包含本次尚未提交的修改。"""
        row = db.execute("SELECT * FROM experience_proposals WHERE id=?", (proposal_id,)).fetchone()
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
        incompatible_context: list[str] | None = None,
        missing_information: list[str],
        evidence_summary: list[str],
        sample_count: int,
        metrics: dict,
        preserve_draft: bool = False,
    ) -> tuple[str, dict]:
        """按指纹幂等写入或刷新草案；已发布条目只刷新统计指标，不覆盖人工审定正文。"""
        now = time.time()
        serving_changed = False
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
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
                        aliases, required_context, incompatible_context,
                        missing_information, evidence_summary,
                        sample_count, metrics, version, review_note,
                        created_at, updated_at, published_at
                    ) VALUES (?,?,?,?, 'draft', ?, ?,?,?,?, ?,?,?,?,?, ?,?, 1, '', ?,?, NULL)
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
                        json.dumps(incompatible_context or [], ensure_ascii=False),
                        json.dumps(missing_information, ensure_ascii=False),
                        json.dumps(evidence_summary, ensure_ascii=False),
                        sample_count,
                        json.dumps(metrics, ensure_ascii=False),
                        now,
                        now,
                    ),
                )
                created_row = self._read_proposal(db, proposal_id)
                status_kind = "created"
            else:
                if existing["status"] == "published" or (
                    existing["status"] == "draft" and (existing["manual_edit"] or preserve_draft)
                ):
                    # 保留管理员正文和历史排除条件，静态知识不可用时也不能意外放宽适用范围。
                    old_exclusions = json.loads(existing["incompatible_context"])
                    exclusions = list(
                        dict.fromkeys(
                            [
                                *old_exclusions,
                                *(incompatible_context or []),
                            ]
                        )
                    )
                    db.execute(
                        "UPDATE experience_proposals SET sample_count=?, metrics=?, "
                        "evidence_summary=?, incompatible_context=?, updated_at=? WHERE id=?",
                        (
                            sample_count,
                            json.dumps(metrics, ensure_ascii=False),
                            json.dumps(evidence_summary, ensure_ascii=False),
                            json.dumps(exclusions, ensure_ascii=False),
                            now,
                            existing["id"],
                        ),
                    )
                    if existing["status"] == "published" and (
                        exclusions != old_exclusions
                        or int(existing["sample_count"]) != int(sample_count)
                    ):
                        serving_changed = True
                elif existing["status"] == "draft":
                    db.execute(
                        """
                        UPDATE experience_proposals SET
                            question=?, answer=?, customer_reply=?, applicability=?,
                            aliases=?, required_context=?, incompatible_context=?,
                            missing_information=?,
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
                            json.dumps(incompatible_context or [], ensure_ascii=False),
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
                        "UPDATE experience_proposals SET sample_count=?, metrics=?, "
                        "evidence_summary=?, updated_at=? "
                        "WHERE id=?",
                        (
                            sample_count,
                            json.dumps(metrics, ensure_ascii=False),
                            json.dumps(evidence_summary, ensure_ascii=False),
                            now,
                            existing["id"],
                        ),
                    )
                if serving_changed:
                    self._bump_revision(db)
                created_row = self._read_proposal(db, existing["id"])
                status_kind = "updated"
        if serving_changed:
            self._invalidate_snapshot()
        return status_kind, created_row

    def review_proposal(
        self,
        proposal_id: str,
        action: str,
        *,
        edits: dict | None = None,
        review_note: str | None = None,
        preview_cases: dict[str, list[str]] | None = None,
    ) -> dict:
        """管理员审核/编辑/发布/回滚经验草案；发布前强校验SupportKnowledge结构。"""
        if action not in REVIEW_ACTIONS:
            raise ValueError("不支持的审核操作")
        now = time.time()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            item = self._read_proposal(db, proposal_id)
            if action == "publish" and item["status"] == "published":
                raise ValueError("该经验已发布，如需调整线上内容请点击保存更新。")
            if action == "reject" and item["status"] in {"published", "rejected"}:
                raise ValueError("仅待审核或已回滚草案可执行驳回。")
            if action == "rollback" and item["status"] != "published":
                raise ValueError("仅已发布的经验支持回滚")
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

            if action in {"preview", "publish"} or (
                action == "update" and item["status"] == "published"
            ):
                candidate = self._to_support_knowledge(item)
                published = [
                    self._decode_proposal(r)
                    for r in db.execute(
                        "SELECT * FROM experience_proposals WHERE status='published' "
                        "ORDER BY sample_count DESC,updated_at DESC"
                    )
                ]
                # 模拟写入后的样本量、更新时间排序，保持与在线同分选择一致。
                rank = sum(
                    p["id"] != item["id"] and p["sample_count"] > item["sample_count"]
                    for p in published
                )
                comparison = compare_retrieval(
                    self.support_path,
                    [self._to_support_knowledge(p) for p in published],
                    self._weights(db),
                    candidate,
                    item,
                    self.min_users,
                    rank,
                    preview_cases=preview_cases if action == "preview" else None,
                )
                if action == "preview":
                    return {**item, "comparison": comparison}
                if not comparison["passed"]:
                    raise ValueError("发布前对比未通过：" + "；".join(comparison["reasons"]))
                db.execute(
                    "UPDATE experience_proposals SET comparison=? WHERE id=?",
                    (json.dumps(comparison, ensure_ascii=False), proposal_id),
                )

            next_status = item["status"]
            published_at = item["published_at"]
            version = int(item["version"])
            if action == "publish":
                next_status = "published"
                published_at = now
                version += 1 if item["status"] != "draft" else 0
            elif action == "reject":
                next_status = "rejected"
            elif action == "rollback":
                next_status = "rolled_back"
            elif action == "update":
                if item["status"] == "published":
                    version += 1
                else:
                    db.execute(
                        "UPDATE experience_proposals SET comparison=? WHERE id=?",
                        (json.dumps({}), proposal_id),
                    )

            note = item["review_note"] if review_note is None else review_note.strip()
            db.execute(
                """
                UPDATE experience_proposals SET
                    status=?, question=?, answer=?, customer_reply=?, applicability=?,
                    aliases=?, required_context=?, missing_information=?,
                    version=?, review_note=?, updated_at=?, published_at=?, manual_edit=1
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
            serving_changed = item["status"] == "published" or next_status == "published"
            if serving_changed:
                self._bump_revision(db)
            updated = self._read_proposal(db, proposal_id)
        if serving_changed:
            self._invalidate_snapshot()
        return updated

    @staticmethod
    def _to_support_knowledge(item: dict) -> SupportKnowledge:
        """将已发布经验转为受控SupportKnowledge；强制限定为basic_troubleshooting。"""
        if any(not normalize_issue(term) for term in [item["question"], *item["aliases"]]):
            raise ValueError("问题或别名不能仅包含空格和标点")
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
                "symptom": KNOWN_SYMPTOMS.get(item["fingerprint"].removeprefix("synthetic:"), ""),
                "target_knowledge_id": item["target_knowledge_id"] or "",
                "version": f"v{item['version']}",
                "sample_count": str(item["sample_count"]),
            },
            data_origin="evolved_experience",
            aliases=item["aliases"],
            required_context=item["required_context"],
            incompatible_context=item["incompatible_context"],
            missing_information=item["missing_information"],
            clarify_on_partial_context=bool(item["required_context"]),
        )

    def published_knowledge(self) -> list[SupportKnowledge]:
        """仅返回status='published'的经验记录，供在线排查动态融合。"""
        self._ensure_snapshot()
        with self._snapshot_lock:
            return list(self._published_all)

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

    def run_count(self) -> int:
        with self.connect() as db:
            return db.execute("SELECT COUNT(*) FROM evolution_runs").fetchone()[0]

    def list_runs(self, limit: int = 20, *, trigger: str | None = None) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM evolution_runs WHERE (? IS NULL OR trigger=?) "
                "ORDER BY created_at DESC LIMIT ?",
                (trigger, trigger, min(max(limit, 1), 100)),
            ).fetchall()
            result = []
            for row in rows:
                item = dict(row)
                item["use_llm"] = bool(item["use_llm"])
                item["summary"] = json.loads(item["summary"])
                result.append(item)
            return result
