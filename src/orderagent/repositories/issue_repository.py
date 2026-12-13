"""结构化问题事件记忆；不维护订单终态或人工路由副本。"""

import json
import re
import time
from pathlib import Path
from uuid import uuid4

from orderagent.repositories.sqlite import connect_sqlite

# 仅对明确的排他性描述作提示，未核验陈述不能用于权限或退货判定。
_FACTS = {
    "故障侧": {"左耳": r"左耳|左边", "右耳": r"右耳|右边"},
    "当前连接": {"蓝牙": r"蓝牙", "有线": r"有线|插线", "接收器": r"接收器|2\.4g"},
    "当前系统": {
        "Windows": r"windows|win(?:10|11)",
        "macOS": r"mac ?os|苹果电脑",
        "Android": r"android|安卓",
        "iOS": r"ios|苹果手机",
    },
}


def issue_facts(events):
    """保留原始时间线。不同值暂存为待确认，只有明确纠正才能覆盖。"""
    facts, pending = {}, {}
    for event in events:
        if event["kind"] not in {"statement", "supplement", "correction"}:
            continue
        payload = event["payload"]
        text = str(payload.get("quote") or payload.get("text") or "").casefold()
        correcting = event["kind"] == "correction"
        if correcting:
            text = re.split(r"而是|改成|应为|说错了[，, ]*是|更正为", text)[-1]
        for field, options in _FACTS.items():
            values = [name for name, pattern in options.items() if re.search(pattern, text, re.I)]
            if len(values) != 1 or re.search(
                r"不是|不用|没用|如果|之前|以前|试过|换过|正常的|[?？]|打算|计划|要是|假如|可能|比如|没有用|换成|试了",
                text,
            ):
                continue
            value = values[0]
            if correcting:
                facts[field] = value
                pending.pop(field, None)
            elif field in pending or (field in facts and facts[field] != value):
                previous = facts.pop(field, None)
                pending[field] = list(dict.fromkeys(pending.get(field, [previous]) + [value]))
            else:
                facts[field] = value
    return {"current_facts": facts, "conflicts": pending}


class IssueRepository:
    def __init__(self, path, *, retention_days=180):
        self.retention_days = retention_days
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS issues (
              id TEXT PRIMARY KEY,user_id TEXT NOT NULL,title TEXT NOT NULL,
              status TEXT NOT NULL,created_at REAL NOT NULL,updated_at REAL NOT NULL,
              version INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS issue_events (
              id TEXT PRIMARY KEY,issue_id TEXT NOT NULL,user_id TEXT NOT NULL,
              event_key TEXT NOT NULL,kind TEXT NOT NULL,payload TEXT NOT NULL,
              source TEXT NOT NULL,conversation_id TEXT,message_id TEXT,created_at REAL NOT NULL,
              UNIQUE(user_id,event_key));
            CREATE INDEX IF NOT EXISTS issue_expiry ON issues(updated_at);
            CREATE INDEX IF NOT EXISTS issue_user ON issues(user_id,updated_at);
            CREATE INDEX IF NOT EXISTS issue_event_history
              ON issue_events(user_id,issue_id,created_at);
            CREATE INDEX IF NOT EXISTS issue_event_conversation
              ON issue_events(user_id,conversation_id,issue_id);
            CREATE TABLE IF NOT EXISTS issue_links (
              conversation_id TEXT PRIMARY KEY,user_id TEXT NOT NULL,issue_id TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS remembered_orders (
              user_id TEXT NOT NULL,order_id TEXT NOT NULL,payload TEXT NOT NULL,
              source_id TEXT,updated_at REAL NOT NULL,PRIMARY KEY(user_id,order_id));
            """)

    def connect(self):
        return connect_sqlite(self.path)

    def cutoff(self):
        return time.time() - self.retention_days * 86400

    def forget(self, *, user=None, expired_only=True, apply=False):
        """仅清理问题事件、会话关联和记住的订单。全用户操作仅允许处理过期记录。"""
        if not expired_only and not user:
            raise ValueError("必须指定本人")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE" if apply else "BEGIN")
            params = (user, user, int(expired_only), self.cutoff())
            condition = "(? IS NULL OR user_id=?) AND (?=0 OR updated_at<=?)"
            counts = {}
            for table in ("issues", "remembered_orders"):
                counts[table] = db.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE {condition}", params
                ).fetchone()[0]
            if apply:
                for table in ("issue_events", "issue_links"):
                    db.execute(
                        f"DELETE FROM {table} WHERE (user_id,issue_id) IN "
                        f"(SELECT user_id,id FROM issues WHERE {condition})",
                        params,
                    )
                for table in counts:
                    db.execute(f"DELETE FROM {table} WHERE {condition}", params)
            return counts

    def list(self, user, limit=10):
        with self.connect() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM issues WHERE user_id=? AND updated_at>? "
                    "ORDER BY updated_at DESC,rowid DESC LIMIT ?",
                    (user, self.cutoff(), min(max(limit, 1), 50)),
                )
            ]

    def remember_order(self, user, data, source_id):
        payload = {
            "order_id": data["order_id"],
            "snapshot_at": data["snapshot_at"],
            "items": [{k: i[k] for k in ("product_id", "name", "model")} for i in data["items"]],
            "source": "owned_order_query",
            "synthetic": data["synthetic"],
        }
        with self.connect() as db:
            db.execute(
                "INSERT INTO remembered_orders VALUES(?,?,?,?,?) "
                "ON CONFLICT(user_id,order_id) DO UPDATE SET payload=excluded.payload,"
                "source_id=excluded.source_id,updated_at=excluded.updated_at",
                (
                    user,
                    data["order_id"],
                    json.dumps(payload, ensure_ascii=False),
                    source_id,
                    time.time(),
                ),
            )

    def orders(self, user):
        with self.connect() as db:
            return [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT payload FROM remembered_orders WHERE user_id=? AND updated_at>? "
                    "ORDER BY updated_at DESC,rowid DESC LIMIT 10",
                    (user, self.cutoff()),
                )
            ]

    def link(self, user, issue, conversation):
        self.get(user, issue)
        with self.connect() as db:
            db.execute(
                "INSERT INTO issue_links VALUES(?,?,?) ON CONFLICT(conversation_id) "
                "DO UPDATE SET issue_id=excluded.issue_id WHERE user_id=excluded.user_id",
                (conversation, user, issue),
            )

    def start_independent_issue(self, user, conversation, message):
        """切换独立故障时，仅保留本轮已经写入并关联的新问题，不删除旧问题事件。"""
        with self.connect() as db:
            db.execute(
                "DELETE FROM issue_links WHERE user_id=? AND conversation_id=? AND NOT EXISTS ("
                "SELECT 1 FROM issue_events e WHERE e.issue_id=issue_links.issue_id "
                "AND e.user_id=issue_links.user_id "
                "AND e.conversation_id=issue_links.conversation_id "
                "AND e.message_id=? AND e.kind='statement' AND e.source='user_statement')",
                (user, conversation, message),
            )

    def has_multiple_issues(self, db, user, conversation):
        rows = db.execute(
            "SELECT DISTINCT e.issue_id FROM issue_events e "
            "JOIN issues i ON i.id=e.issue_id AND i.user_id=e.user_id "
            "WHERE e.user_id=? AND e.conversation_id=? AND i.updated_at>? LIMIT 2",
            (user, conversation, self.cutoff()),
        ).fetchall()
        return len(rows) > 1

    def linked(self, user, conversation):
        with self.connect() as db:
            row = db.execute(
                "SELECT l.issue_id FROM issue_links l JOIN issues i ON i.id=l.issue_id "
                "AND i.user_id=l.user_id WHERE l.user_id=? AND l.conversation_id=? "
                "AND i.updated_at>?",
                (user, conversation, self.cutoff()),
            ).fetchone()
            return row[0] if row else None

    def get(self, user, issue):
        with self.connect() as db:
            db.execute("BEGIN")
            row = db.execute(
                "SELECT * FROM issues WHERE id=? AND user_id=? AND updated_at>?",
                (issue, user, self.cutoff()),
            ).fetchone()
            if not row:
                raise LookupError("问题不存在或无权访问")
            events = [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM issue_events WHERE issue_id=? AND user_id=? "
                    "ORDER BY created_at,rowid",
                    (issue, user),
                )
            ]
            for event in events:
                event["payload"] = json.loads(event["payload"])
            return {
                **dict(row),
                **issue_facts(events),
                "events": events,
                "provided_solutions": [e["payload"] for e in events if e["kind"] == "advice"][-5:],
                "feedback_count": sum(e["kind"] == "feedback" for e in events),
                "signals": [e for e in events if e["kind"] == "signal"][-3:],
                "next_step": next(
                    (e["payload"] for e in reversed(events) if e["kind"] == "clarification"), None
                )
                if row["status"] == "waiting_user"
                else None,
            }

    def append(self, user, issue, kind, payload, source, key, conversation=None, message=None):
        """按事件键幂等，矛盾修正保留历史；模型无权声明问题已解决。"""
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute(
                "SELECT * FROM issue_events WHERE user_id=? AND event_key=?", (user, key)
            ).fetchone()
            if old:
                if not db.execute(
                    "SELECT 1 FROM issues WHERE id=? AND user_id=? AND updated_at>?",
                    (old["issue_id"], user, self.cutoff()),
                ).fetchone():
                    raise LookupError("问题已过期")
                same_payload = old["payload"] == encoded
                if (
                    not same_payload
                    and source == old["source"] == "user_statement"
                    and payload.get("source_message_sha256")
                ):
                    previous = json.loads(old["payload"])
                    # 并发重复消息的请求编号可以不同；保留首次审计来源，业务内容仍须完全一致。
                    same_payload = {k: v for k, v in previous.items() if k != "request_id"} == {
                        k: v for k, v in payload.items() if k != "request_id"
                    }
                if (
                    old["kind"] != kind
                    or not same_payload
                    or (issue and old["issue_id"] != issue)
                    or old["source"] != source
                    or old["conversation_id"] != conversation
                    or (kind != "service_closed" and old["message_id"] != message)
                ):
                    raise ValueError("ISSUE_EVENT_KEY_CONFLICT")
                return old["issue_id"]
            now = time.time()
            if issue:
                row = db.execute(
                    "SELECT * FROM issues WHERE id=? AND user_id=? AND updated_at>?",
                    (issue, user, self.cutoff()),
                ).fetchone()
                if not row:
                    raise LookupError("问题不存在或无权访问")
            else:
                if kind in {"resolved", "reopen", "service_closed"}:
                    raise ValueError("ISSUE_ID_REQUIRED")
                issue = uuid4().hex
                db.execute(
                    "INSERT INTO issues VALUES(?,?,?,?,?,?,?)",
                    (issue, user, payload.get("text", "售后问题")[:80], "processing", now, now, 0),
                )
            if kind == "resolved":
                facts = issue_facts(
                    {"kind": r[0], "payload": json.loads(r[1])}
                    for r in db.execute(
                        "SELECT kind,payload FROM issue_events WHERE user_id=? AND issue_id=? "
                        "AND kind IN ('statement','supplement','correction') "
                        "ORDER BY created_at,rowid",
                        (user, issue),
                    )
                )
                if facts["conflicts"]:
                    raise ValueError("ISSUE_FACT_CONFLICT")
            if kind == "reopen":
                # 在同一写事务中复核，防止两个并发复发事件同时依据旧解决状态通过。
                solved = db.execute(
                    "SELECT source,payload FROM issue_events "
                    "WHERE user_id=? AND issue_id=? AND kind='resolved'",
                    (user, issue),
                ).fetchall()
                if row["status"] != "user_confirmed_resolved" or not any(
                    e["source"] == "user_action"
                    or (
                        e["source"] == "user_statement"
                        and json.loads(e["payload"]).get("resolution_validated") is True
                    )
                    for e in solved
                ):
                    raise ValueError("ISSUE_NOT_RESOLVED")
            db.execute(
                "INSERT INTO issue_events VALUES(?,?,?,?,?,?,?,?,?,?)",
                (uuid4().hex, issue, user, key, kind, encoded, source, conversation, message, now),
            )
            status = {
                "resolved": "user_confirmed_resolved",
                "handoff": "waiting_human",
                "service_closed": "ended_unresolved",
                "clarification": "waiting_user",
                "reopen": "processing",
            }.get(kind)
            if kind in {"advice", "feedback", "supplement", "correction"}:
                db.execute(
                    "UPDATE issues SET status='processing' WHERE id=? AND status='waiting_user'",
                    (issue,),
                )
            if kind == "service_closed" and row["status"] == "user_confirmed_resolved":
                status = None
            if (
                kind == "resolved"
                and source != "user_action"
                and not (source == "user_statement" and payload.get("resolution_validated") is True)
            ):
                raise ValueError("解决状态必须由用户明确操作确认")
            if conversation and payload.get("auto_link"):
                db.execute(
                    "INSERT INTO issue_links VALUES(?,?,?) ON CONFLICT(conversation_id) "
                    "DO UPDATE SET issue_id=excluded.issue_id WHERE user_id=excluded.user_id",
                    (conversation, user, issue),
                )
            db.execute("UPDATE issues SET updated_at=?,version=version+1 WHERE id=?", (now, issue))
            if status:
                db.execute("UPDATE issues SET status=? WHERE id=?", (status, issue))
            return issue
