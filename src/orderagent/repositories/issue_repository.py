"""结构化问题事件记忆；不维护订单终态或人工路由副本。"""

import json
import time
from pathlib import Path
from uuid import uuid4

from orderagent.repositories.sqlite import connect_sqlite


class IssueRepository:
    def __init__(self, path):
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

    def list(self, user, limit=10):
        with self.connect() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM issues WHERE user_id=? "
                    "ORDER BY updated_at DESC,rowid DESC LIMIT ?",
                    (user, min(max(limit, 1), 50)),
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
                    "SELECT payload FROM remembered_orders WHERE user_id=? "
                    "ORDER BY updated_at DESC,rowid DESC LIMIT 10",
                    (user,),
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

    def linked(self, user, conversation):
        with self.connect() as db:
            row = db.execute(
                "SELECT issue_id FROM issue_links WHERE user_id=? AND conversation_id=?",
                (user, conversation),
            ).fetchone()
            return row[0] if row else None

    def get(self, user, issue):
        with self.connect() as db:
            db.execute("BEGIN")
            row = db.execute(
                "SELECT * FROM issues WHERE id=? AND user_id=?", (issue, user)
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
                    "SELECT * FROM issues WHERE id=? AND user_id=?", (issue, user)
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
