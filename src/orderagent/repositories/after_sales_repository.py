import json
from datetime import datetime, timezone
from pathlib import Path

from orderagent.repositories.sqlite import connect_sqlite
from orderagent.schemas.return_schema import (
    RETURN_COMPLETED_STATUSES,
    RETURN_PROCESSING_STATUSES,
    ReturnOperation,
)

# 已完成或处理中的可信售后状态；存在其一时不再从普通事件推断或重复占用。
ACTIVE_RETURN_STATUSES = RETURN_COMPLETED_STATUSES | RETURN_PROCESSING_STATUSES
# 已提供入口或待核查时同样禁止重新占用。
CLAIM_BLOCKING_STATUSES = ACTIVE_RETURN_STATUSES | {
    "已提供退货测试入口",
    "已提供退货入口",
    "退货操作待核查",
}


def _sql_list(values) -> str:
    """将固定状态常量转为SQL IN列表；仅用于本模块常量，不接受用户输入。"""
    return ",".join(f"'{value}'" for value in sorted(values))


# 终态不可回退；处理中只能被终态或处理中状态覆盖。
_STATUS_UPSERT_GUARD = (
    f"WHERE lower(after_sales.status) NOT IN ({_sql_list(RETURN_COMPLETED_STATUSES)}) AND "
    f"(lower(after_sales.status) NOT IN ({_sql_list(RETURN_PROCESSING_STATUSES)}) "
    f"OR lower(excluded.status) IN ({_sql_list(ACTIVE_RETURN_STATUSES)}))"
)


class AfterSalesRepository:
    """保存模拟售后当前状态与事件；订单快照仍保持只读，不记录聊天全文。"""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self._connect() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS after_sales ("
                "user_id TEXT, order_id TEXT, status TEXT NOT NULL, updated_at TEXT, "
                "PRIMARY KEY(user_id, order_id))"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS after_sales_events ("
                "event_id TEXT PRIMARY KEY, user_id TEXT, order_id TEXT, "
                "status TEXT, created_at TEXT)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS return_operations ("
                "user_id TEXT NOT NULL, order_id TEXT NOT NULL, request_id TEXT NOT NULL, "
                "status TEXT NOT NULL, payload TEXT NOT NULL, "
                "PRIMARY KEY(user_id, order_id))"
            )

    def _connect(self):
        """每次操作独立连接，使用SQLite事务和五秒锁等待。"""
        return connect_sqlite(self.path, timeout=5)

    def get_status(self, user_id: str, order_id: str) -> str:
        """无运行记录的订单统一返回未售后，绝不从历史工单推断。"""
        with self._connect() as connection:
            operation = connection.execute(
                "SELECT payload FROM return_operations WHERE user_id=? AND order_id=?",
                (user_id, order_id),
            ).fetchone()
            row = connection.execute(
                "SELECT status FROM after_sales WHERE user_id=? AND order_id=?",
                (user_id, order_id),
            ).fetchone()
        if row and row[0].casefold() in ACTIVE_RETURN_STATUSES:
            return row[0]
        if operation:
            record = ReturnOperation.model_validate_json(operation[0])
            return {
                "creating": "退货入口生成中",
                "link_ready": "已提供退货测试入口" if record.simulated else "已提供退货入口",
                "processing": "退货处理中",
                "uncertain": "退货操作待核查",
                "failed": "退货入口生成失败",
                "returned": "已退货",
                "refunded": "已退款",
            }[record.status]
        if row and row[0] not in {"问题已反馈", "已提供一次排查", "已转人工（模拟）", "转人工失败"}:
            return row[0]
        return "未售后"

    def record(self, user_id: str, order_id: str, status: str, event_id: str) -> None:
        """以工具调用/消息ID去重，原子写入事件和当前状态；仅由已核验归属的调用方使用。"""
        timestamp = datetime.now(timezone.utc).isoformat()
        event_id = json.dumps([user_id, order_id, event_id])
        with self._connect() as connection:
            inserted = connection.execute(
                "INSERT OR IGNORE INTO after_sales_events VALUES (?, ?, ?, ?, ?)",
                (event_id, user_id, order_id, status, timestamp),
            ).rowcount
            if inserted:
                connection.execute(
                    "INSERT INTO after_sales VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(user_id, order_id) DO UPDATE SET "
                    "status=excluded.status, updated_at=excluded.updated_at "
                    + _STATUS_UPSERT_GUARD,
                    (user_id, order_id, status, timestamp),
                )

    def get_return_operation(self, user_id: str, order_id: str) -> ReturnOperation | None:
        """仅按用户和订单读取操作台账，缺少记录保持未知，不从普通咨询推断已退货。"""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT payload FROM return_operations WHERE user_id=? AND order_id=?",
                (user_id, order_id),
            ).fetchone()
        return ReturnOperation.model_validate_json(row[0]) if row else None

    def claim_return_operation(self, operation: ReturnOperation) -> bool:
        """事务内检查旧终态并原子占用订单；并发和跨会话只有一个调用方能创建入口。"""
        operation = ReturnOperation.model_validate(operation.model_dump())
        if operation.status != "creating" or operation.response is not None:
            raise ValueError("只能占用尚未执行的创建操作")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT status FROM after_sales WHERE user_id=? AND order_id=?",
                (operation.user_id, operation.order_id),
            ).fetchone()
            if row and row[0].casefold() in CLAIM_BLOCKING_STATUSES:
                return False
            return bool(
                connection.execute(
                    "INSERT OR IGNORE INTO return_operations VALUES (?, ?, ?, ?, ?)",
                    (
                        operation.user_id,
                        operation.order_id,
                        operation.request_id,
                        operation.status,
                        operation.model_dump_json(),
                    ),
                ).rowcount
            )

    def update_return_operation(self, operation: ReturnOperation) -> None:
        """由可信业务路径写入操作结果；请求必须对应，完成/退款终态不可回退。"""
        operation = ReturnOperation.model_validate(operation.model_dump())
        if operation.status == "creating":
            raise ValueError("不能通过结果更新重新占用")
        response = operation.response
        if operation.status == "link_ready" and (
            response is None
            or response.status != "ready"
            or response.user_id != operation.user_id
            or response.order_id != operation.order_id
            or response.request_id != operation.request_id
            or response.simulated != operation.simulated
        ):
            raise ValueError("入口响应与操作记录不一致")
        with self._connect() as connection:
            changed = connection.execute(
                "UPDATE return_operations SET status=?, payload=? "
                "WHERE user_id=? AND order_id=? AND request_id=? "
                "AND status NOT IN ('returned','refunded')",
                (
                    operation.status,
                    operation.model_dump_json(),
                    operation.user_id,
                    operation.order_id,
                    operation.request_id,
                ),
            ).rowcount
            if not changed:
                raise ValueError("操作不存在、请求不一致或已处于终态")
