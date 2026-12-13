from pathlib import Path
from typing import Protocol

from orderagent.repositories.json_records import DataLoadError as DataLoadError
from orderagent.repositories.json_records import load_records
from orderagent.schemas.order_schema import StoredOrder
from orderagent.schemas.return_schema import RETURN_COMPLETED_STATUSES


class OrderRepository(Protocol):
    """订单数据访问契约，便于以后替换数据库或电商平台适配器。"""

    def find_owned(self, order_id: str, user_id: str) -> StoredOrder | None:
        """返回指定用户所属的订单，不存在或无权访问时返回None。"""
        ...


class JsonOrderRepository:
    """从本地JSON加载的只读订单仓储，使用订单号字典索引。"""

    def __init__(self, path: Path, after_sales=None):
        """加载并校验全部订单，建立索引并拒绝重复订单号。"""
        self.after_sales = after_sales
        self._orders = load_records(
            [path],
            StoredOrder,
            key=lambda row: row.id,
            error="订单数据无法加载，请检查文件格式、必需字段与重复ID。",
        )

    def find_owned(self, order_id: str, user_id: str) -> StoredOrder | None:
        """按订单号精确取值并校验归属，返回深拷贝以保护仓储内部记录。"""
        order = self._orders.get(order_id)
        if order is None or order.user_id != user_id:
            return None
        result = order.model_copy(deep=True)
        result.after_sales_progress = (
            self.after_sales.get_status(user_id, order_id) if self.after_sales else "未售后"
        )
        completed = RETURN_COMPLETED_STATUSES
        result.after_sales_status = (
            "已售后"
            if result.after_sales_progress.casefold() in completed
            or result.order_status.casefold() in completed
            else "未售后"
        )
        return result
