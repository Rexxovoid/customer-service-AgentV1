"""本地SQLite共用连接：每次操作独立连接，Row结果，事务结束后关闭。"""

import sqlite3
from contextlib import contextmanager


@contextmanager
def connect_sqlite(path, timeout: float = 10):
    """返回事务内连接；with块正常结束提交、异常回滚，最后总是关闭连接。"""
    db = sqlite3.connect(path, timeout=timeout)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()
