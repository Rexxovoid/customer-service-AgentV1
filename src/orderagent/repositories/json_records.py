"""本地只读数据加载，按仓储各自的 ID 规则建立唯一索引。"""

import json
from collections.abc import Callable, Iterable
from pathlib import Path

from pydantic import BaseModel


class DataLoadError(ValueError):
    """数据文件无法读取或结构不合法时使用的可展示异常。"""


def load_records[T: BaseModel](
    paths: Iterable[Path], model: type[T], *, key: Callable[[T], str], error: str
) -> dict[str, T]:
    """按文件和行顺序校验，跨文件拒绝重复键，错误不暴露文件内容。"""
    records = {}
    try:
        for path in paths:
            rows = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(rows, list):
                raise ValueError
            for row in rows:
                record = model.model_validate(row)
                identifier = key(record)
                if identifier in records:
                    raise ValueError
                records[identifier] = record
    except (OSError, ValueError):
        raise DataLoadError(error) from None
    return records
