"""诊断事件与日志脱敏的共用小工具；只封装重复写法，不改变事件内容或脱敏范围。"""

import json

from langchain_core.callbacks.manager import dispatch_custom_event


def emit_diagnostic(name: str, data: dict, config=None) -> None:
    """发出官方自定义诊断事件；失败（如无回调上下文）不影响业务结果。"""
    try:
        dispatch_custom_event(name, data, config=config)
    except Exception:
        pass


def redact_json_text(text: str, secrets) -> str:
    """把JSON文本中按JSON转义后的密钥替换为[REDACTED]，空密钥跳过。"""
    for secret in secrets:
        if secret:
            text = text.replace(json.dumps(secret, ensure_ascii=False)[1:-1], "[REDACTED]")
    return text
