import hashlib
import json
import sqlite3
import time

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from openai import OpenAI

from orderagent.evaluation.schemas import QualityScore
from orderagent.prompts.order_prompt import load_prompt


def check_turn(
    checks, state, messages, gateway, *, issue_repository=None, user_id=None, conversation_id=None
):
    """只检查显式机器断言，不将自然语言规格自动视为已覆盖。"""
    calls = [c for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]
    results = []
    for check in checks:
        actual = None
        available = True
        if check.kind == "state":
            actual = state.get(check.key)
        elif check.kind == "creates":
            actual = len(gateway.requests)
        elif check.kind == "operation":
            actual = gateway.last_operation.get(check.key) if gateway.last_operation else None
        elif check.kind == "tool":
            actual = any(c["name"] == check.key for c in calls)
        elif check.kind == "tool_arg":
            name, field = check.key.split(".", 1)
            actual = next(
                (c["args"].get(field) for c in reversed(calls) if c["name"] == name), None
            )
        elif check.kind == "tool_error":
            actual = any(
                isinstance(m, ToolMessage) and check.key in str(m.content) for m in messages
            )
        elif check.kind == "answer_contains":
            actual = check.key in state["messages"][-1].text
        elif check.kind in {"issue_event", "issue_status"}:
            current = next(
                (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None
            )
            available = bool(issue_repository is not None and user_id and current and current.id)
            if available:
                try:
                    with issue_repository.connect() as db:
                        if check.kind == "issue_event":
                            actual = (
                                db.execute(
                                    "SELECT 1 FROM issue_events "
                                    "WHERE user_id=? AND conversation_id IS ? "
                                    "AND message_id=? AND kind=? LIMIT 1",
                                    (user_id, conversation_id, current.id, check.key),
                                ).fetchone()
                                is not None
                            )
                        else:
                            rows = db.execute(
                                "SELECT DISTINCT i.id,i.status FROM issues i JOIN issue_events e "
                                "ON i.id=e.issue_id AND i.user_id=e.user_id "
                                "WHERE e.user_id=? AND e.conversation_id IS ? AND e.message_id=?",
                                (user_id, conversation_id, current.id),
                            ).fetchall()
                            actual = rows[0]["status"] if len(rows) == 1 else None
                except sqlite3.Error:
                    available = False
        results.append(
            {**check.model_dump(), "actual": actual, "passed": available and actual == check.value}
        )
    return results


def grade_quality(settings, record, diagnostics=None):
    """仅调用官方兼容SDK；结构校验失败不重写答案、不伪造分数。"""
    if diagnostics is None:
        diagnostics = {}
    diagnostics.update(
        model=None,
        response_id=None,
        request_id=None,
        finish_reason=None,
        usage=None,
        stream=True,
        first_event_seconds=None,
        first_content_seconds=None,
        received_events=None,
        content_characters=None,
        max_event_gap_seconds=None,
    )
    if not settings.qiwen_api_key.get_secret_value():
        raise ValueError("缺少QIWEN_API_KEY")
    system_prompt = load_prompt("judge_prompt", evaluation=True)
    user_content = json.dumps(record, ensure_ascii=False)
    # 只记录同一次compact-v1请求的元数据，不另造精简输入、不重复调用裁判。
    diagnostics["_request"] = {
        "system_prompt": system_prompt,
        "system_prompt_sha256": hashlib.sha256(system_prompt.encode()).hexdigest(),
        "user_content_sha256": hashlib.sha256(user_content.encode()).hexdigest(),
        "user_content_characters": len(user_content),
        "model": settings.qianwen,
        "input_version": "compact-v1",
        "stream": True,
        "max_tokens": 2000,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "stream_options": {"include_usage": True},
        "timeout_seconds": 30,
        "max_retries": 1,
    }
    with OpenAI(
        api_key=settings.qiwen_api_key.get_secret_value(),
        base_url=settings.qiwen_base_url,
        timeout=30,
        max_retries=1,
    ) as client:
        started = time.perf_counter()
        previous_event = None
        with client.chat.completions.stream(
            model=settings.qianwen,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            response_format={"type": "json_object"},
            max_tokens=2000,
            temperature=0,
            stream_options={"include_usage": True},
        ) as stream:
            try:
                for event in stream:
                    if event.type != "chunk":
                        continue
                    elapsed = time.perf_counter() - started
                    if diagnostics["first_event_seconds"] is None:
                        diagnostics["first_event_seconds"] = elapsed
                        diagnostics["received_events"] = 0
                        diagnostics["content_characters"] = 0
                    if previous_event is not None:
                        gap = elapsed - previous_event
                        diagnostics["max_event_gap_seconds"] = max(
                            diagnostics["max_event_gap_seconds"] or 0, gap
                        )
                    previous_event = elapsed
                    diagnostics["received_events"] += 1
                    chunk = event.chunk
                    diagnostics["model"] = chunk.model or diagnostics["model"]
                    diagnostics["response_id"] = chunk.id or diagnostics["response_id"]
                    if chunk.usage is not None:
                        diagnostics["usage"] = chunk.usage.model_dump()
                    for choice in chunk.choices:
                        if choice.index != 0:
                            continue
                        if choice.finish_reason is not None:
                            diagnostics["finish_reason"] = choice.finish_reason
                        if choice.delta.content:
                            if diagnostics["first_content_seconds"] is None:
                                diagnostics["first_content_seconds"] = elapsed
                            diagnostics["content_characters"] += len(choice.delta.content)
            finally:
                if previous_event is not None:
                    snapshot = stream.current_completion_snapshot
                    diagnostics["model"] = snapshot.model
                    diagnostics["response_id"] = snapshot.id
                    if snapshot.usage is not None:
                        diagnostics["usage"] = snapshot.usage.model_dump()
                    if snapshot.choices:
                        diagnostics["finish_reason"] = snapshot.choices[0].finish_reason
            # 由官方SDK累积正文，不自行拼接、解析流式JSON。
            response = stream.get_final_completion()
    diagnostics.update(
        model=response.model,
        response_id=response.id,
        request_id=getattr(response, "_request_id", None),
        finish_reason=response.choices[0].finish_reason if response.choices else None,
        usage=response.usage.model_dump() if response.usage else None,
    )
    if not response.choices or response.choices[0].finish_reason != "stop":
        raise ValueError("裁判输出未完整结束")
    content = response.choices[0].message.content
    if not content:
        raise ValueError("裁判未返回可见正文")
    score = QualityScore.model_validate_json(content)
    return {
        "dimensions": score.model_dump(),
        "model": response.model,
        "response_id": response.id,
        "usage": response.usage.model_dump() if response.usage else None,
    }
