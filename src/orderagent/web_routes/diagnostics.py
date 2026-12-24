"""Web 本地日志脱敏落盘与请求/质量决策诊断摘要（从 web.py 纯移动拆分）。"""

import json
import re
from pathlib import Path
from threading import Lock
from uuid import uuid4

from orderagent.diagnostics import redact_json_text
from orderagent.evaluation.runner import flatten_runs

# 本轮agent日志各类诊断事件的白名单字段；只记录摘要，不含原文或参数。
RAG_DIAGNOSTIC_FIELDS = (
    "stage",
    "error_code",
    "error_type",
    "failure_reasons",
    "seconds",
    "debug_status",
    "debug_record",
    "chunk_id",
    "document",
    "candidate_count",
    "weighted_count",
    "status_code",
    "endpoint_template",
    "selection_thinking",
    "reasoning_effort",
    "order_changed",
    "completed",
    "raw_candidate_count",
    "nonempty_candidate_count",
    "filtered_candidate_count",
    "handling",
    "applicable",
    "excerpt_valid",
    "selection_source",
    "proposal_id",
    "target_knowledge_id",
    "experience_id",
    "experience_mode",
    "skip_reason",
    "cached",
    "clarification_reason",
    "missing_slot",
    "fallback_reason",
    "original_tier",
    "fallback_tier",
    "original_thinking",
    "fallback_thinking",
    "first_error_type",
    "first_finish_reason",
    "selector_tier",
    "finish_reason",
    "raw_recovered",
    "fallback_used",
    "fallback_outcome",
)
MEMORY_DIAGNOSTIC_FIELDS = (
    "operation",
    "status",
    "seconds",
    "proposed_event_type",
    "validated_event_type",
    "saved_event_type",
    "classification_status",
    "validation_code",
    "request_id",
    "policy_version",
    "suggested_event_type",
    "classification_origin",
    "source_failure_reasons",
    "source_range_aligned",
)
MODEL_OUTPUT_FIELDS = ("stage", "error_code", "finish_reason", "usage")
ORDER_SOURCE_FIELDS = ("stage", "source", "error_code", "ownership_verified")
TOOL_EXECUTION_FIELDS = (
    "stage",
    "policy_version",
    "scope_id",
    "batch_id",
    "tool_names",
    "allowed",
    "errors",
    "next_tools",
    "dependency_stage",
    "history_status",
    "memory_status",
    "memory_saved",
    "tool",
    "call_id",
    "executed",
    "outcome",
    "error_code",
    "error_type",
    "seconds",
    "policy_seconds",
)


def event_fields(events, name: str, keys) -> list[dict]:
    """按事件名筛选官方自定义事件，仅保留白名单字段，缺失字段记为None。"""
    return [{k: e["data"].get(k) for k in keys} for e in events if e["name"] == name]


def summarize_steps(traced_runs) -> list[dict]:
    """提取执行耗时、异常类型和工具结果码，避免记录原始输入和堆栈。"""
    steps = []
    for run in flatten_runs(traced_runs):
        item = {k: run[k] for k in ("id", "parent_id", "name", "type", "seconds")}
        # 官方trace错误可能带正文/堆栈，只提取异常类名。
        error = re.search(r"\b(\w+(?:Error|Exception))\b", run["error"] or "")
        item["error_type"] = error.group(1) if error else None
        output = (run["outputs"] or {}).get("output")
        artifact = getattr(output, "artifact", None)
        if artifact is None and isinstance(getattr(output, "update", None), dict):
            artifacts = [getattr(m, "artifact", None) for m in output.update.get("messages", [])]
            artifact = next((a for a in artifacts if isinstance(a, dict)), None)
        if isinstance(artifact, dict):
            data = artifact.get("data") or {}
            item.update(
                ok=artifact.get("ok"),
                code=(artifact.get("error") or {}).get("code") or data.get("code"),
                action=data.get("action"),
            )
            if data.get("id") and data.get("data_origin"):
                knowledge_info = {
                    "id": data["id"],
                    "data_origin": data["data_origin"],
                }
                src = data.get("source") if isinstance(data.get("source"), dict) else {}
                if data["data_origin"] == "evolved_experience":
                    if src.get("selection_source"):
                        knowledge_info["selection_source"] = src["selection_source"]
                    if src.get("target_knowledge_id"):
                        knowledge_info["target_knowledge_id"] = src["target_knowledge_id"]
                item["knowledge"] = knowledge_info
        steps.append(item)
    return steps


def summarize_rag(events) -> list[dict]:
    """仅保留本地日志允许的检索字段和前五条来源摘要。"""
    rag = []
    for event in events:
        if event["name"] != "rag_diagnostic":
            continue
        data = event["data"]
        summary = {"elapsed_seconds": event["elapsed_seconds"]}
        summary.update({k: data[k] for k in RAG_DIAGNOSTIC_FIELDS if k in data})
        if isinstance(data.get("selection"), dict):
            summary["selection"] = {
                k: data["selection"][k]
                for k in ("chunk_id", "handling", "applicable", "decision")
                if k in data["selection"]
            }
        if isinstance(data.get("candidates"), list):
            summary["sources"] = [
                {k: candidate[k] for k in ("id", "document", "similarity") if k in candidate}
                for candidate in data["candidates"][:5]
            ]
        rag.append(summary)
    return rag


def summarize_quality_decision(
    request_id: str,
    created_at: str,
    steps: list[dict],
    rag_diagnostics: list[dict],
    tool_diagnostics: list[dict],
    state: dict | None,
    turn_seconds: float | None,
) -> dict | None:
    """从已脱敏的同请求诊断提炼单条只读质量决策摘要；不含对话正文、证据或身份。"""
    quality_step = next(
        (
            s
            for s in reversed(steps)
            if s.get("type") == "tool" and s.get("name") == "query_quality_support"
        ),
        None,
    )
    return_step = next(
        (
            s
            for s in reversed(steps)
            if s.get("type") == "tool" and s.get("name") == "handle_return"
        ),
        None,
    )
    if quality_step is None and not rag_diagnostics:
        return None
    decision_scope = (
        "return_policy" if (quality_step is None and return_step is not None) else "quality"
    )
    linkage = next(
        (d for d in reversed(rag_diagnostics) if d.get("stage") == "experience_linkage"), {}
    )
    selected = next((d for d in reversed(rag_diagnostics) if d.get("stage") == "selected"), {})
    rejected = next(
        (d for d in reversed(rag_diagnostics) if d.get("stage") == "selection_rejected"), {}
    )
    rerank = next(
        (d for d in reversed(rag_diagnostics) if d.get("stage") == "experience_rerank"), {}
    )
    clarify = next(
        (
            d
            for d in reversed(rag_diagnostics)
            if d.get("stage") == "no_applicable_rule_clarification"
        ),
        {},
    )
    binding = next(
        (d for d in reversed(rag_diagnostics) if d.get("stage") == "binding_metrics"), {}
    )
    knowledge = (quality_step or {}).get("knowledge") or {}
    action = (quality_step or {}).get("action")
    data_origin = knowledge.get("data_origin")
    knowledge_id = knowledge.get("id") or (selected.get("selection") or {}).get("chunk_id") or None
    selection_source = knowledge.get("selection_source") or selected.get("selection_source")
    target_id = (
        knowledge.get("target_knowledge_id")
        or selected.get("target_knowledge_id")
        or linkage.get("target_knowledge_id")
        or None
    )
    proposal_id = selected.get("proposal_id") or (
        knowledge_id if data_origin == "evolved_experience" else None
    )
    if action == "handoff":
        answer_source = "handoff"
    elif action == "clarification":
        answer_source = "clarification"
    elif selection_source in {
        "ragflow_chunk",
        "evolved_new_solution",
        "evolved_target_optimization",
    }:
        answer_source = selection_source
    elif data_origin == "evolved_experience":
        answer_source = "evolved_target_optimization" if target_id else "evolved_new_solution"
    elif data_origin == "ragflow_retrieval":
        answer_source = "ragflow_chunk"
    elif data_origin:
        answer_source = "local_static"
    else:
        answer_source = "none"

    skip_reason = linkage.get("skip_reason")
    if skip_reason is None and "INVALID_OR_STALE_EXPERIENCE" in (
        rejected.get("failure_reasons") or []
    ):
        skip_reason = "stale_or_rolled_back"
    elif (
        skip_reason is None
        and linkage.get("experience_id")
        and answer_source == "ragflow_chunk"
    ):
        skip_reason = "selector_chose_original"

    def stage_seconds(stage: str) -> float | None:
        item = next((d for d in reversed(rag_diagnostics) if d.get("stage") == stage), None)
        val = item.get("seconds") if item else None
        return round(float(val), 4) if isinstance(val, (int, float)) else None

    tool_name = "handle_return" if decision_scope == "return_policy" else "query_quality_support"
    tool_exec = next(
        (
            d
            for d in reversed(tool_diagnostics)
            if d.get("stage") == "tool_execution" and d.get("tool") == tool_name
        ),
        None,
    )
    tool_sec = (
        tool_exec["seconds"]
        if tool_exec is not None and tool_exec.get("seconds") is not None
        else (quality_step or return_step or {}).get("seconds")
    )
    rag_error = next(
        (d.get("error_code") for d in reversed(rag_diagnostics) if d.get("error_code")),
        None,
    )
    if decision_scope == "return_policy":
        error_code = (
            (state or {}).get("return_error_code")
            or (return_step or {}).get("code")
            or rag_error
            or None
        )
    else:
        error_code = (
            (state or {}).get("support_error_code")
            or (quality_step or {}).get("code")
            or rag_error
            or None
        )
    return {
        "request_id": request_id,
        "created_at": created_at,
        "decision_scope": decision_scope,
        "answer_source": answer_source,
        "knowledge_id": knowledge_id,
        "data_origin": data_origin,
        "proposal_id": proposal_id,
        "candidate_experience_id": linkage.get("experience_id"),
        "target_knowledge_id": target_id,
        "experience_mode": linkage.get("experience_mode"),
        "skip_reason": skip_reason,
        "clarification_reason": clarify.get("clarification_reason"),
        "missing_slot": clarify.get("missing_slot"),
        "binding_cached": binding.get("cached") if "cached" in binding else None,
        "rerank_order_changed": rerank.get("order_changed") if rerank else None,
        "action": action,
        "error_code": error_code,
        "timings": {
            "binding_seconds": stage_seconds("binding_metrics"),
            "retrieval_seconds": stage_seconds("retrieval_metrics"),
            "selection_seconds": stage_seconds("selection_metrics"),
            "rag_total_seconds": stage_seconds("rag_finished"),
            "tool_seconds": round(float(tool_sec), 4)
            if isinstance(tool_sec, (int, float))
            else None,
            "turn_seconds": round(float(turn_seconds), 4)
            if isinstance(turn_seconds, (int, float))
            else None,
        },
    }


def error_metadata(exc) -> dict:
    """异常仅记录类型和分类，避免任意异常正文带入用户消息/密钥/模型正文。"""
    cause = exc.__cause__ or exc.__context__
    root = exc
    seen = set()
    while id(root) not in seen:
        seen.add(id(root))
        next_cause = root.__cause__ or root.__context__
        if next_cause is None:
            break
        root = next_cause
    name = type(root).__name__
    return {
        "error_type": type(exc).__name__,
        "cause_type": type(cause).__name__ if cause is not None else None,
        "root_cause_type": name,
        "cause_category": "timeout" if "Timeout" in name else "execution_error",
    }


def write_record(log_dir: Path, log_lock: Lock, log_secrets, name: str, record: dict) -> None:
    """每请求一份格式化JSON，原子替换；保留每类20MiB额度，失败不改变业务。"""
    temporary = None
    try:
        text = redact_json_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", log_secrets
        )
        with log_lock:
            directory = log_dir / name
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f"{record['request_id']}.json"
            temporary = directory / f".{uuid4().hex}.tmp"
            temporary.write_text(text, encoding="utf-8")
            temporary.replace(target)
            # 只清理本模块生成的编号JSON；旧JSONL及无关文件均不动。
            files = sorted(
                (p for p in directory.glob("*.json") if re.fullmatch(r"[a-f0-9]{32}", p.stem)),
                key=lambda p: p.stat().st_mtime_ns,
            )
            total = sum(p.stat().st_size for p in files)
            for old in files:
                if total <= 20 * 1024 * 1024:
                    break
                if old != target:
                    size = old.stat().st_size
                    old.unlink()
                    total -= size
    except Exception:
        print("Web本地日志写入失败；请求结果不受影响。")
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
