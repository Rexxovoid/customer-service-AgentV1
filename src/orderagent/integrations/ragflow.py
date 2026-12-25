import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from difflib import unified_diff
from hashlib import sha256
from threading import Lock, local
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

import requests
from langchain_core.callbacks.manager import dispatch_custom_event
from langchain_core.exceptions import OutputParserException
from langgraph.config import get_stream_writer
from openai import (
    APITimeoutError,
    AuthenticationError,
    LengthFinishReasonError,
    PermissionDeniedError,
)
from pydantic import BaseModel, Field, ValidationError, field_validator
from ragflow_sdk import RAGFlow
from requests.adapters import HTTPAdapter

from orderagent.diagnostics import redact_json_text
from orderagent.prompts.order_prompt import load_prompt
from orderagent.repositories.support_repository import (
    is_solution_attempted,
    normalize_evidence_text,
)
from orderagent.schemas.support_schema import (
    ClarifyingSlot,
    LastAdviceFeedback,
    SupportKnowledge,
)
from orderagent.settings import PROJECT_ROOT, ConfigurationError
from orderagent.support_symptoms import (
    SAFETY_RISK_TERMS,
    adapt_experience_reply,
    contains_contact_or_pii,
    detect_assumed_unstated_os,
    has_safety_risk_term,
    redact_contact_or_pii,
)


def http_error_context(exc):
    """只记录可获取的HTTP状态和已知静态路由模板，不输出URL或资源ID。"""
    response = getattr(exc, "response", None)
    request = getattr(response, "request", None) if response is not None else None
    if request is None:
        try:
            request = getattr(exc, "request", None)
        except RuntimeError:
            request = None
    raw_url = getattr(request, "url", None)
    path = urlsplit(str(raw_url)).path if raw_url is not None else ""
    templates = (
        (r"/api/v1/datasets", "/api/v1/datasets"),
        (r"/api/v1/chats", "/api/v1/chats"),
        (r"/api/v1/retrieval", "/api/v1/retrieval"),
        (
            r"/api/v1/datasets/[^/]+/documents/[^/]+",
            "/api/v1/datasets/{dataset_id}/documents/{document_id}",
        ),
        (r"/api/v1/datasets/[^/]+/documents", "/api/v1/datasets/{dataset_id}/documents"),
        (r"/api/v1/chats/[^/]+/completions", "/api/v1/chats/{chat_id}/completions"),
        (r"/compatible-mode/v1/chat/completions", "/compatible-mode/v1/chat/completions"),
        (r"/v1/chat/completions", "/v1/chat/completions"),
        (r"/chat/completions", "/chat/completions"),
    )
    return {
        "status_code": getattr(response, "status_code", None)
        if response is not None
        else getattr(exc, "status_code", None),
        "endpoint_template": next(
            (template for pattern, template in templates if re.fullmatch(pattern, path)), None
        ),
    }


# 稳定且不含供应商敏感正文的业务诊断码；不新增异常/执行框架。
RAG_ERROR_MESSAGES = {
    "RAG_CONNECTION_ERROR": "RAGFlow连接失败，无法读取知识",
    "RAG_RETRIEVAL_TIMEOUT": "RAGFlow请求超时，未能完成知识检索",
    "RAG_AUTH_ERROR": "RAGFlow接口鉴权或权限校验失败",
    "RAG_HTTP_ERROR": "RAGFlow接口返回HTTP错误",
    "RAG_BINDING_MISMATCH": "知识库或助手名称不唯一、未找到或绑定不匹配",
    "RAG_RETRIEVAL_ERROR": "RAGFlow检索或业务响应异常",
    "RAG_NO_CANDIDATES": "当前检索条件下没有候选知识，不代表知识库必然没有对应规则",
    "RAG_NO_APPLICABLE_RULE": "已有候选，但未选出适用于当前问题的规则",
    "RAG_SELECTION_TRUNCATED": "候选已检索，规则选择模型输出截断",
    "RAG_SELECTION_TIMEOUT": "候选已检索，规则选择模型超时",
    "RAG_SELECTION_AUTH_ERROR": "规则选择模型鉴权或权限校验失败",
    "RAG_SELECTION_ERROR": "候选已检索，规则选择模型或输出结构异常",
    "RAG_EVIDENCE_INVALID": "规则摘录、来源或澄清信息未通过校验",
    "RAG_REPLY_INVALID": "已取得知识，但未能形成可可靠展示的用户方案",
}


def rag_error_code(exc: Exception, default: str = "KNOWLEDGE_SERVICE_ERROR") -> str:
    """仅ValueError携带已知RAG诊断码时原样返回，其余异常使用调用方默认码。"""
    return str(exc) if isinstance(exc, ValueError) and str(exc) in RAG_ERROR_MESSAGES else default


class TimeoutRAGFlow(RAGFlow):
    """仅补齐0.25.4官方SDK未暴露的请求超时与连接复用，不重写检索或会话协议。"""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        timeout: float,
        *,
        session: requests.Session | None = None,
        session_factory=None,
    ):
        super().__init__(api_key=api_key, base_url=base_url)
        self.timeout = timeout
        self._injected_session = session
        self._session_factory = session_factory
        self._local = local()

    def _session(self) -> requests.Session:
        """按线程复用 keep-alive 连接池；多线程注入请用 session_factory，显式禁重试。"""
        if self._injected_session is not None:
            session = self._injected_session
        else:
            session = getattr(self._local, "session", None)
            if session is None:
                if self._session_factory is not None:
                    session = self._session_factory()
                else:
                    session = requests.Session()
                    adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=0)
                    session.mount("http://", adapter)
                    session.mount("https://", adapter)
                self._local.session = session
        cookies = getattr(session, "cookies", None)
        if cookies is not None and hasattr(cookies, "clear"):
            cookies.clear()
        return session

    def close_thread_session(self) -> None:
        """关闭当前线程的非注入 Session，供一次性工作线程退出前释放连接。"""
        if self._injected_session is not None:
            return
        session = getattr(self._local, "session", None)
        if session is not None:
            self._local.session = None
            close = getattr(session, "close", None)
            if callable(close):
                close()

    def get(self, path, params=None, json=None):
        """保留官方GET协议，复用连接并增加连接/读取超时，不配置重试。"""
        response = self._session().get(
            self.api_url + path,
            params=params,
            json=json,
            headers=self.authorization_header,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response

    def post(self, path, json=None, stream=False, files=None):
        """保留官方POST协议，复用连接并增加连接/读取超时，不配置重试。"""
        response = self._session().post(
            self.api_url + path,
            json=json,
            stream=stream,
            files=files,
            headers=self.authorization_header,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response


class RuleSelection(BaseModel):
    """模型只能选择适用原文；不允许生成脱离来源的维修步骤或资格证据。"""

    model_config = {"extra": "forbid"}

    applicable: bool = Field(description="是否有直接适用且足够完整的安全处理知识")
    chunk_id: str = Field(description="所选分块ID；不适用时为空")
    paragraph_start: int = Field(strict=True, description="起始段落编号，从1开始；无适用规则时为0")
    paragraph_end: int = Field(
        strict=True, description="结束段落编号，包含该段；必须连续且属于同一候选；无适用规则时为0"
    )
    handling: Literal["basic_troubleshooting", "return_eligible", "clarify", "human"] = Field(
        description="按用户描述匹配的处理方式；return_eligible只表示支持模拟入口，不是已核验资格"
    )
    missing_information: list[str] = Field(default_factory=list)
    customer_reply: str = Field(
        default="",
        max_length=1800,
        description="quality且basic_troubleshooting、或return_policy且applicable时填写：基于excerpt整理的用户可见答复及必要条件/提醒；禁止来源、ID、synthetic、场景族和内部流程文字",
    )
    decision: (
        Literal["applicable", "missing_information", "not_applicable", "conflict", "unreliable"]
        | None
    ) = Field(
        default=None,
        description="必须与handling一致：给出排查/退货入口或政策解答填applicable；缺条件需追问时填missing_information且handling=clarify；其余不可用/冲突/不可靠选human",
    )
    # 方案 A：复用同次选规结构化输出承接语义判断（+0 次 LLM 调用；全部可选以兼容既有夹具）。
    last_advice_feedback: LastAdviceFeedback | None = Field(
        default=None,
        description="仅quality且query.last_displayed_advice非空时判断用户对上次已展示步骤的反馈状态",
    )
    unconfirmed_steps: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="仅尚未反馈全部步骤时填写上次已展示建议中未确认的简短步骤名（最多3项）",
    )
    clarifying_question: str = Field(
        default="",
        max_length=200,
        description="仅quality且decision=not_applicable且无安全风险、无前置建议时，可填一句追问关键缺失条件的自然单问",
    )
    clarifying_slot: ClarifyingSlot | None = Field(
        default=None,
        description="与clarifying_question对应的缺失条件槽位",
    )

    @field_validator("clarifying_slot", "last_advice_feedback", "decision", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("chunk_id", mode="before")
    @classmethod
    def _normalize_chunk_id(cls, value):
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("clarifying_question", "customer_reply", mode="before")
    @classmethod
    def _null_str_to_empty(cls, value):
        if value is None:
            return ""
        return value

    @field_validator("missing_information", mode="before")
    @classmethod
    def _null_list_to_empty(cls, value):
        if value is None:
            return []
        if isinstance(value, str):
            stripped = value.strip()
            return [stripped] if stripped else []
        if isinstance(value, (list, tuple)):
            return [
                item.strip() if isinstance(item, str) else item
                for item in value
                if not (isinstance(item, str) and not item.strip())
            ]
        return value

    @field_validator("unconfirmed_steps", mode="before")
    @classmethod
    def _normalize_unconfirmed_steps(cls, value):
        if value is None:
            return []
        if isinstance(value, str):
            stripped = value.strip()
            return [stripped] if stripped else []
        if isinstance(value, (list, tuple)):
            return [
                item.strip() if isinstance(item, str) else item
                for item in value
                if not (isinstance(item, str) and not item.strip())
            ][:3]
        return value


_INTERNAL_REPLY_MARKERS = (
    "知识依据",
    "reference_text",
    "chunk_id",
    "synthetic=",
    "project_authored_",
    "场景族=",
    "数据性质",
    "来源性质",
    "项目处理方向",
)
_YAML_FRONTMATTER_RE = re.compile(r"\A---\r?\n.*?\r?\n---[ \t]*(?:\r?\n|$)", re.DOTALL)
_YAML_META_LINE_RE = re.compile(
    r"^(?:title|category|knowledge_type|version|updated_on|review_status|"
    r"record_type|data_origin|synthetic)\s*[:：]",
    re.I,
)
_INTERNAL_META_FIELD_LINE_RE = re.compile(
    r"^(?:[-*•]\s*)?(?:\*\*|__)?(?:数据性质|来源性质|数据来源|来源|规则与来源|规则依据|依据|"
    r"项目处理方向|处理方向|处理边界|边界说明|边界|核验状态|审核状态|记录类型|场景族|时效与未知项)"
    r"(?:\*\*|__)?\s*[:：](?:\*\*|__)?",
    re.I,
)
_INTERNAL_PROVENANCE_LINE_RE = re.compile(
    r"synthetic\s*=|project_authored_[a-z0-9_]*|source_grounded_summary|场景族\s*=|"
    r"chunk_id|reference_text|data/(?:business_rules|support_knowledge|products)\.json|"
    r"本册使用\d+个主题|这是一条条件式问答|用于本项目\s*RAG\s*开发的整理材料|"
    r"问句与情境为模拟|不能把案例当作已执行操作",
    re.I,
)
_INTERNAL_RECORD_HEADING_RE = re.compile(
    r"^#{1,6}\s*(?:RAG-[A-Z]{2}-[A-Z]-\d+\b|.*售后规则场景问答).*", re.I
)
_RULE_CODE_HEADING_RE = re.compile(r"^#{1,6}\s*R\d{2}\s*[·•\-—:：]\s*(.+?)\s*$")
_SCAFFOLD_FIELD_LINE_RE = re.compile(
    r"^(?:\*\*|__)?(?:问题|问题与同义问法|品类与条件|适用条件|适用商品)"
    r"(?:\*\*|__)?\s*[:：](?:\*\*|__)?\s*"
)
_ANSWER_FIELD_PREFIX_RE = re.compile(
    r"^(?:\*\*|__)?(?:回答|规则摘要|资料中的基础答复)(?:\*\*|__)?\s*[:：](?:\*\*|__)?\s*"
)
_SCENARIO_BOILERPLATE_PREFIX_RE = re.compile(r"^先按本场景处理[:：]\s*")
_INLINE_INTERNAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"synthetic\s*=\s*(?:true|false)[；;，,\s]*", re.I),
    re.compile(r"project_authored_[a-z0-9_]+[；;，,\s]*", re.I),
    re.compile(r"source_grounded_summary[；;，,\s]*", re.I),
    re.compile(r"场景族\s*=\s*[A-Za-z0-9/_-]+[；;，,\s]*", re.I),
    re.compile(r"\bRAG-[A-Z]{2}-[A-Z]-\d+\b[·•\s]*", re.I),
    re.compile(r"\[S\d+\s*[·•][^\]]+\]\(https?://[^)]+\)[；;，,\s]*"),
    re.compile(r"核对日期[:：]\s*\d{4}-\d{2}-\d{2}[；;，,\s]*"),
    re.compile(r"中国境内网络生活消费的模拟场景[；;，,。]?"),
)
_FORBIDDEN_POLICY_REPLY_RE = re.compile(
    r"synthetic\s*=|project_authored_|source_grounded_summary|场景族\s*=|"
    r"\bRAG-[A-Z]{2}-[A-Z]-\d+\b|知识依据|reference_text|chunk_id|"
    r"数据性质|来源性质|项目处理方向|核对日期[:：]\s*\d{4}-\d{2}-\d{2}",
    re.I,
)


def has_internal_policy_markers(
    text: str, *, extra_markers: tuple[str, ...] = ()
) -> bool:
    """检查用户可见规则答复是否混入内部知识库元数据、记录编号或来源标记。"""
    src = str(text or "")
    if not src:
        return False
    if _FORBIDDEN_POLICY_REPLY_RE.search(src):
        return True
    return any(marker and marker in src for marker in extra_markers)


_INLINE_FIELD_BREAK_RE = re.compile(
    r"(?:(?<=[。！？!?;；])|(?<=\s))\s*"
    r"(?=(?:\*\*|__)?(?:问题与同义问法|问题|品类与条件|适用条件|适用商品|回答|规则摘要|"
    r"资料中的基础答复|项目处理方向|处理方向|规则与来源|规则依据|依据|来源性质|数据来源|来源|"
    r"处理边界|边界说明|边界|数据性质|核验状态|审核状态|记录类型|场景族|时效与未知项)"
    r"(?:\*\*|__)?\s*[:：](?:\*\*|__)?)"
)


def sanitize_policy_text(text: str) -> str:
    """代码强制剥离知识库内部元数据、场景编号与审计头，保留面向用户的规则正文。"""
    src = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not src:
        return ""
    src = _YAML_FRONTMATTER_RE.sub("", src).strip()
    if not src:
        return ""
    src = _INLINE_FIELD_BREAK_RE.sub("\n", src)
    raw_lines = [line.strip() for line in src.splitlines()]
    tagged: list[tuple[str, str]] = []
    for line in raw_lines:
        if not line or re.fullmatch(r"[-=*_]{3,}", line):
            continue
        if _YAML_META_LINE_RE.match(line):
            continue
        if line.startswith(">") and _INTERNAL_PROVENANCE_LINE_RE.search(line):
            continue
        if _INTERNAL_RECORD_HEADING_RE.match(line):
            continue
        if _INTERNAL_META_FIELD_LINE_RE.match(line):
            continue
        if _INTERNAL_PROVENANCE_LINE_RE.search(line):
            continue
        rule_heading = _RULE_CODE_HEADING_RE.match(line)
        if rule_heading:
            tagged.append(("heading", rule_heading.group(1).strip()))
            continue
        if _ANSWER_FIELD_PREFIX_RE.match(line):
            body = _ANSWER_FIELD_PREFIX_RE.sub("", line, count=1).strip()
            body = _SCENARIO_BOILERPLATE_PREFIX_RE.sub("", body, count=1).strip()
            if body:
                tagged.append(("answer", body))
            continue
        if _SCAFFOLD_FIELD_LINE_RE.match(line):
            scaffold = _SCAFFOLD_FIELD_LINE_RE.sub("", line, count=1).strip()
            if scaffold:
                tagged.append(("scaffold", scaffold))
            continue
        tagged.append(("body", line))

    has_substantive = any(kind in {"answer", "body"} for kind, _ in tagged)
    heading_count = sum(1 for kind, _ in tagged if kind == "heading")
    cleaned_lines: list[str] = []
    for kind, content in tagged:
        if kind == "scaffold" and has_substantive:
            continue
        if kind == "heading":
            if has_substantive and heading_count <= 1:
                continue
            content = f"{content}："
        text_line = content
        for pattern in _INLINE_INTERNAL_PATTERNS:
            text_line = pattern.sub("", text_line)
        text_line = re.sub(r"[ \t]{2,}", " ", text_line).strip(" ；;")
        if text_line:
            cleaned_lines.append(text_line)
    return "\n".join(cleaned_lines).strip()


def _extract_raw_text_content(raw_content) -> str:
    """从 AIMessage.content（字符串或内容块列表）提取纯文本供受控 JSON 恢复。"""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts = [
            str(block.get("text", ""))
            for block in raw_content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "\n".join(parts)
    return ""


def _extract_balanced_json_objects(text: str) -> list[str]:
    """在带前后解释或 Markdown 代码围栏的原始回复中按序提取所有平衡 JSON 对象候选。"""
    objects: list[str] = []
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        end_idx = -1
        for index in range(start, len(text)):
            ch = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_idx = index
                    break
        if end_idx != -1:
            objects.append(text[start : end_idx + 1])
            start = text.find("{", end_idx + 1)
        else:
            start = text.find("{", start + 1)
    return objects


def _extract_balanced_json_object(text: str) -> str | None:
    """兼容旧调用：返回首个平衡 JSON 对象。"""
    objects = _extract_balanced_json_objects(text)
    return objects[0] if objects else None


_NULLISH_STRINGS = frozenset({"", "null", "none", "n/a", "na", "无", "nil", "undefined"})
_QUALITY_OPTIONAL_NULLISH_STRINGS = _NULLISH_STRINGS | frozenset(
    {"not_applicable", "unapplicable", "inapplicable", "不适用", "无适用"}
)
_BENIGN_EXTRA_SELECTION_KEYS = frozenset(
    {
        "reason",
        "explanation",
        "rationale",
        "note",
        "notes",
        "analysis",
        "thought",
        "comment",
        "reasoning",
        "summary",
        "remarks",
        "document",
        "document_name",
        "excerpt",
    }
)
_RULE_SELECTION_FIELD_NAMES = frozenset(RuleSelection.model_fields)
_QUALITY_OPTIONAL_FIELD_NAMES = frozenset(
    {
        "last_advice_feedback",
        "unconfirmed_steps",
        "clarifying_question",
        "clarifying_slot",
    }
)
_QUALITY_CONTAINER_KEYS = frozenset({"quality", "quality_fields", "quality_optional"})
_WRAPPER_SELECTION_KEYS = frozenset(
    {
        "result",
        "selection",
        "rule_selection",
        "ruleselection",
        "data",
        "output",
        "response",
    }
)
_PARAGRAPH_LABEL_RE = re.compile(r"^(?:[Pp]|第|段落|para(?:graph)?|#)\s*(\d+)\s*段?$", re.I)
_PARAGRAPH_RANGE_RE = re.compile(
    r"^(?:[Pp]|第|段落|para(?:graph)?|#)?\s*(\d+)\s*段?\s*"
    r"(?:[-~～—–]|到|至)\s*"
    r"(?:[Pp]|第|段落|para(?:graph)?|#)?\s*(\d+)\s*段?$",
    re.I,
)
_CLARIFYING_SLOT_ALIASES: dict[str, str] = {
    "side": "side",
    "单侧": "side",
    "双侧": "side",
    "单双侧": "side",
    "哪边": "side",
    "哪一侧": "side",
    "ear_side": "side",
    "connection": "connection",
    "connection_type": "connection",
    "connection_mode": "connection",
    "connectivity": "connection",
    "连接": "connection",
    "连接方式": "connection",
    "system": "system",
    "os": "system",
    "operating_system": "system",
    "system_type": "system",
    "device_os": "system",
    "系统": "system",
    "操作系统": "system",
    "model": "model",
    "device_model": "model",
    "product_model": "model",
    "brand_model": "model",
    "型号": "model",
    "品牌型号": "model",
    "other": "other",
    "其他": "other",
}
_RETURN_CALENDAR_DATE_RE = re.compile(
    r"(?<!\d)(?P<y1>\d{4})\s*年\s*(?P<m1>\d{1,2})\s*月\s*(?P<d1>\d{1,2})\s*[日号]?|"
    r"(?<!\d)(?P<y2>\d{4})[-/.](?P<m2>\d{1,2})[-/.](?P<d2>\d{1,2})(?!\d)"
)
_RETURN_DISQUALIFIER_RE = re.compile(
    r"(?:超过|超|过了|已过|满|不止)\s*(?:7|七)\s*[天日]|"
    r"(?<!月)(?<!\d)(?:[89]|[1-9]\d+)\s*(?:天|日(?:前|了|以上))|"
    r"(?<!月)(?:八|九|十[一二三四五六七八九]?|二十[一二三四五六七八九]?|三十一?)"
    r"\s*(?:天|日(?:前|了|以上))|"
    r"半个月|两周|三周|一个月|几个月|半年|一年|两年|"
    r"(?:已|已经)(?:进行|完成)?激活|(?<!未)(?<!没)(?<!没有)激活(?:了|过)|"
    r"(?:已|已经)(?:进行|经过)?维修|(?<!未)(?<!没)(?<!没有)维修过|(?<!没)修过|"
    r"(?<!没)(?:有|存在|出现|已|已经)(?:外观|表面|使用|明显|轻微|严重|较多|一定){0,3}"
    r"(?:磨损|划痕|磕碰|刮花|破损|损坏|痕迹|污渍)|"
    r"(?<!无)(?<!未)(?<!没)(?<!没有)(?:轻微|明显|严重)(?:外观|表面|使用)?"
    r"(?:磨损|划痕|磕碰|刮花|破损|损坏)|"
    r"(?<!无)(?<!不)(?:缺|缺少|缺失|少了|丢了|遗失).{0,4}(?:配件|赠品|包装)|"
    r"配件(?:缺失|不全|缺少|少了|不齐)|"
    r"(?<!不)(?:属于|是)(?:私人|个性化|专属|消费者)?(?:定制|定作)|"
    r"(?<!不是)(?<!非)(?<!未)(?<!没)(?<!没有)(?:私人|个性化)?(?:定制|定作)(?:款|刻字|商品|版)|"
    r"(?<!不是)(?<!非)(?<!未)(?<!没)(?<!没有)刻字定制|"
    r"(?<!未)(?<!没)(?<!没有)(?<!不)(?:已|已经)?(?:勾选|签字|明确)?确认(?:过|了)?(?:不适用|例外)",
    re.I,
)


def _extract_single_calendar_date(text: str) -> date | None:
    found: list[date] = []
    for match in _RETURN_CALENDAR_DATE_RE.finditer(text or ""):
        y_s = match.group("y1") or match.group("y2")
        m_s = match.group("m1") or match.group("m2")
        d_s = match.group("d1") or match.group("d2")
        try:
            parsed = date(int(y_s), int(m_s), int(d_s))
        except ValueError:
            continue
        if parsed not in found:
            found.append(parsed)
    return found[0] if len(found) == 1 else None


def _can_use_fast_return_selector(query) -> bool:
    """仅对代码已核验的常规显式结构化退货事实启用非思考选规；复杂/潜在例外/安全风险保持思考模式。"""
    if getattr(query, "task", None) != "return":
        return False
    facts = getattr(query, "reported_facts", None) or []
    if not facts:
        return False
    if any(not isinstance(f, dict) or f.get("status") != "explicit" for f in facts):
        return False
    if any(f.get("field") == "store_promise" for f in facts):
        return False
    text_parts = [
        str(getattr(query, "issue", "") or ""),
        str(getattr(query, "environment", "") or ""),
        *(str(stmt or "") for stmt in (getattr(query, "original_statements", None) or ())),
        *(str(f.get("value") or "") for f in facts),
        *(str(f.get("quote") or "") for f in facts),
    ]
    joined = " ".join(text_parts)
    if has_safety_risk_term(joined):
        return False
    if _RETURN_DISQUALIFIER_RE.search(joined):
        return False
    by_field = {f.get("field"): str(f.get("value") or "") for f in facts}
    receipt_d = _extract_single_calendar_date(by_field.get("receipt_date", ""))
    notice_d = _extract_single_calendar_date(by_field.get("notice_date", ""))
    if receipt_d is not None and notice_d is not None:
        delta = (notice_d - receipt_d).days
        if delta < 0 or delta > 7:
            return False
    return True


def _infer_slot_from_question(question: str) -> str:
    low = (question or "").casefold()
    if any(k in low for k in ("蓝牙", "有线", "接收器", "usb", "2.4g", "连接方式", "怎么连")):
        return "connection"
    if any(k in low for k in ("系统", "windows", "macos", "ios", "android")):
        return "system"
    if any(k in low for k in ("单侧", "双侧", "左耳", "右耳", "一边", "两边", "哪边")):
        return "side"
    if any(k in low for k in ("型号", "品牌", "哪款")):
        return "model"
    return "other"


def _parse_int_like_paragraph(val):
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return int(val)
    if isinstance(val, str):
        stripped = val.strip()
        if stripped.isascii() and stripped.isdigit():
            return int(stripped)
        matched = _PARAGRAPH_LABEL_RE.match(stripped)
        if matched is not None:
            return int(matched.group(1))
    return val


def _parse_paragraph_range(val) -> tuple[int, int] | None:
    if not isinstance(val, str):
        return None
    matched = _PARAGRAPH_RANGE_RE.match(val.strip())
    if matched is None:
        return None
    start, end = int(matched.group(1)), int(matched.group(2))
    if 1 <= start <= end:
        return start, end
    return None


def _unwrap_selection_dict(obj):
    """仅解包已知单键外层包装对象（如 {"result": {...}}），绝不跳过未知同级键。"""
    current = obj
    for _ in range(2):
        if not isinstance(current, dict) or len(current) != 1:
            break
        key, value = next(iter(current.items()))
        if (
            isinstance(key, str)
            and key.strip().lower() in _WRAPPER_SELECTION_KEYS
            and isinstance(value, dict)
            and any(inner_key in _RULE_SELECTION_FIELD_NAMES for inner_key in value)
        ):
            current = value
        else:
            break
    return current


def _is_nullish_zero_paragraph(val) -> bool:
    return val is None or (isinstance(val, str) and val.strip().lower() in _NULLISH_STRINGS)


def _extract_contiguous_paragraph_bounds(raw_paragraphs) -> tuple[int, int] | None:
    if isinstance(raw_paragraphs, str):
        return _parse_paragraph_range(raw_paragraphs)
    if not isinstance(raw_paragraphs, list) or not raw_paragraphs:
        return None
    nums: list[int] = []
    for item in raw_paragraphs:
        parsed_item = _parse_int_like_paragraph(item)
        if not (isinstance(parsed_item, int) and not isinstance(parsed_item, bool)) or (
            parsed_item < 1
        ):
            return None
        nums.append(parsed_item)
    ordered = sorted(set(nums))
    if ordered == list(range(ordered[0], ordered[-1] + 1)):
        return ordered[0], ordered[-1]
    return None


def _try_recover_raw_selection(raw_content) -> RuleSelection | None:
    """对可确定解析的格式瑕疵做受控恢复（围栏、尾逗号、字面null、quality空壳键、单层包装等）。

    不放宽 RuleSelection 直接校验的 extra='forbid'、非法枚举、错误类型或证据一致性校验。
    """
    text = _extract_raw_text_content(raw_content).lstrip("\ufeff").strip()
    if not text:
        return None
    parsed = None
    candidates: list[str] = [text]
    for fenced in re.finditer(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", text, re.S | re.I):
        block = fenced.group(1).strip()
        if block and block not in candidates:
            candidates.append(block)
    for balanced in _extract_balanced_json_objects(text):
        if balanced not in candidates:
            candidates.append(balanced)
    fallback_dict = None
    for candidate in candidates:
        for attempt in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
            try:
                obj = json.loads(attempt, strict=False)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], dict):
                obj = obj[0]
            obj = _unwrap_selection_dict(obj)
            if isinstance(obj, dict):
                if any(k in _RULE_SELECTION_FIELD_NAMES for k in obj):
                    parsed = obj
                    break
                if fallback_dict is None:
                    fallback_dict = obj
        if parsed is not None:
            break
    if parsed is None:
        parsed = fallback_dict
    if parsed is None:
        return None
    normalized = {
        key: value
        for key, value in parsed.items()
        if key not in _BENIGN_EXTRA_SELECTION_KEYS
    }
    # DeepSeek 非思考 json_mode 受提示词“quality可选字段”启发，偶发输出顶层
    # "quality": null/{} 或将 4 个质量可选字段嵌套在 "quality" 对象下；仅接受空壳或
    # 严格由这 4 个声明字段组成的子对象，含任意未知键时保留原键交由 extra="forbid" 拒绝。
    for q_key in [k for k in normalized if k in _QUALITY_CONTAINER_KEYS]:
        q_val = normalized[q_key]
        if (
            q_val is None
            or q_val is False
            or q_val == []
            or q_val == {}
            or (
                isinstance(q_val, str)
                and q_val.strip().lower() in _QUALITY_OPTIONAL_NULLISH_STRINGS
            )
        ):
            normalized.pop(q_key)
        elif isinstance(q_val, dict) and set(q_val).issubset(_QUALITY_OPTIONAL_FIELD_NAMES):
            normalized.pop(q_key)
            for sub_k, sub_v in q_val.items():
                normalized.setdefault(sub_k, sub_v)
    applicable = normalized.get("applicable")
    if isinstance(applicable, str) and applicable.strip().lower() in {"true", "false"}:
        normalized["applicable"] = applicable.strip().lower() == "true"
    for enum_field in ("handling", "decision", "last_advice_feedback", "clarifying_slot"):
        enum_val = normalized.get(enum_field)
        if isinstance(enum_val, str):
            normalized[enum_field] = enum_val.strip().lower()
    decision_val = normalized.get("decision")
    if isinstance(decision_val, str) and decision_val in _NULLISH_STRINGS:
        normalized["decision"] = None
    for quality_opt in ("last_advice_feedback", "clarifying_slot"):
        val = normalized.get(quality_opt)
        if (
            val is False
            or val == []
            or val == {}
            or (isinstance(val, str) and val in _QUALITY_OPTIONAL_NULLISH_STRINGS)
        ):
            normalized[quality_opt] = None
    slot_val = normalized.get("clarifying_slot")
    if isinstance(slot_val, str):
        mapped_slot = _CLARIFYING_SLOT_ALIASES.get(slot_val)
        if mapped_slot is not None:
            normalized["clarifying_slot"] = mapped_slot
    for str_field in ("customer_reply", "clarifying_question"):
        val = normalized.get(str_field)
        if (
            val is None
            or val is False
            or val == []
            or val == {}
            or (
                isinstance(val, str)
                and val.strip().lower() in {"null", "none", "nil", "undefined"}
            )
        ):
            normalized[str_field] = ""
    # 超过 200 字的 clarifying_question 后续也会被 _sanitize_selector_clarifying_question
    # （上限 120 字）丢弃；在受控恢复阶段直接置空以避免无意义的思考模式降级，不截断或改写问句。
    if (
        isinstance(normalized.get("clarifying_question"), str)
        and len(normalized["clarifying_question"].strip()) > 200
    ):
        normalized["clarifying_question"] = ""
        normalized["clarifying_slot"] = None
    # 仅修正已知字段间的枚举笔误互换，绝不放宽未知枚举值（如 invalid-value）。
    if normalized.get("decision") == "clarify" and normalized.get("handling") == "clarify":
        normalized["decision"] = "missing_information"
    if normalized.get("handling") == "missing_information" and normalized.get("decision") in {
        None,
        "missing_information",
        "clarify",
    }:
        normalized["handling"] = "clarify"
        normalized["decision"] = "missing_information"
    if normalized.get("decision") in {"return_eligible", "basic_troubleshooting"} and (
        normalized.get("handling") == normalized.get("decision")
    ):
        normalized["decision"] = "applicable"
    if (
        normalized.get("decision") == "human"
        and normalized.get("handling") == "human"
        and normalized.get("applicable") in {False, None}
    ):
        normalized["decision"] = "not_applicable"
    missing_val = normalized.get("missing_information")
    if (
        missing_val is None
        or missing_val is False
        or missing_val == {}
        or (isinstance(missing_val, str) and missing_val.strip().lower() in _NULLISH_STRINGS)
    ):
        normalized["missing_information"] = []
    elif isinstance(missing_val, list):
        cleaned_missing = []
        valid_items = True
        for item in missing_val:
            if item is None:
                continue
            if isinstance(item, str):
                s = item.strip()
                if s:
                    cleaned_missing.append(s)
            elif isinstance(item, dict):
                extracted = next(
                    (
                        str(item[k]).strip()
                        for k in ("question", "text", "field", "description", "label")
                        if isinstance(item.get(k), str) and item[k].strip()
                    ),
                    "",
                )
                if extracted:
                    cleaned_missing.append(extracted)
                else:
                    valid_items = False
                    break
            else:
                valid_items = False
                break
        if valid_items:
            if (
                cleaned_missing
                and normalized.get("handling")
                in {"return_eligible", "basic_troubleshooting", "human"}
                and all(item.strip().lower() in _NULLISH_STRINGS for item in cleaned_missing)
            ):
                cleaned_missing = []
            normalized["missing_information"] = cleaned_missing
    steps_val = normalized.get("unconfirmed_steps")
    if (
        steps_val is None
        or steps_val is False
        or steps_val == {}
        or (isinstance(steps_val, str) and steps_val.strip().lower() in _NULLISH_STRINGS)
    ):
        normalized["unconfirmed_steps"] = []
    elif isinstance(steps_val, list):
        cleaned_steps = []
        valid_steps = True
        for item in steps_val:
            if item is None:
                continue
            if isinstance(item, str):
                s = item.strip()
                if s and s.lower() not in _NULLISH_STRINGS:
                    cleaned_steps.append(s)
            elif isinstance(item, dict):
                extracted = next(
                    (
                        str(item[k]).strip()
                        for k in ("step", "name", "text", "label", "action")
                        if isinstance(item.get(k), str) and item[k].strip()
                    ),
                    "",
                )
                if extracted and extracted.lower() not in _NULLISH_STRINGS:
                    cleaned_steps.append(extracted)
                else:
                    valid_steps = False
                    break
            else:
                valid_steps = False
                break
        if valid_steps:
            normalized["unconfirmed_steps"] = cleaned_steps[:3]
    for field in ("paragraph_start", "paragraph_end"):
        if field in normalized:
            normalized[field] = _parse_int_like_paragraph(normalized[field])
    for range_key in ("paragraphs", "paragraph_range"):
        if range_key in normalized:
            bounds = (
                _extract_contiguous_paragraph_bounds(normalized[range_key])
                if range_key == "paragraphs"
                else _parse_paragraph_range(normalized[range_key])
            )
            if bounds is not None:
                p_start = normalized.get("paragraph_start")
                p_end = normalized.get("paragraph_end")
                if p_start is None and p_end is None:
                    normalized.pop(range_key)
                    normalized["paragraph_start"], normalized["paragraph_end"] = bounds
                elif (p_start, p_end) == bounds:
                    normalized.pop(range_key)
    if normalized.get("applicable") is None:
        if normalized.get("decision") in {"not_applicable", "conflict", "unreliable"} or (
            normalized.get("handling") == "human"
        ):
            normalized["applicable"] = False
        elif (
            normalized.get("decision") == "applicable"
            and normalized.get("handling") in {"return_eligible", "basic_troubleshooting"}
            and isinstance(normalized.get("chunk_id"), str)
            and normalized["chunk_id"].strip()
            and isinstance(normalized.get("paragraph_start"), int)
            and not isinstance(normalized.get("paragraph_start"), bool)
            and isinstance(normalized.get("paragraph_end"), int)
            and not isinstance(normalized.get("paragraph_end"), bool)
            and 1 <= normalized["paragraph_start"] <= normalized["paragraph_end"]
        ):
            normalized["applicable"] = True
        elif (
            normalized.get("decision") == "missing_information"
            and normalized.get("handling") == "clarify"
            and bool(normalized.get("missing_information"))
        ):
            normalized["applicable"] = True
    if normalized.get("applicable") is False:
        chunk_val = normalized.get("chunk_id")
        if chunk_val is None or (
            isinstance(chunk_val, str) and chunk_val.strip().lower() in _NULLISH_STRINGS
        ):
            normalized["chunk_id"] = ""
        if "paragraph_start" not in normalized or _is_nullish_zero_paragraph(
            normalized.get("paragraph_start")
        ):
            normalized["paragraph_start"] = 0
        if "paragraph_end" not in normalized or _is_nullish_zero_paragraph(
            normalized.get("paragraph_end")
        ):
            normalized["paragraph_end"] = 0
        if normalized.get("handling") is None or (
            isinstance(normalized.get("handling"), str)
            and normalized["handling"].strip().lower() in _NULLISH_STRINGS
        ):
            normalized["handling"] = "human"
    elif (
        normalized.get("applicable") is True
        and normalized.get("decision") == "missing_information"
        and normalized.get("handling") == "clarify"
        and (
            normalized.get("chunk_id") is None
            or (
                isinstance(normalized.get("chunk_id"), str)
                and normalized["chunk_id"].strip().lower() in _NULLISH_STRINGS
            )
        )
        and (
            normalized.get("paragraph_start") == 0
            or _is_nullish_zero_paragraph(normalized.get("paragraph_start"))
        )
        and (
            normalized.get("paragraph_end") == 0
            or _is_nullish_zero_paragraph(normalized.get("paragraph_end"))
        )
    ):
        normalized["chunk_id"] = ""
        normalized["paragraph_start"] = 0
        normalized["paragraph_end"] = 0
    try:
        return RuleSelection.model_validate(normalized)
    except ValidationError:
        return None


def _sanitize_selector_unconfirmed_steps(
    steps: list[str] | tuple[str, ...], *, forbidden_markers: tuple[str, ...] = ()
) -> tuple[str, ...]:
    """仅保留简短、安全、无内部标记且不含联系方式的未确认步骤名（最多 3 项）。"""
    cleaned: list[str] = []
    markers = (*_INTERNAL_REPLY_MARKERS, *(m for m in forbidden_markers if m))
    for item in steps or ():
        text = re.sub(r"\s+", " ", str(item or "")).strip(" ，,。！？!?;；、:：")
        if not text or len(text) > 24:
            continue
        if any(m in text for m in markers):
            continue
        if (
            contains_contact_or_pii(text)
            or has_safety_risk_term(text)
            or any(term in text for term in SAFETY_RISK_TERMS)
        ):
            continue
        if text not in cleaned:
            cleaned.append(text)
        if len(cleaned) >= 3:
            break
    return tuple(cleaned)


def _sanitize_selector_clarifying_question(
    question: str,
    slot: str | None,
    *,
    forbidden_markers: tuple[str, ...] = (),
) -> tuple[str, str] | None:
    """校验选规生成的低风险单句补问：单问、非空、无内部标记、无 PII 与安全词。"""
    text = re.sub(r"\s+", " ", str(question or "")).strip()
    if not text or len(text) > 120 or "\n" in text:
        return None
    q_marks = text.count("？") + text.count("?")
    if q_marks > 1:
        return None
    if q_marks == 0:
        text = text.rstrip("。！!，,；; ") + "？"
    elif not text.endswith(("？", "?")):
        return None
    if len(text) < 4:
        return None
    markers = (*_INTERNAL_REPLY_MARKERS, *(m for m in forbidden_markers if m))
    if any(m in text for m in markers):
        return None
    if (
        contains_contact_or_pii(text)
        or has_safety_risk_term(text)
        or any(term in text for term in SAFETY_RISK_TERMS)
    ):
        return None
    valid_slot = slot if slot in {"side", "connection", "system", "model", "other"} else "other"
    return valid_slot, text


class RagflowKnowledge:
    """通过官方检索获取证据，再用官方结构化输出选择原文，不创建第二个执行Agent。"""

    experiences = None
    # 类默认值 0 保留旧夹具逐次核验契约；实例化时按 Settings 启用短时有界复用。
    binding_cache_ttl_seconds = 0.0
    selection_cache_ttl_seconds = 0.0

    # 按独立安全风险类别分组校验：目标原文中出现的每一类安全警告，经验正文及用户短话术均须保留。
    _TARGET_WARNING_GROUPS = (
        (
            "stop_use_power",
            (
                "立即停止使用",
                "停止使用",
                "停止充电",
                "立即断电",
                "断电",
                "鼓包",
                "冒烟",
                "起火",
                "漏液",
                "触电",
                "漏电",
                "烧焦",
                "烧糊",
                "焦味",
                "发烫",
                "过热",
                "烫手",
                "爆炸",
                "安全警告",
                "风险警告",
            ),
            (
                "停止使用",
                "停止充电",
                "立即停止",
                "立即停用",
                "立刻停用",
                "断电",
                "切勿继续",
                "请勿继续",
            ),
        ),
        (
            "liquid_ingress",
            ("进水", "滴入液体", "漏液", "受潮"),
            ("进水", "液体", "漏液", "受潮", "潮湿", "沾水"),
        ),
        (
            "no_disassembly",
            ("勿拆机", "不要拆", "切勿拆", "禁止拆", "不拆机", "勿拆轴", "强行拔", "强拔键帽"),
            ("拆机", "拆开", "拆解", "拆轴", "强拔", "强行拔"),
        ),
        (
            "hearing_protection",
            ("先摘下", "摘下耳机", "摘下来", "耳压不适", "声音刺耳", "损伤听力", "音量别开太大"),
            ("摘下", "调低音量", "音量", "别继续试听", "停止试听", "停止使用"),
        ),
        (
            "optical_eye",
            ("勿直视", "不要直视", "切勿直视", "底部强光", "激光"),
            ("直视", "强光", "激光"),
        ),
        (
            "charger_tool",
            ("不匹配的充电器", "强刷未知", "未知程序"),
            ("匹配", "原装", "强刷", "未知", "停止充电"),
        ),
    )
    _TARGET_EXCLUSIONS = (
        ("蓝牙", ("蓝牙", "bluetooth")),
        ("有线", ("有线", "usb", "插线")),
        ("无线", ("无线", "蓝牙", "接收器", "2.4g")),
        ("接收器", ("接收器", "2.4g", "dongle")),
        ("macos", ("macos", "mac os", "苹果电脑")),
        ("windows", ("windows", "win10", "win11")),
        ("ios", ("ios", "iphone", "ipad", "苹果手机")),
        ("android", ("android", "安卓")),
    )

    @staticmethod
    def _duplicates_remote_evidence(experience: SupportKnowledge, remote_evidence: dict) -> bool:
        """避免与云端原文完全重复的经验占两份候选，保留云端原文权威性。"""
        exp_norm = normalize_evidence_text(experience.answer)
        if not exp_norm:
            return False
        return any(
            normalize_evidence_text(item.get("content", "")) == exp_norm
            for item in remote_evidence.values()
        )

    @classmethod
    def _target_blocks_experience(
        cls, target_content: str, experience: SupportKnowledge, query
    ) -> str | None:
        """逐类核对目标原文安全警告及显式排除条件，漏掉任一安全警告或环境冲突即跳过经验。"""
        target_low = (target_content or "").casefold()
        answer_low = (experience.answer or "").casefold()
        raw_reply = (experience.customer_reply or "").strip()
        visible_low = (
            adapt_experience_reply(experience, query).casefold()
            if 0 < len(raw_reply) <= 90
            else answer_low
        )
        for _, triggers, keepers in cls._TARGET_WARNING_GROUPS:
            if any(marker in target_low for marker in triggers):
                if not any(keeper in answer_low for keeper in keepers) or not any(
                    keeper in visible_low for keeper in keepers
                ):
                    return "target_risk_warning_authority"
        env_low = f"{query.environment} {' '.join(query.original_statements)}".casefold()
        for label, aliases in cls._TARGET_EXCLUSIONS:
            excluded = (
                f"不适用{label}" in target_low
                or f"不适用于{label}" in target_low
                or f"不支持{label}" in target_low
                or f"仅限非{label}" in target_low
            )
            if excluded and any(alias in env_low for alias in aliases):
                return "target_incompatible_environment"
        return None

    def __init__(self, settings, model):
        if model is not None and urlsplit(settings.api_base_url).hostname != "api.deepseek.com":
            raise ConfigurationError(
                "规则选择低推理配置仅验证了DeepSeek官方服务；其他服务需先验证参数支持，不静默忽略。"
            )
        self.client = TimeoutRAGFlow(
            settings.ragflow_api_key.get_secret_value(),
            settings.ragflow_api_url,
            settings.ragflow_timeout_seconds,
        )
        self.dataset_name = settings.ragflow_dataset_name
        self.vector_weight = settings.ragflow_vector_weight
        self.assistant_name = settings.ragflow_assistant_name
        self.binding_cache_ttl_seconds = float(
            getattr(settings, "ragflow_binding_cache_ttl_seconds", 0.0)
        )
        # 仅在 Settings 启用短 TTL 时开启内容寻址退货选规缓存（仍每次实时核验绑定与检索）；
        # 类默认 0 保证 object.__new__ 单元测试夹具逐次执行不缓存。
        self.selection_cache_ttl_seconds = (
            min(max(self.binding_cache_ttl_seconds * 2.0, 30.0), 60.0)
            if self.binding_cache_ttl_seconds > 0
            else 0.0
        )
        self._binding_lock = Lock()
        self._binding_cache = None
        self._selection_cache_lock = Lock()
        self._selection_cache: dict[str, tuple[float, SupportKnowledge]] = {}
        self.selection_budget = settings.ragflow_selection_max_tokens
        self.selection_effort = settings.ragflow_selection_reasoning_effort
        self.evidence_debug = settings.ragflow_evidence_debug
        self.debug_secrets = [
            settings.ragflow_api_key.get_secret_value(),
            settings.api_key.get_secret_value(),
        ]
        self.selector = None
        self.fast_selector = None
        if model is None:
            return  # 仅测评的纯检索路径，不创建或请求选择模型。
        # 复制官方模型配置，按任务选择思考模式。主 Agent 的预算及推理配置不变。
        selector_model = model.model_copy(
            update={
                "max_tokens": settings.ragflow_selection_max_tokens,
                "reasoning_effort": settings.ragflow_selection_reasoning_effort,
                "extra_body": {**(model.extra_body or {}), "thinking": {"type": "enabled"}},
            }
        )
        self.selector = selector_model.with_structured_output(
            RuleSelection, method="json_mode", include_raw=True
        )
        if not settings.ragflow_quality_thinking:
            fast_model = selector_model.model_copy(
                update={
                    "reasoning_effort": None,
                    "extra_body": {**(model.extra_body or {}), "thinking": {"type": "disabled"}},
                }
            )
            self.fast_selector = fast_model.with_structured_output(
                RuleSelection, method="json_mode", include_raw=True
            )

    def find(self, query, *, retrieval_only=False, vector_weight=None):
        """仅检索指定库并核对助手绑定；异常由业务工具转人工，禁止回退常识答案。"""
        started = time.perf_counter()
        try:
            if vector_weight is not None and (not retrieval_only or not 0 <= vector_weight <= 1):
                raise ValueError(
                    "vector_weight requires retrieval_only and a finite value in [0,1]"
                )
            return self._find(query, retrieval_only=retrieval_only, vector_weight=vector_weight)
        except Exception as exc:
            selecting = "rag_stage=selection" in getattr(exc, "__notes__", [])
            code = rag_error_code(exc, default="")
            if not code:
                if isinstance(exc, LengthFinishReasonError):
                    code = "RAG_SELECTION_TRUNCATED"
                elif isinstance(exc, APITimeoutError):
                    code = "RAG_SELECTION_TIMEOUT"
                elif isinstance(exc, (AuthenticationError, PermissionDeniedError)):
                    code = "RAG_SELECTION_AUTH_ERROR"
                elif isinstance(exc, requests.Timeout):
                    code = "RAG_RETRIEVAL_TIMEOUT"
                elif isinstance(exc, requests.ConnectionError):
                    code = "RAG_CONNECTION_ERROR"
                elif isinstance(exc, requests.HTTPError):
                    code = (
                        "RAG_AUTH_ERROR"
                        if exc.response is not None and exc.response.status_code in {401, 403}
                        else "RAG_HTTP_ERROR"
                    )
                else:
                    code = "RAG_SELECTION_ERROR" if selecting else "RAG_RETRIEVAL_ERROR"
            self._diagnostic(
                {
                    "stage": "rag_exception",
                    "error_type": type(exc).__name__,
                    "error_code": code,
                    **http_error_context(exc),
                    "cause_type": type(exc.__cause__).__name__ if exc.__cause__ else None,
                }
            )
            wrapped = ValueError(code)
            rag_decision = getattr(exc, "rag_decision", None)
            if code == "RAG_NO_APPLICABLE_RULE":
                if rag_decision in {
                    "applicable",
                    "missing_information",
                    "not_applicable",
                    "conflict",
                    "unreliable",
                }:
                    wrapped.rag_decision = rag_decision
                for attr in (
                    "rag_last_advice_feedback",
                    "rag_unconfirmed_steps",
                    "rag_clarifying_question",
                    "rag_clarifying_slot",
                ):
                    val = getattr(exc, attr, None)
                    if val:
                        setattr(wrapped, attr, val)
            raise wrapped from exc
        finally:
            self._diagnostic({"stage": "rag_finished", "seconds": time.perf_counter() - started})

    def _rank_quality(self, evidence, chunks, category):
        """只在已召回证据中做有限重排。质量统计失效时保留 RAGFlow 原序。"""
        store = getattr(self, "evolution", None)
        if store is None or len(evidence) < 2:
            return evidence
        try:
            weights = store.candidate_weights(category, list(evidence))
            if not weights or all(w == 1 for w in weights.values()):
                return evidence
            if any(not 0.5 <= weight <= 1.5 for weight in weights.values()):
                return evidence
            scores = {str(c.id): float(c.similarity) for c in chunks[:5] if str(c.id) in evidence}
            if any(not math.isfinite(v) or not 0 <= v <= 1 for v in scores.values()):
                return evidence
            if sorted(evidence, key=scores.get, reverse=True) != list(evidence):
                return evidence
            # 远端原序优先，同分稳定；权重只调整接近的候选，不影响证据内容及资格。
            ranked = sorted(
                evidence, key=lambda k: scores[k] + 0.08 * (weights.get(k, 1.0) - 1), reverse=True
            )
            self._diagnostic(
                {
                    "stage": "experience_rerank",
                    "candidate_count": len(ranked),
                    "order_changed": ranked != list(evidence),
                    "weighted_count": len(weights),
                }
            )
            return {k: evidence[k] for k in ranked}
        except Exception:
            self._diagnostic({"stage": "experience_rerank_unavailable"})
            return evidence

    def _clear_binding_cache(self) -> None:
        lock = getattr(self, "_binding_lock", None)
        if lock is not None:
            with lock:
                self._binding_cache = None
        else:
            self._binding_cache = None

    def _clear_selection_cache(self) -> None:
        lock = getattr(self, "_selection_cache_lock", None)
        if lock is not None:
            with lock:
                cache = getattr(self, "_selection_cache", None)
                if cache is not None:
                    cache.clear()
        else:
            cache = getattr(self, "_selection_cache", None)
            if cache is not None:
                cache.clear()

    def _get_cached_selection(self, cache_key: str) -> SupportKnowledge | None:
        ttl = float(getattr(self, "selection_cache_ttl_seconds", 0.0) or 0.0)
        if ttl <= 0:
            return None
        cache = getattr(self, "_selection_cache", None)
        if not cache:
            return None
        now = time.monotonic()
        lock = getattr(self, "_selection_cache_lock", None)
        if lock is not None:
            with lock:
                entry = cache.get(cache_key)
                if entry is not None and entry[0] > now:
                    return entry[1].model_copy(deep=True)
                if entry is not None:
                    cache.pop(cache_key, None)
        else:
            entry = cache.get(cache_key)
            if entry is not None and entry[0] > now:
                return entry[1].model_copy(deep=True)
            if entry is not None:
                cache.pop(cache_key, None)
        return None

    def _put_cached_selection(self, cache_key: str, knowledge: SupportKnowledge) -> None:
        ttl = float(getattr(self, "selection_cache_ttl_seconds", 0.0) or 0.0)
        if ttl <= 0:
            return
        cache = getattr(self, "_selection_cache", None)
        if cache is None:
            return
        expires = time.monotonic() + ttl
        lock = getattr(self, "_selection_cache_lock", None)
        if lock is not None:
            with lock:
                if len(cache) >= 64:
                    oldest = next(iter(cache))
                    cache.pop(oldest, None)
                cache[cache_key] = (expires, knowledge.model_copy(deep=True))
        else:
            if len(cache) >= 64:
                oldest = next(iter(cache))
                cache.pop(oldest, None)
            cache[cache_key] = (expires, knowledge.model_copy(deep=True))

    def _resolve_binding(self, *, quality: bool, concurrent: bool = False) -> tuple[str, bool]:
        """校验数据集与助手唯一绑定；仅普通质量查询允许按短 TTL 复用已校验绑定 ID。"""
        ttl = float(getattr(self, "binding_cache_ttl_seconds", 0.0) or 0.0)
        cache_key = (id(self.client), self.dataset_name, self.assistant_name)
        lock = getattr(self, "_binding_lock", None)
        if quality and ttl > 0:
            now = time.monotonic()
            if lock is not None:
                with lock:
                    cached = getattr(self, "_binding_cache", None)
            else:
                cached = getattr(self, "_binding_cache", None)
            if cached is not None and cached[0] == cache_key and cached[2] > now:
                return cached[1], True
        # 两个独立的只读 SDK 调用在实时核验时可重叠等待以减半往返耗时；纯检索路径保持串行。
        if quality or concurrent:
            def _fetch_chats():
                try:
                    return self.client.list_chats(name=self.assistant_name)
                finally:
                    closer = getattr(self.client, "close_thread_session", None)
                    if callable(closer):
                        closer()

            pool = ThreadPoolExecutor(max_workers=1)
            completed_both = False
            try:
                pending = pool.submit(_fetch_chats)
                datasets = self.client.list_datasets(name=self.dataset_name)
                chats = pending.result()
                completed_both = True
            finally:
                if not completed_both:
                    self._clear_binding_cache()
                pool.shutdown(wait=completed_both, cancel_futures=True)
        else:
            datasets = self.client.list_datasets(name=self.dataset_name)
            chats = self.client.list_chats(name=self.assistant_name)
        datasets = [item for item in datasets if item.name == self.dataset_name]
        chats = [item for item in chats if item.name == self.assistant_name]
        if len(datasets) != 1 or len(chats) != 1 or datasets[0].id not in chats[0].dataset_ids:
            self._clear_binding_cache()
            raise ValueError("RAG_BINDING_MISMATCH")
        dataset_id = datasets[0].id
        if quality and ttl > 0:
            entry = (cache_key, dataset_id, time.monotonic() + ttl)
            if lock is not None:
                with lock:
                    self._binding_cache = entry
            else:
                self._binding_cache = entry
        return dataset_id, False

    def _find(self, query, *, retrieval_only=False, vector_weight=None):
        """官方检索与结构化选择，失败以稳定诊断码交给业务处理。"""
        vector_weight = (
            vector_weight if vector_weight is not None else getattr(self, "vector_weight", 0.5)
        )
        is_return_task = query.task in {"return", "return_policy"} or query.issue.startswith(
            "退货规则与适用条件"
        )
        quality = not retrieval_only and query.task == "quality" and not is_return_task
        self._diagnostic({"stage": "retrieval_started"})
        binding_started = time.perf_counter()
        retrieval_started = None
        try:
            dataset_id, binding_cached = self._resolve_binding(
                quality=quality, concurrent=not retrieval_only
            )
            self._diagnostic(
                {
                    "stage": "binding_metrics",
                    "seconds": time.perf_counter() - binding_started,
                    "completed": True,
                    "cached": binding_cached,
                }
            )
            retrieval_started = time.perf_counter()
            safe_issue = redact_contact_or_pii(query.issue)
            safe_env = redact_contact_or_pii(query.environment)
            safe_desc = redact_contact_or_pii(query.search_description)
            cat_zh = dict(headphones="耳机", mice="鼠标", keyboards="键盘")[query.category]
            # 退货申请检索去掉英文目录名（避免命中 _01_商品事实问答 挤占规则位），
            # 并附售后规则锚词以稳定召回 R01/R02/R06；query.environment 仍保留给选规模型。
            if query.task == "return" and not retrieval_only:
                parts = [cat_zh, safe_issue]
                if safe_desc and safe_desc not in safe_issue:
                    parts.append(safe_desc)
                parts.append("退货规则 无理由退货适用范围 质量问题与无理由区分 七日无理由")
                retrieval_question = " ".join(part for part in parts if part).strip()
            else:
                retrieval_question = f"{cat_zh} {safe_issue} {safe_env} {safe_desc}"
            retrieve_page_size = 12 if (is_return_task and not retrieval_only) else 5
            chunks = self.client.retrieve(
                dataset_ids=[dataset_id],
                question=retrieval_question,
                page_size=retrieve_page_size,
                top_k=64,
                similarity_threshold=0.3,
                **(
                    {"vector_similarity_weight": vector_weight} if vector_weight is not None else {}
                ),
            )
            retrieval_seconds = time.perf_counter() - retrieval_started
        except Exception as exc:
            self._clear_binding_cache()
            self._clear_selection_cache()
            self._diagnostic(
                {
                    "stage": "binding_metrics"
                    if retrieval_started is None
                    else "retrieval_metrics",
                    "seconds": time.perf_counter()
                    - (retrieval_started if retrieval_started is not None else binding_started),
                    "completed": False,
                    "error_type": type(exc).__name__,
                    "raw_candidate_count": None,
                    "filtered_candidate_count": None,
                }
            )
            exc.add_note("rag_stage=retrieval")
            raise
        raw_window = chunks[:retrieve_page_size]
        evidence = {
            str(item.id): {"content": item.content[:6000], "document": item.document_name}
            for item in raw_window
            if item.content
        }
        # 仅在明确命名的项目非规则文档上过滤；未知来源保留，防止丢失跨规则例外。
        if is_return_task:
            evidence = {
                key: value
                for key, value in evidence.items()
                if "_02_故障条件问答" not in value["document"]
                and "_01_商品事实问答" not in value["document"]
            }
            # 若知识库在线但本轮高分召回全被故障排查/商品档案占满，做一次干净政策锚词补检。
            if not retrieval_only and raw_window and not evidence:
                fallback_question = (
                    f"{cat_zh} 退货规则 无理由退货适用范围 质量问题与无理由区分 七日期间与通知"
                )
                try:
                    fallback_started = time.perf_counter()
                    fallback_chunks = self.client.retrieve(
                        dataset_ids=[dataset_id],
                        question=fallback_question,
                        page_size=10,
                        top_k=64,
                        similarity_threshold=0.3,
                        **(
                            {"vector_similarity_weight": vector_weight}
                            if vector_weight is not None
                            else {}
                        ),
                    )
                    retrieval_seconds += time.perf_counter() - fallback_started
                    for item in fallback_chunks[:10]:
                        if (
                            item.content
                            and "_02_故障条件问答" not in item.document_name
                            and "_01_商品事实问答" not in item.document_name
                        ):
                            evidence[str(item.id)] = {
                                "content": item.content[:6000],
                                "document": item.document_name,
                            }
                except Exception:
                    pass
            if len(evidence) > 5:
                items = list(evidence.items())
                top5 = items[:5]
                if not any("00_售后规则" in item[1]["document"] for item in top5):
                    general = next(
                        (item for item in items[5:] if "00_售后规则" in item[1]["document"]),
                        None,
                    )
                    if general is not None:
                        top5 = [*top5[:4], general]
                evidence = dict(top5)
        self._diagnostic(
            {
                "stage": "retrieved",
                "retrieval_question": retrieval_question,
                "vector_similarity_weight": vector_weight if vector_weight is not None else 0.5,
                "similarity_threshold": 0.3,
                "candidates": [
                    {
                        "id": str(item.id),
                        "document": item.document_name,
                        "similarity": getattr(item, "similarity", None),
                        "content": item.content[:6000],
                    }
                    for item in raw_window[:5]
                    if item.content
                ],
                "filtered_candidate_ids": list(evidence),
            }
        )
        self._diagnostic(
            {
                "stage": "retrieval_metrics",
                "seconds": retrieval_seconds,
                "completed": True,
                "raw_candidate_count": len(chunks),
                "nonempty_candidate_count": sum(bool(item.content) for item in raw_window),
                "filtered_candidate_count": len(evidence),
                "candidate_limit": 5,
                "top_k": 64,
                "similarity_threshold": 0.3,
            }
        )
        if retrieval_only:
            return None  # 空候选也属于检索正常返回，由测评金标判断命中，不运行规则选择。
        experience = None
        remote_evidence = dict(evidence)
        remote_ids = set(remote_evidence)
        target_id = ""
        pre_rev = None
        if quality:
            evidence = self._rank_quality(evidence, chunks, query.category)
            # 若已有部分远端分块在已给方案中，将未提供过的远端分块前置以减少重复推荐。
            if query.attempted_solutions and len(evidence) > 1:
                user_statements = (*query.original_statements, query.issue)
                unattempted = [
                    cid
                    for cid, item in evidence.items()
                    if not is_solution_attempted(
                        item["content"],
                        query.attempted_solutions,
                        user_statements=user_statements,
                    )
                ]
                if 0 < len(unattempted) < len(evidence):
                    attempted_ids = [cid for cid in evidence if cid not in unattempted]
                    evidence = {cid: evidence[cid] for cid in (*unattempted, *attempted_ids)}
            remote_evidence = dict(evidence)
            remote_ids = set(remote_evidence)
            if self.experiences is not None:
                evo_store = getattr(self.experiences, "_evolution", None)
                if evo_store is not None and hasattr(evo_store, "read_revision"):
                    try:
                        pre_rev = evo_store.read_revision()
                    except Exception:
                        pre_rev = None
                try:
                    experience = self.experiences.find_experience(query, candidate_ids=remote_ids)
                except TypeError:
                    experience = self.experiences.find_experience(query)
                experience_skip_reason = None
                experience_mode = None
                if experience is not None:
                    target_id = experience.source.get("target_knowledge_id") or ""
                    if experience.id in remote_evidence:
                        experience_skip_reason = "id_conflict"
                        experience = None
                    elif target_id and target_id not in remote_ids:
                        experience_skip_reason = "target_chunk_missing"
                        experience = None
                    elif self._duplicates_remote_evidence(experience, remote_evidence):
                        experience_skip_reason = "duplicate_remote_evidence"
                        experience = None
                    elif target_id:
                        blocked = self._target_blocks_experience(
                            remote_evidence[target_id]["content"], experience, query
                        )
                        if blocked:
                            experience_skip_reason = blocked
                            experience = None
                        else:
                            experience_mode = "target_linked"
                    else:
                        experience_mode = "independent"
                elif hasattr(self.experiences, "explain_skipped_experience"):
                    explained = self.experiences.explain_skipped_experience(
                        query, candidate_ids=remote_ids
                    )
                    if explained is not None:
                        experience_skip_reason, skipped_target = explained
                        target_id = skipped_target or ""
                if experience is not None:
                    evidence[experience.id] = {
                        "content": experience.answer,
                        "document": "已审核经验",
                    }
                if experience is not None or experience_skip_reason is not None:
                    self._diagnostic(
                        {
                            "stage": "experience_linkage",
                            "experience_id": experience.id if experience is not None else None,
                            "experience_mode": experience_mode,
                            "target_knowledge_id": target_id or None,
                            "skip_reason": experience_skip_reason,
                        }
                    )
        if not evidence:
            self._diagnostic({"stage": "no_candidates"})
            raise ValueError("RAG_NO_CANDIDATES")
        if self.selector is None:
            raise ValueError("RAG_SELECTION_ERROR")
        fast_selector = getattr(self, "fast_selector", None)
        fast_return = (
            not retrieval_only
            and not quality
            and fast_selector is not None
            and _can_use_fast_return_selector(query)
        )
        fast = (quality and fast_selector is not None) or fast_return
        selector = fast_selector if fast else self.selector
        # 编号仅对本次实际候选有效；偏移保留原始换行及段间空白。
        paragraph_spans = {}
        numbered_evidence = {}
        for chunk_id, item in evidence.items():
            source = item["content"]
            spans = [
                (match.start(), match.end())
                for match in re.finditer(
                    r"\S[^\r\n]*(?:(?:\r\n|\r|\n)(?![ \t]*(?:\r\n|\r|\n))[^\r\n]+)*", source
                )
            ]
            paragraph_spans[chunk_id] = spans
            numbered_evidence[chunk_id] = {
                "document": item["document"],
                "paragraphs": [
                    {"id": index, "text": source[start:end]}
                    for index, (start, end) in enumerate(spans, 1)
                ],
            }
        if experience:
            numbered_evidence[experience.id]["reviewed_experience"] = {
                "question": experience.question,
                "applicability": experience.applicability,
                "customer_reply": experience.customer_reply,
            }
            if target_id:
                numbered_evidence[experience.id]["optimizes_chunk_id"] = target_id
        selector_query = query.model_dump(exclude={"search_description"})
        selector_query["issue"] = redact_contact_or_pii(
            selector_query.get("issue", ""), placeholder="[已脱敏]"
        )
        selector_query["environment"] = redact_contact_or_pii(
            selector_query.get("environment", ""), placeholder="[已脱敏]"
        )
        selector_query["original_statements"] = [
            redact_contact_or_pii(stmt, placeholder="[已脱敏]")
            for stmt in selector_query.get("original_statements", [])
        ]
        if selector_query.get("last_displayed_advice"):
            selector_query["last_displayed_advice"] = redact_contact_or_pii(
                selector_query["last_displayed_advice"], placeholder="[已脱敏]"
            )
        else:
            selector_query.pop("last_displayed_advice", None)
        system_prompt_text = load_prompt("rag_selection_prompt")
        human_payload_text = json.dumps(
            {
                "query": selector_query,
                "evidence": numbered_evidence,
            },
            ensure_ascii=False,
        )
        messages = [
            ("system", system_prompt_text),
            ("human", human_payload_text),
        ]
        selection_cache_key = (
            sha256(
                json.dumps(
                    [
                        system_prompt_text,
                        human_payload_text,
                        id(selector),
                        getattr(self, "selection_budget", None),
                        None if fast else getattr(self, "selection_effort", None),
                        "disabled" if fast else "enabled",
                    ],
                    ensure_ascii=False,
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()
            if is_return_task and not getattr(self, "evidence_debug", False)
            else ""
        )
        if selection_cache_key:
            cached_knowledge = self._get_cached_selection(selection_cache_key)
            if cached_knowledge is not None:
                effort = None if fast else getattr(self, "selection_effort", None)
                self._diagnostic(
                    {
                        "stage": "selection_metrics",
                        "seconds": 0.0,
                        "usage": None,
                        "reasoning_effort": effort,
                        "selection_thinking": "disabled" if fast else "enabled",
                        "selector_tier": "fast" if fast else "thinking",
                        "cached": True,
                    }
                )
                return cached_knowledge
        capture = {
            "record_id": f"evidence-{uuid4().hex}.json",
            "created_at_unix": time.time(),
            "phase": "before_call",
            "messages": messages,
            "candidates": evidence,
            "retrieval_search_description": redact_contact_or_pii(
                query.search_description, placeholder="[已脱敏]"
            ),
            "effective_max_tokens": getattr(self, "selection_budget", None),
            "reasoning_effort": None if fast else getattr(self, "selection_effort", None),
            "thinking": "disabled" if fast else "enabled",
            "structured_result": None,
            "raw_content": None,
            "raw_content_truncated": False,
            "parsing_error": None,
            "exception_type": None,
            "partial_response": None,
            "finish_reasons": None,
            "token_usage": None,
            "response_availability": "not_returned",
        }
        self._diagnostic({"stage": "selection_started", "_local_capture": capture})
        selection_started = time.perf_counter()

        def _invoke_and_parse(active_selector):
            try:
                raw_or_parsed = active_selector.invoke(messages)
            except OutputParserException as exc:
                llm_output = getattr(exc, "llm_output", None)
                if isinstance(llm_output, str) and llm_output.strip():
                    capture.update(
                        response_availability="raw_returned_parse_failed",
                        raw_content=llm_output[:16000],
                        raw_content_truncated=len(llm_output) > 16000,
                        phase="model_returned",
                    )
                    recovered = _try_recover_raw_selection(llm_output)
                    if recovered is not None:
                        capture.update(
                            response_availability="raw_and_structured",
                            structured_result=recovered.model_dump(),
                            raw_recovered=True,
                        )
                        return recovered
                raise
            if (
                isinstance(raw_or_parsed, dict)
                and "raw" in raw_or_parsed
                and "parsed" in raw_or_parsed
            ):
                raw = raw_or_parsed["raw"]
                capture.update(
                    response_availability="raw_and_structured"
                    if raw_or_parsed["parsed"] is not None
                    else "raw_returned_parse_failed",
                    token_usage=raw.usage_metadata,
                    finish_reasons=[raw.response_metadata.get("finish_reason")],
                    response_model=raw.response_metadata.get("model_name"),
                    raw_content=raw.content[:16000]
                    if isinstance(raw.content, str)
                    else [
                        {"type": "text", "text": str(block.get("text", ""))[:16000]}
                        for block in raw.content[:16]
                        if isinstance(block, dict) and block.get("type") == "text"
                    ],
                    raw_content_truncated=isinstance(raw.content, str) and len(raw.content) > 16000,
                    structured_result=raw_or_parsed["parsed"].model_dump()
                    if isinstance(raw_or_parsed["parsed"], BaseModel)
                    else raw_or_parsed["parsed"],
                    phase="model_returned",
                )
                # 先落盘已返回的可见正文；不复制additional_kwargs中的隐藏推理。
                self._diagnostic(
                    {"stage": "selection_response_received", "_local_capture": capture}
                )
                if raw_or_parsed.get("parsing_error") is not None:
                    recovered = _try_recover_raw_selection(raw.content)
                    if recovered is not None:
                        capture.update(
                            response_availability="raw_and_structured",
                            structured_result=recovered.model_dump(),
                            raw_recovered=True,
                        )
                        raw_or_parsed = recovered
                    else:
                        if raw.response_metadata.get("finish_reason") == "length":
                            raise ValueError("RAG_SELECTION_TRUNCATED") from raw_or_parsed[
                                "parsing_error"
                            ]
                        raise raw_or_parsed["parsing_error"]
                else:
                    raw_or_parsed = raw_or_parsed["parsed"]
            return RuleSelection.model_validate(raw_or_parsed)

        try:
            try:
                selection = _invoke_and_parse(selector)
            except Exception as first_exc:
                is_truncated = isinstance(first_exc, LengthFinishReasonError) or (
                    isinstance(first_exc, ValueError)
                    and str(first_exc) == "RAG_SELECTION_TRUNCATED"
                )
                is_parse_error = isinstance(first_exc, (OutputParserException, ValidationError))
                first_finish_reason = (
                    (capture.get("finish_reasons") or [None])[0]
                    if isinstance(capture.get("finish_reasons"), list)
                    else None
                )
                if (
                    fast
                    and (is_parse_error or is_truncated)
                    and self.selector is not None
                    and self.selector is not selector
                ):
                    self._diagnostic(
                        {
                            "stage": "selection_fallback",
                            "fallback_reason": "truncation" if is_truncated else "parser_error",
                            "original_tier": "fast",
                            "fallback_tier": "thinking",
                            "original_thinking": "disabled",
                            "fallback_thinking": "enabled",
                            "first_error_type": type(first_exc).__name__,
                            "first_finish_reason": first_finish_reason,
                        }
                    )
                    capture.update(
                        thinking="enabled",
                        reasoning_effort=getattr(self, "selection_effort", None),
                        parser_fallback=True,
                        fallback_tier="thinking",
                        first_error_type=type(first_exc).__name__,
                        first_finish_reason=first_finish_reason,
                        raw_recovered=False,
                        response_availability="not_returned",
                        raw_content=None,
                        raw_content_truncated=False,
                        structured_result=None,
                        finish_reasons=None,
                        token_usage=None,
                    )
                    selection = _invoke_and_parse(self.selector)
                elif (
                    is_truncated
                    and not fast
                    and fast_selector is not None
                    and fast_selector is not selector
                ):
                    self._diagnostic(
                        {
                            "stage": "selection_truncation_fallback",
                            "fallback_reason": "truncation",
                            "original_tier": "thinking",
                            "fallback_tier": "fast",
                            "original_thinking": "enabled",
                            "fallback_thinking": "disabled",
                            "first_error_type": type(first_exc).__name__,
                            "first_finish_reason": first_finish_reason,
                        }
                    )
                    capture.update(
                        thinking="disabled",
                        reasoning_effort=None,
                        truncation_fallback=True,
                        fallback_tier="fast",
                        first_error_type=type(first_exc).__name__,
                        first_finish_reason=first_finish_reason,
                        raw_recovered=False,
                        response_availability="not_returned",
                        raw_content=None,
                        raw_content_truncated=False,
                        structured_result=None,
                        finish_reasons=None,
                        token_usage=None,
                    )
                    selection = _invoke_and_parse(fast_selector)
                else:
                    raise
        except Exception as exc:
            if isinstance(exc, (OutputParserException, ValidationError)):
                causes = []
                cause = exc
                categories = []
                validation_errors = None
                for _ in range(6):
                    if cause is None:
                        break
                    causes.append(type(cause).__name__)
                    if isinstance(cause, json.JSONDecodeError):
                        categories.append("json_format")
                    if isinstance(cause, ValidationError):
                        validation_errors = cause.errors(
                            include_url=False, include_context=False, include_input=False
                        )
                        for error in validation_errors:
                            kind = error["type"]
                            categories.append(
                                "enum_value"
                                if kind in {"literal_error", "enum"}
                                else "missing_field"
                                if kind == "missing"
                                else "field_type"
                                if kind.endswith("_type")
                                else "field_validation"
                            )
                    cause = cause.__cause__
                parser_input = getattr(exc, "llm_output", None)
                raw_text = (
                    _extract_raw_text_content(capture.get("raw_content")).strip()
                    if capture.get("raw_content") is not None
                    else ""
                )
                if not raw_text and not (isinstance(parser_input, str) and parser_input.strip()):
                    categories.append("empty_content")
                capture["parsing_error"] = {
                    "type": type(exc).__name__,
                    "detail": str(exc)[:16000],
                    "cause_types": causes,
                    "categories": list(dict.fromkeys(categories)) or ["unclassified_parser_error"],
                    "validation_errors": validation_errors,
                    "parser_input": parser_input[:16000] if isinstance(parser_input, str) else None,
                }
            capture.update(
                phase="exception",
                exception_type=type(exc).__name__,
                error_code="RAG_SELECTION_TRUNCATED"
                if isinstance(exc, LengthFinishReasonError)
                or (isinstance(exc, ValueError) and str(exc) == "RAG_SELECTION_TRUNCATED")
                else "RAG_SELECTION_TIMEOUT"
                if isinstance(exc, APITimeoutError)
                else "RAG_SELECTION_AUTH_ERROR"
                if isinstance(exc, (AuthenticationError, PermissionDeniedError))
                else "RAG_SELECTION_ERROR",
            )
            capture["selection_seconds"] = time.perf_counter() - selection_started
            # 官方异常保留completion；仅提取可见响应，不记录reasoning字段。
            completion = getattr(exc, "completion", None)
            if completion is not None:
                capture["response_availability"] = "available_from_exception"
                capture["partial_response"] = [
                    {
                        "index": choice.index,
                        "content": choice.message.content[:16000]
                        if choice.message.content
                        else None,
                    }
                    for choice in completion.choices
                ]
                capture["finish_reasons"] = [choice.finish_reason for choice in completion.choices]
                capture["token_usage"] = completion.usage.model_dump() if completion.usage else None
                capture["partial_response_truncated"] = any(
                    len(choice.message.content or "") > 16000 for choice in completion.choices
                )
            else:
                if capture["response_availability"] not in {
                    "raw_and_structured",
                    "raw_returned_parse_failed",
                }:
                    capture["response_availability"] = "unavailable_from_exception"
            self._diagnostic({"stage": "selection_exception", "_local_capture": capture})
            self._selection_metrics(capture, error_code=capture["error_code"])
            self._clear_selection_cache()
            exc.add_note("rag_stage=selection")
            raise
        capture.update(
            phase="returned",
            structured_result=selection.model_dump(),
            response_availability="raw_and_structured"
            if capture["response_availability"] == "raw_and_structured"
            else "structured_only_raw_unavailable",
        )
        capture["selection_seconds"] = time.perf_counter() - selection_started
        self._diagnostic({"stage": "selection_returned", "_local_capture": capture})
        self._selection_metrics(capture)
        chosen = evidence.get(selection.chunk_id)
        selected_experience = bool(experience and selection.chunk_id == experience.id)
        selection_source = (
            ("evolved_target_optimization" if target_id else "evolved_new_solution")
            if selected_experience
            else ("ragflow_chunk" if chosen is not None else None)
        )
        self._diagnostic(
            {
                "stage": "selected",
                "selection": selection.model_dump(),
                "selection_source": selection_source,
                "proposal_id": experience.id if selected_experience else None,
                "target_knowledge_id": target_id if selected_experience and target_id else None,
            }
        )
        forbidden_markers = tuple(
            dict.fromkeys(
                marker
                for item_id, item in evidence.items()
                for marker in (item_id, item.get("document", ""))
                if marker
            )
        )
        has_last_displayed = bool(quality and (query.last_displayed_advice or "").strip())
        selector_feedback = (
            selection.last_advice_feedback
            if has_last_displayed
            and selection.last_advice_feedback
            in {"not_reported", "partially_tried", "all_tried_failed", "not_tried"}
            else None
        )
        selector_unconfirmed = (
            _sanitize_selector_unconfirmed_steps(
                selection.unconfirmed_steps, forbidden_markers=forbidden_markers
            )
            if selector_feedback in {"not_reported", "partially_tried", "not_tried"}
            else ()
        )
        quality_missing_without_chunk = (
            quality
            and selection.decision == "missing_information"
            and not selection.chunk_id
            and selection.paragraph_start == 0
            and selection.paragraph_end == 0
        )
        if (
            not selection.applicable
            or selection.handling == "human"
            or selection.decision in {"not_applicable", "conflict", "unreliable"}
            or quality_missing_without_chunk
        ):
            self._diagnostic({"stage": "no_applicable_rule"})
            err = ValueError("RAG_NO_APPLICABLE_RULE")
            err.rag_decision = selection.decision
            if selector_feedback is not None:
                err.rag_last_advice_feedback = selector_feedback
            if selector_unconfirmed:
                err.rag_unconfirmed_steps = selector_unconfirmed
            if (
                quality
                and selection.decision in {"not_applicable", "missing_information"}
                and not has_last_displayed
            ):
                candidate_q = selection.clarifying_question or (
                    selection.missing_information[0]
                    if selection.decision == "missing_information"
                    and selection.missing_information
                    else ""
                )
                candidate_slot = selection.clarifying_slot or (
                    _infer_slot_from_question(candidate_q) if candidate_q else None
                )
                sanitized_q = _sanitize_selector_clarifying_question(
                    candidate_q,
                    candidate_slot,
                    forbidden_markers=forbidden_markers,
                )
                if sanitized_q is not None:
                    err.rag_clarifying_slot, err.rag_clarifying_question = sanitized_q
            raise err
        failure_reasons = []
        spans = paragraph_spans.get(selection.chunk_id, [])
        start, end = selection.paragraph_start, selection.paragraph_end
        valid_range = 1 <= start <= end <= len(spans)
        excerpt = (
            chosen["content"][spans[start - 1][0] : spans[end - 1][1]]
            if chosen and valid_range
            else ""
        )
        if chosen is not None and not valid_range:
            failure_reasons.append("INVALID_PARAGRAPH_RANGE")
        capture.update(
            paragraph_start=start,
            paragraph_end=end,
            extracted_excerpt=excerpt,
            paragraph_spans=spans,
        )
        normalized_excerpt = excerpt.replace("\r\n", "\n").replace("\r", "\n")
        normalized_source = (
            chosen["content"].replace("\r\n", "\n").replace("\r", "\n") if chosen else ""
        )
        raw_match = bool(chosen and excerpt.strip() and excerpt in chosen["content"])
        normalized_match = bool(
            chosen and excerpt.strip() and normalized_excerpt in normalized_source
        )
        capture.update(
            raw_excerpt_match=raw_match,
            normalized_excerpt_match=normalized_match,
            evidence_normalization="CRLF/CR_to_LF_only",
        )
        self._diagnostic(
            {
                "stage": "evidence_checked",
                "chunk_id": selection.chunk_id,
                "paragraph_start": start,
                "paragraph_end": end,
                "extracted_excerpt": excerpt,
                "raw_excerpt_match": raw_match,
                "normalized_excerpt_match": normalized_match,
                "normalization": "CRLF/CR_to_LF_only",
                "_local_capture": capture,
            }
        )
        if chosen is None:
            failure_reasons.append("UNKNOWN_CHUNK")
        sanitized_policy_excerpt = (
            sanitize_policy_text(excerpt) if query.task == "return_policy" and excerpt else ""
        )
        if chosen is not None and valid_range and not excerpt.strip():
            failure_reasons.append("EMPTY_EXCERPT")
        elif chosen is not None and valid_range and not normalized_match:
            failure_reasons.append("EXCERPT_NOT_IN_SOURCE")
        elif (
            query.task == "return_policy"
            and chosen is not None
            and valid_range
            and not sanitized_policy_excerpt
        ):
            failure_reasons.append("EMPTY_POLICY_CONTENT")
        if len(excerpt) > 2500:
            failure_reasons.append("EXCERPT_TOO_LONG")
        if selection.handling == "clarify" and not selection.missing_information:
            failure_reasons.append("MISSING_CLARIFICATION_FIELDS")
        if selection.decision == "missing_information" and selection.handling != "clarify":
            failure_reasons.append("INCONSISTENT_DECISION")
        if selection.missing_information and selection.handling == "return_eligible":
            failure_reasons.append("INCONSISTENT_DECISION")
        if selected_experience:
            if hasattr(self.experiences, "verify_experience"):
                still_valid = self.experiences.verify_experience(
                    experience,
                    query,
                    candidate_ids=remote_ids,
                    snapshot_rev=pre_rev,
                )
            else:
                try:
                    still_valid = (
                        self.experiences.find_experience(query, candidate_ids=remote_ids)
                        == experience
                    )
                except TypeError:
                    still_valid = self.experiences.find_experience(query) == experience
            if (
                selection.handling not in {"basic_troubleshooting", "clarify"}
                or start != 1
                or end != len(spans)
                or (selection.handling == "basic_troubleshooting" and selection.missing_information)
                or not still_valid
            ):
                failure_reasons.append("INVALID_OR_STALE_EXPERIENCE")
        if failure_reasons:
            capture.update(
                phase="evidence_rejected",
                error_code="RAG_EVIDENCE_INVALID",
                failure_reasons=failure_reasons,
                candidate_text=str(chosen["content"]) if chosen else "",
                text_truncated=len(excerpt) > 16000,
                diff="\n".join(
                    unified_diff(
                        (str(chosen["content"]) if chosen else "").splitlines(),
                        excerpt[:16000].splitlines(),
                        fromfile="candidate",
                        tofile="extracted_excerpt",
                        lineterm="",
                    )
                )[:64000],
            )
            self._diagnostic(
                {
                    "stage": "selection_rejected",
                    "error_code": "RAG_EVIDENCE_INVALID",
                    "failure_reasons": failure_reasons,
                    "_local_capture": capture,
                    "chunk_id": selection.chunk_id[:200],
                    "document": str(chosen["document"])[:200] if chosen else None,
                    "excerpt_length": len(excerpt),
                    "excerpt_limit": 2500,
                    "applicable": selection.applicable,
                    "known_chunk": chosen is not None,
                    "handling": selection.handling,
                    "excerpt_valid": bool(
                        chosen and excerpt.strip() and normalized_match and len(excerpt) <= 2500
                    ),
                }
            )
            raise ValueError("RAG_EVIDENCE_INVALID")
        reply = selection.customer_reply.strip()
        if query.task == "return_policy":
            if reply and not has_internal_policy_markers(
                reply, extra_markers=(selection.chunk_id, chosen["document"])
            ):
                reply = sanitize_policy_text(reply) or sanitized_policy_excerpt
            else:
                reply = sanitized_policy_excerpt
        if query.task == "quality" and selection.handling == "basic_troubleshooting":
            # 短话术已由管理员审核，避免二次改写引入额外操作或漏掉风险警告；
            # 仅对内置双分支默认话术在已知单侧时只给声道平衡一步，不改写管理员定制文案。
            if selected_experience and 0 < len(experience.customer_reply.strip()) <= 90:
                reply = adapt_experience_reply(experience, query)
            if (
                not reply
                or has_internal_policy_markers(
                    reply, extra_markers=(selection.chunk_id, chosen["document"])
                )
                or any(
                    marker in reply
                    for marker in (
                        selection.chunk_id,
                        chosen["document"],
                        *_INTERNAL_REPLY_MARKERS,
                    )
                    if marker
                )
            ):
                capture.update(phase="reply_rejected", error_code="RAG_REPLY_INVALID")
                self._diagnostic(
                    {
                        "stage": "reply_rejected",
                        "error_code": "RAG_REPLY_INVALID",
                        "failure_reasons": ["MISSING_OR_INTERNAL_CUSTOMER_REPLY"],
                        "chunk_id": selection.chunk_id,
                        "document": chosen["document"],
                        "_local_capture": capture,
                    }
                )
                raise ValueError("RAG_REPLY_INVALID")
            user_ctx = " ".join([query.issue, query.environment, *query.original_statements])
            if (
                not selected_experience
                and not query.issue.startswith("退货规则与适用条件")
                and detect_assumed_unstated_os(reply, user_ctx) is not None
            ):
                os_question = (
                    "你当前连接的是什么系统或设备"
                    "（比如 Windows、macOS、iOS 还是 Android）？"
                )
                self._diagnostic(
                    {
                        "stage": "reply_downgraded_to_clarify",
                        "chunk_id": selection.chunk_id,
                        "document": chosen["document"],
                        "handling": "clarify",
                        "failure_reasons": ["UNSTATED_OS_ASSUMPTION"],
                    }
                )
                return SupportKnowledge(
                    id=selection.chunk_id,
                    category=query.category,
                    question=query.issue,
                    answer=excerpt,
                    customer_reply="",
                    applicability="仅适用所引原文明确列出的条件；未知条件需核实",
                    source={
                        "reference_text": f"RAGFlow / {chosen['document']} / {selection.chunk_id}",
                        "handling": "clarify",
                        "selection_source": "ragflow_chunk",
                        "chunk_id": selection.chunk_id,
                        "document": chosen["document"],
                    },
                    data_origin="ragflow_retrieval",
                    missing_information=[os_question],
                )
            self._diagnostic(
                {
                    "stage": "reply_prepared",
                    "chunk_id": selection.chunk_id,
                    "document": chosen["document"],
                    "selection_source": selection_source,
                    "proposal_id": experience.id if selected_experience else None,
                    "target_knowledge_id": target_id if selected_experience and target_id else None,
                }
            )
        if selected_experience:
            exp_source = {
                **experience.source,
                "handling": selection.handling,
                "selection_source": selection_source,
            }
            if target_id and target_id in remote_evidence:
                target_doc = remote_evidence[target_id]["document"]
                exp_source["target_document"] = target_doc
                exp_source["reference_text"] = (
                    f"RAGFlow / {target_doc} / {target_id} -> evolved_experience / {experience.id}"
                )
            else:
                exp_source.setdefault(
                    "reference_text",
                    f"evolved_experience / {experience.id} / "
                    f"{experience.source.get('version', 'v1')}",
                )
            return experience.model_copy(
                update={
                    "customer_reply": reply
                    if selection.handling == "basic_troubleshooting"
                    else "",
                    "source": exp_source,
                    "missing_information": selection.missing_information,
                    "selection_feedback": selector_feedback,
                    "selection_unconfirmed_steps": list(selector_unconfirmed),
                }
            )
        knowledge = SupportKnowledge(
            id=selection.chunk_id,
            category=query.category,
            question=query.issue,
            answer=excerpt,
            customer_reply=(
                reply if query.task == "return_policy" else selection.customer_reply.strip()
            ),
            applicability="仅适用所引原文明确列出的条件；未知条件需核实",
            source={
                "reference_text": f"RAGFlow / {chosen['document']} / {selection.chunk_id}",
                "handling": selection.handling,
                "selection_source": "ragflow_chunk",
                "chunk_id": selection.chunk_id,
                "document": chosen["document"],
            },
            data_origin="ragflow_retrieval",
            missing_information=selection.missing_information,
            selection_feedback=selector_feedback,
            selection_unconfirmed_steps=list(selector_unconfirmed),
        )
        if selection_cache_key:
            self._put_cached_selection(selection_cache_key, knowledge)
        return knowledge

    def _selection_metrics(self, capture, **extra):
        """规则选择耗时/用量摘要；异常路径额外附error_code及降级/恢复诊断。"""
        finish_reasons = capture.get("finish_reasons")
        metrics = {
            "stage": "selection_metrics",
            "seconds": capture["selection_seconds"],
            "usage": capture["token_usage"],
            "reasoning_effort": capture["reasoning_effort"],
            "selection_thinking": capture["thinking"],
            "selector_tier": "fast" if capture["thinking"] == "disabled" else "thinking",
            "finish_reason": finish_reasons[0]
            if isinstance(finish_reasons, list) and finish_reasons
            else None,
            "raw_recovered": bool(capture.get("raw_recovered")),
            "fallback_used": bool(
                capture.get("parser_fallback") or capture.get("truncation_fallback")
            ),
            **extra,
        }
        if capture.get("first_error_type"):
            metrics["first_error_type"] = capture["first_error_type"]
            metrics["fallback_outcome"] = "failed" if extra.get("error_code") else "succeeded"
        self._diagnostic(metrics)

    def _diagnostic(self, data):
        """发出官方自定义事件；独立非Runnable调用无回调上下文时保持原行为。"""
        capture = data.pop("_local_capture", None)
        if capture is not None:
            data.update(debug_status="disabled", debug_record=None)
            if getattr(self, "evidence_debug", False):
                debug_dir = PROJECT_ROOT / "evals" / "debug" / "rag_evidence"
                try:
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    target = debug_dir / capture["record_id"]
                    if not target.exists() and len(list(debug_dir.glob("evidence-*.json"))) >= 20:
                        data["debug_status"] = "limit_reached"
                    else:
                        body = redact_json_text(
                            json.dumps(capture, ensure_ascii=False, indent=2),
                            getattr(self, "debug_secrets", []),
                        )
                        with target.open("w", encoding="utf-8") as file:
                            file.write(body)
                        data.update(debug_status="saved", debug_record=capture["record_id"])
                except (OSError, ValueError):
                    data["debug_status"] = "write_failed"
        try:
            dispatch_custom_event("rag_diagnostic", data)
        except RuntimeError:
            pass
        # 官方custom流用于终端调试；只发送拒绝摘要，不包含摘录、用户输入或推理。
        if data.get("stage") in {
            "selection_started",
            "selection_returned",
            "selection_exception",
            "selection_rejected",
        }:
            try:
                get_stream_writer()({"rag_diagnostic": data})
            except (RuntimeError, KeyError):
                pass
