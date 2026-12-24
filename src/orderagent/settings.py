import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# 允许以明文 HTTP 直连的本机及 Docker 内网网关主机（其余公网主机仍严格要求 HTTPS）。
LOCAL_HTTP_GATEWAY_HOSTS = frozenset(
    {"127.0.0.1", "localhost", "::1", "host.docker.internal", "llmgateway"}
)


class ConfigurationError(ValueError):
    """可展示给用户的配置异常，消息不包含环境变量值或敏感凭据。"""


class Settings(BaseModel):
    """集中保存模型、数据路径和运行限制，实例创建后配置不可变。"""

    model_config = ConfigDict(frozen=True)

    base_url: str = "https://api.deepseek.com"
    api_key: SecretStr = SecretStr("")
    model_name: str = "deepseek-chat"
    orders_path: Path = PROJECT_ROOT / "data" / "orders.json"
    products_path: Path = PROJECT_ROOT / "data" / "products.json"
    support_path: Path = PROJECT_ROOT / "data" / "support_knowledge.json"
    after_sales_db_path: Path = PROJECT_ROOT / "runtime" / "after_sales.sqlite3"
    evolution_db_path: Path | None = None
    memory_retention_days: int = Field(default=180, ge=1, le=3650)
    evolution_min_users: int = Field(default=2, ge=1, le=100)
    evolution_interval_seconds: int = Field(default=300, ge=0, le=86400)
    ragflow_experience_rerank: bool = True
    ragflow_api_url: str = ""
    ragflow_api_key: SecretStr = SecretStr("")
    ragflow_timeout_seconds: float = Field(default=60, gt=0, le=120)
    ragflow_binding_cache_ttl_seconds: float = Field(default=30, ge=0, le=300)
    support_deterministic_routing: bool = True
    ragflow_selection_max_tokens: int = Field(default=4096, ge=1024, le=16384)
    ragflow_quality_thinking: bool = False
    ragflow_selection_reasoning_effort: Literal["low", "high", "max"] = "low"
    ragflow_evidence_debug: bool = False
    # 测评可隔离覆盖；不从.env加载，日常入口默认0.5。
    ragflow_vector_weight: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False)
    ragflow_dataset_name: str = "售后规则知识库"
    ragflow_assistant_name: str = "售后助手"
    mock_handoff_scenario: Literal["success", "error"] = "success"
    mock_return_scenario: Literal["unknown", "eligible", "ineligible", "error"] = "unknown"
    return_self_service_entry: str = Field(
        default="示例入口：我的订单 → 订单详情 → 退货/退款；实际按钮以所用平台为准。",
        min_length=1,
        max_length=1000,
    )
    timeout_seconds: float = Field(default=30, gt=0, le=120)
    max_model_calls: int = Field(default=6, ge=1, le=20)
    max_tool_calls: int = Field(default=8, ge=1, le=30)
    qiwen_api_key: SecretStr = SecretStr("")
    qiwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    qianwen: str = "qwen3.8-flash"
    langfuse_enabled: bool = False
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_public_key: SecretStr = SecretStr("")
    langfuse_base_url: str = "https://cloud.langfuse.com"
    langfuse_content_enabled: bool = False
    langfuse_plan: Literal["unknown", "hobby", "core", "pro", "enterprise"] = "unknown"

    def resolved_evolution_db_path(self) -> Path:
        """经验演化库路径；未显式配置时跟随售后台账目录，确保测试自动隔离。"""
        if self.evolution_db_path is not None:
            return self.evolution_db_path
        return self.after_sales_db_path.parent / "evolution" / "experience.sqlite3"

    def secret_values(self) -> list[str]:
        """返回需在日志/诊断中脱敏的全部密钥明文（可能为空字符串）。"""
        return [
            self.api_key.get_secret_value(),
            self.ragflow_api_key.get_secret_value(),
            self.qiwen_api_key.get_secret_value(),
            self.langfuse_secret_key.get_secret_value(),
            self.langfuse_public_key.get_secret_value(),
        ]

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        """校验无凭据的 HTTPS 地址，或本机/容器内网网关明文 HTTP 地址，并去除末尾斜杠。"""
        parsed = urlsplit(value)
        hostname = (parsed.hostname or "").lower()
        if not hostname or parsed.username or parsed.password:
            raise ValueError(
                "DEEP_BASE_URL 必须是不含凭据的 HTTPS 地址（或本机/容器网关 HTTP 地址）。"
            )
        # 触发端口合法性校验（非法或越界端口直接抛 ValueError）。
        _ = parsed.port
        if parsed.scheme == "https":
            pass
        elif parsed.scheme == "http" and hostname in LOCAL_HTTP_GATEWAY_HOSTS:
            pass
        else:
            raise ValueError(
                "DEEP_BASE_URL 仅允许公网 HTTPS，或本机/容器网关明文 HTTP"
                "（127.0.0.1 / localhost / ::1 / host.docker.internal / llmgateway）。"
            )
        if parsed.query or parsed.fragment:
            raise ValueError("DEEP_BASE_URL 不应包含查询参数或片段。")
        return value.rstrip("/")

    @field_validator("ragflow_api_url")
    @classmethod
    def validate_ragflow_url(cls, value: str) -> str:
        """兼容已有HTTP服务器，拒绝URL内凭据、查询串和片段。"""
        if not value:
            return value
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("RAGFlow地址不合法")
        return value.rstrip("/")

    @property
    def api_base_url(self) -> str:
        """将可能含chat/completions的配置地址规范为SDK所需的服务基础地址。"""
        parsed = urlsplit(self.base_url)
        path = parsed.path.rstrip("/")
        if path.endswith("/chat/completions"):
            path = path.removesuffix("/chat/completions")
        return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))

    @classmethod
    def load(cls, env_file: Path | None = None) -> "Settings":
        """读取.env和系统环境变量，解析路径并校验配置，系统环境变量优先。"""
        # 只读取配置，不将.env内容写入进程环境变量。
        # 支持 ORDERAGENT_ENV_FILE=none（或指定路径）在本地联调/冒烟时隔离根目录 .env。
        if env_file is not None:
            file_values = dotenv_values(env_file, encoding="utf-8-sig")
        else:
            override_env = os.environ.get("ORDERAGENT_ENV_FILE")
            if override_env is not None:
                cleaned = override_env.strip()
                file_values = (
                    {}
                    if cleaned.lower() in {"", "none"}
                    else dotenv_values(Path(cleaned), encoding="utf-8-sig")
                )
            else:
                file_values = dotenv_values(PROJECT_ROOT / ".env", encoding="utf-8-sig")

        def value(name: str, default: str = "") -> str:
            """按系统环境、.env、默认值的优先级读取指定配置项。"""
            return os.environ.get(name, file_values.get(name) or default)

        try:
            return cls(
                base_url=value("DEEP_BASE_URL", "https://api.deepseek.com"),
                api_key=SecretStr(value("DEEP_API_KEY")),
                model_name=value("DEEP_MODEL") or value("DEEP-SEEK", "deepseek-chat"),
                orders_path=Path(value("ORDER_DATA_PATH", str(cls().orders_path))).resolve(),
                products_path=Path(value("PRODUCT_DATA_PATH", str(cls().products_path))).resolve(),
                support_path=Path(value("SUPPORT_DATA_PATH", str(cls().support_path))).resolve(),
                after_sales_db_path=Path(
                    value("AFTER_SALES_DB_PATH", str(cls().after_sales_db_path))
                ).resolve(),
                memory_retention_days=value("MEMORY_RETENTION_DAYS", "180"),
                evolution_min_users=value("EVOLUTION_MIN_USERS", "2"),
                evolution_interval_seconds=value("EVOLUTION_INTERVAL_SECONDS", "300"),
                evolution_db_path=Path(value("EVOLUTION_DB_PATH")).resolve()
                if value("EVOLUTION_DB_PATH")
                else None,
                ragflow_experience_rerank=value("RAGFLOW_EXPERIENCE_RERANK", "true"),
                ragflow_api_url=value("RAGFLOW_API_URL"),
                ragflow_api_key=SecretStr(value("RAGFLOW_API_KEY")),
                ragflow_timeout_seconds=value("RAGFLOW_TIMEOUT_SECONDS", "60"),
                ragflow_binding_cache_ttl_seconds=value("RAGFLOW_BINDING_CACHE_TTL_SECONDS", "30"),
                support_deterministic_routing=value("SUPPORT_DETERMINISTIC_ROUTING", "true"),
                ragflow_selection_max_tokens=value("RAGFLOW_SELECTION_MAX_TOKENS", "4096"),
                ragflow_quality_thinking=value("RAGFLOW_QUALITY_THINKING", "false"),
                ragflow_selection_reasoning_effort=value(
                    "RAGFLOW_SELECTION_REASONING_EFFORT", "low"
                ),
                ragflow_evidence_debug=value("RAGFLOW_EVIDENCE_DEBUG", "false"),
                ragflow_dataset_name=value("RAGFLOW_DATASET_NAME", "售后规则知识库"),
                ragflow_assistant_name=value("RAGFLOW_ASSISTANT_NAME", "售后助手"),
                mock_handoff_scenario=value("MOCK_HANDOFF_SCENARIO", "success"),
                mock_return_scenario=value("MOCK_RETURN_SCENARIO", "unknown"),
                return_self_service_entry=value(
                    "RETURN_SELF_SERVICE_ENTRY", cls().return_self_service_entry
                ),
                qiwen_api_key=SecretStr(value("QIWEN_API_KEY")),
                qiwen_base_url=value(
                    "QIWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
                ),
                qianwen=value("QIANWEN", "qwen3.8-flash"),
                langfuse_enabled=value("LANGFUSE_ENABLED", "false"),
                langfuse_secret_key=SecretStr(value("LANGFUSE_SECRET_KEY")),
                langfuse_public_key=SecretStr(value("LANGFUSE_PUBLIC_KEY")),
                langfuse_base_url=value("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"),
                langfuse_content_enabled=value("LANGFUSE_CONTENT_ENABLED", "false"),
                langfuse_plan=value("LANGFUSE_PLAN", "unknown"),
            )
        except ValueError:
            raise ConfigurationError(
                "配置格式不合法，请检查API地址、数据路径、输出预算和模拟交接场景。"
            ) from None

    def require_api_key(self) -> None:
        """在创建模型客户端前检查密钥是否为空，缺失时抛出脱敏配置异常。"""
        if not self.api_key.get_secret_value().strip():
            raise ConfigurationError("缺少 DEEP_API_KEY，请在项目 .env 或环境变量中配置。")
