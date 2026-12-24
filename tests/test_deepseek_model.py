import pytest
from langchain_deepseek import ChatDeepSeek
from pydantic import SecretStr, ValidationError

from orderagent.models import create_deepseek_model
from orderagent.settings import ConfigurationError, Settings


def test_configuration_aliases_and_environment_precedence(tmp_path, monkeypatch):
    for name in ("DEEP_BASE_URL", "DEEP_API_KEY", "DEEP-SEEK", "DEEP_MODEL", "ORDERAGENT_ENV_FILE"):
        monkeypatch.delenv(name, raising=False)
    env = tmp_path / ".env"
    env.write_text('DEEP_API_KEY="file-secret"\nDEEP-SEEK=custom-model\n', encoding="utf-8")
    settings = Settings.load(env)
    assert settings.model_name == "custom-model"
    assert settings.api_key.get_secret_value() == "file-secret"
    assert "file-secret" not in repr(settings)
    monkeypatch.setenv("DEEP_MODEL", "environment-model")
    assert Settings.load(env).model_name == "environment-model"


def test_env_file_override_none_ignores_project_dotenv(tmp_path, monkeypatch):
    for name in (
        "DEEP_BASE_URL",
        "DEEP_API_KEY",
        "DEEP-SEEK",
        "DEEP_MODEL",
        "RAGFLOW_API_URL",
        "RAGFLOW_API_KEY",
        "LANGFUSE_ENABLED",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ORDERAGENT_ENV_FILE", "none")
    monkeypatch.setenv("DEEP_BASE_URL", "http://127.0.0.1:9000/v1")
    monkeypatch.setenv("DEEP_API_KEY", "gw-orderagent-demo")
    monkeypatch.setenv("DEEP_MODEL", "deepseek-v4-flash")
    settings = Settings.load()
    assert settings.base_url == "http://127.0.0.1:9000/v1"
    assert settings.api_key.get_secret_value() == "gw-orderagent-demo"
    assert settings.model_name == "deepseek-v4-flash"
    assert settings.ragflow_api_url == ""
    assert settings.langfuse_enabled is False

    custom_env = tmp_path / "custom.env"
    custom_env.write_text("DEEP_MODEL=custom-from-override\n", encoding="utf-8")
    monkeypatch.delenv("DEEP_MODEL", raising=False)
    monkeypatch.setenv("ORDERAGENT_ENV_FILE", str(custom_env))
    assert Settings.load().model_name == "custom-from-override"


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://api.deepseek.com", "https://api.deepseek.com"),
        ("https://api.deepseek.com/v1/", "https://api.deepseek.com/v1"),
        ("https://api.deepseek.com/v1/chat/completions", "https://api.deepseek.com/v1"),
        ("http://127.0.0.1:9000/v1", "http://127.0.0.1:9000/v1"),
        ("http://127.0.0.1:9000/v1/", "http://127.0.0.1:9000/v1"),
        ("http://127.0.0.1:9000/v1/chat/completions", "http://127.0.0.1:9000/v1"),
        ("http://localhost:9000/v1", "http://localhost:9000/v1"),
        ("http://LOCALHOST:9000/v1", "http://LOCALHOST:9000/v1"),
        ("http://[::1]:9000/v1", "http://[::1]:9000/v1"),
        ("http://host.docker.internal:9000/v1", "http://host.docker.internal:9000/v1"),
        ("http://llmgateway:9000/v1", "http://llmgateway:9000/v1"),
        ("http://LLMGATEWAY:9000/v1/", "http://LLMGATEWAY:9000/v1"),
    ],
)
def test_api_base_url_normalization(url, expected):
    assert Settings(base_url=url).api_base_url == expected


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://api.deepseek.com",
        "http://api.deepseek.com/v1",
        "http://example.com/v1",
        "http://llmgateway.evil.com/v1",
        "http://127.0.0.1.evil.com/v1",
        "http://user:pass@127.0.0.1:9000/v1",
        "https://user:pass@api.deepseek.com/v1",
        "http://127.0.0.1@evil.com/v1",
        "http://127.0.0.1:9000/v1?key=secret",
        "https://api.deepseek.com/v1?key=secret",
        "http://llmgateway:9000/v1#frag",
        "https://api.deepseek.com/v1#frag",
        "ftp://localhost:9000/v1",
        "http://127.0.0.1:99999/v1",
        "http:///v1",
        "",
    ],
)
def test_validate_base_url_rejects_non_local_http_and_unsafe_urls(bad_url, tmp_path, monkeypatch):
    with pytest.raises(ValidationError):
        Settings(base_url=bad_url)
    monkeypatch.setenv("DEEP_BASE_URL", bad_url)
    env = tmp_path / ".env"
    env.write_text("", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        Settings.load(env)


def test_missing_key_fails_before_client_creation():
    with pytest.raises(ConfigurationError):
        create_deepseek_model(Settings())


def test_model_factory_uses_chat_deepseek_without_network():
    model = create_deepseek_model(Settings(api_key=SecretStr("fake-test-key")))
    assert isinstance(model, ChatDeepSeek)
    assert model.model_name == "deepseek-chat"
    assert model.api_base == "https://api.deepseek.com"
    assert model.request_timeout == 30
    assert model.max_retries == 1
    assert model.use_responses_api is False


@pytest.mark.parametrize(
    "gateway_url",
    [
        "http://127.0.0.1:9000/v1",
        "http://llmgateway:9000/v1",
    ],
)
def test_model_factory_supports_local_and_docker_http_gateway(gateway_url):
    settings = Settings(
        base_url=gateway_url,
        api_key=SecretStr("gw-orderagent-demo"),
        model_name="deepseek-v4-flash",
    )
    model = create_deepseek_model(settings)
    assert isinstance(model, ChatDeepSeek)
    assert model.model_name == "deepseek-v4-flash"
    assert model.api_base == gateway_url
    assert model.use_responses_api is False
