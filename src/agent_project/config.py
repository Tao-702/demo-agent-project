from dataclasses import dataclass, field
from os import environ

from dotenv import dotenv_values
from pydantic import AnyHttpUrl, TypeAdapter, ValidationError

DEFAULT_BASE_URL = "https://api.openai.com/v1"


class ConfigurationError(ValueError):
    pass


@dataclass(frozen=True)
class LLMSettings:
    api_key: str = field(repr=False)
    base_url: str
    model: str
    timeout: float


def load_settings() -> LLMSettings:
    file_values = dotenv_values(".env", interpolate=False)

    def value(name: str) -> str:
        return (environ.get(name, file_values.get(name)) or "").strip()

    api_key = value("LLM_API_KEY")
    if not api_key:
        raise ConfigurationError("缺少 LLM_API_KEY，请配置模型 API Key。")
    model = value("LLM_MODEL")
    if not model:
        raise ConfigurationError("缺少 LLM_MODEL，请配置支持 Tool Calling 的模型。")

    base_url = value("LLM_BASE_URL") or DEFAULT_BASE_URL
    try:
        url = TypeAdapter(AnyHttpUrl).validate_python(base_url)
    except ValidationError:
        raise ConfigurationError("LLM_BASE_URL 必须是有效的 HTTP 或 HTTPS API 地址。") from None
    if any(part is not None for part in (url.username, url.password, url.query, url.fragment)):
        raise ConfigurationError("LLM_BASE_URL 不能包含凭据、查询参数或片段。")

    try:
        timeout = float(value("LLM_TIMEOUT_SECONDS") or "30")
    except ValueError:
        raise ConfigurationError("LLM_TIMEOUT_SECONDS 必须是大于 0 且不超过 120 的数字。") from None
    if not 0 < timeout <= 120:
        raise ConfigurationError("LLM_TIMEOUT_SECONDS 必须是大于 0 且不超过 120 的数字。")
    return LLMSettings(api_key=api_key, base_url=str(url), model=model, timeout=timeout)
