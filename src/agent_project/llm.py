from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, OpenAIError
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessage,
    ChatCompletionMessageParam,
    ChatCompletionToolParam,
)
from openai.types.chat.chat_completion import Choice
from pydantic import ValidationError
from time import monotonic
from .observability import event, model_label, estimated_cost

from .config import LLMSettings

MAX_COMPLETION_TOKENS = 2048
MAX_RESPONSE_CHARACTERS = 16000


class LLMError(RuntimeError):
    def __init__(self, message, code="model_response_invalid"):
        super().__init__(message)
        self.code = code


class LLMTimeoutError(LLMError):
    def __init__(self, message):
        super().__init__(message, "model_timeout")


def create_client(settings: LLMSettings) -> OpenAI:
    return OpenAI(
        api_key=settings.api_key,
        base_url=settings.base_url,
        timeout=settings.timeout,
        max_retries=0,
    )


class LLMClient:
    def __init__(self, client: OpenAI, model: str) -> None:
        self.client = client
        self.model = model

    def complete(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionToolParam],
    ) -> Choice:
        started = monotonic()
        self.usage = (None, None)
        try:
            choice = self._complete(messages, tools)
        except Exception as error:
            event("llm", status="error", model=model_label(self.model),
                  duration_ms=int((monotonic() - started) * 1000),
                  error_code=getattr(error, "code", "model_response_invalid"))
            raise
        event("llm", status="success", model=model_label(self.model),
              duration_ms=int((monotonic() - started) * 1000),
              prompt_tokens=self.usage[0], completion_tokens=self.usage[1],
              estimated_cost=estimated_cost(*self.usage))
        return choice

    def _complete(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionToolParam],
    ) -> Choice:
        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, tools=tools, tool_choice="auto",
                max_tokens=MAX_COMPLETION_TOKENS,
            )
        except APITimeoutError:
            raise LLMTimeoutError("模型 API 请求超时。") from None
        except APIConnectionError:
            raise LLMError("无法连接模型 API，请检查 LLM_BASE_URL 和网络连接。", "model_connection_failed") from None
        except APIStatusError as error:
            raise LLMError(_status_message(error), f"model_http_{error.status_code}") from None
        except OpenAIError:
            raise LLMError("模型 API 调用失败，请检查服务商配置。", "model_api_failed") from None
        except ValueError:
            raise LLMError("模型 API 返回了无法解析的响应。") from None

        # SDK parsing can bypass required-field validation for compatible providers.
        try:
            if not isinstance(response, ChatCompletion):
                raise ValueError
            response = ChatCompletion.model_validate(response.model_dump())
        except (ValidationError, ValueError):
            raise LLMError("模型 API 返回的响应格式不符合 Chat Completions 协议。") from None

        choices = getattr(response, "choices", None)
        if response.usage:
            counts = (response.usage.prompt_tokens, response.usage.completion_tokens)
            if all(type(count) is int and count >= 0 for count in counts):
                self.usage = counts
        if not isinstance(response, ChatCompletion) or not isinstance(choices, list) or not choices:
            raise LLMError("模型 API 未返回有效的 Chat Completions 响应。")
        choice = choices[0]
        if (
            not isinstance(choice, Choice)
            or not isinstance(getattr(choice, "message", None), ChatCompletionMessage)
        ):
            raise LLMError("模型 API 未返回有效的助手消息。")
        message = choice.message
        if any(
            len(text) > MAX_RESPONSE_CHARACTERS
            for text in (message.content or "", message.refusal or "")
        ):
            raise LLMError("模型输出超过允许的长度。")
        return choice


def _status_message(error: APIStatusError) -> str:
    status = error.status_code
    if status in (400, 404, 415, 422, 501):
        # Inspect provider details only to classify the failure.
        detail = str(error.body).lower().replace("_", " ").replace("-", " ")
        if any(term in detail for term in ("tool", "function call")):
            return "模型 API 拒绝了 Tool Calling 请求，请确认服务商和模型支持 Chat Completions 工具调用。"
    if status in (401, 403):
        return "模型 API 鉴权失败，请检查密钥和模型访问权限。"
    if status == 429:
        return "模型 API 请求受限，请检查速率限制或账户额度。"
    if status in (400, 404, 415, 422, 501):
        return f"模型 API 拒绝请求（HTTP {status}），请检查地址、模型名称和 Tool Calling 支持。"
    return f"模型 API 调用失败（HTTP {status}）。"
