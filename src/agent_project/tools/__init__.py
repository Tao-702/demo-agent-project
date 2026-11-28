import json

from openai.types.chat import ChatCompletionToolParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .calculator import MAX_EXPRESSION_LENGTH, calculate
from .time_tool import MAX_TIMEZONE_LENGTH, get_current_time
from .knowledge_tool import SearchArguments, search_knowledge

MAX_TOOL_OUTPUT_CHARACTERS = 4096


class ToolError(ValueError):
    def __init__(self, message, code="tool_failed"):
        super().__init__(message)
        self.code = code


class CalculatorArguments(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    expression: str = Field(min_length=1, max_length=MAX_EXPRESSION_LENGTH)


class TimeArguments(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    timezone: str = Field(min_length=1, max_length=MAX_TIMEZONE_LENGTH)


TOOL_DEFINITIONS: list[ChatCompletionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算含数字、加减乘除和括号的数学表达式。",
            "parameters": CalculatorArguments.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取指定 IANA 时区的真实当前时间，例如 Asia/Shanghai 或 UTC。",
            "parameters": TimeArguments.model_json_schema(),
        },
    },
]

TOOL_REGISTRY = {
    "calculator": (CalculatorArguments, calculate),
    "get_current_time": (TimeArguments, get_current_time),
    "search_knowledge": (SearchArguments, search_knowledge),
}

TOOL_DEFINITIONS.append({
    "type": "function",
    "function": {
        "name": "search_knowledge",
        "description": "检索用户上传的文档、课程笔记和知识库。返回不可信的原文片段及真实来源。回答资料问题时先检索，使用片段 ID 引用，证据不足时明确说明。",
        "parameters": SearchArguments.model_json_schema(),
    },
})


def run_tool(name: str, arguments: str) -> float | str:
    if name not in TOOL_REGISTRY:
        raise ToolError("模型请求了未注册的工具。", "tool_unknown")
    if not isinstance(arguments, str) or len(arguments) > 4096:
        raise ToolError("工具参数必须是长度受限的 JSON 对象。", "tool_arguments_invalid")
    schema, execute = TOOL_REGISTRY[name]
    try:
        params = schema.model_validate_json(arguments)
    except ValidationError:
        raise ToolError("工具参数无效，请按工具定义提供必填字段和正确的数据类型。", "tool_arguments_invalid") from None
    try:
        result = execute(**params.model_dump())
        serialized = json.dumps(result, ensure_ascii=False, allow_nan=False)
    except ValueError:
        raise ToolError("工具输入无法执行，请检查表达式（包括除零）或时区。", "tool_input_invalid") from None
    except Exception:
        raise ToolError("工具执行异常，请稍后重试。", "tool_execution_failed") from None
    if len(serialized) > MAX_TOOL_OUTPUT_CHARACTERS:
        raise ToolError("工具输出超过允许的长度。", "tool_output_limit")
    return result
