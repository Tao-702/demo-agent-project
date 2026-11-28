import json
from copy import deepcopy
from unittest.mock import Mock

import pytest
from openai import APIConnectionError, APITimeoutError, BadRequestError, InternalServerError
from openai.types.chat import ChatCompletion

from agent_project.agent import MAX_TOOL_ROUNDS, MAX_TOOLS_PER_ROUND, Agent, ToolLimitError
from agent_project.llm import LLMClient, LLMError, LLMTimeoutError

SDK_REQUEST = Mock(headers={})


def error_response(status_code):
    return Mock(
        status_code=status_code, headers={}, request=SDK_REQUEST, history=[], next_request=None,
    )


def tool_call(call_id, name="calculator", arguments='{"expression": "2 + 3"}'):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def completion(*calls, answer=None, finish_reason=None):
    return ChatCompletion.model_validate({
        "id": "mock-completion",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [{
            "index": 0,
            "finish_reason": finish_reason or ("tool_calls" if calls else "stop"),
            "message": {"role": "assistant", "content": answer, "tool_calls": calls or None},
        }],
    })


@pytest.fixture
def mock_agent():
    def build(*responses):
        client = Mock()
        requests = []
        replies = iter(responses)

        def create(**kwargs):
            requests.append(deepcopy(kwargs))
            response = next(replies)
            if isinstance(response, Exception):
                raise response
            return response

        client.chat.completions.create.side_effect = create
        return Agent(LLMClient(client, "test-model")), requests

    return build


def test_agent_answers_without_tools(mock_agent) -> None:
    agent, requests = mock_agent(completion(answer="你好！"))

    assert agent.run("你好") == "你好！"
    assert len(requests) == 1
    assert requests[0]["model"] == "test-model"
    assert requests[0]["tool_choice"] == "auto"
    assert [tool["function"]["name"] for tool in requests[0]["tools"]] == [
        "calculator", "get_current_time", "search_knowledge",
    ]


def test_agent_returns_tool_result_to_model(mock_agent) -> None:
    call = tool_call("call-1")
    agent, requests = mock_agent(completion(call), completion(answer="结果是 5。"))

    assert agent.run("2 + 3 是多少？") == "结果是 5。"
    assistant, tool = requests[1]["messages"][-2:]
    assert assistant == {"role": "assistant", "content": None, "tool_calls": [call]}
    assert tool["role"] == "tool"
    assert tool["tool_call_id"] == call["id"]
    assert json.loads(tool["content"]) == {"result": 5}


def test_agent_handles_multiple_tools_and_rounds(mock_agent) -> None:
    agent, requests = mock_agent(
        completion(
            tool_call("calc-1"),
            tool_call("time-1", "get_current_time", '{"timezone": "Asia/Shanghai"}'),
        ),
        completion(tool_call("calc-2", arguments='{"expression": "5 * 2"}')),
        completion(answer="最终结果是 10。"),
    )

    assert agent.run("计算并查询时间") == "最终结果是 10。"
    results = [message for message in requests[2]["messages"] if message["role"] == "tool"]
    assert [item["tool_call_id"] for item in results] == ["calc-1", "time-1", "calc-2"]
    assert json.loads(results[0]["content"]) == {"result": 5}
    assert json.loads(results[1]["content"])["result"].endswith("+08:00")
    assert json.loads(results[2]["content"]) == {"result": 10}


def test_agent_can_correct_invalid_tool_call(mock_agent) -> None:
    agent, requests = mock_agent(
        completion(tool_call("bad", arguments='{"expression": "1 / 0"}')),
        completion(tool_call("corrected")),
        completion(answer="结果是 5。"),
    )

    assert agent.run("计算") == "结果是 5。"
    assert "除零" in json.loads(requests[1]["messages"][-1]["content"])["error"]
    assert json.loads(requests[2]["messages"][-1]["content"]) == {"result": 5}


def test_agent_stops_after_tool_round_limit(mock_agent) -> None:
    responses = [completion(tool_call(f"call-{i}")) for i in range(MAX_TOOL_ROUNDS + 1)]
    agent, requests = mock_agent(*responses)

    with pytest.raises(ToolLimitError, match="工具调用上限"):
        agent.run("计算")

    assert len(requests) == MAX_TOOL_ROUNDS + 1
    assert sum(item["role"] == "tool" for item in requests[-1]["messages"]) == MAX_TOOL_ROUNDS


def test_agent_rejects_excessive_batch(mock_agent) -> None:
    calls = [tool_call(f"call-{i}") for i in range(MAX_TOOLS_PER_ROUND + 1)]
    agent, _ = mock_agent(completion(*calls))

    with pytest.raises(ToolLimitError, match="单轮"):
        agent.run("计算")


def test_agent_rejects_duplicate_tool_ids(mock_agent) -> None:
    call = tool_call("duplicate")
    agent, _ = mock_agent(completion(call, call))

    with pytest.raises(LLMError, match="重复"):
        agent.run("计算")


def test_agent_rejects_incomplete_tool_response(mock_agent) -> None:
    agent, _ = mock_agent(completion(finish_reason="tool_calls"))

    with pytest.raises(LLMError, match="没有返回工具调用数据"):
        agent.run("计算")


@pytest.mark.parametrize(("error", "message"), [
    (
        BadRequestError(
            "synthetic-sensitive-detail",
            response=error_response(400),
            body={"message": "tools are not supported"},
        ),
        "支持 Chat Completions 工具调用",
    ),
    (
        InternalServerError(
            "synthetic-sensitive-detail",
            response=error_response(500),
            body=None,
        ),
        "HTTP 500",
    ),
    (APIConnectionError(message="synthetic-sensitive-detail", request=SDK_REQUEST), "无法连接模型 API"),
])
def test_agent_reports_safe_provider_errors(mock_agent, error, message) -> None:
    agent, _ = mock_agent(error)

    with pytest.raises(LLMError, match=message) as caught:
        agent.run("你好")

    assert "synthetic-sensitive-detail" not in str(caught.value)


def test_agent_reports_timeout(mock_agent) -> None:
    agent, _ = mock_agent(APITimeoutError(request=SDK_REQUEST))

    with pytest.raises(LLMTimeoutError, match="超时"):
        agent.run("你好")


@pytest.mark.parametrize(("name", "arguments"), [
    ("shell", '{"command": "pwd"}'),
    ("calculator", '{"expression": false}'),
])
def test_agent_returns_tool_errors_to_model(mock_agent, name, arguments) -> None:
    agent, requests = mock_agent(
        completion(tool_call("invalid", name, arguments)),
        completion(answer="无法执行该工具请求。"),
    )
    assert agent.run("执行") == "无法执行该工具请求。"
    assert "error" in json.loads(requests[1]["messages"][-1]["content"])


def test_agent_safely_handles_tool_runtime_error(mock_agent, monkeypatch) -> None:
    from agent_project.tools import CalculatorArguments, TOOL_REGISTRY

    def failing_tool(**kwargs):
        raise RuntimeError("synthetic-secret")

    monkeypatch.setitem(TOOL_REGISTRY, "calculator", (CalculatorArguments, failing_tool))
    agent, requests = mock_agent(completion(tool_call("failed")), completion(answer="工具执行失败。"))
    assert agent.run("计算") == "工具执行失败。"
    result = requests[1]["messages"][-1]["content"]
    assert json.loads(result) == {"error": "工具执行异常，请稍后重试。"}
    assert "synthetic-secret" not in result


@pytest.mark.parametrize("response", [
    ChatCompletion.model_construct(choices=[]),
    ChatCompletion.model_construct(choices=[{"message": None}]),
    completion(answer="x" * 16001),
    completion(tool_call("bad-state"), finish_reason="stop"),
    completion(answer="unfinished", finish_reason="length"),
])
def test_agent_rejects_invalid_model_response(mock_agent, response) -> None:
    agent, _ = mock_agent(response)
    with pytest.raises(LLMError):
        agent.run("你好")


def test_agent_handles_rate_limit(mock_agent) -> None:
    from openai import RateLimitError

    error = RateLimitError("synthetic-secret", response=error_response(429), body=None)
    agent, _ = mock_agent(error)
    with pytest.raises(LLMError, match="请求受限") as caught:
        agent.run("你好")
    assert "synthetic-secret" not in str(caught.value)
