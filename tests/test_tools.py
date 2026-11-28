from datetime import datetime, timedelta, timezone

import pytest

from agent_project.tools import ToolError, run_tool
from agent_project.tools.calculator import calculate
from agent_project.tools.time_tool import get_current_time


@pytest.mark.parametrize(("expression", "result"), [
    ("(120 + 80) * 0.35", 70),
    ("-8 / (5 - 3) + +1", -3),
])
def test_calculator(expression, result) -> None:
    assert calculate(expression) == pytest.approx(result)


@pytest.mark.parametrize("expression", [
    "__import__('os')", "1 / 0", "2 ** 3", "7 // 2", "(1 + 2", "1,2", "9" * 257,
])
def test_calculator_rejects_invalid_expressions(expression) -> None:
    with pytest.raises(ValueError):
        calculate(expression)


def test_current_time() -> None:
    before = datetime.now(timezone.utc).replace(microsecond=0)
    result = datetime.fromisoformat(get_current_time("Asia/Shanghai"))
    after = datetime.now(timezone.utc)

    assert result.utcoffset() == timedelta(hours=8)
    assert before <= result <= after


@pytest.mark.parametrize("zone", ["Asia/Unknown", "../localtime", "/etc/passwd", ""])
def test_current_time_rejects_invalid_zones(zone) -> None:
    with pytest.raises(ValueError):
        get_current_time(zone)


@pytest.mark.parametrize(("name", "arguments"), [
    ("unknown", "{}"),
    ("calculator", "{"),
    ("calculator", "[]"),
    ("calculator", "{}"),
    ("calculator", '{"expression": 42}'),
    ("calculator", '{"expression": "1+2", "extra": true}'),
    ("get_current_time", '{"timezone": false}'),
])
def test_tools_reject_invalid_names_and_arguments(name, arguments) -> None:
    with pytest.raises(ToolError):
        run_tool(name, arguments)


def test_tool_output_limit(monkeypatch) -> None:
    from agent_project.tools import CalculatorArguments, TOOL_REGISTRY

    monkeypatch.setitem(
        TOOL_REGISTRY, "calculator", (CalculatorArguments, lambda expression: "x" * 4097),
    )
    with pytest.raises(ToolError, match="工具输出"):
        run_tool("calculator", '{"expression": "1+2"}')


def test_registry_matches_tool_definitions() -> None:
    from agent_project.tools import TOOL_DEFINITIONS, TOOL_REGISTRY

    assert set(TOOL_REGISTRY) == {tool["function"]["name"] for tool in TOOL_DEFINITIONS}
