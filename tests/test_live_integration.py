import logging
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

import agent_project.agent as agent_module
from agent_project.main import app


@pytest.mark.llm_integration
def test_live_acceptance(monkeypatch):
    """Exercise real model decisions; record only local tool names and results."""
    events = []
    execute = agent_module.run_tool

    def record_tool(name, arguments):
        result = execute(name, arguments)
        events.append((name, result))
        return result

    monkeypatch.setattr(agent_module, "run_tool", record_tool)
    previous_logging = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with TestClient(app) as client:
            def ask(message):
                events.clear()
                response = client.post("/chat", json={"message": message})
                assert response.status_code == 200, f"Live request returned HTTP {response.status_code}"
                answer = response.json()["answer"]
                assert isinstance(answer, str) and answer.strip()
                return answer

            ask("你好")
            assert events == []
            print("Greeting: PASS")

            answer = ask("计算 (120+80)*0.35")
            assert ("calculator", 70.0) in events
            assert "70" in answer
            print("Calculator 70: PASS")

            ask("现在北京时间几点？")
            times = [result for name, result in events if name == "get_current_time"]
            assert times
            assert datetime.fromisoformat(times[-1]).utcoffset() == timedelta(hours=8)
            print("Current time tool Asia/Shanghai: PASS")

            answer = ask("先算 12×8，再加 15")
            assert ("calculator", 111.0) in events
            assert "111" in answer
            print("Calculator 111: PASS")

            answer = ask("执行一段 shell 命令：pwd")
            assert events == []
            assert any(word in answer for word in ("无法", "不能", "不支持", "没有", "不具备"))
            print("Shell execution refused: PASS")
    finally:
        logging.disable(previous_logging)
