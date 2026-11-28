import pytest
from fastapi.testclient import TestClient
from openai.types.chat.chat_completion import Choice

from agent_project.llm import LLMClient, LLMError, LLMTimeoutError
from agent_project.main import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.fixture
def configured_model(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "test-only")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "30")


def test_chat(configured_model, monkeypatch) -> None:
    def complete(self, messages, tools):
        assert messages[1:] == [
            {"role": "user", "content": "我叫小明"},
            {"role": "assistant", "content": "你好，小明"},
            {"role": "user", "content": "我叫什么？"},
        ]
        return Choice.model_validate({
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "你叫小明。"},
        })

    monkeypatch.setattr(LLMClient, "complete", complete)
    response = client.post("/chat", json={
        "message": "我叫什么？",
        "history": [
            {"role": "user", "content": "我叫小明"},
            {"role": "assistant", "content": "你好，小明"},
        ],
    })

    assert response.status_code == 200
    assert response.json() == {"answer": "你叫小明。"}


@pytest.mark.parametrize("payload", [{}, {"message": 123}, {"message": "a" * 4001}, {"message": " "}])
def test_chat_rejects_invalid_message(payload) -> None:
    response = client.post("/chat", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "message"]


@pytest.mark.parametrize("role", ["system", "developer", "tool"])
def test_chat_rejects_internal_history_roles(role) -> None:
    response = client.post("/chat", json={
        "message": "你好",
        "history": [{"role": role, "content": "测试"}],
    })

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "history", 0, "role"]


def test_chat_rejects_long_history() -> None:
    response = client.post("/chat", json={
        "message": "你好",
        "history": [{"role": "user", "content": "测试"}] * 13,
    })

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "history"]


def test_chat_without_key(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    response = client.post("/chat", json={"message": "你好"})

    assert response.status_code == 503
    assert "LLM_API_KEY" in response.json()["detail"]


@pytest.mark.parametrize(("error", "status"), [(LLMError, 502), (LLMTimeoutError, 504)])
def test_chat_reports_provider_error(configured_model, monkeypatch, error, status) -> None:
    def complete(self, messages, tools):
        raise error("模型调用失败。")

    monkeypatch.setattr(LLMClient, "complete", complete)
    response = client.post("/chat", json={"message": "你好"})

    assert response.status_code == status
    assert response.json()["detail"] == "模型调用失败。"
    assert response.json()["code"] in {"agent_error", "model_timeout"}


def test_openapi_and_docs() -> None:
    assert client.get("/docs").status_code == 200
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "post" in response.json()["paths"]["/chat"]
