import json
from uuid import UUID

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI

import agent_project.main as main
import agent_project.service as service
from agent_project.observability import logger, event, estimated_cost


@pytest.fixture
def events(caplog):
    logger.addHandler(caplog.handler)
    yield caplog
    logger.removeHandler(caplog.handler)


def test_correlated_usage_logs_omit_private_data(events, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "secret-key-must-not-appear")
    monkeypatch.setenv("LLM_MODEL", "mock-model")
    monkeypatch.setenv("LLM_INPUT_PRICE_PER_MILLION", "2")
    monkeypatch.setenv("LLM_OUTPUT_PRICE_PER_MILLION", "3")
    def reply(request):
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0, "model": "mock-model",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "private-answer"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })
    monkeypatch.setattr(service, "create_client", lambda settings: OpenAI(
        api_key=settings.api_key, base_url="https://example.invalid/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(reply))))
    with TestClient(main.app) as client:
        response = client.post("/chat?token=private-query", json={"message": "private-question"},
                               headers={"X-Request-ID": "untrusted-id"})
    assert response.status_code == 200
    request_id = response.headers["x-request-id"]
    UUID(request_id)
    records = [json.loads(record.message) for record in events.records if record.name == logger.name]
    llm = next(record for record in records if record["event"] == "llm")
    assert llm["request_id"] == request_id
    assert llm["prompt_tokens"] == 10
    assert llm["completion_tokens"] == 5
    assert llm["estimated_cost"] == "0.000035"
    assert records[-1]["route"] == "/chat"
    for value in ("secret-key-must-not-appear", "private-query", "private-question", "private-answer", "untrusted-id"):
        assert value not in events.text


@pytest.mark.parametrize("status", [401, 429, 500])
def test_provider_errors_are_classified_without_body(events, monkeypatch, tmp_path, status):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "private-key")
    monkeypatch.setenv("LLM_MODEL", "mock-model")
    monkeypatch.setattr(service, "create_client", lambda settings: OpenAI(
        api_key=settings.api_key, base_url="https://example.invalid/v1", max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(
            lambda request: httpx.Response(status, json={"error": "private-provider-body"})))))
    with TestClient(main.app) as client:
        response = client.post("/chat", json={"message": "private-message"})
    assert response.status_code == 502
    assert f"model_http_{status}" in events.text
    assert "private-" not in events.text
    assert "private-" not in response.text


def test_unknown_fields_and_unconfigured_prices(events, monkeypatch):
    event("test", status="success", api_key="secret", arguments="secret", content="secret")
    assert "secret" not in events.text
    monkeypatch.delenv("LLM_INPUT_PRICE_PER_MILLION", raising=False)
    assert estimated_cost(10, 5) is None
    monkeypatch.setenv("LLM_OUTPUT_PRICE_PER_MILLION", "1")
    monkeypatch.setenv("LLM_INPUT_PRICE_PER_MILLION", "1e999999")
    assert estimated_cost(10, 5) is None
    monkeypatch.setenv("LLM_INPUT_PRICE_PER_MILLION", "NaN")
    monkeypatch.setenv("LLM_OUTPUT_PRICE_PER_MILLION", "1")
    assert estimated_cost(10, 5) is None


def test_internal_failure_is_safe_and_request_ids_are_unique(events, monkeypatch):
    def fail(*args):
        raise RuntimeError("private-database-password")
    monkeypatch.setattr(main, "chat_service", fail)
    with TestClient(main.app) as client:
        failed = client.post("/chat", json={"message": "hello"})
        healthy = client.get("/health")
    assert failed.status_code == 500
    assert failed.json()["code"] == "internal_error"
    assert failed.headers["x-request-id"] != healthy.headers["x-request-id"]
    assert "private-database-password" not in events.text + failed.text


def test_non_upload_request_body_limit(events):
    with TestClient(main.app) as client:
        response = client.post("/chat", content=b"x" * (256 * 1024 + 1),
                               headers={"Content-Type": "application/json"})
    assert response.status_code == 413
    assert response.json()["code"] == "request_too_large"
    assert response.headers["x-request-id"]
    assert '"http_status": 413' in events.text


def test_session_correlation_and_unknown_paths_do_not_leak(events, monkeypatch):
    from types import SimpleNamespace
    from uuid import uuid4
    identifier = str(uuid4())
    monkeypatch.setattr(main, "get_repository", lambda: SimpleNamespace())
    def reply(*args):
        event("test-service", status="success")
        return "ok"
    monkeypatch.setattr(main, "chat_service", reply)
    with TestClient(main.app) as client:
        response = client.post("/chat", json={"message": "hello", "session_id": identifier})
        client.get("/private-token-in-path?token=private-query")
    assert response.status_code == 200
    records = [json.loads(record.message) for record in events.records if record.name == logger.name]
    service_record = next(record for record in records if record["event"] == "test-service")
    assert service_record["session_id"] == identifier
    assert service_record["request_id"] == response.headers["x-request-id"]
    assert records[-1]["session_id"] is None
    assert "private-token" not in events.text
    assert "private-query" not in events.text
