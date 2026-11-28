import os
import secrets
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, func
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

import agent_project.main as routes
import agent_project.service as service
from agent_project.storage import Repository, StoreError, Message, ToolEvent, Conversation
from agent_project.service import context_window

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def database_engine(request, tmp_path_factory):
    use_mysql = request.config.getoption("--run-mysql-integration")
    env = dict(os.environ)
    compose = ["docker", "compose", "-f", str(ROOT / "compose.yaml"), "-p", "agent-test-" + uuid4().hex[:10]]
    if use_mysql:
        password = secrets.token_hex(24)
        env.update(MYSQL_DATABASE="agent_test", MYSQL_USER="agent_test",
                   MYSQL_PASSWORD=password, MYSQL_ROOT_PASSWORD=secrets.token_hex(24), MYSQL_PORT="3308")
        url = f"mysql+pymysql://agent_test:{password}@127.0.0.1:3308/agent_test?charset=utf8mb4"
    else:
        url = "sqlite:///" + str(tmp_path_factory.mktemp("db") / "test.sqlite")
    previous = os.environ.get("DATABASE_URL")
    engine = None
    try:
        if use_mysql:
            result = subprocess.run(compose + ["up", "-d", "--wait", "mysql"], env=env, capture_output=True)
            assert result.returncode == 0, "Isolated MySQL container failed to start."
        os.environ["DATABASE_URL"] = url
        command.upgrade(Config(str(ROOT / "alembic.ini")), "head")
        engine = create_engine(url, hide_parameters=True)
        yield engine
    finally:
        if engine is not None:
            engine.dispose()
        if previous is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = previous
        if use_mysql:
            subprocess.run(compose + ["down", "-v"], env=env, capture_output=True, check=True)


@pytest.fixture
def api(database_engine, monkeypatch):
    repo = Repository(database_engine)
    monkeypatch.setattr(routes, "get_repository", lambda: repo)
    monkeypatch.setattr(service, "load_settings", lambda: type("Config", (), {"model": "mock"})())
    from unittest.mock import MagicMock
    monkeypatch.setattr(service, "create_client", lambda settings: MagicMock())
    histories = []

    def run(self, message, history):
        histories.append(list(history))
        self.tool_events = [{"tool_name": "calculator", "status": "success",
                             "arguments_summary": "参数内容已省略", "duration_ms": 1}]
        return "mock answer"

    monkeypatch.setattr(service.Agent, "run", run)
    with TestClient(routes.app) as client:
        yield client, repo, histories
    with Session(database_engine) as db, db.begin():
        for table in (ToolEvent, Message, Conversation):
            db.query(table).delete()


def test_create_continue_isolation_and_pagination(api):
    client, repo, histories = api
    first = client.post("/sessions", json={"title": "first"})
    assert first.status_code == 201
    session_id = first.json()["id"]
    other = client.post("/sessions", json={}).json()["id"]
    for question in ("one", "two"):
        response = client.post("/chat", json={"message": question, "session_id": session_id})
        assert response.status_code == 200
    assert histories == [[], [("user", "one"), ("assistant", "mock answer")]]
    assert client.get(f"/sessions/{other}/messages").json() == []
    messages = client.get(f"/sessions/{session_id}/messages").json()
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert len({m["id"] for m in messages}) == 4
    assert messages[0]["created_at"].endswith("+00:00")
    assert client.get(f"/sessions/{session_id}/messages?offset=1&limit=1").json() == messages[1:2]
    assert len(client.get("/sessions?limit=1").json()) == 1
    with Session(repo.engine) as db:
        assert db.scalar(select(func.count()).select_from(ToolEvent)) == 2
    assert client.delete(f"/sessions/{session_id}").status_code == 204
    assert client.get(f"/sessions/{session_id}/messages").status_code == 404
    with Session(repo.engine) as db:
        assert db.scalar(select(func.count()).select_from(ToolEvent)) == 0


def test_errors_and_rollback(api, monkeypatch):
    client, repo, histories = api
    session_id = client.post("/sessions", json={}).json()["id"]
    assert client.get("/sessions/invalid/messages").status_code == 422
    assert client.post("/chat", json={"message": "x", "session_id": session_id,
        "history": [{"role": "user", "content": "x"}]}).status_code == 422
    assert client.post("/chat", json={"message": "x", "session_id": str(uuid4())}).status_code == 404
    def fail(*args):
        raise OperationalError("private sql", {}, Exception("private password"))
    monkeypatch.setattr(repo, "save_turn", fail)
    response = client.post("/chat", json={"message": "x", "session_id": session_id})
    assert response.status_code == 503
    assert response.json()["code"] == "database_unavailable"
    assert "private" not in response.text
    assert client.get(f"/sessions/{session_id}/messages").json() == []


def test_concurrent_turns_have_one_winner(api):
    client, repo, _ = api
    session_id = repo.create("race").id
    barrier = Barrier(2)
    def save():
        revision, _ = repo.context(session_id)
        barrier.wait()
        try:
            repo.save_turn(session_id, revision, "question", "answer", [])
            return "saved"
        except StoreError as error:
            return error.code
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: save(), range(2)))
    assert sorted(results) == ["saved", "session_conflict"]
    assert len(repo.messages(session_id, 0, 100)) == 2


def test_transaction_rolls_back_on_tool_insert_failure(api):
    _, repo, _ = api
    session_id = repo.create("rollback").id
    with pytest.raises(Exception):
        repo.save_turn(session_id, 0, "question", "answer", [{"unknown_field": "bad"}])
    assert repo.context(session_id) == (0, [])


def test_context_is_deterministic_and_bounded():
    history = [("user", "u" * 2000), ("assistant", "a" * 2000)] * 20
    result = context_window(history)
    assert result == context_window(history)
    assert len(result) <= 12
    assert sum(len(text) for _, text in result) <= 12000
    assert result[0][0] == "user"
    assert context_window([("user", "small"), ("assistant", "x" * 16000)]) == []


def test_database_connection_failure(api, monkeypatch):
    client, repo, _ = api
    unavailable = create_engine(
        "mysql+pymysql://test:test@127.0.0.1:1/unavailable",
        connect_args={"connect_timeout": 1}, hide_parameters=True,
    )
    monkeypatch.setattr(repo, "engine", unavailable)
    try:
        response = client.get("/sessions")
        assert response.status_code == 503
        assert response.json()["code"] == "database_unavailable"
    finally:
        unavailable.dispose()


def test_records_survive_server_restart(database_engine):
    import json
    import re
    from contextlib import contextmanager
    from urllib.request import Request, urlopen
    import sys

    program = """
from openai.types.chat.chat_completion import Choice
from agent_project.llm import LLMClient
from agent_project.main import app
import uvicorn
def complete(self, messages, tools):
    return Choice.model_validate({"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": "persistent mock answer"}})
LLMClient.complete = complete
uvicorn.run(app, host="127.0.0.1", port=0)
"""
    env = dict(os.environ)
    env.update(DATABASE_URL=database_engine.url.render_as_string(hide_password=False),
               LLM_API_KEY="test-only", LLM_MODEL="mock", LLM_BASE_URL="https://example.invalid/v1")

    @contextmanager
    def server():
        process = subprocess.Popen([sys.executable, "-c", program], env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in process.stdout:
                match = re.search(r"http://127\.0\.0\.1:\d+", line)
                if match:
                    yield match.group()
                    break
            else:
                raise AssertionError("Verification server failed to start.")
        finally:
            process.terminate()
            try:
                process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()

    def request(url, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        with urlopen(Request(url + path, data=data, headers={"Content-Type": "application/json"}), timeout=10) as response:
            return json.load(response)

    repo = Repository(database_engine)
    session_id = None
    try:
        with server() as url:
            assert request(url, "/health") == {"status": "ok"}
            session_id = request(url, "/sessions", {"title": "restart test"})["id"]
            assert request(url, "/chat", {"session_id": session_id, "message": "remember"})["answer"] == "persistent mock answer"
            before = request(url, f"/sessions/{session_id}/messages")
        with server() as url:
            assert request(url, f"/sessions/{session_id}/messages") == before
            schema = request(url, "/openapi.json")["components"]["schemas"]
            assert {"SessionView", "MessageView", "ErrorResponse"} <= schema.keys()
    finally:
        if session_id:
            repo.delete(session_id)
