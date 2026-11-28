from concurrent.futures import ThreadPoolExecutor
from threading import Event
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

import agent_project.main as routes
import agent_project.service as service
from agent_project.config import ConfigurationError
from agent_project.knowledge.models import Chunk, Document
from test_knowledge import knowledge
from test_sessions import database_engine


ALICE = {"Authorization": "Bearer " + "a" * 40}
BOB = {"Authorization": "Bearer " + "b" * 40}


@pytest.fixture
def protected(monkeypatch, database_engine):
    monkeypatch.setenv("AGENT_ACCESS_MODE", "protected")
    monkeypatch.setenv("AGENT_ACCESS_KEYS", '{"alice":"' + "a" * 40 + '","bob":"' + "b" * 40 + '"}')
    with TestClient(routes.app) as client:
        yield client


def test_sessions_and_sources_are_private(protected, database_engine):
    client = protected
    assert client.get("/").is_success
    assert client.get("/sessions").status_code == 401
    assert client.get("/access", headers=ALICE).json() == {"protected": True}
    created = client.post("/sessions", headers=ALICE, json={"title": "private"})
    assert created.status_code == 201
    session_id = created.json()["id"]
    assert client.get("/sessions", headers=BOB).json() == []
    assert client.get(f"/sessions/{session_id}/messages", headers=BOB).status_code == 404
    assert client.delete(f"/sessions/{session_id}", headers=BOB).status_code == 404
    assert client.post("/chat", headers=BOB, json={"session_id": session_id, "message": "hi"}).status_code == 404

    created_kb = client.post("/knowledge-bases", headers=ALICE, json={"name": "private"})
    assert created_kb.status_code == 201
    kb = created_kb.json()["id"]
    doc, chunk, generation = (str(uuid4()) for _ in range(3))
    with Session(database_engine) as db, db.begin():
        db.add(Document(id=doc, knowledge_base_id=kb, filename="private.txt", suffix=".txt",
                        status="ready", generation=generation, index_name="test"))
        db.flush()
        db.add(Chunk(id=chunk, document_id=doc, generation=generation, position=0, content="private"))

    for path in ("/documents", f"/documents/{doc}/chunks", f"/sources/{chunk}"):
        url = f"{path}?knowledge_base_id={kb}"
        assert client.get(url, headers=ALICE).status_code == 200
        assert client.get(url, headers=BOB).status_code == 404
    assert client.post("/chat", headers=BOB, json={"message": "hi", "knowledge_base_id": kb}).status_code == 404
    assert client.get("/documents", headers=BOB).json() == []


def test_default_knowledge_isolated_on_upload_and_search(monkeypatch, knowledge):
    from agent_project.access import owner
    from agent_project.knowledge.scope import default_kb_id

    token = owner.set("alice")
    try:
        kb = default_kb_id()
        doc = knowledge.upload(kb, "alice.txt", "text/plain", b"Lunar budget: 70.")
        assert knowledge.search("lunar budget")[0]["document_id"] == doc
    finally:
        owner.reset(token)
    token = owner.set("bob")
    try:
        assert knowledge.search("lunar budget") == []
        with pytest.raises(Exception, match="知识库不存在"):
            knowledge.search("lunar budget", kb)
    finally:
        owner.reset(token)


def test_invalid_access_config_fails_closed(monkeypatch):
    monkeypatch.setenv("AGENT_ACCESS_MODE", "protected")
    monkeypatch.setenv("AGENT_ACCESS_KEYS", "")
    with pytest.raises(ConfigurationError):
        with TestClient(routes.app):
            pass


def test_replay_and_concurrent_retry(protected, monkeypatch):
    from types import SimpleNamespace
    from contextlib import nullcontext

    client = protected
    started = Event()
    release = Event()
    calls = []
    monkeypatch.setattr(service, "load_settings", lambda: SimpleNamespace(model="mock"))
    monkeypatch.setattr(service, "create_client", lambda settings: nullcontext(None))

    def generate(self, message, history):
        calls.append(message)
        started.set()
        assert release.wait(5)
        return "saved answer"

    monkeypatch.setattr(service.Agent, "run", generate)
    session = client.post("/sessions", headers=ALICE, json={"title": "retry"}).json()["id"]
    headers = {**ALICE, "Idempotency-Key": str(uuid4())}
    payload = {"session_id": session, "message": "run once"}
    with ThreadPoolExecutor() as pool:
        future = pool.submit(client.post, "/chat", headers=headers, json=payload)
        try:
            assert started.wait(5)
            in_progress = client.post("/chat", headers=headers, json=payload)
            assert in_progress.status_code == 409 and in_progress.json()["code"] == "chat_in_progress"
        finally:
            release.set()
        original = future.result()
    assert original.status_code == 200
    assert client.post("/chat", headers=headers, json=payload).json() == original.json()
    assert client.post("/chat", headers=headers, json={**payload, "message": "different"}).status_code == 409
    assert len(client.get(f"/sessions/{session}/messages", headers=ALICE).json()) == 2
    assert calls == ["run once"]


def test_rate_limit_is_per_account_and_health_is_public(monkeypatch, protected):
    access = routes.app.state.access
    access.per_minute = 1
    assert protected.get("/access", headers=ALICE).status_code == 200
    rejected = protected.get("/access", headers=ALICE)
    assert rejected.status_code == 429 and int(rejected.headers["Retry-After"]) > 0
    assert protected.get("/access", headers=BOB).status_code == 200
    assert protected.get("/health").status_code == 200
    monkeypatch.setattr(routes, "check_readiness", lambda: False)
    assert protected.get("/ready").status_code == 503
    monkeypatch.setattr(routes, "check_readiness", lambda: True)
    assert protected.get("/ready").json() == {"status": "ready"}
