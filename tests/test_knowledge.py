import io
import math
from uuid import uuid4
from os import environ

import pytest
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from agent_project.storage import Base, StoreError
from agent_project.knowledge.models import KnowledgeBase, Document, DEFAULT_KB
from agent_project.knowledge.backend import Backend, KnowledgeSettings
from agent_project.knowledge.service import KnowledgeService
from agent_project.knowledge.extract import extract, validate_upload


def text_pdf(text="The lunar project budget is 70 credits."):
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)}),
    })
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def fake_embeddings(texts):
    vocabulary = ["lunar", "budget", "launch", "orbit", "solar", "maintenance", "unknown", "security"]
    return [[float(text.lower().count(word)) for word in vocabulary] + [0.01] for text in texts]


@pytest.fixture
def knowledge(tmp_path, request):
    engine = create_engine("sqlite:///" + str(tmp_path / "test.db"))
    Base.metadata.create_all(engine)
    with Session(engine) as db, db.begin():
        db.add(KnowledgeBase(id=DEFAULT_KB, name="test", owner="local"))
    config = KnowledgeSettings("mock", str(uuid4()), 9, "http://localhost", None, 0.2)
    vector_client = (
        QdrantClient(url=environ.get("QDRANT_URL", "http://127.0.0.1:6333"))
        if request.config.getoption("--run-qdrant-integration") else QdrantClient(":memory:")
    )
    backend = Backend(config, vector_client, fake_embeddings)
    original_collection = config.collection
    service = KnowledgeService(engine, backend, tmp_path / "documents")
    yield service
    if backend.client.collection_exists(original_collection):
        backend.client.delete_collection(original_collection)
    service.close()
    engine.dispose()


@pytest.mark.parametrize(("filename", "mime", "data"), [
    ("notes.txt", "text/plain", b"Lunar project budget is 70 credits."),
    ("notes.md", "text/markdown", b"# Lunar project\nBudget is 70 credits."),
    ("notes.pdf", "application/pdf", text_pdf()),
])
def test_ingestion_sources_and_deletion(knowledge, filename, mime, data):
    document_id = knowledge.upload(DEFAULT_KB, filename, mime, data)
    sources = knowledge.search("lunar budget")
    assert sources and sources[0]["document_id"] == document_id
    assert sources[0]["filename"] == filename
    assert sources[0]["page"] == (1 if filename.endswith(".pdf") else None)
    assert "70" in sources[0]["content"]
    knowledge.delete(DEFAULT_KB, document_id)
    assert knowledge.search("lunar budget") == []
    assert not (knowledge.root / document_id).exists()
    assert knowledge.backend.client.count(knowledge.backend.config.collection).count == 0


def test_reindex_replace_and_scope(knowledge):
    other = str(uuid4())
    with Session(knowledge.engine) as db, db.begin():
        db.add(KnowledgeBase(id=other, name="other", owner="local"))
    document_id = knowledge.upload(DEFAULT_KB, "a.txt", "text/plain", b"Lunar budget 70.")
    assert knowledge.search("lunar budget", other) == []
    with pytest.raises(StoreError):
        knowledge.delete(other, document_id)
    knowledge.replace(DEFAULT_KB, document_id, "a.md", "text/markdown", b"Lunar budget 90.")
    sources = knowledge.search("lunar budget")
    assert all("70" not in source["content"] for source in sources)
    assert "90" in sources[0]["content"]
    knowledge.index(DEFAULT_KB, document_id)
    assert knowledge.backend.client.count(knowledge.backend.config.collection).count == 1


def test_failed_delete_is_hidden_and_retryable(knowledge, monkeypatch):
    document_id = knowledge.upload(DEFAULT_KB, "a.txt", "text/plain", b"Lunar budget 70.")
    original = knowledge.backend.delete
    monkeypatch.setattr(knowledge.backend, "delete", lambda *args: (_ for _ in ()).throw(RuntimeError("secret")))
    with pytest.raises(StoreError) as caught:
        knowledge.delete(DEFAULT_KB, document_id)
    assert "secret" not in caught.value.message
    assert knowledge.search("lunar budget") == []
    monkeypatch.setattr(knowledge.backend, "delete", original)
    knowledge.delete(DEFAULT_KB, document_id)


def test_embedding_dimensions_and_version_are_fixed(knowledge):
    first = knowledge.backend.config.collection
    knowledge.backend.config.version = "2"
    assert first != knowledge.backend.config.collection
    knowledge.backend.embed_override = lambda texts: [[1, 2]]
    with pytest.raises(ValueError):
        knowledge.backend.embed(["test"])


@pytest.mark.parametrize(("filename", "mime", "data"), [
    ("../secret.txt", "text/plain", b"x"),
    ("a.exe", "text/plain", b"x"),
    ("a.txt", "application/pdf", b"x"),
    ("a.pdf", "application/pdf", b"invalid"),
    ("a.txt", "text/plain", b"x" * (5 * 1024 * 1024 + 1)),
])
def test_invalid_uploads(filename, mime, data):
    with pytest.raises(ValueError):
        validate_upload(filename, mime, data)


def test_scan_only_pdf_and_invalid_text():
    output = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.write(output)
    with pytest.raises(ValueError):
        extract(output.getvalue(), ".pdf")
    with pytest.raises(ValueError):
        extract(b"\xff\xfe", ".txt")


def test_chunk_overlap_and_positions():
    chunks = extract(("a" * 1500).encode(), ".txt")
    assert [item["position"] for item in chunks] == [0, 1, 2, 3, 4]
    assert len(chunks[0]["content"]) == 400
    assert len(chunks[-1]["content"]) == 140


def test_document_api_limits_and_sources(knowledge, monkeypatch):
    from fastapi.testclient import TestClient
    from agent_project.main import app
    import agent_project.knowledge.routes as routes
    with monkeypatch.context() as patch:
        patch.setattr(routes, "KnowledgeService", lambda: knowledge)
        patch.setattr(routes, "engine_for", lambda url: knowledge.engine)
        patch.setattr(routes, "database_url", lambda: "test")
        patch.setattr(knowledge, "close", lambda: None)
        with TestClient(app) as client:
            response = client.post("/documents", files={"file": ("note.txt", b"lunar budget 70", "text/plain")})
            assert response.status_code == 201
            document_id = response.json()["id"]
            assert response.json()["status"] == "ready"
            chunks = client.get(f"/documents/{document_id}/chunks").json()
            assert chunks[0]["filename"] == "note.txt"
            assert chunks[0]["page"] is None
            source = client.get(f"/sources/{chunks[0]['id']}")
            assert source.status_code == 200
            assert source.json()["content"] == chunks[0]["content"]
            assert client.post("/documents", files=[
                ("file", ("a.txt", b"a", "text/plain")),
                ("file", ("b.txt", b"b", "text/plain")),
            ]).status_code == 422
            assert client.post("/documents", files={"file": ("a.txt", b"x" * (6 * 1024 * 1024), "text/plain")}).status_code == 413
            assert client.delete(f"/documents/{document_id}").status_code == 204
            assert client.get(f"/sources/{chunks[0]['id']}").status_code == 404


def test_partial_index_failure_can_be_retried(knowledge, monkeypatch):
    original = knowledge.backend.embed
    monkeypatch.setattr(knowledge.backend, "embed", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("sensitive")))
    with pytest.raises(StoreError) as error:
        knowledge.upload(DEFAULT_KB, "a.txt", "text/plain", b"Lunar budget 70.")
    assert "sensitive" not in error.value.message
    with Session(knowledge.engine) as db:
        document = db.query(Document).one()
        document_id = document.id
        assert document.status == "failed"
    assert knowledge.search("budget") == []
    monkeypatch.setattr(knowledge.backend, "embed", original)
    knowledge.index(DEFAULT_KB, document_id)
    assert knowledge.search("budget")


def test_slow_upload_does_not_block_chat(knowledge, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from fastapi.testclient import TestClient
    import agent_project.main as main
    import agent_project.knowledge.routes as routes

    started, release = Event(), Event()
    original = knowledge.upload

    def slow_upload(*args):
        started.set()
        if not release.wait(10):
            raise TimeoutError("test upload was not released")
        return original(*args)

    monkeypatch.setattr(routes, "KnowledgeService", lambda: knowledge)
    monkeypatch.setattr(knowledge, "close", lambda: None)
    monkeypatch.setattr(knowledge, "upload", slow_upload)
    monkeypatch.setattr(main, "chat_service", lambda *args: "ready")
    with TestClient(main.app) as client, ThreadPoolExecutor(max_workers=2) as pool:
        upload = pool.submit(client.post, "/documents", files={
            "file": ("concurrency.txt", b"lunar budget 70", "text/plain"),
        })
        try:
            assert started.wait(3)
            health = pool.submit(client.get, "/health").result(timeout=3)
            assert health.status_code == 200
            chat = pool.submit(client.post, "/chat", json={"message": "hello"}).result(timeout=3)
            assert chat.status_code == 200
            assert chat.json() == {"answer": "ready"}
            assert not upload.done()
        finally:
            release.set()
        assert upload.result(timeout=5).status_code == 201
