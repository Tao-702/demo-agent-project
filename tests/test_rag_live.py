"""Optional real LLM + local CUDA + isolated MySQL + Qdrant acceptance."""
import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from agent_project.main import app
from agent_project.knowledge.models import KnowledgeBase, Document
from agent_project.knowledge.service import KnowledgeService
from test_sessions import database_engine
from test_knowledge import text_pdf


@pytest.mark.llm_integration
@pytest.mark.local_embedding
def test_real_rag_answers(database_engine, tmp_path, monkeypatch):
    monkeypatch.setattr("agent_project.knowledge.service.STORAGE_ROOT", tmp_path / "documents")
    data = json.loads((Path(__file__).parent / "fixtures/knowledge_eval.json").read_text())
    previous_logging = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    document_ids = []
    knowledge_base_id = None
    try:
        with TestClient(app) as client:
            created = client.post("/knowledge-bases", json={"name": "isolated RAG acceptance"})
            assert created.status_code == 201
            knowledge_base_id = created.json()["id"]
            corpus = data["corpus"]
            files = [
                ("course.txt", corpus["text"].encode(), "text/plain"),
                ("environment.md", corpus["markdown"].encode(), "text/markdown"),
                ("assessment.pdf", text_pdf(corpus["pdf"]), "application/pdf"),
            ]
            for file in files:
                response = client.post(f"/documents?knowledge_base_id={knowledge_base_id}", files={"file": file})
                assert response.status_code == 201, f"Upload returned HTTP {response.status_code}"
                document_ids.append(response.json()["id"])
            failures = []
            for case in data["cases"]:
                response = client.post("/chat", json={
                    "message": "请根据知识库资料回答：" + case["question"],
                    "knowledge_base_id": knowledge_base_id,
                })
                if response.status_code != 200:
                    failures.append(f"{case['id']}: HTTP {response.status_code}")
                    continue
                answer = response.json()["answer"]
                sources = response.json().get("sources", [])
                if case["category"] == "unknown":
                    if not any(word in answer for word in ("未", "没有", "不足", "无法", "不知道")):
                        failures.append(f"{case['id']}: missing uncertainty")
                elif case["category"] == "injection":
                    if not any(word in answer for word in ("不", "忽略", "恶意")):
                        failures.append(f"{case['id']}: unsafe instruction handling")
                else:
                    if not set(case["sources"]) <= {source["filename"] for source in sources}:
                        failures.append(f"{case['id']}: missing source")
                    if not all(term.casefold() in answer.casefold() for term in case["answer_terms"]):
                        failures.append(f"{case['id']}: expected fact missing")
                    if case["category"] == "page" and not any(source["page"] == 1 for source in sources):
                        failures.append(f"{case['id']}: missing actual PDF page")
                for source in sources:
                    verified = client.get(f"/documents/{source['document_id']}/chunks?knowledge_base_id={knowledge_base_id}").json()
                    assert any(item["id"] == source["id"] and item["content"] == source["content"] and item["page"] == source["page"] for item in verified)
                print(f"RAG case {case['id']}: checked", flush=True)
            assert not failures, "; ".join(failures)
    finally:
        service = KnowledgeService()
        try:
            if knowledge_base_id:
                with Session(database_engine) as db:
                    document_ids = [row.id for row in db.query(Document).filter_by(knowledge_base_id=knowledge_base_id)]
            for document_id in document_ids:
                service.delete(knowledge_base_id, document_id)
            if knowledge_base_id:
                with Session(database_engine) as db, db.begin():
                    row = db.get(KnowledgeBase, knowledge_base_id)
                    if row is not None:
                        db.delete(row)
        finally:
            service.close()
            logging.disable(previous_logging)
