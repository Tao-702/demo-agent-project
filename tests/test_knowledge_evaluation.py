import json
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from agent_project.storage import Base
from agent_project.knowledge.backend import Backend, KnowledgeSettings, settings
from agent_project.knowledge.models import KnowledgeBase, DEFAULT_KB
from agent_project.knowledge.service import KnowledgeService
from test_knowledge import text_pdf

DATA = json.loads((Path(__file__).parent / "fixtures/knowledge_eval.json").read_text())


@pytest.fixture(scope="module")
def evaluation_service(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("knowledge_eval")
    engine = create_engine("sqlite:///" + str(root / "eval.db"))
    Base.metadata.create_all(engine)
    with Session(engine) as db, db.begin():
        db.add(KnowledgeBase(id=DEFAULT_KB, owner="local", name="evaluation"))
    collection_id = "evaluation_" + uuid4().hex
    class EvaluationSettings(KnowledgeSettings):
        @property
        def collection(self):
            return collection_id
    config = EvaluationSettings(**asdict(settings()))
    client = (
        QdrantClient(url=config.qdrant_url, api_key=config.qdrant_key)
        if request.config.getoption("--run-qdrant-integration") else QdrantClient(":memory:")
    )
    service = KnowledgeService(engine, Backend(config, client), root / "documents")
    try:
        corpus = DATA["corpus"]
        service.upload(DEFAULT_KB, "course.txt", "text/plain", corpus["text"].encode())
        service.upload(DEFAULT_KB, "environment.md", "text/markdown", corpus["markdown"].encode())
        service.upload(DEFAULT_KB, "assessment.pdf", "application/pdf", text_pdf(corpus["pdf"]))
        yield service
    finally:
        if client.collection_exists(collection_id):
            client.delete_collection(collection_id)
        service.close()
        engine.dispose()


@pytest.mark.local_embedding
@pytest.mark.parametrize("case", DATA["cases"], ids=lambda case: f"{case['id']}-{case['category']}")
def test_retrieval_evaluation(evaluation_service, case):
    sources = evaluation_service.search(case["question"])
    if case["category"] == "unknown":
        # Similar material may be retrieved; it must not contain an invented answer.
        assert all(source["content"] in DATA["corpus"]["text"] or
                   source["content"] in DATA["corpus"]["markdown"] or
                   source["content"] in DATA["corpus"]["pdf"] for source in sources)
        return
    assert set(case["sources"]) <= {source["filename"] for source in sources}
    if case["category"] == "page":
        assert any(source["filename"] == "assessment.pdf" and source["page"] == 1 for source in sources)
