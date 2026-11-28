from uuid import NAMESPACE_URL, uuid5

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..access import owner
from ..storage import StoreError
from .models import Chunk, DEFAULT_KB, Document, KnowledgeBase


def default_kb_id():
    workspace = owner.get()
    if workspace == "local":
        return DEFAULT_KB
    return str(uuid5(NAMESPACE_URL, "agent-project/default-knowledge-base/" + workspace))


def resolve_kb_id(value):
    if value is None or str(value) == DEFAULT_KB:
        return default_kb_id()
    return str(value)


def require_kb(db, kb_id):
    row = db.get(KnowledgeBase, kb_id)
    if row is None or row.owner != owner.get():
        raise StoreError("knowledge_base_not_found", 404, "知识库不存在。")
    return row


def ensure_default_kb(engine, kb_id):
    if owner.get() == "local" or kb_id != default_kb_id():
        return
    try:
        with Session(engine) as db, db.begin():
            if db.get(KnowledgeBase, kb_id) is None:
                db.add(KnowledgeBase(id=kb_id, name="Default", owner=owner.get()))
    except IntegrityError:
        # Concurrent first uploads may both attempt to create the same workspace.
        with Session(engine) as db:
            require_kb(db, kb_id)


def current_source(db, kb_id, chunk_id):
    kb = db.get(KnowledgeBase, kb_id)
    if kb is None or kb.owner != owner.get():
        return None
    chunk = db.get(Chunk, chunk_id)
    document = db.get(Document, chunk.document_id) if chunk else None
    if (document is None or document.knowledge_base_id != kb_id or document.status != "ready"
            or chunk.generation != document.generation):
        return None
    return {
        "id": chunk.id, "document_id": document.id, "filename": document.filename,
        "page": chunk.page, "position": chunk.position, "content": chunk.content,
    }
