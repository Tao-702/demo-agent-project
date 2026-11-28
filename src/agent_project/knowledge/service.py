from pathlib import Path
import subprocess
from uuid import uuid4

from sqlalchemy import select, delete, func
from sqlalchemy.orm import Session
from qdrant_client import models

from ..storage import engine_for, database_url, StoreError
from .models import Document, Chunk, KnowledgeBase, DEFAULT_KB
from .extract import extract, validate_upload
from .backend import Backend, settings
from ..paths import DATA_DIRECTORY
from ..observability import event
from ..access import owner
from .scope import default_kb_id, ensure_default_kb, require_kb, resolve_kb_id
from time import monotonic

STORAGE_ROOT = DATA_DIRECTORY / "documents"


class KnowledgeService:
    def __init__(self, engine=None, backend=None, root=None):
        self.engine = engine if engine is not None else engine_for(database_url())
        self.backend = backend if backend is not None else Backend(settings())
        self.root = (root or STORAGE_ROOT).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def require_doc(self, db, kb_id, document_id, lock=False):
        require_kb(db, kb_id)
        statement = select(Document).where(Document.id == document_id, Document.knowledge_base_id == kb_id)
        if lock:
            statement = statement.with_for_update()
        row = db.scalar(statement)
        if row is None:
            raise StoreError("document_not_found", 404, "文档不存在。")
        return row

    def upload(self, kb_id, filename, mime, data):
        try:
            suffix = validate_upload(filename, mime, data)
            chunks = extract(data, suffix)
        except (ValueError, TimeoutError, subprocess.TimeoutExpired):
            raise StoreError("invalid_document", 422, "文件无效、文本无法抽取或超过限制。") from None
        document_id = str(uuid4())
        ensure_default_kb(self.engine, kb_id)
        with Session(self.engine) as db, db.begin():
            require_kb(db, kb_id)
            db.execute(select(KnowledgeBase).where(KnowledgeBase.id == kb_id).with_for_update())
            count = db.scalar(select(func.count()).select_from(Document).where(Document.knowledge_base_id == kb_id))
            if count >= 100:
                raise StoreError("document_limit", 409, "每个知识库最多保存 100 份文档。")
            db.add(Document(id=document_id, knowledge_base_id=kb_id, filename=filename, suffix=suffix,
                status="pending", generation=str(uuid4()), index_name=self.backend.config.collection))
        try:
            with (self.root / document_id).open("xb") as target:
                target.write(data)
            self.index(kb_id, document_id, chunks)
        except Exception:
            self.mark_failed(document_id)
            raise StoreError("indexing_failed", 503, "索引失败，原文件和失败记录已保留，可重试或删除。") from None
        return document_id

    def replace(self, kb_id, document_id, filename, mime, data):
        try:
            suffix = validate_upload(filename, mime, data)
            extract(data, suffix)
        except (ValueError, subprocess.TimeoutExpired):
            raise StoreError("invalid_document", 422, "替换文件无效或无法提取文本。") from None
        temporary = self.root / str(uuid4())
        try:
            with Session(self.engine) as db, db.begin():
                row = self.require_doc(db, kb_id, document_id, lock=True)
                if row.status == "deleting":
                    raise StoreError("document_deleting", 409, "文档正在删除。")
                row.status = "pending"
            with Session(self.engine) as db, db.begin():
                row = self.require_doc(db, kb_id, document_id, lock=True)
                if row.status == "deleting":
                    raise StoreError("document_deleting", 409, "文档正在删除。")
                temporary.write_bytes(data)
                temporary.replace(self.root / row.id)
                row.filename, row.suffix, row.status = filename, suffix, "pending"
            self.index(kb_id, document_id)
        finally:
            temporary.unlink(missing_ok=True)

    def mark_failed(self, document_id):
        with Session(self.engine) as db, db.begin():
            row = db.get(Document, document_id)
            if row is not None and row.status != "deleting":
                row.status = "failed"
                row.error_code = "indexing_failed"

    def index(self, kb_id, document_id, chunks=None):
        started = monotonic()
        event("index", document_id=document_id, status="running")
        try:
            with Session(self.engine) as db, db.begin():
                row = self.require_doc(db, kb_id, document_id, lock=True)
                if row.status == "deleting":
                    raise StoreError("document_deleting", 409, "文档正在删除。")
                if row.index_name != self.backend.config.collection:
                    raise StoreError("embedding_index_changed", 409, "模型版本或维度已改变，请新建索引文档并删除旧文档。")
                chunks = chunks if chunks is not None else extract((self.root / row.id).read_bytes(), row.suffix)
                self.backend.ensure()
                self.backend.delete(row.index_name, row.id)
                generation = str(uuid4())
                db.execute(delete(Chunk).where(Chunk.document_id == row.id))
                for offset in range(0, len(chunks), 16):
                    batch = chunks[offset:offset + 16]
                    vectors = self.backend.embed([part["content"] for part in batch])
                    points = []
                    for part, vector in zip(batch, vectors):
                        chunk_id = str(uuid4())
                        db.add(Chunk(id=chunk_id, document_id=row.id, generation=generation, **part))
                        points.append(models.PointStruct(id=chunk_id, vector=vector, payload={
                            "document_id": row.id, "knowledge_base_id": kb_id,
                            "owner": owner.get(), "generation": generation,
                        }))
                    self.backend.client.upsert(self.backend.config.collection, points, wait=True)
                row.generation = generation
                row.index_name = self.backend.config.collection
                row.status = "ready"
                row.error_code = None
        except StoreError as error:
            event("index", document_id=document_id, status="error", error_code=error.code,
                  duration_ms=int((monotonic() - started) * 1000))
            raise
        except Exception:
            event("index", document_id=document_id, status="error", error_code="indexing_failed",
                  duration_ms=int((monotonic() - started) * 1000))
            self.mark_failed(document_id)
            raise StoreError("indexing_failed", 503, "索引失败，请检查 Embedding、Qdrant 和原文件状态后重试。") from None
        event("index", document_id=document_id, status="success", chunk_count=len(chunks),
              duration_ms=int((monotonic() - started) * 1000))

    def delete(self, kb_id, document_id):
        # A durable tombstone makes failed cleanup invisible to retrieval and retryable.
        with Session(self.engine) as db, db.begin():
            row = self.require_doc(db, kb_id, document_id, lock=True)
            row.status = "deleting"
        try:
            with Session(self.engine) as db, db.begin():
                row = self.require_doc(db, kb_id, document_id, lock=True)
                self.backend.delete(row.index_name, row.id)
                (self.root / row.id).unlink(missing_ok=True)
                db.execute(delete(Chunk).where(Chunk.document_id == row.id))
                db.delete(row)
        except StoreError:
            raise
        except Exception:
            raise StoreError("document_delete_failed", 503, "删除尚未完成，文档已停止检索，请重试删除。") from None

    def search(self, query, kb_id=DEFAULT_KB):
        started = monotonic()
        kb_id = resolve_kb_id(kb_id)
        try:
            with Session(self.engine) as db:
                if kb_id != default_kb_id() or db.get(KnowledgeBase, kb_id) is not None:
                    require_kb(db, kb_id)
                ready = list(db.scalars(select(Document.id).where(
                    Document.knowledge_base_id == kb_id, Document.status == "ready",
                    Document.index_name == self.backend.config.collection)))
                if not ready:
                    event("retrieval", status="success", hit_count=0,
                          duration_ms=int((monotonic() - started) * 1000))
                    return []
                vector = self.backend.embed([query], query=True)[0]
                hits = self.backend.client.query_points(
                    collection_name=self.backend.config.collection, query=vector, limit=3,
                    score_threshold=self.backend.config.threshold,
                    query_filter=models.Filter(must=[
                        models.FieldCondition(key="knowledge_base_id", match=models.MatchValue(value=kb_id)),
                        models.FieldCondition(key="owner", match=models.MatchValue(value=owner.get())),
                        models.FieldCondition(key="document_id", match=models.MatchAny(any=ready)),
                    ]),
                ).points
            sources = []
            # Re-read authoritative metadata after vector retrieval, including deletion state.
            with Session(self.engine) as db:
                for hit in hits:
                    chunk = db.get(Chunk, str(hit.id))
                    doc = db.get(Document, chunk.document_id) if chunk else None
                    if doc and doc.status == "ready" and doc.knowledge_base_id == kb_id and doc.generation == chunk.generation:
                        sources.append({
                            "id": chunk.id, "document_id": doc.id, "filename": doc.filename,
                            "page": chunk.page, "position": chunk.position, "content": chunk.content,
                        })
            event("retrieval", status="success", hit_count=len(sources),
                  duration_ms=int((monotonic() - started) * 1000))
            return sources
        except StoreError as error:
            event("retrieval", status="error", error_code=error.code,
                  duration_ms=int((monotonic() - started) * 1000))
            raise
        except Exception:
            event("retrieval", status="error", error_code="knowledge_search_failed",
                  duration_ms=int((monotonic() - started) * 1000))
            raise StoreError("knowledge_search_failed", 503, "知识库检索失败，请检查 Embedding 和 Qdrant。") from None

    def close(self):
        self.backend.close()
