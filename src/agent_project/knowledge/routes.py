from uuid import UUID, uuid4
from datetime import datetime
from typing import Annotated
from fastapi import APIRouter, UploadFile, File, Query, Response, Request, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session
from ..storage import database_url, engine_for, StoreError
from ..access import owner
from .models import Document, KnowledgeBase, DEFAULT_KB
from .models import Chunk
from .scope import current_source, default_kb_id, require_kb, resolve_kb_id
from .service import KnowledgeService
from .extract import MAX_FILE_BYTES

router = APIRouter()


async def single_upload(request: Request):
    form = await request.form()
    if len(form.multi_items()) != 1 or form.multi_items()[0][0] != "file":
        raise StoreError("upload_count_invalid", 422, "每次请求仅允许上传一个 file 字段。")


class KnowledgeCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class KnowledgeView(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    name: str


class DocumentView(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    knowledge_base_id: UUID
    filename: str
    status: str
    created_at: datetime
    error_code: str | None


@router.post("/knowledge-bases", response_model=KnowledgeView, status_code=201)
def create_knowledge_base(body: KnowledgeCreate):
    with Session(engine_for(database_url()), expire_on_commit=False) as db, db.begin():
        row = KnowledgeBase(id=str(uuid4()), name=body.name, owner=owner.get())
        db.add(row)
    return row


@router.get("/documents", response_model=list[DocumentView])
def list_documents(knowledge_base_id: UUID = UUID(DEFAULT_KB),
                   offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=100)):
    kb_id = resolve_kb_id(knowledge_base_id)
    with Session(engine_for(database_url())) as db:
        if kb_id == default_kb_id() and db.get(KnowledgeBase, kb_id) is None:
            return []
        require_kb(db, kb_id)
        return list(db.scalars(select(Document).where(Document.knowledge_base_id == kb_id)
            .order_by(Document.created_at, Document.id).offset(offset).limit(limit)))


@router.post("/documents", response_model=DocumentView, status_code=201, dependencies=[Depends(single_upload)])
def upload_document(file: Annotated[UploadFile, File()], knowledge_base_id: UUID = UUID(DEFAULT_KB)):
    data = file.file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise StoreError("file_too_large", 413, "文件大小超过 5 MiB。")
    service = KnowledgeService()
    try:
        document_id = service.upload(resolve_kb_id(knowledge_base_id), file.filename, file.content_type, data)
        with Session(service.engine) as db:
            return DocumentView.model_validate(db.get(Document, document_id))
    finally:
        service.close()


@router.post("/documents/{document_id}/reindex", status_code=204)
def reindex_document(document_id: UUID, knowledge_base_id: UUID = UUID(DEFAULT_KB)):
    service = KnowledgeService()
    try:
        service.index(resolve_kb_id(knowledge_base_id), str(document_id))
        return Response(status_code=204)
    finally:
        service.close()


@router.put("/documents/{document_id}", status_code=204, dependencies=[Depends(single_upload)])
def replace_document(document_id: UUID, file: Annotated[UploadFile, File()],
                     knowledge_base_id: UUID = UUID(DEFAULT_KB)):
    data = file.file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise StoreError("file_too_large", 413, "文件大小超过 5 MiB。")
    service = KnowledgeService()
    try:
        service.replace(resolve_kb_id(knowledge_base_id), str(document_id), file.filename, file.content_type, data)
        return Response(status_code=204)
    finally:
        service.close()


@router.get("/documents/{document_id}/chunks")
def document_chunks(document_id: UUID, knowledge_base_id: UUID = UUID(DEFAULT_KB)):
    kb_id = resolve_kb_id(knowledge_base_id)
    with Session(engine_for(database_url())) as db:
        require_kb(db, kb_id)
        row = db.get(Document, str(document_id))
        if row is None or row.knowledge_base_id != kb_id:
            raise StoreError("document_not_found", 404, "文档不存在。")
        return [{"id": chunk.id, "filename": row.filename, "page": chunk.page,
                 "position": chunk.position, "content": chunk.content}
                for chunk in db.scalars(select(Chunk).where(Chunk.document_id == row.id,
                    Chunk.generation == row.generation).order_by(Chunk.position))]


@router.get("/sources/{chunk_id}")
def source_detail(chunk_id: UUID, knowledge_base_id: UUID = UUID(DEFAULT_KB)):
    kb_id = resolve_kb_id(knowledge_base_id)
    with Session(engine_for(database_url())) as db:
        source = current_source(db, kb_id, str(chunk_id))
        if source is None:
            raise StoreError("source_not_found", 404, "来源已删除、更新或暂时不可用。")
        return source


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: UUID, knowledge_base_id: UUID = UUID(DEFAULT_KB)):
    service = KnowledgeService()
    try:
        service.delete(resolve_kb_id(knowledge_base_id), str(document_id))
        return Response(status_code=204)
    finally:
        service.close()
