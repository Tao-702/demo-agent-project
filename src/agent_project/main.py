from typing import Annotated, Literal
from contextlib import asynccontextmanager
from uuid import UUID
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from uuid import uuid4
from .observability import configure_logging, event, request_id, session_id as log_session_id

from fastapi import FastAPI, Header, HTTPException, Query, Response, Request
from fastapi.responses import JSONResponse
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator, field_serializer
from .storage import StoreError, get_repository, database_url, engine_for
from .access import PUBLIC_PATHS, load_access, owner
from .service import chat_service
from .knowledge.routes import router as knowledge_router
from .knowledge.limits import UploadLimit
from .knowledge.scope import default_kb_id, require_kb, resolve_kb_id
from .readiness import check_readiness

from .agent import ToolLimitError
from .config import ConfigurationError
from .llm import MAX_RESPONSE_CHARACTERS, LLMError, LLMTimeoutError

class ErrorResponse(BaseModel):
    code: str
    detail: str | list[dict]


@asynccontextmanager
async def lifespan(app):
    app.state.access = load_access()
    try:
        yield
    finally:
        del app.state.access


app = FastAPI(title="Agent Project", lifespan=lifespan, responses={
    status: {"model": ErrorResponse}
    for status in (404, 409, 422, 500, 502, 503, 504)
})

MessageText = Annotated[str, StringConstraints(min_length=1, max_length=4000, pattern=r"\S")]
configure_logging()
app.add_middleware(UploadLimit)


class HealthResponse(BaseModel):
    status: str


class HistoryMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: MessageText


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: MessageText
    history: list[HistoryMessage] = Field(default_factory=list, max_length=12)
    session_id: UUID | None = None
    knowledge_base_id: UUID | None = None

    @model_validator(mode="after")
    def validate_history_source(self):
        if self.session_id and self.history:
            raise ValueError("使用 session_id 时不能同时传入 history。")
        return self


class SourceView(BaseModel):
    id: UUID
    document_id: UUID
    filename: str
    page: int | None
    position: int
    content: str


class ChatResponse(BaseModel):
    answer: str = Field(min_length=1, max_length=MAX_RESPONSE_CHARACTERS)
    sources: list[SourceView] = Field(default_factory=list)


@app.get("/health")
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.get("/ready", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
def ready(response: Response) -> HealthResponse:
    if not check_readiness():
        response.status_code = 503
        return HealthResponse(status="unavailable")
    return HealthResponse(status="ready")


@app.get("/access")
def access_info(request: Request) -> dict[str, bool]:
    return {"protected": getattr(request.app.state, "access", None) is not None}


@app.post("/chat", response_model_exclude_defaults=True)
def chat(request: ChatRequest, http_request: Request,
         idempotency_key: Annotated[UUID | None, Header()] = None) -> ChatResponse:
    http_request.state.session_id = str(request.session_id) if request.session_id else None
    log_session_id.set(http_request.state.session_id)
    history = [(item.role, item.content) for item in request.history]
    try:
        session_id = str(request.session_id) if request.session_id else None
        knowledge_base_id = resolve_kb_id(request.knowledge_base_id)
        if knowledge_base_id != default_kb_id():
            with Session(engine_for(database_url())) as db:
                require_kb(db, knowledge_base_id)
        sources = []
        answer = chat_service(request.message, history, session_id,
                              get_repository() if session_id else None,
                              knowledge_base_id,
                              sources, str(idempotency_key) if idempotency_key else None)
    except ConfigurationError as error:
        http_request.state.error_code = "configuration_error"
        raise HTTPException(status_code=503, detail=str(error)) from None
    except LLMTimeoutError as error:
        http_request.state.error_code = error.code
        raise HTTPException(status_code=504, detail=str(error)) from None
    except (LLMError, ToolLimitError) as error:
        http_request.state.error_code = getattr(error, "code", "tool_limit")
        raise HTTPException(status_code=502, detail=str(error)) from None
    return ChatResponse(answer=answer, sources=sources)


class SessionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(default="新会话", min_length=1, max_length=200)


class SessionView(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    title: str
    created_at: datetime
    updated_at: datetime

    @field_serializer("created_at", "updated_at")
    def utc_timestamp(self, value):
        return value.replace(tzinfo=timezone.utc).isoformat()


class MessageView(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime

    @field_serializer("created_at")
    def utc_timestamp(self, value):
        return value.replace(tzinfo=timezone.utc).isoformat()


@app.post("/sessions", response_model=SessionView, status_code=201)
def create_session(body: SessionCreate):
    return get_repository().create(body.title)


@app.get("/sessions", response_model=list[SessionView])
def list_sessions(offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=100)):
    return get_repository().list(offset, limit)


@app.get("/sessions/{session_id}/messages", response_model=list[MessageView])
def list_messages(session_id: UUID, offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=100)):
    return get_repository().messages(str(session_id), offset, limit)


@app.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: UUID):
    get_repository().delete(str(session_id))
    return Response(status_code=204)


@app.exception_handler(StoreError)
async def store_error(request, error):
    request.state.error_code = error.code
    return JSONResponse(status_code=error.status, content={"code": error.code, "detail": error.message})


@app.exception_handler(SQLAlchemyError)
async def database_error(request, error):
    request.state.error_code = "database_unavailable"
    return JSONResponse(status_code=503, content={"code": "database_unavailable", "detail": "数据库操作失败，请检查连接与迁移状态。"})


@app.exception_handler(StarletteHTTPException)
async def http_error(request, error):
    codes = {503: "configuration_error", 504: "model_timeout", 502: "agent_error"}
    if not getattr(request.state, "error_code", None):
        request.state.error_code = codes.get(error.status_code, "http_error")
    return JSONResponse(status_code=error.status_code, content={
        "code": codes.get(error.status_code, "http_error"), "detail": error.detail,
    })


@app.exception_handler(RequestValidationError)
async def validation_error(request, error):
    request.state.error_code = "validation_error"
    return JSONResponse(status_code=422, content={"code": "validation_error", "detail": [
        {"loc": list(item["loc"]), "type": item["type"], "msg": item["msg"]}
        for item in error.errors()
    ]})


@app.middleware("http")
async def internal_errors(request: Request, call_next):
    token = request_id.set(str(uuid4()))
    started = monotonic()
    try:
        response = await dispatch_request(request, call_next)
    except Exception:
        request.state.error_code = "internal_error"
        response = JSONResponse(status_code=500, content={"code": "internal_error", "detail": "内部错误，请稍后重试。"})
    try:
        response.headers["X-Request-ID"] = request_id.get()
        route = request.scope.get("route")
        logged_session = getattr(request.state, "session_id", None)
        if logged_session is None and "session_id" in request.path_params:
            try:
                logged_session = str(UUID(str(request.path_params["session_id"])))
            except ValueError:
                pass
        event("http", route=getattr(route, "path", "unmatched"), method=request.method,
              session_id=logged_session,
              http_status=response.status_code, duration_ms=int((monotonic() - started) * 1000),
              error_code=getattr(request.state, "error_code", None) or (
                  "request_too_large" if response.status_code == 413 else None))
        return response
    finally:
        request_id.reset(token)


async def dispatch_request(request, call_next):
    path = request.url.path
    if path in PUBLIC_PATHS or path.startswith("/static/"):
        return await call_next(request)
    try:
        access = request.app.state.access
    except AttributeError:
        if load_access() is not None:
            raise RuntimeError("Protected access requires the ASGI lifespan.")
        access = None
    if access is None:
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response
    user = access.authenticate(request.headers.get("Authorization", ""))
    if user is None:
        request.state.error_code = "authentication_required"
        return JSONResponse(status_code=401,
                            content={"code": "authentication_required", "detail": "请输入有效的工作区访问密钥。"},
                            headers={"WWW-Authenticate": "Bearer", "Cache-Control": "no-store"})
    chat = request.method == "POST" and path.rstrip("/") == "/chat"
    retry_after = access.acquire(user, chat)
    if retry_after is not None:
        request.state.error_code = "rate_limited"
        return JSONResponse(status_code=429, content={"code": "rate_limited", "detail": "请求过多，请稍后重试。"},
                            headers={"Retry-After": str(retry_after), "Cache-Control": "no-store"})
    scope = owner.set(user)
    try:
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response
    finally:
        owner.reset(scope)
        if chat:
            access.release_chat()


app.include_router(knowledge_router)

STATIC_DIRECTORY = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIRECTORY), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIRECTORY / "index.html", headers={
        "Cache-Control": "no-cache",
        "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
        "X-Content-Type-Options": "nosniff",
    })
