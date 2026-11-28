from contextlib import contextmanager
from hashlib import sha256
import json
from threading import Lock

from sqlalchemy.orm import Session

from .agent import Agent
from .access import owner
from .config import load_settings
from .knowledge.scope import current_source
from .llm import LLMClient, create_client
from .storage import ChatReceipt, StoreError


def context_window(history):
    selected = []
    remaining = 12000
    for role, text in reversed(history[-12:]):
        if len(text) > remaining:
            break
        selected.append((role, text))
        remaining -= len(text)
    selected.reverse()
    while selected and selected[0][0] != "user":
        selected.pop(0)
    return selected


_active_keys = set()
_key_lock = Lock()


@contextmanager
def claim_key(session_id, key):
    identifier = (owner.get(), session_id, key)
    with _key_lock:
        if identifier in _active_keys:
            raise StoreError("chat_in_progress", 409, "该请求仍在处理，请稍后用同一请求密钥重试。")
        _active_keys.add(identifier)
    try:
        yield
    finally:
        with _key_lock:
            _active_keys.remove(identifier)


def chat_service(message, history, session_id=None, repository=None, knowledge_base_id=None,
                 sources=None, idempotency_key=None):
    if idempotency_key is None:
        return generate_turn(message, history, session_id, repository, knowledge_base_id, sources)
    if session_id is None:
        raise StoreError("session_required", 422, "使用 Idempotency-Key 时必须提供 session_id。")
    fingerprint = sha256(json.dumps([message, knowledge_base_id], ensure_ascii=False).encode()).hexdigest()
    with claim_key(session_id, idempotency_key):
        saved = repository.receipt(session_id, idempotency_key)
        if saved is not None:
            if saved.fingerprint != fingerprint:
                raise StoreError("idempotency_conflict", 409, "该请求密钥已用于不同的消息或知识库。")
            if sources is not None:
                with Session(repository.engine) as db:
                    for chunk_id in json.loads(saved.source_ids):
                        source = current_source(db, knowledge_base_id, chunk_id)
                        if source is not None:
                            sources.append(source)
            return saved.answer
        receipt = ChatReceipt(session_id=session_id, key=idempotency_key, fingerprint=fingerprint)
        return generate_turn(message, history, session_id, repository, knowledge_base_id, sources, receipt)


def generate_turn(message, history, session_id, repository, knowledge_base_id, sources, receipt=None):
    revision = None
    if session_id is not None:
        revision, history = repository.context(session_id)
    settings = load_settings()
    with create_client(settings) as client:
        agent = Agent(LLMClient(client, settings.model))
        if knowledge_base_id is not None:
            agent.knowledge_base_id = knowledge_base_id
        answer = agent.run(message, context_window(history))
        if sources is not None:
            sources.extend(agent.sources)
    if session_id is not None:
        if receipt is None:
            repository.save_turn(session_id, revision, message, answer, agent.tool_events)
        else:
            receipt.answer = answer
            receipt.source_ids = json.dumps([source["id"] for source in agent.sources])
            repository.save_turn(session_id, revision, message, answer, agent.tool_events, receipt=receipt)
    return answer
