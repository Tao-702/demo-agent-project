"""Allowlisted structured events: never serialize prompts, arguments or exceptions."""
import json
import logging
import re
from contextvars import ContextVar
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from os import environ
from dotenv import dotenv_values

request_id = ContextVar("request_id", default=None)
session_id = ContextVar("session_id", default=None)
logger = logging.getLogger("agent_project.events")
FIELDS = {
    "status", "error_code", "duration_ms", "route", "method", "http_status",
    "model", "prompt_tokens", "completion_tokens", "estimated_cost",
    "tool_name", "document_id", "chunk_count", "hit_count", "session_id",
}


def configure_logging():
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for name in ("httpx", "httpcore", "openai", "qdrant_client"):
        logging.getLogger(name).disabled = True
        logging.getLogger(name).setLevel(logging.CRITICAL + 1)


def event(name, **fields):
    record = {"time": datetime.now(timezone.utc).isoformat(), "event": name,
              "request_id": request_id.get(), "session_id": session_id.get()}
    record.update({key: value for key, value in fields.items() if key in FIELDS})
    logger.info(json.dumps(record, ensure_ascii=False, allow_nan=False))


def model_label(model):
    return model if re.fullmatch(r"[A-Za-z0-9_./:-]{1,100}", model) else "configured-model"


def estimated_cost(prompt_tokens, completion_tokens):
    """Optional estimate in configured currency; never invent pricing."""
    if prompt_tokens is None or completion_tokens is None:
        return None
    try:
        values = {**dotenv_values(".env", interpolate=False), **environ}
        rates = [Decimal(values[name]) for name in (
            "LLM_INPUT_PRICE_PER_MILLION", "LLM_OUTPUT_PRICE_PER_MILLION")]
        if any(not value.is_finite() or not 0 <= value <= 1_000_000_000 for value in rates):
            return None
        return str((prompt_tokens * rates[0] + completion_tokens * rates[1]) / 1_000_000)
    except (KeyError, InvalidOperation, ValueError, TypeError):
        return None
