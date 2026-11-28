"""Operator-provisioned API access and per-process request limits."""
from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass, field
from hashlib import sha256
import json
import re
from threading import Lock
from time import monotonic

from dotenv import dotenv_values
from os import environ

from .config import ConfigurationError


owner = ContextVar("workspace_owner", default="local")
PUBLIC_PATHS = {"/", "/health", "/ready", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}


@dataclass
class Access:
    keys: dict[bytes, str] = field(repr=False)
    per_minute: int
    chat_concurrency: int
    requests: dict[str, deque] = field(default_factory=dict)
    chats: int = 0
    lock: Lock = field(default_factory=Lock)

    def authenticate(self, header: str) -> str | None:
        scheme, _, key = header.partition(" ")
        if scheme.lower() != "bearer" or not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", key):
            return None
        return self.keys.get(sha256(key.encode("ascii")).digest())

    def acquire(self, user: str, chat: bool) -> int | None:
        """Return a retry delay on rejection, otherwise admit the request."""
        with self.lock:
            current = monotonic()
            recent = self.requests.setdefault(user, deque())
            while recent and recent[0] <= current - 60:
                recent.popleft()
            if len(recent) >= self.per_minute:
                return max(1, int(recent[0] + 60 - current) + 1)
            if chat and self.chats >= self.chat_concurrency:
                return 2
            recent.append(current)
            if chat:
                self.chats += 1
        return None

    def release_chat(self) -> None:
        with self.lock:
            self.chats -= 1


def load_access() -> Access | None:
    values = {**dotenv_values(".env", interpolate=False), **environ}
    mode = values.get("AGENT_ACCESS_MODE", "local")
    raw = values.get("AGENT_ACCESS_KEYS") or ""
    try:
        if mode == "local" and not raw:
            return None
        if mode != "protected":
            raise ValueError
        accounts = json.loads(raw)
        if not isinstance(accounts, dict) or not 1 <= len(accounts) <= 100:
            raise ValueError
        keys = {}
        for user, key in accounts.items():
            if not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", user):
                raise ValueError
            if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", key):
                raise ValueError
            keys[sha256(key.encode("ascii")).digest()] = user
        per_minute = int(values.get("AGENT_REQUESTS_PER_MINUTE") or "120")
        concurrency = int(values.get("AGENT_CHAT_CONCURRENCY") or "4")
        if len(keys) != len(accounts) or not 1 <= per_minute <= 1000 or not 1 <= concurrency <= 32:
            raise ValueError
        return Access(keys, per_minute, concurrency)
    except (ValueError, TypeError, RecursionError):
        raise ConfigurationError("AGENT_ACCESS_MODE、访问密钥或请求限额配置无效。") from None
