import pytest
from sqlalchemy.engine import URL
from agent_project import bootstrap
from agent_project.storage import database_url


def test_container_database_url_escapes_password(monkeypatch):
    monkeypatch.setenv("DATABASE_HOST", "mysql")
    monkeypatch.setenv("MYSQL_USER", "test")
    monkeypatch.setenv("MYSQL_PASSWORD", "p@ss:/word#%")
    monkeypatch.setenv("MYSQL_DATABASE", "test")
    url = database_url()
    assert isinstance(url, URL)
    assert url.host == "mysql"
    assert url.password == "p@ss:/word#%"
    assert "p@ss" not in str(url)


def test_dependency_retries_are_bounded(monkeypatch):
    calls, delays = [], []
    def unavailable():
        calls.append(1)
        raise RuntimeError("private connection details")
    monkeypatch.setattr(bootstrap, "database_url", unavailable)
    monkeypatch.setattr(bootstrap, "sleep", delays.append)
    with pytest.raises(RuntimeError, match="^database_not_ready$"):
        bootstrap.wait_for_dependencies(attempts=3, delay=0.01)
    assert len(calls) == 3
    assert delays == [0.01, 0.01]


def test_ready_dependencies_close_qdrant_without_context_manager(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    closed = []
    monkeypatch.setenv("QDRANT_URL", "http://qdrant:6333")
    monkeypatch.setattr(bootstrap, "database_url", lambda: "test")
    connection = SimpleNamespace(execute=lambda statement: None)
    monkeypatch.setattr(bootstrap, "engine_for", lambda url: SimpleNamespace(
        connect=lambda: nullcontext(connection)))
    # QdrantClient has close(), but does not implement __enter__/__exit__.
    monkeypatch.setattr(bootstrap, "QdrantClient", lambda **kwargs: SimpleNamespace(
        get_collections=lambda: [], close=lambda: closed.append(True)))
    bootstrap.wait_for_dependencies(attempts=1)
    assert closed == [True]
