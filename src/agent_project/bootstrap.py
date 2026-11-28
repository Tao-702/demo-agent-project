"""Bounded dependency readiness and migrations before serving HTTP."""
import os
import sys
from time import sleep, monotonic

from alembic import command
from alembic.config import Config
from sqlalchemy import text
from qdrant_client import QdrantClient

from .storage import database_url, engine_for
from .access import load_access
from .config import ConfigurationError


class StartupError(RuntimeError):
    pass


def wait_for_dependencies(attempts=30, delay=2):
    deadline = monotonic() + 90
    for attempt in range(attempts):
        dependency = "database"
        try:
            with engine_for(database_url()).connect() as connection:
                connection.execute(text("SELECT 1"))
            dependency = "qdrant"
            client = QdrantClient(url=os.environ["QDRANT_URL"],
                                 api_key=os.environ.get("QDRANT_API_KEY") or None,
                                 timeout=3, check_compatibility=False)
            try:
                client.get_collections()
            finally:
                client.close()
            return
        except Exception:
            if attempt + 1 == attempts or monotonic() >= deadline:
                raise StartupError(dependency + "_not_ready") from None
            sleep(delay)


def main():
    from .observability import configure_logging, event
    configure_logging()
    try:
        load_access()
    except ConfigurationError:
        event("startup", status="error", error_code="access_configuration_error")
        return 1
    try:
        wait_for_dependencies()
    except StartupError as error:
        event("startup", status="error", error_code=str(error))
        return 1
    try:
        command.upgrade(Config("alembic.ini"), "head")
    except Exception:
        event("startup", status="error", error_code="migration_failed")
        return 1
    event("startup", status="success")
    os.execv(sys.executable, [sys.executable, "-m", "uvicorn", "agent_project.main:app",
                             "--host", "0.0.0.0", "--port", "8000", "--no-access-log"])


if __name__ == "__main__":
    sys.exit(main())
