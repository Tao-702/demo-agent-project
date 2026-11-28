from qdrant_client import QdrantClient
from sqlalchemy import select

from .config import load_settings
from .knowledge.backend import settings
from .knowledge.download_model import MODEL_DIRECTORY, MODEL_ID, REVISION
from .knowledge.models import KnowledgeBase
from .observability import event
from .storage import Conversation, database_url, engine_for


def check_readiness():
    check = "database"
    try:
        with engine_for(database_url()).connect() as connection:
            connection.execute(select(Conversation.owner).limit(1))
            connection.execute(select(KnowledgeBase.id).limit(1))
        check = "model_configuration"
        load_settings()
        config = settings()
        if config.model != MODEL_ID or config.version != REVISION:
            raise ValueError
        if not (MODEL_DIRECTORY / "model.safetensors").is_file():
            raise FileNotFoundError
        check = "qdrant"
        client = QdrantClient(url=config.qdrant_url, api_key=config.qdrant_key,
                             timeout=3, check_compatibility=False)
        try:
            client.get_collections()
        finally:
            client.close()
        return True
    except Exception:
        event("readiness", status="error", error_code=check + "_not_ready")
        return False
