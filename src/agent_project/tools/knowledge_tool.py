from pydantic import BaseModel, ConfigDict, Field
from ..knowledge.models import DEFAULT_KB


class SearchArguments(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    query: str = Field(min_length=1, max_length=1000)


def search_knowledge(query: str):
    from ..knowledge.service import KnowledgeService
    service = KnowledgeService()
    try:
        return service.search(query, DEFAULT_KB)
    finally:
        service.close()
