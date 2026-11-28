import hashlib
import math
from dataclasses import dataclass, field
from functools import lru_cache
from threading import Lock
from os import environ
from dotenv import dotenv_values
from pydantic import AnyHttpUrl, TypeAdapter
from qdrant_client import QdrantClient, models
from ..storage import StoreError


@dataclass
class KnowledgeSettings:
    model: str
    version: str
    dimensions: int
    qdrant_url: str
    qdrant_key: str | None = field(repr=False)
    threshold: float = 0.3
    device: str = "cuda"

    @property
    def collection(self):
        identity = f"sentence-transformers|{self.model}|{self.version}|{self.dimensions}|query-prefix-v1"
        return "knowledge_" + hashlib.sha256(identity.encode()).hexdigest()[:24]


def settings():
    values = {**dotenv_values(".env", interpolate=False), **environ}
    try:
        def required(name):
            value = values.get(name)
            if not value:
                raise ValueError
            return value
        def url(name):
            parsed = TypeAdapter(AnyHttpUrl).validate_python(required(name))
            if parsed.username or parsed.password or parsed.query or parsed.fragment:
                raise ValueError
            return str(parsed)
        config = KnowledgeSettings(
            required("EMBEDDING_MODEL"), required("EMBEDDING_MODEL_VERSION"),
            int(required("EMBEDDING_DIMENSIONS")), url("QDRANT_URL"),
            values.get("QDRANT_API_KEY") or None,
            float(values.get("KNOWLEDGE_SCORE_THRESHOLD") or "0.3"),
            values.get("EMBEDDING_DEVICE") or "cuda",
        )
        if not 1 <= config.dimensions <= 8192 or not 0 <= config.threshold <= 1:
            raise ValueError
        if config.device not in ("cuda", "cpu"):
            raise ValueError
        if len(config.version) != 40 or any(c not in "0123456789abcdef" for c in config.version):
            raise ValueError
        return config
    except (ValueError, TypeError):
        raise StoreError("knowledge_configuration_error", 503, "请检查本地 Embedding 模型、固定版本、维度、设备和 Qdrant 配置。") from None


MODEL_LOCK = Lock()


@lru_cache(maxsize=1)
def load_model(model, revision, device):
    import torch
    from sentence_transformers import SentenceTransformer
    if device == "cuda" and not torch.cuda.is_available():
        raise StoreError("embedding_device_unavailable", 503, "CUDA 不可用，请检查 GPU 环境或显式设置 EMBEDDING_DEVICE=cpu。")
    from .download_model import MODEL_DIRECTORY, MODEL_ID, REVISION
    if model != MODEL_ID or revision != REVISION:
        raise StoreError("embedding_model_unsupported", 503, "当前本地模型加载器只支持已固定版本的 BGE small zh v1.5。")
    if not (MODEL_DIRECTORY / "model.safetensors").is_file():
        raise StoreError("embedding_model_missing", 503, "请先运行本地模型下载命令。")
    return SentenceTransformer(str(MODEL_DIRECTORY), device=device, trust_remote_code=False, local_files_only=True)


class Backend:
    def __init__(self, config, vector_client=None, embed=None):
        self.config = config
        self.client = vector_client or QdrantClient(
            url=config.qdrant_url, api_key=config.qdrant_key, timeout=15,
        )
        self.embed_override = embed

    def embed(self, texts, query=False):
        if self.embed_override:
            vectors = self.embed_override(texts)
        else:
            inputs = ["为这个句子生成表示以用于检索相关文章：" + text for text in texts] if query else texts
            with MODEL_LOCK:
                model = load_model(self.config.model, self.config.version, self.config.device)
                vectors = model.encode(inputs, batch_size=16, normalize_embeddings=True,
                                       show_progress_bar=False).tolist()
        if len(vectors) != len(texts) or any(
            len(vector) != self.config.dimensions
            or not all(math.isfinite(number) for number in vector)
            or not any(vector)
            for vector in vectors
        ):
            raise ValueError("Embedding 向量维度或数值无效。")
        return vectors

    def ensure(self):
        name = self.config.collection
        if not self.client.collection_exists(name):
            try:
                self.client.create_collection(name, vectors_config=models.VectorParams(
                    size=self.config.dimensions, distance=models.Distance.COSINE))
            except Exception:
                if not self.client.collection_exists(name):
                    raise
        vectors = self.client.get_collection(name).config.params.vectors
        if vectors.size != self.config.dimensions or vectors.distance != models.Distance.COSINE:
            raise ValueError("索引维度或距离类型不匹配。")

    def delete(self, collection, document_id):
        if self.client.collection_exists(collection):
            self.client.delete(collection, models.FilterSelector(filter=models.Filter(must=[
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
            ])), wait=True)

    def close(self):
        self.client.close()
