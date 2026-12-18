from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Mapping

from .qdrant_vector_store import QdrantVectorStore
from .read_only_vector_store import ReadOnlySQLiteVectorStore


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SQLITE_PATH = PROJECT_ROOT / "data/vector_store/attention.db"
DEFAULT_QDRANT_PATH = PROJECT_ROOT / "data/vector_store/qdrant"
DEFAULT_COLLECTION = "attention_chunks"


@dataclass(frozen=True)
class VectorStoreConfig:
    backend: str = "qdrant"
    sqlite_path: Path = DEFAULT_SQLITE_PATH
    qdrant_mode: str = "local"
    qdrant_path: Path = DEFAULT_QDRANT_PATH
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = DEFAULT_COLLECTION
    qdrant_api_key: str | None = field(default=None, repr=False)
    qdrant_timeout_seconds: int = 30

    def __post_init__(self):
        if self.backend not in {"sqlite", "qdrant"}:
            raise ValueError("VECTOR_STORE_BACKEND must be sqlite or qdrant")
        if self.qdrant_mode not in {"local", "server"}:
            raise ValueError("QDRANT_MODE must be local or server")
        if not self.qdrant_collection:
            raise ValueError("QDRANT_COLLECTION must not be empty")
        if type(self.qdrant_timeout_seconds) is not int or self.qdrant_timeout_seconds <= 0:
            raise ValueError("QDRANT_TIMEOUT_SECONDS must be a positive integer")
        if self.qdrant_mode == "server" and not self.qdrant_url:
            raise ValueError("QDRANT_URL is required in server mode")

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] | None = None) -> "VectorStoreConfig":
        values = os.environ if environ is None else environ
        try:
            timeout = int(values.get("QDRANT_TIMEOUT_SECONDS", "30"))
        except ValueError as exc:
            raise ValueError("QDRANT_TIMEOUT_SECONDS must be a positive integer") from exc
        return cls(
            backend=values.get("VECTOR_STORE_BACKEND", "qdrant").lower(),
            sqlite_path=Path(values.get("SQLITE_VECTOR_STORE_PATH", DEFAULT_SQLITE_PATH)),
            qdrant_mode=values.get("QDRANT_MODE", "local").lower(),
            qdrant_path=Path(values.get("QDRANT_LOCAL_PATH", DEFAULT_QDRANT_PATH)),
            qdrant_url=values.get("QDRANT_URL", "http://127.0.0.1:6333"),
            qdrant_collection=values.get("QDRANT_COLLECTION", DEFAULT_COLLECTION),
            qdrant_api_key=values.get("QDRANT_API_KEY") or None,
            qdrant_timeout_seconds=timeout,
        )


def create_vector_store(config: VectorStoreConfig):
    if config.backend == "sqlite":
        return ReadOnlySQLiteVectorStore(config.sqlite_path)
    if config.qdrant_mode == "local":
        return QdrantVectorStore.local(config.qdrant_path, config.qdrant_collection)
    return QdrantVectorStore.server(
        config.qdrant_url,
        config.qdrant_collection,
        api_key=config.qdrant_api_key,
        timeout=config.qdrant_timeout_seconds,
    )
