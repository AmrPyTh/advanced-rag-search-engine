from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Callable

from fastapi import Request
from starlette.concurrency import run_in_threadpool

from src.context import ContextConfig
from src.generation import GenerationConfig, create_generation_provider
from src.prompting import PromptConfig
from src.rag import RAGPipelineConfig, compose_rag_pipeline
from src.retrieval.factory import create_retrieval_service
from src.retrieval.vector_store_factory import VectorStoreConfig, create_vector_store

from .config import APISettings
from .exception_handlers import APIError


class RAGExecutor:
    """Serialize calls to one reusable synchronous pipeline off the event loop."""

    def __init__(self, service, *, concurrency_limit: int = 1) -> None:
        if concurrency_limit != 1:
            raise ValueError("the shared pipeline is only validated for serialized access")
        self.service = service
        self._semaphore = asyncio.Semaphore(concurrency_limit)

    async def ask(self, question: str, mode: str):
        async with self._semaphore:
            return await run_in_threadpool(self.service.ask, question, mode)

    async def close(self) -> None:
        close = getattr(self.service, "close", None)
        if close is not None:
            await run_in_threadpool(close)


def build_production_service(settings: APISettings):
    database_path = Path(settings.database_path).resolve()
    if settings.vector_store_backend == "sqlite" and not database_path.is_file():
        raise FileNotFoundError("configured vector store is unavailable")
    # The retrieval factories already use local_files_only; these flags make the
    # process-wide intent explicit without changing production retrieval logic.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    provider = create_generation_provider(GenerationConfig(
        model=settings.model,
        api_key=os.environ.get("GEMINI_API_KEY", ""),
        default_timeout_seconds=settings.provider_timeout_seconds,
    ))
    config = RAGPipelineConfig(
        settings.retrieval_result_limit,
        ContextConfig(
            max_evidence_items=settings.maximum_context_items,
            context_token_budget=settings.context_token_budget,
            application_input_token_budget=settings.full_input_token_budget,
            output_token_allowance=settings.maximum_output_tokens,
        ),
        PromptConfig(
            application_input_token_budget=settings.full_input_token_budget,
            max_output_tokens=settings.maximum_output_tokens,
            thinking_level=settings.thinking_level,
            timeout_seconds=settings.provider_timeout_seconds,
        ),
    )
    vector_config = VectorStoreConfig(
        backend=settings.vector_store_backend,
        sqlite_path=database_path,
        qdrant_mode=settings.qdrant_mode,
        qdrant_path=settings.qdrant_path,
        qdrant_url=settings.qdrant_url,
        qdrant_collection=settings.qdrant_collection,
        qdrant_api_key=os.environ.get("QDRANT_API_KEY") or None,
    )
    store = create_vector_store(vector_config)
    retrieval = create_retrieval_service(database_path, vector_store=store)
    return compose_rag_pipeline(retrieval, provider, config)


def get_executor(request: Request) -> RAGExecutor:
    executor = getattr(request.app.state, "rag_executor", None)
    if executor is None or not getattr(request.app.state, "ready", False):
        raise APIError(503, "service_not_ready", "The local RAG service is not ready.", True)
    return executor


ServiceFactory = Callable[[APISettings], object]
