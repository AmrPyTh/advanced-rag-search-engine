from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from .config import APISettings
from .dependencies import RAGExecutor, ServiceFactory, build_production_service
from .exception_handlers import install_exception_handlers
from .routes import router


def create_app(
    settings: APISettings | None = None,
    *,
    service_factory: ServiceFactory | None = None,
) -> FastAPI:
    selected = settings or APISettings.from_environment()
    factory = service_factory or build_production_service

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = selected
        app.state.ready = False
        app.state.rag_executor = None
        app.state.startup_failure = None
        try:
            service = factory(selected)
            app.state.rag_executor = RAGExecutor(
                service, concurrency_limit=selected.max_concurrent_queries,
            )
            app.state.ready = True
        except Exception as exc:
            # Persist only the exception class; messages can contain paths or
            # provider details and are intentionally not exposed.
            app.state.startup_failure = type(exc).__name__
        yield
        executor = app.state.rag_executor
        if executor is not None:
            await executor.close()
        app.state.ready = False
        app.state.rag_executor = None

    app = FastAPI(
        title=selected.app_name,
        version=selected.api_version,
        description=(
            "Local-development API for the validated RAG pipeline. "
            "It is not configured for unrestricted public exposure."
        ),
        lifespan=lifespan,
    )
    app.state.settings = selected
    app.state.ready = False
    app.state.rag_executor = None
    app.include_router(router)
    install_exception_handlers(app)
    return app


app = create_app()
