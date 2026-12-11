"""FastAPI application entry point wiring services, demo seeding, and frontend assets."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.hw_sandbox import router as hw_sandbox_router
from app.api.routes import router as api_router
from app.config import Settings, get_settings
from app.db.store import NetworkStore
from app.services.agent_runtime import AutonomousAgentRuntime
from app.services.embeddings import EmbeddingService
from app.services.feedback import FeedbackService
from app.services.routing import RoutingEngine
from app.services.seed import seed_demo_agents
from app.services.webhooks import WebhookDispatcher


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Construct and configure the FastAPI application."""
    settings = custom_settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = NetworkStore(settings)
        embedder = EmbeddingService(settings)
        routing_engine = RoutingEngine(settings, store, embedder)
        agent_runtime = AutonomousAgentRuntime(settings)
        dispatcher = WebhookDispatcher(settings, store, agent_runtime)
        feedback_service = FeedbackService(settings, store)

        app.state.settings = settings
        app.state.store = store
        app.state.embedder = embedder
        app.state.routing_engine = routing_engine
        app.state.agent_runtime = agent_runtime
        app.state.dispatcher = dispatcher
        app.state.feedback_service = feedback_service

        seed_demo_agents(store, embedder)
        try:
            yield
        finally:
            store.close()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="B2B AI Agent Social Network with 3-Stage Semantic Relevance Routing",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)
    app.include_router(hw_sandbox_router)

    static_dir = Path(__file__).resolve().parent / "static"
    assets_dir = static_dir / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/", include_in_schema=False)
    def serve_index():
        index_path = static_dir / "index.html"
        if index_path.exists():
            return FileResponse(str(index_path))
        return {
            "message": "Asama.ai Agent Network API is running. Visit /docs for OpenAPI UI."
        }

    return app


app = create_app()
