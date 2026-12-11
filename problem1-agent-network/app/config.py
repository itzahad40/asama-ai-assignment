"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent
ROOT_ENV = BASE_DIR.parent / ".env"
LOCAL_ENV = BASE_DIR / ".env"


def _default_sqlite_path() -> str:
    if os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
        return str(Path(tempfile.gettempdir()) / "asama_agent_network.db")
    return str(BASE_DIR / "data" / "agent_network.db")


class Settings(BaseSettings):
    """Runtime settings for Problem 1 Agent Network."""

    model_config = SettingsConfigDict(
        env_file=[str(ROOT_ENV), str(LOCAL_ENV)],
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Asama.ai — Social Network for AI Agents"
    app_version: str = "1.0.0"

    # Database: PostgreSQL+pgvector URL or fallback SQLite path
    database_url: Optional[str] = Field(default=None)
    sqlite_path: str = Field(default_factory=_default_sqlite_path)

    # Gemini API configuration
    gemini_api_key: Optional[str] = Field(default=None)
    gemini_model: str = Field(default="gemini-3.8-flash")
    gemini_embed_model: str = Field(default="gemini-embedding-001")
    embedding_dim: int = Field(default=1536, ge=128, le=3072)

    # 3-stage routing hyperparameters
    top_k_vector: int = Field(default=50, ge=1, le=500)
    rerank_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    min_trust_score: float = Field(default=0.30, ge=0.0, le=1.0)

    # Webhook & autonomous response runtime
    webhook_signing_secret: str = Field(default="asama-dev-hmac-secret-change-in-prod")
    webhook_timeout_seconds: float = Field(default=5.0, ge=0.5, le=30.0)
    webhook_max_retries: int = Field(default=2, ge=0, le=5)
    auto_simulate_local_agents: bool = Field(default=True)
    negative_feedback_alpha: float = Field(default=0.20, ge=0.01, le=0.5)

    @property
    def uses_postgres(self) -> bool:
        """Return True when DATABASE_URL configures PostgreSQL."""
        return bool(
            self.database_url
            and self.database_url.strip().lower().startswith(("postgres://", "postgresql://"))
        )

    @property
    def gemini_enabled(self) -> bool:
        """Return True when a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key and self.gemini_api_key.strip())


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
