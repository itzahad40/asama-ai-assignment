"""Configuration settings for the Linux Hardware Q&A Assistant."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
ROOT_ENV = PACKAGE_ROOT.parent / ".env"
LOCAL_ENV = PACKAGE_ROOT / ".env"


class HwSettings(BaseSettings):
    """Runtime settings for LLM provider, execution timeout, and fixture simulation."""

    model_config = SettingsConfigDict(
        env_file=[str(ROOT_ENV), str(LOCAL_ENV)],
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    llm_provider: Literal["ollama", "gemini", "deterministic"] = Field(
        default="ollama", validation_alias="HW_LLM_PROVIDER"
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434", validation_alias="OLLAMA_BASE_URL"
    )
    ollama_model: str = Field(default="qwen2.5:3b", validation_alias="OLLAMA_MODEL")

    gemini_api_key: Optional[str] = Field(default=None, validation_alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.8-flash", validation_alias="GEMINI_MODEL")

    command_timeout_seconds: float = Field(default=5.0, ge=1.0, le=30.0)
    fixture_dir: Optional[str] = Field(default=None, validation_alias="HW_FIXTURE_DIR")
    simulate_no_root: bool = Field(default=False, validation_alias="HW_SIMULATE_NO_ROOT")
