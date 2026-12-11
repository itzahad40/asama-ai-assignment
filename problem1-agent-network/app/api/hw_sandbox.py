"""Read-only Problem 2 Linux Hardware Q&A Sandbox bridge for unified live showcase."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.config import get_settings

router = APIRouter(prefix="/api/v1/hw-sandbox", tags=["Problem 2 Sandbox"])


class HwQuestionRequest(BaseModel):
    """Natural-language hardware question or adversarial command test."""

    question: str = Field(..., min_length=2, max_length=1000)
    session_id: str = Field(default="web-sandbox", min_length=1, max_length=64)
    simulate_missing_dmidecode: bool = Field(default=False)
    use_gemini: bool = Field(default=True)


class HwToolCallTrace(BaseModel):
    """Executed allow-listed tool trace item."""

    tool_name: str
    args: dict[str, Any]
    command_executed: list[str]
    status: str
    from_cache: bool
    output: dict[str, Any]


class HwQuestionResponse(BaseModel):
    """Structured answer grounded in deterministic Linux fixture telemetry."""

    answer: str
    provider_used: str
    blocked_security_violation: bool
    security_reason: str = ""
    tool_calls: list[HwToolCallTrace] = Field(default_factory=list)
    cached_tools: list[str] = Field(default_factory=list)
    mode: str = "sandbox_fixture_linux_laptop"


_SANDBOX_SESSIONS: dict[str, Any] = {}


def _load_hw_modules():
    """Import problem2-linux-hw-assistant modules directly without duplicating logic."""
    repo_root = Path(__file__).resolve().parents[3]
    hw_src = repo_root / "problem2-linux-hw-assistant" / "src"
    if hw_src.exists() and str(hw_src) not in sys.path:
        sys.path.insert(0, str(hw_src))

    from hw_assistant.agent import HardwareQAAgent
    from hw_assistant.config import HwSettings

    fixture_dir = repo_root / "problem2-linux-hw-assistant" / "fixtures" / "sample_laptop"
    return HardwareQAAgent, HwSettings, fixture_dir


@router.post("/ask", response_model=HwQuestionResponse)
def ask_hw_sandbox(payload: HwQuestionRequest) -> HwQuestionResponse:
    """Answer Linux hardware Q&A using Problem 2's allow-listed engine in safe fixture mode."""
    settings = get_settings()
    try:
        HardwareQAAgent, HwSettings, fixture_dir = _load_hw_modules()
    except Exception as exc:
        return HwQuestionResponse(
            answer=f"Problem 2 engine unavailable in this standalone path: {exc}",
            provider_used="unavailable",
            blocked_security_violation=False,
        )

    session_key = f"{payload.session_id}:{int(payload.simulate_missing_dmidecode)}"
    agent = _SANDBOX_SESSIONS.get(session_key)
    if agent is None:
        gemini_key = os.environ.get("GEMINI_API_KEY") or settings.gemini_api_key
        provider = "gemini" if (payload.use_gemini and gemini_key) else "deterministic"
        hw_settings = HwSettings(
            llm_provider=provider,
            gemini_api_key=gemini_key,
            gemini_model=settings.gemini_model,
            fixture_dir=str(fixture_dir),
            simulate_no_root=payload.simulate_missing_dmidecode,
        )
        agent = HardwareQAAgent(hw_settings)
        _SANDBOX_SESSIONS[session_key] = agent

    result = agent.ask(payload.question)
    return HwQuestionResponse(
        answer=result.answer,
        provider_used=result.provider_used,
        blocked_security_violation=result.blocked_security_violation,
        security_reason=result.security_reason,
        tool_calls=[
            HwToolCallTrace(
                tool_name=t.tool_name,
                args=t.args,
                command_executed=t.command_executed,
                status=t.status,
                from_cache=t.from_cache,
                output=t.output,
            )
            for t in result.tool_calls
        ],
        cached_tools=sorted(agent.memory.hardware_cache.keys()),
    )


@router.post("/reset")
def reset_hw_sandbox(session_id: str = "web-sandbox") -> dict[str, str]:
    """Clear sandbox multi-turn session cache."""
    for suffix in ("0", "1"):
        _SANDBOX_SESSIONS.pop(f"{session_id}:{suffix}", None)
    return {"status": "reset", "session_id": session_id}
