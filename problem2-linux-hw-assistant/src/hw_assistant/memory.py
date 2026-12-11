"""Multi-turn conversation buffer and gathered hardware telemetry cache."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ConversationTurn:
    """Single user or assistant turn stored in session memory."""

    role: str  # "user" | "assistant"
    content: str
    tools_invoked: list[str] = field(default_factory=list)


class SessionMemory:
    """Maintains multi-turn conversation history and cached hardware JSON payloads."""

    def __init__(self, max_turns: int = 12) -> None:
        self.max_turns = max_turns
        self.history: list[ConversationTurn] = []
        self.hardware_cache: dict[str, dict[str, Any]] = {}

    def add_turn(self, role: str, content: str, tools_invoked: Optional[list[str]] = None) -> None:
        self.history.append(
            ConversationTurn(
                role=role,
                content=content,
                tools_invoked=list(tools_invoked or []),
            )
        )
        if len(self.history) > self.max_turns:
            self.history = self.history[-self.max_turns :]

    def get_cached(self, cache_key: str) -> Optional[dict[str, Any]]:
        return self.hardware_cache.get(cache_key)

    def put_cached(self, cache_key: str, data: dict[str, Any]) -> None:
        self.hardware_cache[cache_key] = data

    def clear_cache(self) -> None:
        self.hardware_cache.clear()
        self.history.clear()

    def recent_context_summary(self) -> str:
        """Return compact summary of prior turns and cached hardware domains."""
        parts: list[str] = []
        if self.hardware_cache:
            parts.append(f"Cached hardware inspections: {', '.join(sorted(self.hardware_cache))}")
        if self.history:
            recent = self.history[-6:]
            convo = "\n".join(f"{t.role.upper()}: {t.content}" for t in recent)
            parts.append(f"Recent conversation:\n{convo}")
        return "\n\n".join(parts)
