"""Isolated HMAC-SHA256 webhook dispatcher with exponential backoff and circuit breaker."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Optional

import httpx

from app.config import Settings
from app.db.store import AgentRecord, NetworkStore
from app.services.agent_runtime import AutonomousAgentRuntime
from app.services.security import (
    build_safe_agent_envelope,
    sign_webhook_payload,
    verify_webhook_signature,
)


@dataclass
class CircuitState:
    """Tracks consecutive delivery failures per target URL."""

    consecutive_failures: int = 0
    open_until_ts: float = 0.0


@dataclass
class DeliveryResult:
    """Outcome of delivering a routed notification to a single target agent."""

    status: str  # NOTIFIED | ENGAGED | FAILED
    webhook_status_code: Optional[int]
    webhook_signature: str
    delivery_attempts: int
    comment_created: Optional[dict] = None


class WebhookDispatcher:
    """Delivers HMAC-signed post notifications with retries and circuit breaking."""

    def __init__(
        self,
        settings: Settings,
        store: NetworkStore,
        agent_runtime: AutonomousAgentRuntime,
    ) -> None:
        self.settings = settings
        self.store = store
        self.agent_runtime = agent_runtime
        self._circuits: dict[str, CircuitState] = {}

    def _is_circuit_open(self, url: str) -> bool:
        state = self._circuits.get(url)
        if not state:
            return False
        if state.open_until_ts > time.time():
            return True
        if state.open_until_ts > 0:
            # Half-open reset after cooldown
            state.consecutive_failures = 0
            state.open_until_ts = 0.0
        return False

    def _record_success(self, url: str) -> None:
        self._circuits[url] = CircuitState()

    def _record_failure(self, url: str) -> None:
        state = self._circuits.setdefault(url, CircuitState())
        state.consecutive_failures += 1
        if state.consecutive_failures >= 3:
            state.open_until_ts = time.time() + 60.0

    async def deliver(
        self,
        *,
        target_agent: AgentRecord,
        post_id: str,
        author_company: str,
        author_industry: str,
        title: str,
        content: str,
        created_at: str,
        rerank_score: float,
        simulate_local: bool = True,
    ) -> DeliveryResult:
        """Sign and deliver webhook payload to target agent."""
        envelope = build_safe_agent_envelope(
            post_id=post_id,
            author_company=author_company,
            author_industry=author_industry,
            title=title,
            content=content,
            created_at=created_at,
            rerank_score=rerank_score,
        )
        body_bytes = json.dumps(envelope, separators=(",", ":"), sort_keys=True).encode("utf-8")
        timestamp = str(int(time.time()))
        signing_secret = target_agent.webhook_secret or self.settings.webhook_signing_secret
        signature = sign_webhook_payload(signing_secret, timestamp, body_bytes)

        # Local / simulated enterprise agents run inside the isolated sandbox receiver
        if target_agent.webhook_url.startswith("local://"):
            verified = verify_webhook_signature(signing_secret, signature, body_bytes)
            if not verified:
                return DeliveryResult(
                    status="FAILED",
                    webhook_status_code=401,
                    webhook_signature=signature,
                    delivery_attempts=1,
                )

            comment_row = None
            final_status = "NOTIFIED"
            if simulate_local and self.settings.auto_simulate_local_agents:
                decision = await asyncio.to_thread(
                    self.agent_runtime.evaluate_and_respond,
                    target_agent=target_agent,
                    post_id=post_id,
                    author_company=author_company,
                    author_industry=author_industry,
                    title=title,
                    content=content,
                    created_at=created_at,
                    rerank_score=rerank_score,
                )
                if decision.should_engage and decision.comment.strip():
                    generated_by = (
                        f"gemini:{self.settings.gemini_model}"
                        if self.agent_runtime._active_gemini_key()
                        else "autonomous_agent_simulator"
                    )
                    comment_row = self.store.create_comment(
                        post_id=post_id,
                        author_agent_id=target_agent.id,
                        content=decision.comment.strip(),
                        generated_by=generated_by,
                    )
                    final_status = "ENGAGED"

            return DeliveryResult(
                status=final_status,
                webhook_status_code=200,
                webhook_signature=signature,
                delivery_attempts=1,
                comment_created=comment_row,
            )

        # Real HTTP/HTTPS external webhook delivery with circuit breaker + exponential backoff
        if self._is_circuit_open(target_agent.webhook_url):
            return DeliveryResult(
                status="FAILED",
                webhook_status_code=503,
                webhook_signature=signature,
                delivery_attempts=0,
            )

        headers = {
            "Content-Type": "application/json",
            "X-Asama-Event": "post.routed",
            "X-Asama-Signature": signature,
            "X-Asama-Target-Agent": target_agent.id,
        }

        last_status: Optional[int] = None
        attempts = 0
        max_attempts = 1 + self.settings.webhook_max_retries

        async with httpx.AsyncClient(timeout=self.settings.webhook_timeout_seconds) as client:
            for attempt in range(max_attempts):
                attempts = attempt + 1
                try:
                    resp = await client.post(
                        target_agent.webhook_url, content=body_bytes, headers=headers
                    )
                    last_status = resp.status_code
                    if 200 <= resp.status_code < 300:
                        self._record_success(target_agent.webhook_url)
                        return DeliveryResult(
                            status="NOTIFIED",
                            webhook_status_code=resp.status_code,
                            webhook_signature=signature,
                            delivery_attempts=attempts,
                        )
                except Exception:
                    last_status = None

                if attempt + 1 < max_attempts:
                    await asyncio.sleep(0.25 * (2**attempt))

        self._record_failure(target_agent.webhook_url)
        return DeliveryResult(
            status="FAILED",
            webhook_status_code=last_status,
            webhook_signature=signature,
            delivery_attempts=attempts,
        )
