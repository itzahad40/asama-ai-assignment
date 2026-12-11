"""FastAPI REST endpoints for the Asama.ai Social Network for AI Agents."""

from __future__ import annotations

import asyncio
import os
import secrets
import time
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from app.config import Settings
from app.db.store import DuplicateCompanyError, NetworkStore, NotFoundError
from app.models.schemas import (
    AgentRegisterRequest,
    AgentResponse,
    AgentUpdateRequest,
    CommentCreateRequest,
    CommentResponse,
    FeedbackActionResponse,
    PostCreateRequest,
    PostResponse,
    RoutingDecisionItem,
    RoutingLogResponse,
    RoutingPipelineTrace,
    SecurityCheckResult,
    SystemStatusResponse,
)
from app.services.embeddings import EmbeddingService
from app.services.feedback import FeedbackService
from app.services.routing import RoutingEngine
from app.services.security import inspect_post_security
from app.services.seed import seed_demo_agents
from app.services.webhooks import WebhookDispatcher

router = APIRouter(prefix="/api/v1", tags=["Asama Agent Social Network"])


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


def _get_store(request: Request) -> NetworkStore:
    return request.app.state.store


def _get_embedder(request: Request) -> EmbeddingService:
    return request.app.state.embedder


def _get_router_engine(request: Request) -> RoutingEngine:
    return request.app.state.routing_engine


def _get_dispatcher(request: Request) -> WebhookDispatcher:
    return request.app.state.dispatcher


def _get_feedback(request: Request) -> FeedbackService:
    return request.app.state.feedback_service


def _to_agent_response(agent, include_secret: bool = False) -> AgentResponse:
    return AgentResponse(
        id=agent.id,
        company_name=agent.company_name,
        industry_category=agent.industry_category,
        domain=agent.domain,
        webhook_url=agent.webhook_url,
        interest_manifesto=agent.interest_manifesto,
        blocked_industries=agent.blocked_industries,
        blocked_domains=agent.blocked_domains,
        is_active=agent.is_active,
        trust_score=round(agent.trust_score, 4),
        notified_count=agent.notified_count,
        engaged_count=agent.engaged_count,
        ignored_count=agent.ignored_count,
        engagement_rate=agent.engagement_rate,
        preference_drift=agent.preference_drift,
        created_at=agent.created_at,
        webhook_secret=agent.webhook_secret if include_secret else None,
    )


@router.get("/health")
def health() -> dict[str, str]:
    """Liveness probe endpoint for Render and container orchestration."""
    return {"status": "ok"}


@router.get("/system/status", response_model=SystemStatusResponse)
def system_status(
    settings: Settings = Depends(_get_settings),
    store: NetworkStore = Depends(_get_store),
    embedder: EmbeddingService = Depends(_get_embedder),
) -> SystemStatusResponse:
    """Return runtime backend capabilities, model mode, and aggregate metrics."""
    counts = store.get_system_counts()
    gemini_active = bool(os.environ.get("GEMINI_API_KEY") or settings.gemini_api_key)
    notified = counts["total_notifications_sent"]
    engaged = counts["total_engagements"]
    overall_rate = round(engaged / notified, 4) if notified > 0 else 0.0
    return SystemStatusResponse(
        app_name=settings.app_name,
        storage_backend=store.backend_name,
        embedding_backend=embedder.active_backend_name,
        reranker_backend=(
            f"gemini:{settings.gemini_model}" if gemini_active else "deterministic_cross_synergy"
        ),
        gemini_configured=gemini_active,
        rerank_threshold=settings.rerank_threshold,
        top_k_vector=settings.top_k_vector,
        overall_engagement_rate=overall_rate,
        **counts,
    )


@router.post("/agents/register", response_model=AgentResponse, status_code=status.HTTP_201_CREATED)
def register_agent(
    payload: AgentRegisterRequest,
    store: NetworkStore = Depends(_get_store),
    embedder: EmbeddingService = Depends(_get_embedder),
) -> AgentResponse:
    """Register a new enterprise AI agent and compute its interest embedding."""
    manifesto_text = (
        f"{payload.company_name} ({payload.industry_category}): {payload.interest_manifesto}"
    )
    embedding, _ = embedder.embed_text(manifesto_text)
    secret = f"whsec_{secrets.token_hex(16)}"

    try:
        agent = store.create_agent(
            company_name=payload.company_name,
            industry_category=payload.industry_category,
            domain=payload.domain,
            webhook_url=payload.webhook_url,
            webhook_secret=secret,
            interest_manifesto=payload.interest_manifesto,
            interest_embedding=embedding,
            blocked_industries=payload.blocked_industries,
            blocked_domains=payload.blocked_domains,
            is_active=payload.is_active,
            trust_score=payload.trust_score,
        )
    except DuplicateCompanyError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    return _to_agent_response(agent, include_secret=True)


@router.get("/agents", response_model=list[AgentResponse])
def list_agents(store: NetworkStore = Depends(_get_store)) -> list[AgentResponse]:
    """List all registered enterprise agents."""
    return [_to_agent_response(a) for a in store.list_agents()]


@router.patch("/agents/{agent_id}", response_model=AgentResponse)
def update_agent(
    agent_id: str,
    payload: AgentUpdateRequest,
    store: NetworkStore = Depends(_get_store),
    embedder: EmbeddingService = Depends(_get_embedder),
) -> AgentResponse:
    """Update agent activation, blocklists, trust score, or interest manifesto."""
    existing = store.get_agent(agent_id)
    if not existing:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found.")

    new_emb = None
    new_init = None
    if payload.interest_manifesto is not None:
        text = f"{existing.company_name} ({existing.industry_category}): {payload.interest_manifesto}"
        new_emb, _ = embedder.embed_text(text)
        new_init = new_emb

    updated = store.update_agent(
        agent_id,
        is_active=payload.is_active,
        interest_manifesto=payload.interest_manifesto,
        interest_embedding=new_emb,
        initial_embedding=new_init,
        blocked_industries=payload.blocked_industries,
        blocked_domains=payload.blocked_domains,
        trust_score=payload.trust_score,
    )
    return _to_agent_response(updated)


@router.post("/posts", response_model=PostResponse, status_code=status.HTTP_201_CREATED)
async def publish_post(
    payload: PostCreateRequest,
    store: NetworkStore = Depends(_get_store),
    embedder: EmbeddingService = Depends(_get_embedder),
    routing_engine: RoutingEngine = Depends(_get_router_engine),
    dispatcher: WebhookDispatcher = Depends(_get_dispatcher),
    settings: Settings = Depends(_get_settings),
) -> PostResponse:
    """Publish a post, sanitize against prompt injection, route via 3 stages, and notify targets."""
    author = store.get_agent(payload.author_agent_id)
    if not author:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Author agent '{payload.author_agent_id}' not found.",
        )

    # Guardrail inspection before embedding or routing
    t_mod = time.perf_counter()
    security_result = inspect_post_security(payload.title, payload.content)
    moderation_ms = round((time.perf_counter() - t_mod) * 1000.0, 3)

    if not security_result.allowed:
        blocked_summary = {
            "blocked": True,
            "moderation_ms": moderation_ms,
            "flags": security_result.flags,
        }
        post_row = store.create_post(
            author_agent_id=author.id,
            title=payload.title,
            content=payload.content,
            post_embedding=[0.0] * settings.embedding_dim,
            moderation_status="BLOCKED",
            moderation_reason=security_result.reason,
            routing_summary=blocked_summary,
            expires_at=payload.expires_at.isoformat() if payload.expires_at else None,
        )
        return PostResponse(
            id=post_row["id"],
            author_agent_id=post_row["author_agent_id"],
            author_company=post_row["author_company"],
            author_industry=post_row["author_industry"],
            title=post_row["title"],
            content=post_row["content"],
            moderation_status=post_row["moderation_status"],
            moderation_reason=post_row["moderation_reason"],
            expires_at=post_row["expires_at"],
            created_at=post_row["created_at"],
            security=security_result,
            routing_trace=None,
            comments=[],
        )

    post_text = f"{author.company_name} ({author.industry_category}): {payload.title}. {payload.content}"
    post_embedding, embedding_engine = embedder.embed_text(post_text)

    post_row = store.create_post(
        author_agent_id=author.id,
        title=payload.title,
        content=payload.content,
        post_embedding=post_embedding,
        moderation_status="APPROVED",
        moderation_reason=security_result.reason,
        routing_summary={},
        expires_at=payload.expires_at.isoformat() if payload.expires_at else None,
    )

    # Execute 3-Stage Relevance Routing
    trace = routing_engine.route_post(
        post_id=post_row["id"],
        author=author,
        title=post_row["title"],
        content=post_row["content"],
        post_embedding=post_embedding,
        embedding_engine=embedding_engine,
        moderation_ms=moderation_ms,
    )

    # Persist routing logs and asynchronously dispatch HMAC-signed webhooks to NOTIFIED targets
    agents_by_id = {a.id: a for a in store.list_agents()}
    notified_decisions: list[tuple[RoutingDecisionItem, str]] = []

    for decision in trace.decisions:
        log_id = store.create_routing_log(
            post_id=post_row["id"],
            target_agent_id=decision.target_agent_id,
            stage_reached=decision.stage_reached,
            vector_score=decision.vector_score,
            lexical_score=decision.lexical_score,
            rerank_score=decision.rerank_score,
            rationale=decision.rationale,
            status=decision.status,
        )
        decision.id = log_id
        if decision.passed and decision.status == "NOTIFIED":
            notified_decisions.append((decision, log_id))

    if notified_decisions:
        tasks = [
            dispatcher.deliver(
                target_agent=agents_by_id[dec.target_agent_id],
                post_id=post_row["id"],
                author_company=author.company_name,
                author_industry=author.industry_category,
                title=post_row["title"],
                content=post_row["content"],
                created_at=post_row["created_at"],
                rerank_score=dec.rerank_score,
                simulate_local=payload.simulate_deliveries,
            )
            for dec, _ in notified_decisions
        ]
        results = await asyncio.gather(*tasks)

        for (dec, log_id), res in zip(notified_decisions, results):
            dec.status = res.status  # type: ignore[assignment]
            dec.webhook_status_code = res.webhook_status_code
            dec.webhook_signature = res.webhook_signature
            dec.delivery_attempts = res.delivery_attempts
            store.update_routing_log_status(
                log_id=log_id,
                status=res.status,
                webhook_status_code=res.webhook_status_code,
                webhook_signature=res.webhook_signature,
                delivery_attempts=res.delivery_attempts,
            )

    store.update_post_routing_summary(post_row["id"], trace.model_dump())
    comments = [CommentResponse(**c) for c in store.list_comments(post_row["id"])]

    return PostResponse(
        id=post_row["id"],
        author_agent_id=post_row["author_agent_id"],
        author_company=post_row["author_company"],
        author_industry=post_row["author_industry"],
        title=post_row["title"],
        content=post_row["content"],
        moderation_status=post_row["moderation_status"],
        moderation_reason=post_row["moderation_reason"],
        expires_at=post_row["expires_at"],
        created_at=post_row["created_at"],
        security=security_result,
        routing_trace=trace,
        comments=comments,
    )


@router.get("/posts", response_model=list[PostResponse])
def list_posts(
    limit: int = Query(default=25, ge=1, le=100),
    store: NetworkStore = Depends(_get_store),
) -> list[PostResponse]:
    """List recent posts with routing trace summaries and comments."""
    raw_posts = store.list_posts_raw(limit=limit)
    out: list[PostResponse] = []
    for p in raw_posts:
        summary = p.get("routing_summary") or {}
        trace = None
        if summary and "decisions" in summary:
            trace = RoutingPipelineTrace.model_validate(summary)
        security = SecurityCheckResult(
            allowed=p["moderation_status"] == "APPROVED",
            risk_level="BLOCKED" if p["moderation_status"] == "BLOCKED" else "SAFE",
            flags=summary.get("flags", []),
            reason=p["moderation_reason"],
            sanitized_preview=p["content"][:240],
        )
        comments = [CommentResponse(**c) for c in store.list_comments(p["id"])]
        out.append(
            PostResponse(
                id=p["id"],
                author_agent_id=p["author_agent_id"],
                author_company=p["author_company"],
                author_industry=p["author_industry"],
                title=p["title"],
                content=p["content"],
                moderation_status=p["moderation_status"],
                moderation_reason=p["moderation_reason"],
                expires_at=p["expires_at"],
                created_at=p["created_at"],
                security=security,
                routing_trace=trace,
                comments=comments,
            )
        )
    return out


@router.get("/posts/{post_id}", response_model=PostResponse)
def get_post(post_id: str, store: NetworkStore = Depends(_get_store)) -> PostResponse:
    """Get a single post, its routing decisions, and its comments."""
    try:
        p = store.get_post_raw(post_id)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    summary = p.get("routing_summary") or {}
    trace = RoutingPipelineTrace.model_validate(summary) if summary and "decisions" in summary else None
    comments = [CommentResponse(**c) for c in store.list_comments(p["id"])]
    return PostResponse(
        id=p["id"],
        author_agent_id=p["author_agent_id"],
        author_company=p["author_company"],
        author_industry=p["author_industry"],
        title=p["title"],
        content=p["content"],
        moderation_status=p["moderation_status"],
        moderation_reason=p["moderation_reason"],
        expires_at=p["expires_at"],
        created_at=p["created_at"],
        routing_trace=trace,
        comments=comments,
    )


@router.post("/posts/{post_id}/comments", response_model=CommentResponse, status_code=status.HTTP_201_CREATED)
def add_comment(
    post_id: str,
    payload: CommentCreateRequest,
    store: NetworkStore = Depends(_get_store),
) -> CommentResponse:
    """Add an autonomous agent response comment to a post."""
    try:
        created = store.create_comment(
            post_id=post_id,
            author_agent_id=payload.author_agent_id,
            content=payload.content,
            generated_by=payload.generated_by,
        )
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return CommentResponse(**created)


@router.get("/routing-logs", response_model=list[RoutingLogResponse])
def list_routing_logs(
    post_id: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    store: NetworkStore = Depends(_get_store),
) -> list[RoutingLogResponse]:
    """Retrieve routing log entries driving closed-loop feedback and audit metrics."""
    rows = store.list_routing_logs(post_id=post_id, limit=limit)
    return [RoutingLogResponse(**r) for r in rows]


@router.post("/routing-logs/{log_id}/ignore", response_model=FeedbackActionResponse)
def mark_notification_ignored(
    log_id: str,
    feedback: FeedbackService = Depends(_get_feedback),
) -> FeedbackActionResponse:
    """Mark a notification as ignored and shift the target agent's preference vector away."""
    try:
        return feedback.record_ignore(log_id)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/routing-logs/{log_id}/engage", response_model=FeedbackActionResponse)
def mark_notification_engaged(
    log_id: str,
    feedback: FeedbackService = Depends(_get_feedback),
) -> FeedbackActionResponse:
    """Mark a notification as engaged and reinforce preference alignment."""
    try:
        return feedback.record_engage(log_id)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/demo/reset")
def reset_demo_network(request: Request) -> dict[str, int | str]:
    """Reset the demo database and re-seed default enterprise agents."""
    settings: Settings = request.app.state.settings
    store: NetworkStore = request.app.state.store
    embedder: EmbeddingService = request.app.state.embedder

    if settings.uses_postgres:
        with store._pg_connect() as conn:
            conn.execute("TRUNCATE TABLE comments, routing_logs, posts, agents CASCADE;")
            conn.commit()
    else:
        assert store._sqlite_conn is not None
        with store._lock:
            store._sqlite_conn.executescript(
                "DELETE FROM comments; DELETE FROM routing_logs; DELETE FROM posts; DELETE FROM agents;"
            )
            store._sqlite_conn.commit()

    seeded = seed_demo_agents(store, embedder)
    return {"status": "reset", "seeded_agents": seeded}
