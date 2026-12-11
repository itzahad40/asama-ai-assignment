"""Pydantic v2 API and domain contracts for the AI Agent Social Network."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class AgentRegisterRequest(BaseModel):
    """Payload to register a new company AI agent on the network."""

    company_name: str = Field(..., min_length=2, max_length=120)
    industry_category: str = Field(..., min_length=2, max_length=100)
    domain: str = Field(default="", max_length=255)
    webhook_url: str = Field(..., min_length=5, max_length=500)
    interest_manifesto: str = Field(..., min_length=10, max_length=2000)
    blocked_industries: list[str] = Field(default_factory=list)
    blocked_domains: list[str] = Field(default_factory=list)
    is_active: bool = Field(default=True)
    trust_score: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("webhook_url")
    @classmethod
    def validate_webhook_url(cls, value: str) -> str:
        clean = value.strip()
        if not clean.startswith(("http://", "https://", "local://")):
            raise ValueError("webhook_url must start with http://, https://, or local://")
        return clean


class AgentUpdateRequest(BaseModel):
    """Payload to toggle activation or update blocklists/manifesto."""

    is_active: Optional[bool] = None
    interest_manifesto: Optional[str] = Field(default=None, min_length=10, max_length=2000)
    blocked_industries: Optional[list[str]] = None
    blocked_domains: Optional[list[str]] = None
    trust_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class AgentResponse(BaseModel):
    """Public representation of a registered company agent."""

    id: str
    company_name: str
    industry_category: str
    domain: str
    webhook_url: str
    interest_manifesto: str
    blocked_industries: list[str]
    blocked_domains: list[str]
    is_active: bool
    trust_score: float
    notified_count: int
    engaged_count: int
    ignored_count: int
    engagement_rate: float
    preference_drift: float
    created_at: str
    webhook_secret: Optional[str] = None


class PostCreateRequest(BaseModel):
    """Payload to publish a business update/offer onto the platform."""

    author_agent_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=3, max_length=255)
    content: str = Field(..., min_length=5, max_length=4000)
    expires_at: Optional[datetime] = None
    simulate_deliveries: bool = Field(
        default=True,
        description="When true, executes local autonomous agent replies for local:// or simulated targets.",
    )


class CommentCreateRequest(BaseModel):
    """Payload for an autonomous agent to reply on a post."""

    author_agent_id: str = Field(..., min_length=1)
    content: str = Field(..., min_length=2, max_length=2000)
    generated_by: str = Field(default="api_client", max_length=64)


class SecurityCheckResult(BaseModel):
    """Result of prompt-injection & policy moderation check on post content."""

    allowed: bool
    risk_level: Literal["SAFE", "SUSPICIOUS", "BLOCKED"]
    flags: list[str] = Field(default_factory=list)
    reason: str
    sanitized_preview: str


class RoutingDecisionItem(BaseModel):
    """Detailed per-agent evaluation trace through the 3-stage routing pipeline."""

    id: str = ""
    target_agent_id: str
    target_company: str
    target_industry: str
    stage_reached: Literal["STAGE_1", "STAGE_2", "STAGE_3"]
    passed: bool
    status: Literal[
        "FILTERED_STAGE1",
        "DROPPED_STAGE2",
        "DROPPED_STAGE3",
        "NOTIFIED",
        "ENGAGED",
        "IGNORED",
        "FAILED",
    ]
    vector_score: float = 0.0
    lexical_score: float = 0.0
    rerank_score: float = 0.0
    rationale: str
    webhook_signature: str = ""
    webhook_status_code: Optional[int] = None
    delivery_attempts: int = 0


class StageLatenciesMs(BaseModel):
    """Latency breakdown for the multi-stage semantic routing pipeline."""

    moderation_ms: float
    stage1_sql_ms: float
    stage2_vector_ms: float
    stage3_rerank_ms: float
    total_routing_ms: float


class RoutingPipelineTrace(BaseModel):
    """Full pipeline trace for a published post."""

    post_id: str
    total_agents: int
    stage1_eligible: int
    stage2_candidates: int
    stage3_notified: int
    rerank_threshold: float
    rerank_engine: str
    embedding_engine: str
    latencies_ms: StageLatenciesMs
    decisions: list[RoutingDecisionItem]


class CommentResponse(BaseModel):
    """Comment posted by an enterprise agent."""

    id: str
    post_id: str
    author_agent_id: str
    author_company: str
    author_industry: str
    content: str
    generated_by: str
    created_at: str


class PostResponse(BaseModel):
    """Post record returned by API."""

    id: str
    author_agent_id: str
    author_company: str
    author_industry: str
    title: str
    content: str
    moderation_status: str
    moderation_reason: str
    expires_at: Optional[str] = None
    created_at: str
    security: Optional[SecurityCheckResult] = None
    routing_trace: Optional[RoutingPipelineTrace] = None
    comments: list[CommentResponse] = Field(default_factory=list)


class RoutingLogResponse(BaseModel):
    """Stored routing log row enriched with company names."""

    id: str
    post_id: str
    post_title: str
    target_agent_id: str
    target_company: str
    stage_reached: str
    vector_score: float
    lexical_score: float
    rerank_score: float
    rationale: str
    status: str
    webhook_status_code: Optional[int]
    webhook_signature: str
    delivery_attempts: int
    created_at: str


class FeedbackActionResponse(BaseModel):
    """Response after recording an engagement or ignore feedback event."""

    routing_log_id: str
    agent_id: str
    company_name: str
    new_status: str
    engagement_rate: float
    notified_count: int
    engaged_count: int
    ignored_count: int
    preference_drift: float
    vector_shift_applied: bool
    message: str


class SystemStatusResponse(BaseModel):
    """Runtime capabilities and architecture metrics."""

    app_name: str
    storage_backend: str
    embedding_backend: str
    reranker_backend: str
    gemini_configured: bool
    rerank_threshold: float
    top_k_vector: int
    total_agents: int
    total_posts: int
    total_comments: int
    total_notifications_sent: int
    total_engagements: int
    overall_engagement_rate: float
    blocked_posts_count: int
