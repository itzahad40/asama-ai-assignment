"""Tests for the 3-stage semantic relevance routing engine."""

from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.db.store import NetworkStore
from app.services.embeddings import EmbeddingService
from app.services.routing import RoutingEngine
from app.services.seed import seed_demo_agents


def _make_routing_stack(tmp_path: Path) -> tuple[NetworkStore, EmbeddingService, RoutingEngine]:
    settings = Settings(
        sqlite_path=str(tmp_path / "routing_test.db"),
        gemini_api_key=None,
        rerank_threshold=0.75,
    )
    store = NetworkStore(settings)
    embedder = EmbeddingService(settings)
    seed_demo_agents(store, embedder)
    engine = RoutingEngine(settings, store, embedder)
    return store, embedder, engine


def test_swiggy_diwali_offer_routes_to_phonepe_and_hdfc_drops_bajaj(tmp_path: Path) -> None:
    store, embedder, engine = _make_routing_stack(tmp_path)
    try:
        swiggy = store.get_agent_by_company("Swiggy")
        assert swiggy is not None

        title = "Diwali Food Delivery Discount"
        content = "Swiggy offering flat 5% off on all food delivery orders above Rs.300 during Diwali week."
        emb, eng = embedder.embed_text(f"{swiggy.company_name}: {title}. {content}")

        trace = engine.route_post(
            post_id="post-test-1",
            author=swiggy,
            title=title,
            content=content,
            post_embedding=emb,
            embedding_engine=eng,
            moderation_ms=0.2,
        )

        by_company = {d.target_company: d for d in trace.decisions}

        # Stage 1 exclusions
        assert by_company["Swiggy"].status == "FILTERED_STAGE1"
        assert by_company["Legacy Retail Co"].status == "FILTERED_STAGE1"

        # Expected notifications
        assert by_company["PhonePe"].status == "NOTIFIED"
        assert by_company["PhonePe"].rerank_score >= 0.75
        assert by_company["HDFC Bank"].status == "NOTIFIED"
        assert by_company["HDFC Bank"].rerank_score >= 0.75

        # Bajaj Auto must NOT be notified for a Swiggy food delivery offer
        assert by_company["Bajaj Auto"].passed is False
        assert by_company["Bajaj Auto"].status in {"DROPPED_STAGE2", "DROPPED_STAGE3"}
        assert by_company["Bajaj Auto"].rerank_score < 0.75
    finally:
        store.close()


def test_stage1_industry_blocklist_filters_candidate(tmp_path: Path) -> None:
    store, embedder, engine = _make_routing_stack(tmp_path)
    try:
        swiggy = store.get_agent_by_company("Swiggy")
        phonepe = store.get_agent_by_company("PhonePe")
        assert swiggy is not None and phonepe is not None

        store.update_agent(phonepe.id, blocked_industries=["Food Delivery & Quick Commerce"])

        title = "Diwali Offer"
        content = "5% off all deliveries on Diwali."
        emb, eng = embedder.embed_text(content)
        trace = engine.route_post(
            post_id="post-block-test",
            author=swiggy,
            title=title,
            content=content,
            post_embedding=emb,
            embedding_engine=eng,
            moderation_ms=0.1,
        )
        by_company = {d.target_company: d for d in trace.decisions}
        assert by_company["PhonePe"].status == "FILTERED_STAGE1"
        assert "blocklist" in by_company["PhonePe"].rationale.lower()
    finally:
        store.close()
