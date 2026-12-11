"""Tests for closed-loop feedback learning and vector drift updates."""

from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.db.store import NetworkStore
from app.services.embeddings import EmbeddingService, cosine_similarity
from app.services.feedback import FeedbackService
from app.services.routing import RoutingEngine
from app.services.seed import seed_demo_agents


def test_negative_feedback_shifts_embedding_away_from_ignored_topic(tmp_path: Path) -> None:
    settings = Settings(
        sqlite_path=str(tmp_path / "feedback.db"),
        gemini_api_key=None,
        negative_feedback_alpha=0.25,
    )
    store = NetworkStore(settings)
    embedder = EmbeddingService(settings)
    seed_demo_agents(store, embedder)
    engine = RoutingEngine(settings, store, embedder)
    feedback = FeedbackService(settings, store)

    try:
        swiggy = store.get_agent_by_company("Swiggy")
        phonepe = store.get_agent_by_company("PhonePe")
        assert swiggy is not None and phonepe is not None

        post_text = "Swiggy: Diwali Food Delivery Discount 5% off deliveries"
        post_emb, emb_engine = embedder.embed_text(post_text)
        post = store.create_post(
            author_agent_id=swiggy.id,
            title="Diwali Food Delivery Discount",
            content="5% off all deliveries on Diwali.",
            post_embedding=post_emb,
            moderation_status="APPROVED",
            moderation_reason="OK",
            routing_summary={},
        )

        sim_before = cosine_similarity(post_emb, phonepe.interest_embedding)

        trace = engine.route_post(
            post_id=post["id"],
            author=swiggy,
            title=post["title"],
            content=post["content"],
            post_embedding=post_emb,
            embedding_engine=emb_engine,
            moderation_ms=0.1,
        )
        phonepe_decision = next(d for d in trace.decisions if d.target_agent_id == phonepe.id)
        log_id = store.create_routing_log(
            post_id=post["id"],
            target_agent_id=phonepe.id,
            stage_reached=phonepe_decision.stage_reached,
            vector_score=phonepe_decision.vector_score,
            lexical_score=phonepe_decision.lexical_score,
            rerank_score=phonepe_decision.rerank_score,
            rationale=phonepe_decision.rationale,
            status="NOTIFIED",
        )

        resp = feedback.record_ignore(log_id)
        assert resp.new_status == "IGNORED"
        assert resp.vector_shift_applied is True
        assert resp.ignored_count == 1
        assert resp.preference_drift > 0.0

        updated_phonepe = store.get_agent(phonepe.id)
        assert updated_phonepe is not None
        sim_after = cosine_similarity(post_emb, updated_phonepe.interest_embedding)
        assert sim_after < sim_before
    finally:
        store.close()
