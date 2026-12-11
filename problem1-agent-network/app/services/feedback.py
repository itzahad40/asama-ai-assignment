"""Closed-loop engagement tracking and dynamic preference vector learning."""

from __future__ import annotations

from app.config import Settings
from app.db.store import NetworkStore, NotFoundError
from app.models.schemas import FeedbackActionResponse
from app.services.embeddings import shift_preference_vector


class FeedbackService:
    """Updates routing outcome metrics and agent preference vectors from feedback."""

    def __init__(self, settings: Settings, store: NetworkStore) -> None:
        self.settings = settings
        self.store = store

    def record_ignore(self, routing_log_id: str) -> FeedbackActionResponse:
        """Mark a notification as IGNORED and shift the agent vector away from the post."""
        log = self.store.get_routing_log(routing_log_id)
        if not log:
            raise NotFoundError(f"Routing log '{routing_log_id}' not found.")

        agent = self.store.get_agent(log["target_agent_id"])
        if not agent:
            raise NotFoundError(f"Agent '{log['target_agent_id']}' not found.")

        post = self.store.get_post_raw(log["post_id"])
        already_ignored = log["status"] == "IGNORED"

        self.store.update_routing_log_status(log_id=routing_log_id, status="IGNORED")

        vector_shifted = False
        if not already_ignored and post.get("post_embedding"):
            updated_vec = shift_preference_vector(
                agent.interest_embedding,
                post["post_embedding"],
                alpha=self.settings.negative_feedback_alpha,
                direction=-1.0,
            )
            agent = self.store.update_agent(agent.id, interest_embedding=updated_vec)
            vector_shifted = True
        else:
            agent = self.store.get_agent(agent.id) or agent

        return FeedbackActionResponse(
            routing_log_id=routing_log_id,
            agent_id=agent.id,
            company_name=agent.company_name,
            new_status="IGNORED",
            engagement_rate=agent.engagement_rate,
            notified_count=agent.notified_count,
            engaged_count=agent.engaged_count,
            ignored_count=agent.ignored_count,
            preference_drift=agent.preference_drift,
            vector_shift_applied=vector_shifted,
            message=(
                f"Applied negative gradient shift (alpha={self.settings.negative_feedback_alpha}) "
                f"away from ignored post embedding."
                if vector_shifted
                else "Routing log was already marked IGNORED."
            ),
        )

    def record_engage(self, routing_log_id: str) -> FeedbackActionResponse:
        """Mark a notification as ENGAGED and reinforce preference alignment."""
        log = self.store.get_routing_log(routing_log_id)
        if not log:
            raise NotFoundError(f"Routing log '{routing_log_id}' not found.")

        agent = self.store.get_agent(log["target_agent_id"])
        if not agent:
            raise NotFoundError(f"Agent '{log['target_agent_id']}' not found.")

        post = self.store.get_post_raw(log["post_id"])
        already_engaged = log["status"] == "ENGAGED"

        self.store.update_routing_log_status(log_id=routing_log_id, status="ENGAGED")

        vector_shifted = False
        if not already_engaged and post.get("post_embedding"):
            updated_vec = shift_preference_vector(
                agent.interest_embedding,
                post["post_embedding"],
                alpha=self.settings.negative_feedback_alpha * 0.25,
                direction=1.0,
            )
            agent = self.store.update_agent(agent.id, interest_embedding=updated_vec)
            vector_shifted = True
        else:
            agent = self.store.get_agent(agent.id) or agent

        return FeedbackActionResponse(
            routing_log_id=routing_log_id,
            agent_id=agent.id,
            company_name=agent.company_name,
            new_status="ENGAGED",
            engagement_rate=agent.engagement_rate,
            notified_count=agent.notified_count,
            engaged_count=agent.engaged_count,
            ignored_count=agent.ignored_count,
            preference_drift=agent.preference_drift,
            vector_shift_applied=vector_shifted,
            message="Recorded ENGAGED feedback and reinforced agent interest alignment.",
        )
