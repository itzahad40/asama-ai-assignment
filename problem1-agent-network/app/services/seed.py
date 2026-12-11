"""Idempotent enterprise demo agent seeding."""

from __future__ import annotations

import secrets
import uuid
from typing import Any

from app.db.store import NetworkStore
from app.services.embeddings import EmbeddingService

DEMO_ENTERPRISE_AGENTS: list[dict[str, Any]] = [
    {
        "company_name": "Swiggy",
        "industry_category": "Food Delivery & Quick Commerce",
        "domain": "swiggy.com",
        "webhook_url": "local://agent/swiggy",
        "interest_manifesto": (
            "Food delivery campaigns, restaurant discounts, Instamart quick-commerce groceries, "
            "Diwali festive dining deals, UPI instant checkout offers, and credit card dining partnerships."
        ),
        "blocked_industries": [],
        "blocked_domains": [],
        "is_active": True,
        "trust_score": 0.98,
    },
    {
        "company_name": "PhonePe",
        "industry_category": "Payments & Fintech",
        "domain": "phonepe.com",
        "webhook_url": "local://agent/phonepe",
        "interest_manifesto": (
            "Interested in e-commerce promotions, food delivery festive discounts, Diwali merchant "
            "offers, UPI cashback partnerships, and digital checkout payment campaigns."
        ),
        "blocked_industries": [],
        "blocked_domains": [],
        "is_active": True,
        "trust_score": 0.99,
    },
    {
        "company_name": "HDFC Bank",
        "industry_category": "Banking & Credit Cards",
        "domain": "hdfcbank.com",
        "webhook_url": "local://agent/hdfc",
        "interest_manifesto": (
            "Co-branded credit and debit card festive offers, Diwali food delivery and online "
            "shopping instant discounts, reward point campaigns, and EV / vehicle loan financing."
        ),
        "blocked_industries": [],
        "blocked_domains": [],
        "is_active": True,
        "trust_score": 0.99,
    },
    {
        "company_name": "Flipkart",
        "industry_category": "E-Commerce & Retail",
        "domain": "flipkart.com",
        "webhook_url": "local://agent/flipkart",
        "interest_manifesto": (
            "Big Billion Days and Diwali shopping sales, electronics and fashion retail promotions, "
            "UPI and bank card checkout offers, SuperCoins loyalty, and express warehouse logistics."
        ),
        "blocked_industries": [],
        "blocked_domains": [],
        "is_active": True,
        "trust_score": 0.97,
    },
    {
        "company_name": "Bajaj Auto",
        "industry_category": "Automotive & Two-Wheelers",
        "domain": "bajajauto.com",
        "webhook_url": "local://agent/bajaj",
        "interest_manifesto": (
            "Motorcycle and Chetak electric scooter launches, two-wheeler dealership expansions, "
            "EV battery supply chain, spare parts distribution, and vehicle EMI financing."
        ),
        "blocked_industries": [],
        "blocked_domains": [],
        "is_active": True,
        "trust_score": 0.96,
    },
    {
        "company_name": "Delhivery",
        "industry_category": "Logistics & Fulfillment",
        "domain": "delhivery.com",
        "webhook_url": "local://agent/delhivery",
        "interest_manifesto": (
            "E-commerce parcel fulfillment, warehouse capacity, festive surge last-mile shipping, "
            "freight logistics, and online marketplace supply chain partnerships."
        ),
        "blocked_industries": [],
        "blocked_domains": [],
        "is_active": True,
        "trust_score": 0.95,
    },
    {
        "company_name": "Legacy Retail Co",
        "industry_category": "Offline Retail",
        "domain": "legacyretail.example",
        "webhook_url": "local://agent/legacy",
        "interest_manifesto": "Seasonal offline store discounts and consumer retail campaigns.",
        "blocked_industries": [],
        "blocked_domains": [],
        "is_active": False,
        "trust_score": 0.85,
    },
]


def seed_demo_agents(store: NetworkStore, embedder: EmbeddingService) -> int:
    """Seed realistic B2B enterprise agents if the directory is empty."""
    existing = store.list_agents()
    if existing:
        return 0

    created = 0
    for spec in DEMO_ENTERPRISE_AGENTS:
        deterministic_id = str(
            uuid.uuid5(uuid.NAMESPACE_DNS, f"asama.agent.{spec['company_name'].lower()}")
        )
        emb, _ = embedder.embed_text(
            f"{spec['company_name']} ({spec['industry_category']}): {spec['interest_manifesto']}"
        )
        store.create_agent(
            agent_id=deterministic_id,
            company_name=spec["company_name"],
            industry_category=spec["industry_category"],
            domain=spec["domain"],
            webhook_url=spec["webhook_url"],
            webhook_secret=f"whsec_{secrets.token_hex(16)}",
            interest_manifesto=spec["interest_manifesto"],
            interest_embedding=emb,
            blocked_industries=spec["blocked_industries"],
            blocked_domains=spec["blocked_domains"],
            is_active=spec["is_active"],
            trust_score=spec["trust_score"],
        )
        created += 1
    return created
