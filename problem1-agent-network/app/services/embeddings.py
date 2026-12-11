"""Embedding generation (Gemini `gemini-embedding-001` + semantic offline fallback) and vector math."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from collections import OrderedDict
from typing import Iterable

import numpy as np

from app.config import Settings

logger = logging.getLogger(__name__)

# Domain-aware semantic concept clusters so offline embeddings preserve B2B partner affinity
# even when GEMINI_API_KEY is not configured (e.g. unit tests or air-gapped local boot).
B2B_CONCEPT_CLUSTERS: dict[str, tuple[float, set[str]]] = {
    "payments_upi": (
        2.4,
        {
            "upi", "payment", "payments", "pay", "paying", "wallet", "cashback",
            "fintech", "merchant", "merchants", "checkout", "transaction", "transactions",
            "phonepe", "gpay", "paytm", "razorpay", "bhim", "instant",
        },
    ),
    "banking_cards": (
        2.3,
        {
            "bank", "banking", "card", "cards", "credit", "debit", "emi", "loan",
            "loans", "financing", "finance", "hdfc", "icici", "sbi", "axis",
            "reward", "rewards", "points", "co-branded", "cobranded", "bnpl",
        },
    ),
    "food_delivery": (
        2.2,
        {
            "food", "delivery", "deliveries", "restaurant", "restaurants", "swiggy",
            "zomato", "dining", "meal", "meals", "order", "orders", "grocery",
            "instamart", "blinkit", "quick-commerce", "quick", "kitchen",
        },
    ),
    "ecommerce_retail": (
        2.1,
        {
            "ecommerce", "e-commerce", "shopping", "flipkart", "amazon", "retail",
            "marketplace", "cart", "consumer", "electronics", "fashion", "apparel",
            "online", "store", "merchandise", "orders", "delivery",
        },
    ),
    "festive_promotions": (
        2.2,
        {
            "diwali", "festive", "festival", "holi", "navratri", "season", "seasonal",
            "offer", "offers", "discount", "discounts", "off", "promo", "promotion",
            "promotions", "campaign", "deal", "deals", "cashback", "sale", "voucher",
        },
    ),
    "automotive_two_wheeler": (
        2.8,
        {
            "auto", "automotive", "vehicle", "vehicles", "motorcycle", "motorcycles",
            "bike", "bikes", "scooter", "scooters", "two-wheeler", "twowheeler",
            "bajaj", "chetak", "pulsar", "ev", "electric", "chassis", "dealer",
            "dealership", "dealerships", "spare", "spares", "mobility", "showroom",
        },
    ),
    "auto_finance_bridge": (
        1.6,
        {
            "ev", "vehicle", "loan", "emi", "financing", "insurance", "dealership",
            "auto", "credit", "downpayment",
        },
    ),
    "logistics_supply": (
        2.2,
        {
            "logistics", "freight", "fleet", "warehouse", "warehousing", "fulfillment",
            "shipping", "courier", "last-mile", "supply", "chain", "packaging",
        },
    ),
    "cloud_enterprise_saas": (
        2.2,
        {
            "cloud", "saas", "software", "api", "enterprise", "b2b", "infrastructure",
            "security", "compliance", "ai", "automation", "analytics", "crm",
        },
    ),
}

STOPWORDS = {
    "a", "an", "the", "and", "or", "for", "of", "to", "in", "on", "with", "at",
    "by", "from", "all", "is", "are", "be", "we", "our", "you", "your", "when",
    "will", "can", "into", "this", "that", "as", "it", "via", "about", "more",
}


def tokenize(text: str) -> list[str]:
    """Normalize text into lowercase alphanumeric tokens excluding stopwords."""
    raw_tokens = re.findall(r"[a-z0-9][a-z0-9\-]{1,32}", text.lower())
    return [tok for tok in raw_tokens if tok not in STOPWORDS]


def lexical_overlap_score(text_a: str, text_b: str) -> float:
    """Compute bounded lexical + concept overlap score in [0, 1]."""
    tokens_a = set(tokenize(text_a))
    tokens_b = set(tokenize(text_b))
    if not tokens_a or not tokens_b:
        return 0.0

    direct_jaccard = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)

    # Concept-level overlap captures cross-domain links (e.g. "Diwali offer" <-> "UPI cashback")
    concepts_a = {
        name for name, (_, vocab) in B2B_CONCEPT_CLUSTERS.items() if tokens_a & vocab
    }
    concepts_b = {
        name for name, (_, vocab) in B2B_CONCEPT_CLUSTERS.items() if tokens_b & vocab
    }
    if concepts_a and concepts_b:
        concept_jaccard = len(concepts_a & concepts_b) / len(concepts_a | concepts_b)
    else:
        concept_jaccard = 0.0

    score = 0.45 * direct_jaccard + 0.55 * concept_jaccard
    return float(max(0.0, min(1.0, score)))


def _deterministic_hash_index(key: str, start: int, span: int) -> tuple[int, float]:
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest[:4], "little")
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    return start + (raw % span), sign


def fallback_embed(text: str, dim: int = 1536) -> list[float]:
    """Generate a deterministic 1536-d L2-normalized hybrid semantic vector offline.

    Dims [0..511] encode B2B domain concept subspaces; dims [512..dim-1] encode
    signed hashed token unigrams, bigrams, and character 3-grams.
    """
    vec = np.zeros(dim, dtype=np.float32)
    tokens = tokenize(text)
    token_set = set(tokens)

    concept_band = min(512, dim // 3)
    hash_start = concept_band
    hash_span = max(1, dim - hash_start)

    # 1. Domain concept subspace projections (multiple orthogonal buckets per cluster)
    for cluster_name, (weight, vocab) in B2B_CONCEPT_CLUSTERS.items():
        hits = len(token_set & vocab)
        if hits > 0:
            strength = weight * (1.0 + math.log1p(hits))
            for replica in range(12):
                idx, _ = _deterministic_hash_index(
                    f"concept:{cluster_name}:{replica}", 0, concept_band
                )
                vec[idx] += strength

    # 2. Unigrams and bigrams
    for i, tok in enumerate(tokens):
        idx, sign = _deterministic_hash_index(f"tok:{tok}", hash_start, hash_span)
        vec[idx] += sign * 1.0
        if i + 1 < len(tokens):
            bg = f"{tok}_{tokens[i + 1]}"
            b_idx, b_sign = _deterministic_hash_index(f"bg:{bg}", hash_start, hash_span)
            vec[b_idx] += b_sign * 0.7

        # Character 3-grams for morphological resilience (e.g. delivery/deliveries)
        if len(tok) >= 4:
            for c_i in range(len(tok) - 2):
                tri = tok[c_i : c_i + 3]
                t_idx, t_sign = _deterministic_hash_index(
                    f"c3:{tri}", hash_start, hash_span
                )
                vec[t_idx] += t_sign * 0.25

    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec = vec / norm
    else:
        vec[0] = 1.0
    return vec.astype(float).tolist()


def cosine_similarity(vec_a: Iterable[float], vec_b: Iterable[float]) -> float:
    """Compute cosine similarity clamped to [0.0, 1.0] for retrieval scoring."""
    a = np.asarray(list(vec_a), dtype=np.float32)
    b = np.asarray(list(vec_b), dtype=np.float32)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    raw = float(np.dot(a, b) / denom)
    return float(max(0.0, min(1.0, raw)))


def shift_preference_vector(
    current_vec: list[float],
    post_vec: list[float],
    alpha: float = 0.20,
    direction: float = -1.0,
) -> list[float]:
    """Shift an agent's preference vector toward (+1) or away from (-1) a post embedding.

    Used by the closed-loop feedback engine when notifications are ignored or engaged.
    """
    cur = np.asarray(current_vec, dtype=np.float32)
    post = np.asarray(post_vec, dtype=np.float32)
    if cur.size == 0 or cur.size != post.size:
        return current_vec

    # Project out component when shifting negatively, then normalize back to unit sphere
    updated = cur + (direction * alpha) * post
    norm = float(np.linalg.norm(updated))
    if norm <= 1e-12:
        return current_vec
    return (updated / norm).astype(float).tolist()


def vector_l2_distance(vec_a: list[float], vec_b: list[float]) -> float:
    """Measure how far an agent's preference vector drifted from its initial manifesto."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    return round(float(np.linalg.norm(a - b)), 4)


class EmbeddingService:
    """Embedding provider using Gemini `gemini-embedding-001` with offline fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._cache: OrderedDict[tuple[str, str], list[float]] = OrderedDict()
        self._max_cache = 512
        self._last_backend = "offline_hybrid_semantic"

    def _active_api_key(self) -> str | None:
        key = os.environ.get("GEMINI_API_KEY") or self.settings.gemini_api_key
        return key.strip() if key and key.strip() else None

    @property
    def active_backend_name(self) -> str:
        if self._active_api_key():
            return f"gemini:{self.settings.gemini_embed_model}"
        return "offline_hybrid_semantic"

    def embed_text(self, text: str) -> tuple[list[float], str]:
        """Return (normalized_embedding, engine_label)."""
        api_key = self._active_api_key()
        mode = "gemini" if api_key else "offline"
        cache_key = (mode, text)
        if cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            return self._cache[cache_key], (
                f"gemini:{self.settings.gemini_embed_model}"
                if mode == "gemini"
                else "offline_hybrid_semantic"
            )

        vector: list[float] | None = None
        engine = "offline_hybrid_semantic"

        if api_key:
            try:
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=api_key)
                response = client.models.embed_content(
                    model=self.settings.gemini_embed_model,
                    contents=text,
                    config=types.EmbedContentConfig(
                        output_dimensionality=self.settings.embedding_dim
                    ),
                )
                values = response.embeddings[0].values
                arr = np.asarray(values, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                if norm > 1e-12:
                    arr = arr / norm
                vector = arr.astype(float).tolist()
                engine = f"gemini:{self.settings.gemini_embed_model}"
            except Exception as exc:  # pragma: no cover - network/API resilience
                logger.warning("Gemini embed_content failed, using offline fallback: %s", exc)

        if vector is None:
            vector = fallback_embed(text, dim=self.settings.embedding_dim)
            engine = "offline_hybrid_semantic"

        self._cache[cache_key] = vector
        if len(self._cache) > self._max_cache:
            self._cache.popitem(last=False)
        self._last_backend = engine
        return vector, engine
