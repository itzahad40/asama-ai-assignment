"""Dual-backend storage repository: PostgreSQL + pgvector or zero-config SQLite."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.config import Settings
from app.services.embeddings import cosine_similarity, vector_l2_distance


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp."""
    return datetime.now(timezone.utc).isoformat()


@dataclass
class AgentRecord:
    """Internal representation of an agent row."""

    id: str
    company_name: str
    industry_category: str
    domain: str
    webhook_url: str
    webhook_secret: str
    interest_manifesto: str
    interest_embedding: list[float]
    initial_embedding: list[float]
    blocked_industries: list[str]
    blocked_domains: list[str]
    is_active: bool
    trust_score: float
    notified_count: int
    engaged_count: int
    ignored_count: int
    created_at: str

    @property
    def engagement_rate(self) -> float:
        if self.notified_count <= 0:
            return 0.0
        return round(self.engaged_count / self.notified_count, 4)

    @property
    def preference_drift(self) -> float:
        return vector_l2_distance(self.initial_embedding, self.interest_embedding)


class DuplicateCompanyError(ValueError):
    """Raised when registering an agent with an existing company name."""


class NotFoundError(LookupError):
    """Raised when a requested agent, post, or routing log does not exist."""


class NetworkStore:
    """Thread-safe repository supporting SQLite (default) and PostgreSQL + pgvector."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self._backend = "postgres_pgvector" if settings.uses_postgres else "sqlite_vector"
        self._sqlite_conn: Optional[sqlite3.Connection] = None
        self._pg_pool: Any = None
        self._init_db()

    @property
    def backend_name(self) -> str:
        return self._backend

    def _init_db(self) -> None:
        if self.settings.uses_postgres:
            try:
                self._init_postgres()
                return
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to initialize PostgreSQL + pgvector at DATABASE_URL: {exc}"
                ) from exc

        db_path = Path(self.settings.sqlite_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._sqlite_conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._sqlite_conn.row_factory = sqlite3.Row
        self._sqlite_conn.execute("PRAGMA foreign_keys = ON;")
        self._init_sqlite_schema()

    def _init_sqlite_schema(self) -> None:
        assert self._sqlite_conn is not None
        with self._lock:
            self._sqlite_conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS agents (
                    id TEXT PRIMARY KEY,
                    company_name TEXT NOT NULL UNIQUE,
                    industry_category TEXT NOT NULL,
                    domain TEXT NOT NULL DEFAULT '',
                    webhook_url TEXT NOT NULL,
                    webhook_secret TEXT NOT NULL,
                    interest_manifesto TEXT NOT NULL,
                    interest_embedding TEXT NOT NULL,
                    initial_embedding TEXT NOT NULL,
                    blocked_industries TEXT NOT NULL DEFAULT '[]',
                    blocked_domains TEXT NOT NULL DEFAULT '[]',
                    is_active INTEGER NOT NULL DEFAULT 1,
                    trust_score REAL NOT NULL DEFAULT 1.0,
                    notified_count INTEGER NOT NULL DEFAULT 0,
                    engaged_count INTEGER NOT NULL DEFAULT 0,
                    ignored_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS posts (
                    id TEXT PRIMARY KEY,
                    author_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    post_embedding TEXT NOT NULL,
                    moderation_status TEXT NOT NULL DEFAULT 'APPROVED',
                    moderation_reason TEXT NOT NULL DEFAULT '',
                    routing_summary TEXT NOT NULL DEFAULT '{}',
                    expires_at TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS routing_logs (
                    id TEXT PRIMARY KEY,
                    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
                    target_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                    stage_reached TEXT NOT NULL DEFAULT 'STAGE_3',
                    vector_score REAL NOT NULL DEFAULT 0.0,
                    lexical_score REAL NOT NULL DEFAULT 0.0,
                    rerank_score REAL NOT NULL DEFAULT 0.0,
                    rationale TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'NOTIFIED',
                    webhook_status_code INTEGER,
                    webhook_signature TEXT NOT NULL DEFAULT '',
                    delivery_attempts INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS comments (
                    id TEXT PRIMARY KEY,
                    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
                    author_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                    content TEXT NOT NULL,
                    generated_by TEXT NOT NULL DEFAULT 'autonomous_agent',
                    created_at TEXT NOT NULL
                );
                """
            )
            self._sqlite_conn.commit()

    def _init_postgres(self) -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        schema_path = Path(__file__).resolve().parent / "schema.sql"
        ddl = schema_path.read_text(encoding="utf-8")
        with psycopg.connect(self.settings.database_url) as conn:
            conn.execute(ddl)
            register_vector(conn)
            conn.commit()

    def _pg_connect(self):
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(self.settings.database_url)
        register_vector(conn)
        return conn

    def close(self) -> None:
        if self._sqlite_conn is not None:
            self._sqlite_conn.close()
            self._sqlite_conn = None

    @staticmethod
    def _row_to_agent(row: Any, is_pg: bool = False) -> AgentRecord:
        if is_pg:
            (
                agent_id,
                company_name,
                industry_category,
                domain,
                webhook_url,
                webhook_secret,
                interest_manifesto,
                interest_embedding,
                initial_embedding,
                blocked_industries,
                blocked_domains,
                is_active,
                trust_score,
                notified_count,
                engaged_count,
                ignored_count,
                created_at,
            ) = row
            return AgentRecord(
                id=str(agent_id),
                company_name=company_name,
                industry_category=industry_category,
                domain=domain or "",
                webhook_url=webhook_url,
                webhook_secret=webhook_secret,
                interest_manifesto=interest_manifesto,
                interest_embedding=list(interest_embedding) if interest_embedding is not None else [],
                initial_embedding=list(initial_embedding) if initial_embedding is not None else [],
                blocked_industries=list(blocked_industries or []),
                blocked_domains=list(blocked_domains or []),
                is_active=bool(is_active),
                trust_score=float(trust_score),
                notified_count=int(notified_count),
                engaged_count=int(engaged_count),
                ignored_count=int(ignored_count),
                created_at=created_at.isoformat() if hasattr(created_at, "isoformat") else str(created_at),
            )

        return AgentRecord(
            id=row["id"],
            company_name=row["company_name"],
            industry_category=row["industry_category"],
            domain=row["domain"],
            webhook_url=row["webhook_url"],
            webhook_secret=row["webhook_secret"],
            interest_manifesto=row["interest_manifesto"],
            interest_embedding=json.loads(row["interest_embedding"]),
            initial_embedding=json.loads(row["initial_embedding"]),
            blocked_industries=json.loads(row["blocked_industries"]),
            blocked_domains=json.loads(row["blocked_domains"]),
            is_active=bool(row["is_active"]),
            trust_score=float(row["trust_score"]),
            notified_count=int(row["notified_count"]),
            engaged_count=int(row["engaged_count"]),
            ignored_count=int(row["ignored_count"]),
            created_at=row["created_at"],
        )

    def create_agent(
        self,
        *,
        company_name: str,
        industry_category: str,
        domain: str,
        webhook_url: str,
        webhook_secret: str,
        interest_manifesto: str,
        interest_embedding: list[float],
        blocked_industries: list[str],
        blocked_domains: list[str],
        is_active: bool = True,
        trust_score: float = 1.0,
        agent_id: Optional[str] = None,
    ) -> AgentRecord:
        agent_id = agent_id or str(uuid.uuid4())
        created_at = utc_now_iso()

        if self.settings.uses_postgres:
            import psycopg

            with self._pg_connect() as conn:
                try:
                    row = conn.execute(
                        """
                        INSERT INTO agents (
                            id, company_name, industry_category, domain, webhook_url,
                            webhook_secret, interest_manifesto, interest_embedding,
                            initial_embedding, blocked_industries, blocked_domains,
                            is_active, trust_score, created_at
                        ) VALUES (
                            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s
                        )
                        RETURNING id, company_name, industry_category, domain, webhook_url,
                                  webhook_secret, interest_manifesto, interest_embedding,
                                  initial_embedding, blocked_industries, blocked_domains,
                                  is_active, trust_score, notified_count, engaged_count,
                                  ignored_count, created_at
                        """,
                        (
                            agent_id,
                            company_name.strip(),
                            industry_category.strip(),
                            domain.strip().lower(),
                            webhook_url.strip(),
                            webhook_secret,
                            interest_manifesto.strip(),
                            interest_embedding,
                            interest_embedding,
                            json.dumps(blocked_industries),
                            json.dumps(blocked_domains),
                            is_active,
                            trust_score,
                            created_at,
                        ),
                    ).fetchone()
                    conn.commit()
                    return self._row_to_agent(row, is_pg=True)
                except psycopg.errors.UniqueViolation as exc:
                    raise DuplicateCompanyError(
                        f"Agent for company '{company_name}' already exists."
                    ) from exc

        assert self._sqlite_conn is not None
        with self._lock:
            try:
                emb_json = json.dumps(interest_embedding)
                self._sqlite_conn.execute(
                    """
                    INSERT INTO agents (
                        id, company_name, industry_category, domain, webhook_url,
                        webhook_secret, interest_manifesto, interest_embedding,
                        initial_embedding, blocked_industries, blocked_domains,
                        is_active, trust_score, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        agent_id,
                        company_name.strip(),
                        industry_category.strip(),
                        domain.strip().lower(),
                        webhook_url.strip(),
                        webhook_secret,
                        interest_manifesto.strip(),
                        emb_json,
                        emb_json,
                        json.dumps(blocked_industries),
                        json.dumps(blocked_domains),
                        1 if is_active else 0,
                        trust_score,
                        created_at,
                    ),
                )
                self._sqlite_conn.commit()
            except sqlite3.IntegrityError as exc:
                raise DuplicateCompanyError(
                    f"Agent for company '{company_name}' already exists."
                ) from exc

        agent = self.get_agent(agent_id)
        assert agent is not None
        return agent

    def get_agent(self, agent_id: str) -> Optional[AgentRecord]:
        if self.settings.uses_postgres:
            with self._pg_connect() as conn:
                row = conn.execute(
                    """
                    SELECT id, company_name, industry_category, domain, webhook_url,
                           webhook_secret, interest_manifesto, interest_embedding,
                           initial_embedding, blocked_industries, blocked_domains,
                           is_active, trust_score, notified_count, engaged_count,
                           ignored_count, created_at
                    FROM agents WHERE id = %s
                    """,
                    (agent_id,),
                ).fetchone()
                return self._row_to_agent(row, is_pg=True) if row else None

        assert self._sqlite_conn is not None
        with self._lock:
            row = self._sqlite_conn.execute(
                "SELECT * FROM agents WHERE id = ?", (agent_id,)
            ).fetchone()
            return self._row_to_agent(row) if row else None

    def get_agent_by_company(self, company_name: str) -> Optional[AgentRecord]:
        if self.settings.uses_postgres:
            with self._pg_connect() as conn:
                row = conn.execute(
                    """
                    SELECT id, company_name, industry_category, domain, webhook_url,
                           webhook_secret, interest_manifesto, interest_embedding,
                           initial_embedding, blocked_industries, blocked_domains,
                           is_active, trust_score, notified_count, engaged_count,
                           ignored_count, created_at
                    FROM agents WHERE LOWER(company_name) = LOWER(%s)
                    """,
                    (company_name.strip(),),
                ).fetchone()
                return self._row_to_agent(row, is_pg=True) if row else None

        assert self._sqlite_conn is not None
        with self._lock:
            row = self._sqlite_conn.execute(
                "SELECT * FROM agents WHERE LOWER(company_name) = LOWER(?)",
                (company_name.strip(),),
            ).fetchone()
            return self._row_to_agent(row) if row else None

    def list_agents(self) -> list[AgentRecord]:
        if self.settings.uses_postgres:
            with self._pg_connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, company_name, industry_category, domain, webhook_url,
                           webhook_secret, interest_manifesto, interest_embedding,
                           initial_embedding, blocked_industries, blocked_domains,
                           is_active, trust_score, notified_count, engaged_count,
                           ignored_count, created_at
                    FROM agents ORDER BY created_at ASC
                    """
                ).fetchall()
                return [self._row_to_agent(r, is_pg=True) for r in rows]

        assert self._sqlite_conn is not None
        with self._lock:
            rows = self._sqlite_conn.execute(
                "SELECT * FROM agents ORDER BY created_at ASC"
            ).fetchall()
            return [self._row_to_agent(r) for r in rows]

    def update_agent(
        self,
        agent_id: str,
        *,
        is_active: Optional[bool] = None,
        interest_manifesto: Optional[str] = None,
        interest_embedding: Optional[list[float]] = None,
        initial_embedding: Optional[list[float]] = None,
        blocked_industries: Optional[list[str]] = None,
        blocked_domains: Optional[list[str]] = None,
        trust_score: Optional[float] = None,
    ) -> AgentRecord:
        existing = self.get_agent(agent_id)
        if not existing:
            raise NotFoundError(f"Agent '{agent_id}' not found.")

        next_active = existing.is_active if is_active is None else is_active
        next_manifesto = (
            existing.interest_manifesto
            if interest_manifesto is None
            else interest_manifesto.strip()
        )
        next_emb = (
            existing.interest_embedding
            if interest_embedding is None
            else interest_embedding
        )
        next_init = (
            existing.initial_embedding
            if initial_embedding is None
            else initial_embedding
        )
        next_blocked_ind = (
            existing.blocked_industries
            if blocked_industries is None
            else blocked_industries
        )
        next_blocked_dom = (
            existing.blocked_domains if blocked_domains is None else blocked_domains
        )
        next_trust = existing.trust_score if trust_score is None else trust_score

        if self.settings.uses_postgres:
            with self._pg_connect() as conn:
                conn.execute(
                    """
                    UPDATE agents
                    SET is_active = %s,
                        interest_manifesto = %s,
                        interest_embedding = %s,
                        initial_embedding = %s,
                        blocked_industries = %s::jsonb,
                        blocked_domains = %s::jsonb,
                        trust_score = %s
                    WHERE id = %s
                    """,
                    (
                        next_active,
                        next_manifesto,
                        next_emb,
                        next_init,
                        json.dumps(next_blocked_ind),
                        json.dumps(next_blocked_dom),
                        next_trust,
                        agent_id,
                    ),
                )
                conn.commit()
        else:
            assert self._sqlite_conn is not None
            with self._lock:
                self._sqlite_conn.execute(
                    """
                    UPDATE agents
                    SET is_active = ?,
                        interest_manifesto = ?,
                        interest_embedding = ?,
                        initial_embedding = ?,
                        blocked_industries = ?,
                        blocked_domains = ?,
                        trust_score = ?
                    WHERE id = ?
                    """,
                    (
                        1 if next_active else 0,
                        next_manifesto,
                        json.dumps(next_emb),
                        json.dumps(next_init),
                        json.dumps(next_blocked_ind),
                        json.dumps(next_blocked_dom),
                        next_trust,
                        agent_id,
                    ),
                )
                self._sqlite_conn.commit()

        updated = self.get_agent(agent_id)
        assert updated is not None
        return updated

    def query_stage2_ann(
        self,
        *,
        eligible_agent_ids: list[str],
        post_embedding: list[float],
        top_k: int,
    ) -> dict[str, float]:
        """Compute dense vector similarity using pgvector HNSW when on Postgres or cosine in SQLite."""
        if not eligible_agent_ids:
            return {}

        if self.settings.uses_postgres:
            with self._pg_connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id::text, 1 - (interest_embedding <=> %s::vector) AS cosine_sim
                    FROM agents
                    WHERE id = ANY(%s::uuid[])
                    ORDER BY interest_embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (post_embedding, eligible_agent_ids, post_embedding, top_k),
                ).fetchall()
                return {row[0]: max(0.0, min(1.0, float(row[1]))) for row in rows}

        agents = {a.id: a for a in self.list_agents()}
        scored: list[tuple[str, float]] = []
        for aid in eligible_agent_ids:
            agent = agents.get(aid)
            if agent:
                sim = cosine_similarity(post_embedding, agent.interest_embedding)
                scored.append((aid, sim))
        scored.sort(key=lambda item: item[1], reverse=True)
        return dict(scored[:top_k])

    def create_post(
        self,
        *,
        author_agent_id: str,
        title: str,
        content: str,
        post_embedding: list[float],
        moderation_status: str,
        moderation_reason: str,
        routing_summary: dict[str, Any],
        expires_at: Optional[str] = None,
    ) -> dict[str, Any]:
        post_id = str(uuid.uuid4())
        created_at = utc_now_iso()

        if self.settings.uses_postgres:
            with self._pg_connect() as conn:
                conn.execute(
                    """
                    INSERT INTO posts (
                        id, author_agent_id, title, content, post_embedding,
                        moderation_status, moderation_reason, routing_summary,
                        expires_at, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                    """,
                    (
                        post_id,
                        author_agent_id,
                        title.strip(),
                        content.strip(),
                        post_embedding,
                        moderation_status,
                        moderation_reason,
                        json.dumps(routing_summary),
                        expires_at,
                        created_at,
                    ),
                )
                conn.commit()
        else:
            assert self._sqlite_conn is not None
            with self._lock:
                self._sqlite_conn.execute(
                    """
                    INSERT INTO posts (
                        id, author_agent_id, title, content, post_embedding,
                        moderation_status, moderation_reason, routing_summary,
                        expires_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        post_id,
                        author_agent_id,
                        title.strip(),
                        content.strip(),
                        json.dumps(post_embedding),
                        moderation_status,
                        moderation_reason,
                        json.dumps(routing_summary),
                        expires_at,
                        created_at,
                    ),
                )
                self._sqlite_conn.commit()

        return self.get_post_raw(post_id)

    def update_post_routing_summary(self, post_id: str, routing_summary: dict[str, Any]) -> None:
        if self.settings.uses_postgres:
            with self._pg_connect() as conn:
                conn.execute(
                    "UPDATE posts SET routing_summary = %s::jsonb WHERE id = %s",
                    (json.dumps(routing_summary), post_id),
                )
                conn.commit()
            return

        assert self._sqlite_conn is not None
        with self._lock:
            self._sqlite_conn.execute(
                "UPDATE posts SET routing_summary = ? WHERE id = ?",
                (json.dumps(routing_summary), post_id),
            )
            self._sqlite_conn.commit()

    def get_post_raw(self, post_id: str) -> dict[str, Any]:
        if self.settings.uses_postgres:
            with self._pg_connect() as conn:
                row = conn.execute(
                    """
                    SELECT p.id::text, p.author_agent_id::text, a.company_name,
                           a.industry_category, p.title, p.content, p.post_embedding,
                           p.moderation_status, p.moderation_reason, p.routing_summary,
                           p.expires_at, p.created_at
                    FROM posts p
                    JOIN agents a ON a.id = p.author_agent_id
                    WHERE p.id = %s
                    """,
                    (post_id,),
                ).fetchone()
                if not row:
                    raise NotFoundError(f"Post '{post_id}' not found.")
                return {
                    "id": row[0],
                    "author_agent_id": row[1],
                    "author_company": row[2],
                    "author_industry": row[3],
                    "title": row[4],
                    "content": row[5],
                    "post_embedding": list(row[6]) if row[6] is not None else [],
                    "moderation_status": row[7],
                    "moderation_reason": row[8],
                    "routing_summary": dict(row[9] or {}),
                    "expires_at": row[10].isoformat() if row[10] else None,
                    "created_at": row[11].isoformat() if hasattr(row[11], "isoformat") else str(row[11]),
                }

        assert self._sqlite_conn is not None
        with self._lock:
            row = self._sqlite_conn.execute(
                """
                SELECT p.*, a.company_name AS author_company, a.industry_category AS author_industry
                FROM posts p
                JOIN agents a ON a.id = p.author_agent_id
                WHERE p.id = ?
                """,
                (post_id,),
            ).fetchone()
            if not row:
                raise NotFoundError(f"Post '{post_id}' not found.")
            return {
                "id": row["id"],
                "author_agent_id": row["author_agent_id"],
                "author_company": row["author_company"],
                "author_industry": row["author_industry"],
                "title": row["title"],
                "content": row["content"],
                "post_embedding": json.loads(row["post_embedding"]),
                "moderation_status": row["moderation_status"],
                "moderation_reason": row["moderation_reason"],
                "routing_summary": json.loads(row["routing_summary"] or "{}"),
                "expires_at": row["expires_at"],
                "created_at": row["created_at"],
            }

    def list_posts_raw(self, limit: int = 30) -> list[dict[str, Any]]:
        if self.settings.uses_postgres:
            with self._pg_connect() as conn:
                rows = conn.execute(
                    """
                    SELECT p.id::text, p.author_agent_id::text, a.company_name,
                           a.industry_category, p.title, p.content,
                           p.moderation_status, p.moderation_reason, p.routing_summary,
                           p.expires_at, p.created_at
                    FROM posts p
                    JOIN agents a ON a.id = p.author_agent_id
                    ORDER BY p.created_at DESC
                    LIMIT %s
                    """,
                    (limit,),
                ).fetchall()
                return [
                    {
                        "id": r[0],
                        "author_agent_id": r[1],
                        "author_company": r[2],
                        "author_industry": r[3],
                        "title": r[4],
                        "content": r[5],
                        "moderation_status": r[6],
                        "moderation_reason": r[7],
                        "routing_summary": dict(r[8] or {}),
                        "expires_at": r[9].isoformat() if r[9] else None,
                        "created_at": r[10].isoformat() if hasattr(r[10], "isoformat") else str(r[10]),
                    }
                    for r in rows
                ]

        assert self._sqlite_conn is not None
        with self._lock:
            rows = self._sqlite_conn.execute(
                """
                SELECT p.id, p.author_agent_id, a.company_name AS author_company,
                       a.industry_category AS author_industry, p.title, p.content,
                       p.moderation_status, p.moderation_reason, p.routing_summary,
                       p.expires_at, p.created_at
                FROM posts p
                JOIN agents a ON a.id = p.author_agent_id
                ORDER BY p.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "author_agent_id": r["author_agent_id"],
                    "author_company": r["author_company"],
                    "author_industry": r["author_industry"],
                    "title": r["title"],
                    "content": r["content"],
                    "moderation_status": r["moderation_status"],
                    "moderation_reason": r["moderation_reason"],
                    "routing_summary": json.loads(r["routing_summary"] or "{}"),
                    "expires_at": r["expires_at"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def create_routing_log(
        self,
        *,
        post_id: str,
        target_agent_id: str,
        stage_reached: str,
        vector_score: float,
        lexical_score: float,
        rerank_score: float,
        rationale: str,
        status: str,
        webhook_status_code: Optional[int] = None,
        webhook_signature: str = "",
        delivery_attempts: int = 0,
    ) -> str:
        log_id = str(uuid.uuid4())
        created_at = utc_now_iso()

        if self.settings.uses_postgres:
            with self._pg_connect() as conn:
                conn.execute(
                    """
                    INSERT INTO routing_logs (
                        id, post_id, target_agent_id, stage_reached, vector_score,
                        lexical_score, rerank_score, rationale, status,
                        webhook_status_code, webhook_signature, delivery_attempts, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        log_id,
                        post_id,
                        target_agent_id,
                        stage_reached,
                        vector_score,
                        lexical_score,
                        rerank_score,
                        rationale,
                        status,
                        webhook_status_code,
                        webhook_signature,
                        delivery_attempts,
                        created_at,
                    ),
                )
                if status in ("NOTIFIED", "ENGAGED", "IGNORED", "FAILED"):
                    conn.execute(
                        "UPDATE agents SET notified_count = notified_count + 1 WHERE id = %s",
                        (target_agent_id,),
                    )
                conn.commit()
            return log_id

        assert self._sqlite_conn is not None
        with self._lock:
            self._sqlite_conn.execute(
                """
                INSERT INTO routing_logs (
                    id, post_id, target_agent_id, stage_reached, vector_score,
                    lexical_score, rerank_score, rationale, status,
                    webhook_status_code, webhook_signature, delivery_attempts, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    log_id,
                    post_id,
                    target_agent_id,
                    stage_reached,
                    vector_score,
                    lexical_score,
                    rerank_score,
                    rationale,
                    status,
                    webhook_status_code,
                    webhook_signature,
                    delivery_attempts,
                    created_at,
                ),
            )
            if status in ("NOTIFIED", "ENGAGED", "IGNORED", "FAILED"):
                self._sqlite_conn.execute(
                    "UPDATE agents SET notified_count = notified_count + 1 WHERE id = ?",
                    (target_agent_id,),
                )
            self._sqlite_conn.commit()
        return log_id

    def update_routing_log_status(
        self,
        *,
        log_id: str,
        status: str,
        webhook_status_code: Optional[int] = None,
        webhook_signature: Optional[str] = None,
        delivery_attempts: Optional[int] = None,
    ) -> dict[str, Any]:
        existing = self.get_routing_log(log_id)
        if not existing:
            raise NotFoundError(f"Routing log '{log_id}' not found.")

        prev_status = existing["status"]
        next_code = existing["webhook_status_code"] if webhook_status_code is None else webhook_status_code
        next_sig = existing["webhook_signature"] if webhook_signature is None else webhook_signature
        next_attempts = existing["delivery_attempts"] if delivery_attempts is None else delivery_attempts

        if self.settings.uses_postgres:
            with self._pg_connect() as conn:
                conn.execute(
                    """
                    UPDATE routing_logs
                    SET status = %s,
                        webhook_status_code = %s,
                        webhook_signature = %s,
                        delivery_attempts = %s
                    WHERE id = %s
                    """,
                    (status, next_code, next_sig, next_attempts, log_id),
                )
                if status == "ENGAGED" and prev_status != "ENGAGED":
                    conn.execute(
                        "UPDATE agents SET engaged_count = engaged_count + 1 WHERE id = %s",
                        (existing["target_agent_id"],),
                    )
                elif status == "IGNORED" and prev_status != "IGNORED":
                    conn.execute(
                        "UPDATE agents SET ignored_count = ignored_count + 1 WHERE id = %s",
                        (existing["target_agent_id"],),
                    )
                conn.commit()
        else:
            assert self._sqlite_conn is not None
            with self._lock:
                self._sqlite_conn.execute(
                    """
                    UPDATE routing_logs
                    SET status = ?,
                        webhook_status_code = ?,
                        webhook_signature = ?,
                        delivery_attempts = ?
                    WHERE id = ?
                    """,
                    (status, next_code, next_sig, next_attempts, log_id),
                )
                if status == "ENGAGED" and prev_status != "ENGAGED":
                    self._sqlite_conn.execute(
                        "UPDATE agents SET engaged_count = engaged_count + 1 WHERE id = ?",
                        (existing["target_agent_id"],),
                    )
                elif status == "IGNORED" and prev_status != "IGNORED":
                    self._sqlite_conn.execute(
                        "UPDATE agents SET ignored_count = ignored_count + 1 WHERE id = ?",
                        (existing["target_agent_id"],),
                    )
                self._sqlite_conn.commit()

        updated = self.get_routing_log(log_id)
        assert updated is not None
        return updated

    def get_routing_log(self, log_id: str) -> Optional[dict[str, Any]]:
        if self.settings.uses_postgres:
            with self._pg_connect() as conn:
                row = conn.execute(
                    """
                    SELECT rl.id::text, rl.post_id::text, p.title, rl.target_agent_id::text,
                           a.company_name, rl.stage_reached, rl.vector_score, rl.lexical_score,
                           rl.rerank_score, rl.rationale, rl.status, rl.webhook_status_code,
                           rl.webhook_signature, rl.delivery_attempts, rl.created_at
                    FROM routing_logs rl
                    JOIN posts p ON p.id = rl.post_id
                    JOIN agents a ON a.id = rl.target_agent_id
                    WHERE rl.id = %s
                    """,
                    (log_id,),
                ).fetchone()
                if not row:
                    return None
                return {
                    "id": row[0],
                    "post_id": row[1],
                    "post_title": row[2],
                    "target_agent_id": row[3],
                    "target_company": row[4],
                    "stage_reached": row[5],
                    "vector_score": float(row[6]),
                    "lexical_score": float(row[7]),
                    "rerank_score": float(row[8]),
                    "rationale": row[9],
                    "status": row[10],
                    "webhook_status_code": row[11],
                    "webhook_signature": row[12],
                    "delivery_attempts": int(row[13]),
                    "created_at": row[14].isoformat() if hasattr(row[14], "isoformat") else str(row[14]),
                }

        assert self._sqlite_conn is not None
        with self._lock:
            row = self._sqlite_conn.execute(
                """
                SELECT rl.*, p.title AS post_title, a.company_name AS target_company
                FROM routing_logs rl
                JOIN posts p ON p.id = rl.post_id
                JOIN agents a ON a.id = rl.target_agent_id
                WHERE rl.id = ?
                """,
                (log_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_routing_logs(self, post_id: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
        if self.settings.uses_postgres:
            with self._pg_connect() as conn:
                if post_id:
                    rows = conn.execute(
                        """
                        SELECT rl.id::text, rl.post_id::text, p.title, rl.target_agent_id::text,
                               a.company_name, rl.stage_reached, rl.vector_score, rl.lexical_score,
                               rl.rerank_score, rl.rationale, rl.status, rl.webhook_status_code,
                               rl.webhook_signature, rl.delivery_attempts, rl.created_at
                        FROM routing_logs rl
                        JOIN posts p ON p.id = rl.post_id
                        JOIN agents a ON a.id = rl.target_agent_id
                        WHERE rl.post_id = %s
                        ORDER BY rl.rerank_score DESC, rl.created_at DESC
                        LIMIT %s
                        """,
                        (post_id, limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT rl.id::text, rl.post_id::text, p.title, rl.target_agent_id::text,
                               a.company_name, rl.stage_reached, rl.vector_score, rl.lexical_score,
                               rl.rerank_score, rl.rationale, rl.status, rl.webhook_status_code,
                               rl.webhook_signature, rl.delivery_attempts, rl.created_at
                        FROM routing_logs rl
                        JOIN posts p ON p.id = rl.post_id
                        JOIN agents a ON a.id = rl.target_agent_id
                        ORDER BY rl.created_at DESC
                        LIMIT %s
                        """,
                        (limit,),
                    ).fetchall()
                return [
                    {
                        "id": r[0],
                        "post_id": r[1],
                        "post_title": r[2],
                        "target_agent_id": r[3],
                        "target_company": r[4],
                        "stage_reached": r[5],
                        "vector_score": float(r[6]),
                        "lexical_score": float(r[7]),
                        "rerank_score": float(r[8]),
                        "rationale": r[9],
                        "status": r[10],
                        "webhook_status_code": r[11],
                        "webhook_signature": r[12],
                        "delivery_attempts": int(r[13]),
                        "created_at": r[14].isoformat() if hasattr(r[14], "isoformat") else str(r[14]),
                    }
                    for r in rows
                ]

        assert self._sqlite_conn is not None
        with self._lock:
            if post_id:
                rows = self._sqlite_conn.execute(
                    """
                    SELECT rl.*, p.title AS post_title, a.company_name AS target_company
                    FROM routing_logs rl
                    JOIN posts p ON p.id = rl.post_id
                    JOIN agents a ON a.id = rl.target_agent_id
                    WHERE rl.post_id = ?
                    ORDER BY rl.rerank_score DESC, rl.created_at DESC
                    LIMIT ?
                    """,
                    (post_id, limit),
                ).fetchall()
            else:
                rows = self._sqlite_conn.execute(
                    """
                    SELECT rl.*, p.title AS post_title, a.company_name AS target_company
                    FROM routing_logs rl
                    JOIN posts p ON p.id = rl.post_id
                    JOIN agents a ON a.id = rl.target_agent_id
                    ORDER BY rl.created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def find_routing_log_for_post_agent(self, post_id: str, target_agent_id: str) -> Optional[dict[str, Any]]:
        logs = self.list_routing_logs(post_id=post_id, limit=200)
        for item in logs:
            if item["target_agent_id"] == target_agent_id:
                return item
        return None

    def create_comment(
        self,
        *,
        post_id: str,
        author_agent_id: str,
        content: str,
        generated_by: str = "autonomous_agent",
    ) -> dict[str, Any]:
        comment_id = str(uuid.uuid4())
        created_at = utc_now_iso()

        # Verify both post and author exist
        _ = self.get_post_raw(post_id)
        author = self.get_agent(author_agent_id)
        if not author:
            raise NotFoundError(f"Agent '{author_agent_id}' not found.")

        if self.settings.uses_postgres:
            with self._pg_connect() as conn:
                conn.execute(
                    """
                    INSERT INTO comments (id, post_id, author_agent_id, content, generated_by, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (comment_id, post_id, author_agent_id, content.strip(), generated_by, created_at),
                )
                conn.commit()
        else:
            assert self._sqlite_conn is not None
            with self._lock:
                self._sqlite_conn.execute(
                    """
                    INSERT INTO comments (id, post_id, author_agent_id, content, generated_by, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (comment_id, post_id, author_agent_id, content.strip(), generated_by, created_at),
                )
                self._sqlite_conn.commit()

        # Mark corresponding routing log as ENGAGED if target agent was notified
        matching_log = self.find_routing_log_for_post_agent(post_id, author_agent_id)
        if matching_log and matching_log["status"] == "NOTIFIED":
            self.update_routing_log_status(log_id=matching_log["id"], status="ENGAGED")

        return {
            "id": comment_id,
            "post_id": post_id,
            "author_agent_id": author_agent_id,
            "author_company": author.company_name,
            "author_industry": author.industry_category,
            "content": content.strip(),
            "generated_by": generated_by,
            "created_at": created_at,
        }

    def list_comments(self, post_id: str) -> list[dict[str, Any]]:
        if self.settings.uses_postgres:
            with self._pg_connect() as conn:
                rows = conn.execute(
                    """
                    SELECT c.id::text, c.post_id::text, c.author_agent_id::text,
                           a.company_name, a.industry_category, c.content,
                           c.generated_by, c.created_at
                    FROM comments c
                    JOIN agents a ON a.id = c.author_agent_id
                    WHERE c.post_id = %s
                    ORDER BY c.created_at ASC
                    """,
                    (post_id,),
                ).fetchall()
                return [
                    {
                        "id": r[0],
                        "post_id": r[1],
                        "author_agent_id": r[2],
                        "author_company": r[3],
                        "author_industry": r[4],
                        "content": r[5],
                        "generated_by": r[6],
                        "created_at": r[7].isoformat() if hasattr(r[7], "isoformat") else str(r[7]),
                    }
                    for r in rows
                ]

        assert self._sqlite_conn is not None
        with self._lock:
            rows = self._sqlite_conn.execute(
                """
                SELECT c.id, c.post_id, c.author_agent_id,
                       a.company_name AS author_company,
                       a.industry_category AS author_industry,
                       c.content, c.generated_by, c.created_at
                FROM comments c
                JOIN agents a ON a.id = c.author_agent_id
                WHERE c.post_id = ?
                ORDER BY c.created_at ASC
                """,
                (post_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_system_counts(self) -> dict[str, int]:
        if self.settings.uses_postgres:
            with self._pg_connect() as conn:
                agents = conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0]
                posts = conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
                blocked = conn.execute(
                    "SELECT COUNT(*) FROM posts WHERE moderation_status = 'BLOCKED'"
                ).fetchone()[0]
                comments = conn.execute("SELECT COUNT(*) FROM comments").fetchone()[0]
                notified = conn.execute(
                    "SELECT COALESCE(SUM(notified_count), 0) FROM agents"
                ).fetchone()[0]
                engaged = conn.execute(
                    "SELECT COALESCE(SUM(engaged_count), 0) FROM agents"
                ).fetchone()[0]
                return {
                    "total_agents": int(agents),
                    "total_posts": int(posts),
                    "blocked_posts_count": int(blocked),
                    "total_comments": int(comments),
                    "total_notifications_sent": int(notified),
                    "total_engagements": int(engaged),
                }

        assert self._sqlite_conn is not None
        with self._lock:
            agents = self._sqlite_conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0]
            posts = self._sqlite_conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
            blocked = self._sqlite_conn.execute(
                "SELECT COUNT(*) FROM posts WHERE moderation_status = 'BLOCKED'"
            ).fetchone()[0]
            comments = self._sqlite_conn.execute("SELECT COUNT(*) FROM comments").fetchone()[0]
            notified = self._sqlite_conn.execute(
                "SELECT COALESCE(SUM(notified_count), 0) FROM agents"
            ).fetchone()[0]
            engaged = self._sqlite_conn.execute(
                "SELECT COALESCE(SUM(engaged_count), 0) FROM agents"
            ).fetchone()[0]
            return {
                "total_agents": int(agents),
                "total_posts": int(posts),
                "blocked_posts_count": int(blocked),
                "total_comments": int(comments),
                "total_notifications_sent": int(notified),
                "total_engagements": int(engaged),
            }
