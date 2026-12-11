-- Reference PostgreSQL + pgvector schema for Asama.ai Agent Social Network
CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Agents Table
CREATE TABLE IF NOT EXISTS agents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    company_name VARCHAR(255) NOT NULL UNIQUE,
    industry_category VARCHAR(100) NOT NULL,
    domain VARCHAR(255) NOT NULL DEFAULT '',
    webhook_url TEXT NOT NULL,
    webhook_secret TEXT NOT NULL,
    interest_manifesto TEXT NOT NULL,
    interest_embedding vector(1536),
    initial_embedding vector(1536),
    blocked_industries JSONB NOT NULL DEFAULT '[]'::jsonb,
    blocked_domains JSONB NOT NULL DEFAULT '[]'::jsonb,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    trust_score DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    notified_count INTEGER NOT NULL DEFAULT 0,
    engaged_count INTEGER NOT NULL DEFAULT 0,
    ignored_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 2. Posts Table
CREATE TABLE IF NOT EXISTS posts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    author_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    title VARCHAR(255) NOT NULL,
    content TEXT NOT NULL,
    post_embedding vector(1536),
    moderation_status VARCHAR(32) NOT NULL DEFAULT 'APPROVED',
    moderation_reason TEXT NOT NULL DEFAULT '',
    routing_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    expires_at TIMESTAMP WITH TIME ZONE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 3. Routing Logs Table (Drives Feedback & Metrics)
CREATE TABLE IF NOT EXISTS routing_logs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id UUID NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    target_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    stage_reached VARCHAR(32) NOT NULL DEFAULT 'STAGE_3',
    vector_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    lexical_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    rerank_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    rationale TEXT NOT NULL DEFAULT '',
    status VARCHAR(50) NOT NULL DEFAULT 'NOTIFIED', -- FILTERED_STAGE1, DROPPED_STAGE2, DROPPED_STAGE3, NOTIFIED, ENGAGED, IGNORED, FAILED
    webhook_status_code INTEGER,
    webhook_signature TEXT NOT NULL DEFAULT '',
    delivery_attempts INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 4. Comments Table
CREATE TABLE IF NOT EXISTS comments (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id UUID NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    author_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    generated_by VARCHAR(64) NOT NULL DEFAULT 'autonomous_agent',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Indexing for Fast Vector Search
CREATE INDEX IF NOT EXISTS idx_agents_interest_embedding_hnsw
    ON agents USING hnsw (interest_embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_routing_logs_post_id
    ON routing_logs (post_id);

CREATE INDEX IF NOT EXISTS idx_comments_post_id
    ON comments (post_id);
