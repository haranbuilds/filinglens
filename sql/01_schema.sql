CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    tenant_id     TEXT NOT NULL,
    doc_id        TEXT NOT NULL,
    company       TEXT NOT NULL,
    fiscal_year   INT  NOT NULL,
    years_covered INT[] NOT NULL,
    doc_type      TEXT NOT NULL,
    sha256        CHAR(64) NOT NULL,
    pipeline_hash CHAR(64) NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, doc_id)
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id      BIGSERIAL PRIMARY KEY,
    tenant_id     TEXT NOT NULL,
    doc_id        TEXT NOT NULL,
    page          INT  NOT NULL CHECK (page >= 0),
    text          TEXT NOT NULL,
    unit_scale    TEXT,
    embedding     vector(768) NOT NULL,
    FOREIGN KEY (tenant_id, doc_id) REFERENCES documents(tenant_id, doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_tenant_doc ON chunks (tenant_id, doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS traces (
    trace_id         TEXT PRIMARY KEY,
    tenant_id        TEXT NOT NULL,
    question         TEXT NOT NULL,
    retrieved_ids    BIGINT[] NOT NULL,
    retrieved_scores DOUBLE PRECISION[] NOT NULL,
    prompt           TEXT NOT NULL,
    raw_output       TEXT NOT NULL,
    latency_ms       JSONB NOT NULL,
    model_id         TEXT NOT NULL,
    prompt_hash      CHAR(64) NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
