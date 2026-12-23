CREATE TABLE IF NOT EXISTS answer_cache (
    cache_key TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL REFERENCES chat_threads(thread_id) ON DELETE CASCADE,
    scope_hash TEXT NOT NULL,
    semantic_guard TEXT NOT NULL,
    question_embedding vector(1536) NOT NULL,
    answer TEXT NOT NULL,
    sources JSONB NOT NULL DEFAULT '[]',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS answer_cache_scope_idx
    ON answer_cache(thread_id, scope_hash, semantic_guard);
CREATE INDEX IF NOT EXISTS answer_cache_expiry_idx ON answer_cache(expires_at);
