-- AsyncPostgresSaver.setup() owns checkpoints and its supporting tables.
CREATE TABLE IF NOT EXISTS users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    issuer TEXT NOT NULL,
    subject TEXT NOT NULL,
    email TEXT,
    name TEXT,
    UNIQUE (issuer, subject)
);

CREATE TABLE IF NOT EXISTS chat_threads (
    thread_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    user_id UUID REFERENCES users(id),
    CONSTRAINT chat_thread_owner CHECK (
        (thread_id = 'rag:standalone') = (user_id IS NULL)
    )
);

ALTER TABLE chat_threads ADD COLUMN IF NOT EXISTS title_source TEXT
    CHECK (title_source IN ('manual', 'attachment', 'generated'));

CREATE INDEX IF NOT EXISTS chat_threads_user_updated_idx
    ON chat_threads(user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS documents (
    document_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    thread_id TEXT NOT NULL REFERENCES chat_threads(thread_id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    content_sha256 TEXT NOT NULL CHECK (content_sha256 ~ '^[0-9a-f]{64}$'),
    metadata JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (thread_id, content_sha256),
    UNIQUE (thread_id, document_id)
);

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id UUID NOT NULL,
    thread_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    content TEXT NOT NULL,
    embedding REAL[] NOT NULL,
    page_number INTEGER CHECK (page_number >= 1),
    metadata JSONB NOT NULL DEFAULT '{}',
    FOREIGN KEY (thread_id, document_id)
        REFERENCES documents(thread_id, document_id) ON DELETE CASCADE,
    UNIQUE (document_id, chunk_index),
    CONSTRAINT chunk_embedding_shape CHECK (
        cardinality(embedding) = 1536 AND array_ndims(embedding) = 1
        AND array_position(embedding, NULL) IS NULL
    )
);

CREATE INDEX IF NOT EXISTS document_chunks_thread_idx ON document_chunks(thread_id);

-- Include the standalone question, document versions and prompt/model settings in the key.
CREATE TABLE IF NOT EXISTS query_cache (
    thread_id TEXT NOT NULL REFERENCES chat_threads(thread_id) ON DELETE CASCADE,
    query_hash TEXT NOT NULL CHECK (query_hash ~ '^[0-9a-f]{64}$'),
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    context TEXT NOT NULL DEFAULT '',
    sources JSONB NOT NULL DEFAULT '[]',
    retrieval_decision TEXT CHECK (retrieval_decision IN ('correct', 'ambiguous', 'incorrect')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ NOT NULL DEFAULT now() + INTERVAL '1 day',
    PRIMARY KEY (thread_id, query_hash)
);

CREATE INDEX IF NOT EXISTS query_cache_expiry_idx ON query_cache(expires_at);

CREATE TABLE IF NOT EXISTS embedding_cache (
    thread_id TEXT NOT NULL REFERENCES chat_threads(thread_id) ON DELETE CASCADE,
    content_sha256 TEXT NOT NULL CHECK (content_sha256 ~ '^[0-9a-f]{64}$'),
    embedding_model TEXT NOT NULL,
    embedding REAL[] NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ NOT NULL DEFAULT now() + INTERVAL '7 days',
    PRIMARY KEY (thread_id, content_sha256, embedding_model),
    CONSTRAINT cached_embedding_shape CHECK (
        cardinality(embedding) = 1536 AND array_ndims(embedding) = 1
        AND array_position(embedding, NULL) IS NULL
    )
);

CREATE INDEX IF NOT EXISTS embedding_cache_expiry_idx ON embedding_cache(expires_at);
