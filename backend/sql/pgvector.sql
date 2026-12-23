CREATE EXTENSION IF NOT EXISTS vector;

ALTER TABLE document_chunks
    DROP CONSTRAINT IF EXISTS chunk_embedding_shape,
    ALTER COLUMN embedding TYPE vector(1536) USING embedding::vector(1536);

ALTER TABLE embedding_cache
    DROP CONSTRAINT IF EXISTS cached_embedding_shape,
    ALTER COLUMN embedding TYPE vector(1536) USING embedding::vector(1536);
