"""Thread-scoped document persistence with atomic, content-addressed indexing."""

from pathlib import Path
import uuid

import psycopg
from psycopg.types.json import Jsonb

from CONFIG import config
import rag_cache

SCHEMA = Path(__file__).resolve().parents[2] / "backend/sql/schema.sql"
STANDALONE = "rag:standalone"


def connect():
    if not config.POSTGRES_URI:
        raise ValueError("Set POSTGRES_URI in chatBOT/.env for document storage.")
    return psycopg.connect(config.POSTGRES_URI, connect_timeout=8)


def store_chunks(thread, filename, digest, chunks, model):
    signature = rag_cache.key(
        "index", config.EMBEDDING_MODEL, config.CHUNK_SIZE, config.CHUNK_OVERLAP, chunks
    )
    with connect() as db:
        if db.execute("SELECT to_regclass('document_chunks')").fetchone()[0] is None:
            db.execute(
                "SELECT pg_advisory_xact_lock(hashtext('chatbot.document_schema'))"
            )
            db.execute(SCHEMA.read_text(), prepare=False)
        # Standalone ingestion can run before the async chatbot initializes storage.
        if db.execute(
            """
            SELECT atttypid = 'real[]'::regtype FROM pg_attribute
            WHERE attrelid='document_chunks'::regclass AND attname='embedding'
        """
        ).fetchone()[0]:
            db.execute(
                "SELECT pg_advisory_xact_lock(hashtext('chatbot.document_schema'))"
            )
            db.execute(SCHEMA.with_name("pgvector.sql").read_text(), prepare=False)
        if db.execute("SELECT to_regclass('answer_cache')").fetchone()[0] is None:
            db.execute("SELECT pg_advisory_xact_lock(hashtext('chatbot.document_schema'))")
            db.execute(SCHEMA.with_name("answer_cache.sql").read_text(), prepare=False)
        if thread == STANDALONE:
            db.execute(
                "INSERT INTO chat_threads(thread_id,title) VALUES (%s,%s) ON CONFLICT DO NOTHING",
                (thread, "Document Q&A"),
            )
        db.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", (thread + digest,)
        )
        record = db.execute(
            "SELECT document_id, metadata FROM documents WHERE thread_id=%s AND content_sha256=%s FOR UPDATE",
            (thread, digest),
        ).fetchone()
        if record and record[1].get("signature") == signature:
            count = db.execute(
                "SELECT count(*) FROM document_chunks WHERE document_id=%s",
                (record[0],),
            ).fetchone()[0]
            if count == len(chunks):
                return str(record[0]), True

        # Rebuild in one transaction. A failed embedding call leaves the old index usable.
        texts = list(dict.fromkeys(c["text"] for c in chunks))
        by_text = dict(zip(texts, model.embed_documents(texts), strict=True))
        vectors = [by_text[c["text"]] for c in chunks]
        if record:
            db.execute("DELETE FROM documents WHERE document_id=%s", (record[0],))
        doc_id = str(uuid.uuid4())
        db.execute(
            """INSERT INTO documents(document_id,thread_id,filename,content_sha256,metadata)
                      VALUES (%s,%s,%s,%s,%s)""",
            (
                doc_id,
                thread,
                filename,
                digest,
                Jsonb({"signature": signature, "model": config.EMBEDDING_MODEL}),
            ),
        )
        with db.cursor() as cursor:
            cursor.executemany(
                """INSERT INTO document_chunks
                (thread_id,document_id,chunk_index,content,embedding,page_number,metadata)
                VALUES (%s,%s,%s,%s,%s::real[]::vector(1536),%s,%s)""",
                [
                    (
                        thread,
                        doc_id,
                        i,
                        c["text"],
                        vectors[i],
                        c["page"],
                        Jsonb({k: c[k] for k in ("id", "parent_id", "start")}),
                    )
                    for i, c in enumerate(chunks)
                ],
            )
        return doc_id, False


def delete_document(thread, document_id):
    with connect() as db:
        db.execute(
            "DELETE FROM documents WHERE thread_id=%s AND document_id=%s",
            (thread, document_id),
        )


def dense_matches(thread_id, document_ids, vector, limit):
    """Exact cosine ranking within the active conversation and document snapshot."""
    with connect() as db:
        return db.execute(
            """SELECT document_id::text, chunk_index
               FROM document_chunks
               WHERE thread_id = %s AND document_id = ANY(%s::uuid[])
               ORDER BY embedding <=> %s::real[]::vector(1536),
                        document_id, chunk_index
               LIMIT %s""",
            (thread_id, list(document_ids), vector, limit),
        ).fetchall()
