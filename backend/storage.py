"""PostgreSQL storage for conversations, documents and retrieval caches."""
import asyncio
from pathlib import Path

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from backend.config import DB_URI

connection_kwargs = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
SCHEMA_DIR = Path(__file__).parent / "sql"
UPSERT_TITLE = """
INSERT INTO chat_threads (thread_id, title)
VALUES (%s, %s)
ON CONFLICT (thread_id)
DO UPDATE SET
    title = EXCLUDED.title,
    updated_at = CURRENT_TIMESTAMP
"""
LIST_TITLES = """
SELECT thread_id, title
FROM chat_threads
WHERE thread_id <> 'rag:standalone'
ORDER BY updated_at DESC
"""
DELETE_TITLE = """
DELETE FROM chat_threads WHERE thread_id = %s
"""


async_pool = AsyncConnectionPool(conninfo=DB_URI, max_size=20, kwargs=connection_kwargs, open=False)
_async_lock = asyncio.Lock()
_async_saver = None


async def ensure_schema(conn):
    """Serialize concurrent startup and upgrade array storage when pgvector is available."""
    async with conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock(hashtext('chatbot.document_schema'))")
        await conn.execute((SCHEMA_DIR / "schema.sql").read_text(encoding="utf-8"), prepare=False)
        cursor = await conn.execute("""
            SELECT EXISTS (
                SELECT 1 FROM pg_available_extensions WHERE name = 'vector'
            ) AS available,
            EXISTS (
                SELECT 1 FROM pg_attribute
                WHERE attrelid IN ('document_chunks'::regclass, 'embedding_cache'::regclass)
                  AND attname = 'embedding' AND atttypid = 'real[]'::regtype
            ) AS needs_conversion
        """)
        status = await cursor.fetchone()
        if status["available"] and status["needs_conversion"]:
            await conn.execute((SCHEMA_DIR / "pgvector.sql").read_text(encoding="utf-8"), prepare=False)
        if status["available"]:
            await conn.execute((SCHEMA_DIR / "answer_cache.sql").read_text(), prepare=False)


async def get_checkpointer() -> AsyncPostgresSaver:
    global _async_saver
    async with _async_lock:
        if _async_saver is None:
            await async_pool.open()
            saver = AsyncPostgresSaver(async_pool)
            await saver.setup()
            async with async_pool.connection() as conn:
                await ensure_schema(conn)
            _async_saver = saver
    return _async_saver


async def close_storage():
    await async_pool.close()


async def retrieve_all_threads_async():
    saver = await get_checkpointer()
    return {item.config["configurable"]["thread_id"] async for item in saver.alist(None)}


async def save_thread_title_async(thread_id: str, title: str):
    await get_checkpointer()
    async with async_pool.connection() as conn:
        await conn.execute(UPSERT_TITLE, (thread_id, title))


async def retrieve_all_thread_metadata_async():
    await get_checkpointer()
    async with async_pool.connection() as conn:
        cursor = await conn.execute(LIST_TITLES)
        return await cursor.fetchall()


async def delete_thread_metadata_async(thread_id: str):
    await get_checkpointer()
    async with async_pool.connection() as conn:
        await conn.execute(DELETE_TITLE, (thread_id,))


async def delete_conversation_async(thread_id: str):
    await get_checkpointer()
    async with async_pool.connection() as conn:
        async with conn.transaction():
            await AsyncPostgresSaver(conn).adelete_thread(thread_id)
            await conn.execute(DELETE_TITLE, (thread_id,))


async def list_documents(thread_id: str):
    await get_checkpointer()
    async with async_pool.connection() as conn:
        cursor = await conn.execute(
            """SELECT document_id::text AS id, filename FROM documents
               WHERE thread_id = %s ORDER BY created_at, document_id""",
            (thread_id,),
        )
        return await cursor.fetchall()


async def remove_document(thread_id: str, document_id: str):
    await get_checkpointer()
    async with async_pool.connection() as conn:
        await conn.execute(
            "DELETE FROM documents WHERE thread_id = %s AND document_id = %s",
            (thread_id, document_id),
        )
