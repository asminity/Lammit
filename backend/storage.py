"""PostgreSQL storage for conversations, documents and retrieval caches."""
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID, uuid4

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from backend.auth import Account, GOOGLE_ISSUER, current_account
from backend.config import DB_URI

connection_kwargs = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
SCHEMA_DIR = Path(__file__).parent / "sql"
STANDALONE = "rag:standalone"
DEFAULT_THREAD_TITLE = "New Chat"
# Older rows lack title provenance. A prior title edit changed updated_at.
_UNTITLED_THREAD = "(title_source IS NULL AND title = %s AND created_at = updated_at)"
_AUTO_TITLE_ELIGIBLE = f"({_UNTITLED_THREAD} OR title_source = 'attachment')"


class ConversationUnavailable(PermissionError):
    def __init__(self):
        super().__init__("This conversation or attachment is unavailable.")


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


async def resolve_account(subject, email, name):
    await get_checkpointer()
    async with async_pool.connection() as conn:
        cursor = await conn.execute(
            """INSERT INTO users (issuer, subject, email, name)
               VALUES (%s, %s, %s, %s)
               ON CONFLICT (issuer, subject) DO UPDATE
                   SET email = EXCLUDED.email, name = EXCLUDED.name
               RETURNING id""",
            (GOOGLE_ISSUER, subject, email, name),
        )
        return Account((await cursor.fetchone())["id"], subject, email, name)


async def get_account(account_id: UUID) -> Account | None:
    await get_checkpointer()
    async with async_pool.connection() as conn:
        cursor = await conn.execute(
            "SELECT id, subject, email, name FROM users WHERE id = %s AND issuer = %s",
            (account_id, GOOGLE_ISSUER),
        )
        row = await cursor.fetchone()
    if row is None:
        return None
    return Account(row["id"], row["subject"], row["email"], row["name"])


async def create_thread():
    owner = current_account().id
    await get_checkpointer()
    thread_id = str(uuid4())
    async with async_pool.connection() as conn:
        await conn.execute(
            "INSERT INTO chat_threads (thread_id, title, user_id) VALUES (%s, %s, %s)",
            (thread_id, DEFAULT_THREAD_TITLE, owner),
        )
    return thread_id


async def _require_thread(conn, thread_id, owner):
    cursor = await conn.execute(
        "SELECT 1 FROM chat_threads WHERE thread_id = %s AND user_id = %s",
        (thread_id, owner),
    )
    if await cursor.fetchone() is None:
        raise ConversationUnavailable()


async def require_owned_thread(thread_id: str):
    owner = current_account().id
    await get_checkpointer()
    async with async_pool.connection() as conn:
        await _require_thread(conn, thread_id, owner)


@asynccontextmanager
async def owned_thread(thread_id: str):
    """Serialize checkpoint and document work with deletion across app processes."""
    owner = current_account().id
    if not thread_id or thread_id == STANDALONE:
        raise ConversationUnavailable()
    await get_checkpointer()
    # Keep long-running turn locks off the checkpoint pool. Operations inside
    # the lock (including LangGraph) can still acquire pool connections.
    async with await AsyncConnection.connect(
        DB_URI, connect_timeout=8, **connection_kwargs
    ) as conn:
        await _require_thread(conn, thread_id, owner)
        await conn.execute(
            "SELECT pg_advisory_lock(hashtextextended(%s, 0))", ("chat:" + thread_id,)
        )
        await _require_thread(conn, thread_id, owner)
        yield conn


async def save_thread_title_async(thread_id: str, title: str):
    async with owned_thread(thread_id) as conn:
        await conn.execute(
            """UPDATE chat_threads SET title = %s, title_source = 'manual', updated_at = CURRENT_TIMESTAMP
               WHERE thread_id = %s AND user_id = %s""",
            (title, thread_id, current_account().id),
        )


async def can_generate_thread_title(thread_id: str) -> bool:
    owner = current_account().id
    await get_checkpointer()
    async with async_pool.connection() as conn:
        cursor = await conn.execute(
            f"SELECT 1 FROM chat_threads WHERE thread_id = %s AND user_id = %s AND {_AUTO_TITLE_ELIGIBLE}",
            (thread_id, owner, DEFAULT_THREAD_TITLE),
        )
        return await cursor.fetchone() is not None


async def save_generated_thread_title(thread_id: str, title: str) -> bool:
    owner = current_account().id
    await get_checkpointer()
    async with async_pool.connection() as conn:
        cursor = await conn.execute(
            f"""UPDATE chat_threads SET title = %s, title_source = 'generated', updated_at = CURRENT_TIMESTAMP
                WHERE thread_id = %s AND user_id = %s AND {_AUTO_TITLE_ELIGIBLE}""",
            (title, thread_id, owner, DEFAULT_THREAD_TITLE),
        )
        return cursor.rowcount == 1


async def save_attachment_thread_title(thread_id: str):
    owner = current_account().id
    await get_checkpointer()
    async with async_pool.connection() as conn:
        await conn.execute(
            f"""UPDATE chat_threads
                SET title = first_document.filename, title_source = 'attachment', updated_at = CURRENT_TIMESTAMP
                FROM (SELECT filename FROM documents WHERE thread_id = %s
                      ORDER BY created_at, document_id LIMIT 1) AS first_document
                WHERE chat_threads.thread_id = %s AND user_id = %s AND {_UNTITLED_THREAD}""",
            (thread_id, thread_id, owner, DEFAULT_THREAD_TITLE),
        )


async def retrieve_all_thread_metadata_async():
    owner = current_account().id
    await get_checkpointer()
    async with async_pool.connection() as conn:
        cursor = await conn.execute(
            """SELECT thread_id, title FROM chat_threads WHERE user_id = %s
               ORDER BY updated_at DESC""",
            (owner,),
        )
        return await cursor.fetchall()


async def delete_conversation_async(thread_id: str):
    async with owned_thread(thread_id) as conn:
        async with conn.transaction():
            await AsyncPostgresSaver(conn).adelete_thread(thread_id)
            await conn.execute(
                "DELETE FROM chat_threads WHERE thread_id = %s AND user_id = %s",
                (thread_id, current_account().id),
            )


async def list_documents(thread_id: str):
    owner = current_account().id
    await get_checkpointer()
    async with async_pool.connection() as conn:
        cursor = await conn.execute(
            """SELECT d.document_id::text AS id, d.filename
               FROM chat_threads t LEFT JOIN documents d USING (thread_id)
               WHERE t.thread_id = %s AND t.user_id = %s
               ORDER BY d.created_at, d.document_id""",
            (thread_id, owner),
        )
        rows = await cursor.fetchall()
    if not rows:
        raise ConversationUnavailable()
    return [row for row in rows if row["id"] is not None]


async def remove_document(thread_id: str, document_id: str):
    async with owned_thread(thread_id) as conn:
        try:
            document_id = UUID(document_id)
        except ValueError:
            raise ConversationUnavailable() from None
        cursor = await conn.execute(
            """DELETE FROM documents d USING chat_threads t
               WHERE d.thread_id = t.thread_id AND t.thread_id = %s
                 AND t.user_id = %s AND d.document_id = %s""",
            (thread_id, current_account().id, document_id),
        )
        if not cursor.rowcount:
            raise ConversationUnavailable()
