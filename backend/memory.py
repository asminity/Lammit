"""Optional, account-scoped adapter for neo4j-graph-ltm."""

import asyncio
import logging

from backend.auth import current_account
from backend.config import MEMORY_ENABLED

logger = logging.getLogger(__name__)
_store = None
_pending = set()


def _get_store():
    global _store
    if not MEMORY_ENABLED:
        raise RuntimeError("Saved memories are disabled.")
    if _store is None:
        from neo4j_graph_ltm.ltm_store import LTMStore
        from neo4j_graph_ltm.memory_config import EmbeddingConfig, MemoryConfig
        from neo4j_graph_ltm.memory_db import MemoryDatabase

        config = MemoryConfig.load()
        EmbeddingConfig.load()
        _store = LTMStore(MemoryDatabase(config))
    return _store


async def recall(query: str) -> str:
    account = current_account()
    if not MEMORY_ENABLED:
        return ""
    try:
        from neo4j_graph_ltm.ltm_store import format_context

        async with asyncio.timeout(2):
            memories = await _get_store().retrieve(
                str(account.id), query, include_history=False, token_budget=600
            )
        return format_context(memories)
    except Exception as exc:
        logger.warning("Memory recall unavailable (%s)", type(exc).__name__)
        return ""


def ingest(thread_id, turn):
    account = current_account()
    if not MEMORY_ENABLED:
        return
    try:
        from neo4j_graph_ltm.ltm_models import Message

        message = Message(
            user_id=str(account.id),
            user_name=account.name or "User",
            conversation_id=thread_id,
            source_id=turn.id,
            occurred_at=turn.occurred_at,
            content=turn.text,
        )
        task = _get_store().ingest_background(message)
        _pending.add(task)
        task.add_done_callback(_pending.discard)
    except Exception as exc:
        logger.warning("Could not schedule memory ingestion (%s)", type(exc).__name__)


async def list_saved_facts():
    account = current_account()
    async with asyncio.timeout(5):
        return await _get_store().list_memories(str(account.id))


async def stop_using_fact(fact_id: str):
    account = current_account()
    async with asyncio.timeout(5):
        found = await _get_store().forget_fact(str(account.id), fact_id)
    if not found:
        raise PermissionError("This saved fact is unavailable.")


async def close_memory():
    global _store
    if _pending:
        _, pending = await asyncio.wait(_pending, timeout=5)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    if _store is not None:
        await _store.db.close()
        _store = None
