"""Optional, account-scoped adapter for neo4j-graph-ltm."""

import asyncio
import logging
from datetime import datetime, timezone

from backend.auth import current_account
from backend.config import MEMORY_ENABLED

logger = logging.getLogger(__name__)
_store = None
_pending = set()


class MemoryItemUnavailable(PermissionError):
    pass


class MemoryFactUnavailable(MemoryItemUnavailable):
    def __init__(self):
        super().__init__("This saved fact is unavailable.")


class InvalidMemoryAction(ValueError):
    pass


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

        async with asyncio.timeout(10):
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


async def get_message_statuses(references: list[tuple[str, str]]):
    if not references:
        return []

    from langchain_core.messages import HumanMessage
    from neo4j_graph_ltm.ltm_models import Message

    from backend.chatbot import load_history

    account = current_account()
    histories = {}
    messages = []
    for conversation_id, source_id in references:
        if conversation_id not in histories:
            history = await load_history(conversation_id)
            histories[conversation_id] = {
                message.id: message for message in history if isinstance(message, HumanMessage)
            }
        message = histories[conversation_id].get(source_id)
        if message is None or not message.text.strip():
            raise MemoryItemUnavailable("This user message is unavailable.")

        timestamp = message.additional_kwargs.get("chat_turn", {}).get("occurred_at")
        # Status lookup uses only account, conversation and source IDs. Older chats lack timestamps.
        occurred_at = (
            datetime.fromisoformat(timestamp) if timestamp else datetime(1970, 1, 1, tzinfo=timezone.utc)
        )
        messages.append(
            Message(
                user_id=str(account.id),
                user_name=account.name or "User",
                conversation_id=conversation_id,
                source_id=source_id,
                occurred_at=occurred_at,
                content=message.text,
            )
        )

    async with asyncio.timeout(5):
        results = await _get_store().get_message_statuses(messages)
    return [
        {
            "conversation_id": result.message.conversation_id,
            "source_id": result.message.source_id,
            "status": result.status,
            "skipped_reason": result.skipped_reason,
        }
        for result in results
    ]


async def list_skipped_messages():
    user_id = str(current_account().id)
    async with asyncio.timeout(5):
        return await _get_store().list_skipped_messages(user_id)


async def list_saved_facts():
    account = current_account()
    async with asyncio.timeout(5):
        return await _get_store().list_memories(str(account.id))


async def stop_using_fact(fact_id: str):
    account = current_account()
    async with asyncio.timeout(5):
        found = await _get_store().forget_fact(str(account.id), fact_id)
    if not found:
        raise MemoryFactUnavailable()


async def delete_fact(fact_id: str):
    user_id = str(current_account().id)
    async with asyncio.timeout(5):
        found = await _get_store().forget_fact(user_id, fact_id, hard_delete=True)
    if not found:
        raise MemoryFactUnavailable()


async def list_saved_entities():
    user_id = str(current_account().id)
    async with asyncio.timeout(5):
        entities = await _get_store().list_entities(user_id)
    return [
        {**entity, "can_forget": entity["id"] != user_id}
        for entity in sorted(entities, key=lambda item: (item["name"].lower(), item["id"]))
    ]


async def rename_saved_entity(entity_id: str, name: str):
    user_id = str(current_account().id)
    name = name.strip()
    if not name:
        raise InvalidMemoryAction("Enter an entity name.")
    if entity_id == user_id:
        raise InvalidMemoryAction("The signed-in user entity is protected.")
    async with asyncio.timeout(10):
        found = await _get_store().rename_entity(user_id, entity_id, name)
    if not found:
        raise MemoryItemUnavailable("This saved entity is unavailable.")


async def forget_saved_entity(entity_id: str):
    user_id = str(current_account().id)
    if entity_id == user_id:
        raise InvalidMemoryAction("The signed-in user entity is protected.")
    async with asyncio.timeout(5):
        found = await _get_store().forget_entity(user_id, entity_id)
    if not found:
        raise MemoryItemUnavailable("This saved entity is unavailable.")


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
