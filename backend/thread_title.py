import asyncio
import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from backend.config import TITLE_MODEL
from backend.storage import ConversationUnavailable, can_generate_thread_title, save_generated_thread_title

llm = ChatOpenAI(model=TITLE_MODEL)
logger = logging.getLogger(__name__)
_pending_titles: dict[str, asyncio.Task] = {}


async def generate_title_with_ai(messages: list, thread_id: str = None) -> str:
    """
    Generate a concise conversation title (3-5 words) using AI based on chat messages.
    Accepts a list of message dicts (e.g. {'role': '...', 'content': '...'}) or message objects.
    """
    if not messages:
        return "New Conversation"

    # Format the first few messages for context
    dialogue_lines = []
    for msg in messages[:4]:
        if isinstance(msg, dict):
            role = msg.get("role", "User").capitalize()
            content = msg.get("content", "").strip()
        else:
            role = getattr(msg, "type", "User").capitalize()
            content = msg.text.strip()
        if content:
            dialogue_lines.append(f"{role}: {content}")

    if not dialogue_lines:
        return "New Conversation"

    conversation_text = "\n".join(dialogue_lines)

    system_prompt = SystemMessage(
        content=(
            "You are an assistant that summarizes conversations into concise, meaningful titles. "
            "Generate a title in 3 to 5 words. "
            "Output ONLY the title itself. Do not include quotes, markdown formatting, or ending punctuation."
        )
    )
    user_prompt = HumanMessage(
        content=f"Conversation snippet:\n{conversation_text}\n\nTitle:"
    )

    config = {
        "run_name": "generate_title",
        "tags": ["title_generation"],
    }
    if thread_id:
        config["metadata"] = {"thread_id": thread_id}
        config["configurable"] = {"thread_id": thread_id}

    try:
        async with asyncio.timeout(10):
            response = await llm.ainvoke([system_prompt, user_prompt], config=config)
        title = response.text.strip().strip("\"'").strip()
        return title if title else "New Conversation"
    except Exception:
        # Fallback if AI call encounters any issues
        first = messages[0]
        first_content = (first.get("content", "") if isinstance(first, dict) else first.text).strip()
        if len(first_content) > 25:
            return first_content[:25].rstrip() + "..."
        return first_content or "New Conversation"


async def generate_automatic_thread_title(thread_id: str) -> bool:
    from backend.chatbot import load_history

    try:
        if not await can_generate_thread_title(thread_id):
            return False

        user_message = None
        for message in await load_history(thread_id):
            if isinstance(message, HumanMessage):
                user_message = message
            elif isinstance(message, AIMessage) and not message.tool_calls and user_message is not None:
                title = await generate_title_with_ai([user_message, message], thread_id=thread_id)
                return await save_generated_thread_title(thread_id, title)
    except ConversationUnavailable:
        # The conversation may have been deleted while its title was pending.
        pass
    except Exception as exc:
        logger.warning("Automatic chat title failed (%s)", type(exc).__name__)
    return False


def schedule_automatic_thread_title(thread_id: str):
    if thread_id not in _pending_titles:
        task = asyncio.create_task(generate_automatic_thread_title(thread_id))
        _pending_titles[thread_id] = task
        task.add_done_callback(lambda _: _pending_titles.pop(thread_id, None))
