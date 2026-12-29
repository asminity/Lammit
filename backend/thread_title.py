from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI

from backend.config import TITLE_MODEL

llm = ChatOpenAI(model=TITLE_MODEL)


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
            content = getattr(msg, "content", "").strip()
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
        response = await llm.ainvoke([system_prompt, user_prompt], config=config)
        title = response.content.strip().strip("\"'")
        return title if title else "New Conversation"
    except Exception:
        # Fallback if AI call encounters any issues
        first_content = messages[0].get("content", "") if isinstance(messages[0], dict) else getattr(messages[0], "content", "")
        return (first_content[:25] + "...") if first_content else "New Conversation"


