import asyncio
from contextvars import Context

from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from backend.config import CHAT_MODEL, SUMMARY_MODEL, SUMMARY_TRIGGER
from backend.storage import get_checkpointer, list_documents
from backend.tools.registry import tools

SYSTEM_PROMPT = SystemMessage(
    content="You are a helpful assistant. Give concise, direct answers and acknowledge uncertainty."
)
llm = ChatOpenAI(model=CHAT_MODEL).bind_tools(tools)
summary_model = ChatOpenAI(model=SUMMARY_MODEL)

class ChatState(MessagesState):
    summary: str
    summarized_through: str


def recent_messages(state):
    messages = state["messages"]
    marker = state.get("summarized_through")
    if marker:
        for index, message in enumerate(messages):
            if message.id == marker:
                return messages[index + 1 :]
    return messages


def model_messages(state):
    messages = recent_messages(state)
    if state.get("summary"):
        messages = [
            SYSTEM_PROMPT,
            SystemMessage(content=f"Conversation history: {state['summary']}"),
            *messages,
        ]
    return messages


async def route_turn(state, config: RunnableConfig):
    settings = config["configurable"]
    enabled = settings.get("use_documents")
    if enabled is None:
        enabled = bool(await list_documents(settings["thread_id"]))
    return "document_node" if enabled else "chat_node"


async def document_node(state, config: RunnableConfig):
    thread = config["configurable"]["thread_id"]
    ids = [d["id"] for d in await list_documents(thread)]
    if not ids:
        raise ValueError("The attachments were removed. Refresh this conversation.")
    question = state["messages"][-1].content

    def run():
        from backend.document_chat import answer_question

        return answer_question(thread, ids, question)

    # Keep the nested sync graph and its internal LLM streams out of chat checkpoints.
    answer, evidence = await asyncio.to_thread(Context().run, run)
    return {
        "messages": [AIMessage(content=answer, response_metadata={"rag": evidence})]
    }


async def chat_node(state):
    return {"messages": [await llm.ainvoke(model_messages(state))]}


def summary_batch(state):
    recent = recent_messages(state)
    if len(recent) > SUMMARY_TRIGGER:
        for index in reversed(range(1, len(recent))):
            if isinstance(recent[index], HumanMessage):
                return recent[:index]
    return []


async def summarize(state):
    batch = summary_batch(state)
    transcript = [(m.type, m.content) for m in batch]
    prompt = (
        "Update the conversation summary using the completed turns below. "
        "Preserve relevant facts, decisions and outstanding questions.\n"
        f"Previous summary: {state.get('summary', '')}\nCompleted turns: {transcript}"
    )
    return {
        "summary": (await summary_model.ainvoke(prompt)).content,
        "summarized_through": batch[-1].id,
    }


def route_after_chat(state):
    if tools_condition(state) == "tools":
        return "tools"
    return "summarize" if summary_batch(state) else END


graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
graph.add_node("summarize", summarize)
graph.add_node("document_node", document_node)
graph.add_conditional_edges(START, route_turn, ["document_node", "chat_node"])
graph.add_conditional_edges(
    "document_node", route_after_chat, ["tools", "summarize", END]
)
graph.add_conditional_edges("chat_node", route_after_chat, ["tools", "summarize", END])
graph.add_edge("tools", "chat_node")
graph.add_edge("summarize", END)

_async_bot = None


async def ensure_initialized():
    global _async_bot
    saver = await get_checkpointer()
    if _async_bot is None:
        _async_bot = graph.compile(checkpointer=saver)
    return _async_bot


initialize = ensure_initialized


def turn_messages(state, user_msg):
    human = HumanMessage(content=user_msg)
    return [human] if state.values else [SYSTEM_PROMPT, human]


async def ask_chatbot_async(
    user_msg: str,
    thread_id: str = "default_session",
    *,
    use_documents: bool | None = None,
) -> str:
    bot = await ensure_initialized()
    config = {"configurable": {"thread_id": thread_id, "use_documents": use_documents}}
    messages = turn_messages(await bot.aget_state(config), user_msg)
    return (await bot.ainvoke({"messages": messages}, config=config))["messages"][
        -1
    ].content
