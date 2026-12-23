"""Conversation navigation and session history for the main Streamlit app."""

import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from backend.chatbot import ensure_initialized
from backend.storage import (
    delete_conversation_async,
    retrieve_all_thread_metadata_async,
    save_thread_title_async,
)
from frontend.async_bridge import run_async


def add_thread(thread_id: str, title: str = None):
    if thread_id in st.session_state.thread_history:
        st.session_state.thread_history.remove(thread_id)
    st.session_state.thread_history.insert(0, thread_id)

    if title:
        st.session_state.thread_titles[thread_id] = title
        run_async(save_thread_title_async(thread_id, title))


def reset_chat():
    """Start a new conversation thread and reset active messages."""
    new_thread_id = str(uuid.uuid4())
    add_thread(new_thread_id)
    st.session_state.thread_id = new_thread_id
    st.session_state.messages = []


@st.dialog("Delete conversation?")
def confirm_delete(thread_id: str, title: str):
    st.text(f'Permanently delete "{title}" and its messages and documents?')
    cancel, confirm = st.columns(2)
    if cancel.button("Cancel", width="stretch"):
        st.rerun()
    if confirm.button("Delete", type="primary", key="confirm_delete", width="stretch"):
        try:
            run_async(delete_conversation_async(thread_id))
        except Exception:
            st.error("Could not delete this conversation. Please try again.")
            return

        st.session_state.thread_history.remove(thread_id)
        st.session_state.thread_titles.pop(thread_id, None)
        if thread_id == st.session_state.thread_id:
            reset_chat()
        st.rerun()


def load_thread(thread_id: str):
    """Switch active conversation to a selected thread and load history."""
    st.session_state.thread_id = thread_id

    async def _get_thread_messages():
        bot = await ensure_initialized()
        state = await bot.aget_state({"configurable": {"thread_id": thread_id}})
        return state.values.get("messages", [])

    raw_messages = run_async(_get_thread_messages())
    st.session_state.messages = [
        {
            "role": "user" if isinstance(m, HumanMessage) else "assistant",
            "content": m.content,
            "rag": m.response_metadata.get("rag"),
        }
        for m in raw_messages
        if isinstance(m, (HumanMessage, AIMessage))
        and m.content
        and str(m.content).strip()
    ]


def init_session_state():
    if "thread_history" not in st.session_state:
        thread_metadata = run_async(retrieve_all_thread_metadata_async())

        st.session_state.thread_history = [row["thread_id"] for row in thread_metadata]

        st.session_state.thread_titles = {
            row["thread_id"]: row["title"] for row in thread_metadata
        }

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "thread_id" not in st.session_state:
        reset_chat()


def show_conversation_sidebar():
    st.sidebar.title("Control panel")

    with st.sidebar:
        if st.button("New Chat", use_container_width=True):
            reset_chat()
            st.rerun()

        st.subheader("Past Conversations")
        if not st.session_state.thread_history:
            st.caption("No past conversations yet.")
        else:
            for tid in st.session_state.thread_history:
                title = st.session_state.thread_titles.get(tid, f"Chat {tid[:8]}")
                is_active = tid == st.session_state.thread_id
                btn_label = f"> {title}" if is_active else f" {title}"
                conversation, actions = st.columns([4, 1], gap="small")
                if conversation.button(
                    btn_label,
                    key=f"thread_{tid}",
                    use_container_width=True,
                    disabled=is_active,
                ):
                    load_thread(tid)
                    st.rerun()
                if actions.button(
                    ":material/delete_outline:",
                    key=f"delete_{tid}",
                    help=f"Delete conversation: {title}",
                    width="stretch",
                ):
                    confirm_delete(tid, title)
