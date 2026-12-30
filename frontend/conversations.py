"""Conversation navigation for the authenticated Streamlit app."""

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from backend.auth import account_session, resolve_google_session
from backend.chatbot import load_history
from backend.storage import (
    ConversationUnavailable,
    delete_conversation_async,
    retrieve_all_thread_metadata_async,
    save_thread_title_async,
)
from frontend.async_bridge import run_async


def reset_chat():
    st.session_state.thread_id = None
    st.session_state.messages = []


def set_title(thread_id: str, title: str):
    run_async(save_thread_title_async(thread_id, title))


@st.dialog("Delete conversation?")
def confirm_delete(thread_id: str, title: str):
    st.text(f'Permanently delete "{title}" and its messages and documents from PostgreSQL?')
    st.info("Saved facts and their source messages may remain in Neo4j.")
    cancel, confirm = st.columns(2)
    if cancel.button("Cancel", width="stretch"):
        st.rerun()
    if confirm.button("Delete", type="primary", width="stretch"):
        try:
            # Dialog interaction reruns independently of the main script.
            account = run_async(resolve_google_session(dict(st.user)))
            with account_session(account):
                run_async(delete_conversation_async(thread_id))
        except Exception:
            st.error("Could not delete this conversation. Please try again.")
            return

        st.session_state.pending_turns.pop(thread_id, None)
        if thread_id == st.session_state.thread_id:
            reset_chat()
        st.rerun()


def load_thread(thread_id: str):
    raw_messages = run_async(load_history(thread_id))
    st.session_state.thread_id = thread_id
    st.session_state.messages = [
        {
            "id": m.id,
            "role": "user" if isinstance(m, HumanMessage) else "assistant",
            "content": m.content,
            "rag": m.response_metadata.get("rag"),
        }
        for m in raw_messages
        if isinstance(m, (HumanMessage, AIMessage))
        and m.content
        and str(m.content).strip()
    ]


def init_session_state(account):
    if st.session_state.get("account_id") != account.id:
        st.session_state.clear()
        st.session_state.account_id = account.id
        st.session_state.pending_turns = {}
        reset_chat()

    thread_metadata = run_async(retrieve_all_thread_metadata_async())
    st.session_state.thread_titles = {
        row["thread_id"]: row["title"] for row in thread_metadata
    }
    thread_id = st.session_state.thread_id
    if thread_id is not None and thread_id not in st.session_state.thread_titles:
        st.session_state.pending_turns.pop(thread_id, None)
        reset_chat()


def show_conversation_sidebar():
    with st.sidebar:
        if st.button("New Chat", width="stretch"):
            reset_chat()
            st.rerun()

        st.subheader("Past Conversations")
        if not st.session_state.thread_titles:
            st.caption("No past conversations yet.")
        for tid, title in st.session_state.thread_titles.items():
            is_active = tid == st.session_state.thread_id
            conversation, actions = st.columns([4, 1], gap="small")
            if conversation.button(
                f"> {title}" if is_active else title,
                key=f"thread_{tid}",
                width="stretch",
                disabled=is_active,
            ):
                try:
                    load_thread(tid)
                except ConversationUnavailable:
                    st.toast("This conversation is unavailable.")
                st.rerun()
            with actions.popover(":material/more_vert:", help=f"Actions for {title}"):
                with st.form(f"rename_{tid}"):
                    new_title = st.text_input("Chat title", value=title, max_chars=120)
                    if st.form_submit_button("Rename") and new_title.strip():
                        try:
                            set_title(tid, new_title.strip())
                        except ConversationUnavailable:
                            st.toast("This conversation is unavailable.")
                        st.rerun()
                if st.button("Delete conversation", key=f"delete_{tid}"):
                    confirm_delete(tid, title)
