import logging
import sys
from pathlib import Path

import streamlit as st
from streamlit.errors import StreamlitAuthError

# Streamlit adds the entry script's directory to sys.path.
project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from backend.auth import account_session, resolve_google_session
from backend.config import MEMORY_ENABLED
from backend.memory import list_saved_facts, stop_using_fact
from backend.storage import ConversationUnavailable, create_thread, list_documents, remove_document
from frontend.async_bridge import run_async, stream_async

logger = logging.getLogger(__name__)


def show_evidence(info):
    if not info:
        return
    if info["cache_hit"] and "sources" in info:
        st.caption(f"Cached answer ({info['cache_match']})" if info.get("cache_match") else "Cached answer")
        if info["sources"]:
            st.text("\n".join(info["sources"]))
        return
    suffix = " · cached" if info["cache_hit"] else ""
    st.caption(f"Local retrieval: {info['decision']}{suffix}")
    if info["search_query"]:
        st.text("Web query: " + info["search_query"])
    if info["search_notice"]:
        st.info(info["search_notice"])
    if info["context"]:
        with st.expander("View selected passages"):
            st.text(info["context"])


def show_saved_memories():
    if not MEMORY_ENABLED:
        return
    with st.sidebar.expander("Saved memories"):
        if not st.toggle("View saved facts"):
            return
        try:
            facts = run_async(list_saved_facts())
        except Exception:
            st.warning("Saved memories are temporarily unavailable.")
            return

        if not facts:
            st.caption("No saved facts yet.")
        for fact in facts:
            st.text(fact["fact"])
            if st.button("Stop using this fact", key=f"forget_{fact['id']}"):
                try:
                    run_async(stop_using_fact(fact["id"]))
                except PermissionError:
                    st.warning("This saved fact is unavailable.")
                except Exception:
                    st.error("Could not update the saved fact. Try again.")
                else:
                    st.rerun()


def upload_files(thread_id, files, mode_key):
    from backend.document_chat import index_file

    errors = False
    with st.spinner("Indexing documents..."):
        for upload in files:
            try:
                count, reused = run_async(index_file(thread_id, upload.name, upload.getvalue()))
                action = "Reused" if reused else "Indexed"
                st.toast(f"{action} {upload.name} · {count} chunks")
                st.session_state[mode_key] = True
            except ValueError as exc:
                errors = True
                st.error(f"{upload.name}: {exc}")
            except Exception as exc:
                errors = True
                logger.warning("Document indexing failed (%s)", type(exc).__name__)
                st.error(f"Could not index {upload.name}.")
    return errors


def document_controls(thread_id, documents, mode_key):
    if not documents:
        st.caption("What's on the agenda today?")
        return False

    st.session_state.setdefault(mode_key, True)
    use_documents = st.sidebar.toggle("Use documents", key=mode_key)
    with st.sidebar.expander(f"Documents ({len(documents)})", expanded=True):
        for doc in documents:
            name, action = st.columns([4, 1])
            name.text(doc["filename"])
            if action.button(
                ":material/close:",
                key=f"remove_{doc['id']}",
                help="Remove from this chat",
            ):
                try:
                    run_async(remove_document(thread_id, doc["id"]))
                except ConversationUnavailable:
                    st.toast("This attachment is unavailable.")
                st.rerun()
        st.caption("Removing a file keeps previous answers and their evidence.")
    if use_documents:
        st.caption("Document Q&A · Ask a standalone question. Web search may supplement your files.")
    else:
        st.caption("Regular chat · Document retrieval is off.")
    return use_documents


def reply_to_turn(turn, thread_id, use_documents):
    from langchain_core.messages import AIMessage

    from backend.chatbot import run_turn

    reply = None

    def text_stream():
        nonlocal reply
        emitted = False
        for event in stream_async(
            run_turn(turn, thread_id, use_documents=use_documents, stream=True)
        ):
            if isinstance(event, AIMessage):
                reply = event
                if not emitted and reply.text:
                    yield reply.text
            else:
                emitted = True
                yield event

    with st.chat_message("assistant"):
        if use_documents:
            with st.spinner("Checking document evidence..."):
                st.write_stream(text_stream())
        else:
            st.write_stream(text_stream())
        show_evidence(reply.response_metadata.get("rag"))
    return reply


def show_chat(account):
    from backend.chatbot import ChatTurn
    from backend.thread_title import generate_title_with_ai
    from frontend.conversations import init_session_state, reset_chat, set_title, show_conversation_sidebar

    init_session_state(account)
    with st.sidebar:
        st.text(account.name or account.email or "Google account")
        if st.button("Sign out"):
            st.session_state.clear()
            st.logout()
            st.stop()
    show_conversation_sidebar()
    show_saved_memories()

    thread_id = st.session_state.thread_id
    try:
        documents = run_async(list_documents(thread_id)) if thread_id else []
    except ConversationUnavailable:
        reset_chat()
        st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            show_evidence(msg.get("rag"))

    # Keep the native file picker and its accessible label.
    st.html("""
    <style>
    [data-testid="stChatInputFileUploadButton"] button > * { display: none; }
    [data-testid="stChatInputFileUploadButton"] button::before {
        content: "+";
        font-size: 1.5rem;
        line-height: 1;
    }
    </style>
    """)
    pending = st.session_state.pending_turns
    submission = st.chat_input(
        "Type your message here...",
        key=f"composer_{thread_id}",
        accept_file="multiple",
        file_type=["pdf", "txt"],
        disabled=thread_id in pending,
    )
    prompt = submission.text.strip() if submission else ""
    files = submission.files if submission else []
    if thread_id is None and (prompt or files):
        thread_id = run_async(create_thread())
        st.session_state.thread_id = thread_id

    mode_key = f"documents_{thread_id}"
    errors = False
    if files:
        errors = upload_files(thread_id, files, mode_key)
        try:
            documents = run_async(list_documents(thread_id))
        except ConversationUnavailable:
            reset_chat()
            st.rerun()

    use_documents = document_controls(thread_id, documents, mode_key)
    if errors:
        st.warning("Question paused. Check the attached files before sending it again.")
        st.stop()

    title = st.session_state.thread_titles.get(thread_id)
    if files and not prompt:
        if title in (None, "New Chat"):
            set_title(thread_id, documents[0]["filename"])
        st.rerun()

    if prompt:
        pending[thread_id] = (ChatTurn(prompt), use_documents)
    elif thread_id in pending:
        if not st.button("Retry reply"):
            if not any(m.get("id") == pending[thread_id][0].id for m in st.session_state.messages):
                with st.chat_message("user"):
                    st.markdown(pending[thread_id][0].text)
            st.stop()
    else:
        return

    turn, turn_uses_documents = pending[thread_id]
    already_shown = any(m.get("id") == turn.id for m in st.session_state.messages)
    if not already_shown:
        with st.chat_message("user"):
            st.markdown(turn.text)
    try:
        reply = reply_to_turn(turn, thread_id, turn_uses_documents)
    except ConversationUnavailable:
        pending.pop(thread_id, None)
        reset_chat()
        st.rerun()
    except Exception as exc:
        logger.warning("Chat turn failed (%s)", type(exc).__name__)
        st.error("Could not complete the reply. You can retry this message.")
        if prompt:
            st.button("Retry reply")
        return

    pending.pop(thread_id)
    if not already_shown:
        st.session_state.messages.append({"id": turn.id, "role": "user", "content": turn.text})
    st.session_state.messages.append({
        "id": reply.id,
        "role": "assistant",
        "content": reply.content,
        "rag": reply.response_metadata.get("rag"),
    })
    if title in (None, "New Chat"):
        new_title = run_async(generate_title_with_ai(st.session_state.messages, thread_id=thread_id))
        try:
            set_title(thread_id, new_title)
        except ConversationUnavailable:
            reset_chat()
        st.rerun()
    if not prompt:
        st.rerun()


def main():
    st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="centered")
    st.title("AI Chatbot")
    user = dict(st.user)
    if not user.get("is_logged_in"):
        st.session_state.clear()
        if st.button("Sign in with Google", type="primary"):
            try:
                st.login("google")
            except StreamlitAuthError:
                st.error("Google sign-in is unavailable. Check the app's authentication settings.")
        st.stop()

    try:
        account = run_async(resolve_google_session(user))
    except PermissionError:
        st.session_state.clear()
        st.logout()
        st.stop()
    except Exception as exc:
        logger.error("Could not open the signed-in session (%s)", type(exc).__name__)
        st.error("Could not open your account. Try again in a moment.")
        st.stop()

    with account_session(account):
        show_chat(account)


main()
