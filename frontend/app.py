import asyncio
import sys
from pathlib import Path

import streamlit as st

# Streamlit adds the entry script's directory to sys.path.
project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from backend.chatbot import ensure_initialized, turn_messages
from backend.storage import list_documents, remove_document
from backend.thread_title import generate_title_with_ai
from frontend.async_bridge import run_async, stream_async
from frontend.conversations import add_thread, init_session_state, show_conversation_sidebar


st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="centered")
init_session_state()
show_conversation_sidebar()

st.title("AI Chatbot")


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


def index_upload(thread_id, name, data):
    from backend.document_chat import index_file

    return index_file(thread_id, name, data)


# Display chat history for the active thread
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_evidence(msg.get("rag"))

# Keep the native file picker and its accessible label.
st.html(
    """
<style>
[data-testid="stChatInputFileUploadButton"] button > * { display: none; }
[data-testid="stChatInputFileUploadButton"] button::before {
    content: "+";
    font-size: 1.5rem;
    line-height: 1;
}
</style>
"""
)
thread_id = st.session_state.thread_id
submission = st.chat_input(
    "Type your message here...",
    key=f"composer_{thread_id}",
    accept_file="multiple",
    file_type=["pdf", "txt"],
)
mode_key = f"documents_{thread_id}"
errors = []
if submission and submission.files:
    with st.spinner("Indexing documents..."):
        for upload in submission.files:
            try:
                count, reused = run_async(
                    asyncio.to_thread(
                        index_upload, thread_id, upload.name, upload.getvalue()
                    )
                )
                action = "Reused" if reused else "Indexed"
                st.toast(f"{action} {upload.name} · {count} chunks")
                st.session_state[mode_key] = True
            except Exception as exc:
                errors.append(f"{upload.name}: {exc}")
    if errors:
        for error in errors:
            st.error(error)
        st.warning("Question paused. Check the attached files before sending it again.")

documents = run_async(list_documents(thread_id))
use_documents = False
if documents:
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
                run_async(remove_document(thread_id, doc["id"]))
                st.rerun()
        st.caption("Removing a file keeps previous answers and their evidence.")
    if use_documents:
        st.caption(
            "Document Q&A · Ask a standalone question. Web search may supplement your files."
        )
    else:
        st.caption("Regular chat · Document retrieval is off.")
    if (
        submission
        and submission.files
        and not errors
        and not submission.text.strip()
        and not st.session_state.thread_titles.get(thread_id)
    ):
        add_thread(thread_id, title=documents[0]["filename"])
        st.rerun()
else:
    st.caption(
        "Attach PDF or TXT files with + to ask about them. Document Q&A can use web search."
    )

if errors:
    st.stop()

if submission and (prompt := submission.text.strip()):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    config = {
        "configurable": {"thread_id": thread_id, "use_documents": use_documents},
        "metadata": {"thread_id": thread_id},
        "run_name": "chat_turn",
        "tags": ["streamlit", "chatbot"],
    }

    async def stream_turn():
        bot = await ensure_initialized()
        messages = turn_messages(await bot.aget_state(config), prompt)
        async for chunk, metadata in bot.astream(
            {"messages": messages}, config=config, stream_mode="messages"
        ):
            if metadata.get("langgraph_node") == "chat_node" and chunk.content:
                yield chunk.content

    async def document_turn():
        bot = await ensure_initialized()
        messages = turn_messages(await bot.aget_state(config), prompt)
        result = await bot.ainvoke({"messages": messages}, config=config)
        return result["messages"][-1]

    evidence = None
    with st.chat_message("assistant"):
        try:
            if use_documents:
                with st.spinner("Checking document evidence..."):
                    reply = run_async(document_turn())
                response = reply.content
                evidence = reply.response_metadata["rag"]
                st.markdown(response)
                show_evidence(evidence)
            else:
                response = st.write_stream(stream_async(stream_turn()))
        except Exception as exc:
            st.error(f"Could not complete the question. {exc}")
            st.stop()

    if response:
        st.session_state.messages.append(
            {"role": "assistant", "content": response, "rag": evidence}
        )

    if not st.session_state.thread_titles.get(thread_id):
        title = run_async(
            generate_title_with_ai(st.session_state.messages, thread_id=thread_id)
        )
        add_thread(thread_id, title=title)
        st.rerun()
