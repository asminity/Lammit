import hashlib
import os
import tempfile
import streamlit as st

from rag.documents import STANDALONE, delete_document
from rag import (
    load_pdf_documents,
    load_text_documents,
    create_retriever,
    build_rag_app,
)

st.set_page_config(
    page_title="Document CRAG Assistant",
    page_icon="📄",
    layout="wide",
)

if "rag_app" not in st.session_state:
    st.session_state.rag_app = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "doc_meta" not in st.session_state:
    st.session_state.doc_meta = None
if "indexed_file_id" not in st.session_state:
    st.session_state.indexed_file_id = None

api_key = os.getenv("OPENAI_API_KEY", "").strip() or None

# Sidebar: Document Ingestion
with st.sidebar:
    st.title("📑 Document Ingestion")
    
    if "upload_version" not in st.session_state:
        st.session_state.upload_version = 0
    uploaded_file = st.file_uploader(
        key=f"document-{st.session_state.upload_version}",
        label="Upload a document (PDF / TXT):",
        type=["pdf", "txt"],
        help="PDFs are parsed using PyPDFLoader.",
    )

    # Process and Index Document
    if uploaded_file is not None:
        file_id = hashlib.sha256(uploaded_file.getbuffer()).hexdigest()
        
        if st.session_state.indexed_file_id != file_id:
            if not api_key:
                st.error("⚠️ Set OPENAI_API_KEY in the shared chatBOT/.env file.")
            else:
                with st.spinner("Processing document with PyPDFLoader & building vector store..."):
                    file_ext = os.path.splitext(uploaded_file.name)[1].lower()
                    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        temp_path = tmp_file.name

                    try:
                        # Load document
                        if file_ext == ".pdf":
                            docs = load_pdf_documents(temp_path)
                            loader_used = "PyPDFLoader"
                        else:
                            docs = load_text_documents(temp_path)
                            loader_used = "TextLoader"

                        # Create Retriever and LangGraph Workflow (reads all settings from .env)
                        retriever, num_chunks = create_retriever(documents=docs, filename=uploaded_file.name, file_hash=file_id)
                        rag_app = build_rag_app(retriever=retriever)

                        # Store in session state
                        st.session_state.rag_app = rag_app
                        st.session_state.indexed_file_id = file_id
                        st.session_state.doc_meta = {
                            "name": uploaded_file.name,
                            "document_id": retriever.document_id,
                            "pages": len(docs),
                            "chunks": num_chunks,
                            "loader": loader_used,
                        }
                        st.session_state.chat_history = []
                        st.success("Reused stored embeddings." if retriever.reused else "Document indexed successfully.")
                    except Exception as e:
                        st.error(f"❌ Error loading document: {e}")
                    finally:
                        if os.path.exists(temp_path):
                            os.remove(temp_path)

    # Display Document Stats in Sidebar
    if st.session_state.doc_meta:
        st.divider()
        st.write("📊 **Indexed Document Stats**")
        st.write(f"- **File:** `{st.session_state.doc_meta['name']}`")
        st.write(f"- **Pages/Docs:** `{st.session_state.doc_meta['pages']}`")
        st.write(f"- **Total Chunks:** `{st.session_state.doc_meta['chunks']}`")
        st.write(f"- **Loader:** `{st.session_state.doc_meta['loader']}`")

        if st.button("Delete indexed document"):
            delete_document(STANDALONE, st.session_state.doc_meta["document_id"])
            st.session_state.update(rag_app=None, indexed_file_id=None, doc_meta=None, chat_history=[])
            st.session_state.upload_version += 1
            st.rerun()

    if st.session_state.chat_history:
        st.divider()
        if st.button("🧹 Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()


# Main Application Area
st.title("📄 Document CRAG Assistant")
st.caption("Ask a question about your PDF or text file. When local retrieval is weak or uncertain, the assistant sends your question to web search.")

# Q&A Interface (shown once document is indexed)
if st.session_state.rag_app is not None and (uploaded_file is None or file_id == st.session_state.indexed_file_id):
    col1, col2 = st.columns([4, 1])
    with col1:
        st.write(f"Active Document: **{st.session_state.doc_meta['name']}**")
    with col2:
        st.badge("Ready", color="green")

    # Chat input
    user_query = st.chat_input("Ask a question about the uploaded document...")

    # Display previous conversation
    for chat in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(chat["question"])
        with st.chat_message("assistant"):
            st.write(chat["answer"])
            if chat.get("cache_hit"):
                st.caption(f"Cached answer ({chat['cache_match']})" if chat.get("cache_match") else "Cached answer")
                if chat.get("source_labels"):
                    st.text("\n".join(chat["source_labels"]))
            if chat.get("decision"):
                st.caption(f"Local retrieval: {chat['decision']}")
            if chat.get("search_query"):
                st.text("Search query: " + chat["search_query"])
            if chat.get("search_notice"):
                st.info(chat["search_notice"])
            if chat.get("context"):
                with st.expander("🔍 View Selected Passages"):
                    st.text(chat["context"])

    # Handle new query
    if user_query:
        with st.chat_message("user"):
            st.write(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving context & generating answer with LangGraph..."):
                try:
                    result = st.session_state.rag_app.invoke({
                        "question": user_query,
                        "context": "",
                        "answer": "",
                    })
                    answer = result.get("answer", "No answer generated.")
                    context = result.get("context", "")

                    st.write(answer)
                    if result["cache_hit"]:
                        st.caption(f"Cached answer ({result['cache_match']})")
                        if result["source_labels"]:
                            st.text("\n".join(result["source_labels"]))
                    else:
                        st.caption(f"Local retrieval: {result['decision']}")
                    if result["search_query"]:
                        st.text("Search query: " + result["search_query"])
                    if result["search_notice"]:
                        st.info(result["search_notice"])
                    if context:
                        with st.expander("🔍 View Selected Passages"):
                            st.text(context)

                    # Save to conversation history
                    st.session_state.chat_history.append({
                        "question": user_query,
                        "answer": answer,
                        "context": context,
                        "decision": result.get("decision"),
                        "cache_hit": result["cache_hit"],
                        "cache_match": result.get("cache_match"),
                        "source_labels": result.get("source_labels", []),
                        "search_query": result["search_query"],
                        "search_notice": result["search_notice"],
                    })
                except Exception as e:
                    st.error(f"Error during query execution: {e}")
