"""Adapter for the standalone synchronous CRAG pipeline. Run in a worker thread."""

import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

# The standalone app and CLI resolve their modules from this directory.
RAG_ROOT = str(Path(__file__).resolve().parents[1] / "rag_chatbot")
if RAG_ROOT not in sys.path:
    sys.path.insert(0, RAG_ROOT)

from rag import build_rag_app, load_pdf_documents, load_text_documents
from rag.vectorstore import ThreadRetriever, create_retriever


def index_file(thread_id: str, filename: str, data: bytes):
    name = Path(filename).name
    suffix = Path(name).suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise ValueError("Choose a PDF or UTF-8 text file.")
    with TemporaryDirectory() as directory:
        path = Path(directory) / ("upload" + suffix)
        path.write_bytes(data)
        loader = load_pdf_documents if suffix == ".pdf" else load_text_documents
        pages = loader(str(path))
    retriever, count = create_retriever(
        pages,
        thread_id=thread_id,
        filename=name,
        file_hash=hashlib.sha256(data).hexdigest(),
    )
    return count, retriever.reused


def answer_question(thread_id, ids, question):
    graph = build_rag_app(ThreadRetriever(thread_id, ids))
    result = graph.invoke({"question": question, "context": "", "answer": ""})
    if result["cache_hit"]:
        return result["answer"], {
            "cache_hit": True,
            "cache_match": result["cache_match"],
            "sources": result["source_labels"],
        }
    evidence = {
        k: result[k]
        for k in ("decision", "context", "search_query", "search_notice", "cache_hit")
    }
    return result["answer"], evidence
