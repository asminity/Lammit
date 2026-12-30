"""Adapter for the standalone synchronous CRAG pipeline. Run in a worker thread."""

import asyncio
import hashlib
import sys
from contextvars import Context
from pathlib import Path
from tempfile import TemporaryDirectory

from pypdf.errors import PyPdfError

from backend.storage import list_documents, owned_thread

# The standalone app and CLI resolve their modules from this directory.
RAG_ROOT = str(Path(__file__).resolve().parents[1] / "rag_chatbot")
if RAG_ROOT not in sys.path:
    sys.path.insert(0, RAG_ROOT)

async def index_file(thread_id: str, filename: str, data: bytes):
    async with owned_thread(thread_id):
        worker = asyncio.create_task(asyncio.to_thread(_index_file, thread_id, filename, data))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            await asyncio.gather(worker, return_exceptions=True)
            raise


def _index_file(thread_id: str, filename: str, data: bytes):
    from rag import load_pdf_documents, load_text_documents
    from rag.vectorstore import create_retriever

    name = Path(filename).name
    suffix = Path(name).suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise ValueError("Choose a PDF or UTF-8 text file.")
    with TemporaryDirectory() as directory:
        path = Path(directory) / ("upload" + suffix)
        path.write_bytes(data)
        loader = load_pdf_documents if suffix == ".pdf" else load_text_documents
        try:
            pages = loader(str(path))
        except PyPdfError as exc:
            raise ValueError("Choose a readable, unencrypted PDF.") from exc
        except RuntimeError as exc:
            if isinstance(exc.__cause__, UnicodeError):
                raise ValueError("Choose a UTF-8 text file.") from exc
            raise
    retriever, count = create_retriever(
        pages,
        thread_id=thread_id,
        filename=name,
        file_hash=hashlib.sha256(data).hexdigest(),
    )
    return count, retriever.reused


async def answer_question(thread_id, question):
    ids = [doc["id"] for doc in await list_documents(thread_id)]
    if not ids:
        raise ValueError("The attachments were removed. Refresh this conversation.")
    # Keep the sync graph and its internal LLM streams out of chat checkpoints.
    return await asyncio.to_thread(Context().run, _answer_question, thread_id, ids, question)


def _answer_question(thread_id, ids, question):
    from rag import build_rag_app
    from rag.vectorstore import ThreadRetriever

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
