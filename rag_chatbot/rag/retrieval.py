from pathlib import Path

from CONFIG import config
from crag_evaluator.local_crag import evaluator_version
from rag.state import RAGState
import rag_cache


def create_retrieve_node(retriever):
    thread = getattr(retriever, "thread_id", None)
    ids = sorted(set(map(str, getattr(retriever, "ids", ()))))
    settings = {
        k: v for k, v in vars(config).items() if k.isupper() and k != "POSTGRES_URI"
    }
    versions = {p.name: p.stat().st_mtime_ns for p in Path(__file__).parent.glob("*.py")}
    scope = rag_cache.key("pipeline", thread, ids, settings, versions, evaluator_version())

    def retrieve(state: RAGState):
        question = state["question"]
        cache = {}
        if thread and ids and config.ANSWER_TTL > 0:
            key = rag_cache.key("answer", scope, question)
            guard = rag_cache.semantic_guard(question)
            cached = rag_cache.read_answer(thread, ids, scope, key, guard)
            match = "exact"
            if cached is None:
                vector = retriever.model.embed_query(question)
                cached = rag_cache.read_answer(thread, ids, scope, key, guard, vector)
                match = "semantic"
            if cached:
                return {
                    "answer": cached[0],
                    "source_labels": cached[1],
                    "cache_hit": True,
                    "cache_match": match,
                    "answer_key": key,
                    "context": "",
                    "search_query": "",
                    "search_notice": "",
                }
            cache = {
                "answer_key": key,
                "cache_thread": thread,
                "cache_scope": scope,
                "semantic_guard": guard,
                "question_embedding": vector,
            }
            docs = retriever.invoke(question, vector=vector)
        else:
            docs = retriever.invoke(question)
        parents = {}
        sources = {}
        for doc in docs:
            if doc.page_content.strip():
                if doc.metadata.get("filename"):
                    label = f"{doc.metadata['filename']} · page {doc.metadata['page']}"
                    sources.setdefault(doc.page_content, label)
                parents.setdefault(
                    doc.page_content, doc.metadata.get("parent_text", doc.page_content)
                )
        return {
            "passages": list(parents),
            "parents": parents,
            "sources": sources,
            "context": "",
            "search_notice": "",
            "search_query": "",
            **cache,
            "cache_hit": False,
        }

    return retrieve
