"""Fuse pgvector cosine ranking with local BM25 over the same child chunks."""

import hashlib
import json

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from CONFIG import config
from chunking import split_pages
from ranking import BM25, fuse
from rag.documents import STANDALONE, connect, dense_matches, store_chunks
import rag_cache


class HybridRetriever:
    def __init__(self, chunks, parents, model, thread_id, document_id, reused=False):
        self.thread_id = thread_id
        self.document_id = document_id
        self.reused = reused
        # BM25 positions are global to this snapshot. SQL indices restart per file.
        self.positions = {
            (c.get("document_id", document_id), c.get("chunk_index", i)): i
            for i, c in enumerate(chunks)
        }
        self.ids = sorted({doc_id for doc_id, _ in self.positions})
        self.chunks = chunks
        self.parents = parents
        self.model = model
        self.sparse = BM25([chunk["text"] for chunk in chunks])

    def invoke(self, question, *, vector=None):
        if vector is None:
            vector = self.model.embed_query(question)
        matches = dense_matches(self.thread_id, self.ids, vector, config.DENSE_TOP_K)
        if not matches:
            raise ValueError(
                "The document index was removed. Refresh the conversation."
            )
        dense = [self.positions[row] for row in matches]
        sparse = self.sparse.search(question, config.BM25_TOP_K)
        candidates = fuse(dense, sparse, config.RRF_K)[: config.FUSION_TOP_K]
        selected = {}
        for index in candidates:
            child = self.chunks[index]
            parent_id = child["parent_id"]
            if parent_id not in selected:
                selected[parent_id] = Document(
                    page_content=child["text"],
                    metadata={
                        "id": child["id"],
                        "page": child["page"],
                        "filename": child.get("filename"),
                        "parent_id": parent_id,
                        "parent_text": self.parents[parent_id],
                    },
                )
            if len(selected) == config.FINAL_TOP_K:
                break
        return list(selected.values())


def create_retriever(
    documents, *, thread_id=STANDALONE, filename="document", file_hash=None
):
    pages = [doc.page_content for doc in documents]
    parents, chunks = split_pages(pages, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    if not chunks:
        raise ValueError("The document has no extractable text.")
    digest = file_hash or hashlib.sha256(json.dumps(pages).encode()).hexdigest()
    model = OpenAIEmbeddings(model=config.EMBEDDING_MODEL, dimensions=1536)
    doc_id, reused = store_chunks(thread_id, filename, digest, chunks, model)
    return HybridRetriever(chunks, parents, model, thread_id, doc_id, reused), len(
        chunks
    )


class ThreadRetriever:
    """Search one thread snapshot. Load text for BM25 only on an answer cache miss."""

    def __init__(self, thread_id, document_ids):
        self.thread_id = thread_id
        self.ids = tuple(sorted(set(map(str, document_ids))))
        self.model = OpenAIEmbeddings(model=config.EMBEDDING_MODEL, dimensions=1536)
        self.document_id = rag_cache.key("documents", thread_id, self.ids)

    def invoke(self, question, *, vector=None):
        with connect() as db:
            rows = db.execute(
                """SELECT d.document_id::text, d.filename, d.metadata->>'model',
                          c.page_number, c.metadata, c.content, c.chunk_index
                   FROM documents d JOIN document_chunks c USING (thread_id, document_id)
                   WHERE d.thread_id=%s AND d.document_id=ANY(%s::uuid[])
                   ORDER BY d.document_id, c.chunk_index""",
                (self.thread_id, list(self.ids)),
            ).fetchall()
        if not rows or {r[0] for r in rows} != set(self.ids):
            raise ValueError(
                "Attachments changed. Refresh the conversation and try again."
            )

        parents, chunks = {}, []
        for doc_id, name, model, page, meta, text, index in rows:
            if model != config.EMBEDDING_MODEL:
                raise ValueError(
                    "Embedding model changed. Re-upload the affected files."
                )
            parent = doc_id + "/" + meta["parent_id"]
            # Reassemble overlapping windows using their exact page offsets.
            offset = meta["start"] - int(parent.rsplit("-", 1)[1])
            previous = parents.get(parent, "")
            if offset > len(previous) or not text.startswith(previous[offset:]):
                raise ValueError("Incomplete document index. Re-upload the file.")
            parents[parent] = previous[:offset] + text
            chunks.append(
                dict(
                    meta,
                    page=page,
                    text=text,
                    filename=name,
                    parent_id=parent,
                    document_id=doc_id,
                    chunk_index=index,
                )
            )
        return HybridRetriever(
            chunks, parents, self.model, self.thread_id, self.document_id, True
        ).invoke(question, vector=vector)
