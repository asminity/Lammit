# Document CRAG Assistant

Ask a question about a PDF or text file, then inspect the passages behind the answer. Both the main chatbot and the standalone Streamlit app use [Corrective RAG](https://arxiv.org/abs/2401.15884) to decide when to rely on the upload, consult the web, or use both.

[Quick start](#quick-start) · [Decision graph](#how-a-question-travels) · [Retrieval](#inside-the-retriever) · [Storage](#storage-and-cache-lifetimes) · [Dataset](#retrieval-lab)

## Quick start

Place the Mindie CRAG T5 checkpoint at `rag_chatbot/crag_evaluator/models/mindie-crag/model.safetensors` before running document Q&A. The evaluator loads the weights locally. Git tracks the tokenizer and model configuration only.

Use PostgreSQL with the `vector` extension enabled in the target database and the shared Python environment. Create or update `chatBOT/.env` with your own values. The database user needs permission to create the [application tables](../backend/sql/schema.sql) on first use.

```dotenv
OPENAI_API_KEY=your_key
POSTGRES_URI=postgresql://user:password@localhost:5432/langgraph

# Optional web search and caching
SERPAPI_API_KEY=
ANSWER_TTL=86400
SEMANTIC_CACHE_THRESHOLD=0.95
```

### Main chatbot

From the project root in the existing chatbot environment, run the following commands in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pip install -r rag_chatbot\requirements.txt
.\.venv\Scripts\python.exe -m streamlit run frontend\app.py
```

Use **+** to attach one or more PDFs or UTF-8 text files. Send the files alone or with a self-contained question. **Use documents** switches between CRAG and regular streaming chat with tools. Each upload enables document mode. The [chat graph](../backend/chatbot.py) runs [document Q&A](../backend/document_chat.py) in a worker thread.

Reopen a conversation to see its files and prior evidence. Removing a file excludes it from future retrieval. Previous answers and excerpts remain in the conversation. Deleting the conversation removes its checkpoints and indexed files. The standalone app uses a separate workspace.

### Standalone app

Run from the repository root in PowerShell. The [Streamlit settings](.streamlit/config.toml) disable file watching to avoid optional Transformers vision imports. Restart after code changes.

```powershell
Set-Location rag_chatbot
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe -m streamlit run app.py
```

1. Upload a **text-based PDF or UTF-8 TXT** in [Streamlit](app.py). Check the loader, pages and chunks in the sidebar.
2. Ask a self-contained question. Chat history is display-only. Clearing it keeps the index.
3. Open **View Selected Passages** to inspect the evidence. Each turn shows the local decision and, when applicable, the full search query and any search notice.

> **Data flow** · OpenAI receives text for embeddings and selected evidence for generation or recovery. Web correction can send the question to OpenAI for rewriting and the query to SerpApi. The app fetches public pages directly. T5 scoring runs locally.

## How a question travels

```mermaid
flowchart TD
    Q([Question]) --> C{Exact answer cached?}
    C -->|Yes| A([Show answer and evidence])
    C -->|No| S{Semantic match?}
    S -->|Yes| A
    S -->|No| H[Hybrid retrieval] --> T{Best T5 score}
    T -->|Correct or ambiguous| L[Refine local evidence]
    T -->|Incorrect or no hits| W[Search the web]
    L -->|Correct with evidence| G[Generate or explain the gap]
    L -->|Ambiguous or empty| W
    W -->|Evidence or no candidates| G
    W -->|Empty with candidates| R[Recheck original passages]
    R --> G --> A
    classDef local fill:#dcfce7,stroke:#15803d,color:#14532d
    classDef web fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class H,L,R local
    class W web
```

[LangGraph](rag/graph.py) routes on the strongest raw [T5 score](rag/evaluation.py). The decision describes local retrieval quality. It does not measure answer accuracy.

| Best score | Decision | Evidence strategy |
| --- | --- | --- |
| Above +0.5 | **Correct** | Refine the upload. Search only if refinement leaves nothing. |
| −0.5 through +0.5 inclusive | **Ambiguous** | Keep useful local strips and add web evidence. |
| Below −0.5 or no hits | **Incorrect** | Search first. Local candidates remain available for recovery. |

<details>
<summary><strong>Predict the route</strong> · The best child scores +0.50 and one local strip scores −0.15. Does the app search?</summary>

**Yes.** Both boundary values are ambiguous. The strip clears the separate −0.2 minimum, so the app keeps it while searching. If search fails, the answer can still use that strip. At +0.51 with the same strip, the graph skips search.

</details>

<details>
<summary><strong>Inspect the evidence</strong> · Local refinement, web extraction and recovery</summary>

- **Local** · [Mindie T5](crag_evaluator/local_crag.py) loads once per process on CPU and scores question–passage pairs in batches of four, truncated to 512 tokens. [Refinement](rag/refinement.py) expands children scoring at least −0.5 to their parents, groups 2–4 nonblank lines, preserves single-line passages and scores unseen strips. Unique strips scoring at least −0.2 survive.
- **Search** · With a search key, the [rewriter](rag/query_rewriting.py) preserves language, names, dates and constraints, falling back to the original question on an API error. [Google via SerpApi](rag/web.py) prioritizes Wikipedia among distinct URLs and retries a timeout once (20 then 30 seconds).
- **Extraction** · The [async fetcher](rag/web_passages.py) checks public addresses and redirects, fetching up to five HTML pages concurrently. It skips failed or oversized pages (3 MB), removes navigation and extracts paragraphs and labeled table rows, up to 80 passages per page and 180 words per passage.
- **Selection** · [Web correction](rag/web_correction.py) deduplicates passages, uses BM25 to shortlist up to 20 and fills gaps in search order. T5 reranks against the original question. Up to five passages scoring at least −0.2 join the [context](rag/state.py) with source URLs. Search notices stay separate.
- **Recovery** · If context is empty but local candidates exist, [one GPT call](rag/recovery.py) selects supporting indices. [Generation](rag/generation.py) receives all selected original excerpts, numbered for citation. The prompt asks for direct answers, gaps and conflicts, and treats retrieved instructions as data. Empty context returns an explicit fallback without generation. A wording check guards document-specific questions when only web evidence survives.

</details>

## Inside the retriever

```mermaid
flowchart LR
    P[Page or section] --> B[Parent · up to 3000 chars]
    B --> C[Child · 1000 chars max]
    C --> D[Dense · 20]
    C --> S[BM25 · 20]
    D --> F[RRF · 12]
    S --> F
    F --> K[Up to 5 distinct parents]
```

[Chunking](chunking.py) detects headings, keeps short sections together and prefers natural breaks. Children overlap by **200 characters** within a parent. The [hybrid retriever](rag/vectorstore.py) combines semantic matches with exact terms. [Reciprocal rank fusion](ranking.py) adds `1 / (60 + rank)` per list and keeps the highest-ranked child per parent. T5 grades the child before expansion.

<details>
<summary><strong>Tune the defaults</strong> · Models, cutoffs and candidate counts</summary>

Set environment overrides in the shared `.env`. See [config.py](CONFIG/config.py) for the full configuration.

| Setting | Default |
| --- | --- |
| `OPENAI_MODEL` / `CRAG_REWRITE_MODEL` | `gpt-4o-mini` for both |
| `OPENAI_TEMPERATURE` | `0.0` for answers |
| `EMBEDDING_MODEL` | `text-embedding-3-small` · 1,536 dimensions |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` characters |
| `CRAG_LOW_SCORE` / `CRAG_HIGH_SCORE` / `CRAG_MIN_SCORE` | `-0.5` / `0.5` / `-0.2` |
| `ANSWER_TTL` | `86400` seconds |

Candidate limits are Python constants in config.py. Adjust `DENSE_TOP_K`, `BM25_TOP_K`, `RRF_K`, `FUSION_TOP_K`, `WEB_PREFILTER_K` and `FINAL_TOP_K` there.

</details>

## Storage and cache lifetimes

[PostgreSQL](rag/documents.py) persists documents and child embeddings. **pgvector** ranks 1,536-dimensional embeddings by exact cosine distance (`<=>`) within the active thread and file selection. PostgreSQL returns up to 20 dense matches. Python ranks the chunk text with BM25 and merges both lists using RRF. FAISS is used in the offline benchmark.

| Stored item | Location | Reuse window |
| --- | --- | --- |
| Document vectors | PostgreSQL | Until deletion or index rebuild |
| Answers, source labels and question vectors | PostgreSQL | 24 hours by default, capped at 1 hour for time-sensitive web answers |

<details>
<summary><strong>What happens when I rename, replace or delete a file?</strong></summary>

[Ingestion](rag/loader.py) uses a temporary upload file. SHA-256 identifies identical bytes within the standalone workspace. A renamed file reuses matching embeddings. A changed model or chunk signature triggers a transactional rebuild. Indexing locks prevent duplicate concurrent work and repeated child text is embedded once per build.

Changed bytes create a separate document. **Delete indexed document** removes the active row and its chunks. Older uploads remain until separately deleted. Lookups verify that all selected documents still exist.

[Answer caching](rag_cache.py) scopes both lookups to the thread, sorted document IDs, pipeline settings, file versions and evaluator. An exact SHA-256 hit skips embedding. Otherwise the same query vector serves cosine lookup and retrieval. Semantic matches require a matching guard for details such as numbers and negation, plus similarity of at least 0.95 by default. Tune the threshold on representative questions. Responses with search notices bypass caching. Each write removes up to 100 expired rows.

</details>

## Retrieval lab

The [Constitution of India dataset](evaluation/constitution_1000_200/edition.json) pins the 1 May 2026 PDF by SHA-256. Its [82 questions](evaluation/constitution_1000_200/gold.jsonl) include **71 answerable cases and 11 controls** across 26 development and 56 test cases.

[523 parents](evaluation/constitution_1000_200/parents.jsonl) · [1,226 children](evaluation/constitution_1000_200/chunks.jsonl) · **84 evidence spans**

<details>
<summary><strong>Read a label and compare retrievers</strong></summary>

Each span records a one-based PDF page and zero-based character offsets with an exclusive end. Matching child IDs are alternatives for that span. For example, `p032-0000` starts at the first character of page 32. Remap spans when chunk boundaries change. The current benchmark scores the union of labeled chunks, so complete coverage can require overlapping alternatives.

The [benchmark guide](evaluation/README.md) covers BM25, FAISS, RRF and external rankings. [Replay T5 decisions](evaluation/gate.py) or [inspect saved runs](evaluation/monitor.py) by question, split and category, including hit rate, recall, complete coverage, MRR, nDCG and search latency.

</details>
