# Constitution retrieval benchmark

Use this benchmark to compare rankers on the same extracted text. The source is the 402-page Government of India edition dated 1 May 2026. The PDF is read locally from the path you provide. The edition manifest pins its SHA-256 digest.

## Dataset

The 82 cases in [constitution_1000_200/gold.jsonl](constitution_1000_200/gold.jsonl) were authored against the PDF before ranking the candidate systems. Each case has a stable question ID, split, category, question, answerability flag, short reference answer, provision and one or more labeled evidence chunks. Each evidence object contains the exact extracted text, a one-based PDF page and a zero-based character offset in the extracted page. For example, p040-1379 starts at offset 1379 on PDF page 40. The ID is scoped to this PDF and extraction version. Store it in chunk metadata when comparing PostgreSQL results. Database-generated row IDs may change during import.

- Development has 23 answerable questions and 3 controls. Use this split to adjust retrieval settings.
- Test has 48 answerable questions and 8 controls. The two splits have disjoint labeled evidence pages. Both search the entire PDF.
- The 11 controls ask for facts the PDF cannot fully establish. For instance it cites a 1973 case in a footnote but does not explain the basic structure doctrine. Controls carry no positive labels and are excluded from ranking averages.
- This is a draft benchmark with canonical supporting passages. Alternative valid passages may be unjudged. Review misses and ambiguous references with a subject expert before treating small differences as decisive. Scores measure retrieval, not the legal accuracy of generated answers.

## Run from the chatBOT root in PowerShell

```powershell
$pdf = "$env:USERPROFILE\Downloads\Constitution of india.pdf"
.\.venv\Scripts\python.exe rag_chatbot\evaluation\benchmark.py $pdf --label experiment-1
.\.venv\Scripts\python.exe -m streamlit run rag_chatbot\evaluation\monitor.py
```

The default split is dev. Select --split test or --split both explicitly. Add --sparse-only for an offline run. Dense runs use OPENAI_API_KEY from the shared .env and send the PDF chunks and benchmark questions for embedding. Embeddings are cached under the current user's temporary directory in coi_retrieval_benchmark. Cold runs require the dependencies in rag_chatbot/requirements.txt. Label validation stops a run if the PDF or labeled text changes.

The current dataset uses frozen 1,000-character chunks with 200-character overlap within parents. BM25 uses k1=1.5 and b=0.75 on lowercase runs of English letters or digits. RRF merges the first 20 results per retriever with rank constant 60 and equal weights. The monitor reads local files.

## Compare another retriever

Export the canonical corpus once, then supply one JSON object per question with the ranked unique chunk IDs and measured search time in milliseconds. Include controls and use an empty list for no results. For example:

```json
{"id":"COI-001","top5":["p032-0000"],"ms":2.4}
```

```powershell
.\.venv\Scripts\python.exe rag_chatbot\evaluation\benchmark.py $pdf --label export --sparse-only --export-chunks "$env:TEMP\constitution_chunks.jsonl"
.\.venv\Scripts\python.exe rag_chatbot\evaluation\benchmark.py $pdf --label pgvector-v1 --predictions predictions.jsonl
```

This interface compares rankers using identical chunk boundaries. Re-annotate or map the source spans before testing a different chunking strategy. Keep labels and reference answers out of the search index.

## Monitoring

Each run stores per-question rankings and missing evidence IDs in runs. History.csv records one row per method and split. The command reports changes in macro Recall@5 against the last matching method, split and fingerprints. Search p50 and p95 exclude PDF extraction, embedding API time, generation and T5 evaluation. RRF includes both searches and merging. Use the monitor to inspect each question or filter to misses.

- Hit@1 and Hit@5 measure whether any labeled passage occurs in the first one or five results.
- Recall@5 averages the fraction of each question's labeled evidence retrieved. Complete@5 requires all labeled chunks.
- MRR@5 averages reciprocal rank of the first hit, with zero for a miss. nDCG@5 uses binary relevance and logarithmic rank discounts.

To replay the production T5 decision on saved rankings, use the run folder and method. This CPU step can take many minutes. The replay saves each decision and resumes completed questions for the same inputs. It checks routing before refinement and web correction. A control routed correct signals potential false confidence.

```powershell
.\.venv\Scripts\python.exe rag_chatbot\evaluation\gate.py $pdf rag_chatbot\evaluation\runs\<run-id> --method faiss
```
