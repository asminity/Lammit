"""Compare retrieval rankings against fixed, source-anchored judgments."""

import argparse
import csv
import hashlib
import json
import math
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from dotenv import load_dotenv

from corpus import load_corpus, read_dataset

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from ranking import BM25, fuse

MODEL = "text-embedding-3-small"


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def embeddings(texts, cache):
    from langchain_openai import OpenAIEmbeddings

    target = cache / (fingerprint([MODEL, texts]) + ".npy")
    if not target.exists():
        model = OpenAIEmbeddings(model=MODEL, max_retries=1, request_timeout=60)
        vectors = model.embed_documents(texts, chunk_size=128)
        np.save(target, np.asarray(vectors, dtype="float32"))
    return np.load(target, allow_pickle=False)


def metrics(ranking, gold):
    hits = [rank for rank, key in enumerate(ranking, 1) if key in gold]
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(5, len(gold)) + 1))
    return {
        "hit1": int(1 in hits),
        "hit5": int(bool(hits)),
        "recall5": len(hits) / len(gold),
        "complete5": int(len(hits) == len(gold)),
        "mrr5": 1 / hits[0] if hits else 0,
        "ndcg5": sum(1 / math.log2(rank + 1) for rank in hits) / ideal,
    }


def validate(rows, chunks):
    lookup = {c["id"]: c for c in chunks}
    assert len(lookup) == len(chunks)
    assert len({r["id"] for r in rows}) == len({r["question"] for r in rows}) == len(rows)
    splits = defaultdict(set)
    for row in rows:
        assert bool(row["reference_answer"]) == row["answerable"] == bool(row["evidence"])
        for item in row["evidence"]:
            if lookup.get(item["id"]) != item:
                raise ValueError(f"Source mismatch in {row['id']}")
            splits[item["page"]].add(row["split"])
    assert all(len(labels) == 1 for labels in splits.values()), "Evidence page shared across splits"


def evaluate(rows, chunks, cache, sparse_only):
    texts = [chunk["text"] for chunk in chunks]
    bm25 = BM25(texts)
    if not sparse_only:
        import faiss

        vectors = embeddings(texts, cache)
        index = faiss.IndexFlatL2(vectors.shape[1])
        index.add(vectors)
        queries = embeddings([row["question"] for row in rows], cache)

    for i, row in enumerate(rows):
        start = perf_counter()
        sparse = bm25.search(row["question"])
        sparse_ms = (perf_counter() - start) * 1000
        runs = {"bm25": (sparse, sparse_ms)}
        if not sparse_only:
            start = perf_counter()
            dense = index.search(queries[i : i + 1], 20)[1][0].tolist()
            dense_ms = (perf_counter() - start) * 1000
            runs["faiss"] = (dense, dense_ms)
            start = perf_counter()
            hybrid = fuse(dense, sparse)
            runs["rrf"] = (hybrid, dense_ms + sparse_ms + (perf_counter() - start) * 1000)
        gold = {item["id"] for item in row["evidence"]}
        for method, (ranking, latency) in runs.items():
            ids = [chunks[j]["id"] for j in ranking[:5]]
            yield dict(
                id=row["id"],
                split=row["split"],
                category=row["category"],
                method=method,
                top5=ids,
                missing=sorted(gold.difference(ids)),
                ms=latency,
                scores=metrics(ids, gold) if gold else None,
            )


def score_external(path, rows, chunks):
    """Accept ranked chunk IDs from any retriever using the benchmark corpus."""
    known = {chunk["id"] for chunk in chunks}
    predictions = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if item["id"] in predictions:
            raise ValueError(f"Duplicate prediction for {item['id']}")
        predictions[item["id"]] = item
    for row in rows:
        item = predictions[row["id"]]
        ids = item["top5"]
        if len(ids) > 5 or len(ids) != len(set(ids)) or not known.issuperset(ids):
            raise ValueError(f"Invalid or repeated chunk IDs for {row['id']}")
        if not math.isfinite(item["ms"]) or item["ms"] < 0:
            raise ValueError(f"Invalid latency for {row['id']}")
        gold = {c["id"] for c in row["evidence"]}
        yield dict(
            id=row["id"],
            split=row["split"],
            category=row["category"],
            method="external",
            top5=ids,
            missing=sorted(gold.difference(ids)),
            ms=item["ms"],
            scores=metrics(ids, gold) if gold else None,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--label", required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--sparse-only", action="store_true")
    modes.add_argument("--predictions", type=Path, help="JSONL rows with id, top5 and ms")
    parser.add_argument(
        "--export-chunks", type=Path, help="Write a JSONL corpus for other retrievers"
    )
    parser.add_argument("--split", choices=["dev", "test", "both"], default="dev")
    args = parser.parse_args()
    load_dotenv(ROOT.parents[1] / ".env")
    cache = Path(tempfile.gettempdir()) / "coi_retrieval_benchmark"
    cache.mkdir(exist_ok=True)
    chunks = load_corpus(args.pdf)
    rows = read_dataset("gold.jsonl")
    validate(rows, chunks)
    if args.split != "both":
        rows = [row for row in rows if row["split"] == args.split]
    if args.export_chunks:
        args.export_chunks.write_text(
            "".join(json.dumps(c) + "\n" for c in chunks), encoding="utf-8"
        )
    if args.predictions:
        results = list(score_external(args.predictions, rows, chunks))
    else:
        results = list(evaluate(rows, chunks, cache, args.sparse_only))
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = ROOT / "runs" / run_id
    folder.mkdir(parents=True)
    (folder / "corpus.sha256").write_text(fingerprint(chunks))
    (folder / "rankings.jsonl").write_text("".join(json.dumps(x) + "\n" for x in results))
    summary = []
    for split, method in sorted({(x["split"], x["method"]) for x in results}):
        group = [x for x in results if x["split"] == split and x["method"] == method]
        scored = [x["scores"] for x in group if x["scores"]]
        means = {key: round(float(np.mean([s[key] for s in scored])), 4) for key in scored[0]}
        p50, p95 = np.percentile([x["ms"] for x in group], [50, 95])
        summary.append(
            dict(
                run=run_id,
                label=args.label,
                split=split,
                method=method,
                scored=len(scored),
                controls=len(group) - len(scored),
                **means,
                p50_ms=round(float(p50), 3),
                p95_ms=round(float(p95), 3),
                dataset=fingerprint([r for r in rows if r["split"] == split]),
                corpus=fingerprint(chunks),
                model=MODEL if method in ("faiss", "rrf") else "",
            )
        )
        print(split, method, len(scored), means)
    history = ROOT / "history.csv"
    if history.exists():
        with history.open(encoding="utf-8") as stream:
            previous = list(csv.DictReader(stream))
        for result in summary:
            for prior in reversed(previous):
                if all(prior[k] == result[k] for k in ("split", "method", "dataset", "corpus")):
                    delta = result["recall5"] - float(prior["recall5"])
                    print(
                        result["split"],
                        result["method"],
                        f"Recall@5 change vs {prior['label']}: {delta:+.2%}",
                    )
                    break
    with history.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0])
        if f.tell() == 0:
            writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
