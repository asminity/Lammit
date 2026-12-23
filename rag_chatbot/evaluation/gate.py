"""Replay stored retrieval rankings through the project's local CRAG gate."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from benchmark import ROOT, fingerprint, validate
from corpus import load_corpus, read_dataset

sys.path.insert(0, str(ROOT.parent))
from CONFIG import config
from crag_evaluator import local_crag
from rag.evaluation import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--method", default="faiss")
    args = parser.parse_args()
    chunks = load_corpus(args.pdf)
    rows = read_dataset("gold.jsonl")
    validate(rows, chunks)
    if not (args.run / "corpus.sha256").exists() or (args.run / "corpus.sha256").read_text().strip() != fingerprint(chunks):
        parser.error("This run used a different corpus.")
    texts = {c["id"]: c["text"] for c in chunks}
    cases = {row["id"]: row for row in rows}
    rankings = [json.loads(line) for line in (args.run / "rankings.jsonl").read_text().splitlines()]
    selected = [r for r in rankings if r["method"] == args.method]
    if not selected:
        parser.error("No matching retrieval method in this run")
    settings = dict(
        low=config.CRAG_LOW_SCORE, high=config.CRAG_HIGH_SCORE, minimum=config.CRAG_MIN_SCORE
    )
    version = fingerprint([settings, rows, selected, local_crag.MODEL_DIR.stat().st_mtime_ns])
    output = args.run / f"gate-{args.method}-{version[:10]}.jsonl"
    done = {}
    if output.exists():
        done = {r["id"]: r for r in map(json.loads, output.read_text().splitlines())}
    with output.open("a", encoding="utf-8") as stream:
        for result in selected:
            key = result["id"]
            if key in done:
                continue
            row = cases[key]
            ids = result["top5"]
            start = perf_counter()
            scored = evaluate({"question": row["question"], "passages": [texts[i] for i in ids]})
            gold = {x["id"] for x in row["evidence"]}
            record = dict(
                id=key,
                split=row["split"],
                answerable=row["answerable"],
                retrieved_hit=bool(gold.intersection(ids)),
                thresholds=settings,
                top5=ids,
                ms=(perf_counter() - start) * 1000,
                **scored,
            )
            done[key] = record
            print(json.dumps(record), file=stream, flush=True)
            if len(done) % 10 == 0:
                print(len(done), "questions scored", flush=True)
    for split in ("dev", "test"):
        subset = [r for r in done.values() if r["split"] == split]
        hits = [r for r in subset if r["retrieved_hit"]]
        controls = [r for r in subset if not r["answerable"]]
        print(
            split,
            "rejected despite hit",
            sum(r["decision"] == "incorrect" for r in hits),
            "/",
            len(hits),
            "controls routed correct",
            sum(r["decision"] == "correct" for r in controls),
            "/",
            len(controls),
        )


if __name__ == "__main__":
    main()
