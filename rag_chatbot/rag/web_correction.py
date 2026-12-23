import asyncio
import os

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from CONFIG import config
from crag_evaluator import local_crag
from rag.web_passages import fetch_pages
from ranking import BM25
from rag.query_rewriting import rewrite_query
from rag.state import RAGState
from rag.web import search_web


def add_web_evidence(state: RAGState):
    question = state["question"]
    query = rewrite_query(question) if os.getenv("SERPAPI_API_KEY", "").strip() else question
    urls, notice = search_web(query)
    sources = {}
    if urls:
        pages = asyncio.run(fetch_pages(urls))
        for url, passages in zip(urls, pages, strict=True):
            for passage in passages:
                sources.setdefault(passage, url)

    passages = list(sources)
    if len(passages) > config.WEB_PREFILTER_K:
        ranked_ids = BM25(passages).search(question + " " + query, config.WEB_PREFILTER_K)
        # Fill any remaining places in search order for paraphrases with no word overlap.
        ids = list(dict.fromkeys(ranked_ids + list(range(len(passages)))))
        passages = [passages[i] for i in ids[: config.WEB_PREFILTER_K]]
    scores = local_crag.score_passages(question, passages)
    ranked = sorted(zip(passages, scores, strict=True), key=lambda pair: pair[1], reverse=True)
    evidence = [state["context"]] if state["context"] else []
    kept = [(text, score) for text, score in ranked if score >= config.CRAG_MIN_SCORE][
        : config.FINAL_TOP_K
    ]
    labels = list(state.get("source_labels", []))
    for text, score in kept:
        labels.append(sources[text])
        evidence.append(f"Web source: {sources[text]}\n{text}")

    if not notice and not kept:
        notice = (
            "No extracted web passages met the relevance threshold."
            if passages
            else "No readable web passages were found."
        )
    return {
        "context": "\n\n".join(evidence),
        "source_labels": list(dict.fromkeys(labels)),
        "search_notice": notice,
        "search_query": query,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Show the search query and top web passages.")
    parser.add_argument("question", nargs="?", default="Top 5 batsmen in ODI by runs")
    result = add_web_evidence({"question": parser.parse_args().question, "context": ""})
    print("Search query:", result["search_query"])
    if result["search_notice"]:
        print(result["search_notice"])
    print(result["context"])
