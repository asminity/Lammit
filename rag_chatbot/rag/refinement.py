from collections.abc import Iterator

from CONFIG import config
from crag_evaluator import local_crag
from rag.state import RAGState


def group_lines(passage: str) -> Iterator[str]:
    """Keep up to four consecutive nonblank lines together within a passage."""
    lines = [line.strip() for line in passage.splitlines() if line.strip()]
    start = 0
    while start < len(lines):
        # Five remaining lines form groups of three and two.
        size = 3 if len(lines) - start == 5 else 4
        yield "\n".join(lines[start:start + size])
        start += size


def refine_local(state: RAGState):
    """Split promising passages into strips and score only previously unseen text."""
    known = dict(zip(state["passages"], state["scores"], strict=True))
    strips = {}
    for passage, score in known.items():
        if score >= config.CRAG_LOW_SCORE:
            for strip in group_lines(state.get('parents', {}).get(passage, passage)):
                strips.setdefault(strip, state.get("sources", {}).get(passage, ""))

    new = [strip for strip in strips if strip not in known]
    if new:
        known.update(zip(new, local_crag.score_passages(state["question"], new), strict=True))
    kept = [strip for strip in strips if known[strip] >= config.CRAG_MIN_SCORE]
    labels = []
    lines = []
    last_source = None
    for strip in kept:
        source = strips[strip]
        if source != last_source:
            lines.append(f"Uploaded document: {source}" if source else "Uploaded document:")
            if source:
                labels.append(source)
            last_source = source
        lines.append(strip)
    context = "\n".join(lines)
    return {"context": context, "source_labels": list(dict.fromkeys(labels))}
