"""Score retrieved passages with the bundled T5 regression checkpoint."""

from functools import lru_cache
from pathlib import Path
from threading import Lock

import torch
from transformers import AutoTokenizer, T5ForSequenceClassification


MODEL_DIR = Path(__file__).resolve().parent / "models" / "fine-tuned-T5-evaluator"
_inference_lock = Lock()


@lru_cache(maxsize=1)
def _load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = T5ForSequenceClassification.from_pretrained(
        MODEL_DIR, local_files_only=True, use_safetensors=True
    ).eval()
    return tokenizer, model


def evaluator_version():
    files = [Path(__file__), *sorted(MODEL_DIR.glob("*"))]
    return [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files if p.is_file()]


@torch.inference_mode()
def score_passages(question: str, passages: list[str]) -> list[float]:
    """Return one raw relevance score per passage, in retrieval order."""
    scores = []
    if not passages:
        return scores
    # Share one CPU model across Streamlit sessions and bound peak batch memory.
    with _inference_lock:
        tokenizer, model = _load_model()
        for start in range(0, len(passages), 4):
            pairs = [f"{question} [SEP] {text}" for text in passages[start : start + 4]]
            tokens = tokenizer(
                pairs, padding=True, truncation=True, max_length=512, return_tensors="pt"
            )
            scores.extend(model(**tokens).logits.flatten().tolist())
    return scores


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["score"])
    parser.add_argument("question")
    parser.add_argument("passages", nargs="+")
    args = parser.parse_args()
    for score, text in zip(score_passages(args.question, args.passages), args.passages):
        print(f"{score:.4f}  {text}")
