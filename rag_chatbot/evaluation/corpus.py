"""Read the frozen structure-aware Constitution dataset."""

import hashlib
import json
from pathlib import Path

DATASET = Path(__file__).resolve().parent / "constitution_1000_200"


def read_dataset(name):
    with (DATASET / name).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_corpus(pdf: Path):
    edition = json.loads((DATASET / "edition.json").read_text(encoding="utf-8"))
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != edition["sha256"]:
        raise ValueError("Wrong PDF edition. Check edition.json before comparing scores.")
    chunks = read_dataset("chunks.jsonl")
    if len(chunks) != edition["chunks"]:
        raise ValueError("Chunk count differs from edition.json")
    return chunks
