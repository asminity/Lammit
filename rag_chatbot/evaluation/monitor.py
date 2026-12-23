"""Local viewer for offline retrieval runs. Reads benchmark outputs without API calls."""

import csv
import json
from pathlib import Path

import streamlit as st
from corpus import read_dataset

ROOT = Path(__file__).resolve().parent


def read_rows(path):
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


st.set_page_config(page_title="Constitution retrieval", layout="wide")
st.title("Constitution of India · Retrieval evaluation")
history = []
history_path = ROOT / "history.csv"
if history_path.exists():
    with history_path.open(encoding="utf-8") as stream:
        history = list(csv.DictReader(stream))
if not history:
    st.info("No evaluation runs yet.")
    st.stop()
runs = {row["run"]: row["label"] for row in history}
choices = list(reversed(runs))
latest_gate = next(
    (i for i, key in enumerate(choices) if any((ROOT / "runs" / key).glob("gate-*.jsonl"))), 0
)
run = st.sidebar.selectbox(
    "Run", choices, index=latest_gate, format_func=lambda key: f"{runs[key]} · {key[:15]}"
)
folder = ROOT / "runs" / run
cases = {row["id"]: row for row in read_dataset("gold.jsonl")}
results = read_rows(folder / "rankings.jsonl")
split = st.sidebar.radio("Split", sorted({r["split"] for r in results}, reverse=True))
results = [r for r in results if r["split"] == split]
category = st.sidebar.selectbox("Question type", ["All"] + sorted({r["category"] for r in results}))
if category != "All":
    results = [r for r in results if r["category"] == category]
ids = sorted({r["id"] for r in results})
methods = sorted({r["method"] for r in results})
controls = sum(not cases[key]["answerable"] for key in ids)
st.caption(
    f"{len(ids)-controls} scored questions · {controls} unanswerable controls · PDF edition 1 May 2026"
)
summary = []
for method in methods:
    group = [r["scores"] for r in results if r["method"] == method and r["scores"]]
    if group:
        values = {key: round(sum(row[key] for row in group) / len(group), 4) for key in group[0]}
        summary.append({"Method": method, **values})
if summary:
    st.dataframe(summary, hide_index=True)
    st.caption(
        "Hit@5 counts any labeled passage. Recall@5 measures the fraction found. Complete@5 requires every labeled passage."
    )
with st.expander("Run history and search latency"):
    st.caption(
        "Full split scores. Search milliseconds exclude document loading, embeddings, T5 and generation."
    )
    st.dataframe([r for r in history if r["split"] == split], hide_index=True)

gates = {}
for path in sorted(folder.glob("gate-*.jsonl")):
    gates[path.stem] = {r["id"]: r for r in read_rows(path) if r["id"] in ids}
for name, records in gates.items():
    hits = [r for r in records.values() if r["retrieved_hit"]]
    rejected = sum(r["decision"] == "incorrect" for r in hits)
    st.write(
        f"{name} · {len(records)}/{len(ids)} evaluated · {rejected}/{len(hits)} retrieval hits routed away from local evidence"
    )

st.subheader("Inspect evidence")
misses = st.checkbox("Show questions with missing evidence in at least one method")
if misses:
    ids = sorted({r["id"] for r in results if r["missing"]})
if not ids:
    st.info("No matching questions.")
    st.stop()
key = st.selectbox("Question", ids, format_func=lambda k: f"{k} · {cases[k]['question']}")
case = cases[key]
st.write(
    case["reference_answer"]
    or "The PDF does not supply a complete answer. Check abstention separately."
)
st.dataframe(
    [
        {
            "Method": r["method"],
            "Top five in order": ", ".join(r["top5"]),
            "Missing labels": ", ".join(r["missing"]),
            "Search ms": round(r["ms"], 3),
        }
        for r in results
        if r["id"] == key
    ],
    hide_index=True,
)
for name, records in gates.items():
    if key in records:
        record = records[key]
        st.write(f"{name} · {record['decision']} · scores in retrieval order")
        st.code("  ".join(f"{x:.3f}" for x in record["scores"]))
if not (folder / "corpus.sha256").exists():
    st.info("Historical run. The original evidence chunks have been removed.")
    st.stop()
for excerpt in case["evidence"]:
    with st.expander(f"PDF page {excerpt['page']} · {excerpt['id']}"):
        st.text(excerpt["text"])
