from typing import Literal, TypedDict


class RAGState(TypedDict):
    question: str
    answer_key: str
    cache_hit: bool
    cache_match: Literal["exact", "semantic"]
    cache_thread: str
    cache_scope: str
    semantic_guard: str
    question_embedding: list[float]
    sources: dict[str, str]
    source_labels: list[str]
    parents: dict[str, str]
    passages: list[str]
    scores: list[float]
    decision: Literal["correct", "incorrect", "ambiguous"]
    context: str
    search_query: str
    search_notice: str
    answer: str
