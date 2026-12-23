from CONFIG import config
from crag_evaluator import local_crag
from rag.state import RAGState


def evaluate(state: RAGState):
    passages = state["passages"]
    scores = local_crag.score_passages(state["question"], passages)
    best = max(scores, default=float("-inf"))
    if best > config.CRAG_HIGH_SCORE:
        decision = "correct"
    elif best < config.CRAG_LOW_SCORE:
        decision = "incorrect"
    else:
        decision = "ambiguous"
    return {"decision": decision, "scores": scores}
