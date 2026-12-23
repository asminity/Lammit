from langgraph.graph import END, START, StateGraph

from rag.evaluation import evaluate
from rag.generation import create_generate_node
from rag.recovery import recover_local
from rag.refinement import refine_local
from rag.retrieval import create_retrieve_node
from rag.web_correction import add_web_evidence
from rag.state import RAGState


def route_after_refinement(state: RAGState):
    if state["decision"] == "correct" and state["context"].strip():
        return "generate"
    return "search_web"


def build_rag_app(retriever):
    """Choose the evidence source from the evaluator's strongest local score."""
    graph = StateGraph(RAGState)
    graph.add_node("retrieve", create_retrieve_node(retriever))
    graph.add_node("evaluate", evaluate)
    graph.add_node("refine_local", refine_local)
    graph.add_node("search_web", add_web_evidence)
    graph.add_node("recover_local", recover_local)
    graph.add_node("generate", create_generate_node())

    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges(
        "retrieve", lambda state: END if state["cache_hit"] else "evaluate", [END, "evaluate"]
    )
    graph.add_conditional_edges("evaluate", lambda state: state["decision"], {
        "correct": "refine_local", "ambiguous": "refine_local", "incorrect": "search_web",
    })
    graph.add_conditional_edges("refine_local", route_after_refinement, ["generate", "search_web"])
    graph.add_conditional_edges(
        "search_web",
        lambda state: "recover_local" if not state["context"] and state["passages"] else "generate",
        ["recover_local", "generate"],
    )
    graph.add_edge("recover_local", "generate")
    graph.add_edge("generate", END)
    return graph.compile()
