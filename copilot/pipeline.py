"""The copilot in one function: retrieve -> refuse or route -> generate."""
from copilot.llm import ask_llm, build_messages
from copilot.retrieval import TAU, encode, search
from copilot.router import route


def answer_question(question, encoder, index, reports, router, taxonomy, taxonomy_embeddings, client, k=5):
    """Return a dict with the answer, the routing and the source reports."""
    q = encode(encoder, [question])
    scores, ids = search(index, q, k)
    sources = reports.iloc[ids[0]].copy()
    sources['similarity'] = scores[0]

    if scores[0][0] < TAU:
        return {"refused": True, "answer": "I don't know: no similar past report was found.",
                "system": None, "team": None, "confidence": None, "sources": sources.iloc[0:0]}

    chapter, confidence = route(router, q[0], taxonomy_embeddings)
    answer = ask_llm(client, build_messages(question, sources))
    return {"refused": False, "answer": answer, "system": taxonomy[chapter]['name'],
            "team": taxonomy[chapter]['team'], "confidence": confidence, "sources": sources}