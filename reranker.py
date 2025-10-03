from sentence_transformers import CrossEncoder
import torch

_model = None

def _get_model():
    global _model
    if _model is None:
        _model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")  # force CPU
    return _model

def rerank(query, results, top_k=3):
    if not results:
        return results
    model = _get_model()

    pairs = [(query, payload.split("|||", 1)[1]) for payload, _ in results]
    scores = model.predict(pairs)

    reranked = sorted(
        zip([r[0] for r in results], scores), key=lambda x: x[1], reverse=True
    )
    return reranked[:top_k]
