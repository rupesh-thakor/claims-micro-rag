# reranker.py
# Thin wrapper around a cross-encoder reranker.
# Used to rescore FAISS/BM25 hits. Falls back to CPU.

from sentence_transformers import CrossEncoder

_model = None


def _get_model():
    """Lazy-load cross-encoder on first use."""
    global _model
    if _model is None:
        # keep it simple: only one model, always CPU here
        _model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")
    return _model


def rerank(query, results, top_k: int = 3):
    """Rescore (query, chunk) pairs. Returns top_k in same format."""
    if not results:
        return []

    model = _get_model()
    pairs = [(query, payload.split("|||", 1)[1]) for payload, _ in results]
    scores = model.predict(pairs)

    out = sorted(zip([r[0] for r in results], scores), key=lambda x: x[1], reverse=True)
    return out[:top_k]
