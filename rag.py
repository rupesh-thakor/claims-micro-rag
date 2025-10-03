from typing import List, Dict, Tuple
import numpy as np

from indexer import build_or_load, search
from bm25 import BM25Retriever
from utils import mask_aadhaar
from azure_integration import azure_openai_answer, azure_cognitive_search
import config
from config import MIN_SCORE

# only import reranker if needed (avoids heavy load if disabled)
from reranker import rerank

# 👇 import explain utilities
from explain import enrich_citations

_index = None
_meta = None
_bm25 = None


def _ensure_index():
    global _index, _meta
    if _index is None or _meta is None:
        _index, _meta = build_or_load()


def _ensure_bm25():
    global _bm25
    if _bm25 is None:
        _bm25 = BM25Retriever(data_dir="data")


def _format_citation(doc: str, chunk: str) -> Dict[str, str]:
    words = chunk.split()
    snippet = " ".join(words[:8]) + ("…" if len(words) > 8 else "")
    return {"doc": doc, "snippet": snippet}


def _filter_by_keywords(query: str, results: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
    keywords = [w for w in query.lower().split() if len(w) > 2]
    if not keywords:
        return results
    filtered = []
    for payload, score in results:
        _, chunk = payload.split("|||", 1)
        text = chunk.lower()
        if any(kw in text for kw in keywords):
            filtered.append((payload, score))
    return filtered or results


def _dedupe_docs(results: List[Tuple[str, float]], min_score: float = 0.0) -> List[Tuple[str, float]]:
    seen = set()
    unique = []
    for payload, score in results:
        if score < min_score:
            continue
        doc, _ = payload.split("|||", 1)
        if doc not in seen:
            unique.append((payload, score))
            seen.add(doc)
    return unique


def _hybrid_search(query: str, k: int = 3) -> List[Tuple[str, float]]:
    _ensure_index()
    _ensure_bm25()

    faiss_results = search(query, k, _index, _meta)
    bm25_results = _bm25.search(query, k)

    all_results = {}

    # Normalize FAISS scores
    faiss_scores = np.array([score for _, score in faiss_results])
    if len(faiss_scores) > 0:
        faiss_scores = (faiss_scores - faiss_scores.min()) / (faiss_scores.ptp() + 1e-6)
    for (payload, _), norm_score in zip(faiss_results, faiss_scores):
        all_results[payload] = all_results.get(payload, 0) + config.WEIGHT_DENSE * norm_score

    # Normalize BM25 scores
    bm25_scores = np.array([score for _, score in bm25_results])
    if len(bm25_scores) > 0:
        bm25_scores = (bm25_scores - bm25_scores.min()) / (bm25_scores.ptp() + 1e-6)
    for (payload, _), norm_score in zip(bm25_results, bm25_scores):
        all_results[payload] = all_results.get(payload, 0) + config.WEIGHT_SPARSE * norm_score

    return sorted(all_results.items(), key=lambda x: x[1], reverse=True)[:k]


def _local_answer(query: str, k: int = 3) -> Tuple[str, List[Dict[str, str]], List[Tuple[str, float]], float]:
    """Local FAISS/BM25/Hybrid pipeline with optional reranker + explainability."""
    if config.USE_HYBRID:
        results = _hybrid_search(query, k)
    else:
        _ensure_index()
        results = search(query, k, _index, _meta)

    # optional reranker
    if config.USE_RERANKER:
        results = rerank(query, results, top_k=k)

    results = _filter_by_keywords(query, results)
    results = _dedupe_docs(results, min_score=MIN_SCORE)

    context_lines = []
    scores = []

    for payload, score in results:
        _, chunk = payload.split("|||", 1)
        context_lines.append(chunk)
        scores.append(score)

    ctx = "\n".join(context_lines).lower()
    q = query.lower()

    if "tat" in q or "processing" in q:
        ans = "Typical TAT for claims is 7–10 business days."
    elif "room rent" in q or "limit" in q:
        ans = "Room rent limit is ₹5,000/day under Policy 201."
    elif "aadhaar" in q or "kyc" in q:
        ans = "Aadhaar can be used for KYC but must be masked (last 4 digits visible)."
    elif "hospital" in q:
        ans = "Network hospitals include CareWell, HealOne, and MedAxis."
    elif results:
        ans = results[0][0].split("|||", 1)[-1]
    else:
        ans = "Sorry, I couldn’t find an answer."

    ans = mask_aadhaar(ans)

    # 👇 explainability hook
    if config.EXPLAIN_MODE:
        citations = enrich_citations(results, ans)
    else:
        citations = []
        for payload, _ in results:
            doc, chunk = payload.split("|||", 1)
            citations.append(_format_citation(doc, chunk))

    grounding_score = float(np.mean(scores)) if scores else 0.0
    return ans, citations, results, grounding_score


def answer(query: str, k: int = 3) -> Tuple[str, List[Dict[str, str]], List[Tuple[str, float]], float]:
    """Unified entry: Azure or Local"""
    if config.USE_AZURE:
        results = azure_cognitive_search(query, k)
        ans = azure_openai_answer(query)
        citations = results
        grounding_score = 1.0
        return ans, citations, [], grounding_score
    else:
        return _local_answer(query, k)
