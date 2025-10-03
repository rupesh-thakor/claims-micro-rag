import numpy as np
from typing import List, Dict, Tuple

import config
from config import MIN_SCORE
from indexer import build_or_load, search
from bm25 import BM25Retriever
from utils import mask_aadhaar
from azure_integration import azure_openai_answer, azure_cognitive_search
from reranker import rerank
from explain import enrich_citations

_index = None
_meta = None
_bm25 = None


def _ensure_index():
    """lazy init for FAISS index"""
    global _index, _meta
    if _index is None or _meta is None:
        _index, _meta = build_or_load()


def _ensure_bm25():
    """lazy init for BM25 retriever"""
    global _bm25
    if _bm25 is None:
        _bm25 = BM25Retriever(data_dir="data")


def _format_citation(doc: str, chunk: str) -> Dict[str, str]:
    words = chunk.split()
    short = " ".join(words[:8]) + ("…" if len(words) > 8 else "")
    return {"doc": doc, "snippet": short}


def _filter_by_keywords(query: str, results: List[Tuple[str, float]]):
    # quick filter to avoid junk matches
    kws = [w for w in query.lower().split() if len(w) > 2]
    if not kws:
        return results
    out = []
    for payload, score in results:
        _, chunk = payload.split("|||", 1)
        txt = chunk.lower()
        if any(kw in txt for kw in kws):
            out.append((payload, score))
    return out or results


def _dedupe(results: List[Tuple[str, float]], min_score: float = 0.0):
    seen, out = set(), []
    for payload, score in results:
        if score < min_score:
            continue
        doc, _ = payload.split("|||", 1)
        if doc not in seen:
            out.append((payload, score))
            seen.add(doc)
    return out


def _hybrid_search(query: str, k: int = 3):
    _ensure_index()
    _ensure_bm25()

    faiss_hits = search(query, k, _index, _meta)
    bm25_hits = _bm25.search(query, k)

    scores = {}

    # normalize + fuse FAISS
    if faiss_hits:
        vals = np.array([s for _, s in faiss_hits])
        vals = (vals - vals.min()) / (vals.ptp() + 1e-6)
        for (p, _), v in zip(faiss_hits, vals):
            scores[p] = scores.get(p, 0) + config.WEIGHT_DENSE * v

    # normalize + fuse BM25
    if bm25_hits:
        vals = np.array([s for _, s in bm25_hits])
        vals = (vals - vals.min()) / (vals.ptp() + 1e-6)
        for (p, _), v in zip(bm25_hits, vals):
            scores[p] = scores.get(p, 0) + config.WEIGHT_SPARSE * v

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]


def _local_answer(query: str, k: int = 3):
    # pick retriever
    results = _hybrid_search(query, k) if config.USE_HYBRID else search(query, k, *_ensure_index())

    # optional rerank
    if config.USE_RERANKER:
        results = rerank(query, results, top_k=k)

    # clean up
    results = _filter_by_keywords(query, results)
    results = _dedupe(results, min_score=MIN_SCORE)

    chunks, scores = [], []
    for payload, score in results:
        _, chunk = payload.split("|||", 1)
        chunks.append(chunk)
        scores.append(score)

    ctx = "\n".join(chunks).lower()
    q = query.lower()

    # very rough rule-based answers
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

    # explainability
    if config.EXPLAIN_MODE:
        cites = enrich_citations(results, ans)
    else:
        cites = []
        for payload, _ in results:
            doc, chunk = payload.split("|||", 1)
            cites.append(_format_citation(doc, chunk))

    grounding = float(np.mean(scores)) if scores else 0.0
    return ans, cites, results, grounding


def answer(query: str, k: int = 3):
    """entrypoint: pick Azure vs local"""
    if config.USE_AZURE:
        docs = azure_cognitive_search(query, k)
        ans = azure_openai_answer(query)
        return ans, docs, [], 1.0
    else:
        return _local_answer(query, k)
