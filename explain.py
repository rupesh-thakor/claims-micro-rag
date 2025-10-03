"""
explain.py

Explainability utilities for Claims Micro-RAG.
Provides:
  - Highlighting of overlapping terms
  - Doc attribution with normalized scores
  - Enriched citation objects
"""

from typing import List, Dict, Tuple
import re
import numpy as np
import config


def highlight_snippet(snippet: str, answer: str) -> str:
    """
    Highlight overlap between answer and snippet by wrapping matches in **bold**.
    """
    if not answer:
        return snippet

    words = answer.split()
    highlighted = snippet
    for w in words:
        # Only highlight "meaningful" words (len > 3, ignore numbers/punctuation)
        if len(w) > 3 and w.isalpha():
            pattern = re.compile(re.escape(w), re.IGNORECASE)
            highlighted = pattern.sub(f"**{w}**", highlighted)
    return highlighted


def normalize_scores(results: List[Tuple[str, float]]) -> Dict[str, float]:
    """
    Normalize retrieval scores across docs so they sum to 1.
    Returns {doc: contribution}.
    """
    contribs = {}
    scores = [s for _, s in results if s is not None]

    if not scores or np.sum(scores) == 0:
        return {}

    norm_scores = np.array(scores) / (np.sum(scores) + 1e-6)
    for (payload, _), ns in zip(results, norm_scores):
        doc, _ = payload.split("|||", 1)
        contribs[doc] = contribs.get(doc, 0) + float(ns)
    return contribs


def enrich_citations(
    results: List[Tuple[str, float]],
    answer: str,
    max_snippet_words: int = 12,
) -> List[Dict[str, str]]:
    """
    Build enriched citation list with highlighted snippets and contribution scores.

    Example return:
    [
        {"doc": "policy_201.pdf", "snippet": "**Room** rent limit is …", "score": 0.42},
        {"doc": "guidelines.txt", "snippet": "Typical TAT is 7-10 days …", "score": 0.58}
    ]
    """
    if not results:
        return []

    contribs = normalize_scores(results)
    citations = []

    for payload, score in results:
        doc, chunk = payload.split("|||", 1)
        words = chunk.split()
        snippet = " ".join(words[:max_snippet_words]) + ("…" if len(words) > max_snippet_words else "")

        # Optionally highlight
        if config.EXPLAIN_MODE:
            snippet = highlight_snippet(snippet, answer)

        citations.append({
            "doc": doc,
            "snippet": snippet,
            "score": round(contribs.get(doc, 0.0), 3)
        })

    return citations
