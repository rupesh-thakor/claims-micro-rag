"""
bm25.py

Lightweight BM25 keyword retriever using rank_bm25.
"""

from pathlib import Path
from typing import List, Tuple
from rank_bm25 import BM25Okapi


class BM25Retriever:
    def __init__(self, data_dir: str = "data"):
        self.docs = []
        self.doc_meta = []  # (filename, chunk)
        self.bm25 = None
        self._load(data_dir)

    def _load(self, data_dir: str):
        corpus = []
        for p in sorted(Path(data_dir).glob("*.txt")):
            text = p.read_text(encoding="utf-8")
            # tokenize by simple whitespace, could be upgraded to nltk.word_tokenize
            tokens = text.split()
            corpus.append(tokens)
            self.docs.append(tokens)
            self.doc_meta.append((p.name, text[:200]))  # store snippet for context

        if corpus:
            self.bm25 = BM25Okapi(corpus)

    def search(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        if not self.bm25:
            return []
        tokens = query.split()
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
        results = []
        for idx, sc in ranked:
            doc, snippet = self.doc_meta[idx]
            results.append((f"{doc}|||{snippet}", float(sc)))
        return results


# quick test
if __name__ == "__main__":
    bm25 = BM25Retriever(data_dir="data")
    results = bm25.search("room rent limit", k=3)
    for r in results:
        print(r)
