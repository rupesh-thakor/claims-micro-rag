from pathlib import Path
from typing import List, Tuple
from rank_bm25 import BM25Okapi


class BM25Retriever:
    def __init__(self, data_dir: str = "data"):
        self.docs = []
        self.doc_meta = []  # (filename, raw text snippet)
        self.bm25 = None
        self._load_files(data_dir)

    def _load_files(self, data_dir: str):
        corpus = []
        for p in sorted(Path(data_dir).glob("*.txt")):
            txt = p.read_text(encoding="utf-8")
            tokens = txt.split()
            corpus.append(tokens)
            self.docs.append(tokens)
            # keep filename + first 200 chars for context
            self.doc_meta.append((p.name, txt[:200]))
        if corpus:
            self.bm25 = BM25Okapi(corpus)

    def search(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        if not self.bm25:
            return []
        tokens = query.split()
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
        out = []
        for idx, sc in ranked:
            doc, snippet = self.doc_meta[idx]
            out.append((f"{doc}|||{snippet}", float(sc)))
        return out


if __name__ == "__main__":
    bm25 = BM25Retriever("data")
    for r in bm25.search("room rent limit", k=3):
        print(r)
