import os
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

CHUNK_SIZE = 320
CHUNK_OVERLAP = 40
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

INDEX_PATH = Path("models/faiss.index")
META_PATH = Path("models/meta.npy")

# load once, CPU-only
_model = SentenceTransformer(MODEL_NAME, device="cpu")


def _sliding_chunks(text: str, size: int, overlap: int) -> List[str]:
    """Split text into slightly overlapping chunks."""
    text = " ".join(text.split())  # collapse whitespace
    out, start = [], 0
    while start < len(text):
        out.append(text[start:start + size])
        start += max(size - overlap, 1)
    return out


def load_documents(data_dir: str = "data") -> List[Tuple[str, str]]:
    """Return (filename, chunk) pairs for all .txt files."""
    docs = []
    for p in sorted(Path(data_dir).glob("*.txt")):
        content = p.read_text(encoding="utf-8")
        for chunk in _sliding_chunks(content, CHUNK_SIZE, CHUNK_OVERLAP):
            docs.append((p.name, chunk))
    return docs


def _embed(texts: List[str]) -> np.ndarray:
    """Vectorize with MiniLM, return float32 array."""
    vecs = _model.encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False
    )
    return np.asarray(vecs, dtype="float32")


def build_or_load() -> Tuple[faiss.IndexFlatIP, List[Tuple[str, str]]]:
    """Load FAISS index if exists, else build from data/."""
    os.makedirs("models", exist_ok=True)

    if INDEX_PATH.exists() and META_PATH.exists():
        return faiss.read_index(str(INDEX_PATH)), np.load(META_PATH, allow_pickle=True).tolist()

    pairs = load_documents()
    chunks = [c for _, c in pairs]
    vecs = _embed(chunks)

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)

    faiss.write_index(index, str(INDEX_PATH))
    np.save(META_PATH, np.array(pairs, dtype=object))
    return index, pairs


def search(query: str, k: int, index: faiss.IndexFlatIP, meta: List[Tuple[str, str]]) -> List[Tuple[str, float]]:
    """Search FAISS index and return [(doc|||chunk, score), ...]."""
    q_vec = _embed([query])
    scores, ids = index.search(q_vec, k)

    out = []
    for idx, sc in zip(ids[0], scores[0]):
        if idx == -1:
            continue
        doc, chunk = meta[idx]
        out.append((f"{doc}|||{chunk}", float(sc)))
    return out
