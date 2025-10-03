
# Claims Micro-RAG

A production-ready **Claims Micro-RAG** system for insurance claim FAQs. Built with **FastAPI**, **FAISS**, **BM25**, **Hybrid Retrieval**, and **Azure Integration**.

---

## 🚀 Features

- **Hybrid Retrieval**: Combines FAISS (dense) + BM25 (sparse).
- **Optional Reranker**: Cross-encoder (MS MARCO MiniLM).
- **Explainability**: Highlighted snippets, doc attribution, normalized scores.
- **Calibration & Confidence**: Plots and histograms to assess model reliability.
- **Stress Testing**: Synthetic + adversarial queries with semantic matching.

---

## 📂 Project Structure

```
claims-micro-rag/
├── app.py                 # FastAPI server
├── rag.py                 # Retrieval + Answer pipeline
├── eval.py                # Evaluation + stress tests
├── generate_synthetic.py  # Synthetic FAQ generator
├── explain.py             # Explainability utils
├── config.py              # All runtime flags
├── reranker.py            # Cross-encoder reranker
├── bm25.py                # Sparse retriever
├── static/                # Frontend (HTML/CSS)
└── stress_tests/          # Synthetic + adversarial eval sets
```

---

## 🛠 Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run server:

```bash
uvicorn app:app --reload
```

Open browser at: `http://localhost:8000`

---

## 📊 Evaluation Results

### Threshold Tuning (Local vs Azure)

| MIN_SCORE | HitRate | Precision | Recall | MRR  | nDCG | AvgScore | Weighted |
|-----------|---------|-----------|--------|------|------|----------|----------|
| **0.4**   | 1.00    | 0.30      | 1.00   | 1.00 | 1.00 | 0.624    | 0.720    |
| **0.5**   | 1.00    | 0.40      | 1.00   | 1.00 | 1.00 | 0.645    | 0.760 ✅ |
| **0.6**   | 0.60    | 0.20      | 0.60   | 0.60 | 0.60 | 0.422    | 0.440    |
| **0.7**   | 0.40    | 0.00      | 0.40   | 0.40 | 0.40 | 0.288    | 0.240    |

👉 **Suggested Threshold**: `MIN_SCORE = 0.5` (best Weighted balance).

### Calibration & Confidence

- ✅ Calibration curve (close to diagonal = well-calibrated).
- ✅ Confidence histograms (green = correct answers, red = incorrect).

📌 Saved as: `calibration_local.png`, `confidence_hist_local.png`

### Stress Test Results

- **Synthetic Queries** (100 generated FAQs): HitRate ~ **100%**, Avg Latency ~ **120ms**.
- **Adversarial Queries** (typos, Hinglish mix): HitRate dropped (~60%), but semantic-matching added resilience.

---

## 📝 How to Evaluate

```bash
# normal evaluation
python eval.py

# stress testing
python eval.py --stress
```

This will generate:

- `threshold_results.csv`
- `best_thresholds.csv`
- `calibration_*.png`
- `confidence_hist_*.png`

---

## 📝 Interview Highlights

- End-to-end **retrieval + LLM answering pipeline**.
- Includes **benchmarking, calibration, stress testing**.
- Uses **Hybrid Search** and **Cross-encoder reranker**.
- Production-ready **FastAPI** with CORS & static UI.

---

## 📎 Screenshots

![Calibration Curve](calibration_local.png)
![Confidence Histogram](confidence_hist_local.png)

---

## 🧠 Cheat Sheet

- **Hybrid Retrieval**: Dense (FAISS) + Sparse (BM25).
- **Reranker**: Cross-encoder MS MARCO MiniLM.
- **Explainability**: highlight_snippet + normalize_scores.
- **Evaluation**: HitRate, Precision@k, Recall@k, MRR, nDCG, Calibration.
- **Stress Testing**: Typos + Multi-lingual queries + Synthetic FAQs.
