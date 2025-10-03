
# Claims Micro-RAG

This project is a **Micro Retrieval-Augmented Generation (RAG) System** built for claims processing.  
It combines **FAISS**, **BM25**, and optional **Azure Cognitive Search** for retrieval, with **rerankers** and **explainability features**.

---

## Features
- Local FAISS + BM25 hybrid search
- Azure Cognitive Search & Azure OpenAI integration
- Threshold tuning with evaluation metrics (HitRate, Precision, Recall, MRR, nDCG)
- Stress testing with synthetic/adversarial queries
- Explainability (highlight snippets, document attribution, grounding scores)
- Dashboard for visualization (Streamlit)
- Configurable via `config.py`

---

## Key Files
- `rag.py` → Core retrieval & answering pipeline  
- `bm25.py` → BM25 retriever  
- `reranker.py` → Cross-encoder reranker  
- `eval.py` → Evaluation (normal & stress test modes)  
- `generate_synthetic.py` → Generate test queries  
- `explain.py` → Explainability utilities  
- `dashboard.py` → Streamlit dashboard  
- `config.py` → Central configuration  

---

## Evaluation Results

I ran evaluations across multiple thresholds and retrieval configurations.  
The following plots and CSV outputs summarize system performance.

### 1. Calibration Curves
Local and Azure models show **strong calibration alignment**.

![Calibration Azure](./calibration_azure.png)  
![Calibration Local](./calibration_local.png)  

### 2. Confidence Distribution
Green = Correct predictions, Red = Incorrect.  
Shows that **grounding scores align with correctness**.

![Confidence Azure](./confidence_hist_azure.png)  
![Confidence Local](./confidence_hist_local.png)  

### 3. Threshold Tuning Plots
MRR, nDCG, and Recall evaluated at thresholds [0.4, 0.5, 0.6, 0.7].

![Threshold MRR](./threshold_plot_mrr.png)  
![Threshold nDCG](./threshold_plot_ndcg.png)  
![Threshold Recall](./threshold_plot_recall.png)  

### 4. CSV Outputs
- [`best_thresholds.csv`](./best_thresholds.csv) → Best thresholds for metrics  
- [`threshold_results.csv`](./threshold_results.csv) → Detailed evaluation results  

---

## Quickstart

```bash
# Create environment
python -m venv .venv
source .venv/bin/activate   # (Linux/Mac)
.venv\Scripts\activate    # (Windows PowerShell)

# Install dependencies
pip install -r requirements.txt

# Run FastAPI server
uvicorn app:app --reload

# Open Streamlit dashboard
streamlit run dashboard.py

# Run evaluation
python eval.py
python eval.py --stress   # stress test mode
```

---

## Takeaway

- Built **hybrid retrieval (dense + sparse)** and validated with calibration & threshold tuning.  
- Added **explainability** to boost trust in outputs.  
- Dashboard helps **visualize model reliability**.  
- Stress test shows **robustness against typos & multilingual queries**.  
- **Industry-ready design**: Config toggles for local/Azure, rerankers, and thresholds.

---

**This README is designed to Claims Micro-RAG POC** → It highlights technical design, experiments, evaluation results, and system reliability in a concise.


**Important**: Azure resources can sometimes take a significant amount of time to provision and respond (in my case, even after approximately 18 hours, they were still not activated). To address this, I have implemented dedicated endpoints for Azure, allowing you to easily switch between Local and Azure modes without requiring major code changes.