"""
config.py

Central place for runtime flags and parameters.
"""


# Core Toggles


# Toggle Azure integration
USE_AZURE = False  # set True to switch to Azure mode

# Retrieval settings
TOP_K = 3          # how many docs to fetch
MIN_SCORE = 0.5    # minimum similarity score to accept a result



# Azure Resources


# Azure OpenAI
AZURE_OPENAI_MODEL = "gpt-4o-mini"

# Azure Cognitive Search
AZURE_SEARCH_INDEX = "claims-index"

# Azure Blob Storage
AZURE_BLOB_CONTAINER = "claims-data"



# Threshold Tuning Weights


# These weights control auto-threshold suggestion in tune_thresholds.py
# Adjust depending on whether you want to prioritize
# hit rate, precision, or ranking quality (nDCG).
WEIGHT_HITRATE = 0.5
WEIGHT_PRECISION = 0.4
WEIGHT_NDCG = 0.1

# Thresholds to evaluate
THRESHOLDS = [0.4, 0.5, 0.6, 0.7]



# Retrieval Modes


# Hybrid search (FAISS + BM25)
USE_HYBRID = True

# Reranker
USE_RERANKER = True
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Optional: tweak these weights for hybrid fusion
WEIGHT_DENSE = 0.6
WEIGHT_SPARSE = 0.4



# Explainability Mode
# If True, citations will include highlighted snippets + contribution scores
EXPLAIN_MODE = True
