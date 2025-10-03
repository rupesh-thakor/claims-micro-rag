# config.py
# central toggles + params

# Core 
USE_AZURE = False   # flip if running against Azure
TOP_K = 3           # how many docs to fetch
MIN_SCORE = 0.5     # min similarity to keep a hit

#  Azure resources 
AZURE_OPENAI_MODEL = "gpt-4o-mini"
AZURE_SEARCH_INDEX = "claims-index"
AZURE_BLOB_CONTAINER = "claims-data"

#  Threshold tuning 
WEIGHT_HITRATE = 0.5
WEIGHT_PRECISION = 0.4
WEIGHT_NDCG = 0.1
THRESHOLDS = [0.4, 0.5, 0.6, 0.7]

# Retrieval modes 
USE_HYBRID = True     # FAISS + BM25
USE_RERANKER = True
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# fusion weights for hybrid
WEIGHT_DENSE = 0.6
WEIGHT_SPARSE = 0.4

# Explainability 
EXPLAIN_MODE = True   # highlights + contrib scores in citations
