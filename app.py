from __future__ import annotations
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Dict, Any

import config
from utils import stopwatch
from rag import answer
from agent import chat_turn
from explain import enrich_citations

app = FastAPI(title="Claims Micro-RAG", version="1.0.0")

# Enable CORS so browser frontends can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # in prod, replace with allowed domains
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request Models
class AskBody(BaseModel):
    query: str = Field(..., min_length=2)
    k: int = Field(3, ge=1, le=10)


class ChatBody(BaseModel):
    message: str
    k: int = 3


# Health Check
@app.get("/healthz")
def healthz() -> Dict[str, str]:
    mode = "azure" if config.USE_AZURE else "local"
    return {"status": "ok", "mode": mode, "explain": config.EXPLAIN_MODE}


# Ask Endpoint
@app.post("/ask")
def ask(body: AskBody) -> Dict[str, Any]:
    """
    One-shot Q&A:
    - Retrieve top-k chunks
    - Compose concise answer
    - Return citations + grounding score
    - Optionally enrich with explainability (highlight + contribution scores)
    """
    try:
        with stopwatch() as ms:
            ans, cits, res, gscore = answer(body.query, k=body.k)

            # if explainability mode is enabled
            if getattr(config, "EXPLAIN_MODE", False):
                cits = enrich_citations(res, ans, max_snippet_words=12)

            latency = ms()

        return {
            "answer": ans,
            "citations": cits,
            "retrieval": {
                "k": body.k,
                "latency_ms": latency,
                "grounding_score": round(gscore, 3),
                "mode": "azure" if config.USE_AZURE else "local",
                "explain": config.EXPLAIN_MODE,
            },
        }
    except Exception as e:
        return {"error": str(e)}


# Chat Endpoint
@app.post("/chat")
def chat(body: ChatBody) -> Dict[str, Any]:
    """
    Multi-turn agent:
    - Persists context
    - Can ask clarifying questions
    - Optional Azure polish
    """
    try:
        with stopwatch() as ms:
            out = chat_turn(body.message, k=body.k)

            # optional: also explain citations in chat
            if config.EXPLAIN_MODE and "citations" in out:
                out["citations"] = enrich_citations(out.get("results", []), out.get("answer", ""))

            out["latency_ms"] = ms()
        return out
    except Exception as e:
        return {"error": str(e)}


# Static UI
# Serves index.html + style.css from /static/
app.mount("/", StaticFiles(directory="static", html=True), name="static")
