# main.py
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

# CORS (open for now, lock down in prod)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Models ---
class AskBody(BaseModel):
    query: str = Field(..., min_length=2)
    k: int = Field(3, ge=1, le=10)

class ChatBody(BaseModel):
    message: str
    k: int = 3

# --- Endpoints ---
@app.get("/healthz")
def healthz() -> Dict[str, str]:
    return {
        "status": "ok",
        "mode": "azure" if config.USE_AZURE else "local",
        "explain": config.EXPLAIN_MODE,
    }

@app.post("/ask")
def ask(body: AskBody) -> Dict[str, Any]:
    try:
        with stopwatch() as ms:
            ans, cits, res, gscore = answer(body.query, k=body.k)
            if config.EXPLAIN_MODE:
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

@app.post("/chat")
def chat(body: ChatBody) -> Dict[str, Any]:
    try:
        with stopwatch() as ms:
            out = chat_turn(body.message, k=body.k)
            if config.EXPLAIN_MODE and "citations" in out:
                out["citations"] = enrich_citations(out.get("results", []), out.get("answer", ""))
            out["latency_ms"] = ms()
        return out
    except Exception as e:
        return {"error": str(e)}

# static assets (index.html, style.css)
app.mount("/", StaticFiles(directory="static", html=True), name="static")
