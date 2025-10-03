import os
import json
import time
from typing import Dict, Any, List

from rag import answer

MEM_PATH = "models/chat_memory.json"


def _load_memory() -> List[Dict[str, Any]]:
    if not os.path.exists(MEM_PATH):
        return []
    with open(MEM_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_memory(history: List[Dict[str, Any]]) -> None:
    os.makedirs("models", exist_ok=True)
    with open(MEM_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def _is_greeting(msg: str) -> bool:
    low = msg.strip().lower()
    greetings = {"hi", "hello", "hey", "good morning", "good evening"}
    return any(low.startswith(g) for g in greetings)


def _needs_clarification(msg: str) -> str | None:
    low = msg.lower()
    if "hospital" in low and "policy" not in low:
        return "Do you mean network hospitals under Policy 101 or Policy 201?"
    if "tat" in low and "claim" not in low:
        return "Are you asking about claim processing TAT?"
    return None


def chat_turn(user_msg: str, k: int = 3) -> Dict[str, Any]:
    history = _load_memory()

    #Greeting handler
    if _is_greeting(user_msg):
        reply = "Hello! I can help you with claim policies, hospitals, KYC rules, and fraud checks. Ask me anything!"
        history.append({"ts": int(time.time()), "user": user_msg, "assistant": reply})
        _save_memory(history)
        return {"answer": reply, "citations": [], "turn": len(history)}

    #Clarification check
    clar = _needs_clarification(user_msg)
    if clar:
        history.append({"ts": int(time.time()), "user": user_msg, "assistant": clar})
        _save_memory(history)
        return {"answer": clar, "citations": [], "turn": len(history)}

    #Retrieval-based answer
    ans, cites, _, _ = answer(user_msg, k=k)
    final = ans

    #Optional Azure polish
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")

    if endpoint and api_key and deployment:
        try:
            import httpx
            url = f"{endpoint}/openai/deployments/{deployment}/chat/completions?api-version=2024-07-01-preview"
            headers = {"api-key": api_key, "Content-Type": "application/json"}
            body = {
                "messages": [
                    {"role": "system", "content": "Reword for clarity, max 2 sentences."},
                    {"role": "user", "content": ans},
                ],
                "temperature": 0.0,
            }
            r = httpx.post(url, headers=headers, json=body, timeout=15)
            r.raise_for_status()
            data = r.json()
            final = data["choices"][0]["message"]["content"].strip() or ans
        except Exception:
            final = ans  # fallback if Azure call fails

    # Save turn
    history.append({"ts": int(time.time()), "user": user_msg, "assistant": final})
    _save_memory(history)

    return {"answer": final, "citations": cites, "turn": len(history)}
