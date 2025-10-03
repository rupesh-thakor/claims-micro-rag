# agent.py
# handles multi-turn chat memory + some dumb heuristics

import os, json, time
from typing import Dict, Any, List
from rag import answer

MEM_PATH = "models/chat_memory.json"


def _load_mem() -> List[Dict[str, Any]]:
    if not os.path.exists(MEM_PATH):
        return []
    with open(MEM_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_mem(history: List[Dict[str, Any]]):
    os.makedirs("models", exist_ok=True)
    with open(MEM_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def _is_greet(msg: str) -> bool:
    low = msg.strip().lower()
    return any(low.startswith(g) for g in ["hi", "hello", "hey", "good morning", "good evening"])


def _clarify(msg: str) -> str | None:
    low = msg.lower()
    if "hospital" in low and "policy" not in low:
        return "Do you mean network hospitals under Policy 101 or Policy 201?"
    if "tat" in low and "claim" not in low:
        return "Are you asking about claim processing TAT?"
    return None


def chat_turn(user_msg: str, k: int = 3) -> Dict[str, Any]:
    history = _load_mem()

    # greetings first
    if _is_greet(user_msg):
        reply = "Hello! I can help you with claim policies, hospitals, KYC rules, and fraud checks. Ask away!"
        history.append({"ts": int(time.time()), "user": user_msg, "assistant": reply})
        _save_mem(history)
        return {"answer": reply, "citations": [], "turn": len(history)}

    # if user msg is vague, ask back
    clar = _clarify(user_msg)
    if clar:
        history.append({"ts": int(time.time()), "user": user_msg, "assistant": clar})
        _save_mem(history)
        return {"answer": clar, "citations": [], "turn": len(history)}

    # normal retrieval answer
    ans, cites, _, _ = answer(user_msg, k=k)
    final = ans

    # optional azure polish (if creds exist)
    ep, key, dep = (
        os.getenv("AZURE_OPENAI_ENDPOINT"),
        os.getenv("AZURE_OPENAI_API_KEY"),
        os.getenv("AZURE_OPENAI_DEPLOYMENT"),
    )
    if ep and key and dep:
        try:
            import httpx
            url = f"{ep}/openai/deployments/{dep}/chat/completions?api-version=2024-07-01-preview"
            hdrs = {"api-key": key, "Content-Type": "application/json"}
            body = {
                "messages": [
                    {"role": "system", "content": "Reword for clarity, max 2 sentences."},
                    {"role": "user", "content": ans},
                ],
                "temperature": 0.0,
            }
            r = httpx.post(url, headers=hdrs, json=body, timeout=15)
            r.raise_for_status()
            data = r.json()
            final = data.get("choices", [{}])[0].get("message", {}).get("content", "").strip() or ans
        except Exception:
            final = ans  # fallback if Azure call fails

    # save turn
    history.append({"ts": int(time.time()), "user": user_msg, "assistant": final})
    _save_mem(history)

    return {"answer": final, "citations": cites, "turn": len(history)}
