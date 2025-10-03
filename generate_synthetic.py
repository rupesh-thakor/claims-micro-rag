"""
generate_synthetic.py

Generates synthetic and adversarial test queries for Claims Micro-RAG.
- Base queries (synthetic FAQs)
- Adversarial variants:
    * Typos
    * Multi-lingual (Hinglish)
    * Paraphrases (simple rule-based)
"""

import json
import random
import os



# Helpers


def typo_variant(text: str) -> str:
    """Introduce a random typo by dropping/swapping a character."""
    if len(text) < 5:
        return text
    idx = random.randint(0, len(text) - 2)
    return text[:idx] + text[idx + 1] + text[idx] + text[idx + 2:]


def hinglish_variant(text: str) -> str:
    """Naive Hinglish replacement for demo."""
    replacements = {
        "hospital": "hosptal",
        "policy": "policy",
        "limit": "limit",
        "days": "din",
        "claim": "dawa",
        "processing": "prakriya",
        "rent": "kiraya",
    }
    words = text.lower().split()
    mixed = [replacements.get(w, w) for w in words]
    return " ".join(mixed).capitalize()


def paraphrase_variant(text: str) -> str:
    """Simple paraphrase by rewording with templates."""
    templates = [
        "Can you tell me {}?",
        "What is the information about {}?",
        "I want to know {}.",
        "Please explain {}.",
    ]
    core = text.replace("?", "").lower()
    tmpl = random.choice(templates)
    return tmpl.format(core)



# Main synthetic generator


def generate_queries(n: int = 10):
    """Generate n synthetic base queries + adversarial variants."""
    base_queries = [
        "What is the TAT for claim processing?",
        "Room rent limit under Policy 201?",
        "Is Aadhaar allowed as KYC?",
        "Name two network hospitals.",
        "List one fraud signal mentioned.",
    ]

    out_base = []
    out_adv = []

    for q in base_queries[:n]:
        record = {"query": q, "expected": "", "expected_doc": None}
        out_base.append(record)

        # adversarial versions
        advs = [
            typo_variant(q),
            hinglish_variant(q),
            paraphrase_variant(q)
        ]
        for adv in advs:
            out_adv.append({"query": adv, "expected": "", "expected_doc": None})

    return out_base, out_adv


if __name__ == "__main__":
    base, adv = generate_queries()

    os.makedirs("stress_tests", exist_ok=True)

    with open("stress_tests/synthetic_eval.jsonl", "w", encoding="utf-8") as f:
        for obj in base:
            f.write(json.dumps(obj) + "\n")

    with open("stress_tests/adversarial_eval.jsonl", "w", encoding="utf-8") as f:
        for obj in adv:
            f.write(json.dumps(obj) + "\n")

    print(f"Generated {len(base)} synthetic queries -> stress_tests/synthetic_eval.jsonl")
    print(f"Generated {len(adv)} adversarial queries -> stress_tests/adversarial_eval.jsonl")
