# generate_synthetic.py
# Quick script to spit out some test queries (normal + adversarial).
# Adversarial = typos, Hinglish, simple paraphrases.
# Writes JSONL under stress_tests/.

import json, random, os

def typo_variant(text: str) -> str:
    if len(text) < 5:
        return text
    i = random.randint(0, len(text) - 2)
    return text[:i] + text[i+1] + text[i] + text[i+2:]


def hinglish_variant(text: str) -> str:
    repl = {
        "hospital": "hosptal",
        "policy": "policy",
        "limit": "limit",
        "days": "din",
        "claim": "dawa",
        "processing": "prakriya",
        "rent": "kiraya",
    }
    words = text.lower().split()
    return " ".join(repl.get(w, w) for w in words).capitalize()


def paraphrase_variant(text: str) -> str:
    core = text.replace("?", "").lower()
    tmpl = random.choice([
        "Can you tell me {}?",
        "What is the information about {}?",
        "I want to know {}.",
        "Please explain {}."
    ])
    return tmpl.format(core)


def generate_queries():
    base = [
        "What is the TAT for claim processing?",
        "Room rent limit under Policy 201?",
        "Is Aadhaar allowed as KYC?",
        "Name two network hospitals.",
        "List one fraud signal mentioned.",
    ]
    synthetic, adv = [], []
    for q in base:
        synthetic.append({"query": q, "expected": "", "expected_doc": None})
        for fn in (typo_variant, hinglish_variant, paraphrase_variant):
            adv.append({"query": fn(q), "expected": "", "expected_doc": None})
    return synthetic, adv


if __name__ == "__main__":
    os.makedirs("stress_tests", exist_ok=True)
    base, adv = generate_queries()

    with open("stress_tests/synthetic_eval.jsonl", "w", encoding="utf-8") as f:
        for q in base: f.write(json.dumps(q) + "\n")

    with open("stress_tests/adversarial_eval.jsonl", "w", encoding="utf-8") as f:
        for q in adv: f.write(json.dumps(q) + "\n")

    print(f"synthetic: {len(base)}, adversarial: {len(adv)}")
