"""
azure_integration.py

Stubbed Azure APIs for local dev/test.
Simulates latency + shapes of Cognitive Search, OpenAI, and Blob.
"""

import time
import random


def azure_cognitive_search(query: str, k: int = 3):
    """Fake Cognitive Search results (returns list of dicts)."""
    time.sleep(random.uniform(0.2, 0.5))  # fake network delay

    pool = [
        {"doc": "policy_101.txt", "snippet": "Policy 101: Sum insured ₹5,00,000. Hospital network: CareWell…"},
        {"doc": "policy_201.txt", "snippet": "Policy 201: Room rent limit ₹5,000/day, sum insured ₹10,00,000…"},
        {"doc": "kyc_rules.txt", "snippet": "KYC requires PAN or Aadhaar (masked)."},
        {"doc": "fraud_signals.txt", "snippet": "Fraud patterns: duplicate invoices, mismatched dates…"},
        {"doc": "hospitals.txt", "snippet": "Network hospitals: CareWell, HealOne, MedAxis…"},
    ]
    random.shuffle(pool)
    return pool[:k]


def azure_openai_answer(query: str) -> str:
    """Fake LLM answer with light intent-matching."""
    time.sleep(random.uniform(0.3, 0.6))  # fake LLM delay
    q = query.lower()

    if "tat" in q or "processing" in q:
        return "Typical claim TAT is 7–10 business days."
    if "room rent" in q:
        return "Room rent limit is ₹5,000/day under Policy 201."
    if "aadhaar" in q or "kyc" in q:
        return "Aadhaar can be used for KYC, but must be masked to last 4 digits."
    if "hospital" in q:
        return "Network hospitals: CareWell, HealOne, MedAxis."
    if "fraud" in q:
        return "Fraud checks include duplicate invoices and mismatched dates."
    return f"No canned answer. Stub echo: '{query}'"


def azure_blob_upload(filename: str, data: bytes) -> str:
    """Pretend to upload to Azure Blob, return fake URL."""
    time.sleep(random.uniform(0.1, 0.3))
    return f"https://fake.blob.core.windows.net/claims-data/{filename}"
