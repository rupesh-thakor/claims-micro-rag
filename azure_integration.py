"""
azure_integration.py

Realistic stubs for Azure OpenAI + Cognitive Search.
Simulates API shape and latency without needing credentials.
"""

import time
import random


# Azure Cognitive Search (stub)


def azure_cognitive_search(query: str, k: int = 3):
    """
    Simulates Azure Cognitive Search results.
    Returns list of dicts: [{doc, snippet}, ...]
    """
    time.sleep(random.uniform(0.2, 0.5))  # simulate network latency

    fake_docs = [
        {"doc": "policy_101.txt", "snippet": "Policy 101: Sum insured ₹5,00,000. Hospital network: CareWell…"},
        {"doc": "policy_201.txt", "snippet": "Policy 201: Room rent limit ₹5,000/day, sum insured ₹10,00,000…"},
        {"doc": "kyc_rules.txt", "snippet": "KYC requires PAN or Aadhaar (masked)."},
        {"doc": "fraud_signals.txt", "snippet": "Fraud patterns: duplicate invoices, mismatched dates…"},
        {"doc": "hospitals.txt", "snippet": "Network hospitals: CareWell, HealOne, MedAxis…"},
    ]
    # naive relevance shuffle
    random.shuffle(fake_docs)
    return fake_docs[:k]



# Azure OpenAI Answer (stub)


def azure_openai_answer(query: str):
    """
    Simulates Azure OpenAI completion response.
    Returns a natural-language answer string.
    """
    time.sleep(random.uniform(0.3, 0.6))  # simulate LLM latency

    q = query.lower()
    if "tat" in q or "processing" in q:
        return "According to our policies, the typical TAT for claims is around 7–10 business days."
    elif "room rent" in q:
        return "The room rent limit is ₹5,000 per day under Policy 201."
    elif "aadhaar" in q or "kyc" in q:
        return "Yes, Aadhaar can be used for KYC, but it must be masked to show only the last 4 digits."
    elif "hospital" in q:
        return "Our partner hospitals include CareWell, HealOne, and MedAxis across India."
    elif "fraud" in q:
        return "Some fraud signals include duplicate invoices and mismatched admission/discharge dates."
    else:
        return f"Based on available Azure knowledge base, here’s what I found: '{query}'. Please verify with official policy docs."



# Optional: Azure Blob Storage (stub)


def azure_blob_upload(filename: str, data: bytes):
    """
    Simulates uploading a file to Azure Blob Storage.
    Returns a fake blob URL.
    """
    time.sleep(random.uniform(0.1, 0.3))
    return f"https://fakeaccount.blob.core.windows.net/claims-data/{filename}"
