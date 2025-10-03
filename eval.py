# eval.py
# Quick + dirty eval runner for Claims Micro-RAG
# Does: runs eval.jsonl, logs metrics, writes csv, plots calibration (optional).
# NOTE: don't overthink it – this is just for sanity checking.

import json, time, importlib, sys, csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sentence_transformers import SentenceTransformer, util

import config
import rag

# reuse a light model just for semantic sanity-checks in stress mode
embedder = SentenceTransformer("all-MiniLM-L6-v2")


def semantic_match(ans: str, expected: str, threshold: float = 0.75) -> bool:
    """Loose semantic check between answer and expected phrase."""
    if not ans or not expected:
        return False
    a = embedder.encode(ans, convert_to_tensor=True)
    e = embedder.encode(expected, convert_to_tensor=True)
    sim = util.cos_sim(a, e).item()
    return sim >= threshold


def run_eval(path="eval.jsonl", k=3, use_azure=False, stress_mode=False,
             label="Eval", csv_writer=None):
    """
    Run evaluation on a JSONL dataset.
    label controls what is written to CSV 'Type' column (Synthetic, Adversarial, Eval).
    """
    config.MIN_SCORE = config.MIN_SCORE
    rag.USE_AZURE = use_azure
    importlib.reload(rag)

    n = hits = 0
    precision_sum = recall_sum = mrr_sum = ndcg_sum = 0.0
    scores = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            query = obj["query"]
            expected_phrase = obj["expected"]
            expected_doc = obj.get("expected_doc")

            n += 1
            t0 = time.time()
            ans, cites, _, gscore = rag.answer(query, k=k)
            latency = (time.time() - t0) * 1000
            scores.append(gscore)

            if stress_mode:
                correct = semantic_match(ans, expected_phrase)
            else:
                phrase_ok = expected_phrase.lower() in ans.lower()
                doc_ranks = [i for i, c in enumerate(cites, 1)
                             if expected_doc and c["doc"] == expected_doc]
                correct = phrase_ok and bool(doc_ranks)

            if correct:
                hits += 1

            if not stress_mode and cites:
                rel = sum(1 for c in cites if expected_phrase.lower() in c["snippet"].lower())
                precision_sum += rel / len(cites)

            if not stress_mode and correct:
                recall_sum += 1
                if doc_ranks:
                    mrr_sum += 1 / doc_ranks[0]
                    rank = doc_ranks[0]
                    dcg = 1 / np.log2(rank + 1)
                    idcg = 1 / np.log2(1 + 1)
                    ndcg_sum += dcg / idcg

            # console log
            print(f"[{'Stress' if stress_mode else label}] Q: {query}")
            print(f"A: {ans}")
            print(f"Citations: {cites}")
            print(f"Grounding Score: {gscore:.3f}, Latency: {latency:.1f}ms")
            print("---")

            if csv_writer:
                csv_writer.writerow({
                    "Mode": "azure" if config.USE_AZURE else "local",
                    "Type": label if stress_mode else label,  # Use Synthetic/Adversarial
                    "Query": query,
                    "Expected": expected_phrase,
                    "Answer": ans,
                    "Hit": int(correct),
                    "GroundingScore": round(gscore, 3),
                    "LatencyMs": round(latency, 1)
                })

    # aggregate
    hit_rate = hits / n if n else 0
    avg_score = np.mean(scores) if scores else 0.0

    if stress_mode:
        print(f"[Stress] Mode: {'azure' if config.USE_AZURE else 'local'}")
        print(f"n={n} | HitRate={hit_rate:.2f} | AvgScore={avg_score:.3f} "
              f"(Precision/Recall/MRR/nDCG skipped in stress mode)")
    else:
        precision_at_k = precision_sum / n if n else 0
        recall_at_k = recall_sum / n if n else 0
        mrr = mrr_sum / n if n else 0
        ndcg = ndcg_sum / n if n else 0
        print(f"Mode: {'azure' if config.USE_AZURE else 'local'}")
        print(
            f"n={n} | HitRate={hit_rate:.2f} | "
            f"Precision@{k}={precision_at_k:.2f} | Recall@{k}={recall_at_k:.2f} | "
            f"MRR={mrr:.2f} | nDCG={ndcg:.2f} | AvgScore={avg_score:.3f}"
        )


if __name__ == "__main__":
    stress = "--stress" in sys.argv
    if stress:
        print("\n=== Running Stress Tests ===")
        with open("stress_results.csv", "w", newline="", encoding="utf-8") as f:
            fieldnames = ["Mode", "Type", "Query", "Expected", "Answer", "Hit", "GroundingScore", "LatencyMs"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            # Now each run_eval writes Synthetic or Adversarial to Type column
            run_eval("stress_tests/synthetic_eval.jsonl", stress_mode=True, label="Synthetic", csv_writer=writer)
            run_eval("stress_tests/adversarial_eval.jsonl", stress_mode=True, label="Adversarial", csv_writer=writer)

        print("\n>> Stress results saved to stress_results.csv")
    else:
        run_eval()
