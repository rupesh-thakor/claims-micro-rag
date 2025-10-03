# tune_thresholds.py
import json
import time
import importlib
import csv
import config
import rag
import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve


def run_eval(min_score: float, k: int = 3, use_azure: bool = False, path: str = "eval.jsonl"):
    # reload modules with updated config
    config.MIN_SCORE = min_score
    rag.USE_AZURE = use_azure
    importlib.reload(rag)

    n = 0
    hits, precision_sum, recall_sum, mrr_sum, ndcg_sum = 0, 0, 0, 0, 0
    scores, labels = [], []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            query = obj["query"]
            expected_phrase = obj["expected"]
            expected_doc = obj.get("expected_doc")

            n += 1
            ans, cites, _, gscore = rag.answer(query, k=k)
            scores.append(gscore)

            phrase_ok = expected_phrase.lower() in ans.lower()
            doc_ranks = [i for i, c in enumerate(cites, 1) if expected_doc and c["doc"] == expected_doc]
            correct = phrase_ok and bool(doc_ranks)
            labels.append(1 if correct else 0)

            if correct:
                hits += 1

            if cites:
                rel = sum(1 for c in cites if expected_phrase.lower() in c["snippet"].lower())
                precision_sum += rel / len(cites)

            recall_sum += 1 if doc_ranks else 0

            if doc_ranks:
                mrr_sum += 1 / doc_ranks[0]
                rank = doc_ranks[0]
                dcg = 1 / np.log2(rank + 1)
                idcg = 1 / np.log2(1 + 1)
                ndcg_sum += dcg / idcg

    hit_rate = hits / n if n else 0
    precision_at_k = precision_sum / n if n else 0
    recall_at_k = recall_sum / n if n else 0
    mrr = mrr_sum / n if n else 0
    ndcg = ndcg_sum / n if n else 0
    avg_score = sum(scores) / len(scores) if scores else 0

    return hit_rate, precision_at_k, recall_at_k, mrr, ndcg, avg_score, scores, labels


def main(thresholds=None, k=3, path="eval.jsonl"):
    thresholds = thresholds or config.THRESHOLDS
    rows, best_metric_rows = [], []

    metrics = {
        "Local": {"hitrate": [], "precision": [], "recall": [], "mrr": [], "ndcg": []},
        "Azure": {"hitrate": [], "precision": [], "recall": [], "mrr": [], "ndcg": []},
    }

    for mode in ["Local", "Azure"]:
        use_azure = mode == "Azure"
        print(f"\n {mode} Mode ")
        print(f"{'MIN_SCORE':<10} | {'HitRate':<7} | {'Precision':<9} | {'Recall':<7} | {'MRR':<6} | {'nDCG':<6} | {'AvgScore':<8} | {'Weighted':<8}")
        print("-" * 100)

        best = None

        for th in thresholds:
            hit, prec, recall, mrr, ndcg, avg, scores, labels = run_eval(th, k=k, use_azure=use_azure, path=path)

            weighted = (
                config.WEIGHT_HITRATE * hit
                + config.WEIGHT_PRECISION * prec
                + config.WEIGHT_NDCG * ndcg
            )

            print(f"{th:<10} | {hit:.2f}   | {prec:.2f}     | {recall:.2f}   | {mrr:.2f} | {ndcg:.2f} | {avg:.3f} | {weighted:.3f}")

            rows.append({
                "Mode": mode,
                "MIN_SCORE": th,
                "HitRate": round(hit, 2),
                "Precision": round(prec, 2),
                "Recall": round(recall, 2),
                "MRR": round(mrr, 2),
                "nDCG": round(ndcg, 2),
                "AvgScore": round(avg, 3),
                "WeightedScore": round(weighted, 3),
            })

            metrics[mode]["hitrate"].append(hit)
            metrics[mode]["precision"].append(prec)
            metrics[mode]["recall"].append(recall)
            metrics[mode]["mrr"].append(mrr)
            metrics[mode]["ndcg"].append(ndcg)

            if best is None or weighted > best["score"]:
                best = {"score": weighted, "th": th, "hit": hit, "prec": prec, "ndcg": ndcg, "scores": scores, "labels": labels}

        # Suggested MIN_SCORE
        print(f"\n Suggested MIN_SCORE for {mode}: {best['th']} "
              f"(Weighted={best['score']:.3f}, HitRate={best['hit']:.2f}, Precision={best['prec']:.2f}, nDCG={best['ndcg']:.2f})")

        # Best per metric
        best_per_metric = {}
        for metric_name in ["hitrate", "precision", "recall", "mrr", "ndcg"]:
            values = metrics[mode][metric_name]
            max_idx = int(np.argmax(values))
            best_per_metric[metric_name] = (thresholds[max_idx], values[max_idx])
            best_metric_rows.append([mode, metric_name, thresholds[max_idx], round(values[max_idx], 3)])

        print("\n Best thresholds per metric:")
        for m, (th, val) in best_per_metric.items():
            print(f"  - {m.capitalize():<9}: {th} (score={val:.2f})")

        # Calibration & confidence plots
        y_true, y_scores = best["labels"], best["scores"]
        prob_true, prob_pred = calibration_curve(y_true, y_scores, n_bins=10, strategy="uniform")

        plt.figure(figsize=(6, 6))
        plt.plot(prob_pred, prob_true, marker="o", label="Calibration curve")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
        plt.xlabel("Predicted probability (avg score)")
        plt.ylabel("True accuracy")
        plt.title(f"Calibration Curve ({mode})")
        plt.legend()
        plt.grid(True)
        plt.savefig(f"calibration_{mode.lower()}.png", dpi=150)
        plt.close()

        plt.figure(figsize=(8, 4))
        plt.hist([s for s, l in zip(y_scores, y_true) if l == 1], bins=10, alpha=0.7, label="Correct", color="green")
        plt.hist([s for s, l in zip(y_scores, y_true) if l == 0], bins=10, alpha=0.7, label="Incorrect", color="red")
        plt.xlabel("Grounding score")
        plt.ylabel("Frequency")
        plt.title(f"Confidence Distribution ({mode})")
        plt.legend()
        plt.grid(True)
        plt.savefig(f"confidence_hist_{mode.lower()}.png", dpi=150)
        plt.close()

    # Save CSVs
    with open("threshold_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Mode", "MIN_SCORE", "HitRate", "Precision", "Recall", "MRR", "nDCG", "AvgScore", "WeightedScore"])
        writer.writeheader()
        writer.writerows(rows)

    with open("best_thresholds.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Mode", "Metric", "BestThreshold", "Score"])
        writer.writerows(best_metric_rows)

    # Metric plots
    def plot_metric(metric_name, ylabel, filename):
        plt.figure(figsize=(8, 5))
        for mode, color in zip(["Local", "Azure"], ["blue", "green"]):
            plt.plot(thresholds, metrics[mode][metric_name], marker="o", label=f"{mode} {metric_name.capitalize()}", color=color)
        plt.xlabel("MIN_SCORE")
        plt.ylabel(ylabel)
        plt.title(f"{ylabel} vs MIN_SCORE")
        plt.ylim(0, 1.1)
        plt.legend()
        plt.grid(True)
        plt.savefig(filename, dpi=150)
        plt.close()

    plot_metric("recall", "Recall", "threshold_plot_recall.png")
    plot_metric("mrr", "MRR", "threshold_plot_mrr.png")
    plot_metric("ndcg", "nDCG", "threshold_plot_ndcg.png")

    return rows, best_metric_rows


if __name__ == "__main__":
    main()
