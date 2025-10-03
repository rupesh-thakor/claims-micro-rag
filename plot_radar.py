# plot_radar.py
# quick spider chart comparing Local vs Azure metrics
# reads best_thresholds.csv -> spits out radar_plot.png

import csv, numpy as np, matplotlib.pyplot as plt


def load_best_results(path="best_thresholds.csv"):
    metrics, local, azure = [], [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m = row["Metric"].capitalize()
            if row["Mode"] == "Local":
                metrics.append(m); local.append(float(row["Score"]))
            elif row["Mode"] == "Azure":
                azure.append(float(row["Score"]))
    return metrics, local, azure


def plot_radar(metrics, local, azure, out="radar_plot.png"):
    N = len(metrics)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    local = local + local[:1]
    azure = azure + azure[:1]

    fig, ax = plt.subplots(figsize=(7,7), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1)

    ax.set_xticks(angles[:-1]); ax.set_xticklabels(metrics, fontsize=10)
    ax.set_yticks([0.2,0.4,0.6,0.8,1.0]); ax.set_yticklabels([.2,.4,.6,.8,1.0], fontsize=9)

    ax.plot(angles, local, "o-", label="Local", color="b"); ax.fill(angles, local, "b", alpha=0.25)
    ax.plot(angles, azure, "o-", label="Azure", color="g"); ax.fill(angles, azure, "g", alpha=0.25)

    ax.set_title("Local vs Azure Performance", size=14, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3,1.1))

    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[ok] radar saved -> {out}")


if __name__ == "__main__":
    m, l, a = load_best_results()
    plot_radar(m, l, a)
