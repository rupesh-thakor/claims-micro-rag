# plot_radar.py
"""
Radar chart comparison of Local vs Azure metrics.
Generates radar_plot.png
"""

import csv
import numpy as np
import matplotlib.pyplot as plt


def load_best_results(csv_file: str = "best_thresholds.csv"):
    """
    Loads best thresholds CSV and aggregates Local vs Azure metrics.
    Returns:
        metrics (list[str]), local_vals (list[float]), azure_vals (list[float])
    """
    metrics = []
    local_vals = []
    azure_vals = []

    with open(csv_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            metric = row["Metric"].capitalize()
            if row["Mode"] == "Local":
                metrics.append(metric)
                local_vals.append(float(row["Score"]))
            elif row["Mode"] == "Azure":
                azure_vals.append(float(row["Score"]))

    return metrics, local_vals, azure_vals


def plot_radar(metrics, local_vals, azure_vals, out_file="radar_plot.png"):
    """
    Create a radar/spider chart comparing Local vs Azure.
    """
    # Number of metrics
    N = len(metrics)

    # Angles for each axis
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # loop back to start

    # Values (loop back to start as well)
    local_vals += local_vals[:1]
    azure_vals += azure_vals[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    # Draw one axe per metric
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    # Set ticks and labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=10)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=9)

    # Plot Local
    ax.plot(angles, local_vals, linewidth=2, linestyle="solid", label="Local", color="blue")
    ax.fill(angles, local_vals, color="blue", alpha=0.25)

    # Plot Azure
    ax.plot(angles, azure_vals, linewidth=2, linestyle="solid", label="Azure", color="green")
    ax.fill(angles, azure_vals, color="green", alpha=0.25)

    # Title and legend
    ax.set_title("Local vs Azure Performance Metrics", size=14, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    plt.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Radar chart saved as {out_file}")


if __name__ == "__main__":
    metrics, local_vals, azure_vals = load_best_results("best_thresholds.csv")
    plot_radar(metrics, local_vals, azure_vals)
