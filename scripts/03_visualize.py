"""
Step 3: Generate charts from results.
Input:  results/metrics.csv
Output: results/comparison_chart.png, results/feature_importance.png
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

RESULTS_DIR = "../results"

# --- Model Comparison Bar Chart ---
metrics_df = pd.read_csv(f"{RESULTS_DIR}/metrics.csv")

fig, axes = plt.subplots(1, 3, figsize=(12, 5))
fig.suptitle("Model Performance Comparison", fontsize=14, fontweight="bold")

colors = ["#4C72B0", "#DD8452"]
metrics_to_plot = ["RMSE", "MAE", "R2"]

for ax, metric in zip(axes, metrics_to_plot):
    bars = ax.bar(metrics_df["model"], metrics_df[metric], color=colors, width=0.5)
    ax.set_title(metric)
    ax.set_ylim(0, metrics_df[metric].max() * 1.3)
    for bar, val in zip(bars, metrics_df[metric]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_xticklabels(metrics_df["model"], rotation=15, ha="right")

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/comparison_chart.png", dpi=150)
plt.close()
print(f"Saved: {RESULTS_DIR}/comparison_chart.png")

# --- Congestion by Hour (from saved summary if available) ---
hourly_path = f"{RESULTS_DIR}/hourly_congestion.csv"
if os.path.exists(hourly_path):
    hourly = pd.read_csv(hourly_path)
    plt.figure(figsize=(10, 5))
    plt.plot(hourly["pickup_hour"], hourly["avg_duration"], marker="o", color="#4C72B0")
    plt.fill_between(hourly["pickup_hour"], hourly["avg_duration"], alpha=0.2)
    plt.title("Average Trip Duration by Hour of Day")
    plt.xlabel("Hour")
    plt.ylabel("Avg Trip Duration (min)")
    plt.xticks(range(0, 24))
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/hourly_congestion.png", dpi=150)
    plt.close()
    print(f"Saved: {RESULTS_DIR}/hourly_congestion.png")

print("Visualization complete.")
