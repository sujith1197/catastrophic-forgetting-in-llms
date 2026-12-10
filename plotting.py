"""
Publication-quality visualizations for continual fine-tuning experiments.
"""

from pathlib import Path
from typing import Dict, List
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


STRATEGY_LABELS = {
    "naive": "Naive Fine-Tuning",
    "ewc": "EWC (Fisher Penalty)",
    "replay": "Experience Replay",
    "lora": "LoRA Adapter Isolation",
}

STRATEGY_COLORS = {
    "naive": "#D95F02",
    "ewc": "#7570B3",
    "replay": "#1B9E77",
    "lora": "#2B6CB0",
}


def plot_forgetting_curves(
    mean_matrices: Dict[str, np.ndarray],
    task_names: List[str],
    output_path: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, len(task_names), figsize=(16, 4.2), sharey=True)
    stages = np.arange(1, len(task_names) + 1)

    for j, ax in enumerate(axes):
        for strat, R in mean_matrices.items():
            ax.plot(
                stages[j:],
                R[j:, j] * 100.0,
                marker="o",
                linewidth=2.2,
                label=STRATEGY_LABELS.get(strat, strat),
                color=STRATEGY_COLORS.get(strat),
            )
        ax.set_title(f"Accuracy on {task_names[j]}", fontsize=11, fontweight="bold")
        ax.set_xlabel("After Training Stage", fontsize=10)
        ax.set_xticks(stages)
        ax.set_xticklabels([f"T{s}" for s in stages])
        ax.set_ylim(0, 105)
        if j == 0:
            ax.set_ylabel("Test Accuracy (%)", fontsize=10)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.06),
        ncol=4,
        frameon=True,
        fontsize=10,
    )
    fig.suptitle(
        "Catastrophic Forgetting Across Sequential Fine-Tuning Stages",
        fontsize=13,
        fontweight="bold",
        y=1.13,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_heatmaps(
    mean_matrices: Dict[str, np.ndarray],
    task_names: List[str],
    output_path: Path,
) -> None:
    sns.set_theme(style="white", context="notebook")
    fig, axes = plt.subplots(1, len(mean_matrices), figsize=(16, 4.2))
    short_names = [f"T{i+1}" for i in range(len(task_names))]

    for ax, (strat, R) in zip(axes, mean_matrices.items()):
        sns.heatmap(
            R * 100.0,
            annot=True,
            fmt=".1f",
            cmap="YlGnBu",
            vmin=10,
            vmax=100,
            cbar=strat == list(mean_matrices.keys())[-1],
            xticklabels=short_names,
            yticklabels=[f"After {s}" for s in short_names],
            ax=ax,
            linewidths=0.5,
        )
        ax.set_title(STRATEGY_LABELS.get(strat, strat), fontsize=11, fontweight="bold")
        ax.set_xlabel("Evaluated Task")

    fig.suptitle(
        "Sequential Task Accuracy Matrices R[i, j] (%)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_comparison(
    summary_rows: List[Dict],
    output_path: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    strategies = [r["strategy"] for r in summary_rows]
    labels = [STRATEGY_LABELS.get(s, s) for s in strategies]
    colors = [STRATEGY_COLORS.get(s) for s in strategies]

    metrics_cfg = [
        ("average_accuracy_mean", "Final Average Accuracy (%)", 100.0, (0, 108)),
        ("bwt_mean", "Backward Transfer BWT (%)", 100.0, (-72, 12)),
        ("forgetting_measure_mean", "Forgetting Measure FM (%)", 100.0, (0, 72)),
    ]

    for ax, (key, title, scale, ylim) in zip(axes, metrics_cfg):
        vals = [r[key] * scale for r in summary_rows]
        bars = ax.bar(labels, vals, color=colors, width=0.56, edgecolor="#222222", linewidth=0.6)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_ylim(*ylim)
        ax.axhline(0, color="#444444", linewidth=0.9)
        ax.tick_params(axis="x", rotation=18)
        for bar, v in zip(bars, vals):
            offset = 1.8 if v >= 0 else -2.2
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + offset,
                f"{v:.1f}%",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=9,
                fontweight="bold",
            )

    fig.suptitle(
        "Continual Learning Mitigation Strategies: Accuracy vs. Forgetting",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
