"""
Main experiment runner for Investigating Catastrophic Forgetting in Continually Fine-Tuned LLMs.
Runs Naive Fine-Tuning, EWC, Experience Replay, and LoRA Adapter Isolation across multiple seeds,
computes continual learning metrics, and generates plots and CSV/JSON artifacts.
"""

import json
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

from src.data.sequential_tasks import build_sequential_tasks
from src.continual.methods import run_continual_training
from src.eval.metrics import compute_continual_metrics
from src.viz.plotting import (
    plot_accuracy_heatmaps,
    plot_forgetting_curves,
    plot_metrics_comparison,
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    results_dir = root / "results"
    plots_dir = root / "plots"
    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    strategies = ["naive", "ewc", "replay", "lora"]
    seeds = [42, 101, 202]

    all_matrices: Dict[str, List[np.ndarray]] = {s: [] for s in strategies}
    per_seed_rows: List[Dict] = []
    summary_rows: List[Dict] = []

    task_names: List[str] = []

    for strat in strategies:
        strat_metrics: List[Dict[str, float]] = []
        param_counts: List[int] = []
        backbone_params = 0

        for seed in seeds:
            tasks = build_sequential_tasks(seed=seed, n_train=240, n_test=100)
            if not task_names:
                task_names = [t.name for t in tasks]

            res = run_continual_training(
                strategy=strat,
                tasks=tasks,
                epochs_per_task=18,
                batch_size=32,
                lr=4e-3,
                ewc_lambda=250.0,
                replay_buffer_per_task=40,
                seed=seed,
            )
            R = res["accuracy_matrix"]
            metrics = compute_continual_metrics(R, res["zero_shot"])
            all_matrices[strat].append(R)
            strat_metrics.append(metrics)
            backbone_params = res["total_backbone_params"]
            param_counts.append(int(np.mean(res["trainable_params_per_task"][1:])))

            per_seed_rows.append(
                {
                    "strategy": strat,
                    "seed": seed,
                    **metrics,
                    "final_t1_acc": float(R[-1, 0]),
                    "final_t2_acc": float(R[-1, 1]),
                    "final_t3_acc": float(R[-1, 2]),
                    "final_t4_acc": float(R[-1, 3]),
                }
            )

        summary_row = {
            "strategy": strat,
            "backbone_params": backbone_params,
            "avg_trainable_params_t2_t4": int(np.mean(param_counts)),
        }
        for key in ["average_accuracy", "bwt", "fwt", "forgetting_measure", "task1_retention"]:
            vals = [m[key] for m in strat_metrics]
            summary_row[f"{key}_mean"] = float(np.mean(vals))
            summary_row[f"{key}_std"] = float(np.std(vals))
        summary_rows.append(summary_row)

    mean_matrices = {
        s: np.mean(np.stack(mats, axis=0), axis=0) for s, mats in all_matrices.items()
    }

    pd.DataFrame(summary_rows).to_csv(results_dir / "summary_metrics.csv", index=False)
    pd.DataFrame(per_seed_rows).to_csv(results_dir / "per_seed_metrics.csv", index=False)

    with open(results_dir / "accuracy_matrices.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "task_names": task_names,
                "mean_matrices": {s: m.tolist() for s, m in mean_matrices.items()},
            },
            f,
            indent=2,
        )

    plot_forgetting_curves(mean_matrices, task_names, plots_dir / "forgetting_curves.png")
    plot_accuracy_heatmaps(mean_matrices, task_names, plots_dir / "accuracy_heatmaps.png")
    plot_metrics_comparison(summary_rows, plots_dir / "metrics_comparison.png")

    print("=== Summary Metrics (Mean +/- Std across 3 seeds) ===")
    for r in summary_rows:
        print(
            f"{r['strategy']:>6s} | AvgAcc: {r['average_accuracy_mean']*100:5.1f}% ± {r['average_accuracy_std']*100:4.1f}% "
            f"| BWT: {r['bwt_mean']*100:+6.1f}% | FM: {r['forgetting_measure_mean']*100:5.1f}% "
            f"| Trainable Params (T2-T4): {r['avg_trainable_params_t2_t4']}"
        )


if __name__ == "__main__":
    main()
