# Investigating Catastrophic Forgetting in Continually Fine-Tuned LLMs Across Sequential Tasks

A self-contained, reproducible Python research benchmark for measuring and mitigating **catastrophic forgetting** when fine-tuning Transformer language-model classifiers sequentially across multiple NLP tasks.

## Project Structure

```text
catastrophic_forgetting_project/
├── README.md
├── requirements.txt
├── src/
│   ├── data/
│   │   └── sequential_tasks.py      # 4 sequential NLP tasks with polysemous cue drift
│   ├── models/
│   │   └── tiny_transformer.py      # Pure-NumPy Transformer + analytical backprop + LoRA
│   ├── continual/
│   │   └── methods.py               # AdamW, Naive, EWC (Fisher), Experience Replay, LoRA
│   ├── eval/
│   │   └── metrics.py               # Average Accuracy, BWT, FWT, Forgetting Measure
│   └── viz/
│       └── plotting.py              # Forgetting curves, R[i,j] heatmaps, metric comparisons
├── scripts/
│   └── run_experiments.py           # Multi-seed benchmark runner & artifact generator
├── tests/
│   └── test_continual_learning.py   # Finite-difference gradient check & continual learning tests
├── results/
│   ├── summary_metrics.csv
│   ├── per_seed_metrics.csv
│   └── accuracy_matrices.json
└── plots/
    ├── forgetting_curves.png
    ├── accuracy_heatmaps.png
    └── metrics_comparison.png
```

## Sequential Tasks (`T1 -> T2 -> T3 -> T4`)

1. **`T1_Sentiment`**: Product review sentiment polarity (Positive vs. Negative)
2. **`T2_Spam`**: Email spam & phishing detection (Ham vs. Spam)
3. **`T3_Intent`**: Support ticket urgency triage (Standard vs. Urgent)
4. **`T4_Factuality`**: Claim verification (Supported vs. Refuted)

Tasks share a 128-token vocabulary with overlapping polysemous cue tokens whose label associations shift across tasks, inducing realistic representation drift and parameter interference.

## Continual Learning Strategies Compared

- **Naive Sequential Fine-Tuning (`naive`)**: Standard AdamW fine-tuning across `T1 -> T2 -> T3 -> T4` with no forgetting mitigation.
- **Elastic Weight Consolidation (`ewc`)**: Diagonal Fisher Information Matrix regularization ($\lambda = 250.0$) anchoring weights important to prior tasks.
- **Experience Replay (`replay`)**: Fixed episodic memory buffer (`40` samples per prior task) interleaved with new-task mini-batches.
- **LoRA Adapter Isolation (`lora`)**: Freezes the `T1`-trained Transformer backbone (`12,578` params) and trains lightweight rank-4 LoRA adapters + task heads (`578` trainable params per task, 4.6% of backbone) for `T2`–`T4`.

## Empirical Results (3-Seed Mean ± Std)

| Strategy | Final Avg Accuracy | Backward Transfer (BWT) | Forgetting Measure (FM) | Trainable Params (T2–T4) |
|---|---:|---:|---:|---:|
| Naive Fine-Tuning | 55.2% ± 1.5% | -59.1% | 59.1% | 12,578 (100.0%) |
| EWC (Fisher Penalty) | 60.7% ± 0.4% | -51.9% | 51.9% | 12,578 (100.0%) |
| Experience Replay | **94.6% ± 1.3%** | -5.9% | 5.9% | 12,578 (100.0%) |
| LoRA Adapter Isolation | 79.2% ± 9.8% | **+0.0%** | **0.0%** | **578 (4.6%)** |

## Quickstart

```bash
pip install -r requirements.txt
PYTHONPATH=. python3 -m unittest discover -s tests -v
PYTHONPATH=. python3 scripts/run_experiments.py
```
