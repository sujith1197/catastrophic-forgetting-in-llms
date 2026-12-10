"""
Standard Continual Learning Evaluation Metrics (Lopez-Paz & Ranzato, 2017; Chaudhry et al., 2018).
"""

from typing import Dict
import numpy as np


def compute_continual_metrics(
    R: np.ndarray, zero_shot: np.ndarray
) -> Dict[str, float]:
    """
    Given N x N accuracy matrix R where R[i, j] is accuracy on task j after training task i:
    - average_accuracy: mean accuracy across all N tasks after final task N.
    - bwt (Backward Transfer): mean(R[N-1, j] - R[j, j]) for j in 0..N-2 (negative = forgetting).
    - fwt (Forward Transfer): mean(R[j-1, j] - zero_shot[j]) for j in 1..N-1.
    - forgetting_measure: mean(max_{l < N-1}(R[l, j]) - R[N-1, j]) for j in 0..N-2.
    - task1_retention: R[N-1, 0] / max(R[0, 0], 1e-8)
    """
    N = R.shape[0]
    avg_acc = float(np.mean(R[N - 1, :]))

    if N > 1:
        bwt = float(np.mean([R[N - 1, j] - R[j, j] for j in range(N - 1)]))
        fwt = float(np.mean([R[j - 1, j] - zero_shot[j] for j in range(1, N)]))
        fm = float(
            np.mean([np.max(R[: N - 1, j]) - R[N - 1, j] for j in range(N - 1)])
        )
    else:
        bwt = 0.0
        fwt = 0.0
        fm = 0.0

    task1_retention = float(R[N - 1, 0] / max(R[0, 0], 1e-8))
    return {
        "average_accuracy": avg_acc,
        "bwt": bwt,
        "fwt": fwt,
        "forgetting_measure": fm,
        "task1_retention": task1_retention,
    }
