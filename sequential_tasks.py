"""
Sequential NLP task generator for investigating catastrophic forgetting.

Generates four sequential text-classification tasks over a shared 128-token
vocabulary with controlled domain shift and polysemous cue tokens so that
representation drift and parameter interference are directly measurable.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass
class TaskDataset:
    name: str
    description: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


TASK_SPECS = [
    {
        "name": "T1_Sentiment",
        "description": "Product review sentiment polarity (Positive vs. Negative)",
        "pos_cues": list(range(10, 26)),
        "neg_cues": list(range(26, 42)),
        "shared_polysemous": list(range(42, 50)),  # positive in T1, negative in T2
        "polarity_flip": False,
    },
    {
        "name": "T2_Spam",
        "description": "Email spam & phishing detection (Ham vs. Spam)",
        "pos_cues": list(range(50, 66)),
        "neg_cues": list(range(66, 82)),
        "shared_polysemous": list(range(42, 50)),  # flipped association vs T1
        "polarity_flip": True,
    },
    {
        "name": "T3_Intent",
        "description": "Support ticket urgency triage (Standard vs. Urgent)",
        "pos_cues": list(range(82, 96)),
        "neg_cues": list(range(96, 110)),
        "shared_polysemous": list(range(10, 18)),  # overlaps with T1 pos_cues
        "polarity_flip": True,
    },
    {
        "name": "T4_Factuality",
        "description": "Claim verification (Supported vs. Refuted)",
        "pos_cues": list(range(110, 119)),
        "neg_cues": list(range(119, 128)),
        "shared_polysemous": list(range(50, 58)),  # overlaps with T2 pos_cues
        "polarity_flip": True,
    },
]


def _generate_split(
    rng: np.random.Generator,
    spec: Dict,
    n_samples: int,
    seq_len: int,
    vocab_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    X = np.zeros((n_samples, seq_len), dtype=np.int64)
    y = np.zeros(n_samples, dtype=np.int64)

    # Background syntactic filler tokens: 2..9 (0=PAD, 1=BOS)
    filler_tokens = np.arange(2, 10)
    pos_pool = np.array(spec["pos_cues"])
    neg_pool = np.array(spec["neg_cues"])
    poly_pool = np.array(spec["shared_polysemous"])

    for i in range(n_samples):
        label = int(i >= n_samples // 2)  # 0 or 1 balanced
        y[i] = label

        seq = rng.choice(filler_tokens, size=seq_len, replace=True)
        seq[0] = 1  # BOS token

        # Place 4-6 task-specific cue tokens
        n_cues = rng.integers(4, 7)
        cue_positions = rng.choice(np.arange(1, seq_len), size=n_cues, replace=False)

        primary_pool = pos_pool if label == 1 else neg_pool
        seq[cue_positions[: n_cues - 2]] = rng.choice(
            primary_pool, size=n_cues - 2, replace=True
        )

        # Place polysemous tokens to create realistic cross-task interference
        poly_label = (1 - label) if spec["polarity_flip"] else label
        if poly_label == 1:
            seq[cue_positions[n_cues - 2 :]] = rng.choice(
                poly_pool, size=2, replace=True
            )
        else:
            seq[cue_positions[n_cues - 2 :]] = rng.choice(
                primary_pool, size=2, replace=True
            )

        # Occasional label-preserving noise (10% token swap)
        if rng.random() < 0.10:
            noise_pos = rng.integers(1, seq_len)
            seq[noise_pos] = rng.integers(2, vocab_size)

        X[i] = seq

    perm = rng.permutation(n_samples)
    return X[perm], y[perm]


def build_sequential_tasks(
    seed: int = 42,
    n_train: int = 240,
    n_test: int = 100,
    seq_len: int = 16,
    vocab_size: int = 128,
) -> List[TaskDataset]:
    """Build the 4 sequential NLP benchmark tasks."""
    rng = np.random.default_rng(seed)
    tasks: List[TaskDataset] = []
    for spec in TASK_SPECS:
        X_train, y_train = _generate_split(rng, spec, n_train, seq_len, vocab_size)
        X_test, y_test = _generate_split(rng, spec, n_test, seq_len, vocab_size)
        tasks.append(
            TaskDataset(
                name=spec["name"],
                description=spec["description"],
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
            )
        )
    return tasks
