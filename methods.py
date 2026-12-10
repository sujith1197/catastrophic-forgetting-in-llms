"""
Continual fine-tuning strategies:
1. Naive Sequential Fine-Tuning (baseline)
2. Elastic Weight Consolidation (EWC) via diagonal Fisher Information Matrix
3. Experience Replay (episodic memory buffer)
4. LoRA Adapter Isolation (frozen backbone + task-specific low-rank adapters)
"""

from typing import Dict, List, Optional, Tuple
import numpy as np

from src.data.sequential_tasks import TaskDataset
from src.models.tiny_transformer import TinyTransformerClassifier


class AdamW:
    def __init__(self, params: Dict[str, np.ndarray], lr: float = 3e-3, weight_decay: float = 1e-4):
        self.lr = lr
        self.weight_decay = weight_decay
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1e-8
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> None:
        self.t += 1
        for k, g in grads.items():
            p = params[k]
            if p.ndim >= 2:
                g = g + self.weight_decay * p
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[k] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1.0 - self.beta2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def compute_diagonal_fisher(
    model: TinyTransformerClassifier,
    X: np.ndarray,
    y: np.ndarray,
    max_samples: int = 128,
) -> Dict[str, np.ndarray]:
    """Estimate empirical diagonal Fisher Information Matrix on a task dataset."""
    fisher = {k: np.zeros_like(v) for k, v in model.params.items()}
    n = min(len(X), max_samples)
    for i in range(n):
        _, grads = model.loss_and_grads(X[i : i + 1], y[i : i + 1])
        for k, g in grads.items():
            fisher[k] += g * g
    for k in fisher:
        fisher[k] /= max(1, n)
    return fisher


def run_continual_training(
    strategy: str,
    tasks: List[TaskDataset],
    epochs_per_task: int = 18,
    batch_size: int = 32,
    lr: float = 4e-3,
    ewc_lambda: float = 250.0,
    replay_buffer_per_task: int = 40,
    seed: int = 42,
) -> Dict:
    """
    Train sequentially across `tasks` using `strategy` in {'naive', 'ewc', 'replay', 'lora'}.
    Returns accuracy matrix R (N x N), baseline zero-shot accuracies, and trainable param counts.
    """
    rng = np.random.default_rng(seed)
    model = TinyTransformerClassifier(seed=seed)
    n_tasks = len(tasks)
    R = np.zeros((n_tasks, n_tasks), dtype=np.float64)

    # Zero-shot accuracies before any training (for Forward Transfer)
    zero_shot = np.array(
        [model.evaluate_accuracy(t.X_test, t.y_test) for t in tasks], dtype=np.float64
    )

    ewc_consolidation: List[Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]] = []
    replay_X: List[np.ndarray] = []
    replay_y: List[np.ndarray] = []
    trainable_params_per_task: List[int] = []

    if strategy == "lora":
        # Warm-start backbone on Task 1, then freeze backbone and isolate adapters for all tasks
        # (or train Task 1 with full params, freeze, and add LoRA adapters for T2..T4;
        # here we train T1 on backbone + freeze for T2..T4 for realistic LLM continual fine-tuning).
        pass

    for t_idx, task in enumerate(tasks):
        if strategy == "lora":
            if t_idx == 0:
                model.freeze_backbone = False
                model.active_adapter = None
                opt = AdamW(model.params, lr=lr)
                trainable_params_per_task.append(
                    sum(v.size for v in model.params.values())
                )
            else:
                model.freeze_backbone = True
                model.init_lora_adapter(task.name, seed=seed + t_idx)
                opt = AdamW(model.get_trainable_params(), lr=lr * 1.5)
                trainable_params_per_task.append(
                    sum(v.size for v in model.get_trainable_params().values())
                )
        else:
            opt = AdamW(model.params, lr=lr)
            trainable_params_per_task.append(sum(v.size for v in model.params.values()))

        n_train = len(task.X_train)
        for _epoch in range(epochs_per_task):
            perm = rng.permutation(n_train)
            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                Xb, yb = task.X_train[idx], task.y_train[idx]

                if strategy == "replay" and len(replay_X) > 0:
                    buf_X = np.concatenate(replay_X, axis=0)
                    buf_y = np.concatenate(replay_y, axis=0)
                    rep_n = min(len(Xb), len(buf_X))
                    rep_idx = rng.choice(len(buf_X), size=rep_n, replace=False)
                    Xb = np.concatenate([Xb, buf_X[rep_idx]], axis=0)
                    yb = np.concatenate([yb, buf_y[rep_idx]], axis=0)

                _, grads = model.loss_and_grads(Xb, yb)

                if strategy == "ewc" and len(ewc_consolidation) > 0:
                    for theta_star, fisher in ewc_consolidation:
                        for k in grads:
                            grads[k] += ewc_lambda * fisher[k] * (model.params[k] - theta_star[k])

                opt.step(model.get_trainable_params(), grads)

        # Post-task consolidation
        if strategy == "ewc":
            fisher = compute_diagonal_fisher(model, task.X_train, task.y_train)
            ewc_consolidation.append((model.clone_params(), fisher))
        elif strategy == "replay":
            pick = rng.choice(
                n_train, size=min(replay_buffer_per_task, n_train), replace=False
            )
            replay_X.append(task.X_train[pick])
            replay_y.append(task.y_train[pick])

        # Evaluate across all tasks seen so far (and unseen tasks for FWT)
        for eval_idx, eval_task in enumerate(tasks):
            if strategy == "lora":
                if eval_idx == 0:
                    model.active_adapter = None
                elif eval_task.name in model.lora_adapters:
                    model.active_adapter = eval_task.name
                else:
                    model.active_adapter = None
            R[t_idx, eval_idx] = model.evaluate_accuracy(
                eval_task.X_test, eval_task.y_test
            )

        # Restore active adapter state if needed
        if strategy == "lora" and t_idx > 0:
            model.active_adapter = task.name

    return {
        "strategy": strategy,
        "accuracy_matrix": R,
        "zero_shot": zero_shot,
        "trainable_params_per_task": trainable_params_per_task,
        "total_backbone_params": sum(v.size for v in model.params.values()),
    }
