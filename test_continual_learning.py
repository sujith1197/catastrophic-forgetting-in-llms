"""
Unit tests for Transformer gradients, continual learning metrics, and LoRA isolation.
"""

import unittest
import numpy as np

from src.data.sequential_tasks import build_sequential_tasks
from src.models.tiny_transformer import TinyTransformerClassifier
from src.eval.metrics import compute_continual_metrics
from src.continual.methods import compute_diagonal_fisher, run_continual_training


class TestContinualLearningProject(unittest.TestCase):
    def test_transformer_analytical_gradients(self):
        rng = np.random.default_rng(7)
        model = TinyTransformerClassifier(vocab_size=32, d_model=8, d_ff=16, seq_len=6, seed=7)
        X = rng.integers(1, 32, size=(4, 6))
        y = np.array([0, 1, 0, 1])
        loss, grads = model.loss_and_grads(X, y)
        self.assertTrue(np.isfinite(loss))

        eps = 1e-5
        for key in ["Wq", "W1", "W_cls", "ln1_g"]:
            param = model.params[key]
            idx = tuple(0 for _ in range(param.ndim))
            orig = param[idx]
            param[idx] = orig + eps
            l_plus, _ = model.loss_and_grads(X, y)
            param[idx] = orig - eps
            l_minus, _ = model.loss_and_grads(X, y)
            param[idx] = orig
            num_grad = (l_plus - l_minus) / (2.0 * eps)
            self.assertAlmostEqual(
                grads[key][idx], num_grad, places=5, msg=f"Gradient mismatch for {key}"
            )

    def test_continual_metrics_math(self):
        R = np.array(
            [
                [0.90, 0.50, 0.50],
                [0.70, 0.92, 0.50],
                [0.60, 0.72, 0.94],
            ]
        )
        zero_shot = np.array([0.50, 0.50, 0.50])
        m = compute_continual_metrics(R, zero_shot)
        self.assertAlmostEqual(m["average_accuracy"], (0.60 + 0.72 + 0.94) / 3.0, places=6)
        self.assertAlmostEqual(m["bwt"], ((0.60 - 0.90) + (0.72 - 0.92)) / 2.0, places=6)
        self.assertAlmostEqual(m["forgetting_measure"], ((0.90 - 0.60) + (0.92 - 0.72)) / 2.0, places=6)

    def test_fisher_non_negative(self):
        tasks = build_sequential_tasks(seed=11, n_train=40, n_test=20)
        model = TinyTransformerClassifier(seed=11)
        fisher = compute_diagonal_fisher(model, tasks[0].X_train, tasks[0].y_train, max_samples=20)
        for v in fisher.values():
            self.assertTrue(np.all(v >= 0.0))

    def test_lora_zero_forgetting_on_task1(self):
        tasks = build_sequential_tasks(seed=3, n_train=120, n_test=60)
        res = run_continual_training("lora", tasks, epochs_per_task=10, seed=3)
        R = res["accuracy_matrix"]
        # Task 1 uses frozen backbone after stage 1, so R[:, 0] must remain constant!
        self.assertTrue(np.allclose(R[:, 0], R[0, 0]))


if __name__ == "__main__":
    unittest.main()
