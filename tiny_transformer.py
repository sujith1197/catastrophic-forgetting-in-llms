"""
Compact Transformer Classifier in pure NumPy with full analytical backpropagation
and optional Low-Rank Adaptation (LoRA) layers for continual learning studies.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np


def _sinusoidal_pos_encoding(seq_len: int, d_model: int) -> np.ndarray:
    pos = np.arange(seq_len)[:, None]
    div = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
    pe = np.zeros((seq_len, d_model), dtype=np.float64)
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)
    return pe


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shift)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def _layernorm_forward(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
) -> Tuple[np.ndarray, Dict]:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = (x - mean) * inv_std
    out = gamma * x_hat + beta
    cache = {"x_hat": x_hat, "inv_std": inv_std, "gamma": gamma}
    return out, cache


def _layernorm_backward(
    dout: np.ndarray, cache: Dict
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_hat = cache["x_hat"]
    inv_std = cache["inv_std"]
    gamma = cache["gamma"]
    d = dout.shape[-1]

    dgamma = np.sum(dout * x_hat, axis=tuple(range(dout.ndim - 1)))
    dbeta = np.sum(dout, axis=tuple(range(dout.ndim - 1)))

    dx_hat = dout * gamma
    dx = (
        inv_std
        / d
        * (
            d * dx_hat
            - np.sum(dx_hat, axis=-1, keepdims=True)
            - x_hat * np.sum(dx_hat * x_hat, axis=-1, keepdims=True)
        )
    )
    return dx, dgamma, dbeta


class TinyTransformerClassifier:
    """
    Single-block Transformer Encoder + Mean Pooling + Linear Head.
    Supports full fine-tuning as well as frozen-backbone LoRA adapters.
    """

    def __init__(
        self,
        vocab_size: int = 128,
        d_model: int = 32,
        d_ff: int = 64,
        seq_len: int = 16,
        num_classes: int = 2,
        lora_rank: int = 4,
        lora_alpha: float = 8.0,
        seed: int = 42,
    ):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_ff = d_ff
        self.seq_len = seq_len
        self.num_classes = num_classes
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_scale = lora_alpha / lora_rank

        rng = np.random.default_rng(seed)
        scale_e = 1.0 / np.sqrt(d_model)
        scale_ff = 1.0 / np.sqrt(d_ff)

        self.params: Dict[str, np.ndarray] = {
            "E": rng.normal(0, scale_e, size=(vocab_size, d_model)),
            "Wq": rng.normal(0, scale_e, size=(d_model, d_model)),
            "Wk": rng.normal(0, scale_e, size=(d_model, d_model)),
            "Wv": rng.normal(0, scale_e, size=(d_model, d_model)),
            "Wo": rng.normal(0, scale_e, size=(d_model, d_model)),
            "ln1_g": np.ones(d_model, dtype=np.float64),
            "ln1_b": np.zeros(d_model, dtype=np.float64),
            "W1": rng.normal(0, scale_e, size=(d_model, d_ff)),
            "b1": np.zeros(d_ff, dtype=np.float64),
            "W2": rng.normal(0, scale_ff, size=(d_ff, d_model)),
            "b2": np.zeros(d_model, dtype=np.float64),
            "ln2_g": np.ones(d_model, dtype=np.float64),
            "ln2_b": np.zeros(d_model, dtype=np.float64),
            "W_cls": rng.normal(0, scale_e, size=(d_model, num_classes)),
            "b_cls": np.zeros(num_classes, dtype=np.float64),
        }
        self.pos_enc = _sinusoidal_pos_encoding(seq_len, d_model)

        # Task-specific LoRA adapters: task_id -> param dict
        self.lora_adapters: Dict[str, Dict[str, np.ndarray]] = {}
        self.active_adapter: Optional[str] = None
        self.freeze_backbone: bool = False

    def init_lora_adapter(self, task_name: str, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        r = self.lora_rank
        d = self.d_model
        adapter = {
            "Aq": rng.normal(0, 1.0 / np.sqrt(d), size=(d, r)),
            "Bq": np.zeros((r, d), dtype=np.float64),
            "Av": rng.normal(0, 1.0 / np.sqrt(d), size=(d, r)),
            "Bv": np.zeros((r, d), dtype=np.float64),
            # Per-task lightweight classification head for LoRA isolation
            "W_cls": self.params["W_cls"].copy(),
            "b_cls": self.params["b_cls"].copy(),
        }
        self.lora_adapters[task_name] = adapter
        self.active_adapter = task_name

    def get_trainable_params(self) -> Dict[str, np.ndarray]:
        if self.freeze_backbone and self.active_adapter is not None:
            return self.lora_adapters[self.active_adapter]
        return self.params

    def clone_params(self) -> Dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, Dict]:
        B, T = X.shape
        x_emb = self.params["E"][X] + self.pos_enc[:T][None, :, :]

        Wq = self.params["Wq"]
        Wk = self.params["Wk"]
        Wv = self.params["Wv"]
        Wo = self.params["Wo"]
        W_cls = self.params["W_cls"]
        b_cls = self.params["b_cls"]

        adapter = None
        if self.active_adapter is not None and self.active_adapter in self.lora_adapters:
            adapter = self.lora_adapters[self.active_adapter]
            Wq = Wq + self.lora_scale * (adapter["Aq"] @ adapter["Bq"])
            Wv = Wv + self.lora_scale * (adapter["Av"] @ adapter["Bv"])
            W_cls = adapter["W_cls"]
            b_cls = adapter["b_cls"]

        Q = x_emb @ Wq
        K = x_emb @ Wk
        V = x_emb @ Wv

        scale = 1.0 / np.sqrt(self.d_model)
        scores = np.matmul(Q, K.transpose(0, 2, 1)) * scale
        attn_weights = _softmax(scores, axis=-1)
        attn_out = np.matmul(attn_weights, V)
        proj = attn_out @ Wo

        res1 = x_emb + proj
        h1, ln1_cache = _layernorm_forward(
            res1, self.params["ln1_g"], self.params["ln1_b"]
        )

        ff_pre = h1 @ self.params["W1"] + self.params["b1"]
        ff_act = np.maximum(0.0, ff_pre)  # ReLU
        ff_out = ff_act @ self.params["W2"] + self.params["b2"]

        res2 = h1 + ff_out
        h2, ln2_cache = _layernorm_forward(
            res2, self.params["ln2_g"], self.params["ln2_b"]
        )

        pooled = np.mean(h2, axis=1)  # (B, d_model)
        logits = pooled @ W_cls + b_cls

        cache = {
            "X": X,
            "x_emb": x_emb,
            "Q": Q,
            "K": K,
            "V": V,
            "Wq": Wq,
            "Wk": Wk,
            "Wv": Wv,
            "Wo": Wo,
            "W_cls": W_cls,
            "scale": scale,
            "attn_weights": attn_weights,
            "attn_out": attn_out,
            "ln1_cache": ln1_cache,
            "h1": h1,
            "ff_pre": ff_pre,
            "ff_act": ff_act,
            "ln2_cache": ln2_cache,
            "pooled": pooled,
            "adapter": adapter,
        }
        return logits, cache

    def loss_and_grads(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        logits, cache = self.forward(X)
        B, T = X.shape
        probs = _softmax(logits, axis=-1)
        eps = 1e-12
        loss = -np.mean(np.log(probs[np.arange(B), y] + eps))

        dlogits = probs.copy()
        dlogits[np.arange(B), y] -= 1.0
        dlogits /= B

        dW_cls = cache["pooled"].T @ dlogits
        db_cls = np.sum(dlogits, axis=0)
        dpooled = dlogits @ cache["W_cls"].T

        dh2 = np.repeat(dpooled[:, None, :], T, axis=1) / T
        dres2, dln2_g, dln2_b = _layernorm_backward(dh2, cache["ln2_cache"])

        dff_out = dres2
        dW2 = np.einsum("bti,btj->ij", cache["ff_act"], dff_out)
        db2 = np.sum(dff_out, axis=(0, 1))
        dff_act = dff_out @ self.params["W2"].T
        dff_pre = dff_act * (cache["ff_pre"] > 0.0)
        dW1 = np.einsum("bti,btj->ij", cache["h1"], dff_pre)
        db1 = np.sum(dff_pre, axis=(0, 1))

        dh1 = dres2 + (dff_pre @ self.params["W1"].T)
        dres1, dln1_g, dln1_b = _layernorm_backward(dh1, cache["ln1_cache"])

        dproj = dres1
        dWo = np.einsum("bti,btj->ij", cache["attn_out"], dproj)
        dattn_out = dproj @ cache["Wo"].T

        dattn_weights = np.matmul(dattn_out, cache["V"].transpose(0, 2, 1))
        dV = np.matmul(cache["attn_weights"].transpose(0, 2, 1), dattn_out)

        # Softmax backward
        aw = cache["attn_weights"]
        dot = np.sum(dattn_weights * aw, axis=-1, keepdims=True)
        dscores = aw * (dattn_weights - dot) * cache["scale"]

        dQ = np.matmul(dscores, cache["K"])
        dK = np.matmul(dscores.transpose(0, 2, 1), cache["Q"])

        x_emb = cache["x_emb"]
        dWq = np.einsum("bti,btj->ij", x_emb, dQ)
        dWk = np.einsum("bti,btj->ij", x_emb, dK)
        dWv = np.einsum("bti,btj->ij", x_emb, dV)

        dx_emb = (
            dres1
            + dQ @ cache["Wq"].T
            + dK @ cache["Wk"].T
            + dV @ cache["Wv"].T
        )

        if self.freeze_backbone and cache["adapter"] is not None:
            ad = cache["adapter"]
            grads = {
                "Aq": self.lora_scale * (dWq @ ad["Bq"].T),
                "Bq": self.lora_scale * (ad["Aq"].T @ dWq),
                "Av": self.lora_scale * (dWv @ ad["Bv"].T),
                "Bv": self.lora_scale * (ad["Av"].T @ dWv),
                "W_cls": dW_cls,
                "b_cls": db_cls,
            }
            return float(loss), grads

        dE = np.zeros_like(self.params["E"])
        np.add.at(dE, X, dx_emb)

        grads = {
            "E": dE,
            "Wq": dWq,
            "Wk": dWk,
            "Wv": dWv,
            "Wo": dWo,
            "ln1_g": dln1_g,
            "ln1_b": dln1_b,
            "W1": dW1,
            "b1": db1,
            "W2": dW2,
            "b2": db2,
            "ln2_g": dln2_g,
            "ln2_b": dln2_b,
            "W_cls": dW_cls,
            "b_cls": db_cls,
        }
        return float(loss), grads

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits, _ = self.forward(X)
        return np.argmax(logits, axis=-1)

    def evaluate_accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        preds = self.predict(X)
        return float(np.mean(preds == y))
