"""Ordinal regression head and metrics.

Generations are ordered, so predicting gen 2 for a gen 1 Pokémon is a smaller mistake
than predicting gen 9. CORN (Shi et al., 2021, arXiv:2111.08851) models K classes as
K-1 conditional binary tasks P(y > k | y > k-1) and guarantees rank consistency.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, mean_absolute_error


def corn_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """logits: (N, K-1), y: (N,) with 0-indexed classes."""
    num_tasks = logits.shape[1]
    losses = []
    for k in range(num_tasks):
        # Task k only sees samples that already passed threshold k-1.
        mask = y > k - 1
        if mask.sum() == 0:
            continue
        target = (y[mask] > k).float()
        losses.append(F.binary_cross_entropy_with_logits(logits[mask, k], target, reduction="sum"))
    return torch.stack(losses).sum() / y.numel()


def corn_predict(logits: torch.Tensor) -> torch.Tensor:
    """Rank = number of thresholds passed, using cumulative conditional probabilities."""
    cum = torch.cumprod(torch.sigmoid(logits), dim=1)
    return (cum > 0.5).sum(dim=1)


def ordinal_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Accuracy alone hides how far off a prediction is; report distance-aware metrics too."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "within_1": float(np.mean(np.abs(y_true - y_pred) <= 1)),
        "mae": mean_absolute_error(y_true, y_pred),
        "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
    }
