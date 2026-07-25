"""Naive PyTorch reference: bias-add + GELU + dropout (3 kernel launches)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def bias_gelu_dropout_baseline(
    x: torch.Tensor,
    bias: torch.Tensor,
    p_drop: float,
    training: bool = True,
) -> torch.Tensor:
    """Apply bias add, tanh-approx GELU, then dropout as separate ops.

    Args:
        x: Input of shape (..., d_model).
        bias: Bias of shape (d_model,).
        p_drop: Dropout probability.
        training: If False, dropout is a no-op (identity).
    """
    y = x + bias
    y = F.gelu(y, approximate="tanh")
    y = F.dropout(y, p=p_drop, training=training)
    return y
