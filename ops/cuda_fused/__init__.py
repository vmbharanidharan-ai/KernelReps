"""Thin Python wrapper around the optional fused_op_cuda extension."""

from __future__ import annotations

import torch
import torch.nn as nn


def _load():
    try:
        import fused_op_cuda
    except ImportError as exc:
        raise ImportError(
            "fused_op_cuda is not built. From ops/cuda_fused run: pip install -e ."
        ) from exc
    return fused_op_cuda


def cuda_fused_forward(
    x: torch.Tensor,
    bias: torch.Tensor,
    p_drop: float,
    seed: int,
    training: bool = True,
) -> torch.Tensor:
    return _load().fused_forward(x, bias, float(p_drop), int(seed), bool(training))


class CudaFusedBiasGeluDropout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bias, p_drop, seed, training=True):
        ctx.p_drop = float(p_drop)
        ctx.seed = int(seed)
        ctx.training = bool(training)
        ctx.save_for_backward(x, bias)
        return cuda_fused_forward(x, bias, p_drop, seed, training=training)

    @staticmethod
    def backward(ctx, grad_output):
        x, bias = ctx.saved_tensors
        grad_x, grad_bias = _load().fused_backward(
            grad_output, x, bias, ctx.p_drop, ctx.seed, ctx.training
        )
        return grad_x, grad_bias, None, None, None


class CudaFusedBiasGELUDropout(nn.Module):
    def __init__(self, d_model: int, p_drop: float = 0.1):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.p_drop = p_drop

    def forward(self, x: torch.Tensor, seed: int | None = None) -> torch.Tensor:
        if seed is None:
            seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
        return CudaFusedBiasGeluDropout.apply(
            x, self.bias, self.p_drop, seed, self.training
        )
