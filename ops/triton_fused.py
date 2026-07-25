"""Fused bias-add + GELU + dropout in Triton (forward + backward + autograd)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import triton
import triton.language as tl

# GELU tanh-approx constants (match F.gelu(approximate="tanh"))
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_GELU_COEF = 0.044715


@triton.jit
def fused_bias_gelu_dropout_fwd_kernel(
    x_ptr,
    bias_ptr,
    out_ptr,
    n_elements,
    d_model,
    p_drop,
    seed,
    training: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Per-element: y = dropout(gelu_tanh(x + bias))."""
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    # bias broadcasts over the last dimension
    bias = tl.load(bias_ptr + (offsets % d_model), mask=mask, other=0.0)
    h = x + bias

    # GELU tanh approximation: 0.5 * h * (1 + tanh(sqrt(2/pi) * (h + 0.044715 * h^3)))
    h3 = h * h * h
    inner = 0.7978845608028654 * (h + 0.044715 * h3)  # sqrt(2/pi)
    t = tl.math.tanh(inner)
    gelu = 0.5 * h * (1.0 + t)

    if training:
        # Reproducible per-element RNG; keep if u >= p_drop, scale by 1/(1-p)
        rand = tl.rand(seed, offsets)
        keep = rand >= p_drop
        scale = 1.0 / (1.0 - p_drop)
        out = tl.where(keep, gelu * scale, 0.0)
    else:
        out = gelu

    tl.store(out_ptr + offsets, out, mask=mask)


@triton.jit
def fused_bias_gelu_dropout_bwd_kernel(
    grad_out_ptr,
    x_ptr,
    bias_ptr,
    grad_x_ptr,
    grad_bias_partial_ptr,
    n_elements,
    d_model,
    p_drop,
    seed,
    training: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Recompute gelu' and dropout mask; write grad_x and per-block bias partials.

    Bias reduction: each program writes a (BLOCK_SIZE,)-strided contribution
    into a scratch buffer of shape (n_blocks, d_model) which the host sums.
    Simpler approach used here: accumulate grad_bias with atomic_add on the
    last-dim index (correct, fine for this op size).
    """
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    grad_out = tl.load(grad_out_ptr + offsets, mask=mask, other=0.0)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    bias_idx = offsets % d_model
    bias = tl.load(bias_ptr + bias_idx, mask=mask, other=0.0)
    h = x + bias

    # d(gelu)/dh for tanh approx
    h2 = h * h
    h3 = h2 * h
    inner = 0.7978845608028654 * (h + 0.044715 * h3)
    t = tl.math.tanh(inner)
    # sech^2(inner) = 1 - tanh^2(inner)
    sech2 = 1.0 - t * t
    d_inner = 0.7978845608028654 * (1.0 + 3.0 * 0.044715 * h2)
    dgelu = 0.5 * (1.0 + t) + 0.5 * h * sech2 * d_inner

    if training:
        rand = tl.rand(seed, offsets)
        keep = rand >= p_drop
        scale = 1.0 / (1.0 - p_drop)
        dout = tl.where(keep, grad_out * scale, 0.0)
    else:
        dout = grad_out

    grad_h = dout * dgelu
    tl.store(grad_x_ptr + offsets, grad_h, mask=mask)

    # Atomic accumulate into grad_bias[d_model]
    # Triton atomic_add on float32
    tl.atomic_add(grad_bias_partial_ptr + bias_idx, grad_h, mask=mask)


def fused_forward(
    x: torch.Tensor,
    bias: torch.Tensor,
    p_drop: float,
    seed: int,
    training: bool = True,
) -> torch.Tensor:
    """Launch the fused forward kernel. ``x`` is treated as a flat (... * d) view."""
    assert x.is_cuda and bias.is_cuda
    assert x.shape[-1] == bias.numel()
    assert bias.is_contiguous()
    x_contig = x.contiguous()
    out = torch.empty_like(x_contig)
    n_elements = x_contig.numel()
    d_model = bias.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    fused_bias_gelu_dropout_fwd_kernel[grid](
        x_contig,
        bias,
        out,
        n_elements,
        d_model,
        float(p_drop),
        int(seed),
        training=training,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return out.view_as(x)


def fused_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    bias: torch.Tensor,
    p_drop: float,
    seed: int,
    training: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (grad_x, grad_bias)."""
    assert grad_output.is_cuda and x.is_cuda and bias.is_cuda
    grad_out = grad_output.contiguous()
    x_contig = x.contiguous()
    grad_x = torch.empty_like(x_contig)
    grad_bias = torch.zeros_like(bias)
    n_elements = x_contig.numel()
    d_model = bias.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    fused_bias_gelu_dropout_bwd_kernel[grid](
        grad_out,
        x_contig,
        bias,
        grad_x,
        grad_bias,
        n_elements,
        d_model,
        float(p_drop),
        int(seed),
        training=training,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return grad_x.view_as(x), grad_bias


class FusedBiasGeluDropout(torch.autograd.Function):
    """Autograd wrapper. Regenerates the dropout mask from ``seed`` in backward
    instead of saving the mask tensor — saves activation memory at the cost of
    recomputing RNG + GELU' in the backward kernel.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        bias: torch.Tensor,
        p_drop: float,
        seed: int,
        training: bool = True,
    ) -> torch.Tensor:
        ctx.p_drop = float(p_drop)
        ctx.seed = int(seed)
        ctx.training = bool(training)
        # Save inputs needed to recompute gelu' and the mask; not the activations.
        ctx.save_for_backward(x, bias)
        return fused_forward(x, bias, p_drop, seed, training=training)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, bias = ctx.saved_tensors
        grad_x, grad_bias = fused_backward(
            grad_output,
            x,
            bias,
            ctx.p_drop,
            ctx.seed,
            training=ctx.training,
        )
        # No grads for p_drop, seed, training
        return grad_x, grad_bias, None, None, None


class FusedBiasGELUDropout(nn.Module):
    """Drop-in module: fused bias + GELU(tanh) + dropout."""

    def __init__(self, d_model: int, p_drop: float = 0.1):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.p_drop = p_drop

    def forward(self, x: torch.Tensor, seed: int | None = None) -> torch.Tensor:
        if seed is None:
            seed = int(torch.randint(0, 2**31 - 1, (1,), device="cpu").item())
        return FusedBiasGeluDropout.apply(
            x, self.bias, self.p_drop, seed, self.training
        )


# Keep unused constants referenced for documentation / parity with math notes.
_ = (_SQRT_2_OVER_PI, _GELU_COEF)
