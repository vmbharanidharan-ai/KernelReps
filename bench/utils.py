"""Timing harness: warmup, CUDA sync, latency + bandwidth stats."""

from __future__ import annotations

import time
from typing import Any, Callable

import torch


def _tensor_nbytes(*tensors: torch.Tensor) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)


def benchmark_fn(
    fn: Callable[..., Any],
    *args: Any,
    warmup: int = 10,
    iters: int = 100,
    bytes_per_iter: int | None = None,
) -> dict[str, float]:
    """Benchmark a CUDA-bound callable.

    Returns mean/std latency in milliseconds and achieved memory bandwidth
    in GB/s. Bandwidth uses ``bytes_per_iter`` if provided; otherwise it
    estimates traffic as sum of CUDA tensor nbytes in ``args`` plus the
    returned tensor (one read of inputs + one write of output — a lower
    bound useful for comparing fused vs unfused).
    """
    if not torch.cuda.is_available():
        raise RuntimeError("benchmark_fn requires a CUDA device")

    # Warmup
    for _ in range(warmup):
        out = fn(*args)
    torch.cuda.synchronize()

    # Infer bytes if not supplied (after warmup so out exists)
    if bytes_per_iter is None:
        arg_bytes = _tensor_nbytes(*(a for a in args if isinstance(a, torch.Tensor)))
        out_bytes = out.numel() * out.element_size() if isinstance(out, torch.Tensor) else 0
        bytes_per_iter = arg_bytes + out_bytes

    times_ms: list[float] = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn(*args)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1e3)

    times = torch.tensor(times_ms, dtype=torch.float64)
    mean_ms = float(times.mean())
    std_ms = float(times.std(unbiased=False))
    # GB/s = bytes / (seconds * 1e9); seconds = mean_ms * 1e-3
    bandwidth_gbs = float(bytes_per_iter) / (mean_ms * 1e-3) / 1e9 if mean_ms > 0 else 0.0

    return {
        "mean_ms": mean_ms,
        "std_ms": std_ms,
        "bandwidth_gbs": bandwidth_gbs,
        "bytes_per_iter": float(bytes_per_iter),
    }


def make_transformer_tensors(
    batch: int = 32,
    seq: int = 512,
    d_model: int = 1024,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate a realistic FFN-activation-sized (x, bias) pair."""
    x = torch.randn(batch, seq, d_model, device=device, dtype=dtype)
    bias = torch.randn(d_model, device=device, dtype=dtype)
    return x, bias
