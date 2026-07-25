#!/usr/bin/env python3
"""Phase 1: profile naive bias-add + GELU + dropout with torch.profiler."""

from __future__ import annotations

import os
import sys

import torch

# Allow running as `python bench/profile_baseline.py` from repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.utils import benchmark_fn, make_transformer_tensors
from ops.baseline import bias_gelu_dropout_baseline


def main() -> int:
    if not torch.cuda.is_available():
        print(
            "ERROR: No CUDA GPU available. Run bench/check_env.py on a CUDA box.",
            file=sys.stderr,
        )
        return 1

    batch, seq, d_model = 32, 512, 1024
    x, bias = make_transformer_tensors(batch, seq, d_model)
    p_drop = 0.1
    numel = x.numel()
    # Unfused: ~3 reads + 3 writes of the activation tensor (+ bias read once).
    # Report the fused-equivalent traffic (1 read x + 1 read bias + 1 write out)
    # alongside wall time so README "before" numbers are comparable to fused.
    elem_bytes = x.element_size()
    fused_equiv_bytes = numel * elem_bytes + bias.numel() * elem_bytes + numel * elem_bytes
    unfused_est_bytes = 3 * numel * elem_bytes + 3 * numel * elem_bytes + bias.numel() * elem_bytes

    print(f"Tensor shape : x={tuple(x.shape)}, bias={tuple(bias.shape)}")
    print(f"Elements     : {numel:,} (~{numel * elem_bytes / 1e6:.1f} MB activations)")
    print(f"Device       : {torch.cuda.get_device_name(0)}")
    print()

    def run():
        return bias_gelu_dropout_baseline(x, bias, p_drop, training=True)

    # --- Wall-clock benchmark ---
    stats = benchmark_fn(run, warmup=10, iters=100, bytes_per_iter=unfused_est_bytes)
    print("=== Wall-clock (baseline, unfused traffic estimate) ===")
    print(f"  mean latency : {stats['mean_ms']:.3f} ± {stats['std_ms']:.3f} ms")
    print(f"  est. bandwidth: {stats['bandwidth_gbs']:.1f} GB/s  (3R+3W activation traffic)")
    fused_bw = fused_equiv_bytes / (stats["mean_ms"] * 1e-3) / 1e9
    print(f"  (if counted as 1R+1W fused-equiv: {fused_bw:.1f} GB/s effective)")
    print()

    # --- torch.profiler ---
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as prof:
        for _ in range(20):
            run()
        torch.cuda.synchronize()

    print("=== Top 10 ops by CUDA time ===")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))

    os.makedirs("reports", exist_ok=True)
    trace_path = os.path.join("reports", "baseline_trace.json")
    prof.export_chrome_trace(trace_path)
    print(f"\nProfiler trace saved to {trace_path}")
    print("Open in chrome://tracing or the PyTorch profiler viewer.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
