#!/usr/bin/env python3
"""Three-way benchmark: baseline vs Triton vs raw CUDA (Phase 4)."""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.utils import benchmark_fn, make_transformer_tensors
from ops.baseline import bias_gelu_dropout_baseline
from ops.triton_fused import fused_forward


def _try_cuda_fused():
    try:
        from ops.cuda_fused import cuda_fused_forward
        import fused_op_cuda  # noqa: F401

        return cuda_fused_forward
    except ImportError:
        return None


def _bench_one(name, fn, x, bias, p_drop, seed, bytes_per_iter):
    stats = benchmark_fn(
        lambda: fn(),
        warmup=10,
        iters=100,
        bytes_per_iter=bytes_per_iter,
    )
    print(
        f"  {name:12s}  {stats['mean_ms']:7.3f} ± {stats['std_ms']:.3f} ms"
        f"   {stats['bandwidth_gbs']:6.1f} GB/s"
    )
    return stats


def main() -> int:
    if not torch.cuda.is_available():
        print("ERROR: CUDA required", file=sys.stderr)
        return 1

    cuda_fwd = _try_cuda_fused()
    sizes = [
        (8, 128, 512),
        (32, 512, 1024),  # Phase 1 size
    ]
    p_drop = 0.1
    seed = 123

    print(f"Device: {torch.cuda.get_device_name(0)}\n")
    results = []

    for batch, seq, d_model in sizes:
        x, bias = make_transformer_tensors(batch, seq, d_model)
        numel = x.numel()
        # Fused traffic estimate: read x, read bias (broadcast conceptually once
        # per element from cache), write out. Count 2 * activation + bias.
        bytes_fused = (
            numel * x.element_size()
            + bias.numel() * bias.element_size()
            + numel * x.element_size()
        )
        # Unfused estimate for baseline reporting
        bytes_unfused = 6 * numel * x.element_size() + bias.numel() * bias.element_size()

        print(f"=== shape=({batch}, {seq}, {d_model})  elems={numel:,} ===")
        s_base = _bench_one(
            "baseline",
            lambda: bias_gelu_dropout_baseline(x, bias, p_drop, training=True),
            x,
            bias,
            p_drop,
            seed,
            bytes_unfused,
        )
        s_tri = _bench_one(
            "triton",
            lambda: fused_forward(x, bias, p_drop, seed, training=True),
            x,
            bias,
            p_drop,
            seed,
            bytes_fused,
        )
        row = {
            "shape": (batch, seq, d_model),
            "baseline_ms": s_base["mean_ms"],
            "triton_ms": s_tri["mean_ms"],
            "speedup_triton": s_base["mean_ms"] / s_tri["mean_ms"],
        }
        if cuda_fwd is not None:
            s_cuda = _bench_one(
                "cuda",
                lambda: cuda_fwd(x, bias, p_drop, seed, training=True),
                x,
                bias,
                p_drop,
                seed,
                bytes_fused,
            )
            row["cuda_ms"] = s_cuda["mean_ms"]
            row["speedup_cuda"] = s_base["mean_ms"] / s_cuda["mean_ms"]
        else:
            print("  cuda         (not built — pip install -e ops/cuda_fused)")
        results.append(row)
        print()

    # Markdown snippet for reports/
    lines = [
        "# Benchmark report",
        "",
        f"Device: `{torch.cuda.get_device_name(0)}`",
        "",
        "| shape | baseline (ms) | Triton (ms) | CUDA (ms) | Triton speedup | CUDA speedup |",
        "|-------|---------------|-------------|-----------|----------------|--------------|",
    ]
    for r in results:
        cuda_ms = f"{r['cuda_ms']:.3f}" if "cuda_ms" in r else "—"
        sp_c = f"{r['speedup_cuda']:.2f}x" if "speedup_cuda" in r else "—"
        lines.append(
            f"| {r['shape']} | {r['baseline_ms']:.3f} | {r['triton_ms']:.3f} | {cuda_ms} "
            f"| {r['speedup_triton']:.2f}x | {sp_c} |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Baseline bandwidth uses a 3-read + 3-write activation traffic estimate.",
            "- Triton/CUDA bandwidth uses a 1-read + 1-write fused traffic estimate.",
            "- Expect Triton and raw CUDA to land close for an op this simple.",
            "",
        ]
    )
    os.makedirs("reports", exist_ok=True)
    path = os.path.join("reports", "benchmark_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
