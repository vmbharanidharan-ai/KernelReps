# Benchmark report

Numbers are written automatically by `python bench/compare_all.py` on a CUDA box.

Until then, this file is a placeholder.

## Phase 1 — Baseline (before)

Run `python bench/profile_baseline.py` and paste:

- Top CUDA ops (expect separate add / gelu / dropout)
- Mean latency (ms)
- Estimated bandwidth (GB/s)
- Link/path to `reports/baseline_trace.json`

## Memory-bandwidth reasoning

Unfused eager mode pays multiple HBM round-trips for one conceptual elementwise pipeline. Fusion collapses that to a single read/write of the activation — the win is traffic, not FLOPs.

## What this doesn't prove

One fused elementwise op ≠ production CUDA expertise. See README.
