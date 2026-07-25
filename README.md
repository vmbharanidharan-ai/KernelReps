# KernelReps

A small, honest way to upgrade "I've run PyTorch on a GPU" to "I've written and benchmarked a custom GPU kernel."

This repo implements one real fusion opportunity from transformer training — **bias-add + GELU + dropout** — as a single fused Triton kernel with a working backward pass, benchmarks it against naive PyTorch, and reimplements the same op in raw CUDA C++ via `torch.utils.cpp_extension`.

## Why this op

Bias-add → GELU → dropout is memory-bandwidth bound, not compute bound. In PyTorch eager mode each step is a separate kernel launch: write the full tensor, read it back, write again. Three round-trips for what is conceptually one per-element operation. Fusing them means one read, one write — the speedup comes from reduced memory traffic, not more FLOPs.

## Status

| Phase | Description | Status |
|-------|-------------|--------|
| 0 | Environment setup | done |
| 1 | Baseline + profiling | done (run on GPU to fill numbers) |
| 2 | Fused Triton forward | done |
| 3 | Backward + autograd | done |
| 4 | Raw CUDA extension | done (build on GPU box) |
| 5 | RareTwin-Lite integration | deferred (no RareTwin-Lite repo present) |

## Setup (CUDA GPU required)

```bash
pip install -e .
python bench/check_env.py
```

Optional raw CUDA extension:

```bash
pip install -e ops/cuda_fused
```

## Run

```bash
# Phase 1 — prove the 3-kernel bottleneck
python bench/profile_baseline.py

# Correctness (Triton; CUDA tests skip if extension not built)
pytest -q

# Phase 2–4 — three-way wall-clock numbers → reports/benchmark_report.md
python bench/compare_all.py
```

## Design notes

### Memory-bandwidth reasoning

Each of bias-add, GELU, and dropout is elementwise and cheap in FLOPs relative to moving `N` floats to and from HBM. Unfused eager PyTorch pays roughly six activation trips (3 reads + 3 writes). The fused kernels keep the intermediate `x+bias` and GELU values in registers / on-chip and write the final result once. Measured speedup should track how close the unfused path was to the DRAM roofline — not how many more math ops we issue.

### Backward: regenerate the dropout mask

`FusedBiasGeluDropout` saves `(x, bias)` only — not the dropout mask and not the pre-dropout activations. Backward re-derives GELU′ and re-draws the mask from the same `(seed, element_offset)` pair used in forward. Tradeoff: less activation memory, more backward compute (RNG + GELU′). For a bandwidth-bound elementwise op this is usually the right call; worth stating explicitly in interviews.

### Triton vs raw CUDA

For an op this simple, Triton and raw CUDA should land close in speed. Phase 4 is not about winning a race — it is about having written both routes people mean by "drop into CUDA," and being able to explain the tradeoffs (Triton: faster to write, autotunable, less control; raw CUDA: full control, more boilerplate, needed when Triton's abstractions do not fit).

## Before / after numbers

Fill these in after running on your GPU box:

| shape | baseline (ms) | Triton (ms) | CUDA (ms) | notes |
|-------|---------------|-------------|-----------|-------|
| (32, 512, 1024) | _TBD_ | _TBD_ | _TBD_ | Phase 1 size |

Profiler evidence (`python bench/profile_baseline.py`) should show separate CUDA ops for add / gelu / dropout. Trace: `reports/baseline_trace.json` (chrome://tracing).

Auto-generated table after `python bench/compare_all.py`: `reports/benchmark_report.md`.

## Phase 5 (optional) — RareTwin-Lite

When that repo exists: replace the FFN GELU path with `FusedBiasGELUDropout` from this package, re-run the debug training config before/after, and log end-to-end step time here. Training loss curves should match; any step-time win is the real number that matters beyond the microbenchmark.

## What this doesn't prove

This is one small, well-understood fusion pattern — not evidence of expert-level CUDA work, not a general kernel compiler, and not a claim that every transformer op wants a hand-written kernel. The point is a defensible story: profiled a real bandwidth-bound pattern, fused it, verified gradients, and measured the result.

## Layout

```
bench/
  check_env.py           # CUDA / Triton sanity check
  utils.py               # timing harness
  profile_baseline.py    # Phase 1 profiler
  compare_all.py         # baseline vs Triton vs CUDA
ops/
  baseline.py            # naive PyTorch reference
  triton_fused.py        # Triton fwd/bwd + autograd.Function + nn.Module
  cuda_fused/            # raw CUDA extension (Phase 4)
tests/
  test_correctness.py
reports/
  benchmark_report.md
```
