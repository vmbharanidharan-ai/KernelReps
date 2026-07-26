# KernelReps

Custom GPU kernels for a common transformer activation pattern: **fused bias-add + GELU + dropout**.

Implemented two ways — [Triton](https://github.com/triton-lang/triton) and raw CUDA (`torch.utils.cpp_extension`) — with a full backward pass, PyTorch autograd integration, correctness tests, and benchmarks against naive eager PyTorch.

## Motivation

In eager PyTorch, bias-add, GELU, and dropout each launch a separate CUDA kernel. Each step is memory-bandwidth bound: the activation tensor is written to GPU memory, then read back for the next op. Fusing them into one kernel reduces that to a single read and write per element. The win comes from less HBM traffic, not more FLOPs.

## What's included

- **Baseline** — reference implementation using separate `add` / `gelu` / `dropout` ops
- **Triton fused kernel** — forward + backward, exposed as `torch.autograd.Function` and an `nn.Module`
- **Raw CUDA extension** — same fused op in C++/CUDA for a side-by-side comparison
- **Profiling & benchmarks** — `torch.profiler` on the baseline, wall-clock timing, and bandwidth estimates
- **Tests** — numerical parity with PyTorch (dropout off) and gradient checks

## Requirements

- NVIDIA GPU with CUDA
- Python ≥ 3.10
- PyTorch, Triton, pytest

```bash
pip install -e .
python bench/check_env.py
```

Optional CUDA extension:

```bash
pip install -e ops/cuda_fused
```

## Usage

```python
from ops.triton_fused import FusedBiasGELUDropout

layer = FusedBiasGELUDropout(d_model=1024, p_drop=0.1).cuda()
y = layer(x)  # x: (batch, seq, d_model)
```

## Benchmarks & profiling

```bash
python bench/profile_baseline.py   # profiler trace → reports/baseline_trace.json
pytest -q                          # correctness
python bench/compare_all.py        # baseline vs Triton vs CUDA → reports/benchmark_report.md
```

Representative tensor size: `(batch=32, seq=512, d_model=1024)` (~16M elements).

| Implementation | Latency (ms) | Notes |
|----------------|-------------:|-------|
| PyTorch baseline | _TBD_ | 3 kernel launches |
| Triton fused | _TBD_ | |
| CUDA fused | _TBD_ | |

Numbers are filled in after running on a CUDA machine. See [`reports/benchmark_report.md`](reports/benchmark_report.md).

## Design choices

**Mask regeneration in backward.** The autograd Function saves `(x, bias)` only. The dropout mask is recomputed from the same seed in backward instead of storing it, trading a bit of compute for lower activation memory.

**Triton vs CUDA.** For an elementwise fusion this size, both should perform similarly. Triton is faster to iterate on; raw CUDA gives full control when you need it.

## Project layout

```
bench/          # env check, timing harness, profiler, comparison script
ops/
  baseline.py       # naive PyTorch reference
  triton_fused.py   # Triton kernels + autograd
  cuda_fused/       # CUDA/C++ extension
tests/          # correctness and gradient tests
reports/        # profiler traces and benchmark tables
```
