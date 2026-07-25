#!/usr/bin/env python3
"""Phase 0: verify CUDA GPU + Triton are available before writing kernels."""

from __future__ import annotations

import sys


def main() -> int:
    try:
        import torch
    except ImportError as exc:
        print("ERROR: torch is not installed. Run: pip install -e .", file=sys.stderr)
        print(f"  ({exc})", file=sys.stderr)
        return 1

    print(f"PyTorch version : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print(
            "\nERROR: No CUDA GPU available.\n"
            "KernelReps requires a real NVIDIA GPU with CUDA — CPU-only Torch is not enough.\n"
            "Rent / attach a CUDA box, then re-run: python bench/check_env.py",
            file=sys.stderr,
        )
        return 1

    props = torch.cuda.get_device_properties(0)
    major, minor = props.major, props.minor
    print(f"GPU name        : {torch.cuda.get_device_name(0)}")
    print(f"Compute capability: {major}.{minor}")
    print(f"GPU memory      : {props.total_memory / (1024**3):.2f} GiB")
    print(f"CUDA version    : {torch.version.cuda}")

    try:
        import triton

        print(f"Triton version  : {triton.__version__}")
    except ImportError as exc:
        print(
            "\nERROR: triton is not installed. Run: pip install -e .",
            file=sys.stderr,
        )
        print(f"  ({exc})", file=sys.stderr)
        return 1

    print("\nEnvironment OK — ready for Phase 1.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
