"""Build the optional raw CUDA fused op extension (Phase 4).

From this directory:
    pip install -e .

Or from the repo root:
    pip install -e ops/cuda_fused
"""

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="fused_op_cuda",
    version="0.1.0",
    ext_modules=[
        CUDAExtension(
            name="fused_op_cuda",
            sources=["fused_op.cpp", "fused_op_kernel.cu"],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "--use_fast_math"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
