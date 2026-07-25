"""Correctness tests: allclose + gradcheck against the PyTorch baseline."""

from __future__ import annotations

import pytest
import torch

from ops.baseline import bias_gelu_dropout_baseline
from ops.triton_fused import FusedBiasGELUDropout, FusedBiasGeluDropout, fused_forward


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")


@pytest.fixture
def device():
    _require_cuda()
    return torch.device("cuda")


def test_forward_matches_baseline_no_dropout(device):
    torch.manual_seed(0)
    x = torch.randn(4, 32, 64, device=device)
    bias = torch.randn(64, device=device)
    ref = bias_gelu_dropout_baseline(x, bias, p_drop=0.0, training=True)
    out = fused_forward(x, bias, p_drop=0.0, seed=0, training=True)
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4), (
        f"max abs diff={(out - ref).abs().max().item()}"
    )


def test_dropout_zero_fraction(device):
    """Empirical fraction of exact zeros should be near p_drop on a large tensor."""
    p_drop = 0.3
    # Shift away from zero so GELU outputs are rarely ~0 without dropout.
    x = torch.randn(32, 512, 256, device=device) + 2.0
    bias = torch.zeros(256, device=device)
    out = fused_forward(x, bias, p_drop=p_drop, seed=123, training=True)
    frac_zero = (out == 0).float().mean().item()
    assert abs(frac_zero - p_drop) < 0.02, f"zero fraction {frac_zero} vs p={p_drop}"


def test_dropout_reproducible(device):
    x = torch.randn(8, 16, 32, device=device)
    bias = torch.randn(32, device=device)
    a = fused_forward(x, bias, p_drop=0.5, seed=42, training=True)
    b = fused_forward(x, bias, p_drop=0.5, seed=42, training=True)
    assert torch.equal(a, b)


def test_backward_matches_baseline_no_dropout(device):
    torch.manual_seed(1)
    x = torch.randn(2, 8, 16, device=device, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(16, device=device, dtype=torch.float32, requires_grad=True)

    out_f = FusedBiasGeluDropout.apply(x, bias, 0.0, 0, True)
    out_f.sum().backward()

    x_ref = x.detach().clone().requires_grad_(True)
    b_ref = bias.detach().clone().requires_grad_(True)
    out_r = bias_gelu_dropout_baseline(x_ref, b_ref, p_drop=0.0, training=True)
    out_r.sum().backward()

    assert torch.allclose(x.grad, x_ref.grad, atol=1e-3, rtol=1e-3), (
        f"grad_x max diff={(x.grad - x_ref.grad).abs().max().item()}"
    )
    assert torch.allclose(bias.grad, b_ref.grad, atol=1e-3, rtol=1e-3), (
        f"grad_bias max diff={(bias.grad - b_ref.grad).abs().max().item()}"
    )


def test_numerical_gradcheck_no_dropout(device):
    """Central-difference check on a handful of x entries (dropout off)."""
    torch.manual_seed(2)
    x = torch.randn(2, 4, 8, device=device, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(8, device=device, dtype=torch.float32, requires_grad=True)
    eps = 1e-3

    out = FusedBiasGeluDropout.apply(x, bias, 0.0, 0, True)
    out.sum().backward()
    analytic = x.grad.detach().clone().view(-1)

    x_nd = x.detach().clone()
    numerical = torch.zeros(16, device=device)
    flat = x_nd.view(-1)
    for i in range(16):
        flat[i] += eps
        yp = FusedBiasGeluDropout.apply(x_nd, bias.detach(), 0.0, 0, True).sum()
        flat[i] -= 2 * eps
        ym = FusedBiasGeluDropout.apply(x_nd, bias.detach(), 0.0, 0, True).sum()
        flat[i] += eps
        numerical[i] = (yp - ym) / (2 * eps)

    assert torch.allclose(analytic[:16], numerical, atol=5e-2, rtol=5e-2)


def test_module_drop_in(device):
    mod = FusedBiasGELUDropout(d_model=32, p_drop=0.0).to(device)
    x = torch.randn(2, 4, 32, device=device, requires_grad=True)
    y = mod(x, seed=0)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None
    assert mod.bias.grad is not None


def test_cuda_extension_forward_optional(device):
    try:
        import fused_op_cuda  # noqa: F401
        from ops.cuda_fused import cuda_fused_forward
    except ImportError:
        pytest.skip("fused_op_cuda not built")

    torch.manual_seed(0)
    x = torch.randn(4, 32, 64, device=device)
    bias = torch.randn(64, device=device)
    ref = bias_gelu_dropout_baseline(x, bias, p_drop=0.0, training=True)
    out = cuda_fused_forward(x, bias, p_drop=0.0, seed=0, training=True)
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4)


def test_cuda_extension_backward_optional(device):
    try:
        import fused_op_cuda  # noqa: F401
        from ops.cuda_fused import CudaFusedBiasGeluDropout
    except ImportError:
        pytest.skip("fused_op_cuda not built")

    torch.manual_seed(3)
    x = torch.randn(2, 8, 16, device=device, requires_grad=True)
    bias = torch.randn(16, device=device, requires_grad=True)

    CudaFusedBiasGeluDropout.apply(x, bias, 0.0, 0, True).sum().backward()

    x_ref = x.detach().clone().requires_grad_(True)
    b_ref = bias.detach().clone().requires_grad_(True)
    bias_gelu_dropout_baseline(x_ref, b_ref, 0.0, training=True).sum().backward()

    assert torch.allclose(x.grad, x_ref.grad, atol=1e-3, rtol=1e-3)
    assert torch.allclose(bias.grad, b_ref.grad, atol=1e-3, rtol=1e-3)
