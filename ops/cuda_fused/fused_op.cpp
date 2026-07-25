#include <torch/extension.h>
#include <vector>

// Declarations from fused_op_kernel.cu
void fused_bias_gelu_dropout_forward_cuda(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor out,
    float p_drop,
    int64_t seed,
    bool training);

void fused_bias_gelu_dropout_backward_cuda(
    torch::Tensor grad_out,
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor grad_x,
    torch::Tensor grad_bias,
    float p_drop,
    int64_t seed,
    bool training);

torch::Tensor fused_forward(
    torch::Tensor x,
    torch::Tensor bias,
    double p_drop,
    int64_t seed,
    bool training) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
  TORCH_CHECK(x.scalar_type() == torch::kFloat, "x must be float32");
  TORCH_CHECK(bias.scalar_type() == torch::kFloat, "bias must be float32");
  TORCH_CHECK(x.size(-1) == bias.numel(), "bias must match last dim of x");

  auto x_c = x.contiguous();
  auto bias_c = bias.contiguous();
  auto out = torch::empty_like(x_c);
  fused_bias_gelu_dropout_forward_cuda(
      x_c, bias_c, out, static_cast<float>(p_drop), seed, training);
  return out.view(x.sizes());
}

std::vector<torch::Tensor> fused_backward(
    torch::Tensor grad_out,
    torch::Tensor x,
    torch::Tensor bias,
    double p_drop,
    int64_t seed,
    bool training) {
  TORCH_CHECK(grad_out.is_cuda() && x.is_cuda() && bias.is_cuda(),
              "all tensors must be CUDA");
  auto go = grad_out.contiguous();
  auto x_c = x.contiguous();
  auto bias_c = bias.contiguous();
  auto grad_x = torch::empty_like(x_c);
  auto grad_bias = torch::zeros_like(bias_c);
  fused_bias_gelu_dropout_backward_cuda(
      go, x_c, bias_c, grad_x, grad_bias,
      static_cast<float>(p_drop), seed, training);
  return {grad_x.view(x.sizes()), grad_bias};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_forward", &fused_forward, "Fused bias-GELU-dropout forward (CUDA)");
  m.def("fused_backward", &fused_backward, "Fused bias-GELU-dropout backward (CUDA)");
}
