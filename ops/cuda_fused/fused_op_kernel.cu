#include <cuda.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cmath>
#include <cstdint>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace {

constexpr float kSqrt2OverPi = 0.7978845608028654f;
constexpr float kGeluCoef = 0.044715f;

__device__ __forceinline__ float gelu_tanh(float h) {
  float h3 = h * h * h;
  float inner = kSqrt2OverPi * (h + kGeluCoef * h3);
  return 0.5f * h * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float gelu_tanh_grad(float h) {
  float h2 = h * h;
  float h3 = h2 * h;
  float inner = kSqrt2OverPi * (h + kGeluCoef * h3);
  float t = tanhf(inner);
  float sech2 = 1.0f - t * t;
  float d_inner = kSqrt2OverPi * (1.0f + 3.0f * kGeluCoef * h2);
  return 0.5f * (1.0f + t) + 0.5f * h * sech2 * d_inner;
}

__global__ void fused_fwd_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t n_elements,
    int64_t d_model,
    float p_drop,
    uint64_t seed,
    bool training) {
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_elements) return;

  float h = x[idx] + bias[idx % d_model];
  float g = gelu_tanh(h);

  if (training && p_drop > 0.0f) {
    curandStatePhilox4_32_10_t state;
    // One Philox state per element; subsequence = idx for reproducibility.
    curand_init(seed, static_cast<uint64_t>(idx), 0, &state);
    float u = curand_uniform(&state);
    if (u < p_drop) {
      out[idx] = 0.0f;
    } else {
      out[idx] = g / (1.0f - p_drop);
    }
  } else {
    out[idx] = g;
  }
}

__global__ void fused_bwd_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ grad_x,
    float* __restrict__ grad_bias,
    int64_t n_elements,
    int64_t d_model,
    float p_drop,
    uint64_t seed,
    bool training) {
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_elements) return;

  int64_t bidx = idx % d_model;
  float h = x[idx] + bias[bidx];
  float dgelu = gelu_tanh_grad(h);

  float dout = grad_out[idx];
  if (training && p_drop > 0.0f) {
    curandStatePhilox4_32_10_t state;
    curand_init(seed, static_cast<uint64_t>(idx), 0, &state);
    float u = curand_uniform(&state);
    if (u < p_drop) {
      dout = 0.0f;
    } else {
      dout = dout / (1.0f - p_drop);
    }
  }

  float grad_h = dout * dgelu;
  grad_x[idx] = grad_h;
  atomicAdd(grad_bias + bidx, grad_h);
}

}  // namespace

void fused_bias_gelu_dropout_forward_cuda(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor out,
    float p_drop,
    int64_t seed,
    bool training) {
  const int64_t n = x.numel();
  const int64_t d = bias.numel();
  const int threads = 256;
  const int blocks = static_cast<int>((n + threads - 1) / threads);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  fused_fwd_kernel<<<blocks, threads, 0, stream>>>(
      x.data_ptr<float>(),
      bias.data_ptr<float>(),
      out.data_ptr<float>(),
      n,
      d,
      p_drop,
      static_cast<uint64_t>(seed),
      training);
}

void fused_bias_gelu_dropout_backward_cuda(
    torch::Tensor grad_out,
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor grad_x,
    torch::Tensor grad_bias,
    float p_drop,
    int64_t seed,
    bool training) {
  const int64_t n = x.numel();
  const int64_t d = bias.numel();
  const int threads = 256;
  const int blocks = static_cast<int>((n + threads - 1) / threads);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  fused_bwd_kernel<<<blocks, threads, 0, stream>>>(
      grad_out.data_ptr<float>(),
      x.data_ptr<float>(),
      bias.data_ptr<float>(),
      grad_x.data_ptr<float>(),
      grad_bias.data_ptr<float>(),
      n,
      d,
      p_drop,
      static_cast<uint64_t>(seed),
      training);
}
