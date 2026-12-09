// Scaled residual add with a per-CTA setup step: y = (x + r) * gamma[channel], bf16 in/out, fp32 math.
//
// Setup (once per CTA, before its first chunk): copy gamma (one value per channel, hidden <= 4096) from global
// memory into a shared-memory table, then run `setup_iters` extra dependent FMAs on every table entry. The FMAs are
// t = fma(zero, t, t) with zero = 0.0f passed at runtime: the values do not change, but the compiler cannot remove
// the work. setup_iters = 0 is the plain kernel; larger values stand in for heavier real setup (decoding a
// compressed scale table, building a lookup table, initializing pipelines).
//
// Work: chunks of 256 threads x 8 values = 2048 elements, as in vector_add.cu.
//   normal:      grid = number of chunks: every CTA does the setup, then one chunk
//   persistent:  grid = SMs x CTAs/SM: every CTA does the setup once, then loops (chunk += gridDim.x)

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace {

constexpr int THREADS = 256, MAX_HIDDEN = 4096;

__global__ void __launch_bounds__(THREADS)
    setup_add_kernel(const uint4* __restrict__ x, const uint4* __restrict__ r, const __nv_bfloat16* __restrict__ gamma,
                     uint4* __restrict__ y, long long n_vec, long long n_chunks, int hidden, int setup_iters,
                     float zero) {
  __shared__ float table[MAX_HIDDEN];

  // ---- setup: once per CTA ----
  for (int c = threadIdx.x; c < hidden; c += THREADS) {
    float t = __bfloat162float(gamma[c]);
    for (int k = 0; k < setup_iters; ++k) t = fmaf(zero, t, t);  // t + 0 * t: same value, real instructions
    table[c] = t;
  }
  __syncthreads();

  // ---- work: one chunk (normal) or many (persistent) ----
  for (long long chunk = blockIdx.x; chunk < n_chunks; chunk += gridDim.x) {
    const long long i = chunk * THREADS + threadIdx.x;  // this thread's 16-byte vector (8 values)
    if (i < n_vec) {
      const uint4 xv = x[i], rv = r[i];
      const int c0 = int((i * 8) % hidden);  // channel of the first of the 8 values (hidden % 8 == 0)
      const auto* xh = reinterpret_cast<const __nv_bfloat162*>(&xv);
      const auto* rh = reinterpret_cast<const __nv_bfloat162*>(&rv);
      uint4 out;
      auto* oh = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 a = __bfloat1622float2(xh[k]), b = __bfloat1622float2(rh[k]);
        oh[k] = __floats2bfloat162_rn((a.x + b.x) * table[c0 + 2 * k], (a.y + b.y) * table[c0 + 2 * k + 1]);
      }
      y[i] = out;
    }
  }
}

}  // namespace

// grid <= 0: one CTA per chunk ("normal"). grid > 0: that many persistent CTAs.
torch::Tensor setup_add(torch::Tensor x, torch::Tensor r, torch::Tensor gamma, int64_t grid, int64_t setup_iters) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && r.scalar_type() == at::kBFloat16 &&
              gamma.scalar_type() == at::kBFloat16);
  TORCH_CHECK(x.dim() == 2 && x.sizes() == r.sizes() && gamma.dim() == 1 && gamma.size(0) == x.size(1));
  TORCH_CHECK(x.is_contiguous() && r.is_contiguous() && gamma.is_contiguous());
  const int hidden = int(x.size(1));
  TORCH_CHECK(hidden % 8 == 0 && hidden <= MAX_HIDDEN, "hidden must be a multiple of 8 and at most 4096");
  const c10::cuda::CUDAGuard guard(x.device());
  auto y = torch::empty_like(x);
  const long long n_vec = x.numel() / 8, n_chunks = (n_vec + THREADS - 1) / THREADS;
  if (n_chunks == 0) return y;
  const long long blocks = grid > 0 ? std::min<long long>(grid, n_chunks) : n_chunks;
  setup_add_kernel<<<unsigned(blocks), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(x.data_ptr()), reinterpret_cast<const uint4*>(r.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(gamma.data_ptr()), reinterpret_cast<uint4*>(y.data_ptr()), n_vec,
      n_chunks, hidden, int(setup_iters), 0.0f);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

int64_t ctas_per_sm() {
  int n = 0;
  TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, setup_add_kernel, THREADS, 0) == cudaSuccess);
  return n;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("setup_add", &setup_add, py::arg("x"), py::arg("r"), py::arg("gamma"), py::arg("grid"),
        py::arg("setup_iters") = 0);
  m.def("ctas_per_sm", &ctas_per_sm, "CTAs of setup_add_kernel that fit on one SM (occupancy calculator)");
}
