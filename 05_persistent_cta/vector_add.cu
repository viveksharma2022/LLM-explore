// Vector add c = a + b in bf16 (in an LLM: the residual add, hidden_states + attention_or_mlp_output).
// One kernel, three ways to hand out work. The array is cut into chunks of 256 threads x 8 values = 2048 elements.
//
//   per-chunk:           grid = number of chunks          one CTA per chunk; the hardware starts the next CTA
//                                                         whenever one finishes
//   persistent static:   grid = SMs x CTAs that fit/SM    CTA b does chunks b, b + grid, b + 2 grid, ...
//                                                         (the "grid-stride loop")
//   persistent dynamic:  same grid                        CTA b does chunk b, then takes the next unclaimed chunk
//                                                         from a counter in global memory (atomicAdd)

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace {

constexpr int THREADS = 256;
constexpr int CHUNK = THREADS * 8;  // elements per chunk: each thread adds one 16-byte vector (8 bf16)

// counter == nullptr: static order. trace != nullptr: thread 0 records {SM id, chunks done, finish time in ns}.
__global__ void add_kernel(const uint4* __restrict__ a, const uint4* __restrict__ b, uint4* __restrict__ c,
                           long long n_vec, long long n_chunks, int* __restrict__ counter,
                           long long* __restrict__ trace) {
  __shared__ long long next_chunk;
  int done = 0;
  for (long long chunk = blockIdx.x; chunk < n_chunks; ++done) {
    if (counter != nullptr && threadIdx.x == 0) next_chunk = gridDim.x + atomicAdd(counter, 1);

    const long long i = chunk * THREADS + threadIdx.x;  // index of this thread's 16-byte vector
    if (i < n_vec) {
      const uint4 x = a[i], y = b[i];
      uint4 z;
      const auto* xh = reinterpret_cast<const __nv_bfloat162*>(&x);
      const auto* yh = reinterpret_cast<const __nv_bfloat162*>(&y);
      auto* zh = reinterpret_cast<__nv_bfloat162*>(&z);
#pragma unroll
      for (int k = 0; k < 4; ++k) zh[k] = __hadd2(xh[k], yh[k]);
      c[i] = z;
    }

    if (counter != nullptr) {
      __syncthreads();  // thread 0's next_chunk is visible to everyone
      chunk = next_chunk;
      __syncthreads();  // everyone has read it before thread 0 overwrites it
    } else {
      chunk += gridDim.x;
    }
  }

  if (trace != nullptr && threadIdx.x == 0) {
    unsigned smid;
    long long ns;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    trace[3 * blockIdx.x] = smid, trace[3 * blockIdx.x + 1] = done, trace[3 * blockIdx.x + 2] = ns;
  }
}

// Stand-in for a short kernel on another stream: x += 1 over a float buffer.
__global__ void aux_kernel(float4* __restrict__ x, int n4) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
    float4 v = x[i];
    v.x += 1.f, v.y += 1.f, v.z += 1.f, v.w += 1.f;
    x[i] = v;
  }
}

}  // namespace

// grid <= 0: one CTA per chunk. grid > 0: persistent, static order or (dynamic) from a global counter.
torch::Tensor add(torch::Tensor a, torch::Tensor b, int64_t grid, bool dynamic, c10::optional<torch::Tensor> trace) {
  TORCH_CHECK(a.is_cuda() && a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16);
  TORCH_CHECK(a.sizes() == b.sizes() && a.is_contiguous() && b.is_contiguous());
  TORCH_CHECK(a.numel() % 8 == 0, "number of elements must be a multiple of 8 (16-byte vectors)");
  const c10::cuda::CUDAGuard guard(a.device());
  auto c = torch::empty_like(a);
  const long long n_vec = a.numel() / 8, n_chunks = (a.numel() + CHUNK - 1) / CHUNK;
  if (n_chunks == 0) return c;
  const long long blocks = grid > 0 ? std::min<long long>(grid, n_chunks) : n_chunks;
  int* counter = nullptr;
  torch::Tensor counter_buf;
  if (dynamic && grid > 0) {
    counter_buf = torch::zeros({1}, a.options().dtype(at::kInt));
    counter = counter_buf.data_ptr<int>();
  }
  long long* tr = nullptr;
  if (trace) {
    TORCH_CHECK(trace->scalar_type() == at::kLong && trace->is_cuda() && trace->numel() >= 3 * blocks);
    tr = reinterpret_cast<long long*>(trace->data_ptr<int64_t>());
  }
  add_kernel<<<unsigned(blocks), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(a.data_ptr()), reinterpret_cast<const uint4*>(b.data_ptr()),
      reinterpret_cast<uint4*>(c.data_ptr()), n_vec, n_chunks, counter, tr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return c;
}

int64_t ctas_per_sm() {
  int n = 0;
  TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, add_kernel, THREADS, 0) == cudaSuccess);
  return n;
}

void aux(torch::Tensor x, int64_t ctas) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.is_contiguous() && x.numel() % 4 == 0);
  const c10::cuda::CUDAGuard guard(x.device());
  aux_kernel<<<unsigned(ctas), 256, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<float4*>(x.data_ptr()),
                                                                            int(x.numel() / 4));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("add", &add, py::arg("a"), py::arg("b"), py::arg("grid"), py::arg("dynamic") = false,
        py::arg("trace") = py::none());
  m.def("ctas_per_sm", &ctas_per_sm, "CTAs of add_kernel that fit on one SM (occupancy calculator)");
  m.def("aux", &aux, "x += 1 (float32) with `ctas` CTAs of 256 threads");
}
