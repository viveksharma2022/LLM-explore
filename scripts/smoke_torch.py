"""Toolchain smoke test: cuBLAS, Triton JIT, and a torch CUDA C++ extension built with nvcc."""
import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import CUDA_HOME, load_inline

print("torch", torch.__version__, "| cuda runtime", torch.version.cuda,
      "| triton", triton.__version__, "| CUDA_HOME", CUDA_HOME)
p = torch.cuda.get_device_properties(0)
print(p.name, f"sm_{p.major}{p.minor}", p.multi_processor_count, "SMs",
      f"{p.total_memory / 2**20:.0f} MiB", f"L2 {p.L2_cache_size / 2**20:.0f} MiB")

# 1) cuBLAS FP16 GEMM vs FP32 reference, non-power-of-two shapes
a = torch.randn(1000, 4097, device="cuda")
b = torch.randn(4097, 513, device="cuda")
torch.testing.assert_close((a.half() @ b.half()).float(), a @ b, atol=0.5, rtol=2e-2)
print("[ok] cuBLAS fp16 gemm")


# 2) Triton kernel with a masked tail
@triton.jit
def add_kernel(x, y, o, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(o + i, tl.load(x + i, mask=m) + tl.load(y + i, mask=m), mask=m)


n = 100_003
x = torch.randn(n, device="cuda")
y = torch.randn(n, device="cuda")
o = torch.empty_like(x)
add_kernel[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK=1024)
torch.testing.assert_close(o, x + y)
print("[ok] triton jit")

# 3) CUDA C++ extension compiled with $CUDA_HOME/bin/nvcc to sm_89 SASS
cuda_src = r"""
__global__ void scale_k(const float* x, float* o, float s, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) o[i] = s * x[i];
}
torch::Tensor scale(torch::Tensor x, double s) {
  auto o = torch::empty_like(x);
  int n = x.numel();
  scale_k<<<(n + 255) / 256, 256>>>(x.data_ptr<float>(), o.data_ptr<float>(), (float)s, n);
  return o;
}
"""
ext = load_inline("smoke_ext", cpp_sources="torch::Tensor scale(torch::Tensor x, double s);",
                  cuda_sources=cuda_src, functions=["scale"], extra_cuda_cflags=["-arch=sm_89"])
torch.testing.assert_close(ext.scale(x, 3.0), 3.0 * x)
print("[ok] cpp_extension (nvcc)")
