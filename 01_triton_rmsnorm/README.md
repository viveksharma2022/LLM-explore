# 01 · RMSNorm and fused residual-add + RMSNorm in Triton

Single-pass, memory-bound RMSNorm kernels for LLM decoder blocks, validated against an FP32 PyTorch reference.
They are benchmarked against HuggingFace eager, `torch.compile` (Inductor) and vLLM's CUDA kernel.

## Why this op is a bandwidth problem

For a row of `N` elements, RMSNorm does about 4N FLOPs and must move at least `2·N·sizeof(T)` bytes. At bf16 that is
about 1 FLOP/byte, two orders of magnitude below the ridge point. The kernel's job is to touch each byte exactly once
at full DRAM bandwidth.

| Variant | DRAM traffic per row | Unfused equivalent |
|---|---|---|
| `rmsnorm` | read x, write y: 2N | n/a |
| `fused_add_rmsnorm` | read x, r; write r, y: 4N | add kernel (3N) + rmsnorm (2N) = 5N |

## Design

- **One program per row, with the whole row held in registers.** Each byte is read once, and the reduction is a single block-level `tl.sum`. Triton lowers it to shuffle and smem code.
- **FP32 accumulation, with one rounding at the store.** Squaring fp16 values above 256 would overflow fp16, so the kernel upcasts first.
- **`num_warps` targets 8 elements per thread,** which is one 128-bit load per tensor per thread at bf16.
- **Fused variant:** updates the residual stream in place and normalizes the unrounded FP32 sum, matching vLLM's semantics.

## Validation

`test_rmsnorm.py` compares against an FP32 reference for FP32, FP16 and BF16. Hidden sizes cover model widths
(896, 1536, 3584, 4096, 8192) and non-power-of-two widths (1, 7, 127, 1000, 4097, 5123), with 1, 7 and 1000 rows.
It also covers 3-D inputs, strided rows, large-magnitude FP16 inputs, zero rows, and an error bound no worse than
HF eager. The benchmark re-checks every implementation on every shape before timing it.

## Run

```bash
./01_triton_rmsnorm/run.sh            # tests → kernel inspection → bf16 benchmark
```

## Results: RTX 4060 Laptop (AD107, sm_89, 256 GB/s theoretical)

### Kernel fusion vs. the 32 MB L2 cache (hidden size 4096, bf16)

![Kernel fusion speedup and DRAM reads vs. tokens](results/fusion_simple_NVIDIA_GeForce_RTX_4060_Laptop_GPU.png)

Unfused = PyTorch `r.add_(x)` + Triton `rmsnorm` (2 kernels). Fused = `fused_add_rmsnorm` (1 kernel). Every run
starts with 256 MB of zeros written (L2 full of dirty lines); nothing touches L2 between kernel 1 and kernel 2.
Speedup is the median of 40 runs, timed with CUDA events. DRAM bytes come from Nsight Compute in app-range replay, as the median of 5 runs.

| Tokens | Size of r | Speedup (2 kernels ÷ fused) | DRAM reads ÷ size of r (2 kernels / fused) |
|---|---|---|---|
| 1 – 64 | 8 KB – 512 KB | 1.18× – 1.57× | too small for the counters |
| 256 – 2048 | 2 – 16 MB | 0.87× – 0.96× | 2.0 / 2.0 |
| 3072 – 16384 | 24 – 128 MB | 1.15× – 1.24× | 3.0 / 2.0 |

- **1–64 tokens (decode):** each kernel moves too little data for DRAM to matter. One kernel instead of two saves a
  fixed per-kernel cost. Measured with CUDA graphs (200 calls per graph): about 1.5× at 1–64 tokens (`launch_cost.py`).
- **256–2048 tokens:** kernel 2 re-reads r from L2 (99.6–99.9% L2 hits), so both paths read the same bytes from DRAM.
  Kernel fusion has nothing to remove. In timed runs the fused kernel is 4–13% slower here, but not because it does
  more work. Inside Nsight Compute (app-range replay, `profile_stalls.sh`) it uses fewer SM-active cycles than the
  2 kernels (2 kernels ÷ fused = 1.03–1.50× at 256–2048 tokens). Its warp stall mix is the same as at large sizes,
  where it wins: long scoreboard 0.43–0.60, barrier 0.10–0.17, short scoreboard 0.12–0.17. Above L2, the cycle
  ratio equals the timed speedup (1.22 vs 1.22–1.23). The cause of the timed loss is still open. The next test is
  locked GPU clocks: range mode cannot report the clock inside the kernels.
- **≥ 3072 tokens:** r no longer fits in L2. In total (reads + writes), the 2-kernel path moves 5.08× r and the fused
  kernel 4.03× r at 16384 tokens. That matches the 5N → 4N count in the table above, and the speedup approaches 1.25×.

Reproduce: `fusion_vs_l2.py` (speedups), `profile_dram_trips.sh` (DRAM bytes), `profile_stalls.sh` (stall reasons,
SM cycles), `plot_simple.py` (figure).

**Profiling note:** per-kernel ncu replay breaks the cross-kernel L2 reuse, even with `--cache-control none`. Kernel 2
then gets 0.6–8% of r from L2. The DRAM numbers above therefore use `--replay-mode app-range`, with both kernels in one range.

## Notes

- `inspect_kernel.py` shows the effect of Triton's divisibility specialization. With N = 4096, row starts are
  provably 16-byte aligned and the loads compile to `ld.global.v4`. With N = 4097 they don't, and the kernel falls
  back to narrower loads.
- For decode (M = 1 to 32 rows), one program per row occupies at most M of the 24 SMs. That regime is bound by
  launch latency and per-SM bandwidth, not by DRAM. In a real decoder, the fix is fusion into neighboring ops, or a
  split-row design.
