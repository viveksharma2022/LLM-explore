# Persistent vs per-chunk CTAs, on the simplest kernel there is

A **persistent** kernel launches only as many CTAs as fit on the GPU at once, and each CTA loops over many work
items. A **normal** kernel launches one CTA per work item and lets the hardware start the next CTA whenever one
finishes. Persistent kernels are common in LLM inference (CUTLASS's persistent GEMM tile schedulers and Stream-K,
FlashAttention-3, Triton's persistent matmul tutorial). This folder measures what the choice itself changes, on a
kernel with nothing else going on: a bf16 vector add `c = a + b`, which is the residual add of every transformer
layer (`hidden_states + attention_output`). A second kernel adds per-CTA setup work of adjustable size, to show
when persistence pays off.

## The kernels and the modes

[vector_add.cu](vector_add.cu): one CUDA C++ kernel. The array is cut into chunks of 2048 elements (256 threads,
one 16-byte vector of 8 bf16 per thread). Only the grid and the rule for the next chunk differ:

| mode | grid | next chunk for CTA `b` |
|---|---|---|
| per-chunk (normal) | one CTA per chunk (32,768 CTAs at 16,384 × 4096) | none: the CTA ends, the hardware starts another |
| persistent static | 24 SMs × 6 CTAs/SM = 144 CTAs | `chunk + gridDim.x` (the classic grid-stride loop) |
| persistent dynamic | 144 CTAs | `gridDim.x + atomicAdd(counter, 1)`: whoever finishes first takes the next chunk |

[setup_add.cu](setup_add.cu): `y = (x + r) * gamma` with the same chunks. Before its first chunk, every CTA builds a
table in shared memory: it loads `gamma` (4096 values) and runs `setup_iters` dependent FMAs per entry that leave the
value unchanged. The FMAs are a synthetic, adjustable stand-in for real per-CTA setup (loading norm weights,
quantization scales or RoPE tables into shared memory, a GEMM prologue). The kernel runs as normal (one CTA per
chunk, so the setup runs 32,768 times) or persistent static (24 SMs × 5 CTAs/SM = 120 CTAs, limited by the 16 KiB
table, so the setup runs 120 times).

Every mode is bit-identical to PyTorch: `a + b` on 9 shapes from 1 × 8 to 16,384 × 4096
([test_vector_add.py](test_vector_add.py), 45 tests), and `((x + r) * gamma)` in fp32 rounded once to bf16 on 8 shapes
including 4097 × 4096 and 5 × 1000, at setup_iters 0, 1 and 64 ([test_setup_add.py](test_setup_add.py), 72 tests).

## Results (RTX 4060 Laptop, sm_89, clocks locked at 1500 / 8001 MHz)

The graphics clock is locked at 1500 MHz because the setup kernel at large setup sizes hits the laptop's 50 W power
limit at higher clocks. The vector-add results at 1890 MHz are in `results/*_1890MHz.csv`; from 4,096 tokens up
their timings agree with the 1500 MHz ones within 2.1%.

### 1. Speed: no difference for a memory-bound kernel

[bench_vector_add.py](bench_vector_add.py), `[tokens, 4096]` bf16, median of 50 calls, L2 cleaned before each call:

| tokens | per-chunk | persistent static | persistent dynamic | torch `a + b` |
|---|---|---|---|---|
| 1 | 4.1 µs | 4.1 µs | 7.2 µs | 4.1 µs |
| 256 | 20.7 µs | 21.5 µs | 23.6 µs | 20.5 µs |
| 4,096 | 349 µs | 352 µs | 353 µs | 350 µs |
| 16,384 | 1,647 µs | 1,667 µs | 1,648 µs | 1,646 µs |
| 32,768 | 3,418 µs | 3,439 µs | 3,451 µs | 3,436 µs |

From 1,024 tokens up, per-chunk and persistent static are within 1.2% of each other. Dynamic pays a fixed ~3 µs per
call (zeroing the counter is a separate memset launch), visible only for small inputs.

Nsight Compute ([profile_ncu.sh](profile_ncu.sh), 16,384 × 4096, one launch per mode):

| | per-chunk | static | dynamic |
|---|---|---|---|
| CTAs launched | 32,768 | 144 | 144 |
| waves per SM | 227.6 | 1.0 | 1.0 |
| instructions executed | 15.2 M | 9.5 M | 10.0 M |
| achieved occupancy | 81.2% | 95.7% | 99.8% |
| DRAM read / write (inputs 256 MiB, output 128 MiB) | 256 / 117 MiB | 256 / 118 MiB | 257 / 117 MiB |
| DRAM throughput | 92.2% of peak | 92.0% | 90.9% |

Persistent CTAs execute 38% fewer instructions: the per-CTA work (index math, loop entry) runs 144 times instead of
32,768 times. It does not show in the time because DRAM is the limit in every mode (91–92% of peak, the input bytes
read exactly once; 117 of the 128 MiB of writes had reached DRAM when the kernel ended).

### 2. Setup work: where persistence wins

[bench_setup_add.py](bench_setup_add.py), `[16,384, 4096]` bf16, median of 30 calls in an ascending and a descending
pass (the two passes agree within 2 µs):

| setup_iters | normal (32,768 CTAs) | persistent (120 CTAs) | normal / persistent |
|---|---|---|---|
| 0 | 1,642 µs | 1,664 µs | 0.99× |
| 4 | 1,963 µs | 1,670 µs | 1.18× |
| 16 | 1,991 µs | 1,672 µs | 1.19× |
| 64 | 3,306 µs | 1,673 µs | 1.98× |
| 128 | 5,497 µs | 1,678 µs | 3.28× |
| 256 | 10,180 µs | 1,684 µs | 6.05× |

The persistent time stays within 1.3% of the no-setup time. The normal time grows with the setup size.
Nsight Compute ([profile_setup_ncu.sh](profile_setup_ncu.sh), one launch per mode and setup size) shows why:

| setup_iters | | 0 | 4 | 64 | 256 |
|---|---|---|---|---|---|
| setup FMAs executed (thread instructions) | normal | 0 | 0.54 G | 8.59 G | 34.36 G |
| | persistent | 0 | 0.002 G | 0.03 G | 0.13 G |
| instructions executed (warp) | normal | 51 M | 152 M | 445 M | 1,401 M |
| | persistent | 24 M | 24 M | 25 M | 29 M |
| issue slots busy | normal | 22% | 53% | 93% | 98% |
| | persistent | 9% | 9% | 11% | 12% |
| DRAM throughput (% of peak) | normal | 92% | 76% | 47% | 16% |
| | persistent | 91% | 91% | 88% | 90% |

- The setup FMA count is exactly CTAs × 4096 × setup_iters: 32,768 × 4096 × 256 = 34.36 G in normal mode,
  120 × 4096 × 256 = 0.13 G in persistent mode. The work is the same; only the number of times it is repeated differs.
- Persistent mode stays memory-bound at every setup size (DRAM 88–91%, issue slots ≤ 12% busy): 0.13 G FMAs
  spread over 120 CTAs fit in the time the loads take anyway.
- Normal mode turns compute-bound. At 256, the issue slots are 98% busy and DRAM only 16%. The time then follows
  from the instruction count: 1,401 M warp instructions ÷ (24 SMs × 4 schedulers × 1 instruction/cycle × 1.5 GHz)
  = 9.7 ms, against 9.9 ms measured in ncu. Counting only the FMAs gives 7.4 ms. The rest is the loop's own
  instructions (counter, compare, branch): 1,401 M executed vs 1,074 M FMA warp instructions.
- Small setups cost more than their instructions. At setup_iters 4, the issue time is about 1.05 ms and the memory
  time about 1.65 ms, yet the normal kernel takes 1.96 ms, with neither limit saturated (issue 53%, DRAM 76%).
  A likely cause, not verified here: each CTA must finish its setup and pass `__syncthreads` before it issues its
  first load, so CTAs in setup have no loads in flight.

### 3. Balance: equal shares are not equal progress

Each CTA of the vector add records its finish time with `%globaltimer` (tokens = 32,768):

| mode | chunks per CTA | CTAs finish within |
|---|---|---|
| per-chunk | 1 | the whole run (new CTAs start as old ones end) |
| persistent static | 455–456 | 395 µs |
| persistent dynamic | 441–468 | 8 µs |

The static split gives every CTA the same number of chunks, yet the CTAs finish up to 395 µs apart: six CTAs sharing
an SM do not progress at the same rate. The dynamic counter rebalances, and the faster CTAs simply take more chunks
(up to 468). Here the uneven finish costs no measurable time (section 1: static and per-chunk within 1.2%),
presumably because the CTAs still running at the end can keep DRAM busy on their own.

### 4. Sharing the GPU: the cost of persistence

A small kernel (a 22 µs float add, stand-in for other work such as a communication kernel) is launched on a
high-priority stream about 610 µs into a 3.5 ms vector add on a low-priority stream. Median of 30:

| running vector add | small kernel, launch to finish |
|---|---|
| none | 22 µs |
| per-chunk | 140 µs |
| persistent static, 144 CTAs | 2,841 µs |
| persistent static, 132 CTAs ("22 SMs' worth") | 1,311 µs |

Nsight Compute shows why: occupancy is limited by warp slots to 6 CTAs per SM, so the 144 persistent CTAs fill all
48 warp slots of all 24 SMs, and they keep them until their last chunk. In per-chunk mode a slot frees up every few
microseconds, and the high-priority kernel's CTAs get the next free slots. Shrinking the persistent grid does not
reserve SMs: the hardware spreads 132 CTAs over all 24 SMs (12 SMs with 6 CTAs, 12 with 5), so it frees scattered
warp slots, not whole SMs. Keeping whole SMs free needs an SM partition (for example CUDA green contexts or MPS),
or CTAs large enough that one fills an SM.

## Takeaways

- Persistence does not make a memory-bound kernel faster: the time is DRAM time in every mode.
- It pays off when each CTA has setup work: the setup runs once per resident CTA instead of once per work item.
  Here 120 instead of 32,768 times, which turned a 6.05× slowdown into no slowdown. Persistent GEMM and attention
  kernels use the same idea (and also use the loop to order tiles for L2 reuse and to overlap one tile's epilogue
  with the next tile's loads).
- A static split assumes equal progress; CTAs sharing an SM do not progress equally. A dynamic counter fixes it at
  the price of an atomic per work item.
- A persistent kernel owns the SMs until it ends. Work on other streams (in multi-GPU inference, for example, the
  all-reduce that overlaps with a GEMM) waits, unless SMs are explicitly left free.

## Reproduce

```bash
pytest -q 05_persistent_cta/test_vector_add.py 05_persistent_cta/test_setup_add.py
# clocks locked (root README); this kernel needs a clock it can hold at full load, here 1500 MHz
export GPU_LOCK_GR_MHZ=1500
python 05_persistent_cta/bench_vector_add.py
python 05_persistent_cta/bench_setup_add.py
./05_persistent_cta/profile_ncu.sh
./05_persistent_cta/profile_setup_ncu.sh
```
