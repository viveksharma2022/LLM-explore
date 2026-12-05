"""
RMSNorm and fused residual-add + RMSNorm in OpenAI Triton.

This file is written to be read top to bottom by someone who knows CUDA but is new to LLMs and to Triton.
Part 1 explains what RMSNorm is and where it sits in an LLM. Part 2 explains why its speed is limited by memory
bandwidth. Part 3 maps Triton syntax onto CUDA concepts. The kernels below are then commented line by line.

==================================================================================================================
PART 1: Where RMSNorm lives in an LLM
==================================================================================================================

1.1  Tokens and hidden vectors
------------------------------
An LLM never sees characters. The text is first split into *tokens*, word pieces from a fixed vocabulary of
roughly 150k entries:

        "GPUs are fast"  ->  ["GP", "Us", " are", " fast"]  ->  token ids, e.g. [38, 6101, 525, 4937] (illustrative)

Each token id is then looked up in an embedding table and becomes a vector of N floating-point numbers. N is called
the *hidden size* (Qwen2.5-0.5B: N = 896; LLaMA-3-8B: N = 4096). While the model runs, every token is represented
by its own N-element vector. With M tokens in flight, the data is a 2-D matrix:

        x : [M, N]     one row per token, one column per "feature channel"

The analogy to a CNN: a row is like the C-channel feature vector at one pixel, and M plays the role of
batch*height*width.

  * Prefill (processing the prompt): M = number of prompt tokens, e.g. 2048. Big matrices.
  * Decode (generating one new token per step): M = number of concurrent requests, e.g. 1-64. Tiny matrices.

1.2  Decoder layers and the residual stream
-------------------------------------------
The model is a stack of identical *decoder layers* (Qwen2.5-0.5B has 24; LLaMA-3-8B has 32). Each layer does:

        h = h + Attention( RMSNorm(h) )      # tokens exchange information with each other
        h = h + MLP(       RMSNorm(h) )      # each token is transformed independently (two big GEMMs)

`h` is called the *residual stream*. It is a running sum that every sub-block adds its result into, exactly like
the skip connections in a ResNet. It flows unchanged through all 24 or 32 layers, and each Attention/MLP block only
adds a correction to it.

So RMSNorm runs twice per layer, plus once more after the last layer: 24 x 2 + 1 = 49 calls per forward pass for
Qwen2.5-0.5B. The very first call has no residual add before it (its input is the token embedding), so it uses plain
RMSNorm (kernel 1). The other 48 each come right after a residual add, which is why inference engines fuse the add
and the norm into one kernel (kernel 2 in this file).

1.3  What RMSNorm computes
--------------------------
For each row (token) independently:

        rms  = sqrt( mean(x^2) + eps )       # root-mean-square of the N values in this row
        y    = (x / rms) * w                 # rescale the row to RMS = 1, then apply a learned per-channel gain

  * w : [N] is a learned weight, one gain per channel. It is shared by all rows, like BatchNorm's gamma.
  * eps (1e-6) avoids division by zero for an all-zero row.
  * Unlike LayerNorm, RMSNorm does NOT subtract the mean. That's one fewer reduction, and it works just as well in
    practice, which is why LLaMA, Qwen and Mistral all use it.

Worked example, N = 4, w = [1, 1, 2, 2]:

        x          = [ 1,    -2,     3,    -4  ]
        x^2        = [ 1,     4,     9,    16  ]   -> mean = 30/4 = 7.5  -> rms = sqrt(7.5) = 2.739
        x / rms    = [ 0.365, -0.730, 1.095, -1.461]
        y = ... * w = [0.365, -0.730, 2.191, -2.921]

Why normalize at all? Each layer adds into `h`, so its magnitude drifts as depth increases. Normalizing the input
of every block keeps the values the GEMMs see in a stable range, the same reason CNNs use BatchNorm.

1.4  Number formats
-------------------
Weights and activations are stored in bf16 (8-bit exponent, 7-bit mantissa: fp32's range, about 3 significant
digits) or fp16 (5-bit exponent, 10-bit mantissa: more precision, max value 65504). We always do the arithmetic in
fp32 and round only once, at the final store.

==================================================================================================================
PART 2: Why the speed of this kernel is set by memory bandwidth, not math
==================================================================================================================

Per element the kernel does about 4 arithmetic ops (square, add-to-sum, multiply by 1/rms, multiply by w), and in
bf16 it must move 4 bytes (read 2, write 2). That's about 1 FLOP per byte.

The RTX 4060 Laptop GPU does about 15 TFLOP/s of fp32 math but only about 256 GB/s of DRAM traffic. To keep the ALUs
busy, a kernel needs about 15e12 / 256e9 = 60 FLOPs per byte (the "ridge point" of the roofline). At 1 FLOP/byte,
RMSNorm is about 60x below that, so the ALUs are idle almost all the time and the kernel behaves like a memcpy:

        best possible time  =  bytes that must cross DRAM  /  DRAM bandwidth

Example: M = 2048 tokens, N = 4096, bf16
        read x = 2048 * 4096 * 2 B = 16 MiB, write y = 16 MiB, total 32 MiB
        32 MiB / 256 GB/s = about 131 microseconds. No RMSNorm implementation can beat this on this GPU.

So the whole optimization game is: (1) read and write each byte exactly once, and (2) issue memory accesses that
use the full bandwidth (coalesced, 128-bit vector loads).

Why fusing the residual add helps, counting passes over an [M, N] tensor:

        unfused   kernel A:  h = h + x     read x, read h, write h      = 3 passes
                  kernel B:  y = norm(h)   read h, write y              = 2 passes      total 5
        fused     one kernel:              read x, read h, write h, y   = 4 passes      total 4  (20% less traffic)

The fused kernel never re-reads `h` from DRAM, because the sum is still sitting in registers.

==================================================================================================================
PART 3: Triton for CUDA programmers
==================================================================================================================

The big difference: in CUDA you write what ONE THREAD does. In Triton you write what ONE BLOCK does, using
operations on whole arrays ("tiles"). The compiler decides how the array elements are split across threads.

    CUDA concept                          Triton equivalent
    ------------------------------------  ---------------------------------------------------------------
    __global__ void k(...)                @triton.jit  def k(...)
    thread block                          "program" (one instance of the jitted function)
    blockIdx.x                            tl.program_id(0)
    gridDim.x  (launch <<<grid, ...>>>)   kernel[(grid,)](...)
    blockDim.x                            num_warps * 32       (passed at launch: num_warps=4)
    template <int BLOCK>                  BLOCK: tl.constexpr  (compile-time constant)
    int i = threadIdx.x + ...;            offs = tl.arange(0, BLOCK)   (ALL indices of the block at once)
    if (i < n) v = p[i];                  v = tl.load(p + offs, mask=offs < n, other=0.0)
    if (i < n) p[i] = v;                  tl.store(p + offs, v, mask=offs < n)
    static_cast<float>(v)                 v.to(tl.float32)
    block reduction (shuffles + smem)     tl.sum(v, axis=0)     (generated for you)
    scalar_t (template element type)      Y.dtype.element_ty

Same idea side by side, "add 1 to n elements":

    CUDA                                          Triton
    __global__ void add1(float* p, int n) {       @triton.jit
      int i = blockIdx.x*256 + threadIdx.x;       def add1(P, n, BLOCK: tl.constexpr):
      if (i < n) p[i] += 1.0f;                        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    }                                                 m = offs < n
                                                      tl.store(P + offs, tl.load(P + offs, mask=m) + 1.0, mask=m)

Rules worth remembering:
  * Tile sizes (the BLOCK in tl.arange) must be powers of two and known at compile time. For any other N we round
    the tile up to the next power of two and use a mask to switch off the extra lanes.
  * Every new value of a tl.constexpr, or of num_warps, compiles a new kernel binary. Binaries are cached on disk in
    ~/.triton/cache, so only the first call is slow.
  * `pointer + tensor_of_offsets` gives a tensor of pointers. tl.load on it is a gather. The compiler turns it into
    coalesced, vectorized loads when it can prove the addresses are contiguous and aligned.
  * Integer arguments are specialized on divisibility: if N % 16 == 0 at call time, Triton compiles a variant that
    knows this. A vectorized masked load needs (a) each thread's chunk to be 16-byte aligned and (b) the mask to be
    the same for all elements in the chunk. N = 4096 meets both and gets 128-bit `ld.global.v4` loads. N = 4097 meets
    neither, so every load becomes a 16-bit scalar load. Run inspect_kernel.py to see this in the generated PTX.
"""

import torch
import triton
import triton.language as tl

# Largest row we keep entirely in registers (64 KiB, the same limit as the official Triton tutorials).
# Cost at 16 warps = 512 threads, with x and w both upcast to fp32 and live at the same time:
#   N = 4096  -> 8 elements/thread  -> ~16 registers of row data   (comfortable)
#   N = 16384 -> 32 elements/thread -> ~64 registers                (fine; measured 63 regs, 0 spills)
#   N = 32768 -> 64 elements/thread -> ~128 registers               (bf16 limit; may spill)
# Every current LLM has N <= 16384, so this covers all real models. Bigger rows would need a looped kernel.
_MAX_ROW_BYTES = 65536


# ---------------------------------------------------------------------------------------------------------------
# Kernel 1: plain RMSNorm.   y[m, :] = x[m, :] / rms(x[m, :]) * w
# ---------------------------------------------------------------------------------------------------------------
@triton.jit  # Compile this Python function to a GPU kernel (PTX -> cubin) the first time it is called.
def _rmsnorm_fwd_kernel(
    X,  # pointer to the input  [M, N]. Element type (bf16/fp16/fp32) comes from the torch tensor passed in.
    W,  # pointer to the weight [N]
    Y,  # pointer to the output [M, N]
    stride_x,  # number of ELEMENTS (not bytes) from the start of row m to the start of row m+1 in X
    stride_y,  # same for Y. Usually equal to N, but larger if X is a slice of a wider buffer.
    N,  # hidden size = number of elements per row
    eps,  # small constant added before the square root (1e-6)
    BLOCK_N: tl.constexpr,  # tile width: N rounded up to a power of two (896 -> 1024). Compile-time constant.
):
    # Launch layout: one program (= one CUDA thread block) per row, so the grid is (M,).
    # A row is one token's hidden vector, so program m normalizes token m.
    #
    # Worked example used in the comments below: N = 6, so BLOCK_N = 8.

    # ---- Step 1: which row am I? -------------------------------------------------------------------------------
    # tl.program_id(0) is blockIdx.x. We convert to 64-bit before multiplying by the stride, because
    # row * stride can exceed 2^31 for very large inputs (e.g. 65536 tokens x 32768 columns). This is the Triton
    # version of (int64_t)blockIdx.x * stride in CUDA.
    row = tl.program_id(0).to(tl.int64)

    # ---- Step 2: column indices for the whole row, all at once ---------------------------------------------------
    # tl.arange(0, 8) -> [0, 1, 2, 3, 4, 5, 6, 7]. This one line replaces "int col = threadIdx.x" in CUDA:
    # it is a tile of indices, and the compiler spreads it across the block's threads. With BLOCK_N = 4096 and
    # 16 warps (512 threads), each thread gets 8 consecutive columns, which is one 16-byte vector of bf16.
    cols = tl.arange(0, BLOCK_N)

    # Lanes 6 and 7 do not exist in a row of length 6, so we switch them off:
    #   mask = [T, T, T, T, T, T, F, F]
    mask = cols < N

    # ---- Step 3: load the row and the weight ---------------------------------------------------------------------
    # X + row * stride_x is a single pointer to the start of this row. Adding `cols` (a tile) gives a tile of
    # 8 pointers, one per column. tl.load reads all of them: a coalesced global load.
    #   mask=mask   : lanes where mask is False do not touch memory (no out-of-bounds read)
    #   other=0.0   : value those lanes get instead. Zero is essential here: it adds nothing to the sum of squares.
    # .to(tl.float32) widens bf16/fp16 to fp32 before any math. fp16 can only hold values up to 65504, so squaring
    # a value of 300 would already overflow, and a bf16 sum of thousands of terms would lose most of its digits.
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)

    # Every row uses the same weight vector. Rows 0..M-1 all read it, so after the first few programs it is served
    # from the 32 MB L2 cache instead of DRAM.
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)

    # ---- Step 4: reduction, mean of squares over the row ---------------------------------------------------------
    # x * x is element-wise on the tile. tl.sum(..., axis=0) adds all BLOCK_N values into one number.
    # The compiler generates the usual CUDA block reduction for us: each thread sums its own elements, then a warp
    # shuffle tree (shfl.sync.bfly) combines the 32 lanes of a warp, then shared memory combines the warps, then
    # the result is broadcast back to every thread. The masked lanes contribute 0, so dividing by N (not BLOCK_N)
    # gives the correct mean.
    mean_sq = tl.sum(x * x, axis=0) / N

    # 1 / sqrt(mean_sq + eps). tl.rsqrt compiles to the same hardware instruction as CUDA's rsqrtf().
    rstd = tl.rsqrt(mean_sq + eps)

    # ---- Step 5: normalize and apply the weight -----------------------------------------------------------------
    # rstd is a single scalar; multiplying it with the tile broadcasts it to every element, as in NumPy.
    y = x * rstd * w

    # ---- Step 6: store -------------------------------------------------------------------------------------------
    # Y.dtype.element_ty is the element type Y points to (bf16, fp16 or fp32), like scalar_t in a templated CUDA
    # kernel. So this one kernel handles every dtype. The fp32 result is rounded exactly once, here.
    # The same mask stops lanes 6 and 7 from writing past the end of the row.
    tl.store(Y + row * stride_y + cols, y.to(Y.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------------------------------------------
# Kernel 2: fused residual add + RMSNorm, the form actually used inside every decoder layer:
#       residual = x + residual          (update the residual stream, written back in place)
#       y        = RMSNorm(residual)     (input for the next Attention or MLP block)
# ---------------------------------------------------------------------------------------------------------------
@triton.jit
def _fused_add_rmsnorm_fwd_kernel(
    X,  # output of the previous Attention or MLP block  [M, N], read only
    R,  # residual stream h                              [M, N], read AND overwritten with X + R
    W,  # weight [N]
    Y,  # normalized output                              [M, N]
    stride_x,
    stride_r,
    stride_y,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    # As separate kernels this would cost 5 passes over memory: (A) read X, read R, write R; then (B) read R
    # again, write Y. Here the sum stays in registers between the two steps, so R is read only once: 4 passes.

    # Steps 1-2 are identical to kernel 1: one program per row, a tile of column indices, and a mask for the tail.
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    # Step 3: load both inputs, widen to fp32, add. z is the new residual stream for this token.
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(R + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
    z = x + r

    # Step 4: write the updated residual back to R (rounded to the storage type) so the next layer can use it.
    # We keep using the unrounded fp32 z below. vLLM's CUDA kernel does the same, so our numbers match its numbers.
    tl.store(R + row * stride_r + cols, z.to(R.dtype.element_ty), mask=mask)

    # Steps 5-6: exactly the RMSNorm from kernel 1, applied to z.
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(z * z, axis=0) / N + eps)
    tl.store(Y + row * stride_y + cols, (z * rstd * w).to(Y.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------------------------------------------
# Host-side Python wrappers. These run on the CPU: they check inputs, allocate the output, pick launch
# parameters and launch the kernel. They play the role of the C++ host code around a CUDA kernel launch.
# ---------------------------------------------------------------------------------------------------------------
def _launch_config(N: int, elem_bytes: int) -> tuple[int, int]:
    """Choose the tile width and the number of warps for one program (one row).

    BLOCK_N   = N rounded up to a power of two, so the whole row fits in one tile and every byte is read once.
    num_warps = BLOCK_N / 256, clamped to [1, 16]. That gives each thread 8 elements, which for bf16 is exactly
                one 16-byte (128-bit) vector load, the widest load the GPU has.
                Examples: N=896 -> BLOCK 1024 -> 4 warps (128 threads x 8). N=4096 -> 16 warps (512 threads x 8).
                N=8192 -> still 16 warps, now 16 elements per thread (two vector loads per tensor).
    """
    BLOCK_N = triton.next_power_of_2(N)
    if BLOCK_N * elem_bytes > _MAX_ROW_BYTES:
        raise ValueError(f"hidden size {N} exceeds single-pass limit ({_MAX_ROW_BYTES // elem_bytes} elements)")
    num_warps = min(max(BLOCK_N // 256, 1), 16)
    return BLOCK_N, num_warps


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    """Flatten any [..., N] tensor (e.g. [batch, seq_len, N]) into the 2-D [M, N] the kernel expects.

    The kernel needs consecutive columns to be adjacent in memory (column stride 1). Rows may have any stride.
    reshape() returns a view (no copy) whenever that's possible; we copy only if the columns aren't contiguous.
    """
    t2 = t.reshape(-1, t.shape[-1])
    return t2 if t2.stride(-1) == 1 else t2.contiguous()


def rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, num_warps: int | None = None
) -> torch.Tensor:
    """y = RMSNorm(x) * weight over the last dimension. Math in fp32; output has the same dtype as x."""
    assert x.is_cuda and weight.shape == (x.shape[-1],)
    x2 = _as_rows(x)
    M, N = x2.shape
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    BLOCK_N, default_warps = _launch_config(N, x.element_size())
    num_warps = num_warps or default_warps  # optional override, used by sweep_num_warps.py
    # Launch syntax: kernel[grid](args...). grid=(M,) means M programs (gridDim.x = M), one per row.
    # Passing a torch tensor gives the kernel a pointer to its data. Python ints and floats become scalar args.
    # BLOCK_N and num_warps are compile-time settings; a new value compiles (and caches) a new binary.
    _rmsnorm_fwd_kernel[(M,)](
        x2, weight, y, x2.stride(0), y.stride(0), N, eps, BLOCK_N=BLOCK_N, num_warps=num_warps
    )
    return y.view(x.shape)


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    num_warps: int | None = None,
) -> torch.Tensor:
    """Updates `residual` in place to x + residual and returns RMSNorm(residual) * weight.

    This is one "add & norm" step of a decoder layer: the updated residual carries on to the next layer, and the
    returned tensor is the input of the next Attention or MLP block.
    """
    assert x.shape == residual.shape and x.dtype == residual.dtype
    assert residual.is_contiguous(), "residual is updated in place; it must be contiguous"
    x2, r2 = _as_rows(x), residual.view(-1, residual.shape[-1])
    M, N = x2.shape
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    BLOCK_N, default_warps = _launch_config(N, x.element_size())
    num_warps = num_warps or default_warps  # optional override, used by sweep_num_warps.py
    _fused_add_rmsnorm_fwd_kernel[(M,)](
        x2, r2, weight, y,
        x2.stride(0), r2.stride(0), y.stride(0),
        N, eps,
        BLOCK_N=BLOCK_N, num_warps=num_warps,
    )
    return y.view(x.shape)


# ---------------------------------------------------------------------------------------------------------------
# Reference implementations in plain PyTorch, used by the tests and the benchmark.
# ---------------------------------------------------------------------------------------------------------------
def rmsnorm_ref_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Ground truth: every step in fp32, no intermediate rounding. Returns fp32."""
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()


def rmsnorm_hf(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """The HuggingFace Transformers implementation (LlamaRMSNorm / Qwen2RMSNorm), i.e. what models run by default.

    It rounds twice (after normalizing, then after multiplying by the weight), so it is slightly less accurate than
    our kernel, and each torch op is a separate kernel launch that reads and writes the whole tensor.
    """
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return weight * xf.to(x.dtype)
