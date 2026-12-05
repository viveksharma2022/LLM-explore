"""Launches each RMSNorm configuration exactly once inside a profiler window, for Nsight Compute (ncu).

All warmup launches (which trigger Triton JIT compilation) happen BEFORE torch.cuda.profiler.start(), and ncu runs
with --profile-from-start off, so the report contains only the measured launches, one per configuration.
Not meant to be run on its own; see profile_ncu.sh.
"""

import torch

from rmsnorm import fused_add_rmsnorm, rmsnorm

# (op, M rows, N hidden). Chosen to answer specific questions:
CONFIGS = [
    ("rmsnorm", 2048, 4096),  # prefill-sized, aligned: how close to DRAM peak?
    ("rmsnorm", 2048, 4097),  # same bytes, unaligned: do LSU instructions go up 8x while DRAM bytes stay the same?
    ("rmsnorm", 2048, 896),  # Qwen2.5-0.5B width: small rows, 4 warps per program
    ("rmsnorm", 2048, 8192),  # wide rows: 16 elements/thread, more registers
    ("rmsnorm", 8, 4096),  # decode-sized: only 8 programs on 24 SMs; expect low DRAM % (latency-bound)
    ("fused_add_rmsnorm", 2048, 4096),  # fused: 4 passes of traffic instead of 2
]


def make(M, N, dtype=torch.bfloat16):
    x = torch.randn(M, N, device="cuda", dtype=dtype)
    r = torch.randn(M, N, device="cuda", dtype=dtype)
    w = torch.randn(N, device="cuda", dtype=dtype)
    return x, r, w


def launch(op, x, r, w):
    return rmsnorm(x, w) if op == "rmsnorm" else fused_add_rmsnorm(x, r, w)


def vllm_ops():
    try:
        from vllm import _custom_ops as ops

        def v(x, w):
            out = torch.empty_like(x)
            ops.rms_norm(out, x, w, 1e-6)
            return out

        return v
    except Exception as e:  # noqa: BLE001
        print(f"[vllm ops unavailable: {e}]")
        return None


def main():
    v_rms = vllm_ops()
    tensors = {cfg: make(cfg[1], cfg[2]) for cfg in CONFIGS}

    # Warmup: compile every variant, outside the profiler window.
    for (op, M, N), (x, r, w) in tensors.items():
        launch(op, x, r.clone(), w)
    if v_rms:
        x, _, w = tensors[CONFIGS[0]]
        v_rms(x, w)
    torch.cuda.synchronize()

    torch.cuda.profiler.start()
    for (op, M, N), (x, r, w) in tensors.items():
        torch.cuda.nvtx.range_push(f"{op} M={M} N={N}")
        launch(op, x, r, w)
        torch.cuda.nvtx.range_pop()
    if v_rms:  # vLLM's hand-written CUDA kernel on the first config, as a reference point
        x, _, w = tensors[CONFIGS[0]]
        torch.cuda.nvtx.range_push(f"vllm_cuda rmsnorm M={CONFIGS[0][1]} N={CONFIGS[0][2]}")
        v_rms(x, w)
        torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    print("profiled launches:", [f"{op} {M}x{N}" for op, M, N in CONFIGS] + (["vllm_cuda 2048x4096"] if v_rms else []))


if __name__ == "__main__":
    main()
