"""Benchmark: Triton RMSNorm vs HuggingFace eager, torch.compile, and vLLM's CUDA kernel.

    python bench_rmsnorm.py [--dtype bf16|fp16|fp32] [--no-compile] [--no-vllm]

For every shape [M, N] the benchmark does three things:

    1. make_inputs   create x, r, w
    2. validate      compare each implementation with the fp32 reference (wrong results are never timed)
    3. time_ms       time each implementation that passed

Read the file from main() at the bottom, then follow the calls upward.

Names used everywhere (same as in rmsnorm.py):
    M  rows (tokens)         x  input: output of the previous Attention/MLP block   [M, N]
    N  hidden size           r  residual: the running total                         [M, N]
                             w  learned per-channel weight                          [N]
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import triton

from rmsnorm import fused_add_rmsnorm, rmsnorm, rmsnorm_hf, rmsnorm_ref_fp32

# ---------------------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------------------
EPS = 1e-6
ROWS = [1, 8, 32, 256, 2048, 8192]  # small = decode batch sizes, large = prefill token counts
HIDDEN = [896, 1536, 3584, 4096, 4097, 8192]  # 4097 is deliberately awkward (scalar loads)

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
TOLERANCE = {torch.float32: 1e-5, torch.float16: 2e-3, torch.bfloat16: 1.6e-2}

# Every implementation has the same signature, so one loop can run them all: fn(x, r, w) -> y.
# Plain RMSNorm ignores r. Fused implementations also overwrite r with x + r.
Impl = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass
class Op:
    """One operation to benchmark, with all of its competing implementations."""

    name: str
    fused: bool  # True: residual add + RMSNorm. False: RMSNorm only.
    impls: dict[str, Impl]

    def ideal_bytes(self, M: int, N: int, elem_bytes: int) -> int:
        """Minimum bytes the op has to move: plain = read x, write y; fused = read x, r, write r, y."""
        passes = 4 if self.fused else 2
        return (passes * M * N + N) * elem_bytes  # + N for the weight


# ---------------------------------------------------------------------------------------------------------------
# Implementations being compared
# ---------------------------------------------------------------------------------------------------------------
def triton_norm(x, r, w):
    return rmsnorm(x, w, EPS)


def triton_fused(x, r, w):
    return fused_add_rmsnorm(x, r, w, EPS)


def hf_norm(x, r, w):
    return rmsnorm_hf(x, w, EPS)


def hf_fused(x, r, w):
    r.add_(x)
    return rmsnorm_hf(r, w, EPS)


def vllm_norm(x, r, w):
    from vllm import _custom_ops

    y = torch.empty_like(x)
    _custom_ops.rms_norm(y, x, w, EPS)
    return y


def vllm_fused(x, r, w):
    from vllm import _custom_ops

    _custom_ops.fused_add_rms_norm(x, r, w, EPS)  # in place: r <- x + r, x <- normalized result
    return x


def vllm_is_available() -> bool:
    try:
        from vllm import _custom_ops  # noqa: F401  (importing it registers vLLM's CUDA kernels)
    except ImportError as e:
        print(f"[vLLM baseline skipped: {e}]")
        return False
    return True


def build_ops(use_compile: bool, use_vllm: bool) -> list[Op]:
    """Collect the implementations for both operations."""
    norm: dict[str, Impl] = {"triton": triton_norm, "hf_eager": hf_norm}
    fused: dict[str, Impl] = {"triton": triton_fused, "hf_eager": hf_fused}

    if use_compile:
        # torch.compile builds one kernel per shape. The default limit is 8 shapes per function; we have 36.
        torch._dynamo.config.recompile_limit = 256
        norm["compile"] = torch.compile(hf_norm, dynamic=False)
        fused["compile"] = torch.compile(hf_fused, dynamic=False)

    if use_vllm and vllm_is_available():
        norm["vllm_cuda"] = vllm_norm
        fused["vllm_cuda"] = vllm_fused

    return [Op("rmsnorm", False, norm), Op("fused_add_rmsnorm", True, fused)]


# ---------------------------------------------------------------------------------------------------------------
# Step 1: inputs
# ---------------------------------------------------------------------------------------------------------------
def make_inputs(M: int, N: int, dtype: torch.dtype):
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(M, N, device="cuda", generator=gen).to(dtype)
    r = torch.randn(M, N, device="cuda", generator=gen).to(dtype)
    w = (1 + 0.1 * torch.randn(N, device="cuda", generator=gen)).to(dtype)
    return x, r, w


# ---------------------------------------------------------------------------------------------------------------
# Step 2: correctness
# ---------------------------------------------------------------------------------------------------------------
def validate(op: Op, fn: Impl, x, r, w) -> None:
    """Raise AssertionError if fn's result differs from the fp32 reference."""
    tol = TOLERANCE[x.dtype]
    x_in, r_in = x.clone(), r.clone()  # some implementations overwrite their inputs
    y = fn(x_in, r_in, w)

    z = x.float() + r.float() if op.fused else x.float()
    torch.testing.assert_close(y.float(), rmsnorm_ref_fp32(z, w, EPS), atol=tol, rtol=tol)
    if op.fused:  # the updated residual is an output too
        torch.testing.assert_close(r_in.float(), z, atol=tol, rtol=tol)


# ---------------------------------------------------------------------------------------------------------------
# Step 3: timing
# ---------------------------------------------------------------------------------------------------------------
def time_ms(fn: Callable[[], object]) -> float:
    """Median GPU time in milliseconds.

    do_bench clears the L2 cache before each run and times with CUDA events (GPU timestamps). warmup and rep are
    durations in ms, not run counts. Because the cache clear keeps the GPU busy while the CPU launches fn, the launch
    cost of a single kernel is mostly hidden.
    """
    return triton.testing.do_bench(fn, warmup=25, rep=100, return_mode="median")


def measure_copy_gbps() -> float:
    """Practical bandwidth ceiling: copy 512 MiB on the GPU and count bytes read + bytes written."""
    src = torch.empty(512 * 2**20, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    ms = time_ms(lambda: dst.copy_(src))
    return to_gbps(2 * src.numel(), ms)


def to_gbps(num_bytes: int, ms: float) -> float:
    return num_bytes / (ms * 1e-3) / 1e9


# ---------------------------------------------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------------------------------------------
def bench_shape(op: Op, M: int, N: int, dtype: torch.dtype) -> dict[str, float]:
    """Validate, then time, every implementation at one shape. Returns {implementation: milliseconds}."""
    x, r, w = make_inputs(M, N, dtype)
    times = {}
    for name, fn in op.impls.items():
        try:
            validate(op, fn, x, r, w)
        except Exception as e:
            if name == "triton":
                raise  # our own kernel must never be wrong
            print(f"   !! {name} skipped at M={M} N={N}: {type(e).__name__}: {str(e)[:160]}")
            continue
        # In-place implementations keep changing these copies between runs. That does not affect the timing:
        # the same bytes move whatever the values are.
        x_run, r_run = x.clone(), r.clone()
        times[name] = time_ms(lambda: fn(x_run, r_run, w))
    return times


def bench_op(op: Op, dtype_name: str, copy_gbps: float) -> list[dict]:
    """Benchmark one operation over all shapes, print a table, and return the rows for the CSV."""
    dtype = DTYPES[dtype_name]
    elem_bytes = torch.finfo(dtype).bits // 8
    results = []

    print_header(op)
    for M in ROWS:
        for N in HIDDEN:
            times = bench_shape(op, M, N, dtype)
            num_bytes = op.ideal_bytes(M, N, elem_bytes)
            gbps = to_gbps(num_bytes, times["triton"])
            print_row(op, M, N, times, gbps, copy_gbps)

            row = dict(op=op.name, dtype=dtype_name, M=M, N=N, bytes=num_bytes)
            row["copy_gbps"] = round(copy_gbps, 1)
            row["triton_gbps"] = round(gbps, 1)
            for name in op.impls:
                row[f"{name}_us"] = round(times[name] * 1e3, 2) if name in times else ""
            results.append(row)
    print()
    return results


# ---------------------------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------------------------
def print_header(op: Op) -> None:
    """Columns: time per implementation in us, then for Triton:
    GB/s     ideal bytes / time. A lower bound on traffic, not a measurement; ncu measures the real DRAM bytes.
    %copy    GB/s as a percentage of the measured copy bandwidth
    speedup  fastest other implementation / Triton (above 1 means Triton is faster)
    """
    print(f"== {op.name} (times in us; GB/s, %copy and speedup are for triton)")
    names = " ".join(f"{name:>10}" for name in op.impls)
    print(f"{'M':>6} {'N':>6} | {names} | {'GB/s':>7} {'%copy':>6} {'speedup':>8}")


def print_row(op: Op, M: int, N: int, times: dict[str, float], gbps: float, copy_gbps: float) -> None:
    cells = " ".join(f"{times[n] * 1e3:10.2f}" if n in times else f"{'skipped':>10}" for n in op.impls)
    others = [ms for name, ms in times.items() if name != "triton"]
    speedup = f"{min(others) / times['triton']:7.2f}x" if others else f"{'n/a':>8}"
    print(f"{M:>6} {N:>6} | {cells} | {gbps:7.1f} {100 * gbps / copy_gbps:5.1f}% {speedup}")


def save_csv(rows: list[dict], dtype_name: str) -> Path:
    gpu = torch.cuda.get_device_name().replace(" ", "_")
    path = Path(__file__).parent / "results" / f"bench_{gpu}_{dtype_name}.csv"
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", default="bf16", choices=DTYPES)
    parser.add_argument("--no-compile", action="store_true", help="skip torch.compile (much faster first run)")
    parser.add_argument("--no-vllm", action="store_true", help="skip vLLM's CUDA kernel")
    args = parser.parse_args()

    ops = build_ops(use_compile=not args.no_compile, use_vllm=not args.no_vllm)

    copy_gbps = measure_copy_gbps()
    print(f"\n{torch.cuda.get_device_name()} | {args.dtype} | measured copy bandwidth {copy_gbps:.1f} GB/s\n")

    rows = []
    for op in ops:
        rows += bench_op(op, args.dtype, copy_gbps)
    print(f"CSV -> {save_csv(rows, args.dtype)}")


if __name__ == "__main__":
    main()
