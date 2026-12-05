"""Look under the hood: registers, spills, layouts, and load vector width per hidden size.

A Triton launch returns the CompiledKernel. Its .asm dict holds every stage of the lowering pipeline:
    ttir  : Triton IR (tile-level, hardware-agnostic)
    ttgir : TritonGPU IR (tiles annotated with layouts: how elements map to threads/warps)
    llir  : LLVM IR
    ptx   : PTX
    cubin : SASS binary (disassemble with `cuobjdump -sass` or nvdisasm)

    python inspect_kernel.py [--dump DIR]     # --dump writes all stages per config to DIR
"""

import argparse
import re
from pathlib import Path

import torch

from rmsnorm import _launch_config, _rmsnorm_fwd_kernel


def compile_for(N, dtype=torch.bfloat16, M=4):
    x = torch.randn(M, N, device="cuda", dtype=dtype)
    w = torch.ones(N, device="cuda", dtype=dtype)
    y = torch.empty_like(x)
    BLOCK_N, nw = _launch_config(N, x.element_size())
    k = _rmsnorm_fwd_kernel[(M,)](x, w, y, x.stride(0), y.stride(0), N, 1e-6, BLOCK_N=BLOCK_N, num_warps=nw)
    return k, BLOCK_N, nw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=Path)
    args = ap.parse_args()

    print(f"{'N':>6} {'BLOCK':>6} {'warps':>5} {'regs':>5} {'spills':>6} | global loads in PTX (by width) | ttgir layout")
    for N in [896, 4096, 4097, 5120, 5123, 8192, 16384]:
        k, BLOCK_N, nw = compile_for(N)
        ptx = k.asm["ptx"]
        # Vector width of global loads: ld.global.v4.b32 = 128-bit, v2 = 64-bit, plain .b16 = scalar 16-bit.
        # Matches e.g. "ld.global.v4.b32", "ld.global.L1::evict_last.b16" (cache-hint qualifiers contain "::").
        loads = re.findall(r"ld\.global[\w.:]*?(\.v[248])?\.(b16|b32|b64|u16|u32)\b", ptx)
        hist = {}
        for vec, ty in loads:
            key = f"{vec[1:] if vec else 'scalar'}.{ty}"
            hist[key] = hist.get(key, 0) + 1
        layout = re.search(r"#blocked\d* = #ttg\.blocked<\{([^}]*)\}>", k.asm["ttgir"])
        print(f"{N:>6} {BLOCK_N:>6} {nw:>5} {k.n_regs:>5} {k.n_spills:>6} | "
              f"{', '.join(f'{v} {kk}' for kk, v in sorted(hist.items())):<30} | {layout.group(1) if layout else '?'}")
        if args.dump:
            d = args.dump / f"N{N}"
            d.mkdir(parents=True, exist_ok=True)
            for stage in ("ttir", "ttgir", "llir", "ptx"):
                (d / f"rmsnorm.{stage}").write_text(k.asm[stage])
            (d / "rmsnorm.cubin").write_bytes(k.asm["cubin"])

    print("\nRead it like this:\n"
          "  * sizePerThread=[8] with v4.b32 loads (4 x 32-bit = 8 bf16) means 128-bit vectorized, coalesced access.\n"
          "  * N=4097/5123: Triton can prove neither 16B alignment of row starts nor that the mask (cols < N) is\n"
          "    uniform per 8-element chunk, so BOTH x and w (whose address is aligned) drop to scalar b16 loads.\n"
          "    DRAM sectors are the same; the load/store unit (LSU) and L1 issue 8x more instructions.\n"
          "  * regs/spills: watch these as BLOCK_N grows (each thread holds BLOCK_N/(32*warps) fp32 values of x and w).")
    if args.dump:
        print(f"\nAll stages written under {args.dump}/. SASS: cuobjdump -sass {args.dump}/N4096/rmsnorm.cubin")


if __name__ == "__main__":
    main()
