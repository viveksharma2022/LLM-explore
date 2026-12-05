"""Sweep num_warps (threads per program) for the plain and fused RMSNorm kernels.

Question: our default of 16 warps for N=4096 gives 3 programs per SM. ncu showed only 54% achieved occupancy vs 89%
for vLLM's 256-thread blocks. Do fewer, smaller programs per row run faster?

Also answers "does fusing help?" by timing the unfused path (separate add kernel, then our RMSNorm) next to it.
Every configuration is validated against the fp32 reference before it is timed.

    python sweep_num_warps.py
"""

import torch
import triton

from rmsnorm import fused_add_rmsnorm, rmsnorm, rmsnorm_ref_fp32

EPS = 1e-6
DTYPE = torch.bfloat16
TOL = 1.6e-2
SHAPES = [(2048, 4096), (2048, 896), (2048, 8192), (8192, 4096), (8, 4096)]
WARPS = [1, 2, 4, 8, 16, 32]


def time_us(fn) -> float:
    return triton.testing.do_bench(fn, warmup=25, rep=100, return_mode="median") * 1e3


def gbps(num_bytes: int, us: float) -> float:
    return num_bytes / (us * 1e-6) / 1e9


def vllm_ops():
    try:
        from vllm import _custom_ops

        return _custom_ops
    except ImportError:
        return None


def check(y, ref, what):
    torch.testing.assert_close(y.float(), ref, atol=TOL, rtol=TOL, msg=lambda m: f"{what}: {m}")


def main():
    ops = vllm_ops()
    print(torch.cuda.get_device_name(), "| bf16 | times in us (median, L2 flushed) | GB/s = ideal bytes / time\n")

    for M, N in SHAPES:
        g = torch.Generator(device="cuda").manual_seed(0)
        x = torch.randn(M, N, device="cuda", generator=g).to(DTYPE)
        r = torch.randn(M, N, device="cuda", generator=g).to(DTYPE)
        w = (1 + 0.1 * torch.randn(N, device="cuda", generator=g)).to(DTYPE)
        e = x.element_size()
        bytes_norm = (2 * M * N + N) * e  # read x, write y
        bytes_fused = (4 * M * N + N) * e  # read x, r; write r, y
        ref_norm = rmsnorm_ref_fp32(x, w, EPS)
        ref_fused = rmsnorm_ref_fp32(x.float() + r.float(), w, EPS)

        print(f"== M={M} N={N}")
        print(f"   {'num_warps':>9} | {'rmsnorm':>9} {'GB/s':>6} | {'fused':>9} {'GB/s':>6}")
        best = {}
        for nw in WARPS:
            check(rmsnorm(x, w, EPS, num_warps=nw), ref_norm, f"rmsnorm nw={nw}")
            check(fused_add_rmsnorm(x, r.clone(), w, EPS, num_warps=nw), ref_fused, f"fused nw={nw}")
            t_norm = time_us(lambda: rmsnorm(x, w, EPS, num_warps=nw))
            rr = r.clone()
            t_fused = time_us(lambda: fused_add_rmsnorm(x, rr, w, EPS, num_warps=nw))
            best["norm"] = min(best.get("norm", (1e9, 0)), (t_norm, nw))
            best["fused"] = min(best.get("fused", (1e9, 0)), (t_fused, nw))
            print(f"   {nw:>9} | {t_norm:9.1f} {gbps(bytes_norm, t_norm):6.0f} | "
                  f"{t_fused:9.1f} {gbps(bytes_fused, t_fused):6.0f}")

        # Unfused path: r += x (one torch kernel), then our RMSNorm with its best num_warps.
        rr = r.clone()
        nw_best = best["norm"][1]
        t_unfused = time_us(lambda: rmsnorm(rr.add_(x), w, EPS, num_warps=nw_best))
        line = (f"   best rmsnorm {best['norm'][0]:.1f} (nw={best['norm'][1]}) | best fused {best['fused'][0]:.1f} "
                f"(nw={best['fused'][1]}) | unfused add+norm {t_unfused:.1f}")
        if ops is not None:
            def v_norm():
                out = torch.empty_like(x)
                ops.rms_norm(out, x, w, EPS)
                return out

            xv, rv = x.clone(), r.clone()
            check(v_norm(), ref_norm, "vllm rms_norm")
            t_vn = time_us(v_norm)
            t_vf = time_us(lambda: ops.fused_add_rms_norm(xv, rv, w, EPS))
            line += f" | vLLM norm {t_vn:.1f}, vLLM fused {t_vf:.1f}"
        print(line + "\n")


if __name__ == "__main__":
    main()
