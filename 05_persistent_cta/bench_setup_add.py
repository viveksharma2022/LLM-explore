"""Persistent vs normal CTAs when every CTA has setup work: y = (x + r) * gamma, [16384, 4096] bf16.
Run test_setup_add.py first.

Setup per CTA: load gamma (4096 values) into shared memory + `setup_iters` dependent FMAs per entry (no value change).
For each setup size: median time of each mode (L2 cleaned before every call), and the model

    extra time of normal mode ~ (CTAs_normal - CTAs_persistent) x hidden x setup_iters / FMA rate
    FMA rate = SMs x 128 FP32 lanes x locked graphics clock (gpu_clocks.GR_MHZ)

The sweep runs twice, ascending and descending, so order effects would show up as a difference between the passes.
GPU clocks must be locked (root README). This kernel is compute-heavy at large setup sizes: at 1890 MHz it hit
the laptop's 50 W power limit (clock fell to ~1665 MHz), so lock a clock it can hold and tell the script, e.g.
    sudo nvidia-smi -lgc 1500,1500 && GPU_LOCK_GR_MHZ=1500 python bench_setup_add.py

    python bench_setup_add.py     -> results/setup_add_<gpu>.csv
"""

import csv
import statistics
import sys
from pathlib import Path

import torch

from setup_add import SMS, persistent_grid, setup_add_normal, setup_add_persistent

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_triton_rmsnorm"))
import gpu_clocks  # noqa: E402

TOKENS, HIDDEN, REPS = 16384, 4096, 30
ITERS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256]
RESULTS = Path(__file__).resolve().parent / "results"
GPU = torch.cuda.get_device_name().replace(" ", "_")


def time_us(fn, flush):
    out = []
    for _ in range(REPS):
        flush()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        out.append(s.elapsed_time(e) * 1e3)
    return statistics.median(out)


def main():
    print(f"clocks: {gpu_clocks.require_locked()}")
    monitor = gpu_clocks.Monitor(background=False).start()
    buf = torch.empty(256 * 2**20 // 4, device="cuda")
    flush = lambda: buf.sum()  # noqa: E731
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(TOKENS, HIDDEN, device="cuda", generator=g).bfloat16()
    r = torch.randn(TOKENS, HIDDEN, device="cuda", generator=g).bfloat16()
    gamma = (1 + 0.1 * torch.randn(HIDDEN, device="cuda", generator=g)).bfloat16()
    ctas_normal, ctas_pers = x.numel() // 2048, persistent_grid()
    fma_rate = SMS * 128 * gpu_clocks.GR_MHZ * 1e6  # FMA/s at the locked graphics clock
    for it in ITERS:  # warmup every configuration
        setup_add_normal(x, r, gamma, it), setup_add_persistent(x, r, gamma, it)
    torch.cuda.synchronize()

    res = {}
    for pass_ in ("ascending", "descending"):
        for it in (ITERS if pass_ == "ascending" else ITERS[::-1]):
            tn = time_us(lambda: setup_add_normal(x, r, gamma, it), flush)
            tp = time_us(lambda: setup_add_persistent(x, r, gamma, it), flush)
            monitor.sample()
            res.setdefault(it, []).append((tn, tp))
    print(f"[{TOKENS}, {HIDDEN}] bf16: normal {ctas_normal} CTAs, persistent {ctas_pers} CTAs; "
          f"FMA rate {fma_rate / 1e12:.2f} T/s\n")
    rows = []
    for it in ITERS:
        (tn1, tp1), (tn2, tp2) = res[it]
        tn, tp = (tn1 + tn2) / 2, (tp1 + tp2) / 2
        model_extra = (ctas_normal - ctas_pers) * HIDDEN * it / fma_rate * 1e6
        rows.append({"setup_iters": it, "normal_us": round(tn, 1), "persistent_us": round(tp, 1),
                     "speedup": round(tn / tp, 3), "normal_pass1_us": round(tn1, 1), "normal_pass2_us": round(tn2, 1),
                     "persistent_pass1_us": round(tp1, 1), "persistent_pass2_us": round(tp2, 1),
                     "measured_extra_us": round(tn - tp, 1), "model_extra_us": round(model_extra, 1)})
        print(f"setup_iters {it:>4}: normal {tn:8.1f} us ({tn1:.0f}/{tn2:.0f})  persistent {tp:7.1f} us "
              f"({tp1:.0f}/{tp2:.0f})  {tn / tp:5.2f}x   extra {tn - tp:7.1f} us vs model {model_extra:7.1f} us")
    print(f"clocks: {monitor.stop()}")
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"setup_add_{GPU}_{gpu_clocks.GR_MHZ}MHz.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
