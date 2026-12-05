"""Locked GPU clocks are the baseline for every timing and profile in this folder.

A laptop GPU changes its clocks with load, power source and temperature (measured on the RTX 4060 Laptop: the memory
clock fell from 8001 to 7001 MHz after ~2 s of load on the balanced power profile or on battery). Timings taken across
such changes are not comparable, so scripts call require_locked() before measuring and check_unchanged() after.

One-time setup per boot (needs root; also redo it after switching between battery and AC, which can drop the lock):

    sudo nvidia-smi -lgc 1890,1890      # graphics clock (CUDA's reported clock rate for this GPU)
    sudo nvidia-smi -lmc 8001,8001      # memory clock (16 Gbps GDDR6, 256 GB/s)
    # laptop: on AC power, power profile "performance"
    sudo nvidia-smi -rgc && sudo nvidia-smi -rmc   # undo

Override the expected values with GPU_LOCK_GR_MHZ / GPU_LOCK_MEM_MHZ.
"""

import os
import subprocess
import time

import torch

GR_MHZ = int(os.environ.get("GPU_LOCK_GR_MHZ", 1890))
MEM_MHZ = int(os.environ.get("GPU_LOCK_MEM_MHZ", 8001))
QUERY = "clocks.gr,clocks.mem,clocks_event_reasons.sw_power_cap,clocks_event_reasons.sw_thermal_slowdown"


def read():
    """(graphics MHz, memory MHz, throttled?) as reported by nvidia-smi right now."""
    out = subprocess.run(["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout.strip().split(",")
    gr, mem, cap, therm = (s.strip() for s in out)
    return int(gr), int(mem), cap == "Active" or therm == "Active"


def _under_load(seconds=0.5):
    """Clocks sampled while the GPU streams memory, so idle down-clocking cannot hide or fake a lock."""
    x = torch.empty(32 * 2**20, device="cuda")
    t0 = time.time()
    while time.time() - t0 < seconds:
        for _ in range(20):
            x.add_(1.0)
        torch.cuda.synchronize()
    for _ in range(20):
        x.add_(1.0)
    clocks = read()
    torch.cuda.synchronize()
    return clocks


def require_locked():
    """Exit with instructions unless the clocks are locked at GR_MHZ / MEM_MHZ and not throttled. Returns a label."""
    gr, mem, throttled = _under_load()
    if (gr, mem) != (GR_MHZ, MEM_MHZ) or throttled:
        raise SystemExit(f"GPU clocks not locked: graphics {gr} MHz, memory {mem} MHz, throttled={throttled} "
                         f"(expected {GR_MHZ}/{MEM_MHZ} MHz). See gpu_clocks.py for the one-time setup.")
    return f"{gr}/{mem} MHz"


def check_unchanged():
    """Call after measuring: fail loudly if the clocks moved during the run."""
    return require_locked()
