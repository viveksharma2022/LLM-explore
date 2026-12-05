"""Locked GPU clocks are the baseline for every timing and profile in this folder.

A laptop GPU changes its clocks with load, power source and temperature (measured on the RTX 4060 Laptop: the memory
clock fell from 8001 to 7001 MHz after ~2 s of load on the balanced power profile or on battery). Timings taken across
such changes are not comparable. So every measuring script:
    1. require_locked()   checks the clocks under load before it starts, and exits if they are not the locked values
    2. Monitor            records clock samples while it measures and raises at the end if any sample was off the
                          locked values or showed power/thermal throttling. Two modes:
       Monitor(background=True)   a thread samples every 20 ms: for ncu profiling scripts (counters, not time)
       Monitor(background=False)  the script calls .sample() between timed batches, outside the timed region. Used
                                  by the timing scripts: background sampling widened the run-to-run spread of
                                  1-512-token speedups (measured: 256 tokens 1.075-1.077 without it, 0.978-1.103
                                  with it). A clock dip shorter than one timed batch (40 calls) can go unseen.

One-time setup per boot (needs root; redo the memory lock after switching between battery and AC, which dropped it):

    sudo nvidia-smi -lgc 1890,1890      # graphics clock (CUDA's reported clock rate for this GPU)
    sudo nvidia-smi -lmc 8001,8001      # memory clock (16 Gbps GDDR6, 256 GB/s)
    # laptop: on AC power, power profile "performance"
    sudo nvidia-smi -rgc && sudo nvidia-smi -rmc   # undo

Override the expected values with GPU_LOCK_GR_MHZ / GPU_LOCK_MEM_MHZ.
"""

import os
import threading
import time

import pynvml
import torch

GR_MHZ = int(os.environ.get("GPU_LOCK_GR_MHZ", 1890))
MEM_MHZ = int(os.environ.get("GPU_LOCK_MEM_MHZ", 8001))
INTERVAL_S = 0.02
# Clock event reasons that mean the GPU was slowed down. GPU idle (0x1) is fine: the locked clocks hold when idle.
THROTTLE = {
    pynvml.nvmlClocksEventReasonSwPowerCap: "SW power cap",
    pynvml.nvmlClocksEventReasonHwSlowdown: "HW slowdown",
    pynvml.nvmlClocksEventReasonSwThermalSlowdown: "SW thermal slowdown",
    pynvml.nvmlClocksEventReasonHwThermalSlowdown: "HW thermal slowdown",
    pynvml.nvmlClocksEventReasonHwPowerBrakeSlowdown: "HW power brake",
}

pynvml.nvmlInit()
_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())


def read():
    """(graphics MHz, memory MHz, list of active throttle reasons), read from NVML right now."""
    gr = pynvml.nvmlDeviceGetClockInfo(_HANDLE, pynvml.NVML_CLOCK_GRAPHICS)
    mem = pynvml.nvmlDeviceGetClockInfo(_HANDLE, pynvml.NVML_CLOCK_MEM)
    mask = pynvml.nvmlDeviceGetCurrentClocksEventReasons(_HANDLE)
    return gr, mem, [name for bit, name in THROTTLE.items() if mask & bit]


def _ok(sample):
    gr, mem, throttled = sample
    return (gr, mem) == (GR_MHZ, MEM_MHZ) and not throttled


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
    sample = read()
    torch.cuda.synchronize()
    return sample


def require_locked():
    """Exit with instructions unless the clocks are locked at GR_MHZ / MEM_MHZ and not throttled. Returns a label."""
    sample = _under_load()
    if not _ok(sample):
        gr, mem, throttled = sample
        raise SystemExit(f"GPU clocks not locked: graphics {gr} MHz, memory {mem} MHz, throttling {throttled or 'none'} "
                         f"(expected {GR_MHZ}/{MEM_MHZ} MHz). See gpu_clocks.py for the one-time setup.")
    return f"{GR_MHZ}/{MEM_MHZ} MHz"


class ClockChanged(RuntimeError):
    pass


class Monitor:
    """Samples the clocks every INTERVAL_S while the `with` block runs; raises ClockChanged at the end if any sample was
    off the locked clocks or throttled. `summary` describes what was seen (for logs and CSVs)."""

    def __init__(self, background=True, interval_s=INTERVAL_S):
        self.background, self.interval_s = background, interval_s
        self._t0 = time.perf_counter()
        self.samples, self.bad = 0, []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def sample(self):
        """Read the clocks once and record the result (call between timed batches when background=False)."""
        s = read()
        self.samples += 1
        if not _ok(s):
            self.bad.append((round(time.perf_counter() - self._t0, 3), *s))

    def _run(self):
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.interval_s)

    def start(self):
        self._t0 = time.perf_counter()
        self.sample()
        if self.background:
            self._thread.start()
        return self

    def stop(self):
        """Stop sampling; raise ClockChanged if any sample was off. Returns the summary."""
        self.__exit__(None, None, None)
        return self.summary

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self.background:
            self._thread.join()
        else:
            self.sample()
        if exc_type is None and self.bad:
            first = self.bad[0]
            raise ClockChanged(f"clocks left {GR_MHZ}/{MEM_MHZ} MHz in {len(self.bad)} of {self.samples} samples; first "
                               f"at {first[0]} s: graphics {first[1]} MHz, memory {first[2]} MHz, throttling "
                               f"{first[3] or 'none'}. Results discarded: rerun after fixing the lock (see gpu_clocks.py).")
        return False

    @property
    def summary(self):
        how = f"every {self.interval_s * 1e3:.0f} ms" if self.background else "between timed batches"
        return f"{GR_MHZ}/{MEM_MHZ} MHz, {self.samples} samples {how}, {len(self.bad)} off"
