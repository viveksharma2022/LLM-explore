"""Record only 5 decode steps per engine, so the nsys-ui timeline shows nothing else.

    python 06_decode_anatomy/record_for_nsys_ui.py
    nsys-ui logs/decode_anatomy/view_vllm_graph.nsys-rep      (or view_ours, view_vllm_no_graph)
"""

import subprocess
import sys

import torch

from decode_anatomy import ENGINES, LOGS, decode_ours, decode_vllm

FIRST, LAST = 20, 25  # record the decode steps after step 20 up to step 25


class Recorder:
    """The decode loops call sample() after every step: use that to switch the recording on and off."""
    steps = 0

    def sample(self):
        self.steps += 1
        if self.steps == FIRST:
            torch.cuda.profiler.start()
        if self.steps == LAST:
            torch.cuda.profiler.stop()


if __name__ == "__main__":
    if len(sys.argv) > 1:  # the recorded process: run one engine
        engine = sys.argv[1]
        with torch.no_grad():
            if engine == "ours":
                decode_ours(LAST + 2, Recorder())
            else:
                decode_vllm(LAST + 2, Recorder(), graphs=(engine == "vllm_graph"))
    else:
        for engine in ENGINES:
            print(f"recording {engine} ...", flush=True)
            with open(LOGS / f"view_{engine}.log", "w") as log:
                subprocess.run(["nsys", "profile", "--trace=cuda,nvtx", "--cuda-graph-trace=node", "--sample=none",
                                "--cpuctxsw=none", "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                                "--force-overwrite=true", f"--output={LOGS / f'view_{engine}'}",
                                sys.executable, __file__, engine], stdout=log, stderr=log, check=True)
