"""What grows in a vLLM decode step when more users join? Hardware counters for 1 to 256 users.

batch_speed.py measures how long a step takes. This script counts what the GPU does in it, with NVIDIA's profiler ncu:

    GB read       bytes read from GPU memory: L2 read misses x 32 B
    GFLOP         bf16 operations done by the tensor cores, including padding of small matrices
    SMs active    time with at least one warp in flight, average over the 24 SMs
    tensor %      how busy the tensor pipe is while the SMs are active, as % of its peak (1,024 FLOP per clock and SM)

One step is one ncu range: the script switches the profiler on before engine.step() and off after it. ncu cannot collect
all counters at once, so it runs the whole script once per group of counters.

    ./07_mini_engine/profile_batch.sh                        runs this script under ncu, then prints the table
    python 07_mini_engine/profile_batch.py --report X.csv    prints the table of an earlier run
"""

import argparse
import csv
import os
from statistics import median

import torch

from batch_speed import PROMPT_LEN, gpu_clocks, make_prompts

USERS = [1, 4, 16, 64, 128, 256]
N_WARMUP = 3  # decode steps before the first profiled one
N_STEPS = 3  # profiled decode steps per number of users

READ_MISSES = "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum"
TENSOR_OPS = "sm__ops_path_tensor_src_bf16_dst_fp32.sum"
SM_ACTIVE = "sm__cycles_active.avg"
TENSOR_BUSY = "sm__pipe_tensor_op_hmma_cycles_active_v2.avg.pct_of_peak_sustained_active"


def run_steps():
    """Run vLLM for every number of users and mark N_STEPS decode steps as profiler ranges."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # run the engine in this process, so we can call its steps
    os.environ["VLLM_LOGGING_LEVEL"] = "ERROR"
    from vllm import LLM, SamplingParams
    engine = LLM("Qwen/Qwen2.5-0.5B-Instruct", dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.78,
                 max_num_seqs=max(USERS), max_num_batched_tokens=max(USERS) * PROMPT_LEN,
                 enable_prefix_caching=False, async_scheduling=False).llm_engine  # the same settings as batch_speed.py
    params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=1 + N_WARMUP + N_STEPS, detokenize=False)
    profiler = torch.cuda.cudart()

    with gpu_clocks.Monitor(background=True):  # stops the script if the clocks moved
        for B in USERS:
            for user, prompt in enumerate(make_prompts(B)):
                engine.add_request(f"{B}-{user}", {"prompt_token_ids": prompt}, params)
            engine.step()  # prefill, not profiled
            for _ in range(N_WARMUP):
                engine.step()
            for _ in range(N_STEPS):
                torch.cuda.synchronize()
                profiler.cudaProfilerStart()
                engine.step()
                torch.cuda.synchronize()
                profiler.cudaProfilerStop()
            assert not engine.has_unfinished_requests(), f"{B} users: some users are not done"


def report(path):
    """Print one row per number of users: the median of its N_STEPS ranges.

    Args:
        path (str): the csv that ncu wrote, one line per range, in the order of run_steps.
    """
    with open(path) as file:
        ranges = [row for row in csv.DictReader(file) if row["ID"].strip().isdigit()]  # skips the line with the units
    assert len(ranges) == len(USERS) * N_STEPS, f"{len(ranges)} ranges in {path}"

    print("users   GB read    GFLOP   SMs active   tensor %")
    for i, B in enumerate(USERS):
        steps = ranges[i * N_STEPS: (i + 1) * N_STEPS]
        misses, ops, cycles, busy = [median(float(step[name].replace(",", "")) for step in steps)
                                     for name in (READ_MISSES, TENSOR_OPS, SM_ACTIVE, TENSOR_BUSY)]
        active_ms = cycles / (gpu_clocks.GR_MHZ * 1e3)  # cycles / (cycles per ms)
        print(f"{B:5} {misses * 32 / 1e9:9.3f} {ops / 1e9:8.1f} {active_ms:9.1f} ms {busy:9.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", metavar="CSV")
    args = parser.parse_args()
    if args.report:
        report(args.report)
    else:
        run_steps()
