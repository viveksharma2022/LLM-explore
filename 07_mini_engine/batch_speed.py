"""How many more tokens per second does a batch give?

Every decode step reads the same 988 MB of weights, for 1 user or for 100. So a bigger batch should be almost free,
until the math for all the users takes longer than reading the weights:

    reading the weights               988 MB / 256 GB/s            = 3.86 ms     the same for any number of users
    reading the KV cache, per user    73 columns x 12,288 B        = 0.0035 ms   grows with the number of users
    the math, per user                0.99 GFLOP / 36.9 TFLOP/s    = 0.027 ms    grows with the number of users

    estimate for one step: reading or math, whichever is slower. They meet at about 165 users.
    36.9 TFLOP/s = 24 SMs x 1,024 FLOP per clock x 1.5 GHz, the peak of the tensor cores in bf16.
    Left out: the new tokens themselves. One user's vector is 1,792 B, which is nothing next to 988 MB.

This script measures the real step time for 1, 2, 4, ... users, in our engine (batching.py) and in vLLM.

Built in stages:  1. skeleton (main + empty functions)  2. the checks  3. the function bodies.

    python 07_mini_engine/batch_speed.py
"""

import os
import sys
import time
from pathlib import Path
from statistics import median

import torch

from batching import load, model_step_batch

os.environ.setdefault("GPU_LOCK_GR_MHZ", "1500")  # 1890 MHz does not hold under compute load (50 W power limit)
sys.path.append(str(Path(__file__).resolve().parents[1] / "01_triton_rmsnorm"))
import gpu_clocks

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256]  # users
PROMPT_LEN = 64  # the same for every user: no padding, so only the number of users changes
N_WARMUP = 8  # decode steps to run first and throw away: they include one-time work (allocations, caches)
N_STEPS = 32  # decode steps to time per batch size, after the warm-up


# ======================================= the plan: read main top to bottom =======================================

def main():
    # 0. Timings only count with locked clocks.
    check_clocks()

    # 1. Our engine: generate with 1, 2, 4, ... users and time every decode step. Per batch size:
    #    1 prefill (not timed), N_WARMUP decode steps (thrown away), N_STEPS decode steps (timed -> step_ms).
    ours = measure_ours(BATCH_SIZES)

    # 2. The same for vLLM.
    vllm = measure_vllm(BATCH_SIZES)

    # 3. What the hardware allows at best.
    best = {B: estimate_ms(B) for B in BATCH_SIZES}

    # 4. Can we trust the timings? Ask three questions about every engine and every number of users.
    for engine, runs in [("ours", ours), ("vllm", vllm)]:
        for B in BATCH_SIZES:
            tokens, step_ms = runs[B]
            who = f"{engine} with {B} users"

            # Question 1: did every user get all their tokens?
            # Why: an engine may let some users wait in a queue. Its steps then do less work and look too fast.
            users_served = len(tokens)
            assert users_served == B, f"{who}: only {users_served} users were served"
            tokens_expected = 1 + N_WARMUP + N_STEPS  # 1 from the prefill, then 1 from every decode step
            for user_tokens in tokens:
                assert len(user_tokens) == tokens_expected, f"{who}: a user got {len(user_tokens)} tokens"

            # Question 2: did the steps take about the same time from start to end?
            # Why: we report one number, the median. That is only fair if the engine was warm and nothing slowed it
            # down on the way. So compare the first half of the steps with the second half. Up to 25% apart is fine:
            # the cache has about 20% more columns in the second half, which is real extra work.
            assert len(step_ms) == N_STEPS, f"{who}: the warm-up steps must not be in step_ms"
            half = N_STEPS // 2
            early = median(step_ms[:half])
            late = median(step_ms[half:])
            ratio = max(early, late) / min(early, late)
            assert ratio < 1.25, f"{who}: not steady, {early:.2f} ms early and {late:.2f} ms late"

            # Question 3: is the time possible at all?
            # Why: the CPU only launches the work and does not wait for the GPU by itself. If we stop the clock too
            # early, we time the launch and not the work. A step faster than the hardware allows gives that away.
            fastest = min(step_ms)
            limit = 0.97 * best[B]  # 3% lower, because a little of the weights can stay in the L2 cache
            assert fastest > limit, f"{who}: a step took {fastest:.2f} ms, but the hardware needs {best[B]:.2f} ms"

    # 5. Side by side: step time, and tokens per second = users / step time.
    report(ours, vllm, best)


# ======================================= the pieces =============================================================

def check_clocks():
    """Refuse to run unless the GPU clocks are locked (01_triton_rmsnorm/gpu_clocks.py)."""
    print(f"clocks: {gpu_clocks.require_locked()}")


def make_prompts(B):
    """Random token ids: the model does the same amount of work for any text.

    Args:
        B (int): number of users.

    Returns:
        list[list[int]]: [B][PROMPT_LEN], the same ids in every call, different for every user.
    """
    torch.manual_seed(0)
    return torch.randint(0, 150_000, (B, PROMPT_LEN)).tolist()


def measure_ours(batch_sizes):
    """Time one decode step of batching.py in bf16.

    Args:
        batch_sizes (list[int]): the numbers of users to try.

    Returns:
        dict[int, tuple]: number of users -> (tokens, step_ms)
            tokens (list[list[int]]): [B][1 + N_WARMUP + N_STEPS], the generated token ids of every user.
            step_ms (list[float]): [N_STEPS], the time of every timed decode step in ms. The warm-up is not in here.
    """
    _, _, w = load("")  # the bf16 weights of step 8
    runs = {}
    for B in batch_sizes:
        prompts = torch.tensor(make_prompts(B), device="cuda")
        pad = torch.zeros(B, dtype=torch.long, device="cuda")  # all prompts have the same length: no padding
        empty = torch.empty(B, 2, 0, 64, device="cuda", dtype=torch.bfloat16)
        cache = [[empty, empty] for _ in range(24)]

        # Prefill, not timed. .tolist() copies the tokens to the CPU, so it waits until the GPU is done.
        # Without this wait, the first decode step would also pay for the prefill.
        new_tokens = model_step_batch(prompts, 0, pad, w, cache).argmax(dim=-1)
        steps = [new_tokens.tolist()]  # one list of B tokens per step

        # Decode: time every step, from launching the model to having the new tokens on the CPU.
        step_ms = []
        with gpu_clocks.Monitor(background=False) as clocks:  # stops the script if the clocks moved
            for column in range(PROMPT_LEN, PROMPT_LEN + N_WARMUP + N_STEPS):
                t0 = time.perf_counter()
                new_tokens = model_step_batch(new_tokens[:, None], column, pad, w, cache).argmax(dim=-1)
                steps.append(new_tokens.tolist())  # waits for the GPU
                step_ms.append((time.perf_counter() - t0) * 1e3)
                clocks.sample()  # between two steps, so it is not timed

        tokens = [list(user) for user in zip(*steps)]  # from one list per step to one list per user
        runs[B] = tokens, step_ms[N_WARMUP:]  # throw the warm-up away
        print(f"ours, {B:3} users: {median(step_ms[N_WARMUP:]):6.2f} ms per step")
    return runs


def measure_vllm(batch_sizes):
    """Time one decode step of vLLM in bf16, with the same prompts and the same number of steps.

    Args:
        batch_sizes (list[int]): the numbers of users to try.

    Returns:
        dict[int, tuple]: number of users -> (tokens, step_ms)
            tokens (list[list[int]]): [B][1 + N_WARMUP + N_STEPS], the generated token ids of every user.
            step_ms (list[float]): [N_STEPS], the time of every timed decode step in ms. The warm-up is not in here.
    """
    torch.cuda.empty_cache()  # give the memory of our engine back first
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # run the engine in this process, so we can call its steps
    os.environ["VLLM_LOGGING_LEVEL"] = "ERROR"
    from vllm import LLM, SamplingParams
    engine = LLM("Qwen/Qwen2.5-0.5B-Instruct", dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.78,
                 max_num_seqs=max(batch_sizes),  # let all users run at the same time
                 max_num_batched_tokens=max(batch_sizes) * PROMPT_LEN,  # let all prompts fit into one prefill step
                 enable_prefix_caching=False,  # the same prompts come back for every batch size: do not reuse their KV
                 async_scheduling=False,  # on by default: it would start step n + 1 before step n is done
                 ).llm_engine
    params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=1 + N_WARMUP + N_STEPS,
                            detokenize=False)  # token ids only, as in our engine
    runs = {}
    for B in batch_sizes:
        for user, prompt in enumerate(make_prompts(B)):
            engine.add_request(str(user), {"prompt_token_ids": prompt}, params)
        engine.step()  # prefill, not timed: gives every user the first token

        step_ms = []
        with gpu_clocks.Monitor(background=False) as clocks:  # stops the script if the clocks moved
            for _ in range(N_WARMUP + N_STEPS):
                t0 = time.perf_counter()
                outputs = engine.step()  # schedule, run the model, pick the tokens, copy them to the CPU
                step_ms.append((time.perf_counter() - t0) * 1e3)
                clocks.sample()  # between two steps, so it is not timed
        assert not engine.has_unfinished_requests(), f"vllm, {B} users: some users are not done"

        outputs.sort(key=lambda out: int(out.request_id))  # the last outputs hold all tokens of every user
        tokens = [list(out.outputs[0].token_ids) for out in outputs]
        runs[B] = tokens, step_ms[N_WARMUP:]  # throw the warm-up away
        print(f"vllm, {B:3} users: {median(step_ms[N_WARMUP:]):6.2f} ms per step")
    return runs


def estimate_ms(B):
    """The shortest time one decode step can take: reading memory or doing the math, whichever is slower.

    Args:
        B (int): number of users.

    Returns:
        float: time in ms.
    """
    columns = PROMPT_LEN + N_WARMUP + 1  # cache columns in the first timed step, the one with the least to read: 73
    weight_bytes = 988e6  # the same for any number of users
    cache_bytes = B * columns * 12_288  # every user has their own k and v
    read_ms = (weight_bytes + cache_bytes) / 256e9 * 1e3  # bytes / (bytes per second)
    math_ms = B * 0.988e9 / 36.9e12 * 1e3  # FLOP / (FLOP per second)
    return max(read_ms, math_ms)


def report(ours, vllm, best):
    """Print one row per batch size: step time and tokens per second for ours, vLLM and the estimate.

    Args:
        ours, vllm (dict[int, tuple]): number of users -> (tokens, step_ms), from measure_ours and measure_vllm.
        best (dict[int, float]): number of users -> the shortest possible step in ms, from estimate_ms.
    """
    for engine, runs in [("ours", ours), ("vllm", vllm)]:
        print(f"\n{engine}\n  users   step ms   at best   tokens/s   per user")
        for B, (_, step_ms) in runs.items():
            step = median(step_ms)
            per_user = 1000 / step  # every step gives every user one token; 1000 ms per second
            total = B * per_user
            print(f"  {B:5} {step:9.2f} {best[B]:9.2f} {total:10,.0f} {per_user:10.0f}")


if __name__ == "__main__":
    with torch.no_grad():
        main()
