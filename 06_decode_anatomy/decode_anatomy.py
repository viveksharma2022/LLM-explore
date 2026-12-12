"""Where does the time of one decode step go?

One user, batch 1, Qwen2.5-0.5B in bf16. Each decode step has to read all 988 MB of weights, so at 256 GB/s it takes
at least 3.86 ms (259 tokens/s). This script measures how long a step really takes in three engines and splits it:

    step time = GPU busy (kernels running) + GPU idle (launches, Python, scheduler)

    ours            00_qwen_from_scratch/step8_kv_cache.py, plain PyTorch
    vllm_no_graph   vLLM without CUDA graphs: the same compiled kernels, each launched from the CPU
    vllm_graph      vLLM with its default CUDA graphs: the kernels are recorded once, then replayed

    python 06_decode_anatomy/decode_anatomy.py
"""

import json
import math
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs" / "decode_anatomy"  # not in git
sys.path += [str(ROOT / "00_qwen_from_scratch"), str(ROOT / "01_triton_rmsnorm")]
os.environ.setdefault("GPU_LOCK_GR_MHZ", "1500")  # 1890 MHz does not hold under compute load (50 W power limit)

PROMPT = "The capital of France is"
N_NEW = 64  # generated tokens: 1 from the prefill, 63 from decode steps
WARMUP = 8  # decode steps to skip: the first ones include one-time work (allocations, caches)
ENGINES = ["ours", "vllm_no_graph", "vllm_graph"]
WEIGHT_MB = {"QKV": 49.5, "o_proj": 38.5, "MLP": 627.6, "lm_head": 272.3}  # bf16, all 24 layers; sum = 988
LIMIT_MS = sum(WEIGHT_MB.values()) / 256  # weights per step / DRAM peak of 256 GB/s = 3.86 ms


# ======================================= the plan: read main top to bottom =======================================

def main():
    check_clocks()
    texts = {}

    for engine in ENGINES:
        # 1. Speed, without a profiler (nsys slows down every launch, so its step times can't be trusted).
        tokens, step_ms = run(engine)
        assert len(tokens) == N_NEW and len(step_ms) == N_NEW - 1  # the first token comes from the prefill
        texts[engine] = tokens

        # 2. The same run again under nsys: which kernels ran, and when.
        trace = run_under_nsys(engine)
        steps, kernels = read_trace(trace)
        assert len(steps) == N_NEW - 1  # one "decode" range per decode step
        steps, step_ms = steps[WARMUP:], step_ms[WARMUP:]
        kernels = [k for k in kernels if steps[0][0] <= k[1] <= steps[-1][1]]

        #    Every kernel must start and end inside one step. If an engine works ahead (launches step n + 1 while
        #    step n is still running), this fails, and the split below would be meaningless.
        for name, start, end, _ in kernels:
            assert any(s <= start and end <= e for s, e in steps), f"{engine}: {name} crosses a step boundary"
        #    Are we measuring the engine we think we are? Only vllm_graph may run kernels from CUDA graphs.
        assert any(in_graph for *_, in_graph in kernels) == (engine == "vllm_graph")

        # 3. Split a step into GPU busy and GPU idle, and the busy part into the pieces from lessons 1-8.
        n_kernels, busy_ms, idle_ms = busy_and_idle(steps, kernels, step_ms)
        pieces = group_by_lesson(engine, steps, kernels)
        #    The weights come from DRAM in every step (the 32 MB L2 holds at most 3% of them).
        assert busy_ms > 0.97 * LIMIT_MS, f"{engine}: {busy_ms:.2f} ms is faster than DRAM allows"
        #    The pieces must add up: no kernel lost, none counted twice, no two kernels at the same time.
        assert math.isclose(sum(n for n, _ in pieces.values()), n_kernels, rel_tol=1e-6)
        assert math.isclose(sum(ms for _, ms in pieces.values()), busy_ms, rel_tol=1e-3)

        report(engine, step_ms, n_kernels, busy_ms, idle_ms, pieces)

    # 4. Do the engines write the same text? Ours equals HF (step 8). vLLM runs other kernels, so its bf16 rounding
    #    differs and it may pick another token, but only where our model sees a near-tie (step 8: logits moved by 0.59).
    for engine in ["vllm_no_graph", "vllm_graph"]:
        ours, theirs = texts["ours"], texts[engine]
        same = next((i for i in range(N_NEW) if ours[i] != theirs[i]), N_NEW)
        print(f"{engine}: first {same} of {N_NEW} tokens equal ours")
        if same < N_NEW:
            gap = logit_gap(ours[:same], ours[same], theirs[same])
            print(f"  at token {same} our logits for the two picks are {gap:.3f} apart")
            assert 0 <= gap < 1.0, "not a near-tie: this is a bug, not rounding"


# ======================================= the pieces ==========================================

def check_clocks():
    """Refuse to run unless the GPU clocks are locked (01_triton_rmsnorm/gpu_clocks.py)."""
    import gpu_clocks
    print(f"clocks: {gpu_clocks.require_locked()}")


# --- running an engine ---

def decode_ours(n_new, clocks):
    """Step 8's loop: prefill, then one model_step per token. Each decode step sits in an NVTX range "decode",
    so nsys knows where it starts and ends. -> tokens [n_new], step_ms [n_new - 1] (decode steps only)"""
    from step8_kv_cache import empty_cache, load, model_step
    _, ids, w = load(PROMPT)
    cache = empty_cache()
    tokens, step_ms = [model_step(ids, 0, w, cache).argmax().item()], []  # prefill: gives the first token
    while len(tokens) < n_new:  # no stop at EOS: every engine must do the same amount of work
        t0 = time.perf_counter()
        torch.cuda.nvtx.range_push("decode")
        new_id = torch.tensor(tokens[-1:], device="cuda")
        logits = model_step(new_id, len(ids) + len(tokens) - 1, w, cache)
        tokens.append(logits.argmax().item())  # .item() waits for the GPU, so the step really ends here
        torch.cuda.nvtx.range_pop()
        step_ms.append((time.perf_counter() - t0) * 1e3)
        clocks.sample()  # between steps, so it is not timed
    return tokens, step_ms


def decode_vllm(n_new, clocks, graphs):
    """The same for vLLM: add one greedy request, then call engine.step() once per token, in the same NVTX ranges.
    graphs=False turns CUDA graphs off. -> tokens [n_new], step_ms [n_new - 1]"""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # run the engine in this process, next to our NVTX ranges
    from vllm import LLM, SamplingParams
    # Not enforce_eager: that also turns off torch.compile, so it would change the kernels and not only the launches.
    options = {} if graphs else {"compilation_config": {"cudagraph_mode": "NONE"}}
    engine = LLM("Qwen/Qwen2.5-0.5B-Instruct", dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.78,
                 async_scheduling=False,  # on by default: it would start step n + 1 before step n is done
                 **options).llm_engine
    engine.add_request("0", PROMPT, SamplingParams(temperature=0, max_tokens=n_new, ignore_eos=True))
    engine.step()  # prefill: gives the first token
    step_ms = []
    for _ in range(n_new - 1):
        t0 = time.perf_counter()
        torch.cuda.nvtx.range_push("decode")
        out = engine.step()  # schedule, run the model, sample, detokenize
        torch.cuda.nvtx.range_pop()
        step_ms.append((time.perf_counter() - t0) * 1e3)
        clocks.sample()  # between steps, so it is not timed
    tokens = list(out[0].outputs[0].token_ids)  # the last output holds all generated tokens
    return tokens, step_ms


def child(engine, out):
    """What the new process does: decode with one engine, write tokens and step_ms to the file out.
    Raises ClockChanged if the GPU clocks were off the lock, or throttled, after any step."""
    import gpu_clocks
    with gpu_clocks.Monitor(background=False) as clocks:
        if engine == "ours":
            tokens, step_ms = decode_ours(N_NEW, clocks)
        else:
            tokens, step_ms = decode_vllm(N_NEW, clocks, graphs=(engine == "vllm_graph"))
    print(f"clocks: {clocks.summary}")
    Path(out).write_text(json.dumps([tokens, step_ms]))


def run(engine, name=None, prefix=()):
    """Run one engine in its own process (so each starts with an empty GPU). -> tokens, step_ms
    name: file name for its log and result. prefix: a command to put in front, e.g. the profiler."""
    LOGS.mkdir(parents=True, exist_ok=True)
    out, log = LOGS / f"{name or engine}.json", LOGS / f"{name or engine}.log"
    print(f"running {name or engine} ...", flush=True)
    with open(log, "w") as f:
        done = subprocess.run([*prefix, sys.executable, __file__, "--child", engine, str(out)], stdout=f, stderr=f)
    assert done.returncode == 0, f"{engine} failed, see {log}"
    return json.loads(out.read_text())


def run_under_nsys(engine):
    """The same process under `nsys profile`, exported to SQLite. -> path of the .sqlite file"""
    trace = LOGS / engine
    run(engine, name=f"{engine}_nsys", prefix=[
        "nsys", "profile", "--trace=cuda,nvtx", "--cuda-graph-trace=node",  # node: show each kernel inside a graph
        "--sample=none", "--cpuctxsw=none",  # no CPU profiling: less overhead
        "--export=sqlite", "--force-overwrite=true", f"--output={trace}"])
    return Path(f"{trace}.sqlite")


# --- reading the trace ---

def read_trace(path):
    """-> steps:   [(start_ns, end_ns)], one per "decode" range
          kernels: [(name, start_ns, end_ns, in_graph)], every GPU kernel, in time order"""
    db = sqlite3.connect(path)  # nsys stores each text once, in StringIds, and refers to it by id
    steps = db.execute("""SELECT start, end FROM NVTX_EVENTS LEFT JOIN StringIds ON textId = StringIds.id
                          WHERE coalesce(text, value) = 'decode' ORDER BY start""").fetchall()
    kernels = db.execute("""SELECT value, start, end, graphNodeId IS NOT NULL FROM CUPTI_ACTIVITY_KIND_KERNEL
                            JOIN StringIds ON demangledName = StringIds.id ORDER BY start""").fetchall()
    return steps, kernels


def busy_and_idle(steps, kernels, step_ms):
    """Mean over the decode steps (means add up, medians don't).
    -> kernels per step, ms with a kernel running, ms with none running

    busy comes from the nsys trace, but the step time from the plain run: nsys slows down every launch, and that
    extra time is not the engine's. Assumes that nsys leaves the run time of the kernels themselves unchanged."""
    busy_ns, last_end = 0, 0
    for _, start, end, _ in kernels:  # in time order; time covered by two kernels counts once
        busy_ns += max(0, end - max(start, last_end))
        last_end = max(last_end, end)
    busy_ms = busy_ns / len(steps) / 1e6
    return len(kernels) / len(steps), busy_ms, sum(step_ms) / len(step_ms) - busy_ms


# Names alone don't identify the kernels (every matrix x vector product is the same "gemvx" kernel), but every step runs
# them in the same order. So: how many kernels each piece runs, in order, (before the layers, in each layer, after them).
VLLM_BEFORE, VLLM_AFTER = [("engine", 7)], [("norm + add", 1), ("engine", 1), ("lm_head", 1), ("engine", 7)]
ORDER = {
    "ours": ([("RoPE", 8), ("embedding", 1)],  # the cos/sin tables are rebuilt in every step
             [("norm + add", 8), ("QKV", 3), ("RoPE", 10), ("KV cache", 2), ("attention", 11), ("o_proj", 1),
              ("norm + add", 9), ("MLP", 5), ("norm + add", 1)],
             [("norm + add", 8), ("lm_head", 1), ("engine", 1)]),  # engine: here only the argmax
    "vllm_no_graph": (VLLM_BEFORE, [("norm + add", 1), ("QKV", 1), ("RoPE", 2), ("KV cache", 1), ("attention", 1),
                                    ("o_proj", 1), ("norm + add", 1), ("MLP", 3)], VLLM_AFTER),
    "vllm_graph": (VLLM_BEFORE, [("norm + add", 1), ("QKV", 1), ("RoPE", 2), ("KV cache", 1), ("attention", 2),
                                 ("o_proj", 1), ("norm + add", 1), ("MLP", 3)], VLLM_AFTER),
}
# Landmarks: kernels whose name does identify them. They must land in the right piece, or ORDER is wrong.
LANDMARKS = {"rms_norm": "norm + add", "rsqrt": "norm + add", "neg_kernel": "RoPE", "index_select_mul": "RoPE",
             "reshape_and_cache": "KV cache", "flash_fwd": "attention", "softmax": "attention", "silu": "MLP",
             "gemm_bf16_32x32_128x1": "lm_head", "ArgMax": "engine", "gumbel": "engine"}


def group_by_lesson(engine, steps, kernels):
    """Assign each kernel to a piece of the model we built, by its place in the step (see ORDER).
    -> {piece: (kernels per step, ms per step)}"""
    before, layer, after = ORDER[engine]
    order = [piece for piece, n in before + 24 * layer + after for _ in range(n)]
    pieces = {piece: (0, 0.0) for piece in order}
    for s, e in steps:
        in_step = [k for k in kernels if s <= k[1] <= e]
        # When a request outgrows its KV-cache block (64 tokens), vLLM first writes the new block into its block table.
        new_block = sum("_apply_write_kernel" in k[0] for k in in_step)
        assert len(in_step) == new_block + len(order), f"{engine}: {len(in_step)} kernels, ORDER has {len(order)}"
        for piece, (name, start, end, _) in zip(new_block * ["engine"] + order, in_step):
            for landmark, right_piece in LANDMARKS.items():
                assert landmark not in name or piece == right_piece, f"{engine}: {name} landed in {piece}"
            n, ms = pieces[piece]
            pieces[piece] = (n + 1 / len(steps), ms + (end - start) / 1e6 / len(steps))
    return pieces


def logit_gap(prefix, a, b):
    """Step 7's model on PROMPT + prefix. -> logit of token a minus logit of token b for the next position"""
    from step7_full_model import model
    from step8_kv_cache import load
    _, ids, w = load(PROMPT)
    ids = torch.cat([ids, torch.tensor(prefix, device="cuda")])
    logits = model(ids, w["embed"], w["layers"], w["final_norm"])[-1]
    return (logits[a] - logits[b]).item()


def report(engine, step_ms, n_kernels, busy_ms, idle_ms, pieces):
    """Print one engine: tokens/s and % of the 259 tokens/s limit, kernels per step, busy vs idle, and the pieces."""
    step = sum(step_ms) / len(step_ms)
    print(f"\n{engine}: {step:.2f} ms per step = {1e3 / step:.0f} tokens/s, {LIMIT_MS / step:.0%} of the DRAM limit")
    print(f"  GPU busy {busy_ms:.2f} ms ({busy_ms / step:.0%}), idle {idle_ms:.2f} ms ({idle_ms / step:.0%}), "
          f"{n_kernels:.0f} kernels")
    for piece, (n, ms) in sorted(pieces.items(), key=lambda item: -item[1][1]):
        rate = f"{WEIGHT_MB[piece] / ms:4.0f} GB/s" if piece in WEIGHT_MB else ""  # MB per ms = GB/s
        print(f"    {piece:<11}{n:5.0f} kernels {ms:6.2f} ms  {rate}")
    print(flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        if sys.argv[1:2] == ["--child"]:
            child(*sys.argv[2:])
        else:
            main()
