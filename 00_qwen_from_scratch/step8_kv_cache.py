"""Step 8: generate text with a KV cache.

Generation is a loop: run the model, take the argmax of the last row (greedy), append that token, run again.
A token's k and v never change once computed (causal mask), so we keep them in a cache and each new step
runs only the new token.

Built in stages:  1. skeleton (main + empty functions)  2. the checks  3. the function bodies.

    python 00_qwen_from_scratch/step8_kv_cache.py ["any text"] [new tokens]
"""

import math
import sys

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from step2_rmsnorm import rmsnorm_hf_order
from step3_mlp import mlp
from step6_rope import apply_rope, rope_tables
from step7_full_model import NAMES, model

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
EOS = [151645, 151643]  # generation_config.json: <|im_end|>, <|endoftext|>
WEIGHT_BYTES = 988e6  # all weights in bf16 (step 7): read once per decode step


# ======================================= the plan: read main top to bottom =======================================

def main(text, n_new):
    tok, ids, w = load(text)  # tokenizer, prompt ids [T], all weights (embedding, 24 layers, final norm)
    T = len(ids)

    # 1. Ours: prefill the prompt once, then decode one token per step, keeping every k and v in the cache.
    tokens, logits, cache = generate_with_cache(ids, w, n_new)
    print(f'prompt: "{text}"\nours, KV cache: {tok.decode(tokens)!r}\n')

    # 2. The reference: Hugging Face generate(), greedy. HF runs the same math with the same matrix shapes
    #    (prefill [T, 896], then [1, 896] per step), so tokens AND logits must match exactly.
    hf_tokens, hf_logits = generate_hf(ids, n_new)
    assert tokens == hf_tokens, f"tokens differ from HF: {tok.decode(hf_tokens)!r}"
    for step, (ours, ref) in enumerate(zip(logits, hf_logits)):
        torch.testing.assert_close(ours, ref, atol=0, rtol=0, msg=f"step {step}: logits differ from HF")
    print(f"tokens and logits  ours vs HF: identical at all {len(tokens)} steps")

    # 3. Without a cache. Step 0 is the prefill: the same matmuls on the same T rows -> bit-exact.
    #    Later steps: the same math, but [T, 896] matmuls instead of [1, 896] -> other bf16 rounding -> small diffs.
    nc_logits = logits_without_cache(ids, tokens, w)
    torch.testing.assert_close(nc_logits[0], logits[0], atol=0, rtol=0)
    diffs = [(a.float() - b.float()).abs().max().item() for a, b in zip(nc_logits, logits)]
    assert max(diffs) < 1.0  # measured: up to 0.59, on top logits of about 15-22
    print(f"without cache: step 0 bit-exact, later steps differ by up to {max(diffs):.3f} (rounding only)")

    # 4. The cache: per layer, k and v of shape [2 kv heads, positions, 64].
    #    The last generated token was never run through the model (no step needed its k, v yet),
    #    so the cache holds prompt + generated - 1 positions.
    L = T + len(tokens) - 1
    assert len(cache) == 24
    assert all(k.shape == (2, L, 64) and v.shape == (2, L, 64) for k, v in cache)
    bytes_per_token = sum(k.numel() + v.numel() for k, v in cache) * 2 // L
    assert bytes_per_token == 2 * 24 * 2 * 64 * 2  # (k, v) x layers x kv heads x head_dim x bf16 = 12,288 B
    report_cache(cache)


# ======================================= the pieces (stage 3 fills these in) =====================================

def load(text):
    """-> tok, ids [T] on the GPU, w = {"embed": [151936, 896], "layers": 24 dicts as in step 7, "final_norm": [896]}"""
    path = snapshot_download(MODEL, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    ids = tok(text, return_tensors="pt").input_ids[0].cuda()
    with safe_open(f"{path}/model.safetensors", "pt", device="cuda") as f:  # same weights as step 7
        w = {"embed": f.get_tensor("model.embed_tokens.weight"),
             "final_norm": f.get_tensor("model.norm.weight"),
             "layers": [{short: f.get_tensor(f"model.layers.{i}.{name}") for short, name in NAMES.items()}
                        for i in range(24)]}
    return tok, ids, w


def empty_cache():
    """-> per layer [k, v], each [2 kv heads, 0 positions, 64]. Grows by one position per generated token."""
    empty = torch.empty(2, 0, 64, device="cuda", dtype=torch.bfloat16)
    return [[empty, empty] for _ in range(24)]  # a list, not a tuple: growing the cache replaces k and v


def attention_cached(h, lw, cos, sin, kv):
    """Step 5's attention for the NEW tokens only.
    h [T_new, 896] normalized stream; lw one layer's weights; cos, sin for the new positions; kv this layer's cache.
    Appends the new k, v to kv, then the new q attends over ALL cached positions. -> [T_new, 896]"""
    T = h.shape[0]  # new tokens: the prompt length in prefill, 1 in decode
    q = F.linear(h, lw["wq"], lw["bq"]).view(T, 14, 64).transpose(0, 1)  # [14, T, 64]
    k = F.linear(h, lw["wk"], lw["bk"]).view(T, 2, 64).transpose(0, 1)  # [2, T, 64]
    v = F.linear(h, lw["wv"], lw["bv"]).view(T, 2, 64).transpose(0, 1)  # [2, T, 64]
    q, k = apply_rope(q[None], k[None], cos, sin)  # rotate by the NEW tokens' positions
    q, k = q[0], k[0]

    # NEW: store the new k, v; from here on use every position so far
    kv[0] = torch.cat([kv[0], k], dim=1)  # [2, L, 64], L = cached + new
    kv[1] = torch.cat([kv[1], v], dim=1)
    k, v = kv[0], kv[1]
    L = k.shape[1]

    # from here: step 5, with q having T rows and k, v having L rows
    k = k.repeat_interleave(7, dim=0)  # GQA: [14, L, 64]
    v = v.repeat_interleave(7, dim=0)
    s = (q @ k.transpose(1, 2)) * (1 / math.sqrt(64))  # [14, T, L]
    # NEW mask: new token i sits at position L - T + i and may see positions 0 .. L - T + i
    s = s + torch.full((T, L), torch.finfo(h.dtype).min, device=h.device, dtype=h.dtype).triu(L - T + 1)
    p = torch.softmax(s, dim=-1, dtype=torch.float32).to(h.dtype)
    o = (p @ v).transpose(0, 1).reshape(T, 896)  # [T, 896]
    return F.linear(o, lw["wo"])


def model_step(new_ids, start, w, cache):
    """Step 7's model for the new tokens only (positions start .. start + T_new - 1), using and filling the cache.
    Prefill: new_ids = the whole prompt, start = 0.  Decode: new_ids = one token, start = tokens so far.
    -> logits of the last new token [151936]"""
    cos, sin = rope_tables(start + len(new_ids))
    cos, sin = cos[:, start:], sin[:, start:]  # NEW: angles for the new positions only
    x = w["embed"][new_ids]  # [T_new, 896]
    for lw, kv in zip(w["layers"], cache):  # as step 6's layer, with attention_cached
        x = x + attention_cached(rmsnorm_hf_order(x, lw["in_norm"]), lw, cos, sin, kv)
        out, _, _ = mlp(rmsnorm_hf_order(x, lw["post_norm"]), lw["gate"], lw["up"], lw["down"])
        x = x + out
    h = rmsnorm_hf_order(x[-1:], w["final_norm"])  # NEW: final norm + lm_head only for the last token
    return (h @ w["embed"].T)[0]


def generate_with_cache(ids, w, n_new):
    """Greedy loop: model_step on the prompt, then on each new token. Stops after n_new tokens or at EOS.
    -> tokens (list of ids), logits (one [151936] per generated token), cache"""
    cache = empty_cache()
    step_logits = model_step(ids, 0, w, cache)  # prefill: the whole prompt, positions 0 .. T-1
    tokens, logits = [], []
    while True:
        nxt = step_logits.argmax()  # greedy: the highest score wins
        tokens.append(nxt.item())
        logits.append(step_logits)
        if len(tokens) == n_new or tokens[-1] in EOS:
            return tokens, logits, cache
        position = len(ids) + len(tokens) - 1  # where the new token sits in the sequence
        step_logits = model_step(nxt[None], position, w, cache)  # decode: one token


def generate_hf(ids, n_new):
    """HF generate() with greedy decoding (eager attention). -> tokens (list of ids), logits (one per token)"""
    path = snapshot_download(MODEL, local_files_only=True)
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="eager").cuda()
    # This model's generation_config.json sets repetition_penalty 1.1 (and sampling settings). HF applies the
    # penalty even without sampling, so switch everything off for pure greedy decoding.
    r = hf.generate(ids[None], attention_mask=torch.ones_like(ids[None]), max_new_tokens=n_new, do_sample=False,
                    repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
                    output_logits=True, return_dict_in_generate=True)
    tokens = r.sequences[0, len(ids):].tolist()  # drop the prompt
    # one [1, 151936] per step. generate() returns fp32 copies of the bf16 logits: casting back loses nothing.
    logits = [step[0].bfloat16() for step in r.logits]
    return tokens, logits


def logits_without_cache(ids, tokens, w):
    """For each generated token, step 7's model on prompt + tokens so far (no cache). -> logits (one per token)"""
    seq = torch.cat([ids, torch.tensor(tokens, device=ids.device)])
    logits = []
    for step in range(len(tokens)):
        all_rows = model(seq[: len(ids) + step], w["embed"], w["layers"], w["final_norm"])  # the whole sequence again
        logits.append(all_rows[-1])
    return logits


def report_cache(cache):
    """Print the cache's shape and bytes per token, and what one decode step reads."""
    L = cache[0][0].shape[1]
    total = sum(k.numel() + v.numel() for k, v in cache) * 2  # bf16 = 2 B
    per_token = total // L
    print(f"\nKV cache: {len(cache)} layers x (k, v) of shape {tuple(cache[0][0].shape)} = {total:,} B for {L} positions")
    print(f"  per token: {per_token:,} B = 2 (k, v) x 24 layers x 2 kv heads x 64 x 2 B")
    print(f"one decode step reads the weights ({WEIGHT_BYTES / 1e6:.0f} MB) + the whole cache ({total / 1e6:.2f} MB now)")
    print(f"  the cache weighs as much as the weights at {WEIGHT_BYTES / per_token:,.0f} cached tokens "
          f"(e.g. 20 users x 4,000 tokens)")


if __name__ == "__main__":
    with torch.no_grad():
        main(sys.argv[1] if len(sys.argv) > 1 else "The capital of France is",
             int(sys.argv[2]) if len(sys.argv) > 2 else 30)
