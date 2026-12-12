"""Mini-engine, part 1: generate for several users at once (a static batch).

With one user, every decode step reads 988 MB of weights to produce one token. With B users in a batch the same read
produces B tokens. The prompts have different lengths, so the short ones are padded on the left:

    "The capital of France is"    The  capital  of     France  is        pad 0    positions 0 1 2 3 4
    "The GPU is fast"             PAD  The      GPU    is      fast      pad 1    positions - 0 1 2 3
    "Hello"                       PAD  PAD      PAD    PAD     Hello     pad 4    positions - - - - 0

Padding on the left puts every prompt's last token in the same column, so every user's next token goes into the same
new column. A column is a place in the cache and in the mask; a position is a place in the user's own text, for RoPE:
  - attention must never look at pad columns: the mask hides them
  - position = column - pad, so every user's text starts at position 0, exactly as if they were alone

Matrix sizes, from one token to a batch. T = new tokens per user (the padded prompt in prefill, 1 in decode),
L = columns in the cache so far, B = users:

                          one token    one user       batch             weights, shared by all     MB per step, bf16
    stream x              [896]        [T, 896]       [B, T, 896]
    q  (14 heads x 64)    [14, 64]     [14, T, 64]    [B, 14, T, 64]    896 -> 896
    k, v (2 heads x 64)   [2, 64]      [2, T, 64]     [B, 2, T, 64]     896 -> 128, each              49.6 (with q)
    k, v in the cache     -            [2, L, 64]     [B, 2, L, 64]     none: read from the cache
    scores, q @ k         [14, L]      [14, T, L]     [B, 14, T, L]     none
    mask                  [L]          [T, L]         [B, 1, T, L]      none
    attention output      [896]        [T, 896]       [B, T, 896]       896 -> 896                    38.5
    inside the MLP        [4864]       [T, 4864]      [B, T, 4864]      896 -> 4864 twice, -> 896    627.6
    logits, last column   [151936]     [151936]       [B, 151936]       896 -> 151936                272.3
                                                                                                     -----
    Only the data gets T and B, never the weights: one step reads 988 MB of weights for any B.       988.0
    The cache does grow with B: 12,288 B x L columns x B users.

The matrix multiplications, in order. In every A @ B the two inner sizes must match, and they disappear:

    attention, in each of the 24 layers
      x [B, T, 896]       @  Wq [896, 896]         ->  [B, T, 896]       cut into 14 heads     ->  q [B, 14, T, 64]
      x [B, T, 896]       @  Wk [896, 128]         ->  [B, T, 128]       cut into 2 heads      ->  k [B, 2, T, 64]
      x [B, T, 896]       @  Wv [896, 128]         ->  [B, T, 128]       cut into 2 heads      ->  v [B, 2, T, 64]
      k, v                append to the cache      ->  [B, 2, L, 64]     use each head 7 times ->  [B, 14, L, 64]
      q [B, 14, T, 64]    @  k^T [B, 14, 64, L]    ->  [B, 14, T, L]     + mask, softmax       ->  p [B, 14, T, L]
      p [B, 14, T, L]     @  v [B, 14, L, 64]      ->  [B, 14, T, 64]    join the 14 heads     ->  o [B, T, 896]
      o [B, T, 896]       @  Wo [896, 896]         ->  [B, T, 896]       add to the stream x
    MLP, in each of the 24 layers
      x [B, T, 896]       @  Wgate [896, 4864]     ->  [B, T, 4864]      SiLU
      x [B, T, 896]       @  Wup [896, 4864]       ->  [B, T, 4864]      multiply with the gate, element by element
        [B, T, 4864]      @  Wdown [4864, 896]     ->  [B, T, 896]       add to the stream x
    once, after the last layer
      x [B, T, 896]       keep the last column     ->  [B, 896]          x[:, -1]: T is gone, one vector per user
      x [B, 896]          @  embed^T [896, 151936] ->  [B, 151936]       one score per vocabulary entry

Built in stages:  1. skeleton (main + empty functions)  2. the checks  3. the function bodies.

    python 07_mini_engine/batching.py
"""

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parents[1] / "00_qwen_from_scratch"))
from step2_rmsnorm import rmsnorm_hf_order
from step3_mlp import mlp
from step6_rope import apply_rope, rope_tables
from step8_kv_cache import empty_cache, load, model_step

PROMPTS = ["The capital of France is", "The GPU is fast", "Hello", "Water boils at a temperature of one hundred degrees"]
N_NEW = 30  # tokens to generate for every user


# ======================================= the plan: read main top to bottom =======================================

def main():
    tok, prompts, w = load_prompts(PROMPTS)  # prompts: one list of token ids per user, of different lengths

    # 1. Make one rectangle out of prompts of different lengths.
    ids, pad = pad_left(prompts, tok.pad_token_id)
    B, T = ids.shape
    for b in range(B):  # cut the padding off again: the prompt must come back
        assert (ids[b, :pad[b]] == tok.pad_token_id).all()
        assert ids[b, pad[b]:].tolist() == prompts[b]

    # 2. Ours: prefill the whole batch at once, then every decode step gives one token to every user.
    tokens, logits, cache = generate_batch(ids, pad, w, N_NEW)
    for prompt, row in zip(PROMPTS, tokens):
        print(f"{prompt!r} -> {tok.decode(row)!r}")

    # 3. The reference: every user alone, with the KV-cache model from lesson 8. Sharing a batch must change nothing.
    #    In fp32, because a batch multiplies matrices of another shape, which rounds differently. fp32 keeps that tiny.
    for b in range(B):
        alone_tokens, alone_logits = generate_alone(prompts[b], w, N_NEW)
        assert tokens[b] == alone_tokens, f"user {b}: alone gives {tok.decode(alone_tokens)!r}"
        for step in range(N_NEW):  # measured: up to 0.00007
            torch.testing.assert_close(logits[step][b], alone_logits[step], atol=1e-3, rtol=0)
    print(f"batch vs alone: same tokens, logits within 0.001, for all {B} users and {N_NEW} steps")

    # 4. The cache is one rectangle too: every user gets T + N_NEW - 1 columns, padding included.
    #    (- 1: the last generated token never goes through the model, as in lesson 8.)
    assert len(cache) == 24
    assert all(k.shape == v.shape == (B, 2, T + N_NEW - 1, 64) for k, v in cache)
    report_cache(cache, pad)


# ======================================= the pieces =============================================================

def load_prompts(texts):
    """Load the model and turn every prompt into token ids.

    Args:
        texts (list[str]): one prompt per user.

    Returns:
        tok: the tokenizer.
        prompts (list[list[int]]): one list of token ids per user, of different lengths.
        w (dict): all weights in fp32. "embed" [151936, 896], "final_norm" [896], "layers": 24 dicts, as in step 8.
    """
    tok, _, w = load(texts[0])  # step 8 loads the tokenizer and the bf16 weights; its ids for one text are not needed
    prompts = [tok(text).input_ids for text in texts]
    w["embed"] = w["embed"].float()
    w["final_norm"] = w["final_norm"].float()
    w["layers"] = [{name: t.float() for name, t in lw.items()} for lw in w["layers"]]
    return tok, prompts, w


def pad_left(prompts, pad_id):
    """Make one rectangle out of prompts of different lengths, with the padding in front.

    Args:
        prompts (list[list[int]]): one list of token ids per user.
        pad_id (int): the token id to fill up with.

    Returns:
        ids (Tensor [B, T]): the padded prompts, T = length of the longest prompt.
        pad (Tensor [B]): number of pad tokens in front of each prompt.
    """
    T = max(len(p) for p in prompts)
    pad = [T - len(p) for p in prompts]
    rows = [[pad_id] * n + p for n, p in zip(pad, prompts)]  # n pads, then the prompt: every row has length T
    return torch.tensor(rows, device="cuda"), torch.tensor(pad, device="cuda")


def attention_batch(h, lw, cos, sin, mask, kv):
    """Step 8's attention_cached with a batch dimension: the new tokens look at all columns in the cache.

    Args:
        h (Tensor [B, T_new, 896]): the normalized stream of the new tokens.
        lw (dict): this layer's weights.
        cos, sin (Tensor [B, T_new, 64]): RoPE values for each user's own positions.
        mask (Tensor [B, 1, T_new, L]): added to the scores. 0 = may look, huge negative number = may not.
        kv (list): this layer's cache [k, v], each [B, 2, columns so far, 64]. Changed in place: grows by T_new columns.

    Returns:
        Tensor [B, T_new, 896]: what attention adds to the stream.
    """
    B, T, _ = h.shape  # T new tokens per user: the padded prompt length in prefill, 1 in decode
    q = F.linear(h, lw["wq"], lw["bq"]).view(B, T, 14, 64).transpose(1, 2)  # [B, 14, T, 64]
    k = F.linear(h, lw["wk"], lw["bk"]).view(B, T, 2, 64).transpose(1, 2)  # [B, 2, T, 64]
    v = F.linear(h, lw["wv"], lw["bv"]).view(B, T, 2, 64).transpose(1, 2)  # [B, 2, T, 64]
    q, k = apply_rope(q, k, cos, sin)  # every user's tokens are rotated by that user's own positions

    kv[0] = torch.cat([kv[0], k], dim=2)  # [B, 2, L, 64], L = cached + new columns
    kv[1] = torch.cat([kv[1], v], dim=2)
    k = kv[0].repeat_interleave(7, dim=1)  # GQA: [B, 14, L, 64]
    v = kv[1].repeat_interleave(7, dim=1)

    s = (q @ k.transpose(2, 3)) * (1 / math.sqrt(64))  # [B, 14, T, L]: each user's q meets only that user's k
    s = s + mask  # [B, 1, T, L]: one mask per user, the same for all 14 heads
    p = torch.softmax(s, dim=-1, dtype=torch.float32).to(h.dtype)
    o = (p @ v).transpose(1, 2).reshape(B, T, 896)  # [B, T, 896]
    return F.linear(o, lw["wo"])


def model_step_batch(new_ids, start, pad, w, cache):
    """Run the whole model ONCE for B users: new tokens go in, the scores for every user's next token come out.

    The comments follow two users in their first decode step: new_ids [2, 1], start = 4, pad = [0, 3].

        column      0    1    2    3      4
        user A      The  GPU  is   fast   ,            <- column 4 holds the new tokens
        user B      PAD  PAD  PAD  Hello  (newline)

    Args:
        new_ids (Tensor [B, T_new]): the tokens to process now. Prefill: the whole padded prompts. Decode: one per user.
        start (int): how many columns are in the cache already. Prefill: 0. Decode: 9, then 10, 11, ...
        pad (Tensor [B]): number of pad columns in front of each user's prompt.
        w (dict): all weights, from load_prompts.
        cache (list): 24 x [k, v], one pair per layer. Changed in place: every layer appends the new columns.

    Returns:
        Tensor [B, 151936]: the logits, one score per vocabulary entry for every user. The caller picks the next token.
    """
    # 1. Number the columns.
    L = start + new_ids.shape[1]  # columns after this step: 4 + 1 = 5
    all_cols = torch.arange(L, device="cuda")  # [L]      example: 0 1 2 3 4
    new_cols = all_cols[start:]  # [T_new]                example: 4

    # 2. Where is each new token in its user's own text? RoPE rotates q and k by this position.
    pos = new_cols - pad[:, None]  # [B, T_new]           example: A 4 - 0 = 4, B 4 - 3 = 1
    pos = pos.clamp(min=0)  # prefill only: pad columns would get negative positions. Nobody looks at them, so use 0.
    cos, sin = rope_tables(L)  # [1, L, 64]: row m holds the angles of position m
    cos, sin = cos[0][pos], sin[0][pos]  # [B, T_new, 64]: A takes row 4, B takes row 1

    # 3. Decide who may look at whom.
    #    In attention, a token collects information from the columns in the cache. Left alone, it would collect from
    #    ALL of them. Two kinds of columns must be hidden from it:
    #      - columns after it: that text comes later, and the model may not peek at the future. This only matters in
    #        prefill, where the whole prompt goes in at once. In decode the new token is the last column: nothing is
    #        after it.
    #      - padding columns: they are filler, not something the user wrote
    #    What is left is the user's own text, from its first real token up to the token that is looking.
    #    The result is a table of yes/no: one row per new token, one entry per column, and one such table per user.
    #    Example, the row of the new token: user A may look at all 5 columns. User B may look only at "Hello" and at
    #    the new token itself, because the 3 columns before them are padding.
    looked_at = all_cols.view(1, 1, L)  # the column being looked at
    looking = new_cols.view(1, -1, 1)  # the column of the token that is looking
    first_real = pad.view(-1, 1, 1)  # the column where the user's own text starts
    visible = (looked_at <= looking) & (looked_at >= first_real)  # [B, T_new, L]

    # 4. Attention cannot read yes/no. It gives every column a score, and a higher score means "take more from here".
    #    So we make a number to add to each score: 0 for yes (the score stays as it is) and a huge negative number
    #    for no (the score becomes so low that softmax takes nothing from that column).
    #    Not -inf: a padding token may look at nothing at all, and softmax over only -inf gives NaN.
    dtype = w["embed"].dtype
    mask = torch.zeros(visible.shape, dtype=dtype, device="cuda").masked_fill(~visible, torch.finfo(dtype).min)
    mask = mask[:, None]  # [B, 1, T_new, L]: the 1 lets all 14 heads share it

    # 5. Run the model, as in step 8. x keeps the same size all the way through.
    x = w["embed"][new_ids]  # token ids -> vectors [B, T_new, 896]
    for lw, kv in zip(w["layers"], cache):  # 24 layers, each with its own weights and its own k, v cache
        x = x + attention_batch(rmsnorm_hf_order(x, lw["in_norm"]), lw, cos, sin, mask, kv)  # look at earlier tokens
        out, _, _ = mlp(rmsnorm_hf_order(x, lw["post_norm"]), lw["gate"], lw["up"], lw["down"])  # each token by itself
        x = x + out

    # 6. Only the last column predicts the next token. Left padding put every user's newest token there.
    last = x[:, -1]  # [B, T_new, 896] -> [B, 896]: T_new is gone, one vector per user
    h = rmsnorm_hf_order(last, w["final_norm"])  # [B, 896]
    return h @ w["embed"].T  # [B, 151936]


def generate_batch(ids, pad, w, n_new):
    """Greedy generation for the whole batch: one prefill, then one token per user in every decode step.

    Args:
        ids (Tensor [B, T]): the padded prompts, from pad_left.
        pad (Tensor [B]): number of pad tokens in front of each prompt.
        w (dict): all weights, from load_prompts.
        n_new (int): tokens to generate for every user. No stop at end-of-text.

    Returns:
        tokens (list[list[int]]): [B][n_new], the generated token ids of every user.
        logits (list[Tensor [B, 151936]]): one tensor per generated token.
        cache (list): 24 x [k, v], each [B, 2, T + n_new - 1, 64].
    """
    B, T = ids.shape
    empty = torch.empty(B, 2, 0, 64, device="cuda", dtype=w["embed"].dtype)  # 0 columns so far
    cache = [[empty, empty] for _ in range(24)]

    # Prefill: all prompts go in at once, into columns 0 .. T-1. Out come the scores for every user's first new token.
    scores = model_step_batch(ids, 0, pad, w, cache)  # [B, 151936]
    new_tokens = scores.argmax(dim=-1)  # [B]: greedy, the highest score wins, for each user separately
    tokens, logits = [new_tokens], [scores]

    # Decode: the tokens just generated go in, one per user, all into the same next column: T, then T + 1, ...
    for column in range(T, T + n_new - 1):
        scores = model_step_batch(new_tokens[:, None], column, pad, w, cache)  # [B] -> [B, 1]: one token per user
        new_tokens = scores.argmax(dim=-1)
        tokens.append(new_tokens)
        logits.append(scores)

    tokens = torch.stack(tokens, dim=1)  # one [B] per step -> one row per user [B, n_new]
    return tokens.tolist(), logits, cache


def generate_alone(prompt, w, n_new):
    """The reference: one user without a batch, with step 8's model_step.

    Args:
        prompt (list[int]): the user's token ids, without padding.
        w (dict): all weights, from load_prompts.
        n_new (int): tokens to generate. No stop at end-of-text.

    Returns:
        tokens (list[int]): the n_new generated token ids.
        logits (list[Tensor [151936]]): one tensor per generated token.
    """
    cache = empty_cache()
    T = len(prompt)
    scores = model_step(torch.tensor(prompt, device="cuda"), 0, w, cache)  # prefill: [151936]
    tokens, logits = [scores.argmax().item()], [scores]
    for position in range(T, T + n_new - 1):  # decode: no padding, so column = position
        scores = model_step(torch.tensor(tokens[-1:], device="cuda"), position, w, cache)
        tokens.append(scores.argmax().item())
        logits.append(scores)
    return tokens, logits


def report_cache(cache, pad):
    """Print the cache's shape and size, and the share of it that holds padding.

    Args:
        cache (list): 24 x [k, v], from generate_batch.
        pad (Tensor [B]): number of pad tokens in front of each prompt.
    """
    k = cache[0][0]  # layer 0's k; every layer's k and v have the same shape
    B, _, L, _ = k.shape
    column_bytes = 2 * 24 * 2 * 64 * 2  # one column of one user: (k, v) x layers x kv heads x 64 x bf16 = 12,288 B
    print(f"\nKV cache: 24 layers x (k, v) of shape {list(k.shape)} = {B} users x {L} columns")
    for b, n in enumerate(pad.tolist()):
        print(f"  user {b}: {n:2} padding + {L - n:2} real columns")
    total, wasted = B * L, pad.sum().item()
    print(f"  in bf16: {total * column_bytes / 1e6:.2f} MB, of which {wasted * column_bytes / 1e6:.2f} MB "
          f"({wasted / total:.0%}) is padding")


if __name__ == "__main__":
    with torch.no_grad():
        main()
