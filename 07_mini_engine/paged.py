"""Mini-engine, part 2: a paged KV cache.

1. What changes compared with batching.py
    batching.py stored each user's k and v as one row of a rectangle per layer, [B users, 2, L, 64]. Two problems:
      - every user's row is as long as the longest user, so short prompts store padding until the end
      - the rectangle grows with torch.cat, which copies the whole cache in every step
    Here the KV memory is one pool of equal blocks, given out to the users as they need them, like pages of virtual
    memory. A user holds only as many blocks as their own text needs.

2. Sizes
    In every shape below, 64 is HEAD_DIM: one head's q, k or v vector has 64 numbers (14 heads x 64 = 896).
    It has nothing to do with the block size or the number of blocks.

3. The pieces
    block                    BLOCK_SIZE tokens of k and v. Here 4 tokens, so the example below stays small.
                             (vLLM uses blocks of 64 tokens; that 64 is a block size, not HEAD_DIM.)
    pool, per layer          k_pool, v_pool, each [N_BLOCKS, 2 kv heads, BLOCK_SIZE tokens, 64 HEAD_DIM].
                             Made once, at the start. Indexed by block, not by user: the pool has no B.
    one block, all layers    2 (k, v) x 24 layers x 2 kv heads x 4 tokens x 64 HEAD_DIM x 2 B (bf16)
                             = 49,152 B = 4 tokens x 12,288 B
    block table, per user    the user's block ids, in the order of the text. Like a page table.
                             The only place that knows which block belongs to which user.
    length, per user         tokens stored so far
    free list                block ids nobody uses yet

    Where the k and v of a token go: token t of a user (t counts from 0 in the user's own text)
        block = table[t // BLOCK_SIZE]          offset = t % BLOCK_SIZE          k_pool[block, :, offset] = k
    Every user's text starts at t = 0 in their own first block, so nobody is padded and t is also the RoPE position.

4. Prefill: one user at a time
    Each user's prompt goes through the model in its own call, so every call has its own length and nothing is padded:
        call 1, user 0  "The capital of France is"  x [1, 5, 896]  q [1, 14, 5, 64]  table [0, 1]     last 1/4 full
        call 2, user 1  "The GPU is fast"           x [1, 4, 896]  q [1, 14, 4, 64]  table [2]        last full
        call 3, user 2  "Hello"                     x [1, 1, 896]  q [1, 14, 1, 64]  table [3]        last 1/4 full
        call 4, user 3  "Water boils at ..."        x [1, 9, 896]  q [1, 14, 9, 64]  table [4, 5, 6]  last 1/4 full
        free: 7, 8, 9, ...
    In each call q and k cover the same tokens, so the scores are [1, 14, T, T] and the mask hides the future.

    batching.py did batch the prefill: one call with x [4, 9, 896], 17 of its 36 rows padding. Here we give that up:
        batching.py    1 call     weights read once      36 rows computed, 17 of them padding
        paged.py       4 calls    weights read 4 times   19 rows computed, all real
    For long prompts this costs little: one prompt of T tokens is already a matmul with T rows. vLLM batches the
    prefill without padding by putting all prompt tokens in one list, x [19, 896]; that comes in U5.

5. Decode: all users together
    Users have texts of different lengths, but every user adds exactly ONE token per step. So the new tokens always
    form a rectangle, x [4, 1, 896], and q, k, v of the new tokens are never padded:
        step 1   new token of each user goes to t = their length
            user 0  t = 5   block 1, offset 1
            user 1  t = 4   block 2 is full, so user 1 takes free block 7, offset 0     table [2, 7]
            user 2  t = 1   block 3, offset 1
            user 3  t = 9   block 6, offset 1
        Only every 4th step does a user need a new block. In the other steps the token fits into their last block.
    The weight matmuls (q, k, v, o_proj, MLP, lm_head) see only rows, one per new token. They do not care which user
    a row belongs to. Only attention needs to keep the users apart, because each user looks back at their own text.

6. Attention in one layer, decode step 1 (4 users; lengths after the write: 6, 5, 2 and 10 tokens)
    q, k, v of the new tokens    q [4, 14, 1, 64]   k, v [4, 2, 1, 64]                         as in batching.py
    write k, v into the pool     one [2 kv heads, 64] slice per user, at (block, offset)      1 token per user
    tables as a rectangle        [4 users, 3 blocks]: 3 = enough for the longest user (10 tokens)
                                 shorter tables are filled up with block 0; the mask hides those columns
    gather                       k_pool[tables]   [4, 3, 2, 4, 64]   -> k [4, 2, 12, 64]       each user's text in order
                                 [4 users, 3 blocks, 2 kv heads, 4 tokens per block, 64] -> 3 x 4 = 12 columns
    GQA                          use each kv head 7 times             -> k [4, 14, 12, 64]
    mask                         column t visible if t < length       [4, 1, 1, 12]
    scores, softmax              q @ k^T                              -> [4, 14, 1, 12]
    weighted sum of v            p @ v                                -> [4, 14, 1, 64] -> [4, 1, 896]
    The past has different lengths, so the gathered k and v ARE padded: user 2 gets 12 columns for 2 real tokens.
    This rectangle is temporary (made and thrown away in every layer of every step); the stored cache stays paged.
    A real paged-attention kernel walks each user's own blocks and needs no rectangle (kernel 03).

7. Where B (the users) is now
    computed per user:   x, q, k, v of the new tokens, block tables, gathered k and v, scores    first dimension B
    stored per block:    k_pool, v_pool                                                          no B at all

8. Padding: batching.py vs paged.py (30 new tokens per user; real tokens in the cache at the end: 135)
    where                  batching.py                          paged.py
    stored cache           152 columns, 11% padding, to the end 36 blocks = 144 places, 6% unused in last blocks
    prefill math           36 rows, 47% padding                 19 rows, none (one call per user)
    decode attention       38 columns per user, 11% padding     up to 40 columns per user, 16%, temporary
    Paging fixes the storage, the part that decides how many users fit. Our attention math still pads.

Built in stages:  1. skeleton (main + empty functions)  2. the checks  3. the function bodies.

    python 07_mini_engine/paged.py
"""

import math

import torch
import torch.nn.functional as F

from batching import PROMPTS, generate_alone, load_prompts
from step2_rmsnorm import rmsnorm_hf_order
from step3_mlp import mlp
from step6_rope import apply_rope, rope_tables

HEAD_DIM = 64  # numbers per head in q, k and v (fixed by the model: 896 = 14 heads x 64)
BLOCK_SIZE = 4  # tokens per block (vLLM 0.34: 64 tokens)
N_BLOCKS = 100  # blocks in the pool = all the KV memory. This run needs 36.
#                 vLLM on this GPU: 4,608 blocks x 64 tokens = 294,912 tokens, as many as fit next to the weights.
N_NEW = 30  # tokens to generate for every user


# ======================================= the plan: read main top to bottom =======================================

def main():
    tok, prompts, w = load_prompts(PROMPTS)  # fp32 weights, as in batching.py, so we can compare with "alone"

    # 1. The KV memory: one pool of blocks for all users, every user with an empty block table.
    cache = new_cache(N_BLOCKS, len(prompts), w["embed"].dtype)  # fp32 here, like the weights

    # 2. Prefill every user alone (no padding), then decode all users together, one token per user per step.
    tokens, logits = generate_paged(prompts, w, cache, N_NEW)
    for prompt, row in zip(PROMPTS, tokens):
        print(f"{prompt!r} -> {tok.decode(row)!r}")

    # 3. Check 1: does every user get the same answer as alone? (lesson 8's cache, via batching.generate_alone)
    #    Why: blocks must be invisible to the model. A token written to the wrong block or the wrong place, blocks
    #    read in the wrong order, or another user's block not masked: each of these changes the text.
    #    In fp32 as in batching.py, so only rounding can differ (measured: up to 0.00004).
    B = len(prompts)
    for b in range(B):
        alone_tokens, alone_logits = generate_alone(prompts[b], w, N_NEW)
        assert tokens[b] == alone_tokens, f"user {b}: alone gives {tok.decode(alone_tokens)!r}"
        for step in range(N_NEW):
            torch.testing.assert_close(logits[step][b], alone_logits[step], atol=1e-3, rtol=0)
    print(f"paged vs alone: same tokens, logits within 0.001, for all {B} users and {N_NEW} steps")

    # 4. Check 2: is the bookkeeping right? Why: a mistake here may not change the text yet, but it wastes memory
    #    or, worse, lets the next user overwrite someone's k and v.
    all_blocks = []
    for b in range(B):
        # Stored tokens: the prompt + every generated token except the last (it never goes through the model).
        length = cache["lengths"][b]
        assert length == len(prompts[b]) + N_NEW - 1, f"user {b}: {length} tokens stored"
        # Just enough blocks: a new block only when the last one is full.
        blocks_needed = math.ceil(length / BLOCK_SIZE)
        assert len(cache["tables"][b]) == blocks_needed, f"user {b}: {len(cache['tables'][b])} blocks"
        all_blocks += cache["tables"][b]
    assert len(set(all_blocks)) == len(all_blocks), "a block belongs to two users"
    assert len(all_blocks) + len(cache["free"]) == N_BLOCKS, "a block is neither used nor free: it got lost"

    # 5. Memory: blocks used vs the padded rectangle of batching.py.
    report_memory(cache)


# ======================================= the pieces =============================================================

def new_cache(n_blocks, B, dtype):
    """Make the KV memory: an empty pool of blocks, and an empty block table for every user.

    Args:
        n_blocks (int): blocks in the pool.
        B (int): number of users.
        dtype (torch.dtype): the dtype of k and v, the same as the weights.

    Returns:
        dict:
            "pool" (list): 24 x [k_pool, v_pool], one pair per layer, each [n_blocks, 2 kv heads, BLOCK_SIZE, HEAD_DIM].
            "free" (list[int]): block ids nobody uses yet. At the start: all of them.
            "tables" (list[list[int]]): one block table per user. At the start: empty.
            "lengths" (list[int]): tokens stored per user. At the start: 0.
    """
    # The pool: all the KV memory, reserved once. Later steps only write into it, nothing grows or gets copied.
    pool = []
    for _ in range(24):  # every layer has its own k and v
        k_pool = torch.zeros(n_blocks, 2, BLOCK_SIZE, HEAD_DIM, dtype=dtype, device="cuda")
        v_pool = torch.zeros(n_blocks, 2, BLOCK_SIZE, HEAD_DIM, dtype=dtype, device="cuda")
        pool.append([k_pool, v_pool])

    # The bookkeeping: plain Python lists on the CPU, like vLLM's KV cache manager.
    return {
        "pool": pool,
        "free": list(range(n_blocks)),  # [0, 1, 2, ..., n_blocks - 1]
        "tables": [[] for _ in range(B)],  # one empty list per user
        "lengths": [0] * B,
    }


def find_slots(cache, users, n_new):
    """Say where the next n_new tokens of every user go, and give users new blocks when their last block is full.

    Args:
        cache (dict): from new_cache. Changed in place: tables grow, blocks leave the free list, lengths grow by n_new.
        users (list[int]): the users in this step. Prefill: one user. Decode: all users.
        n_new (int): new tokens per user. Prefill: the prompt length. Decode: 1.

    Returns:
        blocks, offsets (Tensor [len(users), n_new]): the block id and the place inside that block, for every token.
    """
    blocks, offsets = [], []
    for user in users:
        table = cache["tables"][user]
        user_blocks, user_offsets = [], []
        first = cache["lengths"][user]  # the next free place in the user's own text
        for t in range(first, first + n_new):  # t = the token's position in the user's own text
            # Token t lives in the user's block number t // BLOCK_SIZE (counted inside the table).
            # If the table is not that long yet, the last block is full: take the next free block from the pool.
            if t // BLOCK_SIZE == len(table):
                table.append(cache["free"].pop(0))
            user_blocks.append(table[t // BLOCK_SIZE])  # the block id in the pool
            user_offsets.append(t % BLOCK_SIZE)  # the place inside that block: 0, 1, 2 or 3
        cache["lengths"][user] += n_new
        blocks.append(user_blocks)
        offsets.append(user_offsets)
    return torch.tensor(blocks, device="cuda"), torch.tensor(offsets, device="cuda")


def gather_blocks(pool, tables):
    """Read every user's blocks from the pool and join them into one row of columns per user.

    Args:
        pool (Tensor [n_blocks, 2, BLOCK_SIZE, HEAD_DIM]): one layer's k_pool or v_pool.
        tables (Tensor [B, n]): n block ids per user, in the order of the text.

    Returns:
        Tensor [B, 2, n * BLOCK_SIZE, HEAD_DIM]: a temporary copy, only for the attention math.
    """
    B, n = tables.shape
    x = pool[tables]  # [B, n, 2, BLOCK_SIZE, 64]: every block id is replaced by that block
    x = x.transpose(1, 2)  # [B, 2, n, BLOCK_SIZE, 64]: blocks and the tokens inside them are now neighbours
    return x.reshape(B, 2, n * BLOCK_SIZE, HEAD_DIM)  # n blocks of 4 tokens -> one row of n * 4 columns


def attention_paged(h, lw, cos, sin, mask, kv_pool, blocks, offsets, tables):
    """batching.py's attention_batch, with the cache in blocks.

    Args:
        h (Tensor [B, T_new, 896]): the normalized stream of the new tokens.
        lw (dict): this layer's weights.
        cos, sin (Tensor [B, T_new, HEAD_DIM]): RoPE values of the new tokens' positions.
        mask (Tensor [B, 1, T_new, L]): added to the scores. 0 = may look, huge negative number = may not.
        kv_pool (list): this layer's [k_pool, v_pool], each [n_blocks, 2, BLOCK_SIZE, HEAD_DIM]. Changed in place.
        blocks, offsets (Tensor [B, T_new]): where the new k, v go, from find_slots.
        tables (Tensor [B, L // BLOCK_SIZE]): every user's block ids, filled up with 0 to the same length.

    Returns:
        Tensor [B, T_new, 896]: what attention adds to the stream.
    """
    B, T, _ = h.shape  # T new tokens per user: the prompt length in prefill, 1 in decode
    k_pool, v_pool = kv_pool

    # 1. q, k, v of the new tokens, as in batching.py.
    q = F.linear(h, lw["wq"], lw["bq"]).view(B, T, 14, HEAD_DIM).transpose(1, 2)  # [B, 14, T, 64]
    k = F.linear(h, lw["wk"], lw["bk"]).view(B, T, 2, HEAD_DIM).transpose(1, 2)  # [B, 2, T, 64]
    v = F.linear(h, lw["wv"], lw["bv"]).view(B, T, 2, HEAD_DIM).transpose(1, 2)  # [B, 2, T, 64]
    q, k = apply_rope(q, k, cos, sin)

    # 2. Write: every new token's k and v go to their own place in the pool. Nothing else in the pool is touched.
    #    The left side picks one [2, 64] slice per token, so the token dimensions B, T must come first on the right.
    k_pool[blocks, :, offsets] = k.transpose(1, 2)  # [B, 2, T, 64] -> [B, T, 2, 64]
    v_pool[blocks, :, offsets] = v.transpose(1, 2)

    # 3. Gather: follow the block tables and put each user's blocks next to each other, in the order of the text.
    k = gather_blocks(k_pool, tables)  # [B, 2, L, 64], L = blocks per user x BLOCK_SIZE
    v = gather_blocks(v_pool, tables)

    # 4. Attention, as in batching.py. The mask hides the future and the columns that are not this user's text.
    k = k.repeat_interleave(7, dim=1)  # GQA: [B, 14, L, 64]
    v = v.repeat_interleave(7, dim=1)
    s = (q @ k.transpose(2, 3)) * (1 / math.sqrt(HEAD_DIM))  # [B, 14, T, L]
    p = torch.softmax(s + mask, dim=-1, dtype=torch.float32).to(h.dtype)
    o = (p @ v).transpose(1, 2).reshape(B, T, 896)  # [B, T, 896]
    return F.linear(o, lw["wo"])


def model_step_paged(new_ids, users, w, cache):
    """Run the whole model once for some users: new tokens go in, the scores for each user's next token come out.

    Args:
        new_ids (Tensor [B, T_new]): the new tokens. Prefill: one user's whole prompt. Decode: one token per user.
        users (list[int]): which users the rows of new_ids belong to.
        w (dict): all weights, from load_prompts.
        cache (dict): from new_cache. Changed in place: the new tokens' k and v are stored in every layer.

    Returns:
        Tensor [B, 151936]: the logits of each user's last new token.
    """
    # The comments follow decode step 1 of the header: users 0-3 have 5, 4, 1, 9 tokens stored, one new token each.
    B, T = new_ids.shape  # example: 4, 1

    # 1. Positions: a user's new tokens continue their own text, so they start at the user's length.
    #    Read the lengths before find_slots, because find_slots already counts the new tokens.
    start = torch.tensor([cache["lengths"][user] for user in users], device="cuda")  # [B]      example: 5, 4, 1, 9
    pos = start[:, None] + torch.arange(T, device="cuda")  # [B, T]. Prefill: 0 .. T-1

    # 2. A place in the pool for every new token. Users whose last block is full get a new block here.
    blocks, offsets = find_slots(cache, users, T)  # [B, T] each   example: blocks 1, 7, 3, 6   offsets 1, 0, 1, 1

    # 3. The block tables as one rectangle. They have different lengths, so fill up the short ones with block 0.
    #    Only this copy is filled up, cache["tables"] stays as it is.
    tables = [cache["tables"][user] for user in users]  # example: [0, 1]     [2, 7]     [3]        [4, 5, 6]
    n = max(len(table) for table in tables)  # blocks of the longest user: 3
    tables = [table + [0] * (n - len(table)) for table in tables]  # [0, 1, 0]  [2, 7, 0]  [3, 0, 0]  [4, 5, 6]
    tables = torch.tensor(tables, device="cuda")  # [B, n]
    L = n * BLOCK_SIZE  # columns after the gather: 12

    # 4. RoPE values for those positions.
    cos, sin = rope_tables(L)  # [1, L, 64]: row m holds the values of position m
    cos, sin = cos[0][pos], sin[0][pos]  # [B, T, 64]

    # 5. Who may look at whom? After the gather, column t holds token t of the user's own text. So one rule is enough:
    #    a token may look at every column up to its own position. Everything after it is either the future (prefill),
    #    a place not written yet, or filler from block 0.
    columns = torch.arange(L, device="cuda")  # 0 .. L-1
    visible = columns.view(1, 1, L) <= pos.view(B, T, 1)  # [B, T, L]     example, user 2 (pos 1): 1 1 0 0 0 ... 0
    dtype = w["embed"].dtype
    mask = torch.zeros(visible.shape, dtype=dtype, device="cuda").masked_fill(~visible, torch.finfo(dtype).min)
    mask = mask[:, None]  # [B, 1, T, L]: the same for all 14 heads

    # 6. Run the model, as in batching.py. Every layer has its own k_pool and v_pool, but the places are the same.
    x = w["embed"][new_ids]  # [B, T, 896]
    for lw, kv_pool in zip(w["layers"], cache["pool"]):
        h = rmsnorm_hf_order(x, lw["in_norm"])
        x = x + attention_paged(h, lw, cos, sin, mask, kv_pool, blocks, offsets, tables)
        out, _, _ = mlp(rmsnorm_hf_order(x, lw["post_norm"]), lw["gate"], lw["up"], lw["down"])
        x = x + out

    # 7. Each user's last new token predicts their next token.
    h = rmsnorm_hf_order(x[:, -1], w["final_norm"])  # [B, 896]
    return h @ w["embed"].T  # [B, 151936]


def generate_paged(prompts, w, cache, n_new):
    """Greedy generation: prefill the users one by one, then decode all of them together. No stop at end-of-text.

    Args:
        prompts (list[list[int]]): the token ids of every user, of different lengths, without padding.
        w (dict): all weights, from load_prompts.
        cache (dict): from new_cache, empty.
        n_new (int): tokens to generate per user.

    Returns:
        tokens (list[list[int]]): [B][n_new], the generated token ids of every user.
        logits (list[Tensor [B, 151936]]): one tensor per generated token.
    """
    users = list(range(len(prompts)))  # example: [0, 1, 2, 3]

    # Prefill: one call per user, because the prompts have different lengths. Each call gives that user's first token.
    scores = []
    for user in users:
        prompt = torch.tensor([prompts[user]], device="cuda")  # [1, T]: a batch of one user
        scores.append(model_step_paged(prompt, [user], w, cache)[0])  # [151936]
    scores = torch.stack(scores)  # [B, 151936]: from here on, all users together
    new_tokens = scores.argmax(dim=-1)  # [B]: greedy, the highest score wins
    tokens, logits = [new_tokens], [scores]

    # Decode: one call per step for all users. Every user puts in the token they just got.
    # No column number is needed as in batching.py: the cache knows each user's length.
    for _ in range(n_new - 1):
        scores = model_step_paged(new_tokens[:, None], users, w, cache)  # [B, 1] -> [B, 151936]
        new_tokens = scores.argmax(dim=-1)
        tokens.append(new_tokens)
        logits.append(scores)

    tokens = torch.stack(tokens, dim=1)  # one [B] per step -> one row per user [B, n_new]
    return tokens.tolist(), logits


def report_memory(cache):
    """Print every user's block table, and the memory used by the blocks vs the padded rectangle of batching.py.

    Args:
        cache (dict): from new_cache, after generation.
    """
    column_bytes = 2 * 24 * 2 * HEAD_DIM * 2  # one token: (k, v) x layers x kv heads x 64 x bf16 = 12,288 B
    tables, lengths = cache["tables"], cache["lengths"]
    print(f"\nKV cache: blocks of {BLOCK_SIZE} tokens")
    for user, (table, length) in enumerate(zip(tables, lengths)):
        print(f"  user {user}: {length} tokens in {len(table):2} blocks {table}")

    tokens = sum(lengths)  # what we really have to store
    paged = sum(len(table) for table in tables) * BLOCK_SIZE  # blocks are given out whole
    rectangle = len(lengths) * max(lengths)  # batching.py: every user gets as many columns as the longest one
    for name, places in [("paged", paged), ("rectangle", rectangle)]:
        unused = places - tokens
        print(f"  {name:9} {places:4} places for {tokens} tokens, {unused / places:4.0%} unused, "
              f"{places * column_bytes / 1e6:.2f} MB in bf16")


if __name__ == "__main__":
    with torch.no_grad():
        main()
