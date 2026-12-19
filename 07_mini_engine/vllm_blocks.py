"""Does vLLM hand out KV blocks the way paged.py does?

paged.py has a pool of blocks, a free list and one block table per user. vLLM has the same parts:

    paged.py                      vLLM 0.34 (vllm/v1/core/)
    cache["pool"]                 the KV tensors on the GPU, made at startup from the memory left after the weights
    cache["free"]                 BlockPool.free_block_queue        (block_pool.py)
    cache["tables"][user]         KVCacheManager.get_block_ids()    (kv_cache_manager.py)
    find_slots(...)               KVCacheManager.allocate_slots()   (kv_cache_manager.py)
    block 0 as filler             BlockPool.null_block: block 0 is set aside and never given to a user

This script runs vLLM step by step, writes down every user's block table after each step, and replays the same prompt
lengths through our find_slots. No timing, so the GPU clocks do not matter.

The example: one long prompt next to three short ones. In a padded rectangle the short users would store as many
columns as the long one.

    user 0       2,000 prompt tokens + 200 new
    users 1-3       50 prompt tokens + 200 new, each

Built in stages:  1. skeleton (main + empty functions)  2. the checks  3. the function bodies.

    python 07_mini_engine/vllm_blocks.py
"""

import os

import torch

import paged

PROMPT_LENS = [2000, 50, 50, 50]  # tokens per user
N_NEW = 200  # tokens to generate for every user


# ======================================= the plan: read main top to bottom =======================================

def main():
    # 1. Start vLLM. It reserves all its KV blocks now, before any user arrives.
    engine, block_size, n_blocks = start_vllm()

    # 2. Run the four users and write down every user's block table after every step.
    vllm_tables, vllm_free = watch_vllm(engine, PROMPT_LENS, N_NEW)

    # 3. The same prompt lengths through our own bookkeeping, with vLLM's block size and number of blocks.
    our_tables = replay_ours(PROMPT_LENS, N_NEW, block_size, n_blocks)

    # 4. The checks, after every step. The last step is left out: all users finish in it, so their tables are empty.
    users = range(len(PROMPT_LENS))
    assert len(vllm_tables) == len(vllm_free) == N_NEW, f"vLLM needed {len(vllm_tables)} steps"
    for step in range(N_NEW - 1):
        tables = vllm_tables[step]

        # Check 1: does every user have as many blocks in vLLM as in paged.py?
        # Why: this is the rule we want to confirm: a new block only when the last one is full. If vLLM reserved
        # blocks in advance, it would have more. We compare the number, not the ids: any free block will do.
        for user in users:
            theirs, mine = len(tables[user]), len(our_tables[step][user])
            assert theirs == mine, f"step {step + 1}, user {user}: vLLM has {theirs} blocks, paged.py {mine}"

        # Check 2: do the blocks a user already has stay the same?
        # Why: paging must never move stored k and v. A table may only get longer at its end.
        if step > 0:
            for user in users:
                before = vllm_tables[step - 1][user]
                assert tables[user][: len(before)] == before, f"step {step + 1}, user {user}: a block was replaced"

        # Check 3: is every block in exactly one place: with one user, or free?
        # Why: a block with two owners gets overwritten, a block with none is lost memory.
        # Block 0 is neither: vLLM sets it aside as filler.
        used = [block for user in users for block in tables[user]]
        assert len(set(used)) == len(used), f"step {step + 1}: a block has two owners"
        assert 0 not in used, f"step {step + 1}: a user got the filler block 0"
        assert len(used) + vllm_free[step] == n_blocks - 1, f"step {step + 1}: a block is missing"

    # Check 4: do finished users give everything back? Why: otherwise the pool slowly runs empty.
    assert vllm_tables[-1] == [[] for _ in users], "a finished user still has blocks"
    assert vllm_free[-1] == n_blocks - 1, "not all blocks came back"

    # 5. Side by side: blocks per user, and the memory compared with a padded rectangle.
    report(vllm_tables, our_tables, block_size, n_blocks)


# ======================================= the pieces =============================================================

def start_vllm():
    """Start vLLM in this process, so we can look at its KV cache manager between two steps.

    Returns:
        engine (LLMEngine): has add_request() and step().
        block_size (int): tokens per block.
        n_blocks (int): blocks in the pool, including block 0, which vLLM never gives to a user.
    """
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # run the engine in this process, not in a separate one
    os.environ["VLLM_LOGGING_LEVEL"] = "ERROR"
    from vllm import LLM
    engine = LLM("Qwen/Qwen2.5-0.5B-Instruct", dtype="bfloat16", gpu_memory_utilization=0.78,
                 max_model_len=4096,  # room for 2,000 + 200 tokens
                 max_num_batched_tokens=4096,  # all four prompts (2,150 tokens) fit into the first step
                 enable_prefix_caching=False,  # no blocks shared between users: that is a later lesson
                 async_scheduling=False,  # on by default: it would already plan step n + 1 while we look at step n
                 ).llm_engine
    scheduler = engine.engine_core.engine_core.scheduler
    return engine, scheduler.block_size, scheduler.kv_cache_manager.block_pool.num_gpu_blocks


def watch_vllm(engine, prompt_lens, n_new):
    """Run all users to the end and write down the block tables after every step.

    Args:
        engine (LLMEngine): from start_vllm.
        prompt_lens (list[int]): prompt tokens per user.
        n_new (int): tokens to generate per user.

    Returns:
        tables (list): one entry per step. Each entry: one list of block ids per user, [] once the user is finished.
        free (list[int]): one entry per step, the number of free blocks in the pool.
    """
    from vllm import SamplingParams
    params = SamplingParams(temperature=0, max_tokens=n_new, ignore_eos=True, detokenize=False)
    torch.manual_seed(0)
    for user, length in enumerate(prompt_lens):
        prompt = torch.randint(0, 150_000, (length,)).tolist()  # random token ids: only the length matters here
        engine.add_request(str(user), {"prompt_token_ids": prompt}, params)

    scheduler = engine.engine_core.engine_core.scheduler  # decides who runs, and owns the KV cache manager
    manager = scheduler.kv_cache_manager
    tables, free = [], []
    while engine.has_unfinished_requests():
        engine.step()  # step 1: all prompts. Every later step: one token per user

        # Look at the bookkeeping between two steps. Finished users are no longer in scheduler.running: they keep [].
        step_tables = [[] for _ in prompt_lens]
        for request in scheduler.running:
            user = int(request.request_id.split("-")[0])  # vLLM adds a random ending to our id: "1" -> "1-83e0df04"
            step_tables[user] = list(manager.get_block_ids(request.request_id)[0])  # [0]: all layers share one table
        tables.append(step_tables)
        free.append(manager.block_pool.get_num_free_blocks())
    return tables, free


def replay_ours(prompt_lens, n_new, block_size, n_blocks):
    """Hand out blocks for the same users with find_slots from paged.py. Only the bookkeeping, no model.

    Args:
        prompt_lens (list[int]): prompt tokens per user.
        n_new (int): tokens to generate per user.
        block_size, n_blocks (int): the same as in vLLM.

    Returns:
        list: one entry per step, each with one list of block ids per user. paged.py cannot give blocks back yet, so
            the users keep them in the last step too.
    """
    paged.BLOCK_SIZE = block_size  # paged.py uses blocks of 4 tokens, vLLM 64
    users = list(range(len(prompt_lens)))
    cache = {  # as in paged.new_cache, but without the pool: we only hand out numbers, nothing is stored
        "free": list(range(1, n_blocks)),  # block 0 is set aside, as in vLLM
        "tables": [[] for _ in users],
        "lengths": [0 for _ in users],
    }
    tables = []
    for step in range(n_new):
        if step == 0:  # the first step stores the prompts
            for user in users:
                paged.find_slots(cache, [user], prompt_lens[user])
        else:  # every later step stores one token per user: the one generated in the step before
            paged.find_slots(cache, users, 1)
        tables.append([list(table) for table in cache["tables"]])  # copies, because find_slots changes the tables
    return tables


def report(vllm_tables, our_tables, block_size, n_blocks):
    """Print the blocks per user for a few steps, and the memory of the blocks vs a padded rectangle.

    Args:
        vllm_tables (list): from watch_vllm.
        our_tables (list): from replay_ours.
        block_size, n_blocks (int): from start_vllm.
    """
    print(f"\nvLLM's pool: {n_blocks:,} blocks of {block_size} tokens")
    print("blocks per user    vLLM                 paged.py")
    for step in [1, 15, 16, 80, N_NEW - 1]:  # 15 -> 16: the short users' first block (64 tokens) is full
        theirs = [len(table) for table in vllm_tables[step - 1]]
        mine = [len(table) for table in our_tables[step - 1]]
        print(f"  step {step:3}         {str(theirs):20} {mine}")

    # Memory in the last step with all users running: each has stored their prompt + N_NEW - 2 generated tokens.
    lengths = [prompt_len + N_NEW - 2 for prompt_len in PROMPT_LENS]
    n_users, tokens = len(lengths), sum(lengths)
    blocks = sum(len(table) for table in vllm_tables[N_NEW - 2])
    paged_places = blocks * block_size  # one place = k and v of one token, in all layers
    rectangle_places = n_users * max(lengths)  # every user as long as the longest one
    print(f"\nmemory for {tokens:,} tokens")
    for name, places in [("blocks", paged_places), ("rectangle", rectangle_places)]:
        print(f"  {name:9} {places:6,} places, {1 - tokens / places:4.0%} unused, {places * 12_288 / 1e6:6.1f} MB")

    # How many users of this kind fit into vLLM's whole pool? Counted, not run.
    fit_blocks = (n_blocks - 1) // blocks * n_users  # whole groups of these four users
    fit_rectangle = (n_blocks - 1) * block_size // max(lengths)
    print(f"users that fit: {fit_blocks} with blocks, {fit_rectangle} in a rectangle")


if __name__ == "__main__":
    main()
