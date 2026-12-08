"""Step 4: one attention head of layer 0, for Qwen2.5-0.5B, checked against Hugging Face.

Attention is the only place where tokens exchange information. For one head (64 numbers per token):

    q = h @ Wq.T + bq       [T, 64]   query: what this token is looking for
    k = h @ Wk.T + bk       [T, 64]   key:   what this token offers, to be matched against queries
    v = h @ Wv.T + bv       [T, 64]   value: what this token hands over if it is picked
    q, k = rope(q, k)                 position information (step 6; HF's function is used as is here)
    s = q @ k.T / sqrt(64)  [T, T]    score of every (query token, key token) pair
    s[i, j] = -inf for j > i          causal mask: a token never sees later tokens
    p = softmax(s, rows)    [T, T]    each row: weights >= 0 that sum to 1
    o = p @ v               [T, 64]   each token's output: weighted average of the values it attends to

Qwen2.5-0.5B has 14 query heads and 2 key/value heads (step 5). This step builds query head 0, which reads key/value
head 0. The input is ours from steps 1-2 (embedding, input_layernorm); the result must equal HF's head-0 slice of
the attention output (the input of o_proj), computed with HF's eager (step-by-step) attention.

    python 00_qwen_from_scratch/step4_attention_one_head.py ["any text"]
"""

import math
import sys

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from step2_rmsnorm import rmsnorm_hf_order

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
D = 64  # head_dim = hidden 896 / 14 heads


def attention_one_head(q, k, v, dtype=torch.bfloat16):
    """q, k, v: [T, 64]. Same operations and rounding points as HF's eager_attention_forward."""
    T = q.shape[0]
    s = (q @ k.T) * (1 / math.sqrt(D))  # [T, T]
    mask = torch.full((T, T), torch.finfo(dtype).min, device=q.device, dtype=dtype).triu(1)  # 0 on/below diagonal
    s = s + mask
    p = torch.softmax(s, dim=-1, dtype=torch.float32).to(dtype)  # softmax in fp32, rounded to bf16
    return p @ v, p


def main(text):
    path = snapshot_download(MODEL, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    ids = tok(text, return_tensors="pt").input_ids[0].cuda()
    pieces = tok.convert_ids_to_tokens(ids.tolist())
    T = len(ids)

    p = "model.layers.0."
    with safe_open(f"{path}/model.safetensors", "pt", device="cuda") as f:
        table = f.get_tensor("model.embed_tokens.weight")
        w_norm = f.get_tensor(p + "input_layernorm.weight")
        wq, bq = f.get_tensor(p + "self_attn.q_proj.weight"), f.get_tensor(p + "self_attn.q_proj.bias")  # [896, 896]
        wk, bk = f.get_tensor(p + "self_attn.k_proj.weight"), f.get_tensor(p + "self_attn.k_proj.bias")  # [128, 896]
        wv, bv = f.get_tensor(p + "self_attn.v_proj.weight"), f.get_tensor(p + "self_attn.v_proj.bias")  # [128, 896]

    # HF reference, eager attention. Recorded: RoPE's cos/sin tables, the attention output before o_proj, and the
    # attention weights p of all 14 heads.
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
    attn, seen = hf.model.layers[0].self_attn, {}
    hooks = [
        attn.register_forward_pre_hook(lambda m, a, kw: seen.update(rope=kw["position_embeddings"]), with_kwargs=True),
        attn.o_proj.register_forward_pre_hook(lambda m, a: seen.update(o=a[0][0])),  # [T, 14 * 64]
        attn.register_forward_hook(lambda m, a, o: seen.update(p=o[1][0])),  # [14, T, T]
    ]
    with torch.no_grad():
        hf(ids[None])
    for h in hooks:
        h.remove()

    # Ours: embedding -> norm -> head 0's q, k, v (rows 0..63 of each projection) -> RoPE -> attention.
    x = table[ids]
    h = rmsnorm_hf_order(x, w_norm)
    # F.linear adds the bias inside the GEMM, before the one rounding to bf16 (as HF's nn.Linear). Writing
    # h @ w.T + b instead rounds twice (after the matmul, after the add): measured, 99 of 256 outputs then differ.
    q = F.linear(h, wq, bq)[:, 0:D]  # computed for all heads, as HF does, then head 0 is sliced
    k = F.linear(h, wk, bk)[:, 0:D]
    v = F.linear(h, wv, bv)[:, 0:D]
    cos, sin = seen["rope"]
    q, k = apply_rotary_pos_emb(q[None, None], k[None, None], cos, sin)  # black box until step 6
    o, prob = attention_one_head(q[0, 0], k[0, 0], v)

    ref = seen["o"][:, 0:D]
    print(f'text: "{text}" -> {T} tokens {pieces}\n')
    torch.testing.assert_close(o, ref, atol=0, rtol=0)
    print(f"head 0 attention output, ours vs HF eager: bit-exact, shape {tuple(o.shape)}")
    torch.testing.assert_close(prob, seen["p"][0], atol=0, rtol=0)
    print("head 0 attention weights, ours vs HF eager: bit-exact")

    # The attention weights of head 0: row = the token asking, column = the token it reads from.
    print("\nhead 0 attention weights p (each row sums to 1; above the diagonal = masked future):")
    print(f"{'':>10}" + "".join(f"{x!r:>10}" for x in pieces))
    for i in range(T):
        print(f"{pieces[i]!r:>10}" + "".join(f"{prob[i, j].item():>10.3f}" if j <= i else f"{'-':>10}" for j in range(T)))

    # All 14 heads (HF's weights): how much of each token's attention goes to the first token.
    p_all = seen["p"].float()  # [14, T, T]
    first = p_all[:, :, 0]  # [14, T]
    print("\nshare of attention on the first token, all 14 heads of layer 0 (min / mean / max over heads):")
    for i in range(1, T):
        print(f"  {pieces[i]!r:>8}: {first[:, i].min():.2f} / {first[:, i].mean():.2f} / {first[:, i].max():.2f}")

    # Hardware view.
    n_heads, n_kv = 14, 2
    params = wq.numel() + bq.numel() + wk.numel() + bk.numel() + wv.numel() + bv.numel() + 896 * 896  # + o_proj
    print(f"\nattention weights (q, k, v, o projections): {params / 1e6:.2f} M = {params * 2 / 2**20:.1f} MiB per layer "
          f"(MLP: 24.9 MiB)")
    for t in (4, 1024, 4096, 32768):
        fl = n_heads * 2 * (2 * t * t * D)  # q@k.T and p@v, full T x T (a causal kernel can skip about half)
        mib = n_heads * t * t * 4 / 2**20  # the fp32 score matrix, if written out
        print(f"  {t:>6} tokens: scores + weighted sum {fl / 1e9:10.3f} GFLOP per layer, score matrix {mib:10.1f} MiB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "The GPU is fast")
