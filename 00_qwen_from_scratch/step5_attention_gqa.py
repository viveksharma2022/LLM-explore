"""Step 5: all 14 attention heads of layer 0 with grouped-query attention (GQA), o_proj and the residual add.

    q = F.linear(h, Wq, bq)   [T, 896] -> 14 query heads x 64
    k = F.linear(h, Wk, bk)   [T, 128] ->  2 key heads   x 64
    v = F.linear(h, Wv, bv)   [T, 128] ->  2 value heads x 64
    q, k = rope(q, k)                      (step 6; HF's function is used as is here)
    query heads 0-6 read key/value head 0, query heads 7-13 read key/value head 1  (GQA: 14 / 2 = 7 per group)
    o_h = softmax(q_h @ k_g.T / 8 + causal mask) @ v_g     per head h, with group g = h // 7     [T, 64] each
    o   = concat(o_0 .. o_13)              [T, 896]
    x   = x + o @ Wo.T                     o_proj mixes the heads; the result is added to the residual stream

Input: ours from steps 1-2. Together with step 3 (norm + MLP + residual add) this is all of layer 0 except RoPE.
The stream after attention must equal HF's (eager attention) bit for bit.

    python 00_qwen_from_scratch/step5_attention_gqa.py ["any text"]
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
N_HEADS, N_KV, D = 14, 2, 64
GROUP = N_HEADS // N_KV  # 7 query heads per key/value head


def attention_gqa(h, wq, bq, wk, bk, wv, bv, wo, cos, sin, rope=apply_rotary_pos_emb):
    """Layer attention, h: [T, 896] normalized stream. Returns (o_proj output [T, 896], weights [14, T, T]).
    rope(q, k, cos, sin) rotates q [1, 14, T, 64] and k [1, 2, T, 64]; HF's function by default, ours from step 6."""
    T = h.shape[0]
    q = F.linear(h, wq, bq).view(T, N_HEADS, D).transpose(0, 1)  # [14, T, 64]
    k = F.linear(h, wk, bk).view(T, N_KV, D).transpose(0, 1)  # [2, T, 64]
    v = F.linear(h, wv, bv).view(T, N_KV, D).transpose(0, 1)  # [2, T, 64]
    q, k = rope(q[None], k[None], cos, sin)  # HF's function unless step 6 passes ours
    q, k = q[0], k[0]
    # GQA: give every query head its group's key/value head. 0,0,0,0,0,0,0,1,1,1,1,1,1,1
    k = k.repeat_interleave(GROUP, dim=0)  # [14, T, 64]  (a copy here; a real kernel just indexes head // 7)
    v = v.repeat_interleave(GROUP, dim=0)
    s = (q @ k.transpose(1, 2)) * (1 / math.sqrt(D))  # [14, T, T], all heads in one batched matmul
    s = s + torch.full((T, T), torch.finfo(h.dtype).min, device=h.device, dtype=h.dtype).triu(1)
    p = torch.softmax(s, dim=-1, dtype=torch.float32).to(h.dtype)
    o = (p @ v).transpose(0, 1).reshape(T, N_HEADS * D)  # [T, 896]: head 0's 64 numbers, then head 1's, ...
    return F.linear(o, wo), p  # o_proj has no bias


def main(text):
    path = snapshot_download(MODEL, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    ids = tok(text, return_tensors="pt").input_ids[0].cuda()
    pieces = tok.convert_ids_to_tokens(ids.tolist())
    T = len(ids)

    p = "model.layers.0."
    with safe_open(f"{path}/model.safetensors", "pt", device="cuda") as f:
        g = lambda n: f.get_tensor(p + n)  # noqa: E731
        table = f.get_tensor("model.embed_tokens.weight")
        w_norm = g("input_layernorm.weight")
        wq, bq, wk, bk, wv, bv = (g(f"self_attn.{a}_proj.{b}") for a in "qkv" for b in ("weight", "bias"))
        wo = g("self_attn.o_proj.weight")  # [896, 896]

    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
    layer0, seen = hf.model.layers[0], {}
    hooks = [
        layer0.self_attn.register_forward_pre_hook(lambda m, a, kw: seen.update(rope=kw["position_embeddings"]),
                                                   with_kwargs=True),
        layer0.self_attn.register_forward_hook(lambda m, a, o: seen.update(attn=o[0][0], p=o[1][0])),
        layer0.post_attention_layernorm.register_forward_hook(lambda m, a, o: seen.update(x_attn=a[0][0])),
    ]
    with torch.no_grad():
        hf(ids[None])
    for hk in hooks:
        hk.remove()

    x = table[ids]
    attn_out, prob = attention_gqa(rmsnorm_hf_order(x, w_norm), wq, bq, wk, bk, wv, bv, wo, *seen["rope"])
    x_attn = x + attn_out

    torch.testing.assert_close(prob, seen["p"], atol=0, rtol=0)
    torch.testing.assert_close(attn_out, seen["attn"], atol=0, rtol=0)
    torch.testing.assert_close(x_attn, seen["x_attn"], atol=0, rtol=0)
    print(f'text: "{text}" -> {T} tokens {pieces}\n')
    print("attention weights, 14 heads   ours vs HF eager: bit-exact")
    print(f"o_proj output                 ours vs HF eager: bit-exact, shape {tuple(attn_out.shape)}")
    print("stream after attention (x + o) ours vs HF eager: bit-exact")

    # What the last token reads, per head. Heads in the same group share keys and values but not queries.
    last = T - 1
    print(f"\nattention weights of the last token {pieces[last]!r}, per head (row sums to 1):")
    print(f"{'head':>6} {'kv':>3}" + "".join(f"{x!r:>10}" for x in pieces))
    for hd in range(N_HEADS):
        print(f"{hd:>6} {hd // GROUP:>3}" + "".join(f"{prob[hd, last, j].item():>10.3f}" for j in range(T)))

    # Hardware view: what GQA saves.
    b = x.element_size()
    kv_gqa, kv_mha = 2 * N_KV * D * b, 2 * N_HEADS * D * b  # k and v, per token per layer
    print(f"\nKV cache per token per layer: 2 (k, v) x {N_KV} heads x {D} x {b} B = {kv_gqa} B "
          f"(14 kv heads would need {kv_mha} B, {kv_mha // kv_gqa}x more)")
    print(f"KV cache per token, 24 layers: {24 * kv_gqa / 1024:.0f} KiB (14 kv heads: {24 * kv_mha / 1024:.0f} KiB)")
    flops = GROUP * 4 * D  # per cached token and kv head, in decode: 7 query heads x (q.k + p*v) x 64 x 2 FLOP
    print(f"decode attention, per cached token and kv head: reads {2 * D * b} B (k + v), does {flops} FLOP "
          f"({GROUP} query heads) -> {flops / (2 * D * b):.0f} FLOP/byte (one query head per kv head: "
          f"{4 * D / (2 * D * b):.0f})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "The GPU is fast")
