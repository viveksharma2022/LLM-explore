"""Step 6: RoPE (rotary position embedding), and with it all of layer 0 built from our own code.

Attention scores are dot products of contents: without position information, a token cannot tell "A B C" from
"B A C". RoPE adds position by rotating q and k:

    split each 64-number head vector into 32 pairs (x_i, x_{i+32}), i = 0..31       (HF's rotate_half layout)
    rotate pair i by the angle  position * theta_i,   theta_i = 1e6 ** (-2i / 64)   (rope_theta = 1e6)

so pair 0 turns by 1 radian per token, pair 31 by 1.5e-6 radian per token. Only q and k are rotated, not v.
Because both are rotated, the score q_m . k_n depends on the positions only through m - n (relative position).

This step: (1) our cos/sin tables and rotation, checked bit-exact against HF; (2) all of layer 0 from our own code
(steps 1-6), checked bit-exact against HF's layer-0 output; (3) two measurements of what RoPE does.

    python 00_qwen_from_scratch/step6_rope.py ["any text"]
"""

import sys

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from step2_rmsnorm import rmsnorm_hf_order
from step3_mlp import mlp
from step5_attention_gqa import attention_gqa

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
THETA, D = 1e6, 64  # config.json rope_theta, head_dim


def rope_tables(T, dtype=torch.bfloat16, device="cuda"):
    """cos, sin: [1, T, 64]. Angle for position m and pair i: m * theta_i, repeated for both halves of the head."""
    inv_freq = 1.0 / (THETA ** (torch.arange(0, D, 2, dtype=torch.float) / D))  # [32], on the CPU as in HF
    pos = torch.arange(T, device=device)[None]  # [1, T]
    ang = pos[..., None].float() * inv_freq.to(device)  # [1, T, 32] in fp32
    ang = torch.cat((ang, ang), dim=-1)  # [1, T, 64]: pair i is (i, i + 32)
    return ang.cos().to(dtype), ang.sin().to(dtype)


def rotate_half(x):
    """(x1, x2) -> (-x2, x1) for the two halves: with cos/sin this rotates every pair (x_i, x_{i+32})."""
    return torch.cat((-x[..., D // 2:], x[..., : D // 2]), dim=-1)


def apply_rope(q, k, cos, sin):
    """q, k: [..., T, 64]; cos, sin: [1, T, 64]. 2-D rotation of each pair: (a, b) -> (a cos - b sin, b cos + a sin)."""
    cos, sin = cos[:, None], sin[:, None]  # broadcast over heads
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def layer0(x, w, cos, sin, rope=apply_rope):
    """All of layer 0. x: [T, 896] embeddings. w: dict of layer-0 weights."""
    attn, _ = attention_gqa(rmsnorm_hf_order(x, w["in_norm"]), w["wq"], w["bq"], w["wk"], w["bk"], w["wv"], w["bv"],
                            w["wo"], cos, sin, rope=rope)
    x = x + attn
    out, _, _ = mlp(rmsnorm_hf_order(x, w["post_norm"]), w["gate"], w["up"], w["down"])
    return x + out


def main(text):
    path = snapshot_download(MODEL, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    ids = tok(text, return_tensors="pt").input_ids[0].cuda()
    pieces = tok.convert_ids_to_tokens(ids.tolist())
    T = len(ids)

    p = "model.layers.0."
    names = {"in_norm": "input_layernorm.weight", "post_norm": "post_attention_layernorm.weight",
             "wq": "self_attn.q_proj.weight", "bq": "self_attn.q_proj.bias", "wk": "self_attn.k_proj.weight",
             "bk": "self_attn.k_proj.bias", "wv": "self_attn.v_proj.weight", "bv": "self_attn.v_proj.bias",
             "wo": "self_attn.o_proj.weight", "gate": "mlp.gate_proj.weight", "up": "mlp.up_proj.weight",
             "down": "mlp.down_proj.weight"}
    with safe_open(f"{path}/model.safetensors", "pt", device="cuda") as f:
        table = f.get_tensor("model.embed_tokens.weight")
        w = {k: f.get_tensor(p + n) for k, n in names.items()}

    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
    layer, seen = hf.model.layers[0], {}
    hooks = [
        layer.self_attn.register_forward_pre_hook(lambda m, a, kw: seen.update(rope=kw["position_embeddings"]),
                                                  with_kwargs=True),
        layer.register_forward_hook(lambda m, a, o: seen.update(out=(o[0] if isinstance(o, tuple) else o)[0])),
    ]
    with torch.no_grad():
        hf(ids[None])
    for hk in hooks:
        hk.remove()
    print(f'text: "{text}" -> {T} tokens {pieces}\n')

    # 1. Our tables and rotation vs HF.
    cos, sin = rope_tables(T)
    torch.testing.assert_close(cos, seen["rope"][0], atol=0, rtol=0)
    torch.testing.assert_close(sin, seen["rope"][1], atol=0, rtol=0)
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(1, 14, T, D, device="cuda", generator=g).bfloat16()
    k = torch.randn(1, 2, T, D, device="cuda", generator=g).bfloat16()
    for a, b in zip(apply_rope(q, k, cos, sin), apply_rotary_pos_emb(q, k, cos, sin)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    print("cos/sin tables and the rotation of q, k  ours vs HF: bit-exact")

    # 2. All of layer 0 from our own code.
    x = table[ids]
    out = layer0(x, w, cos, sin)
    torch.testing.assert_close(out, seen["out"], atol=0, rtol=0)
    print(f"layer 0 output (embedding -> attention with our RoPE -> MLP)  ours vs HF: bit-exact, {tuple(out.shape)}")

    # 3a. The rotation speeds of the 32 pairs.
    inv_freq = 1.0 / (THETA ** (torch.arange(0, D, 2, dtype=torch.float64) / D))
    turn = 2 * torch.pi / inv_freq  # tokens per full turn
    print(f"\nrotation per token: pair 0 {inv_freq[0]:.3g} rad (a full turn every {turn[0]:.1f} tokens), "
          f"pair 15 {inv_freq[15]:.3g} rad ({turn[15]:,.0f} tokens), pair 31 {inv_freq[31]:.3g} rad ({turn[31]:,.0f} tokens)")

    # 3b. The score depends only on the distance m - n: the same q and k placed at different absolute positions.
    qv = torch.randn(D, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    kv = torch.randn(D, dtype=torch.float64, generator=torch.Generator().manual_seed(2))

    def score(m, n):  # fp64 rotation, so rounding does not hide the property
        def rot(v, pos):
            a = torch.cat((pos * inv_freq, pos * inv_freq))
            return v * a.cos() + torch.cat((-v[D // 2:], v[: D // 2])) * a.sin()
        return (rot(qv, m) @ rot(kv, n)).item()

    print("\nsame q and k vectors, placed at query position m and key position n (fp64):")
    for m, n in [(3, 0), (103, 100), (30003, 30000), (10, 0), (100, 0), (0, 0)]:
        print(f"  m = {m:>5}, n = {n:>5}, distance {m - n:>3}: score {score(m, n):+.6f}")

    # 3c. Without RoPE, order is invisible: swap the first two tokens, the last token's output does not change.
    perm = torch.tensor([1, 0] + list(range(2, T)), device="cuda")
    no_rope = lambda q, k, cos, sin: (q, k)  # noqa: E731
    for label, rope in [("without RoPE", no_rope), ("with RoPE   ", apply_rope)]:
        a = layer0(table[ids], w, cos, sin, rope=rope)[-1]
        b = layer0(table[ids[perm]], w, cos, sin, rope=rope)[-1]
        print(f"{label}: last token's layer-0 output, '{pieces[0]} {pieces[1]} ...' vs "
              f"'{pieces[1]} {pieces[0]} ...': max difference {(a.float() - b.float()).abs().max():.4f}")

    # Hardware view.
    n = (14 + 2) * D  # q and k numbers per token per layer
    print(f"\nRoPE per token per layer: rotates {n} numbers (q 896 + k 128): reads {n * 2:,} B, writes {n * 2:,} B, "
          f"~3 FLOP per number -> ~{3 * n / (4 * n):.2f} FLOP/byte; the cos/sin table is {D * 2 * 2} B per position")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "The GPU is fast")
