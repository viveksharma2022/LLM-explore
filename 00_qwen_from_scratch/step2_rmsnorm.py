"""Step 2: the residual stream and layer 0's first RMSNorm, for Qwen2.5-0.5B, checked against Hugging Face.

    x = embedding(ids)                       [tokens, 896]   the residual stream starts here
    for each of the 24 layers:
        x = x + attention(rmsnorm_1(x))      each sublayer reads a normalized copy of x
        x = x + mlp(rmsnorm_2(x))            and ADDS its result to x (never replaces it)
    rmsnorm_final(x) -> scores for the next token

This step computes rmsnorm_1 of layer 0 (`model.layers.0.input_layernorm`, 896 learned weights) on the real
embeddings, three ways:
    ours, HF order   fp32 math, round to bf16, multiply by the weight in bf16 (round again)  -> must be bit-exact
    kernel 01        our Triton rmsnorm: fp32 math, one rounding at the end                 -> within bf16 rounding
It then records the size (RMS) of the residual stream after every layer, to show why each sublayer gets a
normalized copy instead of x itself.

    python 00_qwen_from_scratch/step2_rmsnorm.py ["any text"]
"""

import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_triton_rmsnorm"))
from rmsnorm import rmsnorm as rmsnorm_kernel01  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
EPS = 1e-6  # config.json: rms_norm_eps


def rmsnorm_hf_order(x, w, eps=EPS):
    """RMSNorm with Hugging Face's exact rounding order (Qwen2RMSNorm.forward)."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)  # fp32: each row now has RMS 1
    return w * y.to(x.dtype)  # round to bf16, then the bf16 multiply rounds again


def rms(t):
    return t.float().pow(2).mean(-1).sqrt()  # one number per token


def main(text):
    path = snapshot_download(MODEL, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    ids = tok(text, return_tensors="pt").input_ids[0].cuda()
    pieces = tok.convert_ids_to_tokens(ids.tolist())

    with safe_open(f"{path}/model.safetensors", "pt", device="cuda") as f:
        table = f.get_tensor("model.embed_tokens.weight")  # [151936, 896]
        w = f.get_tensor("model.layers.0.input_layernorm.weight")  # [896]
    x = table[ids]  # step 1: the residual stream at layer 0, [tokens, 896] bf16

    # Reference: run HF's whole model once and record (a) its layer-0 norm output, (b) the stream after each layer.
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    layers = hf.model.layers
    seen = {}
    hooks = [layers[0].input_layernorm.register_forward_hook(lambda m, i, o: seen.__setitem__("norm0", o))]
    for n, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(lambda m, i, o, n=n: seen.__setitem__(n, o[0] if isinstance(o, tuple) else o)))
    with torch.no_grad():
        hf(ids[None])
    for h in hooks:
        h.remove()
    ref = seen["norm0"][0]

    # 1. Our RMSNorm, HF rounding order: must be bit-exact.
    ours = rmsnorm_hf_order(x, w)
    torch.testing.assert_close(ours, ref, atol=0, rtol=0)
    print(f'text: "{text}" -> {len(ids)} tokens {pieces}\n')
    print(f"layer 0 input_layernorm, ours (HF rounding order) vs HF: bit-exact, shape {tuple(ours.shape)}")

    # 2. Kernel 01 (one rounding at the end): differences are bf16 rounding only.
    k01 = rmsnorm_kernel01(x, w, EPS)
    exact = rmsnorm_hf_order(x.float(), w.float())  # fp32 throughout: the "true" answer
    torch.testing.assert_close(k01, ref, atol=2e-2, rtol=1.6e-2)  # bf16 has 8 mantissa bits: 1 step = 2^-8 = 0.4%
    d = (k01.float() - ref.float()).abs()
    print(f"kernel 01 vs HF: {int((d > 0).sum())} of {d.numel()} values differ, max abs diff {d.max():.2e}")
    print(f"error vs fp32 truth: kernel 01 max {(k01.float() - exact).abs().max():.2e}, "
          f"HF max {(ref.float() - exact).abs().max():.2e}")

    # 3. What the norm does to the numbers.
    print(f"\nlayer-0 norm weights: min {w.min():.3f}, median {w.float().median():.3f}, max {w.max():.3f} (learned, not 1)")
    print(f"RMS per token  before norm (embedding): {[round(v, 4) for v in rms(x).tolist()]}")
    print(f"               after norm, before x w : {[round(v, 3) for v in rms(rmsnorm_hf_order(x, torch.ones_like(w))).tolist()]}")

    # 4. The residual stream grows layer by layer; each sublayer still sees a normalized copy.
    print("\nRMS of the residual stream x, per token, after each layer:")
    print(f"{'after':>8}  " + "  ".join(f"{p!r:>10}" for p in pieces))
    print(f"{'embed':>8}  " + "  ".join(f"{v:>10.3f}" for v in rms(x).tolist()))
    for n in range(len(layers)):
        print(f"{'layer ' + str(n):>8}  " + "  ".join(f"{v:>10.3f}" for v in rms(seen[n][0]).tolist()))

    # 5. Hardware view of one RMSNorm.
    hidden, b = x.shape[1], x.element_size()
    norms = 2 * len(layers) + 1
    print(f"\nper token, one RMSNorm reads {hidden * b:,} B and writes {hidden * b:,} B (+ {hidden * b:,} B of weights, "
          f"shared by all tokens); {norms} RMSNorms per forward pass ({len(layers)} layers x 2 + 1 final)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "The GPU is fast")
