"""Step 3: the MLP of layer 0 (the second half of the layer), for Qwen2.5-0.5B, checked against Hugging Face.

    h = rmsnorm_2(x)                          [tokens, 896]    post_attention_layernorm (step 2)
    g = h @ W_gate.T                          [tokens, 4864]   gate_proj
    u = h @ W_up.T                            [tokens, 4864]   up_proj
    m = silu(g) * u                           [tokens, 4864]   SwiGLU: silu(g) = g * sigmoid(g)
    x = x + m @ W_down.T                      [tokens, 896]    down_proj, added to the residual stream

Each token goes through the MLP on its own: no numbers move between tokens (that is attention's job, step 4).

Attention is not built yet, so the input is the residual stream right after layer 0's attention, taken from HF with
a forward hook. From there everything is ours (norm, MLP, residual add), and the result must equal HF's layer-0 output.

    python 00_qwen_from_scratch/step3_mlp.py ["any text"]
"""

import sys

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from step2_rmsnorm import rmsnorm_hf_order

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def mlp(h, w_gate, w_up, w_down):
    g = h @ w_gate.T  # [T, 896] x [896, 4864]
    u = h @ w_up.T
    m = F.silu(g) * u  # silu computed in fp32 inside, rounded once to bf16 (as HF's ACT2FN["silu"])
    return m @ w_down.T, g, m  # [T, 4864] x [4864, 896]


def main(text):
    path = snapshot_download(MODEL, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    ids = tok(text, return_tensors="pt").input_ids[0].cuda()

    p = "model.layers.0."
    with safe_open(f"{path}/model.safetensors", "pt", device="cuda") as f:
        w_norm = f.get_tensor(p + "post_attention_layernorm.weight")  # [896]
        w_gate = f.get_tensor(p + "mlp.gate_proj.weight")  # [4864, 896]
        w_up = f.get_tensor(p + "mlp.up_proj.weight")  # [4864, 896]
        w_down = f.get_tensor(p + "mlp.down_proj.weight")  # [896, 4864]

    # HF reference: the stream after attention (input of post_attention_layernorm), the MLP output, the layer output.
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    layer0, seen = hf.model.layers[0], {}
    hooks = [
        layer0.post_attention_layernorm.register_forward_hook(lambda m, i, o: seen.update(x_attn=i[0][0])),
        layer0.mlp.register_forward_hook(lambda m, i, o: seen.update(mlp_out=o[0])),
        layer0.register_forward_hook(lambda m, i, o: seen.update(layer_out=(o[0] if isinstance(o, tuple) else o)[0])),
    ]
    with torch.no_grad():
        hf(ids[None])
    for h in hooks:
        h.remove()

    # Ours: norm -> MLP -> residual add.
    x = seen["x_attn"]  # [T, 896], the only HF value we use
    h = rmsnorm_hf_order(x, w_norm)
    out, g, m = mlp(h, w_gate, w_up, w_down)
    torch.testing.assert_close(out, seen["mlp_out"], atol=0, rtol=0)
    x_new = x + out
    torch.testing.assert_close(x_new, seen["layer_out"], atol=0, rtol=0)
    T = len(ids)
    print(f'text: "{text}" -> {T} tokens {tok.convert_ids_to_tokens(ids.tolist())}\n')
    print(f"MLP output        ours vs HF: bit-exact, shape {tuple(out.shape)}")
    print(f"layer-0 output    ours vs HF: bit-exact (stream after attention + our norm + our MLP + residual add)")

    # Accuracy of the bf16 MLP against the same math in fp32.
    out32, _, _ = mlp(h.float(), w_gate.float(), w_up.float(), w_down.float())
    err = (out.float() - out32).abs().max().item()
    print(f"bf16 MLP vs fp32 MLP (same input): max abs error {err:.2e}, output RMS {out32.pow(2).mean().sqrt():.3f}")

    # What the gate does.
    print(f"\nshapes: h {tuple(h.shape)} -> gate, up {tuple(g.shape)} -> silu(gate)*up {tuple(m.shape)} -> out {tuple(out.shape)}")
    off = (g < 0).float().mean(-1)  # silu(z) for z < 0 lies in [-0.28, 0]: the channel is (mostly) switched off
    print(f"share of the 4864 channels with gate < 0 (silu output in [-0.28, 0]), per token: "
          f"{[round(v, 2) for v in off.tolist()]}")
    print(f"silu: z = -4 -> {F.silu(torch.tensor(-4.)).item():.3f},  z = -1.28 -> {F.silu(torch.tensor(-1.28)).item():.3f} "
          f"(its minimum),  z = 0 -> 0,  z = 4 -> {F.silu(torch.tensor(4.)).item():.3f}")

    # Hardware view: one MLP, one layer.
    hidden, inter = w_gate.shape[1], w_gate.shape[0]
    params = 3 * hidden * inter
    wbytes = params * w_gate.element_size()
    flops_per_tok = 2 * params  # one multiply + one add per weight per token
    print(f"\nweights: 3 x {inter} x {hidden} = {params / 1e6:.2f} M = {wbytes / 2**20:.1f} MiB per layer, "
          f"x 24 layers = {24 * wbytes / 2**20:.0f} MiB")
    print(f"FLOPs per token per layer: 2 x {params / 1e6:.2f} M = {flops_per_tok / 1e6:.1f} MFLOP")
    for tokens in (1, 16, 256, 4096):
        # activations, each touched once: read h, write g and u, write m, write out. The minimum: an unfused
        # silu*mul re-reads g and u and m is read again by down_proj, which adds more.
        act = tokens * (hidden + 2 * inter + inter + hidden) * 2
        print(f"  {tokens:>5} tokens: {tokens * flops_per_tok / 1e9:8.2f} GFLOP, {(wbytes + act) / 2**20:7.1f} MiB moved"
              f" -> {tokens * flops_per_tok / (wbytes + act):6.1f} FLOP/byte")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "The GPU is fast")
