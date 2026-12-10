"""Step 7: the whole model. Token ids in, next-token scores (logits) out.

    x = embed[ids]                  [T, 896]       step 1
    x = layer(x) 24 times           [T, 896]       steps 2-6 (same code, different weights per layer)
    h = rmsnorm(x, final_norm)      [T, 896]       one last RMSNorm
    logits = h @ embed.T            [T, 151936]    lm_head: reuses the embedding table

Row t of the logits = scores for the token that comes after position t. Generation uses only the last row.

    python 00_qwen_from_scratch/step7_full_model.py ["any text"]
"""

import sys

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from step2_rmsnorm import rmsnorm_hf_order
from step6_rope import layer0 as layer  # step 6's layer works for any layer: only the weights differ
from step6_rope import rope_tables

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# short name -> name in the weight file (after "model.layers.<i>.")
NAMES = {"in_norm": "input_layernorm.weight", "post_norm": "post_attention_layernorm.weight",
         "wq": "self_attn.q_proj.weight", "bq": "self_attn.q_proj.bias",
         "wk": "self_attn.k_proj.weight", "bk": "self_attn.k_proj.bias",
         "wv": "self_attn.v_proj.weight", "bv": "self_attn.v_proj.bias",
         "wo": "self_attn.o_proj.weight",
         "gate": "mlp.gate_proj.weight", "up": "mlp.up_proj.weight", "down": "mlp.down_proj.weight"}


def model(ids, embed, layers, final_norm):
    """ids [T] -> logits [T, 151936]"""
    cos, sin = rope_tables(len(ids))
    x = embed[ids]
    for w in layers:
        x = layer(x, w, cos, sin)
    h = rmsnorm_hf_order(x, final_norm)
    return h @ embed.T


def main(text):
    path = snapshot_download(MODEL, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    ids = tok(text, return_tensors="pt").input_ids[0].cuda()
    print(f'text: "{text}" -> {len(ids)} tokens {tok.convert_ids_to_tokens(ids.tolist())}\n')

    # Load the weights: the embedding table, 24 layers, the final norm. There is no lm_head weight in the file.
    with safe_open(f"{path}/model.safetensors", "pt", device="cuda") as f:
        embed = f.get_tensor("model.embed_tokens.weight")  # [151936, 896]
        final_norm = f.get_tensor("model.norm.weight")  # [896]
        layers = []
        for i in range(24):
            layers.append({short: f.get_tensor(f"model.layers.{i}.{name}") for short, name in NAMES.items()})

    # 1. Our logits vs HF's.
    logits = model(ids, embed, layers, final_norm)
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="eager").cuda()
    with torch.no_grad():
        hf_logits = hf(ids[None]).logits[0]
    torch.testing.assert_close(logits, hf_logits, atol=0, rtol=0)
    print(f"logits {tuple(logits.shape)}  ours vs HF: bit-exact")

    # 2. The next token: softmax of the last row, top 5.
    p = torch.softmax(logits[-1].float(), dim=-1)
    print("\nnext token, top 5:")
    for prob, i in zip(*p.topk(5)):
        print(f"  {tok.decode(i)!r:>12}  p = {prob:.3f}")

    # 3. Every row is a prediction for the token after that position.
    print("\nwhat each row predicts:")
    for t in range(len(ids)):
        print(f"  after {tok.decode(ids[: t + 1])!r:<30} -> {tok.decode(logits[t].argmax())!r}")

    # 4. Logit lens: run the layers one by one; after each, apply the final norm + lm_head to the last token.
    answer = p.argmax()
    print(f"\nafter which layer does {tok.decode(answer)!r} become the top guess?")
    cos, sin = rope_tables(len(ids))
    x = embed[ids]
    for i in range(24):
        x = layer(x, layers[i], cos, sin)
        scores = rmsnorm_hf_order(x[-1], final_norm) @ embed.T  # [151936]
        rank = (scores > scores[answer]).sum().item() + 1
        print(f"  layer {i:>2}: top guess {tok.decode(scores.argmax())!r:<12}  rank of the answer {rank:,}")

    # Hardware view: bytes per decode step (batch 1 reads every weight once).
    total = embed.numel() + final_norm.numel() + sum(t.numel() for w in layers for t in w.values())
    print(f"\nweights: {total / 1e6:.1f} M parameters, {total * 2 / 1e6:.0f} MB in bf16")
    print(f"  embedding/lm_head table: {embed.numel() * 2 / 1e6:.0f} MB = {embed.numel() / total:.1%} of all bytes")
    print(f"  one decode step at 256 GB/s: >= {total * 2 / 256e9 * 1e3:.2f} ms -> <= {256e9 / (total * 2):.0f} tokens/s")


if __name__ == "__main__":
    with torch.no_grad():
        main(sys.argv[1] if len(sys.argv) > 1 else "The capital of France is")
