"""Step 1: text -> tokens -> embedding vectors, for Qwen2.5-0.5B, checked against Hugging Face.

    text   "The GPU is fast"
    tokens a few integers                    the tokenizer splits text into pieces from a fixed vocabulary (151,665
                                             pieces; the embedding table is padded to 151,936 rows)
    embed  tokens x 896 bf16 matrix          row i of the embedding table, for each token id i

The embedding step is a gather: row `id` of a [vocab, hidden] table. Our version indexes the safetensors weight
directly; the reference is HF's model.embed_tokens. They must match exactly (same bf16 values, no arithmetic).

    python 00_qwen_from_scratch/step1_tokens_embedding.py ["any text"]
"""

import sys

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def main(text):
    path = snapshot_download(MODEL, local_files_only=True)  # the files vLLM already downloaded; no network
    tok = AutoTokenizer.from_pretrained(path)

    # 1. Tokenize: text -> integer ids. Each id names one piece of text in the vocabulary.
    ids = tok(text, return_tensors="pt").input_ids[0]
    print(f'text: "{text}"\n')
    print(f"{'pos':>3}  {'token id':>8}  piece")
    for pos, i in enumerate(ids.tolist()):
        print(f"{pos:>3}  {i:>8}  {tok.convert_ids_to_tokens(i)!r}")

    # 2. Embed: gather one row of the [vocab, hidden] table per token.
    with safe_open(f"{path}/model.safetensors", "pt", device="cuda") as f:
        table = f.get_tensor("model.embed_tokens.weight")  # [151936, 896] bf16
    ours = table[ids.cuda()]  # [tokens, 896]

    # Reference: Hugging Face's own embedding layer.
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    with torch.no_grad():
        ref = hf.model.embed_tokens(ids.cuda()[None])[0]
    torch.testing.assert_close(ours, ref, atol=0, rtol=0)  # a gather does no math: must be bit-exact
    print(f"\nembedding output: {tuple(ours.shape)} {ours.dtype}, bit-exact match with HF: yes")
    print(f"first 6 numbers of token 0's vector: {[round(v, 4) for v in ours[0, :6].float().tolist()]}")

    # 3. The same numbers in hardware terms.
    vocab, hidden = table.shape
    b = table.element_size()
    total = sum(p.numel() for p in hf.parameters()) * b
    print(f"\nembedding table: {vocab:,} x {hidden} x {b} B = {vocab * hidden * b / 2**20:.0f} MiB "
          f"= {vocab * hidden * b / total:.0%} of all {total / 2**20:.0f} MiB of weights")
    print(f"per token, the gather reads one row: {hidden} x {b} B = {hidden * b:,} B")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "The GPU is fast")
