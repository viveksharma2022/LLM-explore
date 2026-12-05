"""vLLM smoke test under the 0.78 VRAM cap. Usage: python smoke_vllm.py [model]"""
import sys
import time

from vllm import LLM, SamplingParams

model = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
llm = LLM(model, gpu_memory_utilization=0.78, max_model_len=4096, dtype="bfloat16")

prompts = ["Explain why LLM decode is memory-bandwidth bound in two sentences."] * 32
sp = SamplingParams(max_tokens=128, temperature=0.0)
llm.generate(prompts[:2], sp)  # warmup

t = time.perf_counter()
outs = llm.generate(prompts, sp)
dt = time.perf_counter() - t
ntok = sum(len(o.outputs[0].token_ids) for o in outs)
print(f"\n[vllm ok] batch=32  {ntok} tokens in {dt:.2f}s -> {ntok / dt:.0f} tok/s")
print("sample:", outs[0].outputs[0].text[:200].replace("\n", " "))
