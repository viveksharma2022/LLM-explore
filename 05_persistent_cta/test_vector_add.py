"""Correctness of the three work-distribution modes. A bf16 add rounds once, exactly like torch's bf16 add, so the
results must be bit-identical to torch (a + b) for every shape and mode.

    pytest -q 05_persistent_cta/test_vector_add.py
"""

import pytest
import torch

from vector_add import add_dynamic, add_per_chunk, add_static

# tokens x hidden: decode (1 token) to prefill, Qwen (896) and Llama-8B (4096) widths, plus sizes that leave a
# partial last chunk (chunk = 2048 elements).
SHAPES = [(1, 8), (1, 896), (1, 4096), (7, 896), (127, 4096), (1000, 896), (4097, 4096), (3, 2056), (16384, 4096)]
MODES = {"per_chunk": add_per_chunk, "static": add_static, "dynamic": add_dynamic,
         "static_grid1": lambda a, b: add_static(a, b, grid=1), "dynamic_grid3": lambda a, b: add_dynamic(a, b, grid=3)}


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("shape", SHAPES)
def test_bit_exact_vs_torch(shape, mode):
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(*shape, device="cuda", generator=g).bfloat16()
    b = torch.randn(*shape, device="cuda", generator=g).bfloat16()
    torch.testing.assert_close(MODES[mode](a, b), a + b, atol=0, rtol=0)
