"""Correctness of setup_add in both modes and for several setup sizes. The kernel does the same fp32 operations as
the reference ((x + r) in fp32, times gamma, one rounding to bf16), and the setup FMAs leave gamma unchanged, so the
results must be bit-identical.

    pytest -q 05_persistent_cta/test_setup_add.py
"""

import pytest
import torch

from setup_add import reference, setup_add_normal, setup_add_persistent

SHAPES = [(1, 8), (1, 896), (7, 896), (127, 4096), (1000, 896), (4097, 4096), (3, 2056), (5, 1000)]
MODES = {"normal": setup_add_normal, "persistent": setup_add_persistent,
         "persistent_grid1": lambda x, r, g, s: setup_add_persistent(x, r, g, s, grid=1)}


@pytest.mark.parametrize("setup_iters", [0, 1, 64])
@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("shape", SHAPES)
def test_bit_exact(shape, mode, setup_iters):
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(*shape, device="cuda", generator=g).bfloat16()
    r = torch.randn(*shape, device="cuda", generator=g).bfloat16()
    gamma = (1 + 0.1 * torch.randn(shape[1], device="cuda", generator=g)).bfloat16()
    torch.testing.assert_close(MODES[mode](x, r, gamma, setup_iters), reference(x, r, gamma), atol=0, rtol=0)
