"""Python entry points for setup_add.cu: y = (x + r) * gamma with a per-CTA setup step of adjustable size.

    setup_add_normal(x, r, gamma, setup_iters)       one CTA per 2048-element chunk, setup in every CTA
    setup_add_persistent(x, r, gamma, setup_iters)   SMs x CTAs/SM, setup once per CTA
"""

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
_ext = load(name="persistent_setup_add", sources=[str(Path(__file__).resolve().parent / "setup_add.cu")],
            extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_89,code=sm_89"])

SMS = torch.cuda.get_device_properties(0).multi_processor_count


def ctas_per_sm() -> int:
    return _ext.ctas_per_sm()


def persistent_grid() -> int:
    return SMS * ctas_per_sm()


def setup_add_normal(x, r, gamma, setup_iters=0):
    return _ext.setup_add(x, r, gamma, 0, setup_iters)


def setup_add_persistent(x, r, gamma, setup_iters=0, grid=None):
    return _ext.setup_add(x, r, gamma, grid or persistent_grid(), setup_iters)


def reference(x, r, gamma):
    return ((x.float() + r.float()) * gamma.float()).bfloat16()
