"""Python entry points for vector_add.cu (built on first import; sm_89 SASS only, no PTX JIT needed).

    add_per_chunk(a, b)     one CTA per chunk of 2048 elements
    add_static(a, b)        SMs x CTAs/SM, CTA b does chunks b, b + grid, ... (grid-stride loop)
    add_dynamic(a, b)       same grid, each CTA takes the next chunk from an atomic counter
"""

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
_ext = load(name="persistent_vector_add", sources=[str(Path(__file__).resolve().parent / "vector_add.cu")],
            extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_89,code=sm_89"])

SMS = torch.cuda.get_device_properties(0).multi_processor_count
CHUNK = 2048


def ctas_per_sm() -> int:
    return _ext.ctas_per_sm()


def persistent_grid() -> int:
    return SMS * ctas_per_sm()


def add_per_chunk(a, b):
    return _ext.add(a, b, 0)


def add_static(a, b, grid=None):
    return _ext.add(a, b, grid or persistent_grid())


def add_dynamic(a, b, grid=None):
    return _ext.add(a, b, grid or persistent_grid(), True)


def add_traced(a, b, grid, dynamic=False):
    """Returns (c, trace [CTAs, 3]): SM id, chunks done, finish time in ns. grid <= 0: per-chunk mode."""
    n_chunks = -(-a.numel() // CHUNK)
    trace = torch.zeros(min(grid if grid > 0 else n_chunks, n_chunks), 3, dtype=torch.int64, device=a.device)
    return _ext.add(a, b, grid, dynamic, trace), trace


def aux(x, ctas):
    _ext.aux(x, ctas)
