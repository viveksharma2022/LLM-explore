"""Numerical validation of the Triton RMSNorm kernels against an fp32 PyTorch reference.

Tolerances are set from output rounding. The kernel accumulates in fp32 and rounds once at the store, so the
expected error is about half an ulp of the output dtype: 2^-11 ~ 4.9e-4 (fp16) and 2^-8 ~ 3.9e-3 (bf16) relative.
"""

import pytest
import torch

from rmsnorm import fused_add_rmsnorm, rmsnorm, rmsnorm_hf, rmsnorm_ref_fp32

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DTYPES = [torch.float32, torch.float16, torch.bfloat16]
# atol/rtol per dtype for torch.testing.assert_close: |out - ref| <= atol + rtol * |ref|
TOL = {
    torch.float32: dict(atol=1e-5, rtol=1e-5),
    torch.float16: dict(atol=2e-3, rtol=2e-3),
    torch.bfloat16: dict(atol=1.6e-2, rtol=1.6e-2),
}
# Standard model widths (Qwen2.5-0.5B: 896, 1.5B: 1536, 7B: 3584; LLaMA: 4096, 5120, 8192) plus
# non-power-of-two widths that exercise the masked tail and the unaligned (no 16B vector) load path.
HIDDEN = [128, 896, 1536, 3584, 4096, 8192, 1, 7, 127, 1000, 4097, 5123]
ROWS = [1, 7, 1000]


def _inputs(M, N, dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(M, N, device="cuda", dtype=torch.float32, generator=g).to(dtype)
    w = (1.0 + 0.1 * torch.randn(N, device="cuda", generator=g)).to(dtype)  # non-trivial weight
    return x, w


def _err(out, ref):
    d = (out.float() - ref).abs()
    return d.max().item(), (d / ref.abs().clamp_min(1e-6)).max().item()


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("N", HIDDEN)
@pytest.mark.parametrize("M", ROWS)
def test_rmsnorm_matches_fp32_reference(M, N, dtype):
    x, w = _inputs(M, N, dtype)
    out = rmsnorm(x, w, eps=1e-6)
    ref = rmsnorm_ref_fp32(x, w, eps=1e-6)
    assert out.dtype == dtype and out.shape == x.shape
    torch.testing.assert_close(out.float(), ref, **TOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("N", HIDDEN)
@pytest.mark.parametrize("M", ROWS)
def test_fused_add_rmsnorm_matches_fp32_reference(M, N, dtype):
    x, w = _inputs(M, N, dtype, seed=1)
    res, _ = _inputs(M, N, dtype, seed=2)
    z_ref = x.float() + res.float()  # fp32 sum, unrounded
    y_ref = rmsnorm_ref_fp32(z_ref, w, eps=1e-6)

    res_k = res.clone()
    y = fused_add_rmsnorm(x, res_k, w, eps=1e-6)
    torch.testing.assert_close(res_k.float(), z_ref, **TOL[dtype])  # in-place residual update
    torch.testing.assert_close(y.float(), y_ref, **TOL[dtype])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
def test_no_worse_than_hf_eager(dtype):
    """Our error vs fp32 truth should not exceed the HuggingFace eager implementation's error."""
    x, w = _inputs(4096, 4096, dtype)
    ref = rmsnorm_ref_fp32(x, w)
    ours, _ = _err(rmsnorm(x, w), ref)
    hf, _ = _err(rmsnorm_hf(x, w), ref)
    assert ours <= hf * 1.01 + 1e-7, f"max abs err ours={ours:.3e} hf={hf:.3e}"


def test_3d_input_and_strided_rows():
    """[batch, seq, hidden] input, and rows that are a slice of a wider buffer (row stride != N)."""
    x3, w = _inputs(4 * 33, 4096, torch.bfloat16)
    x3 = x3.view(4, 33, 4096)
    torch.testing.assert_close(rmsnorm(x3, w).float(), rmsnorm_ref_fp32(x3, w), **TOL[torch.bfloat16])

    wide, _ = _inputs(257, 4096 + 64, torch.float16)
    xs = wide[:, :4096]  # non-contiguous view, stride(0) = 4160
    assert not xs.is_contiguous()
    torch.testing.assert_close(rmsnorm(xs, w.half()).float(), rmsnorm_ref_fp32(xs, w.half()), **TOL[torch.float16])


def test_large_magnitude_fp16_does_not_overflow():
    """x ~ 1000 in fp16: x^2 = 1e6 overflows fp16 (max 65504). The fp32 accumulation must keep this finite."""
    x, w = _inputs(64, 4096, torch.float16)
    x = (x.float() * 1000).clamp(-60000, 60000).half()
    out = rmsnorm(x, w)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), rmsnorm_ref_fp32(x, w), **TOL[torch.float16])


def test_zero_row_is_finite():
    x, w = _inputs(8, 4096, torch.bfloat16)
    x[3].zero_()
    out = rmsnorm(x, w)
    assert torch.isfinite(out).all() and (out[3] == 0).all()


def test_rejects_rows_too_large_for_single_pass():
    x, w = _inputs(1, 65536, torch.float16)
    with pytest.raises(ValueError):
        rmsnorm(x, w)
