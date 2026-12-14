# SPDX-License-Identifier: Apache-2.0
"""BF16 linear adapter. BoltOps owns kernel selection and tuning."""

import torch
from boltops.gemm import gemm_a16w16


def boltops_linear(x, weight, bias=None, out=None):
    """Return None for layouts that must use the caller's standard implementation."""
    if (
        not x.is_cuda
        or x.ndim < 1
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or weight.device != x.device
        or weight.ndim != 2
        or torch.compiler.is_compiling()
    ):
        return None
    n, k = weight.shape
    if x.shape[-1] != k or x.numel() == 0 or n == 0:
        return None
    m = x.numel() // k
    if out is not None and (
        out.shape != (m, n)
        or not out.is_contiguous()
        or out.dtype != x.dtype
        or out.device != x.device
    ):
        return None
    if bias is not None and (
        bias.shape != (n,)
        or bias.dtype != x.dtype
        or bias.device != x.device
        or bias.stride() != (1,)
    ):
        return None
    if weight.stride() not in ((k, 1), (1, n)):
        return None

    result = gemm_a16w16(
        x.contiguous().view(m, k),
        weight,
        bias=bias,
        dtype=x.dtype,
        out=out,
        backend="auto",
    )
    return result.view(*x.shape[:-1], n) if out is None else out
