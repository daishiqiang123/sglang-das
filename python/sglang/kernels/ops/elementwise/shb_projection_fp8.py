# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout, SliceLayout

from sglang.srt.utils import is_gfx946_supported


@triton.jit
def _store_channel_fp8(
    values, output, scales, row, cols, width: tl.constexpr, use_reciprocal: tl.constexpr
):
    rounded = values.to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(rounded), axis=0)
    scale = amax * (1.0 / 448.0)
    if use_reciprocal:
        quantized = rounded * tl.div_rn(448.0, amax)
    else:
        quantized = tl.div_rn(rounded, scale)
    quantized = tl.where(
        amax == 0, rounded, tl.minimum(tl.maximum(quantized, -448.0), 448.0)
    )
    tl.store(scales + row, scale)
    tl.store(output + row * width + cols, quantized.to(output.dtype.element_ty))


@triton.jit
def _rms_residual_to_fp8(
    x,
    residual,
    weight,
    output,
    scales,
    width: tl.constexpr,
    eps: tl.constexpr,
    use_reciprocal: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, width)
    address = row * width + cols
    total = tl.load(x + address).to(tl.float32) + tl.load(residual + address).to(
        tl.float32
    )
    tl.store(residual + address, total.to(tl.bfloat16))
    rstd = 1.0 / tl.sqrt(tl.sum(total * total, axis=0) / width + eps)
    values = total * rstd * (1.0 + tl.load(weight + cols).to(tl.float32))
    _store_channel_fp8(values, output, scales, row, cols, width, use_reciprocal)


@gluon.jit
def _rms_residual_to_fp8_two_rows(
    x, residual, weight, output, scales, rows, eps: gl.constexpr, even: gl.constexpr
):
    # gfx946: two waves cooperate on each row. Packing two rows in one
    # workgroup keeps reductions local to the waves that own each row.
    layout: gl.constexpr = BlockedLayout([1, 4], [1, 64], [2, 2], [1, 0])
    row = gl.program_id(0) * 2 + gl.arange(0, 2, layout=SliceLayout(1, layout))
    col = gl.arange(0, 2048, layout=SliceLayout(0, layout))
    offset = row[:, None] * 2048 + col[None, :]
    if even:
        valid = None
        mask = None
        other = None
    else:
        valid = row < rows
        mask = valid[:, None]
        other = 0

    total = gl.load(x + offset, mask, other, cache_modifier=".cg").to(gl.float32)
    total += gl.load(residual + offset, mask, other, cache_modifier=".cg").to(
        gl.float32
    )
    gl.store(residual + offset, total.to(gl.bfloat16), mask, cache_modifier=".cs")

    rstd = 1.0 / gl.sqrt(gl.sum(total * total, 1) * (1.0 / 2048.0) + eps)
    gamma = 1.0 + gl.load(weight + col).to(gl.float32)
    values = (total * rstd[:, None] * gamma[None, :]).to(gl.bfloat16).to(gl.float32)
    peak = gl.max(gl.abs(values), 1)
    quantized = values * gl.div_rn(448.0, peak)[:, None]
    quantized = gl.where(
        peak[:, None] == 0, values, gl.minimum(gl.maximum(quantized, -448.0), 448.0)
    )
    gl.store(scales + row, peak * (1.0 / 448.0), valid)
    gl.store(
        output + offset,
        quantized.to(output.dtype.element_ty),
        mask,
        cache_modifier=".cs",
    )


@triton.jit
def _gate_to_fp8(x, gate, output, scales, width: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, width)
    address = row * width + cols
    values = tl.load(x + address).to(tl.float32)
    gate_values = tl.load(gate + address).to(tl.float32)
    values = values * tl.sigmoid(gate_values)
    _store_channel_fp8(values, output, scales, row, cols, width, True)


def gemma_add_rms_to_fp8(x, residual, weight, eps):
    """Normalize a contiguous BF16 row, then quantize the BF16 result."""
    rows, width = x.shape
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    if (
        rows >= 4096
        and width == 2048
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and is_gfx946_supported(x.device)
    ):
        _rms_residual_to_fp8_two_rows[(triton.cdiv(rows, 2),)](
            x,
            residual,
            weight,
            q,
            scale,
            rows,
            eps,
            even=rows % 2 == 0,
            num_warps=4,
        )
    else:
        _rms_residual_to_fp8[(rows,)](
            x,
            residual,
            weight,
            q,
            scale,
            width,
            eps,
            rows > 16,
            num_warps=4,
        )
    return q, scale


def sigmoid_gate_to_fp8(x, gate):
    """Gate contiguous attention output, then quantize the BF16 result."""
    rows, width = x.shape
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    _gate_to_fp8[(rows,)](x, gate, q, scale, width, num_warps=4 if rows > 16 else 8)
    return q, scale, x.dtype
