# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl


@triton.jit
def _gated_rms_heads(x, z, weight, offsets, lanes, eps):
    values = tl.load(x + offsets).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(values * values, axis=1) * (1.0 / 128.0) + eps)
    gamma = tl.load(weight + lanes).to(tl.float32)
    gate = tl.load(z + offsets).to(tl.float32)
    values = (values * rstd[:, None]) * gamma[None, :]
    values *= gate * tl.sigmoid(gate)
    # The separate quantizer reads the rounded BF16 gated RMSNorm output.
    return values.to(tl.bfloat16)


@triton.jit
def _quantize_rows(values, peak):
    inverse = tl.div_rn(448.0, tl.where(peak == 0, 1.0, peak))
    return tl.minimum(tl.maximum(values * inverse, -448.0), 448.0)


@triton.jit
def _gdn_gated_rms_fp8(
    x,
    z,
    weight,
    out,
    scales,
    eps: tl.constexpr,
):
    token = tl.program_id(0)
    lanes = tl.arange(0, 128)
    heads = tl.arange(0, 32)
    offsets = token * 4096 + heads[:, None] * 128 + lanes[None, :]
    values = _gated_rms_heads(x, z, weight, offsets, lanes, eps).to(tl.float32)
    peak = tl.max(tl.max(tl.abs(values), axis=1), axis=0)
    tl.store(scales + token, peak * (1.0 / 448.0))
    tl.store(out + offsets, _quantize_rows(values, peak).to(out.dtype.element_ty))


@triton.jit
def _gdn_gated_rms_partial(
    x,
    z,
    weight,
    scratch,
    peaks,
    eps: tl.constexpr,
    HEADS: tl.constexpr,
):
    tile = tl.program_id(0)
    lanes = tl.arange(0, 128)
    heads = tl.arange(0, HEADS)
    offsets = tile * (HEADS * 128) + heads[:, None] * 128 + lanes[None, :]
    values = _gated_rms_heads(x, z, weight, offsets, lanes, eps)
    peak = tl.max(tl.max(tl.abs(values.to(tl.float32)), axis=1), axis=0)
    tl.store(scratch + offsets, values)
    tl.store(peaks + tile, peak)


@triton.jit
def _gdn_quantize_partials(
    scratch,
    peaks,
    out,
    scales,
    HEADS: tl.constexpr,
):
    tile = tl.program_id(0)
    tiles_per_token: tl.constexpr = 32 // HEADS
    token = tile // tiles_per_token
    peak = tl.max(
        tl.load(peaks + token * tiles_per_token + tl.arange(0, tiles_per_token)), 0
    )
    offsets = tile * (HEADS * 128) + tl.arange(0, HEADS * 128)
    values = tl.load(scratch + offsets).to(tl.float32)
    tl.store(out + offsets, _quantize_rows(values, peak).to(out.dtype.element_ty))
    tl.store(scales + token, peak * (1.0 / 448.0), mask=tile % tiles_per_token == 0)


def gdn_gated_rms_to_fp8(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    num_warps: int | None = None,
    heads_per_block: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize gated GDN output for the channel-FP8 output projection.

    x and z are contiguous BF16 [M, 32, 128]. The shared weight is BF16
    [128]. The output is E4M3FN [M, 4096] with FP32 [M, 1] scales.
    """
    if (
        x.ndim != 3
        or x.shape[1:] != (32, 128)
        or x.shape != z.shape
        or weight.shape != (128,)
        or x.device != z.device
        or x.device != weight.device
        or not x.is_cuda
        or x.dtype != z.dtype
        or x.dtype != weight.dtype
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not z.is_contiguous()
        or not weight.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous GPU BF16 x/z [M, 32, 128] and weight [128]"
        )

    rows = x.shape[0]
    out = torch.empty((rows, 4096), device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    if rows == 0:
        return out, scales

    if heads_per_block is None:
        if num_warps is None:
            # gfx946 measurements favor more waves per token for Decode and
            # more resident workgroups for the measured long Prefill sizes.
            if rows <= 64:
                num_warps = 8
            elif rows >= 4096:
                num_warps = 2
            else:
                num_warps = 4
        _gdn_gated_rms_fp8[(rows,)](x, z, weight, out, scales, eps, num_warps=num_warps)
    else:
        if heads_per_block not in (1, 4, 8):
            raise ValueError("heads_per_block must be 1, 4, or 8")
        if num_warps is None:
            num_warps = 4
        tiles = rows * (32 // heads_per_block)
        scratch = torch.empty_like(x)
        peaks = torch.empty((tiles,), device=x.device, dtype=torch.float32)
        _gdn_gated_rms_partial[(tiles,)](
            x, z, weight, scratch, peaks, eps, heads_per_block, num_warps=num_warps
        )
        _gdn_quantize_partials[(tiles,)](
            scratch, peaks, out, scales, heads_per_block, num_warps=num_warps
        )
    return out, scales
