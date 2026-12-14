# SPDX-License-Identifier: Apache-2.0
"""Packed-QKV QK RMSNorm and Qwen3-VL interleaved mRoPE on HCU."""

import torch
import triton
import triton.language as tl


@triton.jit
def _saturate_e4m3(x):
    return tl.where(x != x, x, tl.maximum(-448.0, tl.minimum(448.0, x)))


@triton.jit
def _qwen3_vl_prefill_qk_norm_mrope(
    QKV,
    Q_WEIGHT,
    K_WEIGHT,
    COS_SIN,
    POSITIONS,
    Q,
    K,
    V,
    SLOTS,
    CACHE_SIZE,
    POS_STRIDE,
    EPS: tl.constexpr,
    HEADS_PER_BLOCK: tl.constexpr,
    STORE_FP8: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head_block = tl.program_id(1)
    head = head_block * HEADS_PER_BLOCK + tl.arange(0, HEADS_PER_BLOCK)
    lane = tl.arange(0, 64)

    # Qwen3-VL assigns H and W to interleaved lanes until their 20 slots
    # are filled. Every remaining lane takes the temporal position.
    t = tl.load(POSITIONS + token)
    h = tl.load(POSITIONS + POS_STRIDE + token)
    w = tl.load(POSITIONS + 2 * POS_STRIDE + token)
    pos = tl.where(
        (lane % 3 == 1) & (lane <= 60),
        h,
        tl.where((lane % 3 == 2) & (lane <= 60), w, t),
    )
    c = tl.load(COS_SIN + pos * 128 + lane)
    s = tl.load(COS_SIN + pos * 128 + lane + 64)

    offset = token * 6144 + head[:, None] * 128 + lane[None, :]
    if HEADS_PER_BLOCK > 8:
        head_mask = head[:, None] < 40
        a = tl.load(QKV + offset, head_mask, other=0).to(tl.float32)
        b = tl.load(QKV + offset + 64, head_mask, other=0).to(tl.float32)
    else:
        a = tl.load(QKV + offset).to(tl.float32)
        b = tl.load(QKV + offset + 64).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a + b * b, axis=1) * (1.0 / 128) + EPS)
    if head_block < 32 // HEADS_PER_BLOCK:
        w_a = tl.load(Q_WEIGHT + lane).to(tl.float32)
        w_b = tl.load(Q_WEIGHT + lane + 64).to(tl.float32)
    else:
        w_a = tl.load(K_WEIGHT + lane).to(tl.float32)
        w_b = tl.load(K_WEIGHT + lane + 64).to(tl.float32)
    # Match the BF16 intermediate in the split RMSNorm -> mRoPE path.
    a = (a * inv[:, None] * w_a[None, :]).to(tl.bfloat16)
    b = (b * inv[:, None] * w_b[None, :]).to(tl.bfloat16)
    left = a * c[None, :] - b * s[None, :]
    right = b * c[None, :] + a * s[None, :]

    if head_block < 32 // HEADS_PER_BLOCK:
        dst = token * 4096 + head[:, None] * 128 + lane[None, :]
        if STORE_FP8:
            # Preserve the BF16 RoPE result before converting Q to the FA dtype.
            left = left.to(tl.bfloat16)
            right = right.to(tl.bfloat16)
        tl.store(Q + dst, left)
        tl.store(Q + dst + 64, right)
    else:
        head_offset = (head[:, None] - 32) * 128 + lane[None, :]
        if STORE_FP8:
            slot = tl.load(SLOTS + token).to(tl.int64)
            valid = (0 < slot) & (slot < CACHE_SIZE)
            # Slot zero is reserved for graph padding. K and V share the same
            # token-major backing layout, so the BSHD page view uses this slot.
            dst = slot * 1024 + head_offset
            k_left = left.to(tl.bfloat16).to(tl.float32)
            k_right = right.to(tl.bfloat16).to(tl.float32)
            if HEADS_PER_BLOCK > 8:
                valid = valid & head_mask
                v0 = tl.load(QKV + offset + 1024, head_mask, other=0).to(tl.float32)
                v1 = tl.load(QKV + offset + 1088, head_mask, other=0).to(tl.float32)
            else:
                v0 = tl.load(QKV + offset + 1024).to(tl.float32)
                v1 = tl.load(QKV + offset + 1088).to(tl.float32)
            tl.store(K + dst, _saturate_e4m3(k_left), valid)
            tl.store(K + dst + 64, _saturate_e4m3(k_right), valid)
            tl.store(V + dst, _saturate_e4m3(v0), valid)
            tl.store(V + dst + 64, _saturate_e4m3(v1), valid)
        else:
            dst = token * 1024 + head_offset
            tl.store(K + dst, left)
            tl.store(K + dst + 64, right)


def qwen3_vl_prefill_qk_norm_mrope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read packed [tokens, 6144] BF16 QKV and materialize rotated Q and K."""
    tokens = qkv.shape[0]
    q = qkv.new_empty((tokens, 4096))
    k = qkv.new_empty((tokens, 1024))
    heads_per_block = 8
    _qwen3_vl_prefill_qk_norm_mrope[(tokens, 40 // heads_per_block)](
        qkv,
        q_weight,
        k_weight,
        cos_sin,
        positions,
        q,
        k,
        k,
        positions,
        0,
        positions.stride(0),
        eps,
        heads_per_block,
        False,
        num_warps=4,
    )
    return q, k


def qwen3_vl_prefill_qk_norm_mrope_fp8(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    heads_per_block: int | None = None,
    num_warps: int = 2,
) -> torch.Tensor:
    """Return E4M3FN Q and store K/V into the token-major cache in one launch."""
    tokens = qkv.shape[0]
    q = qkv.new_empty((tokens, 4096), dtype=torch.float8_e4m3fn)
    if heads_per_block is None:
        heads_per_block = 4 if tokens <= 2048 else 8
    head_blocks = triton.cdiv(32, heads_per_block) + triton.cdiv(8, heads_per_block)
    _qwen3_vl_prefill_qk_norm_mrope[(tokens, head_blocks)](
        qkv,
        q_weight,
        k_weight,
        cos_sin,
        positions,
        q,
        k_cache,
        v_cache,
        slots,
        k_cache.shape[0],
        positions.stride(0),
        eps,
        heads_per_block,
        True,
        num_warps=num_warps,
    )
    return q
