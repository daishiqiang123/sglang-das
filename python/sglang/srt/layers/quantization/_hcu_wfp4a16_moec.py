# SPDX-License-Identifier: Apache-2.0
"""Packed MXFP4 routed experts on gfx946 using AITER MoE-C."""

from functools import lru_cache

import torch
from aiter.moe import MoeQuantType, MoeSolutionType, aiter_moe, get_aiter_moe_config


@lru_cache(maxsize=32)
def _select_wfp4a16(tokens, num_experts, hidden, intermediate, top_k):
    found, config = get_aiter_moe_config(
        M=tokens,
        E=num_experts,
        N1=2 * intermediate,
        N2=hidden,
        K=hidden,
        top_k=top_k,
        block_size=32,
        dtype=torch.bfloat16,
        quant_type=MoeQuantType.WFP4A16,
        activation="silu",
        gated=True,
        spec_sol_type=MoeSolutionType.MOE_C,
    )
    return config if found else None


def apply_wfp4a16_moec(method, layer, hidden_states, topk):
    runner = method.moe_runner_config
    w1, w2 = layer.w13_weight, layer.w2_weight
    if (
        method.group_size != 32
        or method.with_bias
        or runner.activation != "silu"
        or runner.apply_router_weight_on_input
        or runner.no_combine
        or layer.moe_tp_size != 1
        or layer.moe_ep_size != 1
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.ndim != 2
        or w1.dtype != torch.uint8
        or w2.dtype != torch.uint8
        or w1.ndim != 3
        or w2.ndim != 3
        or w1.shape[0] != w2.shape[0]
        or w1.shape[1] != 4 * w2.shape[2]
        or 2 * w1.shape[2] != w2.shape[1]
        or hidden_states.shape[-1] != w2.shape[1]
        or not w1.is_contiguous()
        or not w2.is_contiguous()
    ):
        return None
    if hidden_states.shape[0] == 0:
        return hidden_states.new_empty(hidden_states.shape)

    config = _select_wfp4a16(
        hidden_states.shape[0],
        w1.shape[0],
        w2.shape[1],
        w1.shape[1] // 2,
        topk.topk_ids.shape[-1],
    )
    if config is None:
        return None
    return aiter_moe(
        hidden_states.contiguous(),
        w1,
        w2,
        topk.topk_weights.to(dtype=torch.float32).contiguous(),
        topk.topk_ids.to(dtype=torch.int32).contiguous(),
        config,
        activation="silu",
        w1_scale=layer.w13_weight_scale,
        w2_scale=layer.w2_weight_scale,
        block_shape=[0, 32],
        global_num_experts=w1.shape[0],
        routed_scaling_factor=runner.routed_scaling_factor,
        output_dtype=hidden_states.dtype,
    )
