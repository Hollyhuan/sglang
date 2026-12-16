"""Bounded DCP runtime headroom for the packed read and gather prefetch."""

import logging

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dcp_extend_gather import (
    DCP_EXTEND_GATHER_PIECE_ROWS,
    dcp_packed_gather_capacity,
)
from sglang.srt.hardware_backend.npu.utils import (
    is_ascend_950,
    megamoe_local_projection_enabled,
)
from sglang.srt.runtime_context import get_exec, get_parallel


def local_projection_reserve_bytes(model, tokens, tp):
    reserve = 0
    for layer in model.modules():
        weight = getattr(layer, "w_vc", None)
        if weight is None or not getattr(layer, "use_dsa", False):
            continue
        local_width = layer.num_local_heads * layer.v_head_dim
        full_width = local_width * tp
        local_rows = (tokens + tp - 1) // tp
        elements = local_rows * full_width
        if getattr(layer, "w_vc_full", None) is None:
            elements += full_width * layer.kv_lora_rank
        workspace = elements * weight.element_size()
        o_proj = layer.o_proj
        if (
            getattr(layer, "_a5_local_projection_ready", False)
            and o_proj.weight.dtype == torch.float8_e4m3fn
        ):
            local_weights = o_proj.weight.numel() + o_proj.weight_scale_inv.numel()
            # The byte all-gather and repacked weights coexist during assembly.
            if getattr(layer, "_megamoe_resident_o", None) is None:
                workspace += local_weights * (2 * tp + 1)
            workspace += local_rows * (full_width + full_width // 32)
        elif getattr(layer, "_megamoe_resident_o", None) is None:
            workspace += (
                (full_width + local_width) * o_proj.output_size * weight.element_size()
            )
        reserve = max(reserve, workspace)
    return reserve


def runtime_gather_reserve_bytes(
    model,
    tokens,
    *,
    context_tokens=0,
    prefill_requests=1,
    capture_tokens=(),
    page_size=128,
):
    """Device bytes the DCP extend gather needs beyond the KV pool, so the
    pool sizing leaves them free."""
    projection_bytes = 0
    if megamoe_local_projection_enabled() and get_exec().moe.fuseep_mode == 3:
        projection_bytes = local_projection_reserve_bytes(
            model, tokens, get_parallel().attn_tp_size
        )
    row_bytes = 0
    prefix_row_bytes = 0
    for layer in model.modules():
        # Prepared projection rings are already resident in the free-memory sample.
        projection = getattr(layer, "w_vc_qrep", None)
        if projection is None:
            projection = getattr(layer, "w_vc_stream_shard", None)
        if projection is None:
            projection = getattr(layer, "w_vc", None)
        if projection is not None and getattr(layer, "use_dsa", False):
            hidden = layer.o_proj.output_size
            # Dense/MoE/operand rings plus local FFN/residual/output.
            staging_rows = (5 + 6 / get_parallel().attn_tp_size) * sum(capture_tokens)
            row_bytes = max(
                row_bytes,
                int((2 * tokens + staging_rows) * hidden * projection.element_size()),
            )
            prefix_row_bytes = max(
                prefix_row_bytes,
                (layer.kv_lora_rank + layer.qk_rope_head_dim)
                * projection.element_size(),
            )
    parallel = get_parallel()
    dcp_size = parallel.dcp_size
    # Packed slots persist alongside the position-ordered output and scratch.
    cycle = page_size * dcp_size
    padded_context = context_tokens + page_size * (dcp_size - 1)
    local_rows = ((context_tokens + cycle - 1) // cycle) * page_size
    fallback_rows = padded_context * prefill_requests
    scratch_rows = min(fallback_rows, DCP_EXTEND_GATHER_PIECE_ROWS) + tokens
    packed_rows = 2 * dcp_packed_gather_capacity(padded_context)
    # Read and padded send can both be live on each parity slot.
    local_sends = 4 * local_rows * prefill_requests * prefix_row_bytes
    prefix_bytes = (packed_rows + fallback_rows + scratch_rows) * prefix_row_bytes
    ep_size = parallel.moe_ep_size
    native_headroom = (1 << 30) if ep_size > 1 else 0
    if native_headroom and get_exec().moe.fuseep_mode == 3:
        from deep_ep import Buffer

        if is_ascend_950():
            workspace_gib = envs.SGLANG_NPU_A5_MEGAMOE_WORKSPACE_GIB.get()
            if workspace_gib < 1:
                raise ValueError("SGLANG_NPU_A5_MEGAMOE_WORKSPACE_GIB must be positive")
            # Native MegaMoE allocates workspace separately from DeepEP's
            # RDMA buffer. Budget both before allocating the DCP KV pool.
            native_headroom = workspace_gib << 30

        geometries = {
            (layer.hidden_size, layer.num_experts)
            for layer in model.modules()
            if getattr(layer, "moe_ep_size", 1) > 1
            and hasattr(layer, "hidden_size")
            and hasattr(layer, "num_experts")
        }
        if not geometries:
            raise RuntimeError(
                "Cannot budget MegaMoE communication without expert geometry"
            )
        capacity = envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get()
        communication_bytes = max(
            Buffer.get_low_latency_rdma_size_hint(capacity, hidden, ep_size, experts)
            for hidden, experts in geometries
        )
        logging.getLogger(__name__).info(
            "MegaMoE memory reserve: communication hint=%d bytes; native workspace allowance=%d bytes",
            communication_bytes,
            native_headroom,
        )
        native_headroom += communication_bytes
    return row_bytes + prefix_bytes + local_sends + native_headroom + projection_bytes
