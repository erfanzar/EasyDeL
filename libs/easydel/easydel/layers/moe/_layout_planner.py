# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Build-time MoE layout planner: pure shape math and compile-time guardrails."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from functools import lru_cache

from eformer.loggings import get_logger

logger = get_logger(__name__)

INT32_MAX_ALLOCATION_WORDS: int = 2**31
INT32_ALLOCATION_WARN_WORD_BYTES: int = 4
INT32_ALLOCATION_HARD_WORD_BYTES: int = 32
INT32_ALLOCATION_WARN_BOUND_BYTES: int = INT32_MAX_ALLOCATION_WORDS * INT32_ALLOCATION_WARN_WORD_BYTES
INT32_ALLOCATION_HARD_BOUND_BYTES: int = INT32_MAX_ALLOCATION_WORDS * INT32_ALLOCATION_HARD_WORD_BYTES
FWD_BWD_LIVE_BUFFER_MULTIPLIER: int = 3
MOE_WEIGHT_RESIDENCY_RECOMMEND_BYTES: int = 128 * 1024 * 1024
AUTO_CHUNK_BUFFER_BYTES = 2**31
AUTO_CHUNK_ALIGN = 1024


def _fmt_bytes(num_bytes: int | float) -> str:
    """Format a byte count as a short decimal string (e.g. ``'137.4 GB'``)."""
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1000.0 or unit == "TB":
            return f"{int(value)} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1000.0
    return f"{value:.1f} TB"


def ep_carries_batch_inactive_reason(
    *,
    ep: int,
    sp: int,
    fsdp_is_ep_bound: bool,
    sp_is_ep_bound: bool,
    use_ring_of_experts: bool,
    use_expert_tensor_mode: bool = False,
) -> str | None:
    """Return why the ep-carries-batch dispatch cannot run on a layout (``None`` means it can)."""
    if use_ring_of_experts:
        return "use_ring_of_experts=True (ring all-gathers the batch over ep, the opposite placement)"
    if use_expert_tensor_mode:
        return "use_expert_tensor_mode=True (ep swapped onto tp; no expert axis to dispatch over)"
    if sp_is_ep_bound and int(sp) > 1:
        return f"sp_is_ep_bound=True with sp={int(sp)} (the folded sp axis has no batch-carrying counterpart)"
    if fsdp_is_ep_bound:
        return "fsdp_is_ep_bound=True (the folded expert mesh has no distinct fsdp axis to co-shard the batch with)"
    if int(ep) <= 1:
        return f"expert axis has size {int(ep)}"
    return None


def auto_moe_chunk_size(
    dispatch_tokens: int,
    *,
    num_experts_per_tok: int,
    hidden_size: int,
    dtype_bytes: int,
) -> int | None:
    """Tokens per chunk of automatic ``moe_chunk_size`` for one fused-MoE shard (``None``: single pass)."""
    row_bytes = int(num_experts_per_tok) * int(hidden_size) * int(dtype_bytes)
    tokens = int(dispatch_tokens)
    if tokens * row_bytes <= AUTO_CHUNK_BUFFER_BYTES:
        return None
    max_tokens = max(AUTO_CHUNK_ALIGN, AUTO_CHUNK_BUFFER_BYTES // row_bytes // AUTO_CHUNK_ALIGN * AUTO_CHUNK_ALIGN)
    num_chunks = -(-tokens // max_tokens)
    chunk = -(-tokens // num_chunks)
    return -(-chunk // AUTO_CHUNK_ALIGN) * AUTO_CHUNK_ALIGN


@dataclasses.dataclass(frozen=True)
class MoeLayoutEstimate:
    """Static-shape estimate of the fused-MoE per-core memory and communication footprint."""

    global_tokens: int
    local_tokens: int
    dispatch_tokens: int
    chunk_tokens: int | None
    dispatch_buffer_bytes: int
    live_multiplier: int
    live_dispatch_bytes: int
    expert_weights_bytes_per_device: int
    weight_gather_bytes_per_layer: int
    all_to_all_bytes_per_layer: int
    exceeds_int32_allocation_bound: bool
    near_int32_allocation_bound: bool
    summary: str


def estimate_moe_layout(
    mesh_axis_sizes: Mapping[str, int],
    *,
    tokens_per_device: int,
    num_experts_per_tok: int,
    hidden_size: int,
    num_experts: int,
    expert_params_bytes: int,
    dtype_bytes: int = 2,
    fsdp_is_ep_bound: bool,
    use_ring_of_experts: bool,
    chunk_size: int | None,
    fsdp_shard_expert_weights: bool = False,
    ep_carries_batch: bool = False,
    sp_is_ep_bound: bool = False,
) -> MoeLayoutEstimate:
    """Estimate the fused-MoE per-core memory and communication footprint."""
    dp, fsdp, ep, tp, sp = (max(1, int(mesh_axis_sizes.get(k, 1) or 1)) for k in ("dp", "fsdp", "ep", "tp", "sp"))
    global_tokens = int(tokens_per_device) * dp * fsdp * ep * tp * sp
    ep_carries_batch_applicable = (
        ep_carries_batch_inactive_reason(
            ep=ep,
            sp=sp,
            fsdp_is_ep_bound=fsdp_is_ep_bound,
            sp_is_ep_bound=sp_is_ep_bound,
            use_ring_of_experts=use_ring_of_experts,
        )
        is None
    )
    ep_carries_batch_active = bool(ep_carries_batch) and ep_carries_batch_applicable
    effective_ep = ep * (fsdp if fsdp_is_ep_bound else 1) * (sp if sp_is_ep_bound else 1)
    token_ways = (
        dp * (1 if fsdp_is_ep_bound else fsdp) * (1 if sp_is_ep_bound else sp) * (ep if ep_carries_batch_active else 1)
    )
    local_tokens = math.ceil(global_tokens / token_ways)
    dispatch_tokens = local_tokens * (effective_ep if use_ring_of_experts else 1)
    chunk_tokens = min(int(chunk_size), dispatch_tokens) if (chunk_size is not None and int(chunk_size) > 0) else None

    if ep_carries_batch_active:
        buffer_rows = ep * local_tokens * min(int(num_experts_per_tok), max(1, int(num_experts) // ep))
    else:
        buffer_rows = (chunk_tokens if chunk_tokens is not None else dispatch_tokens) * int(num_experts_per_tok)
    dispatch_buffer_bytes = buffer_rows * int(hidden_size) * int(dtype_bytes)
    live_dispatch_bytes = dispatch_buffer_bytes * FWD_BWD_LIVE_BUFFER_MULTIPLIER

    fsdp_shards_weights = fsdp_is_ep_bound or fsdp_shard_expert_weights
    weight_shards = effective_ep * tp * (fsdp if (fsdp_shard_expert_weights and not fsdp_is_ep_bound) else 1)
    expert_weights_bytes_per_device = math.ceil(int(expert_params_bytes) / weight_shards)
    if fsdp_shard_expert_weights and not fsdp_is_ep_bound and fsdp > 1:
        weight_gather_bytes_per_layer = math.ceil(int(expert_params_bytes) / (effective_ep * tp)) * (fsdp - 1) // fsdp
    else:
        weight_gather_bytes_per_layer = 0

    if effective_ep <= 1:
        all_to_all_bytes_per_layer = 0
    elif use_ring_of_experts:
        all_to_all_bytes_per_layer = 2 * local_tokens * (effective_ep - 1) * int(hidden_size) * int(dtype_bytes)
    elif ep_carries_batch_active:
        all_to_all_bytes_per_layer = local_tokens * int(num_experts_per_tok) * int(hidden_size) * int(dtype_bytes)
    else:
        row_bytes = math.ceil(int(hidden_size) / tp) * int(dtype_bytes)
        all_to_all_bytes_per_layer = (
            dispatch_tokens * int(num_experts_per_tok) * row_bytes * (effective_ep - 1) // effective_ep
        )

    exceeds_hard = dispatch_buffer_bytes > INT32_ALLOCATION_HARD_BOUND_BYTES
    exceeds_warn = dispatch_buffer_bytes > INT32_ALLOCATION_WARN_BOUND_BYTES
    parts = [
        (
            f"MoE layout dp={dp} fsdp={fsdp} ep={ep} tp={tp} sp={sp} "
            f"(fsdp_is_ep_bound={fsdp_is_ep_bound}, sp_is_ep_bound={sp_is_ep_bound}, "
            f"ring={use_ring_of_experts}, chunk={chunk_tokens if chunk_tokens is not None else 'off'}, "
            f"fsdp_shard_expert_weights={fsdp_shard_expert_weights}, ep_carries_batch={ep_carries_batch_active})"
        ),
        (
            f"{local_tokens:,} tokens/core (x{effective_ep} ring-gathered)"
            if use_ring_of_experts
            else f"{local_tokens:,} tokens/core"
        ),
        (
            f"{'a2a worst-case receive buffer' if ep_carries_batch_active else 'dispatch buffer'} "
            f"{_fmt_bytes(dispatch_buffer_bytes)}/core "
            f"(~x{FWD_BWD_LIVE_BUFFER_MULTIPLIER} live fwd+bwd = {_fmt_bytes(live_dispatch_bytes)})"
        ),
        f"expert weights resident {_fmt_bytes(expert_weights_bytes_per_device)}/device",
        f"weight-gather {_fmt_bytes(weight_gather_bytes_per_layer)}/layer",
        (
            f"token-comm {_fmt_bytes(all_to_all_bytes_per_layer)}/dir/layer (2 a2a; combine dir is 1/tp of this)"
            if ep_carries_batch_active
            else f"token-comm {_fmt_bytes(all_to_all_bytes_per_layer)}/layer"
        ),
    ]
    if exceeds_hard:
        parts.append("EXCEEDS TPU int32 single-allocation bound (cannot compile)")
    elif exceeds_warn:
        parts.append("near/over the 4-byte-word int32 allocation bound (may not compile)")
    if not fsdp_shards_weights and fsdp > 1 and expert_weights_bytes_per_device > MOE_WEIGHT_RESIDENCY_RECOMMEND_BYTES:
        parts.append(
            "recommendation: set moe_fsdp_shard_expert_weights=True to shard expert weights "
            f"(and their optimizer state) over fsdp={fsdp}"
        )
    if not ep_carries_batch_active and ep_carries_batch_applicable:
        parts.append(
            "recommendation: set moe_ep_carries_batch=True to shard the token batch over "
            f"ep={ep} (dispatch tokens/core /= {ep}; tokens travel to their expert shard "
            "via ragged all-to-all instead of every ep shard replicating the batch)"
        )
    if sp_is_ep_bound and sp > 1:
        parts.append(
            f"recommendation: set sp_is_ep_bound=False so sequence parallelism (sp={sp}) stays "
            "sharded across MoE layers instead of folding sp into the expert axis and unsharding tokens"
        )

    return MoeLayoutEstimate(
        global_tokens=global_tokens,
        local_tokens=local_tokens,
        dispatch_tokens=dispatch_tokens,
        chunk_tokens=chunk_tokens,
        dispatch_buffer_bytes=dispatch_buffer_bytes,
        live_multiplier=FWD_BWD_LIVE_BUFFER_MULTIPLIER,
        live_dispatch_bytes=live_dispatch_bytes,
        expert_weights_bytes_per_device=expert_weights_bytes_per_device,
        weight_gather_bytes_per_layer=weight_gather_bytes_per_layer,
        all_to_all_bytes_per_layer=all_to_all_bytes_per_layer,
        exceeds_int32_allocation_bound=exceeds_hard,
        near_int32_allocation_bound=exceeds_warn,
        summary="; ".join(parts),
    )


@lru_cache(maxsize=256)
def _validate_moe_layout_cached(
    mesh_axis_sizes_items: tuple[tuple[str, int], ...],
    tokens_per_device: int,
    num_experts_per_tok: int,
    hidden_size: int,
    num_experts: int,
    expert_params_bytes: int,
    dtype_bytes: int,
    fsdp_is_ep_bound: bool,
    use_ring_of_experts: bool,
    chunk_size: int | None,
    fsdp_shard_expert_weights: bool,
    ep_carries_batch: bool,
    sp_is_ep_bound: bool,
    inference_mode: bool = False,
) -> MoeLayoutEstimate:
    """Cached estimate + logging + hard failure for one hashable layout."""
    estimate = estimate_moe_layout(
        dict(mesh_axis_sizes_items),
        tokens_per_device=tokens_per_device,
        num_experts_per_tok=num_experts_per_tok,
        hidden_size=hidden_size,
        num_experts=num_experts,
        expert_params_bytes=expert_params_bytes,
        dtype_bytes=dtype_bytes,
        fsdp_is_ep_bound=fsdp_is_ep_bound,
        use_ring_of_experts=use_ring_of_experts,
        chunk_size=chunk_size,
        fsdp_shard_expert_weights=fsdp_shard_expert_weights,
        ep_carries_batch=ep_carries_batch,
        sp_is_ep_bound=sp_is_ep_bound,
    )
    (logger.debug if inference_mode else logger.info)(estimate.summary)
    if estimate.exceeds_int32_allocation_bound:
        raise ValueError(
            f"Fused-MoE dispatch buffer of {estimate.dispatch_buffer_bytes:,} bytes per core "
            f"({(estimate.chunk_tokens or estimate.dispatch_tokens) * num_experts_per_tok:,} rows x "
            f"{hidden_size} cols x {dtype_bytes} B) exceeds the TPU int32 single-allocation bound "
            f"(~{INT32_ALLOCATION_HARD_BOUND_BYTES:,} bytes; jellyfish bounds check "
            f"'allocation_size_words <= int32_max'). This layout cannot compile on TPU. Shrink the "
            f"per-core dispatch buffer by one or more of: (1) set config.moe_chunk_size to cap the "
            f"permuted rows at chunk_size * top_k (e.g. moe_chunk_size=65536); (2) set "
            f"fsdp_is_ep_bound=False / sp_is_ep_bound=False so tokens shard over (dp, fsdp) and sp "
            f"instead of being replicated per core; (3) increase dp/fsdp/sp ways in sharding_axis_dims. "
            f"Layout: {estimate.summary}"
        )
    if estimate.near_int32_allocation_bound:
        logger.warning(
            f"Fused-MoE dispatch buffer {_fmt_bytes(estimate.dispatch_buffer_bytes)}/core is over the "
            f"4-byte-word int32 allocation bound ({_fmt_bytes(INT32_ALLOCATION_WARN_BOUND_BYTES)}) and "
            f"~x{estimate.live_multiplier} of it is live across fwd+bwd "
            f"({_fmt_bytes(estimate.live_dispatch_bytes)}); expect compile-time HBM pressure. "
            f"Consider moe_chunk_size or more dp/fsdp batch ways."
        )
    if "recommendation:" in estimate.summary:
        logger.warning(estimate.summary)
    return estimate


def validate_moe_layout(
    mesh_axis_sizes: Mapping[str, int],
    *,
    tokens_per_device: int,
    num_experts_per_tok: int,
    hidden_size: int,
    num_experts: int,
    expert_params_bytes: int,
    dtype_bytes: int = 2,
    fsdp_is_ep_bound: bool,
    use_ring_of_experts: bool,
    chunk_size: int | None,
    fsdp_shard_expert_weights: bool = False,
    ep_carries_batch: bool = False,
    sp_is_ep_bound: bool = False,
) -> MoeLayoutEstimate:
    """Estimate an MoE layout, log it once per config, and hard-fail impossible TPU allocations."""
    from easydel.utils.inference_mode import is_inference_mode

    return _validate_moe_layout_cached(
        tuple(sorted((str(k), int(v)) for k, v in mesh_axis_sizes.items())),
        int(tokens_per_device),
        int(num_experts_per_tok),
        int(hidden_size),
        int(num_experts),
        int(expert_params_bytes),
        int(dtype_bytes),
        bool(fsdp_is_ep_bound),
        bool(use_ring_of_experts),
        None if chunk_size is None else int(chunk_size),
        bool(fsdp_shard_expert_weights),
        bool(ep_carries_batch),
        bool(sp_is_ep_bound),
        bool(is_inference_mode()),
    )
