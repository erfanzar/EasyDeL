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

"""Build-time MoE layout planner: pure shape math, loud failures.

The fused MoE dispatch (:meth:`BaseMoeModule._sparse_moe_call`) materializes a
permuted dispatch buffer of ``local_tokens * top_k`` rows by ``hidden_size``
columns on every core. Its size is entirely determined by static shapes and
the mesh layout, so a layout that can never compile (TPU single-allocation
bound) or that will dominate HBM can be detected at trace time instead of
after a 40-minute compile. This module is pure shape math - no device work -
so every estimate is unit-testable on any host.

Calibration (v5p-2048, qwen3.6-35B-A3B, 2026-07-16, all measured):

* ``dp1/fsdp64/ep4/tp4`` with ``fsdp_is_ep_bound=True`` replicated the token
  batch per core; the ``B=512, S=8192, k=8, H=2048`` bucket produced a
  ``bf16[33554432, 2048]`` dispatch buffer (137.4 GB/core) that failed the
  TPU compiler's jellyfish bounds check (``allocation_size_words`` over the
  int32 range) after ~40 pod-minutes.
* The same mesh with ``fsdp_is_ep_bound=False`` and the 131k bucket
  (``B=256, S=131072``) produced a 17.2 GB/core buffer; with roughly three
  copies live across forward+backward it reached the HBM budgeter instead
  (``CompileTimeHbmOom``, 112.6G requested vs 95.7G available).
* ``dp4/fsdp64/ep1/tp4`` with the 131k bucket produced a 4.3 GB/core buffer
  and compiled.
* On the ``dp4/fsdp64/ep1/tp4`` mesh, expert weights sharded only over TP
  (the ``(EP, None, TP)`` at-rest layout with ep=1) left ~15 GB/model of
  expert parameters resident per device; optimizer-state init over that
  residency (f32 mu + f32 nu + bf16 z) then failed allocation
  (``RuntimeBufferAllocationFailure``). ``moe_fsdp_shard_expert_weights``
  divides the residency by the FSDP world size.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from collections.abc import Mapping
from functools import lru_cache

from eformer.loggings import get_logger

logger = get_logger(__name__)

INT32_MAX_ALLOCATION_WORDS: int = 2**31
"""TPU jellyfish bounds check: a single HBM allocation's size in words must
stay within int32 range (``allocation_size_words <= 2**31``)."""

INT32_ALLOCATION_WARN_WORD_BYTES: int = 4
"""Word granularity for the *warning* band. With 4-byte words the bound is
2**33 bytes (8.59 GB). Empirically a 17.2 GB buffer reached the HBM budgeter
rather than failing the bounds check (its compile died at ``CompileTimeHbmOom``
first), so 4-byte words cannot be confirmed as the hard granularity; buffers
over this bound get a loud warning instead of a hard error."""

INT32_ALLOCATION_HARD_WORD_BYTES: int = 32
"""Word granularity for the *hard-error* threshold (2**31 * 32 = 68.7 GB).
Chosen conservatively from the observed data points: the 137.4 GB buffer
tripped the bounds check, while the largest buffer observed to get past it
was 17.2 GB. A hard error must never reject a compilable config, so the
raise threshold sits above every observed pass and below every observed
failure."""

INT32_ALLOCATION_WARN_BOUND_BYTES: int = INT32_MAX_ALLOCATION_WORDS * INT32_ALLOCATION_WARN_WORD_BYTES
INT32_ALLOCATION_HARD_BOUND_BYTES: int = INT32_MAX_ALLOCATION_WORDS * INT32_ALLOCATION_HARD_WORD_BYTES

FWD_BWD_LIVE_BUFFER_MULTIPLIER: int = 3
"""Heuristic count of concurrently-live dispatch-buffer copies across
forward+backward: the forward sorted-activation buffer, its backward
cotangent, and one transient (sort/unsort or matmul operand). Measured on
the v5p run above: a 16 GiB buffer showed up as ~48 GB in the compile-time
HBM report."""

MOE_WEIGHT_RESIDENCY_RECOMMEND_BYTES: int = 128 * 1024 * 1024
"""Per-device expert-weight residency (bytes) above which the planner
recommends ``moe_fsdp_shard_expert_weights`` when fsdp could shard it.
Calibrated per layer: the qwen3.6-35B-A3B probe measured ~403 MB/layer per
device (268 MB gate_up + 134 MB down at tp=4, ep=1) - 15 GB/model at 40
layers, which starved optimizer-state init. 128 MiB/layer keeps small MoE
test models quiet while flagging production-scale expert stacks."""


def _fmt_bytes(num_bytes: int | float) -> str:
    """Format a byte count as a short human-readable decimal string.

    Args:
        num_bytes: Byte count.

    Returns:
        String such as ``"137.4 GB"`` or ``"268.4 MB"`` (decimal units, to
        match how TPU compile logs report buffer sizes).
    """
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1000.0 or unit == "TB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.1f} {unit}"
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
    """Why the ep-carries-batch dispatch cannot run on a layout (``None`` means it can).

    Single source of truth shared by ``BaseMoeModule._ep_carries_batch_active`` and
    :func:`estimate_moe_layout`, so the runtime gate and the planner never disagree. Only the static
    layout conditions live here; mesh-axis presence and expert divisibility stay with the module.

    ``sp_is_ep_bound`` folds the sequence axis into the expert axis, which only matters when that axis
    is non-trivial: at ``sp == 1`` the fold is a no-op and does not disqualify the dispatch.

    Args:
        ep: Expert-parallel axis size.
        sp: Sequence-parallel axis size (``1`` when the mesh has no sp axis).
        fsdp_is_ep_bound: Whether fsdp folds into the expert axis.
        sp_is_ep_bound: Whether sp folds into the expert axis.
        use_ring_of_experts: Whether the ring dispatch is selected.
        use_expert_tensor_mode: Whether experts are swapped onto the tensor axis.

    Returns:
        A human-readable refusal reason, or ``None`` when the dispatch applies.
    """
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


_DEFAULT_AUTO_CHUNK_BUFFER_BYTES: int = 2**31
AUTO_CHUNK_BUFFER_BYTES: int = _DEFAULT_AUTO_CHUNK_BUFFER_BYTES
"""Largest per-core dispatch buffer the automatic ``moe_chunk_size`` keeps in one pass, and the most a chunk holds.

Measured on GLM-5.3-Flash training on TPU v5p (hidden 4096, top-8, bf16 rows, 131072 tokens per core, 4-way tensor
parallelism): a 12-layer grad step took 12.90 s with 32768-token chunks (a 2 GiB buffer) at a compiled peak of 66.7 GB
per chip, against 13.02 s and 94.3 GB for the single pass. An earlier configuration of the same step took 24.07 s
with 4096-token chunks, 22.06-22.51 s with 16384 and 21.32-21.60 s with 32768.
"""

AUTO_CHUNK_LARGE_GPU_BUFFER_BYTES: int = 2**32
"""Larger 4 GiB dispatch-buffer cap automatically applied on high-HBM GPUs (115-200 GiB, e.g. H200 / B200 180-192 GB).

Allows 131K single-microbatch runs such as Nemotron 3.5-30B-A3B (3.94 GiB single-pass dispatch buffer, ~12 GiB live
across fwd+bwd) to run in a single pass without a 2-chunk loop, while keeping 80-96 GB GPUs (A100/H100/H100-NVL)
safely at the 2 GiB cap.
"""

AUTO_CHUNK_XLARGE_GPU_BUFFER_BYTES: int = 2**33
"""8 GiB dispatch-buffer cap automatically applied on ultra-high-HBM GPUs (>= 200 GiB, e.g. B300 288 GB).

On 288 GB B300 (allocator limit ~251.6 GiB), an 8 GiB single-pass dispatch buffer (~24 GiB live across fwd+bwd, <10%
of usable HBM) lets multi-microbatch 131K runs such as Nemotron 3.5-30B-A3B mb=2 (7.875 GiB single-pass dispatch
buffer) run single-pass without chunk-loop overhead, while larger workloads (e.g. mb >= 3 or ``fsdp_is_ep_bound=True``
at 31.5-63 GiB) still engage the anchored chunked dispatch automatically.
"""

_LARGE_GPU_HBM_THRESHOLD_BYTES: int = 115 * 2**30  # ~123.5 GB allocator limit (excludes 80-96 GB GPUs)
_XLARGE_GPU_HBM_THRESHOLD_BYTES: int = 200 * 2**30  # ~214.7 GB allocator limit (excludes 180-192 GB B200; matches B300)

AUTO_CHUNK_ALIGN = 1024
"""Automatic chunks hold a multiple of this many tokens, so ``tokens * top_k`` suits the row-gather kernels."""


@lru_cache(maxsize=4)
def _gpu_device_memory_limit_bytes(backend: str) -> int | None:
    """Return the active GPU allocator memory limit in bytes, or ``None``."""
    if backend != "gpu":
        return None
    try:
        import jax

        devices = jax.local_devices(backend="gpu")
        if not devices:
            return None
        stats = devices[0].memory_stats()
        if not isinstance(stats, dict):
            return None
        limit = stats.get("bytes_limit") or stats.get("bytes_reservable_limit") or stats.get("bytes_total")
        return int(limit) if limit else None
    except Exception:
        return None


def _effective_auto_chunk_buffer_bytes() -> int:
    """Resolve the active dispatch-buffer cap for :func:`auto_moe_chunk_size`.

    Honors explicit overrides/monkeypatches to :data:`AUTO_CHUNK_BUFFER_BYTES`;
    otherwise selects:

    * :data:`AUTO_CHUNK_XLARGE_GPU_BUFFER_BYTES` (8 GiB) when the active JAX
      GPU exposes at least :data:`_XLARGE_GPU_HBM_THRESHOLD_BYTES` (200 GiB,
      e.g. 288 GB B300),
    * :data:`AUTO_CHUNK_LARGE_GPU_BUFFER_BYTES` (4 GiB) when the active JAX GPU
      exposes at least :data:`_LARGE_GPU_HBM_THRESHOLD_BYTES` (115 GiB, e.g.
      H200 / 180-192 GB B200),
    * :data:`AUTO_CHUNK_BUFFER_BYTES` (2 GiB) on TPU, CPU, and <= 96 GB GPUs.
    """
    if AUTO_CHUNK_BUFFER_BYTES != _DEFAULT_AUTO_CHUNK_BUFFER_BYTES:
        return int(AUTO_CHUNK_BUFFER_BYTES)
    if "jax" not in sys.modules:
        return AUTO_CHUNK_BUFFER_BYTES
    try:
        import jax

        backend = jax.default_backend()
    except Exception:
        return AUTO_CHUNK_BUFFER_BYTES
    gpu_limit = _gpu_device_memory_limit_bytes(backend)
    if gpu_limit is not None:
        if gpu_limit >= _XLARGE_GPU_HBM_THRESHOLD_BYTES:
            return AUTO_CHUNK_XLARGE_GPU_BUFFER_BYTES
        if gpu_limit >= _LARGE_GPU_HBM_THRESHOLD_BYTES:
            return AUTO_CHUNK_LARGE_GPU_BUFFER_BYTES
    return AUTO_CHUNK_BUFFER_BYTES


def auto_moe_chunk_size(
    dispatch_tokens: int,
    *,
    num_experts_per_tok: int,
    hidden_size: int,
    dtype_bytes: int,
) -> int | None:
    """Tokens per chunk of the automatic ``moe_chunk_size`` for one fused-MoE shard (``None``: a single pass).

    A shard whose single-pass dispatch buffer, ``dispatch_tokens * num_experts_per_tok * hidden_size * dtype_bytes``
    bytes, fits in the effective buffer cap (:data:`AUTO_CHUNK_BUFFER_BYTES` 2 GiB,
    :data:`AUTO_CHUNK_LARGE_GPU_BUFFER_BYTES` 4 GiB on 115-200 GiB GPUs such as H200/B200, or
    :data:`AUTO_CHUNK_XLARGE_GPU_BUFFER_BYTES` 8 GiB on >= 200 GiB GPUs such as 288 GB B300) keeps the single pass.
    A larger one runs in the fewest chunks that each fit, all of one size rounded up to :data:`AUTO_CHUNK_ALIGN`
    tokens, so the padded tail adds at most ``AUTO_CHUNK_ALIGN`` tokens per chunk instead of most of a chunk.

    Args:
        dispatch_tokens: Tokens one shard dispatches, its share of the batch (every expert shard holds it under the ring).
        num_experts_per_tok: Experts per token (``top_k``).
        hidden_size: Hidden width of the dispatched rows.
        dtype_bytes: Bytes per element of the dispatched rows.

    Returns:
        Tokens per chunk, or ``None`` for the single pass.
    """
    buffer_bytes = _effective_auto_chunk_buffer_bytes()
    row_bytes = int(num_experts_per_tok) * int(hidden_size) * int(dtype_bytes)
    tokens = int(dispatch_tokens)
    if tokens * row_bytes <= buffer_bytes:
        return None
    max_tokens = max(AUTO_CHUNK_ALIGN, buffer_bytes // row_bytes // AUTO_CHUNK_ALIGN * AUTO_CHUNK_ALIGN)
    num_chunks = -(-tokens // max_tokens)
    chunk = -(-tokens // num_chunks)
    return -(-chunk // AUTO_CHUNK_ALIGN) * AUTO_CHUNK_ALIGN


@dataclasses.dataclass(frozen=True)
class MoeLayoutEstimate:
    """Static-shape estimate of the fused-MoE memory/communication footprint.

    All byte counts are per device (per core) and per MoE layer unless noted.

    Attributes:
        global_tokens: Total tokens in the (stage-)global batch, ``B * S``.
        local_tokens: Tokens resident per core entering the fused
            ``shard_map`` (after batch/sequence sharding over ``dp``,
            non-ep-bound ``fsdp``/``sp``, and ``ep`` when ep-carries-batch is
            active; replicated over the remaining axes).
        dispatch_tokens: Tokens feeding the permute pipeline per core. Equals
            ``local_tokens`` for the all-to-all path and
            ``local_tokens * effective_ep`` for ring-of-experts (chunking
            applies after the ring all-gather).
        chunk_tokens: Effective chunk size (``min(chunk_size,
            dispatch_tokens)``) when ``moe_chunk_size`` is set, else ``None``.
        dispatch_buffer_bytes: Size of one permuted dispatch buffer per core:
            ``rows * hidden_size * dtype_bytes`` with ``rows =
            (chunk_tokens or dispatch_tokens) * top_k``.
        live_multiplier: Heuristic number of concurrently-live copies of the
            dispatch buffer across forward+backward
            (:data:`FWD_BWD_LIVE_BUFFER_MULTIPLIER`).
        live_dispatch_bytes: ``dispatch_buffer_bytes * live_multiplier``.
        expert_weights_bytes_per_device: Expert parameter bytes resident per
            device at rest given the layout (sharded over ep-ways, tp, and -
            with ``moe_fsdp_shard_expert_weights`` - fsdp).
        weight_gather_bytes_per_layer: Bytes each device receives per layer
            to materialize its shard_map-local expert weights from the
            at-rest sharding (nonzero only when weights are fsdp-sharded at
            rest and gathered at use).
        all_to_all_bytes_per_layer: First-order estimate of per-device token
            communication for the expert combine (ragged all-to-all, or ring
            gather+scatter). Zero when ``effective_ep == 1`` (``ep == 1`` and
            no non-trivial ``fsdp``/``sp`` axis is folded into ``ep``). In the
            ep-carries-batch regime this is the balanced dispatch-direction
            volume ``local_tokens * k * H * dtype_bytes`` per layer (there are
            two all-to-alls; the combine direction carries ``H / tp``-wide
            rows, i.e. ``1/tp`` of this).
        exceeds_int32_allocation_bound: ``True`` when the dispatch buffer
            exceeds the conservative hard bound
            (:data:`INT32_ALLOCATION_HARD_BOUND_BYTES`) - such a config has
            never been observed to compile on TPU.
        near_int32_allocation_bound: ``True`` when the dispatch buffer
            exceeds the 4-byte-word interpretation of the bound
            (:data:`INT32_ALLOCATION_WARN_BOUND_BYTES`); warn-worthy but not
            provably fatal.
        summary: One human-readable line describing the layout and its
            dominant costs, with a recommendation when one applies.
    """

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
    ep_capacity_factor: float | None = None,
) -> MoeLayoutEstimate:
    """Estimate the fused-MoE per-core memory and communication footprint.

    Pure shape math on the logical mesh layout - no device or JAX work. The
    model mirrors ``BaseMoeModule._sparse_moe_call``: tokens are sharded over
    ``dp`` (plus ``fsdp`` when not ep-bound, ``sp`` when not ep-bound, and
    ``ep`` in the ep-carries-batch regime) and replicated over the remaining
    axes; ring-of-experts additionally all-gathers tokens over ``effective_ep``
    before dispatch; ``moe_chunk_size`` caps the number of tokens permuted at
    once (except the ep-carries-batch a2a receive buffer, which chunking cannot
    cap because the dispatch happens before the chunk scan).

    Args:
        mesh_axis_sizes: Mapping of **logical** axis roles (``"dp"``,
            ``"fsdp"``, ``"ep"``, ``"tp"``, ``"sp"``) to their sizes. Missing
            keys default to 1. Keys are roles, not physical mesh axis names -
            callers with renamed meshes must resolve through their axis
            policy first.
        tokens_per_device: Global batch tokens (``B * S``) divided by the
            total device count of the listed axes (the ideal even split).
            The estimator multiplies the layout's replication factors back
            in.
        num_experts_per_tok: Routing top-k width.
        hidden_size: Model hidden size ``H`` (the dispatch buffer's column
            count).
        num_experts: Total routed expert count ``E``.
        expert_params_bytes: Total bytes of one layer's expert parameters
            (all experts, all projections) at storage dtype.
        dtype_bytes: Bytes per element of the dispatch buffer dtype
            (2 for bf16, 4 for f32).
        fsdp_is_ep_bound: Whether fsdp folds into expert parallelism. When
            ``True`` the token batch is NOT sharded over fsdp (replicated
            per core within each dp replica) - the inference regime.
        use_ring_of_experts: Whether the ring dispatch (ep all-gather +
            psum-scatter combine) is used instead of ragged all-to-all.
        chunk_size: ``moe_chunk_size`` (tokens per chunk) or ``None``.
        fsdp_shard_expert_weights: Whether expert weights are fsdp-sharded
            at rest and gathered at use (``moe_fsdp_shard_expert_weights``).
        ep_carries_batch: Whether the ep-carries-batch dispatch is active
            (``moe_ep_carries_batch``): the token batch shards over ep as
            well (``batch_ways = dp * fsdp * ep``) and tokens travel to
            their expert-owning shard via two ragged all-to-alls. The
            dominating buffer becomes the worst-case a2a receive buffer of
            ``ep * local_tokens * min(k, E/ep) * H`` elements. Only
            meaningful with ``ep > 1``, ``use_ring_of_experts=False`` and
            ``fsdp_is_ep_bound=False``.
        sp_is_ep_bound: Whether sp folds into the expert axis. When ``True``
            with ``sp > 1``, sequence tokens are unsharded over ``sp`` inside
            MoE layers, ``effective_ep`` multiplies by ``sp``, and
            ep-carries-batch is disqualified (see
            :func:`ep_carries_batch_inactive_reason`).
        ep_capacity_factor: Optional capacity multiplier over balanced load
            ``local_tokens * num_experts_per_tok`` for the ep-carries-batch
            receive buffer (matches :func:`ep_batch_receive_buffer_rows`).
            ``None`` accounts for the exact dropless worst-case buffer.

    Returns:
        A :class:`MoeLayoutEstimate` with per-core, per-layer byte counts
        and the int32 single-allocation verdicts.
    """
    dp = max(1, int(mesh_axis_sizes.get("dp", 1) or 1))
    fsdp = max(1, int(mesh_axis_sizes.get("fsdp", 1) or 1))
    ep = max(1, int(mesh_axis_sizes.get("ep", 1) or 1))
    tp = max(1, int(mesh_axis_sizes.get("tp", 1) or 1))
    sp = max(1, int(mesh_axis_sizes.get("sp", 1) or 1))

    total_devices = dp * fsdp * ep * tp * sp
    global_tokens = int(tokens_per_device) * total_devices

    # ep-carries-batch only exists on the non-ring, ep-unbound stage-mesh path with ep > 1; the shared
    # predicate is the same one BaseMoeModule._ep_carries_batch_active consults.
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

    chunk_tokens: int | None = None
    if chunk_size is not None and int(chunk_size) > 0:
        chunk_tokens = min(int(chunk_size), dispatch_tokens)

    if ep_carries_batch_active:
        # The binding allocation is the a2a receive buffer: in the dropless
        # worst case every source shard could route all its rows here, capped
        # by distinct top-k selection to ep * local_tokens * min(k, E/ep). An
        # explicit ``ep_capacity_factor`` bounds this to
        # min(worst_case, align_256(ceil(local_tokens * k * capacity_factor))).
        # Chunking cannot cap this buffer - the dispatch a2a happens before
        # the chunk scan (the scan only bounds grouped-matmul live buffers).
        local_expert_size = max(1, int(num_experts) // ep)
        worst_case_rows = ep * local_tokens * min(int(num_experts_per_tok), local_expert_size)
        if ep_capacity_factor is not None:
            cf = float(ep_capacity_factor)
            if not math.isfinite(cf) or cf <= 0.0:
                raise ValueError(f"ep_capacity_factor must be a positive finite number, got {ep_capacity_factor!r}.")
            bounded_rows = max(1, math.ceil(local_tokens * int(num_experts_per_tok) * cf))
            bounded_rows = ((bounded_rows + 255) // 256) * 256
            buffer_rows = min(worst_case_rows, bounded_rows)
        else:
            buffer_rows = worst_case_rows
    else:
        buffer_rows = (chunk_tokens if chunk_tokens is not None else dispatch_tokens) * int(num_experts_per_tok)
    dispatch_buffer_bytes = buffer_rows * int(hidden_size) * int(dtype_bytes)
    live_dispatch_bytes = dispatch_buffer_bytes * FWD_BWD_LIVE_BUFFER_MULTIPLIER

    # Expert-weight residency at rest. The expert (leading) dim is sharded
    # over effective_ep (ep plus any ep-bound fsdp/sp) - plus fsdp when
    # explicitly fsdp-sharded - and the in/out dims over tp.
    fsdp_shards_weights = fsdp_is_ep_bound or fsdp_shard_expert_weights
    weight_shards = effective_ep * tp * (fsdp if (fsdp_shard_expert_weights and not fsdp_is_ep_bound) else 1)
    expert_weights_bytes_per_device = math.ceil(int(expert_params_bytes) / weight_shards)

    # Gather-at-use cost: only the explicit ZeRO-3-style path re-gathers over
    # fsdp per layer; ep-bound weights stay fully sharded inside the expert
    # shard_map and need no gather.
    if fsdp_shard_expert_weights and not fsdp_is_ep_bound and fsdp > 1:
        gathered_bytes = math.ceil(int(expert_params_bytes) / (effective_ep * tp))
        weight_gather_bytes_per_layer = gathered_bytes * (fsdp - 1) // fsdp
    else:
        weight_gather_bytes_per_layer = 0

    # Token communication for the expert combine (first-order, per device,
    # forward only).
    if effective_ep <= 1:
        all_to_all_bytes_per_layer = 0
    elif use_ring_of_experts:
        # all_gather of the local token block over effective_ep (in) +
        # psum_scatter of the combined output over effective_ep (out).
        all_to_all_bytes_per_layer = 2 * local_tokens * (effective_ep - 1) * int(hidden_size) * int(dtype_bytes)
    elif ep_carries_batch_active:
        # Balanced dispatch-direction volume: each core sends/receives its
        # local rows once at full hidden width (the combine direction moves
        # the same rows at H/tp width, i.e. 1/tp of this).
        all_to_all_bytes_per_layer = local_tokens * int(num_experts_per_tok) * int(hidden_size) * int(dtype_bytes)
    else:
        # ragged_all_to_all replicating each shard's computed rows to the
        # other effective_ep shards (H is tp-scattered by then).
        row_bytes = math.ceil(int(hidden_size) / tp) * int(dtype_bytes)
        all_to_all_bytes_per_layer = (
            dispatch_tokens * int(num_experts_per_tok) * row_bytes * (effective_ep - 1) // effective_ep
        )

    exceeds_hard = dispatch_buffer_bytes > INT32_ALLOCATION_HARD_BOUND_BYTES
    exceeds_warn = dispatch_buffer_bytes > INT32_ALLOCATION_WARN_BOUND_BYTES

    recommend_fsdp_weights = (
        not fsdp_shards_weights and fsdp > 1 and expert_weights_bytes_per_device > MOE_WEIGHT_RESIDENCY_RECOMMEND_BYTES
    )
    recommend_ep_carries_batch = not ep_carries_batch_active and ep_carries_batch_applicable
    recommend_sp_unbound = sp_is_ep_bound and sp > 1

    parts = [
        (
            f"MoE layout dp={dp} fsdp={fsdp} ep={ep} tp={tp} sp={sp} "
            f"(fsdp_is_ep_bound={fsdp_is_ep_bound}, sp_is_ep_bound={sp_is_ep_bound}, "
            f"ring={use_ring_of_experts}, "
            f"chunk={chunk_tokens if chunk_tokens is not None else 'off'}, "
            f"fsdp_shard_expert_weights={fsdp_shard_expert_weights}, "
            f"ep_carries_batch={ep_carries_batch_active})"
        ),
        f"{local_tokens:,} tokens/core (x{effective_ep} ring-gathered)"
        if use_ring_of_experts
        else f"{local_tokens:,} tokens/core",
        (
            f"a2a worst-case receive buffer {_fmt_bytes(dispatch_buffer_bytes)}/core "
            f"(~x{FWD_BWD_LIVE_BUFFER_MULTIPLIER} live fwd+bwd = {_fmt_bytes(live_dispatch_bytes)})"
            if ep_carries_batch_active
            else f"dispatch buffer {_fmt_bytes(dispatch_buffer_bytes)}/core "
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
    if recommend_fsdp_weights:
        parts.append(
            "recommendation: set moe_fsdp_shard_expert_weights=True to shard expert weights "
            f"(and their optimizer state) over fsdp={fsdp}"
        )
    if recommend_ep_carries_batch:
        parts.append(
            "recommendation: set moe_ep_carries_batch=True to shard the token batch over "
            f"ep={ep} (dispatch tokens/core /= {ep}; tokens travel to their expert shard "
            "via ragged all-to-all instead of every ep shard replicating the batch)"
        )
    if recommend_sp_unbound:
        parts.append(
            f"recommendation: set sp_is_ep_bound=False so sequence parallelism (sp={sp}) stays "
            "sharded across MoE layers instead of folding sp into the expert axis and unsharding tokens"
        )
    summary = "; ".join(parts)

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
        summary=summary,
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
    ep_capacity_factor: float | None = None,
) -> MoeLayoutEstimate:
    """Cached estimate + logging + hard failure for one hashable layout.

    The cache is what makes the module-side hook "once per configuration"
    instead of once per traced layer or per step: 61 identical MoE layers
    hit the cache 60 times and log once. Exceptions are not cached by
    ``lru_cache``, so a fatal layout raises on every call - which is fine,
    the first raise aborts the trace.

    Args:
        mesh_axis_sizes_items: Sorted ``(role, size)`` pairs of the logical
            mesh layout.
        tokens_per_device: See :func:`estimate_moe_layout`.
        num_experts_per_tok: See :func:`estimate_moe_layout`.
        hidden_size: See :func:`estimate_moe_layout`.
        num_experts: See :func:`estimate_moe_layout`.
        expert_params_bytes: See :func:`estimate_moe_layout`.
        dtype_bytes: See :func:`estimate_moe_layout`.
        fsdp_is_ep_bound: See :func:`estimate_moe_layout`.
        use_ring_of_experts: See :func:`estimate_moe_layout`.
        chunk_size: See :func:`estimate_moe_layout`.
        fsdp_shard_expert_weights: See :func:`estimate_moe_layout`.
        ep_carries_batch: See :func:`estimate_moe_layout`.
        sp_is_ep_bound: See :func:`estimate_moe_layout`.

    Returns:
        The computed :class:`MoeLayoutEstimate`.

    Raises:
        ValueError: When the dispatch buffer exceeds the conservative TPU
            int32 single-allocation bound - that layout has never been
            observed to compile, so failing at trace time saves the compile.
    """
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
        ep_capacity_factor=ep_capacity_factor,
    )
    if inference_mode:
        logger.debug(estimate.summary)
    else:
        logger.info(estimate.summary)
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
    ep_capacity_factor: float | None = None,
) -> MoeLayoutEstimate:
    """Estimate an MoE layout, log it at INFO, and hard-fail impossible ones.

    Same arguments as :func:`estimate_moe_layout`. Results are memoized on
    the full argument tuple so repeated calls (one per MoE layer per trace)
    do the math and logging once.

    Returns:
        The computed :class:`MoeLayoutEstimate`.

    Raises:
        ValueError: When the dispatch buffer exceeds the conservative TPU
            int32 single-allocation bound (see
            :data:`INT32_ALLOCATION_HARD_BOUND_BYTES`).
    """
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
        None if ep_capacity_factor is None else float(ep_capacity_factor),
    )
