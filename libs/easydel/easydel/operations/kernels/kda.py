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

"""
Kernel Delta Attention (KDA) linear attention implementation for EasyDeL.

This module provides the KDA operation used in Kimi Linear models (moonshotai).
KDA is a variant of the gated delta rule with:

1. Separate convolutions for Q, K, V
2. Different decay gate computation using A_log and dt_bias
3. Two-layer MLP for decay gate (f_a_proj -> f_b_proj)

Key characteristics:
- Linear complexity O(N) in sequence length
- Maintains recurrent state for efficient inference
- Supports chunked computation for efficient training
- Compatible with HybridCache for state management

The algorithm:
    Training (chunked):
        - Process sequence in chunks for parallelism
        - Intra-chunk: parallel computation within each chunk
        - Inter-chunk: sequential state propagation via scan

    Inference (recurrent):
        - Single-step state update
        - h_t = decay * h_{t-1} + beta_t * (v_t ⊗ k_t)
        - o_t = h_t @ q_t

References:
    - Kimi Linear: https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct
    - FLA: https://github.com/fla-org/flash-linear-attention
"""

import typing as tp

import jax
import jax.numpy as jnp
from eformer.loggings import get_logger
from eformer.pytree import auto_pytree
from ejkernel.modules import kda_chunk_local as ejkernel_kda_chunk_local  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.modules.operations import KdaChunkConfig  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.modules.operations import kda_chunk as ejkernel_kda_chunk  # pyright: ignore[reportMissingTypeStubs]
from jax import lax
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Float
from spectrax import sanitize_partition_spec_for_mesh_and_shape, with_sharding_constraint

from easydel.caching import KDACacheView
from easydel.infra.etils import KDA_CHUNK_IMPLS, KDA_CHUNK_PRECISIONS
from easydel.infra.sequence_packing import normalize_packed_segment_ids
from easydel.infra.sharding import mesh_axis_size, resolve_stage_mesh
from easydel.utils.helpers import check_bool_flag

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationImpl, OperationRegistry, run_mosaic_kernel
from ..requirements import (
    CacheType,
    ExecutionMode,
    MetadataField,
    OperationRequirements,
    RequirementsBuilder,
)
from ..runtime import resolve_operation
from ._common import get_operation_config

logger = get_logger(__name__)

_MATMUL_PRECISION = lax.Precision.HIGHEST


def l2norm(x, axis=-1, eps=1e-6):
    """Normalize ``x`` to unit L2 norm along ``axis``.

    Implementation uses ``rsqrt`` for numerical stability:
    ``inv_norm = rsqrt(sum(x*x, axis=axis) + eps)`` and
    ``x_normalized = x * inv_norm``. The KDA forward pass invokes this
    on Q and K to keep the recurrent state norms bounded across long
    decode loops.

    Args:
        x: Input tensor; any shape and floating dtype is accepted.
        axis: Reduction axis. Defaults to the trailing axis.
        eps: Stability epsilon mixed in before ``rsqrt`` to bound the
            output magnitude on zero-magnitude rows.

    Returns:
        jnp.ndarray: Same shape and dtype as ``x``, with elements along
        ``axis`` summing in squared magnitude to approximately 1.
    """
    inv_norm = lax.rsqrt(jnp.sum(x * x, axis=axis, keepdims=True) + eps)
    return x * inv_norm


def fused_kda_gate(
    gate: Float[Array, "..."],
    A_log: Float[Array, "num_heads"],  # noqa: F821
    dt_bias: Float[Array, "num_heads"],  # noqa: F821
):
    """Materialise the per-token KDA log-decay from raw f_b / A_log / dt_bias.

    Implements the fused expression
    ``decay = -exp(A_log) * softplus(gate + dt_bias)`` used by the Kimi
    Linear / KDA recurrence. The negative ``-exp(A_log)`` factor keeps
    the recurrent state contractive; the softplus ensures the
    per-token rate is strictly positive even when ``gate + dt_bias``
    goes negative.

    All arithmetic is performed in float32 and the output keeps that
    dtype so the downstream ``exp(decay)`` stays numerically stable
    even for long sequences. Shapes use broadcasting: ``A_log`` and
    ``dt_bias`` are per-head ``(num_heads,)``, ``gate`` is
    ``(batch, seq, num_heads)``.

    Args:
        gate: Per-token gate from the ``f_b_proj`` head, shape
            ``(batch, seq, num_heads)``.
        A_log: Per-head log-decay parameter, shape ``(num_heads,)``.
        dt_bias: Per-head time-discretisation bias, shape
            ``(num_heads,)``.

    Returns:
        Float[Array, "batch seq num_heads"]: The float32 log-decay
        ready to be exponentiated inside the KDA state update.
    """
    A = -jnp.exp(A_log.astype(jnp.float32))
    gate = gate.astype(jnp.float32)
    dt_bias = dt_bias.astype(jnp.float32)
    # softplus(gate + dt_bias)
    gate_biased = gate + dt_bias
    # Overflow-safe softplus (log1p(exp(x)) is inf for x > ~88 and NaN in the gradient).
    softplus_gate = jax.nn.softplus(gate_biased)
    decay = A * softplus_gate
    return decay


@auto_pytree
class KDAOutput(AttentionOutput):
    """Output container for KDA operation.

    Extends AttentionOutput with recurrent state fields needed for
    hybrid attention models.

    Attributes:
        attention_outputs: Output tensor [batch, seq_len, num_heads, head_dim]
        attention_weights: Always None for linear attention (no explicit weights)
        q_conv_state: Updated Q convolution state [batch, key_dim, d_conv]
        k_conv_state: Updated K convolution state [batch, key_dim, d_conv]
        v_conv_state: Updated V convolution state [batch, value_dim, d_conv]
        recurrent_state: Updated recurrent state [batch, num_heads, head_dim, d_state]
    """

    q_conv_state: Float[Array, "batch key_dim d_conv"] | None = None
    k_conv_state: Float[Array, "batch key_dim d_conv"] | None = None
    v_conv_state: Float[Array, "batch value_dim d_conv"] | None = None
    recurrent_state: Float[Array, "batch num_heads head_dim d_state"] | None = None


def _recurrent_kda_fwd(
    query: Float[Array, "batch num_heads seq_len head_dim"],
    key: Float[Array, "batch num_heads seq_len head_dim"],
    value: Float[Array, "batch num_heads seq_len d_state"],
    beta: Float[Array, "batch num_heads seq_len"],
    decay: Float[Array, "batch num_heads seq_len"] | None,
    initial_state: Float[Array, "batch num_heads head_dim d_state"] | None = None,
    use_qk_l2norm: bool = True,
    segment_ids: Array | None = None,
    continue_initial_state: bool = False,
) -> tuple[
    Float[Array, "batch num_heads seq_len d_state"],
    Float[Array, "batch num_heads head_dim d_state"],
]:
    """Sequential per-head-decay KDA recurrence over a full sequence.

    Thin wrapper over :func:`_recurrent_kda_per_channel_fwd` (the reference
    path used by :func:`_chunk_kda_fwd` and as a fallback for tiny sequences
    where chunking adds overhead): the per-head log-decay is broadcast with a
    trailing singleton channel axis, ``decay[..., None]``, so the shared
    per-channel scan applies ``exp(g)``
    per head. The bodies are identical except that broadcast axis. All math
    is done in float32.

    Args:
        query: ``(batch, num_heads, seq_len, head_dim)``.
        key: ``(batch, num_heads, seq_len, head_dim)``.
        value: ``(batch, num_heads, seq_len, d_state)``.
        beta: Per-token gating coefficient,
            ``(batch, num_heads, seq_len)``.
        decay: Per-token log-decay, ``(batch, num_heads, seq_len)``;
            pass ``None`` to disable decay (equivalent to all-zeros).
        initial_state: Optional starting recurrent state,
            ``(batch, num_heads, head_dim, d_state)``. Defaults to
            zeros.
        use_qk_l2norm: Whether to L2-normalize ``query`` and ``key``
            before the loop.
        segment_ids: Optional packed-sequence ids,
            ``(batch, seq_len)``; state resets at segment boundaries and
            padded steps emit zero outputs.
        continue_initial_state: Preserve incoming memory into the first live segment
            and retain memory over padding. Later segment changes still reset state.
            False preserves the packed-training first-segment reset/padding behavior.

    Returns:
        tuple: ``(outputs, final_state)`` where ``outputs`` has shape
        ``(batch, num_heads, seq_len, d_state)`` and ``final_state``
        has shape ``(batch, num_heads, head_dim, d_state)``.
    """
    batch, num_heads, seq_len = beta.shape
    if decay is None:
        # The per-head contract zero-fills a missing decay (state carried
        # forward untouched); the per-channel kernel requires an explicit g.
        decay = jnp.zeros((batch, num_heads, seq_len), dtype=jnp.float32)
    return _recurrent_kda_per_channel_fwd(
        query=query,
        key=key,
        value=value,
        beta=beta,
        decay=decay[..., None],
        initial_state=initial_state,
        use_qk_l2norm=use_qk_l2norm,
        segment_ids=segment_ids,
        continue_initial_state=continue_initial_state,
    )


def _chunk_kda_fwd(
    query: Float[Array, "batch num_heads seq_len head_dim"],
    key: Float[Array, "batch num_heads seq_len head_dim"],
    value: Float[Array, "batch num_heads seq_len d_state"],
    beta: Float[Array, "batch num_heads seq_len"],
    decay: Float[Array, "batch num_heads seq_len"] | None,
    chunk_size: int = 64,
    initial_state: Float[Array, "batch num_heads head_dim d_state"] | None = None,
    use_qk_l2norm: bool = True,
) -> tuple[
    Float[Array, "batch num_heads seq_len d_state"],
    Float[Array, "batch num_heads head_dim d_state"],
]:
    """Chunked KDA forward pass for training / long-context decode.

    Implements the FLA-style two-level decomposition: each contiguous
    block of ``chunk_size`` tokens is processed in parallel via the
    intra-chunk attention pattern (computed at ``Precision.HIGHEST``),
    while the recurrent state is propagated *between* chunks using
    ``lax.scan``. The intra-chunk path solves a unit lower-triangular
    system to mix the gated delta updates inside the chunk; the
    inter-chunk path applies the cumulative-decay matmul plus the
    delta correction.

    The sequence is right-padded to a multiple of ``chunk_size``; the
    pad is stripped from the final output before returning. All math
    runs in float32 internally; outputs are returned in float32 too -
    callers cast back to runtime dtype as needed.

    Args:
        query: ``(batch, num_heads, seq_len, head_dim)``.
        key: ``(batch, num_heads, seq_len, head_dim)``.
        value: ``(batch, num_heads, seq_len, d_state)``.
        beta: Per-token gating, ``(batch, num_heads, seq_len)``.
        decay: Per-token log-decay, ``(batch, num_heads, seq_len)``;
            pass ``None`` to disable decay.
        chunk_size: Chunk granularity used for the intra-chunk parallel
            kernel. Must divide the (padded) sequence length.
        initial_state: Optional starting recurrent state,
            ``(batch, num_heads, head_dim, d_state)``.
        use_qk_l2norm: Whether to L2-normalize ``query`` and ``key``
            before processing.

    Returns:
        tuple: ``(outputs, final_state)`` with outputs of shape
        ``(batch, num_heads, seq_len, d_state)`` (the padding is
        sliced away) and final state of shape
        ``(batch, num_heads, head_dim, d_state)``.
    """
    B, H, L, K_dim = query.shape
    V_dim = value.shape[-1]

    if use_qk_l2norm:
        query = l2norm(query, axis=-1, eps=1e-6)
        key = l2norm(key, axis=-1, eps=1e-6)

    query = query.astype(jnp.float32)
    key = key.astype(jnp.float32)
    value = value.astype(jnp.float32)
    beta = beta.astype(jnp.float32)

    if decay is None:
        decay = jnp.zeros((B, H, L), dtype=jnp.float32)
    else:
        decay = decay.astype(jnp.float32)

    pad_size = (chunk_size - L % chunk_size) % chunk_size
    if pad_size > 0:
        query = jnp.pad(query, ((0, 0), (0, 0), (0, pad_size), (0, 0)))
        key = jnp.pad(key, ((0, 0), (0, 0), (0, pad_size), (0, 0)))
        value = jnp.pad(value, ((0, 0), (0, 0), (0, pad_size), (0, 0)))
        beta = jnp.pad(beta, ((0, 0), (0, 0), (0, pad_size)))
        decay = jnp.pad(decay, ((0, 0), (0, 0), (0, pad_size)))

    total_len = L + pad_size
    num_chunks = total_len // chunk_size

    scale = 1.0 / (K_dim**0.5)
    query = query * scale

    v_beta = value * beta[:, :, :, None]
    k_beta = key * beta[:, :, :, None]

    query = query.reshape(B, H, num_chunks, chunk_size, K_dim)
    key = key.reshape(B, H, num_chunks, chunk_size, K_dim)
    value = value.reshape(B, H, num_chunks, chunk_size, V_dim)
    k_beta = k_beta.reshape(B, H, num_chunks, chunk_size, K_dim)
    v_beta = v_beta.reshape(B, H, num_chunks, chunk_size, V_dim)
    g = decay.reshape(B, H, num_chunks, chunk_size)

    mask_triu = jnp.triu(jnp.ones((chunk_size, chunk_size), dtype=bool), k=0)

    g_cumsum = jnp.cumsum(g, axis=-1)

    g_diff = g_cumsum[:, :, :, :, None] - g_cumsum[:, :, :, None, :]  # (B, H, C, cs, cs)
    g_diff = jnp.tril(g_diff)
    decay_mask = jnp.exp(g_diff)
    decay_mask = jnp.tril(decay_mask)

    attn = jnp.einsum("bhcik,bhcjk->bhcij", k_beta, key, precision=_MATMUL_PRECISION)
    attn = -(attn * decay_mask)
    attn = jnp.where(mask_triu, 0.0, attn)

    def resolve_intra_chunk_row(attn_chunk, i):
        """Resolve the i-th row of an intra-chunk attention block in place.

        Implements the partial-sum update used by the KDA chunked
        algorithm: each row is augmented with contributions from earlier
        rows so the final ``(I + L)`` lower-triangular system is solved
        iteratively without an explicit triangular solve.

        Args:
            attn_chunk: ``(chunk_size, chunk_size)`` float matrix being
                resolved row-by-row inside :func:`lax.scan`.
            i: Current row index (scalar tracer fed by ``lax.scan``).

        Returns:
            tuple: ``(updated_attn_chunk, None)`` where the carry is the
            chunk after the i-th row has been updated and the scan output
            is unused.
        """
        row = attn_chunk[i, :]
        idx = jnp.arange(chunk_size)
        mask_lt_i = idx < i
        contribution = jnp.sum(row[:, None] * attn_chunk * mask_lt_i[:, None] * mask_lt_i[None, :], axis=0)

        new_row = row + contribution
        new_row = jnp.where(mask_lt_i, new_row, row)

        return attn_chunk.at[i].set(new_row), None

    def resolve_single_chunk(attn_single):
        """Run :func:`resolve_intra_chunk_row` over every row of one chunk.

        Args:
            attn_single: ``(chunk_size, chunk_size)`` matrix for a single
                ``(batch, head, chunk)`` triple.

        Returns:
            jax.Array: Same-shaped matrix after all rows have been resolved.
        """
        resolved, _ = lax.scan(resolve_intra_chunk_row, attn_single, jnp.arange(chunk_size))
        return resolved

    attn_flat = attn.reshape(-1, chunk_size, chunk_size)
    attn_resolved = jax.vmap(resolve_single_chunk)(attn_flat)
    attn = attn_resolved.reshape(B, H, num_chunks, chunk_size, chunk_size)
    eye = jnp.eye(chunk_size, dtype=attn.dtype)
    attn = attn + eye
    value_local = jnp.einsum("bhcij,bhcjv->bhciv", attn, v_beta, precision=_MATMUL_PRECISION)
    k_beta_scaled = k_beta * jnp.exp(g_cumsum)[:, :, :, :, None]
    k_cumdecay = jnp.einsum("bhcij,bhcjk->bhcik", attn, k_beta_scaled, precision=_MATMUL_PRECISION)

    if initial_state is None:
        initial_state = jnp.zeros((B, H, K_dim, V_dim), dtype=jnp.float32)
    else:
        initial_state = initial_state.astype(jnp.float32)

    mask_triu_inner = jnp.triu(jnp.ones((chunk_size, chunk_size), dtype=bool), k=1)

    xs = {
        "query": query.transpose(2, 0, 1, 3, 4),  # (C, B, H, cs, K)
        "key": key.transpose(2, 0, 1, 3, 4),  # (C, B, H, cs, K)
        "value": value_local.transpose(2, 0, 1, 3, 4),  # (C, B, H, cs, V)
        "k_cumdecay": k_cumdecay.transpose(2, 0, 1, 3, 4),  # (C, B, H, cs, K)
        "g_cumsum": g_cumsum.transpose(2, 0, 1, 3),  # (C, B, H, cs)
        "decay_mask": decay_mask.transpose(2, 0, 1, 3, 4),  # (C, B, H, cs, cs)
    }

    def chunk_step(state, inputs):
        """Inter-chunk KDA recurrence step driven by ``lax.scan``.

        Computes the per-chunk output by combining the carried-over
        recurrent ``state`` with the local intra-chunk attention pattern,
        then advances the state through the chunk by applying the
        accumulated gated decay.

        Args:
            state: Recurrent state of shape ``(B, H, K_dim, V_dim)``.
            inputs: Dict with ``query``, ``key``, ``value``, ``k_cumdecay``,
                ``g_cumsum`` and ``decay_mask`` entries for the current
                chunk (see the surrounding ``xs`` construction for shapes).

        Returns:
            tuple: ``(new_state, core_out)``. ``new_state`` carries the
            recurrent buffer to the next chunk; ``core_out`` is the
            chunk's output of shape ``(B, H, chunk_size, V_dim)``.
        """
        q_i = inputs["query"]  # (B, H, cs, K)
        k_i = inputs["key"]  # (B, H, cs, K)
        v_i = inputs["value"]  # (B, H, cs, V)
        k_cumdecay_i = inputs["k_cumdecay"]  # (B, H, cs, K)
        g_cumsum_i = inputs["g_cumsum"]  # (B, H, cs)
        decay_mask_i = inputs["decay_mask"]  # (B, H, cs, cs)

        attn_qk = jnp.einsum("bhik,bhjk->bhij", q_i, k_i, precision=_MATMUL_PRECISION)
        attn_qk = attn_qk * decay_mask_i
        attn_qk = jnp.where(mask_triu_inner, 0.0, attn_qk)

        v_prime = jnp.einsum("bhik,bhkv->bhiv", k_cumdecay_i, state, precision=_MATMUL_PRECISION)

        v_new = v_i - v_prime

        q_scaled = q_i * jnp.exp(g_cumsum_i)[:, :, :, None]
        attn_inter = jnp.einsum("bhik,bhkv->bhiv", q_scaled, state, precision=_MATMUL_PRECISION)

        core_out = attn_inter + jnp.einsum("bhij,bhjv->bhiv", attn_qk, v_new, precision=_MATMUL_PRECISION)

        g_end = g_cumsum_i[:, :, -1]  # (B, H)
        state_decayed = state * jnp.exp(g_end)[:, :, None, None]

        g_diff_state = g_end[:, :, None] - g_cumsum_i  # (B, H, cs)
        k_scaled = k_i * jnp.exp(g_diff_state)[:, :, :, None]  # (B, H, cs, K)

        state_update = jnp.einsum("bhik,bhiv->bhkv", k_scaled, v_new, precision=_MATMUL_PRECISION)

        new_state = state_decayed + state_update

        return new_state, core_out

    final_state, core_attn_out = lax.scan(chunk_step, initial_state, xs)

    # Transpose back and reshape: (C, B, H, cs, V) -> (B, H, C, cs, V) -> (B, H, L, V)
    core_attn_out = core_attn_out.transpose(1, 2, 0, 3, 4)
    core_attn_out = core_attn_out.reshape(B, H, -1, V_dim)
    core_attn_out = core_attn_out[:, :, :L, :]  # Remove padding

    return core_attn_out, final_state


def _single_step_kda_fwd_bthd(
    query: Float[Array, "batch 1 num_heads head_dim"],
    key: Float[Array, "batch 1 num_heads head_dim"],
    value: Float[Array, "batch 1 num_heads d_state"],
    beta: Float[Array, "batch 1 num_heads"],
    decay: Float[Array, "batch 1 num_heads"] | None,
    recurrent_state: Float[Array, "batch num_heads head_dim d_state"],
    use_qk_l2norm: bool = True,
) -> tuple[
    Float[Array, "batch 1 num_heads d_state"],
    Float[Array, "batch num_heads head_dim d_state"],
]:
    """One-step KDA recurrence for inputs in BTHD layout (decode path).

    Thin shim around :func:`_single_step_kda_core` for the
    ``(batch, seq, num_heads, head_dim)`` layout used by the public
    :class:`KernelDeltaAttnOp` forward. Slices the ``seq=1`` axis,
    delegates to :func:`_single_step_kda_core`, and reattaches the
    sequence axis on the output.

    Args:
        query: ``(batch, 1, num_heads, head_dim)``.
        key: ``(batch, 1, num_heads, head_dim)``.
        value: ``(batch, 1, num_heads, d_state)``.
        beta: ``(batch, 1, num_heads)`` gating coefficient.
        decay: Optional ``(batch, 1, num_heads)`` log-decay; ``None``
            disables the exponential state decay this step.
        recurrent_state: ``(batch, num_heads, head_dim, d_state)``.
        use_qk_l2norm: Whether to L2-normalize Q and K before the update.

    Returns:
        tuple: ``(output, new_state)`` with output of shape
        ``(batch, 1, num_heads, d_state)``.
    """
    output, new_state = _single_step_kda_core(
        query=query[:, 0, :, :],
        key=key[:, 0, :, :],
        value=value[:, 0, :, :],
        beta=beta[:, 0, :],
        decay=None if decay is None else decay[:, 0, :],
        recurrent_state=recurrent_state,
        use_qk_l2norm=use_qk_l2norm,
    )
    return output[:, None, :, :], new_state


def _single_step_kda_core(
    query: Float[Array, "batch num_heads head_dim"],
    key: Float[Array, "batch num_heads head_dim"],
    value: Float[Array, "batch num_heads d_state"],
    beta: Float[Array, "batch num_heads"],
    decay: Float[Array, "batch num_heads"] | None,
    recurrent_state: Float[Array, "batch num_heads head_dim d_state"],
    use_qk_l2norm: bool = True,
) -> tuple[
    Float[Array, "batch num_heads d_state"],
    Float[Array, "batch num_heads head_dim d_state"],
]:
    """Shared single-step KDA recurrence over squeezed decode tensors.

    Backbone of the BHTD and BTHD decode shims; the layout-specific
    wrappers squeeze and re-expand the time axis around this call.
    Computes one step of the Kernel Delta Attention recurrence:

    1. Optional L2-normalisation of Q and K (matches FLA convention).
    2. Cast to float32 for stable accumulation; scale ``query`` by
       ``head_dim ** -0.5``.
    3. Apply exponential decay to the recurrent state when ``decay`` is
       provided: ``state *= exp(decay)[..., None, None]``.
    4. Compute ``kv_mem = sum(state * key[..., None], axis=-2)`` and
       the gated delta ``delta = (value - kv_mem) * beta[..., None]``.
    5. Update the state: ``state += key[..., None] * delta[..., None, :]``.
    6. Read out the output: ``output = sum(state * query[..., None],
       axis=-2)``.
    7. Cast the output back to the input dtype and return both the
       output and the float32 ``new_state`` for the caller to persist.

    Args:
        query: ``(batch, num_heads, head_dim)``.
        key: ``(batch, num_heads, head_dim)``.
        value: ``(batch, num_heads, d_state)``.
        beta: ``(batch, num_heads)`` gating coefficient (already
            sigmoid-activated upstream).
        decay: Optional ``(batch, num_heads)`` log-decay; pass ``None``
            to skip the multiplicative state decay (equivalent to
            ``decay=0``).
        recurrent_state: ``(batch, num_heads, head_dim, d_state)``.
        use_qk_l2norm: Whether to L2-normalize ``query`` and ``key``
            before the update. Match the chunked path's setting to
            keep training and inference consistent.

    Returns:
        tuple: ``(output, new_state)`` with output of shape
        ``(batch, num_heads, d_state)`` cast to ``query.dtype`` and
        ``new_state`` retained in float32 to feed the next decode step.
    """
    if use_qk_l2norm:
        query = l2norm(query, axis=-1, eps=1e-6)
        key = l2norm(key, axis=-1, eps=1e-6)

    input_dtype = query.dtype
    query = query.astype(jnp.float32)
    key = key.astype(jnp.float32)
    value = value.astype(jnp.float32)
    beta = beta.astype(jnp.float32)
    recurrent_state = recurrent_state.astype(jnp.float32)

    head_dim = query.shape[-1]
    scale = 1.0 / (head_dim**0.5)
    query = query * scale

    if decay is not None:
        decay = decay.astype(jnp.float32)
        recurrent_state = recurrent_state * jnp.exp(decay)[:, :, None, None]

    kv_mem = jnp.sum(recurrent_state * key[:, :, :, None], axis=-2)
    delta = (value - kv_mem) * beta[:, :, None]
    new_state = recurrent_state + key[:, :, :, None] * delta[:, :, None, :]
    output = jnp.sum(new_state * query[:, :, :, None], axis=-2)
    return output.astype(input_dtype), new_state


def fused_kda_gate_per_channel(
    gate: Float[Array, "batch seq qkv_dim"],
    A_log: Float[Array, "num_heads"],  # noqa: F821
    dt_bias: Float[Array, "qkv_dim"],  # noqa: F821
    *,
    lower_bound: float | None,
) -> Float[Array, "batch seq num_heads head_dim"]:
    """Materialise the per-channel KDA log-decay (GLM-5-Next safe gate or Kimi Linear softplus gate).

    The forget gate is a two-layer MLP ``f_b(f_a(x))`` whose ``qkv_dim`` output
    is viewed as ``(num_heads, head_dim)``, so the decay varies per *channel*.
    ``lower_bound`` is required because the two forms are different models:
    with a safe-gate lower bound the log-decay is

        ``g = lower_bound * sigmoid(exp(A_log_head) * (gate + dt_bias))``

    so ``g`` lies in ``[lower_bound, 0)`` and ``exp(g)`` contracts the
    recurrent state. With ``lower_bound=None`` it is Kimi Linear's softplus
    form ``-exp(A_log_head) * softplus(gate + dt_bias)``, matching the HF
    reference.

    Args:
        gate: Raw ``f_b_proj`` output before head reshaping,
            ``(batch, seq, num_heads * head_dim)``.
        A_log: Per-head log-decay magnitude, ``(num_heads,)`` — broadcast
            across each head's channels.
        dt_bias: Per-channel time-discretisation bias,
            ``(num_heads * head_dim,)``.
        lower_bound: Safe lower bound of the sigmoid gate (GLM-5-Next), or
            ``None`` for the unbounded softplus gate (Kimi Linear).

    Returns:
        Float[Array, "batch seq num_heads head_dim"]: Float32 per-channel
        log-decay ready for the per-channel KDA kernels.
    """
    qkv_dim = dt_bias.shape[-1]
    num_heads = A_log.shape[-1]
    head_dim = qkv_dim // num_heads
    gate = gate.astype(jnp.float32) + dt_bias.astype(jnp.float32).reshape(1, 1, qkv_dim)
    gate = gate.reshape(gate.shape[0], gate.shape[1], num_heads, head_dim)
    decay_rate = jnp.exp(A_log.astype(jnp.float32)).reshape(1, 1, num_heads, 1)
    if lower_bound is not None:
        return jnp.asarray(lower_bound, jnp.float32) * jax.nn.sigmoid(decay_rate * gate)
    # ``jax.nn.softplus`` (logaddexp) is finite in value AND gradient for any finite input.
    # ``where(gate > 20, gate, log1p(exp(gate)))`` still differentiated the dead branch:
    # exp overflowed to inf and its cotangent became 0 * inf = NaN.
    softplus_gate = jax.nn.softplus(gate)
    return -decay_rate * softplus_gate


def _recurrent_kda_per_channel_fwd(
    query: Float[Array, "batch num_heads seq_len head_dim"],
    key: Float[Array, "batch num_heads seq_len head_dim"],
    value: Float[Array, "batch num_heads seq_len d_state"],
    beta: Float[Array, "batch num_heads seq_len"],
    decay: Float[Array, "batch num_heads seq_len head_dim"],
    initial_state: Float[Array, "batch num_heads head_dim d_state"] | None = None,
    use_qk_l2norm: bool = True,
    segment_ids: Array | None = None,
    continue_initial_state: bool = False,
) -> tuple[
    Float[Array, "batch num_heads seq_len d_state"],
    Float[Array, "batch num_heads head_dim d_state"],
]:
    """Sequential per-channel-decay KDA recurrence (reference path).

    GLM-5-Next variant of :func:`_recurrent_kda_fwd`: the only difference is
    that ``decay`` carries a trailing ``head_dim`` axis, so each step scales
    the recurrent state per channel, ``state *= exp(g)[:, :, :, None]``,
    instead of per head. Everything else — float32 math, L2-normed Q/K, the
    gated delta update, and the packed-segment reset logic — mirrors the
    per-head implementation exactly.

    Args:
        query: ``(batch, num_heads, seq_len, head_dim)``.
        key: ``(batch, num_heads, seq_len, head_dim)``.
        value: ``(batch, num_heads, seq_len, d_state)``.
        beta: Per-token gating, ``(batch, num_heads, seq_len)``.
        decay: Per-token **per-channel** log-decay,
            ``(batch, num_heads, seq_len, head_dim)``.
        initial_state: Optional starting recurrent state,
            ``(batch, num_heads, head_dim, d_state)``.
        use_qk_l2norm: Whether to L2-normalize Q and K before the loop.
        segment_ids: Optional packed-sequence ids,
            ``(batch, seq_len)``; state resets at segment boundaries and
            padded steps emit zero outputs.
        continue_initial_state: Preserve incoming memory into the first live segment
            and retain memory over padding. Later segment changes still reset state.
            False preserves the packed-training first-segment reset/padding behavior.

    Returns:
        tuple: ``(outputs, final_state)`` — outputs of shape
        ``(batch, num_heads, seq_len, d_state)`` and final state of shape
        ``(batch, num_heads, head_dim, d_state)``, both float32.
    """
    B, H, L, K_dim = query.shape
    V_dim = value.shape[-1]

    if use_qk_l2norm:
        query = l2norm(query, axis=-1, eps=1e-6)
        key = l2norm(key, axis=-1, eps=1e-6)

    scale = 1.0 / (K_dim**0.5)
    query = query * scale

    if initial_state is None:
        initial_state = jnp.zeros((B, H, K_dim, V_dim), dtype=jnp.float32)
    else:
        initial_state = initial_state.astype(jnp.float32)
    query = query.astype(jnp.float32)
    key = key.astype(jnp.float32)
    value = value.astype(jnp.float32)
    beta = beta.astype(jnp.float32)
    decay = decay.astype(jnp.float32)

    q_seq = query.transpose(2, 0, 1, 3)  # (L, B, H, K)
    k_seq = key.transpose(2, 0, 1, 3)  # (L, B, H, K)
    v_seq = value.transpose(2, 0, 1, 3)  # (L, B, H, V)
    g_seq = decay.transpose(2, 0, 1, 3)  # (L, B, H, K)
    b_seq = beta.transpose(2, 0, 1)  # (L, B, H)
    if segment_ids is not None:
        segment_ids = normalize_packed_segment_ids(segment_ids, L, pad_from_last=False)
        seg_seq = segment_ids.swapaxes(0, 1)  # (L, B)
        initial_segment = jnp.full((B,), -1, dtype=seg_seq.dtype)

    def step_fn(carry, inputs):
        """Single-token per-channel KDA step used by ``lax.scan``.

        Args:
            state: Recurrent state ``(B, H, K, V)`` (plus the segment
                carry when ``segment_ids`` is given).
            inputs: Tuple ``(q_t, k_t, v_t, g_t, beta_t)`` with per-channel
                ``g_t`` of shape ``(B, H, K)`` (plus the segment id).

        Returns:
            tuple: ``(new_state, output)`` — state ``(B, H, K, V)`` and
            output ``(B, H, V)``.
        """
        if segment_ids is None:
            state = carry
            q_t, k_t, v_t, g_t, beta_t = inputs
            valid = None
            next_segment = None
        else:
            state, prev_segment = carry
            q_t, k_t, v_t, g_t, beta_t, segment_t = inputs
            valid = segment_t >= 0
            old_state = state
            new_segment = valid & (segment_t != prev_segment)
            if continue_initial_state:
                # The first live segment continues incoming memory, even after leading padding.
                new_segment = new_segment & (prev_segment >= 0)
            state = jnp.where(new_segment[:, None, None, None], jnp.zeros_like(state), state)
            next_segment = jnp.where(valid, segment_t, prev_segment if continue_initial_state else -1)
        g_exp = jnp.exp(g_t)[:, :, :, None]  # (B, H, K, 1) — per-channel decay
        beta_scaled = beta_t[:, :, None]
        state = state * g_exp
        kv_mem = jnp.sum(state * k_t[:, :, :, None], axis=-2)

        delta = (v_t - kv_mem) * beta_scaled
        state = state + k_t[:, :, :, None] * delta[:, :, None, :]
        output = jnp.sum(state * q_t[:, :, :, None], axis=-2)
        if valid is not None:
            output = jnp.where(valid[:, None, None], output, jnp.zeros_like(output))
            padding_state = old_state if continue_initial_state else jnp.zeros_like(state)
            state = jnp.where(valid[:, None, None, None], state, padding_state)
            return (state, next_segment), output

        return state, output

    if segment_ids is None:
        final_state, outputs = lax.scan(step_fn, initial_state, (q_seq, k_seq, v_seq, g_seq, b_seq))
    else:
        (final_state, _), outputs = lax.scan(
            step_fn,
            (initial_state, initial_segment),
            (q_seq, k_seq, v_seq, g_seq, b_seq, seg_seq),
        )
    outputs = outputs.transpose(1, 2, 0, 3)

    return outputs, final_state


@OperationRegistry.register
class KdaChunkLocalOp(OperationImpl):
    """Stateless per-channel KDA chunk-local matrices adapter over ``ejkernel.modules.kda_chunk_local``.

    Registered under ``"kda_chunk_local"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"kda_chunk_local"``."""
        return "kda_chunk_local"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for KDA chunk-local."""
        del mode
        return (
            RequirementsBuilder("kda_chunk_local")
            .require_metadata(MetadataField.NONE)
            .support_cache(CacheType.any())
            .no_cache_required()
            .build()
        )

    @jax.named_scope("easydel-kda-chunk-local-native")
    def forward_native(
        self,
        k_beta: Float[Array, "... chunk_size head_dim"],
        key: Float[Array, "... chunk_size head_dim"],
        query: Float[Array, "... chunk_size head_dim"],
        g_cumsum: Float[Array, "... chunk_size head_dim"],
        *,
        sub_block: int | None = None,
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: tuple[PartitionSpec, PartitionSpec] | None = None,
        **kwargs,
    ) -> tuple[Float[Array, "... chunk_size chunk_size"], Float[Array, "... chunk_size chunk_size"]]:
        """Execute per-channel KDA chunk-local matrices via ``ejkernel.modules.kda_chunk_local``."""
        del kwargs
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = self.resolve_ejkernel_platform(
            cfg=resolved_cfg,
            explicit_platform=platform,
            use_metadata_platform=False,
        )
        resolved_mesh = mesh
        if resolved_mesh is None and in_specs is not None and out_specs is not None and self.metadata is not None:
            resolved_mesh = getattr(self.metadata, "mesh", None)
        return ejkernel_kda_chunk_local(
            k_beta,
            key,
            query,
            g_cumsum,
            sub_block=sub_block,
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=resolved_mesh,
            in_specs=in_specs,
            out_specs=out_specs,
        )


def _kda_chunk_local(k_beta, key, query, g_cumsum, *, mesh=None, lead_specs=None, sub_block: int = 16):
    """Dispatch ejkernel ``kda_chunk_local`` on ``(C, R, H, cs, K)`` chunk tensors.

    A Mosaic (Pallas) call cannot be SPMD-partitioned, so it is used only when that is safe:
    TPU backend and either a single device (``mesh`` of size 1, or no mesh on a 1-device
    host) or a multi-device ``mesh`` with ``lead_specs = (batch_axes, head_axes)`` for the
    inputs, in which case it runs under ``shard_map`` (chunks are independent on every
    leading axis). Everything else uses the XLA implementation, and each such fallback
    logs its reason once.

    When traced inside an outer ``shard_map`` with manual axes (e.g. an SPMD pipeline body),
    a nested ``shard_map`` over the full mesh is invalid: the Pallas kernel then runs
    directly if every remaining auto axis has size 1, and falls back to XLA otherwise.
    """
    args = (k_beta, key, query, g_cumsum)
    op = resolve_operation("kda_chunk_local")
    if check_bool_flag("FORCE_NATIVE_RUNTIME", False) or jax.default_backend() != "tpu":
        return op(*args, platform="xla")

    def fallback(reason):
        logger.warning_once(f"kda_chunk_local: {reason}; using the XLA implementation.")
        return op(*args, platform="xla")

    def specs():
        if lead_specs is None:
            return None
        spec = PartitionSpec(None, lead_specs[0], lead_specs[1], None, None)
        return (spec,) * 4, (spec, spec)

    return run_mosaic_kernel(
        lambda *a: op(*a, sub_block=sub_block, platform="pallas"),
        fallback,
        args,
        mesh=mesh,
        specs=specs,
    )


def _chunk_kda_per_channel_fwd(
    query: Float[Array, "batch num_heads seq_len head_dim"],
    key: Float[Array, "batch num_heads seq_len head_dim"],
    value: Float[Array, "batch num_heads seq_len d_state"],
    beta: Float[Array, "batch num_heads seq_len"],
    decay: Float[Array, "batch num_heads seq_len head_dim"],
    chunk_size: int = 64,
    initial_state: Float[Array, "batch num_heads head_dim d_state"] | None = None,
    use_qk_l2norm: bool = True,
    segment_ids: Array | None = None,
    kernel_mesh=None,
    kernel_lead_specs: tuple | None = None,
    continue_initial_state: bool = False,
) -> tuple[
    Float[Array, "batch num_heads seq_len d_state"],
    Float[Array, "batch num_heads head_dim d_state"],
]:
    """Chunked per-channel-decay KDA forward for training / long decode.

    ``segment_ids`` (packed training) resets the state at segment boundaries and treats
    negative ids as padding, matching :func:`_recurrent_kda_per_channel_fwd`.

    Thin wrapper over :func:`_chunked_scan_per_channel_rows` (rows = batch,
    ``token_valid`` all-ones). The GLM-5-Next chunked algorithm mirrors HF
    ``chunk_kimi_delta_attention``: the cumulative log-decay ``g`` carries a
    trailing ``head_dim`` axis, so every decay factor becomes per-channel —

    - ``decay_mask[i, j, :] = exp(g_cumsum[i, :] - g_cumsum[j, :])`` enters
      the decay-weighted ``k_beta . key`` dot products inside the chunk,
    - ``k_cumdecay = attn @ (k_beta * exp(g_cumsum))`` scales each key
      channel by its own decay,
    - the inter-chunk query scale and the state's end-of-chunk decay apply
      ``exp(g)`` per channel, and the outer-state update uses
      ``k * exp(g_end - g)``.

    The chunk-local terms (``g_cumsum``, ``attn``, ``k_cumdecay``, ...) are
    materialized for every chunk of the whole sequence at once, and only the
    inter-chunk recurrent state is carried by the scan, so transient memory
    scales with sequence length (rely on outer remat for large batch x
    heads x length). All math runs in float32.

    Args:
        query: ``(batch, num_heads, seq_len, head_dim)``.
        key: ``(batch, num_heads, seq_len, head_dim)``.
        value: ``(batch, num_heads, seq_len, d_state)``.
        beta: Per-token gating, ``(batch, num_heads, seq_len)``.
        decay: Per-token **per-channel** log-decay,
            ``(batch, num_heads, seq_len, head_dim)``.
        chunk_size: Chunk granularity for the intra-chunk parallel kernel.
        initial_state: Optional starting recurrent state,
            ``(batch, num_heads, head_dim, d_state)``.
        use_qk_l2norm: Whether to L2-normalize Q and K before processing.
        segment_ids: Optional packed document IDs; negative IDs denote padding.
        kernel_mesh: Optional mesh for the chunk-local kernel.
        kernel_lead_specs: Optional row/head mesh axes for the chunk-local kernel.
        continue_initial_state: Continue incoming memory through the first valid
            segment and padding; False preserves packed-training resets.

    Returns:
        tuple: ``(outputs, final_state)`` with outputs of shape
        ``(batch, num_heads, seq_len, d_state)`` (padding removed) and
        final state ``(batch, num_heads, head_dim, d_state)``.
    """
    batch, _, seq_len = beta.shape
    return _chunked_scan_per_channel_rows(
        query=query,
        key=key,
        value=value,
        beta=beta,
        decay=decay,
        initial_state=initial_state,
        token_valid=jnp.ones((batch, seq_len), dtype=query.dtype),
        chunk_size=chunk_size,
        use_qk_l2norm=use_qk_l2norm,
        segment_ids=segment_ids,
        kernel_mesh=kernel_mesh,
        kernel_lead_specs=kernel_lead_specs,
        continue_initial_state=continue_initial_state,
    )


def _chunk_kda_per_channel_fused(
    query: Float[Array, "batch num_heads seq_len head_dim"],
    key: Float[Array, "batch num_heads seq_len head_dim"],
    value: Float[Array, "batch num_heads seq_len d_state"],
    beta: Float[Array, "batch num_heads seq_len"],
    decay: Float[Array, "batch num_heads seq_len head_dim"],
    chunk_size: int = 64,
    initial_state: Float[Array, "batch num_heads head_dim d_state"] | None = None,
    use_qk_l2norm: bool = True,
    segment_ids: Array | None = None,
    kernel_mesh=None,
    kernel_lead_specs: tuple | None = None,
    kernel_seq_spec=None,
    sequence_axis_name: str | None = None,
    continue_initial_state: bool = False,
    precision: str = "highest",
    cfg: KdaChunkConfig | None = None,
    decay_lower_bound: float | None = None,
    fallback_to_scan: bool = False,
) -> tuple[
    Float[Array, "batch num_heads seq_len d_state"],
    Float[Array, "batch num_heads head_dim d_state"],
]:
    """Per-channel chunked KDA through the fused ejkernel ``kda_chunk`` operation.

    Same contract as :func:`_chunk_kda_per_channel_fwd` (packed ``segment_ids`` with negative padding,
    ``continue_initial_state``). The Mosaic kernel cannot be SPMD-partitioned, so on TPU it runs directly on one
    device, under ``shard_map`` over ``kernel_lead_specs = (batch_axes, head_axes)`` when ``sp == 1``, or via
    ejkernel's sequence-parallel ``shard_map`` with ``sequence_axis_name`` when ``kernel_seq_spec`` is active.
    Where neither is safe (see :func:`run_mosaic_kernel`) it runs the ejkernel XLA implementation with a warning,
    as it does without a warning on other backends; with ``fallback_to_scan`` both cases run
    :func:`_chunk_kda_per_channel_fwd` instead.

    Args:
        query: ``(batch, num_heads, seq_len, head_dim)``.
        key: ``(batch, num_heads, seq_len, head_dim)``.
        value: ``(batch, num_heads, seq_len, d_state)``.
        beta: ``(batch, num_heads, seq_len)``.
        decay: Per-channel log-decay ``(batch, num_heads, seq_len, head_dim)``.
        chunk_size: Chunk length (a power of two in ``[8, 128]`` for the Pallas kernel).
        initial_state: Optional ``(batch, num_heads, head_dim, d_state)``.
        use_qk_l2norm: L2-normalise queries and keys.
        segment_ids: Optional packed ids ``(batch, seq_len)``; negative ids are padding.
        kernel_mesh: Optional mesh for the kernel's ``shard_map``.
        kernel_lead_specs: Optional ``(batch_axes, head_axes)`` of the inputs.
        kernel_seq_spec: Optional sequence-axis partition spec entry when ``sp > 1``.
        sequence_axis_name: Optional mesh axis name forwarded to ``ejkernel.modules.kda_chunk``
            for sequence-parallel execution.
        continue_initial_state: Cached-continuation segment semantics.
        precision: ``"highest"`` or ``"default"`` for the non-inverse dots.
        cfg: Optional ejkernel :class:`KdaChunkConfig` (``block_h``, ``backward``, ``bwd_reduce``, ``pairwise``).
        decay_lower_bound: Promise that every log-decay ``decay >= decay_lower_bound`` (a safe-gate bound). It lets
            the kernel factor the pairwise decay into MXU matmuls instead of a ``[cs, cs, K]`` VPU tensor
            (``cfg.pairwise="dense"`` opts out); ``None`` keeps the dense form.
        fallback_to_scan: Run :func:`_chunk_kda_per_channel_fwd` where the Pallas kernel cannot run (set for the
            automatic ``kda_chunk_impl``).

    Returns:
        tuple: ``(outputs, final_state)`` float32.
    """
    seq_len = query.shape[2]
    seg = None
    if segment_ids is not None:
        seg = normalize_packed_segment_ids(segment_ids, seq_len, pad_from_last=False).astype(jnp.int32)
    arrays = (query, key, value, beta, decay, initial_state, seg)
    present = tuple(i for i, a in enumerate(arrays) if a is not None)
    args = tuple(arrays[i] for i in present)

    def call(*local, platform=None):
        full = [None] * len(arrays)
        for i, a in zip(present, local, strict=True):
            full[i] = a
        return ejkernel_kda_chunk(
            *full,
            chunk_size=chunk_size,
            use_qk_l2norm=use_qk_l2norm,
            continue_initial_state=continue_initial_state,
            precision=precision,
            decay_lower_bound=decay_lower_bound,
            platform=platform,
            cfg=cfg,
            sequence_axis_name=None,
        )

    stage_mesh = resolve_stage_mesh(kernel_mesh, arr=query) if kernel_mesh is not None else None
    jax_mesh = getattr(stage_mesh, "jax_mesh", stage_mesh)

    def scan():
        return _chunk_kda_per_channel_fwd(
            query=query,
            key=key,
            value=value,
            beta=beta,
            decay=decay,
            chunk_size=chunk_size,
            initial_state=initial_state,
            use_qk_l2norm=use_qk_l2norm,
            segment_ids=segment_ids,
            kernel_mesh=stage_mesh,
            kernel_lead_specs=kernel_lead_specs if kernel_seq_spec is None else None,
            continue_initial_state=continue_initial_state,
        )

    def fallback(reason):
        if fallback_to_scan:
            return scan()
        logger.warning_once(f"kda_chunk: {reason}; using the XLA implementation.")
        return call(*args, platform="xla")

    if kernel_seq_spec is not None and jax_mesh is not None and getattr(jax_mesh, "size", 1) > 1:
        ambient = jax.sharding.get_abstract_mesh()
        if not ambient.empty and ambient.manual_axes:
            return fallback(f"ambient manual axes {tuple(ambient.manual_axes)} prevent sequence-parallel shard_map")
        if kernel_lead_specs is None:
            return fallback("sequence-parallel kda_chunk requires kernel_lead_specs")
        b_axes, h_axes = kernel_lead_specs
        sp_size = mesh_axis_size(jax_mesh, kernel_seq_spec)
        h_size = mesh_axis_size(jax_mesh, h_axes)
        sp_matches_seq = sequence_axis_name is not None and (
            kernel_seq_spec == sequence_axis_name
            or (
                isinstance(kernel_seq_spec, tuple)
                and len(kernel_seq_spec) == 1
                and kernel_seq_spec[0] == sequence_axis_name
            )
        )
        if not sp_matches_seq or int(query.shape[1]) % (h_size * sp_size) != 0:
            return fallback(
                f"kda_chunk Ulysses SP requires local heads ({int(query.shape[1]) // max(h_size, 1)}) "
                f"divisible by {sequence_axis_name!r} size ({sp_size})"
            )
        bhld = PartitionSpec(b_axes, h_axes, kernel_seq_spec, None)
        beta_spec = PartitionSpec(b_axes, h_axes, kernel_seq_spec)
        state_spec = PartitionSpec(b_axes, h_axes, None, None)
        seg_spec = PartitionSpec(b_axes, kernel_seq_spec)
        in_specs = (
            bhld,
            bhld,
            bhld,
            beta_spec,
            bhld,
            state_spec if initial_state is not None else None,
            seg_spec if seg is not None else None,
        )
        for arg, spec in zip(arrays, in_specs, strict=True):
            if arg is None or spec is None:
                continue
            for dim, axes in zip(arg.shape, spec, strict=False):
                size = mesh_axis_size(jax_mesh, axes)
                if int(dim) % size:
                    return fallback(f"dimension {int(dim)} is not divisible by mesh axes {axes} (size {size})")
        force_xla = check_bool_flag("FORCE_NATIVE_RUNTIME", False)
        if (force_xla or jax.default_backend() != "tpu") and fallback_to_scan:
            return scan()
        return ejkernel_kda_chunk(
            *arrays,
            chunk_size=chunk_size,
            use_qk_l2norm=use_qk_l2norm,
            continue_initial_state=continue_initial_state,
            precision=precision,
            decay_lower_bound=decay_lower_bound,
            platform="xla" if (force_xla or jax.default_backend() != "tpu") else None,
            cfg=cfg,
            mesh=jax_mesh,
            in_specs=in_specs,
            out_specs=(bhld, state_spec),
            sequence_axis_name=sequence_axis_name,
        )

    if check_bool_flag("FORCE_NATIVE_RUNTIME", False) or jax.default_backend() != "tpu":
        return scan() if fallback_to_scan else call(*args, platform="xla")

    def specs():
        if kernel_lead_specs is None:
            return None
        b_axes, h_axes = kernel_lead_specs
        bhld = PartitionSpec(b_axes, h_axes, None, None)
        full = (bhld, bhld, bhld, PartitionSpec(b_axes, h_axes, None), bhld, bhld, PartitionSpec(b_axes, None))
        return tuple(full[i] for i in present), (bhld, bhld)

    return run_mosaic_kernel(call, fallback, args, mesh=stage_mesh, specs=specs)


def _chunked_scan_per_channel_rows(
    query: Float[Array, "rows heads seq_len head_dim"],
    key: Float[Array, "rows heads seq_len head_dim"],
    value: Float[Array, "rows heads seq_len d_state"],
    beta: Float[Array, "rows heads seq_len"],
    decay: Float[Array, "rows heads seq_len head_dim"],
    initial_state: Float[Array, "rows heads head_dim d_state"] | None,
    token_valid: Float[Array, "rows seq_len"],
    chunk_size: int = 64,
    use_qk_l2norm: bool = True,
    segment_ids: Array | None = None,
    kernel_mesh=None,
    kernel_lead_specs: tuple | None = None,
    continue_initial_state: bool = False,
) -> tuple[Float[Array, "rows heads seq_len d_state"], Float[Array, "rows heads head_dim d_state"]]:
    """Chunked per-channel KDA over independent rows (training and non-packed prefill).

    ``kernel_mesh`` / ``kernel_lead_specs`` (the batch and head mesh axes of the inputs) let
    the TPU Pallas chunk-local kernel run under ``shard_map``; see :func:`_kda_chunk_local`.

    Three phases, all float32:

    1. ``lax.map`` over chunks builds the chunk-local ``attn`` / ``attn_qk`` matrices; the
       ``(cs, cs, K)`` per-channel decay tensor exists for one chunk at a time.
    2. ``(I - attn)^-1`` is solved for **every chunk in one batched** ``triangular_solve``.
       This replaces a ``chunk_size``-step serial forward substitution inside every chunk
       step (TPU, B=2 H=16 L=8192 K=V=128: fwd+bwd 395 -> 59 ms, temp 44 -> 37 GB).
    3. ``lax.scan`` over chunks carries only the recurrent state.

    ``token_valid`` masks positions that contribute nothing (their ``q``/``k``/``v``/``g``/
    ``beta`` are zeroed). With ``segment_ids`` (packed training), the state resets whenever
    the segment id changes and positions with a negative id are padding, exactly like
    :func:`_recurrent_kda_per_channel_fwd`'s segment mode (``initial_state`` is then
    reset for the first run unless ``continue_initial_state=True``). Continuation preserves
    memory across padding and into the first valid segment, while later live segment
    changes reset it. Boundaries may fall anywhere inside a chunk: pairs across runs are
    masked out of the intra-chunk matrices, the incoming state only reaches the chunk's
    first run, and the outgoing state only collects the chunk's last run.

    Args:
        query: ``(rows, heads, seq_len, head_dim)`` window queries.
        key: ``(rows, heads, seq_len, head_dim)``.
        value: ``(rows, heads, seq_len, d_state)``.
        beta: ``(rows, heads, seq_len)`` gating.
        decay: ``(rows, heads, seq_len, head_dim)`` per-channel log-decay.
        initial_state: ``(rows, heads, head_dim, d_state)`` starting state.
        token_valid: ``(rows, seq_len)`` validity mask (1.0/0.0 or bool).
        chunk_size: Chunk granularity (must divide nothing in particular;
            the tail chunk is zero-padded).
        use_qk_l2norm: Whether to L2-normalize Q and K first.
        segment_ids: Optional packed-sequence ids ``(rows, seq_len)``; negative ids are
            padding. See above.
        kernel_mesh: Optional mesh for the chunk-local kernel.
        kernel_lead_specs: Optional row/head mesh axes for the chunk-local kernel.
        continue_initial_state: Continue incoming memory through the first valid
            segment and padding; False preserves packed-training resets.

    Returns:
        tuple: ``(outputs, final_state)`` — outputs
        ``(rows, heads, seq_len, d_state)`` float32 and final state
        ``(rows, heads, head_dim, d_state)`` float32.
    """
    R, H, L, K_dim = query.shape
    V_dim = value.shape[-1]
    cs = chunk_size

    if use_qk_l2norm:
        query = l2norm(query, axis=-1, eps=1e-6)
        key = l2norm(key, axis=-1, eps=1e-6)

    tok_valid = jnp.asarray(token_valid) > 0  # (R, L)
    run = None
    if segment_ids is not None:
        seg = normalize_packed_segment_ids(segment_ids, L, pad_from_last=False).astype(jnp.int32)
        tok_valid = tok_valid & (seg >= 0)
        # Run ids (>= 1): a new run starts whenever the segment id changes, padding included,
        # which is exactly when the recurrent reference resets its state.
        if continue_initial_state:
            # Padding is inert: compare each live token to the preceding live segment,
            # not to a padding sentinel, and let the first live run inherit memory.
            indices = jnp.broadcast_to(jnp.arange(L), (R, L))
            last_valid = lax.associative_scan(jnp.maximum, jnp.where(tok_valid, indices, -1), axis=1)
            previous = jnp.concatenate([jnp.full((R, 1), -1), last_valid[:, :-1]], axis=1)
            previous_segment = jnp.take_along_axis(seg, jnp.maximum(previous, 0), axis=1)
            change = tok_valid & (previous >= 0) & (seg != previous_segment)
            run = 1 + jnp.cumsum(change.astype(jnp.int32), axis=1)
        else:
            change = jnp.concatenate([jnp.ones((R, 1), dtype=bool), seg[:, 1:] != seg[:, :-1]], axis=1)
            run = jnp.cumsum(change.astype(jnp.int32), axis=1)
    valid4 = tok_valid[:, None, :, None]
    query = jnp.where(valid4, query.astype(jnp.float32), 0.0)
    key = jnp.where(valid4, key.astype(jnp.float32), 0.0)
    value = jnp.where(valid4, value.astype(jnp.float32), 0.0)
    decay = jnp.where(valid4, decay.astype(jnp.float32), 0.0)
    beta = jnp.where(tok_valid[:, None, :], beta.astype(jnp.float32), 0.0)

    pad_size = (cs - L % cs) % cs
    if pad_size > 0:
        p4 = ((0, 0), (0, 0), (0, pad_size), (0, 0))
        query, key, value, decay = (jnp.pad(x, p4) for x in (query, key, value, decay))
        beta = jnp.pad(beta, ((0, 0), (0, 0), (0, pad_size)))
        if run is not None:
            # Chunk padding continues the last run (its inputs are zero, so it is inert).
            run = jnp.pad(run, ((0, 0), (0, pad_size)), mode="edge")
    num_chunks = (L + pad_size) // cs
    query = query * (1.0 / (K_dim**0.5))

    def chunks(x):  # (R, H, T, D) -> (C, R, H, cs, D)
        return x.reshape(R, H, num_chunks, cs, x.shape[-1]).transpose(2, 0, 1, 3, 4)

    q_c, k_c, v_c, g_c = chunks(query), chunks(key), chunks(value), chunks(decay)
    b_c = beta.reshape(R, H, num_chunks, cs).transpose(2, 0, 1, 3)  # (C, R, H, cs)
    run_c = None if run is None else run.reshape(R, num_chunks, cs).transpose(1, 0, 2)  # (C, R, cs)

    g_cumsum = jnp.cumsum(g_c, axis=-2)  # (C, R, H, cs, K)
    k_beta = k_c * b_c[..., None]
    v_beta = v_c * b_c[..., None]

    eye = jnp.eye(cs, dtype=jnp.float32)

    # Chunk-local per-channel matrices via ejkernel ``kda_chunk_local``: Pallas on TPU
    # (sub-block rescaled MXU tiles, closed-form backward), rematerialized XLA elsewhere.
    attn, attn_qk = _kda_chunk_local(
        k_beta, k_c, q_c, g_cumsum, mesh=kernel_mesh, lead_specs=kernel_lead_specs
    )  # (C, R, H, cs, cs)
    if run_c is not None:  # segment mode: no pairs across runs
        same = (run_c[:, :, :, None] == run_c[:, :, None, :])[:, :, None]  # (C, R, 1, cs, cs)
        attn = jnp.where(same, attn, 0.0)
        attn_qk = jnp.where(same, attn_qk, 0.0)
    # (I - attn)^-1 for every chunk in one call (TPU solve latency is ~fixed per call).
    lower = eye - attn
    attn_resolved = lax.linalg.triangular_solve(
        lower, jnp.broadcast_to(eye, lower.shape), left_side=True, lower=True, unit_diagonal=True
    )
    value_local = jnp.einsum("crhij,crhjv->crhiv", attn_resolved, v_beta, precision=_MATMUL_PRECISION)
    k_cumdecay = jnp.einsum("crhij,crhjk->crhik", attn_resolved, k_beta * jnp.exp(g_cumsum), precision=_MATMUL_PRECISION)
    q_scaled = q_c * jnp.exp(g_cumsum)
    g_end = g_cumsum[:, :, :, -1, :]  # (C, R, H, K)
    k_scaled = k_c * jnp.exp(g_end[:, :, :, None, :] - g_cumsum)
    decay_end = jnp.exp(g_end)

    if run_c is not None:
        run_last = run_c[:, :, -1]  # (C, R)
        # Packed training starts from a reset; cached continuation inherits the first run.
        first_run = run_c[:1, :, 0] if continue_initial_state else jnp.full((1, R), -2, dtype=run_c.dtype)
        run_prev = jnp.concatenate([first_run, run_last[:-1]], axis=0)
        continues = (run_c == run_prev[:, :, None]).astype(jnp.float32)[:, :, None, :, None]
        in_last = (run_c == run_last[:, :, None]).astype(jnp.float32)[:, :, None, :, None]
        keep = (run_last == run_prev).astype(jnp.float32)[:, :, None, None]
        k_cumdecay = k_cumdecay * continues  # incoming state reaches only the first run
        q_scaled = q_scaled * continues
        k_scaled = k_scaled * in_last  # outgoing state collects only the last run
        decay_end = decay_end * keep  # carried state survives only a run spanning the chunk

    if initial_state is None:
        state0 = jnp.zeros((R, H, K_dim, V_dim), dtype=jnp.float32)
    else:
        state0 = initial_state.astype(jnp.float32)

    def state_step(state, x):
        kcd, vl, qs, aqk, ks, de = x
        v_new = vl - jnp.einsum("rhik,rhkv->rhiv", kcd, state, precision=_MATMUL_PRECISION)
        out = jnp.einsum("rhik,rhkv->rhiv", qs, state, precision=_MATMUL_PRECISION) + jnp.einsum(
            "rhij,rhjv->rhiv", aqk, v_new, precision=_MATMUL_PRECISION
        )
        state = state * de[..., None] + jnp.einsum("rhik,rhiv->rhkv", ks, v_new, precision=_MATMUL_PRECISION)
        return state, out

    final_state, core_attn_out = lax.scan(
        state_step, state0, (k_cumdecay, value_local, q_scaled, attn_qk, k_scaled, decay_end)
    )
    core_attn_out = core_attn_out.transpose(1, 2, 0, 3, 4)  # (R, H, C, cs, V)
    core_attn_out = core_attn_out.reshape(R, H, -1, V_dim)[:, :, :L, :]
    return core_attn_out, final_state


def _single_step_kda_per_channel_fwd_bthd(
    query: Float[Array, "batch 1 num_heads head_dim"],
    key: Float[Array, "batch 1 num_heads head_dim"],
    value: Float[Array, "batch 1 num_heads d_state"],
    beta: Float[Array, "batch 1 num_heads"],
    decay: Float[Array, "batch 1 num_heads head_dim"] | None,
    recurrent_state: Float[Array, "batch num_heads head_dim d_state"],
    use_qk_l2norm: bool = True,
) -> tuple[
    Float[Array, "batch 1 num_heads d_state"],
    Float[Array, "batch num_heads head_dim d_state"],
]:
    """One-step per-channel-decay KDA recurrence (decode path, BTHD).

    GLM-5-Next variant of :func:`_single_step_kda_core` for decode: identical
    gated delta update, except the decay scales the recurrent state per
    channel — ``state *= exp(g)[..., :, None]`` with ``g`` of shape
    ``(batch, num_heads, head_dim)``.

    Args:
        query: ``(batch, 1, num_heads, head_dim)``.
        key: ``(batch, 1, num_heads, head_dim)``.
        value: ``(batch, 1, num_heads, d_state)``.
        beta: ``(batch, 1, num_heads)`` gating coefficient.
        decay: Optional ``(batch, 1, num_heads, head_dim)`` per-channel
            log-decay; ``None`` skips the multiplicative decay.
        recurrent_state: ``(batch, num_heads, head_dim, d_state)``.
        use_qk_l2norm: Whether to L2-normalize Q and K first.

    Returns:
        tuple: ``(output, new_state)`` — output
        ``(batch, 1, num_heads, d_state)`` cast to the input dtype and
        ``new_state`` retained in float32.
    """
    if use_qk_l2norm:
        query = l2norm(query, axis=-1, eps=1e-6)
        key = l2norm(key, axis=-1, eps=1e-6)

    input_dtype = query.dtype
    query = query.astype(jnp.float32)
    key = key.astype(jnp.float32)
    value = value.astype(jnp.float32)
    beta = beta.astype(jnp.float32)
    recurrent_state = recurrent_state.astype(jnp.float32)

    head_dim = query.shape[-1]
    scale = 1.0 / (head_dim**0.5)
    query = query * scale

    if decay is not None:
        decay = decay.astype(jnp.float32)
        recurrent_state = recurrent_state * jnp.exp(decay)[:, 0, :, :, None]  # per-channel

    kv_mem = jnp.sum(recurrent_state * key[:, 0, :, :, None], axis=-2)
    delta = (value[:, 0, :, :] - kv_mem) * beta[:, 0, :, None]
    new_state = recurrent_state + key[:, 0, :, :, None] * delta[:, :, None, :]
    output = jnp.sum(new_state * query[:, 0, :, :, None], axis=-2)
    return output.astype(input_dtype)[:, None, :, :], new_state


@OperationRegistry.register
class KernelDeltaAttnOp(OperationImpl):
    """Kernel Delta Attention (KDA) operation for Kimi Linear.

    Implements the KDA mechanism for efficient linear attention:
    - Training mode: Uses chunked algorithm for O(N) complexity
    - Inference mode: Uses recurrent update for single-token generation

    The KDA updates state as:
        h_t = decay * h_{t-1} + beta_t * (v_t - k_t @ h_{t-1}) * k_t
        o_t = h_t @ q_t

    Where:
    - beta_t is a learned gating signal (sigmoid)
    - decay = -exp(A_log) * softplus(gate + dt_bias)

    Two decay layouts are supported: the Kimi-Linear **per-head** decay of
    shape ``(batch, seq_len, num_heads)`` (default), and the GLM-5-Next
    **per-channel** decay of shape ``(batch, seq_len, num_heads, head_dim)``
    — detected from ``decay.ndim == 4`` (or forced with
    ``per_channel_decay=True``) and dispatched to dedicated recurrent /
    chunked / single-step kernels that scale the recurrent state per channel.

    Registered under the names "kda" and "kernel_delta_attention".

    Example:
        >>> from easydel.operations import OperationMetadata, OperationRegistry
        >>> metadata = OperationMetadata(runtime_dtype=jnp.float16)
        >>> kda_op = OperationRegistry.create("kda", metadata)
        >>> output = kda_op(
        ...     query=query,
        ...     key=key,
        ...     value=value,
        ...     beta=beta,
        ...     decay=decay,
        ...     chunk_size=64,
        ... )
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Returns the registered name of this operation.

        Returns:
            Tuple of names: ("kda", "kernel_delta_attention")
        """
        return ("kda", "kernel_delta_attention")

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Returns requirements for KernelDeltaAttnOp (KDA).

        KDA is a recurrent/linear attention mechanism similar to GDR that requires:
        - Basic metadata plus state management fields
        - Recurrent or Hybrid cache types for state persistence
        - Uses KDACacheView for state management
        """
        return (
            RequirementsBuilder("kernel_delta_attention")
            .require_metadata(
                MetadataField.SEQ_LENS
                | MetadataField.POSITIONS
                | MetadataField.HAS_INITIAL_STATE
                | MetadataField.STATE_INDICES
            )
            .optional_metadata(MetadataField.LOGITS_INDICES)
            .support_cache(CacheType.RECURRENT | CacheType.HYBRID)
            .use_cache_view(KDACacheView)
            .build()
        )

    @jax.named_scope("easydel-kda-native")
    def forward_native(
        self,
        query: Float[Array, "batch seq_len num_heads head_dim"],
        key: Float[Array, "batch seq_len num_heads head_dim"],
        value: Float[Array, "batch seq_len num_heads d_state"],
        beta: Float[Array, "batch seq_len num_heads"],
        decay: Float[Array, "batch seq_len num_heads"] | Float[Array, "batch seq_len num_heads head_dim"] | None = None,
        q_conv_state: Float[Array, "batch key_dim d_conv"] | None = None,
        k_conv_state: Float[Array, "batch key_dim d_conv"] | None = None,
        v_conv_state: Float[Array, "batch value_dim d_conv"] | None = None,
        recurrent_state: Float[Array, "batch num_heads head_dim d_state"] | None = None,
        segment_ids: Array | None = None,
        chunk_size: int = 64,
        per_channel_decay: bool = False,
        continue_initial_state: bool = False,
        chunk_impl: str = "scan",
        chunk_precision: str = "highest",
        decay_lower_bound: float | None = None,
        fallback_to_scan: bool = False,
        **kwargs,
    ) -> KDAOutput:
        """Forward pass for KDA attention.

        Automatically selects between chunked (training) and recurrent (inference)
        modes based on sequence length.

        Args:
            query: Query tensor [batch, seq_len, num_heads, head_dim]
            key: Key tensor [batch, seq_len, num_heads, head_dim]
            value: Value tensor [batch, seq_len, num_heads, d_state]
            beta: Gating tensor [batch, seq_len, num_heads]
            decay: Optional decay factors — per-head
                [batch, seq_len, num_heads] (Kimi Linear) or per-channel
                [batch, seq_len, num_heads, head_dim] (GLM-5-Next).
            q_conv_state: Optional Q convolution state (passed through, not used here)
            k_conv_state: Optional K convolution state (passed through, not used here)
            v_conv_state: Optional V convolution state (passed through, not used here)
            recurrent_state: Optional recurrent state for inference
            chunk_size: Chunk size for training mode (default: 64)
            per_channel_decay: Force the per-channel-decay kernels; inferred
                automatically when ``decay.ndim == 4``.
            continue_initial_state: For cached multi-token segmented continuation,
                preserve incoming state into the first valid segment and over padding.
                Real within-chunk segment changes still reset memory. False keeps
                the packed-training reset behavior.
            chunk_impl: Per-channel chunked (multi-token) implementation, one of
                :data:`KDA_CHUNK_IMPLS`: ``"scan"`` (default, the XLA chunk scan) or
                ``"kda_chunk"`` (fused ejkernel kernel: Pallas TPU forward + backward,
                its ``block_h`` / ``backward`` / ``bwd_reduce`` taken from the
                ``"kda_chunk"`` entry of ``OperationMetadata.operation_configs``).
            chunk_precision: Precision of the non-inverse dots on the ``"kda_chunk"``
                path: ``"highest"`` (default) or ``"default"`` (bf16 MXU passes).
            decay_lower_bound: Promise that every per-channel log-decay is
                ``>= decay_lower_bound`` (a safe-gate bound). On the ``"kda_chunk"`` path it
                lets the kernel factor the pairwise decay into MXU matmuls (see ejkernel
                ``KdaChunkConfig.pairwise``); ``None`` keeps the dense form. Other paths
                ignore it (they are exact for any decay).
            fallback_to_scan: On the ``"kda_chunk"`` path, run the ``"scan"`` implementation where the Pallas
                kernel cannot run (another backend, or a mesh layout it cannot be partitioned over) instead of
                ejkernel's XLA ``kda_chunk``, and without a warning. Set for the automatic ``kda_chunk_impl``.
            **kwargs: Additional ignored arguments

        Returns:
            KDAOutput containing attention outputs and updated states
        """
        if chunk_impl not in KDA_CHUNK_IMPLS:
            raise ValueError(f"chunk_impl must be one of {KDA_CHUNK_IMPLS}, got {chunk_impl!r}")
        if chunk_precision not in KDA_CHUNK_PRECISIONS:
            raise ValueError(f"chunk_precision must be one of {KDA_CHUNK_PRECISIONS}, got {chunk_precision!r}")
        per_channel = per_channel_decay or (decay is not None and decay.ndim == 4)
        if per_channel and decay is None:
            # The per-channel kernels have no zero-decay fallback (zero decay
            # would mean "no memory decay", a different operation). The
            # per-head family zero-fills None; keep that contract there.
            raise ValueError(
                "per_channel_decay=True requires explicit `decay` [batch, seq_len, num_heads, head_dim]; got None."
            )
        seq_len = query.shape[1]
        shardings = None
        mesh = self.metadata.mesh

        if mesh is not None:
            with mesh:
                mode = self.get_mode(query=query, BTHD=True)
                shardings = self.metadata.get_shardings(mode, layout="bthd")
                # The constraints below sanitize abstract policy axes against the
                # actual mesh and tensor shape. Use that same effective query
                # layout for the chunk-local shard_map, not the raw policy spec.
                query_spec = sanitize_partition_spec_for_mesh_and_shape(shardings.query, mesh=mesh, shape=query.shape)
                query = with_sharding_constraint(arr=query, sharding=query_spec, mesh=mesh)
                key = with_sharding_constraint(arr=key, sharding=shardings.key, mesh=mesh)
                value = with_sharding_constraint(arr=value, sharding=shardings.value, mesh=mesh)
                if segment_ids is not None and segment_ids.ndim == 2 and len(tuple(query_spec)) > 0:
                    # Match the query's batch and sequence sharding so the chunk loop never all-gathers ids.
                    seg_seq_axis = query_spec[1] if len(tuple(query_spec)) > 1 else None
                    seg_spec = sanitize_partition_spec_for_mesh_and_shape(
                        PartitionSpec(query_spec[0], seg_seq_axis),
                        mesh=mesh,
                        shape=segment_ids.shape,
                    )
                    segment_ids = with_sharding_constraint(arr=segment_ids, sharding=seg_spec, mesh=mesh)

        runtime_dtype = self.metadata.runtime_dtype
        query = query.astype(runtime_dtype)
        key = key.astype(runtime_dtype)
        value = value.astype(runtime_dtype)

        beta = beta.astype(runtime_dtype)
        if decay is not None:
            # Keep the log-decay in fp32 (HF passes it un-cast): g in [-5, 0)
            # at bf16 precision biases exp(g_cumsum) by up to ~0.02 absolute
            # per chunk, compounding over long recurrences. The per-channel
            # kernels upcast to f32 internally regardless.
            decay = decay.astype(jnp.float32)

        is_inference = seq_len == 1

        if is_inference and recurrent_state is not None:
            if per_channel:
                outputs, new_recurrent_state = _single_step_kda_per_channel_fwd_bthd(
                    query=query,
                    key=key,
                    value=value,
                    beta=beta,
                    decay=decay,
                    recurrent_state=recurrent_state,
                    use_qk_l2norm=True,
                )
            else:
                outputs, new_recurrent_state = _single_step_kda_fwd_bthd(
                    query=query,
                    key=key,
                    value=value,
                    beta=beta,
                    decay=decay,
                    recurrent_state=recurrent_state,
                    use_qk_l2norm=True,
                )
            if segment_ids is not None:
                # A padding token (negative segment id) must neither advance the cached state nor
                # emit output; the single-step kernels above ignore segment ids entirely.
                valid = normalize_packed_segment_ids(segment_ids, 1, pad_from_last=False)[:, 0] >= 0
                new_recurrent_state = jnp.where(
                    valid.reshape((-1,) + (1,) * (new_recurrent_state.ndim - 1)),
                    new_recurrent_state,
                    recurrent_state.astype(new_recurrent_state.dtype),
                )
                outputs = jnp.where(valid.reshape((-1,) + (1,) * (outputs.ndim - 1)), outputs, 0).astype(outputs.dtype)
        else:
            query = query.transpose(0, 2, 1, 3)
            key = key.transpose(0, 2, 1, 3)
            value = value.transpose(0, 2, 1, 3)

            if beta.ndim == 3:
                beta = beta.transpose(0, 2, 1)

            if decay is not None and decay.ndim == 3:
                decay = decay.transpose(0, 2, 1)
            elif decay is not None and decay.ndim == 4:
                decay = decay.transpose(0, 2, 1, 3)

            if segment_ids is None or per_channel:
                # The per-channel chunked kernel handles packed segments (state resets at
                # boundaries) directly; only the per-head family falls back to the recurrence.
                chunk_fwd = _chunk_kda_per_channel_fwd if per_channel else _chunk_kda_fwd
                extra = {}
                if per_channel:
                    extra = {
                        "segment_ids": segment_ids,
                        "kernel_mesh": mesh,
                        "continue_initial_state": continue_initial_state,
                    }
                    if chunk_impl == "kda_chunk":
                        chunk_fwd = _chunk_kda_per_channel_fused
                        extra["precision"] = chunk_precision
                        extra["cfg"] = self.metadata.get_operation_config("kda_chunk")
                        extra["decay_lower_bound"] = decay_lower_bound
                        extra["fallback_to_scan"] = fallback_to_scan
                        extra["sequence_axis_name"] = self.metadata.sequence_axis_name
                    if shardings is not None and mesh is not None:

                        def _eff(axes):
                            # Axes spanning a single device (e.g. ``sp`` of size 1) are not sharded.
                            if axes is None:
                                return None
                            names = axes if isinstance(axes, tuple) else (axes,)
                            n = 1
                            for name in names:
                                n *= int(mesh.shape[name])
                            return None if n == 1 else axes

                        qs = tuple(_eff(a) for a in tuple(query_spec) + (None,) * (4 - len(tuple(query_spec))))
                        # BTHD spec -> (batch, head) axes; fused kda_chunk also supports sequence sharding.
                        if qs[1] is None and qs[3] is None:
                            extra["kernel_lead_specs"] = (qs[0], qs[2])
                        elif chunk_impl == "kda_chunk" and qs[3] is None:
                            extra["kernel_lead_specs"] = (qs[0], qs[2])
                            extra["kernel_seq_spec"] = qs[1]
                outputs, new_recurrent_state = chunk_fwd(
                    query=query,
                    key=key,
                    value=value,
                    beta=beta,
                    decay=decay,
                    chunk_size=chunk_size,
                    initial_state=recurrent_state,
                    use_qk_l2norm=True,
                    **extra,
                )
            else:
                recurrent_fwd = _recurrent_kda_per_channel_fwd if per_channel else _recurrent_kda_fwd
                outputs, new_recurrent_state = recurrent_fwd(
                    query=query,
                    key=key,
                    value=value,
                    beta=beta,
                    decay=decay,
                    initial_state=recurrent_state,
                    use_qk_l2norm=True,
                    segment_ids=segment_ids,
                    continue_initial_state=continue_initial_state,
                )

            outputs = outputs.transpose(0, 2, 1, 3)

        if mesh is not None and shardings is not None:
            with mesh:
                outputs = with_sharding_constraint(arr=outputs, sharding=shardings.output, mesh=mesh)

        return KDAOutput(
            attention_outputs=outputs,
            attention_weights=None,
            q_conv_state=q_conv_state,
            k_conv_state=k_conv_state,
            v_conv_state=v_conv_state,
            recurrent_state=new_recurrent_state,
        )

    def forward_tpu(self, *args, **kwargs) -> KDAOutput:
        """TPU forward pass. Delegates to forward_native."""
        return self.forward_native(*args, **kwargs)

    def forward_gpu(self, *args, **kwargs) -> KDAOutput:
        """GPU forward pass. Delegates to forward_native."""
        return self.forward_native(*args, **kwargs)

    def __call__(
        self,
        query: Float[Array, "batch seq_len num_heads head_dim"],
        key: Float[Array, "batch seq_len num_heads head_dim"],
        value: Float[Array, "batch seq_len num_heads d_state"],
        beta: Float[Array, "batch seq_len num_heads"],
        decay: Float[Array, "batch seq_len num_heads"] | Float[Array, "batch seq_len num_heads head_dim"] | None = None,
        q_conv_state: Float[Array, "batch key_dim d_conv"] | None = None,
        k_conv_state: Float[Array, "batch key_dim d_conv"] | None = None,
        v_conv_state: Float[Array, "batch value_dim d_conv"] | None = None,
        recurrent_state: Float[Array, "batch num_heads head_dim d_state"] | None = None,
        segment_ids: Array | None = None,
        chunk_size: int = 64,
        per_channel_decay: bool = False,
        continue_initial_state: bool = False,
        chunk_impl: str = "scan",
        chunk_precision: str = "highest",
        decay_lower_bound: float | None = None,
        fallback_to_scan: bool = False,
        **kwargs,
    ) -> KDAOutput:
        """Execute the KDA operation.

        Dispatches to appropriate backend via parent __call__.

        Args:
            query: Query tensor [batch, seq_len, num_heads, head_dim]
            key: Key tensor [batch, seq_len, num_heads, head_dim]
            value: Value tensor [batch, seq_len, num_heads, d_state]
            beta: Gating tensor [batch, seq_len, num_heads]
            decay: Optional decay factors — per-head
                [batch, seq_len, num_heads] or per-channel
                [batch, seq_len, num_heads, head_dim].
            q_conv_state: Optional Q convolution state
            k_conv_state: Optional K convolution state
            v_conv_state: Optional V convolution state
            recurrent_state: Optional recurrent state
            chunk_size: Chunk size for training mode
            per_channel_decay: Force the per-channel-decay kernels; inferred
                automatically when ``decay.ndim == 4``.
            continue_initial_state: For cached multi-token segmented continuation,
                preserve incoming state into the first valid segment and over padding.
                Real within-chunk segment changes still reset memory. False keeps
                the packed-training reset behavior.
            chunk_impl: ``"scan"`` (default) or ``"kda_chunk"``; see :meth:`forward_native`.
            chunk_precision: ``"highest"`` (default) or ``"default"``; see :meth:`forward_native`.
            decay_lower_bound: Promised log-decay lower bound or ``None``; see :meth:`forward_native`.
            fallback_to_scan: See :meth:`forward_native`.
            **kwargs: Additional arguments

        Returns:
            KDAOutput with attention outputs and updated states
        """
        return super().__call__(
            query=query,
            key=key,
            value=value,
            beta=beta,
            decay=decay,
            q_conv_state=q_conv_state,
            k_conv_state=k_conv_state,
            v_conv_state=v_conv_state,
            recurrent_state=recurrent_state,
            segment_ids=segment_ids,
            chunk_size=chunk_size,
            per_channel_decay=per_channel_decay,
            continue_initial_state=continue_initial_state,
            chunk_impl=chunk_impl,
            chunk_precision=chunk_precision,
            decay_lower_bound=decay_lower_bound,
            fallback_to_scan=fallback_to_scan,
            **kwargs,
        )
