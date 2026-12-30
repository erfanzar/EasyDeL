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

"""Kernel Delta Attention (KDA) linear attention operations for EasyDeL."""

import jax
import jax.numpy as jnp
from eformer.loggings import get_logger
from eformer.pytree import auto_pytree
from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
    kda_chunk_local as ejkernel_kda_chunk_local,  # noqa: F401
)
from ejkernel.modules.operations import KdaChunkConfig  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.modules.operations import kda_chunk as ejkernel_kda_chunk  # pyright: ignore[reportMissingTypeStubs]
from jax import lax
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import PartitionSpec
from jaxtyping import Array, Float
from spectrax import sanitize_partition_spec_for_mesh_and_shape, with_sharding_constraint

from easydel.caching import KDACacheView
from easydel.infra.etils import KDA_CHUNK_IMPLS, KDA_CHUNK_PRECISIONS
from easydel.infra.sequence_packing import normalize_packed_segment_ids
from easydel.infra.sharding import mesh_axis_size, resolve_stage_mesh
from easydel.utils.helpers import check_bool_flag

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationImpl, OperationRegistry, run_mosaic_kernel
from ..requirements import CacheType, MetadataField
from ..runtime import resolve_operation
from ._common import make_ejkernel_op

logger = get_logger(__name__)

_MATMUL_PRECISION = lax.Precision.HIGHEST


def l2norm(x, axis=-1, eps=1e-6):
    """Normalize ``x`` to unit L2 norm along ``axis`` using ``rsqrt``."""
    return x * lax.rsqrt(jnp.sum(x * x, axis=axis, keepdims=True) + eps)


def fused_kda_gate(
    gate: Float[Array, "..."],
    A_log: Float[Array, "num_heads"],  # noqa: F821
    dt_bias: Float[Array, "num_heads"],  # noqa: F821
):
    """Materialise per-head KDA log-decay ``-exp(A_log) * softplus(gate + dt_bias)`` in float32."""
    A = -jnp.exp(A_log.astype(jnp.float32))
    return A * jax.nn.softplus(gate.astype(jnp.float32) + dt_bias.astype(jnp.float32))


@auto_pytree
class KDAOutput(AttentionOutput):
    """Output container for KDA operation with convolution and recurrent states."""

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
    """Sequential per-head-decay KDA recurrence over a full sequence."""
    batch, num_heads, seq_len = beta.shape
    if decay is None:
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
    """Chunked per-head KDA forward pass for training / long-context decode."""
    B, H, L, K_dim = query.shape
    V_dim = value.shape[-1]

    if use_qk_l2norm:
        query = l2norm(query, axis=-1, eps=1e-6)
        key = l2norm(key, axis=-1, eps=1e-6)

    query, key, value, beta = (x.astype(jnp.float32) for x in (query, key, value, beta))
    decay = jnp.zeros((B, H, L), dtype=jnp.float32) if decay is None else decay.astype(jnp.float32)

    pad_size = (chunk_size - L % chunk_size) % chunk_size
    if pad_size > 0:
        p4 = ((0, 0), (0, 0), (0, pad_size), (0, 0))
        p3 = ((0, 0), (0, 0), (0, pad_size))
        query, key, value = (jnp.pad(x, p4) for x in (query, key, value))
        beta, decay = jnp.pad(beta, p3), jnp.pad(decay, p3)

    num_chunks = (L + pad_size) // chunk_size
    query = query * (1.0 / (K_dim**0.5))
    v_beta = value * beta[:, :, :, None]
    k_beta = key * beta[:, :, :, None]

    query = query.reshape(B, H, num_chunks, chunk_size, K_dim)
    key = key.reshape(B, H, num_chunks, chunk_size, K_dim)
    k_beta = k_beta.reshape(B, H, num_chunks, chunk_size, K_dim)
    v_beta = v_beta.reshape(B, H, num_chunks, chunk_size, V_dim)
    g = decay.reshape(B, H, num_chunks, chunk_size)

    mask_triu = jnp.triu(jnp.ones((chunk_size, chunk_size), dtype=bool), k=0)
    g_cumsum = jnp.cumsum(g, axis=-1)
    g_diff = jnp.tril(g_cumsum[:, :, :, :, None] - g_cumsum[:, :, :, None, :])
    decay_mask = jnp.tril(jnp.exp(g_diff))

    attn = -(jnp.einsum("bhcik,bhcjk->bhcij", k_beta, key, precision=_MATMUL_PRECISION) * decay_mask)
    attn = jnp.where(mask_triu, 0.0, attn)

    def resolve_intra_chunk_row(attn_chunk, i):
        row = attn_chunk[i, :]
        mask_lt_i = jnp.arange(chunk_size) < i
        contribution = jnp.sum(row[:, None] * attn_chunk * mask_lt_i[:, None] * mask_lt_i[None, :], axis=0)
        return attn_chunk.at[i].set(jnp.where(mask_lt_i, row + contribution, row)), None

    attn_resolved = jax.vmap(lambda m: lax.scan(resolve_intra_chunk_row, m, jnp.arange(chunk_size))[0])(
        attn.reshape(-1, chunk_size, chunk_size)
    )
    attn = attn_resolved.reshape(B, H, num_chunks, chunk_size, chunk_size) + jnp.eye(chunk_size, dtype=attn.dtype)
    value_local = jnp.einsum("bhcij,bhcjv->bhciv", attn, v_beta, precision=_MATMUL_PRECISION)
    k_cumdecay = jnp.einsum(
        "bhcij,bhcjk->bhcik", attn, k_beta * jnp.exp(g_cumsum)[:, :, :, :, None], precision=_MATMUL_PRECISION
    )

    state0 = (
        jnp.zeros((B, H, K_dim, V_dim), dtype=jnp.float32)
        if initial_state is None
        else initial_state.astype(jnp.float32)
    )
    mask_triu_inner = jnp.triu(jnp.ones((chunk_size, chunk_size), dtype=bool), k=1)
    xs = (
        query.transpose(2, 0, 1, 3, 4),
        key.transpose(2, 0, 1, 3, 4),
        value_local.transpose(2, 0, 1, 3, 4),
        k_cumdecay.transpose(2, 0, 1, 3, 4),
        g_cumsum.transpose(2, 0, 1, 3),
        decay_mask.transpose(2, 0, 1, 3, 4),
    )

    def chunk_step(state, inputs):
        q_i, k_i, v_i, k_cumdecay_i, g_cumsum_i, decay_mask_i = inputs
        attn_qk = jnp.where(
            mask_triu_inner, 0.0, jnp.einsum("bhik,bhjk->bhij", q_i, k_i, precision=_MATMUL_PRECISION) * decay_mask_i
        )
        v_new = v_i - jnp.einsum("bhik,bhkv->bhiv", k_cumdecay_i, state, precision=_MATMUL_PRECISION)
        attn_inter = jnp.einsum(
            "bhik,bhkv->bhiv", q_i * jnp.exp(g_cumsum_i)[:, :, :, None], state, precision=_MATMUL_PRECISION
        )
        core_out = attn_inter + jnp.einsum("bhij,bhjv->bhiv", attn_qk, v_new, precision=_MATMUL_PRECISION)
        g_end = g_cumsum_i[:, :, -1]
        k_scaled = k_i * jnp.exp(g_end[:, :, None] - g_cumsum_i)[:, :, :, None]
        new_state = state * jnp.exp(g_end)[:, :, None, None] + jnp.einsum(
            "bhik,bhiv->bhkv", k_scaled, v_new, precision=_MATMUL_PRECISION
        )
        return new_state, core_out

    final_state, core_attn_out = lax.scan(chunk_step, state0, xs)
    return core_attn_out.transpose(1, 2, 0, 3, 4).reshape(B, H, -1, V_dim)[:, :, :L, :], final_state


def _single_step_kda_core(
    query: Float[Array, "batch num_heads head_dim"],
    key: Float[Array, "batch num_heads head_dim"],
    value: Float[Array, "batch num_heads d_state"],
    beta: Float[Array, "batch num_heads"],
    decay: Float[Array, "batch num_heads"] | Float[Array, "batch num_heads head_dim"] | None,
    recurrent_state: Float[Array, "batch num_heads head_dim d_state"],
    use_qk_l2norm: bool = True,
) -> tuple[
    Float[Array, "batch num_heads d_state"],
    Float[Array, "batch num_heads head_dim d_state"],
]:
    """Shared single-step KDA recurrence over squeezed decode tensors (per-head or per-channel decay)."""
    if use_qk_l2norm:
        query = l2norm(query, axis=-1, eps=1e-6)
        key = l2norm(key, axis=-1, eps=1e-6)

    input_dtype = query.dtype
    query, key, value, beta, recurrent_state = (
        x.astype(jnp.float32) for x in (query, key, value, beta, recurrent_state)
    )
    query = query * (1.0 / (query.shape[-1] ** 0.5))

    if decay is not None:
        decay = decay.astype(jnp.float32)
        exp_decay = jnp.exp(decay)[..., None] if decay.ndim == 3 else jnp.exp(decay)[:, :, None, None]
        recurrent_state = recurrent_state * exp_decay

    kv_mem = jnp.sum(recurrent_state * key[:, :, :, None], axis=-2)
    delta = (value - kv_mem) * beta[:, :, None]
    new_state = recurrent_state + key[:, :, :, None] * delta[:, :, None, :]
    output = jnp.sum(new_state * query[:, :, :, None], axis=-2)
    return output.astype(input_dtype), new_state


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
    """One-step per-head KDA recurrence for BTHD decode inputs."""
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
    """One-step per-channel-decay KDA recurrence for BTHD decode inputs."""
    output, new_state = _single_step_kda_core(
        query=query[:, 0, :, :],
        key=key[:, 0, :, :],
        value=value[:, 0, :, :],
        beta=beta[:, 0, :],
        decay=None if decay is None else decay[:, 0, :, :],
        recurrent_state=recurrent_state,
        use_qk_l2norm=use_qk_l2norm,
    )
    return output[:, None, :, :], new_state


def fused_kda_gate_per_channel(
    gate: Float[Array, "batch seq qkv_dim"],
    A_log: Float[Array, "num_heads"],  # noqa: F821
    dt_bias: Float[Array, "qkv_dim"],  # noqa: F821
    *,
    lower_bound: float | None,
    output_layout: str = "bshd",
) -> Float[Array, "batch seq num_heads head_dim"] | Float[Array, "batch num_heads seq head_dim"]:
    """Materialise per-channel KDA log-decay (GLM-5-Next safe gate or Kimi Linear softplus gate).

    When ``output_layout="bhsd"``, transposes the compact ``gate`` projection to
    ``[batch, num_heads, seq, head_dim]`` in its native dtype (e.g. ``bfloat16``)
    before upcasting to ``float32`` and evaluating the gate, halving forward and
    backward transpose traffic compared to transposing the ``float32`` log-decay.
    """
    qkv_dim = dt_bias.shape[-1]
    num_heads = A_log.shape[-1]
    head_dim = qkv_dim // num_heads
    if output_layout == "bhsd":
        gate_4d = gate.reshape(gate.shape[0], gate.shape[1], num_heads, head_dim).transpose(0, 2, 1, 3)
        gate_f32 = gate_4d.astype(jnp.float32) + dt_bias.astype(jnp.float32).reshape(1, num_heads, 1, head_dim)
        decay_rate = jnp.exp(A_log.astype(jnp.float32)).reshape(1, num_heads, 1, 1)
    elif output_layout == "bshd":
        gate_f32 = gate.astype(jnp.float32) + dt_bias.astype(jnp.float32).reshape(1, 1, qkv_dim)
        gate_f32 = gate_f32.reshape(gate.shape[0], gate.shape[1], num_heads, head_dim)
        decay_rate = jnp.exp(A_log.astype(jnp.float32)).reshape(1, 1, num_heads, 1)
    else:
        raise ValueError(f"output_layout must be 'bshd' or 'bhsd', got {output_layout!r}")
    if lower_bound is not None:
        return jnp.asarray(lower_bound, jnp.float32) * jax.nn.sigmoid(decay_rate * gate_f32)
    return -decay_rate * jax.nn.softplus(gate_f32)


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
    """Sequential per-channel-decay KDA recurrence (reference path)."""
    B, H, L, K_dim = query.shape
    V_dim = value.shape[-1]

    if use_qk_l2norm:
        query = l2norm(query, axis=-1, eps=1e-6)
        key = l2norm(key, axis=-1, eps=1e-6)
    query = query * (1.0 / (K_dim**0.5))

    state0 = (
        jnp.zeros((B, H, K_dim, V_dim), dtype=jnp.float32)
        if initial_state is None
        else initial_state.astype(jnp.float32)
    )
    q_seq, k_seq, v_seq, g_seq = (x.astype(jnp.float32).transpose(2, 0, 1, 3) for x in (query, key, value, decay))
    b_seq = beta.astype(jnp.float32).transpose(2, 0, 1)
    if segment_ids is not None:
        seg_seq = normalize_packed_segment_ids(segment_ids, L, pad_from_last=False).swapaxes(0, 1)
        initial_segment = jnp.full((B,), -1, dtype=seg_seq.dtype)

    def step_fn(carry, inputs):
        if segment_ids is None:
            state = carry
            q_t, k_t, v_t, g_t, beta_t = inputs
            valid = next_segment = None
        else:
            state, prev_segment = carry
            q_t, k_t, v_t, g_t, beta_t, segment_t = inputs
            valid = segment_t >= 0
            old_state = state
            new_segment = valid & (segment_t != prev_segment)
            if continue_initial_state:
                new_segment = new_segment & (prev_segment >= 0)
            state = jnp.where(new_segment[:, None, None, None], jnp.zeros_like(state), state)
            next_segment = jnp.where(valid, segment_t, prev_segment if continue_initial_state else -1)
        state = state * jnp.exp(g_t)[:, :, :, None]
        kv_mem = jnp.sum(state * k_t[:, :, :, None], axis=-2)
        delta = (v_t - kv_mem) * beta_t[:, :, None]
        state = state + k_t[:, :, :, None] * delta[:, :, None, :]
        output = jnp.sum(state * q_t[:, :, :, None], axis=-2)
        if valid is not None:
            output = jnp.where(valid[:, None, None], output, jnp.zeros_like(output))
            state = jnp.where(
                valid[:, None, None, None], state, old_state if continue_initial_state else jnp.zeros_like(state)
            )
            return (state, next_segment), output
        return state, output

    if segment_ids is None:
        final_state, outputs = lax.scan(step_fn, state0, (q_seq, k_seq, v_seq, g_seq, b_seq))
    else:
        (final_state, _), outputs = lax.scan(
            step_fn, (state0, initial_segment), (q_seq, k_seq, v_seq, g_seq, b_seq, seg_seq)
        )
    return outputs.transpose(1, 2, 0, 3), final_state


KdaChunkLocalOp = make_ejkernel_op(
    "KdaChunkLocalOp",
    "kda_chunk_local",
    "ejkernel_kda_chunk_local",
    named_scope="easydel-kda-chunk-local-native",
    pass_mesh_specs=True,
    module=__name__,
    doc="Stateless per-channel KDA chunk-local matrices adapter over ``ejkernel.modules.kda_chunk_local``.",
)


def _kda_chunk_local(k_beta, key, query, g_cumsum, *, mesh=None, lead_specs=None, sub_block: int = 16):
    """Dispatch ejkernel ``kda_chunk_local`` on ``(C, R, H, cs, K)`` chunk tensors."""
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
        lambda *a: op(*a, sub_block=sub_block, platform="pallas"), fallback, args, mesh=mesh, specs=specs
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
    """Chunked per-channel-decay KDA forward for training / long decode."""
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
    """Per-channel chunked KDA through the fused ejkernel ``kda_chunk`` operation."""
    seq_len = query.shape[2]
    seg = (
        normalize_packed_segment_ids(segment_ids, seq_len, pad_from_last=False).astype(jnp.int32)
        if segment_ids is not None
        else None
    )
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
        state_spec = PartitionSpec(b_axes, h_axes, None, None)
        in_specs = (
            bhld,
            bhld,
            bhld,
            PartitionSpec(b_axes, h_axes, kernel_seq_spec),
            bhld,
            state_spec if initial_state is not None else None,
            PartitionSpec(b_axes, kernel_seq_spec) if seg is not None else None,
        )
        for arg, spec in zip(arrays, in_specs, strict=True):
            if arg is None or spec is None:
                continue
            for dim, axes in zip(arg.shape, spec, strict=False):
                size = mesh_axis_size(jax_mesh, axes)
                if int(dim) % size:
                    return fallback(f"dimension {int(dim)} is not divisible by mesh axes {axes} (size {size})")
        force_xla = check_bool_flag("FORCE_NATIVE_RUNTIME", False)
        backend = jax.default_backend()
        if (force_xla or backend not in ("tpu", "gpu")) and fallback_to_scan:
            return scan()
        return ejkernel_kda_chunk(
            *arrays,
            chunk_size=chunk_size,
            use_qk_l2norm=use_qk_l2norm,
            continue_initial_state=continue_initial_state,
            precision=precision,
            decay_lower_bound=decay_lower_bound,
            platform="xla" if (force_xla or backend not in ("tpu", "gpu")) else None,
            cfg=cfg,
            mesh=jax_mesh,
            in_specs=in_specs,
            out_specs=(bhld, state_spec),
            sequence_axis_name=sequence_axis_name,
        )

    backend = jax.default_backend()
    if check_bool_flag("FORCE_NATIVE_RUNTIME", False) or backend not in ("tpu", "gpu"):
        return scan() if fallback_to_scan else call(*args, platform="xla")
    if backend == "gpu":
        if jax_mesh is not None and getattr(jax_mesh, "size", 1) > 1:
            ambient = jax.sharding.get_abstract_mesh()
            if not ambient.empty and ambient.manual_axes:
                has_live_auto = any(
                    int(ambient.shape[nm]) > 1 for nm in ambient.axis_names if nm not in ambient.manual_axes
                )
                if has_live_auto:
                    return fallback(f"ambient manual axes {tuple(ambient.manual_axes)} prevent GPU kda_chunk shard_map")
                return call(*args, platform=None)
            if kernel_lead_specs is None:
                return fallback("multi-device GPU kda_chunk requires kernel_lead_specs")
            b_axes, h_axes = kernel_lead_specs
            bhld = PartitionSpec(b_axes, h_axes, None, None)
            full = (bhld, bhld, bhld, PartitionSpec(b_axes, h_axes, None), bhld, bhld, PartitionSpec(b_axes, None))
            in_specs = tuple(full[i] for i in present)
            for arg, spec in zip(args, in_specs, strict=True):
                for dim, axes in zip(arg.shape, spec, strict=False):
                    size = mesh_axis_size(jax_mesh, axes)
                    if int(dim) % size:
                        return fallback(f"dimension {int(dim)} is not divisible by mesh axes {axes} (size {size})")
            return jax.shard_map(
                lambda *a: call(*a, platform=None),
                mesh=jax_mesh,
                in_specs=in_specs,
                out_specs=(bhld, bhld),
                check_vma=False,
            )(*args)
        return call(*args, platform=None)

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
    """Chunked per-channel KDA over independent rows (training and non-packed prefill)."""
    R, H, L, K_dim = query.shape
    V_dim = value.shape[-1]
    cs = chunk_size

    if use_qk_l2norm:
        query = l2norm(query, axis=-1, eps=1e-6)
        key = l2norm(key, axis=-1, eps=1e-6)

    tok_valid = jnp.asarray(token_valid) > 0
    run = None
    if segment_ids is not None:
        seg = normalize_packed_segment_ids(segment_ids, L, pad_from_last=False).astype(jnp.int32)
        tok_valid = tok_valid & (seg >= 0)
        if continue_initial_state:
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
    query, key, value, decay = (jnp.where(valid4, x.astype(jnp.float32), 0.0) for x in (query, key, value, decay))
    beta = jnp.where(tok_valid[:, None, :], beta.astype(jnp.float32), 0.0)

    pad_size = (cs - L % cs) % cs
    if pad_size > 0:
        p4 = ((0, 0), (0, 0), (0, pad_size), (0, 0))
        query, key, value, decay = (jnp.pad(x, p4) for x in (query, key, value, decay))
        beta = jnp.pad(beta, ((0, 0), (0, 0), (0, pad_size)))
        if run is not None:
            run = jnp.pad(run, ((0, 0), (0, pad_size)), mode="edge")
    num_chunks = (L + pad_size) // cs
    query = query * (1.0 / (K_dim**0.5))

    def chunks(x):
        return x.reshape(R, H, num_chunks, cs, x.shape[-1]).transpose(2, 0, 1, 3, 4)

    q_c, k_c, v_c, g_c = chunks(query), chunks(key), chunks(value), chunks(decay)
    b_c = beta.reshape(R, H, num_chunks, cs).transpose(2, 0, 1, 3)
    run_c = None if run is None else run.reshape(R, num_chunks, cs).transpose(1, 0, 2)

    g_cumsum = jnp.cumsum(g_c, axis=-2)
    k_beta = k_c * b_c[..., None]
    v_beta = v_c * b_c[..., None]
    eye = jnp.eye(cs, dtype=jnp.float32)

    attn, attn_qk = _kda_chunk_local(k_beta, k_c, q_c, g_cumsum, mesh=kernel_mesh, lead_specs=kernel_lead_specs)
    if run_c is not None:
        same = (run_c[:, :, :, None] == run_c[:, :, None, :])[:, :, None]
        attn = jnp.where(same, attn, 0.0)
        attn_qk = jnp.where(same, attn_qk, 0.0)
    lower = eye - attn
    attn_resolved = lax.linalg.triangular_solve(
        lower, jnp.broadcast_to(eye, lower.shape), left_side=True, lower=True, unit_diagonal=True
    )
    value_local = jnp.einsum("crhij,crhjv->crhiv", attn_resolved, v_beta, precision=_MATMUL_PRECISION)
    k_cumdecay = jnp.einsum("crhij,crhjk->crhik", attn_resolved, k_beta * jnp.exp(g_cumsum), precision=_MATMUL_PRECISION)
    q_scaled = q_c * jnp.exp(g_cumsum)
    g_end = g_cumsum[:, :, :, -1, :]
    k_scaled = k_c * jnp.exp(g_end[:, :, :, None, :] - g_cumsum)
    decay_end = jnp.exp(g_end)

    if run_c is not None:
        run_last = run_c[:, :, -1]
        first_run = run_c[:1, :, 0] if continue_initial_state else jnp.full((1, R), -2, dtype=run_c.dtype)
        run_prev = jnp.concatenate([first_run, run_last[:-1]], axis=0)
        continues = (run_c == run_prev[:, :, None]).astype(jnp.float32)[:, :, None, :, None]
        in_last = (run_c == run_last[:, :, None]).astype(jnp.float32)[:, :, None, :, None]
        keep = (run_last == run_prev).astype(jnp.float32)[:, :, None, None]
        k_cumdecay = k_cumdecay * continues
        q_scaled = q_scaled * continues
        k_scaled = k_scaled * in_last
        decay_end = decay_end * keep

    state0 = (
        jnp.zeros((R, H, K_dim, V_dim), dtype=jnp.float32)
        if initial_state is None
        else initial_state.astype(jnp.float32)
    )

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
    return core_attn_out.transpose(1, 2, 0, 3, 4).reshape(R, H, -1, V_dim)[:, :, :L, :], final_state


@OperationRegistry.register
class KernelDeltaAttnOp(OperationImpl):
    """Kernel Delta Attention (KDA) operation for Kimi Linear and GLM-5-Next."""

    impl_name = ("kda", "kernel_delta_attention")
    requirements_name = "kernel_delta_attention"
    required_metadata = (
        MetadataField.SEQ_LENS | MetadataField.POSITIONS | MetadataField.HAS_INITIAL_STATE | MetadataField.STATE_INDICES
    )
    optional_metadata = MetadataField.LOGITS_INDICES
    supported_cache = CacheType.RECURRENT | CacheType.HYBRID
    cache_view_class = KDACacheView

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
        decay_layout: str = "bshd",
        **kwargs,
    ) -> KDAOutput:
        """Forward pass for KDA attention (auto-dispatches decode vs chunked/recurrent)."""
        if chunk_impl not in KDA_CHUNK_IMPLS:
            raise ValueError(f"chunk_impl must be one of {KDA_CHUNK_IMPLS}, got {chunk_impl!r}")
        if chunk_precision not in KDA_CHUNK_PRECISIONS:
            raise ValueError(f"chunk_precision must be one of {KDA_CHUNK_PRECISIONS}, got {chunk_precision!r}")
        if decay_layout not in ("bshd", "bhsd"):
            raise ValueError(f"decay_layout must be 'bshd' or 'bhsd', got {decay_layout!r}")
        per_channel = per_channel_decay or (decay is not None and decay.ndim == 4)
        if per_channel and decay is None:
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
                query_spec = sanitize_partition_spec_for_mesh_and_shape(shardings.query, mesh=mesh, shape=query.shape)
                query = with_sharding_constraint(arr=query, sharding=query_spec, mesh=mesh)
                key = with_sharding_constraint(arr=key, sharding=shardings.key, mesh=mesh)
                value = with_sharding_constraint(arr=value, sharding=shardings.value, mesh=mesh)
                if segment_ids is not None and segment_ids.ndim == 2 and len(tuple(query_spec)) > 0:
                    seg_seq_axis = query_spec[1] if len(tuple(query_spec)) > 1 else None
                    seg_spec = sanitize_partition_spec_for_mesh_and_shape(
                        PartitionSpec(query_spec[0], seg_seq_axis), mesh=mesh, shape=segment_ids.shape
                    )
                    segment_ids = with_sharding_constraint(arr=segment_ids, sharding=seg_spec, mesh=mesh)

        runtime_dtype = self.metadata.runtime_dtype
        query, key, value, beta = (x.astype(runtime_dtype) for x in (query, key, value, beta))
        if decay is not None:
            decay = decay.astype(jnp.float32)

        if seq_len == 1 and recurrent_state is not None:
            if decay is not None and decay_layout == "bhsd" and decay.ndim == 4:
                decay = decay.transpose(0, 2, 1, 3)
            step_fn = _single_step_kda_per_channel_fwd_bthd if per_channel else _single_step_kda_fwd_bthd
            outputs, new_recurrent_state = step_fn(
                query=query,
                key=key,
                value=value,
                beta=beta,
                decay=decay,
                recurrent_state=recurrent_state,
                use_qk_l2norm=True,
            )
            if segment_ids is not None:
                valid = normalize_packed_segment_ids(segment_ids, 1, pad_from_last=False)[:, 0] >= 0
                new_recurrent_state = jnp.where(
                    valid.reshape((-1,) + (1,) * (new_recurrent_state.ndim - 1)),
                    new_recurrent_state,
                    recurrent_state.astype(new_recurrent_state.dtype),
                )
                outputs = jnp.where(valid.reshape((-1,) + (1,) * (outputs.ndim - 1)), outputs, 0).astype(outputs.dtype)
        else:
            query, key, value = (x.transpose(0, 2, 1, 3) for x in (query, key, value))
            if beta.ndim == 3:
                beta = beta.transpose(0, 2, 1)
            if decay is not None:
                if decay.ndim == 3:
                    decay = decay.transpose(0, 2, 1)
                elif decay_layout != "bhsd":
                    decay = decay.transpose(0, 2, 1, 3)

            if segment_ids is None or per_channel:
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
                        extra.update(
                            precision=chunk_precision,
                            cfg=self.metadata.get_operation_config("kda_chunk"),
                            decay_lower_bound=decay_lower_bound,
                            fallback_to_scan=fallback_to_scan,
                            sequence_axis_name=self.metadata.sequence_axis_name,
                        )
                    if shardings is not None and mesh is not None:
                        qs = tuple(
                            None if a is None or mesh_axis_size(mesh, a) == 1 else a
                            for a in tuple(query_spec) + (None,) * (4 - len(tuple(query_spec)))
                        )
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
                outputs, new_recurrent_state = _recurrent_kda_fwd(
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
            # Match single-step decode and HF/FLA chunk_kda dtype (``runtime_dtype``)
            # before transposing to ``[B, L, H, V]``, and tag the post-transpose output
            # as ``kda_fwd_out`` so selective remat DCEs the pre-transpose fp32 kernel
            # output (saving 50% HBM on ``kda_fwd_out``, eliminating remat transpose
            # replay, and keeping downstream ``o_norm`` / ``o_proj`` in native bf16).
            outputs = outputs.astype(runtime_dtype).transpose(0, 2, 1, 3)
            if chunk_impl == "kda_chunk":
                outputs = checkpoint_name(outputs, name="kda_fwd_out")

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
