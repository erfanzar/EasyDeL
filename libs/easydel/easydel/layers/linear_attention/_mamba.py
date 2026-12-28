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

"""Shared Mamba-1 (S6) and Mamba-2 (SSD) selective state-space mixers.

Unifies the selective state-space mixers across all five Mamba-family models:

- :class:`Mamba1Mixer`: S6 selective state-space mixer shared by ``mamba`` and
  ``falcon_mamba`` (including optional per-parameter RMS normalization on
  ``dt``, ``B``, and ``C`` via ``rms_eps``).
- :class:`Mamba2Mixer`: SSD multi-head selective state-space mixer shared by
  ``mamba2``, ``falcon_h1`` (including muP input/projection scaling and optional
  gated RMSNorm), and ``nemotron_h`` (grouped gated RMSNorm and ``resure``
  initialization).

Both mixers preserve exact Hugging Face parameter names (``conv1d``,
``in_proj``, ``out_proj``, ``A_log``, ``D``, plus ``x_proj``/``dt_proj`` for
Mamba-1 and ``dt_bias``/``norm`` for Mamba-2), cache both ``self.ssm_op`` and
``self.ragged_conv_op`` (with ``requires_cache=False``) once in ``__init__`` so
``OperationCacheMixin`` never double-counts recurrent cache views, and share
one packed-slot execution path for eSurge continuous batching.
"""

from __future__ import annotations

import functools
import typing as tp

import jax
import spectrax as spx
from jax import lax
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array
from spectrax import apply_logical_sharding, common_types

from easydel.infra.sequence_packing import (
    causal_depthwise_conv1d_sp,
    packed_segment_ids_from_mask_info,
    resolve_sp_halo_context,
    segmented_depthwise_causal_conv1d,
)
from easydel.infra.sharding import sharding_for_layout
from easydel.layers.linears import ColumnParallelLinear, RowParallelLinear, rescaled_residual_init
from easydel.layers.norms import RMSNormGated, promote_dtype, rms_norm

from ._depthwise_conv import ChannelMajorConv1D
from ._masking import apply_mask_to_padding_states

if tp.TYPE_CHECKING:
    from ejkernel.types import MaskInfo

    from easydel.infra.base_config import EasyDeLBaseConfig

__all__ = (
    "Mamba1Mixer",
    "Mamba2Mixer",
    "compute_mamba2_mup_vector",
)

# Minimum token count (batch * seq_len) to split Mamba-2 depthwise conv1d across
# (x, B, C) channels so long-context training avoids a large minor-axis d_conv_out
# backward concatenate without adding extra kernel launches for tiny sequences.
_CONV_SPLIT_MIN_TOKENS: tp.Final[int] = 4096


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
def _in_proj_and_split(
    x: Array,
    kernel: Array,
    bias: Array | None,
    split_sizes: tuple[int, ...],
    precision: lax.PrecisionLike,
    bias_dtype: jnp.dtype | None,
) -> tuple[Array, ...]:
    """Run fused dense ``in_proj`` matmul and trailing-axis split with a concat-free VJP.

    Forward executes a single dense GEMM ``x @ kernel (+ bias)`` and splits the
    output along the last axis into ``split_sizes``. Backward avoids materializing
    an activation-sized minor-axis ``concatenate`` over the split cotangents by
    slicing the compact ``kernel`` matrix into matching column blocks,
    accumulating ``d_x = sum_i (d_i @ kernel_i.T)``, and concatenating only the
    compact parameter gradients ``d_kernel`` (and optional ``d_bias``).
    """
    del bias_dtype
    projected = lax.dot_general(
        x,
        kernel,
        (((x.ndim - 1,), (0,)), ((), ())),
        precision=precision,
    )
    if bias is not None:
        projected = projected + bias
    offsets: list[int] = []
    acc = 0
    for size in split_sizes[:-1]:
        acc += size
        offsets.append(acc)
    return tuple(jnp.split(projected, offsets, axis=-1))


def _in_proj_and_split_fwd(
    x: Array,
    kernel: Array,
    bias: Array | None,
    split_sizes: tuple[int, ...],
    precision: lax.PrecisionLike,
    bias_dtype: jnp.dtype | None,
) -> tuple[tuple[Array, ...], tuple[Array, Array]]:
    outputs = _in_proj_and_split(x, kernel, bias, split_sizes, precision, bias_dtype)
    return outputs, (x, kernel)


def _in_proj_and_split_bwd(
    split_sizes: tuple[int, ...],
    precision: lax.PrecisionLike,
    bias_dtype: jnp.dtype | None,
    res: tuple[Array, Array],
    cotangents: tuple[Array, ...],
) -> tuple[Array, Array, Array | None]:
    x, kernel = res
    batch_axes = tuple(range(x.ndim - 1))
    hidden_size = int(x.shape[-1])
    d_x: Array | None = None
    d_kernel_parts: list[Array] = []
    d_bias_parts: list[Array] = []

    # Greedily coalesce consecutive narrow split cotangents whose combined width
    # stays within ``hidden_size`` (e.g. Mamba-2's ``[d_B, d_C, d_dt]`` = 2112 <= 2688).
    # Merging k narrow parts eliminates (k - 1) full HBM reads of ``x`` plus (k - 1)
    # read-modify-writes of ``d_x`` and replaces starved small-K/N GEMMs (like
    # ``d_dt`` with width 64/128) with one high-occupancy GEMM pair while keeping
    # transient concat scratch <= sizeof(x) (never concatenating wide ``gate``/``x``).
    n_parts = len(split_sizes)
    idx = 0
    start = 0
    while idx < n_parts:
        group_start = start
        group_width = split_sizes[idx]
        group_end_idx = idx + 1
        while group_end_idx < n_parts and group_width + split_sizes[group_end_idx] <= hidden_size:
            group_width += split_sizes[group_end_idx]
            group_end_idx += 1
        end = group_start + group_width

        if bias_dtype is not None:
            for d_part in cotangents[idx:group_end_idx]:
                d_bias_parts.append(jnp.sum(d_part, axis=batch_axes))

        if group_end_idx == idx + 1:
            d_part = cotangents[idx]
            d_group_dot = d_part.astype(x.dtype) if d_part.dtype != x.dtype else d_part
        else:
            group_parts = [(ct.astype(x.dtype) if ct.dtype != x.dtype else ct) for ct in cotangents[idx:group_end_idx]]
            d_group_dot = jnp.concatenate(group_parts, axis=-1)

        w_part = kernel[:, group_start:end]
        dx_term = lax.dot_general(
            d_group_dot,
            w_part,
            (((d_group_dot.ndim - 1,), (1,)), ((), ())),
            precision=precision,
        )
        d_x = dx_term if d_x is None else (d_x + dx_term)
        dw_part = lax.dot_general(
            x,
            d_group_dot,
            ((batch_axes, batch_axes), ((), ())),
            precision=precision,
        )
        d_kernel_parts.append(dw_part)
        start = end
        idx = group_end_idx

    assert d_x is not None
    d_x = d_x.astype(x.dtype) if d_x.dtype != x.dtype else d_x
    d_kernel = d_kernel_parts[0] if len(d_kernel_parts) == 1 else jnp.concatenate(d_kernel_parts, axis=-1)
    if d_kernel.dtype != kernel.dtype:
        d_kernel = d_kernel.astype(kernel.dtype)
    if bias_dtype is not None:
        d_bias_cat = d_bias_parts[0] if len(d_bias_parts) == 1 else jnp.concatenate(d_bias_parts, axis=-1)
        d_bias = d_bias_cat.astype(bias_dtype)
    else:
        d_bias = None
    return d_x, d_kernel, d_bias


_in_proj_and_split.defvjp(_in_proj_and_split_fwd, _in_proj_and_split_bwd)


def compute_mamba2_mup_vector(
    *,
    intermediate_size: int,
    n_groups: int,
    ssm_state_size: int,
    num_heads: int,
    ssm_multipliers: tp.Sequence[float],
) -> Array:
    """Build the 5-region muP scaling vector for a Mamba-2 ``in_proj`` output.

    Applies per-region multipliers ``(z, x, B, C, dt)`` across the fused
    projection of width ``2 * intermediate_size + 2 * n_groups * ssm_state_size + num_heads``
    (matching Falcon-H1's maximal update parameterization).

    Args:
        intermediate_size: Expanded SSM channel width (``num_heads * head_dim``).
        n_groups: Number of ``B``/``C`` groups.
        ssm_state_size: Per-head SSM state dimension.
        num_heads: Number of SSM heads.
        ssm_multipliers: 5-element sequence ``(z_mult, x_mult, b_mult, c_mult, dt_mult)``.

    Returns:
        Float32 vector of shape ``(1, 1, projection_size)``.

    Raises:
        ValueError: If ``ssm_multipliers`` does not have length 5.
    """
    mults = [float(v) for v in ssm_multipliers]
    if len(mults) != 5:
        raise ValueError(f"ssm_multipliers must contain 5 entries (z, x, B, C, dt), got {len(mults)}.")
    groups_state = int(n_groups) * int(ssm_state_size)
    inter = int(intermediate_size)
    heads = int(num_heads)
    total = 2 * inter + 2 * groups_state + heads
    vec = jnp.ones((1, 1, total), dtype=jnp.float32)
    vec = vec.at[:, :, :inter].multiply(mults[0])
    vec = vec.at[:, :, inter : 2 * inter].multiply(mults[1])
    vec = vec.at[:, :, 2 * inter : 2 * inter + groups_state].multiply(mults[2])
    vec = vec.at[:, :, 2 * inter + groups_state : 2 * inter + 2 * groups_state].multiply(mults[3])
    vec = vec.at[:, :, 2 * inter + 2 * groups_state :].multiply(mults[4])
    return vec


def _resolve_packed_metadata(
    cache_view: tp.Any,
    cache_metadata: tp.Any,
    batch_size: int,
):
    """Detect eSurge packed recurrent execution and extract normalized slot metadata.

    Returns ``None`` when standard batched/cached execution should run instead.
    """
    ragged_meta = getattr(cache_metadata, "ragged", None) if cache_metadata is not None else None
    if ragged_meta is None:
        ragged_meta = cache_metadata
    packed_qsl = getattr(ragged_meta, "query_start_loc", None) if ragged_meta is not None else None
    packed_num_seqs = getattr(ragged_meta, "num_seqs", None) if ragged_meta is not None else None
    packed_dist = getattr(ragged_meta, "request_distribution", None) if ragged_meta is not None else None
    packed_slots = getattr(ragged_meta, "recurrent_state_indices", None) if ragged_meta is not None else None
    has_packed_count = packed_num_seqs is not None or packed_dist is not None
    use_packed = (
        cache_view is not None
        and getattr(cache_view, "conv_state", None) is not None
        and getattr(cache_view, "recurrent_state", None) is not None
        and batch_size == 1
        and packed_qsl is not None
        and getattr(packed_qsl, "ndim", 1) == 1
        and has_packed_count
    )
    if not use_packed:
        return None

    conv_states = cache_view.conv_state
    num_pool_slots = conv_states.shape[0]
    qsl = jnp.asarray(packed_qsl, dtype=jnp.int32).reshape(-1)
    num_rows = qsl.shape[0] - 1
    if packed_dist is not None:
        distribution = jnp.asarray(packed_dist, dtype=jnp.int32).reshape(-1)[:3]
    else:
        num_seqs_scalar = jnp.asarray(packed_num_seqs, dtype=jnp.int32).reshape(-1)[0]
        distribution = jnp.stack([jnp.int32(0), jnp.int32(0), num_seqs_scalar])

    num_valid_seqs = jnp.clip(distribution[2], 0, num_rows)
    effective_qsl = jnp.where(
        jnp.arange(num_rows + 1, dtype=jnp.int32) <= num_valid_seqs,
        qsl,
        qsl[num_valid_seqs],
    )

    if packed_slots is not None:
        raw_slots = jnp.asarray(packed_slots, dtype=jnp.int32).reshape(-1)
        if raw_slots.shape[0] >= num_rows:
            row_slots = raw_slots[:num_rows]
        else:
            row_slots = jnp.pad(raw_slots, (0, num_rows - raw_slots.shape[0]), constant_values=-1)
    else:
        row_slots = jnp.arange(num_rows, dtype=jnp.int32)

    slot_ok = (row_slots >= 0) & (row_slots < num_pool_slots)
    safe_slots = jnp.clip(row_slots, 0, num_pool_slots - 1)
    return (
        num_pool_slots,
        num_rows,
        distribution,
        num_valid_seqs,
        effective_qsl,
        row_slots,
        slot_ok,
        safe_slots,
    )


def _run_packed_conv1d(
    ragged_conv_op: tp.Any,
    conv1d: ChannelMajorConv1D,
    conv_in_flat: Array,
    conv_states: Array,
    effective_qsl: Array,
    row_slots: Array,
    distribution: Array,
    num_valid_seqs: Array,
    *,
    d_conv: int,
    activation: str,
    act_fn: tp.Callable[[Array], Array],
    use_conv_bias: bool,
    output_dtype: jnp.dtype,
) -> tuple[Array, Array, Array, Array]:
    """Run cached ``ragged_causal_conv1d`` on a packed token buffer with optional bias/activation."""
    seq_len = conv_in_flat.shape[0]
    conv_kernel = jnp.asarray(conv1d.weight.value)[:, 0, :].T  # [C, K]
    fuse_silu = (not use_conv_bias) and activation in ("silu", "swish")
    conv_out_flat, updated_conv_states = ragged_conv_op(
        conv_in_flat,
        conv_states,
        conv_kernel,
        effective_qsl,
        row_slots,
        distribution,
        d_conv=d_conv,
        apply_silu=fuse_silu,
    )

    token_index = jnp.arange(seq_len, dtype=jnp.int32)
    total_valid_tokens = effective_qsl[num_valid_seqs]
    token_valid = token_index < total_valid_tokens
    if use_conv_bias:
        conv_bias = jnp.asarray(conv1d.bias.value).astype(conv_out_flat.dtype)
        conv_out_flat = conv_out_flat + conv_bias[None, :]
    if not fuse_silu:
        conv_out_flat = act_fn(conv_out_flat)
    conv_out_flat = jnp.where(token_valid[:, None], conv_out_flat.astype(output_dtype), 0.0)
    return conv_out_flat, updated_conv_states, token_index, token_valid


def _scatter_packed_ssm_states(
    ssm_states: Array,
    new_row_ssm_states: Array,
    effective_qsl: Array,
    row_slots: Array,
    slot_ok: Array,
    *,
    num_rows: int,
    num_valid_seqs: Array,
    num_pool_slots: int,
    ssm_state_dtype: jnp.dtype,
) -> Array:
    """Write updated per-row recurrent states back into their active pool slots."""
    row_lengths = effective_qsl[1:] - effective_qsl[:-1]
    active_rows = (jnp.arange(num_rows, dtype=jnp.int32) < num_valid_seqs) & (row_lengths > 0) & slot_ok
    write_slots = jnp.where(active_rows, row_slots, num_pool_slots)
    return ssm_states.at[write_slots].set(
        new_row_ssm_states.astype(ssm_state_dtype),
        mode="drop",
        wrap_negative_indices=False,
    )


class Mamba1Mixer(spx.Module):
    """Shared Mamba-1 (S6) selective state-space mixer for ``mamba`` and ``falcon_mamba``.

    Preserves exact HF parameter names (``conv1d``, ``in_proj``, ``x_proj``,
    ``dt_proj``, ``out_proj``, ``A_log``, ``D``) and caches both ``self.ssm_op``
    and ``self.ragged_conv_op`` (``requires_cache=False``) once at construction.
    """

    esurge_recurrent_slot_contract: tp.ClassVar[str] = "slots"

    def __init__(
        self,
        config: EasyDeLBaseConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rms_eps: float | None = None,
        use_row_parallel_out_proj: bool = False,
        rescale_prenorm_residual: bool | None = None,
        ssm_state_float32: bool = False,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize the Mamba-1 selective SSM mixer.

        Args:
            config: Model configuration carrying Mamba-1 hyperparameters
                (``hidden_size``, ``state_size``, ``intermediate_size``,
                ``time_step_rank``, ``conv_kernel``, ``use_conv_bias``,
                ``use_bias``, ``hidden_act``, ``time_step_*``).
            layer_idx: Zero-based layer index in the decoder stack.
            dtype: Activation compute dtype. Defaults to ``jnp.bfloat16``.
            param_dtype: Parameter storage dtype. Defaults to ``jnp.bfloat16``.
            precision: JAX matmul/conv precision hint. Defaults to ``None``.
            rms_eps: Optional RMSNorm epsilon applied to ``(dt, B, C)`` before
                ``dt_proj`` / SSM scan (Falcon-Mamba). Defaults to
                ``getattr(config, "mixer_rms_eps", None)`` when ``None``.
            use_row_parallel_out_proj: When ``True``, uses :class:`RowParallelLinear`
                for ``out_proj`` (Falcon-Mamba); when ``False`` (default), uses
                :class:`ColumnParallelLinear` (Mamba).
            rescale_prenorm_residual: Override for ``out_proj`` residual init scaling;
                defaults to ``bool(getattr(config, "rescale_prenorm_residual", False))``.
            ssm_state_float32: When ``True``, casts recurrent cache state to ``float32``
                entering ``ssm_op`` and back to input ``dtype`` on cache update
                (Falcon-Mamba behavior).
            rngs: SpecTrax random number generators.
        """
        from easydel.infra.utils import ACT2FN, ArrayParam
        from easydel.operations import OperationMetadata, OperationRegistry

        self.config = config
        self.layer_idx = int(layer_idx)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        hidden_size = int(config.hidden_size)
        ssm_state_size = int(config.state_size)
        if config.intermediate_size is None:
            raise ValueError("Mamba1Mixer requires config.intermediate_size to be set.")
        intermediate_size = int(config.intermediate_size)
        time_step_rank = int(config.time_step_rank)
        conv_kernel_size = int(config.conv_kernel)
        use_conv_bias = bool(config.use_conv_bias)
        use_bias = bool(config.use_bias)

        self.conv1d = ChannelMajorConv1D(
            features=intermediate_size,
            use_bias=use_conv_bias,
            kernel_size=conv_kernel_size,
            groups=intermediate_size,
            padding=conv_kernel_size - 1,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        self.activation = config.hidden_act
        self.act = ACT2FN[config.hidden_act]
        self.rms_eps: float | None = getattr(config, "mixer_rms_eps", None) if rms_eps is None else rms_eps
        self.ssm_state_float32 = bool(ssm_state_float32)

        dt_init_std = time_step_rank**-0.5 * config.time_step_scale
        if config.time_step_init_scheme == "constant":
            init_kernel_dt = jax.nn.initializers.constant(dt_init_std, dtype=param_dtype)
        elif config.time_step_init_scheme == "random":

            def init_kernel_dt(key, shape, dtype=param_dtype):
                return (
                    jax.nn.initializers.uniform(scale=dt_init_std * 2, dtype=param_dtype)(key, shape, dtype)
                    - dt_init_std
                )

        else:
            init_kernel_dt = jax.nn.initializers.normal(config.initializer_range, param_dtype)

        def init_bias_dt(key, shape, dtype=param_dtype):
            dt = jax.lax.clamp(
                config.time_step_floor,
                jnp.exp(
                    jax.random.uniform(key=key, shape=shape, dtype=jnp.float32)
                    * (jnp.log(config.time_step_max) - jnp.log(config.time_step_min))
                    + jnp.log(config.time_step_min)
                ),
                config.time_step_max,
            )
            inv_dt = dt + jnp.log(-jnp.expm1(-dt))
            return inv_dt.astype(dtype)

        column_linear = functools.partial(
            ColumnParallelLinear,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
        )
        self.in_proj = column_linear(hidden_size, intermediate_size * 2, use_bias=use_bias, rngs=rngs)
        self.x_proj = column_linear(intermediate_size, time_step_rank + ssm_state_size * 2, use_bias=False, rngs=rngs)
        self.dt_proj = column_linear(
            time_step_rank,
            intermediate_size,
            use_bias=True,
            kernel_init=init_kernel_dt,
            bias_init=init_bias_dt,
            rngs=rngs,
        )

        do_rescale = (
            bool(getattr(config, "rescale_prenorm_residual", False))
            if rescale_prenorm_residual is None
            else bool(rescale_prenorm_residual)
        )
        out_proj_kwargs: dict[str, tp.Any] = {}
        if do_rescale:
            out_proj_kwargs["kernel_init"] = rescaled_residual_init(config.num_hidden_layers)
        out_cls = RowParallelLinear if use_row_parallel_out_proj else ColumnParallelLinear
        self.out_proj = out_cls(
            intermediate_size,
            hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            use_bias=use_bias,
            rngs=rngs,
            **out_proj_kwargs,
        )

        replicated = sharding_for_layout(common_types.Replicated)
        a_log_val = jnp.broadcast_to(
            jnp.log(jnp.arange(1, ssm_state_size + 1, dtype=jnp.float32))[None, :],
            (intermediate_size, ssm_state_size),
        ).astype(param_dtype)
        self.A_log = ArrayParam.bound(
            shape=(intermediate_size, ssm_state_size),
            dtype=param_dtype,
            init_method="zeros",
            key=None,
            value=a_log_val,
            sharding=replicated,
        )
        self.D = ArrayParam.bound(
            shape=(intermediate_size,),
            dtype=param_dtype,
            init_method="ones",
            key=None,
            sharding=replicated,
        )

        self.ssm_state_size = ssm_state_size
        self.intermediate_size = intermediate_size
        self.conv_kernel_size = conv_kernel_size
        self.time_step_rank = time_step_rank

        metadata = OperationMetadata(
            runtime_dtype=dtype,
            runtime_softmax_dtype=jnp.float32,
            base_config=config,
        )
        self.ssm_op = OperationRegistry.create("ssm1", metadata)
        self.ragged_conv_op = OperationRegistry.create("ragged_causal_conv1d", metadata, requires_cache=False)

    def resure(self, key: Array, shard_fn: tp.Callable[[Array], Array] | None = None) -> None:
        """Restore the deterministic SSM spectrum ``log(1 .. N)`` after ``sequential_init``."""
        del key
        spectrum = jnp.broadcast_to(
            jnp.log(jnp.arange(1, self.ssm_state_size + 1, dtype=jnp.float32))[None, :],
            (self.intermediate_size, self.ssm_state_size),
        ).astype(self.param_dtype)
        self.A_log.value = spectrum if shard_fn is None else shard_fn(spectrum)

    def _maybe_rms_norm_params(self, time_step: Array, ssm_b: Array, ssm_c: Array) -> tuple[Array, Array, Array]:
        rms_eps = getattr(self, "rms_eps", None)
        if rms_eps is None:
            return time_step, ssm_b, ssm_c
        return (
            rms_norm(time_step, eps=rms_eps, upcast=True),
            rms_norm(ssm_b, eps=rms_eps, upcast=True),
            rms_norm(ssm_c, eps=rms_eps, upcast=True),
        )

    def forward(
        self,
        input_states: Array,
        cache_params: tp.Any = None,
        cache_position: Array | None = None,
        attention_mask: Array | None = None,
        segment_ids: Array | None = None,
        cache_metadata: tp.Any = None,
    ) -> tuple[Array, tp.Any]:
        """Run the Mamba-1 selective scan over training, cached decode/prefill, or packed eSurge inputs."""
        del cache_position
        batch_size, seq_len, _ = input_states.shape
        dtype = input_states.dtype

        projected_states = checkpoint_name(self.in_proj(input_states), name="ssm_input_proj")
        projected_states = jnp.swapaxes(projected_states, 2, 1)
        hidden_states, gate = jnp.split(projected_states, 2, axis=1)

        if attention_mask is not None:
            hidden_states = hidden_states * jnp.expand_dims(attention_mask, 1)

        packed = _resolve_packed_metadata(cache_params, cache_metadata, batch_size)
        if packed is not None:
            from easydel.layers.compressed_window import grid_to_tokens, packed_row_of_token, tokens_to_grid
            from easydel.operations.kernels.ssm1 import packed_ssm1_fwd

            (
                num_pool_slots,
                num_rows,
                distribution,
                num_valid_seqs,
                effective_qsl,
                row_slots,
                slot_ok,
                safe_slots,
            ) = packed
            conv_states = cache_params.conv_state
            ssm_states = cache_params.recurrent_state
            ssm_state_dtype = ssm_states.dtype
            width = seq_len

            conv_in_flat = hidden_states[0].swapaxes(0, 1)
            gate_flat = gate[0].swapaxes(0, 1)
            use_conv_bias = bool(getattr(self.conv1d, "use_bias", self.config.use_conv_bias))
            conv_out_flat, updated_conv_states, token_index, token_valid = _run_packed_conv1d(
                self.ragged_conv_op,
                self.conv1d,
                conv_in_flat,
                conv_states,
                effective_qsl,
                row_slots,
                distribution,
                num_valid_seqs,
                d_conv=self.conv_kernel_size,
                activation=self.activation,
                act_fn=self.act,
                use_conv_bias=use_conv_bias,
                output_dtype=dtype,
            )

            x_proj_flat = checkpoint_name(self.x_proj(conv_out_flat), name="ssm_x_proj")
            time_step_flat, b_flat, c_flat = jnp.split(
                x_proj_flat,
                [self.time_step_rank, self.time_step_rank + self.ssm_state_size],
                axis=-1,
            )
            time_step_flat, b_flat, c_flat = Mamba1Mixer._maybe_rms_norm_params(self, time_step_flat, b_flat, c_flat)
            dt_flat = jax.nn.softplus(
                checkpoint_name(self.dt_proj(time_step_flat), name="ssm_dt_proj").astype(jnp.float32)
            )

            token_rows = packed_row_of_token(effective_qsl, token_index, max_row=num_rows - 1)
            token_cols = token_index - effective_qsl[token_rows]
            token_slot_ok = token_valid & (token_rows < num_valid_seqs) & (token_cols >= 0) & (token_cols < width)
            scatter_rows = jnp.where(token_slot_ok, token_rows, num_rows)
            scatter_cols = jnp.where(token_slot_ok, token_cols, 0)

            def _grid(x: Array) -> Array:
                return tokens_to_grid(x, scatter_rows, scatter_cols, num_rows, width)

            valid_grid = _grid(token_slot_ok)
            x_grid = _grid(conv_out_flat.astype(jnp.float32))
            b_grid = _grid(b_flat.astype(jnp.float32))
            c_grid = _grid(c_flat.astype(jnp.float32))
            dt_grid = _grid(jnp.where(token_slot_ok[:, None], dt_flat, 0.0))

            row_ssm_states = jnp.where(
                slot_ok[:, None, None],
                ssm_states[safe_slots],
                jnp.zeros((), dtype=ssm_state_dtype),
            ).astype(jnp.float32)

            y_grid, new_row_ssm_states = packed_ssm1_fwd(
                x_grid,
                -jnp.exp(self.A_log.value.astype(jnp.float32)),
                b_grid,
                c_grid,
                self.D.value.astype(jnp.float32),
                dt_grid,
                valid_grid,
                row_ssm_states,
                use_associative_scan=bool(getattr(self.config, "use_associative_scan", True)),
            )
            token_outputs = grid_to_tokens(y_grid.swapaxes(0, 1), scatter_rows, scatter_cols, num_rows)
            token_outputs = jnp.where(
                token_slot_ok[:, None],
                token_outputs * self.act(gate_flat.astype(jnp.float32)),
                0.0,
            )

            updated_ssm_states = _scatter_packed_ssm_states(
                ssm_states,
                new_row_ssm_states,
                effective_qsl,
                row_slots,
                slot_ok,
                num_rows=num_rows,
                num_valid_seqs=num_valid_seqs,
                num_pool_slots=num_pool_slots,
                ssm_state_dtype=ssm_state_dtype,
            )
            y = token_outputs.reshape(1, seq_len, self.intermediate_size)
            cache_view = cache_params.replace(conv_state=updated_conv_states, recurrent_state=updated_ssm_states)

            contextualized_states = checkpoint_name(self.out_proj(y.astype(dtype)), name="ssm_output_proj")
            contextualized_states = apply_logical_sharding(
                contextualized_states,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
            return tp.cast(Array, contextualized_states), cache_view

        cache_view = cache_params
        ssm_state_float32 = bool(getattr(self, "ssm_state_float32", False))
        ssm_init_dtype = jnp.float32 if ssm_state_float32 else dtype
        if cache_params is not None and cache_params.recurrent_state is not None:
            ssm_state = (
                cache_params.recurrent_state.astype(jnp.float32) if ssm_state_float32 else cache_params.recurrent_state
            )
        else:
            ssm_state = jnp.zeros((batch_size, self.intermediate_size, self.ssm_state_size), dtype=ssm_init_dtype)

        initial_conv_state = cache_params.conv_state if cache_params is not None else None
        is_single_decode = seq_len == 1 and segment_ids is None and initial_conv_state is not None
        if is_single_decode:
            new_hidden = hidden_states[:, :, 0]
            conv_state, _, cache_view = cache_params.concatenate_to_cache(conv_state=new_hidden)
            kernel = jnp.swapaxes(self.conv1d.weight.value, 0, 2).astype(dtype)[:, 0, :]
            conv_out = jnp.sum(conv_state * kernel[None, :, :], axis=-1)
            if self.conv1d.use_bias:
                conv_out = conv_out + self.conv1d.bias.value.astype(dtype)[None, :]
            hidden_states = jnp.expand_dims(self.act(conv_out).astype(dtype), -1)
        else:
            conv_input = hidden_states
            if segment_ids is None:
                history_length = 0
                if initial_conv_state is not None:
                    history_length = initial_conv_state.shape[-1]
                    conv_input = jnp.concatenate((initial_conv_state.astype(dtype), conv_input), axis=-1)
                conv_out = self.conv1d(conv_input)[..., history_length : history_length + seq_len]
                hidden_states = self.act(conv_out).astype(dtype)
                conv_kernel_size = getattr(self, "conv_kernel_size", self.conv1d.weight.shape[-1])
                if conv_input.shape[-1] >= conv_kernel_size:
                    new_conv_state = conv_input[:, :, -conv_kernel_size:]
                else:
                    pad_width = conv_kernel_size - conv_input.shape[-1]
                    new_conv_state = jnp.pad(conv_input, ((0, 0), (0, 0), (pad_width, 0)))
            else:
                conv_weight = getattr(self.conv1d.weight, "value", self.conv1d.weight)
                kernel = jnp.asarray(conv_weight).squeeze(1).T
                bias = getattr(self.conv1d.bias, "value", self.conv1d.bias) if self.conv1d.use_bias else None
                conv_out, new_conv_state = segmented_depthwise_causal_conv1d(
                    conv_input.swapaxes(1, 2),
                    kernel,
                    segment_ids,
                    bias=bias,
                    initial_state=initial_conv_state,
                    activation=self.act,
                    output_dtype=dtype,
                )
                hidden_states = conv_out.swapaxes(1, 2)
            if cache_view is not None:
                cache_view = cache_view.replace(conv_state=new_conv_state)

        if attention_mask is not None:
            hidden_states = hidden_states * jnp.expand_dims(attention_mask, 1)

        ssm_parameters = checkpoint_name(self.x_proj(jnp.swapaxes(hidden_states, 2, 1)), name="ssm_x_proj")
        time_step, ssm_b, ssm_c = jnp.split(
            ssm_parameters,
            [self.time_step_rank, self.time_step_rank + self.ssm_state_size],
            axis=-1,
        )
        time_step, ssm_b, ssm_c = Mamba1Mixer._maybe_rms_norm_params(self, time_step, ssm_b, ssm_c)

        discrete_time_step = jax.nn.softplus(checkpoint_name(self.dt_proj(time_step), name="ssm_dt_proj"))

        hidden_states_t = jnp.swapaxes(hidden_states, 1, 2)
        gate_t = jnp.swapaxes(gate, 1, 2)
        hidden_states_t = apply_logical_sharding(
            hidden_states_t,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        ssm_kwargs: dict[str, tp.Any] = {
            "use_associative_scan": bool(getattr(self.config, "use_associative_scan", True)),
        }
        if hasattr(self.config, "use_mambapy"):
            ssm_kwargs["use_mambapy"] = bool(self.config.use_mambapy)

        ssm_output = self.ssm_op(
            hidden_states=hidden_states_t,
            A=self.A_log.value,
            B=ssm_b,
            C=ssm_c,
            D=self.D.value,
            discrete_time_step=discrete_time_step,
            gate=gate_t,
            ssm_state=ssm_state,
            segment_ids=segment_ids,
            activation=self.activation,
            **ssm_kwargs,
        )

        scan_output_t = ssm_output.attention_outputs
        if cache_view is not None:
            next_state = ssm_output.ssm_state.astype(dtype) if ssm_state_float32 else ssm_output.ssm_state
            cache_view = cache_view.replace(recurrent_state=next_state)

        scan_output_t = apply_logical_sharding(
            scan_output_t,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        contextualized_states = checkpoint_name(self.out_proj(scan_output_t), name="ssm_output_proj")
        contextualized_states = apply_logical_sharding(
            contextualized_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return tp.cast(Array, contextualized_states), cache_view


class Mamba2Mixer(spx.Module):
    """Shared Mamba-2 (SSD) selective state-space mixer for ``mamba2``, ``falcon_h1``, and ``nemotron_h``.

    Preserves exact HF parameter names (``conv1d``, ``in_proj``, ``out_proj``,
    ``dt_bias``, ``A_log``, ``D``, and optional ``norm``), supports muP input
    and projection scaling (Falcon-H1), caches both ``self.ssm_op`` and
    ``self.ragged_conv_op`` (``requires_cache=False``) once in ``__init__``,
    and unifies packed-slot eSurge execution across all three families.
    """

    esurge_recurrent_slot_contract: tp.ClassVar[str] = "slots"

    def __init__(
        self,
        config: EasyDeLBaseConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        hidden_size: int | None = None,
        num_heads: int | None = None,
        head_dim: int | None = None,
        intermediate_size: int | None = None,
        ssm_state_size: int | None = None,
        n_groups: int | None = None,
        conv_kernel_size: int | None = None,
        chunk_size: int | None = None,
        use_conv_bias: bool | None = None,
        use_bias: bool | None = None,
        out_proj_bias: bool | None = None,
        hidden_act: str | None = None,
        layer_norm_epsilon: float | None = None,
        use_gated_rmsnorm: bool = True,
        norm_before_gate: bool = False,
        norm_n_groups: int | None = None,
        norm_rms_norm: bool = True,
        norm_dtype: jnp.dtype | None = None,
        a_log_init: tp.Literal["s4d_real", "zeros"] = "s4d_real",
        time_step_min: float | None = None,
        time_step_max: float | None = None,
        time_step_floor: float | None = None,
        time_step_limit: tuple[float, float] | None = None,
        use_config_time_step_limit: bool = True,
        rescale_prenorm_residual: bool | None = None,
        ssm_in_multiplier: float = 1.0,
        ssm_multipliers: tp.Sequence[float] | None = None,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize the Mamba-2 SSD mixer.

        Args:
            config: Model configuration.
            layer_idx: Zero-based layer index in the decoder stack.
            dtype: Activation compute dtype. Defaults to ``jnp.bfloat16``.
            param_dtype: Parameter storage dtype. Defaults to ``jnp.bfloat16``.
            precision: JAX matmul/conv precision hint. Defaults to ``None``.
            hidden_size: Optional model hidden width override (defaults to ``config.hidden_size``).
            num_heads: Optional SSM head count override.
            head_dim: Optional SSM per-head dimension override.
            intermediate_size: Optional expanded SSM channel width override
                (defaults to ``num_heads * head_dim``).
            ssm_state_size: Optional SSM state dimension override.
            n_groups: Optional ``B``/``C`` group count override.
            conv_kernel_size: Optional causal conv width override.
            chunk_size: Optional SSD chunk size override.
            use_conv_bias: Optional conv1d bias flag override.
            use_bias: Optional ``in_proj`` bias flag override.
            out_proj_bias: Optional ``out_proj`` bias flag override (defaults to ``use_bias``;
                Falcon-H1 passes ``config.projectors_bias``).
            hidden_act: Optional activation name override (e.g. Nemotron-H's ``mamba_hidden_act``).
            layer_norm_epsilon: Optional gated norm epsilon override.
            use_gated_rmsnorm: Whether to allocate and apply ``self.norm`` (:class:`RMSNormGated`).
                When ``False``, output gating falls back to ``y * silu(gate)``.
            norm_before_gate: Passed to :class:`RMSNormGated`.
            norm_n_groups: Group count for :class:`RMSNormGated` (defaults to ``n_groups``;
                Mamba-2 passes ``1`` for ungrouped norm).
            norm_rms_norm: Passed to :class:`RMSNormGated` (``True`` = RMSNorm, ``False`` = LayerNorm).
            norm_dtype: Optional compute dtype for :class:`RMSNormGated` (defaults to ``dtype``).
            a_log_init: ``"s4d_real"`` (``log(1 .. num_heads)``, Mamba-2 & Nemotron-H) or
                ``"zeros"`` (Falcon-H1).
            time_step_min: Lower bound for log-uniform ``dt_bias`` init.
            time_step_max: Upper bound for log-uniform ``dt_bias`` init.
            time_step_floor: Optional floor clamped before inverse softplus on ``dt_bias``.
            time_step_limit: Optional ``(min, max)`` runtime clip on ``dt``.
            use_config_time_step_limit: When ``True`` (default) and ``time_step_limit`` is ``None``,
                reads ``getattr(config, "time_step_limit", None)``.
            rescale_prenorm_residual: Override for ``out_proj`` residual init scaling.
            ssm_in_multiplier: Scalar muP multiplier applied to ``hidden_states`` before ``in_proj``
                (Falcon-H1). Defaults to ``1.0``.
            ssm_multipliers: Optional 5-element muP multiplier sequence ``(z, x, B, C, dt)`` applied
                to ``in_proj`` outputs (Falcon-H1).
            rngs: SpecTrax random number generators.

        Raises:
            ValueError: If geometry invariants or time-step bounds are invalid.
        """
        from easydel.infra.utils import ACT2FN, ArrayParam
        from easydel.operations import OperationMetadata, OperationRegistry

        if a_log_init not in ("s4d_real", "zeros"):
            raise ValueError(f"a_log_init must be 's4d_real' or 'zeros', got {a_log_init!r}.")

        self.config = config
        self.layer_idx = int(layer_idx)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.hidden_size = int(config.hidden_size if hidden_size is None else hidden_size)
        self.num_heads = int(
            num_heads
            if num_heads is not None
            else getattr(
                config,
                "num_heads",
                getattr(config, "mamba_n_heads", getattr(config, "mamba_num_heads", 0)),
            )
        )
        self.head_dim = int(
            head_dim
            if head_dim is not None
            else getattr(
                config,
                "head_dim",
                getattr(config, "mamba_d_head", getattr(config, "mamba_head_dim", 0)),
            )
        )
        self.ssm_state_size = int(
            ssm_state_size
            if ssm_state_size is not None
            else getattr(config, "state_size", getattr(config, "mamba_d_state", getattr(config, "ssm_state_size", 0)))
        )
        self.n_groups = int(
            n_groups if n_groups is not None else getattr(config, "n_groups", getattr(config, "mamba_n_groups", 1))
        )
        self.conv_kernel_size = int(
            conv_kernel_size
            if conv_kernel_size is not None
            else getattr(config, "conv_kernel", getattr(config, "mamba_d_conv", 4))
        )
        self.chunk_size = int(
            chunk_size
            if chunk_size is not None
            else getattr(config, "chunk_size", getattr(config, "mamba_chunk_size", 256))
        )
        self.intermediate_size = int(
            intermediate_size if intermediate_size is not None else self.num_heads * self.head_dim
        )

        if self.n_groups <= 0 or self.num_heads % self.n_groups != 0:
            raise ValueError(
                f"Expected num_heads ({self.num_heads}) to be divisible by positive n_groups ({self.n_groups})."
            )
        if self.intermediate_size != self.num_heads * self.head_dim:
            raise ValueError(
                f"Expected intermediate_size ({self.intermediate_size}) == num_heads * head_dim "
                f"({self.num_heads * self.head_dim})."
            )

        self.use_conv_bias = bool(
            use_conv_bias
            if use_conv_bias is not None
            else getattr(config, "use_conv_bias", getattr(config, "mamba_conv_bias", True))
        )
        self.use_bias = bool(
            use_bias if use_bias is not None else getattr(config, "use_bias", getattr(config, "mamba_proj_bias", False))
        )
        resolved_out_bias = self.use_bias if out_proj_bias is None else bool(out_proj_bias)

        act_name = hidden_act if hidden_act is not None else getattr(config, "mamba_hidden_act", config.hidden_act)
        self.activation = act_name
        self.act = ACT2FN[act_name]

        self.layer_norm_epsilon = float(
            layer_norm_epsilon
            if layer_norm_epsilon is not None
            else getattr(config, "layer_norm_epsilon", getattr(config, "rms_norm_eps", 1e-5))
        )
        self.use_gated_rmsnorm = bool(use_gated_rmsnorm)
        self.norm_before_gate = bool(norm_before_gate)
        self.a_log_init = a_log_init

        self.time_step_min = float(getattr(config, "time_step_min", 0.001) if time_step_min is None else time_step_min)
        self.time_step_max = float(getattr(config, "time_step_max", 0.1) if time_step_max is None else time_step_max)
        if not 0.0 < self.time_step_min <= self.time_step_max:
            raise ValueError(
                f"Expected 0 < time_step_min <= time_step_max, got ({self.time_step_min}, {self.time_step_max})."
            )
        self.time_step_floor: float | None = (
            getattr(config, "time_step_floor", None) if time_step_floor is None else float(time_step_floor)
        )
        resolved_limit = (
            time_step_limit
            if time_step_limit is not None
            else (getattr(config, "time_step_limit", None) if use_config_time_step_limit else None)
        )
        self.time_step_limit: tuple[float, float] | None = (
            None if resolved_limit is None else (float(resolved_limit[0]), float(resolved_limit[1]))
        )

        self.ssm_in_multiplier = float(ssm_in_multiplier)
        self.ssm_multipliers: tuple[float, ...] | None = (
            None if ssm_multipliers is None else tuple(float(v) for v in ssm_multipliers)
        )
        if self.ssm_multipliers is not None and len(self.ssm_multipliers) != 5:
            raise ValueError(f"ssm_multipliers must have length 5, got {len(self.ssm_multipliers)}.")

        self.conv_dim = self.intermediate_size + 2 * self.n_groups * self.ssm_state_size
        self.conv1d = ChannelMajorConv1D(
            features=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            stride=1,
            padding=self.conv_kernel_size - 1,
            use_bias=self.use_conv_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        projection_size = self.intermediate_size + self.conv_dim + self.num_heads
        self.in_proj = ColumnParallelLinear(
            self.hidden_size,
            projection_size,
            use_bias=self.use_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        replicated = sharding_for_layout(common_types.Replicated)
        self.dt_bias = ArrayParam.bound(
            shape=(self.num_heads,),
            dtype=param_dtype,
            init_method="zeros",
            key=None,
            value=self._initial_dt_bias(rngs.parameters),
            sharding=replicated,
        )
        if self.a_log_init == "s4d_real":
            self.A_log = ArrayParam.bound(
                shape=(self.num_heads,),
                dtype=param_dtype,
                init_method="zeros",
                key=None,
                value=self._initial_a_log(),
                sharding=replicated,
            )
        else:
            self.A_log = ArrayParam.bound(
                shape=(self.num_heads,),
                dtype=param_dtype,
                init_method="zeros",
                key=rngs.parameters,
                sharding=replicated,
            )
        self.D = ArrayParam.bound(
            shape=(self.num_heads,),
            dtype=param_dtype,
            init_method="ones",
            key=rngs.parameters,
            sharding=replicated,
        )

        if self.use_gated_rmsnorm:
            resolved_norm_groups = self.n_groups if norm_n_groups is None else int(norm_n_groups)
            self.norm = RMSNormGated(
                self.intermediate_size,
                eps=self.layer_norm_epsilon,
                dtype=dtype if norm_dtype is None else norm_dtype,
                param_dtype=param_dtype,
                n_groups=resolved_norm_groups,
                norm_before_gate=self.norm_before_gate,
                rms_norm=norm_rms_norm,
                rngs=rngs,
            )

        do_rescale = (
            bool(getattr(config, "rescale_prenorm_residual", False))
            if rescale_prenorm_residual is None
            else bool(rescale_prenorm_residual)
        )
        out_proj_kwargs: dict[str, tp.Any] = {}
        if do_rescale:
            out_proj_kwargs["kernel_init"] = rescaled_residual_init(config.num_hidden_layers)
        self.out_proj = RowParallelLinear(
            self.intermediate_size,
            self.hidden_size,
            use_bias=resolved_out_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            **out_proj_kwargs,
        )

        metadata = OperationMetadata(
            runtime_dtype=dtype,
            runtime_softmax_dtype=jnp.float32,
            base_config=config,
        )
        self.ssm_op = OperationRegistry.create("ssm2", metadata)
        self.ragged_conv_op = OperationRegistry.create("ragged_causal_conv1d", metadata, requires_cache=False)

    def _initial_dt_bias(self, key: Array) -> Array:
        """Sample log-uniform steps in ``[time_step_min, time_step_max]`` and apply inverse softplus."""
        initial_dt = jnp.exp(
            jax.random.uniform(
                key,
                (self.num_heads,),
                dtype=jnp.float32,
                minval=jnp.log(self.time_step_min),
                maxval=jnp.log(self.time_step_max),
            )
        )
        if self.time_step_floor is not None:
            initial_dt = jnp.maximum(initial_dt, self.time_step_floor)
        return (initial_dt + jnp.log(-jnp.expm1(-initial_dt))).astype(self.param_dtype)

    def _initial_a_log(self) -> Array:
        """Compute S4D-real log initialization ``log(1 .. num_heads)``."""
        return jnp.log(jnp.arange(1, self.num_heads + 1, dtype=jnp.float32)).astype(self.param_dtype)

    def resure(self, key: Array, shard_fn: tp.Callable[[Array], Array] | None = None) -> None:
        """Rematerialize ``dt_bias`` (and ``A_log`` for S4D-real init) after ``sequential_init``."""
        dt_bias = self._initial_dt_bias(key)
        self.dt_bias.value = dt_bias if shard_fn is None else shard_fn(dt_bias)
        if self.a_log_init == "s4d_real":
            a_log = self._initial_a_log()
            self.A_log.value = a_log if shard_fn is None else shard_fn(a_log)

    def _apply_output_norm(self, y: Array, gate: Array) -> Array:
        if self.use_gated_rmsnorm and hasattr(self, "norm"):
            return self.norm(y, gate)
        return y * jax.nn.silu(gate.astype(jnp.float32))

    def _can_use_fused_in_proj_split(self, hidden_states: Array) -> bool:
        """Return whether ``self.in_proj`` can run through the concat-free custom VJP."""
        in_proj = self.in_proj
        if type(in_proj) is not ColumnParallelLinear:
            return False
        if getattr(in_proj.forward, "_easydel_auto_remat_wrapped", False):
            return False
        if (
            in_proj.distributed_matmul is not None
            or in_proj.layout is not None
            or in_proj.output_scale != 1.0
            or in_proj.output_dtype is not None
            or in_proj.input_cast_mode != "promote"
        ):
            return False
        if (
            getattr(in_proj, "_spx_pre_hooks", None)
            or getattr(in_proj, "_spx_fwd_hooks", None)
            or getattr(in_proj, "_spx_contexts", None)
            or getattr(in_proj, "_spx_policy", None) is not None
        ):
            return False
        if spx.quantization.rule_for(in_proj, "dot_general") is not None:
            return False
        kernel = in_proj.weight.value
        expected_proj_size = self.intermediate_size + self.conv_dim + self.num_heads
        if not isinstance(kernel, jax.Array) or kernel.shape != (hidden_states.shape[-1], expected_proj_size):
            return False
        if in_proj.use_bias and in_proj.bias is not None:
            bias = in_proj.bias.value
            if not isinstance(bias, jax.Array) or bias.shape != (expected_proj_size,):
                return False
        return True

    def _can_use_split_conv1d(self) -> bool:
        """Return whether ``self.conv1d`` can be safely split across ``(x, B, C)`` channel groups."""
        conv1d = self.conv1d
        if type(conv1d) is not ChannelMajorConv1D:
            return False
        if getattr(conv1d.forward, "_easydel_auto_remat_wrapped", False):
            return False
        if (
            getattr(conv1d, "_spx_pre_hooks", None)
            or getattr(conv1d, "_spx_fwd_hooks", None)
            or getattr(conv1d, "_spx_contexts", None)
            or getattr(conv1d, "_spx_policy", None) is not None
        ):
            return False
        if (
            conv1d.num_spatial_dims != 1
            or conv1d.groups != self.conv_dim
            or conv1d.features != self.conv_dim
            or conv1d.stride != 1
            or conv1d.dilation != 1
            or conv1d.padding != self.conv_kernel_size - 1
        ):
            return False
        weight = conv1d.weight.value
        if not isinstance(weight, jax.Array) or weight.shape != (self.conv_kernel_size, 1, self.conv_dim):
            return False
        if self.use_conv_bias:
            bias = getattr(conv1d, "bias", None)
            if bias is None or not isinstance(bias.value, jax.Array) or bias.value.shape != (self.conv_dim,):
                return False
        return True

    def _run_fused_in_proj_split(
        self,
        hidden_states: Array,
        split_sizes: tuple[int, ...],
    ) -> tuple[Array, ...]:
        """Run dense ``self.in_proj`` and split its output using the concat-free custom VJP."""
        in_proj = self.in_proj
        kernel = in_proj.weight.value
        bias = in_proj.bias.value if (in_proj.use_bias and in_proj.bias is not None) else None

        if bias is not None:
            inputs_p, kernel_p, bias_p = promote_dtype((hidden_states, kernel, bias), dtype=in_proj.dtype)
        else:
            inputs_p, kernel_p = promote_dtype((hidden_states, kernel), dtype=in_proj.dtype)
            bias_p = None

        dot_dtype = jnp.result_type(inputs_p.dtype, kernel_p.dtype)
        if inputs_p.dtype != dot_dtype:
            inputs_p = inputs_p.astype(dot_dtype)
        if kernel_p.dtype != dot_dtype:
            kernel_p = kernel_p.astype(dot_dtype)

        precision = tuple(in_proj.precision) if isinstance(in_proj.precision, list) else in_proj.precision
        bias_dtype = bias_p.dtype if bias_p is not None else None
        out_features = sum(split_sizes)
        with jax.named_scope(f"easydel/linear/{type(in_proj).__name__}/in{in_proj.in_features}/out{out_features}"):
            parts = _in_proj_and_split(inputs_p, kernel_p, bias_p, split_sizes, precision, bias_dtype)
        return tuple(checkpoint_name(part, name="ssm_input_proj") for part in parts)

    def _apply_mup_multipliers_5way(
        self,
        gate: Array,
        x_raw: Array,
        b_raw: Array,
        c_raw: Array,
        dt: Array,
    ) -> tuple[Array, Array, Array, Array, Array]:
        assert self.ssm_multipliers is not None
        m0, m1, m2, m3, m4 = (float(v) for v in self.ssm_multipliers)
        if m0 != 1.0:
            gate = gate * jnp.asarray(m0, dtype=jnp.float32).astype(gate.dtype)
        if m1 != 1.0:
            x_raw = x_raw * jnp.asarray(m1, dtype=jnp.float32).astype(x_raw.dtype)
        if m2 != 1.0:
            b_raw = b_raw * jnp.asarray(m2, dtype=jnp.float32).astype(b_raw.dtype)
        if m3 != 1.0:
            c_raw = c_raw * jnp.asarray(m3, dtype=jnp.float32).astype(c_raw.dtype)
        if m4 != 1.0:
            dt = dt * jnp.asarray(m4, dtype=jnp.float32).astype(dt.dtype)
        return gate, x_raw, b_raw, c_raw, dt

    def _apply_mup_multipliers_3way(
        self,
        gate: Array,
        hidden_states_b_c: Array,
        dt: Array,
    ) -> tuple[Array, Array, Array]:
        assert self.ssm_multipliers is not None
        m0, m1, m2, m3, m4 = (float(v) for v in self.ssm_multipliers)
        if m0 != 1.0:
            gate = gate * jnp.asarray(m0, dtype=jnp.float32).astype(gate.dtype)
        if m1 != 1.0 or m2 != 1.0 or m3 != 1.0:
            if m1 == m2 == m3:
                hidden_states_b_c = hidden_states_b_c * jnp.asarray(m1, dtype=jnp.float32).astype(
                    hidden_states_b_c.dtype
                )
            else:
                mup_vector = compute_mamba2_mup_vector(
                    intermediate_size=self.intermediate_size,
                    n_groups=self.n_groups,
                    ssm_state_size=self.ssm_state_size,
                    num_heads=self.num_heads,
                    ssm_multipliers=self.ssm_multipliers,
                ).astype(hidden_states_b_c.dtype)
                hidden_states_b_c = (
                    hidden_states_b_c * mup_vector[:, :, self.intermediate_size : self.intermediate_size + self.conv_dim]
                )
        if m4 != 1.0:
            dt = dt * jnp.asarray(m4, dtype=jnp.float32).astype(dt.dtype)
        return gate, hidden_states_b_c, dt

    def _resolve_fused_conv_sharding(
        self,
        sample_input: Array,
        *,
        batch_size: int,
        want_state: bool,
    ) -> tuple[tp.Any, tuple[tp.Any, ...] | None, tp.Any]:
        """Resolve optional batch-sharded ``shard_map`` specs for GPU ``causal_conv1d``."""
        from jax.sharding import PartitionSpec

        from easydel.infra.sharding import mesh_axis_size, resolve_stage_mesh

        conv_mesh = None
        conv_in_specs = None
        conv_out_specs = None
        raw_mesh = getattr(self.config, "mesh", None)
        if raw_mesh is not None:
            stage_mesh = resolve_stage_mesh(raw_mesh, arr=sample_input)
            jax_mesh = getattr(stage_mesh, "jax_mesh", stage_mesh)
            if jax_mesh is not None and getattr(jax_mesh, "size", 1) > 1:
                resolver = getattr(self.config, "runtime_sharding_resolver", None)
                b_ax = None
                if resolver is not None:
                    h_spec = resolver.with_mesh(stage_mesh).resolve(
                        dynamic_axes=common_types.HiddenStateSharding,
                        shape=sample_input.shape,
                    )
                    cand_b_ax = h_spec[0] if len(h_spec) == 3 else None
                    b_size = int(mesh_axis_size(stage_mesh, cand_b_ax))
                    if b_size > 1 and batch_size % b_size == 0:
                        b_ax = cand_b_ax
                if b_ax is not None:
                    conv_mesh = jax_mesh
                    conv_in_specs = (
                        PartitionSpec(b_ax, None, None),
                        PartitionSpec(None, None),
                        PartitionSpec(None),
                        PartitionSpec(b_ax, None, None),
                        PartitionSpec(b_ax, None),
                    )
                    conv_out_specs = (
                        (PartitionSpec(b_ax, None, None), PartitionSpec(b_ax, None, None))
                        if want_state
                        else PartitionSpec(b_ax, None, None)
                    )
        return conv_mesh, conv_in_specs, conv_out_specs

    def _run_split_conv1d(
        self,
        x_raw: Array,
        b_raw: Array,
        c_raw: Array,
        *,
        batch_size: int,
        seq_len: int,
        dtype: jnp.dtype,
        is_gpu: bool,
        segment_ids: Array | None,
    ) -> tuple[Array, Array, Array]:
        """Run channel-independent depthwise causal conv1d separately on ``(x_raw, b_raw, c_raw)``."""
        inter = self.intermediate_size
        groups_state = self.n_groups * self.ssm_state_size
        segments = (
            (0, inter, x_raw),
            (inter, inter + groups_state, b_raw),
            (inter + groups_state, self.conv_dim, c_raw),
        )
        _, conv_sp_axis, _, _ = resolve_sp_halo_context(
            x_raw,
            seq_len,
            self.conv_kernel_size - 1,
            seq_dim=1,
            sp_axis=self.conv1d.sequence_axis_name,
        )
        use_fused_conv = (
            is_gpu
            and conv_sp_axis is None
            and self.activation in ("silu", "swish")
            and dtype in (jnp.bfloat16, jnp.float16, jnp.float32)
        )
        if use_fused_conv:
            from ejkernel.modules import causal_conv1d

            kernel_all = jnp.asarray(self.conv1d.weight.value)[:, 0, :].T
            bias_all = self.conv1d.bias.value if self.use_conv_bias else None
            conv_mesh, conv_in_specs, conv_out_specs = self._resolve_fused_conv_sharding(
                x_raw,
                batch_size=batch_size,
                want_state=False,
            )
            conv_parts: list[Array] = []
            for start, end, seg_in in segments:
                seg_out = causal_conv1d(
                    seg_in,
                    kernel_all[start:end],
                    bias_all[start:end] if bias_all is not None else None,
                    None,
                    segment_ids,
                    activation=self.activation,
                    return_conv_state=False,
                    mesh=conv_mesh,
                    in_specs=conv_in_specs,
                    out_specs=conv_out_specs,
                )
                conv_parts.append(seg_out.astype(dtype))
            return conv_parts[0], conv_parts[1], conv_parts[2]

        if segment_ids is None:
            conv_dtype = self.conv1d.dtype
            if conv_sp_axis is not None:
                weight_all = self.conv1d.weight.value
                bias_all = self.conv1d.bias.value if self.use_conv_bias else None
                accum_dtype = jnp.promote_types(conv_dtype, jnp.float32)
                conv_parts = []
                for start, end, seg_in in segments:
                    seg_out = causal_depthwise_conv1d_sp(
                        seg_in,
                        weight_all[:, :, start:end],
                        seq_dim=1,
                        bias=bias_all[start:end] if bias_all is not None else None,
                        compute_dtype=conv_dtype,
                        accum_dtype=accum_dtype,
                        output_dtype=seg_in.dtype,
                        sp_axis=self.conv1d.sequence_axis_name,
                    )
                    conv_parts.append(self.act(seg_out).astype(dtype))
                return conv_parts[0], conv_parts[1], conv_parts[2]

            from easydel.operations import resolve_operation

            conv_op = resolve_operation("causal_conv1d", runtime_dtype=conv_dtype)
            kernel_all = self.conv1d.weight.value[:, 0, :].T.astype(conv_dtype)
            bias_all = self.conv1d.bias.value.astype(conv_dtype) if self.use_conv_bias else None
            conv_parts = []
            for start, end, seg_in in segments:
                seg_out = conv_op(
                    seg_in.astype(conv_dtype),
                    kernel_all[start:end],
                    bias=bias_all[start:end] if bias_all is not None else None,
                    dilation=1,
                    precision=self.conv1d.precision,
                )
                conv_parts.append(self.act(seg_out.astype(seg_in.dtype)).astype(dtype))
            return conv_parts[0], conv_parts[1], conv_parts[2]

        kernel_all = jnp.asarray(self.conv1d.weight.value).squeeze(1).T
        bias_all = self.conv1d.bias.value if self.use_conv_bias else None
        conv_parts = []
        for start, end, seg_in in segments:
            seg_out, _ = segmented_depthwise_causal_conv1d(
                seg_in,
                kernel_all[start:end],
                segment_ids,
                bias=bias_all[start:end] if bias_all is not None else None,
                initial_state=None,
                activation=self.act,
                output_dtype=dtype,
            )
            conv_parts.append(seg_out)
        return conv_parts[0], conv_parts[1], conv_parts[2]

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None = None,
        cache_view: tp.Any = None,
        cache_metadata: tp.Any = None,
        *,
        attention_mask: Array | None = None,
        segment_ids: Array | None = None,
    ) -> tuple[Array, tp.Any]:
        """Run the Mamba-2 SSD mixer over training, cached decode/prefill, or packed eSurge inputs."""
        dtype = hidden_states.dtype
        batch_size, seq_len, _ = hidden_states.shape

        q_mask: Array | None = None
        if mask_info is not None:
            if not getattr(mask_info, "all_valid", False):
                q_mask = tp.cast("Array | None", mask_info.q_attention_mask)
                if q_mask is not None and q_mask.shape[1] != seq_len:
                    q_mask = q_mask[:, :seq_len]
            if segment_ids is None:
                segment_ids = packed_segment_ids_from_mask_info(mask_info, seq_len)
        elif (
            attention_mask is not None
            and attention_mask.shape[0] == batch_size
            and attention_mask.shape[1] == seq_len
            and seq_len > 1
        ):
            q_mask = attention_mask

        hidden_states = apply_mask_to_padding_states(hidden_states, q_mask)
        if self.ssm_in_multiplier != 1.0:
            hidden_states = hidden_states * self.ssm_in_multiplier

        packed = _resolve_packed_metadata(cache_view, cache_metadata, batch_size)
        if packed is not None:
            from easydel.infra.sharding import inference_mode_single_token_rows
            from easydel.utils.helpers import check_bool_flag

            projected_states = checkpoint_name(self.in_proj(hidden_states), name="ssm_input_proj")
            if self.ssm_multipliers is not None:
                mup_vector = compute_mamba2_mup_vector(
                    intermediate_size=self.intermediate_size,
                    n_groups=self.n_groups,
                    ssm_state_size=self.ssm_state_size,
                    num_heads=self.num_heads,
                    ssm_multipliers=self.ssm_multipliers,
                ).astype(projected_states.dtype)
                projected_states = projected_states * mup_vector

            extra = projected_states.shape[-1] - self.intermediate_size - self.conv_dim - self.num_heads

            (
                num_pool_slots,
                num_rows,
                distribution,
                num_valid_seqs,
                effective_qsl,
                row_slots,
                slot_ok,
                safe_slots,
            ) = packed
            conv_states = cache_view.conv_state
            ssm_states = cache_view.recurrent_state
            ssm_state_dtype = ssm_states.dtype
            is_decode_packed = bool(inference_mode_single_token_rows())

            def _can_run_local_gpu_ragged_ssm2() -> bool:
                from jax._src.interpreters import ad, batching

                for arr in (projected_states, conv_states, ssm_states, self.A_log.value, self.D.value):
                    if isinstance(arr, (batching.BatchTracer, ad.JVPTracer)):
                        return False
                ambient = jax.sharding.get_abstract_mesh()
                if not ambient.empty and ambient.manual_axes:
                    if any(int(ambient.shape[nm]) > 1 for nm in ambient.axis_names if nm not in ambient.manual_axes):
                        return False
                    return True
                if not ambient.empty and int(getattr(ambient, "size", 1)) > 1:
                    return False
                stage_mesh = spx.get_current_stage_mesh(spx.get_incontext_mesh(raise_error=False), raise_error=False)
                if stage_mesh is not None and int(getattr(stage_mesh, "size", 1)) > 1:
                    return False
                cfg_mesh = getattr(self.config, "mesh", None)
                if cfg_mesh is not None and int(getattr(getattr(cfg_mesh, "jax_mesh", cfg_mesh), "size", 1)) > 1:
                    return False
                for arr in (projected_states, conv_states, ssm_states):
                    sh = getattr(arr, "sharding", None) or getattr(getattr(arr, "aval", None), "sharding", None)
                    if sh is not None and int(getattr(getattr(sh, "mesh", None), "size", 1)) > 1:
                        return False
                    if sh is not None and int(getattr(sh, "num_devices", 1)) > 1:
                        return False
                return True

            if (
                jax.default_backend() == "gpu"
                and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
                and self.activation in ("silu", "swish")
                and dtype in (jnp.bfloat16, jnp.float16, jnp.float32)
                and _can_run_local_gpu_ragged_ssm2()
            ):
                from ejkernel.modules.operations.ragged_ssm2 import ragged_ssm2

                # Zero-copy (d_conv, conv_dim) view avoids a 23x wrapped_transpose per step.
                conv_weight = jnp.asarray(self.conv1d.weight.value)[:, 0, :]
                conv_bias = jnp.asarray(self.conv1d.bias.value) if self.use_conv_bias else None
                dist_eff = distribution.at[2].set(num_valid_seqs)
                fuse_rms_norm = bool(self.use_gated_rmsnorm and hasattr(self, "norm") and self.norm.rms_norm)
                fuse_plain_gate = not self.use_gated_rmsnorm

                if q_mask is None and (fuse_rms_norm or fuse_plain_gate):
                    # Zero-copy packed in_proj indexing avoids 69x loop_slice_fusion per step.
                    d_mlp = (extra // 2) if extra > 0 else 0
                    gate_off = 2 * d_mlp
                    conv_off = gate_off + self.intermediate_size
                    dt_off = conv_off + self.conv_dim
                    if fuse_rms_norm:
                        fused_norm_w = self.norm.weight.value
                        fused_norm_eps = float(self.norm.eps)
                        fused_norm_groups = int(self.norm.n_groups)
                        fused_norm_before = bool(self.norm.norm_before_gate)
                    else:
                        fused_norm_w = None
                        fused_norm_eps = float(self.layer_norm_epsilon)
                        fused_norm_groups = int(self.n_groups)
                        fused_norm_before = False
                    y_flat, updated_conv_states, updated_ssm_states = ragged_ssm2(
                        None,
                        None,
                        None,
                        conv_states,
                        ssm_states,
                        conv_weight,
                        conv_bias,
                        self.A_log.value,
                        self.D.value,
                        self.dt_bias.value,
                        fused_norm_w,
                        effective_qsl,
                        row_slots,
                        dist_eff,
                        n_groups=self.n_groups,
                        head_dim=self.head_dim,
                        ssm_state_size=self.ssm_state_size,
                        d_conv=self.conv_kernel_size,
                        time_step_limit=self.time_step_limit,
                        norm_eps=fused_norm_eps,
                        norm_n_groups=fused_norm_groups,
                        norm_before_gate=fused_norm_before,
                        is_decode=is_decode_packed,
                        chunk_size=min(int(self.chunk_size), 64),
                        projected_in_proj=projected_states[0],
                        proj_offsets=(gate_off, conv_off, dt_off),
                    )
                    scan_output = y_flat.reshape(1, seq_len, self.intermediate_size)
                else:
                    if extra > 0:
                        d_mlp = extra // 2
                        _, _, gate, hidden_states_b_c, dt = jnp.split(
                            projected_states,
                            [
                                d_mlp,
                                2 * d_mlp,
                                2 * d_mlp + self.intermediate_size,
                                2 * d_mlp + self.intermediate_size + self.conv_dim,
                            ],
                            axis=-1,
                        )
                    else:
                        gate, hidden_states_b_c, dt = jnp.split(
                            projected_states,
                            [self.intermediate_size, self.intermediate_size + self.conv_dim],
                            axis=-1,
                        )
                    if q_mask is not None:
                        gate = apply_mask_to_padding_states(gate, q_mask)
                        hidden_states_b_c = apply_mask_to_padding_states(hidden_states_b_c, q_mask)

                    if fuse_rms_norm:
                        fused_gate = gate[0]
                        fused_norm_w = self.norm.weight.value
                        fused_norm_eps = float(self.norm.eps)
                        fused_norm_groups = int(self.norm.n_groups)
                        fused_norm_before = bool(self.norm.norm_before_gate)
                    elif fuse_plain_gate:
                        fused_gate = gate[0]
                        fused_norm_w = None
                        fused_norm_eps = float(self.layer_norm_epsilon)
                        fused_norm_groups = int(self.n_groups)
                        fused_norm_before = False
                    else:
                        fused_gate = None
                        fused_norm_w = None
                        fused_norm_eps = float(self.layer_norm_epsilon)
                        fused_norm_groups = int(self.n_groups)
                        fused_norm_before = False

                    y_flat, updated_conv_states, updated_ssm_states = ragged_ssm2(
                        hidden_states_b_c[0],
                        dt[0],
                        fused_gate,
                        conv_states,
                        ssm_states,
                        conv_weight,
                        conv_bias,
                        self.A_log.value,
                        self.D.value,
                        self.dt_bias.value,
                        fused_norm_w,
                        effective_qsl,
                        row_slots,
                        dist_eff,
                        n_groups=self.n_groups,
                        head_dim=self.head_dim,
                        ssm_state_size=self.ssm_state_size,
                        d_conv=self.conv_kernel_size,
                        time_step_limit=self.time_step_limit,
                        norm_eps=fused_norm_eps,
                        norm_n_groups=fused_norm_groups,
                        norm_before_gate=fused_norm_before,
                        is_decode=is_decode_packed,
                        chunk_size=min(int(self.chunk_size), 64),
                    )
                    y_reshaped = y_flat.reshape(1, seq_len, self.intermediate_size)
                    scan_output = (
                        y_reshaped if (fuse_rms_norm or fuse_plain_gate) else self._apply_output_norm(y_reshaped, gate)
                    )
                updated_cache_view = cache_view.replace(
                    conv_state=updated_conv_states,
                    recurrent_state=updated_ssm_states,
                )
                scan_output = apply_logical_sharding(
                    scan_output,
                    dynamic_axes=common_types.HiddenStateSharding,
                    partition_manager=self.config.runtime_sharding_resolver,
                )
                contextualized_states = checkpoint_name(self.out_proj(scan_output.astype(dtype)), name="ssm_output_proj")
                contextualized_states = apply_logical_sharding(
                    contextualized_states,
                    dynamic_axes=common_types.HiddenStateSharding,
                    partition_manager=self.config.runtime_sharding_resolver,
                )
                return tp.cast(Array, contextualized_states), updated_cache_view

            if extra > 0:
                d_mlp = extra // 2
                _, _, gate, hidden_states_b_c, dt = jnp.split(
                    projected_states,
                    [
                        d_mlp,
                        2 * d_mlp,
                        2 * d_mlp + self.intermediate_size,
                        2 * d_mlp + self.intermediate_size + self.conv_dim,
                    ],
                    axis=-1,
                )
            else:
                gate, hidden_states_b_c, dt = jnp.split(
                    projected_states,
                    [self.intermediate_size, self.intermediate_size + self.conv_dim],
                    axis=-1,
                )

            if q_mask is not None:
                gate = apply_mask_to_padding_states(gate, q_mask)
                hidden_states_b_c = apply_mask_to_padding_states(hidden_states_b_c, q_mask)

            from easydel.layers.compressed_window import grid_to_tokens, packed_row_of_token, tokens_to_grid
            from easydel.operations.kernels.ssm2 import packed_ssm2_fwd

            width = 1 if is_decode_packed else seq_len

            conv_out_flat, updated_conv_states, token_index, token_valid = _run_packed_conv1d(
                self.ragged_conv_op,
                self.conv1d,
                hidden_states_b_c[0],
                conv_states,
                effective_qsl,
                row_slots,
                distribution,
                num_valid_seqs,
                d_conv=self.conv_kernel_size,
                activation=self.activation,
                act_fn=self.act,
                use_conv_bias=self.use_conv_bias,
                output_dtype=jnp.float32,
            )

            token_rows = packed_row_of_token(effective_qsl, token_index, max_row=num_rows - 1)
            token_cols = token_index - effective_qsl[token_rows]
            token_slot_ok = token_valid & (token_rows < num_valid_seqs) & (token_cols >= 0) & (token_cols < width)
            scatter_rows = jnp.where(token_slot_ok, token_rows, num_rows)
            scatter_cols = jnp.where(token_slot_ok, token_cols, 0)

            def _grid(x: Array) -> Array:
                return tokens_to_grid(x, scatter_rows, scatter_cols, num_rows, width)

            valid_grid = _grid(token_slot_ok)
            groups_state = self.n_groups * self.ssm_state_size
            x_flat = conv_out_flat[:, : self.intermediate_size].reshape(seq_len, self.num_heads, self.head_dim)
            b_flat = conv_out_flat[:, self.intermediate_size : self.intermediate_size + groups_state].reshape(
                seq_len, self.n_groups, self.ssm_state_size
            )
            c_flat = conv_out_flat[:, self.intermediate_size + groups_state :].reshape(
                seq_len, self.n_groups, self.ssm_state_size
            )
            dt_flat = jax.nn.softplus(dt[0].astype(jnp.float32) + self.dt_bias.value.astype(jnp.float32))
            if self.time_step_limit is not None:
                dt_flat = jnp.clip(dt_flat, self.time_step_limit[0], self.time_step_limit[1])
            dt_flat = jnp.where(token_slot_ok[:, None], dt_flat, 0.0)

            x_grid = _grid(x_flat)
            b_grid = _grid(b_flat)
            c_grid = _grid(c_flat)
            dt_grid = _grid(dt_flat)

            row_ssm_states = jnp.where(
                slot_ok[:, None, None, None],
                ssm_states[safe_slots],
                jnp.zeros((), dtype=ssm_state_dtype),
            ).astype(jnp.float32)

            y_grid, new_row_ssm_states = packed_ssm2_fwd(
                x_grid,
                -jnp.exp(self.A_log.value.astype(jnp.float32)),
                b_grid,
                c_grid,
                self.D.value.astype(jnp.float32),
                dt_grid,
                valid_grid,
                row_ssm_states,
                self.n_groups,
            )
            y_grid = y_grid.reshape(num_rows, width, self.intermediate_size)
            token_outputs = grid_to_tokens(y_grid.swapaxes(0, 1), scatter_rows, scatter_cols, num_rows)
            token_outputs = jnp.where(token_slot_ok[:, None], token_outputs, 0.0)

            updated_ssm_states = _scatter_packed_ssm_states(
                ssm_states,
                new_row_ssm_states,
                effective_qsl,
                row_slots,
                slot_ok,
                num_rows=num_rows,
                num_valid_seqs=num_valid_seqs,
                num_pool_slots=num_pool_slots,
                ssm_state_dtype=ssm_state_dtype,
            )
            y = token_outputs.reshape(1, seq_len, self.intermediate_size)
            updated_cache_view = cache_view.replace(
                conv_state=updated_conv_states,
                recurrent_state=updated_ssm_states,
            )

            scan_output = self._apply_output_norm(y, gate)
            scan_output = apply_logical_sharding(
                scan_output,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
            contextualized_states = checkpoint_name(self.out_proj(scan_output.astype(dtype)), name="ssm_output_proj")
            contextualized_states = apply_logical_sharding(
                contextualized_states,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
            return tp.cast(Array, contextualized_states), updated_cache_view

        groups_state = self.n_groups * self.ssm_state_size
        use_fused_in_proj_split = self._can_use_fused_in_proj_split(hidden_states)
        use_split_conv = (
            cache_view is None and batch_size * seq_len >= _CONV_SPLIT_MIN_TOKENS and self._can_use_split_conv1d()
        )

        x_raw: Array | None = None
        b_raw: Array | None = None
        c_raw: Array | None = None
        hidden_states_b_c: Array | None = None

        if use_fused_in_proj_split:
            if use_split_conv:
                gate, x_raw, b_raw, c_raw, dt = self._run_fused_in_proj_split(
                    hidden_states,
                    (self.intermediate_size, self.intermediate_size, groups_state, groups_state, self.num_heads),
                )
                if self.ssm_multipliers is not None:
                    gate, x_raw, b_raw, c_raw, dt = self._apply_mup_multipliers_5way(gate, x_raw, b_raw, c_raw, dt)
            else:
                gate, hidden_states_b_c, dt = self._run_fused_in_proj_split(
                    hidden_states,
                    (self.intermediate_size, self.conv_dim, self.num_heads),
                )
                if self.ssm_multipliers is not None:
                    gate, hidden_states_b_c, dt = self._apply_mup_multipliers_3way(gate, hidden_states_b_c, dt)
        else:
            projected_states = checkpoint_name(self.in_proj(hidden_states), name="ssm_input_proj")
            if self.ssm_multipliers is not None:
                mup_vector = compute_mamba2_mup_vector(
                    intermediate_size=self.intermediate_size,
                    n_groups=self.n_groups,
                    ssm_state_size=self.ssm_state_size,
                    num_heads=self.num_heads,
                    ssm_multipliers=self.ssm_multipliers,
                ).astype(projected_states.dtype)
                projected_states = projected_states * mup_vector

            extra = projected_states.shape[-1] - self.intermediate_size - self.conv_dim - self.num_heads
            if extra == 0 and use_split_conv:
                gate, x_raw, b_raw, c_raw, dt = jnp.split(
                    projected_states,
                    [
                        self.intermediate_size,
                        2 * self.intermediate_size,
                        2 * self.intermediate_size + groups_state,
                        2 * self.intermediate_size + 2 * groups_state,
                    ],
                    axis=-1,
                )
            else:
                use_split_conv = False
                if extra > 0:
                    d_mlp = extra // 2
                    _, _, gate, hidden_states_b_c, dt = jnp.split(
                        projected_states,
                        [
                            d_mlp,
                            2 * d_mlp,
                            2 * d_mlp + self.intermediate_size,
                            2 * d_mlp + self.intermediate_size + self.conv_dim,
                        ],
                        axis=-1,
                    )
                else:
                    gate, hidden_states_b_c, dt = jnp.split(
                        projected_states,
                        [self.intermediate_size, self.intermediate_size + self.conv_dim],
                        axis=-1,
                    )

        updated_cache_view = cache_view
        is_gpu = jax.default_backend() == "gpu"

        if use_split_conv:
            assert x_raw is not None and b_raw is not None and c_raw is not None
            if q_mask is not None:
                gate = apply_mask_to_padding_states(gate, q_mask)
                x_raw = apply_mask_to_padding_states(x_raw, q_mask)
                b_raw = apply_mask_to_padding_states(b_raw, q_mask)
                c_raw = apply_mask_to_padding_states(c_raw, q_mask)
            x, ssm_b, ssm_c = self._run_split_conv1d(
                x_raw,
                b_raw,
                c_raw,
                batch_size=batch_size,
                seq_len=seq_len,
                dtype=dtype,
                is_gpu=is_gpu,
                segment_ids=segment_ids,
            )
            if q_mask is not None:
                x = apply_mask_to_padding_states(x, q_mask)
                ssm_b = apply_mask_to_padding_states(ssm_b, q_mask)
                ssm_c = apply_mask_to_padding_states(ssm_c, q_mask)
            x = checkpoint_name(x, name="ssm_conv_out")
            ssm_b = checkpoint_name(ssm_b, name="ssm_conv_out")
            ssm_c = checkpoint_name(ssm_c, name="ssm_conv_out")
        else:
            assert hidden_states_b_c is not None
            if q_mask is not None:
                gate = apply_mask_to_padding_states(gate, q_mask)
                hidden_states_b_c = apply_mask_to_padding_states(hidden_states_b_c, q_mask)

            initial_conv_state = cache_view.conv_state if cache_view is not None else None
            _, conv_sp_axis, _, _ = resolve_sp_halo_context(
                hidden_states_b_c,
                seq_len,
                self.conv_kernel_size - 1,
                seq_dim=1,
                sp_axis=self.conv1d.sequence_axis_name,
            )
            use_fused_conv = (
                is_gpu
                and conv_sp_axis is None
                and self.activation in ("silu", "swish")
                and dtype in (jnp.bfloat16, jnp.float16, jnp.float32)
            )
            if use_fused_conv:
                from ejkernel.modules import causal_conv1d

                kernel = jnp.asarray(self.conv1d.weight.value)[:, 0, :].T
                conv_bias = self.conv1d.bias.value if self.use_conv_bias else None
                conv_state_in = (
                    initial_conv_state.astype(hidden_states_b_c.dtype) if initial_conv_state is not None else None
                )
                want_state = updated_cache_view is not None
                conv_mesh, conv_in_specs, conv_out_specs = self._resolve_fused_conv_sharding(
                    hidden_states_b_c,
                    batch_size=batch_size,
                    want_state=want_state,
                )
                conv_res = causal_conv1d(
                    hidden_states_b_c,
                    kernel,
                    conv_bias,
                    conv_state_in,
                    segment_ids,
                    activation=self.activation,
                    return_conv_state=want_state,
                    mesh=conv_mesh,
                    in_specs=conv_in_specs,
                    out_specs=conv_out_specs,
                )
                if want_state:
                    conv_out, new_conv_state = conv_res
                else:
                    conv_out = conv_res
                    new_conv_state = None
                conv_out = conv_out.astype(dtype)
            elif segment_ids is None:
                conv_input = hidden_states_b_c.transpose(0, 2, 1)
                if initial_conv_state is None:
                    conv_window = conv_input
                    offset = 0
                else:
                    conv_window = jnp.concatenate((initial_conv_state.astype(conv_input.dtype), conv_input), axis=-1)
                    offset = initial_conv_state.shape[-1]
                conv_out = self.conv1d(conv_window)[..., offset : offset + seq_len]
                conv_out = self.act(conv_out.swapaxes(1, 2)).astype(dtype)
                new_conv_state = jnp.pad(
                    conv_window,
                    ((0, 0), (0, 0), (max(0, self.conv_kernel_size - conv_window.shape[-1]), 0)),
                )[:, :, -self.conv_kernel_size :]
            else:
                kernel = jnp.asarray(self.conv1d.weight.value).squeeze(1).T
                conv_bias = self.conv1d.bias.value if self.use_conv_bias else None
                conv_out, new_conv_state = segmented_depthwise_causal_conv1d(
                    hidden_states_b_c,
                    kernel,
                    segment_ids,
                    bias=conv_bias,
                    initial_state=initial_conv_state,
                    activation=self.act,
                    output_dtype=dtype,
                )
            if updated_cache_view is not None and new_conv_state is not None:
                conv_target_dtype = initial_conv_state.dtype if initial_conv_state is not None else dtype
                updated_cache_view = updated_cache_view.replace(conv_state=new_conv_state.astype(conv_target_dtype))

            if q_mask is not None:
                conv_out = apply_mask_to_padding_states(conv_out, q_mask)
            conv_out = checkpoint_name(conv_out, name="ssm_conv_out")

            x, ssm_b, ssm_c = jnp.split(
                conv_out,
                [self.intermediate_size, self.intermediate_size + groups_state],
                axis=-1,
            )

        ssm_input_dtype = dtype if (is_gpu and dtype in (jnp.bfloat16, jnp.float16)) else jnp.float32
        x = x.reshape(batch_size, seq_len, self.num_heads, self.head_dim).astype(ssm_input_dtype)
        ssm_b = ssm_b.reshape(batch_size, seq_len, self.n_groups, self.ssm_state_size).astype(ssm_input_dtype)
        ssm_c = ssm_c.reshape(batch_size, seq_len, self.n_groups, self.ssm_state_size).astype(ssm_input_dtype)

        x = apply_logical_sharding(
            x,
            dynamic_axes=common_types.AttnQSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        dt = jax.nn.softplus(dt.astype(jnp.float32) + self.dt_bias.value.astype(jnp.float32))
        if self.time_step_limit is not None:
            dt = jnp.clip(dt, self.time_step_limit[0], self.time_step_limit[1])
        if q_mask is not None and seq_len > 1:
            dt = dt * q_mask[:, :, None].astype(dt.dtype)

        if cache_view is not None and cache_view.recurrent_state is not None:
            ssm_state0 = cache_view.recurrent_state.astype(jnp.float32)
            ssm_target_dtype = cache_view.recurrent_state.dtype
        else:
            ssm_state0 = None
            ssm_target_dtype = dtype

        ssm_output = self.ssm_op(
            x=x,
            A=self.A_log.value,
            B=ssm_b,
            C=ssm_c,
            D=self.D.value,
            dt=dt,
            gate=None,
            ssm_state=ssm_state0,
            segment_ids=segment_ids,
            chunk_size=self.chunk_size,
            n_groups=self.n_groups,
            use_gated_rmsnorm=False,
            precision=self.precision,
        )

        y = ssm_output.attention_outputs.reshape(batch_size, seq_len, self.intermediate_size)
        if updated_cache_view is not None:
            updated_cache_view = updated_cache_view.replace(
                recurrent_state=ssm_output.ssm_state.astype(ssm_target_dtype)
            )

        scan_output = checkpoint_name(self._apply_output_norm(y, gate), name="ssm_norm_out")
        scan_output = apply_logical_sharding(
            scan_output,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        contextualized_states = checkpoint_name(self.out_proj(scan_output.astype(dtype)), name="ssm_output_proj")
        contextualized_states = apply_logical_sharding(
            contextualized_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return tp.cast(Array, contextualized_states), updated_cache_view
