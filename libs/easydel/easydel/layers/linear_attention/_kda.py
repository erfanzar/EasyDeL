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

"""Kernel Delta Attention (KDA): linear-attention layer shared by Kimi-Linear and GLM-5-Next."""

import functools
import math
import typing as tp

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.loggings import get_logger
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import PartitionSpec
from jaxtyping import Array, Float
from spectrax import apply_logical_sharding, common_types, nn, with_sharding_constraint

from easydel.axis import resolve_attention_data_parallel_axis
from easydel.caching import KDACacheView, KDAMetadata
from easydel.infra.modeling_outputs import AttentionLayerOutput
from easydel.infra.sequence_packing import packed_segment_ids_from_mask_info
from easydel.infra.sharding import inference_mode_forces_decode, mesh_axis_size
from easydel.infra.utils import ArrayParam
from easydel.layers.linears import (
    ColumnParallelLinear,
    RowParallelLinear,
    gather_shared_input,
    resolve_gather_shared_projection_input,
)
from easydel.layers.norms import RMSNormGated, lowfloats, promote_dtype
from easydel.operations import OperationMetadata
from easydel.operations.kernels import (
    KDAOutput,
    KernelDeltaAttnOp,
    fused_kda_gate_per_channel,
    kda_ragged_rows_forward,
    kda_rows_forward,
    kda_verify_rows_forward,
)
from easydel.operations.kernels.ragged_kda_rank_major import kda_ragged_rows_rank_major_forward

from ._conv_state import apply_conv_with_state
from ._masking import apply_mask_to_padding_states

logger = get_logger(__name__)
_DT_BIAS_INIT = 0.5 * (math.log(math.expm1(1e-3)) + math.log(math.expm1(1e-1)))


def resolve_kda_chunk_impl(
    setting: str | None,
    *,
    decay_lower_bound: float | None,
    head_k_dim: int,
    head_v_dim: int,
    chunk_size: int,
) -> str:
    """Resolve ``EasyDeLBaseConfig.kda_chunk_impl`` (``None`` picks ``"kda_chunk"`` on tileable bounded-gate TPU)."""
    if setting is not None:
        return setting
    cs = int(chunk_size)
    tileable = int(head_k_dim) % 128 == 0 and int(head_v_dim) % 128 == 0 and 8 <= cs <= 128 and cs & (cs - 1) == 0
    return "kda_chunk" if (decay_lower_bound is not None and tileable and jax.default_backend() == "tpu") else "scan"


class KDALayerSpec(tp.NamedTuple):
    """Shapes of a KDA layer (and of its cache), read from ``config.linear_attn_config``."""

    num_heads: int
    head_k_dim: int
    head_v_dim: int
    d_conv: int
    gate_low_rank_dim: int
    chunk_size: int

    @property
    def key_dim(self) -> int:
        return self.num_heads * self.head_k_dim

    @property
    def value_dim(self) -> int:
        return self.num_heads * self.head_v_dim


def kda_layer_spec(config: tp.Any) -> KDALayerSpec:
    """Read the KDA layer shapes from ``config.linear_attn_config``."""
    linear = getattr(config, "linear_attn_config", None) or {}
    num_heads = int(linear.get("num_heads", getattr(config, "num_attention_heads", 0) or 0))
    if num_heads <= 0:
        raise ValueError(
            "Could not infer the KDA head count; expected `linear_attn_config['num_heads']` or `num_attention_heads`."
        )
    head_dim = int(linear.get("head_dim", 128))
    head_v_dim = int(linear.get("head_v_dim", head_dim))
    return KDALayerSpec(
        num_heads=num_heads,
        head_k_dim=int(linear.get("head_k_dim", head_dim)),
        head_v_dim=head_v_dim,
        d_conv=int(linear.get("d_conv", linear.get("short_conv_kernel_size", getattr(config, "d_conv", 4)))),
        gate_low_rank_dim=int(linear.get("gate_low_rank_dim", linear.get("head_dim", head_v_dim))),
        chunk_size=int(linear.get("chunk_size", 64)),
    )


def _axis_names(entry: tp.Any) -> tuple[str, ...]:
    if entry is None:
        return ()
    return (entry,) if isinstance(entry, str) else tuple(name for name in entry if isinstance(name, str))


def _active_mesh_axes(mesh: tp.Any, entry: tp.Any) -> tuple[str, ...] | None:
    if entry is not None and not isinstance(entry, str | tuple | list):
        return None
    return tuple(name for name in _axis_names(entry) if mesh_axis_size(mesh, name) > 1)


def kda_serving_head_axes(config: tp.Any, *, serving: bool = False) -> tuple[str, ...] | None:
    """Resolve ``(*head_axis, expert_parallel_axis)`` for eSurge KDA caches under ``kda_serving_ep_split``."""
    setting = getattr(config, "kda_serving_ep_split", None)
    paxis = getattr(config, "partition_axis", None)
    if not serving or setting is False or paxis is None:
        return None
    ep_axis, base = paxis.expert_parallel_axis, _axis_names(paxis.head_axis)
    mesh = getattr(config, "mesh", None)
    if (
        not base
        or ep_axis in base
        or mesh is None
        or getattr(mesh, "is_mpmd", False)
        or mesh_axis_size(mesh, ep_axis) <= 1
        or mesh_axis_size(mesh, resolve_attention_data_parallel_axis(paxis)) > 1
    ):
        return None
    axes = (*base, ep_axis)
    num_heads = kda_layer_spec(config).num_heads
    if num_heads % mesh_axis_size(mesh, axes):
        if setting is True:
            logger.warn_once(
                f"kda_serving_ep_split: {num_heads} KDA heads do not split over {axes} "
                f"({mesh_axis_size(mesh, axes)} devices); keeping the head axis {base}."
            )
        return None
    return axes


class _ServingHeadSplit(tp.NamedTuple):
    axes: tuple[str, ...]
    lead: tuple[tp.Any, ...]


def unnest_legacy_kda_forget_gate(state: dict, expected_leaves: dict) -> dict:
    """Move KDA forget-gate leaves saved under a legacy ``forget_gate`` sub-module to the layer's own names."""
    moved = 0
    for key in list(state):
        if key in expected_leaves or "forget_gate" not in key:
            continue
        flat = tuple(part for part in key if part != "forget_gate")
        if flat in expected_leaves and flat not in state:
            state[flat] = state.pop(key)
            moved += 1
    if moved:
        logger.info(f"Moved {moved} KDA forget-gate leaves out of the legacy `forget_gate` sub-module.")
    return state


class _KDAConv1d(nn.Conv1d):
    """Depthwise conv keeping weight in ``param_dtype`` and casting to input dtype at apply time."""

    def forward(self, x, **kwargs):
        return spx.functional.conv(
            x,
            self.weight.value.astype(x.dtype),
            self.bias.value.astype(x.dtype) if self.use_bias else None,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            precision=self.precision,
        )


class KernelDeltaAttention(spx.Module):
    """Kernel Delta Attention (KDA) linear-attention block shared by Kimi-Linear and GLM-5-Next."""

    _spx_scan_safe_static_fields: tp.ClassVar[frozenset[str]] = frozenset({"layer_idx"})
    esurge_recurrent_slot_contract: tp.ClassVar[str] = "verify"

    def __init__(
        self,
        config: tp.Any,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        gate_lower_bound: float | None,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.layer_idx = layer_idx
        self.gate_lower_bound = gate_lower_bound

        spec = kda_layer_spec(config)
        self.num_heads = spec.num_heads
        self.head_k_dim = spec.head_k_dim
        self.head_v_dim = spec.head_v_dim
        self.d_conv = spec.d_conv
        self.gate_low_rank_dim = spec.gate_low_rank_dim
        self.chunk_size = spec.chunk_size
        self.key_dim = spec.key_dim
        self.value_dim = spec.value_dim

        column_linear = functools.partial(
            ColumnParallelLinear,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            rngs=rngs,
        )
        depthwise_conv = functools.partial(
            _KDAConv1d,
            kernel_size=self.d_conv,
            padding=((self.d_conv - 1, 0),),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
            use_bias=False,
            precision=precision,
        )

        self.q_proj = column_linear(config.hidden_size, self.key_dim)
        self.k_proj = column_linear(config.hidden_size, self.key_dim)
        self.v_proj = column_linear(config.hidden_size, self.value_dim)
        self.q_conv1d = depthwise_conv(in_channels=self.key_dim, out_channels=self.key_dim, groups=self.key_dim)
        self.k_conv1d = depthwise_conv(in_channels=self.key_dim, out_channels=self.key_dim, groups=self.key_dim)
        self.v_conv1d = depthwise_conv(in_channels=self.value_dim, out_channels=self.value_dim, groups=self.value_dim)

        gate_low_rank_layout = common_types.Replicated if getattr(config, "kda_replicate_gate_low_rank", False) else None
        self.f_a_proj = column_linear(config.hidden_size, self.gate_low_rank_dim, sharding_layout=gate_low_rank_layout)
        self.f_b_proj = column_linear(self.gate_low_rank_dim, self.key_dim)
        self.A_log = ArrayParam.bound(shape=(self.num_heads,), dtype=jnp.float32, init_method="zeros", key=rngs.param)
        self.dt_bias = ArrayParam.bound(
            shape=(self.key_dim,),
            dtype=jnp.float32,
            init_method="constant",
            init_kwargs={"value": _DT_BIAS_INIT},
            key=rngs.param,
        )
        self.b_proj = column_linear(config.hidden_size, self.num_heads)
        self.g_a_proj = column_linear(config.hidden_size, self.gate_low_rank_dim, sharding_layout=gate_low_rank_layout)
        self.g_b_proj = column_linear(self.gate_low_rank_dim, self.value_dim)

        self.o_proj = RowParallelLinear(
            self.value_dim,
            config.hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            rngs=rngs,
        )
        self.o_norm = RMSNormGated(
            self.head_v_dim,
            eps=config.rms_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            activation="sigmoid",
            rngs=rngs,
        )
        self.kda_op = KernelDeltaAttnOp(
            OperationMetadata(runtime_dtype=self.dtype, runtime_softmax_dtype=jnp.float32, base_config=self.config)
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None = None,
        cache_view: KDACacheView | None = None,
        cache_metadata: KDAMetadata | None = None,
    ) -> AttentionLayerOutput:
        """Run the per-channel delta rule over training, cached decode/prefill, or packed eSurge streams."""
        if mask_info is not None:
            q_mask: Array | None = tp.cast("Array | None", mask_info.q_attention_mask)
            if q_mask is not None and q_mask.shape[1] != hidden_states.shape[1]:
                q_mask = q_mask[:, : hidden_states.shape[1]]
            hidden_states = apply_mask_to_padding_states(hidden_states, q_mask)
        segment_ids = packed_segment_ids_from_mask_info(mask_info, hidden_states.shape[1])

        batch_size, seq_len, _ = hidden_states.shape
        is_inference = seq_len == 1 and cache_view is not None
        query_start_loc = getattr(cache_metadata, "query_start_loc", None) if cache_metadata is not None else None
        serving = cache_view is not None and query_start_loc is not None
        rank_major = serving and getattr(query_start_loc, "ndim", 1) == 2
        split = self._serving_head_split(cache_view, rank_major) if serving else None
        query, key, value, beta, decay, gate_low_rank = self._input_projections(hidden_states, split=split)

        if rank_major:
            return self._forward_rank_major_rows(
                hidden_states,
                query,
                key,
                value,
                beta,
                decay,
                cache_view,
                query_start_loc,
                gate_low_rank,
                cache_metadata,
                split=split,
            )
        if serving:
            if batch_size != 1:
                raise ValueError(
                    f"Packed-row KDA serving expects one flattened token stream [1, T, D], got batch_size={batch_size}."
                )
            return self._forward_packed_rows(
                hidden_states=hidden_states,
                query=query,
                key=key,
                value=value,
                beta=beta,
                decay=decay,
                cache_view=cache_view,
                query_start_loc=query_start_loc,
                gate_low_rank=gate_low_rank,
                cache_metadata=cache_metadata,
                split=split,
            )

        conv_output_dtype = jnp.bfloat16 if self.dtype in lowfloats else self.dtype
        conv_states, convolved = {}, {}
        for name, stream in (("q", query), ("k", key), ("v", value)):
            convolved[name], conv_states[name] = apply_conv_with_state(
                stream,
                getattr(self, f"{name}_conv1d"),
                getattr(cache_view, f"{name}_conv_state") if cache_view is not None else None,
                is_inference=is_inference,
                d_conv=self.d_conv,
                output_dtype=conv_output_dtype,
                reuse_partial_state=True,
                segment_ids=segment_ids,
            )

        resolver = self.config.runtime_sharding_resolver
        query = apply_logical_sharding(
            convolved["q"].reshape(batch_size, seq_len, self.num_heads, self.head_k_dim),
            dynamic_axes=common_types.AttnQSharding,
            partition_manager=resolver,
        )
        key = apply_logical_sharding(
            convolved["k"].reshape(batch_size, seq_len, self.num_heads, self.head_k_dim),
            dynamic_axes=common_types.AttnKVSharding,
            partition_manager=resolver,
        )
        value = apply_logical_sharding(
            convolved["v"].reshape(batch_size, seq_len, self.num_heads, self.head_v_dim),
            dynamic_axes=common_types.AttnKVSharding,
            partition_manager=resolver,
        )
        output_gate = self.g_b_proj(gate_low_rank).reshape(batch_size, seq_len, self.num_heads, self.head_v_dim)

        kda_output: KDAOutput = self.kda_op(
            query=query,
            key=key,
            value=value,
            beta=beta,
            decay=decay,
            q_conv_state=conv_states["q"],
            k_conv_state=conv_states["k"],
            v_conv_state=conv_states["v"],
            recurrent_state=cache_view.recurrent_state if cache_view is not None else None,
            chunk_size=self.chunk_size,
            per_channel_decay=True,
            segment_ids=segment_ids,
            continue_initial_state=cache_view is not None,
            chunk_impl=self._chunk_impl(),
            chunk_precision=self.config.kda_chunk_precision,
            fallback_to_scan=self.config.kda_chunk_impl is None,
            decay_lower_bound=self.gate_lower_bound,
        )

        output = apply_logical_sharding(
            self.o_norm(kda_output.attention_outputs, output_gate).reshape(batch_size, seq_len, -1),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=resolver,
        )
        output = apply_logical_sharding(
            checkpoint_name(self.o_proj(output), name="attn_output"),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=resolver,
        )
        new_cache_view = (
            cache_view.update_kda_states(
                new_q_conv_state=kda_output.q_conv_state,
                new_k_conv_state=kda_output.k_conv_state,
                new_v_conv_state=kda_output.v_conv_state,
                new_recurrent_state=kda_output.recurrent_state,
            )
            if cache_view is not None
            else None
        )
        return AttentionLayerOutput(attention_output=output, attention_weight=None, cache_view=new_cache_view)

    def _chunk_impl(self) -> str:
        return resolve_kda_chunk_impl(
            self.config.kda_chunk_impl,
            decay_lower_bound=self.gate_lower_bound,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            chunk_size=self.chunk_size,
        )

    def _serving_chunk_precision(self) -> str:
        """Precision of flat serving drivers' non-inverse chunk dots (``"highest"`` or ``"default"``)."""
        if self.config.kda_chunk_impl == "kda_chunk":
            return self.config.kda_chunk_precision
        for part in self.precision if isinstance(self.precision, tuple | list) else (self.precision,):
            part = jax.config.jax_default_matmul_precision if part is None else part
            if part is None:
                continue
            try:
                if jax.lax.Precision(part) != jax.lax.Precision.DEFAULT:
                    return "highest"
            except (TypeError, ValueError):
                return "highest"
        return "default"

    def _serving_driver_kwargs(
        self, cache_metadata: KDAMetadata | None, split: _ServingHeadSplit | None
    ) -> dict[str, tp.Any]:
        return dict(
            conv_kernels=tuple(getattr(self, f"{n}_conv1d").weight.value.squeeze(1).T for n in ("q", "k", "v")),
            context_lens=getattr(cache_metadata, "context_lens", None),
            metadata=self.kda_op.get_impl_metadata(),
            conv_dtype=jnp.bfloat16 if self.dtype in lowfloats else self.dtype,
            chunk_size=self.chunk_size,
            decay_lower_bound=self.gate_lower_bound,
            precision=self._serving_chunk_precision(),
            state_indices=getattr(cache_metadata, "recurrent_state_indices", None),
            head_axis=None if split is None else split.axes,
        )

    def _forward_rank_major_rows(
        self,
        hidden_states: Float[Array, "dp tokens_per_rank hidden_dim"],
        query: Float[Array, "dp tokens_per_rank key_dim"],
        key: Float[Array, "dp tokens_per_rank key_dim"],
        value: Float[Array, "dp tokens_per_rank value_dim"],
        beta: Float[Array, "dp tokens_per_rank num_heads"],
        decay: Float[Array, "dp tokens_per_rank num_heads head_k_dim"],
        cache_view: KDACacheView,
        query_start_loc: Array,
        gate_low_rank: Float[Array, "dp tokens_per_rank gate_low_rank_dim"],
        cache_metadata: KDAMetadata | None,
        split: _ServingHeadSplit | None = None,
    ) -> AttentionLayerOutput:
        """Advance per-request KDA state over an eSurge rank-major SPMD DP batch ``[dp, T / dp, D]``."""
        if getattr(cache_metadata, "recurrent_read_offset", None) is not None:
            raise ValueError("Rank-major SPMD DP does not serve speculative KDA steps (recurrent_read_offset is set).")
        out, new_cache_view = kda_ragged_rows_rank_major_forward(
            query=query,
            key=key,
            value=value,
            beta=beta,
            decay=decay,
            cache_view=cache_view,
            query_start_loc=query_start_loc,
            flat_forward=kda_ragged_rows_forward,
            **self._serving_driver_kwargs(cache_metadata, split),
        )
        return AttentionLayerOutput(
            attention_output=self._gated_output_projection(out, gate_low_rank, hidden_states.dtype, split),
            attention_weight=None,
            cache_view=new_cache_view,
        )

    def _serving_head_split(self, cache_view: tp.Any, rank_major: bool) -> _ServingHeadSplit | None:
        axes = getattr(getattr(cache_view, "metadata", None), "head_shard_axes", None)
        if not axes:
            return None
        axes = tuple(axes)
        shards = mesh_axis_size(self.config.mesh, axes)
        if shards <= 1 or self.num_heads % shards:
            return None
        if not rank_major:
            return _ServingHeadSplit(axes, (None, None))
        dp_axis = resolve_attention_data_parallel_axis(self.config.runtime_sharding_resolver)
        return None if set(_axis_names(dp_axis)) & set(axes) else _ServingHeadSplit(axes, (dp_axis, None))

    def _constrain_heads(self, x: Array, split: _ServingHeadSplit, trailing: int = 0) -> Array:
        return with_sharding_constraint(
            x, PartitionSpec(*split.lead, split.axes, *((None,) * trailing)), mesh=self.config.mesh
        )

    def _resolve_kernel_entries(
        self, linear: tp.Any, default_layout: tp.Any, mesh: tp.Any
    ) -> list[tuple[str, ...] | None] | None:
        weight = getattr(getattr(linear, "weight", None), "value", None)
        if not isinstance(weight, jax.Array) or weight.ndim != 2:
            return None
        resolver = self.config.runtime_sharding_resolver
        try:
            kernel = tuple(
                resolver.resolve_layout(
                    linear.sharding_layout if linear.sharding_layout is not None else default_layout,
                    shape=tuple(int(dim) for dim in weight.shape),
                    mesh=resolver.mesh,
                )
            )
        except Exception:
            return None
        kernel = kernel + (None,) * (2 - len(kernel))
        return [_active_mesh_axes(mesh, e) for e in kernel] if len(kernel) == 2 else None

    def _gated_output_projection(
        self, out: Array, gate_low_rank: Array, hidden_dtype: jnp.dtype, split: _ServingHeadSplit | None
    ) -> Array:
        lead0, lead1 = int(out.shape[0]), int(out.shape[1])
        gate = (
            self.g_b_proj(gate_low_rank)
            if split is None
            else self._constrain_heads(self._split_projection(self.g_b_proj, gate_low_rank, split, dim=1), split)
        )
        normed = self.o_norm(
            out.astype(hidden_dtype), gate.reshape(lead0, lead1, self.num_heads, self.head_v_dim)
        ).reshape(lead0, lead1, -1)
        projected = (
            self.o_proj(normed)
            if split is None
            else self._split_output_projection(self._constrain_heads(normed, split), split)
        )
        return checkpoint_name(projected, name="attn_output")

    def _split_output_projection(self, normed: Array, split: _ServingHeadSplit) -> Array:
        """``o_proj`` of a head-split serving step: trades heads for tokens when residual is feature-sharded."""
        linear = self.o_proj
        weight = getattr(getattr(linear, "weight", None), "value", None)
        mesh = self.kda_op.get_impl_metadata().mesh
        if (
            type(linear) is not RowParallelLinear
            or linear.use_bias
            or not isinstance(weight, jax.Array)
            or weight.ndim != 2
            or spx.quantization.rule_for(linear, "dot_general") is not None
            or mesh is None
        ):
            return self._split_projection(linear, normed, split, dim=0)
        kernel_entries = self._resolve_kernel_entries(linear, common_types.RowWise, mesh)
        if kernel_entries is None or any(e is None for e in kernel_entries):
            return self._split_projection(linear, normed, split, dim=0)

        tokens, hidden_size = int(normed.shape[1]), int(weight.shape[1])
        resolver = self.config.runtime_sharding_resolver
        heads = _active_mesh_axes(mesh, split.axes) or ()
        residual = tuple(
            resolver.resolve(
                dynamic_axes=common_types.HiddenStateSharding, shape=(int(normed.shape[0]), tokens, hidden_size)
            )
        )
        residual = residual + (None,) * (normed.ndim - len(residual))
        out_entries = [_active_mesh_axes(mesh, e) for e in residual] if len(residual) == normed.ndim else [None]
        if any(e is None for e in out_entries):
            return self._split_projection(linear, normed, split, dim=0)

        row_axes, col_axes = kernel_entries[0] or (), kernel_entries[1] or ()
        if (
            inference_mode_forces_decode()
            and not any(out_entries)
            and heads
            and heads[: len(row_axes)] == row_axes
            and not col_axes
            and int(normed.shape[-1]) % mesh_axis_size(mesh, heads) == 0
        ):
            return self._replicated_output_projection(normed, weight, split, mesh, row_axes)

        out_axes = out_entries[-1] or ()
        rest = heads[len(out_axes) :]
        if (
            not out_axes
            or heads[: len(out_axes)] != out_axes
            or len(rest) != 1
            or any(out_entries[:-1])
            or row_axes != out_axes
            or col_axes
            or tokens % mesh_axis_size(mesh, rest[0])
            or hidden_size % mesh_axis_size(mesh, out_axes)
        ):
            return self._split_projection(linear, normed, split, dim=0)

        out_entry = out_axes[0] if len(out_axes) == 1 else out_axes
        token_axis = rest[0]
        sources = mesh_axis_size(mesh, token_axis)
        scale = float(getattr(linear, "output_scale", 1.0))

        def body(x: Array, w: Array) -> Array:
            x, w = promote_dtype((x, w), dtype=linear.dtype)
            lead0, local_tokens, features = x.shape
            x = jax.lax.all_to_all(
                x.reshape(lead0, sources, local_tokens // sources, features),
                token_axis,
                split_axis=1,
                concat_axis=1,
                tiled=True,
            )
            y = jnp.einsum("bstf,sfo->bto", x, w.reshape(sources, features, w.shape[-1]), precision=linear.precision)
            return jax.lax.all_gather(
                jax.lax.psum_scatter(y, out_entry, scatter_dimension=2, tiled=True), token_axis, axis=1, tiled=True
            )

        y = jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(PartitionSpec(*split.lead, split.axes), PartitionSpec(out_entry, None)),
            out_specs=PartitionSpec(*split.lead, out_entry),
            check_vma=False,
        )(normed, weight)
        return y * scale if scale != 1.0 else y

    def _replicated_output_projection(
        self, normed: Array, weight: Array, split: _ServingHeadSplit, mesh: tp.Any, row_axes: tuple[str, ...]
    ) -> Array:
        """``o_proj`` of a head-split eSurge decode bucket whose residual is replicated."""
        linear = self.o_proj
        heads = _active_mesh_axes(mesh, split.axes) or ()
        rest = heads[len(row_axes) :]
        own = int(normed.shape[-1]) // mesh_axis_size(mesh, heads)
        row_entry = (row_axes[0] if len(row_axes) == 1 else row_axes) if row_axes else None
        reduce_entry = heads[0] if len(heads) == 1 else heads
        scale = float(getattr(linear, "output_scale", 1.0))
        bf16_wire = (
            bool(getattr(self.config, "decode_allreduce_bf16_wire", False)) and jnp.dtype(linear.dtype).itemsize < 4
        )

        def body(x: Array, w: Array) -> Array:
            x, w = promote_dtype((x, w), dtype=linear.dtype)
            if rest:
                index = 0
                for name in rest:
                    index = index * mesh_axis_size(mesh, name) + jax.lax.axis_index(name)
                w = jax.lax.dynamic_slice_in_dim(w, index * own, own, axis=0)
            y = jnp.einsum("...i,io->...o", x, w, precision=linear.precision, preferred_element_type=jnp.float32)
            return jax.lax.psum(y.astype(x.dtype) if bf16_wire else y, reduce_entry).astype(x.dtype)

        y = jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(PartitionSpec(*split.lead, split.axes), PartitionSpec(row_entry, None)),
            out_specs=PartitionSpec(*split.lead, None),
            check_vma=False,
        )(normed, weight)
        return y * scale if scale != 1.0 else y

    def _column_output_axes(self, linear: tp.Any, mesh: tp.Any) -> tuple[str, ...] | None:
        if type(linear) is not ColumnParallelLinear:
            return None
        entries = self._resolve_kernel_entries(linear, common_types.ColumnWise, mesh)
        if entries is None or entries[0] is None or entries[1] is None or entries[0]:
            return None
        return entries[1]

    def _gather_low_rank_pair(self, forget: Array, gate: Array, split: _ServingHeadSplit) -> tuple[Array, Array]:
        mesh = self.kda_op.get_impl_metadata().mesh
        if mesh is None or forget.ndim != 3 or forget.shape != gate.shape or forget.dtype != gate.dtype:
            return forget, gate
        axes = self._column_output_axes(self.f_a_proj, mesh)
        if (
            not axes
            or axes != self._column_output_axes(self.g_a_proj, mesh)
            or int(forget.shape[-1]) % mesh_axis_size(mesh, axes)
        ):
            return forget, gate
        entry = axes[0] if len(axes) == 1 else axes

        def body(a: Array, b: Array) -> tuple[Array, Array]:
            pair = jax.lax.all_gather(jnp.stack((a, b)), entry, axis=3, tiled=True)
            return pair[0], pair[1]

        split_spec, whole_spec = PartitionSpec(*split.lead, entry), PartitionSpec(*split.lead, None)
        return jax.shard_map(
            body, mesh=mesh, in_specs=(split_spec, split_spec), out_specs=(whole_spec, whole_spec), check_vma=False
        )(forget, gate)

    def _split_projection(self, linear: tp.Any, x: Array, split: _ServingHeadSplit, dim: int) -> Array:
        weight = getattr(getattr(linear, "weight", None), "value", None)
        if (
            type(linear) not in (ColumnParallelLinear, RowParallelLinear)
            or getattr(linear, "distributed_matmul", None) is not None
            or not isinstance(weight, jax.Array)
        ):
            return linear(x)
        spec = PartitionSpec(None, split.axes) if dim == 1 else PartitionSpec(split.axes, None)
        return linear(x, w=with_sharding_constraint(weight, spec, mesh=self.config.mesh))

    def _input_projections(
        self, hidden_states: Float[Array, "batch seq_len hidden_dim"], split: _ServingHeadSplit | None = None
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        if split is not None or resolve_gather_shared_projection_input(self.config, hidden_states):
            hidden_states = gather_shared_input(hidden_states, self.config)

        def project(linear: tp.Any, x: Array) -> Array:
            return (
                linear(x)
                if split is None
                else self._constrain_heads(self._split_projection(linear, x, split, dim=1), split)
            )

        query, key, value, b_logits = (
            project(p, hidden_states) for p in (self.q_proj, self.k_proj, self.v_proj, self.b_proj)
        )
        gate_low_rank, forget_low_rank = self.g_a_proj(hidden_states), self.f_a_proj(hidden_states)
        if split is not None:
            forget_low_rank, gate_low_rank = self._gather_low_rank_pair(forget_low_rank, gate_low_rank, split)
        decay = fused_kda_gate_per_channel(
            project(self.f_b_proj, forget_low_rank),
            self.A_log.value,
            self.dt_bias.value,
            lower_bound=self.gate_lower_bound,
        )
        if split is not None:
            decay = self._constrain_heads(decay, split, trailing=1)
        return query, key, value, jax.nn.sigmoid(b_logits), decay, gate_low_rank

    def _forward_packed_rows(
        self,
        hidden_states: Float[Array, "1 seq_len hidden_dim"],
        query: Float[Array, "1 seq_len key_dim"],
        key: Float[Array, "1 seq_len key_dim"],
        value: Float[Array, "1 seq_len value_dim"],
        beta: Float[Array, "1 seq_len num_heads"],
        decay: Float[Array, "1 seq_len num_heads head_k_dim"],
        cache_view: KDACacheView,
        query_start_loc: Array,
        gate_low_rank: Float[Array, "1 seq_len gate_low_rank_dim"],
        cache_metadata: KDAMetadata | None = None,
        split: _ServingHeadSplit | None = None,
    ) -> AttentionLayerOutput:
        """Advance per-request KDA state over an eSurge packed token stream ``[1, T, D]``."""
        if getattr(cache_metadata, "spec_recurrent_commit", None) is not None:
            raise ValueError(
                "KDA layers serve speculative steps through slot groups (recurrent_read_offset), not candidate rows "
                "(spec_recurrent_commit)."
            )
        driver_kw = self._serving_driver_kwargs(cache_metadata, split)
        read_offset = getattr(cache_metadata, "recurrent_read_offset", None)
        if read_offset is None:
            out_packed, new_cache_view = kda_rows_forward(
                flat_forward=kda_ragged_rows_forward,
                query=query,
                key=key,
                value=value,
                beta=beta,
                decay=decay,
                cache_view=cache_view,
                query_start_loc=query_start_loc,
                fused_decode=bool(getattr(self.config, "kda_fused_decode_kernel", False)),
                **driver_kw,
            )
        else:
            if driver_kw["state_indices"] is None or driver_kw["context_lens"] is None:
                raise ValueError(
                    "A speculative KDA step (cache_metadata.recurrent_read_offset is set) needs the rows' slot groups "
                    "(cache_metadata.recurrent_state_indices) and context_lens."
                )
            out_packed, new_cache_view = kda_verify_rows_forward(
                query=query,
                key=key,
                value=value,
                beta=beta,
                decay=decay,
                cache_view=cache_view,
                query_start_loc=query_start_loc,
                read_offset=read_offset,
                commit_lens=getattr(cache_metadata, "recurrent_commit_lens", None),
                short_row_max=int(getattr(cache_metadata, "recurrent_slot_group_size", 1)),
                **driver_kw,
            )
        return AttentionLayerOutput(
            attention_output=self._gated_output_projection(out_packed, gate_low_rank, hidden_states.dtype, split),
            attention_weight=None,
            cache_view=new_cache_view,
        )


__all__ = (
    "KDALayerSpec",
    "KernelDeltaAttention",
    "kda_layer_spec",
    "kda_serving_head_axes",
    "resolve_kda_chunk_impl",
    "unnest_legacy_kda_forget_gate",
)
