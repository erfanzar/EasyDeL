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

"""Unified Attention base module supporting standard RoPE, MLA, and ALiBi attention."""

from __future__ import annotations

import copy
import inspect
import math
import warnings
from typing import TYPE_CHECKING, ClassVar, Generic, Literal, TypeVar, cast

import jax
import jax.numpy as jnp
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, DTypeLike, Float, Int, PRNGKeyArray
from spectrax import common_types, nn

from easydel.caching import (
    MLARaggedPagesCacheView,
    OperationsMetadata,
    ParallelHybridCacheView,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCacheView,
    TransformerMetadata,
    UnifiedAttentionCacheView,
)
from easydel.infra.modeling_outputs import AttentionLayerOutput
from easydel.infra.sharding import inference_mode_forces_decode, mesh_axis_size, resolve_stage_mesh
from easydel.operations import AttentionOutput, OperationRegistry, resolve_operation
from easydel.operations.requirements import CacheType, ExecutionMode
from easydel.utils import is_inference_mode

from ..layouts import build_fused_qkv_projection
from ..linears import (
    ColumnParallelLinear,
    RowParallelLinear,
    can_fuse_column_linears,
    fused_column_projections_and_split,
)
from ..norms._norms import RMSNorm
from ..rotary import apply_mla_rope, yarn_get_mscale
from ._flexible import AttentionMechanisms, AttentionModule, FlexibleAttentionModule, get_optimal_config

if TYPE_CHECKING:
    from easydel.infra.base_config import EasyDeLBaseConfig
else:
    EasyDeLBaseConfig = object


Cfg = TypeVar("BaseModuleCfg", bound=EasyDeLBaseConfig)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    """Apply split-half rotary embeddings to query and key tensors ``[batch, heads, seq, dim]``."""
    cos = cos[position_ids][:, None, :, :]
    sin = sin[position_ids][:, None, :, :]

    def rotate(x):
        half = x.shape[-1] // 2
        return x * cos + jnp.concatenate((-x[..., half:], x[..., :half]), axis=-1) * sin

    return rotate(q), rotate(k)


def _impl_names(impl: object) -> set[str]:
    """Return the normalized lowercase implementation name set for an attention op."""
    raw = getattr(impl, "get_impl_name", lambda: None)()
    if raw is None:
        return set()
    if isinstance(raw, tuple):
        return {str(name).lower() for name in raw}
    return {str(raw).lower()}


def cu_seqlens_to_segment_ids(cu_seqlens: Array, seq_length: int) -> Int[Array, "1 seq_length"]:
    """Convert cumulative segment boundaries into ``(1, seq_length)`` segment IDs in O(L)."""
    cu = jnp.asarray(cu_seqlens, dtype=jnp.int32).reshape(-1)
    if cu.shape[0] < 2:
        raise ValueError(f"cu_seqlens must have at least 2 boundary entries, got shape {cu.shape}.")
    positions = jnp.arange(seq_length, dtype=jnp.int32)
    raw_seg = jnp.searchsorted(cu[1:], positions, side="right").astype(jnp.int32)
    valid = (positions >= cu[0]) & (positions < cu[-1])
    return jnp.where(valid, raw_seg, jnp.int32(-1))[None, :]


def cu_seqlens_to_mask_info(cu_seqlens: Array, seq_length: int) -> MaskInfo:
    """Build a lazy O(L) :class:`MaskInfo` from cumulative segment boundaries."""
    return MaskInfo.from_segments(q_segment_ids=cu_seqlens_to_segment_ids(cu_seqlens, seq_length))


def resolve_dense_encoder_attn_mechanism(config: EasyDeLBaseConfig) -> AttentionMechanisms | str | None:
    """Resolve the attention mechanism for cache-free encoder towers (vision/audio/codec)."""
    raw_mech = getattr(config, "attn_mechanism", None)
    if raw_mech is None:
        return None
    mech_name = str(getattr(raw_mech, "value", raw_mech)).lower()
    if mech_name == AttentionMechanisms.AUTO.value:
        return None
    if mech_name == AttentionMechanisms.REGRESSIVE_DECODE.value:
        return get_optimal_config()[0]
    try:
        op_cls = OperationRegistry.get(mech_name)
    except ValueError:
        return None
    if not op_cls.get_requirements(ExecutionMode.PREFILL).cache.is_compatible_with(CacheType.TRANSFORMER):
        return get_optimal_config()[0]
    return None


def _resolve_tpu_blocksparse_alignment(performer: FlexibleAttentionModule) -> int:
    """Return the sequence alignment multiple required by TPU Pallas BlockSparseAttn."""
    cfg = performer.metadata.get_operation_config("blocksparse")
    if cfg is not None:
        fwd = getattr(cfg, "fwd_params", None)
        bwd = getattr(cfg, "bwd_params", None)
        blocks = [
            int(v)
            for v in (
                getattr(fwd, "q_blocksize", None),
                getattr(fwd, "kv_blocksize", None),
                getattr(bwd, "q_blocksize", None),
                getattr(bwd, "kv_blocksize", None),
            )
            if v is not None and int(v) > 0
        ]
        if blocks:
            return math.lcm(*(((b + 127) // 128) * 128 for b in blocks))
    return 512


def run_dense_encoder_attention(
    performer: FlexibleAttentionModule,
    *,
    query_states: Float[Array, "batch seq_q heads dim"],
    key_states: Float[Array, "batch seq_k kv_heads dim"],
    value_states: Float[Array, "batch seq_k kv_heads dim"],
    mask_info: MaskInfo | None = None,
    causal: bool = False,
    output_attentions: bool = False,
    precision: jax.lax.PrecisionLike = None,
    compute_dtype: jnp.dtype | None = None,
    bias: Array | None = None,
    sliding_window: int | tuple[int, int] | None = None,
) -> AttentionOutput:
    """Execute cache-free encoder attention safely across all backends and shapes."""
    impl_names = _impl_names(performer.impl)
    is_tpu_blocksparse = (
        jax.default_backend() == "tpu"
        and bool(impl_names & {AttentionMechanisms.BLOCKSPARSE.value, "splash"})
        and not (performer.dropout_prob > 0.0 and performer.training and performer.deterministic is not True)
    )
    if not is_tpu_blocksparse:
        return performer.forward(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mode=common_types.MODE_TRAIN,
            mask_info=mask_info,
            bias=bias,
            causal=causal,
            sliding_window=sliding_window,
            output_attentions=output_attentions,
            precision=precision,
            compute_dtype=compute_dtype,
        )

    batch_size, q_len, _, head_dim = query_states.shape
    kv_len = key_states.shape[1]
    v_dim = value_states.shape[-1]
    has_custom_dense_mask = (
        mask_info is not None
        and getattr(mask_info, "_attention_mask", None) is not None
        and not getattr(mask_info, "padding_only", False)
    )
    align = _resolve_tpu_blocksparse_alignment(performer)
    needs_seq_pad = (q_len % align != 0) or (kv_len % align != 0)
    needs_head_pad = (head_dim % 128 != 0) or (v_dim % 128 != 0)
    effective_softmax_scale = performer.softmax_scale if performer.softmax_scale is not None else float(head_dim**-0.5)

    if bias is not None or output_attentions or q_len < 128 or kv_len < 128 or has_custom_dense_mask:
        meta = performer.metadata
        vanilla_op = resolve_operation(
            AttentionMechanisms.VANILLA.value,
            getattr(performer, "config", None),
            runtime_dtype=getattr(meta, "runtime_dtype", None),
            runtime_softmax_dtype=getattr(meta, "runtime_softmax_dtype", None),
            requires_cache=False,
        )
        out = vanilla_op(
            query=query_states,
            key=key_states,
            value=value_states,
            mask_info=mask_info,
            bias=bias,
            causal=causal,
            sliding_window=sliding_window,
            softmax_scale=effective_softmax_scale,
            deterministic=True,
            dropout_prob=0.0,
            precision=precision,
            compute_dtype=compute_dtype,
        )
        target_dtype = compute_dtype if compute_dtype is not None else performer.impl.metadata.runtime_dtype
        return AttentionOutput(
            attention_outputs=out.attention_outputs.astype(target_dtype),
            attention_weights=(
                out.attention_weights.astype(target_dtype)
                if output_attentions and out.attention_weights is not None
                else None
            ),
            cache_view=out.cache_view,
        )

    if not needs_seq_pad and not needs_head_pad:
        return performer.forward(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mode=common_types.MODE_TRAIN,
            mask_info=mask_info,
            causal=causal,
            sliding_window=sliding_window,
            output_attentions=False,
            precision=precision,
            compute_dtype=compute_dtype,
        )

    pad_q = (-q_len) % align
    pad_kv = (-kv_len) % align
    target_d = ((max(head_dim, v_dim) + 127) // 128) * 128
    q_padded = jnp.pad(query_states, ((0, 0), (0, pad_q), (0, 0), (0, target_d - head_dim)))
    k_padded = jnp.pad(key_states, ((0, 0), (0, pad_kv), (0, 0), (0, target_d - head_dim)))
    v_padded = jnp.pad(value_states, ((0, 0), (0, pad_kv), (0, 0), (0, target_d - v_dim)))

    padded_mask_info = mask_info
    if pad_q > 0 or pad_kv > 0:
        q_pos_pad = kv_pos_pad = None
        if mask_info is None:
            q_seg = jnp.zeros((batch_size, q_len), dtype=jnp.int32)
            kv_seg = jnp.zeros((batch_size, kv_len), dtype=jnp.int32)
        else:
            q_seg = getattr(mask_info, "_q_segment_ids", None)
            kv_seg = getattr(mask_info, "_kv_segment_ids", None)
            if q_seg is None or kv_seg is None:
                q_seg, kv_seg = mask_info.get_or_compute_segment_ids(per_head=False)
            q_seg = jnp.asarray(q_seg, dtype=jnp.int32)
            kv_seg = jnp.asarray(kv_seg, dtype=jnp.int32)
            if q_seg.ndim == 3:
                q_seg = q_seg[:, 0, :]
            if kv_seg.ndim == 3:
                kv_seg = kv_seg[:, 0, :]
            raw_q_pos = getattr(mask_info, "q_positions", None)
            raw_kv_pos = getattr(mask_info, "kv_positions", None)
            if raw_q_pos is not None:
                q_pos_pad = jnp.pad(jnp.asarray(raw_q_pos, dtype=jnp.int32)[:, :q_len], ((0, 0), (0, pad_q)))
            if raw_kv_pos is not None:
                kv_pos_pad = jnp.pad(jnp.asarray(raw_kv_pos, dtype=jnp.int32)[:, :kv_len], ((0, 0), (0, pad_kv)))

        if pad_q > 0 and pad_kv > 0 and (not causal or q_len == kv_len):
            tail_seg_id = jnp.maximum(jnp.maximum(jnp.max(q_seg[:, :q_len]), jnp.max(kv_seg[:, :kv_len])), jnp.int32(0))
            tail_seg_id = tail_seg_id + jnp.int32(1)
        else:
            tail_seg_id = jnp.int32(-1)
        q_seg = jnp.pad(q_seg[:, :q_len], ((0, 0), (0, pad_q)), constant_values=tail_seg_id)
        kv_seg = jnp.pad(kv_seg[:, :kv_len], ((0, 0), (0, pad_kv)), constant_values=tail_seg_id)
        padded_mask_info = MaskInfo.from_segments(
            q_segment_ids=q_seg,
            kv_segment_ids=kv_seg,
            q_positions=q_pos_pad,
            kv_positions=kv_pos_pad,
        )

    out = performer.forward(
        query_states=q_padded,
        key_states=k_padded,
        value_states=v_padded,
        mode=common_types.MODE_TRAIN,
        mask_info=padded_mask_info,
        causal=causal,
        sliding_window=sliding_window,
        softmax_scale=effective_softmax_scale,
        output_attentions=False,
        precision=precision,
        compute_dtype=compute_dtype,
    )
    return AttentionOutput(
        attention_outputs=out.attention_outputs[:, :q_len, :, :v_dim],
        attention_weights=None,
        cache_view=out.cache_view,
    )


def _segment_local_positions(segment_ids: Array) -> Int[Array, "batch seq_len"]:
    """Compute 0-based per-segment token positions with padding zeroed (O(L))."""
    seg = jnp.asarray(segment_ids, dtype=jnp.int32)
    if seg.ndim == 3:
        seg = seg[:, 0, :]
    if seg.shape[-1] == 0:
        return seg
    is_pad = seg < 0
    prev = jnp.pad(seg[:, :-1], ((0, 0), (1, 0)), constant_values=jnp.int32(-1))
    is_new = (~is_pad) & (seg != prev)
    idx = jnp.broadcast_to(jnp.arange(seg.shape[1], dtype=jnp.int32)[None, :], seg.shape)
    start = jax.lax.cummax(jnp.where(is_new, idx, jnp.int32(-1)), axis=1)
    return jnp.where(is_pad, jnp.int32(0), idx - start)


def _has_packed_segments(mask_info: MaskInfo | None) -> bool:
    """Return ``True`` when ``mask_info`` carries non-padding-only segment IDs."""
    if mask_info is None or getattr(mask_info, "padding_only", False):
        return False
    return (
        getattr(mask_info, "_q_segment_ids", None) is not None or getattr(mask_info, "_kv_segment_ids", None) is not None
    )


def _segment_ids_from_mask(mask_info: MaskInfo | None, primary: str, fallback: str) -> Array | None:
    """Fetch ``primary`` segment IDs from ``mask_info``, falling back to ``fallback``."""
    seg = getattr(mask_info, primary, None)
    return getattr(mask_info, fallback, None) if seg is None else seg


def _op_supports_alibi_slopes(impl: object) -> bool:
    """Return ``True`` when an attention op accepts 1-D ``alibi_slopes`` natively."""
    names = _impl_names(impl)
    if AttentionMechanisms.RAGGED_PAGE_ATTENTION_V2.value in names:
        return False
    if names & {AttentionMechanisms.RAGGED_PAGE_ATTENTION_V3.value, "paged_attention_reference"}:
        return True
    fn = getattr(impl, "forward_native", None)
    if fn is None:
        return False
    try:
        return "alibi_slopes" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _op_supports_bias(impl: object) -> bool:
    """Return ``True`` when an attention op honors an additive ``bias`` tensor."""
    if AttentionMechanisms.RING.value in _impl_names(impl):
        return True
    fn = getattr(impl, "forward_native", None)
    if fn is None:
        return False
    try:
        return "bias" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _op_supports_broadcast_q_bias(
    impl: object,
    mask_info: MaskInfo | None,
    *,
    dropout_prob: float = 0.0,
    deterministic: bool = True,
    softmax_aux: Array | None = None,
) -> bool:
    """Return ``True`` when ``impl`` accepts ``(batch, heads, 1, kv_len)`` bias without Q expansion."""
    if AttentionMechanisms.VANILLA.value not in _impl_names(impl):
        return False
    can_segmented = (
        mask_info is not None
        and getattr(mask_info, "_attention_mask", None) is None
        and (
            getattr(mask_info, "_q_segment_ids", None) is not None
            or getattr(mask_info, "_kv_segment_ids", None) is not None
        )
    )
    return bool(
        can_segmented
        or (dropout_prob > 0.0 and not deterministic)
        or (softmax_aux is not None and softmax_aux.ndim == 4)
    )


def _alibi_blockwise_attention(
    query: Float[Array, "batch q_len num_q_heads head_dim"],
    key: Float[Array, "batch kv_len num_kv_heads head_dim"],
    value: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
    *,
    alibi_bias: Array | None,
    alibi_slopes: Array | None,
    mask_info: MaskInfo | None,
    q_positions: Int[Array, "batch q_len"] | None,
    kv_positions: Int[Array, "batch kv_len"] | None,
    causal: bool,
    sliding_window: int | tuple[int, int] | None,
    softmax_scale: float,
    logits_soft_cap: float | None = None,
    softmax_aux: Array | None = None,
    precision: jax.lax.PrecisionLike = None,
    out_dtype: jnp.dtype | None = None,
    mesh: jax.sharding.Mesh | None = None,
    output_sharding: jax.sharding.PartitionSpec | None = None,
    block_q: int = 128,
    block_k: int = 512,
    config: EasyDeLBaseConfig | None = None,
) -> Float[Array, "batch q_len num_q_heads vhead_dim"]:
    """Delegate tiled ALiBi attention to the registered ``alibi_blockwise_attention`` operation."""
    alibi_op = resolve_operation(
        "alibi_blockwise_attention",
        config,
        runtime_dtype=out_dtype if out_dtype is not None else query.dtype,
    )
    return alibi_op(
        query=query,
        key=key,
        value=value,
        alibi_slopes=alibi_slopes,
        alibi_bias=alibi_bias,
        mask_info=mask_info,
        q_positions=q_positions,
        kv_positions=kv_positions,
        softmax_aux=softmax_aux,
        softmax_scale=softmax_scale,
        causal=causal,
        sliding_window=sliding_window,
        logits_soft_cap=logits_soft_cap,
        query_chunk_size=block_q,
        key_chunk_size=block_k,
        out_dtype=out_dtype,
        precision=precision,
        mesh=mesh,
        output_sharding=output_sharding,
    )


def _mapped_slot(mapping_attr: str, logical_name: str, doc: str) -> property:
    """Create a property resolving ``logical_name`` via ``getattr(self, mapping_attr)``."""

    def _getter(self: UnifiedAttention):
        if mapping_attr == "projection_mapping" and logical_name == "query_key_value_projection":
            return getattr(self, self._projection_attr(logical_name))
        return getattr(self, getattr(self, mapping_attr)[logical_name])

    _getter.__name__ = logical_name
    return property(_getter, doc=doc)


def _resolve_kernel_mask_flags(
    mask_info: MaskInfo | None,
    causal: bool,
    sliding_window: int | tuple[int, int] | None,
    *,
    respect_baked_mask: bool = True,
    check_causal_baked_in: bool = False,
) -> tuple[bool, int | tuple[int, int] | None]:
    """Suppress redundant kernel-side causal/window masking when already baked into ``mask_info``."""
    causal_out = causal
    sw_out = sliding_window
    if respect_baked_mask and mask_info is not None:
        if getattr(mask_info, "_causal_baked", False) or (
            check_causal_baked_in and getattr(mask_info, "causal_mask_baked_in", False)
        ):
            causal_out = False
        if getattr(mask_info, "sliding_window_baked_in", False):
            sw_out = None
    return causal_out, sw_out


class UnifiedAttention(AttentionModule, Generic[Cfg]):
    """Unified attention base supporting standard RoPE, MLA, and ALiBi forward paths."""

    norms_mapping: ClassVar[dict[str, str]] = {
        "query_normalization": "q_norm",
        "key_normalization": "k_norm",
        "value_normalization": "v_norm",
        "output_normalization": "o_norm",
    }
    _spx_scan_safe_static_fields: ClassVar[frozenset[str]] = frozenset({"layer_idx"})
    projection_mapping: ClassVar[dict[str, str]] = {
        "query_projection": "q_proj",
        "key_projection": "k_proj",
        "value_projection": "v_proj",
        "output_projection": "o_proj",
        "query_key_value_projection": "qkv_proj",
        "qkv_projection": "qkv_proj",
        # MLA-specific projections (DeepSeek V2/V3)
        "mla_q_proj": "q_proj",
        "mla_q_a_proj": "q_a_proj",
        "mla_q_a_layernorm": "q_a_layernorm",
        "mla_q_b_proj": "q_b_proj",
        "mla_kv_a_proj_with_mqa": "kv_a_proj_with_mqa",
        "mla_kv_a_layernorm": "kv_a_layernorm",
        "mla_kv_b_proj": "kv_b_proj",
    }
    fused_qkv_layout: ClassVar[Literal["contiguous", "gqa_grouped"]] = "contiguous"

    # Declarative projection & normalization slot accessors (instance attrs remain unchanged).
    query_projection = _mapped_slot("projection_mapping", "query_projection", "Query projection layer.")
    key_projection = _mapped_slot("projection_mapping", "key_projection", "Key projection layer.")
    value_projection = _mapped_slot("projection_mapping", "value_projection", "Value projection layer.")
    output_projection = _mapped_slot("projection_mapping", "output_projection", "Output projection layer.")
    query_key_value_projection = _mapped_slot(
        "projection_mapping", "query_key_value_projection", "Fused QKV projection layer."
    )
    query_normalization = _mapped_slot("norms_mapping", "query_normalization", "Query normalization layer.")
    key_normalization = _mapped_slot("norms_mapping", "key_normalization", "Key normalization layer.")
    value_normalization = _mapped_slot("norms_mapping", "value_normalization", "Value normalization layer.")
    output_normalization = _mapped_slot("norms_mapping", "output_normalization", "Output normalization layer.")
    mla_q_proj = _mapped_slot("projection_mapping", "mla_q_proj", "Direct MLA query projection.")
    mla_q_a_proj = _mapped_slot("projection_mapping", "mla_q_a_proj", "MLA LoRA query down-projection.")
    mla_q_a_layernorm = _mapped_slot("projection_mapping", "mla_q_a_layernorm", "MLA LoRA query normalization.")
    mla_q_b_proj = _mapped_slot("projection_mapping", "mla_q_b_proj", "MLA LoRA query up-projection.")
    mla_kv_a_proj_with_mqa = _mapped_slot(
        "projection_mapping", "mla_kv_a_proj_with_mqa", "MLA compressed KV+RoPE projection."
    )
    mla_kv_a_layernorm = _mapped_slot("projection_mapping", "mla_kv_a_layernorm", "MLA compressed KV normalization.")
    mla_kv_b_proj = _mapped_slot("projection_mapping", "mla_kv_b_proj", "MLA KV decompression projection.")

    def _projection_attr(self, logical_name: str) -> str:
        """Resolve a logical projection name to its concrete attribute name."""
        if logical_name == "query_key_value_projection":
            return self.projection_mapping.get(
                "query_key_value_projection",
                self.projection_mapping.get("qkv_projection", "qkv_proj"),
            )
        return self.projection_mapping[logical_name]

    def __init__(
        self,
        config: Cfg,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
        attention_type: Literal["standard", "mla", "alibi"] = "standard",
        causal: bool = True,
        sliding_window: int | tuple[int, int] | None = None,
        use_qk_norm: bool = False,
        use_fused_qkv: bool = True,
        use_gqa: bool = False,
        use_mla_lora: bool = False,
    ) -> None:
        """Initialize attention geometry and delegate submodule construction to :meth:`define_network`."""
        super().__init__(config=config)
        if not use_fused_qkv:
            warnings.warn(
                "use_fused_qkv=False is no longer supported; dense attention is structurally fused. "
                "The argument is ignored.",
                DeprecationWarning,
                stacklevel=2,
            )

        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.layer_idx = layer_idx
        self.attention_type = attention_type
        self.causal = causal
        self.sliding_window = sliding_window
        self.use_qk_norm = use_qk_norm
        self.use_fused_qkv = True
        self.use_tp_interleaved_qkv = False
        self.use_gqa = use_gqa
        self.use_mla_lora = use_mla_lora

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = getattr(config, "num_key_value_heads", self.num_heads)
        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.define_network(config, dtype, param_dtype, precision, rngs)

    def define_network(
        self,
        config: Cfg,
        dtype: DTypeLike,
        param_dtype: DTypeLike,
        precision: jax.lax.Precision,
        rngs: PRNGKeyArray,
    ) -> None:
        """Materialize fused QKV/output projections, RoPE/ALiBi, performer, optional norms and dropout."""
        qkv_attr = self._projection_attr("query_key_value_projection")
        setattr(self, qkv_attr, self._create_fused_qkv_proj(config, dtype, param_dtype, precision, rngs))
        self.use_tp_interleaved_qkv = True
        include_bias = any(bool(getattr(config, attr, False)) for attr in ("attention_bias", "qkv_bias", "bias"))
        if getattr(self.query_key_value_projection, "layout", None) is None:
            raise ValueError(
                f"{type(self).__name__} uses fused QKV with source Q/K/V checkpoint keys, "
                "but query_key_value_projection does not carry a FusedColumnLayout."
            )
        self.query_key_value_projection.build_reform_param(qkv_attr, config=config, include_bias=include_bias)

        setattr(
            self,
            self.projection_mapping["output_projection"],
            self._create_o_proj(config, dtype, param_dtype, precision, rngs),
        )

        if self.attention_type == "alibi":
            self._create_alibi_slopes(config)
            self.rotary = None
        else:
            self.rotary = self._create_rotary(config, dtype)

        self.attention_performer: FlexibleAttentionModule | None = self._create_attention_performer(config, rngs)

        if self.use_qk_norm:
            setattr(
                self, self.norms_mapping["query_normalization"], self._create_q_norm(config, dtype, param_dtype, rngs)
            )
            setattr(self, self.norms_mapping["key_normalization"], self._create_k_norm(config, dtype, param_dtype, rngs))

        if hasattr(config, "resid_pdrop") and config.resid_pdrop > 0:
            self.resid_dropout = nn.Dropout(rate=config.resid_pdrop, rngs=rngs)

    def _build_mla_projections(
        self,
        config: Cfg,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.Precision,
        rngs: spx.Rngs,
    ):
        """Build the DeepSeek-style MLA projection stack under :attr:`projection_mapping` names."""

        def _col(key: str, in_f: int, out_f: int, *, use_bias: bool) -> None:
            setattr(
                self,
                self.projection_mapping[key],
                ColumnParallelLinear(
                    in_f,
                    out_f,
                    rngs=rngs,
                    use_bias=use_bias,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    kernel_init=jax.nn.initializers.normal(config.initializer_range),
                    precision=precision,
                ),
            )

        def _norm(key: str, dim: int) -> None:
            setattr(
                self,
                self.projection_mapping[key],
                RMSNorm(dim, eps=self._mla_norm_eps(config), rngs=rngs, dtype=dtype, param_dtype=param_dtype),
            )

        if not self.use_mla_lora:
            _col("mla_q_proj", config.hidden_size, config.num_attention_heads * self.q_head_dim, use_bias=False)
        else:
            _col("mla_q_a_proj", config.hidden_size, config.q_lora_rank, use_bias=config.attention_bias)
            _norm("mla_q_a_layernorm", config.q_lora_rank)
            _col("mla_q_b_proj", config.q_lora_rank, config.num_attention_heads * self.q_head_dim, use_bias=False)

        _col(
            "mla_kv_a_proj_with_mqa",
            config.hidden_size,
            config.kv_lora_rank + config.qk_rope_head_dim,
            use_bias=config.attention_bias,
        )
        _norm("mla_kv_a_layernorm", config.kv_lora_rank)
        _col(
            "mla_kv_b_proj",
            config.kv_lora_rank,
            config.num_attention_heads * (config.qk_nope_head_dim + config.v_head_dim),
            use_bias=False,
        )
        setattr(
            self,
            self.projection_mapping["output_projection"],
            RowParallelLinear(
                config.num_attention_heads * self.v_head_dim,
                config.hidden_size,
                rngs=rngs,
                use_bias=config.attention_bias,
                dtype=dtype,
                param_dtype=param_dtype,
                kernel_init=jax.nn.initializers.normal(config.initializer_range),
                precision=precision,
            ),
        )
        self.attention_performer = self._create_attention_performer(config, rngs)

    @property
    def reform_param(self) -> dict[str, dict[str, object]]:
        """Derive fused-QKV checkpoint reform rules from the projection layout."""
        qkv_attr = self._projection_attr("query_key_value_projection")
        qkv_proj = getattr(self, qkv_attr, None)
        if qkv_proj is None or getattr(qkv_proj, "layout", None) is None:
            return {}
        include_bias = any(bool(getattr(self.config, attr, False)) for attr in ("attention_bias", "qkv_bias", "bias"))
        return qkv_proj.build_reform_param(qkv_attr, config=self.config, include_bias=include_bias)

    def _create_o_proj(
        self,
        config: Cfg,
        dtype: DTypeLike,
        param_dtype: DTypeLike,
        precision: jax.lax.Precision,
        rngs: PRNGKeyArray,
    ) -> RowParallelLinear:
        """Create the row-parallel output projection mapping ``num_heads * head_dim -> hidden_size``."""
        return RowParallelLinear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            rngs=rngs,
            use_bias=getattr(config, "attention_bias", False),
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(getattr(config, "initializer_range", 0.02)),
            precision=precision,
        )

    def _create_fused_qkv_proj(
        self,
        config: Cfg,
        dtype: DTypeLike,
        param_dtype: DTypeLike,
        precision: jax.lax.Precision,
        rngs: PRNGKeyArray,
    ) -> ColumnParallelLinear:
        """Build the single fused ``[Q | K | V]`` column-parallel projection."""
        return build_fused_qkv_projection(
            config=config,
            q_size=self.num_heads * self.head_dim,
            kv_size=self.num_key_value_heads * self.head_dim,
            rngs=rngs,
            use_bias=bool(getattr(config, "attention_bias", False)),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            target_prefix=self._projection_attr("query_key_value_projection"),
            query_prefix=self.projection_mapping["query_projection"],
            key_prefix=self.projection_mapping["key_projection"],
            value_prefix=self.projection_mapping["value_projection"],
        )

    def _project_qkv(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
    ) -> tuple[Array, Array, Array]:
        """Run the fused QKV projection and split into ``(query, key, value)``."""
        qkv = checkpoint_name(self.query_key_value_projection(hidden_states), "attn_qkv")
        qkv_layout = getattr(self.query_key_value_projection, "layout", None)
        if qkv_layout is not None:
            return cast(tuple[Array, Array, Array], qkv_layout.split(qkv, config=self.config))
        if self.fused_qkv_layout == "gqa_grouped":
            qkv_states = jnp.reshape(
                qkv,
                (*qkv.shape[:-1], self.num_key_value_heads, self.num_key_value_groups + 2, self.head_dim),
            )
            query_states = jnp.reshape(
                qkv_states[..., : self.num_key_value_groups, :],
                (*qkv.shape[:-1], self.num_heads, self.head_dim),
            )
            return query_states, qkv_states[..., -2, :], qkv_states[..., -1, :]
        q_size = self.num_heads * self.head_dim
        kv_size = self.num_key_value_heads * self.head_dim
        return tuple(jnp.split(qkv, (q_size, q_size + kv_size), axis=-1))

    def _project_output(self, attn_output: Array, *, apply_dropout: bool = True) -> Array:
        """Apply output projection, hidden-state sharding, and optional residual dropout."""
        attn_output = self.shard_attention_prod(attn_output, pre_projection=True)
        attn_output = checkpoint_name(self.output_projection(attn_output), "attn_output")
        attn_output = self.shard_attention_prod(attn_output)
        if apply_dropout and hasattr(self, "resid_dropout"):
            attn_output = self.resid_dropout(attn_output)
        return attn_output

    def _create_rotary(self, config: Cfg, dtype: DTypeLike):
        """Build the default full-head-dim RoPE module for this layer."""
        return config.get_basic_rope(
            dtype=dtype,
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            base=getattr(config, "rope_theta", 10000.0),
        )

    def _apply_rotary(
        self,
        query_states: Float[Array, "batch_size seq_len num_heads head_dim"],
        key_states: Float[Array, "batch_size seq_len num_kv_heads head_dim"],
        position_ids: Int[Array, "batch_size seq_len"],
        frequencies: Float[Array, "max_seq_len head_dim"] | None = None,
    ) -> tuple[
        Float[Array, "batch_size seq_len num_heads head_dim"],
        Float[Array, "batch_size seq_len num_kv_heads head_dim"],
    ]:
        """Apply rotary position embeddings to query and key states when ``self.rotary`` is set."""
        rotary = getattr(self, "rotary", None)
        if rotary is None:
            return query_states, key_states
        return rotary(query=query_states, key=key_states, positions=position_ids, frequencies=frequencies)

    def _create_alibi_slopes(self, config: Cfg) -> None:
        """Build per-head ALiBi slopes ``m_i = 2^(-8(i+1)/n)``."""
        del config
        n = self.num_heads
        self.alibi_slopes = jnp.array([2 ** (-8 * (i + 1) / n) for i in range(n)])

    def _get_alibi_slopes(self) -> Array:
        """Return 1-D per-head float32 ALiBi slopes for native slope-aware kernels."""
        return jnp.asarray(self.alibi_slopes, dtype=jnp.float32)

    def _resolve_alibi_positions(
        self,
        *,
        batch_size: int,
        q_len: int,
        kv_len: int,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
    ) -> tuple[Int[Array, "batch q_len"], Int[Array, "batch kv_len"]]:
        """Resolve packed-aware query and key positions for ALiBi without mutating ``mask_info``."""
        raw_q_pos = getattr(mask_info, "q_positions", None) if mask_info is not None else None
        raw_kv_pos = getattr(mask_info, "kv_positions", None) if mask_info is not None else None
        packed = _has_packed_segments(mask_info)

        if raw_kv_pos is not None and raw_kv_pos.shape[-1] >= kv_len:
            kv_pos = jnp.broadcast_to(jnp.asarray(raw_kv_pos, dtype=jnp.int32)[:, :kv_len], (batch_size, kv_len))
        elif packed:
            kv_seg = _segment_ids_from_mask(mask_info, "_kv_segment_ids", "_q_segment_ids")
            kv_pos = jnp.broadcast_to(_segment_local_positions(kv_seg)[:, :kv_len], (batch_size, kv_len))
        else:
            kv_pos = jnp.broadcast_to(jnp.arange(kv_len, dtype=jnp.int32)[None, :], (batch_size, kv_len))

        if raw_q_pos is not None and raw_q_pos.shape[-1] >= q_len:
            q_pos = jnp.broadcast_to(jnp.asarray(raw_q_pos, dtype=jnp.int32)[:, :q_len], (batch_size, q_len))
        elif packed:
            q_seg = _segment_ids_from_mask(mask_info, "_q_segment_ids", "_kv_segment_ids")
            q_pos = jnp.broadcast_to(_segment_local_positions(q_seg)[:, :q_len], (batch_size, q_len))
        elif position_ids is not None and position_ids.shape[-1] == q_len:
            q_pos = jnp.broadcast_to(jnp.asarray(position_ids, dtype=jnp.int32), (batch_size, q_len))
        elif q_len <= kv_len:
            q_pos = jnp.broadcast_to(jnp.arange(kv_len - q_len, kv_len, dtype=jnp.int32)[None, :], (batch_size, q_len))
        else:
            q_pos = jnp.broadcast_to(jnp.arange(q_len, dtype=jnp.int32)[None, :], (batch_size, q_len))

        return q_pos, kv_pos

    def _compute_alibi_bias(
        self,
        sequence_length: int,
        *,
        q_positions: Int[Array, "batch q_len"] | None = None,
        kv_positions: Int[Array, "batch kv_len"] | None = None,
        mask_info: MaskInfo | None = None,
        per_key: bool = False,
    ) -> Array:
        """Build the ALiBi additive bias tensor from :attr:`alibi_slopes`."""
        slopes = self.alibi_slopes
        if kv_positions is None and _has_packed_segments(mask_info):
            kv_positions = _segment_local_positions(
                _segment_ids_from_mask(mask_info, "_kv_segment_ids", "_q_segment_ids")
            )[:, :sequence_length]
        if q_positions is None and _has_packed_segments(mask_info):
            q_positions = _segment_local_positions(
                _segment_ids_from_mask(mask_info, "_q_segment_ids", "_kv_segment_ids")
            )[:, :sequence_length]

        if per_key:
            kv_pos = (
                jnp.arange(sequence_length, dtype=jnp.int32)[None, None, None, :]
                if kv_positions is None
                else jnp.asarray(kv_positions, dtype=jnp.int32)[:, None, None, :sequence_length]
            )
            return kv_pos * slopes[None, :, None, None]

        if q_positions is None and kv_positions is None:
            positions = jnp.arange(sequence_length, dtype=jnp.int32)
            return (positions[None, :] - positions[:, None])[None, :, :] * slopes[:, None, None]

        kv_positions = (
            jnp.arange(sequence_length, dtype=jnp.int32)[None, :]
            if kv_positions is None
            else jnp.asarray(kv_positions, dtype=jnp.int32)[:, :sequence_length]
        )
        q_positions = kv_positions if q_positions is None else jnp.asarray(q_positions, dtype=jnp.int32)
        return (kv_positions[:, None, :] - q_positions[:, :, None])[:, None, :, :] * slopes[None, :, None, None]

    def _fit_alibi_bias(
        self,
        alibi_bias: Array,
        batch_size: int,
        q_len: int,
        kv_len: int,
        *,
        broadcast_q: bool = True,
    ) -> Array:
        """Shape an ALiBi bias to ``[batch, heads, q_len_or_1, kv_len]``."""
        alibi_bias = jnp.asarray(alibi_bias, dtype=self.dtype)
        if alibi_bias.ndim == 3:
            alibi_bias = alibi_bias[None, ...]
        elif alibi_bias.ndim == 2:
            alibi_bias = alibi_bias[None, :, None, :]
        if alibi_bias.shape[-1] > kv_len:
            alibi_bias = alibi_bias[..., alibi_bias.shape[-1] - kv_len :]
        elif alibi_bias.shape[-1] < kv_len:
            pad = [(0, 0)] * (alibi_bias.ndim - 1) + [(0, kv_len - alibi_bias.shape[-1])]
            alibi_bias = jnp.pad(alibi_bias, pad)
        if alibi_bias.shape[-2] > q_len:
            alibi_bias = alibi_bias[..., alibi_bias.shape[-2] - q_len :, :]
        target_q = q_len if (broadcast_q or alibi_bias.shape[-2] != 1) else 1
        return jnp.broadcast_to(alibi_bias, (batch_size, alibi_bias.shape[1], target_q, kv_len))

    def _create_attention_performer(self, config: Cfg, rngs: spx.Rngs) -> FlexibleAttentionModule:
        """Build the :class:`FlexibleAttentionModule` for this layer (isolating MLA dtype overrides)."""
        attn_mechanism = None
        performer_config = config
        if self.attention_type == "mla":
            mla_mech = config.mla_attn_mechanism
            mla_mech_str = None if mla_mech is None else str(getattr(mla_mech, "value", mla_mech)).lower()
            base_mech = getattr(config, "attn_mechanism", None)
            base_mech_str = None if base_mech is None else str(getattr(base_mech, "value", base_mech)).lower()
            performer_config = copy.copy(config)
            if (mla_attn_dtype := getattr(config, "mla_attn_dtype", None)) is not None:
                performer_config.attn_dtype = mla_attn_dtype
            if (mla_attn_softmax_dtype := getattr(config, "mla_attn_softmax_dtype", None)) is not None:
                performer_config.attn_softmax_dtype = mla_attn_softmax_dtype
            if mla_mech_str is not None and mla_mech_str != "auto":
                attn_mechanism = mla_mech
            elif jax.default_backend() == "gpu" and base_mech_str in (None, "auto"):
                attn_mechanism = AttentionMechanisms.BLOCKSPARSE
                if getattr(config, "mla_attn_dtype", None) is None:
                    _, runtime_dtype = get_optimal_config()
                    performer_config.attn_dtype = runtime_dtype
        softmax_scale = self._mla_softmax_scale(config) if self.attention_type == "mla" else self.head_dim**-0.5
        return FlexibleAttentionModule(
            rngs=rngs,
            base_config=performer_config,
            softmax_scale=float(softmax_scale),
            dropout_prob=float(getattr(config, "attention_dropout", 0.0) or 0.0),
            attn_mechanism=attn_mechanism,
        )

    def _mla_norm_eps(self, config: Cfg) -> float:
        """Epsilon for MLA ``q_a_layernorm`` / ``kv_a_layernorm``."""
        return config.rms_norm_eps

    def _mla_softmax_scale(self, config: Cfg) -> float:
        """MLA score scale over ``qk_nope + qk_rope``, including YaRN ``mscale**2`` when configured."""
        q_head_dim = getattr(self, "q_head_dim", None) or (config.qk_nope_head_dim + config.qk_rope_head_dim)
        scale = q_head_dim**-0.5
        rope_scaling = getattr(config, "rope_scaling", None)
        if isinstance(rope_scaling, dict) and rope_scaling.get("mscale_all_dim"):
            mscale = yarn_get_mscale(rope_scaling["factor"], rope_scaling["mscale_all_dim"])
            scale = scale * mscale * mscale
        return scale

    def _create_head_norm(self, config: Cfg, dtype: DTypeLike, param_dtype: DTypeLike, rngs: spx.Rngs) -> RMSNorm:
        return RMSNorm(
            self.head_dim,
            eps=getattr(config, "rms_norm_eps", 1e-6),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def _create_q_norm(self, config: Cfg, dtype: DTypeLike, param_dtype: DTypeLike, rngs: spx.Rngs) -> RMSNorm:
        """Build the per-head query RMSNorm."""
        return self._create_head_norm(config, dtype, param_dtype, rngs)

    def _create_k_norm(self, config: Cfg, dtype: DTypeLike, param_dtype: DTypeLike, rngs: spx.Rngs) -> RMSNorm:
        """Build the per-head key RMSNorm."""
        return self._create_head_norm(config, dtype, param_dtype, rngs)

    def _preprocess_qkv(
        self,
        query_states: Float[Array, "batch_size seq_len num_heads_times_head_dim"],
        key_states: Float[Array, "batch_size seq_len num_kv_heads_times_head_dim"],
        value_states: Float[Array, "batch_size seq_len num_kv_heads_times_head_dim"],
    ) -> tuple[
        Float[Array, "batch_size seq_len num_heads_times_head_dim"],
        Float[Array, "batch_size seq_len num_kv_heads_times_head_dim"],
        Float[Array, "batch_size seq_len num_kv_heads_times_head_dim"],
    ]:
        """Hook called after QKV projection and before head reshape."""
        return query_states, key_states, value_states

    def _postprocess_qkv(
        self,
        query_states: Float[Array, "batch_size seq_len num_heads head_dim"],
        key_states: Float[Array, "batch_size seq_len num_kv_heads head_dim"],
        value_states: Float[Array, "batch_size seq_len num_kv_heads head_dim"],
    ) -> tuple[
        Float[Array, "batch_size seq_len num_heads head_dim"],
        Float[Array, "batch_size seq_len num_kv_heads head_dim"],
        Float[Array, "batch_size seq_len num_kv_heads head_dim"],
    ]:
        """Hook called after head reshape and before sharding/RoPE (e.g. Q/K norm)."""
        return query_states, key_states, value_states

    def _merge_heads(
        self, hidden_states: Float[Array, "batch_size seq_len num_heads head_dim"]
    ) -> Float[Array, "batch_size seq_len hidden_dim"]:
        """Merge attention heads back to ``[batch_size, seq_len, num_heads * head_dim]``."""
        return hidden_states.reshape(hidden_states.shape[0], hidden_states.shape[1], self.num_heads * self.head_dim)

    def _run_attention_with_shared_kv(
        self,
        *,
        query_states: Float[Array, "batch seq_len num_heads head_dim"],
        key_states: Float[Array, "batch kvseq_len num_kv_heads head_dim"],
        value_states: Float[Array, "batch kvseq_len num_kv_heads vhead_dim"],
        mask_info: MaskInfo | None,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView
        | RaggedPagesCacheView
        | UnifiedAttentionCacheView
        | ParallelHybridCacheView
        | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        causal: bool | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        respect_baked_mask: bool = True,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> tuple[
        Float[Array, "batch seq_len num_heads vhead_dim"],
        Float[Array, "..."] | None,
        TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | ParallelHybridCacheView | None,
        tuple | None,
    ]:
        """Run KV-cache concatenation plus standard or dual-stream shared-KV attention."""
        effective_causal = self.causal if causal is None else causal
        base_sw = self.sliding_window if sliding_window is None else sliding_window
        effective_sliding_window = (
            int(self.config.loop_kv_sliding_window)
            if (shared_global_kv is not None and cache_view is not None)
            else base_sw
        )
        causal_for_kernel, _ = _resolve_kernel_mask_flags(
            mask_info, effective_causal, base_sw, respect_baked_mask=respect_baked_mask
        )

        key_states, value_states, mask_info, init_attention_bias, cache_view, cache_metadata = self.concatenate(
            query=query_states,
            key=key_states,
            value=value_states,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            mask_info=mask_info,
            sliding_window=effective_sliding_window,
            causal=effective_causal,
        )

        attn_view = cache_view.transformer if isinstance(cache_view, ParallelHybridCacheView) else cache_view
        is_ragged_pages = isinstance(attn_view, RaggedPagesCacheView)
        is_unified_pages = isinstance(attn_view, UnifiedAttentionCacheView)

        captured_kv = None
        if return_shared_kv and not is_ragged_pages:
            cache_end_pos = getattr(cache_view, "indexes", None) if cache_view is not None else None
            captured_kv = (key_states, value_states, mask_info, cache_end_pos)

        softmax_aux = self._softmax_aux()
        softmax_scale = float(getattr(self.attention_performer, "softmax_scale", self.head_dim**-0.5))
        logits_soft_cap = getattr(self.attention_performer, "logits_soft_cap", None)

        if shared_global_kv is not None:
            if logits_soft_cap:
                raise NotImplementedError(
                    "loop_kv_cache_mode='hybrid_sliding_window' does not support logits_soft_cap; "
                    "use loop_kv_cache_mode='separate'."
                )
            if is_unified_pages:
                raise NotImplementedError(
                    "loop_kv_cache_mode='hybrid_sliding_window' supports RaggedPagesCacheView, "
                    "TransformerCacheView / HybridCache, and cacheless training; "
                    "UnifiedAttentionCacheView is not yet supported."
                )
            meta = self.attention_performer.metadata
            if is_ragged_pages:
                global_cache_view, global_cache_metadata = shared_global_kv
                dual_stream_rpa = resolve_operation(
                    "dual_stream_ragged_page_attention",
                    self.config,
                    runtime_dtype=getattr(meta, "runtime_dtype", None),
                    runtime_softmax_dtype=getattr(meta, "runtime_softmax_dtype", None),
                )
                attentions = dual_stream_rpa(
                    query=query_states,
                    key=key_states,
                    value=value_states,
                    global_cache_view=global_cache_view,
                    local_cache_view=cache_view,
                    global_cache_metadata=global_cache_metadata,
                    local_cache_metadata=cache_metadata,
                    softmax_scale=softmax_scale,
                    sliding_window=int(self.config.loop_kv_sliding_window),
                    overlap=bool(self.config.loop_kv_overlap),
                    softmax_aux=softmax_aux,
                )
                if attentions.cache_view is not None:
                    cache_view = attentions.cache_view
                return attentions.attention_outputs, None, cache_view, captured_kv

            if softmax_aux is not None:
                raise NotImplementedError(
                    "loop_kv_cache_mode='hybrid_sliding_window' with non-paged attention sinks (softmax_aux) "
                    "is not yet supported; use loop_kv_cache_mode='separate'."
                )
            k_global, v_global, global_mask_info, global_end_pos = shared_global_kv
            dual_stream_attn = resolve_operation(
                "dual_stream_attention",
                self.config,
                runtime_dtype=getattr(meta, "runtime_dtype", None),
                runtime_softmax_dtype=getattr(meta, "runtime_softmax_dtype", None),
            )
            attn_output = dual_stream_attn(
                query=query_states,
                k_global=k_global,
                v_global=v_global,
                k_local=key_states,
                v_local=value_states,
                global_mask_info=global_mask_info,
                local_mask_info=mask_info,
                cache_end_pos=global_end_pos,
                softmax_scale=softmax_scale,
                sliding_window=int(self.config.loop_kv_sliding_window),
                overlap=bool(self.config.loop_kv_overlap),
            ).attention_outputs
            return attn_output, None, cache_view, captured_kv

        _, sliding_window_for_kernel = _resolve_kernel_mask_flags(
            mask_info, effective_causal, base_sw, respect_baked_mask=respect_baked_mask
        )
        attentions = self.attention_performer.forward(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mode=mode,
            bias=None,
            cache_metadata=cache_metadata,
            cache_view=cache_view,
            init_bias=init_attention_bias,
            mask_info=mask_info,
            causal=causal_for_kernel,
            sliding_window=sliding_window_for_kernel,
            softmax_aux=softmax_aux,
            output_attentions=output_attentions,
            precision=self.precision,
        )
        if attentions.cache_view is not None:
            cache_view = attentions.cache_view
        if return_shared_kv and is_ragged_pages:
            captured_kv = (cache_view, cache_metadata)
        return (
            attentions.attention_outputs,
            attentions.attention_weights if output_attentions else None,
            cache_view,
            captured_kv,
        )

    def _exchange_split_kv_heads_for_tp_cache(
        self,
        key_states: Array,
        value_states: Array,
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None,
    ) -> tuple[Array, Array] | None:
        """Assemble TP-repeated KV heads via local subgroup ``ppermute`` when ``num_kv_heads < tp``."""
        if not (is_inference_mode() and inference_mode_forces_decode()) or not isinstance(
            cache_view, RaggedPagesCacheView
        ):
            return None
        cache_meta = getattr(cache_view, "metadata", None)
        if (
            cache_meta is None
            or key_states.ndim != 3
            or value_states.ndim != 3
            or key_states.shape != value_states.shape
            or int(key_states.shape[-1]) != int(self.num_key_value_heads) * int(self.head_dim)
        ):
            return None
        for norm_attr in ("k_norm", "v_norm"):
            norm_mod = getattr(self, norm_attr, None)
            if norm_mod is not None:
                norm_weight = getattr(norm_mod, "weight", None)
                if norm_weight is None:
                    norm_weight = getattr(norm_mod, "kernel", None)
                val = getattr(norm_weight, "value", norm_weight)
                if val is not None and getattr(val, "ndim", 1) > 1:
                    return None

        stage_mesh = resolve_stage_mesh(getattr(self.config, "mesh", None), arr=key_states)
        jax_mesh = getattr(stage_mesh, "jax_mesh", stage_mesh) if stage_mesh is not None else None
        paxis = getattr(self.config, "partition_axis", None)
        if jax_mesh is None or not hasattr(jax_mesh, "shape") or paxis is None:
            return None
        tp_axis = getattr(paxis, "tensor_parallel_axis", None)
        kv_axis = getattr(paxis, "kv_head_axis", None)
        if isinstance(tp_axis, (tuple, list)):
            tp_axis = tp_axis[0] if len(tp_axis) == 1 else None
        if isinstance(kv_axis, (tuple, list)):
            kv_axis = kv_axis[0] if len(kv_axis) == 1 else None
        if not isinstance(tp_axis, str) or tp_axis != kv_axis or tp_axis not in jax_mesh.shape:
            return None
        tp_size = int(jax_mesh.shape[tp_axis])
        if (
            tp_size <= 1
            or int(getattr(cache_meta, "kv_head_shards", 1)) != tp_size
            or int(getattr(cache_meta, "num_kv_heads", 0)) != tp_size
            or self.num_key_value_heads >= tp_size
            or tp_size % self.num_key_value_heads != 0
        ):
            return None
        group_size = tp_size // self.num_key_value_heads
        if group_size < 2 or self.head_dim % group_size != 0:
            return None

        resolver = getattr(self.config, "runtime_sharding_resolver", None)
        b_ax: str | tuple[str, ...] | None = None
        s_ax: str | tuple[str, ...] | None = None
        if resolver is not None:
            try:
                stage_resolver = resolver.with_mesh(stage_mesh) if hasattr(resolver, "with_mesh") else resolver
                spec3 = stage_resolver.resolve(
                    axes=list(common_types.HiddenStateSharding.axes),
                    mode=common_types.MODE_DECODE,
                    shape=(int(key_states.shape[0]), int(key_states.shape[1]), int(self.config.hidden_size)),
                )
                b_ax = spec3[0] if len(spec3) > 0 else None
                s_ax = spec3[1] if len(spec3) > 1 else None
            except Exception:
                return None
        if b_ax == tp_axis or s_ax == tp_axis:
            return None
        for ax, dim in ((b_ax, int(key_states.shape[0])), (s_ax, int(key_states.shape[1]))):
            if isinstance(ax, tuple) and tp_axis in ax:
                return None
            if ax is not None and mesh_axis_size(jax_mesh, ax) > 1 and dim % mesh_axis_size(jax_mesh, ax) != 0:
                return None

        in_ps = jax.sharding.PartitionSpec(b_ax, s_ax, tp_axis)
        out_ps = jax.sharding.PartitionSpec(b_ax, s_ax, tp_axis, None)
        chunk_dim = int(self.head_dim) // group_size

        def _local_exchange(k_part: Array, v_part: Array) -> tuple[Array, Array]:
            kv_chunk = jnp.concatenate([k_part, v_part], axis=-1)
            if group_size == 2:
                peer = jax.lax.ppermute(kv_chunk, tp_axis, [(r, r ^ 1) for r in range(tp_size)])
                is_even = (jax.lax.axis_index(tp_axis) & 1) == 0
                c0 = jnp.where(is_even, kv_chunk, peer)
                c1 = jnp.where(is_even, peer, kv_chunk)
                return (
                    jnp.concatenate([c0[..., :chunk_dim], c1[..., :chunk_dim]], axis=-1)[:, :, None, :],
                    jnp.concatenate([c0[..., chunk_dim:], c1[..., chunk_dim:]], axis=-1)[:, :, None, :],
                )

            rank_in_group = jax.lax.axis_index(tp_axis) % group_size
            perm_next = [(r, (r // group_size) * group_size + (r + 1) % group_size) for r in range(tp_size)]
            slots = [jnp.zeros_like(kv_chunk) for _ in range(group_size)]
            cur = kv_chunk
            for step in range(group_size):
                src = (rank_in_group - step) % group_size
                for slot_idx in range(group_size):
                    slots[slot_idx] = jnp.where(src == slot_idx, cur, slots[slot_idx])
                if step + 1 < group_size:
                    cur = jax.lax.ppermute(cur, tp_axis, perm_next)
            return (
                jnp.concatenate([s[..., :chunk_dim] for s in slots], axis=-1)[:, :, None, :],
                jnp.concatenate([s[..., chunk_dim:] for s in slots], axis=-1)[:, :, None, :],
            )

        return jax.shard_map(
            _local_exchange,
            mesh=jax_mesh,
            in_specs=(in_ps, in_ps),
            out_specs=(out_ps, out_ps),
            check_vma=False,
        )(key_states, value_states)

    def forward_standard(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        alibi: Float[Array, "batch_or_1 heads qseq_len_or_1 kvseq_len_or_1"] | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> AttentionLayerOutput | tuple[AttentionLayerOutput, tuple | None]:
        """Standard RoPE-based attention forward path."""
        del alibi
        batch_size, sequence_length = hidden_states.shape[:2]
        query_states, key_states, value_states = self._preprocess_qkv(*self._project_qkv(hidden_states))
        query_states = query_states.reshape(batch_size, sequence_length, self.num_heads, self.head_dim)
        exchanged_kv = self._exchange_split_kv_heads_for_tp_cache(key_states, value_states, cache_view)
        if exchanged_kv is not None:
            key_states, value_states = exchanged_kv
        else:
            key_states = key_states.reshape(batch_size, sequence_length, self.num_key_value_heads, self.head_dim)
            value_states = value_states.reshape(batch_size, sequence_length, self.num_key_value_heads, self.head_dim)

        query_states, key_states, value_states = self._postprocess_qkv(query_states, key_states, value_states)
        query_states, key_states, value_states = self.apply_qkv_shardings(query_states, key_states, value_states)
        query_states, key_states = self._apply_rotary(query_states, key_states, position_ids, frequencies)

        attn_raw, attn_weights_out, cache_view, captured_kv = self._run_attention_with_shared_kv(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mask_info=mask_info,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )
        attn_output = self._project_output(self._merge_heads(attn_raw))
        layer_out = AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attn_weights_out,
            cache_view=cache_view,
        )
        return (layer_out, captured_kv) if return_shared_kv else layer_out

    def _postprocess_mla_queries(
        self,
        q_nope: Float[Array, "batch heads seq_len nope_dim"],
        q_pe: Float[Array, "batch heads seq_len rope_dim"],
        position_ids: Int[Array, "batch seq_len"],
    ) -> tuple[Array, Array]:
        """Hook transforming MLA query components after RoPE and before weight absorption."""
        del position_ids
        return q_nope, q_pe

    def forward_mla(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        alibi: Float[Array, "batch_or_1 heads qseq_len_or_1 kvseq_len_or_1"] | None = None,
    ) -> AttentionLayerOutput:
        """Multi-head Latent Attention forward path (standard and weight-absorbed ragged)."""
        del alibi
        bsz, q_len, _ = hidden_states.shape
        use_mla_ragged = isinstance(cache_view, MLARaggedPagesCacheView)
        if not self.use_mla_lora:
            if cache_view is None and can_fuse_column_linears(
                (self.mla_q_proj, self.mla_kv_a_proj_with_mqa),
                hidden_states,
                config=self.config,
            ):
                q_raw, compressed_kv_full = fused_column_projections_and_split(
                    (self.mla_q_proj, self.mla_kv_a_proj_with_mqa),
                    hidden_states,
                    checkpoint_tag=None,
                )
                q = checkpoint_name(q_raw, name="attn_query")
            else:
                q = checkpoint_name(self.mla_q_proj(hidden_states), name="attn_query")
                compressed_kv_full = self.mla_kv_a_proj_with_mqa(hidden_states)
        else:
            q = checkpoint_name(
                self.mla_q_b_proj(
                    self.mla_q_a_layernorm(checkpoint_name(self.mla_q_a_proj(hidden_states), name="attn_query_a"))
                ),
                name="attn_query",
            )
            compressed_kv_full = self.mla_kv_a_proj_with_mqa(hidden_states)

        causal_for_kernel, sliding_window_for_kernel = _resolve_kernel_mask_flags(
            mask_info, self.causal, self.sliding_window
        )

        if use_mla_ragged:
            q = q.reshape(bsz, q_len, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
            q_nope, q_pe = q[..., : self.qk_nope_head_dim], q[..., self.qk_nope_head_dim :]
            k_pe = (
                compressed_kv_full[..., self.kv_lora_rank :]
                .reshape(bsz, q_len, 1, self.qk_rope_head_dim)
                .transpose(0, 2, 1, 3)
            )
            compressed_kv = self.mla_kv_a_layernorm(compressed_kv_full[..., : self.kv_lora_rank])
            if frequencies is not None:
                q_pe, k_pe = apply_mla_rope(
                    q_pe,
                    k_pe,
                    frequencies,
                    position_ids,
                    interleave=bool(getattr(self.config, "rope_interleave", False)),
                )
            q_nope, q_pe = self._postprocess_mla_queries(q_nope, q_pe, position_ids)

            kv_b_weight = self.mla_kv_b_proj.weight.value.reshape(
                self.kv_lora_rank, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
            )
            w_k = kv_b_weight[:, :, : self.qk_nope_head_dim]
            w_v = kv_b_weight[:, :, self.qk_nope_head_dim :]

            absorb_dtype = q_nope.dtype if jnp.dtype(q_nope.dtype).itemsize >= 2 else jnp.float32
            q_absorbed = jnp.einsum(
                "bnsd,and->bnsa",
                q_nope.astype(absorb_dtype),
                w_k.astype(absorb_dtype),
                precision=self.precision,
                preferred_element_type=jnp.float32,
            ).astype(q_nope.dtype)
            mla_queries_nope = q_absorbed.transpose(0, 2, 1, 3)
            mla_queries_pe = q_pe.transpose(0, 2, 1, 3)
            mla_keys_pe = k_pe[:, 0, :, :]
            key_for_cache = jnp.concatenate([compressed_kv[:, :, None, :], k_pe.transpose(0, 2, 1, 3)], axis=-1)

            _, _, mask_info, init_attention_bias, cache_view, cache_metadata = self.concatenate(
                query=mla_queries_nope,
                key=key_for_cache,
                value=key_for_cache,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
                mask_info=mask_info,
                causal=self.causal,
            )
            attentions = self.attention_performer.forward(
                query_states=mla_queries_nope,
                key_states=key_for_cache,
                value_states=key_for_cache,
                mode=mode,
                bias=None,
                cache_metadata=cache_metadata,
                cache_view=cache_view,
                init_bias=init_attention_bias,
                mask_info=mask_info,
                causal=causal_for_kernel,
                sliding_window=sliding_window_for_kernel,
                softmax_aux=self._softmax_aux(),
                queries_nope=mla_queries_nope,
                queries_pe=mla_queries_pe,
                keys_values=compressed_kv,
                keys_pe=mla_keys_pe,
                softmax_scale=self.attention_performer.softmax_scale,
                output_attentions=output_attentions,
            )
            attn_out = attentions.attention_outputs.reshape(bsz * q_len, self.num_heads, self.kv_lora_rank)
            absorb_v_dtype = attn_out.dtype if jnp.dtype(attn_out.dtype).itemsize >= 2 else jnp.float32
            attn_out = jnp.einsum(
                "tna,anh->tnh",
                attn_out.astype(absorb_v_dtype),
                w_v.astype(absorb_v_dtype),
                precision=self.precision,
                preferred_element_type=jnp.float32,
            ).astype(attn_out.dtype)
            attn_output = attn_out.reshape(bsz, q_len, -1)
        else:
            # Stay in [B, S, H, D] layout end-to-end: avoid round-trip [B, H, S, D]
            # transposes on q_nope / k_nope / value_states and eliminate the four
            # zeros().at[...].set(...) scatters (and their backward gather/pad ops).
            q_bshd = q.reshape(bsz, q_len, self.num_heads, self.q_head_dim)
            k_pe_bshd = compressed_kv_full[..., self.kv_lora_rank :].reshape(bsz, q_len, 1, self.qk_rope_head_dim)
            compressed_kv = compressed_kv_full[..., : self.kv_lora_rank]
            kv_bshd = self.mla_kv_b_proj(self.mla_kv_a_layernorm(compressed_kv)).reshape(
                bsz, q_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
            )
            k_nope_bshd = kv_bshd[..., : self.qk_nope_head_dim]
            value_states = kv_bshd[..., self.qk_nope_head_dim : self.qk_nope_head_dim + self.v_head_dim]

            has_custom_q_post = type(self)._postprocess_mla_queries is not UnifiedAttention._postprocess_mla_queries
            if frequencies is None and not has_custom_q_post:
                query_states = q_bshd
                k_pe_out = k_pe_bshd
            else:
                q_nope_bshd = q_bshd[..., : self.qk_nope_head_dim]
                q_pe_bhsd = q_bshd[..., self.qk_nope_head_dim :].transpose(0, 2, 1, 3)
                k_pe_bhsd = k_pe_bshd.transpose(0, 2, 1, 3)
                if frequencies is not None:
                    q_pe_bhsd, k_pe_bhsd = apply_mla_rope(
                        q_pe_bhsd,
                        k_pe_bhsd,
                        frequencies,
                        position_ids,
                        interleave=bool(getattr(self.config, "rope_interleave", False)),
                    )
                if has_custom_q_post:
                    q_nope_bhsd, q_pe_bhsd = self._postprocess_mla_queries(
                        q_nope_bshd.transpose(0, 2, 1, 3), q_pe_bhsd, position_ids
                    )
                    q_nope_bshd = q_nope_bhsd.transpose(0, 2, 1, 3)
                q_pe_out = q_pe_bhsd.transpose(0, 2, 1, 3)
                k_pe_out = k_pe_bhsd.transpose(0, 2, 1, 3)
                if q_nope_bshd.dtype != q_pe_out.dtype:
                    q_nope_bshd = q_nope_bshd.astype(q_pe_out.dtype)
                query_states = jnp.concatenate([q_nope_bshd, q_pe_out], axis=-1)

            if k_nope_bshd.dtype != k_pe_out.dtype:
                k_nope_bshd = k_nope_bshd.astype(k_pe_out.dtype)
            k_pe_expanded = jnp.broadcast_to(k_pe_out, (bsz, q_len, self.num_heads, self.qk_rope_head_dim))
            key_states = jnp.concatenate([k_nope_bshd, k_pe_expanded], axis=-1)

            key_states, value_states, mask_info, init_attention_bias, cache_view, cache_metadata = self.concatenate(
                query=query_states,
                key=key_states,
                value=value_states,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
                mask_info=mask_info,
                causal=self.causal,
            )
            attentions = self.attention_performer.forward(
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
                mode=mode,
                bias=None,
                cache_metadata=cache_metadata,
                cache_view=cache_view,
                init_bias=init_attention_bias,
                mask_info=mask_info,
                causal=causal_for_kernel,
                sliding_window=sliding_window_for_kernel,
                softmax_aux=self._softmax_aux(),
                output_attentions=output_attentions,
            )
            attn_output = self._merge_heads(attentions.attention_outputs)

        if attentions.cache_view is not None:
            cache_view = attentions.cache_view
        attn_output = self._project_output(attn_output, apply_dropout=False)
        return AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attentions.attention_weights if output_attentions else None,
            cache_view=cache_view,
        )

    def _run_alibi_attention(
        self,
        *,
        query_states: Float[Array, "batch q_len num_heads head_dim"],
        key_states: Float[Array, "batch kv_len num_kv_heads head_dim"],
        value_states: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch q_len"] | None,
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None,
        init_attention_bias,
        causal_for_kernel: bool,
        sliding_window_for_kernel: int | tuple[int, int] | None,
        softmax_aux: Array | None,
        output_attentions: bool,
        alibi: Array | None,
        deterministic: bool | None = None,
        dropout_rng: PRNGKeyArray | None = None,
    ) -> AttentionOutput:
        """Dispatch ALiBi attention across native-slope, blockwise-tiled, and bias-capable ops."""
        batch_size, q_len = query_states.shape[:2]
        kv_len = key_states.shape[1]
        active_impl = (
            self.attention_performer.impl_decode
            if (
                mode == common_types.MODE_DECODE
                and cache_view is not None
                and self.attention_performer.impl_decode is not None
            )
            else self.attention_performer.impl
        )
        forward_kwargs: dict[str, object] = {}
        if deterministic is not None:
            forward_kwargs["deterministic"] = deterministic
        if dropout_rng is not None:
            forward_kwargs["dropout_rng"] = dropout_rng

        if _op_supports_alibi_slopes(active_impl) and alibi is None:
            return self.attention_performer.forward(
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
                mode=mode,
                bias=None,
                cache_metadata=cache_metadata,
                cache_view=cache_view,
                init_bias=init_attention_bias,
                mask_info=mask_info,
                causal=causal_for_kernel,
                sliding_window=sliding_window_for_kernel,
                softmax_aux=softmax_aux,
                output_attentions=output_attentions,
                alibi_slopes=self._get_alibi_slopes(),
                **forward_kwargs,
            )

        dropout_prob = float(getattr(self.attention_performer, "dropout_prob", 0.0) or 0.0)
        deterministic_eff = (not self.training) if deterministic is None else bool(deterministic)
        has_active_dropout = dropout_prob > 0.0 and not deterministic_eff
        supports_bias = _op_supports_bias(active_impl)
        is_vanilla = AttentionMechanisms.VANILLA.value in _impl_names(active_impl)
        is_prefix_fork = getattr(cache_view, "grouped_fork_attention", None) is not None
        is_per_key_input = alibi is None or alibi.ndim <= 2 or (alibi.ndim == 4 and alibi.shape[-2] == 1)

        soft_cap = getattr(self, "logits_soft_cap", None)
        if soft_cap is None:
            soft_cap = getattr(self.config, "attn_logit_softcapping", None)
        if soft_cap == 0.0:
            soft_cap = None

        q_pos, kv_pos = self._resolve_alibi_positions(
            batch_size=batch_size,
            q_len=q_len,
            kv_len=kv_len,
            position_ids=position_ids,
            mask_info=mask_info,
        )

        use_blockwise = (
            not is_prefix_fork
            and not output_attentions
            and not has_active_dropout
            and (
                (not supports_bias)
                or (not is_vanilla and q_len > 1 and q_len * kv_len > 16_777_216 and is_per_key_input)
            )
        )
        if use_blockwise:
            block_bias = (
                self._fit_alibi_bias(alibi, batch_size=batch_size, q_len=q_len, kv_len=kv_len, broadcast_q=False)
                if alibi is not None
                else None
            )
            block_slopes = None if alibi is not None else self._get_alibi_slopes()
            softmax_scale = self.attention_performer.softmax_scale
            if softmax_scale is None:
                softmax_scale = 1.0 / math.sqrt(self.head_dim)
            meta = self.attention_performer.impl.metadata
            mesh = meta.mesh
            output_sharding = meta.get_shardings(mode, layout="bthd").output if mesh is not None else None
            attn_out = _alibi_blockwise_attention(
                query=query_states,
                key=key_states,
                value=value_states,
                alibi_bias=block_bias,
                alibi_slopes=block_slopes,
                mask_info=mask_info,
                q_positions=q_pos,
                kv_positions=kv_pos,
                causal=causal_for_kernel,
                sliding_window=sliding_window_for_kernel,
                softmax_scale=float(softmax_scale),
                logits_soft_cap=soft_cap,
                softmax_aux=softmax_aux,
                precision=self.precision,
                out_dtype=meta.runtime_dtype,
                mesh=mesh,
                output_sharding=output_sharding,
                config=self.config,
            )
            return AttentionOutput(attention_outputs=attn_out, attention_weights=None, cache_view=cache_view)

        if alibi is not None:
            alibi_bias = alibi
        else:
            can_per_key = bool(causal_for_kernel and not soft_cap and softmax_aux is None)
            if "mask_info" in inspect.signature(self._compute_alibi_bias).parameters:
                alibi_bias = self._compute_alibi_bias(
                    kv_len, q_positions=q_pos, kv_positions=kv_pos, mask_info=mask_info, per_key=can_per_key
                )
            else:
                alibi_bias = self._compute_alibi_bias(kv_len)

        if not supports_bias:
            meta = self.attention_performer.metadata
            vanilla_op = resolve_operation(
                AttentionMechanisms.VANILLA.value,
                self.config,
                runtime_dtype=getattr(meta, "runtime_dtype", None),
                runtime_softmax_dtype=getattr(meta, "runtime_softmax_dtype", None),
                requires_cache=False,
            )
            broadcast_q = not _op_supports_broadcast_q_bias(
                vanilla_op,
                mask_info,
                dropout_prob=dropout_prob,
                deterministic=deterministic_eff,
                softmax_aux=softmax_aux,
            )
            fitted = self._fit_alibi_bias(
                alibi_bias, batch_size=batch_size, q_len=q_len, kv_len=kv_len, broadcast_q=broadcast_q
            )
            out = vanilla_op(
                query=query_states,
                key=key_states,
                value=value_states,
                mask_info=mask_info,
                bias=fitted,
                init_bias=init_attention_bias,
                causal=causal_for_kernel,
                sliding_window=sliding_window_for_kernel,
                softmax_scale=self.attention_performer.softmax_scale,
                logits_soft_cap=soft_cap,
                softmax_aux=softmax_aux,
                deterministic=deterministic_eff,
                dropout_prob=dropout_prob if has_active_dropout else 0.0,
                dropout_rng=dropout_rng,
                precision=self.precision,
            )
            target_dtype = self.attention_performer.impl.metadata.runtime_dtype
            return AttentionOutput(
                attention_outputs=out.attention_outputs.astype(target_dtype),
                attention_weights=(
                    out.attention_weights.astype(target_dtype)
                    if output_attentions and out.attention_weights is not None
                    else None
                ),
                cache_view=cache_view,
            )

        broadcast_q = not _op_supports_broadcast_q_bias(
            active_impl,
            mask_info,
            dropout_prob=dropout_prob,
            deterministic=deterministic_eff,
            softmax_aux=softmax_aux,
        )
        alibi_bias = self._fit_alibi_bias(
            alibi_bias, batch_size=batch_size, q_len=q_len, kv_len=kv_len, broadcast_q=broadcast_q
        )
        return self.attention_performer.forward(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mode=mode,
            bias=alibi_bias,
            cache_metadata=cache_metadata,
            cache_view=cache_view,
            init_bias=init_attention_bias,
            mask_info=mask_info,
            causal=causal_for_kernel,
            sliding_window=sliding_window_for_kernel,
            softmax_aux=softmax_aux,
            output_attentions=output_attentions,
            **forward_kwargs,
        )

    def forward_alibi(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        alibi: Float[Array, "batch_or_1 heads qseq_len_or_1 kvseq_len_or_1"] | None = None,
    ) -> AttentionLayerOutput:
        """ALiBi positional-bias attention forward path (Falcon, MPT)."""
        batch_size, sequence_length = hidden_states.shape[:2]
        query_states, key_states, value_states = self._project_qkv(hidden_states)
        query_states = query_states.reshape(batch_size, sequence_length, self.num_heads, self.head_dim)
        key_states = key_states.reshape(batch_size, sequence_length, self.num_key_value_heads, self.head_dim)
        value_states = value_states.reshape(batch_size, sequence_length, self.num_key_value_heads, self.head_dim)
        query_states, key_states, value_states = self._postprocess_qkv(query_states, key_states, value_states)
        query_states, key_states, value_states = self.apply_qkv_shardings(query_states, key_states, value_states)

        key_states, value_states, mask_info, init_attention_bias, cache_view, cache_metadata = self.concatenate(
            query=query_states,
            key=key_states,
            value=value_states,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            mask_info=mask_info,
            causal=self.causal,
        )
        causal_for_kernel, sliding_window_for_kernel = _resolve_kernel_mask_flags(
            mask_info, self.causal, self.sliding_window, check_causal_baked_in=True
        )
        attentions = self._run_alibi_attention(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mode=mode,
            mask_info=mask_info,
            position_ids=position_ids,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            init_attention_bias=init_attention_bias,
            causal_for_kernel=causal_for_kernel,
            sliding_window_for_kernel=sliding_window_for_kernel,
            softmax_aux=self._softmax_aux(),
            output_attentions=output_attentions,
            alibi=alibi,
        )
        if attentions.cache_view is not None:
            cache_view = attentions.cache_view

        attn_output = self._project_output(self._merge_heads(attentions.attention_outputs))
        return AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attentions.attention_weights if output_attentions else None,
            cache_view=cache_view,
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        alibi: Float[Array, "batch_or_1 heads qseq_len_or_1 kvseq_len_or_1"] | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> AttentionLayerOutput | tuple[AttentionLayerOutput, tuple | None]:
        """Route attention to :meth:`forward_standard`, :meth:`forward_mla`, or :meth:`forward_alibi`."""
        if self.attention_type == "mla":
            if shared_global_kv is not None or return_shared_kv:
                raise NotImplementedError(
                    "loop_kv_cache_mode='hybrid_sliding_window' is not yet supported for MLA attention; "
                    "use loop_kv_cache_mode='separate'."
                )
            return self.forward_mla(
                hidden_states,
                mask_info,
                position_ids,
                mode,
                cache_view,
                cache_metadata,
                output_attentions,
                frequencies,
                alibi,
            )
        if self.attention_type == "alibi":
            if shared_global_kv is not None or return_shared_kv:
                raise NotImplementedError(
                    "loop_kv_cache_mode='hybrid_sliding_window' is not yet supported for ALiBi attention; "
                    "use loop_kv_cache_mode='separate'."
                )
            return self.forward_alibi(
                hidden_states,
                mask_info,
                position_ids,
                mode,
                cache_view,
                cache_metadata,
                output_attentions,
                alibi,
            )
        return self.forward_standard(
            hidden_states,
            mask_info,
            position_ids,
            mode,
            cache_view,
            cache_metadata,
            output_attentions,
            frequencies,
            alibi,
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )

    @property
    def operation_executor(self):
        """Return the underlying performer's :class:`OperationExecutor`, or ``None``."""
        performer = getattr(self, "attention_performer", None)
        return performer.operation_executor if performer is not None else None

    @property
    def operation(self):
        """Return the underlying performer's primary operation, or ``None``."""
        performer = getattr(self, "attention_performer", None)
        return performer.operation if performer is not None else None

    @property
    def operation_requirements(self):
        """Return combined operation requirements from the performer, or default requirements."""
        from easydel.operations.requirements import OperationRequirements

        performer = getattr(self, "attention_performer", None)
        return performer.operation_requirements if performer is not None else OperationRequirements.default()

    @property
    def requires_cache(self) -> bool:
        """Return whether this attention layer requires a KV cache."""
        performer = getattr(self, "attention_performer", None)
        return performer.requires_cache if performer is not None else True
