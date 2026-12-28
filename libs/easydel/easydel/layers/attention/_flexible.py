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

"""Flexible attention dispatcher and shared cache/sharding utilities."""

import typing as tp
from enum import StrEnum
from functools import cached_property, partial

import einops
import jax
import spectrax as spx
from chex import Array  # pyright: ignore[reportMissingTypeStubs]
from eformer.loggings import get_logger
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import NamedSharding, lax
from jax import numpy as jnp
from jax import tree_util as jtu
from jax.sharding import PartitionSpec
from jaxtyping import Array as JArray
from jaxtyping import Bool, Complex, Float, Int
from spectrax import apply_logical_sharding, common_types

from easydel.caching import (
    OperationsMetadata,
    ParallelHybridCacheView,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCacheView,
    TransformerMetadata,
    UnifiedAttentionCacheView,
    unwrap_metadata,
)
from easydel.caching.shared_prefix import (
    PREFIX_SHARED_ATTENTION_MECHANISMS,
    PrefixForkView,
    is_shared_prefix_view,
)
from easydel.infra.base_config import EasyDeLBaseConfig
from easydel.infra.sharding import StageMesh, inference_mode_forces_decode, resolve_stage_mesh
from easydel.infra.utils import AttnMaskDetail, AttnMaskType
from easydel.operations import (
    AttentionOutput,
    OperationCapabilities,
    OperationMetadata,
    OperationRegistry,
    ScaledDotProductAttn,
    resolve_operation,
)
from easydel.operations.requirements import ExecutionMode

from ..quantization import EasyQuantizer, TurboQuantConfig

logger = get_logger(__name__)

_DTYPE_STRING_MAP: dict[str, jnp.dtype] = {
    "<class 'jax.numpy.bfloat16'>": jnp.bfloat16,
    "<class 'jax.numpy.float16'>": jnp.float16,
    "<class 'jax.numpy.float32'>": jnp.float32,
    "<class 'jax.numpy.float64'>": jnp.float64,
    "<class 'jax.numpy.int32'>": jnp.int32,
    "<class 'jax.numpy.int64'>": jnp.int64,
    "<class 'jax.numpy.bool_'>": jnp.bool_,
    "<class 'jax.numpy.complex64'>": jnp.complex64,
    "<class 'jax.numpy.complex128'>": jnp.complex128,
}


def _layer_cache_metadata(cache_metadata: tp.Any, cache_view: tp.Any) -> tp.Any:
    """Select the per-layer paged runtime payload before cache writes or reads."""
    attention_view = cache_view.transformer if isinstance(cache_view, ParallelHybridCacheView) else cache_view
    if isinstance(attention_view, (RaggedPagesCacheView, UnifiedAttentionCacheView)):
        metadata = unwrap_metadata(cache_metadata, "ragged")
        if metadata is not None and hasattr(metadata, "for_layer"):
            return metadata.for_layer(attention_view.layer_index)
    return cache_metadata


def _attention_mesh_context(config: EasyDeLBaseConfig):
    """Resolve the active stage mesh as a context manager for MPMD stages."""
    return resolve_stage_mesh(config.mesh)


def _impl_names(impl: tp.Any) -> set[str]:
    """Return the registered name(s) exposed by an operation instance or test stub."""
    raw = getattr(impl, "get_impl_name", lambda: None)()
    if isinstance(raw, tuple):
        return {str(name) for name in raw}
    return set() if raw is None else {str(raw)}


def _resolve_capabilities(impl: tp.Any) -> OperationCapabilities:
    """Resolve declarative :class:`OperationCapabilities` from an operation or registry fallback."""
    get_caps = getattr(impl, "get_capabilities", None)
    if get_caps is not None:
        return get_caps()
    for name in _impl_names(impl):
        try:
            return OperationRegistry.get(name).get_capabilities()
        except ValueError:
            continue
    return OperationCapabilities()


def _get_jax_dtype_from_string(dtype_string: str) -> jnp.dtype | str:
    """Convert a string dtype representation into a JAX dtype if recognized."""
    result: jnp.dtype | str = _DTYPE_STRING_MAP.get(dtype_string, dtype_string)
    if isinstance(result, str):
        bare_name = result.removeprefix("<class 'jax.numpy.").removesuffix("'>")
        try:
            return jnp.dtype(bare_name)
        except TypeError:
            return result
    return result


class AttentionMechanisms(StrEnum):
    """Available attention mechanism implementations."""

    AUTO: str = "auto"
    FLASH_ATTN2: str = "flash_attn2"
    RING: str = "ring"
    VANILLA: str = "vanilla"
    SPLASH: str = "blocksparse"
    BLOCKSPARSE: str = "blocksparse"
    CUDNN: str = "cudnn"
    BLOCKWISE: str = "blockwise"
    SDPA: str = "sdpa"
    CUDA_FLASH_ATTN2: str = "cuda_flash_attn2"
    RAGGED_PAGE_ATTENTION_V3: str = "ragged_page_attention_v3"
    RAGGED_PAGE_ATTENTION_V2: str = "ragged_page_attention_v2"
    MULTI_LATENT_RAGGED_PAGE_ATTENTION_V1: str = "multi_latent_ragged_page_attention_v1"
    MULTI_LATENT_RAGGED_PAGE_ATTENTION_V2: str = "multi_latent_ragged_page_attention_v2"
    PAGED_ATTENTION: str = "page_attention"
    UNIFIED_ATTENTION: str = "unified_attention"
    PAGED_FLASH_ATTENTION: str = "paged_flash_attention"
    REGRESSIVE_DECODE: str = "autoregressive_decodeattn"


def tpu_version_check(version: str = "v4") -> bool:
    """Return ``True`` if the local JAX device kind contains ``version``."""
    device_kind = getattr(jax.local_devices()[0], "device_kind", "")
    return version in device_kind.lower()


def get_optimal_config() -> tuple[AttentionMechanisms, jnp.dtype]:
    """Return the recommended ``(attention_mechanism, dtype)`` pair for the current backend."""
    match jax.default_backend():
        case "tpu":
            if tpu_version_check("v3"):
                if jax.process_count() > 1:
                    logger.warning_once(
                        "FLASH_ATTN2 on multi-host TPU v3 may compile non-identical XLA programs "
                        "across hosts and can fail at runtime; falling back to VANILLA attention."
                    )
                    return AttentionMechanisms.VANILLA, jnp.bfloat16
                return AttentionMechanisms.FLASH_ATTN2, jnp.float32
            return AttentionMechanisms.BLOCKSPARSE, jnp.bfloat16
        case "gpu":
            return AttentionMechanisms.SDPA, jnp.bfloat16
        case _:
            return AttentionMechanisms.VANILLA, jnp.bfloat16


DEFAULT_ATTENTION_MECHANISM = "auto"


def _build_varlen_dropout_mask(
    query_states: JArray,
    key_states: JArray,
    cum_seqlens_q: tp.Any,
    cum_seqlens_k: tp.Any,
    mask_info: MaskInfo | None,
    causal: bool,
    sliding_window: int | tuple[int, int] | None,
) -> tuple[MaskInfo, JArray, bool]:
    """Materialize a visibility ``MaskInfo`` for varlen/packed dropout passes on vanilla attention."""
    batch, q_len = query_states.shape[:2]
    kv_len = key_states.shape[1]

    def _sequence_layout(lengths: tp.Any, seq_len: int) -> tuple[tp.Any, tp.Any, tp.Any]:
        positions = jnp.broadcast_to(jnp.arange(seq_len), (batch, seq_len))
        if lengths is None:
            return jnp.ones_like(positions, dtype=jnp.bool_), jnp.zeros_like(positions), positions
        lengths = jnp.asarray(lengths)
        if lengths.ndim != 1:
            raise ValueError("cum_seqlens must be one-dimensional.")
        if lengths.shape[0] == batch:
            return positions < lengths[:, None], jnp.zeros_like(positions), positions
        if lengths.shape[0] == batch + 1:
            return positions < jnp.diff(lengths)[:, None], jnp.zeros_like(positions), positions
        if batch == 1 and lengths.shape[0] > 1:
            segments = jnp.searchsorted(lengths[1:], positions, side="right")
            starts = lengths[jnp.minimum(segments, lengths.shape[0] - 1)]
            valid = (positions >= lengths[0]) & (positions < lengths[-1])
            return valid, segments, positions - starts
        raise ValueError("cum_seqlens must contain per-example lengths or cumulative boundaries.")

    q_valid, q_segments, q_positions = _sequence_layout(cum_seqlens_q, q_len)
    k_valid, k_segments, k_positions = _sequence_layout(cum_seqlens_k, kv_len)
    visibility = q_valid[:, None, :, None] & k_valid[:, None, None, :]
    visibility &= q_segments[:, None, :, None] == k_segments[:, None, None, :]

    if mask_info is None:
        dropout_mask = MaskInfo(_attention_mask=visibility, q_positions=q_positions, kv_positions=k_positions)
    else:
        existing_mask = mask_info.attention_mask
        if existing_mask is not None:
            if existing_mask.ndim == 2:
                existing_mask = existing_mask[:, None, None, :]
            elif existing_mask.ndim == 3:
                existing_mask = existing_mask[:, None, :, :]
            visibility = visibility & existing_mask.astype(jnp.bool_)
        dropout_mask = mask_info.replace(attention_mask=visibility)

    if causal and not dropout_mask.causal_mask_baked_in:
        qp = dropout_mask.q_positions if dropout_mask.q_positions is not None else q_positions
        kp = dropout_mask.kv_positions if dropout_mask.kv_positions is not None else k_positions
        visibility &= kp[:, None, None, :] <= qp[:, None, :, None]
        dropout_mask = dropout_mask.replace(attention_mask=visibility, causal_mask_baked_in=True)

    clear_sliding_window = False
    if sliding_window is not None and not dropout_mask.sliding_window_baked_in:
        left, right = sliding_window if isinstance(sliding_window, tuple) else (max(sliding_window - 1, 0),) * 2
        qp = dropout_mask.q_positions if dropout_mask.q_positions is not None else q_positions
        kp = dropout_mask.kv_positions if dropout_mask.kv_positions is not None else k_positions
        visibility &= (kp[:, None, None, :] >= qp[:, None, :, None] - left) & (
            kp[:, None, None, :] <= qp[:, None, :, None] + right
        )
        dropout_mask = dropout_mask.replace(attention_mask=visibility, sliding_window_baked_in=True)
        clear_sliding_window = True

    valid_queries = q_valid & jnp.any(visibility, axis=(1, 3))
    return dropout_mask, valid_queries, clear_sliding_window


class FlexibleAttentionModule(spx.Module):
    """Backend-agnostic attention dispatcher routing to registered :class:`OperationImpl` kernels."""

    def __init__(
        self,
        base_config: EasyDeLBaseConfig,
        softmax_scale: float,
        dropout_prob: float = 0.0,
        *,
        rngs: spx.Rngs | None = None,
        attn_mechanism: AttentionMechanisms | None = None,
        requires_cache: bool | None = None,
    ):
        """Resolve the prefill and optional decode attention operations from ``base_config``."""
        if attn_mechanism is None:
            attn_mechanism = base_config.attn_mechanism

        if isinstance(base_config.attn_dtype, str):
            base_config.attn_dtype = _get_jax_dtype_from_string(base_config.attn_dtype)
            jnp.dtype(base_config.attn_dtype)

        if isinstance(base_config.attn_softmax_dtype, str):
            base_config.attn_softmax_dtype = _get_jax_dtype_from_string(base_config.attn_softmax_dtype)
            jnp.dtype(base_config.attn_softmax_dtype)

        if attn_mechanism == AttentionMechanisms.AUTO:
            impl_name, runtime_dtype = get_optimal_config()
            logger.debug(f"Automatically select OperationImpl {impl_name} | {runtime_dtype}")
            attn_mechanism = impl_name
            base_config.attn_dtype = runtime_dtype

        metadata = OperationMetadata.from_config(config=base_config)
        self.config: EasyDeLBaseConfig = base_config
        self.metadata: OperationMetadata = metadata
        self.softmax_scale: float = softmax_scale
        self.dropout_prob: float = dropout_prob
        self._requires_cache: bool | None = requires_cache
        self.impl: tp.Any = OperationRegistry.create(
            impl_name=attn_mechanism,
            metadata=metadata,
            requires_cache=requires_cache,
        )
        self.deterministic: bool | None = None
        if rngs is not None:
            self.rngs = rngs
        self.impl_decode: tp.Any | None = (
            OperationRegistry.create(
                impl_name=base_config.decode_attn_mechanism,
                metadata=metadata,
                requires_cache=requires_cache,
            )
            if base_config.decode_attn_mechanism is not None
            else None
        )

    @jax.named_scope("easydel-flexible-attention")
    def forward(
        self,
        query_states: Float[JArray, "batch seq_q heads dim"],
        key_states: Float[JArray, "batch seq_k heads dim"],
        value_states: Float[JArray, "batch seq_v heads dim"],
        mode: common_types.RUNTIME_MODE_TYPES | None,  # type:ignore
        mask_info: MaskInfo | None = None,
        bias: Float[JArray, "batch heads seq_q seq_k"] | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None = None,
        init_bias: tp.Callable[[], Float[JArray, "batch heads seq_q seq_k"]] | None = None,
        causal: bool = True,
        softmax_aux: Float[JArray, "..."] | None = None,
        softmax_scale: float | None = None,
        logits_soft_cap: float | None = None,
        dropout_prob: float | None = None,
        dropout_rng: tp.Any | None = None,
        deterministic: bool | None = None,
        output_attentions: bool | None = None,
        precision: lax.PrecisionLike | None = None,
        prevent_cse: bool = True,
        cum_seqlens_q: Int[JArray, "batch_plus_one"] | None = None,  # noqa
        cum_seqlens_k: Int[JArray, "batch_plus_one"] | None = None,  # noqa
        normalize_output: bool = True,
        fused_backward: bool = False,
        compute_dtype: jnp.dtype | None = None,
        optimized: bool = False,
        mask_value: float | None = None,
        vmem_limit_bytes: int | None = None,
        policy: tp.Any | None = None,
        **extra_op_kwargs: tp.Any,
    ) -> AttentionOutput:
        """Dispatch attention to the active backend, validating cache and capability contracts."""
        is_decode_mode = mode == common_types.MODE_DECODE
        active_impl = self.impl_decode if is_decode_mode and self.impl_decode is not None else self.impl
        cache_metadata = _layer_cache_metadata(cache_metadata, cache_view)
        masking_details = getattr(cache_view, "masking_details", None)
        attention_view = cache_view.transformer if isinstance(cache_view, ParallelHybridCacheView) else cache_view
        is_paged = isinstance(attention_view, (RaggedPagesCacheView, UnifiedAttentionCacheView))

        if not is_paged and mask_info is not None and getattr(mask_info, "sliding_window_baked_in", False):
            sliding_window = None
        if is_paged and masking_details is None:
            get_mask_details = getattr(self.config, "get_mask_details", None)
            layer_masks = get_mask_details() if get_mask_details is not None else None
            if layer_masks is not None:
                masking_details = layer_masks.get(attention_view.layer_index)
        if masking_details is not None and is_paged:
            if masking_details.mask_type == AttnMaskType.SLIDING and sliding_window is None:
                sliding_window = masking_details.size
            elif masking_details.mask_type == AttnMaskType.CHUNK:
                configured_chunk_size = (
                    masking_details.chunks if masking_details.chunks is not None else masking_details.size
                )
                if configured_chunk_size is None or configured_chunk_size <= 0:
                    raise ValueError("Chunked local attention requires a positive configured chunk size.")
                chunk_size = extra_op_kwargs.get("chunk_size")
                if chunk_size is None:
                    chunk_size = configured_chunk_size
                if chunk_size != configured_chunk_size:
                    raise ValueError("chunk_size must match the layer's cache masking details.")
                extra_op_kwargs["chunk_size"] = chunk_size

        deterministic_computed = self.deterministic if deterministic is None else deterministic
        if deterministic_computed is None:
            deterministic_computed = mode != common_types.MODE_TRAIN or not self.training

        output_attentions_computed = (
            bool(getattr(self.config, "output_attentions", False)) if output_attentions is None else output_attentions
        )
        softmax_scale_computed = self.softmax_scale if softmax_scale is None else softmax_scale

        dropout_prob_final: float = 0.0
        dropout_rng_final: tp.Any | None = None
        if not deterministic_computed:
            dropout_prob_final = float(self.dropout_prob if dropout_prob is None else dropout_prob)
            if not 0.0 <= dropout_prob_final < 1.0:
                raise ValueError("dropout_prob must be in [0, 1).")
            if dropout_prob_final > 0.0:
                dropout_rng_final = dropout_rng
                if dropout_rng_final is None:
                    rngs = getattr(self, "rngs", None)
                    if rngs is not None:
                        dropout_rng_final = rngs.key("dropout")
                if dropout_rng_final is None:
                    raise ValueError(
                        "dropout_rng must be provided when deterministic=False and dropout_prob > 0, "
                        "or supply rngs at construction."
                    )

        if isinstance(cache_view, PrefixForkView) and cache_view.deferred_attention:
            can_use_grouped_fork = (
                bias is None
                and softmax_aux is None
                and not logits_soft_cap
                and sliding_window is None
                and causal
                and normalize_output
                and dropout_prob_final == 0.0
                and not output_attentions_computed
                and cum_seqlens_q is None
                and cum_seqlens_k is None
            )
            if can_use_grouped_fork:
                return self._grouped_fork_forward(
                    cache_view=cache_view,
                    query_states=query_states,
                    key_states=key_states,
                    value_states=value_states,
                    mask_info=mask_info,
                    softmax_aux=softmax_aux,
                    softmax_scale=softmax_scale_computed,
                    logits_soft_cap=logits_soft_cap,
                    compute_dtype=compute_dtype,
                    precision=precision,
                )
            key_states, value_states, mask_info, cache_view = cache_view.concatenate_to_cache(
                key=key_states,
                value=value_states,
                mask_info=mask_info,
            )
            cache_view = cache_view.replace(deferred_attention=False)
            attention_view = cache_view
            if init_bias is not None:
                materialized_mask_info = mask_info
                target_bias_dtype = key_states.dtype

                def init_bias() -> JArray:
                    return materialized_mask_info.create_bias(target_bias_dtype)

        if dropout_prob_final > 0.0:
            active_impl = resolve_operation(
                "paged_attention_reference" if is_paged else AttentionMechanisms.VANILLA.value,
                self.config,
                runtime_dtype=getattr(self.metadata, "runtime_dtype", None),
                runtime_softmax_dtype=getattr(self.metadata, "runtime_softmax_dtype", None),
                requires_cache=self._requires_cache,
            )
        if extra_op_kwargs.get("chunk_size") is not None:
            if extra_op_kwargs["chunk_size"] <= 0:
                raise ValueError("chunk_size must be positive.")
            if not _resolve_capabilities(active_impl).supports_chunked_local_attention:
                raise NotImplementedError("Chunked local attention requires ragged_page_attention_v3.")
        if is_paged:
            get_requirements = getattr(active_impl, "get_instance_requirements", None) or getattr(
                active_impl, "get_requirements", None
            )
            if get_requirements is not None:
                execution_mode = ExecutionMode.DECODE if is_decode_mode else ExecutionMode.PREFILL
                expected_view = get_requirements(execution_mode).cache.cache_view_class
                if expected_view is not None and not isinstance(attention_view, expected_view):
                    raise ValueError(
                        f"{type(attention_view).__name__} is incompatible with {_impl_names(active_impl)}; "
                        f"the operation requires {expected_view.__name__}."
                    )

        precision_computed = lax.Precision.DEFAULT if precision is None else precision
        policy_computed = jax.checkpoint_policies.nothing_saveable if policy is None else policy

        def _maybe_route_varlen_multihost_tpu_attention(callable_attn: tp.Any) -> tp.Any:
            if dropout_prob_final > 0.0:
                return callable_attn
            if jax.default_backend() != "tpu" or jax.process_count() <= 1:
                return callable_attn
            if cum_seqlens_q is None and cum_seqlens_k is None:
                return callable_attn
            if not _resolve_capabilities(callable_attn).requires_sdpa_for_multihost_varlen:
                return callable_attn
            if not (query_states.shape[-1] == key_states.shape[-1] == value_states.shape[-1]):
                raise ValueError(
                    "Cannot preserve cumulative-sequence attention on multi-host TPU with VANILLA "
                    "attention when query/key/value head dimensions differ."
                )
            unsupported_sdpa_features = ScaledDotProductAttn.get_unsupported_fallback_features(
                softmax_aux=softmax_aux,
                logits_soft_cap=logits_soft_cap,
                dropout_prob=dropout_prob_final,
                normalize_output=normalize_output,
            )
            if unsupported_sdpa_features:
                raise ValueError(
                    "Cannot route cumulative-sequence attention through SDPA on multi-host TPU "
                    f"because {', '.join(unsupported_sdpa_features)} are not supported by the SDPA fallback."
                )
            logger.warning_once(
                "Routing cumulative-sequence attention through SDPA on multi-host TPU "
                "because VANILLA attention does not support cum_seqlens_*."
            )
            return resolve_operation(
                AttentionMechanisms.SDPA.value,
                self.config,
                runtime_dtype=getattr(self.metadata, "runtime_dtype", None),
                runtime_softmax_dtype=getattr(self.metadata, "runtime_softmax_dtype", None),
                requires_cache=self._requires_cache,
            )

        def _maybe_route_gpu_sdpa_attention(callable_attn: tp.Any) -> tp.Any:
            if dropout_prob_final > 0.0 or is_paged:
                return callable_attn
            if jax.default_backend() != "gpu":
                return callable_attn
            if AttentionMechanisms.SDPA.value not in _impl_names(callable_attn):
                return callable_attn
            if query_states is None or value_states is None:
                return callable_attn
            has_soft_cap = logits_soft_cap is not None and logits_soft_cap != 0.0
            has_sinks = softmax_aux is not None
            has_asymmetric_dims = query_states.shape[-1] != value_states.shape[-1]
            if not (has_soft_cap or has_sinks or has_asymmetric_dims):
                return callable_attn
            has_custom_bias = bias is not None or (
                mask_info is None and init_bias is not None and not getattr(init_bias, "_is_trivial_zero_bias", False)
            )
            if has_custom_bias or cum_seqlens_q is not None or cum_seqlens_k is not None:
                return callable_attn
            return resolve_operation(
                AttentionMechanisms.BLOCKSPARSE.value,
                self.config,
                runtime_dtype=getattr(self.metadata, "runtime_dtype", None),
                runtime_softmax_dtype=getattr(self.metadata, "runtime_softmax_dtype", None),
                requires_cache=getattr(self, "_requires_cache", None),
            )

        def _call_attention(callable_attn: tp.Any, input_kwargs: dict[str, tp.Any]) -> AttentionOutput:
            call_kwargs = dict(input_kwargs)
            valid_queries = None
            if dropout_prob_final > 0.0:
                callable_attn = active_impl
                if is_paged and mask_info is None and call_kwargs["bias"] is None and init_bias is not None:
                    call_kwargs["bias"] = init_bias()
                    call_kwargs["init_bias"] = None
                if not is_paged and (cum_seqlens_q is not None or cum_seqlens_k is not None):
                    if mask_info is None and call_kwargs["bias"] is None and init_bias is not None:
                        call_kwargs["bias"] = init_bias()
                        call_kwargs["init_bias"] = None
                    dropout_mask, valid_queries, clear_sw = _build_varlen_dropout_mask(
                        query_states,
                        key_states,
                        cum_seqlens_q,
                        cum_seqlens_k,
                        mask_info,
                        causal,
                        sliding_window,
                    )
                    if clear_sw:
                        call_kwargs["sliding_window"] = None
                    call_kwargs["mask_info"] = dropout_mask
                    call_kwargs["cum_seqlens_q"] = call_kwargs["cum_seqlens_k"] = None
            caps = _resolve_capabilities(callable_attn)
            if caps.accepts_return_attention_weights:
                call_kwargs["return_attention_weights"] = output_attentions_computed
            if caps.preserves_none_precision:
                call_kwargs["precision"] = precision
            result = callable_attn(**call_kwargs)
            if valid_queries is not None:
                result = AttentionOutput(
                    attention_outputs=jnp.where(valid_queries[:, :, None, None], result.attention_outputs, 0),
                    attention_weights=(
                        jnp.where(valid_queries[:, None, :, None], result.attention_weights, 0)
                        if result.attention_weights is not None
                        else None
                    ),
                    cache_view=result.cache_view,
                )
            return result

        with _attention_mesh_context(self.config):  # pyright: ignore[reportOptionalContextManager]
            input_dict: dict[str, tp.Any] = dict(
                query=query_states,
                key=key_states,
                value=value_states,
                mask_info=mask_info,
                bias=bias,
                sliding_window=sliding_window,
                cache_metadata=cache_metadata,
                cache_view=attention_view,
                init_bias=init_bias,
                causal=causal,
                deterministic=deterministic_computed,
                dropout_rng=dropout_rng_final,
                softmax_aux=softmax_aux,
                softmax_scale=softmax_scale_computed,
                logits_soft_cap=logits_soft_cap,
                dropout_prob=dropout_prob_final,
                precision=precision_computed,
                prevent_cse=prevent_cse,
                cum_seqlens_q=cum_seqlens_q,
                cum_seqlens_k=cum_seqlens_k,
                normalize_output=normalize_output,
                fused_backward=fused_backward,
                compute_dtype=compute_dtype,
                optimized=optimized,
                mask_value=mask_value,
                vmem_limit_bytes=vmem_limit_bytes,
                policy=policy_computed,
                **extra_op_kwargs,
            )
            if is_decode_mode:
                if cache_view is None:
                    raise ValueError("Decode mode requires a cache_view, but None was provided.")
                callable_attn = self.impl_decode if self.impl_decode is not None else self.impl
            else:
                callable_attn = self.impl
            callable_attn = _maybe_route_varlen_multihost_tpu_attention(callable_attn)
            callable_attn = _maybe_route_gpu_sdpa_attention(callable_attn)
            output = _call_attention(callable_attn, input_dict)

        target_dtype: jnp.dtype = compute_dtype if compute_dtype is not None else self.impl.metadata.runtime_dtype

        def cast_to_dtype(x: tp.Any) -> tp.Any:
            return x.astype(target_dtype)

        return AttentionOutput(
            attention_outputs=jtu.tree_map(cast_to_dtype, output.attention_outputs),
            attention_weights=(
                jtu.tree_map(cast_to_dtype, output.attention_weights)
                if output_attentions_computed and output.attention_weights is not None
                else None
            ),
            cache_view=(
                cache_view.replace(transformer=attention_view if output.cache_view is None else output.cache_view)
                if isinstance(cache_view, ParallelHybridCacheView)
                else output.cache_view
            ),
        )

    __call__ = forward

    def _grouped_fork_forward(
        self,
        *,
        cache_view: PrefixForkView,
        query_states: JArray,
        key_states: JArray,
        value_states: JArray,
        mask_info: MaskInfo | None,
        softmax_aux: JArray | None,
        softmax_scale: float | None,
        logits_soft_cap: float | None,
        compute_dtype: jnp.dtype | None,
        precision: lax.PrecisionLike | None,
    ) -> AttentionOutput:
        """Compute prefix-shared fork attention for a deferred ``PrefixForkView``."""
        if softmax_aux is not None or logits_soft_cap:
            raise NotImplementedError("Grouped prefix-shared fork attention supports neither sinks nor soft caps.")
        metadata = self.impl.metadata
        runtime_dtype = compute_dtype if compute_dtype is not None else metadata.runtime_dtype
        outputs = cache_view.grouped_fork_attention(
            query=query_states,
            key=key_states,
            value=value_states,
            mask_info=mask_info,
            softmax_scale=softmax_scale,
            runtime_dtype=runtime_dtype,
            softmax_dtype=None if compute_dtype is not None else metadata.runtime_softmax_dtype,
            precision=precision,
        )
        return AttentionOutput(attention_outputs=outputs, attention_weights=None, cache_view=cache_view)

    @property
    def operation_executor(self):
        """Return an :class:`OperationExecutor` bundling prefill and optional decode backends."""
        from easydel.operations.executor import OperationExecutor

        return OperationExecutor(prefill_impl=self.impl, decode_impl=self.impl_decode, mixin_impl=None)

    @property
    def operation(self):
        """Return the prefill/training attention backend instance."""
        return self.impl

    @property
    def decode_operation(self):
        """Return the decode-only attention backend instance, if configured."""
        return self.impl_decode

    @property
    def operation_requirements(self):
        """Return combined metadata and cache requirements across prefill and decode backends."""
        return self.operation_executor.get_combined_requirements()

    @property
    def requires_cache(self) -> bool:
        """Whether the active backend(s) consume a KV cache view."""
        return self.operation_executor.requires_cache

    @property
    def has_separate_decode(self) -> bool:
        """Return ``True`` if prefill and decode use distinct attention backends."""
        return self.operation_executor.has_separate_decode


class SoftCappedAttentionModule(FlexibleAttentionModule):
    """Attention performer with a configurable default attention-logit soft cap."""

    def __init__(self, *args, logits_soft_cap: float | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.logits_soft_cap = None if logits_soft_cap is None else float(logits_soft_cap)

    def forward(self, *args, logits_soft_cap: float | None = None, **kwargs):
        if logits_soft_cap is None:
            logits_soft_cap = self.logits_soft_cap
        return super().forward(*args, logits_soft_cap=logits_soft_cap, **kwargs)

    __call__ = forward


Cfg = tp.TypeVar("Cfg", bound=EasyDeLBaseConfig)


class AttentionModule(spx.Module, tp.Generic[Cfg]):
    """Shared sharding, mask, RoPE, and KV-cache helpers for concrete attention layers."""

    def __init__(self, config: Cfg):
        super().__init__()
        self.config = config

    def _split_heads(self, hidden_states):
        """Reshape ``[batch, seq, embed_dim]`` into ``[batch, seq, num_heads, head_dim]``."""
        return hidden_states.reshape((*hidden_states.shape[:2], self.num_heads, self.head_dim))

    def _softmax_aux(self) -> JArray | None:
        """Return this layer's unwrapped attention-sink logits, or ``None``."""
        aux = getattr(self, "sinks", getattr(self, "softmax_aux", None))
        return getattr(aux, "value", aux)

    def get_softmax_aux(self) -> JArray | None:
        """Public accessor delegating to :meth:`_softmax_aux`."""
        return self._softmax_aux()

    @staticmethod
    def apply_complex_rotary(
        xq: Float[JArray, "... seq heads dim"],
        xk: Float[JArray, "... seq heads dim"],
        freqs_cis: Complex[JArray, "batch seq 1 dim_2"],
    ) -> tuple[Float[JArray, "... seq heads dim"], Float[JArray, "... seq heads dim"]]:
        """Apply rotary position embeddings via complex multiplication."""

        def _rotate(x: JArray) -> JArray:
            pairs = x.astype(jnp.float32).reshape(*x.shape[:-1], -1, 2)
            rotated = (pairs[..., 0] + 1j * pairs[..., 1]) * freqs_cis[:, :, None, :]
            out = jnp.stack([jnp.real(rotated), jnp.imag(rotated)], axis=-1)
            return out.reshape(*out.shape[:-2], -1).astype(x.dtype)

        return _rotate(xq), _rotate(xk)

    def apply_qk_shardings(
        self,
        q: Float[JArray, "batch seq heads dim"],
        k: Float[JArray, "batch seq heads dim"],
    ) -> tuple[Float[JArray, "batch seq heads dim"], Float[JArray, "batch seq heads dim"]]:
        """Apply logical sharding constraints to query and key tensors."""
        pm = self.config.runtime_sharding_resolver
        q_sharded = apply_logical_sharding(q, dynamic_axes=common_types.AttnQSharding, partition_manager=pm)
        k_sharded = apply_logical_sharding(k, dynamic_axes=common_types.AttnKVSharding, partition_manager=pm)
        return q_sharded, k_sharded

    def apply_qkv_shardings(
        self,
        q: Float[JArray, "batch seq heads dim"],
        k: Float[JArray, "batch seq heads dim"],
        v: Float[JArray, "batch seq heads dim"],
    ) -> tuple[
        Float[JArray, "batch seq heads dim"],
        Float[JArray, "batch seq heads dim"],
        Float[JArray, "batch seq heads dim"],
    ]:
        """Apply logical sharding constraints to query, key, and value tensors."""
        q_sharded, k_sharded = self.apply_qk_shardings(q, k)
        v_sharded = apply_logical_sharding(
            v,
            dynamic_axes=common_types.AttnKVSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return q_sharded, k_sharded, v_sharded

    @staticmethod
    def build_cache_pos(
        attention_mask: Bool[JArray, "batch heads seq_q seq_k"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type:ignore
        cache_view: TransformerCacheView | None = None,
    ) -> Int[JArray, "batch seq"]:
        """Compute per-token absolute positions for cache-aware attention."""
        end_index: int | Int[JArray, "batch 1"] = 0
        if cache_view is not None and hasattr(cache_view, "indexes") and mode == common_types.MODE_DECODE:
            end_index = jnp.reshape(cache_view.indexes, (-1, 1))
        inipos = jnp.cumsum(jnp.any(attention_mask, -1)[:, -1, :], axis=-1)
        return (inipos - (inipos >= 1)) + end_index

    @cached_property
    def quantizer(self) -> EasyQuantizer:
        """Lazy :class:`EasyQuantizer` for KV-cache write paths (no-op for TurboQuant)."""
        kv_quant_cfg = self.config.kv_cache_quantization_config
        return EasyQuantizer(quantization_config=None if isinstance(kv_quant_cfg, TurboQuantConfig) else kv_quant_cfg)

    @property
    def default_key_value_sharding(self) -> NamedSharding:
        """Default 4-D :class:`NamedSharding` for K/V tensors on the resolved stage mesh."""
        paxis = self.config.partition_axis
        mesh: StageMesh = resolve_stage_mesh(self.config.mesh)
        return NamedSharding(
            mesh=mesh,
            spec=PartitionSpec(paxis.batch_axis, paxis.key_sequence_axis, paxis.head_axis, paxis.attention_dim_axis),
        )

    def get_sharding_safely(self, tensor: Float[JArray, "..."]) -> PartitionSpec:
        """Return ``tensor.sharding.spec``, falling back to :attr:`default_key_value_sharding`."""
        sharding = getattr(tensor, "sharding", None)
        return (self.default_key_value_sharding if sharding is None else sharding).spec

    def _handle_cache_concat(
        self,
        query: Float[JArray, "batch seq_q heads dim"],
        key: Float[JArray, "batch seq_k heads dim"],
        value: Float[JArray, "batch seq_v heads dim"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type:ignore
        mask_info: MaskInfo | None,
        cache_view: TransformerCacheView | None,
        cache_metadata: TransformerMetadata | None,
        causal: bool = True,
    ) -> tuple[
        Float[JArray, "batch seq_k heads dim"],
        Float[JArray, "batch seq_v heads dim"],
        MaskInfo | None,
        TransformerCacheView | None,
        AttnMaskDetail | None,
    ]:
        """Concatenate current KV states to ``cache_view`` when caching is enabled."""
        if cache_view is None:
            return key, value, mask_info, None, None
        causal_kwargs = {} if causal else {"causal": False}
        key, value, mask_info, cache_view, masking_details = cache_view.concatenate_to_cache(
            query=query,
            key=key,
            value=value,
            mode=mode,
            quantizer=self.quantizer,
            mask_info=mask_info,
            cache_metadata=cache_metadata,
            runtime_sharding_resolver=self.config.runtime_sharding_resolver,
            **causal_kwargs,
        )
        return key, value, mask_info, cache_view, masking_details  # pyright: ignore[reportReturnType]

    def _apply_sliding_window(
        self,
        key: Array,
        value: Array,
        mask_info: MaskInfo,
        mode: common_types.RUNTIME_MODE_TYPES,  # type:ignore
        cache_view: TransformerCacheView | None,
        sliding_window: int | tuple[int, int],
        query_length: int,
        masking_details: AttnMaskDetail | None,
        cache_metadata: TransformerMetadata | None,
    ) -> tuple[Array, Array, MaskInfo, TransformerMetadata | None]:
        """Apply sliding-window masking and (for decode) KV slicing."""
        if isinstance(sliding_window, int):
            if sliding_window < 0:
                raise ValueError(
                    f"Invalid sliding_window: expected a non-negative integer, but got {sliding_window}. "
                    f"Window size must be >= 0."
                )
            left_window = right_window = max(sliding_window - 1, 0)
        else:
            left_window, right_window = sliding_window
            if left_window < 0 or right_window < 0:
                raise ValueError(
                    f"Invalid sliding_window: expected non-negative values, but got ({left_window}, {right_window}). "
                    f"Both left and right window sizes must be >= 0."
                )

        materialized = (
            mask_info.materialize_attention_mask() if hasattr(mask_info, "materialize_attention_mask") else mask_info
        )
        attn = materialized.attention_mask.astype(jnp.bool_)
        q_positions = getattr(mask_info, "q_positions", None)
        kv_positions = getattr(mask_info, "kv_positions", None)
        if q_positions is not None and kv_positions is not None:
            relative = kv_positions[:, None, None, :] - q_positions[:, None, :, None]
            attn = attn & (relative >= -left_window) & (relative <= right_window)
            return key, value, mask_info.replace(attention_mask=attn, sliding_window_baked_in=True), cache_metadata

        B, _H, Q, K = attn.shape
        if mode == common_types.MODE_DECODE and cache_view is not None:
            indexes = cache_view.indexes.reshape(-1)
        elif mode == common_types.MODE_PREFILL:
            indexes = jnp.full((B,), Q - 1, dtype=jnp.int32)
        else:
            indexes = jnp.zeros((B,), dtype=jnp.int32)

        offsets = jnp.zeros((B,), dtype=jnp.int32)
        width = min(left_window + right_window + (Q if mode == common_types.MODE_DECODE else 1), K)

        @partial(jax.vmap, in_axes=(0, 0, 0, 0, 0, None), out_axes=(0, 0, 0))
        def _select_slices(ikey, ival, imsk, offset, index, mode_):
            base_row = offset + jax.lax.broadcasted_iota(jnp.int32, (Q, 1), 0)
            row = (index - Q) + base_row if mode_ == common_types.MODE_DECODE else base_row
            col = jax.lax.broadcasted_iota(jnp.int32, (1, K), 1)
            win = (col >= (row - left_window)) & (col <= (row + right_window))
            imsk = imsk & win[None, :, :]
            if mode_ == common_types.MODE_DECODE:
                start_k = jnp.clip((index - Q) - left_window, 0, jnp.maximum(K - width, 0))
                imsk = jax.lax.dynamic_slice_in_dim(imsk, start_k, width, axis=2)
                ikey = jax.lax.dynamic_slice_in_dim(ikey, start_k, width, axis=0)
                ival = jax.lax.dynamic_slice_in_dim(ival, start_k, width, axis=0)
            return ikey, ival, imsk

        key, value, attn = _select_slices(key, value, attn, offsets, indexes, mode)
        mask_info = mask_info.replace(attention_mask=attn, sliding_window_baked_in=True)

        if cache_metadata is not None and mode == common_types.MODE_DECODE:
            passed = cache_metadata.indexes - cache_metadata.starts
            cache_metadata = TransformerMetadata(
                starts=jax.lax.max(0, width - passed),
                indexes=jnp.full((attn.shape[0],), attn.shape[-1]),
            )

        return key, value, mask_info, cache_metadata

    @jax.named_scope("easydel-spx-attention-concatenate")
    def concatenate(
        self,
        *,
        query: Array,
        key: Array,
        value: Array,
        mask_info: MaskInfo | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | common_types.EMPTY_VAL = common_types.NOT_GIVEN,  # type:ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        causal: bool = True,
    ) -> tuple[
        Array,
        Array,
        MaskInfo | None,
        tp.Callable[[], Array],
        TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None,
        TransformerMetadata | RaggedPagesMetadata | None,
    ]:
        """Stitch current Q/K/V to the cache, apply sliding-window masking, and return lazy bias."""
        query_length: int = query.shape[1]
        initial_key_length: int = key.shape[1]

        if isinstance(mode, common_types.EMPTY_VAL):
            if cache_view is None:
                mode_computed = common_types.MODE_TRAIN
            else:
                mode_computed = common_types.MODE_PREFILL if query_length != 1 else common_types.MODE_DECODE
        else:
            mode_computed = mode

        is_ragged_cache = isinstance(cache_view, (RaggedPagesCacheView, UnifiedAttentionCacheView)) or (
            isinstance(cache_view, ParallelHybridCacheView) and cache_view.is_ragged
        )
        if is_ragged_cache:
            cache_metadata = _layer_cache_metadata(cache_metadata, cache_view)
            cache_view = cache_view.concatenate_to_cache(key=key, value=value, cache_metadata=cache_metadata)
            batch_size = query.shape[0]
            dtype_for_bias = self.dtype

            def init_attention_bias() -> Float[JArray, "batch 1 query_length initial_key_length"]:
                return jnp.zeros((batch_size, 1, query_length, initial_key_length), dtype=dtype_for_bias)

            init_attention_bias._is_trivial_zero_bias = True  # type: ignore[attr-defined]
            return key, value, mask_info, init_attention_bias, cache_view, cache_metadata  # pyright: ignore[reportReturnType]

        if is_shared_prefix_view(cache_view):
            if sliding_window is not None:
                raise NotImplementedError("Prefix-shared forward does not support sliding-window attention.")
            performer = getattr(self, "attention_performer", None)
            active_impl = getattr(performer, "impl", None) if performer is not None else getattr(self, "impl", None)
            caps = _resolve_capabilities(active_impl)
            if not caps.supports_prefix_shared:
                got_names = sorted(_impl_names(active_impl)) or ["None"]
                raise NotImplementedError(
                    f"Prefix-shared forward requires an attention operation in "
                    f"{sorted(PREFIX_SHARED_ATTENTION_MECHANISMS)}; got {got_names}."
                )
            soft_cap = getattr(performer, "logits_soft_cap", None) or getattr(self, "logits_soft_cap", None)
            uses_alibi = (
                getattr(self, "attention_type", None) == "alibi" or getattr(self, "alibi_slopes", None) is not None
            )
            if (
                isinstance(cache_view, PrefixForkView)
                and caps.supports_prefix_shared_grouped
                and performer is not None
                and causal
                and not uses_alibi
                and self._softmax_aux() is None
                and not soft_cap
            ):
                cache_view = cache_view.replace(deferred_attention=True)
            else:
                key, value, mask_info, cache_view = cache_view.concatenate_to_cache(
                    key=key, value=value, mask_info=mask_info
                )
            shared_mask_info = mask_info
            dtype_shared = self.dtype

            def init_shared_prefix_bias() -> Array:
                if shared_mask_info is None:
                    return jnp.zeros((query.shape[0], 1, query_length, key.shape[1]), dtype=dtype_shared)
                return shared_mask_info.create_bias(dtype_shared)

            return key, value, mask_info, init_shared_prefix_bias, cache_view, cache_metadata

        if cache_view is not None and cache_view.key is not None:
            assert query.shape[0] == cache_view.key.shape[0], "Batch size mismatch between query and cache."

        if mask_info is None and (cache_view is not None or sliding_window is not None):
            mask_info = MaskInfo(
                _attention_mask=jnp.ones((query.shape[0], 1, query_length, initial_key_length), dtype=jnp.bool_)
            )

        key, value, mask_info, cache_view, _masking_details = self._handle_cache_concat(
            query=query,
            key=key,
            value=value,
            mode=mode_computed,
            mask_info=mask_info,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            causal=causal,
        )

        if cache_metadata is None and cache_view is not None:
            cache_metadata = TransformerMetadata(starts=cache_view.starts, indexes=cache_view.indexes)

        masking_details_final: AttnMaskDetail | None = getattr(cache_view, "masking_details", None)
        is_sliding_type = masking_details_final is not None and masking_details_final.mask_type == AttnMaskType.SLIDING
        if sliding_window is not None or is_sliding_type:
            sliding_window_computed = (
                masking_details_final.size if (is_sliding_type and sliding_window is None) else sliding_window
            )
            distinct_window = sliding_window is not None and (
                not is_sliding_type or sliding_window != masking_details_final.size
            )
            window_baked_in = mask_info is not None and mask_info.sliding_window_baked_in
            is_lazy_uncached_mask = (
                cache_view is None
                and mask_info is not None
                and getattr(mask_info, "_attention_mask", None) is None
                and (
                    getattr(mask_info, "_q_segment_ids", None) is not None
                    or getattr(mask_info, "_kv_segment_ids", None) is not None
                )
            )
            if (not window_baked_in or distinct_window) and not is_lazy_uncached_mask:
                key, value, mask_info, cache_metadata = self._apply_sliding_window(
                    key=key,
                    value=value,
                    mask_info=mask_info,
                    mode=mode_computed,
                    cache_view=cache_view,
                    sliding_window=sliding_window_computed,
                    query_length=query_length,
                    masking_details=masking_details_final,
                    cache_metadata=cache_metadata,
                )

        dtype_self = self.dtype

        def init_attention_bias() -> Array:
            if mask_info is None:
                return jnp.zeros((query.shape[0], 1, query_length, key.shape[1]), dtype=dtype_self)
            return mask_info.create_bias(dtype_self)

        if mask_info is None:
            init_attention_bias._is_trivial_zero_bias = True  # type: ignore[attr-defined]
        return key, value, mask_info, init_attention_bias, cache_view, cache_metadata  # pyright: ignore[reportReturnType]

    def shard_attention_prod(
        self, attn_output: Float[JArray, "batch seq heads dim"], pre_projection: bool = False
    ) -> Float[JArray, "batch seq heads dim"]:
        """Constrain the attention output to the model's hidden-state sharding."""
        if pre_projection and inference_mode_forces_decode():
            return attn_output
        return tp.cast(
            JArray,
            apply_logical_sharding(
                x=attn_output,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            ),
        )

    def _merge_heads(self, hidden_states: Float[JArray, "batch seq heads dim"]) -> Float[JArray, "batch seq hidden"]:
        """Collapse ``[batch, seq, num_heads, head_dim]`` into ``[batch, seq, hidden]``."""
        return hidden_states.reshape((*hidden_states.shape[:2], -1))

    @staticmethod
    def repeat_key_value(
        key: Float[JArray, "batch seq kv_heads dim"],
        value: Float[JArray, "batch seq kv_heads dim"],
        num_reps: int,
    ) -> tuple[Float[JArray, "batch seq heads dim"], Float[JArray, "batch seq heads dim"]]:
        """Repeat KV heads by ``num_reps`` for Grouped-Query Attention."""
        with jax.named_scope("easydel-attention-repeat-kvheads"):
            key = einops.repeat(key, "b s h d -> b s (h r) d", r=num_reps)
            value = einops.repeat(value, "b s h d -> b s (h r) d", r=num_reps)
        return key, value


def block_diagonal_bias(cu_seqlens, seq_length: int, dtype, *, add_head_axis: bool = False):
    """Build an additive block-diagonal attention bias from cumulative sequence lengths."""
    positions = jnp.arange(seq_length)
    in_segment = (positions[:, None] >= cu_seqlens[:-1][None, :]) & (positions[:, None] < cu_seqlens[1:][None, :])
    valid_position = jnp.any(in_segment, axis=-1)
    segment_ids = jnp.argmax(in_segment.astype(jnp.int32), axis=-1)
    same_segment = (segment_ids[:, None] == segment_ids[None, :]) & valid_position[:, None] & valid_position[None, :]
    attention_mask = jnp.where(same_segment, 0.0, jnp.finfo(dtype).min).astype(dtype)
    return attention_mask[None, None, :, :] if add_head_axis else attention_mask[None, :, :]
