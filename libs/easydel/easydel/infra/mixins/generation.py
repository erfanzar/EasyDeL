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

"""Text-generation surface (sampling, beam search, eSurge) for EasyDeL modules.

This module is the heart of EasyDeL's inference path. It contains
:class:`EasyGenerationMixin` plus the supporting machinery used by every
generation entry point in the project:

* KV-cache lifecycle for transformer / paged-attention / hybrid /
  Mamba / RWKV models (``init_cache``), including the mixed-architecture
  fast paths for models that interleave MLA, standard attention and SSM
  blocks.
* Per-layer cache-config builders
  (:meth:`create_transformer_cache_config`,
  :meth:`create_recurrent_cache_config`,
  :meth:`create_ragged_page_cache_config`, and friends) wired into the
  :class:`OperationCacheMixin` discovery results so each layer gets the
  view class it requires.
* JAX-jitted generation loops
  (:meth:`_greedy_search`, :meth:`_sample`, :meth:`_beam_search`) plus
  the typed search-state containers :class:`GreedyState`,
  :class:`SampleState`, :class:`BeamSearchState`.
* Logits-processor / warper plumbing
  (:meth:`_get_logits_processor`, :meth:`_get_logits_warper`,
  :meth:`_merge_criteria_processor_list`) that maps a
  ``GenerationConfig`` onto EasyDeL's
  :mod:`easydel.inference.logits_process` classes.
* eSurge integration (``esurge_*``) that lets a model lend its weights to
  the paged-attention server with cache scoping, graph-def fingerprints
  and live weight-refresh handshakes.

The public surface exported by this module is
:class:`EasyGenerationMixin`; the helper classes and module-level
functions are implementation details consumed by the mixin and by
:class:`OperationCacheMixin`.
"""

from __future__ import annotations

import collections
import collections.abc
import copy
import hashlib
import inspect
import pprint
import typing as tp
import uuid
import warnings
from functools import cached_property, partial

import jax
import numpy as np
import spectrax as spx
from eformer.loggings import get_logger
from eformer.mpric import DTYPE_TO_STRING_MAP
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import lax
from jax import numpy as jnp
from jaxtyping import Array
from spectrax import PartitionAxis
from transformers.generation.configuration_utils import GenerationConfig

from easydel.axis import resolve_attention_data_parallel_axis
from easydel.caching import (
    MLARaggedPagesCacheConfig,
    RaggedPagesCacheConfig,
    UnifiedAttentionCacheConfig,
    cap_paged_cache_pages,
    compute_paged_cache_budget,
)
from easydel.inference.logits_process import (
    ForcedBOSTokenLogitsProcessor,
    ForcedEOSTokenLogitsProcessor,
    ForceTokensLogitsProcessor,
    FrequencyPenaltyLogitsProcessor,
    LogitsProcessorList,
    MinLengthLogitsProcessor,
    NoRepeatNGramLogitsProcessor,
    PresencePenaltyLogitsProcessor,
    RepetitionPenaltyLogitsProcessor,
    SuppressTokensAtBeginLogitsProcessor,
    SuppressTokensLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)
from easydel.infra.sharding import mesh_axis_size
from easydel.utils import set_inference_mode

from ..base_config import EasyDeLBaseConfig
from ..modeling_outputs import BeamSearchOutput, GreedySearchOutput, SampleOutput

if tp.TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from easydel.inference.sampling_params import SamplingParams

logger = get_logger(__name__)


def _apply_cache_shardings(cache, shardings: dict | None, mesh):
    """Place cache arrays by field name or slash-delimited pytree path.

    Args:
        cache: Cache pytree to place.
        shardings: Mapping such as ``{"key": NamedSharding(...)}`` or
            ``{"views/0/key": PartitionSpec(...)}``. Full paths take
            precedence over field names. Unspecified arrays keep their placement.
        mesh: Mesh used to resolve PartitionSpec values.

    Returns:
        Cache with the requested array placements and unchanged metadata.

    Raises:
        ValueError: If a mapping key matches no cache array.
    """
    if not shardings:
        return cache
    from jax.sharding import NamedSharding, PartitionSpec

    used = set()

    def _place(path, value):
        if not hasattr(value, "shape"):
            return value
        names = [str(getattr(key, "name", getattr(key, "key", getattr(key, "idx", key)))) for key in path]
        full_path = "/".join(names)
        key = full_path if full_path in shardings else (names[-1] if names else "")
        if key not in shardings:
            return value
        used.add(key)
        sharding = shardings[key]
        if isinstance(sharding, PartitionSpec):
            sharding = NamedSharding(getattr(mesh, "jax_mesh", mesh), sharding)
        return jax.device_put(value, sharding)

    result = jax.tree_util.tree_map_with_path(_place, cache)
    if unmatched := set(shardings) - used:
        raise ValueError(f"Cache sharding keys match no array: {sorted(unmatched)}")
    return result


def _resolve_recurrent_cache_dtype(text_config, kv_cache_dtype):
    """Resolve state-cache dtype independently from attention KV storage.

    Hybrid models may safely use narrow attention KV pages while their
    recurrent convolution/SSM state continues to use a compute-compatible
    dtype.  Without an explicit override, preserve the historical behavior
    and reuse the KV-cache dtype.
    """
    dtype = getattr(text_config, "recurrent_cache_dtype", None)
    if dtype is None:
        dtype = getattr(text_config, "mamba_ssm_dtype", None)
    if dtype is None:
        dtype = kv_cache_dtype
    if isinstance(dtype, str):
        dtype_name = dtype
        dtype = getattr(jnp, dtype_name, None)
        if dtype is None:
            raise ValueError(f"Unsupported recurrent_cache_dtype: {dtype_name!r}")
    return jnp.dtype(dtype)


def _is_cache_view_subclass(view_class: tp.Any, base_class: type) -> bool:
    """Return whether a discovered cache view is ``base_class`` or a subclass."""
    return isinstance(view_class, type) and issubclass(view_class, base_class)


def _is_standard_ragged_view_class(view_class: tp.Any) -> bool:
    """Recognize standard ragged-page views, including model-specific subclasses."""
    from easydel.caching import MLARaggedPagesCacheView, RaggedPagesCacheView

    return _is_cache_view_subclass(view_class, RaggedPagesCacheView) and not _is_cache_view_subclass(
        view_class, MLARaggedPagesCacheView
    )


def _normalize_attn_mechanism_value(attn_mechanism: tp.Any) -> str | None:
    """Normalize an attention-mechanism field to a plain string.

    Args:
        attn_mechanism: Raw value from the config (may be ``None``, an enum,
            or a string).

    Returns:
        str | None: ``None`` when the input is ``None``; otherwise the
        canonical string name of the mechanism.
    """
    if attn_mechanism is None:
        return None
    if hasattr(attn_mechanism, "value"):
        attn_mechanism = attn_mechanism.value
    return str(attn_mechanism)


def _text_config_uses_mla(text_config: tp.Any) -> bool:
    """Best-effort detection for MLA (Multi-Latent Attention) architectures.

    Looks at the active attention mechanism, an optional ``attention_type``
    marker, an ``is_mla`` flag or method, and finally the structural KV-LoRA
    fields (``kv_lora_rank`` / ``qk_rope_head_dim`` / ``qk_nope_head_dim``)
    introduced by DeepSeek-V2/V3 style models.

    Args:
        text_config: The model's text configuration object. May be ``None``.

    Returns:
        bool: ``True`` when MLA can be detected; otherwise ``False``.
    """
    if text_config is None:
        return False

    _MLA_MECHANISMS = {
        "multi_latent_ragged_page_attention_v1",
        "multi_latent_ragged_page_attention_v2",
    }
    attn_mechanism = _normalize_attn_mechanism_value(getattr(text_config, "attn_mechanism", None))
    if attn_mechanism in _MLA_MECHANISMS:
        return True
    mla_attn_mechanism = _normalize_attn_mechanism_value(getattr(text_config, "mla_attn_mechanism", None))
    if mla_attn_mechanism in _MLA_MECHANISMS:
        return True

    attention_type = getattr(text_config, "attention_type", None)
    if attention_type is not None and str(attention_type).lower() == "mla":
        return True

    is_mla_attr = getattr(text_config, "is_mla", None)
    try:
        if callable(is_mla_attr):
            if bool(is_mla_attr()):
                return True
        elif is_mla_attr is not None and bool(is_mla_attr):
            return True
    except Exception:
        pass

    kv_lora_rank = getattr(text_config, "kv_lora_rank", None)
    if kv_lora_rank is None:
        kv_lora_rank = getattr(text_config, "kv_lora_dim", None)

    qk_rope_head_dim = getattr(text_config, "qk_rope_head_dim", None)
    qk_nope_head_dim = getattr(text_config, "qk_nope_head_dim", None)

    if kv_lora_rank is None or (qk_rope_head_dim is None and qk_nope_head_dim is None):
        return False

    try:
        return int(kv_lora_rank) > 0
    except Exception:
        return True


def _uses_gradient_checkpointing(config: tp.Any) -> bool:
    """Best-effort detection for configs with active remat/checkpointing.

    Args:
        config: Model configuration object to inspect. May be ``None``.

    Returns:
        ``True`` if ``config.gradient_checkpointing`` is set to a non-empty,
        non-``None`` value, indicating that rematerialization is enabled.
    """
    if config is None:
        return False
    gradient_checkpointing = getattr(config, "gradient_checkpointing", None)
    gradient_checkpointing = getattr(gradient_checkpointing, "value", gradient_checkpointing)
    if gradient_checkpointing is None:
        return False
    return str(gradient_checkpointing).lower() not in {"", "none"}


def _detect_mla_attention_mix(model: tp.Any, text_config: tp.Any = None) -> tuple[bool, bool]:
    """Detect whether a model contains MLA and/or non-MLA UnifiedAttention blocks.

    Walks the live module graph for :class:`UnifiedAttention` instances and
    inspects each one's ``attention_type``. Falls back to
    :func:`_text_config_uses_mla` when the model does not expose
    ``UnifiedAttention`` directly.

    Args:
        model: Live EasyDeL module (or compatible graph) to inspect.
        text_config: Optional text-only sub-config used by the fallback.

    Returns:
        tuple[bool, bool]: ``(has_mla, has_non_mla)`` indicating which
        flavours of attention are present.
    """
    has_mla_attention = False
    has_non_mla_attention = False

    try:
        from easydel.layers.attention import UnifiedAttention
        from easydel.utils.traversals import iter_module_search

        for _, module in iter_module_search(model, UnifiedAttention):
            attention_type = str(getattr(module, "attention_type", "standard")).lower()
            if attention_type == "mla":
                has_mla_attention = True
            else:
                has_non_mla_attention = True
            if has_mla_attention and has_non_mla_attention:
                break
    except Exception:
        pass

    # Fallback for implementations that do not expose UnifiedAttention modules.
    if not has_mla_attention and not has_non_mla_attention and _text_config_uses_mla(text_config):
        has_mla_attention = True

    return has_mla_attention, has_non_mla_attention


_RELATIVE_BIAS_ATTN_MECHANISMS = frozenset({"relative_bias_attention", "relative_bias_ragged_page_attention"})


def _detect_relative_bias_attention(model: tp.Any, text_config: tp.Any = None) -> bool:
    """Return whether ``model`` or its config uses relative-bias attention.

    Inspects both the normalized ``attn_mechanism`` fields and any live
    :class:`~easydel.operations.BaseOperation` instances attached to the
    module tree so models that construct ``relative_bias_attention`` under
    ``attn_mechanism="auto"`` still retarget cleanly to
    ``relative_bias_ragged_page_attention`` under eSurge.
    """
    for cfg in (text_config, getattr(model, "config", None)):
        if cfg is None:
            continue
        mech = _normalize_attn_mechanism_value(getattr(cfg, "attn_mechanism", None))
        if mech in _RELATIVE_BIAS_ATTN_MECHANISMS:
            return True

    try:
        from easydel.operations._base_operation import BaseOperation
        from easydel.utils.traversals import iter_module_search

        for _, module in iter_module_search(model, spx.Module):
            for value in vars(module).values():
                if not isinstance(value, BaseOperation):
                    continue
                impl_name = value.get_impl_name()
                names = impl_name if isinstance(impl_name, tuple) else (impl_name,)
                if any(str(name).lower() in _RELATIVE_BIAS_ATTN_MECHANISMS for name in names):
                    return True
    except Exception:
        pass

    return False


def _is_kv_attention_layer_type(layer_type: tp.Any) -> bool:
    """Return ``True`` when ``layer_type`` corresponds to a KV-consuming block.

    Used while sizing paged caches to decide how many layers actually need
    KV pages allocated for them.

    Args:
        layer_type: Layer-type label from a config (string-like enum or
            string).

    Returns:
        bool: ``True`` for ``"full"``, ``"sliding"``, ``"attention"``,
        ``"hybrid"``, ``"parallel_hybrid"``, ``"qwen_sparse_attention"``,
        ``"indexed_attention"`` and ``"deepseek_sparse_attention"`` family
        labels.
    """
    layer_type_norm = str(layer_type).lower()
    return (
        "full" in layer_type_norm
        or "sliding" in layer_type_norm
        or layer_type_norm == "attention"
        or layer_type_norm == "hybrid"
        or layer_type_norm == "parallel_hybrid"
        or layer_type_norm == "qwen_sparse_attention"
        or layer_type_norm == "indexed_attention"  # transformers>=5.18 name for indexer (DSA/QSA) layers
        or layer_type_norm == "deepseek_sparse_attention"  # GLM-5-Next MLA+DSA layers; its KDA layers own no pages
    )


def _resolve_positive_layer_config_value(
    config: tp.Any,
    *attribute_names: str,
    layer_idx: int | None = None,
) -> int | None:
    """Resolve a positive scalar or per-layer integer config value.

    Probes each name in *attribute_names* on *config* in order. If the
    attribute is a list/tuple, the element at *layer_idx* (or the first
    element when *layer_idx* is ``None``) is extracted. The first positive
    integer found is returned.

    Args:
        config: Model configuration object to inspect.
        *attribute_names: Ordered attribute names to probe on *config*.
        layer_idx: Optional layer index for per-layer list attributes.
            When ``None``, the first element of any list attribute is used.

    Returns:
        The first positive ``int`` value found, or ``None`` if no positive
        value could be resolved from any of the given attribute names.
    """
    for attribute_name in attribute_names:
        value = getattr(config, attribute_name, None)
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                continue
            if layer_idx is None:
                value = value[0]
            elif 0 <= int(layer_idx) < len(value):
                value = value[int(layer_idx)]
            else:
                continue
        if value is None:
            continue
        try:
            value = int(value)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return None


def _resolve_standard_ragged_layer_geometry(
    text_config: tp.Any,
    layer_idx: int | None = None,
) -> tuple[int, int]:
    """Resolve standard-attention KV geometry for a specific layer.

    Supports architectures whose per-layer KV geometry varies across layers:
    explicit ``text_config.layer_kv_shape(layer_idx)`` hooks (e.g., Inkling 2
    sliding vs full layers), Gemma4 global-layer overrides
    (``global_head_dim`` / ``num_global_key_value_heads``), and sliding-layer
    overrides (``swa_num_key_value_heads`` / ``swa_head_dim``). Falls back to
    the base ``num_key_value_heads`` / ``head_dim`` pair when uniform.

    Args:
        text_config: Text model configuration with KV geometry attributes
            (``num_kv_heads``, ``head_dim``, ``layer_types``, etc.).
        layer_idx: Zero-based index of the cache layer slot. When ``None``,
            the representative geometry is returned.

    Returns:
        A ``(num_kv_heads, head_dim)`` tuple for the requested layer.
    """
    layer_kv_shape_fn = getattr(text_config, "layer_kv_shape", None)
    if layer_idx is not None and callable(layer_kv_shape_fn):
        try:
            kv_shape = layer_kv_shape_fn(int(layer_idx))
        except (IndexError, TypeError, ValueError):
            kv_shape = None
        if isinstance(kv_shape, (tuple, list)) and len(kv_shape) == 2:
            kv_heads, kv_dim = int(kv_shape[0]), int(kv_shape[1])
            if kv_heads > 0 and kv_dim > 0:
                return kv_heads, kv_dim

    layer_type = None
    layer_types = getattr(text_config, "effective_layer_types", None)
    if layer_types is None:
        layer_types = getattr(text_config, "layer_types", None)
    if layer_idx is not None and isinstance(layer_types, (list, tuple)) and 0 <= int(layer_idx) < len(layer_types):
        layer_type = str(layer_types[int(layer_idx)]).lower()
    elif layer_idx is None and isinstance(layer_types, (list, tuple)):
        kv_layer_types = [
            str(layer_type).lower() for layer_type in layer_types if _is_kv_attention_layer_type(layer_type)
        ]
        if kv_layer_types and all(layer_type == kv_layer_types[0] for layer_type in kv_layer_types):
            layer_type = kv_layer_types[0]

    is_full_attention = layer_type == "full_attention"
    is_sliding_attention = layer_type is not None and "sliding" in layer_type

    num_kv_heads = _resolve_positive_layer_config_value(
        text_config,
        "num_kv_heads",
        "num_key_value_heads",
        "num_attention_heads",
        layer_idx=layer_idx,
    )
    if num_kv_heads is None:
        num_kv_heads = 1

    head_dim = getattr(text_config, "head_dim", None)
    if head_dim is None:
        hidden_size = getattr(text_config, "hidden_size", None)
        num_heads = getattr(text_config, "num_attention_heads", None)
        if hidden_size and num_heads:
            head_dim = hidden_size // num_heads
    if head_dim is None or int(head_dim) <= 0:
        head_dim = 1

    if is_full_attention:
        global_head_dim = getattr(text_config, "global_head_dim", None)
        if global_head_dim is not None and int(global_head_dim) > 0:
            head_dim = int(global_head_dim)

        if bool(getattr(text_config, "attention_k_eq_v", False)):
            global_kv_heads = getattr(text_config, "num_global_key_value_heads", None)
            if global_kv_heads is not None and int(global_kv_heads) > 0:
                num_kv_heads = int(global_kv_heads)
    elif is_sliding_attention:
        swa_kv_heads = getattr(text_config, "swa_num_key_value_heads", None)
        if swa_kv_heads is not None and int(swa_kv_heads) > 0:
            num_kv_heads = int(swa_kv_heads)

        swa_head_dim = getattr(text_config, "swa_head_dim", None)
        if swa_head_dim is not None and int(swa_head_dim) > 0:
            head_dim = int(swa_head_dim)

    return int(num_kv_heads), int(head_dim)


def _resolve_expanded_kv_cache_geometry(
    text_config: tp.Any,
    layer_idx: int | None = None,
) -> tuple[int, int, int]:
    """Resolve head count and K/V widths for caches of expanded attention states.

    Unlike compressed MLA caches, transformer and standard ragged caches store
    MLA's fully projected keys and values, with one KV head per query head.
    This remains true when their widths happen to equal the ordinary head dim.

    Args:
        text_config: Text configuration with standard or MLA geometry fields.
        layer_idx: Optional layer index for per-layer standard geometry.

    Returns:
        Tuple of ``(num_kv_heads, key_dim, value_dim)`` for expanded KV states.
    """
    num_kv_heads, head_dim = _resolve_standard_ragged_layer_geometry(text_config, layer_idx=layer_idx)
    qk_nope_head_dim = getattr(text_config, "qk_nope_head_dim", None)
    qk_rope_head_dim = getattr(text_config, "qk_rope_head_dim", None)
    v_head_dim = getattr(text_config, "v_head_dim", None)
    if qk_nope_head_dim is not None and qk_rope_head_dim is not None and v_head_dim is not None:
        mla_heads = _resolve_positive_layer_config_value(text_config, "num_attention_heads", layer_idx=layer_idx)
        return mla_heads or num_kv_heads, int(qk_nope_head_dim) + int(qk_rope_head_dim), int(v_head_dim)
    return num_kv_heads, head_dim, head_dim


def _resolve_standard_ragged_layer_geometries(
    text_config: tp.Any,
    layer_indices: tp.Iterable[int] | None = None,
) -> dict[int, tuple[int, int]]:
    """Resolve per-layer KV geometry for standard ragged attention layers.

    Iterates over the specified (or all) layers and returns a mapping from
    layer index to ``(num_kv_heads, head_dim)`` for every layer whose type
    consumes KV pages (full, sliding, hybrid, etc.).

    Args:
        text_config: Text model configuration with layer geometry attributes.
        layer_indices: Optional iterable of layer indices to inspect. When
            ``None``, all layers ``0 .. num_hidden_layers - 1`` are checked.

    Returns:
        Dict mapping layer index to ``(num_kv_heads, head_dim)`` tuples.
        If no KV-consuming layers are found, a single representative entry
        at index ``0`` is returned.
    """
    num_cache_layers = int(
        getattr(text_config, "num_cache_layers", None)
        or getattr(text_config, "total_num_hidden_layers", None)
        or getattr(text_config, "num_hidden_layers", 1)
        or 1
    )
    if layer_indices is None:
        layer_indices = range(num_cache_layers)

    geometries: dict[int, tuple[int, int]] = {}
    layer_types = getattr(text_config, "effective_layer_types", None)
    if layer_types is None:
        layer_types = getattr(text_config, "layer_types", None)
    for layer_idx in layer_indices:
        layer_idx = int(layer_idx)
        if layer_idx < 0 or layer_idx >= num_cache_layers:
            continue
        if isinstance(layer_types, (list, tuple)) and layer_idx < len(layer_types):
            if not _is_kv_attention_layer_type(layer_types[layer_idx]):
                continue
        geometries[layer_idx] = _resolve_standard_ragged_layer_geometry(
            text_config=text_config,
            layer_idx=layer_idx,
        )

    if not geometries:
        geometries[0] = _resolve_standard_ragged_layer_geometry(text_config=text_config, layer_idx=None)

    return geometries


def _has_mixed_standard_ragged_geometry(
    text_config: tp.Any,
    layer_indices: tp.Iterable[int] | None = None,
) -> bool:
    """Return True when standard ragged layers do not all share one geometry.

    Args:
        text_config: Text model configuration with layer geometry attributes.
        layer_indices: Optional iterable of layer indices to inspect. When
            ``None``, all layers are checked.

    Returns:
        ``True`` if at least two KV-consuming layers have different
        ``(num_kv_heads, head_dim)`` geometries.
    """
    geometries = _resolve_standard_ragged_layer_geometries(text_config=text_config, layer_indices=layer_indices)
    return len(set(geometries.values())) > 1


def _create_mixed_standard_ragged_page_cache_configs(
    text_config: tp.Any,
    *,
    max_length: int,
    page_size: int,
    hbm_utilization: float,
    dtype: jnp.dtype,
    version: tp.Literal["v3", "v2"],
    layer_indices: tp.Iterable[int] | None = None,
    num_pages_override: int | None = None,
    stage_layer_groups: tp.Iterable[tp.Iterable[int]] | None = None,
    max_cache_tokens: int | None = None,
    reserved_bytes_per_device: int = 0,
):
    """Create per-layer ragged configs that share a common page pool budget.

    Standard ragged cache metadata historically assumed every attention layer
    used the same ``num_kv_heads`` and ``head_dim``. Gemma4 breaks that
    assumption because its full-attention layers may use a different KV geometry
    from sliding-window layers. This helper computes a single conservative
    ``num_pages`` budget across the mixed layer set, then instantiates one
    config per layer with the correct geometry and the shared page count.

    Args:
        text_config: Text model configuration with layer geometry attributes,
            ``partition_manager``, and ``mesh``.
        max_length: Maximum sequence length the model supports.
        page_size: Number of tokens per cache page.
        hbm_utilization: Fraction of free HBM to allocate for the page pool.
        dtype: Data type for cache tensor elements.
        version: Ragged page cache version (``"v3"`` or ``"v2"``).
        layer_indices: Optional iterable of layer indices to consider. When
            ``None``, all layers are inspected.
        num_pages_override: If given, skip the automatic page budget
            computation and use this value directly.

    Returns:
        A ``(representative, per_layer_configs)`` tuple where
        *representative* is the ``RaggedPagesCacheConfig`` with the largest
        per-page footprint and *per_layer_configs* is a dict mapping layer
        index to its own ``RaggedPagesCacheConfig``.

    Raises:
        ValueError: If the computed page budget is non-positive.
    """
    from easydel.caching import (
        RaggedPagesCacheConfig,
        canonicalize_dtype,
        dtype_to_string,
        resolve_ragged_cache_layout,
        resolve_v3_kv_head_layout,
    )
    from easydel.caching.ragged_page.cache import (
        cdiv,
        get_num_slices_per_kv_cache_update_page,
        get_page_size_bytes,
    )

    geometries = _resolve_standard_ragged_layer_geometries(text_config=text_config, layer_indices=layer_indices)
    runtime_sharding_resolver = text_config.runtime_sharding_resolver
    mesh = text_config.mesh

    kvdtype = canonicalize_dtype(dtype)
    requested_kvdtype = kvdtype
    data_parallel_size = mesh_axis_size(mesh, resolve_attention_data_parallel_axis(runtime_sharding_resolver))
    physical_kv_head_shards = mesh_axis_size(mesh, runtime_sharding_resolver.paxis.kv_head_axis)
    effective_kv_head_shards = physical_kv_head_shards
    storage_geometries: dict[int, tuple[int, int]] = {}
    for layer_idx, (num_kv_heads, head_dim) in geometries.items():
        if version == "v3":
            _layout_dtype, _layout_shards, storage_num_kv_heads = resolve_v3_kv_head_layout(
                kvdtype,
                logical_num_kv_heads=int(num_kv_heads),
                k_headdim=int(head_dim),
                physical_kv_head_shards=physical_kv_head_shards,
            )
        else:
            storage_num_kv_heads = int(num_kv_heads)
        if storage_num_kv_heads != int(num_kv_heads):
            logger.info(
                "Padding mixed ragged-page v3 layer %s KV heads from %s to %s to shard the cache across %s TP shards.",
                layer_idx,
                num_kv_heads,
                storage_num_kv_heads,
                physical_kv_head_shards,
            )
        storage_geometries[int(layer_idx)] = (int(storage_num_kv_heads), int(head_dim))

    if version == "v3":
        for num_kv_heads, head_dim in sorted(set(storage_geometries.values())):
            next_kvdtype, next_kv_head_shards, _storage_heads = resolve_v3_kv_head_layout(
                kvdtype,
                logical_num_kv_heads=int(num_kv_heads),
                k_headdim=int(head_dim),
                physical_kv_head_shards=physical_kv_head_shards,
            )
            if next_kv_head_shards == 1:
                kvdtype = requested_kvdtype
                effective_kv_head_shards = 1
                break
            kvdtype = next_kvdtype
    elif version == "v2":
        for num_kv_heads, head_dim in sorted(set(geometries.values())):
            _next_kvdtype, next_kv_head_shards = resolve_ragged_cache_layout(
                kvdtype,
                version=version,
                num_kv_heads=int(num_kv_heads),
                k_headdim=int(head_dim),
                kv_head_shards=physical_kv_head_shards,
            )
            if next_kv_head_shards == 1:
                effective_kv_head_shards = 1
                break

    if num_pages_override is not None:
        if version == "v3" and kvdtype != requested_kvdtype:
            logger.warning(
                "Ignoring provided mixed ragged `num_pages=%s` because v3 cache dtype widened from %s to %s "
                "during sharding compatibility resolution; recomputing page budget.",
                num_pages_override,
                dtype_to_string(requested_kvdtype),
                dtype_to_string(kvdtype),
            )
            num_pages_override = None
        elif effective_kv_head_shards != physical_kv_head_shards:
            logger.warning(
                "Ignoring provided mixed ragged `num_pages=%s` because KV cache head sharding fell back from %s to %s; "
                "recomputing page budget.",
                num_pages_override,
                physical_kv_head_shards,
                effective_kv_head_shards,
            )
            num_pages_override = None

    budget = compute_paged_cache_budget(
        {
            idx: get_page_size_bytes(page_size=int(page_size), num_kv_heads=heads, head_size=dim, kv_cache_dtype=kvdtype)
            for idx, (heads, dim) in storage_geometries.items()
        },
        available_bytes=(
            RaggedPagesCacheConfig._compute_free_hbm(
                mesh=mesh,
                runtime_sharding_resolver=runtime_sharding_resolver,
                hbm_utilization=hbm_utilization,
                kv_head_shards=effective_kv_head_shards,
                reserved_bytes_per_device=reserved_bytes_per_device,
            )
            if num_pages_override is None
            else None
        ),
        page_size=int(page_size),
        data_parallel_size=int(data_parallel_size),
        stage_layer_groups=stage_layer_groups,
        num_pages_override=num_pages_override,
        max_cache_tokens=max_cache_tokens,
    )
    num_pages = budget.num_pages
    charged_layer_count = budget.num_hidden_layers

    def _build_config(
        logical_num_kv_heads: int,
        storage_num_kv_heads: int,
        head_dim: int,
    ) -> RaggedPagesCacheConfig:
        """Create a ``RaggedPagesCacheConfig`` for one layer geometry.

        Captures ``num_pages``, ``page_size``, ``kvdtype``, and other
        outer-scope values from the enclosing function.

        Args:
            num_kv_heads: Number of KV heads for this layer group.
            head_dim: Head dimension for this layer group.

        Returns:
            A fully populated ``RaggedPagesCacheConfig``.
        """
        return RaggedPagesCacheConfig(
            num_hidden_layers=max(1, int(charged_layer_count)),
            max_model_length=int(max_length),
            num_kv_heads=int(storage_num_kv_heads),
            logical_num_kv_heads=int(logical_num_kv_heads),
            k_headdim=int(head_dim),
            v_headdim=int(head_dim),
            hbm_utilization=float(hbm_utilization),
            data_parallel_size=int(data_parallel_size),
            kv_head_shards=int(effective_kv_head_shards),
            page_size=int(page_size),
            num_pages=int(num_pages),
            max_num_pages_per_req=cdiv(int(max_length), int(page_size)),
            num_slices_per_kv_cache_update_page=get_num_slices_per_kv_cache_update_page(
                get_page_size_bytes(
                    page_size=int(page_size),
                    num_kv_heads=int(storage_num_kv_heads),
                    head_size=int(head_dim),
                    kv_cache_dtype=kvdtype,
                )
            ),
            version=version,
            _kvdtype_str=dtype_to_string(kvdtype),
        )

    per_layer_configs = {
        layer_idx: _build_config(
            logical_num_kv_heads=num_kv_heads,
            storage_num_kv_heads=storage_geometries[layer_idx][0],
            head_dim=head_dim,
        )
        for layer_idx, (num_kv_heads, head_dim) in geometries.items()
    }
    representative_layer_idx, (representative_num_kv_heads, representative_head_dim) = max(
        storage_geometries.items(),
        key=lambda item: int(item[1][0]) * int(item[1][1]),
    )
    representative = _build_config(
        logical_num_kv_heads=geometries[representative_layer_idx][0],
        storage_num_kv_heads=representative_num_kv_heads,
        head_dim=representative_head_dim,
    )
    representative._mixed_layer_configs = dict(per_layer_configs)
    return representative, per_layer_configs


def _create_mixed_standard_unified_attention_cache_configs(
    text_config: tp.Any,
    *,
    max_length: int,
    page_size: int,
    hbm_utilization: float,
    dtype: jnp.dtype,
    layer_indices: tp.Iterable[int] | None = None,
    num_pages_override: int | None = None,
    stage_layer_groups: tp.Iterable[tp.Iterable[int]] | None = None,
    max_cache_tokens: int | None = None,
    reserved_bytes_per_device: int = 0,
):
    """Create per-layer unified configs that share one mixed-geometry page pool.

    Analogous to ``_create_mixed_standard_ragged_page_cache_configs`` but for
    the unified-attention cache backend.

    Args:
        text_config: Text model configuration with layer geometry attributes,
            ``partition_manager``, and ``mesh``.
        max_length: Maximum sequence length the model supports.
        page_size: Number of tokens per cache page.
        hbm_utilization: Fraction of free HBM to allocate for the page pool.
        dtype: Data type for cache tensor elements.
        layer_indices: Optional iterable of layer indices to consider.
        num_pages_override: If given, use this page count directly.

    Returns:
        A ``(representative, per_layer_configs)`` tuple where
        *representative* is the ``UnifiedAttentionCacheConfig`` with the
        largest footprint and *per_layer_configs* maps layer index to its
        ``UnifiedAttentionCacheConfig``.

    Raises:
        ValueError: If the computed page budget is non-positive.
    """
    from easydel.caching.ragged_page.cache import get_num_slices_per_kv_cache_update_page
    from easydel.caching.unified_attention.cache import cdiv

    geometries = _resolve_standard_ragged_layer_geometries(text_config=text_config, layer_indices=layer_indices)
    runtime_sharding_resolver = text_config.runtime_sharding_resolver
    mesh = text_config.mesh
    kvdtype = dtype
    data_parallel_size = mesh_axis_size(mesh, resolve_attention_data_parallel_axis(runtime_sharding_resolver))
    bytes_av = jnp.finfo(kvdtype).bits // 8

    budget = compute_paged_cache_budget(
        {idx: 2 * int(page_size) * heads * dim * bytes_av for idx, (heads, dim) in geometries.items()},
        available_bytes=(
            UnifiedAttentionCacheConfig._compute_free_hbm(
                mesh=mesh,
                runtime_sharding_resolver=runtime_sharding_resolver,
                hbm_utilization=hbm_utilization,
                reserved_bytes_per_device=reserved_bytes_per_device,
            )
            if num_pages_override is None
            else None
        ),
        page_size=int(page_size),
        data_parallel_size=int(data_parallel_size),
        stage_layer_groups=stage_layer_groups,
        num_pages_override=num_pages_override,
        max_cache_tokens=max_cache_tokens,
    )
    num_pages = budget.num_pages
    num_hidden_layers = budget.num_hidden_layers

    def _build_config(num_kv_heads: int, head_dim: int) -> UnifiedAttentionCacheConfig:
        """Create a ``UnifiedAttentionCacheConfig`` for one layer geometry.

        Captures ``num_pages``, ``page_size``, ``kvdtype``, and other
        outer-scope values from the enclosing function.

        Args:
            num_kv_heads: Number of KV heads for this layer group.
            head_dim: Head dimension for this layer group.

        Returns:
            A fully populated ``UnifiedAttentionCacheConfig``.
        """
        page_size_bytes = 2 * int(page_size) * int(num_kv_heads) * int(head_dim) * bytes_av
        num_slices_per_page = get_num_slices_per_kv_cache_update_page(int(page_size_bytes), allow_oversized_page=True)
        dtype_key = kvdtype.type if hasattr(kvdtype, "type") else kvdtype
        return UnifiedAttentionCacheConfig(
            num_hidden_layers=num_hidden_layers,
            max_model_length=int(max_length),
            num_kv_heads=int(num_kv_heads),
            head_dim=int(head_dim),
            hbm_utilization=float(hbm_utilization),
            data_parallel_size=int(data_parallel_size),
            page_size=int(page_size),
            num_pages=int(num_pages),
            max_num_pages_per_req=cdiv(int(max_length), int(page_size)),
            num_slices_per_kv_cache_update_page=int(num_slices_per_page),
            _kvdtype_str=DTYPE_TO_STRING_MAP.get(dtype_key, str(jnp.dtype(kvdtype))),
        )

    per_layer_configs = {
        layer_idx: _build_config(num_kv_heads=num_kv_heads, head_dim=head_dim)
        for layer_idx, (num_kv_heads, head_dim) in geometries.items()
    }
    representative_num_kv_heads, representative_head_dim = max(
        geometries.values(),
        key=lambda geometry: int(geometry[0]) * int(geometry[1]),
    )
    representative = _build_config(
        num_kv_heads=representative_num_kv_heads,
        head_dim=representative_head_dim,
    )
    representative._mixed_layer_configs = dict(per_layer_configs)
    return representative, per_layer_configs


def _create_mixed_turboquant_ragged_page_cache_configs(
    text_config: tp.Any,
    *,
    max_length: int,
    page_size: int,
    hbm_utilization: float,
    turboquant_config: tp.Any,
    layer_indices: tp.Iterable[int] | None = None,
    num_pages_override: int | None = None,
    stage_layer_groups: tp.Iterable[tp.Iterable[int]] | None = None,
    max_cache_tokens: int | None = None,
    reserved_bytes_per_device: int = 0,
):
    """Create per-layer TurboQuant configs that share one mixed-geometry budget.

    Analogous to ``_create_mixed_standard_ragged_page_cache_configs`` but for
    the TurboQuant compressed-KV cache backend.

    Args:
        text_config: Text model configuration with layer geometry attributes,
            ``partition_manager``, and ``mesh``.
        max_length: Maximum sequence length the model supports.
        page_size: Number of tokens per cache page.
        hbm_utilization: Fraction of free HBM to allocate for the page pool.
        turboquant_config: TurboQuant compression configuration (provides
            ``qjl_dim`` and quantization parameters).
        layer_indices: Optional iterable of layer indices to consider.
        num_pages_override: If given, use this page count directly.

    Returns:
        A ``(representative, per_layer_configs)`` tuple where
        *representative* is the ``TurboQuantRaggedPagesCacheConfig`` with the
        largest footprint and *per_layer_configs* maps layer index to its
        ``TurboQuantRaggedPagesCacheConfig``.

    Raises:
        ValueError: If the computed page budget is non-positive.
    """
    from easydel.caching.ragged_page.cache import cdiv, per_device_hbm_budget_bytes
    from easydel.caching.turboquant_ragged_page import TurboQuantRaggedPagesCacheConfig

    geometries = _resolve_standard_ragged_layer_geometries(text_config=text_config, layer_indices=layer_indices)
    runtime_sharding_resolver = text_config.runtime_sharding_resolver
    mesh = text_config.mesh
    data_parallel_size = mesh_axis_size(mesh, resolve_attention_data_parallel_axis(runtime_sharding_resolver))
    kv_head_size = mesh_axis_size(mesh, runtime_sharding_resolver.paxis.kv_head_axis)

    def _page_bytes(num_kv_heads: int, head_dim: int) -> int:
        """Estimate bytes consumed by one page of TurboQuant KV cache.

        Accounts for key indices, key signs, key/value norms, and value
        indices based on the outer ``turboquant_config`` and ``page_size``.

        Args:
            num_kv_heads: Number of KV heads for the layer.
            head_dim: Per-head dimension for the layer.

        Returns:
            Total byte count for a single cache page.
        """
        head_dim = int(head_dim)
        qjl_dim = int(turboquant_config.qjl_dim) if getattr(turboquant_config, "qjl_dim", None) is not None else head_dim
        page_tokens = int(page_size) * int(num_kv_heads)
        key_indices_bytes = page_tokens * (head_dim // 2)
        key_signs_bytes = page_tokens * (qjl_dim // 8)
        key_norms_bytes = page_tokens * 2 * 2
        value_indices_bytes = page_tokens * (head_dim // 2)
        value_norms_bytes = page_tokens * 2
        return key_indices_bytes + key_signs_bytes + key_norms_bytes + value_indices_bytes + value_norms_bytes

    budget = compute_paged_cache_budget(
        {idx: _page_bytes(*geometry) for idx, geometry in geometries.items()},
        available_bytes=(
            per_device_hbm_budget_bytes(
                hbm_utilization,
                mode="free",
                mesh=mesh,
                reserved_bytes=reserved_bytes_per_device,
            )
            * kv_head_size
            * data_parallel_size
            if num_pages_override is None
            else None
        ),
        page_size=int(page_size),
        data_parallel_size=int(data_parallel_size),
        stage_layer_groups=stage_layer_groups,
        num_pages_override=num_pages_override,
        max_cache_tokens=max_cache_tokens,
    )
    num_pages = budget.num_pages
    charged_layer_count = budget.num_hidden_layers

    def _build_config(num_kv_heads: int, head_dim: int) -> TurboQuantRaggedPagesCacheConfig:
        """Create a ``TurboQuantRaggedPagesCacheConfig`` for one layer geometry.

        Captures ``num_pages``, ``page_size``, ``turboquant_config``, and
        other outer-scope values from the enclosing function.

        Args:
            num_kv_heads: Number of KV heads for this layer group.
            head_dim: Head dimension for this layer group.

        Returns:
            A fully populated ``TurboQuantRaggedPagesCacheConfig``.
        """
        return TurboQuantRaggedPagesCacheConfig(
            num_hidden_layers=max(1, charged_layer_count),
            max_model_length=int(max_length),
            num_kv_heads=int(num_kv_heads),
            k_headdim=int(head_dim),
            v_headdim=int(head_dim),
            hbm_utilization=float(hbm_utilization),
            data_parallel_size=int(data_parallel_size),
            page_size=int(page_size),
            num_pages=int(num_pages),
            max_num_pages_per_req=cdiv(int(max_length), int(page_size)),
            num_slices_per_kv_cache_update_page=1,
            version="v3",
            _kvdtype_str="bfloat16",
            turboquant_config=turboquant_config,
        )

    per_layer_configs = {
        layer_idx: _build_config(num_kv_heads=num_kv_heads, head_dim=head_dim)
        for layer_idx, (num_kv_heads, head_dim) in geometries.items()
    }
    representative_num_kv_heads, representative_head_dim = max(
        geometries.values(),
        key=lambda geometry: _page_bytes(*geometry),
    )
    representative = _build_config(
        num_kv_heads=representative_num_kv_heads,
        head_dim=representative_head_dim,
    )
    representative._mixed_layer_configs = dict(per_layer_configs)
    return representative, per_layer_configs


def _get_cached_mixed_standard_ragged_configs(
    config: RaggedPagesCacheConfig | None,
    *,
    layer_indices: collections.abc.Iterable[int] | None = None,
) -> dict[int, RaggedPagesCacheConfig] | None:
    """Return cached mixed-geometry ragged configs when they cover the request.

    The mixed-geometry helpers stamp the chosen per-layer configs onto the
    representative config so subsequent calls can reuse them without
    re-running the budgeting math.

    Args:
        config: Representative ``RaggedPagesCacheConfig`` returned by the
            mixed-geometry builder, or ``None``.
        layer_indices: Optional iterable narrowing the response. When given,
            ``None`` is returned if any requested layer is missing from the
            cached mapping.

    Returns:
        dict[int, RaggedPagesCacheConfig] | None: A copy of the cached
        per-layer configs (filtered by ``layer_indices`` when provided), or
        ``None`` if no cache is attached.
    """
    if config is None:
        return None

    cached_configs = getattr(config, "_mixed_layer_configs", None)
    if not isinstance(cached_configs, dict) or not cached_configs:
        return None

    normalized = {int(layer_idx): layer_config for layer_idx, layer_config in cached_configs.items()}
    if layer_indices is None:
        return normalized

    requested = [int(layer_idx) for layer_idx in layer_indices]
    if any(layer_idx not in normalized for layer_idx in requested):
        return None
    return {layer_idx: normalized[layer_idx] for layer_idx in requested}


@auto_pytree
class GreedyState:
    """State container for greedy search generation.

    Tracks the current state during greedy decoding, where the most
    probable token is selected at each step.

    Attributes:
        cur_len: Current length of generated sequences.
        sequences: Generated token sequences.
        running_token: Currently processed token.
        is_sent_finished: Boolean flags for finished sequences.
        model_kwargs: Additional model-specific arguments.
    """

    cur_len: Array
    sequences: Array
    running_token: Array
    is_sent_finished: Array
    model_kwargs: dict[str, Array]


@auto_pytree
class SampleState:
    """State container for sampling-based generation.

    Tracks the current state during sampling generation, where tokens
    are sampled from the probability distribution.

    Attributes:
        cur_len: Current length of generated sequences.
        sequences: Generated token sequences.
        running_token: Currently processed token.
        is_sent_finished: Boolean flags for finished sequences.
        prng_key: JAX PRNG key for random sampling.
        model_kwargs: Additional model-specific arguments.
    """

    cur_len: Array
    sequences: Array
    running_token: Array
    is_sent_finished: Array
    prng_key: Array
    model_kwargs: dict[str, Array]


@auto_pytree
class BeamSearchState:
    """
    State for beam search generation.

    Attributes:
        cur_len (Array): Current length of the generated sequence.
        running_sequences (Array): Generated sequences being tracked in the beam.
        running_scores (Array): Scores of the sequences being tracked in the beam.
        sequences (Array): Best generated sequences.
        scores (Array): Scores of the best generated sequences.
        is_sent_finished (Array): Boolean array indicating if a sequence is finished.
        model_kwargs (tp.Dict[str, Array]): Model specific keyword arguments.
    """

    cur_len: Array
    running_sequences: Array
    running_scores: Array
    sequences: Array
    scores: Array
    is_sent_finished: Array
    model_kwargs: dict[str, Array]


def _resolve_backend_for_esurge(config: EasyDeLBaseConfig) -> str:
    """Resolve the JAX backend label for eSurge helpers, with safe fallbacks.

    Args:
        config: Active EasyDeL config used as a fallback when
            :func:`jax.default_backend` raises.

    Returns:
        str: ``"tpu"``, ``"gpu"`` or ``"cpu"``-style backend label; defaults
        to ``"cpu"`` when nothing else can be determined.
    """
    try:
        return jax.default_backend()
    except Exception as err:
        cfg_backend = getattr(config, "backend", None)
        if cfg_backend is not None:
            return cfg_backend
        logger.warning(f"Unable to resolve JAX backend ({err}); defaulting to 'cpu' for eSurge compatibility.")
        return "cpu"


def _is_shared_indexer_layer(text_config, layer_idx: int) -> bool:
    """Return ``True`` when ``layer_idx`` reuses another layer's DSA indexer selection.

    Args:
        text_config: Text-only model configuration (may lack ``indexer_types``).
        layer_idx: Model layer index.

    Returns:
        bool: ``True`` only for an explicit ``"shared"`` entry in ``indexer_types``.
    """
    indexer_types = getattr(text_config, "indexer_types", None)
    if not isinstance(indexer_types, (list, tuple)) or not 0 <= int(layer_idx) < len(indexer_types):
        return False
    return str(indexer_types[int(layer_idx)]).lower() == "shared"


def _count_full_indexer_kv_layers(text_config, num_kv_layers: int) -> int:
    """Count the MLA-cached layers that own paged DSA indexer state.

    ``"shared"`` indexer layers are excluded. Layers whose ``layer_types`` entry is a
    linear-attention type own no MLA view and are ignored. When the schedule cannot be
    resolved every cached layer is counted, which over-budgets rather than under-budgets.

    Args:
        text_config: Text-only model configuration.
        num_kv_layers: Number of layers the MLA cache allocates views for.

    Returns:
        int: Layers charged for indexer pages, clamped to ``[0, num_kv_layers]``.
    """
    indexer_types = getattr(text_config, "indexer_types", None)
    if not isinstance(indexer_types, (list, tuple)):
        return int(num_kv_layers)
    layer_types = getattr(text_config, "layer_types", None)
    shared = 0
    for idx, indexer_type in enumerate(indexer_types):
        if str(indexer_type).lower() != "shared":
            continue
        if isinstance(layer_types, (list, tuple)) and idx < len(layer_types):
            if "linear" in str(layer_types[idx]).lower():
                continue
        shared += 1
    return max(0, min(int(num_kv_layers), int(num_kv_layers) - shared))


def _count_kv_layers(text_config) -> int:
    """Count layers that consume KV cache pages.

    For hybrid models (mixed attention + linear/recurrent), only attention
    layers consume KV cache pages. Returns the total ``num_hidden_layers``
    when no ``layer_types`` attribute is present.

    Args:
        text_config: Text-only model configuration.

    Returns:
        int: Number of layers that need KV pages allocated.
    """
    num_hidden_layers = int(
        getattr(text_config, "num_cache_layers", None) or getattr(text_config, "num_hidden_layers", 1) or 1
    )
    layer_types = getattr(text_config, "effective_layer_types", None) or getattr(text_config, "layer_types", None)
    if isinstance(layer_types, (list, tuple)):
        num_kv_layers = sum(1 for layer_type in layer_types if _is_kv_attention_layer_type(layer_type))
        if num_kv_layers > 0:
            return int(num_kv_layers)
    return num_hidden_layers


class EasyGenerationMixin:
    """Mixin class providing text generation capabilities for EasyDeL models.

    This mixin adds comprehensive text generation functionality to model classes,
    supporting multiple generation strategies including greedy search, sampling,
    and beam search. It provides integration with HuggingFace's GenerationConfig
    and includes specialized support for the eSurge high-performance inference engine.

    The mixin handles:
    - KV cache initialization and management for efficient autoregressive generation
    - Multiple cache types: TransformerCache, HybridCache, RaggedPagesCache, UnifiedAttentionCache
    - Logits processing and warping (temperature, top-k, top-p, etc.)
    - Generation constraints (min/max length, forced tokens, n-gram repetition)
    - Encoder-decoder model support
    - eSurge continuous-batching inference engine integration

    Attributes:
        config_class: The configuration class type for this model.
        config: The model's configuration instance.
        base_model_prefix: The prefix used for the base model in state dicts.
        _model_task: Optional task identifier for the model.
        _model_type: Optional model type identifier.

    Example:
        >>> # Model class inherits from EasyGenerationMixin
        >>> class MyModel(EasyGenerationMixin, spx.Module):
        ...     pass
        >>>
        >>> # Generate text using the model
        >>> output = model.generate(
        ...     input_ids=input_ids,
        ...     max_length=100,
        ...     temperature=0.8,
        ...     top_p=0.95,
        ...     do_sample=True
        ... )
        >>> print(output.sequences)

    Note:
        This mixin expects the model to have a `forward` method that accepts
        `input_ids` and returns logits, as well as a `config` attribute.
    """

    config_class: type[EasyDeLBaseConfig]
    config: EasyDeLBaseConfig
    base_model_prefix: str
    _model_task: str | None = None
    _model_type: str | None = None

    #: Families whose traced ``generate`` path cannot run with active gradient
    #: checkpointing (e.g. OpenELM) set this to ``True``; ``generate`` then
    #: swaps in the generation-compatible graph before tracing. Families opt in
    #: here instead of being special-cased inside the generic driver.
    requires_generation_compatible_graph: bool = False
    #: Backward-compatible opt-in name; either capability enables the swap.
    needs_generation_compatible_model: bool = False

    def _pp_stage_groups_for_cache_budget(
        self,
        layer_indices: tp.Iterable[int],
        *,
        total_layers: int,
    ) -> list[list[int]]:
        """Group cache-bearing layers by their physical PP owner for sizing.

        Args:
            layer_indices: Iterable of cache-bearing layer indices to
                partition.
            total_layers: Total layer count used to map an index to a
                physical PP rank.

        Returns:
            list[list[int]]: One list of layer indices per physical PP rank
            that owns at least one cache-bearing layer; a single bucket when
            pipeline parallelism is not in use.
        """
        indices = [int(idx) for idx in layer_indices]
        if not indices:
            return []
        if self._pipeline_physical_stage_count() <= 1:
            return [indices]
        groups: dict[int, list[int]] = collections.defaultdict(list)
        for idx in indices:
            stage_idx, _ = self._layer_physical_stage_assignment(idx, total_layers)
            groups[int(stage_idx)].append(idx)
        return list(groups.values())

    def _pp_stage_cache_layer_count(
        self,
        layer_indices: tp.Iterable[int],
        *,
        total_layers: int,
    ) -> int:
        """Return the worst-case cache-bearing layer count per physical PP stage.

        Used to size paged-cache pools so the busiest stage still fits in its
        HBM budget.

        Args:
            layer_indices: Iterable of cache-bearing layer indices.
            total_layers: Total layer count used to map an index to a
                physical PP rank.

        Returns:
            int: Maximum number of cache-bearing layers assigned to any
            single physical PP rank; ``0`` when ``layer_indices`` is empty.
        """
        groups = self._pp_stage_groups_for_cache_budget(layer_indices, total_layers=total_layers)
        if not groups:
            return 0
        return max(len(group) for group in groups)

    def _standard_ragged_layer_indices_for_cache_budget(self) -> list[int]:
        """Return layers whose attention cache is backed by standard ragged pages.

        Used while computing the per-stage cache budget so that mixed-cache
        models (e.g. parallel attention + recurrent state) only account for
        the layers that actually consume paged KV pages.

        Returns:
            list[int]: Sorted, de-duplicated list of layer indices that own
            a :class:`RaggedPagesCacheView` (directly or as part of a
            :class:`ParallelHybridCacheView`).
        """
        from easydel.caching import ParallelHybridCacheView

        cache_view_mapping = self.get_operations_cache_view()
        cache_view_mapping_by_slot = self.get_operations_cache_view_by_slot()
        indices: list[int] = []
        for layer_idx, view_class in cache_view_mapping.items():
            if _is_standard_ragged_view_class(view_class):
                indices.append(int(layer_idx))
                continue
            if view_class is ParallelHybridCacheView and any(
                _is_standard_ragged_view_class(cls) for cls in cache_view_mapping_by_slot.get(layer_idx, {}).values()
            ):
                indices.append(int(layer_idx))
        return sorted(set(indices))

    def init_cache(
        self,
        batch_size: int,
        max_length: int,
        starts: int | None = None,
        shardings: dict | None = None,
        pad_token_id: int | None = None,
    ):
        """
        Initializes and returns the appropriate cache type for this model.

        This method automatically detects the cache type needed based on the model's
        operations and creates the appropriate cache:
        - For pure transformer models: Returns TransformerCache
        - For hybrid/recurrent models: Returns HybridCache via init_operations_cache

        Args:
            batch_size (int): The batch size for the cache.
            max_length (int): The maximum sequence length the cache needs to support.
            starts (int | None): Optional starting positions for the cache sequences.
                If provided, influences the initial state. Defaults to None (usually 0).
            shardings (dict | None): Optional mapping of cache field names (such as
                ``key`` or ``value``) or slash-delimited pytree paths to NamedSharding
                or PartitionSpec values. Unspecified fields retain their placement.
            pad_token_id (int | None): The ID of the padding token. If None, it's inferred.

        Returns:
            TransformerCache or HybridCache depending on the model type.
        """
        from easydel.caching import TransformerCache, TransformerCacheView

        text_config = self.config.get_text_config()
        cache_type = self.get_inference_cache_type()
        uses_mixed_standard_geometry = _has_mixed_standard_ragged_geometry(text_config=text_config)

        if cache_type == "transformer" and not uses_mixed_standard_geometry:
            config = self.create_transformer_cache_config(
                batch_size=batch_size,
                max_length=max_length,
                pad_token_id=pad_token_id,
            )
            quantizer = self._quant_class(quantization_config=text_config.kv_cache_quantization_config)
            masking_details = text_config.get_mask_details()
            views = []
            kv_shared = getattr(text_config, "get_kv_shared_layer_mapping", lambda: {})()
            with text_config.mesh:
                for layer_idx in range(config.num_hidden_layers):
                    if layer_idx in kv_shared:
                        views.append(None)
                        continue
                    with self._layer_stage_context(layer_idx, total_layers=config.num_hidden_layers):
                        views.append(
                            TransformerCacheView.init(
                                config=config,
                                layer_index=layer_idx,
                                mesh=text_config.mesh,
                                runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                                dtype=text_config.kvdtype,
                                starts=starts,
                                quantizer=quantizer,
                                masking_details=(
                                    masking_details.get(layer_idx)
                                    if isinstance(masking_details, dict)
                                    else masking_details
                                ),
                            )
                        )
            cache = TransformerCache(views=views)
        else:
            # Mixed-geometry transformer stacks still need per-layer cache views,
            # even when every layer is attention-only.
            cache = self.init_operations_cache(
                batch_size=batch_size,
                max_length=max_length,
                starts=starts,
                dtype=text_config.kvdtype,
                quantizer=self._quant_class(
                    quantization_config=text_config.kv_cache_quantization_config,
                ),
                masking_details=text_config.get_mask_details() if cache_type != "ragged" else None,
            )
        return _apply_cache_shardings(cache, shardings, text_config.mesh)

    def get_inference_cache_type(self) -> str:
        """Determine the appropriate cache type for inference based on model operations.

        This method uses dynamic discovery to inspect the actual operations and
        determine the best cache type:
        - "hybrid": For models with recurrent layers (e.g., Qwen3Next with attention + linear)
        - "transformer": For pure attention models using TransformerCache
        - "ragged": For models that only support RaggedPagesCache

        The returned cache type is used by execution managers to initialize the
        appropriate cache and metadata structures.

        Returns:
            str: "hybrid", "transformer", or "ragged" based on model operations.

        Example:
            >>> cache_type = model.get_inference_cache_type()
            >>> if cache_type == "ragged":
            ...     cache = model.init_operations_cache(...)
        """
        cache_info = self.get_operations_cache_info()
        return cache_info.get_recommended_cache_type()

    def create_transformer_cache_config(
        self,
        batch_size: int,
        max_length: int,
        pad_token_id: int | None = None,
        layer_idx: int | None = None,
    ):
        """Create TransformerCacheConfig from model configuration.

        Args:
            batch_size: Batch size for inference.
            max_length: Maximum sequence length.
            pad_token_id: Optional pad token id override.
            layer_idx: Optional layer index for mixed-geometry transformer
                stacks whose KV geometry varies by layer.

        Returns:
            TransformerCacheConfig configured for the model.
        """
        from easydel.caching import TransformerCacheConfig

        text_config = self.config.get_text_config()

        if pad_token_id is None:
            pad_token_id = getattr(text_config, "pad_token_id", 0)

        num_hidden_layers = getattr(text_config, "num_cache_layers", None) or getattr(
            text_config, "num_hidden_layers", 1
        )

        phys_layer_idx = layer_idx
        if layer_idx is not None and getattr(text_config, "is_looped", False):
            schedule = text_config.loop_layer_schedule
            if 0 <= int(layer_idx) < len(schedule):
                phys_layer_idx = schedule[int(layer_idx)][0]

        num_kv_heads, key_dim, value_dim = _resolve_expanded_kv_cache_geometry(text_config, layer_idx=phys_layer_idx)

        return TransformerCacheConfig.create(
            batch_size=batch_size,
            sequence_length=max_length,
            num_hidden_layers=num_hidden_layers,
            pad_token_id=pad_token_id,
            num_heads=num_kv_heads,
            head_dim=key_dim if key_dim == value_dim else None,
            key_dim=key_dim,
            value_dim=value_dim,
        )

    def _call_create_recurrent_cache_config(
        self,
        *,
        batch_size: int,
        layer_idx: int | None = None,
    ):
        """Invoke ``create_recurrent_cache_config``, forwarding ``layer_idx`` when accepted.

        Preserves compatibility with model subclasses that override
        ``create_recurrent_cache_config(self, batch_size)`` without ``layer_idx``.
        """
        fn = self.create_recurrent_cache_config
        try:
            params = inspect.signature(fn).parameters
            accepts_layer_idx = "layer_idx" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            accepts_layer_idx = False
        if accepts_layer_idx:
            return fn(batch_size=batch_size, layer_idx=layer_idx)
        return fn(batch_size=batch_size)

    def create_recurrent_cache_config(self, batch_size: int, layer_idx: int | None = None):
        """Create RecurrentCacheConfig from model configuration.

        This method automatically detects the recurrent architecture type
        (multi-conv parallel hybrid, Qwen3-Next, FalconH1, Mamba2, Mamba) and
        creates the appropriate cache configuration.

        Args:
            batch_size (int): Batch size for inference.
            layer_idx (int | None): Optional logical cache layer index for
                architectures whose per-layer conv widths vary across layers.

        Returns:
            RecurrentCacheConfig: Cache configuration appropriate for the model's
                recurrent layer architecture.

        Raises:
            ValueError: If intermediate_size cannot be inferred for certain architectures.
        """
        from easydel.caching import RecurrentCacheConfig

        text_config = self.config.get_text_config()

        partition_axis = getattr(text_config, "partition_axis", None)
        if partition_axis is None:
            partition_axis = PartitionAxis()

        num_hidden_layers = getattr(text_config, "num_cache_layers", None) or getattr(
            text_config, "num_hidden_layers", 1
        )

        # 0) Multi-conv / conv-only parallel hybrid layers (e.g., Inkling 2)
        layer_conv_dims_fn = getattr(text_config, "layer_conv_dims", None)
        if callable(layer_conv_dims_fn):
            slot_idx = 0 if layer_idx is None else int(layer_idx)
            conv_dims = tuple(int(dim) for dim in layer_conv_dims_fn(slot_idx))
            layer_conv_slices_fn = getattr(text_config, "layer_conv_slices", None)
            if callable(layer_conv_slices_fn):
                conv_slices = tuple((int(start), int(end)) for start, end in layer_conv_slices_fn(slot_idx))
            else:
                offset = 0
                slices_list: list[tuple[int, int]] = []
                for dim in conv_dims:
                    slices_list.append((offset, offset + dim))
                    offset += dim
                conv_slices = tuple(slices_list)
            conv_kernel_size = int(
                getattr(text_config, "conv_kernel_size", None) or getattr(text_config, "d_conv", None) or 4
            )
            layer_conv_shard_head_axes_fn = getattr(text_config, "layer_conv_shard_head_axes", None)
            if callable(layer_conv_shard_head_axes_fn):
                conv_buffer_shard_head_axes = tuple(bool(x) for x in layer_conv_shard_head_axes_fn(slot_idx))
            else:
                conv_buffer_shard_head_axes = (False,) * len(conv_dims)
            return RecurrentCacheConfig.create(
                num_hidden_layers=num_hidden_layers,
                partition_axis=partition_axis,
                batch_size=batch_size,
                conv_dim=sum(conv_dims),
                conv_kernel_size=conv_kernel_size,
                recurrent_state_shape=None,
                conv_shard_head_axis=False,
                conv_slices=conv_slices,
                conv_buffer_dims=conv_dims,
                conv_buffer_shard_head_axes=conv_buffer_shard_head_axes,
            )

        # 1) Qwen3-Next / GatedDeltaRule-style linear attention
        has_linear_attn_fields = any(
            hasattr(text_config, name)
            for name in (
                "linear_num_value_heads",
                "linear_num_key_heads",
                "linear_key_head_dim",
                "linear_value_head_dim",
                "linear_conv_kernel_dim",
            )
        )
        if has_linear_attn_fields:
            conv_dim = getattr(text_config, "linear_d_inner", None)
            if conv_dim is None:
                num_k_heads = getattr(text_config, "linear_num_key_heads", None)
                head_k_dim = getattr(text_config, "linear_key_head_dim", None)
                num_v_heads = getattr(text_config, "linear_num_value_heads", None)
                head_v_dim = getattr(text_config, "linear_value_head_dim", None)
                if num_k_heads and head_k_dim and num_v_heads and head_v_dim:
                    key_dim = num_k_heads * head_k_dim
                    value_dim = num_v_heads * head_v_dim
                    conv_dim = key_dim * 2 + value_dim
                elif num_k_heads and head_k_dim:
                    conv_dim = num_k_heads * head_k_dim
                else:
                    conv_dim = getattr(text_config, "intermediate_size", 2048)

            conv_kernel_size = getattr(text_config, "linear_conv_kernel_dim", None)
            if conv_kernel_size is None:
                conv_kernel_size = getattr(text_config, "d_conv", 4)

            num_heads = getattr(text_config, "linear_num_value_heads", None) or getattr(
                text_config, "linear_num_key_heads", None
            )
            head_dim = getattr(text_config, "linear_key_head_dim", None)
            d_state = getattr(text_config, "linear_d_state", None)
            if d_state is None:
                d_state = getattr(text_config, "linear_value_head_dim", None) or 64

            recurrent_shape: tuple[int, ...]
            if num_heads is not None and head_dim is not None:
                # GDR/KDA-style recurrent state: [batch, num_heads, head_dim(key), d_state(value)]
                recurrent_shape = (int(num_heads), int(head_dim), int(d_state))
            else:
                # Fallback: Mamba-style recurrent state
                recurrent_shape = (int(conv_dim), int(d_state))

            return RecurrentCacheConfig.create(
                num_hidden_layers=num_hidden_layers,
                partition_axis=partition_axis,
                batch_size=batch_size,
                conv_dim=int(conv_dim),
                conv_kernel_size=int(conv_kernel_size),
                recurrent_state_shape=recurrent_shape,
            )

        # 2) FalconH1-style (mamba_* prefixed attributes)
        is_falcon_h1 = all(
            hasattr(text_config, name)
            for name in (
                "mamba_n_heads",
                "mamba_d_head",
                "mamba_n_groups",
                "mamba_d_state",
                "mamba_d_conv",
            )
        )
        if is_falcon_h1:
            intermediate_size = getattr(text_config, "mamba_intermediate_size", None)
            if intermediate_size is None:
                mamba_d_ssm = getattr(text_config, "mamba_d_ssm", None)
                if mamba_d_ssm is not None:
                    intermediate_size = mamba_d_ssm
                else:
                    hidden_size = getattr(text_config, "hidden_size", None)
                    mamba_expand = getattr(text_config, "mamba_expand", 2)
                    if hidden_size is None:
                        raise ValueError("Could not infer intermediate_size for FalconH1 recurrent cache config.")
                    intermediate_size = int(mamba_expand * hidden_size)

            state_size = int(text_config.mamba_d_state)
            n_groups = int(text_config.mamba_n_groups)
            conv_dim = int(intermediate_size + 2 * n_groups * state_size)
            conv_kernel_size = int(text_config.mamba_d_conv)
            recurrent_shape = (int(text_config.mamba_n_heads), int(text_config.mamba_d_head), state_size)

            return RecurrentCacheConfig.create(
                num_hidden_layers=num_hidden_layers,
                partition_axis=partition_axis,
                batch_size=batch_size,
                conv_dim=conv_dim,
                conv_kernel_size=conv_kernel_size,
                recurrent_state_shape=recurrent_shape,
            )

        # 3) Mamba2-style state space models (standard naming)
        is_mamba2 = all(
            hasattr(text_config, name)
            for name in (
                "num_heads",
                "head_dim",
                "n_groups",
                "state_size",
                "conv_kernel",
            )
        )
        if is_mamba2:
            intermediate_size = getattr(text_config, "intermediate_size", None)
            if intermediate_size is None:
                hidden_size = getattr(text_config, "hidden_size", None)
                expand = getattr(text_config, "expand", 2)
                if hidden_size is None:
                    raise ValueError("Could not infer intermediate_size for Mamba2 recurrent cache config.")
                intermediate_size = int(expand * hidden_size)

            state_size = int(text_config.state_size)
            n_groups = int(text_config.n_groups)
            conv_dim = int(intermediate_size + 2 * n_groups * state_size)
            conv_kernel_size = int(text_config.conv_kernel)
            recurrent_shape = (int(text_config.num_heads), int(text_config.head_dim), state_size)

            return RecurrentCacheConfig.create(
                num_hidden_layers=num_hidden_layers,
                partition_axis=partition_axis,
                batch_size=batch_size,
                conv_dim=conv_dim,
                conv_kernel_size=conv_kernel_size,
                recurrent_state_shape=recurrent_shape,
            )

        # 4) Mamba-style state space models
        is_mamba = all(hasattr(text_config, name) for name in ("state_size", "conv_kernel", "intermediate_size"))
        if is_mamba:
            intermediate_size = int(text_config.intermediate_size)
            state_size = int(text_config.state_size)
            conv_kernel_size = int(text_config.conv_kernel)
            recurrent_shape = (intermediate_size, state_size)

            return RecurrentCacheConfig.create(
                num_hidden_layers=num_hidden_layers,
                partition_axis=partition_axis,
                batch_size=batch_size,
                conv_dim=intermediate_size,
                conv_kernel_size=conv_kernel_size,
                recurrent_state_shape=recurrent_shape,
            )

        # 5) Generic fallback
        conv_dim = getattr(text_config, "intermediate_size", 2048)
        conv_kernel_size = getattr(text_config, "d_conv", 4)
        d_state = getattr(text_config, "state_size", 64)
        return RecurrentCacheConfig.create(
            num_hidden_layers=num_hidden_layers,
            partition_axis=partition_axis,
            batch_size=batch_size,
            conv_dim=int(conv_dim),
            conv_kernel_size=int(conv_kernel_size),
            recurrent_state_shape=(int(conv_dim), int(d_state)),
        )

    def create_kda_cache_config(self, batch_size: int, *, serving: bool = False):
        """Create KDACacheConfig from model configuration.

        Creates cache configuration for models using Key-Dependent Attention (KDA)
        mechanisms like certain linear attention variants.

        Args:
            batch_size (int): Batch size for inference.
            serving (bool): Whether the cache serves eSurge. Only serving caches split their heads over the head
                and expert-parallel axes (``kda_serving_ep_split``, see
                :func:`easydel.layers.linear_attention._kda.kda_serving_head_axes`); ``init_cache`` caches never do.

        Returns:
            KDACacheConfig: Cache configuration for KDA-style attention layers.

        Raises:
            ValueError: If num_heads cannot be inferred from the model configuration.
        """
        from easydel.caching import KDACacheConfig
        from easydel.layers.linear_attention import kda_layer_spec  # lazy: layers import this mixin's package
        from easydel.layers.linear_attention._kda import kda_serving_head_axes

        text_config = self.config.get_text_config()

        partition_axis = getattr(text_config, "partition_axis", None)
        if partition_axis is None:
            partition_axis = PartitionAxis()

        # The same shape reader the KDA layer uses, so a layer and its cache cannot disagree.
        spec = kda_layer_spec(text_config)
        return KDACacheConfig.create(
            num_hidden_layers=getattr(text_config, "num_hidden_layers", 1),
            partition_axis=partition_axis,
            batch_size=batch_size,
            key_dim=spec.key_dim,
            value_dim=spec.value_dim,
            d_conv=spec.d_conv,
            recurrent_state_shape=(spec.num_heads, spec.head_k_dim, spec.head_v_dim),
            # Serving caches: heads over (head axis, ep axis) where the mesh allows it; None keeps the head axis.
            head_shard_axes=kda_serving_head_axes(text_config, serving=serving),
        )

    def estimate_non_paged_cache_bytes_per_device(
        self,
        *,
        batch_size: int,
        dtype: jnp.dtype | None = None,
        serving: bool = True,
        headroom_ratio: float = 1.1,
    ) -> int:
        """Estimate per-device HBM bytes needed by fixed-size recurrent/KDA cache layers.

        Hybrid models (e.g. Qwen4-MoE, Qwen3Next, Qwen3.5, FalconH1, KDA) allocate
        both paged KV caches and fixed-size recurrent/convolutional state buffers.
        Reserving this footprint before sizing the paged KV pool prevents the paged
        cache from consuming HBM still needed by the recurrent states.

        Args:
            batch_size: Maximum number of concurrent recurrent state slots.
            dtype: Base KV cache dtype; recurrent dtype is resolved via
                :func:`_resolve_recurrent_cache_dtype`.
            serving: Whether serving-mode head splitting (e.g. KDA EP split) applies.
            headroom_ratio: Multiplier (>= 1.0) covering allocator padding/alignment.

        Returns:
            Estimated per-device bytes to reserve (``0`` for pure-attention models).
        """
        from easydel.caching import KDACacheView, ParallelHybridCacheView, RecurrentCacheView

        batch_size = int(batch_size)
        if batch_size <= 0:
            return 0
        cache_view_mapping = self.get_operations_cache_view()
        if not cache_view_mapping:
            return 0

        text_config = self.config.get_text_config()
        if dtype is None:
            dtype = getattr(text_config, "kvdtype", jnp.bfloat16)
            if isinstance(dtype, str):
                dtype = getattr(jnp, dtype, jnp.bfloat16)
        recurrent_dtype = _resolve_recurrent_cache_dtype(text_config, dtype)
        mesh = text_config.mesh

        per_layer_bytes: dict[int, int] = {}
        for idx, view_class in cache_view_mapping.items():
            layer_idx = int(idx)
            if view_class is KDACacheView:
                cfg = self.create_kda_cache_config(batch_size=batch_size, serving=serving)
                per_layer_bytes[layer_idx] = int(cfg.bytes_per_device(dtype=recurrent_dtype, mesh=mesh))
            elif view_class is ParallelHybridCacheView or (
                isinstance(view_class, type) and issubclass(view_class, RecurrentCacheView)
            ):
                cfg = self._call_create_recurrent_cache_config(batch_size=batch_size, layer_idx=layer_idx)
                per_layer_bytes[layer_idx] = int(cfg.bytes_per_device(dtype=recurrent_dtype, mesh=mesh))

        if not per_layer_bytes:
            return 0

        total_layers = int(
            getattr(text_config, "num_cache_layers", None)
            or getattr(text_config, "num_hidden_layers", max(per_layer_bytes) + 1)
        )
        stage_groups = self._pp_stage_groups_for_cache_budget(list(per_layer_bytes), total_layers=total_layers)
        if stage_groups:
            max_stage_bytes = max(sum(per_layer_bytes.get(int(i), 0) for i in group) for group in stage_groups)
        else:
            max_stage_bytes = sum(per_layer_bytes.values())
        return int(max_stage_bytes * max(1.0, float(headroom_ratio)))

    def _create_standard_ragged_page_cache_config(
        self,
        max_length: int,
        *,
        page_size: int = 128,
        hbm_utilization: float = 0.9,
        dtype: jnp.dtype | None = None,
        num_hidden_layers_override: int | None = None,
        max_cache_tokens: int | None = None,
        reserved_bytes_per_device: int = 0,
    ):
        """Create a standard :class:`RaggedPagesCacheConfig` for this model.

        Stores expanded K/V states, including full-head MLA projections when
        the active kernel does not use compressed MLA pages. Detects mixed
        standard-ragged geometries (e.g. Gemma4 layers with different KV heads)
        and dispatches to the mixed-geometry builder when needed.

        Args:
            max_length: Maximum sequence length the cache must support.
            page_size: Number of tokens per cache page.
            hbm_utilization: Fraction of free HBM to allocate to the page
                pool.
            dtype: KV dtype override. ``None`` defers to the model's
                ``kvdtype``.
            num_hidden_layers_override: Forces a specific number of cache
                layers (used by callers that already know the per-stage
                layer count).
            max_cache_tokens: Optional hard ceiling on total KV-cache tokens;
                forwarded to ``RaggedPagesCacheConfig.create`` so the page
                count becomes ``min(hbm-derived, this)``. ``None`` = no cap.

        Returns:
            RaggedPagesCacheConfig: Ready-to-use config sized for the
            current model and mesh.
        """
        from easydel.caching import RaggedPagesCacheConfig

        text_config = self.config.get_text_config()
        if dtype is None:
            dtype = getattr(text_config, "kvdtype", jnp.bfloat16)
            if isinstance(dtype, str):
                dtype = getattr(jnp, dtype, jnp.bfloat16)

        num_kv_heads, key_dim, value_dim = _resolve_expanded_kv_cache_geometry(text_config)

        layer_indices = self._standard_ragged_layer_indices_for_cache_budget()
        if num_hidden_layers_override is not None:
            num_hidden_layers = int(num_hidden_layers_override)
        elif layer_indices:
            num_hidden_layers = self._pp_stage_cache_layer_count(
                layer_indices,
                total_layers=int(
                    getattr(text_config, "num_cache_layers", None)
                    or getattr(text_config, "num_hidden_layers", max(layer_indices) + 1)
                ),
            )
        else:
            num_hidden_layers = _count_kv_layers(text_config)
        if num_hidden_layers <= 0:
            num_hidden_layers = 1
        if num_kv_heads is None or int(num_kv_heads) <= 0:
            num_kv_heads = 1
        if key_dim is None or int(key_dim) <= 0:
            key_dim = 1
        if value_dim is None or int(value_dim) <= 0:
            value_dim = 1

        extra_replicated_page_bytes_per_layer = 0
        if layer_indices:
            cache_view_mapping = self.get_operations_cache_view()
            cache_view_slots = self.get_operations_cache_view_by_slot()
            raw_mesh = getattr(text_config.mesh, "jax_mesh", text_config.mesh)
            mesh_devices = getattr(raw_mesh, "devices", None)
            if mesh_devices is not None and not callable(mesh_devices):
                flat_devices = np.asarray(mesh_devices, dtype=object).reshape(-1)
                is_tpu = bool(len(flat_devices)) and getattr(flat_devices[0], "platform", None) == "tpu"
            else:
                is_tpu = jax.default_backend() == "tpu"

            per_layer_extras: list[int] = []
            for idx in layer_indices:
                layer_extra = 0
                view_cls = cache_view_mapping.get(int(idx))
                extra_fn = getattr(view_cls, "extra_replicated_page_bytes_per_layer", None)
                if callable(extra_fn):
                    layer_extra += max(0, int(extra_fn(text_config, page_size=page_size, kvdtype=dtype, is_tpu=is_tpu)))
                else:
                    for slot_cls in (cache_view_slots.get(int(idx)) or {}).values():
                        slot_fn = getattr(slot_cls, "extra_replicated_page_bytes_per_layer", None)
                        if callable(slot_fn):
                            layer_extra += max(
                                0, int(slot_fn(text_config, page_size=page_size, kvdtype=dtype, is_tpu=is_tpu))
                            )
                per_layer_extras.append(layer_extra)
            if any(per_layer_extras):
                extra_replicated_page_bytes_per_layer = (sum(per_layer_extras) + len(per_layer_extras) - 1) // len(
                    per_layer_extras
                )

        attn_mechanism = _normalize_attn_mechanism_value(getattr(text_config, "attn_mechanism", None))
        version = "v2" if attn_mechanism == "ragged_page_attention_v2" else "v3"

        if _has_mixed_standard_ragged_geometry(text_config=text_config):
            representative, _ = _create_mixed_standard_ragged_page_cache_configs(
                text_config=text_config,
                max_length=max_length,
                page_size=page_size,
                hbm_utilization=hbm_utilization,
                dtype=dtype,
                version=version,
                max_cache_tokens=max_cache_tokens,
                reserved_bytes_per_device=reserved_bytes_per_device,
            )
            return representative

        return RaggedPagesCacheConfig.create(
            mesh=text_config.mesh,
            runtime_sharding_resolver=text_config.runtime_sharding_resolver,
            kvdtype=dtype,
            num_hidden_layers=int(num_hidden_layers),
            num_kv_heads=int(num_kv_heads),
            max_model_length=max_length,
            kv_head_dim_size=int(key_dim),
            k_headdim=int(key_dim),
            v_headdim=int(value_dim),
            hbm_utilization=hbm_utilization,
            page_size=page_size,
            version=version,
            max_cache_tokens=max_cache_tokens,
            extra_replicated_page_bytes_per_layer=extra_replicated_page_bytes_per_layer,
            reserved_bytes_per_device=reserved_bytes_per_device,
        )

    def num_draft_cache_layers(self) -> int:
        """Draft layers (a nextn/MTP head) that write into the target's paged attention pool.

        The paged pool budgets their pages and :meth:`init_operations_cache` allocates their views after the decoder
        layers, so a compiled model step returns the cache with the structure it was built from. Models with such a
        head override this; the default is none.

        Returns:
            The number of draft layers needing a paged view.
        """
        return 0

    def _create_mla_ragged_page_cache_config(
        self,
        max_length: int,
        *,
        page_size: int = 128,
        hbm_utilization: float = 0.9,
        dtype: jnp.dtype | None = None,
        num_hidden_layers_override: int | None = None,
        max_cache_tokens: int | None = None,
        indexer_page_kwargs: dict | None = None,
        indexer_num_layers_override: int | None = None,
        reserved_bytes_per_device: int = 0,
    ):
        """Create an MLA-specific :class:`MLARaggedPagesCacheConfig`.

        Reads the compressed-KV layout (``kv_lora_rank`` / ``kv_lora_dim`` /
        legacy ``qk_nope_head_dim`` fallback) plus the RoPE branch
        (``qk_rope_head_dim``) from the text config.

        Args:
            max_length: Maximum sequence length the cache must support.
            page_size: Number of tokens per cache page.
            hbm_utilization: Fraction of free HBM to allocate to the page
                pool.
            dtype: KV dtype override. ``None`` defers to the model's
                ``kvdtype``.
            num_hidden_layers_override: Forces a specific number of cache
                layers (used by per-stage callers).
            max_cache_tokens: Optional hard cap on cached tokens.
            indexer_page_kwargs: Explicit paged DSA indexer layout
                (``indexer_key_dim`` / ``indexer_gate_dim`` / ``indexer_kpool``);
                ``None`` derives it for pooled indexers (``index_kpool > 1``).
            indexer_num_layers_override: Number of full indexer owners on the
                stage being budgeted. ``None`` counts model-wide owners.

        Returns:
            MLARaggedPagesCacheConfig: Ready-to-use MLA cache config.

        Raises:
            ValueError: If the MLA-specific dimensions cannot be inferred
                from the text config.
        """
        from easydel.caching import MLARaggedPagesCacheConfig

        text_config = self.config.get_text_config()
        if dtype is None:
            dtype = getattr(text_config, "kvdtype", jnp.bfloat16)
            if isinstance(dtype, str):
                dtype = getattr(jnp, dtype, jnp.bfloat16)

        num_hidden_layers = (
            int(num_hidden_layers_override) if num_hidden_layers_override is not None else _count_kv_layers(text_config)
        )
        if num_hidden_layers <= 0:
            num_hidden_layers = 1

        # Shared MLA models cache the compressed latent ``compressed_kv`` with
        # width ``kv_lora_rank`` (or ``kv_lora_dim``) plus the RoPE branch.
        # Some model-specific overrides intentionally use a different layout, but
        # the generic helper must follow the shared compressed-KV path.
        kv_lora_rank = getattr(text_config, "kv_lora_rank", None)
        if kv_lora_rank is None:
            kv_lora_rank = getattr(text_config, "kv_lora_dim", None)
        if kv_lora_rank is None:
            # Backward-compatible fallback for configs that only expose the
            # non-RoPE query width.
            kv_lora_rank = getattr(text_config, "qk_nope_head_dim", None)
        qk_rope_head_dim = getattr(text_config, "qk_rope_head_dim", None)
        if kv_lora_rank is None or int(kv_lora_rank) <= 0:
            raise ValueError(
                "MLA ragged cache requires positive `kv_lora_rank` "
                "(or `kv_lora_dim` / `qk_nope_head_dim`) on text config."
            )
        if qk_rope_head_dim is None or int(qk_rope_head_dim) < 0:
            raise ValueError("MLA ragged cache requires non-negative `qk_rope_head_dim` on text config.")

        # NoPE MLA models (``qk_rope_head_dim == 0``) may request a zero-padded
        # cache rope width (``mla_cache_rope_width``): the Pallas MLA kernel
        # needs a 128-aligned rope component, so the cache stores
        # ``kv_lora_rank + mla_cache_rope_width`` while the model itself feeds
        # rope tensors padded with zeros. Zero padding contributes nothing to
        # the attention scores, so numerics are unchanged.
        cache_rope_width = getattr(text_config, "mla_cache_rope_width", None)
        if cache_rope_width is not None:
            qk_rope_head_dim = int(cache_rope_width)
            if qk_rope_head_dim < 0:
                raise ValueError(f"`mla_cache_rope_width` must be non-negative, got {cache_rope_width}.")

        mla_num_heads = getattr(text_config, "num_attention_heads", None)
        if mla_num_heads is None:
            mla_num_heads = getattr(text_config, "num_key_value_heads", None)
        if mla_num_heads is None or int(mla_num_heads) <= 0:
            mla_num_heads = 1

        # Pooled DSA indexers (GLM-5 k-pool) keep their per-token ``key | gate`` state
        # and completed-pool summaries in pages sharing the KV page table, so the
        # serving path scores the real history instead of only the current step.
        # Per-token indexers opt in from their own cache-config builder via ``indexer_page_kwargs``.
        indexer_kwargs: dict = dict(indexer_page_kwargs or {})
        index_kpool = int(getattr(text_config, "index_kpool", 1) or 1)
        index_head_dim = int(getattr(text_config, "index_head_dim", 0) or 0)
        if not indexer_kwargs and index_kpool > 1 and index_head_dim > 0:
            indexer_kwargs = dict(
                indexer_key_dim=index_head_dim,
                indexer_gate_dim=index_head_dim,
                indexer_kpool=index_kpool,
            )
        if indexer_kwargs and int(indexer_kwargs.get("indexer_key_dim", 0) or 0) > 0:
            # Only layers with a "full" indexer own indexer pages; "shared" layers reuse the
            # previous full layer's selection. Linear-attention layers own no MLA view at all.
            indexer_kwargs.setdefault(
                "indexer_num_layers",
                (
                    int(indexer_num_layers_override)
                    if indexer_num_layers_override is not None
                    else _count_full_indexer_kv_layers(text_config, int(num_hidden_layers))
                ),
            )
        return MLARaggedPagesCacheConfig.create(
            mesh=text_config.mesh,
            runtime_sharding_resolver=text_config.runtime_sharding_resolver,
            kvdtype=dtype,
            num_hidden_layers=int(num_hidden_layers),
            num_kv_heads=int(mla_num_heads),
            max_model_length=max_length,
            kv_lora_rank=int(kv_lora_rank),
            qk_rope_head_dim=int(qk_rope_head_dim),
            hbm_utilization=hbm_utilization,
            page_size=page_size,
            max_cache_tokens=max_cache_tokens,
            num_draft_layers=int(self.num_draft_cache_layers()),
            reserved_bytes_per_device=reserved_bytes_per_device,
            **indexer_kwargs,
        )

    def create_ragged_page_cache_config(
        self,
        max_length: int,
        *,
        page_size: int = 128,
        hbm_utilization: float = 0.9,
        dtype: jnp.dtype | None = None,
        max_cache_tokens: int | None = None,
        reserved_bytes_per_device: int = 0,
    ):
        """Create the paged-cache config matching the active attention mechanism.

        Dispatches between the MLA and standard ragged-page builders based
        on the configured ``attn_mechanism``.

        Args:
            max_length: Maximum sequence length the cache must support.
            page_size: Number of tokens per cache page.
            hbm_utilization: Fraction of free HBM to allocate to the page pool.
            dtype: Cache dtype override. ``None`` defers to the model's
                ``kvdtype``.
            max_cache_tokens: Optional hard ceiling on the total number of
                tokens the KV-cache page pool may hold. When set, the page
                count is ``min(hbm_utilization-derived, cap)`` so a generous
                ``hbm_utilization`` cannot create (e.g.) a 1M-token cache.
                ``None`` (default) keeps the pure ``hbm_utilization`` sizing.

        Returns:
            RaggedPagesCacheConfig | MLARaggedPagesCacheConfig: A
            ready-to-use config matching the model's attention mechanism.
        """
        text_config = self.config.get_text_config()
        attn_mechanism = _normalize_attn_mechanism_value(getattr(text_config, "attn_mechanism", None))

        if attn_mechanism in ("multi_latent_ragged_page_attention_v1", "multi_latent_ragged_page_attention_v2"):
            return self._create_mla_ragged_page_cache_config(
                max_length=max_length,
                page_size=page_size,
                hbm_utilization=hbm_utilization,
                dtype=dtype,
                max_cache_tokens=max_cache_tokens,
                reserved_bytes_per_device=reserved_bytes_per_device,
            )

        return self._create_standard_ragged_page_cache_config(
            max_length=max_length,
            page_size=page_size,
            hbm_utilization=hbm_utilization,
            dtype=dtype,
            max_cache_tokens=max_cache_tokens,
            reserved_bytes_per_device=reserved_bytes_per_device,
        )

    def create_unified_attention_cache_config(
        self,
        max_length: int,
        *,
        page_size: int = 128,
        hbm_utilization: float = 0.9,
        dtype: jnp.dtype | None = None,
        layer_indices: tp.Iterable[int] | None = None,
        max_cache_tokens: int | None = None,
        num_hidden_layers_override: int | None = None,
        reserved_bytes_per_device: int = 0,
    ):
        """Create :class:`UnifiedAttentionCacheConfig` for serving-style unified attention.

        This cache layout matches ejkernel's Triton UnifiedAttention kernel:
        ``[num_blocks, block_size, num_kv_heads, head_dim]`` for both K and V.

        Routes through the mixed-geometry builder when the model has layers
        with differing KV widths so each layer still gets a config matching
        its real shape.

        Args:
            max_length: Maximum sequence length the cache must support.
            page_size: Number of tokens per cache page.
            hbm_utilization: Fraction of free HBM to allocate to the page
                pool.
            dtype: KV dtype override. ``None`` defers to the model's
                ``kvdtype``.
            layer_indices: Optional iterable of layer indices to consider.
                ``None`` means "all KV-bearing layers".
            max_cache_tokens: Optional hard ceiling on total KV-cache tokens;
                forwarded so the page count becomes ``min(hbm-derived, this)``.
                ``None`` = no cap.
            num_hidden_layers_override: Optional explicit cache-bearing layer count
                for the busiest physical pipeline stage.

        Returns:
            UnifiedAttentionCacheConfig: Either a representative config
            (mixed-geometry path) or one sized from the canonical KV
            geometry.
        """
        text_config = self.config.get_text_config()

        if dtype is None:
            dtype = getattr(text_config, "kvdtype", jnp.bfloat16)
            if isinstance(dtype, str):
                dtype = getattr(jnp, dtype, jnp.bfloat16)

        total_cache_layers = int(
            getattr(text_config, "num_cache_layers", None) or getattr(text_config, "num_hidden_layers", 1) or 1
        )
        if layer_indices is None:
            layer_indices = list(range(total_cache_layers))
        else:
            layer_indices = [int(idx) for idx in layer_indices]

        if _has_mixed_standard_ragged_geometry(text_config=text_config, layer_indices=layer_indices):
            representative_config, _ = _create_mixed_standard_unified_attention_cache_configs(
                text_config=text_config,
                max_length=max_length,
                page_size=page_size,
                hbm_utilization=hbm_utilization,
                dtype=dtype,
                layer_indices=layer_indices,
                stage_layer_groups=self._pp_stage_groups_for_cache_budget(
                    layer_indices,
                    total_layers=int(
                        getattr(text_config, "num_cache_layers", None)
                        or getattr(text_config, "num_hidden_layers", len(layer_indices))
                    ),
                ),
                max_cache_tokens=max_cache_tokens,
                reserved_bytes_per_device=reserved_bytes_per_device,
            )
            return representative_config

        num_kv_heads, head_dim = _resolve_standard_ragged_layer_geometry(text_config=text_config, layer_idx=None)
        return UnifiedAttentionCacheConfig.create(
            mesh=text_config.mesh,
            runtime_sharding_resolver=text_config.runtime_sharding_resolver,
            kvdtype=dtype,
            num_hidden_layers=max(
                1,
                int(num_hidden_layers_override)
                if num_hidden_layers_override is not None
                else self._pp_stage_cache_layer_count(
                    layer_indices,
                    total_layers=int(
                        getattr(text_config, "num_cache_layers", None)
                        or getattr(text_config, "num_hidden_layers", len(layer_indices))
                    ),
                ),
            ),
            num_kv_heads=num_kv_heads,
            max_model_length=max_length,
            head_dim=head_dim,
            hbm_utilization=hbm_utilization,
            page_size=page_size,
            max_cache_tokens=max_cache_tokens,
            reserved_bytes_per_device=reserved_bytes_per_device,
        )

    def init_operations_cache_config(
        self,
        batch_size: int,
        max_length: int,
        *,
        page_size: int = 128,
        hbm_utilization: float = 0.9,
        dtype: jnp.dtype | None = None,
        ragged_config=None,
        unified_config=None,
        pipeline_plan=None,
    ):
        """Initialize cache configurations for each layer based on operation types.

        This method creates a list of cache configurations, one per layer, based on
        the cache view type determined by `get_operations_cache_view()`. Each layer
        gets the appropriate config type for its operation (attention, recurrent, etc.).

        Args:
            batch_size: Batch size for inference.
            max_length: Maximum sequence length.
            page_size: Page size for RaggedPagesCache. Defaults to 128.
            hbm_utilization: HBM utilization for paged caches. Defaults to 0.9.
            dtype: Data type for cache tensors. If None, uses model's kvdtype.
            ragged_config: Optional pre-configured ragged config. Can be either
                RaggedPagesCacheConfig or MLARaggedPagesCacheConfig. If None
                and needed, one (or both, for mixed ragged models) will be created.
            unified_config: Optional pre-configured UnifiedAttentionCacheConfig.
                If None and needed, one will be created.
            pipeline_plan: Optional engine plan specifying physical layer ownership
                and the maximum cache-token budget. Its busiest stage determines
                the HBM charge instead of an inferred model-wide layer count.

        Returns:
            list: List of cache configurations, one per layer. Each element is either
                a single config or a tuple (transformer_config, recurrent_config)
                for parallel hybrid layers.

        Raises:
            TypeError: If provided config has wrong type.
            ValueError: If cache view class is unknown or missing for a layer.

        Example:
            >>> configs = model.init_operations_cache_config(
            ...     batch_size=8,
            ...     max_length=2048,
            ... )
            >>> # configs[0] might be TransformerCacheConfig
            >>> # configs[3] might be RecurrentCacheConfig
        """
        from easydel.caching import (
            KDACacheView,
            MLARaggedPagesCacheConfig,
            MLARaggedPagesCacheView,
            ParallelHybridCacheView,
            RaggedPagesCacheConfig,
            RecurrentCacheView,
            TransformerCacheView,
            UnifiedAttentionCacheConfig,
            UnifiedAttentionCacheView,
        )
        from easydel.layers.quantization import TurboQuantConfig

        text_config = self.config.get_text_config()
        cache_view_mapping = self.get_operations_cache_view()
        cache_view_mapping_by_slot = self.get_operations_cache_view_by_slot()

        # Resolve dtype
        if dtype is None:
            dtype = getattr(text_config, "kvdtype", jnp.bfloat16)
            if isinstance(dtype, str):
                dtype = getattr(jnp, dtype, jnp.bfloat16)

        num_hidden_layers = getattr(text_config, "num_cache_layers", None) or getattr(
            text_config, "num_hidden_layers", None
        )
        if num_hidden_layers is None:
            num_hidden_layers = (max(cache_view_mapping.keys(), default=-1) + 1) if cache_view_mapping else 0

        def _stage_groups(layer_indices):
            """Honor an explicit engine plan instead of inferring stage ownership."""
            if pipeline_plan is None or not pipeline_plan.is_enabled:
                return self._pp_stage_groups_for_cache_budget(layer_indices, total_layers=int(num_hidden_layers))
            groups = collections.defaultdict(list)
            for layer_idx in layer_indices:
                groups[int(pipeline_plan.layer_to_stage[int(layer_idx)])].append(int(layer_idx))
            return list(groups.values())

        def _stage_count(layer_indices):
            return max((len(group) for group in _stage_groups(layer_indices)), default=1)

        max_cache_tokens = getattr(pipeline_plan, "max_cache_tokens", None)

        def _resolve_parallel_hybrid_attention_view_class(layer_idx: int) -> type:
            """Identify the unique attention cache-view class for a hybrid layer.

            Args:
                layer_idx: Index of the parallel-hybrid layer in question.

            Returns:
                type: The single attention cache-view class declared by the
                layer's slots.

            Raises:
                ValueError: If the layer exposes zero or more than one
                    attention cache-view class.
            """
            slots = cache_view_mapping_by_slot.get(layer_idx, {})
            attention_view_classes = {
                cls
                for cls in slots.values()
                if cls in (TransformerCacheView, MLARaggedPagesCacheView, UnifiedAttentionCacheView)
                or _is_standard_ragged_view_class(cls)
            }
            if len(attention_view_classes) != 1:
                raise ValueError(
                    f"ParallelHybrid layer {layer_idx} must expose exactly one attention cache view class; "
                    f"got {attention_view_classes}."
                )
            return next(iter(attention_view_classes))

        needs_standard_ragged = False
        needs_mla_ragged = False
        needs_unified = any(view_class is UnifiedAttentionCacheView for view_class in cache_view_mapping.values())

        for layer_idx, view_class in cache_view_mapping.items():
            if view_class is MLARaggedPagesCacheView:
                needs_mla_ragged = True
            elif _is_standard_ragged_view_class(view_class):
                needs_standard_ragged = True
            elif view_class is ParallelHybridCacheView:
                attn_view_class = _resolve_parallel_hybrid_attention_view_class(layer_idx)
                if attn_view_class is MLARaggedPagesCacheView:
                    needs_mla_ragged = True
                elif _is_standard_ragged_view_class(attn_view_class):
                    needs_standard_ragged = True
                elif attn_view_class is UnifiedAttentionCacheView:
                    needs_unified = True

        num_standard_ragged_layers = 0
        num_mla_ragged_layers = 0
        standard_ragged_layer_indices: list[int] = []
        unified_layer_indices: list[int] = []
        for layer_idx, view_class in cache_view_mapping.items():
            if view_class is MLARaggedPagesCacheView:
                num_mla_ragged_layers += 1
            elif _is_standard_ragged_view_class(view_class):
                num_standard_ragged_layers += 1
                standard_ragged_layer_indices.append(int(layer_idx))
            elif view_class is UnifiedAttentionCacheView:
                unified_layer_indices.append(int(layer_idx))
            elif view_class is ParallelHybridCacheView:
                attn_view_class = _resolve_parallel_hybrid_attention_view_class(layer_idx)
                if attn_view_class is MLARaggedPagesCacheView:
                    num_mla_ragged_layers += 1
                elif _is_standard_ragged_view_class(attn_view_class):
                    num_standard_ragged_layers += 1
                    standard_ragged_layer_indices.append(int(layer_idx))
                elif attn_view_class is UnifiedAttentionCacheView:
                    unified_layer_indices.append(int(layer_idx))

        shared_ragged_config: RaggedPagesCacheConfig | None = None
        shared_mla_ragged_config: MLARaggedPagesCacheConfig | None = None
        shared_unified_config: UnifiedAttentionCacheConfig | None = None
        per_layer_standard_ragged_configs: dict[int, RaggedPagesCacheConfig] = {}
        per_layer_unified_configs: dict[int, UnifiedAttentionCacheConfig] = {}
        user_provided_standard_ragged_config = False
        user_provided_unified_config = False
        use_pipeline_plan = pipeline_plan is not None and pipeline_plan.is_enabled
        has_mixed_standard_ragged = needs_standard_ragged and _has_mixed_standard_ragged_geometry(
            text_config=text_config, layer_indices=standard_ragged_layer_indices
        )
        has_mixed_standard_unified = needs_unified and _has_mixed_standard_ragged_geometry(
            text_config=text_config, layer_indices=unified_layer_indices
        )

        if ragged_config is not None:
            # MLARaggedPagesCacheConfig subclasses RaggedPagesCacheConfig, so we must
            # test it first to avoid downgrading an MLA config to "standard ragged".
            if isinstance(ragged_config, MLARaggedPagesCacheConfig):
                shared_mla_ragged_config = ragged_config
                needs_mla_ragged = True
            elif isinstance(ragged_config, RaggedPagesCacheConfig):
                shared_ragged_config = ragged_config
                needs_standard_ragged = True
                user_provided_standard_ragged_config = True
            else:
                raise TypeError(
                    "`ragged_config` must be a RaggedPagesCacheConfig or MLARaggedPagesCacheConfig, "
                    f"got {type(ragged_config)}"
                )

        kv_quant_cfg = getattr(text_config, "kv_cache_quantization_config", None)
        _is_turboquant = isinstance(kv_quant_cfg, TurboQuantConfig)
        reserved_non_paged_bytes = (
            self.estimate_non_paged_cache_bytes_per_device(
                batch_size=batch_size,
                dtype=dtype,
                serving=needs_standard_ragged or needs_mla_ragged or needs_unified,
            )
            if (needs_standard_ragged or needs_mla_ragged or needs_unified)
            else 0
        )

        if needs_standard_ragged and _is_turboquant:
            from easydel.caching.turboquant_ragged_page import TurboQuantRaggedPagesCacheConfig

            if has_mixed_standard_ragged:
                shared_ragged_config, per_layer_standard_ragged_configs = (
                    _create_mixed_turboquant_ragged_page_cache_configs(
                        text_config=text_config,
                        max_length=int(getattr(shared_ragged_config, "max_model_length", max_length)),
                        page_size=int(getattr(shared_ragged_config, "page_size", page_size)),
                        hbm_utilization=float(getattr(shared_ragged_config, "hbm_utilization", hbm_utilization)),
                        turboquant_config=getattr(shared_ragged_config, "turboquant_config", kv_quant_cfg),
                        layer_indices=standard_ragged_layer_indices,
                        stage_layer_groups=_stage_groups(standard_ragged_layer_indices),
                        max_cache_tokens=max_cache_tokens,
                        num_pages_override=(
                            getattr(shared_ragged_config, "num_pages", None)
                            if user_provided_standard_ragged_config
                            else None
                        ),
                        reserved_bytes_per_device=reserved_non_paged_bytes,
                    )
                )
            elif shared_ragged_config is None:
                shared_ragged_config = TurboQuantRaggedPagesCacheConfig.create(
                    mesh=text_config.mesh,
                    runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                    turboquant_config=kv_quant_cfg,
                    num_hidden_layers=max(
                        1,
                        _stage_count(standard_ragged_layer_indices),
                    ),
                    num_kv_heads=text_config.num_key_value_heads,
                    max_model_length=max_length,
                    kv_head_dim_size=text_config.head_dim,
                    hbm_utilization=hbm_utilization,
                    page_size=page_size,
                    reserved_bytes_per_device=reserved_non_paged_bytes,
                )
        elif needs_standard_ragged and shared_ragged_config is None and not has_mixed_standard_ragged:
            shared_ragged_config = self._create_standard_ragged_page_cache_config(
                max_length=max_length,
                page_size=page_size,
                hbm_utilization=hbm_utilization,
                dtype=dtype,
                num_hidden_layers_override=max(
                    1,
                    _stage_count(standard_ragged_layer_indices),
                ),
                max_cache_tokens=max_cache_tokens,
                reserved_bytes_per_device=reserved_non_paged_bytes,
            )
        if needs_standard_ragged and has_mixed_standard_ragged and not _is_turboquant:
            cached_per_layer_configs = _get_cached_mixed_standard_ragged_configs(
                shared_ragged_config,
                layer_indices=standard_ragged_layer_indices,
            )
            if use_pipeline_plan:
                cached_per_layer_configs = None
            if cached_per_layer_configs is not None:
                per_layer_standard_ragged_configs = cached_per_layer_configs
            else:
                shared_ragged_config, per_layer_standard_ragged_configs = (
                    _create_mixed_standard_ragged_page_cache_configs(
                        text_config=text_config,
                        max_length=max_length,
                        page_size=int(getattr(shared_ragged_config, "page_size", page_size)),
                        hbm_utilization=float(getattr(shared_ragged_config, "hbm_utilization", hbm_utilization)),
                        dtype=getattr(shared_ragged_config, "kvdtype", dtype),
                        version=getattr(
                            shared_ragged_config,
                            "version",
                            (
                                "v2"
                                if _normalize_attn_mechanism_value(getattr(text_config, "attn_mechanism", None))
                                == "ragged_page_attention_v2"
                                else "v3"
                            ),
                        ),
                        layer_indices=standard_ragged_layer_indices,
                        num_pages_override=(
                            getattr(shared_ragged_config, "num_pages", None)
                            if user_provided_standard_ragged_config
                            else None
                        ),
                        stage_layer_groups=_stage_groups(standard_ragged_layer_indices),
                        max_cache_tokens=max_cache_tokens,
                        reserved_bytes_per_device=reserved_non_paged_bytes,
                    )
                )
        if needs_mla_ragged and shared_mla_ragged_config is None:
            mla_indices = [
                int(idx)
                for idx, view in cache_view_mapping.items()
                if view is MLARaggedPagesCacheView
                or (
                    view is ParallelHybridCacheView
                    and _resolve_parallel_hybrid_attention_view_class(idx) is MLARaggedPagesCacheView
                )
            ]
            # Size each actual stage footprint (latent pages plus its full indexer
            # owners), then use the smallest safe pool across all stages. A model-wide
            # shared-indexer subtraction is not valid for a stage-local layer count.
            stage_configs = [
                self._create_mla_ragged_page_cache_config(
                    max_length=max_length,
                    page_size=page_size,
                    hbm_utilization=hbm_utilization,
                    dtype=dtype,
                    num_hidden_layers_override=max(1, len(group)),
                    indexer_num_layers_override=sum(not _is_shared_indexer_layer(text_config, idx) for idx in group),
                    max_cache_tokens=max_cache_tokens,
                    reserved_bytes_per_device=reserved_non_paged_bytes,
                )
                for group in (_stage_groups(mla_indices) or [[]])
            ]
            shared_mla_ragged_config = min(stage_configs, key=lambda config: config.num_pages)

        if needs_unified:
            if unified_config is not None and not isinstance(unified_config, UnifiedAttentionCacheConfig):
                raise TypeError(f"`unified_config` must be a UnifiedAttentionCacheConfig, got {type(unified_config)}")
            if unified_config is not None:
                shared_unified_config = unified_config
                user_provided_unified_config = True
            if has_mixed_standard_unified:
                shared_unified_config, per_layer_unified_configs = (
                    _create_mixed_standard_unified_attention_cache_configs(
                        text_config=text_config,
                        max_length=int(getattr(shared_unified_config, "max_model_length", max_length)),
                        page_size=int(getattr(shared_unified_config, "page_size", page_size)),
                        hbm_utilization=float(getattr(shared_unified_config, "hbm_utilization", hbm_utilization)),
                        dtype=getattr(shared_unified_config, "kvdtype", dtype),
                        layer_indices=unified_layer_indices,
                        num_pages_override=(
                            getattr(shared_unified_config, "num_pages", None) if user_provided_unified_config else None
                        ),
                        stage_layer_groups=_stage_groups(unified_layer_indices),
                        max_cache_tokens=max_cache_tokens,
                        reserved_bytes_per_device=reserved_non_paged_bytes,
                    )
                )
            elif shared_unified_config is None:
                shared_unified_config = self.create_unified_attention_cache_config(
                    max_length=max_length,
                    page_size=page_size,
                    hbm_utilization=hbm_utilization,
                    dtype=dtype,
                    layer_indices=unified_layer_indices,
                    num_hidden_layers_override=_stage_count(unified_layer_indices),
                    max_cache_tokens=max_cache_tokens,
                    reserved_bytes_per_device=reserved_non_paged_bytes,
                )

        def _cap_config(config):
            # Supplied configs and retained mixed pools obey the same final
            # ceiling as newly budgeted pools. Never mutate caller-owned configs.
            if config is None or max_cache_tokens is None:
                return config
            pages = cap_paged_cache_pages(
                config.num_pages,
                page_size=config.page_size,
                data_parallel_size=config.data_parallel_size,
                max_cache_tokens=max_cache_tokens,
            )
            return config if pages == config.num_pages else config.replace(num_pages=pages)

        shared_ragged_config = _cap_config(shared_ragged_config)
        shared_mla_ragged_config = _cap_config(shared_mla_ragged_config)
        shared_unified_config = _cap_config(shared_unified_config)
        per_layer_standard_ragged_configs = {
            idx: _cap_config(config) for idx, config in per_layer_standard_ragged_configs.items()
        }
        per_layer_unified_configs = {idx: _cap_config(config) for idx, config in per_layer_unified_configs.items()}
        with self.mesh:
            views_config = [None] * num_hidden_layers

            for idx in range(num_hidden_layers):
                view_class = cache_view_mapping.get(idx)
                if view_class is None:
                    # Stateless layers (e.g., MLP/MoE-only blocks in Nemotron-H) own no cache view.
                    views_config[idx] = None
                    continue

                if view_class is ParallelHybridCacheView:
                    attn_view_class = _resolve_parallel_hybrid_attention_view_class(idx)
                    if attn_view_class is MLARaggedPagesCacheView:
                        t_config = shared_mla_ragged_config
                    elif _is_standard_ragged_view_class(attn_view_class):
                        t_config = per_layer_standard_ragged_configs.get(idx, shared_ragged_config)
                    elif attn_view_class is UnifiedAttentionCacheView:
                        t_config = per_layer_unified_configs.get(idx, shared_unified_config)
                    else:
                        t_config = self.create_transformer_cache_config(
                            batch_size=batch_size,
                            max_length=max_length,
                            layer_idx=idx,
                        )
                    if t_config is None:
                        raise ValueError(
                            f"Failed to resolve attention cache config for ParallelHybrid layer {idx} "
                            f"(attention view class: {attn_view_class})."
                        )
                    r_config = self._call_create_recurrent_cache_config(batch_size=batch_size, layer_idx=idx)
                    views_config[idx] = (t_config, r_config)
                elif view_class is TransformerCacheView:
                    config = self.create_transformer_cache_config(
                        batch_size=batch_size,
                        max_length=max_length,
                        layer_idx=idx,
                    )
                    views_config[idx] = config
                elif isinstance(view_class, type) and issubclass(view_class, RecurrentCacheView):
                    config = self._call_create_recurrent_cache_config(batch_size=batch_size, layer_idx=idx)
                    views_config[idx] = config
                elif view_class is KDACacheView:
                    # eSurge passes its paged-cache config; ``init_cache`` passes none, so its KDA heads never split.
                    config = self.create_kda_cache_config(
                        batch_size=batch_size,
                        serving=ragged_config is not None or unified_config is not None,
                    )
                    views_config[idx] = config
                elif view_class is MLARaggedPagesCacheView:
                    if shared_mla_ragged_config is None:
                        raise ValueError(f"Missing MLARaggedPagesCacheConfig for layer {idx}.")
                    views_config[idx] = shared_mla_ragged_config
                elif _is_standard_ragged_view_class(view_class):
                    config = per_layer_standard_ragged_configs.get(idx, shared_ragged_config)
                    if config is None:
                        raise ValueError(f"Missing RaggedPagesCacheConfig for layer {idx}.")
                    views_config[idx] = config
                elif view_class is UnifiedAttentionCacheView:
                    views_config[idx] = per_layer_unified_configs.get(idx, shared_unified_config)
                else:
                    raise ValueError(f"Unknown cache view class: {view_class}")
        return views_config

    def init_operations_cache(
        self,
        batch_size: int,
        max_length: int,
        *,
        # RaggedPagesCache args (for ragged page attention)
        page_size: int = 128,
        hbm_utilization: float = 0.9,
        dtype: jnp.dtype | None = None,
        quantizer=None,
        masking_details=None,
        starts: jnp.array | None = None,
        ragged_config=None,
        unified_config=None,
        pipeline_plan=None,
    ):
        """Initialize cache using HybridCache as the universal per-layer container.

        This method uses HybridCache to hold per-layer cache views, where each
        layer gets the appropriate view type based on its operation:
        - Attention operations -> TransformerCacheView
        - GatedDeltaRule operations -> RecurrentCacheView
        - KDA operations -> KDACacheView
        - RaggedPageAttention operations -> RaggedPagesCacheView
        - UnifiedAttention operations -> UnifiedAttentionCacheView

        Args:
            batch_size (int): Batch size for inference.
            max_length (int): Maximum sequence length.
            page_size (int): Page size for RaggedPagesCache. Defaults to 128.
            hbm_utilization (float): HBM utilization for RaggedPagesCache. Defaults to 0.9.
            dtype (jnp.dtype | None): Data type for cache tensors. Defaults to model's kvdtype.
            quantizer: Optional quantizer for KV cache compression.
            masking_details: Optional masking details for attention operations.
            starts (jnp.array | None): Optional starting positions for sequences.
                Used to initialize cache state for pre-filled prompts. Defaults to None.

        Returns:
            HybridCache: Cache with per-layer views appropriate for each operation.

        Example:
            >>> # Standard usage - automatically creates appropriate views per layer
            >>> cache = model.init_operations_cache(batch_size=1, max_length=2048)
            >>> # cache.views[0] might be RecurrentCacheView (for linear attention layer)
            >>> # cache.views[3] might be TransformerCacheView (for full attention layer)
        """
        from easydel.caching import (
            HybridCache,
            KDACacheView,
            MLARaggedPagesCacheView,
            ParallelHybridCacheView,
            RaggedPagesCacheView,
            RecurrentCacheView,
            TransformerCacheView,
            UnifiedAttentionCacheView,
        )

        views_config = self.init_operations_cache_config(
            batch_size=batch_size,
            max_length=max_length,
            page_size=page_size,
            hbm_utilization=hbm_utilization,
            dtype=dtype,
            ragged_config=ragged_config,
            unified_config=unified_config,
            pipeline_plan=pipeline_plan,
        )
        text_config = self.config.get_text_config()
        cache_view_mapping = self.get_operations_cache_view()
        cache_slot_mapping = self.get_operations_cache_view_by_slot()
        if masking_details is None:
            masking_details = getattr(text_config, "get_mask_details", lambda: None)()

        def _resolve_masking_details(layer_index: int):
            """Return the masking details for a specific layer.

            Args:
                layer_index: Layer index to resolve.

            Returns:
                Any: A per-layer entry when ``masking_details`` is a dict,
                otherwise the shared masking-details object.
            """
            if isinstance(masking_details, dict):
                if layer_index in masking_details:
                    return masking_details.get(layer_index)
                if getattr(text_config, "is_looped", False):
                    schedule = text_config.loop_layer_schedule
                    if 0 <= int(layer_index) < len(schedule):
                        return masking_details.get(schedule[int(layer_index)][0])
                return None
            return masking_details

        if dtype is None:
            dtype = getattr(text_config, "kvdtype", jnp.bfloat16)
            if isinstance(dtype, str):
                dtype = getattr(jnp, dtype, jnp.bfloat16)

        recurrent_cache_dtype = _resolve_recurrent_cache_dtype(text_config, dtype)

        with self.mesh:
            num_hidden_layers = getattr(text_config, "num_cache_layers", None) or getattr(
                text_config, "num_hidden_layers", None
            )
            if num_hidden_layers is None:
                num_hidden_layers = (max(cache_view_mapping.keys(), default=-1) + 1) if cache_view_mapping else 0

            # KV-shared layers alias their donor's cache view — skip allocation.
            kv_shared = text_config.get_kv_shared_layer_mapping()

            views = [None] * num_hidden_layers

            # Pre-scan for TurboQuant layers and batch-allocate them
            # (5 allocations total vs 5 * num_layers).
            _tq_batch_views: dict[int, "TurboQuantRaggedPagesCacheView"] = {}
            try:
                from easydel.caching.turboquant_ragged_page import TurboQuantRaggedPagesCacheConfig as _TQCfg
                from easydel.caching.turboquant_ragged_page import TurboQuantRaggedPagesCacheView as _TQView

                def _tq_signature(_cfg: "_TQCfg") -> tuple[tp.Any, ...]:
                    """Return a hashable identity tuple for dedup of TQ configs.

                    Configs that share the same signature can reuse the same
                    batch-allocated cache views, avoiding redundant allocations.

                    Args:
                        _cfg: A ``TurboQuantRaggedPagesCacheConfig`` instance.

                    Returns:
                        Tuple of key fields that uniquely identify the cache
                        geometry and quantisation parameters.
                    """
                    _tq_cfg = _cfg.turboquant_config
                    return (
                        type(_cfg),
                        int(_cfg.num_pages),
                        int(_cfg.page_size),
                        int(_cfg.num_kv_heads),
                        int(_cfg.k_headdim),
                        int(_cfg.v_headdim),
                        int(_cfg.data_parallel_size),
                        int(_cfg.max_model_length),
                        int(getattr(_tq_cfg, "bits", 0)),
                        getattr(_tq_cfg, "qjl_dim", None),
                        int(getattr(_tq_cfg, "seed", 0)),
                    )

                _tq_groups: dict[tuple[tp.Any, ...], list[tuple[int, "_TQCfg"]]] = {}
                for _i, _cfg in zip(range(num_hidden_layers), views_config, strict=False):
                    _vc = cache_view_mapping.get(_i)
                    if _vc in (RaggedPagesCacheView, MLARaggedPagesCacheView) and isinstance(_cfg, _TQCfg):
                        _tq_groups.setdefault(_tq_signature(_cfg), []).append((_i, _cfg))

                for _group in _tq_groups.values():
                    if (
                        (pipeline_plan is not None and pipeline_plan.is_enabled)
                        or self._pipeline_stage_count() > 1
                        or len(_group) <= 1
                    ):
                        continue
                    _layer_indices = [_li for _li, _ in _group]
                    _batch_views = _TQView.init_all_layers(
                        config=_group[0][1],
                        num_layers=len(_group),
                        mesh=text_config.mesh,
                        runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                        layer_indices=_layer_indices,
                    )
                    for (_li, _), _bv in zip(_group, _batch_views, strict=False):
                        _tq_batch_views[_li] = _bv
            except ImportError:
                pass

            # Allocate fixed-size recurrent/KDA state views before large paged KV
            # pools so hybrid models never fragment HBM or OOM on recurrent states.
            def _is_fixed_recurrent_layer(layer_idx: int) -> bool:
                vc = cache_view_mapping.get(layer_idx)
                return vc is KDACacheView or (isinstance(vc, type) and issubclass(vc, RecurrentCacheView))

            allocation_order = [i for i in range(num_hidden_layers) if _is_fixed_recurrent_layer(i)] + [
                i for i in range(num_hidden_layers) if not _is_fixed_recurrent_layer(i)
            ]
            for idx in allocation_order:
                config_classes = views_config[idx]
                # KV-shared layers are aliased to their donor after allocation.
                if int(idx) in kv_shared:
                    continue

                # Use batch-allocated TurboQuant view if available
                if idx in _tq_batch_views:
                    views[idx] = _tq_batch_views[idx]
                    continue

                view_class = cache_view_mapping.get(idx)
                if view_class is None:
                    # Stateless layers (e.g., MLP/MoE-only blocks in Nemotron-H) keep a ``None`` slot.
                    views[idx] = None
                    continue
                assert config_classes is not None, f"Missing config for layer {idx}"

                if pipeline_plan is not None and pipeline_plan.is_enabled:
                    stage = int(pipeline_plan.layer_to_stage[idx])
                    cache_mesh = pipeline_plan.stage_meshes[stage]
                    stage_context = spx.assign_stage(total=int(pipeline_plan.mpmd_dim), current=stage)
                else:
                    cache_mesh = text_config.mesh
                    stage_context = self._layer_stage_context(idx, total_layers=num_hidden_layers)
                with stage_context:
                    if view_class is ParallelHybridCacheView:
                        # Parallel hybrid layer: needs BOTH KV-cache and recurrent/SSM state.
                        # The attention config can be ragged, unified, or standard transformer.
                        t_config = config_classes[0]

                        from easydel.caching import (
                            MLARaggedPagesCacheConfig,
                            RaggedPagesCacheConfig,
                            UnifiedAttentionCacheConfig,
                        )

                        if isinstance(t_config, MLARaggedPagesCacheConfig):
                            attn_view = MLARaggedPagesCacheView.init(
                                config=t_config,
                                layer_index=idx,
                                mesh=cache_mesh,
                                runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                                quantizer=quantizer,
                                with_indexer_pages=not _is_shared_indexer_layer(text_config, idx),
                            )
                        elif isinstance(t_config, RaggedPagesCacheConfig):
                            attention_view_class = next(
                                (
                                    cls
                                    for cls in cache_slot_mapping.get(idx, {}).values()
                                    if _is_standard_ragged_view_class(cls)
                                ),
                                RaggedPagesCacheView,
                            )
                            attn_view = attention_view_class.init(
                                config=t_config,
                                layer_index=idx,
                                mesh=cache_mesh,
                                runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                                quantizer=quantizer,
                            )
                        elif isinstance(t_config, UnifiedAttentionCacheConfig):
                            attn_view = UnifiedAttentionCacheView.init(
                                config=t_config,
                                layer_index=idx,
                                mesh=cache_mesh,
                                runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                                quantizer=quantizer,
                            )
                        else:
                            attn_view = TransformerCacheView.init(
                                config=t_config,
                                layer_index=idx,
                                mesh=cache_mesh,
                                dtype=dtype,
                                runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                                quantizer=quantizer,
                                masking_details=_resolve_masking_details(idx),
                                starts=starts,
                            )

                        recurrent_view = RecurrentCacheView.init(
                            config=config_classes[1],
                            layer_index=idx,
                            dtype=recurrent_cache_dtype,
                        )

                        view = ParallelHybridCacheView(
                            transformer=attn_view,
                            recurrent=recurrent_view,
                            layer_index=idx,
                        )
                    elif view_class is TransformerCacheView:
                        view = view_class.init(
                            config=config_classes,
                            layer_index=idx,
                            mesh=cache_mesh,
                            dtype=dtype,
                            runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                            quantizer=quantizer,
                            masking_details=_resolve_masking_details(idx),
                            starts=starts,
                        )
                    elif isinstance(view_class, type) and issubclass(view_class, RecurrentCacheView):
                        view = view_class.init(
                            config=config_classes,
                            layer_index=idx,
                            dtype=recurrent_cache_dtype,
                        )
                    elif view_class is KDACacheView:
                        view = view_class.init(
                            config=config_classes,
                            layer_index=idx,
                            dtype=recurrent_cache_dtype,
                        )
                    elif isinstance(view_class, type) and issubclass(
                        view_class, (RaggedPagesCacheView, MLARaggedPagesCacheView)
                    ):
                        from easydel.caching.turboquant_ragged_page import (
                            TurboQuantRaggedPagesCacheConfig,
                            TurboQuantRaggedPagesCacheView,
                        )

                        if isinstance(config_classes, TurboQuantRaggedPagesCacheConfig):
                            view = TurboQuantRaggedPagesCacheView.init(
                                config=config_classes,
                                layer_index=idx,
                                mesh=cache_mesh,
                                runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                            )
                        elif view_class is MLARaggedPagesCacheView:
                            view = view_class.init(
                                config=config_classes,
                                layer_index=idx,
                                mesh=cache_mesh,
                                runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                                quantizer=quantizer,
                                with_indexer_pages=not _is_shared_indexer_layer(text_config, idx),
                            )
                        else:
                            view = view_class.init(
                                config=config_classes,
                                layer_index=idx,
                                mesh=cache_mesh,
                                runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                                quantizer=quantizer,
                            )
                    elif view_class is UnifiedAttentionCacheView:
                        view = view_class.init(
                            config=config_classes,
                            layer_index=idx,
                            mesh=cache_mesh,
                            runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                            quantizer=quantizer,
                        )
                    else:
                        raise ValueError(f"Unknown cache view class: {view_class}")

                views[idx] = view

            # KV sharing: shared layers do NOT get their own cache views. They
            # are left as None and the model loop passes the donor's cache view
            # at runtime. This avoids duplicate JAX buffer donation errors.

            # Draft layers writing into the paged MLA pool get their views after the decoder layers, from the pool's
            # config (which budgets them), so no forward has to add a view inside a compiled step.
            num_draft = int(self.num_draft_cache_layers())
            base_mla = next((v for v in reversed(views) if isinstance(v, MLARaggedPagesCacheView)), None)
            if num_draft > 0 and base_mla is not None:
                last = num_hidden_layers - 1
                if pipeline_plan is not None and pipeline_plan.is_enabled:
                    stage = int(pipeline_plan.layer_to_stage[last])
                    draft_mesh = pipeline_plan.stage_meshes[stage]
                    draft_context = spx.assign_stage(total=int(pipeline_plan.mpmd_dim), current=stage)
                else:
                    draft_mesh = text_config.mesh
                    draft_context = self._layer_stage_context(last, total_layers=num_hidden_layers)
                with draft_context:
                    for i in range(num_draft):
                        views.append(
                            MLARaggedPagesCacheView.init(
                                config=base_mla.metadata,
                                layer_index=num_hidden_layers + i,
                                mesh=draft_mesh,
                                runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                                quantizer=quantizer,
                            )
                        )

            return HybridCache(views=views)

    @cached_property
    def _quant_class(self):
        """
        Cached property to access the EasyQuantizer class type.

        Used internally to easily reference the quantization class without repeated imports.

        Returns:
            type: The EasyQuantizer class.
        """
        from easydel.layers.quantization._quants import EasyQuantizer

        return EasyQuantizer

    @staticmethod
    def compute_prefill_length(array, padding_id) -> Array:
        """
        Calculates the number of padding tokens at the beginning of each sequence.

        This is useful for determining the actual starting position in a KV cache when
        dealing with left-padded inputs.

        Args:
            array (Array): The input token ID array, typically shape (batch_size, sequence_length).
            padding_id (int): The token ID used for padding.

        Returns:
            Array: An array of shape (batch_size,) containing the number of leading
                padding tokens for each sequence in the batch.
        """
        valid = array != padding_id
        return jnp.sum(jnp.cumsum(valid, axis=-1) == 0, axis=-1)

    @staticmethod
    def compute_prefill_length_from_mask(mask) -> Array:
        """Calculate the number of leading padding tokens from an attention mask.

        This is similar to `compute_prefill_length` but works directly with an
        attention mask where 1 indicates valid tokens and 0 indicates padding.

        Args:
            mask: Attention mask array of shape (batch_size, sequence_length).
                Values should be 0 for padding, 1 (or True) for valid tokens.

        Returns:
            Array: Shape (batch_size,) containing the count of leading padding
                tokens for each sequence.

        Example:
            >>> mask = jnp.array([[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]])
            >>> prefill_len = EasyGenerationMixin.compute_prefill_length_from_mask(mask)
            >>> # prefill_len = [2, 1]
        """
        mask = mask.astype(jnp.bool_)
        return jnp.sum(jnp.cumsum(mask, axis=-1) == 0, axis=-1)

    def prepare_inputs_for_generation(
        self,
        input_ids,
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        shardings: dict | None = None,
        attention_mask: jax.Array | None = None,
        token_type_ids: jax.Array | None = None,
        mask_info: MaskInfo | None = None,  # NEW
    ) -> dict[str, tp.Any]:
        """
        Sets up the initial inputs required for starting autoregressive generation.

        This function initializes the Key-Value cache (`past_key_values`) using `init_cache`,
        calculates the initial `position_ids` based on the input `attention_mask` (or assumes
        a contiguous range if no mask is provided), and prepares an extended `attention_mask`
        suitable for caching. It ensures inputs are placed on the correct devices/shards.

        Args:
            input_ids (Array): The initial sequence of token IDs. Shape (batch_size, seq_length).
            max_length (int): The maximum sequence length that the KV cache should support.
            pad_token_id (int): The ID used for padding tokens. Used to calculate `starts` if not provided.
            starts (int | None): Optional pre-calculated starting positions (number of leading pads).
                If None, calculated using `compute_prefill_length`. Defaults to None.
            shardings (dict | None): Optional sharding configuration passed to `init_cache`.
                Defaults to None.
            attention_mask (Array | None): An optional mask indicating which tokens
                should be attended to. Shape (batch_size, seq_length). Defaults to None.
            token_type_ids (Array | None): Optional segment IDs for models that use them.
                Defaults to None.
            mask_info (MaskInfo | None): Optional pre-computed MaskInfo object for attention.
                If provided, used directly instead of computing from attention_mask.
                Defaults to None.

        Returns:
            dict: A dictionary containing the prepared inputs, typically including:
                - "past_key_values": The initialized KV cache.
                - "mask_info": The MaskInfo object for attention masking.
                - "position_ids": The calculated initial position IDs.
                - "token_type_ids": (Optional) Prepared token type IDs.
                This dictionary is then passed through `prepare_inputs_for_call`.
        """
        batch_size, seq_length = input_ids.shape
        if starts is None:
            if attention_mask is not None:
                starts = self.compute_prefill_length_from_mask(attention_mask.astype(jnp.bool_))
            else:
                starts = self.compute_prefill_length(input_ids, pad_token_id)

        past_key_values = self.init_cache(
            batch_size=batch_size,
            max_length=max_length,
            starts=starts,
            shardings=shardings,
            pad_token_id=pad_token_id,
        )

        if mask_info is None:
            if attention_mask is None:
                if hasattr(self, "generation_config") and self.generation_config.pad_token_id is not None:
                    pad_id = self.generation_config.pad_token_id
                else:
                    pad_id = pad_token_id
                valid = input_ids != pad_id
                seg = jnp.where(valid, jnp.int32(0), jnp.int32(-1))
                mask_info = MaskInfo.from_segments(seg)
            else:
                mask_info = MaskInfo.from_attention_mask(attention_mask)

        mask_info = self._pad_maskinfo_to_maxlen(mask_info, max_length=max_length, make_causal=True)

        if attention_mask is not None:
            am = attention_mask.astype(jnp.bool_)
            position_ids = jnp.where(am, am.astype(jnp.int32).cumsum(axis=-1) - 1, 0)
        else:
            position_ids = jnp.broadcast_to(jnp.arange(seq_length, dtype=jnp.int32)[None, :], (batch_size, seq_length))

        calldict = dict(past_key_values=past_key_values, mask_info=mask_info, position_ids=position_ids)

        if token_type_ids is not None:
            calldict["token_type_ids"] = token_type_ids

        return self.prepare_inputs_for_call(**calldict)

    def _pad_maskinfo_to_maxlen(
        self,
        mask_info: MaskInfo,
        max_length: int,
        make_causal: bool,
    ) -> MaskInfo:
        """Resize generation masks while preserving prompt visibility and metadata.

        Retained prompt edges and positions are preserved. New tokens continue
        the final prompt segment and position range; their attention edges obey
        segment membership and, when requested, causality.

        Args:
            mask_info: The MaskInfo object to pad/truncate.
            max_length: The target length for segment IDs.
            make_causal: Whether to apply causal masking after padding.

        Returns:
            MaskInfo: A new MaskInfo with padded/truncated segment IDs and
                optionally applied causal mask.
        """
        if mask_info.q_segment_ids is None or mask_info.kv_segment_ids is None:
            mask_info = mask_info.materialize_segment_ids()

        def _resize_ids(ids):
            ids = jnp.asarray(ids, jnp.int32)
            length = ids.shape[-1]
            if length >= max_length:
                return ids[..., :max_length]
            # Generated tokens continue the final prompt segment, not a new
            # segment zero (packed prompts may use any non-negative labels).
            tail = ids[..., -1:] if length else jnp.zeros((*ids.shape[:-1], 1), dtype=ids.dtype)
            padding = jnp.broadcast_to(tail, (*ids.shape[:-1], max_length - length))
            return jnp.concatenate([ids, padding], axis=-1)

        def _resize_positions(positions):
            if positions is None:
                return None
            length = positions.shape[-1]
            if length >= max_length:
                return positions[..., :max_length]
            steps = jnp.arange(1, max_length - length + 1, dtype=positions.dtype)
            tail = positions[..., -1:] if length else jnp.full((*positions.shape[:-1], 1), -1, positions.dtype)
            return jnp.concatenate([positions, tail + steps], axis=-1)

        q_ids = _resize_ids(mask_info.q_segment_ids)
        kv_ids = _resize_ids(mask_info.kv_segment_ids)
        base = mask_info.replace(
            q_segment_ids=q_ids,
            kv_segment_ids=kv_ids,
            q_positions=_resize_positions(mask_info.q_positions),
            kv_positions=_resize_positions(mask_info.kv_positions),
        )
        explicit_mask = mask_info._attention_mask
        if explicit_mask is not None:
            explicit_mask = explicit_mask[..., :max_length, :max_length]
            # Keep the original prompt block verbatim; segment IDs derived from
            # pairwise masks cannot reconstruct its arbitrary blocked edges.
            prompt_q, prompt_k = explicit_mask.shape[-2:]
            padding = [(0, 0)] * explicit_mask.ndim
            padding[-2] = (0, max_length - prompt_q)
            padding[-1] = (0, max_length - prompt_k)
            explicit_mask = jnp.pad(explicit_mask, padding, constant_values=True)
            segments = MaskInfo.from_segments(q_ids, kv_ids).get_or_compute_attention_mask()
            in_prompt = (jnp.arange(max_length)[:, None] < prompt_q) & (jnp.arange(max_length)[None, :] < prompt_k)
            base = base.replace(attention_mask=jnp.where(in_prompt, explicit_mask, segments))
        if make_causal:
            base = base.apply_causal(offset=0)
        return base

    def update_inputs_for_generation(
        self,
        model_outputs,
        model_kwargs,
    ) -> dict[str, tp.Any]:
        """
        Updates the keyword arguments for the next generation step.

        Specifically, it takes the `past_key_values` from the `model_outputs` of the
        current step and updates the `model_kwargs` with them. It also increments the
        `position_ids` by one for the next token prediction.

        Args:
            model_outputs: The output object from the model's forward pass in the previous step
                (should contain a `past_key_values` attribute).
            model_kwargs (dict): The dictionary of keyword arguments used for the model call.
                This dictionary will be modified in-place or a new one returned.

        Returns:
            dict: The updated `model_kwargs` dictionary ready for the next generation step.
        """
        model_kwargs["past_key_values"] = model_outputs.past_key_values
        position_ids = model_kwargs["position_ids"]
        if getattr(position_ids, "ndim", 0) == 3:
            model_kwargs["position_ids"] = position_ids[:, :, -1:] + 1
        else:
            model_kwargs["position_ids"] = position_ids[:, -1:] + 1
        model_kwargs.pop("inputs_embeds", None)
        model_kwargs.pop("deepstack_visual_embeds", None)
        model_kwargs.pop("visual_pos_masks", None)
        return model_kwargs

    @staticmethod
    def _extract_generation_cache_indexes(past_key_values) -> jnp.ndarray | None:
        """Return the current KV length vector from the first index-bearing cache view.

        Generation stores cache state inside different containers depending on the
        model and attention implementation. For one-token decode steps we only need
        a single per-batch index vector, and all transformer-like layers should
        advance in lockstep, so the first available ``indexes`` is sufficient.
        """
        views = getattr(past_key_values, "views", None)
        if views is None:
            return None

        for view in views:
            if view is None:
                continue

            indexes = getattr(view, "indexes", None)
            if indexes is not None:
                return indexes

            transformer = getattr(view, "transformer", None)
            indexes = getattr(transformer, "indexes", None)
            if indexes is not None:
                return indexes

        return None

    def _prepare_mask_info_for_generation_step(
        self,
        running_token,
        call_kwargs: dict[str, tp.Any],
    ) -> dict[str, tp.Any]:
        """Derive a decode-step MaskInfo from the cached sequence length.

        The base generation ``mask_info`` is created for the full prefill prompt
        and padded to ``max_length``. Reusing that object unchanged for single-token
        decode steps causes the cache layer to keep slicing the last prompt query
        row instead of the current decode position. For cached decode we derive a
        one-step query mask from the current cache lengths while leaving the stored
        base ``mask_info`` untouched for subsequent steps.
        """
        mask_info = call_kwargs.get("mask_info")
        past_key_values = call_kwargs.get("past_key_values")
        if mask_info is None or past_key_values is None:
            return call_kwargs

        if getattr(running_token, "ndim", 0) < 2 or running_token.shape[1] != 1:
            return call_kwargs

        cache_indexes = self._extract_generation_cache_indexes(past_key_values)
        if cache_indexes is None:
            return call_kwargs

        q_len = int(running_token.shape[1])
        decode_end_index = cache_indexes + q_len
        prepared_kwargs = dict(call_kwargs)
        decode_mask_info = mask_info.apply_kv_lengths(
            kv_lengths=decode_end_index,
            q_len=q_len,
            end_index=decode_end_index,
        )
        if getattr(mask_info, "_causal_baked", False):
            object.__setattr__(decode_mask_info, "_causal_baked", True)
        prepared_kwargs["mask_info"] = decode_mask_info
        return prepared_kwargs

    def _call_generation_model_step(self, model, running_token, call_kwargs):
        """Run one generation step without forwarding incompatible prompt embeddings.

        Refreshes the decode-step ``mask_info`` based on the live cache
        position, switches the module into inference mode, and then dispatches
        through the model honouring the ``inputs_embeds`` short-circuit used
        for prompt-only models.

        Args:
            model: Live or bound model to invoke for this step.
            running_token: ``(batch, 1)`` next-token tensor to feed in.
            call_kwargs: Mutable kwargs forwarded to ``model.__call__``.

        Returns:
            Any: Whatever the model's forward returns for this step (logits
            + updated cache).
        """
        call_kwargs = self._prepare_mask_info_for_generation_step(running_token, call_kwargs)
        with set_inference_mode():
            if call_kwargs.get("inputs_embeds", None) is not None:
                return model(**call_kwargs)
            return model(running_token, **call_kwargs)

    @staticmethod
    def _run_loop_in_debug(cond_fn, body_fn, init_state) -> tp.Any:
        """
        Executes a conditional loop (`while cond_fn: state = body_fn(state)`) without JAX tracing.

        This provides a standard Python loop execution equivalent to `jax.lax.while_loop`,
        which is useful for debugging the loop's body function step-by-step, as JAX's
        traced loops can be opaque. Should not be used in production code intended for JIT compilation.

        Args:
            cond_fn (callable): A function that takes the current state and returns True
                if the loop should continue.
            body_fn (callable): A function that takes the current state and returns the next state.
            init_state (Any): The initial state for the loop.

        Returns:
            Any: The final state after the loop terminates.
        """
        state = init_state
        while cond_fn(state):
            state = body_fn(state)
        return state

    def _prepare_encoder_decoder_kwargs_for_generation(
        self,
        input_ids,
        model_kwargs,
    ) -> dict[str, tp.Any]:
        """
        Prepares keyword arguments specifically for encoder-decoder model generation.

        It separates arguments intended for the encoder, runs the `self.encode` method
        with those arguments, and adds the resulting `encoder_outputs` to the `model_kwargs`.
        This pre-computes the encoder representation needed by the decoder during generation.

        Args:
            input_ids (Array): The input token IDs for the encoder.
            model_kwargs (dict): The dictionary of keyword arguments. Encoder-specific
                arguments will be used, and `encoder_outputs` will be added.

        Returns:
            dict: The updated `model_kwargs` dictionary containing `encoder_outputs`.
        """
        encoder_kwargs = {
            argument: value
            for argument, value in model_kwargs.items()
            if not (argument.startswith("decoder_") or argument.startswith("cross_attn"))
        }
        model_kwargs["encoder_outputs"] = self.encode(input_ids, **encoder_kwargs)
        return model_kwargs

    def _prepare_decoder_input_ids_for_generation(
        self,
        batch_size: int,
        decoder_start_token_id: int | None = None,
        bos_token_id: int | None = None,
        model_kwargs: dict[str, Array | None] | None = None,
    ) -> Array:
        """
        Creates the initial `decoder_input_ids` tensor for encoder-decoder generation.

        It checks if `decoder_input_ids` are already provided in `model_kwargs`. If not,
        it determines the appropriate starting token ID (using `_get_decoder_start_token_id`)
        and creates a tensor of shape (batch_size, 1) containing that ID repeated for each
        sequence in the batch.

        Args:
            batch_size (int): The number of sequences in the batch.
            decoder_start_token_id (int | None): Explicitly provided start token ID.
            bos_token_id (int | None): Explicitly provided BOS token ID (used if decoder start ID is missing).
            model_kwargs (dict | None): Optional dictionary of keyword arguments. If it contains
                "decoder_input_ids", those are returned directly and removed from the dict.

        Returns:
            Array: The initial `decoder_input_ids` tensor, shape (batch_size, 1).
        """
        if model_kwargs is not None and "decoder_input_ids" in model_kwargs:
            decoder_input_ids: Array | None = model_kwargs.pop("decoder_input_ids")
            if decoder_input_ids is not None:
                return decoder_input_ids
        decoder_start_token_id = self._get_decoder_start_token_id(decoder_start_token_id, bos_token_id)
        return jnp.array(decoder_start_token_id, dtype=jnp.int32).reshape(1, -1).repeat(batch_size, axis=0)

    def _get_decoder_start_token_id(
        self,
        decoder_start_token_id: int | None = None,
        bos_token_id: int | None = None,
    ) -> int:
        """
        Determines the appropriate start token ID for the decoder during generation.

        It prioritizes `decoder_start_token_id` if provided, then checks the model's
        `generation_config`, then the main `config` (and its `decoder` sub-config if applicable),
        falling back to `bos_token_id` from similar sources if the specific decoder start ID
        is unavailable.

        Args:
            decoder_start_token_id (int | None): Explicitly provided decoder start token ID.
            bos_token_id (int | None): Explicitly provided BOS token ID.

        Returns:
            int: The determined decoder start token ID.

        Raises:
            ValueError: If neither a `decoder_start_token_id` nor a `bos_token_id` can be found
                in any of the configurations.
        """
        decoder_start_token_id = (
            decoder_start_token_id
            if decoder_start_token_id is not None
            else self.generation_config.decoder_start_token_id
        )
        bos_token_id = bos_token_id if bos_token_id is not None else self.generation_config.bos_token_id
        if decoder_start_token_id is not None:
            return decoder_start_token_id
        elif (
            hasattr(self.config, "decoder")
            and hasattr(self.config.decoder, "decoder_start_token_id")
            and self.config.decoder.decoder_start_token_id is not None
        ):
            return self.config.decoder.decoder_start_token_id
        elif bos_token_id is not None:
            return bos_token_id
        elif (
            hasattr(self.config, "decoder")
            and hasattr(self.config.decoder, "bos_token_id")
            and self.config.decoder.bos_token_id is not None
        ):
            return self.config.decoder.bos_token_id
        raise ValueError("`decoder_start_token_id` or `bos_token_id` has to be defined for encoder-decoder generation.")

    @staticmethod
    def _expand_to_num_beams(tensor, num_beams):
        """
        Expands/repeats a tensor to match the number of beams for beam search.

        It inserts a new dimension after the batch dimension and broadcasts/repeats
        the tensor along that dimension `num_beams` times. For example, an input shape
        (batch_size, seq_len, ...) becomes (batch_size, num_beams, seq_len, ...).

        Args:
            tensor (Array): The tensor to expand. Assumed to have batch size as the first dimension.
            num_beams (int): The number of beams to expand to.

        Returns:
            Array: The tensor expanded for beam search.
        """
        return jnp.broadcast_to(tensor[:, None], (tensor.shape[0], num_beams, *tensor.shape[1:]))

    def _adapt_logits_for_beam_search(self, logits):
        """Adapts logits for beam search, allowing model-specific customization.

        This hook can be overridden in specific model classes to implement custom
        beam search behavior. The base implementation returns logits unchanged.

        Args:
            logits: The raw logits from the model.

        Returns:
            The adapted logits for beam search.

        Note:
            Currently only MarianMTModel overrides this method.
        """
        return logits

    def _validate_model_kwargs(self, model_kwargs: dict[str, tp.Any]):
        """Validates model kwargs for generation.

        Checks that all provided kwargs are recognized by the model's generation
        methods. This helps catch typos in generation arguments.

        Args:
            model_kwargs: Dictionary of keyword arguments to validate.

        Raises:
            ValueError: If any kwargs are not recognized by the model.
        """
        unused_model_args = []
        model_args = set(inspect.signature(self.prepare_inputs_for_generation).parameters)

        if "kwargs" in model_args or "model_kwargs" in model_args:
            model_args |= set(inspect.signature(self.forward).parameters)
        for key, value in model_kwargs.items():
            if value is not None and key not in model_args:
                unused_model_args.append(key)

        if unused_model_args:
            raise ValueError(
                f"The following `model_kwargs` are not used by the model: {unused_model_args} (note: typos in the"
                " generate arguments will also show up in this list)"
            )

    @staticmethod
    def _expand_inputs_for_generation(
        expand_size: int = 1,
        is_encoder_decoder: bool = False,
        input_ids: jnp.ndarray | None = None,
        **model_kwargs,
    ) -> tuple[jnp.ndarray | None, dict[str, tp.Any]]:
        """Expands input tensors for generation with multiple return sequences.

        Repeats input_ids and all array-valued model_kwargs along the batch dimension
        to support generating multiple sequences per input (e.g., for beam search or
        multiple return sequences).

        Args:
            expand_size (int): Number of times to repeat each input. Defaults to 1.
            is_encoder_decoder (bool): Whether the model is encoder-decoder. If True,
                also expands encoder_outputs. Defaults to False.
            input_ids (jnp.ndarray | None): Input token IDs to expand. Defaults to None.
            **model_kwargs: Additional model kwargs. Array values will be repeated.

        Returns:
            tuple[jnp.ndarray, dict[str, Any]]: Tuple of (expanded_input_ids, expanded_model_kwargs).

        Raises:
            ValueError: If is_encoder_decoder=True but encoder_outputs is not in model_kwargs.
        """

        def _expand_generation_value(key: str, value: tp.Any) -> tp.Any:
            """Repeat one model-kwarg value along its batch axis.

            Special-cases visual tensors (pixel values, grid sizes) so that
            the generation batch dim is consolidated correctly after the
            repeat.

            Args:
                key: Model-kwarg name (used for visual special-casing).
                value: The candidate tensor (non-arrays pass through).

            Returns:
                Any: The expanded tensor or the original input when not
                applicable.
            """
            if isinstance(value, MaskInfo):
                if expand_size == 1:
                    return value
                # Cumulative lengths have B+1 entries, not a batch axis. Drop
                # derived caches so they are recomputed from the repeated IDs.
                value = value.replace(_cu_seqlens_q=None, _cu_seqlens_kv=None)
                return jax.tree_util.tree_map(
                    lambda leaf: (
                        jnp.repeat(leaf, repeats=expand_size, axis=0)
                        if isinstance(leaf, jax.Array) and leaf.ndim > 0
                        else leaf
                    ),
                    value,
                )
            if value is None or not isinstance(value, jax.Array) or value.ndim == 0:
                return value

            batch_axis = 0
            if key == "position_ids" and value.ndim >= 3 and value.shape[0] == 3:
                batch_axis = 1

            if expand_size != 1:
                value = jnp.repeat(value, axis=batch_axis, repeats=expand_size)

            if key == "pixel_values" and value.ndim >= 5:
                return jnp.reshape(value, (-1, *value.shape[2:]))
            if key == "pixel_values_videos" and value.ndim >= 6:
                return jnp.reshape(value, (-1, *value.shape[2:]))
            if key in {"image_grid_thw", "video_grid_thw"} and value.ndim >= 3 and value.shape[-1] == 3:
                return jnp.reshape(value, (-1, 3))
            if key in {"image_grid_hws", "image_sizes"} and value.ndim >= 3 and value.shape[-1] == 2:
                return jnp.reshape(value, (-1, 2))
            return value

        def _expand_dict_for_generation(dict_to_expand):
            """Expand every value in a model-kwargs dict in-place.

            Args:
                dict_to_expand: Mutable mapping of model kwargs.

            Returns:
                dict: The same dict with each value passed through
                :func:`_expand_generation_value`.
            """
            for key in dict_to_expand:
                dict_to_expand[key] = _expand_generation_value(key, dict_to_expand[key])
            return dict_to_expand

        if input_ids is not None and expand_size != 1:
            input_ids = input_ids.repeat(repeats=expand_size, axis=0)

        model_kwargs = _expand_dict_for_generation(model_kwargs)

        if is_encoder_decoder and model_kwargs.get("encoder_outputs") is None:
            raise ValueError("If `is_encoder_decoder` is True, make sure that `encoder_outputs` is defined.")
        if model_kwargs.get("encoder_outputs") is not None:
            model_kwargs["encoder_outputs"] = _expand_dict_for_generation(model_kwargs["encoder_outputs"])

        return input_ids, model_kwargs

    def generate(
        self,
        input_ids: Array,
        generation_config: GenerationConfig | None = None,
        prng_key: Array | None = None,
        trace: bool = True,
        logits_processor: LogitsProcessorList | None = None,
        **kwargs,
    ):
        r"""
        Generates sequences of token ids for models with a language modeling head.

        Parameters:
            input_ids (`Array` of shape `(batch_size, sequence_length)`):
                The sequence used as a prompt for the generation.
            generation_config (`~generation.GenerationConfig`, *optional*):
                The generation configuration to be used as base parametrization for the generation call. `**kwargs`
                passed to generate matching the attributes of `generation_config` will override them. If
                `generation_config` is not provided, the default will be used, which had the following loading
                priority: 1) from the `generation_config.json` model file, if it exists; 2) from the model
                configuration. Please note that unspecified parameters will inherit [`~generation.GenerationConfig`]'s
                default values, whose documentation should be checked to parameterize generation.
            trace (`bool`, *optional*, defaults to `True`):
                Whether to trace generation. Setting `trace=False` should only be used for debugging and will lead to a
                considerably slower runtime.
            logits_processor (`LogitsProcessorList `, *optional*):
                Custom logits processors that complement the default logits processors built from arguments and
                generation config. If a logit processor is passed that is already created with the arguments or a
                generation config an error is thrown. This feature is intended for advanced users.
            kwargs (`tp.Dict[str, Any]`, *optional*):
                Ad hoc parametrization of `generate_config` and/or additional model-specific kwargs that will be
                forwarded to the `forward` function of the  If the model is an encoder-decoder model, encoder
                specific kwargs should not be prefixed and decoder specific kwargs should be prefixed with *decoder_*.

        Return:
            [`~utils.ModelOutput`].
        """
        use_generation_compatible_model = kwargs.pop("_use_generation_compatible_model", True)

        text_config = self.config.get_text_config() if hasattr(self.config, "get_text_config") else self.config
        if (
            trace
            and use_generation_compatible_model
            and (
                getattr(self, "requires_generation_compatible_graph", False)
                or getattr(self, "needs_generation_compatible_model", False)
            )
            and _uses_gradient_checkpointing(self.config)
        ):
            compatible_model = self.merge_module(
                self._generate_compatible_graphdef,
                self.graphstate,
                self._generate_compatible_graphother,
            )
            compatible_model.generation_config = self.generation_config
            return compatible_model.generate(
                input_ids=input_ids,
                generation_config=generation_config,
                prng_key=prng_key,
                trace=trace,
                logits_processor=logits_processor,
                _use_generation_compatible_model=False,
                **kwargs,
            )

        if generation_config is None:
            if self.generation_config._from_model_config and self.generation_config._original_object_hash == hash(
                self.generation_config
            ):
                new_generation_config = GenerationConfig.from_model_config(self.config)
                if new_generation_config != self.generation_config:
                    warnings.warn(
                        "You have modified the pretrained model configuration to control generation. This is a"
                        " deprecated strategy to control generation and will be removed soon, in a future version."
                        " Please use and modify the model generation configuration (see"
                        " https://huggingface.co/docs/transformers/generation_strategies#default-text-generation-configuration)",
                        stacklevel=1,
                    )
                    self.generation_config = new_generation_config
            generation_config = self.generation_config

        generation_config = copy.deepcopy(generation_config)
        custom_generation_attributes = {}
        for attr_name in ("presence_penalty", "frequency_penalty", "repetition_penalty"):
            if attr_name in kwargs:
                custom_generation_attributes[attr_name] = kwargs.pop(attr_name)
        model_kwargs = generation_config.update(**kwargs)
        for attr_name, value in custom_generation_attributes.items():
            if value is not None:
                setattr(generation_config, attr_name, value)
        self._validate_model_kwargs(model_kwargs.copy())

        # Newer Transformers may leave generation fields as None by default.
        # Normalize to the canonical greedy defaults expected by this mixin.
        if generation_config.do_sample is None:
            generation_config.do_sample = False
        if generation_config.num_beams is None:
            generation_config.num_beams = 1
        if generation_config.num_beam_groups is None:
            generation_config.num_beam_groups = 1
        if generation_config.num_return_sequences is None:
            generation_config.num_return_sequences = 1

        logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()

        prng_key = prng_key if prng_key is not None else jax.random.PRNGKey(0)

        if generation_config.pad_token_id is None and generation_config.eos_token_id is not None:
            if model_kwargs.get("attention_mask") is None:
                logger.warning(
                    "The attention mask and the pad token id were not set. As a consequence, you may observe "
                    "unexpected behavior. Please pass your input's `attention_mask` to obtain reliable results."
                )
            eos_token_id = generation_config.eos_token_id
            if isinstance(eos_token_id, list):
                eos_token_id = eos_token_id[0]
            logger.warning(f"Setting `pad_token_id` to `eos_token_id`:{eos_token_id} for open-end generation.")
            generation_config.pad_token_id = eos_token_id

        if generation_config.decoder_start_token_id is None and self.config.is_encoder_decoder:
            raise ValueError("`decoder_start_token_id` has to be defined for encoder-decoder generation.")

        # decoder-only models should use left-padding for generation (can't be checked with `trace=True`)
        if not self.config.is_encoder_decoder and not trace:
            if (
                generation_config.pad_token_id is not None
                and jnp.sum(input_ids[:, -1] == generation_config.pad_token_id) > 0
            ):
                logger.warning(
                    "A decoder-only architecture is being used, but right-padding was detected! For correct "
                    "generation results, please set `padding_side='left'` when initializing the tokenizer."
                )

        batch_size = input_ids.shape[0]

        # TPU MLA decoding currently hits an XLA/Jellyfish while_loop runtime bug
        # during autoregressive generation. Fall back to the Python loop in that
        # case so generation stays functional, especially for model tests and
        # short-form inference workloads.
        if trace and _resolve_backend_for_esurge(self.config) == "tpu" and _text_config_uses_mla(text_config):
            logger.warning("Disabling traced generation loop for TPU MLA decoding due to a known XLA runtime issue.")
            trace = False

        if self.config.is_encoder_decoder:
            if model_kwargs.get("encoder_outputs") is None:
                model_kwargs = self._prepare_encoder_decoder_kwargs_for_generation(
                    input_ids,
                    model_kwargs,
                )
            input_ids = self._prepare_decoder_input_ids_for_generation(
                batch_size,
                decoder_start_token_id=generation_config.decoder_start_token_id,
                bos_token_id=generation_config.bos_token_id,
                model_kwargs=model_kwargs,
            )

        input_ids_seq_length = input_ids.shape[-1]
        has_default_max_length = kwargs.get("max_length") is None and generation_config.max_length is not None
        if has_default_max_length and generation_config.max_new_tokens is None and generation_config.max_length == 20:
            # 20 is the default max_length of the generation config
            warnings.warn(
                f"Using the model-agnostic default `max_length` (={generation_config.max_length}) "
                "to control the generation length.  recommend setting `max_new_tokens` to control"
                " the maximum length of the generation.",
                UserWarning,
                stacklevel=1,
            )
        elif generation_config.max_new_tokens is not None:
            if not has_default_max_length and generation_config.max_length is not None:
                logger.warning(
                    f"Both `max_new_tokens` (={generation_config.max_new_tokens}) and `max_length`(="
                    f"{generation_config.max_length}) seem to have been set. `max_new_tokens` will take precedence. "
                    "Please refer to the documentation for more information. "
                    "(https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)"
                )
            generation_config.max_length = generation_config.max_new_tokens + input_ids_seq_length
        else:  # by default let's always generate 10 new tokens
            if generation_config.max_length is None:
                generation_config.max_length = GenerationConfig().max_length
            if generation_config.max_length == GenerationConfig().max_length:
                generation_config.max_length = generation_config.max_length + input_ids_seq_length
                max_position_embeddings = getattr(self.config, "max_position_embeddings", None)
                if max_position_embeddings is not None:
                    generation_config.max_length = min(generation_config.max_length, max_position_embeddings)

        if generation_config.min_length is not None and generation_config.min_length > generation_config.max_length:
            raise ValueError(
                f"Unfeasable length constraints: the minimum length ({generation_config.min_length}) is larger than"
                f" the maximum length ({generation_config.max_length})"
            )
        if input_ids_seq_length >= generation_config.max_length:
            input_ids_string = "decoder_input_ids" if self.config.is_encoder_decoder else "input_ids"
            raise ValueError(
                f"Input length of {input_ids_string} is {input_ids_seq_length}, but `max_length` is set to"
                f" {generation_config.max_length}. Set `max_length` above the prompt length or use"
                " a positive `max_new_tokens`."
            )

        logits_processor = self._get_logits_processor(
            generation_config=generation_config,
            input_ids_seq_length=input_ids_seq_length,
            logits_processor=logits_processor,
        )

        if not generation_config.do_sample and generation_config.num_beams == 1:
            if generation_config.num_return_sequences > 1:
                input_ids, model_kwargs = self._expand_inputs_for_generation(
                    expand_size=generation_config.num_return_sequences,
                    is_encoder_decoder=self.config.is_encoder_decoder,
                    input_ids=input_ids,
                    **model_kwargs,
                )
            return self._greedy_search(
                input_ids,
                generation_config.max_length,
                generation_config.pad_token_id,
                generation_config.eos_token_id,
                logits_processor=logits_processor,
                trace=trace,
                model_kwargs=model_kwargs,
            )
        elif generation_config.do_sample and generation_config.num_beams == 1:
            if generation_config.num_return_sequences > 1:
                input_ids, model_kwargs = self._expand_inputs_for_generation(
                    expand_size=generation_config.num_return_sequences,
                    is_encoder_decoder=self.config.is_encoder_decoder,
                    input_ids=input_ids,
                    **model_kwargs,
                )
            logits_warper = self._get_logits_warper(generation_config=generation_config)
            return self._sample(
                input_ids,
                generation_config.max_length,
                generation_config.pad_token_id,
                generation_config.eos_token_id,
                prng_key,
                logits_warper=logits_warper,
                logits_processor=logits_processor,
                trace=trace,
                model_kwargs=model_kwargs,
            )
        elif not generation_config.do_sample and generation_config.num_beams > 1:
            input_ids = self._expand_to_num_beams(input_ids, num_beams=generation_config.num_beams)

            return self._beam_search(
                input_ids,
                generation_config.max_length,
                generation_config.pad_token_id,
                generation_config.eos_token_id,
                length_penalty=generation_config.length_penalty,
                early_stopping=generation_config.early_stopping,
                logits_processor=logits_processor,
                trace=trace,
                num_return_sequences=generation_config.num_return_sequences,
                model_kwargs=model_kwargs,
            )
        else:
            raise NotImplementedError("`Beam sampling is currently not implemented.")

    def _get_logits_warper(
        self,
        generation_config: GenerationConfig,
    ) -> LogitsProcessorList:
        """Build a LogitsProcessorList containing warpers for multinomial sampling.

        This method constructs the chain of logits warpers based on the generation
        configuration. Warpers modify the probability distribution for sampling,
        including temperature scaling, top-k filtering, and top-p (nucleus) sampling.

        Args:
            generation_config: The generation configuration containing warper settings.

        Returns:
            LogitsProcessorList: List of logits warpers to apply during sampling.
                May include TemperatureLogitsWarper, TopKLogitsWarper, and/or
                TopPLogitsWarper depending on the configuration.

        Note:
            Warpers are applied in order: temperature -> top_k -> top_p.
        """
        warpers = LogitsProcessorList()

        if generation_config.temperature is not None and generation_config.temperature != 1.0:
            warpers.append(TemperatureLogitsWarper(generation_config.temperature))
        if generation_config.top_k is not None and generation_config.top_k != 0:
            warpers.append(TopKLogitsWarper(top_k=generation_config.top_k, min_tokens_to_keep=1))
        if generation_config.top_p is not None and generation_config.top_p < 1.0:
            warpers.append(TopPLogitsWarper(top_p=generation_config.top_p, min_tokens_to_keep=1))

        return warpers

    def _get_logits_processor(
        self,
        generation_config: GenerationConfig,
        input_ids_seq_length: int,
        logits_processor: LogitsProcessorList | None,
    ) -> LogitsProcessorList:
        """Build a LogitsProcessorList with all processors for generation.

        Constructs the chain of logits processors based on generation configuration.
        Processors can enforce constraints like minimum length, forced tokens,
        suppressed tokens, and n-gram repetition penalties.

        Args:
            generation_config: The generation configuration with processor settings.
            input_ids_seq_length: Length of the input sequence, used to calculate
                positions for forced tokens and begin suppress tokens.
            logits_processor: Optional custom processors to merge with default ones.

        Returns:
            LogitsProcessorList: Combined list of default and custom processors.

        Raises:
            ValueError: If a custom processor duplicates a default processor type.

        Note:
            Processors are applied in order: min_length -> forced_bos -> forced_eos
            -> suppress_tokens -> begin_suppress -> force_tokens -> no_repeat_ngram.
        """
        processors = LogitsProcessorList()
        forced_decoder_ids_config = getattr(generation_config, "forced_decoder_ids", None)

        if (
            generation_config.min_length is not None
            and generation_config.min_length > 0
            and generation_config.eos_token_id is not None
            and generation_config.min_length > -1
        ):
            processors.append(
                MinLengthLogitsProcessor(
                    generation_config.min_length,
                    generation_config.eos_token_id,
                )
            )
        if generation_config.forced_bos_token_id is not None:
            processors.append(ForcedBOSTokenLogitsProcessor(generation_config.forced_bos_token_id))
        if generation_config.forced_eos_token_id is not None:
            processors.append(
                ForcedEOSTokenLogitsProcessor(generation_config.max_length, generation_config.forced_eos_token_id)
            )
        if generation_config.suppress_tokens is not None:
            processors.append(SuppressTokensLogitsProcessor(generation_config.suppress_tokens))
        if generation_config.begin_suppress_tokens is not None:
            begin_index = input_ids_seq_length
            begin_index = (
                begin_index
                if (input_ids_seq_length > 1 or generation_config.forced_bos_token_id is None)
                else begin_index + 1
            )
            if forced_decoder_ids_config:
                begin_index += forced_decoder_ids_config[-1][0]
            processors.append(SuppressTokensAtBeginLogitsProcessor(generation_config.begin_suppress_tokens, begin_index))
        if forced_decoder_ids_config:
            forced_decoder_ids = {
                input_ids_seq_length + position - 1: token for position, token in forced_decoder_ids_config
            }
            processors.append(ForceTokensLogitsProcessor(forced_decoder_ids))
        if generation_config.no_repeat_ngram_size is not None and generation_config.no_repeat_ngram_size > 0:
            processors.append(NoRepeatNGramLogitsProcessor(generation_config.no_repeat_ngram_size))
        presence_penalty = getattr(generation_config, "presence_penalty", 0.0)
        if presence_penalty is not None and float(presence_penalty) != 0.0:
            processors.append(PresencePenaltyLogitsProcessor(float(presence_penalty)))
        frequency_penalty = getattr(generation_config, "frequency_penalty", 0.0)
        if frequency_penalty is not None and float(frequency_penalty) != 0.0:
            processors.append(FrequencyPenaltyLogitsProcessor(float(frequency_penalty)))
        repetition_penalty = getattr(generation_config, "repetition_penalty", 1.0)
        if repetition_penalty is not None and float(repetition_penalty) != 1.0:
            processors.append(RepetitionPenaltyLogitsProcessor(float(repetition_penalty)))
        processors = self._merge_criteria_processor_list(processors, logits_processor)

        return processors

    def _merge_criteria_processor_list(
        self,
        default_list: LogitsProcessorList,
        custom_list: LogitsProcessorList | None,
    ) -> LogitsProcessorList:
        """Merge default and custom logits processor lists with conflict detection.

        Ensures that custom processors don't duplicate default processors of the
        same type, which could lead to unexpected behavior (e.g., applying
        temperature twice).

        Args:
            default_list: The default processors created from generation config.
            custom_list: User-provided custom processors.

        Returns:
            LogitsProcessorList: Merged list with custom processors appended
                to default processors.

        Raises:
            ValueError: If a custom processor has the same type as a default one.
        """
        # ``_get_logits_processor`` types its ``logits_processor`` argument as
        # optional and forwards it here unchanged, so ``None`` is a documented
        # caller value -- not merely an unlikely one. Treat it as "no custom
        # processors" rather than letting ``len(None)`` raise.
        if custom_list is None or len(custom_list) == 0:
            return default_list
        for default in default_list:
            for custom in custom_list:
                if type(custom) is type(default):
                    object_type = "logits processor"
                    raise ValueError(
                        f"A custom {object_type} of type {type(custom)} with values {custom} has been passed to"
                        f" `generate`, but it has already been created with the values {default}. {default} has been"
                        " created by passing the corresponding arguments to generate or by the model's config default"
                        f" values. If you just want to change the default values of {object_type} consider passing"
                        f" them as arguments to `generate` instead of using a custom {object_type}."
                    )
        default_list.extend(custom_list)
        return default_list

    def _greedy_search(
        self,
        input_ids: Array,
        max_length: int | None = None,
        pad_token_id: int | None = None,
        eos_token_id: int | None = None,
        logits_processor: LogitsProcessorList | None = None,
        trace: bool = True,
        model_kwargs: dict[str, Array] | None = None,
    ):
        """Perform greedy decoding to generate token sequences.

        In greedy search, the token with the highest probability is selected at
        each step. This is deterministic and fast but may not produce the most
        globally optimal sequences.

        Args:
            input_ids: Initial input token IDs of shape (batch_size, seq_length).
            max_length: Maximum length of generated sequences. Defaults to
                generation_config.max_length.
            pad_token_id: Token ID used for padding. Defaults to
                generation_config.pad_token_id.
            eos_token_id: End-of-sequence token ID(s). Generation stops when this
                token is generated. Can be int or list of ints. Defaults to
                generation_config.eos_token_id.
            logits_processor: Optional processors to apply to logits at each step.
            trace: If True, uses JAX's traced while_loop for efficiency. If False,
                uses Python loop for debugging. Defaults to True.
            model_kwargs: Additional keyword arguments passed to the model.

        Returns:
            GreedySearchOutput: Object containing the generated sequences.

        Example:
            >>> output = model._greedy_search(
            ...     input_ids=tokens,
            ...     max_length=50,
            ...     pad_token_id=0,
            ...     eos_token_id=2
            ... )
            >>> print(output.sequences)
        """
        max_length = max_length if max_length is not None else self.generation_config.max_length
        pad_token_id = pad_token_id if pad_token_id is not None else self.generation_config.pad_token_id
        eos_token_id = eos_token_id if eos_token_id is not None else self.generation_config.eos_token_id

        batch_size, cur_len = input_ids.shape
        if cur_len >= max_length:
            raise ValueError("`max_length` must be greater than the input prompt length.")

        pad_token_id = jnp.array(pad_token_id, jnp.int32)
        cur_len = jnp.array(cur_len)

        sequences = jnp.full((batch_size, max_length), pad_token_id, dtype=jnp.int32)
        sequences = lax.dynamic_update_slice(sequences, input_ids, (0, 0))

        is_sent_finished = jnp.zeros((batch_size,), dtype=jnp.bool_)

        model = self.decode if self.config.is_encoder_decoder else self
        model_kwargs = self.prepare_inputs_for_generation(
            input_ids,
            max_length=max_length,
            pad_token_id=pad_token_id,
            starts=None,
            **model_kwargs,
        )

        state = GreedyState(
            cur_len=cur_len,
            sequences=sequences,
            running_token=input_ids,
            is_sent_finished=is_sent_finished,
            model_kwargs=model_kwargs,
        )

        def greedy_search_cond_fn(state):
            """Check if greedy search should continue.

            Returns True if generation should continue, False to stop.
            Stops when max_length is reached or all sequences have finished.
            """
            has_reached_max_length = state.cur_len >= max_length
            all_sequence_finished = jnp.all(state.is_sent_finished)
            finish_generation = jnp.logical_or(has_reached_max_length, all_sequence_finished)
            return ~finish_generation

        def greedy_search_body_fn(state):
            """Perform one step of greedy decoding.

            Runs the model, selects the highest probability token,
            updates sequences and finished flags.
            """
            call_kwargs = dict(state.model_kwargs)
            running_len = state.running_token.shape[1]
            for mask_key in ("attention_mask", "decoder_attention_mask"):
                mask = call_kwargs.get(mask_key, None)
                if mask is None:
                    continue
                if hasattr(mask, "shape") and len(mask.shape) > 0 and mask.shape[-1] != running_len:
                    call_kwargs.pop(mask_key, None)
            model_outputs = self._call_generation_model_step(model, state.running_token, call_kwargs)
            logits = model_outputs.logits[:, -1]

            logits = logits_processor(state.sequences, logits, state.cur_len)

            next_token = jnp.argmax(logits, axis=-1)
            next_token = next_token * ~state.is_sent_finished + pad_token_id * state.is_sent_finished
            if eos_token_id is not None:
                eos_arr = jnp.atleast_1d(jnp.array(eos_token_id, jnp.int32))
            else:
                eos_arr = None
            if eos_arr is not None:
                next_is_sent_finished = state.is_sent_finished | jnp.isin(next_token, eos_arr)
            else:
                next_is_sent_finished = state.is_sent_finished

            next_token = next_token[:, None]
            next_sequences = lax.dynamic_update_slice(
                state.sequences,
                next_token,
                (0, state.cur_len),
            )
            next_model_kwargs = self.update_inputs_for_generation(model_outputs, state.model_kwargs)
            return GreedyState(
                cur_len=state.cur_len + 1,
                sequences=next_sequences,
                running_token=next_token,
                is_sent_finished=next_is_sent_finished,
                model_kwargs=next_model_kwargs,
            )

        if input_ids.shape[1] > 1:
            state = greedy_search_body_fn(state)

        if not trace:
            state = self._run_loop_in_debug(greedy_search_cond_fn, greedy_search_body_fn, state)
        else:
            state = lax.while_loop(greedy_search_cond_fn, greedy_search_body_fn, state)

        return GreedySearchOutput(sequences=state.sequences)

    def _sample(
        self,
        input_ids: Array,
        max_length: int | None = None,
        pad_token_id: int | None = None,
        eos_token_id: int | None = None,
        prng_key: Array | None = None,
        logits_processor: LogitsProcessorList | None = None,
        logits_warper: LogitsProcessorList | None = None,
        trace: bool = True,
        model_kwargs: dict[str, Array] | None = None,
    ):
        """Perform sampling-based decoding to generate token sequences.

        In sampling, tokens are randomly selected from the probability distribution
        (after applying warpers like temperature, top-k, top-p). This produces more
        diverse and creative outputs compared to greedy search.

        Args:
            input_ids: Initial input token IDs of shape (batch_size, seq_length).
            max_length: Maximum length of generated sequences. Defaults to
                generation_config.max_length.
            pad_token_id: Token ID used for padding. Defaults to
                generation_config.pad_token_id.
            eos_token_id: End-of-sequence token ID(s). Generation stops when this
                token is generated. Can be int or list of ints. Defaults to
                generation_config.eos_token_id.
            prng_key: JAX PRNG key for random sampling. Defaults to PRNGKey(0).
            logits_processor: Optional processors to apply to logits (constraints).
            logits_warper: Optional warpers to apply to logits (temperature, top-k, etc.).
            trace: If True, uses JAX's traced while_loop. If False, uses Python
                loop for debugging. Defaults to True.
            model_kwargs: Additional keyword arguments passed to the model.

        Returns:
            SampleOutput: Object containing the generated sequences.

        Example:
            >>> output = model._sample(
            ...     input_ids=tokens,
            ...     max_length=100,
            ...     prng_key=jax.random.PRNGKey(42),
            ...     logits_warper=LogitsProcessorList([
            ...         TemperatureLogitsWarper(0.8),
            ...         TopPLogitsWarper(0.95)
            ...     ])
            ... )
            >>> print(output.sequences)
        """
        max_length = max_length if max_length is not None else self.generation_config.max_length
        pad_token_id = pad_token_id if pad_token_id is not None else self.generation_config.pad_token_id
        eos_token_id = eos_token_id if eos_token_id is not None else self.generation_config.eos_token_id
        prng_key = prng_key if prng_key is not None else jax.random.PRNGKey(0)

        batch_size, cur_len = input_ids.shape
        if cur_len >= max_length:
            raise ValueError("`max_length` must be greater than the input prompt length.")
        pad_token_id = jnp.array(pad_token_id, jnp.int32)
        cur_len = jnp.array(cur_len)

        sequences = jnp.full((batch_size, max_length), pad_token_id, dtype=jnp.int32)
        sequences = lax.dynamic_update_slice(sequences, input_ids, (0, 0))
        is_sent_finished = jnp.zeros((batch_size,), dtype=jnp.bool_)
        model = self.decode if self.config.is_encoder_decoder else self

        state = SampleState(
            cur_len=cur_len,
            sequences=sequences,
            running_token=input_ids,
            is_sent_finished=is_sent_finished,
            prng_key=prng_key,
            model_kwargs=self.prepare_inputs_for_generation(
                input_ids,
                max_length=max_length,
                pad_token_id=pad_token_id,
                starts=None,
                **model_kwargs,
            ),
        )

        def sample_search_cond_fn(state):
            """Check if sampling should continue.

            Returns True if generation should continue, False to stop.
            Stops when max_length is reached or all sequences have finished.
            """
            has_reached_max_length = state.cur_len >= max_length
            all_sequence_finished = jnp.all(state.is_sent_finished)
            finish_generation = jnp.logical_or(has_reached_max_length, all_sequence_finished)
            return ~finish_generation

        def sample_search_body_fn(state):
            """Perform one step of sampling-based decoding.

            Runs the model, applies warpers, samples from the distribution,
            updates sequences and finished flags, and advances PRNG state.
            """
            prng_key, prng_key_next = jax.random.split(state.prng_key)

            call_kwargs = dict(state.model_kwargs)
            running_len = state.running_token.shape[1]
            for mask_key in ("attention_mask", "decoder_attention_mask"):
                mask = call_kwargs.get(mask_key, None)
                if mask is None:
                    continue
                if hasattr(mask, "shape") and len(mask.shape) > 0 and mask.shape[-1] != running_len:
                    call_kwargs.pop(mask_key, None)
            model_outputs = self._call_generation_model_step(model, state.running_token, call_kwargs)

            logits = model_outputs.logits[:, -1]
            logits = logits_processor(state.sequences, logits, state.cur_len)
            logits = logits_warper(state.sequences, logits, state.cur_len)
            next_token = (
                jax.random.categorical(prng_key, logits, axis=-1) * ~state.is_sent_finished
                + pad_token_id * state.is_sent_finished
            )
            if eos_token_id is not None:
                eos_arr = jnp.atleast_1d(jnp.array(eos_token_id, jnp.int32))
            else:
                eos_arr = None
            if eos_arr is not None:
                next_is_sent_finished = state.is_sent_finished | jnp.isin(next_token, eos_arr)
            else:
                next_is_sent_finished = state.is_sent_finished

            next_token = next_token[:, None]
            next_sequences = lax.dynamic_update_slice(
                state.sequences,
                next_token,
                (0, state.cur_len),
            )
            next_model_kwargs = self.update_inputs_for_generation(model_outputs, state.model_kwargs)

            return SampleState(
                cur_len=state.cur_len + 1,
                sequences=next_sequences,
                running_token=next_token,
                is_sent_finished=next_is_sent_finished,
                model_kwargs=next_model_kwargs,
                prng_key=prng_key_next,
            )

        if input_ids.shape[1] > 1:
            state = sample_search_body_fn(state)

        if not trace:
            state = self._run_loop_in_debug(
                sample_search_cond_fn,
                sample_search_body_fn,
                state,
            )
        else:
            state = lax.while_loop(sample_search_cond_fn, sample_search_body_fn, state)

        return SampleOutput(sequences=state.sequences)

    def _beam_search(
        self,
        input_ids: Array,
        max_length: int | None = None,
        pad_token_id: int | None = None,
        eos_token_id: int | None = None,
        length_penalty: float | None = None,
        early_stopping: bool | str | None = None,
        logits_processor: LogitsProcessorList | None = None,
        trace: bool = True,
        num_return_sequences: int | None = None,
        model_kwargs: dict[str, Array] | None = None,
    ):
        """Perform beam search decoding to generate token sequences.

        Beam search maintains multiple candidate sequences (beams) at each step,
        keeping the top-k highest scoring partial sequences. This explores more
        of the sequence space than greedy search while remaining computationally
        tractable.

        This implementation is inspired by SpecTrax's official beam search example:
        https://github.com/google/SpecTrax/blob/main/examples/wmt/decode.py

        Args:
            input_ids: Initial input token IDs of shape (batch_size, num_beams, seq_length).
                The input should already be expanded for beam search.
            max_length: Maximum length of generated sequences. Defaults to
                generation_config.max_length.
            pad_token_id: Token ID used for padding. Defaults to
                generation_config.pad_token_id.
            eos_token_id: End-of-sequence token ID(s). Beams are considered finished
                when this token is generated. Defaults to generation_config.eos_token_id.
            length_penalty: Exponential penalty to sequence length. Values > 1.0
                favor longer sequences; < 1.0 favor shorter. Defaults to
                generation_config.length_penalty.
            early_stopping: Controls when beam search stops:
                - True: Stop when num_beams complete sentences are found
                - False: Apply heuristic to stop when unlikely to find better
                - "never": Only stop at max_length
                Defaults to generation_config.early_stopping.
            logits_processor: Optional processors to apply to log probabilities.
            trace: If True, uses JAX's traced while_loop. If False, uses Python
                loop for debugging. Defaults to True.
            num_return_sequences: Number of best sequences to return per batch item.
                Must be <= num_beams. Defaults to generation_config.num_return_sequences.
            model_kwargs: Additional keyword arguments passed to the model.

        Returns:
            BeamSearchOutput: Object containing:
                - sequences: Generated sequences of shape (batch_size * num_return_sequences, max_length)
                - scores: Log probability scores of shape (batch_size * num_return_sequences,)

        Example:
            >>> # Expand input for beam search
            >>> expanded_input = model._expand_to_num_beams(input_ids, num_beams=4)
            >>> output = model._beam_search(
            ...     input_ids=expanded_input,
            ...     max_length=50,
            ...     length_penalty=1.2,
            ...     early_stopping=True,
            ...     num_return_sequences=2
            ... )
            >>> print(output.sequences.shape)  # (batch_size * 2, max_length)
        """

        def flatten_beam_dim(tensor):
            """Flatten batch and beam dimensions into a single dimension.

            Converts shape (batch_size, num_beams, ...) to (batch_size * num_beams, ...).
            Scalar tensors (e.g., cache indices) are returned unchanged.

            Args:
                tensor: Array with at least 2 dimensions, or a scalar.

            Returns:
                Array with batch and beam dims merged, or unchanged scalar.
            """
            # ignore scalars (e.g. cache index)
            if tensor.ndim == 0:
                return tensor
            return tensor.reshape((tensor.shape[0] * tensor.shape[1], *tensor.shape[2:]))

        def unflatten_beam_dim(tensor, batch_size, num_beams):
            """Restore separate batch and beam dimensions from flattened array.

            Converts shape (batch_size * num_beams, ...) to (batch_size, num_beams, ...).
            Scalar tensors are returned unchanged.

            Args:
                tensor: Array with merged batch/beam dimension, or scalar.
                batch_size: Target batch size.
                num_beams: Target number of beams.

            Returns:
                Array with separate batch and beam dims, or unchanged scalar.
            """
            # ignore scalars (e.g. cache index)
            if tensor.ndim == 0:
                return tensor
            return tensor.reshape((batch_size, num_beams, *tensor.shape[1:]))

        def gather_beams(nested, beam_indices, batch_size, new_num_beams):
            """Gather beam slices from nested structure using beam indices.

            Reorders beams according to the provided indices, used for selecting
            the top-k beams after scoring.

            Args:
                nested: Pytree of arrays with beam dimension.
                beam_indices: Indices of beams to gather, shape (batch_size, new_num_beams).
                batch_size: Batch size.
                new_num_beams: Number of beams to gather (may differ from original).

            Returns:
                Pytree with same structure, containing gathered beams.
            """
            batch_indices = jnp.reshape(
                jnp.arange(batch_size * new_num_beams) // new_num_beams,
                (batch_size, new_num_beams),
            )

            def gather_fn(tensor):
                """Gather a single tensor along the ``(batch, beam)`` axes.

                Args:
                    tensor: A pytree leaf; scalars pass through unchanged.

                Returns:
                    Any: The fancy-indexed slice ``tensor[batch_indices,
                    beam_indices]`` for non-scalar inputs.
                """
                # ignore scalars (e.g. cache index)
                if tensor.ndim == 0:
                    return tensor
                else:
                    return tensor[batch_indices, beam_indices]

            return jax.tree_util.tree_map(gather_fn, nested)

        max_length = max_length if max_length is not None else self.generation_config.max_length
        pad_token_id = pad_token_id if pad_token_id is not None else self.generation_config.pad_token_id
        eos_token_id = eos_token_id if eos_token_id is not None else self.generation_config.eos_token_id
        length_penalty = length_penalty if length_penalty is not None else self.generation_config.length_penalty
        early_stopping = early_stopping if early_stopping is not None else self.generation_config.early_stopping
        num_return_sequences = (
            num_return_sequences if num_return_sequences is not None else self.generation_config.num_return_sequences
        )

        batch_size, num_beams, cur_len = input_ids.shape

        pad_token_id = jnp.array(pad_token_id, jnp.int32)
        cur_len = jnp.array(cur_len)
        decoder_prompt_len = input_ids.shape[-1]

        # per batch,beam-item holding current token in loop.
        sequences = jnp.full((batch_size, num_beams, max_length), pad_token_id, dtype=jnp.int32)
        running_sequences = jnp.full((batch_size, num_beams, max_length), pad_token_id, dtype=jnp.int32)
        running_sequences = lax.dynamic_update_slice(sequences, input_ids, (0, 0, 0))

        # per batch,beam-item state bit indicating if sentence has finished.
        is_sent_finished = jnp.zeros((batch_size, num_beams), dtype=jnp.bool_)

        # per batch,beam-item score, logprobs
        running_scores = jnp.tile(jnp.array([0.0] + [np.array(-1.0e7)] * (num_beams - 1)), [batch_size, 1])
        scores = jnp.ones((batch_size, num_beams)) * np.array(-1.0e7)

        # For Seq2Seq generation, we only need to use the decoder instead of the whole model in generation loop
        # and pass it the `encoder_outputs`, which are part of the `model_kwargs`.
        model = self.decode if self.config.is_encoder_decoder else self

        assert model_kwargs is not None, "model_kwargs must not be None for beam search"
        # Only input_ids has an explicit beam dimension. Other generation inputs
        # still have their original batch axis; repeat it rather than accidentally
        # flattening batch and sequence. Reuse the same expansion as sampling.
        _, model_kwargs = self._expand_inputs_for_generation(
            expand_size=num_beams,
            is_encoder_decoder=self.config.is_encoder_decoder,
            **model_kwargs,
        )

        model_kwargs = self.prepare_inputs_for_generation(
            flatten_beam_dim(input_ids),
            max_length=max_length,
            pad_token_id=pad_token_id,
            starts=None,
            **model_kwargs,
        )

        state = BeamSearchState(
            cur_len=cur_len,
            running_sequences=running_sequences,
            running_scores=running_scores,
            sequences=sequences,
            scores=scores,
            is_sent_finished=is_sent_finished,
            model_kwargs=model_kwargs,
        )

        def beam_search_cond_fn(state):
            """Check if beam search should continue.

            Returns True if generation should continue, considering:
            - Whether max_length has been reached
            - Whether all beams have finished (if early_stopping=True)
            - Whether the best running beam could potentially beat finished beams
            """
            not_max_length_yet = state.cur_len < max_length

            if early_stopping == "never" and length_penalty > 0.0:
                best_running_score = state.running_scores[:, :1] / ((max_length - decoder_prompt_len) ** length_penalty)
            else:
                denom = jnp.maximum(state.cur_len - decoder_prompt_len, 1)
                best_running_score = state.running_scores[:, :1] / (denom**length_penalty)

            worst_finished_score = jnp.where(
                state.is_sent_finished,
                jnp.min(state.scores, axis=1, keepdims=True),
                np.array(-1.0e7),
            )
            improvement_still_possible = jnp.any(best_running_score > worst_finished_score)

            still_open_beam = ~(jnp.all(state.is_sent_finished) & (early_stopping is True))

            return not_max_length_yet & still_open_beam & improvement_still_possible

        def beam_search_body_fn(state, input_ids_length=1):
            """Perform one step of beam search decoding.

            Runs the model for all beams, computes log probabilities, selects
            top 2*num_beams candidates, then narrows to num_beams best running
            sequences while tracking finished sequences separately.

            Args:
                state: Current BeamSearchState.
                input_ids_length: Length of input tokens to process (for prefill).

            Returns:
                Updated BeamSearchState with next token predictions.
            """

            input_token = flatten_beam_dim(
                lax.dynamic_slice(
                    state.running_sequences,
                    (0, 0, state.cur_len - input_ids_length),
                    (batch_size, num_beams, input_ids_length),
                )
            )
            model_outputs = self._call_generation_model_step(model, input_token, state.model_kwargs)

            logits = unflatten_beam_dim(model_outputs.logits[:, -1], batch_size, num_beams)
            cache = jax.tree_util.tree_map(
                lambda tensor: unflatten_beam_dim(tensor, batch_size, num_beams),
                model_outputs.past_key_values,
            )

            logits = self._adapt_logits_for_beam_search(logits)

            log_probs = jax.nn.log_softmax(logits)
            log_probs = logits_processor(
                flatten_beam_dim(state.running_sequences),
                flatten_beam_dim(log_probs),
                state.cur_len,
            )
            log_probs = unflatten_beam_dim(log_probs, batch_size, num_beams)
            log_probs = log_probs + jnp.expand_dims(state.running_scores, axis=2)
            vocab_size = log_probs.shape[2]
            log_probs = log_probs.reshape((batch_size, num_beams * vocab_size))

            beams_to_keep = 2 * num_beams
            topk_log_probs, topk_indices = lax.top_k(log_probs, k=beams_to_keep)
            topk_beam_indices = topk_indices // vocab_size
            topk_running_sequences = gather_beams(state.running_sequences, topk_beam_indices, batch_size, beams_to_keep)
            topk_ids = jnp.expand_dims(topk_indices % vocab_size, axis=2)
            topk_sequences = lax.dynamic_update_slice(topk_running_sequences, topk_ids, (0, 0, state.cur_len))
            if eos_token_id is None:
                did_topk_just_finished = jnp.zeros_like(topk_sequences[:, :, state.cur_len], dtype=jnp.bool_)
            else:
                did_topk_just_finished = jnp.isin(topk_sequences[:, :, state.cur_len], eos_token_id)
            running_topk_log_probs = topk_log_probs + did_topk_just_finished * np.array(-1.0e7)

            next_topk_indices = lax.top_k(running_topk_log_probs, k=num_beams)[1]
            next_running_sequences, next_running_scores = gather_beams(
                [topk_sequences, running_topk_log_probs],
                next_topk_indices,
                batch_size,
                num_beams,
            )

            topk_log_probs = topk_log_probs / ((state.cur_len + 1 - decoder_prompt_len) ** length_penalty)
            beams_in_batch_are_full = jnp.broadcast_to(
                state.is_sent_finished.all(axis=-1, keepdims=True), did_topk_just_finished.shape
            ) & (early_stopping is True)
            add_penalty = ~did_topk_just_finished | beams_in_batch_are_full
            topk_log_probs += add_penalty * np.array(-1.0e7)

            merged_sequences = jnp.concatenate([state.sequences, topk_sequences], axis=1)
            merged_scores = jnp.concatenate([state.scores, topk_log_probs], axis=1)
            merged_is_sent_finished = jnp.concatenate([state.is_sent_finished, did_topk_just_finished], axis=1)
            topk_merged_indices = lax.top_k(merged_scores, k=num_beams)[1]
            next_sequences, next_scores, next_is_sent_finished = gather_beams(
                [merged_sequences, merged_scores, merged_is_sent_finished],
                topk_merged_indices,
                batch_size,
                num_beams,
            )

            next_running_indices = gather_beams(topk_beam_indices, next_topk_indices, batch_size, num_beams)
            next_cache = gather_beams(cache, next_running_indices, batch_size, num_beams)
            model_outputs["past_key_values"] = jax.tree_util.tree_map(lambda x: flatten_beam_dim(x), next_cache)
            next_model_kwargs = self.update_inputs_for_generation(model_outputs, state.model_kwargs)

            return BeamSearchState(
                cur_len=state.cur_len + 1,
                running_scores=next_running_scores,
                running_sequences=next_running_sequences,
                scores=next_scores,
                sequences=next_sequences,
                is_sent_finished=next_is_sent_finished,
                model_kwargs=next_model_kwargs,
            )

        state = partial(beam_search_body_fn, input_ids_length=input_ids.shape[-1])(state)

        if not trace:
            state = self._run_loop_in_debug(beam_search_cond_fn, beam_search_body_fn, state)
        else:
            state = lax.while_loop(beam_search_cond_fn, beam_search_body_fn, state)

        none_finished = jnp.any(state.is_sent_finished, axis=1)
        sequences = jnp.where(none_finished[:, None, None], state.sequences, state.running_sequences)
        scores = jnp.where(none_finished[:, None], state.scores, state.running_scores)

        sequences = flatten_beam_dim(sequences[:, :num_return_sequences, :])
        scores = flatten_beam_dim(scores[:, :num_return_sequences])

        return BeamSearchOutput(sequences=sequences, scores=scores)

    def resolve_esurge_attention(self, decoding_engine: str | None = None) -> tuple[bool, dict[str, tp.Any]]:
        """Validate an eSurge backend and resolve state-preserving graph updates.

        Args:
            decoding_engine: ``ring`` selects registered ``ring_paged`` attention;
                ``triton`` selects GPU unified attention. ``None``/``auto`` retain
                a configured explicit backend, otherwise use automatic selection.

        Returns:
            Whether the current graph is already compatible, and configuration
            updates for ``new_graphdef(recursive_update=True, ...)`` otherwise.
            The model and its configuration are never mutated.

        Raises:
            ValueError: If the backend is unknown, unavailable, unregistered, or
                incompatible with the model's cache family.
        """
        return self._esurge_target_attention(decoding_engine)

    def _esurge_target_attention(self, decoding_engine: str | None = None) -> tuple[bool, dict[str, tp.Any]]:
        """Resolve automatic attention or validate and preserve an explicit backend."""
        from easydel.inference.esurge.engine.bootstrap import normalize_decoding_engine
        from easydel.operations import OperationRegistry
        from easydel.operations.requirements import CacheType

        explicit_engine = normalize_decoding_engine(decoding_engine)
        text_config = self.config.get_text_config()
        if explicit_engine is None:
            # A nested None marker inherits the root selection, just like an
            # absent marker. Composite decoders consume the text configuration.
            configured_engine = getattr(text_config, "esurge_decoding_engine", None)
            if configured_engine is None:
                configured_engine = getattr(self.config, "esurge_decoding_engine", None)
            explicit_engine = normalize_decoding_engine(configured_engine)
        attn_mechanism = _normalize_attn_mechanism_value(
            getattr(text_config, "attn_mechanism", getattr(self.config, "attn_mechanism", None))
        )
        # ``ring`` has a paged execution path but retains historical transformer
        # allocation. Select its registered serving adapter, never a different
        # attention algorithm, so cache discovery also receives paged requirements.
        if explicit_engine is None and attn_mechanism in {"ring", "ring_paged"}:
            explicit_engine = "ring"
        if getattr(self, "esurge_cache_family", None) == "compressed_window":
            if explicit_engine is not None:
                raise ValueError(f"decoding_engine={explicit_engine!r} does not support compressed-window model caches")
            return True, {}
        backend = _resolve_backend_for_esurge(self.config)
        is_relative_bias = _detect_relative_bias_attention(self, text_config)
        has_mla_attention, has_non_mla_attention = _detect_mla_attention_mix(self, text_config)
        if explicit_engine is not None:
            if is_relative_bias:
                raise ValueError(f"decoding_engine={explicit_engine!r} does not support relative-bias attention")
            if explicit_engine == "triton" and backend != "gpu":
                raise ValueError("decoding_engine='triton' requires a GPU backend")
            if explicit_engine == "ring" and has_mla_attention:
                raise ValueError("decoding_engine='ring' does not support latent MLA model caches")
            target = "ring_paged" if explicit_engine == "ring" else "unified_attention"
            implementation = OperationRegistry.get(target)
            if implementation is None or not implementation.get_requirements().cache.supported & CacheType.RAGGED_PAGES:
                raise ValueError(f"decoding_engine={explicit_engine!r} requires registered paged attention {target!r}")
            fields = ("attn_mechanism", "decode_attn_mechanism", "mla_attn_mechanism")
            # Both the composite root and the decoder must match. A matching
            # graph with a missing/stale marker still needs rebuilding: otherwise
            # subsequent compatibility refreshes can silently change engines.
            # Unset decode overrides (and nested markers) inherit their parent.
            compatible = getattr(self.config, "esurge_decoding_engine", None) == explicit_engine and all(
                _normalize_attn_mechanism_value(getattr(config, "attn_mechanism", None)) == target
                and all(
                    _normalize_attn_mechanism_value(getattr(config, field, None)) in {None, target}
                    for field in fields[1:]
                )
                and getattr(config, "esurge_decoding_engine", None) in {None, explicit_engine}
                for config in (self.config, text_config)
            )
            return compatible, dict(
                recursive_update=True,
                esurge_decoding_engine=explicit_engine,
                **dict.fromkeys(fields, target),
            )
        _num_heads = getattr(text_config, "num_attention_heads", 0) or 0
        _mla_kernel_ok = int(_num_heads) > 0
        is_mla_model = has_mla_attention and _mla_kernel_ok
        if is_relative_bias:
            compatible = attn_mechanism == "relative_bias_ragged_page_attention"
            target_attn = "relative_bias_ragged_page_attention"
        elif is_mla_model:
            compatible = attn_mechanism in {
                "multi_latent_ragged_page_attention_v1",
                "multi_latent_ragged_page_attention_v2",
            }
            if backend == "gpu":
                compatible = compatible or attn_mechanism in {
                    "unified_attention",
                    "paged_flash_attention",
                }
            target_attn = "multi_latent_ragged_page_attention_v2"
        elif backend == "tpu":
            compatible = attn_mechanism in [
                "ragged_page_attention_v2",
                "ragged_page_attention_v3",
            ]
            target_attn = "ragged_page_attention_v3"
        elif backend == "gpu":
            compatible = attn_mechanism in [
                "ragged_page_attention_v2",
                "ragged_page_attention_v3",
                "unified_attention",
                "paged_flash_attention",
            ]
            target_attn = "unified_attention"
        else:
            # Unified/paged-flash kernels are not available on non-GPU backends.
            compatible = attn_mechanism in [
                "ragged_page_attention_v2",
                "ragged_page_attention_v3",
            ]
            target_attn = "ragged_page_attention_v3"

        update_kwargs: dict[str, tp.Any] = dict(attn_mechanism=target_attn, recursive_update=True)
        if is_relative_bias:
            update_kwargs["decode_attn_mechanism"] = target_attn
        elif is_mla_model:
            if not compatible and has_non_mla_attention:
                logger.warning(
                    "Detected mixed MLA and non-MLA full-attention layers, forcing all inference layers to %s.",
                    target_attn,
                )
            update_kwargs["decode_attn_mechanism"] = target_attn
            update_kwargs["mla_attn_mechanism"] = target_attn
        return compatible, update_kwargs

    def _esurge_graphdef_from_graphdef(self, gdef, decoding_engine: str | None = None):
        """Return ``gdef`` unchanged when compatible, otherwise retarget attention."""
        compatible, update_kwargs = self._esurge_target_attention(decoding_engine)
        return gdef if compatible else self.new_graphdef(**update_kwargs)

    def get_esurge_graphdef(self, decoding_engine: str | None = None):
        """Return a graph for a validated backend without changing model state.

        Args:
            decoding_engine: ``ring``, ``triton``, ``auto`` or ``None``; see
                :meth:`resolve_esurge_attention` for validation and defaults.

        Returns:
            The existing graph or a graph with the selected paged attention.
        """
        return self._esurge_graphdef_from_graphdef(self.graphdef, decoding_engine)

    def get_esurge_compatible_model(self, decoding_engine: str | None = None):
        """Return a validated serving model sharing the original parameters/state.

        Args:
            decoding_engine: ``ring``, ``triton``, ``auto`` or ``None``; see
                :meth:`resolve_esurge_attention` for validation and defaults.

        Returns:
            This model if compatible, otherwise a model with an updated graph.
        """
        compatible, update_kwargs = self._esurge_target_attention(decoding_engine)
        if compatible:
            return self
        compat_graphdef = self.new_graphdef(**update_kwargs)
        return self.merge_module(compat_graphdef, self.graphstate, self.graphother)

    @property
    def esurge_graphdef(self):
        """Returns a graph definition compatible with eSurge inference engine.

        eSurge requires models to use paged attention mechanisms compatible with its
        continuous-batching KV cache (including ragged, unified and paged ring).
        If the current model uses a different attention mechanism, this property
        creates a new graph definition with a backend-compatible mechanism
        (ragged v3 on TPU/CPU-like backends, unified attention on GPU). Explicit
        ring/triton selections are validated and retained instead of substituted;
        ``ring`` uses its registered ``ring_paged`` allocation adapter. Use
        :meth:`get_esurge_graphdef` to select a backend for this call.

        Returns:
            spx.GraphDef: Graph definition with eSurge-compatible attention mechanism.

        Note:
            This creates only the graph structure, not a complete model. Use
            `esurge_compatible_model` if you need a full model instance.

        Example:
            >>> gdef = model.esurge_graphdef
            >>> # Use gdef for creating eSurge-compatible model instances
        """
        return self._esurge_graphdef_from_graphdef(self.graphdef)

    @property
    def esurge_compatible_model(self):
        """Returns a model instance compatible with eSurge inference engine.

        eSurge requires models to use paged attention mechanisms compatible with its
        continuous-batching KV cache (including ragged, unified and paged ring).
        If the current model uses a different attention mechanism, this property
        returns a new model instance with a backend-compatible mechanism while
        preserving all parameters and state. Explicit selections are validated and
        retained; :meth:`get_esurge_compatible_model` also accepts a per-call
        ``decoding_engine`` without mutating the original configuration.

        Returns:
            Self: Model instance with eSurge-compatible attention mechanism.

        Note:
            If the model already uses a compatible attention mechanism, returns self.
            Otherwise, builds a new graph definition with a backend-compatible
            mechanism and
            merges the existing parameters/state, leaving the original model unchanged.

        Example:
            >>> # Get eSurge-compatible version of model
            >>> esurge_model = model.esurge_compatible_model
            >>> # Now safe to use with eSurge inference
            >>> outputs = esurge_model.esurge_generate("Hello world")
        """
        return EasyGenerationMixin.get_esurge_compatible_model(self)

    @staticmethod
    def _esurge_engine_has_model_state(engine) -> bool:
        """Check whether an engine still has runner model state attached.

        Args:
            engine: A cached eSurge engine instance.

        Returns:
            bool: ``True`` when ``engine.runner.model`` is still bound.
        """
        try:
            return getattr(getattr(engine, "runner", None), "model", None) is not None
        except Exception:
            return False

    @staticmethod
    def _esurge_engine_graphdef(engine):
        """Return the graphdef already attached to a cached eSurge engine, if available.

        Args:
            engine: A cached eSurge engine instance.

        Returns:
            spx.GraphDef | None: The graphdef bound to the engine's executor
            manager, or ``None`` when the attribute chain is incomplete.
        """
        try:
            return getattr(getattr(engine, "runner", None), "executor_manager", None).graphdef
        except Exception:
            return None

    @staticmethod
    def _graphdef_layout_fingerprint(graphdef) -> int | None:
        """Return a stable fingerprint for an SpecTrax graph layout when possible.

        Used to detect when a cached eSurge engine's graph layout has drifted
        from the live model's layout and a re-bind is required.

        Args:
            graphdef: SpecTrax graph definition to fingerprint.

        Returns:
            int | None: A stable hash for the layout, or ``None`` when the
            graphdef does not expose enough information to compute one.
        """
        if graphdef is None:
            return None
        try:
            return hash(graphdef)
        except Exception:
            return None

    @staticmethod
    def _esurge_engine_source_graphdef_fingerprint(engine) -> int | None:
        """Return the cached source-graph fingerprint associated with an engine.

        Args:
            engine: A cached eSurge engine.

        Returns:
            int | None: The fingerprint stamped onto the engine by a previous
            weight-refresh call, or ``None`` when absent.
        """
        try:
            return getattr(engine, "_easydel_source_graphdef_fingerprint", None)
        except Exception:
            return None

    @staticmethod
    def _esurge_engine_source_layout_signature(engine) -> str | None:
        """Return the cached source-layout signature associated with an engine.

        Args:
            engine: A cached eSurge engine.

        Returns:
            str | None: The layout signature stamped onto the engine by a
            previous weight-refresh call, or ``None`` when absent.
        """
        try:
            return getattr(engine, "_easydel_source_layout_signature", None)
        except Exception:
            return None

    def _source_layout_signature_for_esurge_metadata(self) -> str | None:
        """Return a stable, cheap layout signature for cached eSurge refreshes.

        Raw ``graphdef`` hashes can differ across equivalent reconstructed
        model objects in long training loops. This second signature captures
        the aspects of model layout we care about for safe graphdef reuse:
        wrapper delegation, LoRA enablement, default trainable selector, and
        config shape.

        Returns:
            str | None: A hex md5 digest summarising the relevant layout
            information, or ``None`` when fingerprinting fails.
        """
        payload: dict[str, tp.Any] = {
            "model_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "delegates_esurge_graphdef": type(self).__dict__.get("esurge_graphdef") is not None,
        }

        try:
            trainable_selector = self.trainable_selector
        except Exception:
            trainable_selector = None
        if trainable_selector is not None:
            payload["trainable_selector"] = repr(trainable_selector)

        try:
            payload["lora_is_enabled"] = bool(self.lora_is_enabled)
        except Exception:
            pass

        config_dict = None
        try:
            config = self.config
        except Exception:
            config = None
        if config is not None:
            try:
                config_dict = config.to_dict()
            except Exception:
                try:
                    config_dict = {
                        key: value
                        for key, value in vars(config).items()
                        if not key.startswith("_") and not callable(value)
                    }
                except Exception:
                    config_dict = None
        if config_dict is not None:
            payload["config"] = config_dict

        try:
            serialized = pprint.pformat(payload, sort_dicts=True).encode("utf-8")
            return hashlib.md5(serialized).hexdigest()
        except Exception:
            return None

    @staticmethod
    def _normalize_esurge_cache_value(value):
        """Normalize cache-key values so equivalent processor instances hash alike.

        Recursively coerces tokenizers, processors and similar objects to a
        small dict carrying their type + ``name_or_path`` so that two
        distinct-but-equivalent processor instances produce the same engine
        cache key.

        Args:
            value: Arbitrary cache-key value (scalar, container, or tokenizer/
                processor instance).

        Returns:
            Any: A hashable, structurally-equivalent representation of
            ``value``.
        """
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        if isinstance(value, tuple):
            return tuple(EasyGenerationMixin._normalize_esurge_cache_value(v) for v in value)
        if isinstance(value, list):
            return [EasyGenerationMixin._normalize_esurge_cache_value(v) for v in value]
        if isinstance(value, dict):
            return {k: EasyGenerationMixin._normalize_esurge_cache_value(v) for k, v in value.items()}

        normalized = {"type": f"{type(value).__module__}.{type(value).__qualname__}"}
        try:
            name_or_path = getattr(value, "name_or_path", None)
        except Exception:
            name_or_path = None
        if isinstance(name_or_path, str) and name_or_path:
            normalized["name_or_path"] = name_or_path

        try:
            nested_tokenizer = getattr(value, "tokenizer", None)
        except Exception:
            nested_tokenizer = None
        if nested_tokenizer is not None and nested_tokenizer is not value:
            normalized["tokenizer"] = EasyGenerationMixin._normalize_esurge_cache_value(nested_tokenizer)

        return normalized

    @staticmethod
    def _sync_esurge_processor_references(engine, processor_or_tokenizer) -> None:
        """Keep cached engine processor/tokenizer refs aligned with the current caller.

        Args:
            engine: Cached eSurge engine to update.
            processor_or_tokenizer: New processor (or tokenizer) to mirror
                onto the engine's ``processor`` / ``tokenizer`` attributes.
                String identifiers and ``None`` are ignored.
        """
        if processor_or_tokenizer is None or isinstance(processor_or_tokenizer, str):
            return
        try:
            engine.processor = processor_or_tokenizer
        except Exception:
            pass
        try:
            nested_tokenizer = getattr(processor_or_tokenizer, "tokenizer", None)
        except Exception:
            nested_tokenizer = None
        tokenizer_obj = nested_tokenizer if nested_tokenizer is not None else processor_or_tokenizer
        try:
            engine.tokenizer = tokenizer_obj
        except Exception:
            pass

    def _remember_esurge_engine_source_graphdef(self, engine, graphdef) -> None:
        """Remember which source-model graph layout a cached engine matches.

        Stamps the engine with the model's current graphdef fingerprint and
        layout signature so the next refresh can detect drift and decide
        whether the cached graphdef may be reused.

        Args:
            engine: Cached eSurge engine to annotate.
            graphdef: Source graph definition that produced ``engine``.
        """
        fingerprint = self._graphdef_layout_fingerprint(graphdef)
        layout_signature = self._source_layout_signature_for_esurge_metadata()
        if fingerprint is None and layout_signature is None:
            return
        try:
            if fingerprint is not None:
                engine._easydel_source_graphdef_fingerprint = fingerprint
            if layout_signature is not None:
                engine._easydel_source_layout_signature = layout_signature
        except Exception:
            return

    def _maybe_source_graphdef_for_esurge_metadata(self):
        """Best-effort source graphdef for cache metadata.

        Lightweight EasyGenerationMixin users are not required to expose a
        ``graphdef`` property, so fingerprint bookkeeping must stay
        optional. Failures are swallowed and reported as ``None``.

        Returns:
            spx.GraphDef | None: ``self.graphdef`` if available, otherwise
            ``None``.
        """
        try:
            return self.graphdef
        except Exception:
            return None

    def _refresh_esurge_engine_weights(self, engine, *, restart_scheduler: bool = True) -> None:
        """Refresh cached engine weights while tolerating older adapter signatures.

        Inspects the engine's ``update_model_weights`` signature so callers
        can pass ``restart_scheduler`` and the active graphdef when they are
        accepted, and falls back gracefully when they are not. Also rewires
        the engine's source-graphdef fingerprint after a successful refresh.

        Args:
            engine: Cached eSurge engine to refresh.
            restart_scheduler: Whether to also restart the engine's
                scheduler after the weight update (forwarded when accepted
                by the engine).
        """
        update_model_weights = engine.update_model_weights
        update_kwargs: dict[str, tp.Any] = {}

        try:
            params = inspect.signature(update_model_weights).parameters
        except (TypeError, ValueError):
            params = {}

        accepts_var_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())
        if accepts_var_kwargs or "restart_scheduler" in params:
            update_kwargs["restart_scheduler"] = restart_scheduler
        current_source_graphdef = None
        current_source_graphdef_fingerprint = None
        current_source_layout_signature = self._source_layout_signature_for_esurge_metadata()
        bridge = getattr(engine, "_easydel_inference_sharding_bridge", None)
        if bridge is not None:
            current_source_graphdef = self._maybe_source_graphdef_for_esurge_metadata()
            current_source_graphdef_fingerprint = self._graphdef_layout_fingerprint(current_source_graphdef)
            cached_source_graphdef_fingerprint = self._esurge_engine_source_graphdef_fingerprint(engine)
            cached_source_layout_signature = self._esurge_engine_source_layout_signature(engine)
            layout_unchanged = (
                current_source_graphdef_fingerprint is not None
                and cached_source_graphdef_fingerprint == current_source_graphdef_fingerprint
            ) or (
                current_source_layout_signature is not None
                and cached_source_layout_signature == current_source_layout_signature
            )
            if not layout_unchanged and (
                cached_source_graphdef_fingerprint is not None or cached_source_layout_signature is not None
            ):
                from ._inference_sharding import InferenceShardingBridge

                bridge = InferenceShardingBridge(
                    self,
                    sharding_axis_dims=bridge.sharding_axis_dims,
                    sharding_dcn_axis_dims=bridge.sharding_dcn_axis_dims,
                    decoding_engine=bridge.decoding_engine,
                )
                engine._easydel_inference_sharding_bridge = bridge

            if accepts_var_kwargs or {"graphdef", "graphstate", "graphother"}.issubset(params):
                infer_graphdef, infer_graphstate, infer_graphother = bridge.transfer_components(self)
                update_kwargs["graphdef"] = infer_graphdef
                update_kwargs["graphstate"] = infer_graphstate
                update_kwargs["graphother"] = infer_graphother
                update_model_weights(None, **update_kwargs)
            else:
                update_model_weights(bridge.build_inference_model(self), **update_kwargs)
            if current_source_graphdef_fingerprint is not None or current_source_layout_signature is not None:
                self._remember_esurge_engine_source_graphdef(engine, current_source_graphdef)
            return

        if accepts_var_kwargs or "graphdef" in params:
            current_source_graphdef = self._maybe_source_graphdef_for_esurge_metadata()
            current_source_graphdef_fingerprint = self._graphdef_layout_fingerprint(current_source_graphdef)
            cached_source_graphdef_fingerprint = self._esurge_engine_source_graphdef_fingerprint(engine)
            cached_source_layout_signature = self._esurge_engine_source_layout_signature(engine)
            graphdef = self._esurge_engine_graphdef(engine)
            if graphdef is not None and (
                (
                    current_source_graphdef_fingerprint is not None
                    and cached_source_graphdef_fingerprint == current_source_graphdef_fingerprint
                )
                or (
                    current_source_layout_signature is not None
                    and cached_source_layout_signature == current_source_layout_signature
                )
            ):
                update_kwargs["graphdef"] = graphdef

        update_model_weights(self, **update_kwargs)
        if current_source_graphdef_fingerprint is not None or current_source_layout_signature is not None:
            self._remember_esurge_engine_source_graphdef(engine, current_source_graphdef)

    def _esurge_cache_scope(self) -> str:
        """Return a stable cache scope for this model instance.

        eSurge cache entries should remain stable across repeated
        `EasyDeLState.model` reconstructions while still separating logically
        distinct model lineages. Training loops often rebuild module objects
        from the same graphdef/state, so using `id(self)` causes unnecessary
        engine churn and repeated recompilation.
        """
        try:
            return self._esurge_cache_scope_key
        except AttributeError:
            pass

        # The scope identifies model lineage, not architecture: two independently
        # loaded models with identical configs must never share an engine. State
        # reconstructions propagate this token through EasyDeLState.model.
        scope = f"esurge-{uuid.uuid4().hex}"
        object.__setattr__(self, "_esurge_cache_scope_key", scope)
        return scope

    def pause_esurge(
        self,
        engine_id: str | None = None,
        *,
        release_model_state: bool = False,
        clear_compiled_cache: bool = False,
    ) -> None:
        """Pause eSurge engine(s) for this model.

        Pauses the background scheduler of eSurge engines without clearing queued state.
        This is useful for temporarily freeing resources while keeping the engine ready
        for quick resumption.

        Args:
            engine_id: Optional specific engine cache key to pause. If None, pauses all
                engines associated with this model.
            release_model_state: When True, also drops engine-held model state
                references to free memory.
            clear_compiled_cache: Whether to clear compiled engine caches when
                releasing model state.

        Example:
            >>> # Pause all engines for this model
            >>> model.pause_esurge()
            >>>
            >>> # Later, generate will auto-resume
            >>> outputs = model.esurge_generate("prompt")  # Auto-resumes!
        """
        model_hash = self._esurge_cache_scope()

        if engine_id is not None:
            if engine_id in _ESURGE_MAP_CACHE:
                eng = _ESURGE_MAP_CACHE[engine_id]
                eng.pause()
                if release_model_state and hasattr(eng, "release_model_state"):
                    eng.release_model_state(clear_compiled_cache=clear_compiled_cache)
                if not getattr(eng, "silent_mode", False):
                    logger.info(f"Paused eSurge engine: {engine_id}")
            else:
                logger.warning(f"Engine not found: {engine_id}")
        else:
            paused_count = 0
            should_log = False
            for cache_key, engine in _ESURGE_MAP_CACHE.items():
                if cache_key.startswith(f"{model_hash}-"):
                    engine.pause()
                    if release_model_state and hasattr(engine, "release_model_state"):
                        engine.release_model_state(clear_compiled_cache=clear_compiled_cache)
                    paused_count += 1
                    should_log = should_log or not getattr(engine, "silent_mode", False)
            if paused_count > 0:
                if should_log:
                    logger.info(f"Paused {paused_count} eSurge engine(s) for this model")
            else:
                logger.info("No eSurge engines found to pause for this model")

    def resume_esurge(self, engine_id: str | None = None) -> None:
        """Resume paused eSurge engine(s) for this model.

        Resumes the background scheduler of paused eSurge engines, making them
        ready to process generation requests again.

        Args:
            engine_id: Optional specific engine cache key to resume. If None, resumes all
                engines associated with this model.

        Example:
            >>> # Pause engines to free resources
            >>> model.pause_esurge()
            >>>
            >>> # Manually resume when needed
            >>> model.resume_esurge()
            >>> outputs = model.esurge_generate("prompt")
        """
        model_hash = self._esurge_cache_scope()

        if engine_id is not None:
            if engine_id in _ESURGE_MAP_CACHE:
                eng = _ESURGE_MAP_CACHE[engine_id]
                if not self._esurge_engine_has_model_state(eng):
                    self._refresh_esurge_engine_weights(eng, restart_scheduler=False)
                eng.resume()
                if not getattr(eng, "silent_mode", False):
                    logger.info(f"Resumed eSurge engine: {engine_id}")
            else:
                logger.warning(f"Engine not found: {engine_id}")
        else:
            resumed_count = 0
            should_log = False
            for cache_key, engine in _ESURGE_MAP_CACHE.items():
                if cache_key.startswith(f"{model_hash}-"):
                    if not self._esurge_engine_has_model_state(engine):
                        self._refresh_esurge_engine_weights(engine, restart_scheduler=False)
                    engine.resume()
                    resumed_count += 1
                    should_log = should_log or not getattr(engine, "silent_mode", False)
            if resumed_count > 0:
                if should_log:
                    logger.info(f"Resumed {resumed_count} eSurge engine(s) for this model")
            else:
                logger.info("No eSurge engines found to resume for this model")

    def list_esurge_engines(self) -> list[dict]:
        """List all cached eSurge engines for this model.

        Returns a list of dictionaries containing information about each cached engine,
        including its status (running/paused), number of requests, and configuration hash.

        Returns:
            List of dicts with engine information:
                - cache_key: The cache key for this engine
                - paused: Whether the engine is paused
                - running_requests: Number of currently running requests
                - pending_requests: Number of pending requests
                - max_num_seqs: Maximum concurrent sequences

        Example:
            >>> engines = model.list_esurge_engines()
            >>> for engine in engines:
            ...     print(f"Engine {engine['cache_key']}: "
            ...           f"Paused={engine['paused']}, "
            ...           f"Running={engine['running_requests']}")
        """
        model_hash = self._esurge_cache_scope()
        engines_info = []

        for cache_key, engine in _ESURGE_MAP_CACHE.items():
            if cache_key.startswith(f"{model_hash}-"):
                info = {
                    "cache_key": cache_key,
                    "paused": getattr(engine, "_paused", False),
                    "running_requests": getattr(engine, "num_running_requests", 0),
                    "pending_requests": getattr(engine, "num_pending_requests", 0),
                    "max_num_seqs": getattr(engine, "max_num_seqs", None),
                }
                engines_info.append(info)

        return engines_info

    def get_relevant_esurge(
        self,
        tokenizer: str | PreTrainedTokenizerBase | None = None,
        max_num_seqs: int | None = None,
    ):
        """Retrieves a relevant eSurge engine instance from the cache.

        This method searches for an existing eSurge engine in the cache that matches
        the current model. If tokenizer or max_num_seqs are None, it returns the most
        recently created engine for this model. If no engine exists and parameters are
        missing, it uses sensible defaults.

        Args:
            tokenizer: Optional tokenizer path or instance. If None, retrieves from
                the most recent cached engine for this model.
            max_num_seqs: Optional maximum number of concurrent sequences. If None,
                uses value from cached engine or defaults to 32 if no cache exists.

        Returns:
            eSurge engine instance if found in cache, None otherwise.

        Example:
            >>> # Try to get existing engine with default params
            >>> engine = model.get_relevant_esurge()
            >>> if engine:
            ...     outputs = engine.generate("Hello world")
            >>>
            >>> # Get engine with specific tokenizer
            >>> engine = model.get_relevant_esurge(tokenizer="gpt2")
        """
        model_hash = self._esurge_cache_scope()

        # Search for any cached engine matching this model
        matching_engines = []
        for cache_key, engine in _ESURGE_MAP_CACHE.items():
            if cache_key.startswith(f"{model_hash}-"):
                matching_engines.append(engine)

        if not matching_engines:
            return None

        # If tokenizer and max_num_seqs are both provided, try exact match
        if tokenizer is not None and max_num_seqs is not None:
            # Try to find exact match based on parameters
            for engine in matching_engines:
                if hasattr(engine, "tokenizer") and getattr(engine, "max_num_seqs", None) == max_num_seqs:
                    return engine

        # Return the most recently added engine (last in cache)
        return matching_engines[-1]

    def get_esurge(
        self,
        tokenizer: str | PreTrainedTokenizerBase | None = None,
        max_model_len: int | None = None,
        min_input_pad: int | None = None,
        max_num_seqs: int | None = None,
        max_num_batched_tokens: int | None = None,
        hbm_utilization: float | None = None,
        page_size: int | None = None,
        max_cache_tokens: int | None = None,
        enable_prefix_caching: bool | None = None,
        runner_verbose: bool | None = None,
        decode_truncated_prompt: bool | None = None,
        destroy_pages_on_pause: bool | None = None,
        silent_mode: bool | None = None,
        max_num_seq_buckets: list[int] | None = None,
        data_parallelism_axis: str | None = None,
        sharding_axis_dims: collections.abc.Sequence[int] | str | None = None,
        sharding_dcn_axis_dims: collections.abc.Sequence[int] | str | None = None,
        recurrent_prefix_snapshots: int | None = None,
        decode_prefix_snapshots: bool | None = None,
        snapshot_aware_routing: bool | None = None,
        dp_admission_hold: int | None = None,
        async_scheduling: bool | None = None,
        overlap_execution: bool | None = None,
        distributed: dict[str, tp.Any] | tp.Any | None = None,
    ):
        """Gets or creates an eSurge engine with the specified parameters.

        This method intelligently retrieves an existing cached engine or creates a new one.
        For any parameter that is None, it will:
        1. Try to retrieve the value from a cached engine
        2. If no cached engine exists, use sensible defaults
        3. Only require tokenizer if no cached engine is available

        Args:
            tokenizer: Tokenizer path or instance. If None, retrieves from cached engine.
                Required only if no cached engine exists.
            max_model_len: Maximum sequence length. Defaults to model's max position embeddings.
            min_input_pad: Minimum padding for input sequences. Defaults to 16.
            max_num_seqs: Maximum number of concurrent sequences. Defaults to 32.
            max_num_batched_tokens: Maximum tokens per batch. Defaults to None.
            hbm_utilization: Fraction of HBM to use for KV cache. Defaults to 0.85.
            page_size: Size of memory pages for paged attention. Defaults to 128.
            max_cache_tokens: Optional hard ceiling on the total KV-cache token
                capacity. The page pool is sized to ``min(hbm_utilization-derived,
                this)`` so a generous ``hbm_utilization`` cannot create (e.g.) a
                1M-token cache. ``None`` (default) keeps pure HBM sizing.
            enable_prefix_caching: Enable prefix caching. Defaults to True.
            runner_verbose: Enable verbose logging. Defaults to False.
            decode_truncated_prompt: Decode truncated prompts. Defaults to True.
            destroy_pages_on_pause: Free memory on pause. Defaults to True.
            max_num_seq_buckets: Optional explicit sequence-capacity buckets for runner compilation.
            data_parallelism_axis: Mesh axis name used by eSurge for KV-page data parallelism. Defaults to "dp".
            sharding_axis_dims: Optional inference-only sharding axis dimensions in
                ``(pp, dp, fsdp, ep, tp, sp)`` order (e.g. ``(1, -1, 1, 1, 4, 1)`` or ``"1,-1,1,1,8,1"``).
                When set and different from the model's mesh, eSurge runs on this mesh without mutating
                the source model's config or training buffers.
            sharding_dcn_axis_dims: Optional inference-only DCN sharding axis dimensions paired with
                ``sharding_axis_dims``.
            recurrent_prefix_snapshots: Optional per-rank recurrent-state prefix snapshot slots for hybrid
                linear-attention/SSM models. Defaults to cached engine or 16.
            decode_prefix_snapshots: Optional flag enabling rolling recurrent-state snapshots during decode
                so multi-turn follow-up prompts reuse prior assistant turns without re-prefill. Defaults to
                cached engine or False.
            snapshot_aware_routing: Optional flag routing new DP requests to the rank holding the longest
                prefix hit with a ready recurrent snapshot. Defaults to cached engine or False.
            dp_admission_hold: Optional data-parallel admission alignment window in scheduler steps
                (0 disables holding). Defaults to cached engine or 64.
            async_scheduling: Enable eSurge async scheduler token sampling. Defaults to the cached engine or True.
            overlap_execution: Enable eSurge double-buffered execution overlap. Defaults to the cached engine or True.

        Returns:
            eSurge engine instance, either from cache or newly created.

        Raises:
            ValueError: If tokenizer is required but not provided and no cached engine exists.

        Example:
            >>> # First call with tokenizer (creates new engine)
            >>> engine = model.get_esurge(tokenizer="meta-llama/Llama-2-7b-hf")
            >>>
            >>> # Subsequent calls without parameters (reuses cached engine)
            >>> engine = model.get_esurge()
            >>>
            >>> # Override specific parameters
            >>> engine = model.get_esurge(max_num_seqs=128)
        """
        # Check if all configurable parameters are None (user wants cached engine)
        all_none = all(
            param is None
            for param in [
                tokenizer,
                max_model_len,
                min_input_pad,
                max_num_seqs,
                max_num_seq_buckets,
                max_num_batched_tokens,
                hbm_utilization,
                page_size,
                max_cache_tokens,
                enable_prefix_caching,
                data_parallelism_axis,
                sharding_axis_dims,
                sharding_dcn_axis_dims,
                recurrent_prefix_snapshots,
                decode_prefix_snapshots,
                snapshot_aware_routing,
                dp_admission_hold,
                async_scheduling,
                overlap_execution,
                distributed,
                runner_verbose,
                decode_truncated_prompt,
                destroy_pages_on_pause,
                silent_mode,
            ]
        )

        # If all params are None, try to return cached engine directly
        if all_none:
            cached_engine = self.get_relevant_esurge()
            if cached_engine is not None:
                if not self._esurge_engine_has_model_state(cached_engine):
                    self._refresh_esurge_engine_weights(cached_engine, restart_scheduler=False)
                if hasattr(cached_engine, "_paused") and cached_engine._paused:
                    if not getattr(cached_engine, "silent_mode", False):
                        logger.info("Auto-resuming paused eSurge engine")
                    cached_engine.resume()
                return cached_engine
            # No cache exists, will use defaults below

        if max_model_len is None:
            max_model_len = self.config.granted_freq_max_position_embedding

        # Try to get a relevant cached engine if any parameter is None
        any_none = any(
            param is None
            for param in [
                tokenizer,
                min_input_pad,
                max_num_seqs,
                max_num_seq_buckets,
                max_num_batched_tokens,
                hbm_utilization,
                page_size,
                max_cache_tokens,
                enable_prefix_caching,
                data_parallelism_axis,
                sharding_axis_dims,
                sharding_dcn_axis_dims,
                recurrent_prefix_snapshots,
                decode_prefix_snapshots,
                snapshot_aware_routing,
                dp_admission_hold,
                async_scheduling,
                overlap_execution,
                distributed,
                runner_verbose,
                decode_truncated_prompt,
                destroy_pages_on_pause,
                silent_mode,
            ]
        )

        cached_engine = None
        if any_none:
            cached_engine = self.get_relevant_esurge(tokenizer=tokenizer, max_num_seqs=max_num_seqs)

        if tokenizer is None:
            if cached_engine is not None:
                tokenizer = cached_engine.tokenizer
            else:
                raise ValueError(
                    "tokenizer is required when no cached eSurge engine exists. "
                    "Either provide a tokenizer or create an engine first by calling get_esurge with a tokenizer."
                )

        # Set defaults for other parameters (inherit from the cached engine's
        # sectioned configs when present).
        cached_runtime = getattr(cached_engine, "runtime_config", None)
        cached_cache = getattr(cached_engine, "cache_config", None)
        cached_context = getattr(cached_engine, "context_config", None)
        cached_parsing = getattr(cached_engine, "parsing_config", None)
        cached_bridge = getattr(cached_engine, "_easydel_inference_sharding_bridge", None)
        if min_input_pad is None:
            min_input_pad = cached_runtime.min_input_pad if cached_runtime else 16
        max_num_seqs_was_none = max_num_seqs is None
        if max_num_seqs is None:
            max_num_seqs = cached_runtime.max_num_seqs if cached_runtime else 32
        if max_num_seq_buckets is None:
            # Only inherit cached buckets when max_num_seqs was also inherited.
            # If max_num_seqs was explicitly provided by caller, let eSurgeRunner
            # recompute buckets from that explicit capacity.
            if max_num_seqs_was_none and cached_engine and hasattr(cached_engine, "runner"):
                cached_buckets = getattr(cached_engine.runner, "max_num_seq_buckets", None)
                if cached_buckets is not None:
                    max_num_seq_buckets = [int(v) for v in cached_buckets]
        if max_num_batched_tokens is None:
            max_num_batched_tokens = cached_runtime.max_num_batched_tokens if cached_runtime else None
        if hbm_utilization is None:
            hbm_utilization = cached_cache.hbm_utilization if cached_cache else 0.85
        if page_size is None:
            page_size = cached_cache.page_size if cached_cache else 128
        if max_cache_tokens is None and cached_cache is not None:
            max_cache_tokens = cached_cache.max_cache_tokens
        if enable_prefix_caching is None:
            enable_prefix_caching = cached_cache.enable_prefix_caching if cached_cache else True
        if recurrent_prefix_snapshots is None:
            recurrent_prefix_snapshots = (
                int(getattr(cached_cache, "recurrent_prefix_snapshots", 16)) if cached_cache else 16
            )
        else:
            recurrent_prefix_snapshots = int(recurrent_prefix_snapshots)
        if decode_prefix_snapshots is None:
            decode_prefix_snapshots = (
                bool(getattr(cached_cache, "decode_prefix_snapshots", False)) if cached_cache else False
            )
        else:
            decode_prefix_snapshots = bool(decode_prefix_snapshots)
        if snapshot_aware_routing is None:
            snapshot_aware_routing = (
                bool(getattr(cached_cache, "snapshot_aware_routing", False)) if cached_cache else False
            )
        else:
            snapshot_aware_routing = bool(snapshot_aware_routing)
        if dp_admission_hold is None:
            dp_admission_hold = int(getattr(cached_runtime, "dp_admission_hold", 64)) if cached_runtime else 64
        else:
            dp_admission_hold = int(dp_admission_hold)
        if data_parallelism_axis is None:
            data_parallelism_axis = getattr(cached_engine, "data_parallelism_axis", "dp") if cached_engine else "dp"
        if sharding_axis_dims is None and cached_bridge is not None:
            sharding_axis_dims = cached_bridge.sharding_axis_dims
        if sharding_dcn_axis_dims is None and cached_bridge is not None:
            sharding_dcn_axis_dims = cached_bridge.sharding_dcn_axis_dims
        if async_scheduling is None:
            async_scheduling = (
                getattr(getattr(cached_engine, "runner", None), "async_scheduling", True) if cached_engine else True
            )
        if overlap_execution is None:
            overlap_execution = cached_runtime.overlap_execution if cached_runtime else True
        if runner_verbose is None:
            runner_verbose = cached_runtime.runner_verbose if cached_runtime else False
        if decode_truncated_prompt is None:
            decode_truncated_prompt = cached_context.decode_truncated_prompt if cached_context else True
        if destroy_pages_on_pause is None:
            destroy_pages_on_pause = cached_cache.destroy_pages_on_pause if cached_cache else True
        if silent_mode is None:
            silent_mode = cached_parsing.silent_mode if cached_parsing else False
        if distributed is None and cached_engine is not None:
            cached_dist = getattr(cached_engine, "distributed_config", None)
            if (
                cached_dist is not None
                and str(getattr(cached_dist, "coordination", "replicated") or "replicated") != "replicated"
            ):
                distributed = dict(cached_dist)

        normalized_sharding_axis_dims = None
        normalized_sharding_dcn_axis_dims = None
        use_inference_sharding_bridge = False
        if sharding_axis_dims is not None or sharding_dcn_axis_dims is not None:
            from ._inference_sharding import (
                InferenceShardingBridge,
                normalize_sharding_axis_dims,
                sharding_dims_match,
            )

            axis_names = getattr(self.config, "sharding_axis_names", None)
            axis_names_tuple = (
                tuple(str(v) for v in (axis_names.values() if isinstance(axis_names, tp.Mapping) else axis_names))
                if axis_names is not None
                else ("pp", "dp", "fsdp", "ep", "tp", "sp")
            )
            normalized_sharding_axis_dims = normalize_sharding_axis_dims(
                sharding_axis_dims,
                axis_names=axis_names_tuple,
                field_name="sharding_axis_dims",
            )
            normalized_sharding_dcn_axis_dims = normalize_sharding_axis_dims(
                sharding_dcn_axis_dims,
                axis_names=axis_names_tuple,
                field_name="sharding_dcn_axis_dims",
            )
            use_inference_sharding_bridge = not sharding_dims_match(
                self,
                normalized_sharding_axis_dims,
                normalized_sharding_dcn_axis_dims,
            )

        model_hash = self._esurge_cache_scope()
        extra_dict = dict(
            tokenizer=tokenizer,
            max_model_len=max_model_len,
            min_input_pad=min_input_pad,
            max_num_seqs=max_num_seqs,
            max_num_seq_buckets=max_num_seq_buckets,
            max_num_batched_tokens=max_num_batched_tokens,
            hbm_utilization=hbm_utilization,
            page_size=page_size,
            max_cache_tokens=max_cache_tokens,
            enable_prefix_caching=enable_prefix_caching,
            recurrent_prefix_snapshots=recurrent_prefix_snapshots,
            decode_prefix_snapshots=decode_prefix_snapshots,
            snapshot_aware_routing=snapshot_aware_routing,
            dp_admission_hold=dp_admission_hold,
            data_parallelism_axis=data_parallelism_axis,
            async_scheduling=async_scheduling,
            overlap_execution=overlap_execution,
            runner_verbose=runner_verbose,
            decode_truncated_prompt=decode_truncated_prompt,
            destroy_pages_on_pause=destroy_pages_on_pause,
            silent_mode=silent_mode,
        )
        if use_inference_sharding_bridge:
            extra_dict["sharding_axis_dims"] = normalized_sharding_axis_dims
            if normalized_sharding_dcn_axis_dims is not None:
                extra_dict["sharding_dcn_axis_dims"] = normalized_sharding_dcn_axis_dims
        if distributed is not None:
            extra_dict["distributed"] = dict(distributed) if isinstance(distributed, tp.Mapping) else distributed

        extra_dict_str = pprint.pformat(self._normalize_esurge_cache_value(extra_dict), sort_dicts=True)
        bytes_in = hashlib.md5(extra_dict_str.encode("utf-8")).digest()
        extra_dict_hash = int.from_bytes(bytes_in, byteorder="big", signed=True)
        esurge_hash = f"{model_hash}-{extra_dict_hash}"

        created_new_engine = False
        if esurge_hash in _ESURGE_MAP_CACHE:
            esurge = _ESURGE_MAP_CACHE[esurge_hash]
        else:
            from easydel.inference import eSurge
            from easydel.inference.esurge.config import (
                eSurgeCacheRuntimeConfig,
                eSurgeContextConfig,
                eSurgeDistributedConfig,
                eSurgeParsingConfig,
                eSurgeRuntimeConfig,
            )

            bridge = None
            engine_model = self
            resolved_max_num_seqs = extra_dict["max_num_seqs"]
            resolved_max_num_seq_buckets = extra_dict["max_num_seq_buckets"]
            if use_inference_sharding_bridge:
                bridge = InferenceShardingBridge(
                    self,
                    sharding_axis_dims=normalized_sharding_axis_dims,
                    sharding_dcn_axis_dims=normalized_sharding_dcn_axis_dims,
                )
                engine_model = bridge.build_inference_model(self)
                infer_dp_size = int(getattr(bridge.infer_mesh, "shape", {}).get(str(data_parallelism_axis), 1) or 1)
                if infer_dp_size > 1:
                    if int(resolved_max_num_seqs) % infer_dp_size != 0:
                        aligned_seqs = (
                            (int(resolved_max_num_seqs) + infer_dp_size - 1) // infer_dp_size
                        ) * infer_dp_size
                        logger.warning(
                            "Aligning eSurge `max_num_seqs` from %d to %d so it divides inference %s=%d.",
                            int(resolved_max_num_seqs),
                            aligned_seqs,
                            data_parallelism_axis,
                            infer_dp_size,
                        )
                        resolved_max_num_seqs = aligned_seqs
                    if resolved_max_num_seq_buckets is not None:
                        aligned_buckets = sorted(
                            {
                                ((int(b) + infer_dp_size - 1) // infer_dp_size) * infer_dp_size
                                for b in resolved_max_num_seq_buckets
                                if int(b) > 0
                            }
                        )
                        if resolved_max_num_seqs not in aligned_buckets:
                            aligned_buckets.append(int(resolved_max_num_seqs))
                            aligned_buckets = sorted(set(aligned_buckets))
                        resolved_max_num_seq_buckets = aligned_buckets
                logger.info(
                    "Created eSurge inference sharding bridge: train_mesh=%s -> infer_mesh=%s (tp %d -> %d).",
                    dict(getattr(getattr(self.config, "mesh", None), "shape", {}) or {}),
                    dict(getattr(bridge.infer_mesh, "shape", {}) or {}),
                    bridge.source_tp_size,
                    bridge.target_tp_size,
                )

            distributed_cfg = (
                eSurgeDistributedConfig.coerce_config(extra_dict["distributed"]) if "distributed" in extra_dict else None
            )
            esurge = eSurge(
                model=engine_model,
                processor=extra_dict["tokenizer"],
                runtime=eSurgeRuntimeConfig.from_dict(
                    max_model_len=extra_dict["max_model_len"],
                    min_input_pad=extra_dict["min_input_pad"],
                    max_num_seqs=resolved_max_num_seqs,
                    max_num_seq_buckets=resolved_max_num_seq_buckets,
                    max_num_batched_tokens=extra_dict["max_num_batched_tokens"],
                    dp_admission_hold=extra_dict["dp_admission_hold"],
                    async_scheduling=extra_dict["async_scheduling"],
                    overlap_execution=extra_dict["overlap_execution"],
                    runner_verbose=extra_dict["runner_verbose"],
                    # This engine shares the process with training and user code: leave their garbage collection alone.
                    freeze_startup_heap=False,
                ),
                cache=eSurgeCacheRuntimeConfig.from_dict(
                    hbm_utilization=extra_dict["hbm_utilization"],
                    page_size=extra_dict["page_size"],
                    max_cache_tokens=extra_dict["max_cache_tokens"],
                    enable_prefix_caching=extra_dict["enable_prefix_caching"],
                    recurrent_prefix_snapshots=extra_dict["recurrent_prefix_snapshots"],
                    decode_prefix_snapshots=extra_dict["decode_prefix_snapshots"],
                    snapshot_aware_routing=extra_dict["snapshot_aware_routing"],
                    data_parallelism_axis=extra_dict["data_parallelism_axis"],
                    destroy_pages_on_pause=extra_dict["destroy_pages_on_pause"],
                ),
                context=eSurgeContextConfig.from_dict(
                    decode_truncated_prompt=extra_dict["decode_truncated_prompt"],
                ),
                parsing=eSurgeParsingConfig.from_dict(silent_mode=extra_dict["silent_mode"]),
                distributed=distributed_cfg,
            )
            if bridge is not None:
                esurge._easydel_inference_sharding_bridge = bridge
            _ESURGE_MAP_CACHE[esurge_hash] = esurge
            created_new_engine = True
            self._remember_esurge_engine_source_graphdef(esurge, self._maybe_source_graphdef_for_esurge_metadata())
        self._sync_esurge_processor_references(esurge, tokenizer)

        # Freshly created engines already carry current model weights.
        # Re-refreshing immediately forces an unnecessary scheduler restart.
        if not created_new_engine and esurge.num_running_requests == 0 and esurge.num_pending_requests == 0:
            self._refresh_esurge_engine_weights(esurge)

        # Auto-resume only after weights/model state are refreshed.
        if hasattr(esurge, "_paused") and esurge._paused:
            if not getattr(esurge, "silent_mode", False):
                logger.info("Auto-resuming paused eSurge engine")
            esurge.resume()

        return esurge

    def _call_esurge_engine(
        self,
        engine,
        prompts: list[dict[str, str]] | list[str] | str,
        tools: list[dict] | None = None,
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        stream: bool = False,
        chat_template: str | None = None,
        use_tqdm: bool = False,
    ):
        """Internal helper to call an eSurge engine with the appropriate method.

        Determines whether to use chat or completion mode and calls the
        corresponding engine method.

        Args:
            engine: The eSurge engine instance to use.
            prompts: Input prompts (string, list of strings, or list of message dicts).
            tools: Optional tool definitions for chat mode.
            sampling_params: Generation parameters.
            request_id: Optional request ID.
            stream: Whether to stream results.
            chat_template: Optional chat template.

        Returns:
            Generation results from the engine.
        """
        # Determine if prompts is chat format (list of message dicts)
        is_chat_mode = isinstance(prompts, list) and len(prompts) > 0 and isinstance(prompts[0], dict)

        if is_chat_mode:
            # Chat mode: use engine.chat()
            outputs = engine.chat(
                messages=prompts,
                tools=tools,
                sampling_params=sampling_params,
                request_id=request_id,
                stream=stream,
                chat_template=chat_template,
            )
        else:
            # Completion mode: use engine.stream() or engine.generate()
            if stream:
                outputs = engine.stream(
                    prompts=prompts,
                    sampling_params=sampling_params,
                    request_id=request_id,
                )
            else:
                outputs = engine.generate(
                    prompts=prompts,
                    sampling_params=sampling_params,
                    request_id=request_id,
                    use_tqdm=use_tqdm,
                )
        return outputs

    def esurge_generate(
        self,
        prompts: list[dict[str, str]] | list[str] | str,
        tools: list[dict] | None = None,
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        stream: bool = False,
        chat_template: str | None = None,
        *,
        tokenizer: str | PreTrainedTokenizerBase | None = None,
        max_model_len: int | None = None,
        min_input_pad: int | None = None,
        max_num_seqs: int | None = None,
        max_num_seq_buckets: list[int] | None = None,
        max_num_batched_tokens: int | None = None,
        hbm_utilization: float | None = None,
        page_size: int | None = None,
        max_cache_tokens: int | None = None,
        enable_prefix_caching: bool | None = None,
        recurrent_prefix_snapshots: int | None = None,
        decode_prefix_snapshots: bool | None = None,
        snapshot_aware_routing: bool | None = None,
        dp_admission_hold: int | None = None,
        data_parallelism_axis: str | None = None,
        sharding_axis_dims: collections.abc.Sequence[int] | str | None = None,
        sharding_dcn_axis_dims: collections.abc.Sequence[int] | str | None = None,
        runner_verbose: bool | None = None,
        decode_truncated_prompt: bool | None = None,
        destroy_pages_on_pause: bool | None = None,
        silent_mode: bool | None = None,
        use_tqdm: bool = False,
    ):
        """High-level interface for text generation using eSurge engine.

        This method provides a convenient way to generate text using the eSurge inference
        engine with automatic caching and configuration management. It supports both chat
        and completion modes, with optional streaming.

        All engine configuration parameters are optional. When omitted, the method will:
        1. Try to retrieve values from a cached engine for this model
        2. Fall back to sensible defaults if no cached engine exists
        3. Only require tokenizer on the first call when no cache exists

        Args:
            prompts: Input prompts. Can be:
                - Single string for simple completion
                - List of strings for batch completion
                - List of dicts with 'role' and 'content' keys for chat mode
            tools: Optional list of tool/function definitions for function calling in chat mode.
            sampling_params: Generation parameters (temperature, top_p, max_tokens, etc.).
                Defaults to SamplingParams(max_tokens=128) if None.
            request_id: Optional unique identifier for tracking. Auto-generated if None.
            stream: If True, returns an iterator for streaming generation.
                If False, returns complete results.
            chat_template: Optional custom Jinja2 template for chat formatting.
            tokenizer: Tokenizer path or instance. Required only on first call if no cached
                engine exists. Subsequent calls can omit this to reuse the cached tokenizer.
            max_model_len: Maximum sequence length. Defaults to model's max position embeddings.
            min_input_pad: Minimum padding for input sequences. Defaults to 16.
            max_num_seqs: Maximum number of concurrent sequences. Defaults to 32.
            max_num_seq_buckets: Optional explicit sequence-capacity buckets for runner compilation.
            max_num_batched_tokens: Maximum tokens per batch. Defaults to None (auto-calculate).
            hbm_utilization: Fraction of HBM to use for KV cache. Defaults to 0.85.
            page_size: Size of memory pages for paged attention. Defaults to 128.
            enable_prefix_caching: Enable prefix caching for shared prompts. Defaults to True.
            data_parallelism_axis: Mesh axis name used by eSurge for KV-page data parallelism. Defaults to "dp".
            runner_verbose: Enable verbose logging in the model runner. Defaults to False.
            decode_truncated_prompt: Decode and display truncated prompts. Defaults to True.
            destroy_pages_on_pause: Free memory pages when requests are paused. Defaults to True.

        Returns:
            - For chat mode (prompts is list[dict]):
                - If stream=True: Iterator[RequestOutput] with delta updates
                - If stream=False: RequestOutput with complete response
            - For completion mode (prompts is str or list[str]):
                - If stream=True: Iterator[RequestOutput] with delta updates
                - If stream=False: list[RequestOutput] with complete responses

        Example:
            >>> # Simple completion
            >>> outputs = model.esurge_generate("Tell me about AI")
            >>> print(outputs[0].get_text())
            >>>
            >>> # Streaming completion
            >>> for chunk in model.esurge_generate("Tell me a story", stream=True):
            ...     print(chunk.delta_text, end="", flush=True)
            >>>
            >>> # Chat mode
            >>> messages = [
            ...     {"role": "system", "content": "You are helpful."},
            ...     {"role": "user", "content": "What is 2+2?"}
            ... ]
            >>> response = model.esurge_generate(messages)
            >>> print(response.get_text())
        """
        esurge = self.get_esurge(
            tokenizer=tokenizer,
            max_model_len=max_model_len,
            min_input_pad=min_input_pad,
            max_num_seqs=max_num_seqs,
            max_num_seq_buckets=max_num_seq_buckets,
            max_num_batched_tokens=max_num_batched_tokens,
            hbm_utilization=hbm_utilization,
            page_size=page_size,
            max_cache_tokens=max_cache_tokens,
            enable_prefix_caching=enable_prefix_caching,
            recurrent_prefix_snapshots=recurrent_prefix_snapshots,
            decode_prefix_snapshots=decode_prefix_snapshots,
            snapshot_aware_routing=snapshot_aware_routing,
            dp_admission_hold=dp_admission_hold,
            data_parallelism_axis=data_parallelism_axis,
            sharding_axis_dims=sharding_axis_dims,
            sharding_dcn_axis_dims=sharding_dcn_axis_dims,
            runner_verbose=runner_verbose,
            decode_truncated_prompt=decode_truncated_prompt,
            destroy_pages_on_pause=destroy_pages_on_pause,
            silent_mode=silent_mode,
        )

        return self._call_esurge_engine(
            esurge,
            prompts=prompts,
            tools=tools,
            sampling_params=sampling_params,
            request_id=request_id,
            stream=stream,
            chat_template=chat_template,
            use_tqdm=use_tqdm,
        )


# Global cache for eSurge engine instances.
# Keys are hash strings combining model hash and configuration hash.
# Values are eSurge engine instances that can be reused across calls.
_ESURGE_MAP_CACHE: dict[str, tp.Any] = {}
