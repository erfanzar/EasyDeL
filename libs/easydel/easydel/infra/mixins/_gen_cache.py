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

"""Cache-geometry detection, budgeting, and view-allocation helpers for :class:`EasyGenerationMixin`."""

from __future__ import annotations

import collections
import collections.abc
import inspect
import sys
import typing as tp
from functools import cached_property

import jax
import numpy as np
import spectrax as spx
from eformer.loggings import get_logger
from eformer.mpric import DTYPE_TO_STRING_MAP
from jax import numpy as jnp
from spectrax import PartitionAxis

from easydel.axis import resolve_attention_data_parallel_axis
from easydel.caching import (
    MLARaggedPagesCacheConfig,
    RaggedPagesCacheConfig,
    UnifiedAttentionCacheConfig,
    cap_paged_cache_pages,
    compute_paged_cache_budget,
)
from easydel.infra.sharding import mesh_axis_size

logger = get_logger(__name__)

_MLA_MECHANISMS = frozenset({"multi_latent_ragged_page_attention_v1", "multi_latent_ragged_page_attention_v2"})
_RELATIVE_BIAS_ATTN_MECHANISMS = frozenset({"relative_bias_attention", "relative_bias_ragged_page_attention"})
_KV_LAYER_EXACT_TYPES = frozenset(
    {
        "attention",
        "hybrid",
        "parallel_hybrid",
        "qwen_sparse_attention",
        "indexed_attention",
        "deepseek_sparse_attention",
    }
)
_MAMBA_STYLE_SPECS = (
    (
        "FalconH1",
        ("mamba_n_heads", "mamba_d_head", "mamba_n_groups", "mamba_d_state", "mamba_d_conv"),
        ("mamba_intermediate_size", "mamba_d_ssm"),
        "mamba_expand",
    ),
    (
        "Mamba2",
        ("num_heads", "head_dim", "n_groups", "state_size", "conv_kernel"),
        ("intermediate_size",),
        "expand",
    ),
)


def _gen_attr(name: str, default: tp.Any) -> tp.Any:
    """Resolve an attribute through ``easydel.infra.mixins.generation`` so monkeypatches apply."""
    mod = sys.modules.get("easydel.infra.mixins.generation")
    return getattr(mod, name, default) if mod is not None else default


def _resolve_kvdtype(text_config: tp.Any, dtype: tp.Any) -> tp.Any:
    if dtype is None:
        dtype = getattr(text_config, "kvdtype", jnp.bfloat16)
        if isinstance(dtype, str):
            dtype = getattr(jnp, dtype, jnp.bfloat16)
    return dtype


def _num_cache_layers(text_config: tp.Any, default: int = 1) -> int:
    return int(
        getattr(text_config, "num_cache_layers", None) or getattr(text_config, "num_hidden_layers", default) or default
    )


def _apply_cache_shardings(cache, shardings: dict | None, mesh):
    """Place cache arrays by field name or slash-delimited pytree path."""
    if not shardings:
        return cache
    from jax.sharding import NamedSharding, PartitionSpec

    used: set[str] = set()

    def _place(path, value):
        if not hasattr(value, "shape"):
            return value
        names = [str(getattr(k, "name", getattr(k, "key", getattr(k, "idx", k)))) for k in path]
        full_path = "/".join(names)
        key = full_path if full_path in shardings else (names[-1] if names else "")
        if key not in shardings:
            return value
        used.add(key)
        sh = shardings[key]
        if isinstance(sh, PartitionSpec):
            sh = NamedSharding(getattr(mesh, "jax_mesh", mesh), sh)
        return jax.device_put(value, sh)

    result = jax.tree_util.tree_map_with_path(_place, cache)
    if unmatched := set(shardings) - used:
        raise ValueError(f"Cache sharding keys match no array: {sorted(unmatched)}")
    return result


def _resolve_recurrent_cache_dtype(text_config, kv_cache_dtype):
    """Resolve recurrent state-cache dtype independently from attention KV storage."""
    dtype = getattr(text_config, "recurrent_cache_dtype", None)
    if dtype is None:
        dtype = getattr(text_config, "mamba_ssm_dtype", None)
    if dtype is None:
        dtype = kv_cache_dtype
    if isinstance(dtype, str):
        resolved = getattr(jnp, dtype, None)
        if resolved is None:
            raise ValueError(f"Unsupported recurrent_cache_dtype: {dtype!r}")
        dtype = resolved
    return jnp.dtype(dtype)


def _is_cache_view_subclass(view_class: tp.Any, base_class: type | tuple[type, ...]) -> bool:
    """Return whether a discovered cache view is ``base_class`` or a subclass."""
    return isinstance(view_class, type) and issubclass(view_class, base_class)


def _is_standard_ragged_view_class(view_class: tp.Any) -> bool:
    """Recognize standard ragged-page views, including model-specific subclasses."""
    from easydel.caching import MLARaggedPagesCacheView, RaggedPagesCacheView

    return _is_cache_view_subclass(view_class, RaggedPagesCacheView) and not _is_cache_view_subclass(
        view_class, MLARaggedPagesCacheView
    )


def _normalize_attn_mechanism_value(attn_mechanism: tp.Any) -> str | None:
    """Normalize an attention-mechanism field to a plain string."""
    if attn_mechanism is None:
        return None
    return str(getattr(attn_mechanism, "value", attn_mechanism))


def _text_config_uses_mla(text_config: tp.Any) -> bool:
    """Best-effort detection for MLA (Multi-Latent Attention) architectures."""
    if text_config is None:
        return False
    if any(
        _normalize_attn_mechanism_value(getattr(text_config, a, None)) in _MLA_MECHANISMS
        for a in ("attn_mechanism", "mla_attn_mechanism")
    ):
        return True
    if str(getattr(text_config, "attention_type", "") or "").lower() == "mla":
        return True
    is_mla = getattr(text_config, "is_mla", None)
    try:
        if (callable(is_mla) and bool(is_mla())) or (not callable(is_mla) and bool(is_mla)):
            return True
    except Exception:
        pass
    kv_lora = getattr(text_config, "kv_lora_rank", None)
    if kv_lora is None:
        kv_lora = getattr(text_config, "kv_lora_dim", None)
    if kv_lora is None or (
        getattr(text_config, "qk_rope_head_dim", None) is None and getattr(text_config, "qk_nope_head_dim", None) is None
    ):
        return False
    try:
        return int(kv_lora) > 0
    except Exception:
        return True


def _uses_gradient_checkpointing(config: tp.Any) -> bool:
    """Return whether ``config.gradient_checkpointing`` enables rematerialization."""
    if config is None:
        return False
    gc = getattr(config, "gradient_checkpointing", None)
    gc = getattr(gc, "value", gc)
    return gc is not None and str(gc).lower() not in {"", "none"}


def _detect_mla_attention_mix(model: tp.Any, text_config: tp.Any = None) -> tuple[bool, bool]:
    """Detect whether a model contains MLA and/or non-MLA ``UnifiedAttention`` blocks."""
    has_mla = has_non_mla = False
    try:
        from easydel.layers.attention import UnifiedAttention
        from easydel.utils.traversals import iter_module_search

        for _, module in iter_module_search(model, UnifiedAttention):
            if str(getattr(module, "attention_type", "standard")).lower() == "mla":
                has_mla = True
            else:
                has_non_mla = True
            if has_mla and has_non_mla:
                break
    except Exception:
        pass
    if not has_mla and not has_non_mla and _text_config_uses_mla(text_config):
        has_mla = True
    return has_mla, has_non_mla


_CHUNKED_LOCAL_MODEL_TYPES = frozenset({"llama4", "llama4_text"})


def _detect_chunked_local_attention(model: tp.Any, text_config: tp.Any = None) -> bool:
    """Return whether ``model`` or its config uses chunked local attention (e.g. Llama-4)."""
    from easydel.infra.utils import AttnMaskType

    for cfg in (text_config, getattr(model, "config", None)):
        if cfg is None:
            continue
        model_type = str(getattr(cfg, "model_type", "") or "").strip().lower()
        if model_type in _CHUNKED_LOCAL_MODEL_TYPES:
            return True
        chunk_size = getattr(cfg, "attention_chunk_size", None)
        if chunk_size is not None:
            try:
                if int(chunk_size) > 0:
                    return True
            except (TypeError, ValueError):
                pass
        for attr in ("effective_layer_types", "layer_types"):
            layer_types = getattr(cfg, attr, None)
            if isinstance(layer_types, (list, tuple)):
                if any(str(lt).strip().lower() in ("chunked_attention", "chunk") for lt in layer_types):
                    return True
        get_mask_details = getattr(cfg, "get_mask_details", None)
        if callable(get_mask_details):
            try:
                details = get_mask_details()
            except Exception:
                details = None
            if isinstance(details, dict):
                if any(getattr(detail, "mask_type", None) == AttnMaskType.CHUNK for detail in details.values()):
                    return True
    return False


def _detect_relative_bias_attention(model: tp.Any, text_config: tp.Any = None) -> bool:
    """Return whether ``model`` or its config uses relative-bias attention."""
    for cfg in (text_config, getattr(model, "config", None)):
        if (
            cfg is not None
            and _normalize_attn_mechanism_value(getattr(cfg, "attn_mechanism", None)) in _RELATIVE_BIAS_ATTN_MECHANISMS
        ):
            return True
    try:
        from easydel.operations._base_operation import BaseOperation
        from easydel.utils.traversals import iter_module_search

        for _, module in iter_module_search(model, spx.Module):
            for value in vars(module).values():
                if isinstance(value, BaseOperation):
                    impl_name = value.get_impl_name()
                    names = impl_name if isinstance(impl_name, tuple) else (impl_name,)
                    if any(str(name).lower() in _RELATIVE_BIAS_ATTN_MECHANISMS for name in names):
                        return True
    except Exception:
        pass
    return False


def _is_kv_attention_layer_type(layer_type: tp.Any) -> bool:
    """Return ``True`` when ``layer_type`` corresponds to a KV-consuming attention block."""
    norm = str(layer_type).lower()
    return "full" in norm or "sliding" in norm or norm in _KV_LAYER_EXACT_TYPES


def _resolve_positive_layer_config_value(
    config: tp.Any, *attribute_names: str, layer_idx: int | None = None
) -> int | None:
    """Resolve the first positive scalar or per-layer integer value across ``attribute_names``."""
    for attr_name in attribute_names:
        value = getattr(config, attr_name, None)
        if isinstance(value, (list, tuple)):
            idx = 0 if layer_idx is None else int(layer_idx)
            if not (0 <= idx < len(value)):
                continue
            value = value[idx]
        if value is None:
            continue
        try:
            ival = int(value)
        except (TypeError, ValueError):
            continue
        if ival > 0:
            return ival
    return None


def _resolve_standard_ragged_layer_geometry(text_config: tp.Any, layer_idx: int | None = None) -> tuple[int, int]:
    """Resolve ``(num_kv_heads, head_dim)`` for a standard-attention layer."""
    kv_shape_fn = getattr(text_config, "layer_kv_shape", None)
    if layer_idx is not None and callable(kv_shape_fn):
        try:
            kv_shape = kv_shape_fn(int(layer_idx))
        except (IndexError, TypeError, ValueError):
            kv_shape = None
        if isinstance(kv_shape, (tuple, list)) and len(kv_shape) == 2 and int(kv_shape[0]) > 0 and int(kv_shape[1]) > 0:
            return int(kv_shape[0]), int(kv_shape[1])

    layer_type = None
    layer_types = getattr(text_config, "effective_layer_types", None)
    if layer_types is None:
        layer_types = getattr(text_config, "layer_types", None)
    if isinstance(layer_types, (list, tuple)):
        if layer_idx is not None and 0 <= int(layer_idx) < len(layer_types):
            layer_type = str(layer_types[int(layer_idx)]).lower()
        elif layer_idx is None:
            kv_types = [str(lt).lower() for lt in layer_types if _is_kv_attention_layer_type(lt)]
            if kv_types and all(lt == kv_types[0] for lt in kv_types):
                layer_type = kv_types[0]

    num_kv_heads = (
        _resolve_positive_layer_config_value(
            text_config, "num_kv_heads", "num_key_value_heads", "num_attention_heads", layer_idx=layer_idx
        )
        or 1
    )
    head_dim = getattr(text_config, "head_dim", None)
    if head_dim is None:
        hidden, num_heads = getattr(text_config, "hidden_size", None), getattr(text_config, "num_attention_heads", None)
        if hidden and num_heads:
            head_dim = hidden // num_heads
    head_dim = int(head_dim) if head_dim is not None and int(head_dim) > 0 else 1

    if layer_type == "full_attention":
        if (gdim := getattr(text_config, "global_head_dim", None)) is not None and int(gdim) > 0:
            head_dim = int(gdim)
        if bool(getattr(text_config, "attention_k_eq_v", False)):
            if (gh := getattr(text_config, "num_global_key_value_heads", None)) is not None and int(gh) > 0:
                num_kv_heads = int(gh)
    elif layer_type is not None and "sliding" in layer_type:
        if (sh := getattr(text_config, "swa_num_key_value_heads", None)) is not None and int(sh) > 0:
            num_kv_heads = int(sh)
        if (sdim := getattr(text_config, "swa_head_dim", None)) is not None and int(sdim) > 0:
            head_dim = int(sdim)
    return int(num_kv_heads), int(head_dim)


def _resolve_expanded_kv_cache_geometry(text_config: tp.Any, layer_idx: int | None = None) -> tuple[int, int, int]:
    """Resolve ``(num_kv_heads, key_dim, value_dim)`` for caches of expanded attention states."""
    num_kv_heads, head_dim = _resolve_standard_ragged_layer_geometry(text_config, layer_idx=layer_idx)
    qk_nope = getattr(text_config, "qk_nope_head_dim", None)
    qk_rope = getattr(text_config, "qk_rope_head_dim", None)
    v_dim = getattr(text_config, "v_head_dim", None)
    if qk_nope is not None and qk_rope is not None and v_dim is not None:
        mla_heads = _resolve_positive_layer_config_value(text_config, "num_attention_heads", layer_idx=layer_idx)
        return mla_heads or num_kv_heads, int(qk_nope) + int(qk_rope), int(v_dim)
    return num_kv_heads, head_dim, head_dim


def _resolve_standard_ragged_layer_geometries(
    text_config: tp.Any, layer_indices: tp.Iterable[int] | None = None
) -> dict[int, tuple[int, int]]:
    """Resolve per-layer ``(num_kv_heads, head_dim)`` for standard ragged attention layers."""
    num_cache_layers = int(
        getattr(text_config, "num_cache_layers", None)
        or getattr(text_config, "total_num_hidden_layers", None)
        or getattr(text_config, "num_hidden_layers", 1)
        or 1
    )
    layer_types = getattr(text_config, "effective_layer_types", None)
    if layer_types is None:
        layer_types = getattr(text_config, "layer_types", None)
    geometries: dict[int, tuple[int, int]] = {}
    for raw_idx in range(num_cache_layers) if layer_indices is None else layer_indices:
        idx = int(raw_idx)
        if not (0 <= idx < num_cache_layers):
            continue
        if (
            isinstance(layer_types, (list, tuple))
            and idx < len(layer_types)
            and not _is_kv_attention_layer_type(layer_types[idx])
        ):
            continue
        geometries[idx] = _resolve_standard_ragged_layer_geometry(text_config=text_config, layer_idx=idx)
    if not geometries:
        geometries[0] = _resolve_standard_ragged_layer_geometry(text_config=text_config, layer_idx=None)
    return geometries


def _has_mixed_standard_ragged_geometry(text_config: tp.Any, layer_indices: tp.Iterable[int] | None = None) -> bool:
    """Return ``True`` when standard ragged layers do not all share one geometry."""
    return (
        len(
            set(_resolve_standard_ragged_layer_geometries(text_config=text_config, layer_indices=layer_indices).values())
        )
        > 1
    )


def _build_mixed_paged_configs(
    *,
    per_layer_page_bytes: dict[int, int],
    available_bytes: int | None,
    page_size: int,
    data_parallel_size: int,
    stage_layer_groups: tp.Iterable[tp.Iterable[int]] | None,
    num_pages_override: int | None,
    max_cache_tokens: int | None,
    build_layer_config: tp.Callable[[int, int, int], tp.Any],
    rep_key: tp.Callable[[int], tp.Any],
):
    """Shared budget calculation and representative-config assembly for mixed-geometry paged pools."""
    budget = _gen_attr("compute_paged_cache_budget", compute_paged_cache_budget)(
        per_layer_page_bytes,
        available_bytes=available_bytes,
        page_size=int(page_size),
        data_parallel_size=int(data_parallel_size),
        stage_layer_groups=stage_layer_groups,
        num_pages_override=num_pages_override,
        max_cache_tokens=max_cache_tokens,
    )
    num_pages, charged = int(budget.num_pages), int(budget.num_hidden_layers)
    per_layer = {idx: build_layer_config(idx, num_pages, charged) for idx in per_layer_page_bytes}
    representative = build_layer_config(max(per_layer_page_bytes, key=rep_key), num_pages, charged)
    representative._mixed_layer_configs = dict(per_layer)
    return representative, per_layer


def _mixed_pool_env(text_config: tp.Any, layer_indices: tp.Iterable[int] | None):
    geometries = _resolve_standard_ragged_layer_geometries(text_config=text_config, layer_indices=layer_indices)
    resolver, mesh = text_config.runtime_sharding_resolver, text_config.mesh
    dp_size = mesh_axis_size(mesh, resolve_attention_data_parallel_axis(resolver))
    return geometries, resolver, mesh, dp_size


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
    """Create per-layer ragged configs that share a common page pool budget."""
    from easydel.caching import (
        canonicalize_dtype,
        dtype_to_string,
        resolve_ragged_cache_layout,
        resolve_v3_kv_head_layout,
    )
    from easydel.caching.ragged_page.cache import cdiv, get_num_slices_per_kv_cache_update_page, get_page_size_bytes

    geometries, resolver, mesh, dp_size = _mixed_pool_env(text_config, layer_indices)
    kvdtype = requested_kvdtype = canonicalize_dtype(dtype)
    physical_shards = effective_shards = mesh_axis_size(mesh, resolver.paxis.kv_head_axis)

    storage_geometries: dict[int, tuple[int, int]] = {}
    for layer_idx, (num_kv_heads, head_dim) in geometries.items():
        if version == "v3":
            _, _, storage_heads = resolve_v3_kv_head_layout(
                kvdtype,
                logical_num_kv_heads=int(num_kv_heads),
                k_headdim=int(head_dim),
                physical_kv_head_shards=physical_shards,
            )
        else:
            storage_heads = int(num_kv_heads)
        if storage_heads != int(num_kv_heads):
            logger.info(
                "Padding mixed ragged-page v3 layer %s KV heads from %s to %s to shard the cache across %s TP shards.",
                layer_idx,
                num_kv_heads,
                storage_heads,
                physical_shards,
            )
        storage_geometries[int(layer_idx)] = (int(storage_heads), int(head_dim))

    if version == "v3":
        for heads, dim in sorted(set(storage_geometries.values())):
            next_dtype, next_shards, _ = resolve_v3_kv_head_layout(
                kvdtype, logical_num_kv_heads=int(heads), k_headdim=int(dim), physical_kv_head_shards=physical_shards
            )
            if next_shards == 1:
                kvdtype, effective_shards = requested_kvdtype, 1
                break
            kvdtype = next_dtype
    elif version == "v2":
        for heads, dim in sorted(set(geometries.values())):
            _, next_shards = resolve_ragged_cache_layout(
                kvdtype, version=version, num_kv_heads=int(heads), k_headdim=int(dim), kv_head_shards=physical_shards
            )
            if next_shards == 1:
                effective_shards = 1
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
        elif effective_shards != physical_shards:
            logger.warning(
                "Ignoring provided mixed ragged `num_pages=%s` because KV cache head sharding fell back from %s to %s; "
                "recomputing page budget.",
                num_pages_override,
                physical_shards,
                effective_shards,
            )
            num_pages_override = None

    per_layer_page_bytes = {
        idx: get_page_size_bytes(page_size=int(page_size), num_kv_heads=h, head_size=d, kv_cache_dtype=kvdtype)
        for idx, (h, d) in storage_geometries.items()
    }
    avail = (
        RaggedPagesCacheConfig._compute_free_hbm(
            mesh=mesh,
            runtime_sharding_resolver=resolver,
            hbm_utilization=hbm_utilization,
            kv_head_shards=effective_shards,
            reserved_bytes_per_device=reserved_bytes_per_device,
        )
        if num_pages_override is None
        else None
    )

    def _build_layer(idx: int, num_pages: int, charged: int) -> RaggedPagesCacheConfig:
        storage_h, dim = storage_geometries[idx]
        return RaggedPagesCacheConfig(
            num_hidden_layers=max(1, charged),
            max_model_length=int(max_length),
            num_kv_heads=int(storage_h),
            logical_num_kv_heads=int(geometries[idx][0]),
            k_headdim=int(dim),
            v_headdim=int(dim),
            hbm_utilization=float(hbm_utilization),
            data_parallel_size=int(dp_size),
            kv_head_shards=int(effective_shards),
            page_size=int(page_size),
            num_pages=int(num_pages),
            max_num_pages_per_req=cdiv(int(max_length), int(page_size)),
            num_slices_per_kv_cache_update_page=get_num_slices_per_kv_cache_update_page(per_layer_page_bytes[idx]),
            version=version,
            _kvdtype_str=dtype_to_string(kvdtype),
        )

    return _build_mixed_paged_configs(
        per_layer_page_bytes=per_layer_page_bytes,
        available_bytes=avail,
        page_size=page_size,
        data_parallel_size=dp_size,
        stage_layer_groups=stage_layer_groups,
        num_pages_override=num_pages_override,
        max_cache_tokens=max_cache_tokens,
        build_layer_config=_build_layer,
        rep_key=lambda idx: int(storage_geometries[idx][0]) * int(storage_geometries[idx][1]),
    )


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
    """Create per-layer unified configs that share one mixed-geometry page pool."""
    from easydel.caching.ragged_page.cache import get_num_slices_per_kv_cache_update_page
    from easydel.caching.unified_attention.cache import cdiv

    geometries, resolver, mesh, dp_size = _mixed_pool_env(text_config, layer_indices)
    bytes_av = jnp.finfo(dtype).bits // 8
    kvdtype_str = DTYPE_TO_STRING_MAP.get(getattr(dtype, "type", dtype), str(jnp.dtype(dtype)))
    per_layer_page_bytes = {idx: 2 * int(page_size) * int(h) * int(d) * bytes_av for idx, (h, d) in geometries.items()}
    avail = (
        UnifiedAttentionCacheConfig._compute_free_hbm(
            mesh=mesh,
            runtime_sharding_resolver=resolver,
            hbm_utilization=hbm_utilization,
            reserved_bytes_per_device=reserved_bytes_per_device,
        )
        if num_pages_override is None
        else None
    )

    def _build_layer(idx: int, num_pages: int, charged: int) -> UnifiedAttentionCacheConfig:
        h, d = geometries[idx]
        return UnifiedAttentionCacheConfig(
            num_hidden_layers=charged,
            max_model_length=int(max_length),
            num_kv_heads=int(h),
            head_dim=int(d),
            hbm_utilization=float(hbm_utilization),
            data_parallel_size=int(dp_size),
            page_size=int(page_size),
            num_pages=int(num_pages),
            max_num_pages_per_req=cdiv(int(max_length), int(page_size)),
            num_slices_per_kv_cache_update_page=int(
                get_num_slices_per_kv_cache_update_page(int(per_layer_page_bytes[idx]), allow_oversized_page=True)
            ),
            _kvdtype_str=kvdtype_str,
        )

    return _build_mixed_paged_configs(
        per_layer_page_bytes=per_layer_page_bytes,
        available_bytes=avail,
        page_size=page_size,
        data_parallel_size=dp_size,
        stage_layer_groups=stage_layer_groups,
        num_pages_override=num_pages_override,
        max_cache_tokens=max_cache_tokens,
        build_layer_config=_build_layer,
        rep_key=lambda idx: int(geometries[idx][0]) * int(geometries[idx][1]),
    )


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
    """Create per-layer TurboQuant configs that share one mixed-geometry budget."""
    from easydel.caching.ragged_page.cache import cdiv, per_device_hbm_budget_bytes
    from easydel.caching.turboquant_ragged_page import TurboQuantRaggedPagesCacheConfig

    geometries, resolver, mesh, dp_size = _mixed_pool_env(text_config, layer_indices)
    kv_head_size = mesh_axis_size(mesh, resolver.paxis.kv_head_axis)

    def _page_bytes(h: int, d: int) -> int:
        hd = int(d)
        qjl = int(turboquant_config.qjl_dim) if getattr(turboquant_config, "qjl_dim", None) is not None else hd
        return int(page_size) * int(h) * (2 * (hd // 2) + (qjl // 8) + 6)

    per_layer_page_bytes = {idx: _page_bytes(*geom) for idx, geom in geometries.items()}
    avail = (
        per_device_hbm_budget_bytes(hbm_utilization, mode="free", mesh=mesh, reserved_bytes=reserved_bytes_per_device)
        * kv_head_size
        * dp_size
        if num_pages_override is None
        else None
    )

    def _build_layer(idx: int, num_pages: int, charged: int) -> TurboQuantRaggedPagesCacheConfig:
        h, d = geometries[idx]
        return TurboQuantRaggedPagesCacheConfig(
            num_hidden_layers=max(1, charged),
            max_model_length=int(max_length),
            num_kv_heads=int(h),
            k_headdim=int(d),
            v_headdim=int(d),
            hbm_utilization=float(hbm_utilization),
            data_parallel_size=int(dp_size),
            page_size=int(page_size),
            num_pages=int(num_pages),
            max_num_pages_per_req=cdiv(int(max_length), int(page_size)),
            num_slices_per_kv_cache_update_page=1,
            version="v3",
            _kvdtype_str="bfloat16",
            turboquant_config=turboquant_config,
        )

    return _build_mixed_paged_configs(
        per_layer_page_bytes=per_layer_page_bytes,
        available_bytes=avail,
        page_size=page_size,
        data_parallel_size=dp_size,
        stage_layer_groups=stage_layer_groups,
        num_pages_override=num_pages_override,
        max_cache_tokens=max_cache_tokens,
        build_layer_config=_build_layer,
        rep_key=lambda idx: per_layer_page_bytes[idx],
    )


def _get_cached_mixed_standard_ragged_configs(
    config: RaggedPagesCacheConfig | None, *, layer_indices: collections.abc.Iterable[int] | None = None
) -> dict[int, RaggedPagesCacheConfig] | None:
    """Return cached mixed-geometry ragged configs when they cover the requested layers."""
    cached = getattr(config, "_mixed_layer_configs", None) if config is not None else None
    if not isinstance(cached, dict) or not cached:
        return None
    normalized = {int(idx): cfg for idx, cfg in cached.items()}
    if layer_indices is None:
        return normalized
    requested = [int(idx) for idx in layer_indices]
    return None if any(idx not in normalized for idx in requested) else {idx: normalized[idx] for idx in requested}


def _is_shared_indexer_layer(text_config, layer_idx: int) -> bool:
    """Return ``True`` when ``layer_idx`` reuses another layer's DSA indexer selection."""
    indexer_types = getattr(text_config, "indexer_types", None)
    return (
        isinstance(indexer_types, (list, tuple))
        and 0 <= int(layer_idx) < len(indexer_types)
        and str(indexer_types[int(layer_idx)]).lower() == "shared"
    )


def _count_full_indexer_kv_layers(text_config, num_kv_layers: int) -> int:
    """Count MLA-cached layers that own paged DSA indexer state (excluding shared/linear)."""
    indexer_types = getattr(text_config, "indexer_types", None)
    if not isinstance(indexer_types, (list, tuple)):
        return int(num_kv_layers)
    layer_types = getattr(text_config, "layer_types", None)
    shared = sum(
        1
        for idx, itype in enumerate(indexer_types)
        if str(itype).lower() == "shared"
        and not (
            isinstance(layer_types, (list, tuple))
            and idx < len(layer_types)
            and "linear" in str(layer_types[idx]).lower()
        )
    )
    return max(0, min(int(num_kv_layers), int(num_kv_layers) - shared))


def _count_kv_layers(text_config) -> int:
    """Count layers that consume KV cache pages."""
    layer_types = getattr(text_config, "effective_layer_types", None) or getattr(text_config, "layer_types", None)
    if isinstance(layer_types, (list, tuple)):
        count = sum(1 for lt in layer_types if _is_kv_attention_layer_type(lt))
        if count > 0:
            return int(count)
    return _num_cache_layers(text_config)


def _stage_mesh_and_ctx(model, idx: int, num_hidden_layers: int, text_config, pipeline_plan):
    if pipeline_plan is not None and pipeline_plan.is_enabled:
        stage = int(pipeline_plan.layer_to_stage[idx])
        return pipeline_plan.stage_meshes[stage], spx.assign_stage(total=int(pipeline_plan.mpmd_dim), current=stage)
    return text_config.mesh, model._layer_stage_context(idx, total_layers=num_hidden_layers)


def _classify_operation_cache_layers(view_map: dict, slot_map: dict):
    """Classify discovered cache views into MLA, standard ragged, unified, and parallel-hybrid maps."""
    from easydel.caching import (
        MLARaggedPagesCacheView,
        ParallelHybridCacheView,
        TransformerCacheView,
        UnifiedAttentionCacheView,
    )

    mla_indices: list[int] = []
    ragged_indices: list[int] = []
    unified_indices: list[int] = []
    parallel_attn_classes: dict[int, type] = {}

    for layer_idx, view_class in view_map.items():
        eff = view_class
        if view_class is ParallelHybridCacheView:
            attn_classes = {
                cls
                for cls in slot_map.get(layer_idx, {}).values()
                if cls in (TransformerCacheView, MLARaggedPagesCacheView, UnifiedAttentionCacheView)
                or _is_standard_ragged_view_class(cls)
            }
            if len(attn_classes) != 1:
                raise ValueError(
                    f"ParallelHybrid layer {layer_idx} must expose exactly one attention cache view class; got {attn_classes}."
                )
            eff = parallel_attn_classes[layer_idx] = next(iter(attn_classes))
        if eff is MLARaggedPagesCacheView:
            mla_indices.append(int(layer_idx))
        elif _is_standard_ragged_view_class(eff):
            ragged_indices.append(int(layer_idx))
        elif eff is UnifiedAttentionCacheView:
            unified_indices.append(int(layer_idx))
    return mla_indices, ragged_indices, unified_indices, parallel_attn_classes


def _batch_init_turboquant_views(model, views_config, cache_view_mapping, num_hidden_layers, text_config, pipeline_plan):
    """Batch-allocate identical TurboQuant layers on single-stage setups."""
    from easydel.caching import MLARaggedPagesCacheView, RaggedPagesCacheView

    tq_batch_views: dict[int, tp.Any] = {}
    if (pipeline_plan is not None and pipeline_plan.is_enabled) or model._pipeline_stage_count() > 1:
        return tq_batch_views
    try:
        from easydel.caching.turboquant_ragged_page import TurboQuantRaggedPagesCacheConfig as _TQCfg
        from easydel.caching.turboquant_ragged_page import TurboQuantRaggedPagesCacheView as _TQView
    except ImportError:
        return tq_batch_views

    groups: dict[tuple[tp.Any, ...], list[tuple[int, tp.Any]]] = {}
    for i, cfg in zip(range(num_hidden_layers), views_config, strict=False):
        if cache_view_mapping.get(i) in (RaggedPagesCacheView, MLARaggedPagesCacheView) and isinstance(cfg, _TQCfg):
            tqc = cfg.turboquant_config
            sig = (
                type(cfg),
                int(cfg.num_pages),
                int(cfg.page_size),
                int(cfg.num_kv_heads),
                int(cfg.k_headdim),
                int(cfg.v_headdim),
                int(cfg.data_parallel_size),
                int(cfg.max_model_length),
                int(getattr(tqc, "bits", 0)),
                getattr(tqc, "qjl_dim", None),
                int(getattr(tqc, "seed", 0)),
            )
            groups.setdefault(sig, []).append((i, cfg))
    for group in groups.values():
        if len(group) > 1:
            batch_views = _TQView.init_all_layers(
                config=group[0][1],
                num_layers=len(group),
                mesh=text_config.mesh,
                runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                layer_indices=[li for li, _ in group],
            )
            for (li, _), bv in zip(group, batch_views, strict=False):
                tq_batch_views[li] = bv
    return tq_batch_views


def _alloc_attention_view(
    *,
    view_class: type,
    config: tp.Any,
    layer_index: int,
    cache_mesh,
    text_config,
    dtype,
    quantizer,
    masking_details,
    starts,
):
    """Allocate a single attention cache view (Transformer, MLA, TurboQuant, Ragged, or Unified)."""
    from easydel.caching import (
        MLARaggedPagesCacheView,
        RaggedPagesCacheView,
        TransformerCacheView,
        UnifiedAttentionCacheView,
    )

    resolver = text_config.runtime_sharding_resolver
    common = dict(config=config, layer_index=layer_index, mesh=cache_mesh, runtime_sharding_resolver=resolver)
    if view_class is TransformerCacheView:
        return view_class.init(
            **common, dtype=dtype, quantizer=quantizer, masking_details=masking_details, starts=starts
        )
    if _is_cache_view_subclass(view_class, (RaggedPagesCacheView, MLARaggedPagesCacheView)):
        from easydel.caching.turboquant_ragged_page import (
            TurboQuantRaggedPagesCacheConfig,
            TurboQuantRaggedPagesCacheView,
        )

        if isinstance(config, TurboQuantRaggedPagesCacheConfig):
            return TurboQuantRaggedPagesCacheView.init(**common)
        extra = (
            {"with_indexer_pages": not _is_shared_indexer_layer(text_config, layer_index)}
            if view_class is MLARaggedPagesCacheView
            else {}
        )
        return view_class.init(**common, quantizer=quantizer, **extra)
    if view_class is UnifiedAttentionCacheView:
        return view_class.init(**common, quantizer=quantizer)
    raise ValueError(f"Unknown cache view class: {view_class}")


def _compute_extra_replicated_page_bytes(model, text_config, layer_indices, page_size, dtype) -> int:
    get_views = getattr(model, "get_operations_cache_view", None)
    if not layer_indices or not callable(get_views):
        return 0
    view_map = get_views()
    get_slots = getattr(model, "get_operations_cache_view_by_slot", None)
    slot_map = get_slots() if callable(get_slots) else {}
    raw_mesh = getattr(text_config.mesh, "jax_mesh", text_config.mesh)
    mesh_devices = getattr(raw_mesh, "devices", None)
    if mesh_devices is not None and not callable(mesh_devices):
        flat = np.asarray(mesh_devices, dtype=object).reshape(-1)
        is_tpu = bool(len(flat)) and getattr(flat[0], "platform", None) == "tpu"
    else:
        is_tpu = jax.default_backend() == "tpu"

    per_layer_extras: list[int] = []
    for idx in layer_indices:
        extra_fn = getattr(view_map.get(int(idx)), "extra_replicated_page_bytes_per_layer", None)
        fns = (
            (extra_fn,)
            if callable(extra_fn)
            else tuple(
                fn
                for cls in (slot_map.get(int(idx)) or {}).values()
                if callable(fn := getattr(cls, "extra_replicated_page_bytes_per_layer", None))
            )
        )
        per_layer_extras.append(
            sum(max(0, int(fn(text_config, page_size=page_size, kvdtype=dtype, is_tpu=is_tpu))) for fn in fns)
        )
    if not any(per_layer_extras):
        return 0
    return (sum(per_layer_extras) + len(per_layer_extras) - 1) // len(per_layer_extras)


class _GenCacheMixin:
    """Cache-config, budgeting, and view-allocation methods for :class:`EasyGenerationMixin`."""

    def _pp_stage_groups_for_cache_budget(
        self, layer_indices: tp.Iterable[int], *, total_layers: int
    ) -> list[list[int]]:
        """Group cache-bearing layers by their physical PP owner for sizing."""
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

    def _pp_stage_cache_layer_count(self, layer_indices: tp.Iterable[int], *, total_layers: int) -> int:
        """Return the worst-case cache-bearing layer count per physical PP stage."""
        return max(
            (len(g) for g in self._pp_stage_groups_for_cache_budget(layer_indices, total_layers=total_layers)), default=0
        )

    def _standard_ragged_layer_indices_for_cache_budget(self) -> list[int]:
        """Return sorted layer indices whose attention cache uses standard ragged pages."""
        from easydel.caching import ParallelHybridCacheView

        view_map, slot_map = self.get_operations_cache_view(), self.get_operations_cache_view_by_slot()
        return sorted(
            {
                int(idx)
                for idx, cls in view_map.items()
                if _is_standard_ragged_view_class(cls)
                or (
                    cls is ParallelHybridCacheView
                    and any(_is_standard_ragged_view_class(c) for c in slot_map.get(idx, {}).values())
                )
            }
        )

    def init_cache(
        self,
        batch_size: int,
        max_length: int,
        starts: int | None = None,
        shardings: dict | None = None,
        pad_token_id: int | None = None,
    ):
        """Initialize and return the appropriate inference cache for this model."""
        from easydel.caching import TransformerCache, TransformerCacheView

        text_config = self.config.get_text_config()
        cache_type = self.get_inference_cache_type()
        quantizer = self._quant_class(quantization_config=text_config.kv_cache_quantization_config)
        if cache_type == "transformer" and not _has_mixed_standard_ragged_geometry(text_config=text_config):
            config = self.create_transformer_cache_config(
                batch_size=batch_size, max_length=max_length, pad_token_id=pad_token_id
            )
            masking_details = text_config.get_mask_details()
            kv_shared = getattr(text_config, "get_kv_shared_layer_mapping", lambda: {})()
            views = []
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
                                masking_details=masking_details.get(layer_idx)
                                if isinstance(masking_details, dict)
                                else masking_details,
                            )
                        )
            cache = TransformerCache(views=views)
        else:
            cache = self.init_operations_cache(
                batch_size=batch_size,
                max_length=max_length,
                starts=starts,
                dtype=text_config.kvdtype,
                quantizer=quantizer,
                masking_details=text_config.get_mask_details() if cache_type != "ragged" else None,
            )
        return _apply_cache_shardings(cache, shardings, text_config.mesh)

    def get_inference_cache_type(self) -> str:
        """Determine the recommended cache type (``hybrid``, ``transformer``, or ``ragged``)."""
        return self.get_operations_cache_info().get_recommended_cache_type()

    def create_transformer_cache_config(
        self, batch_size: int, max_length: int, pad_token_id: int | None = None, layer_idx: int | None = None
    ):
        """Create :class:`TransformerCacheConfig` from model configuration."""
        from easydel.caching import TransformerCacheConfig

        text_config = self.config.get_text_config()
        phys_idx = layer_idx
        if layer_idx is not None and getattr(text_config, "is_looped", False):
            schedule = text_config.loop_layer_schedule
            if 0 <= int(layer_idx) < len(schedule):
                phys_idx = schedule[int(layer_idx)][0]
        num_kv_heads, key_dim, value_dim = _resolve_expanded_kv_cache_geometry(text_config, layer_idx=phys_idx)
        return TransformerCacheConfig.create(
            batch_size=batch_size,
            sequence_length=max_length,
            num_hidden_layers=getattr(text_config, "num_cache_layers", None)
            or getattr(text_config, "num_hidden_layers", 1),
            pad_token_id=getattr(text_config, "pad_token_id", 0) if pad_token_id is None else pad_token_id,
            num_heads=num_kv_heads,
            head_dim=key_dim if key_dim == value_dim else None,
            key_dim=key_dim,
            value_dim=value_dim,
        )

    def _call_create_recurrent_cache_config(self, *, batch_size: int, layer_idx: int | None = None):
        """Invoke ``create_recurrent_cache_config``, forwarding ``layer_idx`` when accepted."""
        fn = self.create_recurrent_cache_config
        try:
            params = inspect.signature(fn).parameters
            accepts = "layer_idx" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            accepts = False
        return fn(batch_size=batch_size, layer_idx=layer_idx) if accepts else fn(batch_size=batch_size)

    def create_recurrent_cache_config(self, batch_size: int, layer_idx: int | None = None):
        """Create :class:`RecurrentCacheConfig` auto-detected from model configuration."""
        from easydel.caching import RecurrentCacheConfig

        text_config = self.config.get_text_config()
        common = dict(
            num_hidden_layers=getattr(text_config, "num_cache_layers", None)
            or getattr(text_config, "num_hidden_layers", 1),
            partition_axis=getattr(text_config, "partition_axis", None) or PartitionAxis(),
            batch_size=batch_size,
        )

        # 0) Multi-conv / conv-only parallel hybrid layers (e.g., Inkling 2)
        if callable(layer_conv_dims_fn := getattr(text_config, "layer_conv_dims", None)):
            slot = 0 if layer_idx is None else int(layer_idx)
            conv_dims = tuple(int(d) for d in layer_conv_dims_fn(slot))
            slices_fn = getattr(text_config, "layer_conv_slices", None)
            if callable(slices_fn):
                conv_slices = tuple((int(s), int(e)) for s, e in slices_fn(slot))
            else:
                off, acc = 0, []
                for d in conv_dims:
                    acc.append((off, off + d))
                    off += d
                conv_slices = tuple(acc)
            shard_fn = getattr(text_config, "layer_conv_shard_head_axes", None)
            return RecurrentCacheConfig.create(
                **common,
                conv_dim=sum(conv_dims),
                conv_kernel_size=int(
                    getattr(text_config, "conv_kernel_size", None) or getattr(text_config, "d_conv", None) or 4
                ),
                recurrent_state_shape=None,
                conv_shard_head_axis=False,
                conv_slices=conv_slices,
                conv_buffer_dims=conv_dims,
                conv_buffer_shard_head_axes=tuple(bool(x) for x in shard_fn(slot))
                if callable(shard_fn)
                else (False,) * len(conv_dims),
            )

        # 1) Qwen3-Next / GatedDeltaRule-style linear attention
        if any(
            hasattr(text_config, n)
            for n in (
                "linear_num_value_heads",
                "linear_num_key_heads",
                "linear_key_head_dim",
                "linear_value_head_dim",
                "linear_conv_kernel_dim",
            )
        ):
            conv_dim = getattr(text_config, "linear_d_inner", None)
            if conv_dim is None:
                nk, hk = (
                    getattr(text_config, "linear_num_key_heads", None),
                    getattr(text_config, "linear_key_head_dim", None),
                )
                nv, hv = (
                    getattr(text_config, "linear_num_value_heads", None),
                    getattr(text_config, "linear_value_head_dim", None),
                )
                conv_dim = (
                    (nk * hk * 2 + nv * hv)
                    if (nk and hk and nv and hv)
                    else ((nk * hk) if (nk and hk) else getattr(text_config, "intermediate_size", 2048))
                )
            conv_kernel = getattr(text_config, "linear_conv_kernel_dim", None)
            conv_kernel = getattr(text_config, "d_conv", 4) if conv_kernel is None else conv_kernel
            num_heads = getattr(text_config, "linear_num_value_heads", None) or getattr(
                text_config, "linear_num_key_heads", None
            )
            head_dim = getattr(text_config, "linear_key_head_dim", None)
            d_state = getattr(text_config, "linear_d_state", None)
            d_state = (getattr(text_config, "linear_value_head_dim", None) or 64) if d_state is None else d_state
            shape = (
                (int(num_heads), int(head_dim), int(d_state))
                if (num_heads is not None and head_dim is not None)
                else (int(conv_dim), int(d_state))
            )
            return RecurrentCacheConfig.create(
                **common, conv_dim=int(conv_dim), conv_kernel_size=int(conv_kernel), recurrent_state_shape=shape
            )

        # 2) FalconH1 & 3) Mamba2
        for label, (h_attr, hd_attr, grp_attr, st_attr, cv_attr), inter_attrs, exp_attr in _MAMBA_STYLE_SPECS:
            if all(hasattr(text_config, n) for n in (h_attr, hd_attr, grp_attr, st_attr, cv_attr)):
                inter = next((v for n in inter_attrs if (v := getattr(text_config, n, None)) is not None), None)
                if inter is None:
                    hidden = getattr(text_config, "hidden_size", None)
                    if hidden is None:
                        raise ValueError(f"Could not infer intermediate_size for {label} recurrent cache config.")
                    inter = int(getattr(text_config, exp_attr, 2) * hidden)
                st, grp = int(getattr(text_config, st_attr)), int(getattr(text_config, grp_attr))
                return RecurrentCacheConfig.create(
                    **common,
                    conv_dim=int(inter + 2 * grp * st),
                    conv_kernel_size=int(getattr(text_config, cv_attr)),
                    recurrent_state_shape=(int(getattr(text_config, h_attr)), int(getattr(text_config, hd_attr)), st),
                )

        # 4) Mamba & 5) Generic fallback
        if all(hasattr(text_config, n) for n in ("state_size", "conv_kernel", "intermediate_size")):
            cd, ck, ds = int(text_config.intermediate_size), int(text_config.conv_kernel), int(text_config.state_size)
        else:
            cd, ck, ds = (
                int(getattr(text_config, "intermediate_size", 2048)),
                int(getattr(text_config, "d_conv", 4)),
                int(getattr(text_config, "state_size", 64)),
            )
        return RecurrentCacheConfig.create(**common, conv_dim=cd, conv_kernel_size=ck, recurrent_state_shape=(cd, ds))

    def create_kda_cache_config(self, batch_size: int, *, serving: bool = False):
        """Create :class:`KDACacheConfig` from model configuration."""
        from easydel.caching import KDACacheConfig
        from easydel.layers.linear_attention import kda_layer_spec
        from easydel.layers.linear_attention._kda import kda_serving_head_axes

        text_config = self.config.get_text_config()
        spec = kda_layer_spec(text_config)
        return KDACacheConfig.create(
            num_hidden_layers=getattr(text_config, "num_hidden_layers", 1),
            partition_axis=getattr(text_config, "partition_axis", None) or PartitionAxis(),
            batch_size=batch_size,
            key_dim=spec.key_dim,
            value_dim=spec.value_dim,
            d_conv=spec.d_conv,
            recurrent_state_shape=(spec.num_heads, spec.head_k_dim, spec.head_v_dim),
            head_shard_axes=kda_serving_head_axes(text_config, serving=serving),
        )

    def estimate_non_paged_cache_bytes_per_device(
        self, *, batch_size: int, dtype: jnp.dtype | None = None, serving: bool = True, headroom_ratio: float = 1.1
    ) -> int:
        """Estimate per-device HBM bytes needed by fixed-size recurrent/KDA cache layers."""
        from easydel.caching import KDACacheView, ParallelHybridCacheView, RecurrentCacheView

        batch_size = int(batch_size)
        view_map = self.get_operations_cache_view() if batch_size > 0 else None
        if not view_map:
            return 0
        text_config = self.config.get_text_config()
        rec_dtype = _resolve_recurrent_cache_dtype(text_config, _resolve_kvdtype(text_config, dtype))
        per_layer: dict[int, int] = {}
        for idx, view_cls in view_map.items():
            if view_cls is KDACacheView:
                cfg = self.create_kda_cache_config(batch_size=batch_size, serving=serving)
            elif view_cls is ParallelHybridCacheView or _is_cache_view_subclass(view_cls, RecurrentCacheView):
                cfg = self._call_create_recurrent_cache_config(batch_size=batch_size, layer_idx=int(idx))
            else:
                continue
            if callable(bytes_fn := getattr(cfg, "bytes_per_device", None)):
                per_layer[int(idx)] = int(bytes_fn(dtype=rec_dtype, mesh=text_config.mesh))
        if not per_layer:
            return 0
        groups = self._pp_stage_groups_for_cache_budget(
            list(per_layer), total_layers=_num_cache_layers(text_config, default=max(per_layer) + 1)
        )
        max_stage = max((sum(per_layer.get(int(i), 0) for i in g) for g in groups), default=sum(per_layer.values()))
        return int(max_stage * max(1.0, float(headroom_ratio)))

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
        """Create a standard :class:`RaggedPagesCacheConfig` for this model."""
        text_config = self.config.get_text_config()
        dtype = _resolve_kvdtype(text_config, dtype)
        num_kv_heads, key_dim, value_dim = _resolve_expanded_kv_cache_geometry(text_config)
        layer_indices = self._standard_ragged_layer_indices_for_cache_budget()

        if num_hidden_layers_override is not None:
            num_hidden_layers = int(num_hidden_layers_override)
        elif layer_indices:
            num_hidden_layers = self._pp_stage_cache_layer_count(
                layer_indices, total_layers=_num_cache_layers(text_config, default=max(layer_indices) + 1)
            )
        else:
            num_hidden_layers = _count_kv_layers(text_config)

        version = (
            "v2"
            if _normalize_attn_mechanism_value(getattr(text_config, "attn_mechanism", None))
            == "ragged_page_attention_v2"
            else "v3"
        )
        if _has_mixed_standard_ragged_geometry(text_config=text_config):
            rep, _ = _create_mixed_standard_ragged_page_cache_configs(
                text_config=text_config,
                max_length=max_length,
                page_size=page_size,
                hbm_utilization=hbm_utilization,
                dtype=dtype,
                version=version,
                max_cache_tokens=max_cache_tokens,
                reserved_bytes_per_device=reserved_bytes_per_device,
            )
            return rep

        return RaggedPagesCacheConfig.create(
            mesh=text_config.mesh,
            runtime_sharding_resolver=text_config.runtime_sharding_resolver,
            kvdtype=dtype,
            num_hidden_layers=max(1, int(num_hidden_layers or 1)),
            num_kv_heads=max(1, int(num_kv_heads or 1)),
            max_model_length=max_length,
            kv_head_dim_size=max(1, int(key_dim or 1)),
            k_headdim=max(1, int(key_dim or 1)),
            v_headdim=max(1, int(value_dim or 1)),
            hbm_utilization=hbm_utilization,
            page_size=page_size,
            version=version,
            max_cache_tokens=max_cache_tokens,
            extra_replicated_page_bytes_per_layer=_compute_extra_replicated_page_bytes(
                self, text_config, layer_indices, page_size, dtype
            ),
            reserved_bytes_per_device=reserved_bytes_per_device,
        )

    def num_draft_cache_layers(self) -> int:
        """Return the number of draft (nextn/MTP) layers writing into the paged attention pool."""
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
        """Create an MLA-specific :class:`MLARaggedPagesCacheConfig`."""
        text_config = self.config.get_text_config()
        dtype = _resolve_kvdtype(text_config, dtype)
        num_layers = max(
            1,
            int(num_hidden_layers_override) if num_hidden_layers_override is not None else _count_kv_layers(text_config),
        )

        kv_lora = next(
            (
                v
                for a in ("kv_lora_rank", "kv_lora_dim", "qk_nope_head_dim")
                if (v := getattr(text_config, a, None)) is not None
            ),
            None,
        )
        qk_rope = getattr(text_config, "qk_rope_head_dim", None)
        if kv_lora is None or int(kv_lora) <= 0:
            raise ValueError(
                "MLA ragged cache requires positive `kv_lora_rank` (or `kv_lora_dim` / `qk_nope_head_dim`) on text config."
            )
        if qk_rope is None or int(qk_rope) < 0:
            raise ValueError("MLA ragged cache requires non-negative `qk_rope_head_dim` on text config.")
        if (rope_w := getattr(text_config, "mla_cache_rope_width", None)) is not None:
            qk_rope = int(rope_w)
            if qk_rope < 0:
                raise ValueError(f"`mla_cache_rope_width` must be non-negative, got {rope_w}.")

        mla_heads = getattr(text_config, "num_attention_heads", None) or getattr(
            text_config, "num_key_value_heads", None
        )
        mla_heads = int(mla_heads) if mla_heads is not None and int(mla_heads) > 0 else 1

        indexer_kwargs: dict = dict(indexer_page_kwargs or {})
        index_kpool = int(getattr(text_config, "index_kpool", 1) or 1)
        index_hdim = int(getattr(text_config, "index_head_dim", 0) or 0)
        if not indexer_kwargs and index_kpool > 1 and index_hdim > 0:
            indexer_kwargs = dict(indexer_key_dim=index_hdim, indexer_gate_dim=index_hdim, indexer_kpool=index_kpool)
        if indexer_kwargs and int(indexer_kwargs.get("indexer_key_dim", 0) or 0) > 0:
            indexer_kwargs.setdefault(
                "indexer_num_layers",
                int(indexer_num_layers_override)
                if indexer_num_layers_override is not None
                else _count_full_indexer_kv_layers(text_config, num_layers),
            )

        return MLARaggedPagesCacheConfig.create(
            mesh=text_config.mesh,
            runtime_sharding_resolver=text_config.runtime_sharding_resolver,
            kvdtype=dtype,
            num_hidden_layers=num_layers,
            num_kv_heads=mla_heads,
            max_model_length=max_length,
            kv_lora_rank=int(kv_lora),
            qk_rope_head_dim=int(qk_rope),
            hbm_utilization=hbm_utilization,
            page_size=page_size,
            max_cache_tokens=max_cache_tokens,
            num_draft_layers=int(getattr(self, "num_draft_cache_layers", lambda: 0)()),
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
        """Create the paged-cache config matching the active attention mechanism."""
        mech = _normalize_attn_mechanism_value(getattr(self.config.get_text_config(), "attn_mechanism", None))
        builder = (
            self._create_mla_ragged_page_cache_config
            if mech in _MLA_MECHANISMS
            else self._create_standard_ragged_page_cache_config
        )
        return builder(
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
        """Create :class:`UnifiedAttentionCacheConfig` for serving-style unified attention."""
        text_config = self.config.get_text_config()
        dtype = _resolve_kvdtype(text_config, dtype)
        layer_list = (
            list(range(_num_cache_layers(text_config))) if layer_indices is None else [int(i) for i in layer_indices]
        )
        total = _num_cache_layers(text_config, default=len(layer_list))

        if _has_mixed_standard_ragged_geometry(text_config=text_config, layer_indices=layer_list):
            rep, _ = _create_mixed_standard_unified_attention_cache_configs(
                text_config=text_config,
                max_length=max_length,
                page_size=page_size,
                hbm_utilization=hbm_utilization,
                dtype=dtype,
                layer_indices=layer_list,
                stage_layer_groups=self._pp_stage_groups_for_cache_budget(layer_list, total_layers=total),
                max_cache_tokens=max_cache_tokens,
                reserved_bytes_per_device=reserved_bytes_per_device,
            )
            return rep

        num_kv_heads, head_dim = _resolve_standard_ragged_layer_geometry(text_config=text_config, layer_idx=None)
        charged = max(
            1,
            int(num_hidden_layers_override)
            if num_hidden_layers_override is not None
            else self._pp_stage_cache_layer_count(layer_list, total_layers=total),
        )
        return UnifiedAttentionCacheConfig.create(
            mesh=text_config.mesh,
            runtime_sharding_resolver=text_config.runtime_sharding_resolver,
            kvdtype=dtype,
            num_hidden_layers=charged,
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
        """Initialize per-layer cache configurations based on discovered operation types."""
        from easydel.caching import (
            KDACacheView,
            MLARaggedPagesCacheView,
            ParallelHybridCacheView,
            RecurrentCacheView,
            TransformerCacheView,
            UnifiedAttentionCacheView,
        )
        from easydel.layers.quantization import TurboQuantConfig

        text_config = self.config.get_text_config()
        view_map, slot_map = self.get_operations_cache_view(), self.get_operations_cache_view_by_slot()
        dtype = _resolve_kvdtype(text_config, dtype)
        num_layers = getattr(text_config, "num_cache_layers", None) or getattr(text_config, "num_hidden_layers", None)
        if num_layers is None:
            num_layers = (max(view_map.keys(), default=-1) + 1) if view_map else 0

        use_plan = pipeline_plan is not None and pipeline_plan.is_enabled
        max_cache_tokens = getattr(pipeline_plan, "max_cache_tokens", None)

        def _stage_groups(idxs):
            if not use_plan:
                return self._pp_stage_groups_for_cache_budget(idxs, total_layers=int(num_layers))
            groups: dict[int, list[int]] = collections.defaultdict(list)
            for idx in idxs:
                groups[int(pipeline_plan.layer_to_stage[int(idx)])].append(int(idx))
            return list(groups.values())

        def _stage_count(idxs):
            return max((len(g) for g in _stage_groups(idxs)), default=1)

        mla_idxs, ragged_idxs, unified_idxs, parallel_attn = _classify_operation_cache_layers(view_map, slot_map)
        needs_ragged, needs_mla, needs_unified = bool(ragged_idxs), bool(mla_idxs), bool(unified_idxs)

        shared_ragged = shared_mla = shared_unified = None
        per_layer_ragged: dict[int, RaggedPagesCacheConfig] = {}
        per_layer_unified: dict[int, UnifiedAttentionCacheConfig] = {}
        user_ragged = user_unified = False

        if ragged_config is not None:
            if isinstance(ragged_config, MLARaggedPagesCacheConfig):
                shared_mla, needs_mla = ragged_config, True
            elif isinstance(ragged_config, RaggedPagesCacheConfig):
                shared_ragged, needs_ragged, user_ragged = ragged_config, True, True
            else:
                raise TypeError(
                    f"`ragged_config` must be a RaggedPagesCacheConfig or MLARaggedPagesCacheConfig, got {type(ragged_config)}"
                )

        has_mixed_ragged = needs_ragged and _has_mixed_standard_ragged_geometry(
            text_config=text_config, layer_indices=ragged_idxs
        )
        has_mixed_unified = needs_unified and _has_mixed_standard_ragged_geometry(
            text_config=text_config, layer_indices=unified_idxs
        )
        kv_quant_cfg = getattr(text_config, "kv_cache_quantization_config", None)
        is_tq = isinstance(kv_quant_cfg, TurboQuantConfig)
        reserved = (
            self.estimate_non_paged_cache_bytes_per_device(batch_size=batch_size, dtype=dtype, serving=True)
            if (needs_ragged or needs_mla or needs_unified)
            else 0
        )
        base_budget = dict(
            max_length=max_length,
            page_size=page_size,
            hbm_utilization=hbm_utilization,
            max_cache_tokens=max_cache_tokens,
            reserved_bytes_per_device=reserved,
        )

        if needs_ragged and is_tq:
            from easydel.caching.turboquant_ragged_page import TurboQuantRaggedPagesCacheConfig

            if has_mixed_ragged:
                shared_ragged, per_layer_ragged = _create_mixed_turboquant_ragged_page_cache_configs(
                    text_config=text_config,
                    max_length=int(getattr(shared_ragged, "max_model_length", max_length)),
                    page_size=int(getattr(shared_ragged, "page_size", page_size)),
                    hbm_utilization=float(getattr(shared_ragged, "hbm_utilization", hbm_utilization)),
                    turboquant_config=getattr(shared_ragged, "turboquant_config", kv_quant_cfg),
                    layer_indices=ragged_idxs,
                    stage_layer_groups=_stage_groups(ragged_idxs),
                    max_cache_tokens=max_cache_tokens,
                    num_pages_override=getattr(shared_ragged, "num_pages", None) if user_ragged else None,
                    reserved_bytes_per_device=reserved,
                )
            elif shared_ragged is None:
                shared_ragged = TurboQuantRaggedPagesCacheConfig.create(
                    mesh=text_config.mesh,
                    runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                    turboquant_config=kv_quant_cfg,
                    num_hidden_layers=max(1, _stage_count(ragged_idxs)),
                    num_kv_heads=text_config.num_key_value_heads,
                    max_model_length=max_length,
                    kv_head_dim_size=text_config.head_dim,
                    hbm_utilization=hbm_utilization,
                    page_size=page_size,
                    reserved_bytes_per_device=reserved,
                )
        elif needs_ragged and not has_mixed_ragged and shared_ragged is None:
            shared_ragged = self._create_standard_ragged_page_cache_config(
                **base_budget, dtype=dtype, num_hidden_layers_override=max(1, _stage_count(ragged_idxs))
            )
        elif needs_ragged and has_mixed_ragged and not is_tq:
            cached = (
                None if use_plan else _get_cached_mixed_standard_ragged_configs(shared_ragged, layer_indices=ragged_idxs)
            )
            if cached is not None:
                per_layer_ragged = cached
            else:
                default_ver = (
                    "v2"
                    if _normalize_attn_mechanism_value(getattr(text_config, "attn_mechanism", None))
                    == "ragged_page_attention_v2"
                    else "v3"
                )
                shared_ragged, per_layer_ragged = _create_mixed_standard_ragged_page_cache_configs(
                    text_config=text_config,
                    max_length=max_length,
                    page_size=int(getattr(shared_ragged, "page_size", page_size)),
                    hbm_utilization=float(getattr(shared_ragged, "hbm_utilization", hbm_utilization)),
                    dtype=getattr(shared_ragged, "kvdtype", dtype),
                    version=getattr(shared_ragged, "version", default_ver),
                    layer_indices=ragged_idxs,
                    num_pages_override=getattr(shared_ragged, "num_pages", None) if user_ragged else None,
                    stage_layer_groups=_stage_groups(ragged_idxs),
                    max_cache_tokens=max_cache_tokens,
                    reserved_bytes_per_device=reserved,
                )

        if needs_mla and shared_mla is None:
            shared_mla = min(
                (
                    self._create_mla_ragged_page_cache_config(
                        **base_budget,
                        dtype=dtype,
                        num_hidden_layers_override=max(1, len(group)),
                        indexer_num_layers_override=sum(not _is_shared_indexer_layer(text_config, i) for i in group),
                    )
                    for group in (_stage_groups(mla_idxs) or [[]])
                ),
                key=lambda cfg: cfg.num_pages,
            )

        if needs_unified:
            if unified_config is not None:
                if not isinstance(unified_config, UnifiedAttentionCacheConfig):
                    raise TypeError(
                        f"`unified_config` must be a UnifiedAttentionCacheConfig, got {type(unified_config)}"
                    )
                shared_unified, user_unified = unified_config, True
            if has_mixed_unified:
                shared_unified, per_layer_unified = _create_mixed_standard_unified_attention_cache_configs(
                    text_config=text_config,
                    max_length=int(getattr(shared_unified, "max_model_length", max_length)),
                    page_size=int(getattr(shared_unified, "page_size", page_size)),
                    hbm_utilization=float(getattr(shared_unified, "hbm_utilization", hbm_utilization)),
                    dtype=getattr(shared_unified, "kvdtype", dtype),
                    layer_indices=unified_idxs,
                    num_pages_override=getattr(shared_unified, "num_pages", None) if user_unified else None,
                    stage_layer_groups=_stage_groups(unified_idxs),
                    max_cache_tokens=max_cache_tokens,
                    reserved_bytes_per_device=reserved,
                )
            elif shared_unified is None:
                shared_unified = self.create_unified_attention_cache_config(
                    **base_budget,
                    dtype=dtype,
                    layer_indices=unified_idxs,
                    num_hidden_layers_override=_stage_count(unified_idxs),
                )

        def _cap(cfg):
            if cfg is None or max_cache_tokens is None:
                return cfg
            pages = cap_paged_cache_pages(
                cfg.num_pages,
                page_size=cfg.page_size,
                data_parallel_size=cfg.data_parallel_size,
                max_cache_tokens=max_cache_tokens,
            )
            return cfg if pages == cfg.num_pages else cfg.replace(num_pages=pages)

        shared_ragged, shared_mla, shared_unified = _cap(shared_ragged), _cap(shared_mla), _cap(shared_unified)
        per_layer_ragged = {i: _cap(c) for i, c in per_layer_ragged.items()}
        per_layer_unified = {i: _cap(c) for i, c in per_layer_unified.items()}

        def _attn_cfg(cls: type, idx: int):
            if cls is MLARaggedPagesCacheView:
                return shared_mla
            if _is_standard_ragged_view_class(cls):
                return per_layer_ragged.get(idx, shared_ragged)
            if cls is UnifiedAttentionCacheView:
                return per_layer_unified.get(idx, shared_unified)
            if cls is TransformerCacheView:
                return self.create_transformer_cache_config(batch_size=batch_size, max_length=max_length, layer_idx=idx)
            return None

        serving_kda = ragged_config is not None or unified_config is not None
        with self.mesh:
            views_config: list[tp.Any] = [None] * num_layers
            for idx in range(num_layers):
                vc = view_map.get(idx)
                if vc is None:
                    continue
                if vc is ParallelHybridCacheView:
                    ac = parallel_attn[idx]
                    t_cfg = _attn_cfg(ac, idx)
                    if t_cfg is None:
                        raise ValueError(
                            f"Failed to resolve attention cache config for ParallelHybrid layer {idx} (attention view class: {ac})."
                        )
                    views_config[idx] = (
                        t_cfg,
                        self._call_create_recurrent_cache_config(batch_size=batch_size, layer_idx=idx),
                    )
                elif _is_cache_view_subclass(vc, RecurrentCacheView):
                    views_config[idx] = self._call_create_recurrent_cache_config(batch_size=batch_size, layer_idx=idx)
                elif vc is KDACacheView:
                    views_config[idx] = self.create_kda_cache_config(batch_size=batch_size, serving=serving_kda)
                elif vc in (
                    TransformerCacheView,
                    MLARaggedPagesCacheView,
                    UnifiedAttentionCacheView,
                ) or _is_standard_ragged_view_class(vc):
                    cfg = _attn_cfg(vc, idx)
                    if cfg is None and vc is MLARaggedPagesCacheView:
                        raise ValueError(f"Missing MLARaggedPagesCacheConfig for layer {idx}.")
                    if cfg is None and _is_standard_ragged_view_class(vc):
                        raise ValueError(f"Missing RaggedPagesCacheConfig for layer {idx}.")
                    views_config[idx] = cfg
                else:
                    raise ValueError(f"Unknown cache view class: {vc}")
        return views_config

    def init_operations_cache(
        self,
        batch_size: int,
        max_length: int,
        *,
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
        """Initialize a :class:`HybridCache` with per-layer views matching each operation."""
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
        view_map, slot_map = self.get_operations_cache_view(), self.get_operations_cache_view_by_slot()
        if masking_details is None:
            masking_details = getattr(text_config, "get_mask_details", lambda: None)()

        def _mask_for(i: int):
            if not isinstance(masking_details, dict):
                return masking_details
            if i in masking_details:
                return masking_details.get(i)
            if getattr(text_config, "is_looped", False) and 0 <= i < len(text_config.loop_layer_schedule):
                return masking_details.get(text_config.loop_layer_schedule[i][0])
            return None

        dtype = _resolve_kvdtype(text_config, dtype)
        rec_dtype = _resolve_recurrent_cache_dtype(text_config, dtype)

        with self.mesh:
            num_layers = getattr(text_config, "num_cache_layers", None) or getattr(
                text_config, "num_hidden_layers", None
            )
            if num_layers is None:
                num_layers = (max(view_map.keys(), default=-1) + 1) if view_map else 0
            kv_shared = getattr(text_config, "get_kv_shared_layer_mapping", lambda: {})()
            views: list[tp.Any] = [None] * num_layers
            tq_batch = _batch_init_turboquant_views(self, views_config, view_map, num_layers, text_config, pipeline_plan)

            # Allocate fixed-size recurrent/KDA states before large paged KV pools.
            def _is_fixed(i: int) -> bool:
                vc = view_map.get(i)
                return vc is KDACacheView or _is_cache_view_subclass(vc, RecurrentCacheView)

            order = [i for i in range(num_layers) if _is_fixed(i)] + [i for i in range(num_layers) if not _is_fixed(i)]

            for idx in order:
                if int(idx) in kv_shared:
                    continue
                if idx in tq_batch:
                    views[idx] = tq_batch[idx]
                    continue
                vc = view_map.get(idx)
                if vc is None:
                    continue
                cfg = views_config[idx]
                assert cfg is not None, f"Missing config for layer {idx}"

                cache_mesh, stage_ctx = _stage_mesh_and_ctx(self, idx, num_layers, text_config, pipeline_plan)
                with stage_ctx:
                    if vc is ParallelHybridCacheView:
                        t_cfg, r_cfg = cfg
                        attn_cls: type = (
                            MLARaggedPagesCacheView
                            if isinstance(t_cfg, MLARaggedPagesCacheConfig)
                            else next(
                                (c for c in slot_map.get(idx, {}).values() if _is_standard_ragged_view_class(c)),
                                RaggedPagesCacheView,
                            )
                            if isinstance(t_cfg, RaggedPagesCacheConfig)
                            else UnifiedAttentionCacheView
                            if isinstance(t_cfg, UnifiedAttentionCacheConfig)
                            else TransformerCacheView
                        )
                        views[idx] = ParallelHybridCacheView(
                            transformer=_alloc_attention_view(
                                view_class=attn_cls,
                                config=t_cfg,
                                layer_index=idx,
                                cache_mesh=cache_mesh,
                                text_config=text_config,
                                dtype=dtype,
                                quantizer=quantizer,
                                masking_details=_mask_for(idx),
                                starts=starts,
                            ),
                            recurrent=RecurrentCacheView.init(config=r_cfg, layer_index=idx, dtype=rec_dtype),
                            layer_index=idx,
                        )
                    elif _is_cache_view_subclass(vc, RecurrentCacheView) or vc is KDACacheView:
                        views[idx] = vc.init(config=cfg, layer_index=idx, dtype=rec_dtype)
                    else:
                        views[idx] = _alloc_attention_view(
                            view_class=vc,
                            config=cfg,
                            layer_index=idx,
                            cache_mesh=cache_mesh,
                            text_config=text_config,
                            dtype=dtype,
                            quantizer=quantizer,
                            masking_details=_mask_for(idx),
                            starts=starts,
                        )

            num_draft = int(getattr(self, "num_draft_cache_layers", lambda: 0)())
            base_mla = next((v for v in reversed(views) if isinstance(v, MLARaggedPagesCacheView)), None)
            if num_draft > 0 and base_mla is not None:
                draft_mesh, draft_ctx = _stage_mesh_and_ctx(self, num_layers - 1, num_layers, text_config, pipeline_plan)
                with draft_ctx:
                    views.extend(
                        MLARaggedPagesCacheView.init(
                            config=base_mla.metadata,
                            layer_index=num_layers + i,
                            mesh=draft_mesh,
                            runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                            quantizer=quantizer,
                        )
                        for i in range(num_draft)
                    )
            return HybridCache(views=views)

    @cached_property
    def _quant_class(self):
        """Cached accessor for :class:`EasyQuantizer`."""
        from easydel.layers.quantization._quants import EasyQuantizer

        return EasyQuantizer
