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

"""KV-cache specification interfaces, grouping, and runtime page-budget estimation for eSurge."""

import copy
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from jax import numpy as jnp

from ..utils import cdiv, get_dtype_size
from .dp_sharding import dp_shard_page_bounds, pages_per_dp_shard, usable_pages_count

if TYPE_CHECKING:
    from easydel.infra.base_config import EasyDeLBaseConfig


@dataclass
class CacheSpec:
    """Base KV-cache specification describing per-layer page geometry."""

    page_size: int

    @property
    def type_id(self) -> str:
        raise NotImplementedError

    @property
    def page_size_bytes(self) -> int:
        raise NotImplementedError

    def max_memory_usage_bytes(self, *args, **kwargs) -> int:
        raise NotImplementedError

    @classmethod
    def merge(cls, specs: list[Self]) -> Self:
        """Merge specs sharing the same ``type_id`` into a single representative spec."""
        assert all(spec.type_id == specs[0].type_id for spec in specs[1:]), (
            "All layers in the same KV cache group must share the same type_id."
        )
        return copy.deepcopy(specs[0])


@dataclass
class AttentionSpec(CacheSpec):
    """Base specification for attention KV caches (full, sliding-window, chunked-local)."""

    num_kv_heads: int
    head_size: int
    dtype: jnp.dtype
    use_mla: bool

    @property
    def page_size_bytes(self) -> int:
        """Bytes per page (1x for MLA latent storage, 2x for separate K and V)."""
        return (
            (1 if self.use_mla else 2) * self.page_size * self.num_kv_heads * self.head_size * get_dtype_size(self.dtype)
        )


@dataclass
class FullAttentionSpec(AttentionSpec):
    """KV-cache specification for full causal attention layers."""

    sliding_window: int | None = None
    attention_chunk_size: int | None = None

    @property
    def type_id(self) -> str:
        return f"full_attention_{self.page_size}_{self.page_size_bytes}"

    def max_memory_usage_bytes(self, max_model_len: int, **kwargs) -> int:
        return cdiv(max_model_len, self.page_size) * self.page_size_bytes

    @classmethod
    def merge_window_sizes(cls, window_sizes: set[int]) -> int | None:
        if len(window_sizes) == 0:
            return None
        if len(window_sizes) == 1:
            return window_sizes.pop()
        raise ValueError("All attention layers in the same KV cache group must have the same window size.")

    @classmethod
    def merge(cls, specs: list[Self]) -> Self:
        merged = super().merge(specs)
        merged.sliding_window = cls.merge_window_sizes({s.sliding_window for s in specs if s.sliding_window is not None})
        merged.attention_chunk_size = cls.merge_window_sizes(
            {s.attention_chunk_size for s in specs if s.attention_chunk_size is not None}
        )
        assert (merged.sliding_window is not None) + (merged.attention_chunk_size is not None) <= 1, (
            "Model with both sliding window layers and chunked local attention layers is not supported."
        )
        return merged


@dataclass
class ChunkedLocalAttentionSpec(AttentionSpec):
    """KV-cache specification for chunked local attention layers."""

    attention_chunk_size: int

    @property
    def type_id(self) -> str:
        return f"local_attention_{self.attention_chunk_size}_{self.page_size}_{self.page_size_bytes}"

    def max_memory_usage_bytes(self, max_model_len: int, max_num_batched_tokens: int, **kwargs) -> int:
        num_tokens = min(self.attention_chunk_size + max_num_batched_tokens, max_model_len)
        return cdiv(num_tokens, self.page_size) * self.page_size_bytes


@dataclass
class SlidingWindowSpec(AttentionSpec):
    """KV-cache specification for sliding-window attention layers (MLA unsupported)."""

    sliding_window: int

    def __post_init__(self) -> None:
        assert not self.use_mla, "MLA is not supported for sliding window"

    @property
    def type_id(self) -> str:
        return f"sliding_window_{self.sliding_window}_{self.page_size}_{self.page_size_bytes}"

    def max_memory_usage_bytes(self, max_model_len: int, max_num_batched_tokens: int, **kwargs) -> int:
        num_tokens = min(self.sliding_window - 1 + max_num_batched_tokens, max_model_len)
        return (cdiv(num_tokens, self.page_size) + 1) * self.page_size_bytes


@dataclass
class CacheGroupSpec:
    """Group of layers sharing a KV-cache spec and page table."""

    kv_cache_spec: CacheSpec
    layer_names: list[str] | None = None


@dataclass
class CacheGroupsConfig:
    """Complete KV-cache page pool size and group specifications."""

    num_pages: int
    kv_cache_groups: list[CacheGroupSpec]


@dataclass(frozen=True)
class RuntimePageBudgetEstimate:
    """Window-aware runtime page-budget estimate for eSurge."""

    pages_per_request: int
    max_num_seqs: int
    usable_pages: int
    per_group_pages: tuple[int, ...]


def _estimate_group_pages_per_request(
    kv_cache_spec: CacheSpec,
    *,
    max_model_len: int,
    max_num_batched_tokens: int,
) -> int:
    page_size_bytes = int(getattr(kv_cache_spec, "page_size_bytes", 0) or 0)
    if page_size_bytes <= 0:
        raise ValueError(f"Cache spec {type(kv_cache_spec).__name__} returned non-positive page_size_bytes")
    max_bytes = int(
        kv_cache_spec.max_memory_usage_bytes(
            max_model_len=int(max_model_len),
            max_num_batched_tokens=int(max_num_batched_tokens),
        )
    )
    return max(1, cdiv(max_bytes, page_size_bytes))


def estimate_runtime_page_budget(
    *,
    num_pages: int,
    kv_cache_groups: list[CacheGroupSpec],
    max_model_len: int,
    max_num_batched_tokens: int,
    data_parallel_size: int = 1,
) -> RuntimePageBudgetEstimate:
    """Estimate window-aware max-length concurrency from KV-cache groups and DP shard bounds."""
    groups = list(kv_cache_groups)
    usable_pages = usable_pages_count(num_pages)
    if not groups:
        return RuntimePageBudgetEstimate(
            pages_per_request=0, max_num_seqs=max(1, usable_pages), usable_pages=usable_pages, per_group_pages=()
        )

    max_model_len = max(1, int(max_model_len))
    max_num_batched_tokens = max(1, min(int(max_num_batched_tokens), max_model_len))
    num_pages = int(num_pages)
    data_parallel_size = max(1, int(data_parallel_size))

    per_group_pages = tuple(
        _estimate_group_pages_per_request(
            g.kv_cache_spec, max_model_len=max_model_len, max_num_batched_tokens=max_num_batched_tokens
        )
        for g in groups
    )
    pages_per_request = int(sum(per_group_pages))
    if pages_per_request <= 0 or usable_pages <= 0:
        max_num_seqs = 1
    elif (per_shard := pages_per_dp_shard(num_pages, data_parallel_size)) is None:
        max_num_seqs = max(1, usable_pages // pages_per_request)
    else:
        total = sum(
            max(0, hi - lo) // pages_per_request
            for shard_idx in range(data_parallel_size)
            for lo, hi in (dp_shard_page_bounds(shard_idx, per_shard),)
        )
        max_num_seqs = max(1, total)

    return RuntimePageBudgetEstimate(
        pages_per_request=pages_per_request,
        max_num_seqs=max_num_seqs,
        usable_pages=usable_pages,
        per_group_pages=per_group_pages,
    )


def _resolve_positive_layer_config_value(
    config: "EasyDeLBaseConfig",
    attribute_names: tuple[str, ...],
    *,
    layer_idx: int | None = None,
) -> int | None:
    for attr in attribute_names:
        val = getattr(config, attr, None)
        if isinstance(val, (list, tuple)):
            if not val:
                continue
            idx = 0 if layer_idx is None else layer_idx
            if not (0 <= idx < len(val)):
                continue
            val = val[idx]
        if val is None:
            continue
        try:
            ival = int(val)
        except (TypeError, ValueError):
            continue
        if ival > 0:
            return ival
    return None


def _resolve_layer_attention_geometry(
    config: "EasyDeLBaseConfig",
    layer_idx: int,
    default_num_kv_heads: int,
    default_head_size: int,
) -> tuple[int, int]:
    """Resolve per-layer ``(num_kv_heads, head_size)`` honoring ``layer_kv_shape`` and hybrid overrides."""
    layer_kv_shape_fn = getattr(config, "layer_kv_shape", None)
    if layer_idx >= 0 and callable(layer_kv_shape_fn):
        try:
            kv_shape = layer_kv_shape_fn(int(layer_idx))
        except (IndexError, TypeError, ValueError):
            kv_shape = None
        if isinstance(kv_shape, (tuple, list)) and len(kv_shape) == 2:
            h, d = int(kv_shape[0]), int(kv_shape[1])
            if h > 0 and d > 0:
                return h, d

    resolved_heads = _resolve_positive_layer_config_value(
        config, ("num_kv_heads", "num_key_value_heads"), layer_idx=layer_idx
    )
    num_kv_heads = int(resolved_heads) if resolved_heads is not None else int(default_num_kv_heads)
    head_size = int(default_head_size)

    layer_types = getattr(config, "effective_layer_types", None) or getattr(config, "layer_types", None)
    if not isinstance(layer_types, (list, tuple)) or not (0 <= layer_idx < len(layer_types)):
        return num_kv_heads, head_size

    layer_type = str(layer_types[layer_idx]).lower()
    if layer_type == "full_attention":
        if (gdim := getattr(config, "global_head_dim", None)) is not None and int(gdim) > 0:
            head_size = int(gdim)
        if bool(getattr(config, "attention_k_eq_v", False)):
            if (gheads := getattr(config, "num_global_key_value_heads", None)) is not None and int(gheads) > 0:
                num_kv_heads = int(gheads)
    elif "sliding" in layer_type:
        if (sheads := getattr(config, "swa_num_key_value_heads", None)) is not None and int(sheads) > 0:
            num_kv_heads = int(sheads)
        if (sdim := getattr(config, "swa_head_dim", None)) is not None and int(sdim) > 0:
            head_size = int(sdim)

    return num_kv_heads, head_size


def create_kv_cache_specs_from_config(
    config: "EasyDeLBaseConfig",
    page_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: jnp.dtype,
    use_mla: bool = False,
) -> list[CacheGroupSpec]:
    """Convert ``config.get_mask_details()`` into grouped ``CacheGroupSpec`` entries."""
    from easydel.infra.utils import AttnMaskType

    def _default_group() -> list[CacheGroupSpec]:
        return [
            CacheGroupSpec(
                kv_cache_spec=FullAttentionSpec(
                    page_size=page_size,
                    num_kv_heads=num_kv_heads,
                    head_size=head_size,
                    dtype=dtype,
                    use_mla=use_mla,
                ),
                layer_names=None,
            )
        ]

    mask_details = config.get_mask_details() if hasattr(config, "get_mask_details") else None
    if not mask_details:
        return _default_group()

    groups: dict[tuple[AttnMaskType, int | None, int | None, int, int], list[int]] = defaultdict(list)
    linear_layers: list[int] = []
    for layer_idx, detail in mask_details.items():
        mask_type = detail.mask_type
        if mask_type == AttnMaskType.LINEAR:
            linear_layers.append(int(layer_idx))
            continue
        layer_kv_heads, layer_head_size = _resolve_layer_attention_geometry(
            config=config, layer_idx=int(layer_idx), default_num_kv_heads=num_kv_heads, default_head_size=head_size
        )
        detail_size, detail_chunks = detail.size, detail.chunks
        if mask_type == AttnMaskType.CHUNK:
            mask_type = AttnMaskType.FULL
        if mask_type == AttnMaskType.FULL:
            detail_size = detail_chunks = None
        groups[(mask_type, detail_size, detail_chunks, layer_kv_heads, layer_head_size)].append(int(layer_idx))

    if linear_layers:
        full_key = next((k for k in groups if k[0] == AttnMaskType.FULL), None)
        if full_key is not None:
            groups[full_key].extend(linear_layers)
            groups[full_key].sort()
        else:
            groups[(AttnMaskType.FULL, None, None, int(num_kv_heads), int(head_size))].extend(sorted(linear_layers))

    specs: list[CacheGroupSpec] = []
    for (mask_type, sliding_window, _chunk_size, group_kv_heads, group_head_size), layer_indices in groups.items():
        layer_names = [f"layer.{idx}" for idx in layer_indices]
        if mask_type == AttnMaskType.FULL:
            spec: CacheSpec = FullAttentionSpec(
                page_size=page_size,
                num_kv_heads=group_kv_heads,
                head_size=group_head_size,
                dtype=dtype,
                use_mla=use_mla,
            )
        elif mask_type == AttnMaskType.SLIDING:
            if sliding_window is None:
                raise ValueError(f"Sliding window size is required for sliding attention layers: {layer_names}")
            spec = SlidingWindowSpec(
                page_size=page_size,
                num_kv_heads=group_kv_heads,
                head_size=group_head_size,
                dtype=dtype,
                use_mla=False,
                sliding_window=sliding_window,
            )
        else:
            raise ValueError(f"Unknown attention mask type: {mask_type}")
        specs.append(CacheGroupSpec(kv_cache_spec=spec, layer_names=layer_names))

    return specs or _default_group()
