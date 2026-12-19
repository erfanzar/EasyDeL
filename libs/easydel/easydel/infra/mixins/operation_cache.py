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

"""Operation-cache requirement discovery layered onto :class:`EasyDeLBaseModule`.

Walks a model's SpectraX module graph (or falls back to config) to discover
per-layer attention and recurrent operations, intersect their supported
:class:`CacheType` flags, and select the appropriate cache class/views.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from easydel.caching.budget import PagedCacheBudget, cap_paged_cache_pages, compute_paged_cache_budget
from easydel.operations import OperationRegistry
from easydel.operations.requirements import (
    CacheType,
    ExecutionMode,
    MetadataField,
    OperationRequirements,
)

__all__ = [
    "LayerOperationInfo",
    "OperationCacheMixin",
    "OperationsCacheInfo",
    "PagedCacheBudget",
    "cap_paged_cache_pages",
    "compute_paged_cache_budget",
]


def _classify_cache_types(supported: CacheType) -> tuple[bool, bool]:
    """Return ``(supports_attention, is_recurrent)`` for a :class:`CacheType` flag set."""
    supports_attention = CacheType.TRANSFORMER in supported or CacheType.RAGGED_PAGES in supported
    is_recurrent = CacheType.RECURRENT in supported and not supports_attention
    return supports_attention, is_recurrent


def _first_impl_name(op) -> str:
    name = op.get_impl_name()
    return name[0] if isinstance(name, tuple) else name


def _parse_int_segment(elem) -> int | None:
    if isinstance(elem, int):
        return elem
    if isinstance(elem, str) and elem.isdigit():
        return int(elem)
    return None


@dataclass
class LayerOperationInfo:
    """Cache and metadata requirements for a single cache-bearing operation slot in a layer."""

    layer_index: int
    slot: str | None
    layer_type: str
    operation_name: str
    requirements: OperationRequirements
    supported_cache_types: CacheType
    decode_operation_name: str | None = None
    requires_kv_cache: bool = True
    requires_state_cache: bool = False

    @property
    def is_attention_layer(self) -> bool:
        """Whether this slot requires a cache and supports TRANSFORMER or RAGGED_PAGES."""
        supports_attention, _ = _classify_cache_types(self.supported_cache_types)
        return self.requirements.cache.requires_cache and supports_attention

    @property
    def is_recurrent_layer(self) -> bool:
        """Whether this slot requires a cache and supports RECURRENT without attention caches."""
        if not self.requirements.cache.requires_cache:
            return False
        _, is_recurrent = _classify_cache_types(self.supported_cache_types)
        return is_recurrent

    @property
    def has_separate_decode(self) -> bool:
        """Whether prefill and decode use distinct operation implementations."""
        return self.decode_operation_name is not None and self.decode_operation_name != self.operation_name


@dataclass
class OperationsCacheInfo:
    """Aggregated cache requirements across all discovered layers of a model."""

    layers: list[LayerOperationInfo] = field(default_factory=list)
    prefill_operation: str = ""
    decode_operation: str = ""
    combined_cache_types: CacheType = field(default_factory=CacheType.any)
    combined_metadata: MetadataField = field(default_factory=MetadataField.basic)
    is_hybrid_model: bool = False
    supports_ragged_pages: bool = False
    supports_transformer_cache: bool = False
    requires_hybrid_cache: bool = False
    requires_state_management: bool = False
    has_separate_decode_ops: bool = False

    @property
    def requires_ragged_pages(self) -> bool:
        """Deprecated alias for :attr:`supports_ragged_pages`."""
        return self.supports_ragged_pages

    @property
    def requires_transformer_cache(self) -> bool:
        """Deprecated alias for :attr:`supports_transformer_cache`."""
        return self.supports_transformer_cache

    @property
    def num_attention_layers(self) -> int:
        """Count of attention-based layers."""
        return sum(1 for layer in self.layers if layer.is_attention_layer)

    @property
    def num_recurrent_layers(self) -> int:
        """Count of recurrent/linear attention layers."""
        return sum(1 for layer in self.layers if layer.is_recurrent_layer)

    @property
    def attention_ratio(self) -> float:
        """Fraction of layers that use attention (``1.0`` when ``layers`` is empty)."""
        return 1.0 if not self.layers else self.num_attention_layers / len(self.layers)

    def get_recommended_cache_type(self) -> str:
        """Return the recommended cache kind: ``"hybrid"``, ``"transformer"``, or ``"ragged"``."""
        if self.requires_hybrid_cache or self.requires_state_management:
            return "hybrid"
        if self.supports_transformer_cache:
            return "transformer"
        if self.supports_ragged_pages:
            return "ragged"
        return "transformer"

    def get_layer_by_index(self, index: int) -> LayerOperationInfo | None:
        """Return the first :class:`LayerOperationInfo` matching ``index``, or ``None``."""
        for layer in self.layers:
            if layer.layer_index == index:
                return layer
        return None

    def get_layers_by_index(self, index: int) -> list[LayerOperationInfo]:
        """Return all :class:`LayerOperationInfo` entries matching ``index`` (slot-aware)."""
        return [layer for layer in self.layers if layer.layer_index == index]


class OperationCacheMixin:
    """Mixin providing dynamic and config-based operation cache discovery for :class:`EasyDeLBaseModule`."""

    def _get_operation_requirements(
        self,
        name: str | None,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements | None:
        """Look up :class:`OperationRequirements` for ``name`` in :class:`OperationRegistry`."""
        if name is None:
            return None
        try:
            op_class: type | None = OperationRegistry.get(name.lower())
            if op_class is not None:
                return op_class.get_requirements(mode)
        except ValueError:
            pass
        return None

    def get_operations_cache_info(
        self,
        mode: ExecutionMode = ExecutionMode.MIXED,
        dynamic: bool = True,
    ) -> OperationsCacheInfo:
        """Discover per-layer operations and combined cache requirements.

        Args:
            mode: Execution mode (``PREFILL``, ``DECODE``, or ``MIXED``).
            dynamic: Inspect the live module graph when ``True`` (falling back to config if empty).

        Returns:
            Aggregated :class:`OperationsCacheInfo`.
        """
        if dynamic:
            info = self.get_operations_cache_info_dynamic(mode)
            if info.layers:
                return info
        return self._get_operations_cache_info_from_config(mode)

    def _get_operations_cache_info_from_config(self, mode: ExecutionMode = ExecutionMode.MIXED) -> OperationsCacheInfo:
        """Infer :class:`OperationsCacheInfo` statically from ``self.config``."""
        config = getattr(self, "config", None)
        if config is None:
            return OperationsCacheInfo()

        attn_mechanism = getattr(config, "attn_mechanism", None)
        decode_attn_mechanism = getattr(config, "decode_attn_mechanism", None)
        if hasattr(attn_mechanism, "value"):
            attn_mechanism = str(attn_mechanism.value)
        if hasattr(decode_attn_mechanism, "value"):
            decode_attn_mechanism = str(decode_attn_mechanism.value)

        prefill_op = attn_mechanism or "vanilla"
        decode_op = decode_attn_mechanism or prefill_op

        text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
        layer_types = getattr(text_config, "effective_layer_types", None) or getattr(text_config, "layer_types", None)
        num_hidden_layers = getattr(text_config, "num_cache_layers", None) or getattr(
            text_config, "num_hidden_layers", 1
        )

        def _resolve_pair(p_op: str, d_op: str):
            p_reqs = self._get_operation_requirements(p_op, ExecutionMode.PREFILL) or OperationRequirements.default(p_op)
            d_reqs = self._get_operation_requirements(d_op, ExecutionMode.DECODE) or OperationRequirements.default(d_op)
            p_attn, p_rec = _classify_cache_types(p_reqs.cache.supported)
            d_attn, d_rec = _classify_cache_types(d_reqs.cache.supported)
            reqs = p_reqs | d_reqs
            requires_kv = (p_reqs.cache.requires_cache and p_attn) or (d_reqs.cache.requires_cache and d_attn)
            return reqs, (p_attn or d_attn), (p_rec or d_rec), requires_kv

        layers: list[LayerOperationInfo] = []
        combined_cache = CacheType.any()
        combined_metadata = MetadataField.NONE
        has_attention = False
        has_recurrent = False

        if layer_types is not None:
            for idx, layer_type in enumerate(layer_types):
                type_reqs = self._get_operation_requirements(layer_type, ExecutionMode.PREFILL)
                op_name = layer_type if type_reqs is not None else prefill_op
                layer_decode_op = decode_op if decode_op != prefill_op else op_name
                reqs, layer_attn, layer_rec, requires_kv = _resolve_pair(op_name, layer_decode_op)
                layers.append(
                    LayerOperationInfo(
                        layer_index=idx,
                        slot=None,
                        layer_type=layer_type,
                        operation_name=op_name,
                        decode_operation_name=layer_decode_op if layer_decode_op != op_name else None,
                        requirements=reqs,
                        supported_cache_types=reqs.cache.supported,
                        requires_kv_cache=requires_kv,
                        requires_state_cache=layer_rec,
                    )
                )
                combined_cache &= reqs.cache.supported
                combined_metadata |= reqs.metadata.required
                has_attention |= layer_attn
                has_recurrent |= layer_rec
        else:
            reqs, has_attention, has_recurrent, requires_kv = _resolve_pair(prefill_op, decode_op)
            inferred_type = "attention" if has_attention else "recurrent"
            decode_name = decode_op if decode_op != prefill_op else None
            layers = [
                LayerOperationInfo(
                    layer_index=idx,
                    slot=None,
                    layer_type=inferred_type,
                    operation_name=prefill_op,
                    decode_operation_name=decode_name,
                    requirements=reqs,
                    supported_cache_types=reqs.cache.supported,
                    requires_kv_cache=requires_kv,
                    requires_state_cache=has_recurrent,
                )
                for idx in range(num_hidden_layers)
            ]
            combined_cache = reqs.cache.supported
            combined_metadata = reqs.metadata.required

        return OperationsCacheInfo(
            layers=layers,
            prefill_operation=prefill_op,
            decode_operation=decode_op,
            combined_cache_types=combined_cache,
            combined_metadata=combined_metadata,
            is_hybrid_model=has_attention and has_recurrent,
            supports_ragged_pages=CacheType.RAGGED_PAGES in combined_cache,
            supports_transformer_cache=CacheType.TRANSFORMER in combined_cache,
            requires_hybrid_cache=has_attention and has_recurrent,
            requires_state_management=has_recurrent,
            has_separate_decode_ops=decode_op != prefill_op,
        )

    def get_layer_cache_requirements(self, layer_index: int) -> LayerOperationInfo | None:
        """Return cache requirements for ``layer_index``, or ``None`` if absent."""
        return self.get_operations_cache_info().get_layer_by_index(layer_index)

    def get_operations_cache_info_dynamic(self, mode: ExecutionMode = ExecutionMode.MIXED) -> OperationsCacheInfo:
        """Discover operations dynamically by traversing ``FlexibleAttentionModule`` and ``BaseOperation`` nodes."""
        import spectrax as spx

        from easydel.layers.attention import FlexibleAttentionModule
        from easydel.operations._base_operation import BaseOperation
        from easydel.utils.traversals import iter_module_search

        layers: list[LayerOperationInfo] = []
        seen_slots: set[tuple[int, tuple]] = set()
        seen_op_ids: set[tuple[int, int]] = set()
        has_separate_decode = False

        # Submodules that allocate their own cache (MTP / draft heads) are excluded so their paths do not alias layers.
        owned_prefixes = [
            tuple(path)
            for path, module in iter_module_search(self, spx.Module)
            if path and path != ("",) and getattr(type(module), "owns_operation_cache", False)
        ]

        def _is_owned(path: tuple) -> bool:
            return any(tuple(path[: len(prefix)]) == prefix for prefix in owned_prefixes)

        # Phase 1: FlexibleAttentionModule instances.
        for path, flex_attn in iter_module_search(self, FlexibleAttentionModule):
            if _is_owned(path):
                continue
            layer_idx = self._extract_layer_index_from_path(path)
            slot_key = tuple(path)
            if (layer_idx, slot_key) in seen_slots:
                continue
            seen_slots.add((layer_idx, slot_key))

            executor = flex_attn.operation_executor
            has_separate_decode |= bool(executor.has_separate_decode)
            op = executor.get_operation(mode)
            if op is None:
                continue

            seen_op_ids.add((layer_idx, id(op)))
            reqs = executor.get_combined_requirements()
            decode_op_name = None
            if executor.decode_operation is not None and executor.has_separate_decode:
                seen_op_ids.add((layer_idx, id(executor.decode_operation)))
                decode_op_name = _first_impl_name(executor.decode_operation)

            supports_attention, is_recurrent = _classify_cache_types(reqs.cache.supported)
            layers.append(
                LayerOperationInfo(
                    layer_index=layer_idx,
                    slot=".".join(map(str, path)),
                    layer_type=self._infer_layer_type_from_path(path),
                    operation_name=_first_impl_name(op),
                    decode_operation_name=decode_op_name,
                    requirements=reqs,
                    supported_cache_types=reqs.cache.supported,
                    requires_kv_cache=reqs.cache.requires_cache and supports_attention,
                    requires_state_cache=is_recurrent,
                )
            )

        # Phase 2: Direct BaseOperation attributes stored on modules (e.g. gdr_op on linear-attention layers).
        for path, module in iter_module_search(self, spx.Module):
            if isinstance(module, FlexibleAttentionModule) or _is_owned(path):
                continue
            layer_idx = self._extract_layer_index_from_path(path)
            for attr_name in vars(module).keys():
                try:
                    op = getattr(module, attr_name)
                except Exception:
                    continue
                if not isinstance(op, BaseOperation):
                    continue
                op_key = (layer_idx, id(op))
                if op_key in seen_op_ids:
                    continue
                reqs = (
                    op.get_instance_requirements(mode)
                    if hasattr(op, "get_instance_requirements")
                    else op.get_requirements(mode)
                )
                if not reqs.cache.requires_cache:
                    seen_op_ids.add(op_key)
                    continue
                slot_key = (*tuple(path), attr_name)
                if (layer_idx, slot_key) in seen_slots:
                    continue
                seen_slots.add((layer_idx, slot_key))
                seen_op_ids.add(op_key)

                supports_attention, is_recurrent = _classify_cache_types(reqs.cache.supported)
                layer_type = "linear_attention" if is_recurrent else self._infer_layer_type_from_path(path)
                layers.append(
                    LayerOperationInfo(
                        layer_index=layer_idx,
                        slot=".".join(map(str, slot_key)),
                        layer_type=layer_type,
                        operation_name=_first_impl_name(op),
                        decode_operation_name=None,
                        requirements=reqs,
                        supported_cache_types=reqs.cache.supported,
                        requires_kv_cache=reqs.cache.requires_cache and supports_attention,
                        requires_state_cache=is_recurrent,
                    )
                )
                break

        # Keep slot=None when a layer has at most one cache-bearing operation.
        cache_slot_counts: dict[int, int] = {}
        for layer in layers:
            if layer.requirements.cache.cache_view_class is not None:
                cache_slot_counts[layer.layer_index] = cache_slot_counts.get(layer.layer_index, 0) + 1
        for layer in layers:
            if cache_slot_counts.get(layer.layer_index, 0) <= 1:
                layer.slot = None

        layers = self._expand_layers_for_loop_schedule(layers)
        layers.sort(key=lambda x: (x.layer_index, x.slot or "", x.operation_name))
        return self._build_cache_info_from_layers(layers, has_separate_decode)

    def _expand_layers_for_loop_schedule(self, layers: list[LayerOperationInfo]) -> list[LayerOperationInfo]:
        """Expand physical per-layer operations across virtual looped cache slots."""
        config = getattr(self, "config", None)
        if config is None or not layers:
            return layers
        text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
        if not getattr(text_config, "is_looped", False):
            return layers

        by_physical: dict[int, list[LayerOperationInfo]] = {}
        expanded: list[LayerOperationInfo] = []
        for info in layers:
            if info.layer_type == "vision_attention" or info.requirements.cache.cache_view_class is None:
                expanded.append(info)
            else:
                by_physical.setdefault(info.layer_index, []).append(info)

        for slot_idx, (phys_idx, _loop_iter) in enumerate(text_config.loop_layer_schedule):
            for info in by_physical.get(phys_idx, ()):
                expanded.append(replace(info, layer_index=slot_idx))
        return expanded

    def _extract_layer_index_from_path(self, path: tuple) -> int:
        """Extract the integer layer index from a module traversal path (default ``0``)."""
        for i, elem in enumerate(path[:-1]):
            if isinstance(elem, str) and elem.lower() == "loop_core_layers":
                if (core_idx := _parse_int_segment(path[i + 1])) is not None:
                    config = getattr(self, "config", None)
                    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
                    return int(getattr(text_config, "num_hidden_layers", 0) or 0) + core_idx

        layer_containers = {"layers", "h", "block", "blocks", "decoder_layers"}
        for i, elem in enumerate(path[:-1]):
            if isinstance(elem, str) and elem.lower() in layer_containers:
                if (idx := _parse_int_segment(path[i + 1])) is not None:
                    return idx

        for elem in path:
            if (idx := _parse_int_segment(elem)) is not None:
                return idx
        return 0

    def _infer_layer_type_from_path(self, path: tuple) -> str:
        """Infer ``cross_attention``, ``vision_attention``, or ``full_attention`` from a module path."""
        path_str = ".".join(map(str, path)).lower()
        if "cross_attn" in path_str:
            return "cross_attention"
        if "vision" in path_str:
            return "vision_attention"
        return "full_attention"

    def _build_cache_info_from_layers(
        self,
        layers: list[LayerOperationInfo],
        has_separate_decode: bool = False,
    ) -> OperationsCacheInfo:
        """Aggregate per-layer operation infos into a single :class:`OperationsCacheInfo`."""
        if not layers:
            return OperationsCacheInfo()

        combined_cache = CacheType.any()
        combined_metadata = MetadataField.NONE
        has_attention = False
        has_recurrent = False
        for layer in layers:
            combined_cache &= layer.supported_cache_types
            combined_metadata |= layer.requirements.metadata.required
            has_attention |= layer.is_attention_layer
            has_recurrent |= layer.is_recurrent_layer

        prefill_op = layers[0].operation_name
        decode_op = layers[0].decode_operation_name or prefill_op
        return OperationsCacheInfo(
            layers=layers,
            prefill_operation=prefill_op,
            decode_operation=decode_op,
            combined_cache_types=combined_cache,
            combined_metadata=combined_metadata,
            is_hybrid_model=has_attention and has_recurrent,
            supports_ragged_pages=CacheType.RAGGED_PAGES in combined_cache,
            supports_transformer_cache=CacheType.TRANSFORMER in combined_cache,
            requires_hybrid_cache=has_attention and has_recurrent,
            requires_state_management=has_recurrent,
            has_separate_decode_ops=has_separate_decode,
        )

    def get_required_cache_class(self) -> type:
        """Return ``TransformerCache``, ``RecurrentCache``, or ``HybridCache`` for this model."""
        from easydel.caching import (
            HybridCache,
            RecurrentCache,
            RecurrentCacheView,
            TransformerCache,
            TransformerCacheView,
        )

        cache_view_classes = self.get_unique_cache_view_classes()
        has_transformer = any(issubclass(cls, TransformerCacheView) for cls in cache_view_classes)
        has_recurrent = any(issubclass(cls, RecurrentCacheView) for cls in cache_view_classes)
        if not has_transformer and has_recurrent:
            return RecurrentCache
        if has_transformer and not has_recurrent:
            return TransformerCache
        return HybridCache

    def get_operations_cache_view(self) -> dict[int, type]:
        """Return a mapping from ``layer_index`` to its cache view class (resolving parallel hybrids)."""
        per_layer: dict[int, set[type]] = {}
        for op_info in self.get_operations_cache_info().layers:
            if (view_cls := op_info.requirements.cache.cache_view_class) is not None:
                per_layer.setdefault(op_info.layer_index, set()).add(view_cls)
        if not per_layer:
            return {}

        from easydel.caching import (
            MLARaggedPagesCacheView,
            ParallelHybridCacheView,
            RaggedPagesCacheView,
            RecurrentCacheView,
            TransformerCacheView,
            UnifiedAttentionCacheView,
        )

        parallel_hybrid_combos = (
            {TransformerCacheView, RecurrentCacheView},
            {RaggedPagesCacheView, RecurrentCacheView},
            {MLARaggedPagesCacheView, RecurrentCacheView},
            {UnifiedAttentionCacheView, RecurrentCacheView},
        )
        result: dict[int, type] = {}
        for layer_idx, view_classes in per_layer.items():
            if len(view_classes) == 1:
                result[layer_idx] = next(iter(view_classes))
            elif view_classes in parallel_hybrid_combos:
                result[layer_idx] = ParallelHybridCacheView
            else:
                raise ValueError(
                    f"Layer {layer_idx} requires multiple cache view classes: {view_classes}. "
                    "Use a composite cache view or extend resolution logic."
                )
        return result

    def get_operations_cache_info_by_slot(self) -> dict[int, dict[int, LayerOperationInfo]]:
        """Return per-layer cache requirements grouped as ``layer_index -> {slot_index: LayerOperationInfo}``."""
        per_layer: dict[int, list[LayerOperationInfo]] = {}
        for layer in self.get_operations_cache_info().layers:
            if layer.requirements.cache.cache_view_class is not None:
                per_layer.setdefault(layer.layer_index, []).append(layer)
        return {
            layer_idx: {
                slot_idx: info
                for slot_idx, info in enumerate(
                    sorted(layer_infos, key=lambda info: (info.slot or "", info.operation_name))
                )
            }
            for layer_idx, layer_infos in per_layer.items()
        }

    def get_operations_cache_view_by_slot(self) -> dict[int, dict[int, type]]:
        """Return cache view classes grouped as ``layer_index -> {slot_index: cache_view_class}``."""
        result: dict[int, dict[int, type]] = {}
        for layer_idx, slots in self.get_operations_cache_info_by_slot().items():
            slot_views = {
                slot_idx: view_cls
                for slot_idx, op_info in slots.items()
                if (view_cls := op_info.requirements.cache.cache_view_class) is not None
            }
            if slot_views:
                result[layer_idx] = slot_views
        return result

    def get_unique_cache_view_classes(self) -> set[type]:
        """Return the set of unique cache view classes declared by the model's operations."""
        return {
            view_cls
            for layer in self.get_operations_cache_info().layers
            if (view_cls := layer.requirements.cache.cache_view_class) is not None
        }
