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

"""Base module implementation (:class:`EasyDeLBaseModule`) for all EasyDeL models."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import re
import typing as tp
import warnings
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property, partial, wraps
from re import Pattern
from typing import Self, Unpack

import jax
import jax.tree_util
import numpy as np
import spectrax as spx
from eformer.loggings import get_logger
from jax import lax
from jax import numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec
from jaxtyping import Array, Float, Int
from spectrax import nn

from easydel.infra.sharding import (
    is_mpmd_mesh,
    moe_expert_param_layout_scope,
    normalize_axis_names,
    replicated_named_sharding,
)
from easydel.infra.utils import ArrayParam, materialize_meta_leaves
from easydel.layers.norms import LayerNorm
from easydel.operations.runtime import active_operation_config, resolve_operation
from easydel.utils import traversals
from easydel.utils.traversals import flatten_dict, is_flatten

from .base_config import EasyDeLBaseConfig, EasyDeLBaseConfigDict
from .etils import EasyDeLGradientCheckPointers
from .loss_utils import (
    LOSS_MAPPING,
    ForCausalLMLoss,
    ForSequenceClassificationLoss,
    LossConfig,
    LossMetrics,
    resolve_loss_strategy,
    use_loss_config,
)
from .mixins import (
    BaseModuleProtocol,
    EasyBridgeMixin,
    EasyGenerationMixin,
    EasyShardingMixin,
    LoopTransformerMixin,
    OperationCacheMixin,
)
from .modeling_outputs import EmbeddingInfo
from .sequence_packing import fold_sequence_packing_segments

if tp.TYPE_CHECKING:
    from easydel.infra.base_state import EasyDeLState
    from easydel.layers import Embed, ParallelLinear, QuantizationConfig
    from easydel.operations import BaseOperation

PartitionLike = Mapping[str, tp.Callable] | Mapping[tuple, tp.Callable] | tuple[tuple[str, tp.Any], ...] | None
logger = get_logger(__name__)
BaseConf = EasyDeLBaseConfig

_parameter_init_device: ContextVar[jax.Device | None] = ContextVar("parameter_init_device", default=None)


def _is_jnp_scalar_dtype(value: tp.Any) -> bool:
    """Return whether ``value`` is a JAX scalar-type dtype (e.g. ``jnp.float32``)."""
    return isinstance(value, type) and isinstance(getattr(value, "dtype", None), jnp.dtype)


def _looks_like_config(value: tp.Any) -> bool:
    """Return whether ``value`` is an :class:`EasyDeLBaseConfig` or duck-types as one."""
    return isinstance(value, EasyDeLBaseConfig) or (
        value is not None and hasattr(value, "runtime_sharding_resolver") and hasattr(value, "mesh")
    )


def _resolve_init_config(
    init: tp.Callable, instance: tp.Any, args: tuple[tp.Any, ...], kwargs: dict[str, tp.Any]
) -> tp.Any:
    """Locate the ``config`` argument inside a module ``__init__`` call."""
    if _looks_like_config(kwargs.get("config")):
        return kwargs["config"]
    try:
        bound = inspect.signature(init).bind_partial(instance, *args, **kwargs)
    except Exception:
        bound = None
    if bound is not None and _looks_like_config(bound.arguments.get("config")):
        return bound.arguments["config"]
    return next((v for v in args if _looks_like_config(v)), None)


def _is_reusable_context(value: tp.Any) -> bool:
    """Return whether ``value`` implements the context-manager protocol."""
    return hasattr(value, "__enter__") and hasattr(value, "__exit__")


def _pin_fp32_parameters(module: tp.Any) -> None:
    """Cast floating leaves matching ``type(module).fp32_param_patterns`` to float32 in place."""
    from easydel.utils.parameters_transformation import fp32_param_pattern_matches

    patterns = tuple(type(module).fp32_param_patterns)
    for path, var in spx.iter_variables(module):
        if not fp32_param_pattern_matches(path, patterns):
            continue
        value = var.value
        dtype = getattr(value, "dtype", None)
        if dtype is None or not jnp.issubdtype(dtype, jnp.floating) or dtype == jnp.float32:
            continue
        var.value = (
            jax.ShapeDtypeStruct(value.shape, jnp.float32, sharding=value.sharding)
            if isinstance(value, jax.ShapeDtypeStruct)
            else value.astype(jnp.float32)
        )


def _init_array_param(param: ArrayParam, key: jax.Array) -> jax.Array:
    """Initialize an :class:`ArrayParam` using its stored initializer metadata."""
    if param.init_method in {"zeros", "ones"}:
        init_fn = getattr(jax.nn.initializers, param.init_method)
    else:
        init_fn = getattr(jax.nn.initializers, param.init_method, jax.nn.initializers.normal)(
            **(param.init_kwargs or {})
        )
    return init_fn(key, param.value.shape, param.value.dtype)


def _bind_preserving_opaque(module: tp.Any, graphdef: spx.GraphDef, full_state: spx.State):
    """Bind ``(graphdef, full_state)`` while preserving opaque attributes and training mode."""
    bound = spx.bind(graphdef, full_state)
    object.__setattr__(bound, "_spx_opaque", dict(module._spx_opaque))
    for opaque_name in module._spx_attr_order:
        if opaque_name not in bound._spx_attr_order:
            bound._spx_attr_order.append(opaque_name)
    bound.train(module.training)
    return bound


def _lazy_generation_dummy(module: tp.Any):
    """Lazy-init a copy of ``module`` with gradient checkpointing disabled for generation."""
    adjusted_config = deepcopy(module.config)
    adjusted_config.gradient_checkpointing = EasyDeLGradientCheckPointers.NONE
    return type(module).lazy_init(
        config=adjusted_config,
        dtype=module.dtype,
        param_dtype=module.param_dtype,
        precision=module.precision,
        rngs=module.rngs,
    )


def _rebuild_with_config(
    module: tp.Any, config: EasyDeLBaseConfig, recursive_update: bool, updates: Mapping[str, tp.Any]
):
    """Apply ``updates`` to ``config`` and return the lazy-rebuilt sibling module."""
    for k, v in updates.items():
        setattr(config, k, v)
    if recursive_update:
        module._apply_recursive_config_updates(config, updates)
    return module._lazy_init_rebuilt_module(config)


@contextlib.contextmanager
def _parameter_init_device_scope(device: jax.Device | None):
    """Temporarily override allocation and nested constructor placement without mutating model metadata."""
    if device is None:
        yield
        return
    token = _parameter_init_device.set(device)
    try:
        with jax.default_device(device):
            yield
    finally:
        _parameter_init_device.reset(token)


@contextlib.contextmanager
def _parameter_init_sharding_context(config: tp.Any):
    """Install mesh, axis rules, operation config, and variable placement during parameter init."""
    if not _looks_like_config(config):
        yield
        return

    mesh = config.mesh
    resolver = config.runtime_sharding_resolver
    init_device = _parameter_init_device.get()
    if hasattr(resolver, "with_mesh"):
        resolver = resolver.with_mesh(mesh)

    def place(value: tp.Any, metadata: dict[str, tp.Any], explicit_sharding: bool) -> tp.Any | None:
        if not isinstance(value, jax.Array):
            return None
        if init_device is not None:
            return jax.device_put(value, init_device)
        if not metadata:
            return None
        has_layout = any(k in metadata for k in ("sharding", "tensor_layout"))
        existing = getattr(value, "sharding", None)
        if isinstance(existing, NamedSharding) and not explicit_sharding and not has_layout:
            return None
        try:
            named = resolver.named_sharding_for_metadata(metadata, shape=tuple(int(d) for d in value.shape), mesh=mesh)
        except (TypeError, ValueError):
            return None
        if named is None:
            return None
        return value if (existing is not None and existing == named) else jax.device_put(value, named)

    with contextlib.ExitStack() as stack:
        if init_device is not None:
            axis_names = tuple(mesh.axis_names)
            devices = np.asarray([init_device], dtype=object).reshape((1,) * len(axis_names))
            stack.enter_context(spx.use_mesh(jax.sharding.Mesh(devices, axis_names)))
        elif _is_reusable_context(mesh):
            stack.enter_context(mesh)
        if hasattr(resolver, "logical_axis_rules"):
            stack.enter_context(resolver.logical_axis_rules())
        stack.enter_context(
            moe_expert_param_layout_scope(
                fsdp_shard_expert_weights=bool(getattr(config, "moe_fsdp_shard_expert_weights", False))
            )
        )
        stack.enter_context(active_operation_config(config))
        stack.enter_context(spx.variable_init_placement(place))
        yield


@dataclass
class ParameterTransformRule:
    """Rule for renaming/transforming parameters and optionally consolidating MoE experts."""

    pattern: str | Pattern
    replacement: str
    tensor_transform: Callable | None = None
    consolidate_experts: bool = False


class EasyDeLLayerStackMixin:
    """Shared KV-cache view, pipeline-parallel stage assignment, and scan-vs-trace helpers for layer stacks."""

    config: tp.Any

    def _layer_cache_view_at(
        self: Self, cache_views: tp.Any, layer_idx: tp.Any, *, enabled: bool, cache: tp.Any = None
    ) -> tp.Any:
        """Read the per-layer cache view at ``layer_idx`` when trace/cache plumbing is enabled."""
        if not enabled:
            return None
        source = cache if cache is not None else cache_views
        return None if source is None else source[layer_idx]

    def _layer_cache_view_update(
        self: Self, cache_views: tp.Any, layer_idx: tp.Any, new_view: tp.Any, *, enabled: bool, cache: tp.Any = None
    ) -> tp.Any:
        """Write ``new_view`` back into ``cache`` or ``cache_views`` when enabled."""
        if not enabled or new_view is None:
            return cache_views
        if cache is not None:
            cache[layer_idx] = new_view
        elif cache_views is not None:
            cache_views[layer_idx] = new_view
        return cache_views

    def _pipeline_stage_count(self: Self) -> int:
        """Return logical pipeline width (physical PP * virtual stages)."""
        return self._pipeline_physical_stage_count() * int(getattr(self.config, "pipeline_virtual_stages", 1) or 1)

    def _pipeline_physical_stage_count(self: Self) -> int:
        """Return the number of physical pipeline ranks from ``config.mesh.shape['pp']``."""
        mesh_shape = getattr(getattr(self.config, "mesh", None), "shape", None)
        try:
            return int(mesh_shape["pp"])
        except (KeyError, TypeError, AttributeError):
            return 1

    def _pipeline_stage_regions_enabled(self: Self) -> bool:
        """Return whether SpectraX stage-region markers should wrap module calls."""
        if not bool(getattr(self.config, "pipeline_stage_regions", False)):
            return False
        try:
            return self._pipeline_stage_count() > 1
        except Exception:
            return False

    def _pipeline_stage_region_name(self: Self) -> str:
        """Return a stable region name for pipeline stage annotations."""
        model_type = getattr(self, "_model_type", None) or getattr(self.config, "model_type", None)
        if model_type:
            return str(model_type)
        prefix = getattr(self, "base_model_prefix", None)
        return str(prefix) if prefix else type(self).__name__

    def _pipeline_stage_region(self: Self):
        """Build the SpectraX ``sxstage_region`` wrapper for this module."""
        return spx.sxstage_region(self._pipeline_stage_region_name())

    def _pipeline_effective_layer_total(self: Self, total_layers: int) -> int:
        """Return the logical PP denominator including any clamped terminal-stage layer reserve."""
        total = max(1, int(total_layers))
        logical_pp = self._pipeline_stage_count()
        reserve = max(0, int(getattr(self.config, "pipeline_terminal_stage_layer_reserve", 0) or 0))
        if logical_pp <= 1 or total <= 1 or reserve <= 0:
            return total
        max_effective_total = ((total - 1) * logical_pp) // max(1, logical_pp - 1)
        return min(total + reserve, max(total, max_effective_total))

    def _pipeline_layer_position(self: Self, layer_idx: int, total_layers: int) -> tuple[int, int]:
        """Map a stack-local ``layer_idx`` to ``(global_layer_index, effective_total_layers)``."""
        offset = int(getattr(self.config, "pipeline_layer_offset", 0) or 0)
        total = int(getattr(self.config, "pipeline_layer_total", total_layers) or total_layers)
        return offset + int(layer_idx), self._pipeline_effective_layer_total(total)

    def _pipeline_logical_stage(self: Self, layer_idx: int, total_layers: int) -> int:
        """Resolve a stack-local layer index to its logical pipeline stage."""
        logical_pp = self._pipeline_stage_count()
        global_idx, global_total = self._pipeline_layer_position(layer_idx, total_layers)
        return min(logical_pp - 1, (global_idx * logical_pp) // global_total)

    def _layer_physical_stage_assignment(self: Self, layer_idx: int, total_layers: int) -> tuple[int, int]:
        """Resolve ``(physical_rank, physical_pp)`` for a layer under the configured stage layout."""
        physical_pp = self._pipeline_physical_stage_count()
        if physical_pp <= 1:
            return 0, 1
        logical_stage = self._pipeline_logical_stage(layer_idx, total_layers)
        layout = self.config.pipeline_stage_layout
        if layout == "contiguous":
            virtual_stages = max(1, int(self.config.pipeline_virtual_stages))
            return min(physical_pp - 1, logical_stage // virtual_stages), physical_pp
        if layout == "loop":
            offset, virtual_stage = logical_stage % physical_pp, logical_stage // physical_pp
            return (offset if virtual_stage % 2 == 0 else physical_pp - 1 - offset), physical_pp
        return logical_stage % physical_pp, physical_pp

    @contextlib.contextmanager
    def assign_layer_stage(self: Self, layer_idx: int, *, total_layers: int):
        """Enter an ``spx.assign_stage`` context for creating a layer's variables."""
        current, total = self._pipeline_layer_position(layer_idx, total_layers)
        with spx.assign_stage(total=total, current=min(max(0, int(current)), max(1, int(total)) - 1)):
            yield

    @contextlib.contextmanager
    def _layer_stage_context(
        self: Self, layer_idx: tp.Any, *, layers: tp.Sized | None = None, total_layers: int | None = None
    ):
        """Enter the physical PP owner context when executing a concrete layer."""
        try:
            idx = int(layer_idx)
        except (TypeError, ValueError, jax.errors.ConcretizationTypeError):
            yield
            return
        if total_layers is None:
            total_layers = len(layers if layers is not None else self.layers)  # type: ignore[attr-defined]
        if self._pipeline_stage_count() <= 1:
            yield
            return
        current, total = self._layer_physical_stage_assignment(idx, total_layers)
        with spx.assign_stage(total=total, current=current):
            yield

    def _layer_scan_trace(
        self: Self,
        trace: bool,
        *,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
        cache: tp.Any = None,
        cache_views: tp.Iterable[tp.Any] | None = None,
        extra: bool = False,
    ) -> bool:
        """Return whether a repeated-layer stack must run via Python iteration instead of ``scan``."""
        del cache
        has_cache_views = cache_views is not None and any(view is not None for view in cache_views)
        return (
            trace
            or output_hidden_states
            or output_attentions
            or has_cache_views
            or extra
            or not self.config.scan_layers
            or self._pipeline_stage_count() > 1
        )

    def _layer_scan_kwargs(self: Self, scope: str | None = None) -> dict[str, tp.Any]:
        """Return ``ModuleList.scan`` lowering options configured for ``scope``."""
        from easydel.utils.inference_mode import is_inference_mode

        from .layer_scan import auto_layer_scan_kwargs, infer_layer_scan_scope, resolve_layer_scan_kwargs

        config = self.config
        scope = infer_layer_scan_scope(config) if scope is None else scope
        options = getattr(config, "layer_scan_options", None)
        if options is None:
            return auto_layer_scan_kwargs(getattr(config, "mesh", None), scope, inference=is_inference_mode())
        return resolve_layer_scan_kwargs(options, scope)

    def _mark_layer_stage_boundary(
        self: Self, hidden_states: tp.Any, layer_idx: tp.Any, *, layers: tp.Sized | None = None
    ) -> tp.Any:
        """Emit ``spx.sxstage_iter`` on ``hidden_states`` when the next layer crosses a PP boundary."""
        try:
            idx = int(layer_idx)
        except (TypeError, ValueError):
            return hidden_states
        total = len(layers if layers is not None else self.layers)  # type: ignore[attr-defined]
        global_idx, global_total = self._pipeline_layer_position(idx, total)
        if self._pipeline_stage_count() <= 1 or global_idx + 1 >= global_total:
            return hidden_states
        current = self._pipeline_logical_stage(idx, total)
        if current != self._pipeline_logical_stage(idx + 1, total):
            return spx.sxstage_iter(
                hidden_states, stage=current, sharding=self._layer_stage_boundary_sharding(hidden_states)
            )
        return hidden_states

    def _decoder_scan_step(
        self: Self,
        block: tp.Callable[..., tp.Any],
        carry: tuple[tp.Any, tp.Any, tp.Any, tp.Any, tp.Any],
        *,
        output_hidden_states: bool,
        output_attentions: bool,
        trace_layers: bool,
        cache: tp.Any = None,
        **block_kwargs: tp.Any,
    ) -> tuple[tp.Any, tp.Any, tp.Any, tp.Any, tp.Any]:
        """Execute one step of the standard decoder-stack scan body."""
        hs, cv, ah, aa, idx = carry
        if output_hidden_states:
            ah = (*ah, hs)
        with self._layer_stage_context(idx, layers=self.layers):  # type: ignore[attr-defined]
            layer_outputs = block(
                hidden_states=hs,
                cache_view=self._layer_cache_view_at(cv, idx, enabled=trace_layers, cache=cache),
                output_attentions=output_attentions,
                **block_kwargs,
            )
        hs = self._mark_layer_stage_boundary(layer_outputs.hidden_states, idx, layers=self.layers)  # type: ignore[attr-defined]
        cv = self._layer_cache_view_update(cv, idx, layer_outputs.cache_view, enabled=trace_layers, cache=cache)
        if output_attentions:
            aa = (*aa, layer_outputs.attention_weight)
        return hs, cv, ah, aa, idx + 1

    def _layer_stage_boundary_sharding(self: Self, hidden_states: tp.Any) -> PartitionSpec | None:
        """Resolve activation ``PartitionSpec`` for a PP stage boundary."""
        if not hasattr(hidden_states, "shape"):
            return None
        try:
            shape = tuple(hidden_states.shape)
            mode = spx.common_types.MODE_DECODE if len(shape) > 1 and int(shape[1]) == 1 else spx.common_types.MODE_TRAIN
            return self.config.runtime_sharding_resolver.with_mesh(self.config.mesh).resolve(
                axes=spx.common_types.HiddenStateSharding.axes, mode=mode
            )
        except Exception:
            return None


class EasyDeLBaseModule(
    EasyDeLLayerStackMixin,
    spx.Module,
    EasyBridgeMixin,
    EasyGenerationMixin,
    EasyShardingMixin,
    LoopTransformerMixin,
    OperationCacheMixin,
    BaseModuleProtocol,
):
    """Base class for all EasyDeL neural network modules."""

    config_class: type[BaseConf] | None
    base_model_prefix: str
    config: BaseConf | None
    _model_task: str | None
    _model_type: str | None
    _parameter_transform_rules: tp.ClassVar[list[ParameterTransformRule]] = []
    _hf_flattened_wrapper: tp.ClassVar[str | None] = None
    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, **kwargs: tp.Any) -> None:
        super().__init_subclass__(**kwargs)
        original_init = cls.__dict__.get("__init__")
        if original_init is None or getattr(original_init, "_easydel_init_sharding_wrapped", False):
            return

        @wraps(original_init)
        def init_with_parameter_sharding(self, *args, **kwargs):
            config = _resolve_init_config(original_init, self, args, kwargs)
            with _parameter_init_sharding_context(config):
                original_init(self, *args, **kwargs)
            owner = next(klass for klass in type(self).__mro__ if "__init__" in klass.__dict__)
            if owner is cls and type(self).fp32_param_patterns:
                _pin_fp32_parameters(self)

        init_with_parameter_sharding._easydel_init_sharding_wrapped = True
        with contextlib.suppress(Exception):
            init_with_parameter_sharding.__signature__ = inspect.signature(original_init)
        cls.__init__ = init_with_parameter_sharding

    def __init__(
        self,
        config: BaseConf,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: lax.PrecisionLike,
        rngs: spx.Rngs,
    ):
        """Initialize the base module with config, dtypes, precision, and RNGs."""
        super().__init__()
        self.config: BaseConf = config
        self.dtype: jnp.dtype = dtype
        self.param_dtype: jnp.dtype = param_dtype
        self.precision: lax.PrecisionLike = precision
        self.rngs: spx.Rngs = rngs

        _ = self.graphtree_shape
        _ = self.graphstate_shape
        _ = self.parameters_shape
        _ = self.mesh
        self.register_context(mesh=self.mesh)
        _ = self.model_task
        _ = self.model_type

    def get_operation(
        self,
        name: str,
        *,
        runtime_dtype: jax.typing.DTypeLike | None = None,
        runtime_softmax_dtype: jax.typing.DTypeLike | None = None,
        requires_cache: bool | None = None,
    ) -> BaseOperation:
        """Resolve a cached registered operation bound to ``self.config``."""
        effective_dtype = getattr(self, "dtype", None) if runtime_dtype is None else runtime_dtype
        return resolve_operation(
            name,
            self.config,
            runtime_dtype=effective_dtype,
            runtime_softmax_dtype=runtime_softmax_dtype,
            requires_cache=requires_cache,
        )

    def __call__(self, *args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        """Invoke the module under ``active_operation_config`` and optional pipeline stage region."""
        if "segment_ids" in kwargs:
            kwargs = fold_sequence_packing_segments(kwargs)
        config = getattr(self, "config", None)
        ctx = active_operation_config(config) if config is not None else contextlib.nullcontext()
        with ctx:
            if self._pipeline_stage_regions_enabled():
                return self._pipeline_stage_region()(super().__call__)(*args, **kwargs)
            return super().__call__(*args, **kwargs)

    def drafter(
        self,
        method: str = "auto",
        *,
        num_draft_tokens: int = 4,
        assistant_model: tp.Any | None = None,
        target_embed_module: tp.Any | None = None,
        layer_mapping: list[int] | None = None,
        target_config: tp.Any | None = None,
        drafter_model: tp.Any | None = None,
        **kwargs: tp.Any,
    ) -> tp.Any:
        """Build a speculative-decoding drafter registered in :class:`DrafterRegistry`."""
        from easydel.infra.spec_decode import DrafterRegistry

        method_key = re.sub(r"[^a-z0-9]+", "_", str(method or "auto").strip().lower()).strip("_")
        if method_key == "auto":
            if bool(getattr(self, "has_mtp", lambda: False)()):
                method_key = "mtp"
            elif assistant_model is not None:
                method_key = "gemma4_assistant"
            else:
                raise ValueError(
                    f"{type(self).__name__} cannot infer a drafter. Pass an explicit method= "
                    f"(one of {DrafterRegistry.names()})."
                )
        return DrafterRegistry.resolve(method_key)(
            self,
            num_draft_tokens=num_draft_tokens,
            assistant_model=assistant_model,
            target_embed_module=target_embed_module,
            layer_mapping=layer_mapping,
            target_config=target_config,
            drafter_model=drafter_model,
            **kwargs,
        )

    def _resolve_drafter_target_embedding(self) -> tp.Any:
        """Resolve this model's token embedding module for assistant drafters."""
        for getter_name in ("get_embedding", "get_input_embeddings"):
            getter = getattr(self, getter_name, None)
            if callable(getter):
                with contextlib.suppress(NotImplementedError):
                    if (embedding := getter()) is not None:
                        return embedding
        holders = []
        get_lm = getattr(self, "get_language_model", None)
        if callable(get_lm):
            holders.append(get_lm())
        base_model = getattr(self, "base_model", None) or getattr(self, "model", None)
        if base_model is not None:
            holders.append(base_model)
        for holder in holders:
            getter = getattr(holder, "get_embedding", None)
            if callable(getter) and (embedding := getter()) is not None:
                return embedding
        raise ValueError(f"Could not resolve target token embedding module for {type(self).__name__}.")

    @property
    def trainable_selector(self: Self) -> spx.SelectorSugar:
        """Return the canonical default trainable variable selector for this module."""
        config = getattr(self, "config", None)
        text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
        if (
            text_config is not None
            and bool(getattr(text_config, "is_looped", False))
            and str(getattr(text_config, "loop_mode", "shared") or "shared") == "expanded"
            and bool(getattr(text_config, "loop_freeze_base_trunk", False))
        ):
            return (
                spx.select()
                .variables("parameters")
                .at_path(
                    "**.loop_core_layers.**",
                    "**.loop_gates.**",
                    "**.loop_reentry_gates.**",
                    "**.loop_iter_embeddings",
                    "**.loop_iter_embeddings.**",
                )
            )
        return "parameters"

    def resolve_trainable_selector(self: Self, trainable_selector: spx.SelectorSugar | None = None) -> spx.SelectorSugar:
        """Return ``trainable_selector`` or fall back to :attr:`trainable_selector`."""
        return self.trainable_selector if trainable_selector is None else trainable_selector

    def _partition_trainable_state(
        self: Self, state: spx.State, *, trainable_selector: spx.SelectorSugar | None = None
    ) -> tuple[spx.State, spx.State]:
        """Partition ``state`` into ``(graphstate, graphother)`` using ``trainable_selector``."""
        return spx.as_selector(self.resolve_trainable_selector(trainable_selector)).partition_state(self, state)

    def parameter_values(
        self: Self,
        *,
        selector: spx.SelectorSugar | None = None,
        extract_fn: tp.Callable | None = None,
        remove_none: bool = True,
    ) -> dict[str, tp.Any]:
        """Return a flat ``path -> array`` mapping for the selected trainable parameters."""
        flat_values: dict[str, tp.Any] = {}
        for _collection, path, value in self.split_parameters(selector).items():
            leaf = extract_fn(value) if extract_fn is not None else value
            leaf = leaf.value if hasattr(leaf, "value") else leaf
            if remove_none and leaf is None:
                continue
            flat_values[path] = leaf
        return flat_values

    def abstract_parameter_leaves(
        self: Self, *, selector: spx.SelectorSugar | None = None
    ) -> tuple[tuple[str, str, tuple[tp.Any, ...], tp.Any], ...]:
        """Return ``(collection, path, shape, dtype)`` for selected leaves still holding ``ShapeDtypeStruct``."""
        return tuple(
            (collection, path, tuple(leaf.shape), leaf.dtype)
            for collection, path, value in self.split_parameters(selector).items()
            if isinstance((leaf := value.value if hasattr(value, "value") else value), jax.ShapeDtypeStruct)
        )

    def assert_parameters_materialized(
        self: Self, *, selector: spx.SelectorSugar | None = None, context: str = "parameter materialization"
    ) -> Self:
        """Raise ``ValueError`` if any selected trainable leaf is still an abstract ``ShapeDtypeStruct``."""
        missing = self.abstract_parameter_leaves(selector=selector)
        if not missing:
            return self
        preview = "; ".join(f"{c}/{p} shape={s} dtype={d}" for c, p, s, d in missing[:8])
        if len(missing) > 8:
            preview = f"{preview}; ... +{len(missing) - 8} more"
        raise ValueError(
            f"{context} left {len(missing)} abstract trainable parameter leaf/leaves. "
            "This means checkpoint conversion/loading did not materialize required weights. "
            f"First missing leaves: {preview}"
        )

    def split_module(
        self: Self, *, trainable_selector: spx.SelectorSugar | None = None
    ) -> tuple[spx.GraphDef, spx.State, spx.State]:
        """Split the module into ``(graphdef, graphstate, graphother)`` with materialized meta leaves."""
        gdef, state = spx.export(self)
        graphstate, graphother = self._partition_trainable_state(state, trainable_selector=trainable_selector)
        return gdef, graphstate, materialize_meta_leaves(graphother, seed=42)

    @staticmethod
    def _reconcile_missing_rng_state(graphdef: spx.GraphDef, full_state: spx.State) -> spx.State:
        """Materialize any regenerable ``rng`` leaves required by ``graphdef`` but missing from ``full_state``."""
        missing_sentinel = object()
        canonical = dict(graphdef.var_canonical)
        missing_paths: list[str] = []
        seen_refs: set[int] = set()
        for node_idx, ref in graphdef.var_refs:
            if ref in seen_refs:
                continue
            seen_refs.add(ref)
            if getattr(graphdef.nodes[node_idx], "collection", None) != "rng":
                continue
            path = canonical.get(ref)
            if path is not None and full_state.get("rng", path, missing_sentinel) is missing_sentinel:
                missing_paths.append(path)
        if not missing_paths:
            return full_state

        ref_shape: tuple[int, ...] = (4,)
        ref_dtype: tp.Any = jnp.uint32
        for collection, _path, leaf in full_state.items():
            if collection != "rng":
                continue
            value = leaf.value if hasattr(leaf, "value") else leaf
            if getattr(value, "shape", None) is not None and getattr(value, "dtype", None) is not None:
                ref_shape, ref_dtype = tuple(value.shape), value.dtype
                break

        filler_state = materialize_meta_leaves(
            spx.State({"rng": {path: jax.ShapeDtypeStruct(ref_shape, ref_dtype) for path in missing_paths}}),
            seed=42,
        )
        return filler_state.overlay(full_state)

    def merge_module(self: Self, graphdef: spx.GraphDef, graphstate: spx.State, graphother: spx.State) -> Self:
        """Reconstruct a complete module from ``(graphdef, graphstate, graphother)``."""
        full_state = self._reconcile_missing_rng_state(graphdef, graphstate.overlay(graphother))
        return tp.cast(Self, _bind_preserving_opaque(self, graphdef, full_state))

    def materialize_meta_state(self: Self, *, seed: int = 0) -> Self:
        """Concretize any leftover abstract ``ShapeDtypeStruct`` state leaves (e.g. ``rng`` keys)."""
        graphdef, state = spx.export(self)
        materialized = materialize_meta_leaves(state, seed=seed)
        return self if materialized is state else tp.cast(Self, _bind_preserving_opaque(self, graphdef, materialized))

    @property
    def graphdef(self: Self) -> spx.GraphDef:
        """SpectraX graph definition for this module."""
        return self.split_module()[0]

    @property
    def graphstate(self: Self) -> spx.State:
        """Selected trainable parameter state."""
        return self.split_module()[1]

    @property
    def graphother(self: Self) -> spx.State:
        """Non-trainable state complement of :attr:`graphstate`."""
        return self.split_module()[-1]

    @property
    def parameters(self: Self) -> spx.State:
        """Default ``"parameters"`` collection state."""
        return self.split_parameters("parameters")

    @property
    def parameters_shape(self: Self) -> spx.State:
        """Abstract ``ShapeDtypeStruct`` tree mirroring :attr:`parameters`."""
        return jax.eval_shape(lambda: self.parameters)

    @property
    def graphstate_shape(self: Self) -> spx.State:
        """Abstract ``ShapeDtypeStruct`` tree mirroring :attr:`graphstate`."""
        return jax.eval_shape(lambda: self.graphstate)

    @property
    def graphother_shape(self: Self) -> spx.State:
        """Abstract ``ShapeDtypeStruct`` tree mirroring :attr:`graphother`."""
        return jax.eval_shape(lambda: self.graphother)

    @property
    def graphtree_shape(self: Self) -> dict:
        """Nested dict of abstract shapes for every variable in the module."""
        _, state = spx.export(self)
        return jax.eval_shape(lambda: state).raw()

    @property
    def model_task(self: Self) -> str | None:
        """Task identifier for this model instance."""
        return self._model_task

    @property
    def model_type(self: Self) -> str | None:
        """Architecture identifier for this model instance."""
        return self._model_type

    @cached_property
    def causal_mask(self: Self) -> tp.Any:
        """Cached basic causal attention mask from ``self.config``."""
        return self.config.get_basic_causal_mask()

    @cached_property
    def frequencies(self: Self) -> tp.Any:
        """Cached rotary embedding frequencies from ``self.config``."""
        return self.config.get_basic_frequencies()

    @cached_property
    def inv_frequencies(self: Self) -> tp.Any:
        """Cached inverse rotary frequencies from ``self.config``."""
        return self.config.get_basic_inv_frequencies()

    @cached_property
    def static_arguments(self: Self) -> tuple:
        """Cached static arguments returned by :meth:`get_static_arguments`."""
        return self.get_static_arguments()

    @cached_property
    def lossfn_type(self: Self):
        """Resolve the loss function key from config, instance, or class name."""
        if getattr(self.config, "loss_type", None) is not None:
            loss_type = self.config.loss_type
        elif getattr(self, "loss_type", None) is not None:
            loss_type = self.loss_type
        else:
            loss_type = self.__class__.__name__
            if loss_type not in LOSS_MAPPING:
                matches = re.findall(f"({'|'.join(LOSS_MAPPING)})", self.__class__.__name__)
                loss_type = matches[0] if matches else None
        if loss_type is None or (loss_type not in LOSS_MAPPING and getattr(self.config, "loss_type", None) is not None):
            warnings.warn(
                f"`loss_type={loss_type}` was set in the config but it is unrecognised. "
                "Using the default loss: `ForCausalLMLoss`.",
                stacklevel=1,
            )
            loss_type = "ForCausalLM"
        return loss_type

    @cached_property
    def loss_function(self: Self):
        """Resolved loss callable from ``LOSS_MAPPING``."""
        return LOSS_MAPPING[self.lossfn_type]

    @cached_property
    def loss_strategy(self: Self):
        """Planning-aware loss strategy wrapper for :attr:`loss_function`."""
        return resolve_loss_strategy(self.loss_function)

    @property
    def module_dtype(self: Self) -> jnp.dtype:
        """Storage dtype of the module's first parameter leaf."""
        return jax.tree_util.tree_leaves(self.split_parameters())[0].dtype

    def compute_complex_rotary(self, position_ids: jax.Array) -> jnp.ndarray:
        """Compute complex exponential rotary embeddings for ``position_ids``."""
        frequencies = jnp.transpose(
            self.inv_frequencies[None, :, None] @ position_ids[:, None, :].astype("f4"),
            (0, 2, 1),
        )
        return jnp.exp(1j * frequencies)

    def to_dtype(self: Self, dtype: jnp.dtype) -> Self:
        """Cast trainable parameters and submodule ``param_dtype`` attributes to ``dtype``."""
        gdef, params, others = self.split_module()
        params = jax.tree_util.tree_map(lambda leaf: leaf.astype(dtype) if leaf is not None else leaf, params)
        self = self.merge_module(gdef, params, others)
        for _path, module in traversals.iter_module_search(self):
            if hasattr(module, "param_dtype"):
                module.param_dtype = dtype
        return self

    def half(self: Self, change_runtime_dtype: bool = True) -> Self:
        """Convert parameters (and optionally runtime compute dtype) to ``jnp.float16``."""
        if change_runtime_dtype:
            self = self._reformat_runtime_dtype(jnp.float16)
        return self._reformat_dtype(jnp.float16)

    def float(self: Self, change_runtime_dtype: bool = True) -> Self:
        """Convert parameters (and optionally runtime compute dtype) to ``jnp.float32``."""
        if change_runtime_dtype:
            self = self._reformat_runtime_dtype(jnp.float32)
        return self._reformat_dtype(jnp.float32)

    def _reformat_runtime_dtype(self: Self, dtype) -> Self:
        """Update runtime ``dtype`` attributes on this module and all submodules."""
        for _path, module in traversals.iter_module_search(self):
            if hasattr(module, "dtype") and _is_jnp_scalar_dtype(module.dtype):
                module.dtype = dtype
        self.dtype = dtype
        return self

    def _reformat_dtype(self: Self, dtype) -> Self:
        """Cast all floating-point parameters/state and update ``param_dtype`` attributes."""
        gdef, params, others = self.split_module()

        def _cast_float(arr):
            return arr.astype(dtype) if jnp.issubdtype(arr.dtype, jnp.floating) else arr

        self = self.merge_module(
            gdef,
            jax.tree_util.tree_map(_cast_float, params),
            jax.tree_util.tree_map(_cast_float, others),
        )
        for _path, module in traversals.iter_module_search(self):
            if hasattr(module, "param_dtype") and (
                isinstance(module.param_dtype, jnp.dtype) or _is_jnp_scalar_dtype(module.param_dtype)
            ):
                module.param_dtype = dtype
        self.param_dtype = dtype
        return self

    def quantize(
        self: Self,
        quantization_config: QuantizationConfig | None = None,
        apply_quantization: bool = True,
        verbose: bool | None = None,
        raise_error: bool = True,
    ) -> Self:
        """Apply module-level quantization via :class:`EasyQuantizer`."""
        from easydel.layers import EasyQuantizer, QuantizationConfig, QuantizationType

        if quantization_config is None:
            quantization_config = QuantizationConfig(dtype=QuantizationType.INT8)
        if verbose is None:
            verbose = jax.process_index() == 0
        if apply_quantization:
            return EasyQuantizer(quantization_config=quantization_config).apply_quantization(self, verbose=verbose)
        if raise_error:
            raise ValueError(
                "`apply_quantization` can't be False when quantization is requested; pass `raise_error=False` to skip."
            )
        return self

    def to_state(
        self,
        state_class: type[EasyDeLState] | None = None,
        *,
        trainable_selector: spx.SelectorSugar | None = None,
    ) -> EasyDeLState:
        """Wrap this module in an :class:`EasyDeLState` at ``step=0``."""
        if state_class is None:
            from easydel.infra.base_state import EasyDeLState

            state_class = EasyDeLState
        gstruct, gstate, gother = self.split_module(trainable_selector=trainable_selector)
        return state_class.create(step=0, graphdef=gstruct, graphstate=gstate, graphother=gother)

    def to_torch(self, **kwargs):
        """Export this EasyDeL module to its HuggingFace PyTorch equivalent."""
        from easydel.layers.layouts import strip_fused_tp_config
        from easydel.layers.layouts._runtime import tensor_parallel_size
        from easydel.utils.parameters_transformation import ModelConverter

        mesh_tp = tensor_parallel_size(self.config)
        recorded_tp = getattr(self.config, "fused_param_tp", None)
        if recorded_tp is not None and int(recorded_tp) != mesh_tp:
            raise RuntimeError(
                f"to_torch: fused params carry the tp={int(recorded_tp)} interleave "
                f"(config.fused_param_tp) but the resolved mesh tp is {mesh_tp}; exporting now would "
                "scramble fused projections in the HF artifact. Re-load the checkpoint with "
                "from_pretrained under the current mesh (which re-interleaves), or export under a "
                "mesh whose tensor-parallel size matches."
            )
        config_for_export = deepcopy(self.config)
        strip_fused_tp_config(config_for_export)
        kwargs.setdefault("use_meta_torch", False)
        return ModelConverter.easydel_to_huggingface(
            module=self,
            base_huggingface_module=self.get_torch_loader()._model_mapping[type(self.config)],
            config=config_for_export,
            dtype=self.param_dtype,
            reform_param=self._get_reform_param(),
            **kwargs,
        )

    def prepare_inputs_for_call(self, **kwargs):
        """Hook to preprocess keyword arguments before invoking the module."""
        return kwargs

    def get_static_arguments(self: Self) -> tuple:
        """Return static arguments required by this module's forward pass."""
        return ()

    def get_encoder(self: Self) -> spx.Module | EasyDeLBaseModule:
        """Return the encoder submodule (override in encoder-decoder models)."""
        raise NotImplementedError()

    def get_decoder(self: Self) -> spx.Module | EasyDeLBaseModule:
        """Return the decoder submodule (override in encoder-decoder models)."""
        raise NotImplementedError()

    def get_lm_head(self: Self) -> ParallelLinear:
        """Return the language-model output projection layer."""
        raise NotImplementedError()

    def get_embedding(self: Self) -> spx.Module | Embed:
        """Return the input token embedding layer."""
        raise NotImplementedError()

    def compute_embedding(self: Self, input_ids: Int[Array, "..."] | None, *args, **kwargs) -> Float[Array, "..."]:
        """Compute token embeddings from ``input_ids``."""
        if input_ids is None:
            raise ValueError("`input_ids` must be provided when calling `compute_embedding`.")
        return tp.cast(Array, self.get_embedding()(jnp.asarray(input_ids, dtype="i4")))

    def compute_embedding_with_info(
        self: Self, input_ids: Int[Array, "..."], *args, **kwargs
    ) -> tuple[Float[Array, "..."], EmbeddingInfo | None]:
        """Compute token embeddings and optional auxiliary :class:`EmbeddingInfo`."""
        return self.compute_embedding(input_ids, *args, **kwargs), None

    @classmethod
    def sequential_init(cls: type[Self], *, init_device: jax.Device | None = None, **kwargs) -> Self:
        """Memory-efficient initialization: lazy-init structure then materialize parameters one module at a time."""
        with _parameter_init_device_scope(init_device), _parameter_init_sharding_context(kwargs.get("config")):
            return cls._sequential_init(**kwargs)

    @classmethod
    def _sequential_init(cls: type[Self], **kwargs) -> Self:
        """Materialize parameters module-by-module within the active placement scope."""
        init_device = _parameter_init_device.get()
        rng = kwargs.get("rngs")
        if rng is None:
            rng = spx.Rngs(44)
        elif init_device is not None:
            rng = jax.tree.map(lambda value: jax.device_put(value, init_device), rng)
        kwargs["rngs"] = rng
        lazy_model = cls.lazy_init(**kwargs)
        resolver = lazy_model.runtime_sharding_resolver
        full_mesh = lazy_model.mesh
        fallback_spec = PartitionSpec()

        def _sharding_for(var, shape):
            if init_device is not None:
                return init_device
            if var is not None and hasattr(var, "metadata"):
                ns = resolver.named_sharding_for_variable(var, shape=shape, mesh=full_mesh)
                if ns is not None:
                    return ns
            if shape is None:
                return replicated_named_sharding(full_mesh)
            return spx.get_corrected_named_sharding(shape, fallback_spec, raise_mesh_error=False)

        def _as_param(owner, name):
            candidate = getattr(owner, name, None)
            return candidate if candidate is not None and hasattr(candidate, "value") else None

        for path, module in traversals.iter_module_search(lazy_model, (spx.Module, ArrayParam)):
            if not path:
                continue
            weight_var = _as_param(module, "weight")
            bias_var = _as_param(module, "bias")
            shardings = {
                "weight": _sharding_for(weight_var, tuple(weight_var.value.shape) if weight_var is not None else None),
                "bias": _sharding_for(bias_var, tuple(bias_var.value.shape) if bias_var is not None else None),
                "raw": _sharding_for(None, None),
            }

            if hasattr(module, "weight") and hasattr(module, "kernel_init") and module.weight is not None:
                arr = jax.device_put(
                    module.kernel_init(key=rng.param, shape=module.weight.value.shape, dtype=module.weight.value.dtype),
                    shardings["weight"],
                )
                if isinstance(module.weight, spx.Parameter):
                    module.weight.value = arr
                else:
                    module.weight = arr
            elif (
                hasattr(module, "weight")
                and isinstance(module.weight, ArrayParam)
                and isinstance(module.weight.value, jax.ShapeDtypeStruct)
            ):
                module.weight.value = jax.device_put(_init_array_param(module.weight, rng.param), shardings["weight"])

            if hasattr(module, "bias") and hasattr(module, "bias_init") and module.bias is not None:
                module.bias.value = jax.device_put(
                    module.bias_init(key=rng.param, shape=module.bias.value.shape, dtype=module.bias.value.dtype),
                    shardings["bias"],
                )
            if (
                hasattr(module, "bias")
                and module.bias is not None
                and isinstance(getattr(module.bias, "value", None), jax.ShapeDtypeStruct)
            ):
                bias = module.bias
                if isinstance(bias, spx.Parameter):
                    arr = jax.nn.initializers.zeros(rng.param, bias.value.shape, bias.value.dtype)
                    bias.value = jax.device_put(arr, shardings["bias"])
                elif isinstance(bias, ArrayParam):
                    bias.value = jax.device_put(_init_array_param(bias, rng.param), shardings["bias"])

            if hasattr(module, "weight") and hasattr(module, "embedding_init"):
                module.weight.value = jax.device_put(
                    module.embedding_init(
                        key=rng.param, shape=module.weight.value.shape, dtype=module.weight.value.dtype
                    ),
                    shardings["weight"],
                )
            if hasattr(module, "weight") and hasattr(module, "scale_init"):
                module.weight.value = jax.device_put(
                    module.scale_init(key=rng.param, shape=module.weight.value.shape, dtype=module.weight.value.dtype),
                    shardings["weight"],
                )
            elif (
                hasattr(module, "weight")
                and module.weight is not None
                and isinstance(getattr(module.weight, "value", None), jax.ShapeDtypeStruct)
            ):
                weight = module.weight
                if isinstance(weight, spx.Parameter):
                    arr = jax.nn.initializers.ones(rng.param, weight.value.shape, weight.value.dtype)
                    weight.value = jax.device_put(arr, shardings["weight"])
                elif isinstance(weight, ArrayParam):
                    weight.value = jax.device_put(_init_array_param(weight, rng.param), shardings["weight"])

            for attr_name in dir(module):
                if attr_name.startswith("_"):
                    continue
                try:
                    attr = getattr(module, attr_name)
                except Exception:
                    continue
                if isinstance(attr, ArrayParam) and isinstance(attr.value, jax.ShapeDtypeStruct):
                    attr.value = jax.device_put(
                        _init_array_param(attr, rng.param), _sharding_for(attr, tuple(attr.value.shape))
                    )

            if hasattr(module, "rngs"):
                module.rngs = rng.fork(1)[0]
            if hasattr(module, "resure"):
                raw_sharding = shardings["raw"]
                module.resure(rng.param, shard_fn=lambda x, _s=raw_sharding: jax.device_put(x, _s))

        parameter_collections = {"parameters", "lora"} if lazy_model.lora_is_enabled else {"parameters"}
        for path, var in spx.iter_variables(lazy_model):
            if var.kind not in parameter_collections or not path or type(var.value) is not jax.ShapeDtypeStruct:
                continue
            if isinstance(var, ArrayParam):
                var.value = jax.device_put(_init_array_param(var, rng.param), _sharding_for(var, tuple(var.value.shape)))
            else:
                logger.warning(f"({type(var).__name__}) found empty array at " + "/".join(map(str, path)))
        return lazy_model

    @classmethod
    def lazy_init(cls: type[Self], **kwargs) -> Self:
        """Construct the module under ``jax.eval_shape`` without allocating parameter memory."""
        rngs = kwargs.pop("rngs", None)
        return jax.eval_shape(lambda rngs: cls(**kwargs, rngs=rngs), rngs=rngs)

    def merge_lora_parameters(self: Self, pytree: dict) -> Self:
        """Merge LoRA adapter matrices into base weights."""
        from easydel.infra.utils import merge_lora_parameters

        return merge_lora_parameters(self, pytree)

    def split_lora_parameters(self: Self) -> tp.Any:
        """Extract merged LoRA parameters from base weights."""
        from easydel.infra.utils import split_lora_parameters

        return split_lora_parameters(self)

    @property
    def lora_is_enabled(self: Self) -> bool:
        """Return whether any ``nn.LoraParameter`` exists on this module."""
        return any(isinstance(tensor, nn.LoraParameter) for _, tensor in spx.iter_variables(self))

    @property
    def is_quantized(self) -> bool:
        """Return whether this module contains quantized layers or quantized array leaves."""
        from eformer.ops.quantization import Array1B, Array8B, ArrayNF4

        from easydel.layers import (
            ColumnParallelLinearQuantized,
            ParallelLinearQuantized,
            RowParallelLinearQuantized,
        )

        q_modules = (RowParallelLinearQuantized, ColumnParallelLinearQuantized, ParallelLinearQuantized)
        if any(isinstance(m, q_modules) for _, m in spx.iter_modules(self)):
            return True
        q_dtypes = {jnp.float8_e4m3, jnp.float8_e5m2, jnp.float4_e2m1fn}
        for _, var in spx.iter_variables(self):
            val = getattr(var, "value", getattr(var, "raw_value", var))
            if isinstance(val, (Array8B, ArrayNF4, Array1B)) or getattr(val, "dtype", None) in q_dtypes:
                return True
        return False

    def wire_distributed_matmul(self: Self) -> Self:
        """Install collective-matmul engines on all ``ParallelLinear`` children per ``config.collective_matmul_impl``."""
        from easydel.layers.linears import ColumnParallelLinear, RowParallelLinear
        from easydel.layers.linears._distributed_matmul import make_distributed_matmul

        impl = self.config.collective_matmul_impl
        for _, module in spx.iter_modules(self):
            if isinstance(module, (RowParallelLinear, ColumnParallelLinear)):
                module.distributed_matmul = make_distributed_matmul(
                    module._direction,
                    impl,
                    precision=module.precision,
                    config=self.config,
                    weight_layout=module.sharding_layout,
                )
        return self

    def apply_lora_to_layers(
        self: Self,
        lora_rank: int,
        lora_pattern: str | None = None,
        verbose: bool = False,
        rngs: spx.Rngs | None = None,
    ) -> Self:
        """Wrap matching linear layers with LoRA adapters."""
        from easydel.infra.utils import apply_lora_to_layers

        return apply_lora_to_layers(self, lora_pattern=lora_pattern, lora_rank=lora_rank, rngs=rngs, verbose=verbose)

    def unwrap_lora_to_layers(self: Self, verbose: bool = False) -> Self:
        """Unwrap LoRA adapters back into standard linear layers."""
        from easydel.infra.utils import unwrap_lora_to_layers

        return unwrap_lora_to_layers(self, verbose=verbose)

    def _get_reform_param(self) -> dict[str, tp.Any]:
        """Collect and validate ``reform_param`` rules across all submodules."""
        from easydel.utils.parameters_transformation import StateDictConverter

        reform_param = {}
        for path, module in traversals.iter_module_search(self, spx.Module):
            module_reform = getattr(module, "reform_param", None)
            if not module_reform:
                continue
            path_str = ".".join(map(str, path))
            if not isinstance(module_reform, Mapping):
                raise TypeError(
                    f"{path_str or module.__class__.__name__}.reform_param must be a mapping of reform rules, "
                    f"got {type(module_reform).__name__}"
                )
            prefix = f"{path_str}." if path_str else ""
            for key, value in module_reform.items():
                new_value = value.copy()
                if "splits" in value:
                    new_value["splits"] = [{**s, "name": f"{prefix}{s['name']}"} for s in value["splits"]]
                if "sources" in value:
                    new_value["sources"] = tuple(f"{prefix}{src}" for src in value["sources"])
                reform_param[f"{prefix}{key}"] = new_value
        StateDictConverter.validate_reform_param_schema(reform_param)
        return reform_param

    def _get_checkpoint_key_normalizer(self) -> tp.Callable[[str], str | None] | None:
        """Return the model class's ``checkpoint_key_rules`` normalizer, if declared."""
        return getattr(type(self), "checkpoint_key_rules", None)

    def _get_hf_flattened_wrappers(self) -> dict[str, str]:
        """Collect ``_hf_flattened_wrapper`` declarations across the module tree."""
        return {
            ".".join(map(str, path)): str(wrapper)
            for path, module in traversals.iter_module_search(self, spx.Module)
            if (wrapper := getattr(module, "_hf_flattened_wrapper", None))
        }

    @property
    def fused_params(self) -> dict[str, tuple[int, ...]]:
        """Dynamic registry of fused (TP-interleaved) parameters and their logical segment sizes."""
        from easydel.layers.layouts import fused_layout_param_specs

        return dict(fused_layout_param_specs(self))

    def _build_transform_fn(self, shard_fns=None):
        """Build a configured ``StateDictConverter.huggingface_to_easydel`` partial."""
        from easydel.layers import BaseMoeModule, Embed, ParallelMoELinear
        from easydel.utils.parameters_transformation import StateDictConverter

        def _paths(target_cls):
            return [".".join(map(str, pa)) for pa, _ in traversals.iter_module_search(self, target_cls)]

        moe_path = _paths(ParallelMoELinear)
        moe_block_path = _paths(BaseMoeModule)
        kwargs = dict(
            embedding_layer_names=_paths(nn.Embed) + _paths(Embed),
            layernorm_names=_paths(LayerNorm),
            moe_names=list({p.split(".")[-1] for p in moe_path}),
            moe_block_names=list({p.split(".")[-1] for p in moe_block_path}),
            moe_block_path=moe_block_path,
            moe_path=moe_path,
            dtype=self.param_dtype,
            reform_param=self._get_reform_param(),
            hf_flattened_wrappers=self._get_hf_flattened_wrappers(),
            checkpoint_key_normalizer=self._get_checkpoint_key_normalizer(),
            hf_model_type=getattr(self.config, "model_type", None),
            fp32_param_patterns=tuple(self.fp32_param_patterns),
        )
        if shard_fns is not None:
            kwargs["shard_fns"] = shard_fns
        return partial(StateDictConverter.huggingface_to_easydel, **kwargs)

    @property
    def transform_fn(self):
        """HuggingFace -> EasyDeL parameter converter with this module's shard functions."""
        return self._build_transform_fn(shard_fns=self._shard_fns)

    @property
    def _generate_compatible_graphdef(self: Self):
        """GraphDef with gradient checkpointing disabled for generation."""
        return spx.export(_lazy_generation_dummy(self))[0]

    @property
    def _generate_compatible_graphother(self: Self):
        """Non-parameter state with gradient checkpointing disabled for generation."""
        _, state = spx.export(_lazy_generation_dummy(self))
        _, gother = self._partition_trainable_state(state)
        gother = traversals.recreate_meta_values(gother)
        live_gother = self.graphother
        if live_gother is not None and len(live_gother) > 0:
            gother = gother.overlay(live_gother)
        return materialize_meta_leaves(gother, seed=42)

    def merge_parameters(self: Self, tree: spx.State, *, selector: spx.SelectorSugar | None = None) -> Self:
        """Merge a replacement trainable state ``tree`` back into the module."""
        gdef, _, gother = self.split_module(trainable_selector=selector)
        return self.merge_module(gdef, tree, gother)

    def split_parameters(self, selector: spx.SelectorSugar | None = None) -> spx.State:
        """Return the selected trainable state subtree."""
        _, state = spx.export(self)
        return self._partition_trainable_state(state, trainable_selector=selector)[0]

    def merge_parameter_values(self: Self, parameter_values: dict, *, selector: spx.SelectorSugar | None = None) -> Self:
        """Merge a flat or nested ``path -> value`` mapping into the selected trainable state."""
        current_state = self.split_parameters(selector).copy()
        current_values = flatten_dict(current_state.raw())
        path_aliases: dict[tuple, list[tuple]] = {}
        for key in current_values:
            for alias in {key[1:], (".".join(map(str, key[1:])),)}:
                path_aliases.setdefault(alias, []).append(key)
        if not is_flatten(parameter_values):
            parameter_values = flatten_dict(parameter_values)
        for key, value in parameter_values.items():
            if key not in current_values:
                matches = path_aliases.get(key, ())
                if len(matches) != 1:
                    reason = "ambiguous across collections" if matches else "not found"
                    raise KeyError(f"Parameter key {key} {reason} in the current model state.")
                key = matches[0]
            current_state.set(key[0], key[1:], value)
        return self.merge_parameters(current_state, selector=selector)

    def flops_per_token(
        self,
        sequence_length: int | None = None,
        include_loss: bool = True,
        include_backward: bool = False,
    ) -> float:
        """Estimate FLOPs per token for this model configuration."""
        from .utils import ActivationType, FlopCalcConfig, flops_per_token

        def _cfg(source, *names, default=0):
            for name in names:
                if (val := getattr(source, name, None)) is not None:
                    return val
            return default

        def _int(value, default=0):
            if value is None:
                return default
            try:
                return int(value)
            except (TypeError, ValueError):
                return default

        def _act(source, default=ActivationType.SILU):
            val = _cfg(source, "hidden_act", "activation_function", "activation", default=default)
            try:
                return ActivationType(val)
            except (TypeError, ValueError):
                return val

        def _count_moe_layers(source, num_layers, num_experts):
            if num_experts <= 1 or num_layers <= 0:
                return 0
            explicit = _cfg(source, "num_moe_layers", "moe_num_layers", default=None)
            if explicit is not None:
                return max(0, min(_int(explicit), num_layers))
            mlp_layer_types = getattr(source, "mlp_layer_types", None)
            if mlp_layer_types is not None:
                return sum(
                    1
                    for lt in list(mlp_layer_types)[:num_layers]
                    if "moe" in str(lt).lower() or "sparse" in str(lt).lower()
                )
            mlp_only_layers = getattr(source, "mlp_only_layers", None)
            if isinstance(mlp_only_layers, (list, tuple, set)):
                sparse_step = max(1, _int(_cfg(source, "decoder_sparse_step", default=1), 1))
                dense_only = {i for i in mlp_only_layers if 0 <= i < num_layers}
                return sum(1 for i in range(num_layers) if i not in dense_only and (i + 1) % sparse_step == 0)
            layer_types = getattr(source, "layer_types", None)
            if layer_types is not None:
                moe_marked = sum(1 for lt in list(layer_types)[:num_layers] if "moe" in str(lt).lower())
                if moe_marked:
                    return moe_marked
            first_dense = _int(_cfg(source, "first_k_dense_replace", "first_k_dense_layers", default=0))
            freq = max(1, _int(_cfg(source, "moe_layer_freq", "decoder_sparse_step", default=1), 1))
            return sum(1 for i in range(first_dense, num_layers) if i % freq == 0)

        try:
            config = self.config
            text_cfg = getattr(config, "text_config", config)
            vis_cfg = getattr(config, "vision_config", config)
            if sequence_length is None:
                sequence_length = _cfg(
                    text_cfg,
                    "granted_mask_max_position_embedding",
                    "max_position_embeddings",
                    "n_positions",
                    "seq_length",
                    default=2048,
                )
            num_heads = _int(_cfg(text_cfg, "num_attention_heads", "n_head", "num_heads"))
            hidden_dim = _int(_cfg(text_cfg, "hidden_size", "n_embd", "d_model"))
            num_layers = _int(_cfg(text_cfg, "num_hidden_layers", "n_layer", "num_layers", "depth"))
            num_experts = _int(
                _cfg(text_cfg, "num_local_experts", "num_experts", "n_routed_experts", "n_experts", default=1), 1
            )
            num_shared = _int(_cfg(text_cfg, "num_shared_experts", "n_shared_experts", default=0))
            moe_inter = _cfg(text_cfg, "moe_intermediate_size", "moe_ffn_dim", "expert_intermediate_size", default=None)
            moe_inter = _int(moe_inter) if moe_inter is not None else None
            shared_inter = _int(
                _cfg(
                    text_cfg,
                    "shared_expert_intermediate_size",
                    "moe_shared_expert_intermediate_size",
                    "shared_intermediate_size",
                    default=0,
                )
            )
            if shared_inter <= 0 and num_shared > 0 and moe_inter:
                shared_inter = moe_inter

            fconf = FlopCalcConfig(
                hidden_dim=hidden_dim,
                intermediate_dim=_int(_cfg(text_cfg, "intermediate_size", "ffn_dim", "n_inner", default=hidden_dim * 4)),
                num_layers=num_layers,
                num_heads=num_heads,
                activation_type=_act(text_cfg),
                head_dim=_int(_cfg(text_cfg, "head_dim", default=hidden_dim // num_heads if num_heads else 0)),
                kv_heads=_int(_cfg(text_cfg, "num_key_value_heads", "num_kv_heads", default=num_heads), num_heads),
                seq_len=sequence_length,
                task=self._model_task,
                vocab_size=_int(_cfg(text_cfg, "vocab_size", default=_cfg(config, "vocab_size", default=0))),
                include_loss=include_loss,
                num_labels=_int(_cfg(text_cfg, "num_labels", default=0)),
                num_experts=num_experts,
                num_shared_experts=num_shared,
                num_experts_per_tok=_int(
                    _cfg(text_cfg, "num_experts_per_tok", "num_experts_per_token", "moe_top_k", "top_k", default=1), 1
                ),
                moe_intermediate_dim=moe_inter,
                shared_expert_intermediate_dim=shared_inter,
                num_moe_layers=_count_moe_layers(text_cfg, num_layers, num_experts),
                layer_types=getattr(text_cfg, "layer_types", None),
                sliding_window=_cfg(text_cfg, "sliding_window", "window_size", default=None),
                glu=getattr(text_cfg, "glu_mlp", True),
                vision_hidden_dim=_int(_cfg(vis_cfg, "hidden_size", "d_model", default=0)),
                vision_intermediate_dim=_int(_cfg(vis_cfg, "intermediate_size", "mlp_dim", "ffn_dim", default=0)),
                vision_num_heads=_int(_cfg(vis_cfg, "num_attention_heads", "num_heads", default=0)),
                vision_num_layers=_int(_cfg(vis_cfg, "num_hidden_layers", "num_layers", "depth", default=0)),
                vision_seq_len=_cfg(
                    vis_cfg, "max_position_embeddings", "num_position_embeddings", "seq_length", default=0
                ),
                vision_head_dim=_cfg(vis_cfg, "head_dim", default=None),
                vision_activation_type=_act(vis_cfg, ActivationType.GELU),
            )
            flops = flops_per_token(fconf)
            return flops * 3 if include_backward else flops
        except Exception as exc:
            logger.warning_once(f"Calculating Flops Failed! {type(exc).__name__}: {exc}")
            return 1

    def _flop(self, *args, **kwargs) -> float | None:
        """Estimate forward-pass FLOPs by tracing a jaxpr."""
        from .utils import count_flop_jaxpr

        return count_flop_jaxpr(jax.make_jaxpr(self.forward)(*args, **kwargs))

    @property
    def pure_transform_fn(self: Self):
        """HuggingFace -> EasyDeL parameter converter without bound shard functions."""
        return self._build_transform_fn(shard_fns=None)

    @property
    def _default_loss_config(self: Self) -> LossConfig | None:
        return None

    def compute_loss(
        self,
        *,
        labels: Array | None = None,
        loss_config: LossConfig | None = None,
        loss_kwargs: dict | None = None,
        **batch,
    ) -> tuple[tp.Any, LossMetrics]:
        """Run a forward pass and compute task loss and auxiliary metrics."""
        if labels is None and self.loss_function.__name__ == ForCausalLMLoss.__name__:
            labels = batch.get("input_ids")
        if self.loss_function.__name__ == ForSequenceClassificationLoss.__name__ and loss_config is None:
            if not hasattr(self.config, "num_labels"):
                raise ValueError(
                    "in order to use `SequenceClassification` Models in `EasyDeL` you first need to attach"
                    " `num_labels` to model `config`"
                )
            loss_config = LossConfig(num_labels=self.config.num_labels)
        if labels is None:
            raise ValueError("`labels` can not be `None` for computing loss.")

        loss_kwargs = loss_kwargs or {}
        batch = fold_sequence_packing_segments(batch)
        forward_batch = batch
        try:
            call_params = inspect.signature(self.forward).parameters
        except (TypeError, ValueError):
            call_params = None
        if call_params is not None and not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in call_params.values()):
            accepted = set(call_params)
            forward_batch = {k: v for k, v in batch.items() if k in accepted}
        if forward_batch.get("input_ids") is not None and forward_batch.get("inputs_embeds") is not None:
            forward_batch = {k: v for k, v in forward_batch.items() if k != "inputs_embeds"}

        forward_plan = self.loss_strategy.plan_forward(
            module=self, labels=labels, loss_config=loss_config, batch=batch, loss_kwargs=loss_kwargs
        )
        if forward_plan.forward_kwargs:
            forward_batch = {**forward_batch, **forward_plan.forward_kwargs}

        with use_loss_config(loss_config):
            outputs = self(**forward_batch)

        if bool(getattr(loss_config, "mtp_only", False)):
            mtp_loss = getattr(outputs, "mtp_loss", None)
            if mtp_loss is None:
                raise ValueError("loss_config.mtp_only=True requires the model output to expose `mtp_loss`.")
            other_metrics = {"mtp_loss": mtp_loss}
            if (aux_loss := getattr(outputs, "aux_loss", None)) is not None:
                other_metrics["aux_loss"] = aux_loss
            loss_output = LossMetrics(loss=mtp_loss, z_loss=jnp.zeros_like(mtp_loss), other_metrics=other_metrics)
            return outputs.replace(loss=loss_output.loss), loss_output

        config_mesh = getattr(self.config, "_hidden_mesh", None) or getattr(self.config, "mesh", None)
        axis_names = tuple(getattr(self.config, "sharding_axis_names", ()))
        axis_dims = tuple(getattr(self.config, "sharding_axis_dims", ()))
        config_has_pp = (
            "pp" in axis_names and (pp_idx := axis_names.index("pp")) < len(axis_dims) and int(axis_dims[pp_idx]) > 1
        )
        loss_paxis = (
            None
            if is_mpmd_mesh(config_mesh)
            or int(getattr(config_mesh, "shape", {}).get("pp", 1)) > 1
            or config_has_pp
            or getattr(self.mesh, "is_mpmd", False)
            else self.config.partition_axis
        )

        loss_output: LossMetrics = self.loss_strategy.compute(
            module=self,
            outputs=outputs,
            labels=labels,
            loss_config=loss_config,
            batch=batch,
            loss_kwargs=loss_kwargs,
            paxis=loss_paxis,
            forward_plan=forward_plan,
        )

        text_cfg = self.config.get_text_config() if hasattr(self.config, "get_text_config") else self.config
        loop_aux_weight = float(getattr(text_cfg, "loop_aux_step_loss_weight", 0.0) or 0.0)
        loop_aux_hiddens = getattr(outputs, "loop_aux_hidden_states", None)
        if loop_aux_weight > 0.0 and loop_aux_hiddens:
            need_logits = bool(getattr(forward_plan, "forward_kwargs", {}).get("apply_lm_head", True))
            aux_step_losses = []
            for aux_h in loop_aux_hiddens:
                if need_logits and hasattr(self, "compute_lm_logits"):
                    prepared = self.prepare_lm_head_inputs(aux_h) if hasattr(self, "prepare_lm_head_inputs") else aux_h
                    aux_out = outputs.replace(last_hidden_state=aux_h, logits=self.compute_lm_logits(prepared))
                else:
                    aux_out = outputs.replace(last_hidden_state=aux_h, logits=None)
                aux_metrics = self.loss_strategy.compute(
                    module=self,
                    outputs=aux_out,
                    labels=labels,
                    loss_config=loss_config,
                    batch=batch,
                    loss_kwargs=loss_kwargs,
                    paxis=loss_paxis,
                    forward_plan=forward_plan,
                )
                aux_step_losses.append(aux_metrics.loss.astype(jnp.float32))
            main_ce = loss_output.loss.astype(jnp.float32)
            mean_aux_ce = sum(aux_step_losses) / float(len(aux_step_losses))
            combined_ce = ((1.0 - loop_aux_weight) * main_ce + loop_aux_weight * mean_aux_ce).astype(
                loss_output.loss.dtype
            )
            other_metrics = {
                **(loss_output.other_metrics or {}),
                "loop_main_nll": jax.lax.stop_gradient(main_ce),
                "loop_aux_nll": jax.lax.stop_gradient(mean_aux_ce),
                "loop_delta_nll": jax.lax.stop_gradient(mean_aux_ce - main_ce),
                **{f"loop_pass{i + 1}_nll": jax.lax.stop_gradient(ce) for i, ce in enumerate(aux_step_losses)},
            }
            loss_output = loss_output.replace(loss=combined_ce, other_metrics=other_metrics)

        if getattr(outputs, "aux_loss", None) is not None:
            other_metrics = dict(loss_output.other_metrics or {})
            for name in ("aux_loss", "mtp_loss", "indexer_aux_loss"):
                if (val := getattr(outputs, name, None)) is not None:
                    other_metrics.setdefault(name, val)
            loss_output = loss_output.replace(other_metrics=other_metrics)
            loss_output.loss = loss_output.loss + outputs.aux_loss

        return outputs.replace(loss=loss_output.loss), loss_output

    def _tie_embeddings_enabled(self) -> bool:
        """Return whether the LM head should share weights with the input embedding."""
        config_tie = next(
            (
                getattr(self.config, k)
                for k in ("tie_word_embeddings", "use_lm_head", "share_input_output_layers")
                if hasattr(self.config, k)
            ),
            False,
        )
        return bool(config_tie) or bool(getattr(getattr(self, "_tie_embeddings_feature", None), "tie", False))

    def apply_lm_head(self, hidden_states: Array) -> Array:
        """Project ``hidden_states`` to vocabulary logits, honoring tied embeddings."""
        head = self.get_lm_head()
        return tp.cast(Array, head(hidden_states, w=self._tied_lm_head_weight(head)))

    def _lm_head_kernel_spec(self: Self, head: tp.Any, shape: tuple[int, ...]) -> PartitionSpec | None:
        """Resolve the LM head kernel's intended :class:`PartitionSpec`."""
        head_name = type(head).__name__
        try:
            resolver = self.config.runtime_sharding_resolver.with_mesh(self.config.mesh)
        except Exception as exc:
            logger.warn_once(f"tied LM-head: no sharding resolver/mesh available for {head_name}: {exc!r}")
            return None
        metadata = getattr(getattr(head, "weight", None), "metadata", None)
        if metadata:
            try:
                if (spec := resolver.resolve_metadata(metadata, shape=shape)) is not None:
                    return spec
            except Exception as exc:
                logger.warn_once(f"tied LM-head: resolving {head_name}.weight metadata failed: {exc!r}")
        layout = getattr(head, "sharding_layout", None)
        if layout is None:
            layout = {"column": spx.common_types.ColumnWise, "row": spx.common_types.RowWise}.get(
                getattr(head, "_direction", None)
            )
        if layout is None:
            return None
        try:
            return resolver.resolve_layout(layout, shape=shape)
        except Exception as exc:
            logger.warn_once(f"tied LM-head: resolving {head_name} layout {layout!r} failed: {exc!r}")
            return None

    def _tied_lm_head_weight(self: Self, head: tp.Any) -> Array | None:
        """Return the transposed embedding weight resharded to ``head``'s kernel layout, or ``None``."""
        if not self._tie_embeddings_enabled():
            return None
        w = tp.cast(Array, self.get_embedding().weight.value.T)
        if getattr(w, "shape", None) is None:
            return w
        spec = self._lm_head_kernel_spec(head, tuple(w.shape))
        if spec is None:
            logger.warn_once(
                f"tied LM-head weight could not be resharded: no partition spec resolved for "
                f"{type(head).__name__} at shape {tuple(w.shape)}; the transposed embedding keeps its "
                "row-parallel layout and GSPMD may materialize replicated full-vocab logits."
            )
            return w
        return tp.cast(
            Array,
            spx.with_sharding_constraint(
                w, spec, mesh=self.config.mesh, metadata=getattr(getattr(head, "weight", None), "metadata", None)
            ),
        )

    _LM_HEAD_PREGATHER_MAX_SHARD_BYTES: tp.ClassVar[int] = 1 << 30

    def _pregather_lm_head_weight(self: Self, head: tp.Any, w: Array | None) -> Array | None:
        """Hoist FSDP all-gather of the LM-head kernel once outside chunked-loss loops."""
        raw_limit = getattr(self.config, "lm_head_pregather_max_bytes", None)
        max_shard_bytes = self._LM_HEAD_PREGATHER_MAX_SHARD_BYTES if raw_limit is None else int(raw_limit)
        if max_shard_bytes <= 0:
            return w
        raw = w if w is not None else getattr(getattr(head, "weight", None), "value", None)
        mesh = getattr(self.config, "mesh", None)
        paxis = getattr(self.config, "partition_axis", None)
        if not isinstance(raw, jax.core.Tracer) or raw.ndim != 2 or mesh is None or is_mpmd_mesh(mesh) or paxis is None:
            return w
        try:
            fsdp_resolved = paxis.resolve_axis(axes=[spx.common_types.FSDP], mode=spx.common_types.MODE_TRAIN)[0]
        except Exception:
            return w
        fsdp_axes = set(normalize_axis_names(fsdp_resolved))
        mesh_shape = dict(getattr(mesh, "shape", {}) or {})
        fsdp_size = 1
        for ax in fsdp_axes:
            fsdp_size *= int(mesh_shape.get(ax, 1))
        if fsdp_size <= 1:
            return w
        spec = self._lm_head_kernel_spec(head, tuple(raw.shape))
        if spec is None or len(spec) != 2:
            return w

        def _drop_fsdp(entry: tp.Any) -> tp.Any:
            if entry is None:
                return None
            if isinstance(entry, str):
                return None if entry in fsdp_axes else entry
            kept = tuple(ax for ax in entry if ax not in fsdp_axes)
            return None if not kept else (kept[0] if len(kept) == 1 else kept)

        gathered_spec = PartitionSpec(*(_drop_fsdp(e) for e in spec))
        if gathered_spec == spec:
            return w
        shard_div = 1
        for entry in gathered_spec:
            for ax in normalize_axis_names(entry):
                shard_div *= int(mesh_shape.get(ax, 1))
        target_dtype = getattr(head, "dtype", None) or raw.dtype
        if (int(raw.shape[0]) * int(raw.shape[1]) * jnp.dtype(target_dtype).itemsize) // max(
            1, shard_div
        ) > max_shard_bytes:
            return w
        pregathered = raw.astype(target_dtype) if raw.dtype != target_dtype else raw
        return tp.cast(Array, spx.with_sharding_constraint(pregathered, gathered_spec, mesh=mesh))

    def make_lm_head_fn(self, vocab_shard_stage: int | None = None) -> "Callable[[Array], Array]":
        """Return a trace-safe callable ``fn(hidden_states) -> logits`` bypassing ``nn.remat`` wrappers."""
        del vocab_shard_stage
        head = self.get_lm_head()
        w = self._pregather_lm_head_weight(head, self._tied_lm_head_weight(head))
        native_forward = getattr(head, "native_forward", None)
        if native_forward is None:

            def native_forward(hidden_states: "Array", *, w: "Array | None" = None) -> "Array":
                return tp.cast(Array, head(hidden_states) if w is None else head(hidden_states, w=w))

        def _project(hidden_states: "Array") -> "Array":
            return tp.cast(Array, native_forward(hidden_states, w=w))

        return _project

    @staticmethod
    def _recursive_config_children(config: EasyDeLBaseConfig) -> tuple[EasyDeLBaseConfig, ...]:
        """Collect nested :class:`EasyDeLBaseConfig` objects from ``__dict__`` without triggering properties."""
        config_dict = getattr(config, "__dict__", None)
        if not isinstance(config_dict, dict):
            return ()
        out: list[EasyDeLBaseConfig] = []
        seen_ids: set[int] = set()
        sub_configs = config_dict.get("sub_configs")
        candidates = ([config_dict.get(k) for k in sub_configs] if isinstance(sub_configs, dict) else []) + list(
            config_dict.values()
        )
        for value in candidates:
            if isinstance(value, EasyDeLBaseConfig) and id(value) not in seen_ids:
                seen_ids.add(id(value))
                out.append(value)
        return tuple(out)

    @staticmethod
    def _apply_recursive_config_updates(config: EasyDeLBaseConfig, updates: Mapping[str, tp.Any]) -> None:
        """Apply ``updates`` recursively to nested child configs."""
        visited = {id(config)}
        pending = list(EasyDeLBaseModule._recursive_config_children(config))
        while pending:
            sub_cfg = pending.pop()
            if id(sub_cfg) in visited:
                continue
            visited.add(id(sub_cfg))
            sub_dict = getattr(sub_cfg, "__dict__", None)
            for key, value in updates.items():
                if (isinstance(sub_dict, dict) and key in sub_dict) or hasattr(type(sub_cfg), key):
                    with contextlib.suppress(AttributeError):
                        setattr(sub_cfg, key, value)
            pending.extend(EasyDeLBaseModule._recursive_config_children(sub_cfg))

    @staticmethod
    def _normalize_rebuild_quantization_config(config: EasyDeLBaseConfig):
        """Coerce a dict ``config.quantization_config`` into a typed :class:`QuantizationConfig` in place."""
        qcfg = getattr(config, "quantization_config", None)
        if isinstance(qcfg, dict):
            from easydel.layers import QuantizationConfig

            qcfg = QuantizationConfig.coerce(qcfg, strict=False)
            config.quantization_config = qcfg
        return qcfg

    def _lazy_init_rebuilt_module(self, config: EasyDeLBaseConfig):
        """Lazy-init a sibling module from ``config``, re-applying quantization if ``self`` is quantized."""
        module = self.lazy_init(
            config=config, dtype=self.dtype, param_dtype=self.param_dtype, precision=self.precision, rngs=self.rngs
        )
        qcfg = self._normalize_rebuild_quantization_config(config)
        if qcfg is None or not self.is_quantized:
            return module
        from easydel.layers import EasyQuantizer

        return EasyQuantizer(quantization_config=qcfg).apply_quantization(module, verbose=False)

    def update_module(self, recursive_update: bool = False, **kwargs: Unpack[EasyDeLBaseConfigDict]):
        """Update ``self.config`` in place, rebuild the graph definition, and rebind existing state."""
        module = _rebuild_with_config(self, self.config, recursive_update, kwargs)
        return self.merge_module(module.graphdef, self.graphstate, self.graphother)

    def new_graphdef(self, recursive_update: bool = False, **kwargs: Unpack[EasyDeLBaseConfigDict]):
        """Build a new :class:`spx.GraphDef` on a deep-copied config without mutating ``self.config``."""
        return _rebuild_with_config(self, deepcopy(self.config), recursive_update, kwargs).graphdef

    def __hash__(self):
        return self.static_hash(None)

    def static_hash(self, pop_things: list[str] | None = None):
        """Compute a deterministic signed integer hash of this module's state and configuration."""
        from ejkernel.callib import get_args_signature  # pyright: ignore[reportMissingTypeStubs]

        dict_config = self.config.to_dict()
        for key in pop_things or ():
            dict_config.pop(key)
        tree_hash = get_args_signature(
            (self.graphstate, self.graphother), dict_config, static_argnames=tuple(dict_config)
        )
        return int.from_bytes(hashlib.md5(tree_hash.encode("utf-8")).digest(), byteorder="big", signed=True)


__all__ = (
    "EasyDeLBaseConfig",
    "EasyDeLBaseConfigDict",
    "EasyDeLBaseModule",
    "ParameterTransformRule",
)
