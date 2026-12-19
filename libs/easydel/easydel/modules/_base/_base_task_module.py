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

"""Abstract base class and logit-postprocessing helpers for EasyDeL task wrappers."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from copy import deepcopy
from numbers import Number
from types import CodeType, FunctionType, MethodType
from typing import Any, Generic, TypeVar, cast

import jax
import spectrax as spx
from jax import lax
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array
from spectrax import apply_logical_sharding, common_types

from easydel.infra.base_config import EasyDeLBaseConfig
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.loss_utils import auxiliary_load_balancing_loss_func
from easydel.infra.sharding import is_mpmd_mesh

from ._features import (
    GradientCheckpointingFeature,
    LogitCapFeature,
    RouterAuxLossFeature,
    SequenceLengthPoolingFeature,
    TieEmbeddingsFeature,
)
from ._protocols import BaseModelProtocol

# Type variables for generic base models and configs
ModelT = TypeVar("ModelT", bound=BaseModelProtocol)
"""Type variable for base model types that implement BaseModelProtocol."""

ConfigT = TypeVar("ConfigT", bound=EasyDeLBaseConfig)
"""Type variable for configuration types that extend EasyDeLBaseConfig."""


def resolve_final_logit_softcapping(config: Any) -> float | None:
    """Resolve a truthy ``final_logit_softcapping`` value from ``config`` or its text config.

    Checks ``config.final_logit_softcapping`` first (plain causal-LM configs
    and test doubles) and falls back to ``config.get_text_config()`` /
    ``config.text_config`` for multimodal wrappers. Returns ``None`` when unset
    or falsy (e.g. ``0.0``).
    """
    if config is None:
        return None
    cap = getattr(config, "final_logit_softcapping", None)
    if cap is None:
        get_text_config = getattr(config, "get_text_config", None)
        text_config = get_text_config() if callable(get_text_config) else getattr(config, "text_config", None)
        cap = getattr(text_config, "final_logit_softcapping", None)
    return cap if cap else None


def apply_logit_softcapping(logits: Array, cap_value: float | None) -> Array:
    """Apply ``cap * tanh(logits / cap)`` in ``logits.dtype`` when ``cap_value`` is truthy."""
    if not cap_value:
        return logits
    cap = jnp.asarray(cap_value, dtype=logits.dtype)
    return cap * jnp.tanh(logits / cap)


def make_scaled_logit_postprocess(
    scale: float | None,
    *,
    clip_fn: Callable[[Array], Array] | None = None,
) -> Callable[[Array], Array] | None:
    """Build a scalar-only logit postprocessor applying optional clipping then scalar scaling.

    Captures only scalar ``scale`` and ``clip_fn`` (never a live model) so
    split/compiled LM-head callbacks release the owning module cleanly.
    """
    if scale is None or scale == 1.0:
        return clip_fn
    scalar = float(scale)
    if clip_fn is None:

        def _scale(logits: Array) -> Array:
            """Apply the captured scalar logit scale."""
            return logits * scalar

        return _scale

    def _clip_then_scale(logits: Array) -> Array:
        """Apply base clipping before scalar logit scaling."""
        return clip_fn(logits) * scalar

    return _clip_then_scale


def make_softcap_logit_postprocess(
    cap_value: float | None,
    *,
    clip_fn: Callable[[Array], Array] | None = None,
    softcap_first: bool = False,
) -> Callable[[Array], Array] | None:
    """Build a scalar-only logit postprocessor combining optional base clipping and tanh soft-capping.

    Captures only scalar ``cap_value`` and ``clip_fn`` (never a live model) so
    split/compiled LM-head callbacks release the owning module cleanly.
    """
    if not cap_value:
        return clip_fn
    if clip_fn is None:

        def _softcap(logits: Array) -> Array:
            """Apply the captured tanh logit soft-cap."""
            return apply_logit_softcapping(logits, cap_value)

        return _softcap

    if softcap_first:

        def _softcap_then_clip(logits: Array) -> Array:
            """Apply the tanh logit soft-cap before base clipping."""
            return clip_fn(apply_logit_softcapping(logits, cap_value))

        return _softcap_then_clip

    def _clip_then_softcap(logits: Array) -> Array:
        """Apply base clipping before the tanh logit soft-cap."""
        return apply_logit_softcapping(clip_fn(logits), cap_value)

    return _clip_then_softcap


class BaseTaskModule(EasyDeLBaseModule, Generic[ModelT, ConfigT], ABC):
    """Abstract generic base class for task-specific EasyDeL model wrappers.

    Supports declarative class-level registration and wiring (``_task_type``,
    ``_model_type``, ``_config_class``, ``_base_model_class``, ``_base_model_name``,
    ``_tie_word_embeddings*``, ``_logit_scale_attr``, ``_use_final_logit_softcapping``,
    ``_router_aux_loss_coef_attr``), chunked LM-head projection, and pooling/aux-loss features.
    """

    # Class variables for registration and declarative task setup (set by subclasses)
    _task_type: TaskType | None = None
    _auto_register: bool = True
    _model_type: str | None = None
    _config_class: type | None = None
    _base_model_class: type | None = None
    _base_model_name: str = "model"
    _tie_word_embeddings: bool | None = None
    _tie_word_embeddings_from_config: bool = False
    _logit_scale_attr: str | None = None
    _use_final_logit_softcapping: bool = False
    _router_aux_loss_coef_attr: str | None = None
    _default_dtype: jnp.dtype = jnp.bfloat16
    _default_param_dtype: jnp.dtype = jnp.bfloat16
    _default_precision: jax.lax.PrecisionLike = None

    def __init_subclass__(cls, **kwargs):
        """Handle automatic registration and declarative subclass wiring."""
        super().__init_subclass__(**kwargs)

        if cls._auto_register and cls._task_type is not None:
            # Only register if this is a concrete subclass with a model type
            if cls._model_type is not None and cls._config_class is not None:
                register_module(
                    task_type=cls._task_type,
                    config=cls._config_class,
                    model_type=cls._model_type,
                )(cls)

        if "_base_model_class" in cls.__dict__ and cls._base_model_class is not None and "__init__" not in cls.__dict__:
            default_dtype = cls._default_dtype
            default_param_dtype = cls._default_param_dtype
            default_precision = cls._default_precision

            def __init__(
                self,
                config: Any,
                dtype: jnp.dtype = default_dtype,
                param_dtype: jnp.dtype = default_param_dtype,
                precision: jax.lax.PrecisionLike = default_precision,
                *,
                rngs: spx.Rngs,
            ):
                super(cls, self).__init__(
                    config=config,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    precision=precision,
                    rngs=rngs,
                )

            cls.__init__ = __init__  # type: ignore[method-assign]

        if (
            "_logit_scale_attr" in cls.__dict__
            and cls._logit_scale_attr is not None
            and "get_lm_logit_postprocess" not in cls.__dict__
        ):
            scale_attr = cls._logit_scale_attr

            def _get_scaled_lm_logit_postprocess(self, _scale_attr: str = scale_attr):
                return BaseTaskModule._build_lm_logit_postprocess(self, logit_scale_attr=_scale_attr)

            cls.get_lm_logit_postprocess = _get_scaled_lm_logit_postprocess  # type: ignore[method-assign]

    def __init__(
        self,
        config: ConfigT,
        base_model: ModelT | None = None,
        base_model_class: type[ModelT] | None = None,
        base_model_name: str | None = None,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        tie_word_embeddings: bool | None = None,
        logit_cap: float | None = None,
        router_aux_loss_coef: float | None = None,
        pooling_strategy: str = "last",
        head_bias: bool = False,
        head_kernel_init: Callable | None = None,
    ):
        """Initialize the base model wrapper and task features (logit cap, tying, aux loss, pooling, remat)."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        if base_model_name is None:
            base_model_name = self._base_model_name
        if base_model is None:
            if base_model_class is None:
                base_model_class = self._base_model_class
            if base_model_class is None:
                raise ValueError("Either base_model or base_model_class must be provided")
            base_model = base_model_class(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )

        setattr(self, base_model_name, base_model)
        self._base_model_name = base_model_name

        if tie_word_embeddings is None:
            if self._tie_word_embeddings is not None:
                tie_word_embeddings = self._tie_word_embeddings
            elif self._tie_word_embeddings_from_config:
                tie_word_embeddings = bool(getattr(config, "tie_word_embeddings", False))
            else:
                tie_word_embeddings = False

        if router_aux_loss_coef is None and self._router_aux_loss_coef_attr is not None:
            router_aux_loss_coef = getattr(config, self._router_aux_loss_coef_attr, None)

        if self._logit_scale_attr is not None and not hasattr(self, self._logit_scale_attr):
            setattr(self, self._logit_scale_attr, getattr(config, self._logit_scale_attr, None))

        self._head_bias = head_bias
        self._head_kernel_init = head_kernel_init or jax.nn.initializers.normal(
            stddev=getattr(config, "initializer_range", 0.02)
        )

        self._logit_cap_feature = LogitCapFeature(logit_cap) if logit_cap is not None else None
        self._tie_embeddings_feature = TieEmbeddingsFeature(tie_word_embeddings)
        self._router_aux_loss_feature = (
            RouterAuxLossFeature(router_aux_loss_coef) if router_aux_loss_coef is not None else None
        )
        pad_token_id = getattr(config, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = -1
        self._pooling_feature = SequenceLengthPoolingFeature(strategy=pooling_strategy, pad_token_id=pad_token_id)
        self._gradient_checkpointing_feature = GradientCheckpointingFeature(
            policy=getattr(config, "gradient_checkpointing", None),
            save_names=getattr(config, "gradient_checkpointing_targets", None),
            exclude_names=getattr(config, "gradient_checkpointing_targets", None),
        )

    def _base_model_layer_count_for_head(self) -> int:
        """Return decoder stack length for final-stage PP placement, or ``0`` if unknown."""
        candidates = [self.base_model]
        for owner in list(candidates):
            for attr_name in ("language_model", "text_model", "decoder", "model", "transformer", "gpt"):
                nested = getattr(owner, attr_name, None)
                if nested is not None and nested not in candidates:
                    candidates.append(nested)

        for owner in candidates:
            for layers_name in ("layers", "h", "blocks", "block", "layer"):
                layers = getattr(owner, layers_name, None)
                if layers is None:
                    continue
                try:
                    count = len(layers)
                except TypeError:
                    continue
                if count:
                    return int(count)
        return 0

    def _create_task_head_on_last_stage(self, factory: Callable[[], Any]) -> Any:
        """Construct a task head via ``factory`` inside the decoder's final PP stage context."""
        stage_total = self._base_model_layer_count_for_head()
        if stage_total:
            with self.assign_layer_stage(stage_total - 1, total_layers=stage_total):
                return factory()
        return factory()

    @property
    def base_model(self) -> ModelT:
        """Access the wrapped base model via ``self._base_model_name``."""
        return getattr(self, self._base_model_name)

    def apply_logit_cap(self, logits):
        """Apply symmetric logit clipping if configured, otherwise return ``logits`` unchanged."""
        if self._logit_cap_feature is not None:
            return self._logit_cap_feature.apply(logits)
        return logits

    def _snapshot_logit_cap(self, apply_cap: Callable) -> Callable:
        """Rebind a custom cap to a parameter-free snapshot of its settings.

        Scalar instance settings and attributes referenced by the callback (or
        its helper methods) are copied. This never deep-copies the backbone to
        detach a bound method. Keeping the original class allows inherited helpers and
        zero-argument ``super()`` in existing overrides to keep working.

        Args:
            apply_cap: Existing custom clipping function or bound method.

        Returns:
            An independent clipping callback with no live model capture.

        Raises:
            TypeError: A custom cap depends on parameterized state rather than
                scalar settings or parameter-free components.
        """
        snapshot = object.__new__(type(self))
        memo = {id(self): snapshot}
        captured_names = set()

        def check_parameter_free(value, seen):
            """Reject parameters before copying, without allocating arrays."""
            if id(value) in seen:
                return
            seen.add(id(value))
            if isinstance(value, (spx.Variable, jax.Array)) or (
                hasattr(value, "shape") and hasattr(value, "dtype") and not isinstance(value, (Number, type))
            ):
                raise TypeError("Custom logit caps must capture only scalar settings or parameter-free components")
            if isinstance(value, (str, bytes, Number, type)) or value is None:
                return
            if isinstance(value, MethodType):
                check_parameter_free(value.__self__, seen)
                check_parameter_free(value.__func__, seen)
            elif isinstance(value, FunctionType):
                for cell in value.__closure__ or ():
                    check_parameter_free(cell.cell_contents, seen)
                check_parameter_free(value.__defaults__, seen)
                check_parameter_free(value.__kwdefaults__, seen)
            elif isinstance(value, dict):
                for key, item in value.items():
                    check_parameter_free(key, seen)
                    check_parameter_free(item, seen)
            elif isinstance(value, (tuple, list, set, frozenset)):
                for item in value:
                    check_parameter_free(item, seen)
            elif hasattr(value, "__dict__") and not isinstance(value, type):
                for item in vars(value).values():
                    check_parameter_free(item, seen)

        def attribute_names(code):
            """Include settings used inside comprehensions and nested functions."""
            yield from code.co_names
            for constant in code.co_consts:
                if isinstance(constant, CodeType):
                    yield from attribute_names(constant)
                elif isinstance(constant, str):
                    # getattr(self, "setting", default) does not list setting
                    # in co_names, but it still depends on its current value.
                    yield constant

        def capture(value):
            """Copy settings and rebind methods/closures referring to this owner."""
            if id(value) in memo:
                return memo[id(value)]
            if isinstance(value, MethodType) and value.__self__ is self:
                result = MethodType(capture(value.__func__), snapshot)
            elif isinstance(value, FunctionType):
                # Helpers and super() can introduce additional scalar settings.
                for name in attribute_names(value.__code__):
                    if name not in captured_names and hasattr(self, name):
                        captured_names.add(name)
                        descriptor = next((vars(base)[name] for base in type(self).__mro__ if name in vars(base)), None)
                        if isinstance(descriptor, property):
                            # A read-only property cannot be assigned, and its
                            # resolved value is not its storage. Copy the getter's
                            # dependencies and let the original descriptor run.
                            if descriptor.fget is not None:
                                capture(descriptor.fget)
                        else:
                            object.__setattr__(snapshot, name, capture(getattr(self, name)))
                if "super" in value.__code__.co_names:
                    for base in type(self).__mro__[1:]:
                        inherited = vars(base).get(value.__name__)
                        if isinstance(inherited, FunctionType) and inherited is not value:
                            capture(inherited)
                closure = None
                if value.__closure__ is not None:
                    closure = tuple(make_cell(capture(cell.cell_contents)) for cell in value.__closure__)
                result = FunctionType(
                    value.__code__, value.__globals__, value.__name__, capture(value.__defaults__), closure
                )
                result.__kwdefaults__ = capture(value.__kwdefaults__)
            else:
                check_parameter_free(value, set())
                result = deepcopy(value, memo)
            memo[id(value)] = result
            return result

        def make_cell(value):
            """Create a replacement closure cell without retaining its old owner."""
            return (lambda: value).__closure__[0]

        # Runtime-computed getattr names cannot be discovered from bytecode.
        # Preserve scalar instance settings as well, without traversing/copying
        # the model's backbone, parameters, or unrelated feature objects.
        for name, value in vars(self).items():
            if isinstance(value, (str, bytes, Number)) or value is None:
                captured_names.add(name)
                object.__setattr__(snapshot, name, value)
        return capture(apply_cap)

    def get_base_lm_logit_postprocess(self) -> Callable[[Array], Array] | None:
        """Capture the clipping stage, including existing custom overrides.

        Family-owned :meth:`get_lm_logit_postprocess` hooks can compose this
        stage before or after their scaling/soft-capping, matching their
        full-logit path. The standard implementation captures only its scalar
        cap. Existing ``apply_logit_cap`` overrides remain authoritative, but
        are rebound to snapshots of their scalar settings/parameter-free
        components rather than retaining the live model and its parameters.

        Returns:
            A clipping callable, or ``None`` for identity.
        """
        apply_cap = getattr(self, "apply_logit_cap", None)
        if callable(apply_cap) and getattr(apply_cap, "__func__", None) is not BaseTaskModule.apply_logit_cap:
            return BaseTaskModule._snapshot_logit_cap(self, apply_cap)
        if self._logit_cap_feature is None:
            return None
        cap = self._logit_cap_feature.cap_value

        def _clip(logits: Array) -> Array:
            """Apply the captured symmetric logit cap."""
            return jnp.clip(logits, -cap, cap)

        return _clip

    def _resolve_logit_scale(self, logit_scale_attr: str | None = None) -> float | None:
        """Resolve an optional scalar logit multiplier from the instance or config.

        Checks the live instance attribute before falling back to ``self.config`` so
        subclasses or test doubles that set ``self.logit_scale`` directly work without
        requiring a full config object. Returns ``None`` when no scale is configured or
        when the scale is unity (``1.0``).
        """
        attr = logit_scale_attr if logit_scale_attr is not None else getattr(self, "_logit_scale_attr", None)
        if attr is None:
            return None
        raw = getattr(self, attr, None)
        if raw is None:
            raw = getattr(getattr(self, "config", None), attr, None)
        if raw is None or raw == 1.0:
            return None
        return float(raw)

    def _build_lm_logit_postprocess(self, *, logit_scale_attr: str | None = None) -> Callable[[Array], Array] | None:
        """Compose base clipping, optional scalar scaling, and optional tanh soft-capping."""
        post = self.get_base_lm_logit_postprocess()
        scale = BaseTaskModule._resolve_logit_scale(self, logit_scale_attr)
        if scale is not None:
            post = make_scaled_logit_postprocess(scale, clip_fn=post)
        if getattr(self, "_use_final_logit_softcapping", False):
            post = make_softcap_logit_postprocess(
                resolve_final_logit_softcapping(getattr(self, "config", None)),
                clip_fn=post,
            )
        return post

    def get_lm_logit_postprocess(self) -> Callable[[Array], Array] | None:
        """Capture the complete post-projection transform for split LM heads.

        The ordinary task head projects first and then applies
        :meth:`apply_logit_cap`, optional scalar logit scaling (when
        ``_logit_scale_attr`` is set), and optional ``final_logit_softcapping``
        (when ``_use_final_logit_softcapping = True``) in
        :meth:`compute_lm_logits`. This hook reproduces that stage, including
        existing custom overrides. The standard clipping implementation captures
        only the scalar cap. ``None`` explicitly declares an identity transform,
        not permission for a caller to infer transformations from configuration
        attributes.

        Returns:
            A pure logits-to-logits callable, or ``None`` for identity.
        """
        return BaseTaskModule._build_lm_logit_postprocess(self)

    def make_lm_head_fn(self, vocab_shard_stage: int | None = None) -> Callable[[Array], Array]:
        """Trace-safe LM-head projection with logit post-processing.

        Extends ``EasyDeLBaseModule.make_lm_head_fn`` by wrapping the base
        projection with :meth:`get_lm_logit_postprocess`. Model subclasses
        that only override :meth:`get_lm_logit_postprocess` automatically
        inherit matching chunked/trace-safe projection without duplicating
        ``make_lm_head_fn``. When a subclass overrides ``make_lm_head_fn`` and
        calls ``super().make_lm_head_fn(...)`` before appending its own
        post-processing, only :meth:`get_base_lm_logit_postprocess` is applied
        here so custom scaling/soft-capping is never applied twice.

        ``vocab_shard_stage`` is forwarded to the base ``make_lm_head_fn`` so
        the column-parallel reshard of the tied-embedding LM-head weight (see
        :meth:`easydel.infra.base_module.EasyDeLBaseModule.make_lm_head_fn`)
        takes effect through this subclass too.
        """
        base_fn = super().make_lm_head_fn(vocab_shard_stage=vocab_shard_stage)
        if type(self).make_lm_head_fn is BaseTaskModule.make_lm_head_fn:
            postprocess_fn = self.get_lm_logit_postprocess()
        else:
            postprocess_fn = self.get_base_lm_logit_postprocess()
        if postprocess_fn is None:
            return base_fn

        def _project(hidden_states: Array) -> Array:
            """Trace-safe LM-head projection composed with logit post-processing."""
            return postprocess_fn(base_fn(hidden_states))

        return _project

    def _resolve_lmhead_chunksize(self, seq_len: int | None = None) -> int | None:
        """Return positive ``config.lmhead_chunksize`` clamped to ``seq_len``, or ``None`` if disabled."""

        chunk_size = self.config.lmhead_chunksize
        if chunk_size is None:
            return None
        chunk_size = int(chunk_size)
        if chunk_size <= 0:
            return None
        if seq_len is None:
            return chunk_size
        return max(1, min(chunk_size, int(seq_len)))

    def prepare_lm_head_inputs(self, hidden_states: Array) -> Array:
        """Apply ``HiddenStateSharding`` before the LM head (no-op under MPMD ``pp > 1``)."""
        mesh = getattr(self.config, "_hidden_mesh", None)
        if mesh is None:
            mesh = getattr(self.config, "mesh", None)
        axis_names = tuple(getattr(self.config, "sharding_axis_names", ()))
        axis_dims = tuple(getattr(self.config, "sharding_axis_dims", ()))
        config_has_pp = False
        if "pp" in axis_names:
            pp_index = axis_names.index("pp")
            config_has_pp = pp_index < len(axis_dims) and int(axis_dims[pp_index]) > 1
        if is_mpmd_mesh(mesh) or int(getattr(mesh, "shape", {}).get("pp", 1)) > 1 or config_has_pp:
            return hidden_states
        return cast(
            Array,
            apply_logical_sharding(
                hidden_states,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            ),
        )

    def _constrain_lm_logits(self, logits: Array) -> Array:
        """Apply ``(BATCH, LENGTH, VOCAB)`` logical sharding to 3-D LM logits."""
        if logits.ndim != 3:
            return logits
        return cast(
            Array,
            apply_logical_sharding(
                logits,
                axes=(common_types.BATCH, common_types.LENGTH, common_types.VOCAB),
                mode=common_types.MODE_TRAIN,
                partition_manager=self.config.runtime_sharding_resolver,
            ),
        )

    def compute_lm_logits(self, hidden_states: Array) -> Array:
        """Project hidden states to vocabulary logits (optionally token-chunked via ``lmhead_chunksize``)."""

        scale = BaseTaskModule._resolve_logit_scale(self)
        softcap = (
            resolve_final_logit_softcapping(getattr(self, "config", None))
            if getattr(self, "_use_final_logit_softcapping", False)
            else None
        )
        chunk_size = self._resolve_lmhead_chunksize(hidden_states.shape[1] if hidden_states.ndim == 3 else None)
        if chunk_size is None or hidden_states.ndim != 3 or hidden_states.shape[1] <= chunk_size:
            logits = checkpoint_name(self.apply_lm_head(hidden_states), "lm_head_output")
            logits = self.apply_logit_cap(logits)
            if scale is not None:
                logits = logits * scale
            if softcap:
                logits = apply_logit_softcapping(logits, softcap)
            return self._constrain_lm_logits(logits)

        batch_size, seq_len, _hidden_dim = hidden_states.shape
        pad_len = (-seq_len) % chunk_size
        if pad_len:
            hidden_states = jnp.pad(hidden_states, ((0, 0), (0, pad_len), (0, 0)))

        padded_seq_len = hidden_states.shape[1]
        num_chunks = padded_seq_len // chunk_size

        def _project_chunk(chunk_hidden_states: Array) -> Array:
            """Project a single chunk of hidden states through the LM head with logit capping."""
            logits = checkpoint_name(self.apply_lm_head(chunk_hidden_states), "lm_head_output")
            logits = self.apply_logit_cap(logits)
            if scale is not None:
                logits = logits * scale
            if softcap:
                logits = apply_logit_softcapping(logits, softcap)
            return self._constrain_lm_logits(logits)

        _project_chunk = jax.checkpoint(_project_chunk, prevent_cse=False)
        first_chunk_hidden_states = lax.dynamic_slice_in_dim(hidden_states, 0, chunk_size, axis=1)
        first_chunk_logits = _project_chunk(first_chunk_hidden_states)
        # Seed the accumulator from the first projected chunk so tensor-parallel
        # vocab sharding can propagate onto the full logits buffer.
        logits = jnp.broadcast_to(
            jnp.zeros_like(first_chunk_logits[:, :1, :]),
            (batch_size, padded_seq_len, first_chunk_logits.shape[-1]),
        )
        logits = lax.dynamic_update_slice(logits, first_chunk_logits, (0, 0, 0))

        def _write_chunk(i: int, logits_buffer: Array) -> Array:
            """fori_loop body: project chunk ``i`` and scatter it into ``logits_buffer``."""
            start = i * chunk_size
            chunk_hidden_states = lax.dynamic_slice_in_dim(hidden_states, start, chunk_size, axis=1)
            chunk_logits = _project_chunk(chunk_hidden_states)
            return lax.dynamic_update_slice(logits_buffer, chunk_logits, (0, start, 0))

        if num_chunks > 1:
            logits = lax.fori_loop(1, num_chunks, _write_chunk, logits)
        if pad_len:
            logits = logits[:, :seq_len, :]
        return self._constrain_lm_logits(logits)

    def compute_router_aux_loss(self, outputs, attention_mask=None) -> Any:
        """Compute weighted MoE router load-balancing auxiliary loss if configured."""
        if self._router_aux_loss_feature is None:
            return None

        router_losses = getattr(outputs, "all_router_losses", None)
        if router_losses is not None:
            return self._router_aux_loss_feature.compute_loss(router_losses)

        # Most MoE backbones expose logits, not precomputed per-layer losses.
        router_logits = getattr(outputs, "router_logits", None)
        if router_logits is None:
            return None
        if not isinstance(router_logits, (tuple, list)):
            router_logits = (router_logits,)
        router_logits = tuple(logits for logits in router_logits if logits is not None)
        if not router_logits:
            return None

        loss = auxiliary_load_balancing_loss_func(
            gate_logits=router_logits,
            num_experts=router_logits[0].shape[-1],
            top_k=self._router_top_k(),
            attention_mask=attention_mask,
        )
        return loss * self._router_aux_loss_feature.coef

    def _router_top_k(self) -> int:
        """Experts routed per token, used by the router load-balancing loss.

        Plain text MoE configs carry ``num_experts_per_tok`` directly; only the multimodal wrappers nest it under
        ``get_text_config()``. Families whose config names the value differently (or whose router ignores it)
        override this.
        """
        get_text_config = getattr(self.config, "get_text_config", None)
        text_config = get_text_config() if callable(get_text_config) else self.config
        return getattr(text_config, "num_experts_per_tok", 1)

    def compute_indexer_aux_loss(self, outputs) -> Any:
        """Scale the backbone's sparse-attention indexer warm-up loss by ``indexer_aux_loss_coef``.

        Backbones with a trainable indexer report the unscaled per-layer sum of
        :func:`easydel.layers.indexer.indexer_distillation_loss` as ``outputs.indexer_aux_loss``. The coefficient is
        read from the model config (or its text config for multimodal wrappers).

        Args:
            outputs: Backbone outputs, possibly carrying ``indexer_aux_loss``.

        Returns:
            ``indexer_aux_loss_coef * outputs.indexer_aux_loss``, or ``None`` when the backbone reports no indexer
            loss or the coefficient is zero.
        """
        indexer_aux = getattr(outputs, "indexer_aux_loss", None)
        if indexer_aux is None:
            return None
        coef = getattr(self.config, "indexer_aux_loss_coef", None)
        if coef is None:
            get_text_config = getattr(self.config, "get_text_config", None)
            text_config = get_text_config() if callable(get_text_config) else None
            coef = getattr(text_config, "indexer_aux_loss_coef", None)
        coef = float(coef or 0.0)
        if coef == 0.0:
            return None
        return coef * indexer_aux

    def compute_aux_loss(self, outputs, attention_mask=None) -> Any:
        """Total auxiliary loss: router load balancing (:meth:`compute_router_aux_loss`) plus the indexer warm-up
        (:meth:`compute_indexer_aux_loss`).

        Args:
            outputs: Backbone outputs.
            attention_mask: Optional mask excluding padding from the router-logit loss.

        Returns:
            The summed auxiliary loss, or ``None`` when neither term is present.
        """
        router = self.compute_router_aux_loss(outputs, attention_mask=attention_mask)
        indexer = self.compute_indexer_aux_loss(outputs)
        if indexer is None:
            return router
        return indexer if router is None else router + indexer

    def pool_sequence(self, hidden_states, input_ids=None, attention_mask=None):
        """Pool ``hidden_states`` along the sequence axis using the configured strategy."""
        pooling = getattr(self, "_pooling_feature", None)
        if pooling is None:
            return hidden_states[:, -1]
        return pooling.pool(hidden_states, input_ids, attention_mask=attention_mask)

    @abstractmethod
    def forward(self, *args, **kwargs):
        """Forward pass through the task module (implemented by subclasses)."""
        raise NotImplementedError

    def get_encoder(self):
        """Return the encoder component, or raise NotImplementedError for decoder-only models."""
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self):
        """Return the decoder component from ``self.base_model``."""
        return self.base_model.get_decoder()

    @abstractmethod
    def get_task_head(self):
        """Return the task-specific output head module."""
        raise NotImplementedError

    def get_embedding(self):
        """Return the input embedding layer from ``self.base_model``."""
        return self.base_model.get_embedding()
