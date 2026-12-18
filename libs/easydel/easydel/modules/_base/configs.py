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

"""Shared schema-driven configuration bases for EasyDeL model families.

Provides composable configuration classes on top of :class:`EasyDeLBaseConfig`:

- :class:`SchemaConfig`: declarative ``_default_values`` schema with synthesized
  ``inspect.signature``, positional/keyword argument binding, automatic deep-copying
  of mutable defaults, and clean pre/post-initialization hooks.
- :class:`TextDecoderConfig`: shared defaults and helpers for decoder-only text models
  (GQA head resolution, ``head_dim`` fallback, ``layer_types`` derivation, sliding-only
  mask details, RoPE scaling validation, and M-RoPE normalization).
- :class:`MoEDecoderConfig`: extends :class:`TextDecoderConfig` with standard MoE fields,
  ``num_local_experts`` v5 compatibility, and :meth:`MoEDecoderConfig.is_moe_layer`.
- :class:`VisionEncoderConfig`: shared defaults and helpers for vision transformer towers.
- :class:`CompositeVLMConfig`: standardized ``text_config`` / ``vision_config`` hydration,
  :meth:`CompositeVLMConfig.get_text_config`, :meth:`CompositeVLMConfig.get_vision_config`,
  and :meth:`CompositeVLMConfig.from_text_vision_configs`.
"""

from __future__ import annotations

import collections.abc
import copy
import inspect
import typing as tp

from easydel.infra.base_config import _LOOP_CONFIG_KEYS, EasyDeLBaseConfig
from easydel.infra.utils import AttnMaskDetail, AttnMaskType

# Keys that must be forwarded to ``EasyDeLBaseConfig.__init__`` / ``PretrainedConfig.__init__``
# whenever present in a schema's ``_default_values`` so HF's base constructor honors them.
_DEFAULT_SUPER_INIT_KEYS: frozenset[str] = frozenset(
    {
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
        "sep_token_id",
        "decoder_start_token_id",
        "tie_word_embeddings",
        "is_decoder",
        "is_encoder_decoder",
        "add_cross_attention",
        "tie_encoder_decoder",
        "chunk_size_feed_forward",
        "pruned_heads",
        "use_return_dict",
        "output_attentions",
        "output_hidden_states",
        "bits",
        "gradient_checkpointing",
        "scan_layers",
        "use_scan_mlp",
        "scan_mlp_chunk_size",
        "fcm_min_ratio",
        "fcm_max_ratio",
        "use_sharding_constraint",
    }
    | _LOOP_CONFIG_KEYS
)

TEXT_DECODER_DEFAULTS: dict[str, tp.Any] = {
    "vocab_size": 32000,
    "hidden_size": 4096,
    "intermediate_size": 11008,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": None,
    "head_dim": None,
    "hidden_act": "silu",
    "max_position_embeddings": 2048,
    "initializer_range": 0.02,
    "rms_norm_eps": 1e-6,
    "use_cache": True,
    "tie_word_embeddings": False,
    "rope_theta": 10000.0,
    "rope_scaling": None,
    "attention_bias": False,
    "mlp_bias": False,
    "attention_dropout": 0.0,
    "sliding_window": None,
    "layer_types": None,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": None,
}

MOE_DECODER_DEFAULTS: dict[str, tp.Any] = {
    **TEXT_DECODER_DEFAULTS,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": None,
    "router_aux_loss_coef": 0.001,
    "output_router_logits": False,
    "norm_topk_prob": False,
    "decoder_sparse_step": 1,
    "mlp_only_layers": None,
}

VISION_ENCODER_DEFAULTS: dict[str, tp.Any] = {
    "hidden_size": 768,
    "intermediate_size": 3072,
    "num_hidden_layers": 12,
    "num_attention_heads": 12,
    "num_channels": 3,
    "image_size": 224,
    "patch_size": 16,
    "hidden_act": "gelu",
    "layer_norm_eps": 1e-6,
    "attention_dropout": 0.0,
    "initializer_range": 0.02,
}


def normalize_mrope_scaling(rope_scaling: dict[str, tp.Any] | None) -> dict[str, tp.Any] | None:
    """Normalize Qwen-style M-RoPE scaling dicts to a transformers-supported ``rope_type``."""
    if not isinstance(rope_scaling, dict):
        return rope_scaling
    normalized = dict(rope_scaling)
    rope_type = normalized.get("rope_type", normalized.get("type"))
    if rope_type in (None, "mrope"):
        from transformers import modeling_rope_utils

        validators = getattr(modeling_rope_utils, "ROPE_VALIDATION_FUNCTIONS", {}) or {}
        resolved = "mrope" if "mrope" in validators else "default"
        normalized["rope_type"] = resolved
        normalized["type"] = resolved
    else:
        normalized["rope_type"] = rope_type
        normalized.setdefault("type", rope_type)
    return normalized


def validate_rope_scaling_dict(
    rope_scaling: tp.Any,
    *,
    allowed_types: collections.abc.Sequence[str] = ("linear", "dynamic", "yarn", "llama3"),
    strict_gt: bool = False,
    require_float: bool = False,
    default_factor: float | None = 1.0,
    normalize_keys: bool = True,
) -> dict[str, tp.Any] | None:
    """Validate and optionally normalize a ``rope_scaling`` mapping.

    Returns ``None`` when scaling is absent or ``"default"``, otherwise returns the
    validated (and normalized when ``normalize_keys=True``) dictionary.
    """
    if rope_scaling is None:
        return None
    if not isinstance(rope_scaling, dict):
        raise ValueError(f"`rope_scaling` must be a dictionary with two fields, `type` and `factor`, got {rope_scaling}")

    rope_scaling_type = rope_scaling.get("type", rope_scaling.get("rope_type"))
    if rope_scaling_type in (None, "default"):
        return None

    allowed_list = list(allowed_types)
    if rope_scaling_type not in allowed_list:
        raise ValueError(f"`rope_scaling`'s type field must be one of {allowed_list}, got {rope_scaling_type}")

    rope_scaling_factor = rope_scaling.get("factor", default_factor)
    if strict_gt:
        valid_factor_type = (
            isinstance(rope_scaling_factor, float)
            if require_float
            else (not isinstance(rope_scaling_factor, bool) and isinstance(rope_scaling_factor, (int, float)))
        )
        if rope_scaling_factor is None or not valid_factor_type or rope_scaling_factor <= 1.0:
            raise ValueError(f"`rope_scaling`'s factor field must be a float > 1, got {rope_scaling_factor}")
        rope_scaling_factor = float(rope_scaling_factor)
    else:
        try:
            rope_scaling_factor = float(rope_scaling_factor)
        except Exception as err:  # pragma: no cover
            raise ValueError(f"`rope_scaling`'s factor field must be a float >= 1, got {rope_scaling_factor}") from err
        if rope_scaling_factor < 1.0:
            raise ValueError(f"`rope_scaling`'s factor field must be a float >= 1, got {rope_scaling_factor}")

    if normalize_keys:
        return {
            **rope_scaling,
            "type": rope_scaling_type,
            "rope_type": rope_scaling_type,
            "factor": rope_scaling_factor,
        }
    return rope_scaling


def _build_schema_signature(
    defaults: dict[str, tp.Any],
    *,
    keyword_only: bool = False,
) -> inspect.Signature:
    """Build an ``inspect.Signature`` matching ``defaults`` plus ``**kwargs``."""
    param_kind = inspect.Parameter.KEYWORD_ONLY if keyword_only else inspect.Parameter.POSITIONAL_OR_KEYWORD
    params = [inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    for name, default in defaults.items():
        params.append(inspect.Parameter(name, param_kind, default=default))
    params.append(inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD))
    return inspect.Signature(params)


class SchemaConfig(EasyDeLBaseConfig):
    """Declarative schema base for EasyDeL model configurations.

    Subclasses declare ``_default_values`` (typically via ``cls.schema(...)``) and
    optional hooks (:meth:`_prepare_init`, :meth:`_finalize_config`,
    :meth:`_post_super_init`). ``__init_subclass__`` synthesizes a class-local
    ``__init__`` with an exact ``__signature__`` whenever the subclass does not define
    its own ``__init__``.
    """

    _base_defaults: tp.ClassVar[dict[str, tp.Any]] = {}
    _default_values: tp.ClassVar[dict[str, tp.Any]] = {}
    _super_init_keys: tp.ClassVar[tuple[str, ...] | frozenset[str] | None] = None
    _direct_assign_keys: tp.ClassVar[frozenset[str]] = frozenset()
    _call_super_first: tp.ClassVar[bool] = False
    _keyword_only_init: tp.ClassVar[bool] = False
    _schema_param_names: tp.ClassVar[tuple[str, ...]] = ()
    _resolved_super_keys: tp.ClassVar[frozenset[str]] = frozenset()

    def __init__(self, *args: tp.Any, **kwargs: tp.Any) -> None:
        """Pass through to :class:`EasyDeLBaseConfig` when a subclass has no schema."""
        super().__init__(*args, **kwargs)

    def __init_subclass__(cls, **kwargs):
        defaults = cls.__dict__.get("_default_values")
        if defaults is not None:
            cls._schema_param_names = tuple(defaults.keys())
            explicit_super = cls.__dict__.get("_super_init_keys")
            if explicit_super is not None:
                cls._resolved_super_keys = frozenset(explicit_super)
            else:
                cls._resolved_super_keys = (frozenset(defaults.keys()) & _DEFAULT_SUPER_INIT_KEYS) - frozenset(
                    cls._direct_assign_keys
                )

            if "__init__" not in cls.__dict__:

                def __init__(self, *args: tp.Any, **init_kwargs: tp.Any) -> None:
                    SchemaConfig._schema_init(self, cls, *args, **init_kwargs)

                __init__.__name__ = "__init__"
                __init__.__qualname__ = f"{cls.__qualname__}.__init__"
                __init__.__doc__ = f"Initialize :class:`{cls.__name__}`."
                __init__.__signature__ = _build_schema_signature(  # type: ignore[attr-defined]
                    defaults,
                    keyword_only=cls._keyword_only_init,
                )
                cls.__init__ = __init__  # type: ignore[method-assign]
        elif "__init__" not in cls.__dict__:
            # Preserve inherited __init__ against transformers v5 dataclass wrapping.
            for base in cls.__mro__[1:]:
                if "__init__" in base.__dict__:
                    cls.__init__ = base.__dict__["__init__"]  # type: ignore[method-assign]
                    break
        super().__init_subclass__(**kwargs)

    @classmethod
    def schema(
        cls,
        *,
        _exclude: collections.abc.Iterable[str] = (),
        _only: collections.abc.Iterable[str] | None = None,
        _base: dict[str, tp.Any] | None = None,
        **overrides: tp.Any,
    ) -> dict[str, tp.Any]:
        """Construct a subclass ``_default_values`` mapping from this base's defaults."""
        base = dict(cls._base_defaults if _base is None else _base)
        if _only is not None:
            only_set = set(_only)
            base = {k: v for k, v in base.items() if k in only_set}
        for key in _exclude:
            base.pop(key, None)
        base.update(overrides)
        return base

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        """Hook invoked after binding constructor args and before setting attrs / ``super().__init__``."""

    def _finalize_config(self) -> None:
        """Hook invoked after assigning schema attributes (before ``super().__init__`` unless ``_call_super_first``)."""

    def _post_super_init(self) -> None:
        """Hook invoked after both schema attribute assignment and ``EasyDeLBaseConfig.__init__`` complete."""

    def _schema_init(self, owner_cls: type[SchemaConfig], *args: tp.Any, **kwargs: tp.Any) -> None:
        defaults = owner_cls._default_values
        names = owner_cls._schema_param_names
        if owner_cls._keyword_only_init:
            if args:
                raise TypeError(
                    f"{owner_cls.__name__}.__init__() takes 1 positional argument but {len(args) + 1} were given"
                )
        elif len(args) > len(names):
            raise TypeError(
                f"{owner_cls.__name__}.__init__() takes at most {len(names)} positional arguments ({len(args)} given)"
            )
        params: dict[str, tp.Any] = {}
        for name, val in zip(names, args, strict=False):
            if name in kwargs:
                raise TypeError(f"{owner_cls.__name__}.__init__() got multiple values for argument {name!r}")
            params[name] = val
        for name in names[len(args) :]:
            if name in kwargs:
                params[name] = kwargs.pop(name)
            else:
                default = defaults[name]
                params[name] = copy.deepcopy(default) if isinstance(default, (list, dict, set)) else default

        self._prepare_init(params, kwargs)

        super_keys = owner_cls._resolved_super_keys
        direct_keys = owner_cls._direct_assign_keys
        super_kwargs = dict(kwargs)
        assign_items: list[tuple[str, tp.Any]] = []
        for name, val in params.items():
            if name in super_keys:
                super_kwargs[name] = val
                if name in direct_keys:
                    assign_items.append((name, val))
            else:
                assign_items.append((name, val))

        if owner_cls._call_super_first:
            EasyDeLBaseConfig.__init__(self, **super_kwargs)
            for name, val in assign_items:
                setattr(self, name, val)
            self._finalize_config()
            self._post_super_init()
        else:
            for name, val in assign_items:
                setattr(self, name, val)
            self._finalize_config()
            EasyDeLBaseConfig.__init__(self, **super_kwargs)
            self._post_super_init()


class TextDecoderConfig(SchemaConfig):
    """Shared base configuration for decoder-only transformer language models."""

    _base_defaults: tp.ClassVar[dict[str, tp.Any]] = TEXT_DECODER_DEFAULTS
    _empty_mask_details_when_unset: tp.ClassVar[bool] = False

    def _resolve_num_key_value_heads(self) -> None:
        """Default ``num_key_value_heads`` to ``num_attention_heads`` when unset."""
        if getattr(self, "num_key_value_heads", None) is None:
            self.num_key_value_heads = self.num_attention_heads

    def _resolve_head_dim(self, *, falsy_fallback: bool = False) -> None:
        """Default ``head_dim`` to ``hidden_size // num_attention_heads`` when unset."""
        head_dim = getattr(self, "head_dim", None)
        if (not head_dim) if falsy_fallback else (head_dim is None):
            self.head_dim = self.hidden_size // self.num_attention_heads

    def _resolve_layer_types(
        self,
        *,
        pattern: tp.Literal[
            "full",
            "sliding",
            "alternating",
            "every_n",
            "window_prefix",
            "window_suffix",
            "hybrid_interval",
        ] = "full",
        sliding_pattern: int | None = None,
        max_window_layers: int | None = None,
        use_sliding_window: bool | None = None,
        full_attention_interval: int | None = None,
        linear_type: str = "linear_attention",
    ) -> None:
        """Populate ``self.layer_types`` when ``None`` according to ``pattern``."""
        if getattr(self, "layer_types", None) is not None:
            return
        n = int(self.num_hidden_layers)
        if pattern == "full":
            self.layer_types = ["full_attention"] * n
        elif pattern == "sliding":
            lt = "sliding_attention" if getattr(self, "sliding_window", None) is not None else "full_attention"
            self.layer_types = [lt] * n
        elif pattern == "alternating":
            self.layer_types = ["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(n)]
        elif pattern == "every_n":
            step = int(sliding_pattern or 1)
            self.layer_types = ["full_attention" if (i + 1) % step == 0 else "sliding_attention" for i in range(n)]
        elif pattern in ("window_prefix", "window_suffix"):
            use_sw = bool(
                getattr(self, "use_sliding_window", False) if use_sliding_window is None else use_sliding_window
            )
            sw_enabled = use_sw and getattr(self, "sliding_window", None) is not None
            raw_mwl = getattr(self, "max_window_layers", None) if max_window_layers is None else max_window_layers
            if sw_enabled and raw_mwl is not None:
                mwl = int(raw_mwl)
                if pattern == "window_prefix":
                    self.layer_types = ["sliding_attention" if i < mwl else "full_attention" for i in range(n)]
                else:
                    self.layer_types = ["sliding_attention" if i >= mwl else "full_attention" for i in range(n)]
            else:
                self.layer_types = ["full_attention"] * n
        elif pattern == "hybrid_interval":
            interval = int(
                getattr(self, "full_attention_interval", 1)
                if full_attention_interval is None
                else full_attention_interval
            )
            self.layer_types = [linear_type if (i + 1) % interval != 0 else "full_attention" for i in range(n)]
        else:
            raise ValueError(f"Unknown layer_types pattern: {pattern!r}")

    def _normalize_rope_scaling_type(self) -> None:
        """Ensure ``rope_scaling['rope_type']`` is populated when ``rope_scaling['type']`` is present."""
        rs = getattr(self, "rope_scaling", None)
        if isinstance(rs, dict) and "type" in rs:
            rs["rope_type"] = rs["type"]

    def _sliding_only_mask_details(self) -> dict[int, AttnMaskDetail]:
        """Return mask details containing only ``sliding_attention`` layers when sliding window is enabled."""
        mapping: dict[int, AttnMaskDetail] = {}
        if getattr(self, "sliding_window", None) is not None and getattr(self, "use_sliding_window", False):
            layer_types = getattr(self, "layer_types", None)
            if layer_types is not None:
                for layer_idx, layer_type in enumerate(layer_types):
                    if layer_type == "sliding_attention":
                        mapping[layer_idx] = AttnMaskDetail(mask_type=AttnMaskType.SLIDING, size=self.sliding_window)
        return self._apply_loop_mask_details(mapping) or {}

    def get_mask_details(self) -> dict[int, AttnMaskDetail] | None:
        """Return per-layer attention mask details, or ``{}`` when dict-only fallback is enabled."""
        details = super().get_mask_details()
        if details is None and type(self)._empty_mask_details_when_unset:
            return {}
        return details


class MoEDecoderConfig(TextDecoderConfig):
    """Shared base configuration for Mixture-of-Experts decoder language models."""

    _base_defaults: tp.ClassVar[dict[str, tp.Any]] = MOE_DECODER_DEFAULTS

    def _resolve_moe_fields(
        self,
        *,
        kwargs: dict[str, tp.Any] | None = None,
        expert_count_attr: str = "num_experts",
    ) -> None:
        """Normalize ``mlp_only_layers`` and accept HF v5 ``num_local_experts`` alias."""
        if hasattr(self, "mlp_only_layers") and self.mlp_only_layers is None:
            self.mlp_only_layers = []
        if kwargs is not None and "num_local_experts" in kwargs:
            setattr(self, expert_count_attr, kwargs.pop("num_local_experts"))

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Return whether ``layer_idx`` uses a sparse MoE block instead of a dense MLP."""
        num_layers = int(getattr(self, "num_hidden_layers", 0) or 0)
        if num_layers > 0 and layer_idx >= num_layers:
            layer_idx = self.resolved_loop_source_start_layer + (layer_idx - num_layers)
        mlp_only = getattr(self, "mlp_only_layers", None) or ()
        if layer_idx in mlp_only:
            return False
        num_experts = getattr(
            self, "num_experts", getattr(self, "n_routed_experts", getattr(self, "num_local_experts", 0))
        )
        if not num_experts:
            return False
        first_k_dense = int(getattr(self, "first_k_dense_replace", 0) or 0)
        if layer_idx < first_k_dense:
            return False
        moe_freq = getattr(self, "moe_layer_freq", None)
        if moe_freq is not None:
            return layer_idx % int(moe_freq) == 0
        sparse_step = int(getattr(self, "decoder_sparse_step", 1) or 1)
        return (layer_idx + 1) % sparse_step == 0


class VisionEncoderConfig(SchemaConfig):
    """Shared base configuration for vision transformer encoders."""

    _base_defaults: tp.ClassVar[dict[str, tp.Any]] = VISION_ENCODER_DEFAULTS


class CompositeVLMConfig(SchemaConfig):
    """Shared base for composite multimodal configurations with ``text_config`` / ``vision_config``."""

    _text_config_cls: tp.ClassVar[type[EasyDeLBaseConfig] | None] = None
    _vision_config_cls: tp.ClassVar[type[EasyDeLBaseConfig] | None] = None
    _default_subconfig_kwargs: tp.ClassVar[dict[str, dict[str, tp.Any]]] = {}
    _subconfig_default_model_types: tp.ClassVar[dict[str, str]] = {}
    _subconfig_fix_parent_kws: tp.ClassVar[bool] = True
    _subconfig_auto_resolve: tp.ClassVar[bool] = False
    _subconfig_forward_loop_to_text: tp.ClassVar[bool] = False
    _subconfig_loop_keys: tp.ClassVar[frozenset[str]] = frozenset({"text_config"})

    def __init_subclass__(cls, **kwargs):
        if "sub_configs" not in cls.__dict__ and (cls._text_config_cls or cls._vision_config_cls):
            sub: dict[str, type[EasyDeLBaseConfig]] = {}
            if cls._text_config_cls is not None:
                sub["text_config"] = cls._text_config_cls
            if cls._vision_config_cls is not None:
                sub["vision_config"] = cls._vision_config_cls
            cls.sub_configs = sub
        super().__init_subclass__(**kwargs)

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        sub_map = getattr(type(self), "sub_configs", None) or {}
        for sub_key in sub_map:
            if sub_key in params:
                params[sub_key] = self._hydrate_sub_config(sub_key, params[sub_key], kwargs)

    def _hydrate_sub_config(
        self,
        sub_key: str,
        value: tp.Any,
        parent_kwargs: dict[str, tp.Any],
        *,
        config_cls: type[EasyDeLBaseConfig] | None = None,
        default_kwargs: dict[str, tp.Any] | None = None,
        fix_parent_kws: bool | None = None,
        auto_resolve: bool | None = None,
        strip_loop_keys: bool | None = None,
        default_model_type: str | None = None,
    ) -> EasyDeLBaseConfig:
        """Normalize a sub-config argument (``None``, ``Mapping``, or config instance) to a config object."""
        if config_cls is None:
            sub_map = getattr(type(self), "sub_configs", None) or {}
            config_cls = sub_map.get(sub_key)
            if config_cls is None:
                if sub_key == "text_config":
                    config_cls = type(self)._text_config_cls
                elif sub_key == "vision_config":
                    config_cls = type(self)._vision_config_cls

        use_fix = type(self)._subconfig_fix_parent_kws if fix_parent_kws is None else fix_parent_kws
        use_auto = type(self)._subconfig_auto_resolve if auto_resolve is None else auto_resolve
        defaults = type(self)._default_subconfig_kwargs.get(sub_key, {}) if default_kwargs is None else default_kwargs
        if default_model_type is None:
            default_model_type = type(self)._subconfig_default_model_types.get(sub_key)
        if strip_loop_keys is None:
            strip_loop_keys = sub_key not in type(self)._subconfig_loop_keys

        fwd_parent = (
            {k: v for k, v in parent_kwargs.items() if k not in _LOOP_CONFIG_KEYS} if strip_loop_keys else parent_kwargs
        )

        if isinstance(value, collections.abc.Mapping):
            payload = dict(value)
            if use_fix and fwd_parent:
                payload = self._fix_parent_kws(payload, fwd_parent)
            if use_auto and ("model_type" in payload or default_model_type is not None):
                from easydel.infra.factory import registry

                mt = payload.get("model_type", default_model_type)
                if mt is not None:
                    payload.setdefault("model_type", mt)
                    return registry.get_config(mt)(**payload)
            if config_cls is None:
                raise ValueError(f"Cannot hydrate {sub_key!r}: no config class declared on {type(self).__name__}.")
            return config_cls(**payload)

        if value is None:
            payload = copy.deepcopy(defaults)
            if sub_key in type(self)._subconfig_loop_keys and type(self)._subconfig_forward_loop_to_text:
                for k, v in parent_kwargs.items():
                    if k in _LOOP_CONFIG_KEYS:
                        payload.setdefault(k, v)
            if use_auto and default_model_type is not None:
                from easydel.infra.factory import registry

                return registry.get_config(default_model_type)(**payload)
            if config_cls is None:
                raise ValueError(f"Cannot default-construct {sub_key!r} on {type(self).__name__}.")
            return config_cls(**payload)

        return value

    def get_text_config(self, decoder: bool = True):
        """Return the nested text decoder configuration (or ``self`` before hydration)."""
        del decoder
        text_cfg = getattr(self, "text_config", None)
        return self if text_cfg is None else text_cfg

    def get_vision_config(self):
        """Return the nested vision encoder configuration."""
        return getattr(self, "vision_config", None)

    @classmethod
    def from_text_vision_configs(
        cls,
        text_config: EasyDeLBaseConfig,
        vision_config: EasyDeLBaseConfig,
        **kwargs,
    ):
        """Instantiate this composite config from pre-built text and vision configs."""
        return cls(text_config=text_config.to_dict(), vision_config=vision_config.to_dict(), **kwargs)


__all__ = (
    "MOE_DECODER_DEFAULTS",
    "TEXT_DECODER_DEFAULTS",
    "VISION_ENCODER_DEFAULTS",
    "CompositeVLMConfig",
    "MoEDecoderConfig",
    "SchemaConfig",
    "TextDecoderConfig",
    "VisionEncoderConfig",
    "normalize_mrope_scaling",
    "validate_rope_scaling_dict",
)
