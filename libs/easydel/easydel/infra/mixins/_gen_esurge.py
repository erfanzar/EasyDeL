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

"""eSurge compatibility, engine caching, weight refresh, and serving helpers for :class:`EasyGenerationMixin`."""

from __future__ import annotations

import collections.abc
import hashlib
import inspect
import pprint
import typing as tp
import uuid

from eformer.loggings import get_logger

from ._gen_cache import (
    _detect_chunked_local_attention,
    _detect_mla_attention_mix,
    _detect_relative_bias_attention,
    _gen_attr,
    _normalize_attn_mechanism_value,
)

if tp.TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from easydel.inference.sampling_params import SamplingParams

logger = get_logger(__name__)

# (param_name, cached_engine_section_attr, attr_name, default, optional_caster)
_ESURGE_DEFAULT_SPECS: tuple[tuple[str, str | None, str, tp.Any, tp.Callable | None], ...] = (
    ("min_input_pad", "runtime_config", "min_input_pad", 16, None),
    ("max_num_seqs", "runtime_config", "max_num_seqs", 32, None),
    ("max_num_batched_tokens", "runtime_config", "max_num_batched_tokens", None, None),
    ("hbm_utilization", "cache_config", "hbm_utilization", 0.85, None),
    ("page_size", "cache_config", "page_size", 128, None),
    ("max_cache_tokens", "cache_config", "max_cache_tokens", None, None),
    ("enable_prefix_caching", "cache_config", "enable_prefix_caching", True, None),
    ("recurrent_prefix_snapshots", "cache_config", "recurrent_prefix_snapshots", 16, int),
    ("decode_prefix_snapshots", "cache_config", "decode_prefix_snapshots", False, bool),
    ("snapshot_aware_routing", "cache_config", "snapshot_aware_routing", False, bool),
    ("dp_admission_hold", "runtime_config", "dp_admission_hold", 64, int),
    ("data_parallelism_axis", None, "data_parallelism_axis", "dp", None),
    ("async_scheduling", "runner", "async_scheduling", True, None),
    ("overlap_execution", "runtime_config", "overlap_execution", True, None),
    ("runner_verbose", "runtime_config", "runner_verbose", False, None),
    ("decode_truncated_prompt", "context_config", "decode_truncated_prompt", True, None),
    ("destroy_pages_on_pause", "cache_config", "destroy_pages_on_pause", True, None),
    ("silent_mode", "parsing_config", "silent_mode", False, None),
)

_ESURGE_RUNTIME_CONFIG_KEYS: tuple[str, ...] = (
    "max_model_len",
    "async_scheduling",
    *(k for k, sec, *_ in _ESURGE_DEFAULT_SPECS if sec == "runtime_config" and k != "max_num_seqs"),
)
_ESURGE_CACHE_CONFIG_KEYS: tuple[str, ...] = (
    "data_parallelism_axis",
    *(k for k, sec, *_ in _ESURGE_DEFAULT_SPECS if sec == "cache_config"),
)

_ESURGE_BASE_CACHE_KEYS: tuple[str, ...] = (
    "tokenizer",
    "max_model_len",
    "max_num_seq_buckets",
    *(spec[0] for spec in _ESURGE_DEFAULT_SPECS),
)

_ESURGE_GENERATE_FORWARD_KEYS: tuple[str, ...] = (
    "tokenizer",
    "max_model_len",
    "min_input_pad",
    "max_num_seqs",
    "max_num_seq_buckets",
    "max_num_batched_tokens",
    "hbm_utilization",
    "page_size",
    "max_cache_tokens",
    "enable_prefix_caching",
    "recurrent_prefix_snapshots",
    "decode_prefix_snapshots",
    "snapshot_aware_routing",
    "dp_admission_hold",
    "data_parallelism_axis",
    "sharding_axis_dims",
    "sharding_dcn_axis_dims",
    "runner_verbose",
    "decode_truncated_prompt",
    "destroy_pages_on_pause",
    "silent_mode",
)


def _esurge_cache() -> dict[str, tp.Any]:
    return _gen_attr("_ESURGE_MAP_CACHE", {})


def _normalize_esurge_cache_value(value):
    """Recursively coerce cache-key values so equivalent processor instances hash alike."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, tuple):
        return tuple(_normalize_esurge_cache_value(v) for v in value)
    if isinstance(value, list):
        return [_normalize_esurge_cache_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _normalize_esurge_cache_value(v) for k, v in value.items()}

    normalized: dict[str, tp.Any] = {"type": f"{type(value).__module__}.{type(value).__qualname__}"}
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
        normalized["tokenizer"] = _normalize_esurge_cache_value(nested_tokenizer)
    return normalized


class _GenESurgeMixin:
    """eSurge attention retargeting, lifecycle, and engine-cache methods for :class:`EasyGenerationMixin`."""

    def resolve_esurge_attention(self, decoding_engine: str | None = None) -> tuple[bool, dict[str, tp.Any]]:
        """Validate an eSurge backend and resolve state-preserving graph updates."""
        return self._esurge_target_attention(decoding_engine)

    def _esurge_target_attention(self, decoding_engine: str | None = None) -> tuple[bool, dict[str, tp.Any]]:
        """Resolve automatic attention or validate and preserve an explicit backend."""
        from easydel.inference.esurge.engine.bootstrap import normalize_decoding_engine
        from easydel.operations import OperationRegistry
        from easydel.operations.requirements import CacheType

        explicit_engine = normalize_decoding_engine(decoding_engine)
        text_config = self.config.get_text_config()
        if explicit_engine is None:
            configured = getattr(text_config, "esurge_decoding_engine", None)
            if configured is None:
                configured = getattr(self.config, "esurge_decoding_engine", None)
            explicit_engine = normalize_decoding_engine(configured)

        attn_mechanism = _normalize_attn_mechanism_value(
            getattr(text_config, "attn_mechanism", getattr(self.config, "attn_mechanism", None))
        )
        if explicit_engine is None and attn_mechanism in {"ring", "ring_paged"}:
            explicit_engine = "ring"
        if getattr(self, "esurge_cache_family", None) == "compressed_window":
            if explicit_engine is not None:
                raise ValueError(f"decoding_engine={explicit_engine!r} does not support compressed-window model caches")
            return True, {}

        resolve_backend = _gen_attr("_resolve_backend_for_esurge", None)
        backend = resolve_backend(self.config) if resolve_backend is not None else "cpu"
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
            impl = OperationRegistry.get(target)
            if impl is None or not impl.get_requirements().cache.supported & CacheType.RAGGED_PAGES:
                raise ValueError(f"decoding_engine={explicit_engine!r} requires registered paged attention {target!r}")
            fields = ("attn_mechanism", "decode_attn_mechanism", "mla_attn_mechanism")
            compatible = getattr(self.config, "esurge_decoding_engine", None) == explicit_engine and all(
                _normalize_attn_mechanism_value(getattr(cfg, "attn_mechanism", None)) == target
                and all(
                    _normalize_attn_mechanism_value(getattr(cfg, field, None)) in {None, target} for field in fields[1:]
                )
                and getattr(cfg, "esurge_decoding_engine", None) in {None, explicit_engine}
                for cfg in (self.config, text_config)
            )
            return compatible, dict(
                recursive_update=True, esurge_decoding_engine=explicit_engine, **dict.fromkeys(fields, target)
            )

        is_chunked_local = _detect_chunked_local_attention(self, text_config)
        is_mla_model = has_mla_attention and int(getattr(text_config, "num_attention_heads", 0) or 0) > 0
        if is_relative_bias:
            target_attn = "relative_bias_ragged_page_attention"
            compatible = attn_mechanism == target_attn
        elif is_mla_model:
            allowed = {"multi_latent_ragged_page_attention_v1", "multi_latent_ragged_page_attention_v2"}
            if backend == "gpu":
                allowed |= {"unified_attention", "paged_flash_attention"}
            compatible = attn_mechanism in allowed
            target_attn = "multi_latent_ragged_page_attention_v2"
        elif is_chunked_local and backend == "gpu":
            target_attn = "ragged_page_attention_v3"
            compatible = attn_mechanism == target_attn
        elif backend == "gpu":
            compatible = attn_mechanism in (
                "ragged_page_attention_v2",
                "ragged_page_attention_v3",
                "unified_attention",
                "paged_flash_attention",
            )
            target_attn = "unified_attention"
        else:
            compatible = attn_mechanism in ("ragged_page_attention_v2", "ragged_page_attention_v3")
            target_attn = "ragged_page_attention_v3"

        update_kwargs: dict[str, tp.Any] = dict(attn_mechanism=target_attn, recursive_update=True)
        if is_relative_bias or (is_chunked_local and backend == "gpu"):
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
        """Return a graph for a validated backend without changing model state."""
        return self._esurge_graphdef_from_graphdef(self.graphdef, decoding_engine)

    def get_esurge_compatible_model(self, decoding_engine: str | None = None):
        """Return a validated serving model sharing the original parameters/state."""
        compatible, update_kwargs = self._esurge_target_attention(decoding_engine)
        if compatible:
            return self
        return self.merge_module(self.new_graphdef(**update_kwargs), self.graphstate, self.graphother)

    @property
    def esurge_graphdef(self):
        """Return a graph definition compatible with the eSurge inference engine."""
        return self._esurge_graphdef_from_graphdef(self.graphdef)

    @property
    def esurge_compatible_model(self):
        """Return a model instance compatible with the eSurge inference engine."""
        return _GenESurgeMixin.get_esurge_compatible_model(self)

    @staticmethod
    def _esurge_engine_has_model_state(engine) -> bool:
        try:
            return getattr(getattr(engine, "runner", None), "model", None) is not None
        except Exception:
            return False

    @staticmethod
    def _esurge_engine_graphdef(engine):
        try:
            return getattr(getattr(engine, "runner", None), "executor_manager", None).graphdef
        except Exception:
            return None

    @staticmethod
    def _graphdef_layout_fingerprint(graphdef) -> int | None:
        if graphdef is None:
            return None
        try:
            return hash(graphdef)
        except Exception:
            return None

    @staticmethod
    def _esurge_engine_source_graphdef_fingerprint(engine) -> int | None:
        try:
            return getattr(engine, "_easydel_source_graphdef_fingerprint", None)
        except Exception:
            return None

    @staticmethod
    def _esurge_engine_source_layout_signature(engine) -> str | None:
        try:
            return getattr(engine, "_easydel_source_layout_signature", None)
        except Exception:
            return None

    def _source_layout_signature_for_esurge_metadata(self) -> str | None:
        """Return a cheap layout digest used to detect structural drift across weight refreshes."""
        payload: dict[str, tp.Any] = {
            "model_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "delegates_esurge_graphdef": type(self).__dict__.get("esurge_graphdef") is not None,
        }
        try:
            if (trainable_selector := self.trainable_selector) is not None:
                payload["trainable_selector"] = repr(trainable_selector)
        except Exception:
            pass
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
                    config_dict = {k: v for k, v in vars(config).items() if not k.startswith("_") and not callable(v)}
                except Exception:
                    config_dict = None
        if config_dict is not None:
            payload["config"] = config_dict

        try:
            return hashlib.md5(pprint.pformat(payload, sort_dicts=True).encode("utf-8")).hexdigest()
        except Exception:
            return None

    _normalize_esurge_cache_value = staticmethod(_normalize_esurge_cache_value)

    @staticmethod
    def _sync_esurge_processor_references(engine, processor_or_tokenizer) -> None:
        """Keep cached engine processor/tokenizer refs aligned with the current caller."""
        if processor_or_tokenizer is None or isinstance(processor_or_tokenizer, str):
            return
        try:
            engine.processor = processor_or_tokenizer
        except Exception:
            pass
        try:
            nested = getattr(processor_or_tokenizer, "tokenizer", None)
        except Exception:
            nested = None
        try:
            engine.tokenizer = nested if nested is not None else processor_or_tokenizer
        except Exception:
            pass

    def _remember_esurge_engine_source_graphdef(self, engine, graphdef) -> None:
        """Stamp an engine with the source model's graphdef fingerprint and layout signature."""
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
        try:
            return self.graphdef
        except Exception:
            return None

    def _refresh_esurge_engine_weights(self, engine, *, restart_scheduler: bool = True) -> None:
        """Refresh cached engine weights while tolerating older adapter signatures."""
        update_model_weights = engine.update_model_weights
        update_kwargs: dict[str, tp.Any] = {}
        try:
            params = inspect.signature(update_model_weights).parameters
        except (TypeError, ValueError):
            params = {}

        accepts_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if accepts_var_kwargs or "restart_scheduler" in params:
            update_kwargs["restart_scheduler"] = restart_scheduler

        current_source_graphdef = None
        current_fp = None
        current_sig = self._source_layout_signature_for_esurge_metadata()

        def _check_layout_unchanged():
            nonlocal current_source_graphdef, current_fp
            current_source_graphdef = self._maybe_source_graphdef_for_esurge_metadata()
            current_fp = self._graphdef_layout_fingerprint(current_source_graphdef)
            cached_fp = self._esurge_engine_source_graphdef_fingerprint(engine)
            cached_sig = self._esurge_engine_source_layout_signature(engine)
            matched = (current_fp is not None and cached_fp == current_fp) or (
                current_sig is not None and cached_sig == current_sig
            )
            return matched, cached_fp, cached_sig

        bridge = getattr(engine, "_easydel_inference_sharding_bridge", None)
        if bridge is not None:
            matched, cached_fp, cached_sig = _check_layout_unchanged()
            if not matched and (cached_fp is not None or cached_sig is not None):
                from ._inference_sharding import InferenceShardingBridge

                bridge = InferenceShardingBridge(
                    self,
                    sharding_axis_dims=bridge.sharding_axis_dims,
                    sharding_dcn_axis_dims=bridge.sharding_dcn_axis_dims,
                    decoding_engine=bridge.decoding_engine,
                )
                engine._easydel_inference_sharding_bridge = bridge

            if accepts_var_kwargs or {"graphdef", "graphstate", "graphother"}.issubset(params):
                gdef, gstate, gother = bridge.transfer_components(self)
                update_kwargs.update(graphdef=gdef, graphstate=gstate, graphother=gother)
                update_model_weights(None, **update_kwargs)
            else:
                update_model_weights(bridge.build_inference_model(self), **update_kwargs)
            if current_fp is not None or current_sig is not None:
                self._remember_esurge_engine_source_graphdef(engine, current_source_graphdef)
            return

        if accepts_var_kwargs or "graphdef" in params:
            matched, _, _ = _check_layout_unchanged()
            graphdef = self._esurge_engine_graphdef(engine)
            if graphdef is not None and matched:
                update_kwargs["graphdef"] = graphdef

        update_model_weights(self, **update_kwargs)
        if current_fp is not None or current_sig is not None:
            self._remember_esurge_engine_source_graphdef(engine, current_source_graphdef)

    def _esurge_cache_scope(self) -> str:
        """Return a stable per-lineage cache scope key for this model instance."""
        try:
            return self._esurge_cache_scope_key
        except AttributeError:
            scope = f"esurge-{uuid.uuid4().hex}"
            object.__setattr__(self, "_esurge_cache_scope_key", scope)
            return scope

    def _apply_scoped_esurge_action(
        self,
        engine_id: str | None,
        action: tp.Callable[[tp.Any], None],
        *,
        past_verb: str,
        present_verb: str,
    ) -> None:
        cache = _esurge_cache()
        if engine_id is not None:
            if engine_id not in cache:
                logger.warning(f"Engine not found: {engine_id}")
                return
            eng = cache[engine_id]
            action(eng)
            if not getattr(eng, "silent_mode", False):
                logger.info(f"{past_verb} eSurge engine: {engine_id}")
            return

        prefix = f"{self._esurge_cache_scope()}-"
        count = 0
        should_log = False
        for cache_key, engine in cache.items():
            if cache_key.startswith(prefix):
                action(engine)
                count += 1
                should_log = should_log or not getattr(engine, "silent_mode", False)
        if count > 0:
            if should_log:
                logger.info(f"{past_verb} {count} eSurge engine(s) for this model")
        else:
            logger.info(f"No eSurge engines found to {present_verb} for this model")

    def pause_esurge(
        self,
        engine_id: str | None = None,
        *,
        release_model_state: bool = False,
        clear_compiled_cache: bool = False,
    ) -> None:
        """Pause cached eSurge engine(s) for this model."""

        def _pause(eng):
            eng.pause()
            if release_model_state and hasattr(eng, "release_model_state"):
                eng.release_model_state(clear_compiled_cache=clear_compiled_cache)

        self._apply_scoped_esurge_action(engine_id, _pause, past_verb="Paused", present_verb="pause")

    def resume_esurge(self, engine_id: str | None = None) -> None:
        """Resume paused eSurge engine(s) for this model."""

        def _resume(eng):
            if not self._esurge_engine_has_model_state(eng):
                self._refresh_esurge_engine_weights(eng, restart_scheduler=False)
            eng.resume()

        self._apply_scoped_esurge_action(engine_id, _resume, past_verb="Resumed", present_verb="resume")

    def list_esurge_engines(self) -> list[dict]:
        """List metadata dictionaries for all cached eSurge engines belonging to this model."""
        prefix = f"{self._esurge_cache_scope()}-"
        return [
            {
                "cache_key": cache_key,
                "paused": getattr(engine, "_paused", False),
                "running_requests": getattr(engine, "num_running_requests", 0),
                "pending_requests": getattr(engine, "num_pending_requests", 0),
                "max_num_seqs": getattr(engine, "max_num_seqs", None),
            }
            for cache_key, engine in _esurge_cache().items()
            if cache_key.startswith(prefix)
        ]

    def get_relevant_esurge(
        self,
        tokenizer: str | PreTrainedTokenizerBase | None = None,
        max_num_seqs: int | None = None,
    ):
        """Retrieve a matching cached eSurge engine for this model, or ``None``."""
        prefix = f"{self._esurge_cache_scope()}-"
        matching = [eng for key, eng in _esurge_cache().items() if key.startswith(prefix)]
        if not matching:
            return None
        if tokenizer is not None and max_num_seqs is not None:
            for engine in matching:
                if hasattr(engine, "tokenizer") and getattr(engine, "max_num_seqs", None) == max_num_seqs:
                    return engine
        return matching[-1]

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
        """Retrieve a cached eSurge engine or create and cache a new one."""
        vals = {k: v for k, v in locals().items() if k != "self"}

        if all(v is None for v in vals.values()):
            cached = self.get_relevant_esurge()
            if cached is not None:
                if not self._esurge_engine_has_model_state(cached):
                    self._refresh_esurge_engine_weights(cached, restart_scheduler=False)
                if getattr(cached, "_paused", False):
                    if not getattr(cached, "silent_mode", False):
                        logger.info("Auto-resuming paused eSurge engine")
                    cached.resume()
                return cached

        if vals["max_model_len"] is None:
            vals["max_model_len"] = self.config.granted_freq_max_position_embedding

        any_none = any(v is None for k, v in vals.items() if k != "max_model_len")
        cached_engine = (
            self.get_relevant_esurge(tokenizer=vals["tokenizer"], max_num_seqs=vals["max_num_seqs"])
            if any_none
            else None
        )

        if vals["tokenizer"] is None:
            if cached_engine is None:
                raise ValueError(
                    "tokenizer is required when no cached eSurge engine exists. "
                    "Either provide a tokenizer or create an engine first by calling get_esurge with a tokenizer."
                )
            vals["tokenizer"] = cached_engine.tokenizer

        max_num_seqs_was_none = vals["max_num_seqs"] is None
        sections = {
            name: getattr(cached_engine, name, None)
            for name in ("runtime_config", "cache_config", "context_config", "parsing_config", "runner")
        }
        for key, section_name, attr_name, default, caster in _ESURGE_DEFAULT_SPECS:
            raw = vals[key]
            if raw is None:
                source = cached_engine if section_name is None else sections[section_name]
                raw = getattr(source, attr_name, default) if source is not None else default
            vals[key] = caster(raw) if caster is not None else raw

        if (
            vals["max_num_seq_buckets"] is None
            and max_num_seqs_was_none
            and cached_engine
            and hasattr(cached_engine, "runner")
        ):
            cached_buckets = getattr(cached_engine.runner, "max_num_seq_buckets", None)
            if cached_buckets is not None:
                vals["max_num_seq_buckets"] = [int(v) for v in cached_buckets]

        cached_bridge = getattr(cached_engine, "_easydel_inference_sharding_bridge", None)
        if cached_bridge is not None:
            if vals["sharding_axis_dims"] is None:
                vals["sharding_axis_dims"] = cached_bridge.sharding_axis_dims
            if vals["sharding_dcn_axis_dims"] is None:
                vals["sharding_dcn_axis_dims"] = cached_bridge.sharding_dcn_axis_dims

        if vals["distributed"] is None and cached_engine is not None:
            cached_dist = getattr(cached_engine, "distributed_config", None)
            if (
                cached_dist is not None
                and str(getattr(cached_dist, "coordination", "replicated") or "replicated") != "replicated"
            ):
                vals["distributed"] = dict(cached_dist)

        norm_axis_dims = None
        norm_dcn_dims = None
        use_bridge = False
        if vals["sharding_axis_dims"] is not None or vals["sharding_dcn_axis_dims"] is not None:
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
            norm_axis_dims = normalize_sharding_axis_dims(
                vals["sharding_axis_dims"], axis_names=axis_names_tuple, field_name="sharding_axis_dims"
            )
            norm_dcn_dims = normalize_sharding_axis_dims(
                vals["sharding_dcn_axis_dims"], axis_names=axis_names_tuple, field_name="sharding_dcn_axis_dims"
            )
            use_bridge = not sharding_dims_match(self, norm_axis_dims, norm_dcn_dims)

        extra_dict = {key: vals[key] for key in _ESURGE_BASE_CACHE_KEYS}
        if use_bridge:
            extra_dict["sharding_axis_dims"] = norm_axis_dims
            if norm_dcn_dims is not None:
                extra_dict["sharding_dcn_axis_dims"] = norm_dcn_dims
        if vals["distributed"] is not None:
            dist_val = vals["distributed"]
            extra_dict["distributed"] = dict(dist_val) if isinstance(dist_val, tp.Mapping) else dist_val

        extra_str = pprint.pformat(self._normalize_esurge_cache_value(extra_dict), sort_dicts=True)
        extra_hash = int.from_bytes(hashlib.md5(extra_str.encode("utf-8")).digest(), byteorder="big", signed=True)
        esurge_hash = f"{self._esurge_cache_scope()}-{extra_hash}"

        cache = _esurge_cache()
        created_new = esurge_hash not in cache
        if not created_new:
            esurge = cache[esurge_hash]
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
            resolved_seqs = extra_dict["max_num_seqs"]
            resolved_buckets = extra_dict["max_num_seq_buckets"]
            if use_bridge:
                bridge = InferenceShardingBridge(
                    self, sharding_axis_dims=norm_axis_dims, sharding_dcn_axis_dims=norm_dcn_dims
                )
                engine_model = bridge.build_inference_model(self)
                dp_axis = vals["data_parallelism_axis"]
                infer_dp = int(getattr(bridge.infer_mesh, "shape", {}).get(str(dp_axis), 1) or 1)
                if infer_dp > 1:
                    if int(resolved_seqs) % infer_dp != 0:
                        aligned = ((int(resolved_seqs) + infer_dp - 1) // infer_dp) * infer_dp
                        logger.warning(
                            "Aligning eSurge `max_num_seqs` from %d to %d so it divides inference %s=%d.",
                            int(resolved_seqs),
                            aligned,
                            dp_axis,
                            infer_dp,
                        )
                        resolved_seqs = aligned
                    if resolved_buckets is not None:
                        aligned_buckets = sorted(
                            {((int(b) + infer_dp - 1) // infer_dp) * infer_dp for b in resolved_buckets if int(b) > 0}
                        )
                        if resolved_seqs not in aligned_buckets:
                            aligned_buckets = sorted({*aligned_buckets, int(resolved_seqs)})
                        resolved_buckets = aligned_buckets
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
                    **{k: extra_dict[k] for k in _ESURGE_RUNTIME_CONFIG_KEYS},
                    max_num_seqs=resolved_seqs,
                    max_num_seq_buckets=resolved_buckets,
                    freeze_startup_heap=False,
                ),
                cache=eSurgeCacheRuntimeConfig.from_dict(**{k: extra_dict[k] for k in _ESURGE_CACHE_CONFIG_KEYS}),
                context=eSurgeContextConfig.from_dict(decode_truncated_prompt=extra_dict["decode_truncated_prompt"]),
                parsing=eSurgeParsingConfig.from_dict(silent_mode=extra_dict["silent_mode"]),
                distributed=distributed_cfg,
            )
            if bridge is not None:
                esurge._easydel_inference_sharding_bridge = bridge
            cache[esurge_hash] = esurge
            self._remember_esurge_engine_source_graphdef(esurge, self._maybe_source_graphdef_for_esurge_metadata())

        self._sync_esurge_processor_references(esurge, vals["tokenizer"])
        if not created_new and esurge.num_running_requests == 0 and esurge.num_pending_requests == 0:
            self._refresh_esurge_engine_weights(esurge)
        if getattr(esurge, "_paused", False):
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
        """Dispatch prompts to ``engine.chat``, ``engine.stream``, or ``engine.generate``."""
        if isinstance(prompts, list) and len(prompts) > 0 and isinstance(prompts[0], dict):
            return engine.chat(
                messages=prompts,
                tools=tools,
                sampling_params=sampling_params,
                request_id=request_id,
                stream=stream,
                chat_template=chat_template,
            )
        if stream:
            return engine.stream(prompts=prompts, sampling_params=sampling_params, request_id=request_id)
        return engine.generate(
            prompts=prompts, sampling_params=sampling_params, request_id=request_id, use_tqdm=use_tqdm
        )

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
        """High-level interface for chat or completion generation using a cached eSurge engine."""
        local_vars = locals()
        esurge = self.get_esurge(**{key: local_vars[key] for key in _ESURGE_GENERATE_FORWARD_KEYS})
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
