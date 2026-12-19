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

"""Shared declarative decoder backbone for EasyDeL causal transformer families.

Unifies the standard decoder trunk boilerplate shared across dense and hybrid
decoder-only models: token embedding (plus optional dropout/position embeddings),
pipeline-stage assignment, gradient-checkpointing remat wrapping, optional
stacked scan layers, looped-transformer execution, ``MaskInfo.dynamic_init``,
``ModuleList.scan``, final normalization, and the ``get_encoder``/``get_decoder``/
``get_lm_head``/``get_embedding`` interface.

Subclasses configure exact ``spx.Module`` attribute names (``_embed_attr``,
``_layers_attr``, ``_norm_attr``, ``_embed_dropout_attr``) and override focused
hooks (``_build_embedding``, ``_build_layer``, ``_build_norm``,
``_postprocess_embeddings``, ``_make_layer_kwargs``, etc.) so every model family
preserves 100% identical checkpoint parameter paths and forward semantics.
"""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types, nn

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerMetadata,
)
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.modeling_outputs import BaseModelOutput, MoeModelOutput
from easydel.infra.utils import auto_remat
from easydel.layers import Embed, resolve_tied_embedding_sharding_layout
from easydel.layers.norms import LayerNorm, RMSNorm


class BaseDecoderModel(EasyDeLBaseModule):
    """Declarative base class for standard transformer decoder backbones."""

    _layer_class: type[spx.Module] | None = None
    _norm_class: type[spx.Module] | None = None

    _embed_attr: str = "embed_tokens"
    _layers_attr: str = "layers"
    _norm_attr: str | None = "norm"
    _embed_dropout_attr: str | None = None
    _embed_dropout_rate_attr: str | None = None

    _embed_dim_attr: str = "hidden_size"
    _num_layers_attr: str = "num_hidden_layers"
    _max_position_embeddings_attr: str = "max_position_embeddings"
    _norm_eps_attr: str = "rms_norm_eps"
    _initializer_range_attr: str = "initializer_range"

    _use_tied_embedding_sharding_layout: bool = False
    _use_auto_remat: bool = True
    _layer_takes_layer_idx: bool = True
    _stack_layers_when_scanned: bool = False
    _checkpoint_embeddings: bool = True
    _checkpoint_model_output: bool = True
    _apply_input_sharding: bool = True
    _apply_post_layer_sharding: bool = False
    _apply_final_sharding_before_norm: bool = False
    _init_loop_modules_enabled: bool = True
    _supports_hybrid_loop_kv: bool = True
    _use_frequencies: bool = True
    _has_default_frequencies: bool = False
    _output_router_logits_supported: bool = False
    _validate_sequence_length: bool = True

    _default_dtype: jnp.dtype = jnp.bfloat16
    _default_param_dtype: jnp.dtype = jnp.bfloat16
    _default_precision: jax.lax.PrecisionLike = None

    def __init__(
        self,
        config: tp.Any,
        dtype: jnp.dtype | None = None,
        param_dtype: jnp.dtype | None = None,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize embeddings, rematted decoder layers, loop modules, and final norm."""
        if dtype is None:
            dtype = self._default_dtype
        if param_dtype is None:
            param_dtype = self._default_param_dtype
        if precision is None and self._default_precision is not None:
            precision = self._default_precision

        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        self.hidden_size = getattr(config, self._embed_dim_attr)
        total_layers = int(getattr(config, self._num_layers_attr))

        with self.assign_layer_stage(0, total_layers=total_layers):
            setattr(self, self._embed_attr, self._build_embedding(config, dtype, param_dtype, rngs))
            self._build_extra_embeddings(config, dtype, param_dtype, precision, rngs)

        if self._embed_dropout_attr is not None:
            drop = self._build_embed_dropout(config, rngs)
            if drop is not None:
                setattr(self, self._embed_dropout_attr, drop)

        layer_cls = self._build_layer_class(config)
        remat_layer_block = (
            auto_remat(
                layer_cls,
                policy=config.gradient_checkpointing,
                save_names=config.gradient_checkpointing_targets,
                exclude_names=config.gradient_checkpointing_targets,
            )
            if self._use_auto_remat
            else layer_cls
        )
        layers = nn.ModuleList([])
        for layer_idx in range(total_layers):
            with self.assign_layer_stage(layer_idx, total_layers=total_layers):
                layers.append(
                    self._build_layer(
                        remat_layer_block,
                        config,
                        layer_idx,
                        dtype,
                        param_dtype,
                        precision,
                        rngs,
                    )
                )
        if (
            self._stack_layers_when_scanned
            and getattr(config, "scan_layers", False)
            and self._pipeline_stage_count() == 1
            and not getattr(config, "is_looped", False)
        ):
            layers = layers.stack()
        setattr(self, self._layers_attr, layers)

        if self._init_loop_modules_enabled:
            self._init_loop_modules(rngs=rngs)

        if self._norm_attr is not None:
            final_layer_idx = max(0, total_layers - 1)
            with self.assign_layer_stage(final_layer_idx, total_layers=total_layers):
                norm = self._build_norm(config, dtype, param_dtype, rngs)
            setattr(self, self._norm_attr, norm)

        self._post_init(config, dtype, param_dtype, precision, rngs)

    def _post_init(
        self,
        config: tp.Any,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> None:
        """Optional hook invoked at the end of ``__init__``."""

    def _build_embedding(
        self,
        config: tp.Any,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        rngs: spx.Rngs,
    ) -> spx.Module:
        """Construct the token embedding table."""
        init_std = getattr(config, self._initializer_range_attr, 0.02)
        kwargs: dict[str, tp.Any] = {
            "embedding_init": jax.nn.initializers.normal(stddev=init_std),
            "dtype": dtype,
            "param_dtype": param_dtype,
            "rngs": rngs,
        }
        if self._use_tied_embedding_sharding_layout:
            kwargs["sharding_layout"] = resolve_tied_embedding_sharding_layout(config)
        return Embed(config.vocab_size, getattr(config, self._embed_dim_attr), **kwargs)

    def _build_extra_embeddings(
        self,
        config: tp.Any,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> None:
        """Optional hook for extra stage-0 modules (e.g. learned position embeddings)."""

    def _build_embed_dropout(self, config: tp.Any, rngs: spx.Rngs) -> spx.Module | None:
        """Construct the embedding dropout layer."""
        rate = float(getattr(config, self._embed_dropout_rate_attr, 0.0)) if self._embed_dropout_rate_attr else 0.0
        return nn.Dropout(rate=rate, rngs=rngs)

    def _build_layer_class(self, config: tp.Any) -> type[spx.Module]:
        """Return the decoder layer class to wrap with ``auto_remat``."""
        del config
        assert self._layer_class is not None, (
            f"{type(self).__name__} must set _layer_class or override _build_layer_class"
        )
        return self._layer_class

    def _build_layer(
        self,
        layer_block: tp.Callable[..., spx.Module],
        config: tp.Any,
        layer_idx: int,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> spx.Module:
        """Instantiate a single (remat-wrapped) decoder layer."""
        kwargs: dict[str, tp.Any] = {
            "config": config,
            "dtype": dtype,
            "param_dtype": param_dtype,
            "precision": precision,
            "rngs": rngs,
        }
        if self._layer_takes_layer_idx:
            kwargs["layer_idx"] = layer_idx
        return layer_block(**kwargs)

    def _norm_kwargs(self, config: tp.Any) -> dict[str, tp.Any]:
        """Return extra keyword arguments for final norm construction."""
        del config
        return {}

    def _build_norm(
        self,
        config: tp.Any,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        rngs: spx.Rngs,
    ) -> spx.Module | None:
        """Construct the final normalization layer."""
        norm_cls = self._norm_class or RMSNorm
        dim = getattr(config, self._embed_dim_attr)
        eps = getattr(config, self._norm_eps_attr, 1e-5)
        extra = self._norm_kwargs(config)
        if norm_cls is RMSNorm:
            return RMSNorm(dim=dim, eps=eps, dtype=dtype, param_dtype=param_dtype, **extra)
        if norm_cls is LayerNorm:
            return LayerNorm(dim, epsilon=eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs, **extra)
        return norm_cls(config, dtype=dtype, param_dtype=param_dtype, **extra)

    def _embed_tokens(self, input_ids: Int[Array, "batch seq_len"]) -> Array:
        """Embed ``input_ids`` through the configured embedding table."""
        embeds = getattr(self, self._embed_attr)(input_ids.astype("i4"))
        return checkpoint_name(embeds, "embeddings") if self._checkpoint_embeddings else embeds

    def _postprocess_embeddings(
        self,
        hidden_states: Array,
        *,
        input_ids: Array | None,
        inputs_embeds_provided: bool,
        position_ids: Array,
        mask_info: MaskInfo,
    ) -> Array:
        """Apply optional embedding scaling, positional additions, and dropout."""
        del input_ids, inputs_embeds_provided, position_ids, mask_info
        if self._embed_dropout_attr is not None:
            drop = getattr(self, self._embed_dropout_attr, None)
            if drop is not None:
                hidden_states = drop(hidden_states)
        return hidden_states

    def _resolve_frequencies(self) -> tp.Any:
        """Materialize RoPE frequencies outside the layer scan (prevents tracer leaks)."""
        if not self._use_frequencies:
            return None
        return self.frequencies

    def _resolve_default_frequencies(self) -> tp.Any:
        """Materialize optional secondary RoPE frequencies (e.g. local sliding layers)."""
        if not self._has_default_frequencies:
            return None
        return self.default_frequencies

    def _make_extra_layer_kwargs(
        self,
        *,
        hidden_states: Array,
        attention_mask: Bool[Array, "batch seq_len"] | None,
        mask_info: MaskInfo,
        position_ids: Array,
        mode: tp.Any,
        past_key_values: tp.Any,
        views: tp.Any,
        has_cache_views: bool,
        output_attentions: bool,
        output_router_logits: bool,
        frequencies: tp.Any,
        default_frequencies: tp.Any,
    ) -> dict[str, tp.Any]:
        """Return additional static keyword arguments forwarded to every decoder layer."""
        del hidden_states, attention_mask, mask_info, position_ids, mode, past_key_values, views, has_cache_views
        del output_attentions, frequencies
        extra: dict[str, tp.Any] = {}
        if default_frequencies is not None:
            extra["default_frequencies"] = default_frequencies
        if self._output_router_logits_supported:
            extra["output_router_logits"] = output_router_logits
        return extra

    def _get_supports_hybrid_loop_kv(self) -> bool:
        """Return whether looped execution supports ``hybrid_sliding_window`` KV sharing."""
        return self._supports_hybrid_loop_kv

    def _select_layer_call_kwargs(self, block: spx.Module, layer_kwargs: dict[str, tp.Any]) -> dict[str, tp.Any]:
        """Optional per-block adjustment to ``layer_kwargs`` (e.g. per-layer masks)."""
        del block
        return layer_kwargs

    def _can_scan_looped(self, *, trace: bool, needs_trace_cache: bool) -> bool:
        """Return whether looped execution may use the scanned loop path."""
        return not trace and not needs_trace_cache

    def _postprocess_final_hidden_states(self, hidden_states: Array) -> Array:
        """Optional post-norm transform (e.g. OPT ``project_out``)."""
        return hidden_states

    def _run_decoder(
        self,
        *,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        extra_embedding: Array | None = None,
        trace: bool = False,
        extra_layer_kwargs: dict[str, tp.Any] | None = None,
        force_trace_layers: bool = False,
    ) -> BaseModelOutput | MoeModelOutput:
        """Shared decoder backbone execution supporting scan, loop, MPMD, and MoE outputs."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You must specify exactly one of input_ids or inputs_embeds; cannot specify both or neither."
            )

        inputs_embeds_provided = inputs_embeds is not None
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self._embed_tokens(input_ids)
        if extra_embedding is not None:
            inputs_embeds = inputs_embeds + extra_embedding

        sequence_length = inputs_embeds.shape[1]

        if self._validate_sequence_length:
            max_pos = getattr(self.config, self._max_position_embeddings_attr, None)
            if max_pos is not None:
                assert sequence_length <= max_pos, (
                    f"Maximum Position Embedding Reached ! (Excepted <= {max_pos} got {sequence_length})"
                )

        if output_attentions is None:
            output_attentions = bool(getattr(self.config, "output_attentions", False))
        if output_hidden_states is None:
            output_hidden_states = bool(getattr(self.config, "output_hidden_states", False))
        if self._output_router_logits_supported:
            if output_router_logits is None:
                output_router_logits = bool(getattr(self.config, "output_router_logits", False))
        else:
            output_router_logits = False

        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
        )
        if position_ids is None:
            position_ids = mask_info.q_position_ids

        hidden_states = self._postprocess_embeddings(
            inputs_embeds,
            input_ids=input_ids,
            inputs_embeds_provided=inputs_embeds_provided,
            position_ids=position_ids,
            mask_info=mask_info,
        )

        if mode is None:
            mode = (
                common_types.MODE_DECODE
                if sequence_length == 1 and past_key_values is not None
                else common_types.MODE_TRAIN
            )

        layers_attr = getattr(self, "_layers_attr", "layers")
        layers = getattr(self, layers_attr)

        if past_key_values is None:
            num_cache_layers = getattr(self.config, "num_cache_layers", None)
            if num_cache_layers is None:
                num_cache_layers = len(layers)
            cache_type = RaggedPagesCache if isinstance(cache_metadata, RaggedPagesMetadata) else TransformerCache
            past_key_values = cache_type.init_empty(num_cache_layers)

        if self._apply_input_sharding:
            hidden_states = apply_logical_sharding(
                hidden_states,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )

        all_attentions = () if output_attentions else None
        all_hidden_states = () if output_hidden_states else None
        all_router_logits = () if (self._output_router_logits_supported and output_router_logits) else None

        views = past_key_values.views if past_key_values is not None else None
        has_cache_views = views is not None and any(v is not None for v in views)
        needs_trace_cache = mode == common_types.MODE_DECODE or has_cache_views
        is_looped = bool(getattr(self.config, "is_looped", False))

        trace_layers = self._layer_scan_trace(
            trace,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            cache_views=views,
            extra=(force_trace_layers or bool(output_router_logits) or needs_trace_cache or is_looped),
        )
        cache_views = views if trace_layers else None

        # Materialize cached properties outside lax.scan to avoid tracer leaks.
        frequencies = self._resolve_frequencies()
        default_frequencies = self._resolve_default_frequencies()

        layer_kwargs: dict[str, tp.Any] = {
            "mask_info": mask_info,
            "position_ids": position_ids,
            "mode": mode,
            "cache_metadata": cache_metadata,
            "output_attentions": output_attentions,
            "frequencies": frequencies,
        }
        hook_extra = self._make_extra_layer_kwargs(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            views=views,
            has_cache_views=has_cache_views,
            output_attentions=output_attentions,
            output_router_logits=bool(output_router_logits),
            frequencies=frequencies,
            default_frequencies=default_frequencies,
        )
        if hook_extra:
            layer_kwargs.update(hook_extra)
        if extra_layer_kwargs:
            layer_kwargs.update(extra_layer_kwargs)

        if is_looped:
            supports_hybrid = self._get_supports_hybrid_loop_kv()

            def _loop_step(block, h, cache_view, shared_global_kv=None, return_shared_kv=False):
                if not supports_hybrid and (shared_global_kv is not None or return_shared_kv):
                    raise NotImplementedError(
                        f"{type(self).__name__} does not support loop_kv_cache_mode='hybrid_sliding_window'; "
                        "use loop_kv_cache_mode='separate'."
                    )
                call_kwargs = self._select_layer_call_kwargs(block, layer_kwargs)
                if supports_hybrid:
                    return block(
                        hidden_states=h,
                        cache_view=cache_view,
                        shared_global_kv=shared_global_kv,
                        return_shared_kv=return_shared_kv,
                        **call_kwargs,
                    )
                return block(hidden_states=h, cache_view=cache_view, **call_kwargs)

            loop_kwargs: dict[str, tp.Any] = {
                "layers": layers,
                "hidden_states": hidden_states,
                "step_fn": _loop_step,
                "mask_info": mask_info,
                "cache_views": cache_views,
                "past_key_values": past_key_values,
                "trace_layers": trace_layers,
                "can_scan": self._can_scan_looped(trace=trace, needs_trace_cache=needs_trace_cache),
                "scan_scope": "text",
                "output_hidden_states": bool(output_hidden_states),
                "output_attentions": bool(output_attentions),
            }
            if self._output_router_logits_supported:
                loop_kwargs["output_router_logits"] = bool(output_router_logits)

            hidden_states, all_hidden_states, all_attentions, all_router_logits = self._run_looped_layers(**loop_kwargs)
        else:
            collect_router = self._output_router_logits_supported and bool(output_router_logits)
            apply_post_sharding = self._apply_post_layer_sharding

            def _run_layer(block, carry):
                """Run one decoder layer inside ``ModuleList.scan`` and update the carry."""
                hs, cv, ah, aa, ar, idx = carry
                if output_hidden_states:
                    ah = (*ah, hs)

                call_kwargs = self._select_layer_call_kwargs(block, layer_kwargs)
                with self._layer_stage_context(idx, layers=layers):
                    layer_outputs = block(
                        hidden_states=hs,
                        cache_view=self._layer_cache_view_at(cv, idx, enabled=trace_layers, cache=past_key_values),
                        **call_kwargs,
                    )

                hs = self._mark_layer_stage_boundary(layer_outputs.hidden_states, idx, layers=layers)
                if apply_post_sharding:
                    hs = apply_logical_sharding(
                        hs,
                        dynamic_axes=common_types.HiddenStateSharding,
                        partition_manager=self.config.runtime_sharding_resolver,
                    )
                if output_attentions:
                    aa = (*aa, layer_outputs.attention_weight)
                if collect_router and getattr(layer_outputs, "router_logits", None) is not None:
                    ar = (*ar, layer_outputs.router_logits)
                cv = self._layer_cache_view_update(
                    cv,
                    idx,
                    layer_outputs.cache_view,
                    enabled=trace_layers,
                    cache=past_key_values,
                )
                return hs, cv, ah, aa, ar, idx + 1

            init_carry = (hidden_states, cache_views, all_hidden_states, all_attentions, all_router_logits, 0)
            hidden_states, _, all_hidden_states, all_attentions, all_router_logits, _ = layers.scan(
                _run_layer,
                init_carry,
                trace=trace_layers,
                **self._layer_scan_kwargs("text"),
            )

        if self._apply_final_sharding_before_norm:
            hidden_states = apply_logical_sharding(
                hidden_states,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )

        norm_attr = getattr(self, "_norm_attr", "norm")
        norm = getattr(self, norm_attr, None) if norm_attr is not None else None
        if norm is not None:
            hidden_states = norm(hidden_states)
        if self._checkpoint_model_output:
            hidden_states = checkpoint_name(hidden_states, "model_output")

        hidden_states = self._postprocess_final_hidden_states(hidden_states)

        if output_hidden_states:
            all_hidden_states = (*all_hidden_states, hidden_states)

        if self._output_router_logits_supported:
            return MoeModelOutput(
                last_hidden_state=hidden_states,
                hidden_states=all_hidden_states,
                attentions=all_attentions,
                past_key_values=past_key_values,
                router_logits=all_router_logits,
            )
        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            past_key_values=past_key_values,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        trace: bool = False,
    ) -> BaseModelOutput:
        """Forward pass through the decoder backbone."""
        return self._run_decoder(  # pyright: ignore[reportReturnType]
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            trace=trace,
        )

    def get_encoder(self):
        """Decoder-only backbones do not have an encoder."""
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self):
        """Return ``self`` as the decoder module."""
        return self

    def get_lm_head(self):
        """Base decoder backbones do not own a language modeling head."""
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self):
        """Return the token embedding layer."""
        return getattr(self, self._embed_attr)
