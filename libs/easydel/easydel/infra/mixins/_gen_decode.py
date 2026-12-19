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

"""Autoregressive decoding loops, logits processors, and input-prep helpers for :class:`EasyGenerationMixin`."""

from __future__ import annotations

import copy
import inspect
import typing as tp
import warnings
from functools import partial

import jax
import numpy as np
from eformer.loggings import get_logger
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import lax
from jax import numpy as jnp
from jaxtyping import Array
from transformers.generation.configuration_utils import GenerationConfig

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
from easydel.utils import set_inference_mode

from ..modeling_outputs import BeamSearchOutput, GreedySearchOutput, SampleOutput
from ._gen_cache import _gen_attr, _text_config_uses_mla, _uses_gradient_checkpointing

logger = get_logger(__name__)


@auto_pytree
class GreedyState:
    """State container for greedy search generation."""

    cur_len: Array
    sequences: Array
    running_token: Array
    is_sent_finished: Array
    model_kwargs: dict[str, Array]


@auto_pytree
class SampleState:
    """State container for sampling-based generation."""

    cur_len: Array
    sequences: Array
    running_token: Array
    is_sent_finished: Array
    prng_key: Array
    model_kwargs: dict[str, Array]


@auto_pytree
class BeamSearchState:
    """State container for beam search generation."""

    cur_len: Array
    running_sequences: Array
    running_scores: Array
    sequences: Array
    scores: Array
    is_sent_finished: Array
    model_kwargs: dict[str, Array]


class _GenDecodeMixin:
    """Autoregressive decode loops, mask prep, and logits-processor builders for :class:`EasyGenerationMixin`."""

    @staticmethod
    def compute_prefill_length(array, padding_id) -> Array:
        """Return the number of leading padding tokens per sequence."""
        _jnp = _gen_attr("jnp", jnp)
        return _jnp.sum(_jnp.cumsum(array != padding_id, axis=-1) == 0, axis=-1)

    @staticmethod
    def compute_prefill_length_from_mask(mask) -> Array:
        """Return the number of leading padding tokens from an attention mask."""
        _jnp = _gen_attr("jnp", jnp)
        return _jnp.sum(_jnp.cumsum(mask.astype(_jnp.bool_), axis=-1) == 0, axis=-1)

    def prepare_inputs_for_generation(
        self,
        input_ids,
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        shardings: dict | None = None,
        attention_mask: jax.Array | None = None,
        token_type_ids: jax.Array | None = None,
        mask_info: MaskInfo | None = None,
    ) -> dict[str, tp.Any]:
        """Initialize KV cache, padded ``mask_info``, and ``position_ids`` for generation."""
        _jnp = _gen_attr("jnp", jnp)
        batch_size, seq_length = input_ids.shape
        if starts is None:
            starts = (
                self.compute_prefill_length_from_mask(attention_mask.astype(_jnp.bool_))
                if attention_mask is not None
                else self.compute_prefill_length(input_ids, pad_token_id)
            )

        past_key_values = self.init_cache(
            batch_size=batch_size,
            max_length=max_length,
            starts=starts,
            shardings=shardings,
            pad_token_id=pad_token_id,
        )

        if mask_info is None:
            if attention_mask is None:
                pad_id = (
                    self.generation_config.pad_token_id
                    if hasattr(self, "generation_config") and self.generation_config.pad_token_id is not None
                    else pad_token_id
                )
                seg = _jnp.where(input_ids != pad_id, _jnp.int32(0), _jnp.int32(-1))
                mask_info = MaskInfo.from_segments(seg)
            else:
                mask_info = MaskInfo.from_attention_mask(attention_mask)

        mask_info = self._pad_maskinfo_to_maxlen(mask_info, max_length=max_length, make_causal=True)

        if attention_mask is not None:
            am = attention_mask.astype(_jnp.bool_)
            position_ids = _jnp.where(am, am.astype(_jnp.int32).cumsum(axis=-1) - 1, 0)
        else:
            position_ids = _jnp.broadcast_to(
                _jnp.arange(seq_length, dtype=_jnp.int32)[None, :], (batch_size, seq_length)
            )

        calldict: dict[str, tp.Any] = dict(
            past_key_values=past_key_values, mask_info=mask_info, position_ids=position_ids
        )
        if token_type_ids is not None:
            calldict["token_type_ids"] = token_type_ids
        return self.prepare_inputs_for_call(**calldict)

    def _pad_maskinfo_to_maxlen(
        self,
        mask_info: MaskInfo,
        max_length: int,
        make_causal: bool,
    ) -> MaskInfo:
        """Resize generation masks to ``max_length`` while preserving prompt visibility and metadata."""
        _jnp = _gen_attr("jnp", jnp)
        if mask_info.q_segment_ids is None or mask_info.kv_segment_ids is None:
            mask_info = mask_info.materialize_segment_ids()

        def _resize_ids(ids):
            ids = _jnp.asarray(ids, _jnp.int32)
            length = ids.shape[-1]
            if length >= max_length:
                return ids[..., :max_length]
            tail = ids[..., -1:] if length else _jnp.zeros((*ids.shape[:-1], 1), dtype=ids.dtype)
            padding = _jnp.broadcast_to(tail, (*ids.shape[:-1], max_length - length))
            return _jnp.concatenate([ids, padding], axis=-1)

        def _resize_positions(positions):
            if positions is None:
                return None
            length = positions.shape[-1]
            if length >= max_length:
                return positions[..., :max_length]
            steps = _jnp.arange(1, max_length - length + 1, dtype=positions.dtype)
            tail = positions[..., -1:] if length else _jnp.full((*positions.shape[:-1], 1), -1, positions.dtype)
            return _jnp.concatenate([positions, tail + steps], axis=-1)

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
            prompt_q, prompt_k = explicit_mask.shape[-2:]
            padding = [(0, 0)] * explicit_mask.ndim
            padding[-2] = (0, max_length - prompt_q)
            padding[-1] = (0, max_length - prompt_k)
            explicit_mask = _jnp.pad(explicit_mask, padding, constant_values=True)
            segments = MaskInfo.from_segments(q_ids, kv_ids).get_or_compute_attention_mask()
            in_prompt = (_jnp.arange(max_length)[:, None] < prompt_q) & (_jnp.arange(max_length)[None, :] < prompt_k)
            base = base.replace(attention_mask=_jnp.where(in_prompt, explicit_mask, segments))
        if make_causal:
            base = base.apply_causal(offset=0)
        return base

    def update_inputs_for_generation(self, model_outputs, model_kwargs) -> dict[str, tp.Any]:
        """Advance ``past_key_values`` and ``position_ids`` for the next decode step."""
        model_kwargs["past_key_values"] = model_outputs.past_key_values
        position_ids = model_kwargs["position_ids"]
        model_kwargs["position_ids"] = (
            position_ids[:, :, -1:] + 1 if getattr(position_ids, "ndim", 0) == 3 else position_ids[:, -1:] + 1
        )
        for key in ("inputs_embeds", "deepstack_visual_embeds", "visual_pos_masks"):
            model_kwargs.pop(key, None)
        return model_kwargs

    @staticmethod
    def _extract_generation_cache_indexes(past_key_values) -> jnp.ndarray | None:
        """Return the current KV length vector from the first index-bearing cache view."""
        views = getattr(past_key_values, "views", None)
        if views is None:
            return None
        for view in views:
            if view is None:
                continue
            indexes = getattr(view, "indexes", None)
            if indexes is not None:
                return indexes
            indexes = getattr(getattr(view, "transformer", None), "indexes", None)
            if indexes is not None:
                return indexes
        return None

    def _prepare_mask_info_for_generation_step(
        self,
        running_token,
        call_kwargs: dict[str, tp.Any],
    ) -> dict[str, tp.Any]:
        """Derive a one-token decode ``MaskInfo`` from the cached sequence lengths."""
        mask_info = call_kwargs.get("mask_info")
        past_key_values = call_kwargs.get("past_key_values")
        if (
            mask_info is None
            or past_key_values is None
            or getattr(running_token, "ndim", 0) < 2
            or running_token.shape[1] != 1
        ):
            return call_kwargs

        cache_indexes = self._extract_generation_cache_indexes(past_key_values)
        if cache_indexes is None:
            return call_kwargs

        q_len = int(running_token.shape[1])
        decode_end_index = cache_indexes + q_len
        prepared_kwargs = dict(call_kwargs)
        decode_mask_info = mask_info.apply_kv_lengths(
            kv_lengths=decode_end_index, q_len=q_len, end_index=decode_end_index
        )
        if getattr(mask_info, "_causal_baked", False):
            object.__setattr__(decode_mask_info, "_causal_baked", True)
        prepared_kwargs["mask_info"] = decode_mask_info
        return prepared_kwargs

    def _call_generation_model_step(self, model, running_token, call_kwargs):
        """Run one generation step in inference mode, honoring ``inputs_embeds`` short-circuits."""
        call_kwargs = self._prepare_mask_info_for_generation_step(running_token, call_kwargs)
        with set_inference_mode():
            if call_kwargs.get("inputs_embeds", None) is not None:
                return model(**call_kwargs)
            return model(running_token, **call_kwargs)

    @staticmethod
    def _run_loop_in_debug(cond_fn, body_fn, init_state) -> tp.Any:
        """Execute a ``while_loop`` eagerly in Python for debugging."""
        state = init_state
        while cond_fn(state):
            state = body_fn(state)
        return state

    def _prepare_encoder_decoder_kwargs_for_generation(self, input_ids, model_kwargs) -> dict[str, tp.Any]:
        """Run the encoder on non-decoder kwargs and store ``encoder_outputs``."""
        encoder_kwargs = {
            arg: val
            for arg, val in model_kwargs.items()
            if not (arg.startswith("decoder_") or arg.startswith("cross_attn"))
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
        """Create initial ``(batch_size, 1)`` decoder input IDs for encoder-decoder models."""
        _jnp = _gen_attr("jnp", jnp)
        if model_kwargs is not None and "decoder_input_ids" in model_kwargs:
            decoder_input_ids: Array | None = model_kwargs.pop("decoder_input_ids")
            if decoder_input_ids is not None:
                return decoder_input_ids
        start_id = self._get_decoder_start_token_id(decoder_start_token_id, bos_token_id)
        return _jnp.array(start_id, dtype=_jnp.int32).reshape(1, -1).repeat(batch_size, axis=0)

    def _get_decoder_start_token_id(
        self,
        decoder_start_token_id: int | None = None,
        bos_token_id: int | None = None,
    ) -> int:
        """Resolve the decoder start token ID from explicit args, generation config, or decoder config."""
        decoder_cfg = getattr(self.config, "decoder", None)
        candidates = (
            decoder_start_token_id,
            self.generation_config.decoder_start_token_id,
            getattr(decoder_cfg, "decoder_start_token_id", None),
            bos_token_id,
            self.generation_config.bos_token_id,
            getattr(decoder_cfg, "bos_token_id", None),
        )
        for token_id in candidates:
            if token_id is not None:
                return token_id
        raise ValueError("`decoder_start_token_id` or `bos_token_id` has to be defined for encoder-decoder generation.")

    @staticmethod
    def _expand_to_num_beams(tensor, num_beams):
        """Broadcast ``(batch, ...)`` to ``(batch, num_beams, ...)``."""
        _jnp = _gen_attr("jnp", jnp)
        return _jnp.broadcast_to(tensor[:, None], (tensor.shape[0], num_beams, *tensor.shape[1:]))

    def _adapt_logits_for_beam_search(self, logits):
        """Hook allowing model subclasses (e.g. MarianMT) to customize beam-search logits."""
        return logits

    def _validate_model_kwargs(self, model_kwargs: dict[str, tp.Any]):
        """Validate that all non-None ``model_kwargs`` are accepted by the model."""
        model_args = set(inspect.signature(self.prepare_inputs_for_generation).parameters)
        if "kwargs" in model_args or "model_kwargs" in model_args:
            model_args |= set(inspect.signature(self.forward).parameters)
        unused = [key for key, value in model_kwargs.items() if value is not None and key not in model_args]
        if unused:
            raise ValueError(
                f"The following `model_kwargs` are not used by the model: {unused} (note: typos in the"
                " generate arguments will also show up in this list)"
            )

    @staticmethod
    def _expand_inputs_for_generation(
        expand_size: int = 1,
        is_encoder_decoder: bool = False,
        input_ids: jnp.ndarray | None = None,
        **model_kwargs,
    ) -> tuple[jnp.ndarray | None, dict[str, tp.Any]]:
        """Repeat ``input_ids`` and array-valued ``model_kwargs`` along their batch axis."""
        _jnp = _gen_attr("jnp", jnp)
        _jax = _gen_attr("jax", jax)
        array_cls = _jax.Array

        def _expand_value(key: str, value: tp.Any) -> tp.Any:
            if isinstance(value, MaskInfo):
                if expand_size == 1:
                    return value
                value = value.replace(_cu_seqlens_q=None, _cu_seqlens_kv=None)
                return _jax.tree_util.tree_map(
                    lambda leaf: (
                        _jnp.repeat(leaf, repeats=expand_size, axis=0)
                        if isinstance(leaf, array_cls) and leaf.ndim > 0
                        else leaf
                    ),
                    value,
                )
            if value is None or not isinstance(value, array_cls) or value.ndim == 0:
                return value

            batch_axis = 1 if (key == "position_ids" and value.ndim >= 3 and value.shape[0] == 3) else 0
            if expand_size != 1:
                value = _jnp.repeat(value, axis=batch_axis, repeats=expand_size)

            if key == "pixel_values" and value.ndim >= 5:
                return _jnp.reshape(value, (-1, *value.shape[2:]))
            if key == "pixel_values_videos" and value.ndim >= 6:
                return _jnp.reshape(value, (-1, *value.shape[2:]))
            if key in {"image_grid_thw", "video_grid_thw"} and value.ndim >= 3 and value.shape[-1] == 3:
                return _jnp.reshape(value, (-1, 3))
            if key in {"image_grid_hws", "image_sizes"} and value.ndim >= 3 and value.shape[-1] == 2:
                return _jnp.reshape(value, (-1, 2))
            return value

        def _expand_dict(mapping):
            for key in mapping:
                mapping[key] = _expand_value(key, mapping[key])
            return mapping

        if input_ids is not None and expand_size != 1:
            input_ids = input_ids.repeat(repeats=expand_size, axis=0)
        model_kwargs = _expand_dict(model_kwargs)

        if is_encoder_decoder and model_kwargs.get("encoder_outputs") is None:
            raise ValueError("If `is_encoder_decoder` is True, make sure that `encoder_outputs` is defined.")
        if model_kwargs.get("encoder_outputs") is not None:
            model_kwargs["encoder_outputs"] = _expand_dict(model_kwargs["encoder_outputs"])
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
        """Generate token sequences using greedy search, sampling, or beam search."""
        _jnp = _gen_attr("jnp", jnp)
        _jax = _gen_attr("jax", jax)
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
                self._generate_compatible_graphdef, self.graphstate, self._generate_compatible_graphother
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
                new_gen_cfg = GenerationConfig.from_model_config(self.config)
                if new_gen_cfg != self.generation_config:
                    warnings.warn(
                        "You have modified the pretrained model configuration to control generation. This is a"
                        " deprecated strategy to control generation and will be removed soon, in a future version."
                        " Please use and modify the model generation configuration (see"
                        " https://huggingface.co/docs/transformers/generation_strategies#default-text-generation-configuration)",
                        stacklevel=1,
                    )
                    self.generation_config = new_gen_cfg
            generation_config = self.generation_config

        generation_config = copy.deepcopy(generation_config)
        custom_attrs = {
            name: kwargs.pop(name)
            for name in ("presence_penalty", "frequency_penalty", "repetition_penalty")
            if name in kwargs
        }
        model_kwargs = generation_config.update(**kwargs)
        for name, value in custom_attrs.items():
            if value is not None:
                setattr(generation_config, name, value)
        self._validate_model_kwargs(model_kwargs.copy())

        for attr, default in (
            ("do_sample", False),
            ("num_beams", 1),
            ("num_beam_groups", 1),
            ("num_return_sequences", 1),
        ):
            if getattr(generation_config, attr) is None:
                setattr(generation_config, attr, default)

        logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
        prng_key = prng_key if prng_key is not None else _jax.random.PRNGKey(0)

        if generation_config.pad_token_id is None and generation_config.eos_token_id is not None:
            if model_kwargs.get("attention_mask") is None:
                logger.warning(
                    "The attention mask and the pad token id were not set. As a consequence, you may observe "
                    "unexpected behavior. Please pass your input's `attention_mask` to obtain reliable results."
                )
            eos_id = generation_config.eos_token_id
            if isinstance(eos_id, list):
                eos_id = eos_id[0]
            logger.warning(f"Setting `pad_token_id` to `eos_token_id`:{eos_id} for open-end generation.")
            generation_config.pad_token_id = eos_id

        if generation_config.decoder_start_token_id is None and self.config.is_encoder_decoder:
            raise ValueError("`decoder_start_token_id` has to be defined for encoder-decoder generation.")

        if (
            not self.config.is_encoder_decoder
            and not trace
            and generation_config.pad_token_id is not None
            and _jnp.sum(input_ids[:, -1] == generation_config.pad_token_id) > 0
        ):
            logger.warning(
                "A decoder-only architecture is being used, but right-padding was detected! For correct "
                "generation results, please set `padding_side='left'` when initializing the tokenizer."
            )

        batch_size = input_ids.shape[0]
        resolve_backend = _gen_attr("_resolve_backend_for_esurge", None)
        if (
            trace
            and resolve_backend is not None
            and resolve_backend(self.config) == "tpu"
            and _text_config_uses_mla(text_config)
        ):
            logger.warning("Disabling traced generation loop for TPU MLA decoding due to a known XLA runtime issue.")
            trace = False

        if self.config.is_encoder_decoder:
            if model_kwargs.get("encoder_outputs") is None:
                model_kwargs = self._prepare_encoder_decoder_kwargs_for_generation(input_ids, model_kwargs)
            input_ids = self._prepare_decoder_input_ids_for_generation(
                batch_size,
                decoder_start_token_id=generation_config.decoder_start_token_id,
                bos_token_id=generation_config.bos_token_id,
                model_kwargs=model_kwargs,
            )

        input_ids_seq_length = input_ids.shape[-1]
        has_default_max_length = kwargs.get("max_length") is None and generation_config.max_length is not None
        if has_default_max_length and generation_config.max_new_tokens is None and generation_config.max_length == 20:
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
        else:
            default_max = GenerationConfig().max_length
            if generation_config.max_length is None:
                generation_config.max_length = default_max
            if generation_config.max_length == default_max:
                generation_config.max_length = generation_config.max_length + input_ids_seq_length
                max_pos = getattr(self.config, "max_position_embeddings", None)
                if max_pos is not None:
                    generation_config.max_length = min(generation_config.max_length, max_pos)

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

        if generation_config.num_beams == 1:
            if generation_config.num_return_sequences > 1:
                input_ids, model_kwargs = self._expand_inputs_for_generation(
                    expand_size=generation_config.num_return_sequences,
                    is_encoder_decoder=self.config.is_encoder_decoder,
                    input_ids=input_ids,
                    **model_kwargs,
                )
            if not generation_config.do_sample:
                return self._greedy_search(
                    input_ids,
                    generation_config.max_length,
                    generation_config.pad_token_id,
                    generation_config.eos_token_id,
                    logits_processor=logits_processor,
                    trace=trace,
                    model_kwargs=model_kwargs,
                )
            return self._sample(
                input_ids,
                generation_config.max_length,
                generation_config.pad_token_id,
                generation_config.eos_token_id,
                prng_key,
                logits_warper=self._get_logits_warper(generation_config=generation_config),
                logits_processor=logits_processor,
                trace=trace,
                model_kwargs=model_kwargs,
            )
        if not generation_config.do_sample and generation_config.num_beams > 1:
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
        raise NotImplementedError("`Beam sampling is currently not implemented.")

    def _get_logits_warper(self, generation_config: GenerationConfig) -> LogitsProcessorList:
        """Build the logits warper chain (temperature -> top_k -> top_p)."""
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
        """Build the combined default and custom logits processor list."""
        processors = LogitsProcessorList()
        forced_decoder_ids_config = getattr(generation_config, "forced_decoder_ids", None)

        if (
            generation_config.min_length is not None
            and generation_config.min_length > 0
            and generation_config.eos_token_id is not None
        ):
            processors.append(MinLengthLogitsProcessor(generation_config.min_length, generation_config.eos_token_id))
        if generation_config.forced_bos_token_id is not None:
            processors.append(ForcedBOSTokenLogitsProcessor(generation_config.forced_bos_token_id))
        if generation_config.forced_eos_token_id is not None:
            processors.append(
                ForcedEOSTokenLogitsProcessor(generation_config.max_length, generation_config.forced_eos_token_id)
            )
        if generation_config.suppress_tokens is not None:
            processors.append(SuppressTokensLogitsProcessor(generation_config.suppress_tokens))
        if generation_config.begin_suppress_tokens is not None:
            begin_index = (
                input_ids_seq_length
                if (input_ids_seq_length > 1 or generation_config.forced_bos_token_id is None)
                else input_ids_seq_length + 1
            )
            if forced_decoder_ids_config:
                begin_index += forced_decoder_ids_config[-1][0]
            processors.append(SuppressTokensAtBeginLogitsProcessor(generation_config.begin_suppress_tokens, begin_index))
        if forced_decoder_ids_config:
            force_cls = _gen_attr("ForceTokensLogitsProcessor", ForceTokensLogitsProcessor)
            forced_decoder_ids = {
                input_ids_seq_length + position - 1: token for position, token in forced_decoder_ids_config
            }
            processors.append(force_cls(forced_decoder_ids))
        if generation_config.no_repeat_ngram_size is not None and generation_config.no_repeat_ngram_size > 0:
            processors.append(NoRepeatNGramLogitsProcessor(generation_config.no_repeat_ngram_size))
        for attr, neutral, cls in (
            ("presence_penalty", 0.0, PresencePenaltyLogitsProcessor),
            ("frequency_penalty", 0.0, FrequencyPenaltyLogitsProcessor),
            ("repetition_penalty", 1.0, RepetitionPenaltyLogitsProcessor),
        ):
            val = getattr(generation_config, attr, neutral)
            if val is not None and float(val) != neutral:
                processors.append(cls(float(val)))
        return self._merge_criteria_processor_list(processors, logits_processor)

    def _merge_criteria_processor_list(
        self,
        default_list: LogitsProcessorList,
        custom_list: LogitsProcessorList | None,
    ) -> LogitsProcessorList:
        """Merge default and custom logits processor lists, rejecting duplicate processor types."""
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

    def _run_autoregressive_decode(
        self,
        input_ids: Array,
        *,
        sample: bool,
        max_length: int | None = None,
        pad_token_id: int | None = None,
        eos_token_id: int | None = None,
        prng_key: Array | None = None,
        logits_processor: LogitsProcessorList | None = None,
        logits_warper: LogitsProcessorList | None = None,
        trace: bool = True,
        model_kwargs: dict[str, Array] | None = None,
    ):
        """Shared autoregressive decode driver for :meth:`_greedy_search` and :meth:`_sample`."""
        _jnp = _gen_attr("jnp", jnp)
        _lax = _gen_attr("lax", lax)
        _jax = _gen_attr("jax", jax)

        max_length = max_length if max_length is not None else self.generation_config.max_length
        pad_token_id = pad_token_id if pad_token_id is not None else self.generation_config.pad_token_id
        eos_token_id = eos_token_id if eos_token_id is not None else self.generation_config.eos_token_id
        if sample and prng_key is None:
            prng_key = _jax.random.PRNGKey(0)

        batch_size, cur_len = input_ids.shape
        if cur_len >= max_length:
            raise ValueError("`max_length` must be greater than the input prompt length.")

        pad_token_id = _jnp.array(pad_token_id, _jnp.int32)
        cur_len = _jnp.array(cur_len)
        sequences = _lax.dynamic_update_slice(
            _jnp.full((batch_size, max_length), pad_token_id, dtype=_jnp.int32), input_ids, (0, 0)
        )
        is_sent_finished = _jnp.zeros((batch_size,), dtype=_jnp.bool_)
        model = self.decode if self.config.is_encoder_decoder else self
        prepared_kwargs = self.prepare_inputs_for_generation(
            input_ids, max_length=max_length, pad_token_id=pad_token_id, starts=None, **(model_kwargs or {})
        )

        state: GreedyState | SampleState
        if sample:
            state = SampleState(
                cur_len=cur_len,
                sequences=sequences,
                running_token=input_ids,
                is_sent_finished=is_sent_finished,
                prng_key=prng_key,
                model_kwargs=prepared_kwargs,
            )
        else:
            state = GreedyState(
                cur_len=cur_len,
                sequences=sequences,
                running_token=input_ids,
                is_sent_finished=is_sent_finished,
                model_kwargs=prepared_kwargs,
            )

        def cond_fn(st):
            return ~_jnp.logical_or(st.cur_len >= max_length, _jnp.all(st.is_sent_finished))

        def body_fn(st):
            step_key, next_key = _jax.random.split(st.prng_key) if sample else (None, None)
            call_kwargs = dict(st.model_kwargs)
            running_len = st.running_token.shape[1]
            for mask_key in ("attention_mask", "decoder_attention_mask"):
                mask = call_kwargs.get(mask_key, None)
                if mask is not None and hasattr(mask, "shape") and len(mask.shape) > 0 and mask.shape[-1] != running_len:
                    call_kwargs.pop(mask_key, None)

            model_outputs = self._call_generation_model_step(model, st.running_token, call_kwargs)
            logits = model_outputs.logits[:, -1]
            if logits_processor is not None:
                logits = logits_processor(st.sequences, logits, st.cur_len)
            if sample:
                if logits_warper is not None:
                    logits = logits_warper(st.sequences, logits, st.cur_len)
                raw_next = _jax.random.categorical(step_key, logits, axis=-1)
            else:
                raw_next = _jnp.argmax(logits, axis=-1)

            next_token = raw_next * ~st.is_sent_finished + pad_token_id * st.is_sent_finished
            if eos_token_id is not None:
                eos_arr = _jnp.atleast_1d(_jnp.array(eos_token_id, _jnp.int32))
                next_is_sent_finished = st.is_sent_finished | _jnp.isin(next_token, eos_arr)
            else:
                next_is_sent_finished = st.is_sent_finished

            next_token = next_token[:, None]
            next_sequences = _lax.dynamic_update_slice(st.sequences, next_token, (0, st.cur_len))
            next_model_kwargs = self.update_inputs_for_generation(model_outputs, st.model_kwargs)
            if sample:
                return SampleState(
                    cur_len=st.cur_len + 1,
                    sequences=next_sequences,
                    running_token=next_token,
                    is_sent_finished=next_is_sent_finished,
                    prng_key=next_key,
                    model_kwargs=next_model_kwargs,
                )
            return GreedyState(
                cur_len=st.cur_len + 1,
                sequences=next_sequences,
                running_token=next_token,
                is_sent_finished=next_is_sent_finished,
                model_kwargs=next_model_kwargs,
            )

        if input_ids.shape[1] > 1:
            state = body_fn(state)
        state = (
            self._run_loop_in_debug(cond_fn, body_fn, state) if not trace else _lax.while_loop(cond_fn, body_fn, state)
        )
        return SampleOutput(sequences=state.sequences) if sample else GreedySearchOutput(sequences=state.sequences)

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
        """Perform greedy decoding to generate token sequences."""
        return self._run_autoregressive_decode(
            input_ids,
            sample=False,
            max_length=max_length,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            logits_processor=logits_processor,
            trace=trace,
            model_kwargs=model_kwargs,
        )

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
        """Perform sampling-based decoding to generate token sequences."""
        return self._run_autoregressive_decode(
            input_ids,
            sample=True,
            max_length=max_length,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            prng_key=prng_key,
            logits_processor=logits_processor,
            logits_warper=logits_warper,
            trace=trace,
            model_kwargs=model_kwargs,
        )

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
        """Perform beam search decoding to generate token sequences."""
        _jnp = _gen_attr("jnp", jnp)
        _lax = _gen_attr("lax", lax)
        _jax = _gen_attr("jax", jax)

        def flatten_beam_dim(tensor):
            return tensor if tensor.ndim == 0 else tensor.reshape((tensor.shape[0] * tensor.shape[1], *tensor.shape[2:]))

        def unflatten_beam_dim(tensor, batch_size, num_beams):
            return tensor if tensor.ndim == 0 else tensor.reshape((batch_size, num_beams, *tensor.shape[1:]))

        def gather_beams(nested, beam_indices, batch_size, new_num_beams):
            batch_indices = _jnp.reshape(
                _jnp.arange(batch_size * new_num_beams) // new_num_beams, (batch_size, new_num_beams)
            )
            return _jax.tree_util.tree_map(lambda t: t if t.ndim == 0 else t[batch_indices, beam_indices], nested)

        max_length = max_length if max_length is not None else self.generation_config.max_length
        pad_token_id = pad_token_id if pad_token_id is not None else self.generation_config.pad_token_id
        eos_token_id = eos_token_id if eos_token_id is not None else self.generation_config.eos_token_id
        length_penalty = length_penalty if length_penalty is not None else self.generation_config.length_penalty
        early_stopping = early_stopping if early_stopping is not None else self.generation_config.early_stopping
        num_return_sequences = (
            num_return_sequences if num_return_sequences is not None else self.generation_config.num_return_sequences
        )

        batch_size, num_beams, cur_len = input_ids.shape
        pad_token_id = _jnp.array(pad_token_id, _jnp.int32)
        cur_len = _jnp.array(cur_len)
        decoder_prompt_len = input_ids.shape[-1]

        sequences = _jnp.full((batch_size, num_beams, max_length), pad_token_id, dtype=_jnp.int32)
        running_sequences = _lax.dynamic_update_slice(sequences, input_ids, (0, 0, 0))
        is_sent_finished = _jnp.zeros((batch_size, num_beams), dtype=_jnp.bool_)
        running_scores = _jnp.tile(_jnp.array([0.0] + [np.array(-1.0e7)] * (num_beams - 1)), [batch_size, 1])
        scores = _jnp.ones((batch_size, num_beams)) * np.array(-1.0e7)
        model = self.decode if self.config.is_encoder_decoder else self

        assert model_kwargs is not None, "model_kwargs must not be None for beam search"
        _, model_kwargs = self._expand_inputs_for_generation(
            expand_size=num_beams, is_encoder_decoder=self.config.is_encoder_decoder, **model_kwargs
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

        def beam_search_cond_fn(st):
            not_max_length_yet = st.cur_len < max_length
            if early_stopping == "never" and length_penalty > 0.0:
                best_running = st.running_scores[:, :1] / ((max_length - decoder_prompt_len) ** length_penalty)
            else:
                best_running = st.running_scores[:, :1] / (
                    _jnp.maximum(st.cur_len - decoder_prompt_len, 1) ** length_penalty
                )
            worst_finished = _jnp.where(
                st.is_sent_finished, _jnp.min(st.scores, axis=1, keepdims=True), np.array(-1.0e7)
            )
            still_open = ~(_jnp.all(st.is_sent_finished) & (early_stopping is True))
            return not_max_length_yet & still_open & _jnp.any(best_running > worst_finished)

        def beam_search_body_fn(st, input_ids_length=1):
            input_token = flatten_beam_dim(
                _lax.dynamic_slice(
                    st.running_sequences,
                    (0, 0, st.cur_len - input_ids_length),
                    (batch_size, num_beams, input_ids_length),
                )
            )
            model_outputs = self._call_generation_model_step(model, input_token, st.model_kwargs)
            logits = unflatten_beam_dim(model_outputs.logits[:, -1], batch_size, num_beams)
            cache = _jax.tree_util.tree_map(
                lambda tensor: unflatten_beam_dim(tensor, batch_size, num_beams), model_outputs.past_key_values
            )
            logits = self._adapt_logits_for_beam_search(logits)

            log_probs = _jax.nn.log_softmax(logits)
            log_probs = logits_processor(flatten_beam_dim(st.running_sequences), flatten_beam_dim(log_probs), st.cur_len)
            log_probs = unflatten_beam_dim(log_probs, batch_size, num_beams) + _jnp.expand_dims(
                st.running_scores, axis=2
            )
            vocab_size = log_probs.shape[2]
            log_probs = log_probs.reshape((batch_size, num_beams * vocab_size))

            beams_to_keep = 2 * num_beams
            topk_log_probs, topk_indices = _lax.top_k(log_probs, k=beams_to_keep)
            topk_beam_indices = topk_indices // vocab_size
            topk_running_sequences = gather_beams(st.running_sequences, topk_beam_indices, batch_size, beams_to_keep)
            topk_sequences = _lax.dynamic_update_slice(
                topk_running_sequences, _jnp.expand_dims(topk_indices % vocab_size, axis=2), (0, 0, st.cur_len)
            )
            did_just_finish = (
                _jnp.zeros_like(topk_sequences[:, :, st.cur_len], dtype=_jnp.bool_)
                if eos_token_id is None
                else _jnp.isin(topk_sequences[:, :, st.cur_len], eos_token_id)
            )
            running_topk_log_probs = topk_log_probs + did_just_finish * np.array(-1.0e7)
            next_topk_indices = _lax.top_k(running_topk_log_probs, k=num_beams)[1]
            next_running_sequences, next_running_scores = gather_beams(
                [topk_sequences, running_topk_log_probs], next_topk_indices, batch_size, num_beams
            )

            topk_log_probs = topk_log_probs / ((st.cur_len + 1 - decoder_prompt_len) ** length_penalty)
            beams_full = _jnp.broadcast_to(st.is_sent_finished.all(axis=-1, keepdims=True), did_just_finish.shape) & (
                early_stopping is True
            )
            topk_log_probs += (~did_just_finish | beams_full) * np.array(-1.0e7)

            merged_sequences = _jnp.concatenate([st.sequences, topk_sequences], axis=1)
            merged_scores = _jnp.concatenate([st.scores, topk_log_probs], axis=1)
            merged_finished = _jnp.concatenate([st.is_sent_finished, did_just_finish], axis=1)
            topk_merged_indices = _lax.top_k(merged_scores, k=num_beams)[1]
            next_sequences, next_scores, next_finished = gather_beams(
                [merged_sequences, merged_scores, merged_finished], topk_merged_indices, batch_size, num_beams
            )

            next_running_indices = gather_beams(topk_beam_indices, next_topk_indices, batch_size, num_beams)
            next_cache = gather_beams(cache, next_running_indices, batch_size, num_beams)
            model_outputs["past_key_values"] = _jax.tree_util.tree_map(flatten_beam_dim, next_cache)
            next_model_kwargs = self.update_inputs_for_generation(model_outputs, st.model_kwargs)

            return BeamSearchState(
                cur_len=st.cur_len + 1,
                running_scores=next_running_scores,
                running_sequences=next_running_sequences,
                scores=next_scores,
                sequences=next_sequences,
                is_sent_finished=next_finished,
                model_kwargs=next_model_kwargs,
            )

        state = partial(beam_search_body_fn, input_ids_length=input_ids.shape[-1])(state)
        state = (
            self._run_loop_in_debug(beam_search_cond_fn, beam_search_body_fn, state)
            if not trace
            else _lax.while_loop(beam_search_cond_fn, beam_search_body_fn, state)
        )

        any_finished = _jnp.any(state.is_sent_finished, axis=1)
        out_sequences = _jnp.where(any_finished[:, None, None], state.sequences, state.running_sequences)
        out_scores = _jnp.where(any_finished[:, None], state.scores, state.running_scores)
        return BeamSearchOutput(
            sequences=flatten_beam_dim(out_sequences[:, :num_return_sequences, :]),
            scores=flatten_beam_dim(out_scores[:, :num_return_sequences]),
        )
