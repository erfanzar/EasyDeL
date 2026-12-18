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

"""Standardized JAX pytree model output dataclasses for EasyDeL."""

from __future__ import annotations

import collections
import typing as tp
from dataclasses import fields, is_dataclass

import jax
import numpy as np
from eformer.pytree import auto_pytree
from jax.core import Tracer
from jaxtyping import Array

if tp.TYPE_CHECKING:
    from easydel.caching import TransformerCache, TransformerCacheView
else:
    TransformerCacheView = tp.Any
    TransformerCache = tp.Any


def _is_array(array):
    """Return True for JAX tracers, concrete JAX arrays, and NumPy arrays."""
    return isinstance(array, (Tracer, jax.Array, np.ndarray))


class ModelOutput(collections.OrderedDict):
    """Base class for all model outputs providing both attribute and dict/tuple access."""

    def __init__(self, *args, **kwargs):
        """Initialize the output and verify subclasses are decorated with ``@auto_pytree``."""
        super().__init__(*args, **kwargs)
        is_modeloutput_subclass = self.__class__ != ModelOutput

        if is_modeloutput_subclass and not is_dataclass(self):
            raise TypeError(
                f"{self.__module__}.{self.__class__.__name__} is not a dataclasss."
                " This is a subclass of ModelOutput and so must use the @auto_pytree decorator."
            )
        super().__setattr__("_model_output_initialized", True)

    def to_tuple(self) -> tuple[tp.Any]:
        """Convert non-None output values to a tuple in insertion order."""
        return tuple(self[k] for k in self.keys())

    def __post_init__(self):
        """Validate dataclass fields and populate the underlying OrderedDict."""
        class_fields = fields(self)

        if not len(class_fields):
            raise ValueError(f"{self.__class__.__name__} has no fields.")
        if not all(field.default is None for field in class_fields[1:]):
            raise ValueError(f"{self.__class__.__name__} should not have more than one required field.")

        first_field = getattr(self, class_fields[0].name)
        other_fields_are_none = all(getattr(self, field.name) is None for field in class_fields[1:])

        if other_fields_are_none and not _is_array(first_field):
            iterator: tp.Any = None
            if isinstance(first_field, dict):
                iterator = first_field.items()
                first_field_iterator = True
            else:
                try:
                    iterator = iter(first_field)
                    first_field_iterator = True
                except TypeError:
                    first_field_iterator = False
            if first_field_iterator:
                for idx, element in enumerate(iterator):
                    if (
                        not isinstance(element, (list, tuple))
                        or not len(element) == 2
                        or not isinstance(element[0], str)
                    ):
                        if idx == 0:
                            self[class_fields[0].name] = first_field
                        else:
                            raise ValueError(f"Cannot set key/value for {element}. It needs to be a tuple (key, value).")
                        break
                    setattr(self, element[0], element[1])
                    if element[1] is not None:
                        self[element[0]] = element[1]
            elif first_field is not None:
                self[class_fields[0].name] = first_field
        else:
            for field in class_fields:
                v = getattr(self, field.name)
                if v is not None:
                    self[field.name] = v
        super().__setattr__("_model_output_initialized", True)

    def __delitem__(self, *args, **kwargs):
        """Disallow item deletion on model outputs."""
        raise Exception(f"You cannot use ``__delitem__`` on a {self.__class__.__name__} instance.")

    def setdefault(self, *args, **kwargs):
        """Disallow ``setdefault`` on model outputs."""
        raise Exception(f"You cannot use ``setdefault`` on a {self.__class__.__name__} instance.")

    def pop(self, *args, **kwargs):
        """Disallow ``pop`` on model outputs."""
        raise Exception(f"You cannot use ``pop`` on a {self.__class__.__name__} instance.")

    def update(self, *args, **kwargs):
        """Disallow ``update`` on model outputs."""
        raise Exception(f"You cannot use ``update`` on a {self.__class__.__name__} instance.")

    def __getitem__(self, k):
        """Look up a field by string key or positional integer index."""
        if isinstance(k, str):
            inner_dict = dict(self.items())
            return inner_dict[k]
        else:
            return self.to_tuple()[k]

    def __setattr__(self, name, value):
        """Set an attribute and synchronize declared fields with the OrderedDict."""
        super().__setattr__(name, value)
        declared = getattr(type(self), "__dataclass_fields__", {})
        if getattr(self, "_model_output_initialized", False) and (name in declared or name in self):
            self._sync_output_field(name, value)

    def _sync_output_field(self, name, value):
        """Preserve constructor order; sort declared fields on later mutation."""
        if value is None:
            if name in self:
                collections.OrderedDict.__delitem__(self, name)
        else:
            collections.OrderedDict.__setitem__(self, name, value)
        # Pair/dict initialization follows the caller's insertion order, while
        # subsequent assignments retain declaration-order field synchronization.
        if not getattr(self, "_model_output_initialized", False):
            return
        declared = getattr(type(self), "__dataclass_fields__", {})
        extras = [key for key in self if key not in declared]
        for key in (*declared, *extras):
            if key in self:
                collections.OrderedDict.move_to_end(self, key)

    def __setitem__(self, key, value):
        """Set a dictionary entry and synchronize it as an attribute."""
        self._sync_output_field(key, value)
        # Don't call self.__setattr__ to avoid recursion errors.
        super().__setattr__(key, value)

    def __reduce__(self):
        """Support pickling of dataclass and plain ModelOutput instances."""
        if not is_dataclass(self):
            return super().__reduce__()
        _fn, _args, *remaining = super().__reduce__()
        args = tuple(getattr(self, field.name) for field in fields(self))
        return _fn, args, *remaining


@auto_pytree
class EmbeddingInfo:
    """Auxiliary tensors produced alongside input embeddings (e.g., mRoPE, DeepStack)."""

    position_ids: Array | None = None
    rope_deltas: Array | None = None
    per_layer_inputs: Array | None = None
    visual_pos_masks: Array | None = None
    deepstack_visual_embeds: list[Array] | None = None
    deepstack_image_embeds: list[Array] | None = None
    deepstack_video_embeds: list[Array] | None = None


@auto_pytree
class AttentionLayerOutput(ModelOutput):
    """Output from a single attention layer."""

    attention_output: Array
    attention_weight: Array | None = None
    cache_view: TransformerCacheView | None = None


@auto_pytree
class EncoderLayerOutput(ModelOutput):
    """Output from a single transformer encoder layer."""

    hidden_states: Array
    residual_states: Array | None = None
    attention_weight: Array | None = None


@auto_pytree
class DecoderLayerOutput(ModelOutput):
    """Output from a single transformer decoder layer."""

    hidden_states: Array
    residual_states: Array | None = None
    cross_attention: Array | None = None
    attention_weight: Array | None = None
    router_logits: Array | None = None
    gate_loss: Array | None = None
    cache_view: TransformerCacheView | None = None


@auto_pytree
class SparseAttentionLayerOutput(AttentionLayerOutput):
    """Attention output of a learned sparse-attention layer carrying optional indexer warm-up loss."""

    indexer_aux_loss: Array | None = None


@auto_pytree
class SparseDecoderLayerOutput(DecoderLayerOutput):
    """Decoder layer output carrying its attention's unscaled indexer warm-up loss."""

    indexer_aux_loss: Array | None = None


@auto_pytree
class BaseModelOutput(ModelOutput):
    """Base model output with final hidden states, optional layer states, and attentions."""

    last_hidden_state: Array = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    past_key_values: dict[str, Array] | None = None
    loss: Array | None = None


@auto_pytree
class BaseModelOutputWithNoAttention(ModelOutput):
    """Base model output without attention weights."""

    last_hidden_state: Array = None
    hidden_states: tuple[Array] | None = None
    loss: Array | None = None


@auto_pytree
class BaseModelOutputWithPoolingAndNoAttention(ModelOutput):
    """Base model output with pooled representation and without attention weights."""

    last_hidden_state: Array = None
    pooler_output: Array = None
    hidden_states: tuple[Array] | None = None
    loss: Array | None = None


@auto_pytree
class ImageClassifierOutputWithNoAttention(ModelOutput):
    """Image classification output without attention weights."""

    logits: Array = None
    hidden_states: tuple[Array] | None = None
    loss: Array | None = None


@auto_pytree
class BaseModelOutputWithPast(ModelOutput):
    """Base model output with cached key-values for autoregressive generation."""

    last_hidden_state: Array = None
    past_key_values: dict[str, Array] | None = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    loss: Array | None = None


@auto_pytree
class BaseModelOutputWithPooling(ModelOutput):
    """Base model output with pooled sequence representation."""

    last_hidden_state: Array = None
    pooler_output: Array = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    loss: Array | None = None


@auto_pytree
class BaseModelOutputWithPoolingAndCrossAttentions(ModelOutput):
    """Base model output with pooling, cache, and cross-attention weights."""

    last_hidden_state: Array = None
    pooler_output: Array = None
    hidden_states: tuple[Array] | None = None
    past_key_values: TransformerCache | None = None
    attentions: tuple[Array] | None = None
    cross_attentions: tuple[Array] | None = None
    loss: Array | None = None


@auto_pytree
class BaseModelOutputWithPastAndCrossAttentions(ModelOutput):
    """Base model output with cached key-values and cross-attention weights."""

    last_hidden_state: Array = None
    past_key_values: TransformerCache | None = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    cross_attentions: tuple[Array] | None = None
    loss: Array | None = None


@auto_pytree
class Seq2SeqModelOutput(ModelOutput):
    """Encoder-decoder sequence-to-sequence model output."""

    last_hidden_state: Array = None
    past_key_values: TransformerCache | None = None
    decoder_hidden_states: tuple[Array] | None = None
    decoder_attentions: tuple[Array] | None = None
    cross_attentions: tuple[Array] | None = None
    encoder_last_hidden_state: Array | None = None
    encoder_hidden_states: tuple[Array] | None = None
    encoder_attentions: tuple[Array] | None = None
    loss: Array | None = None


@auto_pytree
class CausalLMOutputWithCrossAttentions(ModelOutput):
    """Causal language model output with cross-attention weights."""

    logits: Array | None = None
    past_key_values: TransformerCache | None = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    cross_attentions: tuple[Array] | None = None
    loss: Array | None = None
    last_hidden_state: Array | None = None


@auto_pytree
class MaskedLMOutput(ModelOutput):
    """Masked language model output with token logits and optional auxiliary states."""

    logits: Array | None = None
    hidden_states: tuple[Array] | None = None
    last_hidden_state: Array | None = None
    attentions: tuple[Array] | None = None
    past_key_values: TransformerCache | None = None
    loss: Array | None = None
    loop_aux_hidden_states: tuple[Array, ...] | None = None


@auto_pytree
class CausalLMOutput(MaskedLMOutput):
    """Causal (autoregressive) language model output."""

    ...


@auto_pytree
class Seq2SeqLMOutput(ModelOutput):
    """Sequence-to-sequence language model output."""

    logits: Array | None = None
    past_key_values: TransformerCache | None = None
    decoder_hidden_states: tuple[Array] | None = None
    decoder_attentions: tuple[Array] | None = None
    cross_attentions: tuple[Array] | None = None
    encoder_last_hidden_state: Array | None = None
    encoder_hidden_states: tuple[Array] | None = None
    encoder_attentions: tuple[Array] | None = None
    loss: Array | None = None
    last_hidden_state: Array | None = None


@auto_pytree
class NextSentencePredictorOutput(ModelOutput):
    """Next sentence prediction classification output."""

    logits: Array = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    loss: Array | None = None


@auto_pytree
class SequenceClassifierOutput(ModelOutput):
    """Sequence classification model output."""

    logits: Array = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    past_key_values: TransformerCache | None = None
    loss: Array | None = None
    aux_loss: Array | None = None


@auto_pytree
class EmbeddingOutput(ModelOutput):
    """Dense sequence embedding model output."""

    embeddings: Array = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    past_key_values: TransformerCache | None = None
    loss: Array | None = None


@auto_pytree
class Seq2SeqSequenceClassifierOutput(ModelOutput):
    """Sequence-to-sequence sequence classification output."""

    logits: Array = None
    past_key_values: TransformerCache | None = None
    decoder_hidden_states: tuple[Array] | None = None
    decoder_attentions: tuple[Array] | None = None
    cross_attentions: tuple[Array] | None = None
    encoder_last_hidden_state: Array | None = None
    encoder_hidden_states: tuple[Array] | None = None
    encoder_attentions: tuple[Array] | None = None
    loss: Array | None = None


@auto_pytree
class MultipleChoiceModelOutput(ModelOutput):
    """Multiple choice model output."""

    logits: Array = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    loss: Array | None = None


@auto_pytree
class TokenClassifierOutput(ModelOutput):
    """Per-token classification model output."""

    logits: Array = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    loss: Array | None = None


@auto_pytree
class QuestionAnsweringModelOutput(ModelOutput):
    """Extractive question answering output with start and end span logits."""

    start_logits: Array = None
    end_logits: Array = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    loss: Array | None = None


@auto_pytree
class Seq2SeqQuestionAnsweringModelOutput(ModelOutput):
    """Sequence-to-sequence extractive question answering output."""

    start_logits: Array = None
    end_logits: Array = None
    past_key_values: TransformerCache | None = None
    decoder_hidden_states: tuple[Array] | None = None
    decoder_attentions: tuple[Array] | None = None
    cross_attentions: tuple[Array] | None = None
    encoder_last_hidden_state: Array | None = None
    encoder_hidden_states: tuple[Array] | None = None
    encoder_attentions: tuple[Array] | None = None
    loss: Array | None = None


@auto_pytree
class MoeModelOutput(ModelOutput):
    """Mixture-of-Experts backbone output with router logits and auxiliary losses."""

    last_hidden_state: Array = None
    hidden_states: tuple[Array] | None = None
    past_key_values: TransformerCache | None = None
    attentions: tuple[Array] | None = None
    router_logits: tuple[Array] | None = None
    all_router_losses: tuple[Array] | None = None
    logits: Array = None
    loss: Array | None = None
    indexer_aux_loss: Array | None = None
    loop_aux_hidden_states: tuple[Array, ...] | None = None


@auto_pytree
class MoeCausalLMOutput(MaskedLMOutput):
    """Mixture-of-Experts causal language model output with routing, MTP, and indexer losses."""

    aux_loss: Array | None = None
    router_logits: tuple[Array] | None = None
    all_router_losses: tuple[Array] | None = None
    loss: Array | None = None
    mtp_logits: Array | None = None
    mtp_loss: Array | None = None
    indexer_aux_loss: Array | None = None


@auto_pytree
class VLMCausalLMOutput(ModelOutput):
    """Unified output class for Vision-Language Models (VLMs)."""

    logits: Array = None
    past_key_values: TransformerCache | None = None
    hidden_states: tuple[Array] | None = None
    last_hidden_state: Array | None = None
    last_stream_state: Array | None = None
    attentions: tuple[Array] | None = None
    image_hidden_states: Array | None = None
    video_hidden_states: Array | None = None
    rope_deltas: Array | None = None
    router_logits: tuple[Array] | None = None
    aux_loss: Array | None = None
    loss: Array | None = None
    mtp_logits: Array | None = None
    mtp_loss: Array | None = None
    indexer_aux_loss: Array | None = None
    loop_aux_hidden_states: tuple[Array, ...] | None = None


@auto_pytree
class MambaOutput(BaseModelOutput):
    """Output class for Mamba state-space models."""

    last_hidden_state: Array = None
    cache_params: list[Array] | None = None
    hidden_states: tuple[Array] | None = None
    loss: Array | None = None


@auto_pytree
class MambaCausalLMOutput(BaseModelOutput):
    """Output class for Mamba causal language models."""

    logits: Array = None
    cache_params: list[Array] | None = None
    hidden_states: tuple[Array] | None = None
    loss: Array | None = None


@auto_pytree
class CLIPTextModelOutput(ModelOutput):
    """Output class for CLIP text encoder models."""

    text_embeds: Array = None
    last_hidden_state: Array = None
    hidden_states: tuple[Array, ...] | None = None
    attentions: tuple[Array, ...] | None = None


@auto_pytree
class ImageClassifierOutput(ModelOutput):
    """Image classification output preserving legacy embedding fields in positional order."""

    text_embeds: Array = None
    last_hidden_state: Array = None
    hidden_states: tuple[Array, ...] | None = None
    attentions: tuple[Array, ...] | None = None
    logits: Array | None = None
    loss: Array | None = None


@auto_pytree
class CLIPOutput(ModelOutput):
    """Combined output class for CLIP image-text contrastive models."""

    loss: Array = None
    logits_per_image: Array = None
    logits_per_text: Array = None
    text_embeds: Array = None
    image_embeds: Array = None
    text_model_output: BaseModelOutputWithPooling = None
    vision_model_output: BaseModelOutputWithPooling = None

    def to_tuple(self) -> tuple[tp.Any]:
        """Convert to tuple, recursively converting nested text/vision model outputs."""
        return tuple(
            self[k] if k not in ["text_model_output", "vision_model_output"] else getattr(self, k).to_tuple()
            for k in self.keys()
        )


@auto_pytree
class GreedySearchOutput(ModelOutput):
    """Output class for greedy search generation."""

    sequences: Array = None


@auto_pytree
class SampleOutput(ModelOutput):
    """Output class for sampling-based generation."""

    sequences: Array = None


@auto_pytree
class BeamSearchOutput(ModelOutput):
    """Output class for beam search generation."""

    sequences: Array = None
    scores: Array = None
