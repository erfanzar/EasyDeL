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
"""Training utilities: distributed setup, unified padding, collators, and formatting helpers."""

import collections.abc
import inspect
import logging
import os
import random
import threading
import typing as tp
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from threading import current_thread

import jax
import numpy as np
from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]
from datasets.distributed import split_dataset_by_node  # pyright: ignore[reportMissingTypeStubs]
from eformer.loggings import get_logger
from eformer.pytree import auto_pytree
from grain import python as pygrain  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jaxtyping import Array
from ml_collections import ConfigDict  # pyright: ignore[reportMissingTypeStubs]
from ml_collections.config_dict import placeholder  # pyright: ignore[reportMissingTypeStubs]

from easydel.infra.utils import ProcessingClassType
from easydel.trainers._reward_sideband import is_reward_sideband
from easydel.trainers.training_utils import GENERATION_MODEL_INPUT_KEYS, SHARED_GENERATION_MODEL_INPUT_KEYS

logger = get_logger(__name__)

PROMPT_ALIGNED_LEFT_PAD_KEYS = frozenset(
    {
        "inputs_embeds",
        "position_ids",
        "token_type_ids",
        "cache_position",
        "decoder_position_ids",
        "mm_token_type_ids",
        "pixel_attention_mask",
    }
)
FLATTENABLE_MULTIMODAL_KEYS = frozenset(
    {
        "pixel_values",
        "pixel_values_videos",
        "image_grid_thw",
        "video_grid_thw",
        "image_grid_hws",
        "image_sizes",
    }
).intersection(GENERATION_MODEL_INPUT_KEYS)

_ZERO_PAD_PROMPT_ALIGNED_KEYS = frozenset(
    {
        "position_ids",
        "cache_position",
        "decoder_position_ids",
        "token_type_ids",
        "mm_token_type_ids",
        "pixel_attention_mask",
    }
)
_REWARD_REQUIRED_KEYS = frozenset(
    {"input_ids_chosen", "attention_mask_chosen", "input_ids_rejected", "attention_mask_rejected"}
)
_MISSING_PAD_TOKEN_MSG = (
    "Padding is enabled, but the tokenizer is not configured with a padding token."
    " Explicitly set `tokenizer.pad_token` "
    "(e.g. `tokenizer.pad_token = tokenizer.eos_token`)"
    " before calling the trainer."
)


def _enable_jax_preemption_service() -> None:
    """Enable JAX TPU preemption sync before distributed initialization."""
    os.environ.setdefault("JAX_ENABLE_PREEMPTION_SERVICE", "true")
    jax.config.update("jax_enable_preemption_service", True)


class JaxDistributedConfig:
    """Configuration manager for JAX distributed training (originally from EasyLM)."""

    @staticmethod
    def get_default_config(updates=None):
        """Return default :class:`ConfigDict` for JAX distributed initialization."""
        config = ConfigDict()
        config.initialize_jax_distributed = False
        config.coordinator_address = placeholder(str)
        config.num_processes = placeholder(int)
        config.process_id = placeholder(int)
        config.local_device_ids = placeholder(str)
        if updates is not None:
            config.update(ConfigDict(updates).copy_and_resolve_references())
        return config

    @classmethod
    def initialize(cls, config=None):
        """Initialize ``jax.distributed`` when ``config.initialize_jax_distributed`` is True."""
        config = cls.get_default_config(config)
        if not config.initialize_jax_distributed:
            return
        _enable_jax_preemption_service()
        if jax.distributed.is_initialized():
            logger.debug("JAX distributed already initialized; using existing setup.")
            return
        local_device_ids = (
            [int(x) for x in config.local_device_ids.split(",")] if config.local_device_ids is not None else None
        )
        try:
            jax.distributed.initialize(
                coordinator_address=config.coordinator_address,
                num_processes=config.num_processes,
                process_id=config.process_id,
                local_device_ids=local_device_ids,
            )
        except RuntimeError:
            if jax.distributed.is_initialized():
                logger.debug("JAX distributed already initialized; using existing setup.")
                return
            raise


# ---------------------------------------------------------------------------
# Unified padding & sequence helpers
# ---------------------------------------------------------------------------


def _round_to_multiple(length: int | None, multiple: int | None) -> int | None:
    """Round ``length`` up to ``multiple`` when both are set."""
    if length is not None and multiple is not None and length % multiple != 0:
        return ((length // multiple) + 1) * multiple
    return length


def _resolve_tokenizer_pad_id(tokenizer: tp.Any) -> int:
    """Extract an integer ``pad_token_id`` from a tokenizer/processor, defaulting to 0."""
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(getattr(tokenizer, "tokenizer", None), "pad_token_id", None)
    return 0 if pad_id is None else pad_id


def is_numeric_dtype(dtype: tp.Any) -> bool:
    """Return whether ``dtype`` is numeric or boolean, including ml_dtypes bf16/fp8."""
    try:
        dtype = np.dtype(dtype)
        return bool(jnp.issubdtype(dtype, jnp.number) or dtype == np.bool_)
    except TypeError:
        return False


def _pad_single_along_axis(
    tensor: np.ndarray,
    max_length: int,
    padding_value: int | float,
    axis: int,
    padding_side: str,
) -> np.ndarray:
    """Pad or truncate a single NumPy array to ``max_length`` along ``axis``."""
    if padding_side not in ("left", "right"):
        raise ValueError("padding_side must be 'left' or 'right'")
    if max_length < 0:
        raise ValueError("max_length must be nonnegative")
    axis = axis if axis >= 0 else tensor.ndim + axis
    current_length = tensor.shape[axis]
    if current_length == max_length:
        return tensor
    if current_length > max_length:
        index = [slice(None)] * tensor.ndim
        index[axis] = slice(current_length - max_length, None) if padding_side == "left" else slice(0, max_length)
        return tensor[tuple(index)]
    pad_width = [(0, 0)] * tensor.ndim
    pad_amount = max_length - current_length
    pad_width[axis] = (pad_amount, 0) if padding_side == "left" else (0, pad_amount)
    return np.pad(tensor, pad_width, mode="constant", constant_values=padding_value)


def pad_single(
    tensor: np.ndarray,
    max_length: int | None = None,
    padding_value: int = 0,
    padding_side: str = "right",
) -> np.ndarray:
    """Pad or truncate a single NumPy array along the last dimension."""
    if padding_side not in ("left", "right"):
        raise ValueError("padding_side must be 'left' or 'right'")
    if max_length is None:
        return tensor
    return _pad_single_along_axis(tensor, max_length, padding_value, axis=-1, padding_side=padding_side)


def _pad_batch(
    tensors: list[tp.Any],
    max_length: int | None,
    padding_value: int,
    padding_side: str,
    *,
    use_jax: bool,
):
    """Unified batch pad/truncate kernel backing both :func:`pad` and :func:`np_pad`."""
    if padding_side not in ("left", "right"):
        raise ValueError("padding_side must be 'left' or 'right'")
    if not tensors:
        raise ValueError("tensors must contain at least one array")
    if max_length is None:
        max_length = max(t.shape[-1] for t in tensors)
    if not isinstance(max_length, int):
        raise TypeError(f"max_length must be an int, got {type(max_length)}")
    if max_length < 0:
        raise ValueError("max_length must be nonnegative")
    output_shape = (len(tensors), *tensors[0].shape[:-1], max_length)
    if use_jax:
        output = jnp.full(output_shape, padding_value, dtype=tensors[0].dtype)
        for i, t in enumerate(tensors):
            length = min(t.shape[-1], max_length)
            src = t.shape[-1] - length if padding_side == "left" else 0
            dst = max_length - length if padding_side == "left" else 0
            output = output.at[i, ..., dst : dst + length].set(t[..., src : src + length])
        return output
    output = np.full(output_shape, padding_value, dtype=tensors[0].dtype)
    for i, t in enumerate(tensors):
        length = min(t.shape[-1], max_length)
        src = t.shape[-1] - length if padding_side == "left" else 0
        dst = max_length - length if padding_side == "left" else 0
        output[i, ..., dst : dst + length] = t[..., src : src + length]
    return output


def pad(
    tensors: list[jnp.ndarray],
    max_length: int | None,
    padding_value: int = 0,
    padding_side: str = "right",
) -> jnp.ndarray:
    """Pad or truncate a list of JAX arrays along the last axis and stack on axis 0."""
    return _pad_batch(tensors, max_length, padding_value, padding_side, use_jax=True)


def np_pad(
    tensors: list[np.ndarray],
    max_length: int | None,
    padding_value: int = 0,
    padding_side: str = "right",
) -> np.ndarray:
    """Pad or truncate a list of NumPy arrays along the last axis and stack on axis 0."""
    return _pad_batch(tensors, max_length, padding_value, padding_side, use_jax=False)


def pad_to_length(
    tensor: Array,
    length: int,
    pad_value: int | float,
    axis: int = -1,
) -> Array:
    """Right-pad or truncate a JAX array to ``length`` along ``axis``."""
    if not -tensor.ndim <= axis < tensor.ndim:
        raise ValueError(f"axis {axis} is out of bounds for a tensor of rank {tensor.ndim}")
    axis %= tensor.ndim
    if tensor.shape[axis] >= length:
        index = tuple(slice(0, length) if dim == axis else slice(None) for dim in range(tensor.ndim))
        return tensor[index]
    pad_size = list(tensor.shape)
    pad_size[axis] = length - tensor.shape[axis]
    return jax.numpy.concatenate([tensor, jax.numpy.full(pad_size, pad_value, dtype=tensor.dtype)], axis=axis)


def pad_sequence(
    sequences,
    batch_first=False,
    padding_value=0,
    max_len: int | None = None,
):
    """Pad a list of 1-D sequences to uniform length (right-padded when ``batch_first=True``, else left-padded)."""
    flat = [jnp.asarray(seq).reshape(-1) for seq in sequences]
    target_dtype = jnp.result_type(*flat) if flat else jnp.int32
    typed = [seq.astype(target_dtype) for seq in flat]
    return pad(typed, max_len, padding_value=padding_value, padding_side="right" if batch_first else "left")


def shift_and_pad(mask, *tensors):
    """Roll each row so its first non-zero mask position aligns at index 0."""
    mask_is_jax = isinstance(mask, jax.Array)
    mask_np = np.asarray(jax.device_get(mask)) if mask_is_jax else mask
    out_mask = mask
    out_tensors = list(tensors)

    for i in range(mask_np.shape[0]):
        nonzero = np.nonzero(mask_np[i])[0]
        if nonzero.size == 0:
            continue
        first_one_idx = int(nonzero[0].item())
        if first_one_idx == 0:
            continue
        if mask_is_jax:
            out_mask = out_mask.at[i].set(jnp.roll(out_mask[i], shift=-first_one_idx, axis=0))
        else:
            out_mask[i] = np.roll(out_mask[i], shift=-first_one_idx, axis=0)
        for t_idx, tensor in enumerate(out_tensors):
            if isinstance(tensor, jax.Array):
                out_tensors[t_idx] = tensor.at[i].set(jnp.roll(tensor[i], shift=-first_one_idx, axis=0))
            else:
                tensor[i] = np.roll(tensor[i], shift=-first_one_idx, axis=0)

    return out_mask if not out_tensors else (out_mask, *out_tensors)


def tolist(x):
    """Convert a list, NumPy array, JAX array, or tensor exposing ``.numpy()`` to a Python list."""
    if isinstance(x, list):
        return x
    if hasattr(x, "numpy"):
        x = x.numpy()
    return x.tolist()


def _collate_batch(examples, processing_class, pad_to_multiple_of: int | None = None):
    """Collate a list of 1-D token sequences into a padded JAX batch respecting ``padding_side``."""
    if isinstance(examples[0], list | tuple):
        examples = [jnp.array(e, dtype=jnp.int64) for e in examples]

    length_of_first = len(examples[0])
    if all(len(x) == length_of_first for x in examples) and (
        pad_to_multiple_of is None or length_of_first % pad_to_multiple_of == 0
    ):
        return jnp.stack(examples, axis=0)

    pad_token = getattr(processing_class, "pad_token", None) or getattr(processing_class, "_pad_token", None)
    pad_token_id = getattr(processing_class, "pad_token_id", None)
    if (pad_token is None and pad_token_id is None) or pad_token_id is None:
        raise ValueError(
            "You are attempting to pad samples but the processing_class you are using"
            f" ({processing_class.__class__.__name__}) does not have a pad token."
        )

    max_length = _round_to_multiple(max(len(x) for x in examples), pad_to_multiple_of)
    padding_side = getattr(processing_class, "padding_side", "right")
    return pad(examples, max_length, padding_value=pad_token_id, padding_side=padding_side)


def _attach_tools_sidechannel(
    batch: dict[str, tp.Any],
    features: list[dict[str, tp.Any]] | dict[str, tp.Any],
) -> dict[str, tp.Any]:
    """Preserve per-example ``tools`` schemas through collation when present."""
    if isinstance(features, dict):
        tools = features.get("tools")
        if tools is not None:
            batch["tools"] = tools
        return batch
    if features:
        tools = [feature.get("tools") for feature in features]
        if any(tool is not None for tool in tools):
            batch["tools"] = tools
    return batch


# ---------------------------------------------------------------------------
# Constant-length packing & completion-only collator
# ---------------------------------------------------------------------------


def create_prompt_creator(processing_class):
    """Create a formatting function mapping ``conversation`` input/output pairs via chat template."""
    formatter = conversations_formatting_function(processing_class, messages_field="conversation")

    def _pc(sample):
        return formatter(
            {
                "conversation": [
                    {"role": "user", "content": sample["conversation"][0]["input"]},
                    {"role": "assistant", "content": sample["conversation"][0]["output"]},
                ]
            }
        )

    return _pc


def create_constant_length_dataset(
    processing_class,
    dataset,
    dataset_text_field: str | None = None,
    formatting_func: tp.Callable | None = None,
    infinite: bool = False,
    seq_length: int = 1024,
    num_of_sequences: int = 1024,
    chars_per_token: float = 3.6,
    eos_token_id: int = 0,
    shuffle: bool = True,
    append_concat_token: bool = True,
    add_special_tokens: bool = True,
) -> tp.Callable[[], collections.abc.Iterator[dict[str, jnp.ndarray]]]:
    """Create a generator yielding fixed-length packed ``input_ids``/``attention_mask`` JAX chunks."""
    if processing_class.eos_token_id is None:
        warnings.warn(
            "The passed processing_class does not have an EOS token. We will use the passed eos_token_id instead which "
            f"corresponds to {eos_token_id}. If this is not the correct EOS token, "
            "make sure to pass the correct eos_token_id.",
            stacklevel=1,
        )

    concat_token_id = processing_class.eos_token_id if processing_class.eos_token_id is not None else eos_token_id
    max_buffer_size = seq_length * chars_per_token * num_of_sequences

    if dataset_text_field is not None and formatting_func is not None:
        warnings.warn(
            "Only one of `dataset_text_field` and `formatting_func` should be provided. "
            "Ignoring `dataset_text_field` and using `formatting_func`.",
            stacklevel=1,
        )

    if formatting_func is not None:
        try:
            sig = inspect.signature(formatting_func)
            pos = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            req = [p for p in pos if p.default is inspect.Parameter.empty]
            has_var = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
            if len(req) > 1 or (len(pos) > 1 and not has_var):
                warnings.warn(
                    "The passed formatting_func has more than one argument. Usually that "
                    "function should have a single argument `example` which corresponds "
                    "to the dictionary returned by each element of the dataset. Make sure you know what you are doing.",
                    stacklevel=1,
                )
        except (TypeError, ValueError):
            pass
    elif dataset_text_field is not None:
        formatting_func = lambda x: x[dataset_text_field]  # noqa
    else:
        raise ValueError("Either `dataset_text_field` or `formatting_func` should be provided.")

    def constant_length_generator() -> collections.abc.Iterator[dict[str, jnp.ndarray]]:
        iterator = iter(dataset)
        more_examples = True
        epoch_has_examples = False
        epoch_reset_occurred = False
        tokens_since_last_reset = 0
        pending_token_ids: list[int] = []
        pending_attention_masks: list[int] = []

        while more_examples:
            buffer, buffer_len = [], 0
            while buffer_len < max_buffer_size:
                try:
                    example = next(iterator)
                    epoch_has_examples = True
                    prompt = formatting_func(example)
                    if isinstance(prompt, list):
                        prompt = "".join(prompt)
                    buffer.append(prompt)
                    buffer_len += len(prompt)
                except StopIteration:
                    if infinite:
                        if not epoch_has_examples:
                            return
                        iterator = iter(dataset)
                        epoch_has_examples = False
                        epoch_reset_occurred = True
                        warnings.warn("The dataset reached end and the iterator is reset to the start.", stacklevel=1)
                        if buffer:
                            break
                    else:
                        more_examples = False
                        break

            if not buffer:
                return
            if shuffle:
                random.shuffle(buffer)

            tokens = processing_class(text=buffer, add_special_tokens=add_special_tokens, truncation=False)
            all_token_ids = pending_token_ids
            all_attention_masks = pending_attention_masks
            new_tokens = 0
            for tok_ids, attn_mask in zip(tokens["input_ids"], tokens["attention_mask"], strict=False):
                if append_concat_token:
                    tok_ids = [*tok_ids, concat_token_id]
                    attn_mask = [*attn_mask, 1]
                all_token_ids.extend(tok_ids)
                all_attention_masks.extend(attn_mask)
                new_tokens += len(tok_ids)

            tokens_since_last_reset += new_tokens
            if epoch_reset_occurred:
                if tokens_since_last_reset == 0:
                    return
                tokens_since_last_reset = 0
                epoch_reset_occurred = False

            examples, examples_masks = [], []
            for i in range(0, len(all_token_ids), seq_length):
                chunk_ids = all_token_ids[i : i + seq_length]
                if len(chunk_ids) == seq_length:
                    examples.append(chunk_ids)
                    examples_masks.append(all_attention_masks[i : i + seq_length])

            packed_len = len(examples) * seq_length
            pending_token_ids = all_token_ids[packed_len:]
            pending_attention_masks = all_attention_masks[packed_len:]

            if shuffle and examples:
                combined = list(zip(examples, examples_masks, strict=False))
                random.shuffle(combined)
                examples, examples_masks = zip(*combined, strict=False)

            for ex_ids, ex_mask in zip(examples, examples_masks, strict=False):
                yield {
                    "input_ids": jnp.asarray(ex_ids, dtype="i4"),
                    "attention_mask": jnp.asarray(ex_mask, dtype="i4"),
                }

    return constant_length_generator


class DataCollatorForCompletionOnlyLM:
    """Data collator masking prompt/instruction tokens so loss is computed on completions only."""

    def __init__(
        self,
        processing_class: tp.Union[str, "PreTrainedTokenizerBase"],  # type:ignore #noqa
        response_template: str | list[int],
        instruction_template: str | list[int] | None = None,
        *args,
        mlm: bool = False,
        ignore_index: int = -100,
        **kwargs,
    ):
        del args, kwargs
        from transformers import AutoTokenizer

        if isinstance(processing_class, str):
            processing_class = AutoTokenizer.from_pretrained(processing_class)
        self.processing_class = processing_class
        self.mlm = mlm
        self.instruction_template = instruction_template
        self.instruction_token_ids = (
            processing_class.encode(instruction_template, add_special_tokens=False)
            if isinstance(instruction_template, str)
            else instruction_template
        )
        self.response_template = response_template
        self.response_token_ids = (
            processing_class.encode(response_template, add_special_tokens=False)
            if isinstance(response_template, str)
            else response_template
        )
        if not mlm and instruction_template and processing_class.pad_token_id == processing_class.eos_token_id:
            warnings.warn(
                "The pad_token_id and eos_token_id values of this processing_class are identical. "
                "If you are planning for multi-turn training, "
                "it can result in the model continuously generating questions and answers without eos token. "
                "To avoid this, set the pad_token_id to a different value.",
                stacklevel=1,
            )
        self.ignore_index = ignore_index

    def _whole_word_mask(self, input_tokens: list[str], max_predictions=512):
        """Create a whole-word binary mask (~15%) for BERT-style MLM."""
        from transformers import BertTokenizer, BertTokenizerFast

        if not isinstance(self.processing_class, BertTokenizer | BertTokenizerFast):
            warnings.warn(
                "DataCollatorForWholeWordMask is only suitable for BertTokenizer-like tokenizers. "
                "Please refer to the documentation for more information.",
                stacklevel=1,
            )
        cand_indexes: list[list[int]] = []
        for i, token in enumerate(input_tokens):
            if token in ("[CLS]", "[SEP]"):
                continue
            if cand_indexes and token.startswith("##"):
                cand_indexes[-1].append(i)
            else:
                cand_indexes.append([i])
        random.shuffle(cand_indexes)
        num_to_predict = min(max_predictions, max(1, round(len(input_tokens) * 0.15)))
        masked_lms: list[int] = []
        covered: set[int] = set()
        for index_set in cand_indexes:
            if len(masked_lms) >= num_to_predict:
                break
            if len(masked_lms) + len(index_set) > num_to_predict or any(idx in covered for idx in index_set):
                continue
            covered.update(index_set)
            masked_lms.extend(index_set)
        if len(covered) != len(masked_lms):
            raise ValueError("Length of covered_indexes is not equal to length of masked_lms.")
        return [1 if i in covered else 0 for i in range(len(input_tokens))]

    def jax_mask_tokens(
        self,
        inputs: tp.Any,
        special_tokens_mask: tp.Any | None = None,
        mask_labels: tp.Any | None = None,
    ) -> tuple[tp.Any, tp.Any]:
        """Apply BERT 80/10/10 MLM masking and return ``(inputs, labels)`` NumPy arrays."""
        inputs = np.array(inputs)
        labels = np.copy(inputs)
        prob_matrix = np.full(labels.shape, 0.15) if mask_labels is None else np.asarray(mask_labels).astype(np.float64)
        if special_tokens_mask is None:
            special_tokens_mask = np.array(
                [
                    self.processing_class.get_special_tokens_mask(val, already_has_special_tokens=True)
                    for val in labels.tolist()
                ],
                dtype=bool,
            )
        else:
            special_tokens_mask = np.asarray(special_tokens_mask).astype(bool)

        prob_matrix[special_tokens_mask] = 0
        masked = np.random.binomial(1, prob_matrix, size=prob_matrix.shape).astype(bool)  # noqa
        labels[~masked] = self.ignore_index
        replaced = np.random.binomial(1, 0.8, size=labels.shape).astype(bool) & masked  # noqa
        inputs[replaced] = self.processing_class.mask_token_id
        random_mask = np.random.binomial(1, 0.5, size=labels.shape).astype(bool) & masked & ~replaced  # noqa
        inputs[random_mask] = np.random.randint(  # noqa
            low=0, high=len(self.processing_class), size=np.count_nonzero(random_mask), dtype=np.int64
        )
        return inputs, labels

    def jax_call(self, examples: list[list[int] | tp.Any | dict[str, tp.Any]]) -> dict[str, tp.Any]:
        """Collate causal-LM or whole-word-MLM examples into JAX ``input_ids``, ``attention_mask``, ``labels``."""
        if isinstance(examples[0], collections.abc.Mapping):
            input_ids = [e["input_ids"] for e in examples]
        else:
            input_ids = examples
            examples = [{"input_ids": e} for e in examples]

        batch_input = _collate_batch(input_ids, self.processing_class)
        left_pad = getattr(self.processing_class, "padding_side", "right") == "left"
        seq_len = batch_input.shape[1]

        if not self.mlm:
            inputs_np = np.array(batch_input)
            valid = np.zeros(inputs_np.shape, dtype=bool)
            for row, ids in enumerate(input_ids):
                n = len(ids)
                if n:
                    start = seq_len - n if left_pad else 0
                    valid[row, start : start + n] = np.asarray(examples[row].get("attention_mask", [1] * n), dtype=bool)
            return {
                "input_ids": jnp.asarray(inputs_np),
                "attention_mask": jnp.asarray(valid.astype(np.int32)),
                "labels": jnp.asarray(np.where(valid, inputs_np, self.ignore_index)),
            }

        batch_mask = np.zeros(batch_input.shape, dtype=bool)
        attention_mask = np.zeros(batch_input.shape, dtype=np.int32)
        for row, e in enumerate(examples):
            ref_tokens = [self.processing_class._convert_id_to_token(ida) for ida in tolist(e["input_ids"])]
            if "chinese_ref" in e:
                ref_pos = set(tolist(e["chinese_ref"]))
                ref_tokens = [f"##{tok}" if idx in ref_pos else tok for idx, tok in enumerate(ref_tokens)]
            mask = self._whole_word_mask(ref_tokens)
            n = len(mask)
            if n:
                start = seq_len - n if left_pad else 0
                token_mask = np.asarray(e.get("attention_mask", [1] * n), dtype=bool)
                attention_mask[row, start : start + n] = token_mask.astype(np.int32)
                batch_mask[row, start : start + n] = np.asarray(mask, dtype=bool) & token_mask
        inputs, labels = self.jax_mask_tokens(batch_input, mask_labels=batch_mask)
        return {
            "input_ids": jnp.asarray(inputs),
            "attention_mask": jnp.asarray(attention_mask),
            "labels": jnp.asarray(labels),
        }

    def _warn_missing_key(self, kind: str, template: tp.Any, row_ids: np.ndarray) -> None:
        warnings.warn(
            f"Could not find {kind} key `{template}` in the "
            f"following instance: {self.processing_class.decode(row_ids)} "
            "This instance will be ignored in loss calculation. "
            "Note, if this happens often, consider increasing the `max_seq_length`.",
            stacklevel=2,
        )

    def __call__(self, examples: list[list[int] | tp.Any | dict[str, tp.Any]]) -> dict[str, tp.Any]:
        """Collate examples and mask non-completion labels to ``ignore_index``."""
        batch = {key: np.array(value) for key, value in self.jax_call(examples).items()}
        template_ids = np.full(batch["input_ids"].shape, self.ignore_index, dtype=batch["input_ids"].dtype)
        left_pad = getattr(self.processing_class, "padding_side", "right") == "left"
        for row, example in enumerate(examples):
            ids = example["input_ids"] if isinstance(example, collections.abc.Mapping) else example
            n = len(ids)
            if n:
                start = template_ids.shape[1] - n if left_pad else 0
                template_ids[row, start : start + n] = ids

        resp_len = len(self.response_token_ids)
        if self.instruction_template is None:
            for i in range(len(examples)):
                start_idx = None
                if resp_len > 0:
                    for idx in np.where(template_ids[i] == self.response_token_ids[0])[0]:
                        if self.response_token_ids == template_ids[i][idx : idx + resp_len].tolist():
                            start_idx = idx
                if start_idx is None:
                    self._warn_missing_key("response", self.response_template, batch["input_ids"][i])
                    batch["labels"][i, :] = self.ignore_index
                else:
                    batch["labels"][i, : start_idx + resp_len] = self.ignore_index
        else:
            human_token_ids = self.instruction_token_ids
            if human_token_ids is None:
                raise RuntimeError("instruction_token_ids must not be None when using instruction_template")
            inst_len = len(human_token_ids)
            for i in range(len(examples)):
                row_tokens = template_ids[i].tolist()
                seq_len = len(row_tokens)
                has_resp = resp_len > 0 and any(
                    row_tokens[idx : idx + resp_len] == self.response_token_ids for idx in range(seq_len - resp_len + 1)
                )
                has_inst = inst_len > 0 and any(
                    row_tokens[idx : idx + inst_len] == human_token_ids for idx in range(seq_len - inst_len + 1)
                )
                if not has_resp:
                    self._warn_missing_key("response", self.response_template, batch["input_ids"][i])
                    batch["labels"][i, :] = self.ignore_index
                    continue
                if not has_inst:
                    self._warn_missing_key("instruction", self.instruction_template, batch["input_ids"][i])
                    batch["labels"][i, :] = self.ignore_index
                    continue
                in_response = False
                pos = 0
                while pos < seq_len:
                    if not in_response:
                        if pos + resp_len <= seq_len and row_tokens[pos : pos + resp_len] == self.response_token_ids:
                            batch["labels"][i, pos : pos + resp_len] = self.ignore_index
                            pos += resp_len
                            in_response = True
                        else:
                            batch["labels"][i, pos] = self.ignore_index
                            pos += 1
                    elif pos + inst_len <= seq_len and row_tokens[pos : pos + inst_len] == human_token_ids:
                        batch["labels"][i, pos : pos + inst_len] = self.ignore_index
                        pos += inst_len
                        in_response = False
                    else:
                        pos += 1

        batch = {key: jnp.asarray(value) for key, value in batch.items()}
        if isinstance(examples[0], collections.abc.Mapping):
            _attach_tools_sidechannel(batch, examples)  # type: ignore[arg-type]
        return batch


# ---------------------------------------------------------------------------
# Shared multimodal / prompt-aligned helpers + UnifiedCollator
# ---------------------------------------------------------------------------


def _collate_vision_tensors_jax(arrays: list[jnp.ndarray], pad_value: float | int = 0.0) -> jnp.ndarray:
    """Stack vision tensors, right-padding spatial axes to batch max when shapes vary."""
    if all(arr.shape == arrays[0].shape for arr in arrays):
        return jnp.stack(arrays, axis=0)
    ndim = arrays[0].ndim
    if not all(arr.ndim == ndim for arr in arrays):
        raise ValueError(f"Cannot collate vision tensors with mismatched ranks: {[arr.shape for arr in arrays]}")
    max_shape = tuple(max(arr.shape[dim] for arr in arrays) for dim in range(ndim))
    padded = []
    for arr in arrays:
        pad_width = [(0, max_shape[dim] - arr.shape[dim]) for dim in range(ndim)]
        if any(after > 0 for _, after in pad_width):
            arr = jnp.pad(arr, pad_width, mode="constant", constant_values=pad_value)
        padded.append(arr)
    return jnp.stack(padded, axis=0)


def _strip_matching_prompt_prefix_np(
    valid_ids: np.ndarray,
    feature: dict[str, tp.Any],
    *,
    is_encoder_decoder: bool | None,
) -> np.ndarray:
    """Strip an explicit prompt-token prefix from ``valid_ids`` when present."""
    if is_encoder_decoder or "prompt_input_ids" not in feature:
        return valid_ids
    prompt_ids = np.asarray(feature["prompt_input_ids"])
    prompt_mask = feature.get("prompt_attention_mask")
    prompt_valid = prompt_ids[np.asarray(prompt_mask, dtype=bool)] if prompt_mask is not None else prompt_ids
    if (
        prompt_valid.size > 0
        and valid_ids.size >= prompt_valid.size
        and np.array_equal(valid_ids[: prompt_valid.size], prompt_valid)
    ):
        return valid_ids[prompt_valid.size :]
    return valid_ids


def _collect_present_feature_keys(features: list[dict[str, tp.Any]]) -> list[str]:
    """Collect the ordered union of keys present across a batch of feature dicts."""
    ordered_keys: dict[str, None] = {}
    for feature in features:
        for key in feature.keys():
            ordered_keys.setdefault(key, None)
    return list(ordered_keys.keys())


def _prompt_aligned_padding_axis(key: str, array: np.ndarray, prompt_length: int) -> int | None:
    """Return the sequence axis for prompt-aligned auxiliary tensors."""
    if array.ndim == 0:
        return None
    if key == "inputs_embeds":
        return 0 if array.ndim >= 2 and array.shape[0] == prompt_length else None
    return -1 if array.shape[-1] == prompt_length else None


def _prompt_aligned_padding_value(key: str, array: np.ndarray, pad_token_id: int) -> int | float:
    """Choose a model-consistent padding value for prompt-aligned auxiliary tensors."""
    if key in _ZERO_PAD_PROMPT_ALIGNED_KEYS:
        return np.array(0, dtype=array.dtype).item()
    if jnp.issubdtype(array.dtype, jnp.floating):
        return np.array(0.0, dtype=array.dtype).item()
    return np.array(pad_token_id, dtype=array.dtype).item()


def _maybe_left_pad_prompt_aligned_array(
    key: str,
    array: np.ndarray,
    prompt_length: int,
    max_prompt_length: int,
    *,
    pad_token_id: int,
) -> np.ndarray:
    """Left-pad prompt-aligned auxiliary arrays to ``max_prompt_length``."""
    if key not in PROMPT_ALIGNED_LEFT_PAD_KEYS:
        return array
    pad_axis = _prompt_aligned_padding_axis(key, array, prompt_length)
    if pad_axis is None:
        return array
    return _pad_single_along_axis(
        array, max_prompt_length, _prompt_aligned_padding_value(key, array, pad_token_id), pad_axis, "left"
    )


def _stack_prompt_aligned_arrays(key: str, arrays: list[np.ndarray]) -> jnp.ndarray:
    """Stack per-example prompt-aligned arrays while preserving model-expected axes."""
    if key in SHARED_GENERATION_MODEL_INPUT_KEYS:
        first = np.asarray(arrays[0])
        if not all(np.array_equal(np.asarray(array), first) for array in arrays[1:]):
            raise ValueError(f"GRPO batches require a single shared value for `{key}` across the batch.")
        return jnp.asarray(first)

    jax_arrays = [jnp.asarray(array) for array in arrays]
    first = jax_arrays[0]
    if (
        key == "position_ids"
        and first.ndim >= 2
        and first.shape[0] == 3
        and all(a.shape == first.shape for a in jax_arrays)
    ):
        return jnp.stack(jax_arrays, axis=1)
    if first.ndim >= 1 and first.shape[0] == 1 and all(a.shape == first.shape for a in jax_arrays):
        return jnp.concatenate(jax_arrays, axis=0)
    return jnp.stack(jax_arrays, axis=0)


def _normalize_flattenable_multimodal_array(key: str, array: np.ndarray) -> np.ndarray:
    """Normalize multimodal arrays so prompts with multiple items can concatenate cleanly."""
    if key in {"image_grid_thw", "video_grid_thw"} and array.ndim == 1 and array.shape[0] == 3:
        return array[None, :]
    if key in {"image_grid_hws", "image_sizes"} and array.ndim == 1 and array.shape[0] == 2:
        return array[None, :]
    if key == "pixel_values" and array.ndim == 3:
        return array[None, ...]
    if key == "pixel_values_videos" and array.ndim == 4:
        return array[None, ...]
    return array


def _first_element_equals(seq: tp.Any, target: int) -> bool:
    """Return True when a possibly nested sequence has a first scalar equal to ``target``."""
    cur = seq
    while isinstance(cur, (list, tuple)):
        if not cur:
            return False
        cur = cur[0]
    arr = np.asarray(cur)
    return arr.size > 0 and int(arr.reshape(-1)[0]) == target


def _resolve_reward_target_length(
    padding: bool | str,
    max_length: int | None,
    longest: int | None,
    pad_to_multiple_of: int | None,
) -> int | None:
    padding_val = padding.value if hasattr(padding, "value") else padding
    if padding_val not in (True, False, "max_length", "longest", "do_not_pad"):
        raise ValueError(f"Unsupported padding strategy: {padding!r}")
    if padding_val is False or padding_val == "do_not_pad":
        return None
    if padding_val == "max_length":
        target = max_length if max_length is not None else longest
    else:
        target = (
            min(longest, max_length) if (longest is not None and max_length is not None) else (longest or max_length)
        )
    return _round_to_multiple(target, pad_to_multiple_of)


def _pad_or_truncate_right(arr, target_len: int | None, pad_value: int, truncation_mode: str, *, use_jax: bool):
    if target_len is None:
        return arr
    if arr.shape[-1] > target_len:
        arr = arr[..., arr.shape[-1] - target_len :] if truncation_mode == "keep_end" else arr[..., :target_len]
    if arr.shape[-1] < target_len:
        pad_width = [(0, 0)] * (arr.ndim - 1) + [(0, target_len - arr.shape[-1])]
        arr = (jnp.pad if use_jax else np.pad)(arr, pad_width, constant_values=pad_value)
    return arr


def _collate_reward(
    features: list[dict[str, tp.Any]] | dict[str, tp.Any],
    *,
    batched: bool,
    tokenizer: tp.Any,
    padding: bool | str,
    max_length: int | None,
    truncation_mode: str,
    pad_to_multiple_of: int | None,
) -> dict[str, tp.Any]:
    if batched and not features:
        return {}
    rows = tp.cast(list[dict[str, tp.Any]], features) if batched else [tp.cast(dict[str, tp.Any], features)]
    for feature in rows:
        if _REWARD_REQUIRED_KEYS.difference(feature.keys()):
            raise ValueError(
                "The features should include `input_ids_chosen`, `attention_mask_chosen`, "
                "`input_ids_rejected` and `attention_mask_rejected`"
            )

    pad_token_id = _resolve_tokenizer_pad_id(tokenizer)
    asarray = jnp.asarray if batched else np.asarray
    int_dtype = jnp.int32 if batched else np.int32
    flt_dtype = jnp.float32 if batched else np.float32

    raw_cols = {k: [asarray(r[k]) for r in rows] for k in _REWARD_REQUIRED_KEYS}
    longest = max(x.shape[-1] for x in raw_cols["input_ids_chosen"] + raw_cols["input_ids_rejected"])
    target_len = _resolve_reward_target_length(padding, max_length, longest, pad_to_multiple_of)

    batch: dict[str, tp.Any] = {}
    for key, pval in (
        ("input_ids_chosen", pad_token_id),
        ("attention_mask_chosen", 0),
        ("input_ids_rejected", pad_token_id),
        ("attention_mask_rejected", 0),
    ):
        padded = [_pad_or_truncate_right(x, target_len, pval, truncation_mode, use_jax=batched) for x in raw_cols[key]]
        batch[key] = (jnp.stack(padded, axis=0) if batched else padded[0]).astype(int_dtype)

    if "margin" in rows[0]:
        batch["margin"] = asarray([r["margin"] for r in rows] if batched else rows[0]["margin"], dtype=flt_dtype)
    return _attach_tools_sidechannel(batch, features)


def _extract_preference_prompt(feature: dict[str, tp.Any], *, use_jax: bool):
    asarray = jnp.asarray if use_jax else np.asarray
    ones_like = jnp.ones_like if use_jax else np.ones_like
    ids = asarray(feature["prompt_input_ids"])
    mask = feature.get("prompt_attention_mask")
    return ids, ones_like(ids) if mask is None else asarray(mask)


def _extract_preference_completion(
    feature: dict[str, tp.Any],
    prefix: str,
    *,
    label_pad_token_id: int,
    is_encoder_decoder: bool | None,
    use_jax: bool,
):
    input_ids_np = np.asarray(feature[f"{prefix}_input_ids"])
    orig_len = int(input_ids_np.shape[-1])
    mask = feature.get(f"{prefix}_attention_mask")
    mask_np = np.ones_like(input_ids_np) if mask is None else np.asarray(mask)
    raw_loss_mask = feature.get(f"{prefix}_loss_mask")
    loss_mask_np = None if raw_loss_mask is None else np.asarray(raw_loss_mask)
    labels = feature.get(f"{prefix}_labels")
    if labels is not None:
        comp_tokens = np.asarray(labels) != label_pad_token_id
        input_ids_np = input_ids_np[comp_tokens]
        mask_np = mask_np[comp_tokens]
        valid_bool = mask_np.astype(bool)
        valid_ids = input_ids_np[valid_bool]
        if loss_mask_np is not None:
            if int(loss_mask_np.shape[-1]) == orig_len:
                loss_mask_np = loss_mask_np[comp_tokens][valid_bool]
            elif int(loss_mask_np.shape[-1]) != int(valid_ids.shape[-1]):
                loss_mask_np = loss_mask_np[..., : int(valid_ids.shape[-1])]
    else:
        valid_bool = mask_np.astype(bool)
        masked_ids = input_ids_np[valid_bool]
        valid_ids = _strip_matching_prompt_prefix_np(
            masked_ids, feature, is_encoder_decoder=is_encoder_decoder
        )
        if loss_mask_np is not None:
            prefix_stripped = int(masked_ids.shape[-1]) - int(valid_ids.shape[-1])
            if int(loss_mask_np.shape[-1]) == orig_len:
                loss_mask_np = loss_mask_np[valid_bool][prefix_stripped:]
            elif int(loss_mask_np.shape[-1]) == int(masked_ids.shape[-1]):
                loss_mask_np = loss_mask_np[prefix_stripped:]
            elif int(loss_mask_np.shape[-1]) != int(valid_ids.shape[-1]):
                loss_mask_np = loss_mask_np[..., : int(valid_ids.shape[-1])]
    if use_jax:
        out_ids = jnp.asarray(valid_ids)
        out_mask = jnp.ones_like(out_ids, dtype=jnp.asarray(mask_np).dtype)
        out_lm = None if loss_mask_np is None else jnp.asarray(loss_mask_np)
        return out_ids, out_mask, out_lm
    out_mask = np.ones_like(valid_ids, dtype=mask_np.dtype)
    return valid_ids, out_mask, loss_mask_np


def _collate_preference(
    features: list[dict[str, tp.Any]] | dict[str, tp.Any],
    *,
    batched: bool,
    max_prompt_length: int | None,
    max_completion_length: int | None,
    pad_token_id: int,
    label_pad_token_id: int,
    is_encoder_decoder: bool | None,
    pad_to_multiple_of: int | None,
) -> dict[str, tp.Any]:
    rows = tp.cast(list[dict[str, tp.Any]], features) if batched else [tp.cast(dict[str, tp.Any], features)]
    prompts = [_extract_preference_prompt(f, use_jax=batched) for f in rows]
    chosen = [
        _extract_preference_completion(
            f, "chosen", label_pad_token_id=label_pad_token_id, is_encoder_decoder=is_encoder_decoder, use_jax=batched
        )
        for f in rows
    ]
    rejected = [
        _extract_preference_completion(
            f, "rejected", label_pad_token_id=label_pad_token_id, is_encoder_decoder=is_encoder_decoder, use_jax=batched
        )
        for f in rows
    ]

    p_ids, p_mask = [x[0] for x in prompts], [x[1] for x in prompts]
    c_ids, c_mask, c_lm = [x[0] for x in chosen], [x[1] for x in chosen], [x[2] for x in chosen]
    r_ids, r_mask, r_lm = [x[0] for x in rejected], [x[1] for x in rejected], [x[2] for x in rejected]

    prompt_len = _round_to_multiple(
        max_prompt_length if max_prompt_length is not None else max(int(t.shape[-1]) for t in p_ids),
        pad_to_multiple_of,
    )
    comp_len = _round_to_multiple(
        max_completion_length if max_completion_length is not None else max(int(t.shape[-1]) for t in (*c_ids, *r_ids)),
        pad_to_multiple_of,
    )

    def _apply_pad(seq_list, length, pval, side="right"):
        if batched:
            return pad(seq_list, length, padding_value=pval, padding_side=side)
        return pad_single(seq_list[0], length, padding_value=pval, padding_side=side)

    output: dict[str, tp.Any] = {
        "prompt_input_ids": _apply_pad(p_ids, prompt_len, pad_token_id, "left"),
        "prompt_attention_mask": _apply_pad(p_mask, prompt_len, 0, "left"),
        "chosen_input_ids": _apply_pad(c_ids, comp_len, pad_token_id),
        "chosen_attention_mask": _apply_pad(c_mask, comp_len, 0),
        "rejected_input_ids": _apply_pad(r_ids, comp_len, pad_token_id),
        "rejected_attention_mask": _apply_pad(r_mask, comp_len, 0),
    }
    if any(m is not None for m in c_lm):
        c_lm_filled = [m if m is not None else fallback for m, fallback in zip(c_lm, c_mask, strict=True)]
        output["chosen_loss_mask"] = _apply_pad(c_lm_filled, comp_len, 0)
    if any(m is not None for m in r_lm):
        r_lm_filled = [m if m is not None else fallback for m, fallback in zip(r_lm, r_mask, strict=True)]
        output["rejected_loss_mask"] = _apply_pad(r_lm_filled, comp_len, 0)

    first = rows[0]
    for key, pad_val in (("pixel_values", 0.0), ("pixel_attention_mask", 0), ("image_grid_thw", 0)):
        if key in first:
            output[key] = (
                _collate_vision_tensors_jax([jnp.array(f[key]) for f in rows], pad_value=pad_val)
                if batched
                else np.array(first[key])
            )
    if "image_sizes" in first:
        output["image_sizes"] = (
            jnp.array([f["image_sizes"] for f in rows]) if batched else np.array(first["image_sizes"])
        )

    ref_c = next((k for k in ("ref_chosen_logps", "reference_chosen_log_probs") if k in first), None)
    ref_r = next((k for k in ("ref_rejected_logps", "reference_rejected_log_probs") if k in first), None)
    if ref_c is not None and ref_r is not None:
        if batched:
            output["ref_chosen_logps"] = jnp.array([f[ref_c] for f in rows])
            output["ref_rejected_logps"] = jnp.array([f[ref_r] for f in rows])
        else:
            output["ref_chosen_logps"] = np.array(first[ref_c])
            output["ref_rejected_logps"] = np.array(first[ref_r])

    return _attach_tools_sidechannel(output, features)


def _collate_bco(
    features: list[dict[str, tp.Any]] | dict[str, tp.Any],
    *,
    batched: bool,
    max_prompt_length: int,
    max_completion_length: int,
    pad_token_id: int,
    label_pad_token_id: int,
    is_encoder_decoder: bool,
) -> dict[str, tp.Any]:
    rows = tp.cast(list[dict[str, tp.Any]], features) if batched else [tp.cast(dict[str, tp.Any], features)]
    comp_len = max_completion_length if is_encoder_decoder else (max_prompt_length + max_completion_length)

    def _pad_field(key: str, length: int | None, pval: int, side: str = "right"):
        arrs = [np.asarray(r[key], dtype=np.int32) for r in rows]
        return (
            pad(arrs, length, padding_value=pval, padding_side=side)
            if batched
            else pad_single(arrs[0], length, padding_value=pval, padding_side=side)
        )

    batch: dict[str, tp.Any] = {
        "prompt_input_ids": _pad_field("prompt_input_ids", max_prompt_length, pad_token_id, "left"),
        "prompt_attention_mask": _pad_field("prompt_attention_mask", max_prompt_length, 0, "left"),
        "completion_input_ids": _pad_field("completion_input_ids", comp_len, pad_token_id),
        "completion_attention_mask": _pad_field("completion_attention_mask", comp_len, 0),
        "completion_labels": _pad_field("completion_labels", comp_len, label_pad_token_id),
    }
    first = rows[0]
    if "completion_decoder_input_ids" in first:
        batch["completion_decoder_input_ids"] = _pad_field("completion_decoder_input_ids", comp_len, pad_token_id)

    batch["label"] = (
        jnp.asarray(np.asarray([bool(r["label"]) for r in rows]), dtype=jnp.bool_)
        if batched
        else np.asarray(first["label"], dtype=np.bool_)
    )

    if "embedding_input_ids" in first:
        emb_len = None if batched else max_prompt_length
        batch["embedding_input_ids"] = _pad_field("embedding_input_ids", emb_len, pad_token_id, "right")
        if batched:
            batch["embedding_attention_mask"] = _pad_field("embedding_attention_mask", None, 0, "right")
        else:
            emb_mask = first.get("embedding_attention_mask")
            emb_mask_arr = (
                np.ones_like(np.asarray(first["embedding_input_ids"], dtype=np.int32), dtype=np.int32)
                if emb_mask is None
                else np.asarray(emb_mask, dtype=np.int32)
            )
            batch["embedding_attention_mask"] = pad_single(emb_mask_arr, emb_len, padding_value=0, padding_side="right")

    if "reference_logps" in first:
        batch["reference_logps"] = (
            jnp.asarray(np.asarray([r["reference_logps"] for r in rows], dtype=np.float32))
            if batched
            else np.asarray(first["reference_logps"], dtype=np.float32)
        )
    return _attach_tools_sidechannel(batch, features)


def _collate_grpo(
    features: list[dict[str, tp.Any]] | dict[str, tp.Any],
    *,
    batched: bool,
    max_prompt_length: int,
    pad_token_id: int,
    pad_to_multiple_of: int | None,
) -> dict[str, tp.Any]:
    prompt_len = _round_to_multiple(max_prompt_length, pad_to_multiple_of)
    if not batched:
        feature = tp.cast(dict[str, tp.Any], features)
        input_ids = np.asarray(feature["input_ids"], dtype=np.int32)
        attention_mask = np.asarray(feature["attention_mask"], dtype=np.int32)
        batch: dict[str, tp.Any] = {
            "input_ids": pad_single(input_ids, prompt_len, pad_token_id, "left"),
            "attention_mask": pad_single(attention_mask, prompt_len, 0, "left"),
        }
        for key, value in feature.items():
            if key in {"input_ids", "attention_mask"} or value is None:
                continue
            if key == "tools" or is_reward_sideband(value):
                batch[key] = value
                continue
            try:
                array = np.asarray(value)
            except Exception:
                batch[key] = value
                continue
            batch[key] = (
                _normalize_flattenable_multimodal_array(key, array)
                if key in FLATTENABLE_MULTIMODAL_KEYS
                else _maybe_left_pad_prompt_aligned_array(
                    key, array, input_ids.shape[-1], prompt_len, pad_token_id=pad_token_id
                )
            )
        return batch

    rows = tp.cast(list[dict[str, tp.Any]], features)
    input_ids_list = [np.asarray(f["input_ids"], dtype=np.int32) for f in rows]
    attention_mask_list = [np.asarray(f["attention_mask"], dtype=np.int32) for f in rows]
    batch = {
        "input_ids": pad(input_ids_list, prompt_len, pad_token_id, "left"),
        "attention_mask": pad(attention_mask_list, prompt_len, 0, "left"),
    }
    for key in _collect_present_feature_keys(rows):
        if key in {"input_ids", "attention_mask"}:
            continue
        values = [f.get(key) for f in rows]
        if all(v is None for v in values):
            continue
        if any(v is None for v in values):
            if key in GENERATION_MODEL_INPUT_KEYS:
                raise ValueError(
                    "GRPO batches must not mix present and missing generation kwargs. "
                    f"Found mixed presence for `{key}` across one batch."
                )
            continue
        if key == "tools" or any(is_reward_sideband(v) for v in values):
            batch[key] = values
            continue
        try:
            arrays = [np.asarray(v) for v in values]
        except Exception:
            continue
        if key in FLATTENABLE_MULTIMODAL_KEYS:
            norm = [_normalize_flattenable_multimodal_array(key, a) for a in arrays]
            if all(a.ndim >= 1 for a in norm) and all(a.shape[1:] == norm[0].shape[1:] for a in norm):
                batch[key] = jnp.asarray(np.concatenate(norm, axis=0))
                continue
            arrays = norm
        arrays = [
            _maybe_left_pad_prompt_aligned_array(key, a, p.shape[-1], prompt_len, pad_token_id=pad_token_id)
            for a, p in zip(arrays, input_ids_list, strict=False)
        ]
        batch[key] = _stack_prompt_aligned_arrays(key, arrays)
    return batch


def _resolve_dpo_pad_value(
    key: str,
    *,
    is_encoder_decoder: bool | None,
    pad_token_id: int | None,
    label_pad_token_id: int,
) -> int:
    if key.endswith("_input_ids"):
        if pad_token_id is None:
            raise ValueError(_MISSING_PAD_TOKEN_MSG)
        return pad_token_id
    if key.endswith("_attention_mask") or key.endswith("_pixel_values"):
        return 0
    if key.endswith("_labels") or (
        is_encoder_decoder and (key.startswith(("chosen", "rejected", "completion")) or "decoder" in key)
    ):
        return label_pad_token_id
    raise ValueError(f"Unexpected key in batch '{key}'")


def _collate_dpo(
    features: list[dict[str, tp.Any]] | dict[str, tp.Any],
    *,
    batched: bool,
    max_prompt_length: int,
    max_completion_length: int,
    pad_token_id: int | None,
    label_pad_token_id: int,
    is_encoder_decoder: bool | None,
    output_arrays_only: bool,
    prepadded: bool,
) -> dict[str, tp.Any]:
    if batched and not features:
        return {}
    first = tp.cast(list[dict[str, tp.Any]], features)[0] if batched else tp.cast(dict[str, tp.Any], features)
    rows = tp.cast(list[dict[str, tp.Any]], features) if batched else [first]
    camax_length = max_completion_length + max_prompt_length
    feature_keys = set(first.keys())
    padded_batch: dict[str, tp.Any] = {}

    for k in first.keys():
        if k.endswith(("_input_ids", "_attention_mask", "_labels", "_pixel_values")):
            prefix = k.split("_")[0]
            if prefix in ("rejected", "chosen"):
                if is_encoder_decoder:
                    max_len = max_completion_length
                elif f"{prefix}_input_ids" in feature_keys:
                    max_len = camax_length
                else:
                    max_len = (
                        camax_length if _first_element_equals(first[k], label_pad_token_id) else max_completion_length
                    )
            elif prefix == "prompt":
                max_len = max_prompt_length
            else:
                max_len = camax_length

            padding_value = _resolve_dpo_pad_value(
                k,
                is_encoder_decoder=is_encoder_decoder,
                pad_token_id=pad_token_id,
                label_pad_token_id=label_pad_token_id,
            )
            if batched:
                dtype = jnp.float32 if k.endswith("_pixel_values") else jnp.int32
                to_pad = [jnp.array(ex[k], dtype=dtype) for ex in rows]
                if is_encoder_decoder:
                    padded_batch[k] = pad_sequence(
                        to_pad, batch_first=False, padding_value=padding_value, max_len=None if prepadded else max_len
                    )
                else:
                    side = "left" if k in ("prompt_input_ids", "prompt_attention_mask") else "right"
                    padded_batch[k] = pad(
                        to_pad, None if prepadded else max_len, padding_value=padding_value, padding_side=side
                    )
            else:
                dtype = np.float32 if k.endswith("_pixel_values") else np.int32
                if is_encoder_decoder:
                    values = list(first[k])
                    single_example = not values or np.ndim(values[0]) == 0
                    to_pad_np = (
                        [np.asarray(values, dtype=dtype)]
                        if single_example
                        else [np.asarray(row, dtype=dtype) for row in values]
                    )
                    target_length = max(row.shape[-1] for row in to_pad_np) if prepadded else max_len
                    padded_rows = [
                        pad_single(row, target_length, padding_value=padding_value, padding_side="left")
                        for row in to_pad_np
                    ]
                    padded_batch[k] = padded_rows[0] if single_example else np.stack(padded_rows, axis=0)
                else:
                    side = "left" if k in ("prompt_input_ids", "prompt_attention_mask") else "right"
                    padded_batch[k] = pad_single(
                        np.array(first[k], dtype=dtype),
                        None if prepadded else max_len,
                        padding_value=padding_value,
                        padding_side=side,
                    )
        elif k.endswith("_logps"):
            padded_batch[k] = jnp.array([ex[k] for ex in rows]) if batched else np.array(first[k])
        elif batched:
            raw_vals = [ex[k] for ex in rows]
            if k != "tools" and all(
                isinstance(v, bool | np.bool_ | np.generic | np.ndarray | jax.Array)
                and (not hasattr(v, "dtype") or is_numeric_dtype(v.dtype))
                for v in raw_vals
            ):
                try:
                    padded_batch[k] = jnp.asarray(raw_vals)
                except Exception:
                    padded_batch[k] = raw_vals
            else:
                padded_batch[k] = raw_vals
        else:
            val = first[k]
            padded_batch[k] = (
                np.asarray(val, dtype=np.bool_) if (k != "tools" and isinstance(val, bool | np.bool_)) else val
            )

        if output_arrays_only and k != "tools":
            val = padded_batch.get(k)
            if not hasattr(val, "dtype") or not is_numeric_dtype(val.dtype):
                padded_batch.pop(k)

    return _attach_tools_sidechannel(padded_batch, features)


def _collate_embedding(
    features: list[dict[str, tp.Any]] | dict[str, tp.Any],
    *,
    batched: bool,
    pad_token_id: int,
    max_length: int | None,
    has_negatives: bool,
) -> dict[str, tp.Any]:
    if batched and not features:
        return {}
    keys = ["query_input_ids", "query_attention_mask", "positive_input_ids", "positive_attention_mask"]
    if has_negatives:
        keys.extend(["negative_input_ids", "negative_attention_mask"])
    if batched:
        rows = tp.cast(list[dict[str, tp.Any]], features)
        return {
            key: pad(
                [jnp.asarray(f[key], dtype=jnp.int32) for f in rows],
                max_length,
                padding_value=0 if key.endswith("_attention_mask") else pad_token_id,
                padding_side="right",
            )
            for key in keys
            if key in rows[0]
        }
    row = tp.cast(dict[str, tp.Any], features)
    return {
        key: pad_single(
            np.asarray(row[key], dtype=np.int32),
            max_length,
            padding_value=0 if key.endswith("_attention_mask") else pad_token_id,
            padding_side="right",
        )
        for key in keys
        if key in row
    }


@dataclass
class UnifiedCollator:
    """Composable collator unifying TFDS (batched JAX) and Grain (single-row NumPy) pipelines."""

    task: tp.Literal["reward", "preference", "bco", "grpo", "dpo", "embedding"]
    backend: tp.Literal["tfds", "grain", "auto"] = "auto"
    tokenizer: ProcessingClassType | None = None
    padding: bool | str = "max_length"
    max_length: int | None = None
    max_prompt_length: int | None = None
    max_completion_length: int | None = None
    pad_token_id: int | None = 0
    label_pad_token_id: int = -100
    truncation_mode: str = "keep_end"
    pad_to_multiple_of: int | None = None
    is_encoder_decoder: bool | None = False
    output_arrays_only: bool = True
    prepadded: bool = True
    has_negatives: bool = False

    def __call__(self, features: list[dict[str, tp.Any]] | dict[str, tp.Any]) -> dict[str, tp.Any]:
        batched = (self.backend == "tfds") or (self.backend == "auto" and isinstance(features, list))
        if self.task == "reward":
            return _collate_reward(
                features,
                batched=batched,
                tokenizer=self.tokenizer,
                padding=self.padding,
                max_length=self.max_length,
                truncation_mode=self.truncation_mode,
                pad_to_multiple_of=self.pad_to_multiple_of,
            )
        if self.task == "preference":
            return _collate_preference(
                features,
                batched=batched,
                max_prompt_length=self.max_prompt_length,
                max_completion_length=self.max_completion_length,
                pad_token_id=0 if self.pad_token_id is None else self.pad_token_id,
                label_pad_token_id=self.label_pad_token_id,
                is_encoder_decoder=self.is_encoder_decoder,
                pad_to_multiple_of=self.pad_to_multiple_of,
            )
        if self.task == "bco":
            return _collate_bco(
                features,
                batched=batched,
                max_prompt_length=int(self.max_prompt_length or 0),
                max_completion_length=int(self.max_completion_length or 0),
                pad_token_id=0 if self.pad_token_id is None else self.pad_token_id,
                label_pad_token_id=self.label_pad_token_id,
                is_encoder_decoder=bool(self.is_encoder_decoder),
            )
        if self.task == "grpo":
            return _collate_grpo(
                features,
                batched=batched,
                max_prompt_length=int(self.max_prompt_length or 0),
                pad_token_id=0 if self.pad_token_id is None else self.pad_token_id,
                pad_to_multiple_of=self.pad_to_multiple_of,
            )
        if self.task == "dpo":
            return _collate_dpo(
                features,
                batched=batched,
                max_prompt_length=int(self.max_prompt_length or 0),
                max_completion_length=int(self.max_completion_length or 0),
                pad_token_id=self.pad_token_id,
                label_pad_token_id=self.label_pad_token_id,
                is_encoder_decoder=self.is_encoder_decoder,
                output_arrays_only=self.output_arrays_only,
                prepadded=self.prepadded,
            )
        if self.task == "embedding":
            return _collate_embedding(
                features,
                batched=batched,
                pad_token_id=0 if self.pad_token_id is None else self.pad_token_id,
                max_length=self.max_length,
                has_negatives=self.has_negatives,
            )
        raise ValueError(f"Unsupported UnifiedCollator task: {self.task!r}")


# ---------------------------------------------------------------------------
# Backward-compatible TFDS / Grain collator wrappers
# ---------------------------------------------------------------------------


@auto_pytree
class RewardDataCollatorWithPaddingTFDS:
    """Reward data collator padding chosen/rejected batches into JAX arrays."""

    _batched: tp.ClassVar[bool] = True
    tokenizer: ProcessingClassType
    padding: bool | str = "max_length"
    max_length: int | None = None
    truncation_mode: str = "keep_end"
    pad_to_multiple_of: int | None = None

    def _resolve_target_length(self, target_len: int | None) -> int | None:
        return _round_to_multiple(target_len, self.pad_to_multiple_of)

    def __call__(self, features: tp.Any) -> dict[str, tp.Any]:
        return _collate_reward(
            features,
            batched=self._batched,
            tokenizer=self.tokenizer,
            padding=self.padding,
            max_length=self.max_length,
            truncation_mode=self.truncation_mode,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )


@auto_pytree
class RewardDataCollatorWithPaddingGrain(RewardDataCollatorWithPaddingTFDS):
    """Grain reward data collator padding single chosen/rejected rows into NumPy arrays."""

    _batched: tp.ClassVar[bool] = False

    def _resolve_target_length(self, longest: int | None = None) -> int | None:
        return _resolve_reward_target_length(self.padding, self.max_length, longest, self.pad_to_multiple_of)


class _PreferenceCollatorHelperMixin:
    """Shared helper methods preserved for subclasses such as TPO collators."""

    _use_jax: tp.ClassVar[bool] = True

    def _resolve_pad_length(self, tensors: list[tp.Any], max_length: int | None) -> int:
        target = max_length if max_length is not None else max(int(t.shape[-1]) for t in tensors)
        return tp.cast(int, _round_to_multiple(target, self.pad_to_multiple_of))

    def _get_prompt_arrays(self, feature: dict[str, tp.Any]):
        return _extract_preference_prompt(feature, use_jax=self._use_jax)

    def _extract_completion_arrays(self, feature: dict[str, tp.Any], prefix: str):
        return _extract_preference_completion(
            feature,
            prefix,
            label_pad_token_id=self.label_pad_token_id,
            is_encoder_decoder=self.is_encoder_decoder,
            use_jax=self._use_jax,
        )


@auto_pytree
class DataCollatorForPreferenceTFDS(_PreferenceCollatorHelperMixin):
    """Preference (DPO/CPO/ORPO) data collator for TFDS batches."""

    _use_jax: tp.ClassVar[bool] = True
    max_prompt_length: int
    max_completion_length: int
    pad_token_id: int = 0
    label_pad_token_id: int = -100
    is_encoder_decoder: bool | None = False
    pad_to_multiple_of: int | None = None

    def __call__(self, features: tp.Any) -> dict[str, tp.Any]:
        return _collate_preference(
            features,
            batched=self._use_jax,
            max_prompt_length=self.max_prompt_length,
            max_completion_length=self.max_completion_length,
            pad_token_id=self.pad_token_id,
            label_pad_token_id=self.label_pad_token_id,
            is_encoder_decoder=self.is_encoder_decoder,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )


@auto_pytree
class DataCollatorForPreferenceGrain(DataCollatorForPreferenceTFDS):
    """Preference (DPO/CPO/ORPO) data collator for Grain single rows."""

    _use_jax: tp.ClassVar[bool] = False


@dataclass
class _BCODataCollatorMixin:
    """Shared padding utilities for BCO (Binary Classifier Optimization) data collators."""

    _batched: tp.ClassVar[bool] = True
    max_prompt_length: int
    max_completion_length: int
    pad_token_id: int
    label_pad_token_id: int
    is_encoder_decoder: bool

    @property
    def max_length(self) -> int:
        return self.max_prompt_length + self.max_completion_length

    def _pad_prompt(self, arrays: list[np.ndarray], padding_value: int, side: str = "left") -> jnp.ndarray:
        return pad(arrays, self.max_prompt_length, padding_value=padding_value, padding_side=side)

    def _pad_completion(self, arrays: list[np.ndarray], padding_value: int) -> jnp.ndarray:
        return pad(arrays, self.max_completion_length, padding_value=padding_value, padding_side="right")

    def _pad_full_sequence(self, arrays: list[np.ndarray], padding_value: int, side: str = "right") -> jnp.ndarray:
        return pad(arrays, self.max_length, padding_value=padding_value, padding_side=side)

    def __call__(self, features: tp.Any) -> dict[str, tp.Any]:
        return _collate_bco(
            features,
            batched=self._batched,
            max_prompt_length=self.max_prompt_length,
            max_completion_length=self.max_completion_length,
            pad_token_id=self.pad_token_id,
            label_pad_token_id=self.label_pad_token_id,
            is_encoder_decoder=self.is_encoder_decoder,
        )


class BCODataCollatorTFDS(_BCODataCollatorMixin):
    """Data collator for BCO training with TFDS backends."""

    _batched: tp.ClassVar[bool] = True


class BCODataCollatorGrain(_BCODataCollatorMixin):
    """Grain-compatible BCO data collator."""

    _batched: tp.ClassVar[bool] = False


@auto_pytree
class GRPODataCollatorTFDS:
    """Data collator for GRPO prompt batches with TFDS backends."""

    _batched: tp.ClassVar[bool] = True
    max_prompt_length: int
    pad_token_id: int = 0
    pad_to_multiple_of: int | None = None

    def _resolve_prompt_pad_length(self) -> int:
        return tp.cast(int, _round_to_multiple(self.max_prompt_length, self.pad_to_multiple_of))

    def __call__(self, features: tp.Any) -> dict[str, tp.Any]:
        return _collate_grpo(
            features,
            batched=self._batched,
            max_prompt_length=self.max_prompt_length,
            pad_token_id=self.pad_token_id,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )


@auto_pytree
class GRPODataCollatorGrain(GRPODataCollatorTFDS):
    """Grain-compatible GRPO prompt data collator."""

    _batched: tp.ClassVar[bool] = False


@auto_pytree
class DPODataCollatorWithPaddingTFDS:
    """DPO data collator supporting encoder-decoder and pre-padded TFDS batches."""

    _batched: tp.ClassVar[bool] = True
    max_prompt_length: int
    max_completion_length: int
    pad_token_id: int | None = 0
    label_pad_token_id: int = -100
    is_encoder_decoder: bool | None = False
    output_arrays_only: bool = True
    prepadded: bool = True

    def __call__(self, features: tp.Any) -> dict[str, tp.Any]:
        return _collate_dpo(
            features,
            batched=self._batched,
            max_prompt_length=self.max_prompt_length,
            max_completion_length=self.max_completion_length,
            pad_token_id=self.pad_token_id,
            label_pad_token_id=self.label_pad_token_id,
            is_encoder_decoder=self.is_encoder_decoder,
            output_arrays_only=self.output_arrays_only,
            prepadded=self.prepadded,
        )


@auto_pytree
class DPODataCollatorWithPaddingGrain(DPODataCollatorWithPaddingTFDS):
    """DPO data collator for Grain single rows (and batched encoder-decoder columns)."""

    _batched: tp.ClassVar[bool] = False


@auto_pytree
class EmbeddingDataCollatorTFDS:
    """Data collator for contrastive embedding batches with TFDS backends."""

    _batched: tp.ClassVar[bool | None] = True
    pad_token_id: int = 0
    max_length: int | None = None
    has_negatives: bool = False

    def __call__(self, features: tp.Any) -> dict[str, tp.Any]:
        batched = isinstance(features, list) if self._batched is None else self._batched
        return _collate_embedding(
            features,
            batched=batched,
            pad_token_id=self.pad_token_id,
            max_length=self.max_length,
            has_negatives=self.has_negatives,
        )


@auto_pytree
class EmbeddingDataCollatorGrain(EmbeddingDataCollatorTFDS):
    """Grain contrastive embedding collator (also supports legacy list-of-examples batches)."""

    _batched: tp.ClassVar[bool | None] = None


# ---------------------------------------------------------------------------
# Grain adapters & miscellaneous helpers
# ---------------------------------------------------------------------------


class HFDataSource(pygrain.RandomAccessDataSource):
    """Grain-compatible thread-safe data source wrapping HuggingFace ``IterableDataset``."""

    def __init__(self, dataset: IterableDataset, shard_options: pygrain.ShardOptions, num_threads: int = 1):
        self.dataset = dataset
        self.shard_options = shard_options
        self.num_threads = num_threads
        self.n_shards = getattr(dataset, "n_shards", 1)
        self.world_size = max(int(self.shard_options.shard_count), 1) * self.num_threads
        if self.n_shards < self.world_size:
            warnings.warn(
                f"Dataset has {self.n_shards} shards, but {self.world_size} "
                f"(shard_count={self.shard_options.shard_count} x num_threads={self.num_threads}) "
                "are expected by the dataloader. This may lead to inefficient loading or errors.",
                stacklevel=1,
            )
        self.dataset_shards = [(self.shard_options.shard_index * self.num_threads) + i for i in range(self.num_threads)]
        self.datasets = [
            split_dataset_by_node(dataset, world_size=self.world_size, rank=rank) for rank in self.dataset_shards
        ]
        self.data_iters = []
        self._init_lock = threading.Lock()
        self._shard_locks = [threading.Lock() for _ in range(self.num_threads)]
        self._thread_to_worker: dict[int, int] = {}
        self._next_worker_slot: int = 0

    def __getstate__(self):
        state = self.__dict__.copy()
        for key in ("_init_lock", "_shard_locks", "_thread_to_worker"):
            state.pop(key, None)
        state["data_iters"] = []
        state["_next_worker_slot"] = 0
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._init_lock = threading.Lock()
        self._shard_locks = [threading.Lock() for _ in range(self.num_threads)]
        self._thread_to_worker = {}
        self._next_worker_slot = 0

    def _resolve_worker_idx(self) -> int:
        if self.num_threads <= 1:
            return 0
        thread = current_thread()
        parts = thread.name.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            return int(parts[1]) % self.num_threads
        tid = thread.ident if thread.ident is not None else id(thread)
        worker_idx = self._thread_to_worker.get(tid)
        if worker_idx is not None:
            return worker_idx
        with self._init_lock:
            worker_idx = self._thread_to_worker.get(tid)
            if worker_idx is None:
                worker_idx = self._next_worker_slot % self.num_threads
                self._next_worker_slot += 1
                self._thread_to_worker[tid] = worker_idx
            return worker_idx

    def __len__(self):
        return 10_000_000_000

    def __getitem__(self, index):
        del index
        if not self.data_iters:
            with self._init_lock:
                if not self.data_iters:
                    self.data_iters = [iter(ds) for ds in self.datasets]
        worker_idx = self._resolve_worker_idx()
        with self._shard_locks[worker_idx]:
            try:
                return next(self.data_iters[worker_idx])
            except StopIteration as e:
                if os.getenv("HFDATASOURCE_NONSTOP", "1") != "1":
                    raise IndexError(f"Iterator for worker {worker_idx} is exhausted.") from e
                self.data_iters[worker_idx] = iter(self.datasets[worker_idx])
                logger.info("reseting data-iters index to rebatch point.")
                try:
                    return next(self.data_iters[worker_idx])
                except StopIteration as empty:
                    raise IndexError(f"Dataset shard for worker {worker_idx} is empty.") from empty


@dataclass
class CollateMapTransform(pygrain.MapTransform):
    """Grain MapTransform wrapping a user collation callable."""

    collate_fn: callable

    def map(self, element):
        return self.collate_fn(element)


@dataclass
class ToNumpy(pygrain.MapTransform):
    """Grain MapTransform converting all dict leaves to NumPy arrays."""

    def map(self, element):
        for name, value in element.items():
            element[name] = np.asarray(value)
        return element


@contextmanager
def leave_alone_context_manager():
    """No-op context manager."""
    yield


def conversations_formatting_function(
    processing_class: "AutoTokenizer",  # type:ignore #noqa
    messages_field: tp.Literal["messages", "conversations"],
    tools: list | None = None,
):
    """Create a chat-template formatter for datasets with ``messages`` or ``conversations``."""

    def format_dataset(examples):
        messages = examples[messages_field]
        if not messages:
            return []
        if isinstance(messages[0], list):
            return [processing_class.apply_chat_template(msg, tokenize=False, tools=tools) for msg in messages]
        return processing_class.apply_chat_template(messages, tokenize=False, tools=tools)

    return format_dataset


def instructions_formatting_function(processing_class: "AutoTokenizer"):  # type:ignore #noqa
    """Create a chat-template formatter for ``prompt``/``completion`` instruction datasets."""

    def format_dataset(examples):
        if isinstance(examples["prompt"], list):
            return [
                processing_class.apply_chat_template(
                    [{"role": "user", "content": p}, {"role": "assistant", "content": c}],
                    tokenize=False,
                )
                for p, c in zip(examples["prompt"], examples["completion"], strict=False)
            ]
        return processing_class.apply_chat_template(
            [{"role": "user", "content": examples["prompt"]}, {"role": "assistant", "content": examples["completion"]}],
            tokenize=False,
        )

    return format_dataset


def get_formatting_func_from_dataset(
    dataset: tp.Union["Dataset", "ConstantLengthDataset"],  # type: ignore # noqa
    processing_class: "AutoTokenizer",  # type:ignore #noqa
    tools: list | None = None,
) -> tp.Callable | None:
    """Detect ChatML or instruction schema on a HF Dataset and return a matching formatter."""
    try:
        from datasets import Dataset, Value  # pyright: ignore[reportMissingTypeStubs]
    except ImportError as e:
        raise ImportError("Please install the datasets library to use this function.") from e
    chatml_schema = [{"content": Value(dtype="string", id=None), "role": Value(dtype="string", id=None)}]
    instruction_schema = {
        "completion": Value(dtype="string", id=None),
        "prompt": Value(dtype="string", id=None),
    }

    if isinstance(dataset, Dataset):
        for field in ("messages", "conversations"):
            if field in dataset.features and dataset.features[field] == chatml_schema:
                logging.info("Formatting dataset with chatml format")
                return conversations_formatting_function(processing_class, field, tools)
        if dataset.features == instruction_schema:
            logging.info("Formatting dataset with instruction format")
            return instructions_formatting_function(processing_class)
    return None


def add_bos_token_if_needed(
    bos_token_id: int | None,
    prompt_len_input_ids: int,
    prompt_tokens: dict[str, list[int]],
    chosen_prompt_len_input_ids: int,
    chosen_tokens: dict[str, list[int]],
    rejected_prompt_len_input_ids: int,
    rejected_tokens: dict[str, list[int]],
):
    """Prepend ``bos_token_id`` to prompt/chosen/rejected token dicts when missing."""
    if bos_token_id is not None:
        for length, tokens in (
            (prompt_len_input_ids, prompt_tokens),
            (chosen_prompt_len_input_ids, chosen_tokens),
            (rejected_prompt_len_input_ids, rejected_tokens),
        ):
            if length == 0 or bos_token_id != tokens["prompt_input_ids"][0]:
                tokens["prompt_input_ids"] = [bos_token_id, *tokens["prompt_input_ids"]]
                tokens["prompt_attention_mask"] = [1, *tokens["prompt_attention_mask"]]
    return prompt_tokens, chosen_tokens, rejected_tokens


def add_eos_token_if_needed(
    eos_token_id: int | None,
    chosen_tokens: dict[str, list[int]],
    rejected_tokens: dict[str, list[int]],
):
    """Append ``eos_token_id`` to chosen and rejected response token dicts when missing."""
    if eos_token_id is not None:
        for tokens in (chosen_tokens, rejected_tokens):
            if not tokens["input_ids"] or eos_token_id != tokens["input_ids"][-1]:
                tokens["input_ids"].append(eos_token_id)
                tokens["attention_mask"].append(1)
    return chosen_tokens, rejected_tokens


def first_true_indices(bools, dtype=jnp.int32):
    """Return the index of the first True entry along the last axis (or row length if none)."""
    row_len = bools.shape[-1]
    return jnp.min(row_len * (~bools).astype(dtype) + jnp.arange(row_len, dtype=dtype), axis=-1)


def truncate_right(input_ids, stop_token_id, pad_token_id):
    """Replace tokens strictly after the first ``stop_token_id`` with ``pad_token_id`` and return ``(ids, mask)``."""
    trunc_idxs = first_true_indices(input_ids == stop_token_id).reshape((-1, 1))
    idxs = jnp.arange(input_ids.shape[1]).reshape((1, -1))
    after_stop = idxs > trunc_idxs
    return jnp.where(after_stop, pad_token_id, input_ids), jnp.where(after_stop, 0, 1)
