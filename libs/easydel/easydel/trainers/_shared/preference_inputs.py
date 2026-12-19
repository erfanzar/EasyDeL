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
"""Shared preference-pair batch preparation, independent of any trainer."""

from jax import numpy as jnp
from jaxtyping import Array


def concatenated_inputs(batch: dict[str, list | Array], padding_value: int) -> dict[str, Array]:
    """Concatenate chosen/rejected examples into a single batch for a fused forward pass."""
    from ..utils import pad_to_length

    output = {
        k: jnp.concatenate([batch[k], batch[k]], axis=0)
        for k in ("prompt_input_ids", "prompt_attention_mask", "pixel_values", "pixel_attention_mask", "image_sizes")
        if k in batch
    }
    max_len = max(batch["chosen_input_ids"].shape[1], batch["rejected_input_ids"].shape[1])
    output["completion_input_ids"] = jnp.concatenate(
        (
            pad_to_length(batch["chosen_input_ids"], max_len, pad_value=padding_value),
            pad_to_length(batch["rejected_input_ids"], max_len, pad_value=padding_value),
        )
    )
    output["completion_attention_mask"] = jnp.concatenate(
        (
            pad_to_length(batch["chosen_attention_mask"], max_len, pad_value=0),
            pad_to_length(batch["rejected_attention_mask"], max_len, pad_value=0),
        )
    )
    chosen_lm, rejected_lm = batch.get("chosen_loss_mask"), batch.get("rejected_loss_mask")
    if chosen_lm is not None or rejected_lm is not None:
        chosen_lm = jnp.ones_like(batch["chosen_attention_mask"]) if chosen_lm is None else chosen_lm
        rejected_lm = jnp.ones_like(batch["rejected_attention_mask"]) if rejected_lm is None else rejected_lm
        for name, mask, ids in (
            ("chosen_loss_mask", chosen_lm, batch["chosen_input_ids"]),
            ("rejected_loss_mask", rejected_lm, batch["rejected_input_ids"]),
        ):
            if tuple(mask.shape) != tuple(ids.shape):
                raise ValueError(
                    f"`{name}` must have the same shape as its completion ids {tuple(ids.shape)}, got {tuple(mask.shape)}."
                )
        output["completion_loss_mask"] = jnp.concatenate(
            (
                pad_to_length(jnp.asarray(chosen_lm), max_len, pad_value=0),
                pad_to_length(jnp.asarray(rejected_lm), max_len, pad_value=0),
            )
        )
    return output
