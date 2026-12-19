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
"""Small helpers shared by preference-style ``concatenated_forward`` implementations."""

from __future__ import annotations

import typing as tp

import jax
from jax import numpy as jnp

_MULTIMODAL_BATCH_KEYS: tuple[str, ...] = ("pixel_values", "pixel_attention_mask", "image_sizes")


def gather_multimodal_kwargs(batch: tp.Mapping[str, tp.Any], *, aux_loss_enabled: bool = False) -> dict[str, jax.Array]:
    """Build optional vision-tower and MoE router-logit model kwargs from ``batch``."""
    kw: dict[str, tp.Any] = {k: batch[k] for k in _MULTIMODAL_BATCH_KEYS if k in batch}
    if aux_loss_enabled:
        kw["output_router_logits"] = True
    return kw


def apply_paired_truncation(
    *arrays: jax.Array, max_length: int | None, truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end"
) -> tuple[jax.Array, ...]:
    """Truncate each 2D input array along ``axis=1`` using ``keep_end`` or ``keep_start``."""
    if max_length is None:
        return arrays
    if truncation_mode == "keep_end":
        return tuple(arr[:, -max_length:] for arr in arrays)
    if truncation_mode == "keep_start":
        return tuple(arr[:, :max_length] for arr in arrays)
    raise ValueError(f"Unknown truncation mode: {truncation_mode!r}. Expected 'keep_end' or 'keep_start'.")


def _forward_options(forward: tp.Callable) -> dict:
    while forward is not None:
        if (options := getattr(forward, "keywords", None)) is not None:
            return options
        forward = getattr(forward, "__wrapped__", None)
    return {}


def with_nll_weights(
    batch: dict,
    forward: tp.Callable,
    *,
    branch: str = "chosen",
    packed_labels: bool = False,
    default_truncation_mode: str = "keep_end",
) -> dict:
    """Attach per-row ``_nll_weight`` so supervised NLL stays token-mean weighted across splits."""
    options = _forward_options(forward)
    max_length = options.get("max_length")
    encoder_decoder = options.get("is_encoder_decoder", False)
    if packed_labels:
        mask = batch["chosen_labels"][:, :max_length] != options.get("label_pad_token_id", -100)
        if not encoder_decoder:
            mask = mask[:, 1:] & (batch["chosen_attention_mask"][:, 1:max_length] == 1)
    else:
        mask = batch[f"{branch}_attention_mask"]
        if not encoder_decoder:
            width = max(
                mask.shape[1], batch["chosen_attention_mask"].shape[1], batch["rejected_attention_mask"].shape[1]
            )
            mask = jnp.concatenate(
                (jnp.zeros_like(batch["prompt_attention_mask"]), jnp.pad(mask, ((0, 0), (0, width - mask.shape[1])))),
                axis=1,
            )
            (mask,) = apply_paired_truncation(
                mask, max_length=max_length, truncation_mode=options.get("truncation_mode", default_truncation_mode)
            )
            mask = mask[:, 1:]
    tokens = mask.astype(bool).sum(axis=1, dtype=jnp.float32)
    return {**batch, "_nll_weight": tokens * (tokens.shape[0] / jnp.maximum(tokens.sum(), 1.0))}


def nll_weight(batch: dict) -> jax.Array | float:
    return batch["_nll_weight"].mean() if "_nll_weight" in batch else 1.0


def preference_rewards(rows: list[jax.Array], weights: jax.Array | None) -> jax.Array:
    """Combine reward columns, preserving NaN when all columns are missing."""
    if not rows:
        raise ValueError("A pairwise preference requires a reward function.")
    values = jnp.stack(rows, axis=1)
    if values.ndim != 2:
        raise ValueError("Each reward function must return one score per candidate.")
    weighted = values if weights is None else values * weights[None, :]
    return jnp.where(jnp.any(~jnp.isnan(weighted), axis=1), jnp.nansum(weighted, axis=1), jnp.nan)


def require_scored_pairs(first: jax.Array, second: jax.Array) -> None:
    if not bool(jax.device_get(jnp.all(jnp.isfinite(first) & jnp.isfinite(second)))):
        raise ValueError("A pairwise preference requires a finite reward for both candidates.")


__all__ = [
    "apply_paired_truncation",
    "gather_multimodal_kwargs",
    "nll_weight",
    "preference_rewards",
    "require_scored_pairs",
    "with_nll_weights",
]
