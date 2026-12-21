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

"""Small helpers shared by preference-style ``concatenated_forward`` implementations.

Each preference trainer (DPO, CPO, BCO, KTO, etc.) implements its own
``concatenated_forward`` because the per-trainer output shape and reduction
logic legitimately differs.  But the *boilerplate* around forward-pass
preparation -- gathering multimodal kwargs from the batch, applying paired
truncation along the sequence axis -- is identical and was copy-pasted
between trainers during the spectrax migration.  Centralising those tiny
chunks here removes ~60 lines of literal duplication without forcing an
artificial unified abstraction over trainers whose contracts differ.
"""

from __future__ import annotations

import typing as tp

import jax
from jax import numpy as jnp

_MULTIMODAL_BATCH_KEYS: tuple[str, ...] = ("pixel_values", "pixel_attention_mask", "image_sizes")


def gather_multimodal_kwargs(
    batch: tp.Mapping[str, tp.Any],
    *,
    aux_loss_enabled: bool = False,
) -> dict[str, jax.Array]:
    """Build the optional model kwargs threaded through preference forward passes.

    Picks up any vision-tower inputs that happen to be present in
    ``batch`` (``pixel_values``, ``pixel_attention_mask``,
    ``image_sizes``) and adds ``output_router_logits`` when MoE
    auxiliary loss is requested. Keys that are absent are silently
    skipped so this works on text-only batches.

    Args:
        batch: Mapping that may contain multimodal tensors keyed by
            ``pixel_values``, ``pixel_attention_mask``, ``image_sizes``.
        aux_loss_enabled: If True, sets ``output_router_logits=True`` so
            MoE layers expose router logits to the auxiliary loss path.

    Returns:
        Dictionary of model kwargs containing only the keys that were
        present in ``batch`` (plus ``output_router_logits`` when
        requested). Empty for text-only batches with the auxiliary loss
        disabled.
    """
    model_kwargs: dict[str, jax.Array] = {}
    if aux_loss_enabled:
        model_kwargs["output_router_logits"] = True
    for key in _MULTIMODAL_BATCH_KEYS:
        if key in batch:
            model_kwargs[key] = batch[key]
    return model_kwargs


def apply_paired_truncation(
    *arrays: jax.Array,
    max_length: int | None,
    truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end",
) -> tuple[jax.Array, ...]:
    """Truncate each input array along ``axis=1`` using a shared mode.

    Used by the decoder-only branch of ``concatenated_forward`` to clip
    ``input_ids`` / ``attention_mask`` / ``loss_mask`` (or any number of
    parallel sequence-aligned tensors) to ``max_length``. When
    ``max_length`` is ``None`` the inputs are returned unchanged so
    callers can apply this unconditionally.

    Args:
        *arrays: One or more 2D arrays sharing the same sequence axis
            (axis 1) to be truncated together.
        max_length: Maximum sequence length to retain. ``None`` disables
            truncation entirely.
        truncation_mode: Which side of the sequence to keep when
            truncation is applied. ``"keep_end"`` retains the trailing
            ``max_length`` tokens (default, preferred for prompt+answer
            packing); ``"keep_start"`` retains the leading
            ``max_length`` tokens.

    Returns:
        Tuple containing the truncated arrays in the same order as the
        positional inputs.

    Raises:
        ValueError: If ``truncation_mode`` is not ``"keep_end"`` or
            ``"keep_start"``.
    """
    if max_length is None:
        return arrays
    if truncation_mode == "keep_end":
        return tuple(arr[:, -max_length:] for arr in arrays)
    if truncation_mode == "keep_start":
        return tuple(arr[:, :max_length] for arr in arrays)
    raise ValueError(f"Unknown truncation mode: {truncation_mode!r}. Expected 'keep_end' or 'keep_start'.")


def _forward_options(forward: tp.Callable) -> dict:
    """Find the static scoring options on the trainer's partial forward."""
    while forward is not None:
        options = getattr(forward, "keywords", None)
        if options is not None:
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
    """Give each supervised token equal weight across accumulation and pipeline splits.

    A pair loss is averaged over rows, while a supervised NLL is averaged over
    tokens. Attach B * tokens_i / total_tokens before splitting. Multiplying
    only the local NLL by the microbatch mean of this field restores the full
    token denominator without changing the pair or auxiliary objectives.
    """
    options = _forward_options(forward)
    max_length = options.get("max_length")
    encoder_decoder = options.get("is_encoder_decoder", False)
    if packed_labels:
        # ORPO packs prompts and completions, with prompt/padding labels ignored.
        labels = batch["chosen_labels"][:, :max_length]
        mask = labels != options.get("label_pad_token_id", -100)
        if not encoder_decoder:
            mask = mask[:, 1:] & (batch["chosen_attention_mask"][:, 1:max_length] == 1)
    else:
        mask = batch[f"{branch}_attention_mask"]
        if not encoder_decoder:
            width = max(
                mask.shape[1], batch["chosen_attention_mask"].shape[1], batch["rejected_attention_mask"].shape[1]
            )
            mask = jnp.pad(mask, ((0, 0), (0, width - mask.shape[1])))
            mask = jnp.concatenate((jnp.zeros_like(batch["prompt_attention_mask"]), mask), axis=1)
            (mask,) = apply_paired_truncation(
                mask,
                max_length=max_length,
                truncation_mode=options.get("truncation_mode", default_truncation_mode),
            )
            mask = mask[:, 1:]
    tokens = mask.astype(bool).sum(axis=1, dtype=jnp.float32)
    return {**batch, "_nll_weight": tokens * (tokens.shape[0] / jnp.maximum(tokens.sum(), 1.0))}


def nll_weight(batch: dict) -> jax.Array | float:
    """Return this microbatch's token weight, or unity for an unsplit batch."""
    return batch["_nll_weight"].mean() if "_nll_weight" in batch else 1.0


def preference_rewards(rows: list[jax.Array], weights: jax.Array | None) -> jax.Array:
    """Combine reward columns, preserving an absent judgment when all columns are missing."""
    if not rows:
        raise ValueError("A pairwise preference requires a reward function.")
    from .rollout_consistency import match_array_sharding

    ref_row = next(
        (r for r in rows if isinstance(r, jax.Array) and not getattr(r, "is_fully_addressable", True)),
        rows[0],
    )
    aligned_rows = [match_array_sharding(ref_row, r, dtype=jnp.float32) for r in rows]
    values = jnp.stack(aligned_rows, axis=1)
    if values.ndim != 2:
        raise ValueError("Each reward function must return one score per candidate.")
    if weights is None:
        weighted = values
    else:
        aligned_weights = match_array_sharding(values, weights, dtype=jnp.float32)
        weighted = values * aligned_weights[None, :]
    return jnp.where(jnp.any(~jnp.isnan(weighted), axis=1), jnp.nansum(weighted, axis=1), jnp.nan)


def require_scored_pairs(first: jax.Array, second: jax.Array) -> None:
    """Reject unjudged candidates before host-side ranking or probability computation."""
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
