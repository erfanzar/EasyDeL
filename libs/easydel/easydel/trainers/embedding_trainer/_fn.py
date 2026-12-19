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
"""Contrastive loss functions and step wiring for :class:`EmbeddingTrainer`."""

from __future__ import annotations

import typing as tp

import jax
import optax
from jax import numpy as jnp
from jax.sharding import PartitionSpec

from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics

from .._step_engine import StepEngine, StepObjective
from ..training_utils import scheduled_loss_cache_key


def _l2_normalize(x: jax.Array, eps: float = 1e-12) -> jax.Array:
    """L2-normalize embeddings along the last axis in at least float32 with zero-safe gradients."""
    compute_dtype = jnp.promote_types(x.dtype, jnp.float32)
    x_f = x.astype(compute_dtype)
    norm = jnp.sqrt(jnp.sum(x_f**2, axis=-1, keepdims=True) + jnp.asarray(eps, dtype=compute_dtype))
    return x_f / norm


def infonce_loss(
    query_embeds: jax.Array,
    positive_embeds: jax.Array,
    negative_embeds: jax.Array | None = None,
    temperature: float = 0.05,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute InfoNCE contrastive loss with in-batch and optional explicit negatives."""
    compute_dtype = jnp.promote_types(jnp.result_type(query_embeds, positive_embeds), jnp.float32)
    query_f = query_embeds.astype(compute_dtype)
    positive_f = positive_embeds.astype(compute_dtype)
    candidates = (
        jnp.concatenate([positive_f, negative_embeds.astype(compute_dtype)], axis=0)
        if negative_embeds is not None
        else positive_f
    )
    similarity = (query_f @ candidates.T) / jnp.asarray(temperature, dtype=compute_dtype)
    labels = jnp.arange(query_f.shape[0])
    loss = jnp.mean(optax.softmax_cross_entropy_with_integer_labels(similarity, labels))
    accuracy = jnp.mean(jnp.argmax(similarity, axis=-1) == labels)
    return loss, {"contrastive_accuracy": accuracy}


def triplet_loss(
    query_embeds: jax.Array,
    positive_embeds: jax.Array,
    negative_embeds: jax.Array,
    margin: float = 0.2,
    eps: float = 1e-12,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute triplet margin loss ``max(0, d(q, p) - d(q, n) + margin)``."""
    compute_dtype = jnp.promote_types(
        jnp.result_type(query_embeds, positive_embeds, negative_embeds),
        jnp.float32,
    )
    q_f = query_embeds.astype(compute_dtype)
    p_f = positive_embeds.astype(compute_dtype)
    n_f = negative_embeds.astype(compute_dtype)
    eps_arr = jnp.asarray(eps, dtype=compute_dtype)
    pos_dist = jnp.sqrt(jnp.sum((q_f - p_f) ** 2, axis=-1) + eps_arr)
    neg_dist = jnp.sqrt(jnp.sum((q_f - n_f) ** 2, axis=-1) + eps_arr)
    raw_margin = pos_dist - neg_dist + jnp.asarray(margin, dtype=compute_dtype)
    return jnp.mean(jnp.maximum(raw_margin, 0.0)), {"fraction_active_triplets": jnp.mean(raw_margin > 0.0)}


def mnrl_loss(
    query_embeds: jax.Array,
    positive_embeds: jax.Array,
    negative_embeds: jax.Array | None = None,
    temperature: float = 0.05,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute Multiple Negatives Ranking Loss (equivalent to InfoNCE)."""
    return infonce_loss(query_embeds, positive_embeds, negative_embeds, temperature)


def matryoshka_loss(
    loss_fn: tp.Callable,
    query_embeds: jax.Array,
    positive_embeds: jax.Array,
    negative_embeds: jax.Array | None,
    dims: list[int],
    normalize: bool = True,
    **loss_kwargs,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Evaluate ``loss_fn`` across nested Matryoshka truncation dimensions and average."""
    if not dims:
        raise ValueError("`matryoshka_dims` must be a non-empty sequence of positive integers.")
    if any(isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 for dim in dims):
        raise ValueError("`matryoshka_dims` must contain only positive integers.")
    if max(dims) > query_embeds.shape[-1]:
        raise ValueError(f"matryoshka_dims cannot exceed the embedding width {query_embeds.shape[-1]}.")

    total_loss = jnp.float32(0.0)
    all_metrics: dict[str, jax.Array] = {}
    for dim in dims:
        q = query_embeds[:, :dim]
        p = positive_embeds[:, :dim]
        n = negative_embeds[:, :dim] if negative_embeds is not None else None
        if normalize:
            q, p = _l2_normalize(q), _l2_normalize(p)
            if n is not None:
                n = _l2_normalize(n)
        dim_loss, dim_metrics = loss_fn(q, p, n, **loss_kwargs) if n is not None else loss_fn(q, p, **loss_kwargs)
        total_loss = total_loss + dim_loss
        for k, v in dim_metrics.items():
            all_metrics[f"{k}_dim{dim}"] = v
    return total_loss / len(dims), all_metrics


def _missing_triplet_negative_metrics() -> tuple[jax.Array, dict[str, jax.Array]]:
    """Return neutral triplet metrics when no negative examples are present."""
    return jnp.float32(0.0), {"fraction_active_triplets": jnp.float32(0.0)}


def _embed_batch(
    module,
    input_ids: jax.Array,
    attention_mask: jax.Array,
    normalize: bool = True,
) -> jax.Array:
    """Forward-pass a batch through ``module`` and optionally L2-normalize embeddings."""
    embeds = module(input_ids=input_ids, attention_mask=attention_mask).embeddings
    return _l2_normalize(embeds) if normalize else embeds


def _validate_training_candidates(batch, loss_type: str, rows: int) -> None:
    if batch.get("negative_input_ids") is None:
        if loss_type == "triplet":
            raise ValueError(
                "Triplet training requires explicit negatives. Set negative_field or pass negative_input_ids."
            )
        if rows < 2:
            raise ValueError("In-batch negatives require at least two rows per microbatch or explicit negatives.")


_LOSS_FNS = {"infonce": infonce_loss, "mnrl": mnrl_loss, "triplet": triplet_loss}


def _embedding_loss_values(
    *,
    module,
    batch: dict[str, jax.Array],
    loss_type: str,
    temperature: float,
    margin: float,
    normalize: bool,
    matryoshka_dims: list[int] | None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Encode query/positive/(optional) negative streams and compute the selected contrastive loss."""
    base_loss_fn = _LOSS_FNS[loss_type]
    q_embeds = _embed_batch(module, batch["query_input_ids"], batch["query_attention_mask"], normalize=normalize)
    p_embeds = _embed_batch(module, batch["positive_input_ids"], batch["positive_attention_mask"], normalize=normalize)
    n_embeds = (
        _embed_batch(module, batch["negative_input_ids"], batch["negative_attention_mask"], normalize=normalize)
        if "negative_input_ids" in batch
        else None
    )
    loss_kwargs = {"temperature": temperature} if loss_type in ("infonce", "mnrl") else {"margin": margin}
    if loss_type == "triplet" and n_embeds is None:
        return _missing_triplet_negative_metrics()
    if matryoshka_dims is not None:
        return matryoshka_loss(
            base_loss_fn, q_embeds, p_embeds, n_embeds, matryoshka_dims, normalize=normalize, **loss_kwargs
        )
    if n_embeds is not None:
        return base_loss_fn(q_embeds, p_embeds, n_embeds, **loss_kwargs)
    return base_loss_fn(q_embeds, p_embeds, **loss_kwargs)


def _validate_embedding_batch(batch, minibatch_size: int | None, is_training: bool, *, loss_type: str, **_kwargs):
    if is_training:
        _validate_training_candidates(batch, loss_type, int(minibatch_size))
    elif loss_type != "triplet":
        _validate_training_candidates(batch, loss_type, batch["query_input_ids"].shape[0])


def _compute_embedding_objective(
    module,
    minibatch: dict[str, jax.Array],
    *,
    is_training: bool,
    extra_ctx: tp.Any,
    loss_type: str,
    temperature: float,
    margin: float,
    normalize: bool,
    matryoshka_dims: list[int] | None,
) -> tuple[jax.Array, LossMetrics]:
    del is_training, extra_ctx
    loss, extra_metrics = _embedding_loss_values(
        module=module,
        batch=minibatch,
        loss_type=loss_type,
        temperature=temperature,
        margin=margin,
        normalize=normalize,
        matryoshka_dims=matryoshka_dims,
    )
    return loss, LossMetrics(
        loss=loss,
        accuracy=extra_metrics.get("contrastive_accuracy"),
        other_metrics=extra_metrics,
    )


_EMBEDDING_OBJECTIVE = StepObjective(
    name="embedding",
    compute_loss=_compute_embedding_objective,
    sharding_mode="constraint",
    validate_batch=_validate_embedding_batch,
    eval_assert_sizes=False,
)


def embedding_training_step(
    state: EasyDeLState,
    batch: dict[str, jax.Array],
    loss_type: str = "infonce",
    temperature: float = 0.05,
    margin: float = 0.2,
    normalize: bool = True,
    matryoshka_dims: list[int] | None = None,
    learning_rate_fn: optax.Schedule | None = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    loss_config: LossConfig | None = None,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
) -> tuple[EasyDeLState, LossMetrics]:
    """Run one contrastive embedding training step."""
    return tp.cast(
        tuple[EasyDeLState, LossMetrics],
        StepEngine.run_step(
            _EMBEDDING_OBJECTIVE,
            state,
            batch,
            is_training=True,
            loss_config=loss_config,
            learning_rate_fn=learning_rate_fn,
            partition_spec=partition_spec,
            gradient_accumulation_steps=gradient_accumulation_steps,
            straight_through_emulator=straight_through_emulator,
            objective_kwargs={
                "loss_type": loss_type,
                "temperature": temperature,
                "margin": margin,
                "normalize": normalize,
                "matryoshka_dims": matryoshka_dims,
            },
        ),
    )


def embedding_evaluation_step(
    state: EasyDeLState,
    batch: dict[str, jax.Array],
    loss_type: str = "infonce",
    temperature: float = 0.05,
    margin: float = 0.2,
    normalize: bool = True,
    matryoshka_dims: list[int] | None = None,
    partition_spec: PartitionSpec | None = None,
) -> LossMetrics:
    """Evaluate the contrastive objective without gradients or optimizer updates."""
    return tp.cast(
        LossMetrics,
        StepEngine.run_step(
            _EMBEDDING_OBJECTIVE,
            state,
            batch,
            is_training=False,
            partition_spec=partition_spec,
            objective_kwargs={
                "loss_type": loss_type,
                "temperature": temperature,
                "margin": margin,
                "normalize": normalize,
                "matryoshka_dims": matryoshka_dims,
            },
        ),
    )


def _embedding_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
    """Build a cache key for the embedding scheduled-loss compilation."""
    return scheduled_loss_cache_key(
        call,
        value_fields=("loss_type", "temperature", "margin", "normalize", "matryoshka_dims", "partition_spec"),
        object_fields=("straight_through_emulator",),
    )


def _make_embedding_scheduled_loss(call):
    """Build a SpectraX-scheduled embedding scalar-loss closure for ``call``."""
    loss_type = call.get("loss_type", "infonce")
    temperature = call.get("temperature", 0.05)
    margin = call.get("margin", 0.2)
    normalize = call.get("normalize", True)
    matryoshka_dims = call.get("matryoshka_dims")

    def _compute(module, batch):
        with jax.named_scope("easydel/trainer/embedding/scheduled_loss/compute_contrastive_loss"):
            _validate_training_candidates(batch, loss_type, batch["query_input_ids"].shape[0])
            loss, _ = _embedding_loss_values(
                module=module,
                batch=batch,
                loss_type=loss_type,
                temperature=temperature,
                margin=margin,
                normalize=normalize,
                matryoshka_dims=matryoshka_dims,
            )
            return loss

    return StepEngine.build_scheduled_loss(call, name="embedding", compute_fn=_compute)


StepEngine.register_scheduled_adapter(
    embedding_training_step,
    name="embedding",
    make_loss=_make_embedding_scheduled_loss,
    make_cache_key=_embedding_scheduled_loss_cache_key,
)
