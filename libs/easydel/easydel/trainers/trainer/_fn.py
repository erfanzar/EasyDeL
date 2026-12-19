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
"""Core training and evaluation step functions backed by :class:`StepEngine`."""

import collections.abc
import typing as tp

import jax
import optax  # pyright: ignore[reportMissingTypeStubs]
from eformer.loggings import get_logger
from jax import numpy as jnp
from jax.sharding import PartitionSpec

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import CausalLMLossStrategy, ForCausalLMLoss, LossConfig, LossMetrics
from easydel.modules._base.causal_lm_module import BaseCausalLMModule

from .._step_engine import StepEngine, StepObjective
from ..training_utils import (
    _infer_batch_size,
    bind_scheduled_module,
    constrain_scheduled_batch,
    make_scheduled_module_binder,
    scheduled_loss_cache_key,
)

logger = get_logger(__name__)

# Per-row batch leaf carrying ``B / W`` (global rows over global valid tokens) so uniform
# microbatch averaging reproduces full-batch valid-token CE while keeping aux terms uniform.
_CE_TOKEN_SCALE_KEY = "__easydel_ce_token_scale__"


def _dft_causal_lm_metrics(
    logits: jax.Array,
    labels: jax.Array,
    ignore_index: int = -100,
    attention_mask: jax.Array | None = None,
) -> LossMetrics:
    """Compute the DFT SFT loss from logits and causal-LM labels in float32."""
    shift_logits = logits[:, :-1, :].astype(jnp.float32)
    shift_labels = labels[:, 1:]
    loss_mask = shift_labels != ignore_index
    if attention_mask is not None and attention_mask.shape == labels.shape:
        loss_mask = loss_mask & (attention_mask[:, 1:] != 0)
    safe_labels = jnp.where(loss_mask, shift_labels, 0)
    log_probs = jax.nn.log_softmax(shift_logits, axis=-1)
    token_logps = jnp.take_along_axis(log_probs, safe_labels[..., None], axis=-1).squeeze(-1)
    per_token_loss = -jax.lax.stop_gradient(jnp.exp(token_logps)) * token_logps
    weights = loss_mask.astype(jnp.float32)
    weight_sum = jnp.sum(weights, dtype=jnp.float32)
    denom = jnp.maximum(weight_sum, 1.0)
    loss = jnp.sum(per_token_loss * weights) / denom
    accuracy = jnp.sum((jnp.argmax(shift_logits, axis=-1) == safe_labels).astype(jnp.float32) * weights) / denom
    return LossMetrics(loss=loss, weight_sum=weight_sum, accuracy=accuracy)


def _compute_base_objective(
    module,
    minibatch: collections.abc.Mapping[str, jax.Array],
    *,
    loss_config: LossConfig | None,
    loss_type: str,
    split_count: tp.Callable | None,
    ce_scale: jax.Array | None = None,
    pop_ce_scale: bool = True,
    scope_prefix: str = "easydel/trainer/base/train_step/loss_fn",
) -> tuple[jax.Array, LossMetrics]:
    """Shared forward + loss + optional CE/aux split used by SPMD, DP-SPMD, and MPMD paths."""
    with jax.named_scope(f"{scope_prefix}/prepare_inputs"):
        if pop_ce_scale:
            minibatch = dict(minibatch)
            ce_scale = minibatch.pop(_CE_TOKEN_SCALE_KEY, None)
        call_batch = module.prepare_inputs_for_call(**minibatch)
        labels = call_batch.pop("labels", None)
    with jax.named_scope(f"{scope_prefix}/forward_and_loss"):
        if loss_type == "dft":
            dft_labels = labels if labels is not None else call_batch.get("input_ids", minibatch.get("input_ids"))
            outputs = module(**call_batch)
            metrics = _dft_causal_lm_metrics(
                outputs.logits,
                dft_labels,
                ignore_index=-100 if loss_config is None else loss_config.ignore_index,
                attention_mask=call_batch.get("attention_mask", minibatch.get("attention_mask")),
            )
            outputs = outputs.replace(loss=metrics.loss)
        else:
            outputs, metrics = module.compute_loss(labels=labels, loss_config=loss_config, **call_batch)
    loss = outputs.loss
    if ce_scale is not None and split_count is not None:
        loss, metrics = _split_ce_aux_objective(loss, metrics, ce_scale, split_count, minibatch)
    return loss, metrics


def _prepare_base_train_batch(
    state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    gradient_accumulation_steps: int,
    use_dp_spmd: bool,
    *,
    loss_config: LossConfig | None,
    loss_type: str,
):
    """Attach valid-token microbatch weighting and optional CE/aux split scale leaf."""
    split_count = (
        _ce_aux_split_count({"loss_config": loss_config, "loss_type": loss_type, "state": state})
        if (gradient_accumulation_steps > 1 or use_dp_spmd)
        else None
    )
    weight_fn = _make_base_spmd_weight(
        {"loss_config": loss_config, "loss_type": loss_type, "state": state, "batch": batch}
    )
    if split_count is not None:
        # Added after the weight decision so the aux probe sees the original batch.
        batch = dict(batch)
        batch[_CE_TOKEN_SCALE_KEY] = _ce_token_scale_leaf(split_count, batch)
    return batch, weight_fn, split_count


def _base_objective_compute(
    module,
    minibatch: collections.abc.Mapping[str, jax.Array],
    *,
    is_training: bool,
    extra_ctx: tp.Any,
    loss_config: LossConfig | None,
    loss_type: str,
) -> tuple[jax.Array, LossMetrics]:
    scope = f"easydel/trainer/base/{'train_step' if is_training else 'eval_step'}/loss_fn"
    return _compute_base_objective(
        module,
        minibatch,
        loss_config=loss_config,
        loss_type=loss_type,
        split_count=extra_ctx,
        scope_prefix=scope,
    )


_BASE_OBJECTIVE = StepObjective(
    name="base",
    compute_loss=_base_objective_compute,
    sharding_mode="batch",
    prepare_train_batch=_prepare_base_train_batch,
    use_dp_spmd=True,
)


def base_step(
    state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    loss_config: LossConfig | None = None,
    learning_rate_fn: optax.Schedule = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    is_training: bool = True,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
    loss_type: str = "nll",
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Run the shared base trainer loss path for train or eval."""
    return StepEngine.run_step(
        _BASE_OBJECTIVE,
        state,
        batch,
        is_training=is_training,
        loss_config=loss_config,
        learning_rate_fn=learning_rate_fn,
        partition_spec=partition_spec,
        gradient_accumulation_steps=gradient_accumulation_steps,
        straight_through_emulator=straight_through_emulator,
        objective_kwargs={"loss_config": loss_config, "loss_type": loss_type},
    )


def training_step(
    state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    loss_config: LossConfig | None = None,
    learning_rate_fn: optax.Schedule = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
    loss_type: str = "nll",
) -> tuple[EasyDeLState, LossMetrics]:
    """Perform one base trainer update step."""
    return tp.cast(
        tuple[EasyDeLState, LossMetrics],
        base_step(
            state=state,
            batch=batch,
            loss_config=loss_config,
            learning_rate_fn=learning_rate_fn,
            partition_spec=partition_spec,
            gradient_accumulation_steps=gradient_accumulation_steps,
            is_training=True,
            straight_through_emulator=straight_through_emulator,
            loss_type=loss_type,
        ),
    )


def evaluation_step(
    state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    loss_config: LossConfig | None = None,
    partition_spec: PartitionSpec | None = None,
    loss_type: str = "nll",
) -> LossMetrics:
    """Perform one base trainer evaluation step."""
    return tp.cast(
        LossMetrics,
        base_step(
            state=state,
            batch=batch,
            loss_config=loss_config,
            partition_spec=partition_spec,
            gradient_accumulation_steps=1,
            is_training=False,
            loss_type=loss_type,
        ),
    )


def _base_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
    """Build the cache key for a scheduled base-trainer loss specialization."""
    return scheduled_loss_cache_key(
        call,
        value_fields=("partition_spec", "loss_type"),
        object_fields=("loss_config", "straight_through_emulator"),
    )


def _make_base_scheduled_loss(call):
    """Build a scheduled ``(tree, batch) -> (loss, aux)`` closure for the base adapter."""
    loss_config = call.get("loss_config")
    partition_spec = call.get("partition_spec")
    loss_type = call.get("loss_type", "nll")
    split_count = _ce_aux_split_count(call)
    bind_module = make_scheduled_module_binder(call, binder_fn=bind_scheduled_module)

    def scheduled_loss(tree, batch):
        with jax.named_scope("easydel/trainer/base/scheduled_loss"):
            with jax.named_scope("easydel/trainer/base/scheduled_loss/bind_module"):
                module = bind_module(tree)
                batch = dict(batch)
                ce_scale = batch.pop(_CE_TOKEN_SCALE_KEY, None)
                batch = constrain_scheduled_batch(module, batch, partition_spec)
            loss, metrics = _compute_base_objective(
                module,
                batch,
                loss_config=loss_config,
                loss_type=loss_type,
                split_count=split_count,
                ce_scale=ce_scale,
                pop_ce_scale=False,
                scope_prefix="easydel/trainer/base/scheduled_loss",
            )
            aux = {
                name: value
                for name, value in (("z_loss", metrics.z_loss), ("accuracy", metrics.accuracy))
                if value is not None
            }
            if not aux:
                aux = {"loss_detached": jax.lax.stop_gradient(loss)}
            return loss, aux

    return scheduled_loss


def _base_scheduled_weight_semantics(loss_config, loss_type: str) -> str | None:
    """Classify whether the base-trainer loss is a valid-token mean."""
    if loss_type == "dft" or loss_config is None:
        return "masked"
    if getattr(loss_config, "mtp_only", False):
        return None
    reduction = getattr(loss_config, "reduction", None)
    if reduction == "mean":
        return "masked"
    if reduction is not None or bool(getattr(loss_config, "divide_weight_sum", False)):
        return None
    factor = getattr(loss_config, "loss_normalizing_factor", None)
    name = getattr(factor, "value", factor)
    if isinstance(name, str) and name in ("NUM_REAL_TARGET_TOKENS", "NO_WEIGHT_NUM_REAL_TARGET_TOKENS"):
        return "masked"
    return None


def _resolve_call_model(call):
    state = getattr(call, "state", None)
    if state is None:
        state = call.get("state")
    try:
        return state.model if state is not None else None
    except AttributeError:
        return None


def _model_uses_causal_lm_loss(call) -> bool:
    """Whether the call's model routes ``compute_loss`` to ``ForCausalLMLoss``."""
    model = _resolve_call_model(call)
    loss_fn = getattr(model, "loss_function", None)
    return loss_fn is ForCausalLMLoss or getattr(loss_fn, "__name__", None) == "ForCausalLMLoss"


def _has_reviewed_ce_only_forward(model_type: type) -> bool:
    """Accept inherited CLM forwards or explicit, concrete-class CE-only opt-ins."""
    return model_type.forward is BaseCausalLMModule.forward or bool(model_type.__dict__.get("_ce_only_forward", False))


def _make_base_spmd_weight(call):
    """Use token weights only when the objective provably has no unnormalized aux term."""
    if call.get("loss_type", "nll") == "dft":
        return _make_base_scheduled_weight(call)
    model = _resolve_call_model(call)
    reason = _token_weight_blocker(model, call)
    if reason is not None:
        logger.warn_once(
            f"Gradient accumulation / pipeline microbatches for {type(model).__name__} use the uniform microbatch mean "
            f"instead of valid-token weighting: {reason}."
        )
        return None
    return _make_base_scheduled_weight(call)


def _compute_loss_emits_aux(model, batch, loss_config) -> bool:
    """Abstractly trace ``compute_loss`` via ``jax.eval_shape`` and report whether aux loss is produced."""

    def _abstract(leaf):
        if hasattr(leaf, "shape") and hasattr(leaf, "dtype"):
            return jax.ShapeDtypeStruct(tuple(leaf.shape), leaf.dtype)
        return leaf

    def probe(minibatch):
        minibatch = {k: v for k, v in minibatch.items() if k != _CE_TOKEN_SCALE_KEY}
        call_batch = model.prepare_inputs_for_call(**minibatch)
        labels = call_batch.pop("labels", None)
        _, metrics = model.compute_loss(labels=labels, loss_config=loss_config, **call_batch)
        return dict(metrics.other_metrics or {})

    shapes = jax.eval_shape(probe, jax.tree_util.tree_map(_abstract, dict(batch)))
    return "aux_loss" in shapes or "mtp_loss" in shapes


def _token_weight_blocker(model, call) -> str | None:
    """Explain why valid-token microbatch weighting is unsafe, or return ``None`` when safe."""
    structural = _structural_clm_blocker(model)
    if structural is not None:
        return structural
    if _has_reviewed_ce_only_forward(type(model)) and getattr(model, "_router_aux_loss_feature", False) is None:
        return None
    batch = call.get("batch")
    if batch is None:
        batch = getattr(call, "batch", None)
    if batch is None:
        return "the forward may add an unnormalized auxiliary loss and no batch is available to prove otherwise"
    try:
        emits_aux = _compute_loss_emits_aux(model, batch, call.get("loss_config"))
    except (AttributeError, KeyError, NotImplementedError, RuntimeError, TypeError, ValueError) as exc:
        return (
            "the forward may add an unnormalized auxiliary loss and tracing compute_loss to check failed "
            f"({type(exc).__name__}: {exc})"
        )
    if emits_aux:
        return "compute_loss adds an unnormalized auxiliary loss (MoE router / MTP)"
    return None


def _make_base_scheduled_weight(call):
    """Build the per-microbatch valid-token weight callable for causal-LM losses."""
    loss_config = call.get("loss_config")
    loss_type = call.get("loss_type", "nll")
    count = _valid_token_count_fn(loss_config, loss_type)
    if count is None or (loss_type != "dft" and not _model_uses_causal_lm_loss(call)):
        return None

    def scheduled_weight(tree, batch):
        del tree
        return count(batch)

    return scheduled_weight


def _valid_token_count_fn(loss_config, loss_type: str):
    """Return ``batch -> scalar`` counting the tokens the causal-LM loss normalizes by."""
    semantics = _base_scheduled_weight_semantics(loss_config, loss_type)
    if semantics is None:
        return None
    ignore_index = -100 if loss_config is None else int(loss_config.ignore_index)
    shift = True if (loss_type == "dft" or loss_config is None) else bool(loss_config.shift_tokens)

    def count(batch):
        labels = batch.get("labels")
        if labels is None:
            labels = batch.get("input_ids")
        if labels is None:
            return jnp.asarray(1.0, dtype=jnp.float32)
        labels = jnp.asarray(labels)
        attention_mask = batch.get("attention_mask")
        if shift and labels.ndim >= 2 and labels.shape[-1] > 1:
            shift_labels = labels[..., 1:]
            if attention_mask is not None and jnp.shape(attention_mask) == labels.shape:
                attention_mask = attention_mask[..., 1:]
        else:
            shift_labels = labels
        valid = (shift_labels != ignore_index).astype(jnp.float32)
        if semantics == "valid_only":
            return jnp.sum(valid)
        if attention_mask is not None and jnp.shape(attention_mask) == jnp.shape(shift_labels):
            base = jnp.asarray(attention_mask, jnp.float32)
        else:
            base = valid
        return jnp.sum(base * valid)

    return count


def _structural_clm_blocker(model) -> str | None:
    """Reason the model's loss is not the standard causal-LM ``compute_loss``, else ``None``."""
    if not isinstance(model, BaseCausalLMModule):
        return "the model is not a BaseCausalLMModule"
    model_type = type(model)
    if model_type.compute_loss is not EasyDeLBaseModule.compute_loss:
        return "the model overrides compute_loss"
    if model_type.loss_strategy is not EasyDeLBaseModule.loss_strategy:
        return "the model overrides loss_strategy"
    try:
        if model.loss_function is not ForCausalLMLoss or type(model.loss_strategy) is not CausalLMLossStrategy:
            return "the model does not use the causal-LM loss"
    except AttributeError:
        return "the model does not expose a resolvable loss function"
    return None


def _ce_aux_split_count(call):
    """Valid-token count fn when the CE term can be token-weighted separately from aux, else ``None``."""
    loss_type = call.get("loss_type", "nll")
    if loss_type == "dft":
        return None
    if _structural_clm_blocker(_resolve_call_model(call)) is not None:
        return None
    return _valid_token_count_fn(call.get("loss_config"), loss_type)


def _ce_token_scale_leaf(count, batch) -> jax.Array:
    """Per-row ``B / W`` leaf for the full batch (``0`` when the batch has no valid tokens)."""
    rows = _infer_batch_size(batch)
    total = jnp.asarray(count(batch), jnp.float32)
    value = jnp.where(total > 0, jnp.float32(rows) / jnp.maximum(total, 1.0), jnp.float32(0.0))
    return jnp.full((rows,), value, dtype=jnp.float32)


def _split_ce_aux_objective(loss, metrics, scale_leaf, count, minibatch):
    """Rescale only the CE part of ``loss = CE + aux`` by ``w_i * B / (W * rows_i)``."""
    aux = (getattr(metrics, "other_metrics", None) or {}).get("aux_loss")
    if scale_leaf is None or aux is None:
        return loss, metrics
    rows = scale_leaf.shape[0]
    ce = loss - aux
    scale = jnp.asarray(count(minibatch), jnp.float32) * jnp.mean(scale_leaf) / jnp.float32(rows)
    objective = ce * scale.astype(ce.dtype) + aux

    def _scaled(value):
        if value is None:
            return None
        value = jnp.asarray(value)
        return value * scale.astype(value.dtype)

    metrics = metrics.replace(
        loss=jax.lax.stop_gradient(objective),
        accuracy=_scaled(metrics.accuracy),
        z_loss=_scaled(metrics.z_loss),
    )
    return objective, metrics


def _base_scheduled_prepare_batch(call):
    """Attach the CE token-scale leaf when the scheduled loss may need the CE/aux split."""
    batch = dict(call.batch)
    batch.pop(_CE_TOKEN_SCALE_KEY, None)
    count = _ce_aux_split_count(call)
    if count is not None:
        batch[_CE_TOKEN_SCALE_KEY] = _ce_token_scale_leaf(count, batch)
    return batch


StepEngine.register_scheduled_adapter(
    training_step,
    name="base",
    make_loss=_make_base_scheduled_loss,
    make_cache_key=_base_scheduled_loss_cache_key,
    has_aux=True,
    prepare_batch=_base_scheduled_prepare_batch,
    make_microbatch_weight=_make_base_spmd_weight,
)
