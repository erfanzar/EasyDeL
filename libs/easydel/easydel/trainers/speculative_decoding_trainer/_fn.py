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
"""Compiled step functions for speculative-decoding drafter training."""

from __future__ import annotations

import collections.abc
import inspect
import typing as tp

import jax
import optax  # pyright: ignore[reportMissingTypeStubs]
import spectrax as spx
from jax import numpy as jnp
from jax.sharding import PartitionSpec

from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics
from easydel.infra.sequence_packing import packed_segment_ids_from_mask_info

from ..training_utils import (
    ScheduledLossAdapter,
    bind_scheduled_module,
    constrain_batch_sharding,
    filter_kwargs_for_callable,
    make_assertions_and_get_sizes,
    make_scheduled_module_binder,
    minibatch_call,
    register_scheduled_loss_adapter,
    sanitize_model_call_kwargs,
    scheduled_loss_cache_key,
    stop_gradient_tree,
    sync_module_schedule_config,
    update_metrics,
    update_state_respectfully,
)

_TARGET_BATCH_KEYS = (
    "target_logits",
    "_target_logits",
    "target_hidden_states",
    "_target_hidden_states",
    "target_last_hidden_state",
    "_target_last_hidden_state",
)
_POOLED_NUM_PREFIX = "_pooled_num/"
_POOLED_DEN_PREFIX = "_pooled_den/"
_POOLED_ACCURACY_FIELD = "accuracy"


def _first_present(*values: tp.Any) -> tp.Any:
    return next((v for v in values if v is not None), None)


def _strip_forward_only_keys(batch: collections.abc.Mapping[str, tp.Any]) -> dict[str, tp.Any]:
    drop = {"labels", "completion_mask", "assistant_masks", "loss_mask", *_TARGET_BATCH_KEYS}
    return {k: v for k, v in batch.items() if k not in drop}


def _lookup_output_path(output: tp.Any, path: str | None) -> tp.Any:
    if path is None:
        return None
    value = output
    for part in path.split("."):
        if value is None:
            return None
        value = value.get(part) if isinstance(value, collections.abc.Mapping) else getattr(value, part, None)
    return value


def _extract_logits(output: tp.Any, *, attr: str | None, role: str) -> jax.Array:
    if isinstance(output, jax.Array) or (hasattr(output, "shape") and hasattr(output, "dtype")):
        return output
    if attr is not None:
        if (val := _lookup_output_path(output, attr)) is None:
            raise TypeError(f"{role} output does not expose logits at `{attr}`.")
        return val
    for candidate in ("draft_logits", "mtp_logits", "logits"):
        if (val := _lookup_output_path(output, candidate)) is not None:
            return val
    raise TypeError(f"Could not infer {role} logits; set the corresponding logits attribute in the config.")


def _resolve_method_and_sig_source(module: tp.Any, method_name: str | None) -> tuple[tp.Any, tp.Any]:
    uses_call = method_name in (None, "", "__call__", "forward")
    method = module.__call__ if uses_call else getattr(module, method_name)
    return method, (getattr(module, "forward", method) if uses_call else method)


def _call_module_or_method(
    module: tp.Any,
    batch: collections.abc.Mapping[str, tp.Any],
    *,
    method_name: str | None,
    output_hidden_states: bool = False,
    extra_kwargs: collections.abc.Mapping[str, tp.Any] | None = None,
) -> tp.Any:
    method, sig_source = _resolve_method_and_sig_source(module, method_name)
    kwargs = _strip_forward_only_keys(batch)
    if output_hidden_states:
        kwargs["output_hidden_states"] = True
    if extra_kwargs:
        kwargs.update(extra_kwargs)
    return method(**sanitize_model_call_kwargs(filter_kwargs_for_callable(sig_source, kwargs)))


def _module_accepts_block_loss_kwargs(module: tp.Any, method_name: str | None) -> bool:
    _, sig_source = _resolve_method_and_sig_source(module, method_name)
    has_bs = getattr(getattr(module, "config", None), "block_size", None) is not None
    try:
        params = inspect.signature(sig_source).parameters
    except (TypeError, ValueError):
        return has_bs
    if "loss_mask" in params or "return_block_outputs" in params:
        return True
    return has_bs and any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _module_accepts_return_logits(module: tp.Any, method_name: str | None) -> bool:
    _, sig_source = _resolve_method_and_sig_source(module, method_name)
    try:
        return "return_logits" in inspect.signature(sig_source).parameters
    except (TypeError, ValueError):
        return False


def _deepspec_block_loss_requires_target_distribution(config: tp.Any) -> bool:
    if config is None:
        return True
    return (
        float(getattr(config, "l1_loss_alpha", 0.0)) > 0.0 or float(getattr(config, "confidence_head_alpha", 0.0)) > 0.0
    )


def _select_target_context_hidden_states(hidden_states: tp.Any, layer_ids: tp.Sequence[int] | None) -> tp.Any:
    if hidden_states is None or layer_ids is None or not isinstance(hidden_states, list | tuple):
        return hidden_states
    return jnp.concatenate([hidden_states[0 if int(i) == -1 else int(i) + 1] for i in layer_ids], axis=-1)


def _target_num_hidden_layers(target_module: tp.Any) -> int | None:
    cfg = getattr(target_module, "config", None)
    if cfg is None:
        return None
    for cand in (cfg, getattr(cfg, "text_config", None)):
        if (val := getattr(cand, "num_hidden_layers", None)) is not None:
            return int(val)
    return None


def _target_layer_ids_are_final(
    target_module: tp.Any, layer_ids: tp.Sequence[int] | None, target_num_hidden_layers: int | None = None
) -> bool:
    if layer_ids is None or len(tuple(layer_ids)) != 1:
        return False
    num_layers = (
        target_num_hidden_layers if target_num_hidden_layers is not None else _target_num_hidden_layers(target_module)
    )
    return num_layers is not None and int(next(iter(layer_ids))) == num_layers - 1


def _chain_method_name(module: tp.Any, method_name: str | None, num_draft_tokens: int) -> str | None:
    if method_name in (None, ""):
        return None
    if method_name == "auto":
        if num_draft_tokens <= 1 or not callable(getattr(module, "compute_mtp_chain", None)):
            return None
        method_name = "compute_mtp_chain"
    if method_name == "compute_mtp_chain" and callable(has_mtp := getattr(module, "has_mtp", None)) and not has_mtp():
        return None
    return method_name


def _draft_step_counts(module: tp.Any, requested: int | None, method: str | None, layout: str) -> tuple[int, int]:
    default = getattr(getattr(module, "config", None), "ttt_length", None)
    cap = int(requested if requested is not None else default or 1)
    multi = layout != "auto" or _chain_method_name(module, method, cap) is not None
    return cap, cap if multi else 1


def _call_chain_method(
    module: tp.Any,
    method_name: str,
    base_outputs: tp.Any,
    batch: collections.abc.Mapping[str, tp.Any],
    num_draft_tokens: int,
) -> jax.Array | None:
    if (input_ids := batch.get("input_ids")) is None:
        raise ValueError(f"`{method_name}` requires `input_ids` in the batch.")
    method = getattr(module, method_name)
    kwargs: dict[str, tp.Any] = {}
    try:
        params = inspect.signature(method).parameters
        has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        for key in ("attention_mask", "mask_info", "position_ids"):
            if (val := batch.get(key)) is not None and (has_kw or key in params):
                kwargs[key] = val
    except (TypeError, ValueError):
        if (am := batch.get("attention_mask")) is not None:
            kwargs["attention_mask"] = am
    return method(base_outputs, input_ids, int(num_draft_tokens), **kwargs)


def _normalize_draft_logits(
    draft_logits: jax.Array,
    target_logits: jax.Array,
    *,
    num_draft_tokens: int,
    draft_logits_layout: str = "auto",
) -> jax.Array:
    """Convert drafter logits to ``[draft_steps, batch, sequence, vocab]``."""
    if draft_logits.ndim == target_logits.ndim:
        return draft_logits[None, ...]
    if draft_logits.ndim != target_logits.ndim + 1:
        raise ValueError(
            "Drafter logits must be [batch, sequence, vocab] or include one draft-step axis; "
            f"got {draft_logits.shape} vs target {target_logits.shape}."
        )
    layouts = {"KBSV": 0, "BKSV": 1, "BSKV": 2}
    shape = draft_logits.shape
    valid = [name for name, ax in layouts.items() if shape[:ax] + shape[ax + 1 :] == target_logits.shape]
    if draft_logits_layout == "auto" and valid:
        if len(valid) > 1 and any(shape[layouts[n]] != 1 for n in valid):
            raise ValueError(f"Ambiguous draft logits {shape}. Set draft_logits_layout to one of {valid}.")
        draft_logits_layout = valid[0]
    if draft_logits_layout not in valid:
        raise ValueError(
            f"Draft logits {shape} with draft_logits_layout={draft_logits_layout!r} "
            f"do not match target shape {target_logits.shape}."
        )
    return jnp.moveaxis(draft_logits, layouts[draft_logits_layout], 0)[: int(num_draft_tokens)]


def _resolve_draft_logits(
    module: tp.Any,
    drafter_outputs: tp.Any,
    batch: collections.abc.Mapping[str, tp.Any],
    *,
    target_logits: jax.Array,
    draft_logits_attr: str | None,
    draft_chain_method: str | None,
    num_draft_tokens: int,
    draft_logits_layout: str = "auto",
) -> jax.Array:
    if (chain_name := _chain_method_name(module, draft_chain_method, num_draft_tokens)) is not None:
        if (
            chain_logits := _call_chain_method(module, chain_name, drafter_outputs, batch, num_draft_tokens)
        ) is not None:
            return _normalize_draft_logits(
                chain_logits, target_logits, num_draft_tokens=num_draft_tokens, draft_logits_layout=draft_logits_layout
            )
    logits = _extract_logits(drafter_outputs, attr=draft_logits_attr, role="drafter")
    return _normalize_draft_logits(
        logits, target_logits, num_draft_tokens=num_draft_tokens, draft_logits_layout=draft_logits_layout
    )


def _masked_sum(value: jax.Array, weights: jax.Array) -> jax.Array:
    return jnp.sum(value.astype(jnp.float32) * weights.astype(jnp.float32))


def _ratio_value(numerator: jax.Array, count: jax.Array) -> jax.Array:
    num = jnp.asarray(numerator, dtype=jnp.float32)
    cnt = jnp.asarray(count, dtype=jnp.float32)
    has_obs = cnt > 0.0
    return jnp.where(
        has_obs,
        num / jnp.where(has_obs, cnt, jnp.asarray(1.0, dtype=jnp.float32)),
        jnp.asarray(jnp.nan, dtype=jnp.float32),
    )


def _pooled_ratio(
    metrics: dict[str, jax.Array], name: str, numerator: jax.Array, count: jax.Array, *, emit_value: bool = True
) -> jax.Array:
    num, cnt = jnp.asarray(numerator, dtype=jnp.float32), jnp.asarray(count, dtype=jnp.float32)
    val = _ratio_value(num, cnt)
    if emit_value:
        metrics[name] = val
    metrics[_POOLED_NUM_PREFIX + name] = num
    metrics[_POOLED_DEN_PREFIX + name] = cnt
    return val


def _finalize_pooled_metrics(metrics: LossMetrics) -> LossMetrics:
    other = metrics.other_metrics
    if not other:
        return metrics
    nums, dens, out = {}, {}, {}
    for k, v in other.items():
        if k.startswith(_POOLED_NUM_PREFIX):
            nums[k[len(_POOLED_NUM_PREFIX) :]] = v
        elif k.startswith(_POOLED_DEN_PREFIX):
            dens[k[len(_POOLED_DEN_PREFIX) :]] = v
        else:
            out[k] = v
    accuracy = metrics.accuracy
    for name, num in nums.items():
        val = _ratio_value(num, dens[name])
        if name == _POOLED_ACCURACY_FIELD:
            accuracy = val
        else:
            out[name] = val
    return metrics.replace(other_metrics=out, accuracy=accuracy)


def _loss_mask_from_batch(batch: collections.abc.Mapping[str, tp.Any]) -> jax.Array | None:
    if (
        lm := _first_present(batch.get("completion_mask"), batch.get("loss_mask"), batch.get("assistant_masks"))
    ) is not None:
        return lm
    if (labels := batch.get("labels")) is not None:
        return (labels != -100).astype(jnp.float32)
    if (am := batch.get("attention_mask")) is not None:
        return am
    return jnp.ones_like(ids, dtype=jnp.float32) if (ids := batch.get("input_ids")) is not None else None


def _resolve_segment_ids(segment_ids: jax.Array | None, mask_info: tp.Any, seq_len: int) -> jax.Array | None:
    if segment_ids is not None:
        return segment_ids
    return packed_segment_ids_from_mask_info(mask_info, seq_len) if mask_info is not None else None


def _aligned_step_weights(
    batch_size: int,
    max_tokens: int,
    target_offset: int,
    *,
    attention_mask: jax.Array | None,
    loss_mask: jax.Array | None,
    hard_labels: jax.Array | None,
    resolved_segments: jax.Array | None,
) -> tuple[jax.Array, jax.Array | None]:
    """Compute active-token weights and aligned labels for one draft step offset."""
    weights = jnp.ones((batch_size, max_tokens), dtype=jnp.float32)
    sl = slice(target_offset + 1, target_offset + 1 + max_tokens)
    if attention_mask is not None:
        weights = weights * attention_mask[:, sl].astype(jnp.float32)
    if loss_mask is not None:
        weights = weights * loss_mask[:, sl].astype(jnp.float32)
    if resolved_segments is not None:
        src = resolved_segments[:, :max_tokens]
        same = src >= 0
        for k in range(1, target_offset + 2):
            same = same & (src == resolved_segments[:, k : k + max_tokens])
        weights = weights * same.astype(jnp.float32)
    aligned_labels = None
    if hard_labels is not None:
        aligned_labels = hard_labels[:, sl]
        weights = weights * (aligned_labels != -100).astype(jnp.float32)
    return weights, aligned_labels


def _aligned_step_components(
    draft_logits: jax.Array,
    target_logits: jax.Array,
    *,
    labels: jax.Array | None,
    input_ids: jax.Array | None,
    attention_mask: jax.Array | None,
    loss_mask: jax.Array | None,
    temperature: float,
    target_offset: int,
    segment_ids: jax.Array | None = None,
    mask_info: tp.Any = None,
) -> dict[str, jax.Array]:
    if target_offset < 0:
        raise ValueError("`target_offset` must be non-negative.")
    max_tokens = min(int(draft_logits.shape[1]), int(target_logits.shape[1]) - target_offset - 1)
    if max_tokens <= 0:
        raise ValueError(
            f"Sequence length is too short for the configured draft-target offset ({target_offset}) "
            f"and shapes {draft_logits.shape}, {target_logits.shape}."
        )
    student = draft_logits[:, :max_tokens, :].astype(jnp.float32)
    teacher = target_logits[:, target_offset : target_offset + max_tokens, :].astype(jnp.float32)
    resolved_segments = _resolve_segment_ids(segment_ids, mask_info, int(target_logits.shape[1]))
    weights, aligned_labels = _aligned_step_weights(
        int(student.shape[0]),
        max_tokens,
        target_offset,
        attention_mask=attention_mask,
        loss_mask=loss_mask,
        hard_labels=labels if labels is not None else input_ids,
        resolved_segments=resolved_segments,
    )

    temp = jnp.asarray(temperature, dtype=jnp.float32)
    t_lp = jax.nn.log_softmax(teacher / temp, axis=-1)
    t_p = jnp.exp(t_lp)
    s_lp_t = jax.nn.log_softmax(student / temp, axis=-1)
    s_p_t = jnp.exp(s_lp_t)
    pos_t = t_p > 0.0
    zero = jnp.asarray(0.0, dtype=jnp.float32)
    kl = jnp.sum(t_p * (jnp.where(pos_t, t_lp, zero) - jnp.where(pos_t, s_lp_t, zero)), axis=-1) * (temp**2)
    exp_acc = jnp.sum(jnp.minimum(t_p, s_p_t), axis=-1)

    t_top, d_top = jnp.argmax(teacher, axis=-1), jnp.argmax(student, axis=-1)
    acc_match = (t_top == d_top).astype(jnp.float32)
    t_prob_d = jnp.take_along_axis(jax.nn.softmax(teacher, axis=-1), d_top[..., None], axis=-1).squeeze(-1)

    if aligned_labels is None:
        ce = correct = jnp.zeros_like(kl)
    else:
        safe_l = jnp.where(aligned_labels != -100, aligned_labels, 0)
        ce = -jnp.take_along_axis(jax.nn.log_softmax(student, axis=-1), safe_l[..., None], axis=-1).squeeze(-1)
        correct = (d_top == safe_l).astype(jnp.float32)

    return {
        "weight_sum": jnp.sum(weights),
        "kl_num": _masked_sum(kl, weights),
        "ce_num": _masked_sum(ce, weights),
        "accuracy_num": _masked_sum(correct, weights),
        "accept_rate_num": _masked_sum(exp_acc, weights),
        "acceptance_num": _masked_sum(acc_match, weights),
        "target_prob_num": _masked_sum(t_prob_d, weights),
    }


def _resolve_block_logits(output: tp.Any) -> jax.Array | None:
    if (bl := _lookup_output_path(output, "block_logits")) is not None:
        return bl
    dl = _lookup_output_path(output, "draft_logits")
    return dl if (dl is not None and getattr(dl, "ndim", None) == 4) else None


def _binary_cross_entropy_with_logits(logits: jax.Array, targets: jax.Array) -> jax.Array:
    logits, targets = logits.astype(jnp.float32), targets.astype(jnp.float32)
    return jnp.maximum(logits, 0.0) - logits * targets + jnp.log1p(jnp.exp(-jnp.abs(logits)))


def _deepspec_block_loss(output: tp.Any, config: tp.Any) -> tuple[jax.Array, LossMetrics] | None:
    """Compute DSpark/DFlash native block loss when block outputs are available."""
    block_logits = _resolve_block_logits(output)
    target_ids = _lookup_output_path(output, "target_ids")
    eval_mask = _lookup_output_path(output, "eval_mask")
    if block_logits is None or target_ids is None or eval_mask is None:
        return None

    block_logits = block_logits.astype(jnp.float32)
    target_ids = target_ids.astype(jnp.int32)
    eval_mask = eval_mask.astype(jnp.float32)
    block_size, vocab_size = int(block_logits.shape[-2]), int(block_logits.shape[-1])

    loss_w = eval_mask
    if (gamma := getattr(config, "loss_decay_gamma", None)) is not None and float(gamma) > 0.0:
        loss_w = loss_w * jnp.exp(-jnp.arange(block_size, dtype=jnp.float32).reshape(1, 1, block_size) / float(gamma))

    safe_t = jnp.clip(target_ids, 0, vocab_size - 1)
    ce_tokens = -jnp.take_along_axis(jax.nn.log_softmax(block_logits, axis=-1), safe_t[..., None], axis=-1).squeeze(-1)
    ce_den = jnp.maximum(jnp.sum(loss_w), jnp.asarray(1.0, dtype=jnp.float32))
    ce_loss = _masked_sum(ce_tokens, loss_w) / ce_den

    draft_top = jnp.argmax(block_logits, axis=-1).astype(jnp.int32)
    eval_count = jnp.sum(eval_mask)
    pooled: dict[str, jax.Array] = {}
    accuracy = _pooled_ratio(
        pooled,
        _POOLED_ACCURACY_FIELD,
        _masked_sum((draft_top == safe_t).astype(jnp.float32), eval_mask),
        eval_count,
        emit_value=False,
    )

    aligned_t = _lookup_output_path(output, "aligned_target_logits")
    l1_loss = jnp.asarray(0.0, dtype=jnp.float32)
    accept_rate = jnp.zeros_like(eval_mask, dtype=jnp.float32)
    l1_alpha = float(getattr(config, "l1_loss_alpha", 0.0))
    if aligned_t is not None:
        l1_tok = jnp.sum(
            jnp.abs(jax.nn.softmax(block_logits, axis=-1) - jax.nn.softmax(aligned_t.astype(jnp.float32), axis=-1)),
            axis=-1,
        )
        l1_loss = _masked_sum(l1_tok, loss_w) / ce_den
        accept_rate = jnp.clip(1.0 - 0.5 * l1_tok, 0.0, 1.0)
    elif l1_alpha > 0.0:
        raise ValueError("DeepSpec block loss requires `aligned_target_logits` when `l1_loss_alpha > 0`.")

    conf_logits = _first_present(
        _lookup_output_path(output, "confidence_logits"), _lookup_output_path(output, "confidence_pred")
    )
    conf_loss = jnp.asarray(0.0, dtype=jnp.float32)
    conf_alpha = float(getattr(config, "confidence_head_alpha", 0.0))
    conf_metrics: dict[str, jax.Array] = {}
    if conf_logits is not None and conf_alpha > 0.0:
        if aligned_t is None:
            raise ValueError("DeepSpec confidence loss requires `aligned_target_logits`.")
        conf_targets = jax.lax.stop_gradient(accept_rate)
        conf_loss = _masked_sum(_binary_cross_entropy_with_logits(conf_logits, conf_targets), loss_w) / ce_den
        conf_probs = jax.nn.sigmoid(conf_logits.astype(jnp.float32))
        delta = conf_probs - conf_targets
        conf_metrics = {
            "confidence_abs_error": _masked_sum(jnp.abs(delta), loss_w) / ce_den,
            "confidence_bias": _masked_sum(delta, loss_w) / ce_den,
            "confidence_cumprod_bias": _masked_sum(
                jnp.cumprod(conf_probs * eval_mask, axis=-1) - jnp.cumprod(conf_targets * eval_mask, axis=-1), loss_w
            )
            / ce_den,
        }

    ce_alpha = float(getattr(config, "ce_loss_alpha", 1.0))
    total_loss = (
        jnp.asarray(ce_alpha, dtype=jnp.float32) * ce_loss
        + jnp.asarray(l1_alpha, dtype=jnp.float32) * l1_loss
        + jnp.asarray(conf_alpha, dtype=jnp.float32) * conf_loss
    )

    valid_blocks = (jnp.sum(eval_mask, axis=-1) > 0).astype(jnp.float32)
    if (bkm := _lookup_output_path(output, "block_keep_mask")) is not None:
        valid_blocks = valid_blocks * bkm.astype(jnp.float32)
    block_count = jnp.sum(valid_blocks)

    if aligned_t is not None:
        exp_acc_len = jnp.sum(jnp.cumprod(accept_rate * eval_mask, axis=-1), axis=-1)
        _pooled_ratio(pooled, "tau_probabilistic", _masked_sum(exp_acc_len + 1.0, valid_blocks), block_count)
        _pooled_ratio(pooled, "draft_accept_rate", _masked_sum(accept_rate, eval_mask), eval_count)
        greedy_match = (draft_top == jnp.argmax(aligned_t, axis=-1)).astype(jnp.float32)
        prefix_elig = jnp.cumprod(eval_mask, axis=-1)
        prefix_surv = jnp.cumprod(greedy_match * eval_mask, axis=-1)
        _pooled_ratio(pooled, "greedy_top1_match", _masked_sum(greedy_match, eval_mask), eval_count)
        _pooled_ratio(pooled, "tau_greedy", _masked_sum(jnp.sum(prefix_surv, axis=-1) + 1.0, valid_blocks), block_count)
        for s in range(block_size):
            sm = eval_mask[:, :, s]
            _pooled_ratio(pooled, f"draft_step{s + 1}_accept_rate", _masked_sum(accept_rate[:, :, s], sm), jnp.sum(sm))
            surv_m = prefix_elig[:, :, s]
            _pooled_ratio(
                pooled, f"greedy_survival_step{s + 1}", _masked_sum(prefix_surv[:, :, s], surv_m), jnp.sum(surv_m)
            )
            cond_m = surv_m if s == 0 else surv_m * prefix_surv[:, :, s - 1]
            _pooled_ratio(
                pooled, f"greedy_conditional_step{s + 1}", _masked_sum(greedy_match[:, :, s], cond_m), jnp.sum(cond_m)
            )

    other = {
        "spec_ce_loss": ce_loss,
        "deepspec_block_ce_loss": ce_loss,
        "deepspec_block_l1_loss": l1_loss,
        "deepspec_block_confidence_loss": conf_loss,
        "draft_steps": jnp.asarray(block_size, dtype=jnp.int32),
        **pooled,
        **conf_metrics,
    }
    return total_loss, LossMetrics(loss=total_loss, weight_sum=eval_count, accuracy=accuracy, other_metrics=other)


def speculative_draft_loss(
    draft_logits: jax.Array,
    target_logits: jax.Array,
    *,
    labels: jax.Array | None = None,
    input_ids: jax.Array | None = None,
    attention_mask: jax.Array | None = None,
    loss_mask: jax.Array | None = None,
    temperature: float = 1.0,
    alpha: float = 1.0,
    num_draft_tokens: int = 1,
    draft_logits_layout: str = "auto",
    draft_target_offset: int = 0,
    step_loss_decay: float | None = None,
    segment_ids: jax.Array | None = None,
    mask_info: tp.Any = None,
) -> tuple[jax.Array, LossMetrics]:
    """Compute the speculative-decoding objective ``alpha * KL + (1 - alpha) * CE`` and metrics."""
    chain = _normalize_draft_logits(
        draft_logits, target_logits, num_draft_tokens=num_draft_tokens, draft_logits_layout=draft_logits_layout
    )
    steps = int(chain.shape[0])
    zero = jnp.asarray(0.0, dtype=jnp.float32)
    totals = dict.fromkeys(
        ("weight_sum", "kl_num", "ce_num", "accuracy_num", "accept_rate_num", "acceptance_num", "target_prob_num"), zero
    )
    per_step: dict[str, jax.Array] = {}
    weighted_loss = step_weight_sum = zero
    alpha_val = jnp.asarray(alpha, dtype=jnp.float32)
    for step in range(steps):
        comp = _aligned_step_components(
            chain[step],
            target_logits,
            labels=labels,
            input_ids=input_ids,
            attention_mask=attention_mask,
            loss_mask=loss_mask,
            temperature=temperature,
            target_offset=int(draft_target_offset) + step,
            segment_ids=segment_ids,
            mask_info=mask_info,
        )
        cnt = comp["weight_sum"]
        den = jnp.maximum(cnt, jnp.asarray(1.0, dtype=jnp.float32))
        s_kl, s_ce = comp["kl_num"] / den, comp["ce_num"] / den
        per_step[f"draft_step{step + 1}_kl_loss"] = s_kl
        _pooled_ratio(per_step, f"draft_step{step + 1}_accept_rate", comp["accept_rate_num"], cnt)
        _pooled_ratio(per_step, f"draft_step{step + 1}_acceptance_match", comp["acceptance_num"], cnt)
        if step_loss_decay is not None:
            aw = jnp.where(cnt > 0.0, jnp.asarray(float(step_loss_decay) ** step, dtype=jnp.float32), zero)
            weighted_loss = weighted_loss + aw * (alpha_val * s_kl + (1.0 - alpha_val) * s_ce)
            step_weight_sum = step_weight_sum + aw
        for k, v in comp.items():
            totals[k] = totals[k] + v

    count = totals["weight_sum"]
    den = jnp.maximum(count, jnp.asarray(1.0, dtype=jnp.float32))
    kl_loss, ce_loss = totals["kl_num"] / den, totals["ce_num"] / den
    total_loss = (
        weighted_loss / jnp.maximum(step_weight_sum, jnp.asarray(1.0, dtype=jnp.float32))
        if step_loss_decay is not None
        else alpha_val * kl_loss + (1.0 - alpha_val) * ce_loss
    )
    other: dict[str, jax.Array] = {
        "spec_kl_loss": kl_loss,
        "spec_ce_loss": ce_loss,
        "draft_steps": jnp.asarray(steps, dtype=jnp.int32),
        "draft_step_loss_decay": jnp.asarray(step_loss_decay or 0.0, dtype=jnp.float32),
        **per_step,
    }
    _pooled_ratio(other, "draft_accept_rate", totals["accept_rate_num"], count)
    _pooled_ratio(other, "draft_acceptance_match", totals["acceptance_num"], count)
    _pooled_ratio(other, "target_prob_of_draft", totals["target_prob_num"], count)
    accuracy = _pooled_ratio(other, _POOLED_ACCURACY_FIELD, totals["accuracy_num"], count, emit_value=False)
    return total_loss, LossMetrics(loss=total_loss, weight_sum=count, accuracy=accuracy, other_metrics=other)


def _finalize_target_bundle(
    *,
    logits: tp.Any,
    hidden_states: tp.Any,
    last_hidden_state: tp.Any,
    use_last_hidden_as_context: bool,
    require_logits: bool,
    target_layer_ids: tp.Sequence[int] | None,
    outputs: tp.Any = None,
    pass_target_outputs: bool = False,
) -> dict[str, tp.Any]:
    result: dict[str, tp.Any] = {}
    if logits is not None:
        result["logits"] = stop_gradient_tree(logits)
    if last_hidden_state is None and isinstance(hidden_states, list | tuple) and hidden_states:
        last_hidden_state = hidden_states[-1]
    if hidden_states is not None:
        result["hidden_states"] = stop_gradient_tree(
            _select_target_context_hidden_states(hidden_states, target_layer_ids)
        )
    elif use_last_hidden_as_context and last_hidden_state is not None:
        result["hidden_states"] = jax.lax.stop_gradient(last_hidden_state)
    if last_hidden_state is not None and require_logits:
        result["last_hidden_state"] = jax.lax.stop_gradient(last_hidden_state)
    if outputs is not None and pass_target_outputs and require_logits:
        result["outputs"] = stop_gradient_tree(outputs)
    return result


def _target_forward_bundle_from_module(
    target_module: tp.Any,
    batch: collections.abc.Mapping[str, tp.Any],
    *,
    target_logits_attr: str,
    target_forward_method: str | None,
    target_output_hidden_states: bool,
    pass_target_outputs: bool,
    require_logits: bool = True,
    target_layer_ids: tp.Sequence[int] | None = None,
    target_num_hidden_layers: int | None = None,
) -> dict[str, tp.Any]:
    cached_logits = batch.get("_target_logits", batch.get("target_logits"))
    cached_hs = batch.get("_target_hidden_states", batch.get("target_hidden_states"))
    cached_last = batch.get("_target_last_hidden_state", batch.get("target_last_hidden_state"))
    use_last_ctx = _target_layer_ids_are_final(target_module, target_layer_ids, target_num_hidden_layers)
    has_ctx = cached_hs is not None or (use_last_ctx and cached_last is not None)
    can_cache = (
        cached_logits is not None and (not target_output_hidden_states or has_ctx or cached_last is not None)
    ) or (
        not require_logits
        and (cached_hs is not None or cached_last is not None)
        and (not target_output_hidden_states or has_ctx)
    )
    if can_cache:
        return _finalize_target_bundle(
            logits=cached_logits,
            hidden_states=cached_hs,
            last_hidden_state=cached_last,
            use_last_hidden_as_context=use_last_ctx,
            require_logits=require_logits,
            target_layer_ids=target_layer_ids,
        )
    outputs = _call_module_or_method(
        target_module,
        batch,
        method_name=target_forward_method,
        output_hidden_states=target_output_hidden_states and not use_last_ctx,
        extra_kwargs={"apply_lm_head": False} if not require_logits else None,
    )
    return _finalize_target_bundle(
        logits=_extract_logits(outputs, attr=target_logits_attr, role="target") if require_logits else None,
        hidden_states=_lookup_output_path(outputs, "hidden_states"),
        last_hidden_state=_lookup_output_path(outputs, "last_hidden_state"),
        use_last_hidden_as_context=use_last_ctx,
        require_logits=require_logits,
        target_layer_ids=target_layer_ids,
        outputs=outputs,
        pass_target_outputs=pass_target_outputs,
    )


def _speculative_loss_for_module(
    module: tp.Any,
    batch: collections.abc.Mapping[str, tp.Any],
    target_bundle: collections.abc.Mapping[str, tp.Any],
    *,
    temperature: float,
    alpha: float,
    target_logits_attr: str,
    draft_logits_attr: str | None,
    draft_chain_method: str | None,
    drafter_forward_method: str | None,
    num_draft_tokens: int,
    draft_target_offset: int,
    pass_target_outputs: bool,
    draft_logits_layout: str = "auto",
    expected_draft_steps: int | None = None,
) -> tuple[jax.Array, LossMetrics]:
    del target_logits_attr
    target_logits = target_bundle.get("logits")
    module_config = getattr(module, "config", None)
    extra: dict[str, tp.Any] = {}
    if "hidden_states" in target_bundle:
        extra["target_hidden_states"] = target_bundle["hidden_states"]
    loss_mask = _loss_mask_from_batch(batch)
    use_native_block = loss_mask is not None and _module_accepts_block_loss_kwargs(module, drafter_forward_method)
    if pass_target_outputs or (use_native_block and _deepspec_block_loss_requires_target_distribution(module_config)):
        if target_logits is not None:
            extra["target_logits"] = target_logits
        if "last_hidden_state" in target_bundle:
            extra["target_last_hidden_state"] = target_bundle["last_hidden_state"]
    if pass_target_outputs and "outputs" in target_bundle:
        extra["target_outputs"] = target_bundle["outputs"]
    if use_native_block:
        extra["loss_mask"] = loss_mask
        extra["return_block_outputs"] = True
    if _module_accepts_return_logits(module, drafter_forward_method):
        extra["return_logits"] = True

    drafter_outputs = _call_module_or_method(module, batch, method_name=drafter_forward_method, extra_kwargs=extra)
    if (block_loss := _deepspec_block_loss(drafter_outputs, module_config)) is not None:
        return block_loss
    if target_logits is None:
        raise ValueError("Speculative fallback loss requires target logits; enable target logits for this path.")
    draft_logits = _resolve_draft_logits(
        module,
        drafter_outputs,
        batch,
        target_logits=target_logits,
        draft_logits_attr=draft_logits_attr,
        draft_chain_method=draft_chain_method,
        num_draft_tokens=num_draft_tokens,
        draft_logits_layout=draft_logits_layout,
    )
    if expected_draft_steps is not None and draft_logits.shape[0] != expected_draft_steps:
        raise ValueError(
            f"Accumulation expected {expected_draft_steps} draft steps but got {draft_logits.shape[0]}. "
            "Set draft_logits_layout and num_draft_tokens to match the drafter output."
        )
    loss, metrics = speculative_draft_loss(
        draft_logits,
        target_logits,
        labels=batch.get("labels"),
        input_ids=batch.get("input_ids"),
        attention_mask=batch.get("attention_mask"),
        loss_mask=_first_present(batch.get("completion_mask"), batch.get("loss_mask"), batch.get("assistant_masks")),
        temperature=temperature,
        alpha=alpha,
        num_draft_tokens=num_draft_tokens,
        draft_target_offset=draft_target_offset,
        draft_logits_layout="KBSV",
        step_loss_decay=getattr(module_config, "step_loss_decay", None),
        segment_ids=batch.get("segment_ids"),
        mask_info=batch.get("mask_info"),
    )
    if (aux_loss := getattr(drafter_outputs, "aux_loss", None)) is not None:
        aux_loss = aux_loss.astype(loss.dtype)
        loss = loss + aux_loss
        metrics = metrics.replace(loss=loss, other_metrics={**(metrics.other_metrics or {}), "aux_loss": aux_loss})
    return loss, metrics


def _run_speculative_pair_loss(
    module: tp.Any,
    target_module: tp.Any,
    batch: collections.abc.Mapping[str, tp.Any],
    *,
    temperature: float,
    alpha: float,
    target_logits_attr: str,
    draft_logits_attr: str | None,
    draft_chain_method: str | None,
    drafter_forward_method: str | None,
    target_forward_method: str | None,
    num_draft_tokens: int,
    draft_target_offset: int,
    target_output_hidden_states: bool,
    pass_target_outputs: bool,
    draft_logits_layout: str,
    expected_draft_steps: int | None,
) -> tuple[jax.Array, LossMetrics]:
    cfg = getattr(module, "config", None)
    use_native_block = _loss_mask_from_batch(batch) is not None and _module_accepts_block_loss_kwargs(
        module, drafter_forward_method
    )
    target_bundle = _target_forward_bundle_from_module(
        target_module,
        batch,
        target_logits_attr=target_logits_attr,
        target_forward_method=target_forward_method,
        target_output_hidden_states=target_output_hidden_states,
        pass_target_outputs=pass_target_outputs,
        require_logits=(not use_native_block) or _deepspec_block_loss_requires_target_distribution(cfg),
        target_layer_ids=getattr(cfg, "target_layer_ids", None),
        target_num_hidden_layers=getattr(cfg, "target_num_hidden_layers", None),
    )
    return _speculative_loss_for_module(
        module,
        batch,
        target_bundle,
        temperature=temperature,
        alpha=alpha,
        target_logits_attr=target_logits_attr,
        draft_logits_attr=draft_logits_attr,
        draft_chain_method=draft_chain_method,
        draft_logits_layout=draft_logits_layout,
        expected_draft_steps=expected_draft_steps,
        drafter_forward_method=drafter_forward_method,
        num_draft_tokens=num_draft_tokens,
        draft_target_offset=draft_target_offset,
        pass_target_outputs=pass_target_outputs,
    )


def _speculative_token_mass(
    batch: collections.abc.Mapping[str, tp.Any], *, num_draft_tokens: int, draft_target_offset: int
) -> jax.Array:
    """Return total active token mass of a speculative minibatch for weighted GA."""
    ids = _first_present(batch.get("input_ids"), batch.get("inputs_embeds"))
    attention_mask = batch.get("attention_mask")
    loss_mask = _first_present(batch.get("completion_mask"), batch.get("loss_mask"), batch.get("assistant_masks"))
    labels = batch.get("labels")
    seq_ref = _first_present(ids, labels, loss_mask, attention_mask)
    if seq_ref is None:
        return jnp.asarray(1.0, dtype=jnp.float32)
    batch_size, seq_len = int(seq_ref.shape[0]), int(seq_ref.shape[1])
    resolved_segments = _resolve_segment_ids(batch.get("segment_ids"), batch.get("mask_info"), seq_len)
    hard_labels = labels if labels is not None else ids
    total = jnp.asarray(0.0, dtype=jnp.float32)
    base_off = max(int(draft_target_offset), 0)
    for step in range(max(int(num_draft_tokens), 1)):
        off = base_off + step
        if (max_tokens := seq_len - off - 1) <= 0:
            break
        weights, _ = _aligned_step_weights(
            batch_size,
            max_tokens,
            off,
            attention_mask=attention_mask,
            loss_mask=loss_mask,
            hard_labels=hard_labels,
            resolved_segments=resolved_segments,
        )
        total = total + jnp.sum(weights)
    return total


def speculative_decoding_step(
    drafter_state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    target_state: EasyDeLState,
    loss_config: LossConfig | None = None,
    learning_rate_fn: optax.Schedule = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    is_training: bool = True,
    temperature: float = 1.0,
    alpha: float = 1.0,
    target_logits_attr: str = "logits",
    draft_logits_attr: str | None = None,
    draft_chain_method: str | None = "auto",
    drafter_forward_method: str | None = None,
    target_forward_method: str | None = None,
    num_draft_tokens: int | None = None,
    draft_target_offset: int = 0,
    target_output_hidden_states: bool = False,
    pass_target_outputs: bool = False,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
    draft_logits_layout: str = "auto",
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Execute one compiled speculative-decoding train or eval step."""
    _, minibatch_size, partition_spec = make_assertions_and_get_sizes(
        batch=batch,
        gradient_accumulation_steps=gradient_accumulation_steps if is_training else 1,
        batch_partition_spec=partition_spec,
    )
    batch = dict(constrain_batch_sharding(batch, partition_spec, mesh=drafter_state.model.mesh, ignore_mpmd=True))
    num_draft_tokens, eff_draft_tokens = _draft_step_counts(
        drafter_state.model, num_draft_tokens, draft_chain_method, draft_logits_layout
    )
    use_weighted_ga = is_training and gradient_accumulation_steps > 1

    def _mb_weight(_tree, minibatch) -> jax.Array:
        return _speculative_token_mass(
            minibatch, num_draft_tokens=eff_draft_tokens, draft_target_offset=draft_target_offset
        )

    def loss_fn(tree, minibatch):
        if is_training and straight_through_emulator is not None:
            tree = straight_through_emulator(tree)
        target_mod = target_state.merge(jax.lax.stop_gradient(target_state.graphstate))
        loss, metrics = _run_speculative_pair_loss(
            drafter_state.merge(tree),
            target_mod,
            minibatch,
            temperature=temperature,
            alpha=alpha,
            target_logits_attr=target_logits_attr,
            draft_logits_attr=draft_logits_attr,
            draft_chain_method=draft_chain_method,
            drafter_forward_method=drafter_forward_method,
            target_forward_method=target_forward_method,
            num_draft_tokens=num_draft_tokens,
            draft_target_offset=draft_target_offset,
            target_output_hidden_states=target_output_hidden_states,
            pass_target_outputs=pass_target_outputs,
            draft_logits_layout=draft_logits_layout,
            expected_draft_steps=eff_draft_tokens if use_weighted_ga else None,
        )
        if use_weighted_ga and metrics.other_metrics:
            mb_w = _mb_weight(tree, minibatch)
            safe_w = jnp.where(mb_w > 0.0, mb_w, jnp.asarray(1.0, dtype=jnp.float32))
            other = {
                k: (v / safe_w if (k.startswith(_POOLED_NUM_PREFIX) or k.startswith(_POOLED_DEN_PREFIX)) else v)
                for k, v in metrics.other_metrics.items()
            }
            metrics = metrics.replace(other_metrics=other)
        return loss, metrics

    if is_training:
        gradients, metrics = minibatch_call(
            state=drafter_state,
            batch=batch,
            minibatch_size=minibatch_size,
            grad_fn=jax.value_and_grad(loss_fn, has_aux=True),
            microbatch_weight_fn=_mb_weight if use_weighted_ga else None,
        )
        metrics = _finalize_pooled_metrics(metrics)
        drafter_state = update_state_respectfully(
            state=drafter_state,
            gradients=gradients,
            loss_config=loss_config,
            metrics=update_metrics(
                metrics=metrics, learning_rate_fn=learning_rate_fn, step=drafter_state.step, gradients=gradients
            ),
        )
        return drafter_state, metrics
    _, metrics = loss_fn(tree=drafter_state.graphstate, minibatch=batch)
    return _finalize_pooled_metrics(metrics)


def _prepare_speculative_scheduled_batch(call) -> dict[str, tp.Any]:
    return dict(call.batch)


def _speculative_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
    return scheduled_loss_cache_key(
        call,
        value_fields=(
            "partition_spec",
            "temperature",
            "alpha",
            "target_logits_attr",
            "draft_logits_attr",
            "draft_chain_method",
            "draft_logits_layout",
            "gradient_accumulation_steps",
            "drafter_forward_method",
            "target_forward_method",
            "num_draft_tokens",
            "draft_target_offset",
            "target_output_hidden_states",
            "pass_target_outputs",
        ),
        object_fields=("straight_through_emulator", "target_state"),
    )


def _make_speculative_microbatch_weight(call):
    _, n_draft = _draft_step_counts(
        call.state.model,
        call.get("num_draft_tokens"),
        call.get("draft_chain_method", "auto"),
        call.get("draft_logits_layout", "auto"),
    )
    offset = int(call.get("draft_target_offset", 0))
    return lambda _tree, batch: _speculative_token_mass(batch, num_draft_tokens=n_draft, draft_target_offset=offset)


def _make_speculative_scheduled_loss(call):
    partition_spec = call.get("partition_spec")
    draft_chain_method = call.get("draft_chain_method", "auto")
    draft_logits_layout = call.get("draft_logits_layout", "auto")
    num_draft_tokens, eff_draft_tokens = _draft_step_counts(
        call.state.model, call.get("num_draft_tokens"), draft_chain_method, draft_logits_layout
    )
    use_weighted = (
        int(call.get("gradient_accumulation_steps", 1)) > 1 or int(getattr(call.schedule, "microbatches", 1) or 1) > 1
    )
    target_state = call.get("target_state")
    bind_module = make_scheduled_module_binder(call, binder_fn=bind_scheduled_module)
    schedule = call.schedule
    pair_kwargs = dict(
        temperature=call.get("temperature", 1.0),
        alpha=call.get("alpha", 1.0),
        target_logits_attr=call.get("target_logits_attr", "logits"),
        draft_logits_attr=call.get("draft_logits_attr"),
        draft_chain_method=draft_chain_method,
        drafter_forward_method=call.get("drafter_forward_method"),
        target_forward_method=call.get("target_forward_method"),
        num_draft_tokens=num_draft_tokens,
        draft_target_offset=int(call.get("draft_target_offset", 0)),
        target_output_hidden_states=bool(call.get("target_output_hidden_states", False)),
        pass_target_outputs=bool(call.get("pass_target_outputs", False)),
        draft_logits_layout=draft_logits_layout,
        expected_draft_steps=eff_draft_tokens if use_weighted else None,
    )

    def scheduled_loss(tree: spx.State, batch: dict[str, tp.Any]):
        if target_state is None:
            raise RuntimeError("Speculative-decoding scheduled MPMD training requires target_state.")
        module = bind_module(tree)
        call_batch = dict(
            constrain_batch_sharding(batch, partition_spec, mesh=getattr(module, "mesh", None), ignore_mpmd=True)
        )
        target_mod = target_state.merge(jax.lax.stop_gradient(target_state.graphstate))
        sync_module_schedule_config(target_mod, schedule)
        loss, _ = _run_speculative_pair_loss(module, target_mod, call_batch, **pair_kwargs)
        return loss

    return scheduled_loss


register_scheduled_loss_adapter(
    step_fn=speculative_decoding_step,
    adapter=ScheduledLossAdapter(
        name="speculative_decoding",
        make_loss=_make_speculative_scheduled_loss,
        make_cache_key=_speculative_scheduled_loss_cache_key,
        prepare_batch=_prepare_speculative_scheduled_batch,
        make_microbatch_weight=_make_speculative_microbatch_weight,
    ),
)
