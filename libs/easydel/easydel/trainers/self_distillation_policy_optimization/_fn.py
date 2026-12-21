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

"""Internal loss and step functions for Self-Distillation Policy Optimization (SDPO)."""

import collections.abc
import typing as tp

import jax
import numpy as np
import optax  # pyright: ignore[reportMissingTypeStubs]
from jax import lax
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from spectrax import with_sharding_constraint

from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics

from .._distillation_base import run_spmd_distillation_step, topk_xent_entropy
from .._logprob_utils import resolve_lmhead_chunksize, resolve_lmhead_projection_module
from .._shared.rollout_consistency import match_array_sharding
from ..group_relative_policy_optimization._fn import _global_token_normalizer, get_per_token_logps
from ..training_utils import (
    make_assertions_and_get_sizes,
    scan_chunked_loss,
    scan_chunked_value_and_grad,
    slice_leading_axis,
    stop_gradient_tree,
)

_SDPO_CHUNK_KEYS = (
    "prompt_ids",
    "prompt_mask",
    "completion_ids",
    "completion_mask",
    "completion_attn_mask",
    "teacher_ids",
    "teacher_mask",
    "ref_per_token_logps",
    "old_per_token_logps",
)


def _init_sdpo_chunk_metric_acc(*, beta: float) -> dict[str, jax.Array]:
    z = jnp.zeros((), dtype=jnp.float32)
    keys = ("advantage_num", "advantage_pos_num", "student_logps_num", "teacher_logps_num", "per_token_loss_num")
    if beta != 0.0:
        keys = (*keys, "mean_kl_num", "ref_logps_num")
    return dict.fromkeys(keys, z)


def _finalize_sdpo_chunk_metrics(
    total_loss: jax.Array,
    acc: collections.abc.Mapping[str, jax.Array],
    completion_token_count: jax.Array,
    *,
    beta: float,
) -> LossMetrics:
    denom = jnp.maximum(completion_token_count, 1.0)
    other = {
        "sdpo/advantage_mean": acc["advantage_num"] / denom,
        "sdpo/advantage_pos_frac": acc["advantage_pos_num"] / denom,
        "sdpo/student_logps": acc["student_logps_num"] / denom,
        "sdpo/teacher_logps": acc["teacher_logps_num"] / denom,
        "sdpo/per_token_loss": acc["per_token_loss_num"] / denom,
    }
    if beta != 0.0:
        other["mean_kl"], other["ref_per_token_logps"] = acc["mean_kl_num"] / denom, acc["ref_logps_num"] / denom
    return LossMetrics(loss=total_loss, accuracy=1, other_metrics=other)


def _slice_sdpo_chunk(
    prepared: collections.abc.Mapping[str, tp.Any], start: int | jax.Array, size: int, dynamic: bool
) -> dict[str, tp.Any]:
    return {k: slice_leading_axis(prepared[k], start, size, dynamic=dynamic) for k in _SDPO_CHUNK_KEYS}


def _apply_completion_loss_token_skip(completion_mask: jax.Array, num_loss_tokens_to_skip: int) -> jax.Array:
    if num_loss_tokens_to_skip <= 0:
        return completion_mask
    if isinstance(completion_mask, jax.core.Tracer):
        skip_mask = (jnp.arange(completion_mask.shape[1])[None, :] >= int(num_loss_tokens_to_skip)).astype(
            completion_mask.dtype
        )
    else:
        skip_mask = match_array_sharding(
            completion_mask,
            np.arange(completion_mask.shape[1])[None, :] >= int(num_loss_tokens_to_skip),
            dtype=completion_mask.dtype,
        )
    return completion_mask * skip_mask


def _completion_logits(model, input_ids: jax.Array, attention_mask: jax.Array, prompt_length: int) -> jax.Array:
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    if logits is None:
        raise TypeError(f"{type(model).__name__} did not return logits for full-logit SDPO.")
    return logits[:, prompt_length - 1 : -1, :]


def _gather_token_logps(log_probs: jax.Array, token_ids: jax.Array) -> jax.Array:
    return jnp.take_along_axis(log_probs, token_ids[..., None], axis=-1).squeeze(-1)


def _topk_vocab_divergence(
    student_log_probs: jax.Array,
    teacher_log_probs: jax.Array,
    *,
    top_k: int,
    add_tail: bool,
    distillation_type: str = "kl",
) -> jax.Array:
    """Compute top-k KL(teacher || student) or symmetric JSD with an optional tail bucket."""
    if distillation_type not in ("kl", "jsd"):
        raise ValueError(f"Unknown distillation_type '{distillation_type}'. Must be 'kl' or 'jsd'.")
    vocab_size = int(teacher_log_probs.shape[-1])
    k = min(max(int(top_k), 1), vocab_size)
    if k == 1 and not add_tail:
        raise ValueError("A singleton distillation_topk support requires distillation_add_tail=True.")
    top_t, top_idx = jax.lax.top_k(teacher_log_probs, k)
    return topk_xent_entropy(
        top_t,
        jnp.take_along_axis(student_log_probs, top_idx, axis=-1),
        add_tail=bool(add_tail) and k < vocab_size,
        beta=0.0 if distillation_type == "kl" else 0.5,
    )[0]


def _full_vocab_sdpo_loss(
    *,
    student_logits: jax.Array,
    teacher_logits: jax.Array,
    completion_ids: jax.Array,
    distillation_type: str,
    distillation_topk: int | None,
    distillation_add_tail: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute full-vocabulary or top-k SDPO divergence per completion token."""
    s_lp = jax.nn.log_softmax(student_logits.astype(jnp.float32), axis=-1)
    t_lp = jax.lax.stop_gradient(jax.nn.log_softmax(teacher_logits.astype(jnp.float32), axis=-1))
    if distillation_topk is not None:
        per_token = _topk_vocab_divergence(
            s_lp, t_lp, top_k=distillation_topk, add_tail=distillation_add_tail, distillation_type=distillation_type
        )
    elif distillation_type == "kl":
        per_token = jnp.sum(jnp.exp(t_lp) * (t_lp - s_lp), axis=-1)
    elif distillation_type == "jsd":
        m_lp = jnp.logaddexp(s_lp, t_lp) - jnp.log(2.0)
        per_token = 0.5 * (
            jnp.sum(jnp.exp(t_lp) * (t_lp - m_lp), axis=-1) + jnp.sum(jnp.exp(s_lp) * (s_lp - m_lp), axis=-1)
        )
    else:
        raise ValueError(f"Unknown distillation_type '{distillation_type}'. Must be 'kl' or 'jsd'.")
    return per_token, _gather_token_logps(s_lp, completion_ids), _gather_token_logps(t_lp, completion_ids)


def _full_vocab_sdpo_loss_from_models(
    *,
    student_module: tp.Any,
    teacher_module: tp.Any,
    student_input_ids: jax.Array,
    student_attn_mask: jax.Array,
    prompt_len: int,
    teacher_ids: jax.Array,
    teacher_mask: jax.Array,
    actual_teacher_prompt_length: int,
    completion_ids: jax.Array,
    distillation_type: str,
    distillation_topk: int | None,
    distillation_add_tail: bool,
    distillation_clip: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute full-vocabulary or top-k SDPO loss with optional LM-head sequence chunking."""
    del distillation_clip
    lmhead_chunk = resolve_lmhead_chunksize(student_module)
    s_proj, t_proj = resolve_lmhead_projection_module(student_module), resolve_lmhead_projection_module(teacher_module)
    seq_len = int(completion_ids.shape[1])

    if lmhead_chunk is not None and s_proj is not None and t_proj is not None and 0 < lmhead_chunk < seq_len:
        s_hid = student_module(
            input_ids=student_input_ids, attention_mask=student_attn_mask, apply_lm_head=False
        ).last_hidden_state
        t_hid = teacher_module(input_ids=teacher_ids, attention_mask=teacher_mask, apply_lm_head=False).last_hidden_state
        if s_hid is None or t_hid is None:
            raise TypeError(
                f"{type(student_module).__name__} called with `apply_lm_head=False` did not return `last_hidden_state`."
            )
        s_hid, t_hid = (
            s_hid[:, prompt_len - 1 : -1, :],
            jax.lax.stop_gradient(t_hid[:, actual_teacher_prompt_length - 1 : -1, :]),
        )
        s_head = s_proj.make_lm_head_fn() if hasattr(s_proj, "make_lm_head_fn") else s_proj.compute_lm_logits
        t_head = t_proj.make_lm_head_fn() if hasattr(t_proj, "make_lm_head_fn") else t_proj.compute_lm_logits
        s_prep, t_prep = hasattr(s_proj, "prepare_lm_head_inputs"), hasattr(t_proj, "prepare_lm_head_inputs")

        @jax.checkpoint
        def _score_chunk(c_sh: jax.Array, c_th: jax.Array, c_tgt: jax.Array):
            if s_prep:
                c_sh = s_proj.prepare_lm_head_inputs(c_sh)
            if t_prep:
                c_th = t_proj.prepare_lm_head_inputs(c_th)
            return _full_vocab_sdpo_loss(
                student_logits=s_head(c_sh),
                teacher_logits=jax.lax.stop_gradient(t_head(c_th)),
                completion_ids=c_tgt,
                distillation_type=distillation_type,
                distillation_topk=distillation_topk,
                distillation_add_tail=distillation_add_tail,
            )

        bs, chunk_sz = int(completion_ids.shape[0]), max(1, min(int(lmhead_chunk), seq_len))
        num_full, tail = divmod(seq_len, chunk_sz)
        carry = tuple(jnp.zeros((bs, seq_len), dtype=jnp.float32) for _ in range(3))

        def _write(start: int | jax.Array, length: int, cur):
            outs = _score_chunk(
                lax.dynamic_slice_in_dim(s_hid, start, length, axis=1),
                lax.dynamic_slice_in_dim(t_hid, start, length, axis=1),
                lax.dynamic_slice_in_dim(completion_ids, start, length, axis=1),
            )
            return tuple(
                lax.dynamic_update_slice(c, o.astype(jnp.float32), (0, start)) for c, o in zip(cur, outs, strict=True)
            )

        if num_full > 0:
            carry = lax.fori_loop(0, num_full, lambda i, c: _write(i * chunk_sz, chunk_sz, c), carry)
        if tail > 0:
            carry = _write(num_full * chunk_sz, tail, carry)
        return carry

    return _full_vocab_sdpo_loss(
        student_logits=_completion_logits(student_module, student_input_ids, student_attn_mask, prompt_len),
        teacher_logits=jax.lax.stop_gradient(
            _completion_logits(teacher_module, teacher_ids, teacher_mask, actual_teacher_prompt_length)
        ),
        completion_ids=completion_ids,
        distillation_type=distillation_type,
        distillation_topk=distillation_topk,
        distillation_add_tail=distillation_add_tail,
    )


def _sampled_token_sdpo_loss(
    *, student_logps: jax.Array, teacher_logps: jax.Array, distillation_type: str, distillation_weight: float
) -> jax.Array:
    """Compute sampled-token SDPO surrogate loss."""
    if distillation_type == "kl":
        target_logps, scale = teacher_logps, 1.0
    elif distillation_type == "jsd":
        target_logps, scale = jnp.logaddexp(student_logps, teacher_logps) - jnp.log(2.0), 0.5
    else:
        raise ValueError(f"Unknown distillation_type '{distillation_type}'. Must be 'kl' or 'jsd'.")
    return distillation_weight * jax.lax.stop_gradient(scale * (student_logps - target_logps)) * student_logps


def _importance_weighted_loss(
    per_token: jax.Array, student_logps: jax.Array, old_logps: jax.Array | None, cap: float | None
) -> jax.Array:
    if cap is None:
        return per_token
    if old_logps is None:
        raise ValueError("`distillation_is_clip` requires `old_per_token_logps` from the rollout.")
    delta = student_logps.astype(jnp.float32) - old_logps.astype(jnp.float32)
    return per_token * jax.lax.stop_gradient(jnp.exp(jnp.minimum(delta, jnp.log(jnp.asarray(cap, dtype=jnp.float32)))))


def _safe_masked_k3_kl(ref_per_token_logps: jax.Array, student_logps: jax.Array, mask: jax.Array) -> jax.Array:
    safe_delta = jnp.where(
        mask > 0, jnp.clip(ref_per_token_logps.astype(jnp.float32) - student_logps.astype(jnp.float32), -80.0, 80.0), 0.0
    )
    return jnp.exp(safe_delta) - safe_delta - 1.0


def sdpo_step(
    state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    num_generations: int,
    teacher_prompt_length: int,
    beta: float,
    distillation_type: str,
    distillation_weight: float,
    logprob_vocab_chunk_size: int | None,
    max_loss_completion_tokens: int | None,
    completion_chunk_size: int | None,
    loss_config: LossConfig | None = None,
    learning_rate_fn: optax.Schedule = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    is_training: bool = True,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
    num_loss_tokens_to_skip: int = 0,
    full_logit_distillation: bool = False,
    distillation_topk: int | None = None,
    distillation_is_clip: float | None = None,
    distillation_add_tail: bool = False,
    teacher_state: EasyDeLState | None = None,
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Single SDPO training or evaluation step."""
    scope_root = "easydel/trainer/sdpo/" + ("train_step" if is_training else "eval_step")
    effective_ga_steps = gradient_accumulation_steps if is_training else 1
    with jax.named_scope(scope_root + "/prepare_batch"):
        batch = dict(batch)
        if max_loss_completion_tokens is not None or num_loss_tokens_to_skip or "num_items_in_batch" not in batch:
            batch["num_items_in_batch"] = jnp.sum(
                _apply_completion_loss_token_skip(
                    batch["completion_mask"][:, :max_loss_completion_tokens], num_loss_tokens_to_skip
                ),
                dtype=jnp.float32,
            )
        p_rows, c_rows = batch["prompt_ids"].shape[0], batch["completion_ids"].shape[0]
        if p_rows != c_rows:
            if num_generations <= 0 or p_rows * num_generations != c_rows:
                raise ValueError("SDPO prompt rows must match completion rows or expand by num_generations.")
            batch["prompt_ids"] = batch["prompt_ids"].repeat(num_generations, axis=0)
            batch["prompt_mask"] = batch["prompt_mask"].repeat(num_generations, axis=0)
        _, minibatch_size, partition_spec = make_assertions_and_get_sizes(
            batch=batch, gradient_accumulation_steps=effective_ga_steps, batch_partition_spec=partition_spec
        )
        state_mesh = getattr(getattr(state, "model", None), "mesh", None) or getattr(state, "mesh", None)
        batch = with_sharding_constraint(batch, partition_spec, mesh=state_mesh, ignore_mpmd=True)

    use_full_vocab = full_logit_distillation or distillation_topk is not None

    def _resolve_modules(active_tree):
        with jax.named_scope(scope_root + "/loss_fn/merge_state"):
            module = state.merge(active_tree)
            if teacher_state is not None:
                return module, teacher_state.merge(stop_gradient_tree(teacher_state.graphstate))
            return module, module

    def _prepare_sdpo_minibatch(minibatch: collections.abc.Mapping[str, tp.Any]) -> dict[str, tp.Any]:
        p_ids, p_mask = minibatch["prompt_ids"], minibatch["prompt_mask"]
        c_ids, c_mask = minibatch["completion_ids"], minibatch["completion_mask"]
        t_ids, t_mask = minibatch["teacher_ids"], minibatch["teacher_mask"]
        raw_clen = int(c_ids.shape[1])
        derived_tpl = int(t_ids.shape[1]) - raw_clen
        if derived_tpl < 0:
            raise ValueError(
                f"SDPO teacher_ids length ({t_ids.shape[1]}) must be >= completion_ids length ({raw_clen})."
            )
        actual_tpl = derived_tpl if derived_tpl > 0 else int(teacher_prompt_length)

        if max_loss_completion_tokens is not None and c_ids.shape[1] > max_loss_completion_tokens:
            c_ids, c_mask = c_ids[:, :max_loss_completion_tokens], c_mask[:, :max_loss_completion_tokens]
            t_ids, t_mask = (
                t_ids[:, : actual_tpl + max_loss_completion_tokens],
                t_mask[:, : actual_tpl + max_loss_completion_tokens],
            )
        c_attn_mask = c_mask
        c_mask = _apply_completion_loss_token_skip(c_mask, num_loss_tokens_to_skip)
        token_count = jnp.sum(c_mask)
        num_items = _global_token_normalizer(
            minibatch.get("num_items_in_batch"),
            token_count,
            was_truncated=False,
            gradient_accumulation_steps=gradient_accumulation_steps,
            is_training=is_training,
        )
        old_lp = minibatch.get("old_per_token_logps")
        if old_lp is not None:
            if old_lp.shape != (c_ids.shape[0], raw_clen):
                raise ValueError("old_per_token_logps must match the rollout completion_ids shape.")
            old_lp = jnp.where(c_mask > 0, old_lp[:, : c_ids.shape[1]], 0.0)
        ref_lp = None
        if beta != 0.0:
            ref_lp = minibatch["ref_per_token_logps"]
            if ref_lp.shape[1] != c_ids.shape[1]:
                ref_lp = ref_lp[:, : c_ids.shape[1]]
        return {
            "prompt_ids": p_ids,
            "prompt_mask": p_mask,
            "completion_ids": c_ids,
            "completion_mask": c_mask,
            "completion_attn_mask": c_attn_mask,
            "teacher_ids": t_ids,
            "teacher_mask": t_mask,
            "ref_per_token_logps": ref_lp,
            "old_per_token_logps": old_lp,
            "completion_batch_size": int(c_ids.shape[0]),
            "prompt_len": p_ids.shape[-1],
            "actual_teacher_prompt_length": actual_tpl,
            "completion_token_count": token_count,
            "num_items": num_items,
        }

    def _evaluate_sdpo_chunk(
        active_tree, chunk, *, prompt_len: int, actual_teacher_prompt_length: int, num_items: jax.Array
    ):
        module, teacher_module = _resolve_modules(active_tree)
        c_ids, c_mask = chunk["completion_ids"], chunk["completion_mask"]
        s_ids = jnp.concatenate([chunk["prompt_ids"], c_ids], axis=1)
        s_mask = jnp.concatenate([chunk["prompt_mask"], chunk["completion_attn_mask"]], axis=1)
        if use_full_vocab:
            with jax.named_scope(scope_root + "/loss_fn/full_vocab_sdpo_loss"):
                per_tok, s_lp, t_lp = _full_vocab_sdpo_loss_from_models(
                    student_module=module,
                    teacher_module=teacher_module,
                    student_input_ids=s_ids,
                    student_attn_mask=s_mask,
                    prompt_len=prompt_len,
                    teacher_ids=chunk["teacher_ids"],
                    teacher_mask=chunk["teacher_mask"],
                    actual_teacher_prompt_length=actual_teacher_prompt_length,
                    completion_ids=c_ids,
                    distillation_type=distillation_type,
                    distillation_topk=distillation_topk,
                    distillation_add_tail=distillation_add_tail,
                )
                per_tok = distillation_weight * per_tok
        else:
            with jax.named_scope(scope_root + "/loss_fn/student_logps"):
                s_lp = get_per_token_logps(
                    module, s_ids, s_mask, prompt_len, logprob_vocab_chunk_size=logprob_vocab_chunk_size
                )
            with jax.named_scope(scope_root + "/loss_fn/teacher_logps"):
                t_lp = jax.lax.stop_gradient(
                    get_per_token_logps(
                        teacher_module,
                        chunk["teacher_ids"],
                        chunk["teacher_mask"],
                        actual_teacher_prompt_length,
                        logprob_vocab_chunk_size=logprob_vocab_chunk_size,
                    )
                )
            per_tok = _sampled_token_sdpo_loss(
                student_logps=s_lp,
                teacher_logps=t_lp,
                distillation_type=distillation_type,
                distillation_weight=distillation_weight,
            )

        per_tok = _importance_weighted_loss(per_tok, s_lp, chunk["old_per_token_logps"], distillation_is_clip)
        deltas: dict[str, jax.Array] = {}
        if beta != 0.0 and chunk["ref_per_token_logps"] is not None:
            ref_lp = chunk["ref_per_token_logps"]
            per_kl = _safe_masked_k3_kl(ref_lp, s_lp, c_mask)
            per_tok = per_tok + beta * per_kl
            deltas["mean_kl_num"] = jnp.sum(per_kl * c_mask).astype(jnp.float32)
            deltas["ref_logps_num"] = jnp.sum(ref_lp * c_mask).astype(jnp.float32)
        adv = t_lp - s_lp
        deltas.update(
            {
                "advantage_num": jnp.sum(adv * c_mask).astype(jnp.float32),
                "advantage_pos_num": jnp.sum((adv > 0).astype(jnp.float32) * c_mask).astype(jnp.float32),
                "student_logps_num": jnp.sum(s_lp * c_mask).astype(jnp.float32),
                "teacher_logps_num": jnp.sum(t_lp * c_mask).astype(jnp.float32),
                "per_token_loss_num": jnp.sum(per_tok * c_mask).astype(jnp.float32),
            }
        )
        return (jnp.sum(per_tok * c_mask) / num_items).astype(jnp.float32), deltas

    allow_scan = not bool(getattr(state_mesh, "is_mpmd", False))

    def chunked_value_and_grad(tree, minibatch):
        prep = _prepare_sdpo_minibatch(minibatch)
        with jax.named_scope(scope_root + "/loss_fn/chunked_scan"):
            (total_loss, total_deltas), grads = scan_chunked_value_and_grad(
                tree=tree,
                batch_size=prep["completion_batch_size"],
                chunk_size=int(completion_chunk_size),
                slice_chunk_fn=lambda s, sz, d: _slice_sdpo_chunk(prep, s, sz, d),
                chunk_loss_fn=lambda at, ch: _evaluate_sdpo_chunk(
                    at,
                    ch,
                    prompt_len=prep["prompt_len"],
                    actual_teacher_prompt_length=prep["actual_teacher_prompt_length"],
                    num_items=prep["num_items"],
                ),
                straight_through_emulator=straight_through_emulator if is_training else None,
                allow_scan=allow_scan,
            )
        return (
            total_loss,
            _finalize_sdpo_chunk_metrics(total_loss, total_deltas, prep["completion_token_count"], beta=beta),
        ), grads

    def loss_fn(tree, minibatch):
        if is_training and straight_through_emulator is not None:
            with jax.named_scope(scope_root + "/loss_fn/straight_through_emulator"):
                tree = straight_through_emulator(tree)
        prep = _prepare_sdpo_minibatch(minibatch)
        if completion_chunk_size is not None and prep["completion_batch_size"] > completion_chunk_size:
            with jax.named_scope(scope_root + "/loss_fn/chunked_scan"):
                total_loss, total_deltas = scan_chunked_loss(
                    batch_size=prep["completion_batch_size"],
                    chunk_size=int(completion_chunk_size),
                    slice_chunk_fn=lambda s, sz, d: _slice_sdpo_chunk(prep, s, sz, d),
                    chunk_loss_fn=lambda ch: _evaluate_sdpo_chunk(
                        tree,
                        ch,
                        prompt_len=prep["prompt_len"],
                        actual_teacher_prompt_length=prep["actual_teacher_prompt_length"],
                        num_items=prep["num_items"],
                    ),
                    init_aux=_init_sdpo_chunk_metric_acc(beta=beta),
                    allow_scan=allow_scan,
                )
        else:
            total_loss, total_deltas = _evaluate_sdpo_chunk(
                tree,
                prep,
                prompt_len=prep["prompt_len"],
                actual_teacher_prompt_length=prep["actual_teacher_prompt_length"],
                num_items=prep["num_items"],
            )
        return total_loss, _finalize_sdpo_chunk_metrics(
            total_loss, total_deltas, prep["completion_token_count"], beta=beta
        )

    comp_mb = int(batch["completion_ids"].shape[0]) // max(int(effective_ga_steps), 1)
    return run_spmd_distillation_step(
        state,
        batch,
        loss_fn=loss_fn,
        loss_config=loss_config,
        learning_rate_fn=learning_rate_fn,
        partition_spec=partition_spec,
        gradient_accumulation_steps=gradient_accumulation_steps,
        is_training=is_training,
        scope_root=scope_root,
        grad_fn=chunked_value_and_grad
        if (completion_chunk_size is not None and comp_mb > int(completion_chunk_size))
        else None,
        pre_constrained=True,
        minibatch_size_override=minibatch_size,
    )


def _sdpo_step_with_teacher_state(
    state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    teacher_state: EasyDeLState,
    num_generations: int,
    teacher_prompt_length: int,
    beta: float,
    distillation_type: str,
    distillation_weight: float,
    logprob_vocab_chunk_size: int | None,
    max_loss_completion_tokens: int | None,
    completion_chunk_size: int | None,
    loss_config: LossConfig | None = None,
    learning_rate_fn: optax.Schedule = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    is_training: bool = True,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
    num_loss_tokens_to_skip: int = 0,
    full_logit_distillation: bool = False,
    distillation_topk: int | None = None,
    distillation_is_clip: float | None = None,
    distillation_add_tail: bool = False,
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Positional wrapper routing ``_train_shared_fn_extra_args`` ``teacher_state`` into :func:`sdpo_step`."""
    return sdpo_step(
        state,
        batch,
        num_generations,
        teacher_prompt_length,
        beta,
        distillation_type,
        distillation_weight,
        logprob_vocab_chunk_size,
        max_loss_completion_tokens,
        completion_chunk_size,
        loss_config,
        learning_rate_fn,
        partition_spec,
        gradient_accumulation_steps,
        is_training,
        straight_through_emulator,
        num_loss_tokens_to_skip,
        full_logit_distillation,
        distillation_topk,
        distillation_is_clip,
        distillation_add_tail,
        teacher_state=teacher_state,
    )
