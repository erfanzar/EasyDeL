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

"""Property-based parity and Jaxpr scan-structure tests for chunked GRPO/SDPO completion losses."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import numpy as np
import optax
import pytest
from easydel.trainers.group_relative_policy_optimization._fn import (
    _masked_sum_and_count,
    _slice_grpo_chunk,
    grpo_step,
)
from easydel.trainers.self_distillation_policy_optimization._fn import sdpo_step
from easydel.trainers.training_utils import (
    scan_chunked_loss,
    scan_chunked_value_and_grad,
    slice_leading_axis,
    slice_prompt_aligned_model_kwargs,
)
from hypothesis import given, settings
from hypothesis import strategies as st
from jax import numpy as jnp
from jax.sharding import Mesh, PartitionSpec

VOCAB = 6
PROMPT_LEN = 3
COMP_LEN = 4


def _toy_logits(input_ids: jax.Array, weight: jax.Array) -> jax.Array:
    """Differentiable toy logits over ``[B, T, VOCAB]``."""
    seq_len = input_ids.shape[1]
    token_tilt = 0.15 * input_ids[:, :, None].astype(jnp.float32) * jnp.arange(VOCAB, dtype=jnp.float32)[None, None, :]
    return weight[None, :seq_len, :].astype(jnp.float32) + token_tilt


class _ToyModel:
    def __init__(self, weight: jax.Array, mesh: Mesh):
        self.weight = weight
        self.mesh = mesh

    def __call__(self, input_ids, attention_mask=None, **kwargs):
        del attention_mask, kwargs
        return SimpleNamespace(logits=_toy_logits(input_ids, self.weight))


class _ToyState:
    """Minimal EasyDeLState-compatible container with SGD updates for parity testing."""

    def __init__(
        self,
        graphstate: dict[str, jax.Array],
        mesh: Mesh,
        *,
        step: jax.Array | None = None,
        lr: float = 0.05,
    ):
        self.mesh = mesh
        self.graphstate = graphstate
        self.model = _ToyModel(graphstate["weight"], mesh)
        self.step = jnp.asarray(0, dtype=jnp.int32) if step is None else step
        self.tx = optax.sgd(lr)
        self.opt_state = self.tx.init(graphstate)

    def merge(self, tree):
        return _ToyModel(tree["weight"], self.mesh)

    def apply_gradients(self, *, grads):
        updates, new_opt_state = self.tx.update(grads, self.opt_state, self.graphstate)
        new_graphstate = optax.apply_updates(self.graphstate, updates)
        out = _ToyState(new_graphstate, self.mesh, step=self.step + 1)
        out.opt_state = new_opt_state
        return out


def _single_device_mesh() -> Mesh:
    devices = np.array(jax.devices()[:1]).reshape((1, 1, 1, 1, 1, 1))
    return Mesh(devices, ("pp", "dp", "fsdp", "ep", "tp", "sp"))


def _make_grpo_batch(
    *,
    seed: int,
    batch_size: int,
    include_difficulty_weights: bool,
    empty_tail_rows: int,
    include_behavior: bool,
    include_dppo: bool,
) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    prompt_ids = rng.integers(0, VOCAB, size=(batch_size, PROMPT_LEN), dtype=np.int32)
    prompt_mask = np.ones((batch_size, PROMPT_LEN), dtype=np.int32)
    completion_ids = rng.integers(0, VOCAB, size=(batch_size, COMP_LEN), dtype=np.int32)
    completion_mask = np.ones((batch_size, COMP_LEN), dtype=np.float32)
    for row in range(batch_size):
        valid = int(rng.integers(1, COMP_LEN + 1))
        completion_mask[row, valid:] = 0.0
    if empty_tail_rows > 0:
        completion_mask[-empty_tail_rows:, :] = 0.0

    advantages = rng.normal(0.0, 1.0, size=(batch_size,)).astype(np.float32)
    old_logps = rng.uniform(-3.0, -0.2, size=(batch_size, COMP_LEN)).astype(np.float32)
    ref_logps = rng.uniform(-3.0, -0.2, size=(batch_size, COMP_LEN)).astype(np.float32)

    batch: dict[str, jax.Array] = {
        "prompt_ids": jnp.asarray(prompt_ids),
        "prompt_mask": jnp.asarray(prompt_mask),
        "completion_ids": jnp.asarray(completion_ids),
        "completion_mask": jnp.asarray(completion_mask),
        "advantages": jnp.asarray(advantages),
        "old_per_token_logps": jnp.asarray(old_logps),
        "ref_per_token_logps": jnp.asarray(ref_logps),
        "num_items_in_batch": jnp.sum(jnp.asarray(completion_mask)),
    }
    if include_difficulty_weights:
        weights = rng.uniform(0.25, 1.5, size=(batch_size,)).astype(np.float32)
        if empty_tail_rows > 0:
            weights[-empty_tail_rows:] = 0.0
        batch["difficulty_weights"] = jnp.asarray(weights)
    if include_behavior:
        batch["behavior_per_token_logps"] = jnp.asarray(
            old_logps + rng.normal(0.0, 0.05, size=(batch_size, COMP_LEN)).astype(np.float32)
        )
    if include_dppo:
        batch["sampling_per_token_logps"] = jnp.asarray(old_logps)
    return batch


def _make_sdpo_batch(*, seed: int, batch_size: int) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    teacher_prompt_len = PROMPT_LEN + 2
    prompt_ids = rng.integers(0, VOCAB, size=(batch_size, PROMPT_LEN), dtype=np.int32)
    prompt_mask = np.ones((batch_size, PROMPT_LEN), dtype=np.int32)
    completion_ids = rng.integers(0, VOCAB, size=(batch_size, COMP_LEN), dtype=np.int32)
    completion_mask = np.ones((batch_size, COMP_LEN), dtype=np.float32)
    for row in range(batch_size):
        valid = int(rng.integers(1, COMP_LEN + 1))
        completion_mask[row, valid:] = 0.0
    teacher_prefix = rng.integers(0, VOCAB, size=(batch_size, teacher_prompt_len), dtype=np.int32)
    teacher_ids = np.concatenate([teacher_prefix, completion_ids], axis=1)
    teacher_mask = np.concatenate(
        [np.ones((batch_size, teacher_prompt_len), dtype=np.float32), completion_mask],
        axis=1,
    )
    ref_logps = rng.uniform(-3.0, -0.2, size=(batch_size, COMP_LEN)).astype(np.float32)
    return {
        "prompt_ids": jnp.asarray(prompt_ids),
        "prompt_mask": jnp.asarray(prompt_mask),
        "completion_ids": jnp.asarray(completion_ids),
        "completion_mask": jnp.asarray(completion_mask),
        "teacher_ids": jnp.asarray(teacher_ids),
        "teacher_mask": jnp.asarray(teacher_mask),
        "ref_per_token_logps": jnp.asarray(ref_logps),
        "num_items_in_batch": jnp.sum(jnp.asarray(completion_mask)),
    }


@settings(max_examples=24, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    batch_size=st.integers(min_value=2, max_value=10),
    chunk_size=st.integers(min_value=1, max_value=5),
    use_ste=st.booleans(),
)
def test_scan_chunked_primitives_match_unchunked_properties(
    seed: int,
    batch_size: int,
    chunk_size: int,
    use_ste: bool,
):
    """Scanned chunk loss and per-chunk VJP match unchunked loss/aux/grads for all batch/chunk pairs."""
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.normal(0.0, 1.0, size=(batch_size, 4)).astype(np.float32))
    m = jnp.asarray(rng.integers(0, 2, size=(batch_size, 4)).astype(np.float32))
    denom = jnp.maximum(jnp.sum(m), 1.0)
    tree = {
        "w": jnp.asarray(rng.normal(0.0, 0.5, size=(4,)).astype(jnp.float32)),
        "b": jnp.asarray(rng.normal(0.0, 0.5, size=(4,)).astype(jnp.float32)),
        "meta_int": jnp.asarray([1, 2], dtype=jnp.int32),
    }

    @jax.custom_vjp
    def _ste_fn(t):
        return {
            "w": jnp.round(t["w"] * 4.0) / 4.0,
            "b": t["b"] * 0.5,
            "meta_int": t["meta_int"],
        }

    def _ste_fwd(t):
        return _ste_fn(t), None

    def _ste_bwd(_, ct):
        return ({"w": ct["w"] * 1.25, "b": ct["b"] * 0.5, "meta_int": ct["meta_int"]},)

    _ste_fn.defvjp(_ste_fwd, _ste_bwd)
    ste = _ste_fn if use_ste else None

    def _chunk_loss(active_tree, chunk):
        cx, cm = chunk
        preds = jnp.tanh(cx * active_tree["w"][None, :] + active_tree["b"][None, :])
        loss = jnp.sum(jnp.square(preds) * cm) / denom
        aux = {"pred_sum": jnp.sum(preds * cm), "mask_sum": jnp.sum(cm)}
        return loss, aux

    def _full_loss(t):
        active = ste(t) if ste is not None else t
        return _chunk_loss(active, (x, m))

    (ref_loss, ref_aux), ref_grads = jax.value_and_grad(_full_loss, has_aux=True, allow_int=True)(tree)

    def _slice_chunk(start, size, dynamic):
        return (
            slice_leading_axis(x, start, size, dynamic=dynamic),
            slice_leading_axis(m, start, size, dynamic=dynamic),
        )

    fwd_loss, fwd_aux = scan_chunked_loss(
        batch_size=batch_size,
        chunk_size=chunk_size,
        slice_chunk_fn=_slice_chunk,
        chunk_loss_fn=lambda chunk: _chunk_loss(ste(tree) if ste is not None else tree, chunk),
    )
    (vg_loss, vg_aux), vg_grads = scan_chunked_value_and_grad(
        tree=tree,
        batch_size=batch_size,
        chunk_size=chunk_size,
        slice_chunk_fn=_slice_chunk,
        chunk_loss_fn=_chunk_loss,
        straight_through_emulator=ste,
        allow_int=True,
    )

    np.testing.assert_allclose(float(fwd_loss), float(ref_loss), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(float(vg_loss), float(ref_loss), rtol=1e-5, atol=1e-6)
    for key in ref_aux:
        np.testing.assert_allclose(float(fwd_aux[key]), float(ref_aux[key]), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(float(vg_aux[key]), float(ref_aux[key]), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(vg_grads["w"]), np.asarray(ref_grads["w"]), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(vg_grads["b"]), np.asarray(ref_grads["b"]), rtol=1e-5, atol=1e-6)
    assert vg_grads["meta_int"].dtype == jax.dtypes.float0


def test_scan_chunked_jaxpr_uses_scan_not_unrolled_calls():
    """Chunked forward and VJP emit a ``scan`` primitive instead of unrolling K model copies."""
    batch_size, chunk_size = 16, 4
    x = jnp.ones((batch_size, 4), dtype=jnp.float32)
    tree = {"w": jnp.ones((4,), dtype=jnp.float32)}

    def _slice_chunk(start, size, dynamic):
        return slice_leading_axis(x, start, size, dynamic=dynamic)

    def _chunk_loss(active_tree, chunk):
        return jnp.sum(jnp.sin(chunk * active_tree["w"][None, :])), {"s": jnp.sum(chunk)}

    fwd_jaxpr = jax.make_jaxpr(
        lambda t: scan_chunked_loss(
            batch_size=batch_size,
            chunk_size=chunk_size,
            slice_chunk_fn=_slice_chunk,
            chunk_loss_fn=lambda c: _chunk_loss(t, c),
            init_aux={"s": jnp.zeros((), dtype=jnp.float32)},
        )
    )(tree)
    vg_jaxpr = jax.make_jaxpr(
        lambda t: scan_chunked_value_and_grad(
            tree=t,
            batch_size=batch_size,
            chunk_size=chunk_size,
            slice_chunk_fn=_slice_chunk,
            chunk_loss_fn=_chunk_loss,
        )
    )(tree)

    fwd_scans = [eqn for eqn in fwd_jaxpr.jaxpr.eqns if eqn.primitive.name == "scan"]
    vg_scans = [eqn for eqn in vg_jaxpr.jaxpr.eqns if eqn.primitive.name == "scan"]
    assert len(fwd_scans) == 1 and fwd_scans[0].params["length"] == batch_size // chunk_size
    assert len(vg_scans) == 1 and vg_scans[0].params["length"] == batch_size // chunk_size

    # Top-level Jaxpr must not contain unrolled `sin` calls; `sin` belongs only inside the scan body.
    assert sum(1 for eqn in fwd_jaxpr.jaxpr.eqns if eqn.primitive.name == "sin") == 0
    assert sum(1 for eqn in vg_jaxpr.jaxpr.eqns if eqn.primitive.name == "sin") == 0


def test_grpo_and_sdpo_chunked_step_jaxpr_emit_scan():
    """Both ``grpo_step`` and ``sdpo_step`` lower ``completion_chunk_size`` to ``lax.scan`` in training."""
    mesh = _single_device_mesh()
    weight = jnp.zeros((PROMPT_LEN + COMP_LEN + 4, VOCAB), dtype=jnp.float32)
    grpo_batch = _make_grpo_batch(
        seed=42,
        batch_size=8,
        include_difficulty_weights=False,
        empty_tail_rows=0,
        include_behavior=False,
        include_dppo=False,
    )
    sdpo_batch = _make_sdpo_batch(seed=42, batch_size=8)

    def _run_grpo(w):
        st_obj = _ToyState({"weight": w}, mesh)
        out_state, metrics = grpo_step(
            state=st_obj,
            batch=grpo_batch,
            num_generations=2,
            beta=0.05,
            partition_spec=PartitionSpec(),
            gradient_accumulation_steps=1,
            is_training=True,
            loss_type="dapo",
            completion_chunk_size=2,
        )
        return out_state.graphstate["weight"], metrics.loss

    def _run_sdpo(w):
        st_obj = _ToyState({"weight": w}, mesh)
        out_state, metrics = sdpo_step(
            state=st_obj,
            batch=sdpo_batch,
            num_generations=2,
            teacher_prompt_length=PROMPT_LEN + 2,
            beta=0.05,
            distillation_type="jsd",
            distillation_weight=1.0,
            logprob_vocab_chunk_size=None,
            max_loss_completion_tokens=None,
            completion_chunk_size=2,
            partition_spec=PartitionSpec(),
            gradient_accumulation_steps=1,
            is_training=True,
        )
        return out_state.graphstate["weight"], metrics.loss

    grpo_scans = [eqn for eqn in jax.make_jaxpr(_run_grpo)(weight).jaxpr.eqns if eqn.primitive.name == "scan"]
    sdpo_scans = [eqn for eqn in jax.make_jaxpr(_run_sdpo)(weight).jaxpr.eqns if eqn.primitive.name == "scan"]
    assert any(eqn.params["length"] == 4 for eqn in grpo_scans)
    assert any(eqn.params["length"] == 4 for eqn in sdpo_scans)


@settings(max_examples=24, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    batch_size=st.integers(min_value=2, max_value=10),
    chunk_size=st.integers(min_value=1, max_value=5),
    empty_chunks=st.integers(min_value=1, max_value=3),
)
def test_masked_sum_and_count_empty_chunk_invariance(
    seed: int,
    batch_size: int,
    chunk_size: int,
    empty_chunks: int,
):
    """Appending all-zero masked chunks must not bias chunked masked means (regression for per-chunk clamp)."""
    rng = np.random.default_rng(seed)
    x_valid = rng.normal(0.0, 2.0, size=(batch_size, COMP_LEN)).astype(np.float32)
    mask_valid = rng.integers(0, 2, size=(batch_size, COMP_LEN)).astype(np.float32)
    pad_rows = empty_chunks * chunk_size
    x = jnp.asarray(np.concatenate([x_valid, np.full((pad_rows, COMP_LEN), 99.0, dtype=np.float32)], axis=0))
    mask = jnp.asarray(np.concatenate([mask_valid, np.zeros((pad_rows, COMP_LEN), dtype=np.float32)], axis=0))

    expected = jnp.sum(x * mask) / jnp.maximum(jnp.sum(mask), 1.0)
    num_total = jnp.zeros((), dtype=jnp.float32)
    den_total = jnp.zeros((), dtype=jnp.float32)
    for start in range(0, int(x.shape[0]), chunk_size):
        c_num, c_den = _masked_sum_and_count(x[start : start + chunk_size], mask[start : start + chunk_size])
        num_total = num_total + c_num
        den_total = den_total + c_den
    actual = num_total / jnp.maximum(den_total, 1.0)
    np.testing.assert_allclose(float(actual), float(expected), rtol=1e-5, atol=1e-6)


@settings(max_examples=30, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    loss_type=st.sampled_from(["grpo", "bnpo", "dr_grpo", "dapo", "cispo", "sapo", "luspo", "vespo", "gmpo", "dppo"]),
    batch_size=st.sampled_from([4, 6, 8]),
    chunk_size=st.sampled_from([1, 2, 3, 4]),
    beta=st.sampled_from([0.0, 0.05]),
    include_difficulty_weights=st.booleans(),
    has_empty_chunk=st.booleans(),
    include_behavior=st.booleans(),
    is_training=st.booleans(),
)
def test_grpo_chunked_scan_parity_across_loss_types_and_masks(
    seed: int,
    loss_type: str,
    batch_size: int,
    chunk_size: int,
    beta: float,
    include_difficulty_weights: bool,
    has_empty_chunk: bool,
    include_behavior: bool,
    is_training: bool,
):
    """Chunked ``grpo_step`` matches unchunked loss, gradients, and all metrics across every loss type."""
    if chunk_size >= batch_size:
        return
    mesh = _single_device_mesh()
    rng = np.random.default_rng(seed + 17)
    init_weight = jnp.asarray(rng.normal(0.0, 0.2, size=(PROMPT_LEN + COMP_LEN, VOCAB)).astype(np.float32))
    empty_rows = chunk_size if has_empty_chunk and batch_size - chunk_size >= 2 else 0
    dppo_div = "binary_tv" if loss_type == "dppo" else None
    batch = _make_grpo_batch(
        seed=seed,
        batch_size=batch_size,
        include_difficulty_weights=include_difficulty_weights,
        empty_tail_rows=empty_rows,
        include_behavior=include_behavior,
        include_dppo=dppo_div is not None,
    )
    common_kwargs = dict(
        batch=batch,
        num_generations=2,
        beta=beta,
        partition_spec=PartitionSpec(),
        gradient_accumulation_steps=1,
        is_training=is_training,
        loss_type=loss_type,
        epsilon=0.2,
        epsilon_high=0.25,
        dppo_divergence_type=dppo_div,
        off_policy_k3_threshold=0.5 if include_behavior else None,
    )

    ref_out = grpo_step(state=_ToyState({"weight": init_weight}, mesh), completion_chunk_size=None, **common_kwargs)
    chk_out = grpo_step(
        state=_ToyState({"weight": init_weight}, mesh),
        completion_chunk_size=chunk_size,
        **common_kwargs,
    )

    if is_training:
        ref_state, ref_metrics = ref_out
        chk_state, chk_metrics = chk_out
        np.testing.assert_allclose(
            np.asarray(chk_state.graphstate["weight"]),
            np.asarray(ref_state.graphstate["weight"]),
            rtol=1e-4,
            atol=1e-5,
        )
    else:
        ref_metrics = ref_out
        chk_metrics = chk_out

    np.testing.assert_allclose(float(chk_metrics.loss), float(ref_metrics.loss), rtol=1e-4, atol=1e-5)
    assert set(chk_metrics.other_metrics.keys()) == set(ref_metrics.other_metrics.keys())
    for key, ref_val in ref_metrics.other_metrics.items():
        if key == "mean_entropy":
            assert np.isnan(float(chk_metrics.other_metrics[key])) and np.isnan(float(ref_val))
            continue
        np.testing.assert_allclose(
            float(chk_metrics.other_metrics[key]),
            float(ref_val),
            rtol=1e-4,
            atol=1e-5,
            err_msg=f"Metric mismatch for {key!r} (loss_type={loss_type}, chunk_size={chunk_size})",
        )


@settings(max_examples=20, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    batch_size=st.sampled_from([4, 6]),
    chunk_size=st.sampled_from([1, 2, 3]),
    beta=st.sampled_from([0.0, 0.1]),
    full_logit=st.booleans(),
    distillation_type=st.sampled_from(["kl", "jsd"]),
    is_training=st.booleans(),
)
def test_sdpo_chunked_scan_parity_properties(
    seed: int,
    batch_size: int,
    chunk_size: int,
    beta: float,
    full_logit: bool,
    distillation_type: str,
    is_training: bool,
):
    """Chunked ``sdpo_step`` matches unchunked loss, gradients, and all metrics."""
    mesh = _single_device_mesh()
    rng = np.random.default_rng(seed + 31)
    init_weight = jnp.asarray(rng.normal(0.0, 0.2, size=(PROMPT_LEN + COMP_LEN + 4, VOCAB)).astype(np.float32))
    batch = _make_sdpo_batch(seed=seed, batch_size=batch_size)
    common_kwargs = dict(
        batch=batch,
        num_generations=2,
        teacher_prompt_length=PROMPT_LEN + 2,
        beta=beta,
        distillation_type=distillation_type,
        distillation_weight=1.0,
        logprob_vocab_chunk_size=None,
        max_loss_completion_tokens=None,
        partition_spec=PartitionSpec(),
        gradient_accumulation_steps=1,
        is_training=is_training,
        full_logit_distillation=full_logit,
    )

    ref_out = sdpo_step(state=_ToyState({"weight": init_weight}, mesh), completion_chunk_size=None, **common_kwargs)
    chk_out = sdpo_step(
        state=_ToyState({"weight": init_weight}, mesh),
        completion_chunk_size=chunk_size,
        **common_kwargs,
    )

    if is_training:
        ref_state, ref_metrics = ref_out
        chk_state, chk_metrics = chk_out
        np.testing.assert_allclose(
            np.asarray(chk_state.graphstate["weight"]),
            np.asarray(ref_state.graphstate["weight"]),
            rtol=1e-4,
            atol=1e-5,
        )
    else:
        ref_metrics = ref_out
        chk_metrics = chk_out

    np.testing.assert_allclose(float(chk_metrics.loss), float(ref_metrics.loss), rtol=1e-4, atol=1e-5)
    assert set(chk_metrics.other_metrics.keys()) == set(ref_metrics.other_metrics.keys())
    for key, ref_val in ref_metrics.other_metrics.items():
        np.testing.assert_allclose(
            float(chk_metrics.other_metrics[key]),
            float(ref_val),
            rtol=1e-4,
            atol=1e-5,
            err_msg=f"SDPO metric mismatch for {key!r} (chunk_size={chunk_size}, full_logit={full_logit})",
        )


def test_grpo_chunked_scan_with_gradient_accumulation_and_prefix_shared_guard():
    """Chunked scan composes cleanly with ``gradient_accumulation_steps > 1`` and guards ``prefix_shared_forward``."""
    mesh = _single_device_mesh()
    rng = np.random.default_rng(77)
    init_weight = jnp.asarray(rng.normal(0.0, 0.2, size=(PROMPT_LEN + COMP_LEN, VOCAB)).astype(np.float32))
    batch = _make_grpo_batch(
        seed=77,
        batch_size=8,
        include_difficulty_weights=True,
        empty_tail_rows=2,
        include_behavior=True,
        include_dppo=False,
    )
    common = dict(
        batch=batch,
        num_generations=2,
        beta=0.05,
        partition_spec=PartitionSpec(),
        gradient_accumulation_steps=2,
        is_training=True,
        loss_type="dapo",
        epsilon=0.2,
        epsilon_high=0.25,
    )
    ref_state, ref_metrics = grpo_step(
        state=_ToyState({"weight": init_weight}, mesh), completion_chunk_size=None, **common
    )
    chk_state, chk_metrics = grpo_step(state=_ToyState({"weight": init_weight}, mesh), completion_chunk_size=2, **common)
    np.testing.assert_allclose(
        np.asarray(chk_state.graphstate["weight"]),
        np.asarray(ref_state.graphstate["weight"]),
        rtol=1e-4,
        atol=1e-5,
    )
    np.testing.assert_allclose(float(chk_metrics.loss), float(ref_metrics.loss), rtol=1e-4, atol=1e-5)

    with pytest.raises(NotImplementedError, match="prefix_shared_forward"):
        grpo_step(
            state=_ToyState({"weight": init_weight}, mesh),
            completion_chunk_size=2,
            prefix_shared_forward=True,
            **common,
        )


def test_allow_scan_false_unrolls_for_mpmd_and_matches_scan():
    """MPMD fallback (``allow_scan=False``) emits top-level ops without ``scan`` and matches scanned results."""
    batch_size, chunk_size = 8, 2
    x = jnp.arange(batch_size * 4, dtype=jnp.float32).reshape(batch_size, 4) * 0.1
    tree = {"w": jnp.asarray([0.2, -0.3, 0.4, -0.1], dtype=jnp.float32)}

    def _slice_chunk(start, size, dynamic):
        return slice_leading_axis(x, start, size, dynamic=dynamic)

    def _chunk_loss(active_tree, chunk):
        return jnp.sum(jnp.sin(chunk * active_tree["w"][None, :])), {"s": jnp.sum(chunk)}

    mpmd_fwd_jaxpr = jax.make_jaxpr(
        lambda t: scan_chunked_loss(
            batch_size=batch_size,
            chunk_size=chunk_size,
            slice_chunk_fn=_slice_chunk,
            chunk_loss_fn=lambda c: _chunk_loss(t, c),
            allow_scan=False,
        )
    )(tree)
    mpmd_vg_jaxpr = jax.make_jaxpr(
        lambda t: scan_chunked_value_and_grad(
            tree=t,
            batch_size=batch_size,
            chunk_size=chunk_size,
            slice_chunk_fn=_slice_chunk,
            chunk_loss_fn=_chunk_loss,
            allow_scan=False,
        )
    )(tree)
    assert [eqn for eqn in mpmd_fwd_jaxpr.jaxpr.eqns if eqn.primitive.name == "scan"] == []
    assert [eqn for eqn in mpmd_vg_jaxpr.jaxpr.eqns if eqn.primitive.name == "scan"] == []
    assert sum(1 for eqn in mpmd_fwd_jaxpr.jaxpr.eqns if eqn.primitive.name == "sin") == batch_size // chunk_size

    (scan_loss, scan_aux), scan_grads = scan_chunked_value_and_grad(
        tree=tree,
        batch_size=batch_size,
        chunk_size=chunk_size,
        slice_chunk_fn=_slice_chunk,
        chunk_loss_fn=_chunk_loss,
        allow_scan=True,
    )
    (mpmd_loss, mpmd_aux), mpmd_grads = scan_chunked_value_and_grad(
        tree=tree,
        batch_size=batch_size,
        chunk_size=chunk_size,
        slice_chunk_fn=_slice_chunk,
        chunk_loss_fn=_chunk_loss,
        allow_scan=False,
    )
    np.testing.assert_allclose(float(mpmd_loss), float(scan_loss), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(float(mpmd_aux["s"]), float(scan_aux["s"]), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(mpmd_grads["w"]), np.asarray(scan_grads["w"]), rtol=1e-5, atol=1e-6)


def test_shared_generation_model_kwargs_preserved_across_dynamic_and_static_chunk_slicing():
    """Shared generation keys (e.g. ``image_max_grid_size``) are never sliced even when dim-0 == batch_size."""
    batch_size, chunk_size = 2, 1
    shared_grid = jnp.asarray([16, 16], dtype=jnp.int32)
    per_row = jnp.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
    kwargs = {"image_max_grid_size": shared_grid, "pixel_values": per_row}

    static_kwargs = slice_prompt_aligned_model_kwargs(kwargs, 0, chunk_size, prompt_batch_size=batch_size)
    assert tuple(static_kwargs["image_max_grid_size"].shape) == (2,)
    assert tuple(static_kwargs["pixel_values"].shape) == (1, 2)

    prepared = {
        "completion_batch_size": batch_size,
        "completion_model_kwargs": kwargs,
        "expanded_prompt_ids": jnp.zeros((batch_size, PROMPT_LEN), dtype=jnp.int32),
        "expanded_prompt_mask": jnp.ones((batch_size, PROMPT_LEN), dtype=jnp.int32),
        "completion_ids": jnp.zeros((batch_size, COMP_LEN), dtype=jnp.int32),
        "completion_mask": jnp.ones((batch_size, COMP_LEN), dtype=jnp.float32),
        "completion_attention_mask": jnp.ones((batch_size, COMP_LEN), dtype=jnp.float32),
        "advantages": jnp.ones((batch_size, 1), dtype=jnp.float32),
        "difficulty_weights": jnp.ones((batch_size, 1), dtype=jnp.float32),
        "old_per_token_logps": None,
        "ref_per_token_logps": None,
        "sampling_per_token_logps": None,
        "sampling_topk_indices": None,
        "sampling_topk_logps": None,
        "importance_sampling_ratio": None,
        "behavior_per_token_logps": None,
    }
    dyn_chunk = _slice_grpo_chunk(prepared, jnp.asarray(0, dtype=jnp.int32), chunk_size, dynamic=True)
    stat_chunk = _slice_grpo_chunk(prepared, 0, chunk_size, dynamic=False)
    assert tuple(dyn_chunk["model_kwargs"]["image_max_grid_size"].shape) == (2,)
    assert tuple(stat_chunk["model_kwargs"]["image_max_grid_size"].shape) == (2,)
    assert tuple(dyn_chunk["model_kwargs"]["pixel_values"].shape) == (1, 2)
    assert tuple(stat_chunk["model_kwargs"]["pixel_values"].shape) == (1, 2)
