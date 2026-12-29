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

"""Pure-host symbolic unit tests for PR #328 grad_sync, StepEngine, fused_proj, and PLE sharding fixes."""

from __future__ import annotations

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx
from easydel.infra.loss_utils import LossMetrics
from easydel.infra.sharding import dp_spmd_vmap_scope
from easydel.layers.embeddings._ple import PLELayer
from easydel.layers.linears import ColumnParallelLinear, RowParallelLinear
from easydel.layers.linears._fused_proj import (
    _should_replicate_fused_row_weights,
    fused_parallel_projections_and_split,
)
from easydel.trainers import _step_engine
from easydel.trainers.grad_sync import (
    active_gradient_sync_mode,
    make_local_grad_zeros,
    reduce_grad_leaf_in_shard_map,
    resolve_grad_sync_plan,
)
from easydel.trainers.training_utils import _build_grad_sync_batch_pspecs, minibatch_call
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec


def _collect_primitive_names(jaxpr) -> list[str]:
    """Recursively collect JAX primitive names from a closed or open jaxpr."""
    inner = jaxpr.jaxpr if hasattr(jaxpr, "jaxpr") else jaxpr
    names: list[str] = []
    for eqn in inner.eqns:
        names.append(eqn.primitive.name)
        for val in eqn.params.values():
            if hasattr(val, "eqns") or hasattr(val, "jaxpr"):
                names.extend(_collect_primitive_names(val))
            elif isinstance(val, (tuple, list)):
                for item in val:
                    if hasattr(item, "eqns") or hasattr(item, "jaxpr"):
                        names.extend(_collect_primitive_names(item))
    return names


def _make_mesh(shape: tuple[int, ...], axis_names: tuple[str, ...], *, explicit: bool = False) -> Mesh:
    devs = np.array(jax.local_devices()[: int(np.prod(shape))]).reshape(shape)
    if explicit:
        return Mesh(devs, axis_names, axis_types=(AxisType.Explicit,) * len(axis_names))
    return Mesh(devs, axis_names)


@pytest.mark.cpu_ok
def test_resolve_grad_sync_plan_returns_none_inside_dp_spmd_scope():
    mesh = _make_mesh((2, 4), ("dp", "fsdp"))
    p_sh = {"w": NamedSharding(mesh, PartitionSpec("fsdp", None))}
    p_shapes = {"w": jax.ShapeDtypeStruct((8, 4), jnp.bfloat16)}

    for mode in ("zero1", "zero2"):
        plan = resolve_grad_sync_plan(mode, mesh, p_sh, param_shapes=p_shapes)
        assert plan is not None
        assert plan.sync_axes == ("dp", "fsdp")
        with dp_spmd_vmap_scope("dp"):
            assert resolve_grad_sync_plan(mode, mesh, p_sh, param_shapes=p_shapes) is None


@pytest.mark.cpu_ok
def test_step_engine_disables_dp_spmd_for_non_per_microbatch_grad_sync(monkeypatch):
    seen: list[dict] = []

    mesh_dp = _make_mesh((2, 4), ("dp", "fsdp"))

    def _make_dummy_state():
        return types.SimpleNamespace(
            step=0,
            graphstate={"w": jax.ShapeDtypeStruct((4, 4), jnp.bfloat16)},
            model=types.SimpleNamespace(mesh=mesh_dp),
        )

    def _fake_make_sizes(*, batch, gradient_accumulation_steps, batch_partition_spec):
        return 8, 8 // gradient_accumulation_steps, batch_partition_spec

    def _fake_apply_batch_sharding(batch, partition_spec, mesh, mode):
        return batch

    def _fake_can_use_dp(**kwargs):
        seen.append({"called_can_use_dp": True})
        return True

    def _fake_dp_step(**kwargs):
        raise AssertionError("dp_spmd_step_gradients must not run when gradient_sync_mode != 'per_microbatch'")

    def _fake_minibatch_call(
        *, state, batch, minibatch_size, grad_fn, microbatch_weight_fn=None, gradient_sync_mode=None
    ):
        seen.append({"minibatch_sync_mode": gradient_sync_mode, "minibatch_size": minibatch_size})
        return state.graphstate, LossMetrics(loss=jax.ShapeDtypeStruct((), jnp.float32))

    def _fake_update_metrics(*, metrics, learning_rate_fn, step, gradients):
        return metrics

    def _fake_update_state(*, state, gradients, loss_config, metrics):
        return state

    monkeypatch.setattr(_step_engine, "make_assertions_and_get_sizes", _fake_make_sizes)
    monkeypatch.setattr(_step_engine, "_apply_batch_sharding", _fake_apply_batch_sharding)
    monkeypatch.setattr(_step_engine, "can_use_dp_spmd_vmap", _fake_can_use_dp)
    monkeypatch.setattr(_step_engine, "dp_spmd_step_gradients", _fake_dp_step)
    monkeypatch.setattr(_step_engine, "minibatch_call", _fake_minibatch_call)
    monkeypatch.setattr(_step_engine, "update_metrics", _fake_update_metrics)
    monkeypatch.setattr(_step_engine, "update_state_respectfully", _fake_update_state)

    def _prepare(state, batch, accum_steps, use_dp_spmd, **kwargs):
        seen.append({"prepare_use_dp_spmd": use_dp_spmd})
        return batch, None, None

    objective = _step_engine.StepObjective(
        name="dummy",
        compute_loss=lambda m, b, **kw: (None, None),
        prepare_train_batch=_prepare,
        use_dp_spmd=True,
    )
    batch = {"input_ids": jax.ShapeDtypeStruct((8, 16), jnp.int32)}

    # Explicit gradient_sync_mode="zero2" with accum > 1 disables dp_spmd.
    seen.clear()
    _step_engine.StepEngine.run_step(
        objective,
        _make_dummy_state(),
        batch,
        is_training=True,
        gradient_accumulation_steps=2,
        gradient_sync_mode="zero2",
    )
    assert {"prepare_use_dp_spmd": False} in seen
    assert {"called_can_use_dp": True} not in seen
    assert {"minibatch_sync_mode": "zero2", "minibatch_size": 4} in seen

    # ContextVar active_gradient_sync_mode("zero1") with accum > 1 also disables dp_spmd.
    seen.clear()
    with active_gradient_sync_mode("zero1"):
        _step_engine.StepEngine.run_step(
            objective,
            _make_dummy_state(),
            batch,
            is_training=True,
            gradient_accumulation_steps=2,
            gradient_sync_mode=None,
        )
    assert {"prepare_use_dp_spmd": False} in seen
    assert {"called_can_use_dp": True} not in seen

    # With accum == 1, dp_spmd remains eligible even if gradient_sync_mode="zero2".
    seen.clear()
    monkeypatch.setattr(_step_engine, "dp_spmd_step_gradients", lambda **kw: (None, None, None))
    _step_engine.StepEngine.run_step(
        objective,
        _make_dummy_state(),
        batch,
        is_training=True,
        gradient_accumulation_steps=1,
        gradient_sync_mode="zero2",
    )
    assert {"called_can_use_dp": True} in seen
    assert {"prepare_use_dp_spmd": True} in seen


@pytest.mark.cpu_ok
def test_build_grad_sync_batch_pspecs_mrope_shared_and_incompatible_fallbacks():
    batch = {
        "input_ids": jax.ShapeDtypeStruct((16, 32), jnp.int32),
        "position_ids": jax.ShapeDtypeStruct((3, 16, 32), jnp.int32),
        "visual_position_ids": jax.ShapeDtypeStruct((3, 16, 32), jnp.int32),
        "image_max_grid_size": jax.ShapeDtypeStruct((2,), jnp.int32),
        "num_items_in_batch": jax.ShapeDtypeStruct((), jnp.float32),
        "optional_none": None,
    }
    pspecs, reason = _build_grad_sync_batch_pspecs(batch, 16, ("dp", "fsdp"))
    assert reason is None
    assert pspecs["input_ids"] == PartitionSpec(("dp", "fsdp"), None)
    assert pspecs["position_ids"] == PartitionSpec(None, ("dp", "fsdp"), None)
    assert pspecs["visual_position_ids"] == PartitionSpec(None, ("dp", "fsdp"), None)
    assert pspecs["image_max_grid_size"] == PartitionSpec()
    assert pspecs["num_items_in_batch"] == PartitionSpec()
    assert pspecs["optional_none"] is None

    # prompt_group_size > 1 must fall back.
    pspecs_pg, reason_pg = _build_grad_sync_batch_pspecs(batch, 16, "fsdp", prompt_group_size=4)
    assert pspecs_pg is None and reason_pg is not None and "prompt_group_size" in reason_pg

    # Packed-embed keys must fall back.
    for packed_key in ("image_grid_thw", "image_embeds", "image_embed_positions", "image_embed_mask"):
        bad_batch = {
            "input_ids": jax.ShapeDtypeStruct((16, 32), jnp.int32),
            packed_key: jax.ShapeDtypeStruct((16, 3), jnp.int32),
        }
        ps_bad, reason_bad = _build_grad_sync_batch_pspecs(bad_batch, 16, "fsdp")
        assert ps_bad is None and reason_bad is not None and packed_key in reason_bad

    # Unaligned non-scalar vision tensor must fall back.
    ragged_batch = {
        "input_ids": jax.ShapeDtypeStruct((16, 32), jnp.int32),
        "pixel_values": jax.ShapeDtypeStruct((24, 3, 14, 14), jnp.bfloat16),
    }
    ps_rag, reason_rag = _build_grad_sync_batch_pspecs(ragged_batch, 16, "fsdp")
    assert ps_rag is None and reason_rag is not None and "pixel_values" in reason_rag


@pytest.mark.cpu_ok
def test_minibatch_call_ep_once_weighted_unwrapped_vs_fallback_and_float0():
    mesh_ep = _make_mesh((8,), ("ep",))
    p_sh_ep = {
        "w_exp": NamedSharding(mesh_ep, PartitionSpec("ep", None)),
        "w_dense": NamedSharding(mesh_ep, PartitionSpec(None, None)),
        "idx": NamedSharding(mesh_ep, PartitionSpec()),
    }
    p_sds_ep = {
        "w_exp": jax.ShapeDtypeStruct((16, 4), jnp.bfloat16),
        "w_dense": jax.ShapeDtypeStruct((4, 4), jnp.bfloat16),
        "idx": jax.ShapeDtypeStruct((4,), jnp.int32),
    }
    batch_sds = {"x": jax.ShapeDtypeStruct((16, 4), jnp.bfloat16)}

    def _loss_fn(p, mb):
        y = jnp.sum(mb["x"].astype(jnp.float32)) * jnp.sum(p["w_dense"].astype(jnp.float32)) + jnp.sum(
            p["w_exp"].astype(jnp.float32)
        )
        return y, LossMetrics(loss=y)

    def _weight_fn(p, mb):
        return jnp.sum(mb["x"].astype(jnp.float32) * 0.0 + 1.0)

    # 1. Unwrappable jax.value_and_grad with ep_once + weights -> traces inside shard_map cleanly with float0 intact.
    vg = jax.value_and_grad(_loss_fn, has_aux=True, allow_int=True)

    def _trace_ep_weighted(p, b):
        st = types.SimpleNamespace(graphstate=p)
        return minibatch_call(
            state=st,
            batch=b,
            minibatch_size=8,
            grad_fn=vg,
            microbatch_weight_fn=_weight_fn,
            gradient_sync_mode="ep_once",
            param_shardings=p_sh_ep,
        )

    with jax.set_mesh(mesh_ep):
        jaxpr_ep = jax.make_jaxpr(_trace_ep_weighted)(p_sds_ep, batch_sds)
        out_grads_ep, _ = jax.eval_shape(_trace_ep_weighted, p_sds_ep, batch_sds)
    prims_ep = _collect_primitive_names(jaxpr_ep)
    assert "shard_map" in prims_ep
    assert out_grads_ep["idx"].dtype == jax.dtypes.float0
    assert out_grads_ep["w_exp"].shape == (16, 4)

    # 2. Non-unwrappable custom grad_fn with ep_once + weights -> falls back to per_microbatch (no shard_map).
    def _opaque_grad_fn(p, mb):
        return vg(p, mb)

    def _trace_ep_fallback(p, b):
        st = types.SimpleNamespace(graphstate=p)
        return minibatch_call(
            state=st,
            batch=b,
            minibatch_size=8,
            grad_fn=_opaque_grad_fn,
            microbatch_weight_fn=_weight_fn,
            gradient_sync_mode="ep_once",
            param_shardings=p_sh_ep,
        )

    with jax.set_mesh(mesh_ep):
        jaxpr_fb = jax.make_jaxpr(_trace_ep_fallback)(p_sds_ep, batch_sds)
    assert "shard_map" not in _collect_primitive_names(jaxpr_fb)


@pytest.mark.cpu_ok
def test_grad_sync_float0_in_reduce_make_zeros_and_zero2_minibatch():
    mesh = _make_mesh((8,), ("fsdp",))
    p_sh = {
        "w": NamedSharding(mesh, PartitionSpec("fsdp", None)),
        "i_sharded": NamedSharding(mesh, PartitionSpec("fsdp", None)),
    }
    p_sds = {
        "w": jax.ShapeDtypeStruct((16, 4), jnp.bfloat16),
        "i_sharded": jax.ShapeDtypeStruct((16, 4), jnp.int32),
    }
    plan_z1 = resolve_grad_sync_plan("zero1", mesh, p_sh, param_shapes=p_sds)
    assert plan_z1 is not None

    # make_local_grad_zeros handles float0 leaves cleanly.
    f0_tree = {
        "w": jax.ShapeDtypeStruct((16, 4), jnp.bfloat16),
        "i_sharded": jax.ShapeDtypeStruct((16, 4), jax.dtypes.float0),
    }
    z_out = jax.eval_shape(lambda t: make_local_grad_zeros(t, plan_z1), f0_tree)
    assert z_out["i_sharded"].dtype == jax.dtypes.float0
    assert z_out["i_sharded"].shape == (8, 16, 4)

    # reduce_grad_leaf_in_shard_map short-circuits float0 with exact scattered shape and zero collectives.
    def _reduce_f0(g_full):
        return jax.shard_map(
            lambda x: reduce_grad_leaf_in_shard_map(
                x,
                PartitionSpec("fsdp", None),
                True,
                sync_axes=("fsdp",),
                divisor=8.0,
                target_dtype=jax.dtypes.float0,
                squeeze_leading=False,
            ),
            mesh=mesh,
            in_specs=PartitionSpec(None, None),
            out_specs=PartitionSpec("fsdp", None),
            check_vma=False,
        )(g_full)

    f0_sds = jax.ShapeDtypeStruct((16, 4), jax.dtypes.float0)
    jaxpr_red = jax.make_jaxpr(_reduce_f0)(f0_sds)
    prims_red = _collect_primitive_names(jaxpr_red)
    assert "psum_scatter" not in prims_red and "psum" not in prims_red
    assert jax.eval_shape(_reduce_f0, f0_sds).shape == (16, 4)
    assert jax.eval_shape(_reduce_f0, f0_sds).dtype == jax.dtypes.float0

    # minibatch_call under zero2 (uniform + weighted) preserves sharded float0 leaves cleanly.
    batch_sds = {"x": jax.ShapeDtypeStruct((16, 4), jnp.bfloat16)}

    def _loss_fn(p, mb):
        y = jnp.sum(mb["x"].astype(jnp.float32)) * jnp.sum(p["w"].astype(jnp.float32))
        return y, LossMetrics(loss=y)

    vg = jax.value_and_grad(_loss_fn, has_aux=True, allow_int=True)
    for w_fn in (None, lambda p, mb: jnp.sum(mb["x"].astype(jnp.float32) * 0.0 + 1.0)):

        def _trace_z2(p, b, _wfn=w_fn):
            st = types.SimpleNamespace(graphstate=p)
            return minibatch_call(
                state=st,
                batch=b,
                minibatch_size=8,
                grad_fn=vg,
                microbatch_weight_fn=_wfn,
                gradient_sync_mode="zero2",
                param_shardings=p_sh,
            )

        with jax.set_mesh(mesh):
            grads_out, _ = jax.eval_shape(_trace_z2, p_sds, batch_sds)
        assert grads_out["i_sharded"].dtype == jax.dtypes.float0
        assert grads_out["i_sharded"].shape == (16, 4)
        assert grads_out["w"].dtype == jnp.bfloat16


@pytest.mark.cpu_ok
def test_fused_proj_disables_replicate_weights_under_manual_mesh_axes():
    mesh = _make_mesh((8,), ("fsdp",))
    row_a = spx.eval_shape(
        lambda: RowParallelLinear(16, 8, use_bias=False, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))
    )
    row_b = spx.eval_shape(
        lambda: RowParallelLinear(16, 4, use_bias=False, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(1))
    )
    col_a = spx.eval_shape(
        lambda: ColumnParallelLinear(
            16, 8, use_bias=False, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(2)
        )
    )

    # Outside manual axes: RowParallelLinear enables replicate_weights, ColumnParallelLinear does not.
    assert _should_replicate_fused_row_weights(row_a) is True
    assert _should_replicate_fused_row_weights(col_a) is False

    # Inside jax.shard_map tracing (manual fsdp=8 axis): _should_replicate_fused_row_weights is False
    # and fused_parallel_projections_and_split emits zero sharding_constraint primitives.
    gd_a, st_a = spx.export(row_a)
    gd_b, st_b = spx.export(row_b)
    seen_inside_manual: list[bool] = []

    def _run_in_shard_map(x, sa, sb):
        def _body(xl, sal, sbl):
            la = spx.bind(gd_a, sal)
            lb = spx.bind(gd_b, sbl)
            seen_inside_manual.append(_should_replicate_fused_row_weights(la))
            return fused_parallel_projections_and_split((la, lb), xl)

        return jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(PartitionSpec("fsdp", None), PartitionSpec(), PartitionSpec()),
            out_specs=(PartitionSpec("fsdp", None), PartitionSpec("fsdp", None)),
            check_vma=False,
        )(x, sa, sb)

    jaxpr = jax.make_jaxpr(_run_in_shard_map)(jax.ShapeDtypeStruct((8, 16), jnp.bfloat16), st_a, st_b)
    assert seen_inside_manual == [False]
    assert "sharding_constraint" not in _collect_primitive_names(jaxpr)


@pytest.mark.cpu_ok
def test_ple_resolve_gpu_conv_sharding_explicit_mesh_weight_and_segment_ids():
    explicit_mesh = _make_mesh((2, 4), ("fsdp", "tp"), explicit=True)
    x_sharded = jax.ShapeDtypeStruct(
        (4, 16, 32),
        jnp.bfloat16,
        sharding=NamedSharding(explicit_mesh, PartitionSpec("fsdp", None, "tp")),
    )
    seg_ok = jax.ShapeDtypeStruct(
        (4, 16),
        jnp.int32,
        sharding=NamedSharding(explicit_mesh, PartitionSpec("fsdp", None)),
    )
    seg_bad_batch = jax.ShapeDtypeStruct(
        (4, 16),
        jnp.int32,
        sharding=NamedSharding(explicit_mesh, PartitionSpec(None, None)),
    )
    seg_bad_seq = jax.ShapeDtypeStruct(
        (4, 16),
        jnp.int32,
        sharding=NamedSharding(explicit_mesh, PartitionSpec("fsdp", "tp")),
    )

    def _make_ple_stub(conv_spec: PartitionSpec):
        stub = object.__new__(PLELayer)
        object.__setattr__(stub, "config", types.SimpleNamespace(mesh=explicit_mesh, runtime_sharding_resolver=None))
        object.__setattr__(
            stub,
            "conv1d",
            types.SimpleNamespace(
                value=jax.ShapeDtypeStruct(
                    (4, 1, 32),
                    jnp.bfloat16,
                    sharding=NamedSharding(explicit_mesh, conv_spec),
                )
            ),
        )
        return stub

    # Replicated conv1d vs c_ax='tp' on explicit mesh -> must fall back (not crash shard_map).
    ple_repl = _make_ple_stub(PartitionSpec(None, None, None))
    ok, _, _, _ = ple_repl._resolve_gpu_conv_sharding(x_sharded, batch_size=4, channels=32, segment_ids=seg_ok)
    assert ok is False

    # Matching conv1d P(None, None, 'tp') and segment_ids P('fsdp', None) -> eligible.
    ple_tp = _make_ple_stub(PartitionSpec(None, None, "tp"))
    ok_tp, m_tp, in_specs_tp, out_spec_tp = ple_tp._resolve_gpu_conv_sharding(
        x_sharded, batch_size=4, channels=32, segment_ids=seg_ok
    )
    assert ok_tp is True
    assert m_tp is explicit_mesh
    assert in_specs_tp == (
        PartitionSpec("fsdp", None, "tp"),
        PartitionSpec("tp", None),
        None,
        None,
        PartitionSpec("fsdp", None),
    )
    assert out_spec_tp == PartitionSpec("fsdp", None, "tp")

    # Mismatched batch sharding or sequence-sharded segment_ids on explicit mesh -> must fall back.
    ok_bad_b, _, _, _ = ple_tp._resolve_gpu_conv_sharding(
        x_sharded, batch_size=4, channels=32, segment_ids=seg_bad_batch
    )
    assert ok_bad_b is False
    ok_bad_s, _, _, _ = ple_tp._resolve_gpu_conv_sharding(x_sharded, batch_size=4, channels=32, segment_ids=seg_bad_seq)
    assert ok_bad_s is False
