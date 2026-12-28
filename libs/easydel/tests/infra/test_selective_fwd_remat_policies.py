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

"""Pure-host symbolic tests for selective forward gradient-checkpointing policies."""

from __future__ import annotations

import functools
import json

import jax
import jax.numpy as jnp
import pytest
import spectrax as spx
from easydel.infra.etils import GRADIENT_CHECKPOINT_TARGETS, EasyDeLGradientCheckPointers
from easydel.infra.utils import (
    _save_attn_fwd_policy,
    _save_attn_proj_fwd_policy,
    _save_attn_ssm_fwd_policy,
    _save_attn_ssm_inproj_moe_fwd_policy,
    _save_attn_ssm_moe_down_fwd_policy,
    _save_attn_ssm_moe_fwd_policy,
    _save_attn_ssm_moe_proj_fwd_policy,
    _save_moe_up_down_fwd_policy,
    _save_moe_up_fwd_policy,
    _save_moe_up_proj_fwd_policy,
    _save_ssm_fwd_policy,
    _save_ssm_inproj_fwd_policy,
    auto_remat,
    get_gradient_checkpoint_policy,
)
from easydel.layers.linears import ColumnParallelLinear, ParallelLinear
from easydel.modules.nemotron_h import modeling_nemotron_h
from easydel.modules.nemotron_h.nemotron_h_configuration import NemotronHConfig
from jax._src.ad_checkpoint import saved_residuals
from jax.ad_checkpoint import checkpoint_name
from jax.extend.core import Primitive


def _collect_primitives(jaxpr) -> list[tuple[str, dict]]:
    """Recursively collect ``(primitive_name, params)`` from a closed or open jaxpr."""
    inner = jaxpr.jaxpr if hasattr(jaxpr, "jaxpr") else jaxpr
    found: list[tuple[str, dict]] = []
    for eqn in inner.eqns:
        found.append((eqn.primitive.name, dict(eqn.params)))
        for val in eqn.params.values():
            if hasattr(val, "eqns") or hasattr(val, "jaxpr"):
                found.extend(_collect_primitives(val))
            elif isinstance(val, (tuple, list)):
                for item in val:
                    if hasattr(item, "eqns") or hasattr(item, "jaxpr"):
                        found.extend(_collect_primitives(item))
    return found


@pytest.mark.cpu_ok
@pytest.mark.parametrize(
    ("enum_member", "policy_str", "expected_fn"),
    [
        (EasyDeLGradientCheckPointers.SAVE_ATTN_FWD, "save_attn_fwd", _save_attn_fwd_policy),
        (EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_FWD, "save_attn_ssm_fwd", _save_attn_ssm_fwd_policy),
        (EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_FWD, "save_attn_ssm_moe_fwd", _save_attn_ssm_moe_fwd_policy),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_PROJ_FWD,
            "save_attn_ssm_moe_proj_fwd",
            _save_attn_ssm_moe_proj_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_INPROJ_MOE_FWD,
            "save_attn_ssm_inproj_moe_fwd",
            _save_attn_ssm_inproj_moe_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_DOWN_FWD,
            "save_attn_ssm_moe_down_fwd",
            _save_attn_ssm_moe_down_fwd_policy,
        ),
    ],
)
def test_selective_fwd_policies_enum_registry_and_config_json_roundtrip(enum_member, policy_str, expected_fn):
    assert enum_member.value == policy_str
    assert get_gradient_checkpoint_policy(enum_member) is expected_fn
    assert get_gradient_checkpoint_policy(policy_str) is expected_fn

    cfg = NemotronHConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        hybrid_override_pattern="M*E-",
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        mamba_num_heads=4,
        mamba_head_dim=16,
        ssm_state_size=16,
        n_groups=2,
        chunk_size=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        moe_shared_expert_intermediate_size=32,
        n_group=1,
        topk_group=1,
        gradient_checkpointing=enum_member,
    )
    payload = json.loads(cfg.to_json_string())
    assert payload["gradient_checkpointing"] == policy_str
    restored = NemotronHConfig.from_dict(payload)
    assert restored.gradient_checkpointing == policy_str


@pytest.mark.cpu_ok
def test_gradient_checkpoint_targets_register_selective_attn_and_ssm_names():
    expected = {
        "attn_fwd_out",
        "attn_fwd_lse",
        "ssm_conv_out",
        "ssm_fwd_out",
        "ssm_fwd_dA_cumsum",
        "ssm_fwd_prev_states",
        "ssm_fwd_chunk_gates",
        "ssm_norm_out",
        "moe_shared_up",
        "moe_up_fwd",
    }
    assert expected.issubset(set(GRADIENT_CHECKPOINT_TARGETS))

    # save_only_these_names remains fully compatible with the registered targets.
    policy = get_gradient_checkpoint_policy("save_only_these_names", save_names=sorted(expected))
    assert callable(policy)
    with pytest.raises(ValueError, match="save_names must be provided"):
        get_gradient_checkpoint_policy("save_only_these_names")


@pytest.mark.cpu_ok
@pytest.mark.parametrize(
    "policy_name",
    [
        "save_attn_fwd",
        "save_attn_ssm_fwd",
        "save_attn_ssm_moe_fwd",
        "save_attn_ssm_moe_proj_fwd",
        "save_attn_ssm_inproj_moe_fwd",
        "save_attn_ssm_moe_down_fwd",
    ],
)
def test_auto_remat_leaves_parallel_linear_unwrapped_for_selective_fwd_policies(policy_name):
    class _DummyParallelLinear(ParallelLinear):
        def forward(self, x):
            return x

    class _DummyBlock(spx.Module):
        def forward(self, x):
            return x

    orig_linear_fwd = _DummyParallelLinear.forward
    assert auto_remat(_DummyParallelLinear, policy=policy_name) is _DummyParallelLinear
    assert _DummyParallelLinear.forward is orig_linear_fwd
    assert not getattr(_DummyParallelLinear.forward, "_easydel_auto_remat_wrapped", False)

    # Also verify ColumnParallelLinear itself is left untouched.
    orig_col_fwd = ColumnParallelLinear.forward
    assert auto_remat(ColumnParallelLinear, policy=policy_name) is ColumnParallelLinear
    assert ColumnParallelLinear.forward is orig_col_fwd

    # Non-ParallelLinear modules are still wrapped cleanly.
    assert auto_remat(_DummyBlock, policy=policy_name) is _DummyBlock
    assert getattr(_DummyBlock.forward, "_easydel_auto_remat_wrapped", False)


@pytest.mark.cpu_ok
@pytest.mark.parametrize(
    ("gc_policy", "targets", "expected_types"),
    [
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_FWD,
            None,
            {
                0: modeling_nemotron_h._NemotronHRematNothingBlock,
                1: modeling_nemotron_h._NemotronHRematAttnFwdBlock,
                2: modeling_nemotron_h._NemotronHRematNothingBlock,
                3: modeling_nemotron_h._NemotronHRematNothingBlock,
            },
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_FWD,
            None,
            {
                0: modeling_nemotron_h._NemotronHRematSsmFwdBlock,
                1: modeling_nemotron_h._NemotronHRematAttnFwdBlock,
                2: modeling_nemotron_h._NemotronHRematNothingBlock,
                3: modeling_nemotron_h._NemotronHRematNothingBlock,
            },
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_FWD,
            None,
            {
                0: modeling_nemotron_h._NemotronHRematSsmFwdBlock,
                1: modeling_nemotron_h._NemotronHRematAttnFwdBlock,
                2: modeling_nemotron_h._NemotronHRematMoeUpFwdBlock,
                3: modeling_nemotron_h._NemotronHRematNothingBlock,
            },
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_PROJ_FWD,
            None,
            {
                0: modeling_nemotron_h._NemotronHRematSsmFwdBlock,
                1: modeling_nemotron_h._NemotronHRematAttnProjFwdBlock,
                2: modeling_nemotron_h._NemotronHRematMoeUpProjFwdBlock,
                3: modeling_nemotron_h._NemotronHRematNothingBlock,
            },
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_INPROJ_MOE_FWD,
            None,
            {
                0: modeling_nemotron_h._NemotronHRematSsmInProjFwdBlock,
                1: modeling_nemotron_h._NemotronHRematAttnProjFwdBlock,
                2: modeling_nemotron_h._NemotronHRematMoeUpFwdBlock,
                3: modeling_nemotron_h._NemotronHRematNothingBlock,
            },
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_DOWN_FWD,
            None,
            {
                0: modeling_nemotron_h._NemotronHRematSsmFwdBlock,
                1: modeling_nemotron_h._NemotronHRematAttnProjFwdBlock,
                2: modeling_nemotron_h._NemotronHRematMoeUpDownFwdBlock,
                3: modeling_nemotron_h._NemotronHRematNothingBlock,
            },
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ONLY_THESE_NAMES,
            ["attn_fwd_out", "attn_fwd_lse", "ssm_fwd_out", "ssm_fwd_dA_cumsum", "ssm_fwd_prev_states"],
            {
                0: modeling_nemotron_h.NemotronHBlock,
                1: modeling_nemotron_h.NemotronHBlock,
                2: modeling_nemotron_h.NemotronHBlock,
                3: modeling_nemotron_h.NemotronHBlock,
            },
        ),
    ],
)
def test_nemotron_h_model_assigns_per_block_type_remat_specializations(monkeypatch, gc_policy, targets, expected_types):
    # Prevent in-place mutation of NemotronHBlock.forward from leaking across tests.
    orig_base_fwd = modeling_nemotron_h.NemotronHBlock.forward
    monkeypatch.setattr(modeling_nemotron_h.NemotronHBlock, "forward", orig_base_fwd)

    # Stub heavy submodule constructors so zero array allocation or XLA execution occurs.
    class _StubModule(spx.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self._init_kwargs = kwargs

    class _StubBlockMixin:
        def __init__(self, config, layer_idx, *args, **kwargs):
            self.config = config
            self.layer_idx = layer_idx
            self.block_type = config.layers_block_type[layer_idx]

    monkeypatch.setattr(modeling_nemotron_h, "Embed", _StubModule)
    monkeypatch.setattr(modeling_nemotron_h, "RMSNorm", _StubModule)
    monkeypatch.setattr(modeling_nemotron_h.NemotronHBlock, "__init__", _StubBlockMixin.__init__)

    cfg = NemotronHConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        hybrid_override_pattern="M*E-",
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        mamba_num_heads=4,
        mamba_head_dim=16,
        ssm_state_size=16,
        n_groups=2,
        chunk_size=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        moe_shared_expert_intermediate_size=32,
        n_group=1,
        topk_group=1,
        gradient_checkpointing=gc_policy,
        gradient_checkpointing_targets=targets,
    )

    model = modeling_nemotron_h.NemotronHModel(config=cfg, rngs=spx.Rngs(0))
    assert len(model.layers) == 4
    for idx, expected_cls in expected_types.items():
        assert type(model.layers[idx]) is expected_cls
        assert getattr(type(model.layers[idx]).forward, "_easydel_auto_remat_wrapped", False)


@pytest.mark.cpu_ok
def test_save_ssm_fwd_policy_saves_only_ssm_residuals_and_dces_forward_stages():
    # Abstract primitives representing the 3 TileLang SSD forward stages (zero execution).
    stage1_p = Primitive("mock_ssm2_stage1")
    stage2_p = Primitive("mock_ssm2_stage2")
    stage3_p = Primitive("mock_ssm2_stage3")
    stage1_p.multiple_results = True
    stage2_p.multiple_results = True

    stage1_p.def_abstract_eval(
        lambda x: (
            jax.core.ShapedArray((1, 4, 8, 16), jnp.float32),  # dA_cumsum
            jax.core.ShapedArray((1, 4, 8, 16, 32), jnp.float32),  # states
        )
    )
    stage2_p.def_abstract_eval(
        lambda states, dA: (
            jax.core.ShapedArray((1, 4, 8, 16, 32), jnp.bfloat16),  # prev_states (compact bf16!)
            jax.core.ShapedArray((1, 4, 16, 32), jnp.float32),  # hf
        )
    )
    stage3_p.def_abstract_eval(lambda x, prev_states, dA: jax.core.ShapedArray(x.shape, x.dtype))

    @jax.custom_vjp
    def fake_ssm2(x):
        dA, states = stage1_p.bind(x)
        prev_states, _ = stage2_p.bind(states, dA)
        return stage3_p.bind(x, prev_states, dA)

    def _fwd(x):
        dA, states = stage1_p.bind(x)
        prev_states, _ = stage2_p.bind(states, dA)
        y = stage3_p.bind(x, prev_states, dA)
        dA = checkpoint_name(dA, "ssm_fwd_dA_cumsum")
        prev_states = checkpoint_name(prev_states, "ssm_fwd_prev_states")
        y = checkpoint_name(y, "ssm_fwd_out")
        return y, (x, dA, prev_states)

    def _bwd(res, g):
        x, dA, prev_states = res
        return (x * 0.0 + g + jnp.sum(dA).astype(x.dtype) + jnp.sum(prev_states).astype(x.dtype),)

    fake_ssm2.defvjp(_fwd, _bwd)

    @functools.partial(jax.remat, policy=_save_ssm_fwd_policy)
    def mamba_block(h, w_in, w_out):
        proj = checkpoint_name(h @ w_in, "ssm_input_proj")
        conv = checkpoint_name(proj * 1.1, "ssm_conv_out")
        y = fake_ssm2(conv)
        normed = checkpoint_name(y * 0.5, "ssm_norm_out")
        return normed @ w_out

    h_spec = jax.ShapeDtypeStruct((1, 128, 32), jnp.bfloat16)
    wi_spec = jax.ShapeDtypeStruct((32, 64), jnp.bfloat16)
    wo_spec = jax.ShapeDtypeStruct((64, 32), jnp.bfloat16)

    residuals = saved_residuals(mamba_block, h_spec, wi_spec, wo_spec)
    saved_shapes_dtypes = {(tuple(v.shape), v.dtype) for v, _ in residuals}
    # Inputs to remat block are always residuals; among intermediates ONLY the 3 SSM tags are saved.
    assert ((1, 4, 8, 16), jnp.dtype(jnp.float32)) in saved_shapes_dtypes  # dA_cumsum
    assert ((1, 4, 8, 16, 32), jnp.dtype(jnp.bfloat16)) in saved_shapes_dtypes  # compact bf16 prev_states
    assert ((1, 128, 64), jnp.dtype(jnp.bfloat16)) in saved_shapes_dtypes  # y (ssm_fwd_out)
    # Must NOT save duplicate proj/conv/normed (1, 128, 64) copies (only 1 copy: ssm_fwd_out).
    count_seq64 = sum(1 for v, _ in residuals if tuple(v.shape) == (1, 128, 64))
    assert count_seq64 == 1

    # Confirm all 3 forward SSD stages are completely DCE'd from the remat2 backward jaxpr.
    grad_jaxpr = jax.make_jaxpr(jax.grad(lambda h, wi, wo: jnp.sum(mamba_block(h, wi, wo))))(h_spec, wi_spec, wo_spec)
    remat_eqns = [eqn for eqn in grad_jaxpr.jaxpr.eqns if eqn.primitive.name == "remat2"]
    assert len(remat_eqns) == 1
    bwd_prims = {name for name, _ in _collect_primitives(remat_eqns[0].params["jaxpr"])}
    assert not (bwd_prims & {"mock_ssm2_stage1", "mock_ssm2_stage2", "mock_ssm2_stage3"})


@pytest.mark.cpu_ok
@pytest.mark.parametrize("fwd_symbol", ["gmm_fwd_persistent", "gmm_fwd_t", "gmmv3_fwd_noscale"])
def test_save_moe_up_fwd_policy_saves_single_up_output_and_dces_down_output(fwd_symbol):
    tl_p = Primitive("ejkernel_tilelang_kernel_call")
    tl_p.multiple_results = False

    def _tl_abstract(*args, prim_func=None, out_shape=None, out_dtype=None):
        return jax.core.ShapedArray(out_shape, out_dtype)

    tl_p.def_abstract_eval(_tl_abstract)

    class _FakePrimFunc:
        def __init__(self, symbol: str):
            self._symbol = symbol
            self.attrs = {"global_symbol": symbol}

        def __hash__(self) -> int:
            return hash(self._symbol)

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _FakePrimFunc) and self._symbol == other._symbol

    sched_pf = _FakePrimFunc("gmm_schedule")
    fwd_pf = _FakePrimFunc(fwd_symbol)

    def _make_gmm(out_dim: int, *, save_out_for_relu2: bool):
        @jax.custom_vjp
        def _gmm(x, w):
            sched = tl_p.bind(x, prim_func=sched_pf, out_shape=(16,), out_dtype=jnp.int32)
            return tl_p.bind(x, w, sched, prim_func=fwd_pf, out_shape=(x.shape[0], out_dim), out_dtype=x.dtype)

        def _fwd(x, w):
            sched = tl_p.bind(x, prim_func=sched_pf, out_shape=(16,), out_dtype=jnp.int32)
            out = tl_p.bind(x, w, sched, prim_func=fwd_pf, out_shape=(x.shape[0], out_dim), out_dtype=x.dtype)
            if save_out_for_relu2:
                out = checkpoint_name(out, "moe_up_fwd")
            return out, (x, w, sched, out if save_out_for_relu2 else None)

        def _bwd(res, g):
            x, w, sched, saved_act = res
            scale = jnp.sum(sched).astype(x.dtype)
            if saved_act is not None:
                g = g * (saved_act + scale)
            return x * 0.0 + jnp.sum(g).astype(x.dtype), w * 0.0 + jnp.sum(g).astype(w.dtype)

        _gmm.defvjp(_fwd, _bwd)
        return _gmm

    up_gmm = _make_gmm(48, save_out_for_relu2=True)
    down_gmm = _make_gmm(32, save_out_for_relu2=False)

    @functools.partial(jax.remat, policy=_save_moe_up_fwd_policy)
    def moe_block(h, w_up, w_down, router_w):
        # Permuted x_rows (64, 32) is intentionally NOT saved (recomputed in bwd).
        x_rows = jnp.concatenate([h, h], axis=0)
        up_out = checkpoint_name(up_gmm(x_rows, w_up), "mlp_gate")
        # Even when backward of router-weighted gather consumes down_out (like
        # moe_row_gather_sum_vec -> moe_row_gather_dot_vec), down_out must NOT be saved!
        down_out = checkpoint_name(down_gmm(up_out, w_down), "mlp_down") * router_w[:, None]
        return down_out[:32] + down_out[32:]

    h_spec = jax.ShapeDtypeStruct((32, 32), jnp.bfloat16)
    wu_spec = jax.ShapeDtypeStruct((4, 32, 48), jnp.bfloat16)
    wd_spec = jax.ShapeDtypeStruct((4, 48, 32), jnp.bfloat16)
    rw_spec = jax.ShapeDtypeStruct((64,), jnp.bfloat16)

    residuals = saved_residuals(moe_block, h_spec, wu_spec, wd_spec, rw_spec)
    shapes = [tuple(v.shape) for v, _ in residuals]

    # Exactly ONE copy of up_out (64, 48) is saved; ZERO copies of x_rows (64, 32) or down_out (64, 32).
    assert shapes.count((64, 48)) == 1
    assert shapes.count((64, 32)) == 0

    # Confirm up_gmm forward is DCE'd from remat2 bwd while down_gmm may recompute (not saved).
    grad_jaxpr = jax.make_jaxpr(jax.grad(lambda h, wu, wd, rw: jnp.sum(moe_block(h, wu, wd, rw)), argnums=(0, 1, 2, 3)))(
        h_spec, wu_spec, wd_spec, rw_spec
    )
    remat_eqns = [eqn for eqn in grad_jaxpr.jaxpr.eqns if eqn.primitive.name == "remat2"]
    assert len(remat_eqns) == 1
    bwd_tl_out_shapes = [
        params["out_shape"]
        for name, params in _collect_primitives(remat_eqns[0].params["jaxpr"])
        if name == "ejkernel_tilelang_kernel_call" and params["prim_func"] == fwd_pf
    ]
    # up_gmm (64, 48) is saved and never recomputed in bwd; only down_gmm (64, 32) recomputes for d_router_w.
    assert (64, 48) not in bwd_tl_out_shapes


@pytest.mark.cpu_ok
@pytest.mark.parametrize(
    "triton_name",
    [
        "ejkernel::triton::grouped_matmul_fwd_persistent",
        "ejkernel::triton::grouped_matmul_fwd_tma_persistent",
        "ejkernel::triton::grouped_matmul_fwd",
    ],
)
def test_save_moe_up_fwd_policy_saves_single_triton_up_output_and_dces_down_output(triton_name):
    tr_p = Primitive("triton_kernel_call")
    tr_p.multiple_results = False

    def _tr_abstract(*args, name="", fn=None, out_shape=None, out_dtype=None):
        return jax.core.ShapedArray(out_shape, out_dtype)

    tr_p.def_abstract_eval(_tr_abstract)

    def _make_gmm(out_dim: int, *, save_out_for_relu2: bool):
        @jax.custom_vjp
        def _gmm(x, w):
            sched = tr_p.bind(
                x,
                name="ejkernel::triton::grouped_matmul_schedule",
                out_shape=(16,),
                out_dtype=jnp.int32,
            )
            return tr_p.bind(
                x,
                w,
                sched,
                name=triton_name,
                out_shape=(x.shape[0], out_dim),
                out_dtype=x.dtype,
            )

        def _fwd(x, w):
            sched = tr_p.bind(
                x,
                name="ejkernel::triton::grouped_matmul_schedule",
                out_shape=(16,),
                out_dtype=jnp.int32,
            )
            out = tr_p.bind(
                x,
                w,
                sched,
                name=triton_name,
                out_shape=(x.shape[0], out_dim),
                out_dtype=x.dtype,
            )
            if save_out_for_relu2:
                out = checkpoint_name(out, "moe_up_fwd")
            return out, (x, w, sched, out if save_out_for_relu2 else None)

        def _bwd(res, g):
            x, w, sched, saved_act = res
            scale = jnp.sum(sched).astype(x.dtype)
            if saved_act is not None:
                g = g * (saved_act + scale)
            return x * 0.0 + jnp.sum(g).astype(x.dtype), w * 0.0 + jnp.sum(g).astype(w.dtype)

        _gmm.defvjp(_fwd, _bwd)
        return _gmm

    up_gmm = _make_gmm(48, save_out_for_relu2=True)
    down_gmm = _make_gmm(32, save_out_for_relu2=False)

    @functools.partial(jax.remat, policy=_save_moe_up_fwd_policy)
    def moe_block(h, w_up, w_down, router_w):
        x_rows = jnp.concatenate([h, h], axis=0)
        up_out = checkpoint_name(up_gmm(x_rows, w_up), "mlp_gate")
        down_out = checkpoint_name(down_gmm(up_out, w_down), "mlp_down") * router_w[:, None]
        return down_out[:32] + down_out[32:]

    h_spec = jax.ShapeDtypeStruct((32, 32), jnp.bfloat16)
    wu_spec = jax.ShapeDtypeStruct((4, 32, 48), jnp.bfloat16)
    wd_spec = jax.ShapeDtypeStruct((4, 48, 32), jnp.bfloat16)
    rw_spec = jax.ShapeDtypeStruct((64,), jnp.bfloat16)

    residuals = saved_residuals(moe_block, h_spec, wu_spec, wd_spec, rw_spec)
    shapes = [tuple(v.shape) for v, _ in residuals]

    assert shapes.count((64, 48)) == 1
    assert shapes.count((64, 32)) == 0

    grad_jaxpr = jax.make_jaxpr(jax.grad(lambda h, wu, wd, rw: jnp.sum(moe_block(h, wu, wd, rw)), argnums=(0, 1, 2, 3)))(
        h_spec, wu_spec, wd_spec, rw_spec
    )
    remat_eqns = [eqn for eqn in grad_jaxpr.jaxpr.eqns if eqn.primitive.name == "remat2"]
    assert len(remat_eqns) == 1
    bwd_tr_out_shapes = [
        params["out_shape"]
        for name, params in _collect_primitives(remat_eqns[0].params["jaxpr"])
        if name == "triton_kernel_call" and params["name"] == triton_name
    ]
    assert (64, 48) not in bwd_tr_out_shapes


@pytest.mark.cpu_ok
def test_save_attn_ssm_moe_proj_fwd_saves_qkv_and_shared_up_only():
    @functools.partial(jax.remat, policy=_save_attn_proj_fwd_policy)
    def attn_block(x, w_qkv, w_o):
        qkv = checkpoint_name(x @ w_qkv, "attn_qkv")
        out = checkpoint_name(jnp.tanh(qkv), "attn_fwd_out")
        return checkpoint_name(out @ w_o, "attn_output")

    @functools.partial(jax.remat, policy=_save_moe_up_proj_fwd_policy)
    def moe_shared_block(x, w_up, w_down):
        shared_up = checkpoint_name(x @ w_up, "moe_shared_up")
        shared_act = checkpoint_name(jnp.square(jax.nn.relu(shared_up)), "mlp_act")
        return checkpoint_name(shared_act @ w_down, "mlp_down")

    x_spec = jax.ShapeDtypeStruct((16, 32), jnp.bfloat16)
    wqkv_spec = jax.ShapeDtypeStruct((32, 48), jnp.bfloat16)
    wo_spec = jax.ShapeDtypeStruct((48, 32), jnp.bfloat16)
    attn_res = [tuple(v.shape) for v, _ in saved_residuals(attn_block, x_spec, wqkv_spec, wo_spec)]
    # Both attn_qkv (16, 48) and attn_fwd_out (16, 48) are saved; attn_output (16, 32) is not.
    assert attn_res.count((16, 48)) == 2

    wup_spec = jax.ShapeDtypeStruct((32, 40), jnp.bfloat16)
    wd_spec = jax.ShapeDtypeStruct((40, 32), jnp.bfloat16)
    moe_res = [tuple(v.shape) for v, _ in saved_residuals(moe_shared_block, x_spec, wup_spec, wd_spec)]
    # Exactly shared_up (16, 40) is saved; mlp_act and mlp_down are recomputed.
    assert moe_res.count((16, 40)) == 1
    assert moe_res.count((16, 32)) == 1  # only input x, not mlp_down


@pytest.mark.cpu_ok
def test_nemotron_h_52l_strided_inproj_and_moe_down_remat_budgets(monkeypatch):
    class _StubModule(spx.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    class _StubBlockMixin:
        def __init__(self, config, layer_idx, *args, **kwargs):
            self.config = config
            self.layer_idx = layer_idx
            self.block_type = config.layers_block_type[layer_idx]

    monkeypatch.setattr(modeling_nemotron_h, "Embed", _StubModule)
    monkeypatch.setattr(modeling_nemotron_h, "RMSNorm", _StubModule)
    monkeypatch.setattr(modeling_nemotron_h.NemotronHBlock, "__init__", _StubBlockMixin.__init__)

    pattern_52l = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
    assert len(pattern_52l) == 52

    def _build_52l(policy: EasyDeLGradientCheckPointers):
        cfg = NemotronHConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            hybrid_override_pattern=pattern_52l,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            mamba_num_heads=4,
            mamba_head_dim=16,
            ssm_state_size=16,
            n_groups=2,
            chunk_size=16,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            moe_shared_expert_intermediate_size=32,
            n_group=1,
            topk_group=1,
            gradient_checkpointing=policy,
        )
        return modeling_nemotron_h.NemotronHModel(config=cfg, rngs=spx.Rngs(0))

    model_inproj = _build_52l(EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_INPROJ_MOE_FWD)
    counts_inproj: dict[type, int] = {}
    for layer in model_inproj.layers:
        counts_inproj[type(layer)] = counts_inproj.get(type(layer), 0) + 1
    assert counts_inproj == {
        modeling_nemotron_h._NemotronHRematSsmInProjFwdBlock: 14,
        modeling_nemotron_h._NemotronHRematSsmFwdBlock: 9,
        modeling_nemotron_h._NemotronHRematMoeUpFwdBlock: 23,
        modeling_nemotron_h._NemotronHRematAttnProjFwdBlock: 6,
    }

    model_down = _build_52l(EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_DOWN_FWD)
    counts_down: dict[type, int] = {}
    for layer in model_down.layers:
        counts_down[type(layer)] = counts_down.get(type(layer), 0) + 1
    assert counts_down == {
        modeling_nemotron_h._NemotronHRematSsmFwdBlock: 23,
        modeling_nemotron_h._NemotronHRematMoeUpDownFwdBlock: 9,
        modeling_nemotron_h._NemotronHRematMoeUpFwdBlock: 14,
        modeling_nemotron_h._NemotronHRematAttnProjFwdBlock: 6,
    }


@pytest.mark.cpu_ok
def test_save_ssm_inproj_and_moe_up_down_policies_dce_expected_forward_ops():
    # 1) _save_ssm_inproj_fwd_policy DCEs in_proj GEMM while not saving conv/norm tensors.
    @functools.partial(jax.remat, policy=_save_ssm_inproj_fwd_policy)
    def mamba_proj_block(h, w_in, w_out):
        proj = checkpoint_name(h @ w_in, "ssm_input_proj")
        conv = checkpoint_name(proj * 1.1, "ssm_conv_out")
        ssm_out = checkpoint_name(jnp.tanh(conv), "ssm_fwd_out")
        normed = checkpoint_name(ssm_out * 0.5, "ssm_norm_out")
        return normed @ w_out

    h_spec = jax.ShapeDtypeStruct((1, 64, 32), jnp.bfloat16)
    wi_spec = jax.ShapeDtypeStruct((32, 96), jnp.bfloat16)
    wo_spec = jax.ShapeDtypeStruct((96, 32), jnp.bfloat16)

    ssm_res = [tuple(v.shape) for v, _ in saved_residuals(mamba_proj_block, h_spec, wi_spec, wo_spec)]
    # Exactly ssm_input_proj (1, 64, 96) and ssm_fwd_out (1, 64, 96) are saved (2 copies, not 4).
    assert ssm_res.count((1, 64, 96)) == 2
    ssm_grad_jaxpr = jax.make_jaxpr(
        jax.grad(lambda h, wi, wo: jnp.sum(mamba_proj_block(h, wi, wo).astype(jnp.float32)), argnums=(0, 1, 2))
    )(h_spec, wi_spec, wo_spec)
    ssm_remat = [eqn for eqn in ssm_grad_jaxpr.jaxpr.eqns if eqn.primitive.name == "remat2"]
    assert len(ssm_remat) == 1
    bwd_inproj_dots = [
        eqn
        for eqn in ssm_remat[0].params["jaxpr"].eqns
        if eqn.primitive.name == "dot_general"
        and tuple(eqn.invars[1].aval.shape) == (32, 96)
        and tuple(eqn.outvars[0].aval.shape) == (1, 64, 96)
    ]
    assert bwd_inproj_dots == []

    # 2) _save_moe_up_down_fwd_policy DCEs BOTH up_gmm and down_gmm while not saving shared mlp_down.
    tl_p = Primitive("mock_moe_gmm_fwd")
    tl_p.multiple_results = False
    tl_p.def_abstract_eval(lambda *args, out_shape=None, out_dtype=None: jax.core.ShapedArray(out_shape, out_dtype))

    def _make_gmm(out_dim: int, *, tag: str | None):
        @jax.custom_vjp
        def _gmm(x, w):
            return tl_p.bind(x, w, out_shape=(x.shape[0], out_dim), out_dtype=x.dtype)

        def _fwd(x, w):
            out = tl_p.bind(x, w, out_shape=(x.shape[0], out_dim), out_dtype=x.dtype)
            if tag is not None:
                out = checkpoint_name(out, tag)
            return out, (x, w, out if tag is not None else None)

        def _bwd(res, g):
            x, w, saved = res
            if saved is not None:
                g = g * saved
            return x * 0.0 + jnp.sum(g).astype(x.dtype), w * 0.0 + jnp.sum(g).astype(w.dtype)

        _gmm.defvjp(_fwd, _bwd)
        return _gmm

    up_gmm = _make_gmm(48, tag="moe_up_fwd")
    down_gmm = _make_gmm(32, tag=None)

    @functools.partial(jax.remat, policy=_save_moe_up_down_fwd_policy)
    def moe_down_block(h, w_up, w_down, w_sh_up, w_sh_down, rw):
        x_rows = jnp.concatenate([h, h], axis=0)
        up_out = checkpoint_name(up_gmm(x_rows, w_up), "mlp_gate")
        down_out = checkpoint_name(down_gmm(up_out, w_down), "mlp_down")
        routed = down_out[:16] * rw[:16, None] + down_out[16:] * rw[16:, None]
        sh_up = checkpoint_name(h @ w_sh_up, "moe_shared_up")
        sh_down = checkpoint_name(jnp.square(jax.nn.relu(sh_up)) @ w_sh_down, "mlp_down")
        return routed + sh_down

    hm = jax.ShapeDtypeStruct((16, 32), jnp.bfloat16)
    wu = jax.ShapeDtypeStruct((4, 32, 48), jnp.bfloat16)
    wd = jax.ShapeDtypeStruct((4, 48, 32), jnp.bfloat16)
    wsu = jax.ShapeDtypeStruct((32, 40), jnp.bfloat16)
    wsd = jax.ShapeDtypeStruct((40, 32), jnp.bfloat16)
    rw = jax.ShapeDtypeStruct((32,), jnp.bfloat16)

    moe_res = [tuple(v.shape) for v, _ in saved_residuals(moe_down_block, hm, wu, wd, wsu, wsd, rw)]
    # Routed moe_up_fwd (32, 48) and routed mlp_down (32, 32) are saved; shared mlp_down (16, 32) is DCE'd!
    assert moe_res.count((32, 48)) == 1
    assert moe_res.count((32, 32)) == 1
    assert moe_res.count((16, 32)) == 1  # only input hm, never shared mlp_down
    assert moe_res.count((16, 40)) == 0  # shared_up is not saved

    moe_grad_jaxpr = jax.make_jaxpr(
        jax.grad(
            lambda *a: jnp.sum(moe_down_block(*a).astype(jnp.float32)),
            argnums=(0, 1, 2, 3, 4, 5),
        )
    )(hm, wu, wd, wsu, wsd, rw)
    moe_remat = [eqn for eqn in moe_grad_jaxpr.jaxpr.eqns if eqn.primitive.name == "remat2"]
    assert len(moe_remat) == 1
    bwd_gmms = [
        params["out_shape"]
        for name, params in _collect_primitives(moe_remat[0].params["jaxpr"])
        if name == "mock_moe_gmm_fwd"
    ]
    assert bwd_gmms == []


@pytest.mark.cpu_ok
def test_nemotron_h_topk_router_avoids_bf16_to_fp32_activation_cast():
    cfg = NemotronHConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        hybrid_override_pattern="E",
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        moe_shared_expert_intermediate_size=32,
        n_group=1,
        topk_group=1,
    )
    # bf16 weights + bf16 compute -> weight_to_input (zero activation bf16->fp32 copy, fp32 logits output)
    # Use spx.eval_shape so no JAX array computation executes on CPU under @pytest.mark.cpu_ok.
    router_bf16 = spx.eval_shape(
        lambda: modeling_nemotron_h.NemotronHTopkRouter(
            cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0)
        )
    )
    assert router_bf16.input_cast_mode == "weight_to_input"
    gd, st = spx.export(router_bf16)
    x_spec = jax.ShapeDtypeStruct((1, 128, 64), jnp.bfloat16)
    jaxpr = jax.make_jaxpr(lambda s, x: spx.bind(gd, s)(x, flatten=False))(st, x_spec)
    converts = [
        (tuple(e.invars[0].aval.shape), e.invars[0].aval.dtype, e.outvars[0].aval.dtype)
        for e in jaxpr.jaxpr.eqns
        if e.primitive.name == "convert_element_type"
    ]
    assert converts == []
    assert jaxpr.out_avals[0].dtype == jnp.dtype(jnp.float32)

    # Mixed precision (fp32 router weights + bf16 compute) keeps compute_dtype so fp32 weights are never truncated.
    router_mixed = spx.eval_shape(
        lambda: modeling_nemotron_h.NemotronHTopkRouter(
            cfg, dtype=jnp.bfloat16, param_dtype=jnp.float32, rngs=spx.Rngs(0)
        )
    )
    assert router_mixed.input_cast_mode == "compute_dtype"
