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
    _save_attn_ssm_moe_dispatch_fwd_policy,
    _save_attn_ssm_moe_down_fwd_policy,
    _save_attn_ssm_moe_fwd_policy,
    _save_attn_ssm_moe_proj_fwd_policy,
    _save_attn_ssm_moe_wy_fwd_policy,
    _save_moe_up_down_fwd_policy,
    _save_moe_up_fwd_policy,
    _save_moe_up_proj_fwd_policy,
    _save_ssm_fwd_policy,
    _save_ssm_inproj_fwd_policy,
    _save_ssm_wy_fwd_policy,
    auto_remat,
    get_gradient_checkpoint_policy,
    resolve_hybrid_remat_layer_cls,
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
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_QUARTER_MOE_FWD,
            "save_attn_ssm_quarter_moe_fwd",
            _save_attn_ssm_moe_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_THIRD_MOE_FWD,
            "save_attn_ssm_third_moe_fwd",
            _save_attn_ssm_moe_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_FIVE_TWELFTHS_MOE_FWD,
            "save_attn_ssm_five_twelfths_moe_fwd",
            _save_attn_ssm_moe_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_HALF_MOE_FWD,
            "save_attn_ssm_half_moe_fwd",
            _save_attn_ssm_moe_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_HALF_MOE_HALF_WY_FWD,
            "save_attn_ssm_half_moe_half_wy_fwd",
            _save_attn_ssm_moe_wy_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_HALF_MOE_WY_FWD,
            "save_attn_ssm_half_moe_wy_fwd",
            _save_attn_ssm_moe_wy_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_60PCT_MOE_FWD,
            "save_attn_ssm_60pct_moe_fwd",
            _save_attn_ssm_moe_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_60PCT_MOE_QUARTER_WY_FWD,
            "save_attn_ssm_60pct_moe_quarter_wy_fwd",
            _save_attn_ssm_moe_wy_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_60PCT_MOE_HALF_WY_FWD,
            "save_attn_ssm_60pct_moe_half_wy_fwd",
            _save_attn_ssm_moe_wy_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_60PCT_MOE_WY_FWD,
            "save_attn_ssm_60pct_moe_wy_fwd",
            _save_attn_ssm_moe_wy_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_65PCT_MOE_FWD,
            "save_attn_ssm_65pct_moe_fwd",
            _save_attn_ssm_moe_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_TWO_THIRDS_MOE_FWD,
            "save_attn_ssm_two_thirds_moe_fwd",
            _save_attn_ssm_moe_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_70PCT_MOE_FWD,
            "save_attn_ssm_70pct_moe_fwd",
            _save_attn_ssm_moe_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_THREE_QUARTERS_MOE_FWD,
            "save_attn_ssm_three_quarters_moe_fwd",
            _save_attn_ssm_moe_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOST_MOE_FWD,
            "save_attn_ssm_most_moe_fwd",
            _save_attn_ssm_moe_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_90PCT_MOE_FWD,
            "save_attn_ssm_90pct_moe_fwd",
            _save_attn_ssm_moe_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_NEAR_ALL_MOE_FWD,
            "save_attn_ssm_near_all_moe_fwd",
            _save_attn_ssm_moe_fwd_policy,
        ),
        (EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_FWD, "save_attn_ssm_moe_fwd", _save_attn_ssm_moe_fwd_policy),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_HALF_DISPATCH_FWD,
            "save_attn_ssm_moe_half_dispatch_fwd",
            _save_attn_ssm_moe_dispatch_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_DISPATCH_FWD,
            "save_attn_ssm_moe_dispatch_fwd",
            _save_attn_ssm_moe_dispatch_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_HALF_WY_FWD,
            "save_attn_ssm_moe_half_wy_fwd",
            _save_attn_ssm_moe_wy_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_TWO_THIRDS_WY_FWD,
            "save_attn_ssm_moe_two_thirds_wy_fwd",
            _save_attn_ssm_moe_wy_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_70PCT_WY_FWD,
            "save_attn_ssm_moe_70pct_wy_fwd",
            _save_attn_ssm_moe_wy_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_THREE_QUARTERS_WY_FWD,
            "save_attn_ssm_moe_three_quarters_wy_fwd",
            _save_attn_ssm_moe_wy_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_80PCT_WY_FWD,
            "save_attn_ssm_moe_80pct_wy_fwd",
            _save_attn_ssm_moe_wy_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_90PCT_WY_FWD,
            "save_attn_ssm_moe_90pct_wy_fwd",
            _save_attn_ssm_moe_wy_fwd_policy,
        ),
        (
            EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_WY_FWD,
            "save_attn_ssm_moe_wy_fwd",
            _save_attn_ssm_moe_wy_fwd_policy,
        ),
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


@pytest.mark.cpu_ok
@pytest.mark.parametrize(
    ("policy_name", "expected_nemotron_saved", "expected_hybrid_saved"),
    [
        ("save_attn_ssm_quarter_moe_fwd", 6, 10),
        ("save_attn_ssm_third_moe_fwd", 8, 14),
        ("save_attn_ssm_five_twelfths_moe_fwd", 10, 16),
        ("save_attn_ssm_half_moe_fwd", 14, 20),
        ("save_attn_ssm_60pct_moe_fwd", 14, 24),
        ("save_attn_ssm_65pct_moe_fwd", 15, 26),
        ("save_attn_ssm_two_thirds_moe_fwd", 15, 26),
        ("save_attn_ssm_70pct_moe_fwd", 16, 28),
        ("save_attn_ssm_three_quarters_moe_fwd", 17, 30),
        ("save_attn_ssm_most_moe_fwd", 19, 32),
        ("save_attn_ssm_90pct_moe_fwd", 21, 36),
        ("save_attn_ssm_near_all_moe_fwd", 22, 39),
    ],
)
def test_partial_moe_remat_policies_layer_selection(
    policy_name: str,
    expected_nemotron_saved: int,
    expected_hybrid_saved: int,
):
    cfg = NemotronHConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=52,
        hybrid_override_pattern="MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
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
        gradient_checkpointing=policy_name,
    )
    model = modeling_nemotron_h.NemotronHModel.lazy_init(
        config=cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0)
    )
    moe_types = [type(model.layers[i]).__name__ for i in range(52) if cfg.layers_block_type[i] == "moe"]
    assert len(moe_types) == 23
    assert sum("MoeUpFwd" in name for name in moe_types) == expected_nemotron_saved
    assert sum("Nothing" in name for name in moe_types) == 23 - expected_nemotron_saved

    class _DummyHybridLayer(spx.Module):
        def forward(self, x):
            return x

    hybrid_saved = sum(
        "moe_up_fwd"
        in resolve_hybrid_remat_layer_cls(
            _DummyHybridLayer,
            policy=policy_name,
            is_full_attention=(i % 4 == 3),
            is_moe=True,
            layer_idx=i,
        ).__name__
        for i in range(40)
    )
    assert hybrid_saved == expected_hybrid_saved


@pytest.mark.cpu_ok
def test_zero2_streaming_coalesced_rs_and_one_layer_pipeline_dag_symbolic():
    """Symbolic HLO lowering proof: 1 coalesced RS/layer and 1-layer-delayed overlap DAG."""
    import re

    import numpy as np
    from easydel.trainers.grad_sync import resolve_grad_sync_plan, value_and_grad_zero2_streaming
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("Requires >=4 host devices for symbolic FSDP HLO lowering")
    mesh = Mesh(np.array(devs[:4]), ("fsdp",))

    class _TwoWeightLayer(spx.Module):
        def __init__(self):
            self.w0 = spx.Parameter(jnp.zeros((16, 32), jnp.bfloat16))
            self.w1 = spx.Parameter(jnp.zeros((32, 16), jnp.bfloat16))
            self.scale = spx.Parameter(jnp.ones((16,), jnp.bfloat16))

        def forward(self, x):
            return (x @ self.w0.value) @ self.w1.value * self.scale.value

    RematLayer = auto_remat(_TwoWeightLayer, policy="nothing_saveable")

    class _TinyStack(spx.Module):
        def __init__(self):
            self.layers = spx.nn.ModuleList([RematLayer() for _ in range(4)])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    stack = jax.eval_shape(_TinyStack)
    gdef, state = spx.export(stack)
    spec_map = {"w0": PartitionSpec("fsdp", None), "w1": PartitionSpec(None, "fsdp"), "scale": PartitionSpec(None)}
    p_sh = jax.tree_util.tree_map_with_path(lambda path, _: NamedSharding(mesh, spec_map[path[-1].key]), state)
    plan = resolve_grad_sync_plan("zero2", mesh, p_sh)
    assert plan is not None
    p_full_sh = plan.named_sharding_tree(plan.full_param_pspecs)
    p_av = jax.tree.map(lambda x, s: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s), state, p_sh)
    p_full_av = jax.tree.map(lambda x, s: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s), state, p_full_sh)
    x_sh = NamedSharding(mesh, PartitionSpec("fsdp", None))
    x_av = jax.ShapeDtypeStruct((8, 16), jnp.bfloat16, sharding=x_sh)
    rep = NamedSharding(mesh, PartitionSpec())

    def _step(p_anc, p_full, x_in):
        def _local(p_a, p_f, x_l):
            def _lfn(p_s):
                m = spx.bind(gdef, p_s)
                return jnp.mean(m(x_l).astype(jnp.float32))

            l_val, g_sh = value_and_grad_zero2_streaming(
                _lfn,
                p_a,
                p_f,
                plan,
                divisor=plan.sync_size,
                has_aux=False,
                pipeline_depth=1,
                barrier_min_bytes=0,
            )
            return jax.lax.pmean(l_val, axis_name=plan.sync_axes), g_sh

        return jax.shard_map(
            _local,
            mesh=mesh,
            in_specs=(plan.param_pspecs, plan.full_param_pspecs, PartitionSpec("fsdp", None)),
            out_specs=(PartitionSpec(), plan.param_pspecs),
            check_vma=False,
        )(p_anc, p_full, x_in)

    hlo_pre = (
        jax.jit(_step, in_shardings=(p_sh, p_full_sh, x_sh), out_shardings=(rep, p_sh))
        .lower(p_av, p_full_av, x_av)
        .as_text("hlo")
    )

    # 4 layers * 2 zero-copy FSDP weights (axis-0 + axis-1) emit 8 direct reduce-scatter ops, 0 concat, 0 all-gather.
    rs_names = re.findall(r"^\s*([A-Za-z0-9_.\-]+)\s*=\s*[^\n]*\breduce-scatter\(", hlo_pre, flags=re.MULTILINE)
    assert len(rs_names) == 8
    assert len(re.findall(r"\ball-gather(?:-start)?\(", hlo_pre)) == 0

    # Verify 1-layer-delayed overlap DAG in the shard_map computation:
    # backward remat2 calls appear in reverse order (L3, L2, L1, L0).
    smap = next(comp for comp in hlo_pre.split("\n\n") if rs_names[0] in comp)
    defs: dict[str, str] = {}
    remat_bwd_nodes: list[str] = []
    for ln in smap.splitlines():
        m = re.match(r"\s*(?:ROOT\s+)?([A-Za-z0-9_.\-]+)\s*=\s*(.+)", ln)
        if not m:
            continue
        name, rhs = m.group(1), m.group(2)
        defs[name] = rhs
        # remat2 opt-barrier markers produced by jax.checkpoint during backward carry the layer's params+act tuple
        if name.startswith("remat2.") and "opt-barrier(" in rhs:
            remat_bwd_nodes.append(name)

    def _ancestors(node: str) -> set[str]:
        vis: set[str] = set()
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur in vis:
                continue
            vis.add(cur)
            for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_.]*\b", defs.get(cur, "")):
                if tok in defs and tok != cur and tok not in vis:
                    stack.append(tok)
        return vis

    assert len(remat_bwd_nodes) == 4
    # Pick one RS belonging strictly to each layer (L3, L2, L1) and verify zero concat + D=1 overlap DAG.
    rs_by_layer = [
        next(
            r
            for r in rs_names
            if remat_bwd_nodes[i] in _ancestors(r)
            and all(remat_bwd_nodes[j] not in _ancestors(r) for j in range(i + 1, 4))
        )
        for i in range(3)
    ]
    for r in rs_by_layer:
        assert "concatenate" not in defs[r]
    # Layer L-1 backward must NOT wait on layer L's RS (100% overlap);
    # Layer L-2 backward MUST wait on layer L's RS (bounded O(1) unreduced grad memory).
    assert rs_by_layer[0] not in _ancestors(remat_bwd_nodes[1])
    assert rs_by_layer[0] in _ancestors(remat_bwd_nodes[2])
    assert rs_by_layer[1] not in _ancestors(remat_bwd_nodes[2])
    assert rs_by_layer[1] in _ancestors(remat_bwd_nodes[3])
    assert rs_by_layer[2] not in _ancestors(remat_bwd_nodes[3])

    # Also verify pipeline_depth=2 (RS_L3 overlaps BOTH L2 and L1 before L0, zero concat, no false RS-to-RS chain).
    def _step_d2(p_anc, p_full, x_in):
        def _local(p_a, p_f, x_l):
            def _lfn(p_s):
                m = spx.bind(gdef, p_s)
                return jnp.mean(m(x_l).astype(jnp.float32))

            l_val, g_sh = value_and_grad_zero2_streaming(
                _lfn,
                p_a,
                p_f,
                plan,
                divisor=plan.sync_size,
                has_aux=False,
                pipeline_depth=2,
                barrier_min_bytes=0,
            )
            return jax.lax.pmean(l_val, axis_name=plan.sync_axes), g_sh

        return jax.shard_map(
            _local,
            mesh=mesh,
            in_specs=(plan.param_pspecs, plan.full_param_pspecs, PartitionSpec("fsdp", None)),
            out_specs=(PartitionSpec(), plan.param_pspecs),
            check_vma=False,
        )(p_anc, p_full, x_in)

    hlo_d2 = (
        jax.jit(_step_d2, in_shardings=(p_sh, p_full_sh, x_sh), out_shardings=(rep, p_sh))
        .lower(p_av, p_full_av, x_av)
        .as_text("hlo")
    )
    rs_d2 = re.findall(r"^\s*([A-Za-z0-9_.\-]+)\s*=\s*[^\n]*\breduce-scatter\(", hlo_d2, flags=re.MULTILINE)
    assert len(rs_d2) == 8  # 4 layers * 2 zero-copy leaves (no concat!)
    assert len(re.findall(r"\ball-gather(?:-start)?\(", hlo_d2)) == 0
    smap2 = next(comp for comp in hlo_d2.split("\n\n") if rs_d2[0] in comp)
    defs2: dict[str, str] = {}
    remat_bwd2: list[str] = []
    for ln in smap2.splitlines():
        m = re.match(r"\s*(?:ROOT\s+)?([A-Za-z0-9_.\-]+)\s*=\s*(.+)", ln)
        if not m:
            continue
        defs2[m.group(1)] = m.group(2)
        if m.group(1).startswith("remat2.") and "opt-barrier(" in m.group(2):
            remat_bwd2.append(m.group(1))
    assert "concatenate" not in defs2[rs_d2[0]]

    def _anc2(node: str) -> set[str]:
        vis: set[str] = set()
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur in vis:
                continue
            vis.add(cur)
            for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_.]*\b", defs2.get(cur, "")):
                if tok in defs2 and tok != cur and tok not in vis:
                    stack.append(tok)
        return vis

    rs_l3 = next(r for r in rs_d2 if remat_bwd2[0] in _anc2(r) and remat_bwd2[1] not in _anc2(r))
    assert "concatenate" not in defs2[rs_l3]
    assert rs_l3 not in _anc2(remat_bwd2[1])
    assert rs_l3 not in _anc2(remat_bwd2[2])
    assert rs_l3 in _anc2(remat_bwd2[3])


@pytest.mark.cpu_ok
def test_hybrid_models_wire_layer_idx_and_linear_idx_for_partial_moe_and_wy_remat():
    """Verify hybrid decoders pass ``layer_idx`` and ``linear_idx`` into ``resolve_hybrid_remat_layer_cls``."""
    from easydel.modules.kimi_linear import KimiLinearConfig, KimiLinearForCausalLM
    from easydel.modules.qwen3_5_moe import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig
    from easydel.modules.qwen4_exp import Qwen4ExpForCausalLM, Qwen4ExpTextConfig
    from easydel.modules.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

    # 1. Partial MoE (save_attn_ssm_half_moe_fwd): must NOT collapse to 100% saved.
    q35_half = Qwen3_5MoeForCausalLM.lazy_init(
        config=Qwen3_5MoeTextConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            full_attention_interval=4,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            num_experts=8,
            num_experts_per_tok=2,
            gradient_checkpointing="save_attn_ssm_half_moe_fwd",
        ),
        dtype=jnp.bfloat16,
        param_dtype=jnp.bfloat16,
        rngs=spx.Rngs(0),
    )
    assert sum("moe_up_fwd" in type(layer).__name__ for layer in q35_half.model.layers) == 4

    kimi_half = KimiLinearForCausalLM.lazy_init(
        config=KimiLinearConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=9,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=32,
            kv_lora_rank=32,
            qk_nope_head_dim=32,
            qk_rope_head_dim=16,
            v_head_dim=32,
            mla_use_nope=True,
            num_experts=8,
            num_experts_per_token=2,
            num_shared_experts=1,
            moe_intermediate_size=64,
            first_k_dense_replace=1,
            moe_layer_freq=1,
            linear_attn_config={"num_heads": 4, "head_dim": 32, "short_conv_kernel_size": 4, "full_attn_layers": [4, 8]},
            gradient_checkpointing="save_attn_ssm_half_moe_fwd",
        ),
        dtype=jnp.bfloat16,
        param_dtype=jnp.bfloat16,
        rngs=spx.Rngs(0),
    )
    # Layers 1..8 are 8 MoE layers -> even layer_idx in {2, 4, 6, 8} = 4 saved (not 8).
    assert sum("moe_up_fwd" in type(layer).__name__ for layer in kimi_half.model.layers) == 4

    q4m_half = Qwen4MoeForCausalLM.lazy_init(
        config=Qwen4MoeTextConfig(
            vocab_size=256,
            hidden_size=128,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=256,
            full_attention_interval=4,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=64,
            indexer_budget=64,
            indexer_compress_ratio=4,
            hc_count=4,
            hc_lowrank=64,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            num_experts=8,
            num_experts_per_tok=2,
            bos_token_id=1,
            eos_token_id=2,
            gradient_checkpointing="save_attn_ssm_half_moe_fwd",
        ),
        dtype=jnp.bfloat16,
        param_dtype=jnp.bfloat16,
        rngs=spx.Rngs(0),
    )
    assert sum("moe_up_fwd" in type(layer).__name__ for layer in q4m_half.model.layers) == 4

    q4e_half = Qwen4ExpForCausalLM.lazy_init(
        config=Qwen4ExpTextConfig(
            vocab_size=256,
            hidden_size=128,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=256,
            full_attention_interval=4,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=64,
            indexer_budget=64,
            indexer_compress_ratio=4,
            hc_count=4,
            hc_lowrank=64,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            num_experts=8,
            num_experts_per_tok=2,
            bos_token_id=1,
            eos_token_id=2,
            gradient_checkpointing="save_attn_ssm_half_moe_fwd",
        ),
        dtype=jnp.bfloat16,
        param_dtype=jnp.bfloat16,
        rngs=spx.Rngs(0),
    )
    assert sum("moe_up_fwd" in type(layer).__name__ for layer in q4e_half.model.layers) == 4

    # 2. Pure WY policy (save_attn_ssm_moe_half_wy_fwd): 8/8 MoE + exact 3/6 linear-attention WY layers.
    q35_wy = Qwen3_5MoeForCausalLM.lazy_init(
        config=Qwen3_5MoeTextConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            full_attention_interval=4,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            num_experts=8,
            num_experts_per_tok=2,
            gradient_checkpointing="save_attn_ssm_moe_half_wy_fwd",
        ),
        dtype=jnp.bfloat16,
        param_dtype=jnp.bfloat16,
        rngs=spx.Rngs(0),
    )
    assert sum("moe_up_fwd" in type(layer).__name__ for layer in q35_wy.model.layers) == 8
    assert sum("ssm_wy_moe_up_fwd" in type(layer).__name__ for layer in q35_wy.model.layers) == 3

    # 3. Half-MoE + half/full WY policies on KimiLinear (1 dense + 8 MoE; 7 KDA + 2 MLA full).
    kimi_half_moe_half_wy = KimiLinearForCausalLM.lazy_init(
        config=KimiLinearConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=9,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=32,
            kv_lora_rank=32,
            qk_nope_head_dim=32,
            qk_rope_head_dim=16,
            v_head_dim=32,
            mla_use_nope=True,
            num_experts=8,
            num_experts_per_token=2,
            num_shared_experts=1,
            moe_intermediate_size=64,
            first_k_dense_replace=1,
            moe_layer_freq=1,
            linear_attn_config={"num_heads": 4, "head_dim": 32, "short_conv_kernel_size": 4, "full_attn_layers": [4, 8]},
            gradient_checkpointing="save_attn_ssm_half_moe_half_wy_fwd",
        ),
        dtype=jnp.bfloat16,
        param_dtype=jnp.bfloat16,
        rngs=spx.Rngs(0),
    )
    # 4/8 MoE layers saved (even layer_idx in {2,4,6,8}); 4/7 KDA layers saved with WY (even linear_idx in {0,2,4,6}).
    assert sum("moe_up_fwd" in type(layer).__name__ for layer in kimi_half_moe_half_wy.model.layers) == 4
    assert sum("ssm_wy_" in type(layer).__name__ for layer in kimi_half_moe_half_wy.model.layers) == 4

    kimi_half_moe_full_wy = KimiLinearForCausalLM.lazy_init(
        config=KimiLinearConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=9,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=32,
            kv_lora_rank=32,
            qk_nope_head_dim=32,
            qk_rope_head_dim=16,
            v_head_dim=32,
            mla_use_nope=True,
            num_experts=8,
            num_experts_per_token=2,
            num_shared_experts=1,
            moe_intermediate_size=64,
            first_k_dense_replace=1,
            moe_layer_freq=1,
            linear_attn_config={"num_heads": 4, "head_dim": 32, "short_conv_kernel_size": 4, "full_attn_layers": [4, 8]},
            gradient_checkpointing="save_attn_ssm_half_moe_wy_fwd",
        ),
        dtype=jnp.bfloat16,
        param_dtype=jnp.bfloat16,
        rngs=spx.Rngs(0),
    )
    # 4/8 MoE layers saved + all 7/7 KDA layers saved with WY.
    assert sum("moe_up_fwd" in type(layer).__name__ for layer in kimi_half_moe_full_wy.model.layers) == 4
    assert sum("ssm_wy_" in type(layer).__name__ for layer in kimi_half_moe_full_wy.model.layers) == 7

    # Verify _save_ssm_wy_fwd_policy saves pure WY names without bundling ssm_input_proj/conv/norm.
    name_prim = Primitive("name")
    assert _save_ssm_wy_fwd_policy(name_prim, name="gdr_fwd_wy")
    assert _save_ssm_wy_fwd_policy(name_prim, name="kda_fwd_wy")
    assert _save_ssm_wy_fwd_policy(name_prim, name="gdr_fwd_out")
    assert not _save_ssm_wy_fwd_policy(name_prim, name="ssm_input_proj")
    assert not _save_ssm_wy_fwd_policy(name_prim, name="ssm_conv_out")
    assert not _save_ssm_wy_fwd_policy(name_prim, name="ssm_norm_out")


@pytest.mark.cpu_ok
def test_wave11_graph_fusions_symbolic_jaxpr_contracts(monkeypatch):
    """Pure-host symbolic jaxpr verification of Wave-11 MLA, partial-RoPE, shared-expert, KDA, and router fusions."""
    from easydel.layers.linears import (
        ColumnParallelLinear,
        can_fuse_parallel_linears,
        fused_parallel_projections_and_split,
    )
    from easydel.layers.moe._moe_module import (
        _default_passthrough_weights,
        _default_topk_normalize_weights,
        _resolve_gpu_fused_softmax_topk,
        _try_eval_fused_gated_shared_expert,
    )
    from easydel.layers.moe._routing import normalize_selected_weights
    from easydel.layers.rotary._modules import MultiModalRotaryEmbedding
    from easydel.layers.rotary._utils import apply_rope_split_half
    from easydel.modules.kimi_linear import KimiLinearConfig, KimiLinearForCausalLM
    from easydel.modules.qwen4_exp import Qwen4ExpForCausalLM, Qwen4ExpTextConfig
    from easydel.modules.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

    # 1. Partial RoPE must NOT upcast the untouched pass-through tail to float32.
    mrope = MultiModalRotaryEmbedding(
        head_size=256,
        rotary_dim=64,
        max_position_embeddings=256,
        base=10000,
        is_neox_style=True,
        dtype=jnp.bfloat16,
        mrope_section=(11, 11, 10),
    )
    pos_sds = jax.ShapeDtypeStruct((2, 32), jnp.int32)
    q_sds = jax.ShapeDtypeStruct((2, 32, 4, 256), jnp.bfloat16)
    k_sds = jax.ShapeDtypeStruct((2, 32, 2, 256), jnp.bfloat16)
    mrope_jaxpr = jax.make_jaxpr(lambda p, q, k: mrope(p, q, k))(pos_sds, q_sds, k_sds)
    f32_full_converts = [
        e
        for e in mrope_jaxpr.jaxpr.eqns
        if e.primitive.name == "convert_element_type"
        and e.params.get("new_dtype") == jnp.float32
        and e.outvars[0].aval.shape[-1] > 64
    ]
    assert not f32_full_converts, f"Unexpected full-width f32 cast in mRoPE: {f32_full_converts}"
    f32_concats = [
        e
        for e in mrope_jaxpr.jaxpr.eqns
        if e.primitive.name == "concatenate"
        and e.outvars[0].aval.shape[-1] == 256
        and e.outvars[0].aval.dtype == jnp.float32
    ]
    assert not f32_concats, f"Unexpected f32 full-width concatenate in mRoPE: {f32_concats}"

    cos_sds = jax.ShapeDtypeStruct((2, 32, 64), jnp.bfloat16)
    split_rope_jaxpr = jax.make_jaxpr(lambda x, c, s: apply_rope_split_half(x, c, s))(q_sds, cos_sds, cos_sds)
    assert not [
        e
        for e in split_rope_jaxpr.jaxpr.eqns
        if e.primitive.name == "concatenate"
        and e.outvars[0].aval.shape[-1] == 256
        and e.outvars[0].aval.dtype == jnp.float32
    ]

    # 2. KimiLinear MLA (mla_use_nope=True, frequencies=None): zero scatter & zero transpose in forward_mla!
    kimi_cfg = KimiLinearConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        kv_lora_rank=32,
        qk_nope_head_dim=32,
        qk_rope_head_dim=16,
        v_head_dim=32,
        mla_use_nope=True,
        num_experts=8,
        num_experts_per_token=2,
        num_shared_experts=1,
        moe_intermediate_size=64,
        first_k_dense_replace=1,
        moe_layer_freq=1,
        linear_attn_config={"num_heads": 4, "head_dim": 32, "short_conv_kernel_size": 4, "full_attn_layers": [2]},
    )
    kimi_mod = KimiLinearForCausalLM.lazy_init(
        config=kimi_cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0)
    )
    mla_attn = kimi_mod.model.layers[1].self_attn
    from easydel.operations import AttentionOutput

    def _stub_attn_forward(*, query_states, key_states, value_states, cache_view=None, **kwargs):
        del kwargs
        # Consume Q, K, V symmetrically without transposing so only forward_mla's own ops appear in jaxpr.
        return AttentionOutput(
            attention_outputs=value_states
            + query_states[..., : value_states.shape[-1]] * key_states[..., : value_states.shape[-1]],
            attention_weights=None,
            cache_view=cache_view,
        )

    monkeypatch.setattr(mla_attn.attention_performer, "forward", _stub_attn_forward)
    mla_gdef, mla_state = spx.export(mla_attn)
    x_mla_sds = jax.ShapeDtypeStruct((2, 256, 128), jnp.bfloat16)
    pos_mla_sds = jax.ShapeDtypeStruct((2, 256), jnp.int32)
    mla_jaxpr = jax.make_jaxpr(
        lambda st, x, p: jax.value_and_grad(
            lambda x_: jnp.mean(
                spx.bind(mla_gdef, st)
                .forward_mla(
                    hidden_states=x_,
                    mask_info=None,
                    position_ids=p,
                    mode="train",
                    cache_view=None,
                    cache_metadata=None,
                    output_attentions=False,
                    frequencies=None,
                )
                .attention_output.astype(jnp.float32)
            )
        )(x)
    )(mla_state, x_mla_sds, pos_mla_sds)
    mla_prims = _collect_primitives(mla_jaxpr)
    assert not any(name == "scatter" for name, _ in mla_prims), "forward_mla must not emit zeros().at[].set() scatters"
    assert not any(name == "transpose" and params.get("permutation") == (0, 2, 1, 3) for name, params in mla_prims), (
        "forward_mla with frequencies=None must not transpose [B, S, H, D] <-> [B, H, S, D]"
    )

    # 3. fused_parallel_projections_and_split group_counts=(3, 1) emits 1 fwd dot_general and concat-free group-0 bwd.
    lins = jax.eval_shape(
        lambda: spx.nn.ModuleList(
            [
                ColumnParallelLinear(
                    64, d, use_bias=False, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0)
                )
                for d in (32, 32, 32, 8)
            ]
        )
    )
    lins_gdef, lins_state = spx.export(lins)
    x_f_sds = jax.ShapeDtypeStruct((2, 256, 64), jnp.bfloat16)

    def _run_grp_fwd(st, x):
        ms = tuple(spx.bind(lins_gdef, st))
        assert can_fuse_parallel_linears(ms, x)
        return fused_parallel_projections_and_split(ms, x, group_counts=(3, 1))

    grp_fwd_jaxpr = jax.make_jaxpr(_run_grp_fwd)(lins_state, x_f_sds)
    assert len(grp_fwd_jaxpr.out_avals) == 2
    assert grp_fwd_jaxpr.out_avals[0].shape == (2, 256, 96)
    assert grp_fwd_jaxpr.out_avals[1].shape == (2, 256, 8)
    assert sum(1 for name, _ in _collect_primitives(grp_fwd_jaxpr) if name == "dot_general") == 1
    grp_bwd_jaxpr = jax.make_jaxpr(
        lambda st, x: jax.grad(
            lambda x_: sum(
                jnp.mean(part.astype(jnp.float32))
                for part in fused_parallel_projections_and_split(tuple(spx.bind(lins_gdef, st)), x_, group_counts=(3, 1))
            )
        )(x)
    )(lins_state, x_f_sds)
    # 1 fwd dot_general + 2 bwd dot_generals for group 0 (96>64) + 2 bwd dot_generals for group 1 (8) = 5 total.
    assert sum(1 for name, _ in _collect_primitives(grp_bwd_jaxpr) if name == "dot_general") == 5
    # No activation-sized concatenate (leading dims (2, 256)) in forward or backward.
    assert not any(
        e.primitive.name == "concatenate" and e.outvars[0].aval.shape[:2] == (2, 256) for e in grp_bwd_jaxpr.jaxpr.eqns
    )

    # 4. Gated shared expert fusion on Qwen4-MoE (GatedMLP) & Qwen4-Exp (Qwen4ExpMLP) under mocked GPU backend.
    q4m_cfg = Qwen4MoeTextConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        full_attention_interval=2,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=64,
        indexer_compress_ratio=4,
        hc_count=4,
        hc_lowrank=64,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts=8,
        num_experts_per_tok=2,
        bos_token_id=1,
        eos_token_id=2,
    )
    q4e_cfg = Qwen4ExpTextConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        full_attention_interval=2,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=64,
        indexer_compress_ratio=4,
        hc_count=4,
        hc_lowrank=64,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts=8,
        num_experts_per_tok=2,
        bos_token_id=1,
        eos_token_id=2,
    )
    q4m = Qwen4MoeForCausalLM.lazy_init(config=q4m_cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))
    q4e = Qwen4ExpForCausalLM.lazy_init(config=q4e_cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")

    x_sh_sds = jax.ShapeDtypeStruct((2, 256, 128), jnp.bfloat16)
    q4m_moe = q4m.model.layers[0].mlp
    q4m_gdef, q4m_state = spx.export(q4m_moe)

    def _run_q4m_shared(st, x):
        m = spx.bind(q4m_gdef, st)
        return _try_eval_fused_gated_shared_expert(
            m.shared_expert, m.shared_expert_gate, x, config=q4m_cfg, fp32_combine=True
        )

    q4m_sh_jaxpr = jax.make_jaxpr(_run_q4m_shared)(q4m_state, x_sh_sds)
    # 1 fused up+gate dot_general + 1 down_proj dot_general = 2 (instead of 3).
    assert sum(1 for name, _ in _collect_primitives(q4m_sh_jaxpr) if name == "dot_general") == 2

    q4e_moe = q4e.model.layers[0].mlp
    q4e_gdef, q4e_state = spx.export(q4e_moe)

    def _run_q4e_shared(st, x):
        m = spx.bind(q4e_gdef, st)
        return _try_eval_fused_gated_shared_expert(
            m.shared_expert, m.shared_expert_gate, x, config=q4e_cfg, fp32_combine=True
        )

    q4e_sh_jaxpr = jax.make_jaxpr(_run_q4e_shared)(q4e_state, x_sh_sds)
    # 1 fused (gate_proj + up_proj + shared_expert_gate) dot_general + 1 down_proj dot_general = 2 (instead of 4!).
    assert sum(1 for name, _ in _collect_primitives(q4e_sh_jaxpr) if name == "dot_general") == 2

    # 5. GPU TileLang softmax top-k dispatch predicate covers TOP_K / TOP_K_NDIV / normalize_selected_weights
    #    and declines custom refine hooks or unsupported expert counts.
    import importlib

    mgt_mod = importlib.import_module("ejkernel.modules.operations.moe_group_topk_select")
    monkeypatch.setattr(mgt_mod, "moe_group_topk_select_tilelang_available", lambda: True)
    logits_sds = jax.ShapeDtypeStruct((2, 256, 512), jnp.bfloat16)
    hook_norm = _resolve_gpu_fused_softmax_topk(
        logits_sds,
        n_routed_experts=512,
        num_experts_per_tok=10,
        hooks=None,
        select_hook=None,
        refine_weights_hook=normalize_selected_weights,
    )
    assert hook_norm is not None and hook_norm.keywords["norm_topk_prob"] is True
    assert hook_norm.keywords["score_fn"] == "softmax"

    hook_topk = _resolve_gpu_fused_softmax_topk(
        logits_sds,
        n_routed_experts=256,
        num_experts_per_tok=8,
        hooks=None,
        select_hook=None,
        refine_weights_hook=_default_topk_normalize_weights,
    )
    assert hook_topk is not None and hook_topk.keywords["norm_topk_prob"] is True

    hook_ndiv = _resolve_gpu_fused_softmax_topk(
        logits_sds,
        n_routed_experts=256,
        num_experts_per_tok=8,
        hooks=None,
        select_hook=None,
        refine_weights_hook=_default_passthrough_weights,
    )
    assert hook_ndiv is not None and hook_ndiv.keywords["norm_topk_prob"] is False

    # Custom hook must be rejected so custom routers stay untouched.
    assert (
        _resolve_gpu_fused_softmax_topk(
            logits_sds,
            n_routed_experts=256,
            num_experts_per_tok=8,
            hooks=None,
            select_hook=None,
            refine_weights_hook=lambda w: w * 2.0,
        )
        is None
    )
    # Experts > 512 must be rejected cleanly.
    assert (
        _resolve_gpu_fused_softmax_topk(
            jax.ShapeDtypeStruct((2, 256, 1024), jnp.bfloat16),
            n_routed_experts=1024,
            num_experts_per_tok=8,
            hooks=None,
            select_hook=None,
            refine_weights_hook=normalize_selected_weights,
        )
        is None
    )

    # 6. KDA fused 3-in-1 QKV GPU conv1d eligibility check.
    kda_layer = kimi_mod.model.layers[0].self_attn
    assert kda_layer._can_fuse_qkv_gpu_conv1d(x_mla_sds, 256) is True
