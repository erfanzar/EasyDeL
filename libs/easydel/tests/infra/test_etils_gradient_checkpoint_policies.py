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

from types import SimpleNamespace

import jax
import pytest
from easydel.infra.etils import GRADIENT_CHECKPOINT_TARGETS, EasyDeLGradientCheckPointers
from easydel.infra.utils import get_gradient_checkpoint_policy


@pytest.mark.cpu_ok
def test_fractional_ssm_retention_follows_linear_layer_ordinals():
    from easydel.infra.utils import _select_by_fraction, parse_selective_remat_spec

    cfg = parse_selective_remat_spec("selective:attn,ssm=0.375,moe=0")
    assert cfg.save_attn and cfg.save_ssm == 0.375 and not cfg.moe_fraction
    assert sum(_select_by_fraction(i, cfg.save_ssm, 36) for i in range(36)) == 14
    assert parse_selective_remat_spec("selective:ssm").save_ssm
    for invalid in ("-0.1", "nan", "1.1"):
        with pytest.raises(ValueError):
            parse_selective_remat_spec(f"selective:ssm={invalid}")


@pytest.mark.cpu_ok
def test_selective_gated_residual_retains_only_compact_read_and_injection_projections():
    name = SimpleNamespace(name="name")
    policy = get_gradient_checkpoint_policy("selective:gated_down")
    assert "gated_residual_down" in GRADIENT_CHECKPOINT_TARGETS
    assert policy(name, name="gated_residual_down")
    assert not get_gradient_checkpoint_policy("selective:mhc,ssm,attn,moe")(name, name="gated_residual_down")
    for tag in ("norm_fwd", "residual", "mhc_logits", "moe_up_fwd", "attn_fwd_out"):
        assert not policy(name, name=tag)


@pytest.mark.cpu_ok
def test_selective_routing_saves_selector_and_permutation_but_not_expert_activations():
    policy = get_gradient_checkpoint_policy("selective:route")
    tilelang = SimpleNamespace(name="ejkernel_tilelang_kernel_call")
    plain = get_gradient_checkpoint_policy("selective:attn,ssm,moe")
    for symbol in ("moe_group_topk_select_fwd_vec", "moe_route_sort_block_scan", "moe_route_sort_block_scatter"):
        kernel = SimpleNamespace(attrs={"global_symbol": symbol})
        assert policy(tilelang, prim_func=kernel)
        assert not plain(tilelang, prim_func=kernel)
    for symbol in ("moe_group_topk_select_bwd_vec", "moe_route_sort_block_hist", "chunk_wy_prep_sm100"):
        assert not policy(tilelang, prim_func=SimpleNamespace(attrs={"global_symbol": symbol}))
    for name in ("moe_up_fwd", "moe_dispatch", "moe_router_logits", "moe_shared_up"):
        assert not policy(SimpleNamespace(name="name"), name=name)


@pytest.mark.cpu_ok
def test_selective_remat_matches_ffi_forward_calls_and_routing_metadata():
    attn = get_gradient_checkpoint_policy("selective:attn")
    wy = get_gradient_checkpoint_policy("selective:wy")
    cute = SimpleNamespace(name="ejkernel_cute_kernel_call")
    tilelang = SimpleNamespace(name="ejkernel_tilelang_kernel_call")
    chunk = SimpleNamespace(attrs={"global_symbol": "chunk_wy_prep_sm100"})
    assert wy(tilelang, prim_func=chunk)
    assert not attn(tilelang, prim_func=chunk)
    assert attn(cute, fn=SimpleNamespace(__name__="flash_attn_fwd"))
    assert not attn(cute, fn=SimpleNamespace(__name__="flash_attn_bwd"))
    assert attn(SimpleNamespace(name="name"), name="moe_route_meta")
    assert not attn(SimpleNamespace(name="name"), name="moe_up_fwd")


@pytest.mark.parametrize(
    ("policy_name", "excluded_prefixes"),
    [
        (EasyDeLGradientCheckPointers.MLP_NOTSAVEABLE, ("mlp_",)),
        (EasyDeLGradientCheckPointers.ATTN_NOTSAVEABLE, ("attn_",)),
        (EasyDeLGradientCheckPointers.MLP_ATTN_NOTSAVEABLE, ("mlp_", "attn_")),
        (EasyDeLGradientCheckPointers.LMHEAD_NOTSAVEABLE, ("lm_head_",)),
        (EasyDeLGradientCheckPointers.ATTN_LMHEAD_NOTSAVEABLE, ("attn_", "lm_head_")),
        (EasyDeLGradientCheckPointers.MLP_LMHEAD_NOTSAVEABLE, ("mlp_", "lm_head_")),
    ],
)
def test_notsaveable_policies_exclude_expected_target_families(monkeypatch, policy_name, excluded_prefixes):
    captured = {}
    sentinel = object()

    def fake_save_only_these_names(*names):
        captured["names"] = names
        return sentinel

    monkeypatch.setattr(jax.checkpoint_policies, "save_only_these_names", fake_save_only_these_names)

    policy = get_gradient_checkpoint_policy(policy_name)

    assert policy is sentinel
    assert set(captured["names"]) == {
        name for name in GRADIENT_CHECKPOINT_TARGETS if not name.startswith(excluded_prefixes)
    }
    assert any(name.startswith(prefix) for prefix in excluded_prefixes for name in GRADIENT_CHECKPOINT_TARGETS)
    assert not any(name.startswith(excluded_prefixes) for name in captured["names"])
