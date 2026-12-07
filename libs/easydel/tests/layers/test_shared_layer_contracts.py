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

"""Array-free contract, validation, and export tests for consolidated shared layer primitives."""

from __future__ import annotations

import ast
import functools
import importlib.util
import inspect
from types import SimpleNamespace

import easydel.layers as layers
import pytest
from easydel.layers.embeddings import create_sinusoidal_positions, sinusoidal_embedding_init
from easydel.layers.indexer import _indexer, _primitives, _token
from easydel.layers.linear_attention import Mamba1Mixer, Mamba2Mixer, compute_mamba2_mup_vector
from easydel.layers.linears import tp_sharded_column_linear, tp_sharded_column_matmul
from easydel.layers.mlp import moe_gated_expert_forward, softcapped_swiglu
from easydel.layers.moe import (
    GatedMoEExperts,
    UngatedMoEExperts,
    make_group_topk_select_hook,
    make_sigmoid_bias_select_hook,
    moe_group_topk_select,
    normalize_selected_weights,
)
from easydel.layers.residual import BlockAttentionResidual
from easydel.layers.rotary import (
    AxialVisionRotaryEmbedding,
    apply_basic_rope,
    build_alibi_bias,
    compute_alibi_slopes,
    rope_scaling_from_rope_parameters,
)
from easydel.layers.rotary import _scaling as rotary_scaling

pytestmark = pytest.mark.cpu_ok


def test_dead_linears_utils_removed_and_new_public_exports_exposed():
    assert importlib.util.find_spec("easydel.layers.linears._utils") is None

    expected_exports = (
        "AxialVisionRotaryEmbedding",
        "Mamba1Mixer",
        "Mamba2Mixer",
        "UngatedMoEExperts",
        "build_alibi_bias",
        "compute_alibi_slopes",
        "compute_mamba2_mup_vector",
        "create_sinusoidal_positions",
        "make_group_topk_select_hook",
        "make_sigmoid_bias_select_hook",
        "normalize_selected_weights",
        "sinusoidal_embedding_init",
        "tp_sharded_column_linear",
        "tp_sharded_column_matmul",
    )
    dir_names = set(dir(layers))
    for name in expected_exports:
        assert name in layers.__all__
        assert name in dir_names
        assert getattr(layers, name) is not None

    assert layers.Mamba1Mixer is Mamba1Mixer
    assert layers.Mamba2Mixer is Mamba2Mixer
    assert layers.compute_mamba2_mup_vector is compute_mamba2_mup_vector
    assert layers.UngatedMoEExperts is UngatedMoEExperts
    assert layers.AxialVisionRotaryEmbedding is AxialVisionRotaryEmbedding
    assert layers.build_alibi_bias is build_alibi_bias
    assert layers.compute_alibi_slopes is compute_alibi_slopes
    assert layers.create_sinusoidal_positions is create_sinusoidal_positions
    assert layers.sinusoidal_embedding_init is sinusoidal_embedding_init
    assert layers.tp_sharded_column_linear is tp_sharded_column_linear
    assert layers.tp_sharded_column_matmul is tp_sharded_column_matmul
    assert layers.normalize_selected_weights is normalize_selected_weights


def test_indexer_resolve_cache_starts_shared_across_indexer_and_token():
    assert _indexer._resolve_cache_starts is _primitives.resolve_cache_starts
    assert _token._resolve_cache_starts is _primitives.resolve_cache_starts
    assert _primitives.resolve_cache_starts(SimpleNamespace(starts=None), SimpleNamespace(starts=None)) is None
    assert _primitives.resolve_cache_starts(None, None) is None


def test_rope_scaling_unification_preserves_modern_and_legacy_contracts():
    assert rope_scaling_from_rope_parameters({"type": "linear", "factor": 2.0}, None) == {
        "rope_type": "linear",
        "factor": 2.0,
    }
    assert rotary_scaling.rope_scaling_from_rope_parameters({"type": "linear", "factor": 2.0}, None) == {
        "rope_type": "default",
        "factor": 2.0,
    }
    explicit = {"rope_type": "yarn", "factor": 4.0}
    assert rotary_scaling.rope_scaling_from_rope_parameters(None, explicit) is explicit
    copied = rope_scaling_from_rope_parameters(None, explicit)
    assert copied == explicit and copied is not explicit


def test_mlp_moe_residual_and_rope_signatures_and_validation():
    rope_params = inspect.signature(apply_basic_rope).parameters
    assert "key" in rope_params

    moe_fwd_params = inspect.signature(moe_gated_expert_forward).parameters
    assert moe_fwd_params["activations_in_float32"].default is False
    assert moe_fwd_params["combine_fn"].default is None

    gated_init_params = inspect.signature(GatedMoEExperts.__init__).parameters
    assert gated_init_params["activations_in_float32"].default is False
    assert gated_init_params["combine_fn"].default is None

    ungated_init_params = inspect.signature(UngatedMoEExperts.__init__).parameters
    for required_kw in (
        "activations_in_float32",
        "transpose_reform_weights",
        "use_post_expert_norm",
        "apply_post_expert_norm",
        "hidden_act",
    ):
        assert required_kw in ungated_init_params

    with pytest.raises(ValueError, match="at most one"):
        softcapped_swiglu(None, None, gate_cap=1.0, up_cap=2.0, linear_beta=2.0)

    res_fwd_params = inspect.signature(BlockAttentionResidual.forward).parameters
    assert list(res_fwd_params)[1:] == ["block_states", "partial_block_states"]
    assert res_fwd_params["partial_block_states"].default is None
    with pytest.raises(ValueError, match="query_param_name"):
        BlockAttentionResidual(16, query_param_name="bad", rngs=None)  # type: ignore[arg-type]


def test_select_hook_factories_return_expected_callables():
    hook = make_group_topk_select_hook(
        n_routed_experts=64,
        score_fn="softmax",
        n_group=8,
        topk_group=4,
        group_score="max",
        routed_scaling_factor=2.5,
    )
    assert isinstance(hook, functools.partial)
    assert hook.func is moe_group_topk_select
    assert hook.keywords["score_fn"] == "softmax"
    assert hook.keywords["group_score"] == "max"
    assert hook.keywords["n_routed_experts"] == 64
    assert hook.keywords["routed_scaling_factor"] == 2.5

    sig_hook = make_sigmoid_bias_select_hook(n_routed_experts=128, n_group=4, topk_group=2)
    assert isinstance(sig_hook, functools.partial)
    assert sig_hook.keywords["score_fn"] == "sigmoid"
    assert sig_hook.keywords["group_score"] == "topk_sum"

    rounded_hook = make_sigmoid_bias_select_hook(n_routed_experts=16, round_weights_dtype="bfloat16")  # type: ignore[arg-type]
    assert callable(rounded_hook) and not isinstance(rounded_hook, functools.partial)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dim": 8, "num_axes": 1},
        {"dim": 8, "num_axes": 4},
        {"dim": 8, "theta": 0.0},
        {"dim": 8, "axis_freq_layout": "unknown"},
        {"dim": 8, "cls_token": "middle"},
        {"dim": 8, "spatial_merge_size": 0},
        {"dim": 8, "axis_order": ("h",)},
        {"dim": 2, "num_axes": 2},
        {"dim": 6, "num_axes": 2, "axis_freq_layout": "even_odd"},
    ],
)
def test_axial_vision_rotary_rejects_invalid_static_config(kwargs):
    with pytest.raises(ValueError):
        AxialVisionRotaryEmbedding(**kwargs)


def test_alibi_and_sinusoidal_validation_without_array_compute():
    with pytest.raises(ValueError, match="num_heads"):
        compute_alibi_slopes(0)
    with pytest.raises(ValueError, match="Unknown ALiBi style"):
        compute_alibi_slopes(8, style="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sequence_length"):
        build_alibi_bias(8, style="mpt", sequence_length=None)
    with pytest.raises(ValueError, match="attention_mask"):
        build_alibi_bias(8, style="bloom")

    with pytest.raises(ValueError, match="non-negative"):
        create_sinusoidal_positions(-1, 8)
    with pytest.raises(ValueError, match="positive even"):
        create_sinusoidal_positions(8, 7)
    with pytest.raises(ValueError, match="positive even"):
        create_sinusoidal_positions(8, 0)
    with pytest.raises(ValueError, match="max_timescale"):
        create_sinusoidal_positions(8, 8, max_timescale=0.0)


def test_mamba_mixers_cache_ragged_conv_op_in_init_and_never_in_forward():
    assert Mamba1Mixer.esurge_recurrent_slot_contract == "slots"
    assert Mamba2Mixer.esurge_recurrent_slot_contract == "slots"

    with pytest.raises(ValueError, match="5 entries"):
        compute_mamba2_mup_vector(
            intermediate_size=16,
            n_groups=1,
            ssm_state_size=4,
            num_heads=2,
            ssm_multipliers=(1.0, 1.0, 1.0),
        )

    for mixer_cls in (Mamba1Mixer, Mamba2Mixer):
        init_tree = ast.parse(inspect.getsource(mixer_cls.__init__).lstrip())
        fwd_tree = ast.parse(inspect.getsource(mixer_cls.forward).lstrip())

        def _registry_create_calls(tree: ast.AST) -> list[ast.Call]:
            found = []
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "create"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "OperationRegistry"
                ):
                    found.append(node)
            return found

        assert _registry_create_calls(fwd_tree) == [], (
            f"{mixer_cls.__name__}.forward must not call OperationRegistry.create"
        )
        init_calls = _registry_create_calls(init_tree)
        ragged_calls = [
            call
            for call in init_calls
            if call.args and isinstance(call.args[0], ast.Constant) and call.args[0].value == "ragged_causal_conv1d"
        ]
        assert len(ragged_calls) == 1
        req_cache_kw = [kw for kw in ragged_calls[0].keywords if kw.arg == "requires_cache"]
        assert len(req_cache_kw) == 1
        assert isinstance(req_cache_kw[0].value, ast.Constant) and req_cache_kw[0].value.value is False
