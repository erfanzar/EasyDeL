# Copyright 2026 The EasyDeL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Symbolic CPU-safe contract tests for inter-layer deferred ``GatedResidual`` fusion.

Verifies without executing CPU array compute (via ``ShapeDtypeStruct`` and
``jax.make_jaxpr``) that:

1. :func:`can_defer_gated_inject` gates correctly on backend, PLE boundaries,
   ``output_hidden_states``, MPMD stage boundaries, small decode batches, and
   ``hc_count`` limits.
2. ``Qwen4MoeTextModel`` and ``Qwen4ExpTextModel`` double fused
   ``gated_residual_inject_rms_norm`` sites (``N -> 2*N``), drop standalone
   ``gated_residual_inject`` to ``0``, reduce standalone ``GatedResidual.forward``
   calls to ``1`` (layer 0 only), and preserve ``last_stream_state`` via
   ``hyper_connection_mixer.inject_and_forward(..., return_updated=True)``.
3. PLE boundaries (``ple_layer_ids``) and ``output_hidden_states=True`` fall
   back cleanly without dropping materialized stream states.
"""

from __future__ import annotations

from unittest import mock

import jax
import jax.numpy as jnp
import pytest
import spectrax as spx
from easydel.layers.residual import _gated as gated_mod
from easydel.layers.residual import can_defer_gated_inject
from easydel.modules.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextModel
from easydel.modules.qwen4_exp.qwen4_exp_configuration import Qwen4ExpTextConfig
from easydel.modules.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel
from easydel.modules.qwen4_moe.qwen4_moe_configuration import Qwen4MoeTextConfig

_COMMON_ROPE = {
    "rope_type": "default",
    "rope_theta": 10000.0,
    "partial_rotary_factor": 0.25,
    "mrope_interleaved": True,
    "mrope_section": [2, 1, 1],
}
_COMMON_QSA = dict(
    indexer_head_dim=32,
    indexer_n_heads=2,
    indexer_kv_heads=1,
    indexer_budget=64,
    indexer_compress_ratio=4,
    attn_mechanism="vanilla",
    fsdp_is_ep_bound=False,
)


def _trace_qwen4_fusion_counts(model_cls, cfg, *, output_hidden_states: bool = False) -> dict[str, int]:
    """Trace ``value_and_grad`` symbolically under mocked GPU TileLang hooks."""
    counts = {"inject_rms_norm": 0, "inject": 0, "mix_mean": 0, "gated_fwd": 0}
    orig_gr_fwd = gated_mod.GatedResidual.forward

    def tracked_gr_fwd(self, hyper_input):
        counts["gated_fwd"] += 1
        return orig_gr_fwd(self, hyper_input)

    def fake_mix_mean(u, n, *, hc_count=4, **kw):
        del kw
        counts["mix_mean"] += 1
        return jnp.mean(
            u.reshape(*u.shape[:-1], hc_count, -1) * n.reshape(*n.shape[:-1], hc_count, -1),
            axis=-2,
        )

    def fake_inject(h, y, w, **kw):
        del kw
        counts["inject"] += 1
        return h + (y[..., None, :] * w[..., None]).reshape(h.shape)

    def fake_inject_rms_norm(h, y, w, nw, **kw):
        del nw, kw
        counts["inject_rms_norm"] += 1
        upd = h + (y[..., None, :] * w[..., None]).reshape(h.shape)
        return upd, upd

    with (
        mock.patch.object(jax, "default_backend", return_value="gpu"),
        mock.patch.object(gated_mod.GatedResidual, "forward", tracked_gr_fwd),
        mock.patch.object(
            gated_mod,
            "_ejkernel_gated_residual_ops",
            return_value=(fake_mix_mean, fake_inject, fake_inject_rms_norm, lambda: True, 16),
        ),
    ):
        model = model_cls.lazy_init(config=cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))
        gdef, params, other = model.split_module()
        batch = max(2, int(jax.device_count()))
        ids_s = jax.ShapeDtypeStruct((batch, 256), jnp.int32)
        params_s = jax.tree_util.tree_map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype) if hasattr(x, "shape") else x,
            params,
        )
        other_s = jax.tree_util.tree_map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype) if hasattr(x, "shape") else x,
            other,
        )

        def fwd_loss(p_st, o_st, ids):
            m = model.merge_module(gdef, p_st, o_st)
            out = m(input_ids=ids, output_hidden_states=output_hidden_states)
            assert out.last_stream_state is not None
            assert out.last_stream_state.shape == (batch, 256, cfg.hc_count * cfg.hidden_size)
            assert out.last_hidden_state.shape == (batch, 256, cfg.hidden_size)
            if output_hidden_states:
                assert out.hidden_states is not None
                assert len(out.hidden_states) == cfg.num_hidden_layers + 1
            return jnp.sum(out.last_hidden_state.astype(jnp.float32)) + 0.01 * jnp.sum(
                out.last_stream_state.astype(jnp.float32)
            )

        jaxpr = jax.make_jaxpr(jax.value_and_grad(fwd_loss, argnums=0))(params_s, other_s, ids_s)
        assert jaxpr is not None
    return counts


@pytest.mark.cpu_ok
def test_can_defer_gated_inject_guards():
    """Verify every static/runtime eligibility guard on ``can_defer_gated_inject``."""
    big_streams = jax.ShapeDtypeStruct((2, 256, 512), jnp.bfloat16)
    small_decode = jax.ShapeDtypeStruct((1, 1, 512), jnp.bfloat16)
    fake_ops = (None, None, None, lambda: True, 16)

    with (
        mock.patch.object(jax, "default_backend", return_value="gpu"),
        mock.patch.object(gated_mod, "_ejkernel_gated_residual_ops", return_value=fake_ops),
    ):
        assert can_defer_gated_inject(big_streams, hc_count=4) is True
        assert can_defer_gated_inject(big_streams, hc_count=4, next_has_ple=True) is False
        assert can_defer_gated_inject(big_streams, hc_count=4, output_hidden_states=True) is False
        assert can_defer_gated_inject(big_streams, hc_count=4, is_stage_boundary=True) is False
        assert can_defer_gated_inject(small_decode, hc_count=4) is False
        assert can_defer_gated_inject(big_streams, hc_count=32) is False

    with (
        mock.patch.object(jax, "default_backend", return_value="cpu"),
        mock.patch.object(gated_mod, "_ejkernel_gated_residual_ops", return_value=fake_ops),
    ):
        assert can_defer_gated_inject(big_streams, hc_count=4) is False


@pytest.mark.cpu_ok
def test_qwen4_moe_doubles_fused_inject_rms_norm_sites_and_respects_fallbacks():
    """Verify Qwen4-MoE fuses 2*N sites (incl. final mixer) and respects PLE / output_hidden_states."""
    cfg = Qwen4MoeTextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        ple_layer_ids=[],
        rope_parameters=_COMMON_ROPE,
        gradient_checkpointing="save_attn_ssm_half_moe_fwd",
        layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
        **_COMMON_QSA,
    )
    assert _trace_qwen4_fusion_counts(Qwen4MoeTextModel, cfg) == {
        "inject_rms_norm": 8,
        "inject": 0,
        "mix_mean": 9,
        "gated_fwd": 1,
    }
    assert _trace_qwen4_fusion_counts(Qwen4MoeTextModel, cfg, output_hidden_states=True) == {
        "inject_rms_norm": 4,
        "inject": 4,
        "mix_mean": 9,
        "gated_fwd": 5,
    }

    ple_cfg = Qwen4MoeTextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ngram_vocab_size_base=256,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=16,
        eos_token_id=1,
        rope_parameters=_COMMON_ROPE,
        gradient_checkpointing="save_attn_ssm_half_moe_fwd",
        layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
        **_COMMON_QSA,
    )
    assert _trace_qwen4_fusion_counts(Qwen4MoeTextModel, ple_cfg) == {
        "inject_rms_norm": 7,
        "inject": 1,
        "mix_mean": 9,
        "gated_fwd": 2,
    }


@pytest.mark.cpu_ok
def test_qwen4_exp_doubles_fused_inject_rms_norm_sites():
    """Verify Qwen4-Exp fuses 2*N sites (incl. final mixer) and respects output_hidden_states."""
    cfg = Qwen4ExpTextConfig(
        vocab_size=256,
        hidden_size=128,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        ple_layer_ids=[],
        rope_parameters=_COMMON_ROPE,
        gradient_checkpointing="save_attn_ssm_fwd",
        layer_types=["linear_attention", "linear_attention", "linear_attention", "qwen_sparse_attention"],
        **_COMMON_QSA,
    )
    assert _trace_qwen4_fusion_counts(Qwen4ExpTextModel, cfg) == {
        "inject_rms_norm": 8,
        "inject": 0,
        "mix_mean": 9,
        "gated_fwd": 1,
    }
    assert _trace_qwen4_fusion_counts(Qwen4ExpTextModel, cfg, output_hidden_states=True) == {
        "inject_rms_norm": 4,
        "inject": 4,
        "mix_mean": 9,
        "gated_fwd": 5,
    }
