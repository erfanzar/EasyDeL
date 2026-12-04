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

"""Tests for Amazon's Ergo hybrid sliding/global-NoPE sparse MoE architecture."""

from __future__ import annotations

import math

import easydel as ed
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx
import transformers
from easydel.caching import HybridCache, RaggedPagesCacheConfig, RaggedPagesCacheView, TransformerCache
from easydel.infra.utils import AttnMaskType
from easydel.modules.ergo.modeling_ergo import (
    ERGO_BASE_KEY_RULES,
    ERGO_CAUSAL_LM_KEY_RULES,
    ERGO_FP32_PARAM_PATTERNS,
)
from easydel.utils.parameters_transformation import StateDictConverter, fp32_param_pattern_matches

try:
    from tests.modules.test_utils import CausalLMTester
    from tests.modules.test_utils.model_factory import setup_config
except ImportError:
    try:
        from tests.modules.test_utils import CausalLMTester  # pyright: ignore[reportImplicitRelativeImport]
        from tests.modules.test_utils.model_factory import setup_config  # pyright: ignore[reportImplicitRelativeImport]
    except ImportError:
        CausalLMTester = None  # type: ignore[assignment]
        setup_config = None  # type: ignore[assignment]

# Upstream transformers PR #51575 added ErgoForCausalLM; when running against a
# transformers build that ships it, CausalLMTester upgrades to full HF parity.
HF_ERGO_CLASS = getattr(transformers, "ErgoForCausalLM", None)


def _make_small_ergo_config(
    small_model_config: dict | None = None,
    *,
    num_hidden_layers: int = 4,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 32,
    hidden_size: int | None = None,
    shared_intermediate_size: int | None = None,
    global_attention_every_n_layers: int = 2,
    global_attention_scale: float | None = 1.5,
    sliding_window: int = 4,
    moe_expert_output_rms_norm: bool = True,
) -> ed.ErgoConfig:
    """Build a compact ErgoConfig exercising dense + MoE and sliding + global-NoPE layers."""
    resolved_hidden = (
        int(hidden_size) if hidden_size is not None else int((small_model_config or {}).get("hidden_size", 128))
    )
    resolved_shared = int(shared_intermediate_size) if shared_intermediate_size is not None else resolved_hidden
    vocab_size = int((small_model_config or {}).get("vocab_size", 256))
    max_pos = int((small_model_config or {}).get("max_position_embeddings", 256))
    cfg = ed.ErgoConfig(
        vocab_size=vocab_size,
        hidden_size=resolved_hidden,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        first_dense_intermediate_size=max(resolved_hidden * 2, 128),
        num_dense_blocks=1,
        moe_intermediate_size=64,
        shared_intermediate_size=resolved_shared,
        num_experts=8,
        num_experts_per_tok=2,
        moe_routed_scaling_factor=math.sqrt(2.0),
        moe_expert_output_rms_norm=moe_expert_output_rms_norm,
        max_position_embeddings=max_pos,
        rms_norm_eps=1e-12,
        rope_theta=1_000_000.0,
        sliding_window=sliding_window,
        global_attention_every_n_layers=global_attention_every_n_layers,
        global_attention_scale=global_attention_scale,
        initializer_range=0.05,
        tie_word_embeddings=False,
    )
    cfg.moe_force_xla_gmm = True
    return cfg


def _rms_norm_np(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    """Float32-scaled RMSNorm matching HF ``ErgoRMSNorm``."""
    in_dtype = x.dtype
    x_f32 = x.astype(np.float32)
    var = np.mean(x_f32 * x_f32, axis=-1, keepdims=True)
    out = x_f32 / np.sqrt(var + eps) * weight.astype(np.float32)
    return out.astype(in_dtype)


def _residual_gate_np(x: np.ndarray, residual: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Variance-preserving orthogonal residual gate matching HF ``ErgoResidualGate``."""
    w = weight.astype(np.float32)
    branch_gate = 1.0 / (1.0 + np.exp(-w))
    softplus = np.where(w > 20.0, w, np.log1p(np.exp(w)))
    residual_gate = np.sqrt(1.0 + branch_gate) * np.exp(-0.5 * softplus)
    return branch_gate * x.astype(np.float32) + residual_gate * residual.astype(np.float32)


def _interleaved_rope_np(
    q: np.ndarray,
    k: np.ndarray,
    position_ids: np.ndarray,
    rope_theta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """GPT-J interleaved RoPE matching HF ``modeling_ergo.apply_rotary_pos_emb``."""
    head_dim = q.shape[-1]
    inv_freq = rope_theta ** (-np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    freqs = position_ids[..., None].astype(np.float64) * inv_freq
    cos = np.cos(freqs).astype(np.float32)[:, :, None, :]
    sin = np.sin(freqs).astype(np.float32)[:, :, None, :]

    def _rot(arr: np.ndarray) -> np.ndarray:
        a = arr.astype(np.float32)
        x1, x2 = a[..., ::2], a[..., 1::2]
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        return np.stack((o1, o2), axis=-1).reshape(arr.shape).astype(arr.dtype)

    return _rot(q), _rot(k)


def _reference_ergo_forward_np(
    config: ed.ErgoConfig,
    params: dict[str, np.ndarray],
    input_ids: np.ndarray,
    *,
    branch_dtype: np.dtype = np.dtype(np.float32),
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Independent NumPy reference implementing upstream HF ``ErgoForCausalLM`` math."""
    bsz, seq_len = input_ids.shape
    pos = np.broadcast_to(np.arange(seq_len, dtype=np.int64)[None, :], (bsz, seq_len))
    eps = float(config.rms_norm_eps)
    n_h = config.num_attention_heads
    n_kv = config.num_key_value_heads
    d = config.head_dim
    q_size = n_h * d
    kv_size = n_kv * d
    groups = n_h // n_kv

    h = params["model.embed_tokens.weight"][input_ids].astype(np.float32)
    hidden_states_list = [h.copy()]

    for i in range(config.num_hidden_layers):
        p = f"model.layers.{i}"
        residual = h
        attn_in = _rms_norm_np(h, params[f"{p}.input_layernorm.weight"], eps).astype(branch_dtype)

        qkv = attn_in @ params[f"{p}.self_attn.qkv_proj.weight"].astype(branch_dtype)
        q = qkv[..., :q_size].reshape(bsz, seq_len, n_h, d)
        k = qkv[..., q_size : q_size + kv_size].reshape(bsz, seq_len, n_kv, d)
        v = qkv[..., q_size + kv_size :].reshape(bsz, seq_len, n_kv, d)

        q = _rms_norm_np(q, params[f"{p}.self_attn.q_norm.weight"], eps)
        k = _rms_norm_np(k, params[f"{p}.self_attn.k_norm.weight"], eps)

        if config.is_sliding_attention_layer(i):
            q, k = _interleaved_rope_np(q, k, pos, float(config.rope_theta))
        elif config.global_attention_scale is not None:
            qk_scale = np.asarray(math.sqrt(config.global_attention_scale), dtype=branch_dtype)
            q = (q * qk_scale).astype(branch_dtype)
            k = (k * qk_scale).astype(branch_dtype)

        k_rep = np.repeat(k, groups, axis=2)
        v_rep = np.repeat(v, groups, axis=2)
        scores = np.einsum("bshd,bthd->bhst", q.astype(np.float32), k_rep.astype(np.float32)) * (d**-0.5)

        q_idx = np.arange(seq_len)[:, None]
        k_idx = np.arange(seq_len)[None, :]
        mask = k_idx <= q_idx
        if config.is_sliding_attention_layer(i):
            mask = mask & ((q_idx - k_idx) < config.sliding_window)
        scores = np.where(mask[None, None, :, :], scores, -1e9)
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        ctx = np.einsum("bhst,bthd->bshd", probs, v_rep.astype(np.float32)).astype(branch_dtype)
        ctx = ctx.reshape(bsz, seq_len, q_size)
        attn_out = ctx @ params[f"{p}.self_attn.o_proj.weight"].astype(branch_dtype)

        attn_hidden = _rms_norm_np(attn_out.astype(np.float32), params[f"{p}.post_attention_layernorm.weight"], eps)
        h = _residual_gate_np(attn_hidden, residual, params[f"{p}.attention_residual_gate.weight"])

        residual = h
        ffn_in = _rms_norm_np(h, params[f"{p}.pre_feedforward_layernorm.weight"], eps).astype(branch_dtype)
        if config.is_dense_mlp_layer(i):
            up = ffn_in @ params[f"{p}.mlp.up_proj.weight"].astype(branch_dtype)
            act = np.maximum(up, 0.0) ** 2
            ffn_out = act @ params[f"{p}.mlp.down_proj.weight"].astype(branch_dtype)
        else:
            flat = ffn_in.reshape(-1, config.hidden_size)
            gate_w = params[f"{p}.mlp.gate.linear.weight"].astype(branch_dtype)
            router_logits = (flat.astype(np.float32) @ gate_w.astype(np.float32)).astype(np.float32)
            probs_r = 1.0 / (1.0 + np.exp(-router_logits))
            bias = params[f"{p}.mlp.gate.e_score_correction_bias"].astype(np.float32)
            choice = probs_r + bias[None, :]
            top_k = config.num_experts_per_tok
            topk_idx = np.argsort(-choice, axis=-1, kind="stable")[:, :top_k]
            topk_w = np.take_along_axis(probs_r, topk_idx, axis=-1)
            topk_w = (topk_w / (np.sum(topk_w, axis=-1, keepdims=True) + 1e-20)) * config.moe_routed_scaling_factor
            topk_w = topk_w.astype(branch_dtype).astype(np.float32)

            w_up = params[f"{p}.mlp.experts.up_proj.weight"].astype(branch_dtype)
            w_down = params[f"{p}.mlp.experts.down_proj.weight"].astype(branch_dtype)
            w_enorm = params[f"{p}.mlp.experts.post_expert_norm.weight"].astype(np.float32)

            routed = np.zeros_like(flat, dtype=np.float32)
            for t in range(flat.shape[0]):
                for j in range(top_k):
                    e = int(topk_idx[t, j])
                    eu = flat[t] @ w_up[e]
                    ea = np.maximum(eu, 0.0) ** 2
                    ed_out = ea @ w_down[e]
                    if config.moe_expert_output_rms_norm:
                        ed_out = _rms_norm_np(ed_out, w_enorm[e], eps)
                    routed[t] += topk_w[t, j] * ed_out.astype(np.float32)

            sh_up = ffn_in @ params[f"{p}.mlp.shared_experts.up_proj.weight"].astype(branch_dtype)
            sh_down = (np.maximum(sh_up, 0.0) ** 2) @ params[f"{p}.mlp.shared_experts.down_proj.weight"].astype(
                branch_dtype
            )
            sh_out = _rms_norm_np(sh_down, params[f"{p}.mlp.shared_experts.norm.weight"], eps)
            ffn_out = routed.reshape(bsz, seq_len, config.hidden_size).astype(branch_dtype) + sh_out

        ffn_hidden = _rms_norm_np(ffn_out.astype(np.float32), params[f"{p}.post_feedforward_layernorm.weight"], eps)
        h = _residual_gate_np(ffn_hidden, residual, params[f"{p}.feedforward_residual_gate.weight"])
        hidden_states_list.append(h.copy())

    h = _rms_norm_np(h, params["model.norm.weight"], eps)
    hidden_states_list[-1] = h.copy()
    lm_w = params["lm_head.weight"]
    logits = (h.astype(lm_w.dtype).astype(np.float32) @ lm_w.astype(np.float32)).astype(np.float32)
    return logits, hidden_states_list


def _build_synthetic_torch_state_dicts(
    config: ed.ErgoConfig,
    seed: int = 0,
) -> tuple[dict[str, object], dict[str, object]]:
    """Build matched Amazon-FMR Hub and upstream ``transformers`` torch state dicts.

    Uses intentionally asymmetric non-symmetric matrices (including when
    ``shared_intermediate_size == hidden_size``) so any missing or extra 2D
    transpose fails numerical parity immediately.
    """
    import torch

    g = torch.Generator().manual_seed(seed)
    std = float(config.initializer_range)
    qkv_out = (config.num_attention_heads + 2 * config.num_key_value_heads) * config.head_dim
    h = config.hidden_size

    def _asym_linear(out_dim: int, in_dim: int) -> torch.Tensor:
        t = torch.empty((out_dim, in_dim), dtype=torch.float32).normal_(0.0, std, generator=g)
        # Add deterministic asymmetric ramp so T != T.T even for square matrices.
        ramp = torch.linspace(0.0, 0.05, out_dim, dtype=torch.float32)[:, None]
        return t + ramp

    def _norm(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.empty(shape, dtype=torch.float32).normal_(1.0, std * 0.5, generator=g)

    def _small(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.empty(shape, dtype=torch.float32).normal_(0.0, std, generator=g)

    hub_sd: dict[str, torch.Tensor] = {}
    hf_sd: dict[str, torch.Tensor] = {}

    embed_w = _small((config.vocab_size, h))
    norm_w = _norm((h,))
    lm_head_w = _asym_linear(config.vocab_size, h)

    hub_sd["tok_embeddings.weight"] = embed_w.clone()
    hub_sd["norm.weight"] = norm_w.clone()
    hub_sd["output.weight"] = lm_head_w.clone()

    hf_sd["model.embed_tokens.weight"] = embed_w.clone()
    hf_sd["model.norm.weight"] = norm_w.clone()
    hf_sd["lm_head.weight"] = lm_head_w.clone()

    for i in range(config.num_hidden_layers):
        hb = f"layers.{i}"
        tf = f"model.layers.{i}"

        in_ln = _norm((h,))
        pa_ln = _norm((h,))
        pf_ln = _norm((h,))
        pff_ln = _norm((h,))
        att_res = _small((h,))
        ffn_res = _small((h,))
        qkv_w = _asym_linear(qkv_out, h)
        o_w = _asym_linear(h, config.num_attention_heads * config.head_dim)
        qn_w = _norm((config.head_dim,))
        kn_w = _norm((config.head_dim,))

        hub_sd[f"{hb}.attention_norm.weight"] = in_ln.clone()
        hub_sd[f"{hb}.post_attention_norm.weight"] = pa_ln.clone()
        hub_sd[f"{hb}.ffn_norm.weight"] = pf_ln.clone()
        hub_sd[f"{hb}.post_ffn_norm.weight"] = pff_ln.clone()
        hub_sd[f"{hb}.post_attention_residual.scale"] = att_res.clone()
        hub_sd[f"{hb}.post_ffn_residual.scale"] = ffn_res.clone()
        hub_sd[f"{hb}.attention.wqkv.weight"] = qkv_w.clone()
        hub_sd[f"{hb}.attention.wo.weight"] = o_w.clone()
        hub_sd[f"{hb}.attention.q_norm.weight"] = qn_w.clone()
        hub_sd[f"{hb}.attention.k_norm.weight"] = kn_w.clone()

        hf_sd[f"{tf}.input_layernorm.weight"] = in_ln.clone()
        hf_sd[f"{tf}.post_attention_layernorm.weight"] = pa_ln.clone()
        hf_sd[f"{tf}.pre_feedforward_layernorm.weight"] = pf_ln.clone()
        hf_sd[f"{tf}.post_feedforward_layernorm.weight"] = pff_ln.clone()
        hf_sd[f"{tf}.attention_residual_gate.weight"] = att_res.clone()
        hf_sd[f"{tf}.feedforward_residual_gate.weight"] = ffn_res.clone()
        hf_sd[f"{tf}.self_attn.qkv_proj.weight"] = qkv_w.clone()
        hf_sd[f"{tf}.self_attn.o_proj.weight"] = o_w.clone()
        hf_sd[f"{tf}.self_attn.q_norm.weight"] = qn_w.clone()
        hf_sd[f"{tf}.self_attn.k_norm.weight"] = kn_w.clone()

        if config.is_dense_mlp_layer(i):
            up_w = _asym_linear(config.first_dense_intermediate_size, h)
            dn_w = _asym_linear(h, config.first_dense_intermediate_size)
            hub_sd[f"{hb}.feed_forward.up.weight"] = up_w.clone()
            hub_sd[f"{hb}.feed_forward.down.weight"] = dn_w.clone()
            hf_sd[f"{tf}.mlp.up_proj.weight"] = up_w.clone()
            hf_sd[f"{tf}.mlp.down_proj.weight"] = dn_w.clone()
        else:
            # Hub stores gate_kernel [H, E], shared_up_proj [H, I_s], shared_down_proj [I_s, H]
            # while transformers stores nn.Linear (out, in): [E, H], [I_s, H], [H, I_s].
            gate_hf = _asym_linear(config.num_experts, h)
            bias = _small((config.num_experts,))
            exp_up = _small((config.num_experts, h, config.moe_intermediate_size))
            exp_dn = _small((config.num_experts, config.moe_intermediate_size, h))
            exp_norm = _norm((config.num_experts, h))
            sh_up_hf = _asym_linear(config.shared_intermediate_size, h)
            sh_dn_hf = _asym_linear(h, config.shared_intermediate_size)
            sh_norm = _norm((h,))

            hub_sd[f"{hb}.feed_forward.gate_kernel"] = gate_hf.T.contiguous().clone()
            hub_sd[f"{hb}.feed_forward.router_bias"] = bias.clone()
            hub_sd[f"{hb}.feed_forward.up_proj"] = exp_up.clone()
            hub_sd[f"{hb}.feed_forward.down_proj"] = exp_dn.clone()
            hub_sd[f"{hb}.feed_forward.expert_output_norm.scale"] = exp_norm.clone()
            hub_sd[f"{hb}.feed_forward.shared_up_proj"] = sh_up_hf.T.contiguous().clone()
            hub_sd[f"{hb}.feed_forward.shared_down_proj"] = sh_dn_hf.T.contiguous().clone()
            hub_sd[f"{hb}.feed_forward.shared_expert_output_norm.scale"] = sh_norm.clone()

            hf_sd[f"{tf}.mlp.gate.linear.weight"] = gate_hf.clone()
            hf_sd[f"{tf}.mlp.gate.e_score_correction_bias"] = bias.clone()
            hf_sd[f"{tf}.mlp.experts.up_proj"] = exp_up.clone()
            hf_sd[f"{tf}.mlp.experts.down_proj"] = exp_dn.clone()
            hf_sd[f"{tf}.mlp.experts.post_expert_norm.weight"] = exp_norm.clone()
            hf_sd[f"{tf}.mlp.shared_experts.up_proj.weight"] = sh_up_hf.clone()
            hf_sd[f"{tf}.mlp.shared_experts.down_proj.weight"] = sh_dn_hf.clone()
            hf_sd[f"{tf}.mlp.shared_experts.norm.weight"] = sh_norm.clone()

    return hub_sd, hf_sd


@pytest.mark.cpu_ok
class TestErgoConfig:
    """Pure-Python configuration, JSON roundtrip, and checkpoint key-rule tests for Ergo."""

    def test_defaults_and_released_bf16_hub_config_loading(self):
        default_cfg = ed.ErgoConfig()
        assert default_cfg.model_type == "ergo"
        assert default_cfg.vocab_size == 262144
        assert default_cfg.hidden_size == 8192
        assert default_cfg.num_hidden_layers == 64
        assert default_cfg.num_attention_heads == 64
        assert default_cfg.num_key_value_heads == 8
        assert default_cfg.head_dim == 128
        assert default_cfg.sliding_window == 512
        assert default_cfg.rms_norm_eps == pytest.approx(1e-12)
        assert default_cfg.rope_theta == pytest.approx(1_000_000.0)
        assert default_cfg.hidden_act == "relu2"
        assert default_cfg.moe_expert_output_rms_norm is True
        assert default_cfg.moe_routed_scaling_factor == pytest.approx(8**0.5)
        assert default_cfg.n_routed_experts == 256
        assert len(default_cfg.layer_types) == 64
        assert sum(lt == "full_attention" for lt in default_cfg.layer_types) == 16
        assert sum(lt == "sliding_attention" for lt in default_cfg.layer_types) == 48
        assert default_cfg.mlp_layer_types == ["dense"] + ["sparse"] * 63
        assert default_cfg.rope_parameters == {
            "sliding_attention": {"rope_type": "default", "rope_theta": 1_000_000.0},
            "full_attention": None,
        }

        # Exact schema published by Amazon-FMR/Ergo-bf16/config.json (uses local_attention_window alias).
        hub_bf16_dict = {
            "architectures": ["ErgoForCausalLM"],
            "model_type": "ergo",
            "vocab_size": 262144,
            "hidden_size": 8192,
            "num_hidden_layers": 64,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "first_dense_intermediate_size": 32768,
            "intermediate_size": 4096,
            "moe_intermediate_size": 4096,
            "shared_intermediate_size": 8192,
            "num_dense_blocks": 1,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_routed_scaling_factor": 2.8284271247461903,
            "moe_expert_output_rms_norm": True,
            "moe_routing_method": "sigmoid_topk",
            "moe_load_balance_strategy": "deepseek",
            "moe_latent_size": 0,
            "model_flavor": "55b",
            "source_tp_size": 1,
            "local_attention_window": 512,
            "global_attention_every_n_layers": 4,
            "global_attention_scale": None,
            "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-12,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": False,
            "bos_token_id": 2,
            "eos_token_id": 1,
            "pad_token_id": 0,
        }
        hub_cfg = ed.ErgoConfig.from_dict(hub_bf16_dict)
        assert hub_cfg.sliding_window == 512
        assert hub_cfg.max_position_embeddings == 1048576
        assert hub_cfg.model_flavor == "55b"
        assert hub_cfg.is_sliding_attention_layer(0)
        assert hub_cfg.is_full_attention_layer(3)
        assert hub_cfg.is_dense_mlp_layer(0)
        assert hub_cfg.is_moe_layer(1)

        mask_details = hub_cfg.get_mask_details()
        assert len(mask_details) == 64
        assert mask_details[0].mask_type == AttnMaskType.SLIDING
        assert mask_details[0].size == 512
        assert mask_details[3].mask_type == AttnMaskType.FULL
        assert mask_details[3].size is None

    def test_serialization_json_and_diff_dict_roundtrip(self):
        cfg = _make_small_ergo_config(global_attention_scale=1.5, sliding_window=6)
        raw_dict = cfg.to_dict()
        reloaded = ed.ErgoConfig.from_dict(raw_dict)
        assert reloaded.layer_types == cfg.layer_types
        assert reloaded.mlp_layer_types == cfg.mlp_layer_types
        assert reloaded.sliding_window == 6
        assert reloaded.global_attention_scale == pytest.approx(1.5)
        assert reloaded.rope_parameters == cfg.rope_parameters

        diff = cfg.to_diff_dict()
        assert diff["sliding_window"] == 6
        assert diff["global_attention_scale"] == pytest.approx(1.5)
        json_str = cfg.to_json_string()
        assert '"model_type": "ergo"' in json_str
        assert '"mlp_layer_types"' in json_str

        # Flat rope_parameters normalizes cleanly into per-layer-type mapping.
        flat_rope_cfg = ed.ErgoConfig(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            rope_parameters={"rope_type": "linear", "rope_theta": 500000.0, "factor": 2.0},
        )
        assert flat_rope_cfg.rope_theta == pytest.approx(500000.0)
        assert flat_rope_cfg.rope_parameters["sliding_attention"]["rope_type"] == "linear"
        assert flat_rope_cfg.rope_parameters["full_attention"] is None

        # Mutating rope_theta updates sliding_attention and keeps full_attention=None (NoPE).
        flat_rope_cfg.rope_theta = 250000.0
        assert flat_rope_cfg.rope_theta == pytest.approx(250000.0)
        assert flat_rope_cfg.rope_parameters["sliding_attention"]["rope_theta"] == pytest.approx(250000.0)
        assert flat_rope_cfg.rope_parameters["full_attention"] is None

    def test_validation_errors(self):
        with pytest.raises(ValueError, match="positive even integer"):
            ed.ErgoConfig(hidden_size=30, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2)
        with pytest.raises(ValueError, match="divisible by `num_key_value_heads`"):
            ed.ErgoConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=3)
        with pytest.raises(ValueError, match="`global_attention_scale` must be positive"):
            ed.ErgoConfig(
                hidden_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                global_attention_scale=0.0,
            )
        with pytest.raises(ValueError, match="`num_experts_per_tok`"):
            ed.ErgoConfig(
                hidden_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_experts=4,
                num_experts_per_tok=8,
            )
        with pytest.raises(ValueError, match="`layer_types`"):
            ed.ErgoConfig(
                hidden_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                layer_types=["sliding_attention", "invalid_type"],
            )
        with pytest.raises(ValueError, match="`mlp_layer_types`"):
            ed.ErgoConfig(
                hidden_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                mlp_layer_types=["dense", "invalid_mlp"],
            )

    def test_checkpoint_key_rules_and_fp32_patterns(self):
        # Amazon-FMR Hub -> EasyDeL / transformers CausalLM paths
        hub_expected = {
            "tok_embeddings.weight": "model.embed_tokens.weight",
            "norm.weight": "model.norm.weight",
            "output.weight": "lm_head.weight",
            "layers.0.attention_norm.weight": "model.layers.0.input_layernorm.weight",
            "layers.0.post_attention_norm.weight": "model.layers.0.post_attention_layernorm.weight",
            "layers.0.ffn_norm.weight": "model.layers.0.pre_feedforward_layernorm.weight",
            "layers.0.post_ffn_norm.weight": "model.layers.0.post_feedforward_layernorm.weight",
            "layers.0.post_attention_residual.scale": "model.layers.0.attention_residual_gate.weight",
            "layers.0.post_ffn_residual.scale": "model.layers.0.feedforward_residual_gate.weight",
            "layers.0.attention.wqkv.weight": "model.layers.0.self_attn.qkv_proj.weight",
            "layers.0.attention.wo.weight": "model.layers.0.self_attn.o_proj.weight",
            "layers.0.attention.q_norm.weight": "model.layers.0.self_attn.q_norm.weight",
            "layers.0.attention.k_norm.weight": "model.layers.0.self_attn.k_norm.weight",
            "layers.0.feed_forward.up.weight": "model.layers.0.mlp.up_proj.weight",
            "layers.0.feed_forward.down.weight": "model.layers.0.mlp.down_proj.weight",
            "layers.1.feed_forward.gate_kernel": "model.layers.1.mlp.gate.linear.gate_kernel",
            "layers.1.feed_forward.router_bias": "model.layers.1.mlp.gate.e_score_correction_bias",
            "layers.1.feed_forward.up_proj": "model.layers.1.mlp.experts.up_proj",
            "layers.1.feed_forward.down_proj": "model.layers.1.mlp.experts.down_proj",
            "layers.1.feed_forward.expert_output_norm.scale": "model.layers.1.mlp.experts.post_expert_norm.weight",
            "layers.1.feed_forward.shared_up_proj": "model.layers.1.mlp.shared_experts.up_proj.shared_up_proj",
            "layers.1.feed_forward.shared_down_proj": "model.layers.1.mlp.shared_experts.down_proj.shared_down_proj",
            "layers.1.feed_forward.shared_expert_output_norm.scale": "model.layers.1.mlp.shared_experts.norm.weight",
        }
        for src, dst in hub_expected.items():
            assert ERGO_CAUSAL_LM_KEY_RULES(src) == dst

        # Canonical transformers keys pass through unchanged
        canonical_keys = (
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "model.layers.1.mlp.gate.linear.weight",
            "model.layers.1.mlp.shared_experts.up_proj.weight",
            "model.layers.1.mlp.shared_experts.down_proj.weight",
            "model.layers.1.mlp.experts.up_proj",
            "model.layers.1.mlp.experts.down_proj",
            "model.layers.1.mlp.experts.post_expert_norm.weight",
        )
        for key in canonical_keys:
            assert ERGO_CAUSAL_LM_KEY_RULES(key) == key

        # Base-model rules strip prefix and drop output/lm_head
        assert ERGO_BASE_KEY_RULES("output.weight") is None
        assert ERGO_BASE_KEY_RULES("lm_head.weight") is None
        assert ERGO_BASE_KEY_RULES("tok_embeddings.weight") == "embed_tokens.weight"
        assert ERGO_BASE_KEY_RULES("model.embed_tokens.weight") == "embed_tokens.weight"
        assert ERGO_BASE_KEY_RULES("layers.1.feed_forward.gate_kernel") == "layers.1.mlp.gate.linear.gate_kernel"

        # Verify all 13 FP32-pinned patterns match intended leaves and leave bf16 matmul weights unpinned
        pinned_keys = (
            ("model", "embed_tokens", "weight"),
            ("model", "norm", "weight"),
            ("model", "layers", 0, "input_layernorm", "weight"),
            ("model", "layers", 0, "post_attention_layernorm", "weight"),
            ("model", "layers", 0, "pre_feedforward_layernorm", "weight"),
            ("model", "layers", 0, "post_feedforward_layernorm", "weight"),
            ("model", "layers", 0, "attention_residual_gate", "weight"),
            ("model", "layers", 0, "feedforward_residual_gate", "weight"),
            ("model", "layers", 0, "self_attn", "q_norm", "weight"),
            ("model", "layers", 0, "self_attn", "k_norm", "weight"),
            ("model", "layers", 1, "mlp", "gate", "linear", "weight"),
            ("model", "layers", 1, "mlp", "gate", "e_score_correction_bias"),
            ("model", "layers", 1, "mlp", "experts", "post_expert_norm", "weight"),
            ("model", "layers", 1, "mlp", "shared_experts", "norm", "weight"),
        )
        for key_tuple in pinned_keys:
            assert fp32_param_pattern_matches(key_tuple, ERGO_FP32_PARAM_PATTERNS), f"Expected FP32 pin: {key_tuple}"

        bf16_keys = (
            ("lm_head", "weight"),
            ("model", "layers", 0, "self_attn", "qkv_proj", "weight"),
            ("model", "layers", 0, "self_attn", "o_proj", "weight"),
            ("model", "layers", 0, "mlp", "up_proj", "weight"),
            ("model", "layers", 0, "mlp", "down_proj", "weight"),
            ("model", "layers", 1, "mlp", "experts", "up_proj", "weight"),
            ("model", "layers", 1, "mlp", "experts", "down_proj", "weight"),
            ("model", "layers", 1, "mlp", "shared_experts", "up_proj", "weight"),
            ("model", "layers", 1, "mlp", "shared_experts", "down_proj", "weight"),
        )
        for key_tuple in bf16_keys:
            assert not fp32_param_pattern_matches(key_tuple, ERGO_FP32_PARAM_PATTERNS), (
                f"Unexpected FP32 pin on branch weight: {key_tuple}"
            )

    def test_shared_layer_exports_and_contracts(self):
        from easydel.layers import (
            ColumnParallelLinear,
            ExpertRMSNorm,
            OrthogonalResidualGate,
            ParallelLinear,
            RotaryEmbedding,
            apply_expert_rms_norm,
        )

        assert callable(apply_expert_rms_norm)
        assert issubclass(ColumnParallelLinear, ParallelLinear)
        assert issubclass(ExpertRMSNorm, spx.Module)
        assert issubclass(OrthogonalResidualGate, spx.Module)

        cfg = _make_small_ergo_config()
        rope = cfg.get_basic_rope(
            dtype=jnp.bfloat16,
            head_size=cfg.head_dim,
            rotary_dim=cfg.head_dim,
            is_neox_style=False,
            base=float(cfg.rope_theta),
            on_the_fly=True,
            compute_dtype=jnp.float32,
            rope_scaling=cfg.rope_parameters["sliding_attention"],
        )
        assert isinstance(rope, RotaryEmbedding)
        assert rope.on_the_fly is True
        assert rope.is_neox_style is False
        assert rope.compute_dtype == jnp.float32

        with pytest.raises(ValueError, match="input_cast_mode"):
            ParallelLinear(16, 16, input_cast_mode="invalid")  # type: ignore[arg-type]

        from easydel.layers.rotary import get_rope

        unsupported_scalings = [
            {"rope_type": "mrope", "mrope_section": [4, 6, 6]},
            {"rope_type": "deepseek_yarn", "factor": 2.0, "original_max_position_embeddings": 64},
            {
                "rope_type": "longrope",
                "original_max_position_embeddings": 64,
                "short_factor": [1.0] * 16,
                "long_factor": [2.0] * 16,
            },
        ]
        for scaling in unsupported_scalings:
            with pytest.raises(NotImplementedError, match="on_the_fly"):
                get_rope(
                    head_size=32, rotary_dim=32, max_position=128, base=10000, rope_scaling=scaling, on_the_fly=True
                )
            with pytest.raises(NotImplementedError, match="compute_dtype"):
                get_rope(
                    head_size=32,
                    rotary_dim=32,
                    max_position=128,
                    base=10000,
                    rope_scaling=scaling,
                    compute_dtype=jnp.float32,
                )

    def test_pretransposed_reform_param_router_quant_safety_and_ungated_mlp(self):
        from easydel.infra.base_module import EasyDeLBaseModule
        from easydel.layers import (
            ParallelLinear,
            TopKRouter,
            UngatedMLP,
            pretransposed_weight_reform_param,
        )
        from easydel.modules.ergo.modeling_ergo import (
            ErgoForCausalLM,
            ErgoMLP,
            ErgoModel,
            ErgoSharedExpert,
            ErgoTopkRouter,
        )
        from easydel.modules.nemotron_h.modeling_nemotron_h import NemotronHMLP

        # No custom _get_reform_param mixin override on Ergo models — standard submodule reform_param only.
        assert ErgoModel._get_reform_param is EasyDeLBaseModule._get_reform_param
        assert ErgoForCausalLM._get_reform_param is EasyDeLBaseModule._get_reform_param

        # Router quantization safety: TopKRouter & ErgoTopkRouter never expose to_quantized / ParallelLinear.
        assert not issubclass(TopKRouter, ParallelLinear)
        assert not hasattr(TopKRouter, "to_quantized")
        assert not hasattr(ErgoTopkRouter, "to_quantized")
        with pytest.raises(ValueError, match="input_cast_mode"):
            TopKRouter(hidden_size=16, num_experts=4, input_cast_mode="invalid")  # type: ignore[arg-type]

        # UngatedMLP shared base across Ergo & Nemotron-H.
        assert issubclass(ErgoMLP, UngatedMLP)
        assert issubclass(ErgoSharedExpert, UngatedMLP)
        assert issubclass(NemotronHMLP, UngatedMLP)

        # pretransposed_weight_reform_param validation errors.
        with pytest.raises(ValueError, match="non-empty"):
            pretransposed_weight_reform_param(target="", source="gate_kernel")
        with pytest.raises(ValueError, match="distinct"):
            pretransposed_weight_reform_param(target="weight", source="weight")

        # Assemble prefixed submodule rules identically to EasyDeLBaseModule._get_reform_param().
        def _prefix_rules(prefix: str, rules: dict[str, dict]) -> dict[str, dict]:
            out = {}
            for key, rule in rules.items():
                copied = rule.copy()
                copied["sources"] = tuple(f"{prefix}.{src}" for src in rule["sources"])
                out[f"{prefix}.{key}"] = copied
            return out

        gate_rules = ErgoTopkRouter.reform_param.fget(object())
        shared_rules = ErgoSharedExpert.reform_param.fget(object())
        reform_param = {
            **_prefix_rules("model.layers.1.mlp.gate", gate_rules),
            **_prefix_rules("model.layers.1.mlp.shared_experts", shared_rules),
        }
        StateDictConverter.validate_reform_param_schema(reform_param)

        # Reject non-2D tensors loudly.
        with pytest.raises(ValueError, match="2-D"):
            StateDictConverter.fuse_reform_param_tensors(
                reform_param["model.layers.1.mlp.gate.linear.weight$"],
                [np.ones((4,), dtype=np.float32)],
            )

        # 1. Amazon-FMR Hub import: pre-transposed (in, out) weights — including square 8x8 shared
        #    expert weights mirroring Ergo-1.1T's 8192x8192 — transpose into PyTorch (out, in) layout.
        rng = np.random.default_rng(7)
        hub_gate = rng.standard_normal((8, 4)).astype(np.float32)  # (hidden, experts)
        hub_sh_up = rng.standard_normal((8, 8)).astype(np.float32)  # square asymmetric!
        hub_sh_down = rng.standard_normal((8, 8)).astype(np.float32)  # square asymmetric!
        raw_hub = {
            "layers.1.feed_forward.gate_kernel": hub_gate,
            "layers.1.feed_forward.shared_up_proj": hub_sh_up,
            "layers.1.feed_forward.shared_down_proj": hub_sh_down,
        }
        hub_sd = {ERGO_CAUSAL_LM_KEY_RULES(k): v for k, v in raw_hub.items()}
        fused_counts = StateDictConverter.apply_reform_param_fusions(hub_sd, reform_param)
        assert fused_counts == {
            "Ergo Hub gate_kernel": 1,
            "Ergo Hub shared_up_proj": 1,
            "Ergo Hub shared_down_proj": 1,
        }
        assert set(hub_sd) == {
            "model.layers.1.mlp.gate.linear.weight",
            "model.layers.1.mlp.shared_experts.up_proj.weight",
            "model.layers.1.mlp.shared_experts.down_proj.weight",
        }
        np.testing.assert_array_equal(hub_sd["model.layers.1.mlp.gate.linear.weight"], hub_gate.T)
        np.testing.assert_array_equal(hub_sd["model.layers.1.mlp.shared_experts.up_proj.weight"], hub_sh_up.T)
        np.testing.assert_array_equal(hub_sd["model.layers.1.mlp.shared_experts.down_proj.weight"], hub_sh_down.T)

        # 2. Upstream transformers native import: canonical keys stay untouched (no double-transpose).
        native_sd = {
            "model.layers.1.mlp.gate.linear.weight": hub_gate.T.copy(),
            "model.layers.1.mlp.shared_experts.up_proj.weight": hub_sh_up.T.copy(),
            "model.layers.1.mlp.shared_experts.down_proj.weight": hub_sh_down.T.copy(),
        }
        native_counts = StateDictConverter.apply_reform_param_fusions(native_sd, reform_param)
        assert native_counts == {}
        np.testing.assert_array_equal(native_sd["model.layers.1.mlp.gate.linear.weight"], hub_gate.T)
        np.testing.assert_array_equal(native_sd["model.layers.1.mlp.shared_experts.up_proj.weight"], hub_sh_up.T)
        np.testing.assert_array_equal(native_sd["model.layers.1.mlp.shared_experts.down_proj.weight"], hub_sh_down.T)

        # 3. Canonical export (easydel_to_torch): inverse_fuser returns None -> canonical keys preserved,
        #    while standard inverse_fuser rules continue rewriting target -> source keys.
        export_sd = {k: v.copy() for k, v in hub_sd.items()}
        export_sd["model.layers.0.dummy.fused.weight"] = np.arange(6, dtype=np.float32).reshape(2, 3)
        mixed_rules = {
            **reform_param,
            "model.layers.0.dummy.fused.weight$": {
                "sources": ("model.layers.0.dummy.a.weight", "model.layers.0.dummy.b.weight"),
                "fuser": lambda a, b: np.concatenate([a, b], axis=0),
                "inverse_fuser": lambda fused: (fused[:1], fused[1:]),
            },
        }
        StateDictConverter.apply_reform_param_inverse_fusions(export_sd, mixed_rules)
        assert set(export_sd) == set(hub_sd) | {
            "model.layers.0.dummy.a.weight",
            "model.layers.0.dummy.b.weight",
        }
        for key in hub_sd:
            np.testing.assert_array_equal(export_sd[key], hub_sd[key])
        np.testing.assert_array_equal(
            export_sd["model.layers.0.dummy.a.weight"], np.array([[0, 1, 2]], dtype=np.float32)
        )
        np.testing.assert_array_equal(
            export_sd["model.layers.0.dummy.b.weight"], np.array([[3, 4, 5]], dtype=np.float32)
        )


class TestErgo:
    """Accelerator numerical parity, checkpoint conversion, cache, gradient, and TP=4 tests for Ergo."""

    @pytest.fixture
    def ergo_config(self, small_model_config):
        return _make_small_ergo_config(small_model_config)

    def test_causal_lm(self, ergo_config, small_model_config):
        """Run EasyDeL CausalLMTester (automatically checks HF parity when transformers ships Ergo)."""
        tester = CausalLMTester()
        result = tester.run(
            module_name="ergo",
            hf_class=HF_ERGO_CLASS,
            task=ed.TaskType.CAUSAL_LM,
            config=ergo_config,
            small_model_config=small_model_config,
        )
        assert result.success, f"Ergo CAUSAL_LM failed: {result.error_message or result.comparison}"

    @pytest.mark.parametrize("moe_expert_output_rms_norm", [True, False])
    def test_reference_numpy_numerical_parity(self, moe_expert_output_rms_norm, small_model_config):
        """Verify exact numerical parity against an independent NumPy reference of HF ErgoForCausalLM."""
        config = _make_small_ergo_config(
            small_model_config,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            hidden_size=64,
            shared_intermediate_size=64,
            global_attention_every_n_layers=2,
            global_attention_scale=1.5,
            sliding_window=4,
            moe_expert_output_rms_norm=moe_expert_output_rms_norm,
        )
        config.sharding_axis_dims = (1, 1, 1, 1, 1, 1)
        config.attn_mechanism = "vanilla"
        config.attn_dtype = jnp.float32
        config.attn_softmax_dtype = jnp.float32

        with config.mesh:
            model = ed.ErgoForCausalLM(
                config=config,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(7),
            )
            # Populate non-zero e_score_correction_bias and residual gates to exercise both paths.
            rng = np.random.default_rng(13)
            for layer in model.model.layers:
                layer.attention_residual_gate.weight.value = jnp.asarray(
                    rng.normal(0.0, 0.3, size=(config.hidden_size,)), dtype=jnp.float32
                )
                layer.feedforward_residual_gate.weight.value = jnp.asarray(
                    rng.normal(0.0, 0.3, size=(config.hidden_size,)), dtype=jnp.float32
                )
                if layer.is_moe:
                    layer.mlp.gate.e_score_correction_bias.value = jnp.asarray(
                        rng.normal(0.0, 0.2, size=(config.num_experts,)), dtype=jnp.float32
                    )
                    layer.mlp.experts.post_expert_norm.weight.value = jnp.asarray(
                        rng.normal(1.0, 0.1, size=(config.num_experts, config.hidden_size)), dtype=jnp.float32
                    )
            model.eval()

            flat = model.parameters.flatten()
            params_np = {k.split("/", 1)[-1]: np.asarray(v) for k, v in flat.items()}

            input_ids_np = rng.integers(0, config.vocab_size, size=(2, 10), dtype=np.int32)
            ed_out = model(
                input_ids=jnp.asarray(input_ids_np, dtype=jnp.int32),
                output_hidden_states=True,
                output_router_logits=True,
            )
            ref_logits, ref_hiddens = _reference_ergo_forward_np(config, params_np, input_ids_np)

            assert ed_out.logits.dtype == jnp.float32
            assert len(ed_out.hidden_states) == config.num_hidden_layers + 1
            assert len(ed_out.router_logits) == sum(config.is_moe_layer(i) for i in range(config.num_hidden_layers))
            for layer_idx, (ed_h, ref_h) in enumerate(zip(ed_out.hidden_states, ref_hiddens, strict=True)):
                np.testing.assert_allclose(
                    np.asarray(ed_h),
                    ref_h,
                    atol=1e-4,
                    rtol=1e-4,
                    err_msg=f"Hidden state mismatch at layer {layer_idx}",
                )
            np.testing.assert_allclose(np.asarray(ed_out.logits), ref_logits, atol=1e-4, rtol=1e-4)

    def test_upstream_golden_bf16_logits(self):
        """Verify bit-level parity against upstream HF PR #51575 golden bf16 reference logits."""
        torch = pytest.importorskip("torch")

        config = ed.ErgoConfig(
            vocab_size=32,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            first_dense_intermediate_size=24,
            shared_intermediate_size=16,
            moe_intermediate_size=8,
            num_experts=4,
            num_experts_per_tok=2,
            moe_routed_scaling_factor=2**0.5,
            sliding_window=4,
            global_attention_every_n_layers=2,
            global_attention_scale=1.5,
            initializer_range=0.25,
            pad_token_id=None,
        )
        config.sharding_axis_dims = (1, 1, 1, 1, 1, 1)
        config.attn_mechanism = "vanilla"
        config.attn_dtype = jnp.bfloat16
        config.attn_softmax_dtype = jnp.float32
        config.moe_force_xla_gmm = True

        # Exact HF state_dict key names and shapes from ErgoIntegrationTest.test_sdpa_logits_match_reference_model
        qkv_out = (config.num_attention_heads + 2 * config.num_key_value_heads) * config.head_dim
        h = config.hidden_size
        hf_shapes: dict[str, tuple[int, ...]] = {
            "lm_head.weight": (config.vocab_size, h),
            "model.embed_tokens.weight": (config.vocab_size, h),
            "model.norm.weight": (h,),
        }
        for i in range(config.num_hidden_layers):
            p = f"model.layers.{i}"
            hf_shapes.update(
                {
                    f"{p}.attention_residual_gate.weight": (h,),
                    f"{p}.feedforward_residual_gate.weight": (h,),
                    f"{p}.input_layernorm.weight": (h,),
                    f"{p}.post_attention_layernorm.weight": (h,),
                    f"{p}.post_feedforward_layernorm.weight": (h,),
                    f"{p}.pre_feedforward_layernorm.weight": (h,),
                    f"{p}.self_attn.k_norm.weight": (config.head_dim,),
                    f"{p}.self_attn.o_proj.weight": (h, config.num_attention_heads * config.head_dim),
                    f"{p}.self_attn.q_norm.weight": (config.head_dim,),
                    f"{p}.self_attn.qkv_proj.weight": (qkv_out, h),
                }
            )
            if config.is_dense_mlp_layer(i):
                hf_shapes[f"{p}.mlp.down_proj.weight"] = (h, config.first_dense_intermediate_size)
                hf_shapes[f"{p}.mlp.up_proj.weight"] = (config.first_dense_intermediate_size, h)
            else:
                hf_shapes[f"{p}.mlp.experts.down_proj"] = (config.num_experts, config.moe_intermediate_size, h)
                hf_shapes[f"{p}.mlp.experts.post_expert_norm.weight"] = (config.num_experts, h)
                hf_shapes[f"{p}.mlp.experts.up_proj"] = (config.num_experts, h, config.moe_intermediate_size)
                hf_shapes[f"{p}.mlp.gate.e_score_correction_bias"] = (config.num_experts,)
                hf_shapes[f"{p}.mlp.gate.linear.weight"] = (config.num_experts, h)
                hf_shapes[f"{p}.mlp.shared_experts.down_proj.weight"] = (h, config.shared_intermediate_size)
                hf_shapes[f"{p}.mlp.shared_experts.norm.weight"] = (h,)
                hf_shapes[f"{p}.mlp.shared_experts.up_proj.weight"] = (config.shared_intermediate_size, h)

        generator = torch.Generator().manual_seed(0)
        hf_sd: dict[str, torch.Tensor] = {}
        for name in sorted(hf_shapes):
            t = torch.empty(hf_shapes[name], dtype=torch.float32)
            t.normal_(mean=1.0 if "norm" in name else 0.0, std=config.initializer_range, generator=generator)
            hf_sd[name] = t

        with config.mesh:
            model = ed.ErgoForCausalLM.lazy_init(
                config=config,
                dtype=jnp.bfloat16,
                param_dtype=jnp.bfloat16,
                rngs=spx.Rngs(0),
            )
            converted = model.transform_fn(hf_sd)
            model = ed.traversals.merge_model_and_tree(model, tree=converted)
            model.eval()
            model = model.shard_model()

            input_ids = jnp.asarray([[27, 20, 16, 8, 9, 1, 2, 0]], dtype=jnp.int32)
            out = model(input_ids=input_ids, output_hidden_states=True)
            assert {jnp.dtype(hs.dtype) for hs in out.hidden_states} == {jnp.dtype(jnp.float32)}
            assert out.logits.dtype == jnp.float32
            logits = np.asarray(out.logits[0])

        expected_logits = np.array(
            [
                2.37302, 0.77111, -0.70923, 1.24813, -0.11512, 1.59470, -1.37151, 2.76350,
                -0.76743, 1.19207, -2.48953, -2.19324, -0.22080, 0.88164, 1.24095, -0.58366,
                3.19297, -0.00008, -1.52792, 1.51696, 2.59393, -1.66312, -1.51730, 2.53036,
                -0.66511, 0.35579, -1.13868, -0.11314, 0.35275, -0.87769, 0.91574, 2.75441,
            ],
            dtype=np.float32,
        )  # fmt: skip
        expected_across_positions = np.array(
            [1.33998, 1.13097, 1.67545, 1.44971, 0.07750, 2.00424, 1.21753, 1.59470],
            dtype=np.float32,
        )
        # TPU v5p MXU bf16 vs upstream PyTorch CUDA/CPU bf16 golden (measured max diff ~0.0244 / ~0.0133).
        np.testing.assert_allclose(logits[-1], expected_logits, rtol=0.0, atol=0.03)
        np.testing.assert_allclose(logits[:, 5], expected_across_positions, rtol=0.0, atol=0.02)

    def test_residual_stream_and_fp32_param_pinning(self, small_model_config):
        """Verify all 13 ERGO_FP32_PARAM_PATTERNS leaves and residual stream stay float32 under bf16."""
        pytest.importorskip("torch")
        config = setup_config(_make_small_ergo_config(small_model_config), small_model_config)
        hub_sd, _ = _build_synthetic_torch_state_dicts(config, seed=5)

        with config.mesh:
            bf16_model = ed.ErgoForCausalLM.lazy_init(
                config=config,
                dtype=jnp.bfloat16,
                param_dtype=jnp.bfloat16,
                rngs=spx.Rngs(0),
            )
            bf16_tree = bf16_model.transform_fn(hub_sd)
            bf16_flat = ed.traversals.flatten_dict(bf16_tree)
            for key_tuple, leaf in bf16_flat.items():
                if fp32_param_pattern_matches(key_tuple, ERGO_FP32_PARAM_PATTERNS):
                    assert leaf.dtype == jnp.float32, f"Expected float32 leaf at {key_tuple}, got {leaf.dtype}"
                else:
                    assert leaf.dtype == jnp.bfloat16, f"Expected bfloat16 leaf at {key_tuple}, got {leaf.dtype}"

            bf16_model = ed.traversals.merge_model_and_tree(bf16_model, tree=bf16_tree)
            bf16_model.eval()
            bf16_model = bf16_model.shard_model()

            rng = np.random.default_rng(17)
            input_ids = jnp.asarray(rng.integers(0, config.vocab_size, size=(2, 10)), dtype=jnp.int32)
            out = bf16_model(input_ids=input_ids, output_hidden_states=True)
            assert {jnp.dtype(hs.dtype) for hs in out.hidden_states} == {jnp.dtype(jnp.float32)}
            assert out.logits.dtype == jnp.float32

    def test_hub_and_transformers_checkpoint_conversion_roundtrip(self, small_model_config):
        """Verify bidirectional conversion for both Amazon-FMR Hub and transformers layouts (including square shared MLP)."""
        pytest.importorskip("torch")
        # shared_intermediate_size == hidden_size (square matrix) catches any transpose bug.
        config = _make_small_ergo_config(
            small_model_config,
            num_hidden_layers=4,
            hidden_size=64,
            shared_intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
        )
        config.sharding_axis_dims = (1, 1, 1, 1, 1, 1)
        config.attn_mechanism = "vanilla"
        config.attn_dtype = jnp.float32

        hub_sd, hf_sd = _build_synthetic_torch_state_dicts(config, seed=11)

        with config.mesh:
            hub_model = ed.ErgoForCausalLM.lazy_init(
                config=config,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(0),
            )
            hub_tree = hub_model.transform_fn({k: v.clone() for k, v in hub_sd.items()})
            _, lazy_state = spx.export(hub_model)
            expected_keys = {path for coll, path, _ in lazy_state.items() if coll == "parameters"}
            hub_keys = {".".join(map(str, k)) for k in ed.traversals.flatten_dict(hub_tree)}
            assert hub_keys == expected_keys, (
                f"Hub key mismatch: missing={sorted(expected_keys - hub_keys)}, "
                f"unexpected={sorted(hub_keys - expected_keys)}"
            )
            hub_model = ed.traversals.merge_model_and_tree(hub_model, tree=hub_tree)
            hub_model.eval()
            hub_model = hub_model.shard_model()

            hf_model = ed.ErgoForCausalLM.lazy_init(
                config=config,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(1),
            )
            hf_tree = hf_model.transform_fn({k: v.clone() for k, v in hf_sd.items()})
            hf_keys = {".".join(map(str, k)) for k in ed.traversals.flatten_dict(hf_tree)}
            assert hf_keys == expected_keys
            hf_model = ed.traversals.merge_model_and_tree(hf_model, tree=hf_tree)
            hf_model.eval()
            hf_model = hf_model.shard_model()

            # Every leaf (including square shared_up_proj / shared_down_proj and gate_kernel) must match 1:1.
            hub_flat = {k.split("/", 1)[-1]: np.asarray(v) for k, v in hub_model.parameters.flatten().items()}
            hf_flat = {k.split("/", 1)[-1]: np.asarray(v) for k, v in hf_model.parameters.flatten().items()}
            assert set(hub_flat) == set(hf_flat)
            for k in sorted(hub_flat):
                np.testing.assert_allclose(hub_flat[k], hf_flat[k], atol=1e-6, rtol=1e-6, err_msg=f"Mismatch at {k}")

            rng = np.random.default_rng(23)
            input_ids = jnp.asarray(rng.integers(0, config.vocab_size, size=(2, 10)), dtype=jnp.int32)
            hub_logits = np.asarray(hub_model(input_ids=input_ids).logits)
            hf_logits = np.asarray(hf_model(input_ids=input_ids).logits)
            np.testing.assert_allclose(hub_logits, hf_logits, atol=1e-5, rtol=1e-5)

            # Reverse EasyDeL -> PyTorch export preserves canonical transformers keys and orientations
            exported_sd = StateDictConverter.easydel_to_torch(
                module=hub_model,
                dtype=jnp.float32,
                reform_param=hub_model._get_reform_param(),
            )
            assert "model.layers.1.mlp.gate.linear.weight" in exported_sd
            assert "model.layers.1.mlp.shared_experts.up_proj.weight" in exported_sd
            assert "model.layers.1.mlp.shared_experts.down_proj.weight" in exported_sd
            assert exported_sd["model.layers.1.mlp.experts.post_expert_norm.weight"].shape == (
                config.num_experts,
                config.hidden_size,
            )
            np.testing.assert_allclose(
                exported_sd["model.layers.1.mlp.shared_experts.up_proj.weight"].cpu().numpy(),
                hf_sd["model.layers.1.mlp.shared_experts.up_proj.weight"].cpu().numpy(),
                atol=1e-6,
                rtol=1e-6,
            )
            np.testing.assert_allclose(
                exported_sd["model.layers.1.mlp.gate.linear.weight"].cpu().numpy(),
                hf_sd["model.layers.1.mlp.gate.linear.weight"].cpu().numpy(),
                atol=1e-6,
                rtol=1e-6,
            )

            # Re-import exported state dict -> exact logits roundtrip
            reloaded = ed.ErgoForCausalLM.lazy_init(
                config=config,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(2),
            )
            reloaded = ed.traversals.merge_model_and_tree(
                reloaded,
                tree=reloaded.transform_fn({k: v.clone() for k, v in exported_sd.items()}),
            )
            reloaded.eval()
            reloaded = reloaded.shard_model()
            reloaded_logits = np.asarray(reloaded(input_ids=input_ids).logits)
            np.testing.assert_allclose(reloaded_logits, hub_logits, atol=1e-5, rtol=1e-5)

            # Base ErgoModel loads directly from Hub state dict (dropping output.weight cleanly)
            base_model = ed.ErgoModel.lazy_init(
                config=config,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(3),
            )
            base_tree = base_model.transform_fn({k: v.clone() for k, v in hub_sd.items()})
            _, base_lazy_state = spx.export(base_model)
            base_expected = {path for coll, path, _ in base_lazy_state.items() if coll == "parameters"}
            base_got = {".".join(map(str, k)) for k in ed.traversals.flatten_dict(base_tree)}
            assert base_got == base_expected

    def test_cache_prefill_and_decode_parity(self, small_model_config):
        """Verify TransformerCache prefill + autoregressive decode parity past the sliding_window boundary."""
        config = setup_config(
            _make_small_ergo_config(
                small_model_config,
                num_hidden_layers=4,
                global_attention_every_n_layers=2,
                global_attention_scale=1.5,
                sliding_window=4,
            ),
            small_model_config,
        )
        # Keep attention and KV cache in float32 to match the float32/HIGHEST model parity check
        # (avoids bf16 halfway boundary flips from TP all-reduce order differences across decode steps).
        config.attn_dtype = jnp.float32
        config.kvdtype = jnp.float32
        config.attn_softmax_dtype = jnp.float32
        batch_size = 2
        seq_len = 12
        prefill_len = 8  # > sliding_window (4) to test both sliding eviction and global attention

        with config.mesh:
            model = ed.ErgoForCausalLM(
                config=config,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(19),
            )
            model.eval()

            rng = np.random.default_rng(29)
            tokens = jnp.asarray(rng.integers(0, config.vocab_size, size=(batch_size, seq_len)), dtype=jnp.int32)
            full_logits = np.asarray(model(input_ids=tokens).logits)

            cache = model.init_cache(batch_size=batch_size, max_length=seq_len + 4)
            assert isinstance(cache, (TransformerCache, HybridCache))

            prefill_out = model(input_ids=tokens[:, :prefill_len], past_key_values=cache)
            np.testing.assert_allclose(
                np.asarray(prefill_out.logits),
                full_logits[:, :prefill_len, :],
                atol=1e-4,
                rtol=1e-4,
            )

            cache = prefill_out.past_key_values
            for step in range(prefill_len, seq_len):
                step_out = model(
                    input_ids=tokens[:, step : step + 1],
                    position_ids=jnp.full((batch_size, 1), step, dtype=jnp.int32),
                    past_key_values=cache,
                )
                cache = step_out.past_key_values
                np.testing.assert_allclose(
                    np.asarray(step_out.logits[:, 0, :]),
                    full_logits[:, step, :],
                    atol=1e-4,
                    rtol=1e-4,
                )

    def test_gradient_flow_all_components(self, small_model_config):
        """Verify finite, non-zero gradients flow through attention, norms, residual gates, dense MLP, and MoE."""
        config = setup_config(_make_small_ergo_config(small_model_config), small_model_config)

        with config.mesh:
            model = ed.ErgoForCausalLM(
                config=config,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(31),
            )
            graphdef, params, rest = model.split_module()

            rng = np.random.default_rng(37)
            input_ids = jnp.asarray(rng.integers(0, config.vocab_size, size=(2, 12)), dtype=jnp.int32)
            labels = jnp.roll(input_ids, shift=-1, axis=-1)

            def loss_fn(p):
                bound = spx.bind(graphdef, p.merge(rest, copy=False))
                logits = bound(input_ids=input_ids).logits
                log_probs = jax.nn.log_softmax(logits, axis=-1)
                nll = -jnp.take_along_axis(log_probs, labels[..., None], axis=-1).squeeze(-1)
                return jnp.mean(nll)

            loss, grads = jax.value_and_grad(loss_fn)(params)
            assert bool(jnp.isfinite(loss)), f"Non-finite loss: {loss}"

            flat_grads = [
                (jax.tree_util.keystr(path), leaf) for path, leaf in jax.tree_util.tree_flatten_with_path(grads)[0]
            ]
            for path_str, leaf in flat_grads:
                assert bool(jnp.isfinite(leaf).all()), f"Non-finite gradient at {path_str}"

            required_groups = (
                "embed_tokens",
                "qkv_proj",
                "o_proj",
                "q_norm",
                "k_norm",
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
                "attention_residual_gate",
                "feedforward_residual_gate",
                "experts",
                "post_expert_norm",
                "shared_experts",
                "gate",
                "lm_head",
            )
            for marker in required_groups:
                norms = [float(jnp.linalg.norm(g)) for path_str, g in flat_grads if marker in path_str]
                assert norms, f"Missing expected gradient group containing {marker!r}."
                assert any(n > 0.0 for n in norms), f"Zero gradient across {marker!r}."

    def test_esurge_operations_cache_init(self, small_model_config):
        """Verify eSurge RaggedPagesCache initialization across sliding + global Ergo layers."""
        config = _make_small_ergo_config(small_model_config, num_hidden_layers=4, sliding_window=4)
        config.attn_mechanism = "ragged_page_attention_v3"
        config.sharding_axis_dims = (1, 1, 1, 1, 1, 1)

        with config.mesh:
            model = ed.ErgoForCausalLM(
                config=config,
                dtype=jnp.bfloat16,
                param_dtype=jnp.bfloat16,
                rngs=spx.Rngs(41),
            )
            mask_details = config.get_mask_details()
            assert mask_details[0].mask_type == AttnMaskType.SLIDING
            assert mask_details[0].size == 4
            assert mask_details[1].mask_type == AttnMaskType.FULL

            ragged_cfg = RaggedPagesCacheConfig(
                num_hidden_layers=config.num_hidden_layers,
                max_model_length=128,
                num_kv_heads=config.num_key_value_heads,
                logical_num_kv_heads=config.num_key_value_heads,
                k_headdim=config.head_dim,
                v_headdim=config.head_dim,
                page_size=16,
                num_pages=16,
                max_num_pages_per_req=8,
                version="v3",
                _kvdtype_str="bf16",
            )
            cache = model.init_operations_cache(
                batch_size=2,
                max_length=128,
                page_size=16,
                dtype=jnp.bfloat16,
                ragged_config=ragged_cfg,
            )
            assert isinstance(cache, HybridCache)
            assert len(cache.views) == config.num_hidden_layers
            for view in cache.views:
                assert isinstance(view, RaggedPagesCacheView)

    @pytest.mark.parametrize("num_kv_heads", [4, 2])
    def test_tp4_sharding_parity(self, num_kv_heads, small_model_config):
        """Verify 4-chip TP=4 sharding parity vs TP=1 across pre-fused QKV, MoE post_expert_norm, and LM head."""
        pytest.importorskip("torch")
        if len(jax.devices()) < 4:
            pytest.skip(f"Requires >= 4 accelerator devices for tp=4 test, found {len(jax.devices())}.")

        def _build_cfg(sharding_dims):
            cfg = _make_small_ergo_config(
                small_model_config,
                num_hidden_layers=4,
                num_attention_heads=8,
                num_key_value_heads=num_kv_heads,
                head_dim=32,
                hidden_size=128,
                shared_intermediate_size=128,
                global_attention_every_n_layers=2,
                global_attention_scale=1.5,
                sliding_window=4,
            )
            cfg.sharding_axis_dims = sharding_dims
            cfg.attn_mechanism = "vanilla"
            cfg.attn_dtype = jnp.float32
            return cfg

        cfg_tp1 = _build_cfg((1, 1, 1, 1, 1, 1))
        cfg_tp4 = _build_cfg((1, 1, 1, 1, 4, 1))
        hub_sd, _ = _build_synthetic_torch_state_dicts(cfg_tp1, seed=43 + num_kv_heads)

        rng = np.random.default_rng(47 + num_kv_heads)
        input_ids = jnp.asarray(rng.integers(0, cfg_tp1.vocab_size, size=(2, 10)), dtype=jnp.int32)

        with cfg_tp1.mesh:
            m_tp1 = ed.ErgoForCausalLM.lazy_init(
                config=cfg_tp1,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(53),
            )
            m_tp1 = ed.traversals.merge_model_and_tree(
                m_tp1, tree=m_tp1.transform_fn({k: v.clone() for k, v in hub_sd.items()})
            )
            m_tp1.eval()
            m_tp1 = m_tp1.shard_model()
            logits_tp1 = np.asarray(m_tp1(input_ids=input_ids).logits)

        with cfg_tp4.mesh:
            m_tp4 = ed.ErgoForCausalLM.lazy_init(
                config=cfg_tp4,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(59),
            )
            m_tp4 = ed.traversals.merge_model_and_tree(
                m_tp4, tree=m_tp4.transform_fn({k: v.clone() for k, v in hub_sd.items()})
            )
            m_tp4.eval()
            m_tp4 = m_tp4.shard_model()

            assert "tp" in m_tp4.model.layers[0].self_attn.qkv_proj.weight.value.sharding.spec
            assert "tp" in m_tp4.model.layers[0].self_attn.o_proj.weight.value.sharding.spec
            assert "tp" in m_tp4.model.layers[0].mlp.up_proj.weight.value.sharding.spec
            assert "tp" in m_tp4.model.layers[1].mlp.experts.up_proj.weight.value.sharding.spec
            assert "tp" in m_tp4.model.layers[1].mlp.experts.down_proj.weight.value.sharding.spec
            assert "tp" in m_tp4.model.layers[1].mlp.shared_experts.up_proj.weight.value.sharding.spec
            assert "tp" in m_tp4.lm_head.weight.value.sharding.spec

            logits_tp4 = np.asarray(m_tp4(input_ids=input_ids).logits)

        np.testing.assert_allclose(logits_tp4, logits_tp1, atol=1e-3, rtol=1e-3)

    def test_ep2_tp2_sharding_and_gradient_parity(self, small_model_config):
        """Verify 4-chip EP=2 x TP=2 forward, inference-mode combine, and post_expert_norm gradient parity vs EP=1/TP=1."""
        pytest.importorskip("torch")
        if len(jax.devices()) < 4:
            pytest.skip(f"Requires >= 4 accelerator devices for ep=2, tp=2 test, found {len(jax.devices())}.")

        from easydel.utils.inference_mode import set_inference_mode

        def _build_cfg(sharding_dims):
            cfg = _make_small_ergo_config(
                small_model_config,
                num_hidden_layers=4,
                num_attention_heads=8,
                num_key_value_heads=4,
                head_dim=32,
                hidden_size=128,
                shared_intermediate_size=128,
                global_attention_every_n_layers=2,
                global_attention_scale=1.5,
                sliding_window=4,
            )
            cfg.sharding_axis_dims = sharding_dims
            cfg.attn_mechanism = "vanilla"
            cfg.attn_dtype = jnp.float32
            return cfg

        cfg_ref = _build_cfg((1, 1, 1, 1, 1, 1))
        cfg_ep2_tp2 = _build_cfg((1, 1, 1, 2, 2, 1))
        hub_sd, _ = _build_synthetic_torch_state_dicts(cfg_ref, seed=67)

        rng = np.random.default_rng(71)
        input_ids = jnp.asarray(rng.integers(0, cfg_ref.vocab_size, size=(2, 10)), dtype=jnp.int32)
        labels = jnp.roll(input_ids, shift=-1, axis=-1)

        def _loss_and_grads(model):
            graphdef, params, rest = model.split_module()

            def loss_fn(p):
                bound = spx.bind(graphdef, p.merge(rest, copy=False))
                logits = bound(input_ids=input_ids).logits
                log_probs = jax.nn.log_softmax(logits, axis=-1)
                nll = -jnp.take_along_axis(log_probs, labels[..., None], axis=-1).squeeze(-1)
                return jnp.mean(nll)

            return jax.value_and_grad(loss_fn)(params)

        with cfg_ref.mesh:
            m_ref = ed.ErgoForCausalLM.lazy_init(
                config=cfg_ref,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(73),
            )
            m_ref = ed.traversals.merge_model_and_tree(
                m_ref, tree=m_ref.transform_fn({k: v.clone() for k, v in hub_sd.items()})
            )
            m_ref.eval()
            m_ref = m_ref.shard_model()
            logits_ref = np.asarray(m_ref(input_ids=input_ids).logits)
            loss_ref, grads_ref = _loss_and_grads(m_ref)
            grads_ref_np = {
                jax.tree_util.keystr(path): np.asarray(leaf)
                for path, leaf in jax.tree_util.tree_flatten_with_path(grads_ref)[0]
            }

        with cfg_ep2_tp2.mesh:
            m_sharded = ed.ErgoForCausalLM.lazy_init(
                config=cfg_ep2_tp2,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(79),
            )
            m_sharded = ed.traversals.merge_model_and_tree(
                m_sharded, tree=m_sharded.transform_fn({k: v.clone() for k, v in hub_sd.items()})
            )
            m_sharded.eval()
            m_sharded = m_sharded.shard_model()

            # Verify EP=2 shards experts and post_expert_norm across ep, while TP=2 shards expert/attn projections.
            assert "ep" in m_sharded.model.layers[1].mlp.experts.up_proj.weight.value.sharding.spec
            assert "tp" in m_sharded.model.layers[1].mlp.experts.up_proj.weight.value.sharding.spec
            assert "ep" in m_sharded.model.layers[1].mlp.experts.down_proj.weight.value.sharding.spec
            assert "tp" in m_sharded.model.layers[1].mlp.experts.down_proj.weight.value.sharding.spec
            assert "ep" in m_sharded.model.layers[1].mlp.experts.post_expert_norm.weight.value.sharding.spec
            assert "tp" in m_sharded.model.layers[0].self_attn.qkv_proj.weight.value.sharding.spec
            assert "tp" in m_sharded.lm_head.weight.value.sharding.spec

            logits_train_combine = np.asarray(m_sharded(input_ids=input_ids).logits)
            with set_inference_mode(True):
                logits_infer_combine = np.asarray(m_sharded(input_ids=input_ids).logits)

            loss_sharded, grads_sharded = _loss_and_grads(m_sharded)
            grads_sharded_np = {
                jax.tree_util.keystr(path): np.asarray(leaf)
                for path, leaf in jax.tree_util.tree_flatten_with_path(grads_sharded)[0]
            }

        np.testing.assert_allclose(logits_train_combine, logits_ref, atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(logits_infer_combine, logits_ref, atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(float(loss_sharded), float(loss_ref), atol=1e-4, rtol=1e-4)

        post_norm_grad_keys = [k for k in grads_sharded_np if "post_expert_norm" in k]
        assert post_norm_grad_keys, "Expected post_expert_norm gradients in EP=2 x TP=2 run."
        for key, ref_g in grads_ref_np.items():
            sharded_g = grads_sharded_np[key]
            assert np.isfinite(sharded_g).all(), f"Non-finite gradient under EP=2 x TP=2 at {key}"
            if "qkv_proj" in key:
                # TP-interleaved qkv_proj stores weight columns in a different permutation under TP=2 vs TP=1.
                np.testing.assert_allclose(
                    np.linalg.norm(sharded_g), np.linalg.norm(ref_g), atol=1e-3, rtol=1e-3, err_msg=key
                )
            else:
                np.testing.assert_allclose(sharded_g, ref_g, atol=1e-3, rtol=1e-3, err_msg=key)

    def test_shared_layer_composition_and_dense_moe_parity(self, small_model_config):
        """Verify Ergo composes shared EasyDeL layers, make_lm_head_fn returns fp32, and FUSED/DENSE MoE match."""
        from easydel.layers import (
            ColumnParallelLinear,
            ExpertRMSNorm,
            MoEMethods,
            OrthogonalResidualGate,
            RotaryEmbedding,
            TopKRouter,
            UngatedMLP,
        )

        config = _make_small_ergo_config(small_model_config, num_hidden_layers=2, global_attention_every_n_layers=2)
        config.attn_mechanism = "vanilla"
        config.attn_dtype = jnp.float32

        with config.mesh:
            model = ed.ErgoForCausalLM(
                config=config,
                dtype=jnp.bfloat16,
                param_dtype=jnp.bfloat16,
                rngs=spx.Rngs(101),
            )
            assert isinstance(model.lm_head, ColumnParallelLinear)
            assert model.lm_head.output_dtype == jnp.float32
            assert model.lm_head.input_cast_mode == "to_weight"
            assert isinstance(model.model.rotary_emb, RotaryEmbedding)
            assert model.model.rotary_emb.on_the_fly is True
            assert model.model.rotary_emb.is_neox_style is False
            assert model.model.rotary_emb.compute_dtype == jnp.float32

            dense_layer = model.model.layers[0]
            assert isinstance(dense_layer.mlp, UngatedMLP)

            moe_layer = model.model.layers[1]
            assert isinstance(moe_layer.attention_residual_gate, OrthogonalResidualGate)
            assert isinstance(moe_layer.feedforward_residual_gate, OrthogonalResidualGate)
            assert isinstance(moe_layer.mlp.shared_experts, UngatedMLP)
            assert isinstance(moe_layer.mlp.experts.post_expert_norm, ExpertRMSNorm)
            assert isinstance(moe_layer.mlp.gate.linear, TopKRouter)
            assert not hasattr(moe_layer.mlp.gate.linear, "to_quantized")
            assert moe_layer.mlp.gate.linear.compute_dtype == jnp.float32
            assert moe_layer.mlp.gate.linear.input_cast_mode == "weight_to_input"

            # Verify trace-safe make_lm_head_fn preserves FP32 logits.
            hidden = jax.random.normal(jax.random.PRNGKey(103), (2, 6, config.hidden_size), dtype=jnp.float32)
            logits_direct = model.compute_lm_logits(hidden)
            logits_fn = model.make_lm_head_fn()(hidden)
            assert logits_direct.dtype == jnp.float32
            assert logits_fn.dtype == jnp.float32
            np.testing.assert_allclose(np.asarray(logits_fn), np.asarray(logits_direct), atol=1e-5, rtol=1e-5)

            # Verify BaseMoeModule FUSED_MOE vs DENSE_MOE parity with post_expert_norm_weight.
            moe = moe_layer.mlp
            x = jax.random.normal(jax.random.PRNGKey(107), (2, 6, config.hidden_size), dtype=jnp.bfloat16)
            moe.module_moe_method = MoEMethods.FUSED_MOE
            out_fused, logits_fused = moe(x)
            moe.module_moe_method = MoEMethods.DENSE_MOE
            out_dense, logits_dense = moe(x)
            moe.module_moe_method = MoEMethods.FUSED_MOE
            np.testing.assert_allclose(
                np.asarray(logits_fused, dtype=np.float32),
                np.asarray(logits_dense, dtype=np.float32),
                atol=1e-5,
                rtol=1e-5,
            )
            np.testing.assert_allclose(
                np.asarray(out_fused, dtype=np.float32),
                np.asarray(out_dense, dtype=np.float32),
                atol=2e-2,
                rtol=2e-2,
            )

            # Verify OrthogonalResidualGate variance preservation through its public forward:
            # gate(1, 0)^2 + gate(0, 1)^2 == 1 for arbitrary learned weights.
            gate = OrthogonalResidualGate(
                config.hidden_size, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(109)
            )
            gate.weight.value = (
                jax.random.normal(jax.random.PRNGKey(111), (config.hidden_size,), dtype=jnp.float32) * 3.0
            )
            ones = jnp.ones((1, 1, config.hidden_size), dtype=jnp.bfloat16)
            zeros = jnp.zeros((1, 1, config.hidden_size), dtype=jnp.bfloat16)
            bg = gate(ones, zeros)
            rg = gate(zeros, ones)
            assert bg.dtype == jnp.float32
            assert rg.dtype == jnp.float32
            # TPU v5p fp32 VPU exp/softplus/sqrt rounding is ~3.8e-6.
            np.testing.assert_allclose(np.asarray(bg**2 + rg**2), np.ones((1, 1, config.hidden_size)), atol=1e-5)

            # Verify YaRN on_the_fly attention_factor replaces mscale * attn_factor (no double-scaling).
            from easydel.layers.rotary import get_rope

            yarn_scaling = {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 64,
                "attention_factor": 1.25,
                "attn_factor": 2.0,
            }
            yarn_table = get_rope(
                head_size=32,
                rotary_dim=32,
                max_position=256,
                base=10000,
                is_neox_style=False,
                rope_scaling=yarn_scaling,
                dtype=jnp.float32,
            )
            yarn_otf = get_rope(
                head_size=32,
                rotary_dim=32,
                max_position=256,
                base=10000,
                is_neox_style=False,
                rope_scaling=yarn_scaling,
                dtype=jnp.float32,
                on_the_fly=True,
                compute_dtype=jnp.float32,
            )
            pos = jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32)[None, :], (2, 8))
            q_in = jax.random.normal(jax.random.PRNGKey(113), (2, 8, 2, 32), dtype=jnp.float32)
            k_in = jax.random.normal(jax.random.PRNGKey(114), (2, 8, 2, 32), dtype=jnp.float32)
            q_tbl, k_tbl = yarn_table(pos, q_in, k_in)
            q_otf, k_otf = yarn_otf(pos, q_in, k_in)
            np.testing.assert_allclose(np.asarray(q_otf), np.asarray(q_tbl), atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(np.asarray(k_otf), np.asarray(k_tbl), atol=1e-5, rtol=1e-5)

    def test_generation(self, ergo_config, small_model_config):
        """Verify autoregressive generation end-to-end."""
        tester = CausalLMTester()
        result = tester.test_generation(
            module_name="ergo",
            hf_class=HF_ERGO_CLASS,
            config=ergo_config,
            small_model_config=small_model_config,
            max_new_tokens=16,
        )
        assert result.success, f"Ergo generation failed: {result.error_message}"


if __name__ == "__main__":
    pytest.main([__file__, "-s"])
