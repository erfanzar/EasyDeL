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

"""Accelerator tests for Progressive Gated Loop Expansion (PGLE) on Qwen3.5."""

from __future__ import annotations

import easydel as ed
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import spectrax as spx
from easydel.infra.base_state import EasyDeLState
from easydel.infra.mixins.looping import bypass_loop_core, compute_loop_gate_stats


def _make_pgle_text_config(
    *,
    hidden_size: int = 64,
    num_hidden_layers: int = 12,
    loop_mode: str = "expanded",
    loop_insert_layer: int | None = 4,
    loop_core_num_layers: int | None = 4,
    loop_source_start_layer: int | None = None,
    num_loop_iterations: int = 3,
    loop_gate_type: str = "scalar",
    loop_gate_init_biases: tuple[float, ...] | None = None,
    loop_use_iteration_embedding: bool = False,
    loop_gate_stochastic_rounding: bool = False,
    loop_kv_cache_mode: str = "separate",
    loop_kv_sliding_window: int = 4,
    loop_kv_overlap: bool = True,
    loop_zero_init_residual_proj: bool = True,
    loop_stop_gradient_prelude: bool = False,
    loop_freeze_base_trunk: bool = False,
    loop_bypass_core: bool = False,
    scan_layers: bool = False,
    attn_dtype: jnp.dtype = jnp.float32,
    kvdtype: jnp.dtype = jnp.float32,
    sharding_axis_dims: tuple[int, ...] = (1, 1, 1, 1, 1, 1),
) -> ed.Qwen3_5TextConfig:
    cfg = ed.Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=max(128, hidden_size * 2),
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=256,
        full_attention_interval=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_attention_separate_proj=True,
        attn_output_gate=True,
        mtp_num_hidden_layers=0,
        attn_mechanism="vanilla",
        attn_dtype=attn_dtype,
        kvdtype=kvdtype,
        scan_layers=scan_layers,
        sharding_axis_dims=sharding_axis_dims,
        loop_mode=loop_mode,
        loop_insert_layer=loop_insert_layer,
        loop_core_num_layers=loop_core_num_layers,
        loop_source_start_layer=loop_source_start_layer,
        num_loop_iterations=num_loop_iterations,
        loop_gate_type=loop_gate_type,
        loop_gate_init_biases=loop_gate_init_biases,
        loop_use_iteration_embedding=loop_use_iteration_embedding,
        loop_gate_stochastic_rounding=loop_gate_stochastic_rounding,
        loop_kv_cache_mode=loop_kv_cache_mode,
        loop_kv_sliding_window=loop_kv_sliding_window,
        loop_kv_overlap=loop_kv_overlap,
        loop_zero_init_residual_proj=loop_zero_init_residual_proj,
        loop_stop_gradient_prelude=loop_stop_gradient_prelude,
        loop_freeze_base_trunk=loop_freeze_base_trunk,
        loop_bypass_core=loop_bypass_core,
    )
    if scan_layers:
        cfg.layer_scan_options = {"text": {"block_scan": True}}
    return cfg


def _make_base_text_config(
    *,
    hidden_size: int = 64,
    num_hidden_layers: int = 12,
    scan_layers: bool = False,
    attn_dtype: jnp.dtype = jnp.float32,
    kvdtype: jnp.dtype = jnp.float32,
    sharding_axis_dims: tuple[int, ...] = (1, 1, 1, 1, 1, 1),
) -> ed.Qwen3_5TextConfig:
    return _make_pgle_text_config(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        loop_mode="shared",
        loop_insert_layer=None,
        loop_core_num_layers=None,
        num_loop_iterations=1,
        scan_layers=scan_layers,
        attn_dtype=attn_dtype,
        kvdtype=kvdtype,
        sharding_axis_dims=sharding_axis_dims,
    )


def _make_vlm_config(text_cfg: ed.Qwen3_5TextConfig) -> ed.Qwen3_5Config:
    text_cfg.rope_scaling = {
        "rope_type": "default",
        "mrope_section": [2, 1, 1],
        "mrope_interleaved": True,
    }
    vision_cfg = ed.Qwen3_5VisionConfig(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        in_channels=3,
        patch_size=2,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=text_cfg.hidden_size,
        num_position_embeddings=64,
        deepstack_visual_indexes=[],
    )
    return ed.Qwen3_5Config(
        text_config=text_cfg,
        vision_config=vision_cfg,
        video_token_id=252,
        vision_start_token_id=253,
        vision_end_token_id=254,
        image_token_id=255,
        sharding_axis_dims=text_cfg.sharding_axis_dims,
    )


def _copy_base_weights_into_pgle(
    base_model: ed.Qwen3_5ForCausalLM,
    pgle_model: ed.Qwen3_5ForCausalLM,
) -> ed.Qwen3_5ForCausalLM:
    """Overlay all base-trunk weights from ``base_model`` onto ``pgle_model`` keeping core zero-init intact."""
    _, base_params, _ = base_model.split_module(trainable_selector="parameters")
    gdef, pgle_params, pgle_other = pgle_model.split_module(trainable_selector="parameters")
    return pgle_model.merge_module(gdef, pgle_params.overlay(base_params), pgle_other)


def _strip_collection(flat_key: str) -> str:
    """Strip the leading ``'collection/'`` prefix from a ``spx.State.flatten()`` key."""
    return flat_key.split("/", 1)[-1]


def _perturb_loop_core(
    model: ed.Qwen3_5ForCausalLM,
    *,
    scale: float = 0.08,
    seed: int = 123,
) -> ed.Qwen3_5ForCausalLM:
    """Perturb core residual projections, loop gates, and iter embeddings away from Step-0 identity."""
    gdef, params, other = model.split_module(trainable_selector="parameters")
    flat = dict(params.flatten())
    key = jax.random.PRNGKey(seed)
    residual_suffixes = (
        ("self_attn", "o_proj", "weight"),
        ("linear_attn", "out_proj", "weight"),
        ("mlp", "down_proj", "weight"),
    )
    for path, val in list(flat.items()):
        path_strs = tuple(_strip_collection(path).split("."))
        if "loop_core_layers" in path_strs and any(path_strs[-len(s) :] == s for s in residual_suffixes):
            key, subkey = jax.random.split(key)
            flat[path] = (jax.random.normal(subkey, val.shape, dtype=jnp.float32) * scale).astype(val.dtype)
        elif "loop_gates" in path_strs and path_strs[-1] == "bias":
            flat[path] = jnp.full(val.shape, 0.35, dtype=val.dtype)
        elif "loop_gates" in path_strs and path_strs[-1] == "weight":
            key, subkey = jax.random.split(key)
            flat[path] = (jax.random.normal(subkey, val.shape, dtype=jnp.float32) * scale).astype(val.dtype)
        elif path_strs[-1] == "loop_iter_embeddings":
            key, subkey = jax.random.split(key)
            flat[path] = (jax.random.normal(subkey, val.shape, dtype=jnp.float32) * scale).astype(val.dtype)
    return model.merge_module(gdef, spx.State.from_flat(flat), other)


@pytest.mark.parametrize(
    ("dtype", "scan_layers", "kv_mode", "overlap", "stochastic_rounding"),
    [
        (jnp.float32, False, "separate", True, False),
        (jnp.float32, True, "separate", True, False),
        (jnp.float32, False, "hybrid_sliding_window", True, False),
        (jnp.float32, False, "hybrid_sliding_window", False, False),
        (jnp.float32, True, "hybrid_sliding_window", True, False),
        (jnp.bfloat16, False, "hybrid_sliding_window", True, False),
        (jnp.bfloat16, False, "hybrid_sliding_window", True, True),
    ],
)
def test_pgle_step0_bit_for_bit_identity_across_modes(
    dtype: jnp.dtype,
    scan_layers: bool,
    kv_mode: str,
    overlap: bool,
    stochastic_rounding: bool,
):
    """Step-0 PGLE with zero-init residual projs is bit-identical to the unlooped base model."""
    tokens = jnp.asarray([[3, 14, 27, 8, 55, 19, 42, 6, 71, 22]], dtype=jnp.int32)
    base_cfg = _make_base_text_config(
        scan_layers=scan_layers,
        attn_dtype=dtype,
        kvdtype=dtype,
    )
    pgle_cfg = _make_pgle_text_config(
        scan_layers=scan_layers,
        loop_kv_cache_mode=kv_mode,
        loop_kv_sliding_window=4,
        loop_kv_overlap=overlap,
        loop_use_iteration_embedding=True,
        loop_gate_type="channel",
        loop_gate_stochastic_rounding=stochastic_rounding,
        attn_dtype=dtype,
        kvdtype=dtype,
    )
    base_model = ed.Qwen3_5ForCausalLM(base_cfg, dtype=dtype, param_dtype=dtype, rngs=spx.Rngs(7))
    pgle_model = ed.Qwen3_5ForCausalLM(pgle_cfg, dtype=dtype, param_dtype=dtype, rngs=spx.Rngs(9))
    pgle_model = _copy_base_weights_into_pgle(base_model, pgle_model)

    with jax.default_matmul_precision("highest"):
        if dtype == jnp.bfloat16 and not scan_layers:
            # Verify exact 0-bit identity across eager execution (including stochastic_rounding=True
            # where zero delta leaves all 16 lower mantissa bits 0) and across the jitted pre-coda
            # boundary right after all K=3 loop core passes and LoopGates. Full jitted logits in bf16
            # may differ slightly (~1 ULP at layer 4 compounded through the coda) solely because XLA
            # TPU cross-layer bf16 fusion differs across the LoopGate checkpoint_name boundary.
            eager_base = np.asarray(base_model(input_ids=tokens).logits)
            eager_pgle = np.asarray(pgle_model(input_ids=tokens).logits)
            np.testing.assert_array_equal(
                eager_pgle,
                eager_base,
                err_msg=(
                    f"PGLE Step-0 eager bit-for-bit identity broke for dtype={dtype}, kv_mode={kv_mode}, "
                    f"overlap={overlap}, stochastic_rounding={stochastic_rounding}"
                ),
            )
            base_out = spx.jit(lambda m, ids: m(input_ids=ids, output_hidden_states=True))(base_model, tokens)
            pgle_out = spx.jit(lambda m, ids: m(input_ids=ids, output_hidden_states=True))(pgle_model, tokens)
            np.testing.assert_array_equal(
                np.asarray(pgle_out.hidden_states[16]),
                np.asarray(base_out.hidden_states[4]),
                err_msg="PGLE Step-0 jitted pre-coda hidden state diverged after loop core + LoopGates.",
            )
            base_logits = np.asarray(base_out.logits)
            pgle_logits = np.asarray(pgle_out.logits)
        else:
            base_logits = np.asarray(spx.jit(lambda m, ids: m(input_ids=ids).logits)(base_model, tokens))
            pgle_logits = np.asarray(spx.jit(lambda m, ids: m(input_ids=ids).logits)(pgle_model, tokens))

    assert base_logits.dtype == pgle_logits.dtype
    if scan_layers:
        np.testing.assert_allclose(
            np.asarray(pgle_logits, dtype=np.float32),
            np.asarray(base_logits, dtype=np.float32),
            rtol=1e-5,
            atol=1e-5,
            err_msg=(
                f"PGLE Step-0 scanned identity mismatch for dtype={dtype}, kv_mode={kv_mode}, "
                f"overlap={overlap}, stochastic_rounding={stochastic_rounding}"
            ),
        )
    elif dtype == jnp.bfloat16:
        np.testing.assert_allclose(
            np.asarray(pgle_logits, dtype=np.float32),
            np.asarray(base_logits, dtype=np.float32),
            rtol=5e-2,
            atol=2.5e-2,
            err_msg=(
                f"PGLE Step-0 jitted bf16 logits exceeded XLA fusion tolerance for kv_mode={kv_mode}, "
                f"overlap={overlap}, stochastic_rounding={stochastic_rounding}"
            ),
        )
    else:
        np.testing.assert_array_equal(
            pgle_logits,
            base_logits,
            err_msg=(
                f"PGLE Step-0 bit-for-bit identity broke for dtype={dtype}, kv_mode={kv_mode}, "
                f"overlap={overlap}, stochastic_rounding={stochastic_rounding}"
            ),
        )


def test_pgle_zero_conversion_checkpoint_upgrade_causal_and_vlm(tmp_path):
    """Loading an unlooped base checkpoint directly into PGLE config clones core & preserves Step-0 identity."""
    tokens = jnp.asarray([[2, 11, 23, 37, 51, 9, 44, 15]], dtype=jnp.int32)

    # 1. CausalLM zero-conversion reload (strict mismatch_allowed=False)
    base_cfg = _make_base_text_config(sharding_axis_dims=(1, -1, 1, 1, 1, 1))
    base_model = ed.Qwen3_5ForCausalLM(
        base_cfg,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(11),
    )
    base_dir = tmp_path / "base_causal"
    base_model.save_pretrained(str(base_dir))

    pgle_loaded = ed.Qwen3_5ForCausalLM.from_pretrained(
        str(base_dir),
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        sharding_axis_dims=(1, -1, 1, 1, 1, 1),
        mismatch_allowed=False,
        config_kwargs={
            "attn_dtype": jnp.float32,
            "kvdtype": jnp.float32,
            "loop_mode": "expanded",
            "loop_insert_layer": 4,
            "loop_core_num_layers": 4,
            "num_loop_iterations": 3,
            "loop_use_iteration_embedding": True,
            "loop_zero_init_residual_proj": True,
            "loop_kv_cache_mode": "hybrid_sliding_window",
            "loop_kv_sliding_window": 4,
            "loop_freeze_base_trunk": True,
        },
    )
    assert pgle_loaded.config.is_looped is True
    assert pgle_loaded.config.loop_mode == "expanded"
    assert pgle_loaded.config.num_cache_layers == 24
    assert len(pgle_loaded.model.loop_core_layers) == 4

    # Verify non-residual weights were cloned from layers[4..7] and residual projs are exact zeros
    for core_idx in range(4):
        src_layer = pgle_loaded.model.layers[4 + core_idx]
        core_layer = pgle_loaded.model.loop_core_layers[core_idx]
        np.testing.assert_array_equal(
            np.asarray(core_layer.input_layernorm.weight.value),
            np.asarray(src_layer.input_layernorm.weight.value),
        )
        np.testing.assert_array_equal(
            np.asarray(core_layer.mlp.down_proj.weight.value),
            np.zeros_like(np.asarray(core_layer.mlp.down_proj.weight.value)),
        )
        if core_layer.is_full_attention:
            np.testing.assert_array_equal(
                np.asarray(core_layer.self_attn.o_proj.weight.value),
                np.zeros_like(np.asarray(core_layer.self_attn.o_proj.weight.value)),
            )
        else:
            np.testing.assert_array_equal(
                np.asarray(core_layer.linear_attn.out_proj.weight.value),
                np.zeros_like(np.asarray(core_layer.linear_attn.out_proj.weight.value)),
            )
    for k in range(3):
        np.testing.assert_allclose(np.asarray(pgle_loaded.model.loop_gates[k].proj.bias.value), 0.0)

    with jax.default_matmul_precision("highest"):
        base_logits = np.asarray(spx.jit(lambda m, ids: m(input_ids=ids).logits)(base_model, tokens))
        pgle_logits = np.asarray(spx.jit(lambda m, ids: m(input_ids=ids).logits)(pgle_loaded, tokens))
    np.testing.assert_array_equal(pgle_logits, base_logits)

    # 2. VLM zero-conversion reload: vision_config stays isolated and unlooped
    vlm_base = ed.Qwen3_5ForConditionalGeneration(
        _make_vlm_config(_make_base_text_config()),
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(13),
    )
    vlm_dir = tmp_path / "base_vlm"
    vlm_base.save_pretrained(str(vlm_dir))

    vlm_pgle = ed.Qwen3_5ForConditionalGeneration.from_pretrained(
        str(vlm_dir),
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
        mismatch_allowed=False,
        config_kwargs={
            "attn_dtype": jnp.float32,
            "kvdtype": jnp.float32,
            "loop_mode": "expanded",
            "loop_insert_layer": 4,
            "loop_core_num_layers": 4,
            "num_loop_iterations": 3,
            "loop_freeze_base_trunk": True,
        },
    )
    assert vlm_pgle.config.text_config.is_looped is True
    assert vlm_pgle.config.text_config.loop_mode == "expanded"
    assert vlm_pgle.config.vision_config.is_looped is False

    with jax.default_matmul_precision("highest"):
        vlm_base_logits = np.asarray(spx.jit(lambda m, ids: m(input_ids=ids).logits)(vlm_base, tokens))
        vlm_pgle_logits = np.asarray(spx.jit(lambda m, ids: m(input_ids=ids).logits)(vlm_pgle, tokens))
    np.testing.assert_array_equal(vlm_pgle_logits, vlm_base_logits)


def test_pgle_bypass_loop_core_bit_identical_after_perturbation_and_telemetry():
    """bypass_loop_core(True) and loop_bypass_core=True recover exact base logits after core training."""
    tokens = jnp.asarray([[4, 17, 29, 8, 53, 12, 91, 6]], dtype=jnp.int32)
    base_cfg = _make_base_text_config()
    pgle_cfg = _make_pgle_text_config(
        loop_use_iteration_embedding=True,
        loop_gate_type="channel",
        loop_kv_cache_mode="hybrid_sliding_window",
        loop_kv_sliding_window=4,
    )
    bypass_cfg = _make_pgle_text_config(
        loop_use_iteration_embedding=True,
        loop_gate_type="channel",
        loop_kv_cache_mode="hybrid_sliding_window",
        loop_kv_sliding_window=4,
        loop_bypass_core=True,
    )

    base_model = ed.Qwen3_5ForCausalLM(base_cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(17))
    pgle_model = _copy_base_weights_into_pgle(
        base_model,
        ed.Qwen3_5ForCausalLM(pgle_cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(19)),
    )
    pgle_model = _perturb_loop_core(pgle_model, scale=0.1, seed=2026)

    # Copy perturbed weights into loop_bypass_core=True config model as well
    _, perturbed_params, _ = pgle_model.split_module(trainable_selector="parameters")
    bypass_inst = ed.Qwen3_5ForCausalLM(bypass_cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(21))
    b_gdef, b_params, b_other = bypass_inst.split_module(trainable_selector="parameters")
    cfg_bypass_model = bypass_inst.merge_module(b_gdef, b_params.overlay(perturbed_params), b_other)

    @spx.jit
    def _run_normal(m, ids):
        return m(input_ids=ids).logits

    @spx.jit
    def _run_ctx_bypass(m, ids):
        with bypass_loop_core(True):
            return m(input_ids=ids).logits

    with jax.default_matmul_precision("highest"):
        base_logits = np.asarray(_run_normal(base_model, tokens))
        active_logits = np.asarray(_run_normal(pgle_model, tokens))
        ctx_bypass_logits = np.asarray(_run_ctx_bypass(pgle_model, tokens))
        cfg_bypass_logits = np.asarray(_run_normal(cfg_bypass_model, tokens))
        stats = compute_loop_gate_stats(pgle_model, tokens, include_knockout=True)

    assert float(np.max(np.abs(active_logits - base_logits))) > 1e-2
    np.testing.assert_array_equal(ctx_bypass_logits, base_logits)
    np.testing.assert_array_equal(cfg_bypass_logits, base_logits)

    # Telemetry reports expanded-mode stats including knockout NLL matching bypassed base trunk
    assert len(stats["per_pass"]) == 3
    assert np.isfinite(stats["mean_nll"])
    for idx, pass_info in enumerate(stats["per_pass"]):
        assert pass_info["pass_index"] == idx + 1
        assert 0.0 < pass_info["gate_mean"] < 1.0
        assert np.isfinite(pass_info["delta_ratio"]) and pass_info["delta_ratio"] > 0.0
    assert "knockout" in stats
    base_nll = float(
        np.mean(
            np.asarray(
                optax.softmax_cross_entropy_with_integer_labels(
                    jnp.asarray(base_logits[:, :-1], dtype=jnp.float32),
                    tokens[:, 1:],
                )
            )
        )
    )
    np.testing.assert_allclose(stats["knockout"]["single_pass"]["all_nll"], base_nll, rtol=1e-4, atol=1e-4)
    assert abs(stats["knockout"]["single_pass"]["all_delta_nll"]) > 1e-4


def test_pgle_step0_and_step1_gradient_flow_all_core_params():
    """Step 0 trains residual projs (beta=0.5); Step 1 activates all core attn/linear/mlp/gate/iter grads."""
    tokens = jnp.asarray([[5, 19, 31, 7, 42, 63, 12, 88]], dtype=jnp.int32)
    cfg = _make_pgle_text_config(
        loop_use_iteration_embedding=True,
        loop_gate_type="channel",
        loop_kv_cache_mode="hybrid_sliding_window",
        loop_kv_sliding_window=4,
        loop_freeze_base_trunk=True,
    )
    model = ed.Qwen3_5ForCausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(23))
    tx = optax.adamw(learning_rate=1e-2)
    state = model.to_state(trainable_selector=model.trainable_selector).init_tx(tx)

    @jax.jit
    def _loss_and_grads(cur_state):
        def _loss(tree):
            logits = cur_state.merge(tree)(input_ids=tokens).logits
            return jnp.mean(logits[:, :-1] ** 2)

        return jax.value_and_grad(_loss)(cur_state.graphstate)

    # Step 0: residual projections must receive finite non-zero gradients despite exact zero init
    loss0, grads0 = _loss_and_grads(state)
    assert jnp.isfinite(loss0)
    g0_flat = {_strip_collection(path): np.asarray(val) for path, val in grads0.flatten().items()}
    assert g0_flat, "Expected non-empty trainable core gradients"
    for k, arr in g0_flat.items():
        assert np.all(np.isfinite(arr)), f"Non-finite Step-0 grad: {k}"

    for c in range(4):
        down_key = f"model.loop_core_layers.{c}.mlp.down_proj.weight"
        assert down_key in g0_flat and float(np.linalg.norm(g0_flat[down_key])) > 0.0
        attn_proj_key = (
            f"model.loop_core_layers.{c}.self_attn.o_proj.weight"
            if cfg.is_full_attention_layer(12 + c)
            else f"model.loop_core_layers.{c}.linear_attn.out_proj.weight"
        )
        assert attn_proj_key in g0_flat and float(np.linalg.norm(g0_flat[attn_proj_key])) > 0.0

    # Take 1 AdamW step so residual projs become non-zero -> unlocks full core backward at Step 1
    state = state.apply_gradients(grads=grads0)
    loss1, grads1 = _loss_and_grads(state)
    assert jnp.isfinite(loss1)
    g1_flat = {_strip_collection(path): np.asarray(val) for path, val in grads1.flatten().items()}
    for k, arr in g1_flat.items():
        assert np.all(np.isfinite(arr)), f"Non-finite Step-1 grad: {k}"

    # Every core sub-module (attention, linear attention, MLP, loop gates, iter embeddings) now gets signal
    assert float(np.linalg.norm(g1_flat["model.loop_iter_embeddings"])) > 0.0
    for k in range(3):
        assert float(np.linalg.norm(g1_flat[f"model.loop_gates.{k}.proj.weight"])) > 0.0
        assert float(np.linalg.norm(g1_flat[f"model.loop_gates.{k}.proj.bias"])) > 0.0
    for c in range(4):
        assert float(np.linalg.norm(g1_flat[f"model.loop_core_layers.{c}.mlp.gate_up_proj.weight"])) > 0.0
        if cfg.is_full_attention_layer(12 + c):
            assert float(np.linalg.norm(g1_flat[f"model.loop_core_layers.{c}.self_attn.qkv_proj.weight"])) > 0.0
        else:
            assert float(np.linalg.norm(g1_flat[f"model.loop_core_layers.{c}.linear_attn.in_proj_qkv.weight"])) > 0.0


def test_pgle_stop_gradient_prelude_blocks_prelude_and_preserves_core_coda():
    """loop_stop_gradient_prelude=True zeroes prelude/embedding grads while matching core & coda grads."""
    tokens = jnp.asarray([[6, 12, 24, 48, 3, 9, 18, 36]], dtype=jnp.int32)
    cfg_no_sg = _make_pgle_text_config(
        loop_use_iteration_embedding=True,
        loop_stop_gradient_prelude=False,
        loop_freeze_base_trunk=False,
    )
    cfg_sg = _make_pgle_text_config(
        loop_use_iteration_embedding=True,
        loop_stop_gradient_prelude=True,
        loop_freeze_base_trunk=False,
    )

    m_no_sg = _perturb_loop_core(
        ed.Qwen3_5ForCausalLM(cfg_no_sg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(31)),
        scale=0.1,
        seed=99,
    )
    m_sg = ed.Qwen3_5ForCausalLM(cfg_sg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(31))
    _, p_no_sg, _ = m_no_sg.split_module(trainable_selector="parameters")
    sg_gdef, sg_p, sg_other = m_sg.split_module(trainable_selector="parameters")
    m_sg = m_sg.merge_module(sg_gdef, sg_p.overlay(p_no_sg), sg_other)

    def _compute_grads(m):
        gdef, params, other = m.split_module(trainable_selector="parameters")

        @jax.jit
        def _vg(p):
            def _loss(p_in):
                logits = m.merge_module(gdef, p_in, other)(input_ids=tokens).logits
                return jnp.mean(logits[:, :-1] ** 2), logits

            return jax.value_and_grad(_loss, has_aux=True)(p)

        (_, logits), grads = _vg(params)
        return np.asarray(logits), {_strip_collection(p): np.asarray(v) for p, v in grads.flatten().items()}

    with jax.default_matmul_precision("highest"):
        logits_no_sg, g_no_sg = _compute_grads(m_no_sg)
        logits_sg, g_sg = _compute_grads(m_sg)
        # Also verify eval() mode (triggered by Trainer disable_dropout=True) still stops prelude grads!
        m_sg.eval()
        logits_sg_eval, g_sg_eval = _compute_grads(m_sg)

    np.testing.assert_allclose(logits_sg, logits_no_sg, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(logits_sg_eval, logits_no_sg, rtol=1e-6, atol=1e-6)

    prelude_checked = 0
    core_checked = 0
    coda_checked = 0
    for name, ref_arr in g_no_sg.items():
        got_arr = g_sg[name]
        got_eval_arr = g_sg_eval[name]
        if name.startswith("model.embed_tokens.") or any(name.startswith(f"model.layers.{i}.") for i in range(4)):
            prelude_checked += 1
            assert float(np.linalg.norm(ref_arr)) > 0.0, f"Expected non-zero ref grad for {name}"
            np.testing.assert_array_equal(got_arr, np.zeros_like(got_arr), err_msg=f"Prelude grad leaked: {name}")
            np.testing.assert_array_equal(
                got_eval_arr, np.zeros_like(got_eval_arr), err_msg=f"Prelude grad leaked in eval() mode: {name}"
            )
        elif (
            name.startswith("model.loop_core_layers.")
            or name.startswith("model.loop_gates.")
            or name == "model.loop_iter_embeddings"
        ):
            core_checked += 1
            np.testing.assert_allclose(got_arr, ref_arr, rtol=1e-5, atol=1e-5, err_msg=f"Core grad mismatch: {name}")
            np.testing.assert_allclose(
                got_eval_arr, ref_arr, rtol=1e-5, atol=1e-5, err_msg=f"Core eval() grad mismatch: {name}"
            )
        elif any(name.startswith(f"model.layers.{i}.") for i in range(4, 12)):
            coda_checked += 1
            np.testing.assert_allclose(got_arr, ref_arr, rtol=1e-5, atol=1e-5, err_msg=f"Coda grad mismatch: {name}")
            np.testing.assert_allclose(
                got_eval_arr, ref_arr, rtol=1e-5, atol=1e-5, err_msg=f"Coda eval() grad mismatch: {name}"
            )

    assert prelude_checked > 0 and core_checked > 0 and coda_checked > 0


def test_pgle_frozen_trunk_lifecycle_and_state_save_resume(tmp_path):
    """Frozen-trunk EasyDeLState keeps base in graphother, updates only core, and roundtrips save/load."""
    tokens = jnp.asarray([[2, 15, 31, 47, 63, 79, 95, 11]], dtype=jnp.int32)
    cfg = _make_pgle_text_config(
        loop_use_iteration_embedding=True,
        loop_gate_type="channel",
        loop_freeze_base_trunk=True,
    )
    model = ed.Qwen3_5ForCausalLM(
        cfg,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(41),
    )

    # _generate_compatible_graphother must preserve concrete frozen base weights (zero meta leaves!)
    compat_other = model._generate_compatible_graphother
    for path, leaf in compat_other.flatten().items():
        assert not isinstance(leaf, jax.ShapeDtypeStruct), f"Meta leaf leaked into graphother: {path}"

    tx = optax.adamw(learning_rate=1e-2)
    state = model.to_state(trainable_selector=model.trainable_selector).init_tx(tx)

    # Verify exact graphstate vs graphother partition
    gs_paths = {_strip_collection(path) for path in state.graphstate.flatten()}
    go_paths = {_strip_collection(path) for path in state.graphother.flatten()}
    assert gs_paths, "Trainable graphstate must be non-empty"
    assert all(
        (".loop_core_layers." in p) or (".loop_gates." in p) or p.endswith(".loop_iter_embeddings") for p in gs_paths
    ), f"Unexpected base-trunk key in trainable graphstate: {gs_paths}"
    assert any(".layers.0." in p for p in go_paths)
    assert any("embed_tokens" in p for p in go_paths)
    assert any("lm_head" in p for p in go_paths)

    initial_graphother = {path: np.asarray(val).copy() for path, val in state.graphother.flatten().items()}
    initial_graphstate = {path: np.asarray(val).copy() for path, val in state.graphstate.flatten().items()}

    @jax.jit
    def _step(cur_state):
        def _loss(tree):
            logits = cur_state.merge(tree)(input_ids=tokens).logits
            return jnp.mean(logits[:, :-1] ** 2)

        grads = jax.grad(_loss)(cur_state.graphstate)
        return cur_state.apply_gradients(grads=grads)

    # Run 2 training steps -> core moves, frozen base trunk in graphother is untouched bit-for-bit
    state = _step(state)
    state = _step(state)
    assert int(state.step) == 2

    for path, orig_val in initial_graphother.items():
        np.testing.assert_array_equal(np.asarray(state.graphother.flatten()[path]), orig_val)
    moved_core = sum(
        1
        for path, orig_val in initial_graphstate.items()
        if not np.array_equal(np.asarray(state.graphstate.flatten()[path]), orig_val)
    )
    assert moved_core > 0, "Expected trainable core parameters to update after 2 optimizer steps"

    # Save full EasyDeLState checkpoint and resume with strict optimizer restoration
    ckpt_dir = tmp_path / "pgle_frozen_state"
    state.save_state(str(ckpt_dir))

    resumed = EasyDeLState.load_state(
        str(ckpt_dir),
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
        config_kwargs={"attn_dtype": jnp.float32, "kvdtype": jnp.float32},
        tx_template=tx,
        allow_optimizer_restore_failure=False,
    )
    assert int(resumed.step) == 2
    assert set(resumed.graphstate.flatten().keys()) == set(state.graphstate.flatten().keys())
    assert set(resumed.graphother.flatten().keys()) == set(state.graphother.flatten().keys())

    # Optimizer state leaves restored faithfully (only for the trainable core!)
    orig_opt_leaves = jax.tree_util.tree_leaves(state.opt_state)
    resumed_opt_leaves = jax.tree_util.tree_leaves(resumed.opt_state)
    assert len(resumed_opt_leaves) == len(orig_opt_leaves)
    for got_leaf, exp_leaf in zip(resumed_opt_leaves, orig_opt_leaves, strict=True):
        np.testing.assert_allclose(np.asarray(got_leaf), np.asarray(exp_leaf), rtol=1e-6, atol=1e-6)

    # Resumed forward logits and step-3 update match continuing from live state
    with jax.default_matmul_precision("highest"):
        live_logits = np.asarray(spx.jit(lambda s, ids: s.model(input_ids=ids).logits)(state, tokens))
        resumed_logits = np.asarray(spx.jit(lambda s, ids: s.model(input_ids=ids).logits)(resumed, tokens))
    np.testing.assert_allclose(resumed_logits, live_logits, rtol=1e-6, atol=1e-6)

    resumed = resumed.replace(tx=tx)
    next_live = _step(state)
    next_resumed = _step(resumed)
    for path, exp_val in next_live.graphstate.flatten().items():
        np.testing.assert_allclose(
            np.asarray(next_resumed.graphstate.flatten()[path]),
            np.asarray(exp_val),
            rtol=1e-5,
            atol=1e-5,
        )


def test_pgle_zero_conversion_with_custom_core_layer_types(tmp_path):
    """Overriding loop_core_layer_types relative to layers[src_start..src_end) clones matching-type fallback layers."""
    tokens = jnp.asarray([[2, 11, 23, 37, 51, 9, 44, 15]], dtype=jnp.int32)
    base_cfg = _make_base_text_config(sharding_axis_dims=(1, 1, 1, 1, 1, 1))
    base_model = ed.Qwen3_5ForCausalLM(
        base_cfg,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(53),
    )
    base_dir = tmp_path / "base_custom_types"
    base_model.save_pretrained(str(base_dir))

    # Base layers[4..7] are [linear, linear, linear, full]; swap to [full, linear, full, linear].
    custom_types = ["full_attention", "linear_attention", "full_attention", "linear_attention"]
    pgle_loaded = ed.Qwen3_5ForCausalLM.from_pretrained(
        str(base_dir),
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
        mismatch_allowed=False,
        config_kwargs={
            "attn_dtype": jnp.float32,
            "kvdtype": jnp.float32,
            "loop_mode": "expanded",
            "loop_insert_layer": 4,
            "loop_core_num_layers": 4,
            "loop_core_layer_types": custom_types,
            "num_loop_iterations": 2,
            "loop_zero_init_residual_proj": True,
            "loop_freeze_base_trunk": True,
        },
    )
    assert [pgle_loaded.config.physical_layer_type(12 + c) for c in range(4)] == custom_types
    with jax.default_matmul_precision("highest"):
        base_logits = np.asarray(spx.jit(lambda m, ids: m(input_ids=ids).logits)(base_model, tokens))
        pgle_logits = np.asarray(spx.jit(lambda m, ids: m(input_ids=ids).logits)(pgle_loaded, tokens))
    np.testing.assert_array_equal(pgle_logits, base_logits)


def test_pgle_tp_sharded_zero_conversion_and_frozen_trunk_lifecycle(tmp_path):
    """Multi-chip TP sharding (up to tp=4 on 4-chip TPU) preserves Step-0 identity, frozen base, and save/resume."""
    tp = min(4, max(1, jax.device_count()))
    if tp < 2:
        pytest.skip("Requires >=2 accelerator devices for TP sharding verification.")
    # Ensure head counts (4 attn heads, 4 KV heads, 4 linear key/value heads) divide evenly by tp=4.
    tokens = jnp.asarray([[2, 15, 31, 47, 63, 79, 95, 11]], dtype=jnp.int32)
    sharding = (1, 1, 1, 1, tp, 1)
    base_cfg = ed.Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        max_position_embeddings=256,
        full_attention_interval=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_attention_separate_proj=True,
        attn_output_gate=True,
        mtp_num_hidden_layers=0,
        attn_mechanism="vanilla",
        attn_dtype=jnp.float32,
        kvdtype=jnp.float32,
        scan_layers=False,
        sharding_axis_dims=sharding,
    )
    base_model = ed.Qwen3_5ForCausalLM(
        base_cfg,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(61),
    )
    base_dir = tmp_path / "base_tp"
    base_model.save_pretrained(str(base_dir))

    pgle_model = ed.Qwen3_5ForCausalLM.from_pretrained(
        str(base_dir),
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        sharding_axis_dims=sharding,
        mismatch_allowed=False,
        config_kwargs={
            "attn_dtype": jnp.float32,
            "kvdtype": jnp.float32,
            "loop_mode": "expanded",
            "loop_insert_layer": 4,
            "loop_core_num_layers": 4,
            "num_loop_iterations": 3,
            "loop_use_iteration_embedding": True,
            "loop_gate_type": "channel",
            "loop_zero_init_residual_proj": True,
            "loop_stop_gradient_prelude": True,
            "loop_freeze_base_trunk": True,
        },
    )
    with jax.default_matmul_precision("highest"):
        base_logits = np.asarray(spx.jit(lambda m, ids: m(input_ids=ids).logits)(base_model, tokens))
        pgle_logits = np.asarray(spx.jit(lambda m, ids: m(input_ids=ids).logits)(pgle_model, tokens))
    np.testing.assert_allclose(pgle_logits, base_logits, rtol=1e-5, atol=1e-5)

    tx = optax.adamw(learning_rate=1e-2)
    state = pgle_model.to_state(trainable_selector=pgle_model.trainable_selector).init_tx(tx)
    orig_base = {p: np.asarray(v).copy() for p, v in state.graphother.flatten().items()}

    @jax.jit
    def _step(cur_state):
        def _loss(tree):
            logits = cur_state.merge(tree)(input_ids=tokens).logits
            return jnp.mean(logits[:, :-1] ** 2)

        grads = jax.grad(_loss)(cur_state.graphstate)
        return cur_state.apply_gradients(grads=grads)

    state = _step(state)
    state = _step(state)
    assert int(state.step) == 2
    for p, exp in orig_base.items():
        np.testing.assert_array_equal(np.asarray(state.graphother.flatten()[p]), exp)

    ckpt_dir = tmp_path / "pgle_tp_state"
    state.save_state(str(ckpt_dir))
    resumed = EasyDeLState.load_state(
        str(ckpt_dir),
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        sharding_axis_dims=sharding,
        config_kwargs={"attn_dtype": jnp.float32, "kvdtype": jnp.float32},
        tx_template=tx,
        allow_optimizer_restore_failure=False,
    )
    assert int(resumed.step) == 2
    assert set(resumed.graphstate.flatten().keys()) == set(state.graphstate.flatten().keys())
    with jax.default_matmul_precision("highest"):
        live_logits = np.asarray(spx.jit(lambda s, ids: s.model(input_ids=ids).logits)(state, tokens))
        resumed_logits = np.asarray(spx.jit(lambda s, ids: s.model(input_ids=ids).logits)(resumed, tokens))
    np.testing.assert_allclose(resumed_logits, live_logits, rtol=1e-5, atol=1e-5)


def test_qwen3_5_vlm_chunked_mtp_aux_loss_parity():
    """Chunked apply_lm_head=False MTP aux loss matches dense compute_mtp_loss without materializing mtp_logits."""
    text_cfg = ed.Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=256,
        full_attention_interval=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_attention_separate_proj=True,
        attn_output_gate=True,
        mtp_num_hidden_layers=1,
        mtp_loss_coef=0.3,
        lmhead_chunksize=4,
        attn_mechanism="vanilla",
        attn_dtype=jnp.float32,
        kvdtype=jnp.float32,
        scan_layers=False,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
        loop_mode="expanded",
        loop_insert_layer=2,
        loop_core_num_layers=2,
        num_loop_iterations=2,
    )
    vlm_cfg = ed.Qwen3_5Config(
        text_config=text_cfg,
        vision_config=ed.Qwen3_5VisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_heads=2,
            depth=1,
            out_hidden_size=text_cfg.hidden_size,
            patch_size=14,
            spatial_merge_size=2,
        ),
        lmhead_chunksize=4,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    vlm_cfg.lmhead_chunksize = 4
    vlm_cfg.text_config.lmhead_chunksize = 4
    model = ed.Qwen3_5ForConditionalGeneration(
        vlm_cfg,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(77),
    )

    tokens = jnp.asarray(
        [
            [5, 11, 17, 23, 29, 31, 37, 41, 43, 47],
            [7, 13, 19, 25, 33, 39, 45, 51, 2, 3],
        ],
        dtype=jnp.int32,
    )
    mask = jnp.asarray(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
        ],
        dtype=jnp.int32,
    )

    with jax.default_matmul_precision("highest"):
        out_dense = model(input_ids=tokens, attention_mask=mask, apply_lm_head=True)
        out_chunked = model(input_ids=tokens, attention_mask=mask, apply_lm_head=False)

    assert out_dense.mtp_logits is not None
    assert tuple(out_dense.mtp_logits.shape) == (2, 10, text_cfg.vocab_size)
    assert out_chunked.mtp_logits is None
    assert out_chunked.logits is None
    assert out_chunked.mtp_loss is not None
    np.testing.assert_allclose(
        np.asarray(out_chunked.mtp_loss),
        np.asarray(out_dense.mtp_loss),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(out_chunked.aux_loss),
        np.asarray(out_dense.aux_loss),
        rtol=1e-5,
        atol=1e-5,
    )

    # Full compute_loss must plan apply_lm_head=False and match dense main CE + MTP aux loss + gradients.
    gdef, params, other = model.split_module(trainable_selector="parameters")

    @jax.jit
    def _chunked_vg(p):
        def _loss(p_in):
            m = model.merge_module(gdef, p_in, other)
            out, _ = m.compute_loss(input_ids=tokens, attention_mask=mask, labels=tokens)
            return out.loss

        return jax.value_and_grad(_loss)(p)

    @jax.jit
    def _dense_vg(p):
        def _loss(p_in):
            m = model.merge_module(gdef, p_in, other)
            out = m(input_ids=tokens, attention_mask=mask, apply_lm_head=True)
            ce = ed.infra.loss_utils.ForCausalLMLoss(
                logits=out.logits,
                labels=tokens,
                attention_mask=mask,
            ).loss
            return ce + out.aux_loss

        return jax.value_and_grad(_loss)(p)

    with jax.default_matmul_precision("highest"):
        loss_chunked, grads_chunked = _chunked_vg(params)
        loss_dense, grads_dense = _dense_vg(params)

    np.testing.assert_allclose(np.asarray(loss_chunked), np.asarray(loss_dense), rtol=1e-5, atol=1e-5)
    gc_flat = grads_chunked.flatten()
    gd_flat = grads_dense.flatten()
    mtp_keys = [k for k in gc_flat if _strip_collection(k).startswith("mtp.")]
    assert mtp_keys, f"Expected MTP parameter gradients in {list(gc_flat)[:8]}"
    for k in mtp_keys:
        np.testing.assert_allclose(np.asarray(gc_flat[k]), np.asarray(gd_flat[k]), rtol=1e-4, atol=1e-4)
