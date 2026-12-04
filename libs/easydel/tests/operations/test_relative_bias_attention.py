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

"""EasyDeL RelativeBiasAttn operation adapter and Inkling 2 attention integration tests."""

from __future__ import annotations

import ast
from pathlib import Path

import jax
import jax.extend.core
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx
from easydel.operations import OperationMetadata, OperationRegistry, RelativeBiasAttn
from easydel.operations.requirements import CacheType, MetadataField
from ejkernel.types import MaskInfo
from spectrax import common_types


@pytest.mark.cpu_ok
def test_relative_bias_attn_registration_requirements_and_layering():
    """Pure-Python contract: registry entry, requirements, zero private ejkernel imports, zero decoder VANILLA."""
    assert OperationRegistry.get("relative_bias_attention") is RelativeBiasAttn
    assert RelativeBiasAttn.get_impl_name() == "relative_bias_attention"
    reqs = RelativeBiasAttn.get_requirements()
    assert reqs.metadata.required == MetadataField.basic()
    assert (reqs.cache.supported & CacheType.TRANSFORMER) == CacheType.TRANSFORMER
    assert (reqs.cache.supported & CacheType.HYBRID) == CacheType.HYBRID

    adapter_path = (
        Path(__file__).resolve().parents[2] / "easydel" / "operations" / "kernels" / "relative_bias_attention.py"
    )
    adapter_tree = ast.parse(adapter_path.read_text(encoding="utf-8"))
    for node in ast.walk(adapter_tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names]
            if isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
            for name in names:
                for forbidden in ("ejkernel.kernels", "_pallas", "_xla", "pallas"):
                    assert forbidden not in name, f"EasyDeL adapter must not import private kernel symbol {name!r}"

    inkling_path = Path(__file__).resolve().parents[2] / "easydel" / "modules" / "inkling2" / "modeling_inkling2.py"
    tree = ast.parse(inkling_path.read_text(encoding="utf-8"))
    found_base_attn = False
    found_resolver = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_resolve_inkling2_attn_impl":
            found_resolver = True
            resolver_src = ast.unparse(node)
            assert "AttentionMechanisms.VANILLA" not in resolver_src
            assert "relative_bias_attention" in resolver_src
            assert "relative_bias_ragged_page_attention" in resolver_src
        if isinstance(node, ast.ClassDef) and node.name == "_Inkling2BaseAttention":
            found_base_attn = True
            init_fn = next(
                (item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == "__init__"),
                None,
            )
            assert init_fn is not None
            init_src = ast.unparse(init_fn)
            assert "AttentionMechanisms.VANILLA" not in init_src
            assert "impl_decode = None" not in init_src
            assert "_resolve_inkling2_attn_impl" in init_src or "relative_bias_attention" in init_src
    assert found_base_attn
    assert found_resolver


def _tiny_inkling2_config(**overrides):
    from easydel.modules.inkling2 import Inkling2TextConfig

    defaults = dict(
        vocab_size=256,
        unpadded_vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        head_dim=32,
        swa_head_dim=32,
        d_rel=8,
        rel_extent=32,
        sliding_window_size=32,
        intermediate_size=64,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=2,
        local_layer_ids=[0, 1, 2],
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    defaults.update(overrides)
    return Inkling2TextConfig(**defaults)


@pytest.mark.parametrize("layer_idx,is_sliding", [(0, True), (3, False)])
def test_inkling2_attention_tiled_matches_vanilla_output_attentions_and_grads(layer_idx, is_sliding):
    """Inkling 2 sliding & full attention normal tiled path matches output_attentions=True vanilla path in fwd & bwd."""
    from easydel.modules.inkling2.modeling_inkling2 import Inkling2FullAttention, Inkling2SlidingAttention

    attn_cls = Inkling2SlidingAttention if is_sliding else Inkling2FullAttention
    cfg = _tiny_inkling2_config()
    attn = attn_cls(cfg, layer_idx=layer_idx, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(layer_idx + 1))

    rng = np.random.default_rng(120 + layer_idx)
    bsz, seq_len = 2, 64
    h = jnp.asarray(rng.standard_normal((bsz, seq_len, cfg.hidden_size)) * 0.2, jnp.float32)
    kh = jnp.asarray(rng.standard_normal((bsz, seq_len, cfg.hidden_size)) * 0.2, jnp.float32)
    vh = jnp.asarray(rng.standard_normal((bsz, seq_len, cfg.hidden_size)) * 0.2, jnp.float32)
    seg = np.zeros((bsz, seq_len), dtype=np.int32)
    seg[0, 32:] = 1
    seg[1, 48:] = -1
    mask_info = MaskInfo.from_segments(jnp.asarray(seg))
    pos_ids = mask_info.q_position_ids
    conv_mask = jnp.asarray(seg >= 0)
    seq_idx = jnp.asarray(seg)

    def _call(module, h_, kh_, vh_, output_attentions):
        if attn_cls is Inkling2SlidingAttention:
            return module(
                hidden_states=h_,
                mask_info=mask_info,
                position_ids=pos_ids,
                mode=common_types.MODE_TRAIN,
                conv_mask=conv_mask,
                seq_idx=seq_idx,
                output_attentions=output_attentions,
            )
        return module(
            hidden_states=h_,
            key_hidden_states=kh_,
            value_hidden_states=vh_,
            mask_info=mask_info,
            position_ids=pos_ids,
            mode=common_types.MODE_TRAIN,
            conv_mask=conv_mask,
            seq_idx=seq_idx,
            output_attentions=output_attentions,
        )

    out_tiled = _call(attn, h, kh, vh, False)
    out_vanilla = _call(attn, h, kh, vh, True)
    assert out_tiled.attention_weight is None
    assert out_vanilla.attention_weight is not None
    np.testing.assert_allclose(
        np.asarray(out_tiled.attention_output),
        np.asarray(out_vanilla.attention_output),
        rtol=2e-4,
        atol=2e-4,
    )

    cotangent = jnp.asarray(rng.standard_normal((bsz, seq_len, cfg.hidden_size)) * 0.1, jnp.float32)
    g_tiled = jax.grad(
        lambda h_, kh_, vh_: jnp.sum(_call(attn, h_, kh_, vh_, False).attention_output * cotangent), argnums=(0, 1, 2)
    )(h, kh, vh)
    g_vanilla = jax.grad(
        lambda h_, kh_, vh_: jnp.sum(_call(attn, h_, kh_, vh_, True).attention_output * cotangent), argnums=(0, 1, 2)
    )(h, kh, vh)
    for gt, gv in zip(g_tiled, g_vanilla, strict=True):
        np.testing.assert_allclose(np.asarray(gt), np.asarray(gv), rtol=5e-4, atol=5e-4)


def test_inkling2_attention_cached_prefill_and_decode_matches_vanilla():
    """Cached prefill + single-token decode via tiled RelativeBiasAttn matches vanilla reference."""
    from easydel.modules.inkling2 import Inkling2TextModel

    cfg = _tiny_inkling2_config()
    model = Inkling2TextModel(
        cfg,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(7),
    )
    rng = np.random.default_rng(77)
    bsz, prefill_len, max_len = 2, 24, 48

    prefill_ids = jnp.asarray(rng.integers(1, cfg.vocab_size, size=(bsz, prefill_len)), jnp.int32)
    decode_ids = jnp.asarray(rng.integers(1, cfg.vocab_size, size=(bsz, 1)), jnp.int32)

    cache_tiled = model.init_cache(batch_size=bsz, max_length=max_len)
    cache_vanilla = model.init_cache(batch_size=bsz, max_length=max_len)

    prefill_tiled = model(input_ids=prefill_ids, past_key_values=cache_tiled, output_attentions=False)
    prefill_vanilla = model(input_ids=prefill_ids, past_key_values=cache_vanilla, output_attentions=True)
    np.testing.assert_allclose(
        np.asarray(prefill_tiled.last_hidden_state),
        np.asarray(prefill_vanilla.last_hidden_state),
        rtol=5e-4,
        atol=5e-4,
    )

    decode_tiled = model(input_ids=decode_ids, past_key_values=prefill_tiled.past_key_values, output_attentions=False)
    decode_vanilla = model(input_ids=decode_ids, past_key_values=prefill_vanilla.past_key_values, output_attentions=True)
    np.testing.assert_allclose(
        np.asarray(decode_tiled.last_hidden_state),
        np.asarray(decode_vanilla.last_hidden_state),
        rtol=5e-4,
        atol=5e-4,
    )


def test_inkling2_models_zero_quadratic_jaxpr_with_tuple_block_states():
    """Both Inkling2TextModel and Inkling2LoopTextModel trace with zero O(L^2) tensors at L=2048."""
    from easydel.modules.inkling2 import Inkling2LoopTextConfig, Inkling2LoopTextModel, Inkling2TextModel

    seq_len = 2048
    x_emb = jax.ShapeDtypeStruct((1, seq_len, 64), jnp.bfloat16)
    seg = jax.ShapeDtypeStruct((1, seq_len), jnp.int32)

    def _assert_no_quadratic(fn):
        jaxpr = jax.make_jaxpr(fn)(x_emb, seg)
        bad = []

        def _walk(jp):
            for eq in jp.eqns:
                for out_var in eq.outvars:
                    shape = tuple(getattr(out_var.aval, "shape", ()))
                    if shape.count(seq_len) >= 2:
                        bad.append((eq.primitive.name, shape))
                for sub in jax.extend.core.jaxprs_in_params(eq.params):
                    _walk(sub)

        _walk(jaxpr.jaxpr)
        assert not bad, f"Found O(L^2) materialization: {bad}"

    cfg_flat = _tiny_inkling2_config()
    _assert_no_quadratic(
        lambda x, s: (
            Inkling2TextModel(cfg_flat, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))(
                inputs_embeds=x, mask_info=MaskInfo.from_segments(s)
            ).last_hidden_state
        )
    )

    cfg_loop = Inkling2LoopTextConfig(
        vocab_size=256,
        unpadded_vocab_size=256,
        hidden_size=64,
        num_hidden_layers=6,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=2,
        loop_gate_rank=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        head_dim=32,
        swa_head_dim=32,
        d_rel=8,
        rel_extent=32,
        sliding_window_size=32,
        intermediate_size=64,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=2,
        local_layer_ids=[0, 1, 2, 4, 5],
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    _assert_no_quadratic(
        lambda x, s: (
            Inkling2LoopTextModel(cfg_loop, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))(
                inputs_embeds=x, mask_info=MaskInfo.from_segments(s)
            ).last_hidden_state
        )
    )


def test_relative_bias_attn_force_native_runtime_routes_to_xla(monkeypatch):
    """FORCE_NATIVE_RUNTIME=1 forces RelativeBiasAttn to pass platform='xla' to ejkernel."""
    cfg = _tiny_inkling2_config()
    op = OperationRegistry.create("relative_bias_attention", OperationMetadata.from_config(cfg))
    monkeypatch.setenv("FORCE_NATIVE_RUNTIME", "1")
    recorded: dict[str, object] = {}

    from easydel.operations.kernels import relative_bias_attention as rba_mod

    orig_fn = rba_mod._ejkernel_relative_bias_attention

    def _spy(*args, **kwargs):
        recorded["platform"] = kwargs.get("platform")
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(rba_mod, "_ejkernel_relative_bias_attention", _spy)
    rng = np.random.default_rng(99)
    q = jnp.asarray(rng.standard_normal((1, 32, 4, 32)) * 0.2, jnp.float32)
    k = jnp.asarray(rng.standard_normal((1, 32, 2, 32)) * 0.2, jnp.float32)
    v = jnp.asarray(rng.standard_normal((1, 32, 2, 32)) * 0.2, jnp.float32)
    out = op(q, k, v, causal=True)
    assert out.attention_outputs.shape == q.shape
    assert recorded["platform"] == "xla"


@pytest.mark.cpu_ok
def test_sliding_window_fits_local_shard_helper():
    """EasyDeL RelativeBiasAttn halo-eligibility helper matches causal and bidirectional bounds."""
    from easydel.operations.kernels.relative_bias_attention import _sliding_window_fits_local_shard

    assert _sliding_window_fits_local_shard(1024, 32768, causal=True)
    assert _sliding_window_fits_local_shard(128, 128, causal=True)
    assert _sliding_window_fits_local_shard(129, 128, causal=True)  # w_left = 128 <= 128
    assert not _sliding_window_fits_local_shard(130, 128, causal=True)  # w_left = 129 > 128
    assert _sliding_window_fits_local_shard((128, 128), 128, causal=False)
    assert not _sliding_window_fits_local_shard((64, 129), 128, causal=False)
    assert _sliding_window_fits_local_shard((64, 512), 128, causal=True)  # causal clips w_right to 0
    assert not _sliding_window_fits_local_shard(None, 128, causal=True)
    assert not _sliding_window_fits_local_shard(64, 0, causal=True)
    assert not _sliding_window_fits_local_shard(-1, 128, causal=True)


def test_easydel_relative_bias_attn_sp_halo_exchange_fwd_bwd_and_non_divisible_heads():
    """EasyDeL RelativeBiasAttn uses halo exchange on sliding windows (even with Hq % sp != 0) and matches SP=1."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as Ps

    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("SP halo parity test requires >= 2 devices")
    sp = 4 if len(devices) >= 4 else 2
    hq, hkv = (6, 2) if sp == 4 else (3, 1)  # deliberately not divisible by sp
    local_len = 128
    bsz, seq_len, dim, d_rel, rel_extent = 1, sp * local_len, 128, 16, 128

    cfg_sp = _tiny_inkling2_config(
        num_attention_heads=hq,
        num_key_value_heads=hkv,
        swa_num_attention_heads=hq,
        swa_num_key_value_heads=hkv,
        head_dim=dim,
        swa_head_dim=dim,
        d_rel=d_rel,
        rel_extent=rel_extent,
        sliding_window_size=128,
        sharding_axis_dims=(1, 1, 1, 1, 1, sp),
    )
    cfg_ref = _tiny_inkling2_config(
        num_attention_heads=hq,
        num_key_value_heads=hkv,
        swa_num_attention_heads=hq,
        swa_num_key_value_heads=hkv,
        head_dim=dim,
        swa_head_dim=dim,
        d_rel=d_rel,
        rel_extent=rel_extent,
        sliding_window_size=128,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    op_sp = OperationRegistry.create("relative_bias_attention", OperationMetadata.from_config(cfg_sp))
    op_ref = OperationRegistry.create("relative_bias_attention", OperationMetadata.from_config(cfg_ref))

    rng = np.random.default_rng(512)
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, jnp.bfloat16)
    rs = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, d_rel)) * 0.2, jnp.bfloat16)
    rp = jnp.asarray(rng.standard_normal((d_rel, rel_extent)) * 0.2, jnp.bfloat16)
    sinks = jnp.asarray(rng.standard_normal((bsz, seq_len, hq)) * 0.2, jnp.bfloat16)
    seg = np.zeros((bsz, seq_len), dtype=np.int32)
    seg[0, local_len // 2 : local_len + local_len // 2] = 1
    seg[0, local_len + local_len // 2 : seq_len - 16] = 2
    seg[0, seq_len - 16 :] = -1
    seg_j = jnp.asarray(seg)
    cotangent = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.1, jnp.float32)

    mesh = cfg_sp.mesh
    sp_4d = NamedSharding(mesh, Ps(None, "sp", None, None))
    sp_3d = NamedSharding(mesh, Ps(None, "sp", None))
    sp_2d = NamedSharding(mesh, Ps(None, "sp"))
    rep_2d = NamedSharding(mesh, Ps(None, None))

    q_s = jax.device_put(q, sp_4d)
    k_s = jax.device_put(k, sp_4d)
    v_s = jax.device_put(v, sp_4d)
    rs_s = jax.device_put(rs, sp_4d)
    rp_s = jax.device_put(rp, rep_2d)
    sk_s = jax.device_put(sinks, sp_3d)
    seg_s = jax.device_put(seg_j, sp_2d)

    def _call_sp(q_, k_, v_, rs_, rp_, sk_):
        return op_sp(
            query=q_,
            key=k_,
            value=v_,
            rel_states=rs_,
            rel_proj=rp_,
            softmax_aux=sk_,
            mask_info=MaskInfo.from_segments(seg_s),
            causal=True,
            sliding_window=128,
        ).attention_outputs

    def _call_ref(q_, k_, v_, rs_, rp_, sk_):
        return op_ref(
            query=q_,
            key=k_,
            value=v_,
            rel_states=rs_,
            rel_proj=rp_,
            softmax_aux=sk_,
            mask_info=MaskInfo.from_segments(seg_j),
            causal=True,
            sliding_window=128,
            platform="xla",
        ).attention_outputs

    prims: list[str] = []

    def _walk(jp):
        for eq in jp.eqns:
            prims.append(eq.primitive.name)
            for sub in jax.extend.core.jaxprs_in_params(eq.params):
                _walk(sub)

    _walk(jax.make_jaxpr(_call_sp)(q_s, k_s, v_s, rs_s, rp_s, sk_s).jaxpr)
    assert "ppermute" in prims, f"Expected ppermute in EasyDeL halo SP jaxpr, got {sorted(set(prims))}"
    assert "all_to_all" not in prims, "Sliding-window EasyDeL RelativeBiasAttn must not emit Ulysses all_to_all"

    out_sp = jax.jit(_call_sp)(q_s, k_s, v_s, rs_s, rp_s, sk_s)
    out_ref = jax.jit(_call_ref)(q, k, v, rs, rp, sinks)
    np.testing.assert_allclose(
        np.asarray(out_sp, dtype=np.float32),
        np.asarray(out_ref, dtype=np.float32),
        rtol=2e-2,
        atol=1.5e-2,
    )

    g_sp = jax.jit(
        jax.grad(
            lambda q_, k_, v_, rs_, rp_, sk_: jnp.sum(
                _call_sp(q_, k_, v_, rs_, rp_, sk_).astype(jnp.float32) * cotangent
            ),
            argnums=(0, 1, 2, 3, 4, 5),
        )
    )(q_s, k_s, v_s, rs_s, rp_s, sk_s)
    g_ref = jax.jit(
        jax.grad(
            lambda q_, k_, v_, rs_, rp_, sk_: jnp.sum(
                _call_ref(q_, k_, v_, rs_, rp_, sk_).astype(jnp.float32) * cotangent
            ),
            argnums=(0, 1, 2, 3, 4, 5),
        )
    )(q, k, v, rs, rp, sinks)
    for name, gs, gr in zip(("dQ", "dK", "dV", "d_rel_states", "d_rel_proj", "d_sink"), g_sp, g_ref, strict=True):
        np.testing.assert_allclose(
            np.asarray(gs, dtype=np.float32),
            np.asarray(gr, dtype=np.float32),
            rtol=3e-2,
            atol=3e-2,
            err_msg=f"EasyDeL halo SP gradient mismatch for {name}",
        )
