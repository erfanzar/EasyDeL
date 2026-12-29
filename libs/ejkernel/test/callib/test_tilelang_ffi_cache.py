# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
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

"""Pure-Python cache and dynamic-shape reuse tests for TileLang TVM-FFI helpers."""

from __future__ import annotations

import sys
import types

import ejkernel.callib._tilelang_call as tl_call
import ejkernel.callib._tilelang_ffi as tl_ffi
import jax
import jax.numpy as jnp
import pytest

pytestmark = pytest.mark.cpu_ok


class _FakeAdapter:
    def __init__(self, func):
        self.func = func


class _FakeCompiled:
    def __init__(self, tag):
        self.tag = tag
        self.adapter = _FakeAdapter(lambda *a, **kw: tag)


def test_compile_cache_reuses_single_cubin_across_dynamic_token_buckets(monkeypatch):
    """A shared dynamic ``prim_func`` compiles once across all eSurge token buckets."""
    compile_calls: list[tuple[object, dict]] = []

    def _fake_compile(prim_func, **kwargs):
        compile_calls.append((prim_func, dict(kwargs)))
        return _FakeCompiled(len(compile_calls))

    fake_tl = types.SimpleNamespace(compile=_fake_compile)
    monkeypatch.setattr(tl_ffi, "CAN_USE_TILELANG_PRIMITIVE", True)
    monkeypatch.setattr(tl_ffi, "tilelang", fake_tl)
    monkeypatch.setattr(tl_ffi, "_COMPILE_CACHE", {})

    prim = object()
    compiled_entries = []
    for num_tokens in (1, 8, 32, 64, 256, 512, 1024, 2048, 4096):
        entry = tl_ffi._compile_or_get_kernel(
            prim_func=prim,
            in_shaped=(jax.ShapeDtypeStruct((num_tokens, 64, 512), jnp.bfloat16),),
            out_shaped=(jax.ShapeDtypeStruct((num_tokens, 64, 512), jnp.bfloat16),),
            target="cuda",
            target_host=None,
            pass_configs=None,
            compile_flags=("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",),
        )
        compiled_entries.append(entry)

    assert len(compile_calls) == 1
    assert len({entry.target_name for entry in compiled_entries}) == 1
    assert compiled_entries[0].prim_func is prim

    # Distinct compile flags or distinct prim_func must still produce a distinct entry.
    other_flags = tl_ffi._compile_or_get_kernel(
        prim_func=prim,
        in_shaped=(jax.ShapeDtypeStruct((16, 64, 512), jnp.bfloat16),),
        out_shaped=(jax.ShapeDtypeStruct((16, 64, 512), jnp.bfloat16),),
        target="cuda",
        target_host=None,
        pass_configs=None,
        compile_flags=None,
    )
    assert len(compile_calls) == 2
    assert other_flags.target_name != compiled_entries[0].target_name

    other_prim = tl_ffi._compile_or_get_kernel(
        prim_func=object(),
        in_shaped=(jax.ShapeDtypeStruct((16, 64, 512), jnp.bfloat16),),
        out_shaped=(jax.ShapeDtypeStruct((16, 64, 512), jnp.bfloat16),),
        target="cuda",
        target_host=None,
        pass_configs=None,
        compile_flags=("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",),
    )
    assert len(compile_calls) == 3
    assert other_prim.target_name != compiled_entries[0].target_name


def test_tilelang_dynamic_prefers_dynamic_and_falls_back_to_symbolic(monkeypatch):
    """``tilelang_dynamic`` prefers ``T.dynamic`` and falls back to ``T.symbolic``."""
    calls: list[tuple[str, str, str]] = []

    fake_lang = types.ModuleType("tilelang.language")
    fake_lang.dynamic = lambda name, dtype="int32": calls.append(("dynamic", name, dtype)) or ("dyn", name, dtype)
    fake_lang.symbolic = lambda name, dtype="int32": calls.append(("symbolic", name, dtype)) or ("sym", name, dtype)
    fake_pkg = types.ModuleType("tilelang")
    fake_pkg.language = fake_lang

    monkeypatch.setitem(sys.modules, "tilelang", fake_pkg)
    monkeypatch.setitem(sys.modules, "tilelang.language", fake_lang)

    assert tl_ffi.tilelang_dynamic("TQ", "int32") == ("dyn", "TQ", "int32")

    delattr(fake_lang, "dynamic")
    assert tl_ffi.tilelang_dynamic("NS", "int32") == ("sym", "NS", "int32")
    assert calls == [("dynamic", "TQ", "int32"), ("symbolic", "NS", "int32")]


def test_serving_impl_caches_share_prim_func_across_esurge_token_buckets(monkeypatch):
    """All four serving TileLang impls build one prim_func across eSurge token buckets."""
    # Stub tilelang so kernel modules can be imported in CPU-only environments without TileLang installed.
    fake_lang = types.ModuleType("tilelang.language")
    fake_lang.prim_func = lambda fn: fn
    fake_lang.dynamic = lambda name, dtype="int32": (name, dtype)
    fake_pkg = types.ModuleType("tilelang")
    fake_pkg.language = fake_lang
    monkeypatch.setitem(sys.modules, "tilelang", fake_pkg)
    monkeypatch.setitem(sys.modules, "tilelang.language", fake_lang)

    import ejkernel.kernels._tilelang.multi_latent_ragged_page_attention._impl as mla_impl
    import ejkernel.kernels._tilelang.paged_pool_topk._impl as ppt_impl
    import ejkernel.kernels._tilelang.ragged_kda._impl as rkda_impl
    import ejkernel.kernels._tilelang.ragged_page_attention_v3._impl as rpa_impl
    import ejkernel.kernels._tilelang.sinkhorn_knopp._impl as sk_impl
    import ejkernel.kernels._tilelang.sparse_multi_latent_ragged_page_attention._impl as smla_impl

    monkeypatch.setattr(tl_call, "CAN_USE_TILELANG", True)
    monkeypatch.setattr(tl_call, "_NAMED_CALL_CACHE", {})

    def _make_stub_builder(counter: list[object]):
        def _builder(**kwargs):
            tok = object()
            counter.append(tok)
            return tok

        return _builder

    buckets = (1, 8, 32, 64, 256, 512, 1024, 2048, 4096)

    # 1. paged_pool_topk: 1 score prim_func + 1 radix_topk prim_func across all 9 buckets & seq counts.
    ppt_score_prims: list[object] = []
    ppt_topk_prims: list[object] = []
    monkeypatch.setattr(ppt_impl, "_SCORE_PRIM_CACHE", {})
    monkeypatch.setattr(ppt_impl, "_SCORE_CACHE", {})
    monkeypatch.setattr(ppt_impl, "_TOPK_PRIM_CACHE", {})
    monkeypatch.setattr(ppt_impl, "_TOPK_CACHE", {})
    monkeypatch.setattr(ppt_impl, "make_paged_pool_score_prim_func", _make_stub_builder(ppt_score_prims))
    monkeypatch.setattr(ppt_impl, "make_paged_pool_radix_topk_prim_func", _make_stub_builder(ppt_topk_prims))
    for t in buckets:
        ppt_impl._get_score_ffi(
            total_rows=t,
            num_heads=64,
            head_dim=128,
            num_pages=2048,
            pools_per_page=4,
            num_seqs=min(t, 256),
            pages_per_seq=64,
            sm_scale=128**-0.5,
            relu=True,
            q_dtype=jnp.bfloat16,
            w_dtype=jnp.float32,
            k_dtype=jnp.bfloat16,
        )
        ppt_impl._get_radix_topk_ffi(total_rows=t, max_pools=256, k=64)
    assert len(ppt_score_prims) == 1
    assert len(ppt_topk_prims) == 1

    # 2. MLA + Sparse MLA: 1 kv_write + 2 fwd (splitk vs single) + 1 splitk_reduce across all 9 buckets.
    kv_prims: list[object] = []
    mla_prims: list[object] = []
    red_prims: list[object] = []
    smla_prims: list[object] = []
    monkeypatch.setattr(mla_impl, "_KV_WRITE_PRIM_CACHE", {})
    monkeypatch.setattr(mla_impl, "_KV_WRITE_CACHE", {})
    monkeypatch.setattr(mla_impl, "_FLASH_FWD_PRIM_CACHE", {})
    monkeypatch.setattr(mla_impl, "_FLASH_FWD_CACHE", {})
    monkeypatch.setattr(mla_impl, "_REDUCE_PRIM_CACHE", {})
    monkeypatch.setattr(mla_impl, "_REDUCE_CACHE", {})
    monkeypatch.setattr(smla_impl, "_SPARSE_POOLED_PRIM_CACHE", {})
    monkeypatch.setattr(smla_impl, "_SPARSE_POOLED_CACHE", {})
    monkeypatch.setattr(mla_impl, "make_mla_kv_write_prim_func", _make_stub_builder(kv_prims))
    monkeypatch.setattr(mla_impl, "make_mla_flash_fwd_prim_func", _make_stub_builder(mla_prims))
    monkeypatch.setattr(mla_impl, "make_mla_splitk_reduce_prim_func", _make_stub_builder(red_prims))
    monkeypatch.setattr(smla_impl, "make_sparse_pooled_mla_prim_func", _make_stub_builder(smla_prims))
    for t, splits in zip(buckets, (64, 32, 10, 4, 1, 1, 1, 1, 1), strict=True):
        mla_impl._get_kv_write_ffi(
            total_tokens=t,
            num_pages=2048,
            page_size_per_pack=32,
            kv_packing=2,
            cache_dim=640,
            max_num_seqs=256,
            pages_per_seq=64,
            nope_dim=512,
            pe_dim=64,
            nope_dim_padded=512,
            dtype=jnp.bfloat16,
        )
        mla_impl._get_flash_fwd_ffi(
            total_tokens=t,
            num_q_heads=64,
            num_pages=2048,
            page_size=64,
            cache_dim=640,
            max_num_seqs=256,
            pages_per_seq=64,
            nope_dim=512,
            pe_dim=64,
            nope_dim_padded=512,
            block_h=64,
            block_n=32,
            num_splits=splits,
            softmax_scale=0.1,
            sliding_window=0,
            logits_soft_cap=0.0,
            q_scale=1.0,
            k_scale=1.0,
            v_scale=1.0,
            dtype=jnp.bfloat16,
            num_stages=2,
            threads=256,
        )
        smla_impl._get_sparse_pooled_ffi(
            total_tokens=t,
            num_q_heads=64,
            num_pages=2048,
            page_size=64,
            cache_dim=640,
            max_num_seqs=256,
            pages_per_seq=64,
            nope_dim=512,
            pe_dim=64,
            nope_dim_padded=512,
            width=64,
            block_h=64,
            block_k=32,
            num_splits=splits,
            softmax_scale=0.1,
            sliding_window=0,
            logits_soft_cap=0.0,
            q_scale=1.0,
            k_scale=1.0,
            v_scale=1.0,
            dtype=jnp.bfloat16,
            num_stages=2,
            threads=256,
        )
        if splits > 1:
            mla_impl._get_splitk_reduce_ffi(
                total_tokens=t,
                num_q_heads=64,
                num_splits=splits,
                nope_dim=512,
                v_scale=1.0,
                dtype=jnp.bfloat16,
            )
    assert len(kv_prims) == 1
    assert len(mla_prims) == 2
    assert len(smla_prims) == 2
    assert len(red_prims) == 1

    # 3. RPA v3: 1 kv_write + 2 grouped (splitk vs single) + 1 combine + 1 prefill across all 9 buckets.
    rpa_kv_prims: list[object] = []
    rpa_grp_prims: list[object] = []
    rpa_cmb_prims: list[object] = []
    rpa_pre_prims: list[object] = []
    monkeypatch.setattr(rpa_impl, "_KV_WRITE_PRIM_CACHE", {})
    monkeypatch.setattr(rpa_impl, "_KV_WRITE_FFI_CACHE", {})
    monkeypatch.setattr(rpa_impl, "_GROUPED_PRIM_CACHE", {})
    monkeypatch.setattr(rpa_impl, "_GROUPED_FFI_CACHE", {})
    monkeypatch.setattr(rpa_impl, "_COMBINE_PRIM_CACHE", {})
    monkeypatch.setattr(rpa_impl, "_COMBINE_FFI_CACHE", {})
    monkeypatch.setattr(rpa_impl, "_PREFILL_PRIM_CACHE", {})
    monkeypatch.setattr(rpa_impl, "_PREFILL_FFI_CACHE", {})
    monkeypatch.setattr(rpa_impl, "make_rpa_v3_kv_write_prim_func", _make_stub_builder(rpa_kv_prims))
    monkeypatch.setattr(rpa_impl, "make_rpa_v3_grouped_gqa_prim_func", _make_stub_builder(rpa_grp_prims))
    monkeypatch.setattr(rpa_impl, "make_rpa_v3_splitk_combine_prim_func", _make_stub_builder(rpa_cmb_prims))
    monkeypatch.setattr(rpa_impl, "make_rpa_v3_prefill_prim_func", _make_stub_builder(rpa_pre_prims))
    for t, splits in zip(buckets, (32, 16, 4, 2, 1, 1, 1, 1, 1), strict=True):
        rpa_impl._get_kv_write_ffi(
            total_tokens=t,
            max_num_seqs=256,
            num_kv_heads=8,
            head_dim=128,
            num_pages=2048,
            page_size=64,
            pages_per_seq=64,
            kv_groups=8,
            kv_packing=2,
            head_dim_padded=128,
            kv_pair_in_head_dim=False,
            kv_dtype=jnp.bfloat16,
        )
        rpa_impl._get_grouped_ffi(
            total_tokens=t,
            max_num_seqs=256,
            num_q_heads=32,
            num_kv_heads=8,
            head_dim=128,
            num_pages=2048,
            page_size=64,
            pages_per_seq=64,
            kv_groups=8,
            kv_packing=2,
            head_dim_padded=128,
            kv_pair_in_head_dim=False,
            block_n=64,
            num_splits=splits,
            softmax_scale=128**-0.5,
            sliding_window=-1,
            logits_soft_cap=-1.0,
            q_scale=-1.0,
            k_scale=-1.0,
            v_scale=-1.0,
            has_softmax_aux=False,
            q_dtype=jnp.bfloat16,
            kv_dtype=jnp.bfloat16,
            aux_dtype=jnp.bfloat16,
            num_stages=2,
            threads=128,
        )
        if splits > 1:
            rpa_impl._get_combine_ffi(
                total_tokens=t,
                num_q_heads=32,
                head_dim=128,
                num_splits=splits,
                v_scale=-1.0,
                q_dtype=jnp.bfloat16,
            )
        rpa_impl._get_prefill_ffi(
            total_tokens=t,
            max_num_seqs=256,
            num_q_heads=32,
            num_kv_heads=8,
            head_dim=128,
            num_pages=2048,
            page_size=64,
            pages_per_seq=64,
            kv_groups=8,
            kv_packing=2,
            head_dim_padded=128,
            kv_pair_in_head_dim=False,
            block_m=64,
            block_n=64,
            softmax_scale=128**-0.5,
            sliding_window=-1,
            logits_soft_cap=-1.0,
            q_scale=-1.0,
            k_scale=-1.0,
            v_scale=-1.0,
            has_softmax_aux=False,
            q_dtype=jnp.bfloat16,
            kv_dtype=jnp.bfloat16,
            aux_dtype=jnp.bfloat16,
            num_stages=2,
            threads=128,
        )
    assert len(rpa_kv_prims) == 1
    assert len(rpa_grp_prims) == 2
    assert len(rpa_cmb_prims) == 1
    assert len(rpa_pre_prims) == 1

    # 4. ragged_kda: 1 build_chunks + 1 short_direct + 1 wy_prep + 1 state_rec + 1 chunk_out across all buckets.
    rkda_build_prims: list[object] = []
    rkda_short_prims: list[object] = []
    rkda_wy_prims: list[object] = []
    rkda_state_prims: list[object] = []
    rkda_out_prims: list[object] = []
    monkeypatch.setattr(rkda_impl, "_BUILD_PRIM_CACHE", {})
    monkeypatch.setattr(rkda_impl, "_BUILD_FFI_CACHE", {})
    monkeypatch.setattr(rkda_impl, "_SHORT_PRIM_CACHE", {})
    monkeypatch.setattr(rkda_impl, "_SHORT_FFI_CACHE", {})
    monkeypatch.setattr(rkda_impl, "_WY_PRIM_CACHE", {})
    monkeypatch.setattr(rkda_impl, "_WY_FFI_CACHE", {})
    monkeypatch.setattr(rkda_impl, "_STATE_PRIM_CACHE", {})
    monkeypatch.setattr(rkda_impl, "_STATE_FFI_CACHE", {})
    monkeypatch.setattr(rkda_impl, "_OUT_PRIM_CACHE", {})
    monkeypatch.setattr(rkda_impl, "_OUT_FFI_CACHE", {})
    monkeypatch.setattr(rkda_impl, "make_rkda_build_chunks_prim_func", _make_stub_builder(rkda_build_prims))
    monkeypatch.setattr(rkda_impl, "make_rkda_short_direct_prim_func", _make_stub_builder(rkda_short_prims))
    monkeypatch.setattr(rkda_impl, "make_rkda_chunk_wy_prep_prim_func", _make_stub_builder(rkda_wy_prims))
    monkeypatch.setattr(rkda_impl, "make_rkda_chunk_wy_prep_sm100_tmem_prim_func", _make_stub_builder(rkda_wy_prims))
    monkeypatch.setattr(rkda_impl, "make_rkda_chunk_state_rec_prim_func", _make_stub_builder(rkda_state_prims))
    monkeypatch.setattr(
        rkda_impl, "make_rkda_chunk_state_rec_sm100_tmem_prim_func", _make_stub_builder(rkda_state_prims)
    )
    monkeypatch.setattr(rkda_impl, "make_rkda_chunk_output_prim_func", _make_stub_builder(rkda_out_prims))
    monkeypatch.setattr(rkda_impl, "make_rkda_chunk_output_sm100_tmem_prim_func", _make_stub_builder(rkda_out_prims))
    for t in (64, 256, 512, 1024, 2048, 4096, 16384):
        nr = min(t, 64)
        mc = rkda_impl._max_virtual_chunks(t, nr, 64, 16)
        rkda_impl._get_build_chunks_ffi(
            num_slots=256,
            num_requests=nr,
            num_heads=64,
            k_dim=128,
            block_t=64,
            max_chunks=mc,
            short_row_max=1,
            short_thresh=16,
            has_state_indices=True,
            has_init_mask=True,
            has_read_offset=False,
            has_commit_lens=False,
            q_dtype=jnp.bfloat16,
        )
        rkda_impl._get_short_direct_ffi(
            num_tokens=t,
            num_slots=256,
            num_heads=64,
            k_dim=128,
            v_dim=128,
            use_qk_l2norm=True,
            q_dtype=jnp.bfloat16,
            state_dtype=jnp.bfloat16,
        )
        rkda_impl._get_wy_prep_ffi(
            num_heads=64,
            k_dim=128,
            v_dim=128,
            block_t=64,
            max_chunks=mc,
            use_qk_l2norm=True,
            high_prec=False,
            q_dtype=jnp.bfloat16,
        )
        rkda_impl._get_state_rec_ffi(
            num_slots=256,
            num_heads=64,
            k_dim=128,
            v_dim=128,
            block_t=64,
            max_chunks=mc,
            high_prec=False,
            state_dtype=jnp.bfloat16,
        )
        rkda_impl._get_chunk_out_ffi(
            num_tokens=t,
            num_heads=64,
            k_dim=128,
            v_dim=128,
            block_t=64,
            high_prec=False,
        )
    assert len(rkda_build_prims) == 1
    assert len(rkda_short_prims) == 1
    assert len(rkda_wy_prims) == 1
    assert len(rkda_state_prims) == 1
    assert len(rkda_out_prims) == 1

    # 5. sinkhorn_knopp: 1 fwd prim_func across all 9 buckets.
    sk_prims: list[object] = []
    monkeypatch.setattr(sk_impl, "_FWD_PRIM_CACHE", {})
    monkeypatch.setattr(sk_impl, "_FWD_FFI_CACHE", {})
    monkeypatch.setattr(sk_impl, "make_sinkhorn_knopp_fwd_prim_func", _make_stub_builder(sk_prims))
    for t in buckets:
        sk_impl._get_sinkhorn_fwd_ffi(t, 4, 4, 20, 1e-6, jnp.float32)
    assert len(sk_prims) == 1


def test_remaining_serving_kernels_reuse_dynamic_prim_funcs_across_esurge_buckets(monkeypatch):
    """Converted conv1d, MoE routing/gather/decode, and SSM2 kernels reuse prim_funcs across buckets."""
    fake_lang = types.ModuleType("tilelang.language")
    fake_lang.prim_func = lambda fn: fn
    fake_lang.dynamic = lambda name, dtype="int32": (name, dtype)
    fake_pkg = types.ModuleType("tilelang")
    fake_pkg.language = fake_lang
    monkeypatch.setitem(sys.modules, "tilelang", fake_pkg)
    monkeypatch.setitem(sys.modules, "tilelang.language", fake_lang)

    import ejkernel.kernels._tilelang.direct_moe_decode._impl as dmd_impl
    import ejkernel.kernels._tilelang.moe_group_topk_select._impl as mgt_impl
    import ejkernel.kernels._tilelang.moe_row_gather._impl as mrg_impl
    import ejkernel.kernels._tilelang.ragged_causal_conv1d._impl as conv_impl
    import ejkernel.kernels._tilelang.ragged_ssm2._impl as ssm2_impl

    monkeypatch.setattr(tl_call, "CAN_USE_TILELANG", True)
    monkeypatch.setattr(tl_call, "_NAMED_CALL_CACHE", {})

    compile_calls: list[object] = []

    def _fake_compile(prim_func, **kwargs):
        compile_calls.append(prim_func)
        return _FakeCompiled(len(compile_calls))

    fake_pkg.compile = _fake_compile
    monkeypatch.setattr(tl_ffi, "CAN_USE_TILELANG_PRIMITIVE", True)
    monkeypatch.setattr(tl_ffi, "tilelang", fake_pkg)
    monkeypatch.setattr(tl_ffi, "_COMPILE_CACHE", {})

    def _make_stub_builder(counter: list[object]):
        def _builder(**kwargs):
            tok = object()
            counter.append(tok)
            return tok

        return _builder

    esurge_buckets = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)

    # 1. ragged_causal_conv1d: decode (1), fwd (3 tile regimes: bt=4/16/64), state_update (1).
    conv_dec_prims: list[object] = []
    conv_fwd_prims: list[object] = []
    conv_st_prims: list[object] = []
    monkeypatch.setattr(conv_impl, "_DECODE_PRIM_CACHE", {})
    monkeypatch.setattr(conv_impl, "_DECODE_CACHE", {})
    monkeypatch.setattr(conv_impl, "_FWD_PRIM_CACHE", {})
    monkeypatch.setattr(conv_impl, "_FWD_CACHE", {})
    monkeypatch.setattr(conv_impl, "_STATE_PRIM_CACHE", {})
    monkeypatch.setattr(conv_impl, "_STATE_CACHE", {})
    monkeypatch.setattr(conv_impl, "make_ragged_conv1d_decode_prim_func", _make_stub_builder(conv_dec_prims))
    monkeypatch.setattr(conv_impl, "make_ragged_conv1d_fwd_prim_func", _make_stub_builder(conv_fwd_prims))
    monkeypatch.setattr(conv_impl, "make_ragged_conv1d_state_update_prim_func", _make_stub_builder(conv_st_prims))
    dec_calls = []
    for t in esurge_buckets:
        dec_calls.append(
            conv_impl._get_decode_ffi(
                num_tokens=t,
                conv_dim=4096,
                num_slots=256,
                num_qsl_seqs=min(t, 256),
                num_state_indices=min(t, 256),
                d_conv=4,
                has_bias=True,
                apply_silu=True,
                x_dtype=jnp.bfloat16,
                st_dtype=jnp.bfloat16,
                w_dtype=jnp.bfloat16,
                b_dtype=jnp.bfloat16,
            )
        )
        conv_impl._get_fwd_ffi(
            num_tokens=t,
            conv_dim=4096,
            num_slots=256,
            num_qsl_seqs=min(t, 256),
            num_state_indices=min(t, 256),
            d_conv=4,
            has_bias=True,
            apply_silu=True,
            x_dtype=jnp.bfloat16,
            st_dtype=jnp.bfloat16,
            w_dtype=jnp.bfloat16,
            b_dtype=jnp.bfloat16,
        )
        conv_impl._get_state_ffi(
            num_tokens=t,
            conv_dim=4096,
            num_slots=256,
            num_qsl_seqs=min(t, 256),
            num_state_indices=min(t, 256),
            d_conv=4,
            x_dtype=jnp.bfloat16,
            st_dtype=jnp.bfloat16,
        )
    assert len(conv_dec_prims) == 1
    assert len(conv_fwd_prims) == 3
    assert len(conv_st_prims) == 1
    assert len(set(dec_calls)) == len(esurge_buckets)

    # Confirm _compile_or_get_kernel compiles the shared prim_func exactly once across all buckets.
    shared_dec_prim = conv_dec_prims[0]
    targets = {
        tl_ffi._compile_or_get_kernel(
            prim_func=shared_dec_prim,
            in_shaped=(jax.ShapeDtypeStruct((t, 4096), jnp.bfloat16),),
            out_shaped=(jax.ShapeDtypeStruct((t, 4096), jnp.bfloat16),),
            target="cuda",
            target_host=None,
            pass_configs=None,
            compile_flags=conv_impl._DEFAULT_COMPILE_FLAGS,
        ).target_name
        for t in esurge_buckets
    }
    assert len(targets) == 1
    assert len(compile_calls) == 1

    # 2. moe_group_topk_select: fwd (2 warp regimes: T<=148 vs T>148), bwd (2 warp regimes).
    mgt_fwd_prims: list[object] = []
    mgt_bwd_prims: list[object] = []
    monkeypatch.setattr(mgt_impl, "_FWD_PRIM_CACHE", {})
    monkeypatch.setattr(mgt_impl, "_FWD_CACHE", {})
    monkeypatch.setattr(mgt_impl, "_BWD_PRIM_CACHE", {})
    monkeypatch.setattr(mgt_impl, "_BWD_CACHE", {})
    monkeypatch.setattr(mgt_impl, "make_moe_group_topk_select_fwd_prim_func", _make_stub_builder(mgt_fwd_prims))
    monkeypatch.setattr(mgt_impl, "make_moe_group_topk_select_bwd_prim_func", _make_stub_builder(mgt_bwd_prims))
    for t in esurge_buckets:
        warps = mgt_impl._resolve_num_warps(t, 256, None)
        mgt_impl._get_fwd_ffi(
            tokens=t,
            experts=256,
            k=8,
            score_fn="sigmoid",
            bias_mode=1,
            n_group=8,
            topk_group=4,
            group_topk_k=2,
            group_score="topk_sum",
            norm_topk_prob=True,
            routed_scaling_factor=2.5,
            norm_eps=1e-20,
            logits_dtype=jnp.float32,
            bias_dtype=jnp.float32,
            num_warps=warps,
            save_aux=False,
        )
        mgt_impl._get_bwd_ffi(
            tokens=t,
            experts=256,
            k=8,
            score_fn="sigmoid",
            norm_topk_prob=True,
            routed_scaling_factor=2.5,
            norm_eps=1e-20,
            logits_dtype=jnp.float32,
            num_warps=warps,
        )
    assert len(mgt_fwd_prims) == 2
    assert len(mgt_bwd_prims) == 2

    # 3. moe_row_gather: vec + gen for gather, gather_dot, gather_sum across all 9 buckets.
    mrg_g_vec: list[object] = []
    mrg_g_gen: list[object] = []
    mrg_gd_vec: list[object] = []
    mrg_gd_gen: list[object] = []
    mrg_gs_vec: list[object] = []
    mrg_gs_gen: list[object] = []
    monkeypatch.setattr(mrg_impl, "_GATHER_PRIM_CACHE", {})
    monkeypatch.setattr(mrg_impl, "_GATHER_CACHE", {})
    monkeypatch.setattr(mrg_impl, "_GATHER_DOT_PRIM_CACHE", {})
    monkeypatch.setattr(mrg_impl, "_GATHER_DOT_CACHE", {})
    monkeypatch.setattr(mrg_impl, "_GATHER_SUM_PRIM_CACHE", {})
    monkeypatch.setattr(mrg_impl, "_GATHER_SUM_CACHE", {})
    monkeypatch.setattr(mrg_impl, "make_moe_row_gather_vec_prim_func", _make_stub_builder(mrg_g_vec))
    monkeypatch.setattr(mrg_impl, "make_moe_row_gather_gen_prim_func", _make_stub_builder(mrg_g_gen))
    monkeypatch.setattr(mrg_impl, "make_moe_row_gather_dot_vec_prim_func", _make_stub_builder(mrg_gd_vec))
    monkeypatch.setattr(mrg_impl, "make_moe_row_gather_dot_gen_prim_func", _make_stub_builder(mrg_gd_gen))
    monkeypatch.setattr(mrg_impl, "make_moe_row_gather_sum_vec_prim_func", _make_stub_builder(mrg_gs_vec))
    monkeypatch.setattr(mrg_impl, "make_moe_row_gather_sum_gen_prim_func", _make_stub_builder(mrg_gs_gen))
    for t in esurge_buckets:
        rows = t * 8
        for use_vec, hidden in ((True, 6144), (False, 6147)):
            mrg_impl._get_gather_ffi(
                src_rows=t,
                rows=rows,
                hidden=hidden,
                x_dtype=jnp.bfloat16,
                out_dtype=jnp.bfloat16,
                has_scale=False,
                has_valid_rows=True,
                use_vec=use_vec,
            )
            mrg_impl._get_gather_dot_ffi(
                src_rows=t,
                rows=rows,
                hidden=hidden,
                x_dtype=jnp.bfloat16,
                dot_dtype=jnp.bfloat16,
                out_dtype=jnp.bfloat16,
                has_scale=False,
                has_valid_rows=True,
                use_vec=use_vec,
            )
            mrg_impl._get_gather_sum_ffi(
                src_rows=rows,
                tokens=t,
                k=8,
                hidden=hidden,
                y_dtype=jnp.bfloat16,
                w_dtype=jnp.float32,
                out_dtype=jnp.bfloat16,
                skip_negative=True,
                use_vec=use_vec,
            )
    # rows = 128..32768 spans rpc=1 (<=1024), rpc=2 (<=16384), rpc=4 (>16384): 3 regimes.
    assert len(mrg_g_vec) == 3
    assert len(mrg_g_gen) == 3
    # gather_dot config depends only on hidden: 1 prim_func across all 9 buckets!
    assert len(mrg_gd_vec) == 1
    assert len(mrg_gd_gen) == 1
    # gather_sum vec spans <=64 (bv=32,rpc=1), <=512 (bv=64,rpc=1), >512 (bv=128,rpc=2): 3 regimes.
    assert len(mrg_gs_vec) == 3
    # gather_sum gen spans <=512 (bh=64,rpc=1) and >512 (bh=128,rpc=2): 2 regimes.
    assert len(mrg_gs_gen) == 2

    # 4. direct_moe_decode: all 4 kernels compile once across buckets even as split_k varies!
    dmd_up_sk: list[object] = []
    dmd_up_red: list[object] = []
    dmd_dn_sk: list[object] = []
    dmd_dn_cmb: list[object] = []
    monkeypatch.setattr(dmd_impl, "_UP_SPLITK_PRIM_CACHE", {})
    monkeypatch.setattr(dmd_impl, "_UP_SPLITK_CACHE", {})
    monkeypatch.setattr(dmd_impl, "_UP_REDUCE_PRIM_CACHE", {})
    monkeypatch.setattr(dmd_impl, "_UP_REDUCE_CACHE", {})
    monkeypatch.setattr(dmd_impl, "_DOWN_SPLITK_PRIM_CACHE", {})
    monkeypatch.setattr(dmd_impl, "_DOWN_SPLITK_CACHE", {})
    monkeypatch.setattr(dmd_impl, "_DOWN_COMBINE_PRIM_CACHE", {})
    monkeypatch.setattr(dmd_impl, "_DOWN_COMBINE_CACHE", {})
    monkeypatch.setattr(dmd_impl, "make_moe_up_splitk_prim_func", _make_stub_builder(dmd_up_sk))
    monkeypatch.setattr(dmd_impl, "make_moe_up_reduce_act_prim_func", _make_stub_builder(dmd_up_red))
    monkeypatch.setattr(dmd_impl, "make_moe_down_splitk_prim_func", _make_stub_builder(dmd_dn_sk))
    monkeypatch.setattr(dmd_impl, "make_moe_down_reduce_combine_prim_func", _make_stub_builder(dmd_dn_cmb))
    for t in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        sk_up = dmd_impl._resolve_split_k(t, 8, 6144, 4096, transpose_weights=False, requested=None)
        sk_dn = dmd_impl._resolve_split_k(t, 8, 2048, 6144, transpose_weights=False, requested=None)
        dmd_impl._get_up_splitk_ffi(t, 6144, 8, 256, 4096, sk_up, jnp.bfloat16, jnp.bfloat16, False)
        dmd_impl._get_up_reduce_ffi(t, 8, 256, 4096, 2048, sk_up, "swiglu", False, jnp.bfloat16, jnp.bfloat16)
        dmd_impl._get_down_splitk_ffi(t, 6144, 8, 256, 2048, sk_dn, jnp.bfloat16, jnp.bfloat16, False)
        dmd_impl._get_down_combine_ffi(t, 6144, 8, 256, sk_dn, False, jnp.bfloat16, jnp.float32, jnp.bfloat16)
    assert len(dmd_up_sk) == 1
    assert len(dmd_up_red) == 1
    assert len(dmd_dn_sk) == 1
    assert len(dmd_dn_cmb) == 1

    # 5. ragged_ssm2: all 10 kernels share dynamic prim_funcs across all 9 eSurge buckets.
    ssm_fused: list[object] = []
    ssm_cdec: list[object] = []
    ssm_dec: list[object] = []
    ssm_bchk: list[object] = []
    ssm_chst: list[object] = []
    ssm_stps: list[object] = []
    ssm_chot: list[object] = []
    ssm_ser: list[object] = []
    ssm_norm: list[object] = []
    ssm_zpad: list[object] = []
    for attr in (
        "_FUSED_DECODE_PRIM_CACHE",
        "_FUSED_DECODE_CACHE",
        "_CONV1D_DECODE_PRIM_CACHE",
        "_CONV1D_DECODE_CACHE",
        "_DECODE_PRIM_CACHE",
        "_DECODE_CACHE",
        "_BUILD_CHUNKS_PRIM_CACHE",
        "_BUILD_CHUNKS_CACHE",
        "_CHUNK_STATES_PRIM_CACHE",
        "_CHUNK_STATES_CACHE",
        "_STATE_PASS_PRIM_CACHE",
        "_STATE_PASS_CACHE",
        "_CHUNK_OUT_PRIM_CACHE",
        "_CHUNK_OUT_CACHE",
        "_SERIAL_PRIM_CACHE",
        "_SERIAL_CACHE",
        "_NORM_PRIM_CACHE",
        "_NORM_CACHE",
        "_ZERO_PAD_PRIM_CACHE",
        "_ZERO_PAD_CACHE",
    ):
        monkeypatch.setattr(ssm2_impl, attr, {})
    monkeypatch.setattr(ssm2_impl, "make_ragged_mamba2_fused_decode_prim_func", _make_stub_builder(ssm_fused))
    monkeypatch.setattr(ssm2_impl, "make_ragged_ssm2_conv1d_decode_prim_func", _make_stub_builder(ssm_cdec))
    monkeypatch.setattr(ssm2_impl, "make_ragged_ssm2_decode_prim_func", _make_stub_builder(ssm_dec))
    monkeypatch.setattr(ssm2_impl, "make_varlen_ssm2_build_chunks_prim_func", _make_stub_builder(ssm_bchk))
    monkeypatch.setattr(ssm2_impl, "make_varlen_ssm2_chunk_cumsum_and_states_prim_func", _make_stub_builder(ssm_chst))
    monkeypatch.setattr(ssm2_impl, "make_varlen_ssm2_state_passing_prim_func", _make_stub_builder(ssm_stps))
    monkeypatch.setattr(ssm2_impl, "make_varlen_ssm2_chunk_output_prim_func", _make_stub_builder(ssm_chot))
    monkeypatch.setattr(ssm2_impl, "make_varlen_ssm2_serial_prim_func", _make_stub_builder(ssm_ser))
    monkeypatch.setattr(ssm2_impl, "make_ragged_rmsnorm_gated_prim_func", _make_stub_builder(ssm_norm))
    monkeypatch.setattr(ssm2_impl, "make_ragged_zero_padding_prim_func", _make_stub_builder(ssm_zpad))
    for t in esurge_buckets:
        n_qsl = min(t, 256)
        eff_chunk = ssm2_impl._resolve_chunk_size(t, 64)
        max_chunks = ssm2_impl._max_virtual_chunks(t, n_qsl, eff_chunk)
        ssm2_impl._get_fused_decode_ffi(
            num_tokens=t,
            num_heads=64,
            n_groups=8,
            head_dim=64,
            ssm_state_size=128,
            d_conv=4,
            num_slots=256,
            num_qsl_seqs=n_qsl,
            num_state_indices=n_qsl,
            has_conv_bias=True,
            has_dt_bias=True,
            has_dt_limit=False,
            dt_min=0.0,
            dt_max=0.0,
            has_norm_weight=True,
            has_gate=True,
            norm_before_gate=False,
            norm_eps=1e-5,
            x_dtype=jnp.bfloat16,
            conv_state_dtype=jnp.bfloat16,
            conv_weight_dtype=jnp.bfloat16,
            conv_bias_dtype=jnp.bfloat16,
            dt_dtype=jnp.bfloat16,
            dt_bias_dtype=jnp.float32,
            a_dtype=jnp.float32,
            d_dtype=jnp.float32,
            gate_dtype=jnp.bfloat16,
            norm_weight_dtype=jnp.float32,
            ssm_dtype=jnp.float32,
        )
        ssm2_impl._get_conv1d_decode_ffi(
            num_tokens=t,
            conv_dim=6144,
            num_slots=256,
            num_qsl_seqs=n_qsl,
            num_state_indices=n_qsl,
            d_conv=4,
            has_conv_bias=True,
            conv_weight_channel_last=True,
            x_dtype=jnp.bfloat16,
            conv_state_dtype=jnp.bfloat16,
            conv_weight_dtype=jnp.bfloat16,
            conv_bias_dtype=jnp.bfloat16,
        )
        ssm2_impl._get_decode_ffi(
            num_tokens=t,
            num_heads=64,
            n_groups=8,
            head_dim=64,
            ssm_state_size=128,
            num_slots=256,
            num_qsl_seqs=n_qsl,
            num_state_indices=n_qsl,
            has_dt_bias=True,
            has_dt_limit=False,
            dt_min=0.0,
            dt_max=0.0,
            fuse_silu_gate=False,
            x_dtype=jnp.float32,
            dt_dtype=jnp.bfloat16,
            dt_bias_dtype=jnp.float32,
            a_dtype=jnp.float32,
            d_dtype=jnp.float32,
            gate_dtype=jnp.bfloat16,
            ssm_dtype=jnp.float32,
        )
        ssm2_impl._get_build_chunks_ffi(t, 256, n_qsl, n_qsl, eff_chunk, max_chunks)
        ssm2_impl._get_chunk_states_ffi(
            t,
            64,
            8,
            64,
            128,
            eff_chunk,
            max_chunks,
            True,
            False,
            0.0,
            0.0,
            jnp.float32,
            jnp.bfloat16,
            jnp.float32,
            jnp.float32,
            jnp.bfloat16,
        )
        ssm2_impl._get_state_passing_ffi(64, 64, 128, 256, n_qsl, n_qsl, eff_chunk, max_chunks, jnp.float32)
        ssm2_impl._get_chunk_output_ffi(
            t,
            64,
            8,
            64,
            128,
            eff_chunk,
            max_chunks,
            jnp.float32,
            jnp.float32,
            jnp.float32,
            jnp.bfloat16,
        )
        ssm2_impl._get_serial_ffi(
            t,
            8,
            2,
            8,
            8,
            256,
            n_qsl,
            n_qsl,
            True,
            False,
            0.0,
            0.0,
            jnp.bfloat16,
            jnp.bfloat16,
            jnp.float32,
            jnp.float32,
            jnp.float32,
            jnp.float32,
        )
        ssm2_impl._get_rmsnorm_gated_ffi(
            t,
            4096,
            n_qsl,
            8,
            1e-5,
            True,
            True,
            False,
            jnp.bfloat16,
            jnp.bfloat16,
            jnp.float32,
        )
        ssm2_impl._get_zero_padding_ffi(t, 4096, n_qsl, jnp.bfloat16)

    assert len(ssm_fused) == 2
    assert len(ssm_cdec) == 1
    assert len(ssm_dec) == 1
    assert len(ssm_bchk) == 2
    assert len(ssm_chst) == 2
    assert len(ssm_stps) == 2
    assert len(ssm_chot) == 2
    assert len(ssm_ser) == 1
    assert len(ssm_norm) == 1
    assert len(ssm_zpad) == 1


def test_ragged_ssm2_decode_schedule_and_fused_thread_policy_reuse(monkeypatch):
    """Verify ragged_ssm2 dynamic bucket reuse and explicit NT_HINT-free config keying."""
    fake_lang = types.ModuleType("tilelang.language")
    fake_lang.prim_func = lambda fn: fn
    fake_lang.dynamic = lambda name, dtype="int32": (name, dtype)
    fake_pkg = types.ModuleType("tilelang")
    fake_pkg.language = fake_lang
    monkeypatch.setitem(sys.modules, "tilelang", fake_pkg)
    monkeypatch.setitem(sys.modules, "tilelang.language", fake_lang)

    import ejkernel.kernels._tilelang.ragged_ssm2._impl as ssm2_impl
    import ejkernel.kernels._tilelang.ragged_ssm2._kernel as ssm2_kernel

    monkeypatch.setattr(tl_call, "CAN_USE_TILELANG", True)
    monkeypatch.setattr(tl_call, "_NAMED_CALL_CACHE", {})

    # 1. Schedule helper picks high-occupancy 128-thread pipelined configs cleanly.
    assert ssm2_kernel.resolve_ssm2_decode_schedule(
        num_tokens=1,
        num_heads=64,
        head_dim=64,
        ssm_state_size=128,
        ssm_dtype=jnp.float32,
    ) == (True, 4, 8, 128, 2)
    assert ssm2_kernel.resolve_ssm2_decode_schedule(
        num_tokens=128,
        num_heads=64,
        head_dim=64,
        ssm_state_size=128,
        ssm_dtype=jnp.float32,
    ) == (True, 4, 32, 128, 3)
    assert ssm2_kernel.resolve_ssm2_decode_schedule(
        num_tokens=128,
        num_heads=64,
        head_dim=64,
        ssm_state_size=128,
        ssm_dtype=jnp.float32,
        block_p=64,
        pipe_stages=3,
    ) == (True, 4, 64, 128, 3)

    # 2. Tracing T=2 first must NOT freeze prefer_128_threads=False onto T=128..4096.
    fused_calls: list[dict[str, object]] = []
    decode_calls: list[dict[str, object]] = []
    monkeypatch.setattr(ssm2_impl, "_FUSED_DECODE_PRIM_CACHE", {})
    monkeypatch.setattr(ssm2_impl, "_FUSED_DECODE_CACHE", {})
    monkeypatch.setattr(ssm2_impl, "_DECODE_PRIM_CACHE", {})
    monkeypatch.setattr(ssm2_impl, "_DECODE_CACHE", {})
    monkeypatch.setattr(
        ssm2_impl,
        "make_ragged_mamba2_fused_decode_prim_func",
        lambda **kw: fused_calls.append(kw) or object(),
    )
    monkeypatch.setattr(
        ssm2_impl,
        "make_ragged_ssm2_decode_prim_func",
        lambda **kw: decode_calls.append(kw) or object(),
    )

    all_buckets = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
    for t in all_buckets:
        n_qsl = min(t, 256)
        ssm2_impl._get_fused_decode_ffi(
            num_tokens=t,
            num_heads=64,
            n_groups=8,
            head_dim=64,
            ssm_state_size=128,
            d_conv=4,
            num_slots=256,
            num_qsl_seqs=n_qsl,
            num_state_indices=n_qsl,
            has_conv_bias=True,
            has_dt_bias=True,
            has_dt_limit=False,
            dt_min=0.0,
            dt_max=0.0,
            has_norm_weight=True,
            has_gate=True,
            norm_before_gate=False,
            norm_eps=1e-5,
            x_dtype=jnp.bfloat16,
            conv_state_dtype=jnp.bfloat16,
            conv_weight_dtype=jnp.bfloat16,
            conv_bias_dtype=jnp.bfloat16,
            dt_dtype=jnp.bfloat16,
            dt_bias_dtype=jnp.float32,
            a_dtype=jnp.float32,
            d_dtype=jnp.float32,
            gate_dtype=jnp.bfloat16,
            norm_weight_dtype=jnp.float32,
            ssm_dtype=jnp.float32,
        )
        ssm2_impl._get_decode_ffi(
            num_tokens=t,
            num_heads=64,
            n_groups=8,
            head_dim=64,
            ssm_state_size=128,
            num_slots=256,
            num_qsl_seqs=n_qsl,
            num_state_indices=n_qsl,
            has_dt_bias=True,
            has_dt_limit=False,
            dt_min=0.0,
            dt_max=0.0,
            fuse_silu_gate=False,
            x_dtype=jnp.float32,
            dt_dtype=jnp.bfloat16,
            dt_bias_dtype=jnp.float32,
            a_dtype=jnp.float32,
            d_dtype=jnp.float32,
            gate_dtype=jnp.bfloat16,
            ssm_dtype=jnp.float32,
        )

    assert len(fused_calls) == 2
    assert [c["prefer_128_threads"] for c in fused_calls] == [False, True]
    assert len(decode_calls) == 2
    assert [(c["block_p"], c["pipe_stages"]) for c in decode_calls] == [(8, 2), (32, 3)]


def test_moe_route_sort_reuses_single_cubin_across_dynamic_pair_buckets(monkeypatch):
    """``moe_route_sort`` builds one dynamic prim_func per path & compiles once across all pair sizes."""
    fake_lang = types.ModuleType("tilelang.language")
    fake_lang.prim_func = lambda fn: fn
    fake_lang.dynamic = lambda name, dtype="int32": (name, dtype)
    fake_pkg = types.ModuleType("tilelang")
    fake_pkg.language = fake_lang
    monkeypatch.setitem(sys.modules, "tilelang", fake_pkg)
    monkeypatch.setitem(sys.modules, "tilelang.language", fake_lang)

    import ejkernel.kernels._tilelang.moe_route_sort._impl as mrs_impl

    monkeypatch.setattr(tl_call, "CAN_USE_TILELANG", True)
    monkeypatch.setattr(tl_call, "_NAMED_CALL_CACHE", {})

    compile_calls: list[object] = []

    def _fake_compile(prim_func, **kwargs):
        compile_calls.append(prim_func)
        return _FakeCompiled(len(compile_calls))

    fake_pkg.compile = _fake_compile
    monkeypatch.setattr(tl_ffi, "CAN_USE_TILELANG_PRIMITIVE", True)
    monkeypatch.setattr(tl_ffi, "tilelang", fake_pkg)
    monkeypatch.setattr(tl_ffi, "_COMPILE_CACHE", {})

    single_prims: list[object] = []
    hist_prims: list[object] = []
    scan_prims: list[object] = []
    scatter_prims: list[object] = []

    def _make_stub(counter: list[object]):
        def _builder(**kwargs):
            tok = object()
            counter.append(tok)
            return tok

        return _builder

    monkeypatch.setattr(mrs_impl, "_SINGLE_PRIM_CACHE", {})
    monkeypatch.setattr(mrs_impl, "_SINGLE_CACHE", {})
    monkeypatch.setattr(mrs_impl, "_HIST_PRIM_CACHE", {})
    monkeypatch.setattr(mrs_impl, "_HIST_CACHE", {})
    monkeypatch.setattr(mrs_impl, "_SCAN_PRIM_CACHE", {})
    monkeypatch.setattr(mrs_impl, "_SCAN_CACHE", {})
    monkeypatch.setattr(mrs_impl, "_SCATTER_PRIM_CACHE", {})
    monkeypatch.setattr(mrs_impl, "_SCATTER_CACHE", {})
    monkeypatch.setattr(mrs_impl, "make_moe_route_sort_single_cta_prim_func", _make_stub(single_prims))
    monkeypatch.setattr(mrs_impl, "make_moe_route_sort_block_hist_prim_func", _make_stub(hist_prims))
    monkeypatch.setattr(mrs_impl, "make_moe_route_sort_block_scan_prim_func", _make_stub(scan_prims))
    monkeypatch.setattr(mrs_impl, "make_moe_route_sort_block_scatter_prim_func", _make_stub(scatter_prims))

    single_buckets = (6, 48, 96, 192, 384, 768, 1536, 2048, 4096)
    multi_buckets = (4097, 8192, 12288, 32768, 65536, 786432)

    single_calls = [mrs_impl._get_single_cta_ffi(pairs=p, num_experts=128) for p in single_buckets]
    assert len(single_prims) == 1
    assert len(set(single_calls)) == len(single_buckets)

    # One cubin across all single-CTA dynamic pair sizes.
    single_targets = {
        tl_ffi._compile_or_get_kernel(
            prim_func=single_prims[0],
            in_shaped=(jax.ShapeDtypeStruct((p,), jnp.int32),),
            out_shaped=(
                jax.ShapeDtypeStruct((p,), jnp.int32),
                jax.ShapeDtypeStruct((p,), jnp.int32),
                jax.ShapeDtypeStruct((128,), jnp.int32),
            ),
            target="cuda",
            target_host=None,
            pass_configs=None,
            compile_flags=mrs_impl._DEFAULT_COMPILE_FLAGS,
        ).target_name
        for p in single_buckets
    }
    assert len(single_targets) == 1
    assert len(compile_calls) == 1

    # Multi-CTA path builds 1 prim_func per stage and compiles 1 cubin per stage across all pair sizes.
    hist_calls = [mrs_impl._get_block_hist_ffi(num_experts=128) for _ in multi_buckets]
    scan_calls = [mrs_impl._get_block_scan_ffi(num_experts=128) for _ in multi_buckets]
    scatter_calls = [mrs_impl._get_block_scatter_ffi(pairs=p, num_experts=128) for p in multi_buckets]
    assert len(hist_prims) == 1
    assert len(scan_prims) == 1
    assert len(scatter_prims) == 1
    assert len(set(hist_calls)) == 1
    assert len(set(scan_calls)) == 1
    assert len(set(scatter_calls)) == len(multi_buckets)

    scatter_targets = {
        tl_ffi._compile_or_get_kernel(
            prim_func=scatter_prims[0],
            in_shaped=(
                jax.ShapeDtypeStruct((p,), jnp.int32),
                jax.ShapeDtypeStruct((128, 129), jnp.int32),
            ),
            out_shaped=(
                jax.ShapeDtypeStruct((p,), jnp.int32),
                jax.ShapeDtypeStruct((p,), jnp.int32),
            ),
            target="cuda",
            target_host=None,
            pass_configs=None,
            compile_flags=mrs_impl._DEFAULT_COMPILE_FLAGS,
        ).target_name
        for p in multi_buckets
    }
    assert len(scatter_targets) == 1
    assert len(compile_calls) == 2


def test_unified_attention_and_ragged_kda_conv_decode_reuse_dynamic_prim_funcs(monkeypatch):
    """Unified attention and ragged_kda_conv_decode compile 1 cubin per path across eSurge token buckets."""
    fake_lang = types.ModuleType("tilelang.language")
    fake_lang.prim_func = lambda fn: fn
    fake_lang.dynamic = lambda name, dtype="int32": (name, dtype)
    fake_pkg = types.ModuleType("tilelang")
    fake_pkg.language = fake_lang
    monkeypatch.setitem(sys.modules, "tilelang", fake_pkg)
    monkeypatch.setitem(sys.modules, "tilelang.language", fake_lang)

    import ejkernel.kernels._tilelang.ragged_kda_conv_decode._impl as kda_cd_impl
    import ejkernel.kernels._tilelang.unified_attention._impl as ua_impl

    monkeypatch.setattr(tl_call, "CAN_USE_TILELANG", True)
    monkeypatch.setattr(tl_call, "_NAMED_CALL_CACHE", {})

    def _make_stub(counter: list[object]):
        def _builder(**kwargs):
            tok = object()
            counter.append(tok)
            return tok

        return _builder

    buckets = (1, 8, 32, 64, 128, 256, 512, 1024, 4096)

    # 1. unified_attention: 1 single + 1 splitk + 1 combine + 1 prefill across all 9 buckets.
    ua_grp: list[object] = []
    ua_cmb: list[object] = []
    ua_pre: list[object] = []
    monkeypatch.setattr(ua_impl, "_GROUPED_PRIM_CACHE", {})
    monkeypatch.setattr(ua_impl, "_GROUPED_FFI_CACHE", {})
    monkeypatch.setattr(ua_impl, "_COMBINE_PRIM_CACHE", {})
    monkeypatch.setattr(ua_impl, "_COMBINE_FFI_CACHE", {})
    monkeypatch.setattr(ua_impl, "_PREFILL_PRIM_CACHE", {})
    monkeypatch.setattr(ua_impl, "_PREFILL_FFI_CACHE", {})
    monkeypatch.setattr(ua_impl, "make_unified_grouped_gqa_prim_func", _make_stub(ua_grp))
    monkeypatch.setattr(ua_impl, "make_unified_splitk_combine_prim_func", _make_stub(ua_cmb))
    monkeypatch.setattr(ua_impl, "make_unified_prefill_prim_func", _make_stub(ua_pre))
    for t, splits in zip(buckets, (128, 64, 32, 16, 8, 4, 1, 1, 1), strict=True):
        ua_impl._get_grouped_ffi(
            total_tokens=t,
            num_seqs=min(t, 256),
            num_q_heads=32,
            num_kv_heads=2,
            num_blocks=8192,
            block_size=32,
            max_blocks_per_seq=512,
            head_dim=128,
            block_h=32,
            block_n=32,
            num_splits=splits,
            qq_dim=1,
            softmax_scale=128**-0.5,
            sliding_window=0,
            logits_soft_cap=0.0,
            has_alibi=False,
            has_qq_bias=False,
            has_softmax_aux=False,
            dtype=jnp.bfloat16,
            num_stages=3,
            threads=128,
        )
        if splits > 1:
            ua_impl._get_combine_ffi(
                total_tokens=t,
                num_q_heads=32,
                head_dim=128,
                num_splits=splits,
                dtype=jnp.bfloat16,
            )
        ua_impl._get_prefill_ffi(
            total_tokens=t,
            num_seqs=min(t, 256),
            num_q_heads=32,
            num_kv_heads=2,
            num_blocks=8192,
            block_size=32,
            max_blocks_per_seq=512,
            head_dim=128,
            block_m=64,
            block_n=32,
            qq_dim=1,
            softmax_scale=128**-0.5,
            sliding_window=0,
            logits_soft_cap=0.0,
            has_alibi=False,
            has_qq_bias=False,
            has_softmax_aux=False,
            dtype=jnp.bfloat16,
            num_stages=3,
            threads=128,
        )
    assert len(ua_grp) == 2
    assert len(ua_cmb) == 1
    assert len(ua_pre) == 1

    # 2. ragged_kda_conv_decode: 1 fused prim_func + 1 conv_step + 1 vtiled across all buckets.
    kda_fused: list[object] = []
    kda_conv: list[object] = []
    kda_vtiled: list[object] = []
    monkeypatch.setattr(kda_cd_impl, "_FUSED_PRIM_CACHE", {})
    monkeypatch.setattr(kda_cd_impl, "_FUSED_FFI_CACHE", {})
    monkeypatch.setattr(kda_cd_impl, "_CONV_PRIM_CACHE", {})
    monkeypatch.setattr(kda_cd_impl, "_CONV_FFI_CACHE", {})
    monkeypatch.setattr(kda_cd_impl, "_VTILED_PRIM_CACHE", {})
    monkeypatch.setattr(kda_cd_impl, "_VTILED_FFI_CACHE", {})
    monkeypatch.setattr(kda_cd_impl, "make_kda_conv_decode_fused_prim_func", _make_stub(kda_fused))
    monkeypatch.setattr(kda_cd_impl, "make_kda_conv_step_prim_func", _make_stub(kda_conv))
    monkeypatch.setattr(kda_cd_impl, "make_kda_decode_vtiled_prim_func", _make_stub(kda_vtiled))
    for t in buckets:
        kda_cd_impl._get_fused_ffi(
            num_tokens=t,
            num_slots=256,
            num_heads=32,
            head_dim=128,
            v_dim=128,
            d_conv=4,
            q_dtype=jnp.bfloat16,
            k_dtype=jnp.bfloat16,
            v_dtype=jnp.bfloat16,
            beta_dtype=jnp.bfloat16,
            decay_dtype=jnp.float32,
            qw_dtype=jnp.bfloat16,
            kw_dtype=jnp.bfloat16,
            vw_dtype=jnp.bfloat16,
            qp_dtype=jnp.bfloat16,
            kp_dtype=jnp.bfloat16,
            vp_dtype=jnp.bfloat16,
            state_dtype=jnp.bfloat16,
            q_compute_dtype=jnp.bfloat16,
            k_compute_dtype=jnp.bfloat16,
            v_compute_dtype=jnp.bfloat16,
            conv_dtype=jnp.bfloat16,
            use_qk_l2norm=True,
        )
        kda_cd_impl._get_conv_step_ffi(
            num_tokens=t,
            num_slots=256,
            key_dim=32 * 128,
            val_dim=32 * 128,
            d_conv=4,
            q_dtype=jnp.bfloat16,
            k_dtype=jnp.bfloat16,
            v_dtype=jnp.bfloat16,
            qw_dtype=jnp.bfloat16,
            kw_dtype=jnp.bfloat16,
            vw_dtype=jnp.bfloat16,
            qp_dtype=jnp.bfloat16,
            kp_dtype=jnp.bfloat16,
            vp_dtype=jnp.bfloat16,
            q_compute_dtype=jnp.bfloat16,
            k_compute_dtype=jnp.bfloat16,
            v_compute_dtype=jnp.bfloat16,
            conv_dtype=jnp.bfloat16,
        )
        kda_cd_impl._get_vtiled_decode_ffi(
            num_tokens=t,
            num_slots=256,
            num_heads=32,
            head_dim=128,
            v_dim=128,
            conv_dtype=jnp.bfloat16,
            beta_dtype=jnp.bfloat16,
            decay_dtype=jnp.float32,
            state_dtype=jnp.bfloat16,
            use_qk_l2norm=True,
        )
    assert len(kda_fused) == 1
    assert len(kda_conv) == 1
    assert len(kda_vtiled) == 1


def test_ragged_gated_delta_rule_reuses_dynamic_prim_funcs_across_esurge_buckets(monkeypatch):
    """All 5 inference kernels of ``ragged_gated_delta_rule`` reuse dynamic prim_funcs across eSurge buckets."""
    fake_lang = types.ModuleType("tilelang.language")
    fake_lang.prim_func = lambda fn: fn
    fake_lang.dynamic = lambda name, dtype="int32": (name, dtype)
    fake_pkg = types.ModuleType("tilelang")
    fake_pkg.language = fake_lang
    monkeypatch.setitem(sys.modules, "tilelang", fake_pkg)
    monkeypatch.setitem(sys.modules, "tilelang.language", fake_lang)

    import ejkernel.kernels._tilelang.ragged_gated_delta_rule._impl as rgdr_impl

    monkeypatch.setattr(tl_call, "CAN_USE_TILELANG", True)
    monkeypatch.setattr(tl_call, "_NAMED_CALL_CACHE", {})

    compile_calls: list[object] = []

    def _fake_compile(prim_func, **kwargs):
        compile_calls.append(prim_func)
        return _FakeCompiled(len(compile_calls))

    fake_pkg.compile = _fake_compile
    monkeypatch.setattr(tl_ffi, "CAN_USE_TILELANG_PRIMITIVE", True)
    monkeypatch.setattr(tl_ffi, "tilelang", fake_pkg)
    monkeypatch.setattr(tl_ffi, "_COMPILE_CACHE", {})

    short_prims: list[tuple[object, dict]] = []
    build_prims: list[tuple[object, dict]] = []
    wy_prims: list[tuple[object, dict]] = []
    state_prims: list[tuple[object, dict]] = []
    out_prims: list[tuple[object, dict]] = []

    def _make_stub(counter: list[tuple[object, dict]]):
        def _builder(**kwargs):
            tok = object()
            counter.append((tok, dict(kwargs)))
            return tok

        return _builder

    for attr in (
        "_SHORT_DIRECT_PRIM_CACHE",
        "_SHORT_DIRECT_CACHE",
        "_BUILD_CHUNKS_PRIM_CACHE",
        "_BUILD_CHUNKS_CACHE",
        "_WY_PREP_PRIM_CACHE",
        "_WY_PREP_CACHE",
        "_STATE_REC_PRIM_CACHE",
        "_STATE_REC_CACHE",
        "_CHUNK_OUT_PRIM_CACHE",
        "_CHUNK_OUT_CACHE",
    ):
        monkeypatch.setattr(rgdr_impl, attr, {})

    monkeypatch.setattr(rgdr_impl, "make_ragged_short_direct_prim_func", _make_stub(short_prims))
    monkeypatch.setattr(rgdr_impl, "make_ragged_build_chunks_prim_func", _make_stub(build_prims))
    monkeypatch.setattr(rgdr_impl, "make_ragged_chunk_wy_prep_prim_func", _make_stub(wy_prims))
    monkeypatch.setattr(rgdr_impl, "make_ragged_chunk_state_recurrence_prim_func", _make_stub(state_prims))
    monkeypatch.setattr(rgdr_impl, "make_ragged_chunk_output_prim_func", _make_stub(out_prims))

    # Full Qwen3-Next eSurge bucket ladder (13 buckets: decode on all 13, chunked WY on 16..4096).
    all_buckets = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
    H, Dq, Dv, NS = 32, 128, 128, 256
    for t in all_buckets:
        nr = min(t, 128)
        # Standalone decode path (max_qlen_exclusive=0) across all 13 buckets.
        rgdr_impl._get_short_direct_ffi(t, H, Dq, Dv, NS, nr, True, True, jnp.bfloat16, 0)
        if t >= 16:
            bt = rgdr_impl._pick_chunk_tile(t, 64)
            mc = rgdr_impl._max_virtual_chunks(t, nr, bt)
            rgdr_impl._get_build_chunks_ffi(t, NS, nr, bt, mc)
            rgdr_impl._get_short_direct_ffi(t, H, Dq, Dv, NS, nr, True, True, jnp.bfloat16, 16)
            rgdr_impl._get_chunk_wy_prep_ffi(t, H, Dq, Dv, bt, mc, True, True, jnp.bfloat16)
            rgdr_impl._get_chunk_state_rec_ffi(H, Dq, Dv, NS, nr, bt, mc, True, jnp.bfloat16)
            rgdr_impl._get_chunk_out_ffi(t, H, Dq, Dv, bt, mc, True, jnp.bfloat16)

    # short_direct compiles at most twice total: {max_qlen_exclusive=0, max_qlen_exclusive=16}.
    assert len(short_prims) == 2
    assert [kw["max_qlen_exclusive"] for _, kw in short_prims] == [0, 16]
    # 4 WY kernels compile at most twice total: {BT=32 for 16..32, BT=64 for 64..4096}.
    assert len(build_prims) == 2
    assert [kw["block_t"] for _, kw in build_prims] == [32, 64]
    assert len(wy_prims) == 2
    assert [kw["block_t"] for _, kw in wy_prims] == [32, 64]
    assert len(state_prims) == 2
    assert [kw["block_t"] for _, kw in state_prims] == [32, 64]
    assert len(out_prims) == 2
    assert [kw["block_t"] for _, kw in out_prims] == [32, 64]

    # Confirm _compile_or_get_kernel compiles the shared BT=64 prim_funcs once across all 7 buckets 64..4096.
    bt64_wy_prim = wy_prims[1][0]
    targets = {
        tl_ffi._compile_or_get_kernel(
            prim_func=bt64_wy_prim,
            in_shaped=(jax.ShapeDtypeStruct((t, H, Dq), jnp.bfloat16),),
            out_shaped=(
                jax.ShapeDtypeStruct(
                    (rgdr_impl._max_virtual_chunks(t, min(t, 128), 64), H, 64, Dq),
                    jnp.bfloat16,
                ),
            ),
            target="cuda",
            target_host=None,
            pass_configs=None,
            compile_flags=rgdr_impl._DEFAULT_COMPILE_FLAGS,
        ).target_name
        for t in (64, 128, 256, 512, 1024, 2048, 4096)
    }
    assert len(targets) == 1
    assert len(compile_calls) == 1


def test_unified_attention_and_rpa_v3_b300_schedules_and_pass_configs(monkeypatch):
    """Verify zero-waste B300 schedule selection and safe cp.async pass_configs for UA and RPA v3."""
    fake_lang = types.ModuleType("tilelang.language")
    fake_lang.prim_func = lambda fn: fn
    fake_lang.dynamic = lambda name, dtype="int32": (name, dtype)
    fake_pkg = types.ModuleType("tilelang")
    fake_pkg.language = fake_lang
    monkeypatch.setitem(sys.modules, "tilelang", fake_pkg)
    monkeypatch.setitem(sys.modules, "tilelang.language", fake_lang)

    import ejkernel.kernels._tilelang.ragged_page_attention_v3._impl as rpa_impl
    import ejkernel.kernels._tilelang.unified_attention._impl as ua_impl

    # Nemotron 3.5 decode shape: HQ=32, HKV=2 (G=16), D=128, page_size=32, BF16, B=128, KV=16K.
    # Both kernels select BH=16 (0 wasted padding heads), BN=32, SPLIT=8, stages=3 (4 CTAs/SM), threads=64.
    assert ua_impl._select_grouped_schedule(
        total_tokens=128,
        num_seqs=128,
        num_q_heads=32,
        num_kv_heads=2,
        num_blocks=65536,
        block_size=32,
        max_blocks_per_seq=512,
        head_dim=128,
        dtype=jnp.bfloat16,
        seq_threshold_3d=None,
        num_par_softmax_segments=None,
        num_warps=None,
        num_stages=None,
    ) == (16, 32, 8, 3, 64)

    assert rpa_impl._select_grouped_schedule(
        total_tokens=128,
        max_num_seqs=128,
        num_q_heads=32,
        num_kv_heads=2,
        num_pages=65536,
        page_size=32,
        pages_per_seq=512,
        kv_groups=2,
        kv_packing=2,
        head_dim=128,
        head_dim_padded=128,
        kv_dtype=jnp.bfloat16,
        num_kv_pages_per_block=None,
        num_warps=None,
        num_stages=None,
    ) == (16, 32, 8, 3, 64)

    # Paged pass_configs disable SM100 TMA lowering & warp specialization while keeping exact IEEE math (no fast_math).
    for mod in (ua_impl, rpa_impl):
        bf16_cfg = mod._pass_configs_for_paged(jnp.bfloat16)
        fp32_cfg = mod._pass_configs_for_paged(jnp.float32)
        assert bf16_cfg["tl.disable_tma_lower"] is True
        assert bf16_cfg["tl.disable_warp_specialized"] is True
        assert "tl.enable_fast_math" not in bf16_cfg
        assert fp32_cfg["tl.disable_tma_lower"] is True
        assert fp32_cfg["tl.disable_warp_specialized"] is True
        assert "tl.enable_fast_math" not in fp32_cfg


def test_mla_prefill_schedule_smem_bounds_and_dynamic_prim_reuse(monkeypatch):
    """Verify Q-blocked FlashMLA prefill tile selection, SMEM budgets, and single-cubin reuse."""
    fake_lang = types.ModuleType("tilelang.language")
    fake_lang.prim_func = lambda fn: fn
    fake_lang.dynamic = lambda name, dtype="int32": (name, dtype)
    fake_pkg = types.ModuleType("tilelang")
    fake_pkg.language = fake_lang
    monkeypatch.setitem(sys.modules, "tilelang", fake_pkg)
    monkeypatch.setitem(sys.modules, "tilelang.language", fake_lang)

    import ejkernel.kernels._tilelang.multi_latent_ragged_page_attention._impl as mla_impl

    # DeepSeek-V3 / GLM-5 shapes (DN=512, DPE=64, bf16/fp16) across page_size=32/64/128
    # for both int32 (num_pages=4096) and B300 eSurge int64 (num_pages=140_000 -> ~2.58e9 elems).
    for ps in (32, 64, 128):
        for dt in (jnp.bfloat16, jnp.float16):
            for npages in (4096, 140_000):
                bq, bn, stages, threads = mla_impl._select_prefill_mla_params(
                    page_size=ps,
                    nope_dim=512,
                    pe_dim=64,
                    dtype=dt,
                    num_pages=npages,
                    cache_dim=640,
                )
                assert (bq, bn, stages, threads) == (64, 32, 2, 256)
                live, unmerged = mla_impl._estimate_prefill_smem_bytes(
                    block_q=bq,
                    block_n=bn,
                    nope_dim=512,
                    pe_dim=64,
                    elem_bytes=2,
                    num_stages=stages,
                    uses_tok_table=False,
                )
                assert live <= 180 * 1024
                assert unmerged <= 212 * 1024

    # Compact / non-subpage / tiny / wide-PE / NoPE edge shapes stay SMEM-safe and MMA-warp-legal.
    edge_cases = [
        (16, 512, 64, 640, (64, 32, 1, 256)),  # non-subpage page_size=16 avoids BN=16 hang
        (32, 512, 128, 640, (64, 32, 2, 256)),  # GLM-5.3-Flash PE=128 fits 2-stage within 212 KiB unmerged
        (32, 512, 0, 512, (64, 32, 2, 256)),  # pure NoPE PE=0 fits 2-stage cleanly
        (64, 256, 64, 384, (64, 64, 2, 256)),  # DN=256 uses BN=64 2-stage pipeline
        (32, 128, 64, 256, (64, 32, 2, 128)),  # DN=128 uses 128 threads for 2x occupancy
        (16, 64, 32, 256, (64, 16, 2, 128)),  # PS=16, DN=64 uses BN=16 2-stage pipeline
        (4, 16, 16, 256, (64, 32, 1, 128)),  # tiny aligned DN=16 respects 4-warp PV limit
    ]
    for ps, dn, dpe, cd, expected in edge_cases:
        got = mla_impl._select_prefill_mla_params(
            page_size=ps,
            nope_dim=dn,
            pe_dim=dpe,
            dtype=jnp.bfloat16,
            num_pages=256,
            cache_dim=cd,
        )
        assert got == expected

    # Verify _max_prefill_q_blocks never underestimates active prefill Q-blocks.
    thresh = mla_impl._PREFILL_Q_THRESHOLD
    for bq in (32, 64):
        for q_lens in (
            [16] * 8,
            [17] * 5,
            [33] * 4,
            [65] * 3,
            [1] * 64,
            [2048],
            [2048] * 64,
            [1, 1, 16, 17, 64, 65, 129, 300],
        ):
            total_tokens = sum(q_lens)
            max_seqs = len(q_lens) + 4
            actual = sum((ql + bq - 1) // bq for ql in q_lens if ql >= thresh)
            bound = mla_impl._max_prefill_q_blocks(
                total_tokens=total_tokens,
                max_num_seqs=max_seqs,
                block_q=bq,
                q_prefill_threshold=thresh,
            )
            assert bound >= actual

    # Verify 1 dynamic plan prim + 1 dynamic prefill prim + alias/pass_configs across all token buckets.
    plan_prims: list[object] = []
    prefill_prims: list[object] = []
    captured_calls: list[dict] = []

    def _stub_builder(records):
        def _build(**kwargs):
            tok = object()
            records.append((tok, kwargs))
            return tok

        return _build

    def _fake_build_tilelang_call(prim_func, **kwargs):
        captured_calls.append({"prim_func": prim_func, **kwargs})
        return lambda *a, **kw: None

    monkeypatch.setattr(mla_impl, "_PREFILL_PLAN_PRIM_CACHE", {})
    monkeypatch.setattr(mla_impl, "_PREFILL_PLAN_CACHE", {})
    monkeypatch.setattr(mla_impl, "_PREFILL_FWD_PRIM_CACHE", {})
    monkeypatch.setattr(mla_impl, "_PREFILL_FWD_CACHE", {})
    monkeypatch.setattr(mla_impl, "make_mla_prefill_plan_prim_func", _stub_builder(plan_prims))
    monkeypatch.setattr(mla_impl, "make_mla_prefill_fwd_prim_func", _stub_builder(prefill_prims))
    monkeypatch.setattr(mla_impl, "build_tilelang_call", _fake_build_tilelang_call)

    for t in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        max_qb = mla_impl._max_prefill_q_blocks(
            total_tokens=t,
            max_num_seqs=128,
            block_q=64,
            q_prefill_threshold=thresh,
        )
        mla_impl._get_prefill_plan_ffi(
            total_tokens=t,
            max_num_seqs=128,
            max_q_blocks=max_qb,
            block_q=64,
            q_prefill_threshold=thresh,
        )
        mla_impl._get_prefill_fwd_ffi(
            total_tokens=t,
            num_q_heads=128,
            num_pages=4096,
            page_size=32,
            cache_dim=640,
            max_num_seqs=128,
            pages_per_seq=64,
            max_q_blocks=max_qb,
            nope_dim=512,
            pe_dim=64,
            nope_dim_padded=512,
            block_q=64,
            block_n=32,
            softmax_scale=0.04166667,
            sliding_window=0,
            logits_soft_cap=0.0,
            q_scale=1.0,
            k_scale=1.0,
            v_scale=1.0,
            dtype=jnp.bfloat16,
            num_stages=2,
            threads=256,
        )

    assert len(plan_prims) == 1
    assert len(prefill_prims) == 1
    prefill_calls = [c for c in captured_calls if c.get("name") == "ejk_tilelang_flash_mla_prefill_fwd"]
    assert len(prefill_calls) == 9
    assert all(c["input_output_aliases"] == {7: 0} for c in prefill_calls)
    assert all(
        c["pass_configs"] == {"tl.disable_tma_lower": True, "tl.disable_warp_specialized": True} for c in prefill_calls
    )


def test_sparse_mla_chunk16_pooled_selection_and_calibrated_splitk(monkeypatch):
    """Verify chunk_size=16 pooled selection, 2-/3-stage SMEM budgets, and calibrated B300 Split-K."""
    fake_lang = types.ModuleType("tilelang.language")
    fake_lang.prim_func = lambda fn: fn
    fake_lang.dynamic = lambda name, dtype="int32": (name, dtype)
    fake_pkg = types.ModuleType("tilelang")
    fake_pkg.language = fake_lang
    monkeypatch.setitem(sys.modules, "tilelang", fake_pkg)
    monkeypatch.setitem(sys.modules, "tilelang.language", fake_lang)

    import ejkernel.kernels._tilelang.sparse_multi_latent_ragged_page_attention._impl as smla_impl

    # glm5_next_text: HQ=64, DN=512, DPE=0, page_size=32/64/128, chunk_size=16, width=128 -> total_blocks=64.
    # B=1..2 get sp=32 (2 blocks/split -> 2-stage T.Pipelined); B>=4 get >=4 blocks/split -> 3-stage T.Pipelined.
    for ps in (32, 64, 128):
        expected_sched = {
            1: (2, 32),
            2: (2, 32),
            4: (3, 16),
            8: (3, 16),
            16: (3, 16),
            32: (3, 8),
            64: (3, 4),
            128: (3, 2),
            256: (3, 1),
        }
        for batch, (want_stages, want_splits) in expected_sched.items():
            use_pooled, bh, bk, stages, num_splits, threads = smla_impl._select_sparse_launch_params(
                total_tokens=batch,
                num_q_heads=64,
                page_size=ps,
                nope_dim=512,
                pe_dim=0,
                width=128,
                chunk_size=16,
                dtype=jnp.bfloat16,
                use_int64_cache_idx=True,
            )
            assert use_pooled is True
            assert (bh, bk, stages, threads) == (64, 32, want_stages, 256)
            assert num_splits == want_splits
            if num_splits > 1:
                assert num_splits * batch * 64 * 512 * 4 <= 32 * 1024 * 1024

    # glm_moe_dsa (HQ=64, DN=512, DPE=64, chunk_size=1, width=2048 -> total_blocks=64, 3 KiB aux -> 223 KiB 3-stage).
    expected_tok_64 = {
        1: (2, 32),
        2: (2, 32),
        4: (3, 16),
        8: (3, 16),
        16: (3, 16),
        32: (3, 8),
        64: (3, 4),
        128: (3, 2),
        256: (3, 1),
        4096: (3, 1),
    }
    for batch, (want_stages, want_splits) in expected_tok_64.items():
        use_pooled_tok, bh_tok, bk_tok, stages_tok, splits_tok, threads_tok = smla_impl._select_sparse_launch_params(
            total_tokens=batch,
            num_q_heads=64,
            page_size=32,
            nope_dim=512,
            pe_dim=64,
            width=2048,
            chunk_size=1,
            dtype=jnp.bfloat16,
            use_int64_cache_idx=True,
        )
        assert use_pooled_tok is False
        assert (bh_tok, bk_tok, stages_tok, threads_tok) == (64, 32, want_stages, 256)
        assert splits_tok == want_splits
        if splits_tok > 1:
            assert splits_tok * batch * 64 * 512 * 4 <= 32 * 1024 * 1024

    # glm_moe_dsa pooled CS=32, HQ=128 (2 head groups), DN=512, DPE=64, width=128 -> 128 blocks (aux=5 KiB -> 2-stage).
    expected_dsa = {1: 32, 4: 19, 8: 16, 16: 8, 32: 4, 64: 2, 128: 1}
    for batch, want_splits in expected_dsa.items():
        use_pooled, bh, bk, stages, num_splits, threads = smla_impl._select_sparse_launch_params(
            total_tokens=batch,
            num_q_heads=128,
            page_size=32,
            nope_dim=512,
            pe_dim=64,
            width=128,
            chunk_size=32,
            dtype=jnp.bfloat16,
            use_int64_cache_idx=True,
        )
        assert use_pooled is True
        assert (bh, bk, stages, threads) == (64, 32, 2, 256)
        assert num_splits == want_splits

    # Token-level sparse MLA (chunk_size=1, HQ=128, W=2048 -> base_ctas=2, total_blocks=64 -> sp=32, 2-stage).
    use_pooled_tok, _, bk_tok, stages_tok, splits_tok, _ = smla_impl._select_sparse_launch_params(
        total_tokens=1,
        num_q_heads=128,
        page_size=32,
        nope_dim=512,
        pe_dim=64,
        width=2048,
        chunk_size=1,
        dtype=jnp.bfloat16,
    )
    assert use_pooled_tok is False
    assert (bk_tok, stages_tok, splits_tok) == (32, 2, 32)


def test_tilelang_rocm_guard_and_smem_budget_clamping(monkeypatch):
    """TileLang FFI rejects non-NVIDIA GPUs (ROCm) and clamps SMEM budgets for SM80/SM89."""
    monkeypatch.setattr(tl_ffi, "CAN_USE_TILELANG_PRIMITIVE", True)
    monkeypatch.setattr(tl_ffi, "_HAS_JAX_TVM_FFI", True)

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(jax, "local_devices", lambda: [types.SimpleNamespace(device_kind="AMD Instinct MI300X")])
    assert tl_ffi.has_tilelang_ffi_support() is False

    monkeypatch.setattr(jax, "local_devices", lambda: [types.SimpleNamespace(device_kind="NVIDIA B300 SXM6 AC")])
    assert tl_ffi.has_tilelang_ffi_support() is True

    # Architecture-aware SMEM budget clamping (Hopper/Blackwell vs A100 SM80 vs L40S SM89).
    monkeypatch.setattr(tl_ffi, "get_gpu_compute_capability", lambda: 103)
    assert tl_ffi.get_gpu_smem_budget_bytes(hopper_blackwell=212 * 1024) == 212 * 1024

    monkeypatch.setattr(tl_ffi, "get_gpu_compute_capability", lambda: 80)
    assert tl_ffi.get_gpu_smem_budget_bytes(hopper_blackwell=212 * 1024, ampere=152 * 1024) == 152 * 1024

    monkeypatch.setattr(tl_ffi, "get_gpu_compute_capability", lambda: 89)
    assert tl_ffi.get_gpu_smem_budget_bytes(hopper_blackwell=212 * 1024, small_gpu=92 * 1024) == 92 * 1024


def test_operation_configs_hashable_and_shard_map_gpu_wired():
    """All BaseOperationConfig subclasses are hashable and new GPU ops wire shard_map_gpu."""
    import ejkernel.modules.operations as _ops  # noqa: F401
    from ejkernel.modules.operations.configs import BaseOperationConfig
    from ejkernel.modules.operations.moe_group_topk_select import MoeGroupTopKSelect
    from ejkernel.modules.operations.rms_norm import (
        RMSNormConfig,
        RMSNormGatedConfig,
        RMSNormGatedOperation,
        RMSNormOperation,
    )

    for sub in BaseOperationConfig.__subclasses__():
        assert isinstance(hash(sub()), int)

    assert hash(RMSNormConfig()) == hash(RMSNormConfig())
    assert hash(RMSNormGatedConfig()) == hash(RMSNormGatedConfig())
    assert RMSNormOperation.heuristic_cfg_shard_map_gpu is RMSNormOperation.heuristic_cfg_gpu
    assert RMSNormOperation.candidate_cfgs_shard_map_gpu is RMSNormOperation.candidate_cfgs_gpu
    assert RMSNormGatedOperation.heuristic_cfg_shard_map_gpu is RMSNormGatedOperation.heuristic_cfg_gpu
    assert RMSNormGatedOperation.candidate_cfgs_shard_map_gpu is RMSNormGatedOperation.candidate_cfgs_gpu
    assert MoeGroupTopKSelect.heuristic_cfg_shard_map_gpu is MoeGroupTopKSelect.heuristic_cfg_gpu
    assert MoeGroupTopKSelect.candidate_cfgs_shard_map_gpu is MoeGroupTopKSelect.candidate_cfgs_gpu


def test_cuda_sdpa_and_flash_cudnn_guards_reject_sm80_hd256_and_empty_batch(monkeypatch):
    """cuDNN eligibility guards cap head_dim<=128 (JAX 0.11 cuDNN bwd limit) and reject zero-sized batch/seq."""
    from ejkernel.kernels._cuda.scaled_dot_product_attention._interface import _is_cudnn_eligible

    q_hd256 = jax.ShapeDtypeStruct((2, 128, 8, 256), jnp.bfloat16)
    q_hd128 = jax.ShapeDtypeStruct((2, 128, 8, 128), jnp.bfloat16)
    q_empty = jax.ShapeDtypeStruct((0, 128, 8, 128), jnp.bfloat16)

    monkeypatch.setattr(tl_ffi, "get_gpu_compute_capability", lambda: 80)
    assert _is_cudnn_eligible(q_hd256, q_hd256, q_hd256, None, None, None, None, None) is False
    assert _is_cudnn_eligible(q_hd128, q_hd128, q_hd128, None, None, None, None, None) is True
    assert _is_cudnn_eligible(q_empty, q_empty, q_empty, None, None, None, None, None) is False

    monkeypatch.setattr(tl_ffi, "get_gpu_compute_capability", lambda: 103)
    assert _is_cudnn_eligible(q_hd256, q_hd256, q_hd256, None, None, None, None, None) is False
    assert _is_cudnn_eligible(q_hd128, q_hd128, q_hd128, None, None, None, None, None) is True
