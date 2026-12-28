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

"""Runtime dense-MLA paged DSA policy guards (pure Python metadata, no arrays)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from easydel.caching import MLARaggedPagesCacheView
from easydel.layers.attention._dsa import DeepSeekSparseAttention

pytestmark = pytest.mark.cpu_ok


class _ShapeStub:
    def __init__(self, shape: tuple[int, ...]):
        self.shape = shape
        self.ndim = len(shape)


def _make_dsa_stub(
    *,
    uses_shared_indexer: bool = False,
    index_topk: int = 2048,
    selection_chunk_size: int = 1,
    select_tail: bool = False,
    has_split_methods: bool = True,
    dsa_serving_ep_balance: bool = False,
) -> DeepSeekSparseAttention:
    dsa = object.__new__(DeepSeekSparseAttention)
    indexer = SimpleNamespace(
        selection_chunk_size=selection_chunk_size,
        config=SimpleNamespace(select_tail=select_tail),
    )
    if has_split_methods:
        indexer.update_pages = lambda *a, **kw: None
        indexer.score_and_select_from_pages = lambda *a, **kw: None
    dsa.__dict__["config"] = SimpleNamespace(dsa_serving_ep_balance=dsa_serving_ep_balance)
    dsa.__dict__["indexer"] = indexer
    dsa.__dict__["index_topk"] = index_topk
    dsa.__dict__["layer_idx"] = 0
    # Bypass property lookup on the uninitialized spx.Module by overriding on a dynamic subclass if needed.
    stub_cls = type(
        "_StubDSA",
        (DeepSeekSparseAttention,),
        {"uses_shared_indexer": property(lambda self: uses_shared_indexer)},
    )
    dsa.__class__ = stub_cls
    return dsa


def _make_view_and_meta(*, page_size: int = 32, pages_per_req: int = 128, qsl_ndim: int = 1):
    view = object.__new__(MLARaggedPagesCacheView)
    view.__dict__["metadata"] = SimpleNamespace(page_size=page_size, has_indexer_pages=True)
    qsl = _ShapeStub((5,) if qsl_ndim == 1 else (2, 5))
    meta = SimpleNamespace(
        pages_tables=_ShapeStub((4, pages_per_req)),
        query_start_loc=qsl,
    )
    return view, meta


@pytest.mark.parametrize("backend", ["gpu", "cuda"])
@pytest.mark.parametrize(
    ("selection_chunk_size", "select_tail", "expected"),
    [
        (1, False, True),
        (16, True, True),
        (16, False, False),
    ],
)
def test_runtime_dense_paged_mla_enables_on_gpu_prefill_with_exact_vacuity(
    monkeypatch, backend, selection_chunk_size, select_tail, expected
):
    import jax

    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    monkeypatch.delenv("FORCE_NATIVE_RUNTIME", raising=False)
    dsa = _make_dsa_stub(selection_chunk_size=selection_chunk_size, select_tail=select_tail)
    view, meta = _make_view_and_meta()
    assert (
        dsa._can_use_runtime_dense_paged_mla(
            view, meta, total_tokens=256, return_topk_indices=False, output_attentions=False
        )
        is expected
    )


@pytest.mark.parametrize("backend", ["tpu", "cpu"])
def test_runtime_dense_paged_mla_stays_off_non_gpu_backends(monkeypatch, backend):
    import jax

    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    monkeypatch.delenv("FORCE_NATIVE_RUNTIME", raising=False)
    dsa = _make_dsa_stub(selection_chunk_size=1)
    view, meta = _make_view_and_meta()
    assert not dsa._can_use_runtime_dense_paged_mla(
        view, meta, total_tokens=2048, return_topk_indices=False, output_attentions=False
    )


@pytest.mark.parametrize("total_tokens", [1, 4, 8, 16, 32, 64, 128, 255])
def test_runtime_dense_paged_mla_skips_decode_buckets(monkeypatch, total_tokens):
    """B=1..128 decode buckets stay off lax.cond to avoid per-layer ConditionalThunk D2H sync stalls."""
    import jax

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.delenv("FORCE_NATIVE_RUNTIME", raising=False)
    dsa = _make_dsa_stub(selection_chunk_size=1)
    view, meta = _make_view_and_meta()
    assert not dsa._can_use_runtime_dense_paged_mla(
        view, meta, total_tokens=total_tokens, return_topk_indices=False, output_attentions=False
    )


@pytest.mark.parametrize(
    ("dsa_overrides", "meta_overrides", "call_overrides", "force_native"),
    [
        ({"uses_shared_indexer": True}, {}, {}, False),
        ({"dsa_serving_ep_balance": True}, {}, {}, False),
        ({"has_split_methods": False}, {}, {}, False),
        ({}, {"qsl_ndim": 2}, {}, False),
        ({}, {}, {"return_topk_indices": True}, False),
        ({}, {}, {"output_attentions": True}, False),
        ({}, {}, {}, True),
    ],
)
def test_runtime_dense_paged_mla_respects_all_safety_guards(
    monkeypatch, dsa_overrides, meta_overrides, call_overrides, force_native
):
    import jax

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    if force_native:
        monkeypatch.setenv("FORCE_NATIVE_RUNTIME", "1")
    else:
        monkeypatch.delenv("FORCE_NATIVE_RUNTIME", raising=False)
    dsa = _make_dsa_stub(**dsa_overrides)
    view, meta = _make_view_and_meta(**meta_overrides)
    kwargs = dict(total_tokens=2048, return_topk_indices=False, output_attentions=False)
    kwargs.update(call_overrides)
    assert not dsa._can_use_runtime_dense_paged_mla(view, meta, **kwargs)


def test_static_vacuous_paged_selection_capacity_check():
    dsa = _make_dsa_stub(index_topk=2048, selection_chunk_size=16, select_tail=True)
    # 64 pages * 32 = 2048 <= 2048 -> statically vacuous
    view_fit, meta_fit = _make_view_and_meta(page_size=32, pages_per_req=64)
    assert dsa._is_vacuous_paged_selection(view_fit, meta_fit, return_topk_indices=False)
    # 128 pages * 32 = 4096 > 2048 -> not statically vacuous (handled by runtime check)
    view_big, meta_big = _make_view_and_meta(page_size=32, pages_per_req=128)
    assert not dsa._is_vacuous_paged_selection(view_big, meta_big, return_topk_indices=False)


def test_runtime_dense_paged_mla_rejects_implicit_array_kv_pages(monkeypatch):
    import jax
    from eformer.jaximus import ImplicitArray

    class _DummyImplicit(ImplicitArray):
        def materialize(self):
            return None

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.delenv("FORCE_NATIVE_RUNTIME", raising=False)
    dsa = _make_dsa_stub(selection_chunk_size=1)
    view, meta = _make_view_and_meta()
    view.__dict__["kv_pages"] = object.__new__(_DummyImplicit)
    assert not dsa._can_use_runtime_dense_paged_mla(
        view, meta, total_tokens=2048, return_topk_indices=False, output_attentions=False
    )


def _walk_jaxpr_eqns(jaxpr):
    for eqn in jaxpr.eqns:
        yield eqn
        for key in ("call_jaxpr", "jaxpr"):
            sub = eqn.params.get(key)
            if sub is not None:
                yield from _walk_jaxpr_eqns(getattr(sub, "jaxpr", sub))
        for key in ("branches",):
            for branch in eqn.params.get(key, ()):
                yield from _walk_jaxpr_eqns(getattr(branch, "jaxpr", branch))


def test_runtime_dense_paged_switch_writes_kv_once_outside_switch_abstract():
    """Abstract jaxpr check (no execution): production write_mla_ragged_kv_pages + read-only MLA switch has zero kv_pages copy."""
    import jax
    import jax.numpy as jnp
    from easydel.caching import MLARaggedPagesCacheView, RaggedPagesMetadata
    from easydel.infra import EasyDeLBaseConfig
    from easydel.operations import OperationMetadata
    from easydel.operations.kernels.multi_latent_ragged_page_attention import (
        MultiLatentRaggedPageAttnV2,
        write_mla_ragged_kv_pages,
    )
    from ejkernel.modules.operations.configs import (
        MultiLatentRaggedPageAttentionV2Config,
        SparseMultiLatentRaggedPageAttentionConfig,
    )

    total_tokens = 256
    max_num_seqs = 8
    pages_per_seq = 16
    num_pages = 128
    page_size = 32
    kv_packing = 2
    nope_dim = 512
    pe_dim = 64
    cache_dim = 640
    num_heads = 16

    base_config = EasyDeLBaseConfig(
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
        operation_configs={
            "multi_latent_ragged_page_attention_v2": MultiLatentRaggedPageAttentionV2Config(
                platform="xla", backend="any"
            ),
            "sparse_multi_latent_ragged_page_attention": SparseMultiLatentRaggedPageAttentionConfig(
                platform="xla", backend="any"
            ),
        },
    )
    op_meta = OperationMetadata(
        runtime_dtype=jnp.bfloat16,
        runtime_softmax_dtype=jnp.float32,
        base_config=base_config,
    )
    mesh = op_meta.mesh
    resolver = op_meta.runtime_sharding_resolver
    op = MultiLatentRaggedPageAttnV2(op_meta)
    cache_cfg = SimpleNamespace(page_size=page_size, data_parallel_size=1)

    def _trace_production_switch(
        kv_pages_in, keys_values, keys_pe, q_nope, q_pe, kv_lens, pages_tables, qsl, dist, selected, selected_prefix
    ):
        view_in = MLARaggedPagesCacheView(metadata=cache_cfg, layer_index=0, kv_pages=kv_pages_in)
        meta_full = RaggedPagesMetadata(
            pages_tables=pages_tables,
            context_lens=kv_lens,
            query_start_loc=qsl,
            num_seqs=dist[2:3],
            request_distribution=dist,
            num_slices_per_kv_cache_update_page=1,
            page_size=page_size,
            version="v3",
        )
        # 1) Single KV write strictly BEFORE jax.lax.switch (exact production call).
        kv_pages_updated = write_mla_ragged_kv_pages(
            keys_values=keys_values,
            keys_pe=keys_pe,
            cache_view=view_in,
            cache_metadata=meta_full,
            mesh=mesh,
            runtime_sharding_resolver=resolver,
        )
        view_ro = view_in.replace(kv_pages=kv_pages_updated)

        branch_idx, num_prefix_seqs, prefix_tok_end = DeepSeekSparseAttention._classify_runtime_paged_dsa_branch(
            kv_lens, qsl, dist[2], index_topk=2048, prefix_cap=max_num_seqs
        )

        # 2) All 3 switch branches run MultiLatentRaggedPageAttnV2 with write_kv_cache=False
        #    and return ONLY latent_out (never kv_pages).
        def _b0(op_args):
            kv_b = op_args
            out = op.forward_core(
                queries_nope=q_nope,
                queries_pe=q_pe,
                keys_values=keys_values,
                keys_pe=keys_pe,
                cache_view=view_ro.replace(kv_pages=kv_b),
                cache_metadata=meta_full,
                write_kv_cache=False,
            )
            return out.attention_outputs

        def _b1(op_args):
            kv_b = op_args
            dense = op.forward_core(
                queries_nope=q_nope,
                queries_pe=q_pe,
                keys_values=keys_values,
                keys_pe=keys_pe,
                cache_view=view_ro.replace(kv_pages=kv_b),
                cache_metadata=meta_full,
                write_kv_cache=False,
            ).attention_outputs
            prefix_qsl = jnp.where(jnp.arange(max_num_seqs + 1, dtype=jnp.int32) <= num_prefix_seqs, qsl, prefix_tok_end)
            prefix_dist = jnp.stack([num_prefix_seqs, num_prefix_seqs, num_prefix_seqs]).astype(jnp.int32)
            meta_prefix = meta_full.replace(query_start_loc=prefix_qsl, request_distribution=prefix_dist)
            sparse_prefix = op.forward_core(
                queries_nope=q_nope[:max_num_seqs],
                queries_pe=q_pe[:max_num_seqs],
                keys_values=keys_values[:max_num_seqs],
                keys_pe=keys_pe[:max_num_seqs],
                cache_view=view_ro.replace(kv_pages=kv_b),
                cache_metadata=meta_prefix,
                sparse_selected=selected_prefix,
                sparse_chunk_size=1,
                write_kv_cache=False,
            ).attention_outputs
            mask = (jnp.arange(max_num_seqs, dtype=jnp.int32) < prefix_tok_end)[:, None, None]
            merged_prefix = jnp.where(mask, sparse_prefix, dense[:max_num_seqs])
            return jnp.concatenate([merged_prefix, dense[max_num_seqs:]], axis=0)

        def _b2(op_args):
            kv_b = op_args
            return op.forward_core(
                queries_nope=q_nope,
                queries_pe=q_pe,
                keys_values=keys_values,
                keys_pe=keys_pe,
                cache_view=view_ro.replace(kv_pages=kv_b),
                cache_metadata=meta_full,
                sparse_selected=selected,
                sparse_chunk_size=1,
                write_kv_cache=False,
            ).attention_outputs

        latent_out = jax.lax.switch(branch_idx, (_b0, _b1, _b2), kv_pages_updated)
        return latent_out, kv_pages_updated

    avals = (
        jax.ShapeDtypeStruct((num_pages, page_size // kv_packing, kv_packing, cache_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((total_tokens, nope_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((total_tokens, pe_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((total_tokens, num_heads, nope_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((total_tokens, num_heads, pe_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((max_num_seqs,), jnp.int32),
        jax.ShapeDtypeStruct((max_num_seqs, pages_per_seq), jnp.int32),
        jax.ShapeDtypeStruct((max_num_seqs + 1,), jnp.int32),
        jax.ShapeDtypeStruct((3,), jnp.int32),
        jax.ShapeDtypeStruct((total_tokens, 16), jnp.int32),
        jax.ShapeDtypeStruct((max_num_seqs, 16), jnp.int32),
    )
    closed = jax.make_jaxpr(_trace_production_switch)(*avals)
    jaxpr = closed.jaxpr

    # 1) kv_pages_in (invars[0]) has a SINGLE top-level consumer (write_mla_ragged_kv_pages),
    #    strictly before the 3-way cond -> guaranteed in-place buffer donation.
    kv_in_var = jaxpr.invars[0]
    kv_in_users = [idx for idx, eqn in enumerate(jaxpr.eqns) if kv_in_var in eqn.invars]
    cond_indices = [idx for idx, eqn in enumerate(jaxpr.eqns) if eqn.primitive.name == "cond"]
    assert len(kv_in_users) == 1
    assert len(cond_indices) == 1
    assert kv_in_users[0] < cond_indices[0]
    write_eqns = list(_walk_jaxpr_eqns(jaxpr.eqns[kv_in_users[0]].params["jaxpr"]))
    assert any(eqn.primitive.name == "scatter" for eqn in write_eqns)

    # 2) The 3-way cond returns ONLY latent_out (never kv_pages) and contains ZERO scatters
    #    and ZERO donated pjit/ejit calls targeting kv_pages across all 3 branches.
    cond_eqn = jaxpr.eqns[cond_indices[0]]
    assert len(cond_eqn.outvars) == 1
    assert cond_eqn.outvars[0].aval.shape == (total_tokens, num_heads, nope_dim)
    for branch_closed in cond_eqn.params["branches"]:
        for sub_eqn in _walk_jaxpr_eqns(branch_closed.jaxpr):
            assert sub_eqn.primitive.name != "scatter", f"Unexpected scatter inside switch branch: {sub_eqn}"
            if sub_eqn.primitive.name in ("jit", "pjit"):
                assert not any(sub_eqn.params.get("donated_invars", ())), (
                    f"Unexpected donated_invars inside read-only switch branch: {sub_eqn.params['donated_invars']}"
                )
