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

"""Pure-Python routing contracts for paged QSA v3 deferred execution (no array compute)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from easydel.caching.qsa import PagedQSACacheView
from easydel.layers.indexer import _qsa_attention as qsa_mod

pytestmark = pytest.mark.cpu_ok


class _ShapeStub:
    def __init__(self, shape: tuple[int, ...], dtype: str = "bfloat16"):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype

    def astype(self, _dtype):
        return self

    def reshape(self, *shape):
        return _ShapeStub(shape, self.dtype)


def _make_mask_stub(
    *,
    all_valid: bool = False,
    padding_only: bool = False,
    attention_mask: object = None,
    q_segment_ids: object = None,
    kv_segment_ids: object = None,
    sliding_window_baked_in: bool = False,
    chunked_mask_baked_in: bool = False,
    token_type_ids_baked_in: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        all_valid=all_valid,
        padding_only=padding_only,
        _attention_mask=attention_mask,
        _q_segment_ids=q_segment_ids,
        _kv_segment_ids=kv_segment_ids,
        sliding_window_baked_in=sliding_window_baked_in,
        chunked_mask_baked_in=chunked_mask_baked_in,
        token_type_ids_baked_in=token_type_ids_baked_in,
    )


def _make_paged_view_stub() -> PagedQSACacheView:
    view = object.__new__(PagedQSACacheView)
    view.__dict__["kv_pages"] = _ShapeStub((8, 64, 2, 2, 256))
    view.__dict__["indexer_key_pages"] = _ShapeStub((8, 64, 64))
    view.__dict__["mrope_position_pages"] = _ShapeStub((8, 64, 3), dtype="int32")
    view.__dict__["indexer_block_pages"] = _ShapeStub((8, 16, 64))
    view.__dict__["metadata"] = SimpleNamespace(k_headdim=256, v_headdim=256)
    return view


def test_has_custom_paged_constraints_allows_synthesized_all_valid_mask_info():
    """``MaskInfo.dynamic_init(input_ids=...)`` sets ``all_valid=True`` with segment tensors."""
    assert not qsa_mod._has_custom_paged_constraints(None)
    synthesized = _make_mask_stub(
        all_valid=True,
        padding_only=True,
        q_segment_ids=object(),
        kv_segment_ids=object(),
    )
    assert not qsa_mod._has_custom_paged_constraints(synthesized)


def test_has_custom_paged_constraints_rejects_real_masks_segments_baked_and_bias():
    """Explicit masks, packed segments, baked masks, and biases must disable the dense v3 shortcut."""
    assert qsa_mod._has_custom_paged_constraints(None, bias=object())
    assert qsa_mod._has_custom_paged_constraints(
        _make_mask_stub(all_valid=True, padding_only=True, q_segment_ids=object(), kv_segment_ids=object()),
        bias=object(),
    )
    # Explicit 2D padding mask or packed segment ids: all_valid=False with non-None segment tensors.
    assert qsa_mod._has_custom_paged_constraints(
        _make_mask_stub(all_valid=False, padding_only=True, q_segment_ids=object(), kv_segment_ids=object())
    )
    assert qsa_mod._has_custom_paged_constraints(
        _make_mask_stub(all_valid=False, padding_only=False, q_segment_ids=object(), kv_segment_ids=object())
    )
    # Custom 4D mask overrides even if all_valid were set.
    assert qsa_mod._has_custom_paged_constraints(
        _make_mask_stub(all_valid=True, padding_only=False, attention_mask=object())
    )
    # Baked-in masks always force custom handling.
    assert qsa_mod._has_custom_paged_constraints(_make_mask_stub(all_valid=True, sliding_window_baked_in=True))
    assert qsa_mod._has_custom_paged_constraints(_make_mask_stub(all_valid=True, chunked_mask_baked_in=True))
    assert qsa_mod._has_custom_paged_constraints(_make_mask_stub(all_valid=True, token_type_ids_baked_in=True))


@pytest.mark.parametrize(
    ("mask_info", "expect_deferred"),
    [
        (None, True),
        (
            _make_mask_stub(all_valid=True, padding_only=True, q_segment_ids=object(), kv_segment_ids=object()),
            True,
        ),
        (
            _make_mask_stub(all_valid=False, padding_only=True, q_segment_ids=object(), kv_segment_ids=object()),
            False,
        ),
        (
            _make_mask_stub(all_valid=False, padding_only=False, attention_mask=object()),
            False,
        ),
    ],
)
def test_qsa_prepare_cached_attention_routes_deferred_v3(monkeypatch, mask_info, expect_deferred):
    """Synthesized ``all_valid`` masks enter ``qsa_paged_indexer_update``; real masks fall back to select."""
    calls: list[str] = []
    view = _make_paged_view_stub()
    meta = SimpleNamespace(version="v3", request_distribution=object(), page_size=64)

    def _fake_update(*_args, **_kwargs):
        calls.append("update")
        return SimpleNamespace(tag="ctx"), view

    def _fake_select(*_args, **_kwargs):
        calls.append("select")
        return SimpleNamespace(tag="sel"), view

    monkeypatch.setattr(qsa_mod, "qsa_paged_indexer_update", _fake_update)
    monkeypatch.setattr(qsa_mod, "qsa_paged_indexer_select", _fake_select)

    state = qsa_mod.qsa_prepare_cached_attention(
        indexer=SimpleNamespace(),
        rotary=SimpleNamespace(),
        num_heads=16,
        hidden_states=_ShapeStub((1, 16, 128)),
        mask_info=mask_info,
        position_ids=_ShapeStub((1, 16), dtype="int32"),
        cache_view=view,
        cache_metadata=meta,
    )
    if expect_deferred:
        assert calls == ["update"]
        assert state.paged_context is not None
        assert state.paged_selected is None
    else:
        assert calls == ["select"]
        assert state.paged_selected is not None
        assert state.paged_context is None


@pytest.mark.parametrize(
    ("pages_per_seq", "total_tokens", "gpu_direct", "all_within_budget", "expected_route"),
    [
        # Statically within budget (4 * 64 = 256 <= 2048): always direct dense without lax.cond.
        (4, 16, True, True, "direct_dense"),
        (4, 512, True, True, "direct_dense"),
        # Above static table capacity (64 * 64 = 4096 > 2048):
        # GPU decode / small batches (< 256) bypass lax.cond and run _sparse_qsa_branch directly.
        (64, 1, True, True, "direct_sparse"),
        (64, 64, True, True, "direct_sparse"),
        (64, 128, True, False, "direct_sparse"),
        (64, 255, True, True, "direct_sparse"),
        # GPU large prefill (>= 256) uses lax.cond so in-budget prefill hits dense Q-tiled RPA v3.
        (64, 256, True, True, "cond_dense"),
        (64, 512, True, True, "cond_dense"),
        (64, 2048, True, False, "cond_sparse"),
        # Non-GPU / non-inference mode always uses lax.cond above static table capacity.
        (64, 4, False, True, "cond_dense"),
        (64, 4, False, False, "cond_sparse"),
    ],
)
def test_qsa_paged_v3_attention_gpu_threshold_routing(
    monkeypatch,
    pages_per_seq,
    total_tokens,
    gpu_direct,
    all_within_budget,
    expected_route,
):
    """Verify static-budget bypass, decode zero-sync direct sparse, and prefill lax.cond dense routing."""
    import jax

    events: list[str] = []

    class _FakeView:
        def __init__(self, kv_pages):
            self.kv_pages = kv_pages
            self.indexer_block_pages = _ShapeStub((8, 16, 64))

        def replace(self, **kwargs):
            return _FakeView(kwargs.get("kv_pages", self.kv_pages))

    class _FakePerformer:
        def forward(self, *, query_states, cache_view, **_kwargs):
            events.append("dense")
            return SimpleNamespace(attention_outputs=query_states, cache_view=cache_view)

    def _fake_sparse_rope(*_args, **_kwargs):
        return _ShapeStub((1, total_tokens, 64)), _ShapeStub((1, total_tokens, 64))

    def _fake_apply_partial_rope(x, *_args, **_kwargs):
        return x

    def _fake_paged_block_topk(*_args, **_kwargs):
        events.append("sparse")
        return _ShapeStub((total_tokens, 512), dtype="int32")

    def _fake_write_kv(_k, _v, view, _meta):
        return view

    def _fake_block_gather(q, *_args, **_kwargs):
        return q

    def _fake_cond(pred, true_fn, false_fn, operand):
        events.append("cond")
        return true_fn(operand) if pred else false_fn(operand)

    class _FakeLogical:
        def __add__(self, _other):
            return self

    class _FakeRows:
        def transpose(self, *_args):
            return self

        def __getitem__(self, _idx):
            return self

    monkeypatch.setattr(qsa_mod, "_gpu_tilelang_qsa_direct_enabled", lambda: gpu_direct)
    monkeypatch.setattr(qsa_mod, "_qsa_indexer_kernel_mesh", lambda *_a, **_k: None)
    monkeypatch.setattr(qsa_mod, "_compute_rotary_cos_sin", _fake_sparse_rope)
    monkeypatch.setattr(qsa_mod, "apply_partial_rope", _fake_apply_partial_rope)
    monkeypatch.setattr(qsa_mod, "paged_block_topk", _fake_paged_block_topk)
    monkeypatch.setattr(qsa_mod, "qsa_write_v3_paged_kv", _fake_write_kv)
    monkeypatch.setattr(qsa_mod, "qsa_paged_block_gather_attention", _fake_block_gather)
    monkeypatch.setattr(qsa_mod.jnp, "maximum", lambda x, _y: x)
    monkeypatch.setattr(jax.lax, "cond", _fake_cond)

    class _DivFakeLogical(_FakeLogical):
        def __floordiv__(self, _other):
            return self

    indexer = SimpleNamespace(compress_ratio=4, token_budget=2048, index_n_heads=4, block_topk=512, precision=None)
    view = _FakeView(_ShapeStub((8, 64, 2, 2, 256)))
    meta = SimpleNamespace(page_size=64)
    ctx = qsa_mod.QSAPagedContext(
        all_within_budget=all_within_budget,
        q=_ShapeStub((1, total_tokens, 4, 64)),
        rows=_FakeRows(),
        tables=_ShapeStub((1, pages_per_seq), dtype="int32"),
        req=_ShapeStub((total_tokens,), dtype="int32"),
        logical=_DivFakeLogical(),
        valid=_ShapeStub((total_tokens,), dtype="bool"),
    )
    q = _ShapeStub((1, total_tokens, 16, 256))
    k = _ShapeStub((1, total_tokens, 2, 256))
    v = _ShapeStub((1, total_tokens, 2, 256))

    qsa_mod.qsa_paged_v3_attention(
        indexer=indexer,
        rotary=SimpleNamespace(),
        attention_performer=_FakePerformer(),
        query_states=q,
        key_states=k,
        value_states=v,
        mode=None,
        cache_view=view,
        cache_metadata=meta,
        paged_context=ctx,
        head_dim=256,
        num_heads=16,
    )
    expected_events = {
        "direct_dense": ["dense"],
        "direct_sparse": ["sparse"],
        "cond_dense": ["cond", "dense"],
        "cond_sparse": ["cond", "sparse"],
    }[expected_route]
    assert events == expected_events


class _NpAtSetter:
    def __init__(self, arr: "_NpArray", key):
        self._arr = arr
        self._key = key

    def set(self, value) -> "_NpArray":
        import numpy as np

        out = self._arr._data.copy()
        out[self._key] = value._data if isinstance(value, _NpArray) else np.asarray(value)
        return _NpArray(out)


class _NpAtProxy:
    def __init__(self, arr: "_NpArray"):
        self._arr = arr

    def __getitem__(self, key) -> _NpAtSetter:
        return _NpAtSetter(self._arr, key)


class _NpArray:
    """Pure-NumPy array wrapper supporting ``.at[...].set(...)`` for CPU-safe routing tests."""

    def __init__(self, data):
        import numpy as np

        self._data = np.asarray(data)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    @property
    def ndim(self) -> int:
        return self._data.ndim

    @property
    def dtype(self):
        return self._data.dtype

    @property
    def at(self) -> _NpAtProxy:
        return _NpAtProxy(self)

    def astype(self, dtype) -> "_NpArray":
        return _NpArray(self._data.astype(dtype))

    def reshape(self, *shape) -> "_NpArray":
        return _NpArray(self._data.reshape(*shape))

    def transpose(self, *axes) -> "_NpArray":
        return _NpArray(self._data.transpose(*axes))

    def __getitem__(self, key):
        return _NpArray(self._data[key])

    def __add__(self, other):
        rhs = other._data if isinstance(other, _NpArray) else other
        return _NpArray(self._data + rhs)

    def __floordiv__(self, other):
        rhs = other._data if isinstance(other, _NpArray) else other
        return _NpArray(self._data // rhs)

    def __gt__(self, other):
        rhs = other._data if isinstance(other, _NpArray) else other
        return _NpArray(self._data > rhs)

    def __and__(self, other):
        rhs = other._data if isinstance(other, _NpArray) else other
        return _NpArray(self._data & rhs)

    def __invert__(self):
        return _NpArray(~self._data)

    def __int__(self) -> int:
        return int(self._data)

    def __bool__(self) -> bool:
        return bool(self._data)


def _make_np_jnp_shim():
    import numpy as np

    def _raw(x):
        return x._data if isinstance(x, _NpArray) else x

    return SimpleNamespace(
        float32=np.float32,
        int32=lambda x: _NpArray(np.int32(_raw(x))),
        any=lambda x: _NpArray(np.any(_raw(x))),
        where=lambda cond, a, b: _NpArray(np.where(_raw(cond), _raw(a), _raw(b))),
        concatenate=lambda arrs, axis=0: _NpArray(np.concatenate([_raw(a) for a in arrs], axis=axis)),
        maximum=lambda a, b: _NpArray(np.maximum(_raw(a), _raw(b))),
    )


@pytest.mark.parametrize(
    "scenario",
    [
        "all_within_budget",
        "mixed_decode_prefix_plus_in_budget_prefill",
        "prefill_starts_inside_prefix_cap_and_crosses",
        "full_sparse_over_budget_tail",
    ],
)
def test_qsa_paged_v3_attention_gpu_prefill_3way_switch_and_merge(monkeypatch, scenario):
    """Verify the 3-way GPU prefill switch (dense / prefix-sparse+dense / full-sparse) with exact masking."""
    import jax
    import numpy as np

    total = 512
    prefix_cap = 64
    token_budget = 2048
    ratio = 4
    num_heads = 2
    head_dim = 4

    logical_np = np.zeros((total,), dtype=np.int32)
    req_np = np.zeros((total,), dtype=np.int32)
    valid_np = np.zeros((total,), dtype=np.bool_)

    if scenario == "all_within_budget":
        # 2 in-budget prefill sequences (200 tokens each, logical < 2048), 112 padded tail slots.
        valid_np[:400] = True
        req_np[:200] = 0
        req_np[200:400] = 1
        logical_np[:200] = np.arange(200, dtype=np.int32)
        logical_np[200:400] = np.arange(200, dtype=np.int32)
        expected_branch = 0
    elif scenario == "mixed_decode_prefix_plus_in_budget_prefill":
        # 10 decode tokens at 0..9 (kv_len=2049..2058 > 2048) + in-budget prefill at 10..480 (logical=0..470).
        valid_np[:480] = True
        req_np[:10] = np.arange(10, dtype=np.int32)
        logical_np[:10] = 2048 + np.arange(10, dtype=np.int32)  # logical + 1 = 2049..2058 > 2048
        req_np[10:480] = 10
        logical_np[10:480] = np.arange(470, dtype=np.int32)
        expected_branch = 1
    elif scenario == "prefill_starts_inside_prefix_cap_and_crosses":
        # Mixed decode inside 0..5: slots 0,2,5 over-budget, slots 1,3,4 in-budget decode,
        # plus prefill seq starting at token 6 (< prefix_cap=64) and crossing prefix_cap to 450
        # with logical=1600..2043 (all <= 2048), plus padded tail 450..511.
        valid_np[:450] = True
        req_np[:6] = np.arange(6, dtype=np.int32)
        logical_np[:6] = np.array([2050, 500, 2100, 1024, 2047, 3000], dtype=np.int32)
        req_np[6:450] = 6
        logical_np[6:450] = 1600 + np.arange(444, dtype=np.int32)  # max logical+1 = 2044 <= 2048
        expected_branch = 1
    else:
        # Genuine over-budget prefill crossing token_budget past prefix_cap (logical >= 2048 at t >= 64).
        valid_np[:400] = True
        req_np[:400] = 0
        logical_np[:400] = 1900 + np.arange(400, dtype=np.int32)
        expected_branch = 2

    all_within_budget = bool(np.all((logical_np + 1 <= token_budget) | ~valid_np))
    dense_marker = 7.0
    sparse_marker = 3.0
    dense_kv_sentinel = object()
    sparse_kv_sentinel = object()
    recorded: dict[str, object] = {"events": [], "write_kv_calls": 0}

    class _FakeView:
        def __init__(self, kv_pages):
            self.kv_pages = kv_pages
            self.indexer_block_pages = _ShapeStub((8, 16, 64))

        def replace(self, **kwargs):
            return _FakeView(kwargs.get("kv_pages", self.kv_pages))

    class _FakePerformer:
        def forward(self, *, query_states, cache_view, **_kwargs):
            recorded["events"].append(("dense", query_states.shape[1]))
            out = _NpArray(np.full(query_states.shape, dense_marker, dtype=np.float32))
            return SimpleNamespace(attention_outputs=out, cache_view=cache_view.replace(kv_pages=dense_kv_sentinel))

    def _fake_rope(_rotary, rows, dtype=None):
        _ = dtype
        n = rows.shape[1]
        return _NpArray(np.ones((1, n, 4), dtype=np.float32)), _NpArray(np.zeros((1, n, 4), dtype=np.float32))

    def _fake_paged_block_topk(q_flat, _block_pages, _tables, req_in, reachable_in, _k, **_kwargs):
        recorded["events"].append(("topk", q_flat.shape[0]))
        recorded["topk_req"] = req_in._data.copy()
        recorded["topk_reachable"] = reachable_in._data.copy()
        return _NpArray(np.zeros((q_flat.shape[0], 16), dtype=np.int32))

    def _fake_write_kv(_k, _v, view, _meta):
        recorded["write_kv_calls"] += 1
        return view.replace(kv_pages=sparse_kv_sentinel)

    def _fake_block_gather(q_in, branch_view, _meta, _block_ids, *, req, logical, valid, **_kwargs):
        recorded["events"].append(("gather", q_in.shape[1]))
        recorded["gather_kv_pages"] = branch_view.kv_pages
        recorded["gather_req"] = req._data.copy()
        recorded["gather_logical"] = logical._data.copy()
        recorded["gather_valid"] = valid._data.copy()
        # Produce distinct per-token marker on valid=True slots and NaN-free 0 on valid=False slots.
        out = np.where(
            valid._data[None, :, None, None],
            sparse_marker + np.arange(q_in.shape[1], dtype=np.float32)[None, :, None, None] * 1e-3,
            0.0,
        )
        out = np.broadcast_to(out, q_in.shape).copy()
        return _NpArray(out)

    def _fake_switch(index, branches, operand):
        idx = int(index)
        recorded["switch_idx"] = idx
        return branches[idx](operand)

    def _forbid_cond(*_args, **_kwargs):
        raise AssertionError("Expected 3-way jax.lax.switch, not jax.lax.cond")

    monkeypatch.setattr(qsa_mod, "_gpu_tilelang_qsa_direct_enabled", lambda: True)
    monkeypatch.setattr(qsa_mod, "_qsa_indexer_kernel_mesh", lambda *_a, **_k: None)
    monkeypatch.setattr(qsa_mod, "_compute_rotary_cos_sin", _fake_rope)
    monkeypatch.setattr(qsa_mod, "apply_partial_rope", lambda x, *_a, **_k: x)
    monkeypatch.setattr(qsa_mod, "paged_block_topk", _fake_paged_block_topk)
    monkeypatch.setattr(qsa_mod, "qsa_write_v3_paged_kv", _fake_write_kv)
    monkeypatch.setattr(qsa_mod, "qsa_paged_block_gather_attention", _fake_block_gather)
    monkeypatch.setattr(qsa_mod, "jnp", _make_np_jnp_shim())
    monkeypatch.setattr(jax.lax, "switch", _fake_switch)
    monkeypatch.setattr(jax.lax, "cond", _forbid_cond)

    indexer = SimpleNamespace(
        compress_ratio=ratio,
        token_budget=token_budget,
        index_n_heads=2,
        block_topk=512,
        precision=None,
    )
    view = _FakeView(_ShapeStub((8, 64, 2, 2, 256)))
    meta = SimpleNamespace(page_size=64, query_start_loc=_ShapeStub((prefix_cap + 1,), dtype="int32"))
    ctx = qsa_mod.QSAPagedContext(
        all_within_budget=_NpArray(all_within_budget),
        q=_NpArray(np.ones((1, total, 2, 4), dtype=np.float32)),
        rows=_NpArray(np.zeros((total, 3), dtype=np.int32)),
        tables=_ShapeStub((prefix_cap, 64), dtype="int32"),  # 64 * 64 = 4096 > 2048
        req=_NpArray(req_np),
        logical=_NpArray(logical_np),
        valid=_NpArray(valid_np),
    )
    q = _NpArray(np.ones((1, total, num_heads, head_dim), dtype=np.float32))
    k = _NpArray(np.ones((1, total, 1, head_dim), dtype=np.float32))
    v = _NpArray(np.ones((1, total, 1, head_dim), dtype=np.float32))

    out, out_view = qsa_mod.qsa_paged_v3_attention(
        indexer=indexer,
        rotary=SimpleNamespace(),
        attention_performer=_FakePerformer(),
        query_states=q,
        key_states=k,
        value_states=v,
        mode=None,
        cache_view=view,
        cache_metadata=meta,
        paged_context=ctx,
        head_dim=head_dim,
        num_heads=num_heads,
    )

    assert recorded["switch_idx"] == expected_branch
    if expected_branch == 0:
        assert recorded["events"] == [("dense", total)]
        assert recorded["write_kv_calls"] == 0
        assert out_view.kv_pages is dense_kv_sentinel
        np.testing.assert_array_equal(out._data, dense_marker)
    elif expected_branch == 1:
        # Dense runs once on full batch, topk+gather run ONLY on prefix_cap without duplicate KV write.
        assert recorded["events"] == [("dense", total), ("topk", prefix_cap), ("gather", prefix_cap)]
        assert recorded["write_kv_calls"] == 0
        assert recorded["gather_kv_pages"] is dense_kv_sentinel
        assert out_view.kv_pages is dense_kv_sentinel

        expected_over_p = valid_np[:prefix_cap] & (logical_np[:prefix_cap] + 1 > token_budget)
        expected_reachable_p = np.where(expected_over_p, np.maximum(logical_np[:prefix_cap] + 1, 0) // ratio, 0)
        np.testing.assert_array_equal(recorded["topk_req"], req_np[:prefix_cap])
        np.testing.assert_array_equal(recorded["topk_reachable"], expected_reachable_p)
        np.testing.assert_array_equal(recorded["gather_req"], req_np[:prefix_cap])
        np.testing.assert_array_equal(recorded["gather_logical"], logical_np[:prefix_cap])
        np.testing.assert_array_equal(recorded["gather_valid"], expected_over_p)

        # Verify exact token-level merge: only over-budget prefix slots are overwritten; all in-budget
        # slots (both < prefix_cap and >= prefix_cap) and padded tail retain dense_out verbatim.
        expected_out = np.full((1, total, num_heads, head_dim), dense_marker, dtype=np.float32)
        for t in range(prefix_cap):
            if expected_over_p[t]:
                expected_out[0, t] = sparse_marker + t * 1e-3
        np.testing.assert_allclose(out._data, expected_out, rtol=0.0, atol=0.0)
    else:
        assert recorded["events"] == [("topk", total), ("gather", total)]
        assert recorded["write_kv_calls"] == 1
        assert recorded["gather_kv_pages"] is sparse_kv_sentinel
        assert out_view.kv_pages is sparse_kv_sentinel


@pytest.mark.parametrize(
    ("gpu_direct", "qsl_shape", "max_seqs"),
    [
        (False, (65,), 64),  # TPU / non-GPU inference -> 2-way cond
        (True, (2, 65), 64),  # 2-D query_start_loc -> 2-way cond
        (True, (513,), 512),  # prefix_cap == total -> 2-way cond
    ],
)
def test_qsa_paged_v3_attention_non_1d_qsl_or_non_gpu_keeps_2way_cond(monkeypatch, gpu_direct, qsl_shape, max_seqs):
    """Non-1D ``query_start_loc`` or non-GPU backends (TPU/CPU) preserve the exact 2-way ``lax.cond``."""
    import jax

    events: list[str] = []

    class _FakeView:
        def __init__(self, kv_pages):
            self.kv_pages = kv_pages
            self.indexer_block_pages = _ShapeStub((8, 16, 64))

        def replace(self, **kwargs):
            return _FakeView(kwargs.get("kv_pages", self.kv_pages))

    class _FakePerformer:
        def forward(self, *, query_states, cache_view, **_kwargs):
            events.append("dense")
            return SimpleNamespace(attention_outputs=query_states, cache_view=cache_view)

    def _fake_cond(pred, true_fn, false_fn, operand):
        events.append("cond")
        return true_fn(operand) if pred else false_fn(operand)

    def _forbid_switch(*_args, **_kwargs):
        raise AssertionError("Expected 2-way jax.lax.cond, not jax.lax.switch")

    monkeypatch.setattr(qsa_mod, "_gpu_tilelang_qsa_direct_enabled", lambda: gpu_direct)
    monkeypatch.setattr(qsa_mod, "_qsa_indexer_kernel_mesh", lambda *_a, **_k: None)
    monkeypatch.setattr(jax.lax, "cond", _fake_cond)
    monkeypatch.setattr(jax.lax, "switch", _forbid_switch)

    indexer = SimpleNamespace(compress_ratio=4, token_budget=2048, index_n_heads=4, block_topk=512, precision=None)
    view = _FakeView(_ShapeStub((8, 64, 2, 2, 256)))
    meta = SimpleNamespace(page_size=64, query_start_loc=_ShapeStub(qsl_shape, dtype="int32"))
    ctx = qsa_mod.QSAPagedContext(
        all_within_budget=True,
        q=_ShapeStub((1, 512, 4, 64)),
        rows=_ShapeStub((512, 3), dtype="int32"),
        tables=_ShapeStub((max_seqs, 64), dtype="int32"),
        req=_ShapeStub((512,), dtype="int32"),
        logical=_ShapeStub((512,), dtype="int32"),
        valid=_ShapeStub((512,), dtype="bool"),
    )
    q = _ShapeStub((1, 512, 16, 256))
    k = _ShapeStub((1, 512, 2, 256))
    v = _ShapeStub((1, 512, 2, 256))

    qsa_mod.qsa_paged_v3_attention(
        indexer=indexer,
        rotary=SimpleNamespace(),
        attention_performer=_FakePerformer(),
        query_states=q,
        key_states=k,
        value_states=v,
        mode=None,
        cache_view=view,
        cache_metadata=meta,
        paged_context=ctx,
        head_dim=256,
        num_heads=16,
    )
    assert events == ["cond", "dense"]
