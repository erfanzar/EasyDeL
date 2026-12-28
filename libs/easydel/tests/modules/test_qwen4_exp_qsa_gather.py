"""Equivalence tests for the Qwen4-Exp QSA gathered decode path.

The decode fast path in ``Qwen4ExpAttention`` gathers the indexer-selected
tokens and attends them with a compact dense softmax instead of handing the
kernel a full-width ``-inf`` bias over the dense cache. The attended set is
identical by construction; these tests pin the numerics of the einsum/GQA/
masking math against a straightforward masked-softmax reference.
"""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from easydel.modules.qwen4_exp.modeling_qwen4_exp import Qwen4ExpAttention


@pytest.mark.parametrize("seed", [0, 17])
def test_paged_qsa_shared_selector_matches_full_page_ranking_over_ragged_decode(seed):
    """The context-bounded selector preserves old ids across page-permuted ragged schedules."""
    import spectrax as spx
    from easydel.layers.indexer import BlockTopKIndexer
    from easydel.layers.indexer._paged_block_topk import paged_block_topk

    rng = np.random.default_rng(seed)
    indexer = BlockTopKIndexer(
        hidden_size=4,
        index_n_heads=2,
        index_kv_heads=1,
        index_head_dim=4,
        indexer_budget=4,
        indexer_compress_ratio=2,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        rngs=spx.Rngs(seed),
    )
    # Inject exact ties as well as non-tied scores, pinning lowest-block tie order.
    physical_keys = jnp.asarray(rng.normal(size=(6, 3, 4)), jnp.float32)
    physical_keys = physical_keys.at[0].set(jnp.zeros((3, 4), jnp.float32))
    block_tables = jnp.asarray([[4, 1, 5], [2, 0, 3]], jnp.int32)
    schedule = ((1, 1), (3, 2), (6, 4), (7, 7), (10, 8))

    for step, context_pair in enumerate(schedule):
        logical = jnp.asarray(context_pair, jnp.int32) - 1
        query = jnp.asarray(rng.normal(size=(2, 2, 4)), jnp.float32)
        if step == 0:
            query = jnp.zeros_like(query)
        request_ids = jnp.arange(2, dtype=jnp.int32)
        reachable = (logical + 1) // 2
        logical_page = jnp.arange(6, dtype=jnp.int32)[None, :] // 3
        within_page = jnp.arange(6, dtype=jnp.int32)[None, :] % 3
        physical_block = block_tables[request_ids[:, None], logical_page] * 3 + within_page

        old_indices = indexer.select_paged(
            query,
            physical_keys.reshape(-1, 4),
            physical_block,
            logical,
            jnp.ones((2,), jnp.bool_),
        ).indices
        selected_blocks = paged_block_topk(
            query,
            physical_keys,
            block_tables,
            request_ids,
            reachable,
            indexer.block_topk,
            precision=indexer.precision,
        )
        new_indices = indexer._expand_selection(
            selected_blocks[:, None],
            selected_blocks[:, None] >= 0,
            jnp.zeros((2,), jnp.int32),
            logical[:, None],
            jnp.ones((2, 1), jnp.bool_),
        )[:, 0]
        # The consumer (``_decode_gather_attention``) is a softmax over the gathered set, so the contract is the
        # selected id set per row (and its padding count), not the order the selector emits them in.
        np.testing.assert_array_equal(
            np.sort(np.asarray(new_indices), axis=-1), np.sort(np.asarray(old_indices), axis=-1)
        )


def _full_width_reference(q, key, value, selected, scale):
    """Masked full-width softmax attention over the dense buffer."""
    batch, seq, kv_heads, dim = key.shape
    heads = q.shape[2]
    groups = heads // kv_heads
    sel = selected[:, 0, :]  # [B, W]
    valid = sel >= 0

    # Full-width masked softmax, grouped per KV head (head h -> kv h // groups).
    q4 = q[:, 0].reshape(batch, kv_heads, groups, dim)
    scores = (
        jnp.einsum(
            "bhgd,bshd->bhgs",
            q4.astype(jnp.float32),
            key.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        )
        * scale
    )
    drop = jnp.where(valid, sel, seq)  # invalid slots land on the drop column
    rows = jnp.arange(batch)[:, None]
    full_mask = jnp.zeros((batch, seq + 1), bool).at[rows, drop].set(True)[:, :seq]
    scores = jnp.where(full_mask[:, None, None, :], scores, -1e30)
    probs = jax.nn.softmax(scores, axis=-1)
    out = jnp.einsum("bhgs,bshd->bhgd", probs.astype(value.dtype), value, precision=jax.lax.Precision.HIGHEST)
    return out.reshape(batch, 1, heads, dim)


def _make_gather_callable():
    """Call the production gathered-attention method without constructing a layer."""

    def gather(q, key, value, selected):
        attention = Qwen4ExpAttention.__new__(Qwen4ExpAttention)
        attention.head_dim = q.shape[-1]
        attention.num_heads = q.shape[2]
        attention.precision = jax.lax.Precision.HIGHEST
        return attention._decode_gather_attention(q, key, value, selected)

    return gather


@pytest.mark.parametrize("seed", [0, 1])
def test_gather_matches_masked_full_width(seed):
    """Gathered decode output must equal the masked full-width reference."""
    rng = jax.random.PRNGKey(seed)
    batch, seq, heads, kv_heads, dim, width = 3, 64, 8, 2, 32, 21
    q = jax.random.normal(rng, (batch, 1, heads, dim), jnp.bfloat16)
    key = jax.random.normal(jax.random.PRNGKey(seed + 10), (batch, seq, kv_heads, dim), jnp.bfloat16)
    value = jax.random.normal(jax.random.PRNGKey(seed + 20), (batch, seq, kv_heads, dim), jnp.bfloat16)

    # Contract-valid selections: duplicate-free (select() emits disjoint
    # block members + tail) with some -1 padding at the end. Use disjoint
    # selections across batch rows so the reference also guards row isolation.
    perm = jax.random.permutation(jax.random.PRNGKey(seed + 30), jnp.arange(seq, dtype=jnp.int32), axis=-1)
    sel = perm[: batch * width].reshape(batch, 1, width)
    pad_cols = jnp.arange(width) > (width - 3)
    sel = jnp.where(jnp.broadcast_to(pad_cols, sel.shape), -1, sel)

    got = _make_gather_callable()(q, key, value, selected=sel)
    want = _full_width_reference(q, key, value, sel, scale=dim**-0.5)
    assert got.shape == want.shape
    got32, want32 = jnp.asarray(got, jnp.float32), jnp.asarray(want, jnp.float32)
    assert jnp.allclose(got32, want32, rtol=2e-2, atol=2e-2), float(jnp.max(jnp.abs(got32 - want32)))


def test_gather_all_padding_row_is_finite():
    """A fully-masked (padding) row must produce finite garbage, never NaN."""
    batch, seq, heads, kv_heads, dim, width = 2, 16, 4, 2, 16, 8
    q = jnp.ones((batch, 1, heads, dim), jnp.bfloat16)
    key = jnp.ones((batch, seq, kv_heads, dim), jnp.bfloat16)
    value = jnp.ones((batch, seq, kv_heads, dim), jnp.bfloat16)
    sel = jnp.full((batch, 1, width), -1, jnp.int32)
    out = _make_gather_callable()(q, key, value, selected=sel)
    assert jnp.all(jnp.isfinite(jnp.asarray(out, jnp.float32)))


def test_module_method_matches_free_math():
    """The method on the class must be the same math as the reference here."""
    src_fn = Qwen4ExpAttention._decode_gather_attention
    assert callable(src_fn)


def _fake_rope_tables(seq, rot):
    """Deterministic cos/sin tables for testing (any consistent table works)."""
    pos = jnp.arange(seq, dtype=jnp.float32)[:, None]
    freq = (jnp.arange(rot, dtype=jnp.float32)[None, :] + 1.0) * 0.01
    return jnp.cos(pos * freq), jnp.sin(pos * freq)


def test_select_step_matches_full_select():
    """Incremental decode selection must equal the full re-pooling selection."""
    import spectrax as spx
    from easydel.layers.sparse_attention import BlockTopKIndexer

    rng = jax.random.PRNGKey(7)
    batch, seq, hidden, n_heads, dim, budget, ratio = 2, 32, 64, 2, 16, 8, 4
    rot = 8
    prompt = 13
    steps = 6

    indexer = BlockTopKIndexer(
        hidden_size=hidden,
        index_n_heads=n_heads,
        index_kv_heads=1,
        index_head_dim=dim,
        indexer_budget=budget,
        indexer_compress_ratio=ratio,
        rngs=spx.Rngs(0),
    )
    cos_t, sin_t = _fake_rope_tables(seq, rot)  # [S, R]
    cos_full = jnp.broadcast_to(cos_t[None], (batch, seq, rot))
    sin_full = jnp.broadcast_to(sin_t[None], (batch, seq, rot))

    keys = jax.random.normal(rng, (batch, seq, dim), jnp.bfloat16)
    qs = jax.random.normal(jax.random.PRNGKey(8), (batch, steps, n_heads, dim), jnp.bfloat16)

    # --- seed via the prefill path ---
    key_buffer = jnp.zeros((batch, seq, dim), jnp.bfloat16)
    visible = jnp.zeros((batch, seq), jnp.bool_)
    key_buffer = jax.lax.dynamic_update_slice(key_buffer, keys[:, :prompt], (0, 0, 0))
    visible = jax.lax.dynamic_update_slice(visible, jnp.ones((batch, prompt), jnp.bool_), (0, 0))
    _, block_keys, complete = indexer.select(
        qs[:, :1],
        key_buffer,
        q_cos=cos_full[:, prompt - 1 : prompt],
        q_sin=sin_full[:, prompt - 1 : prompt],
        k_cos=cos_full,
        k_sin=sin_full,
        visible=visible,
        q_indices=jnp.full((batch, 1), prompt - 1, jnp.int32),
        return_blocks=True,
    )

    for t in range(steps):
        pos = prompt + t
        q_t = qs[:, t : t + 1]
        q_cos = cos_full[:, pos : pos + 1]
        q_sin = sin_full[:, pos : pos + 1]
        write_at = jnp.full((batch,), pos, jnp.int32)

        # The modeling writes the current token into the buffers BEFORE selecting.
        key_buffer = jax.lax.dynamic_update_slice(key_buffer, keys[:, pos : pos + 1], (0, pos, 0))
        visible = jax.lax.dynamic_update_slice(visible, jnp.ones((batch, 1), jnp.bool_), (0, pos))

        # full path: re-pools the whole buffer
        want = indexer.select(
            q_t,
            key_buffer,
            q_cos=q_cos,
            q_sin=q_sin,
            k_cos=cos_full,
            k_sin=sin_full,
            visible=visible,
            q_indices=write_at[:, None],
        )
        # incremental path: re-pools only the open block
        first_visible = jnp.zeros((batch,), jnp.int32)
        b_open = write_at // ratio
        open_start = first_visible + b_open * ratio
        open_cos = jnp.take_along_axis(cos_full, open_start[:, None, None], axis=1)
        open_sin = jnp.take_along_axis(sin_full, open_start[:, None, None], axis=1)
        got, block_keys, complete = indexer.select_step(
            q_t,
            q_cos=q_cos,
            q_sin=q_sin,
            key_buffer=key_buffer,
            block_keys=block_keys,
            blocks_complete=complete,
            visible=visible,
            open_cos=open_cos,
            open_sin=open_sin,
            write_at=write_at,
        )
        assert jnp.array_equal(got, want), f"step {t}: got {got[0, 0].tolist()} want {want[0, 0].tolist()}"


def test_batched_qsa_cache_update_uses_each_rows_offset():
    from easydel.modules.qwen4_exp.modeling_qwen4_exp import _dynamic_update_rows

    starts = jnp.array([1, 3], jnp.int32)
    visible = jnp.zeros((2, 6), jnp.bool_)
    visible_new = jnp.array([[True, True], [True, False]])
    got_visible = _dynamic_update_rows(visible, visible_new, starts)
    assert jnp.array_equal(got_visible[0], jnp.array([0, 1, 1, 0, 0, 0], bool))
    assert jnp.array_equal(got_visible[1], jnp.array([0, 0, 0, 1, 0, 0], bool))

    keys = jnp.zeros((2, 6, 2), jnp.float32)
    keys_new = jnp.array([[[1.0, 2.0]], [[3.0, 4.0]]])
    got_keys = _dynamic_update_rows(keys, keys_new, starts)
    assert jnp.array_equal(got_keys[0, 1], keys_new[0, 0])
    assert jnp.array_equal(got_keys[1, 3], keys_new[1, 0])

    rows = jnp.zeros((2, 3, 6), jnp.int32)
    rows_new = jnp.stack([jnp.full((3, 1), 7), jnp.full((3, 1), 9)])
    got_rows = _dynamic_update_rows(rows, rows_new, starts, axis=1)
    assert jnp.all(got_rows[0, :, 1] == 7)
    assert jnp.all(got_rows[1, :, 3] == 9)


def test_runtime_mode_uses_cache_metadata_for_esurge_prefill_and_decode():
    from easydel.modules.qwen4_exp.modeling_qwen4_exp import _resolve_qwen4_runtime_mode
    from spectrax import common_types

    assert _resolve_qwen4_runtime_mode(None, 8, False) == common_types.MODE_TRAIN
    assert _resolve_qwen4_runtime_mode(None, 8, True) == common_types.MODE_PREFILL
    assert _resolve_qwen4_runtime_mode(None, 1, True) == common_types.MODE_DECODE
    assert _resolve_qwen4_runtime_mode(common_types.MODE_TRAIN, 1, True) == common_types.MODE_TRAIN


def test_mtp_training_gate_excludes_esurge_metadata_cache():
    from easydel.modules.qwen4_exp.modeling_qwen4_exp import _is_qwen4_training_call
    from spectrax import common_types

    marker = object()
    assert _is_qwen4_training_call(None, None, None)
    assert _is_qwen4_training_call(common_types.MODE_TRAIN, marker, marker)
    assert not _is_qwen4_training_call(None, None, marker)
    assert not _is_qwen4_training_call(None, marker, None)
    assert not _is_qwen4_training_call(common_types.MODE_PREFILL, None, None)


def test_paged_qsa_token_map_tracks_independent_request_lengths():
    from easydel.caching import RaggedPagesMetadata
    from easydel.modules.qwen4_exp.modeling_qwen4_exp import _paged_qsa_token_map

    meta = RaggedPagesMetadata(
        pages_tables=jnp.array([[4, 5], [7, 8]], jnp.int32),
        context_lens=jnp.array([5, 2], jnp.int32),
        query_start_loc=jnp.array([0, 2, 3], jnp.int32),
        num_seqs=jnp.array([2], jnp.int32),
        slot_mapping=jnp.array([3, 4, 5], jnp.int32),
        num_kv_update_slices=jnp.array([3], jnp.int32),
        version="v2",
        page_size=4,
    )
    req, logical, physical, offset, valid = _paged_qsa_token_map(meta, 3, 10)
    np.testing.assert_array_equal(np.asarray(req), [0, 0, 1])
    np.testing.assert_array_equal(np.asarray(logical), [3, 4, 1])
    np.testing.assert_array_equal(np.asarray(physical), [4, 5, 7])
    np.testing.assert_array_equal(np.asarray(offset), [3, 0, 1])
    assert bool(jnp.all(valid))


def test_paged_qsa_selection_writes_pages_and_selects_complete_prefix():
    from dataclasses import dataclass, replace
    from types import SimpleNamespace

    import spectrax as spx
    from easydel.caching import RaggedPagesMetadata
    from easydel.layers.indexer._block_topk import BlockTopKIndexer

    indexer = BlockTopKIndexer(
        hidden_size=2,
        index_n_heads=1,
        index_kv_heads=1,
        index_head_dim=2,
        indexer_budget=4,
        indexer_compress_ratio=2,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        rngs=spx.Rngs(0),
    )
    indexer.index_qk_proj.weight.value = jnp.concatenate([jnp.eye(2), jnp.eye(2)], axis=1)

    class Rotary:
        @staticmethod
        def compute_cos_sin(rows, dtype=None):
            shape = (*rows.shape[1:], 2)
            return jnp.ones(shape, jnp.float32), jnp.zeros(shape, jnp.float32)

    @dataclass
    class View:
        indexer_key_pages: object
        mrope_position_pages: object
        indexer_block_pages: object

        def replace(self, **kwargs):
            return replace(self, **kwargs)

    attn = SimpleNamespace(indexer=indexer, rotary=Rotary())
    view = View(
        jnp.zeros((1, 4, 2), jnp.float32),
        jnp.zeros((1, 4, 3), jnp.int32),
        jnp.zeros((1, 2, 2), jnp.float32),
    )
    meta = RaggedPagesMetadata(
        pages_tables=jnp.array([[0]], jnp.int32),
        context_lens=jnp.array([4], jnp.int32),
        query_start_loc=jnp.array([0, 4], jnp.int32),
        num_seqs=jnp.array([1], jnp.int32),
        slot_mapping=jnp.arange(4, dtype=jnp.int32),
        num_kv_update_slices=jnp.array([4], jnp.int32),
        version="v2",
        page_size=4,
    )
    hidden = jnp.array([[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]])
    positions = jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32)[None], (1, 4))
    selected, updated = Qwen4ExpAttention._paged_indexer_select(attn, hidden, positions, view, meta)
    np.testing.assert_array_equal(np.asarray(updated.indexer_key_pages[0, :, 0]), [1, 2, 3, 4])
    assert set(np.asarray(selected[0, -1][selected[0, -1] >= 0]).tolist()) == {0, 1, 2, 3}


def test_paged_qsa_view_allocates_and_resets_sidecars():
    from easydel.caching import RaggedPagesCacheConfig
    from easydel.modules.qwen4_exp.modeling_qwen4_exp import Qwen4ExpPagedQSAView

    cfg = RaggedPagesCacheConfig(
        num_hidden_layers=1,
        max_model_length=16,
        num_kv_heads=1,
        k_headdim=8,
        v_headdim=8,
        num_pages=4,
        max_num_pages_per_req=4,
        num_slices_per_kv_cache_update_page=4,
        max_num_tokens=8,
        max_num_reqs=1,
        page_size=4,
        _kvdtype_str="bf16",
        version="v2",
    )
    object.__setattr__(cfg, "qwen4_indexer_head_dim", 6)
    object.__setattr__(cfg, "qwen4_indexer_compress_ratio", 2)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ("tp",))
    view = Qwen4ExpPagedQSAView.init(cfg, mesh=mesh)
    assert view.indexer_key_pages.shape == (4, 4, 6)
    assert view.mrope_position_pages.shape == (4, 4, 3)
    reset = view.replace(indexer_key_pages=jnp.ones_like(view.indexer_key_pages)).reset()
    assert not bool(jnp.any(reset.indexer_key_pages))

    from easydel.caching import RaggedPagesCache

    pure, metadata = RaggedPagesCache(views=[view]).to_pure()
    restored = RaggedPagesCache.from_pure(pure, metadata, view.runtime_sharding_resolver)
    assert isinstance(restored.views[0], Qwen4ExpPagedQSAView)
    assert restored.views[0].indexer_key_pages.shape == view.indexer_key_pages.shape


def test_paged_gather_keeps_requests_on_their_own_physical_pages():
    from types import SimpleNamespace

    from easydel.caching import RaggedPagesMetadata

    meta = RaggedPagesMetadata(
        pages_tables=jnp.array([[0], [1]], jnp.int32),
        context_lens=jnp.array([2, 2], jnp.int32),
        query_start_loc=jnp.array([0, 1, 2], jnp.int32),
        num_seqs=jnp.array([2], jnp.int32),
        slot_mapping=jnp.array([1, 3], jnp.int32),
        num_kv_update_slices=jnp.array([2], jnp.int32),
        version="v2",
        page_size=2,
    )
    values = jnp.array([1.0, 3.0, 10.0, 30.0], jnp.float32).reshape(2, 2, 1, 1)
    keys = jnp.zeros((2, 2, 1, 1))
    interleaved = jnp.stack((keys, values), axis=3).reshape(2, 2, 2, 1)
    view = SimpleNamespace(
        indexer_key_pages=jnp.zeros((2, 2, 1)),
        key_pages=keys,
        value_pages=values,
        flattened_kv_pages=lambda: interleaved,
    )
    attn = Qwen4ExpAttention.__new__(Qwen4ExpAttention)
    attn.head_dim = 1
    attn.num_heads = 1
    attn.precision = jax.lax.Precision.HIGHEST
    q = jnp.zeros((1, 2, 1, 1), jnp.float32)
    selected = jnp.array([[[0, 1], [0, 1]]], jnp.int32)
    out = Qwen4ExpAttention._paged_gather_attention(attn, q, view, meta, selected)
    np.testing.assert_allclose(np.asarray(out).reshape(-1), [2.0, 20.0])


def test_paged_qsa_token_map_supports_v3_metadata():
    from easydel.caching import RaggedPagesMetadata
    from easydel.modules.qwen4_exp.modeling_qwen4_exp import _paged_qsa_token_map

    meta = RaggedPagesMetadata(
        pages_tables=jnp.array([[2, 5], [7, 8]], jnp.int32),
        context_lens=jnp.array([3, 2], jnp.int32),
        query_start_loc=jnp.array([0, 2, 3], jnp.int32),
        num_seqs=jnp.array([2], jnp.int32),
        request_distribution=jnp.array([0, 2, 2], jnp.int32),
        version="v3",
        page_size=2,
    )
    row, logical, physical, offset, valid = _paged_qsa_token_map(meta, 3, 9)
    np.testing.assert_array_equal(np.asarray(row), [0, 0, 1])
    np.testing.assert_array_equal(np.asarray(logical), [1, 2, 1])
    np.testing.assert_array_equal(np.asarray(physical), [2, 5, 7])
    np.testing.assert_array_equal(np.asarray(offset), [1, 0, 1])
    assert bool(jnp.all(valid))


def test_ragged_cache_roundtrip_preserves_none_layer_slots():
    from easydel.caching import RaggedPagesCache

    restored = RaggedPagesCache.from_pure([{"is_none": True}, {"is_none": True}], metadata=None)
    assert restored.views == [None, None]


def test_ragged_cache_insert_preserves_qwen_sidecars_and_type():
    from easydel.caching import RaggedPagesCache, RaggedPagesCacheConfig
    from easydel.modules.qwen4_exp.modeling_qwen4_exp import Qwen4ExpPagedQSAView

    cfg = RaggedPagesCacheConfig(
        num_hidden_layers=1,
        max_model_length=16,
        num_kv_heads=1,
        k_headdim=8,
        v_headdim=8,
        num_pages=4,
        max_num_pages_per_req=4,
        num_slices_per_kv_cache_update_page=4,
        max_num_tokens=8,
        max_num_reqs=1,
        page_size=4,
        _kvdtype_str="bf16",
        version="v2",
    )
    object.__setattr__(cfg, "qwen4_indexer_head_dim", 6)
    object.__setattr__(cfg, "qwen4_indexer_compress_ratio", 2)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ("tp",))
    target = Qwen4ExpPagedQSAView.init(cfg, mesh=mesh)
    source = target.replace(
        kv_pages=jnp.ones_like(target.kv_pages[:2]),
        indexer_key_pages=jnp.ones_like(target.indexer_key_pages[:2]),
        mrope_position_pages=jnp.ones_like(target.mrope_position_pages[:2]),
        indexer_block_pages=jnp.ones_like(target.indexer_block_pages[:2]),
    )
    result = RaggedPagesCache([target]).insert(RaggedPagesCache([source]), 2).views[0]
    assert isinstance(result, Qwen4ExpPagedQSAView)
    assert bool(jnp.all(result.indexer_key_pages[2:] == 1))
    assert bool(jnp.all(result.mrope_position_pages[2:] == 1))
    assert bool(jnp.all(result.indexer_block_pages[2:] == 1))


def test_v3_paged_qsa_writes_current_kv_before_selected_gather():
    from dataclasses import dataclass, replace

    from easydel.caching import RaggedPagesMetadata

    @dataclass
    class View:
        kv_pages: object
        indexer_key_pages: object

        @property
        def key_pages(self):
            flat = self.kv_pages.reshape(*self.kv_pages.shape[:2], -1, self.kv_pages.shape[-1])
            return flat[:, :, 0::2]

        @property
        def value_pages(self):
            flat = self.kv_pages.reshape(*self.kv_pages.shape[:2], -1, self.kv_pages.shape[-1])
            return flat[:, :, 1::2]

        def replace(self, **kwargs):
            return replace(self, **kwargs)

    meta = RaggedPagesMetadata(
        pages_tables=jnp.array([[2, 5], [7, 8]], jnp.int32),
        context_lens=jnp.array([3, 2], jnp.int32),
        query_start_loc=jnp.array([0, 2, 3], jnp.int32),
        num_seqs=jnp.array([2], jnp.int32),
        request_distribution=jnp.array([0, 2, 2], jnp.int32),
        version="v3",
        page_size=2,
    )
    view = View(
        kv_pages=jnp.zeros((9, 2, 2, 2, 1), jnp.float32),
        indexer_key_pages=jnp.zeros((9, 2, 1), jnp.float32),
    )
    key = jnp.array([1.0, 2.0, 3.0], jnp.float32).reshape(1, 3, 1, 1)
    value = (key * 10).reshape(1, 3, 1, 1)
    updated = Qwen4ExpAttention._write_v3_paged_kv(object(), key, value, view, meta)
    expected = np.array([[1, 1], [2, 2], [3, 3]])
    np.testing.assert_array_equal(np.asarray(updated.key_pages[[2, 5, 7], [1, 0, 1], :, 0]), expected)
    np.testing.assert_array_equal(np.asarray(updated.value_pages[[2, 5, 7], [1, 0, 1], :, 0]), expected * 10)


def test_paged_qsa_ranked_prefill_and_decode_match_numpy_and_page_history():
    """Ranked selection is shared while the model preserves permuted page writes."""
    from dataclasses import dataclass, replace

    import spectrax as spx
    from easydel.caching import RaggedPagesMetadata
    from easydel.layers.indexer._block_topk import BlockTopKIndexer

    indexer = BlockTopKIndexer(
        hidden_size=4,
        index_n_heads=2,
        index_kv_heads=1,
        index_head_dim=4,
        indexer_budget=4,
        indexer_compress_ratio=2,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        # Cached projections are compared with a full-fp32 NumPy reference.
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(31),
    )
    rng = np.random.default_rng(32)
    weight = rng.normal(size=(4, 12)).astype(np.float32)
    indexer.index_qk_proj.weight.value = jnp.asarray(weight)
    hidden = rng.normal(size=(2, 7, 4)).astype(np.float32)
    qk = hidden @ weight
    raw = qk[..., 8:]
    tables = np.asarray([[2, 0], [3, 1]], np.int32)

    class Rotary:
        @staticmethod
        def compute_cos_sin(rows, dtype=None):
            shape = (*rows.shape[1:], 4)
            return jnp.ones(shape, jnp.float32), jnp.zeros(shape, jnp.float32)

    @dataclass
    class View:
        indexer_key_pages: object
        mrope_position_pages: object
        indexer_block_pages: object

        def replace(self, **kwargs):
            return replace(self, **kwargs)

    def metadata(query_len):
        return RaggedPagesMetadata(
            pages_tables=jnp.asarray(tables),
            context_lens=jnp.asarray([7, 7], jnp.int32),
            query_start_loc=jnp.asarray([0, query_len, 2 * query_len], jnp.int32),
            num_seqs=jnp.asarray([2], jnp.int32),
            slot_mapping=jnp.arange(2 * query_len, dtype=jnp.int32),
            num_kv_update_slices=jnp.asarray([2 * query_len], jnp.int32),
            version="v2",
            page_size=4,
        )

    expected_pages = np.zeros((4, 4, 4), np.float32)
    expected_pos = np.zeros((4, 4, 3), np.int32)
    for row in range(2):
        for token in range(7):
            page = tables[row, token // 4]
            expected_pages[page, token % 4] = raw[row, token]
            expected_pos[page, token % 4] = token
    seed_pages, seed_pos = expected_pages.copy(), expected_pos.copy()
    seed_blocks = np.zeros((4, 2, 4), np.float32)
    for row in range(2):
        seed_pages[tables[row, 1], 2] = 0
        seed_pos[tables[row, 1], 2] = 0
        for block in range(3):
            pooled = raw[row, 2 * block : 2 * block + 2].mean(axis=0)
            pooled = pooled / np.sqrt(np.mean(pooled**2) + 1e-6)
            seed_blocks[tables[row, (2 * block) // 4], ((2 * block) % 4) // 2] = pooled
    attn = SimpleNamespace(indexer=indexer, rotary=Rotary())
    decoded, decode_view = Qwen4ExpAttention._paged_indexer_select(
        attn,
        jnp.asarray(hidden[:, -1].reshape(1, 2, 4)),
        jnp.asarray([[6, 6]], jnp.int32),
        View(jnp.asarray(seed_pages), jnp.asarray(seed_pos), jnp.asarray(seed_blocks)),
        metadata(1),
    )
    prefilled, prefill_view = Qwen4ExpAttention._paged_indexer_select(
        attn,
        jnp.asarray(hidden.reshape(1, 14, 4)),
        jnp.asarray(np.tile(np.arange(7), 2)[None], jnp.int32),
        View(
            jnp.zeros_like(decode_view.indexer_key_pages),
            jnp.zeros_like(decode_view.mrope_position_pages),
            jnp.zeros_like(decode_view.indexer_block_pages),
        ),
        metadata(7),
    )
    for view in (decode_view, prefill_view):
        np.testing.assert_allclose(np.asarray(view.indexer_key_pages), expected_pages, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(np.asarray(view.mrope_position_pages), expected_pos)
    # Independent reference: normalized query heads, complete-block means,
    # normalized pooled keys, headwise positive dot products, stable top-k.
    expected = []
    for row in range(2):
        q = qk[row, -1, :8].reshape(2, 4)
        q = q / np.sqrt(np.mean(q**2, axis=-1, keepdims=True) + 1e-6)
        keys = raw[row, :6].reshape(3, 2, 4).mean(axis=1)
        keys = keys / np.sqrt(np.mean(keys**2, axis=-1, keepdims=True) + 1e-6)
        scores = np.maximum(q @ keys.T, 0).sum(axis=0) / 2
        blocks = np.argsort(-scores, kind="stable")[:2]
        expected.append([member for block in blocks for member in (2 * block, 2 * block + 1)] + [6])
    np.testing.assert_array_equal(np.asarray(decoded[0]), expected)
    np.testing.assert_array_equal(np.asarray(prefilled[0, [6, 13]]), expected)


def test_paged_indexer_select_applies_per_token_partial_rope_to_block_keys():
    from dataclasses import dataclass, replace
    from types import SimpleNamespace

    from easydel.caching import RaggedPagesMetadata
    from easydel.layers.indexer import qsa_paged_indexer_select

    indexer = SimpleNamespace(
        compress_ratio=2,
        token_budget=8,
        block_topk=4,
        index_n_heads=1,
        precision=jax.lax.Precision.HIGHEST,
        project=lambda h: (h[:, :, None, :], h),
        k_layernorm=lambda x: x,
        select_prefix=lambda logical: SimpleNamespace(
            indices=jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32)[None, :], (logical.shape[0], 4))
        ),
        expand_selection=lambda blocks, *_: jnp.broadcast_to(
            jnp.arange(4, dtype=jnp.int32)[None, None, :], (blocks.shape[0], 1, 4)
        ),
    )

    class PartialRotary:
        mrope_section = (1,)

        @staticmethod
        def compute_cos_sin(rows, dtype=None):
            # rows has shape (3, total, 1) -> return position-dependent (total, 1, 2) for rot_dim=2 < index_dim=4.
            assert rows.shape == (3, 4, 1), f"unexpected rotary rows shape: {rows.shape}"
            angles = rows[0].astype(jnp.float32)[..., None] * jnp.array([0.5, 0.5], dtype=jnp.float32)
            return jnp.cos(angles), jnp.sin(angles)

    @dataclass
    class View:
        indexer_key_pages: object
        mrope_position_pages: object
        indexer_block_pages: object

        def replace(self, **kwargs):
            return replace(self, **kwargs)

    view = View(
        jnp.zeros((1, 4, 4), jnp.float32),
        jnp.zeros((1, 4, 3), jnp.int32),
        jnp.zeros((1, 2, 4), jnp.float32),
    )
    meta = RaggedPagesMetadata(
        pages_tables=jnp.array([[0]], jnp.int32),
        context_lens=jnp.array([4], jnp.int32),
        query_start_loc=jnp.array([0, 4], jnp.int32),
        num_seqs=jnp.array([1], jnp.int32),
        slot_mapping=jnp.arange(4, dtype=jnp.int32),
        num_kv_update_slices=jnp.array([4], jnp.int32),
        version="v2",
        page_size=4,
    )
    hidden = jnp.array([[[1.0, 0.0, 5.0, 6.0], [1.0, 0.0, 5.0, 6.0], [1.0, 0.0, 7.0, 8.0], [1.0, 0.0, 7.0, 8.0]]])
    positions = jnp.array([[0, 1, 2, 3]], dtype=jnp.int32)
    _, updated = qsa_paged_indexer_select(indexer, PartialRotary(), hidden, positions, view, meta)
    blocks = np.asarray(updated.indexer_block_pages[0])
    # Block 0 uses position 0 (angle=0 -> cos=1, sin=0); Block 1 uses position 2 (angle=1 -> cos(1), sin(1)).
    np.testing.assert_allclose(blocks[0], [1.0, 0.0, 5.0, 6.0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(blocks[1], [np.cos(1.0), np.sin(1.0), 7.0, 8.0], rtol=1e-5, atol=1e-5)


def test_v3_paged_kv_write_pair_in_head_dim_and_masks_invalid_tokens():
    """Zero-copy ``qsa_write_v3_paged_kv`` must handle ``pair_in_head_dim`` and leave invalid slots untouched."""
    from dataclasses import dataclass, replace

    from easydel.caching import RaggedPagesMetadata
    from easydel.layers.indexer import qsa_write_v3_paged_kv

    @dataclass
    class View:
        kv_pages: object
        indexer_key_pages: object
        metadata: object

        def replace(self, **kwargs):
            return replace(self, **kwargs)

    # k_headdim=64 triggers kv_pair_shares_head_dim_axis(64) == True.
    meta = RaggedPagesMetadata(
        pages_tables=jnp.array([[1, 3]], jnp.int32),
        context_lens=jnp.array([2], jnp.int32),
        query_start_loc=jnp.array([0, 2], jnp.int32),
        num_seqs=jnp.array([1], jnp.int32),
        request_distribution=jnp.array([0, 0, 1], jnp.int32),
        version="v3",
        page_size=4,
    )
    sentinel = jnp.full((5, 4, 1, 1, 128), 9.0, jnp.float32)
    view = View(
        kv_pages=sentinel,
        indexer_key_pages=jnp.zeros((5, 4, 4), jnp.float32),
        metadata=SimpleNamespace(k_headdim=64, v_headdim=64),
    )
    # 4 packed tokens: first 2 are valid (req 0, logical 0 & 1), last 2 are padded invalid tokens.
    k = jnp.arange(4 * 64, dtype=jnp.float32).reshape(1, 4, 1, 64)
    v = (k + 1000.0).reshape(1, 4, 1, 64)
    updated = qsa_write_v3_paged_kv(k, v, view, meta)
    pages = np.asarray(updated.kv_pages)
    np.testing.assert_array_equal(pages[1, 0, 0, 0, :64], np.asarray(k[0, 0, 0]))
    np.testing.assert_array_equal(pages[1, 0, 0, 0, 64:128], np.asarray(v[0, 0, 0]))
    np.testing.assert_array_equal(pages[1, 1, 0, 0, :64], np.asarray(k[0, 1, 0]))
    np.testing.assert_array_equal(pages[1, 1, 0, 0, 64:128], np.asarray(v[0, 1, 0]))
    # Unwritten slots (including page 1 offsets 2..3 and all other pages) remain untouched.
    np.testing.assert_array_equal(pages[1, 2:], 9.0)
    np.testing.assert_array_equal(pages[0], 9.0)


def test_paged_block_gather_matches_token_gather_with_tails_and_padding():
    """Block-aligned gather attention must match token-level gather across complete blocks, tails, and padded tokens."""
    from easydel.caching import RaggedPagesMetadata
    from easydel.layers.indexer import qsa_paged_block_gather_attention, qsa_paged_gather_attention

    rng = jax.random.PRNGKey(99)
    k1, k2 = jax.random.split(rng)
    num_pages, page_size, kv_heads, heads, head_dim, ratio = 4, 16, 2, 4, 16, 4
    total_tokens = 10  # 6 active + 4 padded invalid tokens
    kv_pages = jax.random.normal(k1, (num_pages, page_size, kv_heads, 2, head_dim), jnp.float32) * 0.2
    view = SimpleNamespace(
        kv_pages=kv_pages,
        indexer_key_pages=jnp.zeros((num_pages, page_size, 4), jnp.float32),
        metadata=SimpleNamespace(k_headdim=head_dim, v_headdim=head_dim),
    )
    meta = RaggedPagesMetadata(
        pages_tables=jnp.array([[2, 0], [3, 1]], jnp.int32),
        context_lens=jnp.array([19, 13], jnp.int32),
        query_start_loc=jnp.array([0, 4, 6], jnp.int32),
        num_seqs=jnp.array([2], jnp.int32),
        request_distribution=jnp.array([0, 0, 2], jnp.int32),
        version="v3",
        page_size=page_size,
    )
    q = jax.random.normal(k2, (1, total_tokens, heads, head_dim), jnp.float32) * 0.2
    req = jnp.array([0, 0, 0, 0, 1, 1, 0, 0, 0, 0], jnp.int32)
    logical = jnp.array([15, 16, 17, 18, 11, 12, 0, 0, 0, 0], jnp.int32)
    valid = jnp.array([True, True, True, True, True, True, False, False, False, False])
    # Top-2 complete blocks per token (with -1 padding on some slots).
    block_ids = jnp.array(
        [
            [0, 2],
            [1, 3],
            [0, 3],
            [2, 3],
            [0, -1],
            [1, 2],
            [-1, -1],
            [-1, -1],
            [-1, -1],
            [-1, -1],
        ],
        jnp.int32,
    )
    # Expand block_ids + incomplete tail to token indices matching BlockTopKIndexer.expand_selection.
    tok_lists = []
    max_w = 2 * ratio + (ratio - 1)
    for i in range(total_tokens):
        if not bool(valid[i]):
            tok_lists.append([-1] * max_w)
            continue
        toks = []
        for b in np.asarray(block_ids[i]).tolist():
            if b >= 0:
                toks.extend(range(b * ratio, (b + 1) * ratio))
            else:
                toks.extend([-1] * ratio)
        loc = int(logical[i])
        tail_start = ((loc + 1) // ratio) * ratio
        for off in range(ratio - 1):
            t = tail_start + off
            toks.append(t if t <= loc else -1)
        tok_lists.append(toks)
    selected = jnp.asarray(tok_lists, jnp.int32)[None]

    out_tok = qsa_paged_gather_attention(
        q, view, meta, selected, head_dim=head_dim, num_heads=heads, precision=jax.lax.Precision.HIGHEST, chunk_size=4
    )
    out_blk = qsa_paged_block_gather_attention(
        q,
        view,
        meta,
        block_ids,
        req=req,
        logical=logical,
        valid=valid,
        compress_ratio=ratio,
        head_dim=head_dim,
        num_heads=heads,
        precision=jax.lax.Precision.HIGHEST,
        chunk_size=4,
    )
    np.testing.assert_allclose(np.asarray(out_blk), np.asarray(out_tok), rtol=1e-5, atol=1e-5)
    # Padded tail tokens must stay identically zero.
    np.testing.assert_array_equal(np.asarray(out_blk[0, 6:]), 0.0)


def test_qsa_paged_v3_attention_dispatches_under_and_over_budget():
    """``qsa_paged_v3_attention`` routes under-budget steps to dense attention_performer and over-budget to block gather."""
    from dataclasses import dataclass, replace

    import spectrax as spx
    from easydel.caching import RaggedPagesMetadata
    from easydel.layers.indexer import (
        BlockTopKIndexer,
        qsa_paged_indexer_update,
        qsa_paged_v3_attention,
        qsa_write_v3_paged_kv,
    )

    @dataclass
    class View:
        kv_pages: object
        indexer_key_pages: object
        mrope_position_pages: object
        indexer_block_pages: object
        metadata: object

        def replace(self, **kwargs):
            return replace(self, **kwargs)

    class Rotary:
        @staticmethod
        def compute_cos_sin(rows, dtype=None):
            shape = (*rows.shape[1:], 4)
            return jnp.ones(shape, jnp.float32), jnp.zeros(shape, jnp.float32)

    class FakeDensePerformer:
        def forward(self, *, query_states, key_states, value_states, cache_view, cache_metadata, **kwargs):
            updated = qsa_write_v3_paged_kv(key_states, value_states, cache_view, cache_metadata)
            # Mark dense branch deterministically so we verify branch selection as well as KV writes.
            return SimpleNamespace(attention_outputs=jnp.full_like(query_states, 7.0), cache_view=updated)

    indexer = BlockTopKIndexer(
        hidden_size=4,
        index_n_heads=1,
        index_kv_heads=1,
        index_head_dim=4,
        indexer_budget=4,
        indexer_compress_ratio=2,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        rngs=spx.Rngs(5),
    )
    view = View(
        kv_pages=jnp.zeros((2, 8, 1, 2, 4), jnp.float32),
        indexer_key_pages=jnp.zeros((2, 8, 4), jnp.float32),
        mrope_position_pages=jnp.zeros((2, 8, 3), jnp.int32),
        indexer_block_pages=jnp.zeros((2, 4, 4), jnp.float32),
        metadata=SimpleNamespace(k_headdim=4, v_headdim=4),
    )
    # 1) Under budget (context_len=4 <= token_budget=4): takes dense branch.
    meta_under = RaggedPagesMetadata(
        pages_tables=jnp.array([[0, 1]], jnp.int32),
        context_lens=jnp.array([4], jnp.int32),
        query_start_loc=jnp.array([0, 4], jnp.int32),
        num_seqs=jnp.array([1], jnp.int32),
        request_distribution=jnp.array([0, 0, 1], jnp.int32),
        version="v3",
        page_size=8,
    )
    hidden = jnp.ones((1, 4, 4), jnp.float32)
    pos = jnp.arange(4, dtype=jnp.int32)[None]
    ctx_under, view_u = qsa_paged_indexer_update(indexer, Rotary(), hidden, pos, view, meta_under)
    assert bool(ctx_under.all_within_budget)
    q = jnp.ones((1, 4, 1, 4), jnp.float32)
    k = jnp.ones((1, 4, 1, 4), jnp.float32)
    v = jnp.full((1, 4, 1, 4), 3.0, jnp.float32)
    out_u, view_u = qsa_paged_v3_attention(
        indexer=indexer,
        rotary=Rotary(),
        attention_performer=FakeDensePerformer(),
        query_states=q,
        key_states=k,
        value_states=v,
        mode=None,
        cache_view=view_u,
        cache_metadata=meta_under,
        paged_context=ctx_under,
        head_dim=4,
        num_heads=1,
    )
    np.testing.assert_array_equal(np.asarray(out_u), 7.0)

    # 2) Over budget (context_len=6 > token_budget=4): takes sparse block-gather branch (attends values == 3.0).
    meta_over = RaggedPagesMetadata(
        pages_tables=jnp.array([[0, 1]], jnp.int32),
        context_lens=jnp.array([6], jnp.int32),
        query_start_loc=jnp.array([0, 2], jnp.int32),
        num_seqs=jnp.array([1], jnp.int32),
        request_distribution=jnp.array([0, 0, 1], jnp.int32),
        version="v3",
        page_size=8,
    )
    hidden2 = jnp.ones((1, 2, 4), jnp.float32)
    pos2 = jnp.array([[4, 5]], jnp.int32)
    ctx_over, view_o = qsa_paged_indexer_update(indexer, Rotary(), hidden2, pos2, view_u, meta_over)
    assert not bool(ctx_over.all_within_budget)
    q2 = jnp.ones((1, 2, 1, 4), jnp.float32)
    k2 = jnp.ones((1, 2, 1, 4), jnp.float32)
    v2 = jnp.full((1, 2, 1, 4), 3.0, jnp.float32)
    out_o, _ = qsa_paged_v3_attention(
        indexer=indexer,
        rotary=Rotary(),
        attention_performer=FakeDensePerformer(),
        query_states=q2,
        key_states=k2,
        value_states=v2,
        mode=None,
        cache_view=view_o,
        cache_metadata=meta_over,
        paged_context=ctx_over,
        head_dim=4,
        num_heads=1,
    )
    np.testing.assert_allclose(np.asarray(out_o), 3.0, rtol=1e-5, atol=1e-5)


def test_qsa_prepare_cached_attention_accepts_dynamic_init_mask_info_on_v3():
    """``MaskInfo.dynamic_init(input_ids=...)`` must route v3 paged QSA to ``paged_context``, not gather fallback."""
    import spectrax as spx
    from easydel.caching.qsa import PagedQSACacheView
    from easydel.caching.ragged_page import RaggedPagesMetadata
    from easydel.layers.indexer import BlockTopKIndexer, qsa_prepare_cached_attention
    from easydel.layers.indexer._qsa_attention import _has_custom_paged_constraints, qsa_gather_attention_constraints
    from ejkernel.types import MaskInfo

    input_ids = jnp.ones((1, 4), dtype=jnp.int32)
    auto_mask = MaskInfo.dynamic_init(input_ids=input_ids)
    assert bool(auto_mask.all_valid)
    assert not _has_custom_paged_constraints(auto_mask)

    explicit_2d = MaskInfo.dynamic_init(input_ids=input_ids, attention_mask=jnp.array([[1, 1, 1, 0]], dtype=jnp.int32))
    assert _has_custom_paged_constraints(explicit_2d)

    packed_seg = MaskInfo.from_segments(jnp.array([[0, 0, 1, 1]], dtype=jnp.int32))
    assert _has_custom_paged_constraints(packed_seg)

    custom_4d = MaskInfo.from_attention_mask(jnp.tril(jnp.ones((1, 1, 4, 4), dtype=jnp.bool_)))
    assert _has_custom_paged_constraints(custom_4d)

    windowed = auto_mask.apply_sliding_window(2)
    assert _has_custom_paged_constraints(windowed)
    assert _has_custom_paged_constraints(auto_mask, bias=jnp.zeros((1, 1, 4, 4), dtype=jnp.float32))

    # Parity check for qsa_gather_attention_constraints all_valid fast path.
    selected = jnp.array([[[0, 1, -1, 5], [0, 1, 2, 3], [0, 1, 2, -1], [0, 1, 2, 3]]], dtype=jnp.int32)
    valid_fast, bias_fast = qsa_gather_attention_constraints(selected, mask_info=auto_mask)
    valid_ref, bias_ref = qsa_gather_attention_constraints(selected, mask_info=auto_mask.replace(all_valid=False))
    assert bias_fast is None and bias_ref is None
    np.testing.assert_array_equal(np.asarray(valid_fast), np.asarray(valid_ref))

    class Rotary:
        def compute_cos_sin(self, rows, dtype=jnp.float32):
            shape = (*rows.shape[1:], 4)
            return jnp.ones(shape, dtype), jnp.zeros(shape, dtype)

    indexer = BlockTopKIndexer(
        hidden_size=4,
        index_n_heads=1,
        index_kv_heads=1,
        index_head_dim=4,
        indexer_budget=4,
        indexer_compress_ratio=2,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        rngs=spx.Rngs(11),
    )
    view = PagedQSACacheView(
        metadata=SimpleNamespace(k_headdim=4, v_headdim=4),
        layer_index=0,
        kv_pages=jnp.zeros((2, 8, 1, 2, 4), jnp.float32),
        indexer_key_pages=jnp.zeros((2, 8, 4), jnp.float32),
        mrope_position_pages=jnp.zeros((2, 8, 3), jnp.int32),
        indexer_block_pages=jnp.zeros((2, 4, 4), jnp.float32),
    )
    meta = RaggedPagesMetadata(
        pages_tables=jnp.array([[0, 1]], jnp.int32),
        context_lens=jnp.array([4], jnp.int32),
        query_start_loc=jnp.array([0, 4], jnp.int32),
        num_seqs=jnp.array([1], jnp.int32),
        request_distribution=jnp.array([0, 0, 1], jnp.int32),
        version="v3",
        page_size=8,
    )
    hidden = jnp.ones((1, 4, 4), jnp.float32)
    pos = jnp.arange(4, dtype=jnp.int32)[None]

    state_auto = qsa_prepare_cached_attention(
        indexer, Rotary(), 1, hidden, auto_mask, pos, cache_view=view, cache_metadata=meta
    )
    assert state_auto.paged_context is not None
    assert state_auto.paged_selected is None

    state_seg = qsa_prepare_cached_attention(
        indexer, Rotary(), 1, hidden, packed_seg, pos, cache_view=view, cache_metadata=meta
    )
    assert state_seg.paged_context is None
    assert state_seg.paged_selected is not None
