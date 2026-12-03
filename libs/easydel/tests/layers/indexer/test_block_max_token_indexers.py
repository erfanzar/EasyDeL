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

"""Independent same-weight references for grouped block and operation token indexers."""

from types import SimpleNamespace

import jax
import numpy as np
import pytest
import spectrax as spx
from easydel.layers.indexer._block_max import BlockMaxIndexer
from easydel.layers.indexer._token import TokenIndexer
from easydel.modules.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaConfig, GlmMoeDsaIndexer
from easydel.modules.minimax_m3_vl.modeling_minimax_m3_vl import MiniMaxM3VLIndexer
from easydel.operations.kernels.glm_moe_dsa_indexer import GlmMoeDsaIndexerOutput
from jax import numpy as jnp


def _kernel(layer):
    return np.asarray(layer.weight.value)


def _rotate(x, cos, sin, interleaved=False):
    """NumPy rotation, independent of either production rotary helper."""
    if interleaved:
        left, right = x[..., ::2], x[..., 1::2]
        return np.stack((left * cos - right * sin, right * cos + left * sin), axis=-1).reshape(x.shape)
    left, right = np.split(x, 2, axis=-1)
    return np.concatenate((left * cos - right * sin, right * cos + left * sin), axis=-1)


def _mini(local=1, budget=2):
    config = SimpleNamespace(
        hidden_size=8,
        index_n_heads=2,
        index_head_dim=4,
        index_block_size=2,
        index_topk_blocks=budget,
        index_local_blocks=local,
        initializer_range=0.3,
        rms_norm_eps=1e-6,
    )
    return MiniMaxM3VLIndexer(config, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(7))


def _block_reference(model, hidden, positions, frequencies, full_heads):
    b, s, _ = hidden.shape
    q = (hidden @ _kernel(model.q_proj)).reshape(b, s, model.num_heads, model.head_dim)
    k = (hidden @ _kernel(model.k_proj)).reshape(b, s, 1, model.head_dim)
    for x, norm in ((q, model.q_norm), (k, model.k_norm)):
        x /= np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + model.config.rms_norm_eps)
        x *= 1 + np.asarray(norm.weight.value)
    cos, sin = np.split(frequencies[positions], 2, axis=-1)
    # MiniMax duplicates frequency lanes BEFORE truncating to indexer width.
    cos = np.concatenate((cos, cos), axis=-1)[..., : model.head_dim]
    sin = np.concatenate((sin, sin), axis=-1)[..., : model.head_dim]
    width = cos.shape[-1]

    def rotate(x):
        part = x[..., :width]
        left, right = np.split(part, 2, axis=-1)
        rotated = part * cos[:, :, None, :] + np.concatenate((-right, left), axis=-1) * sin[:, :, None, :]
        return np.concatenate((rotated, x[..., width:]), axis=-1)

    q, k = rotate(q), rotate(k)
    mask = np.zeros((b, model.num_heads, s, s), dtype=bool)
    for batch in range(b):
        for head in range(model.num_heads):
            for query in range(s):
                token_scores = q[batch, query, head] @ k[batch, :, 0].T
                token_scores[np.arange(s) > positions[batch, query]] = -np.inf
                scores = np.array(
                    [np.max(token_scores[i : i + model.block_size]) for i in range(0, s, model.block_size)]
                )
                for local in range(model.local_blocks):
                    scores[max(positions[batch, query] // model.block_size - local, 0)] = np.inf
                chosen = np.argsort(-scores, kind="stable")[: model.topk_blocks]
                for block in chosen:
                    if scores[block] != -np.inf:
                        for token in range(block * model.block_size, min((block + 1) * model.block_size, s)):
                            mask[batch, head, query, token] = token <= positions[batch, query]
    return np.repeat(mask, full_heads // model.num_heads, axis=1)


@pytest.mark.parametrize("local,budget", [(0, 2), (1, 2), (3, 1)])
@pytest.mark.parametrize("frequency_half_width", [1, 4])
def test_block_max_same_weight_reference_and_gqa_budget(local, budget, frequency_half_width):
    model = _mini(local, budget)
    random = np.random.default_rng(29)
    hidden = random.normal(size=(2, 7, 8)).astype(np.float32)
    positions = np.tile(np.arange(7), (2, 1)).astype(np.int32)
    angles = random.normal(size=(7, frequency_half_width)).astype(np.float32)
    frequencies = np.concatenate((np.cos(angles), np.sin(angles)), axis=-1)
    expected = _block_reference(model, hidden, positions, frequencies, 4)
    selection = model.select(jnp.asarray(hidden), jnp.asarray(positions), jnp.asarray(frequencies))
    actual = model.compute_block_bias(
        jnp.asarray(hidden), jnp.asarray(positions), jnp.asarray(frequencies), 4, jnp.float32
    )
    np.testing.assert_array_equal(np.asarray(actual) == 0, expected)
    np.testing.assert_array_equal(np.asarray(actual)[~expected], np.finfo(np.float32).min)
    assert selection.indices.shape == (2, 2, 7, budget * 2)
    assert isinstance(model, BlockMaxIndexer)
    assert model.selection_spec.grouped
    for row in np.asarray(selection.indices).reshape(-1, budget * 2):
        assert len(np.unique(row[row >= 0] // model.block_size)) <= budget
    # This prevents silently collapsing the two independently-selected groups.
    if local == 0:
        assert np.any(expected[:, 0] != expected[:, 2])
    compiled = jax.jit(
        lambda x: model.compute_block_bias(x, jnp.asarray(positions), jnp.asarray(frequencies), 4, jnp.float32)
    )
    np.testing.assert_array_equal(compiled(jnp.asarray(hidden)), actual)
    with pytest.raises(NotImplementedError, match="stateless"):
        model.select(jnp.asarray(hidden), jnp.asarray(positions), jnp.asarray(frequencies), cache_view=object())


def _glm(interleave, q_rank=3):
    config = GlmMoeDsaConfig(
        hidden_size=8,
        index_n_heads=2,
        index_head_dim=4,
        q_lora_rank=q_rank,
        qk_rope_head_dim=4,
        index_topk=2,
        num_hidden_layers=1,
        initializer_range=0.3,
        indexer_rope_interleave=interleave,
    )
    # The independent NumPy projection/scoring reference uses full fp32.
    return GlmMoeDsaIndexer(
        config, dtype=jnp.float32, param_dtype=jnp.float32, precision=jax.lax.Precision.HIGHEST, rngs=spx.Rngs(11)
    )


def _token_reference(model, hidden, residual, positions, frequencies, mask, previous=None):
    q = (residual @ _kernel(model.wq_b)).reshape(*hidden.shape[:2], model.index_n_heads, model.index_head_dim)
    k = hidden @ _kernel(model.wk)
    k = (k - k.mean(-1, keepdims=True)) / np.sqrt(k.var(-1, keepdims=True) + 1e-6)
    k = k * np.asarray(model.k_norm.weight.value) + np.asarray(model.k_norm.bias.value)
    weights = hidden @ _kernel(model.kernels_proj) / np.sqrt(model.index_n_heads)
    cos, sin = np.split(frequencies[positions], 2, axis=-1)
    q = _rotate(q, cos[:, :, None], sin[:, :, None], model.indexer_rope_interleave)
    k = _rotate(k[:, :, None], cos[:, :, None], sin[:, :, None], model.indexer_rope_interleave)[:, :, 0]
    if previous is not None and hidden.shape[1] == 1:
        k = np.concatenate((previous, k), axis=1)
    dots = np.einsum("bqhd,bkd->bqhk", q, k) / np.sqrt(model.index_head_dim)
    # HF GlmMoeDsaIndexer: relu per head before weighting, then future keys masked before top-k.
    scores = np.einsum("bqhk,bqh->bqk", np.maximum(dots, 0.0), weights)
    num_q, num_k = scores.shape[-2:]
    causal = np.arange(num_k)[None, :] <= (num_k - num_q + np.arange(num_q))[:, None]
    scores = np.where(mask & causal, scores, -np.inf)
    return np.argsort(-scores, axis=-1, kind="stable")[..., : model.index_topk], k


@pytest.mark.parametrize("interleave", [False, True])
@pytest.mark.parametrize("q_rank", [None, 3])
def test_token_operation_output_matches_numpy_rope_cache_and_mask(interleave, q_rank):
    model = _glm(interleave, q_rank)
    random = np.random.default_rng(71)
    hidden = random.normal(size=(1, 5, 8)).astype(np.float32)
    residual = hidden if q_rank is None else random.normal(size=(1, 5, q_rank)).astype(np.float32)
    angles = random.normal(size=(8, 2)).astype(np.float32)
    frequencies = np.concatenate((np.cos(angles), np.sin(angles)), axis=-1)
    positions = np.arange(5)[None].astype(np.int32)
    mask = np.ones((1, 5, 5), dtype=bool)
    mask[..., 1] = False
    expected, keys = _token_reference(model, hidden, residual, positions, frequencies, mask)
    output = model(
        jnp.asarray(hidden),
        None if q_rank is None else jnp.asarray(residual),
        jnp.asarray(positions),
        jnp.asarray(frequencies),
        jnp.asarray(mask),
        jnp.zeros((1, 9, 4)),
        True,
    )
    assert isinstance(output, GlmMoeDsaIndexerOutput)
    assert isinstance(model, TokenIndexer)
    np.testing.assert_array_equal(output.topk_indices, expected)
    np.testing.assert_allclose(output.cached_keys, keys, rtol=2e-5, atol=2e-6)
    selection = model.selection_from_output(output)
    # Legacy raw top-k IDs retain masked filler lanes when fewer than top-k
    # keys are eligible. The common selection API instead marks them as -1.
    key_ids = np.arange(mask.shape[-1])
    eligible = mask & (key_ids[None, None, :] <= positions[..., None])
    expected_selection = np.where(np.take_along_axis(eligible, expected, axis=-1), expected, -1)
    expected_mask = np.any((expected[..., None] == key_ids) & (expected_selection[..., None] >= 0), axis=-2)
    np.testing.assert_array_equal(selection.indices, expected_selection)
    np.testing.assert_array_equal(output.topk_mask, expected_mask)
    np.testing.assert_array_equal(selection.to_mask(5), expected_mask)
    # Single-step decoding must append (not reset) the normalized, rotated keys.
    decode_mask = np.ones((1, 1, 6), dtype=bool)
    expected_decode, decode_keys = _token_reference(
        model, hidden[:, :1], residual[:, :1], np.array([[5]]), frequencies, decode_mask, keys
    )
    decoded = model(
        jnp.asarray(hidden[:, :1]),
        None if q_rank is None else jnp.asarray(residual[:, :1]),
        jnp.array([[5]]),
        jnp.asarray(frequencies),
        jnp.asarray(decode_mask),
        output.cached_keys,
        True,
    )
    np.testing.assert_array_equal(decoded.topk_indices, expected_decode)
    np.testing.assert_allclose(decoded.cached_keys, decode_keys, rtol=2e-5, atol=2e-6)


def test_checkpoint_parameter_paths_shapes_and_reform():
    mini, glm = _mini(), _glm(False)
    for model, expected in (
        (mini, {"q_proj": (8, 8), "k_proj": (8, 4)}),
        (glm, {"wq_b": (3, 8), "wk": (8, 4), "kernels_proj": (8, 2)}),
    ):
        graph, state = spx.export(model)
        bound = spx.bind(graph, state)
        for name, shape in expected.items():
            assert _kernel(getattr(bound, name)).shape == shape
        paths = [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_flatten_with_path(state)[0]]
        assert not any("impl" in path for path in paths)
        assert len(paths) == (4 if model is mini else 5)
        for name in expected:
            assert any(name in path for path in paths)
    assert mini.q_norm.weight.value.shape == mini.k_norm.weight.value.shape == (4,)
    assert glm.k_norm.weight.value.shape == glm.k_norm.bias.value.shape == (4,)
    rule = glm.reform_param["weights_proj.weight$"]
    hf_weight = np.arange(16, dtype=np.float32).reshape(2, 8)
    assert rule["splits"][0]["name"] == "kernels_proj.weight"
    runtime = rule["splits"][0]["spliter"](hf_weight)
    np.testing.assert_array_equal(runtime, hf_weight.T)
    np.testing.assert_array_equal(rule["inverse_spliter"](runtime), hf_weight)


def test_block_max_select_blocks_tiling_and_packed_segment_isolation():
    """Tiled ``select_blocks`` matches reference and never crosses packed documents."""
    model = _mini(local=2, budget=2)
    rng = np.random.default_rng(41)
    seq = 10
    hidden = rng.normal(size=(2, seq, 8)).astype(np.float32)
    positions = np.tile(np.arange(seq), (2, 1)).astype(np.int32)
    angles = rng.normal(size=(seq, 2)).astype(np.float32)
    frequencies = np.concatenate((np.cos(angles), np.sin(angles)), axis=-1)

    tiled = model.select_blocks(
        jnp.asarray(hidden),
        jnp.asarray(positions),
        jnp.asarray(frequencies),
        q_chunk_size=3,
        kv_block_chunk_size=2,
    )
    full = model.select_blocks(
        jnp.asarray(hidden),
        jnp.asarray(positions),
        jnp.asarray(frequencies),
        q_chunk_size=64,
        kv_block_chunk_size=64,
    )
    np.testing.assert_array_equal(np.asarray(tiled.indices), np.asarray(full.indices))

    # Packed sequence: doc 0 = [0..3], doc 1 = [4..7], pad = [8..9]
    seg = np.array([[0, 0, 0, 0, 1, 1, 1, 1, -1, -1], [0, 0, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=np.int32)
    packed_pos = np.array([[0, 1, 2, 3, 0, 1, 2, 3, 0, 0], [0, 1, 0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)
    packed_sel = model.select(
        jnp.asarray(hidden),
        jnp.asarray(packed_pos),
        jnp.asarray(frequencies),
        segment_ids=jnp.asarray(seg),
    )
    sel_np = np.asarray(packed_sel.indices)
    for b in range(2):
        for q in range(seq):
            picked = sel_np[b, :, q].reshape(-1)
            picked = picked[picked >= 0]
            if seg[b, q] < 0:
                assert picked.size == 0
            else:
                assert np.all(seg[b, picked] == seg[b, q])
                assert np.all(picked <= q)


@pytest.mark.parametrize(("h_q", "h_kv", "h_idx"), [(8, 4, 1), (4, 2, 2), (8, 2, 4)])
def test_block_sparse_attention_forward_and_ste_grad_parity(h_q, h_kv, h_idx):
    """Q-tiled ``block_sparse_attention`` matches dense softmax forward and STE gradients."""
    from easydel.layers.indexer._block_max import block_sparse_attention

    rng = np.random.default_rng(73 + h_q + h_idx)
    b, q_len, kv_len, dim, block_size, k_blk = 2, 11, 12, 8, 2, 3
    q = jnp.asarray(rng.normal(size=(b, q_len, h_q, dim)).astype(np.float32))
    k = jnp.asarray(rng.normal(size=(b, kv_len, h_kv, dim)).astype(np.float32))
    v = jnp.asarray(rng.normal(size=(b, kv_len, h_kv, dim)).astype(np.float32))
    starts = np.full((b, h_idx, q_len, k_blk), -1, dtype=np.int32)
    for bi in range(b):
        for hi in range(h_idx):
            for qi in range(q_len):
                avail = [blk * block_size for blk in range(kv_len // block_size) if blk * block_size <= qi]
                chosen = avail[:k_blk]
                starts[bi, hi, qi, : len(chosen)] = chosen
    starts_j = jnp.asarray(starts)
    scores_j = jnp.asarray(rng.normal(size=(b, h_idx, q_len, k_blk)).astype(np.float32))
    seg = jnp.asarray([[0, 0, 0, 0, 0, 1, 1, 1, 1, -1, -1], [0] * 11], dtype=jnp.int32)
    kv_seg = jnp.pad(seg, ((0, 0), (0, kv_len - q_len)), constant_values=-1)
    scale = dim**-0.5

    def sparse_fn(qi, ki, vi, si):
        return block_sparse_attention(
            qi,
            ki,
            vi,
            starts_j,
            block_size=block_size,
            softmax_scale=scale,
            selected_block_scores=si,
            causal=True,
            q_segment_ids=seg,
            kv_segment_ids=kv_seg,
            q_chunk_size=4,
            kv_token_chunk_size=4,
        )

    def dense_fn(qi, ki, vi, si):
        ste = si - jax.lax.stop_gradient(si)
        k_rep = jnp.repeat(ki, h_q // h_kv, axis=2)
        v_rep = jnp.repeat(vi, h_q // h_kv, axis=2)
        logits = jnp.einsum("bqhd,bkhd->bhqk", qi, k_rep, precision=jax.lax.Precision.HIGHEST) * scale
        valid_mask = jnp.zeros((b, h_idx, q_len, kv_len), dtype=jnp.bool_)
        ste_dense = jnp.zeros((b, h_idx, q_len, kv_len), dtype=jnp.float32)
        for slot in range(k_blk):
            s0 = starts_j[..., slot]
            for off in range(block_size):
                tok = s0 + off
                ok = (s0 >= 0) & (tok < kv_len)
                oh = jax.nn.one_hot(jnp.clip(tok, 0, kv_len - 1), kv_len) * ok[..., None]
                valid_mask = valid_mask | (oh > 0.5)
                ste_dense = ste_dense + oh * ste[..., slot : slot + 1]
        q_phys = jnp.arange(q_len)[None, None, :, None]
        k_phys = jnp.arange(kv_len)[None, None, None, :]
        valid_mask = (
            valid_mask
            & (k_phys <= q_phys)
            & (seg[:, None, :, None] == kv_seg[:, None, None, :])
            & (seg[:, None, :, None] >= 0)
            & (kv_seg[:, None, None, :] >= 0)
        )
        valid_h = jnp.repeat(valid_mask, h_q // h_idx, axis=1)
        ste_h = jnp.repeat(ste_dense, h_q // h_idx, axis=1)
        has_any = jnp.any(valid_h, axis=-1, keepdims=True)
        safe = jnp.where(valid_h, logits + ste_h, -1e9)
        m = jnp.where(has_any, jnp.max(safe, axis=-1, keepdims=True), 0.0)
        ex = jnp.where(valid_h, jnp.exp(jnp.where(valid_h, safe - m, -1e9)), 0.0)
        probs = jnp.where(has_any, ex / jnp.where(has_any, jnp.sum(ex, axis=-1, keepdims=True), 1.0), 0.0)
        return jnp.einsum("bhqk,bkhd->bqhd", probs, v_rep, precision=jax.lax.Precision.HIGHEST)

    out_sparse = sparse_fn(q, k, v, scores_j)
    out_dense = dense_fn(q, k, v, scores_j)
    assert jnp.all(jnp.isfinite(out_sparse))
    np.testing.assert_allclose(np.asarray(out_sparse), np.asarray(out_dense), rtol=1e-5, atol=1e-5)

    w_out = jnp.asarray(rng.normal(size=out_sparse.shape).astype(np.float32))
    g_sparse = jax.grad(lambda *xs: jnp.sum(sparse_fn(*xs) * w_out), argnums=(0, 1, 2, 3))(q, k, v, scores_j)
    g_dense = jax.grad(lambda *xs: jnp.sum(dense_fn(*xs) * w_out), argnums=(0, 1, 2, 3))(q, k, v, scores_j)
    for gs, gd in zip(g_sparse, g_dense, strict=True):
        assert jnp.all(jnp.isfinite(gs))
        np.testing.assert_allclose(np.asarray(gs), np.asarray(gd), rtol=1e-4, atol=1e-4)
    assert jnp.any(jnp.abs(g_sparse[3]) > 0)
