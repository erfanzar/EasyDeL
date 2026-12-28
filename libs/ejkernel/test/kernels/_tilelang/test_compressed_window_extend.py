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

"""TileLang GPU parity, dynamic-shape reuse, and benchmark tests for compressed_window_extend."""

from __future__ import annotations

import ejkernel.kernels._tilelang.compressed_window_extend
import ejkernel.kernels._xla.compressed_window_extend  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.kernels._registry import Backend, Platform, kernel_registry

if __package__:
    from ._helpers import _max_abs, _tl, _xla
else:
    import pathlib as _pathlib
    import sys as _sys

    _sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent))
    from _helpers import _max_abs, _tl, _xla

_MASK_MIN = float(np.finfo(np.float32).min)


def _ref_block_sink_attention(
    q: jax.Array,
    token_keys: jax.Array,
    token_bias: jax.Array,
    sinks: jax.Array | None,
    *,
    scaling: float,
    entries: jax.Array | None = None,
    top_k: jax.Array | None = None,
    valid: jax.Array | None = None,
) -> jax.Array:
    """Independent reference matching ``block_sink_attention(..., precision=Precision.HIGHEST)``."""
    slots, heads, block, _ = q.shape
    dtype = token_keys.dtype
    q_c = q.astype(dtype)
    logits = jnp.einsum("shqd,skd->shqk", q_c, token_keys, precision=jax.lax.Precision.HIGHEST).astype(jnp.float32)
    parts = [logits * scaling + token_bias[:, None, :, :].astype(jnp.float32)]

    gathered = None
    if entries is not None and top_k is not None and entries.shape[1] > 0 and top_k.shape[-1] > 0:
        k_sel = top_k.shape[-1]
        picked = (top_k >= 0) & (top_k < entries.shape[1])
        spread = jnp.broadcast_to(jnp.arange(block * k_sel, dtype=jnp.int32) % entries.shape[1], (slots, block * k_sel))
        flat_topk = top_k.reshape(slots, block * k_sel)
        flat_picked = picked.reshape(slots, block * k_sel)
        gathered = jnp.take_along_axis(
            entries.astype(dtype),
            jnp.where(flat_picked, jnp.clip(flat_topk, 0, entries.shape[1] - 1), spread)[..., None],
            axis=1,
        ).reshape(slots, block, k_sel, -1)
        gathered_bias = jnp.where(picked, 0.0, _MASK_MIN).astype(jnp.float32)
        ent_logits = jnp.einsum("shqd,sqkd->shqk", q_c, gathered, precision=jax.lax.Precision.HIGHEST).astype(
            jnp.float32
        )
        parts.append(ent_logits * scaling + gathered_bias[:, None, :, :])

    if sinks is not None:
        sink = jnp.broadcast_to(sinks.astype(jnp.float32).reshape(1, heads, 1, 1), (slots, heads, block, 1))
        parts.append(sink)

    combined = jnp.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]
    probs = jax.nn.softmax(combined - jnp.max(combined, axis=-1, keepdims=True), axis=-1).astype(dtype)
    n_tok = token_keys.shape[1]
    out = jnp.einsum("shqk,skd->shqd", probs[..., :n_tok], token_keys, precision=jax.lax.Precision.HIGHEST)
    if gathered is not None:
        k_sel = gathered.shape[2]
        out = out + jnp.einsum(
            "shqk,sqkd->shqd", probs[..., n_tok : n_tok + k_sel], gathered, precision=jax.lax.Precision.HIGHEST
        )
    if valid is not None:
        out = jnp.where(valid.astype(jnp.bool_)[:, None, :, None], out, jnp.zeros((), dtype=dtype))
    return out


def _make_extend_inputs(
    *,
    slots: int,
    heads: int,
    block: int,
    head_dim: int,
    l_tok: int,
    e_max: int,
    k_sel: int,
    dtype,
    use_sinks: bool = True,
    with_entries: bool = True,
    active_slots: int | None = None,
    partial_cols: bool = True,
    minus_one_prob: float = 0.25,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    q = jnp.asarray(rng.standard_normal((slots, heads, block, head_dim)) * 0.25, dtype)
    token_keys = jnp.asarray(rng.standard_normal((slots, l_tok, head_dim)) * 0.25, dtype)

    # Mix realistic causal/ring MASK_MIN masking with finite additive biases.
    bias_np = np.zeros((slots, block, l_tok), dtype=np.float32)
    mask_drop = rng.random((slots, block, l_tok)) < 0.35
    bias_np[mask_drop] = _MASK_MIN
    # Ensure at least one open token key on row 0 when sink-free.
    if not use_sinks:
        bias_np[:, :, 0] = 0.0
    token_bias = jnp.asarray(bias_np)

    sinks = jnp.asarray(rng.standard_normal((heads,)) * 0.5, jnp.float32) if use_sinks else None

    if with_entries:
        entries = jnp.asarray(rng.standard_normal((slots, e_max, head_dim)) * 0.25, dtype)
        ids_np = rng.integers(0, e_max, size=(slots, block, k_sel), dtype=np.int32)
        if minus_one_prob > 0.0:
            ids_np[rng.random((slots, block, k_sel)) < minus_one_prob] = -1
        # Exercise all-(-1) query row on slot 0, col 0.
        ids_np[0, 0, :] = -1
        top_k = jnp.asarray(ids_np, dtype=jnp.int32)
    else:
        entries = None
        top_k = None

    if active_slots is None:
        valid = None
    else:
        valid_np = np.zeros((slots, block), dtype=bool)
        for s in range(min(slots, active_slots)):
            if partial_cols and block > 1 and (s % 2 == 1):
                valid_np[s, : max(1, block // 2)] = True
            else:
                valid_np[s, :] = True
        valid = jnp.asarray(valid_np, dtype=jnp.bool_)

    return q, token_keys, token_bias, sinks, entries, top_k, valid


def _tol_for_dtype(dtype) -> float:
    if dtype == jnp.bfloat16:
        return 1.5e-2
    if dtype == jnp.float16:
        return 5e-3
    return 1e-4


def test_compressed_window_extend_registry_and_signatures():
    """TileLang & XLA registrations exist and pass signature validation."""
    assert _tl("compressed_window_extend") is not None
    assert _xla("compressed_window_extend") is not None
    assert kernel_registry.get("compressed_window_extend", platform=Platform.TILELANG, backend=Backend.GPU)
    assert kernel_registry.get("compressed_window_extend", platform=Platform.XLA, backend=Backend.ANY)
    assert kernel_registry.validate_signatures("compressed_window_extend")


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("with_entries", [False, True])
@pytest.mark.parametrize("use_sinks", [True, False])
def test_compressed_window_extend_parity_all_dtypes_and_modes(dtype, with_entries, use_sinks):
    """Exact parity vs block_sink_attention(Precision.HIGHEST) and XLA across dtypes & modes."""
    tl = _tl("compressed_window_extend")
    xla = _xla("compressed_window_extend")

    slots, heads, block, head_dim = 4, 32, 16, 128
    l_tok, e_max, k_sel = 80, 128, 64
    scale = head_dim**-0.5

    q, tok_k, tok_b, sinks, entries, top_k, valid = _make_extend_inputs(
        slots=slots,
        heads=heads,
        block=block,
        head_dim=head_dim,
        l_tok=l_tok,
        e_max=e_max,
        k_sel=k_sel,
        dtype=dtype,
        use_sinks=use_sinks,
        with_entries=with_entries,
        active_slots=3,
        seed=101 + int(with_entries) * 7 + int(use_sinks) * 13,
    )

    out_tl = jax.jit(lambda a, b, c, d, e, f, g: tl(a, b, c, d, e, f, g, softmax_scale=scale))(
        q, tok_k, tok_b, sinks, entries, top_k, valid
    )
    out_xla = xla(q, tok_k, tok_b, sinks, entries, top_k, valid, softmax_scale=scale)
    out_ref = _ref_block_sink_attention(q, tok_k, tok_b, sinks, scaling=scale, entries=entries, top_k=top_k, valid=valid)

    tol = _tol_for_dtype(dtype)
    assert out_tl.shape == out_xla.shape == out_ref.shape
    assert out_tl.dtype == out_xla.dtype == tok_k.dtype
    assert jnp.isfinite(out_tl).all()
    assert _max_abs(out_tl, out_xla) < tol
    if use_sinks:
        assert _max_abs(out_tl, out_ref) < tol

    # Inactive slot 3 and partial-col padding cells must be exact zeros.
    np.testing.assert_array_equal(np.asarray(out_tl[3], dtype=np.float32), 0.0)
    np.testing.assert_array_equal(np.asarray(out_tl[1, :, block // 2 :, :], dtype=np.float32), 0.0)


@pytest.mark.parametrize(
    ("slots", "active_slots", "heads", "block", "head_dim", "l_tok", "e_max", "k_sel"),
    [
        # DeepSeek-V4.1 B=8 active out of 64 slots (TP=2 H=32, D=512, blk=64, K_sel=512)
        (64, 8, 32, 64, 512, 192, 1024, 512),
        # DeepSeek-V4.1 TP=1 H=64, D=512, partial active slots + large K_sel=512
        (16, 4, 64, 64, 512, 192, 1024, 512),
        # DeepSeek-V4 HCA / sliding (entries=None path, long token_keys)
        (16, 6, 32, 64, 512, 320, 0, 0),
        # Non-aligned / remainder shapes (3-slice D=576, unaligned D=48, non-pow2 H=24, blk=7, l_tok=37, k_sel=19)
        (4, 2, 24, 7, 576, 37, 64, 19),
        (4, 3, 24, 7, 48, 37, 64, 19),
    ],
)
def test_compressed_window_extend_deepseek_v41_and_boundary_shapes(
    slots, active_slots, heads, block, head_dim, l_tok, e_max, k_sel
):
    """Verify real DeepSeek-V4.1 (D=512, H=32/64, blk=64, K_sel=512) and boundary shapes."""
    tl = _tl("compressed_window_extend")
    with_entries = e_max > 0 and k_sel > 0
    scale = head_dim**-0.5

    q, tok_k, tok_b, sinks, entries, top_k, valid = _make_extend_inputs(
        slots=slots,
        heads=heads,
        block=block,
        head_dim=head_dim,
        l_tok=l_tok,
        e_max=e_max,
        k_sel=k_sel,
        dtype=jnp.bfloat16,
        use_sinks=True,
        with_entries=with_entries,
        active_slots=active_slots,
        seed=202 + slots + heads + head_dim,
    )

    out_tl = jax.jit(lambda a, b, c, d, e, f, g: tl(a, b, c, d, e, f, g, softmax_scale=scale))(
        q, tok_k, tok_b, sinks, entries, top_k, valid
    )

    assert out_tl.shape == q.shape
    assert out_tl.dtype == jnp.bfloat16
    assert jnp.isfinite(out_tl).all()

    # Verify inactive slots are exact zeros without running full 64-slot XLA gather on huge shapes.
    if active_slots < slots:
        np.testing.assert_array_equal(np.asarray(out_tl[active_slots:], dtype=np.float32), 0.0)

    # Compare active slots against exact block_sink_attention(Precision.HIGHEST).
    a = active_slots
    out_ref = _ref_block_sink_attention(
        q[:a],
        tok_k[:a],
        tok_b[:a],
        sinks,
        scaling=scale,
        entries=None if entries is None else entries[:a],
        top_k=None if top_k is None else top_k[:a],
        valid=None if valid is None else valid[:a],
    )
    assert _max_abs(out_tl[:a], out_ref) < 1.5e-2


def test_compressed_window_extend_edge_cases_all_invalid_and_valid_none():
    """Verify all-invalid slots, all-MASK_MIN rows, all-(-1) top_k, and valid=None."""
    tl = _tl("compressed_window_extend")
    xla = _xla("compressed_window_extend")

    slots, heads, block, head_dim, l_tok, e_max, k_sel = 4, 16, 8, 128, 40, 32, 16
    scale = head_dim**-0.5

    # 1. All-invalid valid mask -> exact 0.0 everywhere.
    q, tok_k, tok_b, sinks, entries, top_k, _ = _make_extend_inputs(
        slots=slots,
        heads=heads,
        block=block,
        head_dim=head_dim,
        l_tok=l_tok,
        e_max=e_max,
        k_sel=k_sel,
        dtype=jnp.bfloat16,
        use_sinks=True,
        with_entries=True,
        active_slots=None,
        seed=301,
    )
    all_false = jnp.zeros((slots, block), dtype=jnp.bool_)
    out_zero = tl(q, tok_k, tok_b, sinks, entries, top_k, all_false, softmax_scale=scale)
    assert jnp.isfinite(out_zero).all()
    np.testing.assert_array_equal(np.asarray(out_zero, dtype=np.float32), 0.0)

    # 2. All token_bias = MASK_MIN and all top_k = -1 with sink -> all mass on sink -> ~0.0.
    all_masked_bias = jnp.full((slots, block, l_tok), _MASK_MIN, dtype=jnp.float32)
    all_neg_topk = jnp.full((slots, block, k_sel), -1, dtype=jnp.int32)
    out_sink_only = tl(q, tok_k, all_masked_bias, sinks, entries, all_neg_topk, None, softmax_scale=scale)
    assert jnp.isfinite(out_sink_only).all()
    assert float(jnp.abs(out_sink_only.astype(jnp.float32)).max()) < 1e-5

    # 3. valid=None matches XLA and block_sink_attention.
    out_tl = tl(q, tok_k, tok_b, sinks, entries, top_k, None, softmax_scale=scale)
    out_xla = xla(q, tok_k, tok_b, sinks, entries, top_k, None, softmax_scale=scale)
    assert _max_abs(out_tl, out_xla) < 1.5e-2

    # 4. Sink-free all-MASK_MIN token_bias (entries=None) matches XLA uniform average.
    q_f32, tk_f32, _, _, _, _, _ = _make_extend_inputs(
        slots=2,
        heads=8,
        block=4,
        head_dim=64,
        l_tok=24,
        e_max=0,
        k_sel=0,
        dtype=jnp.float32,
        use_sinks=False,
        with_entries=False,
        active_slots=None,
        seed=309,
    )
    all_mask_f32 = jnp.full((2, 4, 24), _MASK_MIN, dtype=jnp.float32)
    out_u_tl = tl(q_f32, tk_f32, all_mask_f32, None, None, None, None, softmax_scale=64**-0.5)
    out_u_xla = xla(q_f32, tk_f32, all_mask_f32, None, None, None, None, softmax_scale=64**-0.5)
    assert jnp.isfinite(out_u_tl).all()
    assert _max_abs(out_u_tl, out_u_xla) < 1e-4


def test_compressed_window_extend_dynamic_shape_cubin_reuse():
    """Verify dynamic (S, blk, L_tok, E_max, K_sel) reuses ONE compiled TileLang prim_func."""
    from ejkernel.kernels._tilelang.compressed_window_extend import _impl as cwe_impl

    tl = _tl("compressed_window_extend")
    heads, head_dim = 32, 512
    scale = head_dim**-0.5

    # Warm up first bucket to populate _PRIM_CACHE.
    first_shape = (8, 8, 136, 256, 64)
    q0, tk0, tb0, s0, e0, k0, v0 = _make_extend_inputs(
        slots=first_shape[0],
        heads=heads,
        block=first_shape[1],
        head_dim=head_dim,
        l_tok=first_shape[2],
        e_max=first_shape[3],
        k_sel=first_shape[4],
        dtype=jnp.bfloat16,
        active_slots=4,
        seed=401,
    )
    _ = tl(q0, tk0, tb0, s0, e0, k0, v0, softmax_scale=scale)
    prim_count_after_first = len(cwe_impl._PRIM_CACHE)

    # Run multiple different (S, blk, L_tok, E_max, K_sel) buckets with same (H, D, dtype).
    for idx, (s, blk, l_tok, e_max, k_sel) in enumerate(
        [(16, 16, 144, 512, 128), (32, 32, 160, 1024, 256), (64, 64, 192, 2048, 512)]
    ):
        q, tk, tb, sinks, ent, topk, val = _make_extend_inputs(
            slots=s,
            heads=heads,
            block=blk,
            head_dim=head_dim,
            l_tok=l_tok,
            e_max=e_max,
            k_sel=k_sel,
            dtype=jnp.bfloat16,
            active_slots=2,
            seed=410 + idx,
        )
        out = tl(q, tk, tb, sinks, ent, topk, val, softmax_scale=scale)
        assert out.shape == (s, heads, blk, head_dim)
        assert jnp.isfinite(out).all()
        np.testing.assert_array_equal(np.asarray(out[2:], dtype=np.float32), 0.0)

    assert len(cwe_impl._PRIM_CACHE) == prim_count_after_first


def test_compressed_window_extend_module_op_gpu_default():
    """Public module compressed_window_extend auto-selects TileLang on NVIDIA GPU and matches XLA."""
    from ejkernel.modules import (
        CompressedWindowExtend,
        CompressedWindowExtendConfig,
        compressed_window_extend,
    )

    cfg = CompressedWindowExtendConfig(platform="tilelang", backend="gpu")
    assert CompressedWindowExtendConfig.from_json(cfg.to_json()).platform == "tilelang"
    assert "create_shard_map_wrapper" in CompressedWindowExtend.__dict__

    op = CompressedWindowExtend()
    assert op.get_impl(op.heuristic_cfg(None)) is _tl("compressed_window_extend")

    q, tk, tb, sinks, ent, topk, val = _make_extend_inputs(
        slots=8,
        heads=32,
        block=16,
        head_dim=512,
        l_tok=144,
        e_max=512,
        k_sel=128,
        dtype=jnp.bfloat16,
        active_slots=3,
        seed=501,
    )
    out_auto = compressed_window_extend(q, tk, tb, sinks, entries=ent, top_k=topk, valid=val)
    out_xla = compressed_window_extend(q, tk, tb, sinks, entries=ent, top_k=topk, valid=val, platform="xla")
    assert jnp.isfinite(out_auto).all()
    assert _max_abs(out_auto, out_xla) < 1.5e-2


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
def test_compressed_window_extend_nan_poisoned_masked_keys_and_entries(dtype):
    """Stale NaN/Inf/garbage in masked token_keys, unused entries, and inactive slots must never leak."""
    tl = _tl("compressed_window_extend")
    xla = _xla("compressed_window_extend")

    slots, heads, block, head_dim = 4, 32, 16, 128
    l_tok, e_max, k_sel = 80, 128, 32
    scale = head_dim**-0.5

    q, tok_k, tok_b, sinks, entries, top_k, valid = _make_extend_inputs(
        slots=slots,
        heads=heads,
        block=block,
        head_dim=head_dim,
        l_tok=l_tok,
        e_max=e_max,
        k_sel=k_sel,
        dtype=dtype,
        use_sinks=True,
        with_entries=True,
        active_slots=2,
        seed=777,
    )

    # Clean reference with zeroed masked keys / unused entries.
    tok_b_np = np.array(tok_b, dtype=np.float32, copy=True)
    # Also ensure partially masked tile: first 48 keys (ring) are masked for all queries on slot 0.
    tok_b_np[0, :, :48] = _MASK_MIN
    tok_b_np[0, :, 48:64] = 0.0
    tok_b_np[0, :, 64:] = _MASK_MIN
    any_tok_live = np.any(tok_b_np > -1.0e37, axis=1)  # [S, L_tok]

    tok_k_clean_np = np.asarray(tok_k, dtype=np.float32).copy()
    tok_k_poison_np = tok_k_clean_np.copy()
    tok_k_clean_np[~any_tok_live] = 0.0
    tok_k_poison_np[~any_tok_live] = np.nan
    # Inactive slots 2, 3 poisoned with NaN everywhere.
    tok_k_poison_np[2:] = np.nan

    top_k_np = np.asarray(top_k, dtype=np.int32)
    ent_used = np.zeros((slots, e_max), dtype=bool)
    for s in range(2):
        ids = top_k_np[s]
        good = ids[(ids >= 0) & (ids < e_max)]
        ent_used[s, good] = True
    ent_clean_np = np.asarray(entries, dtype=np.float32).copy()
    ent_poison_np = ent_clean_np.copy()
    ent_clean_np[~ent_used] = 0.0
    ent_poison_np[~ent_used] = np.nan

    tok_b_use = jnp.asarray(tok_b_np, jnp.float32)
    tok_k_clean = jnp.asarray(tok_k_clean_np, dtype)
    tok_k_poison = jnp.asarray(tok_k_poison_np, dtype)
    ent_clean = jnp.asarray(ent_clean_np, dtype)
    ent_poison = jnp.asarray(ent_poison_np, dtype)

    out_ref = _ref_block_sink_attention(
        q, tok_k_clean, tok_b_use, sinks, scaling=scale, entries=ent_clean, top_k=top_k, valid=valid
    )
    out_xla = xla(q, tok_k_poison, tok_b_use, sinks, ent_poison, top_k, valid, softmax_scale=scale)
    out_tl = jax.jit(lambda a, b, c, d, e, f, g: tl(a, b, c, d, e, f, g, softmax_scale=scale))(
        q, tok_k_poison, tok_b_use, sinks, ent_poison, top_k, valid
    )

    tol = _tol_for_dtype(dtype)
    assert jnp.isfinite(out_tl).all(), "TileLang compressed_window_extend leaked NaN from poisoned masked keys/entries"
    assert jnp.isfinite(out_xla).all(), "XLA compressed_window_extend leaked NaN from poisoned masked keys/entries"
    assert _max_abs(out_tl, out_ref) < tol
    assert _max_abs(out_xla, out_ref) < tol
    np.testing.assert_array_equal(np.asarray(out_tl[2:], dtype=np.float32), 0.0)


if __name__ == "__main__":
    import statistics
    import time

    tl_fn = _tl("compressed_window_extend")
    for label, s, active, h, blk, d, l_tok, e_max, k_sel in [
        ("B=8/64 blk=64 H=32 D=512 K=512 (V4.1 TP=2)", 64, 8, 32, 64, 512, 192, 4096, 512),
        ("B=64/64 blk=64 H=32 D=512 K=512 (V4.1 TP=2)", 64, 64, 32, 64, 512, 192, 4096, 512),
        ("B=8/64 blk=64 H=64 D=512 K=512 (V4.1 TP=1)", 64, 8, 64, 64, 512, 192, 4096, 512),
    ]:
        q, tk, tb, sinks, ent, topk, val = _make_extend_inputs(
            slots=s,
            heads=h,
            block=blk,
            head_dim=d,
            l_tok=l_tok,
            e_max=e_max,
            k_sel=k_sel,
            dtype=jnp.bfloat16,
            active_slots=active,
            seed=999,
        )
        scale = d**-0.5
        j_tl = jax.jit(lambda a, b, c, d_, e, f, g, sc=scale: tl_fn(a, b, c, d_, e, f, g, softmax_scale=sc))
        j_ref = jax.jit(
            lambda a, b, c, d_, e, f, g, sc=scale: _ref_block_sink_attention(
                a, b, c, d_, scaling=sc, entries=e, top_k=f, valid=g
            )
        )
        out_tl = jax.block_until_ready(j_tl(q, tk, tb, sinks, ent, topk, val))
        out_ref = jax.block_until_ready(j_ref(q, tk, tb, sinks, ent, topk, val))
        err = _max_abs(out_tl, out_ref)

        for _ in range(5):
            jax.block_until_ready(j_tl(q, tk, tb, sinks, ent, topk, val))
        tl_ms = []
        for _ in range(20):
            t0 = time.perf_counter()
            jax.block_until_ready(j_tl(q, tk, tb, sinks, ent, topk, val))
            tl_ms.append((time.perf_counter() - t0) * 1e3)

        for _ in range(2):
            jax.block_until_ready(j_ref(q, tk, tb, sinks, ent, topk, val))
        ref_ms = []
        for _ in range(10):
            t0 = time.perf_counter()
            jax.block_until_ready(j_ref(q, tk, tb, sinks, ent, topk, val))
            ref_ms.append((time.perf_counter() - t0) * 1e3)

        med_tl = statistics.median(tl_ms)
        med_ref = statistics.median(ref_ms)
        print(
            f"{label}: TileLang={med_tl:.3f} ms | XLA+gather={med_ref:.3f} ms | "
            f"speedup={med_ref / med_tl:.1f}x | max_abs={err:.2e}"
        )
