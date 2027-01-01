# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Exercise the compiled BF16 training kernels, not their portable fallbacks."""

from __future__ import annotations

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.kernels._cute._sm100_utils import get_nvidia_compute_capability
from ejkernel.kernels._registry import Backend, Platform, kernel_registry

pytestmark = pytest.mark.skipif(get_nvidia_compute_capability() not in (100, 103), reason="requires Blackwell SM100/103")


def _check_vjp(name, shapes, targets, **kwargs):
    native = kernel_registry.get(name, platform=Platform.CUTE, backend=Backend.GPU)
    reference = kernel_registry.get(name, platform=Platform.XLA, backend=Backend.ANY)
    keys = jax.random.split(jax.random.key(42), len(shapes) + 1)
    inputs = tuple((jax.random.normal(keys[i], shape) * 0.25).astype(jnp.bfloat16) for i, shape in enumerate(shapes))
    if name == "qsa_block_sparse_attention" and len(inputs) == 4:
        # The block indexer returns FP32 scores even in BF16 models.
        inputs = (*inputs[:3], inputs[3].astype(jnp.float32))

    def forward(fn, *args):
        if name == "qsa_block_sparse_attention" and len(args) == 4:
            return fn(*args[:3], selected_block_scores=args[3], **kwargs)
        return fn(*args, **kwargs)

    out = jax.eval_shape(lambda *args: forward(reference, *args), *inputs)
    leaves, tree = jax.tree.flatten(out)
    cotangents = tree.unflatten(
        [
            (jax.random.normal(key, spec.shape) * 0.1).astype(spec.dtype)
            for key, spec in zip(jax.random.split(keys[-1], len(leaves)), leaves, strict=True)
        ]
    )

    def run(fn, xs, dy):
        y, pullback = jax.vjp(lambda *args: forward(fn, *args), *xs)
        return y, pullback(dy)

    compiled = jax.jit(lambda xs, dy: run(native, xs, dy)).lower(inputs, cotangents).compile()
    calls = re.findall(r'custom_call_target="(ejkernel_cute_[^"]+)"', compiled.as_text())
    for target in targets:
        assert any(call.startswith(f"ejkernel_cute_{target}_") for call in calls), (target, calls)
    actual = compiled(inputs, cotangents)
    expected = jax.jit(lambda xs, dy: run(reference, xs, dy))(inputs, cotangents)
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for i, (a, b) in enumerate(zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True)):
        assert a.shape == b.shape and a.dtype == b.dtype
        a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        error = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-8)
        assert error < 0.02, (name, i, error)
    if name in ("flash_attention", "qsa_block_sparse_attention"):
        for _ in range(4):
            replay = compiled(inputs, cotangents)
            for i, (a, b) in enumerate(zip(jax.tree.leaves(actual), jax.tree.leaves(replay), strict=True)):
                assert bool(jnp.array_equal(a, b)), (name, i, int(jnp.count_nonzero(a != b)))


@pytest.mark.parametrize("weighted", [False, True])
def test_rms_norm_sm100_training(weighted):
    shapes = [(129, 2048)]
    if weighted:
        shapes.append((2048,))
    _check_vjp("rms_norm", shapes, ("rms_f", "rms_b"), fp32_scale=True)


def test_gated_rms_norm_sm100_training():
    _check_vjp("rms_norm_gated", [(129, 4096), (129, 4096), (4096,)], ("rms_f", "rms_b"), n_groups=8)


@pytest.mark.parametrize("weighted", [False, True])
def test_inject_rms_norm_sm100_training(weighted):
    shapes = [(129, 4096), (129, 1024), (129, 4)]
    if weighted:
        shapes.append((4096,))
    _check_vjp("gated_residual_inject_rms_norm", shapes, ("gr_inf", "gr_inb"), fp32_scale=True)


def test_grouped_matmul_sm100_training():
    _check_vjp(
        "grouped_matmul",
        [(1024, 256), (4, 256, 512)],
        ("gmm_fwd", "gmm_drhs"),
        group_sizes=jnp.array([257, 0, 128, 639], dtype=jnp.int32),
        preferred_element_type=jnp.bfloat16,
    )


@pytest.mark.parametrize(("clusters", "rows"), [(1, 512), (2, 2048)])
def test_grouped_matmul_drhs_scheduler_reuse(clusters, rows):
    """Partial reduction tiles must not leave stale data in a reused output."""
    from ejkernel.kernels._cute.grouped_matmul._cute_impl import grouped_matmul_cute_drhs

    groups, k, n = 256, 2048, 1024
    # Keep the work queue busy through repeated wraps, including the 321-row
    # expert that previously lost a 128 x 256 tile on SM103.
    sizes = [321] * 160
    q, rem = divmod(groups * rows - sum(sizes), groups - len(sizes))
    sizes.extend(q + (i < rem) for i in range(96))
    gs = jnp.array(sizes, jnp.int32)
    x = jnp.ones((rows * groups, k), jnp.bfloat16)
    dy = jnp.ones((rows * groups, n), jnp.bfloat16)
    expected = gs[:, None, None].astype(x.dtype)

    def run(out, a, b, counts):
        return grouped_matmul_cute_drhs(a, b, counts, num_groups=groups)

    spec = jax.ShapeDtypeStruct((groups, k, n), x.dtype)
    compiled = jax.jit(run, donate_argnums=(0,), keep_unused=True).lower(spec, x, dy, gs).compile()
    assert re.search(rf'custom_call_target="ejkernel_cute_gmm_drhs_c{clusters}x1_\w+_dyn1_release_', compiled.as_text())
    check = jax.jit(lambda actual, ref: jnp.all(actual == ref))
    for _ in range(64):
        out = jnp.full(spec.shape, jnp.nan, x.dtype)
        address = out.unsafe_buffer_pointer()
        actual = compiled(out, x, dy, gs)
        assert actual.unsafe_buffer_pointer() == address
        assert bool(check(actual, expected))


@pytest.mark.parametrize("width", [512, 640, 1024, 1856])
def test_down_bwd_replay(width):
    """The same route must get the same derivative regardless of CTA issue order."""
    from ejkernel.kernels._cute.grouped_matmul._cute_impl import grouped_matmul_cute_down_bwd_fused

    rows, k = 8192, 2048
    sizes = jnp.array([257, 0, 1107, 6811], jnp.int32)
    active = int(sizes.sum())
    shapes = [(rows, k), (4, width, k), (rows, width), (rows,)]
    g, wd, h, w = [(jax.random.normal(jax.random.key(i), s) * 0.125).astype(jnp.bfloat16) for i, s in enumerate(shapes)]
    if width == 1856:
        h = jnp.square(h)
    inputs = g, wd, sizes, h, w.astype(jnp.float32)

    def down(*args):
        return grouped_matmul_cute_down_bwd_fused(*args, dh_act_bwd="relu2" if width == 1856 else None)

    compiled = jax.jit(down).lower(*inputs).compile()
    assert 'custom_call_target="ejkernel_cute_gmm_downbwd_' in compiled.as_text()
    first = jax.block_until_ready(compiled(*inputs))
    for _ in range(4):
        for i, (x, y) in enumerate(zip(first, compiled(*inputs), strict=True)):
            assert bool(jnp.array_equal(x, y)), (i, int(jnp.count_nonzero(x != y)))
    u = jnp.concatenate(
        [
            jnp.dot(g[a:b], wd[i].T, preferred_element_type=jnp.float32)
            for i, (a, b) in enumerate([(0, 257), (257, 257), (257, 1364), (1364, active)])
        ]
    )
    dh = u * w[:active, None].astype(jnp.float32)
    if width == 1856:
        dh *= 2 * jnp.sqrt(h[:active].astype(jnp.float32))
    hs = h[:active].astype(jnp.float32) * w[:active, None].astype(jnp.float32)
    dw = (u * h[:active].astype(jnp.float32)).sum(-1)
    for x, y in zip(first, (dh, hs, dw), strict=True):
        assert not jnp.any(x[active:])
        assert jnp.linalg.norm(x[:active].astype(jnp.float32) - y) < 0.005 * jnp.linalg.norm(y)


@pytest.mark.parametrize(("act", "width"), [("swiglu", 512), ("geglu", 384)])
def test_gated_moe_grid_stride_and_padding(act, width):
    from ejkernel.kernels._cute.grouped_matmul._cute_impl import (
        grouped_matmul_cute_gated_act_bwd,
        grouped_matmul_cute_gated_act_fwd,
    )

    # Multiple grid strides in the active region, an empty expert and a partial tail.
    rows, active = 16385, 9113
    x = (jax.random.normal(jax.random.key(43), (rows, 2 * width)) * 0.25).astype(jnp.bfloat16)
    dy = (jax.random.normal(jax.random.key(44), (rows, width)) * 0.1).astype(x.dtype)
    sizes = jnp.array([257, 0, active - 257], jnp.int32)

    def training(pre, dout, gs):
        return (
            grouped_matmul_cute_gated_act_fwd(pre, act, group_sizes=gs),
            grouped_matmul_cute_gated_act_bwd(pre, dout, act, group_sizes=gs),
        )

    def reference(pre):
        gate, up = jnp.split(pre.astype(jnp.float32), 2, axis=-1)
        return ((jax.nn.silu if act == "swiglu" else jax.nn.gelu)(gate) * up).astype(pre.dtype)

    compiled = jax.jit(training).lower(x, dy, sizes).compile()
    for direction in ("mfwd", "mbwd"):
        assert f'custom_call_target="ejkernel_cute_gmm_gated_{direction}_{act}_' in compiled.as_text()
    y, pullback = jax.vjp(reference, x[:active])
    for actual, expected in zip(compiled(x, dy, sizes), (y, *pullback(dy[:active])), strict=True):
        assert actual.dtype == expected.dtype
        assert not jnp.any(actual[active:])
        diff = (actual[:active].astype(jnp.float32) - expected.astype(jnp.float32)).ravel()
        assert jnp.linalg.norm(diff) < 0.02 * jnp.linalg.norm(expected.astype(jnp.float32))


@pytest.mark.parametrize(("rows", "groups", "eligible"), [(1024, 256, False), (32768, 256, True), (40960, 512, True)])
def test_auto_gmm_avoids_expanded_expert_buffers(rows, groups, eligible):
    from ejkernel.kernels._cute.grouped_matmul import is_cute_grouped_matmul_eligible

    bf16 = jnp.bfloat16
    for k, n, act in [(2304, 2048, "swiglu"), (1024, 2304, None), (2304, 1024, None)]:
        assert (
            is_cute_grouped_matmul_eligible(
                rows, k, n, groups, groups, bf16, bf16, bf16, fuse_act=act, require_large_m=True
            )
            is eligible
        )


@pytest.mark.parametrize(
    ("dk", "dv", "batch", "kv_heads"),
    [
        (128, 128, 1, 2),
        (192, 128, 1, 2),
        (256, 256, 1, 2),
        (192, 128, 2, 8),
        (256, 256, 2, 2),
        (128, 128, 2, 1),
    ],
)
def test_flash_attention_sm100_training(dk, dv, batch, kv_heads):
    _check_vjp(
        "flash_attention",
        [(batch, 512, 8, dk), (batch, 512, kv_heads, dk), (batch, 512, kv_heads, dv)],
        ("fa4_fwd", "fa4_bwd_dq", "fa4_bwd_dkv"),
        causal=True,
    )


@pytest.mark.parametrize("softmax_dtype", [jnp.float32, jnp.dtype(jnp.bfloat16)])
def test_sparse_attention_sm100_training(softmax_dtype):
    starts = jnp.broadcast_to(jnp.array([0, 128, 384], jnp.int32), (1, 1, 512, 3))
    _check_vjp(
        "qsa_block_sparse_attention",
        [(1, 512, 8, 256), (1, 512, 2, 256), (1, 512, 2, 256)],
        ("qsa_fwd256v9", "qsa_bwddq256v9", "qsa_dkv256v13"),
        block_starts=starts,
        block_size=128,
        causal=True,
        softmax_dtype=softmax_dtype,
    )


@pytest.mark.parametrize("heads", [8, 16, 24])
def test_sparse_attention_ste_block4_sm100_training(heads):
    # Both halves of a 64-key tile, plus unsorted and masked slots. Include
    # selected scores as a differentiable argument to exercise the dSTE kernel.
    starts = jnp.broadcast_to(jnp.array([36, 0, 128, 28, 60, 4, -1, 64], jnp.int32), (1, 1, 256, 8))
    _check_vjp(
        "qsa_block_sparse_attention",
        [(1, 256, heads, 256), (1, 256, 2, 256), (1, 256, 2, 256), starts.shape],
        ("qsa_fwd256v9", "qsa_bwddq256v9", "qsa_dkv256v13", "qsa_sortblkv7"),
        block_starts=starts,
        block_size=4,
        causal=True,
    )


@pytest.mark.parametrize(("dim", "batch", "length"), [(128, 1, 256), (256, 1, 256), (256, 2, 2049), (128, 2, 4097)])
def test_sparse_score_backward_replay(dim, batch, length):
    # Overlapping selections give each key many query contributions. Check
    # the FP32 gradient before BF16 rounding can mask an unordered reduction.
    native = kernel_registry.get("qsa_block_topk_select", platform=Platform.CUTE, backend=Backend.GPU)
    q = jax.random.normal(jax.random.key(13), (batch, length, 4, dim))
    k = jax.random.normal(jax.random.key(14), (batch, 64, dim))
    ds = jax.random.normal(jax.random.key(15), (batch, length, 16)).at[:, ::13].set(0)
    ends = jnp.broadcast_to(jnp.arange(64, dtype=jnp.int32), (batch, 64))
    pos = jnp.broadcast_to(jnp.arange(length, dtype=jnp.int32), (batch, length))

    def run(query, keys, cotangent):
        def loss(x, y):
            pk, scores = native(x, y, ends >= 0, ends, pos, pos >= 0, k_pick=16)
            return jnp.sum(scores * cotangent), pk

        return jax.grad(loss, argnums=(0, 1), has_aux=True)(query, keys)

    compiled = jax.jit(run).lower(q, k, ds).compile()
    assert 'custom_call_target="ejkernel_cute_qsa_topk_bwd_v5_' in compiled.as_text()
    (dq, dk), picks = compiled(q, k, ds)
    for _ in range(4):
        (rq, rk), rp = compiled(q, k, ds)
        for x, y in ((picks, rp), (dq, rq), (dk, rk)):
            assert bool(jnp.array_equal(x, y)), int(jnp.count_nonzero(x != y))

    def selected(query, keys):
        gathered = keys[jnp.arange(batch)[:, None, None], jnp.maximum(picks, 0)]
        dots = jnp.einsum("bqhd,bqkd->bqhk", query, gathered, precision="highest")
        return (jnp.where(picks >= 0, ds, 0) * jax.nn.relu(dots).sum(axis=2)).sum() / (dim**0.5)

    for x, y in zip((dq, dk), jax.grad(selected, argnums=(0, 1))(q, k), strict=True):
        assert jnp.linalg.norm(x - y) < 0.001 * jnp.linalg.norm(y)


def test_sparse_query_table_only_for_amortized_bounded_fp32_workloads():
    from ejkernel.kernels._cute.qsa_block_topk_select._sm100_bwd import _use_query_sums

    assert _use_query_sums(65536, 4, 256, 512, 0)
    assert _use_query_sums(32768, 4, 128, 512, 0)
    assert not _use_query_sums(65537, 4, 256, 512, 0)
    assert not _use_query_sums(65536, 4, 256, 16, 0)
    assert not _use_query_sums(65536, 3, 256, 512, 0)
    assert not _use_query_sums(65536, 4, 256, 512, 1)
    assert not _use_query_sums(65536, 4, 256, 512, 2)


@pytest.mark.parametrize("dim", [128, 256])
def test_sparse_score_all_relu_masks(dim):
    # Make each of the 16 head subsets occur with a large enough pick count
    # to select the query-sum path. Cover both zero scores and zero dScores.
    native = kernel_registry.get("qsa_block_topk_select", platform=Platform.CUTE, backend=Backend.GPU)
    n, p = 129, 512
    q = jax.random.normal(jax.random.key(101), (1, n, 4, dim))
    q = q.at[..., :4].set(jnp.eye(4))
    signs = ((jnp.arange(p)[:, None] >> jnp.arange(4)) & 1) * 2 - 1
    k = jnp.zeros((1, p, dim)).at[0, :, :4].set(signs.astype(jnp.float32))
    ds = jax.random.normal(jax.random.key(102), (1, n, p)).at[:, ::11].set(0)
    ends = jnp.arange(p, dtype=jnp.int32)[None, :]
    pos = jnp.full((1, n), p, jnp.int32).at[0, 0].set(-1).at[0, 1].set(21)

    def evaluate(x, y, cotangent):
        def score(a, b):
            ids, values = native(a, b, ends >= 0, ends, pos, pos >= 0, k_pick=p, sm_scale=1.0)
            return (values * cotangent).sum(), ids

        return jax.grad(score, (0, 1), has_aux=True)(x, y)

    op = jax.jit(evaluate).lower(q, k, ds).compile()
    assert 'custom_call_target="ejkernel_cute_qsa_topk_bwd_v7_gather4_' in op.as_text()
    (dq, dk), ids = op(q, k, ds)
    assert bool(jnp.all(ids[0, 0] == -1))
    assert int((ids[0, 1] >= 0).sum()) == 22
    assert bool(jnp.all(jnp.sort(ids[0, 2:]) == ends))
    for _ in range(4):
        (rq, rk), rid = op(q, k, ds)
        assert all(bool(jnp.array_equal(a, b)) for a, b in ((ids, rid), (dq, rq), (dk, rk)))

    def selected(a, b):
        keys = b[0, jnp.maximum(ids[0], 0)]
        dots = jnp.einsum("qhd,qkd->qhk", a[0], keys, precision="highest")
        return (jnp.where(ids[0] >= 0, ds[0], 0) * jax.nn.relu(dots).sum(axis=1)).sum()

    for observed, expected in zip((dq, dk), jax.grad(selected, (0, 1))(q, k), strict=True):
        assert jnp.linalg.norm(observed - expected) < 1e-5 * jnp.linalg.norm(expected)


def test_sparse_score_split_tails_and_empty_keys():
    # 1027 queries => two disjoint, strided splits. Each complete key gets
    # either 513 or 514 contributions per split. The last key gets none.
    from ejkernel.kernels._cute.qsa_block_topk_select._sm100_bwd import get_cute_qsa_topk_bwd_ffi

    n, p, d, pick = 1027, 513, 128, 512
    q = jnp.ones((n, 4, d), jnp.float32)
    k = jnp.ones((1, p, d), jnp.float32)
    pk = jnp.broadcast_to(jnp.arange(pick, dtype=jnp.int32), (n, pick))
    ds = jnp.broadcast_to((jnp.arange(n, dtype=jnp.int32) % 13).astype(jnp.float32)[:, None], pk.shape)
    order = jnp.arange(n * pick, dtype=jnp.int32).reshape(n, pick).T.ravel()
    bounds = jnp.minimum(jnp.arange(p + 1, dtype=jnp.int32), pick) * n
    fn = get_cute_qsa_topk_bwd_ffi(
        batch=1,
        q_len=n,
        num_heads=4,
        head_dim=d,
        num_blocks=p,
        k_pick=pick,
        sm_scale=1.0,
        q_dtype=q.dtype,
        k_dtype=k.dtype,
    )
    args = q, k, pk, ds, order, bounds
    op = jax.jit(fn).lower(*args).compile()
    assert 'custom_call_target="ejkernel_cute_qsa_topk_bwd_v7_gather4_' in op.as_text()
    dq, parts, masks = op(*args)
    assert parts.shape == (p, 2, d)
    assert bool(jnp.all(dq == (ds[:, :1] * pick)[:, :, None]))
    assert bool(jnp.all(masks == jnp.where(ds == 0, 0, 15)))
    assert bool(jnp.all(parts[-1] == 0))
    for split in range(2):
        assert bool(jnp.all(parts[:-1, split] == 4 * ds[split::2, 0].sum()))


def test_sparse_score_sm100_training():
    # Positive, exactly representable increasing keys avoid ties at the top-k cutoff.
    q = jnp.full((1, 128, 2, 256), 0.125, jnp.bfloat16)
    k = jnp.broadcast_to(jnp.arange(256, dtype=jnp.bfloat16)[None, :, None] / 256, (1, 256, 256))
    valid = jnp.ones((1, 128), jnp.bool_)
    complete = jnp.ones((1, 256), jnp.bool_)
    ends = jnp.arange(256, dtype=jnp.int32)[None, :]
    positions = jnp.arange(128, dtype=jnp.int32)[None, :] + 128

    def compile_step(platform, backend):
        fn = kernel_registry.get("qsa_block_topk_select", platform=platform, backend=backend)

        def loss(q, k):
            picked, scores = fn(q, k, complete, ends, positions, valid, k_pick=16)
            return scores.sum(), picked

        return jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)).lower(q, k).compile()

    native = compile_step(Platform.CUTE, Backend.GPU)
    hlo = native.as_text()
    for kernel in ("score", "radix", "bwd"):
        assert f'custom_call_target="ejkernel_cute_qsa_topk_{kernel}_' in hlo
    ref = compile_step(Platform.XLA, Backend.ANY)
    (loss, picks), grads = native(q, k)
    (ref_loss, ref_picks), ref_grads = ref(q, k)
    np.testing.assert_array_equal(picks, ref_picks)
    np.testing.assert_allclose(loss, ref_loss, rtol=1e-5)
    for actual, expected in zip(grads, ref_grads, strict=True):
        assert actual.dtype == expected.dtype == jnp.bfloat16
        np.testing.assert_allclose(actual.astype(jnp.float32), expected.astype(jnp.float32), rtol=0.02, atol=1e-5)
