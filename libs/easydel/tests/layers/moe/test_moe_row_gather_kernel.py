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

"""``moe_row_gather_kernel``: the fused-MoE dispatch/combine row gathers through the Pallas TPU kernels.

Pins, on TPU:

* ``permute`` / ``unpermute`` with ``row_gather_kernel=True`` route every token copy to the right expert row and
  combine it with the right weight (float64 reference), give the default path's values and gradients, and lower to
  the kernels;
* shapes the kernels cannot take fall back to exactly the default result, and ``row_gather_kernel=None`` (the
  fused MoE's default) gives the kernel result where the kernels apply and the default result elsewhere;
* the fused MoE block with ``moe_row_gather_kernel`` matches the flag-off block in outputs and input gradients
  (fsdp-only, and tp with the deferred TP reduce, where the combine sees full-width rows).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx
from easydel.layers.moe._communication_utils import (
    permute,
    row_gather_combine_unsupported_reason,
    row_gather_dispatch_unsupported_reason,
    row_gather_valid_prefix_unsupported_reason,
    sort_activations_valid_prefix,
    unpermute,
)

pytestmark = pytest.mark.skipif(jax.default_backend() != "tpu", reason="Pallas TPU row-gather kernels")

BF16, F32 = jnp.bfloat16, jnp.float32
T, K, H, E = 1024, 8, 2048, 16
AXIS_NAMES = ("pp", "dp", "fsdp", "ep", "tp", "sp")


def _inputs(hidden=H, seed=0):
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal((1, T, hidden)), F32).astype(BF16)
    logits = jnp.asarray(rng.standard_normal((T, E)), F32)
    ct = jnp.asarray(rng.standard_normal((T, hidden)), F32)
    return x, logits, ct


def _moe(x, logits, flag):
    """permute -> an expert-dependent row op -> unpermute (the fused path's dispatch/combine contract)."""
    xs, sorted_sel, weights, _gs, sorted_experts = permute(
        x, logits, num_experts_per_tok=K, num_experts=E, dtype=BF16, row_gather_kernel=flag
    )
    factor = 1.0 + sorted_experts.astype(F32)[:, None] / E
    y = (xs.astype(F32) * factor).astype(BF16)
    out = unpermute(y, sorted_sel, weights, 1, T, num_experts_per_tok=K, dtype=BF16, row_gather_kernel=flag)
    return out[0]


def _loss(flag, ct):
    return lambda x, logits: jnp.sum(_moe(x, logits, flag).astype(F32) * ct)


def _rel(a, b):
    a, b = np.asarray(jnp.asarray(a, F32), np.float64), np.asarray(jnp.asarray(b, F32), np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def test_kernel_dispatch_combine_matches_float64_routing():
    x, logits, _ = _inputs()
    out = np.asarray(jax.jit(lambda a, b: _moe(a, b, True))(x, logits).astype(F32), np.float64)
    weights, experts = jax.lax.top_k(logits, K)
    xf = np.asarray(x[0].astype(F32), np.float64)
    ref = np.zeros((T, H), np.float64)
    for j in range(K):
        factor = 1.0 + np.asarray(experts[:, j], np.float64)[:, None] / E
        routed = np.asarray(jnp.asarray(xf * factor, F32).astype(BF16).astype(F32), np.float64)
        ref += np.asarray(weights[:, j], np.float64)[:, None] * routed
    # fp32 accumulation, one bf16 rounding of the result.
    assert np.all(np.abs(out - ref) <= 2.0**-8 * np.abs(ref) + 1e-4)


def test_kernel_path_matches_default_values_and_grads():
    x, logits, ct = _inputs()
    out_def = jax.jit(lambda a, b: _moe(a, b, False))(x, logits)
    out_ker = jax.jit(lambda a, b: _moe(a, b, True))(x, logits)
    assert _rel(out_ker, out_def) < 4e-3
    (gx_def, gl_def) = jax.jit(jax.grad(_loss(False, ct), argnums=(0, 1)))(x, logits)
    (gx_ker, gl_ker) = jax.jit(jax.grad(_loss(True, ct), argnums=(0, 1)))(x, logits)
    assert np.isfinite(np.asarray(gx_ker, np.float32)).all() and np.isfinite(np.asarray(gl_ker)).all()
    assert _rel(gx_ker, gx_def) < 5e-3, _rel(gx_ker, gx_def)
    assert _rel(gl_ker, gl_def) < 5e-3, _rel(gl_ker, gl_def)


def test_kernel_path_lowers_to_the_pallas_kernels():
    x, logits, ct = _inputs()

    def custom_calls(flag):
        fn = jax.jit(jax.value_and_grad(_loss(flag, ct), argnums=(0, 1)))
        return fn.lower(x, logits).compile().as_text().count("tpu_custom_call")

    # fwd: pack + gather, pack + gather-sum; bwd: pack + gather-sum, pack + scaled gather with row dot.
    assert custom_calls(True) - custom_calls(False) >= 8


def test_unsupported_shapes_fall_back_to_the_default_result():
    x, logits, ct = _inputs(hidden=192)
    out_def = jax.jit(lambda a, b: _moe(a, b, False))(x, logits)
    out_ker = jax.jit(lambda a, b: _moe(a, b, True))(x, logits)
    np.testing.assert_array_equal(np.asarray(out_ker, np.float32), np.asarray(out_def, np.float32))
    g_def = jax.jit(jax.grad(_loss(False, ct)))(x, logits)
    g_ker = jax.jit(jax.grad(_loss(True, ct)))(x, logits)
    np.testing.assert_array_equal(np.asarray(g_ker, np.float32), np.asarray(g_def, np.float32))


def test_automatic_setting_is_the_kernel_path_where_the_kernels_apply():
    """``row_gather_kernel=None`` uses full Pallas on wide tables, hybrid XLA gather + Pallas gather-sum on narrow
    tables (``H <= 2560``), and the default path where the kernels do not apply."""
    # Wide table (H=3072 > 2560): auto equals full Pallas (flag=True) bit for bit in fwd and bwd.
    x_wide, logits_wide, ct_wide = _inputs(hidden=3072, seed=1)
    out_auto = jax.jit(lambda a, b: _moe(a, b, None))(x_wide, logits_wide)
    out_kernel = jax.jit(lambda a, b: _moe(a, b, True))(x_wide, logits_wide)
    np.testing.assert_array_equal(np.asarray(out_auto, np.float32), np.asarray(out_kernel, np.float32))
    g_auto = jax.jit(jax.grad(_loss(None, ct_wide), argnums=(0, 1)))(x_wide, logits_wide)
    g_kernel = jax.jit(jax.grad(_loss(True, ct_wide), argnums=(0, 1)))(x_wide, logits_wide)
    for a, b in zip(g_auto, g_kernel, strict=True):
        np.testing.assert_array_equal(np.asarray(a, np.float32), np.asarray(b, np.float32))

    # Narrow table (H=2048 <= 2560): auto uses XLA gather + Pallas gather-sum.
    # Isolated combine VJP is bit-exact on d_intermediate and fp32-order on d_weights; inside fused `_moe`, XLA can
    # fuse adjacent bf16->f32 casts so full grads match within bf16 tolerance (< 5e-3).
    x, logits, ct = _inputs()
    out_auto = jax.jit(lambda a, b: _moe(a, b, None))(x, logits)
    out_kernel = jax.jit(lambda a, b: _moe(a, b, True))(x, logits)
    np.testing.assert_array_equal(np.asarray(out_auto, np.float32), np.asarray(out_kernel, np.float32))
    gx_auto, gl_auto = jax.jit(jax.grad(_loss(None, ct), argnums=(0, 1)))(x, logits)
    gx_kernel, gl_kernel = jax.jit(jax.grad(_loss(True, ct), argnums=(0, 1)))(x, logits)
    assert _rel(gx_auto, gx_kernel) < 5e-3, _rel(gx_auto, gx_kernel)
    assert _rel(gl_auto, gl_kernel) < 5e-3, _rel(gl_auto, gl_kernel)

    from easydel.layers.moe._communication_utils import kernel_unsort_combine

    xs, sorted_sel, weights, _gs, sorted_experts = permute(
        x, logits, num_experts_per_tok=K, num_experts=E, dtype=BF16, row_gather_kernel=False
    )
    y = (xs.astype(F32) * (1.0 + sorted_experts.astype(F32)[:, None] / E)).astype(BF16)

    def _combine_loss(use_xla: bool):
        return lambda inter, w: jnp.sum(
            kernel_unsort_combine(inter, sorted_sel, w, BF16, use_xla_gather=use_xla).astype(F32) * ct
        )

    di_xla, dw_xla = jax.jit(jax.grad(_combine_loss(True), argnums=(0, 1)))(y, weights)
    di_pal, dw_pal = jax.jit(jax.grad(_combine_loss(False), argnums=(0, 1)))(y, weights)
    np.testing.assert_array_equal(np.asarray(di_xla, np.float32), np.asarray(di_pal, np.float32))
    assert _rel(dw_xla, dw_pal) < 1e-5, _rel(dw_xla, dw_pal)

    def custom_calls(flag):
        fn = jax.jit(jax.value_and_grad(_loss(flag, ct), argnums=(0, 1)))
        return fn.lower(x, logits).compile().as_text().count("tpu_custom_call")

    calls_false = custom_calls(False)
    calls_auto = custom_calls(None)
    calls_true = custom_calls(True)
    assert calls_false < calls_auto < calls_true, (calls_false, calls_auto, calls_true)

    # Unsupported shape (H=192): auto falls back to exact default result.
    x_small, logits_small, _ = _inputs(hidden=192)
    out_auto = jax.jit(lambda a, b: _moe(a, b, None))(x_small, logits_small)
    out_default = jax.jit(lambda a, b: _moe(a, b, False))(x_small, logits_small)
    np.testing.assert_array_equal(np.asarray(out_auto, np.float32), np.asarray(out_default, np.float32))


@pytest.mark.parametrize("hidden", [1152, 1536, 2304, 3072])
def test_non_2048_hidden_sizes_run_pallas_kernels_with_fwd_bwd_parity(hidden):
    x, logits, ct = _inputs(hidden=hidden, seed=hidden)
    assert row_gather_dispatch_unsupported_reason(x[0], K) is None
    assert (
        row_gather_combine_unsupported_reason(
            jax.ShapeDtypeStruct((T * K, hidden), BF16),
            jax.ShapeDtypeStruct((T, K), F32),
            BF16,
        )
        is None
    )

    out_def = jax.jit(lambda a, b: _moe(a, b, False))(x, logits)
    out_ker = jax.jit(lambda a, b: _moe(a, b, True))(x, logits)
    assert _rel(out_ker, out_def) < 4e-3, _rel(out_ker, out_def)

    (gx_def, gl_def) = jax.jit(jax.grad(_loss(False, ct), argnums=(0, 1)))(x, logits)
    (gx_ker, gl_ker) = jax.jit(jax.grad(_loss(True, ct), argnums=(0, 1)))(x, logits)
    assert np.isfinite(np.asarray(gx_ker, np.float32)).all() and np.isfinite(np.asarray(gl_ker, np.float32)).all()
    assert _rel(gx_ker, gx_def) < 5e-3, _rel(gx_ker, gx_def)
    assert _rel(gl_ker, gl_def) < 5e-3, _rel(gl_ker, gl_def)

    def custom_calls(flag):
        fn = jax.jit(jax.value_and_grad(_loss(flag, ct), argnums=(0, 1)))
        return fn.lower(x, logits).compile().as_text().count("tpu_custom_call")

    # fwd: pack + gather, pack + gather-sum; bwd: pack + gather-sum, pack + scaled gather with row dot.
    assert custom_calls(True) - custom_calls(False) >= 8


# --------------------------------------------------------------------------------------------- fused MoE block
def _build(*, dims, flag: bool, defer: bool, chunk: int, hidden: int = H):
    from easydel.modules.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseBlock
    from easydel.modules.qwen3_moe.qwen3_moe_configuration import Qwen3MoeConfig

    num_heads = hidden // 128
    config = Qwen3MoeConfig(
        hidden_size=hidden,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        head_dim=128,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        moe_method="fused_moe",
        moe_force_xla_gmm=True,
        sharding_axis_dims=dims,
        sharding_axis_names=AXIS_NAMES,
        scan_layers=False,
    )
    config.add_basic_configurations(
        fsdp_is_ep_bound=False,
        sp_is_ep_bound=False,
        moe_chunk_size=chunk,
        moe_defer_tp_reduce=defer,
        moe_row_gather_kernel=flag,
    )
    return Qwen3MoeSparseBlock(config=config, dtype=BF16, param_dtype=F32, rngs=spx.Rngs(7))


def _block_out_and_grad(block, x):
    def loss(xin):
        out, _ = block(xin)
        return jnp.sum(out.astype(F32) ** 2), out

    with block.config.mesh:
        (_, out), grad = jax.jit(jax.value_and_grad(loss, has_aux=True))(x)
        calls = jax.jit(jax.grad(lambda xin: loss(xin)[0])).lower(x).compile().as_text().count("tpu_custom_call")
    return out, grad, calls


@pytest.mark.parametrize(
    "dims,defer,shape,hidden",
    [
        ((1, 1, 4, 1, 1, 1), False, (8, 512, H), H),
        ((1, 1, 2, 1, 2, 1), True, (8, 256, H), H),
        ((1, 1, 4, 1, 1, 1), False, (8, 512, 2304), 2304),
        ((1, 1, 2, 1, 2, 1), True, (8, 256, 2304), 2304),
    ],
    ids=["fsdp4", "fsdp2_tp2_defer", "fsdp4_h2304", "fsdp2_tp2_defer_h2304"],
)
def test_fused_block_matches_flag_off(dims, defer, shape, hidden):
    if jax.device_count() < 4:
        pytest.skip("needs 4 devices")
    x = jax.random.normal(jax.random.PRNGKey(0), shape, F32).astype(BF16)
    out_off, grad_off, calls_off = _block_out_and_grad(
        _build(dims=dims, flag=False, defer=defer, chunk=1024, hidden=hidden), x
    )
    out_on, grad_on, calls_on = _block_out_and_grad(
        _build(dims=dims, flag=True, defer=defer, chunk=1024, hidden=hidden), x
    )
    assert calls_on > calls_off, (calls_on, calls_off)
    assert np.isfinite(np.asarray(out_on, np.float32)).all() and np.isfinite(np.asarray(grad_on, np.float32)).all()
    assert _rel(out_on, out_off) < 1e-2, _rel(out_on, out_off)
    assert _rel(grad_on, grad_off) < 2e-2, _rel(grad_on, grad_off)


@pytest.mark.parametrize("valid_n", [0, 1, 1024, 1537, 4096])
def test_sort_activations_valid_prefix_fwd_bwd_and_nan_isolation(valid_n):
    rng = np.random.default_rng(700 + valid_n)
    rows, hidden = 4096, 2304
    x = jnp.asarray(rng.standard_normal((rows, hidden)), F32).astype(BF16)
    ct = jnp.asarray(rng.standard_normal((rows, hidden)), F32).astype(BF16)
    if valid_n < rows:
        x = x.at[valid_n:].set(jnp.nan)
        ct = ct.at[valid_n:].set(jnp.nan)
    perm_head = rng.permutation(valid_n).astype(np.int32) if valid_n > 0 else np.empty((0,), dtype=np.int32)
    idx = jnp.asarray(np.concatenate([perm_head, np.arange(valid_n, rows, dtype=np.int32)]), jnp.int32)
    vr = jnp.asarray(valid_n, jnp.int32)
    assert row_gather_valid_prefix_unsupported_reason(x) is None

    def fwd_and_vjp(a, c):
        y, vjp_fn = jax.vjp(lambda t: sort_activations_valid_prefix(t, idx, vr), a)
        (dx,) = vjp_fn(c)
        return y, dx

    y, dx = jax.jit(fwd_and_vjp)(x, ct)
    if valid_n > 0:
        inv_head = np.argsort(perm_head)
        y_got = np.asarray(y[:valid_n])
        dx_got = np.asarray(dx[:valid_n])
        assert np.isfinite(y_got.astype(np.float32)).all()
        assert np.isfinite(dx_got.astype(np.float32)).all()
        np.testing.assert_array_equal(y_got, np.asarray(x[:valid_n])[perm_head])
        np.testing.assert_array_equal(dx_got, np.asarray(ct[:valid_n])[inv_head])


def test_ep_carries_batch_valid_prefix_kernel_matches_flag_off():
    if jax.device_count() < 4:
        pytest.skip("needs 4 devices")
    from easydel.modules.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseBlock
    from easydel.modules.qwen3_moe.qwen3_moe_configuration import Qwen3MoeConfig

    hidden = 2304
    dims = (1, 1, 1, 4, 1, 1)

    def _build_ep(flag: bool):
        config = Qwen3MoeConfig(
            hidden_size=hidden,
            intermediate_size=128,
            moe_intermediate_size=1152,
            num_hidden_layers=1,
            num_attention_heads=18,
            num_key_value_heads=18,
            head_dim=128,
            num_experts=16,
            num_experts_per_tok=4,
            norm_topk_prob=True,
            moe_method="fused_moe",
            moe_force_xla_gmm=True,
            sharding_axis_dims=dims,
            sharding_axis_names=AXIS_NAMES,
            scan_layers=False,
        )
        config.add_basic_configurations(
            fsdp_is_ep_bound=False,
            sp_is_ep_bound=False,
            moe_ep_carries_batch=True,
            moe_row_gather_kernel=flag,
        )
        return Qwen3MoeSparseBlock(config=config, dtype=BF16, param_dtype=F32, rngs=spx.Rngs(11))

    # B=4, S=512 -> local_tokens=512, k=4, ep=4 -> recv_rows=8192 (multiple of 1024)
    x = jax.random.normal(jax.random.PRNGKey(3), (4, 512, hidden), F32).astype(BF16)
    blk_off = _build_ep(False)
    blk_on = _build_ep(True)

    def _run(blk):
        graphdef, params = spx.export(blk)

        def loss(p, xin):
            m = spx.bind(graphdef, p)
            out, _ = m(xin)
            return jnp.sum(out.astype(F32) ** 2), out

        with blk.config.mesh:
            (_, out), (dp, dx) = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))(params, x)
            calls = (
                jax.jit(jax.grad(lambda p, xin: loss(p, xin)[0], argnums=(0, 1)))
                .lower(params, x)
                .compile()
                .as_text()
                .count("tpu_custom_call")
            )
        return out, dx, dp, calls

    out_off, dx_off, dp_off, calls_off = _run(blk_off)
    out_on, dx_on, dp_on, calls_on = _run(blk_on)
    assert calls_on > calls_off, (calls_on, calls_off)
    assert np.isfinite(np.asarray(out_on, np.float32)).all()
    assert np.isfinite(np.asarray(dx_on, np.float32)).all()
    assert _rel(out_on, out_off) < 1e-2, _rel(out_on, out_off)
    assert _rel(dx_on, dx_off) < 2e-2, _rel(dx_on, dx_off)
    for leaf_on, leaf_off in zip(jax.tree.leaves(dp_on), jax.tree.leaves(dp_off), strict=True):
        assert np.isfinite(np.asarray(leaf_on, np.float32)).all()
        assert _rel(leaf_on, leaf_off) < 2e-2, _rel(leaf_on, leaf_off)
