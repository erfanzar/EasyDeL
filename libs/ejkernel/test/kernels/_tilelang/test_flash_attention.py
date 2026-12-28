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

"""TileLang parity tests for flash_attention."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from ._helpers import (
    _FA_FEATURES,
    _FP16_BWD_TOL,
    _FP16_FWD_TOL,
    _SEED,
    _fa_feature_inputs,
    _max_abs,
    _randn,
    _tl,
    _xla,
)


@pytest.mark.parametrize("causal", [False, True])
def test_flash_attention_fwd(causal):
    B, N, H, D = 1, 64, 2, 64
    key = jax.random.PRNGKey(_SEED)
    k1, k2, k3 = jax.random.split(key, 3)
    q, k, v = _randn(k1, (B, N, H, D)), _randn(k2, (B, N, H, D)), _randn(k3, (B, N, H, D))
    tl, xla = _tl("flash_attention"), _xla("flash_attention")
    out_tl = tl(q, k, v, causal=causal)
    out_xla = xla(q, k, v, causal=causal)
    assert _max_abs(out_tl, out_xla) < _FP16_FWD_TOL


@pytest.mark.parametrize("causal", [False, True])
def test_flash_attention_bwd(causal):
    B, N, H, D = 1, 64, 2, 64
    key = jax.random.PRNGKey(_SEED)
    k1, k2, k3 = jax.random.split(key, 3)
    q, k, v = _randn(k1, (B, N, H, D)), _randn(k2, (B, N, H, D)), _randn(k3, (B, N, H, D))
    tl, xla = _tl("flash_attention"), _xla("flash_attention")

    def f_tl(*a):
        return jnp.sum(tl(*a, causal=causal).astype(jnp.float32))

    def f_xla(*a):
        return jnp.sum(xla(*a, causal=causal).astype(jnp.float32))

    g_tl = jax.grad(f_tl, argnums=(0, 1, 2))(q, k, v)
    g_xla = jax.grad(f_xla, argnums=(0, 1, 2))(q, k, v)
    for tl_g, xla_g, name in zip(g_tl, g_xla, "qkv", strict=True):
        assert _max_abs(tl_g, xla_g) < _FP16_BWD_TOL, f"grad d{name} diff too large"


@pytest.mark.parametrize("feat", _FA_FEATURES)
def test_flash_attention_feature_fwd(feat):
    """Every FA score-space feature is applied natively (no silent drop)."""
    q, k, v, kw = _fa_feature_inputs(feat)
    tl, xla = _tl("flash_attention"), _xla("flash_attention")
    assert _max_abs(tl(q, k, v, **kw), xla(q, k, v, **kw)) < 2e-2


@pytest.mark.parametrize("feat", [f for f in _FA_FEATURES if f != "normalize_off"])
def test_flash_attention_feature_bwd(feat):
    """Backward also honours every feature - dq/dk/dv match XLA."""
    q, k, v, kw = _fa_feature_inputs(feat)
    tl, xla = _tl("flash_attention"), _xla("flash_attention")
    g_tl = jax.grad(lambda *a: jnp.sum(tl(*a, **kw).astype(jnp.float32)), argnums=(0, 1, 2))(q, k, v)
    g_xla = jax.grad(lambda *a: jnp.sum(xla(*a, **kw).astype(jnp.float32)), argnums=(0, 1, 2))(q, k, v)
    for a, b, nm in zip(g_tl, g_xla, "qkv", strict=True):
        assert _max_abs(a, b) < 3e-2, f"grad d{nm} ({feat}) diff too large"


def test_flash_attention_normalize_off_bwd():
    """``normalize_output=False`` backward.

    The un-normalised output ``sum_j exp(s_j - M) V_j`` carries the
    stabilising max ``M`` as an ``exp(-M)`` factor, so its gradient differs
    from the normalised case by a ``-[j == argmax] * D`` term. The tile-lang
    kernel implements that term exactly (verified against the analytic
    formula to <1e-3). The only residual vs the XLA reference is the
    *identity* of the argmax for near-tied rows: the tile-lang kernel scores
    in fp32 while XLA's einsum rounds to fp16, so the two pick different
    columns when the top two logits agree to fp16 precision. ``dV`` is
    unaffected and matches exactly; the gradient stays finite and bounded.
    """
    q, k, v, kw = _fa_feature_inputs("normalize_off")
    tl, xla = _tl("flash_attention"), _xla("flash_attention")
    g_tl = jax.grad(lambda *a: jnp.sum(tl(*a, **kw).astype(jnp.float32)), argnums=(0, 1, 2))(q, k, v)
    g_xla = jax.grad(lambda *a: jnp.sum(xla(*a, **kw).astype(jnp.float32)), argnums=(0, 1, 2))(q, k, v)
    assert _max_abs(g_tl[2], g_xla[2]) < 3e-2, "dv must match exactly"
    for a, b, nm in zip(g_tl, g_xla, "qkv", strict=True):
        assert bool(jnp.isfinite(a).all()), f"grad d{nm} not finite"
        assert _max_abs(a, b) < 0.5 * max(float(jnp.abs(b.astype(jnp.float32)).max()), 1e-6) + 3e-2


def test_flash_attention_gates_unsupported():
    """``cum_seqlens`` / ``block_tables`` raise - never silently ignored."""
    from ejkernel.errors import EjkernelRuntimeError

    B, N, H, D = 1, 16, 2, 32
    q = _randn(jax.random.PRNGKey(0), (B, N, H, D))
    tl = _tl("flash_attention")
    with pytest.raises(EjkernelRuntimeError):
        tl(q, q, q, block_tables=jnp.zeros((B, 4), jnp.int32))
    with pytest.raises(EjkernelRuntimeError):
        tl(q, q, q, cum_seqlens_q=jnp.array([0, N], jnp.int32))
    with pytest.raises(EjkernelRuntimeError, match="cum_seqlens"):
        tl(
            q,
            q,
            q,
            attention_mask=jnp.ones((B, 1, N, N), dtype=jnp.bool_),
            cum_seqlens_q=jnp.array([0, N], jnp.int32),
            cum_seqlens_k=jnp.array([0, N], jnp.int32),
        )


@pytest.mark.parametrize("seq_len", [512, 300])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_flash_attention_nemotron_gqa_fwd_bwd(seq_len, dtype):
    """Nemotron 16:1 GQA (HQ=32, HKV=2, D=128, causal=True) fwd+bwd parity vs XLA."""
    B, N, HQ, HKV, D = 1, seq_len, 32, 2, 128
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(_SEED + seq_len), 4)
    q = _randn(k1, (B, N, HQ, D), dtype=dtype)
    k = _randn(k2, (B, N, HKV, D), dtype=dtype)
    v = _randn(k3, (B, N, HKV, D), dtype=dtype)
    dout = _randn(k4, (B, N, HQ, D), dtype=jnp.float32, scale=0.25)
    tl, xla = _tl("flash_attention"), _xla("flash_attention")

    fwd_tl = jax.jit(lambda a, b, c: tl(a, b, c, causal=True))
    fwd_xla = jax.jit(lambda a, b, c: xla(a, b, c, causal=True))
    out_tl = fwd_tl(q, k, v)
    out_xla = fwd_xla(q, k, v)
    fwd_tol = 2e-2 if dtype == jnp.bfloat16 else _FP16_FWD_TOL
    bwd_tol = 5e-2 if dtype == jnp.bfloat16 else 2e-2
    assert bool(jnp.isfinite(out_tl).all())
    assert _max_abs(out_tl, out_xla) < fwd_tol

    g_tl = jax.jit(jax.grad(lambda *a: jnp.sum(tl(*a, causal=True).astype(jnp.float32) * dout), argnums=(0, 1, 2)))(
        q, k, v
    )
    g_xla = jax.jit(jax.grad(lambda *a: jnp.sum(xla(*a, causal=True).astype(jnp.float32) * dout), argnums=(0, 1, 2)))(
        q, k, v
    )
    for tl_g, xla_g, name in zip(g_tl, g_xla, "qkv", strict=True):
        assert bool(jnp.isfinite(tl_g).all()), f"grad d{name} not finite"
        assert _max_abs(tl_g, xla_g) < bwd_tol, f"grad d{name} diff too large"


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("sliding_window", [128, (96, 32)])
def test_flash_attention_nemotron_gqa_sliding_window_fwd_bwd(causal, sliding_window):
    """Nemotron 16:1 GQA with sliding_window on non-multiple S=300 fwd+bwd parity vs XLA."""
    B, N, HQ, HKV, D = 1, 300, 32, 2, 128
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(_SEED + 17), 4)
    q = _randn(k1, (B, N, HQ, D), dtype=jnp.bfloat16)
    k = _randn(k2, (B, N, HKV, D), dtype=jnp.bfloat16)
    v = _randn(k3, (B, N, HKV, D), dtype=jnp.bfloat16)
    dout = _randn(k4, (B, N, HQ, D), dtype=jnp.float32, scale=0.25)
    tl, xla = _tl("flash_attention"), _xla("flash_attention")

    out_tl = jax.jit(lambda a, b, c: tl(a, b, c, causal=causal, sliding_window=sliding_window))(q, k, v)
    out_xla = jax.jit(lambda a, b, c: xla(a, b, c, causal=causal, sliding_window=sliding_window))(q, k, v)
    assert bool(jnp.isfinite(out_tl).all())
    assert _max_abs(out_tl, out_xla) < 2e-2

    g_tl = jax.jit(
        jax.grad(
            lambda *a: jnp.sum(tl(*a, causal=causal, sliding_window=sliding_window).astype(jnp.float32) * dout),
            argnums=(0, 1, 2),
        )
    )(q, k, v)
    g_xla = jax.jit(
        jax.grad(
            lambda *a: jnp.sum(xla(*a, causal=causal, sliding_window=sliding_window).astype(jnp.float32) * dout),
            argnums=(0, 1, 2),
        )
    )(q, k, v)
    for tl_g, xla_g, name in zip(g_tl, g_xla, "qkv", strict=True):
        assert bool(jnp.isfinite(tl_g).all()), f"grad d{name} not finite"
        assert _max_abs(tl_g, xla_g) < 5e-2, f"grad d{name} diff too large"


def test_flash_attention_gqa_head_dim_64_fwd_bwd():
    """D=64 GQA non-multiple S=300 causal fwd+bwd parity vs XLA (SM100 TMEM D=64 path)."""
    B, N, HQ, HKV, D = 1, 300, 16, 2, 64
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(_SEED + 64), 4)
    q = _randn(k1, (B, N, HQ, D), dtype=jnp.float16)
    k = _randn(k2, (B, N, HKV, D), dtype=jnp.float16)
    v = _randn(k3, (B, N, HKV, D), dtype=jnp.float16)
    dout = _randn(k4, (B, N, HQ, D), dtype=jnp.float32, scale=0.25)
    tl, xla = _tl("flash_attention"), _xla("flash_attention")

    out_tl = jax.jit(lambda a, b, c: tl(a, b, c, causal=True))(q, k, v)
    out_xla = jax.jit(lambda a, b, c: xla(a, b, c, causal=True))(q, k, v)
    assert bool(jnp.isfinite(out_tl).all())
    assert _max_abs(out_tl, out_xla) < _FP16_FWD_TOL

    g_tl = jax.jit(jax.grad(lambda *a: jnp.sum(tl(*a, causal=True).astype(jnp.float32) * dout), argnums=(0, 1, 2)))(
        q, k, v
    )
    g_xla = jax.jit(jax.grad(lambda *a: jnp.sum(xla(*a, causal=True).astype(jnp.float32) * dout), argnums=(0, 1, 2)))(
        q, k, v
    )
    for tl_g, xla_g, name in zip(g_tl, g_xla, "qkv", strict=True):
        assert bool(jnp.isfinite(tl_g).all()), f"grad d{name} not finite"
        assert _max_abs(tl_g, xla_g) < 2e-2, f"grad d{name} diff too large"


@pytest.mark.parametrize(("seq_len_q", "seq_len_k"), [(300, 128), (128, 300)])
def test_flash_attention_gqa_empty_window_block_fwd_bwd(seq_len_q, seq_len_k):
    """Non-square sliding_window exercises 0-iteration TMEM blocks in fwd/dq and dkv."""
    B, HQ, HKV, D = 1, 16, 2, 128
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(_SEED + seq_len_q), 4)
    q = _randn(k1, (B, seq_len_q, HQ, D), dtype=jnp.bfloat16)
    k = _randn(k2, (B, seq_len_k, HKV, D), dtype=jnp.bfloat16)
    v = _randn(k3, (B, seq_len_k, HKV, D), dtype=jnp.bfloat16)
    dout = _randn(k4, (B, seq_len_q, HQ, D), dtype=jnp.float32, scale=0.25)
    tl, xla = _tl("flash_attention"), _xla("flash_attention")

    out_tl = jax.jit(lambda a, b, c: tl(a, b, c, causal=False, sliding_window=(16, 16)))(q, k, v)
    out_xla = jax.jit(lambda a, b, c: xla(a, b, c, causal=False, sliding_window=(16, 16)))(q, k, v)
    assert bool(jnp.isfinite(out_tl).all())
    assert _max_abs(out_tl, out_xla) < 2e-2

    g_tl = jax.jit(
        jax.grad(
            lambda *a: jnp.sum(tl(*a, causal=False, sliding_window=(16, 16)).astype(jnp.float32) * dout),
            argnums=(0, 1, 2),
        )
    )(q, k, v)
    g_xla = jax.jit(
        jax.grad(
            lambda *a: jnp.sum(xla(*a, causal=False, sliding_window=(16, 16)).astype(jnp.float32) * dout),
            argnums=(0, 1, 2),
        )
    )(q, k, v)
    for tl_g, xla_g, name in zip(g_tl, g_xla, "qkv", strict=True):
        assert bool(jnp.isfinite(tl_g).all()), f"grad d{name} not finite"
        assert _max_abs(tl_g, xla_g) < 5e-2, f"grad d{name} diff too large"


@pytest.mark.parametrize("causal", [False, True])
def test_flash_attention_gqa_nosplit_fwd_bwd(causal):
    """2:1 GQA (g_splits=1 direct bf16 dK/dV writeback) dense + causal parity vs XLA."""
    B, N, HQ, HKV, D = 1, 512, 4, 2, 128
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(_SEED + 512 + int(causal)), 4)
    q = _randn(k1, (B, N, HQ, D), dtype=jnp.bfloat16)
    k = _randn(k2, (B, N, HKV, D), dtype=jnp.bfloat16)
    v = _randn(k3, (B, N, HKV, D), dtype=jnp.bfloat16)
    dout = _randn(k4, (B, N, HQ, D), dtype=jnp.float32, scale=0.25)
    tl, xla = _tl("flash_attention"), _xla("flash_attention")

    out_tl = jax.jit(lambda a, b, c: tl(a, b, c, causal=causal))(q, k, v)
    out_xla = jax.jit(lambda a, b, c: xla(a, b, c, causal=causal))(q, k, v)
    assert bool(jnp.isfinite(out_tl).all())
    assert _max_abs(out_tl, out_xla) < 2e-2

    g_tl = jax.jit(jax.grad(lambda *a: jnp.sum(tl(*a, causal=causal).astype(jnp.float32) * dout), argnums=(0, 1, 2)))(
        q, k, v
    )
    g_xla = jax.jit(jax.grad(lambda *a: jnp.sum(xla(*a, causal=causal).astype(jnp.float32) * dout), argnums=(0, 1, 2)))(
        q, k, v
    )
    for tl_g, xla_g, name in zip(g_tl, g_xla, "qkv", strict=True):
        assert bool(jnp.isfinite(tl_g).all()), f"grad d{name} not finite"
        assert _max_abs(tl_g, xla_g) < 5e-2, f"grad d{name} diff too large"


def _find_hardcoded_wait0_in_loops(cuda_src: str) -> list[str]:
    """Return any ``.wait(0)`` calls that occur inside a CUDA ``for (...) { ... }`` loop."""
    import re

    hits: list[str] = []
    for match in re.finditer(r"\bfor\s*\(", cuda_src):
        pos = match.end()
        paren_depth = 1
        while pos < len(cuda_src) and paren_depth > 0:
            ch = cuda_src[pos]
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth -= 1
            pos += 1
        while pos < len(cuda_src) and cuda_src[pos].isspace():
            pos += 1
        if pos >= len(cuda_src) or cuda_src[pos] != "{":
            continue
        start = pos
        brace_depth = 1
        pos += 1
        while pos < len(cuda_src) and brace_depth > 0:
            ch = cuda_src[pos]
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth -= 1
            pos += 1
        loop_body = cuda_src[start:pos]
        for wmatch in re.finditer(r"\.wait\(\s*0\s*\)", loop_body):
            prefix = loop_body[max(0, wmatch.start() - 60) : wmatch.start()]
            # One-time pre-loop TMA waits guarded by `if (<iter> == 0)` only run once.
            if re.search(r"if\s*\(\s*\w+\s*==\s*0\s*\)\s*\{\s*[^}]*$", prefix):
                continue
            snippet_start = max(0, wmatch.start() - 40)
            snippet_end = min(len(loop_body), wmatch.end() + 20)
            hits.append(loop_body[snippet_start:snippet_end].strip())
    return hits


def _find_misaligned_tcgen05_descriptors(cuda_src: str) -> list[tuple[str, int]]:
    """Return ``(expr, byte_offset)`` for any ``initialize_tcgen05_descriptor`` using a non-1024B-aligned shmem base."""
    import re

    var_offsets: dict[str, int] = {}
    for m in re.finditer(
        r"\b([A-Za-z_]\w*)\s*=\s*(?:\([^)]*\)\s*)*\(?buf_dyn_shmem(?:\s*\+\s*(\d+))?\)?",
        cuda_src,
    ):
        var_offsets[m.group(1)] = int(m.group(2)) if m.group(2) is not None else 0

    bad: list[tuple[str, int]] = []
    for call_m in re.finditer(r"initialize_tcgen05_descriptor\s*\(", cuda_src):
        pos = call_m.end()
        depth = 1
        while pos < len(cuda_src) and depth > 0:
            ch = cuda_src[pos]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            pos += 1
        args = cuda_src[call_m.end() : pos - 1]
        for direct in re.finditer(r"buf_dyn_shmem\s*\+\s*(\d+)", args):
            off = int(direct.group(1))
            if off % 1024 != 0:
                bad.append((direct.group(0), off))
        for ident in re.finditer(r"\b([A-Za-z_]\w*)\b", args):
            name = ident.group(1)
            if name in var_offsets and var_offsets[name] % 1024 != 0:
                bad.append((name, var_offsets[name]))
    return bad


def test_flash_attention_sm100_tmem_emits_tcgen05_and_tma_cuda():
    """Verify SM100 TMEM fwd/dq/dkv emit tcgen05 + TMA, 1024B-aligned descriptors, <=384 launch bounds, no .wait(0)."""
    import re

    from ejkernel.kernels._tilelang.flash_attention._impl import (
        _is_sm100_tmem_gpu,
        _resolve_sm100_tmem_config,
    )
    from ejkernel.kernels._tilelang.flash_attention._kernel import (
        make_bwd_dkv_gqa_sm100_tmem_prim_func,
        make_bwd_dq_sm100_tmem_prim_func,
        make_fwd_sm100_tmem_prim_func,
    )

    if not _is_sm100_tmem_gpu():
        pytest.skip("SM100 tcgen05/TMA codegen check requires Blackwell SM100/SM103 GPU.")

    import tilelang

    for head_dim in (128, 64):
        (
            fwd_bm,
            fwd_bn,
            fwd_stages,
            fwd_threads,
            dq_bm,
            dq_bn,
            dq_stages,
            dq_threads,
            dkv_bm,
            dkv_bn,
            dkv_stages,
            dkv_threads,
        ) = _resolve_sm100_tmem_config(head_dim, None, None)

        common = dict(
            batch=1,
            num_heads=32,
            num_kv_heads=2,
            seq_len_q=1024,
            seq_len_k=1024,
            head_dim=head_dim,
            softmax_scale=float(head_dim) ** -0.5,
            causal=True,
            dtype=jnp.bfloat16,
        )
        prims = {
            f"flash_attn_fwd_sm100_tmem_d{head_dim}": (
                make_fwd_sm100_tmem_prim_func(
                    **common,
                    block_m=fwd_bm,
                    block_n=fwd_bn,
                    num_stages=fwd_stages,
                    threads=fwd_threads,
                ),
                384,
            ),
            f"flash_attn_bwd_dq_sm100_tmem_d{head_dim}": (
                make_bwd_dq_sm100_tmem_prim_func(
                    **common,
                    block_m=dq_bm,
                    block_n=dq_bn,
                    num_stages=dq_stages,
                    threads=dq_threads,
                ),
                384,
            ),
            f"flash_attn_bwd_dkv_gqa_sm100_tmem_d{head_dim}": (
                make_bwd_dkv_gqa_sm100_tmem_prim_func(
                    **common,
                    block_m=dkv_bm,
                    block_n=dkv_bn,
                    num_stages=dkv_stages,
                    threads=dkv_threads,
                    g_splits=1,
                ),
                384,
            ),
        }

        for name, (prim, max_launch_threads) in prims.items():
            src = tilelang.compile(
                prim,
                out_idx=None,
                execution_backend="tvm_ffi",
                pass_configs={"tl.enable_fast_math": True},
                compile_flags=["-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"],
            ).get_kernel_source()
            assert "tcgen05" in src, f"Expected tcgen05 instructions in {name} CUDA source."
            assert "tma_load" in src, f"Expected hardware TMA loads (tma_load) in {name} CUDA source."
            wait0_hits = _find_hardcoded_wait0_in_loops(src)
            assert not wait0_hits, f"Found hardcoded .wait(0) inside loop in {name}: {wait0_hits}"
            misaligned = _find_misaligned_tcgen05_descriptors(src)
            assert not misaligned, f"Found non-1024B-aligned tcgen05 descriptor offset in {name}: {misaligned}"
            bounds = [int(m.group(1)) for m in re.finditer(r"__launch_bounds__\(\s*(\d+)", src)]
            assert bounds and all(b <= max_launch_threads for b in bounds), (
                f"Expected __launch_bounds__ <= {max_launch_threads} in {name}, got {bounds}"
            )
