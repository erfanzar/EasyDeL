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

"""Blackwell SM100/SM103 TMEM extended head-dim & fused 5-GEMM backward tests + benchmark.

Covers:
1. Qwen3.5-MoE ``head_dim = 256`` (``Hq = 16, Hkv = 2``, causal bf16) in
   ``flash_attention`` SM100 TMEM (forward + backward parity vs XLA).
2. Kimi-K3 / DeepSeek-V3 MLA ``head_dim_qk = 192, head_dim_v = 128``
   (``Hq = 32, Hkv = 32``, causal bf16) and ``(256, 256)`` in
   ``blocksparse_attention`` SM100 TMEM (forward + backward parity vs XLA).
3. Nemotron 3.5 ``head_dim = 128`` Fused 5-GEMM GQA ``dQ+dKV`` SM100 TMEM
   backward (``flash_attention_sm100_fused_bwd_tilelang``) parity vs XLA
   across GQA/MHA, split-G / no-split, unaligned, and sliding-window shapes,
   plus a 3-way ``S=131072`` B300 benchmark vs 2-kernel 7-GEMM and
   ``block_causal_cudnn_64k``.
4. SM100 CUDA codegen verification (``tcgen05``, TMA, 1024B descriptor
   alignment, launch bounds, zero hardcoded ``.wait(0)`` in loops).
5. ``checkpoint_name`` tagging of ``attn_fwd_out`` and ``attn_fwd_lse`` in
   both ``flash_attention`` (2-kernel & fused 5-GEMM) and
   ``blocksparse_attention`` custom VJP forwards.
"""

from __future__ import annotations

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

try:
    from ._helpers import _SEED, _max_abs, _randn, _tl, _xla
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _helpers import _SEED, _max_abs, _randn, _tl, _xla


def _find_hardcoded_wait0_in_loops(cuda_src: str) -> list[str]:
    """Return any ``.wait(0)`` calls that occur inside a CUDA ``for (...) { ... }`` loop."""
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
            if re.search(r"if\s*\(\s*\w+\s*==\s*0\s*\)\s*\{\s*[^}]*$", prefix):
                continue
            snippet_start = max(0, wmatch.start() - 40)
            snippet_end = min(len(loop_body), wmatch.end() + 20)
            hits.append(loop_body[snippet_start:snippet_end].strip())
    return hits


def _find_misaligned_tcgen05_descriptors(cuda_src: str) -> list[tuple[str, int]]:
    """Return ``(expr, byte_offset)`` for any ``initialize_tcgen05_descriptor`` with non-1024B shmem offset."""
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


def test_flash_attention_qwen35_d256_causal_bf16_fwd_bwd():
    """Qwen3.5-MoE shape (1, 2048, 16, 256) with Hkv=2 causal bf16 fwd+bwd parity vs XLA."""
    B, N, HQ, HKV, D = 1, 2048, 16, 2, 256
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(_SEED + 256), 4)
    q = _randn(k1, (B, N, HQ, D), dtype=jnp.bfloat16, scale=0.25)
    k = _randn(k2, (B, N, HKV, D), dtype=jnp.bfloat16, scale=0.25)
    v = _randn(k3, (B, N, HKV, D), dtype=jnp.bfloat16, scale=0.25)
    dout = _randn(k4, (B, N, HQ, D), dtype=jnp.float32, scale=0.2)

    tl, xla = _tl("flash_attention"), _xla("flash_attention")

    def _loss(fn):
        def _inner(qa, ka, va):
            out = fn(qa, ka, va, causal=True)
            return jnp.sum(out.astype(jnp.float32) * dout), out

        return _inner

    (_, out_tl), grads_tl = jax.jit(jax.value_and_grad(_loss(tl), argnums=(0, 1, 2), has_aux=True))(q, k, v)
    (_, out_xla), grads_xla = jax.jit(jax.value_and_grad(_loss(xla), argnums=(0, 1, 2), has_aux=True))(q, k, v)

    assert out_tl.shape == (B, N, HQ, D)
    assert out_tl.dtype == jnp.bfloat16
    assert bool(jnp.isfinite(out_tl).all())
    assert _max_abs(out_tl, out_xla) < 3e-2, f"D=256 fwd diff {_max_abs(out_tl, out_xla)}"

    for name, gt, gx in zip(("dQ", "dK", "dV"), grads_tl, grads_xla, strict=True):
        assert gt.shape == gx.shape
        assert bool(jnp.isfinite(gt).all()), f"D=256 {name} non-finite"
        err = _max_abs(gt, gx)
        assert err < 6e-2, f"D=256 {name} diff {err}"


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("sliding_window", [None, (96, 32)])
def test_flash_attention_d256_unaligned_and_window_fwd_bwd(causal, sliding_window):
    """Non-tile-aligned S=300 D=256 GQA (16:2) dense/causal/window fwd+bwd parity vs XLA."""
    B, N, HQ, HKV, D = 1, 300, 16, 2, 256
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(_SEED + 300 + int(causal)), 4)
    q = _randn(k1, (B, N, HQ, D), dtype=jnp.bfloat16, scale=0.25)
    k = _randn(k2, (B, N, HKV, D), dtype=jnp.bfloat16, scale=0.25)
    v = _randn(k3, (B, N, HKV, D), dtype=jnp.bfloat16, scale=0.25)
    dout = _randn(k4, (B, N, HQ, D), dtype=jnp.float32, scale=0.2)

    tl, xla = _tl("flash_attention"), _xla("flash_attention")

    def _loss(fn):
        def _inner(qa, ka, va):
            out = fn(qa, ka, va, causal=causal, sliding_window=sliding_window)
            return jnp.sum(out.astype(jnp.float32) * dout), out

        return _inner

    (_, out_tl), grads_tl = jax.jit(jax.value_and_grad(_loss(tl), argnums=(0, 1, 2), has_aux=True))(q, k, v)
    (_, out_xla), grads_xla = jax.jit(jax.value_and_grad(_loss(xla), argnums=(0, 1, 2), has_aux=True))(q, k, v)

    assert bool(jnp.isfinite(out_tl).all())
    assert _max_abs(out_tl, out_xla) < 3e-2
    for name, gt, gx in zip(("dQ", "dK", "dV"), grads_tl, grads_xla, strict=True):
        assert bool(jnp.isfinite(gt).all()), f"D=256 unaligned {name} non-finite"
        assert _max_abs(gt, gx) < 6e-2, f"D=256 unaligned {name} diff {_max_abs(gt, gx)}"


def test_blocksparse_attention_kimi_mla_192_128_causal_bf16_fwd_bwd():
    """Kimi-K3 MLA shape (1, 32, 2048, 192/128) causal bf16 fwd+bwd parity vs XLA."""
    B, HQ, HKV, S, DQK, DV = 1, 32, 32, 2048, 192, 128
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(_SEED + 192), 4)
    q = _randn(k1, (B, HQ, S, DQK), dtype=jnp.bfloat16, scale=0.25)
    k = _randn(k2, (B, HKV, S, DQK), dtype=jnp.bfloat16, scale=0.25)
    v = _randn(k3, (B, HKV, S, DV), dtype=jnp.bfloat16, scale=0.25)
    dout = _randn(k4, (B, HQ, S, DV), dtype=jnp.float32, scale=0.2)

    tl, xla = _tl("blocksparse_attention"), _xla("blocksparse_attention")

    def _loss(fn):
        def _inner(qa, ka, va):
            out = fn(qa, ka, va, causal=True)
            return jnp.sum(out.astype(jnp.float32) * dout), out

        return _inner

    (_, out_tl), grads_tl = jax.jit(jax.value_and_grad(_loss(tl), argnums=(0, 1, 2), has_aux=True))(q, k, v)
    (_, out_xla), grads_xla = jax.jit(jax.value_and_grad(_loss(xla), argnums=(0, 1, 2), has_aux=True))(q, k, v)

    assert out_tl.shape == (B, HQ, S, DV)
    assert out_tl.dtype == jnp.bfloat16
    assert bool(jnp.isfinite(out_tl).all())
    assert _max_abs(out_tl, out_xla) < 3e-2, f"MLA 192/128 fwd diff {_max_abs(out_tl, out_xla)}"

    for name, gt, gx in zip(("dQ", "dK", "dV"), grads_tl, grads_xla, strict=True):
        assert gt.shape == gx.shape
        assert bool(jnp.isfinite(gt).all()), f"MLA 192/128 {name} non-finite"
        err = _max_abs(gt, gx)
        assert err < 6e-2, f"MLA 192/128 {name} diff {err}"


def test_blocksparse_attention_mla_192_128_packed_segments_unaligned_fwd_bwd():
    """Unaligned packed-segment GQA MLA (192/128) with softcap + sinks matches XLA."""
    B, HQ, HKV, S, DQK, DV = 1, 8, 2, 300, 192, 128
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(_SEED + 193), 5)
    q = _randn(k1, (B, HQ, S, DQK), dtype=jnp.bfloat16, scale=0.25)
    k = _randn(k2, (B, HKV, S, DQK), dtype=jnp.bfloat16, scale=0.25)
    v = _randn(k3, (B, HKV, S, DV), dtype=jnp.bfloat16, scale=0.25)
    sinks = (jax.random.normal(k4, (HQ,), dtype=jnp.float32) * 0.4 + 0.5).astype(jnp.float32)
    dout = _randn(k5, (B, HQ, S, DV), dtype=jnp.float32, scale=0.2)

    seg_np = np.full((B, S), -1, dtype=np.int32)
    seg_np[0, 0:140] = 0
    seg_np[0, 140:260] = 1
    seg = jnp.asarray(seg_np)

    tl, xla = _tl("blocksparse_attention"), _xla("blocksparse_attention")

    def _loss(fn):
        def _inner(qa, ka, va, aux):
            out = fn(
                qa,
                ka,
                va,
                q_segment_ids=seg,
                kv_segment_ids=seg,
                softmax_aux=aux,
                logits_soft_cap=20.0,
                causal=True,
            )
            return jnp.sum(out.astype(jnp.float32) * dout), out

        return _inner

    (_, out_tl), grads_tl = jax.jit(jax.value_and_grad(_loss(tl), argnums=(0, 1, 2, 3), has_aux=True))(q, k, v, sinks)
    (_, out_xla), grads_xla = jax.jit(jax.value_and_grad(_loss(xla), argnums=(0, 1, 2, 3), has_aux=True))(q, k, v, sinks)

    assert bool(jnp.isfinite(out_tl).all())
    assert _max_abs(out_tl, out_xla) < 3e-2
    assert float(jnp.max(jnp.abs(out_tl[0, :, 260:, :]))) == 0.0
    for name, gt, gx, tol in zip(
        ("dQ", "dK", "dV", "dSink"), grads_tl, grads_xla, (6e-2, 6e-2, 6e-2, 1e-1), strict=True
    ):
        assert bool(jnp.isfinite(gt).all()), f"MLA packed {name} non-finite"
        assert _max_abs(gt, gx) < tol, f"MLA packed {name} diff {_max_abs(gt, gx)}"


@pytest.mark.parametrize("seq_len", [512, 300])
def test_blocksparse_attention_d256_causal_bf16_fwd_bwd(seq_len):
    """D_qk=256, D_v=256 GQA (16:2) causal bf16 fwd+bwd parity vs XLA on blocksparse SM100 TMEM."""
    B, HQ, HKV, D = 1, 16, 2, 256
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(_SEED + 2560 + seq_len), 4)
    q = _randn(k1, (B, HQ, seq_len, D), dtype=jnp.bfloat16, scale=0.25)
    k = _randn(k2, (B, HKV, seq_len, D), dtype=jnp.bfloat16, scale=0.25)
    v = _randn(k3, (B, HKV, seq_len, D), dtype=jnp.bfloat16, scale=0.25)
    dout = _randn(k4, (B, HQ, seq_len, D), dtype=jnp.float32, scale=0.2)

    tl, xla = _tl("blocksparse_attention"), _xla("blocksparse_attention")

    def _loss(fn):
        def _inner(qa, ka, va):
            out = fn(qa, ka, va, causal=True)
            return jnp.sum(out.astype(jnp.float32) * dout), out

        return _inner

    (_, out_tl), grads_tl = jax.jit(jax.value_and_grad(_loss(tl), argnums=(0, 1, 2), has_aux=True))(q, k, v)
    (_, out_xla), grads_xla = jax.jit(jax.value_and_grad(_loss(xla), argnums=(0, 1, 2), has_aux=True))(q, k, v)

    assert bool(jnp.isfinite(out_tl).all())
    assert _max_abs(out_tl, out_xla) < 3e-2
    for name, gt, gx in zip(("dQ", "dK", "dV"), grads_tl, grads_xla, strict=True):
        assert bool(jnp.isfinite(gt).all()), f"blocksparse D=256 {name} non-finite"
        assert _max_abs(gt, gx) < 6e-2, f"blocksparse D=256 {name} diff {_max_abs(gt, gx)}"


def test_flash_attention_fused_5gemm_d128_nemotron_gqa_causal_bf16_fwd_bwd():
    """Nemotron 3.5 GQA 32:2 D=128 causal bf16 fused 5-GEMM dQ+dKV parity vs XLA & 2-kernel."""
    from ejkernel.kernels._tilelang.flash_attention._impl import (
        _is_sm100_tmem_gpu,
        flash_attention_sm100_fused_bwd_tilelang,
    )

    if not _is_sm100_tmem_gpu():
        pytest.skip("Fused 5-GEMM SM100 TMEM backward requires a Blackwell SM100/SM103 GPU.")

    B, N, HQ, HKV, D = 1, 2048, 32, 2, 128
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(_SEED + 5128), 4)
    q = _randn(k1, (B, N, HQ, D), dtype=jnp.bfloat16, scale=0.25)
    k = _randn(k2, (B, N, HKV, D), dtype=jnp.bfloat16, scale=0.25)
    v = _randn(k3, (B, N, HKV, D), dtype=jnp.bfloat16, scale=0.25)
    dout = _randn(k4, (B, N, HQ, D), dtype=jnp.float32, scale=0.2)

    xla = _xla("flash_attention")
    tl_2k = _tl("flash_attention")

    def _loss(fn):
        def _inner(qa, ka, va):
            out = fn(qa, ka, va, causal=True)
            return jnp.sum(out.astype(jnp.float32) * dout), out

        return _inner

    (_, out_fused), grads_fused = jax.jit(
        jax.value_and_grad(_loss(flash_attention_sm100_fused_bwd_tilelang), argnums=(0, 1, 2), has_aux=True)
    )(q, k, v)
    (_, out_2k), grads_2k = jax.jit(jax.value_and_grad(_loss(tl_2k), argnums=(0, 1, 2), has_aux=True))(q, k, v)
    (_, out_xla), grads_xla = jax.jit(jax.value_and_grad(_loss(xla), argnums=(0, 1, 2), has_aux=True))(q, k, v)

    assert out_fused.shape == (B, N, HQ, D)
    assert out_fused.dtype == jnp.bfloat16
    assert bool(jnp.isfinite(out_fused).all())
    assert _max_abs(out_fused, out_xla) < 3e-2
    assert _max_abs(out_fused, out_2k) == 0.0

    for name, gf, gx, g2 in zip(("dQ", "dK", "dV"), grads_fused, grads_xla, grads_2k, strict=True):
        assert gf.shape == gx.shape
        assert gf.dtype == q.dtype
        assert bool(jnp.isfinite(gf).all()), f"Fused 5-GEMM {name} non-finite"
        assert _max_abs(gf, gx) < 6e-2, f"Fused 5-GEMM {name} vs XLA diff {_max_abs(gf, gx)}"
        assert _max_abs(gf, g2) < 6e-2, f"Fused 5-GEMM {name} vs 2-kernel diff {_max_abs(gf, g2)}"


def test_flash_attention_fused_5gemm_d128_nosplit_gqa_causal_bf16_fwd_bwd():
    """Fused 5-GEMM dQ+dKV with B*HK*NB_K >= 512 exercises g_splits=1 zero-reduction path."""
    from ejkernel.kernels._tilelang.flash_attention._impl import (
        _is_sm100_tmem_gpu,
        flash_attention_sm100_fused_bwd_tilelang,
    )

    if not _is_sm100_tmem_gpu():
        pytest.skip("Fused 5-GEMM SM100 TMEM backward requires a Blackwell SM100/SM103 GPU.")

    # 8 * 4 * (2048 // 128) = 512 CTAs -> g_splits == 1
    B, N, HQ, HKV, D = 8, 2048, 16, 4, 128
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(_SEED + 5129), 4)
    q = _randn(k1, (B, N, HQ, D), dtype=jnp.bfloat16, scale=0.25)
    k = _randn(k2, (B, N, HKV, D), dtype=jnp.bfloat16, scale=0.25)
    v = _randn(k3, (B, N, HKV, D), dtype=jnp.bfloat16, scale=0.25)
    dout = _randn(k4, (B, N, HQ, D), dtype=jnp.float32, scale=0.2)

    xla = _xla("flash_attention")

    def _loss(fn):
        def _inner(qa, ka, va):
            out = fn(qa, ka, va, causal=True)
            return jnp.sum(out.astype(jnp.float32) * dout), out

        return _inner

    (_, out_fused), grads_fused = jax.jit(
        jax.value_and_grad(_loss(flash_attention_sm100_fused_bwd_tilelang), argnums=(0, 1, 2), has_aux=True)
    )(q, k, v)
    (_, out_xla), grads_xla = jax.jit(jax.value_and_grad(_loss(xla), argnums=(0, 1, 2), has_aux=True))(q, k, v)

    assert bool(jnp.isfinite(out_fused).all())
    assert _max_abs(out_fused, out_xla) < 3e-2
    for name, gf, gx in zip(("dQ", "dK", "dV"), grads_fused, grads_xla, strict=True):
        assert bool(jnp.isfinite(gf).all()), f"Fused 5-GEMM nosplit {name} non-finite"
        assert _max_abs(gf, gx) < 6e-2, f"Fused 5-GEMM nosplit {name} diff {_max_abs(gf, gx)}"


@pytest.mark.parametrize("num_kv_heads", [2, 8])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("sliding_window", [None, (96, 32)])
def test_flash_attention_fused_5gemm_d128_unaligned_window_mha_fwd_bwd(num_kv_heads, causal, sliding_window):
    """Unaligned S=300 D=128 fused 5-GEMM parity across GQA/MHA, dense/causal, and window."""
    from ejkernel.kernels._tilelang.flash_attention._impl import (
        _is_sm100_tmem_gpu,
        flash_attention_sm100_fused_bwd_tilelang,
    )

    if not _is_sm100_tmem_gpu():
        pytest.skip("Fused 5-GEMM SM100 TMEM backward requires a Blackwell SM100/SM103 GPU.")

    B, N, HQ, HKV, D = 1, 300, 8, num_kv_heads, 128
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(_SEED + 5300 + HKV * 10 + int(causal)), 4)
    q = _randn(k1, (B, N, HQ, D), dtype=jnp.bfloat16, scale=0.25)
    k = _randn(k2, (B, N, HKV, D), dtype=jnp.bfloat16, scale=0.25)
    v = _randn(k3, (B, N, HKV, D), dtype=jnp.bfloat16, scale=0.25)
    dout = _randn(k4, (B, N, HQ, D), dtype=jnp.float32, scale=0.2)

    xla = _xla("flash_attention")

    def _loss(fn):
        def _inner(qa, ka, va):
            out = fn(qa, ka, va, causal=causal, sliding_window=sliding_window)
            return jnp.sum(out.astype(jnp.float32) * dout), out

        return _inner

    (_, out_fused), grads_fused = jax.jit(
        jax.value_and_grad(_loss(flash_attention_sm100_fused_bwd_tilelang), argnums=(0, 1, 2), has_aux=True)
    )(q, k, v)
    (_, out_xla), grads_xla = jax.jit(jax.value_and_grad(_loss(xla), argnums=(0, 1, 2), has_aux=True))(q, k, v)

    assert bool(jnp.isfinite(out_fused).all())
    assert _max_abs(out_fused, out_xla) < 3e-2
    for name, gf, gx in zip(("dQ", "dK", "dV"), grads_fused, grads_xla, strict=True):
        assert bool(jnp.isfinite(gf).all()), f"Fused 5-GEMM unaligned {name} non-finite"
        assert _max_abs(gf, gx) < 6e-2, f"Fused 5-GEMM unaligned {name} diff {_max_abs(gf, gx)}"


def _jaxpr_checkpoint_names(jaxpr) -> set[str]:
    names: set[str] = set()
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "name":
            names.add(eqn.params["name"])
        for param in eqn.params.values():
            if hasattr(param, "jaxpr"):
                names.update(_jaxpr_checkpoint_names(param.jaxpr))
            elif isinstance(param, (tuple, list)):
                for item in param:
                    if hasattr(item, "jaxpr"):
                        names.update(_jaxpr_checkpoint_names(item.jaxpr))
    return names


def test_sm100_ext_checkpoint_names_emitted():
    """Verify flash_attention (2-kernel & fused 5-GEMM) and blocksparse_attention tag forward residuals."""
    from ejkernel.kernels._tilelang.flash_attention._impl import (
        _is_sm100_tmem_gpu,
        flash_attention_sm100_fused_bwd_tilelang,
    )

    fa = _tl("flash_attention")
    bs = _tl("blocksparse_attention")

    q_fa = jnp.zeros((1, 256, 16, 256), dtype=jnp.bfloat16)
    k_fa = jnp.zeros((1, 256, 2, 256), dtype=jnp.bfloat16)
    v_fa = jnp.zeros((1, 256, 2, 256), dtype=jnp.bfloat16)

    def _fa_loss(x, y, z):
        return jnp.sum(fa(x, y, z, causal=True).astype(jnp.float32))

    jaxpr_fa = jax.make_jaxpr(jax.value_and_grad(_fa_loss, argnums=(0, 1, 2)))(q_fa, k_fa, v_fa)
    fa_names = _jaxpr_checkpoint_names(jaxpr_fa.jaxpr)
    assert {"attn_fwd_out", "attn_fwd_lse"} <= fa_names, f"Missing flash_attention checkpoint tags: {fa_names}"

    if _is_sm100_tmem_gpu():
        q_f = jnp.zeros((1, 256, 32, 128), dtype=jnp.bfloat16)
        k_f = jnp.zeros((1, 256, 2, 128), dtype=jnp.bfloat16)
        v_f = jnp.zeros((1, 256, 2, 128), dtype=jnp.bfloat16)

        def _fused_loss(x, y, z):
            return jnp.sum(flash_attention_sm100_fused_bwd_tilelang(x, y, z, causal=True).astype(jnp.float32))

        jaxpr_f = jax.make_jaxpr(jax.value_and_grad(_fused_loss, argnums=(0, 1, 2)))(q_f, k_f, v_f)
        f_names = _jaxpr_checkpoint_names(jaxpr_f.jaxpr)
        assert {"attn_fwd_out", "attn_fwd_lse"} <= f_names, f"Missing fused_5gemm checkpoint tags: {f_names}"

    q_bs = jnp.zeros((1, 32, 256, 192), dtype=jnp.bfloat16)
    k_bs = jnp.zeros((1, 32, 256, 192), dtype=jnp.bfloat16)
    v_bs = jnp.zeros((1, 32, 256, 128), dtype=jnp.bfloat16)

    def _bs_loss(x, y, z):
        return jnp.sum(bs(x, y, z, causal=True).astype(jnp.float32))

    jaxpr_bs = jax.make_jaxpr(jax.value_and_grad(_bs_loss, argnums=(0, 1, 2)))(q_bs, k_bs, v_bs)
    bs_names = _jaxpr_checkpoint_names(jaxpr_bs.jaxpr)
    assert {"attn_fwd_out", "attn_fwd_lse"} <= bs_names, f"Missing blocksparse_attention checkpoint tags: {bs_names}"


def test_sm100_tmem_ext_emits_tcgen05_aligned_and_deadlock_free_cuda():
    """Verify SM100 TMEM D=256 and MLA 192/128 emit tcgen05, 1024B descriptors, safe bounds, and no .wait(0)."""
    from ejkernel.kernels._tilelang.blocksparse_attention._impl import (
        _resolve_sm100_tmem_config as bs_resolve_sm100,
    )
    from ejkernel.kernels._tilelang.blocksparse_attention._impl import is_sm100_gpu
    from ejkernel.kernels._tilelang.blocksparse_attention._kernel import (
        make_bs_bwd_dkv_gqa_sm100_tmem_prim_func,
        make_bs_bwd_dq_sm100_tmem_prim_func,
        make_bs_fwd_sm100_tmem_prim_func,
    )
    from ejkernel.kernels._tilelang.flash_attention._impl import (
        _resolve_sm100_tmem_config as fa_resolve_sm100,
    )
    from ejkernel.kernels._tilelang.flash_attention._kernel import (
        make_bwd_dkv_gqa_sm100_tmem_prim_func,
        make_bwd_dq_sm100_tmem_prim_func,
        make_bwd_fused_dqdkv_gqa_sm100_tmem_prim_func,
        make_fwd_sm100_tmem_prim_func,
    )

    if not is_sm100_gpu():
        pytest.skip("SM100 tcgen05/TMA codegen audit requires a Blackwell SM100/SM103 GPU.")

    import tilelang

    fa_cfg = fa_resolve_sm100(256, None, None)
    (
        fa_fbm,
        fa_fbn,
        fa_fstg,
        fa_fthr,
        fa_dqbm,
        fa_dqbn,
        fa_dqstg,
        fa_dqthr,
        fa_dkvbm,
        fa_dkvbn,
        fa_dkvstg,
        fa_dkvthr,
    ) = fa_cfg
    fa_common = dict(
        batch=1,
        num_heads=16,
        num_kv_heads=2,
        seq_len_q=2048,
        seq_len_k=2048,
        head_dim=256,
        softmax_scale=256.0**-0.5,
        causal=True,
        dtype=jnp.bfloat16,
    )

    specs: list[tuple[str, object, bool, int]] = [
        (
            "fa_fwd_d256",
            make_fwd_sm100_tmem_prim_func(
                **fa_common,
                block_m=fa_fbm,
                block_n=fa_fbn,
                num_stages=fa_fstg,
                threads=fa_fthr,
            ),
            True,
            384,
        ),
        (
            "fa_bwd_dq_d256",
            make_bwd_dq_sm100_tmem_prim_func(
                **fa_common,
                block_m=fa_dqbm,
                block_n=fa_dqbn,
                num_stages=fa_dqstg,
                threads=fa_dqthr,
            ),
            False,
            256,
        ),
        (
            "fa_bwd_dkv_d256",
            make_bwd_dkv_gqa_sm100_tmem_prim_func(
                **fa_common,
                block_m=fa_dkvbm,
                block_n=fa_dkvbn,
                num_stages=fa_dkvstg,
                threads=fa_dkvthr,
                g_splits=1,
            ),
            False,
            256,
        ),
        (
            "fa_bwd_fused_dqdkv_d128",
            make_bwd_fused_dqdkv_gqa_sm100_tmem_prim_func(
                batch=1,
                num_heads=32,
                num_kv_heads=2,
                seq_len_q=131072,
                seq_len_k=131072,
                head_dim=128,
                block_m=64,
                block_n=128,
                softmax_scale=128.0**-0.5,
                causal=True,
                dtype=jnp.bfloat16,
                num_stages=2,
                threads=256,
                g_splits=1,
            ),
            True,
            384,
        ),
    ]

    for (dqk, dv), expect_bwd_tma, bwd_max_thr in [
        ((192, 128), True, 384),
        ((256, 256), False, 256),
    ]:
        (
            bs_fbm,
            bs_fbn,
            bs_fstg,
            bs_fthr,
            bs_dqbm,
            bs_dqbn,
            bs_dqstg,
            bs_dqthr,
            bs_dkvbm,
            bs_dkvbn,
            bs_dkvstg,
            bs_dkvthr,
        ) = bs_resolve_sm100(dqk, dv, None, None, use_bounds=False)
        bs_common = dict(
            batch=1,
            num_heads=32,
            num_kv_heads=32 if dqk == 192 else 2,
            seq_len_q=2048,
            seq_len_k=2048,
            head_dim_qk=dqk,
            head_dim_v=dv,
            softmax_scale=float(dqk) ** -0.5,
            causal=True,
            dtype=jnp.bfloat16,
        )
        tag = f"{dqk}_{dv}"
        specs.extend(
            [
                (
                    f"bs_fwd_{tag}",
                    make_bs_fwd_sm100_tmem_prim_func(
                        **bs_common,
                        block_m=bs_fbm,
                        block_n=bs_fbn,
                        num_stages=bs_fstg,
                        threads=bs_fthr,
                    ),
                    True,
                    384,
                ),
                (
                    f"bs_bwd_dq_{tag}",
                    make_bs_bwd_dq_sm100_tmem_prim_func(
                        **bs_common,
                        block_m=bs_dqbm,
                        block_n=bs_dqbn,
                        num_stages=bs_dqstg,
                        threads=bs_dqthr,
                    ),
                    expect_bwd_tma,
                    bwd_max_thr,
                ),
                (
                    f"bs_bwd_dkv_{tag}",
                    make_bs_bwd_dkv_gqa_sm100_tmem_prim_func(
                        **bs_common,
                        block_m=bs_dkvbm,
                        block_n=bs_dkvbn,
                        num_stages=bs_dkvstg,
                        threads=bs_dkvthr,
                        g_splits=1,
                    ),
                    expect_bwd_tma,
                    bwd_max_thr,
                ),
            ]
        )

    hardcoded_mbar_wait0_re = re.compile(r"\bmbar_[A-Za-z][A-Za-z0-9_]*(?:\[[^\]]*\])?\.wait\(\s*0\s*\)")
    for name, prim, expect_tma, max_launch_threads in specs:
        src = tilelang.compile(
            prim,
            out_idx=None,
            execution_backend="tvm_ffi",
            pass_configs={"tl.enable_fast_math": True},
            compile_flags=["-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"],
        ).get_kernel_source()
        assert "tcgen05" in src, f"Expected tcgen05 instructions in {name} CUDA source."
        if name == "fa_bwd_fused_dqdkv_d128":
            assert "AtomicAdd" in src or "atomicAdd" in src, f"Expected coalesced AtomicAdd in {name} CUDA source."
        if expect_tma:
            assert "tma_load" in src, f"Expected hardware TMA loads (tma_load) in {name} CUDA source."
            wait0_hits = _find_hardcoded_wait0_in_loops(src)
            assert not wait0_hits, f"Found hardcoded .wait(0) inside loop in {name}: {wait0_hits}"
        else:
            bad_wait = hardcoded_mbar_wait0_re.search(src)
            assert bad_wait is None, f"Found hardcoded {bad_wait.group(0)} in {name}."
        misaligned = _find_misaligned_tcgen05_descriptors(src)
        assert not misaligned, f"Found non-1024B-aligned tcgen05 descriptor offset in {name}: {misaligned}"
        bounds = [int(m.group(1)) for m in re.finditer(r"__launch_bounds__\(\s*(\d+)", src)]
        assert bounds and all(b <= max_launch_threads for b in bounds), (
            f"Expected __launch_bounds__ <= {max_launch_threads} in {name}, got {bounds}"
        )


def _run_b300_benchmark():
    """Standalone GPU benchmark for Qwen3.5 D=256, Kimi-K3 MLA 192/128, and Nemotron 3.5 D=128."""
    import time

    fa = _tl("flash_attention")
    bs = _tl("blocksparse_attention")

    def _bench(label: str, fn, *args, flops: float, warmup: int = 3, iters: int = 10):
        jfn = jax.jit(fn)
        for _ in range(warmup):
            out = jfn(*args)
            jax.block_until_ready(out)
        t0 = time.perf_counter()
        for _ in range(iters):
            out = jfn(*args)
            jax.block_until_ready(out)
        dt = (time.perf_counter() - t0) / iters
        tflops = flops / dt / 1e12
        print(f"{label:48s}  {dt * 1e3:8.2f} ms  ({tflops:7.1f} TFLOPS)")

    def _bench_bwd(label: str, fn, q, k, v, do, *, flops: float, warmup: int = 3, iters: int = 10):
        _, vjp_fn = jax.jit(lambda a, b, c: jax.vjp(fn, a, b, c))(q, k, v)
        jax.block_until_ready(vjp_fn)
        jbwd = jax.jit(lambda vf, g: vf(g))
        for _ in range(warmup):
            grads = jbwd(vjp_fn, do)
            jax.block_until_ready(grads)
        t0 = time.perf_counter()
        for _ in range(iters):
            grads = jbwd(vjp_fn, do)
            jax.block_until_ready(grads)
        dt = (time.perf_counter() - t0) / iters
        tflops = flops / dt / 1e12
        print(f"{label:48s}  {dt * 1e3:8.2f} ms  ({tflops:7.1f} TFLOPS)")

    def _fa_causal(a, b, c):
        return fa(a, b, c, causal=True)

    def _bs_causal(a, b, c):
        return bs(a, b, c, causal=True)

    for seq in (32768, 131072):
        # 1. Qwen3.5-MoE: (1, S, 16, 256), Hkv=2, causal, bf16
        k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(101 + seq), 4)
        q = _randn(k1, (1, seq, 16, 256), dtype=jnp.bfloat16)
        k = _randn(k2, (1, seq, 2, 256), dtype=jnp.bfloat16)
        v = _randn(k3, (1, seq, 2, 256), dtype=jnp.bfloat16)
        do = _randn(k4, (1, seq, 16, 256), dtype=jnp.bfloat16)
        fwd_flops = 2.0 * 16 * seq * seq * 256
        bwd_flops = 2.5 * fwd_flops
        _bench(f"Qwen3.5 D=256 S={seq} FA fwd", _fa_causal, q, k, v, flops=fwd_flops)
        _bench_bwd(f"Qwen3.5 D=256 S={seq} FA bwd", _fa_causal, q, k, v, do, flops=bwd_flops)

        # 2. Kimi-K3 MLA: (1, 32, S, 192/128), Hkv=32, causal, bf16
        k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(202 + seq), 4)
        q = _randn(k1, (1, 32, seq, 192), dtype=jnp.bfloat16)
        k = _randn(k2, (1, 32, seq, 192), dtype=jnp.bfloat16)
        v = _randn(k3, (1, 32, seq, 128), dtype=jnp.bfloat16)
        do = _randn(k4, (1, 32, seq, 128), dtype=jnp.bfloat16)
        fwd_flops = 1.0 * 32 * seq * seq * (192 + 128)
        bwd_flops = 1.0 * 32 * seq * seq * (3 * 192 + 2 * 128)
        _bench(f"Kimi-K3 MLA 192/128 S={seq} BS fwd", _bs_causal, q, k, v, flops=fwd_flops)
        _bench_bwd(f"Kimi-K3 MLA 192/128 S={seq} BS bwd", _bs_causal, q, k, v, do, flops=bwd_flops)

    # 3. Nemotron 3.5: (1, 131072, 32, 128), Hkv=2, causal, bf16
    #    3-way backward comparison: fused_5gemm vs 2kernel_7gemm vs block_causal_cudnn_64k
    from ejkernel.kernels._registry import Backend, Platform, kernel_registry
    from ejkernel.kernels._tilelang.flash_attention._impl import flash_attention_sm100_fused_bwd_tilelang

    def _fa_fused_causal(a, b, c):
        return flash_attention_sm100_fused_bwd_tilelang(a, b, c, causal=True)

    cuda_sdpa = kernel_registry.get("scaled_dot_product_attention", platform=Platform.CUDA, backend=Backend.GPU)

    def _cudnn_64k_causal(a, b, c):
        return cuda_sdpa(a, b, c, causal=True)

    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(303), 4)
    q = _randn(k1, (1, 131072, 32, 128), dtype=jnp.bfloat16)
    k = _randn(k2, (1, 131072, 2, 128), dtype=jnp.bfloat16)
    v = _randn(k3, (1, 131072, 2, 128), dtype=jnp.bfloat16)
    do = _randn(k4, (1, 131072, 32, 128), dtype=jnp.bfloat16)
    fwd_flops = 2.0 * 32 * 131072 * 131072 * 128
    bwd_flops = 2.5 * fwd_flops
    _bench("Nemotron 3.5 D=128 S=131072 FA fwd (SM100)", _fa_causal, q, k, v, flops=fwd_flops)
    _bench_bwd("Nemotron 3.5 D=128 S=131072 fused_5gemm bwd", _fa_fused_causal, q, k, v, do, flops=bwd_flops)
    _bench_bwd("Nemotron 3.5 D=128 S=131072 2kernel_7gemm bwd", _fa_causal, q, k, v, do, flops=bwd_flops)
    _bench_bwd("Nemotron 3.5 D=128 S=131072 cudnn_64k bwd", _cudnn_64k_causal, q, k, v, do, flops=bwd_flops)


if __name__ == "__main__":
    _run_b300_benchmark()
