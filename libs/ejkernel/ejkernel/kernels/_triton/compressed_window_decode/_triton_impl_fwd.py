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

"""L2-resident two-stage shared-KV decode with IEEE ``libdevice.exp`` softmax.

Because ``K == V`` and ``L <= 2048`` (typically ``128..640`` for DeepSeek-V4.1),
the BF16 ``Dots`` tensor ``[B, H, L]`` is ``80 KiB..5.2 MiB`` — completely
resident in Blackwell B300's L2 cache — while keeping exact parity with the
XLA reference's BF16 QK and BF16 probability boundaries and exposing high CTA
parallelism across both key and head-dim axes without the 96 KiB register spills
of single-pass ``D=512`` Flash-Decode.

Key v14 upgrades over v13:
- IEEE CUDA ``libdevice.exp`` (``__nv_expf``) + ``tl.div_rn`` replaces
  approximate ``tl.exp`` (fixing v13's 6-layer serving ``ring_5`` divergence)
  while guarding all-``-inf`` masked rows against NaNs.
- ``BK=128, num_stages=2`` on ``D % 128 == 0`` halves K-loop iterations in QK.
- Adaptive ``BN=64`` QK tiling at ``B >= 16, L >= 256`` and tiled PV for
  ``(B >= 8 and L >= 512) or L > 1024`` saturate Blackwell SMs across ``B=1..64``.
"""

from __future__ import annotations

import jax
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except ImportError:
    try:
        from triton.language.extra.cuda import libdevice
    except ImportError:
        libdevice = None

from ....callib import cdiv, next_power_of_2, triton_call


@triton.jit
def _exp(x, USE_LIBDEVICE_EXP: tl.constexpr):
    """Compute elementwise ``exp(x)`` via IEEE CUDA ``__nv_expf`` or fast ``tl.exp``."""
    if USE_LIBDEVICE_EXP:
        return libdevice.exp(x)
    return tl.exp(x)


@triton.jit
def _window_qk(
    Q,
    KV,
    Dots,
    HEADS: tl.constexpr,
    LENGTH: tl.constexpr,
    DIM: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_IEEE_DOT: tl.constexpr,
):
    """Tiled shared-KV QK projection storing BF16 ``Dots [B, H, L]``."""
    batch = tl.program_id(2).to(tl.int64)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    q = Q + batch * (HEADS * DIM)
    kv = KV + batch * (LENGTH * DIM)
    acc = tl.zeros((BH, BN), tl.float32)
    h_mask = h[:, None] < HEADS
    n_mask = n[:, None] < LENGTH
    for i in range(0, DIM // BK):
        d = i * BK + tl.arange(0, BK)
        queries = tl.load(q + h[:, None] * DIM + d[None, :], h_mask, other=0.0)
        keys = tl.load(kv + n[:, None] * DIM + d[None, :], n_mask, other=0.0)
        if USE_IEEE_DOT:
            acc = tl.dot(
                queries.to(tl.float32),
                tl.trans(keys.to(tl.float32)),
                acc,
                input_precision="ieee",
                out_dtype=tl.float32,
            )
        else:
            acc = tl.dot(queries, tl.trans(keys), acc, out_dtype=tl.float32)
    # Match XLA's BF16 QK einsum boundary before FP32 logit scaling.
    dots = Dots + batch * (HEADS * LENGTH)
    tl.store(dots + h[:, None] * LENGTH + n[None, :], acc.to(tl.bfloat16), h_mask & (n[None, :] < LENGTH))


@triton.jit
def _probabilities(
    Dots,
    Bias,
    Sinks,
    batch,
    h,
    n,
    HEADS: tl.constexpr,
    LENGTH: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_SINK: tl.constexpr,
    SCALE: tl.constexpr,
    USE_LIBDEVICE_EXP: tl.constexpr,
):
    """Compute IEEE FP32 sink-augmented softmax probabilities rounded to BF16."""
    dots = Dots + batch * (HEADS * LENGTH)
    h_mask = h < HEADS
    n_mask = n < LENGTH
    qk = tl.load(dots + h[:, None] * LENGTH + n[None, :], h_mask[:, None] & n_mask[None, :], other=0.0)
    # Only out-of-bounds padding (and MASK_MIN keys when a sink absorbs weight) is forced to -inf.
    bias = tl.load(Bias + batch * LENGTH + n, n_mask, other=-float("inf"))
    live_mask = n_mask & (bias > -1.0e37) if HAS_SINK else n_mask
    logits = tl.where(live_mask[None, :], qk.to(tl.float32) * SCALE + bias[None, :], -float("inf"))
    maximum = tl.max(logits, axis=1)
    if HAS_SINK:
        sink = tl.load(Sinks + h, h_mask, other=-float("inf"))
        maximum = tl.maximum(maximum, sink)
    safe_max = tl.where(maximum == -float("inf"), 0.0, maximum)
    weights = _exp(logits - safe_max[:, None], USE_LIBDEVICE_EXP)
    # Reduce [keys, sink] together when a padded column is available, matching XLA's concat softmax.
    if HAS_SINK and LENGTH < WIDTH:
        sink_w = _exp(sink - safe_max, USE_LIBDEVICE_EXP)
        mass = tl.where(n[None, :] == LENGTH, sink_w[:, None], weights)
        normalizer = tl.sum(mass, axis=1)
    else:
        normalizer = tl.sum(weights, axis=1)
        if HAS_SINK:
            normalizer = normalizer + _exp(sink - safe_max, USE_LIBDEVICE_EXP)
    safe_norm = tl.where(normalizer > 0.0, normalizer, 1.0)
    # Use IEEE round-to-nearest FP32 division matching XLA GPU's jax.nn.softmax lowering
    # (div.rn.f32 + libdevice.__nv_expf); a 1-ULP quotient drift at a BF16 midpoint compounds
    # across DeepSeek-V4.1's 6 recurrent ring layers.
    return tl.div_rn(weights, safe_norm[:, None]).to(tl.bfloat16)


@triton.jit
def _window_pv(
    Dots,
    KV,
    Bias,
    Sinks,
    Out,
    HEADS: tl.constexpr,
    LENGTH: tl.constexpr,
    DIM: tl.constexpr,
    BH: tl.constexpr,
    WIDTH: tl.constexpr,
    BD: tl.constexpr,
    HAS_SINK: tl.constexpr,
    SCALE: tl.constexpr,
    USE_LIBDEVICE_EXP: tl.constexpr,
    USE_IEEE_DOT: tl.constexpr,
):
    """Fused sink-softmax + PV for small batches or shorter contexts."""
    batch = tl.program_id(2).to(tl.int64)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    n = tl.arange(0, WIDTH)
    d = tl.program_id(0) * BD + tl.arange(0, BD)
    probabilities = _probabilities(
        Dots,
        Bias,
        Sinks,
        batch,
        h,
        n,
        HEADS,
        LENGTH,
        WIDTH,
        HAS_SINK,
        SCALE,
        USE_LIBDEVICE_EXP,
    )
    kv = KV + batch * (LENGTH * DIM)
    n_mask = n < LENGTH
    if HAS_SINK:
        bias_pv = tl.load(Bias + batch * LENGTH + n, n_mask, other=-float("inf"))
        v_mask = (n_mask & (bias_pv > -1.0e37))[:, None]
    else:
        v_mask = n_mask[:, None]
    values = tl.load(kv + n[:, None] * DIM + d[None, :], v_mask, other=0.0)
    if USE_IEEE_DOT:
        result = tl.dot(
            probabilities.to(tl.float32),
            values.to(tl.float32),
            input_precision="ieee",
            out_dtype=tl.float32,
        )
    else:
        result = tl.dot(probabilities, values, out_dtype=tl.float32)
    out = Out + batch * (HEADS * DIM)
    tl.store(out + h[:, None] * DIM + d[None, :], result.to(tl.bfloat16), h[:, None] < HEADS)


@triton.jit
def _window_weights(
    Dots,
    Bias,
    Sinks,
    Weights,
    HEADS: tl.constexpr,
    LENGTH: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_SINK: tl.constexpr,
    SCALE: tl.constexpr,
    USE_LIBDEVICE_EXP: tl.constexpr,
):
    """Materialize BF16 sink-softmax probabilities once per ``(head, batch)`` for large-batch tiled PV."""
    batch = tl.program_id(1).to(tl.int64)
    h = tl.program_id(0) + tl.arange(0, 1)
    n = tl.arange(0, WIDTH)
    p = _probabilities(
        Dots,
        Bias,
        Sinks,
        batch,
        h,
        n,
        HEADS,
        LENGTH,
        WIDTH,
        HAS_SINK,
        SCALE,
        USE_LIBDEVICE_EXP,
    )
    row = (batch * HEADS + h.to(tl.int64)) * LENGTH
    tl.store(Weights + row[:, None] + n[None, :], p, n[None, :] < LENGTH)


@triton.jit
def _window_tiled_pv(
    Weights,
    KV,
    Out,
    HEADS: tl.constexpr,
    LENGTH: tl.constexpr,
    DIM: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
    USE_IEEE_DOT: tl.constexpr,
):
    """Tiled PV projection over precomputed BF16 probabilities without wasted zero padding."""
    tl.static_assert(DIM % BD == 0)
    batch = tl.program_id(2).to(tl.int64)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    d = tl.program_id(0) * BD + tl.arange(0, BD)
    weights = Weights + batch * (HEADS * LENGTH)
    kv = KV + batch * (LENGTH * DIM)
    h_mask = h[:, None] < HEADS
    acc = tl.zeros((BH, BD), tl.float32)
    for i in range(0, tl.cdiv(LENGTH, BN)):
        n = i * BN + tl.arange(0, BN)
        n_mask = n < LENGTH
        p = tl.load(weights + h[:, None] * LENGTH + n[None, :], h_mask & n_mask[None, :], other=0.0)
        v = tl.load(kv + n[:, None] * DIM + d[None, :], n_mask[:, None], other=0.0)
        if USE_IEEE_DOT:
            acc = tl.dot(
                p.to(tl.float32),
                v.to(tl.float32),
                acc,
                input_precision="ieee",
                out_dtype=tl.float32,
            )
        else:
            acc = tl.dot(p, v, acc, out_dtype=tl.float32)
    out = Out + batch * (HEADS * DIM)
    tl.store(out + h[:, None] * DIM + d[None, :], acc.to(tl.bfloat16), h_mask)


def use_tiled_pv_path(batch: int, length: int) -> bool:
    """Return True when separating softmax and tiled PV avoids repeated padded reductions or oversized V tiles."""
    return (batch >= 8 and length >= 512) or length > 1024


def compressed_window_decode_triton(
    query: jax.Array,
    kv: jax.Array,
    bias: jax.Array,
    softmax_aux: jax.Array | None,
    scale: float,
    *,
    use_libdevice_exp: bool = True,
    use_ieee_dot: bool = False,
) -> jax.Array:
    """Launch L2-resident two-stage shared-KV decode with IEEE ``libdevice.exp`` softmax.

    Args:
        query: Queries ``[batch, heads, 1, dim]`` in BF16.
        kv: Shared KV ``[batch, length, dim]`` in BF16.
        bias: Additive FP32 bias ``[batch, 1, length]``.
        softmax_aux: Optional FP32 per-head sink logits ``[heads]``.
        scale: Python float logit scale.
        use_libdevice_exp: Internal diagnostic knob; when ``True`` (default) and
            ``triton.language.extra.libdevice`` is available, uses IEEE CUDA
            ``__nv_expf`` instead of approximate ``tl.exp``.
        use_ieee_dot: Internal diagnostic knob; when ``True``, runs QK and PV
            dots in FP32 with ``input_precision="ieee"``.

    Returns:
        Attention output ``[batch, heads, 1, dim]`` in ``query.dtype``.
    """
    batch, heads, _, dim = query.shape
    length = kv.shape[1]
    libdevice_exp = bool(use_libdevice_exp and libdevice is not None and hasattr(libdevice, "exp"))
    ieee_dot = bool(use_ieee_dot)
    scale_f = float(scale)

    bh = 16
    bn = 64 if (batch >= 16 and length >= 256 and not ieee_dot) else 32
    bk = 64 if ieee_dot else (128 if dim % 128 == 0 else 64)
    groups = cdiv(heads, bh)
    qk_stages = 2

    dots = jax.named_call(triton_call, name="compressed_window_qk")(
        query,
        kv,
        kernel=_window_qk,
        name="compressed_window_qk",
        out_shape=jax.ShapeDtypeStruct((batch, heads, length), query.dtype),
        grid=(cdiv(length, bn), groups, batch),
        num_warps=4,
        num_stages=qk_stages,
        HEADS=heads,
        LENGTH=length,
        DIM=dim,
        BH=bh,
        BN=bn,
        BK=bk,
        USE_IEEE_DOT=ieee_dot,
    )

    width = max(16, next_power_of_2(length))
    sinks = bias if softmax_aux is None else softmax_aux  # Unused FP32 pointer when HAS_SINK=False.
    has_sink = softmax_aux is not None

    if use_tiled_pv_path(batch, length):
        weights = jax.named_call(triton_call, name="compressed_window_weights")(
            dots,
            bias,
            sinks,
            kernel=_window_weights,
            name="compressed_window_weights",
            out_shape=jax.ShapeDtypeStruct(dots.shape, dots.dtype),
            grid=(heads, batch),
            num_warps=4,
            num_stages=1,
            HEADS=heads,
            LENGTH=length,
            WIDTH=width,
            HAS_SINK=has_sink,
            SCALE=scale_f,
            USE_LIBDEVICE_EXP=libdevice_exp,
        )
        pv_bn = 128 if (length % 128 == 0 and not ieee_dot) else 64
        pv_bd = 64
        return jax.named_call(triton_call, name="compressed_window_tiled_pv")(
            weights,
            kv,
            kernel=_window_tiled_pv,
            name="compressed_window_tiled_pv",
            out_shape=jax.ShapeDtypeStruct(query.shape, query.dtype),
            grid=(dim // pv_bd, groups, batch),
            num_warps=4,
            num_stages=2,
            HEADS=heads,
            LENGTH=length,
            DIM=dim,
            BH=bh,
            BN=pv_bn,
            BD=pv_bd,
            USE_IEEE_DOT=ieee_dot,
        )

    bd = 32 if (width > 512 or ieee_dot) else 64
    return jax.named_call(triton_call, name="compressed_window_sink_pv")(
        dots,
        kv,
        bias,
        sinks,
        kernel=_window_pv,
        name="compressed_window_sink_pv",
        out_shape=jax.ShapeDtypeStruct(query.shape, query.dtype),
        grid=(dim // bd, groups, batch),
        num_warps=8 if width > 256 else 4,
        num_stages=1,
        HEADS=heads,
        LENGTH=length,
        DIM=dim,
        BH=bh,
        WIDTH=width,
        BD=bd,
        HAS_SINK=has_sink,
        SCALE=scale_f,
        USE_LIBDEVICE_EXP=libdevice_exp,
        USE_IEEE_DOT=ieee_dot,
    )
