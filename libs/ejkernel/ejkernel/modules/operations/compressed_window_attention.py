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

"""Compressed-window full-sequence attention module (DeepSeek-V4).

Shared-KV (``K == V``) attention over the full sliding-window token KV axis
concatenated with the compressed entries, with an explicit per-``(query, kv)``
additive bias and per-head learnable attention sinks. This is DeepSeek-V4's
*training / prefill* forward - the compute-bound sibling of the decode kernel.
Because the KV axis can be long, the Pallas TPU kernel streams it in tiles
(``pltpu.make_async_copy`` double-buffering) with a flash-style online softmax,
and is differentiable (``custom_vjp``) so training runs through the fused path.

The XLA fallback is the dense ``_attend`` reference and defines both the value
and gradient contract. The caller (the model) builds the shared-KV axis and the
additive bias - including the sliding-window causal mask and the CSA
Lightning-Indexer top-k gating, which stay a pre-kernel construction feeding
``bias`` as a stop-gradient input - so the kernel is a pure attention primitive.
"""

from __future__ import annotations

import os
from importlib import import_module
from importlib.util import find_spec
from typing import Literal

import jax
from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Float

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.kernels._xla.packed_compressed_window_attention import attach_selected_entry_ste
from ejkernel.ops import (
    AutotunePolicy,
    ConfigCache,
    ConfigSelectorChain,
    Executor,
    FwdParams,
    Invocation,
    Kernel,
    Tuner,
)
from ejkernel.ops.config.persistent import PersistentCache

from ..base import detect_platform
from ._pooled_bias import expand_pooled_bias
from .configs import CompressedWindowAttentionConfig

_OP_ID = "compressed_window_attention"
_TL_MODULE = f"ejkernel.kernels._tilelang.{_OP_ID}"


class CompressedWindowAttention(Kernel[CompressedWindowAttentionConfig, Array]):
    """Shared-KV sink-augmented full-sequence attention with an additive bias.

    Dispatches to a Pallas TPU kernel (tiled-flash, ``make_async_copy`` KV
    streaming, online softmax, differentiable) or the XLA reference, both
    registered under ``"compressed_window_attention"``. The XLA reference is the
    correctness and gradient baseline (DeepSeek-V4's dense ``_attend`` math).
    """

    def __init__(self):
        """Initialize the compressed-window full-sequence attention kernel."""
        super().__init__(op_id="compressed_window_attention")

    def get_impl(self, cfg: CompressedWindowAttentionConfig):
        """Resolve the registry implementation for the requested platform.

        Prefers Pallas on TPU and pure TileLang on NVIDIA GPUs (for both dense
        and sparse ``entry_topk`` modes), falling back to XLA when TileLang is
        unavailable or when forward-mode ``backward="reference"`` is requested on
        GPU under ``platform="auto"``.

        Args:
            cfg: Configuration selecting platform/backend.

        Returns:
            The registered kernel callable.
        """
        requested = cfg.platform
        try:
            is_gpu = jax.default_backend() in ("gpu", "cuda")
        except Exception:
            is_gpu = False
        tilelang_ok = (
            cfg.backend in (Backend.ANY, Backend.GPU)
            and is_gpu
            and has_tilelang_ffi_support()
            and find_spec(_TL_MODULE) is not None
        )
        if requested in (None, "auto", Platform.TILELANG, "tilelang") and tilelang_ok:
            if not any(s.platform == Platform.TILELANG for s in kernel_registry.list_implementations(_OP_ID)):
                import_module(_TL_MODULE)

        if requested in (None, "auto") and is_gpu and getattr(cfg, "backward", "flash") == "reference":
            platform = Platform.XLA
        elif requested in (Platform.TILELANG, "tilelang") and not tilelang_ok:
            platform = Platform.XLA
        else:
            platform = detect_platform(
                _OP_ID,
                requested,
                prefer_pallas=True,
                prefer_tilelang=True,
            )
        backend = (
            Backend.ANY if platform == Platform.XLA else (Backend.GPU if platform == Platform.TILELANG else cfg.backend)
        )
        return kernel_registry.get(_OP_ID, platform=platform, backend=backend)

    def run(
        self,
        query: Float[Array, "batch num_heads q_len head_dim"],
        kv: Float[Array, "batch kv_len head_dim"],
        bias: Float[Array, "batch q_len kv_len"],
        softmax_aux: Float[Array, "num_heads"] | None = None,
        softmax_scale: float | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        cfg: CompressedWindowAttentionConfig,
        token_valid: Array | None = None,
        entry_topk: Array | None = None,
        bias_pool: Float[Array, "batch q_len num_pools"] | None = None,
        bias_tails: Array | None = None,
    ) -> Float[Array, "batch num_heads q_len head_dim"]:
        """Execute compressed-window full-sequence attention.

        Args:
            query: Rotated queries ``[batch, num_heads, q_len, head_dim]``.
            kv: Shared key/value axis ``[batch, kv_len, head_dim]`` (``K == V``).
            bias: Additive fp32 mask ``[batch, q_len, kv_len]`` (head-broadcast), or ``None`` when the bias
                arrives pooled.
            softmax_aux: Optional per-head sink logits ``[num_heads]``.
            softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
            platform: Optional platform override.
            cfg: Kernel configuration.
            token_valid: Optional per-key token validity ``[batch, token_kv_len]``;
                ``bias`` then holds only the compressed-entry columns.
            entry_topk: Optional selected entry ids ``[batch, q_len, k]`` replacing
                the entry columns of ``bias`` (requires ``token_valid``).
            bias_pool: Optional per-pool bias ``[batch, q_len, num_pools]`` (``cfg.bias_kpool`` keys per pool),
                expanded here to the per-key bias, so under ``shard_map`` the replicated input (and its
                head-axis cotangent reduction) is the pooled one.
            bias_tails: Optional ``[batch, q_len, T]`` int tail key ids opened individually (``-1`` = none).

        Returns:
            Attention output ``[batch, num_heads, q_len, head_dim]``.

        Raises:
            ValueError: If neither ``bias`` nor ``bias_pool`` is given, or ``bias_pool`` lacks ``cfg.bias_kpool``.
        """
        cfg_backend = getattr(cfg, "backend", Backend.ANY)
        if platform is not None:
            cfg = CompressedWindowAttentionConfig(
                fwd_params=getattr(cfg, "fwd_params", None),
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg_backend,
                window=getattr(cfg, "window", 0),
                token_kv_len=getattr(cfg, "token_kv_len", 0),
                backward=getattr(cfg, "backward", "flash"),
                causal=getattr(cfg, "causal", False),
                bias_kpool=getattr(cfg, "bias_kpool", 0),
                bias_closed=getattr(cfg, "bias_closed", None),
            )
        if bias is None:
            if bias_pool is None:
                raise ValueError("compressed_window_attention needs `bias` or `bias_pool`.")
            kpool = int(getattr(cfg, "bias_kpool", 0) or 0)
            if kpool <= 0:
                raise ValueError("`bias_pool` needs cfg.bias_kpool > 0 (keys per pool).")
            bias = expand_pooled_bias(bias_pool, kpool, kv.shape[1], bias_tails, getattr(cfg, "bias_closed", None))
        impl = self.get_impl(cfg)
        return impl(
            query=query,
            kv=kv,
            bias=bias,
            softmax_aux=softmax_aux,
            softmax_scale=softmax_scale,
            fwd_params=getattr(cfg, "fwd_params", None),
            window=getattr(cfg, "window", 0),
            token_kv_len=getattr(cfg, "token_kv_len", 0),
            token_valid=token_valid,
            entry_topk=entry_topk,
            backward=getattr(cfg, "backward", "flash"),
            causal=getattr(cfg, "causal", False),
        )

    @staticmethod
    def _infer_gpu_query_info(inv: Invocation[CompressedWindowAttentionConfig, Array] | None) -> tuple[int, int, bool]:
        """Extract ``(q_len, head_dim, is_low_prec)`` from an invocation for GPU tile selection."""
        if inv is None:
            return 256, 512, True
        q = inv.kwargs.get("query")
        if q is None and len(inv.args) >= 1:
            q = inv.args[0]
        if q is None or getattr(q, "shape", None) is None or len(q.shape) < 4:
            return 256, 512, True
        q_len = int(q.shape[2])
        head_dim = int(q.shape[3])
        dtype_name = str(getattr(q, "dtype", "bfloat16"))
        is_low_prec = ("float16" in dtype_name) or ("bfloat16" in dtype_name)
        return q_len, head_dim, is_low_prec

    def heuristic_cfg(self, inv: Invocation[CompressedWindowAttentionConfig, Array]) -> CompressedWindowAttentionConfig:
        """Return the default configuration (adaptive tile sizes)."""
        return CompressedWindowAttentionConfig(fwd_params=None, platform="auto", backend="any")

    def heuristic_cfg_gpu(
        self,
        inv: Invocation[CompressedWindowAttentionConfig, Array],
    ) -> CompressedWindowAttentionConfig:
        """Return Blackwell/Hopper GPU default configuration (TileLang default on NVIDIA GPU)."""
        requested = inv.kwargs.get("platform", None) if inv is not None else None
        q_len, head_dim, is_low_prec = self._infer_gpu_query_info(inv)
        if requested == "xla":
            return CompressedWindowAttentionConfig(fwd_params=None, platform="xla", backend="any")
        if is_low_prec:
            if head_dim <= 128:
                fwd = FwdParams(
                    q_blocksize=128 if q_len >= 128 else 64,
                    kv_blocksize=64,
                    num_warps=8 if q_len >= 128 else 4,
                    num_stages=2,
                )
            elif head_dim <= 256:
                fwd = FwdParams(q_blocksize=64, kv_blocksize=64, num_warps=8, num_stages=2)
            else:
                fwd = FwdParams(q_blocksize=64, kv_blocksize=64, num_warps=8, num_stages=2)
        else:
            if head_dim <= 128:
                fwd = FwdParams(q_blocksize=64, kv_blocksize=32, num_warps=4, num_stages=2)
            else:
                fwd = FwdParams(q_blocksize=32, kv_blocksize=32, num_warps=4, num_stages=1)
        use_tl = requested in (None, "auto", "tilelang") and has_tilelang_ffi_support()
        return CompressedWindowAttentionConfig(
            fwd_params=fwd if use_tl else None,
            platform="tilelang" if use_tl else (requested or "auto"),
            backend="gpu" if use_tl else "any",
        )

    def candidate_cfgs(self, inv: Invocation[CompressedWindowAttentionConfig, Array]):
        """Return the single deterministic configuration (nothing to autotune)."""
        return [self.heuristic_cfg(inv)]

    def candidate_cfgs_gpu(self, inv: Invocation[CompressedWindowAttentionConfig, Array]):
        """Return GPU autotuning candidates across Blackwell TileLang tile shapes and XLA."""
        requested = inv.kwargs.get("platform", None) if inv is not None else None
        platforms = ("tilelang", "xla") if requested in (None, "auto") else (str(requested),)
        _, head_dim, is_low_prec = self._infer_gpu_query_info(inv)
        candidates: list[CompressedWindowAttentionConfig] = []
        if "tilelang" in platforms and has_tilelang_ffi_support():
            if is_low_prec and head_dim <= 128:
                tile_specs = ((64, 64, 4, 2), (128, 64, 8, 2), (128, 64, 8, 3))
            elif is_low_prec and head_dim <= 256:
                tile_specs = ((64, 64, 4, 2), (64, 64, 8, 2), (64, 32, 4, 2))
            elif is_low_prec:
                tile_specs = ((64, 64, 8, 2), (64, 32, 8, 2), (32, 64, 8, 2))
            else:
                tile_specs = ((32, 32, 4, 1), (64, 32, 4, 2)) if head_dim <= 128 else ((32, 32, 4, 1),)
            candidates.extend(
                CompressedWindowAttentionConfig(
                    fwd_params=FwdParams(q_blocksize=bm, kv_blocksize=bn, num_warps=nw, num_stages=ns),
                    platform="tilelang",
                    backend="gpu",
                )
                for bm, bn, nw, ns in tile_specs
            )
        if "xla" in platforms:
            candidates.append(CompressedWindowAttentionConfig(fwd_params=None, platform="xla", backend="any"))
        return candidates or self.candidate_cfgs(inv)

    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu

    def create_shard_map_wrapper(
        self,
        query: Float[Array, "batch num_heads q_len head_dim"],
        kv: Float[Array, "batch kv_len head_dim"],
        bias: Float[Array, "batch q_len kv_len"],
        softmax_aux: Float[Array, "num_heads"] | None = None,
        softmax_scale: float | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        cfg: CompressedWindowAttentionConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
        token_valid: Array | None = None,
        entry_topk: Array | None = None,
        bias_pool: Array | None = None,
        bias_tails: Array | None = None,
    ):
        """Build a ``shard_map`` wrapper for head-parallel (TP) execution.

        The single shared KV head is replicated across the tensor-parallel axis
        and the query/output heads are sharded, so each device runs the kernel
        over its local heads with no in-kernel collectives. The wrapper is
        differentiable (``shard_map`` composes with ``jax.grad``). Optional
        operands (``token_valid``, ``entry_topk``, ``bias_pool``, ``bias_tails``)
        ride after the four fixed ones in that order, each only when given, and
        ``in_specs`` carries one spec per operand. A pooled bias is expanded
        inside the body, so the replicated operand is the ``[B, S, P]`` pool.

        Args:
            query: Queries ``[batch, num_heads, q_len, head_dim]``.
            kv: Shared KV axis ``[batch, kv_len, head_dim]``.
            bias: Additive fp32 bias ``[batch, q_len, kv_len]``.
            softmax_aux: Optional per-head sink logits ``[num_heads]``.
            softmax_scale: Logit scale.
            platform: Optional platform override.
            cfg: Kernel configuration.
            mesh: Device mesh.
            in_specs: Partition specs for ``(query, kv, bias, softmax_aux)``,
                plus ``token_valid`` when it is given.
            out_specs: Partition spec for the output.
            check_vma: Whether to check for valid memory access patterns.
            token_valid: Optional per-key token validity ``[batch, token_kv_len]``.
            entry_topk: Optional selected entry ids ``[batch, q_len, k]``.
            bias_pool: Optional per-pool bias ``[batch, q_len, num_pools]`` (``bias`` is then ``None``).
            bias_tails: Optional ``[batch, q_len, T]`` tail key ids of the pooled bias.

        Returns:
            Tuple ``(shard_map_fn, call_args)``.
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        # Optional array operands ride after the four fixed ones, in this order, only when given.
        extras = [
            (name, value)
            for name, value in (
                ("token_valid", token_valid),
                ("entry_topk", entry_topk),
                ("bias_pool", bias_pool),
                ("bias_tails", bias_tails),
            )
            if value is not None
        ]
        n_operands = 4 + len(extras)
        if len(in_specs) != n_operands:
            raise ValueError(
                f"in_specs must have {n_operands} entries (optional operands given: {[n for n, _ in extras]})."
            )
        extra_names = tuple(name for name, _ in extras)

        def _wrapper(query, kv, bias, softmax_aux, *rest):
            """Shard-map body delegating to ``run`` with captured static params."""
            return self.run(
                query=query,
                kv=kv,
                bias=bias,
                softmax_aux=softmax_aux,
                softmax_scale=softmax_scale,
                platform=platform,
                cfg=cfg or self.heuristic_cfg(None),
                **dict(zip(extra_names, rest, strict=True)),
            )

        shard_map_fn = shard_map(
            _wrapper,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )
        call_args = (query, kv, bias, softmax_aux, *(value for _, value in extras))
        return shard_map_fn, call_args


_compressed_window_attention_executor: Executor[CompressedWindowAttentionConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=True,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=2, iters=10),
        persistent=PersistentCache("compressed-window-attention", cfg_type=CompressedWindowAttentionConfig),
    )
)


def compressed_window_attention(
    query: Float[Array, "batch num_heads q_len head_dim"],
    kv: Float[Array, "batch kv_len head_dim"],
    bias: Float[Array, "batch q_len kv_len"] | None,
    softmax_aux: Float[Array, "num_heads"] | None = None,
    /,
    *,
    softmax_scale: float | None = None,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: CompressedWindowAttentionConfig | None = None,
    window: int = 0,
    token_kv_len: int = 0,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | None = None,
    token_valid: Array | None = None,
    entry_topk: Array | None = None,
    causal: bool | None = None,
    backward: str | None = None,
    bias_pool: Float[Array, "batch q_len num_pools"] | None = None,
    bias_tails: Array | None = None,
    bias_kpool: int = 0,
    bias_closed: float | None = None,
    selected_scores: Float[Array, "batch q_len k"] | None = None,
    precision: jax.lax.PrecisionLike = None,
) -> Float[Array, "batch num_heads q_len head_dim"]:
    """Fused differentiable shared-KV sink-augmented attention (DeepSeek-V4).

    Computes, per batch row ``b``, head ``h``, query position ``s``::

        logits[b, h, s, l] = scale * (q[b, h, s] . kv[b, l]) + bias[b, s, l]
        out[b, h, s]       = (softmax over l of [logits, sink[h]]) @ kv[b]

    where the sink column's probability mass is dropped before weighting the
    values and the single shared KV head is broadcast over all query heads. The
    Pallas TPU kernel streams the KV axis in tiles with an online softmax;
    ``jax.grad`` flows to ``query``, ``kv``, ``softmax_aux`` and ``bias`` (the
    bias cotangent is the head-summed softmax-backward term, so a
    straight-through indexer score riding on the bias trains).

    Args:
        query: Rotated queries ``[batch, num_heads, q_len, head_dim]``.
        kv: Shared key/value axis ``[batch, kv_len, head_dim]`` (``K == V``): the
            sliding-window token KVs concatenated with the compressed entries.
        bias: Additive fp32 mask ``[batch, q_len, kv_len]`` broadcast over heads
            (sliding-window causal, compressed-entry causal, indexer gating).
        softmax_aux: Optional per-head sink logits ``[num_heads]``.
        softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
        platform: Optional platform override (``"pallas"``, ``"xla"``, ...).
        cfg: Optional :class:`~.configs.CompressedWindowAttentionConfig`.
        window: Sliding-window size of the token-KV region. ``0`` (default)
            scans the whole KV axis; ``> 0`` enables the Pallas band-skip
            (O(S*window) forward + matching windowed backward). Ignored by XLA.
        token_kv_len: Length of the sliding-window token region at the front of
            the KV axis (the rest are always-visible compressed entries). Only
            used when ``window > 0``.
        mesh: Optional device mesh for ``shard_map`` (tensor-parallel) execution.
        in_specs: Partition specs for ``(query, kv, bias, softmax_aux)``, plus a
            fifth spec for ``token_valid`` when it is given.
        out_specs: Output partition spec.
        token_valid: Optional per-key token validity ``[batch, token_kv_len]``.
            When given, ``bias`` holds only the compressed-entry columns
            ``[batch, q_len, kv_len - token_kv_len]`` and the token-region
            window / causal / padding mask is built by the backend (no dense
            ``[q_len, token_kv_len]`` bias or bias cotangent). Requires
            ``window > 0`` and ``token_kv_len == q_len``.
        entry_topk: Optional selected entry ids ``[batch, q_len, k]`` (``-1``
            padded; repeats count once) replacing the entry columns of ``bias``
            (pass a zero-width ``bias``), so no ``[q_len, entries]`` selection
            bias is built by the caller. Requires ``token_valid``. With a sink,
            long sequences run a sparse ``O(S * (window + k))`` attend in both
            directions. ``in_specs`` takes one more spec for it (after
            ``token_valid``).
        causal: Promise that ``bias`` closes every key ``j > s + (token_kv_len - q_len)``; the Pallas kernels then
            skip the token tiles above each q-block's diagonal in both directions (exact). Ignored by XLA.
            ``None`` takes ``cfg.causal`` (default ``False``).
        backward: Pallas differentiation rule, ``"flash"`` (tiled Pallas backward) or ``"reference"`` (custom JVP;
            needed for forward-mode AD). ``None`` takes ``cfg.backward`` (default ``"flash"``). Ignored by XLA.
        bias_pool: Optional pooled bias ``[batch, q_len, num_pools]`` in place of ``bias`` (pass ``bias=None``):
            key ``n`` takes pool ``n // bias_kpool``'s value and ``bias_tails`` keys are opened individually. It is
            expanded inside the ``shard_map`` body, and its cotangent is the pool-sum of the per-key one.
        bias_tails: Optional ``[batch, q_len, T]`` int tail key ids (``-1`` = none) of the pooled bias.
        bias_kpool: Keys per pool of ``bias_pool`` (required with it).
        bias_closed: Closed-pool sentinel of ``bias_pool`` (``None`` = ``finfo(dtype).min``).

    Returns:
        Attention output ``[batch, num_heads, q_len, head_dim]``.

    Raises:
        ValueError: On inconsistent implicit-mask, top-k or pooled-bias arguments.
    """
    if token_valid is not None and (not window or int(token_kv_len) != query.shape[2]):
        raise ValueError("token_valid requires window > 0 and token_kv_len == q_len.")
    if entry_topk is not None and token_valid is None:
        raise ValueError("entry_topk requires token_valid (the implicit token mask).")
    pooled = bias_pool is not None
    if pooled and bias is not None:
        raise ValueError("pass either `bias` or `bias_pool`, not both.")
    if not pooled and bias is None:
        raise ValueError("compressed_window_attention needs `bias` or `bias_pool`.")
    if pooled and int(bias_kpool or getattr(cfg, "bias_kpool", 0) or 0) <= 0:
        raise ValueError("`bias_pool` needs `bias_kpool` > 0.")
    if pooled and (token_valid is not None or entry_topk is not None):
        raise ValueError("`bias_pool` is a dense per-key bias; it cannot be combined with token_valid / entry_topk.")
    method = None
    if mesh is not None and in_specs is not None and out_specs is not None:
        method = "shard_map"
    # Always pass a config carrying this call's flags: with ``cfg=None`` the executor would reuse the config cached
    # for the first call of the same argument shapes, silently applying another call's window / causal / pooling.
    base = cfg if cfg is not None else CompressedWindowAttentionConfig(platform=platform or "auto", backend="any")
    cfg = CompressedWindowAttentionConfig(
        fwd_params=base.fwd_params,
        platform=base.platform,
        backend=base.backend,
        window=int(window) if window else int(getattr(base, "window", 0)),
        token_kv_len=int(token_kv_len) if window else int(getattr(base, "token_kv_len", 0)),
        backward=str(backward) if backward is not None else getattr(base, "backward", "flash"),
        causal=bool(causal) if causal is not None else bool(getattr(base, "causal", False)),
        bias_kpool=int(bias_kpool or getattr(base, "bias_kpool", 0) or 0) if pooled else 0,
        bias_closed=(bias_closed if bias_closed is not None else getattr(base, "bias_closed", None)) if pooled else None,
    )
    if cfg.backward not in ("flash", "reference"):
        raise ValueError(f"backward must be 'flash' or 'reference', got {cfg.backward!r}")
    extra = {"bias_pool": bias_pool, "bias_tails": bias_tails} if pooled else {}
    out = _compressed_window_attention_executor(
        CompressedWindowAttention(),
        query=query,
        kv=kv,
        bias=bias,
        softmax_aux=softmax_aux,
        softmax_scale=softmax_scale,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
        token_valid=token_valid,
        entry_topk=entry_topk,
        **extra,
    )
    if selected_scores is not None:
        if entry_topk is None or token_valid is None or softmax_aux is None or cfg.window <= 0:
            raise ValueError("selected_scores requires entry_topk, token_valid, softmax_aux, and window > 0.")
        out = attach_selected_entry_ste(
            out,
            query,
            kv,
            softmax_aux,
            token_valid,
            entry_topk,
            selected_scores,
            softmax_scale=softmax_scale,
            window=cfg.window,
            precision=precision,
        )
    return out
