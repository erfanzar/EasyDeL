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

"""Public operation wrapper for differentiable QSA block-gathered sparse attention."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Literal

import jax
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Bool, Float, Int

from ejkernel.callib import hash_fn
from ejkernel.kernels import Backend, Platform, cute, kernel_registry
from ejkernel.ops import AutotunePolicy, ConfigCache, ConfigSelectorChain, Executor, Invocation, Kernel, Tuner
from ejkernel.ops.config.persistent import PersistentCache

from ..base import detect_platform, mesh_to_jax_mesh
from .configs import BaseOperationConfig

_PlatformName = Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"]
_GPU_REQ = (Platform.CUTE, "cute", Platform.TILELANG, "tilelang")


def _make_qsa_executor(name: str, cfg_type):
    fb = os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics")
    pol = AutotunePolicy(allow_autotune=False, cache_miss_fallback=fb, validate_backward=False)
    chain = ConfigSelectorChain(ConfigCache(), pol, Tuner(warmup=1, iters=5), PersistentCache(name, cfg_type=cfg_type))
    return Executor(chain)


def _call_qsa(ex, op, ops, *, platform, cfg, mesh, in_specs, out_specs, **kw):
    if cfg is not None:
        cp = cfg.get("platform") if isinstance(cfg, dict) else cfg.platform
        be = cfg.get("backend", Backend.ANY) if isinstance(cfg, dict) else cfg.backend
        platform = str(cp) if (platform is None and cp in _GPU_REQ) else platform
        platform = "xla" if (platform in _GPU_REQ and be not in (Backend.ANY, Backend.GPU)) else platform
    method = "shard_map" if (mesh is not None and in_specs is not None and out_specs is not None) else None
    kw |= {"platform": platform, "method": method, "mesh": mesh, "in_specs": in_specs, "out_specs": out_specs}
    return ex(op, *ops, _cfg=cfg, **kw)


class _QSABaseOp(Kernel):
    """Shared Blackwell CuTe / XLA dispatch and ``shard_map`` base for QSA operations."""

    version, _pair_out, _chunk_keys = "1", False, ("q_chunk_size",)
    _cfg_cls: type
    _n_ops: int

    def _norm(self, cfg):
        if not isinstance(cfg, dict):
            return self._cfg_cls() if cfg is None else cfg
        f = frozenset(getattr(self._cfg_cls, "__dataclass_fields__", ()))
        return self._cfg_cls.from_dict({k: v for k, v in cfg.items() if k in f})

    def get_impl(self, cfg):
        plat = detect_platform(self.op_id, cfg.platform)
        if plat in _GPU_REQ:
            # Importing a CuTe submodule also imports the entire optional CUDA package.
            if cute is not None and cfg.backend in (Backend.ANY, Backend.GPU):
                from ejkernel.kernels._cute._sm100_utils import has_blackwell_cute_support

                if has_blackwell_cute_support(require_tcgen05=True):
                    return kernel_registry.get(self.op_id, platform=Platform.CUTE, backend=Backend.GPU)
            plat = Platform.XLA
        backend = Backend.ANY if plat == Platform.XLA else cfg.backend
        return kernel_registry.get(self.op_id, platform=plat, backend=backend)

    def run(self, *ops, platform=None, cfg, **kw):
        cfg = self._norm(cfg)
        if platform is not None:
            cfg = replace(cfg, platform=platform, backend=Backend.ANY if platform == "xla" else cfg.backend)
        for k in self._chunk_keys:
            kw[k] = int(getattr(cfg, k) if kw.get(k) is None else kw[k])
        return self.get_impl(cfg)(*ops, **kw)

    def heuristic_cfg(self, inv: Invocation):
        del inv
        return self._cfg_cls(platform="auto", backend="any")

    def candidate_cfgs(self, inv: Invocation):
        return [self.heuristic_cfg(inv)]

    def create_shard_map_wrapper(self, *ops, mesh=None, in_specs=None, out_specs=None, check_vma=False, cfg=None, **kw):
        assert mesh is not None and in_specs is not None and out_specs is not None
        all_ops = ops + (None,) * (self._n_ops - len(ops))
        pres = tuple(i for i, op in enumerate(all_ops) if op is not None)
        if len(in_specs) not in (self._n_ops, len(pres)):
            raise ValueError(f"in_specs must have {len(pres)} or {self._n_ops} entries, got {len(in_specs)}.")
        packed = tuple(in_specs[i] for i in pres) if len(in_specs) == self._n_ops else tuple(in_specs)
        out_s = (out_specs, out_specs) if (self._pair_out and isinstance(out_specs, PartitionSpec)) else out_specs
        rcfg, idx = self._norm(cfg), {p: j for j, p in enumerate(pres)}

        def _wrapped(*args):
            return self.run(*(args[idx[i]] if i in idx else None for i in range(self._n_ops)), cfg=rcfg, **kw)

        smap = shard_map(_wrapped, mesh=mesh_to_jax_mesh(mesh), in_specs=packed, out_specs=out_s, check_vma=check_vma)
        return smap, tuple(all_ops[i] for i in pres)


@dataclass
class QSABlockSparseAttentionConfig(BaseOperationConfig):
    """Configuration for :class:`QSABlockSparseAttention`."""

    q_chunk_size: int = 64
    kv_token_chunk_size: int = 256
    __hash__ = hash_fn


class QSABlockSparseAttention(_QSABaseOp):
    """Differentiable QSA block-gathered sparse attention (Blackwell CuTe GPU + XLA fallback)."""

    _cfg_cls, _n_ops, _chunk_keys = QSABlockSparseAttentionConfig, 12, ("q_chunk_size", "kv_token_chunk_size")

    def __init__(self) -> None:
        super().__init__(op_id="qsa_block_sparse_attention")


_qsa_block_sparse_attention_executor = _make_qsa_executor("qsa-block-sparse-attention", QSABlockSparseAttentionConfig)


def qsa_block_sparse_attention(
    query: Float[Array, "batch q_len num_heads head_dim"],
    key: Float[Array, "batch kv_len num_kv_heads head_dim"],
    value: Float[Array, "batch kv_len num_kv_heads value_dim"],
    block_starts: Int[Array, "batch idx_heads q_len k_blocks"],
    selected_block_scores: Float[Array, "batch idx_heads q_len k_blocks"] | None = None,
    tail_indices: Int[Array, "batch idx_heads q_len tail_width"] | None = None,
    q_positions: Int[Array, "batch q_len"] | None = None,
    kv_positions: Int[Array, "batch kv_len"] | None = None,
    q_phys_indices: Int[Array, "batch q_len"] | None = None,
    key_valid: Bool[Array, "batch kv_len"] | None = None,
    q_segment_ids: Int[Array, "batch q_len"] | None = None,
    kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
    *,
    block_size: int,
    softmax_scale: float | None = None,
    causal: bool = True,
    softmax_dtype: jnp.dtype = jnp.float32,
    precision: jax.lax.PrecisionLike = None,
    q_chunk_size: int | None = None,
    kv_token_chunk_size: int | None = None,
    platform: _PlatformName | None = None,
    cfg: QSABlockSparseAttentionConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> Array:
    """Differentiable QSA block-gathered sparse attention with online float32 softmax."""
    ops = (query, key, value, block_starts, selected_block_scores, tail_indices, q_positions, kv_positions)
    ops += (q_phys_indices, key_valid, q_segment_ids, kv_segment_ids)
    kw = dict(block_size=block_size, softmax_scale=softmax_scale, causal=causal, softmax_dtype=softmax_dtype)
    kw |= dict(precision=precision, q_chunk_size=q_chunk_size, kv_token_chunk_size=kv_token_chunk_size)
    kw |= dict(platform=platform, cfg=cfg, mesh=mesh, in_specs=in_specs, out_specs=out_specs)
    return _call_qsa(_qsa_block_sparse_attention_executor, QSABlockSparseAttention(), ops, **kw)


__all__ = ("QSABlockSparseAttention", "QSABlockSparseAttentionConfig", "qsa_block_sparse_attention")
