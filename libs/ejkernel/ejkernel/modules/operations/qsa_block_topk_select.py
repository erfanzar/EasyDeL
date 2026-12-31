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

"""Public operation wrapper for differentiable QSA block top-k selection."""

from __future__ import annotations

from dataclasses import dataclass

import jax
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Bool, Float, Int

from ejkernel.callib import hash_fn

from .configs import BaseOperationConfig
from .qsa_block_sparse_attention import _call_qsa, _make_qsa_executor, _PlatformName, _QSABaseOp


@dataclass
class QSABlockTopKSelectConfig(BaseOperationConfig):
    """Configuration for :class:`QSABlockTopKSelect`."""

    q_chunk_size: int = 64
    __hash__ = hash_fn


class QSABlockTopKSelect(_QSABaseOp):
    """Differentiable QSA block top-k selection (Blackwell CuTe GPU + XLA fallback)."""

    _cfg_cls, _n_ops, _pair_out = QSABlockTopKSelectConfig, 8, True

    def __init__(self) -> None:
        super().__init__(op_id="qsa_block_topk_select")


_qsa_block_topk_select_executor = _make_qsa_executor("qsa-block-topk-select", QSABlockTopKSelectConfig)


def qsa_block_topk_select(
    q_roped: Float[Array, "batch q_len num_heads head_dim"],
    block_keys: Float[Array, "batch num_blocks head_dim"],
    complete: Bool[Array, "batch num_blocks"],
    block_end: Int[Array, "batch num_blocks"],
    q_idx: Int[Array, "batch q_len"],
    q_valid: Bool[Array, "batch q_len"],
    block_seg: Int[Array, "batch num_blocks"] | None = None,
    q_seg: Int[Array, "batch q_len"] | None = None,
    *,
    k_pick: int,
    sm_scale: float | None = None,
    precision: jax.lax.PrecisionLike = None,
    q_chunk_size: int | None = None,
    platform: _PlatformName | None = None,
    cfg: QSABlockTopKSelectConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec, ...] | None = None,
    out_specs: tuple[PartitionSpec, PartitionSpec] | PartitionSpec | None = None,
) -> tuple[Array, Array]:
    """Select top-``k_pick`` QSA blocks and return differentiable float32 selected scores."""
    ops = (q_roped, block_keys, complete, block_end, q_idx, q_valid, block_seg, q_seg)
    kw = {"k_pick": k_pick, "sm_scale": sm_scale, "precision": precision, "q_chunk_size": q_chunk_size}
    kw |= {"platform": platform, "cfg": cfg, "mesh": mesh, "in_specs": in_specs, "out_specs": out_specs}
    return _call_qsa(_qsa_block_topk_select_executor, QSABlockTopKSelect(), ops, **kw)


__all__ = ("QSABlockTopKSelect", "QSABlockTopKSelectConfig", "qsa_block_topk_select")
