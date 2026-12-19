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

"""Block-sparse DSA attention adapter and training helper over eJKernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from eformer.loggings import get_logger
from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
    sparse_selected_attention as ejkernel_sparse_selected_attention,  # noqa: F401
)
from jax.sharding import PartitionSpec
from jaxtyping import Array, Bool, Float
from spectrax import common_types

from easydel.infra.sequence_packing import pairwise_attention_mask_from_mask_info
from easydel.infra.sharding import mesh_axis_size

from .._operation_impl import run_mosaic_kernel
from ..runtime import resolve_operation
from ._common import force_native_runtime, make_ejkernel_op

logger = get_logger(__name__)

SparseSelectedAttn = make_ejkernel_op(
    "SparseSelectedAttn",
    "sparse_selected_attention",
    "ejkernel_sparse_selected_attention",
    module=__name__,
    pass_mesh_specs=True,
    doc="Cache-free block-sparse selected attention adapter over eJKernel.",
)


def sparse_selected_training_attention(
    *,
    query: Float[Array, "batch seq heads qk_dim"],
    key: Float[Array, "batch seq kv_heads qk_dim"],
    value: Float[Array, "batch seq kv_heads v_dim"],
    selection_mask: Bool[Array, "batch seq seq"],
    mask_info,
    softmax_scale: float,
    causal: bool,
    dtype: jnp.dtype | None = None,
    block_q: int = 512,
    block_k: int = 512,
    metadata=None,
) -> Float[Array, "batch seq heads v_dim"]:
    """Top-k selected attention over decompressed heads, differentiable and tile-skipping."""
    q_len, kv_len = query.shape[1], key.shape[1]
    mask = selection_mask.astype(bool)
    pairwise = pairwise_attention_mask_from_mask_info(mask_info, q_len, kv_len)
    if pairwise is not None:
        pairwise = pairwise.astype(bool)
        if pairwise.ndim == 4:
            pairwise = pairwise[:, 0]
        mask = mask & pairwise
    if dtype is not None:
        query, key, value = query.astype(dtype), key.astype(dtype), value.astype(dtype)

    base_config = getattr(metadata, "base_config", None) if metadata is not None else None
    op = resolve_operation(
        "sparse_selected_attention",
        base_config,
        runtime_dtype=dtype if dtype is not None else getattr(metadata, "runtime_dtype", None),
    )
    kw = dict(softmax_scale=float(softmax_scale), causal=bool(causal))
    if force_native_runtime() or jax.default_backend() != "tpu":
        return op(query, key, value, mask, block_q=int(block_q), block_k=int(block_k), platform="xla", **kw)

    def run_fallback(reason: str):
        logger.warning_once(f"sparse_selected_training_attention: {reason}; using the XLA implementation.")
        return op(query, key, value, mask, block_q=int(block_q), block_k=int(block_k), platform="xla", **kw)

    def specs():
        layout = _bthd_specs(metadata)
        if layout is None:
            return None
        q_spec, kv_spec, batch_axes = layout
        return (q_spec, kv_spec, kv_spec, PartitionSpec(batch_axes, None, None)), q_spec

    return run_mosaic_kernel(
        lambda q, k, v, m: op(q, k, v, m, platform="pallas", **kw),
        run_fallback,
        (query, key, value, mask),
        mesh=None if metadata is None else metadata.mesh,
        specs=specs,
    )


def _bthd_specs(metadata):
    try:
        rules = metadata.get_shardings(common_types.MODE_TRAIN, layout="bthd", qkv_mni_sharding=True)
    except Exception as err:
        logger.warning_once(f"sparse_selected_training_attention: could not resolve attention shardings ({err!r}).")
        return None
    mesh = metadata.mesh

    def eff(axes):
        return None if axes is None or mesh_axis_size(mesh, axes) == 1 else axes

    q = tuple(eff(a) for a in tuple(rules.query) + (None,) * (4 - len(tuple(rules.query))))
    k = tuple(eff(a) for a in tuple(rules.key) + (None,) * (4 - len(tuple(rules.key))))
    if q[1] is not None or q[3] is not None or k[1] is not None or k[3] is not None or q[0] != k[0] or q[2] != k[2]:
        return None
    return PartitionSpec(q[0], None, q[2], None), PartitionSpec(k[0], None, k[2], None), q[0]


def __getattr__(name: str):
    """Resolve historical ``AUTO_SPARSE_MIN_SEQ`` export lazily from ``easydel.layers.indexer``."""
    if name == "AUTO_SPARSE_MIN_SEQ":
        from easydel.layers.indexer import AUTO_SPARSE_MIN_SEQ

        return AUTO_SPARSE_MIN_SEQ
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def use_sparse_training_attention(
    layer, topk_indices, cache_view, mask_info, output_attentions: bool, sliding_window, seq_len: int | None = None
) -> bool:
    """Delegate sparse training policy while supporting legacy ``_softmax_aux`` hooks."""
    from easydel.layers.indexer import use_sparse_training_attention as layer_policy

    inputs = dict(
        topk_indices=topk_indices,
        cache_view=cache_view,
        mask_info=mask_info,
        output_attentions=output_attentions,
        sliding_window=sliding_window,
    )
    if not layer_policy(**inputs, softmax_aux=None, sparse_training=True):
        return False
    accessor = getattr(layer, "get_softmax_aux", None) or layer._softmax_aux
    softmax_aux = accessor()
    return layer_policy(
        **inputs,
        softmax_aux=softmax_aux,
        sparse_training=getattr(layer.config, "dsa_sparse_training", None) if softmax_aux is None else None,
        seq_len=seq_len,
    )


__all__ = [name for name in globals() if not name.startswith("_")] + ["AUTO_SPARSE_MIN_SEQ"]  # noqa: F822
