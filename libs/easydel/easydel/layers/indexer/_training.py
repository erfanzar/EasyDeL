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

"""Shared policy for selecting sparse indexer training attention."""

from __future__ import annotations

import typing as tp

import jax
from jax import numpy as jnp

AUTO_SPARSE_MIN_SEQ = 8192

__all__ = ("AUTO_SPARSE_MIN_SEQ", "pool_bitmap_tail_error", "resolve_dsa_pool_kernel", "use_sparse_training_attention")


def resolve_dsa_pool_kernel(setting: str | None, kpool: int, *, latent_dim: int, latent_dtype: tp.Any) -> str:
    """Resolve ``EasyDeLBaseConfig.dsa_pool_kernel`` (``None`` -> ``"gather"`` on TPU where eligible, else ``"bitmap"``)."""
    if setting is not None:
        return setting
    gather_runs = (
        int(kpool) % 2 == 0
        and int(latent_dim) % 128 == 0
        and jnp.dtype(latent_dtype).itemsize in (2, 4)
        and jax.default_backend() == "tpu"
    )
    return "gather" if gather_runs else "bitmap"


def pool_bitmap_tail_error(kpool: int, select_tail: bool) -> str | None:
    """Return an error string if ``dsa_pool_kernel="bitmap"`` cannot carry ``kpool - 1`` tail keys, else ``None``."""
    from ejkernel.modules import DSA_SPARSE_MAX_TAIL_KEYS  # pyright: ignore[reportMissingTypeStubs]

    tails = kpool - 1 if select_tail else 0
    if tails <= DSA_SPARSE_MAX_TAIL_KEYS:
        return None
    return (
        f"dsa_pool_kernel='bitmap' takes at most {DSA_SPARSE_MAX_TAIL_KEYS} always-selected tail keys per query, "
        f"but pools of {kpool} tokens with the incomplete pool always selected give {tails}. Use "
        f"dsa_pool_kernel='gather' or a pool size <= {DSA_SPARSE_MAX_TAIL_KEYS + 1}."
    )


def use_sparse_training_attention(
    *,
    topk_indices: tp.Any,
    cache_view: tp.Any,
    mask_info: tp.Any,
    output_attentions: bool,
    sliding_window: tp.Any,
    softmax_aux: tp.Any,
    sparse_training: bool | None = None,
    seq_len: int | None = None,
    backend: str | None = None,
) -> bool:
    """Choose sparse training attention only when all requested features are supported and policy permits."""
    eligible = (
        topk_indices is not None
        and cache_view is None
        and mask_info is not None
        and not output_attentions
        and sliding_window is None
        and softmax_aux is None
    )
    if not eligible:
        return False
    if sparse_training is not None:
        return bool(sparse_training)
    if seq_len is None or int(seq_len) < AUTO_SPARSE_MIN_SEQ:
        return False
    return (jax.default_backend() if backend is None else backend) == "tpu"
