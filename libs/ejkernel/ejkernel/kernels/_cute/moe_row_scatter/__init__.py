# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""CUTLASS CuTe DSL Blackwell SM100/SM103 backend for ``moe_row_scatter``."""

from ._interface import moe_row_scatter, moe_row_scatter_cute, moe_row_scatter_cute_unsupported_reason
from ._sm100_scatter import (
    get_cute_moe_row_scatter_dot_ffi,
    get_cute_moe_row_scatter_ffi,
    resolve_cute_scatter_dot_tiling,
    resolve_cute_scatter_tiling,
)

__all__ = (
    "get_cute_moe_row_scatter_dot_ffi",
    "get_cute_moe_row_scatter_ffi",
    "moe_row_scatter",
    "moe_row_scatter_cute",
    "moe_row_scatter_cute_unsupported_reason",
    "resolve_cute_scatter_dot_tiling",
    "resolve_cute_scatter_tiling",
)
