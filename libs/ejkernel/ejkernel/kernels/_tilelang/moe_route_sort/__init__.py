# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""TileLang GPU backend for deterministic zero-atomic MoE route sorting."""

from ._interface import moe_route_sort, moe_route_sort_tilelang

__all__ = ("moe_route_sort", "moe_route_sort_tilelang")
