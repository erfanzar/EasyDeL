# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""XLA backend for MoE route sorting."""

from ._interface import moe_route_sort, moe_route_sort_xla

__all__ = ("moe_route_sort", "moe_route_sort_xla")
