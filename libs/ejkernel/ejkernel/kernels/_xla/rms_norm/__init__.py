# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""XLA reference implementations for ``rms_norm`` and ``rms_norm_gated``."""

from ._interface import rms_norm, rms_norm_gated

__all__ = ("rms_norm", "rms_norm_gated")
