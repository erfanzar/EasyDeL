# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""XLA reference implementations for gated residual hyper-connections."""

from ._interface import gated_residual_inject, gated_residual_inject_rms_norm, gated_residual_mix_mean

__all__ = ("gated_residual_inject", "gated_residual_inject_rms_norm", "gated_residual_mix_mean")
