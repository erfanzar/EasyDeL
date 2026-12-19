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
"""BEMA reference-model update callback for DPO."""

from __future__ import annotations

import math
import typing as tp
from dataclasses import dataclass, field

import jax
from jax import numpy as jnp

from easydel.infra.base_state import EasyDeLState

from .._preference_base import copy_array_leaves, is_concrete_floating_array


@dataclass
class BEMACallback:
    """Maintain BEMA-smoothed graphstates for DPO reference updates."""

    update_freq: int = 400
    ema_power: float = 0.5
    bias_power: float = 0.2
    lag: int = 10
    update_after: int = 0
    multiplier: float = 1.0
    min_ema_multiplier: float = 0.0
    update_ref_model: bool = False
    ref_model_update_freq: int = 400
    ref_model_update_after: int = 0

    _theta0_graphstate: tp.Any = field(default=None, init=False, repr=False)
    _ema_graphstate: tp.Any = field(default=None, init=False, repr=False)
    _bema_graphstate: tp.Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.update_freq, bool) or self.update_freq <= 0:
            raise ValueError("`update_freq` must be positive.")
        if isinstance(self.ref_model_update_freq, bool) or self.ref_model_update_freq <= 0:
            raise ValueError("`ref_model_update_freq` must be positive.")
        if (
            isinstance(self.update_after, bool)
            or self.update_after < 0
            or isinstance(self.ref_model_update_after, bool)
            or self.ref_model_update_after < 0
        ):
            raise ValueError("BEMA update-after steps must be non-negative.")
        if isinstance(self.lag, bool) or self.lag < 0:
            raise ValueError("`lag` must be non-negative.")
        for name in ("multiplier", "ema_power", "bias_power"):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(float(val)) or val < 0.0:
                raise ValueError(f"`{name}` must be finite and non-negative.")
        if (
            isinstance(self.min_ema_multiplier, bool)
            or not math.isfinite(float(self.min_ema_multiplier))
            or not (0.0 <= float(self.min_ema_multiplier) <= 1.0)
        ):
            raise ValueError("`min_ema_multiplier` must be finite and in [0.0, 1.0].")
        if self.lag == 0 and self.multiplier == 0.0:
            raise ValueError("`lag` and `multiplier` cannot both be zero.")

    def _ema_beta(self, step: int) -> float:
        base = float(self.lag) + float(self.multiplier) * max(int(step), 0)
        beta = 1.0 if base <= 0.0 else float(base ** (-float(self.ema_power)))
        return float(min(max(beta, float(self.min_ema_multiplier)), 1.0))

    def _bema_alpha(self, step: int) -> float:
        base = float(self.lag) + float(self.multiplier) * max(int(step), 0)
        alpha = 1.0 if base <= 0.0 else float(base ** (-float(self.bias_power)))
        return float(min(max(alpha, 0.0), 1.0))

    @staticmethod
    def _is_floating_array(leaf: object) -> bool:
        return is_concrete_floating_array(leaf)

    @staticmethod
    def _copy_graphstate(graphstate: tp.Any) -> tp.Any:
        return copy_array_leaves(graphstate)

    def update_graphstate(self, graphstate: tp.Any, step: int) -> tp.Any | None:
        """Update and return the BEMA graphstate for a policy pytree."""
        if step < self.update_after:
            return None
        if self._theta0_graphstate is None or step == self.update_after:
            copied = self._copy_graphstate(graphstate)
            self._theta0_graphstate = copied
            self._ema_graphstate = self._copy_graphstate(graphstate)
            self._bema_graphstate = copied
            return self._bema_graphstate
        if (step - self.update_after) % self.update_freq != 0:
            return self._bema_graphstate

        beta = self._ema_beta(step)
        alpha = self._bema_alpha(step)

        def _update_ema(current: object, ema: object) -> object:
            if not self._is_floating_array(current):
                return current
            dtype = jnp.promote_types(current.dtype, jnp.float32)
            b = jnp.asarray(beta, dtype=dtype)
            return ((jnp.asarray(1.0, dtype=dtype) - b) * ema.astype(dtype) + b * current.astype(dtype)).astype(
                current.dtype
            )

        def _update_bema(current: object, theta0: object, ema: object) -> object:
            if not self._is_floating_array(current):
                return current
            dtype = jnp.promote_types(current.dtype, jnp.float32)
            a = jnp.asarray(alpha, dtype=dtype)
            return (ema.astype(dtype) + a * (current.astype(dtype) - theta0.astype(dtype))).astype(current.dtype)

        self._ema_graphstate = jax.tree_util.tree_map(_update_ema, graphstate, self._ema_graphstate)
        self._bema_graphstate = jax.tree_util.tree_map(
            _update_bema, graphstate, self._theta0_graphstate, self._ema_graphstate
        )
        return self._bema_graphstate

    def update_reference_state(
        self, policy_state: EasyDeLState, reference_state: EasyDeLState, step: int
    ) -> EasyDeLState:
        """Return ``reference_state`` with BEMA-smoothed policy weights when due."""
        bema_graphstate = self.update_graphstate(policy_state.graphstate, step)
        if (
            not self.update_ref_model
            or bema_graphstate is None
            or step < self.ref_model_update_after
            or (step - self.ref_model_update_after) % self.ref_model_update_freq != 0
        ):
            return reference_state
        return reference_state.replace(graphstate=bema_graphstate)

    def on_step_end(self, *args: tp.Any, **kwargs: tp.Any) -> None:
        del args, kwargs


BEMAConfig = BEMACallback
