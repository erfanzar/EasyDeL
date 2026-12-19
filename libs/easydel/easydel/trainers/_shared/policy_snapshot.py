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
"""Frozen policy copies shared by online-RL and preference trainers."""

from __future__ import annotations

import typing as tp

import jax

from easydel.infra.base_state import EasyDeLState
from easydel.utils.helpers import get_logger

logger = get_logger(__name__)


def _copy_leaf(value: tp.Any) -> tp.Any:
    return value.copy() if isinstance(value, jax.Array) else value


def polyak_update_reference_graphstate(
    reference_graphstate: tp.Any, policy_graphstate: tp.Any, *, alpha: float
) -> tp.Any:
    """Mix live policy parameters into a frozen reference graphstate via ``alpha * policy + (1 - alpha) * reference``."""
    if alpha >= 1.0:
        return jax.tree_util.tree_map(_copy_leaf, policy_graphstate)
    return jax.tree_util.tree_map(lambda p, r: alpha * p + (1.0 - alpha) * r, policy_graphstate, reference_graphstate)


def drop_optimizer_state(state: tp.Any) -> tp.Any:
    """Return a frozen state without its optimizer transform or slots."""
    if not isinstance(state, EasyDeLState) or (state.tx is None and state.opt_state is None):
        return state
    return state.replace(tx=None, opt_state=None)


def copy_frozen_policy(state: EasyDeLState, *, cache_scope_key: str | None = None) -> EasyDeLState:
    """Copy a state's parameters and buffers into a new inference-only state without optimizer slots."""
    return state.replace(
        step=_copy_leaf(state.step),
        graphstate=jax.tree_util.tree_map(_copy_leaf, state.graphstate),
        graphother=jax.tree_util.tree_map(_copy_leaf, state.graphother),
        tx=None,
        opt_state=None,
        **({} if cache_scope_key is None else {"esurge_cache_scope_key": cache_scope_key}),
    )


class OwnedPolicySnapshot:
    """A params-only policy copy whose device buffers this object owns and explicitly releases."""

    __slots__ = ("_released", "_state", "nbytes", "policy_step")

    def __init__(self, state: EasyDeLState, policy_step: int) -> None:
        self._state = state
        self._released = False
        self.policy_step = int(policy_step)
        self.nbytes = sum(leaf.nbytes for leaf in jax.tree_util.tree_leaves(state) if isinstance(leaf, jax.Array))

    @classmethod
    def from_training_state(
        cls, state: EasyDeLState, *, policy_step: int, cache_scope_key: str | None = None
    ) -> OwnedPolicySnapshot:
        """Copy a training state into an inference-only snapshot."""
        return cls(jax.block_until_ready(copy_frozen_policy(state, cache_scope_key=cache_scope_key)), policy_step)

    @property
    def released(self) -> bool:
        return self._released

    @property
    def state(self) -> EasyDeLState:
        if self._released:
            raise RuntimeError(
                f"policy snapshot from step {self.policy_step} was released; "
                "take a new snapshot before submitting another rollout"
            )
        return self._state

    def release(self) -> int:
        """Delete the device buffers this snapshot owns (idempotent)."""
        if self._released:
            return 0
        self._released = True
        released = 0
        for leaf in jax.tree_util.tree_leaves(self._state):
            if not isinstance(leaf, jax.Array) or leaf.is_deleted():
                continue
            try:
                released += leaf.nbytes
                leaf.delete()
            except Exception:  # pragma: no cover
                logger.debug("Failed to release a policy-snapshot buffer", exc_info=True)
        self._state = None  # pyright: ignore[reportAttributeAccessIssue]
        return released

    def __repr__(self) -> str:
        return f"{type(self).__name__}(policy_step={self.policy_step}, gib={self.nbytes / 1024**3:.2f}, released={self._released})"


__all__ = (
    "OwnedPolicySnapshot",
    "copy_frozen_policy",
    "drop_optimizer_state",
    "polyak_update_reference_graphstate",
)
