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
"""Trainer callback wrapper around EasyDeL's native pytree merge."""

from __future__ import annotations

import typing as tp

import jax

from ._fn import _as_graphstate, merge_pytrees
from .merge_config import MergeConfig


class MergeModelCallback:
    """Callback that merges policy and target states at save or train-end hooks."""

    def __init__(
        self,
        merge_config: MergeConfig | None = None,
        merge_at_every_checkpoint: bool = False,
        push_to_hub: bool = False,
        hub_model_id: str | None = None,
        publish_fn: tp.Callable[[object], object] | None = None,
        target_state: object | None = None,
    ) -> None:
        self.merge_config = merge_config or MergeConfig()
        self.merge_at_every_checkpoint = bool(merge_at_every_checkpoint)
        self.push_to_hub = bool(push_to_hub)
        self.hub_model_id = hub_model_id
        self.publish_fn = publish_fn
        self.target_state = target_state
        self.last_merged_state = None

    def merge_states(self, policy_state: object, target_state: object) -> object:
        """Merge two states or raw pytrees using this callback's config."""
        return merge_pytrees(_as_graphstate(policy_state), _as_graphstate(target_state), self.merge_config)

    def _merge_and_publish(self, policy_state, target_state, **kwargs) -> None:
        self.last_merged_state = self.merge_states(policy_state, target_state)
        if not self.push_to_hub:
            return
        if self.publish_fn is not None:
            self.publish_fn(self.last_merged_state)
            return
        repo_id = kwargs.get("hub_model_id") or self.hub_model_id
        if repo_id is None:
            raise ValueError("Merge publishing requires `hub_model_id` or `publish_fn`.")
        merge = getattr(policy_state, "merge", None)
        if not callable(merge):
            raise TypeError("Publishing raw pytrees requires `publish_fn`; otherwise pass an EasyDeLState.")
        model = merge(tree=self.last_merged_state)
        if jax.process_index() == 0:
            model.push_to_hub(repo_id=repo_id, **(kwargs.get("hub_kwargs") or {}))

    def _maybe_trigger(self, active: bool, kwargs: dict[str, tp.Any]) -> None:
        if not active:
            return
        policy_state = kwargs.get("policy_state")
        if policy_state is None:
            policy_state = kwargs.get("state")
        target_state = kwargs.get("target_state")
        if target_state is None:
            target_state = self.target_state
        if policy_state is not None and target_state is not None:
            self._merge_and_publish(
                policy_state,
                target_state,
                hub_model_id=kwargs.get("hub_model_id"),
                hub_kwargs=kwargs.get("hub_kwargs") or {},
            )

    def on_save(self, *args: tp.Any, **kwargs: tp.Any) -> None:
        """Merge on checkpoint save when ``merge_at_every_checkpoint`` is enabled."""
        del args
        self._maybe_trigger(self.merge_at_every_checkpoint, kwargs)

    def on_train_end(self, *args: tp.Any, **kwargs: tp.Any) -> None:
        """Merge at training end when ``merge_at_every_checkpoint`` is disabled."""
        del args
        self._maybe_trigger(not self.merge_at_every_checkpoint, kwargs)
