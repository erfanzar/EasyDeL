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

"""Value head model wrapper for PPO training."""

from __future__ import annotations

import typing as tp

import jax
import spectrax as spx

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.layers import ParallelLinear


def _infer_hidden_size(config) -> int:
    """Infer embedding/hidden dimension from common model config attributes."""
    for name in ("hidden_size", "n_embd", "d_model", "model_dim", "dim", "embed_dim"):
        val = getattr(config, name, None)
        if isinstance(val, int) and val > 0:
            return val
    raise ValueError(
        "Unable to infer hidden size from config. Expected one of: "
        "`hidden_size`, `n_embd`, `d_model`, `model_dim`, `dim`, `embed_dim`."
    )


def _esurge_method_delegate(name: str):
    """Create a method delegating ``name`` to ``self.model`` after syncing eSurge cache scope."""

    def _delegate(self, *args, **kwargs):  # pragma: no cover
        CausalLMWithValueHead._maybe_sync_esurge_cache_scope(self)
        return getattr(self.model, name)(*args, **kwargs)

    _delegate.__name__ = name
    _delegate.__qualname__ = f"CausalLMWithValueHead.{name}"
    return _delegate


def _esurge_property_delegate(name: str):
    """Create a property delegating ``name`` to ``self.model`` after syncing eSurge cache scope."""

    def _getter(self):  # pragma: no cover
        CausalLMWithValueHead._maybe_sync_esurge_cache_scope(self)
        return getattr(self.model, name)

    _getter.__name__ = name
    return property(_getter)


class CausalLMWithValueHead(EasyDeLBaseModule):
    """Causal LM augmented with a zero-initialized scalar value head for PPO."""

    config_class: tp.Any = None
    base_model_prefix: str = "model"

    def __init__(self, base_model: EasyDeLBaseModule, *, rngs: spx.Rngs | None = None):
        """Wrap ``base_model`` with a bias-free ``hidden_size -> 1`` value head."""
        self.config_class = getattr(base_model, "config_class", None)
        super().__init__(
            config=base_model.config,
            dtype=base_model.dtype,
            param_dtype=base_model.param_dtype,
            precision=base_model.precision,
            rngs=rngs or base_model.rngs,
        )
        self.model = base_model
        self.value_head = ParallelLinear(
            _infer_hidden_size(base_model.config),
            1,
            use_bias=False,
            dtype=base_model.dtype,
            param_dtype=base_model.param_dtype,
            precision=base_model.precision,
            kernel_init=jax.nn.initializers.zeros,
            rngs=self.rngs,
        )

    def forward(self, *args, **kwargs):
        """Delegate forward pass to ``self.model``."""
        return self.model(*args, **kwargs)

    def generate(self, *args, **kwargs):
        """Delegate generation to ``self.model``."""
        return self.model.generate(*args, **kwargs)

    def flops_per_token(self, *args, **kwargs):
        """Delegate FLOPs-per-token estimation to ``self.model``."""
        return self.model.flops_per_token(*args, **kwargs)

    def _sync_esurge_cache_scope(self) -> str:
        """Synchronize ``_esurge_cache_scope_key`` between wrapper and ``self.model``."""
        scope = getattr(self, "_esurge_cache_scope_key", None) or getattr(self.model, "_esurge_cache_scope_key", None)
        if scope is None:
            scope = super()._esurge_cache_scope()
        for target in (self, self.model):
            if getattr(target, "_esurge_cache_scope_key", None) != scope:
                object.__setattr__(target, "_esurge_cache_scope_key", scope)
        return scope

    def _esurge_cache_scope(self) -> str:
        return self._sync_esurge_cache_scope()

    @staticmethod
    def _maybe_sync_esurge_cache_scope(wrapper: tp.Any) -> None:
        sync = getattr(wrapper, "_sync_esurge_cache_scope", None)
        if callable(sync):
            sync()

    esurge_graphdef = _esurge_property_delegate("esurge_graphdef")
    esurge_compatible_model = _esurge_property_delegate("esurge_compatible_model")
    get_esurge_graphdef = _esurge_method_delegate("get_esurge_graphdef")
    get_esurge_compatible_model = _esurge_method_delegate("get_esurge_compatible_model")
    get_esurge = _esurge_method_delegate("get_esurge")
    get_relevant_esurge = _esurge_method_delegate("get_relevant_esurge")
    esurge_generate = _esurge_method_delegate("esurge_generate")
    _call_esurge_engine = _esurge_method_delegate("_call_esurge_engine")
    pause_esurge = _esurge_method_delegate("pause_esurge")
    resume_esurge = _esurge_method_delegate("resume_esurge")
    list_esurge_engines = _esurge_method_delegate("list_esurge_engines")
