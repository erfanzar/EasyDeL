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

"""EasyDeL Evaluation Suite: frontier API benchmarks, Harbor agentic runner, and lm-eval adapter."""

from __future__ import annotations

import typing as tp

from . import api_benchmarks, benchmark_registry, eval_tracker, harbor_eval

if tp.TYPE_CHECKING:
    from .esurge_eval import eSurgeLMEvalAdapter

_EAGER_MODULES = (api_benchmarks, benchmark_registry, eval_tracker, harbor_eval)
_EXPORTED: list[str] = ["eSurgeLMEvalAdapter"]
for _mod in _EAGER_MODULES:
    for _sym in _mod.__all__:
        if not _sym.startswith("_"):
            globals()[_sym] = getattr(_mod, _sym)
            _EXPORTED.append(_sym)

__all__ = tuple(sorted(_EXPORTED))


def __getattr__(name: str) -> tp.Any:
    """Lazily expose :class:`eSurgeLMEvalAdapter` without eagerly importing JAX."""
    if name == "eSurgeLMEvalAdapter":
        from .esurge_eval import eSurgeLMEvalAdapter

        globals()["eSurgeLMEvalAdapter"] = eSurgeLMEvalAdapter
        return eSurgeLMEvalAdapter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
