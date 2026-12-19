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

"""Paged pool top-k selection adapter over eJKernel ``paged_pool_topk``."""

from __future__ import annotations

from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
    paged_pool_topk as ejkernel_paged_pool_topk,  # noqa: F401
)

from ._common import make_ejkernel_op

__all__ = ("PagedPoolTopKOp",)

PagedPoolTopKOp = make_ejkernel_op(
    "PagedPoolTopKOp", "paged_pool_topk", "ejkernel_paged_pool_topk", module=__name__, pass_mesh_specs=True
)
