# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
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

"""XLA registry entry (priority 0 fallback) for MoE route sorting."""

from __future__ import annotations

from jaxtyping import Array, Int

from ..._registry import Backend, Platform, kernel_registry
from ._xla_impl_fwd import moe_route_sort_xla


@kernel_registry.register("moe_route_sort", Platform.XLA, Backend.ANY)
def moe_route_sort(
    sort_keys: Int[Array, "pairs"],
    num_experts: int,
) -> tuple[Int[Array, "pairs"], Int[Array, "pairs"], Int[Array, "num_experts"]]:
    """Stable route sort, inverse permutation, and expert histogram via JAX/XLA.

    Keys outside ``[0, num_experts)`` are assigned to sentinel bucket
    ``num_experts`` (sorted stably after valid experts and excluded from
    ``group_sizes``).

    Args:
        sort_keys: 1-D integer routing keys of shape ``[pairs]``.
        num_experts: Positive number of valid expert buckets.

    Returns:
        Tuple ``(order, positions, group_sizes)``, all ``int32``.
    """
    return moe_route_sort_xla(sort_keys, num_experts)


__all__ = ("moe_route_sort",)
