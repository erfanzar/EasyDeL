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

"""Mode-bound :class:`OperationExecutor` wrapper for prefill/decode dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from easydel.operations.requirements import ExecutionMode, OperationRequirements

if TYPE_CHECKING:
    from easydel.operations._base_operation import BaseOperation

__all__ = ["OperationExecutor"]


def _op_requirements(op: BaseOperation, mode: ExecutionMode) -> OperationRequirements:
    if hasattr(op, "get_instance_requirements"):
        return op.get_instance_requirements(mode)
    return op.get_requirements(mode)


@dataclass
class OperationExecutor:
    """Mode-bound bundle of attention operations with prefill/decode/mixin fallback."""

    prefill_impl: BaseOperation | None = None
    decode_impl: BaseOperation | None = None
    mixin_impl: BaseOperation | None = None

    @property
    def prefill_operation(self) -> BaseOperation | None:
        return self.prefill_impl if self.prefill_impl is not None else self.mixin_impl

    @property
    def decode_operation(self) -> BaseOperation | None:
        if self.decode_impl is not None:
            return self.decode_impl
        return self.prefill_operation

    def get_operation(self, mode: ExecutionMode) -> BaseOperation | None:
        """Resolve the operation servicing ``mode`` (``MIXED`` delegates to prefill)."""
        return self.decode_operation if mode == ExecutionMode.DECODE else self.prefill_operation

    def get_requirements(self, mode: ExecutionMode = ExecutionMode.MIXED) -> OperationRequirements:
        """Resolve requirements for the operation servicing ``mode``."""
        op = self.get_operation(mode)
        return _op_requirements(op, mode) if op is not None else OperationRequirements.default()

    def get_combined_requirements(self) -> OperationRequirements:
        """Merge prefill and decode requirements (union metadata, intersect cache support)."""
        prefill_op, decode_op = self.prefill_operation, self.decode_operation
        prefill_reqs = _op_requirements(prefill_op, ExecutionMode.PREFILL) if prefill_op is not None else None
        decode_reqs = _op_requirements(decode_op, ExecutionMode.DECODE) if decode_op is not None else None
        if prefill_reqs is None and decode_reqs is None:
            return OperationRequirements.default()
        if prefill_reqs is None:
            return decode_reqs
        if decode_reqs is None:
            return prefill_reqs
        return prefill_reqs | decode_reqs

    @property
    def requires_cache(self) -> bool:
        return self.get_combined_requirements().cache.requires_cache

    @property
    def has_separate_decode(self) -> bool:
        return (
            self.decode_impl is not None and self.prefill_impl is not None and self.decode_impl is not self.prefill_impl
        )

    @property
    def is_valid(self) -> bool:
        return self.prefill_impl is not None or self.decode_impl is not None or self.mixin_impl is not None

    def get_operation_name(self, mode: ExecutionMode = ExecutionMode.MIXED) -> str | None:
        """Return the primary registered name of the operation servicing ``mode``."""
        op = self.get_operation(mode)
        if op is None:
            return None
        name = op.get_impl_name()
        return name[0] if isinstance(name, tuple) else name

    @classmethod
    def from_flexible_attention(cls, flex_attn) -> OperationExecutor:
        """Construct an executor from a ``FlexibleAttentionModule`` instance."""
        return cls(prefill_impl=getattr(flex_attn, "impl", None), decode_impl=getattr(flex_attn, "impl_decode", None))

    @classmethod
    def from_operations(
        cls,
        prefill: BaseOperation | None = None,
        decode: BaseOperation | None = None,
        mixin: BaseOperation | None = None,
    ) -> OperationExecutor:
        """Construct an executor directly from operation instances."""
        return cls(prefill_impl=prefill, decode_impl=decode, mixin_impl=mixin)
