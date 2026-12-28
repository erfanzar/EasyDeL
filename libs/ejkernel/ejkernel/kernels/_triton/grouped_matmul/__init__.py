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

"""Opt-in Triton GPU backend for tile-scheduled grouped matrix multiplication."""

from ._interface import grouped_matmul
from ._triton_impl_fwd import grouped_matmul_dual_gated_triton_fwd

__all__ = ("grouped_matmul", "grouped_matmul_dual_gated_triton_fwd")
