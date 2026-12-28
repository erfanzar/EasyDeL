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

"""TileLang GPU backend for packed-inference ragged Gated Delta Rule (GDN) v2.

Exposes :func:`ragged_gated_delta_rule_v2`, which fuses mixed-QKV unpacking,
optional SiLU, GQA head expansion, beta/decay gate computation, distribution
and initial-state masking, and dispatches to the WY-chunked Tensor-Core prefill
and ``Dv``-tiled direct decode TileLang kernels.
"""

from ._interface import ragged_gated_delta_rule_v2

__all__ = ["ragged_gated_delta_rule_v2"]
