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

"""Mean-pooling operation adapter over eJKernel ``mean_pooling``."""

from __future__ import annotations

from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
    mean_pooling as ejkernel_mean_pooling,  # noqa: F401
)

from ._common import make_ejkernel_op

__all__ = ("MeanPoolingOp",)

MeanPoolingOp = make_ejkernel_op("MeanPoolingOp", "mean_pooling", "ejkernel_mean_pooling", module=__name__)
