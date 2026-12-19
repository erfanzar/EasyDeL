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

"""Lightning Attention operation adapter over eJKernel ``lightning_attention``."""

from __future__ import annotations

from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
    lightning_attention as ejkernel_lightning_attention,  # noqa: F401
)

from ._common import make_ejkernel_op

__all__ = ("LightningAttnOp",)

LightningAttnOp = make_ejkernel_op(
    "LightningAttnOp",
    ("lightning_attention", "lightning_attn"),
    "ejkernel_lightning_attention",
    module=__name__,
    cache_mode="recurrent",
    pass_mesh_specs=True,
)
