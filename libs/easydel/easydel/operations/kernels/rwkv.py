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

"""RWKV-4, RWKV-6, and RWKV-7 recurrent attention operation adapters over eJKernel."""

from __future__ import annotations

from ejkernel.modules.operations import (  # pyright: ignore[reportMissingTypeStubs]
    rwkv4 as ejkernel_rwkv4,  # noqa: F401
)
from ejkernel.modules.operations import (
    rwkv6 as ejkernel_rwkv6,  # noqa: F401
)
from ejkernel.modules.operations import (
    rwkv7 as ejkernel_rwkv7,  # noqa: F401
)

from ._common import make_ejkernel_op

__all__ = ("RWKV4Op", "RWKV6Op", "RWKV7Op")

RWKV4Op = make_ejkernel_op("RWKV4Op", "rwkv4", "ejkernel_rwkv4", module=__name__, cache_mode="recurrent")
RWKV6Op = make_ejkernel_op("RWKV6Op", "rwkv6", "ejkernel_rwkv6", module=__name__, cache_mode="recurrent")
RWKV7Op = make_ejkernel_op("RWKV7Op", "rwkv7", "ejkernel_rwkv7", module=__name__, cache_mode="recurrent")
