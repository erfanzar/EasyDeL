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

"""Engram: gated n-gram hash memory, host hashing, fp8 loader, and model mixin."""

from ._hashing import (
    DEAD,
    EngramHasher,
    EngramHashState,
    EngramWindowHasher,
    build_engram_token_map,
    engram_bucket_primes,
    engram_table_rows,
)
from ._layer import FP8_SCALE_BLOCK, GatedEngram, GatedEngramConfig, engram_table_padded_rows
from ._loader import (
    ENGRAM_TABLE_KEY_RE,
    EngramTensorRef,
    engram_table_checkpoint_keys,
    load_engram_tables,
    read_engram_rows,
    scan_engram_tensors,
)
from ._model import EngramModelMixin, EngramSideInputProvider, find_engram_modules

__all__ = (
    "DEAD",
    "ENGRAM_TABLE_KEY_RE",
    "FP8_SCALE_BLOCK",
    "EngramHashState",
    "EngramHasher",
    "EngramModelMixin",
    "EngramSideInputProvider",
    "EngramTensorRef",
    "EngramWindowHasher",
    "GatedEngram",
    "GatedEngramConfig",
    "build_engram_token_map",
    "engram_bucket_primes",
    "engram_table_checkpoint_keys",
    "engram_table_padded_rows",
    "engram_table_rows",
    "find_engram_modules",
    "load_engram_tables",
    "read_engram_rows",
    "scan_engram_tensors",
)
