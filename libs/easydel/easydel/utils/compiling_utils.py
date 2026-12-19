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

"""EasyDeL-facing re-exports of ejkernel ``callib`` compilation and hashing utilities."""

from __future__ import annotations

import typing as tp

from ejkernel.callib import (  # pyright: ignore[reportMissingTypeStubs]
    COMPILED_CACHE,
    COMPILED_FILE_NAME,
    ECACHE_COMPILES,
    RECOMPILE_FORCE,
    ejit,
    get_hash_of_lowering,
    get_safe_hash_int,
    hash_fn,
    load_cached_functions,
    load_compiled_fn,
    save_compiled_fn,
)

if tp.TYPE_CHECKING:
    from pathlib import Path

    CACHE_DIR: Path
    COMPILE_FUNC_DIR: Path


def __getattr__(name: str) -> Path:
    """Lazily resolve ``CACHE_DIR`` and ``COMPILE_FUNC_DIR`` compatibility attributes."""
    if name == "CACHE_DIR":
        from .helpers import get_cache_dir

        return get_cache_dir()
    if name == "COMPILE_FUNC_DIR":
        from ejkernel.callib import get_effective_compile_dir

        return get_effective_compile_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include lazily resolved compatibility attributes in module discovery."""
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "CACHE_DIR",
    "COMPILED_CACHE",
    "COMPILED_FILE_NAME",
    "COMPILE_FUNC_DIR",
    "ECACHE_COMPILES",
    "RECOMPILE_FORCE",
    "ejit",
    "get_hash_of_lowering",
    "get_safe_hash_int",
    "hash_fn",
    "load_cached_functions",
    "load_compiled_fn",
    "save_compiled_fn",
]
