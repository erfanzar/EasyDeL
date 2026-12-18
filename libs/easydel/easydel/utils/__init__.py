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

"""Foundational EasyDeL utilities (timing, registries, lazy imports, traversals, conversion)."""

from eformer.paths import ePath, ePathLike

from . import analyze_memory, compiling_utils, traversals
from .compiling_utils import ejit, load_cached_functions, load_compiled_fn, save_compiled_fn
from .helpers import Timer, Timers, capture_time, check_bool_flag, get_cache_dir, is_remote_path
from .inference_mode import is_inference_mode, set_inference_mode
from .lazy_import import LazyModule, is_package_available
from .parameters_transformation import ModelConverter, StateDictConverter, TensorConverter
from .registery import Registry
from .tokenizer_utils import COMPAT_TOKENIZER_SUBFOLDERS, load_tokenizer

__all__ = (
    "COMPAT_TOKENIZER_SUBFOLDERS",
    "LazyModule",
    "ModelConverter",
    "Registry",
    "StateDictConverter",
    "TensorConverter",
    "Timer",
    "Timers",
    "analyze_memory",
    "capture_time",
    "check_bool_flag",
    "compiling_utils",
    "ePath",
    "ePathLike",
    "ejit",
    "get_cache_dir",
    "is_inference_mode",
    "is_package_available",
    "is_remote_path",
    "load_cached_functions",
    "load_compiled_fn",
    "load_tokenizer",
    "save_compiled_fn",
    "set_inference_mode",
    "traversals",
)
