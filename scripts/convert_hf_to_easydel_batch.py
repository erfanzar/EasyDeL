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
"""Repo-root entry point for batch HF -> EasyDeL checkpoint conversion.

Delegates to :mod:`easydel.scripts.convert_hf_to_easydel_batch`, which holds
the implementation. Keeping this file as a thin forwarding shim prevents drift
from the package implementation (such as remote ``gs://`` ``--out-root``
handling and shared helpers).

Usage is unchanged::

    python scripts/convert_hf_to_easydel_batch.py --models-file models.txt --out-root <dir|gs://...>
"""

from __future__ import annotations

import sys as _sys

from easydel.scripts import convert_hf_to_easydel_batch as _impl
from easydel.scripts.convert_hf_to_easydel_batch import *  # noqa: F403
from easydel.scripts.convert_hf_to_easydel_batch import main

# Re-export private helpers too so callers importing directly from
# `scripts.convert_hf_to_easydel_batch` keep working without drift.
for _name in dir(_impl):
    if _name.startswith("__"):
        continue
    globals().setdefault(_name, getattr(_impl, _name))
del _name

if __name__ == "__main__":
    _sys.exit(main())
