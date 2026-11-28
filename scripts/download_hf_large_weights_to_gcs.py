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
"""Repo-root entry point for downloading large non-PyTorch HF weights to GCS/local storage.

Delegates to :mod:`easydel.scripts.download_hf_large_weights_to_gcs`, which
holds the implementation. Keeping this file as a thin forwarding shim prevents
drift from the package implementation (such as modern ``huggingface_hub``
kwargs, ``hf_xet`` fast-transfer activation, and ``--match-repo`` semantics).

Usage is unchanged::

    python scripts/download_hf_large_weights_to_gcs.py --repo-id org/repo --out-root /mnt/gcs/weights
"""

from __future__ import annotations

import sys as _sys

from easydel.scripts import download_hf_large_weights_to_gcs as _impl
from easydel.scripts.download_hf_large_weights_to_gcs import *  # noqa: F403
from easydel.scripts.download_hf_large_weights_to_gcs import main

# Re-export private helpers too so callers importing directly from
# `scripts.download_hf_large_weights_to_gcs` keep working without drift.
for _name in dir(_impl):
    if _name.startswith("__"):
        continue
    globals().setdefault(_name, getattr(_impl, _name))
del _name

if __name__ == "__main__":
    _sys.exit(main())
