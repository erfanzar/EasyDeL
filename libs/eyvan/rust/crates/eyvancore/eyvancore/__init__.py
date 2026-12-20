# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Optional native Rust scheduler accelerator for Eyvan."""

from __future__ import annotations

try:
    from . import _native
    from ._native import (
        __version__,
        allowed_chip_counts,
        chip_request_error,
        pick_chips,
        schedule_snapshot,
    )
except ImportError as exc:  # pragma: no cover - depends on native build
    raise ImportError(
        "eyvancore._native (Eyvan's optional native scheduler extension) is not built. "
        "Build with `maturin build --release` in libs/eyvan/rust/crates/eyvancore or "
        "`cargo build --release --manifest-path libs/eyvan/rust/Cargo.toml -p eyvancore --features extension-module`."
    ) from exc

# Keep older binaries importable so the adapter can diagnose an incompatible scheduler.
SUPPORTS_MAY_PREEMPT = getattr(_native, "SUPPORTS_MAY_PREEMPT", False)

__all__ = (
    "SUPPORTS_MAY_PREEMPT",
    "__version__",
    "allowed_chip_counts",
    "chip_request_error",
    "pick_chips",
    "schedule_snapshot",
)
