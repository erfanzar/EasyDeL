# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Command-line entry point for the standalone read-only tracker service."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import uvicorn

from eyvan.track._store import TrackingStore, store_for_uri
from eyvan.track.tracker.app import create_tracker_app
from eyvan.track.tracker.index import TrackingIndex


def _open_store(uri: str) -> TrackingStore:
    """Open a local or GCS tracking store using ambient GCP credentials when needed."""
    if (value := uri.strip()).startswith("gs://"):
        from eyvan.storage import default_gcp_token_provider
        from eyvan.track._gcs import GcsTrackingStore

        return GcsTrackingStore(value, token_provider=default_gcp_token_provider())
    return store_for_uri(value)


def main() -> None:
    """Parse tracker settings and run uvicorn in the foreground."""
    p = argparse.ArgumentParser(description="Index Eyvan run segments and serve the tracking API")
    p.add_argument("--store", required=True, help="Tracking store root (gs://, file:// or local path)")
    p.add_argument("--db", type=Path, default=Path("~/.eyvan/tracker/index.sqlite3"), help="Rebuildable SQLite index")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8095)
    p.add_argument("--scan-interval", type=float, default=5.0, help="Store scan interval in seconds")
    p.add_argument("--log-level", default="info", choices=("critical", "error", "warning", "info", "debug", "trace"))
    args = p.parse_args()
    if not 1 <= args.port <= 65535:
        p.error("--port must be between 1 and 65535")
    if not math.isfinite(args.scan_interval) or args.scan_interval <= 0:
        p.error("--scan-interval must be finite and positive")
    try:
        store = _open_store(args.store)
    except ValueError:
        p.error("--store must be a valid gs://, file:// or local tracking root")
    tok = os.environ.get("EYVAN_TRACKER_TOKEN")
    blocking_initial_scan = not args.store.strip().startswith("gs://")
    app = create_tracker_app(
        store,
        TrackingIndex(args.db),
        token=tok,
        scan_interval_s=args.scan_interval,
        blocking_initial_scan=blocking_initial_scan,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


__all__ = ("main",)
