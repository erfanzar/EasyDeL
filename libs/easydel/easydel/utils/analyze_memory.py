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

"""Single-process JAX device memory monitoring helper (:class:`SMPMemoryMonitor`)."""

import logging
import threading
import time
import typing as tp
from datetime import datetime

import jax

logger = logging.getLogger(__name__)

try:
    import pandas as pd  # pyright: ignore[reportMissingTypeStubs]

    _pandas_available = True
except ImportError:
    pd = None
    _pandas_available = False


class SMPMemoryMonitor:
    """Single-process JAX device memory monitor with background polling and history summaries."""

    def __init__(self, check_interval: int = 60, quiet: bool = False):
        self.check_interval = check_interval
        self.quiet = quiet
        self.running = False
        self.history: list[dict] = []
        self._monitor_thread = None

    def analyze_device(self, device_stats: dict, dev) -> dict:
        """Convert raw ``device.memory_stats()`` into a human-readable GB/utilization dict."""
        bytes_limit = device_stats["bytes_limit"]
        current_usage = device_stats["bytes_in_use"]
        peak_usage = device_stats["peak_bytes_in_use"]
        return {
            "timestamp": datetime.now(),
            "device_id": str(dev),
            "memory_used_gb": round(current_usage / 1e9, 2),
            "memory_limit_gb": round(bytes_limit / 1e9, 2),
            "utilization_pct": round((current_usage / bytes_limit) * 100, 2),
            "peak_usage_gb": round(peak_usage / 1e9, 2),
            "peak_utilization_pct": round((peak_usage / bytes_limit) * 100, 2),
            "num_allocations": device_stats["num_allocs"],
            "status": "OK" if current_usage / bytes_limit < 0.75 else "WARNING",
        }

    def start_monitoring(self):
        """Start a daemon thread polling local devices every ``check_interval`` seconds."""
        self.running = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        print(f"Started monitoring memory every {self.check_interval} seconds")

    def stop_monitoring(self):
        """Stop the background monitoring thread and wait for it to join."""
        self.running = False
        if self._monitor_thread:
            self._monitor_thread.join()
        print("Stopped memory monitoring")

    def _monitor_loop(self):
        while self.running:
            if self.quiet:
                self.check_all_devices()
            else:
                self.print_current_status()
            time.sleep(self.check_interval)

    def check_all_devices(self) -> list[dict]:
        """Snapshot every local JAX device, append to ``history`` (capped at 1000), and return results."""
        results = []
        for device in jax.local_devices():
            try:
                analysis = self.analyze_device(device.memory_stats(), device)
                self.history.append(analysis)
                results.append(analysis)
                if len(self.history) > 1000:
                    self.history = self.history[-1000:]
                if analysis["status"] == "WARNING":
                    print(f"WARNING: High memory usage on {analysis['device_id']}: {analysis['utilization_pct']}%")
            except Exception as e:
                print(f"Error checking device {device}: {e}")
        return results

    def get_summary(self, format: str = "auto") -> list[dict] | tp.Any:  # noqa: A002
        """Return recorded history sorted newest-first as a ``DataFrame`` or ``list[dict]``."""
        if not self.history:
            return [] if format == "list" else pd.DataFrame() if _pandas_available else []
        if format == "pandas" and not _pandas_available:
            raise ImportError("Pandas is not available. Install pandas or use format='list'")
        if format == "pandas" or (format == "auto" and _pandas_available):
            return pd.DataFrame(self.history).sort_values("timestamp", ascending=False)
        return sorted(self.history, key=lambda x: x["timestamp"], reverse=True)

    def print_current_status(self):
        """Sweep all local devices and print a human-readable status block per device."""
        results = self.check_all_devices()
        print("\nCurrent Memory Status:")
        print("-" * 50)
        for r in results:
            print(f"\nDevice: {r['device_id']}")
            print(f"Status: {r['status']}")
            print(f"Memory Used: {r['memory_used_gb']} GB / {r['memory_limit_gb']} GB")
            print(f"Utilization: {r['utilization_pct']}%")
            print(f"Peak Usage: {r['peak_usage_gb']} GB ({r['peak_utilization_pct']}%)")
            print(f"Active Allocations: {r['num_allocations']}")

    def get_device_history(self, device_id: str | None = None) -> list[dict]:
        """Return recorded history, optionally filtered to ``device_id``."""
        return [entry for entry in self.history if entry["device_id"] == device_id] if device_id else self.history

    def print_history_summary(self, n_entries: int = 5):
        """Print the ``n_entries`` most recent history entries newest-first."""
        if not self.history:
            print("No history available")
            return
        print("\nRecent Memory Usage History:")
        print("-" * 50)
        for entry in sorted(self.history, key=lambda x: x["timestamp"], reverse=True)[:n_entries]:
            print(f"\nTimestamp: {entry['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"Device: {entry['device_id']}")
            print(f"Memory Used: {entry['memory_used_gb']} GB ({entry['utilization_pct']}%)")
            print(f"Status: {entry['status']}")


if __name__ == "__main__":
    print(SMPMemoryMonitor().check_all_devices())
