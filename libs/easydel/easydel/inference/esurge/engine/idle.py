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

"""Idle-reset watchdog daemon for the eSurge engine."""

from __future__ import annotations

import threading
import time
import typing

from ..logger import logger


class IdleMonitor:
    """Watchdog thread that triggers an engine reset after long idle periods."""

    def __init__(
        self,
        *,
        on_idle_reset: typing.Callable[[], None],
        idle_reset_seconds: float | None,
        min_interval: float,
        is_running: typing.Callable[[], bool],
        is_busy: typing.Callable[[], bool],
        info: typing.Callable[..., None],
    ) -> None:
        self._on_idle_reset = on_idle_reset
        self._idle_reset_seconds = idle_reset_seconds
        self._min_interval = min_interval
        self._is_running = is_running
        self._is_busy = is_busy
        self._info = info
        self._idle_reset_last_activity = time.time()
        self._idle_reset_last_reset = 0.0
        self._idle_monitor_event = threading.Event()
        self._idle_monitor_thread: threading.Thread | None = None
        self._lifecycle_lock = threading.RLock()

    def touch(self) -> None:
        """Mark the engine as active so the idle-reset watchdog re-arms."""
        if self._idle_reset_seconds is not None:
            self._idle_reset_last_activity = time.time()

    def start(self) -> None:
        """Spawn the idle-reset daemon (no-op when disabled or already running)."""
        with self._lifecycle_lock:
            self._start_locked()

    def _start_locked(self) -> None:
        """Start one watchdog thread while holding ``_lifecycle_lock``."""
        if self._idle_reset_seconds is None:
            return
        if self._idle_monitor_thread and self._idle_monitor_thread.is_alive():
            return
        # Each watchdog owns a dedicated stop_event so re-entrant stop()+start() cannot clear an exiting thread's event.
        stop_event = threading.Event()
        self._idle_monitor_event = stop_event
        check_interval = min(1.0, max(self._idle_reset_seconds / 4.0, 0.1))
        thread = threading.Thread(target=self._idle_loop, args=(stop_event, check_interval), daemon=True)
        self._idle_monitor_thread = thread
        thread.start()

    def _idle_loop(self, stop_event: threading.Event, check_interval: float) -> None:
        """Poll activity until ``stop_event`` fires, invoking ``on_idle_reset`` when idle past threshold."""
        while not stop_event.wait(check_interval):
            if not self._is_running() or self._idle_reset_seconds is None:
                continue
            now = time.time()
            idle_for = now - self._idle_reset_last_activity
            if idle_for < self._idle_reset_seconds or now - self._idle_reset_last_reset < self._min_interval:
                continue
            if self._is_busy():
                self._idle_reset_last_activity = now
                continue
            self._idle_reset_last_reset = self._idle_reset_last_activity = now
            self._info("Idle reset triggered after %.1fs of inactivity", idle_for)
            try:
                self._on_idle_reset()
            except Exception:
                logger.exception("Idle reset failed")

    def stop(self) -> None:
        """Signal the idle-reset daemon to exit and join without holding ``_lifecycle_lock``."""
        with self._lifecycle_lock:
            thread = self._idle_monitor_thread
            if thread is None:
                return
            self._idle_monitor_event.set()
            self._idle_monitor_thread = None
        if threading.current_thread() is thread:
            return
        thread.join(timeout=2.0)
        if thread.is_alive():
            logger.debug("Idle monitor thread did not stop gracefully")

    def close(self) -> None:
        """Stop the watchdog and break engine callback references."""
        self.stop()
        self._on_idle_reset = self._is_running = self._is_busy = self._info = None
