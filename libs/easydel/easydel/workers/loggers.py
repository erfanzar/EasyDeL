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

"""Lightweight, zero-JAX logging utilities for EasyDeL worker processes."""

from __future__ import annotations

import datetime
import logging
import os
import typing as tp
from functools import wraps

_ANSI_CODES = (
    "PURPLE:95 BLUE:94 CYAN:96 GREEN:92 YELLOW:93 RED:91 ORANGE:38;5;208 BOLD:1 UNDERLINE:4 RESET:0 BLUE_PURPLE:38;5;99"
)
COLORS: dict[str, str] = {k: f"\033[{v}m" for pair in _ANSI_CODES.split() for k, v in (pair.split(":"),)}
LEVEL_COLORS: dict[str, str] = {
    "DEBUG": COLORS["ORANGE"],
    "INFO": COLORS["BLUE_PURPLE"],
    "WARNING": COLORS["YELLOW"],
    "ERROR": COLORS["RED"],
    "CRITICAL": COLORS["RED"] + COLORS["BOLD"],
    "FATAL": COLORS["RED"] + COLORS["BOLD"],
}
_LOGGING_LEVELS: dict[str, int] = {
    k: v for name, v in logging.getLevelNamesMapping().items() for k in (name, name.lower())
}


class ColorFormatter(logging.Formatter):
    """ANSI-colorized ``logging.Formatter`` prefixing every line with ``(HH:MM:SS name)``."""

    def format(self, record: logging.LogRecord) -> str:
        """Format ``record`` with ANSI colors and a per-line timestamp/name prefix."""
        orig = record.levelname
        color = LEVEL_COLORS.get(orig, COLORS["RESET"])
        record.levelname = f"{color}{orig:<8}{COLORS['RESET']}"
        ts = datetime.datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        prefix = f"{color}({ts} {record.name}){COLORS['RESET']}"
        result = "\n".join(f"{prefix} {line}" if line else prefix for line in record.getMessage().split("\n"))
        record.levelname = orig
        return result


class eLogger:
    """Lazy-initializing logger that defers ``logging`` handler setup until first log call."""

    def __init__(self, name: str, level: int | str | None = None):
        raw = os.getenv("LOGGING_LEVEL_ED", "INFO") if level is None else level
        self._level = _LOGGING_LEVELS.get(raw, logging.INFO) if isinstance(raw, str) else raw
        self._name = name
        self._logger: logging.Logger | None = None

    level = property(lambda self: self._level)
    name = property(lambda self: self._name)

    def _ensure_initialized(self) -> None:
        if self._logger is not None:
            return
        logger = logging.getLogger(self._name)
        logger.propagate = False
        logger.setLevel(self._level)
        handler = logging.StreamHandler()
        handler.setLevel(self._level)
        handler.setFormatter(ColorFormatter())
        logger.addHandler(handler)
        self._logger = logger

    def __getattr__(self, name: str) -> tp.Callable[..., tp.Any]:
        if name in _LOGGING_LEVELS or name.upper() in _LOGGING_LEVELS or name in ("exception", "log"):

            @wraps(getattr(logging.Logger, name))
            def wrapped(*args: tp.Any, **kwargs: tp.Any) -> tp.Any:
                self._ensure_initialized()
                return getattr(self._logger, name)(*args, **kwargs)

            return wrapped
        raise AttributeError(f"'eLogger' object has no attribute '{name}'")


def get_logger(name: str, level: int | str | None = None) -> eLogger:
    """Create a lazily-initialized :class:`eLogger` without importing JAX or eFormer."""
    return eLogger(name, level)
