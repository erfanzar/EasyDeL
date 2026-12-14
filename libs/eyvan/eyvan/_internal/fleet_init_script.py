# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fleet operator-written bash init script stored as one marked ``runtime.init_commands`` entry."""

from __future__ import annotations

import hashlib
import re
import typing as tp

MARKER = "# eyvan:fleet-init-script v1"
_DELIMITER = "END_OF_EYVAN_FLEET_INIT_SCRIPT"
MAX_SCRIPT_BYTES = 32 * 1024
_ENTRY = re.compile(
    re.escape(MARKER) + r"\n.*?<<'" + _DELIMITER + r"'\n(?P<script>.*?)\n?" + _DELIMITER + r"\n",
    re.DOTALL,
)


class InitScriptError(ValueError):
    """The init script cannot be stored safely."""


def normalize(script: str) -> str:
    text = script.replace("\r\n", "\n").replace("\r", "\n").rstrip()
    if "\x00" in text:
        raise InitScriptError("the init script must not contain NUL bytes")
    if len(text.encode("utf-8")) > MAX_SCRIPT_BYTES:
        raise InitScriptError(f"the init script must be at most {MAX_SCRIPT_BYTES} bytes")
    if any(line.strip() == _DELIMITER for line in text.split("\n")):
        raise InitScriptError(f"the init script must not contain a line reading {_DELIMITER}")
    return text


def render(script: str) -> str:
    return (
        f"{MARKER}\n"
        'eyvan_fleet_init="$(mktemp)"\n'
        f"cat > \"$eyvan_fleet_init\" <<'{_DELIMITER}'\n"
        f"{script}\n"
        f"{_DELIMITER}\n"
        'bash "$eyvan_fleet_init" </dev/null\n'
        'rm -f "$eyvan_fleet_init"'
    )


def is_entry(command: str) -> bool:
    return command.startswith(MARKER + "\n")


def extract(init_commands: tp.Iterable[str]) -> str | None:
    for command in init_commands:
        if is_entry(command):
            match = _ENTRY.match(command if command.endswith("\n") else command + "\n")
            return match.group("script") if match else None
    return None


def with_script(init_commands: tp.Sequence[str], script: str | None) -> tuple[str, ...]:
    kept = tuple(command for command in init_commands if not is_entry(command))
    return (*kept, render(script)) if script else kept


def digest(script: str | None) -> str | None:
    return None if not script else hashlib.sha256(script.encode("utf-8")).hexdigest()[:16]


__all__ = (
    "MARKER",
    "MAX_SCRIPT_BYTES",
    "InitScriptError",
    "digest",
    "extract",
    "is_entry",
    "normalize",
    "render",
    "with_script",
)
