# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stdlib-only host probe for NVIDIA character device nodes under ``/dev``."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_DEVICE_NODE = re.compile(r"^nvidia(\d+)$")


@dataclass(frozen=True, slots=True)
class ObservedNvidiaDevices:
    """Numbered NVIDIA device nodes present on this host and the control node."""

    devices: int
    control_node_present: bool

    @property
    def driver_present_but_no_device(self) -> bool:
        return self.control_node_present and self.devices == 0


def observe_nvidia_devices(dev_root: Path | str = Path("/dev")) -> ObservedNvidiaDevices:
    """Return the NVIDIA device nodes exposed under ``dev_root``."""

    try:
        names = [entry.name for entry in Path(dev_root).iterdir()]
    except OSError:
        return ObservedNvidiaDevices(devices=0, control_node_present=False)
    return ObservedNvidiaDevices(
        devices=sum(1 for name in names if _DEVICE_NODE.match(name)),
        control_node_present="nvidiactl" in names,
    )


__all__ = ("ObservedNvidiaDevices", "observe_nvidia_devices")
