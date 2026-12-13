# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Backend-neutral workload runtime contracts and built-in executors."""

from __future__ import annotations

import importlib
import typing as tp

if tp.TYPE_CHECKING:
    from eyvan.worker.runtime.callables import CallableArtifact, dump_callable, load_callable
    from eyvan.worker.runtime.container import DockerContainerExecutor
    from eyvan.worker.runtime.local_process import LocalProcessExecutor
    from eyvan.worker.runtime.native_gang import NativeGangExecutor, NativeGangMember
    from eyvan.worker.runtime.native_remote import NativeRemoteExecutor
    from eyvan.worker.runtime.native_slice import NativeSliceExecutor
    from eyvan.worker.runtime.native_worker import create_native_worker_app
    from eyvan.worker.runtime.registry import (
        ConfiguredExecutionResolver,
        ExecutionDriverResolver,
        ExecutionRuntimeRegistry,
        available_execution_drivers,
        create_execution_driver,
    )
    from eyvan.worker.runtime.systemd_transient import SystemdTransientServiceExecutor

_EXPORTS: dict[str, str] = {
    "CallableArtifact": "callables",
    "dump_callable": "callables",
    "load_callable": "callables",
    "DockerContainerExecutor": "container",
    "LocalProcessExecutor": "local_process",
    "NativeGangExecutor": "native_gang",
    "NativeGangMember": "native_gang",
    "NativeRemoteExecutor": "native_remote",
    "NativeSliceExecutor": "native_slice",
    "SystemdTransientServiceExecutor": "systemd_transient",
    "ConfiguredExecutionResolver": "registry",
    "ExecutionDriverResolver": "registry",
    "ExecutionRuntimeRegistry": "registry",
    "available_execution_drivers": "registry",
    "create_execution_driver": "registry",
    "create_native_worker_app": "native_worker",
}
__all__ = (
    "CallableArtifact",
    "ConfiguredExecutionResolver",
    "DockerContainerExecutor",
    "ExecutionDriverResolver",
    "ExecutionRuntimeRegistry",
    "LocalProcessExecutor",
    "NativeGangExecutor",
    "NativeGangMember",
    "NativeRemoteExecutor",
    "NativeSliceExecutor",
    "SystemdTransientServiceExecutor",
    "available_execution_drivers",
    "create_execution_driver",
    "create_native_worker_app",
    "dump_callable",
    "load_callable",
)


def __getattr__(name: str) -> tp.Any:
    if (module_name := _EXPORTS.get(name)) is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{module_name}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
