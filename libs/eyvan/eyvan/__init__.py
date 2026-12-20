# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Eyvan global fleet control plane."""

from __future__ import annotations

import importlib
import typing as tp

from eyvan._version import __version__

if tp.TYPE_CHECKING:
    from eyvan.capacity.fleet_config import EyvanFleetConfig
    from eyvan.config import EyvanSettings
    from eyvan.records import CapacityClass, CrossRegionTransferPolicy
    from eyvan.sdk import AsyncEyvanClient, ClientIdentity, EyvanCallableSubmitter, EyvanClient
    from eyvan.sdk.client.easydel_setup import EasyDeLSetup
    from eyvan.sdk.client.jobs import (
        COLAB_GPUS,
        COLAB_TPUS,
        ColabAccelerator,
        ColabConfig,
        CpuConfig,
        GpuConfig,
        SetupScript,
    )
    from eyvan.sdk.execution import (
        EyvanJob,
        EyvanJobError,
        EyvanPlacementError,
        EyvanUnavailableError,
        TpuConfig,
        execute,
        init,
    )
    from eyvan.storage import (
        CrossRegionTransferError,
        MotherBucketSyncResult,
        StorageHandle,
        check_gcs_uri_locality,
        configure_storage,
        cross_region_guard,
        disable_cross_region_guard,
        enable_cross_region_guard,
        ensure_mother_buckets,
        get_monitoring_storage,
        get_storage,
        monitoring_path,
        storage_path,
    )
    from eyvan.worker.runtime.in_job import in_job_context, submit_child
    from eyvan.worker.runtime.preemption import (
        PreemptionNotice,
        acknowledge_checkpoint,
        install_preemption_handler,
        preemption_notice,
        reclaim_requested,
        resume_checkpoint_uri,
    )
    from eyvan.worker.runtime.progress import report_checkpoint_restore, report_progress

# Keep stdlib-only in-job helpers (storage, in_job, preemption, progress) isolated
# from the SDK client and server dependencies so native workers stay light on import.
_EXPORT_GROUPS: tp.Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("eyvan.capacity.fleet_config", ("EyvanFleetConfig",)),
    ("eyvan.config", ("EyvanSettings",)),
    ("eyvan.records", ("CapacityClass", "CrossRegionTransferPolicy")),
    ("eyvan.sdk", ("AsyncEyvanClient", "ClientIdentity", "EyvanCallableSubmitter", "EyvanClient")),
    ("eyvan.sdk.client.easydel_setup", ("EasyDeLSetup",)),
    (
        "eyvan.sdk.client.jobs",
        ("COLAB_GPUS", "COLAB_TPUS", "ColabAccelerator", "ColabConfig", "CpuConfig", "GpuConfig", "SetupScript"),
    ),
    (
        "eyvan.sdk.execution",
        ("EyvanJob", "EyvanJobError", "EyvanPlacementError", "EyvanUnavailableError", "TpuConfig", "execute", "init"),
    ),
    (
        "eyvan.storage",
        (
            "CrossRegionTransferError",
            "MotherBucketSyncResult",
            "StorageHandle",
            "check_gcs_uri_locality",
            "configure_storage",
            "cross_region_guard",
            "disable_cross_region_guard",
            "enable_cross_region_guard",
            "ensure_mother_buckets",
            "get_monitoring_storage",
            "get_storage",
            "monitoring_path",
            "storage_path",
        ),
    ),
    ("eyvan.worker.runtime.in_job", ("in_job_context", "submit_child")),
    (
        "eyvan.worker.runtime.preemption",
        (
            "PreemptionNotice",
            "acknowledge_checkpoint",
            "install_preemption_handler",
            "preemption_notice",
            "reclaim_requested",
            "resume_checkpoint_uri",
        ),
    ),
    ("eyvan.worker.runtime.progress", ("report_checkpoint_restore", "report_progress")),
)

_LAZY_EXPORTS: tp.Final[dict[str, str]] = {name: module_name for module_name, names in _EXPORT_GROUPS for name in names}

__all__ = tuple(sorted(_LAZY_EXPORTS))


def __getattr__(name: str) -> tp.Any:
    """Load public SDK and in-job exports lazily on first attribute access."""

    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Expose lazily loaded SDK names to interactive tooling."""

    return sorted({*globals(), *__all__})
