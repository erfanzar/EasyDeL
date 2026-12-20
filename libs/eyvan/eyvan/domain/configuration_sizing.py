# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Offline memory screening for one slice; not a kernel or capacity guarantee."""

from dataclasses import dataclass

from eyvan.domain.sizing import (
    DEFAULT_HEADROOM,
    DTYPE_BYTES,
    GIB,
    TRAINERS,
    SizingRequest,
    estimate_memory,
    fitting_slices,
    shape_from_parameter_count,
    slice_capacity,
)


@dataclass(frozen=True, slots=True)
class MemoryAssessment:
    """Forecast and remaining bytes in the requested memory domain, if modeled."""

    chips: int | None
    estimated_bytes: int | None
    headroom_bytes: int | None
    rejected: tuple[str, ...]
    unknown: tuple[str, ...]


def assess_memory(
    *,
    accelerator_type: str,
    parameters: int,
    hidden_size: int,
    num_layers: int,
    trainer: str,
    sequence_length: int,
    global_batch_size: int,
    dtype: str,
    memory_kind: str,
    memory_bytes: int,
) -> MemoryAssessment:
    """Check a byte budget and independently require the runtime to fit physical HBM."""
    if memory_kind not in {"per_device_hbm", "total_hbm", "stored_weights", "host_ram"}:
        raise ValueError(f"unsupported memory_kind: {memory_kind!r}")
    if dtype not in DTYPE_BYTES or trainer not in TRAINERS:
        capacity = slice_capacity(accelerator_type)
        reason = "unsupported_dtype" if dtype not in DTYPE_BYTES else "unsupported_trainer"
        return MemoryAssessment(capacity[0] if capacity else None, None, None, (), (reason,))

    estimate = estimate_memory(
        SizingRequest(
            shape=shape_from_parameter_count(parameters, hidden_size=hidden_size, num_layers=num_layers),
            trainer=trainer,
            dtype=dtype,
            sequence_length=sequence_length,
            global_batch_size=global_batch_size,
            optimizer="none" if trainer == "inference" else "adamw",
            gradient_checkpointing=True,
            generation_tokens=0,
            num_generations=1,
        )
    )
    fits = fitting_slices(estimate, (accelerator_type,))
    if not fits:
        return MemoryAssessment(None, None, None, (), ("unsupported_accelerator",))
    fit = fits[0]
    rejected = []
    if not fit.fits:
        rejected.append("physical_hbm_exceeded")
    if memory_kind == "host_ram":
        return MemoryAssessment(fit.chips, None, None, tuple(rejected), ("host_ram_unmodeled",))

    limit = memory_bytes
    if memory_kind == "stored_weights":
        forecast = estimate.parameters_bytes
    else:
        per_device = memory_kind == "per_device_hbm"
        divisor = fit.chips if per_device else 1
        forecast = (estimate.total_bytes + divisor - 1) // divisor
        capacity_bytes = fit.hbm_per_chip_gib * GIB * (1 if per_device else fit.chips)
        physical_limit = int(capacity_bytes * DEFAULT_HEADROOM)
        limit = min(limit, physical_limit)
        # Whole-byte rounding per chip can be stricter than the aggregate fit.
        if fit.fits and forecast > physical_limit:
            rejected.append("physical_hbm_exceeded")
    if forecast > memory_bytes:
        rejected.append("memory_limit_exceeded")
    return MemoryAssessment(fit.chips, forecast, limit - forecast, tuple(rejected), ())
