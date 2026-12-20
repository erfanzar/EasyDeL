# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""One-slice memory budgets, without a runtime or hardware probes."""

import pytest

from eyvan.domain.configuration_sizing import MemoryAssessment, assess_memory
from eyvan.domain.sizing import GIB


def _assess(
    kind: str,
    limit: int,
    *,
    accelerator: str = "v4-8",
    dtype: str = "bfloat16",
    trainer: str = "inference",
    parameters: int = 101,
) -> MemoryAssessment:
    return assess_memory(
        accelerator_type=accelerator,
        parameters=parameters,
        hidden_size=4,
        num_layers=3,
        trainer=trainer,
        sequence_length=5,
        global_batch_size=2,
        dtype=dtype,
        memory_kind=kind,
        memory_bytes=limit,
    )


@pytest.mark.parametrize(("accelerator", "chips", "rounded"), [("v4-8", 4, 231), ("v5p-8", 4, 231), ("v6e-8", 8, 116)])
def test_per_device_rounds_up_by_chips_not_suffix_units(accelerator: str, chips: int, rounded: int) -> None:
    # 202 bytes of weights, 240 activations, 480 prompt KV.
    assert _assess("per_device_hbm", rounded, accelerator=accelerator) == MemoryAssessment(chips, rounded, 0, (), ())
    assert _assess("per_device_hbm", rounded - 1, accelerator=accelerator) == MemoryAssessment(
        chips, rounded, -1, ("memory_limit_exceeded",), ()
    )


@pytest.mark.parametrize(("trainer", "total"), [("inference", 922), ("sft", 2096), ("dpo", 2778), ("grpo", 2778)])
def test_aggregate_exact_fit_includes_trainer_state(trainer: str, total: int) -> None:
    assert _assess("total_hbm", total, trainer=trainer) == MemoryAssessment(4, total, 0, (), ())
    assert _assess("total_hbm", total - 1, trainer=trainer).rejected == ("memory_limit_exceeded",)


@pytest.mark.parametrize(("kind", "capacity", "forecast"), [("per_device_hbm", 32, 231), ("total_hbm", 128, 922)])
def test_generous_budget_cannot_override_physical_reserve(kind: str, capacity: int, forecast: int) -> None:
    cap = capacity * GIB * 85 // 100
    assert _assess(kind, capacity * GIB).headroom_bytes == cap - forecast
    # Fits nominal HBM, but not after the 15% reserve.
    result = _assess(kind, capacity * GIB, parameters=60 * GIB)
    assert result.headroom_bytes == cap - (120 * GIB + 720) * capacity // 128
    assert result.rejected == ("physical_hbm_exceeded",)


def test_rounding_can_cross_the_per_device_reserve_even_when_aggregate_fits() -> None:
    cap = 32 * GIB * 85 // 100
    parameters = (16 * cap + 2 - 720) // 2
    aggregate = _assess("total_hbm", 512 * GIB, accelerator="v6e-16", parameters=parameters)
    assert aggregate.rejected == ()
    device = _assess("per_device_hbm", 32 * GIB, accelerator="v6e-16", parameters=parameters)
    assert device == MemoryAssessment(16, cap + 1, -1, ("physical_hbm_exceeded",), ())


@pytest.mark.parametrize(("dtype", "size"), [("bfloat16", 202), ("float16", 202), ("float32", 404)])
def test_storage_only_counts_weights_but_runtime_still_must_fit(dtype: str, size: int) -> None:
    assert _assess("stored_weights", size, dtype=dtype, trainer="sft") == MemoryAssessment(4, size, 0, (), ())
    assert _assess("stored_weights", size - 1, dtype=dtype).rejected == ("memory_limit_exceeded",)
    result = _assess("stored_weights", 32 * GIB, trainer="sft", parameters=8 * GIB, dtype=dtype)
    assert result.rejected == ("physical_hbm_exceeded",)


@pytest.mark.parametrize("accelerator", ["v5p-3", "v9-8", "h100", "cpu"])
def test_unknown_hardware_is_not_a_fit(accelerator: str) -> None:
    assert _assess("total_hbm", 1000, accelerator=accelerator) == MemoryAssessment(
        None, None, None, (), ("unsupported_accelerator",)
    )


def test_no_quantized_or_host_estimates() -> None:
    assert _assess("stored_weights", 1, dtype="int8") == MemoryAssessment(4, None, None, (), ("unsupported_dtype",))
    assert _assess("host_ram", 1) == MemoryAssessment(4, None, None, (), ("host_ram_unmodeled",))
    assert _assess("total_hbm", 1, trainer="other").unknown == ("unsupported_trainer",)
    with pytest.raises(ValueError, match="memory_kind"):
        _assess("hbm", 1)
