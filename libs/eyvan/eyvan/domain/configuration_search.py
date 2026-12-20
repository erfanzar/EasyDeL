# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Bounded one-slice configuration grid. No discovery, scheduling or execution here."""

from __future__ import annotations

from collections.abc import Iterator
from decimal import Decimal
from itertools import product
from typing import Annotated, Literal

from pydantic import Field

from eyvan.domain.precision import PrecisionTarget, RuntimeProfile

_MAX_GRID = 16
_Dimension = Annotated[int, Field(ge=1, le=10**7)]
_Name = Annotated[str, Field(max_length=64, pattern=r"^[a-z0-9][a-z0-9_.-]*$")]


class ConfigurationSearch(RuntimeProfile):
    """Independent alternatives, not an aggregate budget or authority to run trials."""

    dataset: str = Field(max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_./+-]*$")
    data_revision: str = Field(max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:+-]*$")
    objective: Literal["min_cost", "min_chip_hours", "max_headroom"]
    count: int = Field(ge=1, le=8)
    fleet: _Name
    capacity_class: Literal["on_demand", "reserved", "spot", "flex_start"]
    accelerator_types: list[_Name] = Field(min_length=1, max_length=_MAX_GRID)
    regions: list[_Name] = Field(min_length=1, max_length=_MAX_GRID)
    dtypes: list[_Name] = Field(min_length=1, max_length=_MAX_GRID)
    global_batch_sizes: list[_Dimension] = Field(min_length=1, max_length=_MAX_GRID)
    sequence_lengths: list[_Dimension] = Field(min_length=1, max_length=_MAX_GRID)
    duration_seconds: int = Field(ge=1, le=31_536_000)
    max_cost: float = Field(ge=0, le=10**12, allow_inf_nan=False)
    max_chip_hours: float = Field(ge=0, le=10**12, allow_inf_nan=False)
    memory_kind: Literal["per_device_hbm", "total_hbm", "host_ram", "stored_weights"]
    memory_limit: float = Field(gt=0, le=10**7, allow_inf_nan=False)
    memory_unit: Literal["GB", "GiB"]

    @property
    def memory_bytes(self) -> int:
        scale = 10**9 if self.memory_unit == "GB" else 1024**3
        return int(Decimal(str(self.memory_limit)) * scale)

    def candidates(self) -> Iterator[tuple[str, PrecisionTarget]]:
        accelerators = sorted(set(self.accelerator_types))
        regions = sorted(set(self.regions))
        dtypes = sorted(set(self.dtypes))
        batches = sorted(set(self.global_batch_sizes))
        lengths = sorted(set(self.sequence_lengths))
        if len(accelerators) * len(regions) * len(dtypes) * len(batches) * len(lengths) > _MAX_GRID:
            raise ValueError(f"narrow the search to at most {_MAX_GRID} distinct combinations")
        if not self.memory_bytes:
            raise ValueError("memory_limit must allow at least one byte")
        profile = self.model_dump(include=set(RuntimeProfile.model_fields))
        for accelerator, region, dtype, batch, length in product(accelerators, regions, dtypes, batches, lengths):
            yield (
                region,
                PrecisionTarget(
                    **profile,
                    accelerator_type=accelerator,
                    weight_dtype=dtype,
                    activation_dtype=dtype,
                    kv_dtype=dtype if self.trainer in {"inference", "grpo"} else "none",
                    mode="standard",
                    global_batch_size=batch,
                    sequence_length=length,
                ),
            )
