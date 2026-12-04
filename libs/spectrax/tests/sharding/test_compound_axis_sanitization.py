# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of EasyDeL.
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for partial compound-axis fallback in partition-spec sanitization."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from jax.sharding import PartitionSpec as P
from spectrax.sharding import (
    explain_partition_spec_sanitization,
    sanitize_partition_spec_for_mesh_and_shape,
)

pytestmark = pytest.mark.cpu_ok


def _stub_mesh(shape: dict[str, int]) -> SimpleNamespace:
    return SimpleNamespace(axis_names=tuple(shape.keys()), shape=dict(shape))


def _flat_axes(spec: P) -> list[str]:
    names: list[str] = []
    for entry in spec:
        if isinstance(entry, tuple):
            names.extend(part for part in entry if isinstance(part, str))
        elif isinstance(entry, str):
            names.append(entry)
    return names


def test_compound_axis_degrades_to_maximal_divisible_axis():
    """201024 divides fsdp=32 (6282) and sp=4 (50256), not fsdp*sp=128 -> keeps 'fsdp'."""
    mesh = _stub_mesh({"pp": 1, "dp": 1, "fsdp": 32, "ep": 1, "tp": 1, "sp": 4})

    spec, reasons = explain_partition_spec_sanitization(
        P(("fsdp", "sp"), "tp"),
        mesh=mesh,
        shape=(201024, 2304),
    )

    assert spec == P("fsdp", "tp")
    assert len(reasons) == 1
    assert "not divisible" in reasons[0]
    assert "reduced to 'fsdp' (product 32)" in reasons[0]
    assert sanitize_partition_spec_for_mesh_and_shape(
        P(("fsdp", "sp"), "tp"),
        mesh=mesh,
        shape=(201024, 2304),
    ) == P("fsdp", "tp")


def test_compound_axis_prefers_larger_divisible_factor_over_smaller_leading_axis():
    """When ('sp', 'fsdp') has sp=4, fsdp=32 and dim=201024, pick fsdp (32x) over sp (4x)."""
    mesh = _stub_mesh({"fsdp": 32, "sp": 4, "tp": 1})

    spec, reasons = explain_partition_spec_sanitization(
        P(("sp", "fsdp"), "tp"),
        mesh=mesh,
        shape=(201024, 2304),
    )

    assert spec == P("fsdp", "tp")
    assert len(reasons) == 1
    assert "reduced to 'fsdp' (product 32)" in reasons[0]


def test_compound_axis_tie_breaks_by_priority_order():
    """Equal-product candidates keep whichever axis appears earlier in the requested tuple."""
    mesh = _stub_mesh({"fsdp": 4, "sp": 4, "tp": 2})

    spec_fsdp_first, _ = explain_partition_spec_sanitization(
        P(("fsdp", "sp"), "tp"),
        mesh=mesh,
        shape=(4, 8),
    )
    spec_sp_first, _ = explain_partition_spec_sanitization(
        P(("sp", "fsdp"), "tp"),
        mesh=mesh,
        shape=(4, 8),
    )

    assert spec_fsdp_first == P("fsdp", "tp")
    assert spec_sp_first == P("sp", "tp")


def test_compound_axis_finds_exact_maximal_product_subset():
    """For sizes (6, 4, 3) on dim=12, ('b', 'c') gives product 12 > ('a',) product 6."""
    mesh = _stub_mesh({"a": 6, "b": 4, "c": 3})

    spec, reasons = explain_partition_spec_sanitization(
        P(
            ("a", "b", "c"),
        ),
        mesh=mesh,
        shape=(12,),
    )

    assert spec == P(
        ("b", "c"),
    )
    assert len(reasons) == 1
    assert "product 12" in reasons[0]


def test_compound_axis_multi_axis_tie_break_keeps_earlier_prefix():
    """Multi-axis ties keep earlier-priority axes and preserve original tuple order."""
    mesh_424 = _stub_mesh({"fsdp": 4, "dp": 2, "sp": 4})
    assert sanitize_partition_spec_for_mesh_and_shape(
        P(
            ("fsdp", "dp", "sp"),
        ),
        mesh=mesh_424,
        shape=(8,),
    ) == P(
        ("fsdp", "dp"),
    )

    mesh_224 = _stub_mesh({"fsdp": 2, "dp": 2, "sp": 4})
    assert sanitize_partition_spec_for_mesh_and_shape(
        P(
            ("fsdp", "dp", "sp"),
        ),
        mesh=mesh_224,
        shape=(4,),
    ) == P(
        ("fsdp", "dp"),
    )


def test_compound_axis_size_one_handling_and_full_replication_fallback():
    """Size-1 axes survive when a nontrivial factor fits, but collapse to None when none fits."""
    mesh = _stub_mesh({"fsdp": 32, "dp": 1, "ep": 4, "tp": 2})

    # fsdp=32 fits dim=32, ep=4 does not; size-1 'dp' remains in order.
    assert sanitize_partition_spec_for_mesh_and_shape(
        P(("fsdp", "dp", "ep"), "tp"),
        mesh=mesh,
        shape=(32, 8),
    ) == P(("fsdp", "dp"), "tp")

    # Neither fsdp=32 nor ep=4 divides 3 -> dim replicates completely.
    spec_rep, reasons_rep = explain_partition_spec_sanitization(
        P(("dp", "ep"), "tp"),
        mesh=mesh,
        shape=(3, 8),
    )
    assert spec_rep == P(None, "tp")
    assert len(reasons_rep) == 1
    assert "now replicated" in reasons_rep[0]

    # Nontrivial-only compound tuple where nothing divides dim -> None.
    spec_none, reasons_none = explain_partition_spec_sanitization(
        P(("fsdp", "ep"), "tp"),
        mesh=mesh,
        shape=(3, 8),
    )
    assert spec_none == P(None, "tp")
    assert len(reasons_none) == 1
    assert "now replicated" in reasons_none[0]


def test_compound_axis_avoids_duplicate_axes_across_dims_and_within_tuple():
    """Partial fallback never emits a PartitionSpec with duplicate mesh axes."""
    mesh = _stub_mesh({"fsdp": 32, "sp": 4, "tp": 2})

    # Dim 1 validly holds 'fsdp'; dim 0 must skip 'fsdp' and pick 'sp'.
    spec_later = sanitize_partition_spec_for_mesh_and_shape(
        P(("fsdp", "sp"), "fsdp"),
        mesh=mesh,
        shape=(201024, 64),
    )
    assert spec_later == P("sp", "fsdp")
    assert len(_flat_axes(spec_later)) == len(set(_flat_axes(spec_later)))

    # Both dims need fallback; dim 0 claims 'fsdp', so dim 1 excludes it and picks 'tp'.
    spec_both = sanitize_partition_spec_for_mesh_and_shape(
        P(("fsdp", "sp"), ("fsdp", "tp")),
        mesh=mesh,
        shape=(201024, 6),
    )
    assert spec_both == P("fsdp", "tp")
    assert len(_flat_axes(spec_both)) == len(set(_flat_axes(spec_both)))

    # Duplicate entries inside one compound tuple are deduplicated.
    spec_intra = sanitize_partition_spec_for_mesh_and_shape(
        P(
            ("sp", "sp", "tp"),
        ),
        mesh=mesh,
        shape=(4,),
    )
    assert spec_intra == P(
        "sp",
    )


def test_compound_axis_missing_and_indivisible_reports_both_reasons():
    """Unknown mesh axes are stripped first, then remaining compound axes degrade cleanly."""
    mesh = _stub_mesh({"fsdp": 32, "sp": 4, "tp": 1})

    spec, reasons = explain_partition_spec_sanitization(
        P(("missing", "fsdp", "sp"), "tp"),
        mesh=mesh,
        shape=(201024, 2304),
    )

    assert spec == P("fsdp", "tp")
    assert len(reasons) == 2
    assert "absent from the mesh" in reasons[0]
    assert "not divisible" in reasons[1]
    assert "reduced to 'fsdp'" in reasons[1]


def test_compound_axis_unchanged_when_fully_divisible():
    """A fully divisible compound spec returns unchanged with no warning reasons."""
    mesh = _stub_mesh({"fsdp": 32, "sp": 4, "tp": 2})

    spec, reasons = explain_partition_spec_sanitization(
        P(("fsdp", "sp"), "tp"),
        mesh=mesh,
        shape=(256, 16),
    )

    assert spec == P(("fsdp", "sp"), "tp")
    assert reasons == ()


def test_compound_axis_large_tuple_uses_bounded_greedy_fallback():
    """Compound specs with >16 nontrivial axes still produce a valid divisible subset."""
    mesh_shape = {f"a{i}": 2 for i in range(18)}
    mesh_shape["big"] = 8
    mesh = _stub_mesh(mesh_shape)
    compound = (*tuple(f"a{i}" for i in range(18)), "big")

    spec, reasons = explain_partition_spec_sanitization(P(compound), mesh=mesh, shape=(32,))

    assert len(reasons) == 1
    kept = spec[0]
    assert isinstance(kept, tuple)
    prod = 1
    for name in kept:
        prod *= mesh_shape[name]
    assert prod == 32
    assert 32 % prod == 0
    assert len(kept) == len(set(kept))
