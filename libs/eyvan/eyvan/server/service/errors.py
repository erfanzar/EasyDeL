# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Service-layer errors mapped to transport-specific responses by adapters."""

from __future__ import annotations

import typing as tp

from eyvan._internal.compat import StrEnum
from eyvan.domain.accelerators import sort_accelerator_types


class ServiceErrorCode(StrEnum):
    """Stable machine-readable codes for structured service failures."""

    NO_MATCHING_CAPACITY_POOL = "no_matching_capacity_pool"
    CAPACITY_CLASS_UNAVAILABLE = "capacity_class_unavailable"


class EyvanServiceError(Exception):
    """Base class for expected control-plane failures."""


class NotFoundError(EyvanServiceError):
    """Requested control-plane entity does not exist or is not visible."""


class ConflictError(EyvanServiceError):
    """Request conflicts with durable state or prior idempotent input."""


class AcquisitionSupersededError(ConflictError):
    """An unstarted capacity request no longer has matching, authorized demand."""


class AuthorizationError(EyvanServiceError):
    """Verified principal lacks the required scoped permission."""


class InputError(EyvanServiceError):
    """Request is structurally valid but violates a domain precondition."""


class UnavailableError(EyvanServiceError):
    """A dependency outcome is inconclusive and the request may be retried."""


class LogCursorRejectedError(EyvanServiceError):
    """Raised when a presented log cursor is invalid or incompatible with the current attempt."""

    def __init__(
        self,
        *,
        reason: str,
        detail: str,
        incompatible: bool,
        workload_id: str,
        attempt: int,
        topology: str | None = None,
        expected_ranks: int | None = None,
    ) -> None:
        self.reason = reason
        self.detail = detail
        self.incompatible = incompatible
        self.workload_id = workload_id
        self.attempt = attempt
        self.topology = topology
        self.expected_ranks = expected_ranks
        super().__init__(detail or reason)

    def as_document(self) -> dict[str, object]:
        return {
            "detail": self.detail or self.reason,
            "code": self.reason,
            "context": {
                k: getattr(self, k) for k in ("workload_id", "attempt", "topology", "expected_ranks", "incompatible")
            },
        }


class NoMatchingCapacityPoolError(NotFoundError):
    """No enabled pool in the requested fleet provides the requested accelerator type."""

    code = ServiceErrorCode.NO_MATCHING_CAPACITY_POOL

    def __init__(
        self,
        *,
        fleet: str,
        requested_accelerator_type: str,
        available_enabled_accelerator_types: tp.Iterable[str],
        fleets_providing_requested_type: tp.Iterable[str] = (),
        available_fleets: tp.Iterable[str] = (),
    ) -> None:
        self.fleet = fleet
        self.requested_accelerator_type = requested_accelerator_type
        self.available_enabled_accelerator_types = sort_accelerator_types(available_enabled_accelerator_types)
        self.fleets_providing_requested_type = tuple(sorted(set(fleets_providing_requested_type)))
        self.available_fleets = tuple(sorted(set(available_fleets)))
        super().__init__(
            f"no enabled capacity pool in fleet {fleet!r} matches accelerator type {requested_accelerator_type!r}"
        )


class CapacityClassUnavailableError(ConflictError):
    """A fleet has pools for the shape, but none in the requested capacity class."""

    code = ServiceErrorCode.CAPACITY_CLASS_UNAVAILABLE

    def __init__(
        self,
        *,
        fleet: str,
        requested_accelerator_type: str,
        requested_capacity_class: str,
        available_capacity_classes: tp.Iterable[str],
        existing_hardware_capacity_classes: tp.Iterable[str] = (),
    ) -> None:
        self.fleet = fleet
        self.requested_accelerator_type = requested_accelerator_type
        self.requested_capacity_class = requested_capacity_class
        self.available_capacity_classes = tuple(sorted(set(available_capacity_classes)))
        self.existing_hardware_capacity_classes = tuple(sorted(set(existing_hardware_capacity_classes)))
        super().__init__(
            f"enabled TPU pool for {requested_accelerator_type!r} in fleet {fleet!r} does not offer "
            f"{requested_capacity_class!r} capacity; available: {', '.join(self.available_capacity_classes)}"
        )


__all__ = (
    "AcquisitionSupersededError",
    "AuthorizationError",
    "CapacityClassUnavailableError",
    "ConflictError",
    "EyvanServiceError",
    "InputError",
    "LogCursorRejectedError",
    "NoMatchingCapacityPoolError",
    "NotFoundError",
    "ServiceErrorCode",
    "UnavailableError",
)
