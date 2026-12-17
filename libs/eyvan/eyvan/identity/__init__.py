# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Provider workload identity: rotation, metadata identity, and mutual TLS."""

from __future__ import annotations

from eyvan.identity.metadata import (
    GCP_METADATA_IDENTITY_URL,
    METADATA_FLAVOR_GOOGLE,
    METADATA_FLAVOR_HEADER,
    MetadataResponse,
    WorkloadIdentity,
    WorkloadIdentitySource,
    resolve_workload_identity,
)
from eyvan.identity.mtls import (
    MUTUAL_TLS_EDGES,
    FleetMutualTls,
    MutualTlsConfigurationError,
    MutualTlsError,
    MutualTlsFiles,
    MutualTlsMode,
    MutualTlsRolloutError,
    SurfaceMutualTls,
    TlsSurface,
    client_ssl_context,
    enablement_plan,
    parse_mutual_tls_mode,
    server_ssl_context,
    server_ssl_options,
    validate_fleet_state,
    validate_rollout_step,
)
from eyvan.identity.rotation import (
    MINIMUM_CREDENTIAL_BYTES,
    CapabilityKeyring,
    CredentialEpoch,
    CredentialRotationBlocked,
    CredentialRotationError,
    CredentialRotationFenceMismatch,
    CredentialRotationInterleaved,
    CredentialRotationState,
    RotatingCredential,
    StaticCredential,
)
