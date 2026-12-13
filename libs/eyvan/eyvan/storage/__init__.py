# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Eyvan regional GCS storage and default monitoring bucket management.

Standard-library-only core designed for both interactive operator sessions and
in-job training workloads.
"""

from eyvan.storage._api import (
    MONITORING_BUCKET_LABELS,
    MOTHER_BUCKET_LABEL_KEY,
    MOTHER_BUCKET_LABEL_VALUE,
    MOTHER_BUCKET_LABELS,
    ROLE_LABEL_KEY,
    ConfirmCallback,
    InteractiveCheck,
    MotherBucketSyncResult,
    StorageHandle,
    configure_storage,
    ensure_mother_buckets,
    get_monitoring_storage,
    get_storage,
    monitoring_path,
    resolve_default_tracking_uri,
    storage_path,
    storage_status,
)
from eyvan.storage._config import (
    DEFAULT_STORAGE_CONFIG_PATH,
    STORAGE_CONFIG_SCHEMA,
    STORAGE_CONFIG_VERSION,
    BucketNameConflictError,
    MonitoringBucketConfig,
    RegionalBucketConfig,
    StorageAuthError,
    StorageBackendError,
    StorageConfig,
    StorageConfigError,
    StorageConfigStore,
    StorageConsentRequiredError,
    StorageError,
    StorageNotConfiguredError,
)
from eyvan.storage._gcp import (
    BucketInfo,
    GcloudRunner,
    GcpContext,
    GcsBucketBackend,
    MetadataFetcher,
    StorageBackend,
    TokenProvider,
    Transport,
    clear_gcp_context_cache,
    default_gcp_token_provider,
    detect_gcp_context,
    gcs_cli_available,
    read_local_preferred_buckets,
    read_local_tracker_store_uri,
    select_preferred_gcp_project,
)
from eyvan.storage._naming import (
    DEFAULT_NAMING_POLICY,
    MAX_BUCKET_LENGTH,
    MIN_BUCKET_LENGTH,
    BucketNamingPolicy,
    StorageUri,
    join_storage_path,
    parse_gcs_uri,
    slugify_project,
    validate_bucket_name,
    validate_location,
    validate_project_id,
    validate_region,
    validate_relative_path,
    validate_scope_segment,
    validate_zone,
    zone_to_region,
)
from eyvan.storage._region_guard import (
    CROSS_REGION_ALLOW_MULTIREGION_ENV,
    CROSS_REGION_ALLOWED_BUCKETS_ENV,
    CROSS_REGION_KILL_ENV,
    CROSS_REGION_POLICY_ENV,
    CROSS_REGION_TRANSFER_BANNED_EXIT_CODE,
    CROSS_REGION_TRANSFER_BANNED_MARKER,
    CROSS_REGION_TRANSFER_BANNED_REASON,
    HOST_REGION_ENV,
    BucketLocation,
    CrossRegionTransferError,
    LocalityCheckResult,
    arm_cross_region_guard_from_environment,
    check_gcs_uri_locality,
    clear_bucket_location_cache,
    cross_region_guard,
    disable_cross_region_guard,
    enable_cross_region_guard,
    extract_bucket_from_gcs_http_url,
    extract_bucket_from_gcs_uri,
    extract_gcs_uris,
    is_location_local_to_region,
    resolve_bucket_location,
)

__all__ = tuple(sorted(name for name in globals() if not name.startswith("_")))
