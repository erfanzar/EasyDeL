# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Authentication and authorization module for eSurge workers."""

from .auth_manager import (
    EnhancedApiKeyManager,
    InvalidApiKey,
    PermissionDenied,
    QuotaExceeded,
    RateLimitExceeded,
)
from .auth_models import (
    ApiKeyMetadata,
    ApiKeyPermissions,
    ApiKeyRole,
    ApiKeyStatus,
    AuditLogEntry,
    QuotaConfig,
    RateLimitConfig,
)
from .auth_storage import AuthStorage
from .worker_manager import AuthWorkerManager
from .zmq_client import AuthWorkerClient

__all__ = [
    "ApiKeyMetadata",
    "ApiKeyPermissions",
    "ApiKeyRole",
    "ApiKeyStatus",
    "AuditLogEntry",
    "AuthStorage",
    "AuthWorkerClient",
    "AuthWorkerManager",
    "EnhancedApiKeyManager",
    "InvalidApiKey",
    "PermissionDenied",
    "QuotaConfig",
    "QuotaExceeded",
    "RateLimitConfig",
    "RateLimitExceeded",
]
