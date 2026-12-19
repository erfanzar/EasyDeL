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

"""OpenAI- and Anthropic-compatible FastAPI server for eSurge inference engines."""

from easydel.workers.esurge.auth import (
    ApiKeyMetadata,
    ApiKeyPermissions,
    ApiKeyRole,
    ApiKeyStatus,
    AuthStorage,
    EnhancedApiKeyManager,
    PermissionDenied,
    QuotaConfig,
    QuotaExceeded,
    RateLimitConfig,
    RateLimitExceeded,
)

from ._streaming import ChatSSECodec, CompletionSSECodec, ResponsesSSECodec, StreamCodec, StreamingEndpointDriver
from .anthropic_endpoints import (
    AnthropicCountTokensRequest,
    AnthropicCountTokensResponse,
    AnthropicEndpointsMixin,
    AnthropicMessagesRequest,
    AnthropicMessagesResponse,
    AnthropicSSECodec,
    AnthropicUsage,
    create_anthropic_error_response,
)
from .api_server import ServerStatus, create_error_response, eSurgeAdapter, eSurgeApiServer
from .auth_endpoints import AuthEndpointsMixin, CreateApiKeyRequest, UpdateApiKeyRequest

__all__ = (
    "AnthropicCountTokensRequest",
    "AnthropicCountTokensResponse",
    "AnthropicEndpointsMixin",
    "AnthropicMessagesRequest",
    "AnthropicMessagesResponse",
    "AnthropicSSECodec",
    "AnthropicUsage",
    "ApiKeyMetadata",
    "ApiKeyPermissions",
    "ApiKeyRole",
    "ApiKeyStatus",
    "AuthEndpointsMixin",
    "AuthStorage",
    "ChatSSECodec",
    "CompletionSSECodec",
    "CreateApiKeyRequest",
    "EnhancedApiKeyManager",
    "PermissionDenied",
    "QuotaConfig",
    "QuotaExceeded",
    "RateLimitConfig",
    "RateLimitExceeded",
    "ResponsesSSECodec",
    "ServerStatus",
    "StreamCodec",
    "StreamingEndpointDriver",
    "UpdateApiKeyRequest",
    "create_anthropic_error_response",
    "create_error_response",
    "eSurgeAdapter",
    "eSurgeApiServer",
)
