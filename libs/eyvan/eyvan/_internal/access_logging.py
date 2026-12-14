# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Uvicorn and HTTPX access logging that redacts resumable cursors and credentials."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from copy import copy
from urllib.parse import parse_qsl, urlencode

from uvicorn.logging import AccessFormatter

from eyvan._internal.json_types import JsonObject, JsonValue

CURSOR_QUERY_PARAMETERS: frozenset[str] = frozenset({"after", "cursor"})
CREDENTIAL_QUERY_PARAMETERS: frozenset[str] = frozenset(
    {"access_token", "api_key", "apikey", "id_token", "password", "refresh_token", "secret", "sig", "signature", "token"}
)
REDACTED_QUERY_PARAMETERS: frozenset[str] = CURSOR_QUERY_PARAMETERS | CREDENTIAL_QUERY_PARAMETERS
REDACTED_QUERY_VALUE = "REDACTED"
REDACTED_URL_LOGGERS: tuple[str, ...] = ("uvicorn.access", "httpx")

_SKIP_ARGUMENT_TYPES = (bool, int, float, complex, bytes, bytearray, list, tuple, set, frozenset, dict)
_ACCESS_FORMAT = '%(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s'
_DEFAULT_FORMAT = "%(levelprefix)s %(message)s"
_REDACTING_ACCESS_FORMATTER = "eyvan._internal.access_logging.RedactingAccessFormatter"
_QUERY_REDACTION_FILTER = "eyvan._internal.access_logging.QueryRedactionFilter"


def redact_request_target(target: str) -> str:
    """Return ``target`` with sensitive query-parameter values replaced by ``REDACTED``."""

    path, separator, query = target.partition("?")
    if not separator or not query:
        return target
    parameters = parse_qsl(query, keep_blank_values=True)
    if not any(value and name.lower() in REDACTED_QUERY_PARAMETERS for name, value in parameters):
        return target
    encoded = urlencode(
        [
            (name, REDACTED_QUERY_VALUE if value and name.lower() in REDACTED_QUERY_PARAMETERS else value)
            for name, value in parameters
        ]
    )
    return f"{path}?{encoded}"


def _redacted_argument(value: object) -> object:
    if value is None or isinstance(value, _SKIP_ARGUMENT_TYPES):
        return value
    if isinstance(value, str):
        text = value
    else:
        try:
            text = str(value)
        except Exception:
            return value
    redacted = redact_request_target(text)
    return redacted if redacted != text else value


def _redacted_record(record: logging.LogRecord) -> logging.LogRecord:
    arguments = record.args
    if isinstance(arguments, tuple):
        redacted: tuple[object, ...] | dict[str, object] = tuple(_redacted_argument(item) for item in arguments)
        changed = any(new is not old for new, old in zip(redacted, arguments, strict=True))
    elif isinstance(arguments, dict):
        redacted = {key: _redacted_argument(item) for key, item in arguments.items()}
        changed = any(val is not arguments[key] for key, val in redacted.items())
    else:
        return record
    if not changed:
        return record
    duplicate = copy(record)
    duplicate.args = redacted
    return duplicate


class QueryRedactionFilter(logging.Filter):
    """Strip sensitive query values from log records in place before handling."""

    def filter(self, record: logging.LogRecord) -> bool:
        redacted = _redacted_record(record)
        if redacted is not record:
            record.args = redacted.args
        return True


class RedactingAccessFormatter(AccessFormatter):
    """Uvicorn access formatter that redacts sensitive query values."""

    def format(self, record: logging.LogRecord) -> str:
        return super().format(_redacted_record(record))


def uvicorn_log_config(level: str = "INFO", extra_loggers: Mapping[str, JsonValue] | None = None) -> JsonObject:
    """Return uvicorn's logging dictConfig with query-redacting access formatting."""

    configured_level = level.upper()
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "filters": {"redact_query": {"()": _QUERY_REDACTION_FILTER}},
        "formatters": {
            "default": {"()": "uvicorn.logging.DefaultFormatter", "fmt": _DEFAULT_FORMAT, "use_colors": None},
            "access": {"()": _REDACTING_ACCESS_FORMATTER, "fmt": _ACCESS_FORMAT},
        },
        "handlers": {
            "default": {"formatter": "default", "class": "logging.StreamHandler", "stream": "ext://sys.stderr"},
            "access": {"formatter": "access", "class": "logging.StreamHandler", "stream": "ext://sys.stdout"},
        },
        "loggers": {
            "uvicorn": {"handlers": ["default"], "level": configured_level, "propagate": False},
            "uvicorn.error": {"level": configured_level},
            "uvicorn.access": {
                "handlers": ["access"],
                "filters": ["redact_query"],
                "level": configured_level,
                "propagate": False,
            },
            **{name: {"filters": ["redact_query"]} for name in REDACTED_URL_LOGGERS if name != "uvicorn.access"},
            **dict(extra_loggers or {}),
        },
    }


__all__ = (
    "CREDENTIAL_QUERY_PARAMETERS",
    "CURSOR_QUERY_PARAMETERS",
    "REDACTED_QUERY_PARAMETERS",
    "REDACTED_QUERY_VALUE",
    "REDACTED_URL_LOGGERS",
    "QueryRedactionFilter",
    "RedactingAccessFormatter",
    "redact_request_target",
    "uvicorn_log_config",
)
