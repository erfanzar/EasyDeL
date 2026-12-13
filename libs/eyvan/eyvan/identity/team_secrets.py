# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Password hashing (stdlib scrypt), bearer-token minting, and sign-in throttling for team mode."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import threading
import time
import typing as tp

TEAM_TOKEN_PREFIX = "eyv_"
TEAM_SESSION_COOKIE = "__Host-eyvan_team_session"
LOOPBACK_TEAM_SESSION_COOKIE = "eyvan_team_session"
MIN_PASSWORD_LENGTH, MAX_PASSWORD_LENGTH = 10, 1024
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P, _SCRYPT_MAXMEM = 2**15, 8, 1, 64 * 1024 * 1024
_SALT_BYTES, _KEY_BYTES = 16, 32


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, maxmem=_SCRYPT_MAXMEM, dklen=_KEY_BYTES)


def validate_password(password: str) -> None:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"password must be at least {MIN_PASSWORD_LENGTH} characters")
    if len(password) > MAX_PASSWORD_LENGTH:
        raise ValueError(f"password must be at most {MAX_PASSWORD_LENGTH} characters")


def hash_password(password: str) -> str:
    validate_password(password)
    salt = secrets.token_bytes(_SALT_BYTES)
    key = _scrypt(password, salt, _SCRYPT_N, _SCRYPT_R, _SCRYPT_P)
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${_b64(salt)}${_b64(key)}"


_DUMMY_HASH = f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${_b64(b'0' * _SALT_BYTES)}${_b64(b'0' * _KEY_BYTES)}"


def verify_password(password: str, encoded: str | None) -> bool:
    """Constant-time check; ``None`` or a malformed hash is a timed mismatch."""
    try:
        scheme, n, r, p, salt, key = (encoded or _DUMMY_HASH).split("$")
        if scheme != "scrypt":
            raise ValueError
        salt_b = base64.urlsafe_b64decode(salt + "=" * (-len(salt) % 4))
        key_b = base64.urlsafe_b64decode(key + "=" * (-len(key) % 4))
        actual = _scrypt(password[:MAX_PASSWORD_LENGTH], salt_b, int(n), int(r), int(p))
    except (ValueError, TypeError):
        return False
    return encoded is not None and hmac.compare_digest(actual, key_b)


def token_hash(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def new_secret(prefix: str = TEAM_TOKEN_PREFIX) -> tuple[str, str]:
    raw = f"{prefix}{_b64(secrets.token_bytes(32))}"
    return raw, token_hash(raw)


def is_team_token(raw: str) -> bool:
    return raw.startswith(TEAM_TOKEN_PREFIX) and 20 <= len(raw) <= 128


class SignInThrottle:
    """Bounded per-key fixed-window throttle on failed sign-ins in this process."""

    def __init__(self, *, limit: int = 5, window_s: float = 60.0, clock: tp.Callable[[], float] = time.monotonic):
        self.limit, self.window_s, self._clock = limit, window_s, clock
        self._failures: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, key: str, now: float) -> list[float]:
        kept = [t for t in self._failures.get(key, ()) if now - t < self.window_s]
        if kept:
            self._failures[key] = kept
        else:
            self._failures.pop(key, None)
        return kept

    def blocked(self, key: str) -> bool:
        with self._lock:
            return len(self._recent(key, self._clock())) >= self.limit

    def failed(self, key: str) -> None:
        with self._lock:
            now = self._clock()
            self._failures[key] = [*self._recent(key, now), now]
            if len(self._failures) > 10_000:
                self._failures.pop(next(iter(self._failures)))

    def succeeded(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)
