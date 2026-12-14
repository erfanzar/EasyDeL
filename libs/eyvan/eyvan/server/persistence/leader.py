# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""PostgreSQL advisory-lock leadership for the global scheduler."""

from __future__ import annotations

import asyncio

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

_LOCK_OWNERSHIP_SQL = (
    "SELECT EXISTS ("
    "SELECT 1 FROM pg_locks "
    "WHERE locktype = 'advisory' AND granted AND pid = pg_backend_pid() "
    "AND objsubid = 1 AND ((classid::bigint << 32) | objid::bigint) = :lock_id)"
)


class PostgresAdvisoryLeader:
    """Hold a session-scoped advisory lock on one dedicated PostgreSQL connection."""

    def __init__(self, engine: AsyncEngine, *, lock_id: int = 0x4D4552494449414E):
        self.engine = engine
        self.lock_id = lock_id
        self._connection: AsyncConnection | None = None
        self._guard = asyncio.Lock()

    async def acquire(self) -> bool:
        async with self._guard:
            if self._connection is not None:
                try:
                    still_owned = bool(
                        await self._connection.scalar(text(_LOCK_OWNERSHIP_SQL), {"lock_id": self.lock_id})
                    )
                except BaseException as error:
                    conn, self._connection = self._connection, None
                    await self._discard_uncertain_connection(conn)
                    if not isinstance(error, Exception):
                        raise
                else:
                    if still_owned:
                        return True
                    conn, self._connection = self._connection, None
                    await conn.close()
            connection = await self.engine.connect()
            try:
                connection = await connection.execution_options(isolation_level="AUTOCOMMIT")
                acquired = bool(
                    await connection.scalar(text("SELECT pg_try_advisory_lock(:lock_id)"), {"lock_id": self.lock_id})
                )
            except BaseException:
                await self._discard_uncertain_connection(connection)
                raise
            if not acquired:
                await connection.close()
                return False
            self._connection = connection
            return True

    async def release(self) -> None:
        async with self._guard:
            if self._connection is None:
                return
            conn, self._connection = self._connection, None
            try:
                await conn.execute(text("SELECT pg_advisory_unlock(:lock_id)"), {"lock_id": self.lock_id})
            except BaseException:
                await self._discard_uncertain_connection(conn)
                raise
            else:
                await conn.close()

    @staticmethod
    async def _discard_uncertain_connection(connection: AsyncConnection) -> None:
        """Invalidate and close an uncertain checkout even if shutdown cancels cleanup."""

        async def discard() -> None:
            await connection.invalidate()
            await connection.close()

        cleanup = asyncio.create_task(discard())
        cancelled = False
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                cancelled = True
        cleanup.result()
        if cancelled:
            raise asyncio.CancelledError
