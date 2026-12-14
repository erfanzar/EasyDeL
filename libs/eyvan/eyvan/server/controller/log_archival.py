# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Incremental log archival for running workloads."""

from __future__ import annotations

import json
from dataclasses import dataclass

from eyvan._internal.json_types import JsonObject, JsonValue
from eyvan.artifacts.managed import LOG_CHUNK_MAX_SEQUENCE, log_chunk_sequence, log_chunk_uri, log_chunk_uri_prefix
from eyvan.records import WorkloadRecord, WorkloadState
from eyvan.server.controller._support import logger, run_bounded
from eyvan.server.controller.settlement import _encode_jsonl, _parse_ranks
from eyvan.server.service.errors import ConflictError
from eyvan.worker.runtime.log_records import LOG_CHUNK_HEADER_KEY, LOG_CHUNK_VERSION

_ARCHIVABLE_WORKLOAD_STATES = frozenset({WorkloadState.RUNNING})
_CHUNK_RECOVERY_PAGE = 256
_CHUNK_RECOVERY_MAX_PAGES = LOG_CHUNK_MAX_SEQUENCE // _CHUNK_RECOVERY_PAGE + 2


@dataclass(slots=True)
class _LogChunkProgress:
    """In-memory cursor for one attempt's incremental archive (recovered from storage when absent)."""

    sequence: int
    cursor: str
    exhausted: bool = False


class _ControllerLogArchival:
    """Incremental log archival so running workload logs survive host preemption."""

    async def archive_running_logs_once(self) -> int:
        if self.artifact_access is None:
            return 0
        limit = max(int(self.settings.log_archive_chunk_lines), 1)
        async with self.repository.transaction() as tx:
            cands = [
                w
                for w in await tx.list_workloads(states=_ARCHIVABLE_WORKLOAD_STATES)
                if w.remote_id is not None and w.lease_id is not None and not w.spec.secret_mounts
            ]
        live = {(w.id, w.attempt) for w in cands}
        for key in [k for k in self._log_chunk_progress if k not in live]:
            del self._log_chunk_progress[key]
        if not cands:
            return 0

        async def archive(wl: WorkloadRecord) -> bool:
            async with self._log_archive_lock(wl.id, wl.attempt):
                try:
                    return await self._archive_log_chunk(wl, limit=limit)
                except Exception:
                    logger.warning("could not archive live logs for %s", wl.id, exc_info=True)
                    return False

        return sum(await run_bounded(cands, archive, concurrency=max(int(self.settings.log_archive_concurrency), 1)))

    async def _archive_log_chunk(self, wl: WorkloadRecord, *, limit: int) -> bool:
        key = (wl.id, wl.attempt)
        if (progress := self._log_chunk_progress.get(key)) is None:
            progress = self._log_chunk_progress[key] = await self._recover_log_chunk_progress(wl)
        if progress.sequence > LOG_CHUNK_MAX_SEQUENCE:
            if not progress.exhausted:
                progress.exhausted = True
                logger.warning(
                    "log chunk sequence exhausted for %s attempt %d; live output is no longer being archived",
                    wl.id,
                    wl.attempt,
                )
            return False

        page = await self.workload_log_page(wl.id, after=progress.cursor, limit=limit, live_only=True)
        if isinstance(attempt := page.get("attempt"), int) and attempt != wl.attempt:
            del self._log_chunk_progress[key]
            return False
        next_cursor = page.get("next_cursor") if isinstance(page.get("next_cursor"), str) else ""
        if not isinstance(records := page.get("records"), list) or not records:
            if next_cursor:
                progress.cursor = next_cursor
            return False

        trunc: list[JsonValue] = list(sorted(_parse_ranks(page.get("truncated_ranks"))))
        header: JsonObject = {
            "version": LOG_CHUNK_VERSION,
            "sequence": progress.sequence,
            "attempt": wl.attempt,
            "cursor": next_cursor,
            "unavailable": bool(page.get("unavailable")),
            "truncated_ranks": trunc,
            "detail": page.get("detail") if isinstance(page.get("detail"), str) else "",
        }
        lines: list[JsonValue] = [[LOG_CHUNK_HEADER_KEY, header], *(r for r in records if isinstance(r, dict))]
        uri = log_chunk_uri(wl.id, wl.attempt, progress.sequence)
        try:
            await self._upload_log_artifact(wl, uri, _encode_jsonl(lines))
        except ConflictError:
            logger.warning("log chunk %s already exists with different content; re-reading position", uri)
            del self._log_chunk_progress[key]
            return False
        progress.cursor = next_cursor
        progress.sequence = progress.sequence + 1
        return True

    async def _last_log_chunk_cursor(self, wl: WorkloadRecord) -> str:
        if self.artifact_access is None:
            return ""
        if (progress := self._log_chunk_progress.get((wl.id, wl.attempt))) is not None:
            return progress.cursor
        try:
            return (await self._recover_log_chunk_progress(wl)).cursor
        except Exception:
            logger.warning("could not read the chunk archive position for %s", wl.id, exc_info=True)
            return ""

    async def _list_log_chunks(self, wl: WorkloadRecord) -> list[tuple[int, str]]:
        prefix = after = log_chunk_uri_prefix(wl.id, wl.attempt)
        found: dict[int, str] = {}
        async with self._read_session() as tx:
            for _ in range(_CHUNK_RECOVERY_MAX_PAGES):
                rows = await tx.list_managed_artifacts_page(
                    org_id=wl.org_id, project_id=wl.project_id, after_uri=after, limit=_CHUNK_RECOVERY_PAGE
                )
                if not rows:
                    break
                matching = [row for row in rows if row.uri.startswith(prefix)]
                for row in matching:
                    if (seq := log_chunk_sequence(row.uri, wl.id, wl.attempt)) is not None:
                        found[seq] = row.uri
                if len(matching) < len(rows):
                    break
                after = rows[-1].uri
            else:
                raise RuntimeError(
                    f"chunk archive scan incomplete for {wl.id} attempt {wl.attempt} "
                    f"after {_CHUNK_RECOVERY_MAX_PAGES} pages"
                )
        return [(seq, found[seq]) for seq in sorted(found)]

    async def _recover_log_chunk_progress(self, wl: WorkloadRecord) -> _LogChunkProgress:
        if not (chunks := await self._list_log_chunks(wl)):
            return _LogChunkProgress(sequence=0, cursor="")
        last_seq, last_uri = chunks[-1]
        cursor = ""
        try:
            payload = await self._read_managed_blob(wl, last_uri)
        except Exception:
            logger.warning("could not read the last log chunk %s to resume from it", last_uri, exc_info=True)
        else:
            if first := next((ln for ln in payload.decode(errors="replace").splitlines() if ln.strip()), ""):
                try:
                    entry = json.loads(first)
                except ValueError:
                    entry = None
                if (
                    isinstance(entry, list)
                    and len(entry) == 2
                    and entry[0] == LOG_CHUNK_HEADER_KEY
                    and isinstance(entry[1], dict)
                ):
                    cursor = entry[1]["cursor"] if isinstance(entry[1].get("cursor"), str) else ""
        return _LogChunkProgress(sequence=last_seq + 1, cursor=cursor)


__all__ = ("_ControllerLogArchival",)
