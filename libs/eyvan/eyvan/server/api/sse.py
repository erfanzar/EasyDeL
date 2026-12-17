# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Server-sent event framing and non-buffering response headers."""

from __future__ import annotations

import json
import typing as tp

from fastapi.responses import StreamingResponse

KEEPALIVE_FRAME = ": keep-alive\n\n"
_STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def sse_frame(*, data: object, event: str | None = None, identifier: str | None = None) -> str:
    """Render one compact single-line JSON server-sent event."""

    lines = []
    if identifier is not None:
        lines.append(f"id: {identifier}")
    if event is not None:
        lines.append(f"event: {event}")
    lines.append(f"data: {json.dumps(data, separators=(',', ':'))}")
    return "\n".join(lines) + "\n\n"


def sse_response(source: tp.AsyncIterator[str]) -> StreamingResponse:
    """Wrap an already-authorized SSE frame generator in a streaming response."""

    return StreamingResponse(source, media_type="text/event-stream", headers=dict(_STREAM_HEADERS))


__all__ = ("KEEPALIVE_FRAME", "sse_frame", "sse_response")
