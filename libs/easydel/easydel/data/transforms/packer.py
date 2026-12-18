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

"""Row-aware best-fit window packer for precomputed embeds-only VLM data packs."""

from __future__ import annotations

import typing as tp

from .collators import _as_list

if tp.TYPE_CHECKING:
    from collections.abc import Iterable, Iterator


def _row_tokens(row: dict) -> int:
    return len(row["input_ids"])


def _row_embed_rows(row: dict) -> int:
    return int(sum(int(x) for x in _as_list(row.get("embed_n_tok"))))


class EmbedsWindowPacker:
    """Stateful row-aware best-fit packer feeding :func:`collate_packed_embeds`.

    Packs whole rows into ``n_windows`` bins of capacity ``seq_len`` subject to a per-batch
    ``max_embed_rows`` budget, carrying unplaced rows across :meth:`emit` calls until :meth:`flush`.
    """

    def __init__(self, n_windows: int, seq_len: int, max_embed_rows: int, strategy: str = "best_fit"):
        if n_windows < 1:
            raise ValueError(f"n_windows must be >= 1, got {n_windows}")
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if max_embed_rows < 0:
            raise ValueError(f"max_embed_rows must be >= 0, got {max_embed_rows}")
        if strategy != "best_fit":
            raise NotImplementedError(
                f"packing strategy {strategy!r} is not implemented; only 'best_fit' is available. "
                "first_fit_decreasing / lookahead are a reserved seam -- measure best-fit padding "
                "waste before building a tighter policy."
            )
        self.n_windows = n_windows
        self.seq_len = seq_len
        self.max_embed_rows = max_embed_rows
        self.strategy = strategy
        self._carry: list[dict] = []

    def __len__(self) -> int:
        return len(self._carry)

    def push(self, rows: Iterable[dict]) -> None:
        """Admit rows into the carry buffer, rejecting any row exceeding ``seq_len`` or ``max_embed_rows``."""
        for r in rows:
            tok = _row_tokens(r)
            if tok > self.seq_len:
                raise ValueError(
                    f"unpackable row: input_ids length {tok} exceeds seq_len {self.seq_len} -- an "
                    "oversized row can never fit a window and would starve in carry forever; raise "
                    "seq_len, route to a larger bucket, or truncate TEXT before packing"
                )
            emb = _row_embed_rows(r)
            if emb > self.max_embed_rows:
                raise ValueError(
                    f"unpackable row: {emb} image-embed rows exceed max_embed_rows "
                    f"{self.max_embed_rows} -- the row's embeds can never fit one batch's embed "
                    "budget; raise max_embed_rows for this bucket"
                )
            self._carry.append(r)

    def emit(self) -> list[list[dict]]:
        """Pack the carry buffer into up to ``n_windows`` best-fit bins and retain leftover rows."""
        bins: list[list[dict]] = [[] for _ in range(self.n_windows)]
        used_tok = [0] * self.n_windows
        batch_embed = 0
        leftover: list[dict] = []

        for r in self._carry:
            tok = _row_tokens(r)
            emb = _row_embed_rows(r)
            if batch_embed + emb > self.max_embed_rows:
                leftover.append(r)
                continue
            best = -1
            best_rem = self.seq_len + 1
            for bi in range(self.n_windows):
                rem = self.seq_len - used_tok[bi]
                if tok <= rem < best_rem:
                    best, best_rem = bi, rem
            if best < 0:
                leftover.append(r)
                continue
            bins[best].append(r)
            used_tok[best] += tok
            batch_embed += emb

        self._carry = leftover
        return [b for b in bins if b]

    def flush(self) -> Iterator[list[list[dict]]]:
        """Drain the carry buffer by repeatedly calling :meth:`emit` until empty."""
        while self._carry:
            before = len(self._carry)
            packs = self.emit()
            if len(self._carry) >= before:
                raise RuntimeError(
                    "flush made no progress draining the carry -- this should be impossible given "
                    "the push admission guards; report as a packer bug"
                )
            yield packs
