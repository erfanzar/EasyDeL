# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Built-in setup step that installs EasyDeL from a git branch, tag, or commit.

Delegates to :mod:`eyvan.assistant_knowledge.runtime` while keeping the SDK
surface and the bundled ``easydel_setup.sh`` resource path backwards-compatible.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from eyvan.assistant_knowledge import runtime as _runtime
from eyvan.assistant_knowledge.runtime import (
    ACCELERATORS,
    DEFAULT_BRANCH,
    DEFAULT_REPO,
    parse_advertised_refs,
    repository_url,
)
from eyvan.records import WorkloadSetup

#: The bash step shipped inline with every job that uses ``EasyDeLSetup``.
SCRIPT_PATH = Path(__file__).with_name("easydel_setup.sh")

__all__ = [
    "ACCELERATORS",
    "DEFAULT_BRANCH",
    "DEFAULT_REPO",
    "SCRIPT_PATH",
    "EasyDeLSetup",
    "parse_advertised_refs",
    "repository_url",
    "resolve_commit",
]


def _fetch_advertised_refs(repository: str) -> bytes:
    """Download the ref advertisement of an ``https://`` git repository."""

    return _runtime._fetch_advertised_refs(repository)


def resolve_commit(repository: str, ref: str) -> str:
    """Return the commit a branch or tag names now; a full commit is returned as is."""

    return _runtime.resolve_commit(repository, ref, fetcher=_fetch_advertised_refs)


@dataclass(frozen=True, slots=True)
class EasyDeLSetup(_runtime.EasyDeLSetup):
    """Install EasyDeL on every host of a job, before it starts.

    Re-exports :class:`eyvan.assistant_knowledge.runtime.EasyDeLSetup` while
    binding ``resolve_commit`` through this module's :func:`_fetch_advertised_refs`
    for full SDK backwards compatibility.
    """

    def to_workload_setup(self) -> WorkloadSetup:  # type: ignore[override]
        """Resolve ``branch`` and return the setup step every host runs."""

        repository = self.repository_url
        commit = resolve_commit(repository, self.branch)
        args: tuple[str, ...] = ("--repo", repository, "--ref", commit, "--accelerator", self.accelerator)
        if self.torch_cpu:
            args += ("--torch-cpu",)

        return WorkloadSetup(script=SCRIPT_PATH.read_text(encoding="utf-8"), args=args)
