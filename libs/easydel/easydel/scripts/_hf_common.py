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
"""Shared helpers for HuggingFace download and conversion CLI scripts."""

from __future__ import annotations

import fnmatch
import importlib.util
import os
import re
import shlex
import subprocess
import sys
import typing as tp
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import MISSING, dataclass, field
from pathlib import Path

GiB = 1024**3
_T = tp.TypeVar("_T")


@dataclass(frozen=True)
class RepoFile:
    """Lightweight ``(name, size)`` record for a file in a HuggingFace repository."""

    name: str
    size: int | None


@dataclass(frozen=True)
class DownloadItem:
    """Lightweight ``(path, size)`` record for a file queued in a chunked download batch."""

    path: str
    size: int


def arg_field(default: tp.Any = MISSING, *, help: str, append: bool = False, aliases: list[str] | None = None) -> tp.Any:  # noqa: A002
    """Create a dataclass CLI field with ``help`` metadata and optional ``append`` action."""
    meta: dict[str, tp.Any] = {"help": help}
    if append:
        return field(default_factory=list, metadata={**meta, "action": "append"})
    if aliases:
        meta["aliases"] = aliases
    return field(metadata=meta) if default is MISSING else field(default=default, metadata=meta)


def parse_cli(
    args_cls: type[_T], description: str, argv: list[str] | None = None, *, return_remaining: bool = False
) -> tp.Any:
    """Parse CLI arguments into ``args_cls`` via ``DataClassArgumentParser``."""
    from eformer.aparser import DataClassArgumentParser

    parser = DataClassArgumentParser(args_cls, description=description)
    if return_remaining:
        return parser.parse_args_into_dataclasses(args=argv, return_remaining_strings=True, look_for_args_file=False)
    return parser.parse_args_into_dataclasses(args=argv, look_for_args_file=False)[0]


def is_remote_uri(location: str | os.PathLike) -> bool:
    """Return ``True`` when ``location`` is a URI such as ``gs://bucket/prefix``."""
    return "://" in str(location)


def strip_comment(line: str) -> str:
    """Strip a trailing ``# ...`` comment and surrounding whitespace from one line."""
    return line.split("#", 1)[0].strip()


def read_id_list(path: str | os.PathLike) -> list[str]:
    """Read one non-empty, comment-free identifier per line from ``path``."""
    return [cleaned for raw in Path(path).read_text(encoding="utf-8").splitlines() if (cleaned := strip_comment(raw))]


def dedupe_preserve_order(items: Iterable[_T]) -> list[_T]:
    """Deduplicate hashable ``items`` while preserving first-seen order."""
    return list(dict.fromkeys(items))


def matches_any_glob(name: str, globs: tuple[str, ...]) -> bool:
    """Return ``True`` when ``name`` matches at least one fnmatch pattern in ``globs``."""
    return any(fnmatch.fnmatch(name, pattern) for pattern in globs)


def passes_glob_filters(name: str, *, include_globs: tuple[str, ...], exclude_globs: tuple[str, ...]) -> bool:
    """Return ``True`` when ``name`` matches ``include_globs`` (if set) and no ``exclude_globs``."""
    return (not include_globs or matches_any_glob(name, include_globs)) and not (
        exclude_globs and matches_any_glob(name, exclude_globs)
    )


def repo_out_dir(out_root: Path, repo_id: str) -> Path:
    """Return ``out_root/owner/name`` for qualified ``repo_id``, else ``out_root/repo_id``."""
    return out_root.joinpath(*repo_id.split("/", 1))


def repo_out_uri(out_root: str, repo_id: str) -> str:
    """Return ``out_root/owner/name`` (or ``out_root/repo_id``) for a remote URI root."""
    return f"{out_root.rstrip('/')}/{'/'.join(repo_id.split('/', 1))}"


def parse_collection(value: str) -> tuple[str, str]:
    """Parse a HuggingFace collection URL or ``owner/slug`` string into ``(owner, slug)``."""
    if not (value := value.strip()):
        raise ValueError("Empty collection value")
    if value.startswith(("http://", "https://")):
        if not (match := re.search(r"/collections/([^/]+)/([^/?#]+)", value)):
            raise ValueError(f"Could not parse collection URL: {value!r}")
        return match.group(1), match.group(2)
    if "/" not in value:
        raise ValueError(f"Expected collection as 'owner/slug' or URL, got: {value!r}")
    owner, slug = value.split("/", 1)
    return owner, slug


def fetch_collection_repo_ids(owner: str, slug: str, *, timeout_s: int = 30) -> list[str]:
    """Fetch model repository IDs from a HuggingFace collection API endpoint."""
    import requests

    data = requests.get(f"https://huggingface.co/api/collections/{owner}/{slug}", timeout=timeout_s).json()
    return [
        rid
        for item in data.get("items", [])
        if item.get("repoType") == "model" and isinstance(rid := item.get("id"), str) and rid
    ]


def collect_repo_ids(
    repo_ids: Iterable[str],
    *,
    repos_file: str | os.PathLike | None = None,
    collections: Iterable[str] = (),
    match_repo: Iterable[str] = (),
    read_ids: Callable[[str | os.PathLike], list[str]] = read_id_list,
    parse_col: Callable[[str], tuple[str, str]] = parse_collection,
    fetch_col: Callable[[str, str], list[str]] = fetch_collection_repo_ids,
) -> list[str]:
    """Combine CLI repo IDs, optional list file, and HF collections, deduplicating and filtering."""
    collected = [rid for rid in repo_ids if rid]
    if repos_file:
        collected.extend(read_ids(repos_file))
    for col in collections:
        collected.extend(fetch_col(*parse_col(col)))
    result, substrings = dedupe_preserve_order(collected), list(match_repo)
    return [rid for rid in result if any(s in rid for s in substrings)] if substrings else result


def iter_repo_tree_files(
    api: tp.Any, repo_id: str, *, repo_type: str, revision: str | None, token: str | None, path_in_repo: str | None
) -> Iterable[DownloadItem]:
    """Yield :class:`DownloadItem` records for every file in a HuggingFace repo subtree."""
    from huggingface_hub.hf_api import RepoFile as HfRepoFile

    tree = api.list_repo_tree(
        repo_id=repo_id, path_in_repo=path_in_repo, recursive=True, revision=revision, repo_type=repo_type, token=token
    )
    for item in tree:
        if isinstance(item, HfRepoFile):
            yield DownloadItem(path=item.path, size=int(item.size))


def run_cmd(cmd: list[str], *, dry_run: bool) -> None:
    """Execute ``cmd`` via ``subprocess.run(..., check=True)`` or print it when ``dry_run`` is set."""
    if dry_run:
        print(f"[dry-run] {shlex.join(cmd)}")
    else:
        subprocess.run(cmd, check=True)


def sync_payload(
    payload_dir: Path,
    dest: str | Path,
    *,
    dry_run: bool,
    gsutil_parallel: bool,
    runner: Callable[..., None] = run_cmd,
) -> None:
    """Sync a local staging directory to a ``gs://`` URI via ``gsutil rsync`` or local dir via ``rsync``."""
    if isinstance(dest, str) and dest.startswith("gs://"):
        runner(["gsutil", *(["-m"] if gsutil_parallel else []), "rsync", "-r", str(payload_dir), dest], dry_run=dry_run)
        return
    dest_path = Path(dest).expanduser().resolve()
    dest_path.mkdir(parents=True, exist_ok=True)
    runner(["rsync", "-a", f"{payload_dir}/", f"{dest_path}/"], dry_run=dry_run)


def download_files_parallel(
    items: list[_T],
    *,
    download_one: Callable[[_T], None],
    item_label: Callable[[_T], str],
    workers: int,
    continue_on_error: bool,
) -> tuple[int, int]:
    """Run ``download_one`` over ``items`` sequentially or via a thread pool, returning ``(ok, failed)``."""
    ok = failed = 0
    max_workers = max(int(workers), 1)

    def _run_pairs(
        pairs: Iterable[tuple[_T, Callable[[], tp.Any]]], on_abort: Callable[[], None] = lambda: None
    ) -> tuple[int, int]:
        nonlocal ok, failed
        for item, call in pairs:
            try:
                call()
                ok += 1
            except Exception as exc:
                failed += 1
                print(f"[fail] {item_label(item)}: {exc}", file=sys.stderr)
                if not continue_on_error:
                    on_abort()
                    raise
        return ok, failed

    if max_workers == 1 or len(items) <= 1:
        return _run_pairs((item, lambda i=item: download_one(i)) for item in items)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(download_one, item): item for item in items}
        return _run_pairs(((futs[f], f.result) for f in as_completed(futs)), lambda: [p.cancel() for p in futs])


def enable_hf_fast_transfer() -> str | None:
    """Enable accelerated HuggingFace downloads in-process (``hf_transfer`` or Xet), returning any warning."""
    from huggingface_hub import constants

    pkg, attr, val = (
        ("hf_transfer", "HF_HUB_ENABLE_HF_TRANSFER", True)
        if hasattr(constants, "HF_HUB_ENABLE_HF_TRANSFER")
        else ("hf_xet", "HF_HUB_DISABLE_XET", False)
    )
    if importlib.util.find_spec(pkg) is None:
        return f"`{pkg}` is not installed; accelerated downloads require the optional {pkg} package."
    setattr(constants, attr, val)
    return None
