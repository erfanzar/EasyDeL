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
"""CLI script: chunked downloader for HuggingFace repos with many files (e.g. Zarr) to local or GCS."""

from __future__ import annotations

import contextlib
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

try:
    from . import _hf_common as _common
    from ._hf_common import DownloadItem, enable_hf_fast_transfer
except ImportError:  # direct script execution
    import _hf_common as _common  # type: ignore
    from _hf_common import DownloadItem, enable_hf_fast_transfer  # type: ignore

GiB = _common.GiB
_read_repos_file, _repo_out_dir_local, _repo_out_dir_gs = (
    _common.read_id_list,
    _common.repo_out_dir,
    _common.repo_out_uri,
)
_matches_any_glob, _iter_repo_files = _common.matches_any_glob, _common.iter_repo_tree_files
_run = _common.run_cmd


def _sync_payload(payload_dir: Path, dest: str | Path, *, dry_run: bool, gsutil_parallel: bool) -> None:
    _common.sync_payload(payload_dir, dest, dry_run=dry_run, gsutil_parallel=gsutil_parallel, runner=_run)


@dataclass
class ChunkedDownloadArgs:
    """CLI argument schema for the chunked HuggingFace repository downloader."""

    out_root: str = _common.arg_field(help="Destination root: local path (incl. gcsfuse mount) or gs://bucket/prefix.")
    repo_id: str = _common.arg_field(append=True, help="HF repo id (repeatable).")
    repos_file: str | None = _common.arg_field(None, help="File with one repo id per line.")
    repo_type: str = _common.arg_field("model", help="HF repo type (model|dataset|space).")
    revision: str | None = _common.arg_field(None, help="HF revision/branch/tag/commit (default: main).")
    token: str | None = _common.arg_field(None, help="HF token (or use HF_TOKEN env / `huggingface-cli login`).")
    staging_dir: str = _common.arg_field("/tmp/easydel-hf-stage", help="Local staging directory per repo batch.")
    chunk_gb: float = _common.arg_field(10.0, help="Target batch size in GiB.")
    download_workers: int = _common.arg_field(8, help="Parallel download threads per batch (1 to disable).")
    path_in_repo: str | None = _common.arg_field(None, help="Optional subfolder in the repo to download.")
    only_zarr: bool = _common.arg_field(False, help="Only download files under '*.zarr/' directories.")
    include: str = _common.arg_field(append=True, help="Glob to include (repeatable).")
    exclude: str = _common.arg_field(append=True, help="Glob to exclude (repeatable).")
    skip_existing: bool = _common.arg_field(False, help="Skip files that already exist (local out only).")
    force_download: bool = _common.arg_field(False, help="Re-download even if staging file exists.")
    local_files_only: bool = _common.arg_field(False, help="Do not download from HF Hub.")
    dry_run: bool = _common.arg_field(False, help="Print actions but do nothing.")
    continue_on_error: bool = _common.arg_field(False, help="Continue with remaining files if one download fails.")
    keep_staging: bool = _common.arg_field(False, help="Do not delete staging payload after each sync.")
    gsutil_parallel: bool = _common.arg_field(True, help="Use `gsutil -m` when syncing to gs:// destinations.")
    enable_hf_transfer: bool = _common.arg_field(False, help="Enable accelerated HF downloads (hf_transfer/hf_xet).")


def _sanitize_repo_id(repo_id: str) -> str:
    return repo_id.replace("/", "__").replace(":", "_")


def _should_keep_path(
    path: str, *, only_zarr: bool, include_globs: tuple[str, ...], exclude_globs: tuple[str, ...]
) -> bool:
    return (not only_zarr or ".zarr/" in path) and _common.passes_glob_filters(
        path, include_globs=include_globs, exclude_globs=exclude_globs
    )


def _warn_if_mnt_gcs_unmounted(out_root: Path) -> None:
    with contextlib.suppress(Exception):
        if str(out_root).startswith("/mnt/gcs") and not os.path.ismount("/mnt/gcs"):
            print(
                "warning: /mnt/gcs does not look mounted. Writing there without gcsfuse fills your root disk.\n"
                "tip: scripts/mount_gcsfuse.sh <bucket> /mnt/gcs",
                file=sys.stderr,
            )


def _download_batch(
    batch: list[DownloadItem],
    *,
    repo_id: str,
    repo_type: str,
    revision: str | None,
    token: str | None,
    staging_payload_dir: Path,
    download_workers: int,
    force_download: bool,
    local_files_only: bool,
    dry_run: bool,
    continue_on_error: bool,
) -> tuple[int, int]:
    """Download one size-bounded batch into ``staging_payload_dir`` and return ``(ok, failed)``."""
    if staging_payload_dir.exists():
        shutil.rmtree(staging_payload_dir)
    staging_payload_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        for item in batch:
            print(f"[dry-run] download {repo_id}:{item.path}")
        return len(batch), 0

    dl_kw = dict(
        repo_id=repo_id,
        repo_type=repo_type,
        revision=revision,
        token=token,
        local_dir=staging_payload_dir,
        force_download=force_download,
        local_files_only=local_files_only,
    )
    ok, failed = _common.download_files_parallel(
        batch,
        download_one=lambda item: hf_hub_download(filename=item.path, **dl_kw),
        item_label=lambda item: f"{repo_id}:{item.path}",
        workers=download_workers,
        continue_on_error=continue_on_error,
    )
    shutil.rmtree(staging_payload_dir / ".cache", ignore_errors=True)
    return ok, failed


def main(argv: list[str] | None = None) -> int:
    """Run the chunked HuggingFace repository downloader."""
    args = _common.parse_cli(
        ChunkedDownloadArgs, "Chunked HF repo downloader: stage ~N GiB, sync to GCS/local, repeat.", argv
    )
    if args.enable_hf_transfer and (warn := enable_hf_fast_transfer()):
        print(f"warning: {warn}", file=sys.stderr)
    if not (repo_ids := _common.collect_repo_ids(args.repo_id, repos_file=args.repos_file, read_ids=_read_repos_file)):
        raise SystemExit("No repos selected. Use --repo-id/--repos-file.")

    chunk_bytes = int(max(args.chunk_gb, 0.1) * GiB)
    staging_root = Path(args.staging_dir).expanduser().resolve()
    staging_root.mkdir(parents=True, exist_ok=True)
    out_root_is_gs = isinstance(args.out_root, str) and args.out_root.startswith("gs://")
    out_root_local = None if out_root_is_gs else Path(args.out_root).expanduser().resolve()
    if out_root_local is not None:
        out_root_local.mkdir(parents=True, exist_ok=True)
        _warn_if_mnt_gcs_unmounted(out_root_local)

    include_globs, exclude_globs, api, total_failed = (
        tuple(args.include),
        tuple(args.exclude),
        HfApi(token=args.token),
        0,
    )
    repo_kw = dict(repo_type=args.repo_type, revision=args.revision, token=args.token)
    dl_opts = dict(
        download_workers=args.download_workers,
        force_download=args.force_download,
        local_files_only=args.local_files_only,
        dry_run=args.dry_run,
        continue_on_error=args.continue_on_error,
    )
    for repo_idx, repo_id in enumerate(repo_ids, start=1):
        repo_tag = f"[{repo_idx}/{len(repo_ids)}] {repo_id}"
        dest: str | Path = (
            _repo_out_dir_gs(args.out_root, repo_id)
            if out_root_is_gs
            else _repo_out_dir_local(out_root_local or Path(args.out_root), repo_id)
        )
        print(f"{repo_tag} -> {dest}")
        repo_stage_root = staging_root / _sanitize_repo_id(repo_id)
        payload_dir = repo_stage_root / "payload"
        if repo_stage_root.exists() and not args.keep_staging:
            shutil.rmtree(repo_stage_root)
        repo_stage_root.mkdir(parents=True, exist_ok=True)

        batch: list[DownloadItem] = []
        batch_bytes = downloaded_ok = repo_failed = 0
        batch_num = 1

        def flush_batch(*, _rid: str = repo_id, _pdir: Path = payload_dir, _dst: str | Path = dest) -> None:
            nonlocal batch, batch_bytes, batch_num, downloaded_ok, repo_failed, total_failed
            if not batch:
                return
            print(f"  batch {batch_num}: {len(batch)} file(s), ~{batch_bytes / GiB:.2f} GiB")
            ok, failed = _download_batch(batch, repo_id=_rid, staging_payload_dir=_pdir, **repo_kw, **dl_opts)
            downloaded_ok, repo_failed, total_failed = downloaded_ok + ok, repo_failed + failed, total_failed + failed
            _sync_payload(_pdir, _dst, dry_run=args.dry_run, gsutil_parallel=args.gsutil_parallel)
            if not args.keep_staging and _pdir.exists():
                shutil.rmtree(_pdir)
            batch, batch_bytes, batch_num = [], 0, batch_num + 1

        try:
            for item in _iter_repo_files(api, repo_id, path_in_repo=args.path_in_repo, **repo_kw):
                if not _should_keep_path(
                    item.path, only_zarr=args.only_zarr, include_globs=include_globs, exclude_globs=exclude_globs
                ):
                    continue
                if args.skip_existing and isinstance(dest, Path):
                    dest_file = dest / item.path
                    with contextlib.suppress(OSError):
                        if dest_file.exists() and dest_file.stat().st_size == item.size:
                            continue
                if batch and (batch_bytes + item.size) > chunk_bytes:
                    flush_batch()
                batch.append(item)
                batch_bytes += item.size
            flush_batch()
        except Exception as exc:
            print(f"{repo_tag} [fatal]: {exc}", file=sys.stderr)
            if not args.continue_on_error:
                return 2
            total_failed, repo_failed = total_failed + 1, repo_failed + 1

        print(f"  done: downloaded_ok={downloaded_ok} failed={repo_failed}")
        if not args.keep_staging and repo_stage_root.exists():
            shutil.rmtree(repo_stage_root, ignore_errors=True)

    return 0 if total_failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
