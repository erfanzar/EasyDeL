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
"""CLI script to download large non-PyTorch HuggingFace weight files to a local directory or gcsfuse mount."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

try:
    from . import _hf_common as _common
    from ._hf_common import RepoFile, enable_hf_fast_transfer
except ImportError:  # direct script execution
    import _hf_common as _common  # type: ignore
    from _hf_common import RepoFile, enable_hf_fast_transfer  # type: ignore

DEFAULT_EXCLUDE_FILE_GLOBS = tuple(
    "*.md *.txt *.rst *.png *.jpg *.jpeg *.gif *.webp *.svg *.json *.yaml *.yml *.toml".split()
)
PYTORCH_WEIGHT_GLOBS = ("*.bin", "*.bin.*", "*.pt", "*.pth", "*.ckpt", "*.safetensors", "*.safetensors.*")

_read_models_file, _parse_collection = _common.read_id_list, _common.parse_collection
_fetch_collection_repo_ids, _matches_any_glob, _repo_out_dir = (
    _common.fetch_collection_repo_ids,
    _common.matches_any_glob,
    _common.repo_out_dir,
)


@dataclass
class LargeWeightsArgs:
    """CLI argument schema for the large-weight HuggingFace downloader."""

    out_root: str = _common.arg_field(help="Output root directory (e.g. /mnt/gcs/weights).")
    repo_id: str = _common.arg_field(append=True, help="Model repo id (repeatable).")
    repos_file: str | None = _common.arg_field(None, help="File with one repo id per line.")
    collection: str = _common.arg_field(append=True, help="HF collection URL or 'owner/slug' (repeatable).")
    revision: str | None = _common.arg_field(None, help="Repo revision to download from (default: main).")
    token: str | None = _common.arg_field(None, help="HF token (or use HF_TOKEN env / hf auth login).")
    cache_dir: str | None = _common.arg_field(None, help="HF cache dir (e.g. /mnt/gcs/hf-cache).")
    min_size_mb: int = _common.arg_field(500, help="Only download files at/above this size (MiB).")
    include: str = _common.arg_field(append=True, help="Glob to include (repeatable, e.g. '*.gguf').")
    exclude: str = _common.arg_field(append=True, help="Glob to exclude (repeatable, e.g. '*.json').")
    include_pytorch: bool = _common.arg_field(False, help="Also allow PyTorch weights (.bin/.safetensors/.pt).")
    match_repo: str = _common.arg_field(append=True, help="Only process repos whose id contains this substring.")
    dry_run: bool = _common.arg_field(False, help="Print what would be downloaded, but do nothing.")
    continue_on_error: bool = _common.arg_field(False, help="Continue with remaining repos if one download fails.")
    enable_hf_transfer: bool = _common.arg_field(False, help="Enable accelerated HF downloads (hf_transfer/hf_xet).")


def _should_keep_file(
    filename: str,
    size: int | None,
    *,
    min_size_bytes: int,
    include_globs: tuple[str, ...],
    exclude_globs: tuple[str, ...],
) -> bool:
    if not _common.passes_glob_filters(filename, include_globs=include_globs, exclude_globs=exclude_globs):
        return False
    return bool(include_globs) if size is None else size >= min_size_bytes


def main(argv: list[str] | None = None) -> int:
    """Download large non-PyTorch weight files from HuggingFace repos."""
    args = _common.parse_cli(LargeWeightsArgs, "Download large (non-PyTorch) HF weight files to GCS or local dir.", argv)
    if args.enable_hf_transfer and (warn := enable_hf_fast_transfer()):
        print(f"Warning: {warn}", file=sys.stderr)

    out_root = Path(args.out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    repo_ids = _common.collect_repo_ids(
        args.repo_id,
        repos_file=args.repos_file,
        collections=args.collection,
        match_repo=args.match_repo,
        read_ids=_read_models_file,
        parse_col=_parse_collection,
        fetch_col=_fetch_collection_repo_ids,
    )
    if not repo_ids:
        raise SystemExit("No repos selected. Use --repo-id/--repos-file/--collection (and optional --match-repo).")

    include_globs = tuple(args.include)
    exclude_globs = (
        tuple(args.exclude) + (() if args.include_pytorch else PYTORCH_WEIGHT_GLOBS) + DEFAULT_EXCLUDE_FILE_GLOBS
    )
    min_size_bytes, api = int(args.min_size_mb) * 1024 * 1024, HfApi(token=args.token)

    ok = skipped = failed = 0
    for idx, repo_id in enumerate(repo_ids, start=1):
        try:
            info = api.model_info(repo_id, revision=args.revision, files_metadata=True, token=args.token)
            files = [
                RepoFile(name=name, size=int(sz) if isinstance(sz := getattr(s, "size", None), (int, float)) else None)
                for s in (getattr(info, "siblings", None) or [])
                if isinstance(name := getattr(s, "rfilename", None), str) and name
            ]
            selected = [
                f
                for f in files
                if _should_keep_file(
                    f.name,
                    f.size,
                    min_size_bytes=min_size_bytes,
                    include_globs=include_globs,
                    exclude_globs=exclude_globs,
                )
            ]
            if not selected:
                print(f"[{idx}/{len(repo_ids)}] [skip] {repo_id} (no matching files)")
                skipped += 1
                continue

            dest_dir = _repo_out_dir(out_root, repo_id)
            dest_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"[{idx}/{len(repo_ids)}] {repo_id}: {len(selected)} file(s), ~{sum(f.size or 0 for f in selected) / _common.GiB:.2f} GiB -> {dest_dir}"
            )
            for f in selected:
                print(f"  - {f.name} ({(f.size or 0) / (1024**2):.1f} MiB)")
            if not args.dry_run:
                dl_kw = dict(
                    repo_id=repo_id,
                    repo_type="model",
                    revision=args.revision,
                    token=args.token,
                    cache_dir=args.cache_dir,
                    local_dir=str(dest_dir),
                )
                for f in selected:
                    hf_hub_download(filename=f.name, **dl_kw)
            ok += 1
        except Exception as exc:
            print(f"[{idx}/{len(repo_ids)}] [fail] {repo_id}: {exc}", file=sys.stderr)
            failed += 1
            if not args.continue_on_error:
                return 2

    print(f"done: ok={ok} skipped={skipped} failed={failed}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
