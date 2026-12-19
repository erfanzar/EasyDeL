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
"""Batch wrapper around ``convert_hf_to_easydel.py`` forwarding unknown CLI flags verbatim."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from eformer.paths import ePath

try:
    from . import _hf_common as _common
except ImportError:  # direct script execution
    import _hf_common as _common  # type: ignore

OutDir = Path | str
_is_remote, _strip_comment, _format_cmd = _common.is_remote_uri, _common.strip_comment, shlex.join
_SECRET_FLAGS = frozenset({"--token", "--hf-token", "--huggingface-token"})


@dataclass(frozen=True)
class ModelJob:
    """Immutable ``(source, repo_id, out_dir)`` conversion job."""

    source: str
    repo_id: str
    out_dir: OutDir


def _job_out_dir(out_root: OutDir, name: str) -> OutDir:
    return f"{str(out_root).rstrip('/')}/{name}" if _is_remote(out_root) else Path(out_root) / name


def _out_dir_nonempty(out_dir: OutDir) -> bool:
    return (
        any(True for _ in ePath(str(out_dir)).iterdir())
        if _is_remote(out_dir)
        else (Path(out_dir).is_dir() and any(True for _ in Path(out_dir).iterdir()))
    )


def _parse_model_line(line: str, *, default_owner: str) -> tuple[str, str]:
    for sep, label in (("->", "mapping"), (",", "CSV mapping")):
        if sep in line:
            source, repo_id = (part.strip() for part in line.split(sep, 1))
            if not source or not repo_id:
                raise ValueError(f"Invalid {label} line: {line!r}")
            return source, repo_id
    parts = line.split()
    if len(parts) == 2:
        return parts[0], parts[1]
    if len(parts) == 1:
        return parts[0], f"{default_owner}/{parts[0].split('/', 1)[-1]}"
    raise ValueError(f"Could not parse line: {line!r}")


def _parse_models_file(path: str | os.PathLike, *, default_owner: str, out_root: OutDir) -> list[ModelJob]:
    return [
        ModelJob(src, rid, _job_out_dir(out_root, rid.split("/", 1)[-1]))
        for raw in Path(path).read_text(encoding="utf-8").splitlines()
        if (line := _strip_comment(raw))
        for src, rid in (_parse_model_line(line, default_owner=default_owner),)
    ]


def _mask_secrets(argv: list[str]) -> list[str]:
    return ["****" if i > 0 and argv[i - 1] in _SECRET_FLAGS else arg for i, arg in enumerate(argv)]


def _default_convert_script() -> Path:
    return Path(__file__).resolve().parent / "convert_hf_to_easydel.py"


@dataclass
class BatchArgs:
    """CLI argument schema for batch HuggingFace-to-EasyDeL conversion."""

    out_root: str = _common.arg_field(help="Output root directory; each model writes to <out-root>/<repo-name>.")
    source: str = _common.arg_field(append=True, help="HF source model id/path (repeatable).")
    models_file: str | None = _common.arg_field(None, help="File with one model per line.")
    repo_owner: str = _common.arg_field("EasyDeL", help="Default output HF owner/org when omitted.")
    python: str | None = _common.arg_field(None, help="Python interpreter (default: current interpreter).")
    convert_script: str | None = _common.arg_field(None, help="Optional override path to convert_hf_to_easydel.py.")
    dry_run: bool = _common.arg_field(False, help="Print commands without executing.")
    continue_on_error: bool = _common.arg_field(False, help="Continue converting remaining models if one fails.")
    skip_existing: bool = _common.arg_field(False, help="Skip models whose output directory is non-empty.")


def main(argv: list[str] | None = None) -> int:
    """Run batch HuggingFace-to-EasyDeL conversions via ``convert_hf_to_easydel.py``."""
    args, pass_through = _common.parse_cli(
        BatchArgs, "Batch wrapper around scripts/convert_hf_to_easydel.py", argv, return_remaining=True
    )
    out_root: OutDir = (
        str(args.out_root).rstrip("/") if _is_remote(args.out_root) else Path(args.out_root).expanduser().resolve()
    )
    convert_script = (
        Path(args.convert_script).expanduser().resolve() if args.convert_script else _default_convert_script()
    )
    python_exe = args.python or sys.executable

    jobs: list[ModelJob] = (
        _parse_models_file(args.models_file, default_owner=args.repo_owner, out_root=out_root)
        if args.models_file
        else []
    )
    for raw_source in args.source:
        if source := raw_source.strip():
            name = source.split("/", 1)[-1]
            jobs.append(ModelJob(source, f"{args.repo_owner}/{name}", _job_out_dir(out_root, name)))
    if not (jobs := _common.dedupe_preserve_order(jobs)):
        raise SystemExit("No models selected. Use --source and/or --models-file.")
    if isinstance(out_root, Path):
        out_root.mkdir(parents=True, exist_ok=True)

    ok = skipped = failed = 0
    for idx, job in enumerate(jobs, start=1):
        if args.skip_existing and _out_dir_nonempty(job.out_dir):
            print(f"[{idx}/{len(jobs)}] [skip] {job.source} -> {job.out_dir} (exists)")
            skipped += 1
            continue
        if isinstance(job.out_dir, Path):
            job.out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            python_exe,
            str(convert_script),
            "--source",
            job.source,
            "--out",
            str(job.out_dir),
            "--repo-id",
            job.repo_id,
            *pass_through,
        ]
        print(f"[{idx}/{len(jobs)}] {job.source} -> {job.repo_id}\n{_format_cmd(_mask_secrets(cmd))}")
        if args.dry_run or (proc := subprocess.run(cmd)).returncode == 0:
            ok += 1
            continue
        failed += 1
        if not args.continue_on_error:
            return proc.returncode

    print(f"done: ok={ok} skipped={skipped} failed={failed}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
