# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Benchmark Eyvan CLI cold-start, SDK import, workspace packing, and artifact digest paths.

Measures repeatable cold-process latencies and peak RSS alongside synthetic 10 MiB
and 50 MiB workspace tarball packaging/extraction and content-addressed artifact
store write/read SHA-256 throughput. Every subprocess is spawned fresh with the
active Python interpreter and ``PYTHONPATH`` so before/after comparisons isolate
real code and import-graph improvements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from eyvan._internal.workspace import build_workspace, extract_workspace
from eyvan.artifacts.managed import LocalManagedArtifactStore, workspace_uri

_SUBPROCESS_PROBE = """
import contextlib, io, json, resource, sys, time
t0 = time.perf_counter()
mode = sys.argv[1]
args = sys.argv[2:]
if mode == "cli":
    from eyvan.sdk.cli import main
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            main(args, standalone_mode=False)
        except SystemExit:
            pass
    output_len = len(buf.getvalue())
elif mode == "import_eyvan":
    import eyvan
    output_len = len(eyvan.__all__)
elif mode == "import_sdk_api":
    from eyvan import CpuConfig, EyvanJob, GpuConfig, TpuConfig, execute, init
    output_len = len((CpuConfig, EyvanJob, GpuConfig, TpuConfig, execute, init))
else:
    raise ValueError(f"unknown mode: {mode}")
elapsed_ms = (time.perf_counter() - t0) * 1000.0
rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
rss_mb = rss_raw / (1024.0 * 1024.0) if sys.platform == "darwin" else rss_raw / 1024.0
print(json.dumps({"inner_ms": elapsed_ms, "rss_mb": rss_mb, "output_len": output_len}))
"""


def _percentile(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def _summarize(samples: list[float]) -> dict[str, float]:
    return {
        "min": round(min(samples), 3),
        "median": round(statistics.median(samples), 3),
        "mean": round(statistics.fmean(samples), 3),
        "p95": round(_percentile(samples, 0.95), 3),
        "max": round(max(samples), 3),
    }


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("ENABLE_DISTRIBUTED_INIT", "0")
    env.setdefault("JAX_PLATFORMS", "cpu")
    eyvan_root = str(Path(__file__).resolve().parent.parent)
    existing = env.get("PYTHONPATH", "")
    parts = [part for part in existing.split(os.pathsep) if part]
    if eyvan_root not in parts:
        parts.insert(0, eyvan_root)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _measure_subprocess(mode: str, extra_args: list[str], *, iterations: int, warmup: int) -> dict[str, object]:
    env = _subprocess_env()
    wall_samples: list[float] = []
    inner_samples: list[float] = []
    rss_samples: list[float] = []
    output_len = 0
    for step in range(warmup + iterations):
        started = perf_counter()
        completed = subprocess.run(
            [sys.executable, "-c", _SUBPROCESS_PROBE, mode, *extra_args],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        wall_ms = (perf_counter() - started) * 1000.0
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
        output_len = int(payload["output_len"])
        if step >= warmup:
            wall_samples.append(wall_ms)
            inner_samples.append(float(payload["inner_ms"]))
            rss_samples.append(float(payload["rss_mb"]))
    return {
        "wall_ms": _summarize(wall_samples),
        "inner_ms": _summarize(inner_samples),
        "rss_mb": _summarize(rss_samples),
        "output_len": output_len,
    }


def _build_synthetic_tree(root: Path, *, target_bytes: int, file_count: int) -> int:
    """Populate a deterministic source-like directory plus excluded decoy dirs."""

    per_file = max(1024, target_bytes // file_count)
    # Realistic source-like repeating lines with per-file salt so gzip has work to do.
    base_line = b"def compute_metric(step: int, loss: float) -> float:\n    return (loss * 0.995) + (step % 17) * 1e-4\n"
    repeat_count = max(1, per_file // len(base_line))
    total_written = 0
    for index in range(file_count):
        subdir = root / f"pkg_{index % 16:02d}" / f"sub_{(index // 16) % 8:02d}"
        subdir.mkdir(parents=True, exist_ok=True)
        header = f"# module {index:04d} deterministic benchmark fixture\n".encode()
        body = header + (base_line * repeat_count)
        path = subdir / f"mod_{index:04d}.py"
        path.write_bytes(body)
        total_written += len(body)

    # Add decoy excluded directories to exercise walk pruning.
    for excluded_dir in (".git/objects/aa", ".venv/lib/python/site-packages", "__pycache__", "node_modules/pkg"):
        target = root / excluded_dir
        target.mkdir(parents=True, exist_ok=True)
        for decoy in range(25):
            (target / f"ignored_{decoy:02d}.bin").write_bytes(b"ignored-decoy" * 100)
    return total_written


def _measure_workspace_and_artifacts(size_mb: int, *, file_count: int, iterations: int) -> dict[str, object]:
    target_bytes = size_mb * 1024 * 1024
    pack_ms: list[float] = []
    extract_ms: list[float] = []
    put_ms: list[float] = []
    get_ms: list[float] = []
    archive_size = 0
    raw_bytes = 0

    with tempfile.TemporaryDirectory(prefix=f"eyvan-bench-{size_mb}mb-") as tmp:
        tmp_path = Path(tmp)
        tree_root = tmp_path / "workspace"
        tree_root.mkdir()
        raw_bytes = _build_synthetic_tree(tree_root, target_bytes=target_bytes, file_count=file_count)

        # Warm-up one pack pass.
        warm = build_workspace(tree_root, respect_gitignore=False)
        archive_size = warm.size_bytes

        for index in range(iterations):
            t0 = perf_counter()
            archive = build_workspace(tree_root, respect_gitignore=False)
            pack_ms.append((perf_counter() - t0) * 1000.0)

            dest = tmp_path / f"extract_{index}"
            t1 = perf_counter()
            extracted_count = extract_workspace(archive.payload, dest)
            extract_ms.append((perf_counter() - t1) * 1000.0)
            if extracted_count != archive.file_count:
                raise RuntimeError(f"extract_workspace mismatch: {extracted_count} != {archive.file_count}")

        # Measure content-addressed managed artifact store write + read SHA-256 throughput.
        raw_payload = (b"eyvan-artifact-payload-0123456789abcdef" * ((target_bytes // 39) + 1))[:target_bytes]
        payload_digest = hashlib.sha256(raw_payload).hexdigest()
        uri = workspace_uri(payload_digest)
        for index in range(iterations):
            store = LocalManagedArtifactStore(tmp_path / f"store_{index}")
            t2 = perf_counter()
            write = store.put_versioned(uri, raw_payload, org_id="org-bench", project_id="proj-bench")
            put_ms.append((perf_counter() - t2) * 1000.0)

            t3 = perf_counter()
            read = store.get_versioned(
                uri,
                org_id="org-bench",
                project_id="proj-bench",
                object_version=write.metadata.object_version,
            )
            get_ms.append((perf_counter() - t3) * 1000.0)
            if len(read.payload) != len(raw_payload):
                raise RuntimeError("artifact read size mismatch")

    raw_mib = raw_bytes / (1024.0 * 1024.0)
    payload_mib = target_bytes / (1024.0 * 1024.0)
    med_pack_s = statistics.median(pack_ms) / 1000.0
    med_extract_s = statistics.median(extract_ms) / 1000.0
    med_put_s = statistics.median(put_ms) / 1000.0
    med_get_s = statistics.median(get_ms) / 1000.0
    return {
        "raw_mib": round(raw_mib, 2),
        "archive_bytes": archive_size,
        "file_count": file_count,
        "workspace_pack_ms": _summarize(pack_ms),
        "workspace_pack_mib_per_s": round(raw_mib / med_pack_s, 2) if med_pack_s > 0 else 0.0,
        "workspace_extract_ms": _summarize(extract_ms),
        "workspace_extract_mib_per_s": round(raw_mib / med_extract_s, 2) if med_extract_s > 0 else 0.0,
        "artifact_put_ms": _summarize(put_ms),
        "artifact_put_mib_per_s": round(payload_mib / med_put_s, 2) if med_put_s > 0 else 0.0,
        "artifact_get_ms": _summarize(get_ms),
        "artifact_get_mib_per_s": round(payload_mib / med_get_s, 2) if med_get_s > 0 else 0.0,
    }


def run_benchmark(*, cli_iterations: int = 5, io_iterations: int = 3) -> dict[str, object]:
    return {
        "schema": "eyvan.sdk-cli-benchmark.v1",
        "observed_at": datetime.now(UTC).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cli_help": _measure_subprocess("cli", ["--help"], iterations=cli_iterations, warmup=1),
        "cli_doctor_help": _measure_subprocess("cli", ["doctor", "--help"], iterations=cli_iterations, warmup=1),
        "cli_workload_help": _measure_subprocess("cli", ["workload", "--help"], iterations=cli_iterations, warmup=1),
        "sdk_import_eyvan": _measure_subprocess("import_eyvan", [], iterations=cli_iterations, warmup=1),
        "sdk_import_api": _measure_subprocess("import_sdk_api", [], iterations=cli_iterations, warmup=1),
        "tree_10mb": _measure_workspace_and_artifacts(10, file_count=200, iterations=io_iterations),
        "tree_50mb": _measure_workspace_and_artifacts(50, file_count=500, iterations=io_iterations),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Eyvan CLI startup, SDK import, and workspace/artifact I/O.")
    parser.add_argument("--cli-iterations", type=int, default=5, help="Measured cold-start subprocess iterations.")
    parser.add_argument("--io-iterations", type=int, default=3, help="Measured workspace/artifact I/O iterations.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON file path to write the receipt.")
    args = parser.parse_args(argv)

    report = run_benchmark(cli_iterations=args.cli_iterations, io_iterations=args.io_iterations)
    encoded = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
