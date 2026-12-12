# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Benchmark concurrent SSE inference proxy latency, throughput, and RSS.

Measures:
- Direct mock SSE upstream baseline (p50/p99 TTFT)
- Standalone Rust ``eyvan-gateway`` binary (p50/p99 TTFT, proxy overhead, RPS, idle & peak RSS)

Runs the mock SSE upstreams in an isolated child process and uses persistent
HTTP/1.1 keep-alive connections opened in staggered waves (avoiding OS SYN
backlog drops on macOS ``somaxconn=128``) so up to 1,000+ concurrent SSE
streams execute cleanly with zero spurious socket failures.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import platform
import resource
import socket
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SYNTHETIC_API_KEY = "eyv_inf_benchmark_synthetic_key_0001"
_SSE_HEADER = (
    b"HTTP/1.1 200 OK\r\n"
    b"Content-Type: text/event-stream\r\n"
    b"Cache-Control: no-cache\r\n"
    b"Transfer-Encoding: chunked\r\n"
    b"Connection: keep-alive\r\n"
    b"\r\n"
)
_SSE_CHUNK_1 = b'data: {"id":"cmpl-bench","choices":[{"delta":{"content":"tok1"}}]}\n\n'
_SSE_CHUNK_2 = b'data: {"id":"cmpl-bench","choices":[{"delta":{"content":"tok2"}}]}\n\n'
_SSE_DONE = b"data: [DONE]\n\n"


def _encode_chunk(data: bytes) -> bytes:
    return f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n"


def _percentile(samples: list[float], fraction: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1))
    return ordered[idx]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _process_rss_mb(pid: int) -> float:
    """Read current resident set size (MiB) of ``pid`` via POSIX ``ps``."""

    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if not out:
            return 0.0
        return round(int(out) / 1024.0, 2)
    except Exception:
        return 0.0


def find_gateway_binary(eyvan_root: Path) -> Path | None:
    """Locate a compiled ``eyvan-gateway`` binary (preferring release over debug)."""

    candidates = (
        eyvan_root / "rust" / "target" / "release" / "eyvan-gateway",
        eyvan_root / "rust" / "crates" / "eyvan-gateway" / "target" / "release" / "eyvan-gateway",
        eyvan_root / "rust" / "target" / "debug" / "eyvan-gateway",
        eyvan_root / "rust" / "crates" / "eyvan-gateway" / "target" / "debug" / "eyvan-gateway",
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def _raise_nofile_limit() -> None:
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        desired = min(hard, max(soft, 16384))
        if desired > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired, hard))
    except (OSError, ValueError):
        pass


async def _serve_mock_upstreams(ports: list[int], hold_ms: float) -> None:
    """Run mock HTTP/1.1 keep-alive SSE servers on ``ports`` inside a dedicated process."""

    _raise_nofile_limit()
    hold_s = max(0.0, hold_ms / 1000.0)
    chunk1 = _encode_chunk(_SSE_CHUNK_1)
    chunk2 = _encode_chunk(_SSE_CHUNK_2)
    done_chunk = _encode_chunk(_SSE_DONE) + b"0\r\n\r\n"

    async def _handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                header_bytes = await reader.readuntil(b"\r\n\r\n")
                content_length = 0
                close_after = False
                for line in header_bytes.split(b"\r\n")[1:]:
                    lower = line.lower()
                    if lower.startswith(b"content-length:"):
                        content_length = int(line.split(b":", 1)[1].strip())
                    elif lower.startswith(b"connection:") and b"close" in lower:
                        close_after = True
                if content_length > 0:
                    await reader.readexactly(content_length)

                writer.write(_SSE_HEADER)
                writer.write(chunk1)
                await writer.drain()
                if hold_s > 0.0:
                    await asyncio.sleep(hold_s)
                writer.write(chunk2)
                writer.write(done_chunk)
                await writer.drain()
                if close_after:
                    break
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError, OSError):
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    servers = [await asyncio.start_server(_handle_client, "127.0.0.1", port, backlog=2048) for port in ports]
    print("READY", flush=True)
    try:
        await asyncio.Future()
    finally:
        for srv in servers:
            srv.close()
            await srv.wait_closed()


def _build_prompt_body(prompt_chars: int, variant: int) -> bytes:
    prefix_block = ("You are a helpful systems architect optimizing distributed TPU serving. " * 600)[:prompt_chars]
    payload = {
        "model": "bench-model",
        "stream": True,
        "messages": [
            {"role": "system", "content": prefix_block},
            {"role": "user", "content": f"Benchmark turn {variant}"},
        ],
    }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


async def _read_chunked_sse_response(reader: asyncio.StreamReader, started: float) -> tuple[float, float, bool]:
    """Read one HTTP/1.1 chunked SSE response on a keep-alive connection."""

    status_line = await reader.readline()
    ok = b" 200 " in status_line
    while True:
        line = await reader.readline()
        if not line or line == b"\r\n":
            break

    ttft_ms: float | None = None
    saw_done = False
    while True:
        size_line = await reader.readline()
        if not size_line:
            ok = False
            break
        size = int(size_line.split(b";", 1)[0].strip(), 16)
        if size == 0:
            # Trailing CRLF after terminal 0-size chunk.
            await reader.readline()
            break
        chunk = await reader.readexactly(size)
        await reader.readexactly(2)  # chunk trailing CRLF
        if ttft_ms is None:
            ttft_ms = (time.perf_counter() - started) * 1000.0
        if b"[DONE]" in chunk:
            saw_done = True

    total_ms = (time.perf_counter() - started) * 1000.0
    return (ttft_ms if ttft_ms is not None else total_ms), total_ms, (ok and saw_done)


async def _open_connections_staggered(
    host: str,
    ports: list[int],
    count: int,
    *,
    wave_size: int = 64,
) -> list[tuple[int, asyncio.StreamReader, asyncio.StreamWriter]]:
    """Open ``count`` persistent TCP connections in bounded waves so OS SYN queues never drop."""

    conns: list[tuple[int, asyncio.StreamReader, asyncio.StreamWriter]] = []
    for offset in range(0, count, wave_size):
        batch = min(wave_size, count - offset)

        async def _dial(idx: int) -> tuple[int, asyncio.StreamReader, asyncio.StreamWriter]:
            port = ports[idx % len(ports)]
            reader, writer = await asyncio.open_connection(host, port)
            sock = writer.get_extra_info("socket")
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return port, reader, writer

        batch_conns = await asyncio.gather(*(_dial(offset + j) for j in range(batch)))
        conns.extend(batch_conns)
    return conns


async def _run_concurrency_level(
    *,
    host: str,
    ports: list[int],
    path: str,
    concurrency: int,
    total_requests: int,
    prompt_chars: int,
    api_key: str | None,
    target_pid: int | None,
) -> dict[str, Any]:
    bodies = [_build_prompt_body(prompt_chars, i % 8) for i in range(8)]
    req_templates: dict[int, list[bytes]] = {}
    for port in set(ports):
        per_port: list[bytes] = []
        for body in bodies:
            headers = [
                f"POST {path} HTTP/1.1",
                f"Host: {host}:{port}",
                "Content-Type: application/json",
                "Accept: text/event-stream",
                f"Content-Length: {len(body)}",
                "Connection: keep-alive",
            ]
            if api_key is not None:
                headers.append(f"Authorization: Bearer {api_key}")
            per_port.append(("\r\n".join(headers) + "\r\n\r\n").encode("ascii") + body)
        req_templates[port] = per_port

    conns = await _open_connections_staggered(host, ports, concurrency)
    ttft_samples: list[float] = []
    total_samples: list[float] = []
    errors = 0
    peak_rss_mb = _process_rss_mb(target_pid) if target_pid is not None else 0.0
    stop_sampling = asyncio.Event()

    async def _rss_sampler() -> None:
        nonlocal peak_rss_mb
        if target_pid is None:
            return
        while not stop_sampling.is_set():
            cur = _process_rss_mb(target_pid)
            if cur > peak_rss_mb:
                peak_rss_mb = cur
            await asyncio.sleep(0.05)

    # Distribute total_requests evenly across all `concurrency` persistent connections.
    base_per_worker, remainder = divmod(total_requests, concurrency)
    start_gate = asyncio.Event()

    async def _worker(worker_idx: int, port: int, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal errors
        reqs = base_per_worker + (1 if worker_idx < remainder else 0)
        templates = req_templates[port]
        await start_gate.wait()
        for step in range(reqs):
            raw_req = templates[(worker_idx + step) % len(templates)]
            try:
                started = time.perf_counter()
                writer.write(raw_req)
                await writer.drain()
                ttft_ms, total_ms, ok = await _read_chunked_sse_response(reader, started)
                if ok:
                    ttft_samples.append(ttft_ms)
                    total_samples.append(total_ms)
                else:
                    errors += 1
                    break
            except Exception:
                errors += 1
                break

    sampler_task = asyncio.create_task(_rss_sampler())
    tasks = [
        asyncio.create_task(_worker(idx, port, reader, writer))
        for idx, (port, reader, writer) in enumerate(conns)
    ]
    await asyncio.sleep(0)
    wall_start = time.perf_counter()
    start_gate.set()
    try:
        await asyncio.gather(*tasks)
    finally:
        wall_s = max(1e-6, time.perf_counter() - wall_start)
        stop_sampling.set()
        await sampler_task
        if target_pid is not None:
            peak_rss_mb = max(peak_rss_mb, _process_rss_mb(target_pid))
        for _, _, writer in conns:
            writer.close()
        await asyncio.gather(*(writer.wait_closed() for _, _, writer in conns), return_exceptions=True)

    return {
        "concurrency": concurrency,
        "requests": total_requests,
        "succeeded": len(ttft_samples),
        "errors": errors,
        "rps": round(len(ttft_samples) / wall_s, 1),
        "ttft_p50_ms": round(_percentile(ttft_samples, 0.50), 3),
        "ttft_p99_ms": round(_percentile(ttft_samples, 0.99), 3),
        "total_p50_ms": round(_percentile(total_samples, 0.50), 3),
        "total_p99_ms": round(_percentile(total_samples, 0.99), 3),
        "peak_rss_mb": peak_rss_mb,
    }


def _write_static_snapshot(path: Path, upstream_ports: list[int]) -> None:
    key_sha = hashlib.sha256(_SYNTHETIC_API_KEY.encode("utf-8")).hexdigest()
    replicas = [
        {
            "replica_id": f"bench-rep-{idx}",
            "state": "ready",
            "endpoint_url": f"http://127.0.0.1:{port}",
            "cell_id": f"bench-cell-{idx}",
            "pinned_cell_ip": "127.0.0.1",
            "telemetry": {
                "running_requests": 0,
                "waiting_requests": 0,
                "kv_cache_utilization": 0.15,
                "ttft_ms_ewma": 10.0,
                "max_generation_slots": 256,
            },
        }
        for idx, port in enumerate(upstream_ports)
    ]
    snapshot = {
        "revision": 1,
        "unchanged": False,
        "deployments": [
            {
                "id": "inf_bench_01",
                "slug": "bench-model",
                "name": "Benchmark Deployment",
                "org_id": "org-bench",
                "project_id": "proj-bench",
                "state": "active",
                "desired_replicas": len(replicas),
                "revision": 1,
                "created_at_epoch": 1765576800,
                "api_key_sha256": key_sha,
                "upstream_api_key": _SYNTHETIC_API_KEY,
                "engine": "esurge",
                "model": "bench-model",
                "served_model_name": "bench-model",
                "effective_served_name": "bench-model",
                "model_aliases": [],
                "max_num_seqs": 256,
                "cold_start_hold_timeout_s": 5,
                "router_policy": {
                    "prefix_chunk_chars": 256,
                    "prefix_ttl_s": 300.0,
                    "prefix_max_entries": 50000,
                    "weight_prefix_hit": 0.45,
                    "weight_load": 0.30,
                    "weight_kv_pressure": 0.20,
                    "weight_ttft": 0.05,
                    "kv_soft_limit": 0.85,
                    "preemption_warn_penalty": 0.35,
                    "max_connect_retries": 2,
                    "request_timeout_s": 60.0,
                },
                "replicas": replicas,
            }
        ],
    }
    path.write_text(json.dumps(snapshot), encoding="utf-8")


async def _wait_for_healthz(port: int, timeout_s: float = 10.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(
                f"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode("ascii")
            )
            await writer.drain()
            resp = await reader.read(1024)
            writer.close()
            await writer.wait_closed()
            if b"200 OK" in resp:
                return
        except OSError:
            await asyncio.sleep(0.05)
    raise RuntimeError(f"eyvan-gateway did not become healthy on 127.0.0.1:{port} within {timeout_s}s")


def _terminate_proc(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    _raise_nofile_limit()
    eyvan_root = Path(__file__).resolve().parents[1]
    binary = Path(args.gateway_bin) if args.gateway_bin else find_gateway_binary(eyvan_root)
    if binary is None or not binary.is_file():
        raise SystemExit(
            "eyvan-gateway binary not found; build with "
            "`cargo build --release --manifest-path libs/eyvan/rust/crates/eyvan-gateway/Cargo.toml`"
        )

    concurrencies = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
    upstream_ports = [_pick_free_port() for _ in range(args.replicas)]
    gw_port = _pick_free_port()

    upstream_proc: subprocess.Popen[str] | None = None
    gw_proc: subprocess.Popen[bytes] | None = None
    with tempfile.TemporaryDirectory(prefix="eyvan-gw-bench-") as tmp_dir:
        snap_path = Path(tmp_dir) / "snapshot.json"
        _write_static_snapshot(snap_path, upstream_ports)

        try:
            # Launch isolated mock SSE upstream process so client and upstream do not share a Python event loop.
            upstream_proc = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--serve-mock-ports",
                    ",".join(str(p) for p in upstream_ports),
                    "--stream-hold-ms",
                    str(args.stream_hold_ms),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            assert upstream_proc.stdout is not None
            ready_line = upstream_proc.stdout.readline().strip()
            if ready_line != "READY":
                stderr_out = upstream_proc.stderr.read() if upstream_proc.stderr else ""
                raise RuntimeError(f"mock upstream failed to start: {ready_line!r} {stderr_out}")

            gw_proc = subprocess.Popen(
                [
                    str(binary),
                    "--listen",
                    f"127.0.0.1:{gw_port}",
                    "--static-snapshot-file",
                    str(snap_path),
                    "--allow-loopback-upstreams",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            await _wait_for_healthz(gw_port)
            idle_rss_mb = _process_rss_mb(gw_proc.pid)

            levels: list[dict[str, Any]] = []
            for conc in concurrencies:
                total_reqs = max(conc, args.requests_per_level)
                direct = await _run_concurrency_level(
                    host="127.0.0.1",
                    ports=upstream_ports,
                    path="/v1/chat/completions",
                    concurrency=conc,
                    total_requests=total_reqs,
                    prompt_chars=args.prompt_chars,
                    api_key=None,
                    target_pid=None,
                )
                rust_gw = await _run_concurrency_level(
                    host="127.0.0.1",
                    ports=[gw_port],
                    path="/inference/v1/chat/completions",
                    concurrency=conc,
                    total_requests=total_reqs,
                    prompt_chars=args.prompt_chars,
                    api_key=_SYNTHETIC_API_KEY,
                    target_pid=gw_proc.pid,
                )
                levels.append(
                    {
                        "concurrency": conc,
                        "direct_upstream": direct,
                        "rust_gateway": rust_gw,
                        "overhead_ttft_p50_ms": round(rust_gw["ttft_p50_ms"] - direct["ttft_p50_ms"], 3),
                        "overhead_ttft_p99_ms": round(rust_gw["ttft_p99_ms"] - direct["ttft_p99_ms"], 3),
                    }
                )

            return {
                "schema": "eyvan.inference-proxy-benchmark.v1",
                "observed_at": datetime.now(UTC).isoformat(),
                "platform": platform.platform(),
                "python": sys.version.split()[0],
                "gateway_binary": binary.name,
                "prompt_chars": args.prompt_chars,
                "replicas": args.replicas,
                "stream_hold_ms": args.stream_hold_ms,
                "rust_gateway_idle_rss_mb": idle_rss_mb,
                "levels": levels,
            }
        finally:
            _terminate_proc(gw_proc)
            _terminate_proc(upstream_proc)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Eyvan Rust eyvan-gateway concurrent SSE proxy.")
    parser.add_argument(
        "--gateway-bin",
        default=None,
        help="Path to compiled eyvan-gateway binary (auto-detected if omitted).",
    )
    parser.add_argument(
        "--concurrency",
        default="50,250,1000",
        help="Comma-separated concurrency levels to benchmark (default: 50,250,1000).",
    )
    parser.add_argument(
        "--requests-per-level",
        type=int,
        default=1000,
        help="Minimum total SSE requests issued at each concurrency level (default: 1000).",
    )
    parser.add_argument(
        "--prompt-chars",
        type=int,
        default=4096,
        help="Synthetic system prompt length in characters (default: 4096).",
    )
    parser.add_argument(
        "--replicas",
        type=int,
        default=2,
        help="Number of mock upstream SSE replicas (default: 2).",
    )
    parser.add_argument(
        "--stream-hold-ms",
        type=float,
        default=2.0,
        help="Simulated inter-chunk streaming hold in ms to sustain concurrent open SSE streams (default: 2.0).",
    )
    parser.add_argument(
        "--serve-mock-ports",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write the JSON benchmark receipt.",
    )
    args = parser.parse_args(argv)
    if args.serve_mock_ports:
        ports = [int(p.strip()) for p in args.serve_mock_ports.split(",") if p.strip()]
        try:
            asyncio.run(_serve_mock_upstreams(ports, args.stream_hold_ms))
        except KeyboardInterrupt:
            pass
        return 0
    report = asyncio.run(run_benchmark(args))
    rendered = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
