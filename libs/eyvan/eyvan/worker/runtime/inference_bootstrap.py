# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stdlib-only replica bootstrapper for Eyvan managed inference deployments."""

from __future__ import annotations

import base64
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import typing as tp
import urllib.error
import urllib.parse
import urllib.request
from contextlib import ExitStack
from pathlib import Path

from eyvan._internal.plane_tls import control_plane_urlopen_options
from eyvan.worker.runtime.http_retry import urlopen_retry
from eyvan.worker.runtime.interruption_watcher import CloudInterruptionWatcher

logger = logging.getLogger(__name__)


def _derive_control_plane_base_url(environ: tp.Mapping[str, str]) -> str:
    if explicit := environ.get("EYVAN_CONTROL_PLANE_URL", "").strip():
        return explicit.rstrip("/")
    for key in ("EYVAN_ENDPOINT_URL", "EYVAN_PROGRESS_URL", "EYVAN_CHILDREN_URL"):
        if (cand := environ.get(key, "").strip()) and (p := urllib.parse.urlsplit(cand)).scheme and p.netloc:
            return f"{p.scheme}://{p.netloc}"
    raise RuntimeError("missing EYVAN_CONTROL_PLANE_URL (or EYVAN_ENDPOINT_URL) in replica environment")


def _detect_advertise_host(environ: tp.Mapping[str, str]) -> str:
    for key in ("EYVAN_ADVERTISE_HOST", "EYVAN_HOST_IP", "EYVAN_CELL_HEAD_IP"):
        if val := environ.get(key, "").strip():
            return val
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            if ip := sock.getsockname()[0]:
                return str(ip)
    except OSError:
        pass
    return "127.0.0.1"


def _cp_request(
    url: str, *, method: str, workload_token: str, timeout_s: float, payload: bytes | None = None
) -> tuple[int, bytes]:
    headers = {
        "X-Eyvan-Workload-Token": workload_token,
        **({"Content-Type": "application/json"} if payload is not None else {}),
    }
    return urlopen_retry(
        urllib.request.Request(url, data=payload, headers=headers, method=method),
        timeout=timeout_s,
        urlopen_options=control_plane_urlopen_options(),
    )


def fetch_replica_runtime_config(
    *, control_plane_url: str, workload_id: str, workload_token: str, timeout_s: float = 30.0
) -> dict[str, tp.Any]:
    """Fetch runtime command, env, and decrypted shared API key via workload token."""
    url = f"{control_plane_url.rstrip('/')}/api/v1/inference/replicas/{workload_id}/runtime-config"
    try:
        _, body = _cp_request(url, method="GET", workload_token=workload_token, timeout_s=timeout_s)
        parsed = json.loads(body.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"failed to fetch inference runtime-config: HTTP {exc.code}") from exc
    except (RuntimeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"failed to fetch inference runtime-config: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError("runtime-config response was not a JSON object")
    return parsed


def register_replica_endpoint(
    *, control_plane_url: str, workload_id: str, workload_token: str, endpoint_url: str, timeout_s: float = 20.0
) -> bool:
    """Register this replica's ready HTTP endpoint with Eyvan's control plane."""
    url = f"{control_plane_url.rstrip('/')}/api/v1/workloads/{workload_id}/endpoint"
    try:
        status, _ = _cp_request(
            url,
            method="PUT",
            workload_token=workload_token,
            timeout_s=timeout_s,
            payload=json.dumps({"endpoint": endpoint_url}).encode("utf-8"),
        )
        return 200 <= status < 300
    except urllib.error.HTTPError as exc:
        logger.warning("endpoint registration rejected with HTTP %s", exc.code)
        return False
    except Exception as exc:
        logger.debug("endpoint registration failed: %s", exc)
        return False


def _probe_local_health(port: int, health_path: str, api_key: str | None) -> bool:
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{health_path}",
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=3.0) as r:
            return 200 <= int(getattr(r, "status", 200)) < 300
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
        return False


def _wait_and_register_endpoint(
    stop_event: threading.Event,
    cp_url: str,
    wid: str,
    token: str,
    host: str,
    port: int,
    health_path: str,
    api_key: str | None,
) -> None:
    endpoint_url = f"http://{host}:{port}"
    while not stop_event.is_set():
        if _probe_local_health(port, health_path, api_key) and register_replica_endpoint(
            control_plane_url=cp_url, workload_id=wid, workload_token=token, endpoint_url=endpoint_url
        ):
            logger.info("registered inference replica endpoint %s", endpoint_url)
            return
        stop_event.wait(2.0)


def _materialize_private_files(files: tp.Mapping[str, tp.Any]) -> Path:
    config_dir = Path(tempfile.mkdtemp(prefix="eyvan-inf-"))
    os.chmod(config_dir, 0o700)
    try:
        for raw_name, raw_content in files.items():
            if not isinstance(raw_name, str) or not isinstance(raw_content, str):
                raise RuntimeError("runtime-config files must map string filenames to string contents")
            clean = raw_name.strip()
            if not clean or "/" in clean or "\\" in clean or clean in {".", ".."} or "\x00" in clean:
                raise RuntimeError(f"unsafe runtime-config filename {raw_name!r}")
            fd = os.open(config_dir / clean, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                handle = os.fdopen(fd, "w", encoding="utf-8")
            except BaseException:
                os.close(fd)
                raise
            with handle:
                handle.write(raw_content)
        return config_dir
    except BaseException:
        shutil.rmtree(config_dir, ignore_errors=True)
        raise


def main(environ: tp.Mapping[str, str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    env = dict(os.environ if environ is None else environ)
    workload_id = env.get("EYVAN_WORKLOAD_ID", "").strip()
    workload_token = env.get("EYVAN_WORKLOAD_TOKEN", "").strip()
    rank = int(env.get("EYVAN_RANK", "0") or "0")
    inline_b64 = env.pop("EYVAN_INFERENCE_RUNTIME_CONFIG_B64", "").strip()
    try:
        cp_url: str | None = _derive_control_plane_base_url(env)
    except RuntimeError:
        cp_url = None
    if inline_b64:
        try:
            runtime_cfg = json.loads(base64.b64decode(inline_b64.encode("ascii")).decode("utf-8"))
        except Exception as exc:
            logger.error("failed to decode EYVAN_INFERENCE_RUNTIME_CONFIG_B64: %s", exc)
            return 2
        if not isinstance(runtime_cfg, dict):
            logger.error("EYVAN_INFERENCE_RUNTIME_CONFIG_B64 did not decode to a JSON object")
            return 2
    else:
        if not workload_id or not workload_token or not cp_url:
            logger.error(
                "EYVAN_WORKLOAD_ID, EYVAN_WORKLOAD_TOKEN, and EYVAN_CONTROL_PLANE_URL "
                "(or EYVAN_INFERENCE_RUNTIME_CONFIG_B64) are required"
            )
            return 2
        runtime_cfg = fetch_replica_runtime_config(
            control_plane_url=cp_url, workload_id=workload_id, workload_token=workload_token
        )
    raw_command = runtime_cfg.get("command")
    if not isinstance(raw_command, list) or not raw_command or not all(isinstance(p, str) for p in raw_command):
        logger.error("runtime-config did not include a valid command argv list")
        return 2

    port = int(runtime_cfg.get("port", 8000))
    health_path = str(runtime_cfg.get("health_path", "/health"))
    api_key = raw_key if isinstance(raw_key := runtime_cfg.get("api_key"), str) and raw_key else None
    raw_files = runtime_cfg.get("files")
    config_dir = _materialize_private_files(raw_files) if isinstance(raw_files, dict) and raw_files else None
    try:
        cfg_str = str(config_dir) if config_dir is not None else ""
        sub = (lambda v: v.replace("{config_dir}", cfg_str)) if cfg_str else (lambda v: v)
        child_env = {
            **env,
            **(
                {k: sub(v) for k, v in extra.items() if isinstance(k, str) and isinstance(v, str)}
                if isinstance(extra := runtime_cfg.get("env"), dict)
                else {}
            ),
        }
        child_cwd = sub(raw_cwd) if isinstance(raw_cwd := runtime_cfg.get("cwd"), str) and raw_cwd.strip() else None
        watcher = (
            CloudInterruptionWatcher(control_plane_url=cp_url, workload_id=workload_id, workload_token=workload_token)
            if (cp_url and workload_id and workload_token)
            else None
        )
        stop_event = threading.Event()

        def _forward_signal(signum: int, _frame: object) -> None:
            stop_event.set()
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

        with ExitStack() as cleanup:
            if watcher is not None:
                watcher.start()
                cleanup.callback(watcher.stop, timeout_s=3.0)
            proc = subprocess.Popen([sub(p) for p in raw_command], env=child_env, cwd=child_cwd, start_new_session=True)
            for sig in (signal.SIGTERM, signal.SIGINT, *((signal.SIGUSR1,) if hasattr(signal, "SIGUSR1") else ())):
                # Python cannot restore a handler installed by a native caller.
                if signal.getsignal(sig) is None:
                    continue
                previous = signal.signal(sig, _forward_signal)
                cleanup.callback(signal.signal, sig, previous if previous is not None else signal.SIG_DFL)
            if rank == 0 and cp_url and workload_id and workload_token:
                reg_thread = threading.Thread(
                    target=_wait_and_register_endpoint,
                    args=(
                        stop_event,
                        cp_url,
                        workload_id,
                        workload_token,
                        _detect_advertise_host(child_env),
                        port,
                        health_path,
                        api_key,
                    ),
                    daemon=True,
                )
                reg_thread.start()
                cleanup.callback(reg_thread.join, timeout=2.0)
            cleanup.callback(stop_event.set)
            return proc.wait()
    finally:
        if config_dir is not None:
            shutil.rmtree(config_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
