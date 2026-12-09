# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stdlib-only replica bootstrapper for Eyvan managed inference deployments.

Launched as ``python -m eyvan.worker.runtime.inference_bootstrap`` inside each
replica workload:

1. Fetches decrypted runtime configuration (including the deployment's shared
   API key and engine command) over ``GET /api/v1/inference/replicas/{id}/runtime-config``
   authenticated by ``EYVAN_WORKLOAD_TOKEN``. Plaintext keys never enter workload
   specs or persistent job records.
2. Starts :class:`CloudInterruptionWatcher` on **every** host rank so preemption
   or maintenance on any host in a multi-host slice immediately triggers proactive
   replacement.
3. Launches the inference engine subprocess (eSurge, vLLM, SGLang, or custom).
4. On rank 0 only, polls the local health endpoint until ready and registers the
   advertised HTTP endpoint via ``PUT /api/v1/workloads/{id}/endpoint``.
5. Forwards ``SIGTERM``/``SIGUSR1`` cleanly to the engine process group for
   graceful drain shutdown.
"""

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
import time
import typing as tp
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from eyvan._internal.plane_tls import control_plane_urlopen_options
from eyvan.worker.runtime.http_retry import HTTP_ATTEMPTS, RETRYABLE_HTTP_STATUS, retry_delay
from eyvan.worker.runtime.interruption_watcher import CloudInterruptionWatcher

logger = logging.getLogger(__name__)


def _derive_control_plane_base_url(environ: tp.Mapping[str, str]) -> str:
    explicit = environ.get("EYVAN_CONTROL_PLANE_URL", "").strip()
    if explicit:
        return explicit.rstrip("/")
    for env_key in ("EYVAN_ENDPOINT_URL", "EYVAN_PROGRESS_URL", "EYVAN_CHILDREN_URL"):
        candidate = environ.get(env_key, "").strip()
        if candidate:
            parsed = urllib.parse.urlsplit(candidate)
            if parsed.scheme and parsed.netloc:
                return f"{parsed.scheme}://{parsed.netloc}"
    raise RuntimeError("missing EYVAN_CONTROL_PLANE_URL (or EYVAN_ENDPOINT_URL) in replica environment")


def _detect_advertise_host(environ: tp.Mapping[str, str]) -> str:
    for key in ("EYVAN_ADVERTISE_HOST", "EYVAN_HOST_IP", "EYVAN_CELL_HEAD_IP"):
        val = environ.get(key, "").strip()
        if val:
            return val
    # Fall back to best-effort local outbound IP, then loopback.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip:
                return str(ip)
    except OSError:
        pass
    return "127.0.0.1"


def fetch_replica_runtime_config(
    *,
    control_plane_url: str,
    workload_id: str,
    workload_token: str,
    timeout_s: float = 30.0,
) -> dict[str, tp.Any]:
    """Fetch runtime command, env, and decrypted shared API key via workload token."""

    url = f"{control_plane_url.rstrip('/')}/api/v1/inference/replicas/{workload_id}/runtime-config"
    headers = {"X-Eyvan-Workload-Token": workload_token}
    urlopen_options = control_plane_urlopen_options(url)
    last_error: Exception | None = None
    for attempt in range(HTTP_ATTEMPTS):
        request = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=timeout_s, **urlopen_options) as response:
                body = response.read().decode("utf-8")
                parsed = json.loads(body)
                if not isinstance(parsed, dict):
                    raise RuntimeError("runtime-config response was not a JSON object")
                return parsed
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in RETRYABLE_HTTP_STATUS:
                raise RuntimeError(f"failed to fetch inference runtime-config: HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_error = exc
        if attempt + 1 < HTTP_ATTEMPTS:
            time.sleep(retry_delay(attempt))
    raise RuntimeError(f"failed to fetch inference runtime-config after {HTTP_ATTEMPTS} attempts: {last_error}")


def register_replica_endpoint(
    *,
    control_plane_url: str,
    workload_id: str,
    workload_token: str,
    endpoint_url: str,
    timeout_s: float = 20.0,
) -> bool:
    """Register this replica's ready HTTP endpoint with Eyvan's control plane."""

    url = f"{control_plane_url.rstrip('/')}/api/v1/workloads/{workload_id}/endpoint"
    payload = json.dumps({"endpoint": endpoint_url}).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "X-Eyvan-Workload-Token": workload_token,
    }
    urlopen_options = control_plane_urlopen_options(url)
    for attempt in range(HTTP_ATTEMPTS):
        request = urllib.request.Request(url, data=payload, headers=headers, method="PUT")
        try:
            with urllib.request.urlopen(request, timeout=timeout_s, **urlopen_options) as response:
                status = getattr(response, "status", 200)
                if 200 <= int(status) < 300:
                    return True
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE_HTTP_STATUS:
                logger.warning("endpoint registration rejected with HTTP %s", exc.code)
                return False
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.debug("endpoint registration attempt %d failed: %s", attempt + 1, exc)
        if attempt + 1 < HTTP_ATTEMPTS:
            time.sleep(retry_delay(attempt))
    return False


def _probe_local_health(port: int, health_path: str, api_key: str | None) -> bool:
    url = f"http://127.0.0.1:{port}{health_path}"
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=3.0) as response:
            return 200 <= int(getattr(response, "status", 200)) < 300
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
        return False


def _wait_and_register_endpoint(
    *,
    stop_event: threading.Event,
    control_plane_url: str,
    workload_id: str,
    workload_token: str,
    advertise_host: str,
    port: int,
    health_path: str,
    api_key: str | None,
) -> None:
    endpoint_url = f"http://{advertise_host}:{port}"
    registered = False
    while not stop_event.is_set() and not registered:
        if _probe_local_health(port, health_path, api_key):
            registered = register_replica_endpoint(
                control_plane_url=control_plane_url,
                workload_id=workload_id,
                workload_token=workload_token,
                endpoint_url=endpoint_url,
            )
            if registered:
                logger.info("registered inference replica endpoint %s", endpoint_url)
                return
        stop_event.wait(2.0)


def _materialize_private_files(files: tp.Mapping[str, tp.Any]) -> Path:
    """Write runtime-config files (e.g. rendered eLarge YAML) into a ``0700`` private temp dir."""

    config_dir = Path(tempfile.mkdtemp(prefix="eyvan-inf-"))
    os.chmod(config_dir, 0o700)
    try:
        for raw_name, raw_content in files.items():
            if not isinstance(raw_name, str) or not isinstance(raw_content, str):
                raise RuntimeError("runtime-config files must map string filenames to string contents")
            clean_name = raw_name.strip()
            if (
                not clean_name
                or "/" in clean_name
                or "\\" in clean_name
                or clean_name in {".", ".."}
                or "\x00" in clean_name
            ):
                raise RuntimeError(f"unsafe runtime-config filename {raw_name!r}")
            target = config_dir / clean_name
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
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
    cp_url: str | None = None
    try:
        cp_url = _derive_control_plane_base_url(env)
    except RuntimeError:
        cp_url = None

    if inline_b64:
        try:
            decoded = json.loads(base64.b64decode(inline_b64.encode("ascii")).decode("utf-8"))
        except Exception as exc:
            logger.error("failed to decode EYVAN_INFERENCE_RUNTIME_CONFIG_B64: %s", exc)
            return 2
        if not isinstance(decoded, dict):
            logger.error("EYVAN_INFERENCE_RUNTIME_CONFIG_B64 did not decode to a JSON object")
            return 2
        runtime_cfg = decoded
    else:
        if not workload_id or not workload_token or not cp_url:
            logger.error(
                "EYVAN_WORKLOAD_ID, EYVAN_WORKLOAD_TOKEN, and EYVAN_CONTROL_PLANE_URL "
                "(or EYVAN_INFERENCE_RUNTIME_CONFIG_B64) are required"
            )
            return 2
        runtime_cfg = fetch_replica_runtime_config(
            control_plane_url=cp_url,
            workload_id=workload_id,
            workload_token=workload_token,
        )
    raw_command = runtime_cfg.get("command")
    if not isinstance(raw_command, list) or not raw_command or not all(isinstance(part, str) for part in raw_command):
        logger.error("runtime-config did not include a valid command argv list")
        return 2

    port = int(runtime_cfg.get("port", 8000))
    health_path = str(runtime_cfg.get("health_path", "/health"))
    api_key = runtime_cfg.get("api_key")
    api_key_str = api_key if isinstance(api_key, str) and api_key else None

    raw_files = runtime_cfg.get("files")
    config_dir: Path | None = None
    if isinstance(raw_files, dict) and raw_files:
        config_dir = _materialize_private_files(raw_files)

    try:
        config_dir_str = str(config_dir) if config_dir is not None else ""
        command = [part.replace("{config_dir}", config_dir_str) if config_dir_str else part for part in raw_command]

        child_env = dict(env)
        extra_env = runtime_cfg.get("env")
        if isinstance(extra_env, dict):
            for k, v in extra_env.items():
                if isinstance(k, str) and isinstance(v, str):
                    child_env[k] = v.replace("{config_dir}", config_dir_str) if config_dir_str else v

        raw_cwd = runtime_cfg.get("cwd")
        child_cwd: str | None = None
        if isinstance(raw_cwd, str) and raw_cwd.strip():
            child_cwd = raw_cwd.replace("{config_dir}", config_dir_str) if config_dir_str else raw_cwd

        watcher: CloudInterruptionWatcher | None = None
        if cp_url and workload_id and workload_token:
            watcher = CloudInterruptionWatcher(
                control_plane_url=cp_url,
                workload_id=workload_id,
                workload_token=workload_token,
            )
            watcher.start()

        stop_event = threading.Event()
        proc = subprocess.Popen(command, env=child_env, cwd=child_cwd, start_new_session=True)

        def _forward_signal(signum: int, _frame: object) -> None:
            stop_event.set()
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

        signal.signal(signal.SIGTERM, _forward_signal)
        signal.signal(signal.SIGINT, _forward_signal)
        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, _forward_signal)

        reg_thread: threading.Thread | None = None
        if rank == 0 and cp_url and workload_id and workload_token:
            advertise_host = _detect_advertise_host(child_env)
            reg_thread = threading.Thread(
                target=_wait_and_register_endpoint,
                kwargs={
                    "stop_event": stop_event,
                    "control_plane_url": cp_url,
                    "workload_id": workload_id,
                    "workload_token": workload_token,
                    "advertise_host": advertise_host,
                    "port": port,
                    "health_path": health_path,
                    "api_key": api_key_str,
                },
                daemon=True,
            )
            reg_thread.start()

        try:
            return proc.wait()
        finally:
            stop_event.set()
            if watcher is not None:
                watcher.stop(timeout_s=3.0)
            if reg_thread is not None:
                reg_thread.join(timeout=2.0)
    finally:
        if config_dir is not None:
            shutil.rmtree(config_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
