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

"""Monitoring stack for the eSurge engine: Prometheus, Eyvan, Grafana, and Console."""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
import typing
import urllib.error
import urllib.request
import uuid
import warnings
from typing import Any
from urllib.parse import urlparse

from ..metrics import get_metrics_collector, initialize_metrics


def _p50(metric: str) -> str:
    return f"histogram_quantile(0.5, rate({metric}_bucket[1m]))"


# (title, expr, x, y, w, h, panel_type, unit)
_DASHBOARD_PANEL_SPECS: tuple[tuple[str, str, int, int, int, int, str, str], ...] = (
    ("Tokens / sec", "esurge_tokens_per_second", 0, 0, 6, 4, "stat", "ops"),
    ("Running Requests", "esurge_running_requests", 6, 0, 6, 4, "stat", "short"),
    ("Waiting Requests", "esurge_waiting_requests", 12, 0, 6, 4, "stat", "short"),
    ("Batch Size", "esurge_batch_size", 18, 0, 6, 4, "stat", "short"),
    ("Throughput (tok/s)", "esurge_tokens_per_second", 0, 4, 12, 8, "timeseries", "ops"),
    ("Request Latency (p50 / p99)", _p50("esurge_request_duration_seconds"), 12, 4, 12, 8, "timeseries", "s"),
    ("Time to First Token (p50 / p99)", _p50("esurge_time_to_first_token_seconds"), 0, 12, 12, 8, "timeseries", "s"),
    ("Schedule Duration (p50)", _p50("esurge_schedule_duration_seconds"), 12, 12, 12, 8, "timeseries", "s"),
    ("Cache Pages (total vs used)", "esurge_cache_pages_total", 0, 20, 8, 8, "timeseries", ""),
    ("Cache Pages Used", "esurge_cache_pages_used", 8, 20, 8, 8, "timeseries", ""),
    ("Cache Hit Rate", "esurge_cache_hit_rate", 16, 20, 8, 8, "timeseries", "percentunit"),
    ("Model Execution Time (p50)", _p50("esurge_model_execution_duration_seconds"), 0, 28, 12, 8, "timeseries", "s"),
    ("Tokens Generated (rate)", "rate(esurge_tokens_generated_total[1m])", 12, 28, 12, 8, "timeseries", "ops"),
)


def _panel(
    title: str,
    expr: str,
    ds_uid: str,
    grid_x: int,
    grid_y: int,
    grid_w: int = 12,
    grid_h: int = 8,
    panel_id: int = 1,
    panel_type: str = "timeseries",
    unit: str = "",
    legend_mode: str = "list",
) -> dict:
    """Build one Grafana 9+ panel JSON object for a single Prometheus query."""
    ds_ref = {"type": "prometheus", "uid": ds_uid}
    options: dict[str, Any] = (
        {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "value", "graphMode": "area"}
        if panel_type == "stat"
        else {"legend": {"displayMode": legend_mode}, "tooltip": {"mode": "multi"}}
    )
    return {
        "id": panel_id,
        "title": title,
        "type": panel_type,
        "datasource": ds_ref,
        "targets": [{"datasource": dict(ds_ref), "expr": expr, "legendFormat": "{{__name__}}", "refId": "A"}],
        "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
        "gridPos": {"h": grid_h, "w": grid_w, "x": grid_x, "y": grid_y},
        "options": options,
    }


def _build_esurge_dashboard_model(datasource_uid: str) -> dict:
    """Build the canonical eSurge engine-overview Grafana dashboard JSON model."""
    return {
        "id": None,
        "uid": "esurge-overview",
        "title": "eSurge Engine Overview",
        "tags": ["esurge", "inference"],
        "timezone": "browser",
        "schemaVersion": 39,
        "version": 1,
        "refresh": "5s",
        "time": {"from": "now-15m", "to": "now"},
        "panels": [
            _panel(t, e, datasource_uid, gx, gy, gw, gh, i, pt, u)
            for i, (t, e, gx, gy, gw, gh, pt, u) in enumerate(_DASHBOARD_PANEL_SPECS, start=1)
        ],
    }


def _noop_info(*_args: Any, **_kwargs: Any) -> None:
    return None


def _grafana_auth_env(user: str, password: str, allow_anonymous: bool) -> dict[str, str]:
    env = {"GF_SECURITY_ADMIN_USER": user, "GF_SECURITY_ADMIN_PASSWORD": password}
    if allow_anonymous:
        env.update({"GF_AUTH_ANONYMOUS_ENABLED": "true", "GF_AUTH_ANONYMOUS_ORG_ROLE": "Admin"})
    return env


def _terminate_process(
    proc: subprocess.Popen | None, *, name: str, info: typing.Callable[..., None], timeout: float
) -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=timeout)
        info(" %s stopped", name)
    except Exception as exc:
        try:
            proc.kill()
            proc.wait(timeout=timeout)
            if isinstance(exc, subprocess.TimeoutExpired):
                info(" %s killed after terminate timeout", name)
        except Exception:
            if isinstance(exc, subprocess.TimeoutExpired):
                info(" Failed to kill %s after terminate timeout", name)


def _eyvan_urls_from_exporter(exporter: Any) -> dict[str, str]:
    pairs = (("eyvan_track", getattr(exporter, "store_root", None)), ("eyvan_run_id", getattr(exporter, "run_id", None)))
    return {k: str(v) for k, v in pairs if v}


class MonitoringStack:
    """Owns Prometheus, Eyvan tracking, Grafana, and Rich console lifecycle for eSurge."""

    _RESOURCE_ATTRS = (
        "_monitoring_initialized",
        "_console_monitor_active",
        "_monitoring_server",
        "_eyvan_exporter",
        "_grafana_container_name",
        "_grafana_container_id",
        "_grafana_process",
        "_grafana_temp_dir",
        "_prometheus_process",
        "_prometheus_temp_dir",
    )

    def __init__(self, *, info: typing.Callable[..., None], model_name: str | None = None) -> None:
        self._info, self._model_name = info, model_name
        self._monitoring_server = self._eyvan_exporter = self._eyvan_auto_run_name = self._monitoring_urls = None
        self._grafana_container_name = self._grafana_container_id = self._grafana_process = self._grafana_temp_dir = None
        self._grafana_url = self._prometheus_process = self._prometheus_temp_dir = None
        self._eyvan_init_failed = self._console_monitor_active = self._monitoring_initialized = False

    @property
    def monitoring_active(self) -> bool:
        return self._monitoring_initialized

    @property
    def has_active_resources(self) -> bool:
        return any(getattr(self, attr) for attr in self._RESOURCE_ATTRS)

    @property
    def monitoring_urls(self) -> dict[str, str] | None:
        return self._monitoring_urls

    def close(self) -> None:
        """Stop all active/partial monitoring resources and release engine logger references."""
        try:
            self.stop_monitoring()
        finally:
            self._info = _noop_info

    def _prepare_grafana_provisioning(
        self, datasource_name: str, datasource_uid: str, datasource_url: str, for_docker: bool = False
    ) -> str:
        root = tempfile.mkdtemp(prefix="esurge_grafana_")
        ds_dir, dash_dir, json_dir = (os.path.join(root, sub) for sub in ("datasources", "dashboards", "dashboard_json"))
        for path in (ds_dir, dash_dir, json_dir):
            os.makedirs(path, exist_ok=True)
        files = {
            os.path.join(ds_dir, "esurge-prometheus.yaml"): (
                f'apiVersion: 1\ndatasources:\n  - name: "{datasource_name}"\n    uid: "{datasource_uid}"\n'
                f'    type: prometheus\n    access: proxy\n    url: "{datasource_url}"\n'
                '    isDefault: true\n    editable: true\n    jsonData:\n      timeInterval: "1s"\n'
            ),
            os.path.join(dash_dir, "provider.yaml"): (
                'apiVersion: 1\nproviders:\n  - name: "esurge-autoprovisioned"\n    type: file\n'
                "    disableDeletion: false\n    updateIntervalSeconds: 10\n    options:\n"
                f"      path: {'/etc/grafana/provisioning/dashboard_json' if for_docker else json_dir}\n"
                "      foldersFromFilesStructure: false\n"
            ),
            os.path.join(json_dir, "esurge-overview.json"): json.dumps(
                _build_esurge_dashboard_model(datasource_uid), indent=2
            ),
        }
        for fpath, text in files.items():
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(text)
        return root

    def _start_local_grafana_service(
        self,
        provisioning_root: str,
        grafana_host: str | None,
        grafana_port: int,
        grafana_admin_user: str,
        grafana_admin_password: str,
        allow_anonymous: bool,
    ) -> str | None:
        if self._grafana_process:
            return self._grafana_url
        if not (grafana_exe := shutil.which("grafana-server")):
            return None
        data_dir, plugins_dir = (os.path.join(provisioning_root, d) for d in ("data", "plugins"))
        for d in (data_dir, plugins_dir):
            os.makedirs(d, exist_ok=True)
        env = {
            **os.environ,
            "GF_PATHS_PROVISIONING": provisioning_root,
            "GF_PATHS_DATA": data_dir,
            "GF_PATHS_PLUGINS": plugins_dir,
            "GF_SERVER_HTTP_PORT": str(grafana_port),
            **_grafana_auth_env(grafana_admin_user, grafana_admin_password, allow_anonymous),
        }
        cmd = [grafana_exe, "server"]
        if homepath := next((p for p in ("/usr/share/grafana", "/usr/local/share/grafana") if os.path.isdir(p)), None):
            cmd.extend(["--homepath", homepath])
        try:
            self._grafana_process = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as exc:
            self._info(" Failed to start local Grafana server: %s", exc)
            return None
        self._grafana_temp_dir, self._grafana_url = (
            provisioning_root,
            f"http://{grafana_host or 'localhost'}:{grafana_port}",
        )
        self._info(" Grafana started (local binary) at %s", self._grafana_url)
        return self._grafana_url

    def _start_docker_grafana_service(
        self,
        provisioning_root: str,
        grafana_host: str | None,
        grafana_port: int,
        grafana_image: str,
        grafana_admin_user: str,
        grafana_admin_password: str,
        allow_anonymous: bool,
        datasource_url: str,
    ) -> str | None:
        if self._grafana_container_name:
            return self._grafana_url
        if not (docker_exe := shutil.which("docker")):
            return None
        cname = f"esurge-grafana-{uuid.uuid4().hex[:8]}"
        env_flags = [
            tok
            for k, v in _grafana_auth_env(grafana_admin_user, grafana_admin_password, allow_anonymous).items()
            for tok in ("-e", f"{k}={v}")
        ]
        cmd = [
            docker_exe,
            "run",
            "--rm",
            "-d",
            "--name",
            cname,
            "-p",
            f"{grafana_port}:3000",
            "-v",
            f"{provisioning_root}:/etc/grafana/provisioning",
            "--add-host",
            "host.docker.internal:host-gateway",
            *env_flags,
            grafana_image,
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        except Exception as exc:
            detail = exc.stderr.strip() if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else str(exc)
            self._info(" Failed to start Grafana automatically: %s", detail)
            return None
        self._grafana_container_name, self._grafana_container_id = cname, result.stdout.strip() or cname
        self._grafana_temp_dir, self._grafana_url = (
            provisioning_root,
            f"http://{grafana_host or 'localhost'}:{grafana_port}",
        )
        self._info(" Grafana started (Docker) at %s (datasource -> %s)", self._grafana_url, datasource_url)
        return self._grafana_url

    def _start_prometheus_server(self, scrape_target: str, prometheus_server_port: int = 9090) -> str | None:
        if self._prometheus_process:
            return f"http://localhost:{prometheus_server_port}"
        if not (prometheus_exe := shutil.which("prometheus")):
            return None
        prom_dir = tempfile.mkdtemp(prefix="esurge_prometheus_")
        data_dir, config_path = os.path.join(prom_dir, "data"), os.path.join(prom_dir, "prometheus.yml")
        os.makedirs(data_dir, exist_ok=True)
        with open(config_path, "w", encoding="utf-8") as f:
            f.write(
                "global:\n  scrape_interval: 2s\n  evaluation_interval: 2s\n"
                "scrape_configs:\n  - job_name: esurge\n    metrics_path: /metrics\n"
                f"    static_configs:\n      - targets: ['{scrape_target}']\n"
            )
        cmd = [
            prometheus_exe,
            f"--config.file={config_path}",
            f"--storage.tsdb.path={data_dir}",
            f"--web.listen-address=0.0.0.0:{prometheus_server_port}",
            "--storage.tsdb.retention.time=1h",
            "--web.enable-lifecycle",
        ]
        try:
            self._prometheus_process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as exc:
            self._info(" Failed to start Prometheus server: %s", exc)
            shutil.rmtree(prom_dir, ignore_errors=True)
            return None
        self._prometheus_temp_dir = prom_dir
        url = f"http://localhost:{prometheus_server_port}"
        self._info(" Prometheus server started at %s (scraping %s)", url, scrape_target)
        return url

    def _stop_prometheus_server(self) -> None:
        _terminate_process(self._prometheus_process, name="Prometheus server", info=self._info, timeout=5)
        self._prometheus_process = None
        if self._prometheus_temp_dir:
            shutil.rmtree(self._prometheus_temp_dir, ignore_errors=True)
            self._prometheus_temp_dir = None

    def _provision_running_grafana(
        self,
        grafana_host: str | None,
        grafana_port: int,
        grafana_admin_user: str,
        grafana_admin_password: str,
        datasource_name: str,
        datasource_uid: str,
        datasource_url: str,
    ) -> str | None:
        base = f"http://{grafana_host or 'localhost'}:{grafana_port}"
        auth = base64.b64encode(f"{grafana_admin_user}:{grafana_admin_password}".encode()).decode()
        headers = {"Content-Type": "application/json", "Authorization": f"Basic {auth}"}

        def _req(path: str, payload: dict[str, Any] | None = None, *, method: str = "GET", timeout: float = 5) -> bytes:
            data = json.dumps(payload).encode() if payload is not None else None
            with urllib.request.urlopen(
                urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method), timeout=timeout
            ) as r:
                return r.read()

        try:
            _req("/api/health", timeout=3)
        except Exception:
            return None
        self._info(" Detected running Grafana at %s, provisioning via API...", base)
        ds_body = {
            "name": datasource_name,
            "uid": datasource_uid,
            "type": "prometheus",
            "access": "proxy",
            "url": datasource_url,
            "isDefault": True,
            "jsonData": {"timeInterval": "1s"},
        }
        try:
            _req("/api/datasources", ds_body, method="POST")
            self._info("  Datasource '%s' created", datasource_name)
        except urllib.error.HTTPError as e:
            if e.code != 409:
                self._info("  Failed to create datasource: %s", e)
                return None
            try:
                _req(f"/api/datasources/uid/{datasource_uid}", ds_body, method="PUT")
                self._info("  Datasource '%s' updated", datasource_name)
            except Exception as exc:
                self._info("  Failed to update datasource '%s': %s", datasource_name, exc)
                return None
        try:
            dash_body = {
                "dashboard": _build_esurge_dashboard_model(datasource_uid),
                "overwrite": True,
                "message": "Auto-provisioned by eSurge",
            }
            resp_data = json.loads(_req("/api/dashboards/db", dash_body, method="POST").decode())
            self._info("  Dashboard provisioned: %s", f"{base}{resp_data.get('url', '/d/esurge-overview')}")
        except Exception as e:
            self._info("  Failed to provision dashboard: %s", e)
            return None
        self._grafana_url = base
        return base

    def _start_grafana_service(
        self,
        prometheus_url: str | None,
        grafana_host: str | None,
        grafana_port: int,
        grafana_image: str,
        grafana_admin_user: str,
        grafana_admin_password: str,
        allow_anonymous: bool,
        datasource_name: str,
        datasource_uid: str | None,
        datasource_url: str | None,
        use_docker: bool,
    ) -> str | None:
        if self._grafana_container_name or self._grafana_process or self._grafana_url:
            return self._grafana_url
        if not prometheus_url:
            self._info(" Grafana autostart skipped: Prometheus URL unavailable")
            return None

        datasource_uid = datasource_uid or "esurge-prometheus"
        parsed = urlparse(prometheus_url)
        host = parsed.hostname or "localhost"
        scrape_target = f"{'localhost' if host == '0.0.0.0' else host}:{parsed.port or 11184}"

        prom_url, started_prom = datasource_url, False
        if not prom_url:
            had_prom = self._prometheus_process is not None
            prom_url = self._start_prometheus_server(scrape_target=scrape_target, prometheus_server_port=9090)
            started_prom = bool(not had_prom and prom_url and self._prometheus_process is not None)
        if not prom_url:
            self._info(
                " Grafana autostart skipped: could not start Prometheus server (install prometheus: https://prometheus.io/download/)"
            )
            return None

        docker_prom_url = prom_url
        for h in ("0.0.0.0", "localhost", "127.0.0.1"):
            docker_prom_url = docker_prom_url.replace(h, "host.docker.internal")
        common_kw = {
            "grafana_host": grafana_host,
            "grafana_port": grafana_port,
            "grafana_admin_user": grafana_admin_user,
            "grafana_admin_password": grafana_admin_password,
        }

        def _try_launch(
            for_docker: bool, ds_url: str, launcher: typing.Callable[..., str | None], **extra: Any
        ) -> str | None:
            root = self._prepare_grafana_provisioning(
                datasource_name=datasource_name,
                datasource_uid=datasource_uid,
                datasource_url=ds_url,
                for_docker=for_docker,
            )
            if url := launcher(provisioning_root=root, allow_anonymous=allow_anonymous, **common_kw, **extra):
                return url
            shutil.rmtree(root, ignore_errors=True)
            return None

        launched_url: str | None = None
        try:
            launched_url = self._provision_running_grafana(
                **common_kw, datasource_name=datasource_name, datasource_uid=datasource_uid, datasource_url=prom_url
            ) or _try_launch(False, prom_url, self._start_local_grafana_service)
            if not launched_url:
                if not use_docker:
                    self._info(" Grafana autostart skipped: local server unavailable and Docker disabled")
                else:
                    launched_url = _try_launch(
                        True,
                        docker_prom_url,
                        self._start_docker_grafana_service,
                        grafana_image=grafana_image,
                        datasource_url=docker_prom_url,
                    )
            return launched_url
        finally:
            if started_prom and not launched_url:
                self._stop_prometheus_server()

    def _stop_grafana_service(self) -> None:
        container = self._grafana_container_id or self._grafana_container_name
        if container and (docker_exe := shutil.which("docker")):
            try:
                subprocess.run(
                    [docker_exe, "stop", container], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False
                )
                self._info(" Grafana container stopped")
            except Exception:
                self._info(" Failed to stop Grafana container %s", container)
        _terminate_process(self._grafana_process, name="Grafana process", info=self._info, timeout=2)
        self._grafana_process = None
        self._stop_prometheus_server()
        if self._grafana_temp_dir:
            shutil.rmtree(self._grafana_temp_dir, ignore_errors=True)
        self._grafana_container_name = self._grafana_container_id = self._grafana_temp_dir = self._grafana_url = None

    @staticmethod
    def _should_enable_eyvan_track(enable_eyvan_track: bool | None, eyvan_track_uri: str | None) -> bool:
        if enable_eyvan_track is not None:
            return bool(enable_eyvan_track)
        if (eyvan_track_uri and str(eyvan_track_uri).strip()) or (
            (os.environ.get("EYVAN_TRACKING_URI") or "").strip() or (os.environ.get("EYVAN_WORKLOAD_ID") or "").strip()
        ):
            return True
        from easydel.utils.eyvan_helpers import is_eyvan_auto_track_enabled

        if not is_eyvan_auto_track_enabled():
            return False
        try:
            from .. import monitoring as _m

            return bool(_m.EYVAN_TRACK_AVAILABLE and _m._eyvan_track is not None)
        except Exception:
            return False

    def _start_eyvan_tracking_service(self, **kw: Any) -> dict[str, str]:
        if self._eyvan_init_failed:
            return {}
        if self._eyvan_exporter is not None:
            return _eyvan_urls_from_exporter(self._eyvan_exporter)

        iv, log_iv = kw["eyvan_track_interval"], kw["log_interval"]
        eff_interval = float(iv) if iv is not None else (float(log_iv) if log_iv and log_iv > 0 else 5.0)
        engine_config: dict[str, Any] = {
            "engine": "eSurge",
            "enable_prometheus": bool(kw["enable_prometheus"]),
            "prometheus_port": int(kw["prometheus_port"]),
            "eyvan_track_interval_s": eff_interval,
            "eyvan_track_flush_interval_s": float(kw["eyvan_track_flush_interval_s"]),
            **({"model_name": str(self._model_name)} if self._model_name else {}),
        }
        try:
            from ..monitoring import _resolve_esurge_eyvan_run_name, start_eyvan_tracking

            raw_name = kw["eyvan_track_name"]
            if isinstance(raw_name, str) and raw_name.strip():
                resolved_name = raw_name.strip()
            else:
                self._eyvan_auto_run_name = self._eyvan_auto_run_name or _resolve_esurge_eyvan_run_name(
                    model_name=self._model_name if isinstance(self._model_name, str) else None
                )
                resolved_name = self._eyvan_auto_run_name
            exporter = start_eyvan_tracking(
                name=resolved_name,
                update_interval=eff_interval,
                config=engine_config,
                owner=self,
                run_owner=kw.get("eyvan_track_owner"),
                **{
                    k: kw.get(f"eyvan_track_{k}")
                    for k in ("project", "group", "tags", "uri", "flush_interval_s", "visibility", "experiment")
                },
            )
        except ImportError:
            self._eyvan_init_failed = True
            self._info(" Eyvan tracking unavailable (install eyvan)")
            return {}
        except Exception as e:
            self._eyvan_init_failed = True
            warnings.warn(
                f"Failed to initialize eSurge Eyvan tracking ({type(e).__name__}: {e}); "
                "disabling Eyvan tracking for this monitoring stack.",
                UserWarning,
                stacklevel=2,
            )
            self._info(f" Failed to start Eyvan tracking: {e}")
            return {}

        self._eyvan_exporter = exporter
        out = _eyvan_urls_from_exporter(exporter)
        if "eyvan_track" in out and "eyvan_run_id" in out:
            run_name = getattr(getattr(exporter, "run", None), "name", None)
            self._info(
                " Eyvan tracking active: %s (run_id=%s%s) — view with `eyvan dashboard`",
                out["eyvan_track"],
                out["eyvan_run_id"],
                f", name={run_name}" if run_name else "",
            )
        return out

    def start_monitoring(
        self,
        dashboard_port: int | None = None,
        prometheus_port: int = 11184,
        dashboard_host: str | None = None,
        enable_prometheus: bool = True,
        enable_dashboard: bool | None = None,
        enable_console: bool = False,
        log_file: str | None = None,
        log_interval: float = 10.0,
        history_size: int = 1000,
        enable_detailed_logging: bool = True,
        start_grafana: bool = True,
        grafana_port: int = 3000,
        grafana_host: str | None = None,
        grafana_image: str = "grafana/grafana-oss:latest",
        grafana_use_docker: bool = False,
        grafana_admin_user: str = "admin",
        grafana_admin_password: str = "admin",
        grafana_allow_anonymous: bool = True,
        grafana_datasource_name: str = "eSurge Prometheus",
        grafana_datasource_uid: str | None = None,
        grafana_datasource_url: str | None = None,
        enable_eyvan_track: bool | None = None,
        eyvan_track_uri: str | None = None,
        eyvan_track_project: str | None = None,
        eyvan_track_name: str | None = None,
        eyvan_track_group: str | None = None,
        eyvan_track_owner: str | None = None,
        eyvan_track_visibility: str | None = None,
        eyvan_track_experiment: str | None = None,
        eyvan_track_tags: tuple[str, ...] | list[str] | None = None,
        eyvan_track_interval: float | None = None,
        eyvan_track_flush_interval_s: float = 5.0,
    ) -> dict[str, str]:
        """Start Prometheus, Eyvan tracking, Grafana, and/or Rich console monitoring."""
        loc = locals()
        eyvan_enabled = self._should_enable_eyvan_track(enable_eyvan_track, eyvan_track_uri)
        grafana_kw = {
            "grafana_host": grafana_host or dashboard_host,
            "allow_anonymous": grafana_allow_anonymous,
            "datasource_name": grafana_datasource_name,
            "datasource_uid": grafana_datasource_uid,
            "datasource_url": grafana_datasource_url,
            "use_docker": grafana_use_docker,
            **{k: loc[k] for k in ("grafana_port", "grafana_image", "grafana_admin_user", "grafana_admin_password")},
        }
        eyvan_kw = {
            "enable_prometheus": enable_prometheus,
            "prometheus_port": prometheus_port,
            "log_interval": log_interval,
            **{k: v for k, v in loc.items() if k.startswith("eyvan_track_")},
        }

        if self._monitoring_initialized:
            existing = dict(self._monitoring_urls or {})
            if start_grafana and not self._grafana_container_name and not self._grafana_url:
                if gurl := self._start_grafana_service(prometheus_url=existing.get("prometheus"), **grafana_kw):
                    existing["grafana"] = gurl
            if eyvan_enabled and self._eyvan_exporter is None:
                existing.update(self._start_eyvan_tracking_service(**eyvan_kw))
            if existing != (self._monitoring_urls or {}):
                self._monitoring_urls = existing
            self._info("Monitoring already initialized for this eSurge instance")
            return self._monitoring_urls or {}

        self._info("Starting eSurge monitoring services...")
        if not get_metrics_collector():
            initialize_metrics(
                log_file=log_file,
                log_interval=log_interval,
                history_size=history_size,
                enable_detailed_logging=enable_detailed_logging,
            )
            self._info(" Metrics collection initialized")

        urls: dict[str, str] = {}
        try:
            if enable_prometheus:
                try:
                    from ..monitoring import start_monitoring_server

                    self._monitoring_server = start_monitoring_server(
                        prometheus_port=prometheus_port, update_interval=1.0, owner=self
                    )
                    actual = getattr(self._monitoring_server, "prometheus_port", None)
                    port = int(prometheus_port if actual is None else actual)
                    urls["prometheus"] = f"http://{dashboard_host or '0.0.0.0'}:{port}/metrics"
                    self._info(f" Prometheus metrics: {urls['prometheus']}")
                    self._info(" Point Grafana at the Prometheus endpoint to visualize eSurge metrics.")
                except ImportError:
                    self._info(" Prometheus monitoring unavailable (install prometheus-client)")
                except Exception as e:
                    self._info(f" Failed to start Prometheus server: {e}")
            elif start_grafana:
                self._info(" Grafana autostart skipped because Prometheus exporter is disabled")

            if enable_dashboard or dashboard_port or dashboard_host:
                self._info(" The built-in web dashboard has been removed. Use Prometheus + Grafana for charts.")
            if (
                start_grafana
                and enable_prometheus
                and (gurl := self._start_grafana_service(prometheus_url=urls.get("prometheus"), **grafana_kw))
            ):
                urls["grafana"] = gurl
                self._info(f" Grafana UI: {gurl}")
            if eyvan_enabled:
                urls.update(self._start_eyvan_tracking_service(**eyvan_kw))
            if enable_console:
                try:
                    from ..monitoring import start_console_monitor

                    self._info(" Starting console monitor...")
                    start_console_monitor(refresh_rate=1.0, owner=self)
                    self._console_monitor_active = True
                except ImportError:
                    self._info(" Console monitor unavailable (install rich)")
                except Exception as e:
                    self._info(f" Failed to start console monitor: {e}")

            self._monitoring_initialized, self._monitoring_urls = True, urls
            self._info(
                " Monitoring services started successfully!"
                if urls
                else " No monitoring services were started successfully"
            )
            if urls:
                self._info(" Metrics will be automatically collected during inference")
            return urls
        except BaseException:
            self.stop_monitoring()
            raise

    def stop_monitoring(self) -> None:
        """Release all monitoring leases and shut down Prometheus/Eyvan/Grafana/console."""
        if not self.has_active_resources:
            self._info("No monitoring services to stop")
            return
        self._info("Stopping eSurge monitoring services...")
        eyvan_exporter = self._eyvan_exporter
        try:
            from ..monitoring import stop_monitoring as _stop_global_monitoring

            _stop_global_monitoring(owner=self)
            if self._monitoring_server:
                self._info(" Prometheus monitoring released")
            if eyvan_exporter is not None:
                self._info(" Eyvan tracking stopped and flushed")
        except Exception as e:
            self._info(f" Error stopping monitoring services: {e}")
        if eyvan_exporter is not None and not getattr(eyvan_exporter, "closed", False):
            try:
                eyvan_exporter.close()
            except Exception as e:
                self._info(f" Error closing Eyvan exporter: {e}")
        self._monitoring_server = self._eyvan_exporter = self._eyvan_auto_run_name = self._monitoring_urls = None
        self._eyvan_init_failed = self._console_monitor_active = self._monitoring_initialized = False
        self._stop_grafana_service()
        self._info(" Monitoring services stopped")
