# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Bootstrap rendering for a native Eyvan worker on a Compute Engine VM."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import shlex
import typing as tp
from pathlib import PurePosixPath

from eyvan._internal.json_types import JsonObject, model_json
from eyvan.records import NativeContainerConfig, NativeRuntimeConfig
from eyvan.worker.runtime._runtime_common import validate_container_artifact_mounts, validate_env_map
from eyvan.worker.runtime.dependency_entry import DEFAULT_CACHE_ROOT as DEPENDENCY_CACHE_ROOT

_WORKLOAD_RUNTIME_ENVIRONMENT = "/etc/eyvan-native/workload-runtime.json"
_WORKLOAD_CONTAINER_RUNTIME = "/etc/eyvan-native/container-runtime.json"
_DECLARED_PYTHON_MAJOR_MINOR = re.compile(r"\d+\.\d+")
_ACCELERATOR_DEVICE_GLOB = "/dev/vfio/* /dev/vfio/devices/* /dev/accel* /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia[0-9]*"
NATIVE_WORKER_BOOTSTRAP_REVISION = "2026-09-26.1"


def _required(value: str, name: str) -> str:
    if not (normalized := value.strip()):
        raise ValueError(f"native worker {name} must be a non-empty string")
    if "\x00" in normalized:
        raise ValueError(f"native worker {name} must not contain NUL bytes")
    return normalized


def _runtime_environment(value: tp.Mapping[str, str] | None) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, tp.Mapping):
        raise ValueError("native worker runtime environment must be a mapping")
    return validate_env_map(
        value.items(), label="native worker runtime", strict_names=True, forbid_newlines=False, forbid_nul=True
    )


def _container_runtime_payload(
    container: NativeContainerConfig | None, artifact_mounts: tp.Sequence[str] | None
) -> JsonObject | None:
    mounts = validate_container_artifact_mounts(artifact_mounts)
    if container is None:
        if mounts:
            raise ValueError("native worker container artifact mounts require a container runtime")
        return None
    if not isinstance(container, NativeContainerConfig):
        raise ValueError("native worker container runtime must be a NativeContainerConfig")
    return {"artifact_mounts": list(mounts), "container": model_json(container)}


def _encode_private_json_lines(payload: tp.Mapping[str, tp.Any], target_path: str) -> str:
    encoded = base64.b64encode(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).decode()
    q = shlex.quote(target_path)
    return f"(umask 077; printf '%s' {shlex.quote(encoded)} | base64 --decode > {q})\nchmod 0600 {q}"


def render_native_runtime_setup(runtime: NativeRuntimeConfig) -> str | None:
    """Render trusted fleet setup executed after the Eyvan worker venv is ready."""
    if not isinstance(runtime, NativeRuntimeConfig):
        raise ValueError("native runtime setup requires a NativeRuntimeConfig")
    if not runtime.artifacts and not runtime.init_commands:
        return None
    lines = [
        "# Eyvan declarative native runtime setup.",
        *(f"export {k}={shlex.quote(v)}" for k, v in sorted(runtime.env.items())),
    ]
    for a in runtime.artifacts:
        src, dst = shlex.quote(a.source), shlex.quote(a.destination)
        parent = dst if a.recursive else shlex.quote(str(PurePosixPath(a.destination).parent))
        flag = "--recursive " if a.recursive else ""
        lines.extend((f"install -d -m 0755 {parent}", f"gcloud storage cp {flag}{src} {dst}"))
    lines.extend(cmd.rstrip() for cmd in runtime.init_commands)
    return "\n".join(lines)


def _sha256(value: str | None, name: str, *, required: bool) -> str | None:
    if value is None:
        if required:
            raise ValueError(f"native worker {name} SHA-256 is required")
        return None
    normalized = _required(value, f"{name} SHA-256")
    if re.fullmatch(r"[0-9a-f]{64}", normalized) is None:
        raise ValueError(f"native worker {name} SHA-256 must be 64 lowercase hexadecimal characters")
    return normalized


def _gcs_source(uri: str, generation: str | None, name: str) -> str:
    if generation is None:
        return uri
    normalized = _required(generation, f"{name} GCS generation")
    if not uri.startswith("gs://"):
        raise ValueError(f"native worker {name} generation is supported only for gs:// artifacts")
    if "#" in uri:
        raise ValueError(f"native worker {name} URI must not include a generation fragment twice")
    if re.fullmatch(r"[1-9][0-9]*", normalized) is None:
        raise ValueError(f"native worker {name} GCS generation must be a positive decimal integer")
    return f"{uri}#{normalized}"


def _verify_sha256(path: str, digest: str, name: str) -> tuple[str, str]:
    return (
        f"command -v sha256sum >/dev/null 2>&1 "
        f"|| {{ echo 'Eyvan {name} verification requires sha256sum' >&2; exit 1; }}",
        f"printf '%s\\n' {shlex.quote(f'{digest}  {path}')} | sha256sum --check --strict -",
    )


def _install_command(
    package: str,
    *,
    python: str,
    package_sha256: str | None = None,
    package_generation: str | None = None,
    wheelhouse: str | None = None,
    wheelhouse_sha256: str | None = None,
    wheelhouse_generation: str | None = None,
) -> str:
    wh_lines: tuple[str, ...] = ()
    pip_flags = "--no-cache-dir --upgrade"
    if wheelhouse is not None:
        expected_wh = _sha256(wheelhouse_sha256, "wheelhouse", required=True)
        assert expected_wh is not None
        wh_path = "/var/lib/eyvan/bootstrap/wheelhouse.zip"
        wh_lines = (
            f"gcloud storage cp {shlex.quote(_gcs_source(wheelhouse, wheelhouse_generation, 'wheelhouse'))} {wh_path}",
            *_verify_sha256(wh_path, expected_wh, "wheelhouse"),
            "rm -rf /var/lib/eyvan/bootstrap/wheels",
            "mkdir -p /var/lib/eyvan/bootstrap/wheels",
            f"{python} -m zipfile -e {wh_path} /var/lib/eyvan/bootstrap/wheels",
        )
        pip_flags = "--no-cache-dir --no-index --find-links /var/lib/eyvan/bootstrap/wheels --upgrade"
    elif wheelhouse_sha256 is not None or wheelhouse_generation is not None:
        raise ValueError("native worker wheelhouse digest/generation requires a wheelhouse URI")
    if package.startswith("gs://"):
        segments = package.split("#", 1)[0].rstrip("/").split("/")
        wheel_name = segments[-1]
        if not wheel_name.endswith(".whl") or wheel_name == ".whl":
            raise ValueError("native worker GCS package must name a .whl file")
        inferred = segments[-2] if len(segments) >= 2 and re.fullmatch(r"[0-9a-f]{64}", segments[-2]) else None
        expected_pkg = _sha256(package_sha256 or inferred, "package", required=True)
        assert expected_pkg is not None
        wheel_path = f"/var/lib/eyvan/bootstrap/{wheel_name}"
        q_wheel = shlex.quote(wheel_path)
        return "\n".join(
            (
                "mkdir -p /var/lib/eyvan/bootstrap",
                f"gcloud storage cp {shlex.quote(_gcs_source(package, package_generation, 'package'))} {q_wheel}",
                *_verify_sha256(wheel_path, expected_pkg, "package"),
                *wh_lines,
                f"{python} -m pip install {pip_flags} --force-reinstall --no-deps {q_wheel}",
                f"{python} -m pip install {pip_flags} {q_wheel}",
            )
        )
    if package_sha256 is not None or package_generation is not None:
        raise ValueError("native worker package digest/generation requires a gs:// wheel URI")
    q = shlex.quote(package)
    if package.endswith(".whl"):
        return "\n".join(
            (
                *wh_lines,
                f"{python} -m pip install {pip_flags} --force-reinstall --no-deps {q}",
                f"{python} -m pip install {pip_flags} {q}",
            )
        )
    return "\n".join((*wh_lines, f"{python} -m pip install {pip_flags} {q}"))


def derive_native_worker_token(
    shared_secret: str | None, management_uid: str, *, provider_generation: int = 1
) -> str | None:
    """Derive a VM-scoped worker credential without exposing the agent secret."""
    if shared_secret is None:
        return None
    shared_secret, management_uid = (
        _required(shared_secret, "shared secret"),
        _required(management_uid, "management UID"),
    )
    if isinstance(provider_generation, bool) or not isinstance(provider_generation, int) or provider_generation < 1:
        raise ValueError("native worker provider generation must be a positive integer")
    return hmac.new(
        shared_secret.encode(), f"eyvan-native-worker:{management_uid}:r{provider_generation}".encode(), hashlib.sha256
    ).hexdigest()


def build_native_worker_startup_script(
    *,
    package: str,
    port: int,
    state_dir: str,
    worker_secret_resource: str | None = None,
    worker_secret_file: str | None = None,
    worker_tls_secret_resource: str | None = None,
    package_sha256: str | None = None,
    package_generation: str | None = None,
    wheelhouse: str | None = None,
    wheelhouse_sha256: str | None = None,
    wheelhouse_generation: str | None = None,
    before_start: str | None = None,
    runtime_setup: str | None = None,
    runtime_env: tp.Mapping[str, str] | None = None,
    runtime_container: NativeContainerConfig | None = None,
    container_artifact_mounts: tp.Sequence[str] | None = None,
    runtime_python: str | None = None,
) -> str:
    """Render an idempotent systemd bootstrap script for one native worker."""
    package, state_dir = _required(package, "package"), _required(state_dir, "state directory")
    if (worker_secret_resource is None) == (worker_secret_file is None):
        raise ValueError("native worker requires exactly one secret resource or secret file")
    if worker_secret_resource is not None:
        worker_secret_resource = _required(worker_secret_resource, "secret resource")
    if worker_secret_file is not None:
        worker_secret_file = _required(worker_secret_file, "secret file")
        src = PurePosixPath(worker_secret_file)
        if not src.is_absolute() or ".." in src.parts or str(src) == "/":
            raise ValueError("native worker secret file must be an absolute non-root path without '..'")
    if runtime_python is not None:
        if (m := _DECLARED_PYTHON_MAJOR_MINOR.match(runtime_python)) is not None and not (3, 11) <= tuple(
            map(int, m.group(0).split("."))
        ) < (3, 14):
            raise ValueError("Eyvan workers require Python 3.11 through 3.13; choose a supported runtime.python")
    if wheelhouse is not None:
        wheelhouse = _required(wheelhouse, "wheelhouse")
    if port <= 0 or port > 65535:
        raise ValueError("native worker port must be between 1 and 65535")
    if before_start is not None and not before_start.strip():
        raise ValueError("native worker setup script must be non-empty when set")
    if runtime_setup is not None and not runtime_setup.strip():
        raise ValueError("native worker runtime setup must be non-empty when set")

    runtime_env_map = _runtime_environment(runtime_env)
    container_payload = _container_runtime_payload(runtime_container, container_artifact_mounts)
    supported_python = shlex.quote("import sys; raise SystemExit(not ((3, 11) <= sys.version_info[:2] < (3, 14)))")
    venv_dir, python_home, runtime_dir = "/opt/eyvan-native/venv", "/opt/eyvan-native/python", "/run/eyvan-native"
    venv_python, secret_path = f"{venv_dir}/bin/python", f"{runtime_dir}/worker-secret"
    workload_user, workload_dir, multihost_dir = (
        "eyvan-workload",
        "/var/lib/eyvan/workload",
        "/opt/eyvan-native/multihost",
    )
    systemd_runtime_env = "/etc/eyvan-native/systemd-runtime.env"

    command_parts = [
        f"{venv_python} -m eyvan.worker.runtime.native_worker",
        "--host 0.0.0.0",
        f"--port {port}",
        f"--state-dir {shlex.quote(state_dir)}",
        f"--secret-file {shlex.quote(secret_path)}",
    ]
    tls_pre_start = ""
    if worker_tls_secret_resource is not None:
        from eyvan.worker.runtime.native_tls_bootstrap import validate_tls_secret_resource

        validate_tls_secret_resource(worker_tls_secret_resource)
        tls_dir = f"{runtime_dir}/tls"
        tls_pre_start = (
            f"ExecStartPre={venv_python} -m eyvan.worker.runtime.native_tls_bootstrap "
            f"--resource {worker_tls_secret_resource} --directory {tls_dir}\n"
        )
        command_parts.extend(
            (
                "--mtls-mode required",
                f"--mtls-trust-bundle {tls_dir}/trust_bundle.pem",
                f"--mtls-certificate {tls_dir}/certificate.pem",
                f"--mtls-private-key {tls_dir}/private_key.pem",
            )
        )
    if runtime_env_map:
        command_parts.extend(("--runtime-env-file", shlex.quote(_WORKLOAD_RUNTIME_ENVIRONMENT)))
    if container_payload is not None:
        command_parts.extend(("--container-runtime-file", shlex.quote(_WORKLOAD_CONTAINER_RUNTIME)))
    command_parts.append("--systemd-transient")
    fetch_secret = (
        f"install -o root -g root -m 0600 {shlex.quote(worker_secret_file)} {shlex.quote(secret_path)}"
        if worker_secret_file is not None
        else (
            f"umask 077; gcloud secrets versions access {shlex.quote(tp.cast(str, worker_secret_resource))} "
            f"> {shlex.quote(secret_path)}"
        )
    )

    unit = f"""[Unit]
Description=Eyvan native worker
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
RuntimeDirectory=eyvan-native
RuntimeDirectoryMode=0700
Environment=PYTHONUNBUFFERED=1
Environment=PATH={venv_dir}/bin:/snap/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
Environment=VIRTUAL_ENV={venv_dir}
Environment=EYVAN_NATIVE_WORKLOAD_USER={workload_user}
Environment=EYVAN_NATIVE_WORKLOAD_GROUP={workload_user}
Environment=EYVAN_NATIVE_WORKLOAD_DIRECTORY={workload_dir}
Environment=XDG_CACHE_HOME={workload_dir}/.cache
EnvironmentFile={systemd_runtime_env}
{tls_pre_start}ExecStartPre=/bin/sh -ec {shlex.quote(fetch_secret)}
ExecStart={" ".join(command_parts)}
KillMode=control-group
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target"""

    blocks: list[str] = [
        """#!/bin/bash
set -euo pipefail
eyvan_apt_get() {
  if ! command -v apt-get >/dev/null 2>&1; then
    echo 'Eyvan bootstrap requires apt-get for this operation' >&2
    return 127
  fi
  command apt-get -o DPkg::Lock::Timeout=300 "$@"
}"""
    ]
    if before_start:
        blocks.append(f"\n# Fleet-provided setup runs before the Eyvan worker service.\n{before_start.rstrip()}")
    needs_gcloud = (
        worker_secret_file is None
        or package.startswith("gs://")
        or wheelhouse is not None
        or worker_tls_secret_resource is not None
    )
    gcloud_check = (
        "if ! command -v gcloud >/dev/null 2>&1; then\n"
        "  echo 'Eyvan native worker requires gcloud in the VM image' >&2\n"
        "  exit 1\n"
        "fi\n"
        if needs_gcloud
        else ""
    )
    blocks.append(f"""
export DEBIAN_FRONTEND=noninteractive
mkdir -p /var/lib/eyvan/bootstrap
{gcloud_check}if ! command -v systemd-run >/dev/null 2>&1 || ! command -v systemctl >/dev/null 2>&1; then
  echo 'Eyvan native worker requires systemd-run and systemctl in the VM image' >&2
  exit 1
fi
if ! command -v runuser >/dev/null 2>&1; then
  echo 'Eyvan native worker requires runuser in the VM image' >&2
  exit 1
fi
systemd_version=$(systemctl --version | awk 'NR == 1 {{ print $2 }}')
systemd_exit_type_cgroup=0
if [ "${{systemd_version}}" -ge 250 ] 2>/dev/null; then
  systemd_exit_type_cgroup=1
fi
install -d -m 0755 /etc/eyvan-native
printf 'EYVAN_SYSTEMD_EXIT_TYPE_CGROUP=%s\\n' "${{systemd_exit_type_cgroup}}" > {systemd_runtime_env}
chmod 0644 {systemd_runtime_env}""")
    if runtime_env_map:
        blocks.append(_encode_private_json_lines(runtime_env_map, _WORKLOAD_RUNTIME_ENVIRONMENT))
    if container_payload is not None:
        blocks.append(_encode_private_json_lines(container_payload, _WORKLOAD_CONTAINER_RUNTIME))
    if runtime_python is not None:
        pinned = _DECLARED_PYTHON_MAJOR_MINOR.match(runtime_python)
        ver = pinned.group(0) if pinned else runtime_python
        ver_check = f"import sys; raise SystemExit(0 if '.'.join(map(str, sys.version_info[:2])) == '{ver}' else 1)"
        blocks.append(f"""# Eyvan fleet declares Python {runtime_python} for its workers.
if ! {venv_python} -c "{ver_check}" >/dev/null 2>&1 \\
   || readlink -f {venv_python} | grep -qE "^/(root|home)/"; then
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
  fi
  if ! command -v uv >/dev/null 2>&1; then
    echo 'Eyvan needs uv to build a Python {runtime_python} worker environment' >&2
    exit 1
  fi
  install -d -m 0755 {python_home}
  rm -rf {venv_dir}
  env UV_PYTHON_INSTALL_DIR={python_home} uv venv --seed --python {shlex.quote(runtime_python)} {venv_dir}
fi""")
    install_cmd = _install_command(
        package,
        python=venv_python,
        package_sha256=package_sha256,
        package_generation=package_generation,
        wheelhouse=wheelhouse,
        wheelhouse_sha256=wheelhouse_sha256,
        wheelhouse_generation=wheelhouse_generation,
    )
    blocks.append(f"""if ! {venv_python} -c {supported_python} >/dev/null 2>&1; then
  rm -rf {venv_dir}
fi
if ! {venv_python} -m pip --version >/dev/null 2>&1; then
  rm -rf {venv_dir}
  eyvan_python=python3
  if ! python3 -c {supported_python} >/dev/null 2>&1 || ! python3 -m ensurepip --version >/dev/null 2>&1; then
    for eyvan_dir in $(printf '%s' "${{PATH}}" | tr ':' ' ') /usr/local/bin /usr/bin; do
     for candidate in "${{eyvan_dir}}"/python3.*; do
      [ -x "${{candidate}}" ] || continue
      if "${{candidate}}" -c {supported_python} >/dev/null 2>&1 \\
         && "${{candidate}}" -m ensurepip --version >/dev/null 2>&1; then
        eyvan_python="${{candidate}}"
        echo "Eyvan native worker is using ${{candidate}} for its virtual environment; "\\
             "python3 has no ensurepip or is outside supported Python 3.11 through 3.13" >&2
        break
      fi
     done
     if [ "${{eyvan_python}}" != python3 ]; then break; fi
    done
  fi
  if ! "${{eyvan_python}}" -c {supported_python} >/dev/null 2>&1; then
    echo 'Eyvan requires Python 3.11 through 3.13; set runtime.python to a supported version' >&2
    exit 1
  fi
  if ! "${{eyvan_python}}" -m ensurepip --version >/dev/null 2>&1; then
    if ! command -v apt-get >/dev/null 2>&1; then
      echo 'Eyvan native worker requires Python venv support and apt-get is unavailable' >&2
      exit 1
    fi
    if ! eyvan_apt_get update || ! eyvan_apt_get install -y --no-install-recommends python3-venv; then
      echo 'Eyvan native worker could not install python3-venv from apt' >&2
    fi
  fi
  if ! "${{eyvan_python}}" -m ensurepip --version >/dev/null 2>&1; then
    echo 'Eyvan native worker could not install Python venv support' >&2
    exit 1
  fi
  "${{eyvan_python}}" -m venv --system-site-packages {venv_dir}
fi
{install_cmd}
chmod -R a+rX {venv_dir}
install -d -m 0755 {multihost_dir}
multihost_module=$({venv_python} -c "import eyvan.worker.runtime._multihost_site as module; print(module.__file__)")
install -m 0644 "${{multihost_module}}" {multihost_dir}/eyvan_multihost.py
dist_env_module=$({venv_python} -c "import eyvan.worker.distributed_environment as module; print(module.__file__)")
install -m 0644 "${{dist_env_module}}" {multihost_dir}/eyvan_distributed_environment.py
region_guard_module=$({venv_python} -c "import eyvan.storage._region_guard as module; print(module.__file__)")
install -m 0644 "${{region_guard_module}}" {multihost_dir}/eyvan_region_guard.py
cat >{multihost_dir}/sitecustomize.py <<'EYVAN_MULTIHOST_SITECUSTOMIZE'
from eyvan_multihost import initialize_worker_runtime

initialize_worker_runtime()
EYVAN_MULTIHOST_SITECUSTOMIZE
chmod 0644 {multihost_dir}/sitecustomize.py
if ! getent group {workload_user} >/dev/null 2>&1; then
  groupadd --system {workload_user}
fi
if ! id -u {workload_user} >/dev/null 2>&1; then
  useradd --system --gid {workload_user} --home-dir {workload_dir} \\
    --create-home --shell /usr/sbin/nologin {workload_user}
fi
if ! runuser -u {workload_user} -- {venv_python} -c 'import sys' >/dev/null 2>&1; then
  echo 'Eyvan native worker virtual environment is not executable by the workload user; ' \\
       'install its interpreter under a shared path such as /opt/eyvan-native/python' >&2
  exit 1
fi
install -d -o {workload_user} -g {workload_user} -m 0750 {workload_dir} {workload_dir}/.cache {DEPENDENCY_CACHE_ROOT}
for device in {_ACCELERATOR_DEVICE_GLOB}; do
  [ -c "${{device}}" ] || continue
  device_group=$(stat -c '%G' "${{device}}")
  if [ "${{device_group}}" != root ] && getent group "${{device_group}}" >/dev/null 2>&1; then
    usermod -a -G "${{device_group}}" {workload_user}
  fi
done
needs_device_acl=0
for device in {_ACCELERATOR_DEVICE_GLOB}; do
  [ -c "${{device}}" ] || continue
  if ! runuser -u {workload_user} -- test -r "${{device}}" -a -w "${{device}}"; then
    needs_device_acl=1
    break
  fi
done
if [ "${{needs_device_acl}}" -eq 1 ]; then
  if ! command -v setfacl >/dev/null 2>&1; then
    if ! command -v apt-get >/dev/null 2>&1; then
      echo 'Eyvan native worker requires setfacl to grant workload access to accelerator devices' >&2
      exit 1
    fi
    eyvan_apt_get update
    eyvan_apt_get install -y --no-install-recommends acl
  fi
  for device in {_ACCELERATOR_DEVICE_GLOB}; do
    [ -c "${{device}}" ] || continue
    setfacl -m u:{workload_user}:rw "${{device}}"
  done
fi
for device in {_ACCELERATOR_DEVICE_GLOB}; do
  [ -c "${{device}}" ] || continue
  if ! runuser -u {workload_user} -- test -r "${{device}}" -a -w "${{device}}"; then
    echo "Eyvan workload user cannot access accelerator device ${{device}}" >&2
    exit 1
  fi
done
install -d -m 0700 {shlex.quote(state_dir)}""")
    if runtime_setup:
        blocks.append(f"\n# Declarative fleet runtime setup.\n{runtime_setup.rstrip()}")
    if container_payload is not None:
        blocks.append(
            "if ! command -v docker >/dev/null 2>&1 || ! docker version >/dev/null 2>&1; then\n"
            "  echo 'Eyvan OCI runtime requires a running Docker-compatible engine; "
            "install and start it in runtime.init_commands' >&2\n"
            "  exit 1\n"
            "fi"
        )
    blocks.append(f"""cat >/etc/systemd/system/eyvan-native-worker.service <<'EYVAN_NATIVE_WORKER_UNIT'
{unit}
EYVAN_NATIVE_WORKER_UNIT
systemctl daemon-reload
systemctl enable eyvan-native-worker.service
systemctl restart eyvan-native-worker.service
""")
    return "\n".join(blocks)


__all__ = ("build_native_worker_startup_script", "derive_native_worker_token", "render_native_runtime_setup")
