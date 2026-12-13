# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""On-premises capacity driver: fenced incarnation claims on operator-owned hosts over SSH."""

from __future__ import annotations

import hashlib
import shlex
import subprocess
import typing as tp
from dataclasses import dataclass
from datetime import datetime

from eyvan._internal.compat import UTC
from eyvan._internal.identifiers import stable_id
from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers._common import (
    FencedCapacityDriverBase,
    absent_observation,
    is_valid_port,
    status_observation,
)
from eyvan.capacity.drivers.base import (
    CapacityProviderError,
    CapacityProviderFailureCode,
    CellCapabilities,
    CellObservation,
    MutationContext,
    StaleMutationError,
)
from eyvan.capacity.fleet_state import FleetCellRecord, FleetStateStore

_CLEANUP_KEY = "onprem_ssh_cleanup"
MAX_HOSTS = 512
_MARKER_FIELDS = ("cell_id", "management_uid", "provider_generation", "fence")
_SAFE_VALUE = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-:@/+")
_EXIT_OK, _EXIT_CLAIMED_ELSEWHERE, _EXIT_NO_MARKER, _EXIT_HOST_IO, _EXIT_BUSY, _EXIT_LIFECYCLE = 0, 3, 4, 5, 7, 8

MARKER_SCRIPT = r"""
set -u
action=$1
marker=$2
cell=$3
uid=$4
generation=$5
fence=$6
shift 6
directory=$(dirname "$marker")

# mkdir is the host-local arbitration primitive, independent of fleet stores.
# Never expire/steal a lock: an old SSH command or its child may still be alive.
# SIGKILL/host failure leaves the lock fail-closed. An operator may remove it
# only after quiescing all marker commands and lifecycle children on this host.
case "$action" in
  claim|release)
    mkdir -p "$directory" || exit 5
    lock="$marker.lock"
    mkdir "$lock" 2>/dev/null || exit 7
    trap 'rmdir "$lock" 2>/dev/null' 0
    # Do not unlock while a lifecycle child is running on transport disconnect.
    trap '' HUP INT TERM
    ;;
  observe) ;;
  *) exit 6 ;;
esac

field() {
  sed -n "s/^$1=//p" "$2" 2>/dev/null | head -n 1
}

emit() {
  printf 'cell_id=%s\nmanagement_uid=%s\nprovider_generation=%s\nfence=%s\n' "$1" "$2" "$3" "$4"
}

case "$action" in
  observe)
    [ -f "$marker" ] || exit 4
    observed_cell=$(field cell_id "$marker")
    observed_uid=$(field management_uid "$marker")
    observed_generation=$(field provider_generation "$marker")
    observed_fence=$(field fence "$marker")
    emit "$observed_cell" "$observed_uid" "$observed_generation" "$observed_fence"
    ;;
  claim)
    if [ -f "$marker" ]; then
      current_cell=$(field cell_id "$marker")
      current_generation=$(field provider_generation "$marker")
      current_uid=$(field management_uid "$marker")
      current_fence=$(field fence "$marker")
      [ "$current_cell" = "$cell" ] && [ "$current_uid" = "$uid" ] || exit 3
      case "$current_generation" in
        ''|*[!0-9]*) exit 3 ;;
      esac
      [ "$current_generation" -le "$generation" ] || exit 3
      if [ "$current_generation" -eq "$generation" ]; then
        [ "$current_fence" = "$fence" ] || exit 3
      fi
    fi
    temporary="$marker.claim.$$"
    emit "$cell" "$uid" "$generation" "$fence" > "$temporary" || exit 5
    mv "$temporary" "$marker" || exit 5
    if [ "$#" -gt 0 ]; then
      "$@" >&2 || { status=$?; printf 'lifecycle command exited %s\n' "$status" >&2; exit 8; }
    fi
    emit "$cell" "$uid" "$generation" "$fence"
    ;;
  release)
    if [ -f "$marker" ]; then
      current_cell=$(field cell_id "$marker")
      current_uid=$(field management_uid "$marker")
      current_generation=$(field provider_generation "$marker")
      current_fence=$(field fence "$marker")
      # Release is destructive: only the exact observed incarnation may stop.
      [ "$current_cell" = "$cell" ] && [ "$current_uid" = "$uid" ] &&
        [ "$current_generation" = "$generation" ] && [ "$current_fence" = "$fence" ] || exit 3
      if [ "$#" -gt 0 ]; then
        "$@" >&2 || { status=$?; printf 'lifecycle command exited %s\n' "$status" >&2; exit 8; }
      fi
      rm -f "$marker" || exit 5
    fi
    ;;
  *)
    exit 6
    ;;
esac
exit 0
"""


class RemoteTransportError(RuntimeError):
    """Inconclusive SSH transport failure (timeout, connection refused, exit 255)."""


@dataclass(frozen=True, slots=True)
class RemoteResult:
    exit_code: int
    stdout: str
    stderr: str


class RemoteCommandRunner(tp.Protocol):
    def run(self, host: str, argv: tp.Sequence[str], *, stdin: str = "", timeout_s: float) -> RemoteResult: ...


class OpenSshCommandRunner:
    """Run commands through the system ``ssh`` binary in non-interactive BatchMode."""

    def __init__(self, *, connect_timeout_s: float = 10.0, options: tp.Sequence[str] = ()):
        self.connect_timeout_s = connect_timeout_s
        self.options = tuple(options)

    def run(self, host: str, argv: tp.Sequence[str], *, stdin: str = "", timeout_s: float) -> RemoteResult:
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={int(max(self.connect_timeout_s, 1))}",
            *self.options,
            host,
            "--",
            shlex.join(argv),
        ]
        try:
            completed = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired as exc:
            raise RemoteTransportError(f"ssh to {host} timed out after {timeout_s:.0f}s") from exc
        except OSError as exc:
            raise RemoteTransportError(f"ssh to {host} could not start: {exc}") from exc
        if completed.returncode == 255:
            detail = completed.stderr.strip().splitlines()[-1:] or ["no diagnostic"]
            raise RemoteTransportError(f"ssh transport to {host} failed: {detail[0]}")
        return RemoteResult(exit_code=completed.returncode, stdout=completed.stdout, stderr=completed.stderr)


@dataclass(frozen=True, slots=True)
class HostMarker:
    cell_id: str
    management_uid: str
    provider_generation: int
    fence: str


def marker_fingerprint(fencing_token: str) -> str:
    return hashlib.sha256(fencing_token.encode()).hexdigest()[:32]


def _safe_value(name: str, value: str) -> str:
    if not value or any(ch not in _SAFE_VALUE for ch in value):
        raise ValueError(f"on-premises capacity {name} {value!r} contains characters that cannot cross a shell")
    return value


def _parse_marker(payload: str) -> HostMarker | None:
    fields: dict[str, str] = {}
    for line in payload.splitlines():
        key, sep, value = line.partition("=")
        if sep and key in _MARKER_FIELDS:
            fields.setdefault(key, value.strip())
    if set(fields) != set(_MARKER_FIELDS) or not fields["provider_generation"].isdigit():
        return None
    return HostMarker(
        cell_id=fields["cell_id"],
        management_uid=fields["management_uid"],
        provider_generation=int(fields["provider_generation"]),
        fence=fields["fence"],
    )


class OnPremSshCapacityDriver(FencedCapacityDriverBase):
    """Claim, fence, observe, and release operator-owned hosts over SSH."""

    provider_name = "onprem-ssh"
    execution_backend = "eyvan-native"
    accelerator_types = ("cpu", "gpu", "tpu")
    capacity_classes = ("on-demand", "reserved")
    _field_label = "on-premises"

    def __init__(
        self,
        state: FleetStateStore | None = None,
        *,
        runner: RemoteCommandRunner | None = None,
        native_worker_port: int = 8100,
        native_worker_state_dir: str = "/var/lib/eyvan/native-worker",
        command_timeout_s: float = 30.0,
    ):
        super().__init__(state)
        self.runner = runner or OpenSshCommandRunner()
        self.native_worker_port = native_worker_port
        self.native_worker_state_dir = native_worker_state_dir.rstrip("/") or "/var/lib/eyvan/native-worker"
        self.command_timeout_s = command_timeout_s

    def capabilities(self) -> CellCapabilities:
        return CellCapabilities(
            provider=self.provider_name,
            executor=self.execution_backend,
            accelerator_types=self.accelerator_types,
            capacity_classes=self.capacity_classes,
            capacity_backends=(self.provider_name,),
            supports_callables=True,
            supports_checkpoint=True,
            supports_exec=True,
            resource_enforcement="backend",
        )

    def _validate_desired(self, desired: tp.Mapping[str, JsonValue]) -> JsonObject:
        capacity_class = self._validate_contract(
            desired, class_hint=". Operator-owned hosts are never provider-preemptible, so spot is not offered."
        )
        options = self._nested_options(desired)
        raw_hosts = desired.get("hosts", options.get("hosts"))
        if not isinstance(raw_hosts, list) or not raw_hosts:
            raise ValueError("on-premises capacity requires a non-empty 'hosts' list of ssh destinations")
        if len(raw_hosts) > MAX_HOSTS:
            raise ValueError(f"on-premises capacity supports at most {MAX_HOSTS} hosts per cell")
        hosts: list[str] = []
        for entry in raw_hosts:
            if not isinstance(entry, str) or not (host := entry.strip().removeprefix("ssh://")):
                raise ValueError("every on-premises capacity host must be a non-empty string")
            if "/" in host or " " in host:
                raise ValueError(f"on-premises capacity host {entry!r} must be an ssh destination, not a URL path")
            hosts.append(_safe_value("host", host))
        if len(set(hosts)) != len(hosts):
            raise ValueError("on-premises capacity hosts must not contain duplicates")
        if not is_valid_port(port := options.get("worker_port", self.native_worker_port)):
            raise ValueError("on-premises capacity worker_port must be a TCP port number")
        state_dir = options.get("state_dir", self.native_worker_state_dir)
        if not isinstance(state_dir, str) or not state_dir.startswith("/"):
            raise ValueError("on-premises capacity state_dir must be an absolute path")

        def parse_cmd(name: str) -> list[str]:
            if (val := options.get(name)) is None:
                return []
            if not isinstance(val, list) or not val:
                raise ValueError(f"on-premises capacity {name!r} must be a non-empty argv list when set")
            if not all(isinstance(p, str) and p.strip() for p in val):
                raise ValueError(f"every {name!r} argument must be a non-empty string")
            return [str(p) for p in val]

        return {
            "accelerator_type": self._required_string(desired, "accelerator_type"),
            "capacity_class": capacity_class,
            "region": self._required_string(desired, "region"),
            "zone": self._optional_string(desired, "zone"),
            "hosts": hosts,
            "worker_port": port,
            "state_dir": _safe_value("state_dir", state_dir.rstrip("/") or "/"),
            "start_command": parse_cmd("start_command"),
            "stop_command": parse_cmd("stop_command"),
        }

    # ---- remote marker protocol --------------------------------------------

    @staticmethod
    def _configuration(detail: str) -> CapacityProviderError:
        return CapacityProviderError(detail, code=CapacityProviderFailureCode.CONFIGURATION, retryable=False)

    @staticmethod
    def _error(detail: str, *, code: CapacityProviderFailureCode, retryable: bool = False) -> CapacityProviderError:
        return CapacityProviderError(detail, code=code, retryable=retryable)

    def _run_marker(
        self,
        host: str,
        action: str,
        *,
        state_dir: str,
        cell_id: str,
        management_uid: str,
        provider_generation: int,
        fence: str,
        command: tp.Sequence[str] = (),
    ) -> RemoteResult:
        argv = (
            "sh",
            "-s",
            "--",
            action,
            f"{state_dir}/eyvan-cell.marker",
            _safe_value("cell_id", cell_id),
            _safe_value("management_uid", management_uid),
            str(provider_generation),
            _safe_value("fence", fence),
            *command,
        )
        try:
            res = self.runner.run(host, argv, stdin=MARKER_SCRIPT, timeout_s=self.command_timeout_s)
        except RemoteTransportError as exc:
            raise self._error(
                f"on-premises host {host} could not be reached: {exc}",
                code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
                retryable=True,
            ) from exc
        if res.exit_code == _EXIT_BUSY:
            raise self._error(
                f"on-premises host {host} has an active or abandoned marker lock; "
                "retry, or quiesce remote marker/lifecycle processes before operator lock recovery",
                code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
                retryable=True,
            )
        if res.exit_code == _EXIT_LIFECYCLE:
            raise self._error(
                f"on-premises {action} lifecycle command failed on {host}: {res.stderr.strip() or 'no diagnostic'}",
                code=CapacityProviderFailureCode.PROVIDER_ERROR,
            )
        return res

    def _claim(self, host: str, **kwargs: tp.Any) -> HostMarker:
        res = self._run_marker(host, "claim", **kwargs)
        diag = res.stderr.strip() or "no diagnostic"
        if res.exit_code == _EXIT_CLAIMED_ELSEWHERE:
            raise self._configuration(
                f"on-premises host {host} is claimed by another Eyvan cell or a newer incarnation; "
                "release it there or remove it from this pool"
            )
        if res.exit_code == _EXIT_HOST_IO:
            raise self._error(
                f"on-premises host {host} could not write its Eyvan claim under {kwargs['state_dir']}: {diag}",
                code=CapacityProviderFailureCode.PROVIDER_ERROR,
            )
        if res.exit_code != _EXIT_OK:
            raise self._configuration(f"on-premises host {host} refused the Eyvan claim (exit {res.exit_code}): {diag}")
        if (marker := _parse_marker(res.stdout)) is None:
            raise self._error(
                f"on-premises host {host} returned an unreadable claim marker",
                code=CapacityProviderFailureCode.PROVIDER_ERROR,
            )
        return marker

    def _observe_host(self, host: str, **kwargs: tp.Any) -> HostMarker | None:
        res = self._run_marker(host, "observe", **kwargs)
        if res.exit_code == _EXIT_NO_MARKER:
            return None
        if res.exit_code != _EXIT_OK:
            raise self._error(
                f"on-premises host {host} could not report its Eyvan claim (exit {res.exit_code}): "
                f"{res.stderr.strip() or 'no diagnostic'}",
                code=CapacityProviderFailureCode.PROVIDER_ERROR,
            )
        return _parse_marker(res.stdout)

    def _release_host(self, host: str, **kwargs: tp.Any) -> None:
        res = self._run_marker(host, "release", **kwargs)
        if res.exit_code not in (_EXIT_OK, _EXIT_CLAIMED_ELSEWHERE):
            raise self._error(
                f"on-premises host {host} could not release its Eyvan claim (exit {res.exit_code}): "
                f"{res.stderr.strip() or 'no diagnostic'}",
                code=CapacityProviderFailureCode.PROVIDER_ERROR,
            )

    # ---- observation & lifecycle helpers -----------------------------------

    @staticmethod
    def _record_hosts(record: FleetCellRecord) -> tuple[str, ...]:
        val = record.metadata.get("hosts")
        return tuple(e for e in val if isinstance(e, str) and e) if isinstance(val, list) else ()

    @staticmethod
    def _record_string(record: FleetCellRecord, key: str, fallback: str) -> str:
        return val if isinstance(val := record.metadata.get(key), str) and val else fallback

    def _claim_args(
        self,
        record: FleetCellRecord,
        *,
        fence: str,
        state_dir: str | None = None,
        provider_generation: int | None = None,
        default_uid: str | None = None,
    ) -> dict[str, tp.Any]:
        return {
            "state_dir": state_dir or self._record_string(record, "state_dir", self.native_worker_state_dir),
            "cell_id": record.name,
            "management_uid": self._record_string(
                record,
                "management_uid",
                default_uid if default_uid is not None else stable_id("onprem-ssh", record.name),
            ),
            "provider_generation": record.provider_generation if provider_generation is None else provider_generation,
            "fence": fence,
        }

    def _observation(
        self,
        record: FleetCellRecord,
        state: CapacityStatus,
        detail: str = "",
        *,
        publish_endpoints: bool,
        failure_code: CapacityProviderFailureCode | None = None,
    ) -> CellObservation:
        port = p if is_valid_port(p := record.metadata.get("worker_port")) else self.native_worker_port
        endpoints = (
            tuple(f"http://{h.split('@')[-1]}:{port}" for h in self._record_hosts(record)) if publish_endpoints else ()
        )
        return CellObservation(
            cell_id=record.name,
            state=state,
            generation=record.generation,
            execution_endpoint=endpoints[0] if len(endpoints) == 1 else None,
            detail=detail,
            observed_at=datetime.now(UTC),
            metadata={**self._base_metadata(record), "native_worker_endpoints": list(endpoints)},
            runtime_process_count=len(endpoints) if endpoints else None,
            failure_code=failure_code,
        )

    def observe(self, cell_id: str) -> CellObservation:
        if (record := self.state.get(cell_id)) is None:
            return absent_observation(cell_id)
        if record.desired_state != "up":
            return self._observation(record, record.state, "cell is draining", publish_endpoints=False)
        hosts = self._record_hosts(record)
        if not hosts or not isinstance(record.fencing_token, str) or not record.fencing_token:
            return self._observation(
                record,
                CapacityStatus.NEEDS_RECREATE,
                "cell has no durable on-premises claim to verify",
                publish_endpoints=False,
            )
        uid, fence = self._record_string(record, "management_uid", ""), marker_fingerprint(record.fencing_token)
        claim = self._claim_args(record, fence=fence, default_uid="unknown")
        leaked: list[str] = []
        for host in hosts:
            try:
                marker = self._observe_host(host, **claim)
            except CapacityProviderError as exc:
                if exc.code is not CapacityProviderFailureCode.PROVIDER_UNAVAILABLE:
                    raise
                return self._observation(
                    record,
                    CapacityStatus.UNOBSERVED,
                    f"on-premises claim could not be observed: {exc.diagnostic}",
                    publish_endpoints=False,
                    failure_code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
                )
            if marker is None:
                leaked.append(f"{host} holds no readable Eyvan claim")
            elif marker.cell_id != record.name:
                leaked.append(f"{host} is claimed by cell {marker.cell_id!r}")
            elif marker.fence != fence or marker.provider_generation != record.provider_generation:
                leaked.append(f"{host} holds a previous incarnation of this cell")
            elif uid and marker.management_uid != uid:
                leaked.append(f"{host} holds a claim with a foreign management uid")
        if leaked:
            return self._observation(
                record, CapacityStatus.NEEDS_RECREATE, "; ".join(leaked[:8]), publish_endpoints=False
            )
        return self._observation(record, CapacityStatus.HEALTHY, "", publish_endpoints=True)

    def _claim_cleanup(self, record: FleetCellRecord) -> JsonObject:
        raw_stop = record.metadata.get("stop_command", [])
        return {
            "hosts": list(self._record_hosts(record)),
            "state_dir": self._record_string(record, "state_dir", self.native_worker_state_dir),
            "management_uid": self._record_string(record, "management_uid", stable_id("onprem-ssh", record.name)),
            "provider_generation": record.provider_generation,
            "fence": self._record_string(record, "claim_fence", marker_fingerprint(record.fencing_token or "unknown")),
            "stop_command": [p for p in raw_stop if isinstance(p, str)] if isinstance(raw_stop, list) else [],
        }

    def _retain_predecessor_claim(self, record: FleetCellRecord) -> None:
        if not self._record_hosts(record):
            return
        prev = record.metadata.get("predecessor_claims", [])
        if not isinstance(prev, list) or not all(is_json_object(i) for i in prev):
            raise self._configuration(f"cell {record.name!r} has malformed predecessor claims")
        if len(prev) >= 64:
            raise self._configuration("too many unfinished on-premises replacements; release this cell before retrying")
        record.metadata["predecessor_claims"] = [*prev, self._claim_cleanup(record)]

    def _claim_and_observe(
        self,
        record: FleetCellRecord,
        claim: dict[str, tp.Any],
        revalidate: tp.Callable[[str], None],
        *,
        action_verb: str,
        start_command: tp.Sequence[str] = (),
        obs_phase: str,
    ) -> CellObservation:
        hosts = self._record_hosts(record)
        for host in hosts:
            revalidate(f"before {action_verb} {host}")
            self._claim(host, **claim)
            revalidate(f"after {action_verb} {host}")
        if action_verb == "claiming":
            for host in hosts:
                revalidate(f"before starting the worker on {host}")
                if start_command:
                    self._claim(host, **claim, command=start_command)
                revalidate(f"after starting the worker on {host}")
        revalidate(f"before {obs_phase}")
        obs = self.observe(record.name)
        revalidate(f"after {obs_phase}")
        if obs.state is CapacityStatus.HEALTHY:

            def settle(cur: FleetCellRecord) -> None:
                if (
                    cur.generation != record.generation
                    or cur.fencing_token != record.fencing_token
                    or cur.provider_generation != record.provider_generation
                ):
                    raise StaleMutationError(f"cell {record.name!r} changed ownership before settling claims")
                cur.metadata.pop("predecessor_claims", None)

            self.state.mutate_record(record.name, settle, generation=record.generation)
        return obs

    def apply_capacity(
        self, cell_id: str, desired: tp.Mapping[str, JsonValue], context: MutationContext
    ) -> CellObservation:
        validated = self._validate_desired(desired)
        hosts = tuple(str(h) for h in tp.cast(list, validated["hosts"]))
        state_dir = str(validated["state_dir"])
        start_cmd = tuple(str(p) for p in tp.cast(list, validated["start_command"]))
        with self._exclusive_lease(cell_id, "apply"):
            captured_gen: int | None = None

            def mutate(record: FleetCellRecord) -> None:
                nonlocal captured_gen
                accepted = self._accept_mutation(record, context)
                if self._record_hosts(record) and (
                    set(self._record_hosts(record)) != set(hosts)
                    or self._record_string(record, "state_dir", self.native_worker_state_dir) != state_dir
                ):
                    raise self._configuration(
                        "on-premises hosts and state_dir cannot change on a live cell; release it before replacement"
                    )
                if not accepted:
                    captured_gen = record.provider_generation
                    return
                self._retain_predecessor_claim(record)
                record.zone = tp.cast(str | None, validated["zone"])
                record.accelerator_type, record.capacity_class = (
                    str(validated["accelerator_type"]),
                    str(validated["capacity_class"]),
                )
                record.desired_state, record.state = "up", CapacityStatus.REQUESTING
                record.provider_generation += 1
                record.metadata.update(
                    {
                        "capacity_backend": self.provider_name,
                        "region": validated["region"],
                        "hosts": list(hosts),
                        "worker_port": validated["worker_port"],
                        "state_dir": state_dir,
                        "start_command": list(start_cmd),
                        "stop_command": validated["stop_command"],
                        "claim_fence": marker_fingerprint(context.fencing_token),
                        "management_uid": stable_id("onprem-ssh", cell_id),
                    }
                )
                self._stamp(record, context)
                captured_gen = record.provider_generation

            record = self._mutate_or_create_locked(cell_id, mutate, context)
            prov_gen = record.provider_generation if captured_gen is None else captured_gen
            claim = self._claim_args(
                record,
                state_dir=state_dir,
                provider_generation=prov_gen,
                fence=marker_fingerprint(context.fencing_token),
            )
            rev = self._owner_revalidator(
                cell_id, generation=context.generation, fencing_token=context.fencing_token, provider_generation=prov_gen
            )
            return self._claim_and_observe(
                record,
                claim,
                rev,
                action_verb="claiming",
                start_command=start_cmd,
                obs_phase="the final on-premises observation",
            )

    def reconcile(self, cell_id: str, context: MutationContext) -> CellObservation:
        with self._exclusive_lease(cell_id, "reconcile"):
            if self.state.get(cell_id) is None:
                return absent_observation(cell_id)

            def stamp(cur: FleetCellRecord) -> None:
                if not self._accept_mutation(cur, context):
                    return
                if cur.desired_state == "up":
                    prev_fence = self._record_string(
                        cur, "claim_fence", marker_fingerprint(cur.fencing_token or "unknown")
                    )
                    if prev_fence != (next_fence := marker_fingerprint(context.fencing_token)):
                        self._retain_predecessor_claim(cur)
                        cur.provider_generation += 1
                    cur.metadata["claim_fence"] = next_fence
                self._stamp(cur, context)

            if (record := self._mutate_locked(cell_id, stamp, context)) is None:
                return absent_observation(cell_id)
            if record.desired_state != "up":
                return self._observation(record, record.state, "cell is draining", publish_endpoints=False)
            if not isinstance(token := record.fencing_token, str) or not token:
                return self._observation(
                    record,
                    CapacityStatus.NEEDS_RECREATE,
                    "cell has no durable on-premises claim to re-assert",
                    publish_endpoints=False,
                )
            claim = self._claim_args(record, fence=marker_fingerprint(token))
            rev = self._owner_revalidator(
                cell_id,
                generation=record.generation,
                fencing_token=token,
                provider_generation=record.provider_generation,
            )
            return self._claim_and_observe(
                record, claim, rev, action_verb="re-claiming", obs_phase="the on-premises reconcile observation"
            )

    def drain(self, cell_id: str, context: MutationContext) -> CellObservation:
        def prep(record: FleetCellRecord) -> None:
            self._accept_mutation(record, context)
            if record.fencing_token:
                record.metadata.setdefault("claim_fence", marker_fingerprint(record.fencing_token))

        record = self._fenced_drain(cell_id, context, before_drain=prep)
        return (
            status_observation(cell_id, CapacityStatus.DRAINING, context.generation)
            if record is None
            else self._observation(record, CapacityStatus.DRAINING, "draining", publish_endpoints=False)
        )

    def _release_hosts(
        self, cell_id: str, cleanup: tp.Mapping[str, JsonValue], *, revalidate: tp.Callable[[str], None]
    ) -> None:
        preds = cleanup.get("predecessor_claims", [])
        if not isinstance(preds, list) or not all(is_json_object(i) for i in preds):
            raise self._configuration(f"cell {cell_id!r} has malformed predecessor release identities")
        for doc in (cleanup, *[tp.cast(JsonObject, p) for p in preds]):
            state_dir, uid, fence, prov_gen = (
                doc.get("state_dir"),
                doc.get("management_uid"),
                doc.get("fence"),
                doc.get("provider_generation"),
            )
            if (
                not isinstance(state_dir, str)
                or not isinstance(uid, str)
                or not isinstance(fence, str)
                or isinstance(prov_gen, bool)
                or not isinstance(prov_gen, int)
            ):
                raise self._configuration(f"cell {cell_id!r} has an incomplete on-premises release identity")
            claim = {
                "state_dir": state_dir,
                "cell_id": cell_id,
                "management_uid": uid,
                "provider_generation": prov_gen,
                "fence": fence,
            }
            stop_cmd = tuple(p for p in tp.cast(list, doc.get("stop_command", [])) if isinstance(p, str))
            for host in (h for h in tp.cast(list, doc.get("hosts", [])) if isinstance(h, str)):
                revalidate(f"before stopping and releasing {host}")
                self._release_host(host, **claim, command=stop_cmd)
                revalidate(f"after releasing {host}")

    def release(self, cell_id: str, context: MutationContext) -> CellObservation:
        with self._exclusive_lease(cell_id, "release"):
            if self.state.get(cell_id) is None:
                cleanup = self._validate_tombstone_replay(
                    cell_id,
                    context,
                    self.state.cell_tombstone(cell_id),
                    cleanup_key=_CLEANUP_KEY,
                    on_malformed=lambda field: self._configuration(
                        f"cell {cell_id!r} has a malformed release tombstone generation"
                        if field == "generation"
                        else f"cell {cell_id!r} has a malformed on-premises release identity"
                    ),
                )
                if cleanup is not None:

                    def revalidate_replay(phase: str) -> None:
                        self.state.require_lease()
                        if self.state.get(cell_id) is not None:
                            raise StaleMutationError(f"cell {cell_id!r} was recreated {phase}")

                    self._release_hosts(cell_id, cleanup, revalidate=revalidate_replay)
                self.state.require_lease()
                return status_observation(cell_id, CapacityStatus.RELEASED, context.generation)
            owner: dict[str, tp.Any] = {}

            def validate_owner(cur: FleetCellRecord) -> None:
                self._accept_mutation(cur, context)
                if not isinstance(cur.fencing_token, str) or not cur.fencing_token:
                    raise StaleMutationError(f"cell {cell_id!r} has no durable on-premises ownership fence")
                doc = self._claim_cleanup(cur)
                doc["predecessor_claims"] = cur.metadata.get("predecessor_claims", [])
                owner.update(
                    generation=cur.generation,
                    fencing_token=cur.fencing_token,
                    provider_generation=cur.provider_generation,
                    cleanup=doc,
                )

            if self._mutate_locked(cell_id, validate_owner, context) is None:
                raise StaleMutationError(f"cell {cell_id!r} disappeared before the on-premises release preflight")
            cleanup = tp.cast(JsonObject, owner["cleanup"])
            rev = self._owner_revalidator(
                cell_id,
                generation=int(owner["generation"]),
                fencing_token=str(owner["fencing_token"]),
                provider_generation=int(owner["provider_generation"]),
            )
            self._release_hosts(cell_id, cleanup, revalidate=rev)
            rev("before the durable on-premises tombstone")
            return self._tombstone_locked(
                cell_id,
                context,
                release_label="on-premises release",
                metadata={_CLEANUP_KEY: cleanup},
                always_stamp=True,
            )


__all__ = (
    "MARKER_SCRIPT",
    "MAX_HOSTS",
    "HostMarker",
    "OnPremSshCapacityDriver",
    "OpenSshCommandRunner",
    "RemoteCommandRunner",
    "RemoteResult",
    "RemoteTransportError",
    "marker_fingerprint",
)
