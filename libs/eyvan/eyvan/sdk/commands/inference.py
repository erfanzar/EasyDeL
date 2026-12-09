# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Managed inference deployment CLI commands (``eyvan inference ...``)."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass, field
from pathlib import Path

import click
import yaml

from eyvan.sdk.commands.common import JsonRenderer
from eyvan.sdk.commands.state import CliSession


def _split_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _parse_key_value_pairs(pairs: tuple[str, ...], *, label: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw in pairs:
        if "=" not in raw:
            raise click.BadParameter(f"{label} entry {raw!r} must have the form KEY=VALUE")
        key, value = raw.split("=", 1)
        clean_key = key.strip()
        if not clean_key:
            raise click.BadParameter(f"{label} entry {raw!r} has an empty key")
        parsed[clean_key] = value
    return parsed


def _load_env_file(path: Path) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            raise click.BadParameter(f"--env-file {path} line {lineno} must have the form KEY=VALUE")
        key, value = line.split("=", 1)
        clean_key = key.strip()
        if not clean_key:
            raise click.BadParameter(f"--env-file {path} line {lineno} has an empty key")
        clean_val = value.strip()
        if len(clean_val) >= 2 and clean_val[0] == clean_val[-1] and clean_val[0] in {"'", '"'}:
            clean_val = clean_val[1:-1]
        parsed[clean_key] = clean_val
    return parsed


def _load_elarge_config(path: Path) -> dict[str, tp.Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or not loaded:
        raise click.BadParameter(f"--elarge-config {path} must parse to a non-empty YAML/JSON mapping")
    return loaded


@dataclass(frozen=True, slots=True)
class InferenceCommandService:
    """Typed client wrapper backing ``eyvan inference`` Click commands."""

    session: CliSession
    renderer: JsonRenderer = field(default_factory=JsonRenderer)

    def _scope(self, org_id: str | None, project_id: str | None) -> tuple[str, str]:
        scope = self.session.workload_scope(org_id=org_id, project_id=project_id)
        return scope.org_id, scope.project_id

    def deploy(self, payload: dict[str, tp.Any]) -> None:
        self.renderer.emit(self.session.client.request("POST", "/api/v1/inference/deployments", json=payload))

    def list_deployments(
        self,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        state: str | None = None,
    ) -> None:
        params: dict[str, tp.Any] = {}
        if org_id:
            params["org_id"] = org_id
        if project_id:
            params["project_id"] = project_id
        if state:
            params["state"] = state
        self.renderer.emit(self.session.client.request("GET", "/api/v1/inference/deployments", params=params))

    def get(self, deployment_id: str, *, decisions_limit: int = 50) -> None:
        self.renderer.emit(
            self.session.client.request(
                "GET",
                f"/api/v1/inference/deployments/{deployment_id}",
                params={"decisions_limit": decisions_limit},
            )
        )

    def scale(
        self,
        deployment_id: str,
        *,
        desired_replicas: int,
        min_replicas: int | None = None,
        max_replicas: int | None = None,
    ) -> None:
        body: dict[str, tp.Any] = {"desired_replicas": desired_replicas}
        if min_replicas is not None:
            body["min_replicas"] = min_replicas
        if max_replicas is not None:
            body["max_replicas"] = max_replicas
        self.renderer.emit(
            self.session.client.request("POST", f"/api/v1/inference/deployments/{deployment_id}/scale", json=body)
        )

    def pause(self, deployment_id: str) -> None:
        self.renderer.emit(self.session.client.request("POST", f"/api/v1/inference/deployments/{deployment_id}/pause"))

    def resume(self, deployment_id: str) -> None:
        self.renderer.emit(self.session.client.request("POST", f"/api/v1/inference/deployments/{deployment_id}/resume"))

    def delete(self, deployment_id: str) -> None:
        self.session.client.request("DELETE", f"/api/v1/inference/deployments/{deployment_id}")
        self.renderer.emit({"deleted": True, "deployment_id": deployment_id})

    def reveal_key(self, deployment_id: str) -> None:
        self.renderer.emit(
            self.session.client.request("POST", f"/api/v1/inference/deployments/{deployment_id}/api-key/reveal")
        )

    def rotate_key(self, deployment_id: str, *, api_key: str | None = None) -> None:
        body: dict[str, tp.Any] = {}
        if api_key is not None:
            body["api_key"] = api_key
        self.renderer.emit(
            self.session.client.request(
                "POST",
                f"/api/v1/inference/deployments/{deployment_id}/api-key/rotate",
                json=body,
            )
        )

    def drain_replica(self, deployment_id: str, replica_id: str, *, reason: str) -> None:
        self.renderer.emit(
            self.session.client.request(
                "POST",
                f"/api/v1/inference/deployments/{deployment_id}/replicas/{replica_id}/drain",
                json={"reason": reason},
            )
        )

    def decisions(self, deployment_id: str, *, limit: int = 50) -> None:
        self.renderer.emit(
            self.session.client.request(
                "GET",
                f"/api/v1/inference/deployments/{deployment_id}/decisions",
                params={"limit": limit},
            )
        )


@click.group("inference")
def inference() -> None:
    """Deploy and operate Spot-resilient, load-balanced multi-replica inference fleets."""


@inference.command("deploy")
@click.option("--slug", required=True, help="URL-safe deployment slug (also served at /inference/<slug>/v1).")
@click.option("--name", default=None, help="Human-readable display name (defaults to --slug).")
@click.option("--description", default="", help="Optional deployment description.")
@click.option(
    "--model",
    default=None,
    help="Model ID or path (optional when --elarge-config or --workflow-id supplies config.model.name_or_path).",
)
@click.option(
    "--elarge-config",
    "elarge_config_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to an EasyDeL eLarge YAML/JSON config (runs via `python -m easydel.scripts.elarge`).",
)
@click.option(
    "--workflow-id",
    default=None,
    help="Link a saved Eyvan EasyDeL serve workflow (inherits its eLarge config, runtime setup, and env).",
)
@click.option(
    "--workflow-version", type=click.IntRange(1, 100_000), default=None, help="Pinned revision for --workflow-id."
)
@click.option("--served-model-name", default=None, help="Public model ID advertised on /inference/v1/models.")
@click.option("--aliases", default=None, help="Comma-separated additional model aliases routed to this deployment.")
@click.option(
    "--engine",
    type=click.Choice(["esurge", "vllm", "sglang", "custom"]),
    default="esurge",
    show_default=True,
    help="Inference engine launched on each replica.",
)
@click.option("--shape", required=True, help="Accelerator shape per replica (e.g. v6e-8, v5p-8, a100-80gb).")
@click.option("--fleet", default=None, help="Optional fleet name filter for pool selection.")
@click.option("--zones", default=None, help="Comma-separated candidate zones in priority order for Spot racing.")
@click.option("--spot/--on-demand", default=True, show_default=True, help="Capacity class (Spot default).")
@click.option(
    "--spot-strict/--allow-ondemand-fallback",
    default=True,
    show_default=True,
    help="Refuse fallback to on-demand when Spot is unavailable.",
)
@click.option("--replicas", type=click.IntRange(0, 256), default=1, show_default=True, help="Target replica count.")
@click.option(
    "--min-replicas",
    type=click.IntRange(0, 256),
    default=None,
    help="Minimum replicas (0 enables scale-to-zero).",
)
@click.option("--max-replicas", type=click.IntRange(1, 256), default=8, show_default=True, help="Maximum replicas.")
@click.option(
    "--hot-standby",
    type=click.IntRange(0, 16),
    default=0,
    show_default=True,
    help="Warm spare replicas for instant Spot failover.",
)
@click.option("--autoscale/--no-autoscale", default=True, show_default=True, help="Enable load/KV autoscaling.")
@click.option("--port", type=click.IntRange(1024, 65535), default=8001, show_default=True, help="Replica HTTP port.")
@click.option("--max-model-len", type=int, default=None, help="Maximum sequence context length.")
@click.option("--max-num-seqs", type=int, default=None, help="Maximum concurrent sequences per replica.")
@click.option(
    "--hbm-utilization",
    type=float,
    default=None,
    help="Accelerator memory utilization target (0.1-0.98).",
)
@click.option(
    "--compilation-cache-uri",
    default=None,
    help="Shared GCS/local JAX compilation cache URI (sets JAX_COMPILATION_CACHE_DIR unless overridden via --env).",
)
@click.option(
    "-e",
    "--env",
    "env_pairs",
    multiple=True,
    help=(
        "Repeatable OS environment flag KEY=VALUE passed to every replica "
        "(e.g. -e JAX_COMPILATION_CACHE_DIR=gs://bucket/cc -e EJKERNEL_COMPILE_CACHE_DIR=/mnt/cc -e XLA_FLAGS=...)."
    ),
)
@click.option(
    "--env-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Dotenv file of OS environment KEY=VALUE flags (overridden by explicit -e/--env entries).",
)
@click.option(
    "--secret",
    "secret_pairs",
    multiple=True,
    help="Repeatable secret mount NAME=REFERENCE (e.g. --secret HF_TOKEN=gcp-secret://projects/...).",
)
@click.option("--extra-arg", "extra_args", multiple=True, help="Repeatable extra CLI argument appended to the engine.")
@click.option(
    "--dep",
    "dependencies",
    multiple=True,
    help="Repeatable extra pip package installed on each replica (e.g. --dep tiktoken).",
)
@click.option(
    "--easydel-ref",
    default=None,
    help="EasyDeL Git branch/tag/commit to install on each eSurge replica via easydel_setup.sh.",
)
@click.option(
    "--easydel-commit",
    default=None,
    help="Pinned 40-char EasyDeL commit SHA matching --easydel-ref for deterministic setup.",
)
@click.option("--reasoning-parser", default=None, help="Optional reasoning parser name (e.g. qwen3).")
@click.option("--tool-parser", default=None, help="Optional tool-call parser name (e.g. qwen3_coder).")
@click.option("--command-override", default=None, help="Custom server launch command (required for --engine custom).")
@click.option("--api-key", default=None, help="Optional explicit shared API key (auto-generated if omitted).")
@click.option("--org", "org_id", default=None, help="Organization ID (defaults to active Eyvan context).")
@click.option("--project", "project_id", default=None, help="Project ID (defaults to active Eyvan context).")
@click.pass_obj
def inference_deploy(
    session: CliSession,
    slug: str,
    name: str | None,
    description: str,
    model: str | None,
    elarge_config_path: Path | None,
    workflow_id: str | None,
    workflow_version: int | None,
    served_model_name: str | None,
    aliases: str | None,
    engine: str,
    shape: str,
    fleet: str | None,
    zones: str | None,
    spot: bool,
    spot_strict: bool,
    replicas: int,
    min_replicas: int | None,
    max_replicas: int,
    hot_standby: int,
    autoscale: bool,
    port: int,
    max_model_len: int | None,
    max_num_seqs: int | None,
    hbm_utilization: float | None,
    compilation_cache_uri: str | None,
    env_pairs: tuple[str, ...],
    env_file: Path | None,
    secret_pairs: tuple[str, ...],
    extra_args: tuple[str, ...],
    dependencies: tuple[str, ...],
    easydel_ref: str | None,
    easydel_commit: str | None,
    reasoning_parser: str | None,
    tool_parser: str | None,
    command_override: str | None,
    api_key: str | None,
    org_id: str | None,
    project_id: str | None,
) -> None:
    """Create a managed Spot-resilient multi-replica inference deployment."""

    if not model and elarge_config_path is None and not workflow_id:
        raise click.UsageError("Provide --model, --elarge-config, or --workflow-id.")

    environment: dict[str, str] = {}
    if env_file is not None:
        environment.update(_load_env_file(env_file))
    environment.update(_parse_key_value_pairs(env_pairs, label="--env"))
    secret_mounts = _parse_key_value_pairs(secret_pairs, label="--secret")

    svc = InferenceCommandService(session)
    resolved_org, resolved_project = svc._scope(org_id, project_id)
    eff_min = min(replicas, 1) if min_replicas is None else min_replicas
    eff_max = max(max_replicas, replicas, 1)
    engine_spec: dict[str, tp.Any] = {
        "engine": engine,
        "port": port,
        "model_aliases": _split_csv(aliases),
    }
    if model:
        engine_spec["model"] = model
    if elarge_config_path is not None:
        engine_spec["elarge_config"] = _load_elarge_config(elarge_config_path)
    if workflow_id:
        engine_spec["workflow_id"] = workflow_id
    if workflow_version is not None:
        engine_spec["workflow_version"] = workflow_version
    if served_model_name:
        engine_spec["served_model_name"] = served_model_name
    if max_model_len is not None:
        engine_spec["max_model_len"] = max_model_len
    if max_num_seqs is not None:
        engine_spec["max_num_seqs"] = max_num_seqs
    if hbm_utilization is not None:
        engine_spec["hbm_utilization"] = hbm_utilization
    if compilation_cache_uri:
        engine_spec["compilation_cache_uri"] = compilation_cache_uri
    if environment:
        engine_spec["environment"] = environment
    if secret_mounts:
        engine_spec["secret_mounts"] = secret_mounts
    if extra_args:
        engine_spec["extra_args"] = list(extra_args)
    if dependencies:
        engine_spec["dependencies"] = list(dependencies)
    if easydel_ref or easydel_commit:
        engine_spec["easydel_runtime"] = {
            "install_mode": "easydel_setup",
            "ref": easydel_ref or easydel_commit,
            **({"resolved_commit": easydel_commit} if easydel_commit else {}),
            **({"extra_dependencies": list(dependencies)} if dependencies else {}),
            "accelerator": "tpu",
        }
    if reasoning_parser:
        engine_spec["reasoning_parser"] = reasoning_parser
    if tool_parser:
        engine_spec["tool_parser"] = tool_parser
    if command_override:
        engine_spec["command_override"] = command_override

    payload: dict[str, tp.Any] = {
        "org_id": resolved_org,
        "project_id": resolved_project,
        "slug": slug,
        "name": name or slug,
        "description": description,
        "engine_spec": engine_spec,
        "capacity_policy": {
            "fleet": fleet,
            "shape": shape,
            "zones": _split_csv(zones),
            "capacity_class": "spot" if spot else "on_demand",
            "spot_strict": spot_strict,
        },
        "drain_policy": {
            "hot_standby_replicas": hot_standby,
        },
        "autoscale_policy": {
            "enabled": autoscale,
            "min_replicas": eff_min,
            "target_replicas": replicas,
            "max_replicas": eff_max,
        },
    }
    if api_key is not None:
        payload["api_key"] = api_key
    svc.deploy(payload)


@inference.command("list")
@click.option("--org", "org_id", default=None, help="Filter by organization ID.")
@click.option("--project", "project_id", default=None, help="Filter by project ID.")
@click.option("--state", default=None, help="Filter by deployment state (active, paused, scaled_to_zero).")
@click.pass_obj
def inference_list(session: CliSession, org_id: str | None, project_id: str | None, state: str | None) -> None:
    """List managed inference deployments with live fleet summaries."""

    InferenceCommandService(session).list_deployments(org_id=org_id, project_id=project_id, state=state)


@inference.command("get")
@click.argument("deployment_id")
@click.option("--decisions-limit", type=click.IntRange(1, 200), default=50, show_default=True)
@click.pass_obj
def inference_get(session: CliSession, deployment_id: str, decisions_limit: int) -> None:
    """Show full detail, per-replica telemetry, and recent decisions for one deployment."""

    InferenceCommandService(session).get(deployment_id, decisions_limit=decisions_limit)


@inference.command("scale")
@click.argument("deployment_id")
@click.option("--replicas", "desired_replicas", required=True, type=click.IntRange(0, 256))
@click.option("--min-replicas", type=click.IntRange(0, 256), default=None)
@click.option("--max-replicas", type=click.IntRange(1, 256), default=None)
@click.pass_obj
def inference_scale(
    session: CliSession,
    deployment_id: str,
    desired_replicas: int,
    min_replicas: int | None,
    max_replicas: int | None,
) -> None:
    """Scale a deployment's desired replica count and optional autoscale bounds."""

    InferenceCommandService(session).scale(
        deployment_id,
        desired_replicas=desired_replicas,
        min_replicas=min_replicas,
        max_replicas=max_replicas,
    )


@inference.command("pause")
@click.argument("deployment_id")
@click.pass_obj
def inference_pause(session: CliSession, deployment_id: str) -> None:
    """Pause a managed inference deployment and drain its replicas."""

    InferenceCommandService(session).pause(deployment_id)


@inference.command("resume")
@click.argument("deployment_id")
@click.pass_obj
def inference_resume(session: CliSession, deployment_id: str) -> None:
    """Resume a paused managed inference deployment."""

    InferenceCommandService(session).resume(deployment_id)


@inference.command("delete")
@click.argument("deployment_id")
@click.pass_obj
def inference_delete(session: CliSession, deployment_id: str) -> None:
    """Delete a managed inference deployment and cancel all its replicas."""

    InferenceCommandService(session).delete(deployment_id)


@inference.command("reveal-key")
@click.argument("deployment_id")
@click.pass_obj
def inference_reveal_key(session: CliSession, deployment_id: str) -> None:
    """Reveal the shared API key for one deployment (audited)."""

    InferenceCommandService(session).reveal_key(deployment_id)


@inference.command("rotate-key")
@click.argument("deployment_id")
@click.option("--api-key", default=None, help="Optional replacement API key (auto-generated if omitted).")
@click.pass_obj
def inference_rotate_key(session: CliSession, deployment_id: str, api_key: str | None) -> None:
    """Rotate the shared API key for one deployment."""

    InferenceCommandService(session).rotate_key(deployment_id, api_key=api_key)


@inference.command("drain-replica")
@click.argument("deployment_id")
@click.argument("replica_id")
@click.option("--reason", default="operator requested graceful drain", show_default=True)
@click.pass_obj
def inference_drain_replica(session: CliSession, deployment_id: str, replica_id: str, reason: str) -> None:
    """Gracefully drain and proactively replace one replica."""

    InferenceCommandService(session).drain_replica(deployment_id, replica_id, reason=reason)


@inference.command("decisions")
@click.argument("deployment_id")
@click.option("--limit", type=click.IntRange(1, 200), default=50, show_default=True)
@click.pass_obj
def inference_decisions(session: CliSession, deployment_id: str, limit: int) -> None:
    """List autoscaling and preemption replacement audit decisions for a deployment."""

    InferenceCommandService(session).decisions(deployment_id, limit=limit)


def register_inference_commands(group: click.Group) -> None:
    """Attach managed inference commands to the root Eyvan CLI group."""

    group.add_command(inference)


__all__ = (
    "InferenceCommandService",
    "inference",
    "register_inference_commands",
)
