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

from eyvan.sdk.commands import common

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession

inference = click.Group(
    "inference", help="Deploy and operate Spot-resilient, load-balanced multi-replica inference fleets."
)


def _split_csv(value: str | None) -> list[str]:
    return [p.strip() for p in value.split(",") if p.strip()] if value else []


def _split_kv(raw: str, ctx: str) -> tuple[str, str]:
    if "=" not in raw:
        raise click.BadParameter(f"{ctx} must have the form KEY=VALUE")
    key, value = raw.split("=", 1)
    if not (clean := key.strip()):
        raise click.BadParameter(f"{ctx} has an empty key")
    return clean, value


def _load_env_file(path: Path) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not (line := raw.strip()) or line.startswith("#"):
            continue
        body = line[7:].strip() if line.startswith("export ") else line
        key, val = _split_kv(body, f"--env-file {path} line {lineno}")
        v = val.strip()
        parsed[key] = v[1:-1] if len(v) >= 2 and v[0] == v[-1] and v[0] in {"'", '"'} else v
    return parsed


def _load_elarge_config(path: Path) -> dict[str, tp.Any]:
    import yaml

    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or not loaded:
        raise click.BadParameter(f"--elarge-config {path} must parse to a non-empty YAML/JSON mapping")
    return loaded


@dataclass(frozen=True, slots=True)
class InferenceCommandService:
    """Typed client wrapper backing ``eyvan inference`` Click commands."""

    session: CliSession
    renderer: common.JsonRenderer = field(default_factory=common.JsonRenderer)

    def _scope(self, org_id: str | None, project_id: str | None) -> tuple[str, str]:
        sc = self.session.workload_scope(org_id=org_id, project_id=project_id)
        return sc.org_id, sc.project_id

    def _req(self, method: str, path: str, **kw: tp.Any) -> None:
        resp = self.session.client.request(method, path, **common.compact_params(**kw))
        common.emit_result(self.renderer, resp, "", as_json=True)

    def deploy(self, payload: dict[str, tp.Any]) -> None:
        self._req("POST", "/api/v1/inference/deployments", json=payload)

    def list_deployments(self, **kw: tp.Any) -> None:
        self._req("GET", "/api/v1/inference/deployments", params={k: v for k, v in kw.items() if v})

    def get(self, deployment_id: str, *, decisions_limit: int = 50) -> None:
        self._req("GET", f"/api/v1/inference/deployments/{deployment_id}", params={"decisions_limit": decisions_limit})

    def scale(self, deployment_id: str, **kw: tp.Any) -> None:
        self._req("POST", f"/api/v1/inference/deployments/{deployment_id}/scale", json=common.compact_params(**kw))

    def pause(self, deployment_id: str) -> None:
        self._req("POST", f"/api/v1/inference/deployments/{deployment_id}/pause")

    def resume(self, deployment_id: str) -> None:
        self._req("POST", f"/api/v1/inference/deployments/{deployment_id}/resume")

    def delete(self, deployment_id: str) -> None:
        self.session.client.request("DELETE", f"/api/v1/inference/deployments/{deployment_id}")
        common.emit_result(self.renderer, {"deleted": True, "deployment_id": deployment_id}, "", as_json=True)

    def reveal_key(self, deployment_id: str) -> None:
        self._req("POST", f"/api/v1/inference/deployments/{deployment_id}/api-key/reveal")

    def rotate_key(self, deployment_id: str, *, api_key: str | None = None) -> None:
        body = common.compact_params(api_key=api_key)
        self._req("POST", f"/api/v1/inference/deployments/{deployment_id}/api-key/rotate", json=body)

    def drain_replica(self, deployment_id: str, replica_id: str, *, reason: str) -> None:
        body = {"reason": reason}
        self._req("POST", f"/api/v1/inference/deployments/{deployment_id}/replicas/{replica_id}/drain", json=body)

    def decisions(self, deployment_id: str, *, limit: int = 50) -> None:
        self._req("GET", f"/api/v1/inference/deployments/{deployment_id}/decisions", params={"limit": limit})


_FILE = click.Path(exists=True, dir_okay=False, path_type=Path)
_SFX: dict[str, dict[str, tp.Any]] = {"!": {"required": True}, "*": {"multiple": True}, "@": {"type": _FILE}}
_SFX["?"] = {"default": True, "show_default": True}


def _make_opt(spec: tp.Any) -> tp.Callable[..., tp.Any]:
    if callable(spec):
        return spec
    decls, help_text, *rest = spec
    kw: dict[str, tp.Any] = dict(_SFX[decls[-1]]) if decls[-1] in _SFX else {}
    decls = decls[:-1] if decls[-1] in _SFX else decls
    if rest and isinstance(extra := rest[0], tuple):
        kw["type"] = click.IntRange(extra[0], extra[1])
        kw.update({"default": extra[2], "show_default": True} if len(extra) == 3 else {})
    elif rest:
        kw.update(extra if isinstance(extra, dict) else {"type" if isinstance(extra, type) else "default": extra})
    return click.option(*decls.split(), **({**kw, "help": help_text} if help_text is not None else kw))


def _attach(func: tp.Callable[..., tp.Any], decs: tp.Sequence[tp.Callable[..., tp.Any]]) -> tp.Any:
    wrapped: tp.Any = click.pass_obj(func)
    for dec in reversed(decs):
        wrapped = dec(wrapped)
    return wrapped


_ENG = {"type": click.Choice(["esurge", "vllm", "sglang", "custom"]), "default": "esurge", "show_default": True}
_DEPLOY_SPECS: tuple[tp.Any, ...] = (
    ("--slug!", "URL-safe deployment slug (also served at /inference/<slug>/v1)."),
    ("--name", "Human-readable display name (defaults to --slug)."),
    ("--description", "Optional deployment description.", ""),
    ("--model", "Model ID or path (optional with --elarge-config or --workflow-id)."),
    ("--elarge-config elarge_config_path@", "EasyDeL eLarge YAML/JSON config path."),
    ("--workflow-id", "Saved Eyvan EasyDeL serve workflow ID."),
    ("--workflow-version", "Pinned revision for --workflow-id.", (1, 100_000)),
    ("--served-model-name", "Public model ID advertised on /inference/v1/models."),
    ("--aliases", "Comma-separated additional model aliases."),
    ("--engine", "Inference engine launched on each replica.", _ENG),
    ("--shape!", "Accelerator shape per replica (e.g. v6e-8, v5p-8, a100-80gb)."),
    ("--fleet", "Optional fleet name filter for pool selection."),
    ("--zones", "Comma-separated candidate zones for Spot racing."),
    ("--spot/--on-demand?", "Capacity class (Spot default)."),
    ("--spot-strict/--allow-ondemand-fallback?", "Refuse on-demand fallback when Spot is unavailable."),
    ("--replicas", "Target replica count.", (0, 256, 1)),
    ("--min-replicas", "Minimum replicas (0 enables scale-to-zero).", (0, 256)),
    ("--max-replicas", "Maximum replicas.", (1, 256, 8)),
    ("--hot-standby", "Warm spare replicas for instant Spot failover.", (0, 16, 0)),
    ("--autoscale/--no-autoscale?", "Enable load/KV autoscaling."),
    ("--port", "Replica HTTP port.", (1024, 65535, 8001)),
    ("--max-model-len", "Maximum sequence context length.", int),
    ("--max-num-seqs", "Maximum concurrent sequences per replica.", int),
    ("--hbm-utilization", "Accelerator memory utilization target (0.1-0.98).", float),
    ("--compilation-cache-uri", "Shared GCS/local JAX compilation cache URI."),
    ("-e --env env_pairs*", "Repeatable OS environment KEY=VALUE passed to every replica."),
    ("--env-file@", "Dotenv file of KEY=VALUE flags (overridden by -e/--env)."),
    ("--secret secret_pairs*", "Repeatable secret mount NAME=REFERENCE."),
    ("--extra-arg extra_args*", "Repeatable extra CLI argument appended to the engine."),
    ("--dep dependencies*", "Repeatable extra pip package installed on each replica."),
    ("--easydel-ref", "EasyDeL Git branch/tag/commit installed via easydel_setup.sh."),
    ("--easydel-commit", "Pinned 40-char EasyDeL commit SHA matching --easydel-ref."),
    ("--reasoning-parser", "Optional reasoning parser name (e.g. qwen3)."),
    ("--tool-parser", "Optional tool-call parser name (e.g. qwen3_coder)."),
    ("--command-override", "Custom server launch command (required for --engine custom)."),
    ("--api-key", "Optional explicit shared API key (auto-generated if omitted)."),
    common.scope_options(
        org_help="Organization ID (defaults to active context).", project_help="Project ID (defaults to active context)."
    ),
)
_OPT_K = "workflow_version max_model_len max_num_seqs hbm_utilization".split()
_STR_K = (
    "model workflow_id served_model_name compilation_cache_uri reasoning_parser tool_parser command_override".split()
)


def _inference_deploy(session: CliSession, **kw: tp.Any) -> None:
    """Create a managed Spot-resilient multi-replica inference deployment."""
    elarge_path = kw["elarge_config_path"]
    if not kw["model"] and elarge_path is None and not kw["workflow_id"]:
        raise click.UsageError("Provide --model, --elarge-config, or --workflow-id.")
    env = _load_env_file(kw["env_file"]) if kw["env_file"] is not None else {}
    env.update(_split_kv(raw, f"--env entry {raw!r}") for raw in kw["env_pairs"])
    secrets = dict(_split_kv(raw, f"--secret entry {raw!r}") for raw in kw["secret_pairs"])
    svc = InferenceCommandService(session)
    oid, pid = svc._scope(kw["org_id"], kw["project_id"])
    reps = kw["replicas"]
    min_r = kw["min_replicas"]
    max_r = kw["max_replicas"]
    deps = list(kw["dependencies"])
    spec: dict[str, tp.Any] = {"engine": kw["engine"], "port": kw["port"], "model_aliases": _split_csv(kw["aliases"])}
    spec.update(common.compact_params(**{k: kw[k] for k in _OPT_K}), **{k: kw[k] for k in _STR_K if kw[k]})
    if elarge_path is not None:
        spec["elarge_config"] = _load_elarge_config(elarge_path)
    extras = {"environment": env, "secret_mounts": secrets, "extra_args": list(kw["extra_args"]), "dependencies": deps}
    spec.update({k: v for k, v in extras.items() if v})
    if kw["easydel_ref"] or kw["easydel_commit"]:
        c = kw["easydel_commit"]
        rt = {"install_mode": "easydel_setup", "ref": kw["easydel_ref"] or c, "accelerator": "tpu"}
        rt.update(common.compact_params(resolved_commit=c or None, extra_dependencies=deps or None))
        spec["easydel_runtime"] = rt
    cap = {"fleet": kw["fleet"], "shape": kw["shape"], "zones": _split_csv(kw["zones"])}
    cap.update(capacity_class="spot" if kw["spot"] else "on_demand", spot_strict=kw["spot_strict"])
    auto = {"enabled": kw["autoscale"], "min_replicas": min(reps, 1) if min_r is None else min_r}
    auto.update(target_replicas=reps, max_replicas=max(max_r, reps, 1))
    body: dict[str, tp.Any] = {"org_id": oid, "project_id": pid, "slug": kw["slug"], "name": kw["name"] or kw["slug"]}
    body.update(description=kw["description"], engine_spec=spec, capacity_policy=cap, autoscale_policy=auto)
    body.update(drain_policy={"hot_standby_replicas": kw["hot_standby"]}, **common.compact_params(api_key=kw["api_key"]))
    svc.deploy(body)


inference_deploy = inference.command("deploy")(_attach(_inference_deploy, [_make_opt(s) for s in _DEPLOY_SPECS]))


def _add(
    name: str, help_text: str, *opts: tp.Any, method: str | None = None, args: tuple[str, ...] = ("deployment_id",)
) -> None:
    target = method or name.replace("-", "_")

    def cb(session: CliSession, **kw: tp.Any) -> None:
        getattr(InferenceCommandService(session), target)(**kw)

    decs = [*(click.argument(a) for a in args), *(_make_opt(o) for o in opts)]
    inference.command(name, help=help_text)(_attach(cb, decs))


_LS = (
    common.scope_options(org_help="Filter by organization ID.", project_help="Filter by project ID."),
    ("--state", "Filter by state."),
)
_SC = (
    ("--replicas desired_replicas!", None, (0, 256)),
    ("--min-replicas", None, (0, 256)),
    ("--max-replicas", None, (1, 256)),
)
_add("list", "List managed inference deployments.", *_LS, method="list_deployments", args=())
_add("get", "Show full detail and decisions for one deployment.", ("--decisions-limit", None, (1, 200, 50)))
_add("scale", "Scale a deployment's desired replica count and autoscale bounds.", *_SC)
_add("pause", "Pause a managed inference deployment and drain its replicas.")
_add("resume", "Resume a paused managed inference deployment.")
_add("delete", "Delete a managed inference deployment and cancel all its replicas.")
_add("reveal-key", "Reveal the shared API key for one deployment (audited).")
_add("rotate-key", "Rotate the shared API key for one deployment.", ("--api-key", "Optional replacement API key."))
_R_OPT = ("--reason", None, {"default": "operator requested graceful drain", "show_default": True})
_add("drain-replica", "Gracefully drain and replace one replica.", _R_OPT, args=("deployment_id", "replica_id"))
_add("decisions", "List autoscaling and preemption audit decisions.", ("--limit", None, (1, 200, 50)))


def register_inference_commands(group: click.Group) -> None:
    """Attach managed inference commands to the root Eyvan CLI group."""
    group.add_command(inference)


__all__ = ("InferenceCommandService", "inference", "register_inference_commands")
