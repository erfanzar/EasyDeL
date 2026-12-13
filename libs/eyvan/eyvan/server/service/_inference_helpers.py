# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pure helper builders for Eyvan managed inference deployments."""

from __future__ import annotations

import collections
import copy
import ipaddress
import itertools
import shlex
import typing as tp
from dataclasses import dataclass
from urllib.parse import urlsplit

import yaml

from eyvan import records as rec
from eyvan.assistant_knowledge import validate_elarge_document
from eyvan.assistant_knowledge.runtime import (
    DEFAULT_LAUNCHER_FILENAME,
    ELARGE_MODULE,
    build_easydel_setup,
    render_launcher_python,
)
from eyvan.assistant_knowledge.security import scan_workflow_secrets
from eyvan.identity.inference_keys import (
    generate_inference_api_key,
    hash_inference_api_key,
    inference_api_key_prefix,
    validate_inference_api_key,
)
from eyvan.server.service._control_plane.shared import InputError, build_audit_event
from eyvan.server.service._workflow_helpers import validate_secret_mounts_policy
from eyvan.server.service.authz import Authorizer

INFERENCE_DEPLOYMENT_ID_META = "eyvan.inference/deployment_id"
INFERENCE_REVISION_META = "eyvan.inference/revision"
INFERENCE_ROLE_META = "eyvan.inference/role"
INFERENCE_REPLICA_IS_SURGE_META = "eyvan.inference/is_surge"
DEFAULT_INFERENCE_ELARGE_FILENAME = "elarge-serve.yaml"
LOCAL_CELL_PROVIDERS = frozenset({"local", "fake", "sim", "inprocess"})

_REPLICA_PASSTHROUGH_FIELDS = frozenset(
    "cell_id zone metrics_url interruption_notice soft_overlap_until drain_started_at "
    "drain_deadline_at replaced_by_replica_id replacing_replica_id ready_at".split()
)
_REPLICA_TYPED_FIELDS: tuple[tuple[str, type[tp.Any]], ...] = (
    ("state", rec.InferenceReplicaState),
    ("telemetry", rec.InferenceReplicaTelemetry),
    ("is_surge", bool),
)
_REPLICA_ALLOWED_UPDATE_FIELDS = _REPLICA_PASSTHROUGH_FIELDS | {
    "state",
    "workload_generation",
    "endpoint_url",
    "telemetry",
    "is_surge",
}


@dataclass(frozen=True, slots=True)
class _CliSpec:
    env_key: str
    module: str
    model_flag: str
    flags: tuple[tuple[str, str], ...]
    extra_base: tuple[str, ...] = ()
    prefix_on: str | None = None
    prefix_off: str | None = None
    tool_auto_flag: str | None = None


def _flag_pairs(spec: str) -> tuple[tuple[str, str], ...]:
    return tuple((a, b) for item in spec.split() for a, b in [item.split(":", 1)])


_CLI_ENGINE_SPECS = {
    rec.InferenceEngineKind.VLLM: _CliSpec(
        "VLLM_API_KEY",
        "vllm.entrypoints.openai.api_server",
        "--model",
        _flag_pairs(
            "--served-model-name:served_model_name --max-model-len:max_model_len --max-num-seqs:max_num_seqs "
            "--max-num-batched-tokens:max_num_batched_tokens --gpu-memory-utilization:hbm_utilization "
            "--tensor-parallel-size:tensor_parallel_size --reasoning-parser:reasoning_parser"
        ),
        prefix_on="--enable-prefix-caching",
        tool_auto_flag="--enable-auto-tool-choice",
    ),
    rec.InferenceEngineKind.SGLANG: _CliSpec(
        "SGLANG_API_KEY",
        "sglang.launch_server",
        "--model-path",
        _flag_pairs(
            "--served-model-name:served_model_name --context-length:max_model_len "
            "--max-running-requests:max_num_seqs --mem-fraction-static:hbm_utilization "
            "--tp-size:tensor_parallel_size --reasoning-parser:reasoning_parser --tool-call-parser:tool_parser"
        ),
        extra_base=("--enable-metrics",),
        prefix_off="--disable-radix-cache",
    ),
}


def _copy_submap(mapping: tp.Mapping[str, tp.Any], key: str) -> dict[str, tp.Any]:
    return dict(val) if isinstance(val := mapping.get(key), tp.Mapping) else {}


def prepare_inference_key(api_key: str | None) -> tuple[str, str, str]:
    try:
        raw = validate_inference_api_key(api_key) if api_key is not None else generate_inference_api_key()
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    return raw, hash_inference_api_key(raw), inference_api_key_prefix(raw)


def require_esurge_key_length(engine: rec.InferenceEngineKind, raw_key: str) -> None:
    if engine is rec.InferenceEngineKind.ESURGE and len(raw_key) < 16:
        raise InputError("eSurge inference API keys must be at least 16 characters")


def merge_workflow_revision_into_engine_spec(
    engine_spec: rec.InferenceEngineSpec, rev: rec.WorkflowRevisionRecord, workflow_id: str
) -> rec.InferenceEngineSpec:
    merged_secrets = {**rev.secret_mounts, **engine_spec.secret_mounts}
    merged_env = {k: v for k, v in {**rev.environment, **engine_spec.environment}.items() if k not in merged_secrets}
    payload = {
        **engine_spec.model_dump(mode="python"),
        "workflow_version": rev.version,
        "environment": merged_env,
        "secret_mounts": merged_secrets,
        **({"elarge_config": dict(rev.elarge_config)} if engine_spec.elarge_config is None else {}),
        **({"easydel_runtime": rev.runtime} if engine_spec.easydel_runtime is None else {}),
    }
    try:
        return rec.InferenceEngineSpec.model_validate(payload)
    except ValueError as exc:
        raise InputError(f"invalid engine_spec hydrated from workflow {workflow_id!r}: {exc}") from exc


def validate_hydrated_engine_spec(
    resolved: rec.InferenceEngineSpec, cap: rec.InferenceCapacityPolicy, policy: rec.PolicyRecord | None
) -> rec.InferenceEngineSpec:
    if not resolved.model.strip():
        raise InputError(
            "inference engine model is required (supply engine_spec.model, "
            "elarge_config.config.model.name_or_path, or a workflow_id containing a model)"
        )
    if resolved.secret_mounts:
        validate_secret_mounts_policy(resolved.secret_mounts, policy)
    rt_dict = resolved.easydel_runtime.model_dump(mode="json") if resolved.easydel_runtime is not None else None
    if findings := scan_workflow_secrets(
        elarge_config=resolved.elarge_config, environment=resolved.environment, runtime=rt_dict
    ):
        raise InputError(
            f"secret literals detected in inference configuration: {'; '.join(f['message'] for f in findings[:3])}"
        )
    if resolved.elarge_config is not None:
        doc = dict(resolved.elarge_config)
        if not doc.get("actions"):
            doc["actions"] = ["serve"]
        val = validate_elarge_document(
            doc,
            runtime=rt_dict,
            hardware={"shape": cap.shape, "pods": cap.pods},
            environment=resolved.environment,
            secret_mounts=resolved.secret_mounts,
        )
        if not val["valid"]:
            msgs = "; ".join(
                f"{e.get('path') or 'elarge_config'}: {e.get('message', 'invalid')}" for e in val.get("errors", [])[:4]
            )
            raise InputError(f"invalid eLarge config: {msgs or 'validation failed'}")
    return resolved


def compute_deployment_scale(
    cur: rec.InferenceDeploymentRecord, desired: int, min_replicas: int | None, max_replicas: int | None
) -> tuple[rec.InferenceAutoscalePolicy, rec.InferenceDeploymentState, rec.InferenceDecisionKind]:
    lo = cur.autoscale_policy.min_replicas if min_replicas is None else min_replicas
    hi = cur.autoscale_policy.max_replicas if max_replicas is None else max_replicas
    if desired < 0 or lo < 0 or hi < 1 or lo > hi:
        raise InputError("invalid inference replica bounds")
    if not (lo <= desired <= hi):
        raise InputError(f"desired_replicas={desired} must be within [{lo}, {hi}]")
    new_auto = cur.autoscale_policy.model_copy(
        update={"min_replicas": lo, "max_replicas": hi, "target_replicas": desired}
    )
    new_state = cur.state
    if cur.state is rec.InferenceDeploymentState.SCALED_TO_ZERO and desired > 0:
        new_state = rec.InferenceDeploymentState.ACTIVE
    elif cur.state is rec.InferenceDeploymentState.ACTIVE and desired == 0:
        new_state = rec.InferenceDeploymentState.SCALED_TO_ZERO
    kind = (
        rec.InferenceDecisionKind.SCALE_TO_ZERO
        if desired == 0
        else (
            rec.InferenceDecisionKind.SCALE_OUT
            if desired >= cur.desired_replicas
            else rec.InferenceDecisionKind.SCALE_IN
        )
    )
    return new_auto, new_state, kind


def _compilation_cache_defaults(spec: rec.InferenceEngineSpec) -> dict[str, str]:
    if not spec.compilation_cache_uri:
        return {}
    return {
        "JAX_COMPILATION_CACHE_DIR": spec.compilation_cache_uri,
        "JAX_ENABLE_COMPILATION_CACHE": "true",
        "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "-1",
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
    }


def _normalize_action_entry(item: tp.Any) -> tuple[str | None, dict[str, tp.Any]]:
    if isinstance(item, str):
        return item.strip().lower(), {}
    if isinstance(item, tp.Mapping):
        if len(item) == 1:
            name, value = next(iter(item.items()))
            if isinstance(name, str):
                return name.strip().lower(), (copy.deepcopy(dict(value)) if isinstance(value, tp.Mapping) else {})
        none_keys = [k for k, v in item.items() if v is None and isinstance(k, str)]
        if len(none_keys) == 1:
            name = none_keys[0]
            return name.strip().lower(), {str(k): copy.deepcopy(v) for k, v in item.items() if k != name}
    return None, {}


def prepare_esurge_elarge_document(engine_spec: rec.InferenceEngineSpec, *, api_key: str) -> dict[str, tp.Any]:
    if engine_spec.elarge_config is not None:
        doc: dict[str, tp.Any] = copy.deepcopy(dict(engine_spec.elarge_config))
        wrapper = next((k for k in ("config", "elarge_model", "elm") if isinstance(doc.get(k), tp.Mapping)), None)
        if wrapper is not None:
            cfg = dict(doc[wrapper])
            doc[wrapper] = cfg
        else:
            cfg = {k: v for k, v in doc.items() if k != "actions"}
            doc = {"config": cfg, **({"actions": doc["actions"]} if "actions" in doc else {})}
    else:
        cfg = {}
        doc = {"config": cfg, "actions": []}

    model_block = _copy_submap(cfg, "model")
    if not model_block.get("name_or_path") and engine_spec.model:
        model_block["name_or_path"] = engine_spec.model
    cfg["model"] = model_block

    if engine_spec.elarge_config is None:
        loader = _copy_submap(cfg, "loader")
        loader.setdefault("dtype", engine_spec.dtype)
        loader.setdefault("param_dtype", engine_spec.dtype)
        cfg["loader"] = loader

    esurge = _copy_submap(cfg, "esurge")
    sub = {sec: _copy_submap(esurge, sec) for sec in ("runtime", "cache", "parsing")}
    alias = engine_spec.served_model_name
    for sec, key, val, enabled in (
        ("runtime", "esurge_name", alias, bool(alias and alias != engine_spec.model)),
        ("runtime", "max_model_len", engine_spec.max_model_len, engine_spec.max_model_len is not None),
        ("runtime", "max_num_seqs", engine_spec.max_num_seqs, engine_spec.max_num_seqs is not None),
        (
            "runtime",
            "max_num_batched_tokens",
            engine_spec.max_num_batched_tokens,
            engine_spec.max_num_batched_tokens is not None,
        ),
        ("cache", "hbm_utilization", engine_spec.hbm_utilization, engine_spec.hbm_utilization is not None),
        ("cache", "enable_prefix_caching", engine_spec.enable_prefix_caching, True),
        ("parsing", "reasoning_parser", engine_spec.reasoning_parser, bool(engine_spec.reasoning_parser)),
        ("parsing", "tool_parser", engine_spec.tool_parser, bool(engine_spec.tool_parser)),
    ):
        if enabled and key not in sub[sec] and key not in esurge:
            sub[sec][key] = val
    esurge.update({sec: block for sec, block in sub.items() if block})
    if esurge:
        cfg["esurge"] = esurge

    raw_actions = doc.get("actions")
    actions = (
        list(raw_actions) if isinstance(raw_actions, list | tuple) else ([] if raw_actions is None else [raw_actions])
    )
    serve_fields = {"host": "0.0.0.0", "port": engine_spec.port, "require_api_key": True, "admin_key": api_key}
    updated_actions: list[tp.Any] = []
    injected = False
    for item in actions:
        action_name, params = _normalize_action_entry(item)
        if action_name in {"serve", "server"}:
            updated_actions.append({"serve": {**params, **serve_fields}})
            injected = True
        else:
            updated_actions.append(item)
    if not injected:
        updated_actions.append({"serve": serve_fields})
    doc["actions"] = updated_actions
    return doc


def _dump_esurge_config(spec: rec.InferenceEngineSpec, api_key: str, files: dict[str, str], env: dict[str, str]) -> str:
    cfg_file = (
        spec.easydel_runtime.config_filename if spec.easydel_runtime is not None else DEFAULT_INFERENCE_ELARGE_FILENAME
    )
    files[cfg_file] = yaml.safe_dump(
        prepare_esurge_elarge_document(spec, api_key=api_key),
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )
    env["EYVAN_ELARGE_CONFIG_PATH"] = f"{{config_dir}}/{cfg_file}"
    env["ESURGE_API_KEY"] = api_key
    return cfg_file


def build_engine_launch_command(
    engine_spec: rec.InferenceEngineSpec, *, api_key: str
) -> tuple[list[str], dict[str, str], dict[str, str]]:
    env = {**_compilation_cache_defaults(engine_spec), **engine_spec.environment, "EYVAN_INFERENCE_API_KEY": api_key}
    files: dict[str, str] = {}
    if engine_spec.command_override and engine_spec.command_override.strip():
        if engine_spec.engine is rec.InferenceEngineKind.ESURGE and engine_spec.elarge_config is not None:
            _dump_esurge_config(engine_spec, api_key, files, env)
        return shlex.split(engine_spec.command_override), env, files
    if engine_spec.engine is rec.InferenceEngineKind.ESURGE:
        cfg_file = _dump_esurge_config(engine_spec, api_key, files, env)
        rt = engine_spec.easydel_runtime
        py_exe = rt.python_executable if rt is not None else "python"
        extra = [*(rt.extra_elarge_args if rt is not None else ()), *engine_spec.extra_args]
        hooks = [h.model_dump(mode="json") for h in rt.python_hooks if h.enabled] if rt is not None else []
        imports = list(rt.python_imports) if rt is not None else []
        if imports or hooks:
            files[DEFAULT_LAUNCHER_FILENAME] = render_launcher_python(
                config_filename=cfg_file, python_imports=imports, python_hooks=hooks
            )
            return [py_exe, f"{{config_dir}}/{DEFAULT_LAUNCHER_FILENAME}", *extra], env, files
        return [py_exe, "-m", ELARGE_MODULE, "--config", f"{{config_dir}}/{cfg_file}", *extra], env, files
    if (cli := _CLI_ENGINE_SPECS.get(engine_spec.engine)) is None:
        raise ValueError(f"unsupported inference engine {engine_spec.engine!r}")
    env[cli.env_key] = api_key
    argv = [
        "python",
        "-m",
        cli.module,
        cli.model_flag,
        engine_spec.model,
        "--host",
        "0.0.0.0",
        "--port",
        str(engine_spec.port),
        "--dtype",
        engine_spec.dtype,
        "--api-key",
        api_key,
        *cli.extra_base,
    ]
    for flag, attr in cli.flags:
        if (val := getattr(engine_spec, attr)) is not None and val != "":
            argv.extend([flag, str(val)])
    if engine_spec.enable_prefix_caching and cli.prefix_on:
        argv.append(cli.prefix_on)
    elif not engine_spec.enable_prefix_caching and cli.prefix_off:
        argv.append(cli.prefix_off)
    if cli.tool_auto_flag and engine_spec.tool_parser:
        argv.extend([cli.tool_auto_flag, "--tool-call-parser", engine_spec.tool_parser])
    return [*argv, *engine_spec.extra_args], env, files


def build_replica_runtime_payload(
    dep: rec.InferenceDeploymentRecord, replica: rec.InferenceReplicaRecord, api_key: str
) -> dict[str, tp.Any]:
    command, env, files = build_engine_launch_command(dep.engine_spec, api_key=api_key)
    spec = dep.engine_spec
    return {
        "deployment_id": dep.id,
        "slug": dep.slug,
        "replica_id": replica.replica_id,
        "engine": spec.engine.value,
        "command": command,
        "env": env,
        "files": files,
        "port": spec.port,
        "health_path": spec.health_path,
        "metrics_path": spec.metrics_path,
        "metrics_port": spec.metrics_port,
        "api_key": api_key,
        **({"cwd": "{config_dir}"} if DEFAULT_LAUNCHER_FILENAME in files else {}),
    }


def select_candidate_pools(
    pools: tp.Sequence[rec.CapacityPoolRecord], deployment: rec.InferenceDeploymentRecord
) -> list[rec.CapacityPoolRecord]:
    policy = deployment.capacity_policy
    allowed = {policy.capacity_class} | (
        {rec.CapacityClass.ON_DEMAND}
        if not policy.spot_strict and policy.capacity_class is rec.CapacityClass.SPOT
        else set()
    )
    zone_order = {z: i for i, z in enumerate(policy.zones)}
    matched = sorted(
        (
            p
            for p in pools
            if p.enabled
            and (not policy.fleet or p.fleet_name == policy.fleet)
            and p.accelerator_type == policy.shape
            and p.capacity_class in allowed
            and (not zone_order or (p.zone is not None and p.zone in zone_order))
        ),
        key=lambda p: (0 if p.capacity_class is policy.capacity_class else 1, zone_order.get(p.zone or "", 9999), p.id),
    )
    diversified: list[rec.CapacityPoolRecord] = []
    for preferred in (True, False):
        by_zone: dict[str, list[rec.CapacityPoolRecord]] = collections.defaultdict(list)
        for pool in matched:
            if (pool.capacity_class is policy.capacity_class) is preferred:
                by_zone[pool.zone or pool.region or pool.id].append(pool)
        for layer in itertools.zip_longest(*by_zone.values()):
            for pool in layer:
                if pool is not None:
                    diversified.append(pool)
                    if len(diversified) >= policy.multi_zone_race_width:
                        return diversified
    return diversified


def _bootstrap_workload(
    name: str,
    gang: rec.ResourceGang,
    policy: rec.InferenceCapacityPolicy,
    model: str,
    metadata: dict[str, str],
    **extra: tp.Any,
) -> rec.WorkloadDefinition:
    return rec.WorkloadDefinition(
        name=name,
        execution=rec.CommandExecution(command="python -m eyvan.worker.runtime.inference_bootstrap"),
        gang=gang,
        accelerator_type=policy.shape,
        capacity_class=policy.capacity_class,
        metadata=metadata,
        named_assets=(model,),
        max_retries=0,
        max_failure_retries=0,
        max_preemption_retries=0,
        **extra,
    )


def build_coordinator_workload_definition(
    deployment_id: str,
    slug: str,
    engine_spec: rec.InferenceEngineSpec,
    capacity_policy: rec.InferenceCapacityPolicy,
    revision: int = 1,
) -> rec.WorkloadDefinition:
    return _bootstrap_workload(
        f"inference:{slug}",
        rec.ResourceGang(replicas=1, per_replica=rec.ResourceVector(cpu=1, memory_gib=1)),
        capacity_policy,
        engine_spec.model,
        {
            INFERENCE_DEPLOYMENT_ID_META: deployment_id,
            INFERENCE_REVISION_META: str(revision),
            INFERENCE_ROLE_META: "coordinator",
        },
    )


def build_replica_workload_definition(
    deployment: rec.InferenceDeploymentRecord,
    candidate_pools: tp.Sequence[rec.CapacityPoolRecord],
    replica_name: str,
    *,
    is_surge: bool = False,
) -> rec.WorkloadDefinition:
    policy, engine = deployment.capacity_policy, deployment.engine_spec
    setup: rec.WorkloadSetup | None = None
    extra_deps: tuple[str, ...] = ()
    workspace: str | None = None
    if (rt := engine.easydel_runtime) is not None:
        raw_setup, _ = build_easydel_setup(
            rt.model_dump(mode="json"),
            hardware={"shape": policy.shape, "pods": policy.pods},
            resolve_refs=False,
            resolve_dns=False,
        )
        setup = rec.WorkloadSetup.model_validate(raw_setup) if raw_setup is not None else None
        extra_deps, workspace = rt.extra_dependencies, rt.workspace

    metadata: dict[str, str] = {
        INFERENCE_DEPLOYMENT_ID_META: deployment.id,
        INFERENCE_REVISION_META: str(deployment.revision),
        INFERENCE_ROLE_META: "replica",
        INFERENCE_REPLICA_IS_SURGE_META: "true" if is_surge else "false",
    }
    if engine.workflow_id:
        metadata["eyvan.workflow_id"] = engine.workflow_id
    if engine.workflow_version is not None:
        metadata["eyvan.workflow_version"] = str(engine.workflow_version)
    required_labels: dict[str, str] = {}
    additional = (
        (rec.CapacityClass.ON_DEMAND,)
        if not policy.spot_strict and policy.capacity_class is rec.CapacityClass.SPOT
        else ()
    )
    gang = rec.ResourceGang(replicas=policy.pods, per_replica=rec.ResourceVector(cpu=1, memory_gib=1))
    provider, region, allowed_zones = None, None, policy.zones
    if candidate_pools:
        primary, alternates = candidate_pools[0], candidate_pools[1:]
        pool_labels = {rec.POOL_LABEL: primary.id, rec.POOL_TEMPLATE_LABEL: primary.template_fingerprint}
        if alternates:
            pool_labels[rec.POOL_ALTERNATES_LABEL] = ",".join(p.id for p in alternates)
            pool_labels[rec.POOL_ALTERNATE_TEMPLATES_LABEL] = ",".join(p.template_fingerprint for p in alternates)
        required_labels = {**pool_labels, rec.WORKER_COUNT_LABEL: str(policy.pods)}
        metadata.update(pool_labels)
        gang = rec.ResourceGang(
            replicas=policy.pods, per_replica=primary.allocatable, required_topology=primary.topology
        )
        provider, region, allowed_zones = primary.provider, (primary.region if not alternates else None), ()

    bootstrap_env = {
        **_compilation_cache_defaults(engine),
        **engine.environment,
        "EYVAN_INFERENCE_DEPLOYMENT_ID": deployment.id,
        "EYVAN_INFERENCE_REVISION": str(deployment.revision),
        "EYVAN_INFERENCE_PORT": str(engine.port),
    }
    if engine.metrics_port is not None and engine.metrics_port != engine.port:
        bootstrap_env["EYVAN_INFERENCE_METRICS_PORT"] = str(engine.metrics_port)
    return _bootstrap_workload(
        replica_name,
        gang,
        policy,
        engine.model,
        metadata,
        environment=bootstrap_env,
        secret_mounts=dict(engine.secret_mounts),
        dependencies=tuple(dict.fromkeys([*engine.dependencies, *(d for d in extra_deps if d)])),
        setup=setup,
        workspace=workspace,
        provider=provider,
        region=region,
        additional_capacity_classes=additional,
        allowed_zones=allowed_zones,
        required_labels=required_labels,
    )


def should_suppress_interruption(
    existing: rec.HostInterruptionNotice | None, notice: rec.HostInterruptionNotice
) -> bool:
    if existing is None:
        return False
    if existing.kind is rec.InterruptionKind.SPOT_PREEMPTION and notice.kind is not rec.InterruptionKind.SPOT_PREEMPTION:
        return True
    ex_w = existing.notice_window_s if existing.notice_window_s is not None else 10**9
    new_w = notice.notice_window_s if notice.notice_window_s is not None else 10**9
    return new_w >= ex_w and existing.kind is notice.kind


def compute_replica_update_fields(
    cur: rec.InferenceReplicaRecord, dep: rec.InferenceDeploymentRecord | None, raw: tp.Mapping[str, tp.Any]
) -> dict[str, tp.Any]:
    if unknown := set(raw) - _REPLICA_ALLOWED_UPDATE_FIELDS:
        raise TypeError(f"apply_inference_replica_update() got unexpected keyword arguments: {sorted(unknown)}")
    updates: dict[str, tp.Any] = {k: raw[k] for k in _REPLICA_PASSTHROUGH_FIELDS if k in raw}
    for key, expected_type in _REPLICA_TYPED_FIELDS:
        if key in raw and isinstance(raw[key], expected_type):
            updates[key] = raw[key]
    if (
        "workload_generation" in raw
        and isinstance(raw["workload_generation"], int)
        and not isinstance(raw["workload_generation"], bool)
    ):
        updates["workload_generation"] = raw["workload_generation"]
    if "endpoint_url" in raw:
        endpoint_url = raw["endpoint_url"]
        updates["endpoint_url"] = endpoint_url
        if "metrics_url" not in raw:
            if dep is not None and isinstance(endpoint_url, str):
                temp = cur.model_copy(update={"endpoint_url": endpoint_url, "metrics_url": None})
                updates["metrics_url"] = replica_endpoint_for_metrics(temp, dep.engine_spec)
            elif endpoint_url is None:
                updates["metrics_url"] = None
    return updates


def can_view_inference_deployment(
    authorizer: Authorizer, principal: rec.Principal, deployment: rec.InferenceDeploymentRecord
) -> bool:
    return bool(
        authorizer.allows(principal, rec.Permission.READ, org_id=deployment.org_id, project_id=deployment.project_id)
        or authorizer.allows(principal, rec.Permission.MANAGE_FLEET)
        or principal.subject == deployment.owner
    )


def can_manage_inference_deployment(
    authorizer: Authorizer, principal: rec.Principal, deployment: rec.InferenceDeploymentRecord
) -> bool:
    org_id, project_id = deployment.org_id, deployment.project_id
    return bool(
        authorizer.allows(principal, rec.Permission.MANAGE_FLEET)
        or authorizer.allows(principal, rec.Permission.MANAGE_PROJECT, org_id=org_id, project_id=project_id)
        or authorizer.allows(principal, rec.Permission.OPERATE, org_id=org_id, project_id=project_id)
        or (
            principal.subject == deployment.owner
            and authorizer.allows(principal, rec.Permission.SUBMIT, org_id=org_id, project_id=project_id)
        )
    )


def inference_audit_event(
    *,
    actor: str,
    deployment: rec.InferenceDeploymentRecord,
    action: str,
    previous_state: str | None = None,
    new_state: str | None = None,
    payload: tp.Mapping[str, tp.Any] | None = None,
) -> rec.AuditEvent:
    return build_audit_event(
        actor=actor,
        org_id=deployment.org_id,
        project_id=deployment.project_id,
        entity_type="inference_deployment",
        entity_id=deployment.id,
        action=action,
        previous_state=previous_state,
        new_state=new_state,
        payload={
            "slug": deployment.slug,
            "model": deployment.engine_spec.model,
            "engine": deployment.engine_spec.engine.value,
            "shape": deployment.capacity_policy.shape,
            "desired_replicas": deployment.desired_replicas,
            "revision": deployment.revision,
            **(dict(payload) if payload else {}),
        },
    )


def replica_endpoint_for_metrics(
    replica: rec.InferenceReplicaRecord, engine_spec: rec.InferenceEngineSpec
) -> str | None:
    if replica.metrics_url:
        return replica.metrics_url
    if not replica.endpoint_url:
        return None
    base = replica.endpoint_url.rstrip("/")
    if engine_spec.metrics_port is not None and engine_spec.metrics_port != engine_spec.port:
        scheme, _, rest = base.partition("://")
        host = rest.split("/", 1)[0].rsplit(":", 1)[0]
        return f"{scheme}://{host}:{engine_spec.metrics_port}{engine_spec.metrics_path}"
    return f"{base}{engine_spec.metrics_path}"


def is_loopback_host(host: str | None) -> bool:
    if not isinstance(host, str) or not (cleaned := host.strip().lower().strip("[]")):
        return False
    if cleaned in {"localhost", "localhost.localdomain"}:
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def is_loopback_endpoint(url: str | None) -> bool:
    return bool(isinstance(url, str) and url.strip() and is_loopback_host(urlsplit(url).hostname))


def resolve_cell_head_ip(cell: rec.CellRecord, *, observed_head_ip: str | None = None) -> str | None:
    for candidate in (observed_head_ip, cell.provider_options.get("head_ip")):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    if cell.endpoint and (host := urlsplit(cell.endpoint).hostname):
        if not is_loopback_host(host) or cell.provider.strip().lower() in LOCAL_CELL_PROVIDERS:
            return host.strip()
    return None
