# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pure helper builders for Eyvan managed inference deployments.

Lives outside ``eyvan.server.service._control_plane`` so the transactional
subsystems stay independent under ``.importlinter`` while sharing command
generation, multi-zone pool selection, and workload spec templates.
"""

from __future__ import annotations

import copy
import ipaddress
import shlex
import typing as tp
from urllib.parse import urlsplit

import yaml

from eyvan.assistant_knowledge.runtime import (
    DEFAULT_LAUNCHER_FILENAME,
    ELARGE_MODULE,
    render_launcher_python,
)
from eyvan.records import (
    POOL_ALTERNATE_TEMPLATES_LABEL,
    POOL_ALTERNATES_LABEL,
    POOL_LABEL,
    POOL_TEMPLATE_LABEL,
    WORKER_COUNT_LABEL,
    AuditEvent,
    CapacityClass,
    CapacityPoolRecord,
    CellRecord,
    CommandExecution,
    InferenceDeploymentRecord,
    InferenceEngineKind,
    InferenceEngineSpec,
    InferenceReplicaRecord,
    Permission,
    Principal,
    ResourceGang,
    ResourceVector,
    WorkloadDefinition,
    WorkloadSetup,
)
from eyvan.server.service._control_plane.shared import _new_id
from eyvan.server.service.authz import Authorizer

#: Metadata key carried on coordinator & replica workloads (never ``eyvan.service/*``
#: so legacy ``service_policy`` in ``controller/settlement.py`` never interferes).
INFERENCE_DEPLOYMENT_ID_META = "eyvan.inference/deployment_id"
INFERENCE_REVISION_META = "eyvan.inference/revision"
INFERENCE_ROLE_META = "eyvan.inference/role"
INFERENCE_REPLICA_IS_SURGE_META = "eyvan.inference/is_surge"

#: Default eLarge YAML filename written inside the replica's private 0700 config dir.
DEFAULT_INFERENCE_ELARGE_FILENAME = "elarge-serve.yaml"


def _compilation_cache_defaults(engine_spec: InferenceEngineSpec) -> dict[str, str]:
    """Derive non-overriding JAX compilation cache OS env defaults from ``compilation_cache_uri``."""

    if not engine_spec.compilation_cache_uri:
        return {}
    return {
        "JAX_COMPILATION_CACHE_DIR": engine_spec.compilation_cache_uri,
        "JAX_ENABLE_COMPILATION_CACHE": "true",
        "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "-1",
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
    }


def _normalize_action_entry(item: tp.Any) -> tuple[str | None, dict[str, tp.Any]]:
    """Extract ``(action_name, params_dict)`` matching ``easydel.scripts.elarge._parse_action``."""

    if isinstance(item, str):
        return item.strip().lower(), {}
    if isinstance(item, tp.Mapping):
        if len(item) == 1:
            name, value = next(iter(item.items()))
            if isinstance(name, str):
                params = copy.deepcopy(dict(value)) if isinstance(value, tp.Mapping) else {}
                return name.strip().lower(), params
        none_keys = [key for key, value in item.items() if value is None and isinstance(key, str)]
        if len(none_keys) == 1:
            name = none_keys[0]
            params = {str(k): copy.deepcopy(v) for k, v in item.items() if k != name}
            return name.strip().lower(), params
    return None, {}


def prepare_esurge_elarge_document(
    engine_spec: InferenceEngineSpec,
    *,
    api_key: str,
) -> dict[str, tp.Any]:
    """Build or adapt an EasyDeL ``eLarge`` YAML document for managed eSurge serving.

    Preserves every section in ``engine_spec.elarge_config`` (``sharding``,
    ``quantization``, ``loader``, ``base_config``, ``esurge.cache.max_cache_tokens``,
    ``esurge.speculative``, ``esurge.vision``, ``serve.replicas``, etc.) while
    injecting the replica's ``host``, ``port``, ``require_api_key=True``, and
    shared ``admin_key`` into the ``serve`` action at boot time.
    """

    if engine_spec.elarge_config is not None:
        doc: dict[str, tp.Any] = copy.deepcopy(dict(engine_spec.elarge_config))
        wrapper_key = next((k for k in ("config", "elarge_model", "elm") if isinstance(doc.get(k), tp.Mapping)), None)
        if wrapper_key is not None:
            cfg = dict(doc[wrapper_key])
            doc[wrapper_key] = cfg
        else:
            cfg = {k: v for k, v in doc.items() if k != "actions"}
            doc = {"config": cfg, **({"actions": doc["actions"]} if "actions" in doc else {})}
    else:
        cfg = {}
        doc = {"config": cfg, "actions": []}

    model_block = dict(cfg.get("model")) if isinstance(cfg.get("model"), tp.Mapping) else {}
    if not model_block.get("name_or_path") and engine_spec.model:
        model_block["name_or_path"] = engine_spec.model
    cfg["model"] = model_block

    if engine_spec.elarge_config is None:
        loader_block = dict(cfg.get("loader")) if isinstance(cfg.get("loader"), tp.Mapping) else {}
        loader_block.setdefault("dtype", engine_spec.dtype)
        loader_block.setdefault("param_dtype", engine_spec.dtype)
        cfg["loader"] = loader_block

    esurge_block = dict(cfg.get("esurge")) if isinstance(cfg.get("esurge"), tp.Mapping) else {}
    runtime_block = dict(esurge_block.get("runtime")) if isinstance(esurge_block.get("runtime"), tp.Mapping) else {}
    cache_block = dict(esurge_block.get("cache")) if isinstance(esurge_block.get("cache"), tp.Mapping) else {}
    parsing_block = dict(esurge_block.get("parsing")) if isinstance(esurge_block.get("parsing"), tp.Mapping) else {}

    if (
        engine_spec.served_model_name
        and engine_spec.served_model_name != engine_spec.model
        and "esurge_name" not in runtime_block
        and "esurge_name" not in esurge_block
    ):
        runtime_block["esurge_name"] = engine_spec.served_model_name

    if engine_spec.elarge_config is None:
        if engine_spec.max_model_len is not None:
            runtime_block["max_model_len"] = engine_spec.max_model_len
        if engine_spec.max_num_seqs is not None:
            runtime_block["max_num_seqs"] = engine_spec.max_num_seqs
        if engine_spec.max_num_batched_tokens is not None:
            runtime_block["max_num_batched_tokens"] = engine_spec.max_num_batched_tokens
        if engine_spec.hbm_utilization is not None:
            cache_block["hbm_utilization"] = engine_spec.hbm_utilization
        cache_block["enable_prefix_caching"] = engine_spec.enable_prefix_caching
        if engine_spec.reasoning_parser:
            parsing_block["reasoning_parser"] = engine_spec.reasoning_parser
        if engine_spec.tool_parser:
            parsing_block["tool_parser"] = engine_spec.tool_parser
    else:
        # Respect explicit flat or nested values already in the user's eLarge config;
        # only backfill fields that the user omitted there.
        if (
            engine_spec.max_model_len is not None
            and "max_model_len" not in runtime_block
            and "max_model_len" not in esurge_block
        ):
            runtime_block["max_model_len"] = engine_spec.max_model_len
        if (
            engine_spec.max_num_seqs is not None
            and "max_num_seqs" not in runtime_block
            and "max_num_seqs" not in esurge_block
        ):
            runtime_block["max_num_seqs"] = engine_spec.max_num_seqs
        if (
            engine_spec.max_num_batched_tokens is not None
            and "max_num_batched_tokens" not in runtime_block
            and "max_num_batched_tokens" not in esurge_block
        ):
            runtime_block["max_num_batched_tokens"] = engine_spec.max_num_batched_tokens
        if (
            engine_spec.hbm_utilization is not None
            and "hbm_utilization" not in cache_block
            and "hbm_utilization" not in esurge_block
        ):
            cache_block["hbm_utilization"] = engine_spec.hbm_utilization
        if "enable_prefix_caching" not in cache_block and "enable_prefix_caching" not in esurge_block:
            cache_block["enable_prefix_caching"] = engine_spec.enable_prefix_caching
        if (
            engine_spec.reasoning_parser
            and "reasoning_parser" not in parsing_block
            and "reasoning_parser" not in esurge_block
        ):
            parsing_block["reasoning_parser"] = engine_spec.reasoning_parser
        if engine_spec.tool_parser and "tool_parser" not in parsing_block and "tool_parser" not in esurge_block:
            parsing_block["tool_parser"] = engine_spec.tool_parser

    if runtime_block:
        esurge_block["runtime"] = runtime_block
    if cache_block:
        esurge_block["cache"] = cache_block
    if parsing_block:
        esurge_block["parsing"] = parsing_block
    if esurge_block:
        cfg["esurge"] = esurge_block

    raw_actions = doc.get("actions")
    if isinstance(raw_actions, list | tuple):
        actions: list[tp.Any] = list(raw_actions)
    elif raw_actions is None:
        actions = []
    else:
        actions = [raw_actions]

    serve_injected = False
    updated_actions: list[tp.Any] = []
    for item in actions:
        action_name, params = _normalize_action_entry(item)
        if action_name in {"serve", "server"}:
            merged_serve = {
                **params,
                "host": "0.0.0.0",
                "port": engine_spec.port,
                "require_api_key": True,
                "admin_key": api_key,
            }
            updated_actions.append({"serve": merged_serve})
            serve_injected = True
        else:
            updated_actions.append(item)

    if not serve_injected:
        updated_actions.append(
            {
                "serve": {
                    "host": "0.0.0.0",
                    "port": engine_spec.port,
                    "require_api_key": True,
                    "admin_key": api_key,
                }
            }
        )
    doc["actions"] = updated_actions
    return doc


def build_engine_launch_command(
    engine_spec: InferenceEngineSpec,
    *,
    api_key: str,
) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """Build runtime ``(argv, env, private_files)`` for one replica's serving process.

    Called exclusively by the authenticated ``GET .../runtime-config`` route so
    the plaintext ``api_key`` and rendered eLarge YAML (containing ``admin_key``)
    are delivered directly to the worker in memory and written only into a
    ``0700``/``0600`` ephemeral directory, never persisted into durable
    ``WorkloadDefinition`` specs or audit logs.
    """

    env: dict[str, str] = {
        **_compilation_cache_defaults(engine_spec),
        **engine_spec.environment,
        "EYVAN_INFERENCE_API_KEY": api_key,
    }
    files: dict[str, str] = {}

    if engine_spec.command_override is not None and engine_spec.command_override.strip():
        if engine_spec.engine is InferenceEngineKind.ESURGE and engine_spec.elarge_config is not None:
            elarge_doc = prepare_esurge_elarge_document(engine_spec, api_key=api_key)
            config_filename = (
                engine_spec.easydel_runtime.config_filename
                if engine_spec.easydel_runtime is not None
                else DEFAULT_INFERENCE_ELARGE_FILENAME
            )
            files[config_filename] = yaml.safe_dump(
                elarge_doc, sort_keys=False, allow_unicode=True, default_flow_style=False
            )
            env["EYVAN_ELARGE_CONFIG_PATH"] = f"{{config_dir}}/{config_filename}"
            env["ESURGE_API_KEY"] = api_key
        argv = shlex.split(engine_spec.command_override)
        return argv, env, files

    if engine_spec.engine is InferenceEngineKind.ESURGE:
        env["ESURGE_API_KEY"] = api_key
        elarge_doc = prepare_esurge_elarge_document(engine_spec, api_key=api_key)
        runtime = engine_spec.easydel_runtime
        python_exe = runtime.python_executable if runtime is not None else "python"
        config_filename = runtime.config_filename if runtime is not None else DEFAULT_INFERENCE_ELARGE_FILENAME
        yaml_text = yaml.safe_dump(elarge_doc, sort_keys=False, allow_unicode=True, default_flow_style=False)
        files[config_filename] = yaml_text
        env["EYVAN_ELARGE_CONFIG_PATH"] = f"{{config_dir}}/{config_filename}"

        extra_elarge_args = list(runtime.extra_elarge_args) if runtime is not None else []
        enabled_hooks = (
            [hook.model_dump(mode="json") for hook in runtime.python_hooks if hook.enabled]
            if runtime is not None
            else []
        )
        python_imports = list(runtime.python_imports) if runtime is not None else []

        if python_imports or enabled_hooks:
            launcher_code = render_launcher_python(
                config_filename=config_filename,
                python_imports=python_imports,
                python_hooks=enabled_hooks,
            )
            files[DEFAULT_LAUNCHER_FILENAME] = launcher_code
            argv = [
                python_exe,
                f"{{config_dir}}/{DEFAULT_LAUNCHER_FILENAME}",
                *extra_elarge_args,
                *engine_spec.extra_args,
            ]
        else:
            argv = [
                python_exe,
                "-m",
                ELARGE_MODULE,
                "--config",
                f"{{config_dir}}/{config_filename}",
                *extra_elarge_args,
                *engine_spec.extra_args,
            ]
        return argv, env, files

    if engine_spec.engine is InferenceEngineKind.VLLM:
        env["VLLM_API_KEY"] = api_key
        argv = [
            "python",
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            engine_spec.model,
            "--host",
            "0.0.0.0",
            "--port",
            str(engine_spec.port),
            "--dtype",
            engine_spec.dtype,
            "--api-key",
            api_key,
        ]
        if engine_spec.served_model_name:
            argv.extend(["--served-model-name", engine_spec.served_model_name])
        if engine_spec.max_model_len is not None:
            argv.extend(["--max-model-len", str(engine_spec.max_model_len)])
        if engine_spec.max_num_seqs is not None:
            argv.extend(["--max-num-seqs", str(engine_spec.max_num_seqs)])
        if engine_spec.max_num_batched_tokens is not None:
            argv.extend(["--max-num-batched-tokens", str(engine_spec.max_num_batched_tokens)])
        if engine_spec.hbm_utilization is not None:
            argv.extend(["--gpu-memory-utilization", str(engine_spec.hbm_utilization)])
        if engine_spec.tensor_parallel_size is not None:
            argv.extend(["--tensor-parallel-size", str(engine_spec.tensor_parallel_size)])
        if engine_spec.enable_prefix_caching:
            argv.append("--enable-prefix-caching")
        if engine_spec.reasoning_parser:
            argv.extend(["--reasoning-parser", engine_spec.reasoning_parser])
        if engine_spec.tool_parser:
            argv.extend(["--enable-auto-tool-choice", "--tool-call-parser", engine_spec.tool_parser])
        argv.extend(engine_spec.extra_args)
        return argv, env, files

    if engine_spec.engine is InferenceEngineKind.SGLANG:
        env["SGLANG_API_KEY"] = api_key
        argv = [
            "python",
            "-m",
            "sglang.launch_server",
            "--model-path",
            engine_spec.model,
            "--host",
            "0.0.0.0",
            "--port",
            str(engine_spec.port),
            "--dtype",
            engine_spec.dtype,
            "--api-key",
            api_key,
            "--enable-metrics",
        ]
        if engine_spec.served_model_name:
            argv.extend(["--served-model-name", engine_spec.served_model_name])
        if engine_spec.max_model_len is not None:
            argv.extend(["--context-length", str(engine_spec.max_model_len)])
        if engine_spec.max_num_seqs is not None:
            argv.extend(["--max-running-requests", str(engine_spec.max_num_seqs)])
        if engine_spec.hbm_utilization is not None:
            argv.extend(["--mem-fraction-static", str(engine_spec.hbm_utilization)])
        if engine_spec.tensor_parallel_size is not None:
            argv.extend(["--tp-size", str(engine_spec.tensor_parallel_size)])
        if not engine_spec.enable_prefix_caching:
            argv.append("--disable-radix-cache")
        if engine_spec.reasoning_parser:
            argv.extend(["--reasoning-parser", engine_spec.reasoning_parser])
        if engine_spec.tool_parser:
            argv.extend(["--tool-call-parser", engine_spec.tool_parser])
        argv.extend(engine_spec.extra_args)
        return argv, env, files

    raise ValueError(f"unsupported inference engine {engine_spec.engine!r}")


def select_candidate_pools(
    pools: tp.Sequence[CapacityPoolRecord],
    deployment: InferenceDeploymentRecord,
) -> list[CapacityPoolRecord]:
    """Filter and deterministically order pools matching ``deployment.capacity_policy``."""

    policy = deployment.capacity_policy
    allowed_classes = {policy.capacity_class}
    if not policy.spot_strict and policy.capacity_class is CapacityClass.SPOT:
        allowed_classes.add(CapacityClass.ON_DEMAND)

    zone_order = {zone: idx for idx, zone in enumerate(policy.zones)}
    matched: list[CapacityPoolRecord] = []
    for pool in pools:
        if not pool.enabled:
            continue
        if policy.fleet and pool.fleet_name != policy.fleet:
            continue
        if pool.accelerator_type != policy.shape:
            continue
        if pool.capacity_class not in allowed_classes:
            continue
        if zone_order and (pool.zone is None or pool.zone not in zone_order):
            continue
        matched.append(pool)

    # Prefer declared capacity_class (SPOT first), then explicit zone order, then pool id.
    # Within each capacity-class tier, round-robin pick one pool per distinct zone before
    # doubling up on a zone so ``multi_zone_race_width`` fans out across distinct zones first.
    matched.sort(
        key=lambda pool: (
            0 if pool.capacity_class is policy.capacity_class else 1,
            zone_order.get(pool.zone or "", 9999),
            pool.id,
        )
    )
    diversified: list[CapacityPoolRecord] = []
    for preferred_class in (True, False):
        tier = [pool for pool in matched if (pool.capacity_class is policy.capacity_class) is preferred_class]
        by_zone: dict[str, list[CapacityPoolRecord]] = {}
        zone_keys: list[str] = []
        for pool in tier:
            zkey = pool.zone or pool.region or pool.id
            if zkey not in by_zone:
                by_zone[zkey] = []
                zone_keys.append(zkey)
            by_zone[zkey].append(pool)
        layer = 0
        while len(diversified) < policy.multi_zone_race_width:
            added = False
            for zkey in zone_keys:
                bucket = by_zone[zkey]
                if layer < len(bucket):
                    diversified.append(bucket[layer])
                    added = True
                    if len(diversified) >= policy.multi_zone_race_width:
                        break
            if not added:
                break
            layer += 1
    return diversified


def build_coordinator_workload_definition(
    *,
    deployment_id: str,
    slug: str,
    engine_spec: InferenceEngineSpec,
    capacity_policy_shape: str,
    capacity_class: CapacityClass,
    revision: int = 1,
) -> WorkloadDefinition:
    """Build the inert ``CoordinationKind.SERVICE`` parent workload for a deployment.

    Deliberately omits all ``eyvan.service/*`` metadata keys so legacy service
    reconciliation and settlement treat this coordinator as owned by Eyvan's
    inference controller instead.
    """

    return WorkloadDefinition(
        name=f"inference:{slug}",
        execution=CommandExecution(command="python -m eyvan.worker.runtime.inference_bootstrap"),
        gang=ResourceGang(replicas=1, per_replica=ResourceVector(cpu=1, memory_gib=1)),
        accelerator_type=capacity_policy_shape,
        capacity_class=capacity_class,
        metadata={
            INFERENCE_DEPLOYMENT_ID_META: deployment_id,
            INFERENCE_REVISION_META: str(revision),
            INFERENCE_ROLE_META: "coordinator",
        },
        max_retries=0,
        max_failure_retries=0,
        max_preemption_retries=0,
        named_assets=(engine_spec.model,),
    )


def build_replica_workload_definition(
    deployment: InferenceDeploymentRecord,
    *,
    candidate_pools: tp.Sequence[CapacityPoolRecord],
    replica_name: str,
    is_surge: bool = False,
    setup: WorkloadSetup | None = None,
    extra_dependencies: tp.Sequence[str] = (),
    workspace: str | None = None,
) -> WorkloadDefinition:
    """Build one schedulable child replica workload with zero plaintext secrets."""

    policy = deployment.capacity_policy
    engine = deployment.engine_spec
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
    additional_classes: tuple[CapacityClass, ...] = ()
    if not policy.spot_strict and policy.capacity_class is CapacityClass.SPOT:
        additional_classes = (CapacityClass.ON_DEMAND,)

    gang = ResourceGang(
        replicas=policy.pods,
        per_replica=ResourceVector(cpu=1, memory_gib=1),
    )
    provider: str | None = None
    region: str | None = None
    allowed_zones = policy.zones

    if candidate_pools:
        primary = candidate_pools[0]
        alternates = candidate_pools[1:]
        pool_labels: dict[str, str] = {
            POOL_LABEL: primary.id,
            POOL_TEMPLATE_LABEL: primary.template_fingerprint,
        }
        if alternates:
            pool_labels[POOL_ALTERNATES_LABEL] = ",".join(pool.id for pool in alternates)
            pool_labels[POOL_ALTERNATE_TEMPLATES_LABEL] = ",".join(pool.template_fingerprint for pool in alternates)
        required_labels = {**pool_labels, WORKER_COUNT_LABEL: str(policy.pods)}
        metadata.update(pool_labels)
        gang = ResourceGang(
            replicas=policy.pods,
            per_replica=primary.allocatable,
            required_topology=primary.topology,
        )
        provider = primary.provider
        region = primary.region if not alternates else None
        allowed_zones = ()

    # Environment carries only non-secret bootstrap coordinates and OS flags (such as
    # JAX/eJKernel compilation cache paths); the shared API key is fetched in memory at
    # boot over X-Eyvan-Workload-Token.
    bootstrap_env: dict[str, str] = {
        **_compilation_cache_defaults(engine),
        **engine.environment,
        "EYVAN_INFERENCE_DEPLOYMENT_ID": deployment.id,
        "EYVAN_INFERENCE_REVISION": str(deployment.revision),
        "EYVAN_INFERENCE_PORT": str(engine.port),
    }
    if engine.metrics_port is not None and engine.metrics_port != engine.port:
        bootstrap_env["EYVAN_INFERENCE_METRICS_PORT"] = str(engine.metrics_port)

    combined_deps: list[str] = list(engine.dependencies)
    for dep in extra_dependencies:
        if dep and dep not in combined_deps:
            combined_deps.append(dep)

    return WorkloadDefinition(
        name=replica_name,
        execution=CommandExecution(command="python -m eyvan.worker.runtime.inference_bootstrap"),
        gang=gang,
        environment=bootstrap_env,
        secret_mounts=dict(engine.secret_mounts),
        dependencies=tuple(combined_deps),
        setup=setup,
        workspace=workspace,
        metadata=metadata,
        provider=provider,
        region=region,
        accelerator_type=policy.shape,
        capacity_class=policy.capacity_class,
        additional_capacity_classes=additional_classes,
        allowed_zones=allowed_zones,
        required_labels=required_labels,
        named_assets=(engine.model,),
        max_retries=0,
        max_failure_retries=0,
        max_preemption_retries=0,
    )


def can_view_inference_deployment(
    authorizer: Authorizer,
    principal: Principal,
    deployment: InferenceDeploymentRecord,
) -> bool:
    return (
        authorizer.allows(principal, Permission.READ, org_id=deployment.org_id, project_id=deployment.project_id)
        or authorizer.allows(principal, Permission.MANAGE_FLEET)
        or principal.subject == deployment.owner
    )


def can_manage_inference_deployment(
    authorizer: Authorizer,
    principal: Principal,
    deployment: InferenceDeploymentRecord,
) -> bool:
    if authorizer.allows(principal, Permission.MANAGE_FLEET):
        return True
    if authorizer.allows(
        principal, Permission.MANAGE_PROJECT, org_id=deployment.org_id, project_id=deployment.project_id
    ):
        return True
    if authorizer.allows(principal, Permission.OPERATE, org_id=deployment.org_id, project_id=deployment.project_id):
        return True
    return principal.subject == deployment.owner and authorizer.allows(
        principal, Permission.SUBMIT, org_id=deployment.org_id, project_id=deployment.project_id
    )


def inference_audit_event(
    *,
    actor: str,
    deployment: InferenceDeploymentRecord,
    action: str,
    previous_state: str | None = None,
    new_state: str | None = None,
    payload: tp.Mapping[str, tp.Any] | None = None,
) -> AuditEvent:
    """Emit an audit event for an inference deployment (never containing secret key bytes)."""

    body: dict[str, tp.Any] = {
        "slug": deployment.slug,
        "model": deployment.engine_spec.model,
        "engine": deployment.engine_spec.engine.value,
        "shape": deployment.capacity_policy.shape,
        "desired_replicas": deployment.desired_replicas,
        "revision": deployment.revision,
    }
    if payload:
        body.update(payload)
    return AuditEvent(
        id=_new_id("evt"),
        actor=actor,
        org_id=deployment.org_id,
        project_id=deployment.project_id,
        entity_type="inference_deployment",
        entity_id=deployment.id,
        action=action,
        previous_state=previous_state,
        new_state=new_state,
        payload=body,
    )


def replica_endpoint_for_metrics(
    replica: InferenceReplicaRecord,
    engine_spec: InferenceEngineSpec,
) -> str | None:
    """Resolve the metrics scrape URL for one replica."""

    if replica.metrics_url:
        return replica.metrics_url
    if not replica.endpoint_url:
        return None
    base = replica.endpoint_url.rstrip("/")
    if engine_spec.metrics_port is not None and engine_spec.metrics_port != engine_spec.port:
        # Swap port to dedicated Prometheus port (e.g. eSurgeMonitoringServer).
        scheme, _, rest = base.partition("://")
        host = rest.split("/", 1)[0].rsplit(":", 1)[0]
        return f"{scheme}://{host}:{engine_spec.metrics_port}{engine_spec.metrics_path}"
    return f"{base}{engine_spec.metrics_path}"


#: Providers whose cell agent endpoint legitimately lives on loopback alongside workers.
LOCAL_CELL_PROVIDERS = frozenset({"local", "fake", "sim", "inprocess"})


def is_loopback_host(host: str | None) -> bool:
    """Return whether ``host`` names a loopback address or localhost."""

    if not isinstance(host, str):
        return False
    cleaned = host.strip().lower().strip("[]")
    if not cleaned:
        return False
    if cleaned in {"localhost", "localhost.localdomain"}:
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def is_loopback_endpoint(url: str | None) -> bool:
    """Return whether ``url`` targets a loopback host."""

    if not isinstance(url, str) or not url.strip():
        return False
    return is_loopback_host(urlsplit(url).hostname)


def resolve_cell_head_ip(cell: CellRecord, *, observed_head_ip: str | None = None) -> str | None:
    """Resolve a cell's routable worker head IP without confusing a local cell agent with a cloud VM."""

    if isinstance(observed_head_ip, str) and observed_head_ip.strip():
        return observed_head_ip.strip()
    opt_ip = cell.provider_options.get("head_ip")
    if isinstance(opt_ip, str) and opt_ip.strip():
        return opt_ip.strip()
    if cell.endpoint:
        endpoint_host = urlsplit(cell.endpoint).hostname
        if endpoint_host and (
            not is_loopback_host(endpoint_host) or cell.provider.strip().lower() in LOCAL_CELL_PROVIDERS
        ):
            return endpoint_host.strip()
    return None
