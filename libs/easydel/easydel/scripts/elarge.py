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

"""Unified YAML-driven runner for :class:`easydel.infra.eLargeModel` (train/eval/serve)."""

from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import json
import os
import pprint
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from eformer.aparser import DataClassArgumentParser
from eformer.loggings import get_logger

logger = get_logger("eLargeScript")
_DP_ROUTER_CHILD: ContextVar[bool] = ContextVar("_DP_ROUTER_CHILD", default=False)


@dataclass
class ElargeArgs:
    """CLI arguments for the eLargeModel YAML runner."""

    config: str | None = field(default=None, metadata={"help": "Path to YAML config.", "aliases": ["-c"]})
    dry_run: bool = field(default=False, metadata={"help": "Parse and print config/actions, then exit."})
    dp_router_child: bool = field(default=False, metadata={"help": argparse.SUPPRESS})


def _load_yaml(path: str) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("PyYAML is required for `python -m easydel.scripts.elarge` (`pip install pyyaml`).") from exc
    with open(path, encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise SystemExit(f"YAML root must be a mapping/dict, got {type(loaded).__name__}.")
    return loaded


def _extract_config_and_actions(doc: dict[str, Any]) -> tuple[dict[str, Any], list[Any]]:
    if (actions := doc.get("actions")) is None:
        raise SystemExit("Config YAML must contain an `actions:` list.")
    config = next((doc[k] for k in ("config", "elarge_model", "elm") if k in doc), None)
    if config is None:
        config = {k: v for k, v in doc.items() if k != "actions"}
    if not isinstance(config, dict):
        raise SystemExit(f"`config` must be a mapping/dict, got {type(config).__name__}.")
    if isinstance(actions, list):
        return config, actions
    if isinstance(actions, str | dict):
        return config, [actions]
    raise SystemExit(f"`actions` must be a list (or a single action), got {type(actions).__name__}.")


def _parse_action(item: Any) -> tuple[str, Any | None]:
    if isinstance(item, str):
        return item, None
    if isinstance(item, dict):
        if len(item) == 1:
            name, value = next(iter(item.items()))
            if not isinstance(name, str):
                raise SystemExit("Action name must be a string.")
            return name, value
        none_keys = [k for k, v in item.items() if v is None]
        if len(none_keys) == 1 and isinstance(none_keys[0], str):
            name = none_keys[0]
            return name, {k: v for k, v in item.items() if k != name} or None
        raise SystemExit("Action mappings must have one key (e.g. `{eval: {...}}`); indent params under the action key.")
    raise SystemExit(f"Invalid action item type: {type(item).__name__}.")


def _joined_world() -> tuple[int, int]:
    """Return ``(process_count, process_index)`` of the joined ``jax.distributed`` world without starting a backend."""
    import jax
    from jax._src import xla_bridge
    from jax._src.distributed import global_state

    if xla_bridge.backends_are_initialized():
        return int(jax.process_count()), int(jax.process_index())
    if global_state.client is None:
        return 1, 0
    return int(global_state.num_processes or 1), int(global_state.process_id or 0)


def _require_mapping(value: Any, *, ctx: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SystemExit(f"{ctx} must be a mapping/dict, got {type(value).__name__}.")
    return value


def _require_str(value: Any, *, ctx: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SystemExit(f"{ctx} must be a non-empty string.")
    return value


def _coerce_int(value: Any, *, ctx: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"{ctx} must be an int.") from exc


def _is_str_list(val: Any) -> bool:
    return isinstance(val, list) and all(isinstance(x, str) for x in val)


_VALIDATORS: dict[str, tuple[Callable[[Any], bool], str]] = {
    "str": (lambda v: isinstance(v, str), "must be a string if provided."),
    "int": (lambda v: isinstance(v, int) and not isinstance(v, bool), "must be an int if provided."),
    "bool": (lambda v: isinstance(v, bool), "must be a bool if provided."),
    "str_list": (_is_str_list, "must be a list of strings if provided."),
    "str_list_or_null": (_is_str_list, "must be a list of strings (or null)."),
}


def _validate_params(params: dict[str, Any], schema: dict[str, str], ctx: str) -> None:
    """Validate optional typed keys in ``params`` against ``schema``."""
    for key, kind in schema.items():
        if (val := params.get(key)) is not None:
            check, msg = _VALIDATORS[kind]
            if not check(val):
                raise SystemExit(f"`{ctx}.{key}` {msg}")


def _plan_replica_tpu_envs(count: int) -> list[dict[str, str]]:
    """Carve this host's TPU chips lock-free into per-replica visibility environment dicts."""
    num_chips = len(glob.glob("/dev/accel*")) or (len(glob.glob("/dev/vfio/*")) - int(bool(glob.glob("/dev/vfio/vfio"))))
    if num_chips <= 0:
        return [{} for _ in range(count)]
    if num_chips % count != 0:
        raise SystemExit(f"`serve.replicas.count={count}` must divide the host's {num_chips} TPU chips evenly.")
    chips = num_chips // count
    if (bounds := {1: "1,1,1", 2: "1,2,1", 4: "2,2,1"}.get(chips)) is None:
        raise SystemExit(f"Unsupported chips-per-replica={chips}; single-host splits support 1, 2, or 4 chips.")
    return [
        {
            "TPU_VISIBLE_CHIPS": ",".join(map(str, range(i * chips, (i + 1) * chips))),
            "TPU_CHIPS_PER_HOST_BOUNDS": bounds,
            "TPU_HOST_BOUNDS": "1,1,1",
        }
        for i in range(count)
    ]


def _stop_replicas(procs: list[Any], open_logs: list[Any]) -> None:
    """Terminate spawned replica processes and close their log files."""
    try:
        for proc in procs:
            with contextlib.suppress(OSError):
                proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                proc.wait()
    finally:
        for log_file in open_logs:
            log_file.close()


def _reexec_cpu_router() -> None:
    import fcntl

    for fd_name in os.listdir("/proc/self/fd"):
        with contextlib.suppress(OSError, ValueError):
            if (fd := int(fd_name)) > 2:
                fcntl.fcntl(fd, fcntl.F_SETFD, fcntl.fcntl(fd, fcntl.F_GETFD) | fcntl.FD_CLOEXEC)
    logger.info("Re-executing the DP-serve router CPU-pinned; replicas own the accelerator.")
    cmd = [sys.executable, "-m", "easydel.scripts.elarge", *sys.argv[1:], "--dp-router-child"]
    os.execve(sys.executable, cmd, {**os.environ, "JAX_PLATFORMS": "cpu", "ENABLE_DISTRIBUTED_INIT": "0"})


def _derive_auth_token(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _spawn_replicas(
    config_dict: dict[str, Any], replicas_params: dict[str, Any], count: int, auth_token: str
) -> tuple[list[tuple[str, int]], list[subprocess.Popen], list[str], list[Any]]:
    import yaml

    workdir = str(replicas_params.get("workdir") or tempfile.mkdtemp(prefix="elarge-dp-serve-"))
    os.makedirs(workdir, exist_ok=True)
    base_port = int(replicas_params.get("base_control_port", 19700))
    chip_envs, platform_override = _plan_replica_tpu_envs(count), replicas_params.get("platform")
    targets, procs, log_paths, open_logs = [], [], [], []
    try:
        for idx in range(count):
            port = base_port + idx
            action = {"serve_replica": {"control_port": port, "auth_token": auth_token, "bind_host": "127.0.0.1"}}
            overlay = os.path.join(workdir, f"replica_{idx}.yaml")
            with open(overlay, "w", encoding="utf-8") as handle:
                yaml.safe_dump({"config": config_dict, "actions": [action]}, handle, sort_keys=False)
            env = {**os.environ, **chip_envs[idx], "ENABLE_DISTRIBUTED_INIT": "0"}
            env.pop("JAX_PLATFORMS", None)
            if platform_override:
                env["JAX_PLATFORMS"] = str(platform_override)
            log_path = os.path.join(workdir, f"replica_{idx}.log")
            log_file = open(log_path, "w")
            log_paths.append(log_path)
            open_logs.append(log_file)
            cmd = [sys.executable, "-m", "easydel.scripts.elarge", "--config", overlay]
            procs.append(subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT))
            targets.append(("127.0.0.1", port))
    except BaseException:
        _stop_replicas(procs, open_logs)
        raise
    logger.info("Spawned %d replica processes (logs under %s); waiting for their request planes.", count, workdir)
    return targets, procs, log_paths, open_logs


def _parse_endpoints(endpoints: Any) -> list[tuple[str, int]]:
    targets: list[tuple[str, int]] = []
    for entry in map(str, endpoints):
        addr, _, entry_port = entry.rpartition(":")
        if not addr or not entry_port.isdigit():
            raise SystemExit(f"`serve.replicas.endpoints` entries must be 'host:port', got {entry!r}.")
        targets.append((addr, int(entry_port)))
    return targets


def _serve_replicated(
    *,
    elm: Any,
    replicas_params: dict[str, Any],
    server_kwargs: dict[str, Any],
    host: str,
    port: int,
    log_level: str,
    ssl_keyfile: str | None,
    ssl_certfile: str | None,
) -> None:
    """Serve N independent engine replicas (spawned or externally attached) behind one routed API server."""
    if not _DP_ROUTER_CHILD.get():
        _reexec_cpu_router()
    try:
        import yaml  # noqa: F401
    except ImportError as exc:
        raise SystemExit("PyYAML is required for `serve.replicas`.") from exc

    endpoints = replicas_params.get("endpoints")
    config_dict = json.loads(json.dumps(elm.to_dict(), default=str))
    sharding = config_dict.get("sharding") or {}
    axis_names, axis_dims = list(sharding.get("axis_names") or ()), list(sharding.get("axis_dims") or ())
    has_dp = "dp" in axis_names and len(axis_dims) == len(axis_names)
    dp_size = int(axis_dims[axis_names.index("dp")]) if has_dp else 1

    if (explicit := replicas_params.get("count")) is not None:
        count = int(explicit)
    elif endpoints or dp_size > 1:
        count = len(endpoints) if endpoints else dp_size
    else:
        raise SystemExit("`serve.replicas` needs a count: set mesh `dp` > 1, `serve.replicas.count`, or `endpoints`.")
    if not endpoints and count < 2:
        raise SystemExit(f"`serve.replicas` resolved count={count}; need >= 2 replicas (or `endpoints`).")
    if has_dp:
        axis_dims[axis_names.index("dp")] = 1
        config_dict["sharding"] = {**sharding, "axis_dims": axis_dims}

    ready_timeout_s = float(replicas_params.get("ready_timeout_s", 1800.0))
    auth_token = replicas_params.get("auth_token") or _derive_auth_token(elm.to_dict())
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

    procs, log_paths, open_logs = [], [], []
    if endpoints:
        targets = _parse_endpoints(endpoints)
    else:
        targets, procs, log_paths, open_logs = _spawn_replicas(config_dict, replicas_params, count, auth_token)

    handles: list[Any] = []
    try:
        from easydel.inference import eSurgeApiServer
        from easydel.inference.esurge.distributed.remote_engine import RemoteEngineHandle
        from easydel.inference.esurge.distributed.request_plane import RequestPlaneUnavailable
        from easydel.inference.esurge.distributed.routed_engine import RoutedEngine

        deadline, tok = time.time() + ready_timeout_s, replicas_params.get("tokenizer_source")
        for idx, (addr, cport) in enumerate(targets):
            while True:
                if procs and procs[idx].poll() is not None:
                    tail = ""
                    if log_paths:
                        with open(log_paths[idx], encoding="utf-8", errors="replace") as handle:
                            tail = handle.read()[-2000:]
                    raise SystemExit(f"Replica {idx} exited during startup (code {procs[idx].returncode}).\n{tail}")
                try:
                    handles.append(
                        RemoteEngineHandle(
                            addr, cport, auth_token=auth_token, tokenizer_source=tok, connect_timeout_s=10.0
                        )
                    )
                    logger.info("Replica %d ready at %s:%d.", idx, addr, cport)
                    break
                except RequestPlaneUnavailable:
                    if time.time() > deadline:
                        raise SystemExit(
                            f"Replica {idx} at {addr}:{cport} not ready within {ready_timeout_s}s."
                        ) from None
                    time.sleep(5.0)
                except Exception as exc:
                    raise SystemExit(f"Replica {idx} at {addr}:{cport} attach failed: {exc}") from exc

        logger.info("Routing across %d replicas; serving on %s:%d.", len(handles), host, port)
        eSurgeApiServer(RoutedEngine(handles), **server_kwargs).run(
            host=host,
            port=port,
            workers=1,
            log_level=log_level,
            ssl_keyfile=ssl_keyfile,
            ssl_certfile=ssl_certfile,
            reload=False,
        )
    finally:
        for handle in handles:
            with contextlib.suppress(Exception):
                handle.close()
        _stop_replicas(procs, open_logs)


_EVAL_STR = "output_path openai_url anthropic_url api_key served_model reasoning_effort agent output_dir eyvan_track_name eyvan_track_experiment eyvan_track_group eyvan_track_project eyvan_track_url eyvan_track_uri"
_EVAL_INT = "num_fewshot k max_tokens concurrency max_retries claude_max_output_tokens"
_EVAL_SCHEMA = {
    **dict.fromkeys(_EVAL_STR.split(), "str"),
    **dict.fromkeys(_EVAL_INT.split(), "int"),
    "use_eyvan_track": "bool",
    "eyvan_track_tags": "str_list",
}
_SERVE_SCHEMA = {"ssl_keyfile": "str", "ssl_certfile": "str", "admin_key": "str", "cors_origins": "str_list_or_null"}


def _act_export(method: str) -> Callable[[Any, Any | None], None]:
    def _handler(elm: Any, value: Any | None) -> None:
        if value is None:
            raise SystemExit(f"`{method}` requires a path (string) or `{{path: ...}}`.")
        ctx = f"`{method}.path`" if isinstance(value, dict) else f"`{method}` value"
        getattr(elm, method)(_require_str(value.get("path") if isinstance(value, dict) else value, ctx=ctx))

    return _handler


def _act_eval(elm: Any, value: Any | None) -> None:
    params = _require_mapping(value, ctx="`eval` action")
    if (tasks := params.get("tasks")) is None:
        raise SystemExit("`eval` action requires `tasks` (string or list of strings).")
    _validate_params(params, _EVAL_SCHEMA, "eval")
    overrides = {k: v for k, v in params.items() if k not in {"tasks", "num_fewshot", "output_path", "print_results"}}
    results = elm.eval(
        tasks=tasks, num_fewshot=params.get("num_fewshot"), output_path=params.get("output_path"), **overrides
    )
    if params.get("print_results", False):
        logger.info(json.dumps(results, indent=2, default=str))


def _act_serve_replica(elm: Any, value: Any | None) -> None:
    params = _require_mapping(value, ctx="`serve_replica` action")
    try:
        cport = int(params["control_port"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit("`serve_replica.control_port` (int) is required.") from exc
    auth, bind = (
        _require_str(params.get("auth_token"), ctx="`serve_replica.auth_token`"),
        str(params.get("bind_host", "0.0.0.0")),
    )
    elm.set_esurge(
        coordination="zmq",
        distributed_auth_token=auth,
        distributed_control_port=cport,
        distributed_control_bind_host=bind,
    )
    elm.validate()
    surge = elm.build_esurge()
    logger.info("Replica engine %r ready: request plane on %s:%d.", surge.esurge_name, bind, cport)
    threading.Event().wait()


def _migrate_deprecated_tool_parser(elm: Any, name: str) -> None:
    if name.lower() == "auto":
        return
    ecfg = elm.config.get("esurge", {})
    pcfg = ecfg.get("parsing", {}) if isinstance(ecfg, dict) else {}
    configured = pcfg.get("tool_parser", ecfg.get("tool_parser"))
    if configured is None:
        logger.warning("`serve.tool_parser_name=%s` is deprecated; migrating to `esurge.tool_parser`.", name)
        elm.set_esurge(tool_parser=name)
    elif str(configured).strip() != name:
        raise SystemExit(
            "`serve.tool_parser_name` is deprecated and disagrees with `esurge.tool_parser`. Keep only `esurge.tool_parser`."
        )
    else:
        logger.warning("`serve.tool_parser_name=%s` is deprecated and ignored; using `esurge.tool_parser`.", name)


def _act_serve(elm: Any, value: Any | None) -> None:
    params = {} if value is None else _require_mapping(value, ctx="`serve` action")
    host = _require_str(params.get("host", "0.0.0.0"), ctx="`serve.host`")
    port_int, workers_int = (
        _coerce_int(params.get("port", 11556), ctx="`serve.port`"),
        _coerce_int(params.get("workers", 1), ctx="`serve.workers`"),
    )
    if workers_int != 1:
        raise SystemExit("`serve.workers` must be 1 when serving an in-process eSurge engine.")
    log_level = _require_str(params.get("log_level", "info"), ctx="`serve.log_level`")
    if bool(params.get("reload", False)):
        raise SystemExit("`serve.reload` is not supported for in-process servers. Use `workers: 1` and restart.")
    _validate_params(params, _SERVE_SCHEMA, "serve")
    try:
        from easydel.inference import eSurgeApiServer
    except ImportError as exc:
        raise SystemExit("Serving requires `fastapi` and `uvicorn` to be installed in your environment.") from exc

    _migrate_deprecated_tool_parser(
        elm, _require_str(params.get("tool_parser_name", "auto"), ctx="`serve.tool_parser_name`").strip()
    )
    server_kwargs: dict[str, Any] = {
        "oai_like_processor": bool(params.get("oai_like_processor", True)),
        "enable_function_calling": bool(params.get("enable_function_calling", True)),
        "require_api_key": bool(params.get("require_api_key", False)),
        "admin_key": params.get("admin_key"),
        **({"enable_cors": bool(params["enable_cors"])} if "enable_cors" in params else {}),
        **({"cors_origins": params["cors_origins"]} if "cors_origins" in params else {}),
    }
    ssl_key, ssl_cert = params.get("ssl_keyfile"), params.get("ssl_certfile")
    run_kw = {"host": host, "port": port_int, "log_level": log_level, "ssl_keyfile": ssl_key, "ssl_certfile": ssl_cert}
    if "replicas" in params:
        rparams = _require_mapping(params["replicas"] or {}, ctx="`serve.replicas`")
        _serve_replicated(elm=elm, replicas_params=rparams, server_kwargs=server_kwargs, **run_kw)
        return

    elm.validate()
    import jax

    world_size, world_rank = _joined_world()
    if world_size > 1:
        esec = elm.config.get("esurge", {}) or {}
        dsec = esec.get("distributed", {}) if isinstance(esec, dict) else {}
        if str(dsec.get("coordination", "")) != "zmq":
            auth = dsec.get("distributed_auth_token") or _derive_auth_token(elm.config)
            elm.set_esurge(coordination="zmq", distributed_auth_token=auth)
            logger.info("Multi-process serve: zmq coordination enabled (%d processes, rank %d).", world_size, world_rank)

    surge = elm.build_esurge()
    if int(jax.process_count()) > 1 and int(jax.process_index()) != 0:
        logger.info("Worker rank %d: replaying leader steps; the API server runs on rank 0.", jax.process_index())
        if (replay_thread := getattr(surge, "_worker_replay_thread", None)) is None:
            raise SystemExit("Worker rank has no replay loop; set esurge.distributed.coordination='zmq' on every host.")
        replay_thread.join()
        return

    eSurgeApiServer(surge, **server_kwargs).run(workers=workers_int, reload=False, **run_kw)


_ACTION_HANDLERS: dict[str, Callable[[Any, Any | None], None]] = {
    "validate": lambda elm, _v: elm.validate(),
    "print": lambda elm, _v: logger.info(elm),
    "dump_config": lambda elm, _v: logger.info(pprint.pformat(elm.to_dict())),
    "to_json": _act_export("to_json"),
    "to_yaml": _act_export("to_yaml"),
    "train": lambda elm, _v: elm.train(),
    "eval": _act_eval,
    "serve_replica": _act_serve_replica,
    "serve": _act_serve,
}
_ACTION_ALIASES = dict(
    p.split(":")
    for p in "show:print print_config:dump_config config:dump_config save_json:to_json write_json:to_json save_yaml:to_yaml write_yaml:to_yaml server:serve".split()
)
_PASSIVE_CANONICAL_ACTIONS = frozenset({"print", "dump_config", "to_json", "to_yaml"})


def _canonical_action(name: str) -> str:
    key = name.strip().lower().replace("-", "_")
    return _ACTION_ALIASES.get(key, key)


def _run_action(elm: Any, name: str, value: Any | None) -> None:
    """Execute one named action on ``elm`` via the canonical dispatch table."""
    if (handler := _ACTION_HANDLERS.get(_canonical_action(name))) is None:
        raise SystemExit(f"Unknown action: {name!r}.")
    handler(elm, value)


def _resolve_attach_eval_model_name(raw_config: dict[str, Any], actions: list[Any]) -> str | None:
    """Return a placeholder model name when a YAML only runs attach-mode ``eval`` actions."""
    if isinstance(mcfg := raw_config.get("model"), dict) and mcfg.get("name_or_path"):
        return None
    esec = raw_config.get("eval") if isinstance(raw_config.get("eval"), dict) else {}
    sec_url, served = bool(esec.get("openai_url") or esec.get("anthropic_url")), esec.get("served_model")
    saw_attach = False
    for item in actions:
        act_name, act_val = _parse_action(item)
        if (canonical := _canonical_action(act_name)) in _PASSIVE_CANONICAL_ACTIONS:
            continue
        if (
            canonical != "eval"
            or not isinstance(act_val, dict)
            or not (sec_url or act_val.get("openai_url") or act_val.get("anthropic_url"))
        ):
            return None
        saw_attach = True
        if not served and isinstance(act_val.get("served_model"), str) and act_val["served_model"].strip():
            served = act_val["served_model"].strip()
    return (str(served) if served else "remote-endpoint") if saw_attach else None


def main(argv: list[str] | None = None) -> None:
    """Parse a YAML config file, construct ``eLargeModel``, and execute declared actions."""
    parser = DataClassArgumentParser(ElargeArgs, description="Unified YAML runner for easydel.infra.eLargeModel.")
    parser.add_argument("config_pos", nargs="?", help="Path to YAML config.")
    args, extra = parser.parse_args_into_dataclasses(args=argv, look_for_args_file=False)
    _DP_ROUTER_CHILD.set(bool(args.dp_router_child))
    if not (config_path := args.config or getattr(extra, "config_pos", None)):
        raise SystemExit("Missing config path. Provide `--config path.yaml` (or a positional path).")

    raw_config, actions = _extract_config_and_actions(_load_yaml(config_path))
    from easydel.infra import eLargeModel

    if (attach_model := _resolve_attach_eval_model_name(raw_config, actions)) is not None:
        mblock = dict(raw_config.get("model") or {}) if isinstance(raw_config.get("model"), dict) else {}
        mblock.setdefault("name_or_path", attach_model)
        elm = eLargeModel({**raw_config, "model": mblock})
    else:
        elm = eLargeModel.from_yaml(config_path)

    if args.dry_run:
        logger.info("actions:\n%s\n\nnormalized_config:\n%s", pprint.pformat(actions), pprint.pformat(elm.to_dict()))
        return
    for item in actions:
        _run_action(elm, *_parse_action(item))


if __name__ == "__main__":
    main()
