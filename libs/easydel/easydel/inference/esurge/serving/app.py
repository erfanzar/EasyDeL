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

"""Per-host entry point for multi-host OpenAI-compatible eSurge serving."""

from __future__ import annotations

import contextlib
import inspect
import signal
import socket
import threading
import time
import typing as tp
from collections.abc import Iterator

from ._common import (
    cleanup_fronts,
    has_dp_only_mesh,
    init_replica_world,
    plan_replicas_on_mesh,
    restart_backoff,
    terminate_processes,
    zmq_distributed_section,
)
from .cluster import public_urls, resolve_bind_host, shared_coordination_token
from .config import EASYDEL_MESH_AXES, ServingConfig
from .keys import load_or_create_api_key

ENGINE_SECTIONS = frozenset({"runtime", "cache", "context", "workers", "parsing", "vision"})
WORKER_SHUTDOWN_WAIT_S = 20.0
FRONT_STABLE_S = 300.0
FRONT_MAX_BACKOFF_S = 60.0
FRONT_PROCESSES = 8
REPLICA_ATTACH_INTERVAL_S = 5.0
_PER_REPLICA_LIMITS = (("runtime", "max_num_seqs"), ("runtime", "max_num_batched_tokens"), ("cache", "max_cache_tokens"))


class ShutdownRequested(BaseException):
    """Raised in the main thread by SIGTERM so serving exits cleanly through engine ``close()``."""


@contextlib.contextmanager
def sigterm_raises() -> Iterator[None]:
    """Translate SIGTERM into :class:`ShutdownRequested` while active."""

    def _raise(signum: int, _frame: tp.Any) -> None:
        raise ShutdownRequested(signal.Signals(signum).name)

    previous = signal.signal(signal.SIGTERM, _raise)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _is_auto_pattern(pattern: str | None) -> bool:
    return pattern is None or (isinstance(pattern, str) and pattern.strip().lower() in {"", "auto"})


def build_loading_kwargs(
    config: ServingConfig, text_config: tp.Any | None, *, ed: tp.Any, sharding_axis_dims: tp.Sequence[int] | None = None
) -> dict[str, tp.Any]:
    """Build pretrained-loader keyword arguments for ``config.model``."""
    import jax.numpy as jnp

    model = config.model
    kwargs: dict[str, tp.Any] = {
        "dtype": jnp.dtype(model.dtype),
        "param_dtype": jnp.dtype(model.param_dtype),
        "sharding_axis_dims": model.sharding_axis_dims if sharding_axis_dims is None else tuple(sharding_axis_dims),
        "sharding_axis_names": EASYDEL_MESH_AXES,
        "auto_shard_model": True,
    }
    config_kwargs = dict(model.config_overrides)
    if model.attn_mechanism:
        config_kwargs["attn_mechanism"] = model.attn_mechanism
    if config_kwargs:
        kwargs["config_kwargs"] = config_kwargs
    if model.quantization is not None:
        pattern = model.quantization.pattern
        if _is_auto_pattern(pattern):
            default = getattr(text_config, "default_quantization_pattern", None)
            if default is None:
                raise ValueError(
                    f"{type(text_config).__name__} has no default_quantization_pattern; set model.quantization.pattern"
                )
            pattern = default(model.quantization.dtype)
        kwargs["quantization_config"] = ed.QuantizationConfig(dtype=model.quantization.dtype, pattern=pattern)
        kwargs["apply_quantization"] = True
    return kwargs


def build_engine_sections(
    config: ServingConfig,
    *,
    world_size: int,
    token: str | None,
    control_bind_host: str | None,
    enable_request_plane: bool = False,
) -> dict[str, tp.Any]:
    """Build per-section eSurge kwargs, adding ZMQ ``distributed`` for multi-host or replica serving."""
    if unknown := sorted(set(config.esurge) - ENGINE_SECTIONS):
        raise ValueError(f"`esurge` has unknown sections {unknown}; allowed: {sorted(ENGINE_SECTIONS)}")
    sections = {name: dict(value or {}) for name, value in config.esurge.items()}
    if world_size > 1 or enable_request_plane:
        if not token or not control_bind_host:
            raise ValueError(
                "a multi-host world or request-plane replica needs a coordination token and a control bind host"
            )
        sections["distributed"] = zmq_distributed_section(
            token, config.coordination.control_port, control_bind_host, config.coordination.heartbeat_timeout_s
        )
    return sections


def per_replica_sections(sections: dict[str, tp.Any], replicas: int) -> dict[str, tp.Any]:
    """Split launch-wide engine limits evenly (ceil) across ``replicas`` independent engines."""
    out = {name: dict(value) for name, value in sections.items()}
    share = lambda v: max(1, -(-int(v) // replicas))  # noqa: E731
    for section, key in _PER_REPLICA_LIMITS:
        if out.get(section, {}).get(key) is not None:
            out[section][key] = share(out[section][key])
    if buckets := out.get("runtime", {}).get("max_num_seq_buckets"):
        out["runtime"]["max_num_seq_buckets"] = sorted({share(b) for b in buckets})
    return out


def replica_dims(config: ServingConfig) -> tuple[int, ...]:
    """Return ``config.model.sharding_axis_dims`` with ``dp`` collapsed to ``1``."""
    dims = [int(v) for v in config.model.sharding_axis_dims]
    dims[EASYDEL_MESH_AXES.index("dp")] = 1
    return tuple(dims)


def _log(rank: int, message: str) -> None:
    print(f"[esurge-serving rank={rank}] {message}", flush=True)


def serve(config: ServingConfig, plan: tp.Any | None = None) -> None:
    """Join the slice, build the eSurge engine, and serve HTTP (leader) or replay steps (workers)."""
    with sigterm_raises():
        try:
            _serve(config, plan)
        except ShutdownRequested as exc:
            print(f"[esurge-serving] stopped by {exc}", flush=True)


def _split_into_replicas(config: ServingConfig, rank: int, token: str | None, ed: tp.Any) -> None:
    dims = tuple(int(v) for v in config.model.sharding_axis_dims)
    if not has_dp_only_mesh(dims, EASYDEL_MESH_AXES) or not token:
        return
    import jax
    from jax.experimental import multihost_utils

    from .replicas import reexec_into_replica

    if jax.default_backend() != "tpu":
        return
    planned = plan_replicas_on_mesh(
        dims,
        EASYDEL_MESH_AXES,
        address=resolve_bind_host("internal"),
        port=int(config.coordination.control_port) + 1,
        timeout_s=float(config.coordination.token_timeout_s),
        ed=ed,
    )
    if planned is None:
        _log(rank, "dp slices are not separate host boxes; keeping one rank-major engine over the whole mesh")
        return
    plan, env = planned
    _log(
        rank,
        f"dp={plan.count}: re-executing into replica {plan.index} as worker {plan.rank}/{plan.num_processes} "
        f"(topology {env['TPU_TOPOLOGY']}, coordinator {plan.coordinator})",
    )
    multihost_utils.sync_global_devices("easydel-esurge-serving-replica-split")
    jax.distributed.shutdown()
    reexec_into_replica(plan, env, token)


def _terminate_fronts(fronts: tp.Mapping[int, tp.Any], *, timeout_s: float = 10.0) -> None:
    terminate_processes(fronts.values(), timeout_s=timeout_s)


def _supervise_replica_leader(
    config: ServingConfig, plan: tp.Any, engine: tp.Any, rank: int, control_host: str | None, token: str | None
) -> tuple[tp.Any, str, dict[int, tp.Any], bool]:
    """Run the replica-leader loop, spawning and supervising fronts on replica 0."""
    _log(rank, f"replica {plan.index} leader serving its request plane on {control_host}")
    dashboard, front_socket_dir, fronts = None, "", {}
    started_at: dict[int, float] = {}
    restarts: dict[int, int] = {}
    due: dict[int, float] = {}
    front_plan, spawn_fn, clear_row = plan, None, None
    try:
        if plan.spawns_front:
            import dataclasses

            from easydel.inference.esurge.distributed.routed_engine import clear_shared_inflight_row

            from .dashboard import create_front_socket_dir
            from .replicas import spawn_front

            spawn_fn, clear_row = spawn_front, clear_shared_inflight_row
            front_socket_dir = create_front_socket_dir()
            front_plan = dataclasses.replace(plan, front_socket_dir=front_socket_dir)
            for idx in range(FRONT_PROCESSES):
                fronts[idx] = spawn_fn(front_plan, str(token), index=idx)
                started_at[idx], restarts[idx] = time.monotonic(), 0
            _log(
                rank,
                f"started {len(fronts)} fronts (pids {[f.pid for f in fronts.values()]}) for the OpenAI endpoint over {plan.count} replicas",
            )
            dashboard = start_dashboard(config, resolve_bind_host(config.server.host), rank)
        while getattr(engine, "alive", True):
            now = time.monotonic()
            for idx, front in list(fronts.items()):
                if front is None:
                    if now >= due[idx] and spawn_fn is not None:
                        fronts[idx] = spawn_fn(front_plan, str(token), index=idx)
                        started_at[idx] = time.monotonic()
                        _log(rank, f"restarted front {idx} (pid {fronts[idx].pid})")
                    continue
                if front.poll() is None:
                    continue
                lived = now - started_at[idx]
                restarts[idx], wait = restart_backoff(
                    lived, restarts[idx], stable_s=FRONT_STABLE_S, max_backoff_s=FRONT_MAX_BACKOFF_S
                )
                _log(
                    rank,
                    f"front {idx} (pid {front.pid}) exited with code {front.returncode} after {lived:.0f}s; restarting it in {wait:.0f}s",
                )
                if front_socket_dir and clear_row is not None:
                    clear_row(front_socket_dir, idx, FRONT_PROCESSES, expected_pid=front.pid)
                fronts[idx], due[idx] = None, now + wait
            time.sleep(1.0)
    except BaseException:
        cleanup_fronts(dashboard, fronts, front_socket_dir)
        raise

    if front_socket_dir and clear_row is not None:
        for idx, front in list(fronts.items()):
            if front is not None and front.poll() is not None:
                clear_row(front_socket_dir, idx, FRONT_PROCESSES, expected_pid=front.pid)
                fronts[idx] = None
    keep_alive = any(f is not None and f.poll() is None for f in fronts.values())
    suffix = "leaving running fronts up to serve remaining replicas" if keep_alive else "exiting leader loop"
    _log(rank, f"replica {plan.index} engine is no longer alive; {suffix}")
    return dashboard, front_socket_dir, fronts, keep_alive


def _serve(config: ServingConfig, plan: tp.Any | None = None) -> None:
    if plan is not None and plan.is_front:
        _serve_front(config, plan)
        return
    started = time.monotonic()
    import jax

    if plan is not None:
        init_replica_world(plan, config.coordination.token_timeout_s)

    import easydel as ed
    from easydel.utils.compilation_cache import cache_namespace, configure_compilation_cache

    configure_compilation_cache(cache_namespace(config.model.checkpoint), explicit=config.compilation_cache_dir)
    world_size, rank = int(jax.process_count()), int(jax.process_index())
    is_leader = rank == 0
    tag = "" if plan is None else f" (dp replica {plan.index} of {plan.count})"
    _log(rank, f"joined world of {world_size} processes{tag}; easydel {ed.__version__} from {ed.__file__}")

    token = control_host = None
    if plan is not None:
        token, control_host = plan.read_token(), resolve_bind_host(config.coordination.bind_host)
    elif world_size > 1:
        token = shared_coordination_token(
            config.coordination.control_port, is_leader=is_leader, timeout_s=config.coordination.token_timeout_s
        )
        control_host = resolve_bind_host(config.coordination.bind_host)
        _split_into_replicas(config, rank, token, ed)

    if (is_leader if plan is None else (plan.spawns_front and is_leader)) and config.server.profiler_port is not None:
        jax.profiler.start_server(config.server.profiler_port)
        _log(rank, f"JAX profiler server on port {config.server.profiler_port}")

    text_config = (
        ed.AutoEasyDeLConfig.from_pretrained(config.model.checkpoint).get_text_config()
        if config.model.quantization is not None and _is_auto_pattern(config.model.quantization.pattern)
        else None
    )
    sections = build_engine_sections(
        config,
        world_size=world_size,
        token=token,
        control_bind_host=control_host,
        enable_request_plane=(plan is not None),
    )
    loading = build_loading_kwargs(
        config, text_config, ed=ed, sharding_axis_dims=None if plan is None else replica_dims(config)
    )
    if plan is not None:
        sections = per_replica_sections(sections, plan.count)
    engine = ed.eSurge(
        model=config.model.checkpoint, processor=config.model.tokenizer_source, loading_kwargs=loading, **sections
    )
    _log(rank, f"engine ready in {time.monotonic() - started:.1f}s (leader={engine.is_coordination_leader})")
    if plan is not None and engine.is_coordination_leader:
        if table := getattr(getattr(engine, "runner", None), "step_time_table", None):
            _log(
                rank,
                f"replica {plan.index} model-step ms per token bucket: { {t: round(ms, 3) for t, ms in table.items()} }",
            )

    dashboard, front_socket_dir, fronts, keep_alive = None, "", {}, False
    try:
        if plan is not None and engine.is_coordination_leader:
            dashboard, front_socket_dir, fronts, keep_alive = _supervise_replica_leader(
                config, plan, engine, rank, control_host, token
            )
            return
        if not engine.is_coordination_leader:
            try:
                engine.wait_for_shutdown()
            except ShutdownRequested:
                _log(rank, f"SIGTERM; waiting up to {WORKER_SHUTDOWN_WAIT_S:.0f}s for the leader's shutdown")
                engine.wait_for_shutdown(timeout=WORKER_SHUTDOWN_WAIT_S)
                raise
            _log(rank, "leader shut the world down")
            return
        _serve_http(config, engine, rank, ed)
    finally:
        cleanup_fronts(dashboard, fronts, front_socket_dir, keep_fronts_alive=keep_alive)
        engine.close()


def _serve_front(config: ServingConfig, plan: tp.Any) -> None:
    import easydel as ed

    token, tag = plan.read_token(), f"front {plan.front_index}"
    _log(0, f"{tag} of {plan.count} dp replicas (host-only); easydel {ed.__version__} from {ed.__file__}")

    def _router_factory(
        members: list[tp.Any], *, planned_members: int | None = None, member_ids: tp.Sequence[int] | None = None
    ):
        from easydel.inference.esurge.distributed.routed_engine import RoutedEngine

        return RoutedEngine(
            members,
            planned_members=planned_members,
            member_ids=member_ids,
            tie_breaker_offset=int(plan.front_index),
            shared_inflight_dir=plan.front_socket_dir or None,
            front_index=int(plan.front_index),
            front_count=FRONT_PROCESSES,
        )

    attacher = ReplicaAttacher(
        replica_candidates(plan),
        connect=_replica_connector(config, token),
        log=lambda m: _log(0, f"{tag}: {m}"),
        router_factory=_router_factory,
    )
    routed = None
    try:
        routed = attacher.wait_for_first()
        attacher.start()
        _serve_http(config, routed, 0, ed, front=(plan.front_index, FRONT_PROCESSES, plan.front_socket_dir))
    finally:
        attacher.stop()
        if (router := routed or attacher.router) is not None:
            router.close()


def replica_candidates(plan: tp.Any) -> tuple[tuple[str, ...], ...]:
    """Return candidate leader hosts per replica index (planned rank 0 first)."""
    return tuple(tuple(h) for h in plan.hosts) if plan.hosts else tuple((leader,) for leader in plan.leaders)


def port_open(addr: str, port: int, timeout_s: float = 1.0) -> bool:
    """Return ``True`` if ``addr:port`` accepts a TCP connection within ``timeout_s``."""
    try:
        with socket.create_connection((addr, int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


def _checkpoint_model_type(checkpoint: str | None) -> str | None:
    if not checkpoint:
        return None
    try:
        import easydel as ed

        return getattr(ed.AutoEasyDeLConfig.from_pretrained(checkpoint).get_text_config(), "model_type", None)
    except Exception as exc:
        _log(0, f"could not read the checkpoint's model_type for parser auto-detection: {exc!r}")
        return None


def make_replica_connector(
    *,
    control_port: int,
    token: str,
    tokenizer_source: str | None,
    tool_parser: str | None = None,
    reasoning_parser: str | None = None,
    model_type: str | None = None,
    connect_timeout_s: float = 10.0,
) -> tp.Callable[[str], tp.Any]:
    """Build a request-plane connector with TCP pre-check and parser forwarding."""
    from easydel.inference.esurge.distributed.remote_engine import RemoteEngineHandle
    from easydel.inference.esurge.distributed.request_plane import RequestPlaneUnavailable

    port = int(control_port)

    def connect(addr: str) -> tp.Any:
        if not port_open(addr, port):
            raise RequestPlaneUnavailable(f"nothing listening on {addr}:{port}")
        return RemoteEngineHandle(
            addr,
            port,
            auth_token=str(token),
            tokenizer_source=tokenizer_source,
            connect_timeout_s=float(connect_timeout_s),
            tool_parser=tool_parser,
            reasoning_parser=reasoning_parser,
            model_type=model_type,
        )

    return connect


def elarge_replica_connector(
    cfg: tp.Mapping[str, tp.Any], *, control_port: int, token: str
) -> tp.Callable[[str], tp.Any]:
    """Build a request-plane connector for an eLarge ``build_esurge(cfg)`` DP-replica launch."""
    from easydel.infra.elarge.builders import normalize_esurge_sections

    model = cfg.get("model") or {}
    checkpoint = model.get("name_or_path")
    parsing = dict(normalize_esurge_sections(cfg.get("esurge")).get("parsing") or {})
    return make_replica_connector(
        control_port=control_port,
        token=token,
        tokenizer_source=model.get("tokenizer") or checkpoint,
        tool_parser=parsing.get("tool_parser"),
        reasoning_parser=parsing.get("reasoning_parser"),
        model_type=model.get("model_type") or _checkpoint_model_type(checkpoint),
    )


def _replica_connector(config: ServingConfig, token: str) -> tp.Callable[[str], tp.Any]:
    parsing = dict(config.esurge.get("parsing") or {})
    return make_replica_connector(
        control_port=config.coordination.control_port,
        token=token,
        tokenizer_source=config.model.tokenizer_source,
        tool_parser=parsing.get("tool_parser"),
        reasoning_parser=parsing.get("reasoning_parser"),
        model_type=_checkpoint_model_type(config.model.checkpoint),
    )


def _accepts_kwarg(fn: tp.Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        or (p.name == name and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY))
        for p in params
    )


class ReplicaAttacher:
    """Attach available DP replica leaders to a ``RoutedEngine`` and re-attach returning replicas."""

    def __init__(
        self,
        leaders: tp.Sequence[str | tp.Sequence[str]],
        *,
        connect: tp.Callable[[str], tp.Any],
        log: tp.Callable[[str], None],
        interval_s: float = REPLICA_ATTACH_INTERVAL_S,
        router_factory: tp.Callable[..., tp.Any] | None = None,
    ) -> None:
        self.candidates = tuple((e,) if isinstance(e, str) else tuple(e) for e in leaders)
        self.leaders = [c[0] for c in self.candidates]
        self._router_factory, self._connect, self._log = router_factory, connect, log
        self._interval_s = float(interval_s)
        self._slots: dict[int, int] = {}
        self.router: tp.Any | None = None
        self._stop, self._state_lock, self._thread = threading.Event(), threading.Lock(), None

    @staticmethod
    def _close_handle(handle: tp.Any) -> None:
        if (close := getattr(handle, "close", None)) is not None:
            with contextlib.suppress(Exception):
                close()

    def _try(self, index: int) -> tp.Any | None:
        from easydel.inference.esurge.distributed.request_plane import RequestPlaneError, RequestPlaneUnavailable

        for addr in self.candidates[index]:
            if self._stop.is_set():
                return None
            try:
                handle = self._connect(addr)
            except RequestPlaneUnavailable:
                continue
            except RequestPlaneError as exc:
                self._log(f"replica {index} at {addr} refused: {exc}")
                continue
            if self._stop.is_set():
                self._close_handle(handle)
                return None
            self.leaders[index] = addr
            return handle
        return None

    def _install_member_locked(self, index: int, slot: int | None, old: tp.Any, handle: tp.Any) -> tp.Any | None:
        from easydel.inference.esurge.distributed.routed_engine import RoutedEngine

        owned_by_router, created_router = False, None
        try:
            if self.router is None:
                factory = self._router_factory or RoutedEngine
                if _accepts_kwarg(factory, "member_ids"):
                    router = factory([handle], planned_members=len(self.leaders), member_ids=[index])
                else:
                    router = factory([handle], planned_members=len(self.leaders))
                    created_router, owned_by_router = router, True
                    if hasattr(router, "set_member_id"):
                        router.set_member_id(0, index)
                self.router, self._slots[index] = router, 0
                return None
            if slot is None:
                if _accepts_kwarg(self.router.add_member, "member_id"):
                    new_slot = self.router.add_member(handle, member_id=index)
                else:
                    new_slot = self.router.add_member(handle)
                    owned_by_router, self._slots[index] = True, new_slot
                    if hasattr(self.router, "set_member_id"):
                        self.router.set_member_id(new_slot, index)
                self._slots[index] = new_slot
                return None
            self.router.replace_member(slot, handle)
            return old
        except BaseException:
            if created_router is not None:
                self._close_handle(created_router if getattr(created_router, "close", None) is not None else handle)
            elif not owned_by_router:
                self._close_handle(handle)
            raise

    def attach_round(self) -> int:
        """Probe every unattached or dead replica once and return the number attached."""
        attached = 0
        for index in range(len(self.leaders)):
            if self._stop.is_set():
                break
            slot = self._slots.get(index)
            old = None if slot is None or self.router is None else self.router.members[slot]
            if old is not None and getattr(old, "alive", True):
                continue
            if (handle := self._try(index)) is None:
                continue
            with self._state_lock:
                to_close = handle if self._stop.is_set() else self._install_member_locked(index, slot, old, handle)
            if to_close is handle:
                self._close_handle(handle)
                break
            if to_close is not None:
                self._close_handle(to_close)
            attached += 1
            verb = "re-attached" if old is not None else "attached"
            self._log(f"replica {index} {verb} at {self.leaders[index]} ({len(self._slots)}/{len(self.leaders)})")
        return attached

    def wait_for_first(self) -> tp.Any:
        """Block until at least one replica attaches and return the router."""
        started = last_note = time.monotonic()
        while self.router is None:
            self.attach_round()
            if self.router is None:
                if time.monotonic() - last_note > 60.0:
                    self._log(f"no replica up yet after {time.monotonic() - started:.0f}s; still waiting")
                    last_note = time.monotonic()
                time.sleep(self._interval_s)
        return self.router

    def start(self) -> None:
        """Start the background attach loop."""

        def _loop() -> None:
            while not self._stop.wait(self._interval_s):
                try:
                    self.attach_round()
                except Exception as exc:
                    self._log(f"replica attach round failed: {exc!r}")

        self._thread = threading.Thread(target=_loop, name="esurge-replica-attacher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Signal shutdown and join the background attach thread."""
        with self._state_lock:
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30.0)


def reuse_port_socket(host: str, port: int) -> socket.socket:
    """Create a listening TCP socket on ``host:port`` with ``SO_REUSEADDR`` and ``SO_REUSEPORT``."""
    sock = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        sock.bind((host, int(port)))
        sock.listen(2048)
        return sock
    except BaseException:
        sock.close()
        raise


def _serve_http(
    config: ServingConfig, engine: tp.Any, rank: int, ed: tp.Any, *, front: tuple[int, int, str] | None = None
) -> None:
    key, created = load_or_create_api_key(config.server.api_key_path)
    name = config.model.served_name or engine.esurge_name
    server = ed.eSurgeApiServer(
        {name: engine},
        require_api_key=True,
        enable_persistence=False,
        enable_cors=False,
        max_concurrent_generations=config.server.max_concurrent_generations,
    )
    metadata = server.auth_manager.create_api_key(raw_key=key, name=config.server.key_name, created_by="serving")
    host = resolve_bind_host(config.server.host)
    _log(
        rank,
        f"READY model={name} key_id={metadata.key_id} key_file={config.server.api_key_path} "
        f"({'created' if created else 'existing'}) urls={public_urls(host, config.server.port)}",
    )
    if front is None:
        dashboard = start_dashboard(config, host, rank)
        try:
            server.run(host=host, port=config.server.port, workers=1, log_level=config.server.log_level, reload=False)
        finally:
            if dashboard is not None:
                dashboard.stop()
        return

    import asyncio

    import uvicorn

    from easydel.inference.esurge.metrics import get_metrics_collector
    from easydel.inference.esurge.server.api_server import _METRICS_WINDOW_S
    from easydel.inference.inference_engine_interface import TIMEOUT_KEEP_ALIVE

    from .dashboard import FrontMetricsMiddleware, bind_unix_socket, front_socket_path

    index, count, socket_dir = front
    listeners: list[tp.Any] = []
    try:
        listeners.append(reuse_port_socket(host, config.server.port))
        if socket_dir:
            own_socket = front_socket_path(socket_dir, index)
            listeners.append(bind_unix_socket(own_socket))
            peers = [front_socket_path(socket_dir, i) for i in range(count)]
        else:
            _log(0, f"front {index}: no private socket directory in the plan; /metrics covers this front only")
            own_socket, peers = "", []
        engine_name = engine.esurge_name

        def request_rows(_served_name: str) -> list[dict]:
            collector = get_metrics_collector()
            return [] if collector is None else collector.request_rows(engine_name, window_seconds=_METRICS_WINDOW_S)

        app = FrontMetricsMiddleware(
            server.app,
            own_socket=own_socket,
            sockets=peers,
            local_metrics=server.metrics_payload,
            request_rows=request_rows,
            window_seconds=_METRICS_WINDOW_S,
        )
        with contextlib.suppress(ImportError):
            import uvloop

            asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
        uvicorn.Server(
            uvicorn.Config(
                app,
                log_level=config.server.log_level,
                timeout_keep_alive=TIMEOUT_KEEP_ALIVE,
                server_header=False,
                date_header=True,
            )
        ).run(sockets=listeners)
    finally:
        for listener in listeners:
            with contextlib.suppress(OSError):
                listener.close()


def start_dashboard(config: ServingConfig, host: str, rank: int) -> tp.Any:
    """Start the dashboard supervisor unless ``server.dashboard`` is false."""
    if not config.server.dashboard:
        return None
    from .dashboard import DashboardSupervisor

    return DashboardSupervisor(
        host=host, port=config.server.dashboard_port, endpoint_port=config.server.port, log=lambda m: _log(rank, m)
    ).start()
