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

"""Typed YAML deployment configuration for multi-host eSurge OpenAI-compatible serving."""

from __future__ import annotations

import dataclasses
import math
import typing as tp
from collections.abc import Mapping
from pathlib import Path

import yaml

INTERNAL_ADDRESS = "internal"
EASYDEL_MESH_AXES = ("pp", "dp", "fsdp", "ep", "tp", "sp")


class ServingConfigError(ValueError):
    """Raised when a serving YAML does not describe a valid deployment."""


def _section(data: Mapping[str, tp.Any], name: str, cls: type) -> tp.Any:
    raw = data.get(name) or {}
    if not isinstance(raw, Mapping):
        raise ServingConfigError(f"`{name}` must be a mapping, got {type(raw).__name__}")
    fields = {f.name for f in dataclasses.fields(cls)}
    if unknown := sorted(set(raw) - fields):
        raise ServingConfigError(f"`{name}` has unknown keys {unknown}; allowed: {sorted(fields)}")
    try:
        return cls(**raw)
    except TypeError as exc:
        raise ServingConfigError(f"`{name}`: {exc}") from exc


def _port(value: tp.Any, what: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 65535:
        raise ServingConfigError(f"{what} must be an integer port in 1..65535, got {value!r}")
    return value


def _positive_finite_float(value: tp.Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ServingConfigError(f"{what} must be a positive number, got {value!r}")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise ServingConfigError(f"{what} must be finite and positive, got {value!r}")
    return parsed


@dataclasses.dataclass(frozen=True)
class QuantizationSpec:
    """Load-time quantization settings (``dtype`` and optional parameter-path ``pattern``)."""

    dtype: str
    pattern: str | None = None


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    """Model checkpoint, tokenizer, mesh sharding, dtypes, attention kernel, and quantization."""

    checkpoint: str
    tokenizer: str | None = None
    served_name: str | None = None
    sharding_axis_dims: tuple[int, ...] = (1, 1, -1, 1, 1, 1)
    dtype: str = "bfloat16"
    param_dtype: str = "bfloat16"
    attn_mechanism: str | None = None
    quantization: QuantizationSpec | None = None
    config_overrides: Mapping[str, tp.Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.checkpoint:
            raise ServingConfigError("`model.checkpoint` is required")
        overrides = {} if self.config_overrides is None else self.config_overrides
        if not isinstance(overrides, Mapping) or not all(isinstance(k, str) for k in overrides):
            raise ServingConfigError("`model.config_overrides` must be a mapping of attribute names to values")
        if "attn_mechanism" in overrides:
            raise ServingConfigError("set `model.attn_mechanism` instead of `model.config_overrides.attn_mechanism`")
        object.__setattr__(self, "config_overrides", dict(overrides))
        dims = tuple(int(d) for d in self.sharding_axis_dims)
        if len(dims) != len(EASYDEL_MESH_AXES):
            raise ServingConfigError(
                f"`model.sharding_axis_dims` needs {len(EASYDEL_MESH_AXES)} entries {EASYDEL_MESH_AXES}"
            )
        if any(d == 0 or d < -1 for d in dims) or dims.count(-1) > 1:
            raise ServingConfigError("`model.sharding_axis_dims` entries must be positive, with at most one -1")
        object.__setattr__(self, "sharding_axis_dims", dims)
        if isinstance(self.quantization, Mapping):
            object.__setattr__(self, "quantization", _section({"q": self.quantization}, "q", QuantizationSpec))

    @property
    def tokenizer_source(self) -> str:
        return self.tokenizer or self.checkpoint


@dataclasses.dataclass(frozen=True)
class ServerSpec:
    """OpenAI-compatible HTTP server, API key file, optional profiler, and dashboard settings."""

    host: str = INTERNAL_ADDRESS
    port: int = 8000
    api_key_file: str = "~/.config/esurge/api_key"
    key_name: str = "esurge-serving"
    log_level: str = "info"
    max_concurrent_generations: int | None = None
    profiler_port: int | None = None
    dashboard: bool = True
    dashboard_port: int = 9090

    def __post_init__(self) -> None:
        _port(self.port, "`server.port`")
        if not isinstance(self.dashboard, bool):
            raise ServingConfigError(f"`server.dashboard` must be true or false, got {self.dashboard!r}")
        _port(self.dashboard_port, "`server.dashboard_port`")
        if self.dashboard and self.dashboard_port in {self.port, self.profiler_port}:
            raise ServingConfigError(
                "`server.dashboard_port` must differ from `server.port` and `server.profiler_port` "
                "(or set `server.dashboard: false`)"
            )
        if self.profiler_port is not None:
            _port(self.profiler_port, "`server.profiler_port`")
            if self.profiler_port == self.port:
                raise ServingConfigError("`server.profiler_port` must differ from `server.port`")
        cap = self.max_concurrent_generations
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0):
            raise ServingConfigError(f"`server.max_concurrent_generations` must be a positive integer, got {cap!r}")
        if not self.api_key_file:
            raise ServingConfigError("`server.api_key_file` is required: the server never runs without a key")

    @property
    def api_key_path(self) -> Path:
        return Path(self.api_key_file).expanduser()


@dataclasses.dataclass(frozen=True)
class CoordinationSpec:
    """ZMQ step-coordination control-plane settings between leader and workers."""

    control_port: int = 19666
    bind_host: str = INTERNAL_ADDRESS
    heartbeat_timeout_s: float = 120.0
    token_timeout_s: float = 600.0

    def __post_init__(self) -> None:
        _port(self.control_port, "`coordination.control_port`")
        if self.control_port > 65533:
            raise ServingConfigError(
                "`coordination.control_port` must be <= 65533 (ports +1 and +2 are reserved for replica coordination)"
            )
        _positive_finite_float(self.heartbeat_timeout_s, "`coordination.heartbeat_timeout_s`")
        _positive_finite_float(self.token_timeout_s, "`coordination.token_timeout_s`")


@dataclasses.dataclass(frozen=True)
class ServingConfig:
    """Complete serving deployment configuration loaded via :meth:`load` or :meth:`from_mapping`."""

    model: ModelSpec
    esurge: Mapping[str, tp.Any] = dataclasses.field(default_factory=dict)
    server: ServerSpec = dataclasses.field(default_factory=ServerSpec)
    coordination: CoordinationSpec = dataclasses.field(default_factory=CoordinationSpec)
    compilation_cache_dir: str | None = None

    _TOP_LEVEL: tp.ClassVar[frozenset[str]] = frozenset(
        {"model", "esurge", "server", "coordination", "compilation_cache_dir"}
    )

    def __post_init__(self) -> None:
        reserved = {self.coordination.control_port, self.coordination.control_port + 1}
        checks = (
            (True, self.server.port, "`server.port`", ""),
            (self.server.profiler_port is not None, self.server.profiler_port, "`server.profiler_port`", ""),
            (
                self.server.dashboard,
                self.server.dashboard_port,
                "`server.dashboard_port`",
                " (or set `server.dashboard: false`)",
            ),
        )
        for active, port, name, hint in checks:
            if active and port in reserved:
                raise ServingConfigError(
                    f"{name} must differ from `coordination.control_port` and the port after it{hint}"
                )

    @classmethod
    def from_mapping(cls, data: Mapping[str, tp.Any]) -> ServingConfig:
        """Validate a parsed YAML mapping and return a :class:`ServingConfig`."""
        if not isinstance(data, Mapping):
            raise ServingConfigError("the serving config must be a mapping")
        if unknown := sorted(set(data) - cls._TOP_LEVEL):
            raise ServingConfigError(f"unknown top-level keys {unknown}; allowed: {sorted(cls._TOP_LEVEL)}")
        if "model" not in data:
            raise ServingConfigError("`model` section is required")
        esurge = data.get("esurge") or {}
        if not isinstance(esurge, Mapping):
            raise ServingConfigError("`esurge` must be a mapping of engine sections")
        if "distributed" in esurge:
            raise ServingConfigError("`esurge.distributed` is owned by the `coordination` section; remove it")
        return cls(
            model=_section(data, "model", ModelSpec),
            esurge=dict(esurge),
            server=_section(data, "server", ServerSpec),
            coordination=_section(data, "coordination", CoordinationSpec),
            compilation_cache_dir=data.get("compilation_cache_dir"),
        )

    @classmethod
    def load(cls, path: str | Path) -> ServingConfig:
        """Read and validate a serving YAML file."""
        with open(Path(path).expanduser(), encoding="utf-8") as handle:
            return cls.from_mapping(yaml.safe_load(handle) or {})
