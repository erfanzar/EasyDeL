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

"""Per-layer resolution of an externally quantized checkpoint's scheme."""

from __future__ import annotations

import re
import typing as tp
from dataclasses import dataclass

from eformer.loggings import get_logger

from ._adapter import CheckpointQuantAdapter, ConfigParse, IgnoreRules, get_adapter
from ._canonical import QuantSpec, SourceFormat

logger = get_logger(__name__)

_QUANT_CONFIG_KEYS = ("quantization_config",)
_NESTED_CONFIG_KEYS = ("text_config", "llm_config", "language_config")


@dataclass(frozen=True, slots=True)
class ResolvedScheme:
    """Everything needed to build and load one quantized module."""

    path: str
    adapter: type[CheckpointQuantAdapter]
    source: SourceFormat
    target: QuantSpec

    @property
    def source_suffixes(self) -> tuple[str, ...]:
        return self.adapter.source_suffixes(self.source)


class CheckpointQuantScheme:
    """Path-resolvable quantization scheme parsed from a HuggingFace checkpoint config."""

    def __init__(self, *, quant_method: str, adapter: type[CheckpointQuantAdapter], parse: ConfigParse) -> None:
        self.quant_method = quant_method
        self.adapter = adapter
        self.parse = parse
        self._overrides: tuple[tuple[re.Pattern[str], SourceFormat], ...] = tuple(
            (re.compile(pattern), source) for pattern, source in parse.overrides
        )

    @classmethod
    def from_hf_config(cls, config: tp.Any) -> CheckpointQuantScheme | None:
        """Build a scheme from a HuggingFace config object or mapping, or ``None`` if unquantized."""
        quant_config = _find_quant_config(config)
        if not quant_config:
            return None
        quant_method = quant_config.get("quant_method")
        if not quant_method:
            raise ValueError(
                f"Checkpoint declares a quantization_config without 'quant_method': {sorted(quant_config)}."
            )
        adapter = get_adapter(str(quant_method))
        parse = adapter.parse_config(quant_config)
        logger.debug("Resolved checkpoint quantization scheme %s via %s", quant_method, adapter.__name__)
        return cls(quant_method=str(quant_method), adapter=adapter, parse=parse)

    @property
    def ignored(self) -> IgnoreRules:
        return self.parse.ignored

    def source_for(self, path: str) -> SourceFormat | None:
        """Return the on-disk :class:`SourceFormat` for ``path``, or ``None`` if unquantized."""
        if self.ignored.matches(path):
            return None
        for pattern, source in self._overrides:
            if pattern.search(path):
                return source
        return self.parse.default

    def for_path(self, path: str, *, expert_dim: bool = False) -> ResolvedScheme | None:
        """Resolve one dotted module path to a :class:`ResolvedScheme`."""
        source = self.source_for(path)
        if source is None:
            return None
        return ResolvedScheme(
            path=path,
            adapter=self.adapter,
            source=source,
            target=self.adapter.target_spec(source, expert_dim=expert_dim),
        )

    def for_fused(
        self,
        path: str,
        shard_paths: tp.Sequence[str],
        *,
        expert_dim: bool = False,
    ) -> ResolvedScheme | None:
        """Resolve a fused projection whose shards are separate checkpoint modules."""
        if not shard_paths:
            return self.for_path(path, expert_dim=expert_dim)
        sources = {shard: self.source_for(shard) for shard in shard_paths}
        distinct = set(sources.values())
        if len(distinct) != 1:
            detail = ", ".join(
                f"{shard}={'unquantized' if src is None else src.quant_method}" for shard, src in sources.items()
            )
            raise ValueError(
                f"Fused module {path!r} draws from shards with disagreeing quantization schemes ({detail}). "
                f"All shards of a fused projection must share one scheme."
            )
        source = distinct.pop()
        if source is None:
            return None
        return ResolvedScheme(
            path=path,
            adapter=self.adapter,
            source=source,
            target=self.adapter.target_spec(source, expert_dim=expert_dim),
        )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(quant_method={self.quant_method!r}, "
            f"adapter={self.adapter.__name__}, overrides={len(self._overrides)})"
        )


def _find_quant_config(config: tp.Any) -> tp.Mapping[str, tp.Any] | None:
    if config is None:
        return None
    containers = [config]
    for nested_key in _NESTED_CONFIG_KEYS:
        nested = _get_field(config, nested_key)
        if nested is not None:
            containers.append(nested)
    for container in containers:
        for key in _QUANT_CONFIG_KEYS:
            found = _get_field(container, key)
            if found:
                return _as_mapping(found)
    return None


def _get_field(container: tp.Any, key: str) -> tp.Any:
    return container.get(key) if isinstance(container, tp.Mapping) else getattr(container, key, None)


def _as_mapping(value: tp.Any) -> tp.Mapping[str, tp.Any]:
    if isinstance(value, tp.Mapping):
        return value
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    raise TypeError(f"quantization_config must be a mapping or expose to_dict(), got {type(value).__name__}.")
