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

"""Metadata and sharding-rule definitions for EasyDeL operations."""

from __future__ import annotations

import dataclasses
import enum
import typing as tp
from typing import NamedTuple

import jax
import jaxtyping
import spectrax as spx
from eformer.loggings import get_logger
from eformer.pytree import auto_pytree
from jax import numpy as jnp
from spectrax import PartitionAxis, common_types

from easydel.infra.sharding import (
    AxisPolicy,
    MeshLike,
    RuntimeShardingResolver,
    StageMesh,
    coerce_runtime_sharding_resolver,
    mesh_axis_size,
    resolve_stage_mesh,
    strip_axis_from_spec,
)

if tp.TYPE_CHECKING:
    from ejkernel.modules.operations.configs import BaseOperationConfig  # pyright: ignore[reportMissingTypeStubs]

    from easydel.infra.base_config import EasyDeLBaseConfig
    from easydel.infra.etils import EasyDeLBackends, EasyDeLPlatforms
else:
    EasyDeLPlatforms = enum.Enum | str
    EasyDeLBackends = enum.Enum | str
    EasyDeLBaseConfig = object
    BaseOperationConfig = object

__all__ = ["AttnShardingRules", "OperationMetadata"]

logger = get_logger("EasyDeL-OperationOperator")
NOT_GIVEN = common_types.NOT_GIVEN
RUNTIME_MODE_TYPES = common_types.RUNTIME_MODE_TYPES
BATCH = common_types.BATCH
QUERY_LENGTH = common_types.QUERY_LENGTH
KV_LENGTH = common_types.KV_LENGTH
HEAD = common_types.HEAD
KV_HEAD = common_types.KV_HEAD
HEAD_DIM = common_types.HEAD_DIM
KV_HEAD_DIM = common_types.KV_HEAD_DIM
BIAS_HEAD_SEQ = common_types.BIAS_HEAD_SEQ
BIAS_KV_SEQ = common_types.BIAS_KV_SEQ
EMPTY = common_types.EMPTY


def _peek_lazy_hidden_mesh(base_config: tp.Any) -> MeshLike | None:
    """Return an already-built ``_hidden_mesh`` on a lazy-mesh config without triggering creation."""
    if base_config is None or not isinstance(getattr(type(base_config), "mesh", None), property):
        return None
    return base_config.__dict__.get("_hidden_mesh") if hasattr(base_config, "__dict__") else None


def normalize_head_sinks(
    softmax_aux: jaxtyping.Array | None,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    per_head_2d: bool,
    expand_kv_rows: bool = True,
    disambiguate_shared: bool = True,
    head_shard_factor: int = 1,
) -> tuple[jaxtyping.Array | None, bool]:
    """Bring sink logits to a canonical shared or per-query-head layout.

    Returns ``(aux, is_per_head)`` without flattening multi-sink 2-D layouts.
    """
    if softmax_aux is None:
        return None, False

    colliding = {num_kv_heads}
    if head_shard_factor > 1:
        if num_q_heads % head_shard_factor == 0:
            colliding.add(num_q_heads // head_shard_factor)
        if num_kv_heads % head_shard_factor == 0:
            colliding.add(num_kv_heads // head_shard_factor)

    def _shared(vec, *, explicit: bool = False):
        n = vec.shape[0]
        collides = n in colliding or (explicit and n == num_q_heads)
        if disambiguate_shared and n > 1 and (n != num_q_heads or explicit) and collides:
            return jnp.broadcast_to(vec[None, :], (num_q_heads, n)), True
        return vec, False

    if softmax_aux.ndim == 1:
        if num_q_heads > 1 and softmax_aux.shape[0] == num_q_heads:
            per_head = softmax_aux[:, None]
        else:
            return _shared(softmax_aux)
    elif softmax_aux.ndim == 2:
        rows = softmax_aux.shape[0]
        if rows == 1:
            return _shared(softmax_aux[0], explicit=True)
        if rows == num_q_heads:
            per_head = softmax_aux
        elif rows == num_kv_heads:
            if not expand_kv_rows:
                return softmax_aux, True
            if num_q_heads % num_kv_heads != 0:
                raise ValueError(f"num_q_heads ({num_q_heads}) is not divisible by num_kv_heads ({num_kv_heads})")
            per_head = jnp.repeat(softmax_aux, num_q_heads // num_kv_heads, axis=0)
        else:
            raise ValueError(
                f"softmax_aux first dim must be 1, num_kv_heads ({num_kv_heads}) or "
                f"num_q_heads ({num_q_heads}); got {rows}"
            )
    else:
        raise ValueError(f"softmax_aux must be 1D or 2D, got shape {tuple(softmax_aux.shape)}")
    if not per_head_2d and per_head.shape[1] == 1:
        per_head = per_head[:, 0]
    return per_head, True


class AttnShardingRules(NamedTuple):
    """Bundle of :class:`PartitionSpec` entries for attention tensors."""

    query3d: jax.sharding.PartitionSpec
    query: jax.sharding.PartitionSpec
    key: jax.sharding.PartitionSpec
    value: jax.sharding.PartitionSpec
    bias: jax.sharding.PartitionSpec
    mask: jax.sharding.PartitionSpec
    output: jax.sharding.PartitionSpec
    q_segment_ids: jax.sharding.PartitionSpec
    kv_segment_ids: jax.sharding.PartitionSpec
    softmax_aux: jax.sharding.PartitionSpec | None


@auto_pytree
class OperationMetadata:
    """Runtime configuration shared across EasyDeL operations."""

    runtime_dtype: jax.typing.DTypeLike = NOT_GIVEN
    runtime_softmax_dtype: jax.typing.DTypeLike | None = None
    sequence_axis_name: str = NOT_GIVEN
    platform: EasyDeLPlatforms | None = NOT_GIVEN
    backend: EasyDeLBackends | None = NOT_GIVEN
    axis_policy: AxisPolicy | PartitionAxis = NOT_GIVEN
    partition_axis: PartitionAxis = NOT_GIVEN
    runtime_sharding_resolver: RuntimeShardingResolver = NOT_GIVEN
    base_config: EasyDeLBaseConfig | None = None
    operation_configs: dict[str, BaseOperationConfig] | None = None
    requires_cache: bool | None = None
    require_mesh: bool = True
    _stored_mesh: MeshLike | None = NOT_GIVEN

    def __post_init__(self) -> None:
        from easydel.infra.etils import EasyDeLBackends

        self.set_attrs_carefully("runtime_dtype", jnp.float32, "attn_dtype")
        self.set_attrs_carefully("runtime_softmax_dtype", jnp.float32, "attn_softmax_dtype")
        self.set_attrs_carefully("partition_axis", PartitionAxis())
        if isinstance(self.partition_axis, dict):
            self.partition_axis = PartitionAxis(**self.partition_axis)
        self.set_attrs_carefully("axis_policy", AxisPolicy.from_partition_axis(self.partition_axis))
        self.axis_policy = AxisPolicy.from_partition_axis(self.axis_policy)
        self.partition_axis = self.axis_policy.to_partition_axis()
        self.set_attrs_carefully("sequence_axis_name", "sp", "sequence_axis_name", use_base_config=False)
        if self.backend is NOT_GIVEN:
            self.backend = (
                self.base_config.backend
                if (self.base_config is not None and hasattr(self.base_config, "backend"))
                else jax.default_backend()
            )
        self.set_attrs_carefully("platform", None, "platform")

        is_lazy_mesh_cfg = self.base_config is not None and isinstance(
            getattr(type(self.base_config), "mesh", None), property
        )
        if self._stored_mesh is NOT_GIVEN:
            if self.base_config is not None:
                if not self.require_mesh and is_lazy_mesh_cfg:
                    hidden_mesh = _peek_lazy_hidden_mesh(self.base_config)
                    if hidden_mesh is not None:
                        self._stored_mesh = hidden_mesh
                else:
                    self._stored_mesh = getattr(self.base_config, "mesh", NOT_GIVEN)
            if self._stored_mesh is NOT_GIVEN:
                mesh: MeshLike | None = spx.get_incontext_mesh(raise_error=False)
                if mesh is None:
                    mesh = jax.interpreters.pxla.thread_resources.env.physical_mesh
                if mesh is None or getattr(mesh, "empty", False):
                    if self.require_mesh:
                        raise ValueError(
                            "You should pass 'mesh' to `OperationMetadata` or at least create that under mesh context manager"
                        )
                    self._stored_mesh = None
                else:
                    self._stored_mesh = mesh

        if self.operation_configs is None and self.base_config is not None:
            self.operation_configs = getattr(self.base_config, "operation_configs", None)
        else:
            self.set_attrs_carefully("operation_configs", None, "operation_configs")

        if not self.require_mesh and is_lazy_mesh_cfg:
            raw_mesh = self._stored_mesh
            initial_mesh = None if (raw_mesh is None or raw_mesh is NOT_GIVEN) else resolve_stage_mesh(raw_mesh)
        else:
            initial_mesh = self.mesh

        self.runtime_sharding_resolver = coerce_runtime_sharding_resolver(
            self.runtime_sharding_resolver if self.runtime_sharding_resolver is not NOT_GIVEN else self.axis_policy,
            mesh=initial_mesh,
        )
        self._safety_check()
        if self.backend is None:
            current_backend = jax.default_backend()
            self.backend = getattr(EasyDeLBackends, current_backend, getattr(EasyDeLBackends, current_backend.upper()))

    def _safety_check(self) -> None:
        for field in dataclasses.fields(self):
            if getattr(self, field.name) is NOT_GIVEN:
                raise ValueError(f"`{field.name}` shouldn't be ellipsis")

    @classmethod
    def from_config(
        cls,
        config: EasyDeLBaseConfig,
        *,
        runtime_dtype: jax.typing.DTypeLike | None = None,
        runtime_softmax_dtype: jax.typing.DTypeLike | None = None,
        require_mesh: bool = False,
    ) -> OperationMetadata:
        """Create :class:`OperationMetadata` from an :class:`EasyDeLBaseConfig`."""
        return cls(
            runtime_dtype=getattr(config, "attn_dtype", jnp.float32) if runtime_dtype is None else runtime_dtype,
            runtime_softmax_dtype=(
                getattr(config, "attn_softmax_dtype", jnp.float32)
                if runtime_softmax_dtype is None
                else runtime_softmax_dtype
            ),
            sequence_axis_name=getattr(config, "sequence_axis_name", "sp"),
            platform=getattr(config, "platform", None),
            backend=getattr(config, "backend", None),
            axis_policy=getattr(config, "axis_policy", NOT_GIVEN),
            base_config=config,
            operation_configs=getattr(config, "operation_configs", None),
            require_mesh=require_mesh,
        )

    @property
    def mesh(self) -> StageMesh:
        """Resolved stage mesh associated with this metadata."""
        ambient = jax.sharding.get_abstract_mesh()
        if (
            not ambient.empty
            and ambient.manual_axes
            and not any(int(ambient.shape[nm]) > 1 for nm in ambient.axis_names if nm not in ambient.manual_axes)
        ):
            return None
        mesh: MeshLike | None = None
        if self.base_config is not None:
            if not self.require_mesh and isinstance(getattr(type(self.base_config), "mesh", None), property):
                hidden_mesh = _peek_lazy_hidden_mesh(self.base_config)
                if hidden_mesh is not None and not getattr(hidden_mesh, "empty", False):
                    mesh = hidden_mesh
                elif self._stored_mesh is not None and self._stored_mesh is not NOT_GIVEN:
                    mesh = self._stored_mesh
                else:
                    mesh = getattr(self.base_config, "mesh", None)
            else:
                mesh = getattr(self.base_config, "mesh", None)
                if mesh is None or getattr(mesh, "empty", False):
                    mesh = self._stored_mesh
        else:
            mesh = self._stored_mesh
        if mesh is None or mesh is NOT_GIVEN:
            return None
        return resolve_stage_mesh(mesh)

    @mesh.setter
    def mesh(self, value: MeshLike | None):
        self._stored_mesh = value

    def head_shard_factor(self, mode: RUNTIME_MODE_TYPES, num_q_heads: int) -> int:  # type: ignore
        """Return the shard factor of the query-head axis on the active mesh."""
        mesh = self.mesh
        if mesh is None:
            return 1
        entry = self.runtime_sharding_resolver.with_mesh(mesh).resolve(axes=[HEAD], mode=mode, shape=(num_q_heads,))[0]
        return mesh_axis_size(mesh, entry)

    def get_shardings(
        self,
        mode: RUNTIME_MODE_TYPES,  # type: ignore
        layout: tp.Literal["bthd", "bhtd", "thd"] = "bthd",
        qkv_mni_sharding: bool = False,
        softmax_aux: jaxtyping.Array | None = None,
        num_q_heads: int | None = None,
        num_kv_heads: int | None = None,
    ) -> AttnShardingRules:
        """Resolve :class:`AttnShardingRules` for attention tensors under ``mode`` and ``layout``."""
        resolver = self.runtime_sharding_resolver.with_mesh(self.mesh)
        _h = HEAD if qkv_mni_sharding else KV_HEAD
        _kvh = HEAD_DIM if qkv_mni_sharding else KV_HEAD_DIM

        if layout == "bthd":
            q_axes, kv_axes = [BATCH, QUERY_LENGTH, HEAD, HEAD_DIM], [BATCH, KV_LENGTH, _h, _kvh]
        elif layout == "bhtd":
            q_axes, kv_axes = [BATCH, HEAD, QUERY_LENGTH, HEAD_DIM], [BATCH, _h, KV_LENGTH, _kvh]
        else:
            raise NotImplementedError(f"Layout '{layout}' is not implemented")

        q_sharding = resolver.resolve(axes=q_axes, mode=mode)
        k_sharding = resolver.resolve(axes=kv_axes, mode=mode)
        v_sharding = resolver.resolve(axes=kv_axes, mode=mode)
        q_segment_ids_sharding = resolver.resolve(axes=[BATCH, QUERY_LENGTH], mode=mode)
        kv_segment_ids_sharding = resolver.resolve(axes=[BATCH, KV_LENGTH], mode=mode)
        b_sharding = resolver.resolve(axes=[BATCH, BIAS_HEAD_SEQ, QUERY_LENGTH, BIAS_KV_SEQ], mode=mode)
        m_sharding = resolver.resolve(axes=[BATCH, None, QUERY_LENGTH, BIAS_KV_SEQ], mode=mode)

        softmax_aux_sharding: jax.sharding.PartitionSpec | None = None
        if softmax_aux is not None:
            head_sizes = {size for size in (num_q_heads, num_kv_heads) if size is not None and size > 1}
            if softmax_aux.ndim == 4:
                head_axis = HEAD if softmax_aux.shape[1] in head_sizes else EMPTY
                softmax_aux_sharding = resolver.resolve(
                    axes=[BATCH, head_axis, QUERY_LENGTH, EMPTY], mode=mode, shape=softmax_aux.shape
                )
            elif softmax_aux.ndim == 2:
                first_axis = HEAD if softmax_aux.shape[0] in head_sizes else EMPTY
                softmax_aux_sharding = resolver.resolve(axes=[first_axis, EMPTY], mode=mode, shape=softmax_aux.shape)
            else:
                first_axis = HEAD if num_q_heads is not None and softmax_aux.shape[0] == num_q_heads else EMPTY
                softmax_aux_sharding = resolver.resolve(axes=[first_axis], mode=mode, shape=softmax_aux.shape)

        rules = AttnShardingRules(
            query3d=resolver.resolve(axes=[BATCH, HEAD, HEAD_DIM], mode=mode),
            query=q_sharding,
            key=k_sharding,
            value=v_sharding,
            bias=b_sharding,
            mask=m_sharding,
            output=q_sharding,
            q_segment_ids=q_segment_ids_sharding,
            kv_segment_ids=kv_segment_ids_sharding,
            softmax_aux=softmax_aux_sharding,
        )
        # A local shard_map can still resolve global policy names even when
        # metadata.mesh is None. Only automatic axes may constrain its tensors.
        for axis in jax.sharding.get_abstract_mesh().manual_axes:
            rules = AttnShardingRules(*(strip_axis_from_spec(spec, axis) for spec in rules))
        return rules

    def set_attrs_carefully(
        self,
        attr_name: str,
        default: tp.Any | None,
        pickup_name: str | None = None,
        use_base_config: bool = True,
    ) -> None:
        """Populate ``attr_name`` from ``base_config`` or ``default`` when unset/``NOT_GIVEN``."""
        if not hasattr(self, attr_name) or getattr(self, attr_name, NOT_GIVEN) is NOT_GIVEN:
            pn = attr_name if pickup_name is None else pickup_name
            new_value = (
                default if (self.base_config is None or not use_base_config) else getattr(self.base_config, pn, default)
            )
            setattr(self, attr_name, new_value)

    def get_operation_config(
        self,
        impl_name: str | tuple[str, ...] | list[str],
    ) -> "BaseOperationConfig | None":
        """Look up an eJKernel config by operation name or any registered alias."""
        if not self.operation_configs:
            return None

        candidates = (impl_name,) if isinstance(impl_name, str) else tuple(impl_name)
        for name in candidates:
            if (cfg := self.operation_configs.get(name)) is not None:
                return cfg

        from ._base_operation import OperationRegistry

        checked = set(candidates)
        for name in candidates:
            impl_cls = OperationRegistry._registry.get(name) or OperationRegistry._registry.get(name.lower())
            if impl_cls is None:
                continue
            raw_aliases = impl_cls.get_impl_name()
            aliases = (raw_aliases,) if isinstance(raw_aliases, str) else tuple(raw_aliases)
            for alias in aliases:
                if alias not in checked:
                    checked.add(alias)
                    if (cfg := self.operation_configs.get(alias)) is not None:
                        return cfg
        return None
