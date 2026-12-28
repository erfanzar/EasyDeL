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

"""EasyDeL adapter for per-query gather DSA attention."""

from __future__ import annotations

import dataclasses
import math

import jax
from ejkernel.modules import DsaGatherAttentionConfig
from ejkernel.modules import dsa_gather_attention as _ejkernel_dsa_gather_attention
from jax import numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array, Float, Int
from spectrax import common_types

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import MetadataField
from ._common import coerce_op_config
from ._compressed_window_common import configured_platform, resolve_platform


def _names(entry) -> tuple[str, ...]:
    if entry is None:
        return ()
    return tuple(str(name) for name in entry) if isinstance(entry, tuple | list) else (str(entry),)


def _entry(names: tuple[str, ...]):
    return None if not names else (names[0] if len(names) == 1 else tuple(names))


@dataclasses.dataclass(frozen=True)
class GatherAttentionLayout:
    """Placement of a gather DSA call on a device mesh."""

    mesh: jax.sharding.Mesh
    rows: tuple[str, ...]
    seq: tuple[str, ...]
    heads: tuple[str, ...]

    @property
    def query_spec(self) -> Ps:
        if self.seq:
            return Ps(_entry(self.rows), _entry(self.seq), None, None)
        return Ps(_entry(self.rows), None, _entry(self.heads), None)

    @property
    def head_parallel_spec(self) -> Ps:
        return Ps(_entry(self.rows), None, _entry(self.heads), None)

    @property
    def query_row_entries(self) -> tuple:
        return _entry(self.rows), _entry(self.seq)

    def constrain(self, x: Array, spec: Ps) -> Array:
        return jax.lax.with_sharding_constraint(x, NamedSharding(self.mesh, spec))


def gather_attention_layout(
    metadata, *, platform: str | None, batch: int, seq: int, num_heads: int
) -> GatherAttentionLayout | None:
    """Return the ``shard_map`` layout for a TPU Mosaic / GPU TileLang gather DSA call, or ``None``."""
    if platform == "xla" or jax.default_backend() not in ("tpu", "gpu"):
        return None
    mesh = metadata.mesh
    jax_mesh = getattr(mesh, "jax_mesh", mesh)
    if jax_mesh is None or getattr(jax_mesh, "size", 1) <= 1:
        return None
    resolver = metadata.runtime_sharding_resolver.with_mesh(mesh)
    mode = common_types.MODE_TRAIN
    rows = _names(resolver.resolve(axes=[common_types.BATCH], mode=mode, shape=(batch,))[0])
    heads = tuple(
        a for a in _names(resolver.resolve(axes=[common_types.HEAD], mode=mode, shape=(num_heads,))[0]) if a not in rows
    )
    qlen = _names(resolver.resolve(axes=[common_types.QUERY_LENGTH], mode=mode, shape=(seq,))[0])
    sizes = dict(jax_mesh.shape)
    seq_axes = tuple(dict.fromkeys(a for a in (*qlen, *heads) if a not in rows and int(sizes.get(a, 1)) > 1))
    if not seq_axes or seq % math.prod(int(sizes[a]) for a in seq_axes):
        seq_axes = ()
    return GatherAttentionLayout(mesh=jax_mesh, rows=rows, seq=seq_axes, heads=heads)


@OperationRegistry.register
class DsaGatherAttn(OperationImpl):
    """Per-query gather DSA attention (Pallas TPU kernel, XLA fallback)."""

    impl_name = "dsa_gather_attention"
    required_metadata = MetadataField.NONE
    requires_cache_default = False

    def layout(self, *, batch: int, seq: int, num_heads: int, platform: str | None = None):
        """Return the mesh layout for these sizes, or ``None``."""
        resolved = resolve_platform(platform, configured_platform(self.metadata, self.get_impl_name()))
        return gather_attention_layout(self.metadata, platform=resolved, batch=batch, seq=seq, num_heads=num_heads)

    @jax.named_scope("easydel-dsa_gather_attention")
    def forward_native(
        self,
        query: Float[Array, "batch seq num_heads head_dim"],
        latent: Float[Array, "batch kv_seq head_dim"],
        indices: Int[Array, "batch seq num_selected"],
        positions: Int[Array, "batch seq"] | None = None,
        *,
        kpool: int,
        softmax_scale: float | None = None,
        include_tail: bool = True,
        platform: str | None = None,
        cfg: DsaGatherAttentionConfig | dict | None = None,
        **ignores,
    ) -> AttentionOutput:
        """Run per-query gather DSA attention via eJKernel."""
        del ignores
        runtime_dtype = self.metadata.runtime_dtype
        resolved = resolve_platform(platform, configured_platform(self.metadata, self.get_impl_name()))
        bsz, n, h, _ = query.shape
        layout = gather_attention_layout(self.metadata, platform=resolved, batch=bsz, seq=n, num_heads=h)
        sharding = {}
        if layout is not None:
            if positions is None:
                positions = jnp.broadcast_to(jnp.arange(n, dtype=jnp.int32)[None, :], (bsz, n))
            rows, seq = _entry(layout.rows), _entry(layout.seq)
            q_spec = layout.query_spec
            sharding = dict(
                mesh=layout.mesh,
                in_specs=(q_spec, Ps(rows, None, None), Ps(rows, seq, None), Ps(rows, seq)),
                out_specs=q_spec,
            )
        out = _ejkernel_dsa_gather_attention(
            query.astype(runtime_dtype),
            latent.astype(runtime_dtype),
            indices.astype(jnp.int32),
            None if positions is None else positions.astype(jnp.int32),
            kpool=int(kpool),
            softmax_scale=softmax_scale,
            include_tail=bool(include_tail),
            platform=resolved,
            cfg=coerce_op_config(self.metadata, self.get_impl_name(), cfg, DsaGatherAttentionConfig),
            **sharding,
        )
        return AttentionOutput(attention_weights=None, attention_outputs=out)


__all__ = ("DsaGatherAttn", "GatherAttentionLayout", "gather_attention_layout")
