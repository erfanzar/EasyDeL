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

"""Gated n-gram (Engram) embedding written into hyper-connection streams."""

from __future__ import annotations

import functools
import itertools
import typing as tp
import weakref
from dataclasses import dataclass

import jax
import numpy as np
import spectrax as spx
from jax import numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from easydel.layers.embeddings._embeddings import Embed
from easydel.layers.quantization.checkpoint._decode import decode_e8m0_scale

__all__ = (
    "FP8_SCALE_BLOCK",
    "GatedEngram",
    "GatedEngramConfig",
    "engram_table_padded_rows",
)

_DEVICE = "device"
_PINNED_HOST = "pinned_host"
_MEMORY_KINDS = (_DEVICE, _PINNED_HOST)
_PARAM = "param"
_FP8 = "fp8"
_TABLE_DTYPES = (_PARAM, _FP8)
FP8_SCALE_BLOCK = 32


def engram_table_padded_rows(rows: int, num_shards: int) -> int:
    """Rows of a row-sharded fp8 table after padding to a multiple of ``num_shards``."""
    return -(-int(rows) // int(num_shards)) * int(num_shards)


class _HostTable:
    """Shared host allocation owned by modules, their GraphDefs, and compiled callbacks."""

    def __init__(self, weight: np.ndarray, scale: np.ndarray):
        self.weight, self.scale = weight, scale

    def __iter__(self):
        return iter((self.weight, self.scale))


_HOST_TABLES: weakref.WeakValueDictionary[str, _HostTable] = weakref.WeakValueDictionary()
_HOST_TABLE_IDS = itertools.count()


def _gather_host_rows(key: str | _HostTable, ids) -> tuple[np.ndarray, np.ndarray]:
    weight, scale = _HOST_TABLES[key] if isinstance(key, str) else key
    ids = np.asarray(ids)
    flat = ids.reshape(-1)
    return weight[flat].reshape(*ids.shape, weight.shape[1]), scale[flat].reshape(*ids.shape, scale.shape[1])


def _pack_u32(rows: np.ndarray) -> np.ndarray:
    pad = (-rows.shape[-1]) % 4
    if pad:
        rows = np.pad(rows, [(0, 0)] * (rows.ndim - 1) + [(0, pad)])
    return np.ascontiguousarray(rows).view(np.uint32)


def _unpack_u8(words: Array, width: int) -> Array:
    return jax.lax.bitcast_convert_type(words, jnp.uint8).reshape(*words.shape[:-1], words.shape[-1] * 4)[..., :width]


def _gather_host_rows_packed(key: str | _HostTable, ids) -> tuple[np.ndarray, np.ndarray]:
    weight, scale = _gather_host_rows(key, ids)
    return _pack_u32(weight), _pack_u32(scale)


def _dequantize_rows(rows: Array, scales: Array) -> Array:
    """Dequantize fp8 e4m3 ``rows`` and e8m0 byte ``scales`` to float32."""
    blocks = rows.astype(jnp.float32).reshape(*rows.shape[:-1], -1, FP8_SCALE_BLOCK)
    return (blocks * decode_e8m0_scale(scales.astype(jnp.uint8), dtype=jnp.float32)[..., None]).reshape(rows.shape)


def _take_rows(table: Array, ids: Array) -> Array:
    """In-bounds row gather ``table[ids]`` compatible with ``compute_on('device_host')``."""
    return jax.lax.gather(
        table,
        ids[..., None],
        dimension_numbers=jax.lax.GatherDimensionNumbers(
            offset_dims=(ids.ndim,), collapsed_slice_dims=(0,), start_index_map=(0,)
        ),
        slice_sizes=(1, table.shape[1]),
        mode=jax.lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


@dataclass(frozen=True)
class GatedEngramConfig:
    """Scalar settings of :class:`GatedEngram`, independent of model configs."""

    hidden_size: int
    hc_mult: int
    table_rows: int
    num_hash_cols: int
    head_dim: int
    eps: float = 1e-6
    initializer_range: float = 0.02
    table_memory_kind: str = "device"
    table_dtype: str = "param"
    layer_hash_index: int = 0

    @classmethod
    def from_model_config(cls, config: tp.Any, layer_idx: int) -> GatedEngramConfig:
        """Build settings for decoder layer ``layer_idx`` from a model config's ``engram_*`` fields."""
        from ._hashing import engram_table_rows

        layer_ids = [int(i) for i in config.engram_layer_ids]
        if int(layer_idx) not in layer_ids:
            raise ValueError(f"layer {layer_idx} is not an engram layer (engram_layer_ids={layer_ids}).")
        index = layer_ids.index(int(layer_idx))
        rows = engram_table_rows(config)
        return cls(
            hidden_size=int(config.hidden_size),
            hc_mult=int(config.hc_mult),
            table_rows=rows[index],
            num_hash_cols=(int(config.engram_max_ngram_size) - 1) * int(config.engram_n_heads),
            head_dim=int(config.engram_head_dim),
            eps=float(config.rms_norm_eps),
            initializer_range=float(config.initializer_range),
            table_memory_kind=getattr(config, "engram_table_memory_kind", None) or _DEVICE,
            table_dtype=getattr(config, "engram_table_dtype", None) or _PARAM,
            layer_hash_index=index,
        )

    def __post_init__(self):
        if self.table_memory_kind not in _MEMORY_KINDS:
            raise ValueError(f"table_memory_kind must be one of {_MEMORY_KINDS}; got {self.table_memory_kind!r}.")
        if self.table_dtype not in _TABLE_DTYPES:
            raise ValueError(f"table_dtype must be one of {_TABLE_DTYPES}; got {self.table_dtype!r}.")
        if self.table_dtype == _FP8 and self.head_dim % FP8_SCALE_BLOCK:
            raise ValueError(f"fp8 tables need head_dim divisible by {FP8_SCALE_BLOCK}; got {self.head_dim}.")


class _Fp8EngramTable(spx.Module):
    """fp8 e4m3 rows plus one e8m0 byte scale per 32 columns, as ``weight`` / ``scale`` buffers."""

    def __init__(self, rows: int, head_dim: int, *, placeholder: bool):
        self.num_embeddings = rows
        self.features = head_dim
        n = 1 if placeholder else rows
        self.weight = spx.Buffer(jnp.zeros((n, head_dim), jnp.float8_e4m3fn))
        self.scale = spx.Buffer(jnp.ones((n, head_dim // FP8_SCALE_BLOCK), jnp.uint8))


class GatedEngram(spx.Module):
    """Adds a gated n-gram embedding value to every hyper-connection stream."""

    def __init__(
        self,
        config: GatedEngramConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        from easydel.infra.utils import ArrayParam
        from easydel.layers.linears import ColumnParallelLinear

        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.eps = config.eps
        self.layer_hash_index = int(config.layer_hash_index)
        self.num_hash_cols = config.num_hash_cols
        self.table_dtype = config.table_dtype
        self.table_rows = config.table_rows
        self.compute_dtype_name = jnp.dtype(dtype).name
        if config.table_dtype == _FP8:
            self.embed = _Fp8EngramTable(
                config.table_rows, config.head_dim, placeholder=config.table_memory_kind == _PINNED_HOST
            )
        else:
            self.embed = Embed(config.table_rows, config.head_dim, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.kv_proj = ColumnParallelLinear(
            self.num_hash_cols * config.head_dim,
            config.hidden_size * (config.hc_mult + 1),
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        ones = dict(shape=(config.hc_mult, config.hidden_size), dtype=param_dtype, init_method="ones")
        self.q_weight = ArrayParam.bound(**ones, key=rngs.param)
        self.k_weight = ArrayParam.bound(**ones, key=rngs.param)
        self.table_memory_kind = _DEVICE
        if config.table_memory_kind == _PINNED_HOST:
            self.place_table_on_host()

    @classmethod
    def from_config(
        cls,
        config: tp.Any,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> GatedEngram:
        """Build the engram of decoder layer ``layer_idx`` from a model config."""
        return cls(
            GatedEngramConfig.from_model_config(config, layer_idx),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    @property
    def reform_param(self) -> dict[str, dict[str, bool]]:
        """Keep ``q_weight`` and ``k_weight`` in ``[hc_mult, hidden]`` layout during HF conversion."""
        return {"q_weight$": {"already_converted": True}, "k_weight$": {"already_converted": True}}

    def _require_host_table(self) -> tuple[str, _HostTable]:
        key = getattr(self, "_host_table_key", None)
        if key not in _HOST_TABLES:
            raise ValueError("no host engram table installed; call set_table() or load_engram_tables() first.")
        return key, _HOST_TABLES[key]

    def place_table_on_host(self) -> None:
        """Move the embedding table to pinned host memory (or host RAM for fp8) and switch to host gather."""
        if self.table_dtype == _FP8:
            self._place_fp8_table_on_host()
            return
        weight = self.embed.weight
        self.table_memory_kind = _PINNED_HOST
        weight.kind = "buffers"
        value = weight.value
        if isinstance(value, jax.core.Tracer) or not isinstance(value, jax.Array):
            return
        sharding = value.sharding
        if getattr(sharding, "memory_kind", None) == _PINNED_HOST:
            return
        device = next(iter(value.devices()))
        kinds = {memory.kind for memory in device.addressable_memories()}
        if _PINNED_HOST not in kinds:
            raise ValueError(
                f"backend {device.platform!r} has no 'pinned_host' memory space (available: {sorted(kinds)})."
            )
        weight.value = jax.device_put(value, sharding.with_memory_kind(_PINNED_HOST))

    def table_sharding(self, mesh: jax.sharding.Mesh | None = None, memory_kind: str | None = None):
        """Row sharding of the fp8 table: rows split jointly over every axis of ``mesh``."""
        if mesh is None:
            mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ("rows",))
        return jax.sharding.NamedSharding(
            mesh,
            jax.sharding.PartitionSpec(tuple(mesh.axis_names), None),
            memory_kind=memory_kind or self.table_memory_kind,
        )

    def _place_fp8_table_on_host(self) -> None:
        self.table_memory_kind = _PINNED_HOST
        if getattr(self, "_host_table_key", None) is None:
            self._host_table_key = f"gated-engram-{next(_HOST_TABLE_IDS)}"
        self.embed.weight.kind = self.embed.scale.kind = "buffers"
        weight, scale = self.embed.weight.value, self.embed.scale.value
        if isinstance(weight, jax.core.Tracer) or not isinstance(weight, jax.Array) or weight.shape[0] < self.table_rows:
            return
        self._install_host_table(np.asarray(weight), np.asarray(scale))

    def _install_host_table(self, weight, scale) -> None:
        features = self.embed.features
        w = np.asarray(weight)
        w = w if w.dtype == np.uint8 else w.view(np.uint8)
        s = np.asarray(scale)
        n_scale = features // FP8_SCALE_BLOCK
        if w.ndim != 2 or w.shape[0] < self.table_rows or w.shape[1] != features or s.shape != (w.shape[0], n_scale):
            raise ValueError(
                f"host table needs weight [>= {self.table_rows}, {features}] and matching scale [rows, {n_scale}]; "
                f"got {w.shape} and {s.shape}."
            )
        if s.dtype != np.uint8:
            raise ValueError(f"scale must be uint8 e8m0 bytes; got {s.dtype}.")
        if getattr(self, "_host_table_key", None) is None:
            self._host_table_key = f"gated-engram-{next(_HOST_TABLE_IDS)}"
        handle = _HOST_TABLES.get(self._host_table_key)
        if handle is None:
            handle = _HostTable(w, s)
        else:
            handle.weight, handle.scale = w, s
        self._host_table_handle = handle
        _HOST_TABLES[self._host_table_key] = handle
        self.embed.weight.kind = self.embed.scale.kind = "buffers"
        self.embed.weight.value = jnp.zeros((1, features), jnp.float8_e4m3fn)
        self.embed.scale.value = jnp.ones((1, n_scale), jnp.uint8)

    def release_host_table(self) -> None:
        """Release this module's host-table ownership without invalidating live rebound modules or executables."""
        self._host_table_handle = None
        self._host_table_key = None

    def set_table(self, weight, scale, mesh: jax.sharding.Mesh | None = None) -> None:
        """Install the fp8 table: row-shard ``weight`` / ``scale`` into this module's memory kind."""
        if self.table_dtype != _FP8:
            raise ValueError("set_table needs table_dtype='fp8'.")
        features = self.embed.features
        if jnp.dtype(weight.dtype) != jnp.dtype(jnp.float8_e4m3fn) or jnp.dtype(scale.dtype) != jnp.dtype(jnp.uint8):
            raise ValueError(f"expected float8_e4m3fn weight and uint8 scale; got {weight.dtype} and {scale.dtype}.")
        sharding = self.table_sharding(mesh)
        padded = engram_table_padded_rows(self.table_rows, len(sharding.mesh.devices.flat))
        for name, arr, cols in (("weight", weight, features), ("scale", scale, features // FP8_SCALE_BLOCK)):
            if tuple(arr.shape) not in ((self.table_rows, cols), (padded, cols)):
                raise ValueError(
                    f"{name} shape {tuple(arr.shape)} must be {(self.table_rows, cols)} or {(padded, cols)}."
                )
        if self.table_memory_kind == _PINNED_HOST:
            self._install_host_table(weight, scale)
            return
        if weight.shape[0] != padded:
            weight = np.concatenate([np.asarray(weight), np.zeros((padded - weight.shape[0], features), weight.dtype)])
            scale = np.concatenate([np.asarray(scale), np.ones((padded - scale.shape[0], scale.shape[1]), np.uint8)])
        self.embed.weight.kind = self.embed.scale.kind = "buffers"
        self.embed.weight.value = jax.device_put(weight, sharding)
        self.embed.scale.value = jax.device_put(scale, sharding)

    @staticmethod
    def _host_ids(table: Array, ids: Array) -> Array:
        try:
            sharding = table.sharding
        except Exception:
            sharding = None
        if isinstance(sharding, jax.sharding.NamedSharding) and sharding.mesh.size > 1:
            return jax.device_put(
                ids, jax.sharding.NamedSharding(sharding.mesh, jax.sharding.PartitionSpec(), memory_kind=_PINNED_HOST)
            )
        return jax.device_put(ids, jax.memory.Space.Host)

    def _lookup_fp8(self, ids: Array) -> Array:
        weight, scale = self.embed.weight.value, self.embed.scale.value
        if self.table_memory_kind == _DEVICE:
            rows, scales = jnp.take(weight, ids, axis=0), jnp.take(scale, ids, axis=0)
        else:
            rows, scales = self._host_gather_rows(ids)
            rows = jax.lax.bitcast_convert_type(rows, jnp.float8_e4m3fn)
        return _dequantize_rows(rows, scales).astype(jnp.dtype(self.compute_dtype_name))

    def _host_gather_rows(self, ids: Array) -> tuple[Array, Array]:
        _, handle = self._require_host_table()
        weight_width, scale_width = int(handle.weight.shape[1]), int(handle.scale.shape[1])
        shapes = (
            jax.ShapeDtypeStruct((*ids.shape, -(-weight_width // 4)), jnp.uint32),
            jax.ShapeDtypeStruct((*ids.shape, -(-scale_width // 4)), jnp.uint32),
        )
        weight_words, scale_words = jax.pure_callback(
            functools.partial(_gather_host_rows_packed, handle), shapes, ids, vmap_method="sequential"
        )
        return _unpack_u8(weight_words, weight_width), _unpack_u8(scale_words, scale_width)

    def fp8_table_numpy(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the installed fp8 table as NumPy ``(weight, scale)`` independent of storage layout."""
        if self.table_dtype != _FP8:
            raise ValueError("fp8_table_numpy needs table_dtype='fp8'.")
        if self.table_memory_kind == _PINNED_HOST:
            _, (weight, scale) = self._require_host_table()
        else:
            weight, scale = np.asarray(self.embed.weight.value), np.asarray(self.embed.scale.value)
        weight = np.ascontiguousarray(weight)
        weight = weight if weight.dtype != np.uint8 else weight.view(jnp.float8_e4m3fn)
        return weight, np.ascontiguousarray(scale)

    def _lookup(self, hash_ids: Int[Array, "batch seq cols"]) -> Array:
        ids = hash_ids.astype(jnp.int32)
        if self.table_dtype == _FP8:
            return self._lookup_fp8(ids)
        if self.table_memory_kind == _DEVICE:
            return self.embed(ids)
        from jax.experimental.compute_on import compute_on

        gather = compute_on(_take_rows, compute_type="device_host", out_memory_spaces=jax.memory.Space.Host)
        host_ids = self._host_ids(self.embed.weight.value, ids)
        return jax.device_put(gather(self.embed.weight.value, host_ids), jax.memory.Space.Device).astype(
            self.embed.dtype
        )

    @property
    def uses_host_table(self) -> bool:
        """Whether the fp8 table lives in host RAM."""
        return self.table_dtype == _FP8 and self.table_memory_kind == _PINNED_HOST

    def gather_host_rows(self, ids) -> tuple[np.ndarray, np.ndarray]:
        """Host-side NumPy gather of fp8 row bytes and e8m0 scales for ``ids``."""
        if not self.uses_host_table:
            raise ValueError("gather_host_rows needs table_dtype='fp8' with table_memory_kind='pinned_host'.")
        key, _ = self._require_host_table()
        return _gather_host_rows(key, ids)

    def forward(
        self,
        hidden_streams: Float[Array, "batch seq hc hidden"],
        hash_ids: Int[Array, "batch seq cols"] | None = None,
        token_mask: Bool[Array, "batch seq"] | None = None,
        gathered: tuple[Array, Array] | None = None,
    ) -> Array:
        """Add the gated engram value to every hyper-connection stream."""
        if gathered is not None:
            weight_bytes, scale_bytes = gathered
            batch, seq = weight_bytes.shape[:2]
            fp8 = jax.lax.bitcast_convert_type(weight_bytes.astype(jnp.uint8), jnp.float8_e4m3fn)
            rows = _dequantize_rows(fp8, scale_bytes).astype(jnp.dtype(self.compute_dtype_name)).reshape(batch, seq, -1)
        elif hash_ids is not None:
            batch, seq = hash_ids.shape[:2]
            rows = self._lookup(hash_ids).reshape(batch, seq, -1)
        else:
            raise ValueError("GatedEngram.forward needs hash_ids or gathered rows.")
        kv = self.kv_proj(rows)
        key = (
            kv[..., : self.hc_mult * self.hidden_size]
            .astype(jnp.float32)
            .reshape(batch, seq, self.hc_mult, self.hidden_size)
        )
        value = kv[..., self.hc_mult * self.hidden_size :].astype(jnp.float32)
        weight = self.q_weight.value.astype(jnp.float32) * self.k_weight.value.astype(jnp.float32)
        h = hidden_streams.astype(jnp.float32)
        rstd = jax.lax.rsqrt(jnp.mean(h * h, axis=-1) + self.eps) * jax.lax.rsqrt(
            jnp.mean(key * key, axis=-1) + self.eps
        )
        dot = jnp.sum(h * weight * key, axis=-1) * rstd * self.hidden_size**-0.5
        gate = jax.nn.sigmoid(jnp.copysign(jnp.sqrt(jnp.maximum(jnp.abs(dot), 1e-6)), dot))
        if token_mask is not None:
            gate = jnp.where(token_mask[..., None], gate, 0.0)
        return (h + gate[..., None] * value[..., None, :]).astype(hidden_streams.dtype)
