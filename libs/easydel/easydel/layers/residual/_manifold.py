# Copyright 2026 The EasyDeL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Manifold-constrained hyper-connections over explicit residual streams.

Unlike the low-rank, element-wise gates in :class:`GatedResidual`, mHC reads
streams with scalar gates and mixes residual streams with a Sinkhorn-projected
matrix. Both are residual families, not interchangeable parameterizations.
"""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass

import jax
import spectrax as spx
from eformer import common_types
from ejkernel.modules import (
    MHCFusedConfig,
    mhc_decode_supports,
    mhc_prefill_supports,
)
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array, Float


class HyperStreamSharding(common_types.DynamicShardingAxes):
    """Logical layout of ``[batch, sequence, stream, hidden]`` residuals.

    Streams stay local; tensor parallelism applies to hidden features, not the
    small stream count. The resolver supplies training/decode and stage-local
    axis mappings, including custom physical mesh names.
    """

    axes: tp.ClassVar = [common_types.BATCH, common_types.QUERY_LENGTH, common_types.EMPTY, common_types.EMBED]
    mode: tp.ClassVar = 1


def _mhc_op(name: str, mesh_source: object | None = None):
    """Resolve a stateless mHC / Sinkhorn operation lazily to avoid operations<->layers import cycles."""
    from easydel.operations import resolve_operation

    config = mesh_source if hasattr(mesh_source, "operation_configs") else None
    return resolve_operation(name, config)


def _gpu_tilelang_available() -> bool:
    """Return whether native TileLang mHC kernels are usable on the active GPU."""
    from ejkernel.callib import has_tilelang_ffi_support

    from easydel.utils.helpers import check_bool_flag

    if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return False
    if jax.default_backend() not in ("gpu", "cuda"):
        return False
    return bool(has_tilelang_ffi_support())


def _is_batch_or_jvp_tracer(*arrays: object) -> bool:
    """Return True when any operand is inside ``vmap`` or forward-mode ``jvp``."""
    from jax._src.interpreters import ad, batching

    return any(isinstance(arr, (batching.BatchTracer, ad.JVPTracer)) for arr in arrays if arr is not None)


def _needs_shard_map(jax_mesh) -> tuple[bool, bool]:
    """Return ``(use_shard_map, can_run_local_custom_call)`` for ``jax_mesh``."""
    if jax_mesh is None or getattr(jax_mesh, "size", 1) <= 1:
        return False, True
    ambient = jax.sharding.get_abstract_mesh()
    if not ambient.empty and ambient.manual_axes:
        auto = [n for n in ambient.axis_names if n not in ambient.manual_axes and ambient.shape[n] > 1]
        return False, not auto
    return True, True


def _stream_layout(mesh_source: object | None, shape: tuple[int, ...], *, arr: Array | None = None):
    """Resolve the current stage-local mesh and optional logical stream layout dynamically."""
    raw_mesh = getattr(mesh_source, "mesh", mesh_source)
    if raw_mesh is None:
        return None, None
    mesh = spx.get_current_stage_mesh(raw_mesh, arr=arr, raise_error=False)
    if mesh is None:
        mesh = getattr(raw_mesh, "jax_mesh", raw_mesh)
    resolver = getattr(mesh_source, "runtime_sharding_resolver", None)
    if mesh is None or resolver is None:
        return mesh, None
    spec = resolver.with_mesh(mesh).resolve(dynamic_axes=HyperStreamSharding, shape=shape)
    if spec is not None and len(spec) < len(shape):
        spec = Ps(*(tuple(spec) + (None,) * (len(shape) - len(spec))))
    return mesh, spec


@dataclass(frozen=True)
class ManifoldHyperConnectionConfig:
    """Scalar settings shared by the manifold connection and learned head.

    Args:
        hidden_size: Width of each residual stream.
        hc_mult: Number of explicit residual streams.
        eps: Offset added to read gates and Sinkhorn normalization denominators.
        norm_eps: Epsilon of the unweighted, flattened-stream RMSNorm.
        iters: Number of Sinkhorn column normalizations (with intervening rows).
        initializer: Standard deviation of the normal projection initializer.
        use_fused_coefficients: Opt into packed TPU gate/Sinkhorn forward and
            backward kernels. First-order reverse AD only on the optimized path;
            leave disabled for higher derivatives. Does not change parameters.
        decode_fused_kernels: Serving decode only, APPROXIMATE class, off by default. Inside
            ``set_inference_mode()`` on TPU, with at most 128 tokens per device and an unsharded hidden axis,
            :meth:`ManifoldHyperConnection.forward` runs gates + collapse as ejkernel ``mhc_decode_read`` and
            :meth:`ManifoldHyperConnection.residual_write` runs ``mhc_decode_write``. Collapse and write are
            within one bf16 ulp of the unfused path (in module context on TPU v5p, 2 of 16384 collapse and 1 of
            65536 stream elements differ); the chain is not exact. Over one GLM-5.3-Flash-shaped layer (32 rows,
            4 x 4096 bf16 streams) 464 of 131072 sublayer inputs differ by up to 1.6e-2 and 97722 of 524288
            stream elements by up to 0.125. Measured 25.8 instead of 39.3 us of mHC glue per layer on TPU v5p.
        prefill_fused_kernels: Serving prefill only, APPROXIMATE class, off by default. Inside
            ``set_inference_mode()`` on TPU, with more than 128 tokens per device (a multiple of 128), unsharded
            streams and a lane-aligned per-device hidden width, :meth:`ManifoldHyperConnection.forward` runs the
            stream projection, gates and collapse as ejkernel ``mhc_prefill_project`` + ``mhc_prefill_read`` and
            :meth:`ManifoldHyperConnection.residual_write` runs ``mhc_prefill_write``. The projection, its sum of
            squares and the write accumulate in another order than the XLA path, so outputs differ by bf16 rounding.
    """

    hidden_size: int
    hc_mult: int = 4
    eps: float = 1e-6
    norm_eps: float = 1e-6
    iters: int = 20
    initializer: float = 0.02
    use_fused_coefficients: bool = False
    decode_fused_kernels: bool = False
    prefill_fused_kernels: bool = False

    @classmethod
    def from_model_config(cls, config: tp.Any) -> ManifoldHyperConnectionConfig:
        """Read the standard ``hc_*`` model-config fields (DeepSeek-V4 / V4.1, GLM-5-Next).

        Maps ``hidden_size``, ``hc_mult``, ``hc_eps``, ``rms_norm_eps`` (flattened-stream norm),
        ``hc_sinkhorn_iters``, ``initializer_range`` and ``hc_use_fused_coefficients``. That last one defaults to
        ``None`` in the model families, which takes the packed coefficient kernels on TPU and the unfused path
        elsewhere. On TPU v5p a 12-layer GLM-5.3-Flash forward and backward on 16 sequences of 131072 tokens with
        4-way tensor parallelism took 10.00 s with them against 10.09 s, at a compiled peak of 63.7 instead of
        91.3 GB per chip; the gradient norm moved by 0.03%.
        """
        backend = jax.default_backend()
        gpu_fused = _gpu_tilelang_available()
        fused = config.hc_use_fused_coefficients
        decode_fused = getattr(config, "hc_decode_fused_kernels", None)
        prefill_fused = getattr(config, "hc_prefill_fused_kernels", None)
        return cls(
            hidden_size=config.hidden_size,
            hc_mult=config.hc_mult,
            eps=config.hc_eps,
            norm_eps=config.rms_norm_eps,
            iters=config.hc_sinkhorn_iters,
            initializer=config.initializer_range,
            use_fused_coefficients=(backend == "tpu" or gpu_fused) if fused is None else bool(fused),
            # Opt-in APPROXIMATE decode kernels on TPU; exact-parity TileLang kernels on GPU.
            decode_fused_kernels=gpu_fused if decode_fused is None else bool(decode_fused),
            # Opt-in APPROXIMATE prefill kernels on TPU; exact-parity TileLang kernels on GPU.
            prefill_fused_kernels=gpu_fused if prefill_fused is None else bool(prefill_fused),
        )


def _normalized_flat_streams(x: Array, eps: float) -> Array:
    """Flatten streams and apply unweighted RMSNorm entirely in fp32."""
    flat = x.reshape(*x.shape[:2], -1).astype(jnp.float32)
    return flat * jax.lax.rsqrt(jnp.mean(jnp.square(flat), axis=-1, keepdims=True) + eps)


def _gpu_tilelang_project_streams(
    x: Array,
    weight: Array,
    eps: float,
    mesh,
    spec,
    mesh_source: object | None,
) -> Array | None:
    """Single-pass GPU TileLang stream projection + RMS scaling during inference, or ``None``."""
    from easydel.utils.inference_mode import is_inference_mode

    if not (is_inference_mode() and _gpu_tilelang_available()):
        return None
    if _is_batch_or_jvp_tracer(x, weight):
        return None
    if x.ndim != 4 or weight.ndim != 2:
        return None
    batch, seq, hc, width = x.shape
    mix = hc * (hc + 2)
    if not (
        batch * seq > 0
        and width > 0
        and 1 <= hc <= 8
        and weight.shape[0] == mix
        and weight.shape[1] == hc * width
        and jnp.dtype(x.dtype) in (jnp.float16, jnp.bfloat16, jnp.float32)
        and jnp.dtype(weight.dtype) in (jnp.float16, jnp.bfloat16, jnp.float32)
    ):
        return None

    use_smap, can_run = _needs_shard_map(mesh)
    if not can_run:
        return None

    def _names(entry) -> tuple[str, ...]:
        return entry if isinstance(entry, tuple) else (() if entry is None else (entry,))

    def _size(entry) -> int:
        total = 1
        for name in _names(entry):
            total *= mesh.shape[name]
        return total

    proj_op = _mhc_op("mhc_prefill_project", mesh_source)
    if not use_smap:
        feature = spec[3] if (spec is not None and len(spec) > 3) else None
        axes = tuple(axis for axis in _names(feature) if mesh is not None and mesh.shape[axis] > 1)
        feat_size = _size(axes) if axes else 1
        global_width = hc * width * feat_size
        stats = proj_op(x.reshape(batch * seq, hc * width), weight)
        if axes:
            stats = jax.lax.psum(stats, axes)
        scale = jax.lax.rsqrt(stats[mix : mix + 1, :] / global_width + eps)
        return (stats[:mix, :] * scale).T.reshape(batch, seq, mix)

    manual = Ps(*(tuple(spec or ()) + (None,) * (4 - len(spec or ()))))
    if _size(manual[2]) > 1 or batch % _size(manual[0]) or seq % _size(manual[1]) or width % _size(manual[3]):
        return None
    axes = tuple(axis for axis in _names(manual[3]) if mesh.shape[axis] > 1)
    global_width = hc * width

    def project(local_x, local_weight):
        lb, ls, lhc, lw = local_x.shape
        stats = proj_op(local_x.reshape(lb * ls, lhc * lw), local_weight.reshape(mix, lhc * lw))
        if axes:
            stats = jax.lax.psum(stats, axes)
        scale = jax.lax.rsqrt(stats[mix : mix + 1, :] / global_width + eps)
        return (stats[:mix, :] * scale).T.reshape(lb, ls, mix)

    return jax.shard_map(
        project,
        mesh=mesh,
        in_specs=(manual, Ps(None, None, manual[3])),
        out_specs=Ps(manual[0], manual[1], None),
        check_vma=False,
    )(x, weight.reshape(mix, hc, width))


def _project_streams(
    x: Array,
    weight: Array,
    eps: float,
    precision,
    mesh,
    spec,
    *,
    mesh_source: object | None = None,
) -> Array:
    """Project feature-sharded streams without flattening the global activation.

    Only per-token RMS statistics and projection logits are reduced across the
    feature axes. Flattening happens *inside* each shard, with identically
    sliced weights, avoiding a redistribution of the ``hc * hidden`` stream.
    Parameter storage remains the original two-dimensional checkpoint layout.
    """
    gpu_logits = _gpu_tilelang_project_streams(x, weight, eps, mesh, spec, mesh_source)
    if gpu_logits is not None:
        return gpu_logits
    feature = spec[3] if spec is not None else None
    axes = feature if isinstance(feature, tuple) else (() if feature is None else (feature,))
    axes = tuple(axis for axis in axes if mesh.shape[axis] > 1)
    # The RMS scale is one scalar per token, so it is applied to the [.., hc*(hc+2)] logits instead of the
    # [.., hc*D] streams: the sum of squares is an fp32 reduce and the projection reads the streams in their own
    # dtype with fp32 accumulation, so no fp32 copy of the stream (or of its normalized form) is materialized in
    # the forward or kept for the weight gradient.
    compute_dtype = jnp.result_type(x.dtype, weight.dtype)
    if not axes:
        flat = x.reshape(*x.shape[:2], -1)
        scale = jax.lax.rsqrt(jnp.mean(jnp.square(flat.astype(jnp.float32)), axis=-1, keepdims=True) + eps)
        logits = jnp.matmul(
            flat.astype(compute_dtype),
            weight.astype(compute_dtype).T,
            precision=precision,
            preferred_element_type=jnp.float32,
        )
        return logits * scale

    width = weight.shape[0]
    global_width = x.shape[2] * x.shape[3]

    def project(local_x, local_weight):
        flat = local_x.reshape(*local_x.shape[:2], -1)
        square_sum = jax.lax.psum(jnp.sum(jnp.square(flat.astype(jnp.float32)), axis=-1, keepdims=True), axes)
        scale = jax.lax.rsqrt(square_sum / global_width + eps)
        logits = jnp.matmul(
            flat.astype(compute_dtype),
            local_weight.reshape(width, -1).astype(compute_dtype).T,
            precision=precision,
            preferred_element_type=jnp.float32,
        )
        # ``scale`` is already identical on every feature shard, so it commutes with the psum.
        return jax.lax.psum(logits, axes) * scale

    return jax.shard_map(
        project,
        mesh=mesh,
        in_specs=(spec, Ps(None, None, feature)),
        out_specs=Ps(spec[0], spec[1], None),
        check_vma=False,
    )(x, weight.reshape(width, x.shape[2], x.shape[3]))


class ManifoldHyperConnection(spx.Module):
    """Learned read/write gates and a doubly-stochastic residual mixer.

    The direct ``fn``, ``base``, and ``scale`` parameters preserve checkpoint
    paths and initialization order; no projection submodule is inserted.
    """

    def __init__(
        self,
        config: ManifoldHyperConnectionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        mesh_source: object | None = None,
        fused_kernel: tp.Literal["none", "pallas"] = "none",
        fused_tile_rows: int = 256,
        fused_fn_pieces: int = 3,
    ):
        """Initialize the connection without depending on a model config type.

        Args:
            config: Scalar manifold settings.
            dtype: Activation dtype metadata; mixing math always uses fp32.
            param_dtype: Parameter storage dtype.
            precision: Precision of the learned projection matmul.
            rngs: Random streams, consumed in ``fn``, ``base``, ``scale`` order.
            mesh_source: Optional mesh or object with a dynamic ``mesh`` property.
                The property is read on every forward, not captured at init, so
                model-config stage-local mesh resolution remains intact. Both
                JAX meshes and wrappers exposing ``jax_mesh`` are supported.
            fused_kernel: ``"none"`` (default) keeps the XLA path below unchanged.
                ``"pallas"`` routes :meth:`forward` through ejkernel ``mhc_collapse``
                and :meth:`residual_write` through ``mhc_expand`` on their Pallas
                TPU implementations (one sweep over the streams per pass, analytic
                backward, the projection at fp32 accuracy regardless of
                ``precision``). :meth:`coefficients` is never fused. Opt-in only:
                on TPU v5 at ``[1, S, 4, 1024]`` bf16 the fused site measured
                1.6-1.7x slower forward+backward than XLA, faster only for
                forward-only use at long sequences. Requires a per-device hidden
                width that is a multiple of 128.
            fused_tile_rows: Pallas rows per grid step (positive multiple of 128).
            fused_fn_pieces: bf16 pieces an fp32 ``fn`` (and the fp32 logit
                cotangent) is split into for the MXU dots; 3 = fp32 accuracy.

        Raises:
            ValueError: Unknown ``fused_kernel``.
        """
        # infra.utils itself imports layers, so this dependency must stay lazy.
        from easydel.infra.utils import ArrayParam

        if fused_kernel not in ("none", "pallas"):
            raise ValueError(f"fused_kernel must be 'none' or 'pallas', got {fused_kernel!r}")
        self.fused_kernel = fused_kernel
        self.fused_tile_rows = int(fused_tile_rows)
        self.fused_fn_pieces = int(fused_fn_pieces)
        self.config = config
        self.mesh_source = mesh_source
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.hc_mult = config.hc_mult
        self.hc_eps = config.eps
        self.rms_norm_eps = config.norm_eps
        self.hc_sinkhorn_iters = config.iters
        self.use_fused_coefficients = config.use_fused_coefficients
        self.decode_fused_kernels = config.decode_fused_kernels
        self.prefill_fused_kernels = config.prefill_fused_kernels
        mix = (2 + self.hc_mult) * self.hc_mult
        self.fn = ArrayParam.bound(
            shape=(mix, self.hc_mult * config.hidden_size),
            dtype=param_dtype,
            init_method="normal",
            init_kwargs={"stddev": config.initializer},
            key=rngs.param,
        )
        self.base = ArrayParam.bound(shape=(mix,), dtype=param_dtype, init_method="zeros", key=rngs.param)
        self.scale = ArrayParam.bound(shape=(3,), dtype=param_dtype, init_method="ones", key=rngs.param)

    def forward(self, hidden_streams: Float[Array, "batch seq hc hidden"]) -> tuple[Array, Array, Array]:
        """Return ``(post, comb, collapsed)`` for streams ``[B, S, hc, D]``.

        Args:
            hidden_streams: Explicit residual streams.

        Returns:
            Write gates ``[B, S, hc]`` and mixer ``[B, S, hc, hc]`` in fp32,
            and the read-weighted sum ``[B, S, D]`` in the input dtype.
            The write helper applies the mixer transposed.
        """
        if self.fused_kernel == "pallas":
            return self._fused_forward(hidden_streams)
        decoded = self._decode_read(hidden_streams)
        if decoded is not None:
            return decoded
        prefilled = self._prefill_read(hidden_streams)
        if prefilled is not None:
            return prefilled
        pre, post, comb = self.coefficients(hidden_streams)
        return post, comb, manifold_collapse(pre, hidden_streams)

    def _decode_layout(self, hidden_streams: Array):
        """Mesh and stream specs when the APPROXIMATE decode kernels apply to these streams, else ``None``.

        Args:
            hidden_streams: Residual streams ``[B, S, hc, D]``.

        Returns:
            ``(jax_mesh, stream_spec, manual_spec)`` with ``manual_spec`` ``None`` without a multi-device mesh, or
            ``None`` when ``decode_fused_kernels`` is off, outside ``set_inference_mode()``, off TPU, or for shapes
            the kernels do not support (more than 128 tokens per device, a sharded stream or hidden axis).
        """
        # infra.utils imports layers, so the inference-mode helper is imported lazily like ArrayParam.
        from easydel.utils.inference_mode import is_inference_mode

        if not (self.decode_fused_kernels and is_inference_mode()):
            return None
        backend = jax.default_backend()
        is_tpu = backend == "tpu"
        is_gpu = (not is_tpu) and _gpu_tilelang_available()
        if not (is_tpu or is_gpu):
            return None
        if hidden_streams.ndim != 4:
            return None
        batch, seq, hc, width = hidden_streams.shape
        jax_mesh, stream_spec = _stream_layout(self.mesh_source, hidden_streams.shape, arr=hidden_streams)
        use_smap, can_run = _needs_shard_map(jax_mesh)
        if not can_run:
            return None
        manual = None
        if use_smap:
            manual = Ps(*(tuple(stream_spec or ()) + (None,) * (4 - len(stream_spec or ()))))

            def size(entry) -> int:
                names = entry if isinstance(entry, tuple) else (() if entry is None else (entry,))
                total = 1
                for name in names:
                    total *= jax_mesh.shape[name]
                return total

            if is_tpu:
                if size(manual[2]) > 1 or size(manual[3]) > 1 or batch % size(manual[0]) or seq % size(manual[1]):
                    return None
                batch, seq = batch // size(manual[0]), seq // size(manual[1])
            else:
                if size(manual[2]) > 1 or batch % size(manual[0]) or seq % size(manual[1]) or width % size(manual[3]):
                    return None
                batch, seq, width = batch // size(manual[0]), seq // size(manual[1]), width // size(manual[3])
        if is_tpu:
            if not mhc_decode_supports(batch * seq, hc, width):
                return None
        else:
            if not (
                0 < batch * seq <= 128
                and width > 0
                and 1 <= hc <= 8
                and jnp.dtype(hidden_streams.dtype) in (jnp.float16, jnp.bfloat16, jnp.float32)
            ):
                return None
        return jax_mesh, stream_spec, manual

    def _decode_read(self, hidden_streams: Array) -> tuple[Array, None, Array] | None:
        """``(gate_table, None, collapsed)`` from ejkernel decode/prefill read kernels, or ``None``.

        APPROXIMATE path, see ``ManifoldHyperConnectionConfig.decode_fused_kernels``.
        On TPU, projection stays in XLA and gates + collapse run via ``mhc_decode_read``.
        On NVIDIA GPU, single-pass TileLang ``mhc_prefill_project`` + ``mhc_prefill_read``
        fuses the stream projection, sum-of-squares, optional single TP ``psum``, RMS scaling,
        Sinkhorn-Knopp, and 128-bit collapse (emitting the same 4-D ``[1, B, S, lanes]`` gate
        table consumed by :meth:`_decode_write`).

        Args:
            hidden_streams: Residual streams ``[B, S, hc, D]``.

        Returns:
            ``(gate_table, None, collapsed)`` or ``None``.
        """
        layout = self._decode_layout(hidden_streams)
        if layout is None:
            return None
        jax_mesh, stream_spec, manual = layout
        base = self.base.value.astype(jnp.float32)
        scale = self.scale.value.astype(jnp.float32)
        iters, eps = self.hc_sinkhorn_iters, self.hc_eps

        if (
            jax.default_backend() != "tpu"
            and not _is_batch_or_jvp_tracer(hidden_streams, self.fn.value, base, scale)
            and jnp.dtype(self.fn.value.dtype) in (jnp.float16, jnp.bfloat16, jnp.float32)
            and self.fn.value.shape[1] == hidden_streams.shape[2] * hidden_streams.shape[3]
        ):
            hc, width = hidden_streams.shape[2], hidden_streams.shape[3]
            fn = self.fn.value.reshape(-1, hc, width)

            def _names(entry) -> tuple[str, ...]:
                return entry if isinstance(entry, tuple) else (() if entry is None else (entry,))

            if manual is None:
                feature = stream_spec[3] if (stream_spec is not None and len(stream_spec) > 3) else None
                axes = tuple(axis for axis in _names(feature) if jax_mesh is not None and jax_mesh.shape[axis] > 1)
                feat_size = 1
                for axis in axes:
                    feat_size *= jax_mesh.shape[axis]
                global_width = hc * width * feat_size
            else:
                axes = tuple(axis for axis in _names(manual[3]) if jax_mesh.shape[axis] > 1)
                global_width = hc * width

            kwargs = dict(global_width=global_width, norm_eps=self.rms_norm_eps, n_iters=iters, eps=eps)
            prefill_project_op = _mhc_op("mhc_prefill_project", self.mesh_source)
            prefill_read_op = _mhc_op("mhc_prefill_read", self.mesh_source)

            def run_gpu(streams, weight, b, s):
                lb, ls, lhc, lw = streams.shape
                flat = streams.reshape(lb * ls, lhc * lw)
                stats = prefill_project_op(flat, weight.reshape(weight.shape[0], -1))
                if axes:
                    stats = jax.lax.psum(stats, axes)
                table, collapsed = prefill_read_op(stats, b, s, flat, **kwargs)
                return table.reshape(1, lb, ls, -1), collapsed.reshape(lb, ls, lw)

            if manual is None:
                table, collapsed = run_gpu(hidden_streams, fn, base, scale)
            else:
                table, collapsed = jax.shard_map(
                    run_gpu,
                    mesh=jax_mesh,
                    in_specs=(manual, Ps(None, None, manual[3]), Ps(), Ps()),
                    out_specs=(Ps(None, manual[0], manual[1], None), Ps(manual[0], manual[1], manual[3])),
                    check_vma=False,
                )(hidden_streams, fn, base, scale)
            return table, None, collapsed

        logits = _project_streams(
            hidden_streams,
            self.fn.value,
            self.rms_norm_eps,
            self.precision,
            jax_mesh,
            stream_spec,
            mesh_source=self.mesh_source,
        )
        decode_read_op = _mhc_op("mhc_decode_read", self.mesh_source)

        def run(logits, b, s, streams):
            lb, ls, _, width = streams.shape
            table, collapsed = decode_read_op(
                logits.reshape(lb * ls, -1), b, s, streams.reshape(lb * ls, -1), n_iters=iters, eps=eps
            )
            return table.reshape(table.shape[0], lb, ls, -1), collapsed.reshape(lb, ls, width)

        if manual is None:
            table, collapsed = run(logits, base, scale, hidden_streams)
        else:
            table, collapsed = jax.shard_map(
                run,
                mesh=jax_mesh,
                in_specs=(Ps(manual[0], manual[1], None), Ps(), Ps(), manual),
                out_specs=(Ps(None, manual[0], manual[1], None), Ps(manual[0], manual[1], manual[3])),
                check_vma=False,
            )(logits, base, scale, hidden_streams)
        return table, None, collapsed

    def _decode_write(self, hidden_streams: Array, sublayer_output: Array, table: Array) -> Array:
        """Residual write from a :meth:`_decode_read` gate table with ejkernel ``mhc_decode_write`` (APPROXIMATE).

        Args:
            hidden_streams: Residual streams ``[B, S, hc, D]`` the table was computed from.
            sublayer_output: Sub-layer result ``[B, S, D]``.
            table: Gate table ``[splits, B, S, lanes]``.

        Returns:
            Updated streams ``[B, S, hc, D]`` in the stream dtype.

        Raises:
            ValueError: The decode kernels do not apply to these streams.
        """
        layout = self._decode_layout(hidden_streams)
        if layout is None:
            raise ValueError("residual_write got comb=None (a decode gate table) outside the decode-kernel path")
        jax_mesh, _, manual = layout
        decode_write_op = _mhc_op("mhc_decode_write", self.mesh_source)

        def run(streams, out, gates):
            lb, ls, hc, width = streams.shape
            flat = decode_write_op(
                streams.reshape(lb * ls, -1), out.reshape(lb * ls, width), gates.reshape(gates.shape[0], lb * ls, -1)
            )
            return flat.reshape(lb, ls, hc, width)

        if manual is None:
            return run(hidden_streams, sublayer_output, table)
        return jax.shard_map(
            run,
            mesh=jax_mesh,
            in_specs=(manual, Ps(manual[0], manual[1], manual[3]), Ps(None, manual[0], manual[1], None)),
            out_specs=manual,
            check_vma=False,
        )(hidden_streams, sublayer_output, table)

    def _prefill_layout(self, hidden_streams: Array):
        """Mesh, manual stream spec and feature axes when the APPROXIMATE prefill kernels apply, else ``None``.

        Args:
            hidden_streams: Residual streams ``[B, S, hc, D]``.

        Returns:
            ``(jax_mesh, manual_spec, feature_axes)`` with ``manual_spec`` ``None`` without a multi-device mesh, or
            ``None`` when ``prefill_fused_kernels`` is off, outside ``set_inference_mode()``, off TPU, or for shapes
            the kernels do not take (at most 128 or a non-multiple of 128 tokens per device, a sharded stream axis,
            a per-device width that is not a multiple of 128).
        """
        from easydel.utils.inference_mode import is_inference_mode

        if not (self.prefill_fused_kernels and is_inference_mode()):
            return None
        backend = jax.default_backend()
        is_tpu = backend == "tpu"
        is_gpu = (not is_tpu) and _gpu_tilelang_available()
        if not (is_tpu or is_gpu):
            return None
        if hidden_streams.ndim != 4:
            return None
        if is_gpu and _is_batch_or_jvp_tracer(hidden_streams, self.fn.value, self.base.value, self.scale.value):
            return None
        batch, seq, hc, width = hidden_streams.shape
        jax_mesh, stream_spec = _stream_layout(self.mesh_source, hidden_streams.shape, arr=hidden_streams)
        use_smap, can_run = _needs_shard_map(jax_mesh)
        if not can_run:
            return None

        def names(entry) -> tuple[str, ...]:
            return entry if isinstance(entry, tuple) else (() if entry is None else (entry,))

        if not use_smap:
            feature = stream_spec[3] if (stream_spec is not None and len(stream_spec) > 3) else None
            axes = tuple(name for name in names(feature) if jax_mesh is not None and jax_mesh.shape[name] > 1)
            feat_size = 1
            for name in axes:
                feat_size *= jax_mesh.shape[name]
            if is_tpu:
                return (None, None, axes, feat_size) if mhc_prefill_supports(batch * seq, hc, width) else None
            if (
                batch * seq > 128
                and width > 0
                and 1 <= hc <= 8
                and jnp.dtype(hidden_streams.dtype) in (jnp.float16, jnp.bfloat16, jnp.float32)
            ):
                return (None, None, axes, feat_size)
            return None
        manual = Ps(*(tuple(stream_spec or ()) + (None,) * (4 - len(stream_spec or ()))))

        def size(entry) -> int:
            total = 1
            for name in names(entry):
                total *= jax_mesh.shape[name]
            return total

        if size(manual[2]) > 1 or batch % size(manual[0]) or seq % size(manual[1]) or width % size(manual[3]):
            return None
        tokens = (batch // size(manual[0])) * (seq // size(manual[1]))
        local_width = width // size(manual[3])
        if is_tpu:
            if not mhc_prefill_supports(tokens, hc, local_width):
                return None
        elif not (
            tokens > 128
            and local_width > 0
            and 1 <= hc <= 8
            and jnp.dtype(hidden_streams.dtype) in (jnp.float16, jnp.bfloat16, jnp.float32)
        ):
            return None
        axes = tuple(name for name in names(manual[3]) if jax_mesh.shape[name] > 1)
        return jax_mesh, manual, axes, 1

    def _prefill_read(self, hidden_streams: Array) -> tuple[Array, None, Array] | None:
        """``(gate_table, None, collapsed)`` from ejkernel ``mhc_prefill_project`` / ``mhc_prefill_read``, or ``None``.

        APPROXIMATE path, see ``ManifoldHyperConnectionConfig.prefill_fused_kernels``. The gate table ``[B, S, lanes]``
        (three dimensions, unlike the decode table) replaces ``post`` and is only meaningful to :meth:`residual_write`
        of this module, which recognizes it by ``comb=None``.

        Args:
            hidden_streams: Residual streams ``[B, S, hc, D]``.

        Returns:
            ``(gate_table, None, collapsed)`` or ``None``.
        """
        layout = self._prefill_layout(hidden_streams)
        if layout is None:
            return None
        jax_mesh, manual, axes, feat_size = layout
        hc, width = hidden_streams.shape[2], hidden_streams.shape[3]
        fn = self.fn.value.reshape(-1, hc, width)
        base = self.base.value.astype(jnp.float32)
        scale = self.scale.value.astype(jnp.float32)
        kwargs = dict(
            global_width=hc * width * feat_size,
            norm_eps=self.rms_norm_eps,
            n_iters=self.hc_sinkhorn_iters,
            eps=self.hc_eps,
        )
        prefill_project_op = _mhc_op("mhc_prefill_project", self.mesh_source)
        prefill_read_op = _mhc_op("mhc_prefill_read", self.mesh_source)

        def run(streams, weight, b, s):
            lb, ls, lhc, lw = streams.shape
            flat = streams.reshape(lb * ls, lhc * lw)
            stats = prefill_project_op(flat, weight.reshape(weight.shape[0], -1))
            if axes:
                stats = jax.lax.psum(stats, axes)
            table, collapsed = prefill_read_op(stats, b, s, flat, **kwargs)
            return table.reshape(lb, ls, -1), collapsed.reshape(lb, ls, lw)

        if manual is None:
            table, collapsed = run(hidden_streams, fn, base, scale)
        else:
            table, collapsed = jax.shard_map(
                run,
                mesh=jax_mesh,
                in_specs=(manual, Ps(None, None, manual[3]), Ps(), Ps()),
                out_specs=(Ps(manual[0], manual[1], None), Ps(manual[0], manual[1], manual[3])),
                check_vma=False,
            )(hidden_streams, fn, base, scale)
        return table, None, collapsed

    def _prefill_write(self, hidden_streams: Array, sublayer_output: Array, table: Array) -> Array:
        """Residual write from a :meth:`_prefill_read` gate table with ejkernel ``mhc_prefill_write`` (APPROXIMATE).

        Args:
            hidden_streams: Residual streams ``[B, S, hc, D]`` the table was computed from.
            sublayer_output: Sub-layer result ``[B, S, D]``.
            table: Gate table ``[B, S, lanes]``.

        Returns:
            Updated streams ``[B, S, hc, D]`` in the stream dtype.

        Raises:
            ValueError: The prefill kernels do not apply to these streams.
        """
        layout = self._prefill_layout(hidden_streams)
        if layout is None:
            raise ValueError("residual_write got a prefill gate table outside the prefill-kernel path")
        jax_mesh, manual, _, _ = layout
        prefill_write_op = _mhc_op("mhc_prefill_write", self.mesh_source)

        def run(streams, out, gates):
            lb, ls, lhc, lw = streams.shape
            flat = prefill_write_op(
                streams.reshape(lb * ls, lhc * lw), out.reshape(lb * ls, lw), gates.reshape(lb * ls, -1)
            )
            return flat.reshape(lb, ls, lhc, lw)

        if manual is None:
            return run(hidden_streams, sublayer_output, table)
        return jax.shard_map(
            run,
            mesh=jax_mesh,
            in_specs=(manual, Ps(manual[0], manual[1], manual[3]), Ps(manual[0], manual[1], None)),
            out_specs=manual,
            check_vma=False,
        )(hidden_streams, sublayer_output, table)

    def _fused_cfg(self) -> MHCFusedConfig:
        """Pallas dispatch configuration of the opt-in fused path."""
        return MHCFusedConfig(
            platform="pallas",
            backend="tpu",
            tile_rows=self.fused_tile_rows,
            fn_pieces=self.fused_fn_pieces,
            grad_pieces=self.fused_fn_pieces,
        )

    def _fused_specs(self, hidden_streams: Array):
        """``(jax_mesh, stream_spec)`` when the streams must run under ``shard_map``, else ``(None, None)``."""
        jax_mesh, stream_spec = _stream_layout(self.mesh_source, hidden_streams.shape, arr=hidden_streams)
        if jax_mesh is None or getattr(jax_mesh, "size", 1) <= 1:
            return None, None
        if stream_spec is None:
            stream_spec = Ps()
        stream_spec = Ps(*(tuple(stream_spec) + (None,) * (4 - len(stream_spec))))
        return jax_mesh, stream_spec

    def _fused_forward(self, hidden_streams: Array) -> tuple[Array, Array, Array]:
        """``(post, comb, collapsed)`` through ejkernel ``mhc_collapse`` (Pallas), sharded like the streams.

        The RMS denominator is taken from the streams (local width times the hidden-axis size), matching the
        unfused flattened-stream RMSNorm.
        """
        hc = self.hc_mult
        fn3 = self.fn.value.reshape(-1, hc, hidden_streams.shape[-1])
        kwargs = dict(sinkhorn_iters=self.hc_sinkhorn_iters, eps=self.hc_eps, rms_eps=self.rms_norm_eps)
        jax_mesh, spec = self._fused_specs(hidden_streams)
        collapse_op = _mhc_op("mhc_collapse", self.mesh_source)
        if jax_mesh is None:
            return collapse_op(hidden_streams, fn3, self.base.value, self.scale.value, cfg=self._fused_cfg(), **kwargs)
        return collapse_op(
            hidden_streams,
            fn3,
            self.base.value,
            self.scale.value,
            cfg=self._fused_cfg(),
            mesh=jax_mesh,
            in_specs=(spec, Ps(None, None, spec[3]), Ps(), Ps()),
            out_specs=(Ps(spec[0], spec[1], None), Ps(spec[0], spec[1], None, None), Ps(spec[0], spec[1], spec[3])),
            **kwargs,
        )

    def fused_post_write_gate(
        self,
        hidden_streams: Float[Array, "batch seq hc hidden"],
        post: Float[Array, "batch seq hc"],
        comb: Float[Array, "batch seq hc hc"] | None,
    ) -> Float[Array, "batch seq hc"] | None:
        """Return ``post`` cast to stream dtype when a sublayer may fuse ``post * output``, else ``None``.

        Sublayers such as :meth:`~easydel.layers.BaseMoeModule.moe_call` can fold the write expansion
        ``post * output`` into their chunked custom-VJP backward so outer layer remat does not replay the
        sublayer forward solely to recover ``output`` for ``d_post``. Returns ``None`` when ``comb`` is a
        fused decode/prefill gate table, when this connection uses the Pallas mHC kernel, or on an MPMD
        pipeline mesh (``pp > 1``).
        """
        if comb is None or self.fused_kernel == "pallas":
            return None
        from easydel.infra.sharding import is_mpmd_mesh

        raw_mesh = getattr(self.mesh_source, "mesh", self.mesh_source)
        if is_mpmd_mesh(raw_mesh):
            return None
        return post.astype(hidden_streams.dtype)

    def _gpu_tilelang_expand(
        self,
        hidden_streams: Array,
        sublayer_output: Array,
        post: Array,
        comb: Array,
    ) -> Array:
        """Dispatch 3-D sublayer residual write to 128-bit TileLang ``mhc_expand`` (with XLA fallback)."""
        batch, seq, hc, width = hidden_streams.shape
        if not (
            batch * seq > 0
            and width > 0
            and 1 <= hc <= 8
            and jnp.dtype(hidden_streams.dtype) in (jnp.float16, jnp.bfloat16, jnp.float32)
        ):
            return manifold_residual_write(hidden_streams, sublayer_output, post, comb, precision=self.precision)
        jax_mesh, spec = self._fused_specs(hidden_streams)
        use_smap, can_run = _needs_shard_map(jax_mesh)
        if not can_run:
            return manifold_residual_write(hidden_streams, sublayer_output, post, comb, precision=self.precision)
        expand_op = _mhc_op("mhc_expand", self.mesh_source)
        if not use_smap:
            return expand_op(hidden_streams, sublayer_output, post, comb, platform="tilelang")

        def size(entry) -> int:
            names = entry if isinstance(entry, tuple) else (() if entry is None else (entry,))
            total = 1
            for name in names:
                total *= jax_mesh.shape[name]
            return total

        if size(spec[2]) > 1 or batch % size(spec[0]) or seq % size(spec[1]) or width % size(spec[3]):
            return manifold_residual_write(hidden_streams, sublayer_output, post, comb, precision=self.precision)
        token, matrix = Ps(spec[0], spec[1], None), Ps(spec[0], spec[1], None, None)
        return expand_op(
            hidden_streams,
            sublayer_output,
            post,
            comb,
            platform="tilelang",
            mesh=jax_mesh,
            in_specs=(spec, Ps(spec[0], spec[1], spec[3]), token, matrix),
            out_specs=spec,
        )

    def residual_write(
        self,
        hidden_streams: Float[Array, "batch seq hc hidden"],
        sublayer_output: Float[Array, "batch seq hidden"] | Float[Array, "batch seq hc hidden"],
        post: Float[Array, "batch seq hc"],
        comb: Float[Array, "batch seq hc hc"],
    ) -> Float[Array, "batch seq hc hidden"]:
        """Write a sub-layer output onto the streams with this connection's kernel choice.

        With ``fused_kernel="none"`` this is exactly :func:`manifold_residual_write` at this module's
        ``precision`` (using the fused 128-bit TileLang ``mhc_expand`` kernel on NVIDIA GPU when available
        and ``FORCE_NATIVE_RUNTIME`` is off); with ``"pallas"`` it runs ejkernel ``mhc_expand`` (Pallas TPU),
        sharded like the streams. When a sublayer has already fused ``post * output`` and returns a 4-D
        ``[B, S, hc, D]`` contribution, this adds ``comb.T @ hidden_streams`` without re-applying ``post``.

        Args:
            hidden_streams: Original residual streams ``[B, S, hc, D]``.
            sublayer_output: Sub-layer result ``[B, S, D]`` or pre-expanded ``post * output`` ``[B, S, hc, D]``.
            post: Write gates ``[B, S, hc]``.
            comb: Stream mixer ``[B, S, hc, hc]``, indexed ``[source, target]``.

        Returns:
            Updated streams ``[B, S, hc, D]`` in the stream dtype.
        """
        if comb is None and post.ndim == 3:
            # ``post`` is the gate table of the APPROXIMATE prefill read (see :meth:`_prefill_read`).
            return self._prefill_write(hidden_streams, sublayer_output, post)
        if comb is None:
            # ``post`` is the gate table of the APPROXIMATE decode read (see :meth:`_decode_read`).
            return self._decode_write(hidden_streams, sublayer_output, post)
        if sublayer_output.ndim == hidden_streams.ndim:
            return manifold_residual_write(hidden_streams, sublayer_output, post, comb, precision=self.precision)
        if self.fused_kernel == "pallas":
            jax_mesh, spec = self._fused_specs(hidden_streams)
            expand_op = _mhc_op("mhc_expand", self.mesh_source)
            if jax_mesh is None:
                return expand_op(hidden_streams, sublayer_output, post, comb, cfg=self._fused_cfg())
            token, matrix = Ps(spec[0], spec[1], None), Ps(spec[0], spec[1], None, None)
            return expand_op(
                hidden_streams,
                sublayer_output,
                post,
                comb,
                cfg=self._fused_cfg(),
                mesh=jax_mesh,
                in_specs=(spec, Ps(spec[0], spec[1], spec[3]), token, matrix),
                out_specs=spec,
            )
        from easydel.utils.inference_mode import is_inference_mode

        if (
            is_inference_mode()
            and _gpu_tilelang_available()
            and hidden_streams.ndim == 4
            and not _is_batch_or_jvp_tracer(hidden_streams, sublayer_output, post, comb)
        ):
            return self._gpu_tilelang_expand(hidden_streams, sublayer_output, post, comb)
        return manifold_residual_write(hidden_streams, sublayer_output, post, comb, precision=self.precision)

    def coefficients(self, hidden_streams: Float[Array, "batch seq hc hidden"]) -> tuple[Array, Array, Array]:
        """Return ``(pre, post, comb)`` in fp32 without collapsing the streams.

        DeepSeek-V4.1 applies each sublayer's ``pre`` one sublayer later (attention collapses with the previous
        FFN's ``pre``), so it needs the read gates separately from the collapse :meth:`forward` performs.

        Args:
            hidden_streams: Explicit residual streams ``[B, S, hc, D]``.

        Returns:
            Read gates ``[B, S, hc]``, write gates ``[B, S, hc]`` and the doubly-stochastic mixer
            ``[B, S, hc, hc]``, all fp32.
        """
        hc = self.hc_mult
        eps = self.hc_eps
        batch, seq = hidden_streams.shape[:2]
        jax_mesh, stream_spec = _stream_layout(self.mesh_source, hidden_streams.shape, arr=hidden_streams)
        mix_logits = _project_streams(
            hidden_streams,
            self.fn.value,
            self.rms_norm_eps,
            self.precision,
            jax_mesh,
            stream_spec,
            mesh_source=self.mesh_source,
        )
        # Named so selective remat can keep the tiny [B, S, (hc+2)*hc] logits
        # and coefficients instead of replaying the projection and Sinkhorn.
        mix_logits = checkpoint_name(mix_logits, "mhc_logits")
        base = self.base.value.astype(jnp.float32)
        scale = self.scale.value.astype(jnp.float32)
        if self.use_fused_coefficients:
            coeff_op = _mhc_op("mhc_coefficients", self.mesh_source)

            def coefficients(logits, b, s):
                return coeff_op(logits, b, s, hc_mult=hc, n_iters=self.hc_sinkhorn_iters, eps=eps)

            backend = jax.default_backend()
            use_smap, can_run = _needs_shard_map(jax_mesh)
            if use_smap and backend in ("tpu", "gpu", "cuda"):
                # Same token-local coefficient layout as the unfused Sinkhorn (required for TPU
                # Mosaic and multi-GPU TileLang FFI custom calls).
                token_spec = Ps(stream_spec[0], stream_spec[1], None) if stream_spec is not None else Ps()
                matrix_spec = Ps(stream_spec[0], stream_spec[1], None, None) if stream_spec is not None else Ps()
                pre, post, comb = jax.shard_map(
                    coefficients,
                    mesh=jax_mesh,
                    in_specs=(token_spec, Ps(), Ps()),
                    out_specs=(token_spec, token_spec, matrix_spec),
                    check_vma=False,
                )(mix_logits, base, scale)
            elif not can_run and backend in ("gpu", "cuda"):
                pre, post, comb = coeff_op(
                    mix_logits, base, scale, hc_mult=hc, n_iters=self.hc_sinkhorn_iters, eps=eps, platform="xla"
                )
            else:
                pre, post, comb = coefficients(mix_logits, base, scale)
        else:
            # Apply the three scales in one vector operation. This also avoids the
            # three scalar-pad cotangents whose combined bf16 conversion mislowers
            # for small token-sharded shapes on JAX 0.11.2 / TPU.
            scale_indices = jnp.asarray([0] * hc + [1] * hc + [2] * (hc * hc))
            gated_logits = mix_logits * scale[scale_indices] + base
            pre = jax.nn.sigmoid(gated_logits[..., :hc]) + eps
            post = 2.0 * jax.nn.sigmoid(gated_logits[..., hc : 2 * hc])
            comb_logits = gated_logits[..., 2 * hc :].reshape(batch, seq, hc, hc)
            comb = jax.nn.softmax(comb_logits, axis=-1) + eps
            sinkhorn_op = _mhc_op("sinkhorn_knopp", self.mesh_source)

            backend = jax.default_backend()
            use_smap, can_run = _needs_shard_map(jax_mesh)
            if use_smap and backend in ("tpu", "gpu", "cuda"):
                # Mosaic and multi-GPU TileLang FFI need a manual partition boundary. Each token's full small
                # matrix stays local, but token partitions must not be all-gathered
                # across batch/sequence axes merely to run Sinkhorn.
                coeff_spec = Ps(stream_spec[0], stream_spec[1], None, None) if stream_spec is not None else Ps()
                comb = jax.lax.with_sharding_constraint(comb, NamedSharding(jax_mesh, coeff_spec))
                comb = jax.shard_map(
                    lambda c: sinkhorn_op(c, self.hc_sinkhorn_iters, eps),
                    mesh=jax_mesh,
                    in_specs=(coeff_spec,),
                    out_specs=coeff_spec,
                    check_vma=False,
                )(comb)
            elif not can_run and backend in ("gpu", "cuda"):
                comb = sinkhorn_op(comb, self.hc_sinkhorn_iters, eps, platform="xla")
            else:
                comb = sinkhorn_op(comb, self.hc_sinkhorn_iters, eps)

        return checkpoint_name((pre, post, comb), "mhc_coefficients")


def manifold_collapse(
    pre: Float[Array, "batch seq hc"], hidden_streams: Float[Array, "batch seq hc hidden"]
) -> Float[Array, "batch seq hidden"]:
    """Read-weighted stream sum ``sum_h pre[..., h] * streams[..., h, :]`` in fp32, cast to the stream dtype.

    Args:
        pre: Read gates ``[B, S, hc]`` (fp32).
        hidden_streams: Residual streams ``[B, S, hc, D]``.

    Returns:
        Collapsed sublayer input ``[B, S, D]`` in ``hidden_streams.dtype``.
    """
    collapsed = jnp.sum(pre[..., None] * hidden_streams.astype(jnp.float32), axis=2)
    return collapsed.astype(hidden_streams.dtype)


class ManifoldHyperHead(spx.Module):
    """Learned final stream collapse with direct ``hc_fn/base/scale`` leaves."""

    def __init__(
        self,
        config: ManifoldHyperConnectionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the learned head with checkpoint-compatible parameters.

        Args:
            config: Scalar manifold settings; ``iters`` is unused by the head.
            dtype: Activation dtype metadata; gating math always uses fp32.
            param_dtype: Parameter storage dtype.
            precision: Precision of the learned projection matmul.
            rngs: Random streams consumed in ``hc_fn/base/scale`` order.
        """
        from easydel.infra.utils import ArrayParam

        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.hc_mult = config.hc_mult
        self.hc_eps = config.eps
        self.rms_norm_eps = config.norm_eps
        self.hc_fn = ArrayParam.bound(
            shape=(self.hc_mult, self.hc_mult * config.hidden_size),
            dtype=param_dtype,
            init_method="normal",
            init_kwargs={"stddev": config.initializer},
            key=rngs.param,
        )
        self.hc_base = ArrayParam.bound(shape=(self.hc_mult,), dtype=param_dtype, init_method="zeros", key=rngs.param)
        self.hc_scale = ArrayParam.bound(shape=(1,), dtype=param_dtype, init_method="ones", key=rngs.param)

    def forward(self, x: Float[Array, "batch seq hc hidden"]) -> Float[Array, "batch seq hidden"]:
        """Collapse explicit streams using learned scalar read gates.

        Args:
            x: Residual streams ``[B, S, hc, D]``.

        Returns:
            Weighted stream sum ``[B, S, D]`` in the input dtype.
        """
        flat = _normalized_flat_streams(x, self.rms_norm_eps)
        mixes = jnp.matmul(flat, self.hc_fn.value.astype(jnp.float32).T, precision=self.precision)
        pre = jax.nn.sigmoid(mixes * self.hc_scale.value.astype(jnp.float32) + self.hc_base.value.astype(jnp.float32))
        pre = pre + self.hc_eps
        return jnp.sum(pre[..., None] * x.astype(jnp.float32), axis=2).astype(x.dtype)


def mean_hyper_head(hidden_streams: Float[Array, "batch seq hc hidden"]) -> Float[Array, "batch seq hidden"]:
    """Collapse streams by their unweighted mean, without learned parameters.

    Args:
        hidden_streams: Residual streams ``[B, S, hc, D]``.

    Returns:
        Mean stream ``[B, S, D]`` in the input dtype, using JAX mean semantics.
    """
    return jnp.mean(hidden_streams, axis=2)


class MeanHyperHead(spx.Module):
    """Parameter-free module form of :func:`mean_hyper_head`."""

    def forward(self, hidden_streams: Float[Array, "batch seq hc hidden"]) -> Float[Array, "batch seq hidden"]:
        """Return the unweighted stream mean, preserving the input dtype."""
        return mean_hyper_head(hidden_streams)


def manifold_residual_write(
    hidden_streams: Float[Array, "batch seq hc hidden"],
    sublayer_output: Float[Array, "batch seq hidden"] | Float[Array, "batch seq hc hidden"],
    post: Float[Array, "batch seq hc"],
    comb: Float[Array, "batch seq hc hc"],
    *,
    precision: jax.lax.PrecisionLike = None,
) -> Float[Array, "batch seq hc hidden"]:
    """Write a sub-layer output onto transposed-mixer residual streams.

    Args:
        hidden_streams: Original residual streams ``[B, S, hc, D]``.
        sublayer_output: Sub-layer result ``[B, S, D]``, or an already-expanded
            ``post * output`` tensor ``[B, S, hc, D]`` produced by a sublayer
            that fused the write gate into its own backward pass.
        post: Scalar write gates ``[B, S, hc]``.
        comb: Stream mixer ``[B, S, hc, hc]``, indexed as ``[source, target]``.
        precision: Einsum precision for the transposed stream mix.

    Returns:
        ``post * output + comb.T @ streams``. Gates and mixer are cast to the
        residual dtype *before* multiplication, matching low-precision residual
        arithmetic rather than computing in fp32 and casting the result.
    """
    dtype = hidden_streams.dtype
    mixed = jnp.einsum("bsji,bsjd->bsid", comb.astype(dtype), hidden_streams, precision=precision)
    if sublayer_output.ndim == hidden_streams.ndim:
        return sublayer_output.astype(dtype) + mixed
    return post.astype(dtype)[..., None] * sublayer_output[..., None, :] + mixed
