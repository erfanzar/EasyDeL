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

"""Manifold-constrained hyper-connections over explicit residual streams."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass

import jax
import spectrax as spx
from eformer import common_types
from ejkernel.modules import MHCFusedConfig, mhc_decode_supports, mhc_prefill_supports
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array, Float


class HyperStreamSharding(common_types.DynamicShardingAxes):
    """Logical layout of ``[batch, sequence, stream, hidden]`` residuals."""

    axes: tp.ClassVar = [common_types.BATCH, common_types.QUERY_LENGTH, common_types.EMPTY, common_types.EMBED]
    mode: tp.ClassVar = 1


def _mhc_op(name: str, mesh_source: object | None = None):
    from easydel.operations import resolve_operation

    return resolve_operation(name, mesh_source if hasattr(mesh_source, "operation_configs") else None)


def _axis_names(entry: tp.Any) -> tuple[str, ...]:
    return entry if isinstance(entry, tuple) else (() if entry is None else (entry,))


def _axis_size(mesh: tp.Any, entry: tp.Any) -> int:
    total = 1
    for name in _axis_names(entry):
        total *= mesh.shape[name]
    return total


def _stream_layout(mesh_source: object | None, shape: tuple[int, ...], *, arr: Array | None = None):
    """Resolve the current stage-local mesh and optional logical stream layout dynamically."""
    raw_mesh = getattr(mesh_source, "mesh", mesh_source)
    if raw_mesh is None:
        return None, None
    mesh = spx.get_current_stage_mesh(raw_mesh, arr=arr, raise_error=False) or getattr(raw_mesh, "jax_mesh", raw_mesh)
    resolver = getattr(mesh_source, "runtime_sharding_resolver", None)
    if mesh is None or resolver is None:
        return mesh, None
    return mesh, resolver.with_mesh(mesh).resolve(dynamic_axes=HyperStreamSharding, shape=shape)


def _run_maybe_sharded(fn, mesh, in_specs, out_specs, *args):
    if mesh is None:
        return fn(*args)
    return jax.shard_map(fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False)(*args)


@dataclass(frozen=True)
class ManifoldHyperConnectionConfig:
    """Scalar settings shared by :class:`ManifoldHyperConnection` and :class:`ManifoldHyperHead`."""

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
        """Read the standard ``hc_*`` model-config fields (DeepSeek-V4 / V4.1, GLM-5-Next)."""
        fused = config.hc_use_fused_coefficients
        return cls(
            hidden_size=config.hidden_size,
            hc_mult=config.hc_mult,
            eps=config.hc_eps,
            norm_eps=config.rms_norm_eps,
            iters=config.hc_sinkhorn_iters,
            initializer=config.initializer_range,
            use_fused_coefficients=jax.default_backend() == "tpu" if fused is None else bool(fused),
            decode_fused_kernels=bool(getattr(config, "hc_decode_fused_kernels", False)),
            prefill_fused_kernels=bool(getattr(config, "hc_prefill_fused_kernels", False)),
        )


def _normalized_flat_streams(x: Array, eps: float) -> Array:
    """Flatten streams and apply unweighted RMSNorm in fp32."""
    flat = x.reshape(*x.shape[:2], -1).astype(jnp.float32)
    return flat * jax.lax.rsqrt(jnp.mean(jnp.square(flat), axis=-1, keepdims=True) + eps)


def _project_streams(x: Array, weight: Array, eps: float, precision, mesh, spec) -> Array:
    """Project feature-sharded streams without flattening the global activation."""
    feature = spec[3] if spec is not None else None
    axes = tuple(axis for axis in _axis_names(feature) if mesh.shape[axis] > 1)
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

    width, global_width = weight.shape[0], x.shape[2] * x.shape[3]

    def project(local_x, local_weight):
        flat = local_x.reshape(*local_x.shape[:2], -1)
        square_sum = jax.lax.psum(jnp.sum(jnp.square(flat.astype(jnp.float32)), axis=-1, keepdims=True), axes)
        logits = jnp.matmul(
            flat.astype(compute_dtype),
            local_weight.reshape(width, -1).astype(compute_dtype).T,
            precision=precision,
            preferred_element_type=jnp.float32,
        )
        return jax.lax.psum(logits, axes) * jax.lax.rsqrt(square_sum / global_width + eps)

    return jax.shard_map(
        project,
        mesh=mesh,
        in_specs=(spec, Ps(None, None, feature)),
        out_specs=Ps(spec[0], spec[1], None),
        check_vma=False,
    )(x, weight.reshape(width, x.shape[2], x.shape[3]))


class ManifoldHyperConnection(spx.Module):
    """Learned read/write gates and a doubly-stochastic residual mixer (direct ``fn``, ``base``, ``scale`` leaves)."""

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
        """Return ``(post, comb, collapsed)`` for streams ``[B, S, hc, D]``."""
        if self.fused_kernel == "pallas":
            return self._fused_forward(hidden_streams)
        for mode in ("decode", "prefill"):
            result = self._serving_read(hidden_streams, mode=mode)
            if result is not None:
                return result
        pre, post, comb = self.coefficients(hidden_streams)
        return post, comb, manifold_collapse(pre, hidden_streams)

    def _serving_layout(self, hidden_streams: Array, *, mode: tp.Literal["decode", "prefill"]):
        """Resolve ``(jax_mesh, stream_spec, manual_spec, feature_axes)`` for fused decode/prefill kernels, else ``None``."""
        from easydel.utils.inference_mode import is_inference_mode

        enabled = self.decode_fused_kernels if mode == "decode" else self.prefill_fused_kernels
        if not (enabled and is_inference_mode() and jax.default_backend() == "tpu") or hidden_streams.ndim != 4:
            return None
        batch, seq, hc, width = hidden_streams.shape
        jax_mesh, stream_spec = _stream_layout(self.mesh_source, hidden_streams.shape, arr=hidden_streams)
        supports = mhc_decode_supports if mode == "decode" else mhc_prefill_supports
        if jax_mesh is None or getattr(jax_mesh, "size", 1) <= 1:
            return (jax_mesh, stream_spec, None, ()) if supports(batch * seq, hc, width) else None

        manual = Ps(*(tuple(stream_spec or ()) + (None,) * (4 - len(stream_spec or ()))))
        s0, s1, s2, s3 = (_axis_size(jax_mesh, manual[i]) for i in range(4))
        if s2 > 1 or batch % s0 or seq % s1:
            return None
        if mode == "decode" and s3 > 1:
            return None
        if mode == "prefill" and width % s3:
            return None
        if not supports((batch // s0) * (seq // s1), hc, width // s3):
            return None
        axes = tuple(name for name in _axis_names(manual[3]) if jax_mesh.shape[name] > 1)
        return jax_mesh, stream_spec, manual, axes

    def _serving_read(
        self, hidden_streams: Array, *, mode: tp.Literal["decode", "prefill"]
    ) -> tuple[Array, None, Array] | None:
        layout = self._serving_layout(hidden_streams, mode=mode)
        if layout is None:
            return None
        jax_mesh, stream_spec, manual, axes = layout
        base, scale = self.base.value.astype(jnp.float32), self.scale.value.astype(jnp.float32)
        iters, eps = self.hc_sinkhorn_iters, self.hc_eps
        mesh_for_map = jax_mesh if manual is not None else None

        if mode == "decode":
            logits = _project_streams(
                hidden_streams, self.fn.value, self.rms_norm_eps, self.precision, jax_mesh, stream_spec
            )
            decode_read_op = _mhc_op("mhc_decode_read", self.mesh_source)

            def run_decode(lg, b, s, streams):
                lb, ls, _, width = streams.shape
                table, collapsed = decode_read_op(
                    lg.reshape(lb * ls, -1), b, s, streams.reshape(lb * ls, -1), n_iters=iters, eps=eps
                )
                return table.reshape(table.shape[0], lb, ls, -1), collapsed.reshape(lb, ls, width)

            table, collapsed = _run_maybe_sharded(
                run_decode,
                mesh_for_map,
                (Ps(manual[0], manual[1], None), Ps(), Ps(), manual) if manual is not None else None,
                (Ps(None, manual[0], manual[1], None), Ps(manual[0], manual[1], None)) if manual is not None else None,
                logits,
                base,
                scale,
                hidden_streams,
            )
            return table, None, collapsed

        hc, width = hidden_streams.shape[2], hidden_streams.shape[3]
        fn = self.fn.value.reshape(-1, hc, width)
        prefill_project_op = _mhc_op("mhc_prefill_project", self.mesh_source)
        prefill_read_op = _mhc_op("mhc_prefill_read", self.mesh_source)
        read_kw = dict(global_width=hc * width, norm_eps=self.rms_norm_eps, n_iters=iters, eps=eps)

        def run_prefill(streams, weight, b, s):
            lb, ls, lhc, lw = streams.shape
            flat = streams.reshape(lb * ls, lhc * lw)
            stats = prefill_project_op(flat, weight.reshape(weight.shape[0], -1))
            if axes:
                stats = jax.lax.psum(stats, axes)
            table, collapsed = prefill_read_op(stats, b, s, flat, **read_kw)
            return table.reshape(lb, ls, -1), collapsed.reshape(lb, ls, lw)

        table, collapsed = _run_maybe_sharded(
            run_prefill,
            mesh_for_map,
            (manual, Ps(None, None, manual[3]), Ps(), Ps()) if manual is not None else None,
            (Ps(manual[0], manual[1], None), Ps(manual[0], manual[1], manual[3])) if manual is not None else None,
            hidden_streams,
            fn,
            base,
            scale,
        )
        return table, None, collapsed

    def _serving_write(
        self, hidden_streams: Array, sublayer_output: Array, table: Array, *, mode: tp.Literal["decode", "prefill"]
    ) -> Array:
        layout = self._serving_layout(hidden_streams, mode=mode)
        if layout is None:
            msg = (
                "residual_write got comb=None (a decode gate table) outside the decode-kernel path"
                if mode == "decode"
                else "residual_write got a prefill gate table outside the prefill-kernel path"
            )
            raise ValueError(msg)
        jax_mesh, _, manual, _ = layout
        write_op = _mhc_op(f"mhc_{mode}_write", self.mesh_source)

        def run(streams, out, gates):
            lb, ls, lhc, lw = streams.shape
            g = gates.reshape(gates.shape[0], lb * ls, -1) if mode == "decode" else gates.reshape(lb * ls, -1)
            return write_op(streams.reshape(lb * ls, lhc * lw), out.reshape(lb * ls, lw), g).reshape(lb, ls, lhc, lw)

        in_specs = (
            (
                manual,
                Ps(manual[0], manual[1], None if mode == "decode" else manual[3]),
                Ps(None, manual[0], manual[1], None) if mode == "decode" else Ps(manual[0], manual[1], None),
            )
            if manual is not None
            else None
        )
        return _run_maybe_sharded(
            run, jax_mesh if manual is not None else None, in_specs, manual, hidden_streams, sublayer_output, table
        )

    def _fused_cfg(self) -> MHCFusedConfig:
        return MHCFusedConfig(
            platform="pallas",
            backend="tpu",
            tile_rows=self.fused_tile_rows,
            fn_pieces=self.fused_fn_pieces,
            grad_pieces=self.fused_fn_pieces,
        )

    def _fused_specs(self, hidden_streams: Array):
        jax_mesh, stream_spec = _stream_layout(self.mesh_source, hidden_streams.shape, arr=hidden_streams)
        if jax_mesh is None or getattr(jax_mesh, "size", 1) <= 1:
            return None, None
        stream_spec = Ps() if stream_spec is None else stream_spec
        return jax_mesh, Ps(*(tuple(stream_spec) + (None,) * (4 - len(stream_spec))))

    def _fused_forward(self, hidden_streams: Array) -> tuple[Array, Array, Array]:
        fn3 = self.fn.value.reshape(-1, self.hc_mult, hidden_streams.shape[-1])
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
        """Return ``post`` cast to stream dtype when a sublayer may fuse ``post * output``, else ``None``."""
        if comb is None or self.fused_kernel == "pallas":
            return None
        from easydel.infra.sharding import is_mpmd_mesh

        if is_mpmd_mesh(getattr(self.mesh_source, "mesh", self.mesh_source)):
            return None
        return post.astype(hidden_streams.dtype)

    def residual_write(
        self,
        hidden_streams: Float[Array, "batch seq hc hidden"],
        sublayer_output: Float[Array, "batch seq hidden"] | Float[Array, "batch seq hc hidden"],
        post: Float[Array, "batch seq hc"],
        comb: Float[Array, "batch seq hc hc"],
    ) -> Float[Array, "batch seq hc hidden"]:
        """Write a sub-layer output onto the streams with this connection's kernel choice."""
        if comb is None:
            return self._serving_write(
                hidden_streams, sublayer_output, post, mode="prefill" if post.ndim == 3 else "decode"
            )
        if self.fused_kernel != "pallas" or sublayer_output.ndim == hidden_streams.ndim:
            return manifold_residual_write(hidden_streams, sublayer_output, post, comb, precision=self.precision)
        jax_mesh, spec = self._fused_specs(hidden_streams)
        expand_op = _mhc_op("mhc_expand", self.mesh_source)
        if jax_mesh is None:
            return expand_op(hidden_streams, sublayer_output, post, comb, cfg=self._fused_cfg())
        return expand_op(
            hidden_streams,
            sublayer_output,
            post,
            comb,
            cfg=self._fused_cfg(),
            mesh=jax_mesh,
            in_specs=(spec, Ps(spec[0], spec[1], spec[3]), Ps(spec[0], spec[1], None), Ps(spec[0], spec[1], None, None)),
            out_specs=spec,
        )

    def coefficients(self, hidden_streams: Float[Array, "batch seq hc hidden"]) -> tuple[Array, Array, Array]:
        """Return ``(pre, post, comb)`` in fp32 without collapsing the streams."""
        hc, eps = self.hc_mult, self.hc_eps
        batch, seq = hidden_streams.shape[:2]
        jax_mesh, stream_spec = _stream_layout(self.mesh_source, hidden_streams.shape, arr=hidden_streams)
        mix_logits = checkpoint_name(
            _project_streams(hidden_streams, self.fn.value, self.rms_norm_eps, self.precision, jax_mesh, stream_spec),
            "mhc_logits",
        )
        base, scale = self.base.value.astype(jnp.float32), self.scale.value.astype(jnp.float32)
        tpu_mesh = (
            jax_mesh
            if (jax_mesh is not None and getattr(jax_mesh, "size", 1) > 1 and jax.default_backend() == "tpu")
            else None
        )
        token_spec = Ps(stream_spec[0], stream_spec[1], None) if stream_spec is not None else Ps()
        matrix_spec = Ps(stream_spec[0], stream_spec[1], None, None) if stream_spec is not None else Ps()

        if self.use_fused_coefficients:
            coeff_op = _mhc_op("mhc_coefficients", self.mesh_source)
            pre, post, comb = _run_maybe_sharded(
                lambda logits, b, s: coeff_op(logits, b, s, hc_mult=hc, n_iters=self.hc_sinkhorn_iters, eps=eps),
                tpu_mesh,
                (token_spec, Ps(), Ps()),
                (token_spec, token_spec, matrix_spec),
                mix_logits,
                base,
                scale,
            )
        else:
            scale_indices = jnp.asarray([0] * hc + [1] * hc + [2] * (hc * hc))
            gated_logits = mix_logits * scale[scale_indices] + base
            pre = jax.nn.sigmoid(gated_logits[..., :hc]) + eps
            post = 2.0 * jax.nn.sigmoid(gated_logits[..., hc : 2 * hc])
            comb = jax.nn.softmax(gated_logits[..., 2 * hc :].reshape(batch, seq, hc, hc), axis=-1) + eps
            sinkhorn_op = _mhc_op("sinkhorn_knopp", self.mesh_source)
            if tpu_mesh is not None:
                comb = jax.lax.with_sharding_constraint(comb, NamedSharding(tpu_mesh, matrix_spec))
            comb = _run_maybe_sharded(
                lambda c: sinkhorn_op(c, self.hc_sinkhorn_iters, eps), tpu_mesh, (matrix_spec,), matrix_spec, comb
            )
        return checkpoint_name((pre, post, comb), "mhc_coefficients")


def manifold_collapse(
    pre: Float[Array, "batch seq hc"], hidden_streams: Float[Array, "batch seq hc hidden"]
) -> Float[Array, "batch seq hidden"]:
    """Read-weighted stream sum ``sum_h pre[..., h] * streams[..., h, :]`` in fp32, cast to the stream dtype."""
    return jnp.sum(pre[..., None] * hidden_streams.astype(jnp.float32), axis=2).astype(hidden_streams.dtype)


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
        """Collapse explicit streams using learned scalar read gates."""
        mixes = jnp.matmul(
            _normalized_flat_streams(x, self.rms_norm_eps),
            self.hc_fn.value.astype(jnp.float32).T,
            precision=self.precision,
        )
        pre = (
            jax.nn.sigmoid(mixes * self.hc_scale.value.astype(jnp.float32) + self.hc_base.value.astype(jnp.float32))
            + self.hc_eps
        )
        return jnp.sum(pre[..., None] * x.astype(jnp.float32), axis=2).astype(x.dtype)


def mean_hyper_head(hidden_streams: Float[Array, "batch seq hc hidden"]) -> Float[Array, "batch seq hidden"]:
    """Collapse streams by their unweighted mean, without learned parameters."""
    return jnp.mean(hidden_streams, axis=2)


class MeanHyperHead(spx.Module):
    """Parameter-free module form of :func:`mean_hyper_head`."""

    def forward(self, hidden_streams: Float[Array, "batch seq hc hidden"]) -> Float[Array, "batch seq hidden"]:
        return mean_hyper_head(hidden_streams)


def manifold_residual_write(
    hidden_streams: Float[Array, "batch seq hc hidden"],
    sublayer_output: Float[Array, "batch seq hidden"] | Float[Array, "batch seq hc hidden"],
    post: Float[Array, "batch seq hc"],
    comb: Float[Array, "batch seq hc hc"],
    *,
    precision: jax.lax.PrecisionLike = None,
) -> Float[Array, "batch seq hc hidden"]:
    """Write ``post * sublayer_output + comb.T @ hidden_streams`` onto residual streams."""
    dtype = hidden_streams.dtype
    mixed = jnp.einsum("bsji,bsjd->bsid", comb.astype(dtype), hidden_streams, precision=precision)
    if sublayer_output.ndim == hidden_streams.ndim:
        return sublayer_output.astype(dtype) + mixed
    return post.astype(dtype)[..., None] * sublayer_output[..., None, :] + mixed
