# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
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

"""Blackwell SM100+ CUTLASS CuTe DSL persistent grouped GEMM kernels.

Provides warp-specialized 2-CTA/1-CTA ``tcgen05`` persistent kernels for
forward/``dlhs`` (:class:`CuteGmmFwdKernel`) and weight-gradient ``drhs``
(:class:`CuteGmmDrhsKernel`) with zero-spill FP32 TMEM accumulation, coalesced
128-bit SMEM/GMEM epilogues, optional fused FP32 activations (``"relu2"``,
``"silu"``, ``"gelu"``), and async Warp-7 128-bit ``STS.128`` SMEM tail-row
zeroing for ragged ``group_sizes`` in ``drhs``.

Note:
    Intentionally omits ``from __future__ import annotations`` so CuTe DSL
    ``@cute.struct``, ``@cute.jit``, and ``@cute.kernel`` inspect live type
    objects at decoration and compilation time.
"""

import functools
import hashlib
import inspect
import os
import threading

os.environ.setdefault("CUTE_DSL_ENABLE_TVM_FFI", "1")

import jax
import jax.numpy as jnp

from ....callib._cute_ffi import preinit_cute_tvm_ffi_cuda_library

_FFI_CACHE_LOCK = threading.Lock()
_FFI_COMPILED_CACHE = {}
_FFI_REGISTERED_TARGETS = set()
_FFI_KEEP_ALIVE = {}

_CUTE_EPILOGUE_FUSE_ACTS = {
    None: 0,
    "relu2": 1,
    "silu": 2,
    "gelu": 3,
}
_CUTE_SUPPORTED_FUSE_ACTS = {
    None: 0,
    "relu2": 1,
    "silu": 2,
    "gelu": 3,
    "swiglu": 4,
    "geglu": 5,
}
_ALL_KNOWN_FUSE_ACTS = frozenset({"relu2", "silu", "gelu", "swiglu", "geglu"})
_GATED_FUSE_ACTS = frozenset({"swiglu", "geglu"})
_MAX_PACKED_DIM = 4095 * 128  # 12-bit packed n_tile index with bn_tile >= 128


try:
    import cuda.bindings.driver as _cuda_drv
    import cutlass as _cutlass
    import cutlass.cute as _cute
    import cutlass.pipeline as _cu_pipe
    import cutlass.utils as _cu_utils
    import jax_tvm_ffi as _jax_tvm_ffi
    from cutlass._mlir import ir as _mlir_ir
    from cutlass._mlir.dialects import llvm as _mlir_llvm
    from cutlass.cute.nvgpu import cpasync as _cpasync
    from cutlass.cute.nvgpu import tcgen05 as _tcgen05
    from cutlass.cutlass_dsl import dsl_user_op as _dsl_user_op

    _sm100_utils = None
    for _mod_path in ("cutlass.utils.blackwell_helpers", "cutlass.utils.sm100"):
        try:
            _sm100_utils = __import__(_mod_path, fromlist=["*"])
            break
        except Exception:
            continue
    _HAS_CUTLASS_SM100 = _sm100_utils is not None and hasattr(_sm100_utils, "make_smem_layout_a")
    _CUTLASS_IMPORT_ERR = None
except Exception as _exc:  # pragma: no cover
    _HAS_CUTLASS_SM100 = False
    _CUTLASS_IMPORT_ERR = _exc
    _cuda_drv = None
    _cutlass = None
    _cute = None
    _cu_pipe = None
    _cu_utils = None
    _jax_tvm_ffi = None
    _mlir_ir = None
    _mlir_llvm = None
    _cpasync = None
    _tcgen05 = None
    _dsl_user_op = None
    _sm100_utils = None


def _next_pow2(val):
    if val <= 1:
        return 1
    return 1 << (int(val) - 1).bit_length()


def _normalize_cute_fuse_act(fuse_act):
    """Validate and canonicalize ``fuse_act`` into ``(name, act_mode, is_gated)``.

    Returns ``act_mode >= 0`` for all supported activations (``0..3`` fused
    in the CuTe epilogue, ``4..5`` for gated ``"swiglu"``/``"geglu"`` using
    the 2-CTA CuTe GEMM + FP32 gated activation) and raises ``ValueError``
    for unknown names.
    """
    if fuse_act is None:
        return None, 0, False
    name = str(fuse_act).strip().lower()
    if name not in _ALL_KNOWN_FUSE_ACTS:
        raise ValueError(f"Unsupported fuse_act={fuse_act!r}; expected one of None or {sorted(_ALL_KNOWN_FUSE_ACTS)}.")
    if name in _CUTE_SUPPORTED_FUSE_ACTS:
        return name, _CUTE_SUPPORTED_FUSE_ACTS[name], name in _GATED_FUSE_ACTS
    return name, -1, name in _GATED_FUSE_ACTS


@functools.lru_cache(maxsize=1)
def _get_nvidia_compute_capability():
    """Return integer NVIDIA SM compute capability (e.g. 100 for SM100, 103 for SM103), or ``None``."""
    try:
        if jax.default_backend() != "gpu":
            return None
        devices = jax.devices("gpu")
        if devices:
            dev0 = devices[0]
            kind = str(getattr(dev0, "device_kind", "") or "").upper()
            if (
                kind
                and "NVIDIA" not in kind
                and not any(
                    tag in kind for tag in ("B300", "B200", "GB300", "GB200", "H100", "H200", "A100", "L40", "RTX")
                )
            ):
                return None
            cc = getattr(dev0, "compute_capability", None)
            if cc is not None:
                if isinstance(cc, str) and "." in cc:
                    major, minor = cc.split(".", 1)
                    return int(major) * 10 + int(minor[:1] or 0)
                if isinstance(cc, tuple) and len(cc) >= 2:
                    return int(cc[0]) * 10 + int(cc[1])
                cc_int = round(cc * 10) if isinstance(cc, float) else int(cc)
                return cc_int * 10 if cc_int < 20 else cc_int
        if _cuda_drv is not None:
            err, dev = _cuda_drv.cuDeviceGet(0)
            if int(err) == 0:
                err_maj, maj = _cuda_drv.cuDeviceGetAttribute(
                    _cuda_drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    dev,
                )
                err_min, min_v = _cuda_drv.cuDeviceGetAttribute(
                    _cuda_drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    dev,
                )
                if int(err_maj) == 0 and int(err_min) == 0:
                    return int(maj) * 10 + int(min_v)
    except Exception:
        return None
    return None


@functools.lru_cache(maxsize=1)
def _get_num_sms():
    """Return physical SM count of the active NVIDIA GPU (cached)."""
    try:
        if jax.default_backend() != "gpu":
            return 148
        if _cuda_drv is not None:
            err, dev = _cuda_drv.cuDeviceGet(0)
            if int(err) == 0:
                err2, sm_count = _cuda_drv.cuDeviceGetAttribute(
                    _cuda_drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    dev,
                )
                if int(err2) == 0 and int(sm_count) > 0:
                    return int(sm_count)
        devices = jax.devices("gpu")
        if devices:
            core_count = getattr(devices[0], "core_count", None)
            if isinstance(core_count, int) and core_count > 0:
                return core_count
            kind = str(getattr(devices[0], "device_kind", "") or "").upper()
            if any(tag in kind for tag in ("B300", "B200", "GB300", "GB200")):
                return 148
            if "H100" in kind or "H200" in kind:
                return 132
            if "A100" in kind:
                return 108
    except Exception:
        pass
    return 148


def _get_persistent_num_sms():
    """Return persistent CTA grid budget using all physical SMs (even-aligned for 2-CTA clusters)."""
    num_sms = _get_num_sms()
    if num_sms >= 2:
        num_sms -= num_sms % 2
    return max(2, int(num_sms))


@functools.lru_cache(maxsize=1)
def has_blackwell_cute_gmm_support():
    """Return True when Blackwell SM100+ CuTe DSL ``tcgen05`` grouped GEMM is available."""
    if not _HAS_CUTLASS_SM100:
        return False
    cc = _get_nvidia_compute_capability()
    return cc is not None and cc >= 100


def is_cute_grouped_matmul_eligible(
    m,
    k,
    n,
    num_groups,
    group_sizes_len,
    lhs_dtype,
    rhs_dtype,
    out_dtype,
    *,
    fuse_act=None,
    existing_out=None,
    group_offset=None,
    precision=jax.lax.Precision.DEFAULT,
    interpret=False,
    require_large_m=False,
):
    """Return True when the native Blackwell SM100+ CuTe grouped matmul fast path supports the problem.

    Args:
        m: Total token rows in ``lhs``.
        k: Contraction dimension.
        n: Output feature dimension (unhalved RHS feature dim).
        num_groups: Number of experts in ``rhs``.
        group_sizes_len: Length of ``group_sizes``.
        lhs_dtype: Input activation dtype.
        rhs_dtype: Weight dtype.
        out_dtype: Requested output dtype.
        fuse_act: Optional fused activation name.
        existing_out: Optional pre-existing output accumulator.
        group_offset: Optional sharded group offset.
        precision: JAX matmul precision setting.
        interpret: Whether interpreted debug mode was requested.
        require_large_m: When True (auto-dispatch policy), additionally require
            large-M compute-bound routing (``m >= 4096`` and ``m / num_groups >= 256``).

    Returns:
        ``True`` if the native Blackwell CuTe kernel should execute the call.
    """
    if not has_blackwell_cute_gmm_support():
        return False
    if bool(interpret) or existing_out is not None or group_offset is not None:
        return False
    if precision not in (None, jax.lax.Precision.DEFAULT):
        return False

    bf16 = jnp.dtype(jnp.bfloat16)
    try:
        if jnp.dtype(lhs_dtype) != bf16 or jnp.dtype(rhs_dtype) != bf16 or jnp.dtype(out_dtype) != bf16:
            return False
    except Exception:
        return False

    m_i = int(m)
    k_i = int(k)
    n_i = int(n)
    g_i = int(num_groups)
    gs_len = int(group_sizes_len)

    if m_i < 128 or m_i >= (1 << 31):
        return False
    if k_i < 128 or n_i < 128 or (k_i % 64) != 0 or (n_i % 64) != 0:
        return False
    if k_i > _MAX_PACKED_DIM or n_i > _MAX_PACKED_DIM:
        return False
    if g_i < 1 or g_i > 65535 or gs_len < g_i:
        return False

    if require_large_m:
        if m_i < 4096 or (m_i / float(g_i)) < 256.0:
            return False

    if fuse_act is not None:
        name = str(fuse_act).strip().lower()
        if name not in _CUTE_SUPPORTED_FUSE_ACTS:
            return False
        if name in _GATED_FUSE_ACTS and (n_i % 2) != 0:
            return False

    return True


def _require_cutlass_sm100():
    if not _HAS_CUTLASS_SM100:
        raise RuntimeError(
            f"Blackwell CUTLASS CuTe DSL (tcgen05 + blackwell_helpers + jax_tvm_ffi) required: {_CUTLASS_IMPORT_ERR!r}"
        )


def _dtype_to_cutlass(dtype):
    dt = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): _cutlass.Float16,
        jnp.dtype(jnp.bfloat16): _cutlass.BFloat16,
        jnp.dtype(jnp.float32): _cutlass.Float32,
        jnp.dtype(jnp.int8): _cutlass.Int8,
        jnp.dtype(jnp.uint8): _cutlass.Uint8,
        jnp.dtype(jnp.int32): _cutlass.Int32,
        jnp.dtype(jnp.uint32): _cutlass.Uint32,
        jnp.dtype(jnp.int64): _cutlass.Int64,
    }
    if dt not in mapping:
        raise TypeError(f"Unsupported CuTe dtype: {dt}")
    return mapping[dt]


def _make_fake_tensor(shape, dtype, *, assumed_align=16):
    cdtype = _dtype_to_cutlass(dtype)
    rank = len(shape)
    stride_order = tuple(range(rank - 1, -1, -1))
    return _cute.runtime.make_fake_compact_tensor(
        cdtype,
        tuple(int(d) for d in shape),
        stride_order=stride_order,
        assumed_align=assumed_align,
    )


def _register_tvm_ffi_target(target_name, compiled):
    with _FFI_CACHE_LOCK:
        if target_name in _FFI_REGISTERED_TARGETS:
            return
        preinited = preinit_cute_tvm_ffi_cuda_library(compiled)
        last_err = None
        for platform in ("gpu", "cuda", "CUDA", None):
            kwargs = {"allow_cuda_graph": True}
            if platform is not None:
                kwargs["platform"] = platform
            try:
                _jax_tvm_ffi.register_ffi_target(target_name, preinited, **kwargs)
                _FFI_KEEP_ALIVE[target_name] = preinited
                _FFI_REGISTERED_TARGETS.add(target_name)
                return
            except TypeError:
                kwargs.pop("allow_cuda_graph", None)
                try:
                    _jax_tvm_ffi.register_ffi_target(target_name, preinited, **kwargs)
                    _FFI_KEEP_ALIVE[target_name] = preinited
                    _FFI_REGISTERED_TARGETS.add(target_name)
                    return
                except Exception as exc:
                    last_err = exc
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"Failed to register CuTe TVM-FFI target {target_name}: {last_err!r}") from last_err


def _build_cute_gmm_ffi_call(
    kernel_obj,
    *,
    in_specs,
    out_specs,
    tag,
    input_output_aliases=None,
    compile_options="--enable-tvm-ffi",
):
    """Compile and cache a concrete-shape CuTe TVM-FFI target returning a JAX FFI callable."""
    _require_cutlass_sm100()
    in_sd = tuple(jax.ShapeDtypeStruct(tuple(int(d) for d in s.shape), jnp.dtype(s.dtype)) for s in in_specs)
    out_sd = tuple(jax.ShapeDtypeStruct(tuple(int(d) for d in s.shape), jnp.dtype(s.dtype)) for s in out_specs)
    alias_map = dict(input_output_aliases or {})

    cache_key = (
        tag,
        tuple((s.shape, str(s.dtype)) for s in in_sd),
        tuple((s.shape, str(s.dtype)) for s in out_sd),
        compile_options,
    )

    with _FFI_CACHE_LOCK:
        cached = _FFI_COMPILED_CACHE.get(cache_key)

    if cached is None:
        fake_stream = _cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

        def _spec_align(s: jax.ShapeDtypeStruct) -> int:
            dt = jnp.dtype(s.dtype)
            if len(s.shape) >= 2 and jnp.issubdtype(dt, jnp.floating):
                return 16
            return max(1, int(dt.itemsize))

        in_fake = [_make_fake_tensor(s.shape, s.dtype, assumed_align=_spec_align(s)) for s in in_sd]
        out_fake = [_make_fake_tensor(s.shape, s.dtype, assumed_align=_spec_align(s)) for s in out_sd]
        compiled = _cute.compile(kernel_obj, fake_stream, *in_fake, *out_fake, options=compile_options)
        digest = hashlib.sha256(repr(cache_key).encode("utf-8")).hexdigest()[:24]
        target_name = f"ejkernel_cute_gmm_{tag}_{digest}"
        _register_tvm_ffi_target(target_name, compiled)
        with _FFI_CACHE_LOCK:
            _FFI_COMPILED_CACHE[cache_key] = (target_name, compiled)
    else:
        target_name, _ = cached

    try:
        return jax.ffi.ffi_call(
            target_name,
            result_shape_dtypes=out_sd,
            input_output_aliases=alias_map,
            vmap_method="sequential",
        )
    except TypeError:
        return jax.ffi.ffi_call(
            target_name,
            result_shape_dtypes=out_sd,
            input_output_aliases=alias_map,
        )


def _operand_major_mode():
    if hasattr(_cute.nvgpu, "OperandMajorMode"):
        return _cute.nvgpu.OperandMajorMode
    return _tcgen05.OperandMajorMode


def _permute_tensor(tensor, mode):
    return _cute.make_tensor(tensor.iterator, _cute.select(tensor.layout, mode=mode))


def _resolve_reg_alloc_fns():
    inc = getattr(_cute.arch, "setmaxregister_increase", None) or getattr(_cute.arch, "warpgroup_reg_alloc", None)
    dec = getattr(_cute.arch, "setmaxregister_decrease", None) or getattr(_cute.arch, "warpgroup_reg_dealloc", None)
    return inc, dec


def _resolve_tma_ab_makers():
    make_a = None
    make_b = None
    for mod in (_cute.nvgpu, _cpasync, _tcgen05, _sm100_utils, _cu_utils):
        if mod is None:
            continue
        if make_a is None and hasattr(mod, "make_tiled_tma_atom_A"):
            make_a = mod.make_tiled_tma_atom_A
        if make_b is None and hasattr(mod, "make_tiled_tma_atom_B"):
            make_b = mod.make_tiled_tma_atom_B
    if make_a is None or make_b is None:
        raise RuntimeError("Unable to locate make_tiled_tma_atom_A / make_tiled_tma_atom_B.")
    return make_a, make_b


def _make_mma_op_bf16(mma_tiler_mn, cta_group, a_source, a_major, b_major):
    if _sm100_utils is not None and hasattr(_sm100_utils, "make_trivial_tiled_mma"):
        return _sm100_utils.make_trivial_tiled_mma(
            _cutlass.BFloat16,
            _cutlass.BFloat16,
            a_major,
            b_major,
            _cutlass.Float32,
            cta_group,
            mma_tiler_mn,
            a_source,
        )
    op = _tcgen05.MmaF16BF16Op(
        _cutlass.BFloat16,
        _cutlass.Float32,
        (mma_tiler_mn[0], mma_tiler_mn[1], 16),
        cta_group,
        a_source,
        a_major,
        b_major,
    )
    return _cute.make_tiled_mma(op)


def _alloc_smem_tensor(smem, dtype, layout, byte_alignment=1024):
    if hasattr(layout, "outer") and hasattr(layout, "inner"):
        return smem.allocate_tensor(
            element_type=dtype,
            layout=layout.outer,
            byte_alignment=byte_alignment,
            swizzle=layout.inner,
        )
    return smem.allocate_tensor(dtype, layout, byte_alignment=byte_alignment)


def _make_sw128_k_layout(rows, cols, stages=None):
    atom = _tcgen05.make_smem_layout_atom(_tcgen05.SmemLayoutAtomKind.K_SW128, _cutlass.BFloat16)
    if stages is None:
        return _cute.tile_to_shape(atom, (rows, cols), order=(0, 1))
    return _cute.tile_to_shape(atom, (rows, cols, stages), order=(0, 1, 2))


def _build_cvt8_ptx_body(fuse_act):
    """Build fused 8x FP32 -> 4x BF16x2 + 128-bit ``STS.128`` PTX epilogue body."""
    if fuse_act is None:
        return (
            "{\n"
            "  .reg .b32 p0, p1, p2, p3;\n"
            "  cvt.rn.bf16x2.f32 p0, $2, $1;\n"
            "  cvt.rn.bf16x2.f32 p1, $4, $3;\n"
            "  cvt.rn.bf16x2.f32 p2, $6, $5;\n"
            "  cvt.rn.bf16x2.f32 p3, $8, $7;\n"
            "  st.shared::cta.v4.u32 [$0], {p0, p1, p2, p3};\n"
            "}"
        )
    if fuse_act == "relu2":
        lines = ["{", "  .reg .f32 a0, a1, a2, a3, a4, a5, a6, a7;", "  .reg .b32 p0, p1, p2, p3;"]
        for i in range(8):
            lines.append(f"  max.f32 a{i}, ${i + 1}, 0f00000000;")
            lines.append(f"  mul.rn.f32 a{i}, a{i}, a{i};")
        lines.extend(
            [
                "  cvt.rn.bf16x2.f32 p0, a1, a0;",
                "  cvt.rn.bf16x2.f32 p1, a3, a2;",
                "  cvt.rn.bf16x2.f32 p2, a5, a4;",
                "  cvt.rn.bf16x2.f32 p3, a7, a6;",
                "  st.shared::cta.v4.u32 [$0], {p0, p1, p2, p3};",
                "}",
            ]
        )
        return "\n".join(lines)
    if fuse_act == "silu":
        lines = ["{", "  .reg .f32 a0, a1, a2, a3, a4, a5, a6, a7, t;", "  .reg .b32 p0, p1, p2, p3;"]
        for i in range(8):
            lines.append(f"  mul.rn.f32 t, ${i + 1}, 0fBFB8AA3B;")
            lines.append("  ex2.approx.ftz.f32 t, t;")
            lines.append("  add.rn.f32 t, t, 0f3F800000;")
            lines.append("  rcp.approx.ftz.f32 t, t;")
            lines.append(f"  mul.rn.f32 a{i}, ${i + 1}, t;")
        lines.extend(
            [
                "  cvt.rn.bf16x2.f32 p0, a1, a0;",
                "  cvt.rn.bf16x2.f32 p1, a3, a2;",
                "  cvt.rn.bf16x2.f32 p2, a5, a4;",
                "  cvt.rn.bf16x2.f32 p3, a7, a6;",
                "  st.shared::cta.v4.u32 [$0], {p0, p1, p2, p3};",
                "}",
            ]
        )
        return "\n".join(lines)
    if fuse_act == "gelu":
        lines = ["{", "  .reg .f32 a0, a1, a2, a3, a4, a5, a6, a7, x2, u, hx;", "  .reg .b32 p0, p1, p2, p3;"]
        for i in range(8):
            lines.append(f"  mul.rn.f32 x2, ${i + 1}, ${i + 1};")
            lines.append("  fma.rn.f32 u, 0f3D372713, x2, 0f3F800000;")
            lines.append(f"  mul.rn.f32 u, u, ${i + 1};")
            lines.append("  mul.rn.f32 u, u, 0f3F4C422A;")
            lines.append("  tanh.approx.f32 u, u;")
            lines.append(f"  mul.rn.f32 hx, ${i + 1}, 0f3F000000;")
            lines.append(f"  fma.rn.f32 a{i}, hx, u, hx;")
        lines.extend(
            [
                "  cvt.rn.bf16x2.f32 p0, a1, a0;",
                "  cvt.rn.bf16x2.f32 p1, a3, a2;",
                "  cvt.rn.bf16x2.f32 p2, a5, a4;",
                "  cvt.rn.bf16x2.f32 p3, a7, a6;",
                "  st.shared::cta.v4.u32 [$0], {p0, p1, p2, p3};",
                "}",
            ]
        )
        return "\n".join(lines)
    raise ValueError(f"Unsupported fuse_act for CuTe PTX epilogue: {fuse_act!r}")


def _build_cvt2_pack_f32_ptx_body(fuse_act):
    """Build pure-ALU (no ``~{memory}``) PTX converting 2x FP32 -> packed BF16x2 in FP32 reg."""
    if fuse_act is None:
        return "{\n  .reg .b32 o0;\n  cvt.rn.bf16x2.f32 o0, $2, $1;\n  mov.b32 $0, o0;\n}"
    if fuse_act == "relu2":
        return (
            "{\n"
            "  .reg .f32 a0, a1;\n"
            "  .reg .b32 o0;\n"
            "  max.f32 a0, $1, 0f00000000;\n"
            "  mul.rn.f32 a0, a0, a0;\n"
            "  max.f32 a1, $2, 0f00000000;\n"
            "  mul.rn.f32 a1, a1, a1;\n"
            "  cvt.rn.bf16x2.f32 o0, a1, a0;\n"
            "  mov.b32 $0, o0;\n"
            "}"
        )
    if fuse_act == "silu":
        return (
            "{\n"
            "  .reg .f32 a0, a1, t0, t1;\n"
            "  .reg .b32 o0;\n"
            "  mul.rn.f32 t0, $1, 0fBFB8AA3B;\n"
            "  ex2.approx.ftz.f32 t0, t0;\n"
            "  add.rn.f32 t0, t0, 0f3F800000;\n"
            "  rcp.approx.ftz.f32 t0, t0;\n"
            "  mul.rn.f32 a0, $1, t0;\n"
            "  mul.rn.f32 t1, $2, 0fBFB8AA3B;\n"
            "  ex2.approx.ftz.f32 t1, t1;\n"
            "  add.rn.f32 t1, t1, 0f3F800000;\n"
            "  rcp.approx.ftz.f32 t1, t1;\n"
            "  mul.rn.f32 a1, $2, t1;\n"
            "  cvt.rn.bf16x2.f32 o0, a1, a0;\n"
            "  mov.b32 $0, o0;\n"
            "}"
        )
    if fuse_act == "gelu":
        return (
            "{\n"
            "  .reg .f32 a0, a1, x2, u, hx;\n"
            "  .reg .b32 o0;\n"
            "  mul.rn.f32 x2, $1, $1;\n"
            "  fma.rn.f32 u, 0f3D372713, x2, 0f3F800000;\n"
            "  mul.rn.f32 u, u, $1;\n"
            "  mul.rn.f32 u, u, 0f3F4C422A;\n"
            "  tanh.approx.f32 u, u;\n"
            "  mul.rn.f32 hx, $1, 0f3F000000;\n"
            "  fma.rn.f32 a0, hx, u, hx;\n"
            "  mul.rn.f32 x2, $2, $2;\n"
            "  fma.rn.f32 u, 0f3D372713, x2, 0f3F800000;\n"
            "  mul.rn.f32 u, u, $2;\n"
            "  mul.rn.f32 u, u, 0f3F4C422A;\n"
            "  tanh.approx.f32 u, u;\n"
            "  mul.rn.f32 hx, $2, 0f3F000000;\n"
            "  fma.rn.f32 a1, hx, u, hx;\n"
            "  cvt.rn.bf16x2.f32 o0, a1, a0;\n"
            "  mov.b32 $0, o0;\n"
            "}"
        )
    raise ValueError(f"Unsupported fuse_act for CuTe PTX epilogue: {fuse_act!r}")


def _build_gated_act_fwd_ptx_body(fuse_act: str) -> str:
    """Build 128-bit (8x bf16) single-pass PTX body for fused SwiGLU/GeGLU forward."""
    if fuse_act == "swiglu":
        lines = [
            "{",
            "  .reg .b32 g0, g1, g2, g3, u0, u1, u2, u3, t0, t1;",
            "  .reg .f32 fg, fu, s, o0, o1, tmp;",
            "  ld.global.nc.v4.b32 {g0, g1, g2, g3}, [$0];",
            "  ld.global.nc.v4.b32 {u0, u1, u2, u3}, [$1];",
        ]
        for i in range(4):
            lines.extend(
                [
                    f"  shl.b32 t0, g{i}, 16; mov.b32 fg, t0;",
                    f"  shl.b32 t1, u{i}, 16; mov.b32 fu, t1;",
                    "  mul.rn.f32 tmp, fg, 0fBFB8AA3B;",
                    "  ex2.approx.ftz.f32 tmp, tmp;",
                    "  add.rn.f32 tmp, tmp, 0f3F800000;",
                    "  rcp.approx.ftz.f32 s, tmp;",
                    "  mul.rn.f32 tmp, fg, s;",
                    "  mul.rn.f32 o0, tmp, fu;",
                    f"  and.b32 t0, g{i}, 0xffff0000; mov.b32 fg, t0;",
                    f"  and.b32 t1, u{i}, 0xffff0000; mov.b32 fu, t1;",
                    "  mul.rn.f32 tmp, fg, 0fBFB8AA3B;",
                    "  ex2.approx.ftz.f32 tmp, tmp;",
                    "  add.rn.f32 tmp, tmp, 0f3F800000;",
                    "  rcp.approx.ftz.f32 s, tmp;",
                    "  mul.rn.f32 tmp, fg, s;",
                    "  mul.rn.f32 o1, tmp, fu;",
                    f"  cvt.rn.bf16x2.f32 g{i}, o1, o0;",
                ]
            )
        lines.extend(
            [
                "  st.global.v4.b32 [$2], {g0, g1, g2, g3};",
                "}",
            ]
        )
        return "\n".join(lines)
    if fuse_act == "geglu":
        lines = [
            "{",
            "  .reg .b32 g0, g1, g2, g3, u0, u1, u2, u3, t0, t1;",
            "  .reg .f32 fg, fu, fg2, inner, th, hx, o0, o1, tmp;",
            "  ld.global.nc.v4.b32 {g0, g1, g2, g3}, [$0];",
            "  ld.global.nc.v4.b32 {u0, u1, u2, u3}, [$1];",
        ]
        for i in range(4):
            lines.extend(
                [
                    f"  shl.b32 t0, g{i}, 16; mov.b32 fg, t0;",
                    f"  shl.b32 t1, u{i}, 16; mov.b32 fu, t1;",
                    "  mul.rn.f32 fg2, fg, fg;",
                    "  fma.rn.f32 inner, 0f3D372713, fg2, 0f3F800000;",
                    "  mul.rn.f32 inner, inner, fg;",
                    "  mul.rn.f32 inner, inner, 0f3F4C422A;",
                    "  tanh.approx.f32 th, inner;",
                    "  mul.rn.f32 hx, fg, 0f3F000000;",
                    "  fma.rn.f32 tmp, hx, th, hx;",
                    "  mul.rn.f32 o0, tmp, fu;",
                    f"  and.b32 t0, g{i}, 0xffff0000; mov.b32 fg, t0;",
                    f"  and.b32 t1, u{i}, 0xffff0000; mov.b32 fu, t1;",
                    "  mul.rn.f32 fg2, fg, fg;",
                    "  fma.rn.f32 inner, 0f3D372713, fg2, 0f3F800000;",
                    "  mul.rn.f32 inner, inner, fg;",
                    "  mul.rn.f32 inner, inner, 0f3F4C422A;",
                    "  tanh.approx.f32 th, inner;",
                    "  mul.rn.f32 hx, fg, 0f3F000000;",
                    "  fma.rn.f32 tmp, hx, th, hx;",
                    "  mul.rn.f32 o1, tmp, fu;",
                    f"  cvt.rn.bf16x2.f32 g{i}, o1, o0;",
                ]
            )
        lines.extend(
            [
                "  st.global.v4.b32 [$2], {g0, g1, g2, g3};",
                "}",
            ]
        )
        return "\n".join(lines)
    raise ValueError(f"Unsupported gated act forward PTX: {fuse_act!r}")


def _build_gated_act_bwd_ptx_body(fuse_act: str) -> str:
    """Build 128-bit (8x bf16) single-pass PTX body for fused SwiGLU/GeGLU backward.

    Reads ``gate``, ``up``, and ``dout`` ONCE each and writes ``d_gate`` and
    ``d_up`` directly into the concatenated ``[M, 2*I]`` output buffer,
    eliminating XLA's ``input_concatenate_fusion`` duplicate reads and scalar
    concatenation branch.
    """
    if fuse_act == "swiglu":
        lines = [
            "{",
            "  .reg .b32 g0, g1, g2, g3, u0, u1, u2, u3, d0, d1, d2, d3, t0, t1, t2;",
            "  .reg .f32 fg, fu, fd, s, om_s, sg, dg0, dg1, du0, du1, tmp;",
            "  ld.global.nc.v4.b32 {g0, g1, g2, g3}, [$0];",
            "  ld.global.nc.v4.b32 {u0, u1, u2, u3}, [$1];",
            "  ld.global.nc.v4.b32 {d0, d1, d2, d3}, [$2];",
        ]
        for i in range(4):
            lines.extend(
                [
                    f"  shl.b32 t0, g{i}, 16; mov.b32 fg, t0;",
                    f"  shl.b32 t1, u{i}, 16; mov.b32 fu, t1;",
                    f"  shl.b32 t2, d{i}, 16; mov.b32 fd, t2;",
                    "  mul.rn.f32 tmp, fg, 0fBFB8AA3B;",
                    "  ex2.approx.ftz.f32 tmp, tmp;",
                    "  add.rn.f32 tmp, tmp, 0f3F800000;",
                    "  rcp.approx.ftz.f32 s, tmp;",
                    "  sub.rn.f32 om_s, 0f3F800000, s;",
                    "  fma.rn.f32 tmp, fg, om_s, 0f3F800000;",
                    "  mul.rn.f32 tmp, s, tmp;",
                    "  mul.rn.f32 dg0, fd, fu;",
                    "  mul.rn.f32 dg0, dg0, tmp;",
                    "  mul.rn.f32 sg, fg, s;",
                    "  mul.rn.f32 du0, fd, sg;",
                    f"  and.b32 t0, g{i}, 0xffff0000; mov.b32 fg, t0;",
                    f"  and.b32 t1, u{i}, 0xffff0000; mov.b32 fu, t1;",
                    f"  and.b32 t2, d{i}, 0xffff0000; mov.b32 fd, t2;",
                    "  mul.rn.f32 tmp, fg, 0fBFB8AA3B;",
                    "  ex2.approx.ftz.f32 tmp, tmp;",
                    "  add.rn.f32 tmp, tmp, 0f3F800000;",
                    "  rcp.approx.ftz.f32 s, tmp;",
                    "  sub.rn.f32 om_s, 0f3F800000, s;",
                    "  fma.rn.f32 tmp, fg, om_s, 0f3F800000;",
                    "  mul.rn.f32 tmp, s, tmp;",
                    "  mul.rn.f32 dg1, fd, fu;",
                    "  mul.rn.f32 dg1, dg1, tmp;",
                    "  mul.rn.f32 sg, fg, s;",
                    "  mul.rn.f32 du1, fd, sg;",
                    f"  cvt.rn.bf16x2.f32 g{i}, dg1, dg0;",
                    f"  cvt.rn.bf16x2.f32 u{i}, du1, du0;",
                ]
            )
        lines.extend(
            [
                "  st.global.v4.b32 [$3], {g0, g1, g2, g3};",
                "  st.global.v4.b32 [$4], {u0, u1, u2, u3};",
                "}",
            ]
        )
        return "\n".join(lines)
    if fuse_act == "geglu":
        lines = [
            "{",
            "  .reg .b32 g0, g1, g2, g3, u0, u1, u2, u3, d0, d1, d2, d3, t0, t1, t2;",
            "  .reg .f32 fg, fu, fd, fg2, inner, th, th2, sech2, op_th, h_op_th, gelu_g, d_in, d_gelu;",
            "  .reg .f32 dg0, dg1, du0, du1, tmp;",
            "  ld.global.nc.v4.b32 {g0, g1, g2, g3}, [$0];",
            "  ld.global.nc.v4.b32 {u0, u1, u2, u3}, [$1];",
            "  ld.global.nc.v4.b32 {d0, d1, d2, d3}, [$2];",
        ]
        for i in range(4):
            lines.extend(
                [
                    f"  shl.b32 t0, g{i}, 16; mov.b32 fg, t0;",
                    f"  shl.b32 t1, u{i}, 16; mov.b32 fu, t1;",
                    f"  shl.b32 t2, d{i}, 16; mov.b32 fd, t2;",
                    "  mul.rn.f32 fg2, fg, fg;",
                    "  fma.rn.f32 inner, 0f3D372713, fg2, 0f3F800000;",
                    "  mul.rn.f32 inner, inner, fg;",
                    "  mul.rn.f32 inner, inner, 0f3F4C422A;",
                    "  tanh.approx.f32 th, inner;",
                    "  add.rn.f32 op_th, 0f3F800000, th;",
                    "  mul.rn.f32 h_op_th, 0f3F000000, op_th;",
                    "  mul.rn.f32 gelu_g, fg, h_op_th;",
                    "  mul.rn.f32 du0, fd, gelu_g;",
                    "  mul.rn.f32 th2, th, th;",
                    "  sub.rn.f32 sech2, 0f3F800000, th2;",
                    "  fma.rn.f32 d_in, 0f3E095D4F, fg2, 0f3F800000;",
                    "  mul.rn.f32 d_in, d_in, 0f3F4C422A;",
                    "  mul.rn.f32 tmp, 0f3F000000, fg;",
                    "  mul.rn.f32 tmp, tmp, sech2;",
                    "  fma.rn.f32 d_gelu, tmp, d_in, h_op_th;",
                    "  mul.rn.f32 dg0, fd, fu;",
                    "  mul.rn.f32 dg0, dg0, d_gelu;",
                    f"  and.b32 t0, g{i}, 0xffff0000; mov.b32 fg, t0;",
                    f"  and.b32 t1, u{i}, 0xffff0000; mov.b32 fu, t1;",
                    f"  and.b32 t2, d{i}, 0xffff0000; mov.b32 fd, t2;",
                    "  mul.rn.f32 fg2, fg, fg;",
                    "  fma.rn.f32 inner, 0f3D372713, fg2, 0f3F800000;",
                    "  mul.rn.f32 inner, inner, fg;",
                    "  mul.rn.f32 inner, inner, 0f3F4C422A;",
                    "  tanh.approx.f32 th, inner;",
                    "  add.rn.f32 op_th, 0f3F800000, th;",
                    "  mul.rn.f32 h_op_th, 0f3F000000, op_th;",
                    "  mul.rn.f32 gelu_g, fg, h_op_th;",
                    "  mul.rn.f32 du1, fd, gelu_g;",
                    "  mul.rn.f32 th2, th, th;",
                    "  sub.rn.f32 sech2, 0f3F800000, th2;",
                    "  fma.rn.f32 d_in, 0f3E095D4F, fg2, 0f3F800000;",
                    "  mul.rn.f32 d_in, d_in, 0f3F4C422A;",
                    "  mul.rn.f32 tmp, 0f3F000000, fg;",
                    "  mul.rn.f32 tmp, tmp, sech2;",
                    "  fma.rn.f32 d_gelu, tmp, d_in, h_op_th;",
                    "  mul.rn.f32 dg1, fd, fu;",
                    "  mul.rn.f32 dg1, dg1, d_gelu;",
                    f"  cvt.rn.bf16x2.f32 g{i}, dg1, dg0;",
                    f"  cvt.rn.bf16x2.f32 u{i}, du1, du0;",
                ]
            )
        lines.extend(
            [
                "  st.global.v4.b32 [$3], {g0, g1, g2, g3};",
                "  st.global.v4.b32 [$4], {u0, u1, u2, u3};",
                "}",
            ]
        )
        return "\n".join(lines)
    raise ValueError(f"Unsupported gated act backward PTX: {fuse_act!r}")


if _HAS_CUTLASS_SM100:
    _REG_INC, _REG_DEC = _resolve_reg_alloc_fns()
    _MAKE_TMA_A, _MAKE_TMA_B = _resolve_tma_ab_makers()
    _MAJOR_MODE = _operand_major_mode()
    try:
        _PIPE_TMA_UMMA_HAS_MCAST_SIG = (
            "enable_multicast_signaling" in inspect.signature(_cu_pipe.PipelineTmaUmma.create).parameters
        )
    except Exception:
        _PIPE_TMA_UMMA_HAS_MCAST_SIG = False

    _PTX_CVT8_NONE = _build_cvt8_ptx_body(None)
    _PTX_CVT8_RELU2 = _build_cvt8_ptx_body("relu2")
    _PTX_CVT8_SILU = _build_cvt8_ptx_body("silu")
    _PTX_CVT8_GELU = _build_cvt8_ptx_body("gelu")
    _PTX_CVT2_NONE_F32 = _build_cvt2_pack_f32_ptx_body(None)
    _PTX_CVT2_RELU2_F32 = _build_cvt2_pack_f32_ptx_body("relu2")
    _PTX_CVT2_SILU_F32 = _build_cvt2_pack_f32_ptx_body("silu")
    _PTX_CVT2_GELU_F32 = _build_cvt2_pack_f32_ptx_body("gelu")
    _PTX_SWIGLU_FWD8 = _build_gated_act_fwd_ptx_body("swiglu")
    _PTX_GEGLU_FWD8 = _build_gated_act_fwd_ptx_body("geglu")
    _PTX_SWIGLU_BWD8 = _build_gated_act_bwd_ptx_body("swiglu")
    _PTX_GEGLU_BWD8 = _build_gated_act_bwd_ptx_body("geglu")

    @_dsl_user_op
    def _swiglu_fwd8_gmem(
        gate_addr_i64: _cutlass.Int64,
        up_addr_i64: _cutlass.Int64,
        out_addr_i64: _cutlass.Int64,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                gate_addr_i64.ir_value(loc=loc, ip=ip),
                up_addr_i64.ir_value(loc=loc, ip=ip),
                out_addr_i64.ir_value(loc=loc, ip=ip),
            ],
            _PTX_SWIGLU_FWD8,
            "l,l,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _geglu_fwd8_gmem(
        gate_addr_i64: _cutlass.Int64,
        up_addr_i64: _cutlass.Int64,
        out_addr_i64: _cutlass.Int64,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                gate_addr_i64.ir_value(loc=loc, ip=ip),
                up_addr_i64.ir_value(loc=loc, ip=ip),
                out_addr_i64.ir_value(loc=loc, ip=ip),
            ],
            _PTX_GEGLU_FWD8,
            "l,l,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _swiglu_bwd8_gmem(
        gate_addr_i64: _cutlass.Int64,
        up_addr_i64: _cutlass.Int64,
        dout_addr_i64: _cutlass.Int64,
        dgate_addr_i64: _cutlass.Int64,
        dup_addr_i64: _cutlass.Int64,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                gate_addr_i64.ir_value(loc=loc, ip=ip),
                up_addr_i64.ir_value(loc=loc, ip=ip),
                dout_addr_i64.ir_value(loc=loc, ip=ip),
                dgate_addr_i64.ir_value(loc=loc, ip=ip),
                dup_addr_i64.ir_value(loc=loc, ip=ip),
            ],
            _PTX_SWIGLU_BWD8,
            "l,l,l,l,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _geglu_bwd8_gmem(
        gate_addr_i64: _cutlass.Int64,
        up_addr_i64: _cutlass.Int64,
        dout_addr_i64: _cutlass.Int64,
        dgate_addr_i64: _cutlass.Int64,
        dup_addr_i64: _cutlass.Int64,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                gate_addr_i64.ir_value(loc=loc, ip=ip),
                up_addr_i64.ir_value(loc=loc, ip=ip),
                dout_addr_i64.ir_value(loc=loc, ip=ip),
                dgate_addr_i64.ir_value(loc=loc, ip=ip),
                dup_addr_i64.ir_value(loc=loc, ip=ip),
            ],
            _PTX_GEGLU_BWD8,
            "l,l,l,l,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _cvt8_none_sts128(
        addr_u32: _cutlass.Uint32,
        f0: _cutlass.Float32,
        f1: _cutlass.Float32,
        f2: _cutlass.Float32,
        f3: _cutlass.Float32,
        f4: _cutlass.Float32,
        f5: _cutlass.Float32,
        f6: _cutlass.Float32,
        f7: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                addr_u32.ir_value(loc=loc, ip=ip),
                f0.ir_value(loc=loc, ip=ip),
                f1.ir_value(loc=loc, ip=ip),
                f2.ir_value(loc=loc, ip=ip),
                f3.ir_value(loc=loc, ip=ip),
                f4.ir_value(loc=loc, ip=ip),
                f5.ir_value(loc=loc, ip=ip),
                f6.ir_value(loc=loc, ip=ip),
                f7.ir_value(loc=loc, ip=ip),
            ],
            _PTX_CVT8_NONE,
            "r,f,f,f,f,f,f,f,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _cvt8_relu2_sts128(
        addr_u32: _cutlass.Uint32,
        f0: _cutlass.Float32,
        f1: _cutlass.Float32,
        f2: _cutlass.Float32,
        f3: _cutlass.Float32,
        f4: _cutlass.Float32,
        f5: _cutlass.Float32,
        f6: _cutlass.Float32,
        f7: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                addr_u32.ir_value(loc=loc, ip=ip),
                f0.ir_value(loc=loc, ip=ip),
                f1.ir_value(loc=loc, ip=ip),
                f2.ir_value(loc=loc, ip=ip),
                f3.ir_value(loc=loc, ip=ip),
                f4.ir_value(loc=loc, ip=ip),
                f5.ir_value(loc=loc, ip=ip),
                f6.ir_value(loc=loc, ip=ip),
                f7.ir_value(loc=loc, ip=ip),
            ],
            _PTX_CVT8_RELU2,
            "r,f,f,f,f,f,f,f,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _cvt8_silu_sts128(
        addr_u32: _cutlass.Uint32,
        f0: _cutlass.Float32,
        f1: _cutlass.Float32,
        f2: _cutlass.Float32,
        f3: _cutlass.Float32,
        f4: _cutlass.Float32,
        f5: _cutlass.Float32,
        f6: _cutlass.Float32,
        f7: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                addr_u32.ir_value(loc=loc, ip=ip),
                f0.ir_value(loc=loc, ip=ip),
                f1.ir_value(loc=loc, ip=ip),
                f2.ir_value(loc=loc, ip=ip),
                f3.ir_value(loc=loc, ip=ip),
                f4.ir_value(loc=loc, ip=ip),
                f5.ir_value(loc=loc, ip=ip),
                f6.ir_value(loc=loc, ip=ip),
                f7.ir_value(loc=loc, ip=ip),
            ],
            _PTX_CVT8_SILU,
            "r,f,f,f,f,f,f,f,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _cvt8_gelu_sts128(
        addr_u32: _cutlass.Uint32,
        f0: _cutlass.Float32,
        f1: _cutlass.Float32,
        f2: _cutlass.Float32,
        f3: _cutlass.Float32,
        f4: _cutlass.Float32,
        f5: _cutlass.Float32,
        f6: _cutlass.Float32,
        f7: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                addr_u32.ir_value(loc=loc, ip=ip),
                f0.ir_value(loc=loc, ip=ip),
                f1.ir_value(loc=loc, ip=ip),
                f2.ir_value(loc=loc, ip=ip),
                f3.ir_value(loc=loc, ip=ip),
                f4.ir_value(loc=loc, ip=ip),
                f5.ir_value(loc=loc, ip=ip),
                f6.ir_value(loc=loc, ip=ip),
                f7.ir_value(loc=loc, ip=ip),
            ],
            _PTX_CVT8_GELU,
            "r,f,f,f,f,f,f,f,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _cvt2_none_pack_f32(f0: _cutlass.Float32, f1: _cutlass.Float32, *, loc=None, ip=None) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [f0.ir_value(loc=loc, ip=ip), f1.ir_value(loc=loc, ip=ip)],
            _PTX_CVT2_NONE_F32,
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _cvt2_relu2_pack_f32(f0: _cutlass.Float32, f1: _cutlass.Float32, *, loc=None, ip=None) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [f0.ir_value(loc=loc, ip=ip), f1.ir_value(loc=loc, ip=ip)],
            _PTX_CVT2_RELU2_F32,
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _cvt2_silu_pack_f32(f0: _cutlass.Float32, f1: _cutlass.Float32, *, loc=None, ip=None) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [f0.ir_value(loc=loc, ip=ip), f1.ir_value(loc=loc, ip=ip)],
            _PTX_CVT2_SILU_F32,
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _cvt2_gelu_pack_f32(f0: _cutlass.Float32, f1: _cutlass.Float32, *, loc=None, ip=None) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [f0.ir_value(loc=loc, ip=ip), f1.ir_value(loc=loc, ip=ip)],
            _PTX_CVT2_GELU_F32,
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _st_shared_v4_f32(
        addr_u32: _cutlass.Uint32,
        p0: _cutlass.Float32,
        p1: _cutlass.Float32,
        p2: _cutlass.Float32,
        p3: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                addr_u32.ir_value(loc=loc, ip=ip),
                p0.ir_value(loc=loc, ip=ip),
                p1.ir_value(loc=loc, ip=ip),
                p2.ir_value(loc=loc, ip=ip),
                p3.ir_value(loc=loc, ip=ip),
            ],
            "st.shared::cta.v4.f32 [$0], {$1, $2, $3, $4};",
            "r,f,f,f,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _lds128_stg128(s_addr_u32: _cutlass.Uint32, g_addr_i64: _cutlass.Int64, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [s_addr_u32.ir_value(loc=loc, ip=ip), g_addr_i64.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .u32 v0, v1, v2, v3;\n"
            "  ld.shared::cta.v4.u32 {v0, v1, v2, v3}, [$0];\n"
            "  st.global.v4.u32 [$1], {v0, v1, v2, v3};\n"
            "}",
            "r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _stg128_zero(g_addr_i64: _cutlass.Int64, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [g_addr_i64.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .u32 z;\n  mov.u32 z, 0;\n  st.global.cs.v4.u32 [$0], {z, z, z, z};\n}",
            "l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _sts128_zero(s_addr_u32: _cutlass.Uint32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [s_addr_u32.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .u32 z;\n  mov.u32 z, 0;\n  st.shared::cta.v4.u32 [$0], {z, z, z, z};\n}",
            "r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _atomic_add_u32(g_addr_i64: _cutlass.Int64, *, loc=None, ip=None) -> _cutlass.Int32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [g_addr_i64.ir_value(loc=loc, ip=ip)],
            "atom.global.add.u32 $0, [$1], 1;",
            "=r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Int32(getattr(res, "res", res))

    @_dsl_user_op
    def _ld_shared_s32(s_addr_u32: _cutlass.Uint32, *, loc=None, ip=None) -> _cutlass.Int32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [s_addr_u32.ir_value(loc=loc, ip=ip)],
            "ld.shared::cta.s32 $0, [$1];",
            "=r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Int32(getattr(res, "res", res))

    @_dsl_user_op
    def _mbar_init_cnt(mbar_u32: _cutlass.Uint32, cnt_u32: _cutlass.Uint32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [mbar_u32.ir_value(loc=loc, ip=ip), cnt_u32.ir_value(loc=loc, ip=ip)],
            "mbarrier.init.shared::cta.b64 [$0], $1;",
            "r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _fence_mbar_init_cluster(*, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [],
            "fence.mbarrier_init.release.cluster;",
            "~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _make_static_mbar_wait(label_tag):
        lbl = f"L_ejk_gmm_mw_{label_tag}"
        asm_str = (
            "{\n"
            "  .reg .pred p_done;\n"
            f"{lbl}:\n"
            "  mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p_done, [$0], $1, 10000000;\n"
            f"  @!p_done bra {lbl};\n"
            "}"
        )

        @_dsl_user_op
        def _mbar_wait_op(mbar_u32: _cutlass.Uint32, phase_u32: _cutlass.Uint32, *, loc=None, ip=None):
            _mlir_llvm.inline_asm(
                None,
                [mbar_u32.ir_value(loc=loc, ip=ip), phase_u32.ir_value(loc=loc, ip=ip)],
                asm_str,
                "r,r,~{memory}",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )

        return _mbar_wait_op

    _mbar_wait_fwd_se = _make_static_mbar_wait("fwd_se")
    _mbar_wait_fwd_w4 = _make_static_mbar_wait("fwd_w4")
    _mbar_wait_fwd_w5 = _make_static_mbar_wait("fwd_w5")
    _mbar_wait_fwd_wg0 = _make_static_mbar_wait("fwd_wg0")

    _mbar_wait_drhs_se = _make_static_mbar_wait("drhs_se")
    _mbar_wait_drhs_w4 = _make_static_mbar_wait("drhs_w4")
    _mbar_wait_drhs_w5 = _make_static_mbar_wait("drhs_w5")
    _mbar_wait_drhs_w7 = _make_static_mbar_wait("drhs_w7")
    _mbar_wait_drhs_wg0 = _make_static_mbar_wait("drhs_wg0")
    _mbar_wait_drhs_tiss_d = _make_static_mbar_wait("drhs_tiss_d")
    _mbar_wait_drhs_twake_d = _make_static_mbar_wait("drhs_twake_d")
    _mbar_wait_drhs_tdone_d = _make_static_mbar_wait("drhs_tdone_d")
    _mbar_wait_drhs_w5tail_d = _make_static_mbar_wait("drhs_w5tail_d")
    _mbar_wait_drhs_tiss_s = _make_static_mbar_wait("drhs_tiss_s")
    _mbar_wait_drhs_twake_s = _make_static_mbar_wait("drhs_twake_s")
    _mbar_wait_drhs_tdone_s = _make_static_mbar_wait("drhs_tdone_s")
    _mbar_wait_drhs_w5tail_s = _make_static_mbar_wait("drhs_w5tail_s")

    @_dsl_user_op
    def _sched_bcast_1cta(
        swork_u32: _cutlass.Uint32, full_mbar_u32: _cutlass.Uint32, work_i32: _cutlass.Int32, *, loc=None, ip=None
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                swork_u32.ir_value(loc=loc, ip=ip),
                full_mbar_u32.ir_value(loc=loc, ip=ip),
                work_i32.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .b64 tok;\n"
            "  st.shared::cta.s32 [$0], $2;\n"
            "  mbarrier.arrive.release.cta.shared::cta.b64 tok, [$1];\n"
            "}",
            "r,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _sched_bcast_2cta(
        swork_u32: _cutlass.Uint32, full_mbar_u32: _cutlass.Uint32, work_i32: _cutlass.Int32, *, loc=None, ip=None
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                swork_u32.ir_value(loc=loc, ip=ip),
                full_mbar_u32.ir_value(loc=loc, ip=ip),
                work_i32.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .u32 w_peer, m_peer;\n"
            "  .reg .b64 tok;\n"
            "  st.shared::cta.s32 [$0], $2;\n"
            "  mapa.shared::cluster.u32 w_peer, $0, 1;\n"
            "  st.shared::cluster.s32 [w_peer], $2;\n"
            "  mbarrier.arrive.release.cluster.shared::cta.b64 tok, [$1];\n"
            "  mapa.shared::cluster.u32 m_peer, $1, 1;\n"
            "  mbarrier.arrive.release.cluster.shared::cluster.b64 _, [m_peer], 1;\n"
            "}",
            "r,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _sched_bcast_4cta(
        swork_u32: _cutlass.Uint32, full_mbar_u32: _cutlass.Uint32, work_i32: _cutlass.Int32, *, loc=None, ip=None
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                swork_u32.ir_value(loc=loc, ip=ip),
                full_mbar_u32.ir_value(loc=loc, ip=ip),
                work_i32.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .u32 w1, w2, w3, m1, m2, m3;\n"
            "  .reg .b64 tok;\n"
            "  st.shared::cta.s32 [$0], $2;\n"
            "  mapa.shared::cluster.u32 w1, $0, 1;\n"
            "  st.shared::cluster.s32 [w1], $2;\n"
            "  mapa.shared::cluster.u32 w2, $0, 2;\n"
            "  st.shared::cluster.s32 [w2], $2;\n"
            "  mapa.shared::cluster.u32 w3, $0, 3;\n"
            "  st.shared::cluster.s32 [w3], $2;\n"
            "  mbarrier.arrive.release.cluster.shared::cta.b64 tok, [$1];\n"
            "  mapa.shared::cluster.u32 m1, $1, 1;\n"
            "  mbarrier.arrive.release.cluster.shared::cluster.b64 _, [m1], 1;\n"
            "  mapa.shared::cluster.u32 m2, $1, 2;\n"
            "  mbarrier.arrive.release.cluster.shared::cluster.b64 _, [m2], 1;\n"
            "  mapa.shared::cluster.u32 m3, $1, 3;\n"
            "  mbarrier.arrive.release.cluster.shared::cluster.b64 _, [m3], 1;\n"
            "}",
            "r,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _mbar_arrive_1cta(mbar_u32: _cutlass.Uint32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [mbar_u32.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .b64 tok;\n  mbarrier.arrive.relaxed.cta.shared::cta.b64 tok, [$0];\n}",
            "r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _mbar_arrive_cta0(mbar_u32: _cutlass.Uint32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [mbar_u32.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .u32 m_c0;\n"
            "  mapa.shared::cluster.u32 m_c0, $0, 0;\n"
            "  mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [m_c0], 1;\n"
            "}",
            "r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _mbar_arrive_peer1_release(mbar_u32: _cutlass.Uint32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [mbar_u32.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .u32 m_peer;\n"
            "  mapa.shared::cluster.u32 m_peer, $0, 1;\n"
            "  mbarrier.arrive.release.cluster.shared::cluster.b64 _, [m_peer], 1;\n"
            "}",
            "r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _mbar_arrive_cta0_release(mbar_u32: _cutlass.Uint32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [mbar_u32.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .u32 m_c0;\n"
            "  mapa.shared::cluster.u32 m_c0, $0, 0;\n"
            "  mbarrier.arrive.release.cluster.shared::cluster.b64 _, [m_c0], 1;\n"
            "}",
            "r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _mbar_arrive_rank_release(mbar_u32: _cutlass.Uint32, peer_rank_u32: _cutlass.Uint32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [mbar_u32.ir_value(loc=loc, ip=ip), peer_rank_u32.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .u32 m_peer;\n"
            "  mapa.shared::cluster.u32 m_peer, $0, $1;\n"
            "  mbarrier.arrive.release.cluster.shared::cluster.b64 _, [m_peer], 1;\n"
            "}",
            "r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _mbar_arrive_local_release_cta(mbar_u32: _cutlass.Uint32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [mbar_u32.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .b64 tok;\n  mbarrier.arrive.release.cta.shared::cta.b64 tok, [$0];\n}",
            "r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    class CuteGmmFwdKernel:
        """Warp-specialized persistent Blackwell SM100+ grouped GEMM forward/``dlhs`` kernel."""

        def __init__(
            self,
            *,
            transpose_rhs=False,
            fuse_act=None,
            use_2cta=True,
            cluster_n=1,
            bm_tile=256,
            bn_tile=192,
            bk=64,
            ab_stages=6,
            acc_stages=2,
            panel_m=8,
            dynamic_sched=True,
            use_reg_reconfig=False,
            prepack_epi=False,
            num_sms=148,
        ):
            self.is_two_cta = bool(use_2cta)
            self.cluster_n = int(cluster_n)
            if self.cluster_n not in (1, 2):
                raise ValueError(f"cluster_n must be 1 or 2, got {self.cluster_n}.")
            if self.cluster_n > 1 and not self.is_two_cta:
                raise ValueError("cluster_n > 1 requires use_2cta=True.")
            self.dynamic_sched = bool(dynamic_sched)
            self.use_reg_reconfig = bool(use_reg_reconfig)
            self.prepack_epi = bool(prepack_epi)
            self.transpose_rhs = bool(transpose_rhs)
            self.act_mode = int(_CUTE_EPILOGUE_FUSE_ACTS[fuse_act])
            self.cta_group = _tcgen05.CtaGroup.TWO if self.is_two_cta else _tcgen05.CtaGroup.ONE
            self.cluster_m = 2 if self.is_two_cta else 1
            self.cluster_size = self.cluster_m * self.cluster_n
            self.num_clusters = max(1, int(num_sms) // self.cluster_size)
            self.grid_ctas = self.num_clusters * self.cluster_size

            self.bm_tile = int(bm_tile)
            self.bm_cta = 128
            self.bn_tile = int(bn_tile)
            self.bk = int(bk)
            self.num_ab_stages = int(ab_stages)
            self.num_acc_stages = int(acc_stages)
            self.panel_m = int(panel_m)
            self.sched_stages = 8
            self.epi_n = 64
            self.epi_stages = 2
            self.num_epi_sub = self.bn_tile // self.epi_n
            self.tmem_cols_used = self.bn_tile * self.num_acc_stages
            self.tmem_alloc_cols = _next_pow2(self.tmem_cols_used)
            if self.tmem_alloc_cols > 512:
                raise ValueError(f"tmem_alloc_cols={self.tmem_alloc_cols} exceeds SM100 512-column TMEM limit.")
            self.epi_threads_cluster = 256 if self.is_two_cta else 128
            self.ab_tx_bytes = (self.bm_tile * self.bk + self.bn_tile * self.bk) * 2
            self.empty_cnt_host = (5 * self.cluster_n) if self.is_two_cta else 3
            self.a_major = _MAJOR_MODE.K
            self.b_major = _MAJOR_MODE.K if self.transpose_rhs else _MAJOR_MODE.MN
            self.reg_wg0 = 232
            self.reg_wg1 = 64

            ab_mbar_cnt = self.num_ab_stages * 2
            acc_mbar_cnt = self.num_acc_stages * 2
            sched_stages = self.sched_stages

            @_cute.struct
            class _FwdSharedStorage:
                ab_mbar: _cute.struct.MemRange[_cutlass.Int64, ab_mbar_cnt]
                acc_mbar: _cute.struct.MemRange[_cutlass.Int64, acc_mbar_cnt]
                sched_full_mbar: _cute.struct.MemRange[_cutlass.Int64, sched_stages]
                sched_empty_mbar: _cute.struct.MemRange[_cutlass.Int64, sched_stages]
                s_work: _cute.struct.MemRange[_cutlass.Int32, sched_stages]
                tmem_dealloc_mbar: _cutlass.Int64
                tmem_holding_buf: _cutlass.Int32

            self.shared_storage = _FwdSharedStorage

        @_cute.kernel
        def schedule_kernel(
            self,
            mGroupSizes: _cute.Tensor,
            mTileGroup: _cute.Tensor,
            mTileRowStart: _cute.Tensor,
            mTileRowCount: _cute.Tensor,
            mWorkPack: _cute.Tensor,
            mMeta: _cute.Tensor,
            m_rows: _cutlass.Int32,
            num_n_tiles: _cutlass.Int32,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            num_e = mGroupSizes.shape[0]
            num_e_i32 = _cutlass.Int32(num_e)
            bm_i32 = _cutlass.Int32(self.bm_tile)
            bm_m1 = _cutlass.Int32(self.bm_tile - 1)
            panel_m_i32 = _cutlass.Int32(self.panel_m)
            panel_work = panel_m_i32 * num_n_tiles
            bm_is_pow2 = (self.bm_tile & (self.bm_tile - 1)) == 0
            bm_shift = self.bm_tile.bit_length() - 1
            panel_is_pow2 = (self.panel_m & (self.panel_m - 1)) == 0
            panel_shift = self.panel_m.bit_length() - 1

            if _cutlass.const_expr(isinstance(num_e, int) and num_e <= 1024):
                bs_steps = (num_e - 1).bit_length()
                num_chunks = _cutlass.Int32(1)
            else:
                bs_steps = 10
                num_chunks = (num_e_i32 + _cutlass.Int32(1023)) >> _cutlass.Int32(10)

            smem = _cu_utils.SmemAllocator()
            s_g_eff = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((1024,)), byte_alignment=16)
            s_row_start = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((1024,)), byte_alignment=16)
            s_tile_start = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((1028,)), byte_alignment=16)
            s_scan_a = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((256,)), byte_alignment=16)
            s_scan_b = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((256,)), byte_alignment=16)

            row_cursor = _cutlass.Int32(0)
            tile_cursor = _cutlass.Int32(0)

            t4 = tidx << _cutlass.Int32(2)
            for chunk_idx in _cutlass.range(0, num_chunks):
                base_e = chunk_idx << _cutlass.Int32(10)
                chunk_e = num_e_i32 - base_e
                if chunk_e > _cutlass.Int32(1024):
                    chunk_e = _cutlass.Int32(1024)
                rem_m = m_rows - row_cursor

                for k_ld in _cutlass.range_constexpr(4):
                    loc_i = _cutlass.Int32(k_ld * 256) + tidx
                    val_g = _cutlass.Int32(0)
                    if loc_i < chunk_e:
                        val_g = mGroupSizes[base_e + loc_i]
                        if val_g < _cutlass.Int32(0):
                            val_g = _cutlass.Int32(0)
                        if val_g > rem_m:
                            val_g = rem_m
                    s_g_eff[loc_i] = val_g
                _cute.arch.sync_threads()

                v0 = s_g_eff[t4]
                v1 = s_g_eff[t4 + _cutlass.Int32(1)]
                v2 = s_g_eff[t4 + _cutlass.Int32(2)]
                v3 = s_g_eff[t4 + _cutlass.Int32(3)]
                p1 = v0
                r1 = rem_m - p1
                c1 = v1
                if c1 > r1:
                    c1 = r1
                p2 = p1 + c1
                r2 = rem_m - p2
                c2 = v2
                if c2 > r2:
                    c2 = r2
                p3 = p2 + c2
                r3 = rem_m - p3
                c3 = v3
                if c3 > r3:
                    c3 = r3
                t_sum = p3 + c3
                s_scan_a[tidx] = t_sum
                _cute.arch.sync_threads()

                for bit in _cutlass.range_constexpr(8):
                    offset = 1 << bit
                    if _cutlass.const_expr((bit & 1) == 0):
                        val = s_scan_a[tidx]
                        if tidx >= _cutlass.Int32(offset):
                            other = s_scan_a[tidx - _cutlass.Int32(offset)]
                            room = rem_m - other
                            if val > room:
                                val = room
                            val = other + val
                        s_scan_b[tidx] = val
                    else:
                        val = s_scan_b[tidx]
                        if tidx >= _cutlass.Int32(offset):
                            other = s_scan_b[tidx - _cutlass.Int32(offset)]
                            room = rem_m - other
                            if val > room:
                                val = room
                            val = other + val
                        s_scan_a[tidx] = val
                    _cute.arch.sync_threads()

                chunk_rows = s_scan_a[255]
                blk_base = _cutlass.Int32(0)
                if tidx > _cutlass.Int32(0):
                    blk_base = s_scan_a[tidx - _cutlass.Int32(1)]
                s0 = blk_base
                rm0 = rem_m - blk_base
                d1 = p1
                if d1 > rm0:
                    d1 = rm0
                s1 = blk_base + d1
                d2 = p2
                if d2 > rm0:
                    d2 = rm0
                s2 = blk_base + d2
                d3 = p3
                if d3 > rm0:
                    d3 = rm0
                s3 = blk_base + d3
                d4 = t_sum
                if d4 > rm0:
                    d4 = rm0
                s4 = blk_base + d4

                g0 = s1 - s0
                g1 = s2 - s1
                g2 = s3 - s2
                g3 = s4 - s3
                s_row_start[t4] = row_cursor + s0
                s_row_start[t4 + _cutlass.Int32(1)] = row_cursor + s1
                s_row_start[t4 + _cutlass.Int32(2)] = row_cursor + s2
                s_row_start[t4 + _cutlass.Int32(3)] = row_cursor + s3
                s_g_eff[t4] = g0
                s_g_eff[t4 + _cutlass.Int32(1)] = g1
                s_g_eff[t4 + _cutlass.Int32(2)] = g2
                s_g_eff[t4 + _cutlass.Int32(3)] = g3

                if _cutlass.const_expr(bm_is_pow2):
                    n0 = (g0 + bm_m1) >> _cutlass.Int32(bm_shift)
                    n1 = (g1 + bm_m1) >> _cutlass.Int32(bm_shift)
                    n2 = (g2 + bm_m1) >> _cutlass.Int32(bm_shift)
                    n3 = (g3 + bm_m1) >> _cutlass.Int32(bm_shift)
                else:
                    n0 = (g0 + bm_m1) // bm_i32
                    n1 = (g1 + bm_m1) // bm_i32
                    n2 = (g2 + bm_m1) // bm_i32
                    n3 = (g3 + bm_m1) // bm_i32

                _cute.arch.sync_threads()
                s_scan_a[tidx] = n0 + n1 + n2 + n3
                _cute.arch.sync_threads()

                for bit in _cutlass.range_constexpr(8):
                    offset = 1 << bit
                    if _cutlass.const_expr((bit & 1) == 0):
                        val = s_scan_a[tidx]
                        if tidx >= _cutlass.Int32(offset):
                            val = s_scan_a[tidx - _cutlass.Int32(offset)] + val
                        s_scan_b[tidx] = val
                    else:
                        val = s_scan_b[tidx]
                        if tidx >= _cutlass.Int32(offset):
                            val = s_scan_b[tidx - _cutlass.Int32(offset)] + val
                        s_scan_a[tidx] = val
                    _cute.arch.sync_threads()

                chunk_tiles = s_scan_a[255]
                mt_base = _cutlass.Int32(0)
                if tidx > _cutlass.Int32(0):
                    mt_base = s_scan_a[tidx - _cutlass.Int32(1)]
                s_tile_start[t4] = mt_base
                s_tile_start[t4 + _cutlass.Int32(1)] = mt_base + n0
                s_tile_start[t4 + _cutlass.Int32(2)] = mt_base + n0 + n1
                s_tile_start[t4 + _cutlass.Int32(3)] = mt_base + n0 + n1 + n2
                if tidx == _cutlass.Int32(255):
                    s_tile_start[1024] = chunk_tiles
                _cute.arch.sync_threads()

                t_iters = (chunk_tiles + _cutlass.Int32(255)) >> _cutlass.Int32(8)
                for it in _cutlass.range(0, t_iters):
                    t = (it << _cutlass.Int32(8)) + tidx
                    if t < chunk_tiles:
                        lo = _cutlass.Int32(0)
                        hi = chunk_e - _cutlass.Int32(1)
                        if _cutlass.const_expr(bs_steps > 0):
                            for _bs in _cutlass.range_constexpr(bs_steps):
                                mid = (lo + hi) >> _cutlass.Int32(1)
                                if s_tile_start[mid + _cutlass.Int32(1)] <= t:
                                    lo = mid + _cutlass.Int32(1)
                                else:
                                    hi = mid
                        loc_e = lo
                        e_tile_start = s_tile_start[loc_e]
                        n_mt = s_tile_start[loc_e + _cutlass.Int32(1)] - e_tile_start
                        g_eff = s_g_eff[loc_e]
                        mt = t - e_tile_start
                        if _cutlass.const_expr(bm_is_pow2):
                            off = mt << _cutlass.Int32(bm_shift)
                        else:
                            off = mt * bm_i32
                        cnt = g_eff - off
                        if cnt > bm_i32:
                            cnt = bm_i32
                        t_global = tile_cursor + t
                        mTileGroup[t_global] = base_e + loc_e
                        mTileRowStart[t_global] = s_row_start[loc_e] + off
                        mTileRowCount[t_global] = cnt

                        if _cutlass.const_expr(panel_is_pow2):
                            p_idx = mt >> _cutlass.Int32(panel_shift)
                            p_start = p_idx << _cutlass.Int32(panel_shift)
                        else:
                            p_idx = mt // panel_m_i32
                            p_start = p_idx * panel_m_i32
                        p_m = n_mt - p_start
                        if p_m > panel_m_i32:
                            p_m = panel_m_i32
                        mt_in_panel = mt - p_start
                        w_base = (tile_cursor + e_tile_start) * num_n_tiles + p_idx * panel_work + mt_in_panel
                        t_shifted = t_global << _cutlass.Int32(12)
                        odd_panel = p_idx & _cutlass.Int32(1)
                        n_last = num_n_tiles - _cutlass.Int32(1)
                        for nt in _cutlass.range(0, num_n_tiles):
                            nt_pos = nt
                            if odd_panel != _cutlass.Int32(0):
                                nt_pos = n_last - nt
                            mWorkPack[w_base + nt_pos * p_m] = t_shifted | nt

                row_cursor = row_cursor + chunk_rows
                tile_cursor = tile_cursor + chunk_tiles
                _cute.arch.sync_threads()

            if tidx == _cutlass.Int32(0):
                mMeta[0] = tile_cursor
                mMeta[1] = row_cursor
                mMeta[2] = _cutlass.Int32(0)
                mMeta[3] = tile_cursor * num_n_tiles

        @_cute.kernel
        def persistent_kernel(
            self,
            tiled_mma_zero: _cute.TiledMma,
            tiled_mma_acc: _cute.TiledMma,
            tma_atom_a: _cute.CopyAtom,
            tma_tensor_a: _cute.Tensor,
            tma_atom_b: _cute.CopyAtom,
            tma_tensor_b: _cute.Tensor,
            tma_c_st: _cute.CopyAtom,
            gC_tma: _cute.Tensor,
            mC: _cute.Tensor,
            mTileGroup: _cute.Tensor,
            mTileRowStart: _cute.Tensor,
            mTileRowCount: _cute.Tensor,
            mWorkPack: _cute.Tensor,
            mMeta: _cute.Tensor,
            sA_layout_staged: _cute.ComposedLayout,
            sB_layout_staged: _cute.ComposedLayout,
            sC_layout_staged: _cute.ComposedLayout,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, bidy, _ = _cute.arch.block_idx()
            warp_idx = _cute.arch.make_warp_uniform(_cute.arch.warp_idx())
            lane_id = tidx & _cutlass.Int32(31)

            cta_layout_vmnk = _cute.make_layout((self.cluster_m, 1, self.cluster_n, 1))
            if _cutlass.const_expr(self.is_two_cta):
                cta_rank = _cute.arch.make_warp_uniform(_cute.arch.block_idx_in_cluster())
                if _cutlass.const_expr(self.cluster_n > 1):
                    cta_coord_vmnk = cta_layout_vmnk.get_flat_coord(cta_rank)
                    v_rank = cta_coord_vmnk[0]
                    n_rank = cta_coord_vmnk[2]
                    is_leader_cta = v_rank == _cutlass.Int32(0)
                    is_cluster_leader = cta_rank == _cutlass.Int32(0)
                    cluster_id = bidx // _cutlass.Int32(2)
                    linear_cta_id = bidx * _cutlass.Int32(self.cluster_n) + bidy
                else:
                    v_rank = cta_rank
                    n_rank = _cutlass.Int32(0)
                    is_leader_cta = cta_rank == _cutlass.Int32(0)
                    is_cluster_leader = is_leader_cta
                    cluster_id = bidx // _cutlass.Int32(2)
                    linear_cta_id = bidx
            else:
                cta_rank = _cutlass.Int32(0)
                v_rank = _cutlass.Int32(0)
                n_rank = _cutlass.Int32(0)
                is_leader_cta = True
                is_cluster_leader = True
                cluster_id = bidx
                linear_cta_id = bidx

            m_rows = mC.shape[0]
            n_cols = mC.shape[1]
            k_cols = tma_tensor_a.shape[1]
            num_n_tiles_tot = (n_cols + _cutlass.Int32(self.bn_tile - 1)) // _cutlass.Int32(self.bn_tile)
            num_k_tiles = (k_cols + _cutlass.Int32(self.bk - 1)) // _cutlass.Int32(self.bk)
            total_work = mMeta[3]
            num_clusters_i32 = _cutlass.Int32(self.num_clusters)
            num_local_tiles = _cutlass.Int32(0)
            if cluster_id < total_work:
                num_local_tiles = (total_work - cluster_id + num_clusters_i32 - _cutlass.Int32(1)) // num_clusters_i32

            smem = _cu_utils.SmemAllocator()
            sA = _alloc_smem_tensor(smem, _cutlass.BFloat16, sA_layout_staged, byte_alignment=1024)
            sB = _alloc_smem_tensor(smem, _cutlass.BFloat16, sB_layout_staged, byte_alignment=1024)
            sC = _alloc_smem_tensor(smem, _cutlass.BFloat16, sC_layout_staged, byte_alignment=1024)
            storage = smem.allocate(self.shared_storage)

            pipe_ab_kwargs = {
                "barrier_storage": storage.ab_mbar.data_ptr(),
                "num_stages": self.num_ab_stages,
                "producer_group": _cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                "consumer_group": _cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, self.cluster_n),
                "tx_count": self.ab_tx_bytes,
                "cta_layout_vmnk": cta_layout_vmnk,
            }
            if _cutlass.const_expr(self.cluster_n > 1 and _PIPE_TMA_UMMA_HAS_MCAST_SIG):
                pipe_ab_kwargs["enable_multicast_signaling"] = True
            pipe_ab = _cu_pipe.PipelineTmaUmma.create(**pipe_ab_kwargs)
            pipe_acc = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.acc_mbar.data_ptr(),
                num_stages=self.num_acc_stages,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, self.epi_threads_cluster),
                cta_layout_vmnk=cta_layout_vmnk,
            )

            tmem_bar = _cu_pipe.NamedBarrier(barrier_id=1, num_threads=256)
            epi_bar = _cu_pipe.NamedBarrier(barrier_id=2, num_threads=128)
            if _cutlass.const_expr(self.dynamic_sched):
                w4_bar = _cu_pipe.NamedBarrier(barrier_id=3, num_threads=32)
                w5_bar = _cu_pipe.NamedBarrier(barrier_id=4, num_threads=32)
                sched_full_u32 = _cutlass.Uint32(storage.sched_full_mbar.data_ptr().toint())
                sched_empty_u32 = _cutlass.Uint32(storage.sched_empty_mbar.data_ptr().toint())
                swork_base_u32 = _cutlass.Uint32(storage.s_work.data_ptr().toint())
                if tidx == _cutlass.Int32(0):
                    empty_cnt_u32 = _cutlass.Uint32(self.empty_cnt_host)
                    for s_i in _cutlass.range_constexpr(self.sched_stages):
                        _mbar_init_cnt(sched_full_u32 + _cutlass.Uint32(s_i * 8), _cutlass.Uint32(1))
                        if is_cluster_leader:
                            _mbar_init_cnt(sched_empty_u32 + _cutlass.Uint32(s_i * 8), empty_cnt_u32)
                    if _cutlass.const_expr(self.is_two_cta):
                        _fence_mbar_init_cluster()

            if _cutlass.const_expr(self.is_two_cta):
                tmem = _cu_utils.TmemAllocator(
                    storage.tmem_holding_buf.ptr,
                    barrier_for_retrieve=tmem_bar,
                    allocator_warp_id=5,
                    is_two_cta=True,
                    two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
                )
                _cute.arch.cluster_arrive_relaxed()
                _cute.arch.cluster_wait()
            else:
                tmem = _cu_utils.TmemAllocator(
                    storage.tmem_holding_buf.ptr,
                    barrier_for_retrieve=tmem_bar,
                    allocator_warp_id=5,
                    is_two_cta=False,
                )
                _cute.arch.sync_threads()

            tmem.allocate(self.tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_base = tmem.retrieve_ptr(_cutlass.Float32)

            tiled_mma_zero.set(_tcgen05.Field.ACCUMULATE, False)
            tiled_mma_acc.set(_tcgen05.Field.ACCUMULATE, True)
            acc_shape_staged = _cute.append(
                tiled_mma_zero.partition_shape_C((self.bm_tile, self.bn_tile)), self.num_acc_stages
            )
            tCt_acc_staged = _cute.make_tensor(tmem_base, tiled_mma_zero.make_fragment_C(acc_shape_staged).layout)

            if warp_idx >= 4:
                if _cutlass.const_expr(self.use_reg_reconfig and _REG_DEC is not None):
                    _REG_DEC(self.reg_wg1)

                if warp_idx == 4:
                    ab_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_ab_stages)
                    thr_mma = tiled_mma_zero.get_slice(v_rank)
                    sA_grp = _cute.group_modes(sA, 0, 3)
                    sB_grp = _cute.group_modes(sB, 0, 3)
                    if _cutlass.const_expr(self.cluster_n > 1):
                        a_mcast_mask = _cpasync.create_tma_multicast_mask(cta_layout_vmnk, cta_coord_vmnk, mcast_mode=2)

                    if _cutlass.const_expr(self.dynamic_sched):
                        step_d = _cutlass.Int32(0)
                        active_d = _cutlass.Int32(1)
                        while active_d != _cutlass.Int32(0):
                            slot_d = step_d & _cutlass.Int32(7)
                            phase_d = (step_d >> _cutlass.Int32(3)) & _cutlass.Int32(1)
                            _mbar_wait_fwd_w4(sched_full_u32 + _cutlass.Uint32(slot_d * 8), _cutlass.Uint32(phase_d))
                            work_idx = _ld_shared_s32(swork_base_u32 + _cutlass.Uint32(slot_d * 4))
                            w4_bar.arrive_and_wait()
                            if lane_id == _cutlass.Int32(0):
                                if _cutlass.const_expr(self.is_two_cta):
                                    _mbar_arrive_cta0(sched_empty_u32 + _cutlass.Uint32(slot_d * 8))
                                else:
                                    _mbar_arrive_1cta(sched_empty_u32 + _cutlass.Uint32(slot_d * 8))
                            step_d = step_d + _cutlass.Int32(1)

                            if work_idx >= total_work:
                                active_d = _cutlass.Int32(0)
                            else:
                                packed = mWorkPack[work_idx]
                                m_tile = packed >> _cutlass.Int32(12)
                                n_work = packed & _cutlass.Int32(4095)
                                if _cutlass.const_expr(self.cluster_n > 1):
                                    n_tile = n_work * _cutlass.Int32(self.cluster_n) + n_rank
                                    if n_tile >= num_n_tiles_tot:
                                        n_tile = num_n_tiles_tot - _cutlass.Int32(1)
                                else:
                                    n_tile = n_work
                                expert_e = mTileGroup[m_tile]
                                row_start = mTileRowStart[m_tile]

                                gA_shifted = _cute.domain_offset((row_start, 0), tma_tensor_a)
                                gA_mk = _cute.local_tile(gA_shifted, (self.bm_tile, self.bk), (0, None))
                                tCgA = thr_mma.partition_A(gA_mk)
                                if _cutlass.const_expr(self.cluster_n > 1):
                                    tAsA, tAgA = _cpasync.tma_partition(
                                        tma_atom_a,
                                        n_rank,
                                        _cute.make_layout(self.cluster_n),
                                        sA_grp,
                                        _cute.group_modes(tCgA, 0, 3),
                                    )
                                else:
                                    tAsA, tAgA = _cpasync.tma_partition(
                                        tma_atom_a, 0, _cute.make_layout(1), sA_grp, _cute.group_modes(tCgA, 0, 3)
                                    )
                                gB_e = tma_tensor_b[None, None, expert_e]
                                gB_nk = _cute.local_tile(gB_e, (self.bn_tile, self.bk), (n_tile, None))
                                tCgB = thr_mma.partition_B(gB_nk)
                                tBsB, tBgB = _cpasync.tma_partition(
                                    tma_atom_b, 0, _cute.make_layout(1), sB_grp, _cute.group_modes(tCgB, 0, 3)
                                )
                                for k_tile in _cutlass.range(0, num_k_tiles):
                                    pipe_ab.producer_acquire(ab_prod)
                                    tma_bar = pipe_ab.producer_get_barrier(ab_prod)
                                    ab_idx = ab_prod.index
                                    if _cutlass.const_expr(self.cluster_n > 1):
                                        _cute.copy(
                                            tma_atom_a,
                                            tAgA[None, k_tile],
                                            tAsA[None, ab_idx],
                                            tma_bar_ptr=tma_bar,
                                            mcast_mask=a_mcast_mask,
                                        )
                                    else:
                                        _cute.copy(
                                            tma_atom_a, tAgA[None, k_tile], tAsA[None, ab_idx], tma_bar_ptr=tma_bar
                                        )
                                    _cute.copy(tma_atom_b, tBgB[None, k_tile], tBsB[None, ab_idx], tma_bar_ptr=tma_bar)
                                    ab_prod.advance()
                    else:
                        for step in _cutlass.range(0, num_local_tiles):
                            work_idx = cluster_id + step * num_clusters_i32
                            packed = mWorkPack[work_idx]
                            m_tile = packed >> _cutlass.Int32(12)
                            n_work = packed & _cutlass.Int32(4095)
                            if _cutlass.const_expr(self.cluster_n > 1):
                                n_tile = n_work * _cutlass.Int32(self.cluster_n) + n_rank
                                if n_tile >= num_n_tiles_tot:
                                    n_tile = num_n_tiles_tot - _cutlass.Int32(1)
                            else:
                                n_tile = n_work
                            expert_e = mTileGroup[m_tile]
                            row_start = mTileRowStart[m_tile]

                            gA_shifted = _cute.domain_offset((row_start, 0), tma_tensor_a)
                            gA_mk = _cute.local_tile(gA_shifted, (self.bm_tile, self.bk), (0, None))
                            tCgA = thr_mma.partition_A(gA_mk)
                            if _cutlass.const_expr(self.cluster_n > 1):
                                tAsA, tAgA = _cpasync.tma_partition(
                                    tma_atom_a,
                                    n_rank,
                                    _cute.make_layout(self.cluster_n),
                                    sA_grp,
                                    _cute.group_modes(tCgA, 0, 3),
                                )
                            else:
                                tAsA, tAgA = _cpasync.tma_partition(
                                    tma_atom_a, 0, _cute.make_layout(1), sA_grp, _cute.group_modes(tCgA, 0, 3)
                                )
                            gB_e = tma_tensor_b[None, None, expert_e]
                            gB_nk = _cute.local_tile(gB_e, (self.bn_tile, self.bk), (n_tile, None))
                            tCgB = thr_mma.partition_B(gB_nk)
                            tBsB, tBgB = _cpasync.tma_partition(
                                tma_atom_b, 0, _cute.make_layout(1), sB_grp, _cute.group_modes(tCgB, 0, 3)
                            )
                            for k_tile in _cutlass.range(0, num_k_tiles):
                                pipe_ab.producer_acquire(ab_prod)
                                tma_bar = pipe_ab.producer_get_barrier(ab_prod)
                                ab_idx = ab_prod.index
                                if _cutlass.const_expr(self.cluster_n > 1):
                                    _cute.copy(
                                        tma_atom_a,
                                        tAgA[None, k_tile],
                                        tAsA[None, ab_idx],
                                        tma_bar_ptr=tma_bar,
                                        mcast_mask=a_mcast_mask,
                                    )
                                else:
                                    _cute.copy(tma_atom_a, tAgA[None, k_tile], tAsA[None, ab_idx], tma_bar_ptr=tma_bar)
                                _cute.copy(tma_atom_b, tBgB[None, k_tile], tBsB[None, ab_idx], tma_bar_ptr=tma_bar)
                                ab_prod.advance()

                elif warp_idx == 5:
                    if is_leader_cta:
                        ab_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_ab_stages)
                        acc_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_acc_stages)
                        tCrA = tiled_mma_zero.make_fragment_A(sA)
                        tCrB = tiled_mma_zero.make_fragment_B(sB)
                        num_k_blocks = _cute.size(tCrA, mode=[2])

                        if _cutlass.const_expr(self.dynamic_sched):
                            step_m = _cutlass.Int32(0)
                            active_m = _cutlass.Int32(1)
                            while active_m != _cutlass.Int32(0):
                                slot_m = step_m & _cutlass.Int32(7)
                                phase_m = (step_m >> _cutlass.Int32(3)) & _cutlass.Int32(1)
                                _mbar_wait_fwd_w5(sched_full_u32 + _cutlass.Uint32(slot_m * 8), _cutlass.Uint32(phase_m))
                                work_idx_m = _ld_shared_s32(swork_base_u32 + _cutlass.Uint32(slot_m * 4))
                                w5_bar.arrive_and_wait()
                                if lane_id == _cutlass.Int32(0):
                                    if _cutlass.const_expr(self.is_two_cta):
                                        _mbar_arrive_cta0(sched_empty_u32 + _cutlass.Uint32(slot_m * 8))
                                    else:
                                        _mbar_arrive_1cta(sched_empty_u32 + _cutlass.Uint32(slot_m * 8))
                                step_m = step_m + _cutlass.Int32(1)

                                if work_idx_m >= total_work:
                                    active_m = _cutlass.Int32(0)
                                else:
                                    pipe_acc.producer_acquire(acc_prod)
                                    tCt_acc = tCt_acc_staged[None, None, None, acc_prod.index]
                                    if num_k_tiles > _cutlass.Int32(0):
                                        pipe_ab.consumer_wait(ab_cons)
                                        ab_idx_0 = ab_cons.index
                                        tCrA_s0 = tCrA[None, None, None, ab_idx_0]
                                        tCrB_s0 = tCrB[None, None, None, ab_idx_0]
                                        _cute.gemm(
                                            tiled_mma_zero,
                                            tCt_acc,
                                            tCrA_s0[None, None, 0],
                                            tCrB_s0[None, None, 0],
                                            tCt_acc,
                                        )
                                        for k_i in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_acc,
                                                tCt_acc,
                                                tCrA_s0[None, None, k_i],
                                                tCrB_s0[None, None, k_i],
                                                tCt_acc,
                                            )
                                        pipe_ab.consumer_release(ab_cons)
                                        ab_cons.advance()
                                    for _k_tile in _cutlass.range(1, num_k_tiles):
                                        pipe_ab.consumer_wait(ab_cons)
                                        ab_idx_l = ab_cons.index
                                        tCrA_sl = tCrA[None, None, None, ab_idx_l]
                                        tCrB_sl = tCrB[None, None, None, ab_idx_l]
                                        for k_i in _cutlass.range_constexpr(num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_acc,
                                                tCt_acc,
                                                tCrA_sl[None, None, k_i],
                                                tCrB_sl[None, None, k_i],
                                                tCt_acc,
                                            )
                                        pipe_ab.consumer_release(ab_cons)
                                        ab_cons.advance()
                                    pipe_acc.producer_commit(acc_prod)
                                    acc_prod.advance()
                        else:
                            for _step in _cutlass.range(0, num_local_tiles):
                                pipe_acc.producer_acquire(acc_prod)
                                tCt_acc = tCt_acc_staged[None, None, None, acc_prod.index]
                                if num_k_tiles > _cutlass.Int32(0):
                                    pipe_ab.consumer_wait(ab_cons)
                                    ab_idx_0 = ab_cons.index
                                    tCrA_s0 = tCrA[None, None, None, ab_idx_0]
                                    tCrB_s0 = tCrB[None, None, None, ab_idx_0]
                                    _cute.gemm(
                                        tiled_mma_zero,
                                        tCt_acc,
                                        tCrA_s0[None, None, 0],
                                        tCrB_s0[None, None, 0],
                                        tCt_acc,
                                    )
                                    for k_i in _cutlass.range_constexpr(1, num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_acc,
                                            tCt_acc,
                                            tCrA_s0[None, None, k_i],
                                            tCrB_s0[None, None, k_i],
                                            tCt_acc,
                                        )
                                    pipe_ab.consumer_release(ab_cons)
                                    ab_cons.advance()
                                for _k_tile in _cutlass.range(1, num_k_tiles):
                                    pipe_ab.consumer_wait(ab_cons)
                                    ab_idx_l = ab_cons.index
                                    tCrA_sl = tCrA[None, None, None, ab_idx_l]
                                    tCrB_sl = tCrB[None, None, None, ab_idx_l]
                                    for k_i in _cutlass.range_constexpr(num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_acc,
                                            tCt_acc,
                                            tCrA_sl[None, None, k_i],
                                            tCrB_sl[None, None, k_i],
                                            tCt_acc,
                                        )
                                    pipe_ab.consumer_release(ab_cons)
                                    ab_cons.advance()
                                pipe_acc.producer_commit(acc_prod)
                                acc_prod.advance()

                elif warp_idx == 6:
                    if _cutlass.const_expr(self.dynamic_sched):
                        if is_cluster_leader & (lane_id == _cutlass.Int32(0)):
                            work_ctr_addr = _cutlass.Int64(mMeta.iterator.toint()) + _cutlass.Int64(8)
                            s_step = _cutlass.Int32(0)
                            s_active = _cutlass.Int32(1)
                            while s_active != _cutlass.Int32(0):
                                s_slot = s_step & _cutlass.Int32(7)
                                if s_step >= _cutlass.Int32(8):
                                    e_phase = ((s_step - _cutlass.Int32(8)) >> _cutlass.Int32(3)) & _cutlass.Int32(1)
                                    _mbar_wait_fwd_se(
                                        sched_empty_u32 + _cutlass.Uint32(s_slot * 8), _cutlass.Uint32(e_phase)
                                    )
                                w_next = _atomic_add_u32(work_ctr_addr)
                                if _cutlass.const_expr(self.cluster_n == 2):
                                    _sched_bcast_4cta(
                                        swork_base_u32 + _cutlass.Uint32(s_slot * 4),
                                        sched_full_u32 + _cutlass.Uint32(s_slot * 8),
                                        w_next,
                                    )
                                elif _cutlass.const_expr(self.is_two_cta):
                                    _sched_bcast_2cta(
                                        swork_base_u32 + _cutlass.Uint32(s_slot * 4),
                                        sched_full_u32 + _cutlass.Uint32(s_slot * 8),
                                        w_next,
                                    )
                                else:
                                    _sched_bcast_1cta(
                                        swork_base_u32 + _cutlass.Uint32(s_slot * 4),
                                        sched_full_u32 + _cutlass.Uint32(s_slot * 8),
                                        w_next,
                                    )
                                s_step = s_step + _cutlass.Int32(1)
                                if w_next >= total_work:
                                    s_active = _cutlass.Int32(0)

                elif warp_idx == 7:
                    # Concurrent 128-bit streaming tail-row zeroing overlapped with TMA/MMA/epilogue.
                    # Active rows occupy [0, total_assigned) and tail rows occupy [total_assigned, m_rows),
                    # which are strictly disjoint in GMEM.
                    total_assigned_7 = mMeta[1]
                    if (total_assigned_7 > _cutlass.Int32(0)) & (total_assigned_7 < m_rows):
                        tail_rows_7 = m_rows - total_assigned_7
                        grid_ctas_7 = _cutlass.Int32(self.grid_ctas)
                        num_tail_7 = _cutlass.Int32(0)
                        if linear_cta_id < tail_rows_7:
                            num_tail_7 = (tail_rows_7 - linear_cta_id + grid_ctas_7 - _cutlass.Int32(1)) // grid_ctas_7
                        mC_base_7 = _cutlass.Int64(mC.iterator.toint())
                        n_cols_7_i64 = _cutlass.Int64(n_cols)
                        if _cutlass.const_expr(isinstance(n_cols, int) and (n_cols % 8) == 0):
                            n_vec8_7 = _cutlass.Int32(n_cols // 8)
                            n_vsteps_7 = (n_vec8_7 + _cutlass.Int32(31)) >> _cutlass.Int32(5)
                            for r_step_7 in _cutlass.range(0, num_tail_7):
                                g_r_7 = total_assigned_7 + linear_cta_id + r_step_7 * grid_ctas_7
                                row_base_7 = mC_base_7 + (_cutlass.Int64(g_r_7) * n_cols_7_i64) * _cutlass.Int64(2)
                                for v_step_7 in _cutlass.range(0, n_vsteps_7):
                                    v_idx_7 = (v_step_7 << _cutlass.Int32(5)) + lane_id
                                    if v_idx_7 < n_vec8_7:
                                        _stg128_zero(row_base_7 + (_cutlass.Int64(v_idx_7) << _cutlass.Int64(4)))
                        else:
                            zero_bf16_7 = _cutlass.BFloat16(0.0)
                            num_c_steps_7 = (n_cols + _cutlass.Int32(31)) >> _cutlass.Int32(5)
                            for r_step_7 in _cutlass.range(0, num_tail_7):
                                g_r_7 = total_assigned_7 + linear_cta_id + r_step_7 * grid_ctas_7
                                for c_step_7 in _cutlass.range(0, num_c_steps_7):
                                    g_c_7 = (c_step_7 << _cutlass.Int32(5)) + lane_id
                                    if g_c_7 < n_cols:
                                        mC[g_r_7, g_c_7] = zero_bf16_7

            else:
                if _cutlass.const_expr(self.use_reg_reconfig and _REG_INC is not None):
                    _REG_INC(self.reg_wg0)

                tidx_epi = tidx
                acc_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_acc_stages)
                tCt_sample_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                tCt_sub0 = _cute.local_tile(tCt_sample_2d, (self.bm_cta, self.epi_n), (0, 0))
                copy_atom_t2r = _cute.make_copy_atom(
                    _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x32, pack=_tcgen05.Pack.NONE),
                    _cutlass.Float32,
                )
                tiled_t2r = _tcgen05.make_tmem_copy(copy_atom_t2r, tCt_sub0)
                thr_t2r = tiled_t2r.get_slice(tidx_epi)

                c_sub = _cute.make_identity_tensor((self.bm_cta, self.epi_n))
                tDc = thr_t2r.partition_D(c_sub)
                row_loc = tDc[0][0]
                tDr_f32 = _cute.make_rmem_tensor(tDc.shape, _cutlass.Float32)

                sC_base_u32 = _cutlass.Uint32(sC.iterator.toint())
                sC_row_base_0 = sC_base_u32 + _cutlass.Uint32(row_loc) * _cutlass.Uint32(128)
                sC_sw_bits = (sC_row_base_0 >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)

                r_local = tidx_epi >> _cutlass.Int32(3)
                c8_vec = tidx_epi & _cutlass.Int32(7)
                c8_vec_u32 = _cutlass.Uint32(c8_vec)
                c8_col_off = c8_vec * _cutlass.Int32(8)
                mC_base_i64 = _cutlass.Int64(mC.iterator.toint())
                n_cols_i64 = _cutlass.Int64(n_cols)
                epi_stg = _cutlass.Int32(0)

                if _cutlass.const_expr(self.dynamic_sched):
                    step_e = _cutlass.Int32(0)
                    active_e = _cutlass.Int32(1)
                    while active_e != _cutlass.Int32(0):
                        slot_e = step_e & _cutlass.Int32(7)
                        phase_e = (step_e >> _cutlass.Int32(3)) & _cutlass.Int32(1)
                        _mbar_wait_fwd_wg0(sched_full_u32 + _cutlass.Uint32(slot_e * 8), _cutlass.Uint32(phase_e))
                        work_idx_e = _ld_shared_s32(swork_base_u32 + _cutlass.Uint32(slot_e * 4))
                        epi_bar.arrive_and_wait()
                        if tidx_epi == _cutlass.Int32(0):
                            if _cutlass.const_expr(self.is_two_cta):
                                _mbar_arrive_cta0(sched_empty_u32 + _cutlass.Uint32(slot_e * 8))
                            else:
                                _mbar_arrive_1cta(sched_empty_u32 + _cutlass.Uint32(slot_e * 8))
                        step_e = step_e + _cutlass.Int32(1)

                        if work_idx_e >= total_work:
                            active_e = _cutlass.Int32(0)
                        else:
                            packed = mWorkPack[work_idx_e]
                            m_tile = packed >> _cutlass.Int32(12)
                            n_work = packed & _cutlass.Int32(4095)
                            if _cutlass.const_expr(self.cluster_n > 1):
                                n_tile = n_work * _cutlass.Int32(self.cluster_n) + n_rank
                            else:
                                n_tile = n_work
                            row_start = mTileRowStart[m_tile]
                            tile_cnt = mTileRowCount[m_tile]
                            my_row = row_start + v_rank * _cutlass.Int32(self.bm_cta)
                            my_cnt = tile_cnt - v_rank * _cutlass.Int32(self.bm_cta)
                            if my_cnt < _cutlass.Int32(0):
                                my_cnt = _cutlass.Int32(0)
                            if my_cnt > _cutlass.Int32(self.bm_cta):
                                my_cnt = _cutlass.Int32(self.bm_cta)

                            pipe_acc.consumer_wait(acc_cons)
                            if my_cnt == _cutlass.Int32(0):
                                pipe_acc.consumer_release(acc_cons)
                                acc_cons.advance()
                            else:
                                tCt_cur_2d = tCt_acc_staged[None, None, None, acc_cons.index][(None, None), 0, 0]
                                n_base = n_tile * _cutlass.Int32(self.bn_tile)
                                last_sub_col0 = n_base + _cutlass.Int32((self.num_epi_sub - 1) * self.epi_n)
                                for sub in _cutlass.range_constexpr(self.num_epi_sub):
                                    col0 = n_base + _cutlass.Int32(sub * self.epi_n)
                                    if col0 < n_cols:
                                        tDt_sub = thr_t2r.partition_S(
                                            _cute.local_tile(tCt_cur_2d, (self.bm_cta, self.epi_n), (0, sub))
                                        )
                                        _cute.copy(tiled_t2r, tDt_sub, tDr_f32)
                                        _cute.arch.fence_view_async_tmem_load()
                                        if _cutlass.const_expr(sub == self.num_epi_sub - 1):
                                            pipe_acc.consumer_release(acc_cons)
                                            acc_cons.advance()

                                        if _cutlass.const_expr(self.prepack_epi):
                                            # Zero-fence register pack overlaps previous TMA store drain.
                                            for c8 in _cutlass.range_constexpr(8):
                                                b = c8 * 8
                                                p4 = c8 * 4
                                                if _cutlass.const_expr(self.act_mode == 0):
                                                    tDr_f32[p4 + 0] = _cvt2_none_pack_f32(tDr_f32[b + 0], tDr_f32[b + 1])
                                                    tDr_f32[p4 + 1] = _cvt2_none_pack_f32(tDr_f32[b + 2], tDr_f32[b + 3])
                                                    tDr_f32[p4 + 2] = _cvt2_none_pack_f32(tDr_f32[b + 4], tDr_f32[b + 5])
                                                    tDr_f32[p4 + 3] = _cvt2_none_pack_f32(tDr_f32[b + 6], tDr_f32[b + 7])
                                                elif _cutlass.const_expr(self.act_mode == 1):
                                                    tDr_f32[p4 + 0] = _cvt2_relu2_pack_f32(
                                                        tDr_f32[b + 0], tDr_f32[b + 1]
                                                    )
                                                    tDr_f32[p4 + 1] = _cvt2_relu2_pack_f32(
                                                        tDr_f32[b + 2], tDr_f32[b + 3]
                                                    )
                                                    tDr_f32[p4 + 2] = _cvt2_relu2_pack_f32(
                                                        tDr_f32[b + 4], tDr_f32[b + 5]
                                                    )
                                                    tDr_f32[p4 + 3] = _cvt2_relu2_pack_f32(
                                                        tDr_f32[b + 6], tDr_f32[b + 7]
                                                    )
                                                elif _cutlass.const_expr(self.act_mode == 2):
                                                    tDr_f32[p4 + 0] = _cvt2_silu_pack_f32(tDr_f32[b + 0], tDr_f32[b + 1])
                                                    tDr_f32[p4 + 1] = _cvt2_silu_pack_f32(tDr_f32[b + 2], tDr_f32[b + 3])
                                                    tDr_f32[p4 + 2] = _cvt2_silu_pack_f32(tDr_f32[b + 4], tDr_f32[b + 5])
                                                    tDr_f32[p4 + 3] = _cvt2_silu_pack_f32(tDr_f32[b + 6], tDr_f32[b + 7])
                                                else:
                                                    tDr_f32[p4 + 0] = _cvt2_gelu_pack_f32(tDr_f32[b + 0], tDr_f32[b + 1])
                                                    tDr_f32[p4 + 1] = _cvt2_gelu_pack_f32(tDr_f32[b + 2], tDr_f32[b + 3])
                                                    tDr_f32[p4 + 2] = _cvt2_gelu_pack_f32(tDr_f32[b + 4], tDr_f32[b + 5])
                                                    tDr_f32[p4 + 3] = _cvt2_gelu_pack_f32(tDr_f32[b + 6], tDr_f32[b + 7])

                                        if warp_idx == 0:
                                            _cute.arch.cp_async_bulk_wait_group(1, read=True)
                                        epi_bar.arrive_and_wait()

                                        stg_off_u32 = _cutlass.Uint32(epi_stg) * _cutlass.Uint32(16384)
                                        sC_stg_row_base = sC_row_base_0 + stg_off_u32
                                        if _cutlass.const_expr(self.prepack_epi):
                                            for c8 in _cutlass.range_constexpr(8):
                                                addr = sC_stg_row_base + (
                                                    (_cutlass.Uint32(c8) ^ sC_sw_bits) * _cutlass.Uint32(16)
                                                )
                                                p4 = c8 * 4
                                                _st_shared_v4_f32(
                                                    addr,
                                                    tDr_f32[p4 + 0],
                                                    tDr_f32[p4 + 1],
                                                    tDr_f32[p4 + 2],
                                                    tDr_f32[p4 + 3],
                                                )
                                        else:
                                            for c8 in _cutlass.range_constexpr(8):
                                                addr = sC_stg_row_base + (
                                                    (_cutlass.Uint32(c8) ^ sC_sw_bits) * _cutlass.Uint32(16)
                                                )
                                                b = c8 * 8
                                                if _cutlass.const_expr(self.act_mode == 0):
                                                    _cvt8_none_sts128(
                                                        addr,
                                                        tDr_f32[b + 0],
                                                        tDr_f32[b + 1],
                                                        tDr_f32[b + 2],
                                                        tDr_f32[b + 3],
                                                        tDr_f32[b + 4],
                                                        tDr_f32[b + 5],
                                                        tDr_f32[b + 6],
                                                        tDr_f32[b + 7],
                                                    )
                                                elif _cutlass.const_expr(self.act_mode == 1):
                                                    _cvt8_relu2_sts128(
                                                        addr,
                                                        tDr_f32[b + 0],
                                                        tDr_f32[b + 1],
                                                        tDr_f32[b + 2],
                                                        tDr_f32[b + 3],
                                                        tDr_f32[b + 4],
                                                        tDr_f32[b + 5],
                                                        tDr_f32[b + 6],
                                                        tDr_f32[b + 7],
                                                    )
                                                elif _cutlass.const_expr(self.act_mode == 2):
                                                    _cvt8_silu_sts128(
                                                        addr,
                                                        tDr_f32[b + 0],
                                                        tDr_f32[b + 1],
                                                        tDr_f32[b + 2],
                                                        tDr_f32[b + 3],
                                                        tDr_f32[b + 4],
                                                        tDr_f32[b + 5],
                                                        tDr_f32[b + 6],
                                                        tDr_f32[b + 7],
                                                    )
                                                else:
                                                    _cvt8_gelu_sts128(
                                                        addr,
                                                        tDr_f32[b + 0],
                                                        tDr_f32[b + 1],
                                                        tDr_f32[b + 2],
                                                        tDr_f32[b + 3],
                                                        tDr_f32[b + 4],
                                                        tDr_f32[b + 5],
                                                        tDr_f32[b + 6],
                                                        tDr_f32[b + 7],
                                                    )
                                        _cute.arch.fence_view_async_shared()
                                        epi_bar.arrive_and_wait()

                                        if (my_cnt == _cutlass.Int32(self.bm_cta)) & (
                                            col0 + _cutlass.Int32(self.epi_n) <= n_cols
                                        ):
                                            if warp_idx == 0:
                                                col_sub = col0 // _cutlass.Int32(self.epi_n)
                                                gC_shifted = _cute.domain_offset((my_row, 0), gC_tma)
                                                gC_tile = _cute.local_tile(
                                                    gC_shifted, (self.bm_cta, self.epi_n), (0, col_sub)
                                                )
                                                sC_cur = sC[None, None, epi_stg]
                                                tCsC, tCgC = _cpasync.tma_partition(
                                                    tma_c_st,
                                                    0,
                                                    _cute.make_layout(1),
                                                    _cute.group_modes(sC_cur, 0, 2),
                                                    _cute.group_modes(gC_tile, 0, 2),
                                                )
                                                _cute.copy(tma_c_st, tCsC, tCgC)
                                                _cute.arch.cp_async_bulk_commit_group()
                                            epi_stg = epi_stg ^ _cutlass.Int32(1)
                                        else:
                                            g_col = col0 + c8_col_off
                                            if g_col < n_cols:
                                                sC_stg_base = sC_base_u32 + stg_off_u32
                                                g_col_i64 = _cutlass.Int64(g_col)
                                                for rb in _cutlass.range_constexpr(8):
                                                    r = _cutlass.Int32(rb * 16) + r_local
                                                    if r < my_cnt:
                                                        sw_c8 = c8_vec_u32 ^ (_cutlass.Uint32(r) & _cutlass.Uint32(7))
                                                        s_addr = (
                                                            sC_stg_base
                                                            + _cutlass.Uint32(r) * _cutlass.Uint32(128)
                                                            + sw_c8 * _cutlass.Uint32(16)
                                                        )
                                                        g_addr = mC_base_i64 + (
                                                            _cutlass.Int64(my_row + r) * n_cols_i64 + g_col_i64
                                                        ) * _cutlass.Int64(2)
                                                        _lds128_stg128(s_addr, g_addr)
                                            epi_bar.arrive_and_wait()
                                if last_sub_col0 >= n_cols:
                                    pipe_acc.consumer_release(acc_cons)
                                    acc_cons.advance()
                else:
                    for step in _cutlass.range(0, num_local_tiles):
                        work_idx = cluster_id + step * num_clusters_i32
                        packed = mWorkPack[work_idx]
                        m_tile = packed >> _cutlass.Int32(12)
                        n_work = packed & _cutlass.Int32(4095)
                        if _cutlass.const_expr(self.cluster_n > 1):
                            n_tile = n_work * _cutlass.Int32(self.cluster_n) + n_rank
                        else:
                            n_tile = n_work
                        row_start = mTileRowStart[m_tile]
                        tile_cnt = mTileRowCount[m_tile]
                        my_row = row_start + v_rank * _cutlass.Int32(self.bm_cta)
                        my_cnt = tile_cnt - v_rank * _cutlass.Int32(self.bm_cta)
                        if my_cnt < _cutlass.Int32(0):
                            my_cnt = _cutlass.Int32(0)
                        if my_cnt > _cutlass.Int32(self.bm_cta):
                            my_cnt = _cutlass.Int32(self.bm_cta)

                        pipe_acc.consumer_wait(acc_cons)
                        if my_cnt == _cutlass.Int32(0):
                            pipe_acc.consumer_release(acc_cons)
                            acc_cons.advance()
                        else:
                            tCt_cur_2d = tCt_acc_staged[None, None, None, acc_cons.index][(None, None), 0, 0]
                            n_base = n_tile * _cutlass.Int32(self.bn_tile)
                            last_sub_col0 = n_base + _cutlass.Int32((self.num_epi_sub - 1) * self.epi_n)
                            for sub in _cutlass.range_constexpr(self.num_epi_sub):
                                col0 = n_base + _cutlass.Int32(sub * self.epi_n)
                                if col0 < n_cols:
                                    tDt_sub = thr_t2r.partition_S(
                                        _cute.local_tile(tCt_cur_2d, (self.bm_cta, self.epi_n), (0, sub))
                                    )
                                    _cute.copy(tiled_t2r, tDt_sub, tDr_f32)
                                    _cute.arch.fence_view_async_tmem_load()
                                    if _cutlass.const_expr(sub == self.num_epi_sub - 1):
                                        pipe_acc.consumer_release(acc_cons)
                                        acc_cons.advance()

                                    if _cutlass.const_expr(self.prepack_epi):
                                        # Zero-fence register pack overlaps previous TMA store drain.
                                        for c8 in _cutlass.range_constexpr(8):
                                            b = c8 * 8
                                            p4 = c8 * 4
                                            if _cutlass.const_expr(self.act_mode == 0):
                                                tDr_f32[p4 + 0] = _cvt2_none_pack_f32(tDr_f32[b + 0], tDr_f32[b + 1])
                                                tDr_f32[p4 + 1] = _cvt2_none_pack_f32(tDr_f32[b + 2], tDr_f32[b + 3])
                                                tDr_f32[p4 + 2] = _cvt2_none_pack_f32(tDr_f32[b + 4], tDr_f32[b + 5])
                                                tDr_f32[p4 + 3] = _cvt2_none_pack_f32(tDr_f32[b + 6], tDr_f32[b + 7])
                                            elif _cutlass.const_expr(self.act_mode == 1):
                                                tDr_f32[p4 + 0] = _cvt2_relu2_pack_f32(tDr_f32[b + 0], tDr_f32[b + 1])
                                                tDr_f32[p4 + 1] = _cvt2_relu2_pack_f32(tDr_f32[b + 2], tDr_f32[b + 3])
                                                tDr_f32[p4 + 2] = _cvt2_relu2_pack_f32(tDr_f32[b + 4], tDr_f32[b + 5])
                                                tDr_f32[p4 + 3] = _cvt2_relu2_pack_f32(tDr_f32[b + 6], tDr_f32[b + 7])
                                            elif _cutlass.const_expr(self.act_mode == 2):
                                                tDr_f32[p4 + 0] = _cvt2_silu_pack_f32(tDr_f32[b + 0], tDr_f32[b + 1])
                                                tDr_f32[p4 + 1] = _cvt2_silu_pack_f32(tDr_f32[b + 2], tDr_f32[b + 3])
                                                tDr_f32[p4 + 2] = _cvt2_silu_pack_f32(tDr_f32[b + 4], tDr_f32[b + 5])
                                                tDr_f32[p4 + 3] = _cvt2_silu_pack_f32(tDr_f32[b + 6], tDr_f32[b + 7])
                                            else:
                                                tDr_f32[p4 + 0] = _cvt2_gelu_pack_f32(tDr_f32[b + 0], tDr_f32[b + 1])
                                                tDr_f32[p4 + 1] = _cvt2_gelu_pack_f32(tDr_f32[b + 2], tDr_f32[b + 3])
                                                tDr_f32[p4 + 2] = _cvt2_gelu_pack_f32(tDr_f32[b + 4], tDr_f32[b + 5])
                                                tDr_f32[p4 + 3] = _cvt2_gelu_pack_f32(tDr_f32[b + 6], tDr_f32[b + 7])

                                    if warp_idx == 0:
                                        _cute.arch.cp_async_bulk_wait_group(1, read=True)
                                    epi_bar.arrive_and_wait()

                                    stg_off_u32 = _cutlass.Uint32(epi_stg) * _cutlass.Uint32(16384)
                                    sC_stg_row_base = sC_row_base_0 + stg_off_u32
                                    if _cutlass.const_expr(self.prepack_epi):
                                        for c8 in _cutlass.range_constexpr(8):
                                            addr = sC_stg_row_base + (
                                                (_cutlass.Uint32(c8) ^ sC_sw_bits) * _cutlass.Uint32(16)
                                            )
                                            p4 = c8 * 4
                                            _st_shared_v4_f32(
                                                addr,
                                                tDr_f32[p4 + 0],
                                                tDr_f32[p4 + 1],
                                                tDr_f32[p4 + 2],
                                                tDr_f32[p4 + 3],
                                            )
                                    else:
                                        for c8 in _cutlass.range_constexpr(8):
                                            addr = sC_stg_row_base + (
                                                (_cutlass.Uint32(c8) ^ sC_sw_bits) * _cutlass.Uint32(16)
                                            )
                                            b = c8 * 8
                                            if _cutlass.const_expr(self.act_mode == 0):
                                                _cvt8_none_sts128(
                                                    addr,
                                                    tDr_f32[b + 0],
                                                    tDr_f32[b + 1],
                                                    tDr_f32[b + 2],
                                                    tDr_f32[b + 3],
                                                    tDr_f32[b + 4],
                                                    tDr_f32[b + 5],
                                                    tDr_f32[b + 6],
                                                    tDr_f32[b + 7],
                                                )
                                            elif _cutlass.const_expr(self.act_mode == 1):
                                                _cvt8_relu2_sts128(
                                                    addr,
                                                    tDr_f32[b + 0],
                                                    tDr_f32[b + 1],
                                                    tDr_f32[b + 2],
                                                    tDr_f32[b + 3],
                                                    tDr_f32[b + 4],
                                                    tDr_f32[b + 5],
                                                    tDr_f32[b + 6],
                                                    tDr_f32[b + 7],
                                                )
                                            elif _cutlass.const_expr(self.act_mode == 2):
                                                _cvt8_silu_sts128(
                                                    addr,
                                                    tDr_f32[b + 0],
                                                    tDr_f32[b + 1],
                                                    tDr_f32[b + 2],
                                                    tDr_f32[b + 3],
                                                    tDr_f32[b + 4],
                                                    tDr_f32[b + 5],
                                                    tDr_f32[b + 6],
                                                    tDr_f32[b + 7],
                                                )
                                            else:
                                                _cvt8_gelu_sts128(
                                                    addr,
                                                    tDr_f32[b + 0],
                                                    tDr_f32[b + 1],
                                                    tDr_f32[b + 2],
                                                    tDr_f32[b + 3],
                                                    tDr_f32[b + 4],
                                                    tDr_f32[b + 5],
                                                    tDr_f32[b + 6],
                                                    tDr_f32[b + 7],
                                                )
                                    _cute.arch.fence_view_async_shared()
                                    epi_bar.arrive_and_wait()

                                    if (my_cnt == _cutlass.Int32(self.bm_cta)) & (
                                        col0 + _cutlass.Int32(self.epi_n) <= n_cols
                                    ):
                                        if warp_idx == 0:
                                            col_sub = col0 // _cutlass.Int32(self.epi_n)
                                            gC_shifted = _cute.domain_offset((my_row, 0), gC_tma)
                                            gC_tile = _cute.local_tile(
                                                gC_shifted, (self.bm_cta, self.epi_n), (0, col_sub)
                                            )
                                            sC_cur = sC[None, None, epi_stg]
                                            tCsC, tCgC = _cpasync.tma_partition(
                                                tma_c_st,
                                                0,
                                                _cute.make_layout(1),
                                                _cute.group_modes(sC_cur, 0, 2),
                                                _cute.group_modes(gC_tile, 0, 2),
                                            )
                                            _cute.copy(tma_c_st, tCsC, tCgC)
                                            _cute.arch.cp_async_bulk_commit_group()
                                        epi_stg = epi_stg ^ _cutlass.Int32(1)
                                    else:
                                        g_col = col0 + c8_col_off
                                        if g_col < n_cols:
                                            sC_stg_base = sC_base_u32 + stg_off_u32
                                            g_col_i64 = _cutlass.Int64(g_col)
                                            for rb in _cutlass.range_constexpr(8):
                                                r = _cutlass.Int32(rb * 16) + r_local
                                                if r < my_cnt:
                                                    sw_c8 = c8_vec_u32 ^ (_cutlass.Uint32(r) & _cutlass.Uint32(7))
                                                    s_addr = (
                                                        sC_stg_base
                                                        + _cutlass.Uint32(r) * _cutlass.Uint32(128)
                                                        + sw_c8 * _cutlass.Uint32(16)
                                                    )
                                                    g_addr = mC_base_i64 + (
                                                        _cutlass.Int64(my_row + r) * n_cols_i64 + g_col_i64
                                                    ) * _cutlass.Int64(2)
                                                    _lds128_stg128(s_addr, g_addr)
                                        epi_bar.arrive_and_wait()
                            if last_sub_col0 >= n_cols:
                                pipe_acc.consumer_release(acc_cons)
                                acc_cons.advance()

                if warp_idx == 0:
                    _cute.arch.cp_async_bulk_wait_group(0, read=True)
                epi_bar.arrive_and_wait()

                # When total_assigned > 0, Warp 7 already zeroed [total_assigned, m_rows) concurrently.
                # Only handle the all-empty edge case (total_assigned == 0) here with 128-bit streaming stores.
                total_assigned = mMeta[1]
                if (total_assigned == _cutlass.Int32(0)) & (m_rows > _cutlass.Int32(0)):
                    grid_ctas_i32 = _cutlass.Int32(self.grid_ctas)
                    num_tail_rows = _cutlass.Int32(0)
                    if linear_cta_id < m_rows:
                        num_tail_rows = (m_rows - linear_cta_id + grid_ctas_i32 - _cutlass.Int32(1)) // grid_ctas_i32
                    if _cutlass.const_expr(isinstance(n_cols, int) and (n_cols % 8) == 0):
                        n_vec8 = _cutlass.Int32(n_cols // 8)
                        n_vsteps = (n_vec8 + _cutlass.Int32(127)) >> _cutlass.Int32(7)
                        for r_step in _cutlass.range(0, num_tail_rows):
                            g_r = linear_cta_id + r_step * grid_ctas_i32
                            row_base = mC_base_i64 + (_cutlass.Int64(g_r) * n_cols_i64) * _cutlass.Int64(2)
                            for v_step in _cutlass.range(0, n_vsteps):
                                v_idx = (v_step << _cutlass.Int32(7)) + tidx_epi
                                if v_idx < n_vec8:
                                    _stg128_zero(row_base + (_cutlass.Int64(v_idx) << _cutlass.Int64(4)))
                    else:
                        zero_bf16 = _cutlass.BFloat16(0.0)
                        num_c_steps = (n_cols + _cutlass.Int32(127)) >> _cutlass.Int32(7)
                        for r_step in _cutlass.range(0, num_tail_rows):
                            g_r = linear_cta_id + r_step * grid_ctas_i32
                            for c_step in _cutlass.range(0, num_c_steps):
                                g_c = (c_step << _cutlass.Int32(7)) + tidx_epi
                                if g_c < n_cols:
                                    mC[g_r, g_c] = zero_bf16

            if _cutlass.const_expr(self.is_two_cta):
                _cute.arch.cluster_arrive_relaxed()
                _cute.arch.cluster_wait()
            else:
                _cute.arch.sync_threads()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_base)

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mA: _cute.Tensor,
            mB: _cute.Tensor,
            mGroupSizes: _cute.Tensor,
            mTileGroup: _cute.Tensor,
            mTileRowStart: _cute.Tensor,
            mTileRowCount: _cute.Tensor,
            mWorkPack: _cute.Tensor,
            mMeta: _cute.Tensor,
            mC: _cute.Tensor,
        ):
            tiled_mma_zero = _make_mma_op_bf16(
                (self.bm_tile, self.bn_tile), self.cta_group, _tcgen05.OperandSource.SMEM, self.a_major, self.b_major
            )
            tiled_mma_acc = _make_mma_op_bf16(
                (self.bm_tile, self.bn_tile), self.cta_group, _tcgen05.OperandSource.SMEM, self.a_major, self.b_major
            )
            if _cutlass.const_expr(self.transpose_rhs):
                mB_nke = _permute_tensor(mB, [1, 2, 0])
            else:
                mB_nke = _permute_tensor(mB, [2, 1, 0])

            mma_tiler_mnk = (self.bm_tile, self.bn_tile, self.bk)
            sA_layout_staged = _sm100_utils.make_smem_layout_a(
                tiled_mma_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_ab_stages
            )
            sB_layout_staged = _sm100_utils.make_smem_layout_b(
                tiled_mma_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_ab_stages
            )
            sA_layout_s0 = _cute.slice_(sA_layout_staged, (None, None, None, 0))
            sB_layout_s0 = _cute.slice_(sB_layout_staged, (None, None, None, 0))
            sC_layout_staged = _make_sw128_k_layout(self.bm_cta, self.epi_n, stages=self.epi_stages)
            sC_layout_s0 = _make_sw128_k_layout(self.bm_cta, self.epi_n)

            cluster_layout_vmnk = _cute.make_layout((self.cluster_m, 1, self.cluster_n, 1))
            if _cutlass.const_expr(self.cluster_n > 1):
                g2s_op_a = _cpasync.CopyBulkTensorTileG2SMulticastOp(self.cta_group)
            else:
                g2s_op_a = _cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            g2s_op_b = _cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            s2g_op = _cpasync.CopyBulkTensorTileS2GOp()
            tma_atom_a, tma_tensor_a = _MAKE_TMA_A(
                g2s_op_a, mA, sA_layout_s0, mma_tiler_mnk, tiled_mma_zero, cluster_layout_vmnk.shape
            )
            tma_atom_b, tma_tensor_b = _MAKE_TMA_B(
                g2s_op_b, mB_nke, sB_layout_s0, mma_tiler_mnk, tiled_mma_zero, cluster_layout_vmnk.shape
            )
            tma_c_st, gC_tma = _cpasync.make_tiled_tma_atom(s2g_op, mC, sC_layout_s0, (self.bm_cta, self.epi_n))

            num_n_tiles_dyn = (mC.shape[1] + _cutlass.Int32(self.bn_tile - 1)) // _cutlass.Int32(self.bn_tile)
            num_n_work_dyn = (num_n_tiles_dyn + _cutlass.Int32(self.cluster_n - 1)) // _cutlass.Int32(self.cluster_n)
            self.schedule_kernel(
                mGroupSizes,
                mTileGroup,
                mTileRowStart,
                mTileRowCount,
                mWorkPack,
                mMeta,
                mA.shape[0],
                num_n_work_dyn,
            ).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)

            self.persistent_kernel(
                tiled_mma_zero,
                tiled_mma_acc,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_c_st,
                gC_tma,
                mC,
                mTileGroup,
                mTileRowStart,
                mTileRowCount,
                mWorkPack,
                mMeta,
                sA_layout_staged,
                sB_layout_staged,
                sC_layout_staged,
            ).launch(
                grid=(self.num_clusters * self.cluster_m, self.cluster_n, 1),
                block=(256, 1, 1),
                cluster=(self.cluster_m, self.cluster_n, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

    class CuteGmmDrhsKernel:
        """Async Warp-7 128-bit ``STS.128`` TailZero persistent Blackwell SM100+ ``drhs`` kernel."""

        def __init__(
            self,
            *,
            use_2cta=True,
            cluster_n=1,
            bm_tile=256,
            bn_tile=256,
            bk_red=64,
            ab_stages=5,
            acc_stages=2,
            panel_m=8,
            dynamic_sched=True,
            use_reg_reconfig=False,
            prepack_epi=True,
            num_sms=148,
        ):
            self.is_two_cta = bool(use_2cta)
            self.cluster_n = int(cluster_n)
            if self.cluster_n not in (1, 2):
                raise ValueError(f"cluster_n must be 1 or 2, got {self.cluster_n}.")
            if self.cluster_n > 1 and not self.is_two_cta:
                raise ValueError("cluster_n > 1 requires use_2cta=True.")
            self.dynamic_sched = bool(dynamic_sched)
            self.use_reg_reconfig = bool(use_reg_reconfig)
            self.prepack_epi = bool(prepack_epi)
            self.cta_group = _tcgen05.CtaGroup.TWO if self.is_two_cta else _tcgen05.CtaGroup.ONE
            self.cluster_m = 2 if self.is_two_cta else 1
            self.cluster_size = self.cluster_m * self.cluster_n
            self.num_clusters = max(1, int(num_sms) // self.cluster_size)
            self.grid_ctas = self.num_clusters * self.cluster_size

            self.bm_tile = int(bm_tile)
            self.bm_cta = 128
            self.bn_tile = int(bn_tile)
            self.bn_cta = self.bn_tile // self.cluster_m
            if self.bn_cta not in (64, 96, 128, 256):
                raise ValueError(f"Unsupported bn_cta={self.bn_cta} for 128-bit SMEM row zeroing.")
            self.bk_red = int(bk_red)
            self.num_ab_stages = int(ab_stages)
            if self.num_ab_stages > 15:
                raise ValueError("16-slot tail_issued/tail_ready rings require num_ab_stages <= 15.")
            self.num_acc_stages = int(acc_stages)
            self.panel_m = int(panel_m)
            self.sched_stages = 8
            self.epi_n = 64
            self.epi_stages = 2
            self.num_epi_sub = self.bn_tile // self.epi_n
            self.tmem_cols_used = self.bn_tile * self.num_acc_stages
            self.tmem_alloc_cols = _next_pow2(self.tmem_cols_used)
            if self.tmem_alloc_cols > 512:
                raise ValueError(f"tmem_alloc_cols={self.tmem_alloc_cols} exceeds SM100 512-column TMEM limit.")
            self.epi_threads_cluster = 256 if self.is_two_cta else 128
            self.ab_tx_bytes = (self.bm_tile * self.bk_red + self.bn_tile * self.bk_red) * 2
            self.empty_cnt_host = (7 * self.cluster_n) if self.is_two_cta else 4
            self.a_major = _MAJOR_MODE.MN
            self.b_major = _MAJOR_MODE.MN
            self.reg_wg0 = 232
            self.reg_wg1 = 64

            ab_mbar_cnt = self.num_ab_stages * 2
            acc_mbar_cnt = self.num_acc_stages * 2
            sched_stages = self.sched_stages

            @_cute.struct
            class _DrhsSharedStorage:
                ab_mbar: _cute.struct.MemRange[_cutlass.Int64, ab_mbar_cnt]
                acc_mbar: _cute.struct.MemRange[_cutlass.Int64, acc_mbar_cnt]
                tail_issued_mbar: _cute.struct.MemRange[_cutlass.Int64, 16]
                tail_ready_mbar: _cute.struct.MemRange[_cutlass.Int64, 16]
                tail_sync_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                sched_full_mbar: _cute.struct.MemRange[_cutlass.Int64, sched_stages]
                sched_empty_mbar: _cute.struct.MemRange[_cutlass.Int64, sched_stages]
                s_work: _cute.struct.MemRange[_cutlass.Int32, sched_stages]
                tmem_dealloc_mbar: _cutlass.Int64
                tmem_holding_buf: _cutlass.Int32

            self.shared_storage = _DrhsSharedStorage

        @_cute.kernel
        def schedule_kernel(
            self,
            mGroupSizes: _cute.Tensor,
            mGroupStarts: _cute.Tensor,
            mGroupSizesEff: _cute.Tensor,
            mSortedExperts: _cute.Tensor,
            mTileMN: _cute.Tensor,
            mMeta: _cute.Tensor,
            m_rows: _cutlass.Int32,
            num_m_tiles: _cutlass.Int32,
            num_n_tiles: _cutlass.Int32,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            warp_idx = tidx >> _cutlass.Int32(5)
            lane_id = tidx & _cutlass.Int32(31)
            num_e = mGroupSizes.shape[0]
            num_e_i32 = _cutlass.Int32(num_e)
            exp_work = num_m_tiles * num_n_tiles
            panel_m_i32 = _cutlass.Int32(self.panel_m)
            panel_work = panel_m_i32 * num_n_tiles
            panel_is_pow2 = (self.panel_m & (self.panel_m - 1)) == 0
            panel_shift = self.panel_m.bit_length() - 1

            if _cutlass.const_expr(isinstance(num_e, int) and num_e <= 1024):
                sort_n = _next_pow2(num_e)
                log2_sort_n = sort_n.bit_length() - 1
                num_chunks = _cutlass.Int32(1)
            else:
                sort_n = 1024
                log2_sort_n = 10
                num_chunks = (num_e_i32 + _cutlass.Int32(1023)) >> _cutlass.Int32(10)

            smem = _cu_utils.SmemAllocator()
            s_key = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((1024,)), byte_alignment=16)
            s_val = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((1024,)), byte_alignment=16)
            s_scan_a = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((256,)), byte_alignment=16)
            s_scan_b = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((256,)), byte_alignment=16)

            mt_iters = (num_m_tiles + _cutlass.Int32(7)) >> _cutlass.Int32(3)
            nt_iters = (num_n_tiles + _cutlass.Int32(31)) >> _cutlass.Int32(5)
            for mt_it in _cutlass.range(0, mt_iters):
                mt = (mt_it << _cutlass.Int32(3)) + warp_idx
                if mt < num_m_tiles:
                    if _cutlass.const_expr(panel_is_pow2):
                        p_idx = mt >> _cutlass.Int32(panel_shift)
                        p_start = p_idx << _cutlass.Int32(panel_shift)
                    else:
                        p_idx = mt // panel_m_i32
                        p_start = p_idx * panel_m_i32
                    p_m = num_m_tiles - p_start
                    if p_m > panel_m_i32:
                        p_m = panel_m_i32
                    mt_in_panel = mt - p_start
                    w_base = p_idx * panel_work + mt_in_panel
                    mt_shifted = mt << _cutlass.Int32(12)
                    odd_panel = p_idx & _cutlass.Int32(1)
                    n_last = num_n_tiles - _cutlass.Int32(1)
                    for nt_it in _cutlass.range(0, nt_iters):
                        nt = (nt_it << _cutlass.Int32(5)) + lane_id
                        if nt < num_n_tiles:
                            nt_pos = nt
                            if odd_panel != _cutlass.Int32(0):
                                nt_pos = n_last - nt
                            mTileMN[w_base + nt_pos * p_m] = mt_shifted | nt
            _cute.arch.sync_threads()

            row_cursor = _cutlass.Int32(0)

            t4 = tidx << _cutlass.Int32(2)
            for chunk_idx in _cutlass.range(0, num_chunks):
                base_e = chunk_idx << _cutlass.Int32(10)
                chunk_e = num_e_i32 - base_e
                if chunk_e > _cutlass.Int32(1024):
                    chunk_e = _cutlass.Int32(1024)
                rem_m = m_rows - row_cursor

                for k_ld in _cutlass.range_constexpr(4):
                    loc_i = _cutlass.Int32(k_ld * 256) + tidx
                    val_g = _cutlass.Int32(0)
                    if loc_i < chunk_e:
                        val_g = mGroupSizes[base_e + loc_i]
                        if val_g < _cutlass.Int32(0):
                            val_g = _cutlass.Int32(0)
                        if val_g > rem_m:
                            val_g = rem_m
                    s_key[loc_i] = val_g
                _cute.arch.sync_threads()

                v0 = s_key[t4]
                v1 = s_key[t4 + _cutlass.Int32(1)]
                v2 = s_key[t4 + _cutlass.Int32(2)]
                v3 = s_key[t4 + _cutlass.Int32(3)]
                p1 = v0
                r1 = rem_m - p1
                c1 = v1
                if c1 > r1:
                    c1 = r1
                p2 = p1 + c1
                r2 = rem_m - p2
                c2 = v2
                if c2 > r2:
                    c2 = r2
                p3 = p2 + c2
                r3 = rem_m - p3
                c3 = v3
                if c3 > r3:
                    c3 = r3
                t_sum = p3 + c3
                s_scan_a[tidx] = t_sum
                _cute.arch.sync_threads()

                for bit in _cutlass.range_constexpr(8):
                    offset = 1 << bit
                    if _cutlass.const_expr((bit & 1) == 0):
                        val = s_scan_a[tidx]
                        if tidx >= _cutlass.Int32(offset):
                            other = s_scan_a[tidx - _cutlass.Int32(offset)]
                            room = rem_m - other
                            if val > room:
                                val = room
                            val = other + val
                        s_scan_b[tidx] = val
                    else:
                        val = s_scan_b[tidx]
                        if tidx >= _cutlass.Int32(offset):
                            other = s_scan_b[tidx - _cutlass.Int32(offset)]
                            room = rem_m - other
                            if val > room:
                                val = room
                            val = other + val
                        s_scan_a[tidx] = val
                    _cute.arch.sync_threads()

                chunk_rows = s_scan_a[255]
                blk_base = _cutlass.Int32(0)
                if tidx > _cutlass.Int32(0):
                    blk_base = s_scan_a[tidx - _cutlass.Int32(1)]
                s0 = blk_base
                rm0 = rem_m - blk_base
                d1 = p1
                if d1 > rm0:
                    d1 = rm0
                s1 = blk_base + d1
                d2 = p2
                if d2 > rm0:
                    d2 = rm0
                s2 = blk_base + d2
                d3 = p3
                if d3 > rm0:
                    d3 = rm0
                s3 = blk_base + d3
                d4 = t_sum
                if d4 > rm0:
                    d4 = rm0
                s4 = blk_base + d4

                g0 = s1 - s0
                g1 = s2 - s1
                g2 = s3 - s2
                g3 = s4 - s3

                loc0 = t4
                if loc0 < chunk_e:
                    mGroupStarts[base_e + loc0] = row_cursor + s0
                    mGroupSizesEff[base_e + loc0] = g0
                    s_key[loc0] = g0
                else:
                    s_key[loc0] = _cutlass.Int32(-1)
                s_val[loc0] = base_e + loc0

                loc1 = t4 + _cutlass.Int32(1)
                if loc1 < chunk_e:
                    mGroupStarts[base_e + loc1] = row_cursor + s1
                    mGroupSizesEff[base_e + loc1] = g1
                    s_key[loc1] = g1
                else:
                    s_key[loc1] = _cutlass.Int32(-1)
                s_val[loc1] = base_e + loc1

                loc2 = t4 + _cutlass.Int32(2)
                if loc2 < chunk_e:
                    mGroupStarts[base_e + loc2] = row_cursor + s2
                    mGroupSizesEff[base_e + loc2] = g2
                    s_key[loc2] = g2
                else:
                    s_key[loc2] = _cutlass.Int32(-1)
                s_val[loc2] = base_e + loc2

                loc3 = t4 + _cutlass.Int32(3)
                if loc3 < chunk_e:
                    mGroupStarts[base_e + loc3] = row_cursor + s3
                    mGroupSizesEff[base_e + loc3] = g3
                    s_key[loc3] = g3
                else:
                    s_key[loc3] = _cutlass.Int32(-1)
                s_val[loc3] = base_e + loc3
                _cute.arch.sync_threads()

                if _cutlass.const_expr(log2_sort_n > 0):
                    half_n = sort_n // 2
                    pair_iters = (half_n + 255) // 256
                    for k_bit in _cutlass.range_constexpr(0, log2_sort_n):
                        k_size = 2 << k_bit
                        for j_rev in _cutlass.range_constexpr(0, k_bit + 1):
                            j_bit = k_bit - j_rev
                            j_dist = 1 << j_bit
                            low_mask = j_dist - 1
                            for p_it in _cutlass.range_constexpr(0, pair_iters):
                                p = _cutlass.Int32(p_it * 256) + tidx
                                if p < _cutlass.Int32(half_n):
                                    i_lo = ((p >> _cutlass.Int32(j_bit)) << _cutlass.Int32(j_bit + 1)) | (
                                        p & _cutlass.Int32(low_mask)
                                    )
                                    i_hi = i_lo | _cutlass.Int32(j_dist)
                                    ka = s_key[i_lo]
                                    kb = s_key[i_hi]
                                    va = s_val[i_lo]
                                    vb = s_val[i_hi]
                                    do_swap = _cutlass.Int32(0)
                                    if _cutlass.const_expr(k_size == sort_n):
                                        if kb > ka:
                                            do_swap = _cutlass.Int32(1)
                                        if (kb == ka) & (vb < va):
                                            do_swap = _cutlass.Int32(1)
                                    else:
                                        if (i_lo & _cutlass.Int32(k_size)) == _cutlass.Int32(0):
                                            if kb > ka:
                                                do_swap = _cutlass.Int32(1)
                                            if (kb == ka) & (vb < va):
                                                do_swap = _cutlass.Int32(1)
                                        else:
                                            if ka > kb:
                                                do_swap = _cutlass.Int32(1)
                                            if (ka == kb) & (va < vb):
                                                do_swap = _cutlass.Int32(1)
                                    if do_swap != _cutlass.Int32(0):
                                        s_key[i_lo] = kb
                                        s_key[i_hi] = ka
                                        s_val[i_lo] = vb
                                        s_val[i_hi] = va
                            _cute.arch.sync_threads()

                for k_st in _cutlass.range_constexpr(4):
                    r_loc = _cutlass.Int32(k_st * 256) + tidx
                    if r_loc < chunk_e:
                        mSortedExperts[base_e + r_loc] = s_val[r_loc]

                row_cursor = row_cursor + chunk_rows
                _cute.arch.sync_threads()

            if tidx == _cutlass.Int32(0):
                mMeta[0] = num_e_i32
                mMeta[1] = row_cursor
                mMeta[2] = _cutlass.Int32(0)
                mMeta[3] = num_e_i32 * exp_work

        @_cute.kernel
        def persistent_kernel(
            self,
            tiled_mma_zero: _cute.TiledMma,
            tiled_mma_acc: _cute.TiledMma,
            tma_atom_a: _cute.CopyAtom,
            tma_tensor_a: _cute.Tensor,
            tma_atom_b: _cute.CopyAtom,
            tma_tensor_b: _cute.Tensor,
            tma_c_st: _cute.CopyAtom,
            gC_tma: _cute.Tensor,
            mW: _cute.Tensor,
            mGroupStarts: _cute.Tensor,
            mGroupSizesEff: _cute.Tensor,
            mSortedExperts: _cute.Tensor,
            mTileMN: _cute.Tensor,
            mMeta: _cute.Tensor,
            sA_layout_staged: _cute.ComposedLayout,
            sB_layout_staged: _cute.ComposedLayout,
            sC_layout_staged: _cute.ComposedLayout,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()
            warp_idx = _cute.arch.make_warp_uniform(_cute.arch.warp_idx())
            lane_id = tidx & _cutlass.Int32(31)

            cta_layout_vmnk = _cute.make_layout((self.cluster_m, 1, self.cluster_n, 1))
            if _cutlass.const_expr(self.is_two_cta):
                cta_rank = _cute.arch.make_warp_uniform(_cute.arch.block_idx_in_cluster())
                if _cutlass.const_expr(self.cluster_n > 1):
                    cta_coord_vmnk = cta_layout_vmnk.get_flat_coord(cta_rank)
                    v_rank = cta_coord_vmnk[0]
                    n_rank = cta_coord_vmnk[2]
                    is_leader_cta = v_rank == _cutlass.Int32(0)
                    is_cluster_leader = cta_rank == _cutlass.Int32(0)
                    pair_leader_u32 = _cutlass.Uint32((cta_rank >> _cutlass.Int32(1)) << _cutlass.Int32(1))
                    pair_peer_u32 = _cutlass.Uint32(cta_rank | _cutlass.Int32(1))
                    cluster_id = bidx // _cutlass.Int32(2)
                else:
                    v_rank = cta_rank
                    n_rank = _cutlass.Int32(0)
                    is_leader_cta = cta_rank == _cutlass.Int32(0)
                    is_cluster_leader = is_leader_cta
                    pair_leader_u32 = _cutlass.Uint32(0)
                    pair_peer_u32 = _cutlass.Uint32(1)
                    cluster_id = bidx // _cutlass.Int32(2)
            else:
                cta_rank = _cutlass.Int32(0)
                v_rank = _cutlass.Int32(0)
                n_rank = _cutlass.Int32(0)
                is_leader_cta = True
                is_cluster_leader = True
                pair_leader_u32 = _cutlass.Uint32(0)
                pair_peer_u32 = _cutlass.Uint32(0)
                cluster_id = bidx

            dm_cols = mW.shape[1]
            dn_cols = mW.shape[2]
            num_n_tiles_tot = (dn_cols + _cutlass.Int32(self.bn_tile - 1)) // _cutlass.Int32(self.bn_tile)
            exp_work_c = mTileMN.shape[0]
            exp_work_is_static_pow2 = isinstance(exp_work_c, int) and (exp_work_c & (exp_work_c - 1)) == 0
            exp_work_shift = exp_work_c.bit_length() - 1 if exp_work_is_static_pow2 else 0
            exp_work_i32 = _cutlass.Int32(exp_work_c)
            total_work = mMeta[3]
            num_clusters_i32 = _cutlass.Int32(self.num_clusters)
            num_local_tiles = _cutlass.Int32(0)
            if cluster_id < total_work:
                num_local_tiles = (total_work - cluster_id + num_clusters_i32 - _cutlass.Int32(1)) // num_clusters_i32

            smem = _cu_utils.SmemAllocator()
            sA = _alloc_smem_tensor(smem, _cutlass.BFloat16, sA_layout_staged, byte_alignment=1024)
            sB = _alloc_smem_tensor(smem, _cutlass.BFloat16, sB_layout_staged, byte_alignment=1024)
            sC = _alloc_smem_tensor(smem, _cutlass.BFloat16, sC_layout_staged, byte_alignment=1024)
            storage = smem.allocate(self.shared_storage)

            pipe_ab_kwargs = {
                "barrier_storage": storage.ab_mbar.data_ptr(),
                "num_stages": self.num_ab_stages,
                "producer_group": _cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                "consumer_group": _cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, self.cluster_n),
                "tx_count": self.ab_tx_bytes,
                "cta_layout_vmnk": cta_layout_vmnk,
            }
            if _cutlass.const_expr(self.cluster_n > 1 and _PIPE_TMA_UMMA_HAS_MCAST_SIG):
                pipe_ab_kwargs["enable_multicast_signaling"] = True
            pipe_ab = _cu_pipe.PipelineTmaUmma.create(**pipe_ab_kwargs)
            pipe_acc = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.acc_mbar.data_ptr(),
                num_stages=self.num_acc_stages,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, self.epi_threads_cluster),
                cta_layout_vmnk=cta_layout_vmnk,
            )

            tmem_bar = _cu_pipe.NamedBarrier(barrier_id=1, num_threads=256)
            epi_bar = _cu_pipe.NamedBarrier(barrier_id=2, num_threads=128)
            w4_bar = _cu_pipe.NamedBarrier(barrier_id=3, num_threads=32)
            w7_bar = _cu_pipe.NamedBarrier(barrier_id=5, num_threads=32)

            tail_issued_u32 = _cutlass.Uint32(storage.tail_issued_mbar.data_ptr().toint())
            tail_ready_u32 = _cutlass.Uint32(storage.tail_ready_mbar.data_ptr().toint())
            tail_sync_u32 = _cutlass.Uint32(storage.tail_sync_mbar.data_ptr().toint())
            tail_wake_u32 = tail_sync_u32
            tail_done_u32 = tail_sync_u32 + _cutlass.Uint32(8)

            if _cutlass.const_expr(self.dynamic_sched):
                w5_bar = _cu_pipe.NamedBarrier(barrier_id=4, num_threads=32)
                sched_full_u32 = _cutlass.Uint32(storage.sched_full_mbar.data_ptr().toint())
                sched_empty_u32 = _cutlass.Uint32(storage.sched_empty_mbar.data_ptr().toint())
                swork_base_u32 = _cutlass.Uint32(storage.s_work.data_ptr().toint())

            if tidx == _cutlass.Int32(0):
                for s_i in _cutlass.range_constexpr(16):
                    _mbar_init_cnt(tail_issued_u32 + _cutlass.Uint32(s_i * 8), _cutlass.Uint32(1))
                    _mbar_init_cnt(tail_ready_u32 + _cutlass.Uint32(s_i * 8), _cutlass.Uint32(1))
                if _cutlass.const_expr(self.is_two_cta):
                    _mbar_init_cnt(tail_wake_u32, _cutlass.Uint32(1))
                    _mbar_init_cnt(tail_done_u32, _cutlass.Uint32(1))
                if _cutlass.const_expr(self.dynamic_sched):
                    empty_cnt_u32 = _cutlass.Uint32(self.empty_cnt_host)
                    for s_i in _cutlass.range_constexpr(self.sched_stages):
                        _mbar_init_cnt(sched_full_u32 + _cutlass.Uint32(s_i * 8), _cutlass.Uint32(1))
                        if is_cluster_leader:
                            _mbar_init_cnt(sched_empty_u32 + _cutlass.Uint32(s_i * 8), empty_cnt_u32)
                if _cutlass.const_expr(self.is_two_cta):
                    _fence_mbar_init_cluster()

            if _cutlass.const_expr(self.is_two_cta):
                tmem = _cu_utils.TmemAllocator(
                    storage.tmem_holding_buf.ptr,
                    barrier_for_retrieve=tmem_bar,
                    allocator_warp_id=5,
                    is_two_cta=True,
                    two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
                )
                _cute.arch.cluster_arrive_relaxed()
                _cute.arch.cluster_wait()
            else:
                tmem = _cu_utils.TmemAllocator(
                    storage.tmem_holding_buf.ptr,
                    barrier_for_retrieve=tmem_bar,
                    allocator_warp_id=5,
                    is_two_cta=False,
                )
                _cute.arch.sync_threads()

            tmem.allocate(self.tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_base = tmem.retrieve_ptr(_cutlass.Float32)

            tiled_mma_zero.set(_tcgen05.Field.ACCUMULATE, False)
            tiled_mma_acc.set(_tcgen05.Field.ACCUMULATE, True)
            acc_shape_staged = _cute.append(
                tiled_mma_zero.partition_shape_C((self.bm_tile, self.bn_tile)), self.num_acc_stages
            )
            tCt_acc_staged = _cute.make_tensor(tmem_base, tiled_mma_zero.make_fragment_C(acc_shape_staged).layout)

            if warp_idx >= 4:
                if _cutlass.const_expr(self.use_reg_reconfig and _REG_DEC is not None):
                    _REG_DEC(self.reg_wg1)

                if warp_idx == 4:
                    ab_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_ab_stages)
                    thr_mma = tiled_mma_zero.get_slice(v_rank)
                    sA_grp = _cute.group_modes(sA, 0, 3)
                    sB_grp = _cute.group_modes(sB, 0, 3)
                    if _cutlass.const_expr(self.cluster_n > 1):
                        a_mcast_mask = _cpasync.create_tma_multicast_mask(cta_layout_vmnk, cta_coord_vmnk, mcast_mode=2)
                    w4_tail_seq = _cutlass.Int32(0)

                    if _cutlass.const_expr(self.dynamic_sched):
                        step_d = _cutlass.Int32(0)
                        active_d = _cutlass.Int32(1)
                        while active_d != _cutlass.Int32(0):
                            slot_d = step_d & _cutlass.Int32(7)
                            phase_d = (step_d >> _cutlass.Int32(3)) & _cutlass.Int32(1)
                            _mbar_wait_drhs_w4(sched_full_u32 + _cutlass.Uint32(slot_d * 8), _cutlass.Uint32(phase_d))
                            work_idx = _ld_shared_s32(swork_base_u32 + _cutlass.Uint32(slot_d * 4))
                            w4_bar.arrive_and_wait()
                            if lane_id == _cutlass.Int32(0):
                                if _cutlass.const_expr(self.is_two_cta):
                                    _mbar_arrive_cta0(sched_empty_u32 + _cutlass.Uint32(slot_d * 8))
                                else:
                                    _mbar_arrive_1cta(sched_empty_u32 + _cutlass.Uint32(slot_d * 8))
                            step_d = step_d + _cutlass.Int32(1)

                            if work_idx >= total_work:
                                active_d = _cutlass.Int32(0)
                            else:
                                if _cutlass.const_expr(exp_work_is_static_pow2):
                                    rank_d = work_idx >> _cutlass.Int32(exp_work_shift)
                                    w_loc_d = work_idx & _cutlass.Int32(exp_work_c - 1)
                                else:
                                    rank_d = work_idx // exp_work_i32
                                    w_loc_d = work_idx - rank_d * exp_work_i32
                                expert_e = mSortedExperts[rank_d]
                                g_size = mGroupSizesEff[expert_e]
                                if g_size > _cutlass.Int32(0):
                                    g_start = mGroupStarts[expert_e]
                                    mn_pack = mTileMN[w_loc_d]
                                    m_tile = mn_pack >> _cutlass.Int32(12)
                                    n_work = mn_pack & _cutlass.Int32(4095)
                                    if _cutlass.const_expr(self.cluster_n > 1):
                                        n_tile = n_work * _cutlass.Int32(self.cluster_n) + n_rank
                                        if n_tile >= num_n_tiles_tot:
                                            n_tile = num_n_tiles_tot - _cutlass.Int32(1)
                                    else:
                                        n_tile = n_work
                                    num_total = (g_size + _cutlass.Int32(63)) >> _cutlass.Int32(6)
                                    rem = g_size & _cutlass.Int32(63)

                                    gA_shifted = _cute.domain_offset((0, g_start), tma_tensor_a)
                                    gA_mk = _cute.local_tile(gA_shifted, (self.bm_tile, self.bk_red), (m_tile, None))
                                    tCgA = thr_mma.partition_A(gA_mk)
                                    if _cutlass.const_expr(self.cluster_n > 1):
                                        tAsA, tAgA = _cpasync.tma_partition(
                                            tma_atom_a,
                                            n_rank,
                                            _cute.make_layout(self.cluster_n),
                                            sA_grp,
                                            _cute.group_modes(tCgA, 0, 3),
                                        )
                                    else:
                                        tAsA, tAgA = _cpasync.tma_partition(
                                            tma_atom_a,
                                            0,
                                            _cute.make_layout(1),
                                            sA_grp,
                                            _cute.group_modes(tCgA, 0, 3),
                                        )
                                    gB_shifted = _cute.domain_offset((0, g_start), tma_tensor_b)
                                    gB_nk = _cute.local_tile(gB_shifted, (self.bn_tile, self.bk_red), (n_tile, None))
                                    tCgB = thr_mma.partition_B(gB_nk)
                                    tBsB, tBgB = _cpasync.tma_partition(
                                        tma_atom_b, 0, _cute.make_layout(1), sB_grp, _cute.group_modes(tCgB, 0, 3)
                                    )

                                    for k_tile in _cutlass.range(0, num_total):
                                        pipe_ab.producer_acquire(ab_prod)
                                        tma_bar = pipe_ab.producer_get_barrier(ab_prod)
                                        ab_idx = ab_prod.index
                                        if _cutlass.const_expr(self.cluster_n > 1):
                                            _cute.copy(
                                                tma_atom_a,
                                                tAgA[None, k_tile],
                                                tAsA[None, ab_idx],
                                                tma_bar_ptr=tma_bar,
                                                mcast_mask=a_mcast_mask,
                                            )
                                        else:
                                            _cute.copy(
                                                tma_atom_a,
                                                tAgA[None, k_tile],
                                                tAsA[None, ab_idx],
                                                tma_bar_ptr=tma_bar,
                                            )
                                        _cute.copy(
                                            tma_atom_b, tBgB[None, k_tile], tBsB[None, ab_idx], tma_bar_ptr=tma_bar
                                        )
                                        ab_prod.advance()

                                    if rem > _cutlass.Int32(0):
                                        if is_leader_cta:
                                            w4_bar.arrive_and_wait()
                                            t_slot = w4_tail_seq & _cutlass.Int32(15)
                                            if lane_id == _cutlass.Int32(0):
                                                _mbar_arrive_local_release_cta(
                                                    tail_issued_u32 + _cutlass.Uint32(t_slot * 8)
                                                )
                                            w4_tail_seq = w4_tail_seq + _cutlass.Int32(1)
                    else:
                        for step in _cutlass.range(0, num_local_tiles):
                            work_idx = cluster_id + step * num_clusters_i32
                            if _cutlass.const_expr(exp_work_is_static_pow2):
                                rank_s = work_idx >> _cutlass.Int32(exp_work_shift)
                                w_loc_s = work_idx & _cutlass.Int32(exp_work_c - 1)
                            else:
                                rank_s = work_idx // exp_work_i32
                                w_loc_s = work_idx - rank_s * exp_work_i32
                            expert_e = mSortedExperts[rank_s]
                            g_size = mGroupSizesEff[expert_e]
                            if g_size > _cutlass.Int32(0):
                                g_start = mGroupStarts[expert_e]
                                mn_pack = mTileMN[w_loc_s]
                                m_tile = mn_pack >> _cutlass.Int32(12)
                                n_work = mn_pack & _cutlass.Int32(4095)
                                if _cutlass.const_expr(self.cluster_n > 1):
                                    n_tile = n_work * _cutlass.Int32(self.cluster_n) + n_rank
                                    if n_tile >= num_n_tiles_tot:
                                        n_tile = num_n_tiles_tot - _cutlass.Int32(1)
                                else:
                                    n_tile = n_work
                                num_total = (g_size + _cutlass.Int32(63)) >> _cutlass.Int32(6)
                                rem = g_size & _cutlass.Int32(63)

                                gA_shifted = _cute.domain_offset((0, g_start), tma_tensor_a)
                                gA_mk = _cute.local_tile(gA_shifted, (self.bm_tile, self.bk_red), (m_tile, None))
                                tCgA = thr_mma.partition_A(gA_mk)
                                if _cutlass.const_expr(self.cluster_n > 1):
                                    tAsA, tAgA = _cpasync.tma_partition(
                                        tma_atom_a,
                                        n_rank,
                                        _cute.make_layout(self.cluster_n),
                                        sA_grp,
                                        _cute.group_modes(tCgA, 0, 3),
                                    )
                                else:
                                    tAsA, tAgA = _cpasync.tma_partition(
                                        tma_atom_a, 0, _cute.make_layout(1), sA_grp, _cute.group_modes(tCgA, 0, 3)
                                    )
                                gB_shifted = _cute.domain_offset((0, g_start), tma_tensor_b)
                                gB_nk = _cute.local_tile(gB_shifted, (self.bn_tile, self.bk_red), (n_tile, None))
                                tCgB = thr_mma.partition_B(gB_nk)
                                tBsB, tBgB = _cpasync.tma_partition(
                                    tma_atom_b, 0, _cute.make_layout(1), sB_grp, _cute.group_modes(tCgB, 0, 3)
                                )

                                for k_tile in _cutlass.range(0, num_total):
                                    pipe_ab.producer_acquire(ab_prod)
                                    tma_bar = pipe_ab.producer_get_barrier(ab_prod)
                                    ab_idx = ab_prod.index
                                    if _cutlass.const_expr(self.cluster_n > 1):
                                        _cute.copy(
                                            tma_atom_a,
                                            tAgA[None, k_tile],
                                            tAsA[None, ab_idx],
                                            tma_bar_ptr=tma_bar,
                                            mcast_mask=a_mcast_mask,
                                        )
                                    else:
                                        _cute.copy(
                                            tma_atom_a, tAgA[None, k_tile], tAsA[None, ab_idx], tma_bar_ptr=tma_bar
                                        )
                                    _cute.copy(tma_atom_b, tBgB[None, k_tile], tBsB[None, ab_idx], tma_bar_ptr=tma_bar)
                                    ab_prod.advance()

                                if rem > _cutlass.Int32(0):
                                    if is_leader_cta:
                                        w4_bar.arrive_and_wait()
                                        t_slot = w4_tail_seq & _cutlass.Int32(15)
                                        if lane_id == _cutlass.Int32(0):
                                            _mbar_arrive_local_release_cta(tail_issued_u32 + _cutlass.Uint32(t_slot * 8))
                                        w4_tail_seq = w4_tail_seq + _cutlass.Int32(1)

                elif warp_idx == 5:
                    if is_leader_cta:
                        ab_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_ab_stages)
                        acc_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_acc_stages)
                        tCrA = tiled_mma_zero.make_fragment_A(sA)
                        tCrB = tiled_mma_zero.make_fragment_B(sB)
                        num_k_blocks = _cute.size(tCrA, mode=[2])
                        w5_tail_seq = _cutlass.Int32(0)

                        if _cutlass.const_expr(self.dynamic_sched):
                            step_m = _cutlass.Int32(0)
                            active_m = _cutlass.Int32(1)
                            while active_m != _cutlass.Int32(0):
                                slot_m = step_m & _cutlass.Int32(7)
                                phase_m = (step_m >> _cutlass.Int32(3)) & _cutlass.Int32(1)
                                _mbar_wait_drhs_w5(
                                    sched_full_u32 + _cutlass.Uint32(slot_m * 8), _cutlass.Uint32(phase_m)
                                )
                                work_idx_m = _ld_shared_s32(swork_base_u32 + _cutlass.Uint32(slot_m * 4))
                                w5_bar.arrive_and_wait()
                                if lane_id == _cutlass.Int32(0):
                                    if _cutlass.const_expr(self.is_two_cta):
                                        _mbar_arrive_cta0(sched_empty_u32 + _cutlass.Uint32(slot_m * 8))
                                    else:
                                        _mbar_arrive_1cta(sched_empty_u32 + _cutlass.Uint32(slot_m * 8))
                                step_m = step_m + _cutlass.Int32(1)

                                if work_idx_m >= total_work:
                                    active_m = _cutlass.Int32(0)
                                else:
                                    if _cutlass.const_expr(exp_work_is_static_pow2):
                                        rank_m = work_idx_m >> _cutlass.Int32(exp_work_shift)
                                    else:
                                        rank_m = work_idx_m // exp_work_i32
                                    expert_e = mSortedExperts[rank_m]
                                    g_size = mGroupSizesEff[expert_e]
                                    if g_size > _cutlass.Int32(0):
                                        num_full = g_size >> _cutlass.Int32(6)
                                        rem = g_size & _cutlass.Int32(63)
                                        pipe_acc.producer_acquire(acc_prod)
                                        tCt_acc = tCt_acc_staged[None, None, None, acc_prod.index]

                                        if num_full > _cutlass.Int32(0):
                                            pipe_ab.consumer_wait(ab_cons)
                                            ab_idx_0 = ab_cons.index
                                            tCrA_s0 = tCrA[None, None, None, ab_idx_0]
                                            tCrB_s0 = tCrB[None, None, None, ab_idx_0]
                                            _cute.gemm(
                                                tiled_mma_zero,
                                                tCt_acc,
                                                tCrA_s0[None, None, 0],
                                                tCrB_s0[None, None, 0],
                                                tCt_acc,
                                            )
                                            for k_i in _cutlass.range_constexpr(1, num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_acc,
                                                    tCt_acc,
                                                    tCrA_s0[None, None, k_i],
                                                    tCrB_s0[None, None, k_i],
                                                    tCt_acc,
                                                )
                                            pipe_ab.consumer_release(ab_cons)
                                            ab_cons.advance()
                                            for _k_tile in _cutlass.range(1, num_full):
                                                pipe_ab.consumer_wait(ab_cons)
                                                ab_idx_l = ab_cons.index
                                                tCrA_sl = tCrA[None, None, None, ab_idx_l]
                                                tCrB_sl = tCrB[None, None, None, ab_idx_l]
                                                for k_i in _cutlass.range_constexpr(num_k_blocks):
                                                    _cute.gemm(
                                                        tiled_mma_acc,
                                                        tCt_acc,
                                                        tCrA_sl[None, None, k_i],
                                                        tCrB_sl[None, None, k_i],
                                                        tCt_acc,
                                                    )
                                                pipe_ab.consumer_release(ab_cons)
                                                ab_cons.advance()

                                        if rem > _cutlass.Int32(0):
                                            t_slot = w5_tail_seq & _cutlass.Int32(15)
                                            t_phase = (w5_tail_seq >> _cutlass.Int32(4)) & _cutlass.Int32(1)
                                            _mbar_wait_drhs_w5tail_d(
                                                tail_ready_u32 + _cutlass.Uint32(t_slot * 8),
                                                _cutlass.Uint32(t_phase),
                                            )
                                            w5_tail_seq = w5_tail_seq + _cutlass.Int32(1)
                                            ab_idx_t = ab_cons.index
                                            tCrA_st = tCrA[None, None, None, ab_idx_t]
                                            tCrB_st = tCrB[None, None, None, ab_idx_t]
                                            if num_full == _cutlass.Int32(0):
                                                _cute.gemm(
                                                    tiled_mma_zero,
                                                    tCt_acc,
                                                    tCrA_st[None, None, 0],
                                                    tCrB_st[None, None, 0],
                                                    tCt_acc,
                                                )
                                                for k_i in _cutlass.range_constexpr(1, num_k_blocks):
                                                    _cute.gemm(
                                                        tiled_mma_acc,
                                                        tCt_acc,
                                                        tCrA_st[None, None, k_i],
                                                        tCrB_st[None, None, k_i],
                                                        tCt_acc,
                                                    )
                                            else:
                                                for k_i in _cutlass.range_constexpr(num_k_blocks):
                                                    _cute.gemm(
                                                        tiled_mma_acc,
                                                        tCt_acc,
                                                        tCrA_st[None, None, k_i],
                                                        tCrB_st[None, None, k_i],
                                                        tCt_acc,
                                                    )
                                            pipe_ab.consumer_release(ab_cons)
                                            ab_cons.advance()

                                        pipe_acc.producer_commit(acc_prod)
                                        acc_prod.advance()
                        else:
                            for step in _cutlass.range(0, num_local_tiles):
                                work_idx_m = cluster_id + step * num_clusters_i32
                                if _cutlass.const_expr(exp_work_is_static_pow2):
                                    rank_ms = work_idx_m >> _cutlass.Int32(exp_work_shift)
                                else:
                                    rank_ms = work_idx_m // exp_work_i32
                                expert_e = mSortedExperts[rank_ms]
                                g_size = mGroupSizesEff[expert_e]
                                if g_size > _cutlass.Int32(0):
                                    num_full = g_size >> _cutlass.Int32(6)
                                    rem = g_size & _cutlass.Int32(63)
                                    pipe_acc.producer_acquire(acc_prod)
                                    tCt_acc = tCt_acc_staged[None, None, None, acc_prod.index]

                                    if num_full > _cutlass.Int32(0):
                                        pipe_ab.consumer_wait(ab_cons)
                                        ab_idx_0 = ab_cons.index
                                        tCrA_s0 = tCrA[None, None, None, ab_idx_0]
                                        tCrB_s0 = tCrB[None, None, None, ab_idx_0]
                                        _cute.gemm(
                                            tiled_mma_zero,
                                            tCt_acc,
                                            tCrA_s0[None, None, 0],
                                            tCrB_s0[None, None, 0],
                                            tCt_acc,
                                        )
                                        for k_i in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_acc,
                                                tCt_acc,
                                                tCrA_s0[None, None, k_i],
                                                tCrB_s0[None, None, k_i],
                                                tCt_acc,
                                            )
                                        pipe_ab.consumer_release(ab_cons)
                                        ab_cons.advance()
                                        for _k_tile in _cutlass.range(1, num_full):
                                            pipe_ab.consumer_wait(ab_cons)
                                            ab_idx_l = ab_cons.index
                                            tCrA_sl = tCrA[None, None, None, ab_idx_l]
                                            tCrB_sl = tCrB[None, None, None, ab_idx_l]
                                            for k_i in _cutlass.range_constexpr(num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_acc,
                                                    tCt_acc,
                                                    tCrA_sl[None, None, k_i],
                                                    tCrB_sl[None, None, k_i],
                                                    tCt_acc,
                                                )
                                            pipe_ab.consumer_release(ab_cons)
                                            ab_cons.advance()

                                    if rem > _cutlass.Int32(0):
                                        t_slot = w5_tail_seq & _cutlass.Int32(15)
                                        t_phase = (w5_tail_seq >> _cutlass.Int32(4)) & _cutlass.Int32(1)
                                        _mbar_wait_drhs_w5tail_s(
                                            tail_ready_u32 + _cutlass.Uint32(t_slot * 8), _cutlass.Uint32(t_phase)
                                        )
                                        w5_tail_seq = w5_tail_seq + _cutlass.Int32(1)
                                        ab_idx_t = ab_cons.index
                                        tCrA_st = tCrA[None, None, None, ab_idx_t]
                                        tCrB_st = tCrB[None, None, None, ab_idx_t]
                                        if num_full == _cutlass.Int32(0):
                                            _cute.gemm(
                                                tiled_mma_zero,
                                                tCt_acc,
                                                tCrA_st[None, None, 0],
                                                tCrB_st[None, None, 0],
                                                tCt_acc,
                                            )
                                            for k_i in _cutlass.range_constexpr(1, num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_acc,
                                                    tCt_acc,
                                                    tCrA_st[None, None, k_i],
                                                    tCrB_st[None, None, k_i],
                                                    tCt_acc,
                                                )
                                        else:
                                            for k_i in _cutlass.range_constexpr(num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_acc,
                                                    tCt_acc,
                                                    tCrA_st[None, None, k_i],
                                                    tCrB_st[None, None, k_i],
                                                    tCt_acc,
                                                )
                                        pipe_ab.consumer_release(ab_cons)
                                        ab_cons.advance()

                                    pipe_acc.producer_commit(acc_prod)
                                    acc_prod.advance()

                elif warp_idx == 6:
                    if _cutlass.const_expr(self.dynamic_sched):
                        if is_cluster_leader & (lane_id == _cutlass.Int32(0)):
                            work_ctr_addr = _cutlass.Int64(mMeta.iterator.toint()) + _cutlass.Int64(8)
                            s_step = _cutlass.Int32(0)
                            s_active = _cutlass.Int32(1)
                            while s_active != _cutlass.Int32(0):
                                s_slot = s_step & _cutlass.Int32(7)
                                if s_step >= _cutlass.Int32(8):
                                    e_phase = ((s_step - _cutlass.Int32(8)) >> _cutlass.Int32(3)) & _cutlass.Int32(1)
                                    _mbar_wait_drhs_se(
                                        sched_empty_u32 + _cutlass.Uint32(s_slot * 8), _cutlass.Uint32(e_phase)
                                    )
                                w_next = _atomic_add_u32(work_ctr_addr)
                                if _cutlass.const_expr(self.cluster_n == 2):
                                    _sched_bcast_4cta(
                                        swork_base_u32 + _cutlass.Uint32(s_slot * 4),
                                        sched_full_u32 + _cutlass.Uint32(s_slot * 8),
                                        w_next,
                                    )
                                elif _cutlass.const_expr(self.is_two_cta):
                                    _sched_bcast_2cta(
                                        swork_base_u32 + _cutlass.Uint32(s_slot * 4),
                                        sched_full_u32 + _cutlass.Uint32(s_slot * 8),
                                        w_next,
                                    )
                                else:
                                    _sched_bcast_1cta(
                                        swork_base_u32 + _cutlass.Uint32(s_slot * 4),
                                        sched_full_u32 + _cutlass.Uint32(s_slot * 8),
                                        w_next,
                                    )
                                s_step = s_step + _cutlass.Int32(1)
                                if w_next >= total_work:
                                    s_active = _cutlass.Int32(0)

                elif warp_idx == 7:
                    ab_mod = _cutlass.Int32(0)
                    sA_base_u32 = _cutlass.Uint32(sA.iterator.toint())
                    sB_base_u32 = _cutlass.Uint32(sB.iterator.toint())
                    w7_tail_seq = _cutlass.Int32(0)
                    tail_phase = _cutlass.Uint32(0)
                    ab_stages_pow2 = (self.num_ab_stages & (self.num_ab_stages - 1)) == 0
                    two_s_const = self.num_ab_stages * 2

                    if _cutlass.const_expr(self.dynamic_sched):
                        step_7 = _cutlass.Int32(0)
                        active_7 = _cutlass.Int32(1)
                        while active_7 != _cutlass.Int32(0):
                            slot_7 = step_7 & _cutlass.Int32(7)
                            phase_7 = (step_7 >> _cutlass.Int32(3)) & _cutlass.Int32(1)
                            _mbar_wait_drhs_w7(sched_full_u32 + _cutlass.Uint32(slot_7 * 8), _cutlass.Uint32(phase_7))
                            work_idx_7 = _ld_shared_s32(swork_base_u32 + _cutlass.Uint32(slot_7 * 4))
                            w7_bar.arrive_and_wait()
                            if lane_id == _cutlass.Int32(0):
                                if _cutlass.const_expr(self.is_two_cta):
                                    _mbar_arrive_cta0(sched_empty_u32 + _cutlass.Uint32(slot_7 * 8))
                                else:
                                    _mbar_arrive_1cta(sched_empty_u32 + _cutlass.Uint32(slot_7 * 8))
                            step_7 = step_7 + _cutlass.Int32(1)

                            if work_idx_7 >= total_work:
                                active_7 = _cutlass.Int32(0)
                            else:
                                if _cutlass.const_expr(exp_work_is_static_pow2):
                                    rank_7 = work_idx_7 >> _cutlass.Int32(exp_work_shift)
                                else:
                                    rank_7 = work_idx_7 // exp_work_i32
                                expert_e = mSortedExperts[rank_7]
                                g_size = mGroupSizesEff[expert_e]
                                if g_size > _cutlass.Int32(0):
                                    num_full = g_size >> _cutlass.Int32(6)
                                    rem = g_size & _cutlass.Int32(63)
                                    ab_tot = ab_mod + num_full
                                    if _cutlass.const_expr(ab_stages_pow2):
                                        ab_mod = ab_tot & _cutlass.Int32(two_s_const - 1)
                                    else:
                                        two_s_i32 = _cutlass.Int32(two_s_const)
                                        ab_mod = ab_tot - (ab_tot // two_s_i32) * two_s_i32

                                    if rem > _cutlass.Int32(0):
                                        ab_idx = ab_mod
                                        ab_phase = _cutlass.Int32(0)
                                        if ab_idx >= _cutlass.Int32(self.num_ab_stages):
                                            ab_idx = ab_idx - _cutlass.Int32(self.num_ab_stages)
                                            ab_phase = _cutlass.Int32(1)
                                        t_slot = w7_tail_seq & _cutlass.Int32(15)
                                        t_phase = (w7_tail_seq >> _cutlass.Int32(4)) & _cutlass.Int32(1)

                                        if is_leader_cta:
                                            _mbar_wait_drhs_tiss_d(
                                                tail_issued_u32 + _cutlass.Uint32(t_slot * 8),
                                                _cutlass.Uint32(t_phase),
                                            )
                                            ab_tail_state = _cu_pipe.PipelineState(
                                                self.num_ab_stages, _cutlass.Int32(0), ab_idx, ab_phase
                                            )
                                            pipe_ab.consumer_wait(ab_tail_state)
                                            if _cutlass.const_expr(self.is_two_cta):
                                                if lane_id == _cutlass.Int32(0):
                                                    if _cutlass.const_expr(self.cluster_n > 1):
                                                        _mbar_arrive_rank_release(tail_wake_u32, pair_peer_u32)
                                                    else:
                                                        _mbar_arrive_peer1_release(tail_wake_u32)
                                        else:
                                            if _cutlass.const_expr(self.is_two_cta):
                                                _mbar_wait_drhs_twake_d(tail_wake_u32, tail_phase)

                                        ab_idx_u32 = _cutlass.Uint32(ab_idx)
                                        rem_u32 = _cutlass.Uint32(rem)
                                        n_tail_rows = _cutlass.Int32(64) - rem
                                        n_chunks_128 = n_tail_rows << _cutlass.Int32(3)
                                        n_iters_128 = (n_chunks_128 + _cutlass.Int32(31)) >> _cutlass.Int32(5)
                                        sA_tail0 = (
                                            sA_base_u32
                                            + ab_idx_u32 * _cutlass.Uint32(16384)
                                            + (rem_u32 << _cutlass.Uint32(7))
                                        )

                                        if _cutlass.const_expr(self.bn_cta == 128):
                                            sB_tail0 = (
                                                sB_base_u32
                                                + ab_idx_u32 * _cutlass.Uint32(16384)
                                                + (rem_u32 << _cutlass.Uint32(7))
                                            )
                                            for it in _cutlass.range(0, n_iters_128):
                                                c = (it << _cutlass.Int32(5)) + lane_id
                                                if c < n_chunks_128:
                                                    bo = _cutlass.Uint32(c << _cutlass.Int32(4))
                                                    _sts128_zero(sA_tail0 + bo)
                                                    _sts128_zero(sA_tail0 + _cutlass.Uint32(8192) + bo)
                                                    _sts128_zero(sB_tail0 + bo)
                                                    _sts128_zero(sB_tail0 + _cutlass.Uint32(8192) + bo)
                                        elif _cutlass.const_expr(self.bn_cta == 64):
                                            sB_tail0 = (
                                                sB_base_u32
                                                + ab_idx_u32 * _cutlass.Uint32(8192)
                                                + (rem_u32 << _cutlass.Uint32(7))
                                            )
                                            for it in _cutlass.range(0, n_iters_128):
                                                c = (it << _cutlass.Int32(5)) + lane_id
                                                if c < n_chunks_128:
                                                    bo = _cutlass.Uint32(c << _cutlass.Int32(4))
                                                    _sts128_zero(sA_tail0 + bo)
                                                    _sts128_zero(sA_tail0 + _cutlass.Uint32(8192) + bo)
                                                    _sts128_zero(sB_tail0 + bo)
                                        elif _cutlass.const_expr(self.bn_cta == 256):
                                            sB_tail0 = (
                                                sB_base_u32
                                                + ab_idx_u32 * _cutlass.Uint32(32768)
                                                + (rem_u32 << _cutlass.Uint32(7))
                                            )
                                            for it in _cutlass.range(0, n_iters_128):
                                                c = (it << _cutlass.Int32(5)) + lane_id
                                                if c < n_chunks_128:
                                                    bo = _cutlass.Uint32(c << _cutlass.Int32(4))
                                                    _sts128_zero(sA_tail0 + bo)
                                                    _sts128_zero(sA_tail0 + _cutlass.Uint32(8192) + bo)
                                                    _sts128_zero(sB_tail0 + bo)
                                                    _sts128_zero(sB_tail0 + _cutlass.Uint32(8192) + bo)
                                                    _sts128_zero(sB_tail0 + _cutlass.Uint32(16384) + bo)
                                                    _sts128_zero(sB_tail0 + _cutlass.Uint32(24576) + bo)
                                        else:
                                            for it in _cutlass.range(0, n_iters_128):
                                                c = (it << _cutlass.Int32(5)) + lane_id
                                                if c < n_chunks_128:
                                                    bo = _cutlass.Uint32(c << _cutlass.Int32(4))
                                                    _sts128_zero(sA_tail0 + bo)
                                                    _sts128_zero(sA_tail0 + _cutlass.Uint32(8192) + bo)
                                            n_chunks_64 = n_tail_rows << _cutlass.Int32(2)
                                            n_iters_64 = (n_chunks_64 + _cutlass.Int32(31)) >> _cutlass.Int32(5)
                                            sB_tail0 = (
                                                sB_base_u32
                                                + ab_idx_u32 * _cutlass.Uint32(12288)
                                                + (rem_u32 << _cutlass.Uint32(6))
                                            )
                                            for it in _cutlass.range(0, n_iters_64):
                                                c = (it << _cutlass.Int32(5)) + lane_id
                                                if c < n_chunks_64:
                                                    bo = _cutlass.Uint32(c << _cutlass.Int32(4))
                                                    _sts128_zero(sB_tail0 + bo)
                                                    _sts128_zero(sB_tail0 + _cutlass.Uint32(4096) + bo)
                                                    _sts128_zero(sB_tail0 + _cutlass.Uint32(8192) + bo)

                                        _cute.arch.fence_view_async_shared()
                                        w7_bar.arrive_and_wait()

                                        if _cutlass.const_expr(self.is_two_cta):
                                            if is_leader_cta:
                                                _mbar_wait_drhs_tdone_d(tail_done_u32, tail_phase)
                                                if lane_id == _cutlass.Int32(0):
                                                    _mbar_arrive_local_release_cta(
                                                        tail_ready_u32 + _cutlass.Uint32(t_slot * 8)
                                                    )
                                            else:
                                                if lane_id == _cutlass.Int32(0):
                                                    if _cutlass.const_expr(self.cluster_n > 1):
                                                        _mbar_arrive_rank_release(tail_done_u32, pair_leader_u32)
                                                    else:
                                                        _mbar_arrive_cta0_release(tail_done_u32)
                                            tail_phase = tail_phase ^ _cutlass.Uint32(1)
                                        else:
                                            if lane_id == _cutlass.Int32(0):
                                                _mbar_arrive_local_release_cta(
                                                    tail_ready_u32 + _cutlass.Uint32(t_slot * 8)
                                                )

                                        w7_tail_seq = w7_tail_seq + _cutlass.Int32(1)
                                        ab_mod = ab_mod + _cutlass.Int32(1)
                                        if ab_mod == _cutlass.Int32(two_s_const):
                                            ab_mod = _cutlass.Int32(0)
                    else:
                        for step in _cutlass.range(0, num_local_tiles):
                            work_idx_7 = cluster_id + step * num_clusters_i32
                            if _cutlass.const_expr(exp_work_is_static_pow2):
                                rank_7s = work_idx_7 >> _cutlass.Int32(exp_work_shift)
                            else:
                                rank_7s = work_idx_7 // exp_work_i32
                            expert_e = mSortedExperts[rank_7s]
                            g_size = mGroupSizesEff[expert_e]
                            if g_size > _cutlass.Int32(0):
                                num_full = g_size >> _cutlass.Int32(6)
                                rem = g_size & _cutlass.Int32(63)
                                ab_tot = ab_mod + num_full
                                if _cutlass.const_expr(ab_stages_pow2):
                                    ab_mod = ab_tot & _cutlass.Int32(two_s_const - 1)
                                else:
                                    two_s_i32 = _cutlass.Int32(two_s_const)
                                    ab_mod = ab_tot - (ab_tot // two_s_i32) * two_s_i32

                                if rem > _cutlass.Int32(0):
                                    ab_idx = ab_mod
                                    ab_phase = _cutlass.Int32(0)
                                    if ab_idx >= _cutlass.Int32(self.num_ab_stages):
                                        ab_idx = ab_idx - _cutlass.Int32(self.num_ab_stages)
                                        ab_phase = _cutlass.Int32(1)
                                    t_slot = w7_tail_seq & _cutlass.Int32(15)
                                    t_phase = (w7_tail_seq >> _cutlass.Int32(4)) & _cutlass.Int32(1)

                                    if is_leader_cta:
                                        _mbar_wait_drhs_tiss_s(
                                            tail_issued_u32 + _cutlass.Uint32(t_slot * 8), _cutlass.Uint32(t_phase)
                                        )
                                        ab_tail_state = _cu_pipe.PipelineState(
                                            self.num_ab_stages, _cutlass.Int32(0), ab_idx, ab_phase
                                        )
                                        pipe_ab.consumer_wait(ab_tail_state)
                                        if _cutlass.const_expr(self.is_two_cta):
                                            if lane_id == _cutlass.Int32(0):
                                                if _cutlass.const_expr(self.cluster_n > 1):
                                                    _mbar_arrive_rank_release(tail_wake_u32, pair_peer_u32)
                                                else:
                                                    _mbar_arrive_peer1_release(tail_wake_u32)
                                    else:
                                        if _cutlass.const_expr(self.is_two_cta):
                                            _mbar_wait_drhs_twake_s(tail_wake_u32, tail_phase)

                                    ab_idx_u32 = _cutlass.Uint32(ab_idx)
                                    rem_u32 = _cutlass.Uint32(rem)
                                    n_tail_rows = _cutlass.Int32(64) - rem
                                    n_chunks_128 = n_tail_rows << _cutlass.Int32(3)
                                    n_iters_128 = (n_chunks_128 + _cutlass.Int32(31)) >> _cutlass.Int32(5)
                                    sA_tail0 = (
                                        sA_base_u32
                                        + ab_idx_u32 * _cutlass.Uint32(16384)
                                        + (rem_u32 << _cutlass.Uint32(7))
                                    )

                                    if _cutlass.const_expr(self.bn_cta == 128):
                                        sB_tail0 = (
                                            sB_base_u32
                                            + ab_idx_u32 * _cutlass.Uint32(16384)
                                            + (rem_u32 << _cutlass.Uint32(7))
                                        )
                                        for it in _cutlass.range(0, n_iters_128):
                                            c = (it << _cutlass.Int32(5)) + lane_id
                                            if c < n_chunks_128:
                                                bo = _cutlass.Uint32(c << _cutlass.Int32(4))
                                                _sts128_zero(sA_tail0 + bo)
                                                _sts128_zero(sA_tail0 + _cutlass.Uint32(8192) + bo)
                                                _sts128_zero(sB_tail0 + bo)
                                                _sts128_zero(sB_tail0 + _cutlass.Uint32(8192) + bo)
                                    elif _cutlass.const_expr(self.bn_cta == 64):
                                        sB_tail0 = (
                                            sB_base_u32
                                            + ab_idx_u32 * _cutlass.Uint32(8192)
                                            + (rem_u32 << _cutlass.Uint32(7))
                                        )
                                        for it in _cutlass.range(0, n_iters_128):
                                            c = (it << _cutlass.Int32(5)) + lane_id
                                            if c < n_chunks_128:
                                                bo = _cutlass.Uint32(c << _cutlass.Int32(4))
                                                _sts128_zero(sA_tail0 + bo)
                                                _sts128_zero(sA_tail0 + _cutlass.Uint32(8192) + bo)
                                                _sts128_zero(sB_tail0 + bo)
                                    elif _cutlass.const_expr(self.bn_cta == 256):
                                        sB_tail0 = (
                                            sB_base_u32
                                            + ab_idx_u32 * _cutlass.Uint32(32768)
                                            + (rem_u32 << _cutlass.Uint32(7))
                                        )
                                        for it in _cutlass.range(0, n_iters_128):
                                            c = (it << _cutlass.Int32(5)) + lane_id
                                            if c < n_chunks_128:
                                                bo = _cutlass.Uint32(c << _cutlass.Int32(4))
                                                _sts128_zero(sA_tail0 + bo)
                                                _sts128_zero(sA_tail0 + _cutlass.Uint32(8192) + bo)
                                                _sts128_zero(sB_tail0 + bo)
                                                _sts128_zero(sB_tail0 + _cutlass.Uint32(8192) + bo)
                                                _sts128_zero(sB_tail0 + _cutlass.Uint32(16384) + bo)
                                                _sts128_zero(sB_tail0 + _cutlass.Uint32(24576) + bo)
                                    else:
                                        for it in _cutlass.range(0, n_iters_128):
                                            c = (it << _cutlass.Int32(5)) + lane_id
                                            if c < n_chunks_128:
                                                bo = _cutlass.Uint32(c << _cutlass.Int32(4))
                                                _sts128_zero(sA_tail0 + bo)
                                                _sts128_zero(sA_tail0 + _cutlass.Uint32(8192) + bo)
                                        n_chunks_64 = n_tail_rows << _cutlass.Int32(2)
                                        n_iters_64 = (n_chunks_64 + _cutlass.Int32(31)) >> _cutlass.Int32(5)
                                        sB_tail0 = (
                                            sB_base_u32
                                            + ab_idx_u32 * _cutlass.Uint32(12288)
                                            + (rem_u32 << _cutlass.Uint32(6))
                                        )
                                        for it in _cutlass.range(0, n_iters_64):
                                            c = (it << _cutlass.Int32(5)) + lane_id
                                            if c < n_chunks_64:
                                                bo = _cutlass.Uint32(c << _cutlass.Int32(4))
                                                _sts128_zero(sB_tail0 + bo)
                                                _sts128_zero(sB_tail0 + _cutlass.Uint32(4096) + bo)
                                                _sts128_zero(sB_tail0 + _cutlass.Uint32(8192) + bo)

                                    _cute.arch.fence_view_async_shared()
                                    w7_bar.arrive_and_wait()

                                    if _cutlass.const_expr(self.is_two_cta):
                                        if is_leader_cta:
                                            _mbar_wait_drhs_tdone_s(tail_done_u32, tail_phase)
                                            if lane_id == _cutlass.Int32(0):
                                                _mbar_arrive_local_release_cta(
                                                    tail_ready_u32 + _cutlass.Uint32(t_slot * 8)
                                                )
                                        else:
                                            if lane_id == _cutlass.Int32(0):
                                                if _cutlass.const_expr(self.cluster_n > 1):
                                                    _mbar_arrive_rank_release(tail_done_u32, pair_leader_u32)
                                                else:
                                                    _mbar_arrive_cta0_release(tail_done_u32)
                                        tail_phase = tail_phase ^ _cutlass.Uint32(1)
                                    else:
                                        if lane_id == _cutlass.Int32(0):
                                            _mbar_arrive_local_release_cta(tail_ready_u32 + _cutlass.Uint32(t_slot * 8))

                                    w7_tail_seq = w7_tail_seq + _cutlass.Int32(1)
                                    ab_mod = ab_mod + _cutlass.Int32(1)
                                    if ab_mod == _cutlass.Int32(two_s_const):
                                        ab_mod = _cutlass.Int32(0)

            else:
                if _cutlass.const_expr(self.use_reg_reconfig and _REG_INC is not None):
                    _REG_INC(self.reg_wg0)

                tidx_epi = tidx
                acc_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_acc_stages)
                tCt_sample_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                tCt_sub0 = _cute.local_tile(tCt_sample_2d, (self.bm_cta, self.epi_n), (0, 0))
                copy_atom_t2r = _cute.make_copy_atom(
                    _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x32, pack=_tcgen05.Pack.NONE),
                    _cutlass.Float32,
                )
                tiled_t2r = _tcgen05.make_tmem_copy(copy_atom_t2r, tCt_sub0)
                thr_t2r = tiled_t2r.get_slice(tidx_epi)

                c_sub = _cute.make_identity_tensor((self.bm_cta, self.epi_n))
                tDc = thr_t2r.partition_D(c_sub)
                row_loc = tDc[0][0]
                tDr_f32 = _cute.make_rmem_tensor(tDc.shape, _cutlass.Float32)

                sC_base_u32 = _cutlass.Uint32(sC.iterator.toint())
                sC_row_base_0 = sC_base_u32 + _cutlass.Uint32(row_loc) * _cutlass.Uint32(128)
                sC_sw_bits = (sC_row_base_0 >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)

                r_local = tidx_epi >> _cutlass.Int32(3)
                c8_vec = tidx_epi & _cutlass.Int32(7)
                c8_vec_u32 = _cutlass.Uint32(c8_vec)
                c8_col_off = c8_vec * _cutlass.Int32(8)
                mW_base_i64 = _cutlass.Int64(mW.iterator.toint())
                dm_cols_i64 = _cutlass.Int64(dm_cols)
                dn_cols_i64 = _cutlass.Int64(dn_cols)
                exp_stride_i64 = dm_cols_i64 * dn_cols_i64
                epi_stg = _cutlass.Int32(0)

                if _cutlass.const_expr(self.dynamic_sched):
                    step_e = _cutlass.Int32(0)
                    active_e = _cutlass.Int32(1)
                    while active_e != _cutlass.Int32(0):
                        slot_e = step_e & _cutlass.Int32(7)
                        phase_e = (step_e >> _cutlass.Int32(3)) & _cutlass.Int32(1)
                        _mbar_wait_drhs_wg0(sched_full_u32 + _cutlass.Uint32(slot_e * 8), _cutlass.Uint32(phase_e))
                        work_idx_e = _ld_shared_s32(swork_base_u32 + _cutlass.Uint32(slot_e * 4))
                        epi_bar.arrive_and_wait()
                        if tidx_epi == _cutlass.Int32(0):
                            if _cutlass.const_expr(self.is_two_cta):
                                _mbar_arrive_cta0(sched_empty_u32 + _cutlass.Uint32(slot_e * 8))
                            else:
                                _mbar_arrive_1cta(sched_empty_u32 + _cutlass.Uint32(slot_e * 8))
                        step_e = step_e + _cutlass.Int32(1)

                        if work_idx_e >= total_work:
                            active_e = _cutlass.Int32(0)
                        else:
                            if _cutlass.const_expr(exp_work_is_static_pow2):
                                rank_e = work_idx_e >> _cutlass.Int32(exp_work_shift)
                                w_loc_e = work_idx_e & _cutlass.Int32(exp_work_c - 1)
                            else:
                                rank_e = work_idx_e // exp_work_i32
                                w_loc_e = work_idx_e - rank_e * exp_work_i32
                            expert_e = mSortedExperts[rank_e]
                            g_size = mGroupSizesEff[expert_e]
                            mn_pack = mTileMN[w_loc_e]
                            m_tile = mn_pack >> _cutlass.Int32(12)
                            n_work = mn_pack & _cutlass.Int32(4095)
                            if _cutlass.const_expr(self.cluster_n > 1):
                                n_tile = n_work * _cutlass.Int32(self.cluster_n) + n_rank
                            else:
                                n_tile = n_work
                            my_m_blk = m_tile * _cutlass.Int32(self.cluster_m) + v_rank
                            my_row = my_m_blk * _cutlass.Int32(self.bm_cta)
                            my_cnt = dm_cols - my_row
                            if my_cnt < _cutlass.Int32(0):
                                my_cnt = _cutlass.Int32(0)
                            if my_cnt > _cutlass.Int32(self.bm_cta):
                                my_cnt = _cutlass.Int32(self.bm_cta)
                            n_base = n_tile * _cutlass.Int32(self.bn_tile)
                            exp_elem_off = _cutlass.Int64(expert_e) * exp_stride_i64

                            if g_size == _cutlass.Int32(0):
                                if my_cnt > _cutlass.Int32(0):
                                    for sub in _cutlass.range_constexpr(self.num_epi_sub):
                                        g_col = n_base + _cutlass.Int32(sub * self.epi_n) + c8_col_off
                                        if g_col < dn_cols:
                                            g_col_i64 = _cutlass.Int64(g_col)
                                            for rb in _cutlass.range_constexpr(8):
                                                r = _cutlass.Int32(rb * 16) + r_local
                                                if r < my_cnt:
                                                    g_addr = mW_base_i64 + (
                                                        exp_elem_off
                                                        + _cutlass.Int64(my_row + r) * dn_cols_i64
                                                        + g_col_i64
                                                    ) * _cutlass.Int64(2)
                                                    _stg128_zero(g_addr)
                            else:
                                pipe_acc.consumer_wait(acc_cons)
                                if my_cnt == _cutlass.Int32(0):
                                    pipe_acc.consumer_release(acc_cons)
                                    acc_cons.advance()
                                else:
                                    tCt_cur_2d = tCt_acc_staged[None, None, None, acc_cons.index][(None, None), 0, 0]
                                    last_sub_col0 = n_base + _cutlass.Int32((self.num_epi_sub - 1) * self.epi_n)
                                    for sub in _cutlass.range_constexpr(self.num_epi_sub):
                                        col0 = n_base + _cutlass.Int32(sub * self.epi_n)
                                        if col0 < dn_cols:
                                            tDt_sub = thr_t2r.partition_S(
                                                _cute.local_tile(tCt_cur_2d, (self.bm_cta, self.epi_n), (0, sub))
                                            )
                                            _cute.copy(tiled_t2r, tDt_sub, tDr_f32)
                                            _cute.arch.fence_view_async_tmem_load()
                                            if _cutlass.const_expr(sub == self.num_epi_sub - 1):
                                                pipe_acc.consumer_release(acc_cons)
                                                acc_cons.advance()

                                            if _cutlass.const_expr(self.prepack_epi):
                                                for c8 in _cutlass.range_constexpr(8):
                                                    b = c8 * 8
                                                    p4 = c8 * 4
                                                    tDr_f32[p4 + 0] = _cvt2_none_pack_f32(tDr_f32[b + 0], tDr_f32[b + 1])
                                                    tDr_f32[p4 + 1] = _cvt2_none_pack_f32(tDr_f32[b + 2], tDr_f32[b + 3])
                                                    tDr_f32[p4 + 2] = _cvt2_none_pack_f32(tDr_f32[b + 4], tDr_f32[b + 5])
                                                    tDr_f32[p4 + 3] = _cvt2_none_pack_f32(tDr_f32[b + 6], tDr_f32[b + 7])

                                            if warp_idx == 0:
                                                _cute.arch.cp_async_bulk_wait_group(1, read=True)
                                            epi_bar.arrive_and_wait()

                                            stg_off_u32 = _cutlass.Uint32(epi_stg) * _cutlass.Uint32(16384)
                                            sC_stg_row_base = sC_row_base_0 + stg_off_u32
                                            if _cutlass.const_expr(self.prepack_epi):
                                                for c8 in _cutlass.range_constexpr(8):
                                                    addr = sC_stg_row_base + (
                                                        (_cutlass.Uint32(c8) ^ sC_sw_bits) * _cutlass.Uint32(16)
                                                    )
                                                    p4 = c8 * 4
                                                    _st_shared_v4_f32(
                                                        addr,
                                                        tDr_f32[p4 + 0],
                                                        tDr_f32[p4 + 1],
                                                        tDr_f32[p4 + 2],
                                                        tDr_f32[p4 + 3],
                                                    )
                                            else:
                                                for c8 in _cutlass.range_constexpr(8):
                                                    addr = sC_stg_row_base + (
                                                        (_cutlass.Uint32(c8) ^ sC_sw_bits) * _cutlass.Uint32(16)
                                                    )
                                                    b = c8 * 8
                                                    _cvt8_none_sts128(
                                                        addr,
                                                        tDr_f32[b + 0],
                                                        tDr_f32[b + 1],
                                                        tDr_f32[b + 2],
                                                        tDr_f32[b + 3],
                                                        tDr_f32[b + 4],
                                                        tDr_f32[b + 5],
                                                        tDr_f32[b + 6],
                                                        tDr_f32[b + 7],
                                                    )
                                            _cute.arch.fence_view_async_shared()
                                            epi_bar.arrive_and_wait()

                                            if (my_cnt == _cutlass.Int32(self.bm_cta)) & (
                                                col0 + _cutlass.Int32(self.epi_n) <= dn_cols
                                            ):
                                                if warp_idx == 0:
                                                    col_sub = col0 // _cutlass.Int32(self.epi_n)
                                                    gC_tile = _cute.local_tile(
                                                        gC_tma[None, None, expert_e],
                                                        (self.bm_cta, self.epi_n),
                                                        (my_m_blk, col_sub),
                                                    )
                                                    sC_cur = sC[None, None, epi_stg]
                                                    tCsC, tCgC = _cpasync.tma_partition(
                                                        tma_c_st,
                                                        0,
                                                        _cute.make_layout(1),
                                                        _cute.group_modes(sC_cur, 0, 2),
                                                        _cute.group_modes(gC_tile, 0, 2),
                                                    )
                                                    _cute.copy(tma_c_st, tCsC, tCgC)
                                                    _cute.arch.cp_async_bulk_commit_group()
                                                epi_stg = epi_stg ^ _cutlass.Int32(1)
                                            else:
                                                g_col = col0 + c8_col_off
                                                if g_col < dn_cols:
                                                    sC_stg_base = sC_base_u32 + stg_off_u32
                                                    g_col_i64 = _cutlass.Int64(g_col)
                                                    for rb in _cutlass.range_constexpr(8):
                                                        r = _cutlass.Int32(rb * 16) + r_local
                                                        if r < my_cnt:
                                                            sw_c8 = c8_vec_u32 ^ (
                                                                _cutlass.Uint32(r) & _cutlass.Uint32(7)
                                                            )
                                                            s_addr = (
                                                                sC_stg_base
                                                                + _cutlass.Uint32(r) * _cutlass.Uint32(128)
                                                                + sw_c8 * _cutlass.Uint32(16)
                                                            )
                                                            g_addr = mW_base_i64 + (
                                                                exp_elem_off
                                                                + _cutlass.Int64(my_row + r) * dn_cols_i64
                                                                + g_col_i64
                                                            ) * _cutlass.Int64(2)
                                                            _lds128_stg128(s_addr, g_addr)
                                                epi_bar.arrive_and_wait()
                                    if last_sub_col0 >= dn_cols:
                                        pipe_acc.consumer_release(acc_cons)
                                        acc_cons.advance()
                else:
                    for step in _cutlass.range(0, num_local_tiles):
                        work_idx_e = cluster_id + step * num_clusters_i32
                        if _cutlass.const_expr(exp_work_is_static_pow2):
                            rank_es = work_idx_e >> _cutlass.Int32(exp_work_shift)
                            w_loc_es = work_idx_e & _cutlass.Int32(exp_work_c - 1)
                        else:
                            rank_es = work_idx_e // exp_work_i32
                            w_loc_es = work_idx_e - rank_es * exp_work_i32
                        expert_e = mSortedExperts[rank_es]
                        g_size = mGroupSizesEff[expert_e]
                        mn_pack = mTileMN[w_loc_es]
                        m_tile = mn_pack >> _cutlass.Int32(12)
                        n_work = mn_pack & _cutlass.Int32(4095)
                        if _cutlass.const_expr(self.cluster_n > 1):
                            n_tile = n_work * _cutlass.Int32(self.cluster_n) + n_rank
                        else:
                            n_tile = n_work
                        my_m_blk = m_tile * _cutlass.Int32(self.cluster_m) + v_rank
                        my_row = my_m_blk * _cutlass.Int32(self.bm_cta)
                        my_cnt = dm_cols - my_row
                        if my_cnt < _cutlass.Int32(0):
                            my_cnt = _cutlass.Int32(0)
                        if my_cnt > _cutlass.Int32(self.bm_cta):
                            my_cnt = _cutlass.Int32(self.bm_cta)
                        n_base = n_tile * _cutlass.Int32(self.bn_tile)
                        exp_elem_off = _cutlass.Int64(expert_e) * exp_stride_i64

                        if g_size == _cutlass.Int32(0):
                            if my_cnt > _cutlass.Int32(0):
                                for sub in _cutlass.range_constexpr(self.num_epi_sub):
                                    g_col = n_base + _cutlass.Int32(sub * self.epi_n) + c8_col_off
                                    if g_col < dn_cols:
                                        g_col_i64 = _cutlass.Int64(g_col)
                                        for rb in _cutlass.range_constexpr(8):
                                            r = _cutlass.Int32(rb * 16) + r_local
                                            if r < my_cnt:
                                                g_addr = mW_base_i64 + (
                                                    exp_elem_off + _cutlass.Int64(my_row + r) * dn_cols_i64 + g_col_i64
                                                ) * _cutlass.Int64(2)
                                                _stg128_zero(g_addr)
                        else:
                            pipe_acc.consumer_wait(acc_cons)
                            if my_cnt == _cutlass.Int32(0):
                                pipe_acc.consumer_release(acc_cons)
                                acc_cons.advance()
                            else:
                                tCt_cur_2d = tCt_acc_staged[None, None, None, acc_cons.index][(None, None), 0, 0]
                                last_sub_col0 = n_base + _cutlass.Int32((self.num_epi_sub - 1) * self.epi_n)
                                for sub in _cutlass.range_constexpr(self.num_epi_sub):
                                    col0 = n_base + _cutlass.Int32(sub * self.epi_n)
                                    if col0 < dn_cols:
                                        tDt_sub = thr_t2r.partition_S(
                                            _cute.local_tile(tCt_cur_2d, (self.bm_cta, self.epi_n), (0, sub))
                                        )
                                        _cute.copy(tiled_t2r, tDt_sub, tDr_f32)
                                        _cute.arch.fence_view_async_tmem_load()
                                        if _cutlass.const_expr(sub == self.num_epi_sub - 1):
                                            pipe_acc.consumer_release(acc_cons)
                                            acc_cons.advance()

                                        if _cutlass.const_expr(self.prepack_epi):
                                            for c8 in _cutlass.range_constexpr(8):
                                                b = c8 * 8
                                                p4 = c8 * 4
                                                tDr_f32[p4 + 0] = _cvt2_none_pack_f32(tDr_f32[b + 0], tDr_f32[b + 1])
                                                tDr_f32[p4 + 1] = _cvt2_none_pack_f32(tDr_f32[b + 2], tDr_f32[b + 3])
                                                tDr_f32[p4 + 2] = _cvt2_none_pack_f32(tDr_f32[b + 4], tDr_f32[b + 5])
                                                tDr_f32[p4 + 3] = _cvt2_none_pack_f32(tDr_f32[b + 6], tDr_f32[b + 7])

                                        if warp_idx == 0:
                                            _cute.arch.cp_async_bulk_wait_group(1, read=True)
                                        epi_bar.arrive_and_wait()

                                        stg_off_u32 = _cutlass.Uint32(epi_stg) * _cutlass.Uint32(16384)
                                        sC_stg_row_base = sC_row_base_0 + stg_off_u32
                                        if _cutlass.const_expr(self.prepack_epi):
                                            for c8 in _cutlass.range_constexpr(8):
                                                addr = sC_stg_row_base + (
                                                    (_cutlass.Uint32(c8) ^ sC_sw_bits) * _cutlass.Uint32(16)
                                                )
                                                p4 = c8 * 4
                                                _st_shared_v4_f32(
                                                    addr,
                                                    tDr_f32[p4 + 0],
                                                    tDr_f32[p4 + 1],
                                                    tDr_f32[p4 + 2],
                                                    tDr_f32[p4 + 3],
                                                )
                                        else:
                                            for c8 in _cutlass.range_constexpr(8):
                                                addr = sC_stg_row_base + (
                                                    (_cutlass.Uint32(c8) ^ sC_sw_bits) * _cutlass.Uint32(16)
                                                )
                                                b = c8 * 8
                                                _cvt8_none_sts128(
                                                    addr,
                                                    tDr_f32[b + 0],
                                                    tDr_f32[b + 1],
                                                    tDr_f32[b + 2],
                                                    tDr_f32[b + 3],
                                                    tDr_f32[b + 4],
                                                    tDr_f32[b + 5],
                                                    tDr_f32[b + 6],
                                                    tDr_f32[b + 7],
                                                )
                                        _cute.arch.fence_view_async_shared()
                                        epi_bar.arrive_and_wait()

                                        if (my_cnt == _cutlass.Int32(self.bm_cta)) & (
                                            col0 + _cutlass.Int32(self.epi_n) <= dn_cols
                                        ):
                                            if warp_idx == 0:
                                                col_sub = col0 // _cutlass.Int32(self.epi_n)
                                                gC_tile = _cute.local_tile(
                                                    gC_tma[None, None, expert_e],
                                                    (self.bm_cta, self.epi_n),
                                                    (my_m_blk, col_sub),
                                                )
                                                sC_cur = sC[None, None, epi_stg]
                                                tCsC, tCgC = _cpasync.tma_partition(
                                                    tma_c_st,
                                                    0,
                                                    _cute.make_layout(1),
                                                    _cute.group_modes(sC_cur, 0, 2),
                                                    _cute.group_modes(gC_tile, 0, 2),
                                                )
                                                _cute.copy(tma_c_st, tCsC, tCgC)
                                                _cute.arch.cp_async_bulk_commit_group()
                                            epi_stg = epi_stg ^ _cutlass.Int32(1)
                                        else:
                                            g_col = col0 + c8_col_off
                                            if g_col < dn_cols:
                                                sC_stg_base = sC_base_u32 + stg_off_u32
                                                g_col_i64 = _cutlass.Int64(g_col)
                                                for rb in _cutlass.range_constexpr(8):
                                                    r = _cutlass.Int32(rb * 16) + r_local
                                                    if r < my_cnt:
                                                        sw_c8 = c8_vec_u32 ^ (_cutlass.Uint32(r) & _cutlass.Uint32(7))
                                                        s_addr = (
                                                            sC_stg_base
                                                            + _cutlass.Uint32(r) * _cutlass.Uint32(128)
                                                            + sw_c8 * _cutlass.Uint32(16)
                                                        )
                                                        g_addr = mW_base_i64 + (
                                                            exp_elem_off
                                                            + _cutlass.Int64(my_row + r) * dn_cols_i64
                                                            + g_col_i64
                                                        ) * _cutlass.Int64(2)
                                                        _lds128_stg128(s_addr, g_addr)
                                            epi_bar.arrive_and_wait()
                                if last_sub_col0 >= dn_cols:
                                    pipe_acc.consumer_release(acc_cons)
                                    acc_cons.advance()

                if warp_idx == 0:
                    _cute.arch.cp_async_bulk_wait_group(0, read=True)
                epi_bar.arrive_and_wait()

            if _cutlass.const_expr(self.is_two_cta):
                _cute.arch.cluster_arrive_relaxed()
                _cute.arch.cluster_wait()
            else:
                _cute.arch.sync_threads()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_base)

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mX: _cute.Tensor,
            mY: _cute.Tensor,
            mGroupSizes: _cute.Tensor,
            mGroupStarts: _cute.Tensor,
            mGroupSizesEff: _cute.Tensor,
            mSortedExperts: _cute.Tensor,
            mTileMN: _cute.Tensor,
            mMeta: _cute.Tensor,
            mW: _cute.Tensor,
        ):
            tiled_mma_zero = _make_mma_op_bf16(
                (self.bm_tile, self.bn_tile), self.cta_group, _tcgen05.OperandSource.SMEM, self.a_major, self.b_major
            )
            tiled_mma_acc = _make_mma_op_bf16(
                (self.bm_tile, self.bn_tile), self.cta_group, _tcgen05.OperandSource.SMEM, self.a_major, self.b_major
            )

            mA_dm_m = _permute_tensor(mX, [1, 0])
            mB_dn_m = _permute_tensor(mY, [1, 0])
            mW_mne = _permute_tensor(mW, [1, 2, 0])

            mma_tiler_mnk = (self.bm_tile, self.bn_tile, self.bk_red)
            sA_layout_staged = _sm100_utils.make_smem_layout_a(
                tiled_mma_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_ab_stages
            )
            sB_layout_staged = _sm100_utils.make_smem_layout_b(
                tiled_mma_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_ab_stages
            )
            sA_layout_s0 = _cute.slice_(sA_layout_staged, (None, None, None, 0))
            sB_layout_s0 = _cute.slice_(sB_layout_staged, (None, None, None, 0))
            sC_layout_staged = _make_sw128_k_layout(self.bm_cta, self.epi_n, stages=self.epi_stages)
            sC_layout_s0 = _make_sw128_k_layout(self.bm_cta, self.epi_n)

            cluster_layout_vmnk = _cute.make_layout((self.cluster_m, 1, self.cluster_n, 1))
            if _cutlass.const_expr(self.cluster_n > 1):
                g2s_op_a = _cpasync.CopyBulkTensorTileG2SMulticastOp(self.cta_group)
            else:
                g2s_op_a = _cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            g2s_op_b = _cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            s2g_op = _cpasync.CopyBulkTensorTileS2GOp()

            tma_atom_a, tma_tensor_a = _MAKE_TMA_A(
                g2s_op_a, mA_dm_m, sA_layout_s0, mma_tiler_mnk, tiled_mma_zero, cluster_layout_vmnk.shape
            )
            tma_atom_b, tma_tensor_b = _MAKE_TMA_B(
                g2s_op_b, mB_dn_m, sB_layout_s0, mma_tiler_mnk, tiled_mma_zero, cluster_layout_vmnk.shape
            )
            tma_c_st, gC_tma = _cpasync.make_tiled_tma_atom(s2g_op, mW_mne, sC_layout_s0, (self.bm_cta, self.epi_n))

            num_m_tiles_dyn = (mW.shape[1] + _cutlass.Int32(self.bm_tile - 1)) // _cutlass.Int32(self.bm_tile)
            num_n_tiles_dyn = (mW.shape[2] + _cutlass.Int32(self.bn_tile - 1)) // _cutlass.Int32(self.bn_tile)
            num_n_work_dyn = (num_n_tiles_dyn + _cutlass.Int32(self.cluster_n - 1)) // _cutlass.Int32(self.cluster_n)

            self.schedule_kernel(
                mGroupSizes,
                mGroupStarts,
                mGroupSizesEff,
                mSortedExperts,
                mTileMN,
                mMeta,
                mX.shape[0],
                num_m_tiles_dyn,
                num_n_work_dyn,
            ).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)

            self.persistent_kernel(
                tiled_mma_zero,
                tiled_mma_acc,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_c_st,
                gC_tma,
                mW,
                mGroupStarts,
                mGroupSizesEff,
                mSortedExperts,
                mTileMN,
                mMeta,
                sA_layout_staged,
                sB_layout_staged,
                sC_layout_staged,
            ).launch(
                grid=(self.num_clusters * self.cluster_m, self.cluster_n, 1),
                block=(256, 1, 1),
                cluster=(self.cluster_m, self.cluster_n, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

    class CuteGatedActFwdKernel:
        """Persistent 128-bit coalesced Blackwell CuTe SwiGLU/GeGLU forward kernel."""

        def __init__(self, *, fuse_act: str, num_sms: int = 148):
            if fuse_act not in ("swiglu", "geglu"):
                raise ValueError(f"Unsupported gated act forward: {fuse_act!r}")
            self.is_swiglu = fuse_act == "swiglu"
            self.max_grid_ctas = max(1, int(num_sms) * 8)

        @_cute.kernel
        def kernel(self, mPre: _cute.Tensor, mOut: _cute.Tensor, grid_ctas_i32: _cutlass.Int32):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()
            m_rows = mOut.shape[0]
            i_cols = mOut.shape[1]
            i_vec = i_cols // 8
            total_vecs = m_rows * i_vec
            i_vec_is_pow2 = isinstance(i_vec, int) and (i_vec & (i_vec - 1)) == 0
            i_vec_shift = i_vec.bit_length() - 1 if i_vec_is_pow2 else 0
            fits_i32 = isinstance(total_vecs, int) and total_vecs < (1 << 30)

            pre_base = _cutlass.Int64(mPre.iterator.toint())
            out_base = _cutlass.Int64(mOut.iterator.toint())
            half_row_bytes = _cutlass.Int64(i_vec * 16)

            if _cutlass.const_expr(fits_i32):
                grid_thr32 = grid_ctas_i32 << _cutlass.Int32(8)
                gid32 = (bidx << _cutlass.Int32(8)) + tidx
                tot32 = _cutlass.Int32(total_vecs)
                n_it32 = _cutlass.Int32(0)
                if gid32 < tot32:
                    n_it32 = (tot32 - gid32 + grid_thr32 - _cutlass.Int32(1)) // grid_thr32
                for it32 in _cutlass.range(0, n_it32):
                    idx32 = gid32 + it32 * grid_thr32
                    if _cutlass.const_expr(i_vec_is_pow2):
                        row32 = idx32 >> _cutlass.Int32(i_vec_shift)
                    else:
                        row32 = idx32 // _cutlass.Int32(i_vec)
                    idx64 = _cutlass.Int64(idx32)
                    gate_off = (idx64 + _cutlass.Int64(row32) * _cutlass.Int64(i_vec)) << _cutlass.Int64(4)
                    gate_addr = pre_base + gate_off
                    up_addr = gate_addr + half_row_bytes
                    out_addr = out_base + (idx64 << _cutlass.Int64(4))
                    if _cutlass.const_expr(self.is_swiglu):
                        _swiglu_fwd8_gmem(gate_addr, up_addr, out_addr)
                    else:
                        _geglu_fwd8_gmem(gate_addr, up_addr, out_addr)
            else:
                grid_thr64 = _cutlass.Int64(grid_ctas_i32) << _cutlass.Int64(8)
                gid64 = (_cutlass.Int64(bidx) << _cutlass.Int64(8)) + _cutlass.Int64(tidx)
                tot64 = _cutlass.Int64(total_vecs)
                n_it64 = _cutlass.Int64(0)
                if gid64 < tot64:
                    n_it64 = (tot64 - gid64 + grid_thr64 - _cutlass.Int64(1)) // grid_thr64
                for it64 in _cutlass.range(0, n_it64):
                    idx64 = gid64 + it64 * grid_thr64
                    if _cutlass.const_expr(i_vec_is_pow2):
                        row64 = idx64 >> _cutlass.Int64(i_vec_shift)
                    else:
                        row64 = idx64 // _cutlass.Int64(i_vec)
                    gate_off = (idx64 + row64 * _cutlass.Int64(i_vec)) << _cutlass.Int64(4)
                    gate_addr = pre_base + gate_off
                    up_addr = gate_addr + half_row_bytes
                    out_addr = out_base + (idx64 << _cutlass.Int64(4))
                    if _cutlass.const_expr(self.is_swiglu):
                        _swiglu_fwd8_gmem(gate_addr, up_addr, out_addr)
                    else:
                        _geglu_fwd8_gmem(gate_addr, up_addr, out_addr)

        @_cute.jit
        def __call__(self, stream: _cuda_drv.CUstream, mPre: _cute.Tensor, mOut: _cute.Tensor):
            i_vec = mOut.shape[1] // 8
            total_vecs = mOut.shape[0] * i_vec
            grid_x = (total_vecs + 255) // 256
            if grid_x > self.max_grid_ctas:
                grid_x = self.max_grid_ctas
            if grid_x < 1:
                grid_x = 1
            self.kernel(mPre, mOut, _cutlass.Int32(grid_x)).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    class CuteGatedActMaskedFwdKernel:
        """Persistent 128-bit Blackwell CuTe SwiGLU/GeGLU forward skipping unassigned tail reads."""

        def __init__(self, *, fuse_act: str, num_sms: int = 148):
            if fuse_act not in ("swiglu", "geglu"):
                raise ValueError(f"Unsupported gated act forward: {fuse_act!r}")
            self.is_swiglu = fuse_act == "swiglu"
            self.max_grid_ctas = max(1, int(num_sms) * 8)

        @_cute.kernel
        def kernel(
            self,
            mPre: _cute.Tensor,
            mGroupSizes: _cute.Tensor,
            mOut: _cute.Tensor,
            grid_ctas_i32: _cutlass.Int32,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()
            m_rows = mOut.shape[0]
            i_cols = mOut.shape[1]
            i_vec = i_cols // 8
            total_vecs = m_rows * i_vec
            i_vec_is_pow2 = isinstance(i_vec, int) and (i_vec & (i_vec - 1)) == 0
            i_vec_shift = i_vec.bit_length() - 1 if i_vec_is_pow2 else 0
            fits_i32 = isinstance(total_vecs, int) and total_vecs < (1 << 30)

            smem = _cu_utils.SmemAllocator()
            s_red = smem.allocate_tensor(_cutlass.Int64, _cute.make_layout((256,)), byte_alignment=16)
            num_e = mGroupSizes.shape[0]
            num_e_i32 = _cutlass.Int32(num_e)
            loc_sum = _cutlass.Int64(0)
            e_iters = (num_e_i32 + _cutlass.Int32(255)) >> _cutlass.Int32(8)
            for e_it in _cutlass.range(0, e_iters):
                e_idx = (e_it << _cutlass.Int32(8)) + tidx
                if e_idx < num_e_i32:
                    gv = mGroupSizes[e_idx]
                    if gv > _cutlass.Int32(0):
                        loc_sum = loc_sum + _cutlass.Int64(gv)
            s_red[tidx] = loc_sum
            _cute.arch.sync_threads()
            for s_step in _cutlass.range_constexpr(8):
                stride = 128 >> s_step
                if tidx < _cutlass.Int32(stride):
                    s_red[tidx] = s_red[tidx] + s_red[tidx + _cutlass.Int32(stride)]
                _cute.arch.sync_threads()
            tot_assigned_64 = s_red[0]
            m_rows_64 = _cutlass.Int64(m_rows)
            if tot_assigned_64 > m_rows_64:
                tot_assigned_64 = m_rows_64

            pre_base = _cutlass.Int64(mPre.iterator.toint())
            out_base = _cutlass.Int64(mOut.iterator.toint())
            half_row_bytes = _cutlass.Int64(i_vec * 16)

            if _cutlass.const_expr(fits_i32):
                grid_thr32 = grid_ctas_i32 << _cutlass.Int32(8)
                gid32 = (bidx << _cutlass.Int32(8)) + tidx
                tot32 = _cutlass.Int32(total_vecs)
                act32 = _cutlass.Int32(tot_assigned_64) * _cutlass.Int32(i_vec)
                n_act32 = _cutlass.Int32(0)
                if gid32 < act32:
                    n_act32 = (act32 - gid32 + grid_thr32 - _cutlass.Int32(1)) // grid_thr32
                for it_a in _cutlass.range(0, n_act32):
                    idx32 = gid32 + it_a * grid_thr32
                    if _cutlass.const_expr(i_vec_is_pow2):
                        row32 = idx32 >> _cutlass.Int32(i_vec_shift)
                    else:
                        row32 = idx32 // _cutlass.Int32(i_vec)
                    idx64 = _cutlass.Int64(idx32)
                    gate_off = (idx64 + _cutlass.Int64(row32) * _cutlass.Int64(i_vec)) << _cutlass.Int64(4)
                    gate_addr = pre_base + gate_off
                    up_addr = gate_addr + half_row_bytes
                    out_addr = out_base + (idx64 << _cutlass.Int64(4))
                    if _cutlass.const_expr(self.is_swiglu):
                        _swiglu_fwd8_gmem(gate_addr, up_addr, out_addr)
                    else:
                        _geglu_fwd8_gmem(gate_addr, up_addr, out_addr)

                tail32 = tot32 - act32
                if tail32 > _cutlass.Int32(0):
                    n_tail32 = _cutlass.Int32(0)
                    if gid32 < tail32:
                        n_tail32 = (tail32 - gid32 + grid_thr32 - _cutlass.Int32(1)) // grid_thr32
                    for it_t in _cutlass.range(0, n_tail32):
                        t_idx64 = _cutlass.Int64(act32 + gid32 + it_t * grid_thr32)
                        _stg128_zero(out_base + (t_idx64 << _cutlass.Int64(4)))
            else:
                grid_thr64 = _cutlass.Int64(grid_ctas_i32) << _cutlass.Int64(8)
                gid64 = (_cutlass.Int64(bidx) << _cutlass.Int64(8)) + _cutlass.Int64(tidx)
                tot64 = _cutlass.Int64(total_vecs)
                act64 = tot_assigned_64 * _cutlass.Int64(i_vec)
                n_act64 = _cutlass.Int64(0)
                if gid64 < act64:
                    n_act64 = (act64 - gid64 + grid_thr64 - _cutlass.Int64(1)) // grid_thr64
                for it_a in _cutlass.range(0, n_act64):
                    idx64 = gid64 + it_a * grid_thr64
                    if _cutlass.const_expr(i_vec_is_pow2):
                        row64 = idx64 >> _cutlass.Int64(i_vec_shift)
                    else:
                        row64 = idx64 // _cutlass.Int64(i_vec)
                    gate_off = (idx64 + row64 * _cutlass.Int64(i_vec)) << _cutlass.Int64(4)
                    gate_addr = pre_base + gate_off
                    up_addr = gate_addr + half_row_bytes
                    out_addr = out_base + (idx64 << _cutlass.Int64(4))
                    if _cutlass.const_expr(self.is_swiglu):
                        _swiglu_fwd8_gmem(gate_addr, up_addr, out_addr)
                    else:
                        _geglu_fwd8_gmem(gate_addr, up_addr, out_addr)

                tail64 = tot64 - act64
                if tail64 > _cutlass.Int64(0):
                    n_tail64 = _cutlass.Int64(0)
                    if gid64 < tail64:
                        n_tail64 = (tail64 - gid64 + grid_thr64 - _cutlass.Int64(1)) // grid_thr64
                    for it_t in _cutlass.range(0, n_tail64):
                        t_idx64 = act64 + gid64 + it_t * grid_thr64
                        _stg128_zero(out_base + (t_idx64 << _cutlass.Int64(4)))

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mPre: _cute.Tensor,
            mGroupSizes: _cute.Tensor,
            mOut: _cute.Tensor,
        ):
            i_vec = mOut.shape[1] // 8
            total_vecs = mOut.shape[0] * i_vec
            grid_x = (total_vecs + 255) // 256
            if grid_x > self.max_grid_ctas:
                grid_x = self.max_grid_ctas
            if grid_x < 1:
                grid_x = 1
            self.kernel(mPre, mGroupSizes, mOut, _cutlass.Int32(grid_x)).launch(
                grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream
            )

    class CuteGatedActBwdKernel:
        """Persistent 128-bit coalesced single-pass Blackwell CuTe SwiGLU/GeGLU backward kernel."""

        def __init__(self, *, fuse_act: str, num_sms: int = 148):
            if fuse_act not in ("swiglu", "geglu"):
                raise ValueError(f"Unsupported gated act backward: {fuse_act!r}")
            self.is_swiglu = fuse_act == "swiglu"
            self.max_grid_ctas = max(1, int(num_sms) * 8)

        @_cute.kernel
        def kernel(
            self,
            mPre: _cute.Tensor,
            mDout: _cute.Tensor,
            mDpre: _cute.Tensor,
            grid_ctas_i32: _cutlass.Int32,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()
            m_rows = mDout.shape[0]
            i_cols = mDout.shape[1]
            i_vec = i_cols // 8
            total_vecs = m_rows * i_vec
            i_vec_is_pow2 = isinstance(i_vec, int) and (i_vec & (i_vec - 1)) == 0
            i_vec_shift = i_vec.bit_length() - 1 if i_vec_is_pow2 else 0
            fits_i32 = isinstance(total_vecs, int) and total_vecs < (1 << 30)

            pre_base = _cutlass.Int64(mPre.iterator.toint())
            dout_base = _cutlass.Int64(mDout.iterator.toint())
            dpre_base = _cutlass.Int64(mDpre.iterator.toint())
            half_row_bytes = _cutlass.Int64(i_vec * 16)

            if _cutlass.const_expr(fits_i32):
                grid_thr32 = grid_ctas_i32 << _cutlass.Int32(8)
                gid32 = (bidx << _cutlass.Int32(8)) + tidx
                tot32 = _cutlass.Int32(total_vecs)
                n_it32 = _cutlass.Int32(0)
                if gid32 < tot32:
                    n_it32 = (tot32 - gid32 + grid_thr32 - _cutlass.Int32(1)) // grid_thr32
                for it32 in _cutlass.range(0, n_it32):
                    idx32 = gid32 + it32 * grid_thr32
                    if _cutlass.const_expr(i_vec_is_pow2):
                        row32 = idx32 >> _cutlass.Int32(i_vec_shift)
                    else:
                        row32 = idx32 // _cutlass.Int32(i_vec)
                    idx64 = _cutlass.Int64(idx32)
                    gate_off = (idx64 + _cutlass.Int64(row32) * _cutlass.Int64(i_vec)) << _cutlass.Int64(4)
                    gate_addr = pre_base + gate_off
                    up_addr = gate_addr + half_row_bytes
                    dout_addr = dout_base + (idx64 << _cutlass.Int64(4))
                    dgate_addr = dpre_base + gate_off
                    dup_addr = dgate_addr + half_row_bytes
                    if _cutlass.const_expr(self.is_swiglu):
                        _swiglu_bwd8_gmem(gate_addr, up_addr, dout_addr, dgate_addr, dup_addr)
                    else:
                        _geglu_bwd8_gmem(gate_addr, up_addr, dout_addr, dgate_addr, dup_addr)
            else:
                grid_thr64 = _cutlass.Int64(grid_ctas_i32) << _cutlass.Int64(8)
                gid64 = (_cutlass.Int64(bidx) << _cutlass.Int64(8)) + _cutlass.Int64(tidx)
                tot64 = _cutlass.Int64(total_vecs)
                n_it64 = _cutlass.Int64(0)
                if gid64 < tot64:
                    n_it64 = (tot64 - gid64 + grid_thr64 - _cutlass.Int64(1)) // grid_thr64
                for it64 in _cutlass.range(0, n_it64):
                    idx64 = gid64 + it64 * grid_thr64
                    if _cutlass.const_expr(i_vec_is_pow2):
                        row64 = idx64 >> _cutlass.Int64(i_vec_shift)
                    else:
                        row64 = idx64 // _cutlass.Int64(i_vec)
                    gate_off = (idx64 + row64 * _cutlass.Int64(i_vec)) << _cutlass.Int64(4)
                    gate_addr = pre_base + gate_off
                    up_addr = gate_addr + half_row_bytes
                    dout_addr = dout_base + (idx64 << _cutlass.Int64(4))
                    dgate_addr = dpre_base + gate_off
                    dup_addr = dgate_addr + half_row_bytes
                    if _cutlass.const_expr(self.is_swiglu):
                        _swiglu_bwd8_gmem(gate_addr, up_addr, dout_addr, dgate_addr, dup_addr)
                    else:
                        _geglu_bwd8_gmem(gate_addr, up_addr, dout_addr, dgate_addr, dup_addr)

        @_cute.jit
        def __call__(self, stream: _cuda_drv.CUstream, mPre: _cute.Tensor, mDout: _cute.Tensor, mDpre: _cute.Tensor):
            i_vec = mDout.shape[1] // 8
            total_vecs = mDout.shape[0] * i_vec
            grid_x = (total_vecs + 255) // 256
            if grid_x > self.max_grid_ctas:
                grid_x = self.max_grid_ctas
            if grid_x < 1:
                grid_x = 1
            self.kernel(mPre, mDout, mDpre, _cutlass.Int32(grid_x)).launch(
                grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream
            )

    class CuteGatedActMaskedBwdKernel:
        """Persistent 128-bit Blackwell CuTe SwiGLU/GeGLU backward skipping unassigned tail reads."""

        def __init__(self, *, fuse_act: str, num_sms: int = 148):
            if fuse_act not in ("swiglu", "geglu"):
                raise ValueError(f"Unsupported gated act backward: {fuse_act!r}")
            self.is_swiglu = fuse_act == "swiglu"
            self.max_grid_ctas = max(1, int(num_sms) * 8)

        @_cute.kernel
        def kernel(
            self,
            mPre: _cute.Tensor,
            mDout: _cute.Tensor,
            mGroupSizes: _cute.Tensor,
            mDpre: _cute.Tensor,
            grid_ctas_i32: _cutlass.Int32,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()
            m_rows = mDout.shape[0]
            i_cols = mDout.shape[1]
            i_vec = i_cols // 8
            total_vecs = m_rows * i_vec
            i_vec_is_pow2 = isinstance(i_vec, int) and (i_vec & (i_vec - 1)) == 0
            i_vec_shift = i_vec.bit_length() - 1 if i_vec_is_pow2 else 0
            fits_i32 = isinstance(total_vecs, int) and total_vecs < (1 << 30)

            smem = _cu_utils.SmemAllocator()
            s_red = smem.allocate_tensor(_cutlass.Int64, _cute.make_layout((256,)), byte_alignment=16)
            num_e = mGroupSizes.shape[0]
            num_e_i32 = _cutlass.Int32(num_e)
            loc_sum = _cutlass.Int64(0)
            e_iters = (num_e_i32 + _cutlass.Int32(255)) >> _cutlass.Int32(8)
            for e_it in _cutlass.range(0, e_iters):
                e_idx = (e_it << _cutlass.Int32(8)) + tidx
                if e_idx < num_e_i32:
                    gv = mGroupSizes[e_idx]
                    if gv > _cutlass.Int32(0):
                        loc_sum = loc_sum + _cutlass.Int64(gv)
            s_red[tidx] = loc_sum
            _cute.arch.sync_threads()
            for s_step in _cutlass.range_constexpr(8):
                stride = 128 >> s_step
                if tidx < _cutlass.Int32(stride):
                    s_red[tidx] = s_red[tidx] + s_red[tidx + _cutlass.Int32(stride)]
                _cute.arch.sync_threads()
            tot_assigned_64 = s_red[0]
            m_rows_64 = _cutlass.Int64(m_rows)
            if tot_assigned_64 > m_rows_64:
                tot_assigned_64 = m_rows_64

            pre_base = _cutlass.Int64(mPre.iterator.toint())
            dout_base = _cutlass.Int64(mDout.iterator.toint())
            dpre_base = _cutlass.Int64(mDpre.iterator.toint())
            half_row_bytes = _cutlass.Int64(i_vec * 16)

            if _cutlass.const_expr(fits_i32):
                grid_thr32 = grid_ctas_i32 << _cutlass.Int32(8)
                gid32 = (bidx << _cutlass.Int32(8)) + tidx
                tot32 = _cutlass.Int32(total_vecs)
                act32 = _cutlass.Int32(tot_assigned_64) * _cutlass.Int32(i_vec)
                n_act32 = _cutlass.Int32(0)
                if gid32 < act32:
                    n_act32 = (act32 - gid32 + grid_thr32 - _cutlass.Int32(1)) // grid_thr32
                for it_a in _cutlass.range(0, n_act32):
                    idx32 = gid32 + it_a * grid_thr32
                    if _cutlass.const_expr(i_vec_is_pow2):
                        row32 = idx32 >> _cutlass.Int32(i_vec_shift)
                    else:
                        row32 = idx32 // _cutlass.Int32(i_vec)
                    idx64 = _cutlass.Int64(idx32)
                    gate_off = (idx64 + _cutlass.Int64(row32) * _cutlass.Int64(i_vec)) << _cutlass.Int64(4)
                    gate_addr = pre_base + gate_off
                    up_addr = gate_addr + half_row_bytes
                    dout_addr = dout_base + (idx64 << _cutlass.Int64(4))
                    dgate_addr = dpre_base + gate_off
                    dup_addr = dgate_addr + half_row_bytes
                    if _cutlass.const_expr(self.is_swiglu):
                        _swiglu_bwd8_gmem(gate_addr, up_addr, dout_addr, dgate_addr, dup_addr)
                    else:
                        _geglu_bwd8_gmem(gate_addr, up_addr, dout_addr, dgate_addr, dup_addr)

                tail32 = tot32 - act32
                if tail32 > _cutlass.Int32(0):
                    n_tail32 = _cutlass.Int32(0)
                    if gid32 < tail32:
                        n_tail32 = (tail32 - gid32 + grid_thr32 - _cutlass.Int32(1)) // grid_thr32
                    for it_t in _cutlass.range(0, n_tail32):
                        t_idx32 = act32 + gid32 + it_t * grid_thr32
                        if _cutlass.const_expr(i_vec_is_pow2):
                            t_row32 = t_idx32 >> _cutlass.Int32(i_vec_shift)
                        else:
                            t_row32 = t_idx32 // _cutlass.Int32(i_vec)
                        t_idx64 = _cutlass.Int64(t_idx32)
                        t_off = (t_idx64 + _cutlass.Int64(t_row32) * _cutlass.Int64(i_vec)) << _cutlass.Int64(4)
                        _stg128_zero(dpre_base + t_off)
                        _stg128_zero(dpre_base + t_off + half_row_bytes)
            else:
                grid_thr64 = _cutlass.Int64(grid_ctas_i32) << _cutlass.Int64(8)
                gid64 = (_cutlass.Int64(bidx) << _cutlass.Int64(8)) + _cutlass.Int64(tidx)
                tot64 = _cutlass.Int64(total_vecs)
                act64 = tot_assigned_64 * _cutlass.Int64(i_vec)
                n_act64 = _cutlass.Int64(0)
                if gid64 < act64:
                    n_act64 = (act64 - gid64 + grid_thr64 - _cutlass.Int64(1)) // grid_thr64
                for it_a in _cutlass.range(0, n_act64):
                    idx64 = gid64 + it_a * grid_thr64
                    if _cutlass.const_expr(i_vec_is_pow2):
                        row64 = idx64 >> _cutlass.Int64(i_vec_shift)
                    else:
                        row64 = idx64 // _cutlass.Int64(i_vec)
                    gate_off = (idx64 + row64 * _cutlass.Int64(i_vec)) << _cutlass.Int64(4)
                    gate_addr = pre_base + gate_off
                    up_addr = gate_addr + half_row_bytes
                    dout_addr = dout_base + (idx64 << _cutlass.Int64(4))
                    dgate_addr = dpre_base + gate_off
                    dup_addr = dgate_addr + half_row_bytes
                    if _cutlass.const_expr(self.is_swiglu):
                        _swiglu_bwd8_gmem(gate_addr, up_addr, dout_addr, dgate_addr, dup_addr)
                    else:
                        _geglu_bwd8_gmem(gate_addr, up_addr, dout_addr, dgate_addr, dup_addr)

                tail64 = tot64 - act64
                if tail64 > _cutlass.Int64(0):
                    n_tail64 = _cutlass.Int64(0)
                    if gid64 < tail64:
                        n_tail64 = (tail64 - gid64 + grid_thr64 - _cutlass.Int64(1)) // grid_thr64
                    for it_t in _cutlass.range(0, n_tail64):
                        t_idx64 = act64 + gid64 + it_t * grid_thr64
                        if _cutlass.const_expr(i_vec_is_pow2):
                            t_row64 = t_idx64 >> _cutlass.Int64(i_vec_shift)
                        else:
                            t_row64 = t_idx64 // _cutlass.Int64(i_vec)
                        t_off = (t_idx64 + t_row64 * _cutlass.Int64(i_vec)) << _cutlass.Int64(4)
                        _stg128_zero(dpre_base + t_off)
                        _stg128_zero(dpre_base + t_off + half_row_bytes)

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mPre: _cute.Tensor,
            mDout: _cute.Tensor,
            mGroupSizes: _cute.Tensor,
            mDpre: _cute.Tensor,
        ):
            i_vec = mDout.shape[1] // 8
            total_vecs = mDout.shape[0] * i_vec
            grid_x = (total_vecs + 255) // 256
            if grid_x > self.max_grid_ctas:
                grid_x = self.max_grid_ctas
            if grid_x < 1:
                grid_x = 1
            self.kernel(mPre, mDout, mGroupSizes, mDpre, _cutlass.Int32(grid_x)).launch(
                grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream
            )
else:  # pragma: no cover
    CuteGmmFwdKernel = None
    CuteGmmDrhsKernel = None
    CuteGatedActFwdKernel = None
    CuteGatedActMaskedFwdKernel = None
    CuteGatedActBwdKernel = None
    CuteGatedActMaskedBwdKernel = None


__all__ = (
    "CuteGatedActBwdKernel",
    "CuteGatedActFwdKernel",
    "CuteGatedActMaskedBwdKernel",
    "CuteGatedActMaskedFwdKernel",
    "CuteGmmDrhsKernel",
    "CuteGmmFwdKernel",
    "_build_cute_gmm_ffi_call",
    "_get_num_sms",
    "_get_nvidia_compute_capability",
    "_get_persistent_num_sms",
    "_normalize_cute_fuse_act",
    "has_blackwell_cute_gmm_support",
    "is_cute_grouped_matmul_eligible",
)
