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

"""Shared Blackwell SM100/SM103 CUTLASS CuTe DSL helpers and PTX primitives for QSA block top-k.

Note:
    Intentionally omits ``from __future__ import annotations`` so CuTe DSL
    ``@cute.struct``, ``@cute.jit``, and ``@cute.kernel`` inspect live type
    objects at decoration and compilation time.
"""

import functools
import hashlib
import os
import threading

os.environ.setdefault("CUTE_DSL_ENABLE_TVM_FFI", "1")

import jax
import jax.numpy as jnp
import numpy as np

from ....callib._cute_ffi import preinit_cute_tvm_ffi_cuda_library

_TOPK_CUTE_CACHE_LOCK = threading.Lock()
_TOPK_CUTE_COMPILED_CACHE = {}
_TOPK_CUTE_REGISTERED_TARGETS = set()
_TOPK_CUTE_KEEP_ALIVE = {}

try:
    import cuda.bindings.driver as _cuda_drv
    import cutlass as _cutlass
    import cutlass.cute as _cute
    import cutlass.pipeline as _cu_pipe
    import cutlass.utils as _cu_utils
    import jax_tvm_ffi as _jax_tvm_ffi
    from cutlass._mlir import ir as _mlir_ir
    from cutlass._mlir.dialects import llvm as _mlir_llvm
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
    _tcgen05 = None
    _dsl_user_op = None
    _sm100_utils = None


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
def has_blackwell_cute_qsa_topk_support():
    """Return True when Blackwell SM100/SM103 CuTe DSL QSA top-k kernels are available."""
    if not _HAS_CUTLASS_SM100:
        return False
    cc = _get_nvidia_compute_capability()
    return cc is not None and 100 <= cc < 120


def _require_cutlass_sm100():
    if not _HAS_CUTLASS_SM100:
        raise RuntimeError(
            f"Blackwell CUTLASS CuTe DSL (tcgen05 + blackwell_helpers + jax_tvm_ffi) required: {_CUTLASS_IMPORT_ERR!r}"
        )


def _dtype_to_cutlass(dtype):
    dt = np.dtype(dtype)
    if dt == np.dtype(jnp.bfloat16):
        return _cutlass.BFloat16
    mapping = {
        np.dtype(np.float16): _cutlass.Float16,
        np.dtype(np.float32): _cutlass.Float32,
        np.dtype(np.int16): _cutlass.Int16,
        np.dtype(np.int32): _cutlass.Int32,
        np.dtype(np.uint32): _cutlass.Uint32,
        np.dtype(np.int64): _cutlass.Int64,
    }
    if dt not in mapping:
        raise TypeError(f"Unsupported CuTe QSA top-k dtype: {dt}")
    return mapping[dt]


def _dtype_kind(dtype) -> int:
    """Return 0 for float32, 1 for bfloat16, 2 for float16."""
    dt = jnp.dtype(dtype)
    if dt == jnp.dtype(jnp.float32):
        return 0
    if dt == jnp.dtype(jnp.bfloat16):
        return 1
    if dt == jnp.dtype(jnp.float16):
        return 2
    raise ValueError(f"Unsupported CuTe QSA top-k floating dtype: {dt!r}")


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
    with _TOPK_CUTE_CACHE_LOCK:
        if target_name in _TOPK_CUTE_REGISTERED_TARGETS:
            return
        preinited = preinit_cute_tvm_ffi_cuda_library(compiled)
        last_err = None
        for platform in ("gpu", "cuda", "CUDA", None):
            kwargs = {"allow_cuda_graph": True}
            if platform is not None:
                kwargs["platform"] = platform
            try:
                _jax_tvm_ffi.register_ffi_target(target_name, preinited, **kwargs)
                _TOPK_CUTE_KEEP_ALIVE[target_name] = preinited
                _TOPK_CUTE_REGISTERED_TARGETS.add(target_name)
                return
            except TypeError:
                kwargs.pop("allow_cuda_graph", None)
                try:
                    _jax_tvm_ffi.register_ffi_target(target_name, preinited, **kwargs)
                    _TOPK_CUTE_KEEP_ALIVE[target_name] = preinited
                    _TOPK_CUTE_REGISTERED_TARGETS.add(target_name)
                    return
                except Exception as exc:
                    last_err = exc
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"Failed to register CuTe QSA top-k TVM-FFI target {target_name}: {last_err!r}") from last_err


def _build_cute_topk_ffi_call(
    kernel_obj,
    *,
    in_specs,
    out_specs,
    tag,
    compile_options="--enable-tvm-ffi",
    input_output_aliases=None,
):
    """Compile and cache a concrete-shape CuTe QSA top-k TVM-FFI target returning a JAX FFI callable."""
    _require_cutlass_sm100()
    in_sd = tuple(jax.ShapeDtypeStruct(tuple(int(d) for d in s.shape), s.dtype) for s in in_specs)
    out_sd = tuple(jax.ShapeDtypeStruct(tuple(int(d) for d in s.shape), s.dtype) for s in out_specs)
    alias_map = dict(input_output_aliases or {})
    alias_key = tuple(sorted(alias_map.items()))
    cache_key = (
        tag,
        tuple((s.shape, str(s.dtype)) for s in in_sd),
        tuple((s.shape, str(s.dtype)) for s in out_sd),
        compile_options,
        alias_key,
    )

    with _TOPK_CUTE_CACHE_LOCK:
        cached = _TOPK_CUTE_COMPILED_CACHE.get(cache_key)

    if cached is None:
        fake_stream = _cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        in_fake = [_make_fake_tensor(s.shape, s.dtype, assumed_align=16) for s in in_sd]
        out_fake = [_make_fake_tensor(s.shape, s.dtype, assumed_align=16) for s in out_sd]
        compiled = _cute.compile(kernel_obj, fake_stream, *in_fake, *out_fake, options=compile_options)
        digest = hashlib.sha256(repr(cache_key).encode("utf-8")).hexdigest()[:24]
        target_name = f"ejkernel_cute_qsa_topk_{tag}_{digest}"
        _register_tvm_ffi_target(target_name, compiled)
        with _TOPK_CUTE_CACHE_LOCK:
            _TOPK_CUTE_COMPILED_CACHE[cache_key] = (target_name, compiled)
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


def _resolve_reg_alloc_fns():
    inc = getattr(_cute.arch, "setmaxregister_increase", None) or getattr(_cute.arch, "warpgroup_reg_alloc", None)
    dec = getattr(_cute.arch, "setmaxregister_decrease", None) or getattr(_cute.arch, "warpgroup_reg_dealloc", None)
    return inc, dec


def _make_mma_op_f16_bf16(elem_dtype, mma_tiler_mn, cta_group, a_source, a_major, b_major):
    if _sm100_utils is not None and hasattr(_sm100_utils, "make_trivial_tiled_mma"):
        return _sm100_utils.make_trivial_tiled_mma(
            elem_dtype,
            elem_dtype,
            a_major,
            b_major,
            _cutlass.Float32,
            cta_group,
            mma_tiler_mn,
            a_source,
        )
    op = _tcgen05.MmaF16BF16Op(
        elem_dtype,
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


if _HAS_CUTLASS_SM100:
    _REG_INC, _REG_DEC = _resolve_reg_alloc_fns()
    _MAJOR_MODE = _operand_major_mode()

    # -------------------------------------------------------------------------
    # Memory transfer & Ozaki BF16 split PTX primitives
    # -------------------------------------------------------------------------

    @_dsl_user_op
    def _ldg_4x128_nc_sts128(
        g_base_i64: _cutlass.Int64,
        g_row_stride_i64: _cutlass.Int64,
        s0_base_u32: _cutlass.Uint32,
        s_row_stride_u32: _cutlass.Uint32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                g_base_i64.ir_value(loc=loc, ip=ip),
                g_row_stride_i64.ir_value(loc=loc, ip=ip),
                s0_base_u32.ir_value(loc=loc, ip=ip),
                s_row_stride_u32.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .u64 g1, g2, g3;\n"
            "  .reg .u32 s1, s2, s3;\n"
            "  .reg .u32 a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3;\n"
            "  add.u64 g1, $0, $1;\n"
            "  add.u64 g2, g1, $1;\n"
            "  add.u64 g3, g2, $1;\n"
            "  ld.global.nc.v4.u32 {a0, a1, a2, a3}, [$0];\n"
            "  ld.global.nc.v4.u32 {b0, b1, b2, b3}, [g1];\n"
            "  ld.global.nc.v4.u32 {c0, c1, c2, c3}, [g2];\n"
            "  ld.global.nc.v4.u32 {d0, d1, d2, d3}, [g3];\n"
            "  add.u32 s1, $2, $3;\n"
            "  add.u32 s2, s1, $3;\n"
            "  add.u32 s3, s2, $3;\n"
            "  st.shared::cta.v4.u32 [$2], {a0, a1, a2, a3};\n"
            "  st.shared::cta.v4.u32 [s1], {b0, b1, b2, b3};\n"
            "  st.shared::cta.v4.u32 [s2], {c0, c1, c2, c3};\n"
            "  st.shared::cta.v4.u32 [s3], {d0, d1, d2, d3};\n"
            "}",
            "l,l,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _ldg_4x256_f32_split_bf16_sts128(
        g_base_i64: _cutlass.Int64,
        g_row_stride_i64: _cutlass.Int64,
        s0_base_u32: _cutlass.Uint32,
        s1_base_u32: _cutlass.Uint32,
        s_row_stride_u32: _cutlass.Uint32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                g_base_i64.ir_value(loc=loc, ip=ip),
                g_row_stride_i64.ir_value(loc=loc, ip=ip),
                s0_base_u32.ir_value(loc=loc, ip=ip),
                s1_base_u32.ir_value(loc=loc, ip=ip),
                s_row_stride_u32.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .u64 g1, g2, g3;\n"
            "  .reg .u32 s0_1, s0_2, s0_3, s1_1, s1_2, s1_3;\n"
            "  .reg .f32 a0, a1, a2, a3, a4, a5, a6, a7;\n"
            "  .reg .f32 b0, b1, b2, b3, b4, b5, b6, b7;\n"
            "  .reg .f32 c0, c1, c2, c3, c4, c5, c6, c7;\n"
            "  .reg .f32 d0, d1, d2, d3, d4, d5, d6, d7;\n"
            "  .reg .f32 t0, t1, r0, r1;\n"
            "  .reg .b32 h0, h1, h2, h3, l0, l1, l2, l3, u0, u1;\n"
            "  add.u64 g1, $0, $1;\n"
            "  add.u64 g2, g1, $1;\n"
            "  add.u64 g3, g2, $1;\n"
            "  ld.global.nc.v4.f32 {a0, a1, a2, a3}, [$0];\n"
            "  ld.global.nc.v4.f32 {a4, a5, a6, a7}, [$0 + 16];\n"
            "  ld.global.nc.v4.f32 {b0, b1, b2, b3}, [g1];\n"
            "  ld.global.nc.v4.f32 {b4, b5, b6, b7}, [g1 + 16];\n"
            "  ld.global.nc.v4.f32 {c0, c1, c2, c3}, [g2];\n"
            "  ld.global.nc.v4.f32 {c4, c5, c6, c7}, [g2 + 16];\n"
            "  ld.global.nc.v4.f32 {d0, d1, d2, d3}, [g3];\n"
            "  ld.global.nc.v4.f32 {d4, d5, d6, d7}, [g3 + 16];\n"
            "  add.u32 s0_1, $2, $4; add.u32 s0_2, s0_1, $4; add.u32 s0_3, s0_2, $4;\n"
            "  add.u32 s1_1, $3, $4; add.u32 s1_2, s1_1, $4; add.u32 s1_3, s1_2, $4;\n"
            "  cvt.rn.bf16x2.f32 h0, a1, a0;\n"
            "  shl.b32 u0, h0, 16; and.b32 u1, h0, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, a0, t0; sub.f32 r1, a1, t1; cvt.rn.bf16x2.f32 l0, r1, r0;\n"
            "  cvt.rn.bf16x2.f32 h1, a3, a2;\n"
            "  shl.b32 u0, h1, 16; and.b32 u1, h1, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, a2, t0; sub.f32 r1, a3, t1; cvt.rn.bf16x2.f32 l1, r1, r0;\n"
            "  cvt.rn.bf16x2.f32 h2, a5, a4;\n"
            "  shl.b32 u0, h2, 16; and.b32 u1, h2, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, a4, t0; sub.f32 r1, a5, t1; cvt.rn.bf16x2.f32 l2, r1, r0;\n"
            "  cvt.rn.bf16x2.f32 h3, a7, a6;\n"
            "  shl.b32 u0, h3, 16; and.b32 u1, h3, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, a6, t0; sub.f32 r1, a7, t1; cvt.rn.bf16x2.f32 l3, r1, r0;\n"
            "  st.shared::cta.v4.u32 [$2], {h0, h1, h2, h3};\n"
            "  st.shared::cta.v4.u32 [$3], {l0, l1, l2, l3};\n"
            "  cvt.rn.bf16x2.f32 h0, b1, b0;\n"
            "  shl.b32 u0, h0, 16; and.b32 u1, h0, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, b0, t0; sub.f32 r1, b1, t1; cvt.rn.bf16x2.f32 l0, r1, r0;\n"
            "  cvt.rn.bf16x2.f32 h1, b3, b2;\n"
            "  shl.b32 u0, h1, 16; and.b32 u1, h1, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, b2, t0; sub.f32 r1, b3, t1; cvt.rn.bf16x2.f32 l1, r1, r0;\n"
            "  cvt.rn.bf16x2.f32 h2, b5, b4;\n"
            "  shl.b32 u0, h2, 16; and.b32 u1, h2, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, b4, t0; sub.f32 r1, b5, t1; cvt.rn.bf16x2.f32 l2, r1, r0;\n"
            "  cvt.rn.bf16x2.f32 h3, b7, b6;\n"
            "  shl.b32 u0, h3, 16; and.b32 u1, h3, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, b6, t0; sub.f32 r1, b7, t1; cvt.rn.bf16x2.f32 l3, r1, r0;\n"
            "  st.shared::cta.v4.u32 [s0_1], {h0, h1, h2, h3};\n"
            "  st.shared::cta.v4.u32 [s1_1], {l0, l1, l2, l3};\n"
            "  cvt.rn.bf16x2.f32 h0, c1, c0;\n"
            "  shl.b32 u0, h0, 16; and.b32 u1, h0, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, c0, t0; sub.f32 r1, c1, t1; cvt.rn.bf16x2.f32 l0, r1, r0;\n"
            "  cvt.rn.bf16x2.f32 h1, c3, c2;\n"
            "  shl.b32 u0, h1, 16; and.b32 u1, h1, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, c2, t0; sub.f32 r1, c3, t1; cvt.rn.bf16x2.f32 l1, r1, r0;\n"
            "  cvt.rn.bf16x2.f32 h2, c5, c4;\n"
            "  shl.b32 u0, h2, 16; and.b32 u1, h2, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, c4, t0; sub.f32 r1, c5, t1; cvt.rn.bf16x2.f32 l2, r1, r0;\n"
            "  cvt.rn.bf16x2.f32 h3, c7, c6;\n"
            "  shl.b32 u0, h3, 16; and.b32 u1, h3, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, c6, t0; sub.f32 r1, c7, t1; cvt.rn.bf16x2.f32 l3, r1, r0;\n"
            "  st.shared::cta.v4.u32 [s0_2], {h0, h1, h2, h3};\n"
            "  st.shared::cta.v4.u32 [s1_2], {l0, l1, l2, l3};\n"
            "  cvt.rn.bf16x2.f32 h0, d1, d0;\n"
            "  shl.b32 u0, h0, 16; and.b32 u1, h0, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, d0, t0; sub.f32 r1, d1, t1; cvt.rn.bf16x2.f32 l0, r1, r0;\n"
            "  cvt.rn.bf16x2.f32 h1, d3, d2;\n"
            "  shl.b32 u0, h1, 16; and.b32 u1, h1, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, d2, t0; sub.f32 r1, d3, t1; cvt.rn.bf16x2.f32 l1, r1, r0;\n"
            "  cvt.rn.bf16x2.f32 h2, d5, d4;\n"
            "  shl.b32 u0, h2, 16; and.b32 u1, h2, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, d4, t0; sub.f32 r1, d5, t1; cvt.rn.bf16x2.f32 l2, r1, r0;\n"
            "  cvt.rn.bf16x2.f32 h3, d7, d6;\n"
            "  shl.b32 u0, h3, 16; and.b32 u1, h3, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, d6, t0; sub.f32 r1, d7, t1; cvt.rn.bf16x2.f32 l3, r1, r0;\n"
            "  st.shared::cta.v4.u32 [s0_3], {h0, h1, h2, h3};\n"
            "  st.shared::cta.v4.u32 [s1_3], {l0, l1, l2, l3};\n"
            "}",
            "l,l,r,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _ldg128_nc_sts128(g_addr_i64: _cutlass.Int64, s_addr_u32: _cutlass.Uint32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [g_addr_i64.ir_value(loc=loc, ip=ip), s_addr_u32.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .u32 v0, v1, v2, v3;\n"
            "  ld.global.nc.v4.u32 {v0, v1, v2, v3}, [$0];\n"
            "  st.shared::cta.v4.u32 [$1], {v0, v1, v2, v3};\n"
            "}",
            "l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _ldg256_f32_split_bf16_sts128(
        g_addr0_i64: _cutlass.Int64,
        g_addr1_i64: _cutlass.Int64,
        s0_addr_u32: _cutlass.Uint32,
        s1_addr_u32: _cutlass.Uint32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                g_addr0_i64.ir_value(loc=loc, ip=ip),
                g_addr1_i64.ir_value(loc=loc, ip=ip),
                s0_addr_u32.ir_value(loc=loc, ip=ip),
                s1_addr_u32.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7, t0, t1, r0, r1;\n"
            "  .reg .b32 h0, h1, h2, h3, l0, l1, l2, l3, u0, u1;\n"
            "  ld.global.nc.v4.f32 {f0, f1, f2, f3}, [$0];\n"
            "  ld.global.nc.v4.f32 {f4, f5, f6, f7}, [$1];\n"
            "  cvt.rn.bf16x2.f32 h0, f1, f0;\n"
            "  shl.b32 u0, h0, 16; and.b32 u1, h0, 0xffff0000;\n"
            "  mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, f0, t0; sub.f32 r1, f1, t1;\n"
            "  cvt.rn.bf16x2.f32 l0, r1, r0;\n"
            "  cvt.rn.bf16x2.f32 h1, f3, f2;\n"
            "  shl.b32 u0, h1, 16; and.b32 u1, h1, 0xffff0000;\n"
            "  mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, f2, t0; sub.f32 r1, f3, t1;\n"
            "  cvt.rn.bf16x2.f32 l1, r1, r0;\n"
            "  cvt.rn.bf16x2.f32 h2, f5, f4;\n"
            "  shl.b32 u0, h2, 16; and.b32 u1, h2, 0xffff0000;\n"
            "  mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, f4, t0; sub.f32 r1, f5, t1;\n"
            "  cvt.rn.bf16x2.f32 l2, r1, r0;\n"
            "  cvt.rn.bf16x2.f32 h3, f7, f6;\n"
            "  shl.b32 u0, h3, 16; and.b32 u1, h3, 0xffff0000;\n"
            "  mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, f6, t0; sub.f32 r1, f7, t1;\n"
            "  cvt.rn.bf16x2.f32 l3, r1, r0;\n"
            "  st.shared::cta.v4.u32 [$2], {h0, h1, h2, h3};\n"
            "  st.shared::cta.v4.u32 [$3], {l0, l1, l2, l3};\n"
            "}",
            "l,l,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _ldg128_f16_split_bf16_sts128(
        g_addr_i64: _cutlass.Int64,
        s0_addr_u32: _cutlass.Uint32,
        s1_addr_u32: _cutlass.Uint32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                g_addr_i64.ir_value(loc=loc, ip=ip),
                s0_addr_u32.ir_value(loc=loc, ip=ip),
                s1_addr_u32.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .b32 p0, p1, p2, p3, h0, h1, h2, h3, l0, l1, l2, l3, u0, u1;\n"
            "  .reg .b16 x0, x1;\n"
            "  .reg .f32 f0, f1, t0, t1, r0, r1;\n"
            "  ld.global.nc.v4.b32 {p0, p1, p2, p3}, [$0];\n"
            "  mov.b32 {x0, x1}, p0; cvt.f32.f16 f0, x0; cvt.f32.f16 f1, x1;\n"
            "  cvt.rn.bf16x2.f32 h0, f1, f0;\n"
            "  shl.b32 u0, h0, 16; and.b32 u1, h0, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, f0, t0; sub.f32 r1, f1, t1; cvt.rn.bf16x2.f32 l0, r1, r0;\n"
            "  mov.b32 {x0, x1}, p1; cvt.f32.f16 f0, x0; cvt.f32.f16 f1, x1;\n"
            "  cvt.rn.bf16x2.f32 h1, f1, f0;\n"
            "  shl.b32 u0, h1, 16; and.b32 u1, h1, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, f0, t0; sub.f32 r1, f1, t1; cvt.rn.bf16x2.f32 l1, r1, r0;\n"
            "  mov.b32 {x0, x1}, p2; cvt.f32.f16 f0, x0; cvt.f32.f16 f1, x1;\n"
            "  cvt.rn.bf16x2.f32 h2, f1, f0;\n"
            "  shl.b32 u0, h2, 16; and.b32 u1, h2, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, f0, t0; sub.f32 r1, f1, t1; cvt.rn.bf16x2.f32 l2, r1, r0;\n"
            "  mov.b32 {x0, x1}, p3; cvt.f32.f16 f0, x0; cvt.f32.f16 f1, x1;\n"
            "  cvt.rn.bf16x2.f32 h3, f1, f0;\n"
            "  shl.b32 u0, h3, 16; and.b32 u1, h3, 0xffff0000; mov.b32 t0, u0; mov.b32 t1, u1;\n"
            "  sub.f32 r0, f0, t0; sub.f32 r1, f1, t1; cvt.rn.bf16x2.f32 l3, r1, r0;\n"
            "  st.shared::cta.v4.u32 [$1], {h0, h1, h2, h3};\n"
            "  st.shared::cta.v4.u32 [$2], {l0, l1, l2, l3};\n"
            "}",
            "l,r,r,~{memory}",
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
    def _lds128_stg128_cs(s_addr_u32: _cutlass.Uint32, g_addr_i64: _cutlass.Int64, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [s_addr_u32.ir_value(loc=loc, ip=ip), g_addr_i64.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .u32 v0, v1, v2, v3;\n"
            "  ld.shared::cta.v4.u32 {v0, v1, v2, v3}, [$0];\n"
            "  st.global.cs.v4.u32 [$1], {v0, v1, v2, v3};\n"
            "}",
            "r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _stg128_i32_fill(g_addr_i64: _cutlass.Int64, val_i32: _cutlass.Int32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [g_addr_i64.ir_value(loc=loc, ip=ip), val_i32.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .u32 v;\n  mov.u32 v, $1;\n  st.global.v4.u32 [$0], {v, v, v, v};\n}",
            "l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _st_shared_u32(s_addr_u32: _cutlass.Uint32, val_u32: _cutlass.Uint32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [s_addr_u32.ir_value(loc=loc, ip=ip), val_u32.ir_value(loc=loc, ip=ip)],
            "st.shared::cta.u32 [$0], $1;",
            "r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _ld_shared_u32(s_addr_u32: _cutlass.Uint32, *, loc=None, ip=None) -> _cutlass.Uint32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [s_addr_u32.ir_value(loc=loc, ip=ip)],
            "ld.shared::cta.u32 $0, [$1];",
            "=r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Uint32(getattr(res, "res", res))

    @_dsl_user_op
    def _st_shared_v4_f32(
        s_addr_u32: _cutlass.Uint32,
        f0: _cutlass.Float32,
        f1: _cutlass.Float32,
        f2: _cutlass.Float32,
        f3: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                s_addr_u32.ir_value(loc=loc, ip=ip),
                f0.ir_value(loc=loc, ip=ip),
                f1.ir_value(loc=loc, ip=ip),
                f2.ir_value(loc=loc, ip=ip),
                f3.ir_value(loc=loc, ip=ip),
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
    def _st_global_u32(g_addr_i64: _cutlass.Int64, val_u32: _cutlass.Uint32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [g_addr_i64.ir_value(loc=loc, ip=ip), val_u32.ir_value(loc=loc, ip=ip)],
            "st.global.u32 [$0], $1;",
            "l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _ld_global_u32(g_addr_i64: _cutlass.Int64, *, loc=None, ip=None) -> _cutlass.Uint32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [g_addr_i64.ir_value(loc=loc, ip=ip)],
            "ld.global.cs.u32 $0, [$1];",
            "=r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Uint32(getattr(res, "res", res))

    # -------------------------------------------------------------------------
    # Bijective IEEE float32 <-> sortable uint32 key encoding / decoding
    # -------------------------------------------------------------------------

    @_dsl_user_op
    def _encode_score_key_u32(
        sf_f32: _cutlass.Float32, open_ok_i32: _cutlass.Int32, *, loc=None, ip=None
    ) -> _cutlass.Uint32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [sf_f32.ir_value(loc=loc, ip=ip), open_ok_i32.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .f32 _sf, _sfc;\n"
            "  .reg .u32 _u, _abs, _pos, _neg, _enc;\n"
            "  .reg .pred _pz, _pnnan, _pnninf, _pok, _pvalid, _pge;\n"
            "  mov.f32 _sf, $1;\n"
            "  setp.eq.f32 _pz, _sf, 0f00000000;\n"
            "  selp.f32 _sfc, 0f00000000, _sf, _pz;\n"
            "  mov.b32 _u, _sfc;\n"
            "  and.b32 _abs, _u, 0x7fffffff;\n"
            "  setp.le.u32 _pnnan, _abs, 0x7f800000;\n"
            "  setp.ne.u32 _pnninf, _u, 0xff800000;\n"
            "  setp.ne.s32 _pok, $2, 0;\n"
            "  and.pred _pvalid, _pnnan, _pnninf;\n"
            "  and.pred _pvalid, _pvalid, _pok;\n"
            "  setp.lt.u32 _pge, _u, 0x80000000;\n"
            "  or.b32 _pos, _u, 0x80000000;\n"
            "  xor.b32 _neg, _u, 0xffffffff;\n"
            "  selp.u32 _enc, _pos, _neg, _pge;\n"
            "  selp.u32 $0, _enc, 0, _pvalid;\n"
            "}",
            "=r,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Uint32(getattr(res, "res", res))

    @_dsl_user_op
    def _decode_score_key_f32(ukey_u32: _cutlass.Uint32, *, loc=None, ip=None) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [ukey_u32.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .u32 _pos, _neg, _raw;\n"
            "  .reg .pred _pge;\n"
            "  setp.ge.u32 _pge, $1, 0x80000000;\n"
            "  and.b32 _pos, $1, 0x7fffffff;\n"
            "  xor.b32 _neg, $1, 0xffffffff;\n"
            "  selp.u32 _raw, _pos, _neg, _pge;\n"
            "  mov.b32 $0, _raw;\n"
            "}",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    # -------------------------------------------------------------------------
    # Radix histogram & warp ballot / shuffle PTX primitives
    # -------------------------------------------------------------------------

    @_dsl_user_op
    def _red_shared_add1_u32(s_addr_u32: _cutlass.Uint32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [s_addr_u32.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .u32 _o;\n  mov.u32 _o, 1;\n  red.relaxed.cta.shared::cta.add.u32 [$0], _o;\n}",
            "r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _ldg128_cs_sts128_hist11_warp_agg_u32(
        g_addr_i64: _cutlass.Int64,
        s_keys_addr_u32: _cutlass.Uint32,
        s_hist_base_u32: _cutlass.Uint32,
        lane_id_u32: _cutlass.Uint32,
        in_bounds_i32: _cutlass.Int32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Int32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [
                g_addr_i64.ir_value(loc=loc, ip=ip),
                s_keys_addr_u32.ir_value(loc=loc, ip=ip),
                s_hist_base_u32.ir_value(loc=loc, ip=ip),
                lane_id_u32.ir_value(loc=loc, ip=ip),
                in_bounds_i32.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .u32 k0, k1, k2, k3, b, lz, lead, pcnt, addr, cnt;\n"
            "  .reg .b32 peers;\n"
            "  .reg .pred pin, pv, pl, pr;\n"
            "  mov.u32 cnt, 0;\n"
            "  mov.u32 k0, 0; mov.u32 k1, 0; mov.u32 k2, 0; mov.u32 k3, 0;\n"
            "  setp.ne.s32 pin, $5, 0;\n"
            "  @pin ld.global.cs.v4.u32 {k0, k1, k2, k3}, [$1];\n"
            "  @pin st.shared::cta.v4.u32 [$2], {k0, k1, k2, k3};\n"
            "  setp.ne.u32 pv, k0, 0;\n"
            "  @pv add.u32 cnt, cnt, 1;\n"
            "  shr.u32 b, k0, 21;\n"
            "  selp.u32 b, b, 0xffffffff, pv;\n"
            "  match.any.sync.b32 peers, b, 0xffffffff;\n"
            "  clz.b32 lz, peers;\n"
            "  sub.u32 lead, 31, lz;\n"
            "  setp.eq.u32 pl, $4, lead;\n"
            "  and.pred pr, pv, pl;\n"
            "  @pr popc.b32 pcnt, peers;\n"
            "  @pr mad.lo.u32 addr, b, 4, $3;\n"
            "  @pr red.relaxed.cta.shared::cta.add.u32 [addr], pcnt;\n"
            "  setp.ne.u32 pv, k1, 0;\n"
            "  @pv add.u32 cnt, cnt, 1;\n"
            "  shr.u32 b, k1, 21;\n"
            "  selp.u32 b, b, 0xffffffff, pv;\n"
            "  match.any.sync.b32 peers, b, 0xffffffff;\n"
            "  clz.b32 lz, peers;\n"
            "  sub.u32 lead, 31, lz;\n"
            "  setp.eq.u32 pl, $4, lead;\n"
            "  and.pred pr, pv, pl;\n"
            "  @pr popc.b32 pcnt, peers;\n"
            "  @pr mad.lo.u32 addr, b, 4, $3;\n"
            "  @pr red.relaxed.cta.shared::cta.add.u32 [addr], pcnt;\n"
            "  setp.ne.u32 pv, k2, 0;\n"
            "  @pv add.u32 cnt, cnt, 1;\n"
            "  shr.u32 b, k2, 21;\n"
            "  selp.u32 b, b, 0xffffffff, pv;\n"
            "  match.any.sync.b32 peers, b, 0xffffffff;\n"
            "  clz.b32 lz, peers;\n"
            "  sub.u32 lead, 31, lz;\n"
            "  setp.eq.u32 pl, $4, lead;\n"
            "  and.pred pr, pv, pl;\n"
            "  @pr popc.b32 pcnt, peers;\n"
            "  @pr mad.lo.u32 addr, b, 4, $3;\n"
            "  @pr red.relaxed.cta.shared::cta.add.u32 [addr], pcnt;\n"
            "  setp.ne.u32 pv, k3, 0;\n"
            "  @pv add.u32 cnt, cnt, 1;\n"
            "  shr.u32 b, k3, 21;\n"
            "  selp.u32 b, b, 0xffffffff, pv;\n"
            "  match.any.sync.b32 peers, b, 0xffffffff;\n"
            "  clz.b32 lz, peers;\n"
            "  sub.u32 lead, 31, lz;\n"
            "  setp.eq.u32 pl, $4, lead;\n"
            "  and.pred pr, pv, pl;\n"
            "  @pr popc.b32 pcnt, peers;\n"
            "  @pr mad.lo.u32 addr, b, 4, $3;\n"
            "  @pr red.relaxed.cta.shared::cta.add.u32 [addr], pcnt;\n"
            "  mov.u32 $0, cnt;\n"
            "}",
            "=r,l,r,r,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Int32(getattr(res, "res", res))

    @_dsl_user_op
    def _lds128_hist11_pass1(
        s_keys_addr_u32: _cutlass.Uint32,
        s_hist_base_u32: _cutlass.Uint32,
        pref0_u32: _cutlass.Uint32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                s_keys_addr_u32.ir_value(loc=loc, ip=ip),
                s_hist_base_u32.ir_value(loc=loc, ip=ip),
                pref0_u32.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .u32 k0, k1, k2, k3, hi, b, addr, one;\n"
            "  .reg .pred pz, pe, pm;\n"
            "  mov.u32 one, 1;\n"
            "  ld.shared::cta.v4.u32 {k0, k1, k2, k3}, [$0];\n"
            "  setp.ne.u32 pz, k0, 0; shr.u32 hi, k0, 21; setp.eq.u32 pe, hi, $2; and.pred pm, pz, pe;\n"
            "  @pm shr.u32 b, k0, 10; @pm and.b32 b, b, 2047; @pm mad.lo.u32 addr, b, 4, $1;\n"
            "  @pm red.relaxed.cta.shared::cta.add.u32 [addr], one;\n"
            "  setp.ne.u32 pz, k1, 0; shr.u32 hi, k1, 21; setp.eq.u32 pe, hi, $2; and.pred pm, pz, pe;\n"
            "  @pm shr.u32 b, k1, 10; @pm and.b32 b, b, 2047; @pm mad.lo.u32 addr, b, 4, $1;\n"
            "  @pm red.relaxed.cta.shared::cta.add.u32 [addr], one;\n"
            "  setp.ne.u32 pz, k2, 0; shr.u32 hi, k2, 21; setp.eq.u32 pe, hi, $2; and.pred pm, pz, pe;\n"
            "  @pm shr.u32 b, k2, 10; @pm and.b32 b, b, 2047; @pm mad.lo.u32 addr, b, 4, $1;\n"
            "  @pm red.relaxed.cta.shared::cta.add.u32 [addr], one;\n"
            "  setp.ne.u32 pz, k3, 0; shr.u32 hi, k3, 21; setp.eq.u32 pe, hi, $2; and.pred pm, pz, pe;\n"
            "  @pm shr.u32 b, k3, 10; @pm and.b32 b, b, 2047; @pm mad.lo.u32 addr, b, 4, $1;\n"
            "  @pm red.relaxed.cta.shared::cta.add.u32 [addr], one;\n"
            "}",
            "r,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _lds128_hist10_pass2(
        s_keys_addr_u32: _cutlass.Uint32,
        s_hist_base_u32: _cutlass.Uint32,
        pref1_u32: _cutlass.Uint32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                s_keys_addr_u32.ir_value(loc=loc, ip=ip),
                s_hist_base_u32.ir_value(loc=loc, ip=ip),
                pref1_u32.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .u32 k0, k1, k2, k3, hi, b, addr, one;\n"
            "  .reg .pred pz, pe, pm;\n"
            "  mov.u32 one, 1;\n"
            "  ld.shared::cta.v4.u32 {k0, k1, k2, k3}, [$0];\n"
            "  setp.ne.u32 pz, k0, 0; shr.u32 hi, k0, 10; setp.eq.u32 pe, hi, $2; and.pred pm, pz, pe;\n"
            "  @pm and.b32 b, k0, 1023; @pm mad.lo.u32 addr, b, 4, $1;\n"
            "  @pm red.relaxed.cta.shared::cta.add.u32 [addr], one;\n"
            "  setp.ne.u32 pz, k1, 0; shr.u32 hi, k1, 10; setp.eq.u32 pe, hi, $2; and.pred pm, pz, pe;\n"
            "  @pm and.b32 b, k1, 1023; @pm mad.lo.u32 addr, b, 4, $1;\n"
            "  @pm red.relaxed.cta.shared::cta.add.u32 [addr], one;\n"
            "  setp.ne.u32 pz, k2, 0; shr.u32 hi, k2, 10; setp.eq.u32 pe, hi, $2; and.pred pm, pz, pe;\n"
            "  @pm and.b32 b, k2, 1023; @pm mad.lo.u32 addr, b, 4, $1;\n"
            "  @pm red.relaxed.cta.shared::cta.add.u32 [addr], one;\n"
            "  setp.ne.u32 pz, k3, 0; shr.u32 hi, k3, 10; setp.eq.u32 pe, hi, $2; and.pred pm, pz, pe;\n"
            "  @pm and.b32 b, k3, 1023; @pm mad.lo.u32 addr, b, 4, $1;\n"
            "  @pm red.relaxed.cta.shared::cta.add.u32 [addr], one;\n"
            "}",
            "r,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _make_shfl_bfly_f32(xor_imm: int):
        asm_str = (
            "{\n"
            "  .reg .b32 _a, _d;\n"
            "  mov.b32 _a, $1;\n"
            f"  shfl.sync.bfly.b32 _d, _a, {xor_imm}, 31, 0xffffffff;\n"
            "  mov.b32 $0, _d;\n"
            "}"
        )

        @_dsl_user_op
        def _op(val: _cutlass.Float32, *, loc=None, ip=None) -> _cutlass.Float32:
            f32_ty = _mlir_ir.F32Type.get()
            res = _mlir_llvm.inline_asm(
                f32_ty,
                [val.ir_value(loc=loc, ip=ip)],
                asm_str,
                "=f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
            return _cutlass.Float32(getattr(res, "res", res))

        return _op

    def _make_shfl_bfly_i32(xor_imm: int):
        asm_str = f"shfl.sync.bfly.b32 $0, $1, {xor_imm}, 31, 0xffffffff;"

        @_dsl_user_op
        def _op(val: _cutlass.Int32, *, loc=None, ip=None) -> _cutlass.Int32:
            i32_ty = _mlir_ir.IntegerType.get_signless(32)
            res = _mlir_llvm.inline_asm(
                i32_ty,
                [val.ir_value(loc=loc, ip=ip)],
                asm_str,
                "=r,r",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
            return _cutlass.Int32(getattr(res, "res", res))

        return _op

    def _make_warp_scan_up_step(delta_imm: int):
        asm_str = (
            "{\n"
            "  .reg .u32 _v;\n"
            "  .reg .pred _p;\n"
            f"  shfl.sync.up.b32 _v|_p, $1, {delta_imm}, 0, 0xffffffff;\n"
            "  @_p add.u32 $0, $1, _v;\n"
            "  @!_p mov.u32 $0, $1;\n"
            "}"
        )

        @_dsl_user_op
        def _op(val: _cutlass.Int32, *, loc=None, ip=None) -> _cutlass.Int32:
            i32_ty = _mlir_ir.IntegerType.get_signless(32)
            res = _mlir_llvm.inline_asm(
                i32_ty,
                [val.ir_value(loc=loc, ip=ip)],
                asm_str,
                "=r,r",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
            return _cutlass.Int32(getattr(res, "res", res))

        return _op

    _SHFL_BFLY_F32_16 = _make_shfl_bfly_f32(16)
    _SHFL_BFLY_F32_8 = _make_shfl_bfly_f32(8)
    _SHFL_BFLY_F32_4 = _make_shfl_bfly_f32(4)
    _SHFL_BFLY_F32_2 = _make_shfl_bfly_f32(2)
    _SHFL_BFLY_F32_1 = _make_shfl_bfly_f32(1)

    _SHFL_BFLY_I32_16 = _make_shfl_bfly_i32(16)
    _SHFL_BFLY_I32_8 = _make_shfl_bfly_i32(8)
    _SHFL_BFLY_I32_4 = _make_shfl_bfly_i32(4)
    _SHFL_BFLY_I32_2 = _make_shfl_bfly_i32(2)
    _SHFL_BFLY_I32_1 = _make_shfl_bfly_i32(1)

    _WARP_SCAN_UP_1 = _make_warp_scan_up_step(1)
    _WARP_SCAN_UP_2 = _make_warp_scan_up_step(2)
    _WARP_SCAN_UP_4 = _make_warp_scan_up_step(4)
    _WARP_SCAN_UP_8 = _make_warp_scan_up_step(8)
    _WARP_SCAN_UP_16 = _make_warp_scan_up_step(16)

    # -------------------------------------------------------------------------
    # Backward vectorized red.add.v4.f32 and 4-warp epilogue PTX ops
    # -------------------------------------------------------------------------

    @_dsl_user_op
    def _red_global_add_v4_f32(
        g_dk_i64: _cutlass.Int64,
        f0: _cutlass.Float32,
        f1: _cutlass.Float32,
        f2: _cutlass.Float32,
        f3: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                g_dk_i64.ir_value(loc=loc, ip=ip),
                f0.ir_value(loc=loc, ip=ip),
                f1.ir_value(loc=loc, ip=ip),
                f2.ir_value(loc=loc, ip=ip),
                f3.ir_value(loc=loc, ip=ip),
            ],
            "red.relaxed.gpu.global.add.v4.f32 [$0], {$1, $2, $3, $4};",
            "l,f,f,f,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _lds128_sum4_stg_f32(
        s0_u32: _cutlass.Uint32,
        s1_u32: _cutlass.Uint32,
        s2_u32: _cutlass.Uint32,
        s3_u32: _cutlass.Uint32,
        g_out_i64: _cutlass.Int64,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                s0_u32.ir_value(loc=loc, ip=ip),
                s1_u32.ir_value(loc=loc, ip=ip),
                s2_u32.ir_value(loc=loc, ip=ip),
                s3_u32.ir_value(loc=loc, ip=ip),
                g_out_i64.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .f32 a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3;\n"
            "  ld.shared::cta.v4.f32 {a0, a1, a2, a3}, [$0];\n"
            "  ld.shared::cta.v4.f32 {b0, b1, b2, b3}, [$1];\n"
            "  ld.shared::cta.v4.f32 {c0, c1, c2, c3}, [$2];\n"
            "  ld.shared::cta.v4.f32 {d0, d1, d2, d3}, [$3];\n"
            "  add.f32 a0, a0, b0; add.f32 a1, a1, b1; add.f32 a2, a2, b2; add.f32 a3, a3, b3;\n"
            "  add.f32 c0, c0, d0; add.f32 c1, c1, d1; add.f32 c2, c2, d2; add.f32 c3, c3, d3;\n"
            "  add.f32 a0, a0, c0; add.f32 a1, a1, c1; add.f32 a2, a2, c2; add.f32 a3, a3, c3;\n"
            "  st.global.v4.f32 [$4], {a0, a1, a2, a3};\n"
            "}",
            "r,r,r,r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _lds128_sum4_cvt_bf16_stg64(
        s0_u32: _cutlass.Uint32,
        s1_u32: _cutlass.Uint32,
        s2_u32: _cutlass.Uint32,
        s3_u32: _cutlass.Uint32,
        g_out_i64: _cutlass.Int64,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                s0_u32.ir_value(loc=loc, ip=ip),
                s1_u32.ir_value(loc=loc, ip=ip),
                s2_u32.ir_value(loc=loc, ip=ip),
                s3_u32.ir_value(loc=loc, ip=ip),
                g_out_i64.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .f32 a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3;\n"
            "  .reg .b32 p0, p1;\n"
            "  ld.shared::cta.v4.f32 {a0, a1, a2, a3}, [$0];\n"
            "  ld.shared::cta.v4.f32 {b0, b1, b2, b3}, [$1];\n"
            "  ld.shared::cta.v4.f32 {c0, c1, c2, c3}, [$2];\n"
            "  ld.shared::cta.v4.f32 {d0, d1, d2, d3}, [$3];\n"
            "  add.f32 a0, a0, b0; add.f32 a1, a1, b1; add.f32 a2, a2, b2; add.f32 a3, a3, b3;\n"
            "  add.f32 c0, c0, d0; add.f32 c1, c1, d1; add.f32 c2, c2, d2; add.f32 c3, c3, d3;\n"
            "  add.f32 a0, a0, c0; add.f32 a1, a1, c1; add.f32 a2, a2, c2; add.f32 a3, a3, c3;\n"
            "  cvt.rn.bf16x2.f32 p0, a1, a0;\n"
            "  cvt.rn.bf16x2.f32 p1, a3, a2;\n"
            "  st.global.v2.b32 [$4], {p0, p1};\n"
            "}",
            "r,r,r,r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _lds128_sum4_cvt_f16_stg64(
        s0_u32: _cutlass.Uint32,
        s1_u32: _cutlass.Uint32,
        s2_u32: _cutlass.Uint32,
        s3_u32: _cutlass.Uint32,
        g_out_i64: _cutlass.Int64,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                s0_u32.ir_value(loc=loc, ip=ip),
                s1_u32.ir_value(loc=loc, ip=ip),
                s2_u32.ir_value(loc=loc, ip=ip),
                s3_u32.ir_value(loc=loc, ip=ip),
                g_out_i64.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .f32 a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3;\n"
            "  .reg .b32 p0, p1;\n"
            "  ld.shared::cta.v4.f32 {a0, a1, a2, a3}, [$0];\n"
            "  ld.shared::cta.v4.f32 {b0, b1, b2, b3}, [$1];\n"
            "  ld.shared::cta.v4.f32 {c0, c1, c2, c3}, [$2];\n"
            "  ld.shared::cta.v4.f32 {d0, d1, d2, d3}, [$3];\n"
            "  add.f32 a0, a0, b0; add.f32 a1, a1, b1; add.f32 a2, a2, b2; add.f32 a3, a3, b3;\n"
            "  add.f32 c0, c0, d0; add.f32 c1, c1, d1; add.f32 c2, c2, d2; add.f32 c3, c3, d3;\n"
            "  add.f32 a0, a0, c0; add.f32 a1, a1, c1; add.f32 a2, a2, c2; add.f32 a3, a3, c3;\n"
            "  cvt.rn.f16x2.f32 p0, a1, a0;\n"
            "  cvt.rn.f16x2.f32 p1, a3, a2;\n"
            "  st.global.v2.b32 [$4], {p0, p1};\n"
            "}",
            "r,r,r,r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    # -------------------------------------------------------------------------
    # CTA-scope mbarrier primitives (1-CTA warp-specialized pipeline)
    # -------------------------------------------------------------------------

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
    def _fence_mbar_init_cta(*, loc=None, ip=None):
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

    def _make_mbar_wait_cta(label_tag: str):
        lbl = f"L_ejk_qsa_topk_mw_{label_tag}"
        asm_str = (
            "{\n"
            "  .reg .pred p_done;\n"
            f"{lbl}:\n"
            "  mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p_done, [$0], $1, 10000000;\n"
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

else:  # pragma: no cover
    _REG_INC = None
    _REG_DEC = None
    _MAJOR_MODE = None
