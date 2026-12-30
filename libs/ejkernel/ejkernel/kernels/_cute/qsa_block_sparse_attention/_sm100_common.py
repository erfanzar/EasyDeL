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

"""Shared Blackwell SM100/SM103 CUTLASS CuTe DSL helpers and PTX primitives for QSA kernels.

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

_LOG2E = 1.4426950408889634
_QSA_INV_TILE_K_128 = 128
_QSA_BM_64 = 64

_QSA_CUTE_CACHE_LOCK = threading.Lock()
_QSA_CUTE_COMPILED_CACHE = {}
_QSA_CUTE_REGISTERED_TARGETS = set()
_QSA_CUTE_KEEP_ALIVE = {}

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
def has_blackwell_cute_qsa_support():
    """Return True when Blackwell SM100/SM103 CuTe DSL ``tcgen05`` QSA kernels are available."""
    if not _HAS_CUTLASS_SM100:
        return False
    cc = _get_nvidia_compute_capability()
    return cc is not None and 100 <= cc < 120


has_blackwell_cute_qsa_dkv_support = has_blackwell_cute_qsa_support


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
        raise TypeError(f"Unsupported CuTe QSA dtype: {dt}")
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
    with _QSA_CUTE_CACHE_LOCK:
        if target_name in _QSA_CUTE_REGISTERED_TARGETS:
            return
        preinited = preinit_cute_tvm_ffi_cuda_library(compiled)
        last_err = None
        for platform in ("gpu", "cuda", "CUDA", None):
            kwargs = {"allow_cuda_graph": True}
            if platform is not None:
                kwargs["platform"] = platform
            try:
                _jax_tvm_ffi.register_ffi_target(target_name, preinited, **kwargs)
                _QSA_CUTE_KEEP_ALIVE[target_name] = preinited
                _QSA_CUTE_REGISTERED_TARGETS.add(target_name)
                return
            except TypeError:
                kwargs.pop("allow_cuda_graph", None)
                try:
                    _jax_tvm_ffi.register_ffi_target(target_name, preinited, **kwargs)
                    _QSA_CUTE_KEEP_ALIVE[target_name] = preinited
                    _QSA_CUTE_REGISTERED_TARGETS.add(target_name)
                    return
                except Exception as exc:
                    last_err = exc
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"Failed to register CuTe QSA TVM-FFI target {target_name}: {last_err!r}") from last_err


def _build_cute_qsa_ffi_call(
    kernel_obj,
    *,
    in_specs,
    out_specs,
    tag,
    compile_options="--enable-tvm-ffi",
    input_output_aliases=None,
):
    """Compile and cache a concrete-shape CuTe QSA TVM-FFI target returning a JAX FFI callable."""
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

    with _QSA_CUTE_CACHE_LOCK:
        cached = _QSA_CUTE_COMPILED_CACHE.get(cache_key)

    if cached is None:
        fake_stream = _cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        in_fake = [_make_fake_tensor(s.shape, s.dtype, assumed_align=16) for s in in_sd]
        out_fake = [_make_fake_tensor(s.shape, s.dtype, assumed_align=16) for s in out_sd]
        compiled = _cute.compile(kernel_obj, fake_stream, *in_fake, *out_fake, options=compile_options)
        digest = hashlib.sha256(repr(cache_key).encode("utf-8")).hexdigest()[:24]
        target_name = f"ejkernel_cute_qsa_{tag}_{digest}"
        _register_tvm_ffi_target(target_name, compiled)
        with _QSA_CUTE_CACHE_LOCK:
            _QSA_CUTE_COMPILED_CACHE[cache_key] = (target_name, compiled)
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


def _alias_smem_tensor(base_tensor, layout):
    """Create a tensor view over *base_tensor*'s swizzled SMEM pointer with *layout*."""
    if hasattr(layout, "outer") and hasattr(layout, "inner"):
        return _cute.make_tensor(base_tensor.iterator, layout.outer)
    return _cute.make_tensor(base_tensor.iterator, layout)


if _HAS_CUTLASS_SM100:
    _REG_INC, _REG_DEC = _resolve_reg_alloc_fns()
    _MAKE_TMA_A, _MAKE_TMA_B = _resolve_tma_ab_makers()
    _MAJOR_MODE = _operand_major_mode()

    _PTX_CVT8_BF16 = (
        "{\n"
        "  .reg .b32 p0, p1, p2, p3;\n"
        "  cvt.rn.bf16x2.f32 p0, $2, $1;\n"
        "  cvt.rn.bf16x2.f32 p1, $4, $3;\n"
        "  cvt.rn.bf16x2.f32 p2, $6, $5;\n"
        "  cvt.rn.bf16x2.f32 p3, $8, $7;\n"
        "  st.shared::cta.v4.u32 [$0], {p0, p1, p2, p3};\n"
        "}"
    )

    _PTX_CVT8_F16 = (
        "{\n"
        "  .reg .b32 p0, p1, p2, p3;\n"
        "  cvt.rn.f16x2.f32 p0, $2, $1;\n"
        "  cvt.rn.f16x2.f32 p1, $4, $3;\n"
        "  cvt.rn.f16x2.f32 p2, $6, $5;\n"
        "  cvt.rn.f16x2.f32 p3, $8, $7;\n"
        "  st.shared::cta.v4.u32 [$0], {p0, p1, p2, p3};\n"
        "}"
    )

    _PTX_DS8_BF16_FROM_SPT_DIFF = (
        "{\n"
        "  .reg .b32 p0, p1, p2, p3, u0, u1, o0, o1, o2, o3;\n"
        "  .reg .f32 fp0, fp1, t0, t1;\n"
        "  ld.shared::cta.v4.u32 {p0, p1, p2, p3}, [$0];\n"
        "  shl.b32 u0, p0, 16; and.b32 u1, p0, 0xffff0000;\n"
        "  mov.b32 fp0, u0; mov.b32 fp1, u1;\n"
        "  mul.f32 t0, fp0, $2; mul.f32 t1, fp1, $3;\n"
        "  cvt.rn.bf16x2.f32 o0, t1, t0;\n"
        "  shl.b32 u0, p1, 16; and.b32 u1, p1, 0xffff0000;\n"
        "  mov.b32 fp0, u0; mov.b32 fp1, u1;\n"
        "  mul.f32 t0, fp0, $4; mul.f32 t1, fp1, $5;\n"
        "  cvt.rn.bf16x2.f32 o1, t1, t0;\n"
        "  shl.b32 u0, p2, 16; and.b32 u1, p2, 0xffff0000;\n"
        "  mov.b32 fp0, u0; mov.b32 fp1, u1;\n"
        "  mul.f32 t0, fp0, $6; mul.f32 t1, fp1, $7;\n"
        "  cvt.rn.bf16x2.f32 o2, t1, t0;\n"
        "  shl.b32 u0, p3, 16; and.b32 u1, p3, 0xffff0000;\n"
        "  mov.b32 fp0, u0; mov.b32 fp1, u1;\n"
        "  mul.f32 t0, fp0, $8; mul.f32 t1, fp1, $9;\n"
        "  cvt.rn.bf16x2.f32 o3, t1, t0;\n"
        "  st.shared::cta.v4.u32 [$1], {o0, o1, o2, o3};\n"
        "}"
    )

    _PTX_DS8_F16_FROM_SPT_DIFF = (
        "{\n"
        "  .reg .b32 p0, p1, p2, p3, o0, o1, o2, o3;\n"
        "  .reg .b16 h0, h1;\n"
        "  .reg .f32 fp0, fp1, t0, t1;\n"
        "  ld.shared::cta.v4.u32 {p0, p1, p2, p3}, [$0];\n"
        "  mov.b32 {h0, h1}, p0;\n"
        "  cvt.f32.f16 fp0, h0; cvt.f32.f16 fp1, h1;\n"
        "  mul.f32 t0, fp0, $2; mul.f32 t1, fp1, $3;\n"
        "  cvt.rn.f16x2.f32 o0, t1, t0;\n"
        "  mov.b32 {h0, h1}, p1;\n"
        "  cvt.f32.f16 fp0, h0; cvt.f32.f16 fp1, h1;\n"
        "  mul.f32 t0, fp0, $4; mul.f32 t1, fp1, $5;\n"
        "  cvt.rn.f16x2.f32 o1, t1, t0;\n"
        "  mov.b32 {h0, h1}, p2;\n"
        "  cvt.f32.f16 fp0, h0; cvt.f32.f16 fp1, h1;\n"
        "  mul.f32 t0, fp0, $6; mul.f32 t1, fp1, $7;\n"
        "  cvt.rn.f16x2.f32 o2, t1, t0;\n"
        "  mov.b32 {h0, h1}, p3;\n"
        "  cvt.f32.f16 fp0, h0; cvt.f32.f16 fp1, h1;\n"
        "  mul.f32 t0, fp0, $8; mul.f32 t1, fp1, $9;\n"
        "  cvt.rn.f16x2.f32 o3, t1, t0;\n"
        "  st.shared::cta.v4.u32 [$1], {o0, o1, o2, o3};\n"
        "}"
    )

    def _make_shfl_idx_f32(lane_imm: int):
        asm_str = (
            "{\n"
            "  .reg .b32 _a, _d;\n"
            "  mov.b32 _a, $1;\n"
            f"  shfl.sync.idx.b32 _d, _a, {lane_imm}, 31, 0xffffffff;\n"
            "  mov.b32 $0, _d;\n"
            "}"
        )

        @_dsl_user_op
        def _shfl_op(val: _cutlass.Float32, *, loc=None, ip=None) -> _cutlass.Float32:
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

        return _shfl_op

    def _make_shfl_idx_u32(lane_imm: int):
        asm_str = f"shfl.sync.idx.b32 $0, $1, {lane_imm}, 31, 0xffffffff;"

        @_dsl_user_op
        def _shfl_op(val: _cutlass.Uint32, *, loc=None, ip=None) -> _cutlass.Uint32:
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
            return _cutlass.Uint32(getattr(res, "res", res))

        return _shfl_op

    def _make_shfl_idx_i32(lane_imm: int):
        asm_str = f"shfl.sync.idx.b32 $0, $1, {lane_imm}, 31, 0xffffffff;"

        @_dsl_user_op
        def _shfl_op(val: _cutlass.Int32, *, loc=None, ip=None) -> _cutlass.Int32:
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

        return _shfl_op

    def _make_shfl_bfly_f32_mask(xor_imm: int):
        asm_str = (
            "{\n"
            "  .reg .b32 _a, _d;\n"
            "  mov.b32 _a, $1;\n"
            f"  shfl.sync.bfly.b32 _d, _a, {xor_imm}, 31, $2;\n"
            "  mov.b32 $0, _d;\n"
            "}"
        )

        @_dsl_user_op
        def _shfl_bfly_op(val: _cutlass.Float32, mask_u32: _cutlass.Uint32, *, loc=None, ip=None) -> _cutlass.Float32:
            f32_ty = _mlir_ir.F32Type.get()
            res = _mlir_llvm.inline_asm(
                f32_ty,
                [val.ir_value(loc=loc, ip=ip), mask_u32.ir_value(loc=loc, ip=ip)],
                asm_str,
                "=f,f,r",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
            return _cutlass.Float32(getattr(res, "res", res))

        return _shfl_bfly_op

    def _make_shfl_bfly_f32_full(xor_imm: int):
        asm_str = (
            "{\n"
            "  .reg .b32 _a, _d;\n"
            "  mov.b32 _a, $1;\n"
            f"  shfl.sync.bfly.b32 _d, _a, {xor_imm}, 31, 0xffffffff;\n"
            "  mov.b32 $0, _d;\n"
            "}"
        )

        @_dsl_user_op
        def _shfl_bfly_op(val: _cutlass.Float32, *, loc=None, ip=None) -> _cutlass.Float32:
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

        return _shfl_bfly_op

    _SHFL_F32 = tuple(_make_shfl_idx_f32(_lane) for _lane in range(32))
    _SHFL_U32 = tuple(_make_shfl_idx_u32(_lane) for _lane in range(32))
    _SHFL_I32 = tuple(_make_shfl_idx_i32(_lane) for _lane in range(32))
    _SHFL_BFLY_MASK_1 = _make_shfl_bfly_f32_mask(1)
    _SHFL_BFLY_MASK_2 = _make_shfl_bfly_f32_mask(2)
    _SHFL_BFLY_MASK_4 = _make_shfl_bfly_f32_mask(4)
    _SHFL_BFLY_FULL_1 = _make_shfl_bfly_f32_full(1)
    _SHFL_BFLY_FULL_2 = _make_shfl_bfly_f32_full(2)
    _SHFL_BFLY_FULL_4 = _make_shfl_bfly_f32_full(4)
    _SHFL_BFLY_FULL_8 = _make_shfl_bfly_f32_full(8)
    _SHFL_BFLY_FULL_16 = _make_shfl_bfly_f32_full(16)

    @_dsl_user_op
    def _bit_mask_u32(bit_idx_i32: _cutlass.Int32, *, loc=None, ip=None) -> _cutlass.Uint32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [bit_idx_i32.ir_value(loc=loc, ip=ip)],
            "shl.b32 $0, 1, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Uint32(getattr(res, "res", res))

    @_dsl_user_op
    def _vote_ballot_u32(pred_i32: _cutlass.Int32, *, loc=None, ip=None) -> _cutlass.Uint32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [pred_i32.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .pred _p;\n  setp.ne.s32 _p, $1, 0;\n  vote.sync.ballot.b32 $0, _p, 0xffffffff;\n}",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Uint32(getattr(res, "res", res))

    @_dsl_user_op
    def _vote_ballot_mask_u32(
        pred_i32: _cutlass.Int32, mask_u32: _cutlass.Uint32, *, loc=None, ip=None
    ) -> _cutlass.Uint32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [pred_i32.ir_value(loc=loc, ip=ip), mask_u32.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .pred _p;\n  setp.ne.s32 _p, $1, 0;\n  vote.sync.ballot.b32 $0, _p, $2;\n}",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Uint32(getattr(res, "res", res))

    @_dsl_user_op
    def _shfl_idx_i32_mask(
        val_i32: _cutlass.Int32,
        src_lane_i32: _cutlass.Int32,
        mask_u32: _cutlass.Uint32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Int32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [
                val_i32.ir_value(loc=loc, ip=ip),
                src_lane_i32.ir_value(loc=loc, ip=ip),
                mask_u32.ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 31, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Int32(getattr(res, "res", res))

    @_dsl_user_op
    def _ctz_u32(val_u32: _cutlass.Uint32, *, loc=None, ip=None) -> _cutlass.Int32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [val_u32.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .b32 _r;\n  brev.b32 _r, $1;\n  clz.b32 $0, _r;\n}",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Int32(getattr(res, "res", res))

    @_dsl_user_op
    def _popc_u32(val_u32: _cutlass.Uint32, *, loc=None, ip=None) -> _cutlass.Int32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [val_u32.ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Int32(getattr(res, "res", res))

    @_dsl_user_op
    def _i64_lo_u32(val_i64: _cutlass.Int64, *, loc=None, ip=None) -> _cutlass.Uint32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [val_i64.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .u32 _lo, _hi;\n  mov.b64 {_lo, _hi}, $1;\n  mov.u32 $0, _lo;\n}",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Uint32(getattr(res, "res", res))

    @_dsl_user_op
    def _i64_hi_u32(val_i64: _cutlass.Int64, *, loc=None, ip=None) -> _cutlass.Uint32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [val_i64.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .u32 _lo, _hi;\n  mov.b64 {_lo, _hi}, $1;\n  mov.u32 $0, _hi;\n}",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Uint32(getattr(res, "res", res))

    @_dsl_user_op
    def _i64_select_u32(val_i64: _cutlass.Int64, is_hi_i32: _cutlass.Int32, *, loc=None, ip=None) -> _cutlass.Uint32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [val_i64.ir_value(loc=loc, ip=ip), is_hi_i32.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .u32 _lo, _hi;\n"
            "  .reg .pred _p;\n"
            "  mov.b64 {_lo, _hi}, $1;\n"
            "  setp.ne.s32 _p, $2, 0;\n"
            "  selp.u32 $0, _hi, _lo, _p;\n"
            "}",
            "=r,l,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Uint32(getattr(res, "res", res))

    @_dsl_user_op
    def _eq_mask_u32(
        a_i32: _cutlass.Int32, b_i32: _cutlass.Int32, mask_u32: _cutlass.Uint32, *, loc=None, ip=None
    ) -> _cutlass.Uint32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [a_i32.ir_value(loc=loc, ip=ip), b_i32.ir_value(loc=loc, ip=ip), mask_u32.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .pred _p;\n  setp.eq.s32 _p, $1, $2;\n  selp.u32 $0, $3, 0, _p;\n}",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Uint32(getattr(res, "res", res))

    @_dsl_user_op
    def _le_mask_u32(
        a_i32: _cutlass.Int32, b_i32: _cutlass.Int32, mask_u32: _cutlass.Uint32, *, loc=None, ip=None
    ) -> _cutlass.Uint32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [a_i32.ir_value(loc=loc, ip=ip), b_i32.ir_value(loc=loc, ip=ip), mask_u32.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .pred _p;\n  setp.le.s32 _p, $1, $2;\n  selp.u32 $0, $3, 0, _p;\n}",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Uint32(getattr(res, "res", res))

    @_dsl_user_op
    def _fma_f32(
        a: _cutlass.Float32, b: _cutlass.Float32, c: _cutlass.Float32, *, loc=None, ip=None
    ) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip), c.ir_value(loc=loc, ip=ip)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _fmax_f32(a: _cutlass.Float32, b: _cutlass.Float32, *, loc=None, ip=None) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _exp2_f32(x: _cutlass.Float32, *, loc=None, ip=None) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [x.ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _log2_f32(x: _cutlass.Float32, *, loc=None, ip=None) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [x.ir_value(loc=loc, ip=ip)],
            "lg2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _rcp_f32(x: _cutlass.Float32, *, loc=None, ip=None) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [x.ir_value(loc=loc, ip=ip)],
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _masked_fmax_f32(
        cur_max: _cutlass.Float32,
        val: _cutlass.Float32,
        mask_word_u32: _cutlass.Uint32,
        bit_mask_u32: _cutlass.Uint32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [
                cur_max.ir_value(loc=loc, ip=ip),
                val.ir_value(loc=loc, ip=ip),
                mask_word_u32.ir_value(loc=loc, ip=ip),
                bit_mask_u32.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .u32 _m;\n"
            "  .reg .pred _p;\n"
            "  .reg .f32 _mx;\n"
            "  and.b32 _m, $3, $4;\n"
            "  setp.ne.u32 _p, _m, 0;\n"
            "  max.f32 _mx, $1, $2;\n"
            "  selp.f32 $0, _mx, $1, _p;\n"
            "}",
            "=f,f,f,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _masked_exp2_f32(
        st_val: _cutlass.Float32,
        scale_l2: _cutlass.Float32,
        neg_lv: _cutlass.Float32,
        mask_word_u32: _cutlass.Uint32,
        bit_mask_u32: _cutlass.Uint32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [
                st_val.ir_value(loc=loc, ip=ip),
                scale_l2.ir_value(loc=loc, ip=ip),
                neg_lv.ir_value(loc=loc, ip=ip),
                mask_word_u32.ir_value(loc=loc, ip=ip),
                bit_mask_u32.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .u32 _m;\n"
            "  .reg .pred _p;\n"
            "  .reg .f32 _x;\n"
            "  and.b32 _m, $4, $5;\n"
            "  setp.ne.u32 _p, _m, 0;\n"
            "  fma.rn.f32 _x, $1, $2, $3;\n"
            "  mov.f32 $0, 0f00000000;\n"
            "  @_p ex2.approx.ftz.f32 $0, _x;\n"
            "}",
            "=f,f,f,f,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _masked_ds_f32(
        s_val: _cutlass.Float32,
        dp_val: _cutlass.Float32,
        scale_l2: _cutlass.Float32,
        neg_lv: _cutlass.Float32,
        delta_val: _cutlass.Float32,
        mask_word_u32: _cutlass.Uint32,
        bit_mask_u32: _cutlass.Uint32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [
                s_val.ir_value(loc=loc, ip=ip),
                dp_val.ir_value(loc=loc, ip=ip),
                scale_l2.ir_value(loc=loc, ip=ip),
                neg_lv.ir_value(loc=loc, ip=ip),
                delta_val.ir_value(loc=loc, ip=ip),
                mask_word_u32.ir_value(loc=loc, ip=ip),
                bit_mask_u32.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .u32 _m;\n"
            "  .reg .pred _p;\n"
            "  .reg .f32 _x, _pv, _df;\n"
            "  and.b32 _m, $6, $7;\n"
            "  setp.ne.u32 _p, _m, 0;\n"
            "  fma.rn.f32 _x, $1, $3, $4;\n"
            "  mov.f32 _pv, 0f00000000;\n"
            "  @_p ex2.approx.ftz.f32 _pv, _x;\n"
            "  sub.f32 _df, $2, $5;\n"
            "  mul.f32 $0, _pv, _df;\n"
            "}",
            "=f,f,f,f,f,f,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _cvt8_bf16_sts128(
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
            _PTX_CVT8_BF16,
            "r,f,f,f,f,f,f,f,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _cvt8_f16_sts128(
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
            _PTX_CVT8_F16,
            "r,f,f,f,f,f,f,f,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _ds8_bf16_from_spt_diff_sts128(
        addr_p_u32: _cutlass.Uint32,
        addr_ds_u32: _cutlass.Uint32,
        df0: _cutlass.Float32,
        df1: _cutlass.Float32,
        df2: _cutlass.Float32,
        df3: _cutlass.Float32,
        df4: _cutlass.Float32,
        df5: _cutlass.Float32,
        df6: _cutlass.Float32,
        df7: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                addr_p_u32.ir_value(loc=loc, ip=ip),
                addr_ds_u32.ir_value(loc=loc, ip=ip),
                df0.ir_value(loc=loc, ip=ip),
                df1.ir_value(loc=loc, ip=ip),
                df2.ir_value(loc=loc, ip=ip),
                df3.ir_value(loc=loc, ip=ip),
                df4.ir_value(loc=loc, ip=ip),
                df5.ir_value(loc=loc, ip=ip),
                df6.ir_value(loc=loc, ip=ip),
                df7.ir_value(loc=loc, ip=ip),
            ],
            _PTX_DS8_BF16_FROM_SPT_DIFF,
            "r,r,f,f,f,f,f,f,f,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _ds8_f16_from_spt_diff_sts128(
        addr_p_u32: _cutlass.Uint32,
        addr_ds_u32: _cutlass.Uint32,
        df0: _cutlass.Float32,
        df1: _cutlass.Float32,
        df2: _cutlass.Float32,
        df3: _cutlass.Float32,
        df4: _cutlass.Float32,
        df5: _cutlass.Float32,
        df6: _cutlass.Float32,
        df7: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                addr_p_u32.ir_value(loc=loc, ip=ip),
                addr_ds_u32.ir_value(loc=loc, ip=ip),
                df0.ir_value(loc=loc, ip=ip),
                df1.ir_value(loc=loc, ip=ip),
                df2.ir_value(loc=loc, ip=ip),
                df3.ir_value(loc=loc, ip=ip),
                df4.ir_value(loc=loc, ip=ip),
                df5.ir_value(loc=loc, ip=ip),
                df6.ir_value(loc=loc, ip=ip),
                df7.ir_value(loc=loc, ip=ip),
            ],
            _PTX_DS8_F16_FROM_SPT_DIFF,
            "r,r,f,f,f,f,f,f,f,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _st_shared_f32(s_addr_u32: _cutlass.Uint32, val: _cutlass.Float32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [s_addr_u32.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
            "st.shared::cta.f32 [$0], $1;",
            "r,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _ld_shared_f32(s_addr_u32: _cutlass.Uint32, *, loc=None, ip=None) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [s_addr_u32.ir_value(loc=loc, ip=ip)],
            "ld.shared::cta.f32 $0, [$1];",
            "=f,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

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
    def _ldg128_sts128(g_addr_i64: _cutlass.Int64, s_addr_u32: _cutlass.Uint32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [g_addr_i64.ir_value(loc=loc, ip=ip), s_addr_u32.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .u32 v0, v1, v2, v3;\n"
            "  ld.global.v4.u32 {v0, v1, v2, v3}, [$0];\n"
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
    def _lds128_add_stg128_f32x4(s_addr_u32: _cutlass.Uint32, g_addr_i64: _cutlass.Int64, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [s_addr_u32.ir_value(loc=loc, ip=ip), g_addr_i64.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .f32 s0, s1, s2, s3, g0, g1, g2, g3;\n"
            "  ld.shared::cta.v4.f32 {s0, s1, s2, s3}, [$0];\n"
            "  ld.global.v4.f32 {g0, g1, g2, g3}, [$1];\n"
            "  add.f32 g0, g0, s0;\n"
            "  add.f32 g1, g1, s1;\n"
            "  add.f32 g2, g2, s2;\n"
            "  add.f32 g3, g3, s3;\n"
            "  st.global.v4.f32 [$1], {g0, g1, g2, g3};\n"
            "}",
            "r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _lds128_red_add_f32x4(s_addr_u32: _cutlass.Uint32, g_addr_i64: _cutlass.Int64, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [s_addr_u32.ir_value(loc=loc, ip=ip), g_addr_i64.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .f32 f0, f1, f2, f3;\n"
            "  ld.shared::cta.v4.f32 {f0, f1, f2, f3}, [$0];\n"
            "  red.relaxed.gpu.global.add.v4.f32 [$1], {f0, f1, f2, f3};\n"
            "}",
            "r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _red_add_f32(g_addr_i64: _cutlass.Int64, val: _cutlass.Float32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [g_addr_i64.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
            "red.relaxed.gpu.global.add.f32 [$0], $1;",
            "l,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _red_add_v4_f32(
        g_addr_i64: _cutlass.Int64,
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
                g_addr_i64.ir_value(loc=loc, ip=ip),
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
    def _st_global_f32(g_addr_i64: _cutlass.Int64, val: _cutlass.Float32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [g_addr_i64.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
            "st.global.f32 [$0], $1;",
            "l,f,~{memory}",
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
            "{\n  .reg .u32 z;\n  mov.u32 z, 0;\n  st.global.v4.u32 [$0], {z, z, z, z};\n}",
            "l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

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
    def _bar_warp_sync(*, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [],
            "bar.warp.sync 0xffffffff;",
            "~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _vote_ballot_nz_u32(val_u32: _cutlass.Uint32, *, loc=None, ip=None) -> _cutlass.Uint32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [val_u32.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .pred _p;\n  setp.ne.u32 _p, $1, 0;\n  vote.sync.ballot.b32 $0, _p, 0xffffffff;\n}",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Uint32(getattr(res, "res", res))

    @_dsl_user_op
    def _bit_span_mask_u32(
        bit_lo_i32: _cutlass.Int32, span_i32: _cutlass.Int32, *, loc=None, ip=None
    ) -> _cutlass.Uint32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [bit_lo_i32.ir_value(loc=loc, ip=ip), span_i32.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .u32 _sh, _m;\n  sub.u32 _sh, 32, $2;\n  shr.u32 _m, 0xffffffff, _sh;\n  shl.b32 $0, _m, $1;\n}",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Uint32(getattr(res, "res", res))

    @_dsl_user_op
    def _red_shared_or_u32(s_addr_u32: _cutlass.Uint32, mask_u32: _cutlass.Uint32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [s_addr_u32.ir_value(loc=loc, ip=ip), mask_u32.ir_value(loc=loc, ip=ip)],
            "red.relaxed.cta.shared::cta.or.b32 [$0], $1;",
            "r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _lds64_nonzero_stg64(
        s_addr_u32: _cutlass.Uint32, g_addr_i64: _cutlass.Int64, *, loc=None, ip=None
    ) -> _cutlass.Int32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [s_addr_u32.ir_value(loc=loc, ip=ip), g_addr_i64.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .u64 _v;\n"
            "  .reg .pred _p;\n"
            "  ld.shared::cta.u64 _v, [$1];\n"
            "  st.global.u64 [$2], _v;\n"
            "  setp.ne.u64 _p, _v, 0;\n"
            "  selp.s32 $0, 1, 0, _p;\n"
            "}",
            "=r,r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Int32(getattr(res, "res", res))

    @_dsl_user_op
    def _masked_fmax8_f32(
        cur_max: _cutlass.Float32,
        s0: _cutlass.Float32,
        s1: _cutlass.Float32,
        s2: _cutlass.Float32,
        s3: _cutlass.Float32,
        s4: _cutlass.Float32,
        s5: _cutlass.Float32,
        s6: _cutlass.Float32,
        s7: _cutlass.Float32,
        byte8_u32: _cutlass.Uint32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [
                cur_max.ir_value(loc=loc, ip=ip),
                s0.ir_value(loc=loc, ip=ip),
                s1.ir_value(loc=loc, ip=ip),
                s2.ir_value(loc=loc, ip=ip),
                s3.ir_value(loc=loc, ip=ip),
                s4.ir_value(loc=loc, ip=ip),
                s5.ir_value(loc=loc, ip=ip),
                s6.ir_value(loc=loc, ip=ip),
                s7.ir_value(loc=loc, ip=ip),
                byte8_u32.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .u32 _b;\n"
            "  .reg .pred _p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7;\n"
            "  .reg .f32 _x0, _x1, _x2, _x3, _x4, _x5, _x6, _x7, _a, _c, _d, _e;\n"
            "  and.b32 _b, $10, 1;   setp.ne.u32 _p0, _b, 0; selp.f32 _x0, $2, 0fFE967699, _p0;\n"
            "  and.b32 _b, $10, 2;   setp.ne.u32 _p1, _b, 0; selp.f32 _x1, $3, 0fFE967699, _p1;\n"
            "  and.b32 _b, $10, 4;   setp.ne.u32 _p2, _b, 0; selp.f32 _x2, $4, 0fFE967699, _p2;\n"
            "  and.b32 _b, $10, 8;   setp.ne.u32 _p3, _b, 0; selp.f32 _x3, $5, 0fFE967699, _p3;\n"
            "  and.b32 _b, $10, 16;  setp.ne.u32 _p4, _b, 0; selp.f32 _x4, $6, 0fFE967699, _p4;\n"
            "  and.b32 _b, $10, 32;  setp.ne.u32 _p5, _b, 0; selp.f32 _x5, $7, 0fFE967699, _p5;\n"
            "  and.b32 _b, $10, 64;  setp.ne.u32 _p6, _b, 0; selp.f32 _x6, $8, 0fFE967699, _p6;\n"
            "  and.b32 _b, $10, 128; setp.ne.u32 _p7, _b, 0; selp.f32 _x7, $9, 0fFE967699, _p7;\n"
            "  max.f32 _a, _x0, _x1;\n"
            "  max.f32 _c, _x2, _x3;\n"
            "  max.f32 _d, _x4, _x5;\n"
            "  max.f32 _e, _x6, _x7;\n"
            "  max.f32 _a, _a, _c;\n"
            "  max.f32 _d, _d, _e;\n"
            "  max.f32 _a, _a, _d;\n"
            "  max.f32 $0, $1, _a;\n"
            "}",
            "=f,f,f,f,f,f,f,f,f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    _PTX_MASKED_EXP2_CVT8_BF16 = (
        "{\n"
        "  .reg .u32 _b;\n"
        "  .reg .b32 _q0, _q1, _q2, _q3;\n"
        "  .reg .pred _p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7;\n"
        "  .reg .f32 _x0, _x1, _x2, _x3, _x4, _x5, _x6, _x7;\n"
        "  .reg .f32 _e0, _e1, _e2, _e3, _e4, _e5, _e6, _e7;\n"
        "  and.b32 _b, $12, 1;   setp.ne.u32 _p0, _b, 0;\n"
        "  and.b32 _b, $12, 2;   setp.ne.u32 _p1, _b, 0;\n"
        "  and.b32 _b, $12, 4;   setp.ne.u32 _p2, _b, 0;\n"
        "  and.b32 _b, $12, 8;   setp.ne.u32 _p3, _b, 0;\n"
        "  and.b32 _b, $12, 16;  setp.ne.u32 _p4, _b, 0;\n"
        "  and.b32 _b, $12, 32;  setp.ne.u32 _p5, _b, 0;\n"
        "  and.b32 _b, $12, 64;  setp.ne.u32 _p6, _b, 0;\n"
        "  and.b32 _b, $12, 128; setp.ne.u32 _p7, _b, 0;\n"
        "  fma.rn.f32 _x0, $2, $10, $11;\n"
        "  fma.rn.f32 _x1, $3, $10, $11;\n"
        "  fma.rn.f32 _x2, $4, $10, $11;\n"
        "  fma.rn.f32 _x3, $5, $10, $11;\n"
        "  fma.rn.f32 _x4, $6, $10, $11;\n"
        "  fma.rn.f32 _x5, $7, $10, $11;\n"
        "  fma.rn.f32 _x6, $8, $10, $11;\n"
        "  fma.rn.f32 _x7, $9, $10, $11;\n"
        "  mov.f32 _e0, 0f00000000; @_p0 ex2.approx.ftz.f32 _e0, _x0;\n"
        "  mov.f32 _e1, 0f00000000; @_p1 ex2.approx.ftz.f32 _e1, _x1;\n"
        "  mov.f32 _e2, 0f00000000; @_p2 ex2.approx.ftz.f32 _e2, _x2;\n"
        "  mov.f32 _e3, 0f00000000; @_p3 ex2.approx.ftz.f32 _e3, _x3;\n"
        "  mov.f32 _e4, 0f00000000; @_p4 ex2.approx.ftz.f32 _e4, _x4;\n"
        "  mov.f32 _e5, 0f00000000; @_p5 ex2.approx.ftz.f32 _e5, _x5;\n"
        "  mov.f32 _e6, 0f00000000; @_p6 ex2.approx.ftz.f32 _e6, _x6;\n"
        "  mov.f32 _e7, 0f00000000; @_p7 ex2.approx.ftz.f32 _e7, _x7;\n"
        "  cvt.rn.bf16x2.f32 _q0, _e1, _e0;\n"
        "  cvt.rn.bf16x2.f32 _q1, _e3, _e2;\n"
        "  cvt.rn.bf16x2.f32 _q2, _e5, _e4;\n"
        "  cvt.rn.bf16x2.f32 _q3, _e7, _e6;\n"
        "  st.shared::cta.v4.u32 [$1], {_q0, _q1, _q2, _q3};\n"
        "  add.f32 _e0, _e0, _e1; add.f32 _e2, _e2, _e3;\n"
        "  add.f32 _e4, _e4, _e5; add.f32 _e6, _e6, _e7;\n"
        "  add.f32 _e0, _e0, _e2; add.f32 _e4, _e4, _e6;\n"
        "  add.f32 _e0, _e0, _e4; add.f32 $0, $13, _e0;\n"
        "}"
    )

    _PTX_MASKED_EXP2_CVT8_F16 = _PTX_MASKED_EXP2_CVT8_BF16.replace("cvt.rn.bf16x2.f32", "cvt.rn.f16x2.f32")

    @_dsl_user_op
    def _masked_exp2_cvt8_bf16_sts128(
        addr_u32: _cutlass.Uint32,
        s0: _cutlass.Float32,
        s1: _cutlass.Float32,
        s2: _cutlass.Float32,
        s3: _cutlass.Float32,
        s4: _cutlass.Float32,
        s5: _cutlass.Float32,
        s6: _cutlass.Float32,
        s7: _cutlass.Float32,
        scale_l2: _cutlass.Float32,
        neg_shift: _cutlass.Float32,
        byte8_u32: _cutlass.Uint32,
        cur_rs: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [
                addr_u32.ir_value(loc=loc, ip=ip),
                s0.ir_value(loc=loc, ip=ip),
                s1.ir_value(loc=loc, ip=ip),
                s2.ir_value(loc=loc, ip=ip),
                s3.ir_value(loc=loc, ip=ip),
                s4.ir_value(loc=loc, ip=ip),
                s5.ir_value(loc=loc, ip=ip),
                s6.ir_value(loc=loc, ip=ip),
                s7.ir_value(loc=loc, ip=ip),
                scale_l2.ir_value(loc=loc, ip=ip),
                neg_shift.ir_value(loc=loc, ip=ip),
                byte8_u32.ir_value(loc=loc, ip=ip),
                cur_rs.ir_value(loc=loc, ip=ip),
            ],
            _PTX_MASKED_EXP2_CVT8_BF16,
            "=f,r,f,f,f,f,f,f,f,f,f,f,r,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _masked_exp2_cvt8_f16_sts128(
        addr_u32: _cutlass.Uint32,
        s0: _cutlass.Float32,
        s1: _cutlass.Float32,
        s2: _cutlass.Float32,
        s3: _cutlass.Float32,
        s4: _cutlass.Float32,
        s5: _cutlass.Float32,
        s6: _cutlass.Float32,
        s7: _cutlass.Float32,
        scale_l2: _cutlass.Float32,
        neg_shift: _cutlass.Float32,
        byte8_u32: _cutlass.Uint32,
        cur_rs: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [
                addr_u32.ir_value(loc=loc, ip=ip),
                s0.ir_value(loc=loc, ip=ip),
                s1.ir_value(loc=loc, ip=ip),
                s2.ir_value(loc=loc, ip=ip),
                s3.ir_value(loc=loc, ip=ip),
                s4.ir_value(loc=loc, ip=ip),
                s5.ir_value(loc=loc, ip=ip),
                s6.ir_value(loc=loc, ip=ip),
                s7.ir_value(loc=loc, ip=ip),
                scale_l2.ir_value(loc=loc, ip=ip),
                neg_shift.ir_value(loc=loc, ip=ip),
                byte8_u32.ir_value(loc=loc, ip=ip),
                cur_rs.ir_value(loc=loc, ip=ip),
            ],
            _PTX_MASKED_EXP2_CVT8_F16,
            "=f,r,f,f,f,f,f,f,f,f,f,f,r,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    _PTX_DS2_FROM_SPT_PACK_BF16 = (
        "{\n"
        "  .reg .b32 p0, u0, u1, o0;\n"
        "  .reg .f32 fp0, fp1, t0, t1;\n"
        "  ld.shared::cta.u32 p0, [$1];\n"
        "  shl.b32 u0, p0, 16; and.b32 u1, p0, 0xffff0000;\n"
        "  mov.b32 fp0, u0; mov.b32 fp1, u1;\n"
        "  mul.f32 t0, fp0, $2; mul.f32 t1, fp1, $3;\n"
        "  cvt.rn.bf16x2.f32 o0, t1, t0;\n"
        "  mov.b32 $0, o0;\n"
        "}"
    )

    _PTX_DS2_FROM_SPT_PACK_F16 = (
        "{\n"
        "  .reg .b32 p0, o0;\n"
        "  .reg .b16 h0, h1;\n"
        "  .reg .f32 fp0, fp1, t0, t1;\n"
        "  ld.shared::cta.u32 p0, [$1];\n"
        "  mov.b32 {h0, h1}, p0;\n"
        "  cvt.f32.f16 fp0, h0; cvt.f32.f16 fp1, h1;\n"
        "  mul.f32 t0, fp0, $2; mul.f32 t1, fp1, $3;\n"
        "  cvt.rn.f16x2.f32 o0, t1, t0;\n"
        "  mov.b32 $0, o0;\n"
        "}"
    )

    @_dsl_user_op
    def _ds2_from_spt_pack_bf16_f32(
        addr_p_u32: _cutlass.Uint32,
        df0: _cutlass.Float32,
        df1: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [
                addr_p_u32.ir_value(loc=loc, ip=ip),
                df0.ir_value(loc=loc, ip=ip),
                df1.ir_value(loc=loc, ip=ip),
            ],
            _PTX_DS2_FROM_SPT_PACK_BF16,
            "=f,r,f,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _ds2_from_spt_pack_f16_f32(
        addr_p_u32: _cutlass.Uint32,
        df0: _cutlass.Float32,
        df1: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [
                addr_p_u32.ir_value(loc=loc, ip=ip),
                df0.ir_value(loc=loc, ip=ip),
                df1.ir_value(loc=loc, ip=ip),
            ],
            _PTX_DS2_FROM_SPT_PACK_F16,
            "=f,r,f,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    _PTX_MASKED_EXP2_SL8_CVT8_BF16 = (
        "{\n"
        "  .reg .u32 _b;\n"
        "  .reg .b32 _q0, _q1, _q2, _q3;\n"
        "  .reg .pred _p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7;\n"
        "  .reg .f32 _x0, _x1, _x2, _x3, _x4, _x5, _x6, _x7;\n"
        "  .reg .f32 _e0, _e1, _e2, _e3, _e4, _e5, _e6, _e7;\n"
        "  and.b32 _b, $18, 1;   setp.ne.u32 _p0, _b, 0;\n"
        "  and.b32 _b, $18, 2;   setp.ne.u32 _p1, _b, 0;\n"
        "  and.b32 _b, $18, 4;   setp.ne.u32 _p2, _b, 0;\n"
        "  and.b32 _b, $18, 8;   setp.ne.u32 _p3, _b, 0;\n"
        "  and.b32 _b, $18, 16;  setp.ne.u32 _p4, _b, 0;\n"
        "  and.b32 _b, $18, 32;  setp.ne.u32 _p5, _b, 0;\n"
        "  and.b32 _b, $18, 64;  setp.ne.u32 _p6, _b, 0;\n"
        "  and.b32 _b, $18, 128; setp.ne.u32 _p7, _b, 0;\n"
        "  fma.rn.f32 _x0, $1, $17, $9;\n"
        "  fma.rn.f32 _x1, $2, $17, $10;\n"
        "  fma.rn.f32 _x2, $3, $17, $11;\n"
        "  fma.rn.f32 _x3, $4, $17, $12;\n"
        "  fma.rn.f32 _x4, $5, $17, $13;\n"
        "  fma.rn.f32 _x5, $6, $17, $14;\n"
        "  fma.rn.f32 _x6, $7, $17, $15;\n"
        "  fma.rn.f32 _x7, $8, $17, $16;\n"
        "  mov.f32 _e0, 0f00000000; @_p0 ex2.approx.ftz.f32 _e0, _x0;\n"
        "  mov.f32 _e1, 0f00000000; @_p1 ex2.approx.ftz.f32 _e1, _x1;\n"
        "  mov.f32 _e2, 0f00000000; @_p2 ex2.approx.ftz.f32 _e2, _x2;\n"
        "  mov.f32 _e3, 0f00000000; @_p3 ex2.approx.ftz.f32 _e3, _x3;\n"
        "  mov.f32 _e4, 0f00000000; @_p4 ex2.approx.ftz.f32 _e4, _x4;\n"
        "  mov.f32 _e5, 0f00000000; @_p5 ex2.approx.ftz.f32 _e5, _x5;\n"
        "  mov.f32 _e6, 0f00000000; @_p6 ex2.approx.ftz.f32 _e6, _x6;\n"
        "  mov.f32 _e7, 0f00000000; @_p7 ex2.approx.ftz.f32 _e7, _x7;\n"
        "  cvt.rn.bf16x2.f32 _q0, _e1, _e0;\n"
        "  cvt.rn.bf16x2.f32 _q1, _e3, _e2;\n"
        "  cvt.rn.bf16x2.f32 _q2, _e5, _e4;\n"
        "  cvt.rn.bf16x2.f32 _q3, _e7, _e6;\n"
        "  st.shared::cta.v4.u32 [$0], {_q0, _q1, _q2, _q3};\n"
        "}"
    )

    _PTX_MASKED_EXP2_SL8_CVT8_F16 = _PTX_MASKED_EXP2_SL8_CVT8_BF16.replace("cvt.rn.bf16x2.f32", "cvt.rn.f16x2.f32")

    @_dsl_user_op
    def _masked_exp2_sL8_cvt8_bf16_sts128(
        addr_u32: _cutlass.Uint32,
        s0: _cutlass.Float32,
        s1: _cutlass.Float32,
        s2: _cutlass.Float32,
        s3: _cutlass.Float32,
        s4: _cutlass.Float32,
        s5: _cutlass.Float32,
        s6: _cutlass.Float32,
        s7: _cutlass.Float32,
        nl0: _cutlass.Float32,
        nl1: _cutlass.Float32,
        nl2: _cutlass.Float32,
        nl3: _cutlass.Float32,
        nl4: _cutlass.Float32,
        nl5: _cutlass.Float32,
        nl6: _cutlass.Float32,
        nl7: _cutlass.Float32,
        scale_l2: _cutlass.Float32,
        byte8_u32: _cutlass.Uint32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                addr_u32.ir_value(loc=loc, ip=ip),
                s0.ir_value(loc=loc, ip=ip),
                s1.ir_value(loc=loc, ip=ip),
                s2.ir_value(loc=loc, ip=ip),
                s3.ir_value(loc=loc, ip=ip),
                s4.ir_value(loc=loc, ip=ip),
                s5.ir_value(loc=loc, ip=ip),
                s6.ir_value(loc=loc, ip=ip),
                s7.ir_value(loc=loc, ip=ip),
                nl0.ir_value(loc=loc, ip=ip),
                nl1.ir_value(loc=loc, ip=ip),
                nl2.ir_value(loc=loc, ip=ip),
                nl3.ir_value(loc=loc, ip=ip),
                nl4.ir_value(loc=loc, ip=ip),
                nl5.ir_value(loc=loc, ip=ip),
                nl6.ir_value(loc=loc, ip=ip),
                nl7.ir_value(loc=loc, ip=ip),
                scale_l2.ir_value(loc=loc, ip=ip),
                byte8_u32.ir_value(loc=loc, ip=ip),
            ],
            _PTX_MASKED_EXP2_SL8_CVT8_BF16,
            "r,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _masked_exp2_sL8_cvt8_f16_sts128(
        addr_u32: _cutlass.Uint32,
        s0: _cutlass.Float32,
        s1: _cutlass.Float32,
        s2: _cutlass.Float32,
        s3: _cutlass.Float32,
        s4: _cutlass.Float32,
        s5: _cutlass.Float32,
        s6: _cutlass.Float32,
        s7: _cutlass.Float32,
        nl0: _cutlass.Float32,
        nl1: _cutlass.Float32,
        nl2: _cutlass.Float32,
        nl3: _cutlass.Float32,
        nl4: _cutlass.Float32,
        nl5: _cutlass.Float32,
        nl6: _cutlass.Float32,
        nl7: _cutlass.Float32,
        scale_l2: _cutlass.Float32,
        byte8_u32: _cutlass.Uint32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                addr_u32.ir_value(loc=loc, ip=ip),
                s0.ir_value(loc=loc, ip=ip),
                s1.ir_value(loc=loc, ip=ip),
                s2.ir_value(loc=loc, ip=ip),
                s3.ir_value(loc=loc, ip=ip),
                s4.ir_value(loc=loc, ip=ip),
                s5.ir_value(loc=loc, ip=ip),
                s6.ir_value(loc=loc, ip=ip),
                s7.ir_value(loc=loc, ip=ip),
                nl0.ir_value(loc=loc, ip=ip),
                nl1.ir_value(loc=loc, ip=ip),
                nl2.ir_value(loc=loc, ip=ip),
                nl3.ir_value(loc=loc, ip=ip),
                nl4.ir_value(loc=loc, ip=ip),
                nl5.ir_value(loc=loc, ip=ip),
                nl6.ir_value(loc=loc, ip=ip),
                nl7.ir_value(loc=loc, ip=ip),
                scale_l2.ir_value(loc=loc, ip=ip),
                byte8_u32.ir_value(loc=loc, ip=ip),
            ],
            _PTX_MASKED_EXP2_SL8_CVT8_F16,
            "r,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    _PTX_SELECT16_F32 = (
        "{\n"
        "  .reg .u32 _b;\n"
        "  .reg .pred _p0, _p1, _p2, _p3;\n"
        "  .reg .f32 _t0, _t1, _t2, _t3, _t4, _t5, _t6, _t7;\n"
        "  and.b32 _b, $1, 1; setp.ne.u32 _p0, _b, 0;\n"
        "  and.b32 _b, $1, 2; setp.ne.u32 _p1, _b, 0;\n"
        "  and.b32 _b, $1, 4; setp.ne.u32 _p2, _b, 0;\n"
        "  and.b32 _b, $1, 8; setp.ne.u32 _p3, _b, 0;\n"
        "  selp.f32 _t0, $3, $2, _p0;\n"
        "  selp.f32 _t1, $5, $4, _p0;\n"
        "  selp.f32 _t2, $7, $6, _p0;\n"
        "  selp.f32 _t3, $9, $8, _p0;\n"
        "  selp.f32 _t4, $11, $10, _p0;\n"
        "  selp.f32 _t5, $13, $12, _p0;\n"
        "  selp.f32 _t6, $15, $14, _p0;\n"
        "  selp.f32 _t7, $17, $16, _p0;\n"
        "  selp.f32 _t0, _t1, _t0, _p1;\n"
        "  selp.f32 _t2, _t3, _t2, _p1;\n"
        "  selp.f32 _t4, _t5, _t4, _p1;\n"
        "  selp.f32 _t6, _t7, _t6, _p1;\n"
        "  selp.f32 _t0, _t2, _t0, _p2;\n"
        "  selp.f32 _t4, _t6, _t4, _p2;\n"
        "  selp.f32 $0, _t4, _t0, _p3;\n"
        "}"
    )

    @_dsl_user_op
    def _select16_f32(
        idx_i32: _cutlass.Int32,
        v0: _cutlass.Float32,
        v1: _cutlass.Float32,
        v2: _cutlass.Float32,
        v3: _cutlass.Float32,
        v4: _cutlass.Float32,
        v5: _cutlass.Float32,
        v6: _cutlass.Float32,
        v7: _cutlass.Float32,
        v8: _cutlass.Float32,
        v9: _cutlass.Float32,
        v10: _cutlass.Float32,
        v11: _cutlass.Float32,
        v12: _cutlass.Float32,
        v13: _cutlass.Float32,
        v14: _cutlass.Float32,
        v15: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [
                idx_i32.ir_value(loc=loc, ip=ip),
                v0.ir_value(loc=loc, ip=ip),
                v1.ir_value(loc=loc, ip=ip),
                v2.ir_value(loc=loc, ip=ip),
                v3.ir_value(loc=loc, ip=ip),
                v4.ir_value(loc=loc, ip=ip),
                v5.ir_value(loc=loc, ip=ip),
                v6.ir_value(loc=loc, ip=ip),
                v7.ir_value(loc=loc, ip=ip),
                v8.ir_value(loc=loc, ip=ip),
                v9.ir_value(loc=loc, ip=ip),
                v10.ir_value(loc=loc, ip=ip),
                v11.ir_value(loc=loc, ip=ip),
                v12.ir_value(loc=loc, ip=ip),
                v13.ir_value(loc=loc, ip=ip),
                v14.ir_value(loc=loc, ip=ip),
                v15.ir_value(loc=loc, ip=ip),
            ],
            _PTX_SELECT16_F32,
            "=f,r,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _ldg64_nc_i64(g_addr_i64: _cutlass.Int64, *, loc=None, ip=None) -> _cutlass.Int64:
        i64_ty = _mlir_ir.IntegerType.get_signless(64)
        res = _mlir_llvm.inline_asm(
            i64_ty,
            [g_addr_i64.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .b32 _lo, _hi;\n  ld.global.nc.v2.b32 {_lo, _hi}, [$1];\n  mov.b64 $0, {_lo, _hi};\n}",
            "=l,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Int64(getattr(res, "res", res))

    @_dsl_user_op
    def _i64_lo_i32(val_i64: _cutlass.Int64, *, loc=None, ip=None) -> _cutlass.Int32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [val_i64.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .b32 _lo, _hi;\n  mov.b64 {_lo, _hi}, $1;\n  mov.b32 $0, _lo;\n}",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Int32(getattr(res, "res", res))

    @_dsl_user_op
    def _i64_hi_i32(val_i64: _cutlass.Int64, *, loc=None, ip=None) -> _cutlass.Int32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [val_i64.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .b32 _lo, _hi;\n  mov.b64 {_lo, _hi}, $1;\n  mov.b32 $0, _hi;\n}",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Int32(getattr(res, "res", res))

    _PTX_SELECT4_I32 = (
        "{\n"
        "  .reg .b32 _b, _t0, _t1;\n"
        "  .reg .pred _p0, _p1;\n"
        "  and.b32 _b, $1, 1; setp.ne.u32 _p0, _b, 0;\n"
        "  and.b32 _b, $1, 2; setp.ne.u32 _p1, _b, 0;\n"
        "  selp.b32 _t0, $3, $2, _p0;\n"
        "  selp.b32 _t1, $5, $4, _p0;\n"
        "  selp.b32 $0, _t1, _t0, _p1;\n"
        "}"
    )

    @_dsl_user_op
    def _select4_i32(
        idx_i32: _cutlass.Int32,
        v0: _cutlass.Int32,
        v1: _cutlass.Int32,
        v2: _cutlass.Int32,
        v3: _cutlass.Int32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Int32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [
                idx_i32.ir_value(loc=loc, ip=ip),
                v0.ir_value(loc=loc, ip=ip),
                v1.ir_value(loc=loc, ip=ip),
                v2.ir_value(loc=loc, ip=ip),
                v3.ir_value(loc=loc, ip=ip),
            ],
            _PTX_SELECT4_I32,
            "=r,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Int32(getattr(res, "res", res))

    def _make_bitonic_bfly_i32(xor_imm: int):
        asm_str = (
            "{\n"
            "  .reg .b32 _p, _mn, _mx;\n"
            "  .reg .pred _wm;\n"
            f"  shfl.sync.bfly.b32 _p, $1, {xor_imm}, 31, 0xffffffff;\n"
            "  min.s32 _mn, $1, _p;\n"
            "  max.s32 _mx, $1, _p;\n"
            "  setp.ne.s32 _wm, $2, 0;\n"
            "  selp.b32 $0, _mx, _mn, _wm;\n"
            "}"
        )

        @_dsl_user_op
        def _bfly_op(val_i32: _cutlass.Int32, want_max_i32: _cutlass.Int32, *, loc=None, ip=None) -> _cutlass.Int32:
            i32_ty = _mlir_ir.IntegerType.get_signless(32)
            res = _mlir_llvm.inline_asm(
                i32_ty,
                [val_i32.ir_value(loc=loc, ip=ip), want_max_i32.ir_value(loc=loc, ip=ip)],
                asm_str,
                "=r,r,r",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
            return _cutlass.Int32(getattr(res, "res", res))

        return _bfly_op

    _BITONIC_BFLY_1 = _make_bitonic_bfly_i32(1)
    _BITONIC_BFLY_2 = _make_bitonic_bfly_i32(2)
    _BITONIC_BFLY_4 = _make_bitonic_bfly_i32(4)
    _BITONIC_BFLY_8 = _make_bitonic_bfly_i32(8)
    _BITONIC_BFLY_16 = _make_bitonic_bfly_i32(16)

    @_dsl_user_op
    def _bitonic_minmax_i32(
        a_i32: _cutlass.Int32, b_i32: _cutlass.Int32, want_max_i32: _cutlass.Int32, *, loc=None, ip=None
    ) -> _cutlass.Int32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [a_i32.ir_value(loc=loc, ip=ip), b_i32.ir_value(loc=loc, ip=ip), want_max_i32.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .b32 _mn, _mx;\n"
            "  .reg .pred _wm;\n"
            "  min.s32 _mn, $1, $2;\n"
            "  max.s32 _mx, $1, $2;\n"
            "  setp.ne.s32 _wm, $3, 0;\n"
            "  selp.b32 $0, _mx, _mn, _wm;\n"
            "}",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Int32(getattr(res, "res", res))

    @_dsl_user_op
    def _ldg32_nc_i32(g_addr_i64: _cutlass.Int64, *, loc=None, ip=None) -> _cutlass.Int32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [g_addr_i64.ir_value(loc=loc, ip=ip)],
            "ld.global.nc.b32 $0, [$1];",
            "=r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Int32(getattr(res, "res", res))

    @_dsl_user_op
    def _shfl_idx_i32_full(
        val_i32: _cutlass.Int32,
        src_lane_i32: _cutlass.Int32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Int32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [val_i32.ir_value(loc=loc, ip=ip), src_lane_i32.ir_value(loc=loc, ip=ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Int32(getattr(res, "res", res))

    @_dsl_user_op
    def _stg64_i64(g_addr_i64: _cutlass.Int64, lo_i32: _cutlass.Int32, hi_i32: _cutlass.Int32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [g_addr_i64.ir_value(loc=loc, ip=ip), lo_i32.ir_value(loc=loc, ip=ip), hi_i32.ir_value(loc=loc, ip=ip)],
            "st.global.v2.b32 [$0], {$1, $2};",
            "l,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    _PTX_SELECT8_F32 = (
        "{\n"
        "  .reg .b32 _b;\n"
        "  .reg .pred _p0, _p1, _p2;\n"
        "  .reg .f32 _a0, _a1, _a2, _a3, _b0, _b1;\n"
        "  and.b32 _b, $1, 1; setp.ne.u32 _p0, _b, 0;\n"
        "  and.b32 _b, $1, 2; setp.ne.u32 _p1, _b, 0;\n"
        "  and.b32 _b, $1, 4; setp.ne.u32 _p2, _b, 0;\n"
        "  selp.f32 _a0, $3, $2, _p0;\n"
        "  selp.f32 _a1, $5, $4, _p0;\n"
        "  selp.f32 _a2, $7, $6, _p0;\n"
        "  selp.f32 _a3, $9, $8, _p0;\n"
        "  selp.f32 _b0, _a1, _a0, _p1;\n"
        "  selp.f32 _b1, _a3, _a2, _p1;\n"
        "  selp.f32 $0, _b1, _b0, _p2;\n"
        "}"
    )

    @_dsl_user_op
    def _select8_f32(
        idx_i32: _cutlass.Int32,
        v0: _cutlass.Float32,
        v1: _cutlass.Float32,
        v2: _cutlass.Float32,
        v3: _cutlass.Float32,
        v4: _cutlass.Float32,
        v5: _cutlass.Float32,
        v6: _cutlass.Float32,
        v7: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [
                idx_i32.ir_value(loc=loc, ip=ip),
                v0.ir_value(loc=loc, ip=ip),
                v1.ir_value(loc=loc, ip=ip),
                v2.ir_value(loc=loc, ip=ip),
                v3.ir_value(loc=loc, ip=ip),
                v4.ir_value(loc=loc, ip=ip),
                v5.ir_value(loc=loc, ip=ip),
                v6.ir_value(loc=loc, ip=ip),
                v7.ir_value(loc=loc, ip=ip),
            ],
            _PTX_SELECT8_F32,
            "=f,r,f,f,f,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _pack2_bf16_f32(lo_f32: _cutlass.Float32, hi_f32: _cutlass.Float32, *, loc=None, ip=None) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [lo_f32.ir_value(loc=loc, ip=ip), hi_f32.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .b32 _pk;\n  cvt.rn.bf16x2.f32 _pk, $2, $1;\n  mov.b32 $0, _pk;\n}",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _pack2_f16_f32(lo_f32: _cutlass.Float32, hi_f32: _cutlass.Float32, *, loc=None, ip=None) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [lo_f32.ir_value(loc=loc, ip=ip), hi_f32.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .b32 _pk;\n  cvt.rn.f16x2.f32 _pk, $2, $1;\n  mov.b32 $0, _pk;\n}",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    _PTX_MASKED_EXP2_PACK2_BF16 = (
        "{\n"
        "  .reg .b32 _m0, _m1, _pk;\n"
        "  .reg .pred _p0, _p1;\n"
        "  .reg .f32 _x0, _x1, _e0, _e1;\n"
        "  and.b32 _m0, $6, $7;\n"
        "  and.b32 _m1, $6, $8;\n"
        "  setp.ne.u32 _p0, _m0, 0;\n"
        "  setp.ne.u32 _p1, _m1, 0;\n"
        "  fma.rn.f32 _x0, $1, $3, $4;\n"
        "  fma.rn.f32 _x1, $2, $3, $5;\n"
        "  mov.f32 _e0, 0f00000000;\n"
        "  mov.f32 _e1, 0f00000000;\n"
        "  @_p0 ex2.approx.ftz.f32 _e0, _x0;\n"
        "  @_p1 ex2.approx.ftz.f32 _e1, _x1;\n"
        "  cvt.rn.bf16x2.f32 _pk, _e1, _e0;\n"
        "  mov.b32 $0, _pk;\n"
        "}"
    )

    _PTX_MASKED_EXP2_PACK2_F16 = (
        "{\n"
        "  .reg .b32 _m0, _m1, _pk;\n"
        "  .reg .pred _p0, _p1;\n"
        "  .reg .f32 _x0, _x1, _e0, _e1;\n"
        "  and.b32 _m0, $6, $7;\n"
        "  and.b32 _m1, $6, $8;\n"
        "  setp.ne.u32 _p0, _m0, 0;\n"
        "  setp.ne.u32 _p1, _m1, 0;\n"
        "  fma.rn.f32 _x0, $1, $3, $4;\n"
        "  fma.rn.f32 _x1, $2, $3, $5;\n"
        "  mov.f32 _e0, 0f00000000;\n"
        "  mov.f32 _e1, 0f00000000;\n"
        "  @_p0 ex2.approx.ftz.f32 _e0, _x0;\n"
        "  @_p1 ex2.approx.ftz.f32 _e1, _x1;\n"
        "  cvt.rn.f16x2.f32 _pk, _e1, _e0;\n"
        "  mov.b32 $0, _pk;\n"
        "}"
    )

    @_dsl_user_op
    def _masked_exp2_pack2_bf16_f32(
        st0: _cutlass.Float32,
        st1: _cutlass.Float32,
        scale_l2: _cutlass.Float32,
        nl0: _cutlass.Float32,
        nl1: _cutlass.Float32,
        mask_u32: _cutlass.Uint32,
        bit0_u32: _cutlass.Uint32,
        bit1_u32: _cutlass.Uint32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [
                st0.ir_value(loc=loc, ip=ip),
                st1.ir_value(loc=loc, ip=ip),
                scale_l2.ir_value(loc=loc, ip=ip),
                nl0.ir_value(loc=loc, ip=ip),
                nl1.ir_value(loc=loc, ip=ip),
                mask_u32.ir_value(loc=loc, ip=ip),
                bit0_u32.ir_value(loc=loc, ip=ip),
                bit1_u32.ir_value(loc=loc, ip=ip),
            ],
            _PTX_MASKED_EXP2_PACK2_BF16,
            "=f,f,f,f,f,f,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _masked_exp2_pack2_f16_f32(
        st0: _cutlass.Float32,
        st1: _cutlass.Float32,
        scale_l2: _cutlass.Float32,
        nl0: _cutlass.Float32,
        nl1: _cutlass.Float32,
        mask_u32: _cutlass.Uint32,
        bit0_u32: _cutlass.Uint32,
        bit1_u32: _cutlass.Uint32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [
                st0.ir_value(loc=loc, ip=ip),
                st1.ir_value(loc=loc, ip=ip),
                scale_l2.ir_value(loc=loc, ip=ip),
                nl0.ir_value(loc=loc, ip=ip),
                nl1.ir_value(loc=loc, ip=ip),
                mask_u32.ir_value(loc=loc, ip=ip),
                bit0_u32.ir_value(loc=loc, ip=ip),
                bit1_u32.ir_value(loc=loc, ip=ip),
            ],
            _PTX_MASKED_EXP2_PACK2_F16,
            "=f,f,f,f,f,f,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _ldg32_nc_u32(g_addr_i64: _cutlass.Int64, *, loc=None, ip=None) -> _cutlass.Uint32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [g_addr_i64.ir_value(loc=loc, ip=ip)],
            "ld.global.nc.b32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Uint32(getattr(res, "res", res))

    @_dsl_user_op
    def _ldg32_nc_f32(g_addr_i64: _cutlass.Int64, *, loc=None, ip=None) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [g_addr_i64.ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _ds2_from_spt_pack_ro_bf16_f32(
        addr_p_u32: _cutlass.Uint32,
        df0: _cutlass.Float32,
        df1: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Float32:
        """Read-only ``sP`` load + ``dS`` bf16x2 pack (no ``~{memory}`` clobber -> pipelined SMEM loads!)."""
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [
                addr_p_u32.ir_value(loc=loc, ip=ip),
                df0.ir_value(loc=loc, ip=ip),
                df1.ir_value(loc=loc, ip=ip),
            ],
            _PTX_DS2_FROM_SPT_PACK_BF16,
            "=f,r,f,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _ds2_from_spt_pack_ro_f16_f32(
        addr_p_u32: _cutlass.Uint32,
        df0: _cutlass.Float32,
        df1: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Float32:
        """Read-only ``sP`` load + ``dS`` f16x2 pack (no ``~{memory}`` clobber -> pipelined SMEM loads!)."""
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [
                addr_p_u32.ir_value(loc=loc, ip=ip),
                df0.ir_value(loc=loc, ip=ip),
                df1.ir_value(loc=loc, ip=ip),
            ],
            _PTX_DS2_FROM_SPT_PACK_F16,
            "=f,r,f,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    _PTX_BIT_TRANSPOSE_32X32 = (
        "{\n"
        "  .reg .b32 _x, _y, _ys, _yl, _a, _b, _c, _m;\n"
        "  .reg .pred _p;\n"
        "  mov.b32 _x, $1;\n"
        "  shfl.sync.bfly.b32 _y, _x, 1, 31, 0xffffffff;\n"
        "  and.b32 _m, $2, 1;\n"
        "  setp.ne.u32 _p, _m, 0;\n"
        "  shr.b32 _ys, _y, 1;\n"
        "  shl.b32 _yl, _y, 1;\n"
        "  selp.b32 _a, _ys, _x, _p;\n"
        "  selp.b32 _b, _x, _yl, _p;\n"
        "  mov.b32 _c, 0x55555555;\n"
        "  lop3.b32 _x, _a, _b, _c, 0xe4;\n"
        "  shfl.sync.bfly.b32 _y, _x, 2, 31, 0xffffffff;\n"
        "  and.b32 _m, $2, 2;\n"
        "  setp.ne.u32 _p, _m, 0;\n"
        "  shr.b32 _ys, _y, 2;\n"
        "  shl.b32 _yl, _y, 2;\n"
        "  selp.b32 _a, _ys, _x, _p;\n"
        "  selp.b32 _b, _x, _yl, _p;\n"
        "  mov.b32 _c, 0x33333333;\n"
        "  lop3.b32 _x, _a, _b, _c, 0xe4;\n"
        "  shfl.sync.bfly.b32 _y, _x, 4, 31, 0xffffffff;\n"
        "  and.b32 _m, $2, 4;\n"
        "  setp.ne.u32 _p, _m, 0;\n"
        "  shr.b32 _ys, _y, 4;\n"
        "  shl.b32 _yl, _y, 4;\n"
        "  selp.b32 _a, _ys, _x, _p;\n"
        "  selp.b32 _b, _x, _yl, _p;\n"
        "  mov.b32 _c, 0x0f0f0f0f;\n"
        "  lop3.b32 _x, _a, _b, _c, 0xe4;\n"
        "  shfl.sync.bfly.b32 _y, _x, 8, 31, 0xffffffff;\n"
        "  and.b32 _m, $2, 8;\n"
        "  setp.ne.u32 _p, _m, 0;\n"
        "  shr.b32 _ys, _y, 8;\n"
        "  shl.b32 _yl, _y, 8;\n"
        "  selp.b32 _a, _ys, _x, _p;\n"
        "  selp.b32 _b, _x, _yl, _p;\n"
        "  mov.b32 _c, 0x00ff00ff;\n"
        "  lop3.b32 _x, _a, _b, _c, 0xe4;\n"
        "  shfl.sync.bfly.b32 _y, _x, 16, 31, 0xffffffff;\n"
        "  and.b32 _m, $2, 16;\n"
        "  setp.ne.u32 _p, _m, 0;\n"
        "  shr.b32 _ys, _y, 16;\n"
        "  shl.b32 _yl, _y, 16;\n"
        "  selp.b32 _a, _ys, _x, _p;\n"
        "  selp.b32 _b, _x, _yl, _p;\n"
        "  mov.b32 _c, 0x0000ffff;\n"
        "  lop3.b32 $0, _a, _b, _c, 0xe4;\n"
        "}"
    )

    @_dsl_user_op
    def _bit_transpose_32x32_u32(
        val_u32: _cutlass.Uint32,
        lane_i32: _cutlass.Int32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Uint32:
        """5-stage warp-uniform ``0xffffffff`` butterfly transpose of a 32x32 bit matrix."""
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [val_u32.ir_value(loc=loc, ip=ip), lane_i32.ir_value(loc=loc, ip=ip)],
            _PTX_BIT_TRANSPOSE_32X32,
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Uint32(getattr(res, "res", res))

    def _make_masked_exp2_pack2_imm(pair_idx: int, *, is_fp16: bool):
        b0 = hex(1 << (2 * int(pair_idx)))
        b1 = hex(1 << (2 * int(pair_idx) + 1))
        cvt_op = "cvt.rn.f16x2.f32" if is_fp16 else "cvt.rn.bf16x2.f32"
        asm_str = (
            "{\n"
            "  .reg .b32 _m0, _m1, _pk;\n"
            "  .reg .pred _p0, _p1;\n"
            "  .reg .f32 _x0, _x1, _e0, _e1;\n"
            f"  and.b32 _m0, $6, {b0};\n"
            f"  and.b32 _m1, $6, {b1};\n"
            "  setp.ne.u32 _p0, _m0, 0;\n"
            "  setp.ne.u32 _p1, _m1, 0;\n"
            "  fma.rn.f32 _x0, $1, $3, $4;\n"
            "  fma.rn.f32 _x1, $2, $3, $5;\n"
            "  mov.f32 _e0, 0f00000000;\n"
            "  mov.f32 _e1, 0f00000000;\n"
            "  @_p0 ex2.approx.ftz.f32 _e0, _x0;\n"
            "  @_p1 ex2.approx.ftz.f32 _e1, _x1;\n"
            f"  {cvt_op} _pk, _e1, _e0;\n"
            "  mov.b32 $0, _pk;\n"
            "}"
        )

        @_dsl_user_op
        def _op(
            st0: _cutlass.Float32,
            st1: _cutlass.Float32,
            scale_l2: _cutlass.Float32,
            nl0: _cutlass.Float32,
            nl1: _cutlass.Float32,
            mask_u32: _cutlass.Uint32,
            *,
            loc=None,
            ip=None,
        ) -> _cutlass.Float32:
            f32_ty = _mlir_ir.F32Type.get()
            res = _mlir_llvm.inline_asm(
                f32_ty,
                [
                    st0.ir_value(loc=loc, ip=ip),
                    st1.ir_value(loc=loc, ip=ip),
                    scale_l2.ir_value(loc=loc, ip=ip),
                    nl0.ir_value(loc=loc, ip=ip),
                    nl1.ir_value(loc=loc, ip=ip),
                    mask_u32.ir_value(loc=loc, ip=ip),
                ],
                asm_str,
                "=f,f,f,f,f,f,r",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
            return _cutlass.Float32(getattr(res, "res", res))

        return _op

    _MASKED_EXP2_PACK2_BF16 = tuple(_make_masked_exp2_pack2_imm(pi, is_fp16=False) for pi in range(8))
    _MASKED_EXP2_PACK2_F16 = tuple(_make_masked_exp2_pack2_imm(pi, is_fp16=True) for pi in range(8))

    def _make_qsa_mbar_wait(label_tag):
        lbl = f"L_ejk_qsa_mw_{label_tag}"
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

else:  # pragma: no cover
    _REG_INC = None
    _REG_DEC = None
    _MAKE_TMA_A = None
    _MAKE_TMA_B = None
    _MAJOR_MODE = None
