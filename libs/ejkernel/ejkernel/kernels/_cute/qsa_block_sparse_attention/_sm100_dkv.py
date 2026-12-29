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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL 2-CTA ``tcgen05`` QSA sparse ``bwd_dkv`` (``D=256``).

Implements :class:`CuteQsaBwdDKV256Kernel`, a warp-specialized 2-CTA cooperative
``tcgen05.mma`` (``CtaGroup.TWO``, ``cluster=(2, 1, 1)``, ``BN_cluster=256`` =
two adjacent ``128``-KV QSA tiles, ``BM=128`` = two adjacent ``64``-Q QSA
blocks) backward ``dK/dV`` kernel for ``D = 256`` matching the exact buffer,
base-2 ``LSE``, bitmask (``MaskLo/MaskHi/BlockHasMask``), tail-accumulation,
and masking contract of ``qsa_block_sparse_bwd_dkv_tma_d256_sm100_tmem``.

Architecture (512 threads = 4 warpgroups, 224.5 KiB SMEM, 512 TMEM cols, 0 spills):
- **WG3 (warps 12–15, 56 regs):** Async hardware TMA producer (4-stage unified
  ``sQdO`` ring + stationary ``sK``/``sV`` loaded once across all ``G`` query
  heads) and leader-CTA 2-CTA ``tcgen05`` MMA issuer.
- **WG0 (warps 0–3, 80 regs):** Q-columns ``0..63`` (``qb0 = 2*qp``) sparse
  bitmask-gated ``ex2.approx.ftz.f32`` Softmax + fused ``dS`` + coalesced FP32
  ``dK`` epilogue draining persistent TMEM ``dK0``/``dK1``.
- **WG1 (warps 4–7, 208 regs):** Q-columns ``64..127`` (``qb1 = 2*qp + 1``)
  sparse bitmask-gated Softmax + fused ``dS`` + zero-spill ``Repetition.x16``
  register accumulator for ``dV[:, 0:128]`` + coalesced FP32 epilogue.
- **WG2 (warps 8–11, 168 regs):** Dedicated zero-spill ``Repetition.x16``
  register accumulator for ``dV[:, 128:256]`` + coalesced FP32 epilogue.
- **Cluster-uniform ``BlockHasMask`` skipping:** When all four ``(kx0/kx1,
  qb0/qb1)`` QSA block flags are zero, every warp skips the Q-pair with zero
  TMA transfers and zero ``tcgen05`` GEMMs.
- **Hoisted warp-aligned ``MaskLo``/``MaskHi`` loads:** Loaded once per active
  Q-pair outside the ``G``-head loop (8x–12x reuse on Qwen4-MoE/Exp), unpacked
  to 32-bit warp-band masks in registers, and broadcast via ``shfl.sync.idx``.

Note:
    Intentionally omits ``from __future__ import annotations`` so CuTe DSL
    ``@cute.struct``, ``@cute.jit``, and ``@cute.kernel`` inspect live type
    objects at decoration and compilation time.
"""

import functools
import hashlib
import math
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

_QSA_DKV_CACHE_LOCK = threading.Lock()
_QSA_DKV_COMPILED_CACHE = {}
_QSA_DKV_REGISTERED_TARGETS = set()
_QSA_DKV_KEEP_ALIVE = {}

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
def has_blackwell_cute_qsa_dkv_support():
    """Return True when Blackwell SM100/SM103 CuTe DSL ``tcgen05`` QSA ``bwd_dkv`` is available."""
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
        np.dtype(np.int32): _cutlass.Int32,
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
    with _QSA_DKV_CACHE_LOCK:
        if target_name in _QSA_DKV_REGISTERED_TARGETS:
            return
        preinited = preinit_cute_tvm_ffi_cuda_library(compiled)
        last_err = None
        for platform in ("gpu", "cuda", "CUDA", None):
            kwargs = {"allow_cuda_graph": True}
            if platform is not None:
                kwargs["platform"] = platform
            try:
                _jax_tvm_ffi.register_ffi_target(target_name, preinited, **kwargs)
                _QSA_DKV_KEEP_ALIVE[target_name] = preinited
                _QSA_DKV_REGISTERED_TARGETS.add(target_name)
                return
            except TypeError:
                kwargs.pop("allow_cuda_graph", None)
                try:
                    _jax_tvm_ffi.register_ffi_target(target_name, preinited, **kwargs)
                    _QSA_DKV_KEEP_ALIVE[target_name] = preinited
                    _QSA_DKV_REGISTERED_TARGETS.add(target_name)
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

    with _QSA_DKV_CACHE_LOCK:
        cached = _QSA_DKV_COMPILED_CACHE.get(cache_key)

    if cached is None:
        fake_stream = _cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        in_fake = [_make_fake_tensor(s.shape, s.dtype, assumed_align=16) for s in in_sd]
        out_fake = [_make_fake_tensor(s.shape, s.dtype, assumed_align=16) for s in out_sd]
        compiled = _cute.compile(kernel_obj, fake_stream, *in_fake, *out_fake, options=compile_options)
        digest = hashlib.sha256(repr(cache_key).encode("utf-8")).hexdigest()[:24]
        target_name = f"ejkernel_cute_qsa_dkv_{tag}_{digest}"
        _register_tvm_ffi_target(target_name, compiled)
        with _QSA_DKV_CACHE_LOCK:
            _QSA_DKV_COMPILED_CACHE[cache_key] = (target_name, compiled)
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

    _SHFL_F32 = tuple(_make_shfl_idx_f32(_lane) for _lane in range(32))
    _SHFL_U32 = tuple(_make_shfl_idx_u32(_lane) for _lane in range(32))
    _SHFL_I32 = tuple(_make_shfl_idx_i32(_lane) for _lane in range(32))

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
            "  red.relaxed.gpu.global.add.f32 [$1], f0;\n"
            "  red.relaxed.gpu.global.add.f32 [$1+4], f1;\n"
            "  red.relaxed.gpu.global.add.f32 [$1+8], f2;\n"
            "  red.relaxed.gpu.global.add.f32 [$1+12], f3;\n"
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

    _mw_qsa_pfull = _make_qsa_mbar_wait("dkv_pfull")
    _mw_qsa_dstfull = _make_qsa_mbar_wait("dkv_dstfull")
    _mw_qsa_epi_dv2 = _make_qsa_mbar_wait("dkv_epi_dv2")
    _mw_qsa_epi_dk = _make_qsa_mbar_wait("dkv_epi_dk")

    class CuteQsaBwdDKV256Kernel:
        """2-CTA ``cta_group=2`` warp-specialized sparse QSA ``dK/dV`` kernel for ``D=256``."""

        def __init__(
            self,
            *,
            batch,
            q_len,
            kv_len,
            num_heads,
            num_kv_heads,
            idx_heads,
            has_tails,
            causal,
            has_q_pos,
            has_kv_pos,
            has_q_phys,
            has_key_valid,
            has_segments,
            softmax_scale,
            is_fp16,
            is_bshd,
            g_splits=1,
        ):
            self.batch = int(batch)
            self.q_len = int(q_len)
            self.kv_len = int(kv_len)
            self.num_heads = int(num_heads)
            self.num_kv_heads = int(num_kv_heads)
            self.idx_heads = int(idx_heads)
            self.dk = 256
            self.dv = 256
            self.has_tails = bool(has_tails)
            self.causal = bool(causal)
            self.has_q_pos = bool(has_q_pos)
            self.has_kv_pos = bool(has_kv_pos) and self.has_q_pos
            self.need_kv_pos = self.causal and self.has_kv_pos
            self.has_q_phys = bool(has_q_phys)
            self.has_key_valid = bool(has_key_valid)
            self.has_segments = bool(has_segments)
            self.fast_causal_start = self.causal and (not self.has_q_pos) and (not self.has_q_phys)
            self.scale_f = float(softmax_scale)
            self.scale_log2e = float(softmax_scale) * _LOG2E
            self.is_fp16 = bool(is_fp16)
            self.elem_dtype = _cutlass.Float16 if self.is_fp16 else _cutlass.BFloat16
            self.is_bshd = bool(is_bshd)

            self.num_groups = math.lcm(self.idx_heads, self.num_kv_heads)
            self.q_per_group = self.num_heads // self.num_groups
            self.kv_repeat = self.num_groups // self.num_kv_heads
            self.idx_repeat = self.num_groups // self.idx_heads
            self.g_splits = int(g_splits)
            if self.q_per_group % self.g_splits != 0:
                raise ValueError(f"g_splits ({self.g_splits}) must divide q_per_group ({self.q_per_group}).")
            self.g_sub = self.q_per_group // self.g_splits
            self.h_grid = self.num_groups * self.g_splits
            self.use_atomic = (self.kv_repeat > 1) or (self.g_splits > 1)

            self.cta_group = _tcgen05.CtaGroup.TWO
            self.cluster_m = 2
            self.bn_tile = 256  # M-dim of ST/dPT/dV/dK (128 KV rows per CTA = 1 QSA tile)
            self.bn_cta = 128
            self.bm_tile = 128  # N-dim of ST/dPT & K-dim of dV/dK (2 QSA 64-Q blocks)
            self.bk = 64

            self.num_k_qk = 4
            self.num_k_v = 4
            self.num_dk_halves = 2
            self.num_dv_halves = 2

            self.num_threads = 512
            self.tma_warp_id = 12
            self.mma_warp_id = 13
            # 512 thr = 4 WGs of 128 thr; 80 + 208 + 168 + 56 = 512 regs (65,536 regs/SM, 0 spills!)
            self.reg_wg0 = 80
            self.reg_wg1 = 208
            self.reg_wg2 = 168
            self.reg_wg_tma = 56

            # SMEM: sK(64)+sV(64)+sQdO(32, 4 stages)+sPT(32)+sdST(32)+storage(0.4) = 224.4 KiB <= 227 KiB
            self.num_qdo_bufs = 4
            self.tiles_128 = (self.kv_len + _QSA_INV_TILE_K_128 - 1) // _QSA_INV_TILE_K_128
            self.num_qb = (self.q_len + _QSA_BM_64 - 1) // _QSA_BM_64
            self.num_k_tiles = (self.kv_len + self.bn_tile - 1) // self.bn_tile
            self.num_qp_total = (self.q_len + self.bm_tile - 1) // self.bm_tile
            self.use_k_grp8 = (self.h_grid >= 8) and (self.num_k_tiles >= 16) and ((self.num_k_tiles % 8) == 0)

            self.kv_slice_tx_bytes = self.bn_tile * self.bk * 2  # 32 KiB / cluster
            self.q_slice_tx_bytes = self.bm_tile * self.bk * 2  # 16 KiB / cluster
            self.tmem_alloc_cols = 512

            kv_mbar_cnt = (self.num_k_qk + self.num_k_v) * 2
            qdo_mbar_cnt = self.num_qdo_bufs * 2

            @_cute.struct
            class _QsaBwdDKV256SharedStorage:
                kv_mbar: _cute.struct.MemRange[_cutlass.Int64, kv_mbar_cnt]
                qdok_mbar: _cute.struct.MemRange[_cutlass.Int64, qdo_mbar_cnt]
                st_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dpt_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dv_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dk_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                ptdst_done_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                pt_full_mbar: _cute.struct.MemRange[_cutlass.Int64, 1]
                dst_full_mbar: _cute.struct.MemRange[_cutlass.Int64, 1]
                epi_mbar0: _cute.struct.MemRange[_cutlass.Int64, 1]
                epi_mbar1: _cute.struct.MemRange[_cutlass.Int64, 1]
                tmem_dealloc_mbar: _cutlass.Int64
                tmem_holding_buf: _cutlass.Int32

            self.shared_storage = _QsaBwdDKV256SharedStorage

        @_cute.kernel
        def kernel(
            self,
            tiled_mma_k_zero: _cute.TiledMma,
            tiled_mma_k_acc: _cute.TiledMma,
            tiled_mma_mn_zero: _cute.TiledMma,
            tiled_mma_mn_acc: _cute.TiledMma,
            tma_atom_k: _cute.CopyAtom,
            tma_tensor_k: _cute.Tensor,
            tma_atom_v: _cute.CopyAtom,
            tma_tensor_v: _cute.Tensor,
            tma_atom_qk: _cute.CopyAtom,
            tma_tensor_qk: _cute.Tensor,
            tma_atom_dok: _cute.CopyAtom,
            tma_tensor_dok: _cute.Tensor,
            tma_atom_domn: _cute.CopyAtom,
            tma_tensor_domn: _cute.Tensor,
            tma_atom_qmn: _cute.CopyAtom,
            tma_tensor_qmn: _cute.Tensor,
            mLSE: _cute.Tensor,
            mDelta: _cute.Tensor,
            mMaskLo: _cute.Tensor,
            mMaskHi: _cute.Tensor,
            mBlockHasMask: _cute.Tensor,
            mQPos: _cute.Tensor,
            mKVPos: _cute.Tensor,
            mKeyValid: _cute.Tensor,
            mQSeg: _cute.Tensor,
            mKVSeg: _cute.Tensor,
            mdK_out: _cute.Tensor,
            mdV_out: _cute.Tensor,
            sK_layout: _cute.ComposedLayout,
            sV_layout: _cute.ComposedLayout,
            sQdOk_layout: _cute.ComposedLayout,
            sQdOmn_layout: _cute.ComposedLayout,
            sPT_layout: _cute.ComposedLayout,
            sdST_layout: _cute.ComposedLayout,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, bidz = _cute.arch.block_idx()
            warp_idx = _cute.arch.make_warp_uniform(_cute.arch.warp_idx())
            cta_rank = _cute.arch.make_warp_uniform(_cute.arch.block_idx_in_cluster())
            is_leader_cta = cta_rank == _cutlass.Int32(0)

            cluster_x = bidx >> _cutlass.Int32(1)
            bz = bidz
            if _cutlass.const_expr(self.use_k_grp8):
                grp_block = cluster_x // _cutlass.Int32(self.h_grid * 8)
                grp_rem = cluster_x - grp_block * _cutlass.Int32(self.h_grid * 8)
                h_idx = grp_rem >> _cutlass.Int32(3)
                k_tile = (grp_block << _cutlass.Int32(3)) + (grp_rem & _cutlass.Int32(7))
            else:
                k_tile = cluster_x // _cutlass.Int32(self.h_grid)
                h_idx = cluster_x - k_tile * _cutlass.Int32(self.h_grid)

            if _cutlass.const_expr(self.g_splits == 1):
                grp = h_idx
                g_base = grp * _cutlass.Int32(self.q_per_group)
            else:
                grp = h_idx // _cutlass.Int32(self.g_splits)
                gs_id = h_idx - grp * _cutlass.Int32(self.g_splits)
                g_base = grp * _cutlass.Int32(self.q_per_group) + gs_id * _cutlass.Int32(self.g_sub)

            if _cutlass.const_expr(self.kv_repeat == 1):
                kv_head = grp
            else:
                kv_head = grp // _cutlass.Int32(self.kv_repeat)
            if _cutlass.const_expr(self.idx_repeat == 1):
                idx_head = grp
            else:
                idx_head = grp // _cutlass.Int32(self.idx_repeat)

            bi = bz * _cutlass.Int32(self.idx_heads) + idx_head
            k_cluster_base = k_tile * _cutlass.Int32(self.bn_tile)
            kx0 = k_tile << _cutlass.Int32(1)
            kx1 = kx0 + _cutlass.Int32(1)
            my_kx = kx0 + cta_rank
            tiles_i32 = _cutlass.Int32(self.tiles_128)
            num_qb_i32 = _cutlass.Int32(self.num_qb)
            my_kx_safe = my_kx
            if my_kx_safe >= tiles_i32:
                my_kx_safe = kx0
            my_k_base = k_cluster_base + cta_rank * _cutlass.Int32(self.bn_cta)

            if _cutlass.const_expr(self.fast_causal_start):
                qp_start = k_cluster_base // _cutlass.Int32(self.bm_tile)
                if qp_start > _cutlass.Int32(self.num_qp_total):
                    qp_start = _cutlass.Int32(self.num_qp_total)
                num_qp_run = _cutlass.Int32(self.num_qp_total) - qp_start
            else:
                qp_start = _cutlass.Int32(0)
                num_qp_run = _cutlass.Int32(self.num_qp_total)

            kv_bh = bz * _cutlass.Int32(self.num_kv_heads) + kv_head

            if _cutlass.const_expr(self.is_bshd and self.batch > 1):
                k_tile_tma = bz * _cutlass.Int32(self.kv_len // self.bn_tile) + k_tile
                q_tile_base_tma = bz * _cutlass.Int32(self.q_len // self.bm_tile)
                q_sub_base_tma = bz * _cutlass.Int32(self.q_len // self.bk)
                kv_slice_id = kv_head
            else:
                k_tile_tma = k_tile
                q_tile_base_tma = _cutlass.Int32(0)
                q_sub_base_tma = _cutlass.Int32(0)
                if _cutlass.const_expr(self.is_bshd):
                    kv_slice_id = kv_head
                else:
                    kv_slice_id = kv_bh

            smem = _cu_utils.SmemAllocator()
            sK = _alloc_smem_tensor(smem, self.elem_dtype, sK_layout, byte_alignment=1024)
            sV = _alloc_smem_tensor(smem, self.elem_dtype, sV_layout, byte_alignment=1024)
            sQdOk = _alloc_smem_tensor(smem, self.elem_dtype, sQdOk_layout, byte_alignment=1024)
            sQdOmn = _alias_smem_tensor(sQdOk, sQdOmn_layout)
            sPT = _alloc_smem_tensor(smem, self.elem_dtype, sPT_layout, byte_alignment=1024)
            sdST = _alloc_smem_tensor(smem, self.elem_dtype, sdST_layout, byte_alignment=1024)
            storage = smem.allocate(self.shared_storage)

            cta_layout_vmnk = _cute.make_layout((self.cluster_m, 1, 1, 1))
            pipe_kv = _cu_pipe.PipelineTmaUmma.create(
                barrier_storage=storage.kv_mbar.data_ptr(),
                num_stages=self.num_k_qk + self.num_k_v,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                tx_count=self.kv_slice_tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_qdok = _cu_pipe.PipelineTmaUmma.create(
                barrier_storage=storage.qdok_mbar.data_ptr(),
                num_stages=self.num_qdo_bufs,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                tx_count=self.q_slice_tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_st = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.st_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_dpt = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.dpt_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_dv = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.dv_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_dk = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.dk_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 256),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_ptdst_done = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.ptdst_done_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )

            tmem_bar = _cu_pipe.NamedBarrier(barrier_id=1, num_threads=self.num_threads)
            wg0_bar = _cu_pipe.NamedBarrier(barrier_id=2, num_threads=128)
            wg1_bar = _cu_pipe.NamedBarrier(barrier_id=3, num_threads=128)
            wg2_bar = _cu_pipe.NamedBarrier(barrier_id=4, num_threads=128)

            pt_full_u32 = _cutlass.Uint32(storage.pt_full_mbar.data_ptr().toint())
            dst_full_u32 = _cutlass.Uint32(storage.dst_full_mbar.data_ptr().toint())
            epi0_u32 = _cutlass.Uint32(storage.epi_mbar0.data_ptr().toint())
            epi1_u32 = _cutlass.Uint32(storage.epi_mbar1.data_ptr().toint())

            if tidx == _cutlass.Int32(0):
                if is_leader_cta:
                    _mbar_init_cnt(pt_full_u32, _cutlass.Uint32(4))
                    _mbar_init_cnt(dst_full_u32, _cutlass.Uint32(4))
                _mbar_init_cnt(epi0_u32, _cutlass.Uint32(1))
                _mbar_init_cnt(epi1_u32, _cutlass.Uint32(1))
                _fence_mbar_init_cluster()

            tmem = _cu_utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_bar,
                allocator_warp_id=self.mma_warp_id,
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            )
            _cute.arch.cluster_arrive_relaxed()
            _cute.arch.cluster_wait()

            tmem.allocate(self.tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_base = tmem.retrieve_ptr(_cutlass.Float32)

            tiled_mma_k_zero.set(_tcgen05.Field.ACCUMULATE, False)
            tiled_mma_k_acc.set(_tcgen05.Field.ACCUMULATE, True)
            tiled_mma_mn_zero.set(_tcgen05.Field.ACCUMULATE, False)
            tiled_mma_mn_acc.set(_tcgen05.Field.ACCUMULATE, True)

            acc_shape_staged = _cute.append(tiled_mma_k_zero.partition_shape_C((self.bn_tile, self.bm_tile)), 4)
            tCt_acc_staged = _cute.make_tensor(tmem_base, tiled_mma_k_zero.make_fragment_C(acc_shape_staged).layout)

            if warp_idx >= _cutlass.Int32(self.tma_warp_id):
                if _cutlass.const_expr(_REG_DEC is not None):
                    _REG_DEC(self.reg_wg_tma)

                if warp_idx == _cutlass.Int32(self.tma_warp_id):
                    if num_qp_run > _cutlass.Int32(0):
                        tma_thr_k = tiled_mma_k_zero.get_slice(cta_rank)
                        tma_thr_mn = tiled_mma_mn_zero.get_slice(cta_rank)
                        tma_sK_grp = _cute.group_modes(sK, 0, 3)
                        tma_sV_grp = _cute.group_modes(sV, 0, 3)
                        tma_sQdOk_grp = _cute.group_modes(sQdOk, 0, 3)
                        tma_sQdOmn_grp = _cute.group_modes(sQdOmn, 0, 3)

                        # Load stationary K and V ONCE across all G query heads & Q-pairs.
                        tma_kv_prod = _cu_pipe.make_pipeline_state(
                            _cu_pipe.PipelineUserType.Producer, self.num_k_qk + self.num_k_v
                        )
                        tma_gK_h = tma_tensor_k[None, None, kv_slice_id]
                        tma_gK_mk = _cute.local_tile(tma_gK_h, (self.bn_tile, self.bk), (k_tile_tma, None))
                        tma_tCgK = tma_thr_k.partition_A(tma_gK_mk)
                        tma_tAsK, tma_tAgK = _cpasync.tma_partition(
                            tma_atom_k, 0, _cute.make_layout(1), tma_sK_grp, _cute.group_modes(tma_tCgK, 0, 3)
                        )
                        for tma_kk_s in _cutlass.range_constexpr(self.num_k_qk):
                            pipe_kv.producer_acquire(tma_kv_prod)
                            tma_bar_k = pipe_kv.producer_get_barrier(tma_kv_prod)
                            _cute.copy(
                                tma_atom_k,
                                tma_tAgK[None, tma_kk_s],
                                tma_tAsK[None, tma_kk_s],
                                tma_bar_ptr=tma_bar_k,
                            )
                            tma_kv_prod.advance()

                        tma_gV_h = tma_tensor_v[None, None, kv_slice_id]
                        tma_gV_mk = _cute.local_tile(tma_gV_h, (self.bn_tile, self.bk), (k_tile_tma, None))
                        tma_tCgV = tma_thr_k.partition_A(tma_gV_mk)
                        tma_tAsV, tma_tAgV = _cpasync.tma_partition(
                            tma_atom_v, 0, _cute.make_layout(1), tma_sV_grp, _cute.group_modes(tma_tCgV, 0, 3)
                        )
                        for tma_kv_s in _cutlass.range_constexpr(self.num_k_v):
                            pipe_kv.producer_acquire(tma_kv_prod)
                            tma_bar_v = pipe_kv.producer_get_barrier(tma_kv_prod)
                            _cute.copy(
                                tma_atom_v,
                                tma_tAgV[None, tma_kv_s],
                                tma_tAsV[None, tma_kv_s],
                                tma_bar_ptr=tma_bar_v,
                            )
                            tma_kv_prod.advance()

                        tma_qdok_prod = _cu_pipe.make_pipeline_state(
                            _cu_pipe.PipelineUserType.Producer, self.num_qdo_bufs
                        )

                        for tma_q_step in _cutlass.range(0, num_qp_run):
                            tma_qp = _cutlass.Int32(self.num_qp_total - 1) - tma_q_step
                            tma_qb0 = tma_qp << _cutlass.Int32(1)
                            tma_qb1 = tma_qb0 + _cutlass.Int32(1)
                            tma_act = _cutlass.Int32(0)
                            if mBlockHasMask[bi, kx0, tma_qb0] != _cutlass.Int32(0):
                                tma_act = _cutlass.Int32(1)
                            if tma_qb1 < num_qb_i32:
                                if mBlockHasMask[bi, kx0, tma_qb1] != _cutlass.Int32(0):
                                    tma_act = _cutlass.Int32(1)
                            if kx1 < tiles_i32:
                                if mBlockHasMask[bi, kx1, tma_qb0] != _cutlass.Int32(0):
                                    tma_act = _cutlass.Int32(1)
                                if tma_qb1 < num_qb_i32:
                                    if mBlockHasMask[bi, kx1, tma_qb1] != _cutlass.Int32(0):
                                        tma_act = _cutlass.Int32(1)

                            tma_g_run = _cutlass.Int32(0)
                            if tma_act != _cutlass.Int32(0):
                                tma_g_run = _cutlass.Int32(self.g_sub)

                            tma_qt_tma = q_tile_base_tma + tma_qp
                            tma_q_sub0 = q_sub_base_tma + (tma_qp << _cutlass.Int32(1))

                            for tma_g_loc in _cutlass.range(0, tma_g_run):
                                tma_by = g_base + tma_g_loc
                                if _cutlass.const_expr(self.is_bshd):
                                    tma_q_sl = tma_by
                                else:
                                    tma_q_sl = bz * _cutlass.Int32(self.num_heads) + tma_by

                                tma_gQk_h = tma_tensor_qk[None, None, tma_q_sl]
                                tma_gQk_nk = _cute.local_tile(tma_gQk_h, (self.bm_tile, self.bk), (tma_qt_tma, None))
                                tma_tCgQk = tma_thr_k.partition_B(tma_gQk_nk)
                                tma_tBsQk, tma_tBgQk = _cpasync.tma_partition(
                                    tma_atom_qk,
                                    0,
                                    _cute.make_layout(1),
                                    tma_sQdOk_grp,
                                    _cute.group_modes(tma_tCgQk, 0, 3),
                                )
                                for tma_kk_d in _cutlass.range_constexpr(self.num_k_qk):
                                    pipe_qdok.producer_acquire(tma_qdok_prod)
                                    tma_bar_qk_d = pipe_qdok.producer_get_barrier(tma_qdok_prod)
                                    _cute.copy(
                                        tma_atom_qk,
                                        tma_tBgQk[None, tma_kk_d],
                                        tma_tBsQk[None, tma_qdok_prod.index],
                                        tma_bar_ptr=tma_bar_qk_d,
                                    )
                                    tma_qdok_prod.advance()

                                tma_gdOk_h = tma_tensor_dok[None, None, tma_q_sl]
                                tma_gdOk_nk = _cute.local_tile(tma_gdOk_h, (self.bm_tile, self.bk), (tma_qt_tma, None))
                                tma_tCgdOk = tma_thr_k.partition_B(tma_gdOk_nk)
                                tma_tBsdOk, tma_tBgdOk = _cpasync.tma_partition(
                                    tma_atom_dok,
                                    0,
                                    _cute.make_layout(1),
                                    tma_sQdOk_grp,
                                    _cute.group_modes(tma_tCgdOk, 0, 3),
                                )
                                for tma_kv_d in _cutlass.range_constexpr(self.num_k_v):
                                    pipe_qdok.producer_acquire(tma_qdok_prod)
                                    tma_bar_dok_d = pipe_qdok.producer_get_barrier(tma_qdok_prod)
                                    _cute.copy(
                                        tma_atom_dok,
                                        tma_tBgdOk[None, tma_kv_d],
                                        tma_tBsdOk[None, tma_qdok_prod.index],
                                        tma_bar_ptr=tma_bar_dok_d,
                                    )
                                    tma_qdok_prod.advance()

                                tma_gdOmn_h = tma_tensor_domn[None, None, tma_q_sl]
                                for tma_vh_d in _cutlass.range_constexpr(self.num_dv_halves):
                                    tma_gdOmn_vh = _cute.local_tile(
                                        tma_gdOmn_h, (self.bm_tile, self.bk), (tma_vh_d, None)
                                    )
                                    tma_tCgdOmn = tma_thr_mn.partition_B(tma_gdOmn_vh)
                                    tma_tBsdOmn, tma_tBgdOmn = _cpasync.tma_partition(
                                        tma_atom_domn,
                                        0,
                                        _cute.make_layout(1),
                                        tma_sQdOmn_grp,
                                        _cute.group_modes(tma_tCgdOmn, 0, 3),
                                    )
                                    for tma_qs_d0 in _cutlass.range_constexpr(2):
                                        pipe_qdok.producer_acquire(tma_qdok_prod)
                                        tma_bar_domn_d = pipe_qdok.producer_get_barrier(tma_qdok_prod)
                                        _cute.copy(
                                            tma_atom_domn,
                                            tma_tBgdOmn[None, tma_q_sub0 + _cutlass.Int32(tma_qs_d0)],
                                            tma_tBsdOmn[None, tma_qdok_prod.index],
                                            tma_bar_ptr=tma_bar_domn_d,
                                        )
                                        tma_qdok_prod.advance()

                                tma_gQmn_h = tma_tensor_qmn[None, None, tma_q_sl]
                                for tma_dh_d in _cutlass.range_constexpr(self.num_dk_halves):
                                    tma_gQmn_dh = _cute.local_tile(tma_gQmn_h, (self.bm_tile, self.bk), (tma_dh_d, None))
                                    tma_tCgQmn = tma_thr_mn.partition_B(tma_gQmn_dh)
                                    tma_tBsQmn, tma_tBgQmn = _cpasync.tma_partition(
                                        tma_atom_qmn,
                                        0,
                                        _cute.make_layout(1),
                                        tma_sQdOmn_grp,
                                        _cute.group_modes(tma_tCgQmn, 0, 3),
                                    )
                                    for tma_qs_d1 in _cutlass.range_constexpr(2):
                                        pipe_qdok.producer_acquire(tma_qdok_prod)
                                        tma_bar_qmn_d = pipe_qdok.producer_get_barrier(tma_qdok_prod)
                                        _cute.copy(
                                            tma_atom_qmn,
                                            tma_tBgQmn[None, tma_q_sub0 + _cutlass.Int32(tma_qs_d1)],
                                            tma_tBsQmn[None, tma_qdok_prod.index],
                                            tma_bar_ptr=tma_bar_qmn_d,
                                        )
                                        tma_qdok_prod.advance()

                elif warp_idx == _cutlass.Int32(self.mma_warp_id):
                    if is_leader_cta & (num_qp_run > _cutlass.Int32(0)):
                        mma_kv_cons = _cu_pipe.make_pipeline_state(
                            _cu_pipe.PipelineUserType.Consumer, self.num_k_qk + self.num_k_v
                        )
                        mma_qdok_cons = _cu_pipe.make_pipeline_state(
                            _cu_pipe.PipelineUserType.Consumer, self.num_qdo_bufs
                        )
                        mma_st_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        mma_dpt_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        mma_dv_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        mma_dk_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        mma_ptdst_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)

                        mma_tCrK = tiled_mma_k_zero.make_fragment_A(sK)
                        mma_tCrV = tiled_mma_k_zero.make_fragment_A(sV)
                        mma_tCrQdOk = tiled_mma_k_zero.make_fragment_B(sQdOk)
                        mma_tCrPT = tiled_mma_mn_zero.make_fragment_A(sPT)
                        mma_tCrdST = tiled_mma_mn_zero.make_fragment_A(sdST)
                        mma_tCrQdOmn = tiled_mma_mn_zero.make_fragment_B(sQdOmn)
                        mma_num_k_blocks = _cute.size(mma_tCrK, mode=[2])

                        mma_tCt_st = tCt_acc_staged[None, None, None, 0]
                        mma_tCt_dpt = tCt_acc_staged[None, None, None, 1]
                        mma_tCt_dv0 = tCt_acc_staged[None, None, None, 0]
                        mma_tCt_dv1 = tCt_acc_staged[None, None, None, 1]

                        for _mma_s in _cutlass.range_constexpr(self.num_k_qk + self.num_k_v):
                            pipe_kv.consumer_wait(mma_kv_cons)
                            mma_kv_cons.advance()

                        pipe_dk.producer_acquire(mma_dk_prod)
                        mma_active_idx = _cutlass.Int32(0)

                        for mma_q_step in _cutlass.range(0, num_qp_run):
                            mma_qp = _cutlass.Int32(self.num_qp_total - 1) - mma_q_step
                            mma_qb0 = mma_qp << _cutlass.Int32(1)
                            mma_qb1 = mma_qb0 + _cutlass.Int32(1)
                            mma_act = _cutlass.Int32(0)
                            if mBlockHasMask[bi, kx0, mma_qb0] != _cutlass.Int32(0):
                                mma_act = _cutlass.Int32(1)
                            if mma_qb1 < num_qb_i32:
                                if mBlockHasMask[bi, kx0, mma_qb1] != _cutlass.Int32(0):
                                    mma_act = _cutlass.Int32(1)
                            if kx1 < tiles_i32:
                                if mBlockHasMask[bi, kx1, mma_qb0] != _cutlass.Int32(0):
                                    mma_act = _cutlass.Int32(1)
                                if mma_qb1 < num_qb_i32:
                                    if mBlockHasMask[bi, kx1, mma_qb1] != _cutlass.Int32(0):
                                        mma_act = _cutlass.Int32(1)

                            mma_g_run = _cutlass.Int32(0)
                            if mma_act != _cutlass.Int32(0):
                                mma_g_run = _cutlass.Int32(self.g_sub)

                            for _mma_g in _cutlass.range(0, mma_g_run):
                                pipe_dv.producer_acquire(mma_dv_prod)

                                # GEMM 1: ST = K @ Q^T -> stage 0
                                pipe_st.producer_acquire(mma_st_prod)
                                for mma_kk in _cutlass.range_constexpr(self.num_k_qk):
                                    pipe_qdok.consumer_wait(mma_qdok_cons)
                                    mma_tCrK_d = mma_tCrK[None, None, None, mma_kk]
                                    mma_tCrQk_d = mma_tCrQdOk[None, None, None, mma_qdok_cons.index]
                                    if _cutlass.const_expr(mma_kk == 0):
                                        _cute.gemm(
                                            tiled_mma_k_zero,
                                            mma_tCt_st,
                                            mma_tCrK_d[None, None, 0],
                                            mma_tCrQk_d[None, None, 0],
                                            mma_tCt_st,
                                        )
                                        for mma_ki_s0 in _cutlass.range_constexpr(1, mma_num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                mma_tCt_st,
                                                mma_tCrK_d[None, None, mma_ki_s0],
                                                mma_tCrQk_d[None, None, mma_ki_s0],
                                                mma_tCt_st,
                                            )
                                    else:
                                        for mma_ki_s1 in _cutlass.range_constexpr(mma_num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                mma_tCt_st,
                                                mma_tCrK_d[None, None, mma_ki_s1],
                                                mma_tCrQk_d[None, None, mma_ki_s1],
                                                mma_tCt_st,
                                            )
                                    pipe_qdok.consumer_release(mma_qdok_cons)
                                    mma_qdok_cons.advance()
                                pipe_st.producer_commit(mma_st_prod)
                                mma_st_prod.advance()

                                # GEMM 2: dPT = V @ dO^T -> stage 1 (overlaps WG0+WG1 Step A exp2!)
                                pipe_dpt.producer_acquire(mma_dpt_prod)
                                for mma_kv in _cutlass.range_constexpr(self.num_k_v):
                                    pipe_qdok.consumer_wait(mma_qdok_cons)
                                    mma_tCrV_d = mma_tCrV[None, None, None, mma_kv]
                                    mma_tCrdOk_d = mma_tCrQdOk[None, None, None, mma_qdok_cons.index]
                                    if _cutlass.const_expr(mma_kv == 0):
                                        _cute.gemm(
                                            tiled_mma_k_zero,
                                            mma_tCt_dpt,
                                            mma_tCrV_d[None, None, 0],
                                            mma_tCrdOk_d[None, None, 0],
                                            mma_tCt_dpt,
                                        )
                                        for mma_ki_p0 in _cutlass.range_constexpr(1, mma_num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                mma_tCt_dpt,
                                                mma_tCrV_d[None, None, mma_ki_p0],
                                                mma_tCrdOk_d[None, None, mma_ki_p0],
                                                mma_tCt_dpt,
                                            )
                                    else:
                                        for mma_ki_p1 in _cutlass.range_constexpr(mma_num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                mma_tCt_dpt,
                                                mma_tCrV_d[None, None, mma_ki_p1],
                                                mma_tCrdOk_d[None, None, mma_ki_p1],
                                                mma_tCt_dpt,
                                            )
                                    pipe_qdok.consumer_release(mma_qdok_cons)
                                    mma_qdok_cons.advance()
                                pipe_dpt.producer_commit(mma_dpt_prod)
                                mma_dpt_prod.advance()

                                # Wait for sPT ready -> start dV0 (stage 0) in parallel with Step B (dPT->sdST)!
                                _mw_qsa_pfull(pt_full_u32, _cutlass.Uint32(mma_active_idx & _cutlass.Int32(1)))
                                pipe_ptdst_done.producer_acquire(mma_ptdst_prod)

                                # GEMM 3a: dV0 -> stage 0
                                for mma_qs_v0 in _cutlass.range_constexpr(2):
                                    pipe_qdok.consumer_wait(mma_qdok_cons)
                                    mma_tCrPT_v0 = mma_tCrPT[None, None, None, mma_qs_v0]
                                    mma_tCrdOmn_v0 = mma_tCrQdOmn[None, None, None, mma_qdok_cons.index]
                                    if _cutlass.const_expr(mma_qs_v0 == 0):
                                        _cute.gemm(
                                            tiled_mma_mn_zero,
                                            mma_tCt_dv0,
                                            mma_tCrPT_v0[None, None, 0],
                                            mma_tCrdOmn_v0[None, None, 0],
                                            mma_tCt_dv0,
                                        )
                                        for mma_ki_v0a in _cutlass.range_constexpr(1, mma_num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                mma_tCt_dv0,
                                                mma_tCrPT_v0[None, None, mma_ki_v0a],
                                                mma_tCrdOmn_v0[None, None, mma_ki_v0a],
                                                mma_tCt_dv0,
                                            )
                                    else:
                                        for mma_ki_v0b in _cutlass.range_constexpr(mma_num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                mma_tCt_dv0,
                                                mma_tCrPT_v0[None, None, mma_ki_v0b],
                                                mma_tCrdOmn_v0[None, None, mma_ki_v0b],
                                                mma_tCt_dv0,
                                            )
                                    pipe_qdok.consumer_release(mma_qdok_cons)
                                    mma_qdok_cons.advance()

                                # Step B done -> stage 1 (dPT) released and sdST visible!
                                _mw_qsa_dstfull(dst_full_u32, _cutlass.Uint32(mma_active_idx & _cutlass.Int32(1)))

                                # GEMM 3b: dV1 -> stage 1, then wake WG1 & WG2 immediately!
                                for mma_qs_v1 in _cutlass.range_constexpr(2):
                                    pipe_qdok.consumer_wait(mma_qdok_cons)
                                    mma_tCrPT_v1 = mma_tCrPT[None, None, None, mma_qs_v1]
                                    mma_tCrdOmn_v1 = mma_tCrQdOmn[None, None, None, mma_qdok_cons.index]
                                    if _cutlass.const_expr(mma_qs_v1 == 0):
                                        _cute.gemm(
                                            tiled_mma_mn_zero,
                                            mma_tCt_dv1,
                                            mma_tCrPT_v1[None, None, 0],
                                            mma_tCrdOmn_v1[None, None, 0],
                                            mma_tCt_dv1,
                                        )
                                        for mma_ki_v1a in _cutlass.range_constexpr(1, mma_num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                mma_tCt_dv1,
                                                mma_tCrPT_v1[None, None, mma_ki_v1a],
                                                mma_tCrdOmn_v1[None, None, mma_ki_v1a],
                                                mma_tCt_dv1,
                                            )
                                    else:
                                        for mma_ki_v1b in _cutlass.range_constexpr(mma_num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                mma_tCt_dv1,
                                                mma_tCrPT_v1[None, None, mma_ki_v1b],
                                                mma_tCrdOmn_v1[None, None, mma_ki_v1b],
                                                mma_tCt_dv1,
                                            )
                                    pipe_qdok.consumer_release(mma_qdok_cons)
                                    mma_qdok_cons.advance()
                                pipe_dv.producer_commit(mma_dv_prod)
                                mma_dv_prod.advance()

                                # GEMM 4: dK0/dK1 += dST @ Q -> persistent stages 2 & 3 (overlaps dV drain!)
                                for mma_dh in _cutlass.range_constexpr(self.num_dk_halves):
                                    mma_tCt_dk_d = tCt_acc_staged[None, None, None, _cutlass.Int32(2 + mma_dh)]
                                    for mma_qs_k in _cutlass.range_constexpr(2):
                                        pipe_qdok.consumer_wait(mma_qdok_cons)
                                        mma_tCrdST_d = mma_tCrdST[None, None, None, mma_qs_k]
                                        mma_tCrQmn_d = mma_tCrQdOmn[None, None, None, mma_qdok_cons.index]
                                        if (mma_active_idx == _cutlass.Int32(0)) & _cutlass.const_expr(mma_qs_k == 0):
                                            _cute.gemm(
                                                tiled_mma_mn_zero,
                                                mma_tCt_dk_d,
                                                mma_tCrdST_d[None, None, 0],
                                                mma_tCrQmn_d[None, None, 0],
                                                mma_tCt_dk_d,
                                            )
                                            for mma_ki_k0 in _cutlass.range_constexpr(1, mma_num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_mn_acc,
                                                    mma_tCt_dk_d,
                                                    mma_tCrdST_d[None, None, mma_ki_k0],
                                                    mma_tCrQmn_d[None, None, mma_ki_k0],
                                                    mma_tCt_dk_d,
                                                )
                                        else:
                                            for mma_ki_k1 in _cutlass.range_constexpr(mma_num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_mn_acc,
                                                    mma_tCt_dk_d,
                                                    mma_tCrdST_d[None, None, mma_ki_k1],
                                                    mma_tCrQmn_d[None, None, mma_ki_k1],
                                                    mma_tCt_dk_d,
                                                )
                                        pipe_qdok.consumer_release(mma_qdok_cons)
                                        mma_qdok_cons.advance()

                                pipe_ptdst_done.producer_commit(mma_ptdst_prod)
                                mma_ptdst_prod.advance()
                                mma_active_idx = mma_active_idx + _cutlass.Int32(1)

                        pipe_dk.producer_commit(mma_dk_prod)
                        mma_dk_prod.advance()

            elif warp_idx < _cutlass.Int32(4):
                # ---- WG0: Q-cols 0..63 (qb0) Sparse Softmax/dS + FP32 dK Epilogue ----
                if _cutlass.const_expr(_REG_DEC is not None):
                    _REG_DEC(self.reg_wg0)

                w0_tidx = tidx
                w0_st_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                w0_dpt_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                w0_dk_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                w0_ptdst_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)

                w0_sample = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                w0_sub16 = _cute.local_tile(w0_sample, (self.bn_cta, 16), (0, 0))
                w0_atom_t2r = _cute.make_copy_atom(
                    _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x16, pack=_tcgen05.Pack.NONE),
                    _cutlass.Float32,
                )
                w0_tiled_t2r = _tcgen05.make_tmem_copy(w0_atom_t2r, w0_sub16)
                w0_thr_t2r = w0_tiled_t2r.get_slice(w0_tidx)
                w0_c_sub16 = _cute.make_identity_tensor((self.bn_cta, 16))
                w0_tDc = w0_thr_t2r.partition_D(w0_c_sub16)
                w0_row_loc = w0_tDc[0][0]
                w0_tDr_tmp = _cute.make_rmem_tensor(w0_tDc.shape, _cutlass.Float32)

                w0_sPT_base = _cutlass.Uint32(sPT.iterator.toint())
                w0_sdST_base = _cutlass.Uint32(sdST.iterator.toint())
                w0_sPT_row = w0_sPT_base + _cutlass.Uint32(w0_row_loc) * _cutlass.Uint32(128)
                w0_sdST_row = w0_sdST_base + _cutlass.Uint32(w0_row_loc) * _cutlass.Uint32(128)
                w0_sPT_sw = (w0_sPT_row >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)
                w0_sdST_sw = (w0_sdST_row >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)

                w0_my_k = my_k_base + w0_row_loc
                w0_scale_l2 = _cutlass.Float32(self.scale_log2e)
                w0_seq_q = _cutlass.Int32(self.q_len)
                w0_seq_k = _cutlass.Int32(self.kv_len)
                w0_lane_id = w0_tidx & _cutlass.Int32(31)

                # Loop-invariant row-level validity & warp-aligned MaskLo/MaskHi selector
                w0_use_hi_mask = w0_row_loc >> _cutlass.Int32(6)
                w0_is_hi_word = (w0_row_loc >> _cutlass.Int32(5)) & _cutlass.Int32(1)
                w0_my_k_safe = w0_my_k
                if w0_my_k_safe >= w0_seq_k:
                    w0_my_k_safe = _cutlass.Int32(0)
                w0_row_ok = w0_my_k < w0_seq_k
                if _cutlass.const_expr(self.has_key_valid):
                    w0_row_ok = w0_row_ok & (mKeyValid[bz, w0_my_k_safe] != _cutlass.Int32(0))
                w0_my_kv_seg = _cutlass.Int32(0)
                if _cutlass.const_expr(self.has_segments):
                    w0_my_kv_seg = mKVSeg[bz, w0_my_k_safe]
                    w0_row_ok = w0_row_ok & (w0_my_kv_seg >= _cutlass.Int32(0))
                w0_my_kv_pos = _cutlass.Int32(0)
                if _cutlass.const_expr(self.need_kv_pos):
                    w0_my_kv_pos = mKVPos[bz, w0_my_k_safe]
                w0_bit_mask = _cutlass.Uint32(0)
                if w0_row_ok:
                    w0_bit_mask = _bit_mask_u32(w0_row_loc & _cutlass.Int32(31))

                w0_tCt_st_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                w0_tCt_dpt_2d = tCt_acc_staged[None, None, None, 1][(None, None), 0, 0]
                w0_active_cnt = _cutlass.Int32(0)

                for w0_q_step in _cutlass.range(0, num_qp_run):
                    w0_qp = _cutlass.Int32(self.num_qp_total - 1) - w0_q_step
                    w0_qb0 = w0_qp << _cutlass.Int32(1)
                    w0_qb1 = w0_qb0 + _cutlass.Int32(1)
                    w0_act = _cutlass.Int32(0)
                    if mBlockHasMask[bi, kx0, w0_qb0] != _cutlass.Int32(0):
                        w0_act = _cutlass.Int32(1)
                    if w0_qb1 < num_qb_i32:
                        if mBlockHasMask[bi, kx0, w0_qb1] != _cutlass.Int32(0):
                            w0_act = _cutlass.Int32(1)
                    if kx1 < tiles_i32:
                        if mBlockHasMask[bi, kx1, w0_qb0] != _cutlass.Int32(0):
                            w0_act = _cutlass.Int32(1)
                        if w0_qb1 < num_qb_i32:
                            if mBlockHasMask[bi, kx1, w0_qb1] != _cutlass.Int32(0):
                                w0_act = _cutlass.Int32(1)

                    w0_g_run = _cutlass.Int32(0)
                    w0_m_lo_qp = _cutlass.Uint32(0)
                    w0_m_hi_qp = _cutlass.Uint32(0)
                    w0_qseg_lo = _cutlass.Int32(-1)
                    w0_qseg_hi = _cutlass.Int32(-1)
                    w0_qpos_lo = _cutlass.Int32(-1)
                    w0_qpos_hi = _cutlass.Int32(-1)
                    w0_q_base = w0_qp * _cutlass.Int32(self.bm_tile)
                    w0_qi_lo = w0_q_base + w0_lane_id
                    w0_qi_hi = w0_qi_lo + _cutlass.Int32(32)
                    w0_qr_lo = bz * w0_seq_q + w0_qi_lo
                    w0_qr_hi = bz * w0_seq_q + w0_qi_hi

                    if w0_act != _cutlass.Int32(0):
                        w0_g_run = _cutlass.Int32(self.g_sub)
                        # Hoist MaskLo/MaskHi & QSeg/QPos loads ONCE across all G_SUB query heads!
                        if (w0_qi_lo < w0_seq_q) & (my_kx < tiles_i32):
                            w0_qok_lo = _cutlass.Int32(1)
                            if _cutlass.const_expr(self.has_segments):
                                w0_qseg_lo = mQSeg[w0_qr_lo]
                                if w0_qseg_lo < _cutlass.Int32(0):
                                    w0_qok_lo = _cutlass.Int32(0)
                            if _cutlass.const_expr(self.need_kv_pos):
                                w0_qpos_lo = mQPos[w0_qr_lo]
                            if w0_qok_lo != _cutlass.Int32(0):
                                w0_raw64_lo = _cutlass.Int64(0)
                                if w0_use_hi_mask != _cutlass.Int32(0):
                                    w0_raw64_lo = mMaskHi[bi, my_kx_safe, w0_qi_lo]
                                else:
                                    w0_raw64_lo = mMaskLo[bi, my_kx_safe, w0_qi_lo]
                                w0_m_lo_qp = _i64_select_u32(w0_raw64_lo, w0_is_hi_word)
                        if (w0_qi_hi < w0_seq_q) & (my_kx < tiles_i32):
                            w0_qok_hi = _cutlass.Int32(1)
                            if _cutlass.const_expr(self.has_segments):
                                w0_qseg_hi = mQSeg[w0_qr_hi]
                                if w0_qseg_hi < _cutlass.Int32(0):
                                    w0_qok_hi = _cutlass.Int32(0)
                            if _cutlass.const_expr(self.need_kv_pos):
                                w0_qpos_hi = mQPos[w0_qr_hi]
                            if w0_qok_hi != _cutlass.Int32(0):
                                w0_raw64_hi = _cutlass.Int64(0)
                                if w0_use_hi_mask != _cutlass.Int32(0):
                                    w0_raw64_hi = mMaskHi[bi, my_kx_safe, w0_qi_hi]
                                else:
                                    w0_raw64_hi = mMaskLo[bi, my_kx_safe, w0_qi_hi]
                                w0_m_hi_qp = _i64_select_u32(w0_raw64_hi, w0_is_hi_word)

                    for w0_g_loc in _cutlass.range(0, w0_g_run):
                        w0_by = g_base + w0_g_loc

                        # Pure-register LSE/Delta load (cols 0..63, base-2 LSE <= -1e29 masks row)
                        w0_neg_l_lo = _cutlass.Float32(0.0)
                        w0_d_lo = _cutlass.Float32(0.0)
                        w0_m_lo = _cutlass.Uint32(0)
                        if w0_qi_lo < w0_seq_q:
                            w0_lr_lo = mLSE[w0_qr_lo, w0_by]
                            if w0_lr_lo > _cutlass.Float32(-1.0e29):
                                w0_neg_l_lo = _cutlass.Float32(0.0) - w0_lr_lo
                                w0_d_lo = mDelta[w0_qr_lo, w0_by]
                                w0_m_lo = w0_m_lo_qp
                        w0_neg_l_hi = _cutlass.Float32(0.0)
                        w0_d_hi = _cutlass.Float32(0.0)
                        w0_m_hi = _cutlass.Uint32(0)
                        if w0_qi_hi < w0_seq_q:
                            w0_lr_hi = mLSE[w0_qr_hi, w0_by]
                            if w0_lr_hi > _cutlass.Float32(-1.0e29):
                                w0_neg_l_hi = _cutlass.Float32(0.0) - w0_lr_hi
                                w0_d_hi = mDelta[w0_qr_hi, w0_by]
                                w0_m_hi = w0_m_hi_qp

                        # Step A (overlaps dPT MMA!): bitmask-gated exp2 -> sPT[0:16KiB]
                        pipe_st.consumer_wait(w0_st_cons)
                        if w0_active_cnt >= _cutlass.Int32(1):
                            pipe_ptdst_done.consumer_wait(w0_ptdst_cons)
                            pipe_ptdst_done.consumer_release(w0_ptdst_cons)
                            w0_ptdst_cons.advance()

                        for w0_c16 in _cutlass.range_constexpr(4):
                            w0_tDt_st = w0_thr_t2r.partition_S(
                                _cute.local_tile(w0_tCt_st_2d, (self.bn_cta, 16), (0, w0_c16))
                            )
                            _cute.copy(w0_tiled_t2r, w0_tDt_st, w0_tDr_tmp)
                            _cute.arch.fence_view_async_tmem_load()

                            w0_nl_src = (w0_neg_l_lo, w0_neg_l_lo, w0_neg_l_hi, w0_neg_l_hi)[w0_c16]
                            w0_m_src = (w0_m_lo, w0_m_lo, w0_m_hi, w0_m_hi)[w0_c16]
                            w0_qs_src = (w0_qseg_lo, w0_qseg_lo, w0_qseg_hi, w0_qseg_hi)[w0_c16]
                            w0_qp_src = (w0_qpos_lo, w0_qpos_lo, w0_qpos_hi, w0_qpos_hi)[w0_c16]
                            w0_lane_base = (w0_c16 & 1) * 16

                            for w0_i in _cutlass.range_constexpr(16):
                                w0_lb = w0_lane_base + w0_i
                                w0_bm_i = w0_bit_mask
                                if _cutlass.const_expr(self.has_segments):
                                    w0_bm_i = _eq_mask_u32(w0_my_kv_seg, _SHFL_I32[w0_lb](w0_qs_src), w0_bm_i)
                                if _cutlass.const_expr(self.need_kv_pos):
                                    w0_bm_i = _le_mask_u32(w0_my_kv_pos, _SHFL_I32[w0_lb](w0_qp_src), w0_bm_i)
                                w0_tDr_tmp[w0_i] = _masked_exp2_f32(
                                    w0_tDr_tmp[w0_i],
                                    w0_scale_l2,
                                    _SHFL_F32[w0_lb](w0_nl_src),
                                    _SHFL_U32[w0_lb](w0_m_src),
                                    w0_bm_i,
                                )
                            for w0_h8 in _cutlass.range_constexpr(2):
                                w0_apf = w0_sPT_row + (
                                    (_cutlass.Uint32(w0_c16 * 2 + w0_h8) ^ w0_sPT_sw) * _cutlass.Uint32(16)
                                )
                                w0_b = w0_h8 * 8
                                if _cutlass.const_expr(self.is_fp16):
                                    _cvt8_f16_sts128(
                                        w0_apf,
                                        w0_tDr_tmp[w0_b + 0],
                                        w0_tDr_tmp[w0_b + 1],
                                        w0_tDr_tmp[w0_b + 2],
                                        w0_tDr_tmp[w0_b + 3],
                                        w0_tDr_tmp[w0_b + 4],
                                        w0_tDr_tmp[w0_b + 5],
                                        w0_tDr_tmp[w0_b + 6],
                                        w0_tDr_tmp[w0_b + 7],
                                    )
                                else:
                                    _cvt8_bf16_sts128(
                                        w0_apf,
                                        w0_tDr_tmp[w0_b + 0],
                                        w0_tDr_tmp[w0_b + 1],
                                        w0_tDr_tmp[w0_b + 2],
                                        w0_tDr_tmp[w0_b + 3],
                                        w0_tDr_tmp[w0_b + 4],
                                        w0_tDr_tmp[w0_b + 5],
                                        w0_tDr_tmp[w0_b + 6],
                                        w0_tDr_tmp[w0_b + 7],
                                    )

                        pipe_st.consumer_release(w0_st_cons)
                        w0_st_cons.advance()
                        _cute.arch.fence_view_async_shared()
                        wg0_bar.arrive_and_wait()
                        if w0_tidx == _cutlass.Int32(0):
                            if is_leader_cta:
                                _mbar_arrive_local_release_cta(pt_full_u32)
                            else:
                                _mbar_arrive_cta0_release(pt_full_u32)

                        # Step B (100% hidden under dV0 MMA!): fused P*(dPT-Delta) -> sdST[0:16KiB]
                        pipe_dpt.consumer_wait(w0_dpt_cons)
                        for w0_c16b in _cutlass.range_constexpr(4):
                            w0_tDt_dpt = w0_thr_t2r.partition_S(
                                _cute.local_tile(w0_tCt_dpt_2d, (self.bn_cta, 16), (0, w0_c16b))
                            )
                            _cute.copy(w0_tiled_t2r, w0_tDt_dpt, w0_tDr_tmp)
                            _cute.arch.fence_view_async_tmem_load()
                            w0_d_src = (w0_d_lo, w0_d_lo, w0_d_hi, w0_d_hi)[w0_c16b]
                            w0_dbase = (w0_c16b & 1) * 16
                            for w0_h8b in _cutlass.range_constexpr(2):
                                w0_c8b = w0_c16b * 2 + w0_h8b
                                w0_ap_rd = w0_sPT_row + ((_cutlass.Uint32(w0_c8b) ^ w0_sPT_sw) * _cutlass.Uint32(16))
                                w0_ads_wr = w0_sdST_row + ((_cutlass.Uint32(w0_c8b) ^ w0_sdST_sw) * _cutlass.Uint32(16))
                                w0_bb = w0_h8b * 8
                                w0_dl = w0_dbase + w0_bb
                                if _cutlass.const_expr(self.is_fp16):
                                    _ds8_f16_from_spt_diff_sts128(
                                        w0_ap_rd,
                                        w0_ads_wr,
                                        w0_tDr_tmp[w0_bb + 0] - _SHFL_F32[w0_dl + 0](w0_d_src),
                                        w0_tDr_tmp[w0_bb + 1] - _SHFL_F32[w0_dl + 1](w0_d_src),
                                        w0_tDr_tmp[w0_bb + 2] - _SHFL_F32[w0_dl + 2](w0_d_src),
                                        w0_tDr_tmp[w0_bb + 3] - _SHFL_F32[w0_dl + 3](w0_d_src),
                                        w0_tDr_tmp[w0_bb + 4] - _SHFL_F32[w0_dl + 4](w0_d_src),
                                        w0_tDr_tmp[w0_bb + 5] - _SHFL_F32[w0_dl + 5](w0_d_src),
                                        w0_tDr_tmp[w0_bb + 6] - _SHFL_F32[w0_dl + 6](w0_d_src),
                                        w0_tDr_tmp[w0_bb + 7] - _SHFL_F32[w0_dl + 7](w0_d_src),
                                    )
                                else:
                                    _ds8_bf16_from_spt_diff_sts128(
                                        w0_ap_rd,
                                        w0_ads_wr,
                                        w0_tDr_tmp[w0_bb + 0] - _SHFL_F32[w0_dl + 0](w0_d_src),
                                        w0_tDr_tmp[w0_bb + 1] - _SHFL_F32[w0_dl + 1](w0_d_src),
                                        w0_tDr_tmp[w0_bb + 2] - _SHFL_F32[w0_dl + 2](w0_d_src),
                                        w0_tDr_tmp[w0_bb + 3] - _SHFL_F32[w0_dl + 3](w0_d_src),
                                        w0_tDr_tmp[w0_bb + 4] - _SHFL_F32[w0_dl + 4](w0_d_src),
                                        w0_tDr_tmp[w0_bb + 5] - _SHFL_F32[w0_dl + 5](w0_d_src),
                                        w0_tDr_tmp[w0_bb + 6] - _SHFL_F32[w0_dl + 6](w0_d_src),
                                        w0_tDr_tmp[w0_bb + 7] - _SHFL_F32[w0_dl + 7](w0_d_src),
                                    )
                        pipe_dpt.consumer_release(w0_dpt_cons)
                        w0_dpt_cons.advance()
                        _cute.arch.fence_view_async_shared()
                        wg0_bar.arrive_and_wait()
                        if w0_tidx == _cutlass.Int32(0):
                            if is_leader_cta:
                                _mbar_arrive_local_release_cta(dst_full_u32)
                            else:
                                _mbar_arrive_cta0_release(dst_full_u32)
                        w0_active_cnt = w0_active_cnt + _cutlass.Int32(1)

                if w0_active_cnt > _cutlass.Int32(0):
                    pipe_ptdst_done.consumer_wait(w0_ptdst_cons)
                    pipe_ptdst_done.consumer_release(w0_ptdst_cons)
                    w0_ptdst_cons.advance()

                # Epilogue: wait for WG1 & WG2 to finish using sPT for dV FP32 store, then store dK FP32!
                _mw_qsa_epi_dk(epi1_u32, _cutlass.Uint32(0))
                if num_qp_run > _cutlass.Int32(0):
                    pipe_dk.consumer_wait(w0_dk_cons)

                w0_r_loc_f = w0_tidx >> _cutlass.Int32(4)
                w0_c4_vec = w0_tidx & _cutlass.Int32(15)
                w0_c4_u32 = _cutlass.Uint32(w0_c4_vec)
                w0_c4_col = w0_c4_vec << _cutlass.Int32(2)
                w0_my_cnt = _cutlass.Int32(self.kv_len) - my_k_base
                if w0_my_cnt < _cutlass.Int32(0):
                    w0_my_cnt = _cutlass.Int32(0)
                if w0_my_cnt > _cutlass.Int32(self.bn_cta):
                    w0_my_cnt = _cutlass.Int32(self.bn_cta)

                w0_mdK_base = _cutlass.Int64(mdK_out.iterator.toint())
                w0_k_head_base = (
                    _cutlass.Int64(bz) * _cutlass.Int64(self.kv_len * self.num_kv_heads) + _cutlass.Int64(kv_head)
                ) * _cutlass.Int64(self.dk)
                w0_k_row_stride = _cutlass.Int64(self.num_kv_heads * self.dk)
                w0_scale_f = _cutlass.Float32(self.scale_f)

                if w0_active_cnt > _cutlass.Int32(0):
                    w0_sE_row = w0_sPT_base + _cutlass.Uint32(w0_row_loc) * _cutlass.Uint32(256)
                    w0_sE_sw = _cutlass.Uint32(w0_row_loc) & _cutlass.Uint32(15)
                    for w0_dh in _cutlass.range_constexpr(self.num_dk_halves):
                        w0_tCt_dk_2d = tCt_acc_staged[None, None, None, _cutlass.Int32(2 + w0_dh)][(None, None), 0, 0]
                        for w0_sub64 in _cutlass.range_constexpr(2):
                            for w0_q16 in _cutlass.range_constexpr(4):
                                w0_tDt_dk = w0_thr_t2r.partition_S(
                                    _cute.local_tile(w0_tCt_dk_2d, (self.bn_cta, 16), (0, w0_sub64 * 4 + w0_q16))
                                )
                                _cute.copy(w0_tiled_t2r, w0_tDt_dk, w0_tDr_tmp)
                                _cute.arch.fence_view_async_tmem_load()
                                for w0_k4 in _cutlass.range_constexpr(4):
                                    w0_eaddr = w0_sE_row + (
                                        (_cutlass.Uint32(w0_q16 * 4 + w0_k4) ^ w0_sE_sw) * _cutlass.Uint32(16)
                                    )
                                    w0_eb = w0_k4 * 4
                                    _st_shared_v4_f32(
                                        w0_eaddr,
                                        w0_tDr_tmp[w0_eb + 0] * w0_scale_f,
                                        w0_tDr_tmp[w0_eb + 1] * w0_scale_f,
                                        w0_tDr_tmp[w0_eb + 2] * w0_scale_f,
                                        w0_tDr_tmp[w0_eb + 3] * w0_scale_f,
                                    )
                            wg0_bar.arrive_and_wait()
                            w0_g_col = _cutlass.Int64(w0_dh * 128 + w0_sub64 * 64) + _cutlass.Int64(w0_c4_col)
                            for w0_rb in _cutlass.range_constexpr(16):
                                w0_r = _cutlass.Int32(w0_rb * 8) + w0_r_loc_f
                                if w0_r < w0_my_cnt:
                                    w0_sw_c4 = w0_c4_u32 ^ (_cutlass.Uint32(w0_r) & _cutlass.Uint32(15))
                                    w0_s_addr = (
                                        w0_sPT_base
                                        + _cutlass.Uint32(w0_r) * _cutlass.Uint32(256)
                                        + w0_sw_c4 * _cutlass.Uint32(16)
                                    )
                                    w0_g_addr = w0_mdK_base + (
                                        w0_k_head_base + _cutlass.Int64(my_k_base + w0_r) * w0_k_row_stride + w0_g_col
                                    ) * _cutlass.Int64(4)
                                    if _cutlass.const_expr(self.use_atomic):
                                        _lds128_red_add_f32x4(w0_s_addr, w0_g_addr)
                                    elif _cutlass.const_expr(self.has_tails):
                                        _lds128_add_stg128_f32x4(w0_s_addr, w0_g_addr)
                                    else:
                                        _lds128_stg128(w0_s_addr, w0_g_addr)
                            wg0_bar.arrive_and_wait()
                else:
                    if _cutlass.const_expr((not self.use_atomic) and (not self.has_tails)):
                        for w0_sub_z in _cutlass.range_constexpr(4):
                            w0_g_col_z = _cutlass.Int64(w0_sub_z * 64) + _cutlass.Int64(w0_c4_col)
                            for w0_rb_z in _cutlass.range_constexpr(16):
                                w0_r_z = _cutlass.Int32(w0_rb_z * 8) + w0_r_loc_f
                                if w0_r_z < w0_my_cnt:
                                    _stg128_zero(
                                        w0_mdK_base
                                        + (
                                            w0_k_head_base
                                            + _cutlass.Int64(my_k_base + w0_r_z) * w0_k_row_stride
                                            + w0_g_col_z
                                        )
                                        * _cutlass.Int64(4)
                                    )

                if num_qp_run > _cutlass.Int32(0):
                    pipe_dk.consumer_release(w0_dk_cons)
                    w0_dk_cons.advance()

            elif warp_idx < _cutlass.Int32(8):
                # ---- WG1: Q-cols 64..127 (qb1) Sparse Softmax/dS + dV[:, 0:128] Reg Acc + FP32 Epilogue ----
                if _cutlass.const_expr(_REG_INC is not None):
                    _REG_INC(self.reg_wg1)

                w1_tidx = tidx - _cutlass.Int32(128)
                w1_st_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                w1_dpt_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                w1_ptdst_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                w1_dv_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)

                w1_sample = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                w1_sub16 = _cute.local_tile(w1_sample, (self.bn_cta, 16), (0, 0))
                w1_atom_t2r = _cute.make_copy_atom(
                    _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x16, pack=_tcgen05.Pack.NONE),
                    _cutlass.Float32,
                )
                w1_tiled_t2r = _tcgen05.make_tmem_copy(w1_atom_t2r, w1_sub16)
                w1_thr_t2r = w1_tiled_t2r.get_slice(w1_tidx)
                w1_c_sub16 = _cute.make_identity_tensor((self.bn_cta, 16))
                w1_tDc = w1_thr_t2r.partition_D(w1_c_sub16)
                w1_row_loc = w1_tDc[0][0]
                w1_tDr_tmp = _cute.make_rmem_tensor(w1_tDc.shape, _cutlass.Float32)

                w1_acc0 = _cute.make_rmem_tensor(w1_tDc.shape, _cutlass.Float32)
                w1_acc1 = _cute.make_rmem_tensor(w1_tDc.shape, _cutlass.Float32)
                w1_acc2 = _cute.make_rmem_tensor(w1_tDc.shape, _cutlass.Float32)
                w1_acc3 = _cute.make_rmem_tensor(w1_tDc.shape, _cutlass.Float32)
                w1_acc4 = _cute.make_rmem_tensor(w1_tDc.shape, _cutlass.Float32)
                w1_acc5 = _cute.make_rmem_tensor(w1_tDc.shape, _cutlass.Float32)
                w1_acc6 = _cute.make_rmem_tensor(w1_tDc.shape, _cutlass.Float32)
                w1_acc7 = _cute.make_rmem_tensor(w1_tDc.shape, _cutlass.Float32)
                w1_acc0.fill(_cutlass.Float32(0.0))
                w1_acc1.fill(_cutlass.Float32(0.0))
                w1_acc2.fill(_cutlass.Float32(0.0))
                w1_acc3.fill(_cutlass.Float32(0.0))
                w1_acc4.fill(_cutlass.Float32(0.0))
                w1_acc5.fill(_cutlass.Float32(0.0))
                w1_acc6.fill(_cutlass.Float32(0.0))
                w1_acc7.fill(_cutlass.Float32(0.0))

                w1_sPT_base = _cutlass.Uint32(sPT.iterator.toint())
                w1_sdST_base = _cutlass.Uint32(sdST.iterator.toint())
                w1_sPT_row = w1_sPT_base + _cutlass.Uint32(16384) + _cutlass.Uint32(w1_row_loc) * _cutlass.Uint32(128)
                w1_sdST_row = w1_sdST_base + _cutlass.Uint32(16384) + _cutlass.Uint32(w1_row_loc) * _cutlass.Uint32(128)
                w1_sPT_sw = (w1_sPT_row >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)
                w1_sdST_sw = (w1_sdST_row >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)

                w1_my_k = my_k_base + w1_row_loc
                w1_scale_l2 = _cutlass.Float32(self.scale_log2e)
                w1_seq_q = _cutlass.Int32(self.q_len)
                w1_seq_k = _cutlass.Int32(self.kv_len)
                w1_lane_id = w1_tidx & _cutlass.Int32(31)

                w1_use_hi_mask = w1_row_loc >> _cutlass.Int32(6)
                w1_is_hi_word = (w1_row_loc >> _cutlass.Int32(5)) & _cutlass.Int32(1)
                w1_my_k_safe = w1_my_k
                if w1_my_k_safe >= w1_seq_k:
                    w1_my_k_safe = _cutlass.Int32(0)
                w1_row_ok = w1_my_k < w1_seq_k
                if _cutlass.const_expr(self.has_key_valid):
                    w1_row_ok = w1_row_ok & (mKeyValid[bz, w1_my_k_safe] != _cutlass.Int32(0))
                w1_my_kv_seg = _cutlass.Int32(0)
                if _cutlass.const_expr(self.has_segments):
                    w1_my_kv_seg = mKVSeg[bz, w1_my_k_safe]
                    w1_row_ok = w1_row_ok & (w1_my_kv_seg >= _cutlass.Int32(0))
                w1_my_kv_pos = _cutlass.Int32(0)
                if _cutlass.const_expr(self.need_kv_pos):
                    w1_my_kv_pos = mKVPos[bz, w1_my_k_safe]
                w1_bit_mask = _cutlass.Uint32(0)
                if w1_row_ok:
                    w1_bit_mask = _bit_mask_u32(w1_row_loc & _cutlass.Int32(31))

                w1_tCt_st_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                w1_tCt_dpt_2d = tCt_acc_staged[None, None, None, 1][(None, None), 0, 0]
                w1_active_cnt = _cutlass.Int32(0)

                for w1_q_step in _cutlass.range(0, num_qp_run):
                    w1_qp = _cutlass.Int32(self.num_qp_total - 1) - w1_q_step
                    w1_qb0 = w1_qp << _cutlass.Int32(1)
                    w1_qb1 = w1_qb0 + _cutlass.Int32(1)
                    w1_act = _cutlass.Int32(0)
                    if mBlockHasMask[bi, kx0, w1_qb0] != _cutlass.Int32(0):
                        w1_act = _cutlass.Int32(1)
                    if w1_qb1 < num_qb_i32:
                        if mBlockHasMask[bi, kx0, w1_qb1] != _cutlass.Int32(0):
                            w1_act = _cutlass.Int32(1)
                    if kx1 < tiles_i32:
                        if mBlockHasMask[bi, kx1, w1_qb0] != _cutlass.Int32(0):
                            w1_act = _cutlass.Int32(1)
                        if w1_qb1 < num_qb_i32:
                            if mBlockHasMask[bi, kx1, w1_qb1] != _cutlass.Int32(0):
                                w1_act = _cutlass.Int32(1)

                    w1_g_run = _cutlass.Int32(0)
                    w1_m_lo_qp = _cutlass.Uint32(0)
                    w1_m_hi_qp = _cutlass.Uint32(0)
                    w1_qseg_lo = _cutlass.Int32(-1)
                    w1_qseg_hi = _cutlass.Int32(-1)
                    w1_qpos_lo = _cutlass.Int32(-1)
                    w1_qpos_hi = _cutlass.Int32(-1)
                    w1_q_base = w1_qp * _cutlass.Int32(self.bm_tile)
                    w1_qi_lo = w1_q_base + _cutlass.Int32(64) + w1_lane_id
                    w1_qi_hi = w1_qi_lo + _cutlass.Int32(32)
                    w1_qr_lo = bz * w1_seq_q + w1_qi_lo
                    w1_qr_hi = bz * w1_seq_q + w1_qi_hi

                    if w1_act != _cutlass.Int32(0):
                        w1_g_run = _cutlass.Int32(self.g_sub)
                        if (w1_qi_lo < w1_seq_q) & (my_kx < tiles_i32):
                            w1_qok_lo = _cutlass.Int32(1)
                            if _cutlass.const_expr(self.has_segments):
                                w1_qseg_lo = mQSeg[w1_qr_lo]
                                if w1_qseg_lo < _cutlass.Int32(0):
                                    w1_qok_lo = _cutlass.Int32(0)
                            if _cutlass.const_expr(self.need_kv_pos):
                                w1_qpos_lo = mQPos[w1_qr_lo]
                            if w1_qok_lo != _cutlass.Int32(0):
                                w1_raw64_lo = _cutlass.Int64(0)
                                if w1_use_hi_mask != _cutlass.Int32(0):
                                    w1_raw64_lo = mMaskHi[bi, my_kx_safe, w1_qi_lo]
                                else:
                                    w1_raw64_lo = mMaskLo[bi, my_kx_safe, w1_qi_lo]
                                w1_m_lo_qp = _i64_select_u32(w1_raw64_lo, w1_is_hi_word)
                        if (w1_qi_hi < w1_seq_q) & (my_kx < tiles_i32):
                            w1_qok_hi = _cutlass.Int32(1)
                            if _cutlass.const_expr(self.has_segments):
                                w1_qseg_hi = mQSeg[w1_qr_hi]
                                if w1_qseg_hi < _cutlass.Int32(0):
                                    w1_qok_hi = _cutlass.Int32(0)
                            if _cutlass.const_expr(self.need_kv_pos):
                                w1_qpos_hi = mQPos[w1_qr_hi]
                            if w1_qok_hi != _cutlass.Int32(0):
                                w1_raw64_hi = _cutlass.Int64(0)
                                if w1_use_hi_mask != _cutlass.Int32(0):
                                    w1_raw64_hi = mMaskHi[bi, my_kx_safe, w1_qi_hi]
                                else:
                                    w1_raw64_hi = mMaskLo[bi, my_kx_safe, w1_qi_hi]
                                w1_m_hi_qp = _i64_select_u32(w1_raw64_hi, w1_is_hi_word)

                    for w1_g_loc in _cutlass.range(0, w1_g_run):
                        w1_by = g_base + w1_g_loc

                        # Pure-register LSE/Delta load (cols 64..127)
                        w1_neg_l_lo = _cutlass.Float32(0.0)
                        w1_d_lo = _cutlass.Float32(0.0)
                        w1_m_lo = _cutlass.Uint32(0)
                        if w1_qi_lo < w1_seq_q:
                            w1_lr_lo = mLSE[w1_qr_lo, w1_by]
                            if w1_lr_lo > _cutlass.Float32(-1.0e29):
                                w1_neg_l_lo = _cutlass.Float32(0.0) - w1_lr_lo
                                w1_d_lo = mDelta[w1_qr_lo, w1_by]
                                w1_m_lo = w1_m_lo_qp
                        w1_neg_l_hi = _cutlass.Float32(0.0)
                        w1_d_hi = _cutlass.Float32(0.0)
                        w1_m_hi = _cutlass.Uint32(0)
                        if w1_qi_hi < w1_seq_q:
                            w1_lr_hi = mLSE[w1_qr_hi, w1_by]
                            if w1_lr_hi > _cutlass.Float32(-1.0e29):
                                w1_neg_l_hi = _cutlass.Float32(0.0) - w1_lr_hi
                                w1_d_hi = mDelta[w1_qr_hi, w1_by]
                                w1_m_hi = w1_m_hi_qp

                        # Step A (overlaps dPT MMA!): bitmask-gated exp2 -> sPT[16:32KiB]
                        pipe_st.consumer_wait(w1_st_cons)
                        if w1_active_cnt >= _cutlass.Int32(1):
                            pipe_ptdst_done.consumer_wait(w1_ptdst_cons)
                            pipe_ptdst_done.consumer_release(w1_ptdst_cons)
                            w1_ptdst_cons.advance()

                        for w1_c16 in _cutlass.range_constexpr(4):
                            w1_tDt_st = w1_thr_t2r.partition_S(
                                _cute.local_tile(w1_tCt_st_2d, (self.bn_cta, 16), (0, 4 + w1_c16))
                            )
                            _cute.copy(w1_tiled_t2r, w1_tDt_st, w1_tDr_tmp)
                            _cute.arch.fence_view_async_tmem_load()

                            w1_nl_src = (w1_neg_l_lo, w1_neg_l_lo, w1_neg_l_hi, w1_neg_l_hi)[w1_c16]
                            w1_m_src = (w1_m_lo, w1_m_lo, w1_m_hi, w1_m_hi)[w1_c16]
                            w1_qs_src = (w1_qseg_lo, w1_qseg_lo, w1_qseg_hi, w1_qseg_hi)[w1_c16]
                            w1_qp_src = (w1_qpos_lo, w1_qpos_lo, w1_qpos_hi, w1_qpos_hi)[w1_c16]
                            w1_lane_base = (w1_c16 & 1) * 16

                            for w1_i in _cutlass.range_constexpr(16):
                                w1_lb = w1_lane_base + w1_i
                                w1_bm_i = w1_bit_mask
                                if _cutlass.const_expr(self.has_segments):
                                    w1_bm_i = _eq_mask_u32(w1_my_kv_seg, _SHFL_I32[w1_lb](w1_qs_src), w1_bm_i)
                                if _cutlass.const_expr(self.need_kv_pos):
                                    w1_bm_i = _le_mask_u32(w1_my_kv_pos, _SHFL_I32[w1_lb](w1_qp_src), w1_bm_i)
                                w1_tDr_tmp[w1_i] = _masked_exp2_f32(
                                    w1_tDr_tmp[w1_i],
                                    w1_scale_l2,
                                    _SHFL_F32[w1_lb](w1_nl_src),
                                    _SHFL_U32[w1_lb](w1_m_src),
                                    w1_bm_i,
                                )
                            for w1_h8 in _cutlass.range_constexpr(2):
                                w1_apf = w1_sPT_row + (
                                    (_cutlass.Uint32(w1_c16 * 2 + w1_h8) ^ w1_sPT_sw) * _cutlass.Uint32(16)
                                )
                                w1_b = w1_h8 * 8
                                if _cutlass.const_expr(self.is_fp16):
                                    _cvt8_f16_sts128(
                                        w1_apf,
                                        w1_tDr_tmp[w1_b + 0],
                                        w1_tDr_tmp[w1_b + 1],
                                        w1_tDr_tmp[w1_b + 2],
                                        w1_tDr_tmp[w1_b + 3],
                                        w1_tDr_tmp[w1_b + 4],
                                        w1_tDr_tmp[w1_b + 5],
                                        w1_tDr_tmp[w1_b + 6],
                                        w1_tDr_tmp[w1_b + 7],
                                    )
                                else:
                                    _cvt8_bf16_sts128(
                                        w1_apf,
                                        w1_tDr_tmp[w1_b + 0],
                                        w1_tDr_tmp[w1_b + 1],
                                        w1_tDr_tmp[w1_b + 2],
                                        w1_tDr_tmp[w1_b + 3],
                                        w1_tDr_tmp[w1_b + 4],
                                        w1_tDr_tmp[w1_b + 5],
                                        w1_tDr_tmp[w1_b + 6],
                                        w1_tDr_tmp[w1_b + 7],
                                    )

                        pipe_st.consumer_release(w1_st_cons)
                        w1_st_cons.advance()
                        _cute.arch.fence_view_async_shared()
                        wg1_bar.arrive_and_wait()
                        if w1_tidx == _cutlass.Int32(0):
                            if is_leader_cta:
                                _mbar_arrive_local_release_cta(pt_full_u32)
                            else:
                                _mbar_arrive_cta0_release(pt_full_u32)

                        # Step B (100% hidden under dV0 MMA!): fused P*(dPT-Delta) -> sdST[16:32KiB]
                        pipe_dpt.consumer_wait(w1_dpt_cons)
                        for w1_c16b in _cutlass.range_constexpr(4):
                            w1_tDt_dpt = w1_thr_t2r.partition_S(
                                _cute.local_tile(w1_tCt_dpt_2d, (self.bn_cta, 16), (0, 4 + w1_c16b))
                            )
                            _cute.copy(w1_tiled_t2r, w1_tDt_dpt, w1_tDr_tmp)
                            _cute.arch.fence_view_async_tmem_load()
                            w1_d_src = (w1_d_lo, w1_d_lo, w1_d_hi, w1_d_hi)[w1_c16b]
                            w1_dbase = (w1_c16b & 1) * 16
                            for w1_h8b in _cutlass.range_constexpr(2):
                                w1_c8b = w1_c16b * 2 + w1_h8b
                                w1_ap_rd = w1_sPT_row + ((_cutlass.Uint32(w1_c8b) ^ w1_sPT_sw) * _cutlass.Uint32(16))
                                w1_ads_wr = w1_sdST_row + ((_cutlass.Uint32(w1_c8b) ^ w1_sdST_sw) * _cutlass.Uint32(16))
                                w1_bb = w1_h8b * 8
                                w1_dl = w1_dbase + w1_bb
                                if _cutlass.const_expr(self.is_fp16):
                                    _ds8_f16_from_spt_diff_sts128(
                                        w1_ap_rd,
                                        w1_ads_wr,
                                        w1_tDr_tmp[w1_bb + 0] - _SHFL_F32[w1_dl + 0](w1_d_src),
                                        w1_tDr_tmp[w1_bb + 1] - _SHFL_F32[w1_dl + 1](w1_d_src),
                                        w1_tDr_tmp[w1_bb + 2] - _SHFL_F32[w1_dl + 2](w1_d_src),
                                        w1_tDr_tmp[w1_bb + 3] - _SHFL_F32[w1_dl + 3](w1_d_src),
                                        w1_tDr_tmp[w1_bb + 4] - _SHFL_F32[w1_dl + 4](w1_d_src),
                                        w1_tDr_tmp[w1_bb + 5] - _SHFL_F32[w1_dl + 5](w1_d_src),
                                        w1_tDr_tmp[w1_bb + 6] - _SHFL_F32[w1_dl + 6](w1_d_src),
                                        w1_tDr_tmp[w1_bb + 7] - _SHFL_F32[w1_dl + 7](w1_d_src),
                                    )
                                else:
                                    _ds8_bf16_from_spt_diff_sts128(
                                        w1_ap_rd,
                                        w1_ads_wr,
                                        w1_tDr_tmp[w1_bb + 0] - _SHFL_F32[w1_dl + 0](w1_d_src),
                                        w1_tDr_tmp[w1_bb + 1] - _SHFL_F32[w1_dl + 1](w1_d_src),
                                        w1_tDr_tmp[w1_bb + 2] - _SHFL_F32[w1_dl + 2](w1_d_src),
                                        w1_tDr_tmp[w1_bb + 3] - _SHFL_F32[w1_dl + 3](w1_d_src),
                                        w1_tDr_tmp[w1_bb + 4] - _SHFL_F32[w1_dl + 4](w1_d_src),
                                        w1_tDr_tmp[w1_bb + 5] - _SHFL_F32[w1_dl + 5](w1_d_src),
                                        w1_tDr_tmp[w1_bb + 6] - _SHFL_F32[w1_dl + 6](w1_d_src),
                                        w1_tDr_tmp[w1_bb + 7] - _SHFL_F32[w1_dl + 7](w1_d_src),
                                    )
                        pipe_dpt.consumer_release(w1_dpt_cons)
                        w1_dpt_cons.advance()
                        _cute.arch.fence_view_async_shared()
                        wg1_bar.arrive_and_wait()
                        if w1_tidx == _cutlass.Int32(0):
                            if is_leader_cta:
                                _mbar_arrive_local_release_cta(dst_full_u32)
                            else:
                                _mbar_arrive_cta0_release(dst_full_u32)

                        # Step C: drain dV0 from stage 0 into zero-spill regs (overlaps dK0+dK1 MMA!)
                        pipe_dv.consumer_wait(w1_dv_cons)
                        for w1_v16 in _cutlass.range_constexpr(8):
                            w1_tDt_v = w1_thr_t2r.partition_S(
                                _cute.local_tile(w1_tCt_st_2d, (self.bn_cta, 16), (0, w1_v16))
                            )
                            _cute.copy(w1_tiled_t2r, w1_tDt_v, w1_tDr_tmp)
                            _cute.arch.fence_view_async_tmem_load()
                            if _cutlass.const_expr(w1_v16 == 0):
                                for w1_j in _cutlass.range_constexpr(16):
                                    w1_acc0[w1_j] = w1_acc0[w1_j] + w1_tDr_tmp[w1_j]
                            elif _cutlass.const_expr(w1_v16 == 1):
                                for w1_j in _cutlass.range_constexpr(16):
                                    w1_acc1[w1_j] = w1_acc1[w1_j] + w1_tDr_tmp[w1_j]
                            elif _cutlass.const_expr(w1_v16 == 2):
                                for w1_j in _cutlass.range_constexpr(16):
                                    w1_acc2[w1_j] = w1_acc2[w1_j] + w1_tDr_tmp[w1_j]
                            elif _cutlass.const_expr(w1_v16 == 3):
                                for w1_j in _cutlass.range_constexpr(16):
                                    w1_acc3[w1_j] = w1_acc3[w1_j] + w1_tDr_tmp[w1_j]
                            elif _cutlass.const_expr(w1_v16 == 4):
                                for w1_j in _cutlass.range_constexpr(16):
                                    w1_acc4[w1_j] = w1_acc4[w1_j] + w1_tDr_tmp[w1_j]
                            elif _cutlass.const_expr(w1_v16 == 5):
                                for w1_j in _cutlass.range_constexpr(16):
                                    w1_acc5[w1_j] = w1_acc5[w1_j] + w1_tDr_tmp[w1_j]
                            elif _cutlass.const_expr(w1_v16 == 6):
                                for w1_j in _cutlass.range_constexpr(16):
                                    w1_acc6[w1_j] = w1_acc6[w1_j] + w1_tDr_tmp[w1_j]
                            else:
                                for w1_j in _cutlass.range_constexpr(16):
                                    w1_acc7[w1_j] = w1_acc7[w1_j] + w1_tDr_tmp[w1_j]
                        pipe_dv.consumer_release(w1_dv_cons)
                        w1_dv_cons.advance()
                        w1_active_cnt = w1_active_cnt + _cutlass.Int32(1)

                if w1_active_cnt > _cutlass.Int32(0):
                    pipe_ptdst_done.consumer_wait(w1_ptdst_cons)
                    pipe_ptdst_done.consumer_release(w1_ptdst_cons)
                    w1_ptdst_cons.advance()

                # Epilogue: store dV[:, 0:128] FP32 using sPT[0..32KiB], then signal epi0_u32!
                w1_r_loc_f = w1_tidx >> _cutlass.Int32(4)
                w1_c4_vec = w1_tidx & _cutlass.Int32(15)
                w1_c4_u32 = _cutlass.Uint32(w1_c4_vec)
                w1_c4_col = w1_c4_vec << _cutlass.Int32(2)
                w1_my_cnt = _cutlass.Int32(self.kv_len) - my_k_base
                if w1_my_cnt < _cutlass.Int32(0):
                    w1_my_cnt = _cutlass.Int32(0)
                if w1_my_cnt > _cutlass.Int32(self.bn_cta):
                    w1_my_cnt = _cutlass.Int32(self.bn_cta)

                w1_mdV_base = _cutlass.Int64(mdV_out.iterator.toint())
                w1_v_head_base = (
                    _cutlass.Int64(bz) * _cutlass.Int64(self.kv_len * self.num_kv_heads) + _cutlass.Int64(kv_head)
                ) * _cutlass.Int64(self.dv)
                w1_v_row_stride = _cutlass.Int64(self.num_kv_heads * self.dv)

                if w1_active_cnt > _cutlass.Int32(0):
                    w1_sE_row = w1_sPT_base + _cutlass.Uint32(w1_row_loc) * _cutlass.Uint32(256)
                    w1_sE_sw = _cutlass.Uint32(w1_row_loc) & _cutlass.Uint32(15)

                    # Sub-tile 0: cols 0..63 (w1_acc0..w1_acc3)
                    for w1_k4a in _cutlass.range_constexpr(4):
                        w1_ba = w1_k4a * 4
                        _st_shared_v4_f32(
                            w1_sE_row + ((_cutlass.Uint32(0 + w1_k4a) ^ w1_sE_sw) * _cutlass.Uint32(16)),
                            w1_acc0[w1_ba + 0],
                            w1_acc0[w1_ba + 1],
                            w1_acc0[w1_ba + 2],
                            w1_acc0[w1_ba + 3],
                        )
                        _st_shared_v4_f32(
                            w1_sE_row + ((_cutlass.Uint32(4 + w1_k4a) ^ w1_sE_sw) * _cutlass.Uint32(16)),
                            w1_acc1[w1_ba + 0],
                            w1_acc1[w1_ba + 1],
                            w1_acc1[w1_ba + 2],
                            w1_acc1[w1_ba + 3],
                        )
                        _st_shared_v4_f32(
                            w1_sE_row + ((_cutlass.Uint32(8 + w1_k4a) ^ w1_sE_sw) * _cutlass.Uint32(16)),
                            w1_acc2[w1_ba + 0],
                            w1_acc2[w1_ba + 1],
                            w1_acc2[w1_ba + 2],
                            w1_acc2[w1_ba + 3],
                        )
                        _st_shared_v4_f32(
                            w1_sE_row + ((_cutlass.Uint32(12 + w1_k4a) ^ w1_sE_sw) * _cutlass.Uint32(16)),
                            w1_acc3[w1_ba + 0],
                            w1_acc3[w1_ba + 1],
                            w1_acc3[w1_ba + 2],
                            w1_acc3[w1_ba + 3],
                        )
                    wg1_bar.arrive_and_wait()
                    w1_g_col0 = _cutlass.Int64(w1_c4_col)
                    for w1_rb0 in _cutlass.range_constexpr(16):
                        w1_r0 = _cutlass.Int32(w1_rb0 * 8) + w1_r_loc_f
                        if w1_r0 < w1_my_cnt:
                            w1_sw0 = w1_c4_u32 ^ (_cutlass.Uint32(w1_r0) & _cutlass.Uint32(15))
                            w1_sa0 = (
                                w1_sPT_base
                                + _cutlass.Uint32(w1_r0) * _cutlass.Uint32(256)
                                + w1_sw0 * _cutlass.Uint32(16)
                            )
                            w1_ga0 = w1_mdV_base + (
                                w1_v_head_base + _cutlass.Int64(my_k_base + w1_r0) * w1_v_row_stride + w1_g_col0
                            ) * _cutlass.Int64(4)
                            if _cutlass.const_expr(self.use_atomic):
                                _lds128_red_add_f32x4(w1_sa0, w1_ga0)
                            elif _cutlass.const_expr(self.has_tails):
                                _lds128_add_stg128_f32x4(w1_sa0, w1_ga0)
                            else:
                                _lds128_stg128(w1_sa0, w1_ga0)
                    wg1_bar.arrive_and_wait()

                    # Sub-tile 1: cols 64..127 (w1_acc4..w1_acc7)
                    for w1_k4b in _cutlass.range_constexpr(4):
                        w1_ebb = w1_k4b * 4
                        _st_shared_v4_f32(
                            w1_sE_row + ((_cutlass.Uint32(0 + w1_k4b) ^ w1_sE_sw) * _cutlass.Uint32(16)),
                            w1_acc4[w1_ebb + 0],
                            w1_acc4[w1_ebb + 1],
                            w1_acc4[w1_ebb + 2],
                            w1_acc4[w1_ebb + 3],
                        )
                        _st_shared_v4_f32(
                            w1_sE_row + ((_cutlass.Uint32(4 + w1_k4b) ^ w1_sE_sw) * _cutlass.Uint32(16)),
                            w1_acc5[w1_ebb + 0],
                            w1_acc5[w1_ebb + 1],
                            w1_acc5[w1_ebb + 2],
                            w1_acc5[w1_ebb + 3],
                        )
                        _st_shared_v4_f32(
                            w1_sE_row + ((_cutlass.Uint32(8 + w1_k4b) ^ w1_sE_sw) * _cutlass.Uint32(16)),
                            w1_acc6[w1_ebb + 0],
                            w1_acc6[w1_ebb + 1],
                            w1_acc6[w1_ebb + 2],
                            w1_acc6[w1_ebb + 3],
                        )
                        _st_shared_v4_f32(
                            w1_sE_row + ((_cutlass.Uint32(12 + w1_k4b) ^ w1_sE_sw) * _cutlass.Uint32(16)),
                            w1_acc7[w1_ebb + 0],
                            w1_acc7[w1_ebb + 1],
                            w1_acc7[w1_ebb + 2],
                            w1_acc7[w1_ebb + 3],
                        )
                    wg1_bar.arrive_and_wait()
                    w1_g_col1 = _cutlass.Int64(64) + w1_g_col0
                    for w1_rb1 in _cutlass.range_constexpr(16):
                        w1_r1 = _cutlass.Int32(w1_rb1 * 8) + w1_r_loc_f
                        if w1_r1 < w1_my_cnt:
                            w1_sw1 = w1_c4_u32 ^ (_cutlass.Uint32(w1_r1) & _cutlass.Uint32(15))
                            w1_sa1 = (
                                w1_sPT_base
                                + _cutlass.Uint32(w1_r1) * _cutlass.Uint32(256)
                                + w1_sw1 * _cutlass.Uint32(16)
                            )
                            w1_ga1 = w1_mdV_base + (
                                w1_v_head_base + _cutlass.Int64(my_k_base + w1_r1) * w1_v_row_stride + w1_g_col1
                            ) * _cutlass.Int64(4)
                            if _cutlass.const_expr(self.use_atomic):
                                _lds128_red_add_f32x4(w1_sa1, w1_ga1)
                            elif _cutlass.const_expr(self.has_tails):
                                _lds128_add_stg128_f32x4(w1_sa1, w1_ga1)
                            else:
                                _lds128_stg128(w1_sa1, w1_ga1)
                    wg1_bar.arrive_and_wait()
                else:
                    if _cutlass.const_expr((not self.use_atomic) and (not self.has_tails)):
                        for w1_sub_z in _cutlass.range_constexpr(2):
                            w1_g_col_z = _cutlass.Int64(w1_sub_z * 64) + _cutlass.Int64(w1_c4_col)
                            for w1_rb_z in _cutlass.range_constexpr(16):
                                w1_r_z = _cutlass.Int32(w1_rb_z * 8) + w1_r_loc_f
                                if w1_r_z < w1_my_cnt:
                                    _stg128_zero(
                                        w1_mdV_base
                                        + (
                                            w1_v_head_base
                                            + _cutlass.Int64(my_k_base + w1_r_z) * w1_v_row_stride
                                            + w1_g_col_z
                                        )
                                        * _cutlass.Int64(4)
                                    )

                if w1_tidx == _cutlass.Int32(0):
                    _mbar_arrive_local_release_cta(epi0_u32)

            else:
                # ---- WG2: dV[:, 128:256] Zero-Spill Reg Accumulator + FP32 Epilogue ----
                if _cutlass.const_expr(_REG_INC is not None):
                    _REG_INC(self.reg_wg2)

                w2_tidx = tidx - _cutlass.Int32(256)
                w2_dv_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                w2_sample = tCt_acc_staged[None, None, None, 1][(None, None), 0, 0]
                w2_sub16 = _cute.local_tile(w2_sample, (self.bn_cta, 16), (0, 0))
                w2_atom_t2r = _cute.make_copy_atom(
                    _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x16, pack=_tcgen05.Pack.NONE),
                    _cutlass.Float32,
                )
                w2_tiled_t2r = _tcgen05.make_tmem_copy(w2_atom_t2r, w2_sub16)
                w2_thr_t2r = w2_tiled_t2r.get_slice(w2_tidx)
                w2_c_sub16 = _cute.make_identity_tensor((self.bn_cta, 16))
                w2_tDc = w2_thr_t2r.partition_D(w2_c_sub16)
                w2_row_loc = w2_tDc[0][0]
                w2_tDr_dv = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)

                w2_acc0 = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)
                w2_acc1 = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)
                w2_acc2 = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)
                w2_acc3 = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)
                w2_acc4 = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)
                w2_acc5 = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)
                w2_acc6 = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)
                w2_acc7 = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)
                w2_acc0.fill(_cutlass.Float32(0.0))
                w2_acc1.fill(_cutlass.Float32(0.0))
                w2_acc2.fill(_cutlass.Float32(0.0))
                w2_acc3.fill(_cutlass.Float32(0.0))
                w2_acc4.fill(_cutlass.Float32(0.0))
                w2_acc5.fill(_cutlass.Float32(0.0))
                w2_acc6.fill(_cutlass.Float32(0.0))
                w2_acc7.fill(_cutlass.Float32(0.0))

                w2_tCt_dv1_2d = tCt_acc_staged[None, None, None, 1][(None, None), 0, 0]
                w2_active_cnt = _cutlass.Int32(0)

                for w2_q_step in _cutlass.range(0, num_qp_run):
                    w2_qp = _cutlass.Int32(self.num_qp_total - 1) - w2_q_step
                    w2_qb0 = w2_qp << _cutlass.Int32(1)
                    w2_qb1 = w2_qb0 + _cutlass.Int32(1)
                    w2_act = _cutlass.Int32(0)
                    if mBlockHasMask[bi, kx0, w2_qb0] != _cutlass.Int32(0):
                        w2_act = _cutlass.Int32(1)
                    if w2_qb1 < num_qb_i32:
                        if mBlockHasMask[bi, kx0, w2_qb1] != _cutlass.Int32(0):
                            w2_act = _cutlass.Int32(1)
                    if kx1 < tiles_i32:
                        if mBlockHasMask[bi, kx1, w2_qb0] != _cutlass.Int32(0):
                            w2_act = _cutlass.Int32(1)
                        if w2_qb1 < num_qb_i32:
                            if mBlockHasMask[bi, kx1, w2_qb1] != _cutlass.Int32(0):
                                w2_act = _cutlass.Int32(1)

                    w2_g_run = _cutlass.Int32(0)
                    if w2_act != _cutlass.Int32(0):
                        w2_g_run = _cutlass.Int32(self.g_sub)

                    for _w2_g in _cutlass.range(0, w2_g_run):
                        pipe_dv.consumer_wait(w2_dv_cons)
                        for w2_v16 in _cutlass.range_constexpr(8):
                            w2_tDt_v = w2_thr_t2r.partition_S(
                                _cute.local_tile(w2_tCt_dv1_2d, (self.bn_cta, 16), (0, w2_v16))
                            )
                            _cute.copy(w2_tiled_t2r, w2_tDt_v, w2_tDr_dv)
                            _cute.arch.fence_view_async_tmem_load()
                            if _cutlass.const_expr(w2_v16 == 0):
                                for w2_j in _cutlass.range_constexpr(16):
                                    w2_acc0[w2_j] = w2_acc0[w2_j] + w2_tDr_dv[w2_j]
                            elif _cutlass.const_expr(w2_v16 == 1):
                                for w2_j in _cutlass.range_constexpr(16):
                                    w2_acc1[w2_j] = w2_acc1[w2_j] + w2_tDr_dv[w2_j]
                            elif _cutlass.const_expr(w2_v16 == 2):
                                for w2_j in _cutlass.range_constexpr(16):
                                    w2_acc2[w2_j] = w2_acc2[w2_j] + w2_tDr_dv[w2_j]
                            elif _cutlass.const_expr(w2_v16 == 3):
                                for w2_j in _cutlass.range_constexpr(16):
                                    w2_acc3[w2_j] = w2_acc3[w2_j] + w2_tDr_dv[w2_j]
                            elif _cutlass.const_expr(w2_v16 == 4):
                                for w2_j in _cutlass.range_constexpr(16):
                                    w2_acc4[w2_j] = w2_acc4[w2_j] + w2_tDr_dv[w2_j]
                            elif _cutlass.const_expr(w2_v16 == 5):
                                for w2_j in _cutlass.range_constexpr(16):
                                    w2_acc5[w2_j] = w2_acc5[w2_j] + w2_tDr_dv[w2_j]
                            elif _cutlass.const_expr(w2_v16 == 6):
                                for w2_j in _cutlass.range_constexpr(16):
                                    w2_acc6[w2_j] = w2_acc6[w2_j] + w2_tDr_dv[w2_j]
                            else:
                                for w2_j in _cutlass.range_constexpr(16):
                                    w2_acc7[w2_j] = w2_acc7[w2_j] + w2_tDr_dv[w2_j]
                        pipe_dv.consumer_release(w2_dv_cons)
                        w2_dv_cons.advance()
                        w2_active_cnt = w2_active_cnt + _cutlass.Int32(1)

                _mw_qsa_epi_dv2(epi0_u32, _cutlass.Uint32(0))

                w2_sPT_base = _cutlass.Uint32(sPT.iterator.toint())
                w2_r_loc_f = w2_tidx >> _cutlass.Int32(4)
                w2_c4_vec = w2_tidx & _cutlass.Int32(15)
                w2_c4_u32 = _cutlass.Uint32(w2_c4_vec)
                w2_c4_col = w2_c4_vec << _cutlass.Int32(2)
                w2_my_cnt = _cutlass.Int32(self.kv_len) - my_k_base
                if w2_my_cnt < _cutlass.Int32(0):
                    w2_my_cnt = _cutlass.Int32(0)
                if w2_my_cnt > _cutlass.Int32(self.bn_cta):
                    w2_my_cnt = _cutlass.Int32(self.bn_cta)

                w2_mdV_base = _cutlass.Int64(mdV_out.iterator.toint())
                w2_v_head_base = (
                    _cutlass.Int64(bz) * _cutlass.Int64(self.kv_len * self.num_kv_heads) + _cutlass.Int64(kv_head)
                ) * _cutlass.Int64(self.dv)
                w2_v_row_stride = _cutlass.Int64(self.num_kv_heads * self.dv)

                if w2_active_cnt > _cutlass.Int32(0):
                    w2_sE_row = w2_sPT_base + _cutlass.Uint32(w2_row_loc) * _cutlass.Uint32(256)
                    w2_sE_sw = _cutlass.Uint32(w2_row_loc) & _cutlass.Uint32(15)

                    # Sub-tile 2: cols 128..191 (w2_acc0..w2_acc3)
                    for w2_k4a in _cutlass.range_constexpr(4):
                        w2_ba = w2_k4a * 4
                        _st_shared_v4_f32(
                            w2_sE_row + ((_cutlass.Uint32(0 + w2_k4a) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                            w2_acc0[w2_ba + 0],
                            w2_acc0[w2_ba + 1],
                            w2_acc0[w2_ba + 2],
                            w2_acc0[w2_ba + 3],
                        )
                        _st_shared_v4_f32(
                            w2_sE_row + ((_cutlass.Uint32(4 + w2_k4a) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                            w2_acc1[w2_ba + 0],
                            w2_acc1[w2_ba + 1],
                            w2_acc1[w2_ba + 2],
                            w2_acc1[w2_ba + 3],
                        )
                        _st_shared_v4_f32(
                            w2_sE_row + ((_cutlass.Uint32(8 + w2_k4a) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                            w2_acc2[w2_ba + 0],
                            w2_acc2[w2_ba + 1],
                            w2_acc2[w2_ba + 2],
                            w2_acc2[w2_ba + 3],
                        )
                        _st_shared_v4_f32(
                            w2_sE_row + ((_cutlass.Uint32(12 + w2_k4a) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                            w2_acc3[w2_ba + 0],
                            w2_acc3[w2_ba + 1],
                            w2_acc3[w2_ba + 2],
                            w2_acc3[w2_ba + 3],
                        )
                    wg2_bar.arrive_and_wait()
                    w2_g_col2 = _cutlass.Int64(128) + _cutlass.Int64(w2_c4_col)
                    for w2_rb2 in _cutlass.range_constexpr(16):
                        w2_r2 = _cutlass.Int32(w2_rb2 * 8) + w2_r_loc_f
                        if w2_r2 < w2_my_cnt:
                            w2_sw2 = w2_c4_u32 ^ (_cutlass.Uint32(w2_r2) & _cutlass.Uint32(15))
                            w2_sa2 = (
                                w2_sPT_base
                                + _cutlass.Uint32(w2_r2) * _cutlass.Uint32(256)
                                + w2_sw2 * _cutlass.Uint32(16)
                            )
                            w2_ga2 = w2_mdV_base + (
                                w2_v_head_base + _cutlass.Int64(my_k_base + w2_r2) * w2_v_row_stride + w2_g_col2
                            ) * _cutlass.Int64(4)
                            if _cutlass.const_expr(self.use_atomic):
                                _lds128_red_add_f32x4(w2_sa2, w2_ga2)
                            elif _cutlass.const_expr(self.has_tails):
                                _lds128_add_stg128_f32x4(w2_sa2, w2_ga2)
                            else:
                                _lds128_stg128(w2_sa2, w2_ga2)
                    wg2_bar.arrive_and_wait()

                    # Sub-tile 3: cols 192..255 (w2_acc4..w2_acc7)
                    for w2_k4b in _cutlass.range_constexpr(4):
                        w2_bb = w2_k4b * 4
                        _st_shared_v4_f32(
                            w2_sE_row + ((_cutlass.Uint32(0 + w2_k4b) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                            w2_acc4[w2_bb + 0],
                            w2_acc4[w2_bb + 1],
                            w2_acc4[w2_bb + 2],
                            w2_acc4[w2_bb + 3],
                        )
                        _st_shared_v4_f32(
                            w2_sE_row + ((_cutlass.Uint32(4 + w2_k4b) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                            w2_acc5[w2_bb + 0],
                            w2_acc5[w2_bb + 1],
                            w2_acc5[w2_bb + 2],
                            w2_acc5[w2_bb + 3],
                        )
                        _st_shared_v4_f32(
                            w2_sE_row + ((_cutlass.Uint32(8 + w2_k4b) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                            w2_acc6[w2_bb + 0],
                            w2_acc6[w2_bb + 1],
                            w2_acc6[w2_bb + 2],
                            w2_acc6[w2_bb + 3],
                        )
                        _st_shared_v4_f32(
                            w2_sE_row + ((_cutlass.Uint32(12 + w2_k4b) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                            w2_acc7[w2_bb + 0],
                            w2_acc7[w2_bb + 1],
                            w2_acc7[w2_bb + 2],
                            w2_acc7[w2_bb + 3],
                        )
                    wg2_bar.arrive_and_wait()
                    w2_g_col3 = _cutlass.Int64(192) + _cutlass.Int64(w2_c4_col)
                    for w2_rb3 in _cutlass.range_constexpr(16):
                        w2_r3 = _cutlass.Int32(w2_rb3 * 8) + w2_r_loc_f
                        if w2_r3 < w2_my_cnt:
                            w2_sw3 = w2_c4_u32 ^ (_cutlass.Uint32(w2_r3) & _cutlass.Uint32(15))
                            w2_sa3 = (
                                w2_sPT_base
                                + _cutlass.Uint32(w2_r3) * _cutlass.Uint32(256)
                                + w2_sw3 * _cutlass.Uint32(16)
                            )
                            w2_ga3 = w2_mdV_base + (
                                w2_v_head_base + _cutlass.Int64(my_k_base + w2_r3) * w2_v_row_stride + w2_g_col3
                            ) * _cutlass.Int64(4)
                            if _cutlass.const_expr(self.use_atomic):
                                _lds128_red_add_f32x4(w2_sa3, w2_ga3)
                            elif _cutlass.const_expr(self.has_tails):
                                _lds128_add_stg128_f32x4(w2_sa3, w2_ga3)
                            else:
                                _lds128_stg128(w2_sa3, w2_ga3)
                    wg2_bar.arrive_and_wait()
                else:
                    if _cutlass.const_expr((not self.use_atomic) and (not self.has_tails)):
                        for w2_sub_z in _cutlass.range_constexpr(2):
                            w2_g_col_z = _cutlass.Int64(128 + w2_sub_z * 64) + _cutlass.Int64(w2_c4_col)
                            for w2_rb_z in _cutlass.range_constexpr(16):
                                w2_r_z = _cutlass.Int32(w2_rb_z * 8) + w2_r_loc_f
                                if w2_r_z < w2_my_cnt:
                                    _stg128_zero(
                                        w2_mdV_base
                                        + (
                                            w2_v_head_base
                                            + _cutlass.Int64(my_k_base + w2_r_z) * w2_v_row_stride
                                            + w2_g_col_z
                                        )
                                        * _cutlass.Int64(4)
                                    )

                if w2_tidx == _cutlass.Int32(0):
                    _mbar_arrive_local_release_cta(epi1_u32)

            _cute.arch.cluster_arrive_relaxed()
            _cute.arch.cluster_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_base)

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mQ: _cute.Tensor,
            mK: _cute.Tensor,
            mV: _cute.Tensor,
            mdO: _cute.Tensor,
            mLSE: _cute.Tensor,
            mDelta: _cute.Tensor,
            mMaskLo: _cute.Tensor,
            mMaskHi: _cute.Tensor,
            mBlockHasMask: _cute.Tensor,
            mQPos: _cute.Tensor,
            mKVPos: _cute.Tensor,
            mKeyValid: _cute.Tensor,
            mQSeg: _cute.Tensor,
            mKVSeg: _cute.Tensor,
            _mdK_in: _cute.Tensor,
            _mdV_in: _cute.Tensor,
            mdK_out: _cute.Tensor,
            mdV_out: _cute.Tensor,
        ):
            tiled_mma_k_zero = _make_mma_op_f16_bf16(
                self.elem_dtype,
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_k_acc = _make_mma_op_f16_bf16(
                self.elem_dtype,
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_mn_zero = _make_mma_op_f16_bf16(
                self.elem_dtype,
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.MN,
            )
            tiled_mma_mn_acc = _make_mma_op_f16_bf16(
                self.elem_dtype,
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.MN,
            )

            if _cutlass.const_expr(self.is_bshd):
                mK_mkh = _permute_tensor(mK, [0, 2, 1])
                mV_mkh = _permute_tensor(mV, [0, 2, 1])
                mQk_nkh = _permute_tensor(mQ, [0, 2, 1])
                mdOk_nkh = _permute_tensor(mdO, [0, 2, 1])
                mdOmn_nkh = _permute_tensor(mdO, [2, 0, 1])
                mQmn_nkh = _permute_tensor(mQ, [2, 0, 1])
            else:
                mK_mkh = _permute_tensor(mK, [1, 2, 0])
                mV_mkh = _permute_tensor(mV, [1, 2, 0])
                mQk_nkh = _permute_tensor(mQ, [1, 2, 0])
                mdOk_nkh = _permute_tensor(mdO, [1, 2, 0])
                mdOmn_nkh = _permute_tensor(mdO, [2, 1, 0])
                mQmn_nkh = _permute_tensor(mQ, [2, 1, 0])

            mma_tiler_mnk = (self.bn_tile, self.bm_tile, self.bk)
            sK_layout = _sm100_utils.make_smem_layout_a(tiled_mma_k_zero, mma_tiler_mnk, self.elem_dtype, self.num_k_qk)
            sV_layout = _sm100_utils.make_smem_layout_a(tiled_mma_k_zero, mma_tiler_mnk, self.elem_dtype, self.num_k_v)
            sQdOk_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_k_zero, mma_tiler_mnk, self.elem_dtype, self.num_qdo_bufs
            )
            sQdOmn_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_mn_zero, mma_tiler_mnk, self.elem_dtype, self.num_qdo_bufs
            )
            sPT_layout = _sm100_utils.make_smem_layout_a(tiled_mma_mn_zero, mma_tiler_mnk, self.elem_dtype, 2)
            sdST_layout = _sm100_utils.make_smem_layout_a(tiled_mma_mn_zero, mma_tiler_mnk, self.elem_dtype, 2)

            sK_s0 = _cute.slice_(sK_layout, (None, None, None, 0))
            sV_s0 = _cute.slice_(sV_layout, (None, None, None, 0))
            sQdOk_s0 = _cute.slice_(sQdOk_layout, (None, None, None, 0))
            sQdOmn_s0 = _cute.slice_(sQdOmn_layout, (None, None, None, 0))

            cluster_layout_vmnk = _cute.make_layout((self.cluster_m, 1, 1, 1))
            g2s_op = _cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            tma_atom_k, tma_tensor_k = _MAKE_TMA_A(
                g2s_op, mK_mkh, sK_s0, mma_tiler_mnk, tiled_mma_k_zero, cluster_layout_vmnk.shape
            )
            tma_atom_v, tma_tensor_v = _MAKE_TMA_A(
                g2s_op, mV_mkh, sV_s0, mma_tiler_mnk, tiled_mma_k_zero, cluster_layout_vmnk.shape
            )
            tma_atom_qk, tma_tensor_qk = _MAKE_TMA_B(
                g2s_op, mQk_nkh, sQdOk_s0, mma_tiler_mnk, tiled_mma_k_zero, cluster_layout_vmnk.shape
            )
            tma_atom_dok, tma_tensor_dok = _MAKE_TMA_B(
                g2s_op, mdOk_nkh, sQdOk_s0, mma_tiler_mnk, tiled_mma_k_zero, cluster_layout_vmnk.shape
            )
            tma_atom_domn, tma_tensor_domn = _MAKE_TMA_B(
                g2s_op, mdOmn_nkh, sQdOmn_s0, mma_tiler_mnk, tiled_mma_mn_zero, cluster_layout_vmnk.shape
            )
            tma_atom_qmn, tma_tensor_qmn = _MAKE_TMA_B(
                g2s_op, mQmn_nkh, sQdOmn_s0, mma_tiler_mnk, tiled_mma_mn_zero, cluster_layout_vmnk.shape
            )

            grid_x = self.num_k_tiles * self.h_grid * 2
            self.kernel(
                tiled_mma_k_zero,
                tiled_mma_k_acc,
                tiled_mma_mn_zero,
                tiled_mma_mn_acc,
                tma_atom_k,
                tma_tensor_k,
                tma_atom_v,
                tma_tensor_v,
                tma_atom_qk,
                tma_tensor_qk,
                tma_atom_dok,
                tma_tensor_dok,
                tma_atom_domn,
                tma_tensor_domn,
                tma_atom_qmn,
                tma_tensor_qmn,
                mLSE,
                mDelta,
                mMaskLo,
                mMaskHi,
                mBlockHasMask,
                mQPos,
                mKVPos,
                mKeyValid,
                mQSeg,
                mKVSeg,
                mdK_out,
                mdV_out,
                sK_layout,
                sV_layout,
                sQdOk_layout,
                sQdOmn_layout,
                sPT_layout,
                sdST_layout,
            ).launch(
                grid=(grid_x, 1, self.batch),
                block=(self.num_threads, 1, 1),
                cluster=(self.cluster_m, 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

else:  # pragma: no cover
    CuteQsaBwdDKV256Kernel = None


def get_cute_qsa_bwd_dkv_d256_ffi(
    *,
    batch,
    q_len,
    kv_len,
    num_heads,
    num_kv_heads,
    idx_heads,
    has_tails,
    causal,
    has_q_pos,
    has_kv_pos,
    has_q_phys,
    has_key_valid,
    has_segments,
    softmax_scale,
    dtype,
    g_splits=1,
):
    """Build a cached drop-in CuTe SM100 FFI callable matching TileLang's 17-input QSA ``bwd_dkv`` contract.

    The returned callable accepts the exact 17 positional tensors passed to
    ``_get_bwd_dkv_tma_d256_sm100_tmem_ffi``:
    ``(Q, K, V, dO, LSE, Delta, MaskLo, MaskHi, BlockHasMask, QPos, KVPos,
    QPhys, KeyValid, QSeg, KVSeg, dK_in, dV_in) -> (dK_out, dV_out)``.
    """
    _require_cutlass_sm100()
    dt = jnp.dtype(dtype)
    if dt == jnp.dtype(jnp.bfloat16):
        is_fp16 = False
    elif dt == jnp.dtype(jnp.float16):
        is_fp16 = True
    else:
        raise ValueError(f"CuteQsaBwdDKV256Kernel requires bf16/fp16, got {dt!r}.")

    b = int(batch)
    ql = int(q_len)
    kv = int(kv_len)
    hq = int(num_heads)
    hkv = int(num_kv_heads)
    hidx = int(idx_heads)
    gs = int(g_splits)
    r = b * ql
    b_idx = b * hidx
    tiles = (kv + _QSA_INV_TILE_K_128 - 1) // _QSA_INV_TILE_K_128
    num_qb = (ql + _QSA_BM_64 - 1) // _QSA_BM_64

    use_bhtd = (b > 1) and ((ql % 128) != 0 or (kv % 256) != 0)
    is_bshd = not use_bhtd

    has_q_pos_b = bool(has_q_pos)
    has_kv_pos_b = bool(has_kv_pos) and has_q_pos_b
    has_key_valid_b = bool(has_key_valid)
    has_segments_b = bool(has_segments)

    qpos_shape = (r,) if has_q_pos_b else (1,)
    kvpos_shape = (b, kv) if has_kv_pos_b else (1, 1)
    kval_shape = (b, kv) if has_key_valid_b else (1, 1)
    qseg_shape = (r,) if has_segments_b else (1,)
    kvseg_shape = (b, kv) if has_segments_b else (1, 1)

    if is_bshd:
        q_shape = (b * ql, hq, 256)
        k_shape = (b * kv, hkv, 256)
        v_shape = (b * kv, hkv, 256)
        do_shape = (b * ql, hq, 256)
    else:
        q_shape = (b * hq, ql, 256)
        k_shape = (b * hkv, kv, 256)
        v_shape = (b * hkv, kv, 256)
        do_shape = (b * hq, ql, 256)

    dkv_shape = (b, kv, hkv, 256)
    kernel = CuteQsaBwdDKV256Kernel(
        batch=b,
        q_len=ql,
        kv_len=kv,
        num_heads=hq,
        num_kv_heads=hkv,
        idx_heads=hidx,
        has_tails=bool(has_tails),
        causal=bool(causal),
        has_q_pos=has_q_pos_b,
        has_kv_pos=has_kv_pos_b,
        has_q_phys=bool(has_q_phys),
        has_key_valid=has_key_valid_b,
        has_segments=has_segments_b,
        softmax_scale=float(softmax_scale),
        is_fp16=is_fp16,
        is_bshd=is_bshd,
        g_splits=gs,
    )
    tag = (
        f"d256_{'f16' if is_fp16 else 'bf16'}_{'bshd' if is_bshd else 'bhtd'}"
        f"_b{b}_q{ql}_k{kv}_h{hq}_{hkv}_{hidx}_gs{gs}"
        f"_t{int(bool(has_tails))}_c{int(bool(causal))}"
        f"_qp{int(has_q_pos_b)}_kp{int(has_kv_pos_b)}_ph{int(bool(has_q_phys))}"
        f"_kv{int(has_key_valid_b)}_sg{int(has_segments_b)}"
        f"_s{round(float(softmax_scale), 8)}"
    )

    raw_ffi = _build_cute_qsa_ffi_call(
        kernel,
        in_specs=(
            jax.ShapeDtypeStruct(q_shape, dt),
            jax.ShapeDtypeStruct(k_shape, dt),
            jax.ShapeDtypeStruct(v_shape, dt),
            jax.ShapeDtypeStruct(do_shape, dt),
            jax.ShapeDtypeStruct((r, hq), jnp.float32),
            jax.ShapeDtypeStruct((r, hq), jnp.float32),
            jax.ShapeDtypeStruct((b_idx, tiles, ql), np.int64),
            jax.ShapeDtypeStruct((b_idx, tiles, ql), np.int64),
            jax.ShapeDtypeStruct((b_idx, tiles, num_qb), jnp.int32),
            jax.ShapeDtypeStruct(qpos_shape, jnp.int32),
            jax.ShapeDtypeStruct(kvpos_shape, jnp.int32),
            jax.ShapeDtypeStruct(kval_shape, jnp.int32),
            jax.ShapeDtypeStruct(qseg_shape, jnp.int32),
            jax.ShapeDtypeStruct(kvseg_shape, jnp.int32),
            jax.ShapeDtypeStruct(dkv_shape, jnp.float32),
            jax.ShapeDtypeStruct(dkv_shape, jnp.float32),
        ),
        out_specs=(
            jax.ShapeDtypeStruct(dkv_shape, jnp.float32),
            jax.ShapeDtypeStruct(dkv_shape, jnp.float32),
        ),
        tag=tag,
        input_output_aliases={14: 0, 15: 1},
    )

    def _call(
        q,
        k,
        v,
        do,
        lse,
        delta,
        mask_lo,
        mask_hi,
        block_has_mask,
        q_pos,
        kv_pos,
        q_phys,
        key_valid,
        q_seg,
        kv_seg,
        dk_in,
        dv_in,
    ):
        _ = q_phys
        if is_bshd:
            q_3d = jnp.reshape(q, q_shape)
            k_3d = jnp.reshape(k, k_shape)
            v_3d = jnp.reshape(v, v_shape)
            do_3d = jnp.reshape(do, do_shape)
        else:
            q_3d = jnp.reshape(jnp.transpose(q, (0, 2, 1, 3)), q_shape)
            k_3d = jnp.reshape(jnp.transpose(k, (0, 2, 1, 3)), k_shape)
            v_3d = jnp.reshape(jnp.transpose(v, (0, 2, 1, 3)), v_shape)
            do_3d = jnp.reshape(jnp.transpose(do, (0, 2, 1, 3)), do_shape)
        return raw_ffi(
            q_3d,
            k_3d,
            v_3d,
            do_3d,
            lse,
            delta,
            mask_lo,
            mask_hi,
            block_has_mask,
            q_pos,
            kv_pos,
            key_valid,
            q_seg,
            kv_seg,
            dk_in,
            dv_in,
        )

    return _call


def sm100_cute_qsa_bwd_dkv_d256(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    grad_output: jax.Array,
    lse_log2: jax.Array,
    delta: jax.Array,
    mask_lo: jax.Array,
    mask_hi: jax.Array,
    block_has_mask: jax.Array,
    dk_in: jax.Array,
    dv_in: jax.Array,
    *,
    softmax_scale: float,
    has_tails: bool = False,
    causal: bool = True,
    q_pos: jax.Array | None = None,
    kv_pos: jax.Array | None = None,
    q_phys: jax.Array | None = None,
    key_valid: jax.Array | None = None,
    q_seg: jax.Array | None = None,
    kv_seg: jax.Array | None = None,
    g_splits: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """Execute Blackwell SM100 2-CTA ``tcgen05`` QSA sparse ``bwd_dkv`` for ``D=256``."""
    b, ql, hq, d = map(int, query.shape)
    _, kv, hkv, dv = map(int, key.shape)
    if d != 256 or dv != 256 or int(value.shape[-1]) != 256:
        raise ValueError(f"sm100_cute_qsa_bwd_dkv_d256 requires D=DV=256, got D={d}, DV={value.shape[-1]}.")
    b_idx = int(mask_lo.shape[0])
    if b_idx % b != 0:
        raise ValueError(f"mask_lo.shape[0] ({b_idx}) must be divisible by batch ({b}).")
    hidx = b_idx // b

    has_q_pos = q_pos is not None
    has_kv_pos = has_q_pos and (kv_pos is not None)
    has_q_phys = q_phys is not None
    has_key_valid = key_valid is not None
    has_segments = (q_seg is not None) and (kv_seg is not None)

    q_pos_arr = q_pos.reshape(b * ql) if has_q_pos else jnp.empty((1,), dtype=jnp.int32)
    kv_pos_arr = kv_pos if has_kv_pos else jnp.empty((1, 1), dtype=jnp.int32)
    q_phys_arr = q_phys.reshape(b * ql) if has_q_phys else jnp.empty((1,), dtype=jnp.int32)
    kval_arr = key_valid if has_key_valid else jnp.empty((1, 1), dtype=jnp.int32)
    q_seg_arr = q_seg.reshape(b * ql) if has_segments else jnp.empty((1,), dtype=jnp.int32)
    kv_seg_arr = kv_seg if has_segments else jnp.empty((1, 1), dtype=jnp.int32)

    ffi = get_cute_qsa_bwd_dkv_d256_ffi(
        batch=b,
        q_len=ql,
        kv_len=kv,
        num_heads=hq,
        num_kv_heads=hkv,
        idx_heads=hidx,
        has_tails=bool(has_tails),
        causal=bool(causal),
        has_q_pos=has_q_pos,
        has_kv_pos=has_kv_pos,
        has_q_phys=has_q_phys,
        has_key_valid=has_key_valid,
        has_segments=has_segments,
        softmax_scale=float(softmax_scale),
        dtype=query.dtype,
        g_splits=int(g_splits),
    )
    return ffi(
        query,
        key,
        value,
        grad_output,
        lse_log2,
        delta,
        mask_lo,
        mask_hi,
        block_has_mask,
        q_pos_arr,
        kv_pos_arr,
        q_phys_arr,
        kval_arr,
        q_seg_arr,
        kv_seg_arr,
        dk_in,
        dv_in,
    )


__all__ = (
    "CuteQsaBwdDKV256Kernel",
    "get_cute_qsa_bwd_dkv_d256_ffi",
    "has_blackwell_cute_qsa_dkv_support",
    "sm100_cute_qsa_bwd_dkv_d256",
)
