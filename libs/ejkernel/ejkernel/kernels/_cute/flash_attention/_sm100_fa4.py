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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL 2-CTA ``tcgen05`` FlashAttention-4 kernels.

Implements warp-specialized 2-CTA cooperative ``tcgen05.mma`` (``CtaGroup.TWO``,
``cluster=(2, 1, 1)``, ``mma_tiler_mnk=(256, 128, 64)``) attention kernels with
zero global atomics and zero register spilling:

1. :class:`CuteFa4FwdKernel`:
   2-CTA ``BM_cluster=256 (128/CTA), BN=128`` forward pass overlapping async TMA
   K/V streaming, ``tcgen05`` QK & PV MMAs, 256-thread split-col
   ``ex2.approx.ftz.f32`` online softmax (WG0 + WG1), persistent TMEM ``O``
   accumulation with lazy rescaling, and double-buffered ``sP``. Saves base-2
   ``LSE`` for exact O(N)-memory backward.
2. :class:`CuteFa4BwdDQKernel`:
   Zero-atomic 2-CTA ``BM_cluster=256 (128/CTA), BN=128`` ``dQ`` backward with
   persistent TMEM ``dQ`` accumulators, split-half 256-thread Softmax/dS
   warpgroups (WG0 + WG1), and 1-step lookahead overlapping ``S[k+1]/dP[k+1]``
   with ``exp2 + dS[k]``.
3. :class:`CuteFa4BwdDKVKernel`:
   Zero-atomic GQA-grouped 2-CTA ``BN_cluster=256 (128/CTA), BM=128`` ``dK/dV``
   backward reading ``K/V`` ONCE across all ``G = H // HK`` query heads, with
   pure-register warp-shuffled ``L/Delta``, 8-tile L2-swizzled grid, and three
   zero-bubble TMEM pipelines:
   - Mode 1 (``DK <= 128, DV <= 128``): persistent TMEM ``dK+dV`` (Stages 2 & 3)
     with separate ``ST/dPT`` (Stages 0 & 1) and 1-step lookahead.
   - Mode 1.5 (MLA ``DK > 128, DV <= 128``, e.g. ``192/128``): 384-thread
     persistent TMEM ``dV`` (Stage 1) + ``dK0/dK1`` (Stages 2 & 3), time-shared
     Stage 0 ``ST/dPT`` with 1-step lookahead, 10-stage unified ``sQdO`` ring,
     and ``Ld32x32b.x32`` (zero ``dV`` register drain).
   - Mode 2 (``DV > 128``, e.g. ``D=256``): 512-thread 1-step lookahead with
     persistent ``dK0/dK1`` (Stages 2 & 3), constant Stages 0 (``ST/dV0``) & 1
     (``dPT/dV1``), dedicated ``WG2`` draining ``dV0`` during ``dV1`` and ``WG1``
     draining ``dV1`` during ``ST[idx+1]``, and optional ``g_splits`` atomic
     parallelism (:class:`CuteFa4BwdDKVAtomicKernel`).

Supports ``bfloat16`` with ``DK in {64, 128, 192, 256}``, ``DV in {64, 128, 256}``
(including Qwen3.5 ``D=256``, Kimi-K3 MLA ``(192, 128)``, and Nemotron ``D=128``),
native GQA/MQA/MHA, causal / non-causal masking with configurable ``causal_offset``,
arbitrary unaligned sequence lengths, and both ``BSHD`` and ``BHTD`` layouts.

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

from ....callib._cute_ffi import preinit_cute_tvm_ffi_cuda_library

_LOG2E = 1.4426950408889634
_SUPPORTED_DK = frozenset({64, 128, 192, 256})
_SUPPORTED_DV = frozenset({64, 128, 256})

_FA4_CACHE_LOCK = threading.Lock()
_FA4_COMPILED_CACHE = {}
_FA4_REGISTERED_TARGETS = set()
_FA4_KEEP_ALIVE = {}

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
def has_blackwell_cute_fa4_support():
    """Return True when Blackwell SM100/SM103 CuTe DSL ``tcgen05`` FA4 is available."""
    if not _HAS_CUTLASS_SM100:
        return False
    cc = _get_nvidia_compute_capability()
    return cc is not None and 100 <= cc < 120


def is_cute_fa4_eligible(
    *,
    dtype,
    head_dim_qk,
    head_dim_v,
    num_heads,
    num_kv_heads,
    attention_mask=None,
    bias=None,
    sliding_window=None,
    logits_soft_cap=None,
    softmax_aux=None,
    block_tables=None,
):
    """Return True when inputs qualify for Blackwell SM100 2-CTA ``tcgen05`` FA4."""
    if not has_blackwell_cute_fa4_support():
        return False
    try:
        if jnp.dtype(dtype) != jnp.dtype(jnp.bfloat16):
            return False
    except Exception:
        return False
    if int(head_dim_qk) not in _SUPPORTED_DK or int(head_dim_v) not in _SUPPORTED_DV:
        return False
    if int(num_kv_heads) <= 0 or int(num_heads) <= 0 or (int(num_heads) % int(num_kv_heads)) != 0:
        return False
    return (
        attention_mask is None
        and bias is None
        and sliding_window is None
        and logits_soft_cap is None
        and softmax_aux is None
        and block_tables is None
    )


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
        jnp.dtype(jnp.int32): _cutlass.Int32,
    }
    if dt not in mapping:
        raise TypeError(f"Unsupported CuTe FA4 dtype: {dt}")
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
    with _FA4_CACHE_LOCK:
        if target_name in _FA4_REGISTERED_TARGETS:
            return
        preinited = preinit_cute_tvm_ffi_cuda_library(compiled)
        last_err = None
        for platform in ("gpu", "cuda", "CUDA", None):
            kwargs = {"allow_cuda_graph": True}
            if platform is not None:
                kwargs["platform"] = platform
            try:
                _jax_tvm_ffi.register_ffi_target(target_name, preinited, **kwargs)
                _FA4_KEEP_ALIVE[target_name] = preinited
                _FA4_REGISTERED_TARGETS.add(target_name)
                return
            except TypeError:
                kwargs.pop("allow_cuda_graph", None)
                try:
                    _jax_tvm_ffi.register_ffi_target(target_name, preinited, **kwargs)
                    _FA4_KEEP_ALIVE[target_name] = preinited
                    _FA4_REGISTERED_TARGETS.add(target_name)
                    return
                except Exception as exc:
                    last_err = exc
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"Failed to register CuTe FA4 TVM-FFI target {target_name}: {last_err!r}") from last_err


def _build_cute_fa4_ffi_call(
    kernel_obj,
    *,
    in_specs,
    out_specs,
    tag,
    compile_options="--enable-tvm-ffi",
    input_output_aliases=None,
):
    """Compile and cache a concrete-shape CuTe FA4 TVM-FFI target returning a JAX FFI callable."""
    _require_cutlass_sm100()
    in_sd = tuple(jax.ShapeDtypeStruct(tuple(int(d) for d in s.shape), jnp.dtype(s.dtype)) for s in in_specs)
    out_sd = tuple(jax.ShapeDtypeStruct(tuple(int(d) for d in s.shape), jnp.dtype(s.dtype)) for s in out_specs)
    alias_map = dict(input_output_aliases or {})
    alias_key = tuple(sorted(alias_map.items()))
    cache_key = (
        tag,
        tuple((s.shape, str(s.dtype)) for s in in_sd),
        tuple((s.shape, str(s.dtype)) for s in out_sd),
        compile_options,
        alias_key,
    )

    with _FA4_CACHE_LOCK:
        cached = _FA4_COMPILED_CACHE.get(cache_key)

    if cached is None:
        fake_stream = _cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        in_fake = [_make_fake_tensor(s.shape, s.dtype, assumed_align=16) for s in in_sd]
        out_fake = [_make_fake_tensor(s.shape, s.dtype, assumed_align=16) for s in out_sd]
        compiled = _cute.compile(kernel_obj, fake_stream, *in_fake, *out_fake, options=compile_options)
        digest = hashlib.sha256(repr(cache_key).encode("utf-8")).hexdigest()[:24]
        target_name = f"ejkernel_cute_fa4_{tag}_{digest}"
        _register_tvm_ffi_target(target_name, compiled)
        with _FA4_CACHE_LOCK:
            _FA4_COMPILED_CACHE[cache_key] = (target_name, compiled)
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


def _alias_smem_tensor(base_tensor, layout):
    """Create a tensor view over *base_tensor*'s swizzled SMEM pointer with *layout*."""
    if hasattr(layout, "outer") and hasattr(layout, "inner"):
        return _cute.make_tensor(base_tensor.iterator, layout.outer)
    return _cute.make_tensor(base_tensor.iterator, layout)


if _HAS_CUTLASS_SM100:
    _REG_INC, _REG_DEC = _resolve_reg_alloc_fns()
    _MAKE_TMA_A, _MAKE_TMA_B = _resolve_tma_ab_makers()
    _MAJOR_MODE = _operand_major_mode()

    _PTX_CVT8_NONE = (
        "{\n"
        "  .reg .b32 p0, p1, p2, p3;\n"
        "  cvt.rn.bf16x2.f32 p0, $2, $1;\n"
        "  cvt.rn.bf16x2.f32 p1, $4, $3;\n"
        "  cvt.rn.bf16x2.f32 p2, $6, $5;\n"
        "  cvt.rn.bf16x2.f32 p3, $8, $7;\n"
        "  st.shared::cta.v4.u32 [$0], {p0, p1, p2, p3};\n"
        "}"
    )

    _PTX_DS8_FROM_SPT_DIFF = (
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
    def _fma_f32(
        a: _cutlass.Float32,
        b: _cutlass.Float32,
        c: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [
                a.ir_value(loc=loc, ip=ip),
                b.ir_value(loc=loc, ip=ip),
                c.ir_value(loc=loc, ip=ip),
            ],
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
    def _ds8_from_spt_diff_sts128(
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
            _PTX_DS8_FROM_SPT_DIFF,
            "r,r,f,f,f,f,f,f,f,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    _PTX_DS2_FROM_SPT_PACK_F32 = (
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

    @_dsl_user_op
    def _ds2_from_spt_pack_f32(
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
            _PTX_DS2_FROM_SPT_PACK_F32,
            "=f,r,f,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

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
            "{\n  .reg .u32 z;\n  mov.u32 z, 0;\n  st.global.v4.u32 [$0], {z, z, z, z};\n}",
            "l,~{memory}",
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

    def _make_fa4_mbar_wait(label_tag):
        lbl = f"L_ejk_fa4_mw_{label_tag}"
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

    @_dsl_user_op
    def _st_shared_v4_f32(
        addr_u32: _cutlass.Uint32,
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
                addr_u32.ir_value(loc=loc, ip=ip),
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
    def _lds128_redg128_f32(s_addr_u32: _cutlass.Uint32, g_addr_i64: _cutlass.Int64, *, loc=None, ip=None):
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

    # Distinct mbarrier wait ops (unique PTX labels per call site)
    _mw_fwd_pfull = _make_fa4_mbar_wait("fwd_pfull")
    _mw_fwd_p0full = _make_fa4_mbar_wait("fwd_p0full")
    _mw_fwd_p1full = _make_fa4_mbar_wait("fwd_p1full")

    _mw_dq_dsfull = _make_fa4_mbar_wait("dq_dsfull")

    _mw_dkv_pfull = _make_fa4_mbar_wait("dkv_pfull")
    _mw_dkv_dstfull = _make_fa4_mbar_wait("dkv_dstfull")
    _mw_dkv_epi_dv2 = _make_fa4_mbar_wait("dkv_epidv2")
    _mw_dkv_epi_dk = _make_fa4_mbar_wait("dkv_epidk")

    # =========================================================================
    # 1. Blackwell SM100 2-CTA tcgen05 FlashAttention-4 Forward Kernel
    # =========================================================================

    class CuteFa4FwdKernel:
        """2-CTA ``cta_group=2`` warp-specialized Blackwell SM100 FA4 forward kernel.

        Uses 256-thread split-column Softmax (WG0 cols ``0..63``, WG1 cols
        ``64..127``, 2 warps/scheduler for 100% MUFU ``ex2`` utilization),
        double-buffered TMEM ``S0/S1``, double-buffered SMEM ``sP``, and
        persistent TMEM ``O`` (``O0`` stage 2, ``O1`` stage 3 for ``DV=256``)
        with exact lazy TMEM rescaling (``m_new - m_scale > 8.0``, skipping
        >99.9% of rescaling passes while preserving exact FP32/BF16 softmax
        and base-2 ``LSE``).

        Supports ``DK in {64, 128, 192, 256}``, ``DV in {64, 128, 256}``, GQA/MQA,
        causal/non-causal with ``causal_offset``, unaligned ``S_q / S_k``, and
        both ``BSHD`` and ``BHTD`` layouts.
        """

        def __init__(
            self,
            *,
            batch,
            num_heads,
            num_kv_heads,
            seq_len_q,
            seq_len_k,
            head_dim_qk,
            head_dim_v,
            softmax_scale,
            causal,
            causal_offset,
            is_bshd,
            use_2q_pingpong=None,
        ):
            self.batch = int(batch)
            self.num_heads = int(num_heads)
            self.num_kv_heads = int(num_kv_heads)
            self.gqa = self.num_heads // self.num_kv_heads
            self.seq_len_q = int(seq_len_q)
            self.seq_len_k = int(seq_len_k)
            self.dk = int(head_dim_qk)
            self.dv = int(head_dim_v)
            self.scale_log2e = float(softmax_scale) * _LOG2E
            self.causal = bool(causal)
            self.causal_offset = int(causal_offset)
            self.is_bshd = bool(is_bshd)

            self.cta_group = _tcgen05.CtaGroup.TWO
            self.cluster_m = 2
            self.bm_tile = 256
            self.bm_cta = 128
            self.bn_tile = 128
            self.bk = 64

            self.num_k_qk = self.dk // self.bk
            self.num_v_halves = 2 if self.dv > 128 else 1
            self.dv_valid_half0 = min(128, self.dv)
            self.dv_valid_half1 = max(0, self.dv - 128)
            # 2-Q-Tile Staggered Ping-Pong (BM_cluster=512: WG0->Q0, WG1->Q1,
            # 0 bar_soft, 2x K/V reuse, S0[kt+1]->O0[kt]->S1[kt+1]->O1[kt], 224/224/56 regs).
            # Auto-enabled on Blackwell MLA (DK=192, DV<=128, S_q>=512): certified B300 20.11 ms
            # (1,093 TF/s, -13.4 ms/7L vs W13B)! Falls back cleanly to 1Q for S_q<512 or DV>128.
            auto_2q = (self.dk == 192) and (self.dv <= 128) and (self.seq_len_q >= 512)
            req_2q = auto_2q if use_2q_pingpong is None else bool(use_2q_pingpong)
            self.use_2q_pingpong = req_2q and (self.dv <= 128) and (self.seq_len_q >= 512)
            self.q_slices_total = self.num_k_qk * (2 if self.use_2q_pingpong else 1)
            # 384 threads across ALL head dims (WG0 + WG1 = 256-thr Softmax/Epilogue, WG2 = TMA+MMA)
            self.num_threads = 384
            self.tma_warp_id = 8
            self.mma_warp_id = 9

            # SMEM ring budgets filling up to 224 KiB data SMEM (< 227 KiB B300 opt-in SMEM):
            # 2Q Ping-Pong (DV <= 128, S_q >= 512):
            #   MLA(192,128): sQ0(48)+sQ1(48) + sK(32, 4 bufs) + sV(32, 4 bufs) + sP0/1(64) = 224 KiB
            #   D=128:        sQ0(32)+sQ1(32) + sK(48, 6 bufs) + sV(48, 6 bufs) + sP0/1(64) = 224 KiB
            # 1Q Split-Col (default / DV=256 / S_q < 512):
            #   D=128:        sQ(32) + sK(64, 8 bufs) + sV(64, 8 bufs) + sP(64, 2 stages) = 224 KiB
            #   MLA(192,128): sQ(48) + sK(64, 8 bufs) + sV(48, 6 bufs) + sP(64, 2 stages) = 224 KiB
            #   D=256:        sQ(64) + sK(48, 6 bufs) + sV(48, 6 bufs) + sP(64, 2 stages) = 224 KiB
            avail_kv_kib = 224 - 16 * self.q_slices_total - 64
            if self.use_2q_pingpong:
                k_slots = min(6, max(4, avail_kv_kib // 16))
                v_slots = min(6, max(4, (avail_kv_kib - k_slots * 8) // 8))
            else:
                k_slots = min(8, max(4, (avail_kv_kib // 2 + 7) // 8))
                v_slots = min(8, max(4, (avail_kv_kib - k_slots * 8) // 8))
            self.num_k_bufs = k_slots
            self.num_v_bufs = v_slots
            self.num_p_stages = 2
            self.pv_pipe_stages = 2
            self.num_q_tiles = (self.seq_len_q + self.bm_tile - 1) // self.bm_tile
            self.num_q_pairs = (self.num_q_tiles + 1) // 2
            q_grid_units = self.num_q_pairs if self.use_2q_pingpong else self.num_q_tiles
            # kv_head-outer LPT keeps 1 KV head L2-resident for MHA & large GQA (Nemotron 32:8, Qwen3.5 16:2)
            self.use_kvh_outer = (self.num_kv_heads >= 2) and (
                (q_grid_units >= (8 if self.use_2q_pingpong else 16))
                if self.gqa == 1
                else (q_grid_units * self.gqa >= 64)
            )
            self.num_k_tiles_total = (self.seq_len_k + self.bn_tile - 1) // self.bn_tile
            self.q_slice_tx_bytes = self.bm_tile * self.bk * 2  # 32 KiB / cluster
            self.b_slice_tx_bytes = self.bn_tile * self.bk * 2  # 16 KiB / cluster
            self.tmem_alloc_cols = 512

            # 384 threads (3 WGs -> 168 init regs/thr -> CTA register pool = 3 * 168 = 504 * 128 = 64,512!):
            # 2Q Ping-Pong: WG0(224 INC) + WG1(224 INC) + WG2(56 DEC) = 504*128 = 64,512 exact!
            # 1Q Split-Col: WG0(192 INC) + WG1(192 INC) + WG2(64 DEC) = 448*128 = 57,344 <= 64,512
            if self.use_2q_pingpong:
                self.reg_wg_soft = 224
                self.reg_wg_tma = 56
            else:
                self.reg_wg_soft = 192
                self.reg_wg_tma = 64

            q_mbar_cnt = self.q_slices_total * 2
            k_mbar_cnt = self.num_k_bufs * 2
            v_mbar_cnt = self.num_v_bufs * 2

            @_cute.struct
            class _Fa4FwdSharedStorage:
                q_mbar: _cute.struct.MemRange[_cutlass.Int64, q_mbar_cnt]
                k_mbar: _cute.struct.MemRange[_cutlass.Int64, k_mbar_cnt]
                v_mbar: _cute.struct.MemRange[_cutlass.Int64, v_mbar_cnt]
                s_mbar: _cute.struct.MemRange[_cutlass.Int64, 4]
                pv_mbar: _cute.struct.MemRange[_cutlass.Int64, 4]
                s0_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                s1_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                pv0_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                pv1_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                p_full_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                # [0..127] = WG0 row exchange, [128..255] = WG1 row exchange, [256..259] = double-buffered rescale flags
                s_rm: _cute.struct.MemRange[_cutlass.Float32, 260]
                tmem_dealloc_mbar: _cutlass.Int64
                tmem_holding_buf: _cutlass.Int32

            self.shared_storage = _Fa4FwdSharedStorage

        @_cute.kernel
        def kernel(
            self,
            tiled_mma_qk_zero: _cute.TiledMma,
            tiled_mma_qk_acc: _cute.TiledMma,
            tiled_mma_pv_zero: _cute.TiledMma,
            tiled_mma_pv_acc: _cute.TiledMma,
            tma_atom_q: _cute.CopyAtom,
            tma_tensor_q: _cute.Tensor,
            tma_atom_k: _cute.CopyAtom,
            tma_tensor_k: _cute.Tensor,
            tma_atom_v: _cute.CopyAtom,
            tma_tensor_v: _cute.Tensor,
            mO: _cute.Tensor,
            mL: _cute.Tensor,
            sQ_layout: _cute.ComposedLayout,
            sK_layout: _cute.ComposedLayout,
            sV_layout: _cute.ComposedLayout,
            sP_layout: _cute.ComposedLayout,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, bidz = _cute.arch.block_idx()
            warp_idx = _cute.arch.make_warp_uniform(_cute.arch.warp_idx())
            cta_rank = _cute.arch.make_warp_uniform(_cute.arch.block_idx_in_cluster())
            is_leader_cta = cta_rank == _cutlass.Int32(0)

            # kv_head-outer LPT: all 74 clusters share 1 KV head's K/V in L2 (~95-98.5% hit!)
            cluster_x = bidx >> _cutlass.Int32(1)
            bz = bidz
            if _cutlass.const_expr(self.use_2q_pingpong):
                if _cutlass.const_expr(self.use_kvh_outer):
                    per_kvh_f = _cutlass.Int32(self.num_q_pairs * self.gqa)
                    kv_head = cluster_x // per_kvh_f
                    rem_kvh_f = cluster_x - kv_head * per_kvh_f
                    if _cutlass.const_expr(self.gqa == 1):
                        q_pair_raw = rem_kvh_f
                        by = kv_head
                    else:
                        q_pair_raw = rem_kvh_f // _cutlass.Int32(self.gqa)
                        g_idx_f = rem_kvh_f - q_pair_raw * _cutlass.Int32(self.gqa)
                        by = kv_head * _cutlass.Int32(self.gqa) + g_idx_f
                else:
                    q_pair_raw = cluster_x // _cutlass.Int32(self.num_heads)
                    by = cluster_x - q_pair_raw * _cutlass.Int32(self.num_heads)
                    if _cutlass.const_expr(self.gqa == 1):
                        kv_head = by
                    else:
                        kv_head = by // _cutlass.Int32(self.gqa)
                if _cutlass.const_expr(self.causal):
                    q_pair = _cutlass.Int32(self.num_q_pairs - 1) - q_pair_raw
                else:
                    q_pair = q_pair_raw
                q_tile = q_pair << _cutlass.Int32(1)
                q_tile1_raw = q_tile + _cutlass.Int32(1)
                has_q1 = _cutlass.Int32(0)
                q_tile1 = q_tile
                if q_tile1_raw < _cutlass.Int32(self.num_q_tiles):
                    has_q1 = _cutlass.Int32(1)
                    q_tile1 = q_tile1_raw
            else:
                if _cutlass.const_expr(self.use_kvh_outer):
                    per_kvh_f = _cutlass.Int32(self.num_q_tiles * self.gqa)
                    kv_head = cluster_x // per_kvh_f
                    rem_kvh_f = cluster_x - kv_head * per_kvh_f
                    if _cutlass.const_expr(self.gqa == 1):
                        q_tile_raw = rem_kvh_f
                        by = kv_head
                    else:
                        q_tile_raw = rem_kvh_f // _cutlass.Int32(self.gqa)
                        g_idx_f = rem_kvh_f - q_tile_raw * _cutlass.Int32(self.gqa)
                        by = kv_head * _cutlass.Int32(self.gqa) + g_idx_f
                else:
                    q_tile_raw = cluster_x // _cutlass.Int32(self.num_heads)
                    by = cluster_x - q_tile_raw * _cutlass.Int32(self.num_heads)
                    if _cutlass.const_expr(self.gqa == 1):
                        kv_head = by
                    else:
                        kv_head = by // _cutlass.Int32(self.gqa)
                if _cutlass.const_expr(self.causal):
                    q_tile = _cutlass.Int32(self.num_q_tiles - 1) - q_tile_raw
                else:
                    q_tile = q_tile_raw
                has_q1 = _cutlass.Int32(0)
                q_tile1 = q_tile

            q_cluster_base = q_tile * _cutlass.Int32(self.bm_tile)
            my_q_base = q_cluster_base + cta_rank * _cutlass.Int32(self.bm_cta)
            q_cluster_base1 = q_tile1 * _cutlass.Int32(self.bm_tile)
            my_q_base1 = q_cluster_base1 + cta_rank * _cutlass.Int32(self.bm_cta)

            if _cutlass.const_expr(self.causal):
                k_hi = q_cluster_base1 + _cutlass.Int32(self.bm_tile + self.causal_offset)
                if k_hi > _cutlass.Int32(self.seq_len_k):
                    k_hi = _cutlass.Int32(self.seq_len_k)
                if k_hi < _cutlass.Int32(0):
                    k_hi = _cutlass.Int32(0)
                num_k_tiles = (k_hi + _cutlass.Int32(self.bn_tile - 1)) // _cutlass.Int32(self.bn_tile)
            else:
                num_k_tiles = _cutlass.Int32(self.num_k_tiles_total)

            q_bh = bz * _cutlass.Int32(self.num_heads) + by
            kv_bh = bz * _cutlass.Int32(self.num_kv_heads) + kv_head

            # Batch tile offsets for aligned B>1 BSHD (0 when B==1 or BHTD)
            if _cutlass.const_expr(self.is_bshd and self.batch > 1):
                q_tile_base_b = bz * _cutlass.Int32(self.seq_len_q // self.bm_tile)
                q_tile_tma = q_tile_base_b + q_tile
                q_tile1_tma = q_tile_base_b + q_tile1
                k_tile_base_tma = bz * _cutlass.Int32(self.seq_len_k // self.bn_tile)
                v_sub_base_tma = bz * _cutlass.Int32(self.seq_len_k // self.bk)
                q_slice_id = by
                kv_slice_id = kv_head
            else:
                q_tile_tma = q_tile
                q_tile1_tma = q_tile1
                k_tile_base_tma = _cutlass.Int32(0)
                v_sub_base_tma = _cutlass.Int32(0)
                if _cutlass.const_expr(self.is_bshd):
                    q_slice_id = by
                    kv_slice_id = kv_head
                else:
                    q_slice_id = q_bh
                    kv_slice_id = kv_bh

            # Allocate SMEM
            smem = _cu_utils.SmemAllocator()
            sQ = _alloc_smem_tensor(smem, _cutlass.BFloat16, sQ_layout, byte_alignment=1024)
            sK = _alloc_smem_tensor(smem, _cutlass.BFloat16, sK_layout, byte_alignment=1024)
            sV = _alloc_smem_tensor(smem, _cutlass.BFloat16, sV_layout, byte_alignment=1024)
            sP = _alloc_smem_tensor(smem, _cutlass.BFloat16, sP_layout, byte_alignment=1024)
            storage = smem.allocate(self.shared_storage)

            cta_layout_vmnk = _cute.make_layout((self.cluster_m, 1, 1, 1))
            pipe_q = _cu_pipe.PipelineTmaUmma.create(
                barrier_storage=storage.q_mbar.data_ptr(),
                num_stages=self.q_slices_total,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                tx_count=self.q_slice_tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_k = _cu_pipe.PipelineTmaUmma.create(
                barrier_storage=storage.k_mbar.data_ptr(),
                num_stages=self.num_k_bufs,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                tx_count=self.b_slice_tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_v = _cu_pipe.PipelineTmaUmma.create(
                barrier_storage=storage.v_mbar.data_ptr(),
                num_stages=self.num_v_bufs,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                tx_count=self.b_slice_tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
            )
            if _cutlass.const_expr(self.use_2q_pingpong):
                pipe_s0 = _cu_pipe.PipelineUmmaAsync.create(
                    barrier_storage=storage.s0_mbar.data_ptr(),
                    num_stages=1,
                    producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                    consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 256),
                    cta_layout_vmnk=cta_layout_vmnk,
                )
                pipe_s1 = _cu_pipe.PipelineUmmaAsync.create(
                    barrier_storage=storage.s1_mbar.data_ptr(),
                    num_stages=1,
                    producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                    consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 256),
                    cta_layout_vmnk=cta_layout_vmnk,
                )
                pipe_pv0 = _cu_pipe.PipelineUmmaAsync.create(
                    barrier_storage=storage.pv0_mbar.data_ptr(),
                    num_stages=1,
                    producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                    consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 256),
                    cta_layout_vmnk=cta_layout_vmnk,
                )
                pipe_pv1 = _cu_pipe.PipelineUmmaAsync.create(
                    barrier_storage=storage.pv1_mbar.data_ptr(),
                    num_stages=1,
                    producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                    consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 256),
                    cta_layout_vmnk=cta_layout_vmnk,
                )
            else:
                pipe_s = _cu_pipe.PipelineUmmaAsync.create(
                    barrier_storage=storage.s_mbar.data_ptr(),
                    num_stages=2,
                    producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                    consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                    cta_layout_vmnk=cta_layout_vmnk,
                )
                pipe_pv = _cu_pipe.PipelineUmmaAsync.create(
                    barrier_storage=storage.pv_mbar.data_ptr(),
                    num_stages=2,
                    producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                    consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                    cta_layout_vmnk=cta_layout_vmnk,
                )

            tmem_bar = _cu_pipe.NamedBarrier(barrier_id=1, num_threads=self.num_threads)
            bar_soft = _cu_pipe.NamedBarrier(barrier_id=2, num_threads=256)
            wg0_bar = _cu_pipe.NamedBarrier(barrier_id=3, num_threads=128)
            wg1_bar = _cu_pipe.NamedBarrier(barrier_id=4, num_threads=128)

            p_full_u32 = _cutlass.Uint32(storage.p_full_mbar.data_ptr().toint())
            s_rm_u32 = _cutlass.Uint32(storage.s_rm.data_ptr().toint())
            s_flag_base_u32 = s_rm_u32 + _cutlass.Uint32(256 * 4)

            if tidx == _cutlass.Int32(0):
                if is_leader_cta:
                    for s_i in _cutlass.range_constexpr(2):
                        _mbar_init_cnt(p_full_u32 + _cutlass.Uint32(s_i * 8), _cutlass.Uint32(2))
                for f_i in _cutlass.range_constexpr(4):
                    _st_shared_f32(s_flag_base_u32 + _cutlass.Uint32(f_i * 4), _cutlass.Float32(0.0))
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

            tiled_mma_qk_zero.set(_tcgen05.Field.ACCUMULATE, False)
            tiled_mma_qk_acc.set(_tcgen05.Field.ACCUMULATE, True)
            tiled_mma_pv_zero.set(_tcgen05.Field.ACCUMULATE, False)
            tiled_mma_pv_acc.set(_tcgen05.Field.ACCUMULATE, True)

            acc_shape_staged = _cute.append(tiled_mma_qk_zero.partition_shape_C((self.bm_tile, self.bn_tile)), 4)
            tCt_acc_staged = _cute.make_tensor(tmem_base, tiled_mma_qk_zero.make_fragment_C(acc_shape_staged).layout)

            # ---- Warpgroup dispatch ----
            if warp_idx >= _cutlass.Int32(8):
                if _cutlass.const_expr(_REG_DEC is not None):
                    _REG_DEC(self.reg_wg_tma)

                if warp_idx == _cutlass.Int32(self.tma_warp_id):
                    if num_k_tiles > _cutlass.Int32(0):
                        thr_mma_qk = tiled_mma_qk_zero.get_slice(cta_rank)
                        thr_mma_pv = tiled_mma_pv_zero.get_slice(cta_rank)
                        sQ_grp = _cute.group_modes(sQ, 0, 3)
                        sK_grp = _cute.group_modes(sK, 0, 3)
                        sV_grp = _cute.group_modes(sV, 0, 3)

                        # Load stationary Q0 (and Q1 in 2Q Ping-Pong mode) once into sQ
                        q_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.q_slices_total)
                        gQ_h = tma_tensor_q[None, None, q_slice_id]
                        gQ_mk = _cute.local_tile(gQ_h, (self.bm_tile, self.bk), (q_tile_tma, None))
                        tCgQ = thr_mma_qk.partition_A(gQ_mk)
                        tAsQ, tAgQ = _cpasync.tma_partition(
                            tma_atom_q, 0, _cute.make_layout(1), sQ_grp, _cute.group_modes(tCgQ, 0, 3)
                        )
                        for kk in _cutlass.range_constexpr(self.num_k_qk):
                            pipe_q.producer_acquire(q_prod)
                            tma_bar_q = pipe_q.producer_get_barrier(q_prod)
                            _cute.copy(tma_atom_q, tAgQ[None, kk], tAsQ[None, q_prod.index], tma_bar_ptr=tma_bar_q)
                            q_prod.advance()

                        if _cutlass.const_expr(self.use_2q_pingpong):
                            gQ1_mk = _cute.local_tile(gQ_h, (self.bm_tile, self.bk), (q_tile1_tma, None))
                            tCgQ1 = thr_mma_qk.partition_A(gQ1_mk)
                            tAsQ1, tAgQ1 = _cpasync.tma_partition(
                                tma_atom_q, 0, _cute.make_layout(1), sQ_grp, _cute.group_modes(tCgQ1, 0, 3)
                            )
                            for kk1 in _cutlass.range_constexpr(self.num_k_qk):
                                pipe_q.producer_acquire(q_prod)
                                tma_bar_q1 = pipe_q.producer_get_barrier(q_prod)
                                _cute.copy(
                                    tma_atom_q, tAgQ1[None, kk1], tAsQ1[None, q_prod.index], tma_bar_ptr=tma_bar_q1
                                )
                                q_prod.advance()

                        # Stream K and V tiles into circular TMA rings
                        k_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_k_bufs)
                        v_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_v_bufs)
                        gK_h = tma_tensor_k[None, None, kv_slice_id]
                        gV_h = tma_tensor_v[None, None, kv_slice_id]

                        for kt_tma_i in _cutlass.range(0, num_k_tiles):
                            kt_tma = k_tile_base_tma + kt_tma_i
                            gK_nk = _cute.local_tile(gK_h, (self.bn_tile, self.bk), (kt_tma, None))
                            tCgK = thr_mma_qk.partition_B(gK_nk)
                            tBsK, tBgK = _cpasync.tma_partition(
                                tma_atom_k, 0, _cute.make_layout(1), sK_grp, _cute.group_modes(tCgK, 0, 3)
                            )
                            for kk in _cutlass.range_constexpr(self.num_k_qk):
                                pipe_k.producer_acquire(k_prod)
                                tma_bar_k = pipe_k.producer_get_barrier(k_prod)
                                _cute.copy(tma_atom_k, tBgK[None, kk], tBsK[None, k_prod.index], tma_bar_ptr=tma_bar_k)
                                k_prod.advance()

                            v_sub0 = v_sub_base_tma + (kt_tma_i << _cutlass.Int32(1))
                            for vh in _cutlass.range_constexpr(self.num_v_halves):
                                gV_nk = _cute.local_tile(gV_h, (self.bn_tile, self.bk), (vh, None))
                                tCgV = thr_mma_pv.partition_B(gV_nk)
                                tBsV, tBgV = _cpasync.tma_partition(
                                    tma_atom_v, 0, _cute.make_layout(1), sV_grp, _cute.group_modes(tCgV, 0, 3)
                                )
                                for kv_sub in _cutlass.range_constexpr(2):
                                    pipe_v.producer_acquire(v_prod)
                                    tma_bar_v = pipe_v.producer_get_barrier(v_prod)
                                    _cute.copy(
                                        tma_atom_v,
                                        tBgV[None, v_sub0 + _cutlass.Int32(kv_sub)],
                                        tBsV[None, v_prod.index],
                                        tma_bar_ptr=tma_bar_v,
                                    )
                                    v_prod.advance()

                elif warp_idx == _cutlass.Int32(self.mma_warp_id):
                    if is_leader_cta & (num_k_tiles > _cutlass.Int32(0)):
                        q_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.q_slices_total)
                        k_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_k_bufs)
                        v_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_v_bufs)

                        tCrQ = tiled_mma_qk_zero.make_fragment_A(sQ)
                        tCrK = tiled_mma_qk_zero.make_fragment_B(sK)
                        tCrP = tiled_mma_pv_zero.make_fragment_A(sP)
                        tCrV = tiled_mma_pv_zero.make_fragment_B(sV)
                        num_k_blocks = _cute.size(tCrQ, mode=[2])

                        if _cutlass.const_expr(self.use_2q_pingpong):
                            # ---- 2-Q-Tile Staggered Ping-Pong MMA (S0[kt+1]->O0[kt]->S1[kt+1]->O1[kt]) ----
                            k_cons_s1 = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_k_bufs)
                            v_cons_o1 = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_v_bufs)
                            s0_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                            s1_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                            pv0_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                            pv1_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)

                            tCt_s0_2q = tCt_acc_staged[None, None, None, 0]
                            tCt_s1_2q = tCt_acc_staged[None, None, None, 1]
                            tCt_o0_2q = tCt_acc_staged[None, None, None, 2]
                            tCt_o1_2q = tCt_acc_staged[None, None, None, 3]

                            # Prologue: wait Q0 -> S0[0] (hold K[0]), then wait Q1 -> S1[0] (release K[0])
                            for _kk_q0 in _cutlass.range_constexpr(self.num_k_qk):
                                pipe_q.consumer_wait(q_cons)
                                q_cons.advance()

                            pipe_s0.producer_acquire(s0_prod)
                            for kk_2p0 in _cutlass.range_constexpr(self.num_k_qk):
                                pipe_k.consumer_wait(k_cons)
                                tCrQ0_p = tCrQ[None, None, None, kk_2p0]
                                tCrK0_p = tCrK[None, None, None, k_cons.index]
                                if _cutlass.const_expr(kk_2p0 == 0):
                                    _cute.gemm(
                                        tiled_mma_qk_zero,
                                        tCt_s0_2q,
                                        tCrQ0_p[None, None, 0],
                                        tCrK0_p[None, None, 0],
                                        tCt_s0_2q,
                                    )
                                    for ki_2p0a in _cutlass.range_constexpr(1, num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_qk_acc,
                                            tCt_s0_2q,
                                            tCrQ0_p[None, None, ki_2p0a],
                                            tCrK0_p[None, None, ki_2p0a],
                                            tCt_s0_2q,
                                        )
                                else:
                                    for ki_2p0b in _cutlass.range_constexpr(num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_qk_acc,
                                            tCt_s0_2q,
                                            tCrQ0_p[None, None, ki_2p0b],
                                            tCrK0_p[None, None, ki_2p0b],
                                            tCt_s0_2q,
                                        )
                                k_cons.advance()
                            pipe_s0.producer_commit(s0_prod)
                            s0_prod.advance()

                            for _kk_q1 in _cutlass.range_constexpr(self.num_k_qk):
                                pipe_q.consumer_wait(q_cons)
                                q_cons.advance()

                            pipe_s1.producer_acquire(s1_prod)
                            for kk_2p1 in _cutlass.range_constexpr(self.num_k_qk):
                                tCrQ1_p = tCrQ[None, None, None, self.num_k_qk + kk_2p1]
                                tCrK1_p = tCrK[None, None, None, k_cons_s1.index]
                                if _cutlass.const_expr(kk_2p1 == 0):
                                    _cute.gemm(
                                        tiled_mma_qk_zero,
                                        tCt_s1_2q,
                                        tCrQ1_p[None, None, 0],
                                        tCrK1_p[None, None, 0],
                                        tCt_s1_2q,
                                    )
                                    for ki_2p1a in _cutlass.range_constexpr(1, num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_qk_acc,
                                            tCt_s1_2q,
                                            tCrQ1_p[None, None, ki_2p1a],
                                            tCrK1_p[None, None, ki_2p1a],
                                            tCt_s1_2q,
                                        )
                                else:
                                    for ki_2p1b in _cutlass.range_constexpr(num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_qk_acc,
                                            tCt_s1_2q,
                                            tCrQ1_p[None, None, ki_2p1b],
                                            tCrK1_p[None, None, ki_2p1b],
                                            tCt_s1_2q,
                                        )
                                pipe_k.consumer_release(k_cons_s1)
                                k_cons_s1.advance()
                            pipe_s1.producer_commit(s1_prod)
                            s1_prod.advance()

                            # Zero-cycle Ping-Pong: S0[kt+1] -> O0[kt] -> S1[kt+1] -> O1[kt]!
                            # S0/S1 never block on p0_full/p1_full; WG0 & WG1 run 180 deg staggered!
                            for kt_2q in _cutlass.range(0, num_k_tiles):
                                p2q_ph = _cutlass.Uint32(kt_2q & _cutlass.Int32(1))

                                # 1. S0[kt+1] = Q0 @ K[kt+1]^T (wait K[kt+1], hold until S1[kt+1]!)
                                if kt_2q + _cutlass.Int32(1) < num_k_tiles:
                                    pipe_s0.producer_acquire(s0_prod)
                                    for kk_2s0 in _cutlass.range_constexpr(self.num_k_qk):
                                        pipe_k.consumer_wait(k_cons)
                                        tCrQ0_s = tCrQ[None, None, None, kk_2s0]
                                        tCrK0_s = tCrK[None, None, None, k_cons.index]
                                        if _cutlass.const_expr(kk_2s0 == 0):
                                            _cute.gemm(
                                                tiled_mma_qk_zero,
                                                tCt_s0_2q,
                                                tCrQ0_s[None, None, 0],
                                                tCrK0_s[None, None, 0],
                                                tCt_s0_2q,
                                            )
                                            for ki_2s0a in _cutlass.range_constexpr(1, num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_qk_acc,
                                                    tCt_s0_2q,
                                                    tCrQ0_s[None, None, ki_2s0a],
                                                    tCrK0_s[None, None, ki_2s0a],
                                                    tCt_s0_2q,
                                                )
                                        else:
                                            for ki_2s0b in _cutlass.range_constexpr(num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_qk_acc,
                                                    tCt_s0_2q,
                                                    tCrQ0_s[None, None, ki_2s0b],
                                                    tCrK0_s[None, None, ki_2s0b],
                                                    tCt_s0_2q,
                                                )
                                        k_cons.advance()
                                    pipe_s0.producer_commit(s0_prod)
                                    s0_prod.advance()

                                # 2. O0 += P0[kt] @ V[kt] (wait V[kt], hold until O1[kt]!)
                                _mw_fwd_p0full(p_full_u32, p2q_ph)
                                pipe_pv0.producer_acquire(pv0_prod)
                                for kv_2o0 in _cutlass.range_constexpr(2):
                                    pipe_v.consumer_wait(v_cons)
                                    tCrP0_m = tCrP[None, None, None, kv_2o0]
                                    tCrV0_m = tCrV[None, None, None, v_cons.index]
                                    if (kt_2q == _cutlass.Int32(0)) & _cutlass.const_expr(kv_2o0 == 0):
                                        _cute.gemm(
                                            tiled_mma_pv_zero,
                                            tCt_o0_2q,
                                            tCrP0_m[None, None, 0],
                                            tCrV0_m[None, None, 0],
                                            tCt_o0_2q,
                                        )
                                        for ki_2o0a in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_pv_acc,
                                                tCt_o0_2q,
                                                tCrP0_m[None, None, ki_2o0a],
                                                tCrV0_m[None, None, ki_2o0a],
                                                tCt_o0_2q,
                                            )
                                    else:
                                        for ki_2o0b in _cutlass.range_constexpr(num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_pv_acc,
                                                tCt_o0_2q,
                                                tCrP0_m[None, None, ki_2o0b],
                                                tCrV0_m[None, None, ki_2o0b],
                                                tCt_o0_2q,
                                            )
                                    v_cons.advance()
                                pipe_pv0.producer_commit(pv0_prod)
                                pv0_prod.advance()

                                # 3. S1[kt+1] = Q1 @ K[kt+1]^T (reuse K[kt+1] & release pipe_k!)
                                if kt_2q + _cutlass.Int32(1) < num_k_tiles:
                                    pipe_s1.producer_acquire(s1_prod)
                                    for kk_2s1 in _cutlass.range_constexpr(self.num_k_qk):
                                        tCrQ1_s = tCrQ[None, None, None, self.num_k_qk + kk_2s1]
                                        tCrK1_s = tCrK[None, None, None, k_cons_s1.index]
                                        if _cutlass.const_expr(kk_2s1 == 0):
                                            _cute.gemm(
                                                tiled_mma_qk_zero,
                                                tCt_s1_2q,
                                                tCrQ1_s[None, None, 0],
                                                tCrK1_s[None, None, 0],
                                                tCt_s1_2q,
                                            )
                                            for ki_2s1a in _cutlass.range_constexpr(1, num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_qk_acc,
                                                    tCt_s1_2q,
                                                    tCrQ1_s[None, None, ki_2s1a],
                                                    tCrK1_s[None, None, ki_2s1a],
                                                    tCt_s1_2q,
                                                )
                                        else:
                                            for ki_2s1b in _cutlass.range_constexpr(num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_qk_acc,
                                                    tCt_s1_2q,
                                                    tCrQ1_s[None, None, ki_2s1b],
                                                    tCrK1_s[None, None, ki_2s1b],
                                                    tCt_s1_2q,
                                                )
                                        pipe_k.consumer_release(k_cons_s1)
                                        k_cons_s1.advance()
                                    pipe_s1.producer_commit(s1_prod)
                                    s1_prod.advance()

                                # 4. O1 += P1[kt] @ V[kt] (reuse V[kt] & release pipe_v!)
                                _mw_fwd_p1full(p_full_u32 + _cutlass.Uint32(8), p2q_ph)
                                pipe_pv1.producer_acquire(pv1_prod)
                                for kv_2o1 in _cutlass.range_constexpr(2):
                                    tCrP1_m = tCrP[None, None, None, 2 + kv_2o1]
                                    tCrV1_m = tCrV[None, None, None, v_cons_o1.index]
                                    if (kt_2q == _cutlass.Int32(0)) & _cutlass.const_expr(kv_2o1 == 0):
                                        _cute.gemm(
                                            tiled_mma_pv_zero,
                                            tCt_o1_2q,
                                            tCrP1_m[None, None, 0],
                                            tCrV1_m[None, None, 0],
                                            tCt_o1_2q,
                                        )
                                        for ki_2o1a in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_pv_acc,
                                                tCt_o1_2q,
                                                tCrP1_m[None, None, ki_2o1a],
                                                tCrV1_m[None, None, ki_2o1a],
                                                tCt_o1_2q,
                                            )
                                    else:
                                        for ki_2o1b in _cutlass.range_constexpr(num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_pv_acc,
                                                tCt_o1_2q,
                                                tCrP1_m[None, None, ki_2o1b],
                                                tCrV1_m[None, None, ki_2o1b],
                                                tCt_o1_2q,
                                            )
                                    pipe_v.consumer_release(v_cons_o1)
                                    v_cons_o1.advance()
                                pipe_pv1.producer_commit(pv1_prod)
                                pv1_prod.advance()
                        else:
                            # ---- 1-Q-Tile Split-Col MMA (default / DV=256 / S_q < 512) ----
                            s_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 2)
                            pv_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 2)

                            # Wait once for all Q slices to arrive
                            for _kk_m in _cutlass.range_constexpr(self.num_k_qk):
                                pipe_q.consumer_wait(q_cons)
                                q_cons.advance()

                            # Prologue: issue S[0] = Q @ K[0]^T into TMEM stage 0
                            pipe_s.producer_acquire(s_prod)
                            tCt_s0 = tCt_acc_staged[None, None, None, s_prod.index]
                            for kk_p in _cutlass.range_constexpr(self.num_k_qk):
                                pipe_k.consumer_wait(k_cons)
                                tCrQ_0 = tCrQ[None, None, None, kk_p]
                                tCrK_0 = tCrK[None, None, None, k_cons.index]
                                if _cutlass.const_expr(kk_p == 0):
                                    _cute.gemm(
                                        tiled_mma_qk_zero,
                                        tCt_s0,
                                        tCrQ_0[None, None, 0],
                                        tCrK_0[None, None, 0],
                                        tCt_s0,
                                    )
                                    for ki_p in _cutlass.range_constexpr(1, num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_qk_acc,
                                            tCt_s0,
                                            tCrQ_0[None, None, ki_p],
                                            tCrK_0[None, None, ki_p],
                                            tCt_s0,
                                        )
                                else:
                                    for ki_p in _cutlass.range_constexpr(num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_qk_acc,
                                            tCt_s0,
                                            tCrQ_0[None, None, ki_p],
                                            tCrK_0[None, None, ki_p],
                                            tCt_s0,
                                        )
                                pipe_k.consumer_release(k_cons)
                                k_cons.advance()
                            pipe_s.producer_commit(s_prod)
                            s_prod.advance()

                            # Steady-state loop: overlap Q@K[kt+1] with Softmax(S[kt]) & persistent O += P[kt]@V[kt]
                            for kt_m in _cutlass.range(0, num_k_tiles):
                                if kt_m + _cutlass.Int32(1) < num_k_tiles:
                                    pipe_s.producer_acquire(s_prod)
                                    tCt_s_m = tCt_acc_staged[None, None, None, s_prod.index]
                                    for kk_m in _cutlass.range_constexpr(self.num_k_qk):
                                        pipe_k.consumer_wait(k_cons)
                                        tCrQ_s = tCrQ[None, None, None, kk_m]
                                        tCrK_s = tCrK[None, None, None, k_cons.index]
                                        if _cutlass.const_expr(kk_m == 0):
                                            _cute.gemm(
                                                tiled_mma_qk_zero,
                                                tCt_s_m,
                                                tCrQ_s[None, None, 0],
                                                tCrK_s[None, None, 0],
                                                tCt_s_m,
                                            )
                                            for ki_m in _cutlass.range_constexpr(1, num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_qk_acc,
                                                    tCt_s_m,
                                                    tCrQ_s[None, None, ki_m],
                                                    tCrK_s[None, None, ki_m],
                                                    tCt_s_m,
                                                )
                                        else:
                                            for ki_m in _cutlass.range_constexpr(num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_qk_acc,
                                                    tCt_s_m,
                                                    tCrQ_s[None, None, ki_m],
                                                    tCrK_s[None, None, ki_m],
                                                    tCt_s_m,
                                                )
                                        pipe_k.consumer_release(k_cons)
                                        k_cons.advance()
                                    pipe_s.producer_commit(s_prod)
                                    s_prod.advance()

                                # Wait for P[kt_m] written by both CTAs' WG0+WG1 (plus any rare O_tmem rescale)
                                p_slot_m = kt_m & _cutlass.Int32(1)
                                p_phase_m = (kt_m >> _cutlass.Int32(1)) & _cutlass.Int32(1)
                                _mw_fwd_pfull(p_full_u32 + _cutlass.Uint32(p_slot_m * 8), _cutlass.Uint32(p_phase_m))

                                pipe_pv.producer_acquire(pv_prod)
                                p_base_slice = p_slot_m << _cutlass.Int32(1)
                                for vh_m in _cutlass.range_constexpr(self.num_v_halves):
                                    tCt_o_m = tCt_acc_staged[None, None, None, _cutlass.Int32(2 + vh_m)]
                                    for kv_sub_m in _cutlass.range_constexpr(2):
                                        pipe_v.consumer_wait(v_cons)
                                        tCrP_s = tCrP[None, None, None, p_base_slice + _cutlass.Int32(kv_sub_m)]
                                        tCrV_s = tCrV[None, None, None, v_cons.index]
                                        if (kt_m == _cutlass.Int32(0)) & _cutlass.const_expr(kv_sub_m == 0):
                                            _cute.gemm(
                                                tiled_mma_pv_zero,
                                                tCt_o_m,
                                                tCrP_s[None, None, 0],
                                                tCrV_s[None, None, 0],
                                                tCt_o_m,
                                            )
                                            for ki_v0 in _cutlass.range_constexpr(1, num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_pv_acc,
                                                    tCt_o_m,
                                                    tCrP_s[None, None, ki_v0],
                                                    tCrV_s[None, None, ki_v0],
                                                    tCt_o_m,
                                                )
                                        else:
                                            for ki_v1 in _cutlass.range_constexpr(num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_pv_acc,
                                                    tCt_o_m,
                                                    tCrP_s[None, None, ki_v1],
                                                    tCrV_s[None, None, ki_v1],
                                                    tCt_o_m,
                                                )
                                        pipe_v.consumer_release(v_cons)
                                        v_cons.advance()
                                pipe_pv.producer_commit(pv_prod)
                                pv_prod.advance()

            elif _cutlass.const_expr(self.use_2q_pingpong):
                # ---- 2-Q-Tile Staggered Ping-Pong WG0 (Q0, S0/O0) & WG1 (Q1, S1/O1): 224 regs, ZERO spills! ----
                if _cutlass.const_expr(_REG_INC is not None):
                    _REG_INC(self.reg_wg_soft)

                q2_wg = warp_idx >> _cutlass.Int32(2)
                q2_tidx = tidx - (q2_wg << _cutlass.Int32(7))
                q2_s_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                q2_pv_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)

                q2_sample_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                q2_sub64 = _cute.local_tile(q2_sample_2d, (self.bm_cta, 64), (0, 0))
                q2_atom_t2r = _cute.make_copy_atom(
                    _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x32, pack=_tcgen05.Pack.NONE),
                    _cutlass.Float32,
                )
                q2_tiled_t2r = _tcgen05.make_tmem_copy(q2_atom_t2r, q2_sub64)
                q2_thr_t2r = q2_tiled_t2r.get_slice(q2_tidx)

                q2_c_sub64 = _cute.make_identity_tensor((self.bm_cta, 64))
                q2_tDc = q2_thr_t2r.partition_D(q2_c_sub64)
                q2_row_loc = q2_tDc[0][0]
                q2_tDr0 = _cute.make_rmem_tensor(q2_tDc.shape, _cutlass.Float32)
                q2_tDr1 = _cute.make_rmem_tensor(q2_tDc.shape, _cutlass.Float32)

                q2_sP_base = _cutlass.Uint32(sP.iterator.toint())
                q2_sP_wg_base = q2_sP_base + _cutlass.Uint32(q2_wg) * _cutlass.Uint32(32768)
                q2_sP_row0 = q2_sP_wg_base + _cutlass.Uint32(q2_row_loc) * _cutlass.Uint32(128)
                q2_sP_row1 = q2_sP_row0 + _cutlass.Uint32(16384)
                q2_sP_sw = (q2_sP_row0 >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)

                q2_my_q_base = my_q_base
                q2_has_q = _cutlass.Int32(1)
                if q2_wg == _cutlass.Int32(1):
                    q2_my_q_base = my_q_base1
                    q2_has_q = has_q1
                q2_my_row = q2_my_q_base + q2_row_loc
                q2_m_scale = _cutlass.Float32(-1.0e38)
                q2_l_acc = _cutlass.Float32(0.0)
                q2_scale_l2 = _cutlass.Float32(self.scale_log2e)
                q2_neg_inf = _cutlass.Float32(-1.0e38)
                q2_seq_k = _cutlass.Int32(self.seq_len_k)
                q2_diag_lim = q2_my_row + _cutlass.Int32(self.causal_offset)
                q2_flag_wg_base = s_flag_base_u32 + _cutlass.Uint32(q2_wg) * _cutlass.Uint32(8)
                q2_pfull_addr = p_full_u32 + _cutlass.Uint32(q2_wg) * _cutlass.Uint32(8)

                for q2_kt in _cutlass.range(0, num_k_tiles):
                    q2_k_base = q2_kt * _cutlass.Int32(self.bn_tile)

                    # 1. Drain 128-col S0/S1 from TMEM and IMMEDIATELY release pipe_s0/s1!
                    if q2_wg == _cutlass.Int32(0):
                        pipe_s0.consumer_wait(q2_s_cons)
                        q2_s0_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                        _cute.copy(
                            q2_tiled_t2r,
                            q2_thr_t2r.partition_S(_cute.local_tile(q2_s0_2d, (self.bm_cta, 64), (0, 0))),
                            q2_tDr0,
                        )
                        _cute.copy(
                            q2_tiled_t2r,
                            q2_thr_t2r.partition_S(_cute.local_tile(q2_s0_2d, (self.bm_cta, 64), (0, 1))),
                            q2_tDr1,
                        )
                        _cute.arch.fence_view_async_tmem_load()
                        pipe_s0.consumer_release(q2_s_cons)
                    else:
                        pipe_s1.consumer_wait(q2_s_cons)
                        q2_s1_2d = tCt_acc_staged[None, None, None, 1][(None, None), 0, 0]
                        _cute.copy(
                            q2_tiled_t2r,
                            q2_thr_t2r.partition_S(_cute.local_tile(q2_s1_2d, (self.bm_cta, 64), (0, 0))),
                            q2_tDr0,
                        )
                        _cute.copy(
                            q2_tiled_t2r,
                            q2_thr_t2r.partition_S(_cute.local_tile(q2_s1_2d, (self.bm_cta, 64), (0, 1))),
                            q2_tDr1,
                        )
                        _cute.arch.fence_view_async_tmem_load()
                        pipe_s1.consumer_release(q2_s_cons)
                    q2_s_cons.advance()

                    # 2. CTA-uniform mask predicate (~99% of causal tiles skip masking)
                    q2_mask = _cutlass.Int32(0)
                    if q2_k_base + _cutlass.Int32(self.bn_tile) > q2_seq_k:
                        q2_mask = _cutlass.Int32(1)
                    if _cutlass.const_expr(self.causal):
                        if q2_k_base + _cutlass.Int32(self.bn_tile) > q2_my_q_base + _cutlass.Int32(
                            self.causal_offset + 1
                        ):
                            q2_mask = _cutlass.Int32(1)

                    # 3. Full 128-col branchless row_max (ZERO cross-WG bar_soft!)
                    q2_m0 = q2_neg_inf
                    q2_m1 = q2_neg_inf
                    q2_m2 = q2_neg_inf
                    q2_m3 = q2_neg_inf
                    if q2_mask == _cutlass.Int32(0):
                        for q2_q4 in _cutlass.range_constexpr(16):
                            q2_qb = q2_q4 * 4
                            q2_m0 = _fmax_f32(q2_m0, q2_tDr0[q2_qb + 0])
                            q2_m1 = _fmax_f32(q2_m1, q2_tDr0[q2_qb + 1])
                            q2_m2 = _fmax_f32(q2_m2, q2_tDr0[q2_qb + 2])
                            q2_m3 = _fmax_f32(q2_m3, q2_tDr0[q2_qb + 3])
                        for q2_q4b in _cutlass.range_constexpr(16):
                            q2_qbb = q2_q4b * 4
                            q2_m0 = _fmax_f32(q2_m0, q2_tDr1[q2_qbb + 0])
                            q2_m1 = _fmax_f32(q2_m1, q2_tDr1[q2_qbb + 1])
                            q2_m2 = _fmax_f32(q2_m2, q2_tDr1[q2_qbb + 2])
                            q2_m3 = _fmax_f32(q2_m3, q2_tDr1[q2_qbb + 3])
                    else:
                        for q2_jm0 in _cutlass.range_constexpr(64):
                            q2_kj0 = q2_k_base + _cutlass.Int32(q2_jm0)
                            q2_v0 = q2_kj0 < q2_seq_k
                            if _cutlass.const_expr(self.causal):
                                q2_v0 = q2_v0 & (q2_kj0 <= q2_diag_lim)
                            if q2_v0:
                                q2_m0 = _fmax_f32(q2_m0, q2_tDr0[q2_jm0])
                        for q2_jm1 in _cutlass.range_constexpr(64):
                            q2_kj1 = q2_k_base + _cutlass.Int32(64 + q2_jm1)
                            q2_v1 = q2_kj1 < q2_seq_k
                            if _cutlass.const_expr(self.causal):
                                q2_v1 = q2_v1 & (q2_kj1 <= q2_diag_lim)
                            if q2_v1:
                                q2_m1 = _fmax_f32(q2_m1, q2_tDr1[q2_jm1])
                    q2_row_max = _fmax_f32(_fmax_f32(q2_m0, q2_m1), _fmax_f32(q2_m2, q2_m3))

                    # 4. Exact lazy-rescale softmax (threshold 8.0, skips >99.9% of TMEM O rescales)
                    q2_rm_sc = q2_neg_inf
                    if q2_row_max > _cutlass.Float32(-1.0e30):
                        q2_rm_sc = q2_row_max * q2_scale_l2
                    q2_alpha = _cutlass.Float32(1.0)
                    q2_my_rs = _cutlass.Int32(0)
                    if q2_rm_sc > _cutlass.Float32(-1.0e30):
                        if q2_m_scale <= _cutlass.Float32(-1.0e30):
                            q2_m_scale = q2_rm_sc
                        elif q2_rm_sc - q2_m_scale > _cutlass.Float32(8.0):
                            q2_alpha = _exp2_f32(q2_m_scale - q2_rm_sc)
                            q2_m_scale = q2_rm_sc
                            q2_my_rs = _cutlass.Int32(1)
                    q2_shift = _cutlass.Float32(0.0)
                    if q2_m_scale > _cutlass.Float32(-1.0e30):
                        q2_shift = q2_m_scale
                    q2_neg_shift = _cutlass.Float32(0.0) - q2_shift

                    q2_flag_cur = q2_flag_wg_base + _cutlass.Uint32((q2_kt & _cutlass.Int32(1)) * _cutlass.Int32(4))
                    q2_flag_nxt = q2_flag_wg_base + _cutlass.Uint32(
                        ((q2_kt + _cutlass.Int32(1)) & _cutlass.Int32(1)) * _cutlass.Int32(4)
                    )
                    if q2_my_rs == _cutlass.Int32(1):
                        _st_shared_f32(q2_flag_cur, _cutlass.Float32(1.0))
                    if q2_tidx == _cutlass.Int32(0):
                        _st_shared_f32(q2_flag_nxt, _cutlass.Float32(0.0))

                    # 5a. First 64 cols (q2_tDr0) in-place FFMA+ex2+FADD (only 4 temp scalars, overlaps O[kt-1]!)
                    q2_rs0 = _cutlass.Float32(0.0)
                    q2_rs1 = _cutlass.Float32(0.0)
                    q2_rs2 = _cutlass.Float32(0.0)
                    q2_rs3 = _cutlass.Float32(0.0)
                    if q2_mask == _cutlass.Int32(0):
                        for q2_c4a in _cutlass.range_constexpr(16):
                            q2_ba = q2_c4a * 4
                            q2_p0 = _exp2_f32(_fma_f32(q2_tDr0[q2_ba + 0], q2_scale_l2, q2_neg_shift))
                            q2_p1 = _exp2_f32(_fma_f32(q2_tDr0[q2_ba + 1], q2_scale_l2, q2_neg_shift))
                            q2_p2 = _exp2_f32(_fma_f32(q2_tDr0[q2_ba + 2], q2_scale_l2, q2_neg_shift))
                            q2_p3 = _exp2_f32(_fma_f32(q2_tDr0[q2_ba + 3], q2_scale_l2, q2_neg_shift))
                            q2_tDr0[q2_ba + 0] = q2_p0
                            q2_tDr0[q2_ba + 1] = q2_p1
                            q2_tDr0[q2_ba + 2] = q2_p2
                            q2_tDr0[q2_ba + 3] = q2_p3
                            q2_rs0 = q2_rs0 + q2_p0
                            q2_rs1 = q2_rs1 + q2_p1
                            q2_rs2 = q2_rs2 + q2_p2
                            q2_rs3 = q2_rs3 + q2_p3
                    else:
                        for q2_jeg0 in _cutlass.range_constexpr(8):
                            for q2_jei0 in _cutlass.range_constexpr(8):
                                q2_je0 = q2_jeg0 * 8 + q2_jei0
                                q2_kje0 = q2_k_base + _cutlass.Int32(q2_je0)
                                q2_ve0 = q2_kje0 < q2_seq_k
                                if _cutlass.const_expr(self.causal):
                                    q2_ve0 = q2_ve0 & (q2_kje0 <= q2_diag_lim)
                                q2_pve0 = _cutlass.Float32(0.0)
                                if q2_ve0:
                                    q2_pve0 = _exp2_f32(_fma_f32(q2_tDr0[q2_je0], q2_scale_l2, q2_neg_shift))
                                q2_tDr0[q2_je0] = q2_pve0
                                q2_rs0 = q2_rs0 + q2_pve0

                    # 5b. Wait prev PV[kt-1] done reading sP & O_tmem (finished during 5a -> 0c wait!),
                    #     then IMMEDIATELY flush q2_tDr0 -> sP_row0 (kills 64 live regs before 5c!)
                    if q2_kt >= _cutlass.Int32(1):
                        if q2_wg == _cutlass.Int32(0):
                            pipe_pv0.consumer_wait(q2_pv_cons)
                            pipe_pv0.consumer_release(q2_pv_cons)
                        else:
                            pipe_pv1.consumer_wait(q2_pv_cons)
                            pipe_pv1.consumer_release(q2_pv_cons)
                        q2_pv_cons.advance()

                    for q2_w0 in _cutlass.range_constexpr(8):
                        q2_bw0 = q2_w0 * 8
                        q2_aw0 = q2_sP_row0 + ((_cutlass.Uint32(q2_w0) ^ q2_sP_sw) * _cutlass.Uint32(16))
                        _cvt8_none_sts128(
                            q2_aw0,
                            q2_tDr0[q2_bw0 + 0],
                            q2_tDr0[q2_bw0 + 1],
                            q2_tDr0[q2_bw0 + 2],
                            q2_tDr0[q2_bw0 + 3],
                            q2_tDr0[q2_bw0 + 4],
                            q2_tDr0[q2_bw0 + 5],
                            q2_tDr0[q2_bw0 + 6],
                            q2_tDr0[q2_bw0 + 7],
                        )

                    # 5c. Second 64 cols (q2_tDr1) in-place FFMA+ex2+FADD (q2_tDr0 is DEAD!), then flush sP_row1!
                    if q2_mask == _cutlass.Int32(0):
                        for q2_c4b in _cutlass.range_constexpr(16):
                            q2_bb = q2_c4b * 4
                            q2_p0 = _exp2_f32(_fma_f32(q2_tDr1[q2_bb + 0], q2_scale_l2, q2_neg_shift))
                            q2_p1 = _exp2_f32(_fma_f32(q2_tDr1[q2_bb + 1], q2_scale_l2, q2_neg_shift))
                            q2_p2 = _exp2_f32(_fma_f32(q2_tDr1[q2_bb + 2], q2_scale_l2, q2_neg_shift))
                            q2_p3 = _exp2_f32(_fma_f32(q2_tDr1[q2_bb + 3], q2_scale_l2, q2_neg_shift))
                            q2_tDr1[q2_bb + 0] = q2_p0
                            q2_tDr1[q2_bb + 1] = q2_p1
                            q2_tDr1[q2_bb + 2] = q2_p2
                            q2_tDr1[q2_bb + 3] = q2_p3
                            q2_rs0 = q2_rs0 + q2_p0
                            q2_rs1 = q2_rs1 + q2_p1
                            q2_rs2 = q2_rs2 + q2_p2
                            q2_rs3 = q2_rs3 + q2_p3
                    else:
                        for q2_jeg1 in _cutlass.range_constexpr(8):
                            for q2_jei1 in _cutlass.range_constexpr(8):
                                q2_je1 = q2_jeg1 * 8 + q2_jei1
                                q2_kje1 = q2_k_base + _cutlass.Int32(64 + q2_je1)
                                q2_ve1 = q2_kje1 < q2_seq_k
                                if _cutlass.const_expr(self.causal):
                                    q2_ve1 = q2_ve1 & (q2_kje1 <= q2_diag_lim)
                                q2_pve1 = _cutlass.Float32(0.0)
                                if q2_ve1:
                                    q2_pve1 = _exp2_f32(_fma_f32(q2_tDr1[q2_je1], q2_scale_l2, q2_neg_shift))
                                q2_tDr1[q2_je1] = q2_pve1
                                q2_rs1 = q2_rs1 + q2_pve1

                    for q2_w1 in _cutlass.range_constexpr(8):
                        q2_bw1 = q2_w1 * 8
                        q2_aw1 = q2_sP_row1 + ((_cutlass.Uint32(q2_w1) ^ q2_sP_sw) * _cutlass.Uint32(16))
                        _cvt8_none_sts128(
                            q2_aw1,
                            q2_tDr1[q2_bw1 + 0],
                            q2_tDr1[q2_bw1 + 1],
                            q2_tDr1[q2_bw1 + 2],
                            q2_tDr1[q2_bw1 + 3],
                            q2_tDr1[q2_bw1 + 4],
                            q2_tDr1[q2_bw1 + 5],
                            q2_tDr1[q2_bw1 + 6],
                            q2_tDr1[q2_bw1 + 7],
                        )

                    q2_l_acc = q2_l_acc * q2_alpha + ((q2_rs0 + q2_rs1) + (q2_rs2 + q2_rs3))
                    _cute.arch.fence_view_async_shared()
                    if q2_wg == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()

                    # 6. Rare (<0.1%) in-place TMEM O rescaling (O quiescent from 5b; sequential q2_tDr0 only!)
                    q2_any_rs = _ld_shared_f32(q2_flag_cur)
                    if q2_any_rs > _cutlass.Float32(0.5):
                        q2_atom_r2t = _cute.make_copy_atom(
                            _tcgen05.St32x32bOp(repeat=_tcgen05.Repetition.x32),
                            _cutlass.Float32,
                        )
                        q2_tiled_r2t = _tcgen05.make_tmem_copy(q2_atom_r2t, q2_sub64)
                        q2_thr_r2t = q2_tiled_r2t.get_slice(q2_tidx)
                        if q2_wg == _cutlass.Int32(0):
                            q2_o0_rs = tCt_acc_staged[None, None, None, 2][(None, None), 0, 0]
                            _cute.copy(
                                q2_tiled_t2r,
                                q2_thr_t2r.partition_S(_cute.local_tile(q2_o0_rs, (self.bm_cta, 64), (0, 0))),
                                q2_tDr0,
                            )
                            _cute.arch.fence_view_async_tmem_load()
                            for q2_jr0 in _cutlass.range_constexpr(64):
                                q2_tDr0[q2_jr0] = q2_tDr0[q2_jr0] * q2_alpha
                            _cute.copy(
                                q2_tiled_r2t,
                                q2_tDr0,
                                q2_thr_r2t.partition_D(_cute.local_tile(q2_o0_rs, (self.bm_cta, 64), (0, 0))),
                            )
                            _cute.arch.fence_view_async_tmem_store()
                            if _cutlass.const_expr(self.dv_valid_half0 > 64):
                                _cute.copy(
                                    q2_tiled_t2r,
                                    q2_thr_t2r.partition_S(_cute.local_tile(q2_o0_rs, (self.bm_cta, 64), (0, 1))),
                                    q2_tDr0,
                                )
                                _cute.arch.fence_view_async_tmem_load()
                                for q2_jr1 in _cutlass.range_constexpr(64):
                                    q2_tDr0[q2_jr1] = q2_tDr0[q2_jr1] * q2_alpha
                                _cute.copy(
                                    q2_tiled_r2t,
                                    q2_tDr0,
                                    q2_thr_r2t.partition_D(_cute.local_tile(q2_o0_rs, (self.bm_cta, 64), (0, 1))),
                                )
                                _cute.arch.fence_view_async_tmem_store()
                            wg0_bar.arrive_and_wait()
                        else:
                            q2_o1_rs = tCt_acc_staged[None, None, None, 3][(None, None), 0, 0]
                            _cute.copy(
                                q2_tiled_t2r,
                                q2_thr_t2r.partition_S(_cute.local_tile(q2_o1_rs, (self.bm_cta, 64), (0, 0))),
                                q2_tDr0,
                            )
                            _cute.arch.fence_view_async_tmem_load()
                            for q2_jr2 in _cutlass.range_constexpr(64):
                                q2_tDr0[q2_jr2] = q2_tDr0[q2_jr2] * q2_alpha
                            _cute.copy(
                                q2_tiled_r2t,
                                q2_tDr0,
                                q2_thr_r2t.partition_D(_cute.local_tile(q2_o1_rs, (self.bm_cta, 64), (0, 0))),
                            )
                            _cute.arch.fence_view_async_tmem_store()
                            if _cutlass.const_expr(self.dv_valid_half0 > 64):
                                _cute.copy(
                                    q2_tiled_t2r,
                                    q2_thr_t2r.partition_S(_cute.local_tile(q2_o1_rs, (self.bm_cta, 64), (0, 1))),
                                    q2_tDr0,
                                )
                                _cute.arch.fence_view_async_tmem_load()
                                for q2_jr3 in _cutlass.range_constexpr(64):
                                    q2_tDr0[q2_jr3] = q2_tDr0[q2_jr3] * q2_alpha
                                _cute.copy(
                                    q2_tiled_r2t,
                                    q2_tDr0,
                                    q2_thr_r2t.partition_D(_cute.local_tile(q2_o1_rs, (self.bm_cta, 64), (0, 1))),
                                )
                                _cute.arch.fence_view_async_tmem_store()
                            wg1_bar.arrive_and_wait()

                    # 7. Notify MMA (CTA 0) that P0 (WG0) or P1 (WG1) is ready
                    if q2_tidx == _cutlass.Int32(0):
                        if is_leader_cta:
                            _mbar_arrive_local_release_cta(q2_pfull_addr)
                        else:
                            _mbar_arrive_cta0_release(q2_pfull_addr)

                # ---- 2-Q-Tile Epilogue: WG0 writes Q0 (sP[0:32K]) || WG1 writes Q1 (sP[32:64K]); q2_tDr0 only! ----
                if num_k_tiles > _cutlass.Int32(0):
                    if q2_wg == _cutlass.Int32(0):
                        pipe_pv0.consumer_wait(q2_pv_cons)
                        pipe_pv0.consumer_release(q2_pv_cons)
                    else:
                        pipe_pv1.consumer_wait(q2_pv_cons)
                        pipe_pv1.consumer_release(q2_pv_cons)
                    q2_pv_cons.advance()

                q2_inv_l = _cutlass.Float32(0.0)
                q2_lse = q2_neg_inf
                if q2_m_scale > _cutlass.Float32(-1.0e30):
                    q2_safe_l = q2_l_acc
                    if q2_safe_l < _cutlass.Float32(1.0e-30):
                        q2_safe_l = _cutlass.Float32(1.0e-30)
                    q2_inv_l = _rcp_f32(q2_safe_l)
                    q2_lse = q2_m_scale + _log2_f32(q2_safe_l)

                if q2_has_q == _cutlass.Int32(1):
                    if q2_my_row < _cutlass.Int32(self.seq_len_q):
                        mL[q_bh, q2_my_row] = q2_lse

                    q2_r_loc = q2_tidx >> _cutlass.Int32(3)
                    q2_c8_v = q2_tidx & _cutlass.Int32(7)
                    q2_c8_u32 = _cutlass.Uint32(q2_c8_v)
                    q2_c8_col = q2_c8_v * _cutlass.Int32(8)
                    q2_my_cnt = _cutlass.Int32(self.seq_len_q) - q2_my_q_base
                    if q2_my_cnt < _cutlass.Int32(0):
                        q2_my_cnt = _cutlass.Int32(0)
                    if q2_my_cnt > _cutlass.Int32(self.bm_cta):
                        q2_my_cnt = _cutlass.Int32(self.bm_cta)

                    q2_mO_base = _cutlass.Int64(mO.iterator.toint())
                    if _cutlass.const_expr(self.is_bshd):
                        q2_h_base = (
                            _cutlass.Int64(bz) * _cutlass.Int64(self.seq_len_q * self.num_heads) + _cutlass.Int64(by)
                        ) * _cutlass.Int64(self.dv)
                        q2_r_stride = _cutlass.Int64(self.num_heads * self.dv)
                    else:
                        q2_h_base = _cutlass.Int64(q_bh) * _cutlass.Int64(self.seq_len_q * self.dv)
                        q2_r_stride = _cutlass.Int64(self.dv)

                    if num_k_tiles == _cutlass.Int32(0):
                        for q2_dz in _cutlass.range_constexpr(self.dv // 64):
                            q2_gcz = _cutlass.Int64(q2_dz * 64) + _cutlass.Int64(q2_c8_col)
                            for q2_rbz in _cutlass.range_constexpr(8):
                                q2_rz = _cutlass.Int32(q2_rbz * 16) + q2_r_loc
                                if q2_rz < q2_my_cnt:
                                    _stg128_zero(
                                        q2_mO_base
                                        + (q2_h_base + _cutlass.Int64(q2_my_q_base + q2_rz) * q2_r_stride + q2_gcz)
                                        * _cutlass.Int64(2)
                                    )
                    else:
                        # Sequential cols 0..63 then 64..127 using q2_tDr0 only (zero extra epilogue regs)
                        if q2_wg == _cutlass.Int32(0):
                            q2_o0_e = tCt_acc_staged[None, None, None, 2][(None, None), 0, 0]
                            _cute.copy(
                                q2_tiled_t2r,
                                q2_thr_t2r.partition_S(_cute.local_tile(q2_o0_e, (self.bm_cta, 64), (0, 0))),
                                q2_tDr0,
                            )
                        else:
                            q2_o1_e = tCt_acc_staged[None, None, None, 3][(None, None), 0, 0]
                            _cute.copy(
                                q2_tiled_t2r,
                                q2_thr_t2r.partition_S(_cute.local_tile(q2_o1_e, (self.bm_cta, 64), (0, 0))),
                                q2_tDr0,
                            )
                        _cute.arch.fence_view_async_tmem_load()
                        for q2_e0 in _cutlass.range_constexpr(8):
                            q2_ae0 = q2_sP_row0 + ((_cutlass.Uint32(q2_e0) ^ q2_sP_sw) * _cutlass.Uint32(16))
                            q2_be0 = q2_e0 * 8
                            _cvt8_none_sts128(
                                q2_ae0,
                                q2_tDr0[q2_be0 + 0] * q2_inv_l,
                                q2_tDr0[q2_be0 + 1] * q2_inv_l,
                                q2_tDr0[q2_be0 + 2] * q2_inv_l,
                                q2_tDr0[q2_be0 + 3] * q2_inv_l,
                                q2_tDr0[q2_be0 + 4] * q2_inv_l,
                                q2_tDr0[q2_be0 + 5] * q2_inv_l,
                                q2_tDr0[q2_be0 + 6] * q2_inv_l,
                                q2_tDr0[q2_be0 + 7] * q2_inv_l,
                            )
                        if _cutlass.const_expr(self.dv_valid_half0 > 64):
                            if q2_wg == _cutlass.Int32(0):
                                q2_o0_e1 = tCt_acc_staged[None, None, None, 2][(None, None), 0, 0]
                                _cute.copy(
                                    q2_tiled_t2r,
                                    q2_thr_t2r.partition_S(_cute.local_tile(q2_o0_e1, (self.bm_cta, 64), (0, 1))),
                                    q2_tDr0,
                                )
                            else:
                                q2_o1_e1 = tCt_acc_staged[None, None, None, 3][(None, None), 0, 0]
                                _cute.copy(
                                    q2_tiled_t2r,
                                    q2_thr_t2r.partition_S(_cute.local_tile(q2_o1_e1, (self.bm_cta, 64), (0, 1))),
                                    q2_tDr0,
                                )
                            _cute.arch.fence_view_async_tmem_load()
                            for q2_e1 in _cutlass.range_constexpr(8):
                                q2_ae1 = q2_sP_row1 + ((_cutlass.Uint32(q2_e1) ^ q2_sP_sw) * _cutlass.Uint32(16))
                                q2_be1 = q2_e1 * 8
                                _cvt8_none_sts128(
                                    q2_ae1,
                                    q2_tDr0[q2_be1 + 0] * q2_inv_l,
                                    q2_tDr0[q2_be1 + 1] * q2_inv_l,
                                    q2_tDr0[q2_be1 + 2] * q2_inv_l,
                                    q2_tDr0[q2_be1 + 3] * q2_inv_l,
                                    q2_tDr0[q2_be1 + 4] * q2_inv_l,
                                    q2_tDr0[q2_be1 + 5] * q2_inv_l,
                                    q2_tDr0[q2_be1 + 6] * q2_inv_l,
                                    q2_tDr0[q2_be1 + 7] * q2_inv_l,
                                )
                        if q2_wg == _cutlass.Int32(0):
                            wg0_bar.arrive_and_wait()
                        else:
                            wg1_bar.arrive_and_wait()

                        q2_gc0 = _cutlass.Int64(q2_c8_col)
                        for q2_rb0 in _cutlass.range_constexpr(8):
                            q2_re0 = _cutlass.Int32(q2_rb0 * 16) + q2_r_loc
                            if q2_re0 < q2_my_cnt:
                                q2_sw0 = q2_c8_u32 ^ (_cutlass.Uint32(q2_re0) & _cutlass.Uint32(7))
                                q2_sa0 = (
                                    q2_sP_wg_base
                                    + _cutlass.Uint32(q2_re0) * _cutlass.Uint32(128)
                                    + q2_sw0 * _cutlass.Uint32(16)
                                )
                                q2_ga0 = q2_mO_base + (
                                    q2_h_base + _cutlass.Int64(q2_my_q_base + q2_re0) * q2_r_stride + q2_gc0
                                ) * _cutlass.Int64(2)
                                _lds128_stg128(q2_sa0, q2_ga0)
                        if _cutlass.const_expr(self.dv_valid_half0 > 64):
                            q2_gc1 = _cutlass.Int64(64) + _cutlass.Int64(q2_c8_col)
                            q2_sE1 = q2_sP_wg_base + _cutlass.Uint32(16384)
                            for q2_rb1 in _cutlass.range_constexpr(8):
                                q2_re1 = _cutlass.Int32(q2_rb1 * 16) + q2_r_loc
                                if q2_re1 < q2_my_cnt:
                                    q2_sw1 = q2_c8_u32 ^ (_cutlass.Uint32(q2_re1) & _cutlass.Uint32(7))
                                    q2_sa1 = (
                                        q2_sE1
                                        + _cutlass.Uint32(q2_re1) * _cutlass.Uint32(128)
                                        + q2_sw1 * _cutlass.Uint32(16)
                                    )
                                    q2_ga1 = q2_mO_base + (
                                        q2_h_base + _cutlass.Int64(q2_my_q_base + q2_re1) * q2_r_stride + q2_gc1
                                    ) * _cutlass.Int64(2)
                                    _lds128_stg128(q2_sa1, q2_ga1)

            else:
                # ---- WG0 (half_id=0, cols 0..63) & WG1 (half_id=1, cols 64..127): 256-thr Softmax + Epilogue ----
                if _cutlass.const_expr(_REG_INC is not None):
                    _REG_INC(self.reg_wg_soft)

                half_id = warp_idx >> _cutlass.Int32(2)
                tidx_wg = tidx - (half_id << _cutlass.Int32(7))
                s_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 2)
                pv_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 2)
                pv_consumed = _cutlass.Int32(0)

                tCt_sample_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                tCt_sub64 = _cute.local_tile(tCt_sample_2d, (self.bm_cta, 64), (0, 0))
                copy_atom_t2r = _cute.make_copy_atom(
                    _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x32, pack=_tcgen05.Pack.NONE),
                    _cutlass.Float32,
                )
                tiled_t2r = _tcgen05.make_tmem_copy(copy_atom_t2r, tCt_sub64)
                thr_t2r = tiled_t2r.get_slice(tidx_wg)
                copy_atom_r2t = _cute.make_copy_atom(
                    _tcgen05.St32x32bOp(repeat=_tcgen05.Repetition.x32),
                    _cutlass.Float32,
                )
                tiled_r2t = _tcgen05.make_tmem_copy(copy_atom_r2t, tCt_sub64)
                thr_r2t = tiled_r2t.get_slice(tidx_wg)

                c_sub64 = _cute.make_identity_tensor((self.bm_cta, 64))
                tDc = thr_t2r.partition_D(c_sub64)
                row_loc = tDc[0][0]
                tDr_s = _cute.make_rmem_tensor(tDc.shape, _cutlass.Float32)

                sP_base_u32 = _cutlass.Uint32(sP.iterator.toint())
                sP_row_base = (
                    sP_base_u32
                    + _cutlass.Uint32(half_id) * _cutlass.Uint32(16384)
                    + _cutlass.Uint32(row_loc) * _cutlass.Uint32(128)
                )
                sP_sw_bits = (sP_row_base >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)

                my_row = my_q_base + row_loc
                m_scale = _cutlass.Float32(-1.0e38)
                l_half = _cutlass.Float32(0.0)
                scale_l2 = _cutlass.Float32(self.scale_log2e)
                neg_inf = _cutlass.Float32(-1.0e38)
                seq_k_i32 = _cutlass.Int32(self.seq_len_k)
                q_diag_lim = my_row + _cutlass.Int32(self.causal_offset)
                col_half_off = half_id * _cutlass.Int32(64)
                other_half = _cutlass.Int32(1) - half_id
                rm_my_addr = s_rm_u32 + _cutlass.Uint32((half_id * _cutlass.Int32(128) + row_loc) * _cutlass.Int32(4))
                rm_other_addr = s_rm_u32 + _cutlass.Uint32(
                    (other_half * _cutlass.Int32(128) + row_loc) * _cutlass.Int32(4)
                )

                for kt in _cutlass.range(0, num_k_tiles):
                    k_base = kt * _cutlass.Int32(self.bn_tile)

                    # 1. Single-pass 64-col S_tmem load + IMMEDIATE release so QK[kt+2] never stalls!
                    pipe_s.consumer_wait(s_cons)
                    tCt_s_2d = tCt_acc_staged[None, None, None, s_cons.index][(None, None), 0, 0]
                    tDt_s = thr_t2r.partition_S(_cute.local_tile(tCt_s_2d, (self.bm_cta, 64), (0, half_id)))
                    _cute.copy(tiled_t2r, tDt_s, tDr_s)
                    _cute.arch.fence_view_async_tmem_load()
                    pipe_s.consumer_release(s_cons)
                    s_cons.advance()

                    # 2. CTA-uniform mask predicate (~99% of causal tiles skip masking completely)
                    needs_mask = _cutlass.Int32(0)
                    if k_base + _cutlass.Int32(self.bn_tile) > seq_k_i32:
                        needs_mask = _cutlass.Int32(1)
                    if _cutlass.const_expr(self.causal):
                        if k_base + _cutlass.Int32(self.bn_tile) > my_q_base + _cutlass.Int32(self.causal_offset + 1):
                            needs_mask = _cutlass.Int32(1)

                    # 3. Branchless 4-way PTX max.f32 row_max over our 64 columns
                    m0 = neg_inf
                    m1 = neg_inf
                    m2 = neg_inf
                    m3 = neg_inf
                    if needs_mask == _cutlass.Int32(0):
                        for q4 in _cutlass.range_constexpr(16):
                            qb = q4 * 4
                            m0 = _fmax_f32(m0, tDr_s[qb + 0])
                            m1 = _fmax_f32(m1, tDr_s[qb + 1])
                            m2 = _fmax_f32(m2, tDr_s[qb + 2])
                            m3 = _fmax_f32(m3, tDr_s[qb + 3])
                    else:
                        c_off_m = k_base + col_half_off
                        for jm in _cutlass.range_constexpr(64):
                            kj_m = c_off_m + _cutlass.Int32(jm)
                            valid_m = kj_m < seq_k_i32
                            if _cutlass.const_expr(self.causal):
                                valid_m = valid_m & (kj_m <= q_diag_lim)
                            if valid_m:
                                m0 = _fmax_f32(m0, tDr_s[jm])
                    rm_half = _fmax_f32(_fmax_f32(m0, m1), _fmax_f32(m2, m3))

                    # 4. Exchange 64-col row_max between WG0 and WG1 (1 NamedBarrier, 256 threads)
                    flag_addr = s_flag_base_u32 + _cutlass.Uint32((kt & _cutlass.Int32(1)) * _cutlass.Int32(4))
                    _st_shared_f32(rm_my_addr, rm_half)
                    if tidx == _cutlass.Int32(0):
                        _st_shared_f32(flag_addr, _cutlass.Float32(0.0))
                    bar_soft.arrive_and_wait()
                    rm_other = _ld_shared_f32(rm_other_addr)
                    row_max = _fmax_f32(rm_half, rm_other)

                    # Exact lazy-rescale softmax: only rescale O_tmem when rm_scaled - m_scale > 8.0
                    # (BF16 shares FP32's 8-bit exponent range; exp2(8)=256 loses 0 mantissa bits!)
                    rm_scaled = neg_inf
                    if row_max > _cutlass.Float32(-1.0e30):
                        rm_scaled = row_max * scale_l2
                    alpha_v = _cutlass.Float32(1.0)
                    my_rescale = _cutlass.Int32(0)
                    if rm_scaled > _cutlass.Float32(-1.0e30):
                        if m_scale <= _cutlass.Float32(-1.0e30):
                            m_scale = rm_scaled
                        elif rm_scaled - m_scale > _cutlass.Float32(8.0):
                            alpha_v = _exp2_f32(m_scale - rm_scaled)
                            m_scale = rm_scaled
                            my_rescale = _cutlass.Int32(1)
                    shift_v = _cutlass.Float32(0.0)
                    if m_scale > _cutlass.Float32(-1.0e30):
                        shift_v = m_scale
                    if my_rescale == _cutlass.Int32(1):
                        _st_shared_f32(flag_addr, _cutlass.Float32(1.0))

                    # 5. Pure-arithmetic 64-wide FFMA + ex2 + FADD (zero ~{memory} barriers -> full SFU+FMA dual-issue!)
                    p_slot = kt & _cutlass.Int32(1)
                    rs0 = _cutlass.Float32(0.0)
                    rs1 = _cutlass.Float32(0.0)
                    rs2 = _cutlass.Float32(0.0)
                    rs3 = _cutlass.Float32(0.0)
                    neg_shift_v = _cutlass.Float32(0.0) - shift_v
                    sP_row_cur = sP_row_base + _cutlass.Uint32(p_slot) * _cutlass.Uint32(32768)
                    if needs_mask == _cutlass.Int32(0):
                        for c8_f in _cutlass.range_constexpr(8):
                            bf = c8_f * 8
                            p0 = _exp2_f32(_fma_f32(tDr_s[bf + 0], scale_l2, neg_shift_v))
                            p1 = _exp2_f32(_fma_f32(tDr_s[bf + 1], scale_l2, neg_shift_v))
                            p2 = _exp2_f32(_fma_f32(tDr_s[bf + 2], scale_l2, neg_shift_v))
                            p3 = _exp2_f32(_fma_f32(tDr_s[bf + 3], scale_l2, neg_shift_v))
                            p4 = _exp2_f32(_fma_f32(tDr_s[bf + 4], scale_l2, neg_shift_v))
                            p5 = _exp2_f32(_fma_f32(tDr_s[bf + 5], scale_l2, neg_shift_v))
                            p6 = _exp2_f32(_fma_f32(tDr_s[bf + 6], scale_l2, neg_shift_v))
                            p7 = _exp2_f32(_fma_f32(tDr_s[bf + 7], scale_l2, neg_shift_v))
                            tDr_s[bf + 0] = p0
                            tDr_s[bf + 1] = p1
                            tDr_s[bf + 2] = p2
                            tDr_s[bf + 3] = p3
                            tDr_s[bf + 4] = p4
                            tDr_s[bf + 5] = p5
                            tDr_s[bf + 6] = p6
                            tDr_s[bf + 7] = p7
                            rs0 = rs0 + (p0 + p4)
                            rs1 = rs1 + (p1 + p5)
                            rs2 = rs2 + (p2 + p6)
                            rs3 = rs3 + (p3 + p7)
                    else:
                        c_off_e = k_base + col_half_off
                        for je_g in _cutlass.range_constexpr(8):
                            for je_i in _cutlass.range_constexpr(8):
                                je = je_g * 8 + je_i
                                kj_e = c_off_e + _cutlass.Int32(je)
                                valid_e = kj_e < seq_k_i32
                                if _cutlass.const_expr(self.causal):
                                    valid_e = valid_e & (kj_e <= q_diag_lim)
                                pv_e = _cutlass.Float32(0.0)
                                if valid_e:
                                    pv_e = _exp2_f32(_fma_f32(tDr_s[je], scale_l2, neg_shift_v))
                                tDr_s[je] = pv_e
                                rs0 = rs0 + pv_e

                    # 6. Ensure PV[kt-2] finished reading sP[p_slot] (overlapped with exp2!), then 8x STS.128!
                    if (kt >= _cutlass.Int32(2)) & (pv_consumed < kt - _cutlass.Int32(1)):
                        pipe_pv.consumer_wait(pv_cons)
                        pipe_pv.consumer_release(pv_cons)
                        pv_cons.advance()
                        pv_consumed = pv_consumed + _cutlass.Int32(1)

                    for c8_w in _cutlass.range_constexpr(8):
                        bw = c8_w * 8
                        addr_pw = sP_row_cur + ((_cutlass.Uint32(c8_w) ^ sP_sw_bits) * _cutlass.Uint32(16))
                        _cvt8_none_sts128(
                            addr_pw,
                            tDr_s[bw + 0],
                            tDr_s[bw + 1],
                            tDr_s[bw + 2],
                            tDr_s[bw + 3],
                            tDr_s[bw + 4],
                            tDr_s[bw + 5],
                            tDr_s[bw + 6],
                            tDr_s[bw + 7],
                        )

                    l_half = l_half * alpha_v + ((rs0 + rs1) + (rs2 + rs3))
                    _cute.arch.fence_view_async_shared()
                    bar_soft.arrive_and_wait()

                    # 7. Rare (<0.1%) in-place TMEM O rescaling when any row's max jumped > 8.0
                    any_rescale = _ld_shared_f32(flag_addr)
                    if any_rescale > _cutlass.Float32(0.5):
                        if pv_consumed < kt:
                            pipe_pv.consumer_wait(pv_cons)
                            pipe_pv.consumer_release(pv_cons)
                            pv_cons.advance()
                            pv_consumed = pv_consumed + _cutlass.Int32(1)
                        if (half_id == _cutlass.Int32(0)) | _cutlass.const_expr(self.dv_valid_half0 > 64):
                            tCt_o0_rs = tCt_acc_staged[None, None, None, 2][(None, None), 0, 0]
                            tDt_o0_s = thr_t2r.partition_S(_cute.local_tile(tCt_o0_rs, (self.bm_cta, 64), (0, half_id)))
                            _cute.copy(tiled_t2r, tDt_o0_s, tDr_s)
                            _cute.arch.fence_view_async_tmem_load()
                            for j_rs0 in _cutlass.range_constexpr(64):
                                tDr_s[j_rs0] = tDr_s[j_rs0] * alpha_v
                            tDt_o0_d = thr_r2t.partition_D(_cute.local_tile(tCt_o0_rs, (self.bm_cta, 64), (0, half_id)))
                            _cute.copy(tiled_r2t, tDr_s, tDt_o0_d)
                            _cute.arch.fence_view_async_tmem_store()
                        if _cutlass.const_expr(self.num_v_halves == 2):
                            tCt_o1_rs = tCt_acc_staged[None, None, None, 3][(None, None), 0, 0]
                            tDt_o1_s = thr_t2r.partition_S(_cute.local_tile(tCt_o1_rs, (self.bm_cta, 64), (0, half_id)))
                            _cute.copy(tiled_t2r, tDt_o1_s, tDr_s)
                            _cute.arch.fence_view_async_tmem_load()
                            for j_rs1 in _cutlass.range_constexpr(64):
                                tDr_s[j_rs1] = tDr_s[j_rs1] * alpha_v
                            tDt_o1_d = thr_r2t.partition_D(_cute.local_tile(tCt_o1_rs, (self.bm_cta, 64), (0, half_id)))
                            _cute.copy(tiled_r2t, tDr_s, tDt_o1_d)
                            _cute.arch.fence_view_async_tmem_store()
                        bar_soft.arrive_and_wait()

                    # 8. Notify MMA (on CTA 0) that sP[p_slot] is ready (and O_tmem is rescaled if needed)
                    if tidx == _cutlass.Int32(0):
                        if is_leader_cta:
                            _mbar_arrive_local_release_cta(p_full_u32 + _cutlass.Uint32(p_slot * 8))
                        else:
                            _mbar_arrive_cta0_release(p_full_u32 + _cutlass.Uint32(p_slot * 8))

                # ---- Epilogue: combine l_half ONCE, drain final PV, write coalesced bf16 O & base-2 LSE ----
                _st_shared_f32(rm_my_addr, l_half)
                bar_soft.arrive_and_wait()
                l_other = _ld_shared_f32(rm_other_addr)
                l_total = l_half + l_other

                inv_l = _cutlass.Float32(0.0)
                lse_val = neg_inf
                if m_scale > _cutlass.Float32(-1.0e30):
                    safe_l = l_total
                    if safe_l < _cutlass.Float32(1.0e-30):
                        safe_l = _cutlass.Float32(1.0e-30)
                    inv_l = _rcp_f32(safe_l)
                    lse_val = m_scale + _log2_f32(safe_l)
                if (half_id == _cutlass.Int32(0)) & (my_row < _cutlass.Int32(self.seq_len_q)):
                    mL[q_bh, my_row] = lse_val

                # Drain up to 2 remaining PV pipeline commits so final O_tmem & sP are 100% ready
                if pv_consumed < num_k_tiles:
                    pipe_pv.consumer_wait(pv_cons)
                    pipe_pv.consumer_release(pv_cons)
                    pv_cons.advance()
                    pv_consumed = pv_consumed + _cutlass.Int32(1)
                if pv_consumed < num_k_tiles:
                    pipe_pv.consumer_wait(pv_cons)
                    pipe_pv.consumer_release(pv_cons)
                    pv_cons.advance()
                    pv_consumed = pv_consumed + _cutlass.Int32(1)

                r_local = tidx_wg >> _cutlass.Int32(3)
                c8_vec = tidx_wg & _cutlass.Int32(7)
                c8_vec_u32 = _cutlass.Uint32(c8_vec)
                c8_col_off = c8_vec * _cutlass.Int32(8)
                my_cnt = _cutlass.Int32(self.seq_len_q) - my_q_base
                if my_cnt < _cutlass.Int32(0):
                    my_cnt = _cutlass.Int32(0)
                if my_cnt > _cutlass.Int32(self.bm_cta):
                    my_cnt = _cutlass.Int32(self.bm_cta)

                mO_base_i64 = _cutlass.Int64(mO.iterator.toint())
                if _cutlass.const_expr(self.is_bshd):
                    head_elem_base = (
                        _cutlass.Int64(bz) * _cutlass.Int64(self.seq_len_q * self.num_heads) + _cutlass.Int64(by)
                    ) * _cutlass.Int64(self.dv)
                    row_elem_stride = _cutlass.Int64(self.num_heads * self.dv)
                else:
                    head_elem_base = _cutlass.Int64(q_bh) * _cutlass.Int64(self.seq_len_q * self.dv)
                    row_elem_stride = _cutlass.Int64(self.dv)

                if num_k_tiles == _cutlass.Int32(0):
                    if half_id == _cutlass.Int32(0):
                        for d_sub_z in _cutlass.range_constexpr(self.dv // 64):
                            g_col_z = _cutlass.Int64(d_sub_z * 64) + _cutlass.Int64(c8_col_off)
                            for rb_z in _cutlass.range_constexpr(8):
                                r_z = _cutlass.Int32(rb_z * 16) + r_local
                                if r_z < my_cnt:
                                    g_addr_z = mO_base_i64 + (
                                        head_elem_base + _cutlass.Int64(my_q_base + r_z) * row_elem_stride + g_col_z
                                    ) * _cutlass.Int64(2)
                                    _stg128_zero(g_addr_z)
                else:
                    # WG0 writes cols 0..63 via sP[0:16KiB]; WG1 writes cols 64..127 via sP[16:32KiB]
                    sE_base_h = sP_base_u32 + _cutlass.Uint32(half_id) * _cutlass.Uint32(16384)
                    if (half_id == _cutlass.Int32(0)) | _cutlass.const_expr(self.dv_valid_half0 > 64):
                        tCt_o0_2d = tCt_acc_staged[None, None, None, 2][(None, None), 0, 0]
                        tDt_o0_e = thr_t2r.partition_S(_cute.local_tile(tCt_o0_2d, (self.bm_cta, 64), (0, half_id)))
                        _cute.copy(tiled_t2r, tDt_o0_e, tDr_s)
                        _cute.arch.fence_view_async_tmem_load()
                        for c8_e0 in _cutlass.range_constexpr(8):
                            addr_e0 = sP_row_base + ((_cutlass.Uint32(c8_e0) ^ sP_sw_bits) * _cutlass.Uint32(16))
                            be0 = c8_e0 * 8
                            _cvt8_none_sts128(
                                addr_e0,
                                tDr_s[be0 + 0] * inv_l,
                                tDr_s[be0 + 1] * inv_l,
                                tDr_s[be0 + 2] * inv_l,
                                tDr_s[be0 + 3] * inv_l,
                                tDr_s[be0 + 4] * inv_l,
                                tDr_s[be0 + 5] * inv_l,
                                tDr_s[be0 + 6] * inv_l,
                                tDr_s[be0 + 7] * inv_l,
                            )
                        if half_id == _cutlass.Int32(0):
                            wg0_bar.arrive_and_wait()
                        else:
                            wg1_bar.arrive_and_wait()
                        g_col_e0 = _cutlass.Int64(col_half_off) + _cutlass.Int64(c8_col_off)
                        for rb_e0 in _cutlass.range_constexpr(8):
                            r_e0 = _cutlass.Int32(rb_e0 * 16) + r_local
                            if r_e0 < my_cnt:
                                sw_c8_e0 = c8_vec_u32 ^ (_cutlass.Uint32(r_e0) & _cutlass.Uint32(7))
                                s_addr_e0 = (
                                    sE_base_h
                                    + _cutlass.Uint32(r_e0) * _cutlass.Uint32(128)
                                    + sw_c8_e0 * _cutlass.Uint32(16)
                                )
                                g_addr_e0 = mO_base_i64 + (
                                    head_elem_base + _cutlass.Int64(my_q_base + r_e0) * row_elem_stride + g_col_e0
                                ) * _cutlass.Int64(2)
                                _lds128_stg128(s_addr_e0, g_addr_e0)
                        if half_id == _cutlass.Int32(0):
                            wg0_bar.arrive_and_wait()
                        else:
                            wg1_bar.arrive_and_wait()

                    if _cutlass.const_expr(self.num_v_halves == 2):
                        tCt_o1_2d = tCt_acc_staged[None, None, None, 3][(None, None), 0, 0]
                        tDt_o1_e = thr_t2r.partition_S(_cute.local_tile(tCt_o1_2d, (self.bm_cta, 64), (0, half_id)))
                        _cute.copy(tiled_t2r, tDt_o1_e, tDr_s)
                        _cute.arch.fence_view_async_tmem_load()
                        for c8_e1 in _cutlass.range_constexpr(8):
                            addr_e1 = sP_row_base + ((_cutlass.Uint32(c8_e1) ^ sP_sw_bits) * _cutlass.Uint32(16))
                            be1 = c8_e1 * 8
                            _cvt8_none_sts128(
                                addr_e1,
                                tDr_s[be1 + 0] * inv_l,
                                tDr_s[be1 + 1] * inv_l,
                                tDr_s[be1 + 2] * inv_l,
                                tDr_s[be1 + 3] * inv_l,
                                tDr_s[be1 + 4] * inv_l,
                                tDr_s[be1 + 5] * inv_l,
                                tDr_s[be1 + 6] * inv_l,
                                tDr_s[be1 + 7] * inv_l,
                            )
                        if half_id == _cutlass.Int32(0):
                            wg0_bar.arrive_and_wait()
                        else:
                            wg1_bar.arrive_and_wait()
                        g_col_e1 = _cutlass.Int64(128) + _cutlass.Int64(col_half_off) + _cutlass.Int64(c8_col_off)
                        for rb_e1 in _cutlass.range_constexpr(8):
                            r_e1 = _cutlass.Int32(rb_e1 * 16) + r_local
                            if r_e1 < my_cnt:
                                sw_c8_e1 = c8_vec_u32 ^ (_cutlass.Uint32(r_e1) & _cutlass.Uint32(7))
                                s_addr_e1 = (
                                    sE_base_h
                                    + _cutlass.Uint32(r_e1) * _cutlass.Uint32(128)
                                    + sw_c8_e1 * _cutlass.Uint32(16)
                                )
                                g_addr_e1 = mO_base_i64 + (
                                    head_elem_base + _cutlass.Int64(my_q_base + r_e1) * row_elem_stride + g_col_e1
                                ) * _cutlass.Int64(2)
                                _lds128_stg128(s_addr_e1, g_addr_e1)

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
            mO: _cute.Tensor,
            mL: _cute.Tensor,
        ):
            tiled_mma_qk_zero = _make_mma_op_bf16(
                (self.bm_tile, self.bn_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_qk_acc = _make_mma_op_bf16(
                (self.bm_tile, self.bn_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_pv_zero = _make_mma_op_bf16(
                (self.bm_tile, self.bn_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.MN,
            )
            tiled_mma_pv_acc = _make_mma_op_bf16(
                (self.bm_tile, self.bn_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.MN,
            )

            # 3D TMA views:
            # BSHD: mQ=(B*S_q, H, DK) -> (B*S_q, DK, H); mK=(B*S_k, HK, DK) -> (B*S_k, DK, HK);
            #       mV=(B*S_k, HK, DV) -> (DV, B*S_k, HK)
            # BHTD: mQ=(B*H, S_q, DK) -> (S_q, DK, B*H); mK=(B*HK, S_k, DK) -> (S_k, DK, B*HK);
            #       mV=(B*HK, S_k, DV) -> (DV, S_k, B*HK)
            if _cutlass.const_expr(self.is_bshd):
                mQ_mkh = _permute_tensor(mQ, [0, 2, 1])
                mK_nkh = _permute_tensor(mK, [0, 2, 1])
                mV_nkh = _permute_tensor(mV, [2, 0, 1])
            else:
                mQ_mkh = _permute_tensor(mQ, [1, 2, 0])
                mK_nkh = _permute_tensor(mK, [1, 2, 0])
                mV_nkh = _permute_tensor(mV, [2, 1, 0])

            mma_tiler_mnk = (self.bm_tile, self.bn_tile, self.bk)
            sQ_layout = _sm100_utils.make_smem_layout_a(
                tiled_mma_qk_zero, mma_tiler_mnk, _cutlass.BFloat16, self.q_slices_total
            )
            sK_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_qk_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_k_bufs
            )
            sV_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_pv_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_v_bufs
            )
            sP_layout = _sm100_utils.make_smem_layout_a(
                tiled_mma_pv_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_p_stages * 2
            )
            sQ_s0 = _cute.slice_(sQ_layout, (None, None, None, 0))
            sK_s0 = _cute.slice_(sK_layout, (None, None, None, 0))
            sV_s0 = _cute.slice_(sV_layout, (None, None, None, 0))

            cluster_layout_vmnk = _cute.make_layout((self.cluster_m, 1, 1, 1))
            g2s_op = _cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            tma_atom_q, tma_tensor_q = _MAKE_TMA_A(
                g2s_op, mQ_mkh, sQ_s0, mma_tiler_mnk, tiled_mma_qk_zero, cluster_layout_vmnk.shape
            )
            tma_atom_k, tma_tensor_k = _MAKE_TMA_B(
                g2s_op, mK_nkh, sK_s0, mma_tiler_mnk, tiled_mma_qk_zero, cluster_layout_vmnk.shape
            )
            tma_atom_v, tma_tensor_v = _MAKE_TMA_B(
                g2s_op, mV_nkh, sV_s0, mma_tiler_mnk, tiled_mma_pv_zero, cluster_layout_vmnk.shape
            )

            q_grid_units = self.num_q_pairs if self.use_2q_pingpong else self.num_q_tiles
            grid_x = q_grid_units * self.num_heads * 2
            self.kernel(
                tiled_mma_qk_zero,
                tiled_mma_qk_acc,
                tiled_mma_pv_zero,
                tiled_mma_pv_acc,
                tma_atom_q,
                tma_tensor_q,
                tma_atom_k,
                tma_tensor_k,
                tma_atom_v,
                tma_tensor_v,
                mO,
                mL,
                sQ_layout,
                sK_layout,
                sV_layout,
                sP_layout,
            ).launch(
                grid=(grid_x, 1, self.batch),
                block=(self.num_threads, 1, 1),
                cluster=(self.cluster_m, 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

    # =========================================================================
    # 2. Blackwell SM100 2-CTA tcgen05 Zero-Atomic Backward dQ Kernel
    # =========================================================================

    class CuteFa4BwdDQKernel:
        """Zero-atomic 2-CTA ``cta_group=2`` Blackwell SM100 FA4 ``dQ`` backward kernel.

        Uses persistent TMEM ``dQ`` accumulators (1 or 2 ``(256, 128)`` stages),
        split-half 256-thread Softmax/dS warpgroups (WG0 cols ``0..63``, WG1 cols
        ``64..127``), unified K/V K-major circular TMA ring, and 1-step lookahead
        overlapping ``S[k+1]/dP[k+1]`` with ``exp2 + dS[k]``.
        """

        def __init__(
            self,
            *,
            batch,
            num_heads,
            num_kv_heads,
            seq_len_q,
            seq_len_k,
            head_dim_qk,
            head_dim_v,
            softmax_scale,
            causal,
            causal_offset,
            is_bshd,
        ):
            self.batch = int(batch)
            self.num_heads = int(num_heads)
            self.num_kv_heads = int(num_kv_heads)
            self.gqa = self.num_heads // self.num_kv_heads
            self.seq_len_q = int(seq_len_q)
            self.seq_len_k = int(seq_len_k)
            self.dk = int(head_dim_qk)
            self.dv = int(head_dim_v)
            self.scale_f = float(softmax_scale)
            self.scale_log2e = float(softmax_scale) * _LOG2E
            self.causal = bool(causal)
            self.causal_offset = int(causal_offset)
            self.is_bshd = bool(is_bshd)

            self.cta_group = _tcgen05.CtaGroup.TWO
            self.cluster_m = 2
            self.bm_tile = 256
            self.bm_cta = 128
            self.bn_tile = 128
            self.bk = 64

            self.num_k_qk = self.dk // self.bk
            self.num_k_v = self.dv // self.bk
            self.num_dk_halves = 2 if self.dk > 128 else 1
            self.dk_valid_half0 = min(128, self.dk)
            self.dk_valid_half1 = max(0, self.dk - 128)
            self.num_threads = 384
            self.tma_warp_id = 8
            self.mma_warp_id = 9

            # SMEM ring budgets (strictly <= 225.5 KiB < 227 KiB):
            # D=128:  Q(32)+dO(32)+KV_k(48,6)+K_mn(32,4)+dS(64, 2 stages)               = 208 KiB
            # MLA:    Q(48)+dO(32)+KV_k(48,6)+K_mn(24,3)+K_mn64(8,2)+dS(64, 2 stages)   = 224 KiB
            # D=256:  Q(64)+dO(64)+KV_k(32,4)+K_mn(32,4)+dS(32, 1 stage)                = 224 KiB
            self.use_mn64 = self.dk_valid_half1 == 64
            self.num_ds_stages = 1 if (self.dk + self.dv) >= 512 else 2
            self.num_kv_k_bufs = 6 if self.use_mn64 else (4 if (self.dk + self.dv) >= 512 else 6)
            self.num_k_mn_bufs = 3 if self.use_mn64 else 4
            self.num_k_mn64_bufs = 2 if self.use_mn64 else 1
            self.num_q_tiles = (self.seq_len_q + self.bm_tile - 1) // self.bm_tile
            self.use_kvh_outer = (self.num_kv_heads >= 2) and (
                (self.num_q_tiles >= 16) if self.gqa == 1 else (self.num_q_tiles * self.gqa >= 64)
            )
            self.num_k_tiles_total = (self.seq_len_k + self.bn_tile - 1) // self.bn_tile
            self.q_slice_tx_bytes = self.bm_tile * self.bk * 2
            self.b_slice_tx_bytes = self.bn_tile * self.bk * 2
            self.b64_slice_tx_bytes = 64 * self.bk * 2
            self.tmem_alloc_cols = 512

            # 384 threads (63/64 reg units): WG0 inc(216), WG1 inc(216), WG2 dec(72) -> 504*128 = 64,512 <= 65,536
            self.reg_wg_ds = 216
            self.reg_wg_tma = 72

            qdo_mbar_cnt = (self.num_k_qk + self.num_k_v) * 2
            kvk_mbar_cnt = self.num_kv_k_bufs * 2
            kmn_mbar_cnt = self.num_k_mn_bufs * 2
            kmn64_mbar_cnt = self.num_k_mn64_bufs * 2
            ds_stages = self.num_ds_stages
            ds_done_mbar_cnt = ds_stages * 2

            @_cute.struct
            class _Fa4BwdDQSharedStorage:
                qdo_mbar: _cute.struct.MemRange[_cutlass.Int64, qdo_mbar_cnt]
                kvk_mbar: _cute.struct.MemRange[_cutlass.Int64, kvk_mbar_cnt]
                kmn_mbar: _cute.struct.MemRange[_cutlass.Int64, kmn_mbar_cnt]
                kmn64_mbar: _cute.struct.MemRange[_cutlass.Int64, kmn64_mbar_cnt]
                s_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dp_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dq_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                ds_done_mbar: _cute.struct.MemRange[_cutlass.Int64, ds_done_mbar_cnt]
                ds_full_mbar: _cute.struct.MemRange[_cutlass.Int64, ds_stages]
                tmem_dealloc_mbar: _cutlass.Int64
                tmem_holding_buf: _cutlass.Int32

            self.shared_storage = _Fa4BwdDQSharedStorage

        @_cute.kernel
        def kernel(
            self,
            tiled_mma_k_zero: _cute.TiledMma,
            tiled_mma_k_acc: _cute.TiledMma,
            tiled_mma_mn_zero: _cute.TiledMma,
            tiled_mma_mn_acc: _cute.TiledMma,
            tiled_mma_mn64_zero: _cute.TiledMma,
            tiled_mma_mn64_acc: _cute.TiledMma,
            tma_atom_q: _cute.CopyAtom,
            tma_tensor_q: _cute.Tensor,
            tma_atom_do: _cute.CopyAtom,
            tma_tensor_do: _cute.Tensor,
            tma_atom_kk: _cute.CopyAtom,
            tma_tensor_kk: _cute.Tensor,
            tma_atom_vk: _cute.CopyAtom,
            tma_tensor_vk: _cute.Tensor,
            tma_atom_kmn: _cute.CopyAtom,
            tma_tensor_kmn: _cute.Tensor,
            tma_atom_kmn64: _cute.CopyAtom,
            tma_tensor_kmn64: _cute.Tensor,
            mL: _cute.Tensor,
            mDelta: _cute.Tensor,
            mdQ: _cute.Tensor,
            sQ_layout: _cute.ComposedLayout,
            sdO_layout: _cute.ComposedLayout,
            sKVk_layout: _cute.ComposedLayout,
            sKmn_layout: _cute.ComposedLayout,
            sKmn64_layout: _cute.ComposedLayout,
            sdS_layout: _cute.ComposedLayout,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, bidz = _cute.arch.block_idx()
            warp_idx = _cute.arch.make_warp_uniform(_cute.arch.warp_idx())
            cta_rank = _cute.arch.make_warp_uniform(_cute.arch.block_idx_in_cluster())
            is_leader_cta = cta_rank == _cutlass.Int32(0)

            # kv_head-outer LPT: all 74 clusters share 1 KV head's K/V in L2 (~95-98.5% hit!)
            cluster_x = bidx >> _cutlass.Int32(1)
            bz = bidz
            if _cutlass.const_expr(self.use_kvh_outer):
                per_kvh_dq = _cutlass.Int32(self.num_q_tiles * self.gqa)
                kv_head = cluster_x // per_kvh_dq
                rem_kvh_dq = cluster_x - kv_head * per_kvh_dq
                if _cutlass.const_expr(self.gqa == 1):
                    q_tile_raw = rem_kvh_dq
                    by = kv_head
                else:
                    q_tile_raw = rem_kvh_dq // _cutlass.Int32(self.gqa)
                    g_idx_dq = rem_kvh_dq - q_tile_raw * _cutlass.Int32(self.gqa)
                    by = kv_head * _cutlass.Int32(self.gqa) + g_idx_dq
            else:
                q_tile_raw = cluster_x // _cutlass.Int32(self.num_heads)
                by = cluster_x - q_tile_raw * _cutlass.Int32(self.num_heads)
                if _cutlass.const_expr(self.gqa == 1):
                    kv_head = by
                else:
                    kv_head = by // _cutlass.Int32(self.gqa)

            if _cutlass.const_expr(self.causal):
                q_tile = _cutlass.Int32(self.num_q_tiles - 1) - q_tile_raw
            else:
                q_tile = q_tile_raw

            q_cluster_base = q_tile * _cutlass.Int32(self.bm_tile)
            my_q_base = q_cluster_base + cta_rank * _cutlass.Int32(self.bm_cta)

            if _cutlass.const_expr(self.causal):
                k_hi = q_cluster_base + _cutlass.Int32(self.bm_tile + self.causal_offset)
                if k_hi > _cutlass.Int32(self.seq_len_k):
                    k_hi = _cutlass.Int32(self.seq_len_k)
                if k_hi < _cutlass.Int32(0):
                    k_hi = _cutlass.Int32(0)
                num_k_tiles = (k_hi + _cutlass.Int32(self.bn_tile - 1)) // _cutlass.Int32(self.bn_tile)
            else:
                num_k_tiles = _cutlass.Int32(self.num_k_tiles_total)

            q_bh = bz * _cutlass.Int32(self.num_heads) + by
            kv_bh = bz * _cutlass.Int32(self.num_kv_heads) + kv_head

            if _cutlass.const_expr(self.is_bshd and self.batch > 1):
                q_tile_tma = bz * _cutlass.Int32(self.seq_len_q // self.bm_tile) + q_tile
                k_tile_base_tma = bz * _cutlass.Int32(self.seq_len_k // self.bn_tile)
                k_sub_base_tma = bz * _cutlass.Int32(self.seq_len_k // self.bk)
                q_slice_id = by
                kv_slice_id = kv_head
            else:
                q_tile_tma = q_tile
                k_tile_base_tma = _cutlass.Int32(0)
                k_sub_base_tma = _cutlass.Int32(0)
                if _cutlass.const_expr(self.is_bshd):
                    q_slice_id = by
                    kv_slice_id = kv_head
                else:
                    q_slice_id = q_bh
                    kv_slice_id = kv_bh

            smem = _cu_utils.SmemAllocator()
            sQ = _alloc_smem_tensor(smem, _cutlass.BFloat16, sQ_layout, byte_alignment=1024)
            sdO = _alloc_smem_tensor(smem, _cutlass.BFloat16, sdO_layout, byte_alignment=1024)
            sKVk = _alloc_smem_tensor(smem, _cutlass.BFloat16, sKVk_layout, byte_alignment=1024)
            sKmn = _alloc_smem_tensor(smem, _cutlass.BFloat16, sKmn_layout, byte_alignment=1024)
            if _cutlass.const_expr(self.use_mn64):
                sKmn64 = _alloc_smem_tensor(smem, _cutlass.BFloat16, sKmn64_layout, byte_alignment=1024)
            else:
                sKmn64 = sKmn
            sdS = _alloc_smem_tensor(smem, _cutlass.BFloat16, sdS_layout, byte_alignment=1024)
            storage = smem.allocate(self.shared_storage)

            cta_layout_vmnk = _cute.make_layout((self.cluster_m, 1, 1, 1))
            pipe_qdo = _cu_pipe.PipelineTmaUmma.create(
                barrier_storage=storage.qdo_mbar.data_ptr(),
                num_stages=self.num_k_qk + self.num_k_v,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                tx_count=self.q_slice_tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_kvk = _cu_pipe.PipelineTmaUmma.create(
                barrier_storage=storage.kvk_mbar.data_ptr(),
                num_stages=self.num_kv_k_bufs,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                tx_count=self.b_slice_tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_kmn = _cu_pipe.PipelineTmaUmma.create(
                barrier_storage=storage.kmn_mbar.data_ptr(),
                num_stages=self.num_k_mn_bufs,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                tx_count=self.b_slice_tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
            )
            if _cutlass.const_expr(self.use_mn64):
                pipe_kmn64 = _cu_pipe.PipelineTmaUmma.create(
                    barrier_storage=storage.kmn64_mbar.data_ptr(),
                    num_stages=self.num_k_mn64_bufs,
                    producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                    consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                    tx_count=self.b64_slice_tx_bytes,
                    cta_layout_vmnk=cta_layout_vmnk,
                )
            pipe_s = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.s_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_dp = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.dp_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_dq = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.dq_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_ds_done = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.ds_done_mbar.data_ptr(),
                num_stages=self.num_ds_stages,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )

            tmem_bar = _cu_pipe.NamedBarrier(barrier_id=1, num_threads=self.num_threads)
            wg0_bar = _cu_pipe.NamedBarrier(barrier_id=2, num_threads=128)
            wg1_bar = _cu_pipe.NamedBarrier(barrier_id=3, num_threads=128)

            ds_full_u32 = _cutlass.Uint32(storage.ds_full_mbar.data_ptr().toint())

            if tidx == _cutlass.Int32(0):
                if is_leader_cta:
                    # Both WG0 and WG1 on both CTAs arrive = 4 arrivals per stage
                    for s_ds_i in _cutlass.range_constexpr(self.num_ds_stages):
                        _mbar_init_cnt(ds_full_u32 + _cutlass.Uint32(s_ds_i * 8), _cutlass.Uint32(4))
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
            if _cutlass.const_expr(self.use_mn64):
                tiled_mma_mn64_zero.set(_tcgen05.Field.ACCUMULATE, False)
                tiled_mma_mn64_acc.set(_tcgen05.Field.ACCUMULATE, True)

            acc_shape_staged = _cute.append(tiled_mma_k_zero.partition_shape_C((self.bm_tile, self.bn_tile)), 4)
            tCt_acc_staged = _cute.make_tensor(tmem_base, tiled_mma_k_zero.make_fragment_C(acc_shape_staged).layout)

            if warp_idx >= _cutlass.Int32(8):
                if _cutlass.const_expr(_REG_DEC is not None):
                    _REG_DEC(self.reg_wg_tma)

                if warp_idx == _cutlass.Int32(self.tma_warp_id):
                    if num_k_tiles > _cutlass.Int32(0):
                        thr_mma_k = tiled_mma_k_zero.get_slice(cta_rank)
                        thr_mma_mn = tiled_mma_mn_zero.get_slice(cta_rank)
                        sQ_grp = _cute.group_modes(sQ, 0, 3)
                        sdO_grp = _cute.group_modes(sdO, 0, 3)
                        sKVk_grp = _cute.group_modes(sKVk, 0, 3)
                        sKmn_grp = _cute.group_modes(sKmn, 0, 3)
                        if _cutlass.const_expr(self.use_mn64):
                            thr_mma_mn64 = tiled_mma_mn64_zero.get_slice(cta_rank)
                            sKmn64_grp = _cute.group_modes(sKmn64, 0, 3)
                            kmn64_prod = _cu_pipe.make_pipeline_state(
                                _cu_pipe.PipelineUserType.Producer, self.num_k_mn64_bufs
                            )
                            gKmn64_h = tma_tensor_kmn64[None, None, kv_slice_id]

                        # Load stationary Q and dO once
                        qdo_prod = _cu_pipe.make_pipeline_state(
                            _cu_pipe.PipelineUserType.Producer, self.num_k_qk + self.num_k_v
                        )
                        gQ_h = tma_tensor_q[None, None, q_slice_id]
                        gQ_mk = _cute.local_tile(gQ_h, (self.bm_tile, self.bk), (q_tile_tma, None))
                        tCgQ = thr_mma_k.partition_A(gQ_mk)
                        tAsQ, tAgQ = _cpasync.tma_partition(
                            tma_atom_q, 0, _cute.make_layout(1), sQ_grp, _cute.group_modes(tCgQ, 0, 3)
                        )
                        for tma_kk_q in _cutlass.range_constexpr(self.num_k_qk):
                            pipe_qdo.producer_acquire(qdo_prod)
                            tma_bar_q = pipe_qdo.producer_get_barrier(qdo_prod)
                            _cute.copy(tma_atom_q, tAgQ[None, tma_kk_q], tAsQ[None, tma_kk_q], tma_bar_ptr=tma_bar_q)
                            qdo_prod.advance()

                        gdO_h = tma_tensor_do[None, None, q_slice_id]
                        gdO_mk = _cute.local_tile(gdO_h, (self.bm_tile, self.bk), (q_tile_tma, None))
                        tCgdO = thr_mma_k.partition_A(gdO_mk)
                        tAsdO, tAgdO = _cpasync.tma_partition(
                            tma_atom_do, 0, _cute.make_layout(1), sdO_grp, _cute.group_modes(tCgdO, 0, 3)
                        )
                        for tma_kv_o in _cutlass.range_constexpr(self.num_k_v):
                            pipe_qdo.producer_acquire(qdo_prod)
                            tma_bar_do = pipe_qdo.producer_get_barrier(qdo_prod)
                            _cute.copy(tma_atom_do, tAgdO[None, tma_kv_o], tAsdO[None, tma_kv_o], tma_bar_ptr=tma_bar_do)
                            qdo_prod.advance()

                        kvk_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_kv_k_bufs)
                        kmn_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_k_mn_bufs)
                        gKk_h = tma_tensor_kk[None, None, kv_slice_id]
                        gVk_h = tma_tensor_vk[None, None, kv_slice_id]
                        gKmn_h = tma_tensor_kmn[None, None, kv_slice_id]

                        # Prologue: load K_k[0] and V_k[0]
                        gKk_0 = _cute.local_tile(gKk_h, (self.bn_tile, self.bk), (k_tile_base_tma, None))
                        tCgKk0 = thr_mma_k.partition_B(gKk_0)
                        tBsKk0, tBgKk0 = _cpasync.tma_partition(
                            tma_atom_kk, 0, _cute.make_layout(1), sKVk_grp, _cute.group_modes(tCgKk0, 0, 3)
                        )
                        for tma_kk0 in _cutlass.range_constexpr(self.num_k_qk):
                            pipe_kvk.producer_acquire(kvk_prod)
                            tma_bar_kk0 = pipe_kvk.producer_get_barrier(kvk_prod)
                            _cute.copy(
                                tma_atom_kk,
                                tBgKk0[None, tma_kk0],
                                tBsKk0[None, kvk_prod.index],
                                tma_bar_ptr=tma_bar_kk0,
                            )
                            kvk_prod.advance()

                        gVk_0 = _cute.local_tile(gVk_h, (self.bn_tile, self.bk), (k_tile_base_tma, None))
                        tCgVk0 = thr_mma_k.partition_B(gVk_0)
                        tBsVk0, tBgVk0 = _cpasync.tma_partition(
                            tma_atom_vk, 0, _cute.make_layout(1), sKVk_grp, _cute.group_modes(tCgVk0, 0, 3)
                        )
                        for tma_kv0 in _cutlass.range_constexpr(self.num_k_v):
                            pipe_kvk.producer_acquire(kvk_prod)
                            tma_bar_vk0 = pipe_kvk.producer_get_barrier(kvk_prod)
                            _cute.copy(
                                tma_atom_vk,
                                tBgVk0[None, tma_kv0],
                                tBsVk0[None, kvk_prod.index],
                                tma_bar_ptr=tma_bar_vk0,
                            )
                            kvk_prod.advance()

                        # Steady-state: prefetch K_k[kt+1]/V_k[kt+1] then K_mn[kt]
                        for tma_kt in _cutlass.range(0, num_k_tiles):
                            if tma_kt + _cutlass.Int32(1) < num_k_tiles:
                                kt1_tma = k_tile_base_tma + tma_kt + _cutlass.Int32(1)
                                gKk_n = _cute.local_tile(gKk_h, (self.bn_tile, self.bk), (kt1_tma, None))
                                tCgKk = thr_mma_k.partition_B(gKk_n)
                                tBsKk, tBgKk = _cpasync.tma_partition(
                                    tma_atom_kk, 0, _cute.make_layout(1), sKVk_grp, _cute.group_modes(tCgKk, 0, 3)
                                )
                                for tma_kk in _cutlass.range_constexpr(self.num_k_qk):
                                    pipe_kvk.producer_acquire(kvk_prod)
                                    tma_bar_kk = pipe_kvk.producer_get_barrier(kvk_prod)
                                    _cute.copy(
                                        tma_atom_kk,
                                        tBgKk[None, tma_kk],
                                        tBsKk[None, kvk_prod.index],
                                        tma_bar_ptr=tma_bar_kk,
                                    )
                                    kvk_prod.advance()

                                gVk_n = _cute.local_tile(gVk_h, (self.bn_tile, self.bk), (kt1_tma, None))
                                tCgVk = thr_mma_k.partition_B(gVk_n)
                                tBsVk, tBgVk = _cpasync.tma_partition(
                                    tma_atom_vk, 0, _cute.make_layout(1), sKVk_grp, _cute.group_modes(tCgVk, 0, 3)
                                )
                                for tma_kv in _cutlass.range_constexpr(self.num_k_v):
                                    pipe_kvk.producer_acquire(kvk_prod)
                                    tma_bar_vk = pipe_kvk.producer_get_barrier(kvk_prod)
                                    _cute.copy(
                                        tma_atom_vk,
                                        tBgVk[None, tma_kv],
                                        tBsVk[None, kvk_prod.index],
                                        tma_bar_ptr=tma_bar_vk,
                                    )
                                    kvk_prod.advance()

                            k_sub0 = k_sub_base_tma + (tma_kt << _cutlass.Int32(1))
                            for tma_dh in _cutlass.range_constexpr(self.num_dk_halves):
                                if _cutlass.const_expr((tma_dh == 1) and self.use_mn64):
                                    gKmn_64 = _cute.local_tile(gKmn64_h, (64, self.bk), (2, None))
                                    tCgKmn64 = thr_mma_mn64.partition_B(gKmn_64)
                                    tBsKmn64, tBgKmn64 = _cpasync.tma_partition(
                                        tma_atom_kmn64,
                                        0,
                                        _cute.make_layout(1),
                                        sKmn64_grp,
                                        _cute.group_modes(tCgKmn64, 0, 3),
                                    )
                                    for tma_ks64 in _cutlass.range_constexpr(2):
                                        pipe_kmn64.producer_acquire(kmn64_prod)
                                        tma_bar_kmn64 = pipe_kmn64.producer_get_barrier(kmn64_prod)
                                        _cute.copy(
                                            tma_atom_kmn64,
                                            tBgKmn64[None, k_sub0 + _cutlass.Int32(tma_ks64)],
                                            tBsKmn64[None, kmn64_prod.index],
                                            tma_bar_ptr=tma_bar_kmn64,
                                        )
                                        kmn64_prod.advance()
                                else:
                                    gKmn_dh = _cute.local_tile(gKmn_h, (self.bn_tile, self.bk), (tma_dh, None))
                                    tCgKmn = thr_mma_mn.partition_B(gKmn_dh)
                                    tBsKmn, tBgKmn = _cpasync.tma_partition(
                                        tma_atom_kmn, 0, _cute.make_layout(1), sKmn_grp, _cute.group_modes(tCgKmn, 0, 3)
                                    )
                                    for tma_ks in _cutlass.range_constexpr(2):
                                        pipe_kmn.producer_acquire(kmn_prod)
                                        tma_bar_kmn = pipe_kmn.producer_get_barrier(kmn_prod)
                                        _cute.copy(
                                            tma_atom_kmn,
                                            tBgKmn[None, k_sub0 + _cutlass.Int32(tma_ks)],
                                            tBsKmn[None, kmn_prod.index],
                                            tma_bar_ptr=tma_bar_kmn,
                                        )
                                        kmn_prod.advance()

                elif warp_idx == _cutlass.Int32(self.mma_warp_id):
                    if is_leader_cta & (num_k_tiles > _cutlass.Int32(0)):
                        qdo_cons = _cu_pipe.make_pipeline_state(
                            _cu_pipe.PipelineUserType.Consumer, self.num_k_qk + self.num_k_v
                        )
                        kvk_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_kv_k_bufs)
                        kmn_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_k_mn_bufs)
                        s_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        dp_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        dq_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        ds_done_prod = _cu_pipe.make_pipeline_state(
                            _cu_pipe.PipelineUserType.Producer, self.num_ds_stages
                        )

                        tCrQ = tiled_mma_k_zero.make_fragment_A(sQ)
                        tCrdO = tiled_mma_k_zero.make_fragment_A(sdO)
                        tCrKVk = tiled_mma_k_zero.make_fragment_B(sKVk)
                        tCrdS = tiled_mma_mn_zero.make_fragment_A(sdS)
                        tCrKmn = tiled_mma_mn_zero.make_fragment_B(sKmn)
                        num_k_blocks = _cute.size(tCrQ, mode=[2])
                        if _cutlass.const_expr(self.use_mn64):
                            kmn64_cons = _cu_pipe.make_pipeline_state(
                                _cu_pipe.PipelineUserType.Consumer, self.num_k_mn64_bufs
                            )
                            tCrdS64 = tiled_mma_mn64_zero.make_fragment_A(sdS)
                            tCrKmn64 = tiled_mma_mn64_zero.make_fragment_B(sKmn64)
                            acc64_shape = _cute.append(tiled_mma_mn64_zero.partition_shape_C((self.bm_tile, 64)), 8)
                            tCt_acc64_staged = _cute.make_tensor(
                                tmem_base, tiled_mma_mn64_zero.make_fragment_C(acc64_shape).layout
                            )
                            tCt_dq1_64 = tCt_acc64_staged[None, None, None, 6]

                        tCt_s = tCt_acc_staged[None, None, None, 0]
                        tCt_dp = tCt_acc_staged[None, None, None, 1]

                        for _s in _cutlass.range_constexpr(self.num_k_qk + self.num_k_v):
                            pipe_qdo.consumer_wait(qdo_cons)
                            qdo_cons.advance()

                        # Prologue: S[0] = Q @ K[0]^T, dP[0] = dO @ V[0]^T
                        pipe_s.producer_acquire(s_prod)
                        for kk in _cutlass.range_constexpr(self.num_k_qk):
                            pipe_kvk.consumer_wait(kvk_cons)
                            tCrQ_0 = tCrQ[None, None, None, kk]
                            tCrKk_0 = tCrKVk[None, None, None, kvk_cons.index]
                            if _cutlass.const_expr(kk == 0):
                                _cute.gemm(tiled_mma_k_zero, tCt_s, tCrQ_0[None, None, 0], tCrKk_0[None, None, 0], tCt_s)
                                for ki in _cutlass.range_constexpr(1, num_k_blocks):
                                    _cute.gemm(
                                        tiled_mma_k_acc, tCt_s, tCrQ_0[None, None, ki], tCrKk_0[None, None, ki], tCt_s
                                    )
                            else:
                                for ki in _cutlass.range_constexpr(num_k_blocks):
                                    _cute.gemm(
                                        tiled_mma_k_acc, tCt_s, tCrQ_0[None, None, ki], tCrKk_0[None, None, ki], tCt_s
                                    )
                            pipe_kvk.consumer_release(kvk_cons)
                            kvk_cons.advance()
                        pipe_s.producer_commit(s_prod)
                        s_prod.advance()

                        pipe_dp.producer_acquire(dp_prod)
                        for kv in _cutlass.range_constexpr(self.num_k_v):
                            pipe_kvk.consumer_wait(kvk_cons)
                            tCrdO_0 = tCrdO[None, None, None, kv]
                            tCrVk_0 = tCrKVk[None, None, None, kvk_cons.index]
                            if _cutlass.const_expr(kv == 0):
                                _cute.gemm(
                                    tiled_mma_k_zero, tCt_dp, tCrdO_0[None, None, 0], tCrVk_0[None, None, 0], tCt_dp
                                )
                                for ki in _cutlass.range_constexpr(1, num_k_blocks):
                                    _cute.gemm(
                                        tiled_mma_k_acc, tCt_dp, tCrdO_0[None, None, ki], tCrVk_0[None, None, ki], tCt_dp
                                    )
                            else:
                                for ki in _cutlass.range_constexpr(num_k_blocks):
                                    _cute.gemm(
                                        tiled_mma_k_acc, tCt_dp, tCrdO_0[None, None, ki], tCrVk_0[None, None, ki], tCt_dp
                                    )
                            pipe_kvk.consumer_release(kvk_cons)
                            kvk_cons.advance()
                        pipe_dp.producer_commit(dp_prod)
                        dp_prod.advance()

                        pipe_dq.producer_acquire(dq_prod)

                        for kt in _cutlass.range(0, num_k_tiles):
                            # 1-step lookahead: run S[kt+1], dP[kt+1] WHILE WG0+WG1 compute exp2+dS[kt]!
                            if kt + _cutlass.Int32(1) < num_k_tiles:
                                pipe_s.producer_acquire(s_prod)
                                for kk in _cutlass.range_constexpr(self.num_k_qk):
                                    pipe_kvk.consumer_wait(kvk_cons)
                                    tCrQ_k = tCrQ[None, None, None, kk]
                                    tCrKk_k = tCrKVk[None, None, None, kvk_cons.index]
                                    if _cutlass.const_expr(kk == 0):
                                        _cute.gemm(
                                            tiled_mma_k_zero,
                                            tCt_s,
                                            tCrQ_k[None, None, 0],
                                            tCrKk_k[None, None, 0],
                                            tCt_s,
                                        )
                                        for ki in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                tCt_s,
                                                tCrQ_k[None, None, ki],
                                                tCrKk_k[None, None, ki],
                                                tCt_s,
                                            )
                                    else:
                                        for ki in _cutlass.range_constexpr(num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                tCt_s,
                                                tCrQ_k[None, None, ki],
                                                tCrKk_k[None, None, ki],
                                                tCt_s,
                                            )
                                    pipe_kvk.consumer_release(kvk_cons)
                                    kvk_cons.advance()
                                pipe_s.producer_commit(s_prod)
                                s_prod.advance()

                                pipe_dp.producer_acquire(dp_prod)
                                for kv in _cutlass.range_constexpr(self.num_k_v):
                                    pipe_kvk.consumer_wait(kvk_cons)
                                    tCrdO_k = tCrdO[None, None, None, kv]
                                    tCrVk_k = tCrKVk[None, None, None, kvk_cons.index]
                                    if _cutlass.const_expr(kv == 0):
                                        _cute.gemm(
                                            tiled_mma_k_zero,
                                            tCt_dp,
                                            tCrdO_k[None, None, 0],
                                            tCrVk_k[None, None, 0],
                                            tCt_dp,
                                        )
                                        for ki in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                tCt_dp,
                                                tCrdO_k[None, None, ki],
                                                tCrVk_k[None, None, ki],
                                                tCt_dp,
                                            )
                                    else:
                                        for ki in _cutlass.range_constexpr(num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                tCt_dp,
                                                tCrdO_k[None, None, ki],
                                                tCrVk_k[None, None, ki],
                                                tCt_dp,
                                            )
                                    pipe_kvk.consumer_release(kvk_cons)
                                    kvk_cons.advance()
                                pipe_dp.producer_commit(dp_prod)
                                dp_prod.advance()

                            # Wait for dS[kt] from WG0+WG1 across both CTAs
                            if _cutlass.const_expr(self.num_ds_stages == 2):
                                ds_slot_m = kt & _cutlass.Int32(1)
                                ds_phase_m = (kt >> _cutlass.Int32(1)) & _cutlass.Int32(1)
                            else:
                                ds_slot_m = _cutlass.Int32(0)
                                ds_phase_m = kt & _cutlass.Int32(1)
                            _mw_dq_dsfull(ds_full_u32 + _cutlass.Uint32(ds_slot_m * 8), _cutlass.Uint32(ds_phase_m))
                            pipe_ds_done.producer_acquire(ds_done_prod)

                            # Accumulate dQ_tmem += dS[kt] @ K_mn[kt] (native (256, 64) for MLA dh=1!)
                            ds_base_slice = ds_slot_m << _cutlass.Int32(1)
                            for dh in _cutlass.range_constexpr(self.num_dk_halves):
                                if _cutlass.const_expr((dh == 1) and self.use_mn64):
                                    for ks64 in _cutlass.range_constexpr(2):
                                        pipe_kmn64.consumer_wait(kmn64_cons)
                                        tCrdS_mn64 = tCrdS64[None, None, None, ds_base_slice + _cutlass.Int32(ks64)]
                                        tCrKmn64_s = tCrKmn64[None, None, None, kmn64_cons.index]
                                        if (kt == _cutlass.Int32(0)) & _cutlass.const_expr(ks64 == 0):
                                            _cute.gemm(
                                                tiled_mma_mn64_zero,
                                                tCt_dq1_64,
                                                tCrdS_mn64[None, None, 0],
                                                tCrKmn64_s[None, None, 0],
                                                tCt_dq1_64,
                                            )
                                            for ki64a in _cutlass.range_constexpr(1, num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_mn64_acc,
                                                    tCt_dq1_64,
                                                    tCrdS_mn64[None, None, ki64a],
                                                    tCrKmn64_s[None, None, ki64a],
                                                    tCt_dq1_64,
                                                )
                                        else:
                                            for ki64b in _cutlass.range_constexpr(num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_mn64_acc,
                                                    tCt_dq1_64,
                                                    tCrdS_mn64[None, None, ki64b],
                                                    tCrKmn64_s[None, None, ki64b],
                                                    tCt_dq1_64,
                                                )
                                        pipe_kmn64.consumer_release(kmn64_cons)
                                        kmn64_cons.advance()
                                else:
                                    tCt_dq = tCt_acc_staged[None, None, None, _cutlass.Int32(2 + dh)]
                                    for ks in _cutlass.range_constexpr(2):
                                        pipe_kmn.consumer_wait(kmn_cons)
                                        tCrdS_mn = tCrdS[None, None, None, ds_base_slice + _cutlass.Int32(ks)]
                                        tCrKmn_s = tCrKmn[None, None, None, kmn_cons.index]
                                        if (kt == _cutlass.Int32(0)) & _cutlass.const_expr(ks == 0):
                                            _cute.gemm(
                                                tiled_mma_mn_zero,
                                                tCt_dq,
                                                tCrdS_mn[None, None, 0],
                                                tCrKmn_s[None, None, 0],
                                                tCt_dq,
                                            )
                                            for ki in _cutlass.range_constexpr(1, num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_mn_acc,
                                                    tCt_dq,
                                                    tCrdS_mn[None, None, ki],
                                                    tCrKmn_s[None, None, ki],
                                                    tCt_dq,
                                                )
                                        else:
                                            for ki in _cutlass.range_constexpr(num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_mn_acc,
                                                    tCt_dq,
                                                    tCrdS_mn[None, None, ki],
                                                    tCrKmn_s[None, None, ki],
                                                    tCt_dq,
                                                )
                                        pipe_kmn.consumer_release(kmn_cons)
                                        kmn_cons.advance()

                            # Hardware tcgen05.commit guarantees sdS reads finished before WG0+WG1 overwrite!
                            pipe_ds_done.producer_commit(ds_done_prod)
                            ds_done_prod.advance()

                        pipe_dq.producer_commit(dq_prod)
                        dq_prod.advance()

            else:
                # ---- WG0 (half_id=0, cols 0..63) & WG1 (half_id=1, cols 64..127) ----
                if _cutlass.const_expr(_REG_INC is not None):
                    _REG_INC(self.reg_wg_ds)

                half_id = warp_idx >> _cutlass.Int32(2)
                tidx_wg = tidx - (half_id << _cutlass.Int32(7))
                s_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                dp_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                dq_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                ds_done_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_ds_stages)

                tCt_sample_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                tCt_sub64 = _cute.local_tile(tCt_sample_2d, (self.bm_cta, 64), (0, 0))
                copy_atom_t2r = _cute.make_copy_atom(
                    _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x32, pack=_tcgen05.Pack.NONE),
                    _cutlass.Float32,
                )
                tiled_t2r = _tcgen05.make_tmem_copy(copy_atom_t2r, tCt_sub64)
                thr_t2r = tiled_t2r.get_slice(tidx_wg)
                c_sub64 = _cute.make_identity_tensor((self.bm_cta, 64))
                tDc = thr_t2r.partition_D(c_sub64)
                row_loc = tDc[0][0]
                tDr_s = _cute.make_rmem_tensor(tDc.shape, _cutlass.Float32)
                tDr_dp = _cute.make_rmem_tensor(tDc.shape, _cutlass.Float32)

                my_row = my_q_base + row_loc
                neg_l_val = _cutlass.Float32(0.0)
                d_val = _cutlass.Float32(0.0)
                if my_row < _cutlass.Int32(self.seq_len_q):
                    l_raw = mL[q_bh, my_row]
                    if l_raw > _cutlass.Float32(-1.0e30):
                        neg_l_val = _cutlass.Float32(0.0) - l_raw
                    d_val = mDelta[q_bh, my_row]

                sdS_base_u32 = _cutlass.Uint32(sdS.iterator.toint())
                sdS_row_base = (
                    sdS_base_u32
                    + _cutlass.Uint32(half_id) * _cutlass.Uint32(16384)
                    + _cutlass.Uint32(row_loc) * _cutlass.Uint32(128)
                )
                sdS_sw_bits = (sdS_row_base >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)

                scale_l2 = _cutlass.Float32(self.scale_log2e)
                seq_q_i32 = _cutlass.Int32(self.seq_len_q)
                seq_k_i32 = _cutlass.Int32(self.seq_len_k)
                q_diag_lim = my_row + _cutlass.Int32(self.causal_offset)
                col_half_off = half_id * _cutlass.Int32(64)

                tCt_s_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                tCt_dp_2d = tCt_acc_staged[None, None, None, 1][(None, None), 0, 0]

                for kt_w in _cutlass.range(0, num_k_tiles):
                    k_base = kt_w * _cutlass.Int32(self.bn_tile)

                    # Drain S[kt_w] and dP[kt_w] for our 64-col half, then immediately release TMEM for kt_w+1!
                    pipe_s.consumer_wait(s_cons)
                    tDt_s = thr_t2r.partition_S(_cute.local_tile(tCt_s_2d, (self.bm_cta, 64), (0, half_id)))
                    _cute.copy(tiled_t2r, tDt_s, tDr_s)
                    _cute.arch.fence_view_async_tmem_load()
                    pipe_s.consumer_release(s_cons)
                    s_cons.advance()

                    pipe_dp.consumer_wait(dp_cons)
                    tDt_dp = thr_t2r.partition_S(_cute.local_tile(tCt_dp_2d, (self.bm_cta, 64), (0, half_id)))
                    _cute.copy(tiled_t2r, tDt_dp, tDr_dp)
                    _cute.arch.fence_view_async_tmem_load()
                    pipe_dp.consumer_release(dp_cons)
                    dp_cons.advance()

                    needs_mask = _cutlass.Int32(0)
                    if (my_q_base + _cutlass.Int32(self.bm_cta) > seq_q_i32) | (
                        k_base + _cutlass.Int32(self.bn_tile) > seq_k_i32
                    ):
                        needs_mask = _cutlass.Int32(1)
                    if _cutlass.const_expr(self.causal):
                        if k_base + _cutlass.Int32(self.bn_tile) > my_q_base + _cutlass.Int32(self.causal_offset + 1):
                            needs_mask = _cutlass.Int32(1)

                    if _cutlass.const_expr(self.num_ds_stages == 2):
                        # Double-buffered sdS: pure-arithmetic 64x FMA+EX2+MUL (zero ~{memory}!), then 8x STS.128
                        ds_slot_w = kt_w & _cutlass.Int32(1)
                        sdS_row_cur = sdS_row_base + _cutlass.Uint32(ds_slot_w) * _cutlass.Uint32(32768)
                        if needs_mask == _cutlass.Int32(0):
                            for c8_f in _cutlass.range_constexpr(8):
                                bf = c8_f * 8
                                tDr_s[bf + 0] = _exp2_f32(_fma_f32(tDr_s[bf + 0], scale_l2, neg_l_val)) * (
                                    tDr_dp[bf + 0] - d_val
                                )
                                tDr_s[bf + 1] = _exp2_f32(_fma_f32(tDr_s[bf + 1], scale_l2, neg_l_val)) * (
                                    tDr_dp[bf + 1] - d_val
                                )
                                tDr_s[bf + 2] = _exp2_f32(_fma_f32(tDr_s[bf + 2], scale_l2, neg_l_val)) * (
                                    tDr_dp[bf + 2] - d_val
                                )
                                tDr_s[bf + 3] = _exp2_f32(_fma_f32(tDr_s[bf + 3], scale_l2, neg_l_val)) * (
                                    tDr_dp[bf + 3] - d_val
                                )
                                tDr_s[bf + 4] = _exp2_f32(_fma_f32(tDr_s[bf + 4], scale_l2, neg_l_val)) * (
                                    tDr_dp[bf + 4] - d_val
                                )
                                tDr_s[bf + 5] = _exp2_f32(_fma_f32(tDr_s[bf + 5], scale_l2, neg_l_val)) * (
                                    tDr_dp[bf + 5] - d_val
                                )
                                tDr_s[bf + 6] = _exp2_f32(_fma_f32(tDr_s[bf + 6], scale_l2, neg_l_val)) * (
                                    tDr_dp[bf + 6] - d_val
                                )
                                tDr_s[bf + 7] = _exp2_f32(_fma_f32(tDr_s[bf + 7], scale_l2, neg_l_val)) * (
                                    tDr_dp[bf + 7] - d_val
                                )
                        else:
                            q_valid = my_row < seq_q_i32
                            c_off = k_base + col_half_off
                            for j_g in _cutlass.range_constexpr(8):
                                for j_i in _cutlass.range_constexpr(8):
                                    j = j_g * 8 + j_i
                                    kj = c_off + _cutlass.Int32(j)
                                    valid = q_valid & (kj < seq_k_i32)
                                    if _cutlass.const_expr(self.causal):
                                        valid = valid & (kj <= q_diag_lim)
                                    ds_v = _cutlass.Float32(0.0)
                                    if valid:
                                        pv = _exp2_f32(_fma_f32(tDr_s[j], scale_l2, neg_l_val))
                                        ds_v = pv * (tDr_dp[j] - d_val)
                                    tDr_s[j] = ds_v
                        if kt_w >= _cutlass.Int32(2):
                            pipe_ds_done.consumer_wait(ds_done_cons)
                            pipe_ds_done.consumer_release(ds_done_cons)
                            ds_done_cons.advance()
                        for c8_m in _cutlass.range_constexpr(8):
                            addr_dm = sdS_row_cur + ((_cutlass.Uint32(c8_m) ^ sdS_sw_bits) * _cutlass.Uint32(16))
                            bm = c8_m * 8
                            _cvt8_none_sts128(
                                addr_dm,
                                tDr_s[bm + 0],
                                tDr_s[bm + 1],
                                tDr_s[bm + 2],
                                tDr_s[bm + 3],
                                tDr_s[bm + 4],
                                tDr_s[bm + 5],
                                tDr_s[bm + 6],
                                tDr_s[bm + 7],
                            )
                    else:
                        ds_slot_w = _cutlass.Int32(0)
                        if needs_mask == _cutlass.Int32(0):
                            for js_g in _cutlass.range_constexpr(8):
                                js_b = js_g * 8
                                tDr_s[js_b + 0] = _exp2_f32(_fma_f32(tDr_s[js_b + 0], scale_l2, neg_l_val)) * (
                                    tDr_dp[js_b + 0] - d_val
                                )
                                tDr_s[js_b + 1] = _exp2_f32(_fma_f32(tDr_s[js_b + 1], scale_l2, neg_l_val)) * (
                                    tDr_dp[js_b + 1] - d_val
                                )
                                tDr_s[js_b + 2] = _exp2_f32(_fma_f32(tDr_s[js_b + 2], scale_l2, neg_l_val)) * (
                                    tDr_dp[js_b + 2] - d_val
                                )
                                tDr_s[js_b + 3] = _exp2_f32(_fma_f32(tDr_s[js_b + 3], scale_l2, neg_l_val)) * (
                                    tDr_dp[js_b + 3] - d_val
                                )
                                tDr_s[js_b + 4] = _exp2_f32(_fma_f32(tDr_s[js_b + 4], scale_l2, neg_l_val)) * (
                                    tDr_dp[js_b + 4] - d_val
                                )
                                tDr_s[js_b + 5] = _exp2_f32(_fma_f32(tDr_s[js_b + 5], scale_l2, neg_l_val)) * (
                                    tDr_dp[js_b + 5] - d_val
                                )
                                tDr_s[js_b + 6] = _exp2_f32(_fma_f32(tDr_s[js_b + 6], scale_l2, neg_l_val)) * (
                                    tDr_dp[js_b + 6] - d_val
                                )
                                tDr_s[js_b + 7] = _exp2_f32(_fma_f32(tDr_s[js_b + 7], scale_l2, neg_l_val)) * (
                                    tDr_dp[js_b + 7] - d_val
                                )
                        else:
                            q_valid_s = my_row < seq_q_i32
                            c_off_s = k_base + col_half_off
                            for js1_g in _cutlass.range_constexpr(8):
                                for js1_i in _cutlass.range_constexpr(8):
                                    j_s1 = js1_g * 8 + js1_i
                                    kj_s = c_off_s + _cutlass.Int32(j_s1)
                                    valid_s = q_valid_s & (kj_s < seq_k_i32)
                                    if _cutlass.const_expr(self.causal):
                                        valid_s = valid_s & (kj_s <= q_diag_lim)
                                    ds_v_s = _cutlass.Float32(0.0)
                                    if valid_s:
                                        pv_s2 = _exp2_f32(_fma_f32(tDr_s[j_s1], scale_l2, neg_l_val))
                                        ds_v_s = pv_s2 * (tDr_dp[j_s1] - d_val)
                                    tDr_s[j_s1] = ds_v_s

                        # Single-stage sdS (D=256): overlap exp2 with previous dQ MMA, then wait & store
                        if kt_w >= _cutlass.Int32(1):
                            pipe_ds_done.consumer_wait(ds_done_cons)
                            pipe_ds_done.consumer_release(ds_done_cons)
                            ds_done_cons.advance()

                        for c8_s in _cutlass.range_constexpr(8):
                            addr_ds = sdS_row_base + ((_cutlass.Uint32(c8_s) ^ sdS_sw_bits) * _cutlass.Uint32(16))
                            bs = c8_s * 8
                            _cvt8_none_sts128(
                                addr_ds,
                                tDr_s[bs + 0],
                                tDr_s[bs + 1],
                                tDr_s[bs + 2],
                                tDr_s[bs + 3],
                                tDr_s[bs + 4],
                                tDr_s[bs + 5],
                                tDr_s[bs + 6],
                                tDr_s[bs + 7],
                            )
                    _cute.arch.fence_view_async_shared()
                    if half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()
                    if tidx_wg == _cutlass.Int32(0):
                        if is_leader_cta:
                            _mbar_arrive_local_release_cta(ds_full_u32 + _cutlass.Uint32(ds_slot_w * 8))
                        else:
                            _mbar_arrive_cta0_release(ds_full_u32 + _cutlass.Uint32(ds_slot_w * 8))

                # Epilogue: wait for persistent dQ_tmem, scale by softmax_scale, store coalesced bf16!
                r_local = tidx_wg >> _cutlass.Int32(3)
                c8_vec = tidx_wg & _cutlass.Int32(7)
                c8_vec_u32 = _cutlass.Uint32(c8_vec)
                c8_col_off = c8_vec * _cutlass.Int32(8)
                my_cnt = _cutlass.Int32(self.seq_len_q) - my_q_base
                if my_cnt < _cutlass.Int32(0):
                    my_cnt = _cutlass.Int32(0)
                if my_cnt > _cutlass.Int32(self.bm_cta):
                    my_cnt = _cutlass.Int32(self.bm_cta)

                mdQ_base_i64 = _cutlass.Int64(mdQ.iterator.toint())
                if _cutlass.const_expr(self.is_bshd):
                    head_elem_base = (
                        _cutlass.Int64(bz) * _cutlass.Int64(self.seq_len_q * self.num_heads) + _cutlass.Int64(by)
                    ) * _cutlass.Int64(self.dk)
                    row_elem_stride = _cutlass.Int64(self.num_heads * self.dk)
                else:
                    head_elem_base = _cutlass.Int64(q_bh) * _cutlass.Int64(self.seq_len_q * self.dk)
                    row_elem_stride = _cutlass.Int64(self.dk)

                scale_f = _cutlass.Float32(self.scale_f)
                if num_k_tiles == _cutlass.Int32(0):
                    # Fully masked Q tile -> zero dQ
                    if half_id == _cutlass.Int32(0):
                        for d_sub_z in _cutlass.range_constexpr(self.dk // 64):
                            g_col_z = _cutlass.Int64(d_sub_z * 64) + _cutlass.Int64(c8_col_off)
                            for rb_z in _cutlass.range_constexpr(8):
                                r_z = _cutlass.Int32(rb_z * 16) + r_local
                                if r_z < my_cnt:
                                    g_addr_z = mdQ_base_i64 + (
                                        head_elem_base + _cutlass.Int64(my_q_base + r_z) * row_elem_stride + g_col_z
                                    ) * _cutlass.Int64(2)
                                    _stg128_zero(g_addr_z)
                else:
                    pipe_ds_done.consumer_wait(ds_done_cons)
                    pipe_ds_done.consumer_release(ds_done_cons)
                    ds_done_cons.advance()
                    if _cutlass.const_expr(self.num_ds_stages == 2):
                        if num_k_tiles >= _cutlass.Int32(2):
                            pipe_ds_done.consumer_wait(ds_done_cons)
                            pipe_ds_done.consumer_release(ds_done_cons)
                            ds_done_cons.advance()
                    pipe_dq.consumer_wait(dq_cons)
                    # WG0 writes cols 0..63 (using sdS[0:16KiB]); WG1 writes cols 64..127 (using sdS[16:32KiB])
                    # simultaneously! Then for DK > 128, WG0 writes 128..191 and WG1 writes 192..255!
                    tCt_dq0_2d = tCt_acc_staged[None, None, None, 2][(None, None), 0, 0]
                    sE_base_h = sdS_base_u32 + _cutlass.Uint32(half_id) * _cutlass.Uint32(16384)
                    if (half_id == _cutlass.Int32(0)) | _cutlass.const_expr(self.dk_valid_half0 > 64):
                        tDt_dq0 = thr_t2r.partition_S(_cute.local_tile(tCt_dq0_2d, (self.bm_cta, 64), (0, half_id)))
                        _cute.copy(tiled_t2r, tDt_dq0, tDr_s)
                        _cute.arch.fence_view_async_tmem_load()
                        for c8_0 in _cutlass.range_constexpr(8):
                            addr_0 = sdS_row_base + ((_cutlass.Uint32(c8_0) ^ sdS_sw_bits) * _cutlass.Uint32(16))
                            b_0 = c8_0 * 8
                            _cvt8_none_sts128(
                                addr_0,
                                tDr_s[b_0 + 0] * scale_f,
                                tDr_s[b_0 + 1] * scale_f,
                                tDr_s[b_0 + 2] * scale_f,
                                tDr_s[b_0 + 3] * scale_f,
                                tDr_s[b_0 + 4] * scale_f,
                                tDr_s[b_0 + 5] * scale_f,
                                tDr_s[b_0 + 6] * scale_f,
                                tDr_s[b_0 + 7] * scale_f,
                            )
                        if half_id == _cutlass.Int32(0):
                            wg0_bar.arrive_and_wait()
                        else:
                            wg1_bar.arrive_and_wait()
                        g_col_0 = _cutlass.Int64(col_half_off) + _cutlass.Int64(c8_col_off)
                        for rb_0 in _cutlass.range_constexpr(8):
                            r_0 = _cutlass.Int32(rb_0 * 16) + r_local
                            if r_0 < my_cnt:
                                sw_c8_0 = c8_vec_u32 ^ (_cutlass.Uint32(r_0) & _cutlass.Uint32(7))
                                s_addr_0 = (
                                    sE_base_h
                                    + _cutlass.Uint32(r_0) * _cutlass.Uint32(128)
                                    + sw_c8_0 * _cutlass.Uint32(16)
                                )
                                g_addr_0 = mdQ_base_i64 + (
                                    head_elem_base + _cutlass.Int64(my_q_base + r_0) * row_elem_stride + g_col_0
                                ) * _cutlass.Int64(2)
                                _lds128_stg128(s_addr_0, g_addr_0)
                        if half_id == _cutlass.Int32(0):
                            wg0_bar.arrive_and_wait()
                        else:
                            wg1_bar.arrive_and_wait()

                    if _cutlass.const_expr(self.num_dk_halves == 2):
                        tCt_dq1_2d = tCt_acc_staged[None, None, None, 3][(None, None), 0, 0]
                        if (half_id == _cutlass.Int32(0)) | _cutlass.const_expr(self.dk_valid_half1 > 64):
                            tDt_dq1 = thr_t2r.partition_S(_cute.local_tile(tCt_dq1_2d, (self.bm_cta, 64), (0, half_id)))
                            _cute.copy(tiled_t2r, tDt_dq1, tDr_s)
                            _cute.arch.fence_view_async_tmem_load()
                            for c8_1 in _cutlass.range_constexpr(8):
                                addr_1 = sdS_row_base + ((_cutlass.Uint32(c8_1) ^ sdS_sw_bits) * _cutlass.Uint32(16))
                                b_1 = c8_1 * 8
                                _cvt8_none_sts128(
                                    addr_1,
                                    tDr_s[b_1 + 0] * scale_f,
                                    tDr_s[b_1 + 1] * scale_f,
                                    tDr_s[b_1 + 2] * scale_f,
                                    tDr_s[b_1 + 3] * scale_f,
                                    tDr_s[b_1 + 4] * scale_f,
                                    tDr_s[b_1 + 5] * scale_f,
                                    tDr_s[b_1 + 6] * scale_f,
                                    tDr_s[b_1 + 7] * scale_f,
                                )
                            if half_id == _cutlass.Int32(0):
                                wg0_bar.arrive_and_wait()
                            else:
                                wg1_bar.arrive_and_wait()
                            g_col_i64_2 = _cutlass.Int64(128) + _cutlass.Int64(col_half_off) + _cutlass.Int64(c8_col_off)
                            for rb_1 in _cutlass.range_constexpr(8):
                                r_1 = _cutlass.Int32(rb_1 * 16) + r_local
                                if r_1 < my_cnt:
                                    sw_c8_1 = c8_vec_u32 ^ (_cutlass.Uint32(r_1) & _cutlass.Uint32(7))
                                    s_addr_1 = (
                                        sE_base_h
                                        + _cutlass.Uint32(r_1) * _cutlass.Uint32(128)
                                        + sw_c8_1 * _cutlass.Uint32(16)
                                    )
                                    g_addr_1 = mdQ_base_i64 + (
                                        head_elem_base + _cutlass.Int64(my_q_base + r_1) * row_elem_stride + g_col_i64_2
                                    ) * _cutlass.Int64(2)
                                    _lds128_stg128(s_addr_1, g_addr_1)

                    pipe_dq.consumer_release(dq_cons)
                    dq_cons.advance()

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
            mL: _cute.Tensor,
            mDelta: _cute.Tensor,
            mdQ: _cute.Tensor,
        ):
            tiled_mma_k_zero = _make_mma_op_bf16(
                (self.bm_tile, self.bn_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_k_acc = _make_mma_op_bf16(
                (self.bm_tile, self.bn_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_mn_zero = _make_mma_op_bf16(
                (self.bm_tile, self.bn_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.MN,
            )
            tiled_mma_mn_acc = _make_mma_op_bf16(
                (self.bm_tile, self.bn_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.MN,
            )

            if _cutlass.const_expr(self.is_bshd):
                mQ_mkh = _permute_tensor(mQ, [0, 2, 1])
                mdO_mkh = _permute_tensor(mdO, [0, 2, 1])
                mKk_nkh = _permute_tensor(mK, [0, 2, 1])
                mVk_nkh = _permute_tensor(mV, [0, 2, 1])
                mKmn_nkh = _permute_tensor(mK, [2, 0, 1])
            else:
                mQ_mkh = _permute_tensor(mQ, [1, 2, 0])
                mdO_mkh = _permute_tensor(mdO, [1, 2, 0])
                mKk_nkh = _permute_tensor(mK, [1, 2, 0])
                mVk_nkh = _permute_tensor(mV, [1, 2, 0])
                mKmn_nkh = _permute_tensor(mK, [2, 1, 0])

            mma_tiler_mnk = (self.bm_tile, self.bn_tile, self.bk)
            sQ_layout = _sm100_utils.make_smem_layout_a(
                tiled_mma_k_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_k_qk
            )
            sdO_layout = _sm100_utils.make_smem_layout_a(
                tiled_mma_k_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_k_v
            )
            sKVk_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_k_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_kv_k_bufs
            )
            sKmn_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_mn_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_k_mn_bufs
            )
            sdS_layout = _sm100_utils.make_smem_layout_a(
                tiled_mma_mn_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_ds_stages * 2
            )

            sQ_s0 = _cute.slice_(sQ_layout, (None, None, None, 0))
            sdO_s0 = _cute.slice_(sdO_layout, (None, None, None, 0))
            sKVk_s0 = _cute.slice_(sKVk_layout, (None, None, None, 0))
            sKmn_s0 = _cute.slice_(sKmn_layout, (None, None, None, 0))

            cluster_layout_vmnk = _cute.make_layout((self.cluster_m, 1, 1, 1))
            g2s_op = _cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            tma_atom_q, tma_tensor_q = _MAKE_TMA_A(
                g2s_op, mQ_mkh, sQ_s0, mma_tiler_mnk, tiled_mma_k_zero, cluster_layout_vmnk.shape
            )
            tma_atom_do, tma_tensor_do = _MAKE_TMA_A(
                g2s_op, mdO_mkh, sdO_s0, mma_tiler_mnk, tiled_mma_k_zero, cluster_layout_vmnk.shape
            )
            tma_atom_kk, tma_tensor_kk = _MAKE_TMA_B(
                g2s_op, mKk_nkh, sKVk_s0, mma_tiler_mnk, tiled_mma_k_zero, cluster_layout_vmnk.shape
            )
            tma_atom_vk, tma_tensor_vk = _MAKE_TMA_B(
                g2s_op, mVk_nkh, sKVk_s0, mma_tiler_mnk, tiled_mma_k_zero, cluster_layout_vmnk.shape
            )
            tma_atom_kmn, tma_tensor_kmn = _MAKE_TMA_B(
                g2s_op, mKmn_nkh, sKmn_s0, mma_tiler_mnk, tiled_mma_mn_zero, cluster_layout_vmnk.shape
            )
            if _cutlass.const_expr(self.use_mn64):
                tiled_mma_mn64_zero = _make_mma_op_bf16(
                    (self.bm_tile, 64),
                    self.cta_group,
                    _tcgen05.OperandSource.SMEM,
                    _MAJOR_MODE.K,
                    _MAJOR_MODE.MN,
                )
                tiled_mma_mn64_acc = _make_mma_op_bf16(
                    (self.bm_tile, 64),
                    self.cta_group,
                    _tcgen05.OperandSource.SMEM,
                    _MAJOR_MODE.K,
                    _MAJOR_MODE.MN,
                )
                mma_tiler_mnk64 = (self.bm_tile, 64, self.bk)
                sKmn64_layout = _sm100_utils.make_smem_layout_b(
                    tiled_mma_mn64_zero, mma_tiler_mnk64, _cutlass.BFloat16, self.num_k_mn64_bufs
                )
                sKmn64_s0 = _cute.slice_(sKmn64_layout, (None, None, None, 0))
                tma_atom_kmn64, tma_tensor_kmn64 = _MAKE_TMA_B(
                    g2s_op, mKmn_nkh, sKmn64_s0, mma_tiler_mnk64, tiled_mma_mn64_zero, cluster_layout_vmnk.shape
                )
            else:
                tiled_mma_mn64_zero = tiled_mma_mn_zero
                tiled_mma_mn64_acc = tiled_mma_mn_acc
                sKmn64_layout = sKmn_layout
                tma_atom_kmn64 = tma_atom_kmn
                tma_tensor_kmn64 = tma_tensor_kmn

            grid_x = self.num_q_tiles * self.num_heads * 2
            self.kernel(
                tiled_mma_k_zero,
                tiled_mma_k_acc,
                tiled_mma_mn_zero,
                tiled_mma_mn_acc,
                tiled_mma_mn64_zero,
                tiled_mma_mn64_acc,
                tma_atom_q,
                tma_tensor_q,
                tma_atom_do,
                tma_tensor_do,
                tma_atom_kk,
                tma_tensor_kk,
                tma_atom_vk,
                tma_tensor_vk,
                tma_atom_kmn,
                tma_tensor_kmn,
                tma_atom_kmn64,
                tma_tensor_kmn64,
                mL,
                mDelta,
                mdQ,
                sQ_layout,
                sdO_layout,
                sKVk_layout,
                sKmn_layout,
                sKmn64_layout,
                sdS_layout,
            ).launch(
                grid=(grid_x, 1, self.batch),
                block=(self.num_threads, 1, 1),
                cluster=(self.cluster_m, 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

    # =========================================================================
    # 3. Blackwell SM100 2-CTA tcgen05 Zero-Atomic GQA Backward dK/dV Kernel
    # =========================================================================

    class CuteFa4BwdDKVKernel:
        """Zero-atomic GQA-grouped 2-CTA ``cta_group=2`` Blackwell SM100 FA4 ``dK/dV`` kernel.

        Each 2-CTA cluster owns ``BN_cluster = 256 (128/CTA)`` KV rows and loops
        over all active ``(q_tile, g_head)`` pairs for its KV head (reading K/V
        ONCE -> 8x KV reuse on Qwen3.5 G=8, zero atomics!).
        - Mode 1 (``DK <= 128 and DV <= 128``, e.g. Nemotron ``D=128``): BOTH
          ``dK`` and ``dV`` stay persistent in TMEM (Stages 2 & 3), split-half
          WG0+WG1 compute ``PT`` & ``dST`` into separate SMEM tiles, and 1-step
          lookahead overlaps ``ST[i+1]/dPT[i+1]`` with ``exp2 + PT/dST[i]``.
        - Mode 1.5 (``DK > 128 and DV <= 128``, e.g. Kimi-K3 MLA ``192/128``):
          384 threads with ALL THREE accumulators persistent in 512 TMEM cols
          (``ST/dPT=0``, ``dV=1``, ``dK0=2``, ``dK1=3``), 10-stage unified
          ``sQdO`` ring, ``Ld32x32b.x32``, pure warp-shuffled ``L/Delta``, and
          1-step lookahead overlapping ``dPT[i]`` with ``exp2(ST[i])`` and
          ``ST[i+1]`` with ``dST[i]``.
        - Mode 2 (``DV > 128``, e.g. Qwen3.5 ``D=256``): 512 threads with
          persistent ``dK0/dK1`` (Stages 2 & 3), compile-time constant Stage 0
          (``ST/dV0``) & Stage 1 (``dPT/dV1``), single shared ``32 KiB``
          ``sP`` buffer (``P`` overwritten in-place by ``dS`` after ``dV1``),
          ``8``-stage (``64 KiB``) unified ``sQdO`` ring for full 2-GEMM TMA
          lookahead, symmetric ``WG0``+``WG1`` (``152`` regs each, ``Ld32x32b.x32``,
          early ``pipe_dpt`` release, split 64+64 ``dV1`` reg accumulators),
          dedicated ``WG2`` (``160`` regs, ``dV0`` reg accumulator), ``WG3``
          (``48`` regs, TMA+MMA) -> zero spills across all 4 WGs, and
          ``h_idx``-outer LPT grid for ~98% L2 hit on ``Q/dO``.
        """

        def __init__(
            self,
            *,
            batch,
            num_heads,
            num_kv_heads,
            seq_len_q,
            seq_len_k,
            head_dim_qk,
            head_dim_v,
            softmax_scale,
            causal,
            causal_offset,
            is_bshd,
            g_splits=1,
        ):
            self.batch = int(batch)
            self.num_heads = int(num_heads)
            self.num_kv_heads = int(num_kv_heads)
            self.gqa = self.num_heads // self.num_kv_heads
            self.seq_len_q = int(seq_len_q)
            self.seq_len_k = int(seq_len_k)
            self.dk = int(head_dim_qk)
            self.dv = int(head_dim_v)
            self.scale_f = float(softmax_scale)
            self.scale_log2e = float(softmax_scale) * _LOG2E
            self.causal = bool(causal)
            self.causal_offset = int(causal_offset)
            self.is_bshd = bool(is_bshd)

            self.cta_group = _tcgen05.CtaGroup.TWO
            self.cluster_m = 2
            self.bn_tile = 256  # M-dim of ST/dPT/dV/dK (128/CTA)
            self.bn_cta = 128
            self.bm_tile = 128  # N-dim of ST/dPT & K-dim of dV/dK
            self.bk = 64

            self.num_k_qk = self.dk // self.bk
            self.num_k_v = self.dv // self.bk
            self.num_dk_halves = 2 if self.dk > 128 else 1
            self.num_dv_halves = 2 if self.dv > 128 else 1
            self.dk_valid_half0 = min(128, self.dk)
            self.dk_valid_half1 = max(0, self.dk - 128)
            self.dv_valid_half0 = min(128, self.dv)
            self.persistent_dv_d128 = (self.dk <= 128) and (self.dv <= 128)
            self.persistent_dv_mla = (self.dk > 128) and (self.dv <= 128)
            self.persistent_dv_tmem = self.dv <= 128
            self.use_mn64 = self.persistent_dv_mla and (self.dk_valid_half1 == 64)
            self.unified_qdo_ring = not self.persistent_dv_d128
            eff_g_splits = 1 if self.persistent_dv_tmem else int(g_splits)
            if eff_g_splits < 1 or (self.gqa % eff_g_splits) != 0:
                raise ValueError(f"g_splits={eff_g_splits} must evenly divide gqa={self.gqa}")
            self.g_splits = eff_g_splits
            self.g_sub = self.gqa // self.g_splits
            self.h_grid = self.num_kv_heads * self.g_splits
            self.use_atomic = self.g_splits > 1

            if self.persistent_dv_tmem:
                # Mode 1 (D<=128) & Mode 1.5 (MLA DK>128, DV<=128): BOTH dK & dV stay persistent in TMEM!
                # 384 threads: WG0 (216 regs, cols 0..63), WG1 (216 regs, cols 64..127), WG2 (72 regs, TMA+MMA)
                # D<=128: ST=0, dPT=1, dK=2, dV=3; K(32)+V(32)+QdOk(40)+QdOmn(40)+PT(32)+dST(32) = 208 KiB
                # MLA(192,128): K(48)+V(32)+sQdO(64,8)+sQmn64(16,4)+PT(32)+dST(32)+sL/sD(1) = 225 KiB
                self.num_threads = 384
                self.tma_warp_id = 8
                self.mma_warp_id = 9
                self.num_dv_wgs = 0
                self.reg_wg0 = 216
                self.reg_wg1 = 216
                self.reg_wg2 = 216
                self.reg_wg_tma = 72
                if self.persistent_dv_d128:
                    self.num_qdo_k_bufs = 5
                    self.num_qdo_mn_bufs = 5
                    self.num_qmn64_bufs = 1
                else:
                    qmn64_kib = 16 if self.use_mn64 else 0
                    avail_qdo_kib = 224 - 16 * (self.num_k_qk + self.num_k_v) - 64 - qmn64_kib
                    self.num_qdo_k_bufs = max(4, avail_qdo_kib // 8)
                    self.num_qdo_mn_bufs = 1
                    self.num_qmn64_bufs = 4 if self.use_mn64 else 1
                self.separate_pt_dst = True
            else:
                # Mode 2 (DV > 128 — Qwen3.5 D=256): 512 threads, single shared 32 KiB sP (P -> dS in-place
                # after dV1) frees 32 KiB -> 8-stage (64 KiB) unified sQdO ring (full 2-GEMM TMA lookahead!).
                # Symmetric WG0+WG1 split dV1 64+64 cols (Ld32x32b.x32, early pipe_dpt release); WG2 drains dV0.
                # Regs: 152 + 152 + 160 + 48 = 512 (65,536 regs/SM -> zero .local spills on all 4 WGs!).
                self.num_dv_wgs = self.num_dv_halves
                self.num_threads = 512
                self.tma_warp_id = 12
                self.mma_warp_id = 13
                self.separate_pt_dst = False
                avail_qdo_kib = 224 - 16 * (self.num_k_qk + self.num_k_v) - 32
                self.num_qdo_k_bufs = max(4, avail_qdo_kib // 8)
                self.num_qdo_mn_bufs = 1
                self.num_qmn64_bufs = 1
                self.reg_wg0 = 152
                self.reg_wg1 = 152
                self.reg_wg2 = 160
                self.reg_wg_tma = 48

            self.num_k_tiles = (self.seq_len_k + self.bn_tile - 1) // self.bn_tile
            self.num_q_tiles_total = (self.seq_len_q + self.bm_tile - 1) // self.bm_tile
            self.kv_slice_tx_bytes = self.bn_tile * self.bk * 2
            self.q_slice_tx_bytes = self.bm_tile * self.bk * 2
            self.q64_slice_tx_bytes = 64 * self.bk * 2
            self.tmem_alloc_cols = 512

            kv_mbar_cnt = (self.num_k_qk + self.num_k_v) * 2
            qdok_mbar_cnt = self.num_qdo_k_bufs * 2
            qdomn_mbar_cnt = self.num_qdo_mn_bufs * 2
            qmn64_mbar_cnt = self.num_qmn64_bufs * 2

            @_cute.struct
            class _Fa4BwdDKVSharedStorage:
                kv_mbar: _cute.struct.MemRange[_cutlass.Int64, kv_mbar_cnt]
                qdok_mbar: _cute.struct.MemRange[_cutlass.Int64, qdok_mbar_cnt]
                qdomn_mbar: _cute.struct.MemRange[_cutlass.Int64, qdomn_mbar_cnt]
                qmn64_mbar: _cute.struct.MemRange[_cutlass.Int64, qmn64_mbar_cnt]
                st_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dpt_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dv_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dv1_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dk_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                ptdst_done_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                sdst_done_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                pt_full_mbar: _cute.struct.MemRange[_cutlass.Int64, 1]
                dst_full_mbar: _cute.struct.MemRange[_cutlass.Int64, 1]
                epi_mbar0: _cute.struct.MemRange[_cutlass.Int64, 1]
                epi_mbar1: _cute.struct.MemRange[_cutlass.Int64, 1]
                tmem_dealloc_mbar: _cutlass.Int64
                tmem_holding_buf: _cutlass.Int32

            self.shared_storage = _Fa4BwdDKVSharedStorage

        @_cute.kernel
        def kernel(
            self,
            tiled_mma_k_zero: _cute.TiledMma,
            tiled_mma_k_acc: _cute.TiledMma,
            tiled_mma_mn_zero: _cute.TiledMma,
            tiled_mma_mn_acc: _cute.TiledMma,
            tiled_mma_mn64_zero: _cute.TiledMma,
            tiled_mma_mn64_acc: _cute.TiledMma,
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
            tma_atom_qmn64: _cute.CopyAtom,
            tma_tensor_qmn64: _cute.Tensor,
            mL: _cute.Tensor,
            mDelta: _cute.Tensor,
            mdK: _cute.Tensor,
            mdV: _cute.Tensor,
            sK_layout: _cute.ComposedLayout,
            sV_layout: _cute.ComposedLayout,
            sQdOk_layout: _cute.ComposedLayout,
            sQdOmn_layout: _cute.ComposedLayout,
            sQmn64_layout: _cute.ComposedLayout,
            sPT_layout: _cute.ComposedLayout,
            sdST_layout: _cute.ComposedLayout,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, bidz = _cute.arch.block_idx()
            warp_idx = _cute.arch.make_warp_uniform(_cute.arch.warp_idx())
            cta_rank = _cute.arch.make_warp_uniform(_cute.arch.block_idx_in_cluster())
            is_leader_cta = cta_rank == _cutlass.Int32(0)

            # All modes: h_idx-outer, k_tile-inner LPT -> ~98.4% L2 hit on Q/dO!
            # (For tiny num_k_tiles < 16 on Mode 1, k_tile-outer spreads work across heads.)
            cluster_x = bidx >> _cutlass.Int32(1)
            bz = bidz
            if _cutlass.const_expr((not self.persistent_dv_d128) or (self.num_k_tiles >= 16)):
                h_idx = cluster_x // _cutlass.Int32(self.num_k_tiles)
                k_tile = cluster_x - h_idx * _cutlass.Int32(self.num_k_tiles)
            else:
                k_tile = cluster_x // _cutlass.Int32(self.h_grid)
                h_idx = cluster_x - k_tile * _cutlass.Int32(self.h_grid)
            if _cutlass.const_expr(self.g_splits == 1):
                kv_head = h_idx
                g_base = kv_head * _cutlass.Int32(self.gqa)
            else:
                kv_head = h_idx // _cutlass.Int32(self.g_splits)
                gs_id = h_idx - kv_head * _cutlass.Int32(self.g_splits)
                g_base = kv_head * _cutlass.Int32(self.gqa) + gs_id * _cutlass.Int32(self.g_sub)

            k_cluster_base = k_tile * _cutlass.Int32(self.bn_tile)
            my_k_base = k_cluster_base + cta_rank * _cutlass.Int32(self.bn_cta)

            if _cutlass.const_expr(self.causal):
                q_lo = k_cluster_base - _cutlass.Int32(self.causal_offset)
                if q_lo < _cutlass.Int32(0):
                    q_lo = _cutlass.Int32(0)
                q_start = q_lo // _cutlass.Int32(self.bm_tile)
                if q_start > _cutlass.Int32(self.num_q_tiles_total):
                    q_start = _cutlass.Int32(self.num_q_tiles_total)
                num_q = _cutlass.Int32(self.num_q_tiles_total) - q_start
            else:
                q_start = _cutlass.Int32(0)
                num_q = _cutlass.Int32(self.num_q_tiles_total)
            total_iters = num_q * _cutlass.Int32(self.g_sub)

            kv_bh = bz * _cutlass.Int32(self.num_kv_heads) + kv_head

            if _cutlass.const_expr(self.is_bshd and self.batch > 1):
                k_tile_tma = bz * _cutlass.Int32(self.seq_len_k // self.bn_tile) + k_tile
                q_tile_base_tma = bz * _cutlass.Int32(self.seq_len_q // self.bm_tile)
                q_sub_base_tma = bz * _cutlass.Int32(self.seq_len_q // self.bk)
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
            sK = _alloc_smem_tensor(smem, _cutlass.BFloat16, sK_layout, byte_alignment=1024)
            sV = _alloc_smem_tensor(smem, _cutlass.BFloat16, sV_layout, byte_alignment=1024)
            sQdOk = _alloc_smem_tensor(smem, _cutlass.BFloat16, sQdOk_layout, byte_alignment=1024)
            if _cutlass.const_expr(self.unified_qdo_ring):
                sQdOmn = _alias_smem_tensor(sQdOk, sQdOmn_layout)
            else:
                sQdOmn = _alloc_smem_tensor(smem, _cutlass.BFloat16, sQdOmn_layout, byte_alignment=1024)
            if _cutlass.const_expr(self.use_mn64):
                sQmn64 = _alloc_smem_tensor(smem, _cutlass.BFloat16, sQmn64_layout, byte_alignment=1024)
            else:
                sQmn64 = sQdOmn
            sPT = _alloc_smem_tensor(smem, _cutlass.BFloat16, sPT_layout, byte_alignment=1024)
            if _cutlass.const_expr(self.separate_pt_dst):
                sdST = _alloc_smem_tensor(smem, _cutlass.BFloat16, sdST_layout, byte_alignment=1024)
            else:
                sdST = sPT
            sL = smem.allocate_tensor(_cutlass.Float32, _cute.make_layout((128,)), byte_alignment=16)
            sD = smem.allocate_tensor(_cutlass.Float32, _cute.make_layout((128,)), byte_alignment=16)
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
                num_stages=self.num_qdo_k_bufs,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                tx_count=self.q_slice_tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_qdomn = _cu_pipe.PipelineTmaUmma.create(
                barrier_storage=storage.qdomn_mbar.data_ptr(),
                num_stages=self.num_qdo_mn_bufs,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                tx_count=self.q_slice_tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
            )
            if _cutlass.const_expr(self.use_mn64):
                pipe_qmn64 = _cu_pipe.PipelineTmaUmma.create(
                    barrier_storage=storage.qmn64_mbar.data_ptr(),
                    num_stages=self.num_qmn64_bufs,
                    producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                    consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                    tx_count=self.q64_slice_tx_bytes,
                    cta_layout_vmnk=cta_layout_vmnk,
                )
            st_cons_thr = 512
            pipe_st = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.st_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, st_cons_thr),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_dpt = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.dpt_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, st_cons_thr),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            dv_cons_thr = 512 if self.persistent_dv_tmem else 256
            pipe_dv = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.dv_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, dv_cons_thr),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_dv1 = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.dv1_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_dk = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.dk_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_ptdst_done = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.ptdst_done_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, st_cons_thr),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_sdst_done = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.sdst_done_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, st_cons_thr),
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
                _mbar_init_cnt(epi0_u32, _cutlass.Uint32(2))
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
            if _cutlass.const_expr(self.use_mn64):
                tiled_mma_mn64_zero.set(_tcgen05.Field.ACCUMULATE, False)
                tiled_mma_mn64_acc.set(_tcgen05.Field.ACCUMULATE, True)

            acc_shape_staged = _cute.append(tiled_mma_k_zero.partition_shape_C((self.bn_tile, self.bm_tile)), 4)
            tCt_acc_staged = _cute.make_tensor(tmem_base, tiled_mma_k_zero.make_fragment_C(acc_shape_staged).layout)

            tma_wg_warp0 = self.tma_warp_id
            if warp_idx >= _cutlass.Int32(tma_wg_warp0):
                if _cutlass.const_expr(_REG_DEC is not None):
                    _REG_DEC(self.reg_wg_tma)

                if warp_idx == _cutlass.Int32(self.tma_warp_id):
                    if total_iters > _cutlass.Int32(0):
                        thr_mma_k = tiled_mma_k_zero.get_slice(cta_rank)
                        thr_mma_mn = tiled_mma_mn_zero.get_slice(cta_rank)
                        sK_grp = _cute.group_modes(sK, 0, 3)
                        sV_grp = _cute.group_modes(sV, 0, 3)
                        sQdOk_grp = _cute.group_modes(sQdOk, 0, 3)
                        sQdOmn_grp = _cute.group_modes(sQdOmn, 0, 3)
                        if _cutlass.const_expr(self.use_mn64):
                            thr_mma_mn64 = tiled_mma_mn64_zero.get_slice(cta_rank)
                            sQmn64_grp = _cute.group_modes(sQmn64, 0, 3)
                            qmn64_prod = _cu_pipe.make_pipeline_state(
                                _cu_pipe.PipelineUserType.Producer, self.num_qmn64_bufs
                            )

                        # Load stationary K and V ONCE across all G query heads & Q-blocks!
                        kv_prod = _cu_pipe.make_pipeline_state(
                            _cu_pipe.PipelineUserType.Producer, self.num_k_qk + self.num_k_v
                        )
                        gK_h = tma_tensor_k[None, None, kv_slice_id]
                        gK_mk = _cute.local_tile(gK_h, (self.bn_tile, self.bk), (k_tile_tma, None))
                        tCgK = thr_mma_k.partition_A(gK_mk)
                        tAsK, tAgK = _cpasync.tma_partition(
                            tma_atom_k, 0, _cute.make_layout(1), sK_grp, _cute.group_modes(tCgK, 0, 3)
                        )
                        for tma_kk_s in _cutlass.range_constexpr(self.num_k_qk):
                            pipe_kv.producer_acquire(kv_prod)
                            tma_bar_k = pipe_kv.producer_get_barrier(kv_prod)
                            _cute.copy(tma_atom_k, tAgK[None, tma_kk_s], tAsK[None, tma_kk_s], tma_bar_ptr=tma_bar_k)
                            kv_prod.advance()

                        gV_h = tma_tensor_v[None, None, kv_slice_id]
                        gV_mk = _cute.local_tile(gV_h, (self.bn_tile, self.bk), (k_tile_tma, None))
                        tCgV = thr_mma_k.partition_A(gV_mk)
                        tAsV, tAgV = _cpasync.tma_partition(
                            tma_atom_v, 0, _cute.make_layout(1), sV_grp, _cute.group_modes(tCgV, 0, 3)
                        )
                        for tma_kv_s in _cutlass.range_constexpr(self.num_k_v):
                            pipe_kv.producer_acquire(kv_prod)
                            tma_bar_v = pipe_kv.producer_get_barrier(kv_prod)
                            _cute.copy(tma_atom_v, tAgV[None, tma_kv_s], tAsV[None, tma_kv_s], tma_bar_ptr=tma_bar_v)
                            kv_prod.advance()

                        qdok_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_qdo_k_bufs)

                        if _cutlass.const_expr(self.persistent_dv_d128):
                            qdomn_prod = _cu_pipe.make_pipeline_state(
                                _cu_pipe.PipelineUserType.Producer, self.num_qdo_mn_bufs
                            )
                            # D <= 128 1-step lookahead: prologue loads Q_k[0] and dO_k[0]
                            qt0 = _cutlass.Int32(self.num_q_tiles_total - 1)
                            qt0_tma = q_tile_base_tma + qt0
                            if _cutlass.const_expr(self.is_bshd):
                                q_sl0 = g_base
                            else:
                                q_sl0 = bz * _cutlass.Int32(self.num_heads) + g_base
                            gQk_0 = _cute.local_tile(
                                tma_tensor_qk[None, None, q_sl0], (self.bm_tile, self.bk), (qt0_tma, None)
                            )
                            tCgQk0 = thr_mma_k.partition_B(gQk_0)
                            tBsQk0, tBgQk0 = _cpasync.tma_partition(
                                tma_atom_qk, 0, _cute.make_layout(1), sQdOk_grp, _cute.group_modes(tCgQk0, 0, 3)
                            )
                            for tma_kk0 in _cutlass.range_constexpr(self.num_k_qk):
                                pipe_qdok.producer_acquire(qdok_prod)
                                tma_bar_qk0 = pipe_qdok.producer_get_barrier(qdok_prod)
                                _cute.copy(
                                    tma_atom_qk,
                                    tBgQk0[None, tma_kk0],
                                    tBsQk0[None, qdok_prod.index],
                                    tma_bar_ptr=tma_bar_qk0,
                                )
                                qdok_prod.advance()

                            gdOk_0 = _cute.local_tile(
                                tma_tensor_dok[None, None, q_sl0], (self.bm_tile, self.bk), (qt0_tma, None)
                            )
                            tCgdOk0 = thr_mma_k.partition_B(gdOk_0)
                            tBsdOk0, tBgdOk0 = _cpasync.tma_partition(
                                tma_atom_dok, 0, _cute.make_layout(1), sQdOk_grp, _cute.group_modes(tCgdOk0, 0, 3)
                            )
                            for tma_kv0 in _cutlass.range_constexpr(self.num_k_v):
                                pipe_qdok.producer_acquire(qdok_prod)
                                tma_bar_dok0 = pipe_qdok.producer_get_barrier(qdok_prod)
                                _cute.copy(
                                    tma_atom_dok,
                                    tBgdOk0[None, tma_kv0],
                                    tBsdOk0[None, qdok_prod.index],
                                    tma_bar_ptr=tma_bar_dok0,
                                )
                                qdok_prod.advance()

                            for tma_idx_p in _cutlass.range(0, total_iters):
                                if tma_idx_p + _cutlass.Int32(1) < total_iters:
                                    idx1 = tma_idx_p + _cutlass.Int32(1)
                                    if _cutlass.const_expr(self.g_sub == 1):
                                        q_step1 = idx1
                                        by1 = g_base
                                    else:
                                        q_step1 = idx1 // _cutlass.Int32(self.g_sub)
                                        by1 = g_base + (idx1 - q_step1 * _cutlass.Int32(self.g_sub))
                                    qt1 = _cutlass.Int32(self.num_q_tiles_total - 1) - q_step1
                                    qt1_tma = q_tile_base_tma + qt1
                                    if _cutlass.const_expr(self.is_bshd):
                                        q_sl1 = by1
                                    else:
                                        q_sl1 = bz * _cutlass.Int32(self.num_heads) + by1

                                    gQk_1 = _cute.local_tile(
                                        tma_tensor_qk[None, None, q_sl1], (self.bm_tile, self.bk), (qt1_tma, None)
                                    )
                                    tCgQk1 = thr_mma_k.partition_B(gQk_1)
                                    tBsQk1, tBgQk1 = _cpasync.tma_partition(
                                        tma_atom_qk, 0, _cute.make_layout(1), sQdOk_grp, _cute.group_modes(tCgQk1, 0, 3)
                                    )
                                    for tma_kk1 in _cutlass.range_constexpr(self.num_k_qk):
                                        pipe_qdok.producer_acquire(qdok_prod)
                                        tma_bar_qk1 = pipe_qdok.producer_get_barrier(qdok_prod)
                                        _cute.copy(
                                            tma_atom_qk,
                                            tBgQk1[None, tma_kk1],
                                            tBsQk1[None, qdok_prod.index],
                                            tma_bar_ptr=tma_bar_qk1,
                                        )
                                        qdok_prod.advance()

                                    gdOk_1 = _cute.local_tile(
                                        tma_tensor_dok[None, None, q_sl1], (self.bm_tile, self.bk), (qt1_tma, None)
                                    )
                                    tCgdOk1 = thr_mma_k.partition_B(gdOk_1)
                                    tBsdOk1, tBgdOk1 = _cpasync.tma_partition(
                                        tma_atom_dok,
                                        0,
                                        _cute.make_layout(1),
                                        sQdOk_grp,
                                        _cute.group_modes(tCgdOk1, 0, 3),
                                    )
                                    for tma_kv1 in _cutlass.range_constexpr(self.num_k_v):
                                        pipe_qdok.producer_acquire(qdok_prod)
                                        tma_bar_dok1 = pipe_qdok.producer_get_barrier(qdok_prod)
                                        _cute.copy(
                                            tma_atom_dok,
                                            tBgdOk1[None, tma_kv1],
                                            tBsdOk1[None, qdok_prod.index],
                                            tma_bar_ptr=tma_bar_dok1,
                                        )
                                        qdok_prod.advance()

                                if _cutlass.const_expr(self.g_sub == 1):
                                    q_step = tma_idx_p
                                    by = g_base
                                else:
                                    q_step = tma_idx_p // _cutlass.Int32(self.g_sub)
                                    by = g_base + (tma_idx_p - q_step * _cutlass.Int32(self.g_sub))
                                qt = _cutlass.Int32(self.num_q_tiles_total - 1) - q_step
                                q_sub0 = q_sub_base_tma + (qt << _cutlass.Int32(1))
                                if _cutlass.const_expr(self.is_bshd):
                                    q_sl = by
                                else:
                                    q_sl = bz * _cutlass.Int32(self.num_heads) + by

                                gdOmn_h = tma_tensor_domn[None, None, q_sl]
                                gdOmn_0 = _cute.local_tile(gdOmn_h, (self.bm_tile, self.bk), (0, None))
                                tCgdOmn = thr_mma_mn.partition_B(gdOmn_0)
                                tBsdOmn, tBgdOmn = _cpasync.tma_partition(
                                    tma_atom_domn, 0, _cute.make_layout(1), sQdOmn_grp, _cute.group_modes(tCgdOmn, 0, 3)
                                )
                                for tma_qs0 in _cutlass.range_constexpr(2):
                                    pipe_qdomn.producer_acquire(qdomn_prod)
                                    tma_bar_domn = pipe_qdomn.producer_get_barrier(qdomn_prod)
                                    _cute.copy(
                                        tma_atom_domn,
                                        tBgdOmn[None, q_sub0 + _cutlass.Int32(tma_qs0)],
                                        tBsdOmn[None, qdomn_prod.index],
                                        tma_bar_ptr=tma_bar_domn,
                                    )
                                    qdomn_prod.advance()

                                gQmn_h = tma_tensor_qmn[None, None, q_sl]
                                gQmn_0 = _cute.local_tile(gQmn_h, (self.bm_tile, self.bk), (0, None))
                                tCgQmn = thr_mma_mn.partition_B(gQmn_0)
                                tBsQmn, tBgQmn = _cpasync.tma_partition(
                                    tma_atom_qmn, 0, _cute.make_layout(1), sQdOmn_grp, _cute.group_modes(tCgQmn, 0, 3)
                                )
                                for tma_qs1 in _cutlass.range_constexpr(2):
                                    pipe_qdomn.producer_acquire(qdomn_prod)
                                    tma_bar_qmn = pipe_qdomn.producer_get_barrier(qdomn_prod)
                                    _cute.copy(
                                        tma_atom_qmn,
                                        tBgQmn[None, q_sub0 + _cutlass.Int32(tma_qs1)],
                                        tBsQmn[None, qdomn_prod.index],
                                        tma_bar_ptr=tma_bar_qmn,
                                    )
                                    qdomn_prod.advance()
                        elif _cutlass.const_expr(self.persistent_dv_mla):
                            # Mode 1.5 (MLA DK>128, DV<=128) Reordered Zero-Bubble TMA FIFO on 8-stage sQdO ring:
                            # Prologue: Q_k[0], dO_k[0], [if total > 1: Q_k[1]]
                            # Loop idx: dO_mn[idx], [dO_k[idx+1]], Q_mn[idx], [Q_k[idx+2]]
                            qt_m0 = _cutlass.Int32(self.num_q_tiles_total - 1)
                            qt_m0_tma = q_tile_base_tma + qt_m0
                            if _cutlass.const_expr(self.is_bshd):
                                q_sl_m0 = g_base
                            else:
                                q_sl_m0 = bz * _cutlass.Int32(self.num_heads) + g_base
                            gQk_m0 = _cute.local_tile(
                                tma_tensor_qk[None, None, q_sl_m0], (self.bm_tile, self.bk), (qt_m0_tma, None)
                            )
                            tCgQk_m0 = thr_mma_k.partition_B(gQk_m0)
                            tBsQk_m0, tBgQk_m0 = _cpasync.tma_partition(
                                tma_atom_qk, 0, _cute.make_layout(1), sQdOk_grp, _cute.group_modes(tCgQk_m0, 0, 3)
                            )
                            for tma_kk_m0 in _cutlass.range_constexpr(self.num_k_qk):
                                pipe_qdok.producer_acquire(qdok_prod)
                                tma_bar_qk_m0 = pipe_qdok.producer_get_barrier(qdok_prod)
                                _cute.copy(
                                    tma_atom_qk,
                                    tBgQk_m0[None, tma_kk_m0],
                                    tBsQk_m0[None, qdok_prod.index],
                                    tma_bar_ptr=tma_bar_qk_m0,
                                )
                                qdok_prod.advance()

                            gdOk_m0 = _cute.local_tile(
                                tma_tensor_dok[None, None, q_sl_m0], (self.bm_tile, self.bk), (qt_m0_tma, None)
                            )
                            tCgdOk_m0 = thr_mma_k.partition_B(gdOk_m0)
                            tBsdOk_m0, tBgdOk_m0 = _cpasync.tma_partition(
                                tma_atom_dok, 0, _cute.make_layout(1), sQdOk_grp, _cute.group_modes(tCgdOk_m0, 0, 3)
                            )
                            for tma_kv_m0 in _cutlass.range_constexpr(self.num_k_v):
                                pipe_qdok.producer_acquire(qdok_prod)
                                tma_bar_dok_m0 = pipe_qdok.producer_get_barrier(qdok_prod)
                                _cute.copy(
                                    tma_atom_dok,
                                    tBgdOk_m0[None, tma_kv_m0],
                                    tBsdOk_m0[None, qdok_prod.index],
                                    tma_bar_ptr=tma_bar_dok_m0,
                                )
                                qdok_prod.advance()

                            if total_iters > _cutlass.Int32(1):
                                if _cutlass.const_expr(self.g_sub == 1):
                                    q_step_mp1 = _cutlass.Int32(1)
                                    by_mp1 = g_base
                                else:
                                    q_step_mp1 = _cutlass.Int32(1) // _cutlass.Int32(self.g_sub)
                                    by_mp1 = g_base + (_cutlass.Int32(1) - q_step_mp1 * _cutlass.Int32(self.g_sub))
                                qt_mp1 = _cutlass.Int32(self.num_q_tiles_total - 1) - q_step_mp1
                                qt_mp1_tma = q_tile_base_tma + qt_mp1
                                if _cutlass.const_expr(self.is_bshd):
                                    q_sl_mp1 = by_mp1
                                else:
                                    q_sl_mp1 = bz * _cutlass.Int32(self.num_heads) + by_mp1
                                gQk_mp1 = _cute.local_tile(
                                    tma_tensor_qk[None, None, q_sl_mp1], (self.bm_tile, self.bk), (qt_mp1_tma, None)
                                )
                                tCgQk_mp1 = thr_mma_k.partition_B(gQk_mp1)
                                tBsQk_mp1, tBgQk_mp1 = _cpasync.tma_partition(
                                    tma_atom_qk, 0, _cute.make_layout(1), sQdOk_grp, _cute.group_modes(tCgQk_mp1, 0, 3)
                                )
                                for tma_kk_mp1 in _cutlass.range_constexpr(self.num_k_qk):
                                    pipe_qdok.producer_acquire(qdok_prod)
                                    tma_bar_qk_mp1 = pipe_qdok.producer_get_barrier(qdok_prod)
                                    _cute.copy(
                                        tma_atom_qk,
                                        tBgQk_mp1[None, tma_kk_mp1],
                                        tBsQk_mp1[None, qdok_prod.index],
                                        tma_bar_ptr=tma_bar_qk_mp1,
                                    )
                                    qdok_prod.advance()

                            for tma_idx_m in _cutlass.range(0, total_iters):
                                if _cutlass.const_expr(self.g_sub == 1):
                                    q_step_m = tma_idx_m
                                    by_m = g_base
                                else:
                                    q_step_m = tma_idx_m // _cutlass.Int32(self.g_sub)
                                    by_m = g_base + (tma_idx_m - q_step_m * _cutlass.Int32(self.g_sub))
                                qt_m = _cutlass.Int32(self.num_q_tiles_total - 1) - q_step_m
                                q_sub0_m = q_sub_base_tma + (qt_m << _cutlass.Int32(1))
                                if _cutlass.const_expr(self.is_bshd):
                                    q_sl_m = by_m
                                else:
                                    q_sl_m = bz * _cutlass.Int32(self.num_heads) + by_m

                                # 1. dO_mn[idx] for persistent dV (Stage 1)
                                gdOmn_m = _cute.local_tile(
                                    tma_tensor_domn[None, None, q_sl_m], (self.bm_tile, self.bk), (0, None)
                                )
                                tCgdOmn_m = thr_mma_mn.partition_B(gdOmn_m)
                                tBsdOmn_m, tBgdOmn_m = _cpasync.tma_partition(
                                    tma_atom_domn,
                                    0,
                                    _cute.make_layout(1),
                                    sQdOmn_grp,
                                    _cute.group_modes(tCgdOmn_m, 0, 3),
                                )
                                for tma_qs_m0 in _cutlass.range_constexpr(2):
                                    pipe_qdok.producer_acquire(qdok_prod)
                                    tma_bar_domn_m = pipe_qdok.producer_get_barrier(qdok_prod)
                                    _cute.copy(
                                        tma_atom_domn,
                                        tBgdOmn_m[None, q_sub0_m + _cutlass.Int32(tma_qs_m0)],
                                        tBsdOmn_m[None, qdok_prod.index],
                                        tma_bar_ptr=tma_bar_domn_m,
                                    )
                                    qdok_prod.advance()

                                # 2. EARLY Lookahead dO_k[idx + 1] for dPT[idx + 1] (768c earlier!)
                                if tma_idx_m + _cutlass.Int32(1) < total_iters:
                                    idx1_m = tma_idx_m + _cutlass.Int32(1)
                                    if _cutlass.const_expr(self.g_sub == 1):
                                        q_step1_m = idx1_m
                                        by1_m = g_base
                                    else:
                                        q_step1_m = idx1_m // _cutlass.Int32(self.g_sub)
                                        by1_m = g_base + (idx1_m - q_step1_m * _cutlass.Int32(self.g_sub))
                                    qt1_m = _cutlass.Int32(self.num_q_tiles_total - 1) - q_step1_m
                                    qt1_m_tma = q_tile_base_tma + qt1_m
                                    if _cutlass.const_expr(self.is_bshd):
                                        q_sl1_m = by1_m
                                    else:
                                        q_sl1_m = bz * _cutlass.Int32(self.num_heads) + by1_m
                                    gdOk_m1 = _cute.local_tile(
                                        tma_tensor_dok[None, None, q_sl1_m], (self.bm_tile, self.bk), (qt1_m_tma, None)
                                    )
                                    tCgdOk_m1 = thr_mma_k.partition_B(gdOk_m1)
                                    tBsdOk_m1, tBgdOk_m1 = _cpasync.tma_partition(
                                        tma_atom_dok,
                                        0,
                                        _cute.make_layout(1),
                                        sQdOk_grp,
                                        _cute.group_modes(tCgdOk_m1, 0, 3),
                                    )
                                    for tma_kv_m1 in _cutlass.range_constexpr(self.num_k_v):
                                        pipe_qdok.producer_acquire(qdok_prod)
                                        tma_bar_dok_m1 = pipe_qdok.producer_get_barrier(qdok_prod)
                                        _cute.copy(
                                            tma_atom_dok,
                                            tBgdOk_m1[None, tma_kv_m1],
                                            tBsdOk_m1[None, qdok_prod.index],
                                            tma_bar_ptr=tma_bar_dok_m1,
                                        )
                                        qdok_prod.advance()

                                # 3. Q_mn[idx] for persistent dK0 (Stage 2) + dK1 (Stage 3, native 64-col for DK=192!)
                                gQmn_h_m = tma_tensor_qmn[None, None, q_sl_m]
                                for tma_dh_m in _cutlass.range_constexpr(self.num_dk_halves):
                                    if _cutlass.const_expr((tma_dh_m == 1) and self.use_mn64):
                                        gQmn_64_m = _cute.local_tile(
                                            tma_tensor_qmn64[None, None, q_sl_m], (64, self.bk), (2, None)
                                        )
                                        tCgQmn64_m = thr_mma_mn64.partition_B(gQmn_64_m)
                                        tBsQmn64_m, tBgQmn64_m = _cpasync.tma_partition(
                                            tma_atom_qmn64,
                                            0,
                                            _cute.make_layout(1),
                                            sQmn64_grp,
                                            _cute.group_modes(tCgQmn64_m, 0, 3),
                                        )
                                        for tma_qs_m64 in _cutlass.range_constexpr(2):
                                            pipe_qmn64.producer_acquire(qmn64_prod)
                                            tma_bar_qmn64 = pipe_qmn64.producer_get_barrier(qmn64_prod)
                                            _cute.copy(
                                                tma_atom_qmn64,
                                                tBgQmn64_m[None, q_sub0_m + _cutlass.Int32(tma_qs_m64)],
                                                tBsQmn64_m[None, qmn64_prod.index],
                                                tma_bar_ptr=tma_bar_qmn64,
                                            )
                                            qmn64_prod.advance()
                                    else:
                                        gQmn_dh_m = _cute.local_tile(gQmn_h_m, (self.bm_tile, self.bk), (tma_dh_m, None))
                                        tCgQmn_m = thr_mma_mn.partition_B(gQmn_dh_m)
                                        tBsQmn_m, tBgQmn_m = _cpasync.tma_partition(
                                            tma_atom_qmn,
                                            0,
                                            _cute.make_layout(1),
                                            sQdOmn_grp,
                                            _cute.group_modes(tCgQmn_m, 0, 3),
                                        )
                                        for tma_qs_m1 in _cutlass.range_constexpr(2):
                                            pipe_qdok.producer_acquire(qdok_prod)
                                            tma_bar_qmn_m = pipe_qdok.producer_get_barrier(qdok_prod)
                                            _cute.copy(
                                                tma_atom_qmn,
                                                tBgQmn_m[None, q_sub0_m + _cutlass.Int32(tma_qs_m1)],
                                                tBsQmn_m[None, qdok_prod.index],
                                                tma_bar_ptr=tma_bar_qmn_m,
                                            )
                                            qdok_prod.advance()

                                # 4. Lookahead Q_k[idx + 2] for ST[idx + 2]
                                if tma_idx_m + _cutlass.Int32(2) < total_iters:
                                    idx2_m = tma_idx_m + _cutlass.Int32(2)
                                    if _cutlass.const_expr(self.g_sub == 1):
                                        q_step2_m = idx2_m
                                        by2_m = g_base
                                    else:
                                        q_step2_m = idx2_m // _cutlass.Int32(self.g_sub)
                                        by2_m = g_base + (idx2_m - q_step2_m * _cutlass.Int32(self.g_sub))
                                    qt2_m = _cutlass.Int32(self.num_q_tiles_total - 1) - q_step2_m
                                    qt2_m_tma = q_tile_base_tma + qt2_m
                                    if _cutlass.const_expr(self.is_bshd):
                                        q_sl2_m = by2_m
                                    else:
                                        q_sl2_m = bz * _cutlass.Int32(self.num_heads) + by2_m
                                    gQk_m2 = _cute.local_tile(
                                        tma_tensor_qk[None, None, q_sl2_m], (self.bm_tile, self.bk), (qt2_m_tma, None)
                                    )
                                    tCgQk_m2 = thr_mma_k.partition_B(gQk_m2)
                                    tBsQk_m2, tBgQk_m2 = _cpasync.tma_partition(
                                        tma_atom_qk,
                                        0,
                                        _cute.make_layout(1),
                                        sQdOk_grp,
                                        _cute.group_modes(tCgQk_m2, 0, 3),
                                    )
                                    for tma_kk_m2 in _cutlass.range_constexpr(self.num_k_qk):
                                        pipe_qdok.producer_acquire(qdok_prod)
                                        tma_bar_qk_m2 = pipe_qdok.producer_get_barrier(qdok_prod)
                                        _cute.copy(
                                            tma_atom_qk,
                                            tBgQk_m2[None, tma_kk_m2],
                                            tBsQk_m2[None, qdok_prod.index],
                                            tma_bar_ptr=tma_bar_qk_m2,
                                        )
                                        qdok_prod.advance()
                        else:
                            # Mode 2 (MLA 192/128 & D=256) zero-bubble 1-step lookahead through unified sQdO ring:
                            # Prologue: Q_k[0], dO_k[0]
                            # Loop idx: dO_mn[idx], [if idx+1: Q_k[idx+1]], Q_mn[idx], [if idx+1: dO_k[idx+1]]
                            qt_d0 = _cutlass.Int32(self.num_q_tiles_total - 1)
                            qt_d0_tma = q_tile_base_tma + qt_d0
                            if _cutlass.const_expr(self.is_bshd):
                                q_sl_d0 = g_base
                            else:
                                q_sl_d0 = bz * _cutlass.Int32(self.num_heads) + g_base
                            gQk_d0 = _cute.local_tile(
                                tma_tensor_qk[None, None, q_sl_d0], (self.bm_tile, self.bk), (qt_d0_tma, None)
                            )
                            tCgQk_d0 = thr_mma_k.partition_B(gQk_d0)
                            tBsQk_d0, tBgQk_d0 = _cpasync.tma_partition(
                                tma_atom_qk, 0, _cute.make_layout(1), sQdOk_grp, _cute.group_modes(tCgQk_d0, 0, 3)
                            )
                            for tma_kk_d0 in _cutlass.range_constexpr(self.num_k_qk):
                                pipe_qdok.producer_acquire(qdok_prod)
                                tma_bar_qk_d0 = pipe_qdok.producer_get_barrier(qdok_prod)
                                _cute.copy(
                                    tma_atom_qk,
                                    tBgQk_d0[None, tma_kk_d0],
                                    tBsQk_d0[None, qdok_prod.index],
                                    tma_bar_ptr=tma_bar_qk_d0,
                                )
                                qdok_prod.advance()

                            gdOk_d0 = _cute.local_tile(
                                tma_tensor_dok[None, None, q_sl_d0], (self.bm_tile, self.bk), (qt_d0_tma, None)
                            )
                            tCgdOk_d0 = thr_mma_k.partition_B(gdOk_d0)
                            tBsdOk_d0, tBgdOk_d0 = _cpasync.tma_partition(
                                tma_atom_dok, 0, _cute.make_layout(1), sQdOk_grp, _cute.group_modes(tCgdOk_d0, 0, 3)
                            )
                            for tma_kv_d0 in _cutlass.range_constexpr(self.num_k_v):
                                pipe_qdok.producer_acquire(qdok_prod)
                                tma_bar_dok_d0 = pipe_qdok.producer_get_barrier(qdok_prod)
                                _cute.copy(
                                    tma_atom_dok,
                                    tBgdOk_d0[None, tma_kv_d0],
                                    tBsdOk_d0[None, qdok_prod.index],
                                    tma_bar_ptr=tma_bar_dok_d0,
                                )
                                qdok_prod.advance()

                            for tma_idx_d in _cutlass.range(0, total_iters):
                                if _cutlass.const_expr(self.g_sub == 1):
                                    q_step_d = tma_idx_d
                                    by_d = g_base
                                else:
                                    q_step_d = tma_idx_d // _cutlass.Int32(self.g_sub)
                                    by_d = g_base + (tma_idx_d - q_step_d * _cutlass.Int32(self.g_sub))
                                qt_d = _cutlass.Int32(self.num_q_tiles_total - 1) - q_step_d
                                q_sub0_d = q_sub_base_tma + (qt_d << _cutlass.Int32(1))
                                if _cutlass.const_expr(self.is_bshd):
                                    q_sl_d = by_d
                                else:
                                    q_sl_d = bz * _cutlass.Int32(self.num_heads) + by_d

                                # 1. dO_mn[idx] for dV0 (+ dV1 on D=256)
                                gdOmn_h_d = tma_tensor_domn[None, None, q_sl_d]
                                for tma_vh_d in _cutlass.range_constexpr(self.num_dv_halves):
                                    gdOmn_vh_d = _cute.local_tile(gdOmn_h_d, (self.bm_tile, self.bk), (tma_vh_d, None))
                                    tCgdOmn_d = thr_mma_mn.partition_B(gdOmn_vh_d)
                                    tBsdOmn_d, tBgdOmn_d = _cpasync.tma_partition(
                                        tma_atom_domn,
                                        0,
                                        _cute.make_layout(1),
                                        sQdOmn_grp,
                                        _cute.group_modes(tCgdOmn_d, 0, 3),
                                    )
                                    for tma_qs_d0 in _cutlass.range_constexpr(2):
                                        pipe_qdok.producer_acquire(qdok_prod)
                                        tma_bar_domn_d = pipe_qdok.producer_get_barrier(qdok_prod)
                                        _cute.copy(
                                            tma_atom_domn,
                                            tBgdOmn_d[None, q_sub0_d + _cutlass.Int32(tma_qs_d0)],
                                            tBsdOmn_d[None, qdok_prod.index],
                                            tma_bar_ptr=tma_bar_domn_d,
                                        )
                                        qdok_prod.advance()

                                # 2. Lookahead Q_k[idx + 1] for ST[idx + 1]
                                if tma_idx_d + _cutlass.Int32(1) < total_iters:
                                    idx1_da = tma_idx_d + _cutlass.Int32(1)
                                    if _cutlass.const_expr(self.g_sub == 1):
                                        q_step1_da = idx1_da
                                        by1_da = g_base
                                    else:
                                        q_step1_da = idx1_da // _cutlass.Int32(self.g_sub)
                                        by1_da = g_base + (idx1_da - q_step1_da * _cutlass.Int32(self.g_sub))
                                    qt1_da = _cutlass.Int32(self.num_q_tiles_total - 1) - q_step1_da
                                    qt1_da_tma = q_tile_base_tma + qt1_da
                                    if _cutlass.const_expr(self.is_bshd):
                                        q_sl1_da = by1_da
                                    else:
                                        q_sl1_da = bz * _cutlass.Int32(self.num_heads) + by1_da

                                    gQk_d1 = _cute.local_tile(
                                        tma_tensor_qk[None, None, q_sl1_da], (self.bm_tile, self.bk), (qt1_da_tma, None)
                                    )
                                    tCgQk_d1 = thr_mma_k.partition_B(gQk_d1)
                                    tBsQk_d1, tBgQk_d1 = _cpasync.tma_partition(
                                        tma_atom_qk,
                                        0,
                                        _cute.make_layout(1),
                                        sQdOk_grp,
                                        _cute.group_modes(tCgQk_d1, 0, 3),
                                    )
                                    for tma_kk_d1 in _cutlass.range_constexpr(self.num_k_qk):
                                        pipe_qdok.producer_acquire(qdok_prod)
                                        tma_bar_qk_d1 = pipe_qdok.producer_get_barrier(qdok_prod)
                                        _cute.copy(
                                            tma_atom_qk,
                                            tBgQk_d1[None, tma_kk_d1],
                                            tBsQk_d1[None, qdok_prod.index],
                                            tma_bar_ptr=tma_bar_qk_d1,
                                        )
                                        qdok_prod.advance()

                                # 3. Q_mn[idx] for dK0 + dK1
                                gQmn_h_d = tma_tensor_qmn[None, None, q_sl_d]
                                for tma_dh_d in _cutlass.range_constexpr(self.num_dk_halves):
                                    gQmn_dh_d = _cute.local_tile(gQmn_h_d, (self.bm_tile, self.bk), (tma_dh_d, None))
                                    tCgQmn_d = thr_mma_mn.partition_B(gQmn_dh_d)
                                    tBsQmn_d, tBgQmn_d = _cpasync.tma_partition(
                                        tma_atom_qmn,
                                        0,
                                        _cute.make_layout(1),
                                        sQdOmn_grp,
                                        _cute.group_modes(tCgQmn_d, 0, 3),
                                    )
                                    for tma_qs_d1 in _cutlass.range_constexpr(2):
                                        pipe_qdok.producer_acquire(qdok_prod)
                                        tma_bar_qmn_d = pipe_qdok.producer_get_barrier(qdok_prod)
                                        _cute.copy(
                                            tma_atom_qmn,
                                            tBgQmn_d[None, q_sub0_d + _cutlass.Int32(tma_qs_d1)],
                                            tBsQmn_d[None, qdok_prod.index],
                                            tma_bar_ptr=tma_bar_qmn_d,
                                        )
                                        qdok_prod.advance()

                                # 4. Lookahead dO_k[idx + 1] for dPT[idx + 1]
                                if tma_idx_d + _cutlass.Int32(1) < total_iters:
                                    idx1_db = tma_idx_d + _cutlass.Int32(1)
                                    if _cutlass.const_expr(self.g_sub == 1):
                                        q_step1_db = idx1_db
                                        by1_db = g_base
                                    else:
                                        q_step1_db = idx1_db // _cutlass.Int32(self.g_sub)
                                        by1_db = g_base + (idx1_db - q_step1_db * _cutlass.Int32(self.g_sub))
                                    qt1_db = _cutlass.Int32(self.num_q_tiles_total - 1) - q_step1_db
                                    qt1_db_tma = q_tile_base_tma + qt1_db
                                    if _cutlass.const_expr(self.is_bshd):
                                        q_sl1_db = by1_db
                                    else:
                                        q_sl1_db = bz * _cutlass.Int32(self.num_heads) + by1_db

                                    gdOk_d1 = _cute.local_tile(
                                        tma_tensor_dok[None, None, q_sl1_db],
                                        (self.bm_tile, self.bk),
                                        (qt1_db_tma, None),
                                    )
                                    tCgdOk_d1 = thr_mma_k.partition_B(gdOk_d1)
                                    tBsdOk_d1, tBgdOk_d1 = _cpasync.tma_partition(
                                        tma_atom_dok,
                                        0,
                                        _cute.make_layout(1),
                                        sQdOk_grp,
                                        _cute.group_modes(tCgdOk_d1, 0, 3),
                                    )
                                    for tma_kv_d1 in _cutlass.range_constexpr(self.num_k_v):
                                        pipe_qdok.producer_acquire(qdok_prod)
                                        tma_bar_dok_d1 = pipe_qdok.producer_get_barrier(qdok_prod)
                                        _cute.copy(
                                            tma_atom_dok,
                                            tBgdOk_d1[None, tma_kv_d1],
                                            tBsdOk_d1[None, qdok_prod.index],
                                            tma_bar_ptr=tma_bar_dok_d1,
                                        )
                                        qdok_prod.advance()

                elif warp_idx == _cutlass.Int32(self.mma_warp_id):
                    if is_leader_cta & (total_iters > _cutlass.Int32(0)):
                        kv_cons = _cu_pipe.make_pipeline_state(
                            _cu_pipe.PipelineUserType.Consumer, self.num_k_qk + self.num_k_v
                        )
                        qdok_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_qdo_k_bufs)
                        st_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        dpt_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        dv_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        dk_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        ptdst_done_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)

                        tCrK = tiled_mma_k_zero.make_fragment_A(sK)
                        tCrV = tiled_mma_k_zero.make_fragment_A(sV)
                        tCrQdOk = tiled_mma_k_zero.make_fragment_B(sQdOk)
                        tCrPT = tiled_mma_mn_zero.make_fragment_A(sPT)
                        tCrdST = tiled_mma_mn_zero.make_fragment_A(sdST)
                        tCrQdOmn = tiled_mma_mn_zero.make_fragment_B(sQdOmn)
                        num_k_blocks = _cute.size(tCrK, mode=[2])

                        tCt_st = tCt_acc_staged[None, None, None, 0]
                        tCt_dpt = tCt_acc_staged[None, None, None, 1]

                        for _s in _cutlass.range_constexpr(self.num_k_qk + self.num_k_v):
                            pipe_kv.consumer_wait(kv_cons)
                            kv_cons.advance()

                        pipe_dk.producer_acquire(dk_prod)
                        if _cutlass.const_expr(self.persistent_dv_d128):
                            qdomn_cons = _cu_pipe.make_pipeline_state(
                                _cu_pipe.PipelineUserType.Consumer, self.num_qdo_mn_bufs
                            )
                            pipe_dv.producer_acquire(dv_prod)

                            # Prologue: issue ST[0] and dPT[0]
                            pipe_st.producer_acquire(st_prod)
                            for kk in _cutlass.range_constexpr(self.num_k_qk):
                                pipe_qdok.consumer_wait(qdok_cons)
                                tCrK_0 = tCrK[None, None, None, kk]
                                tCrQk_0 = tCrQdOk[None, None, None, qdok_cons.index]
                                if _cutlass.const_expr(kk == 0):
                                    _cute.gemm(
                                        tiled_mma_k_zero, tCt_st, tCrK_0[None, None, 0], tCrQk_0[None, None, 0], tCt_st
                                    )
                                    for ki in _cutlass.range_constexpr(1, num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_k_acc,
                                            tCt_st,
                                            tCrK_0[None, None, ki],
                                            tCrQk_0[None, None, ki],
                                            tCt_st,
                                        )
                                else:
                                    for ki in _cutlass.range_constexpr(num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_k_acc,
                                            tCt_st,
                                            tCrK_0[None, None, ki],
                                            tCrQk_0[None, None, ki],
                                            tCt_st,
                                        )
                                pipe_qdok.consumer_release(qdok_cons)
                                qdok_cons.advance()
                            pipe_st.producer_commit(st_prod)
                            st_prod.advance()

                            pipe_dpt.producer_acquire(dpt_prod)
                            for kv in _cutlass.range_constexpr(self.num_k_v):
                                pipe_qdok.consumer_wait(qdok_cons)
                                tCrV_0 = tCrV[None, None, None, kv]
                                tCrdOk_0 = tCrQdOk[None, None, None, qdok_cons.index]
                                if _cutlass.const_expr(kv == 0):
                                    _cute.gemm(
                                        tiled_mma_k_zero,
                                        tCt_dpt,
                                        tCrV_0[None, None, 0],
                                        tCrdOk_0[None, None, 0],
                                        tCt_dpt,
                                    )
                                    for ki in _cutlass.range_constexpr(1, num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_k_acc,
                                            tCt_dpt,
                                            tCrV_0[None, None, ki],
                                            tCrdOk_0[None, None, ki],
                                            tCt_dpt,
                                        )
                                else:
                                    for ki in _cutlass.range_constexpr(num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_k_acc,
                                            tCt_dpt,
                                            tCrV_0[None, None, ki],
                                            tCrdOk_0[None, None, ki],
                                            tCt_dpt,
                                        )
                                pipe_qdok.consumer_release(qdok_cons)
                                qdok_cons.advance()
                            pipe_dpt.producer_commit(dpt_prod)
                            dpt_prod.advance()

                            # Steady-state with 1-step lookahead overlapping ST[idx+1]/dPT[idx+1] with exp2+PT/dST[idx]
                            tCt_dk_p = tCt_acc_staged[None, None, None, 2]
                            tCt_dv_p = tCt_acc_staged[None, None, None, 3]
                            for idx in _cutlass.range(0, total_iters):
                                if idx + _cutlass.Int32(1) < total_iters:
                                    pipe_st.producer_acquire(st_prod)
                                    for kk in _cutlass.range_constexpr(self.num_k_qk):
                                        pipe_qdok.consumer_wait(qdok_cons)
                                        tCrK_l = tCrK[None, None, None, kk]
                                        tCrQk_l = tCrQdOk[None, None, None, qdok_cons.index]
                                        if _cutlass.const_expr(kk == 0):
                                            _cute.gemm(
                                                tiled_mma_k_zero,
                                                tCt_st,
                                                tCrK_l[None, None, 0],
                                                tCrQk_l[None, None, 0],
                                                tCt_st,
                                            )
                                            for ki in _cutlass.range_constexpr(1, num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_k_acc,
                                                    tCt_st,
                                                    tCrK_l[None, None, ki],
                                                    tCrQk_l[None, None, ki],
                                                    tCt_st,
                                                )
                                        else:
                                            for ki in _cutlass.range_constexpr(num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_k_acc,
                                                    tCt_st,
                                                    tCrK_l[None, None, ki],
                                                    tCrQk_l[None, None, ki],
                                                    tCt_st,
                                                )
                                        pipe_qdok.consumer_release(qdok_cons)
                                        qdok_cons.advance()
                                    pipe_st.producer_commit(st_prod)
                                    st_prod.advance()

                                    pipe_dpt.producer_acquire(dpt_prod)
                                    for kv in _cutlass.range_constexpr(self.num_k_v):
                                        pipe_qdok.consumer_wait(qdok_cons)
                                        tCrV_l = tCrV[None, None, None, kv]
                                        tCrdOk_l = tCrQdOk[None, None, None, qdok_cons.index]
                                        if _cutlass.const_expr(kv == 0):
                                            _cute.gemm(
                                                tiled_mma_k_zero,
                                                tCt_dpt,
                                                tCrV_l[None, None, 0],
                                                tCrdOk_l[None, None, 0],
                                                tCt_dpt,
                                            )
                                            for ki in _cutlass.range_constexpr(1, num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_k_acc,
                                                    tCt_dpt,
                                                    tCrV_l[None, None, ki],
                                                    tCrdOk_l[None, None, ki],
                                                    tCt_dpt,
                                                )
                                        else:
                                            for ki in _cutlass.range_constexpr(num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_k_acc,
                                                    tCt_dpt,
                                                    tCrV_l[None, None, ki],
                                                    tCrdOk_l[None, None, ki],
                                                    tCt_dpt,
                                                )
                                        pipe_qdok.consumer_release(qdok_cons)
                                        qdok_cons.advance()
                                    pipe_dpt.producer_commit(dpt_prod)
                                    dpt_prod.advance()

                                _mw_dkv_pfull(pt_full_u32, _cutlass.Uint32(idx & _cutlass.Int32(1)))
                                pipe_ptdst_done.producer_acquire(ptdst_done_prod)

                                for qs in _cutlass.range_constexpr(2):
                                    pipe_qdomn.consumer_wait(qdomn_cons)
                                    tCrPT_mn = tCrPT[None, None, None, qs]
                                    tCrdOmn_l = tCrQdOmn[None, None, None, qdomn_cons.index]
                                    if (idx == _cutlass.Int32(0)) & _cutlass.const_expr(qs == 0):
                                        _cute.gemm(
                                            tiled_mma_mn_zero,
                                            tCt_dv_p,
                                            tCrPT_mn[None, None, 0],
                                            tCrdOmn_l[None, None, 0],
                                            tCt_dv_p,
                                        )
                                        for ki in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                tCt_dv_p,
                                                tCrPT_mn[None, None, ki],
                                                tCrdOmn_l[None, None, ki],
                                                tCt_dv_p,
                                            )
                                    else:
                                        for ki in _cutlass.range_constexpr(num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                tCt_dv_p,
                                                tCrPT_mn[None, None, ki],
                                                tCrdOmn_l[None, None, ki],
                                                tCt_dv_p,
                                            )
                                    pipe_qdomn.consumer_release(qdomn_cons)
                                    qdomn_cons.advance()

                                for qs in _cutlass.range_constexpr(2):
                                    pipe_qdomn.consumer_wait(qdomn_cons)
                                    tCrdST_mn = tCrdST[None, None, None, qs]
                                    tCrQmn_l = tCrQdOmn[None, None, None, qdomn_cons.index]
                                    if (idx == _cutlass.Int32(0)) & _cutlass.const_expr(qs == 0):
                                        _cute.gemm(
                                            tiled_mma_mn_zero,
                                            tCt_dk_p,
                                            tCrdST_mn[None, None, 0],
                                            tCrQmn_l[None, None, 0],
                                            tCt_dk_p,
                                        )
                                        for ki in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                tCt_dk_p,
                                                tCrdST_mn[None, None, ki],
                                                tCrQmn_l[None, None, ki],
                                                tCt_dk_p,
                                            )
                                    else:
                                        for ki in _cutlass.range_constexpr(num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                tCt_dk_p,
                                                tCrdST_mn[None, None, ki],
                                                tCrQmn_l[None, None, ki],
                                                tCt_dk_p,
                                            )
                                    pipe_qdomn.consumer_release(qdomn_cons)
                                    qdomn_cons.advance()

                                pipe_ptdst_done.producer_commit(ptdst_done_prod)
                                ptdst_done_prod.advance()

                            pipe_dk.producer_commit(dk_prod)
                            dk_prod.advance()
                            pipe_dv.producer_commit(dv_prod)
                            dv_prod.advance()
                        elif _cutlass.const_expr(self.persistent_dv_mla):
                            # Mode 1.5 (MLA DK>128, DV<=128): persistent dV (Stage 1) + dK0 (Stage 2) + dK1 (Stage 3)!
                            # Stage 0 shared by ST & dPT: split-exp2 early pipe_dpt release + native (256,64) dK1!
                            pipe_dv.producer_acquire(dv_prod)
                            tCt_dv_m = tCt_acc_staged[None, None, None, 1]
                            tCt_dk0_m = tCt_acc_staged[None, None, None, 2]
                            tCt_dk1_m = tCt_acc_staged[None, None, None, 3]
                            if _cutlass.const_expr(self.use_mn64):
                                qmn64_cons = _cu_pipe.make_pipeline_state(
                                    _cu_pipe.PipelineUserType.Consumer, self.num_qmn64_bufs
                                )
                                tCrdST64_m = tiled_mma_mn64_zero.make_fragment_A(sdST)
                                tCrQmn64_m = tiled_mma_mn64_zero.make_fragment_B(sQmn64)
                                acc64_shape_m = _cute.append(
                                    tiled_mma_mn64_zero.partition_shape_C((self.bn_tile, 64)), 8
                                )
                                tCt_acc64_m = _cute.make_tensor(
                                    tmem_base, tiled_mma_mn64_zero.make_fragment_C(acc64_shape_m).layout
                                )
                                tCt_dk1_64_m = tCt_acc64_m[None, None, None, 6]

                            # Prologue: ST[0] -> Stage 0, dPT[0] -> Stage 0, [if total > 1: ST[1] -> Stage 0]
                            pipe_st.producer_acquire(st_prod)
                            for kk_m0 in _cutlass.range_constexpr(self.num_k_qk):
                                pipe_qdok.consumer_wait(qdok_cons)
                                tCrK_m0 = tCrK[None, None, None, kk_m0]
                                tCrQk_m0 = tCrQdOk[None, None, None, qdok_cons.index]
                                if _cutlass.const_expr(kk_m0 == 0):
                                    _cute.gemm(
                                        tiled_mma_k_zero,
                                        tCt_st,
                                        tCrK_m0[None, None, 0],
                                        tCrQk_m0[None, None, 0],
                                        tCt_st,
                                    )
                                    for ki_m0a in _cutlass.range_constexpr(1, num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_k_acc,
                                            tCt_st,
                                            tCrK_m0[None, None, ki_m0a],
                                            tCrQk_m0[None, None, ki_m0a],
                                            tCt_st,
                                        )
                                else:
                                    for ki_m0b in _cutlass.range_constexpr(num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_k_acc,
                                            tCt_st,
                                            tCrK_m0[None, None, ki_m0b],
                                            tCrQk_m0[None, None, ki_m0b],
                                            tCt_st,
                                        )
                                pipe_qdok.consumer_release(qdok_cons)
                                qdok_cons.advance()
                            pipe_st.producer_commit(st_prod)
                            st_prod.advance()

                            pipe_dpt.producer_acquire(dpt_prod)
                            pipe_st.producer_acquire(st_prod)
                            for kv_m0 in _cutlass.range_constexpr(self.num_k_v):
                                pipe_qdok.consumer_wait(qdok_cons)
                                tCrV_m0 = tCrV[None, None, None, kv_m0]
                                tCrdOk_m0 = tCrQdOk[None, None, None, qdok_cons.index]
                                if _cutlass.const_expr(kv_m0 == 0):
                                    _cute.gemm(
                                        tiled_mma_k_zero,
                                        tCt_st,
                                        tCrV_m0[None, None, 0],
                                        tCrdOk_m0[None, None, 0],
                                        tCt_st,
                                    )
                                    for ki_m0c in _cutlass.range_constexpr(1, num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_k_acc,
                                            tCt_st,
                                            tCrV_m0[None, None, ki_m0c],
                                            tCrdOk_m0[None, None, ki_m0c],
                                            tCt_st,
                                        )
                                else:
                                    for ki_m0d in _cutlass.range_constexpr(num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_k_acc,
                                            tCt_st,
                                            tCrV_m0[None, None, ki_m0d],
                                            tCrdOk_m0[None, None, ki_m0d],
                                            tCt_st,
                                        )
                                pipe_qdok.consumer_release(qdok_cons)
                                qdok_cons.advance()
                            pipe_dpt.producer_commit(dpt_prod)
                            dpt_prod.advance()

                            if total_iters > _cutlass.Int32(1):
                                pipe_dpt.producer_acquire(dpt_prod)
                                for kk_mp1 in _cutlass.range_constexpr(self.num_k_qk):
                                    pipe_qdok.consumer_wait(qdok_cons)
                                    tCrK_mp1 = tCrK[None, None, None, kk_mp1]
                                    tCrQk_mp1 = tCrQdOk[None, None, None, qdok_cons.index]
                                    if _cutlass.const_expr(kk_mp1 == 0):
                                        _cute.gemm(
                                            tiled_mma_k_zero,
                                            tCt_st,
                                            tCrK_mp1[None, None, 0],
                                            tCrQk_mp1[None, None, 0],
                                            tCt_st,
                                        )
                                        for ki_mp1a in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                tCt_st,
                                                tCrK_mp1[None, None, ki_mp1a],
                                                tCrQk_mp1[None, None, ki_mp1a],
                                                tCt_st,
                                            )
                                    else:
                                        for ki_mp1b in _cutlass.range_constexpr(num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                tCt_st,
                                                tCrK_mp1[None, None, ki_mp1b],
                                                tCrQk_mp1[None, None, ki_mp1b],
                                                tCt_st,
                                            )
                                    pipe_qdok.consumer_release(qdok_cons)
                                    qdok_cons.advance()
                                pipe_st.producer_commit(st_prod)
                                st_prod.advance()

                            # Steady-State Reordered Loop (proven B300 win 41.91 -> 40.43 ms on MLA!):
                            # 1. dV[idx] -> 2. EARLY dPT[idx+1] -> 3. dK0[idx]+dK1[idx] -> 4. ST[idx+2]!
                            for idx_m in _cutlass.range(0, total_iters):
                                # 1. Wait pt_full[idx] -> persistent dV (Stage 1)
                                _mw_dkv_pfull(pt_full_u32, _cutlass.Uint32(idx_m & _cutlass.Int32(1)))
                                pipe_ptdst_done.producer_acquire(ptdst_done_prod)

                                for qs_mv in _cutlass.range_constexpr(2):
                                    pipe_qdok.consumer_wait(qdok_cons)
                                    tCrPT_m = tCrPT[None, None, None, qs_mv]
                                    tCrdOmn_m = tCrQdOmn[None, None, None, qdok_cons.index]
                                    if (idx_m == _cutlass.Int32(0)) & _cutlass.const_expr(qs_mv == 0):
                                        _cute.gemm(
                                            tiled_mma_mn_zero,
                                            tCt_dv_m,
                                            tCrPT_m[None, None, 0],
                                            tCrdOmn_m[None, None, 0],
                                            tCt_dv_m,
                                        )
                                        for ki_mva in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                tCt_dv_m,
                                                tCrPT_m[None, None, ki_mva],
                                                tCrdOmn_m[None, None, ki_mva],
                                                tCt_dv_m,
                                            )
                                    else:
                                        for ki_mvb in _cutlass.range_constexpr(num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                tCt_dv_m,
                                                tCrPT_m[None, None, ki_mvb],
                                                tCrdOmn_m[None, None, ki_mvb],
                                                tCt_dv_m,
                                            )
                                    pipe_qdok.consumer_release(qdok_cons)
                                    qdok_cons.advance()

                                # 2. EARLY Lookahead dPT[idx+1] -> Stage 0 (768c earlier, BEFORE dK0+dK1!)
                                if idx_m + _cutlass.Int32(1) < total_iters:
                                    pipe_st.producer_acquire(st_prod)
                                    for kv_m in _cutlass.range_constexpr(self.num_k_v):
                                        pipe_qdok.consumer_wait(qdok_cons)
                                        tCrV_m = tCrV[None, None, None, kv_m]
                                        tCrdOk_m = tCrQdOk[None, None, None, qdok_cons.index]
                                        if _cutlass.const_expr(kv_m == 0):
                                            _cute.gemm(
                                                tiled_mma_k_zero,
                                                tCt_st,
                                                tCrV_m[None, None, 0],
                                                tCrdOk_m[None, None, 0],
                                                tCt_st,
                                            )
                                            for ki_m1a in _cutlass.range_constexpr(1, num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_k_acc,
                                                    tCt_st,
                                                    tCrV_m[None, None, ki_m1a],
                                                    tCrdOk_m[None, None, ki_m1a],
                                                    tCt_st,
                                                )
                                        else:
                                            for ki_m1b in _cutlass.range_constexpr(num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_k_acc,
                                                    tCt_st,
                                                    tCrV_m[None, None, ki_m1b],
                                                    tCrdOk_m[None, None, ki_m1b],
                                                    tCt_st,
                                                )
                                        pipe_qdok.consumer_release(qdok_cons)
                                        qdok_cons.advance()
                                    pipe_dpt.producer_commit(dpt_prod)
                                    dpt_prod.advance()

                                # 3. Persistent dK0 (Stage 2) + dK1 (Stage 3, native 64-col!)
                                for qs_mk0 in _cutlass.range_constexpr(2):
                                    pipe_qdok.consumer_wait(qdok_cons)
                                    tCrdST_m0 = tCrdST[None, None, None, qs_mk0]
                                    tCrQmn_m0 = tCrQdOmn[None, None, None, qdok_cons.index]
                                    if (idx_m == _cutlass.Int32(0)) & _cutlass.const_expr(qs_mk0 == 0):
                                        _cute.gemm(
                                            tiled_mma_mn_zero,
                                            tCt_dk0_m,
                                            tCrdST_m0[None, None, 0],
                                            tCrQmn_m0[None, None, 0],
                                            tCt_dk0_m,
                                        )
                                        for ki_mk0a in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                tCt_dk0_m,
                                                tCrdST_m0[None, None, ki_mk0a],
                                                tCrQmn_m0[None, None, ki_mk0a],
                                                tCt_dk0_m,
                                            )
                                    else:
                                        for ki_mk0b in _cutlass.range_constexpr(num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                tCt_dk0_m,
                                                tCrdST_m0[None, None, ki_mk0b],
                                                tCrQmn_m0[None, None, ki_mk0b],
                                                tCt_dk0_m,
                                            )
                                    pipe_qdok.consumer_release(qdok_cons)
                                    qdok_cons.advance()

                                if _cutlass.const_expr(self.use_mn64):
                                    for qs_mk1_64 in _cutlass.range_constexpr(2):
                                        pipe_qmn64.consumer_wait(qmn64_cons)
                                        tCrdST_m64 = tCrdST64_m[None, None, None, qs_mk1_64]
                                        tCrQmn_m64 = tCrQmn64_m[None, None, None, qmn64_cons.index]
                                        if (idx_m == _cutlass.Int32(0)) & _cutlass.const_expr(qs_mk1_64 == 0):
                                            _cute.gemm(
                                                tiled_mma_mn64_zero,
                                                tCt_dk1_64_m,
                                                tCrdST_m64[None, None, 0],
                                                tCrQmn_m64[None, None, 0],
                                                tCt_dk1_64_m,
                                            )
                                            for ki_m64a in _cutlass.range_constexpr(1, num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_mn64_acc,
                                                    tCt_dk1_64_m,
                                                    tCrdST_m64[None, None, ki_m64a],
                                                    tCrQmn_m64[None, None, ki_m64a],
                                                    tCt_dk1_64_m,
                                                )
                                        else:
                                            for ki_m64b in _cutlass.range_constexpr(num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_mn64_acc,
                                                    tCt_dk1_64_m,
                                                    tCrdST_m64[None, None, ki_m64b],
                                                    tCrQmn_m64[None, None, ki_m64b],
                                                    tCt_dk1_64_m,
                                                )
                                        pipe_qmn64.consumer_release(qmn64_cons)
                                        qmn64_cons.advance()
                                else:
                                    for qs_mk1 in _cutlass.range_constexpr(2):
                                        pipe_qdok.consumer_wait(qdok_cons)
                                        tCrdST_m1 = tCrdST[None, None, None, qs_mk1]
                                        tCrQmn_m1 = tCrQdOmn[None, None, None, qdok_cons.index]
                                        if (idx_m == _cutlass.Int32(0)) & _cutlass.const_expr(qs_mk1 == 0):
                                            _cute.gemm(
                                                tiled_mma_mn_zero,
                                                tCt_dk1_m,
                                                tCrdST_m1[None, None, 0],
                                                tCrQmn_m1[None, None, 0],
                                                tCt_dk1_m,
                                            )
                                            for ki_mk1a in _cutlass.range_constexpr(1, num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_mn_acc,
                                                    tCt_dk1_m,
                                                    tCrdST_m1[None, None, ki_mk1a],
                                                    tCrQmn_m1[None, None, ki_mk1a],
                                                    tCt_dk1_m,
                                                )
                                        else:
                                            for ki_mk1b in _cutlass.range_constexpr(num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_mn_acc,
                                                    tCt_dk1_m,
                                                    tCrdST_m1[None, None, ki_mk1b],
                                                    tCrQmn_m1[None, None, ki_mk1b],
                                                    tCt_dk1_m,
                                                )
                                        pipe_qdok.consumer_release(qdok_cons)
                                        qdok_cons.advance()

                                pipe_ptdst_done.producer_commit(ptdst_done_prod)
                                ptdst_done_prod.advance()

                                # 4. Lookahead ST[idx+2] -> Stage 0 (overlaps WG writing sPT+sdST[idx+1]!)
                                if idx_m + _cutlass.Int32(2) < total_iters:
                                    pipe_dpt.producer_acquire(dpt_prod)
                                    for kk_m2 in _cutlass.range_constexpr(self.num_k_qk):
                                        pipe_qdok.consumer_wait(qdok_cons)
                                        tCrK_m2 = tCrK[None, None, None, kk_m2]
                                        tCrQk_m2 = tCrQdOk[None, None, None, qdok_cons.index]
                                        if _cutlass.const_expr(kk_m2 == 0):
                                            _cute.gemm(
                                                tiled_mma_k_zero,
                                                tCt_st,
                                                tCrK_m2[None, None, 0],
                                                tCrQk_m2[None, None, 0],
                                                tCt_st,
                                            )
                                            for ki_m2a in _cutlass.range_constexpr(1, num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_k_acc,
                                                    tCt_st,
                                                    tCrK_m2[None, None, ki_m2a],
                                                    tCrQk_m2[None, None, ki_m2a],
                                                    tCt_st,
                                                )
                                        else:
                                            for ki_m2b in _cutlass.range_constexpr(num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_k_acc,
                                                    tCt_st,
                                                    tCrK_m2[None, None, ki_m2b],
                                                    tCrQk_m2[None, None, ki_m2b],
                                                    tCt_st,
                                                )
                                        pipe_qdok.consumer_release(qdok_cons)
                                        qdok_cons.advance()
                                    pipe_st.producer_commit(st_prod)
                                    st_prod.advance()

                            pipe_dk.producer_commit(dk_prod)
                            dk_prod.advance()
                            pipe_dv.producer_commit(dv_prod)
                            dv_prod.advance()
                        else:
                            # Mode 2 (DV > 128 — Qwen3.5 D=256) Zero-Bubble 1-Step Lookahead:
                            # Compile-time constant TMEM Stages 0 (ST/dV0) & 1 (dPT/dV1)!
                            # Dedicated WG2 drains Stage 0 (dV0) immediately during dV1 -> 0c wait before ST[idx+1]!
                            # WG1 drains Stage 1 (dV1) during ST[idx+1] -> 0c wait before dPT[idx+1]!
                            dv1_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                            sdst_done_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)

                            pipe_dv.producer_acquire(dv_prod)
                            pipe_dv1.producer_acquire(dv1_prod)

                            # Prologue: ST[0] -> Stage 0, dPT[0] -> Stage 1
                            pipe_st.producer_acquire(st_prod)
                            for kk_d0 in _cutlass.range_constexpr(self.num_k_qk):
                                pipe_qdok.consumer_wait(qdok_cons)
                                tCrK_d0 = tCrK[None, None, None, kk_d0]
                                tCrQk_d0 = tCrQdOk[None, None, None, qdok_cons.index]
                                if _cutlass.const_expr(kk_d0 == 0):
                                    _cute.gemm(
                                        tiled_mma_k_zero,
                                        tCt_st,
                                        tCrK_d0[None, None, 0],
                                        tCrQk_d0[None, None, 0],
                                        tCt_st,
                                    )
                                    for ki_d0a in _cutlass.range_constexpr(1, num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_k_acc,
                                            tCt_st,
                                            tCrK_d0[None, None, ki_d0a],
                                            tCrQk_d0[None, None, ki_d0a],
                                            tCt_st,
                                        )
                                else:
                                    for ki_d0b in _cutlass.range_constexpr(num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_k_acc,
                                            tCt_st,
                                            tCrK_d0[None, None, ki_d0b],
                                            tCrQk_d0[None, None, ki_d0b],
                                            tCt_st,
                                        )
                                pipe_qdok.consumer_release(qdok_cons)
                                qdok_cons.advance()
                            pipe_st.producer_commit(st_prod)
                            st_prod.advance()

                            pipe_dpt.producer_acquire(dpt_prod)
                            for kv_d0 in _cutlass.range_constexpr(self.num_k_v):
                                pipe_qdok.consumer_wait(qdok_cons)
                                tCrV_d0 = tCrV[None, None, None, kv_d0]
                                tCrdOk_d0 = tCrQdOk[None, None, None, qdok_cons.index]
                                if _cutlass.const_expr(kv_d0 == 0):
                                    _cute.gemm(
                                        tiled_mma_k_zero,
                                        tCt_dpt,
                                        tCrV_d0[None, None, 0],
                                        tCrdOk_d0[None, None, 0],
                                        tCt_dpt,
                                    )
                                    for ki_d0c in _cutlass.range_constexpr(1, num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_k_acc,
                                            tCt_dpt,
                                            tCrV_d0[None, None, ki_d0c],
                                            tCrdOk_d0[None, None, ki_d0c],
                                            tCt_dpt,
                                        )
                                else:
                                    for ki_d0d in _cutlass.range_constexpr(num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_k_acc,
                                            tCt_dpt,
                                            tCrV_d0[None, None, ki_d0d],
                                            tCrdOk_d0[None, None, ki_d0d],
                                            tCt_dpt,
                                        )
                                pipe_qdok.consumer_release(qdok_cons)
                                qdok_cons.advance()
                            pipe_dpt.producer_commit(dpt_prod)
                            dpt_prod.advance()

                            for idx in _cutlass.range(0, total_iters):
                                _mw_dkv_pfull(pt_full_u32, _cutlass.Uint32(idx & _cutlass.Int32(1)))
                                pipe_ptdst_done.producer_acquire(ptdst_done_prod)

                                # GEMM 3a: dV0[idx] -> Stage 0, commit pipe_dv IMMEDIATELY for dedicated WG2!
                                for qs_v0 in _cutlass.range_constexpr(2):
                                    pipe_qdok.consumer_wait(qdok_cons)
                                    tCrPT_v0 = tCrPT[None, None, None, qs_v0]
                                    tCrdOmn_v0 = tCrQdOmn[None, None, None, qdok_cons.index]
                                    if _cutlass.const_expr(qs_v0 == 0):
                                        _cute.gemm(
                                            tiled_mma_mn_zero,
                                            tCt_st,
                                            tCrPT_v0[None, None, 0],
                                            tCrdOmn_v0[None, None, 0],
                                            tCt_st,
                                        )
                                        for ki_v0a in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                tCt_st,
                                                tCrPT_v0[None, None, ki_v0a],
                                                tCrdOmn_v0[None, None, ki_v0a],
                                                tCt_st,
                                            )
                                    else:
                                        for ki_v0b in _cutlass.range_constexpr(num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                tCt_st,
                                                tCrPT_v0[None, None, ki_v0b],
                                                tCrdOmn_v0[None, None, ki_v0b],
                                                tCt_st,
                                            )
                                    pipe_qdok.consumer_release(qdok_cons)
                                    qdok_cons.advance()
                                pipe_dv.producer_commit(dv_prod)
                                dv_prod.advance()

                                # Stage 1 released early by WG0+WG1 right after Ld32x32b.x32 of dPT[idx] (0c wait!)
                                pipe_dpt.producer_acquire(dpt_prod)

                                # GEMM 3b: dV1[idx] -> Stage 1, commit pipe_dv1 for WG0+WG1 (drains during ST[idx+1]!)
                                for qs_v1 in _cutlass.range_constexpr(2):
                                    pipe_qdok.consumer_wait(qdok_cons)
                                    tCrPT_v1 = tCrPT[None, None, None, qs_v1]
                                    tCrdOmn_v1 = tCrQdOmn[None, None, None, qdok_cons.index]
                                    if _cutlass.const_expr(qs_v1 == 0):
                                        _cute.gemm(
                                            tiled_mma_mn_zero,
                                            tCt_dpt,
                                            tCrPT_v1[None, None, 0],
                                            tCrdOmn_v1[None, None, 0],
                                            tCt_dpt,
                                        )
                                        for ki_v1a in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                tCt_dpt,
                                                tCrPT_v1[None, None, ki_v1a],
                                                tCrdOmn_v1[None, None, ki_v1a],
                                                tCt_dpt,
                                            )
                                    else:
                                        for ki_v1b in _cutlass.range_constexpr(num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                tCt_dpt,
                                                tCrPT_v1[None, None, ki_v1b],
                                                tCrdOmn_v1[None, None, ki_v1b],
                                                tCt_dpt,
                                            )
                                    pipe_qdok.consumer_release(qdok_cons)
                                    qdok_cons.advance()
                                pipe_dv1.producer_commit(dv1_prod)
                                dv1_prod.advance()

                                # sP is now 100% FREE for WG0+WG1 to store packed dS[idx] in-place during ST[idx+1]!
                                pipe_ptdst_done.producer_commit(ptdst_done_prod)
                                ptdst_done_prod.advance()

                                # LOOKAHEAD GEMM 1: ST[idx+1] -> Stage 0 (WG2 drained dV0 during dV1 -> 0c wait!)
                                if idx + _cutlass.Int32(1) < total_iters:
                                    pipe_dv.producer_acquire(dv_prod)
                                    pipe_st.producer_acquire(st_prod)
                                    for kk_n in _cutlass.range_constexpr(self.num_k_qk):
                                        pipe_qdok.consumer_wait(qdok_cons)
                                        tCrK_n = tCrK[None, None, None, kk_n]
                                        tCrQk_n = tCrQdOk[None, None, None, qdok_cons.index]
                                        if _cutlass.const_expr(kk_n == 0):
                                            _cute.gemm(
                                                tiled_mma_k_zero,
                                                tCt_st,
                                                tCrK_n[None, None, 0],
                                                tCrQk_n[None, None, 0],
                                                tCt_st,
                                            )
                                            for ki_na in _cutlass.range_constexpr(1, num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_k_acc,
                                                    tCt_st,
                                                    tCrK_n[None, None, ki_na],
                                                    tCrQk_n[None, None, ki_na],
                                                    tCt_st,
                                                )
                                        else:
                                            for ki_nb in _cutlass.range_constexpr(num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_k_acc,
                                                    tCt_st,
                                                    tCrK_n[None, None, ki_nb],
                                                    tCrQk_n[None, None, ki_nb],
                                                    tCt_st,
                                                )
                                        pipe_qdok.consumer_release(qdok_cons)
                                        qdok_cons.advance()
                                    pipe_st.producer_commit(st_prod)
                                    st_prod.advance()

                                # Step B[idx] finished storing dS[idx] into sP during ST[idx+1] (~1,300c ago -> 0c wait!)
                                _mw_dkv_dstfull(dst_full_u32, _cutlass.Uint32(idx & _cutlass.Int32(1)))

                                # GEMM 4: dK[idx] += dST[idx] @ Q[idx] -> persistent stages 2 & 3
                                pipe_sdst_done.producer_acquire(sdst_done_prod)
                                for dh in _cutlass.range_constexpr(self.num_dk_halves):
                                    tCt_dk_d = tCt_acc_staged[None, None, None, _cutlass.Int32(2 + dh)]
                                    for qs in _cutlass.range_constexpr(2):
                                        pipe_qdok.consumer_wait(qdok_cons)
                                        tCrdST_d = tCrdST[None, None, None, qs]
                                        tCrQmn_d = tCrQdOmn[None, None, None, qdok_cons.index]
                                        if (idx == _cutlass.Int32(0)) & _cutlass.const_expr(qs == 0):
                                            _cute.gemm(
                                                tiled_mma_mn_zero,
                                                tCt_dk_d,
                                                tCrdST_d[None, None, 0],
                                                tCrQmn_d[None, None, 0],
                                                tCt_dk_d,
                                            )
                                            for ki in _cutlass.range_constexpr(1, num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_mn_acc,
                                                    tCt_dk_d,
                                                    tCrdST_d[None, None, ki],
                                                    tCrQmn_d[None, None, ki],
                                                    tCt_dk_d,
                                                )
                                        else:
                                            for ki in _cutlass.range_constexpr(num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_mn_acc,
                                                    tCt_dk_d,
                                                    tCrdST_d[None, None, ki],
                                                    tCrQmn_d[None, None, ki],
                                                    tCt_dk_d,
                                                )
                                        pipe_qdok.consumer_release(qdok_cons)
                                        qdok_cons.advance()
                                pipe_sdst_done.producer_commit(sdst_done_prod)
                                sdst_done_prod.advance()

                                # LOOKAHEAD GEMM 2: dPT[idx+1] -> Stage 1 (pipe_dpt already acquired before dV1;
                                # WG0+WG1 finished draining dV1 ~2,600c ago -> 0c wait!)
                                if idx + _cutlass.Int32(1) < total_iters:
                                    pipe_dv1.producer_acquire(dv1_prod)
                                    for kv_n in _cutlass.range_constexpr(self.num_k_v):
                                        pipe_qdok.consumer_wait(qdok_cons)
                                        tCrV_n = tCrV[None, None, None, kv_n]
                                        tCrdOk_n = tCrQdOk[None, None, None, qdok_cons.index]
                                        if _cutlass.const_expr(kv_n == 0):
                                            _cute.gemm(
                                                tiled_mma_k_zero,
                                                tCt_dpt,
                                                tCrV_n[None, None, 0],
                                                tCrdOk_n[None, None, 0],
                                                tCt_dpt,
                                            )
                                            for ki_nc in _cutlass.range_constexpr(1, num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_k_acc,
                                                    tCt_dpt,
                                                    tCrV_n[None, None, ki_nc],
                                                    tCrdOk_n[None, None, ki_nc],
                                                    tCt_dpt,
                                                )
                                        else:
                                            for ki_nd in _cutlass.range_constexpr(num_k_blocks):
                                                _cute.gemm(
                                                    tiled_mma_k_acc,
                                                    tCt_dpt,
                                                    tCrV_n[None, None, ki_nd],
                                                    tCrdOk_n[None, None, ki_nd],
                                                    tCt_dpt,
                                                )
                                        pipe_qdok.consumer_release(qdok_cons)
                                        qdok_cons.advance()
                                    pipe_dpt.producer_commit(dpt_prod)
                                    dpt_prod.advance()

                            pipe_dk.producer_commit(dk_prod)
                            dk_prod.advance()

            elif _cutlass.const_expr(self.persistent_dv_tmem):
                # ---- D <= 128 path: split-half WG0 (cols 0..63) & WG1 (cols 64..127) ----
                if _cutlass.const_expr(_REG_INC is not None):
                    _REG_INC(self.reg_wg0)

                half_id = warp_idx >> _cutlass.Int32(2)
                tidx_wg = tidx - (half_id << _cutlass.Int32(7))
                st_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                dpt_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                dv_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                dk_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                ptdst_done_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)

                tCt_sample_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                tCt_sub64 = _cute.local_tile(tCt_sample_2d, (self.bn_cta, 64), (0, 0))
                copy_atom_t2r = _cute.make_copy_atom(
                    _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x32, pack=_tcgen05.Pack.NONE),
                    _cutlass.Float32,
                )
                tiled_t2r = _tcgen05.make_tmem_copy(copy_atom_t2r, tCt_sub64)
                thr_t2r = tiled_t2r.get_slice(tidx_wg)
                c_sub64 = _cute.make_identity_tensor((self.bn_cta, 64))
                tDc = thr_t2r.partition_D(c_sub64)
                row_loc = tDc[0][0]
                tDr_st = _cute.make_rmem_tensor(tDc.shape, _cutlass.Float32)
                tDr_dpt = _cute.make_rmem_tensor(tDc.shape, _cutlass.Float32)

                sPT_base_u32 = _cutlass.Uint32(sPT.iterator.toint())
                sdST_base_u32 = _cutlass.Uint32(sdST.iterator.toint())
                sPT_row_base = (
                    sPT_base_u32
                    + _cutlass.Uint32(half_id) * _cutlass.Uint32(16384)
                    + _cutlass.Uint32(row_loc) * _cutlass.Uint32(128)
                )
                sdST_row_base = (
                    sdST_base_u32
                    + _cutlass.Uint32(half_id) * _cutlass.Uint32(16384)
                    + _cutlass.Uint32(row_loc) * _cutlass.Uint32(128)
                )
                sPT_sw_bits = (sPT_row_base >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)
                sdST_sw_bits = (sdST_row_base >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)

                my_k = my_k_base + row_loc
                scale_l2 = _cutlass.Float32(self.scale_log2e)
                seq_q_i32 = _cutlass.Int32(self.seq_len_q)
                seq_k_i32 = _cutlass.Int32(self.seq_len_k)
                col_half_off = half_id * _cutlass.Int32(64)

                tCt_st_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                dpt_tmem_stage = 0 if self.persistent_dv_mla else 1
                tCt_dpt_2d = tCt_acc_staged[None, None, None, dpt_tmem_stage][(None, None), 0, 0]

                for p_idx in _cutlass.range(0, total_iters):
                    if _cutlass.const_expr(self.g_sub == 1):
                        p_q_step = p_idx
                        p_by = g_base
                    else:
                        p_q_step = p_idx // _cutlass.Int32(self.g_sub)
                        p_by = g_base + (p_idx - p_q_step * _cutlass.Int32(self.g_sub))
                    p_qt = _cutlass.Int32(self.num_q_tiles_total - 1) - p_q_step
                    q_base = p_qt * _cutlass.Int32(self.bm_tile)
                    q_bh = bz * _cutlass.Int32(self.num_heads) + p_by

                    if _cutlass.const_expr(self.persistent_dv_mla):
                        # Mode 1.5 (MLA): coalesced sL/sD SMEM broadcast (eliminates 128 SFU-competing SHFL.SYNC!)
                        # + split exp2(0..31) -> early pipe_dpt release (0c MMA stall!) -> exp2(32..63) + dST!
                        if tidx_wg < _cutlass.Int32(64):
                            pm_qi_l = q_base + col_half_off + tidx_wg
                            pm_nl = _cutlass.Float32(0.0)
                            if pm_qi_l < seq_q_i32:
                                pm_lr = mL[q_bh, pm_qi_l]
                                if pm_lr > _cutlass.Float32(-1.0e30):
                                    pm_nl = _cutlass.Float32(0.0) - pm_lr
                            sL[col_half_off + tidx_wg] = pm_nl
                        else:
                            pm_di = tidx_wg - _cutlass.Int32(64)
                            pm_qi_d = q_base + col_half_off + pm_di
                            pm_dv = _cutlass.Float32(0.0)
                            if pm_qi_d < seq_q_i32:
                                pm_dv = mDelta[q_bh, pm_qi_d]
                            sD[col_half_off + pm_di] = pm_dv
                        if half_id == _cutlass.Int32(0):
                            wg0_bar.arrive_and_wait()
                        else:
                            wg1_bar.arrive_and_wait()

                        # 1. Drain ST & release pipe_st IMMEDIATELY (MMA starts 2-slice dPT[idx]!)
                        pipe_st.consumer_wait(st_cons)
                        tDt_st_m = thr_t2r.partition_S(_cute.local_tile(tCt_st_2d, (self.bn_cta, 64), (0, half_id)))
                        _cute.copy(tiled_t2r, tDt_st_m, tDr_st)
                        _cute.arch.fence_view_async_tmem_load()
                        pipe_st.consumer_release(st_cons)
                        st_cons.advance()

                        needs_mask_m = _cutlass.Int32(0)
                        if (my_k_base + _cutlass.Int32(self.bn_cta) > seq_k_i32) | (
                            q_base + _cutlass.Int32(self.bm_tile) > seq_q_i32
                        ):
                            needs_mask_m = _cutlass.Int32(1)
                        if _cutlass.const_expr(self.causal):
                            if my_k_base + _cutlass.Int32(self.bn_cta) > q_base + _cutlass.Int32(self.causal_offset + 1):
                                needs_mask_m = _cutlass.Int32(1)

                        # 2a. First 32 cols of P = exp2(fma(ST, scale_l2, -L)) (~512c, hides 700c dPT[idx]!)
                        if needs_mask_m == _cutlass.Int32(0):
                            for pm_g0 in _cutlass.range_constexpr(8):
                                pm_b0 = pm_g0 * 4
                                tDr_st[pm_b0 + 0] = _exp2_f32(
                                    _fma_f32(tDr_st[pm_b0 + 0], scale_l2, sL[col_half_off + _cutlass.Int32(pm_b0 + 0)])
                                )
                                tDr_st[pm_b0 + 1] = _exp2_f32(
                                    _fma_f32(tDr_st[pm_b0 + 1], scale_l2, sL[col_half_off + _cutlass.Int32(pm_b0 + 1)])
                                )
                                tDr_st[pm_b0 + 2] = _exp2_f32(
                                    _fma_f32(tDr_st[pm_b0 + 2], scale_l2, sL[col_half_off + _cutlass.Int32(pm_b0 + 2)])
                                )
                                tDr_st[pm_b0 + 3] = _exp2_f32(
                                    _fma_f32(tDr_st[pm_b0 + 3], scale_l2, sL[col_half_off + _cutlass.Int32(pm_b0 + 3)])
                                )
                        else:
                            pm_kv0 = my_k < seq_k_i32
                            pm_co0 = q_base + col_half_off
                            for pm_mg0 in _cutlass.range_constexpr(8):
                                for pm_mi0 in _cutlass.range_constexpr(4):
                                    pm_i0 = pm_mg0 * 4 + pm_mi0
                                    pm_qi0 = pm_co0 + _cutlass.Int32(pm_i0)
                                    pm_v0 = pm_kv0 & (pm_qi0 < seq_q_i32)
                                    if _cutlass.const_expr(self.causal):
                                        pm_v0 = pm_v0 & (my_k <= pm_qi0 + _cutlass.Int32(self.causal_offset))
                                    pm_p0 = _cutlass.Float32(0.0)
                                    if pm_v0:
                                        pm_p0 = _exp2_f32(
                                            _fma_f32(tDr_st[pm_i0], scale_l2, sL[col_half_off + _cutlass.Int32(pm_i0)])
                                        )
                                    tDr_st[pm_i0] = pm_p0

                        # 3. Drain dPT[idx] & release pipe_dpt EARLY -> MMA starts ST[idx+1] with 0c stall!
                        pipe_dpt.consumer_wait(dpt_cons)
                        tDt_dpt_m = thr_t2r.partition_S(_cute.local_tile(tCt_dpt_2d, (self.bn_cta, 64), (0, half_id)))
                        _cute.copy(tiled_t2r, tDt_dpt_m, tDr_dpt)
                        _cute.arch.fence_view_async_tmem_load()
                        pipe_dpt.consumer_release(dpt_cons)
                        dpt_cons.advance()

                        # 2b. Second 32 cols of P = exp2(...) (runs during 1,150c ST[idx+1]!)
                        if needs_mask_m == _cutlass.Int32(0):
                            for pm_g1 in _cutlass.range_constexpr(8):
                                pm_b1 = 32 + pm_g1 * 4
                                tDr_st[pm_b1 + 0] = _exp2_f32(
                                    _fma_f32(tDr_st[pm_b1 + 0], scale_l2, sL[col_half_off + _cutlass.Int32(pm_b1 + 0)])
                                )
                                tDr_st[pm_b1 + 1] = _exp2_f32(
                                    _fma_f32(tDr_st[pm_b1 + 1], scale_l2, sL[col_half_off + _cutlass.Int32(pm_b1 + 1)])
                                )
                                tDr_st[pm_b1 + 2] = _exp2_f32(
                                    _fma_f32(tDr_st[pm_b1 + 2], scale_l2, sL[col_half_off + _cutlass.Int32(pm_b1 + 2)])
                                )
                                tDr_st[pm_b1 + 3] = _exp2_f32(
                                    _fma_f32(tDr_st[pm_b1 + 3], scale_l2, sL[col_half_off + _cutlass.Int32(pm_b1 + 3)])
                                )
                        else:
                            pm_kv1 = my_k < seq_k_i32
                            pm_co1 = q_base + col_half_off
                            for pm_mg1 in _cutlass.range_constexpr(8):
                                for pm_mi1 in _cutlass.range_constexpr(4):
                                    pm_i1 = 32 + pm_mg1 * 4 + pm_mi1
                                    pm_qi1 = pm_co1 + _cutlass.Int32(pm_i1)
                                    pm_v1 = pm_kv1 & (pm_qi1 < seq_q_i32)
                                    if _cutlass.const_expr(self.causal):
                                        pm_v1 = pm_v1 & (my_k <= pm_qi1 + _cutlass.Int32(self.causal_offset))
                                    pm_p1 = _cutlass.Float32(0.0)
                                    if pm_v1:
                                        pm_p1 = _exp2_f32(
                                            _fma_f32(tDr_st[pm_i1], scale_l2, sL[col_half_off + _cutlass.Int32(pm_i1)])
                                        )
                                    tDr_st[pm_i1] = pm_p1

                        # 4. Compute dST = P * (dPT - sD) (pure FMA/FMUL, zero SHFL.SYNC!)
                        for pm_dg in _cutlass.range_constexpr(8):
                            pm_db = pm_dg * 8
                            tDr_dpt[pm_db + 0] = tDr_st[pm_db + 0] * (
                                tDr_dpt[pm_db + 0] - sD[col_half_off + _cutlass.Int32(pm_db + 0)]
                            )
                            tDr_dpt[pm_db + 1] = tDr_st[pm_db + 1] * (
                                tDr_dpt[pm_db + 1] - sD[col_half_off + _cutlass.Int32(pm_db + 1)]
                            )
                            tDr_dpt[pm_db + 2] = tDr_st[pm_db + 2] * (
                                tDr_dpt[pm_db + 2] - sD[col_half_off + _cutlass.Int32(pm_db + 2)]
                            )
                            tDr_dpt[pm_db + 3] = tDr_st[pm_db + 3] * (
                                tDr_dpt[pm_db + 3] - sD[col_half_off + _cutlass.Int32(pm_db + 3)]
                            )
                            tDr_dpt[pm_db + 4] = tDr_st[pm_db + 4] * (
                                tDr_dpt[pm_db + 4] - sD[col_half_off + _cutlass.Int32(pm_db + 4)]
                            )
                            tDr_dpt[pm_db + 5] = tDr_st[pm_db + 5] * (
                                tDr_dpt[pm_db + 5] - sD[col_half_off + _cutlass.Int32(pm_db + 5)]
                            )
                            tDr_dpt[pm_db + 6] = tDr_st[pm_db + 6] * (
                                tDr_dpt[pm_db + 6] - sD[col_half_off + _cutlass.Int32(pm_db + 6)]
                            )
                            tDr_dpt[pm_db + 7] = tDr_st[pm_db + 7] * (
                                tDr_dpt[pm_db + 7] - sD[col_half_off + _cutlass.Int32(pm_db + 7)]
                            )
                    else:
                        # Mode 1 (D <= 128): coalesced sL/sD SMEM broadcast (kills 128 SFU-competing SHFL.SYNC!)
                        if tidx_wg < _cutlass.Int32(64):
                            p1_qi_l = q_base + col_half_off + tidx_wg
                            p1_nl = _cutlass.Float32(0.0)
                            if p1_qi_l < seq_q_i32:
                                p1_lr = mL[q_bh, p1_qi_l]
                                if p1_lr > _cutlass.Float32(-1.0e30):
                                    p1_nl = _cutlass.Float32(0.0) - p1_lr
                            sL[col_half_off + tidx_wg] = p1_nl
                        else:
                            p1_di = tidx_wg - _cutlass.Int32(64)
                            p1_qi_d = q_base + col_half_off + p1_di
                            p1_dv = _cutlass.Float32(0.0)
                            if p1_qi_d < seq_q_i32:
                                p1_dv = mDelta[q_bh, p1_qi_d]
                            sD[col_half_off + p1_di] = p1_dv
                        if half_id == _cutlass.Int32(0):
                            wg0_bar.arrive_and_wait()
                        else:
                            wg1_bar.arrive_and_wait()

                        # 1. Drain ST & release pipe_st IMMEDIATELY
                        pipe_st.consumer_wait(st_cons)
                        tDt_st = thr_t2r.partition_S(_cute.local_tile(tCt_st_2d, (self.bn_cta, 64), (0, half_id)))
                        _cute.copy(tiled_t2r, tDt_st, tDr_st)
                        _cute.arch.fence_view_async_tmem_load()
                        pipe_st.consumer_release(st_cons)
                        st_cons.advance()

                        needs_mask = _cutlass.Int32(0)
                        if (my_k_base + _cutlass.Int32(self.bn_cta) > seq_k_i32) | (
                            q_base + _cutlass.Int32(self.bm_tile) > seq_q_i32
                        ):
                            needs_mask = _cutlass.Int32(1)
                        if _cutlass.const_expr(self.causal):
                            if my_k_base + _cutlass.Int32(self.bn_cta) > q_base + _cutlass.Int32(self.causal_offset + 1):
                                needs_mask = _cutlass.Int32(1)

                        # 2. Compute P = exp2(fma(ST, scale_l2, -L)) (zero SHFL.SYNC!)
                        if needs_mask == _cutlass.Int32(0):
                            for p_i0g in _cutlass.range_constexpr(8):
                                p_b0 = p_i0g * 8
                                tDr_st[p_b0 + 0] = _exp2_f32(
                                    _fma_f32(tDr_st[p_b0 + 0], scale_l2, sL[col_half_off + _cutlass.Int32(p_b0 + 0)])
                                )
                                tDr_st[p_b0 + 1] = _exp2_f32(
                                    _fma_f32(tDr_st[p_b0 + 1], scale_l2, sL[col_half_off + _cutlass.Int32(p_b0 + 1)])
                                )
                                tDr_st[p_b0 + 2] = _exp2_f32(
                                    _fma_f32(tDr_st[p_b0 + 2], scale_l2, sL[col_half_off + _cutlass.Int32(p_b0 + 2)])
                                )
                                tDr_st[p_b0 + 3] = _exp2_f32(
                                    _fma_f32(tDr_st[p_b0 + 3], scale_l2, sL[col_half_off + _cutlass.Int32(p_b0 + 3)])
                                )
                                tDr_st[p_b0 + 4] = _exp2_f32(
                                    _fma_f32(tDr_st[p_b0 + 4], scale_l2, sL[col_half_off + _cutlass.Int32(p_b0 + 4)])
                                )
                                tDr_st[p_b0 + 5] = _exp2_f32(
                                    _fma_f32(tDr_st[p_b0 + 5], scale_l2, sL[col_half_off + _cutlass.Int32(p_b0 + 5)])
                                )
                                tDr_st[p_b0 + 6] = _exp2_f32(
                                    _fma_f32(tDr_st[p_b0 + 6], scale_l2, sL[col_half_off + _cutlass.Int32(p_b0 + 6)])
                                )
                                tDr_st[p_b0 + 7] = _exp2_f32(
                                    _fma_f32(tDr_st[p_b0 + 7], scale_l2, sL[col_half_off + _cutlass.Int32(p_b0 + 7)])
                                )
                        else:
                            k_valid = my_k < seq_k_i32
                            c_off = q_base + col_half_off
                            for p_i1g in _cutlass.range_constexpr(8):
                                for p_i1o in _cutlass.range_constexpr(8):
                                    p_i1 = p_i1g * 8 + p_i1o
                                    p_qi1 = c_off + _cutlass.Int32(p_i1)
                                    valid_1 = k_valid & (p_qi1 < seq_q_i32)
                                    if _cutlass.const_expr(self.causal):
                                        valid_1 = valid_1 & (my_k <= p_qi1 + _cutlass.Int32(self.causal_offset))
                                    p_pv1 = _cutlass.Float32(0.0)
                                    if valid_1:
                                        p_pv1 = _exp2_f32(
                                            _fma_f32(tDr_st[p_i1], scale_l2, sL[col_half_off + _cutlass.Int32(p_i1)])
                                        )
                                    tDr_st[p_i1] = p_pv1

                        # 3. Drain dPT & release pipe_dpt IMMEDIATELY
                        pipe_dpt.consumer_wait(dpt_cons)
                        tDt_dpt = thr_t2r.partition_S(_cute.local_tile(tCt_dpt_2d, (self.bn_cta, 64), (0, half_id)))
                        _cute.copy(tiled_t2r, tDt_dpt, tDr_dpt)
                        _cute.arch.fence_view_async_tmem_load()
                        pipe_dpt.consumer_release(dpt_cons)
                        dpt_cons.advance()

                        # 4. Compute dST = P * (dPT - sD) (zero SHFL.SYNC!)
                        for p_jg in _cutlass.range_constexpr(8):
                            p_jb = p_jg * 8
                            tDr_dpt[p_jb + 0] = tDr_st[p_jb + 0] * (
                                tDr_dpt[p_jb + 0] - sD[col_half_off + _cutlass.Int32(p_jb + 0)]
                            )
                            tDr_dpt[p_jb + 1] = tDr_st[p_jb + 1] * (
                                tDr_dpt[p_jb + 1] - sD[col_half_off + _cutlass.Int32(p_jb + 1)]
                            )
                            tDr_dpt[p_jb + 2] = tDr_st[p_jb + 2] * (
                                tDr_dpt[p_jb + 2] - sD[col_half_off + _cutlass.Int32(p_jb + 2)]
                            )
                            tDr_dpt[p_jb + 3] = tDr_st[p_jb + 3] * (
                                tDr_dpt[p_jb + 3] - sD[col_half_off + _cutlass.Int32(p_jb + 3)]
                            )
                            tDr_dpt[p_jb + 4] = tDr_st[p_jb + 4] * (
                                tDr_dpt[p_jb + 4] - sD[col_half_off + _cutlass.Int32(p_jb + 4)]
                            )
                            tDr_dpt[p_jb + 5] = tDr_st[p_jb + 5] * (
                                tDr_dpt[p_jb + 5] - sD[col_half_off + _cutlass.Int32(p_jb + 5)]
                            )
                            tDr_dpt[p_jb + 6] = tDr_st[p_jb + 6] * (
                                tDr_dpt[p_jb + 6] - sD[col_half_off + _cutlass.Int32(p_jb + 6)]
                            )
                            tDr_dpt[p_jb + 7] = tDr_st[p_jb + 7] * (
                                tDr_dpt[p_jb + 7] - sD[col_half_off + _cutlass.Int32(p_jb + 7)]
                            )

                    if p_idx >= _cutlass.Int32(1):
                        pipe_ptdst_done.consumer_wait(ptdst_done_cons)
                        pipe_ptdst_done.consumer_release(ptdst_done_cons)
                        ptdst_done_cons.advance()

                    for p_c8_m in _cutlass.range_constexpr(8):
                        addr_p = sPT_row_base + ((_cutlass.Uint32(p_c8_m) ^ sPT_sw_bits) * _cutlass.Uint32(16))
                        addr_ds = sdST_row_base + ((_cutlass.Uint32(p_c8_m) ^ sdST_sw_bits) * _cutlass.Uint32(16))
                        p_bm = p_c8_m * 8
                        _cvt8_none_sts128(
                            addr_p,
                            tDr_st[p_bm + 0],
                            tDr_st[p_bm + 1],
                            tDr_st[p_bm + 2],
                            tDr_st[p_bm + 3],
                            tDr_st[p_bm + 4],
                            tDr_st[p_bm + 5],
                            tDr_st[p_bm + 6],
                            tDr_st[p_bm + 7],
                        )
                        _cvt8_none_sts128(
                            addr_ds,
                            tDr_dpt[p_bm + 0],
                            tDr_dpt[p_bm + 1],
                            tDr_dpt[p_bm + 2],
                            tDr_dpt[p_bm + 3],
                            tDr_dpt[p_bm + 4],
                            tDr_dpt[p_bm + 5],
                            tDr_dpt[p_bm + 6],
                            tDr_dpt[p_bm + 7],
                        )
                    _cute.arch.fence_view_async_shared()
                    if half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()
                    if tidx_wg == _cutlass.Int32(0):
                        if is_leader_cta:
                            _mbar_arrive_local_release_cta(pt_full_u32)
                        else:
                            _mbar_arrive_cta0_release(pt_full_u32)

                # Epilogue (D <= 128): drain persistent dK_tmem (stage 2) and dV_tmem (stage 3)
                r_local = tidx_wg >> _cutlass.Int32(3)
                c8_vec = tidx_wg & _cutlass.Int32(7)
                c8_vec_u32 = _cutlass.Uint32(c8_vec)
                c8_col_off = c8_vec * _cutlass.Int32(8)
                my_cnt = _cutlass.Int32(self.seq_len_k) - my_k_base
                if my_cnt < _cutlass.Int32(0):
                    my_cnt = _cutlass.Int32(0)
                if my_cnt > _cutlass.Int32(self.bn_cta):
                    my_cnt = _cutlass.Int32(self.bn_cta)

                mdK_base_i64 = _cutlass.Int64(mdK.iterator.toint())
                mdV_base_i64 = _cutlass.Int64(mdV.iterator.toint())
                if _cutlass.const_expr(self.is_bshd):
                    k_head_base = (
                        _cutlass.Int64(bz) * _cutlass.Int64(self.seq_len_k * self.num_kv_heads) + _cutlass.Int64(kv_head)
                    ) * _cutlass.Int64(self.dk)
                    k_row_stride = _cutlass.Int64(self.num_kv_heads * self.dk)
                    v_head_base = (
                        _cutlass.Int64(bz) * _cutlass.Int64(self.seq_len_k * self.num_kv_heads) + _cutlass.Int64(kv_head)
                    ) * _cutlass.Int64(self.dv)
                    v_row_stride = _cutlass.Int64(self.num_kv_heads * self.dv)
                else:
                    k_head_base = _cutlass.Int64(kv_bh) * _cutlass.Int64(self.seq_len_k * self.dk)
                    k_row_stride = _cutlass.Int64(self.dk)
                    v_head_base = _cutlass.Int64(kv_bh) * _cutlass.Int64(self.seq_len_k * self.dv)
                    v_row_stride = _cutlass.Int64(self.dv)

                scale_f = _cutlass.Float32(self.scale_f)
                if total_iters == _cutlass.Int32(0):
                    if half_id == _cutlass.Int32(0):
                        for p_d_sub_k in _cutlass.range_constexpr(self.dk // 64):
                            p_g_col_zk = _cutlass.Int64(p_d_sub_k * 64) + _cutlass.Int64(c8_col_off)
                            for p_rb_zk in _cutlass.range_constexpr(8):
                                p_r_zk = _cutlass.Int32(p_rb_zk * 16) + r_local
                                if p_r_zk < my_cnt:
                                    _stg128_zero(
                                        mdK_base_i64
                                        + (k_head_base + _cutlass.Int64(my_k_base + p_r_zk) * k_row_stride + p_g_col_zk)
                                        * _cutlass.Int64(2)
                                    )
                        for p_d_sub_v in _cutlass.range_constexpr(self.dv // 64):
                            p_g_col_zv = _cutlass.Int64(p_d_sub_v * 64) + _cutlass.Int64(c8_col_off)
                            for p_rb_zv in _cutlass.range_constexpr(8):
                                p_r_zv = _cutlass.Int32(p_rb_zv * 16) + r_local
                                if p_r_zv < my_cnt:
                                    _stg128_zero(
                                        mdV_base_i64
                                        + (v_head_base + _cutlass.Int64(my_k_base + p_r_zv) * v_row_stride + p_g_col_zv)
                                        * _cutlass.Int64(2)
                                    )
                else:
                    pipe_ptdst_done.consumer_wait(ptdst_done_cons)
                    pipe_ptdst_done.consumer_release(ptdst_done_cons)
                    ptdst_done_cons.advance()
                    pipe_dk.consumer_wait(dk_cons)
                    pipe_dv.consumer_wait(dv_cons)
                    tCt_dk_2d = tCt_acc_staged[None, None, None, 2][(None, None), 0, 0]
                    dv_tmem_stage = 1 if self.persistent_dv_mla else 3
                    tCt_dv_2d = tCt_acc_staged[None, None, None, dv_tmem_stage][(None, None), 0, 0]
                    sE_base_h = sPT_base_u32 + _cutlass.Uint32(half_id) * _cutlass.Uint32(16384)
                    p_g_col_e = _cutlass.Int64(col_half_off) + _cutlass.Int64(c8_col_off)

                    # Store dK0 (cols 0..127, scaled by softmax_scale)
                    if (half_id == _cutlass.Int32(0)) | _cutlass.const_expr(self.dk_valid_half0 > 64):
                        tDt_dk = thr_t2r.partition_S(_cute.local_tile(tCt_dk_2d, (self.bn_cta, 64), (0, half_id)))
                        _cute.copy(tiled_t2r, tDt_dk, tDr_st)
                        _cute.arch.fence_view_async_tmem_load()
                        for p_c8_k in _cutlass.range_constexpr(8):
                            p_addr_k = sPT_row_base + ((_cutlass.Uint32(p_c8_k) ^ sPT_sw_bits) * _cutlass.Uint32(16))
                            p_bk = p_c8_k * 8
                            _cvt8_none_sts128(
                                p_addr_k,
                                tDr_st[p_bk + 0] * scale_f,
                                tDr_st[p_bk + 1] * scale_f,
                                tDr_st[p_bk + 2] * scale_f,
                                tDr_st[p_bk + 3] * scale_f,
                                tDr_st[p_bk + 4] * scale_f,
                                tDr_st[p_bk + 5] * scale_f,
                                tDr_st[p_bk + 6] * scale_f,
                                tDr_st[p_bk + 7] * scale_f,
                            )
                        if half_id == _cutlass.Int32(0):
                            wg0_bar.arrive_and_wait()
                        else:
                            wg1_bar.arrive_and_wait()
                        for p_rb_k in _cutlass.range_constexpr(8):
                            p_r_k = _cutlass.Int32(p_rb_k * 16) + r_local
                            if p_r_k < my_cnt:
                                p_sw_k = c8_vec_u32 ^ (_cutlass.Uint32(p_r_k) & _cutlass.Uint32(7))
                                p_sa_k = (
                                    sE_base_h
                                    + _cutlass.Uint32(p_r_k) * _cutlass.Uint32(128)
                                    + p_sw_k * _cutlass.Uint32(16)
                                )
                                p_ga_k = mdK_base_i64 + (
                                    k_head_base + _cutlass.Int64(my_k_base + p_r_k) * k_row_stride + p_g_col_e
                                ) * _cutlass.Int64(2)
                                _lds128_stg128(p_sa_k, p_ga_k)
                        if half_id == _cutlass.Int32(0):
                            wg0_bar.arrive_and_wait()
                        else:
                            wg1_bar.arrive_and_wait()

                    # Store dK1 (cols 128..DK-1 for MLA DK>128, scaled by softmax_scale)
                    if _cutlass.const_expr(self.persistent_dv_mla):
                        if (half_id == _cutlass.Int32(0)) | _cutlass.const_expr(self.dk_valid_half1 > 64):
                            tCt_dk1_2d = tCt_acc_staged[None, None, None, 3][(None, None), 0, 0]
                            tDt_dk1 = thr_t2r.partition_S(_cute.local_tile(tCt_dk1_2d, (self.bn_cta, 64), (0, half_id)))
                            _cute.copy(tiled_t2r, tDt_dk1, tDr_st)
                            _cute.arch.fence_view_async_tmem_load()
                            for p_c8_k1 in _cutlass.range_constexpr(8):
                                p_addr_k1 = sPT_row_base + (
                                    (_cutlass.Uint32(p_c8_k1) ^ sPT_sw_bits) * _cutlass.Uint32(16)
                                )
                                p_bk1 = p_c8_k1 * 8
                                _cvt8_none_sts128(
                                    p_addr_k1,
                                    tDr_st[p_bk1 + 0] * scale_f,
                                    tDr_st[p_bk1 + 1] * scale_f,
                                    tDr_st[p_bk1 + 2] * scale_f,
                                    tDr_st[p_bk1 + 3] * scale_f,
                                    tDr_st[p_bk1 + 4] * scale_f,
                                    tDr_st[p_bk1 + 5] * scale_f,
                                    tDr_st[p_bk1 + 6] * scale_f,
                                    tDr_st[p_bk1 + 7] * scale_f,
                                )
                            if half_id == _cutlass.Int32(0):
                                wg0_bar.arrive_and_wait()
                            else:
                                wg1_bar.arrive_and_wait()
                            p_g_col_e1 = _cutlass.Int64(128) + p_g_col_e
                            for p_rb_k1 in _cutlass.range_constexpr(8):
                                p_r_k1 = _cutlass.Int32(p_rb_k1 * 16) + r_local
                                if p_r_k1 < my_cnt:
                                    p_sw_k1 = c8_vec_u32 ^ (_cutlass.Uint32(p_r_k1) & _cutlass.Uint32(7))
                                    p_sa_k1 = (
                                        sE_base_h
                                        + _cutlass.Uint32(p_r_k1) * _cutlass.Uint32(128)
                                        + p_sw_k1 * _cutlass.Uint32(16)
                                    )
                                    p_ga_k1 = mdK_base_i64 + (
                                        k_head_base + _cutlass.Int64(my_k_base + p_r_k1) * k_row_stride + p_g_col_e1
                                    ) * _cutlass.Int64(2)
                                    _lds128_stg128(p_sa_k1, p_ga_k1)
                            if half_id == _cutlass.Int32(0):
                                wg0_bar.arrive_and_wait()
                            else:
                                wg1_bar.arrive_and_wait()

                    # Store dV
                    if (half_id == _cutlass.Int32(0)) | _cutlass.const_expr(self.dv_valid_half0 > 64):
                        tDt_dv = thr_t2r.partition_S(_cute.local_tile(tCt_dv_2d, (self.bn_cta, 64), (0, half_id)))
                        _cute.copy(tiled_t2r, tDt_dv, tDr_st)
                        _cute.arch.fence_view_async_tmem_load()
                        for p_c8_v in _cutlass.range_constexpr(8):
                            p_addr_v = sPT_row_base + ((_cutlass.Uint32(p_c8_v) ^ sPT_sw_bits) * _cutlass.Uint32(16))
                            p_bv = p_c8_v * 8
                            _cvt8_none_sts128(
                                p_addr_v,
                                tDr_st[p_bv + 0],
                                tDr_st[p_bv + 1],
                                tDr_st[p_bv + 2],
                                tDr_st[p_bv + 3],
                                tDr_st[p_bv + 4],
                                tDr_st[p_bv + 5],
                                tDr_st[p_bv + 6],
                                tDr_st[p_bv + 7],
                            )
                        if half_id == _cutlass.Int32(0):
                            wg0_bar.arrive_and_wait()
                        else:
                            wg1_bar.arrive_and_wait()
                        for p_rb_v in _cutlass.range_constexpr(8):
                            p_r_v = _cutlass.Int32(p_rb_v * 16) + r_local
                            if p_r_v < my_cnt:
                                p_sw_v = c8_vec_u32 ^ (_cutlass.Uint32(p_r_v) & _cutlass.Uint32(7))
                                p_sa_v = (
                                    sE_base_h
                                    + _cutlass.Uint32(p_r_v) * _cutlass.Uint32(128)
                                    + p_sw_v * _cutlass.Uint32(16)
                                )
                                p_ga_v = mdV_base_i64 + (
                                    v_head_base + _cutlass.Int64(my_k_base + p_r_v) * v_row_stride + p_g_col_e
                                ) * _cutlass.Int64(2)
                                _lds128_stg128(p_sa_v, p_ga_v)

                    pipe_dk.consumer_release(dk_cons)
                    dk_cons.advance()
                    pipe_dv.consumer_release(dv_cons)
                    dv_cons.advance()

            elif warp_idx < _cutlass.Int32(8):
                # ---- Mode 2 (DV > 128 — D=256): Symmetric WG0 (cols 0..63, dV1[128:192]) &
                #      WG1 (cols 64..127, dV1[192:256]), 152 regs each -> ZERO .local spills! ----
                if _cutlass.const_expr(_REG_INC is not None):
                    _REG_INC(self.reg_wg0)

                m2_half_id = warp_idx >> _cutlass.Int32(2)
                m2_tidx = tidx - (m2_half_id << _cutlass.Int32(7))
                m2_col_half_off = m2_half_id * _cutlass.Int32(64)
                m2_col32_base = m2_half_id << _cutlass.Int32(1)

                m2_st_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                m2_dpt_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                m2_ptdst_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                m2_sdst_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                m2_dv1_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                m2_dk_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)

                m2_sample = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                m2_sub32 = _cute.local_tile(m2_sample, (self.bn_cta, 32), (0, 0))
                m2_atom_t2r = _cute.make_copy_atom(
                    _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x32, pack=_tcgen05.Pack.NONE),
                    _cutlass.Float32,
                )
                m2_tiled_t2r = _tcgen05.make_tmem_copy(m2_atom_t2r, m2_sub32)
                m2_thr_t2r = m2_tiled_t2r.get_slice(m2_tidx)
                m2_c_sub32 = _cute.make_identity_tensor((self.bn_cta, 32))
                m2_tDc = m2_thr_t2r.partition_D(m2_c_sub32)
                m2_row_loc = m2_tDc[0][0]

                # 64 FP32 dV1 acc regs + 32 FP32 tmp + 32 packed bf16x2 dS regs = 128 tensor regs (<< 152 cap!)
                m2_tDr_tmp = _cute.make_rmem_tensor(m2_tDc.shape, _cutlass.Float32)
                m2_ds_pack = _cute.make_rmem_tensor(m2_tDc.shape, _cutlass.Float32)
                m2_acc0 = _cute.make_rmem_tensor(m2_tDc.shape, _cutlass.Float32)
                m2_acc1 = _cute.make_rmem_tensor(m2_tDc.shape, _cutlass.Float32)
                m2_acc0.fill(_cutlass.Float32(0.0))
                m2_acc1.fill(_cutlass.Float32(0.0))

                m2_sP_base = _cutlass.Uint32(sPT.iterator.toint())
                m2_sE_base = m2_sP_base + _cutlass.Uint32(m2_half_id) * _cutlass.Uint32(16384)
                m2_sP_row = m2_sE_base + _cutlass.Uint32(m2_row_loc) * _cutlass.Uint32(128)
                m2_sP_sw = (m2_sP_row >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)

                m2_my_k = my_k_base + m2_row_loc
                m2_scale_l2 = _cutlass.Float32(self.scale_log2e)
                m2_seq_q = _cutlass.Int32(self.seq_len_q)
                m2_seq_k = _cutlass.Int32(self.seq_len_k)
                m2_tCt_st_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                m2_tCt_dpt_2d = tCt_acc_staged[None, None, None, 1][(None, None), 0, 0]

                for m2_idx in _cutlass.range(0, total_iters):
                    if _cutlass.const_expr(self.g_sub == 1):
                        m2_q_step = m2_idx
                        m2_by = g_base
                    else:
                        m2_q_step = m2_idx // _cutlass.Int32(self.g_sub)
                        m2_by = g_base + (m2_idx - m2_q_step * _cutlass.Int32(self.g_sub))
                    m2_qt = _cutlass.Int32(self.num_q_tiles_total - 1) - m2_q_step
                    m2_q_base = m2_qt * _cutlass.Int32(self.bm_tile)
                    m2_q_bh = bz * _cutlass.Int32(self.num_heads) + m2_by

                    # Coalesced SMEM broadcast for sL (-lse) & sD (overlaps dK[idx-1] MMA!)
                    if m2_tidx < _cutlass.Int32(64):
                        m2_qi_l = m2_q_base + m2_col_half_off + m2_tidx
                        m2_nl = _cutlass.Float32(0.0)
                        if m2_qi_l < m2_seq_q:
                            m2_lr = mL[m2_q_bh, m2_qi_l]
                            if m2_lr > _cutlass.Float32(-1.0e30):
                                m2_nl = _cutlass.Float32(0.0) - m2_lr
                        sL[m2_col_half_off + m2_tidx] = m2_nl
                    else:
                        m2_di = m2_tidx - _cutlass.Int32(64)
                        m2_qi_d = m2_q_base + m2_col_half_off + m2_di
                        m2_dv = _cutlass.Float32(0.0)
                        if m2_qi_d < m2_seq_q:
                            m2_dv = mDelta[m2_q_bh, m2_qi_d]
                        sD[m2_col_half_off + m2_di] = m2_dv
                    if m2_half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()

                    # Step A (ZERO-SPILL OVERLAP with dK[idx-1] + dPT[idx]!):
                    # Keep m2_ds_pack 100% DEAD (0 extra regs over 152 cap!).
                    # 1. Wait ST[idx] FIRST (ready during dK0+dK1!), load cols 0..31 -> m2_tDr_tmp[0..31],
                    #    compute 32 pure-arithmetic exp2s IN-PLACE during dK0+dK1 (zero ~{memory} barrier!).
                    # 2. ONLY THEN wait pipe_sdst_done (dK[idx-1] finished reading sP) & flush 4x STS.128!
                    # 3. Load cols 32..63 -> m2_tDr_tmp[0..31], IMMEDIATELY release pipe_st, compute 32
                    #    pure-arithmetic exp2s IN-PLACE & flush 4x STS.128 -> arrive pt_full (0c stall!).
                    pipe_st.consumer_wait(m2_st_cons)

                    m2_needs_mask = _cutlass.Int32(0)
                    if (my_k_base + _cutlass.Int32(self.bn_cta) > m2_seq_k) | (
                        m2_q_base + _cutlass.Int32(self.bm_tile) > m2_seq_q
                    ):
                        m2_needs_mask = _cutlass.Int32(1)
                    if _cutlass.const_expr(self.causal):
                        if my_k_base + _cutlass.Int32(self.bn_cta) > m2_q_base + _cutlass.Int32(self.causal_offset + 1):
                            m2_needs_mask = _cutlass.Int32(1)

                    for m2_c32 in _cutlass.range_constexpr(2):
                        m2_tDt_st = m2_thr_t2r.partition_S(
                            _cute.local_tile(
                                m2_tCt_st_2d, (self.bn_cta, 32), (0, m2_col32_base + _cutlass.Int32(m2_c32))
                            )
                        )
                        _cute.copy(m2_tiled_t2r, m2_tDt_st, m2_tDr_tmp)
                        _cute.arch.fence_view_async_tmem_load()
                        if _cutlass.const_expr(m2_c32 == 1):
                            pipe_st.consumer_release(m2_st_cons)
                            m2_st_cons.advance()

                        m2_c_off = m2_col_half_off + _cutlass.Int32(m2_c32 * 32)
                        if m2_needs_mask == _cutlass.Int32(0):
                            for m2_eg in _cutlass.range_constexpr(4):
                                m2_eb = m2_eg * 8
                                m2_cb = m2_c_off + _cutlass.Int32(m2_eb)
                                m2_tDr_tmp[m2_eb + 0] = _exp2_f32(
                                    _fma_f32(m2_tDr_tmp[m2_eb + 0], m2_scale_l2, sL[m2_cb + _cutlass.Int32(0)])
                                )
                                m2_tDr_tmp[m2_eb + 1] = _exp2_f32(
                                    _fma_f32(m2_tDr_tmp[m2_eb + 1], m2_scale_l2, sL[m2_cb + _cutlass.Int32(1)])
                                )
                                m2_tDr_tmp[m2_eb + 2] = _exp2_f32(
                                    _fma_f32(m2_tDr_tmp[m2_eb + 2], m2_scale_l2, sL[m2_cb + _cutlass.Int32(2)])
                                )
                                m2_tDr_tmp[m2_eb + 3] = _exp2_f32(
                                    _fma_f32(m2_tDr_tmp[m2_eb + 3], m2_scale_l2, sL[m2_cb + _cutlass.Int32(3)])
                                )
                                m2_tDr_tmp[m2_eb + 4] = _exp2_f32(
                                    _fma_f32(m2_tDr_tmp[m2_eb + 4], m2_scale_l2, sL[m2_cb + _cutlass.Int32(4)])
                                )
                                m2_tDr_tmp[m2_eb + 5] = _exp2_f32(
                                    _fma_f32(m2_tDr_tmp[m2_eb + 5], m2_scale_l2, sL[m2_cb + _cutlass.Int32(5)])
                                )
                                m2_tDr_tmp[m2_eb + 6] = _exp2_f32(
                                    _fma_f32(m2_tDr_tmp[m2_eb + 6], m2_scale_l2, sL[m2_cb + _cutlass.Int32(6)])
                                )
                                m2_tDr_tmp[m2_eb + 7] = _exp2_f32(
                                    _fma_f32(m2_tDr_tmp[m2_eb + 7], m2_scale_l2, sL[m2_cb + _cutlass.Int32(7)])
                                )
                        else:
                            m2_k_valid = m2_my_k < m2_seq_k
                            for m2_mg in _cutlass.range_constexpr(8):
                                for m2_mi in _cutlass.range_constexpr(4):
                                    m2_j = m2_mg * 4 + m2_mi
                                    m2_qi = m2_q_base + m2_c_off + _cutlass.Int32(m2_j)
                                    m2_valid = m2_k_valid & (m2_qi < m2_seq_q)
                                    if _cutlass.const_expr(self.causal):
                                        m2_valid = m2_valid & (m2_my_k <= m2_qi + _cutlass.Int32(self.causal_offset))
                                    m2_pvm = _cutlass.Float32(0.0)
                                    if m2_valid:
                                        m2_pvm = _exp2_f32(
                                            _fma_f32(m2_tDr_tmp[m2_j], m2_scale_l2, sL[m2_c_off + _cutlass.Int32(m2_j)])
                                        )
                                    m2_tDr_tmp[m2_j] = m2_pvm

                        if _cutlass.const_expr(m2_c32 == 0):
                            if m2_idx >= _cutlass.Int32(1):
                                pipe_sdst_done.consumer_wait(m2_sdst_cons)
                                pipe_sdst_done.consumer_release(m2_sdst_cons)
                                m2_sdst_cons.advance()

                        for m2_ch in _cutlass.range_constexpr(4):
                            m2_ap = m2_sP_row + ((_cutlass.Uint32(m2_c32 * 4 + m2_ch) ^ m2_sP_sw) * _cutlass.Uint32(16))
                            m2_bm = m2_ch * 8
                            _cvt8_none_sts128(
                                m2_ap,
                                m2_tDr_tmp[m2_bm + 0],
                                m2_tDr_tmp[m2_bm + 1],
                                m2_tDr_tmp[m2_bm + 2],
                                m2_tDr_tmp[m2_bm + 3],
                                m2_tDr_tmp[m2_bm + 4],
                                m2_tDr_tmp[m2_bm + 5],
                                m2_tDr_tmp[m2_bm + 6],
                                m2_tDr_tmp[m2_bm + 7],
                            )
                    _cute.arch.fence_view_async_shared()
                    if m2_half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()
                    if m2_tidx == _cutlass.Int32(0):
                        if is_leader_cta:
                            _mbar_arrive_local_release_cta(pt_full_u32)
                        else:
                            _mbar_arrive_cta0_release(pt_full_u32)

                    # Step B Phase 1 (OVERLAPS dV0[idx]!): load dPT[idx] via 2x Ld32x32b.x32,
                    # release Stage 1 EARLY right after 2nd load (unblocks dV1 with 0c stall!),
                    # read immutable P from sP and pack dS into 32 regs (m2_ds_pack)!
                    pipe_dpt.consumer_wait(m2_dpt_cons)
                    for m2_c32b in _cutlass.range_constexpr(2):
                        m2_tDt_dpt = m2_thr_t2r.partition_S(
                            _cute.local_tile(
                                m2_tCt_dpt_2d, (self.bn_cta, 32), (0, m2_col32_base + _cutlass.Int32(m2_c32b))
                            )
                        )
                        _cute.copy(m2_tiled_t2r, m2_tDt_dpt, m2_tDr_tmp)
                        _cute.arch.fence_view_async_tmem_load()
                        if _cutlass.const_expr(m2_c32b == 1):
                            pipe_dpt.consumer_release(m2_dpt_cons)
                            m2_dpt_cons.advance()

                        m2_dbase = m2_col_half_off + _cutlass.Int32(m2_c32b * 32)
                        for m2_chb in _cutlass.range_constexpr(4):
                            m2_c8b = m2_c32b * 4 + m2_chb
                            m2_p_chunk = m2_sP_row + ((_cutlass.Uint32(m2_c8b) ^ m2_sP_sw) * _cutlass.Uint32(16))
                            m2_bb = m2_chb * 8
                            m2_dl = m2_dbase + _cutlass.Int32(m2_bb)
                            m2_pk = m2_c8b * 4
                            m2_ds_pack[m2_pk + 0] = _ds2_from_spt_pack_f32(
                                m2_p_chunk,
                                m2_tDr_tmp[m2_bb + 0] - sD[m2_dl + _cutlass.Int32(0)],
                                m2_tDr_tmp[m2_bb + 1] - sD[m2_dl + _cutlass.Int32(1)],
                            )
                            m2_ds_pack[m2_pk + 1] = _ds2_from_spt_pack_f32(
                                m2_p_chunk + _cutlass.Uint32(4),
                                m2_tDr_tmp[m2_bb + 2] - sD[m2_dl + _cutlass.Int32(2)],
                                m2_tDr_tmp[m2_bb + 3] - sD[m2_dl + _cutlass.Int32(3)],
                            )
                            m2_ds_pack[m2_pk + 2] = _ds2_from_spt_pack_f32(
                                m2_p_chunk + _cutlass.Uint32(8),
                                m2_tDr_tmp[m2_bb + 4] - sD[m2_dl + _cutlass.Int32(4)],
                                m2_tDr_tmp[m2_bb + 5] - sD[m2_dl + _cutlass.Int32(5)],
                            )
                            m2_ds_pack[m2_pk + 3] = _ds2_from_spt_pack_f32(
                                m2_p_chunk + _cutlass.Uint32(12),
                                m2_tDr_tmp[m2_bb + 6] - sD[m2_dl + _cutlass.Int32(6)],
                                m2_tDr_tmp[m2_bb + 7] - sD[m2_dl + _cutlass.Int32(7)],
                            )

                    # Step B Phase 2 (OVERLAPS ST[idx+1]!): wait sP free from dV0+dV1,
                    # overwrite sP in-place with packed dS (8x STS.128), arrive dst_full!
                    pipe_ptdst_done.consumer_wait(m2_ptdst_cons)
                    pipe_ptdst_done.consumer_release(m2_ptdst_cons)
                    m2_ptdst_cons.advance()
                    for m2_w8 in _cutlass.range_constexpr(8):
                        m2_waddr = m2_sP_row + ((_cutlass.Uint32(m2_w8) ^ m2_sP_sw) * _cutlass.Uint32(16))
                        m2_wb = m2_w8 * 4
                        _st_shared_v4_f32(
                            m2_waddr,
                            m2_ds_pack[m2_wb + 0],
                            m2_ds_pack[m2_wb + 1],
                            m2_ds_pack[m2_wb + 2],
                            m2_ds_pack[m2_wb + 3],
                        )
                    _cute.arch.fence_view_async_shared()
                    if m2_half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()
                    if m2_tidx == _cutlass.Int32(0):
                        if is_leader_cta:
                            _mbar_arrive_local_release_cta(dst_full_u32)
                        else:
                            _mbar_arrive_cta0_release(dst_full_u32)

                    # Step C (OVERLAPS ST[idx+1]!): drain split 64-col half of dV1 from Stage 1
                    # via 2x Ld32x32b.x32 (WG0 cols 128..191, WG1 cols 192..255) & release Stage 1!
                    pipe_dv1.consumer_wait(m2_dv1_cons)
                    for m2_v32 in _cutlass.range_constexpr(2):
                        m2_tDt_v = m2_thr_t2r.partition_S(
                            _cute.local_tile(
                                m2_tCt_dpt_2d, (self.bn_cta, 32), (0, m2_col32_base + _cutlass.Int32(m2_v32))
                            )
                        )
                        _cute.copy(m2_tiled_t2r, m2_tDt_v, m2_tDr_tmp)
                        _cute.arch.fence_view_async_tmem_load()
                        if _cutlass.const_expr(m2_v32 == 1):
                            pipe_dv1.consumer_release(m2_dv1_cons)
                            m2_dv1_cons.advance()
                        if _cutlass.const_expr(m2_v32 == 0):
                            for m2_jg0 in _cutlass.range_constexpr(8):
                                m2_jb0 = m2_jg0 * 4
                                m2_acc0[m2_jb0 + 0] = m2_acc0[m2_jb0 + 0] + m2_tDr_tmp[m2_jb0 + 0]
                                m2_acc0[m2_jb0 + 1] = m2_acc0[m2_jb0 + 1] + m2_tDr_tmp[m2_jb0 + 1]
                                m2_acc0[m2_jb0 + 2] = m2_acc0[m2_jb0 + 2] + m2_tDr_tmp[m2_jb0 + 2]
                                m2_acc0[m2_jb0 + 3] = m2_acc0[m2_jb0 + 3] + m2_tDr_tmp[m2_jb0 + 3]
                        else:
                            for m2_jg1 in _cutlass.range_constexpr(8):
                                m2_jb1 = m2_jg1 * 4
                                m2_acc1[m2_jb1 + 0] = m2_acc1[m2_jb1 + 0] + m2_tDr_tmp[m2_jb1 + 0]
                                m2_acc1[m2_jb1 + 1] = m2_acc1[m2_jb1 + 1] + m2_tDr_tmp[m2_jb1 + 1]
                                m2_acc1[m2_jb1 + 2] = m2_acc1[m2_jb1 + 2] + m2_tDr_tmp[m2_jb1 + 2]
                                m2_acc1[m2_jb1 + 3] = m2_acc1[m2_jb1 + 3] + m2_tDr_tmp[m2_jb1 + 3]

                # Wait for final dK MMA to finish reading sP before reusing sP for epilogue!
                if total_iters > _cutlass.Int32(0):
                    pipe_sdst_done.consumer_wait(m2_sdst_cons)
                    pipe_sdst_done.consumer_release(m2_sdst_cons)
                    m2_sdst_cons.advance()

                # ---- Parallel Epilogue 1: WG0 dV[:, 128:192] (sP[0:16K]) || WG1 dV[:, 192:256] (sP[16:32K]) ----
                m2_r_local = m2_tidx >> _cutlass.Int32(3)
                m2_c8_vec = m2_tidx & _cutlass.Int32(7)
                m2_c8_vec_u32 = _cutlass.Uint32(m2_c8_vec)
                m2_c8_col_off = m2_c8_vec * _cutlass.Int32(8)
                m2_my_cnt = _cutlass.Int32(self.seq_len_k) - my_k_base
                if m2_my_cnt < _cutlass.Int32(0):
                    m2_my_cnt = _cutlass.Int32(0)
                if m2_my_cnt > _cutlass.Int32(self.bn_cta):
                    m2_my_cnt = _cutlass.Int32(self.bn_cta)

                if _cutlass.const_expr(self.use_atomic):
                    m2_mdV_base = _cutlass.Int64(mdV.iterator.toint()) + _cutlass.Int64(self.batch) * _cutlass.Int64(
                        self.seq_len_k
                    ) * _cutlass.Int64(self.num_kv_heads) * _cutlass.Int64(self.dk) * _cutlass.Int64(4)
                else:
                    m2_mdV_base = _cutlass.Int64(mdV.iterator.toint())
                if _cutlass.const_expr(self.is_bshd):
                    m2_v_head_base = (
                        _cutlass.Int64(bz) * _cutlass.Int64(self.seq_len_k) * _cutlass.Int64(self.num_kv_heads)
                        + _cutlass.Int64(kv_head)
                    ) * _cutlass.Int64(self.dv)
                    m2_v_row_stride = _cutlass.Int64(self.num_kv_heads) * _cutlass.Int64(self.dv)
                else:
                    m2_v_head_base = _cutlass.Int64(kv_bh) * _cutlass.Int64(self.seq_len_k) * _cutlass.Int64(self.dv)
                    m2_v_row_stride = _cutlass.Int64(self.dv)

                if _cutlass.const_expr(not self.use_atomic):
                    for m2_ev0 in _cutlass.range_constexpr(4):
                        m2_eb0 = m2_ev0 * 8
                        _cvt8_none_sts128(
                            m2_sP_row + ((_cutlass.Uint32(m2_ev0) ^ m2_sP_sw) * _cutlass.Uint32(16)),
                            m2_acc0[m2_eb0 + 0],
                            m2_acc0[m2_eb0 + 1],
                            m2_acc0[m2_eb0 + 2],
                            m2_acc0[m2_eb0 + 3],
                            m2_acc0[m2_eb0 + 4],
                            m2_acc0[m2_eb0 + 5],
                            m2_acc0[m2_eb0 + 6],
                            m2_acc0[m2_eb0 + 7],
                        )
                        _cvt8_none_sts128(
                            m2_sP_row + ((_cutlass.Uint32(4 + m2_ev0) ^ m2_sP_sw) * _cutlass.Uint32(16)),
                            m2_acc1[m2_eb0 + 0],
                            m2_acc1[m2_eb0 + 1],
                            m2_acc1[m2_eb0 + 2],
                            m2_acc1[m2_eb0 + 3],
                            m2_acc1[m2_eb0 + 4],
                            m2_acc1[m2_eb0 + 5],
                            m2_acc1[m2_eb0 + 6],
                            m2_acc1[m2_eb0 + 7],
                        )
                    if m2_half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()
                    m2_g_col_v = _cutlass.Int64(128) + _cutlass.Int64(m2_col_half_off) + _cutlass.Int64(m2_c8_col_off)
                    for m2_rb_v in _cutlass.range_constexpr(8):
                        m2_r_v = _cutlass.Int32(m2_rb_v * 16) + m2_r_local
                        if m2_r_v < m2_my_cnt:
                            m2_sw_v = m2_c8_vec_u32 ^ (_cutlass.Uint32(m2_r_v) & _cutlass.Uint32(7))
                            m2_sa_v = (
                                m2_sE_base
                                + _cutlass.Uint32(m2_r_v) * _cutlass.Uint32(128)
                                + m2_sw_v * _cutlass.Uint32(16)
                            )
                            m2_ga_v = m2_mdV_base + (
                                m2_v_head_base + _cutlass.Int64(my_k_base + m2_r_v) * m2_v_row_stride + m2_g_col_v
                            ) * _cutlass.Int64(2)
                            _lds128_stg128(m2_sa_v, m2_ga_v)
                    if m2_half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()
                else:
                    if total_iters > _cutlass.Int32(0):
                        m2_c4_off_v = _cutlass.Int64(m2_c8_vec * _cutlass.Int32(4))
                        for m2_sp_v in _cutlass.range_constexpr(2):
                            for m2_v4 in _cutlass.range_constexpr(8):
                                m2_b4 = m2_v4 * 4
                                m2_p4 = m2_sP_row + ((_cutlass.Uint32(m2_v4) ^ m2_sP_sw) * _cutlass.Uint32(16))
                                if _cutlass.const_expr(m2_sp_v == 0):
                                    _st_shared_v4_f32(
                                        m2_p4,
                                        m2_acc0[m2_b4 + 0],
                                        m2_acc0[m2_b4 + 1],
                                        m2_acc0[m2_b4 + 2],
                                        m2_acc0[m2_b4 + 3],
                                    )
                                else:
                                    _st_shared_v4_f32(
                                        m2_p4,
                                        m2_acc1[m2_b4 + 0],
                                        m2_acc1[m2_b4 + 1],
                                        m2_acc1[m2_b4 + 2],
                                        m2_acc1[m2_b4 + 3],
                                    )
                            if m2_half_id == _cutlass.Int32(0):
                                wg0_bar.arrive_and_wait()
                            else:
                                wg1_bar.arrive_and_wait()
                            m2_gc_va = _cutlass.Int64(128 + m2_sp_v * 32) + _cutlass.Int64(m2_col_half_off) + m2_c4_off_v
                            for m2_rb_va in _cutlass.range_constexpr(8):
                                m2_r_va = _cutlass.Int32(m2_rb_va * 16) + m2_r_local
                                if m2_r_va < m2_my_cnt:
                                    m2_sw_va = m2_c8_vec_u32 ^ (_cutlass.Uint32(m2_r_va) & _cutlass.Uint32(7))
                                    m2_sa_va = (
                                        m2_sE_base
                                        + _cutlass.Uint32(m2_r_va) * _cutlass.Uint32(128)
                                        + m2_sw_va * _cutlass.Uint32(16)
                                    )
                                    m2_ga_va = m2_mdV_base + (
                                        m2_v_head_base + _cutlass.Int64(my_k_base + m2_r_va) * m2_v_row_stride + m2_gc_va
                                    ) * _cutlass.Int64(4)
                                    _lds128_redg128_f32(m2_sa_va, m2_ga_va)
                            if m2_half_id == _cutlass.Int32(0):
                                wg0_bar.arrive_and_wait()
                            else:
                                wg1_bar.arrive_and_wait()

                # Signal WG2 (count=2: WG0 + WG1) that sP is free for dV0 epilogue, then wait for WG2!
                if m2_tidx == _cutlass.Int32(0):
                    _mbar_arrive_local_release_cta(epi0_u32)
                _mw_dkv_epi_dk(epi1_u32, _cutlass.Uint32(0))

                # ---- Parallel Epilogue 2: WG0 stores dK[0:64, 128:192] || WG1 stores dK[64:128, 192:256] ----
                m2_mdK_base = _cutlass.Int64(mdK.iterator.toint())
                if _cutlass.const_expr(self.is_bshd):
                    m2_k_head_base = (
                        _cutlass.Int64(bz) * _cutlass.Int64(self.seq_len_k) * _cutlass.Int64(self.num_kv_heads)
                        + _cutlass.Int64(kv_head)
                    ) * _cutlass.Int64(self.dk)
                    m2_k_row_stride = _cutlass.Int64(self.num_kv_heads) * _cutlass.Int64(self.dk)
                else:
                    m2_k_head_base = _cutlass.Int64(kv_bh) * _cutlass.Int64(self.seq_len_k) * _cutlass.Int64(self.dk)
                    m2_k_row_stride = _cutlass.Int64(self.dk)

                m2_scale_f = _cutlass.Float32(self.scale_f)
                if total_iters == _cutlass.Int32(0):
                    if _cutlass.const_expr(not self.use_atomic):
                        for m2_dh_z in _cutlass.range_constexpr(self.num_dk_halves):
                            m2_vc_z = self.dk_valid_half0 if m2_dh_z == 0 else self.dk_valid_half1
                            if (m2_half_id == _cutlass.Int32(0)) | _cutlass.const_expr(m2_vc_z > 64):
                                m2_gc_z = (
                                    _cutlass.Int64(m2_dh_z * 128)
                                    + _cutlass.Int64(m2_col_half_off)
                                    + _cutlass.Int64(m2_c8_col_off)
                                )
                                for m2_rb_z in _cutlass.range_constexpr(8):
                                    m2_r_z = _cutlass.Int32(m2_rb_z * 16) + m2_r_local
                                    if m2_r_z < m2_my_cnt:
                                        _stg128_zero(
                                            m2_mdK_base
                                            + (
                                                m2_k_head_base
                                                + _cutlass.Int64(my_k_base + m2_r_z) * m2_k_row_stride
                                                + m2_gc_z
                                            )
                                            * _cutlass.Int64(2)
                                        )
                else:
                    pipe_dk.consumer_wait(m2_dk_cons)
                    if _cutlass.const_expr(not self.use_atomic):
                        for m2_dh in _cutlass.range_constexpr(self.num_dk_halves):
                            m2_tCt_dk_2d = tCt_acc_staged[None, None, None, _cutlass.Int32(2 + m2_dh)][
                                (None, None), 0, 0
                            ]
                            m2_vc_k = self.dk_valid_half0 if m2_dh == 0 else self.dk_valid_half1
                            if (m2_half_id == _cutlass.Int32(0)) | _cutlass.const_expr(m2_vc_k > 64):
                                for m2_k32 in _cutlass.range_constexpr(2):
                                    m2_tDt_dk = m2_thr_t2r.partition_S(
                                        _cute.local_tile(
                                            m2_tCt_dk_2d,
                                            (self.bn_cta, 32),
                                            (0, m2_col32_base + _cutlass.Int32(m2_k32)),
                                        )
                                    )
                                    _cute.copy(m2_tiled_t2r, m2_tDt_dk, m2_tDr_tmp)
                                    _cute.arch.fence_view_async_tmem_load()
                                    for m2_ek8 in _cutlass.range_constexpr(4):
                                        m2_ec8 = m2_k32 * 4 + m2_ek8
                                        m2_eaddr = m2_sP_row + (
                                            (_cutlass.Uint32(m2_ec8) ^ m2_sP_sw) * _cutlass.Uint32(16)
                                        )
                                        m2_eb = m2_ek8 * 8
                                        _cvt8_none_sts128(
                                            m2_eaddr,
                                            m2_tDr_tmp[m2_eb + 0] * m2_scale_f,
                                            m2_tDr_tmp[m2_eb + 1] * m2_scale_f,
                                            m2_tDr_tmp[m2_eb + 2] * m2_scale_f,
                                            m2_tDr_tmp[m2_eb + 3] * m2_scale_f,
                                            m2_tDr_tmp[m2_eb + 4] * m2_scale_f,
                                            m2_tDr_tmp[m2_eb + 5] * m2_scale_f,
                                            m2_tDr_tmp[m2_eb + 6] * m2_scale_f,
                                            m2_tDr_tmp[m2_eb + 7] * m2_scale_f,
                                        )
                                if m2_half_id == _cutlass.Int32(0):
                                    wg0_bar.arrive_and_wait()
                                else:
                                    wg1_bar.arrive_and_wait()
                                m2_gc_k = (
                                    _cutlass.Int64(m2_dh * 128)
                                    + _cutlass.Int64(m2_col_half_off)
                                    + _cutlass.Int64(m2_c8_col_off)
                                )
                                for m2_rb_k in _cutlass.range_constexpr(8):
                                    m2_r_k = _cutlass.Int32(m2_rb_k * 16) + m2_r_local
                                    if m2_r_k < m2_my_cnt:
                                        m2_sw_k = m2_c8_vec_u32 ^ (_cutlass.Uint32(m2_r_k) & _cutlass.Uint32(7))
                                        m2_sa_k = (
                                            m2_sE_base
                                            + _cutlass.Uint32(m2_r_k) * _cutlass.Uint32(128)
                                            + m2_sw_k * _cutlass.Uint32(16)
                                        )
                                        m2_ga_k = m2_mdK_base + (
                                            m2_k_head_base
                                            + _cutlass.Int64(my_k_base + m2_r_k) * m2_k_row_stride
                                            + m2_gc_k
                                        ) * _cutlass.Int64(2)
                                        _lds128_stg128(m2_sa_k, m2_ga_k)
                                if m2_half_id == _cutlass.Int32(0):
                                    wg0_bar.arrive_and_wait()
                                else:
                                    wg1_bar.arrive_and_wait()
                    else:
                        m2_c4_off_k = _cutlass.Int64(m2_c8_vec * _cutlass.Int32(4))
                        for m2_dh_a in _cutlass.range_constexpr(self.num_dk_halves):
                            m2_tCt_dk_2da = tCt_acc_staged[None, None, None, _cutlass.Int32(2 + m2_dh_a)][
                                (None, None), 0, 0
                            ]
                            m2_vc_ka = self.dk_valid_half0 if m2_dh_a == 0 else self.dk_valid_half1
                            if (m2_half_id == _cutlass.Int32(0)) | _cutlass.const_expr(m2_vc_ka > 64):
                                for m2_s32 in _cutlass.range_constexpr(2):
                                    m2_tDt_dka = m2_thr_t2r.partition_S(
                                        _cute.local_tile(
                                            m2_tCt_dk_2da,
                                            (self.bn_cta, 32),
                                            (0, m2_col32_base + _cutlass.Int32(m2_s32)),
                                        )
                                    )
                                    _cute.copy(m2_tiled_t2r, m2_tDt_dka, m2_tDr_tmp)
                                    _cute.arch.fence_view_async_tmem_load()
                                    for m2_kv4 in _cutlass.range_constexpr(8):
                                        m2_ka4 = m2_sP_row + ((_cutlass.Uint32(m2_kv4) ^ m2_sP_sw) * _cutlass.Uint32(16))
                                        m2_kb4 = m2_kv4 * 4
                                        _st_shared_v4_f32(
                                            m2_ka4,
                                            m2_tDr_tmp[m2_kb4 + 0] * m2_scale_f,
                                            m2_tDr_tmp[m2_kb4 + 1] * m2_scale_f,
                                            m2_tDr_tmp[m2_kb4 + 2] * m2_scale_f,
                                            m2_tDr_tmp[m2_kb4 + 3] * m2_scale_f,
                                        )
                                    if m2_half_id == _cutlass.Int32(0):
                                        wg0_bar.arrive_and_wait()
                                    else:
                                        wg1_bar.arrive_and_wait()
                                    m2_gc_ka = (
                                        _cutlass.Int64(m2_dh_a * 128 + m2_s32 * 32)
                                        + _cutlass.Int64(m2_col_half_off)
                                        + m2_c4_off_k
                                    )
                                    for m2_rb_ka in _cutlass.range_constexpr(8):
                                        m2_r_ka = _cutlass.Int32(m2_rb_ka * 16) + m2_r_local
                                        if m2_r_ka < m2_my_cnt:
                                            m2_sw_ka = m2_c8_vec_u32 ^ (_cutlass.Uint32(m2_r_ka) & _cutlass.Uint32(7))
                                            m2_sa_ka = (
                                                m2_sE_base
                                                + _cutlass.Uint32(m2_r_ka) * _cutlass.Uint32(128)
                                                + m2_sw_ka * _cutlass.Uint32(16)
                                            )
                                            m2_ga_ka = m2_mdK_base + (
                                                m2_k_head_base
                                                + _cutlass.Int64(my_k_base + m2_r_ka) * m2_k_row_stride
                                                + m2_gc_ka
                                            ) * _cutlass.Int64(4)
                                            _lds128_redg128_f32(m2_sa_ka, m2_ga_ka)
                                    if m2_half_id == _cutlass.Int32(0):
                                        wg0_bar.arrive_and_wait()
                                    else:
                                        wg1_bar.arrive_and_wait()
                    pipe_dk.consumer_release(m2_dk_cons)
                    m2_dk_cons.advance()

            else:
                # ---- Mode 2 (DV > 128 — D=256): WG2 = dV0[:, 0:128] Zero-Spill Reg Accumulator + Epilogue ----
                if _cutlass.const_expr(self.num_dv_wgs == 2):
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

                    w2_tCt_dv0_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                    for _w2_idx in _cutlass.range(0, total_iters):
                        pipe_dv.consumer_wait(w2_dv_cons)
                        for w2_v16 in _cutlass.range_constexpr(8):
                            w2_tDt_v = w2_thr_t2r.partition_S(
                                _cute.local_tile(w2_tCt_dv0_2d, (self.bn_cta, 16), (0, w2_v16))
                            )
                            _cute.copy(w2_tiled_t2r, w2_tDt_v, w2_tDr_dv)
                            _cute.arch.fence_view_async_tmem_load()
                            if _cutlass.const_expr(w2_v16 == 7):
                                pipe_dv.consumer_release(w2_dv_cons)
                                w2_dv_cons.advance()
                            if _cutlass.const_expr(w2_v16 == 0):
                                for w2_jg in _cutlass.range_constexpr(4):
                                    w2_jb = w2_jg * 4
                                    w2_acc0[w2_jb + 0] = w2_acc0[w2_jb + 0] + w2_tDr_dv[w2_jb + 0]
                                    w2_acc0[w2_jb + 1] = w2_acc0[w2_jb + 1] + w2_tDr_dv[w2_jb + 1]
                                    w2_acc0[w2_jb + 2] = w2_acc0[w2_jb + 2] + w2_tDr_dv[w2_jb + 2]
                                    w2_acc0[w2_jb + 3] = w2_acc0[w2_jb + 3] + w2_tDr_dv[w2_jb + 3]
                            elif _cutlass.const_expr(w2_v16 == 1):
                                for w2_jg in _cutlass.range_constexpr(4):
                                    w2_jb = w2_jg * 4
                                    w2_acc1[w2_jb + 0] = w2_acc1[w2_jb + 0] + w2_tDr_dv[w2_jb + 0]
                                    w2_acc1[w2_jb + 1] = w2_acc1[w2_jb + 1] + w2_tDr_dv[w2_jb + 1]
                                    w2_acc1[w2_jb + 2] = w2_acc1[w2_jb + 2] + w2_tDr_dv[w2_jb + 2]
                                    w2_acc1[w2_jb + 3] = w2_acc1[w2_jb + 3] + w2_tDr_dv[w2_jb + 3]
                            elif _cutlass.const_expr(w2_v16 == 2):
                                for w2_jg in _cutlass.range_constexpr(4):
                                    w2_jb = w2_jg * 4
                                    w2_acc2[w2_jb + 0] = w2_acc2[w2_jb + 0] + w2_tDr_dv[w2_jb + 0]
                                    w2_acc2[w2_jb + 1] = w2_acc2[w2_jb + 1] + w2_tDr_dv[w2_jb + 1]
                                    w2_acc2[w2_jb + 2] = w2_acc2[w2_jb + 2] + w2_tDr_dv[w2_jb + 2]
                                    w2_acc2[w2_jb + 3] = w2_acc2[w2_jb + 3] + w2_tDr_dv[w2_jb + 3]
                            elif _cutlass.const_expr(w2_v16 == 3):
                                for w2_jg in _cutlass.range_constexpr(4):
                                    w2_jb = w2_jg * 4
                                    w2_acc3[w2_jb + 0] = w2_acc3[w2_jb + 0] + w2_tDr_dv[w2_jb + 0]
                                    w2_acc3[w2_jb + 1] = w2_acc3[w2_jb + 1] + w2_tDr_dv[w2_jb + 1]
                                    w2_acc3[w2_jb + 2] = w2_acc3[w2_jb + 2] + w2_tDr_dv[w2_jb + 2]
                                    w2_acc3[w2_jb + 3] = w2_acc3[w2_jb + 3] + w2_tDr_dv[w2_jb + 3]
                            elif _cutlass.const_expr(w2_v16 == 4):
                                for w2_jg in _cutlass.range_constexpr(4):
                                    w2_jb = w2_jg * 4
                                    w2_acc4[w2_jb + 0] = w2_acc4[w2_jb + 0] + w2_tDr_dv[w2_jb + 0]
                                    w2_acc4[w2_jb + 1] = w2_acc4[w2_jb + 1] + w2_tDr_dv[w2_jb + 1]
                                    w2_acc4[w2_jb + 2] = w2_acc4[w2_jb + 2] + w2_tDr_dv[w2_jb + 2]
                                    w2_acc4[w2_jb + 3] = w2_acc4[w2_jb + 3] + w2_tDr_dv[w2_jb + 3]
                            elif _cutlass.const_expr(w2_v16 == 5):
                                for w2_jg in _cutlass.range_constexpr(4):
                                    w2_jb = w2_jg * 4
                                    w2_acc5[w2_jb + 0] = w2_acc5[w2_jb + 0] + w2_tDr_dv[w2_jb + 0]
                                    w2_acc5[w2_jb + 1] = w2_acc5[w2_jb + 1] + w2_tDr_dv[w2_jb + 1]
                                    w2_acc5[w2_jb + 2] = w2_acc5[w2_jb + 2] + w2_tDr_dv[w2_jb + 2]
                                    w2_acc5[w2_jb + 3] = w2_acc5[w2_jb + 3] + w2_tDr_dv[w2_jb + 3]
                            elif _cutlass.const_expr(w2_v16 == 6):
                                for w2_jg in _cutlass.range_constexpr(4):
                                    w2_jb = w2_jg * 4
                                    w2_acc6[w2_jb + 0] = w2_acc6[w2_jb + 0] + w2_tDr_dv[w2_jb + 0]
                                    w2_acc6[w2_jb + 1] = w2_acc6[w2_jb + 1] + w2_tDr_dv[w2_jb + 1]
                                    w2_acc6[w2_jb + 2] = w2_acc6[w2_jb + 2] + w2_tDr_dv[w2_jb + 2]
                                    w2_acc6[w2_jb + 3] = w2_acc6[w2_jb + 3] + w2_tDr_dv[w2_jb + 3]
                            else:
                                for w2_jg in _cutlass.range_constexpr(4):
                                    w2_jb = w2_jg * 4
                                    w2_acc7[w2_jb + 0] = w2_acc7[w2_jb + 0] + w2_tDr_dv[w2_jb + 0]
                                    w2_acc7[w2_jb + 1] = w2_acc7[w2_jb + 1] + w2_tDr_dv[w2_jb + 1]
                                    w2_acc7[w2_jb + 2] = w2_acc7[w2_jb + 2] + w2_tDr_dv[w2_jb + 2]
                                    w2_acc7[w2_jb + 3] = w2_acc7[w2_jb + 3] + w2_tDr_dv[w2_jb + 3]

                    _mw_dkv_epi_dv2(epi0_u32, _cutlass.Uint32(0))

                    w2_sE_base = _cutlass.Uint32(sPT.iterator.toint())
                    w2_sE_row = w2_sE_base + _cutlass.Uint32(w2_row_loc) * _cutlass.Uint32(128)
                    w2_sE_sw = (w2_sE_row >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)

                    w2_r_local = w2_tidx >> _cutlass.Int32(3)
                    w2_c8_vec = w2_tidx & _cutlass.Int32(7)
                    w2_c8_vec_u32 = _cutlass.Uint32(w2_c8_vec)
                    w2_c8_col_off = w2_c8_vec * _cutlass.Int32(8)
                    w2_my_cnt = _cutlass.Int32(self.seq_len_k) - my_k_base
                    if w2_my_cnt < _cutlass.Int32(0):
                        w2_my_cnt = _cutlass.Int32(0)
                    if w2_my_cnt > _cutlass.Int32(self.bn_cta):
                        w2_my_cnt = _cutlass.Int32(self.bn_cta)

                    if _cutlass.const_expr(self.use_atomic):
                        w2_mdV_base = _cutlass.Int64(mdV.iterator.toint()) + _cutlass.Int64(self.batch) * _cutlass.Int64(
                            self.seq_len_k
                        ) * _cutlass.Int64(self.num_kv_heads) * _cutlass.Int64(self.dk) * _cutlass.Int64(4)
                    else:
                        w2_mdV_base = _cutlass.Int64(mdV.iterator.toint())
                    if _cutlass.const_expr(self.is_bshd):
                        w2_v_head_base = (
                            _cutlass.Int64(bz) * _cutlass.Int64(self.seq_len_k) * _cutlass.Int64(self.num_kv_heads)
                            + _cutlass.Int64(kv_head)
                        ) * _cutlass.Int64(self.dv)
                        w2_v_row_stride = _cutlass.Int64(self.num_kv_heads) * _cutlass.Int64(self.dv)
                    else:
                        w2_v_head_base = _cutlass.Int64(kv_bh) * _cutlass.Int64(self.seq_len_k) * _cutlass.Int64(self.dv)
                        w2_v_row_stride = _cutlass.Int64(self.dv)

                    if _cutlass.const_expr(not self.use_atomic):
                        # Sub-tile 2: cols 128..191 (w2_acc0..w2_acc3)
                        for w2_e0 in _cutlass.range_constexpr(2):
                            w2_b0 = w2_e0 * 8
                            _cvt8_none_sts128(
                                w2_sE_row + ((_cutlass.Uint32(0 + w2_e0) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                                w2_acc0[w2_b0 + 0],
                                w2_acc0[w2_b0 + 1],
                                w2_acc0[w2_b0 + 2],
                                w2_acc0[w2_b0 + 3],
                                w2_acc0[w2_b0 + 4],
                                w2_acc0[w2_b0 + 5],
                                w2_acc0[w2_b0 + 6],
                                w2_acc0[w2_b0 + 7],
                            )
                            _cvt8_none_sts128(
                                w2_sE_row + ((_cutlass.Uint32(2 + w2_e0) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                                w2_acc1[w2_b0 + 0],
                                w2_acc1[w2_b0 + 1],
                                w2_acc1[w2_b0 + 2],
                                w2_acc1[w2_b0 + 3],
                                w2_acc1[w2_b0 + 4],
                                w2_acc1[w2_b0 + 5],
                                w2_acc1[w2_b0 + 6],
                                w2_acc1[w2_b0 + 7],
                            )
                            _cvt8_none_sts128(
                                w2_sE_row + ((_cutlass.Uint32(4 + w2_e0) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                                w2_acc2[w2_b0 + 0],
                                w2_acc2[w2_b0 + 1],
                                w2_acc2[w2_b0 + 2],
                                w2_acc2[w2_b0 + 3],
                                w2_acc2[w2_b0 + 4],
                                w2_acc2[w2_b0 + 5],
                                w2_acc2[w2_b0 + 6],
                                w2_acc2[w2_b0 + 7],
                            )
                            _cvt8_none_sts128(
                                w2_sE_row + ((_cutlass.Uint32(6 + w2_e0) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                                w2_acc3[w2_b0 + 0],
                                w2_acc3[w2_b0 + 1],
                                w2_acc3[w2_b0 + 2],
                                w2_acc3[w2_b0 + 3],
                                w2_acc3[w2_b0 + 4],
                                w2_acc3[w2_b0 + 5],
                                w2_acc3[w2_b0 + 6],
                                w2_acc3[w2_b0 + 7],
                            )
                        wg2_bar.arrive_and_wait()
                        w2_g_col2 = _cutlass.Int64(w2_c8_col_off)
                        for w2_rb2 in _cutlass.range_constexpr(8):
                            w2_r2 = _cutlass.Int32(w2_rb2 * 16) + w2_r_local
                            if w2_r2 < w2_my_cnt:
                                w2_sw2 = w2_c8_vec_u32 ^ (_cutlass.Uint32(w2_r2) & _cutlass.Uint32(7))
                                w2_sa2 = (
                                    w2_sE_base
                                    + _cutlass.Uint32(w2_r2) * _cutlass.Uint32(128)
                                    + w2_sw2 * _cutlass.Uint32(16)
                                )
                                w2_ga2 = w2_mdV_base + (
                                    w2_v_head_base + _cutlass.Int64(my_k_base + w2_r2) * w2_v_row_stride + w2_g_col2
                                ) * _cutlass.Int64(2)
                                _lds128_stg128(w2_sa2, w2_ga2)
                        wg2_bar.arrive_and_wait()

                        # Sub-tile 3: cols 192..255 (w2_acc4..w2_acc7)
                        for w2_e1 in _cutlass.range_constexpr(2):
                            w2_b1 = w2_e1 * 8
                            _cvt8_none_sts128(
                                w2_sE_row + ((_cutlass.Uint32(0 + w2_e1) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                                w2_acc4[w2_b1 + 0],
                                w2_acc4[w2_b1 + 1],
                                w2_acc4[w2_b1 + 2],
                                w2_acc4[w2_b1 + 3],
                                w2_acc4[w2_b1 + 4],
                                w2_acc4[w2_b1 + 5],
                                w2_acc4[w2_b1 + 6],
                                w2_acc4[w2_b1 + 7],
                            )
                            _cvt8_none_sts128(
                                w2_sE_row + ((_cutlass.Uint32(2 + w2_e1) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                                w2_acc5[w2_b1 + 0],
                                w2_acc5[w2_b1 + 1],
                                w2_acc5[w2_b1 + 2],
                                w2_acc5[w2_b1 + 3],
                                w2_acc5[w2_b1 + 4],
                                w2_acc5[w2_b1 + 5],
                                w2_acc5[w2_b1 + 6],
                                w2_acc5[w2_b1 + 7],
                            )
                            _cvt8_none_sts128(
                                w2_sE_row + ((_cutlass.Uint32(4 + w2_e1) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                                w2_acc6[w2_b1 + 0],
                                w2_acc6[w2_b1 + 1],
                                w2_acc6[w2_b1 + 2],
                                w2_acc6[w2_b1 + 3],
                                w2_acc6[w2_b1 + 4],
                                w2_acc6[w2_b1 + 5],
                                w2_acc6[w2_b1 + 6],
                                w2_acc6[w2_b1 + 7],
                            )
                            _cvt8_none_sts128(
                                w2_sE_row + ((_cutlass.Uint32(6 + w2_e1) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                                w2_acc7[w2_b1 + 0],
                                w2_acc7[w2_b1 + 1],
                                w2_acc7[w2_b1 + 2],
                                w2_acc7[w2_b1 + 3],
                                w2_acc7[w2_b1 + 4],
                                w2_acc7[w2_b1 + 5],
                                w2_acc7[w2_b1 + 6],
                                w2_acc7[w2_b1 + 7],
                            )
                        wg2_bar.arrive_and_wait()
                        w2_g_col3 = _cutlass.Int64(64) + _cutlass.Int64(w2_c8_col_off)
                        for w2_rb3 in _cutlass.range_constexpr(8):
                            w2_r3 = _cutlass.Int32(w2_rb3 * 16) + w2_r_local
                            if w2_r3 < w2_my_cnt:
                                w2_sw3 = w2_c8_vec_u32 ^ (_cutlass.Uint32(w2_r3) & _cutlass.Uint32(7))
                                w2_sa3 = (
                                    w2_sE_base
                                    + _cutlass.Uint32(w2_r3) * _cutlass.Uint32(128)
                                    + w2_sw3 * _cutlass.Uint32(16)
                                )
                                w2_ga3 = w2_mdV_base + (
                                    w2_v_head_base + _cutlass.Int64(my_k_base + w2_r3) * w2_v_row_stride + w2_g_col3
                                ) * _cutlass.Int64(2)
                                _lds128_stg128(w2_sa3, w2_ga3)
                        wg2_bar.arrive_and_wait()
                    else:
                        if total_iters > _cutlass.Int32(0):
                            w2_c4_off = _cutlass.Int64(w2_c8_vec * _cutlass.Int32(4))
                            for w2_sp in _cutlass.range_constexpr(4):
                                for w2_v4 in _cutlass.range_constexpr(4):
                                    w2_b4 = w2_v4 * 4
                                    w2_p_lo = w2_sE_row + ((_cutlass.Uint32(w2_v4) ^ w2_sE_sw) * _cutlass.Uint32(16))
                                    w2_p_hi = w2_sE_row + ((_cutlass.Uint32(4 + w2_v4) ^ w2_sE_sw) * _cutlass.Uint32(16))
                                    if _cutlass.const_expr(w2_sp == 0):
                                        _st_shared_v4_f32(
                                            w2_p_lo,
                                            w2_acc0[w2_b4 + 0],
                                            w2_acc0[w2_b4 + 1],
                                            w2_acc0[w2_b4 + 2],
                                            w2_acc0[w2_b4 + 3],
                                        )
                                        _st_shared_v4_f32(
                                            w2_p_hi,
                                            w2_acc1[w2_b4 + 0],
                                            w2_acc1[w2_b4 + 1],
                                            w2_acc1[w2_b4 + 2],
                                            w2_acc1[w2_b4 + 3],
                                        )
                                    elif _cutlass.const_expr(w2_sp == 1):
                                        _st_shared_v4_f32(
                                            w2_p_lo,
                                            w2_acc2[w2_b4 + 0],
                                            w2_acc2[w2_b4 + 1],
                                            w2_acc2[w2_b4 + 2],
                                            w2_acc2[w2_b4 + 3],
                                        )
                                        _st_shared_v4_f32(
                                            w2_p_hi,
                                            w2_acc3[w2_b4 + 0],
                                            w2_acc3[w2_b4 + 1],
                                            w2_acc3[w2_b4 + 2],
                                            w2_acc3[w2_b4 + 3],
                                        )
                                    elif _cutlass.const_expr(w2_sp == 2):
                                        _st_shared_v4_f32(
                                            w2_p_lo,
                                            w2_acc4[w2_b4 + 0],
                                            w2_acc4[w2_b4 + 1],
                                            w2_acc4[w2_b4 + 2],
                                            w2_acc4[w2_b4 + 3],
                                        )
                                        _st_shared_v4_f32(
                                            w2_p_hi,
                                            w2_acc5[w2_b4 + 0],
                                            w2_acc5[w2_b4 + 1],
                                            w2_acc5[w2_b4 + 2],
                                            w2_acc5[w2_b4 + 3],
                                        )
                                    else:
                                        _st_shared_v4_f32(
                                            w2_p_lo,
                                            w2_acc6[w2_b4 + 0],
                                            w2_acc6[w2_b4 + 1],
                                            w2_acc6[w2_b4 + 2],
                                            w2_acc6[w2_b4 + 3],
                                        )
                                        _st_shared_v4_f32(
                                            w2_p_hi,
                                            w2_acc7[w2_b4 + 0],
                                            w2_acc7[w2_b4 + 1],
                                            w2_acc7[w2_b4 + 2],
                                            w2_acc7[w2_b4 + 3],
                                        )
                                wg2_bar.arrive_and_wait()
                                w2_gc_a = _cutlass.Int64(w2_sp * 32) + w2_c4_off
                                for w2_rba in _cutlass.range_constexpr(8):
                                    w2_ra = _cutlass.Int32(w2_rba * 16) + w2_r_local
                                    if w2_ra < w2_my_cnt:
                                        w2_swa = w2_c8_vec_u32 ^ (_cutlass.Uint32(w2_ra) & _cutlass.Uint32(7))
                                        w2_saa = (
                                            w2_sE_base
                                            + _cutlass.Uint32(w2_ra) * _cutlass.Uint32(128)
                                            + w2_swa * _cutlass.Uint32(16)
                                        )
                                        w2_gaa = w2_mdV_base + (
                                            w2_v_head_base
                                            + _cutlass.Int64(my_k_base + w2_ra) * w2_v_row_stride
                                            + w2_gc_a
                                        ) * _cutlass.Int64(4)
                                        _lds128_redg128_f32(w2_saa, w2_gaa)
                                wg2_bar.arrive_and_wait()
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
            mL: _cute.Tensor,
            mDelta: _cute.Tensor,
            mdK: _cute.Tensor,
            mdV: _cute.Tensor,
        ):
            tiled_mma_k_zero = _make_mma_op_bf16(
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_k_acc = _make_mma_op_bf16(
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_mn_zero = _make_mma_op_bf16(
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.MN,
            )
            tiled_mma_mn_acc = _make_mma_op_bf16(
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
            sK_layout = _sm100_utils.make_smem_layout_a(
                tiled_mma_k_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_k_qk
            )
            sV_layout = _sm100_utils.make_smem_layout_a(tiled_mma_k_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_k_v)
            sQdOk_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_k_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_qdo_k_bufs
            )
            qdomn_stages = self.num_qdo_k_bufs if self.unified_qdo_ring else self.num_qdo_mn_bufs
            sQdOmn_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_mn_zero, mma_tiler_mnk, _cutlass.BFloat16, qdomn_stages
            )
            sPT_layout = _sm100_utils.make_smem_layout_a(tiled_mma_mn_zero, mma_tiler_mnk, _cutlass.BFloat16, 2)
            sdST_layout = _sm100_utils.make_smem_layout_a(tiled_mma_mn_zero, mma_tiler_mnk, _cutlass.BFloat16, 2)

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
            if _cutlass.const_expr(self.use_mn64):
                tiled_mma_mn64_zero = _make_mma_op_bf16(
                    (self.bn_tile, 64),
                    self.cta_group,
                    _tcgen05.OperandSource.SMEM,
                    _MAJOR_MODE.K,
                    _MAJOR_MODE.MN,
                )
                tiled_mma_mn64_acc = _make_mma_op_bf16(
                    (self.bn_tile, 64),
                    self.cta_group,
                    _tcgen05.OperandSource.SMEM,
                    _MAJOR_MODE.K,
                    _MAJOR_MODE.MN,
                )
                mma_tiler_mnk64 = (self.bn_tile, 64, self.bk)
                sQmn64_layout = _sm100_utils.make_smem_layout_b(
                    tiled_mma_mn64_zero, mma_tiler_mnk64, _cutlass.BFloat16, self.num_qmn64_bufs
                )
                sQmn64_s0 = _cute.slice_(sQmn64_layout, (None, None, None, 0))
                tma_atom_qmn64, tma_tensor_qmn64 = _MAKE_TMA_B(
                    g2s_op, mQmn_nkh, sQmn64_s0, mma_tiler_mnk64, tiled_mma_mn64_zero, cluster_layout_vmnk.shape
                )
            else:
                tiled_mma_mn64_zero = tiled_mma_mn_zero
                tiled_mma_mn64_acc = tiled_mma_mn_acc
                sQmn64_layout = sQdOmn_layout
                tma_atom_qmn64 = tma_atom_qmn
                tma_tensor_qmn64 = tma_tensor_qmn

            grid_x = self.num_k_tiles * self.h_grid * 2
            self.kernel(
                tiled_mma_k_zero,
                tiled_mma_k_acc,
                tiled_mma_mn_zero,
                tiled_mma_mn_acc,
                tiled_mma_mn64_zero,
                tiled_mma_mn64_acc,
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
                tma_atom_qmn64,
                tma_tensor_qmn64,
                mL,
                mDelta,
                mdK,
                mdV,
                sK_layout,
                sV_layout,
                sQdOk_layout,
                sQdOmn_layout,
                sQmn64_layout,
                sPT_layout,
                sdST_layout,
            ).launch(
                grid=(grid_x, 1, self.batch),
                block=(self.num_threads, 1, 1),
                cluster=(self.cluster_m, 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

    class CuteFa4BwdDKVAtomicKernel(CuteFa4BwdDKVKernel):
        """``g_splits > 1`` packed FP32-aliased atomic variant of :class:`CuteFa4BwdDKVKernel`.

        Packs ``dK`` and ``dV`` FP32 accumulators into one flat 1-D buffer ``mdKV``
        so XLA buffer assignment can never CSE/alias separate zero-initialized ``dK``
        and ``dV`` buffers.
        """

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mQ: _cute.Tensor,
            mK: _cute.Tensor,
            mV: _cute.Tensor,
            mdO: _cute.Tensor,
            mL: _cute.Tensor,
            mDelta: _cute.Tensor,
            _mdKV_in: _cute.Tensor,
            mdKV: _cute.Tensor,
        ):
            tiled_mma_k_zero = _make_mma_op_bf16(
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_k_acc = _make_mma_op_bf16(
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_mn_zero = _make_mma_op_bf16(
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.MN,
            )
            tiled_mma_mn_acc = _make_mma_op_bf16(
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
            sK_layout = _sm100_utils.make_smem_layout_a(
                tiled_mma_k_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_k_qk
            )
            sV_layout = _sm100_utils.make_smem_layout_a(tiled_mma_k_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_k_v)
            sQdOk_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_k_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_qdo_k_bufs
            )
            qdomn_stages = self.num_qdo_k_bufs if self.unified_qdo_ring else self.num_qdo_mn_bufs
            sQdOmn_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_mn_zero, mma_tiler_mnk, _cutlass.BFloat16, qdomn_stages
            )
            sPT_layout = _sm100_utils.make_smem_layout_a(tiled_mma_mn_zero, mma_tiler_mnk, _cutlass.BFloat16, 2)
            sdST_layout = _sm100_utils.make_smem_layout_a(tiled_mma_mn_zero, mma_tiler_mnk, _cutlass.BFloat16, 2)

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
                tma_atom_qmn,
                tma_tensor_qmn,
                mL,
                mDelta,
                mdKV,
                mdKV,
                sK_layout,
                sV_layout,
                sQdOk_layout,
                sQdOmn_layout,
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
    CuteFa4FwdKernel = None
    CuteFa4BwdDQKernel = None
    CuteFa4BwdDKVKernel = None
    CuteFa4BwdDKVAtomicKernel = None


# =============================================================================
# Public JAX Entrypoints + Custom VJP (Saves LSE, Zero Forward Recomputation!)
# =============================================================================


def _get_fa4_fwd_ffi(
    *,
    batch,
    num_heads,
    num_kv_heads,
    seq_len_q,
    seq_len_k,
    head_dim_qk,
    head_dim_v,
    softmax_scale,
    causal,
    causal_offset,
    is_bshd,
    dtype,
    use_2q_pingpong=None,
):
    kernel = CuteFa4FwdKernel(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        softmax_scale=softmax_scale,
        causal=causal,
        causal_offset=causal_offset,
        is_bshd=is_bshd,
        use_2q_pingpong=use_2q_pingpong,
    )
    if is_bshd:
        q_shape = (batch * seq_len_q, num_heads, head_dim_qk)
        k_shape = (batch * seq_len_k, num_kv_heads, head_dim_qk)
        v_shape = (batch * seq_len_k, num_kv_heads, head_dim_v)
        o_shape = (batch * seq_len_q, num_heads, head_dim_v)
    else:
        q_shape = (batch * num_heads, seq_len_q, head_dim_qk)
        k_shape = (batch * num_kv_heads, seq_len_k, head_dim_qk)
        v_shape = (batch * num_kv_heads, seq_len_k, head_dim_v)
        o_shape = (batch * num_heads, seq_len_q, head_dim_v)
    l_shape = (batch * num_heads, seq_len_q)
    q2_tag = "_2q" if kernel.use_2q_pingpong else ""
    tag = (
        f"fwd_{'bshd' if is_bshd else 'bhtd'}_b{batch}_h{num_heads}_{num_kv_heads}"
        f"_q{seq_len_q}_k{seq_len_k}_d{head_dim_qk}_{head_dim_v}_c{int(causal)}_o{causal_offset}"
        f"{q2_tag}_s{round(float(softmax_scale), 8)}"
    )
    return _build_cute_fa4_ffi_call(
        kernel,
        in_specs=(
            jax.ShapeDtypeStruct(q_shape, dtype),
            jax.ShapeDtypeStruct(k_shape, dtype),
            jax.ShapeDtypeStruct(v_shape, dtype),
        ),
        out_specs=(
            jax.ShapeDtypeStruct(o_shape, dtype),
            jax.ShapeDtypeStruct(l_shape, jnp.float32),
        ),
        tag=tag,
    )


def _get_fa4_bwd_dq_ffi(
    *,
    batch,
    num_heads,
    num_kv_heads,
    seq_len_q,
    seq_len_k,
    head_dim_qk,
    head_dim_v,
    softmax_scale,
    causal,
    causal_offset,
    is_bshd,
    dtype,
):
    kernel = CuteFa4BwdDQKernel(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        softmax_scale=softmax_scale,
        causal=causal,
        causal_offset=causal_offset,
        is_bshd=is_bshd,
    )
    if is_bshd:
        q_shape = (batch * seq_len_q, num_heads, head_dim_qk)
        k_shape = (batch * seq_len_k, num_kv_heads, head_dim_qk)
        v_shape = (batch * seq_len_k, num_kv_heads, head_dim_v)
        do_shape = (batch * seq_len_q, num_heads, head_dim_v)
    else:
        q_shape = (batch * num_heads, seq_len_q, head_dim_qk)
        k_shape = (batch * num_kv_heads, seq_len_k, head_dim_qk)
        v_shape = (batch * num_kv_heads, seq_len_k, head_dim_v)
        do_shape = (batch * num_heads, seq_len_q, head_dim_v)
    l_shape = (batch * num_heads, seq_len_q)
    tag = (
        f"bwd_dq_{'bshd' if is_bshd else 'bhtd'}_b{batch}_h{num_heads}_{num_kv_heads}"
        f"_q{seq_len_q}_k{seq_len_k}_d{head_dim_qk}_{head_dim_v}_c{int(causal)}_o{causal_offset}"
        f"_s{round(float(softmax_scale), 8)}"
    )
    return _build_cute_fa4_ffi_call(
        kernel,
        in_specs=(
            jax.ShapeDtypeStruct(q_shape, dtype),
            jax.ShapeDtypeStruct(k_shape, dtype),
            jax.ShapeDtypeStruct(v_shape, dtype),
            jax.ShapeDtypeStruct(do_shape, dtype),
            jax.ShapeDtypeStruct(l_shape, jnp.float32),
            jax.ShapeDtypeStruct(l_shape, jnp.float32),
        ),
        out_specs=(jax.ShapeDtypeStruct(q_shape, dtype),),
        tag=tag,
    )


def _get_fa4_bwd_dkv_ffi(
    *,
    batch,
    num_heads,
    num_kv_heads,
    seq_len_q,
    seq_len_k,
    head_dim_qk,
    head_dim_v,
    softmax_scale,
    causal,
    causal_offset,
    is_bshd,
    dtype,
    g_splits=1,
):
    eff_gs = int(g_splits)
    kernel_cls = CuteFa4BwdDKVAtomicKernel if eff_gs > 1 else CuteFa4BwdDKVKernel
    kernel = kernel_cls(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        softmax_scale=softmax_scale,
        causal=causal,
        causal_offset=causal_offset,
        is_bshd=is_bshd,
        g_splits=eff_gs,
    )
    if is_bshd:
        q_shape = (batch * seq_len_q, num_heads, head_dim_qk)
        k_shape = (batch * seq_len_k, num_kv_heads, head_dim_qk)
        v_shape = (batch * seq_len_k, num_kv_heads, head_dim_v)
        do_shape = (batch * seq_len_q, num_heads, head_dim_v)
    else:
        q_shape = (batch * num_heads, seq_len_q, head_dim_qk)
        k_shape = (batch * num_kv_heads, seq_len_k, head_dim_qk)
        v_shape = (batch * num_kv_heads, seq_len_k, head_dim_v)
        do_shape = (batch * num_heads, seq_len_q, head_dim_v)
    l_shape = (batch * num_heads, seq_len_q)
    gs_tag = f"_gs{eff_gs}" if eff_gs > 1 else ""
    tag = (
        f"bwd_dkv_{'bshd' if is_bshd else 'bhtd'}_b{batch}_h{num_heads}_{num_kv_heads}"
        f"_q{seq_len_q}_k{seq_len_k}_d{head_dim_qk}_{head_dim_v}_c{int(causal)}_o{causal_offset}"
        f"{gs_tag}_s{round(float(softmax_scale), 8)}"
    )
    base_in = (
        jax.ShapeDtypeStruct(q_shape, dtype),
        jax.ShapeDtypeStruct(k_shape, dtype),
        jax.ShapeDtypeStruct(v_shape, dtype),
        jax.ShapeDtypeStruct(do_shape, dtype),
        jax.ShapeDtypeStruct(l_shape, jnp.float32),
        jax.ShapeDtypeStruct(l_shape, jnp.float32),
    )
    if eff_gs > 1:
        k_elems = batch * seq_len_k * num_kv_heads * head_dim_qk
        v_elems = batch * seq_len_k * num_kv_heads * head_dim_v
        dkv_shape = (k_elems + v_elems,)
        return _build_cute_fa4_ffi_call(
            kernel,
            in_specs=(
                *base_in,
                jax.ShapeDtypeStruct(dkv_shape, jnp.float32),
            ),
            out_specs=(jax.ShapeDtypeStruct(dkv_shape, jnp.float32),),
            tag=tag,
            input_output_aliases={6: 0},
        )
    return _build_cute_fa4_ffi_call(
        kernel,
        in_specs=base_in,
        out_specs=(
            jax.ShapeDtypeStruct(k_shape, dtype),
            jax.ShapeDtypeStruct(v_shape, dtype),
        ),
        tag=tag,
    )


def _fa4_fwd_raw(q, k, v, *, softmax_scale, causal, causal_offset, is_bshd, use_2q_pingpong=None):
    if is_bshd:
        batch, seq_q, num_heads, dk = map(int, q.shape)
        _, seq_k, num_kv_heads, _ = map(int, k.shape)
        dv = int(v.shape[-1])
        q_3d = jnp.reshape(q, (batch * seq_q, num_heads, dk))
        k_3d = jnp.reshape(k, (batch * seq_k, num_kv_heads, dk))
        v_3d = jnp.reshape(v, (batch * seq_k, num_kv_heads, dv))
        o_shape_4d = (batch, seq_q, num_heads, dv)
    else:
        batch, num_heads, seq_q, dk = map(int, q.shape)
        _, num_kv_heads, seq_k, _ = map(int, k.shape)
        dv = int(v.shape[-1])
        q_3d = jnp.reshape(q, (batch * num_heads, seq_q, dk))
        k_3d = jnp.reshape(k, (batch * num_kv_heads, seq_k, dk))
        v_3d = jnp.reshape(v, (batch * num_kv_heads, seq_k, dv))
        o_shape_4d = (batch, num_heads, seq_q, dv)

    ffi = _get_fa4_fwd_ffi(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_q,
        seq_len_k=seq_k,
        head_dim_qk=dk,
        head_dim_v=dv,
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        causal_offset=int(causal_offset),
        is_bshd=bool(is_bshd),
        dtype=q.dtype,
        use_2q_pingpong=use_2q_pingpong,
    )
    o_3d, l_2d = ffi(q_3d, k_3d, v_3d)
    return jnp.reshape(o_3d, o_shape_4d), l_2d


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6))
def _sm100_fa4_core(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    softmax_scale: float,
    causal: bool,
    causal_offset: int,
    is_bshd: bool,
) -> jax.Array:
    o, _ = _fa4_fwd_raw(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        causal_offset=causal_offset,
        is_bshd=is_bshd,
    )
    return o


def _sm100_fa4_fwd_vjp(q, k, v, softmax_scale, causal, causal_offset, is_bshd):
    o, lse = _fa4_fwd_raw(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        causal_offset=causal_offset,
        is_bshd=is_bshd,
    )
    o = jax.ad_checkpoint.checkpoint_name(o, "attn_fwd_out")
    lse = jax.ad_checkpoint.checkpoint_name(lse, "attn_fwd_lse")
    return o, (q, k, v, o, lse)


def _sm100_fa4_bwd_vjp(softmax_scale, causal, causal_offset, is_bshd, residual, d_out):
    q, k, v, o, lse = residual
    if is_bshd:
        batch, seq_q, num_heads, dk = map(int, q.shape)
        _, seq_k, num_kv_heads, _ = map(int, k.shape)
        dv = int(v.shape[-1])
        # Delta layout is (B * H, S_q) contiguous along S_q
        delta_3d = jnp.sum(o.astype(jnp.float32) * d_out.astype(jnp.float32), axis=-1)  # (B, S_q, H)
        delta_2d = jnp.reshape(jnp.transpose(delta_3d, (0, 2, 1)), (batch * num_heads, seq_q))
        q_3d = jnp.reshape(q, (batch * seq_q, num_heads, dk))
        k_3d = jnp.reshape(k, (batch * seq_k, num_kv_heads, dk))
        v_3d = jnp.reshape(v, (batch * seq_k, num_kv_heads, dv))
        do_3d = jnp.reshape(d_out, (batch * seq_q, num_heads, dv))
        dq_shape, dk_shape, dv_shape = q.shape, k.shape, v.shape
    else:
        batch, num_heads, seq_q, dk = map(int, q.shape)
        _, num_kv_heads, seq_k, _ = map(int, k.shape)
        dv = int(v.shape[-1])
        delta_3d = jnp.sum(o.astype(jnp.float32) * d_out.astype(jnp.float32), axis=-1)  # (B, H, S_q)
        delta_2d = jnp.reshape(delta_3d, (batch * num_heads, seq_q))
        q_3d = jnp.reshape(q, (batch * num_heads, seq_q, dk))
        k_3d = jnp.reshape(k, (batch * num_kv_heads, seq_k, dk))
        v_3d = jnp.reshape(v, (batch * num_kv_heads, seq_k, dv))
        do_3d = jnp.reshape(d_out, (batch * num_heads, seq_q, dv))
        dq_shape, dk_shape, dv_shape = q.shape, k.shape, v.shape

    dq_ffi = _get_fa4_bwd_dq_ffi(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_q,
        seq_len_k=seq_k,
        head_dim_qk=dk,
        head_dim_v=dv,
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        causal_offset=int(causal_offset),
        is_bshd=bool(is_bshd),
        dtype=q.dtype,
    )
    num_k_tiles_dkv = (seq_k + 255) // 256
    gqa_dkv = num_heads // num_kv_heads
    g_splits = 1
    if dk == 256 and dv == 256 and batch * num_k_tiles_dkv * num_kv_heads < 512:
        if gqa_dkv >= 4 and (gqa_dkv % 4) == 0:
            g_splits = 4
        elif gqa_dkv >= 2 and (gqa_dkv % 2) == 0:
            g_splits = 2
    dkv_ffi = _get_fa4_bwd_dkv_ffi(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_q,
        seq_len_k=seq_k,
        head_dim_qk=dk,
        head_dim_v=dv,
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        causal_offset=int(causal_offset),
        is_bshd=bool(is_bshd),
        dtype=q.dtype,
        g_splits=g_splits,
    )
    (dq_3d,) = dq_ffi(q_3d, k_3d, v_3d, do_3d, lse, delta_2d)
    if g_splits > 1:
        k_elems = batch * seq_k * num_kv_heads * dk
        v_elems = batch * seq_k * num_kv_heads * dv
        dkv_init = jnp.zeros((k_elems + v_elems,), dtype=jnp.float32)
        (dkv_f32,) = dkv_ffi(q_3d, k_3d, v_3d, do_3d, lse, delta_2d, dkv_init)
        dk_3d = jnp.reshape(dkv_f32[:k_elems], k_3d.shape).astype(q.dtype)
        dv_3d = jnp.reshape(dkv_f32[k_elems:], v_3d.shape).astype(q.dtype)
    else:
        dk_3d, dv_3d = dkv_ffi(q_3d, k_3d, v_3d, do_3d, lse, delta_2d)
    return jnp.reshape(dq_3d, dq_shape), jnp.reshape(dk_3d, dk_shape), jnp.reshape(dv_3d, dv_shape)


_sm100_fa4_core.defvjp(_sm100_fa4_fwd_vjp, _sm100_fa4_bwd_vjp)


def sm100_fa4_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    softmax_scale: float | None = None,
    causal: bool = False,
    layout: str = "bshd",
    causal_offset: int | None = None,
) -> jax.Array:
    """Differentiable Blackwell SM100 2-CTA ``tcgen05`` FlashAttention-4 (BSHD or BHTD).

    Supports standard MHA/GQA (``D in {64, 128, 256}``) and asymmetric MLA
    (``DK=192, DV=128``) in ``bfloat16`` with full ``jax.custom_vjp`` backward
    (saved base-2 LSE, zero global atomics).
    """
    is_bshd = layout.lower() in ("bshd", "bthd")
    if is_bshd:
        batch, seq_q, _, dk = map(int, query.shape)
        _, seq_k, _, _ = map(int, key.shape)
        default_off = seq_k - seq_q
    else:
        batch, _, seq_q, dk = map(int, query.shape)
        _, _, seq_k, _ = map(int, key.shape)
        default_off = 0

    eff_scale = float(softmax_scale) if softmax_scale is not None else float(1.0 / math.sqrt(dk))
    eff_off = default_off if causal_offset is None else int(causal_offset)

    # For B > 1 with unaligned S_q/S_k in BSHD, convert to BHTD so TMA hardware
    # zero-pads each batch slice cleanly without batch-boundary bleed.
    if is_bshd and batch > 1 and ((seq_q % 256) != 0 or (seq_k % 256) != 0):
        q_t = jnp.transpose(query, (0, 2, 1, 3))
        k_t = jnp.transpose(key, (0, 2, 1, 3))
        v_t = jnp.transpose(value, (0, 2, 1, 3))
        out_t = _sm100_fa4_core(q_t, k_t, v_t, eff_scale, bool(causal), eff_off, False)
        return jnp.transpose(out_t, (0, 2, 1, 3))

    return _sm100_fa4_core(query, key, value, eff_scale, bool(causal), eff_off, is_bshd)


__all__ = (
    "CuteFa4BwdDKVAtomicKernel",
    "CuteFa4BwdDKVKernel",
    "CuteFa4BwdDQKernel",
    "CuteFa4FwdKernel",
    "has_blackwell_cute_fa4_support",
    "is_cute_fa4_eligible",
    "sm100_fa4_attention",
)
