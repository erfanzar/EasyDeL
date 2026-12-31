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

"""Shared Blackwell SM100/SM103 CUTLASS CuTe DSL runtime, TVM-FFI, PTX, and reduction utilities.

Consolidates SM100 capability detection, CUTLASS imports, symbolic/concrete TVM-FFI
registration, ``tcgen05`` TMA/MMA helpers, inline PTX pack/unpack/shuffle/rsqrt
emitters, and the shared Stage-2 ``DWPartials[PB, D] -> DW[D]`` column reducer
across all CuTe kernel packages.

Note:
    Intentionally omits ``from __future__ import annotations`` so CuTe DSL
    ``@cute.struct``, ``@cute.jit``, and ``@cute.kernel`` inspect live type
    objects at decoration and compilation time.
"""

import functools
import hashlib
import os
import struct
import threading

os.environ.setdefault("CUTE_DSL_ENABLE_TVM_FFI", "1")

import jax
import jax.numpy as jnp
import numpy as np

from ...callib._cute_ffi import preinit_cute_tvm_ffi_cuda_library

_CUTE_CACHE_LOCK = threading.Lock()
_CUTE_COMPILED_CACHE = {}
_CUTE_REGISTERED_TARGETS = set()
_CUTE_KEEP_ALIVE = {}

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

    _sm100_helpers = None
    for _mod_path in ("cutlass.utils.blackwell_helpers", "cutlass.utils.sm100"):
        try:
            _sm100_helpers = __import__(_mod_path, fromlist=["*"])
            break
        except Exception:
            continue
    _HAS_CUTLASS_SM100 = True
    _HAS_CUTLASS_TCGEN05 = _sm100_helpers is not None and hasattr(_sm100_helpers, "make_smem_layout_a")
    _CUTLASS_IMPORT_ERR = None
except Exception as _exc:  # pragma: no cover
    _HAS_CUTLASS_SM100 = False
    _HAS_CUTLASS_TCGEN05 = False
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
    _sm100_helpers = None


@functools.lru_cache(maxsize=1)
def get_nvidia_compute_capability():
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
def get_num_sms() -> int:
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


def get_persistent_num_sms() -> int:
    """Return even-aligned physical SM count for 2-CTA persistent grids."""
    num_sms = get_num_sms()
    if num_sms >= 2:
        num_sms -= num_sms % 2
    return max(2, int(num_sms))


@functools.lru_cache(maxsize=1)
def has_blackwell_cute_support(*, require_tcgen05: bool = False) -> bool:
    """Return True when Blackwell SM100/SM103 CUTLASS CuTe DSL is available."""
    if not (_HAS_CUTLASS_TCGEN05 if require_tcgen05 else _HAS_CUTLASS_SM100):
        return False
    cc = get_nvidia_compute_capability()
    return cc is not None and 100 <= cc < 120


def require_cutlass_sm100(*, require_tcgen05: bool = False):
    """Raise RuntimeError if CUTLASS CuTe DSL (and optional tcgen05 helpers) are unavailable."""
    ok = _HAS_CUTLASS_TCGEN05 if require_tcgen05 else _HAS_CUTLASS_SM100
    if not ok:
        raise RuntimeError(f"Blackwell CUTLASS CuTe DSL (cutlass + jax_tvm_ffi) required: {_CUTLASS_IMPORT_ERR!r}")


def dtype_to_cutlass(dtype):
    """Convert a JAX/NumPy dtype to its CUTLASS scalar type."""
    dt = np.dtype(dtype)
    if dt == np.dtype(jnp.bfloat16):
        return _cutlass.BFloat16
    mapping = {
        np.dtype(np.float16): _cutlass.Float16,
        np.dtype(np.float32): _cutlass.Float32,
        np.dtype(np.int8): _cutlass.Int8,
        np.dtype(np.uint8): _cutlass.Uint8,
        np.dtype(np.int32): _cutlass.Int32,
        np.dtype(np.uint32): _cutlass.Uint32,
        np.dtype(np.int64): _cutlass.Int64,
    }
    if dt not in mapping:
        raise TypeError(f"Unsupported CuTe dtype: {dt}")
    return mapping[dt]


def dtype_kind(dtype) -> int:
    """Return 0 for float32, 1 for bfloat16, 2 for float16."""
    dt = jnp.dtype(dtype)
    if dt == jnp.dtype(jnp.float32):
        return 0
    if dt == jnp.dtype(jnp.bfloat16):
        return 1
    if dt == jnp.dtype(jnp.float16):
        return 2
    raise ValueError(f"Unsupported CuTe floating dtype: {dt!r}")


def f32_hex(val: float) -> str:
    """Format a Python float as a PTX single-precision hex literal ``0fXXXXXXXX``."""
    bits = struct.unpack(">I", struct.pack(">f", float(val)))[0]
    return f"0f{bits:08X}"


def unpack_pair_ptx(reg_b32: str, f_lo: str, f_hi: str, kind: int, *, pred: str = "") -> list[str]:
    """Emit PTX unpacking a packed 16-bit pair (``kind=1`` bf16, ``kind=2`` fp16) into two f32 regs."""
    p = f"@{pred} " if pred else ""
    if kind == 1:
        return [
            f"  {p}shl.b32 _t0, {reg_b32}, 16;",
            f"  {p}mov.b32 {f_lo}, _t0;",
            f"  {p}and.b32 _t1, {reg_b32}, 0xffff0000;",
            f"  {p}mov.b32 {f_hi}, _t1;",
        ]
    return [
        f"  {p}mov.b32 {{_h0, _h1}}, {reg_b32};",
        f"  {p}cvt.f32.f16 {f_lo}, _h0;",
        f"  {p}cvt.f32.f16 {f_hi}, _h1;",
    ]


def pack_pair_ptx(dst_b32: str, f_lo: str, f_hi: str, kind: int, *, pred: str = "") -> str:
    """Emit PTX packing two f32 regs into a packed 16-bit pair (low=elem0, high=elem1)."""
    p = f"@{pred} " if pred else ""
    if kind == 1:
        return f"  {p}cvt.rn.bf16x2.f32 {dst_b32}, {f_hi}, {f_lo};"
    return f"  {p}cvt.rn.f16x2.f32 {dst_b32}, {f_hi}, {f_lo};"


def round_pair_ptx(f_lo: str, f_hi: str, kind: int, *, pred: str = "") -> list[str]:
    """Emit PTX rounding two f32 regs through bf16 (``kind=1``) or fp16 (``kind=2``)."""
    if kind == 0:
        return []
    p = f"@{pred} " if pred else ""
    if kind == 1:
        return [
            f"  {p}cvt.rn.bf16x2.f32 _t0, {f_hi}, {f_lo};",
            f"  {p}shl.b32 _t1, _t0, 16;",
            f"  {p}mov.b32 {f_lo}, _t1;",
            f"  {p}and.b32 _t1, _t0, 0xffff0000;",
            f"  {p}mov.b32 {f_hi}, _t1;",
        ]
    return [
        f"  {p}cvt.rn.f16x2.f32 _t0, {f_hi}, {f_lo};",
        f"  {p}mov.b32 {{_h0, _h1}}, _t0;",
        f"  {p}cvt.f32.f16 {f_lo}, _h0;",
        f"  {p}cvt.f32.f16 {f_hi}, _h1;",
    ]


def rsqrt_ieee_ptx(var_f32: str, t0: str = "f0", t1: str = "f1") -> list[str]:
    """Emit 1-NR-refined 24-bit IEEE-754 ``rsqrt(var_f32)`` in-place using scratch regs ``t0, t1``."""
    return [
        f"  rsqrt.approx.f32 {t0}, {var_f32};",
        f"  mul.rn.f32 {t1}, {t0}, {t0};",
        f"  mul.rn.f32 {t1}, {var_f32}, {t1};",
        f"  fma.rn.f32 {t1}, {t1}, 0fBF000000, 0f3FC00000;",
        f"  mul.rn.f32 {var_f32}, {t0}, {t1};",
    ]


def shfl_reduce_sum_ptx(var_f32: str, *, width: int = 32) -> list[str]:
    """Emit butterfly ``shfl.sync.bfly.b32`` sum reduction over ``width in {16, 32}`` lanes."""
    steps = (16, 8, 4, 2, 1) if width == 32 else (8, 4, 2, 1)
    out = [f"  mov.b32 _sa, {var_f32};"]
    for xor_v in steps:
        out.append(
            f"  shfl.sync.bfly.b32 _sb, _sa, {xor_v}, 31, 0xffffffff; "
            f"mov.b32 _sf, _sb; add.rn.f32 {var_f32}, {var_f32}, _sf; mov.b32 _sa, {var_f32};"
        )
    return out


def operand_major_mode():
    """Return CUTLASS ``OperandMajorMode`` enum across 4.x versions."""
    if hasattr(_cute.nvgpu, "OperandMajorMode"):
        return _cute.nvgpu.OperandMajorMode
    return _tcgen05.OperandMajorMode


def permute_tensor(tensor, mode):
    """Return a mode-permuted view of a CuTe tensor."""
    return _cute.make_tensor(tensor.iterator, _cute.select(tensor.layout, mode=mode))


def resolve_reg_alloc_fns():
    """Return ``(increase_fn, decrease_fn)`` for warpgroup register reallocation."""
    inc = getattr(_cute.arch, "setmaxregister_increase", None) or getattr(_cute.arch, "warpgroup_reg_alloc", None)
    dec = getattr(_cute.arch, "setmaxregister_decrease", None) or getattr(_cute.arch, "warpgroup_reg_dealloc", None)
    return inc, dec


def resolve_tma_ab_makers():
    """Locate ``(make_tiled_tma_atom_A, make_tiled_tma_atom_B)`` across CUTLASS versions."""
    make_a = make_b = None
    for mod in (_cute.nvgpu, _cpasync, _tcgen05, _sm100_helpers, _cu_utils):
        if mod is None:
            continue
        if make_a is None and hasattr(mod, "make_tiled_tma_atom_A"):
            make_a = mod.make_tiled_tma_atom_A
        if make_b is None and hasattr(mod, "make_tiled_tma_atom_B"):
            make_b = mod.make_tiled_tma_atom_B
    if make_a is None or make_b is None:
        raise RuntimeError("Unable to locate make_tiled_tma_atom_A / make_tiled_tma_atom_B.")
    return make_a, make_b


def make_mma_op_bf16(mma_tiler_mn, cta_group, a_source, a_major, b_major):
    """Construct a Blackwell ``tcgen05`` BF16->FP32 tiled MMA."""
    if _sm100_helpers is not None and hasattr(_sm100_helpers, "make_trivial_tiled_mma"):
        return _sm100_helpers.make_trivial_tiled_mma(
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


def alloc_smem_tensor(smem, dtype, layout, byte_alignment=1024):
    """Allocate a swizzled or plain CuTe shared-memory tensor."""
    if hasattr(layout, "outer") and hasattr(layout, "inner"):
        return smem.allocate_tensor(
            element_type=dtype,
            layout=layout.outer,
            byte_alignment=byte_alignment,
            swizzle=layout.inner,
        )
    return smem.allocate_tensor(dtype, layout, byte_alignment=byte_alignment)


def make_sw128_k_layout(rows, cols, stages=None):
    """Build a ``K_SW128`` BF16 SMEM layout of shape ``(rows, cols[, stages])``."""
    atom = _tcgen05.make_smem_layout_atom(_tcgen05.SmemLayoutAtomKind.K_SW128, _cutlass.BFloat16)
    if stages is None:
        return _cute.tile_to_shape(atom, (rows, cols), order=(0, 1))
    return _cute.tile_to_shape(atom, (rows, cols, stages), order=(0, 1, 2))


def make_fake_tensor(shape, dtype, sym_dim0=None, *, assumed_align=16):
    """Build a compact fake tensor with optional symbolic dim-0."""
    cdtype = dtype_to_cutlass(dtype)
    rank = len(shape)
    stride_order = tuple(range(rank - 1, -1, -1))
    fake_shape = (sym_dim0, *(int(d) for d in shape[1:])) if sym_dim0 is not None else tuple(int(d) for d in shape)
    return _cute.runtime.make_fake_compact_tensor(
        cdtype,
        fake_shape,
        stride_order=stride_order,
        assumed_align=assumed_align,
    )


def register_tvm_ffi_target(target_name, compiled):
    """Pre-initialize and register a compiled CuTe TVM-FFI target for JAX FFI."""
    with _CUTE_CACHE_LOCK:
        if target_name in _CUTE_REGISTERED_TARGETS:
            return
        preinited = preinit_cute_tvm_ffi_cuda_library(compiled)
        last_err = None
        for platform in ("gpu", "cuda", "CUDA", None):
            kwargs = {"allow_cuda_graph": True}
            if platform is not None:
                kwargs["platform"] = platform
            try:
                _jax_tvm_ffi.register_ffi_target(target_name, preinited, **kwargs)
                _CUTE_KEEP_ALIVE[target_name] = preinited
                _CUTE_REGISTERED_TARGETS.add(target_name)
                return
            except TypeError:
                kwargs.pop("allow_cuda_graph", None)
                try:
                    _jax_tvm_ffi.register_ffi_target(target_name, preinited, **kwargs)
                    _CUTE_KEEP_ALIVE[target_name] = preinited
                    _CUTE_REGISTERED_TARGETS.add(target_name)
                    return
                except Exception as exc:
                    last_err = exc
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"Failed to register CuTe TVM-FFI target {target_name}: {last_err!r}") from last_err


def build_cute_tvm_ffi_call(
    kernel_obj,
    *,
    in_specs,
    out_specs,
    tag,
    prefix="ejkernel_cute",
    in_sym_tags=None,
    out_sym_tags=None,
    input_output_aliases=None,
    compile_options="--enable-tvm-ffi",
    unwrap_single_output: bool = False,
):
    """Compile and cache a concrete or symbolic-dim0 CuTe TVM-FFI JAX callable."""
    require_cutlass_sm100()
    in_sd = tuple(jax.ShapeDtypeStruct(tuple(int(d) for d in s.shape), jnp.dtype(s.dtype)) for s in in_specs)
    out_sd = tuple(jax.ShapeDtypeStruct(tuple(int(d) for d in s.shape), jnp.dtype(s.dtype)) for s in out_specs)
    in_tags = tuple(in_sym_tags) if in_sym_tags is not None else (None,) * len(in_sd)
    out_tags = tuple(out_sym_tags) if out_sym_tags is not None else (None,) * len(out_sd)
    alias_map = dict(input_output_aliases or {})

    def _key_shape(sd, st):
        return (st, *tuple(sd.shape[1:])) if st is not None else tuple(sd.shape)

    compile_key = (
        prefix,
        tag,
        tuple((_key_shape(s, t), str(s.dtype)) for s, t in zip(in_sd, in_tags, strict=True)),
        tuple((_key_shape(s, t), str(s.dtype)) for s, t in zip(out_sd, out_tags, strict=True)),
        compile_options,
    )

    with _CUTE_CACHE_LOCK:
        cached = _CUTE_COMPILED_CACHE.get(compile_key)

    if cached is None:
        fake_stream = _cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        sym_map = {}

        def _get_sym(st):
            if st is None:
                return None
            sym = sym_map.get(st)
            if sym is None:
                sym = _cute.sym_int()
                sym_map[st] = sym
            return sym

        def _align_for(sd):
            dt = jnp.dtype(sd.dtype)
            if len(sd.shape) >= 2 and int(sd.shape[-1]) * max(1, int(dt.itemsize)) >= 16:
                return 16
            return max(1, int(dt.itemsize))

        in_fake = [
            make_fake_tensor(s.shape, s.dtype, _get_sym(t), assumed_align=_align_for(s))
            for s, t in zip(in_sd, in_tags, strict=True)
        ]
        out_fake = [
            make_fake_tensor(s.shape, s.dtype, _get_sym(t), assumed_align=_align_for(s))
            for s, t in zip(out_sd, out_tags, strict=True)
        ]
        compiled = _cute.compile(kernel_obj, fake_stream, *in_fake, *out_fake, options=compile_options)
        digest = hashlib.sha256(repr(compile_key).encode("utf-8")).hexdigest()[:24]
        target_name = f"{prefix}_{tag}_{digest}"
        register_tvm_ffi_target(target_name, compiled)
        with _CUTE_CACHE_LOCK:
            _CUTE_COMPILED_CACHE[compile_key] = (target_name, compiled)
    else:
        target_name, _ = cached

    result_sd = out_sd[0] if (unwrap_single_output and len(out_sd) == 1) else out_sd
    ffi_kwargs = {"result_shape_dtypes": result_sd, "vmap_method": "sequential"}
    if alias_map:
        ffi_kwargs["input_output_aliases"] = alias_map
    try:
        return jax.ffi.ffi_call(target_name, **ffi_kwargs)
    except TypeError:
        ffi_kwargs.pop("vmap_method", None)
        return jax.ffi.ffi_call(target_name, **ffi_kwargs)


if _HAS_CUTLASS_SM100:

    @_dsl_user_op
    def store_u64_smem(s_addr: _cutlass.Uint32, val: _cutlass.Int64, *, loc=None, ip=None):
        """Store one 64-bit pointer into shared memory at ``s_addr``."""
        _mlir_llvm.inline_asm(
            None,
            [s_addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
            "st.shared::cta.u64 [$0], $1;",
            "r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    _DW_ACCUM_OP_CACHE = {}
    _DW_STORE_OP_CACHE = {}

    def _dw_accum_op(num_warps: int, row_bytes: int):
        key = (int(num_warps), int(row_bytes))
        op = _DW_ACCUM_OP_CACHE.get(key)
        if op is not None:
            return op
        s1, s2, s3, s4 = key[0] * key[1], 2 * key[0] * key[1], 3 * key[0] * key[1], 4 * key[0] * key[1]
        lbl = f"{key[0]}_{key[1]}"
        ptx = (
            "{\n"
            "  .reg .u64 p0, p1, p2, p3; .reg .u32 rem; .reg .pred p_ge4, p_gt0;\n"
            "  .reg .f32 a0,a1,a2,a3,b0,b1,b2,b3,c0,c1,c2,c3,d0,d1,d2,d3,e0,e1,e2,e3;\n"
            "  mov.f32 a0, 0f00000000; mov.f32 a1, 0f00000000; mov.f32 a2, 0f00000000; mov.f32 a3, 0f00000000;\n"
            f"  mov.u64 p0, $0; mov.u32 rem, $2;\nL_dw4_{lbl}:\n"
            f"  setp.ge.u32 p_ge4, rem, 4; @!p_ge4 bra L_dw1_{lbl};\n"
            f"  add.u64 p1, p0, {s1}; add.u64 p2, p0, {s2}; add.u64 p3, p0, {s3};\n"
            "  ld.global.v4.f32 {b0,b1,b2,b3}, [p0]; ld.global.v4.f32 {c0,c1,c2,c3}, [p1];\n"
            "  ld.global.v4.f32 {d0,d1,d2,d3}, [p2]; ld.global.v4.f32 {e0,e1,e2,e3}, [p3];\n"
            "  add.rn.f32 b0,b0,c0; add.rn.f32 b1,b1,c1; add.rn.f32 b2,b2,c2; add.rn.f32 b3,b3,c3;\n"
            "  add.rn.f32 d0,d0,e0; add.rn.f32 d1,d1,e1; add.rn.f32 d2,d2,e2; add.rn.f32 d3,d3,e3;\n"
            "  add.rn.f32 b0,b0,d0; add.rn.f32 b1,b1,d1; add.rn.f32 b2,b2,d2; add.rn.f32 b3,b3,d3;\n"
            "  add.rn.f32 a0,a0,b0; add.rn.f32 a1,a1,b1; add.rn.f32 a2,a2,b2; add.rn.f32 a3,a3,b3;\n"
            f"  add.u64 p0, p0, {s4}; sub.u32 rem, rem, 4; bra L_dw4_{lbl};\nL_dw1_{lbl}:\n"
            f"  setp.gt.u32 p_gt0, rem, 0; @!p_gt0 bra L_dw_end_{lbl};\n"
            "  ld.global.v4.f32 {b0,b1,b2,b3}, [p0];\n"
            "  add.rn.f32 a0,a0,b0; add.rn.f32 a1,a1,b1; add.rn.f32 a2,a2,b2; add.rn.f32 a3,a3,b3;\n"
            f"  add.u64 p0, p0, {s1}; sub.u32 rem, rem, 1; bra L_dw1_{lbl};\nL_dw_end_{lbl}:\n"
            "  st.shared::cta.v4.f32 [$1], {a0,a1,a2,a3};\n}"
        )

        @_dsl_user_op
        def _op(base_ptr: _cutlass.Int64, s_dst: _cutlass.Uint32, p_cnt: _cutlass.Uint32, *, loc=None, ip=None):
            _mlir_llvm.inline_asm(
                None,
                [base_ptr.ir_value(loc=loc, ip=ip), s_dst.ir_value(loc=loc, ip=ip), p_cnt.ir_value(loc=loc, ip=ip)],
                ptx,
                "l,r,r,~{memory}",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )

        _DW_ACCUM_OP_CACHE[key] = _op
        return _op

    def _dw_store_op(num_warps: int, w_kind: int):
        key = (int(num_warps), int(w_kind))
        op = _DW_STORE_OP_CACHE.get(key)
        if op is not None:
            return op
        lines = ["{", "  .reg .f32 a0,a1,a2,a3,b0,b1,b2,b3;"]
        if key[1] in (1, 2):
            lines.append("  .reg .b32 p0, p1;")
        lines.append("  ld.shared::cta.v4.f32 {a0,a1,a2,a3}, [$0];")
        for w_i in range(1, key[0]):
            lines.append(f"  ld.shared::cta.v4.f32 {{b0,b1,b2,b3}}, [$0 + {w_i * 512}];")
            lines.append("  add.rn.f32 a0,a0,b0; add.rn.f32 a1,a1,b1; add.rn.f32 a2,a2,b2; add.rn.f32 a3,a3,b3;")
        if key[1] == 0:
            lines.append("  st.global.v4.f32 [$1], {a0,a1,a2,a3};")
        else:
            lines.append(pack_pair_ptx("p0", "a0", "a1", key[1]))
            lines.append(pack_pair_ptx("p1", "a2", "a3", key[1]))
            lines.append("  st.global.v2.b32 [$1], {p0, p1};")
        lines.append("}")
        ptx = "\n".join(lines)

        @_dsl_user_op
        def _op(s_lane: _cutlass.Uint32, g_out: _cutlass.Int64, *, loc=None, ip=None):
            _mlir_llvm.inline_asm(
                None,
                [s_lane.ir_value(loc=loc, ip=ip), g_out.ir_value(loc=loc, ip=ip)],
                ptx,
                "r,l,~{memory}",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )

        _DW_STORE_OP_CACHE[key] = _op
        return _op

    class CuteDwReduceKernel:
        """Single-wave coalesced ``DWPartials[PB, D] -> DW[D]`` Stage-2 weight-gradient reducer."""

        def __init__(self, *, dim: int, w_dtype_kind: int):
            self.dim = int(dim)
            self.w_dtype_kind = int(w_dtype_kind)
            if self.dim <= 0 or (self.dim % 4) != 0 or self.w_dtype_kind not in (0, 1, 2):
                raise ValueError(f"Invalid CuteDwReduceKernel config: dim={self.dim}, w_kind={self.w_dtype_kind}.")
            self.d4 = self.dim // 4
            self.num_warps = 16 if self.dim <= 256 else 4
            self.num_threads = self.num_warps * 32
            self.grid_x = (self.d4 + 31) // 32
            self.exact_cta = (self.d4 % 32) == 0
            self.row_bytes = self.dim * 4
            self.out_v4_bytes = 16 if self.w_dtype_kind == 0 else 8

        @_cute.kernel
        def kernel(self, mDWPartials: _cute.Tensor, mDW: _cute.Tensor):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()
            pb_i32 = _cutlass.Int32(mDWPartials.shape[0])
            warp_id = tidx >> _cutlass.Int32(5)
            lane_id = tidx & _cutlass.Int32(31)
            col4 = (bidx << _cutlass.Int32(5)) + lane_id
            smem = _cu_utils.SmemAllocator()
            sPart = smem.allocate_tensor(
                _cutlass.Float32, _cute.make_layout((self.num_warps * 32 * 4,)), byte_alignment=128
            )
            s_base = _cutlass.Uint32(sPart.iterator.toint())
            s_dst = s_base + _cutlass.Uint32(((warp_id << _cutlass.Int32(5)) + lane_id) << _cutlass.Int32(4))
            p_cnt = _cutlass.Int32(0)
            if warp_id < pb_i32:
                p_cnt = ((pb_i32 - _cutlass.Int32(1) - warp_id) // _cutlass.Int32(self.num_warps)) + _cutlass.Int32(1)
            p_base = (
                _cutlass.Int64(mDWPartials.iterator.toint())
                + _cutlass.Int64(warp_id) * _cutlass.Int64(self.row_bytes)
                + (_cutlass.Int64(col4) << _cutlass.Int64(4))
            )
            accum = _dw_accum_op(self.num_warps, self.row_bytes)
            store = _dw_store_op(self.num_warps, self.w_dtype_kind)
            if _cutlass.const_expr(self.exact_cta):
                accum(p_base, s_dst, _cutlass.Uint32(p_cnt))
            elif col4 < _cutlass.Int32(self.d4):
                accum(p_base, s_dst, _cutlass.Uint32(p_cnt))
            _cute.arch.sync_threads()
            s_lane = s_base + _cutlass.Uint32(lane_id << _cutlass.Int32(4))
            g_out = _cutlass.Int64(mDW.iterator.toint()) + _cutlass.Int64(col4) * _cutlass.Int64(self.out_v4_bytes)
            if _cutlass.const_expr(self.exact_cta):
                if warp_id == _cutlass.Int32(0):
                    store(s_lane, g_out)
            elif (warp_id == _cutlass.Int32(0)) & (col4 < _cutlass.Int32(self.d4)):
                store(s_lane, g_out)

        @_cute.jit
        def __call__(self, stream: _cuda_drv.CUstream, mDWPartials: _cute.Tensor, mDW: _cute.Tensor):
            self.kernel(mDWPartials, mDW).launch(grid=(self.grid_x, 1, 1), block=(self.num_threads, 1, 1), stream=stream)

else:  # pragma: no cover

    def store_u64_smem(*args, **kwargs):
        require_cutlass_sm100()

    class CuteDwReduceKernel:
        def __init__(self, *args, **kwargs):
            require_cutlass_sm100()


def get_cute_dw_reduce_ffi(*, num_blocks: int, dim: int, w_dtype):
    """Return cached symbolic-``PB`` CuTe SM100 Stage-2 ``DWPartials[PB, D] -> DW[D]`` reducer FFI."""
    require_cutlass_sm100()
    pb, d, w_dt = int(num_blocks), int(dim), jnp.dtype(w_dtype)
    w_kind = dtype_kind(w_dt)
    return build_cute_tvm_ffi_call(
        CuteDwReduceKernel(dim=d, w_dtype_kind=w_kind),
        in_specs=(jax.ShapeDtypeStruct((pb, d), jnp.float32),),
        out_specs=(jax.ShapeDtypeStruct((d,), w_dt),),
        in_sym_tags=("PB",),
        out_sym_tags=(None,),
        tag=f"dw_reduce_d{d}_w{w_kind}",
        unwrap_single_output=True,
    )
