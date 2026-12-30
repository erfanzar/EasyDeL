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

"""Shared Blackwell SM100/SM103 CUTLASS CuTe DSL helpers and PTX generators for ``gated_residual``.

Note:
    Intentionally omits ``from __future__ import annotations`` so CuTe DSL
    ``@cute.jit`` and ``@cute.kernel`` inspect live type objects at decoration
    and compilation time.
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

from ....callib._cute_ffi import preinit_cute_tvm_ffi_cuda_library

_GR_CUTE_CACHE_LOCK = threading.Lock()
_GR_CUTE_COMPILED_CACHE = {}
_GR_CUTE_REGISTERED_TARGETS = set()
_GR_CUTE_KEEP_ALIVE = {}

try:
    import cuda.bindings.driver as _cuda_drv
    import cutlass as _cutlass
    import cutlass.cute as _cute
    import cutlass.utils as _cu_utils
    import jax_tvm_ffi as _jax_tvm_ffi
    from cutlass._mlir.dialects import llvm as _mlir_llvm
    from cutlass.cutlass_dsl import dsl_user_op as _dsl_user_op

    _HAS_CUTLASS_SM100 = True
    _CUTLASS_IMPORT_ERR = None
except Exception as _exc:  # pragma: no cover
    _HAS_CUTLASS_SM100 = False
    _CUTLASS_IMPORT_ERR = _exc
    _cuda_drv = None
    _cutlass = None
    _cute = None
    _cu_utils = None
    _jax_tvm_ffi = None
    _mlir_llvm = None
    _dsl_user_op = None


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
def has_blackwell_cute_gated_residual_support() -> bool:
    """Return True when Blackwell SM100/SM103 CuTe DSL ``gated_residual`` kernels are available."""
    if not _HAS_CUTLASS_SM100:
        return False
    cc = _get_nvidia_compute_capability()
    return cc is not None and 100 <= cc < 120


def _require_cutlass_sm100():
    if not _HAS_CUTLASS_SM100:
        raise RuntimeError(f"Blackwell CUTLASS CuTe DSL (cutlass + jax_tvm_ffi) required: {_CUTLASS_IMPORT_ERR!r}")


def _dtype_to_cutlass(dtype):
    dt = np.dtype(dtype)
    if dt == np.dtype(jnp.bfloat16):
        return _cutlass.BFloat16
    mapping = {
        np.dtype(np.float16): _cutlass.Float16,
        np.dtype(np.float32): _cutlass.Float32,
        np.dtype(np.int32): _cutlass.Int32,
        np.dtype(np.uint32): _cutlass.Uint32,
    }
    if dt not in mapping:
        raise TypeError(f"Unsupported CuTe gated_residual dtype: {dt}")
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
    raise ValueError(f"Unsupported CuTe gated_residual floating dtype: {dt!r}")


def _f32_hex(val: float) -> str:
    """Format a Python float as an exact PTX single-precision hex literal ``0fXXXXXXXX``."""
    bits = struct.unpack(">I", struct.pack(">f", float(val)))[0]
    return f"0f{bits:08X}"


def _unpack_pair_ptx(reg_b32: str, f_lo: str, f_hi: str, kind: int, *, pred: str = "") -> list[str]:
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


def _pack_pair_ptx(dst_b32: str, f_lo: str, f_hi: str, kind: int, *, pred: str = "") -> str:
    """Emit PTX packing two f32 regs into a packed 16-bit pair (low=elem0, high=elem1)."""
    p = f"@{pred} " if pred else ""
    if kind == 1:
        return f"  {p}cvt.rn.bf16x2.f32 {dst_b32}, {f_hi}, {f_lo};"
    return f"  {p}cvt.rn.f16x2.f32 {dst_b32}, {f_hi}, {f_lo};"


def _round_pair_ptx(f_lo: str, f_hi: str, kind: int, *, pred: str = "") -> list[str]:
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


def _rsqrt_ieee_ptx(var_f32: str, t0: str = "f0", t1: str = "f1") -> list[str]:
    """Emit 1-NR-refined 24-bit IEEE-754 ``rsqrt(var_f32)`` in-place using scratch regs ``t0, t1``."""
    return [
        f"  rsqrt.approx.f32 {t0}, {var_f32};",
        f"  mul.rn.f32 {t1}, {t0}, {t0};",
        f"  mul.rn.f32 {t1}, {var_f32}, {t1};",
        f"  fma.rn.f32 {t1}, {t1}, 0fBF000000, 0f3FC00000;",
        f"  mul.rn.f32 {var_f32}, {t0}, {t1};",
    ]


def _shfl_reduce_sum_ptx(var_f32: str, *, width: int = 32) -> list[str]:
    """Emit butterfly ``shfl.sync.bfly.b32`` sum reduction over ``width in {16, 32}`` lanes."""
    steps = (16, 8, 4, 2, 1) if width == 32 else (8, 4, 2, 1)
    out = [f"  mov.b32 _sa, {var_f32};"]
    for xor_v in steps:
        out.append(
            f"  shfl.sync.bfly.b32 _sb, _sa, {xor_v}, 31, 0xffffffff; "
            f"mov.b32 _sf, _sb; add.rn.f32 {var_f32}, {var_f32}, _sf; mov.b32 _sa, {var_f32};"
        )
    return out


if _HAS_CUTLASS_SM100:

    @_dsl_user_op
    def _store_u64_smem(
        s_addr: _cutlass.Uint32,
        val: _cutlass.Int64,
        *,
        loc=None,
        ip=None,
    ):
        """Store one 64-bit pointer into shared memory at ``s_addr``."""
        _mlir_llvm.inline_asm(
            None,
            [
                s_addr.ir_value(loc=loc, ip=ip),
                val.ir_value(loc=loc, ip=ip),
            ],
            "st.shared::cta.u64 [$0], $1;",
            "r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

else:  # pragma: no cover

    def _store_u64_smem(*args, **kwargs):
        _require_cutlass_sm100()


def _make_fake_tensor_tagged(shape, dtype, sym_dim0, *, assumed_align=16):
    """Build a compact fake tensor whose leading dim 0 is ``sym_dim0`` (or concrete if None)."""
    cdtype = _dtype_to_cutlass(dtype)
    rank = len(shape)
    stride_order = tuple(range(rank - 1, -1, -1))
    if sym_dim0 is not None:
        fake_shape = (sym_dim0, *(int(d) for d in shape[1:]))
    else:
        fake_shape = tuple(int(d) for d in shape)
    return _cute.runtime.make_fake_compact_tensor(
        cdtype,
        fake_shape,
        stride_order=stride_order,
        assumed_align=assumed_align,
    )


def _register_tvm_ffi_target(target_name, compiled):
    with _GR_CUTE_CACHE_LOCK:
        if target_name in _GR_CUTE_REGISTERED_TARGETS:
            return
        preinited = preinit_cute_tvm_ffi_cuda_library(compiled)
        last_err = None
        for platform in ("gpu", "cuda", "CUDA", None):
            kwargs = {"allow_cuda_graph": True}
            if platform is not None:
                kwargs["platform"] = platform
            try:
                _jax_tvm_ffi.register_ffi_target(target_name, preinited, **kwargs)
                _GR_CUTE_KEEP_ALIVE[target_name] = preinited
                _GR_CUTE_REGISTERED_TARGETS.add(target_name)
                return
            except TypeError:
                kwargs.pop("allow_cuda_graph", None)
                try:
                    _jax_tvm_ffi.register_ffi_target(target_name, preinited, **kwargs)
                    _GR_CUTE_KEEP_ALIVE[target_name] = preinited
                    _GR_CUTE_REGISTERED_TARGETS.add(target_name)
                    return
                except Exception as exc:
                    last_err = exc
            except Exception as exc:
                last_err = exc
        raise RuntimeError(
            f"Failed to register CuTe gated_residual TVM-FFI target {target_name}: {last_err!r}"
        ) from last_err


def _build_cute_gr_ffi_call(
    kernel_obj,
    *,
    in_specs,
    out_specs,
    in_sym_tags,
    out_sym_tags,
    tag,
    compile_options="--enable-tvm-ffi",
):
    """Compile and cache a symbolic-``N``/``PB`` CuTe ``gated_residual`` TVM-FFI target."""
    _require_cutlass_sm100()
    in_sd = tuple(jax.ShapeDtypeStruct(tuple(int(d) for d in s.shape), jnp.dtype(s.dtype)) for s in in_specs)
    out_sd = tuple(jax.ShapeDtypeStruct(tuple(int(d) for d in s.shape), jnp.dtype(s.dtype)) for s in out_specs)
    in_tags = tuple(in_sym_tags)
    out_tags = tuple(out_sym_tags)

    def _key_shape(sd, st):
        if st is not None:
            return (st, *tuple(sd.shape[1:]))
        return tuple(sd.shape)

    compile_key = (
        tag,
        tuple((_key_shape(s, t), str(s.dtype)) for s, t in zip(in_sd, in_tags, strict=True)),
        tuple((_key_shape(s, t), str(s.dtype)) for s, t in zip(out_sd, out_tags, strict=True)),
        compile_options,
    )

    with _GR_CUTE_CACHE_LOCK:
        cached = _GR_CUTE_COMPILED_CACHE.get(compile_key)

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
            itemsize = max(1, int(sd.dtype.itemsize))
            if len(sd.shape) >= 2 and int(sd.shape[-1]) * itemsize >= 16:
                return 16
            return itemsize

        in_fake = [
            _make_fake_tensor_tagged(s.shape, s.dtype, _get_sym(t), assumed_align=_align_for(s))
            for s, t in zip(in_sd, in_tags, strict=True)
        ]
        out_fake = [
            _make_fake_tensor_tagged(s.shape, s.dtype, _get_sym(t), assumed_align=_align_for(s))
            for s, t in zip(out_sd, out_tags, strict=True)
        ]
        compiled = _cute.compile(kernel_obj, fake_stream, *in_fake, *out_fake, options=compile_options)
        digest = hashlib.sha256(repr(compile_key).encode("utf-8")).hexdigest()[:24]
        target_name = f"ejkernel_cute_gr_{tag}_{digest}"
        _register_tvm_ffi_target(target_name, compiled)
        with _GR_CUTE_CACHE_LOCK:
            _GR_CUTE_COMPILED_CACHE[compile_key] = (target_name, compiled)
    else:
        target_name, _ = cached

    result_sd = out_sd[0] if len(out_sd) == 1 else out_sd
    try:
        return jax.ffi.ffi_call(
            target_name,
            result_shape_dtypes=result_sd,
            vmap_method="sequential",
        )
    except TypeError:
        return jax.ffi.ffi_call(
            target_name,
            result_shape_dtypes=result_sd,
        )
