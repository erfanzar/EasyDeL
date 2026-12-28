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

"""CPU-safe unit tests for the CUDA-Graph-compatible native Triton FFI launcher."""

from __future__ import annotations

import ctypes
import struct
import threading
import types

import ejkernel.callib._triton_call as triton_call_mod
import ejkernel.callib._triton_ffi as triton_ffi_mod
import jax.numpy as jnp
import pytest
from jax._src import core
from jax.interpreters import mlir

# Mirror XLA FFI C ABI structs from xla/ffi/api/c_api.h (API v0.4) to exercise the
# real compiled C++17 shared library deterministically with a mock CUDA driver.
_XLA_FFI_EXTENSION_METADATA = 1
_XLA_FFI_STAGE_INITIALIZE = 2
_XLA_FFI_STAGE_EXECUTE = 3
_XLA_FFI_ARG_BUFFER = 1
_XLA_FFI_RET_BUFFER = 1
_XLA_FFI_ATTR_SCALAR = 3
_XLA_FFI_ATTR_STRING = 4
_XLA_FFI_DTYPE_S64 = 5
_XLA_FFI_DTYPE_F32 = 11
_XLA_FFI_TRAIT_CMD_BUFFER_COMPATIBLE = 1
_XLA_FFI_ERR_INVALID_ARGUMENT = 3


class _InternalExtension(ctypes.Structure):
    pass


_InternalExtension._fields_ = [
    ("struct_size", ctypes.c_size_t),
    ("type", ctypes.c_int),
    ("next", ctypes.POINTER(_InternalExtension)),
]


class _ApiVersion(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.POINTER(_InternalExtension)),
        ("major_version", ctypes.c_int),
        ("minor_version", ctypes.c_int),
    ]


class _TypeId(ctypes.Structure):
    _fields_ = [("type_id", ctypes.c_int64)]


class _Metadata(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("api_version", _ApiVersion),
        ("traits", ctypes.c_uint32),
        ("state_type_id", _TypeId),
    ]


class _MetadataExtension(ctypes.Structure):
    _fields_ = [
        ("extension_base", _InternalExtension),
        ("metadata", ctypes.POINTER(_Metadata)),
    ]


class _ByteSpan(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_char_p), ("len", ctypes.c_size_t)]


class _Scalar(ctypes.Structure):
    _fields_ = [("dtype", ctypes.c_int), ("value", ctypes.c_void_p)]


class _Buffer(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.POINTER(_InternalExtension)),
        ("dtype", ctypes.c_int),
        ("data", ctypes.c_void_p),
        ("rank", ctypes.c_int64),
        ("dims", ctypes.POINTER(ctypes.c_int64)),
    ]


class _Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.POINTER(_InternalExtension)),
        ("size", ctypes.c_int64),
        ("types", ctypes.POINTER(ctypes.c_int)),
        ("args", ctypes.POINTER(ctypes.c_void_p)),
    ]


class _Rets(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.POINTER(_InternalExtension)),
        ("size", ctypes.c_int64),
        ("types", ctypes.POINTER(ctypes.c_int)),
        ("rets", ctypes.POINTER(ctypes.c_void_p)),
    ]


class _Attrs(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.POINTER(_InternalExtension)),
        ("size", ctypes.c_int64),
        ("types", ctypes.POINTER(ctypes.c_int)),
        ("names", ctypes.POINTER(ctypes.POINTER(_ByteSpan))),
        ("attrs", ctypes.POINTER(ctypes.c_void_p)),
    ]


class _ErrorCreateArgs(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.POINTER(_InternalExtension)),
        ("message", ctypes.c_char_p),
        ("errc", ctypes.c_int),
    ]


class _StreamGetArgs(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.POINTER(_InternalExtension)),
        ("ctx", ctypes.c_void_p),
        ("stream", ctypes.c_void_p),
    ]


class _DeviceOrdinalGetArgs(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.POINTER(_InternalExtension)),
        ("ctx", ctypes.c_void_p),
        ("device_ordinal", ctypes.c_int32),
    ]


_ERR_CREATE_CB = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.POINTER(_ErrorCreateArgs))
_STREAM_GET_CB = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.POINTER(_StreamGetArgs))
_DEV_ORD_GET_CB = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.POINTER(_DeviceOrdinalGetArgs))


class _FfiApi(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.POINTER(_InternalExtension)),
        ("api_version", _ApiVersion),
        ("internal_api", ctypes.c_void_p),
        ("XLA_FFI_Error_Create", _ERR_CREATE_CB),
        ("XLA_FFI_Error_GetDetails", ctypes.c_void_p),
        ("XLA_FFI_Error_Destroy", ctypes.c_void_p),
        ("XLA_FFI_Handler_Register", ctypes.c_void_p),
        ("XLA_FFI_Stream_Get", _STREAM_GET_CB),
        ("XLA_FFI_Type_Register", ctypes.c_void_p),
        ("XLA_FFI_InvokeContext_Get", ctypes.c_void_p),
        ("XLA_FFI_State_Set", ctypes.c_void_p),
        ("XLA_FFI_State_Get", ctypes.c_void_p),
        ("XLA_FFI_DeviceMemory_Allocate", ctypes.c_void_p),
        ("XLA_FFI_DeviceMemory_Free", ctypes.c_void_p),
        ("XLA_FFI_ThreadPool_Schedule", ctypes.c_void_p),
        ("XLA_FFI_ThreadPool_NumThreads", ctypes.c_void_p),
        ("XLA_FFI_Future_Create", ctypes.c_void_p),
        ("XLA_FFI_Future_SetAvailable", ctypes.c_void_p),
        ("XLA_FFI_Future_SetError", ctypes.c_void_p),
        ("XLA_FFI_RunId_Get", ctypes.c_void_p),
        ("XLA_FFI_DeviceOrdinal_Get", _DEV_ORD_GET_CB),
        ("XLA_FFI_InvokeContext_FindExtension", ctypes.c_void_p),
    ]


class _CallFrame(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.POINTER(_InternalExtension)),
        ("api", ctypes.POINTER(_FfiApi)),
        ("ctx", ctypes.c_void_p),
        ("stage", ctypes.c_int),
        ("args", _Args),
        ("rets", _Rets),
        ("attrs", _Attrs),
        ("future", ctypes.c_void_p),
    ]


class _EjkCudaDriverApi(ctypes.Structure):
    _fields_ = [
        ("cuCtxGetCurrent", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))),
        ("cuCtxGetDevice", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_int))),
        ("cuDeviceGet", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int)),
        ("cuDevicePrimaryCtxRetain", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int)),
        ("cuDevicePrimaryCtxRelease", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int)),
        ("cuCtxPushCurrent", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)),
        ("cuCtxPopCurrent", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))),
        ("cuModuleLoadData", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p)),
        (
            "cuModuleLoadDataEx",
            ctypes.CFUNCTYPE(
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_char_p,
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_void_p),
            ),
        ),
        (
            "cuModuleGetFunction",
            ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p),
        ),
        ("cuFuncSetAttribute", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int)),
        (
            "cuLaunchKernel",
            ctypes.CFUNCTYPE(
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
            ),
        ),
        (
            "cuMemsetD8Async",
            ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t, ctypes.c_void_p),
        ),
        ("cuThreadExchangeStreamCaptureMode", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_int))),
        ("cuGetErrorName", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p))),
    ]


class _InvokeCtxData(ctypes.Structure):
    _fields_ = [("stream", ctypes.c_void_p), ("device_ordinal", ctypes.c_int32)]


@pytest.mark.cpu_ok
def test_count_ptx_entry_params_handles_triton_versions_and_rejects_tma_structs():
    ptx_v2 = """
    .version 8.4
    .visible .entry add_kernel(
        .param .u64 add_kernel_param_0,
        .param .u64 add_kernel_param_1,
        .param .u32 add_kernel_param_2
    )
    .maxntid 128, 1, 1
    {
        .param .u32 local_call_param;
        ret;
    }
    """
    assert triton_ffi_mod.count_ptx_entry_params(ptx_v2, "add_kernel") == 3
    assert triton_ffi_mod.count_ptx_entry_params(ptx_v2, "missing_kernel") is None

    ptx_v36 = """
    .visible .entry gmm_kernel(
        .param .u64 .ptr .global .align 16 gmm_kernel_param_0, // lhs
        .param .u64 .ptr .global .align 16 gmm_kernel_param_1, /* rhs */
        .param .u64 gmm_kernel_param_2,
        .param .u64 gmm_kernel_param_3
    ) { ret; }
    """
    assert triton_ffi_mod.count_ptx_entry_params(ptx_v36, "gmm_kernel") == 4

    ptx_empty = ".visible .entry noop_kernel() { ret; }"
    assert triton_ffi_mod.count_ptx_entry_params(ptx_empty, "noop_kernel") == 0

    ptx_tma = """
    .visible .entry tma_kernel(
        .param .align 64 .b8 tma_kernel_param_0[128],
        .param .u64 tma_kernel_param_1
    ) { ret; }
    """
    assert triton_ffi_mod.count_ptx_entry_params(ptx_tma, "tma_kernel") is None


@pytest.mark.cpu_ok
def test_pack_scalar_bits_all_types():
    assert triton_ffi_mod.pack_scalar_bits(True, "B") == 1
    assert triton_ffi_mod.pack_scalar_bits(False, "i1") == 0
    assert struct.unpack("<i", struct.pack("<Q", triton_ffi_mod.pack_scalar_bits(-42, "i32"))[:4])[0] == -42
    u32_bits = triton_ffi_mod.pack_scalar_bits(0xDEADBEEF, "u32")
    assert struct.unpack("<I", struct.pack("<Q", u32_bits)[:4])[0] == 0xDEADBEEF
    assert struct.unpack("<q", struct.pack("<Q", triton_ffi_mod.pack_scalar_bits(-(1 << 40), "i64")))[0] == -(1 << 40)
    assert struct.unpack("<f", struct.pack("<Q", triton_ffi_mod.pack_scalar_bits(1.25, "fp32"))[:4])[0] == pytest.approx(
        1.25
    )
    assert struct.unpack("<d", struct.pack("<Q", triton_ffi_mod.pack_scalar_bits(-3.5, "fp64")))[0] == pytest.approx(
        -3.5
    )


def _make_call_frame(
    *,
    api: _FfiApi,
    ctx_data: _InvokeCtxData,
    stage: int,
    spec_bytes: bytes,
    spec_hash: int,
    in_ptrs: list[int],
    out_ptrs: list[int],
):
    """Build a valid XLA_FFI_CallFrame and keep all backing ctypes buffers alive."""
    keep_alive: list[object] = []

    dims_arr = (ctypes.c_int64 * 1)(16)
    keep_alive.append(dims_arr)

    in_bufs = [_Buffer(ctypes.sizeof(_Buffer), None, _XLA_FFI_DTYPE_F32, ptr, 1, dims_arr) for ptr in in_ptrs]
    out_bufs = [_Buffer(ctypes.sizeof(_Buffer), None, _XLA_FFI_DTYPE_F32, ptr, 1, dims_arr) for ptr in out_ptrs]
    keep_alive.extend(in_bufs)
    keep_alive.extend(out_bufs)

    arg_types = (ctypes.c_int * max(1, len(in_bufs)))(*([_XLA_FFI_ARG_BUFFER] * len(in_bufs)))
    arg_ptrs = (ctypes.c_void_p * max(1, len(in_bufs)))(*[ctypes.addressof(b) for b in in_bufs])
    ret_types = (ctypes.c_int * max(1, len(out_bufs)))(*([_XLA_FFI_RET_BUFFER] * len(out_bufs)))
    ret_ptrs = (ctypes.c_void_p * max(1, len(out_bufs)))(*[ctypes.addressof(b) for b in out_bufs])
    keep_alive.extend([arg_types, arg_ptrs, ret_types, ret_ptrs])

    # Attributes MUST be sorted alphabetically by name: "spec" < "spec_hash".
    n0_raw = b"spec"
    n1_raw = b"spec_hash"
    n0 = _ByteSpan(n0_raw, len(n0_raw))
    n1 = _ByteSpan(n1_raw, len(n1_raw))
    spec_buf = ctypes.create_string_buffer(spec_bytes, len(spec_bytes))
    spec_span = _ByteSpan(ctypes.cast(spec_buf, ctypes.c_char_p), len(spec_bytes))
    hash_val = ctypes.c_int64(spec_hash)
    hash_scalar = _Scalar(_XLA_FFI_DTYPE_S64, ctypes.addressof(hash_val))

    attr_types = (ctypes.c_int * 2)(_XLA_FFI_ATTR_STRING, _XLA_FFI_ATTR_SCALAR)
    attr_names = (ctypes.POINTER(_ByteSpan) * 2)(ctypes.pointer(n0), ctypes.pointer(n1))
    attr_vals = (ctypes.c_void_p * 2)(ctypes.addressof(spec_span), ctypes.addressof(hash_scalar))
    keep_alive.extend(
        [n0_raw, n1_raw, n0, n1, spec_buf, spec_span, hash_val, hash_scalar, attr_types, attr_names, attr_vals]
    )

    frame = _CallFrame(
        struct_size=_CallFrame.attrs.offset + _CallFrame.attrs.size,
        extension_start=None,
        api=ctypes.pointer(api),
        ctx=ctypes.addressof(ctx_data),
        stage=stage,
        args=_Args(ctypes.sizeof(_Args), None, len(in_bufs), arg_types, arg_ptrs),
        rets=_Rets(ctypes.sizeof(_Rets), None, len(out_bufs), ret_types, ret_ptrs),
        attrs=_Attrs(ctypes.sizeof(_Attrs), None, 2, attr_types, attr_names, attr_vals),
        future=None,
    )
    return frame, keep_alive


@pytest.mark.cpu_ok
def test_compiled_triton_ffi_runtime_metadata_init_exec_and_multigpu(tmp_path):
    """Compile the real C++17 FFI .so and verify metadata, capture safety, zeroing, params, and 8-GPU concurrency."""
    lib = triton_ffi_mod.load_triton_ffi_library(cache_dir=tmp_path)
    init_fn = lib.ejk_triton_ffi_initialize
    init_fn.argtypes = [ctypes.c_void_p]
    init_fn.restype = ctypes.c_void_p
    exec_fn = lib.ejk_triton_ffi_execute
    exec_fn.argtypes = [ctypes.c_void_p]
    exec_fn.restype = ctypes.c_void_p
    set_drv = lib.ejk_triton_ffi_set_driver_api
    set_drv.argtypes = [ctypes.c_void_p]
    reset_state = lib.ejk_triton_ffi_reset_state_for_test

    errors_seen: list[tuple[int, str]] = []

    @_ERR_CREATE_CB
    def _err_create(args_ptr):
        a = args_ptr.contents
        errors_seen.append((int(a.errc), a.message.decode("utf-8", errors="replace")))
        return 0x1234  # non-null sentinel error pointer

    @_STREAM_GET_CB
    def _stream_get(args_ptr):
        ctx_obj = ctypes.cast(args_ptr.contents.ctx, ctypes.POINTER(_InvokeCtxData)).contents
        args_ptr.contents.stream = ctx_obj.stream
        return None

    @_DEV_ORD_GET_CB
    def _dev_ord_get(args_ptr):
        ctx_obj = ctypes.cast(args_ptr.contents.ctx, ctypes.POINTER(_InvokeCtxData)).contents
        args_ptr.contents.device_ordinal = ctx_obj.device_ordinal
        return None

    ffi_api = _FfiApi()
    ffi_api.struct_size = ctypes.sizeof(_FfiApi)
    ffi_api.api_version = _ApiVersion(ctypes.sizeof(_ApiVersion), None, 0, 4)
    ffi_api.XLA_FFI_Error_Create = _err_create
    ffi_api.XLA_FFI_Stream_Get = _stream_get
    ffi_api.XLA_FFI_DeviceOrdinal_Get = _dev_ord_get

    # 1. Verify XLA_FFI_Extension_Metadata reports COMMAND_BUFFER_COMPATIBLE on BOTH handlers.
    for handler in (init_fn, exec_fn):
        meta = _Metadata(struct_size=ctypes.sizeof(_Metadata))
        ext = _MetadataExtension(
            extension_base=_InternalExtension(ctypes.sizeof(_MetadataExtension), _XLA_FFI_EXTENSION_METADATA, None),
            metadata=ctypes.pointer(meta),
        )
        mframe = _CallFrame(
            struct_size=_CallFrame.attrs.offset + _CallFrame.attrs.size,
            extension_start=ctypes.cast(ctypes.pointer(ext), ctypes.POINTER(_InternalExtension)),
            api=ctypes.pointer(ffi_api),
        )
        err = handler(ctypes.byref(mframe))
        assert err is None, errors_seen
        assert meta.api_version.major_version == 0
        assert meta.api_version.minor_version == 4
        assert (meta.traits & _XLA_FFI_TRAIT_CMD_BUFFER_COMPATIBLE) == _XLA_FFI_TRAIT_CMD_BUFFER_COMPATIBLE

    # 2. Wire mock CUDA driver and verify full INITIALIZE + EXECUTE + zeroed_outputs + interleaved scalars.
    lock = threading.Lock()
    events: list[tuple] = []
    thread_local = threading.local()
    next_mod_id = [0x2000]
    next_fn_id = [0x3000]
    capture_mode_transitions: list[tuple[int, int]] = []
    expected_nparams = [8]

    def _cur_ctx():
        return getattr(thread_local, "ctx", 0xA000)

    def _cur_dev():
        return getattr(thread_local, "dev", 0)

    drv = _EjkCudaDriverApi(
        cuCtxGetCurrent=ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))(
            lambda out: (out.__setitem__(0, _cur_ctx()), 0)[1]
        ),
        cuCtxGetDevice=ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_int))(
            lambda out: (out.__setitem__(0, _cur_dev()), 0)[1]
        ),
        cuDeviceGet=ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int)(
            lambda out, ord_v: (out.__setitem__(0, ord_v), 0)[1]
        ),
        cuDevicePrimaryCtxRetain=ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int)(
            lambda out, dev: (out.__setitem__(0, 0xA000 + dev), 0)[1]
        ),
        cuDevicePrimaryCtxRelease=ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int)(lambda dev: 0),
        cuCtxPushCurrent=ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)(
            lambda ctx: (setattr(thread_local, "prev_ctx", _cur_ctx()), setattr(thread_local, "ctx", ctx), 0)[2]
        ),
        cuCtxPopCurrent=ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))(
            lambda out: (
                out.__setitem__(0, _cur_ctx()),
                setattr(thread_local, "ctx", getattr(thread_local, "prev_ctx", 0)),
                0,
            )[2]
        ),
        cuModuleLoadData=ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p)(
            lambda out, ptx: _mock_load_mod(lock, events, next_mod_id, out, ptx, _cur_ctx())
        ),
        cuModuleLoadDataEx=ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_void_p),
        )(lambda *a: 0),
        cuModuleGetFunction=ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p
        )(lambda out, mod, name: _mock_get_fn(lock, events, next_fn_id, out, mod, name)),
        cuFuncSetAttribute=ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int)(
            lambda fn, attr, val: _mock_set_attr(lock, events, fn, attr, val)
        ),
        cuLaunchKernel=ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        )(
            lambda fn, gx, gy, gz, bx, by, bz, smem, stream, params, extra: _mock_launch(
                lock, events, fn, (gx, gy, gz), (bx, by, bz), smem, stream, params, expected_nparams[0]
            )
        ),
        cuMemsetD8Async=ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t, ctypes.c_void_p
        )(lambda ptr, uc, nbytes, stream: _mock_memset(lock, events, ptr, uc, nbytes, stream)),
        cuThreadExchangeStreamCaptureMode=ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_int))(
            lambda mode_ptr: _mock_exchange_capture(lock, capture_mode_transitions, thread_local, mode_ptr)
        ),
        cuGetErrorName=ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p))(lambda r, o: 0),
    )

    reset_state()
    set_drv(ctypes.byref(drv))
    try:
        # Layout: in0 (align=16), scalar_i32(-7), in1 (align=4), scalar_fp32(1.5),
        #         out0 (align=16, zero=512), out1 (align=16, zero=0), + 2 trailing null scratch ptrs!
        params = [
            (triton_ffi_mod.PARAM_KIND_IN_BUF, 0, 16, 0, 0),
            (triton_ffi_mod.PARAM_KIND_SCALAR, 0, 0, 0, triton_ffi_mod.pack_scalar_bits(-7, "i32")),
            (triton_ffi_mod.PARAM_KIND_IN_BUF, 1, 0, 0, 0),
            (triton_ffi_mod.PARAM_KIND_SCALAR, 0, 0, 0, triton_ffi_mod.pack_scalar_bits(1.5, "fp32")),
            (triton_ffi_mod.PARAM_KIND_OUT_BUF, 0, 16, 512, 0),
            (triton_ffi_mod.PARAM_KIND_OUT_BUF, 1, 16, 0, 0),
        ]
        spec_bytes, spec_hash = triton_ffi_mod.encode_triton_ffi_spec(
            module_cache_key="mod_key_0",
            kernel_name="test_k",
            ptx=".visible .entry test_k() { ret; }",
            grid=(16, 2, 1),
            num_warps=8,
            shared_mem_bytes=98304,  # > 48 KiB -> must call cuFuncSetAttribute(8, 98304)
            num_in_bufs=2,
            num_out_bufs=2,
            params=params,
            extra_null_ptrs=2,
        )

        thread_local.ctx = 0xA000
        thread_local.dev = 0
        ctx_data = _InvokeCtxData(stream=0x5550, device_ordinal=0)

        # INITIALIZE loads module once and sets dynamic shared mem attribute.
        init_frame, _ka1 = _make_call_frame(
            api=ffi_api,
            ctx_data=ctx_data,
            stage=_XLA_FFI_STAGE_INITIALIZE,
            spec_bytes=spec_bytes,
            spec_hash=spec_hash,
            in_ptrs=[],
            out_ptrs=[],
        )
        assert init_fn(ctypes.byref(init_frame)) is None
        assert [e[0] for e in events] == ["load_mod", "get_fn", "set_attr"]
        assert events[2][2:] == (8, 98304)

        # Second INITIALIZE on same device is a no-op (cached).
        assert init_fn(ctypes.byref(init_frame)) is None
        assert len(events) == 3

        # EXECUTE issues cuMemsetD8Async BEFORE cuLaunchKernel and packs all 8 params accurately.
        events.clear()
        exec_frame, _ka2 = _make_call_frame(
            api=ffi_api,
            ctx_data=ctx_data,
            stage=_XLA_FFI_STAGE_EXECUTE,
            spec_bytes=spec_bytes,
            spec_hash=spec_hash,
            in_ptrs=[0x10000, 0x20004],
            out_ptrs=[0x30000, 0x40000],
        )
        assert exec_fn(ctypes.byref(exec_frame)) is None
        assert [e[0] for e in events] == ["memset", "launch"]
        assert events[0] == ("memset", 0x30000, 0, 512, 0x5550)
        _, _fn, grid, block, smem, stream, unpacked = events[1]
        assert grid == (16, 2, 1)
        assert block == (256, 1, 1)
        assert smem == 98304
        assert stream == 0x5550
        assert unpacked[0] == 0x10000
        assert struct.unpack("<i", struct.pack("<Q", unpacked[1])[:4])[0] == -7
        assert unpacked[2] == 0x20004
        assert struct.unpack("<f", struct.pack("<Q", unpacked[3])[:4])[0] == pytest.approx(1.5)
        assert unpacked[4] == 0x30000
        assert unpacked[5] == 0x40000
        assert unpacked[6] == 0
        assert unpacked[7] == 0

        # Misaligned 16B pointer triggers INVALID_ARGUMENT error.
        errors_seen.clear()
        bad_frame, _ka3 = _make_call_frame(
            api=ffi_api,
            ctx_data=ctx_data,
            stage=_XLA_FFI_STAGE_EXECUTE,
            spec_bytes=spec_bytes,
            spec_hash=spec_hash,
            in_ptrs=[0x10004, 0x20004],
            out_ptrs=[0x30000, 0x40000],
        )
        assert exec_fn(ctypes.byref(bad_frame)) is not None
        assert errors_seen and errors_seen[-1][0] == _XLA_FFI_ERR_INVALID_ARGUMENT

        # Empty grid (gx=0) still runs cuMemsetD8Async for zeroed_outputs and skips cuLaunchKernel.
        events.clear()
        empty_bytes, empty_hash = triton_ffi_mod.encode_triton_ffi_spec(
            module_cache_key="mod_key_0",
            kernel_name="test_k",
            ptx=".visible .entry test_k() { ret; }",
            grid=(0, 1, 1),
            num_warps=4,
            shared_mem_bytes=0,
            num_in_bufs=2,
            num_out_bufs=2,
            params=params,
            extra_null_ptrs=2,
        )
        empty_frame, _ka4 = _make_call_frame(
            api=ffi_api,
            ctx_data=ctx_data,
            stage=_XLA_FFI_STAGE_EXECUTE,
            spec_bytes=empty_bytes,
            spec_hash=empty_hash,
            in_ptrs=[0x10000, 0x20004],
            out_ptrs=[0x30000, 0x40000],
        )
        assert exec_fn(ctypes.byref(empty_frame)) is None
        assert [e[0] for e in events] == ["memset"]

        # Cold EXECUTE (no prior INITIALIZE) brackets cuModuleLoadData with RELAXED capture mode and restores mode.
        events.clear()
        capture_mode_transitions.clear()
        thread_local.capture_mode = 0  # CU_STREAM_CAPTURE_MODE_GLOBAL
        expected_nparams[0] = 2
        cold_bytes, cold_hash = triton_ffi_mod.encode_triton_ffi_spec(
            module_cache_key="mod_key_cold",
            kernel_name="cold_k",
            ptx=".visible .entry cold_k() { ret; }",
            grid=(1, 1, 1),
            num_warps=4,
            shared_mem_bytes=0,
            num_in_bufs=1,
            num_out_bufs=1,
            params=[
                (triton_ffi_mod.PARAM_KIND_IN_BUF, 0, 16, 0, 0),
                (triton_ffi_mod.PARAM_KIND_OUT_BUF, 0, 16, 0, 0),
            ],
            extra_null_ptrs=0,
        )
        cold_frame, _ka5 = _make_call_frame(
            api=ffi_api,
            ctx_data=ctx_data,
            stage=_XLA_FFI_STAGE_EXECUTE,
            spec_bytes=cold_bytes,
            spec_hash=cold_hash,
            in_ptrs=[0x10000],
            out_ptrs=[0x20000],
        )
        assert exec_fn(ctypes.byref(cold_frame)) is None
        assert capture_mode_transitions == [(0, 2), (2, 0)]
        assert thread_local.capture_mode == 0

        # 8-thread concurrent multi-GPU INITIALIZE + EXECUTE on devices 0..7 has zero races.
        events.clear()
        expected_nparams[0] = 2
        mg_bytes, mg_hash = triton_ffi_mod.encode_triton_ffi_spec(
            module_cache_key="mod_key_8gpu",
            kernel_name="mg_k",
            ptx=".visible .entry mg_k() { ret; }",
            grid=(4, 1, 1),
            num_warps=4,
            shared_mem_bytes=0,
            num_in_bufs=1,
            num_out_bufs=1,
            params=[
                (triton_ffi_mod.PARAM_KIND_IN_BUF, 0, 16, 0, 0),
                (triton_ffi_mod.PARAM_KIND_OUT_BUF, 0, 16, 0, 0),
            ],
            extra_null_ptrs=0,
        )
        barrier = threading.Barrier(8)
        thread_errs: list[Exception] = []

        def _worker(dev_id: int):
            try:
                thread_local.ctx = 0xB000 + dev_id
                thread_local.dev = dev_id
                c_data = _InvokeCtxData(stream=0x6000 + dev_id, device_ordinal=dev_id)
                i_frame, _ka_i = _make_call_frame(
                    api=ffi_api,
                    ctx_data=c_data,
                    stage=_XLA_FFI_STAGE_INITIALIZE,
                    spec_bytes=mg_bytes,
                    spec_hash=mg_hash,
                    in_ptrs=[],
                    out_ptrs=[],
                )
                e_frame, _ka_e = _make_call_frame(
                    api=ffi_api,
                    ctx_data=c_data,
                    stage=_XLA_FFI_STAGE_EXECUTE,
                    spec_bytes=mg_bytes,
                    spec_hash=mg_hash,
                    in_ptrs=[0x50000 + dev_id * 0x100],
                    out_ptrs=[0x60000 + dev_id * 0x100],
                )
                barrier.wait()
                assert init_fn(ctypes.byref(i_frame)) is None
                for _ in range(4):
                    assert exec_fn(ctypes.byref(e_frame)) is None
            except Exception as exc:
                thread_errs.append(exc)

        threads = [threading.Thread(target=_worker, args=(d,)) for d in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not thread_errs
        loaded_ctxs = sorted(e[2] for e in events if e[0] == "load_mod")
        assert loaded_ctxs == [0xB000 + d for d in range(8)]
        assert sum(1 for e in events if e[0] == "launch") == 32
    finally:
        set_drv(None)
        reset_state()


def _mock_load_mod(lock, events, next_mod_id, out, ptx, ctx):
    with lock:
        mid = next_mod_id[0]
        next_mod_id[0] += 1
        out[0] = mid
        events.append(("load_mod", mid, ctx))
    return 0


def _mock_get_fn(lock, events, next_fn_id, out, mod, name):
    with lock:
        fid = next_fn_id[0]
        next_fn_id[0] += 1
        out[0] = fid
        events.append(("get_fn", fid, name.decode("utf-8")))
    return 0


def _mock_set_attr(lock, events, fn, attr, val):
    with lock:
        events.append(("set_attr", fn, int(attr), int(val)))
    return 0


def _mock_memset(lock, events, ptr, uc, nbytes, stream):
    with lock:
        events.append(("memset", int(ptr), int(uc), int(nbytes), int(stream)))
    return 0


def _mock_launch(lock, events, fn, grid, block, smem, stream, params, n_params):
    unpacked = [ctypes.cast(params[i], ctypes.POINTER(ctypes.c_uint64)).contents.value for i in range(n_params)]
    with lock:
        events.append(("launch", fn, grid, block, int(smem), int(stream), unpacked))
    return 0


def _mock_exchange_capture(lock, transitions, thread_local, mode_ptr):
    prev = getattr(thread_local, "capture_mode", 0)
    new_mode = int(mode_ptr[0])
    thread_local.capture_mode = new_mode
    mode_ptr[0] = prev
    with lock:
        transitions.append((prev, new_mode))
    return 0


@pytest.mark.cpu_ok
def test_triton_kernel_call_lowering_selects_cmd_buffer_ffi_and_fallbacks(monkeypatch):
    """Verify triton_kernel_call_lowering picks ejk_triton_launch_ffi (v4) on CUDA and falls back safely."""
    ffi_calls: list[dict] = []

    class FakeJITFunction:
        def __init__(self, arg_names):
            self.arg_names = arg_names
            self.fn = types.SimpleNamespace(__name__="fake_k")
            self.__module__ = "test_mod"

    class FakeConfig:
        def __init__(self, kwargs, num_warps=4, num_stages=3, num_ctas=1):
            self.kwargs = kwargs
            self.num_warps = num_warps
            self.num_stages = num_stages
            self.num_ctas = num_ctas

    class FakeKernelCall:
        def __init__(self, kernel, gx, gy, gz, params):
            self.kernel = kernel
            self.gx, self.gy, self.gz = gx, gy, gz
            self.params = params

        def to_proto(self, name, meta):
            return b"proto"

    fake_triton = types.SimpleNamespace(JITFunction=FakeJITFunction, Config=FakeConfig)
    fake_lib = types.SimpleNamespace(
        create_array_parameter=lambda z, a: ("arr", z, a),
        create_scalar_parameter=lambda v, d: ("sca", v, d),
        TritonKernelCall=FakeKernelCall,
    )

    def _fake_ffi_lowering(target_name, *, api_version, backend_config, operand_output_aliases):
        ffi_calls.append(
            {
                "target": target_name,
                "api_version": api_version,
                "backend_config": backend_config,
                "aliases": operand_output_aliases,
            }
        )
        return lambda ctx, *args: ("lowered", target_name, api_version)

    monkeypatch.setattr(triton_call_mod, "triton", fake_triton)
    monkeypatch.setattr(triton_call_mod, "triton_kernel_call_lib", fake_lib)
    monkeypatch.setattr(triton_call_mod.jax.ffi, "ffi_lowering", _fake_ffi_lowering)
    monkeypatch.setattr(triton_call_mod, "_TRITON_FFI_PLATFORMS", frozenset({"cuda"}))
    monkeypatch.setattr(triton_call_mod, "ensure_triton_ffi_registered", lambda: True)

    def _run_lowering(*, platform: str, global_scratch: int = 0, num_ctas: int = 1, ffi_ready: bool = True):
        monkeypatch.setattr(triton_call_mod, "ensure_triton_ffi_registered", lambda: ffi_ready)
        k_obj = types.SimpleNamespace(global_scratch_size=global_scratch)
        ptx = (
            ".visible .entry add_k("
            ".param .u64 p0, .param .u32 p1, .param .u64 p2, .param .u64 scratch0, .param .u64 scratch1"
            ") { ret; }"
        )
        triton_call_mod._record_kernel_meta(
            k_obj,
            triton_call_mod._CompiledKernelMeta(
                cache_key="k_cache",
                name="add_k",
                binary=ptx,
                num_warps=4,
                num_ctas=num_ctas,
                shared_mem_bytes=16384,
                cluster_dims=(num_ctas, 1, 1) if num_ctas > 1 else (0, 0, 0),
                global_scratch_size=global_scratch,
            ),
        )
        monkeypatch.setattr(
            triton_call_mod,
            "get_or_create_triton_kernel",
            lambda *a, **kw: (k_obj, {(0,): [["tt.divisibility", 16]], (1,): [], (2,): [["tt.divisibility", 16]]}),
        )
        ctx = types.SimpleNamespace(
            avals_in=[core.ShapedArray((16,), jnp.float32)],
            avals_out=[core.ShapedArray((16,), jnp.float32)],
            module_context=types.SimpleNamespace(platforms=[platform]),
        )
        fn = FakeJITFunction(["x_ptr", "n_elem", "out_ptr"])
        with mlir.ir.Context():
            return triton_call_mod.triton_kernel_call_lowering(
                lambda d, cc: None,
                ctx,
                "arg0",
                fn=fn,
                scalar_args=[(1, "i32", 16)],
                name="add_k",
                custom_call_target_name="triton_kernel_call",
                out_shapes=[core.ShapedArray((16,), jnp.float32)],
                grid=(1, 1, 1),
                num_warps=4,
                num_stages=3,
                num_ctas=num_ctas,
                device=0,
                compute_capability=103,
                enable_fp_fusion=True,
                input_output_aliases=((0, 0),),
                zeroed_outputs=(0,),
                debug=False,
                serialized_metadata=b"",
            )

    # 1. Standard CUDA single-config kernel -> ejk_triton_launch_ffi (api_version=4)
    _run_lowering(platform="cuda")
    assert ffi_calls[-1]["target"] == triton_ffi_mod.TRITON_FFI_TARGET_NAME
    assert ffi_calls[-1]["api_version"] == 4
    assert set(ffi_calls[-1]["backend_config"].keys()) == {"spec", "spec_hash"}
    assert ffi_calls[-1]["aliases"] == {0: 0}

    # 2. ROCm -> legacy api_version=2 fallback
    _run_lowering(platform="rocm")
    assert ffi_calls[-1]["target"] == "triton_kernel_call"
    assert ffi_calls[-1]["api_version"] == 2

    # 3. global_scratch_size > 0 -> jaxlib triton_kernel_call_ffi
    _run_lowering(platform="cuda", global_scratch=256)
    assert ffi_calls[-1]["target"] == "triton_kernel_call_ffi"
    assert ffi_calls[-1]["api_version"] == 4

    # 4. num_ctas > 1 -> legacy fallback
    _run_lowering(platform="cuda", num_ctas=2)
    assert ffi_calls[-1]["target"] == "triton_kernel_call"
    assert ffi_calls[-1]["api_version"] == 2

    # 5. Unavailable C++ toolchain (ensure_triton_ffi_registered=False) -> legacy fallback
    _run_lowering(platform="cuda", ffi_ready=False)
    assert ffi_calls[-1]["target"] == "triton_kernel_call"
    assert ffi_calls[-1]["api_version"] == 2


@pytest.mark.cpu_ok
def test_ensure_triton_ffi_registered_and_xla_cpp_bundle_registration(tmp_path):
    """Verify ensure_triton_ffi_registered probes libcuda cleanly, has no deadlock, and passes XLA C++ validation."""
    import ctypes

    import jax
    from jaxlib import xla_client

    lib = triton_ffi_mod.load_triton_ffi_library(cache_dir=tmp_path)
    probe = lib.ejk_triton_ffi_probe_driver
    probe.restype = ctypes.c_int
    has_cuda_driver = probe() == 0

    # Real end-to-end compile + probe + register on CUDA platform (must not deadlock on _BUILD_LOCK).
    # Without libcuda.so.1 (e.g. CPU-only host / macOS), registration returns False cleanly to fall back.
    assert triton_ffi_mod.ensure_triton_ffi_registered() is has_cuda_driver
    assert triton_ffi_mod.ensure_triton_ffi_registered() is has_cuda_driver

    # Also register the compiled handler bundle against XLA's live Host/CPU C++ FFI registry so
    # XLA's own C++ metadata/API-version/traits check validates both initialize and execute capsules.
    traits = xla_client.CustomCallTargetTraits.COMMAND_BUFFER_COMPATIBLE
    jax.ffi.register_ffi_target(
        "__ejk_triton_ffi_registration_probe",
        {
            "initialize": jax.ffi.pycapsule(lib.ejk_triton_ffi_initialize),
            "execute": jax.ffi.pycapsule(lib.ejk_triton_ffi_execute),
        },
        platform="cpu",
        api_version=1,
        traits=traits,
    )
