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

"""CUDA-Graph-compatible (``api_version=4``, ``kCmdBufferCompatible``) Triton FFI runtime.

Legacy ``triton_kernel_call`` lowers via untyped ``api_version=2`` XLA custom
calls, which XLA:GPU cannot capture inside CUDA Graphs (command buffers). Every
``triton_call`` therefore shatters an XLA decode graph into host-dispatched
segments.

This module provides a tiny, self-contained C++17 XLA FFI handler
(``ejk_triton_launch_ffi``) built lazily against ``jax.ffi.include_dir()`` and
dynamically linked to ``libcuda.so.1`` via ``dlopen``/``dlsym`` (no ``nvcc``,
``CMake``, or ``cuda.h`` required at build time):

- **``XLA_FFI_ExecutionStage_INITIALIZE``**: Parses the self-contained binary
  launch specification and loads the PTX module + ``CUfunction`` (including
  ``CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`` for ``> 48 KiB`` shared
  memory) onto each target GPU's CUDA context *before* XLA begins
  ``cudaStreamBeginCapture``.
- **``XLA_FFI_ExecutionStage_EXECUTE``** (marked
  ``XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE``): Performs an ``O(1)``
  lock-free atomic lookup of the launch spec and per-device ``CUfunction``,
  emits stream-ordered ``cuMemsetD8Async`` for any ``zeroed_outputs``, and
  dispatches ``cuLaunchKernel`` on the XLA-provided ``CUstream``. Zero host
  allocations, zero synchronizations, zero Python GIL acquisitions, and full
  multi-GPU ``jax.shard_map`` + persistent compilation cache compatibility.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform as py_platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jax
from jaxlib import xla_client

from ._utils import get_cache_dir

TRITON_FFI_TARGET_NAME = "ejk_triton_launch_ffi"

PARAM_KIND_IN_BUF = 0
PARAM_KIND_OUT_BUF = 1
PARAM_KIND_SCALAR = 2

_SPEC_MAGIC = b"EJKTRI01"
_SPEC_VERSION = 1

# Header: magic[8], version(u32), module_hash(u64), gx, gy, gz, bx, shared_mem,
#         extra_null_ptrs, num_in_bufs, num_out_bufs, num_params, name_len, ptx_len
_HEADER_STRUCT = struct.Struct("<8sIQIIIIIIIIIII")
# ParamDesc (32 bytes): kind(u8), pad(3), idx(u32), align(u32), pad(4), zero_bytes(u64), scalar_bits(u64)
_PARAM_STRUCT = struct.Struct("<B3xII4xQQ")

_TRITON_FFI_RUNTIME_CPP = r"""
#include <atomic>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "xla/ffi/api/ffi.h"

namespace {

using xla::ffi::AnyBuffer;
using xla::ffi::DeviceOrdinal;
using xla::ffi::Error;
using xla::ffi::Ffi;
using xla::ffi::PlatformStream;
using xla::ffi::RemainingArgs;
using xla::ffi::RemainingRets;
using xla::ffi::Traits;

using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUdeviceptr = uint64_t;

constexpr CUresult kCudaSuccess = 0;
constexpr int kCuFuncAttrMaxDynamicSharedSizeBytes = 8;
constexpr int kCuStreamCaptureModeRelaxed = 2;
constexpr int kCuJitErrorLogBuffer = 5;
constexpr int kCuJitErrorLogBufferSizeBytes = 6;
constexpr uint32_t kDefaultDynamicSharedMemLimit = 48u * 1024u;
constexpr int kMaxFastDevices = 64;
constexpr size_t kFastSpecSlots = 4096;
constexpr size_t kStackParamSlots = 64;

constexpr uint8_t kParamInBuf = 0;
constexpr uint8_t kParamOutBuf = 1;
constexpr uint8_t kParamScalar = 2;

extern "C" struct EjkCudaDriverApi {
  CUresult (*cuCtxGetCurrent)(CUcontext*);
  CUresult (*cuCtxGetDevice)(CUdevice*);
  CUresult (*cuDeviceGet)(CUdevice*, int);
  CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice);
  CUresult (*cuDevicePrimaryCtxRelease)(CUdevice);
  CUresult (*cuCtxPushCurrent)(CUcontext);
  CUresult (*cuCtxPopCurrent)(CUcontext*);
  CUresult (*cuModuleLoadData)(CUmodule*, const void*);
  CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, int*, void**);
  CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
  CUresult (*cuFuncSetAttribute)(CUfunction, int, int);
  CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                             unsigned int, unsigned int, unsigned int, unsigned int,
                             CUstream, void**, void**);
  CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream);
  CUresult (*cuThreadExchangeStreamCaptureMode)(int*);
  CUresult (*cuGetErrorName)(CUresult, const char**);
};

std::mutex g_driver_mu;
EjkCudaDriverApi g_driver = {};
std::atomic<bool> g_driver_ready{false};

template <typename FnPtr>
void LoadDriverSym(void* handle, FnPtr* out, const char* primary, const char* fallback = nullptr) {
  void* sym = dlsym(handle, primary);
  if (!sym && fallback) {
    sym = dlsym(handle, fallback);
  }
  *out = reinterpret_cast<FnPtr>(sym);
}

Error EnsureDriverLoaded() {
  if (g_driver_ready.load(std::memory_order_acquire)) {
    return Error::Success();
  }
  std::lock_guard<std::mutex> lock(g_driver_mu);
  if (g_driver_ready.load(std::memory_order_relaxed)) {
    return Error::Success();
  }
  void* handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!handle) {
    handle = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
  }
  if (!handle) {
    return Error::Internal("ejk_triton_launch_ffi: failed to dlopen libcuda.so.1");
  }
  LoadDriverSym(handle, &g_driver.cuCtxGetCurrent, "cuCtxGetCurrent");
  LoadDriverSym(handle, &g_driver.cuCtxGetDevice, "cuCtxGetDevice");
  LoadDriverSym(handle, &g_driver.cuDeviceGet, "cuDeviceGet");
  LoadDriverSym(handle, &g_driver.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
  LoadDriverSym(handle, &g_driver.cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2",
                "cuDevicePrimaryCtxRelease");
  LoadDriverSym(handle, &g_driver.cuCtxPushCurrent, "cuCtxPushCurrent_v2", "cuCtxPushCurrent");
  LoadDriverSym(handle, &g_driver.cuCtxPopCurrent, "cuCtxPopCurrent_v2", "cuCtxPopCurrent");
  LoadDriverSym(handle, &g_driver.cuModuleLoadData, "cuModuleLoadData");
  LoadDriverSym(handle, &g_driver.cuModuleLoadDataEx, "cuModuleLoadDataEx");
  LoadDriverSym(handle, &g_driver.cuModuleGetFunction, "cuModuleGetFunction");
  LoadDriverSym(handle, &g_driver.cuFuncSetAttribute, "cuFuncSetAttribute");
  LoadDriverSym(handle, &g_driver.cuLaunchKernel, "cuLaunchKernel");
  LoadDriverSym(handle, &g_driver.cuMemsetD8Async, "cuMemsetD8Async_v2", "cuMemsetD8Async");
  LoadDriverSym(handle, &g_driver.cuThreadExchangeStreamCaptureMode, "cuThreadExchangeStreamCaptureMode");
  LoadDriverSym(handle, &g_driver.cuGetErrorName, "cuGetErrorName");

  if (!g_driver.cuCtxGetCurrent || !g_driver.cuModuleLoadData || !g_driver.cuModuleGetFunction ||
      !g_driver.cuFuncSetAttribute || !g_driver.cuLaunchKernel || !g_driver.cuMemsetD8Async) {
    return Error::Internal("ejk_triton_launch_ffi: missing required CUDA driver API symbols in libcuda");
  }
  g_driver_ready.store(true, std::memory_order_release);
  return Error::Success();
}

std::string FormatCudaErr(const char* what, CUresult res) {
  const char* name = nullptr;
  if (g_driver.cuGetErrorName && g_driver.cuGetErrorName(res, &name) == kCudaSuccess && name) {
    return std::string("ejk_triton_launch_ffi: ") + what + " failed: " + name + " (" + std::to_string(res) + ")";
  }
  return std::string("ejk_triton_launch_ffi: ") + what + " failed with CUresult=" + std::to_string(res);
}

struct CaptureRelaxGuard {
  bool active = false;
  int prev_mode = 0;

  explicit CaptureRelaxGuard(bool enable) {
    if (enable && g_driver.cuThreadExchangeStreamCaptureMode) {
      int mode = kCuStreamCaptureModeRelaxed;
      if (g_driver.cuThreadExchangeStreamCaptureMode(&mode) == kCudaSuccess) {
        prev_mode = mode;
        active = true;
      }
    }
  }
  ~CaptureRelaxGuard() {
    if (active && g_driver.cuThreadExchangeStreamCaptureMode) {
      int mode = prev_mode;
      g_driver.cuThreadExchangeStreamCaptureMode(&mode);
    }
  }
};

struct PrimaryCtxPushGuard {
  bool pushed = false;
  bool retained = false;
  CUdevice dev = 0;

  Error EnsureContextForDevice(int32_t device_ordinal, CUcontext* out_ctx) {
    CUcontext cur_ctx = nullptr;
    CUresult r = g_driver.cuCtxGetCurrent(&cur_ctx);
    if (r != kCudaSuccess) {
      return Error::Internal(FormatCudaErr("cuCtxGetCurrent", r));
    }
    if (cur_ctx != nullptr) {
      if (device_ordinal < 0 || !g_driver.cuCtxGetDevice) {
        *out_ctx = cur_ctx;
        return Error::Success();
      }
      CUdevice cur_dev = -1;
      if (g_driver.cuCtxGetDevice(&cur_dev) == kCudaSuccess && cur_dev == static_cast<CUdevice>(device_ordinal)) {
        *out_ctx = cur_ctx;
        return Error::Success();
      }
    }
    if (device_ordinal < 0 || !g_driver.cuDeviceGet || !g_driver.cuDevicePrimaryCtxRetain ||
        !g_driver.cuCtxPushCurrent || !g_driver.cuCtxPopCurrent) {
      if (cur_ctx != nullptr) {
        *out_ctx = cur_ctx;
        return Error::Success();
      }
      return Error(
          xla::ffi::ErrorCode::kFailedPrecondition,
          "ejk_triton_launch_ffi: no active CUDA context and cannot retain primary ctx");
    }
    r = g_driver.cuDeviceGet(&dev, static_cast<int>(device_ordinal));
    if (r != kCudaSuccess) {
      return Error::Internal(FormatCudaErr("cuDeviceGet", r));
    }
    CUcontext target_ctx = nullptr;
    r = g_driver.cuDevicePrimaryCtxRetain(&target_ctx, dev);
    if (r != kCudaSuccess) {
      return Error::Internal(FormatCudaErr("cuDevicePrimaryCtxRetain", r));
    }
    retained = true;
    r = g_driver.cuCtxPushCurrent(target_ctx);
    if (r != kCudaSuccess) {
      return Error::Internal(FormatCudaErr("cuCtxPushCurrent", r));
    }
    pushed = true;
    *out_ctx = target_ctx;
    return Error::Success();
  }

  ~PrimaryCtxPushGuard() {
    if (pushed && g_driver.cuCtxPopCurrent) {
      CUcontext popped = nullptr;
      g_driver.cuCtxPopCurrent(&popped);
    }
    if (retained && g_driver.cuDevicePrimaryCtxRelease) {
      g_driver.cuDevicePrimaryCtxRelease(dev);
    }
  }
};

struct LoadedFunc {
  CUmodule mod = nullptr;
  CUfunction fn = nullptr;
};

struct TritonKernelModule {
  uint64_t module_hash = 0;
  std::string kernel_name;
  std::string ptx;
  uint32_t shared_mem_bytes = 0;

  std::atomic<CUfunction> func_cache[kMaxFastDevices];
  std::mutex load_mu;
  std::unordered_map<CUcontext, LoadedFunc> ctx_to_func;

  TritonKernelModule() {
    for (int i = 0; i < kMaxFastDevices; ++i) {
      func_cache[i].store(nullptr, std::memory_order_relaxed);
    }
  }
};

struct ParamDesc {
  uint8_t kind = 0;
  uint32_t idx = 0;
  uint32_t align = 0;
  uint64_t zero_bytes = 0;
  uint64_t scalar_bits = 0;
};

struct TritonLaunchSpec {
  int64_t spec_hash = 0;
  std::shared_ptr<TritonKernelModule> mod;
  uint32_t gx = 1;
  uint32_t gy = 1;
  uint32_t gz = 1;
  uint32_t bx = 128;
  uint32_t shared_mem_bytes = 0;
  uint32_t extra_null_ptrs = 0;
  uint32_t num_in_bufs = 0;
  uint32_t num_out_bufs = 0;
  std::vector<ParamDesc> params;
};

std::mutex g_registry_mu;
std::unordered_map<int64_t, std::unique_ptr<TritonLaunchSpec>> g_specs;
std::unordered_map<uint64_t, std::shared_ptr<TritonKernelModule>> g_modules;
std::atomic<const TritonLaunchSpec*> g_fast_specs[kFastSpecSlots];

template <typename T>
bool ReadLe(const uint8_t* data, size_t len, size_t* off, T* out) {
  if (*off + sizeof(T) > len) {
    return false;
  }
  std::memcpy(out, data + *off, sizeof(T));
  *off += sizeof(T);
  return true;
}

Error ParseAndCacheSpec(int64_t spec_hash, std::string_view spec_bytes, const TritonLaunchSpec** out_spec) {
  const size_t slot = static_cast<uint64_t>(spec_hash) & (kFastSpecSlots - 1);
  if (const TritonLaunchSpec* fast = g_fast_specs[slot].load(std::memory_order_acquire)) {
    if (fast->spec_hash == spec_hash) {
      *out_spec = fast;
      return Error::Success();
    }
  }

  std::lock_guard<std::mutex> lock(g_registry_mu);
  auto it = g_specs.find(spec_hash);
  if (it != g_specs.end()) {
    g_fast_specs[slot].store(it->second.get(), std::memory_order_release);
    *out_spec = it->second.get();
    return Error::Success();
  }

  const auto* data = reinterpret_cast<const uint8_t*>(spec_bytes.data());
  const size_t len = spec_bytes.size();
  if (len < 8 || std::memcmp(data, "EJKTRI01", 8) != 0) {
    return Error::InvalidArgument("ejk_triton_launch_ffi: invalid spec magic");
  }
  size_t off = 8;
  uint32_t version = 0;
  uint64_t module_hash = 0;
  uint32_t gx = 0, gy = 0, gz = 0, bx = 0, shared_mem = 0, extra_null = 0;
  uint32_t num_in = 0, num_out = 0, num_params = 0, name_len = 0, ptx_len = 0;
  if (!ReadLe(data, len, &off, &version) || version != 1 ||
      !ReadLe(data, len, &off, &module_hash) ||
      !ReadLe(data, len, &off, &gx) ||
      !ReadLe(data, len, &off, &gy) ||
      !ReadLe(data, len, &off, &gz) ||
      !ReadLe(data, len, &off, &bx) ||
      !ReadLe(data, len, &off, &shared_mem) ||
      !ReadLe(data, len, &off, &extra_null) ||
      !ReadLe(data, len, &off, &num_in) ||
      !ReadLe(data, len, &off, &num_out) ||
      !ReadLe(data, len, &off, &num_params) ||
      !ReadLe(data, len, &off, &name_len) ||
      !ReadLe(data, len, &off, &ptx_len)) {
    return Error::InvalidArgument("ejk_triton_launch_ffi: truncated or unsupported spec header");
  }

  std::vector<ParamDesc> params;
  params.reserve(num_params);
  for (uint32_t i = 0; i < num_params; ++i) {
    ParamDesc pd;
    uint8_t pad3[3];
    uint32_t pad4 = 0;
    if (!ReadLe(data, len, &off, &pd.kind) ||
        !ReadLe(data, len, &off, &pad3) ||
        !ReadLe(data, len, &off, &pd.idx) ||
        !ReadLe(data, len, &off, &pd.align) ||
        !ReadLe(data, len, &off, &pad4) ||
        !ReadLe(data, len, &off, &pd.zero_bytes) ||
        !ReadLe(data, len, &off, &pd.scalar_bits)) {
      return Error::InvalidArgument("ejk_triton_launch_ffi: truncated param descriptor");
    }
    if (pd.kind > kParamScalar) {
      return Error::InvalidArgument("ejk_triton_launch_ffi: invalid param kind");
    }
    params.push_back(pd);
  }

  if (off + name_len + ptx_len != len) {
    return Error::InvalidArgument("ejk_triton_launch_ffi: spec payload length mismatch");
  }
  std::string kernel_name(reinterpret_cast<const char*>(data + off), name_len);
  off += name_len;
  std::string ptx(reinterpret_cast<const char*>(data + off), ptx_len);

  std::shared_ptr<TritonKernelModule> mod;
  auto mod_it = g_modules.find(module_hash);
  if (mod_it != g_modules.end()) {
    mod = mod_it->second;
  } else {
    mod = std::make_shared<TritonKernelModule>();
    mod->module_hash = module_hash;
    mod->kernel_name = std::move(kernel_name);
    mod->ptx = std::move(ptx);
    mod->shared_mem_bytes = shared_mem;
    g_modules.emplace(module_hash, mod);
  }

  auto spec = std::make_unique<TritonLaunchSpec>();
  spec->spec_hash = spec_hash;
  spec->mod = std::move(mod);
  spec->gx = gx;
  spec->gy = gy;
  spec->gz = gz;
  spec->bx = bx;
  spec->shared_mem_bytes = shared_mem;
  spec->extra_null_ptrs = extra_null;
  spec->num_in_bufs = num_in;
  spec->num_out_bufs = num_out;
  spec->params = std::move(params);

  const TritonLaunchSpec* raw_ptr = spec.get();
  g_specs.emplace(spec_hash, std::move(spec));
  g_fast_specs[slot].store(raw_ptr, std::memory_order_release);
  *out_spec = raw_ptr;
  return Error::Success();
}

Error EnsureModuleLoaded(TritonKernelModule* mod, int32_t device_ordinal, bool relax_capture, CUfunction* out_fn) {
  if (Error err = EnsureDriverLoaded(); err.failure()) {
    return err;
  }

  CaptureRelaxGuard relax_guard(relax_capture);
  PrimaryCtxPushGuard ctx_guard;
  CUcontext ctx = nullptr;
  if (Error err = ctx_guard.EnsureContextForDevice(device_ordinal, &ctx); err.failure()) {
    return err;
  }

  std::lock_guard<std::mutex> lock(mod->load_mu);
  auto it = mod->ctx_to_func.find(ctx);
  if (it != mod->ctx_to_func.end()) {
    if (device_ordinal >= 0 && device_ordinal < kMaxFastDevices) {
      mod->func_cache[device_ordinal].store(it->second.fn, std::memory_order_release);
    }
    *out_fn = it->second.fn;
    return Error::Success();
  }

  CUmodule cu_mod = nullptr;
  CUresult res = g_driver.cuModuleLoadData(&cu_mod, mod->ptx.c_str());
  if (res != kCudaSuccess) {
    if (g_driver.cuModuleLoadDataEx) {
      char err_log[2048] = {};
      size_t err_log_size = sizeof(err_log);
      int opts[2] = {kCuJitErrorLogBuffer, kCuJitErrorLogBufferSizeBytes};
      void* opt_vals[2] = {err_log, reinterpret_cast<void*>(err_log_size)};
      CUresult res2 = g_driver.cuModuleLoadDataEx(&cu_mod, mod->ptx.c_str(), 2, opts, opt_vals);
      if (res2 != kCudaSuccess) {
        std::string msg = FormatCudaErr("cuModuleLoadDataEx", res2);
        if (err_log[0] != '\0') {
          msg += " | jit_log: ";
          msg += err_log;
        }
        return Error::Internal(msg);
      }
    } else {
      return Error::Internal(FormatCudaErr("cuModuleLoadData", res));
    }
  }

  CUfunction cu_fn = nullptr;
  res = g_driver.cuModuleGetFunction(&cu_fn, cu_mod, mod->kernel_name.c_str());
  if (res != kCudaSuccess) {
    return Error::Internal(FormatCudaErr("cuModuleGetFunction", res));
  }

  if (mod->shared_mem_bytes > kDefaultDynamicSharedMemLimit) {
    res = g_driver.cuFuncSetAttribute(cu_fn, kCuFuncAttrMaxDynamicSharedSizeBytes,
                                      static_cast<int>(mod->shared_mem_bytes));
    if (res != kCudaSuccess) {
      return Error::Internal(FormatCudaErr("cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)", res));
    }
  }

  mod->ctx_to_func.emplace(ctx, LoadedFunc{cu_mod, cu_fn});
  if (device_ordinal >= 0 && device_ordinal < kMaxFastDevices) {
    mod->func_cache[device_ordinal].store(cu_fn, std::memory_order_release);
  }
  *out_fn = cu_fn;
  return Error::Success();
}

Error TritonFfiInitialize(int32_t device_ordinal, int64_t spec_hash, std::string_view spec_bytes) {
  const TritonLaunchSpec* spec = nullptr;
  if (Error err = ParseAndCacheSpec(spec_hash, spec_bytes, &spec); err.failure()) {
    return err;
  }
  CUfunction fn = nullptr;
  return EnsureModuleLoaded(spec->mod.get(), device_ordinal, /*relax_capture=*/false, &fn);
}

Error TritonFfiExecute(void* stream, int32_t device_ordinal, int64_t spec_hash, std::string_view spec_bytes,
                       RemainingArgs args, RemainingRets rets) {
  const TritonLaunchSpec* spec = nullptr;
  if (Error err = ParseAndCacheSpec(spec_hash, spec_bytes, &spec); err.failure()) {
    return err;
  }

  if (args.size() != spec->num_in_bufs) {
    return Error::InvalidArgument("ejk_triton_launch_ffi: unexpected input buffer count");
  }
  if (rets.size() != spec->num_out_bufs) {
    return Error::InvalidArgument("ejk_triton_launch_ffi: unexpected output buffer count");
  }

  CUfunction fn = nullptr;
  if (device_ordinal >= 0 && device_ordinal < kMaxFastDevices) {
    fn = spec->mod->func_cache[device_ordinal].load(std::memory_order_acquire);
  }
  if (fn == nullptr) {
    if (Error err = EnsureModuleLoaded(spec->mod.get(), device_ordinal, /*relax_capture=*/true, &fn); err.failure()) {
      return err;
    }
  } else if (!g_driver_ready.load(std::memory_order_acquire)) {
    if (Error err = EnsureDriverLoaded(); err.failure()) {
      return err;
    }
  }

  const size_t n_logical = spec->params.size();
  const size_t n_total = n_logical + spec->extra_null_ptrs;

  void* stack_buf_ptrs[kStackParamSlots];
  void* stack_param_ptrs[kStackParamSlots];
  std::vector<void*> heap_buf_ptrs;
  std::vector<void*> heap_param_ptrs;
  void** buf_ptrs = stack_buf_ptrs;
  void** param_ptrs = stack_param_ptrs;
  if (n_total > kStackParamSlots) {
    heap_buf_ptrs.resize(n_logical);
    heap_param_ptrs.resize(n_total);
    buf_ptrs = heap_buf_ptrs.data();
    param_ptrs = heap_param_ptrs.data();
  }

  static const uint64_t kNullDevicePtr = 0;

  for (size_t i = 0; i < n_logical; ++i) {
    const ParamDesc& pd = spec->params[i];
    if (pd.kind == kParamInBuf) {
      auto maybe_buf = args.get<AnyBuffer>(pd.idx);
      if (maybe_buf.has_error()) {
        return maybe_buf.error();
      }
      void* ptr = maybe_buf->untyped_data();
      if (pd.align > 1 && ptr != nullptr && (reinterpret_cast<uintptr_t>(ptr) % pd.align) != 0) {
        return Error::InvalidArgument("ejk_triton_launch_ffi: input buffer violates required Triton alignment");
      }
      buf_ptrs[i] = ptr;
      param_ptrs[i] = &buf_ptrs[i];
    } else if (pd.kind == kParamOutBuf) {
      auto maybe_ret = rets.get<AnyBuffer>(pd.idx);
      if (maybe_ret.has_error()) {
        return maybe_ret.error();
      }
      void* ptr = (*maybe_ret)->untyped_data();
      if (pd.align > 1 && ptr != nullptr && (reinterpret_cast<uintptr_t>(ptr) % pd.align) != 0) {
        return Error::InvalidArgument("ejk_triton_launch_ffi: output buffer violates required Triton alignment");
      }
      if (pd.zero_bytes > 0 && ptr != nullptr) {
        CUresult zres = g_driver.cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(ptr), 0,
                                                 static_cast<size_t>(pd.zero_bytes), stream);
        if (zres != kCudaSuccess) {
          return Error::Internal(FormatCudaErr("cuMemsetD8Async", zres));
        }
      }
      buf_ptrs[i] = ptr;
      param_ptrs[i] = &buf_ptrs[i];
    } else {
      param_ptrs[i] = const_cast<uint64_t*>(&pd.scalar_bits);
    }
  }

  for (uint32_t j = 0; j < spec->extra_null_ptrs; ++j) {
    param_ptrs[n_logical + j] = const_cast<uint64_t*>(&kNullDevicePtr);
  }

  if (spec->gx == 0 || spec->gy == 0 || spec->gz == 0) {
    return Error::Success();
  }

  CUresult lres = g_driver.cuLaunchKernel(
      fn, spec->gx, spec->gy, spec->gz, spec->bx, 1u, 1u, spec->shared_mem_bytes, stream, param_ptrs, nullptr);
  if (lres != kCudaSuccess) {
    return Error::Internal(FormatCudaErr("cuLaunchKernel", lres));
  }
  return Error::Success();
}

}  // namespace

extern "C" XLA_FFI_Error* ejk_triton_ffi_initialize(XLA_FFI_CallFrame* call_frame) {
  static auto handler = Ffi::BindInitialize()
                            .Ctx<DeviceOrdinal>()
                            .Attr<int64_t>("spec_hash")
                            .Attr<std::string_view>("spec")
                            .To(TritonFfiInitialize, {Traits::kCmdBufferCompatible});
  return handler->Call(call_frame);
}

extern "C" XLA_FFI_Error* ejk_triton_ffi_execute(XLA_FFI_CallFrame* call_frame) {
  static auto handler = Ffi::BindExecute()
                            .Ctx<PlatformStream<void*>>()
                            .Ctx<DeviceOrdinal>()
                            .Attr<int64_t>("spec_hash")
                            .Attr<std::string_view>("spec")
                            .RemainingArgs()
                            .RemainingRets()
                            .To(TritonFfiExecute, {Traits::kCmdBufferCompatible});
  return handler->Call(call_frame);
}

extern "C" int ejk_triton_ffi_probe_driver() {
  return EnsureDriverLoaded().failure() ? -1 : 0;
}

// Test-only hooks for deterministic CPU mock-CUDA verification (never invoked in production).
extern "C" void ejk_triton_ffi_set_driver_api(const EjkCudaDriverApi* api) {
  std::lock_guard<std::mutex> lock(g_driver_mu);
  if (api != nullptr) {
    g_driver = *api;
    g_driver_ready.store(true, std::memory_order_release);
  } else {
    g_driver = {};
    g_driver_ready.store(false, std::memory_order_release);
  }
}

extern "C" void ejk_triton_ffi_reset_state_for_test() {
  std::lock_guard<std::mutex> lock(g_registry_mu);
  for (size_t i = 0; i < kFastSpecSlots; ++i) {
    g_fast_specs[i].store(nullptr, std::memory_order_release);
  }
  g_specs.clear();
  g_modules.clear();
}
"""

_PTX_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_PTX_PARAM_TOKEN_RE = re.compile(r"\.param\b")

_BUILD_LOCK = threading.RLock()
_LOADED_LIB: ctypes.CDLL | None = None
_LOADED_LIB_PATH: Path | None = None
_REGISTERED: bool = False
_REGISTER_ATTEMPTED: bool = False


def count_ptx_entry_params(ptx: str, kernel_name: str) -> int | None:
    """Count ``.param`` declarations in the PTX ``.entry <kernel_name>(...)`` header.

    Returns ``None`` if the entry header cannot be located or contains aggregate
    byte-array parameters (such as 128-byte ``CUtensorMap`` descriptors) that
    require specialized ABI marshalling.
    """
    if not ptx or not kernel_name:
        return None
    pattern = re.compile(rf"\.entry\s+{re.escape(kernel_name)}\s*\((.*?)\)", re.S)
    match = pattern.search(ptx)
    if match is None:
        return None
    body = _PTX_COMMENT_RE.sub(" ", match.group(1)).strip()
    if not body:
        return 0
    if "[" in body or ".b8" in body:
        return None
    return len(_PTX_PARAM_TOKEN_RE.findall(body))


def pack_scalar_bits(value: Any, triton_dtype: str) -> int:
    """Pack a Python scalar into an unsigned 64-bit little-endian bit pattern."""
    dt = str(triton_dtype)
    if dt in ("B", "i1"):
        raw = struct.pack("<B", 1 if bool(value) else 0)
    elif dt == "i8":
        raw = struct.pack("<b", int(value))
    elif dt == "u8":
        raw = struct.pack("<B", int(value))
    elif dt == "i16":
        raw = struct.pack("<h", int(value))
    elif dt == "u16":
        raw = struct.pack("<H", int(value))
    elif dt == "i32":
        raw = struct.pack("<i", int(value))
    elif dt == "u32":
        raw = struct.pack("<I", int(value))
    elif dt == "i64":
        raw = struct.pack("<q", int(value))
    elif dt == "u64":
        raw = struct.pack("<Q", int(value))
    elif dt == "fp32":
        raw = struct.pack("<f", float(value))
    elif dt == "fp64":
        raw = struct.pack("<d", float(value))
    else:
        raise ValueError(f"Unsupported Triton FFI scalar dtype: {triton_dtype!r}")
    padded = raw.ljust(8, b"\x00")
    return struct.unpack("<Q", padded)[0]


def encode_triton_ffi_spec(
    *,
    module_cache_key: str,
    kernel_name: str,
    ptx: str,
    grid: tuple[int, int, int],
    num_warps: int,
    shared_mem_bytes: int,
    num_in_bufs: int,
    num_out_bufs: int,
    params: Sequence[tuple[int, int, int, int, int]],
    extra_null_ptrs: int = 0,
) -> tuple[bytes, int]:
    """Serialize a self-contained binary Triton launch spec and its signed ``int64`` hash.

    Args:
        module_cache_key: Deterministic compilation key for deduplicating
            compiled ``CUmodule`` objects across calls with differing grids/scalars.
        kernel_name: Entry symbol name inside ``ptx``.
        ptx: Null-free UTF-8 PTX source string.
        grid: Normalized 3-D launch grid ``(gx, gy, gz)``.
        num_warps: Post-lowering warp count per thread block (``bx = num_warps * 32``).
        shared_mem_bytes: Dynamic shared memory in bytes.
        num_in_bufs: Number of XLA FFI input buffers.
        num_out_bufs: Number of XLA FFI output buffers.
        params: Sequence of ``(kind, idx, align, zero_bytes, scalar_bits)`` tuples.
        extra_null_ptrs: Count of trailing ``NULL`` ``CUdeviceptr`` scratch parameters
            declared by Triton 3.x PTX when ``global_scratch_size == 0``.

    Returns:
        ``(spec_bytes, spec_hash_i64)`` ready to embed in StableHLO ``backend_config``.
    """
    gx, gy, gz = (int(grid[0]), int(grid[1]), int(grid[2]))
    bx = int(num_warps) * 32
    name_bytes = kernel_name.encode("utf-8")
    ptx_bytes = ptx.encode("utf-8")
    mod_hash = struct.unpack("<Q", hashlib.sha256(module_cache_key.encode("utf-8")).digest()[:8])[0]

    header = _HEADER_STRUCT.pack(
        _SPEC_MAGIC,
        _SPEC_VERSION,
        mod_hash,
        gx,
        gy,
        gz,
        bx,
        int(shared_mem_bytes),
        int(extra_null_ptrs),
        int(num_in_bufs),
        int(num_out_bufs),
        len(params),
        len(name_bytes),
        len(ptx_bytes),
    )
    param_chunks = [
        _PARAM_STRUCT.pack(int(kind), int(idx), int(align), int(zero_bytes), int(scalar_bits))
        for kind, idx, align, zero_bytes, scalar_bits in params
    ]
    spec_bytes = b"".join([header, *param_chunks, name_bytes, ptx_bytes])
    spec_hash_i64 = struct.unpack("<q", hashlib.sha256(spec_bytes).digest()[:8])[0]
    return spec_bytes, spec_hash_i64


def _find_cxx_compiler() -> str | None:
    for candidate in ("c++", "g++", "clang++"):
        path = shutil.which(candidate)
        if path:
            return path
    return None


def build_triton_ffi_library(cache_dir: Path | None = None) -> Path:
    """Compile and cache the native C++17 ``ejk_triton_launch_ffi`` shared library.

    Uses only ``jax.ffi.include_dir()`` headers and runtime ``dlopen`` of
    ``libcuda.so.1``; requires a C++17 host compiler (``c++``, ``g++``, or
    ``clang++``) and no CUDA toolkit headers.
    """
    cxx = _find_cxx_compiler()
    if cxx is None:
        raise RuntimeError("No C++17 compiler (c++, g++, clang++) found to build ejk_triton_launch_ffi.")

    ffi_include = str(jax.ffi.include_dir())
    out_dir = Path(cache_dir) if cache_dir is not None else (get_cache_dir() / "triton_ffi")
    out_dir.mkdir(parents=True, exist_ok=True)

    ext = ".dylib" if sys.platform == "darwin" else ".so"
    digest_payload = (
        _TRITON_FFI_RUNTIME_CPP,
        cxx,
        ffi_include,
        sys.platform,
        py_platform.machine(),
    )
    digest = hashlib.sha256(repr(digest_payload).encode("utf-8")).hexdigest()[:16]
    target_path = out_dir / f"libejk_triton_ffi_{digest}{ext}"
    if target_path.exists():
        return target_path

    fd_src, tmp_src_str = tempfile.mkstemp(dir=out_dir, prefix=".triton_ffi_src_", suffix=".cc")
    fd_so, tmp_so_str = tempfile.mkstemp(dir=out_dir, prefix=".triton_ffi_bin_", suffix=ext)
    os.close(fd_so)
    tmp_src = Path(tmp_src_str)
    tmp_so = Path(tmp_so_str)
    try:
        with os.fdopen(fd_src, "w", encoding="utf-8") as f:
            f.write(_TRITON_FFI_RUNTIME_CPP)
        cmd = [
            cxx,
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{ffi_include}",
            str(tmp_src),
            "-o",
            str(tmp_so),
        ]
        if sys.platform.startswith("linux"):
            cmd.extend(["-ldl", "-pthread"])
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to compile ejk_triton_launch_ffi ({cxx} rc={res.returncode}):\n{res.stderr.strip()}"
            )
        os.replace(tmp_so, target_path)
    except Exception:
        for p in (tmp_so,):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    finally:
        try:
            tmp_src.unlink(missing_ok=True)
        except OSError:
            pass

    return target_path


def load_triton_ffi_library(cache_dir: Path | None = None) -> ctypes.CDLL:
    """Build (if needed) and load the native ``ejk_triton_launch_ffi`` library."""
    global _LOADED_LIB, _LOADED_LIB_PATH
    with _BUILD_LOCK:
        if _LOADED_LIB is not None and (
            cache_dir is None or (_LOADED_LIB_PATH is not None and _LOADED_LIB_PATH.parent == Path(cache_dir))
        ):
            return _LOADED_LIB
        lib_path = build_triton_ffi_library(cache_dir=cache_dir)
        lib = ctypes.CDLL(str(lib_path))
        if cache_dir is None:
            _LOADED_LIB = lib
            _LOADED_LIB_PATH = lib_path
        return lib


def ensure_triton_ffi_registered() -> bool:
    """Compile, load, and register ``ejk_triton_launch_ffi`` with ``COMMAND_BUFFER_COMPATIBLE`` once.

    Returns ``False`` cleanly (allowing fallback to legacy ``triton_kernel_call``)
    if the host lacks a C++17 compiler or target registration fails.
    """
    global _REGISTERED, _REGISTER_ATTEMPTED
    if _REGISTERED:
        return True
    if _REGISTER_ATTEMPTED:
        return False

    with _BUILD_LOCK:
        if _REGISTERED:
            return True
        if _REGISTER_ATTEMPTED:
            return False
        _REGISTER_ATTEMPTED = True
        try:
            lib = load_triton_ffi_library()
            probe = lib.ejk_triton_ffi_probe_driver
            probe.restype = ctypes.c_int
            if probe() != 0:
                return False
            init_cap = jax.ffi.pycapsule(lib.ejk_triton_ffi_initialize)
            exec_cap = jax.ffi.pycapsule(lib.ejk_triton_ffi_execute)
            traits = getattr(xla_client.CustomCallTargetTraits, "COMMAND_BUFFER_COMPATIBLE", 1)
            jax.ffi.register_ffi_target(
                TRITON_FFI_TARGET_NAME,
                {"initialize": init_cap, "execute": exec_cap},
                platform="CUDA",
                api_version=1,
                traits=traits,
            )
            _REGISTERED = True
            return True
        except Exception:
            return False


__all__ = (
    "PARAM_KIND_IN_BUF",
    "PARAM_KIND_OUT_BUF",
    "PARAM_KIND_SCALAR",
    "TRITON_FFI_TARGET_NAME",
    "build_triton_ffi_library",
    "count_ptx_entry_params",
    "encode_triton_ffi_spec",
    "ensure_triton_ffi_registered",
    "load_triton_ffi_library",
    "pack_scalar_bits",
)
