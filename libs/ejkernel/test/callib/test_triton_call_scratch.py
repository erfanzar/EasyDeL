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

"""CPU-safe unit tests for Triton global scratch, warp-specialized warps, and 2-CTA metadata."""

from __future__ import annotations

import pickle
import types

import ejkernel.callib._triton_call as triton_call_mod
import pytest


@pytest.mark.cpu_ok
def test_supports_triton_global_scratch_detection(monkeypatch):
    class ModernTritonKernel:
        def __init__(
            self,
            kernel_name: str,
            num_warps: int,
            num_ctas: int,
            shared_mem_bytes: int,
            ptx: str,
            ttir: str,
            compute_capability: int,
            global_scratch_size: int | None = None,
            global_scratch_align: int | None = None,
        ) -> None:
            pass

    class LegacyTritonKernel:
        def __init__(
            self,
            kernel_name: str,
            num_warps: int,
            num_ctas: int,
            shared_mem_bytes: int,
            ptx: str,
            ttir: str,
            compute_capability: int,
        ) -> None:
            pass

    class EmptyStub:
        pass

    # Simulate a nanobind/pybind11 extension class whose __init__ exposes a typed docstring
    # even when inspect.signature cannot introspect the C++ slot.
    class NanobindStyleKernel:
        __doc__ = (
            "__init__(self, kernel_name: str, num_warps: int, num_ctas: int, "
            "shared_mem_bytes: int, ptx: str, ttir: str, compute_capability: int, "
            "global_scratch_size: int | None = None, global_scratch_align: int | None = None) -> None"
        )

    monkeypatch.setattr(
        triton_call_mod, "triton_kernel_call_lib", types.SimpleNamespace(TritonKernel=ModernTritonKernel)
    )
    assert triton_call_mod.supports_triton_global_scratch() is True

    monkeypatch.setattr(
        triton_call_mod, "triton_kernel_call_lib", types.SimpleNamespace(TritonKernel=LegacyTritonKernel)
    )
    assert triton_call_mod.supports_triton_global_scratch() is False

    monkeypatch.setattr(triton_call_mod, "triton_kernel_call_lib", types.SimpleNamespace(TritonKernel=EmptyStub))
    assert triton_call_mod.supports_triton_global_scratch() is False

    monkeypatch.setattr(triton_call_mod, "triton_kernel_call_lib", types.SimpleNamespace())
    assert triton_call_mod.supports_triton_global_scratch() is False

    monkeypatch.setattr(
        triton_call_mod, "triton_kernel_call_lib", types.SimpleNamespace(TritonKernel=NanobindStyleKernel)
    )
    assert triton_call_mod.supports_triton_global_scratch() is True


@pytest.mark.cpu_ok
def test_compile_ttir_extracts_global_scratch_and_mutated_num_warps():
    class FakeCudaBackend:
        def __init__(self, *, with_scratch: bool, cluster_dims: tuple[int, int, int] | None = None):
            self.with_scratch = with_scratch
            self.cluster_dims = cluster_dims

        def make_ttir(self, mod, metadata, options, cc):
            return mod

        def make_ttgir(self, mod, metadata, options, cc):
            return mod

        def make_llir(self, mod, metadata, options, cc):
            metadata["shared"] = 196608
            if self.with_scratch:
                metadata["global_scratch_size"] = 256
                metadata["global_scratch_align"] = 128
                metadata["num_warps"] = 12  # simulated ttg.total-num-warps after warp specialization
            if self.cluster_dims is not None:
                metadata["cluster_dims"] = self.cluster_dims
            return "llir"

        def make_ptx(self, llir, metadata, options, cc):
            metadata["name"] = "tma_kernel"
            return ".version 8.7\n.target sm_103a\n"

    opts_2cta = types.SimpleNamespace(debug=False, num_ctas=2, num_warps=8)
    res = triton_call_mod.compile_ttir_inplace(
        "ttir",
        FakeCudaBackend(with_scratch=True, cluster_dims=(2, 1, 1)),
        opts_2cta,
        103,
        "cuda",
    )
    assert res.name == "tma_kernel"
    assert res.shared_mem_bytes == 196608
    assert res.global_scratch_size == 256
    assert res.global_scratch_align == 128
    assert res.num_warps == 12
    assert res.cluster_dims == (2, 1, 1)

    # Triton 2.x-compatible backend that does not populate global_scratch_* or num_warps.
    opts_1cta = types.SimpleNamespace(debug=False, num_ctas=1, num_warps=4)
    res_legacy = triton_call_mod.compile_ttir_inplace(
        "ttir",
        FakeCudaBackend(with_scratch=False),
        opts_1cta,
        90,
        "cuda",
    )
    assert res_legacy.global_scratch_size == 0
    assert res_legacy.global_scratch_align == 1
    assert res_legacy.num_warps is None
    assert res_legacy.cluster_dims == (0, 0, 0)

    # ROCm backend extraction also preserves scratch defaults cleanly.
    class FakeHipBackend:
        def make_ttir(self, mod, metadata, options):
            return mod

        def make_ttgir(self, mod, metadata, options):
            return mod

        def make_llir(self, mod, metadata, options):
            metadata["shared"] = 32768
            metadata["global_scratch_size"] = 64
            metadata["global_scratch_align"] = 32
            return "llir"

        def make_amdgcn(self, llir, metadata, options):
            return "amdgcn"

        def make_hsaco(self, amdgcn, metadata, options):
            metadata["name"] = "hip_kernel"
            return b"\x7fELF_HSACO"

    res_hip = triton_call_mod.compile_ttir_inplace("ttir", FakeHipBackend(), opts_1cta, 942, "rocm")
    assert res_hip.global_scratch_size == 64
    assert res_hip.global_scratch_align == 32
    assert res_hip.num_warps is None


@pytest.mark.cpu_ok
def test_disk_cache_roundtrip_preserves_scratch_and_loads_legacy_entries(monkeypatch, tmp_path):
    monkeypatch.setattr(triton_call_mod, "TRITON_CACHE_DIR", tmp_path / "triton_cache")

    res = triton_call_mod.CompilationResult(
        binary=".target sm_103a\n",
        name="tma_ws_kernel",
        shared_mem_bytes=196608,
        cluster_dims=(2, 1, 1),
        ttgir=None,
        llir=None,
        global_scratch_size=512,
        global_scratch_align=128,
        num_warps=12,
    )
    triton_call_mod._save_triton_kernel_cache(
        "tma_key_1",
        res,
        platform="cuda",
        compute_capability=103,
        ttir=None,
    )
    loaded = triton_call_mod._load_triton_kernel_cache("tma_key_1", platform="cuda", compute_capability=103)
    assert loaded is not None
    assert loaded.binary == ".target sm_103a\n"
    assert loaded.name == "tma_ws_kernel"
    assert loaded.shared_mem_bytes == 196608
    assert loaded.cluster_dims == (2, 1, 1)
    assert loaded.global_scratch_size == 512
    assert loaded.global_scratch_align == 128
    assert loaded.num_warps == 12

    # Legacy cache payload saved before global_scratch_* and num_warps existed must still load.
    legacy_dir = tmp_path / "triton_cache" / "legacy_key"
    legacy_dir.mkdir(parents=True)
    with (legacy_dir / "kernel.pkl").open("wb") as f:
        pickle.dump(
            {
                "platform": "cuda",
                "compute_capability": 90,
                "binary": b".target sm_90a\n",
                "name": "legacy_kernel",
                "shared_mem_bytes": 65536,
                "cluster_dims": (0, 0, 0),
                "ttir": None,
            },
            f,
        )
    loaded_legacy = triton_call_mod._load_triton_kernel_cache("legacy_key", platform="cuda", compute_capability=90)
    assert loaded_legacy is not None
    assert loaded_legacy.global_scratch_size == 0
    assert loaded_legacy.global_scratch_align == 1
    assert loaded_legacy.num_warps is None


@pytest.mark.cpu_ok
def test_construct_triton_kernel_scratch_and_legacy_fallbacks(monkeypatch):
    calls: list[dict] = []

    class KwargScratchKernel:
        def __init__(
            self,
            name: str,
            num_warps: int,
            num_ctas: int,
            shared_mem_bytes: int,
            ptx: str,
            ttir: str,
            cc: int,
            global_scratch_size: int | None = None,
            global_scratch_align: int | None = None,
        ):
            calls.append(
                {
                    "mode": "kwarg",
                    "name": name,
                    "num_warps": num_warps,
                    "num_ctas": num_ctas,
                    "shared": shared_mem_bytes,
                    "cc": cc,
                    "scratch_size": global_scratch_size,
                    "scratch_align": global_scratch_align,
                }
            )

    monkeypatch.setattr(
        triton_call_mod, "triton_kernel_call_lib", types.SimpleNamespace(TritonKernel=KwargScratchKernel)
    )
    # Zero scratch omits global_scratch kwargs.
    triton_call_mod._construct_triton_kernel(
        "k0", 8, 1, 65536, "ptx", "ttir", 103, (0, 0, 0), global_scratch_size=0, global_scratch_align=1
    )
    assert calls[-1]["scratch_size"] is None
    assert calls[-1]["scratch_align"] is None

    # Positive scratch forwards global_scratch_size and global_scratch_align.
    triton_call_mod._construct_triton_kernel(
        "k1", 12, 2, 196608, "ptx", "ttir", 103, (2, 1, 1), global_scratch_size=256, global_scratch_align=128
    )
    assert calls[-1] == {
        "mode": "kwarg",
        "name": "k1",
        "num_warps": 12,
        "num_ctas": 2,
        "shared": 196608,
        "cc": 103,
        "scratch_size": 256,
        "scratch_align": 128,
    }

    # Positional-only binding accepting 9 args (with scratch) works via fallback.
    class PositionalOnlyScratchKernel:
        def __init__(self, name, num_warps, num_ctas, shared, ptx, ttir, cc, scratch_size, scratch_align, /):
            calls.append(
                {
                    "mode": "pos",
                    "name": name,
                    "num_warps": num_warps,
                    "num_ctas": num_ctas,
                    "scratch_size": scratch_size,
                    "scratch_align": scratch_align,
                }
            )

    monkeypatch.setattr(
        triton_call_mod, "triton_kernel_call_lib", types.SimpleNamespace(TritonKernel=PositionalOnlyScratchKernel)
    )
    triton_call_mod._construct_triton_kernel(
        "k_pos", 8, 1, 131072, "ptx", "ttir", 103, (0, 0, 0), global_scratch_size=128, global_scratch_align=64
    )
    assert calls[-1] == {
        "mode": "pos",
        "name": "k_pos",
        "num_warps": 8,
        "num_ctas": 1,
        "scratch_size": 128,
        "scratch_align": 64,
    }

    # Legacy 7-arg TritonKernel works when scratch == 0 and raises RuntimeError when scratch > 0.
    class Legacy7ArgKernel:
        def __init__(self, name, num_warps, num_ctas, shared, ptx, ttir, cc):
            calls.append({"mode": "legacy7", "name": name, "num_ctas": num_ctas})

    monkeypatch.setattr(triton_call_mod, "triton_kernel_call_lib", types.SimpleNamespace(TritonKernel=Legacy7ArgKernel))
    triton_call_mod._construct_triton_kernel(
        "k_ok", 8, 1, 65536, "ptx", "ttir", 90, (0, 0, 0), global_scratch_size=0, global_scratch_align=1
    )
    assert calls[-1] == {"mode": "legacy7", "name": "k_ok", "num_ctas": 1}

    with pytest.raises(RuntimeError, match="global_scratch_size=256"):
        triton_call_mod._construct_triton_kernel(
            "k_bad", 8, 1, 65536, "ptx", "ttir", 103, (0, 0, 0), global_scratch_size=256, global_scratch_align=128
        )


@pytest.mark.cpu_ok
def test_get_or_create_triton_kernel_forwards_scratch_num_ctas_and_mutated_warps(monkeypatch, tmp_path):
    monkeypatch.setattr(triton_call_mod, "TRITON_CACHE_DIR", tmp_path / "triton_cache")
    monkeypatch.setattr(triton_call_mod, "TRITON_CACHE_ENABLED", True)
    monkeypatch.setattr(triton_call_mod, "_COMPILED_KERNEL_CACHE", triton_call_mod.OrderedDict())

    parsed_opts: list[dict] = []
    created_kernels: list[dict] = []

    class FakeBackend:
        def parse_attr(self, attr):
            return attr

        def parse_options(self, opts):
            parsed_opts.append(dict(opts))
            return types.SimpleNamespace(**opts)

        def load_dialects(self, context):
            pass

        def get_codegen_implementation(self, options):
            return {}

        def get_module_map(self):
            return {}

        def get_arg_specialization(self, arg):
            return ""

    class FakeKernel:
        def __init__(
            self,
            name,
            num_warps,
            num_ctas,
            shared_mem_bytes,
            ptx,
            ttir,
            cc,
            global_scratch_size=None,
            global_scratch_align=None,
        ):
            self.record = {
                "name": name,
                "num_warps": num_warps,
                "num_ctas": num_ctas,
                "shared_mem_bytes": shared_mem_bytes,
                "cc": cc,
                "global_scratch_size": global_scratch_size,
                "global_scratch_align": global_scratch_align,
            }
            created_kernels.append(self.record)

    fake_triton = types.SimpleNamespace(
        __version__="3.6.0",
        runtime=types.SimpleNamespace(
            jit=types.SimpleNamespace(
                specialize_impl=lambda arg, specialize_extra=None: ("*bf16", ""),
            )
        ),
    )
    fake_libtriton = types.SimpleNamespace(
        ir=types.SimpleNamespace(context=lambda: object(), load_dialects=lambda ctx: None)
    )
    fake_code_gen = types.SimpleNamespace(ast_to_ttir=lambda *a, **kw: "fake_ttir")
    fake_tc = types.SimpleNamespace(ASTSource=lambda *a, **kw: object())

    monkeypatch.setattr(triton_call_mod, "triton", fake_triton)
    monkeypatch.setattr(triton_call_mod, "_triton", fake_libtriton)
    monkeypatch.setattr(triton_call_mod, "code_gen", fake_code_gen)
    monkeypatch.setattr(triton_call_mod, "tc", fake_tc)
    monkeypatch.setattr(triton_call_mod, "triton_kernel_call_lib", types.SimpleNamespace(TritonKernel=FakeKernel))
    monkeypatch.setattr(
        triton_call_mod,
        "compile_ttir_inplace",
        lambda module, backend, options, cc, platform: triton_call_mod.CompilationResult(
            binary=".target sm_103a\n",
            name="gmm_tma_ws",
            shared_mem_bytes=163840,
            cluster_dims=(options.num_ctas, 1, 1),
            ttgir=None,
            llir=None,
            global_scratch_size=384,
            global_scratch_align=128,
            num_warps=8,  # simulated WS expansion from num_warps=4
        ),
    )

    def _dummy_fn(a, b):
        return a

    fake_fn = types.SimpleNamespace(
        __module__="test_mod",
        fn=_dummy_fn,
        arg_names=["a", "b"],
    )

    k1, _ = triton_call_mod.get_or_create_triton_kernel(
        lambda device, cc: FakeBackend(),
        "cuda",
        fake_fn,
        ["*bf16", "*bf16"],
        [],
        0,
        num_warps=4,
        num_stages=4,
        num_ctas=2,
        compute_capability=103,
        enable_fp_fusion=True,
        metaparams={"BM": 256, "BN": 256},
        dump=False,
    )
    assert parsed_opts[-1]["num_ctas"] == 2
    assert k1.record == {
        "name": "gmm_tma_ws",
        "num_warps": 8,
        "num_ctas": 2,
        "shared_mem_bytes": 163840,
        "cc": 103,
        "global_scratch_size": 384,
        "global_scratch_align": 128,
    }

    # Clear memory cache and verify disk-cache hit preserves num_warps, num_ctas, and scratch args.
    triton_call_mod._COMPILED_KERNEL_CACHE.clear()
    k2, _ = triton_call_mod.get_or_create_triton_kernel(
        lambda device, cc: FakeBackend(),
        "cuda",
        fake_fn,
        ["*bf16", "*bf16"],
        [],
        0,
        num_warps=4,
        num_stages=4,
        num_ctas=2,
        compute_capability=103,
        enable_fp_fusion=True,
        metaparams={"BM": 256, "BN": 256},
        dump=False,
    )
    assert len(created_kernels) == 2
    assert k2.record == k1.record

    # Verify cache key distinguishes num_ctas=1 vs num_ctas=2.
    key_1cta = triton_call_mod._make_triton_cache_key(
        fn=fake_fn,
        platform="cuda",
        compute_capability=103,
        signature=(("a", "*bf16"), ("b", "*bf16")),
        specialization=(),
        constants=(("BM", 256),),
        num_warps=4,
        num_stages=4,
        num_ctas=1,
        enable_fp_fusion=True,
    )
    key_2cta = triton_call_mod._make_triton_cache_key(
        fn=fake_fn,
        platform="cuda",
        compute_capability=103,
        signature=(("a", "*bf16"), ("b", "*bf16")),
        specialization=(),
        constants=(("BM", 256),),
        num_warps=4,
        num_stages=4,
        num_ctas=2,
        enable_fp_fusion=True,
    )
    assert key_1cta != key_2cta
