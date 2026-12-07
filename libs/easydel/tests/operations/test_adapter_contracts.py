# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Pure-Python contract tests for EasyDeL OperationImpl adapters under ``operations/kernels/``."""

from __future__ import annotations

import ast
import importlib
import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import easydel
import pytest
from easydel import operations as operations_pkg
from easydel.caching import RecurrentCacheView
from easydel.operations import OperationRegistry
from easydel.operations import kernels as kernels_pkg
from easydel.operations._operation_impl import OperationImpl
from easydel.operations.kernels import _common as common_helpers
from easydel.operations.kernels import _compressed_window_common as cw_common
from easydel.operations.requirements import CacheType, MetadataField

pytestmark = pytest.mark.cpu_ok

DEAD_FORWARD_METHODS = ("forward_cpu", "forward_cuda", "forward_rocm")

NEW_STATELESS_ADAPTERS: dict[str, str] = {
    "mean_pooling": "MeanPoolingOp",
    "topk": "TopKOp",
    "quantized_matmul": "QuantizedMatmulOp",
    "channelwise_quantized_matmul": "ChannelwiseQuantizedMatmulOp",
    "grouped_matmul": "GroupedMatmulOp",
    "grouped_matmul_channelwise": "GroupedMatmulChannelwiseOp",
    "grouped_matmul_w8a8": "GroupedMatmulW8A8Op",
    "moe_decode_fused_w8a8": "MoeDecodeFusedW8A8Op",
    "shared_expert_w8a8": "SharedExpertW8A8Op",
    "all_reduce": "AllReduceOp",
    "reduce_scatter": "ReduceScatterOp",
    "all_gather": "AllGatherOp",
    "all_gather_matmul": "AllGatherMatmulOp",
    "reduce_scatter_matmul": "ReduceScatterMatmulOp",
    "mhc_collapse": "MHCCollapseOp",
    "mhc_expand": "MHCExpandOp",
    "mhc_coefficients": "MHCCoefficientsOp",
    "mhc_decode_read": "MHCDecodeReadOp",
    "mhc_decode_write": "MHCDecodeWriteOp",
    "mhc_prefill_project": "MHCPrefillProjectOp",
    "mhc_prefill_read": "MHCPrefillReadOp",
    "mhc_prefill_write": "MHCPrefillWriteOp",
    "sinkhorn_knopp": "SinkhornKnoppOp",
    "causal_conv1d": "CausalConv1DOp",
    "alibi_blockwise_attention": "AlibiBlockwiseAttn",
    "packed_compressed_window_attention": "PackedCompressedWindowAttn",
    "paged_pool_topk": "PagedPoolTopKOp",
    "moe_local_ffn": "MoeLocalFfnOp",
    "moe_row_gather": "MoeRowGatherOp",
    "moe_row_gather_sum": "MoeRowGatherSumOp",
    "moe_row_gather_quantized": "MoeRowGatherQuantizedOp",
    "moe_row_gather_sum_packed": "MoeRowGatherSumPackedOp",
    "sparse_selected_attention": "SparseSelectedAttn",
    "kda_chunk_local": "KdaChunkLocalOp",
    "ragged_short_conv_decode": "RaggedShortConvDecodeOp",
}

NEW_RECURRENT_ADAPTERS: dict[str, str] = {
    "rwkv4": "RWKV4Op",
    "rwkv6": "RWKV6Op",
    "rwkv7": "RWKV7Op",
    "lightning_attention": "LightningAttnOp",
    "lightning_attn": "LightningAttnOp",
}

NEW_ADAPTER_MODULES = (
    "alibi_blockwise_attention",
    "causal_conv1d",
    "collectives",
    "dsa_sparse_attention",
    "grouped_matmul",
    "lightning_attention",
    "mean_pooling",
    "mhc",
    "moe_kernels",
    "packed_compressed_window_attention",
    "paged_pool_topk",
    "quantized_matmul",
    "rwkv",
    "topk",
)


def _all_registered_classes() -> set[type[OperationImpl]]:
    return {OperationRegistry.get(name) for name in OperationRegistry.list_implementations()}


def test_zero_registered_adapters_define_dead_forward_overrides():
    """No registered OperationImpl subclass (or its OperationImpl bases) may define dead forward_{cpu,cuda,rocm}."""
    offenders: list[str] = []
    for impl_cls in _all_registered_classes():
        for cls in impl_cls.__mro__:
            if cls is OperationImpl or not issubclass(cls, OperationImpl):
                continue
            for method_name in DEAD_FORWARD_METHODS:
                if method_name in cls.__dict__:
                    offenders.append(f"{cls.__module__}.{cls.__qualname__}.{method_name}")
    assert offenders == [], f"Dead forward overrides found: {sorted(set(offenders))}"


def test_every_registered_kernels_class_is_exported_in_kernels_all():
    """Every registered OperationImpl class defined under operations/kernels/ must be exported in __all__."""
    exported = set(kernels_pkg.__all__)
    missing: list[str] = []
    for impl_cls in _all_registered_classes():
        if not impl_cls.__module__.startswith("easydel.operations.kernels."):
            continue
        if impl_cls.__name__ not in exported:
            missing.append(impl_cls.__name__)
        else:
            assert getattr(kernels_pkg, impl_cls.__name__) is impl_cls
    assert missing == [], f"Registered classes missing from operations/kernels/__init__.__all__: {sorted(missing)}"


@pytest.mark.parametrize(("name", "cls_name"), sorted(NEW_STATELESS_ADAPTERS.items()))
def test_new_stateless_adapters_registered_and_cache_free(name: str, cls_name: str):
    """Every new stateless compute adapter is registered, cache-free, and requires no attention metadata."""
    impl_cls = OperationRegistry.get(name)
    assert impl_cls.__name__ == cls_name
    assert issubclass(impl_cls, OperationImpl)
    reqs = impl_cls.get_requirements()
    assert reqs.cache.requires_cache is False
    assert reqs.metadata.required == MetadataField.NONE
    assert CacheType.NONE in reqs.cache.supported or reqs.cache.is_compatible_with(CacheType.NONE)


@pytest.mark.parametrize(("name", "cls_name"), sorted(NEW_RECURRENT_ADAPTERS.items()))
def test_new_recurrent_adapters_registered_with_recurrent_cache_requirements(name: str, cls_name: str):
    """RWKV and Lightning Attention adapters declare recurrent/hybrid cache requirements."""
    impl_cls = OperationRegistry.get(name)
    assert impl_cls.__name__ == cls_name
    assert issubclass(impl_cls, OperationImpl)
    reqs = impl_cls.get_requirements()
    assert reqs.cache.requires_cache is True
    assert CacheType.RECURRENT in reqs.cache.supported
    assert CacheType.HYBRID in reqs.cache.supported
    assert reqs.cache.cache_view_class is RecurrentCacheView


@pytest.mark.parametrize("module_name", NEW_ADAPTER_MODULES)
def test_new_adapter_modules_only_use_public_ejkernel_modules(module_name: str):
    """New adapters must never import private ejkernel.kernels or inline Pallas/Triton kernels."""
    mod = importlib.import_module(f"easydel.operations.kernels.{module_name}")
    source = inspect.getsource(mod)
    forbidden = (
        r"ejkernel\.kernels\b|_pallas|_xla|_triton|_cuda|_cute|_tilelang|pallas_call|jax\.experimental\.pallas|\bpl\."
    )
    assert re.search(forbidden, source) is None
    assert re.search(r"from ejkernel\.modules|import ejkernel\.modules", source) is not None


def test_glm_moe_dsa_indexer_delegates_scores_to_ejkernel_indexer_scores():
    """GlmMoeDsaIndexerOp must delegate score computation to ejkernel.modules.indexer_scores."""
    mod = importlib.import_module("easydel.operations.kernels.glm_moe_dsa_indexer")
    source = inspect.getsource(mod)
    assert "indexer_scores" in source
    assert 'einsum("bshd,btd->bsht"' not in source
    assert 'einsum("bsht,bsh->bst"' not in source


def test_force_native_runtime_overrides_platform_resolution(monkeypatch):
    """FORCE_NATIVE_RUNTIME=1 forces platform='xla' in both shared platform resolvers."""
    monkeypatch.delenv("FORCE_NATIVE_RUNTIME", raising=False)
    assert cw_common.resolve_platform("pallas", "auto") == "pallas"
    assert common_helpers.resolve_platform("pallas") == "pallas"
    assert common_helpers.resolve_platform(None, cfg=SimpleNamespace(platform="triton")) == "triton"

    monkeypatch.setenv("FORCE_NATIVE_RUNTIME", "1")
    assert cw_common.resolve_platform("pallas", "auto") == "xla"
    assert cw_common.resolve_platform(None, "auto") == "xla"
    assert common_helpers.resolve_platform("pallas") == "xla"
    assert common_helpers.resolve_platform(None, cfg=SimpleNamespace(platform="triton")) == "xla"


@pytest.mark.parametrize(
    ("module_name", "attr_name", "impl_name", "args", "kwargs"),
    [
        ("rwkv", "ejkernel_rwkv4", "rwkv4", ("w", "u", "k", "v"), {}),
        ("rwkv", "ejkernel_rwkv6", "rwkv6", ("r", "k", "v", "w", "u"), {}),
        ("rwkv", "ejkernel_rwkv7", "rwkv7", ("r", "w", "k", "v", "a", "b"), {}),
        (
            "lightning_attention",
            "ejkernel_lightning_attention",
            "lightning_attention",
            ("q", "k", "v"),
            {"layer_idx": 0, "num_layers": 4},
        ),
        ("mean_pooling", "ejkernel_mean_pooling", "mean_pooling", ("x",), {}),
        ("quantized_matmul", "ejkernel_quantized_matmul", "quantized_matmul", ("x", "w", "s"), {}),
        (
            "quantized_matmul",
            "ejkernel_channelwise_quantized_matmul",
            "channelwise_quantized_matmul",
            ("x", "wq", "s"),
            {},
        ),
        ("grouped_matmul", "ejkernel_grouped_matmul", "grouped_matmul", ("lhs", "rhs", "gs"), {}),
        (
            "grouped_matmul",
            "ejkernel_grouped_matmul_channelwise",
            "grouped_matmul_channelwise",
            ("lhs", "c", "s", "gs"),
            {},
        ),
        (
            "grouped_matmul",
            "ejkernel_moe_decode_fused_w8a8",
            "moe_decode_fused_w8a8",
            ("x", "eid", "cw", "gc", "gs", "uc", "us", "dc", "ds", "ctrl"),
            {},
        ),
        ("grouped_matmul", "ejkernel_shared_expert_w8a8", "shared_expert_w8a8", ("r", "guc", "gus", "dc", "ds"), {}),
        ("collectives", "ejkernel_all_reduce", "all_reduce", ("x", "tp"), {}),
        ("collectives", "ejkernel_reduce_scatter", "reduce_scatter", ("x", "tp"), {}),
        ("collectives", "ejkernel_all_gather", "all_gather", ("x", "tp"), {}),
        ("collectives", "ejkernel_all_gather_matmul", "all_gather_matmul", ("x", "y", "tp"), {}),
        ("collectives", "ejkernel_reduce_scatter_matmul", "reduce_scatter_matmul", ("x", "y", "tp"), {}),
        ("mhc", "ejkernel_mhc_collapse", "mhc_collapse", ("x", "fn", "base", "scale"), {}),
        ("mhc", "ejkernel_mhc_expand", "mhc_expand", ("x", "out", "post", "comb"), {}),
        ("mhc", "ejkernel_mhc_coefficients", "mhc_coefficients", ("logits", "base", "scale"), {}),
        ("mhc", "ejkernel_mhc_decode_read", "mhc_decode_read", ("logits", "base", "scale", "streams"), {}),
        ("mhc", "ejkernel_mhc_decode_write", "mhc_decode_write", ("streams", "out", "table"), {}),
        ("mhc", "ejkernel_mhc_prefill_project", "mhc_prefill_project", ("streams", "fn"), {}),
        ("mhc", "ejkernel_mhc_prefill_read", "mhc_prefill_read", ("stats", "base", "scale", "streams", 128), {}),
        ("mhc", "ejkernel_mhc_prefill_write", "mhc_prefill_write", ("streams", "out", "table"), {}),
        ("mhc", "ejkernel_sinkhorn_knopp", "sinkhorn_knopp", ("mat",), {}),
        ("causal_conv1d", "ejkernel_causal_conv1d", "causal_conv1d", ("x", "weight"), {}),
        (
            "alibi_blockwise_attention",
            "ejkernel_alibi_blockwise_attention",
            "alibi_blockwise_attention",
            ("q", "k", "v"),
            {},
        ),
        (
            "packed_compressed_window_attention",
            "ejkernel_packed_compressed_window_attention",
            "packed_compressed_window_attention",
            ("q", "kv", "aux", "valid"),
            {},
        ),
        (
            "paged_pool_topk",
            "ejkernel_paged_pool_topk",
            "paged_pool_topk",
            ("q", "hw", "pages", "bt", "sids", "num_pools"),
            {"k": 4, "sm_scale": 0.125},
        ),
        ("moe_kernels", "ejkernel_moe_local_ffn", "moe_local_ffn", ("x", "w", "e", "wg", "wu", "wd"), {}),
        ("moe_kernels", "ejkernel_moe_row_gather", "moe_row_gather", ("x", "idx"), {}),
        ("moe_kernels", "ejkernel_moe_row_gather_sum", "moe_row_gather_sum", ("y", "idx", "w"), {}),
        ("moe_kernels", "ejkernel_moe_row_gather_quantized", "moe_row_gather_quantized", ("c", "s", "idx"), {}),
        (
            "moe_kernels",
            "ejkernel_moe_row_gather_sum_packed",
            "moe_row_gather_sum_packed",
            ("packed", "idx", "w", 64, 2),
            {},
        ),
        (
            "dsa_sparse_attention",
            "ejkernel_sparse_selected_attention",
            "sparse_selected_attention",
            ("q", "k", "v", "mask"),
            {},
        ),
        ("kda", "ejkernel_kda_chunk_local", "kda_chunk_local", ("k_beta", "k", "q", "g_cumsum"), {}),
        (
            "inference_conv1d",
            "ragged_short_conv_decode",
            "ragged_short_conv_decode",
            ("x", "conv_state", "token_slots", "weight"),
            {},
        ),
    ],
)
def test_new_adapters_honor_force_native_runtime_with_minimal_metadata(
    monkeypatch, module_name: str, attr_name: str, impl_name: str, args: tuple, kwargs: dict
):
    """Every new adapter works with minimal metadata and forces platform='xla' when FORCE_NATIVE_RUNTIME=1."""
    mod = importlib.import_module(f"easydel.operations.kernels.{module_name}")
    captured: dict = {}

    def spy(*call_args, **call_kwargs):
        captured["args"] = call_args
        captured["kwargs"] = call_kwargs
        return "sentinel"

    monkeypatch.setattr(mod, attr_name, spy)
    monkeypatch.setenv("FORCE_NATIVE_RUNTIME", "1")

    op = OperationRegistry.create(impl_name, SimpleNamespace())
    result = op.forward_native(*args, platform="pallas", **kwargs)
    assert result == "sentinel"
    assert captured["kwargs"]["platform"] == "xla"


def test_topk_adapter_honors_force_native_runtime_and_minimal_metadata(monkeypatch):
    """TopKOp honors FORCE_NATIVE_RUNTIME=1, explicit platforms, and delegates platform='auto' to heuristics."""
    mod = importlib.import_module("easydel.operations.kernels.topk")
    captured: dict = {}

    def spy(*call_args, **call_kwargs):
        captured["args"] = call_args
        captured["kwargs"] = call_kwargs
        return ("vals", "idx")

    monkeypatch.setattr(mod, "ejkernel_topk", spy)
    monkeypatch.setenv("FORCE_NATIVE_RUNTIME", "1")

    op = OperationRegistry.create("topk", SimpleNamespace())
    assert op.forward_native("operand", 4, platform="pallas") == ("vals", "idx")
    assert captured["kwargs"]["cfg"].platform == "xla"
    assert captured["kwargs"]["cfg"].backend == "any"

    monkeypatch.delenv("FORCE_NATIVE_RUNTIME", raising=False)
    assert op.forward_native("operand", 4, platform="auto") == ("vals", "idx")
    assert captured["kwargs"]["cfg"] is None

    assert op.forward_native("operand", 4, platform="pallas") == ("vals", "idx")
    assert captured["kwargs"]["cfg"].platform == "pallas"
    assert captured["kwargs"]["cfg"].backend == "tpu"


def test_unified_attention_force_native_and_cfg_platform(monkeypatch):
    """UnifiedAttn bypasses the non-GPU NotImplementedError under FORCE_NATIVE_RUNTIME=1 and honors cfg.platform."""
    mod = importlib.import_module("easydel.operations.kernels.unified_attention")
    monkeypatch.setattr(mod.jax, "default_backend", lambda: "cpu")

    # Without FORCE_NATIVE_RUNTIME and without cfg.platform='xla', non-GPU still raises NotImplementedError.
    monkeypatch.delenv("FORCE_NATIVE_RUNTIME", raising=False)
    meta_default = SimpleNamespace(get_operation_config=lambda name: None)
    op = OperationRegistry.create("unified_attention", meta_default)
    with pytest.raises(NotImplementedError, match="GPU"):
        op.forward_native("q", None, "meta")

    # With FORCE_NATIVE_RUNTIME=1, non-GPU passes the GPU guard and reaches cache_view validation.
    monkeypatch.setenv("FORCE_NATIVE_RUNTIME", "1")
    with pytest.raises(ValueError, match="cache_view"):
        op.forward_native("q", None, "meta")

    # Without FORCE_NATIVE_RUNTIME, explicit cfg.platform='xla' also bypasses the GPU-only guard.
    monkeypatch.delenv("FORCE_NATIVE_RUNTIME", raising=False)
    meta_xla = SimpleNamespace(get_operation_config=lambda name: SimpleNamespace(platform="xla"))
    op_xla = OperationRegistry.create("unified_attention", meta_xla)
    with pytest.raises(ValueError, match="cache_view"):
        op_xla.forward_native("q", None, "meta")


def test_paged_flash_attention_force_native_bypasses_gpu_guard(monkeypatch):
    """PagedFlashAttn bypasses the non-GPU NotImplementedError under FORCE_NATIVE_RUNTIME=1."""
    mod = importlib.import_module("easydel.operations.kernels.paged_flash_attention")
    monkeypatch.setattr(mod.jax, "default_backend", lambda: "cpu")

    monkeypatch.delenv("FORCE_NATIVE_RUNTIME", raising=False)
    op = OperationRegistry.create("paged_flash_attention", SimpleNamespace())
    with pytest.raises(NotImplementedError, match="GPU"):
        op.forward_native("q", None, None, None, None)

    monkeypatch.setenv("FORCE_NATIVE_RUNTIME", "1")
    with pytest.raises(ValueError, match="cache_view"):
        op.forward_native("q", None, None, None, None)


def test_grouped_matmul_w8a8_adapter_works_with_minimal_metadata(monkeypatch):
    """GroupedMatmulW8A8Op delegates cleanly to ejkernel with minimal metadata."""
    mod = importlib.import_module("easydel.operations.kernels.grouped_matmul")
    captured: dict = {}

    def spy(*call_args, **call_kwargs):
        captured["args"] = call_args
        captured["kwargs"] = call_kwargs
        return "w8a8_sentinel"

    monkeypatch.setattr(mod, "ejkernel_grouped_matmul_w8a8", spy)
    op = OperationRegistry.create("grouped_matmul_w8a8", SimpleNamespace())
    assert op.forward_native("lhs", "codes", "scales", "gs") == "w8a8_sentinel"
    assert captured["args"] == ("lhs", "codes", "scales", "gs")


def test_new_adapters_exported_in_operations_all():
    """Every registered operation adapter class must be exported from top-level ``easydel.operations``."""
    exported = set(operations_pkg.__all__)
    expected = {**NEW_STATELESS_ADAPTERS, **NEW_RECURRENT_ADAPTERS, "fused_mlp": "FusedMlpOp"}
    missing: list[str] = []
    for impl_name, cls_name in sorted(expected.items()):
        if cls_name not in exported:
            missing.append(cls_name)
        else:
            assert getattr(operations_pkg, cls_name) is OperationRegistry.get(impl_name)
    assert missing == [], f"Adapter classes missing from easydel.operations.__all__: {missing}"


def test_zero_private_ejkernel_kernels_imports_in_easydel():
    """No Python module under ``libs/easydel/easydel/`` may import private ``ejkernel.kernels``."""
    pkg_root = Path(easydel.__file__).resolve().parent
    offenders: list[str] = []
    for py_path in sorted(pkg_root.rglob("*.py")):
        source = py_path.read_text(encoding="utf-8")
        rel = py_path.relative_to(pkg_root).as_posix()
        tree = ast.parse(source, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "ejkernel.kernels" or alias.name.startswith("ejkernel.kernels."):
                        offenders.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if (
                    mod == "ejkernel.kernels"
                    or mod.startswith("ejkernel.kernels.")
                    or (mod == "ejkernel" and any(alias.name == "kernels" for alias in node.names))
                ):
                    offenders.append(f"{rel}:{node.lineno}: from {mod} import ...")
        if re.search(r"\bejkernel\.kernels\b", source):
            offenders.append(f"{rel}: text reference to ejkernel.kernels")
    assert offenders == [], f"Private ejkernel.kernels references found in easydel: {offenders}"


def test_compressed_window_attention_forwards_selected_scores(monkeypatch):
    """CompressedWindowAttn forwards optional ``selected_scores`` as float32 to eJKernel."""
    mod = importlib.import_module("easydel.operations.kernels.compressed_window_attention")
    captured: dict = {}

    class _FakeArray:
        def __init__(self, name: str, shape: tuple[int, ...], dtype: str = "bf16"):
            self.name = name
            self.shape = shape
            self.dtype = dtype

        def astype(self, dtype):
            return _FakeArray(self.name, self.shape, str(dtype))

    def spy(*call_args, **call_kwargs):
        captured["args"] = call_args
        captured["kwargs"] = call_kwargs
        return "cw_out"

    monkeypatch.setattr(mod, "_ejkernel_compressed_window_attention", spy)
    monkeypatch.setattr(mod, "head_parallel_shard_map", lambda *a, **kw: {})
    meta = SimpleNamespace(runtime_dtype="bf16", get_operation_config=lambda _name: None)
    op = OperationRegistry.create("compressed_window_attention", meta)
    out = op.forward_native(
        _FakeArray("q", (1, 4, 8, 16)),
        _FakeArray("kv", (1, 12, 16)),
        _FakeArray("bias", (1, 8, 0)),
        _FakeArray("aux", (4,)),
        window=4,
        token_kv_len=8,
        token_valid=_FakeArray("valid", (1, 8)),
        entry_topk=_FakeArray("topk", (1, 8, 2)),
        selected_scores=_FakeArray("scores", (1, 8, 2)),
    )
    assert out.attention_outputs == "cw_out"
    assert captured["kwargs"]["selected_scores"].name == "scores"
    assert "float32" in captured["kwargs"]["selected_scores"].dtype


def test_fused_mlp_forwards_act_params_without_redundant_cast_or_reshape(monkeypatch):
    """FusedMlpOp forwards ``act_params`` and skips redundant casts/reshapes on matching 2D inputs."""
    mod = importlib.import_module("easydel.operations.kernels.fused_mlp")
    captured: dict = {}

    class _Strict2DArray:
        def __init__(self, shape: tuple[int, ...], dtype: str):
            self.shape = shape
            self.dtype = dtype
            self.ndim = len(shape)

        def astype(self, _dtype):
            raise AssertionError("Redundant astype() should not be called when dtype already matches")

        def reshape(self, *_shape):
            raise AssertionError("Redundant reshape() should not be called for 2D inputs")

    x2d = _Strict2DArray((16, 32), "bf16")
    out2d = _Strict2DArray((16, 32), "bf16")

    def spy(*call_args, **call_kwargs):
        captured["args"] = call_args
        captured["kwargs"] = call_kwargs
        return out2d

    monkeypatch.setattr(mod, "ejkernel_fused_mlp", spy)
    monkeypatch.delenv("FORCE_NATIVE_RUNTIME", raising=False)
    meta = SimpleNamespace(runtime_dtype="bf16", platform="jax", get_operation_config=lambda _name: None)
    op = OperationRegistry.create("fused_mlp", meta)
    result = op.forward_native(x2d, "wg", "wu", "wd", activation="clamped_swiglu", act_params=(7.0, 1.0))
    assert result is out2d
    assert captured["args"][0] is x2d
    assert captured["kwargs"]["act_params"] == (7.0, 1.0)
    assert "platform" not in captured["kwargs"]


def test_grouped_matmul_forwards_fuse_act_params(monkeypatch):
    """GroupedMatmulOp forwards fuse_act and normalized fuse_act_params to ejkernel.modules.operations.grouped_matmul."""
    mod = importlib.import_module("easydel.operations.kernels.grouped_matmul")
    captured: dict = {}

    def spy(*call_args, **call_kwargs):
        captured["args"] = call_args
        captured["kwargs"] = call_kwargs
        return "gmm_out"

    monkeypatch.setattr(mod, "ejkernel_grouped_matmul", spy)
    monkeypatch.delenv("FORCE_NATIVE_RUNTIME", raising=False)
    op = OperationRegistry.create("grouped_matmul", SimpleNamespace())
    result = op.forward_native("lhs", "rhs", "gs", use_v3=True, fuse_act="situ", fuse_act_params=(4, 8))
    assert result == "gmm_out"
    assert captured["kwargs"]["use_v3"] is True
    assert captured["kwargs"]["fuse_act"] == "situ"
    assert captured["kwargs"]["fuse_act_params"] == (4.0, 8.0)
