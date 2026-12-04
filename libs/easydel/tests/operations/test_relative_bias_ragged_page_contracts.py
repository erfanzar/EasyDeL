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

"""Pure-Python contract tests for RelativeBiasRaggedPageAttn and RaggedCausalConv1D requirements."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_ok


def test_relative_bias_rpa_registration_and_requirements():
    """Verify OperationRegistry lookup, requirements, and ParallelHybridCacheView compatibility."""
    from easydel.caching import RaggedPagesCacheView
    from easydel.operations import (
        OperationRegistry,
        RelativeBiasRaggedPageAttentionConfig,
        RelativeBiasRaggedPageAttn,
    )
    from easydel.operations.requirements import CacheType, MetadataField

    assert OperationRegistry.get("relative_bias_ragged_page_attention") is RelativeBiasRaggedPageAttn
    assert RelativeBiasRaggedPageAttn.get_impl_name() == "relative_bias_ragged_page_attention"
    assert RelativeBiasRaggedPageAttentionConfig is not None

    reqs = RelativeBiasRaggedPageAttn.get_requirements()
    expected_fields = (
        MetadataField.SEQ_LENS
        | MetadataField.CONTEXT_LENS
        | MetadataField.POSITIONS
        | MetadataField.QUERY_START_LOC
        | MetadataField.PAGES_TABLES
        | MetadataField.REQUEST_DISTRIBUTION
    )
    assert reqs.metadata.required == expected_fields
    assert (reqs.cache.supported & CacheType.RAGGED_PAGES) == CacheType.RAGGED_PAGES
    assert (reqs.cache.supported & CacheType.HYBRID) == CacheType.HYBRID
    assert reqs.cache.cache_view_class is RaggedPagesCacheView


def test_ragged_causal_conv1d_declares_recurrent_cache_view():
    """Verify RaggedCausalConv1D declares RecurrentCacheView so operation_cache discovers ParallelHybridCacheView."""
    from easydel.caching import RecurrentCacheView
    from easydel.operations import OperationRegistry
    from easydel.operations.kernels import RaggedCausalConv1D
    from easydel.operations.requirements import CacheType, MetadataField

    assert OperationRegistry.get("ragged_causal_conv1d") is RaggedCausalConv1D
    reqs = RaggedCausalConv1D.get_requirements()
    assert reqs.cache.cache_view_class is RecurrentCacheView
    assert (reqs.cache.supported & CacheType.RECURRENT) == CacheType.RECURRENT
    assert (reqs.cache.supported & CacheType.HYBRID) == CacheType.HYBRID
    assert (reqs.metadata.required & MetadataField.STATE_INDICES) == MetadataField.STATE_INDICES


def test_ejkernel_registry_signatures_and_benchmark_spec():
    """Verify eJKernel XLA & TPU Pallas registry signatures match and benchmark spec is registered."""
    from ejkernel.kernels._registry import Backend, Platform, kernel_registry
    from ejkernel.modules import (
        RelativeBiasRaggedPageAttention,
        RelativeBiasRaggedPageAttentionConfig,
        relative_bias_ragged_page_attention,
    )

    assert "create_shard_map_wrapper" in RelativeBiasRaggedPageAttention.__dict__
    assert callable(relative_bias_ragged_page_attention)
    assert RelativeBiasRaggedPageAttentionConfig().platform == "auto"

    kernel_registry.validate_signatures("relative_bias_ragged_page_attention")
    assert callable(
        kernel_registry.get("relative_bias_ragged_page_attention", platform=Platform.XLA, backend=Backend.ANY)
    )
    assert callable(
        kernel_registry.get("relative_bias_ragged_page_attention", platform=Platform.PALLAS, backend=Backend.TPU)
    )

    bench_path = Path(__file__).resolve().parents[3] / "ejkernel" / "benchmarks" / "_op_benchmark_registry.py"
    spec = importlib.util.spec_from_file_location("_op_benchmark_registry_check", bench_path)
    assert spec is not None and spec.loader is not None
    bench_src = bench_path.read_text(encoding="utf-8")
    assert '"relative_bias_ragged_page_attention": OpBenchmarkSpec(' in bench_src


def test_easydel_adapter_has_no_private_ejkernel_imports():
    """Golden Rule #1/#7: EasyDeL adapter must import only public ejkernel.modules symbols."""
    adapter_path = (
        Path(__file__).resolve().parents[2]
        / "easydel"
        / "operations"
        / "kernels"
        / "relative_bias_ragged_page_attention.py"
    )
    tree = ast.parse(adapter_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names]
            if isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
            for name in names:
                for forbidden in ("ejkernel.kernels", "_pallas", "_xla", "pallas"):
                    assert forbidden not in name, f"Adapter must not import private symbol {name!r}"
