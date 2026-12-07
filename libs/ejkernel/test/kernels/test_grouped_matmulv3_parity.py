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

"""Parity tests for grouped_matmulv3 interfaces."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest
from ejkernel.kernels import _xla as xla_kernels
from ejkernel.kernels._pallas import tpu as pallas_tpu_kernels
from ejkernel.kernels._pallas.tpu.grouped_matmulv3 import _interface as pallas_interface
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.kernels._xla.grouped_matmulv3 import _interface as xla_interface


class TestGroupedMatmulV3Parity:
    """Validate API parity and registry wiring between TPU/Pallas and XLA."""

    def test_function_exists_in_both_interfaces(self):
        assert hasattr(xla_interface, "grouped_matmulv3")
        assert hasattr(pallas_interface, "grouped_matmulv3")

    def test_function_is_exported_from_backend_init_files(self):
        assert hasattr(xla_kernels, "grouped_matmulv3")
        assert hasattr(pallas_tpu_kernels, "grouped_matmulv3")

    def test_signature_and_defaults_match_exactly(self):
        xla_sig = inspect.signature(xla_interface.grouped_matmulv3)
        pallas_sig = inspect.signature(pallas_interface.grouped_matmulv3)
        assert list(xla_sig.parameters) == list(pallas_sig.parameters)
        for name in xla_sig.parameters:
            assert xla_sig.parameters[name].default == pallas_sig.parameters[name].default
            assert xla_sig.parameters[name].kind == pallas_sig.parameters[name].kind

    def test_registry_has_both_backends(self):
        xla_impl = kernel_registry.get("grouped_matmulv3", platform=Platform.XLA, backend=Backend.ANY)
        pallas_impl = kernel_registry.get("grouped_matmulv3", platform=Platform.PALLAS, backend=Backend.TPU)
        assert callable(xla_impl)
        assert callable(pallas_impl)

    def test_tilelang_interface_signature_matches_xla(self):
        tilelang_path = (
            Path(__file__).resolve().parents[2]
            / "ejkernel"
            / "kernels"
            / "_tilelang"
            / "grouped_matmulv3"
            / "_interface.py"
        )
        tree = ast.parse(tilelang_path.read_text(encoding="utf-8"), filename=str(tilelang_path))
        fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "grouped_matmulv3")
        tl_param_names = [arg.arg for arg in fn.args.args]
        xla_sig = inspect.signature(xla_interface.grouped_matmulv3)
        assert tl_param_names == list(xla_sig.parameters)


class TestNormalizeTiling:
    """Ensure _normalize_tiling clamps resolved_tm to a valid multiple of sublane."""

    @pytest.mark.parametrize(
        ("size_m", "sublane", "tm", "expected_tm"),
        [
            (12, 8, 10, 8),
            (20, 8, 18, 16),
            (16, 8, 10, 16),
            (6, 6, 4, 6),
            (12, 8, 0, 8),
        ],
    )
    def test_auto_kn_clamps_aligned_tm_to_sublane_multiple(self, monkeypatch, size_m, sublane, tm, expected_tm):
        from ejkernel.kernels._pallas.tpu.grouped_matmulv3._pallas_impl import Dimensions, TileSizes

        monkeypatch.setattr(
            pallas_interface,
            "calculate_tiling",
            lambda dims, *_args: TileSizes(tile_m=min(128, dims.size_m), tile_k=128, tile_n=128),
        )
        tile_fn = pallas_interface._normalize_tiling((tm, 0, 0), None, None)
        dims = Dimensions(
            size_m=size_m,
            size_k=128,
            size_n=128,
            size_group=2,
            size_lhs_group=2,
            size_lhs_sublane=sublane,
        )
        tiles = tile_fn(dims, None, None, 1024 * 1024, None)
        assert tiles.tile_m == expected_tm
        assert tiles.tile_m <= size_m
        assert tiles.tile_m <= sublane or tiles.tile_m % sublane == 0


class TestPreDequantDecision:
    """Pins the unquantized-lhs pre-dequantization contract.

    The pre-dequant branch rounds f32-dequantized weights into the lhs dtype
    (bf16) BEFORE the matmul, changing numerics versus the in-accumulator
    scale path. It therefore exists only for MXU-unsupported dtype pairs,
    where it is the sole way to execute at all. Supported pairs must keep the
    exact path no matter how narrow the rhs quant block is — easydel's
    default affine group size is 64, below the 128-wide MXU column, so a
    block-size trigger silently re-rounds every default quantized weight
    with no opt-out (the regression this class pins). Structural test only:
    the kernel's numerics are Pallas-TPU and cannot execute on CPU.
    """

    def test_supported_pairs_never_predequantize(self):
        from ejkernel.kernels._pallas.tpu.grouped_matmulv3._pallas_impl import (
            should_dequantize_rhs_before_matmul,
        )

        for has_scale in (False, True):
            for block in (16, 32, 64, 128, 256, 512):
                assert (
                    should_dequantize_rhs_before_matmul(
                        matmul_supported=True,
                        has_scale=has_scale,
                        rhs_quant_block_size=block,
                        mxu_size=128,
                    )
                    is False
                ), f"supported pair pre-dequantized at block={block}, has_scale={has_scale}"

    def test_unsupported_pairs_predequantize(self):
        from ejkernel.kernels._pallas.tpu.grouped_matmulv3._pallas_impl import (
            should_dequantize_rhs_before_matmul,
        )

        for has_scale in (False, True):
            assert (
                should_dequantize_rhs_before_matmul(
                    matmul_supported=False,
                    has_scale=has_scale,
                    rhs_quant_block_size=128,
                    mxu_size=128,
                )
                is True
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
