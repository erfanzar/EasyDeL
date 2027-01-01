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

"""CuTe DSL kernel implementations for NVIDIA GPUs.

This package provides CUTLASS CuTe DSL kernels integrated with JAX via
custom calls. Implementations are registered with the kernel registry
under the "cute" platform.
"""

from .blocksparse_attention import blocksparse_attention
from .chunked_prefill_paged_decode import chunked_prefill_paged_decode
from .flash_attention import flash_attention
from .gated_residual import gated_residual_inject, gated_residual_inject_rms_norm, gated_residual_mix_mean
from .grouped_matmul import grouped_matmul
from .moe_row_scatter import moe_row_scatter
from .qsa_block_sparse_attention import qsa_block_sparse_attention
from .qsa_block_topk_select import qsa_block_topk_select
from .quantized_matmul import quantized_matmul
from .rms_norm import rms_norm, rms_norm_gated
from .unified_attention import unified_attention

__all__ = [
    "blocksparse_attention",
    "chunked_prefill_paged_decode",
    "flash_attention",
    "gated_residual_inject",
    "gated_residual_inject_rms_norm",
    "gated_residual_mix_mean",
    "grouped_matmul",
    "moe_row_scatter",
    "qsa_block_sparse_attention",
    "qsa_block_topk_select",
    "quantized_matmul",
    "rms_norm",
    "rms_norm_gated",
    "unified_attention",
]
