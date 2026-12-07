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


"""Pallas TPU kernel implementations (Mosaic backend).

Provides TPU-optimized kernels compiled through JAX Pallas with the Mosaic
(XLA extension) backend.  Kernels exploit the TPU Matrix Multiply Unit (MXU),
the VMEM (on-chip vector memory) / HBM hierarchy, and the TPU's DMA engine for
asynchronous data movement.

Available kernels:
    all_gather_matmul: Bidirectional ring all-gather fused with matmul; uses
        TPU DMA for peer-to-peer data movement across devices.
    blocksparse_attention: Block-sparse (Splash) attention with support for
        causal, local, chunked-causal, and fully-custom sparsity patterns.
    deepseek_attn: DeepSeek-style sparse attention combining MLA with a
        lightning indexer for KV cache selection.
    flash_attention: Memory-efficient exact attention (FlashAttention-TPU).
    flash_mla: Multi-head latent attention forward pass.
    fused_cross_entropy: Fused sparse cross-entropy with analytic backward.
    fused_kl_divergence: Fused KL divergence with analytic student backward.
    gated_delta_rule: Gated delta-rule linear attention recurrence.
    grouped_matmul: Grouped (expert) matrix multiplication (v1).
    grouped_matmulv2: Grouped matmul v2 with improved tiling.
    grouped_matmulv3: Grouped matmul v3 with further optimizations.
    multi_latent_ragged_page_attention: MLA ragged paged attention (v1).
    multi_latent_ragged_page_attention_v2: MLA ragged paged attention v2.
    page_attention: Standard paged KV-cache attention.
    prefill_page_attention: Prefill-phase paged attention.
    quantized_matmul: Packed-weight quantized matrix multiplication.
    ragged_decode_attention: Decode-phase attention for ragged batches.
    ragged_gated_delta_rule: Ragged-batch gated delta-rule recurrence.
    ragged_gated_delta_rule_v2: Packed-inference ragged GDN v2 forward pass.
    ragged_gdn_conv_decode: Fused causal Conv1D + SiLU + L2Norm + GDN decode.
    ragged_page_attention_v2: Variable-length paged attention v2.
    ragged_page_attention_v3: Variable-length paged attention v3 (VMEM-safe).
    reduce_scatter_matmul: Matmul fused with reduce-scatter collective.
    ring_attention: Distributed attention using ring all-reduce collectives.
    sparse_multi_latent_ragged_page_attention: MLA ragged paged attention over selected chunks.
"""

from .all_gather import all_gather
from .all_gather_matmul import all_gather_matmul
from .all_reduce import all_reduce
from .blocksparse_attention import blocksparse_attention as blocksparse_attention
from .compressed_window_attention import compressed_window_attention
from .compressed_window_decode import compressed_window_decode
from .deepseek_attn import deepseek_attn
from .dsa_gather_attention import dsa_gather_attention
from .dsa_sparse_attention import dsa_sparse_attention
from .dual_stream_attention import dual_stream_attention
from .dual_stream_ragged_page_attention import dual_stream_ragged_page_attention
from .flash_attention import flash_attention
from .flash_mla import flash_mla
from .fused_conv_decode import fused_conv_decode
from .fused_cross_entropy import fused_cross_entropy
from .fused_kl_divergence import fused_kl_divergence
from .fused_mlp import fused_mlp_bf16_pallas, fused_mlp_w4a4_pallas
from .gated_delta_rule import gated_delta_rule
from .gated_delta_rule_grouped_decode import gated_delta_rule_grouped_decode
from .gdn_spec_window import gdn_spec_window_states
from .grouped_matmul import grouped_matmul
from .grouped_matmul_channelwise import grouped_matmul_channelwise
from .grouped_matmulv2 import grouped_matmulv2
from .grouped_matmulv3 import grouped_matmulv3
from .indexer_scores import indexer_scores
from .kda_chunk import kda_chunk
from .kda_chunk_local import kda_chunk_local
from .mhc_coefficients import mhc_coefficients
from .mhc_decode_fused import mhc_decode_read, mhc_decode_write
from .mhc_fused import mhc_collapse, mhc_expand
from .mhc_prefill_fused import mhc_prefill_project, mhc_prefill_read, mhc_prefill_write
from .moe_decode_fused_w8a8 import moe_decode_fused_w8a8
from .moe_local_ffn import moe_local_ffn
from .moe_row_gather import moe_row_gather, moe_row_gather_quantized, moe_row_gather_sum, moe_row_gather_sum_packed
from .multi_latent_ragged_page_attention import multi_latent_ragged_page_attention
from .multi_latent_ragged_page_attention_v2 import multi_latent_ragged_page_attention_v2
from .page_attention import page_attention
from .paged_pool_topk import paged_pool_topk
from .prefill_page_attention import prefill_page_attention
from .quantized_matmul import quantized_matmul
from .ragged_decode_attention import ragged_decode_attention
from .ragged_gated_delta_rule import ragged_gated_delta_rule as ragged_gated_delta_rule
from .ragged_gated_delta_rule_v2 import ragged_gated_delta_rule_v2, ragged_gdn_conv_decode
from .ragged_kda import ragged_kda
from .ragged_kda_conv_decode import ragged_kda_conv_decode
from .ragged_kda_decode import ragged_kda_decode
from .ragged_kda_short import ragged_kda_short
from .ragged_page_attention_v2 import ragged_page_attention_v2
from .ragged_page_attention_v3 import ragged_page_attention_v3
from .ragged_short_conv_decode import ragged_short_conv_decode
from .reduce_scatter import reduce_scatter
from .reduce_scatter_matmul import reduce_scatter_matmul
from .relative_bias_attention import relative_bias_attention
from .relative_bias_ragged_page_attention import relative_bias_ragged_page_attention
from .ring_attention import ring_attention
from .row_permute import row_permute
from .shared_expert_w8a8 import shared_expert_w8a8
from .sinkhorn_knopp import sinkhorn_knopp
from .sparse_multi_latent_ragged_page_attention import sparse_multi_latent_ragged_page_attention
from .sparse_selected_attention import sparse_selected_attention
from .topk import topk as topk

__all__ = (
    "all_gather",
    "all_gather_matmul",
    "all_reduce",
    "blocksparse_attention",
    "compressed_window_attention",
    "compressed_window_decode",
    "deepseek_attn",
    "dsa_gather_attention",
    "dsa_sparse_attention",
    "dual_stream_attention",
    "dual_stream_ragged_page_attention",
    "flash_attention",
    "flash_mla",
    "fused_conv_decode",
    "fused_cross_entropy",
    "fused_kl_divergence",
    "fused_mlp_bf16_pallas",
    "fused_mlp_w4a4_pallas",
    "gated_delta_rule",
    "gated_delta_rule_grouped_decode",
    "gdn_spec_window_states",
    "grouped_matmul",
    "grouped_matmul_channelwise",
    "grouped_matmulv2",
    "grouped_matmulv3",
    "indexer_scores",
    "kda_chunk",
    "kda_chunk_local",
    "mhc_coefficients",
    "mhc_collapse",
    "mhc_decode_read",
    "mhc_decode_write",
    "mhc_expand",
    "mhc_prefill_project",
    "mhc_prefill_read",
    "mhc_prefill_write",
    "moe_decode_fused_w8a8",
    "moe_local_ffn",
    "moe_row_gather",
    "moe_row_gather_quantized",
    "moe_row_gather_sum",
    "moe_row_gather_sum_packed",
    "multi_latent_ragged_page_attention",
    "multi_latent_ragged_page_attention_v2",
    "page_attention",
    "paged_pool_topk",
    "prefill_page_attention",
    "quantized_matmul",
    "ragged_decode_attention",
    "ragged_gated_delta_rule",
    "ragged_gated_delta_rule_v2",
    "ragged_gdn_conv_decode",
    "ragged_kda",
    "ragged_kda_conv_decode",
    "ragged_kda_decode",
    "ragged_kda_short",
    "ragged_page_attention_v2",
    "ragged_page_attention_v3",
    "ragged_short_conv_decode",
    "reduce_scatter",
    "reduce_scatter_matmul",
    "relative_bias_attention",
    "relative_bias_ragged_page_attention",
    "ring_attention",
    "row_permute",
    "shared_expert_w8a8",
    "sinkhorn_knopp",
    "sparse_multi_latent_ragged_page_attention",
    "sparse_selected_attention",
)
