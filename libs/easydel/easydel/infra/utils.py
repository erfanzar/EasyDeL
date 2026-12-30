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

"""Utility functions and helpers for EasyDeL infrastructure."""

from __future__ import annotations

import inspect
import re
import sys
import types
import typing as tp
import warnings
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import partial, wraps

import jax
import jax.extend
import jax.tree_util
import numpy as np
import spectrax as spx
from eformer.loggings import get_logger
from eformer.pytree import auto_pytree
from einops import rearrange
from jax import numpy as jnp
from jax.extend.core import jaxprs_in_params
from jaxtyping import Array, DTypeLike, PRNGKeyArray
from spectrax import nn, with_sharding_constraint
from tqdm.auto import tqdm

from easydel.layers import ParallelLinear, eLoRA
from easydel.utils.compiling_utils import hash_fn
from easydel.utils.traversals import flatten_dict, unflatten_dict

from .errors import EasyDeLBlockWiseFFNError
from .etils import GRADIENT_CHECKPOINT_TARGETS, EasyDeLGradientCheckPointers

warnings.filterwarnings("ignore", message="Primitive dynamic_update_slice was not handled by class")
logger = get_logger(__name__)

_ATTN_CHECKPOINT_NAME_PATTERN = re.compile(r"^attn_")
_LMHEAD_CHECKPOINT_NAME_PATTERN = re.compile(r"^lm_head_")
_MLP_CHECKPOINT_NAME_PATTERN = re.compile(r"^mlp_")

_SAVE_ATTN_FWD_NAMES: frozenset[str] = frozenset(
    {
        "attn_fwd_out",
        "attn_fwd_lse",
    }
)
_SAVE_ATTN_FWD_PRIMITIVES: frozenset[str] = frozenset(
    {
        "dot_product_attention_fwd",
        "dot_product_attention_fwd_wrapper",
        "dot_product_attention_fp8_fwd",
        "dot_product_attention_fp8_fwd_wrapper",
        "flash_attention_fwd",
    }
)
_SAVE_SSM_FWD_NAMES: frozenset[str] = frozenset(
    {
        "ssm_fwd_out",
        "ssm_fwd_dA_cumsum",
        "ssm_fwd_prev_states",
        "ssm_fwd_chunk_gates",
        "gdr_fwd_out",
        "gdr_fwd_prev_h",
        "gdr_fwd_v_new",
        "kda_fwd_out",
        "kda_fwd_prev_h",
        "kda_fwd_v_new",
    }
)
_SAVE_MOE_UP_FWD_NAMES: frozenset[str] = frozenset({"moe_up_fwd"})
_SAVE_MOE_DISPATCH_FWD_NAMES: frozenset[str] = frozenset({"moe_dispatch"})
_SAVE_MOE_ROUTE_META_NAMES: frozenset[str] = frozenset({"moe_route_meta"})
_SAVE_ATTN_PROJ_FWD_NAMES: frozenset[str] = frozenset(
    {
        "attn_qkv",
        "attn_query",
        "attn_key",
        "attn_value",
    }
)
_SAVE_MOE_SHARED_UP_FWD_NAMES: frozenset[str] = frozenset({"moe_shared_up"})
_SAVE_SSM_INPROJ_FWD_NAMES: frozenset[str] = frozenset({"ssm_input_proj"})
_SAVE_SSM_CONV_NORM_FWD_NAMES: frozenset[str] = frozenset(
    {
        "ssm_conv_out",
        "ssm_norm_out",
        "conv_fwd",
        "norm_fwd",
    }
)
_SAVE_SSM_WY_FWD_NAMES: frozenset[str] = frozenset(
    {
        "gdr_fwd_wy",
        "kda_fwd_wy",
    }
)
_SAVE_MHC_FWD_NAMES: frozenset[str] = frozenset(
    {
        "mhc_coefficients",
        "mhc_logits",
    }
)
_SAVE_MOE_DOWN_FWD_NAMES: frozenset[str] = frozenset({"mlp_down"})
_SAVE_ATTN_TILELANG_PREFIXES: tuple[str, ...] = (
    "flash_attn_fwd",
    "fa_fwd",
    "bs_fwd",
    "cwa_fwd",
    "cwa_sparse_ent_fwd",
    "dsa_sparse_fwd",
    "dsa_gather_fwd",
    "qsa_block_sparse_fwd",
    "qsa_block_topk_select_fwd",
)
_SAVE_SSM_CONV_NORM_TILELANG_PREFIXES: tuple[str, ...] = (
    "causal_conv1d_fwd",
    "rms_norm_gated_fwd",
)
_SAVE_SSM_WY_TILELANG_PREFIXES: tuple[str, ...] = (
    "gdr_chunk_wy_prep",
    "kda_chunk_wy_prep",
    "ssm2_chunk_cumsum_and_states",
)
_SAVE_MHC_TILELANG_PREFIXES: tuple[str, ...] = (
    "mhc_coefficients_fwd",
    "mhc_expand_",
    "mhc_collapse_",
    "mhc_prefill_",
)
SELECTIVE_FWD_REMAT_POLICIES: frozenset[str] = frozenset(
    {
        "save_attn_fwd",
        "save_attn_ssm_fwd",
        "save_attn_moe_fwd",
        "save_attn_ssm_quarter_moe_fwd",
        "save_attn_ssm_third_moe_fwd",
        "save_attn_ssm_five_twelfths_moe_fwd",
        "save_attn_ssm_half_moe_fwd",
        "save_attn_ssm_half_moe_half_wy_fwd",
        "save_attn_ssm_half_moe_wy_fwd",
        "save_attn_ssm_60pct_moe_fwd",
        "save_attn_ssm_60pct_moe_quarter_wy_fwd",
        "save_attn_ssm_60pct_moe_half_wy_fwd",
        "save_attn_ssm_60pct_moe_wy_fwd",
        "save_attn_ssm_65pct_moe_fwd",
        "save_attn_ssm_two_thirds_moe_fwd",
        "save_attn_ssm_70pct_moe_fwd",
        "save_attn_ssm_three_quarters_moe_fwd",
        "save_attn_ssm_most_moe_fwd",
        "save_attn_ssm_90pct_moe_fwd",
        "save_attn_ssm_near_all_moe_fwd",
        "save_attn_ssm_moe_fwd",
        "save_attn_ssm_moe_half_dispatch_fwd",
        "save_attn_ssm_moe_dispatch_fwd",
        "save_attn_ssm_moe_half_wy_fwd",
        "save_attn_ssm_moe_two_thirds_wy_fwd",
        "save_attn_ssm_moe_70pct_wy_fwd",
        "save_attn_ssm_moe_three_quarters_wy_fwd",
        "save_attn_ssm_moe_80pct_wy_fwd",
        "save_attn_ssm_moe_90pct_wy_fwd",
        "save_attn_ssm_moe_wy_fwd",
        "save_attn_ssm_moe_proj_fwd",
        "save_attn_ssm_inproj_moe_fwd",
        "save_attn_ssm_moe_down_fwd",
        "save_attn_ssm_conv_moe_fwd",
        "save_attn_ssm_full_moe_fwd",
    }
)


def _tilelang_prim_func_name(prim_func: tp.Any) -> str:
    """Return the global symbol name of a TileLang ``@T.prim_func`` (or callable stub)."""
    if prim_func is None:
        return ""
    attrs = getattr(prim_func, "attrs", None)
    if attrs is not None:
        try:
            if "global_symbol" in attrs:
                sym = attrs["global_symbol"]
                return str(getattr(sym, "value", sym))
        except Exception:
            pass
    return str(getattr(prim_func, "__name__", ""))


def _save_attn_fwd_policy(prim, *avals, **params) -> bool:
    """Save only attention forward outputs/LSE and recompute everything else.

    Matches both explicit ``checkpoint_name`` tags (``"attn_fwd_out"`` and
    ``"attn_fwd_lse"``) used by block-causal cuDNN SDPA so JAX DCE retains only
    the merged ``(out, lse)`` rather than raw per-chunk sub-block outputs (and
    remains compatible with both ``remat2`` and ``remat3``), as well as raw
    cuDNN/Flash attention forward primitives for single-chunk paths.
    """
    del avals
    prim_name = getattr(prim, "name", "")
    if prim_name == "name":
        return params.get("name") in _SAVE_ATTN_FWD_NAMES or params.get("name") in _SAVE_MOE_ROUTE_META_NAMES
    if prim_name == "ejkernel_tilelang_kernel_call":
        return _tilelang_prim_func_name(params.get("prim_func")).startswith(_SAVE_ATTN_TILELANG_PREFIXES)
    return prim_name in _SAVE_ATTN_FWD_PRIMITIVES


def _save_ssm_fwd_policy(prim, *avals, **params) -> bool:
    """Save chunked SSM-2 / GDN / KDA forward outputs and compact chunk boundary states.

    Matches the explicit ``checkpoint_name`` tags emitted inside TileLang SSM-2
    (``ssm_fwd_{out,dA_cumsum,prev_states,chunk_gates}``), TileLang GDR
    (``gdr_fwd_{out,prev_h,v_new}``), and TileLang KDA
    (``kda_fwd_{out,prev_h,v_new}``) so JAX DCE removes the sequential state
    recurrence and chunk-output forward stages from the backward remat body
    while recomputing cheap elementwise/projection steps.
    """
    del avals
    if getattr(prim, "name", "") == "name":
        return params.get("name") in _SAVE_SSM_FWD_NAMES or params.get("name") in _SAVE_MOE_ROUTE_META_NAMES
    return False


def _save_moe_up_fwd_policy(prim, *avals, **params) -> bool:
    """Save only routed MoE up-projection grouped-matmul outputs (never down-projection).

    Matches the explicit ``checkpoint_name(..., "moe_up_fwd")`` tag emitted by
    both Triton and TileLang fused-activation ``grouped_matmul`` forward rules
    (``fuse_act is not None``) as well as compact non-differentiable EP routing
    index maps (``moe_route_meta``) so JAX saves only the narrow intermediate
    up-proj output and skips replaying ``all_gather(clipped_group_sizes)`` and
    ``moe_route_sort`` while leaving the wider down-projection output and token
    permute buffers recomputed on demand.
    """
    del avals
    if getattr(prim, "name", "") == "name":
        return params.get("name") in _SAVE_MOE_UP_FWD_NAMES or params.get("name") in _SAVE_MOE_ROUTE_META_NAMES
    return False


def _save_moe_dispatch_fwd_policy(prim, *avals, **params) -> bool:
    """Save expert-parallel dispatch ``all_to_all`` outputs (``moe_dispatch``) to avoid backward replay."""
    del avals
    if getattr(prim, "name", "") == "name":
        return params.get("name") in _SAVE_MOE_DISPATCH_FWD_NAMES
    return False


def _save_attn_ssm_fwd_policy(prim, *avals, **params) -> bool:
    """Save attention forward outputs/LSE plus chunked SSM-2 forward outputs/states."""
    return _save_attn_fwd_policy(prim, *avals, **params) or _save_ssm_fwd_policy(prim, *avals, **params)


def _save_attn_moe_dispatch_fwd_policy(prim, *avals, **params) -> bool:
    """Save attention forward + routed MoE up_proj + sorted EP dispatch activations."""
    return (
        _save_attn_fwd_policy(prim, *avals, **params)
        or _save_moe_up_fwd_policy(prim, *avals, **params)
        or _save_moe_dispatch_fwd_policy(prim, *avals, **params)
    )


def _save_ssm_moe_dispatch_fwd_policy(prim, *avals, **params) -> bool:
    """Save SSM/GDN/KDA forward + routed MoE up_proj + sorted EP dispatch activations."""
    return (
        _save_ssm_fwd_policy(prim, *avals, **params)
        or _save_moe_up_fwd_policy(prim, *avals, **params)
        or _save_moe_dispatch_fwd_policy(prim, *avals, **params)
    )


def _save_attn_ssm_moe_dispatch_fwd_policy(prim, *avals, **params) -> bool:
    """Save attention + SSM/GDN/KDA + MoE up_proj + sorted EP dispatch activations."""
    return (
        _save_attn_fwd_policy(prim, *avals, **params)
        or _save_ssm_fwd_policy(prim, *avals, **params)
        or _save_moe_up_fwd_policy(prim, *avals, **params)
        or _save_moe_dispatch_fwd_policy(prim, *avals, **params)
    )


def _save_attn_ssm_moe_fwd_policy(prim, *avals, **params) -> bool:
    """Save attention fwd, chunked SSM-2 fwd, and routed MoE up-projection GMM fwd."""
    return (
        _save_attn_fwd_policy(prim, *avals, **params)
        or _save_ssm_fwd_policy(prim, *avals, **params)
        or _save_moe_up_fwd_policy(prim, *avals, **params)
    )


def _save_attn_proj_fwd_policy(prim, *avals, **params) -> bool:
    """Save attention forward outputs/LSE plus QKV input projection residuals."""
    if _save_attn_fwd_policy(prim, *avals, **params):
        return True
    if getattr(prim, "name", "") == "name":
        return params.get("name") in _SAVE_ATTN_PROJ_FWD_NAMES
    return False


def _save_moe_up_proj_fwd_policy(prim, *avals, **params) -> bool:
    """Save routed MoE up-projection GMM outputs plus shared-expert up-projection residuals."""
    if _save_moe_up_fwd_policy(prim, *avals, **params):
        return True
    if getattr(prim, "name", "") == "name":
        return params.get("name") in _SAVE_MOE_SHARED_UP_FWD_NAMES
    return False


def _save_attn_ssm_moe_proj_fwd_policy(prim, *avals, **params) -> bool:
    """Save attention fwd + QKV projections, chunked SSM-2 fwd, and routed + shared MoE up projections."""
    return (
        _save_attn_proj_fwd_policy(prim, *avals, **params)
        or _save_ssm_fwd_policy(prim, *avals, **params)
        or _save_moe_up_proj_fwd_policy(prim, *avals, **params)
    )


def _save_ssm_inproj_fwd_policy(prim, *avals, **params) -> bool:
    """Save chunked SSM-2 forward outputs/states plus Mamba-2 ``in_proj`` split residuals."""
    if _save_ssm_fwd_policy(prim, *avals, **params):
        return True
    if getattr(prim, "name", "") == "name":
        return params.get("name") in _SAVE_SSM_INPROJ_FWD_NAMES
    return False


def _save_mhc_fwd_policy(prim, *avals, **params) -> bool:
    """Save manifold hyper-connection (mHC) forward coefficients and stream ops."""
    del avals
    prim_name = getattr(prim, "name", "")
    if prim_name == "name":
        return params.get("name") in _SAVE_MHC_FWD_NAMES
    if prim_name == "ejkernel_tilelang_kernel_call":
        return _tilelang_prim_func_name(params.get("prim_func")).startswith(_SAVE_MHC_TILELANG_PREFIXES)
    return False


def _save_ssm_conv_fwd_policy(prim, *avals, **params) -> bool:
    """Save SSM / GDN / KDA forward outputs/states, ``in_proj``, causal conv1d, and gated RMSNorm."""
    if _save_ssm_inproj_fwd_policy(prim, *avals, **params):
        return True
    prim_name = getattr(prim, "name", "")
    if prim_name == "name":
        return params.get("name") in _SAVE_SSM_CONV_NORM_FWD_NAMES
    if prim_name == "ejkernel_tilelang_kernel_call":
        return _tilelang_prim_func_name(params.get("prim_func")).startswith(_SAVE_SSM_CONV_NORM_TILELANG_PREFIXES)
    return False


def _save_ssm_full_fwd_policy(prim, *avals, **params) -> bool:
    """Save full SSM / GDN / KDA forward path including Stage-1 WY prep, conv1d, gated norm, and mHC."""
    if _save_ssm_conv_fwd_policy(prim, *avals, **params) or _save_mhc_fwd_policy(prim, *avals, **params):
        return True
    prim_name = getattr(prim, "name", "")
    if prim_name == "name":
        return params.get("name") in _SAVE_SSM_WY_FWD_NAMES
    if prim_name == "ejkernel_tilelang_kernel_call":
        return _tilelang_prim_func_name(params.get("prim_func")).startswith(_SAVE_SSM_WY_TILELANG_PREFIXES)
    return False


def _save_moe_up_down_fwd_policy(prim, *avals, **params) -> bool:
    """Save routed MoE up-projection and down-projection GMM outputs.

    JAX DCE retains only routed ``mlp_down`` (consumed by weighted unpermute's
    router-weight gradient) and automatically drops shared-expert ``mlp_down``
    (whose additive combine backward never reads the forward output).
    """
    if _save_moe_up_fwd_policy(prim, *avals, **params):
        return True
    if getattr(prim, "name", "") == "name":
        return params.get("name") in _SAVE_MOE_DOWN_FWD_NAMES
    return False


def _save_attn_ssm_inproj_moe_fwd_policy(prim, *avals, **params) -> bool:
    """Save attention fwd + QKV, SSM-2 fwd + ``in_proj``, and routed MoE up-projection GMM."""
    return (
        _save_attn_proj_fwd_policy(prim, *avals, **params)
        or _save_ssm_inproj_fwd_policy(prim, *avals, **params)
        or _save_moe_up_fwd_policy(prim, *avals, **params)
    )


def _save_attn_ssm_moe_down_fwd_policy(prim, *avals, **params) -> bool:
    """Save attention fwd + QKV, SSM-2 fwd, and routed MoE up + down GMM outputs."""
    return (
        _save_attn_proj_fwd_policy(prim, *avals, **params)
        or _save_ssm_fwd_policy(prim, *avals, **params)
        or _save_moe_up_down_fwd_policy(prim, *avals, **params)
    )


def _save_attn_ssm_conv_moe_fwd_policy(prim, *avals, **params) -> bool:
    """Save attention fwd + QKV, SSM/GDN/KDA fwd + in_proj + conv1d + gated norm, and routed + shared MoE up."""
    return (
        _save_attn_proj_fwd_policy(prim, *avals, **params)
        or _save_ssm_conv_fwd_policy(prim, *avals, **params)
        or _save_moe_up_proj_fwd_policy(prim, *avals, **params)
    )


def _save_attn_ssm_full_moe_fwd_policy(prim, *avals, **params) -> bool:
    """Save attention fwd + QKV, full SSM/GDN/KDA (incl. Stage-1 WY prep/conv/norm/mHC), EP dispatch, and MoE up."""
    return (
        _save_attn_proj_fwd_policy(prim, *avals, **params)
        or _save_ssm_full_fwd_policy(prim, *avals, **params)
        or _save_moe_up_proj_fwd_policy(prim, *avals, **params)
        or _save_moe_dispatch_fwd_policy(prim, *avals, **params)
    )


def _save_attn_moe_up_fwd_policy(prim, *avals, **params) -> bool:
    """Save attention forward outputs/LSE plus routed MoE up-projection GMM outputs."""
    return _save_attn_fwd_policy(prim, *avals, **params) or _save_moe_up_fwd_policy(prim, *avals, **params)


def _save_ssm_moe_up_fwd_policy(prim, *avals, **params) -> bool:
    """Save SSM-2 / GDN / KDA forward outputs/states plus routed MoE up-projection GMM outputs."""
    return _save_ssm_fwd_policy(prim, *avals, **params) or _save_moe_up_fwd_policy(prim, *avals, **params)


def _save_attn_proj_moe_up_proj_fwd_policy(prim, *avals, **params) -> bool:
    """Save attention fwd + QKV projections plus routed and shared MoE up projections."""
    return _save_attn_proj_fwd_policy(prim, *avals, **params) or _save_moe_up_proj_fwd_policy(prim, *avals, **params)


def _save_ssm_moe_up_proj_fwd_policy(prim, *avals, **params) -> bool:
    """Save SSM-2 / GDN / KDA fwd plus routed and shared MoE up projections."""
    return _save_ssm_fwd_policy(prim, *avals, **params) or _save_moe_up_proj_fwd_policy(prim, *avals, **params)


def _save_attn_proj_moe_up_fwd_policy(prim, *avals, **params) -> bool:
    """Save attention fwd + QKV projections plus routed MoE up-projection GMM outputs."""
    return _save_attn_proj_fwd_policy(prim, *avals, **params) or _save_moe_up_fwd_policy(prim, *avals, **params)


def _save_ssm_inproj_moe_up_fwd_policy(prim, *avals, **params) -> bool:
    """Save SSM-2 / GDN / KDA fwd + ``in_proj`` plus routed MoE up-projection GMM outputs."""
    return _save_ssm_inproj_fwd_policy(prim, *avals, **params) or _save_moe_up_fwd_policy(prim, *avals, **params)


def _save_attn_proj_moe_up_down_fwd_policy(prim, *avals, **params) -> bool:
    """Save attention fwd + QKV projections plus routed MoE up and down GMM outputs."""
    return _save_attn_proj_fwd_policy(prim, *avals, **params) or _save_moe_up_down_fwd_policy(prim, *avals, **params)


def _save_ssm_moe_up_down_fwd_policy(prim, *avals, **params) -> bool:
    """Save SSM-2 / GDN / KDA fwd plus routed MoE up and down GMM outputs."""
    return _save_ssm_fwd_policy(prim, *avals, **params) or _save_moe_up_down_fwd_policy(prim, *avals, **params)


def _save_ssm_conv_moe_up_proj_fwd_policy(prim, *avals, **params) -> bool:
    """Save SSM / GDN / KDA fwd + in_proj + conv1d + gated norm plus routed and shared MoE up projections."""
    return _save_ssm_conv_fwd_policy(prim, *avals, **params) or _save_moe_up_proj_fwd_policy(prim, *avals, **params)


def _save_attn_proj_mhc_fwd_policy(prim, *avals, **params) -> bool:
    """Save attention fwd + QKV projections plus mHC forward outputs."""
    return _save_attn_proj_fwd_policy(prim, *avals, **params) or _save_mhc_fwd_policy(prim, *avals, **params)


def _save_attn_proj_mhc_moe_up_proj_fwd_policy(prim, *avals, **params) -> bool:
    """Save attention fwd + QKV + mHC plus EP dispatch and routed/shared MoE up projections."""
    return (
        _save_attn_proj_mhc_fwd_policy(prim, *avals, **params)
        or _save_moe_up_proj_fwd_policy(prim, *avals, **params)
        or _save_moe_dispatch_fwd_policy(prim, *avals, **params)
    )


def _save_ssm_wy_fwd_policy(prim, *avals, **params) -> bool:
    """Save SSM / GDN / KDA forward outputs/states plus Stage-1 WY prep only (no in_proj/conv/norm)."""
    if _save_ssm_fwd_policy(prim, *avals, **params):
        return True
    prim_name = getattr(prim, "name", "")
    if prim_name == "name":
        return params.get("name") in _SAVE_SSM_WY_FWD_NAMES
    if prim_name == "ejkernel_tilelang_kernel_call":
        return _tilelang_prim_func_name(params.get("prim_func")).startswith(_SAVE_SSM_WY_TILELANG_PREFIXES)
    return False


def _save_attn_ssm_moe_wy_fwd_policy(prim, *avals, **params) -> bool:
    """Save attention fwd, SSM / GDN / KDA fwd + Stage-1 WY prep, and routed MoE up-projection GMM."""
    return (
        _save_attn_fwd_policy(prim, *avals, **params)
        or _save_ssm_wy_fwd_policy(prim, *avals, **params)
        or _save_moe_up_fwd_policy(prim, *avals, **params)
    )


def _save_ssm_wy_moe_up_fwd_policy(prim, *avals, **params) -> bool:
    """Save SSM / GDN / KDA fwd + Stage-1 WY prep plus routed MoE up-projection GMM outputs."""
    return _save_ssm_wy_fwd_policy(prim, *avals, **params) or _save_moe_up_fwd_policy(prim, *avals, **params)


def _save_ssm_full_moe_up_proj_fwd_policy(prim, *avals, **params) -> bool:
    """Save full SSM / GDN / KDA (incl. WY/conv/norm/mHC) plus EP dispatch and routed/shared MoE up projections."""
    return (
        _save_ssm_full_fwd_policy(prim, *avals, **params)
        or _save_moe_up_proj_fwd_policy(prim, *avals, **params)
        or _save_moe_dispatch_fwd_policy(prim, *avals, **params)
    )


_SELECTIVE_FWD_POLICIES: frozenset[tp.Callable] = frozenset(
    {
        _save_attn_fwd_policy,
        _save_ssm_fwd_policy,
        _save_ssm_wy_fwd_policy,
        _save_moe_up_fwd_policy,
        _save_attn_ssm_fwd_policy,
        _save_attn_moe_dispatch_fwd_policy,
        _save_ssm_moe_dispatch_fwd_policy,
        _save_attn_ssm_moe_dispatch_fwd_policy,
        _save_attn_ssm_moe_fwd_policy,
        _save_attn_ssm_moe_wy_fwd_policy,
        _save_attn_proj_fwd_policy,
        _save_moe_up_proj_fwd_policy,
        _save_attn_ssm_moe_proj_fwd_policy,
        _save_ssm_inproj_fwd_policy,
        _save_mhc_fwd_policy,
        _save_ssm_conv_fwd_policy,
        _save_ssm_full_fwd_policy,
        _save_moe_up_down_fwd_policy,
        _save_attn_ssm_inproj_moe_fwd_policy,
        _save_attn_ssm_moe_down_fwd_policy,
        _save_attn_ssm_conv_moe_fwd_policy,
        _save_attn_ssm_full_moe_fwd_policy,
        _save_attn_moe_up_fwd_policy,
        _save_ssm_moe_up_fwd_policy,
        _save_ssm_wy_moe_up_fwd_policy,
        _save_attn_proj_moe_up_proj_fwd_policy,
        _save_ssm_moe_up_proj_fwd_policy,
        _save_attn_proj_moe_up_fwd_policy,
        _save_ssm_inproj_moe_up_fwd_policy,
        _save_attn_proj_moe_up_down_fwd_policy,
        _save_ssm_moe_up_down_fwd_policy,
        _save_ssm_conv_moe_up_proj_fwd_policy,
        _save_attn_proj_mhc_fwd_policy,
        _save_attn_proj_mhc_moe_up_proj_fwd_policy,
        _save_ssm_full_moe_up_proj_fwd_policy,
    }
)


def _select_checkpoint_names_by_regex(
    *,
    include_patterns: Sequence[re.Pattern[str]] | None = None,
    exclude_patterns: Sequence[re.Pattern[str]] | None = None,
) -> list[str]:
    """Filter the registry of checkpoint target names by include/exclude regex."""
    names = [str(name) for name in GRADIENT_CHECKPOINT_TARGETS]
    if include_patterns:
        names = [name for name in names if any(pattern.search(name) for pattern in include_patterns)]
    if exclude_patterns:
        names = [name for name in names if not any(pattern.search(name) for pattern in exclude_patterns)]
    if not names:
        raise ValueError("Regex-based checkpoint target selection resolved to an empty set.")
    return names


def quick_gelu(x):
    """Quick GELU activation: ``x * sigmoid(1.702 * x)``."""
    return x * jax.nn.sigmoid(1.702 * x)


def relu2(x):
    """Squared ReLU activation: ``relu(x) ** 2``."""
    return jnp.square(jax.nn.relu(x))


# Registry of activation functions by name.
#
# Maps activation function names to their implementations.
# Supports common activations used in neural networks.
ACT2FN = {
    "gelu": partial(jax.nn.gelu, approximate=False),
    "relu": jax.nn.relu,
    "relu2": relu2,
    "silu": jax.nn.silu,
    "swish": jax.nn.silu,
    "gelu_new": partial(jax.nn.gelu, approximate=True),
    "gelu_pytorch_tanh": partial(jax.nn.gelu, approximate=True),
    "tanh": jax.nn.tanh,
    "sigmoid": jax.nn.sigmoid,
    "leaky_relu": partial(jax.nn.leaky_relu, negative_slope=0.01),
    "glu": jax.nn.glu,
    "elu": jax.nn.elu,
    "softmax": jax.nn.softmax,
    "quick_gelu": quick_gelu,
}

ROPE_TYPES = tp.Literal["none", "linear", "dynamic", "yarn", "su", "llama3", "longrope"] | None


with_sharding_constraint = with_sharding_constraint


def canonicalize_dtype(
    *args,
    dtype: jax.numpy.dtype | None = None,
    inexact: bool = True,
) -> jax.numpy.dtype:
    """Canonicalize an optional dtype to a definitive JAX dtype."""
    if dtype is None:
        args_filtered = [jax.numpy.asarray(x) for x in args if x is not None]
        dtype = jax.numpy.result_type(*args_filtered)
        if inexact and not jax.numpy.issubdtype(dtype, jax.numpy.inexact):
            dtype = jax.numpy.promote_types(jax.numpy.float32, dtype)
    if inexact and not jax.numpy.issubdtype(dtype, jax.numpy.inexact):
        raise ValueError(f"Dtype must be inexact: {dtype}")
    return dtype


def get_gradient_checkpoint_policy(
    name: str | EasyDeLGradientCheckPointers,
    save_names: list[str] | None = None,
    exclude_names: list[str] | None = None,
) -> tp.Callable:
    """Get a gradient checkpointing policy by name or create a custom one."""
    if isinstance(name, EasyDeLGradientCheckPointers):
        name = name.value

    if name == "save_only_these_names":
        if save_names is None:
            raise ValueError("save_names must be provided when using 'save_only_these_names' policy")
        return jax.checkpoint_policies.save_only_these_names(*save_names)

    elif name == "mlp_notsaveable":
        save_names = _select_checkpoint_names_by_regex(exclude_patterns=[_MLP_CHECKPOINT_NAME_PATTERN])
        return jax.checkpoint_policies.save_only_these_names(*save_names)

    elif name == "attn_notsaveable":
        save_names = _select_checkpoint_names_by_regex(exclude_patterns=[_ATTN_CHECKPOINT_NAME_PATTERN])
        return jax.checkpoint_policies.save_only_these_names(*save_names)

    elif name == "mlp_attn_notsaveable":
        save_names = _select_checkpoint_names_by_regex(
            exclude_patterns=[_MLP_CHECKPOINT_NAME_PATTERN, _ATTN_CHECKPOINT_NAME_PATTERN]
        )
        return jax.checkpoint_policies.save_only_these_names(*save_names)

    elif name == "lmhead_notsaveable":
        save_names = _select_checkpoint_names_by_regex(exclude_patterns=[_LMHEAD_CHECKPOINT_NAME_PATTERN])
        return jax.checkpoint_policies.save_only_these_names(*save_names)

    elif name == "attn_lmhead_notsaveable":
        save_names = _select_checkpoint_names_by_regex(
            exclude_patterns=[_ATTN_CHECKPOINT_NAME_PATTERN, _LMHEAD_CHECKPOINT_NAME_PATTERN]
        )
        return jax.checkpoint_policies.save_only_these_names(*save_names)

    elif name == "mlp_lmhead_notsaveable":
        save_names = _select_checkpoint_names_by_regex(
            exclude_patterns=[_MLP_CHECKPOINT_NAME_PATTERN, _LMHEAD_CHECKPOINT_NAME_PATTERN]
        )
        return jax.checkpoint_policies.save_only_these_names(*save_names)

    elif name in ["save_anything_except_these_names", "save_any_names_but_these"]:
        if exclude_names is None:
            raise ValueError("exclude_names must be provided when using exclude-based policies")
        return jax.checkpoint_policies.save_any_names_but_these(*exclude_names)

    elif name == "save_attn_fwd":
        return _save_attn_fwd_policy

    elif name == "save_attn_ssm_fwd":
        return _save_attn_ssm_fwd_policy

    elif name == "save_attn_moe_fwd":
        return _save_attn_moe_up_fwd_policy

    elif name in (
        "save_attn_ssm_quarter_moe_fwd",
        "save_attn_ssm_third_moe_fwd",
        "save_attn_ssm_five_twelfths_moe_fwd",
        "save_attn_ssm_half_moe_fwd",
        "save_attn_ssm_60pct_moe_fwd",
        "save_attn_ssm_65pct_moe_fwd",
        "save_attn_ssm_two_thirds_moe_fwd",
        "save_attn_ssm_70pct_moe_fwd",
        "save_attn_ssm_three_quarters_moe_fwd",
        "save_attn_ssm_most_moe_fwd",
        "save_attn_ssm_90pct_moe_fwd",
        "save_attn_ssm_near_all_moe_fwd",
        "save_attn_ssm_moe_fwd",
    ):
        return _save_attn_ssm_moe_fwd_policy

    elif name in (
        "save_attn_ssm_moe_half_dispatch_fwd",
        "save_attn_ssm_moe_dispatch_fwd",
    ):
        return _save_attn_ssm_moe_dispatch_fwd_policy

    elif name in (
        "save_attn_ssm_half_moe_half_wy_fwd",
        "save_attn_ssm_half_moe_wy_fwd",
        "save_attn_ssm_60pct_moe_quarter_wy_fwd",
        "save_attn_ssm_60pct_moe_half_wy_fwd",
        "save_attn_ssm_60pct_moe_wy_fwd",
        "save_attn_ssm_moe_half_wy_fwd",
        "save_attn_ssm_moe_two_thirds_wy_fwd",
        "save_attn_ssm_moe_70pct_wy_fwd",
        "save_attn_ssm_moe_three_quarters_wy_fwd",
        "save_attn_ssm_moe_80pct_wy_fwd",
        "save_attn_ssm_moe_90pct_wy_fwd",
        "save_attn_ssm_moe_wy_fwd",
    ):
        return _save_attn_ssm_moe_wy_fwd_policy

    elif name == "save_attn_ssm_moe_proj_fwd":
        return _save_attn_ssm_moe_proj_fwd_policy

    elif name == "save_attn_ssm_inproj_moe_fwd":
        return _save_attn_ssm_inproj_moe_fwd_policy

    elif name == "save_attn_ssm_moe_down_fwd":
        return _save_attn_ssm_moe_down_fwd_policy

    elif name == "save_attn_ssm_conv_moe_fwd":
        return _save_attn_ssm_conv_moe_fwd_policy

    elif name == "save_attn_ssm_full_moe_fwd":
        return _save_attn_ssm_full_moe_fwd_policy

    gradients = dict(
        everything_saveable=jax.checkpoint_policies.everything_saveable,
        nothing_saveable=jax.checkpoint_policies.nothing_saveable,
        dots_saveable=jax.checkpoint_policies.dots_saveable,
        checkpoint_dots=jax.checkpoint_policies.checkpoint_dots,
        dots_with_no_batch_dims_saveable=jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
        checkpoint_dots_with_no_batch_dims=jax.checkpoint_policies.checkpoint_dots_with_no_batch_dims,
        save_from_both_policies=jax.checkpoint_policies.save_from_both_policies,
    )

    if name not in gradients:
        raise KeyError(f"Unknown checkpoint policy: {name}")

    return gradients[name]


def create_transformer_checkpoint_policy(
    save_attention: bool = True,
    save_mlp: bool = True,
    save_residuals: bool = True,
    save_layer_outputs: bool = False,
    save_embeddings: bool = False,
    custom_names: list[str] | None = None,
) -> tp.Callable:
    """Create a checkpoint policy optimized for transformer models."""
    names_to_save = []

    if save_attention:
        names_to_save.extend(["attn_query", "attn_key", "attn_value", "attn_output"])

    if save_mlp:
        names_to_save.extend(["mlp_gate", "mlp_up", "mlp_down", "mlp_output"])

    if save_residuals:
        names_to_save.extend(["residual"])

    if save_layer_outputs:
        names_to_save.extend(["layer_output"])

    if save_embeddings:
        names_to_save.extend(["embeddings", "model_output", "lm_head_output"])

    if custom_names:
        names_to_save.extend(custom_names)

    if not names_to_save:
        return jax.checkpoint_policies.nothing_saveable

    return jax.checkpoint_policies.save_only_these_names(*names_to_save)


def add_start_docstrings(*docstr):
    """Decorator factory that prepends docstring fragments to a function's ``__doc__``."""

    def docstring_decorator(fn):
        """Concatenate the captured docstring snippets onto ``fn.__doc__``."""
        fn.__doc__ = "".join(docstr) + (fn.__doc__ if fn.__doc__ is not None else "")
        return fn

    return docstring_decorator


def blockwise_ffn(remat_ffn: tp.Callable, inputs: jax.Array, chunk_size: int) -> jax.Array:
    """Apply a feed-forward network block-wise to reduce memory usage."""
    try:
        seq_len = inputs.shape[1]
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
        if seq_len <= chunk_size:
            return remat_ffn(inputs)
        main_len = (seq_len // chunk_size) * chunk_size
        inputs_chunked = rearrange(inputs[:, :main_len], "b (c n) d -> c b n d", n=chunk_size)
        _, outputs = jax.lax.scan(
            f=lambda carry, x: (carry, remat_ffn(x)),
            init=jnp.array(0, dtype=jnp.int32),
            xs=inputs_chunked,
            unroll=True,
        )
        outputs = rearrange(outputs, "c b n d -> b (c n) d")
        if main_len < seq_len:
            outputs = jnp.concatenate([outputs, remat_ffn(inputs[:, main_len:])], axis=1)
        return outputs
    except Exception as e:
        raise EasyDeLBlockWiseFFNError(
            "You Are using BlockWise FFN from near-infinite-context length paper and you might be passing "
            "input arguments in wrong way in case that you don't want to use this just pass "
            "`use_scan_mlp=False` in "
            "model config or in config_kwargs in AutoEasyDeLModelFor... or change `scan_mlp_chunk_size` "
            f"in configs for more information read Docs.\nOriginal Error\n{e}"
        ) from e


def is_flatten(pytree: dict):
    """Return whether *pytree* uses flat tuple-path keys instead of nested dicts."""
    mpl = next(iter(pytree.keys()))
    return isinstance(mpl, tuple)


def apply_lora_to_layers(
    model: spx.Module,
    /,
    *,
    lora_rank: int,
    lora_pattern: str | None = None,
    verbose: bool = True,
    rngs: spx.Rngs | None = None,
) -> spx.Module:
    """Wrap matching ``ParallelLinear`` modules with EasyDeL's LoRA adapter."""
    from easydel.utils.traversals import get_module_from_path, iter_module_search, set_module_from_path

    if not (lora_rank > 0):
        raise ValueError("lora_rank should be a positive value and higher than `0`.")
    if lora_pattern is None:
        lora_pattern = ".*"
    if rngs is None:
        rngs = spx.Rngs(0)
    pattern = re.compile(lora_pattern)

    with tqdm(
        total=len([p[0] for p in iter_module_search(model, ParallelLinear)]),
        desc="Applying LoRA",
        disable=not verbose,
    ) as pbar:
        for path, _ in iter_module_search(model, ParallelLinear):
            if pattern.search(".".join([str(p) for p in path])):
                base_module: ParallelLinear = get_module_from_path(model=model, path=path)
                set_module_from_path(
                    model=model,
                    path=path,
                    new_value=eLoRA(
                        base_module.in_features,
                        lora_rank,
                        base_module.out_features,
                        base_module=base_module,
                        rngs=rngs,
                        dtype=base_module.dtype,
                    ),
                )
            pbar.update(1)

    return model


def split_lora_parameters(model: spx.Module) -> tp.Any:
    """Extract the ``lora_a`` / ``lora_b`` adapter weights from every LoRA layer."""
    from easydel.utils.traversals import get_module_from_path, iter_module_search

    od = {}
    with tqdm(
        total=len([p[0] for p in iter_module_search(model, nn.LoRA)]),
        desc="Split LoRA Params",
    ) as pbar:
        for path, _ in iter_module_search(model, nn.LoRA):
            base_module: nn.LoRA = get_module_from_path(model=model, path=path)
            od.update({path: {"lora_a": base_module.lora_a, "lora_b": base_module.lora_b}})
            pbar.update(1)
    return unflatten_dict(od)


def merge_lora_parameters(model: spx.Module, lora_tree: dict) -> spx.Module:
    """Restore LoRA adapter weights from *lora_tree* back onto *model*."""
    from easydel.utils.traversals import get_module_from_path, iter_module_search

    if not is_flatten(lora_tree):
        lora_tree = flatten_dict(lora_tree)
    with tqdm(
        total=len([p[0] for p in iter_module_search(model, nn.LoRA)]),
        desc="Merge LoRA Params",
    ) as pbar:
        for path, _ in iter_module_search(model, nn.LoRA):
            base_module: nn.LoRA = get_module_from_path(model=model, path=path)
            base_module.lora_b = lora_tree[(*path, "lora_b")]
            base_module.lora_a = lora_tree[(*path, "lora_a")]
            pbar.update(1)
    return model


def unwrap_lora_to_layers(
    model: spx.Module,
    /,
    *,
    verbose: bool = True,
) -> spx.Module:
    """Merge LoRA adapters into their base linear layers and drop the wrappers."""
    from easydel.utils.traversals import get_module_from_path, iter_module_search, set_module_from_path

    lora_paths = [p[0] for p in iter_module_search(model, nn.LoRA)]
    with tqdm(
        total=len(lora_paths),
        desc="Unwrapping LoRA Layers",
        disable=not verbose,
    ) as pbar:
        for path, _ in iter_module_search(model, nn.LoRA):
            base_module: nn.LoRA = get_module_from_path(model=model, path=path)
            with jax.default_matmul_precision("float32"):
                delta = base_module.lora_a.value @ base_module.lora_b.value
                if base_module.has_alpha:
                    # Mirror the forward pass: ``nn.LoRA``/``eLoRA`` scale the
                    # delta by ``alpha / rank``, so the merged weight must carry
                    # the same factor to remain equivalent to the wrapped module.
                    delta = delta * base_module._scale(delta.dtype)
                base_module.base_module.weight.value = base_module.base_module.weight.value + delta
            del base_module.lora_a, base_module.lora_b
            set_module_from_path(
                model=model,
                path=path,
                new_value=base_module.base_module,
            )
            pbar.update(1)

    return model


def extract_static_parameters(module):
    """Resolve ``static_argnums`` for a module's ``forward`` / ``__call__``."""

    # Predefined list of parameters to check for static status
    target_params = [
        "causal_mask",
        "frequencies",
        "output_attentions",
        "output_hidden_states",
        "output_router_logits",
        "mode",
    ]
    obj = None
    for candidate_name in ("forward", "__call__"):
        candidate = getattr(module, candidate_name, None)
        if isinstance(candidate, (types.FunctionType, types.MethodType)):
            obj = candidate
            break
    if obj is not None:
        static_args = ()
        try:
            # Avoid inspect.unwrap() here; decorated callables can have cyclic
            # __wrapped__ chains in some runtimes (seen with remat wrappers).
            signature = inspect.signature(obj, follow_wrapped=False)
        except (TypeError, ValueError):
            return static_args
        for idx, (param_name, _param) in enumerate(signature.parameters.items()):
            if param_name in target_params:
                static_args += (idx,)
        return static_args
    return None


M = tp.TypeVar("M", bound=spx.Module)

_ACTIVE_REMAT_MODULE_REBINDER: ContextVar[tp.Callable[..., tp.Any] | None] = ContextVar(
    "easydel_active_remat_module_rebinder",
    default=None,
)


@contextmanager
def active_remat_module_rebinder(rebinder: tp.Callable[..., tp.Any] | None):
    """Bind an optional per-layer wrapper invoked around ``auto_remat`` forward calls."""
    tok = _ACTIVE_REMAT_MODULE_REBINDER.set(rebinder)
    try:
        yield rebinder
    finally:
        _ACTIVE_REMAT_MODULE_REBINDER.reset(tok)


def _wrap_auto_remat_forward(raw_forward: tp.Callable, rematted_forward: tp.Callable) -> tp.Callable:
    """Wrap ``rematted_forward`` with the optional per-layer remat rebinder hook."""

    @wraps(raw_forward)
    def _auto_remat_forward(self, *args, **kwargs):
        rebinder = _ACTIVE_REMAT_MODULE_REBINDER.get()
        if rebinder is not None:
            return rebinder(rematted_forward, self, *args, **kwargs)
        return rematted_forward(self, *args, **kwargs)

    setattr(_auto_remat_forward, "_easydel_auto_remat_wrapped", True)  # noqa
    setattr(_auto_remat_forward, "_easydel_auto_remat_raw_forward", raw_forward)  # noqa
    return _auto_remat_forward


@tp.overload
def auto_remat(  # pyright: ignore[reportOverlappingOverload]
    module: type[M],
    /,
    *,
    policy: EasyDeLGradientCheckPointers | str | tp.Callable = EasyDeLGradientCheckPointers.NONE,
    prevent_cse: bool = True,
    save_names: list[str] | None = None,
    exclude_names: list[str] | None = None,
) -> type[M]:
    """Single-module overload: see :func:`auto_remat` for full documentation."""
    ...


@tp.overload
def auto_remat(
    module1: type[M],
    module2: type[M],
    /,
    *,
    policy: EasyDeLGradientCheckPointers | str | tp.Callable = EasyDeLGradientCheckPointers.NONE,
    prevent_cse: bool = True,
    save_names: list[str] | None = None,
    exclude_names: list[str] | None = None,
) -> tuple[type[M], type[M]]:
    """Two-module overload: see :func:`auto_remat` for full documentation."""
    ...


@tp.overload
def auto_remat(
    *modules: type[M],
    policy: EasyDeLGradientCheckPointers | str | tp.Callable = EasyDeLGradientCheckPointers.NONE,
    prevent_cse: bool = True,
    save_names: list[str] | None = None,
    exclude_names: list[str] | None = None,
) -> tuple[type[M], ...]:
    """Variadic overload: see :func:`auto_remat` for full documentation."""
    ...


def auto_remat(
    *modules: type[M],
    policy: EasyDeLGradientCheckPointers | str | tp.Callable = EasyDeLGradientCheckPointers.NONE,
    prevent_cse: bool = True,
    save_names: list[str] | None = None,
    exclude_names: list[str] | None = None,
) -> type[M] | tuple[type[M], ...]:
    """Apply gradient checkpointing (rematerialization) to module(s)."""
    if policy == EasyDeLGradientCheckPointers.NONE or policy in ["", "none"]:
        if len(modules) == 1:
            return modules[0]
        return modules
    if isinstance(policy, (str, EasyDeLGradientCheckPointers)):
        policy = get_gradient_checkpoint_policy(policy, save_names, exclude_names)
    elif not callable(policy):
        raise ValueError(f"Invalid policy type: {type(policy)}")

    outs = ()
    for module in modules:
        assert issubclass(module, spx.Module)
        # ParallelLinear (e.g. ColumnParallelLinear passed by BaseCausalLMModule for
        # lm_head) contains no attention/SSM/MoE primitives, and mutating its shared
        # class method globally injects nested remat2 + optimization_barrier wrappers
        # into every block projection (Mamba in_proj, MoE shared_experts.up_proj,
        # Attention q/k/v_proj) and chunked FLCE loops. Match ``nothing_saveable`` by
        # leaving ParallelLinear unwrapped under selective forward policies.
        if policy in _SELECTIVE_FWD_POLICIES and issubclass(module, ParallelLinear):
            outs += (module,)
            continue
        if getattr(module.forward, "_easydel_auto_remat_wrapped", False):
            outs += (module,)
            continue

        static_argnums = extract_static_parameters(module=module)
        if static_argnums is None:
            static_argnums = ()

        raw_forward = module.forward
        rematted_forward = spx.remat(
            fn=raw_forward,
            prevent_cse=prevent_cse,
            policy=policy,
            mutable=["rng"],
        )
        module.forward = _wrap_auto_remat_forward(raw_forward, rematted_forward)

        outs += (module,)

    if len(outs) == 1:
        return outs[0]
    return outs


_REMAT_SUBCLASS_CACHE: dict[tuple[type[spx.Module], str, bool], type[spx.Module]] = {}


def _remat_subclass_for_policy(
    base_cls: type[M],
    policy_key: str,
    policy_fn: tp.Callable,
    *,
    prevent_cse: bool = True,
) -> type[M]:
    """Return a cached subclass of ``base_cls`` rematted with ``policy_fn``.

    Leaves ``base_cls.forward`` unmutated (and unwraps any prior ``auto_remat``
    wrapper recorded on ``base_cls.forward``) so multiple models or heterogeneous
    layer types in the same process never clobber or double-wrap each other, while
    returning a single deterministic class per ``(base_cls, policy_key)`` so
    ``ModuleList.scan`` keeps homogeneous layers in the same scan segment.
    """
    cache_key = (base_cls, policy_key, bool(prevent_cse))
    cached = _REMAT_SUBCLASS_CACHE.get(cache_key)
    if cached is not None:
        return tp.cast(type[M], cached)

    raw_forward = getattr(base_cls.forward, "_easydel_auto_remat_raw_forward", base_cls.forward)
    cls_name = f"_{base_cls.__name__}Remat_{policy_key}"
    sub_cls = type(
        cls_name,
        (base_cls,),
        {
            "__module__": base_cls.__module__,
            "__qualname__": cls_name,
            "__doc__": f"Selective-remat specialization of :class:`{base_cls.__name__}` (``{policy_key}``).",
            "forward": raw_forward,
        },
    )
    mod = sys.modules.get(base_cls.__module__)
    if mod is not None and not hasattr(mod, cls_name):
        setattr(mod, cls_name, sub_cls)
    rematted = auto_remat(sub_cls, policy=policy_fn, prevent_cse=prevent_cse)
    _REMAT_SUBCLASS_CACHE[cache_key] = rematted
    return tp.cast(type[M], rematted)


def resolve_hybrid_remat_layer_cls(
    base_cls: type[M],
    *,
    policy: EasyDeLGradientCheckPointers | str | tp.Callable,
    is_full_attention: bool,
    is_moe: bool,
    layer_idx: int | None = None,
    linear_idx: int | None = None,
    moe_idx: int | None = None,
    save_names: list[str] | None = None,
    exclude_names: list[str] | None = None,
    prevent_cse: bool = True,
) -> type[M]:
    """Resolve the rematerialized decoder-layer class for a hybrid attention/MoE layer.

    For non-selective policies (``nothing_saveable``, ``""``, ``save_only_these_names``,
    etc.), delegates directly to :func:`auto_remat` on ``base_cls`` with unchanged
    behavior. For selective forward policies (``save_attn_fwd``, ``save_attn_ssm_fwd``,
    ``save_attn_ssm_moe_fwd``, ``save_attn_ssm_moe_proj_fwd``,
    ``save_attn_ssm_inproj_moe_fwd``, ``save_attn_ssm_moe_down_fwd``,
    ``save_attn_ssm_conv_moe_fwd``, ``save_attn_ssm_full_moe_fwd``), returns a cached
    remat subclass tailored to ``(is_full_attention, is_moe)`` so:

    * ``save_attn_fwd`` remats linear-attention layers with ``nothing_saveable``;
    * dense MLP layers never accidentally save ``mlp_down`` under ``save_attn_ssm_moe_down_fwd``;
    * repeating hybrid scan patterns (e.g. ``[G, G, G, F]``) preserve homogeneous
      ``ModuleList.scan`` segmentation without mutating ``base_cls``.
    """
    gc_name = policy.value if hasattr(policy, "value") else policy
    if not isinstance(gc_name, str) or gc_name not in SELECTIVE_FWD_REMAT_POLICIES:
        return auto_remat(
            base_cls,
            policy=policy,
            prevent_cse=prevent_cse,
            save_names=save_names,
            exclude_names=exclude_names,
        )

    moe_ord = moe_idx if moe_idx is not None else layer_idx

    if gc_name == "save_attn_fwd":
        key, fn = (
            ("attn_fwd", _save_attn_fwd_policy)
            if is_full_attention
            else ("nothing", jax.checkpoint_policies.nothing_saveable)
        )
    elif gc_name == "save_attn_ssm_fwd":
        key, fn = ("attn_fwd", _save_attn_fwd_policy) if is_full_attention else ("ssm_fwd", _save_ssm_fwd_policy)
    elif gc_name == "save_attn_moe_fwd":
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy) if is_moe else ("attn_fwd", _save_attn_fwd_policy)
            )
        else:
            key, fn = (
                ("moe_up_fwd", _save_moe_up_fwd_policy)
                if is_moe
                else ("nothing", jax.checkpoint_policies.nothing_saveable)
            )
    elif gc_name == "save_attn_ssm_quarter_moe_fwd":
        save_moe_here = is_moe and (moe_ord is None or (int(moe_ord) % 4 == 0))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy)
                if save_moe_here
                else ("attn_fwd", _save_attn_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if save_moe_here else ("ssm_fwd", _save_ssm_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_third_moe_fwd":
        save_moe_here = is_moe and (moe_ord is None or (int(moe_ord) % 3 == 0))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy)
                if save_moe_here
                else ("attn_fwd", _save_attn_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if save_moe_here else ("ssm_fwd", _save_ssm_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_five_twelfths_moe_fwd":
        save_moe_here = is_moe and (moe_ord is None or ((int(moe_ord) % 5) in (0, 2)))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy)
                if save_moe_here
                else ("attn_fwd", _save_attn_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if save_moe_here else ("ssm_fwd", _save_ssm_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_half_moe_fwd":
        save_moe_here = is_moe and (moe_ord is None or (int(moe_ord) % 2 == 0))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy)
                if save_moe_here
                else ("attn_fwd", _save_attn_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if save_moe_here else ("ssm_fwd", _save_ssm_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_half_moe_half_wy_fwd":
        save_moe_here = is_moe and (moe_ord is None or (int(moe_ord) % 2 == 0))
        wy_ord = linear_idx if linear_idx is not None else layer_idx
        save_wy_here = (not is_full_attention) and (wy_ord is None or (int(wy_ord) % 2 == 0))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy)
                if save_moe_here
                else ("attn_fwd", _save_attn_fwd_policy)
            )
        elif save_wy_here:
            key, fn = (
                ("ssm_wy_moe_up_fwd", _save_ssm_wy_moe_up_fwd_policy)
                if save_moe_here
                else ("ssm_wy_fwd", _save_ssm_wy_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if save_moe_here else ("ssm_fwd", _save_ssm_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_half_moe_wy_fwd":
        save_moe_here = is_moe and (moe_ord is None or (int(moe_ord) % 2 == 0))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy)
                if save_moe_here
                else ("attn_fwd", _save_attn_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_wy_moe_up_fwd", _save_ssm_wy_moe_up_fwd_policy)
                if save_moe_here
                else ("ssm_wy_fwd", _save_ssm_wy_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_60pct_moe_fwd":
        save_moe_here = is_moe and (moe_ord is None or ((int(moe_ord) % 5) in (0, 2, 4)))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy)
                if save_moe_here
                else ("attn_fwd", _save_attn_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if save_moe_here else ("ssm_fwd", _save_ssm_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_60pct_moe_quarter_wy_fwd":
        save_moe_here = is_moe and (moe_ord is None or ((int(moe_ord) % 5) in (0, 2, 4)))
        wy_ord = linear_idx if linear_idx is not None else layer_idx
        save_wy_here = (not is_full_attention) and (wy_ord is None or (int(wy_ord) % 4 == 0))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy)
                if save_moe_here
                else ("attn_fwd", _save_attn_fwd_policy)
            )
        elif save_wy_here:
            key, fn = (
                ("ssm_wy_moe_up_fwd", _save_ssm_wy_moe_up_fwd_policy)
                if save_moe_here
                else ("ssm_wy_fwd", _save_ssm_wy_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if save_moe_here else ("ssm_fwd", _save_ssm_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_60pct_moe_half_wy_fwd":
        save_moe_here = is_moe and (moe_ord is None or ((int(moe_ord) % 5) in (0, 2, 4)))
        wy_ord = linear_idx if linear_idx is not None else layer_idx
        save_wy_here = (not is_full_attention) and (wy_ord is None or (int(wy_ord) % 2 == 0))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy)
                if save_moe_here
                else ("attn_fwd", _save_attn_fwd_policy)
            )
        elif save_wy_here:
            key, fn = (
                ("ssm_wy_moe_up_fwd", _save_ssm_wy_moe_up_fwd_policy)
                if save_moe_here
                else ("ssm_wy_fwd", _save_ssm_wy_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if save_moe_here else ("ssm_fwd", _save_ssm_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_60pct_moe_wy_fwd":
        save_moe_here = is_moe and (moe_ord is None or ((int(moe_ord) % 5) in (0, 2, 4)))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy)
                if save_moe_here
                else ("attn_fwd", _save_attn_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_wy_moe_up_fwd", _save_ssm_wy_moe_up_fwd_policy)
                if save_moe_here
                else ("ssm_wy_fwd", _save_ssm_wy_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_65pct_moe_fwd":
        save_moe_here = is_moe and (moe_ord is None or ((int(moe_ord) % 20) not in (0, 3, 6, 9, 12, 15, 18)))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy)
                if save_moe_here
                else ("attn_fwd", _save_attn_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if save_moe_here else ("ssm_fwd", _save_ssm_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_two_thirds_moe_fwd":
        save_moe_here = is_moe and (moe_ord is None or (int(moe_ord) % 3 != 0))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy)
                if save_moe_here
                else ("attn_fwd", _save_attn_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if save_moe_here else ("ssm_fwd", _save_ssm_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_70pct_moe_fwd":
        save_moe_here = is_moe and (moe_ord is None or (int(moe_ord) % 10 not in (0, 3, 7)))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy)
                if save_moe_here
                else ("attn_fwd", _save_attn_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if save_moe_here else ("ssm_fwd", _save_ssm_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_three_quarters_moe_fwd":
        save_moe_here = is_moe and (moe_ord is None or (int(moe_ord) % 4 != 0))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy)
                if save_moe_here
                else ("attn_fwd", _save_attn_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if save_moe_here else ("ssm_fwd", _save_ssm_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_most_moe_fwd":
        save_moe_here = is_moe and (moe_ord is None or (int(moe_ord) % 5 != 4))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy)
                if save_moe_here
                else ("attn_fwd", _save_attn_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if save_moe_here else ("ssm_fwd", _save_ssm_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_90pct_moe_fwd":
        save_moe_here = is_moe and (moe_ord is None or (int(moe_ord) % 12 != 0))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy)
                if save_moe_here
                else ("attn_fwd", _save_attn_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if save_moe_here else ("ssm_fwd", _save_ssm_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_near_all_moe_fwd":
        save_moe_here = is_moe and (moe_ord is None or (int(moe_ord) >= 1))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy)
                if save_moe_here
                else ("attn_fwd", _save_attn_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if save_moe_here else ("ssm_fwd", _save_ssm_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_moe_fwd":
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy) if is_moe else ("attn_fwd", _save_attn_fwd_policy)
            )
        else:
            key, fn = ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if is_moe else ("ssm_fwd", _save_ssm_fwd_policy)
    elif gc_name == "save_attn_ssm_moe_half_dispatch_fwd":
        save_dispatch_here = is_moe and (moe_ord is None or (int(moe_ord) % 2 == 0))
        if is_full_attention:
            if save_dispatch_here:
                key, fn = ("attn_moe_dispatch_fwd", _save_attn_moe_dispatch_fwd_policy)
            else:
                key, fn = (
                    ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy) if is_moe else ("attn_fwd", _save_attn_fwd_policy)
                )
        else:
            if save_dispatch_here:
                key, fn = ("ssm_moe_dispatch_fwd", _save_ssm_moe_dispatch_fwd_policy)
            else:
                key, fn = (
                    ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if is_moe else ("ssm_fwd", _save_ssm_fwd_policy)
                )
    elif gc_name == "save_attn_ssm_moe_dispatch_fwd":
        if is_full_attention:
            key, fn = (
                ("attn_moe_dispatch_fwd", _save_attn_moe_dispatch_fwd_policy)
                if is_moe
                else ("attn_fwd", _save_attn_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_moe_dispatch_fwd", _save_ssm_moe_dispatch_fwd_policy)
                if is_moe
                else ("ssm_fwd", _save_ssm_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_moe_half_wy_fwd":
        wy_ord = linear_idx if linear_idx is not None else layer_idx
        save_wy_here = (not is_full_attention) and (wy_ord is None or (int(wy_ord) % 2 == 0))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy) if is_moe else ("attn_fwd", _save_attn_fwd_policy)
            )
        elif save_wy_here:
            key, fn = (
                ("ssm_wy_moe_up_fwd", _save_ssm_wy_moe_up_fwd_policy)
                if is_moe
                else ("ssm_wy_fwd", _save_ssm_wy_fwd_policy)
            )
        else:
            key, fn = ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if is_moe else ("ssm_fwd", _save_ssm_fwd_policy)
    elif gc_name == "save_attn_ssm_moe_two_thirds_wy_fwd":
        wy_ord = linear_idx if linear_idx is not None else layer_idx
        save_wy_here = (not is_full_attention) and (wy_ord is None or (int(wy_ord) % 3 != 0))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy) if is_moe else ("attn_fwd", _save_attn_fwd_policy)
            )
        elif save_wy_here:
            key, fn = (
                ("ssm_wy_moe_up_fwd", _save_ssm_wy_moe_up_fwd_policy)
                if is_moe
                else ("ssm_wy_fwd", _save_ssm_wy_fwd_policy)
            )
        else:
            key, fn = ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if is_moe else ("ssm_fwd", _save_ssm_fwd_policy)
    elif gc_name == "save_attn_ssm_moe_70pct_wy_fwd":
        wy_ord = linear_idx if linear_idx is not None else layer_idx
        save_wy_here = (not is_full_attention) and (wy_ord is None or (int(wy_ord) % 10 not in (0, 3, 7)))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy) if is_moe else ("attn_fwd", _save_attn_fwd_policy)
            )
        elif save_wy_here:
            key, fn = (
                ("ssm_wy_moe_up_fwd", _save_ssm_wy_moe_up_fwd_policy)
                if is_moe
                else ("ssm_wy_fwd", _save_ssm_wy_fwd_policy)
            )
        else:
            key, fn = ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if is_moe else ("ssm_fwd", _save_ssm_fwd_policy)
    elif gc_name == "save_attn_ssm_moe_three_quarters_wy_fwd":
        wy_ord = linear_idx if linear_idx is not None else layer_idx
        save_wy_here = (not is_full_attention) and (wy_ord is None or (int(wy_ord) % 4 != 0))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy) if is_moe else ("attn_fwd", _save_attn_fwd_policy)
            )
        elif save_wy_here:
            key, fn = (
                ("ssm_wy_moe_up_fwd", _save_ssm_wy_moe_up_fwd_policy)
                if is_moe
                else ("ssm_wy_fwd", _save_ssm_wy_fwd_policy)
            )
        else:
            key, fn = ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if is_moe else ("ssm_fwd", _save_ssm_fwd_policy)
    elif gc_name == "save_attn_ssm_moe_80pct_wy_fwd":
        wy_ord = linear_idx if linear_idx is not None else layer_idx
        save_wy_here = (not is_full_attention) and (wy_ord is None or (int(wy_ord) % 5 != 0))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy) if is_moe else ("attn_fwd", _save_attn_fwd_policy)
            )
        elif save_wy_here:
            key, fn = (
                ("ssm_wy_moe_up_fwd", _save_ssm_wy_moe_up_fwd_policy)
                if is_moe
                else ("ssm_wy_fwd", _save_ssm_wy_fwd_policy)
            )
        else:
            key, fn = ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if is_moe else ("ssm_fwd", _save_ssm_fwd_policy)
    elif gc_name == "save_attn_ssm_moe_90pct_wy_fwd":
        wy_ord = linear_idx if linear_idx is not None else layer_idx
        save_wy_here = (not is_full_attention) and (wy_ord is None or (int(wy_ord) % 10 != 0))
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy) if is_moe else ("attn_fwd", _save_attn_fwd_policy)
            )
        elif save_wy_here:
            key, fn = (
                ("ssm_wy_moe_up_fwd", _save_ssm_wy_moe_up_fwd_policy)
                if is_moe
                else ("ssm_wy_fwd", _save_ssm_wy_fwd_policy)
            )
        else:
            key, fn = ("ssm_moe_up_fwd", _save_ssm_moe_up_fwd_policy) if is_moe else ("ssm_fwd", _save_ssm_fwd_policy)
    elif gc_name == "save_attn_ssm_moe_wy_fwd":
        if is_full_attention:
            key, fn = (
                ("attn_moe_up_fwd", _save_attn_moe_up_fwd_policy) if is_moe else ("attn_fwd", _save_attn_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_wy_moe_up_fwd", _save_ssm_wy_moe_up_fwd_policy)
                if is_moe
                else ("ssm_wy_fwd", _save_ssm_wy_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_moe_proj_fwd":
        if is_full_attention:
            key, fn = (
                ("attn_proj_moe_up_proj_fwd", _save_attn_proj_moe_up_proj_fwd_policy)
                if is_moe
                else ("attn_proj_fwd", _save_attn_proj_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_moe_up_proj_fwd", _save_ssm_moe_up_proj_fwd_policy)
                if is_moe
                else ("ssm_fwd", _save_ssm_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_inproj_moe_fwd":
        if is_full_attention:
            key, fn = (
                ("attn_proj_moe_up_fwd", _save_attn_proj_moe_up_fwd_policy)
                if is_moe
                else ("attn_proj_fwd", _save_attn_proj_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_inproj_moe_up_fwd", _save_ssm_inproj_moe_up_fwd_policy)
                if is_moe
                else ("ssm_inproj_fwd", _save_ssm_inproj_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_moe_down_fwd":
        if is_full_attention:
            key, fn = (
                ("attn_proj_moe_up_down_fwd", _save_attn_proj_moe_up_down_fwd_policy)
                if is_moe
                else ("attn_proj_fwd", _save_attn_proj_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_moe_up_down_fwd", _save_ssm_moe_up_down_fwd_policy)
                if is_moe
                else ("ssm_fwd", _save_ssm_fwd_policy)
            )
    elif gc_name == "save_attn_ssm_conv_moe_fwd":
        if is_full_attention:
            key, fn = (
                ("attn_proj_moe_up_proj_fwd", _save_attn_proj_moe_up_proj_fwd_policy)
                if is_moe
                else ("attn_proj_fwd", _save_attn_proj_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_conv_moe_up_proj_fwd", _save_ssm_conv_moe_up_proj_fwd_policy)
                if is_moe
                else ("ssm_conv_fwd", _save_ssm_conv_fwd_policy)
            )
    else:  # "save_attn_ssm_full_moe_fwd"
        if is_full_attention:
            key, fn = (
                ("attn_proj_mhc_moe_up_proj_fwd", _save_attn_proj_mhc_moe_up_proj_fwd_policy)
                if is_moe
                else ("attn_proj_mhc_fwd", _save_attn_proj_mhc_fwd_policy)
            )
        else:
            key, fn = (
                ("ssm_full_moe_up_proj_fwd", _save_ssm_full_moe_up_proj_fwd_policy)
                if is_moe
                else ("ssm_full_fwd", _save_ssm_full_fwd_policy)
            )

    return _remat_subclass_for_policy(base_cls, key, fn, prevent_cse=prevent_cse)


# Main FLOP counting function
def count_flop_jaxpr(jaxpr) -> int:
    """Estimate the FLOP count of a JAX ``Jaxpr`` by traversing its equations."""

    def get_shape_size(shape) -> int:
        """Calculate total size of an array shape."""
        return int(np.prod(shape)) if shape else 1

    def compute_binary_op_flops(eqn) -> int:
        """Generic FLOP counter for binary operations with broadcasting."""
        shape0 = eqn.invars[0].aval.shape
        shape1 = eqn.invars[1].aval.shape
        output_shape = np.broadcast_shapes(shape0, shape1)
        return get_shape_size(output_shape)

    def compute_unary_op_flops(eqn) -> int:
        """FLOP counter for unary operations."""
        shape = eqn.invars[0].aval.shape
        return get_shape_size(shape)

    def compute_dot_general_flops(eqn) -> int:
        """Compute FLOPs for dot_general operation."""
        shapes = [var.aval.shape for var in eqn.invars]
        if len(shapes) != 2:
            return 0

        dimension_numbers = eqn.params.get("dimension_numbers", None)
        if not dimension_numbers:
            return 0

        (lhs_contract, rhs_contract), (lhs_batch, rhs_batch) = dimension_numbers

        contracting_size = np.prod([shapes[0][d] for d in lhs_contract])

        batch_size = np.prod([shapes[0][d] for d in lhs_batch])
        lhs_remaining = [d for i, d in enumerate(shapes[0]) if i not in lhs_contract and i not in lhs_batch]
        rhs_remaining = [d for i, d in enumerate(shapes[1]) if i not in rhs_contract and i not in rhs_batch]
        out_size = batch_size * np.prod(lhs_remaining) * np.prod(rhs_remaining)

        # Each output element requires 2*contracting_size - 1 operations
        return int(out_size * (2 * contracting_size - 1))

    def compute_conv_flops(eqn) -> int:
        """Compute FLOPs for convolution operation."""
        rhs_shape = eqn.invars[1].aval.shape

        dimension_numbers = eqn.params.get("dimension_numbers", None)
        if not dimension_numbers:
            return 0

        # ``ConvDimensionNumbers`` stores integer dimension positions:
        # lhs_spec = (batch, feature, *spatial), rhs_spec = (out_feature, in_feature, *spatial),
        # out_spec = (batch, feature, *spatial).
        _lhs_spec, rhs_spec, out_spec = dimension_numbers
        out_shape = eqn.outvars[0].aval.shape

        batch_size = out_shape[out_spec[0]]
        out_channels = out_shape[out_spec[1]]
        # The kernel's input-feature dim is already divided by ``feature_group_count``.
        in_channels_per_group = rhs_shape[rhs_spec[1]]

        out_spatial_size = 1
        for d in out_spec[2:]:
            out_spatial_size *= out_shape[d]
        kernel_size = 1
        for d in rhs_spec[2:]:
            kernel_size *= rhs_shape[d]

        ops_per_point = 2 * kernel_size * in_channels_per_group - 1
        total_points = batch_size * out_spatial_size * out_channels

        return int(ops_per_point * total_points)

    def compute_reduce_flops(eqn) -> int:
        """Compute FLOPs for reduction operations."""
        shape = eqn.invars[0].aval.shape
        reduced_axes = eqn.params.get("axes", ())

        if not reduced_axes:
            return 0

        reduced_size = np.prod([shape[ax] for ax in reduced_axes])
        remaining_shape = [s for i, s in enumerate(shape) if i not in reduced_axes]
        remaining_size = np.prod(remaining_shape) if remaining_shape else 1

        return int(remaining_size * (reduced_size - 1))

    def compute_attention_flops(eqn) -> int:
        """Compute FLOPs for attention operation."""
        q_shape = eqn.invars[0].aval.shape
        k_shape = eqn.invars[1].aval.shape

        batch, q_len, num_heads, head_dim = q_shape
        _, kv_len, _, _ = k_shape

        qk_flops = batch * num_heads * q_len * kv_len * (2 * head_dim - 1)
        softmax_flops = batch * num_heads * q_len * (kv_len + (kv_len - 1) + 1)
        av_flops = batch * num_heads * q_len * head_dim * (2 * kv_len - 1)

        return qk_flops + softmax_flops + av_flops

    def count_scan_flops(eqn) -> int:
        """Count FLOPs in a scan operation (body FLOPs times the static trip count)."""
        scan_jaxpr = eqn.params.get("jaxpr", None)
        if scan_jaxpr is not None:
            body_flops = count_flop_jaxpr(scan_jaxpr)
            length = int(eqn.params.get("length", 1))
            return body_flops * length
        return 0

    def count_cond_flops(eqn) -> int:
        """Count FLOPs in a conditional operation (mean over the branches)."""
        branches = eqn.params.get("branches", None)
        if branches is None:
            branches = tuple(
                branch for branch in (eqn.params.get("true_jaxpr"), eqn.params.get("false_jaxpr")) if branch is not None
            )
        if not branches:
            return 0
        return sum(count_flop_jaxpr(branch) for branch in branches) // len(branches)

    def get_scatter_flops(eqn) -> int:
        """Count FLOPs in a scatter operation."""
        updates_shape = eqn.invars[2].aval.shape
        return get_shape_size(updates_shape)

    def compute_select_n_flops(eqn) -> int:
        """Compute FLOPs for select_n operation."""
        pred_shape = eqn.invars[0].aval.shape
        return get_shape_size(pred_shape)

    def compute_cumsum_flops(eqn) -> int:
        """Compute FLOPs for cumulative sum."""
        shape = eqn.invars[0].aval.shape
        axis = eqn.params.get("axis", 0)
        # Each element adds to the previous sum
        return get_shape_size(shape) - shape[axis]

    def compute_max_flops(eqn) -> int:
        """Compute FLOPs for max operation."""
        if len(eqn.invars) == 2:
            return compute_binary_op_flops(eqn)
        return compute_unary_op_flops(eqn)

    def compute_pow_flops(eqn) -> int:
        """Compute FLOPs for power operation."""
        if len(eqn.invars) == 2:
            shape0 = eqn.invars[0].aval.shape
            shape1 = eqn.invars[1].aval.shape
            output_shape = np.broadcast_shapes(shape0, shape1)
            return 8 * get_shape_size(output_shape)  # Power is expensive
        return 8 * get_shape_size(eqn.invars[0].aval.shape)

    def compute_integer_pow_flops(eqn) -> int:
        """Compute FLOPs for integer power."""
        shape = eqn.invars[0].aval.shape
        power = eqn.params.get("y", 2)
        return (power - 1) * get_shape_size(shape)

    def compute_and_flops(eqn) -> int:
        """Compute FLOPs for logical and operation."""
        return compute_binary_op_flops(eqn)

    def count_custom_vjp_flops(eqn) -> int:
        """Custom-VJP calls contribute nothing themselves; the generic sub-jaxpr recursion counts the body once."""
        return 0

    def compute_sqrt_flops(eqn) -> int:
        """Compute FLOPs for square root operation."""
        # Square root is typically more expensive than basic operations
        return 4 * compute_unary_op_flops(eqn)

    def compute_argmax_flops(eqn) -> int:
        """Compute FLOPs for argmax operation."""
        shape = eqn.invars[0].aval.shape
        axis = eqn.params.get("axes", (0,))[0]
        # For each output element, we need to compare n-1 elements where n is the size of the reduction axis
        remaining_size = get_shape_size(shape) // shape[axis]
        return remaining_size * (shape[axis] - 1)

    def compute_min_flops(eqn) -> int:
        """Compute FLOPs for min operation."""
        if len(eqn.invars) == 2:
            return compute_binary_op_flops(eqn)
        return compute_unary_op_flops(eqn)

    def compute_rem_flops(eqn) -> int:
        """Compute FLOPs for remainder operation."""
        # Remainder typically involves division and multiplication
        return 2 * compute_binary_op_flops(eqn)

    def compute_square_flops(eqn) -> int:
        """Compute FLOPs for square operation (x * x)."""
        # Square is a single multiplication of a number by itself
        shape = eqn.invars[0].aval.shape
        return get_shape_size(shape)

    def compute_triangular_solve_flops(eqn) -> int:
        """Compute FLOPs for triangular solve operation."""
        # For a triangular solve with a matrix of size n x n,
        # each row/column requires n^2/2 multiply-adds
        matrix_shape = eqn.invars[0].aval.shape
        n = matrix_shape[-1]  # Size of the last dimension
        batch_dims = matrix_shape[:-2]
        batch_size = np.prod(batch_dims) if batch_dims else 1
        return batch_size * n * (n + 1) * (2 * n + 1) // 6

    def compute_erf_inv_flops(eqn) -> int:
        """Compute FLOPs for inverse error function."""
        # erf_inv is computationally expensive, typically implemented
        # as a series expansion or numerical approximation
        return 15 * compute_unary_op_flops(eqn)

    def compute_or_flops(eqn) -> int:
        """Compute FLOPs for logical or operation."""
        return compute_binary_op_flops(eqn)

    def compute_shift_right_logical_flops(eqn) -> int:
        """Compute FLOPs for logical right shift."""
        return compute_binary_op_flops(eqn)

    # Dictionary mapping primitives to their FLOP counting functions
    primitive_flops: dict[str, tp.Callable] = {
        "mul": compute_binary_op_flops,
        "add": compute_binary_op_flops,
        "sub": compute_binary_op_flops,
        "div": compute_binary_op_flops,
        "gt": compute_binary_op_flops,
        "lt": compute_binary_op_flops,
        "ge": compute_binary_op_flops,
        "le": compute_binary_op_flops,
        "ne": compute_binary_op_flops,
        "eq": compute_binary_op_flops,
        "neg": compute_unary_op_flops,
        "sin": lambda eqn: 5 * compute_unary_op_flops(eqn),
        "cos": lambda eqn: 5 * compute_unary_op_flops(eqn),
        "exp": lambda eqn: 4 * compute_unary_op_flops(eqn),
        "log": lambda eqn: 6 * compute_unary_op_flops(eqn),
        "log1p": lambda eqn: 6 * compute_unary_op_flops(eqn),
        "tanh": lambda eqn: 7 * compute_unary_op_flops(eqn),
        "rsqrt": lambda eqn: 6 * compute_unary_op_flops(eqn),
        "dot_general": compute_dot_general_flops,
        "conv_general_dilated": compute_conv_flops,
        "reduce_sum": compute_reduce_flops,
        "reduce_max": compute_reduce_flops,
        "reduce_min": compute_reduce_flops,
        "scatter-add": get_scatter_flops,
        "scan": count_scan_flops,
        "cond": count_cond_flops,
        # Memory operations (0 FLOPs)
        "broadcast_in_dim": lambda eqn: 0,
        "reshape": lambda eqn: 0,
        "transpose": lambda eqn: 0,
        "slice": lambda eqn: 0,
        "gather": lambda eqn: 0,
        "concatenate": lambda eqn: 0,
        "convert_element_type": lambda eqn: 0,
        "dynamic_slice": lambda eqn: 0,
        "pad": lambda eqn: 0,
        # Parallel/Sharding operations (0 FLOPs)
        "pjit": lambda eqn: 0,
        "shard_map": lambda eqn: 0,
        "sharding_constraint": lambda eqn: 0,
        "dot_product_attention_fwd_wrapper": compute_attention_flops,
        "select_n": compute_select_n_flops,
        "cumsum": compute_cumsum_flops,
        "max": compute_max_flops,
        "iota": lambda eqn: 0,  # Memory operation, no FLOPs
        "pow": compute_pow_flops,
        "integer_pow": compute_integer_pow_flops,
        "and": compute_and_flops,
        "random_fold_in": lambda eqn: 0,  # Random number generation, no FLOPs
        "custom_vjp_call_jaxpr": count_custom_vjp_flops,
        "custom_vjp_call": count_custom_vjp_flops,
        "logistic": lambda eqn: 4 * compute_unary_op_flops(eqn),  # sigmoid function
        # No-op operations (0 FLOPs)
        "stop_gradient": lambda eqn: 0,  # Just passes through the value
        "squeeze": lambda eqn: 0,  # Reshapes data, no computation
        "copy": lambda eqn: 0,  # Memory operation only
        "split": lambda eqn: 0,
        "remat2": lambda eqn: 0,
        "random_seed": lambda eqn: 0,
        "random_unwrap": lambda eqn: 0,
        "random_wrap": lambda eqn: 0,
        "random_split": lambda eqn: 0,
        "random_bits": lambda eqn: 0,
        # Bitwise and type conversion operations
        "shift_right_logical": compute_shift_right_logical_flops,
        "or": compute_or_flops,
        "bitcast_convert_type": lambda eqn: 0,  # Type conversion, no computation
        "abs": compute_unary_op_flops,  # Single comparison/selection per element
        "erf_inv": compute_erf_inv_flops,  # Inverse error function
        "triangular_solve": compute_triangular_solve_flops,
        "square": compute_square_flops,
        "sqrt": compute_sqrt_flops,
        "argmax": compute_argmax_flops,
        "add_any": compute_binary_op_flops,  # Similar to regular add
        "min": compute_min_flops,
        "rem": compute_rem_flops,
    }

    # Primitives whose handler already accounts for their sub-jaxprs; the generic recursion below must
    # not visit those bodies again (it would double count them, and miss the scan trip count).
    self_recursing_primitives = frozenset({"scan", "cond"})

    flops = 0

    def visit_jaxpr(jaxpr):
        """Walk a jaxpr and accumulate FLOP estimates into the outer scope."""
        nonlocal flops
        for eqn in jaxpr.eqns:
            primitive_name = eqn.primitive.name
            if primitive_name in primitive_flops:
                flops += primitive_flops[primitive_name](eqn)
            else:
                warnings.warn(f"Unhandled primitive {primitive_name}", stacklevel=1)

            if primitive_name in self_recursing_primitives:
                continue
            for subjaxpr in jaxprs_in_params(eqn.params):
                visit_jaxpr(subjaxpr)

    visit_jaxpr(jaxpr)
    return flops


class CompilationTracker:
    """Tracks XLA compilation and FLOP counts across function calls."""

    def __init__(self):
        """Initialize the tracker in a not-yet-traced state."""
        self.first_time = True
        self.cached_flops = 0
        self.functions = None

    @property
    def online_flops(self):
        """Sum FLOPs across the currently tracked executables."""
        if self.functions is None:
            return 0
        cached_flops = 0
        for cm in self.functions:
            try:
                cached_flops += cm.cost_analysis()["flops"]
            except Exception:
                ...
        return cached_flops

    @contextmanager
    def trace_compilation(self):
        """Capture executables compiled inside the ``with`` block."""
        if self.first_time:
            before = set(jax.extend.backend.get_backend().live_executables())
            yield
            after = set(jax.extend.backend.get_backend().live_executables())
            new = after - before
            if new:
                cmpf = list(new)
                self.functions = cmpf
                for cm in cmpf:
                    try:
                        self.cached_flops += cm.cost_analysis()["flops"]
                    except Exception:
                        ...
            self.first_time = False
        else:
            yield


class ActivationType(StrEnum):
    """Enumeration of activation functions recognized by FLOP estimators."""

    GELU = "gelu"
    RELU = "relu"
    SILU = "silu"
    SWISH = "swish"
    GELU_NEW = "gelu_new"
    GELU_PYTORCH_TANH = "gelu_pytorch_tanh"
    TANH = "tanh"
    SIGMOID = "sigmoid"
    LEAKY_RELU = "leaky_relu"
    GLU = "glu"
    ELU = "elu"
    SOFTMAX = "softmax"
    QUICK_GELU = "quick_gelu"


def flop_activation(activation_type: ActivationType, dim: int) -> float:
    """Estimate FLOPs for applying an activation across ``dim`` elements."""

    # FLOPs per element for different activation functions
    flops_per_element = {
        ActivationType.GELU: 8,  # Approximation with several operations
        ActivationType.GELU_NEW: 8,  # Approximation with tanh
        ActivationType.GELU_PYTORCH_TANH: 8,  # Similar to GELU_NEW
        ActivationType.RELU: 1,  # Just a max operation
        ActivationType.SILU: 4,  # x * sigmoid(x) - sigmoid + multiplication
        ActivationType.SWISH: 4,  # Same as SILU
        ActivationType.TANH: 5,  # Approximation of tanh
        ActivationType.SIGMOID: 4,  # Approximation of sigmoid
        ActivationType.LEAKY_RELU: 2,  # Comparison + multiplication for negative slope
        ActivationType.GLU: 5,  # Gated operation - sigmoid + multiplication
        ActivationType.ELU: 2,  # Comparison + exp for negative values
        ActivationType.SOFTMAX: 5,  # Similar cost as sigmoid + normalization
        ActivationType.QUICK_GELU: 2,  # Simple approximation x * sigmoid(1.702 * x)
    }
    return flops_per_element.get(activation_type, 1) * dim


class AttnMaskType(StrEnum):
    """Coarse attention-mask categories used by the eSurge scheduler."""

    FULL = "ATTN_MASK_FULL"
    SLIDING = "ATTN_MASK_SLIDING"
    CHUNK = "ATTN_MASK_CHUNK"
    LINEAR = "ATTN_MASK_LINEAR"

    @classmethod
    def from_hf(
        cls,
        hf_type: tp.Literal[
            "sliding_attention",
            "hybrid_sliding",
            "reference_sliding_attention",
            "compressed_sparse_attention",
            "heavily_compressed_attention",
            "full_attention",
            "chunk_attention",
            "chunked_attention",
            "window_attention",
            "linear_attention",
            "kda_linear_attention",
            "hybrid",
            "parallel_hybrid",
            "qwen_sparse_attention",
            "indexed_attention",
            "conv",
            "moe",
        ],
    ):
        """Map a HuggingFace ``layer_types`` string to an :class:`AttnMaskType`."""
        if hf_type in (
            "sliding_attention",
            "hybrid_sliding",
            "reference_sliding_attention",
            "compressed_sparse_attention",
            "heavily_compressed_attention",
        ):
            return AttnMaskType.SLIDING
        elif hf_type in (
            "full_attention",
            "linear_attention",
            "kda_linear_attention",
            "hybrid",
            "parallel_hybrid",
            "qwen_sparse_attention",
            "indexed_attention",  # transformers>=5.18 name for indexer (DSA/QSA) layers
            "conv",
            "moe",
        ):
            # eSurge cache grouping is page-table based; linear attention, conv,
            # pure MoE, and parallel hybrid layers (attention+SSM) are treated as
            # full-attention groups for scheduler compatibility.
            return AttnMaskType.FULL
        elif hf_type in ("chunk_attention", "chunked_attention", "window_attention"):
            return AttnMaskType.CHUNK
        else:
            raise ValueError(f"`hf_type` {hf_type} is not available")


@auto_pytree
class AttnMaskDetail:
    """Details for attention mask configuration."""

    mask_type: AttnMaskType
    size: int
    offset: int | None = None
    chunks: int | None = None
    bricks: int | None = None


from easydel.infra.factory import TaskType  # noqa: E402


@dataclass
class FlopCalcConfig:
    """Configuration for calculating FLOPs in transformer models."""

    # Core transformer body: for decoder-only and encoder-only models
    hidden_dim: int
    intermediate_dim: int
    num_layers: int  # number of decoder (or encoder-only) layers
    num_heads: int
    kv_heads: int
    head_dim: int
    seq_len: int  # decoder (or encoder-only) sequence length

    enc_num_layers: int = 0
    enc_seq_len: int = 0

    glu: bool = False
    num_experts: int = 1
    num_shared_experts: int = 0
    num_experts_per_tok: int = 1
    moe_intermediate_dim: int | None = None
    shared_expert_intermediate_dim: int = 0
    num_moe_layers: int | None = None
    layer_types: Sequence[str] | None = None
    sliding_window: int | None = None

    activation_type: ActivationType = ActivationType.GELU
    task: TaskType = TaskType.AUTO_BIND
    vocab_size: int = 0
    num_labels: int = 0

    # Vision tower (patch transformer)
    vision_hidden_dim: int = 0
    vision_intermediate_dim: int = 0
    vision_num_layers: int = 0
    vision_num_heads: int = 0
    vision_seq_len: int | None = 0
    vision_head_dim: int | None = None
    vision_activation_type: ActivationType = ActivationType.GELU

    include_loss: bool = False


def flop_layernorm(hidden_dim: int) -> float:
    """Estimate FLOPs for a single LayerNorm/RMSNorm over ``hidden_dim``."""
    return 8 * hidden_dim


def flop_attention(
    hidden_dim: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int | None,
    seq_len: int,
) -> float:
    """Estimate per-token FLOPs for a multi-head self-attention block."""
    if head_dim is None:
        head_dim = hidden_dim // num_heads
    qkv_proj = 2 * hidden_dim * (num_heads * head_dim + 2 * num_kv_heads * head_dim)
    dense_proj = 2 * hidden_dim * hidden_dim
    key_query_logits = 2 * seq_len**2 * num_heads * head_dim
    mask = 3 * seq_len * seq_len * num_heads
    mask_value = 2 * seq_len * seq_len * head_dim * num_heads
    seq_flops = key_query_logits + mask + mask_value
    attn = seq_flops / seq_len
    return qkv_proj + dense_proj + attn


def flop_linear_attention(
    hidden_dim: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int | None,
    seq_len: int,
) -> float:
    """Estimate per-token FLOPs for linear-recurrent attention / state-space blocks."""
    if head_dim is None:
        head_dim = hidden_dim // num_heads
    qkv_proj = 2 * hidden_dim * (num_heads * head_dim + 2 * num_kv_heads * head_dim)
    dense_proj = 2 * hidden_dim * hidden_dim
    recurrent_state = 4 * seq_len * num_heads * head_dim
    return qkv_proj + dense_proj + recurrent_state


def flop_cross_attention(
    hidden_dim: int,
    num_heads: int,
    enc_seq_len: int,
    dec_seq_len: int,
) -> float:
    """Estimate FLOPs for an encoder-decoder cross-attention block."""
    head_dim = hidden_dim // num_heads
    proj = 2 * hidden_dim * hidden_dim
    scores = 2 * head_dim * enc_seq_len * dec_seq_len * num_heads
    softmax = 5 * enc_seq_len * dec_seq_len * num_heads
    wsum = 2 * head_dim * enc_seq_len * dec_seq_len * num_heads
    out_proj = 2 * hidden_dim * hidden_dim
    return proj + scores + softmax + wsum + out_proj


def flop_dense_mlp(
    cfg: FlopCalcConfig,
    hidden_dim: int,
    intermediate_dim: int,
) -> float:
    """Estimate FLOPs for a dense FFN block (up + activation + down, optional gate)."""
    factor = 3 if cfg.glu else 2
    matmuls = 2 * factor * hidden_dim * intermediate_dim
    activation_flops = flop_activation(cfg.activation_type, intermediate_dim)
    return matmuls + activation_flops


def flop_moe_mlp(
    cfg: FlopCalcConfig,
    hidden_dim: int,
    intermediate_dim: int,
) -> float:
    """Estimate FLOPs for a Mixture-of-Experts FFN block."""
    expert_dim = cfg.moe_intermediate_dim or intermediate_dim
    active_expert_cost = flop_dense_mlp(cfg, hidden_dim, expert_dim) * max(cfg.num_experts_per_tok, 1)

    shared_dim = cfg.shared_expert_intermediate_dim or intermediate_dim
    shared_expert_cost = flop_dense_mlp(cfg, hidden_dim, shared_dim) * max(cfg.num_shared_experts, 0)

    router = 2 * hidden_dim * cfg.num_experts if cfg.num_experts > 1 else 0
    return active_expert_cost + shared_expert_cost + router


def _num_moe_layers(cfg: FlopCalcConfig, layers: int) -> int:
    """Return the number of MoE FFN layers contained in a trunk of ``layers`` blocks."""
    if cfg.num_experts <= 1:
        return 0
    if cfg.num_moe_layers is not None:
        return max(0, min(cfg.num_moe_layers, layers))
    return layers


def _attention_flops_for_layer(
    cfg: FlopCalcConfig,
    hidden_dim: int,
    seq_len: int,
    layer_type: str | None,
) -> float:
    """Estimate attention FLOPs for one layer, honoring its layer-type marker."""
    layer_type = (layer_type or "").lower()
    if "sliding" in layer_type and cfg.sliding_window:
        seq_len = min(seq_len, cfg.sliding_window)
    if "linear" in layer_type or "mamba" in layer_type or "gated_delta" in layer_type:
        return flop_linear_attention(hidden_dim, cfg.num_heads, cfg.kv_heads, cfg.head_dim, seq_len)
    return flop_attention(hidden_dim, cfg.num_heads, cfg.kv_heads, cfg.head_dim, seq_len)


def flop_mlp(
    cfg: FlopCalcConfig,
    hidden_dim: int,
    intermediate_dim: int,
) -> float:
    """Estimate FLOPs for an MLP / MoE FFN block."""
    if cfg.num_experts > 1:
        return flop_moe_mlp(cfg, hidden_dim, intermediate_dim)
    return flop_dense_mlp(cfg, hidden_dim, intermediate_dim)


def flop_lm_head(hidden_dim: int, vocab_size: int) -> float:
    """Estimate FLOPs for the LM head projection."""
    return 2 * hidden_dim * vocab_size + 5 * vocab_size


def flop_cls_head(hidden_dim: int, num_labels: int) -> float:
    """Estimate FLOPs for a classification head."""
    return 2 * hidden_dim * num_labels + 5 * num_labels


def flop_loss(num_classes: int) -> float:
    """Estimate FLOPs for the cross-entropy loss over ``num_classes``."""
    return 3 * num_classes + 2


def flop_transformer_body(
    layers: int,
    seq_len: int,
    hidden_dim: int,
    intermediate_dim: int,
    cfg: FlopCalcConfig,
) -> float:
    """Estimate FLOPs for the transformer trunk (attention + MLP + norms)."""
    if layers <= 0 or seq_len <= 0 or hidden_dim <= 0 or intermediate_dim <= 0 or cfg.num_heads <= 0:
        return 0.0

    ln = 2 * flop_layernorm(hidden_dim)
    layer_types = list(cfg.layer_types or ())
    if len(layer_types) < layers:
        layer_types.extend([None] * (layers - len(layer_types)))

    att = sum(
        _attention_flops_for_layer(cfg, hidden_dim, seq_len, layer_types[layer_idx]) for layer_idx in range(layers)
    )
    moe_layers = _num_moe_layers(cfg, layers)
    dense_layers = layers - moe_layers
    dense_mlp = flop_dense_mlp(cfg, hidden_dim, intermediate_dim)
    moe_mlp = flop_moe_mlp(cfg, hidden_dim, intermediate_dim) if moe_layers else 0.0
    return layers * ln + att + dense_layers * dense_mlp + moe_layers * moe_mlp


def flop_seq2seq(cfg: FlopCalcConfig) -> float:
    """Estimate FLOPs for an encoder-decoder seq2seq pass."""
    enc = flop_transformer_body(
        cfg.enc_num_layers,
        cfg.enc_seq_len,
        cfg.hidden_dim,
        cfg.intermediate_dim,
        cfg,
    )
    ln = 3 * flop_layernorm(cfg.hidden_dim)
    self_att = flop_attention(
        cfg.hidden_dim,
        cfg.num_heads,
        cfg.kv_heads,
        cfg.head_dim,
        cfg.seq_len,
    )
    cross_att = flop_cross_attention(
        cfg.hidden_dim,
        cfg.num_heads,
        cfg.enc_seq_len,
        cfg.seq_len,
    )
    mlp = flop_mlp(cfg, cfg.hidden_dim, cfg.intermediate_dim)
    dec = cfg.num_layers * (ln + self_att + cross_att + mlp)
    return enc + dec


def flop_vision_tower(cfg: FlopCalcConfig) -> float:
    """Estimate FLOPs for the vision tower trunk."""
    if (
        cfg.vision_num_layers <= 0
        or cfg.vision_hidden_dim <= 0
        or cfg.vision_intermediate_dim <= 0
        or cfg.vision_num_heads <= 0
        or cfg.vision_seq_len is None
        or cfg.vision_seq_len <= 0
    ):
        return 0.0

    vision_head_dim = cfg.vision_head_dim
    if vision_head_dim is None:
        vision_head_dim = cfg.vision_hidden_dim // cfg.vision_num_heads

    vision_cfg = replace(
        cfg,
        num_heads=cfg.vision_num_heads,
        kv_heads=cfg.vision_num_heads,
        head_dim=vision_head_dim,
        activation_type=cfg.vision_activation_type,
        glu=False,
        num_experts=1,
        num_shared_experts=0,
        num_experts_per_tok=1,
        moe_intermediate_dim=None,
        shared_expert_intermediate_dim=0,
        num_moe_layers=0,
        layer_types=None,
        sliding_window=None,
    )

    return flop_transformer_body(
        cfg.vision_num_layers,
        cfg.vision_seq_len,
        cfg.vision_hidden_dim,
        cfg.vision_intermediate_dim,
        vision_cfg,
    )


def flops_per_token(cfg: FlopCalcConfig) -> float:
    """Estimate task-specific FLOPs per token for the configured model."""
    body_cost = 0
    head_cost = 0
    loss_cost = 0

    if cfg.task in {
        TaskType.CAUSAL_LM,
        TaskType.DIFFUSION_LM,
    }:
        body_cost = flop_transformer_body(
            cfg.num_layers,
            cfg.seq_len,
            cfg.hidden_dim,
            cfg.intermediate_dim,
            cfg,
        )
        head_cost = flop_lm_head(cfg.hidden_dim, cfg.vocab_size)
        loss_cost = flop_loss(cfg.vocab_size) if cfg.include_loss else 0

    elif cfg.task in {
        TaskType.SEQUENCE_CLASSIFICATION,
        TaskType.IMAGE_CLASSIFICATION,
        TaskType.AUDIO_CLASSIFICATION,
    }:
        body_cost = flop_transformer_body(
            cfg.num_layers,
            cfg.seq_len,
            cfg.hidden_dim,
            cfg.intermediate_dim,
            cfg,
        )
        head_cost = flop_cls_head(cfg.hidden_dim, cfg.num_labels)
        loss_cost = flop_loss(cfg.num_labels) if cfg.include_loss else 0

    elif cfg.task in {
        TaskType.SEQUENCE_TO_SEQUENCE,
        TaskType.SPEECH_SEQUENCE_TO_SEQUENCE,
    }:
        body_cost = flop_seq2seq(cfg)
        head_cost = flop_lm_head(cfg.hidden_dim, cfg.vocab_size)
        loss_cost = flop_loss(cfg.vocab_size) if cfg.include_loss else 0

    elif cfg.task == TaskType.VISION_LM:
        body_cost = flop_vision_tower(cfg)

    elif cfg.task == TaskType.IMAGE_TEXT_TO_TEXT:
        vision = flop_vision_tower(cfg)
        text = flop_transformer_body(
            cfg.num_layers,
            cfg.seq_len,
            cfg.hidden_dim,
            cfg.intermediate_dim,
            cfg,
        )

        body_cost = vision + text
        head_cost = flop_lm_head(cfg.hidden_dim, cfg.vocab_size)
        loss_cost = flop_loss(cfg.vocab_size) if cfg.include_loss else 0

    elif cfg.task == TaskType.ZERO_SHOT_IMAGE_CLASSIFICATION:
        body_cost = flop_vision_tower(cfg)
        head_cost = flop_cls_head(cfg.hidden_dim, cfg.num_labels)

    elif cfg.task in {TaskType.BASE_MODULE, TaskType.BASE_VISION, TaskType.AUTO_BIND}:
        body_cost = flop_transformer_body(
            cfg.num_layers,
            cfg.seq_len,
            cfg.hidden_dim,
            cfg.intermediate_dim,
            cfg,
        )

    else:
        raise NotImplementedError(f"Unsupported task: {cfg.task}")

    return body_cost + head_cost + loss_cost


class ModuleCaches(spx.Buffer):
    """Cache container for module-level cached values."""

    def __init__(self, value, **kwargs):
        """Initialize a cache buffer holding *value*."""
        super().__init__(value, kind="cache", **kwargs)


class hashable_dict(dict):
    """Dict subclass that participates in static-hash JIT cache keys."""

    __hash__ = hash_fn


class ArrayParam(spx.Parameter):
    """Parameterized array with serializable initialization."""

    shape: Sequence[int]
    dtype: DTypeLike

    @property
    def init_method(self) -> str:
        """Initializer name retained by SpectraX graph/state round-trips."""
        return self.metadata.get("init_method", "normal")

    @init_method.setter
    def init_method(self, value: str) -> None:
        self.metadata["init_method"] = value

    @property
    def init_kwargs(self) -> hashable_dict | None:
        """Initializer arguments shared by eager and sequential initialization."""
        return self.metadata.get("init_kwargs")

    @init_kwargs.setter
    def init_kwargs(self, value: hashable_dict | None) -> None:
        self.metadata["init_kwargs"] = None if value is None else hashable_dict(value)

    def __init__(
        self,
        value: Array,
        *,
        shape: Sequence[int] | None = None,
        dtype: DTypeLike | None = None,
        init_method: str = "normal",
        init_kwargs: hashable_dict | None = None,
        sharding: spx.Sharding | tuple[object | None, ...] | None = None,
        axis_names: tuple[object | None, ...] | None = None,
        **kwargs,
    ):
        """Construct a serializable, lazily-initializable parameter."""
        if init_kwargs is None:
            init_kwargs = hashable_dict()
        elif not isinstance(init_kwargs, hashable_dict):
            init_kwargs = hashable_dict(init_kwargs)
        kwargs.pop("use_ref", None)
        meta = kwargs.pop("metadata", {}) or {}
        meta.update(
            {
                "shape": tuple(shape) if shape is not None else tuple(value.shape),
                "dtype": jnp.dtype(dtype) if dtype is not None else value.dtype,
                "init_method": init_method,
                "init_kwargs": init_kwargs,
            }
        )
        super().__init__(value, metadata=meta, sharding=sharding, axis_names=axis_names, **kwargs)

    @classmethod
    def bound(
        cls,
        shape: Sequence[int],
        dtype: DTypeLike,
        init_method: str,
        init_kwargs: hashable_dict | None = None,
        *,
        key: PRNGKeyArray | None = None,
        value: Array | None = None,
        use_ref: bool | None = None,
        sharding: spx.Sharding | tuple[object | None, ...] | None = None,
        axis_names: tuple[object | None, ...] | None = None,
        **metadata,
    ):
        """Create an ArrayParam with initialized value."""
        if init_kwargs is None:
            init_kwargs = {}
        init_kwargs = hashable_dict(init_kwargs)
        # Some JAX initializers (zeros, ones) are direct functions that take (key, shape, dtype),
        # while others (normal, uniform, etc.) are factory functions that return an initializer.
        # We need to handle both cases.
        direct_initializers = {"zeros", "ones"}
        if init_method in direct_initializers:
            init_fn = getattr(jax.nn.initializers, init_method)
        else:
            init_fn = getattr(jax.nn.initializers, init_method, jax.nn.initializers.normal)(**init_kwargs)
        if value is None:
            value = init_fn(key, shape, dtype)
        return cls(
            value=value,
            shape=shape,
            dtype=dtype,
            init_method=init_method,
            init_kwargs=init_kwargs,
            use_ref=use_ref,
            sharding=sharding,
            axis_names=axis_names,
            **metadata,
        )

    def resure(self, key: PRNGKeyArray, shard_fn: tp.Callable[[Array], Array] | None = None) -> None:
        """Reinitialize the parameter value with a new random key."""
        init_kwargs = self.init_kwargs
        if init_kwargs is None:
            init_kwargs = {}
        # Some JAX initializers (zeros, ones) are direct functions that take (key, shape, dtype),
        # while others (normal, uniform, etc.) are factory functions that return an initializer.
        direct_initializers = {"zeros", "ones"}
        if self.init_method in direct_initializers:
            init_fn = getattr(jax.nn.initializers, self.init_method)
        else:
            init_fn = getattr(jax.nn.initializers, self.init_method, jax.nn.initializers.normal)(**init_kwargs)
        val = init_fn(key, self.shape, self.dtype)

        if shard_fn is not None:
            val = shard_fn(val)

        self.value = val
        self.raw_value = val


if tp.TYPE_CHECKING:
    from transformers import BaseImageProcessor, FeatureExtractionMixin, PreTrainedTokenizerBase, ProcessorMixin

    ProcessingClassType = PreTrainedTokenizerBase | BaseImageProcessor | FeatureExtractionMixin | ProcessorMixin | None
else:
    ProcessingClassType = tp.Any


# Canonical implementations live in `easydel.infra.sharding`. These re-exports
# preserve the historical `easydel.infra.utils` import paths.
from .sharding import sanitize_partition_spec_for_shape, sanitize_partition_specs_for_shape_tree  # noqa: E402,F401


def device_put_or_shard_abstract(leaf: tp.Any, sharding: tp.Any) -> tp.Any:
    """Place concrete leaves, or attach sharding to abstract shape leaves."""
    if isinstance(leaf, jax.ShapeDtypeStruct):
        kwargs = {
            "sharding": sharding,
            "weak_type": getattr(leaf, "weak_type", False),
        }
        if hasattr(leaf, "manual_axis_type"):
            kwargs["manual_axis_type"] = leaf.manual_axis_type
        if hasattr(leaf, "is_ref"):
            kwargs["is_ref"] = leaf.is_ref
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, **kwargs)
    return jax.device_put(leaf, sharding)


def materialize_meta_leaves(tree: tp.Any, *, seed: int = 0) -> tp.Any:
    """Replace ShapeDtypeStruct placeholder leaves with concrete values."""
    import spectrax as spx

    def _materialize_rng_leaf(shape: tuple[int, ...], dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
        nonlocal rng
        if not shape:
            return jnp.array(0, dtype=dtype), rng
        key_words = int(shape[-1])
        if key_words < 2:
            return jnp.zeros(shape, dtype=dtype), rng
        prefix = shape[:-1]
        count = int(np.prod(prefix, dtype=np.int64)) if prefix else 1
        keys = jax.random.split(rng, count + 1)
        rng = keys[0]
        raw_keys = jax.random.key_data(keys[1:]).reshape(count, -1)
        if key_words <= raw_keys.shape[-1]:
            packed = raw_keys[:, :key_words]
        else:
            padding = jnp.zeros((count, key_words - raw_keys.shape[-1]), dtype=raw_keys.dtype)
            packed = jnp.concatenate([raw_keys, padding], axis=-1)
        return packed.reshape(shape).astype(dtype), rng

    if isinstance(tree, spx.State):
        changed = False
        rng = jax.random.PRNGKey(seed)

        new_data: dict[str, dict[str, tp.Any]] = {}
        for collection, path, value in tree.items():
            if isinstance(value, jax.ShapeDtypeStruct):
                if collection == "rng":
                    value, rng = _materialize_rng_leaf(tuple(value.shape), value.dtype)
                else:
                    value = jnp.zeros(value.shape, dtype=value.dtype)
                changed = True
            new_data.setdefault(collection, {})[path] = value

        if not changed:
            return tree
        return spx.State(new_data)

    # Fallback for regular dict trees (legacy path).
    flat_tree = flatten_dict(tree)
    changed = False
    rng = jax.random.PRNGKey(seed)

    for leaf in flat_tree.values():
        value = getattr(leaf, "value", None)
        if not isinstance(value, jax.ShapeDtypeStruct):
            continue
        # Spectrax does not use RngCount / RngKey objects; rng leaves are
        # plain uint32 arrays in the ``rng`` collection.  If we encounter
        # a ShapeDtypeStruct in a generic dict tree, zero-fill it.
        leaf.value = jnp.zeros(value.shape, dtype=value.dtype)
        changed = True

    if not changed:
        return tree
    return unflatten_dict(flat_tree)


def jax_path_to_string(path: tuple[tp.Any, ...], sep: str = "/") -> str:
    """Render a JAX tree-key path as a forward-slash-separated string."""
    parts: list[str] = []
    for key in path:
        if isinstance(key, tuple | list):
            parts.append(jax_path_to_string(key, sep=sep))
        elif isinstance(key, jax.tree_util.SequenceKey):
            parts.append(str(key.idx))
        elif isinstance(key, jax.tree_util.DictKey):
            parts.append(str(key.key))
        elif isinstance(key, jax.tree_util.GetAttrKey):
            parts.append(str(key.name))
        elif isinstance(key, jax.tree_util.FlattenedIndexKey):
            parts.append(str(key.key))
        else:
            parts.append(str(key))
    return sep.join(parts)
