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

"""cuDNN FlashAttention backend for ``scaled_dot_product_attention`` on NVIDIA GPUs.

Routes cuDNN-eligible BF16/FP16 calls directly to
``jax.nn.dot_product_attention(..., implementation="cudnn")`` (reaching
~1,500 TFLOPS on Blackwell B300 at 131K context with O(N) memory) and cleanly
falls back to ``implementation="xla"`` for unsupported dtypes, head dims, or
4-D boolean masks.
"""

from __future__ import annotations

import functools
import json
import math

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from beartype.typing import Callable
from jaxtyping import Array, Bool, Float, Int

from ejkernel.ops import BwdParams, FwdParams

from ..._registry import Backend, Platform, kernel_registry

_CUDNN_BLOCK_CAUSAL_CHUNK: int = 65536


def _lse_to_bsh1(lse: Array, num_q_heads: int, chunk_len: int) -> Array:
    """Normalize cuDNN ``activation`` (LSE) to ``(B, C, Hq, 1)`` float32."""
    lse_f32 = lse.astype(jnp.float32)
    if lse_f32.ndim == 3 and int(lse_f32.shape[1]) == num_q_heads and int(lse_f32.shape[2]) == chunk_len:
        return jnp.swapaxes(lse_f32, 1, 2)[..., None]
    return lse_f32[..., None]


def _load_cudnn_wrappers():
    """Import JAX's internal cuDNN FlashAttention fwd/bwd primitive wrappers when available."""
    try:
        from jax._src.cudnn.fused_attention_stablehlo import (
            AttentionLayout,
            MaskType,
            _dot_product_attention_bwd_p_wrapper,
            _dot_product_attention_fwd_p_wrapper,
        )

        return (
            AttentionLayout,
            MaskType,
            _dot_product_attention_fwd_p_wrapper,
            _dot_product_attention_bwd_p_wrapper,
        )
    except ImportError:
        return None


def _use_local_deterministic_bwd(mesh: jax.sharding.AbstractMesh) -> bool:
    """Only pin descriptors in local JAX 0.11 regions compiled for determinism."""
    if jax.__version_info__[:2] != (0, 11) or not mesh.shape:
        return False
    if any(size != 1 and axis not in mesh.manual_axes for axis, size in mesh.shape.items()):
        return False  # Keep the JAX partitioner responsible for aligning O and dO.
    from jaxlib import xla_client

    # 0.11 exposes this flag only in the debug-options proto text. Keep the
    # native owner alive. Forcing the descriptor against the default compiler
    # policy can abort a repeated cuDNN plan lookup rather than raise in Python.
    options = xla_client.CompileOptions()
    flags = str(options.executable_build_options.debug_options).splitlines()
    return "xla_gpu_exclude_nondeterministic_ops: true" in flags


@functools.cache
def _local_deterministic_bwd():
    """Pin repeated FMHA descriptors before compilation without changing JAX's global lowering."""
    from jax._src.cudnn import fused_attention_stablehlo as fa
    from jax.extend import core
    from jax.interpreters import batching, mlir, xla
    from jaxlib.mlir import ir

    def lower(ctx, *args, **kwargs):
        grads = fa._dot_product_attention_bwd_cuda_lowering(ctx, *args, **kwargs)
        # JAX 0.11 returns transpose(custom_call(...)[i]) for each of dQ, dK, dV.
        call = grads[0].owner.operands[0].owner
        if call.name != "stablehlo.custom_call" or ir.StringAttr(call.attributes["call_target_name"]).value != (
            "__cudnn$fmhaSoftmaxBackward"
        ):
            raise RuntimeError("Unexpected JAX cuDNN block attention lowering")
        config = json.loads(ir.StringAttr(call.attributes["backend_config"]).value)
        config["cudnn_fmha_backend_config"]["force_deterministic"] = True
        call.attributes["backend_config"] = ir.StringAttr.get(json.dumps(config))
        return grads

    primitive = core.Primitive("ejkernel_block_cudnn_bwd")
    primitive.multiple_results = True
    primitive.def_impl(functools.partial(xla.apply_primitive, primitive))
    primitive.def_abstract_eval(fa._dot_product_attention_bwd_abstract)
    batching.primitive_batchers[primitive] = fa._dot_product_attention_bwd_batcher
    mlir.register_lowering(primitive, lower, platform="cuda")
    return primitive


def _should_use_block_causal_cudnn(
    query: Array,
    key: Array,
    attention_mask: Array | None,
    bias: Array | None,
    sliding_window: tuple[int, int] | None,
    cum_seqlens_q: Array | None,
    cum_seqlens_k: Array | None,
    causal: bool,
) -> bool:
    """Return True when block-causal 64K cuDNN decomposition avoids L2 thrash in GQA backward.

    At ``S > 65536`` with GQA (e.g. ``S=131072, 32:2`` on Blackwell B300), single-call
    cuDNN backward overflows L2 during ``dK/dV`` reduction (~738 TF). Decomposing causal
    attention into exact ``65536``-token cuDNN blocks with exact global-LSE backward
    restores ~1,192 TF backward (1.62x faster) with identical forward throughput (~1,592 TF).
    """
    if not causal:
        return False
    if attention_mask is not None or bias is not None or sliding_window is not None:
        return False
    if cum_seqlens_q is not None or cum_seqlens_k is not None:
        return False
    seq_q = int(query.shape[1])
    seq_k = int(key.shape[1])
    if seq_q != seq_k or seq_q <= _CUDNN_BLOCK_CAUSAL_CHUNK or seq_q % _CUDNN_BLOCK_CAUSAL_CHUNK != 0:
        return False
    return _load_cudnn_wrappers() is not None


def _block_causal_cudnn_forward_blocks(
    query: Array,
    key: Array,
    value: Array,
    *,
    scale: float,
    chunk_size: int,
    save_all_lse: bool,
) -> tuple[Array, Array | None]:
    """Run block-causal cuDNN forward via ``_dot_product_attention_fwd_p_wrapper`` with fp32 LSE merge."""
    wrappers = _load_cudnn_wrappers()
    assert wrappers is not None
    AttentionLayout, MaskType, fwd_wrapper, _ = wrappers

    seq_len = int(query.shape[1])
    num_q_heads = int(query.shape[2])
    num_chunks = seq_len // chunk_size
    out_dtype = query.dtype
    layout = AttentionLayout.BTNH.value
    nu = jnp.zeros(0, dtype=out_dtype)

    k_blocks = [key[:, j * chunk_size : (j + 1) * chunk_size] for j in range(num_chunks)]
    v_blocks = [value[:, j * chunk_size : (j + 1) * chunk_size] for j in range(num_chunks)]

    out_blocks: list[Array] = []
    lse_blocks: list[Array] = []

    for i in range(num_chunks):
        qi = query[:, i * chunk_size : (i + 1) * chunk_size]
        if i == 0:
            res0 = fwd_wrapper.bind(
                qi,
                k_blocks[0],
                v_blocks[0],
                nu,
                nu,
                nu,
                nu,
                nu,
                nu,
                nu,
                scale=scale,
                seed=42,
                dropout_rate=0.0,
                variadic_args=(False, False),
                mask_type=MaskType.CAUSAL,
                layout=layout,
                sliding_window_length=None,
                is_training=save_all_lse,
            )
            out_blocks.append(res0[0].astype(out_dtype))
            if save_all_lse:
                lse_blocks.append(res0[1])
        elif i == 1:
            o_pref, lse_pref = fwd_wrapper.bind(
                qi,
                k_blocks[0],
                v_blocks[0],
                nu,
                nu,
                nu,
                nu,
                nu,
                nu,
                nu,
                scale=scale,
                seed=42,
                dropout_rate=0.0,
                variadic_args=(False, False),
                mask_type=MaskType.NO_MASK,
                layout=layout,
                sliding_window_length=None,
                is_training=True,
            )
            o_diag, lse_diag = fwd_wrapper.bind(
                qi,
                k_blocks[1],
                v_blocks[1],
                nu,
                nu,
                nu,
                nu,
                nu,
                nu,
                nu,
                scale=scale,
                seed=42,
                dropout_rate=0.0,
                variadic_args=(False, False),
                mask_type=MaskType.CAUSAL,
                layout=layout,
                sliding_window_length=None,
                is_training=True,
            )
            lse_p_f32 = lse_pref.astype(jnp.float32)
            lse_d_f32 = lse_diag.astype(jnp.float32)
            lse_merged = jnp.logaddexp(lse_p_f32, lse_d_f32)
            w_diag = jax.nn.sigmoid(_lse_to_bsh1(lse_d_f32 - lse_p_f32, num_q_heads, chunk_size))
            o_p_f32 = o_pref.astype(jnp.float32)
            o_d_f32 = o_diag.astype(jnp.float32)
            out_blocks.append((o_p_f32 + w_diag * (o_d_f32 - o_p_f32)).astype(out_dtype))
            if save_all_lse:
                lse_blocks.append(lse_merged.astype(lse_diag.dtype))
        else:
            o_diag, lse_diag = fwd_wrapper.bind(
                qi,
                k_blocks[i],
                v_blocks[i],
                nu,
                nu,
                nu,
                nu,
                nu,
                nu,
                nu,
                scale=scale,
                seed=42,
                dropout_rate=0.0,
                variadic_args=(False, False),
                mask_type=MaskType.CAUSAL,
                layout=layout,
                sliding_window_length=None,
                is_training=True,
            )
            o_acc = o_diag.astype(jnp.float32)
            lse_acc_raw = lse_diag.astype(jnp.float32)
            for j in range(i):
                oj, lse_j = fwd_wrapper.bind(
                    qi,
                    k_blocks[j],
                    v_blocks[j],
                    nu,
                    nu,
                    nu,
                    nu,
                    nu,
                    nu,
                    nu,
                    scale=scale,
                    seed=42,
                    dropout_rate=0.0,
                    variadic_args=(False, False),
                    mask_type=MaskType.NO_MASK,
                    layout=layout,
                    sliding_window_length=None,
                    is_training=True,
                )
                lse_j_raw = lse_j.astype(jnp.float32)
                w_j = jax.nn.sigmoid(_lse_to_bsh1(lse_j_raw - lse_acc_raw, num_q_heads, chunk_size))
                o_acc = o_acc + w_j * (oj.astype(jnp.float32) - o_acc)
                lse_acc_raw = jnp.logaddexp(lse_acc_raw, lse_j_raw)
            out_blocks.append(o_acc.astype(out_dtype))
            if save_all_lse:
                lse_blocks.append(lse_acc_raw.astype(lse_diag.dtype))

    out = jnp.concatenate(out_blocks, axis=1)
    if not save_all_lse:
        return out, None
    lse_cat_axis = 2 if (lse_blocks[0].ndim == 3 and int(lse_blocks[0].shape[2]) == chunk_size) else 1
    lse = jnp.concatenate(lse_blocks, axis=lse_cat_axis)
    return out, lse


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def _block_causal_cudnn_core(
    query: Array,
    key: Array,
    value: Array,
    scale: float,
    chunk_size: int,
) -> Array:
    out, _ = _block_causal_cudnn_forward_blocks(
        query, key, value, scale=scale, chunk_size=chunk_size, save_all_lse=False
    )
    return out


def _block_causal_cudnn_fwd(
    query: Array,
    key: Array,
    value: Array,
    scale: float,
    chunk_size: int,
) -> tuple[Array, tuple[Array, Array, Array, Array, Array]]:
    out, lse = _block_causal_cudnn_forward_blocks(
        query, key, value, scale=scale, chunk_size=chunk_size, save_all_lse=True
    )
    assert lse is not None
    # Tag the merged (out, lse) so selective remat policies such as EasyDeL's
    # ``save_attn_fwd`` save only the single merged output + LSE (1.016 GiB/layer
    # at S=131K, Hq=32, D=128) instead of all per-chunk sub-block outputs
    # (1.523 GiB/layer) and skip recomputing the online-softmax merge in backward.
    out = jax.ad_checkpoint.checkpoint_name(out, "attn_fwd_out")
    lse = jax.ad_checkpoint.checkpoint_name(lse, "attn_fwd_lse")
    return out, (query, key, value, out, lse)


def _block_causal_cudnn_bwd(
    scale: float,
    chunk_size: int,
    res: tuple[Array, Array, Array, Array, Array],
    grad_output: Array,
) -> tuple[Array, Array, Array]:
    """Exact block-causal cuDNN backward passing global merged ``(O, LSE, dO)`` to every block."""
    wrappers = _load_cudnn_wrappers()
    assert wrappers is not None
    AttentionLayout, MaskType, _, bwd_wrapper = wrappers

    query, key, value, out, lse = res
    if _use_local_deterministic_bwd(jax.sharding.get_abstract_mesh()):
        bwd_wrapper = _local_deterministic_bwd()

    seq_len = int(query.shape[1])
    num_chunks = seq_len // chunk_size
    out_dtype = query.dtype
    layout = AttentionLayout.BTNH.value
    nu = jnp.zeros(0, dtype=out_dtype)
    grad_out = grad_output.astype(out_dtype)
    lse_axis = 2 if (lse.ndim == 3 and int(lse.shape[2]) == seq_len) else 1

    k_blocks = [key[:, j * chunk_size : (j + 1) * chunk_size] for j in range(num_chunks)]
    v_blocks = [value[:, j * chunk_size : (j + 1) * chunk_size] for j in range(num_chunks)]

    dq_blocks: list[Array] = []
    dk_acc: list[Array | None] = [None] * num_chunks
    dv_acc: list[Array | None] = [None] * num_chunks

    for i in range(num_chunks):
        s0, s1 = i * chunk_size, (i + 1) * chunk_size
        qi = query[:, s0:s1]
        oi = out[:, s0:s1]
        doi = grad_out[:, s0:s1]
        lsei = lse[:, :, s0:s1] if lse_axis == 2 else lse[:, s0:s1]

        dq_i, dk_i, dv_i = bwd_wrapper.bind(
            qi,
            k_blocks[i],
            v_blocks[i],
            nu,
            nu,
            nu,
            nu,
            nu,
            nu,
            nu,
            lsei,
            oi,
            doi,
            scale=scale,
            seed=42,
            dropout_rate=0.0,
            variadic_args=(False, False),
            mask_type=MaskType.CAUSAL,
            layout=layout,
            sliding_window_length=None,
        )
        dk_acc[i] = dk_i if dk_acc[i] is None else (dk_acc[i] + dk_i)
        dv_acc[i] = dv_i if dv_acc[i] is None else (dv_acc[i] + dv_i)

        for j in range(i):
            dq_ij, dk_ij, dv_ij = bwd_wrapper.bind(
                qi,
                k_blocks[j],
                v_blocks[j],
                nu,
                nu,
                nu,
                nu,
                nu,
                nu,
                nu,
                lsei,
                oi,
                doi,
                scale=scale,
                seed=42,
                dropout_rate=0.0,
                variadic_args=(False, False),
                mask_type=MaskType.NO_MASK,
                layout=layout,
                sliding_window_length=None,
            )
            dq_i = dq_i + dq_ij
            dk_acc[j] = dk_ij if dk_acc[j] is None else (dk_acc[j] + dk_ij)
            dv_acc[j] = dv_ij if dv_acc[j] is None else (dv_acc[j] + dv_ij)

        dq_blocks.append(dq_i)

    dq = jnp.concatenate(dq_blocks, axis=1)
    dk = jnp.concatenate([x for x in dk_acc if x is not None], axis=1)
    dv = jnp.concatenate([x for x in dv_acc if x is not None], axis=1)
    return dq, dk, dv


_block_causal_cudnn_core.defvjp(_block_causal_cudnn_fwd, _block_causal_cudnn_bwd)


def _block_causal_cudnn_sdpa(
    query: Array,
    key: Array,
    value: Array,
    *,
    softmax_scale: float | None,
    chunk_size: int = _CUDNN_BLOCK_CAUSAL_CHUNK,
) -> Array:
    """Exact block-causal cuDNN FlashAttention with exact global-LSE backward."""
    scale = float(1.0 / math.sqrt(int(query.shape[-1]))) if softmax_scale is None else float(softmax_scale)
    return _block_causal_cudnn_core(query, key, value, scale, int(chunk_size))


def _is_cudnn_eligible(
    query: Array,
    key: Array,
    value: Array,
    attention_mask: Array | None,
    bias: Array | None,
    sliding_window: int | tuple[int, int] | None,
    cum_seqlens_q: Array | None,
    cum_seqlens_k: Array | None,
    causal: bool = False,
) -> bool:
    """Return True when ``jax.nn.dot_product_attention(implementation='cudnn')`` supports the call."""
    if query.dtype not in (jnp.bfloat16, jnp.float16):
        return False
    if key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        return False
    if int(query.shape[0]) <= 0 or int(query.shape[1]) <= 0 or int(key.shape[1]) <= 0:
        return False
    head_dim = int(query.shape[-1])
    if head_dim != int(key.shape[-1]) or head_dim != int(value.shape[-1]):
        return False
    # JAX 0.11.x XLA cuDNN FlashAttention backward rejects hidden_dim > 128 even on Hopper/Blackwell
    # (cuda_dnn.cc: "Num hidden_dim should be less than or equal to 128"). Cap to 128 so head_dim=256
    # models (e.g. Qwen3.5-MoE) route cleanly to O(N) TileLang/Triton FlashAttention instead of crashing.
    if head_dim <= 0 or head_dim > 128 or head_dim % 8 != 0:
        return False
    num_q_heads = int(query.shape[2])
    num_kv_heads = int(key.shape[2])
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        return False
    if attention_mask is not None:
        return False
    if bias is not None and bias.dtype != query.dtype:
        return False
    if (cum_seqlens_q is not None or cum_seqlens_k is not None) and int(query.shape[1]) != int(key.shape[1]):
        return False
    if sliding_window is not None:
        left, right = sliding_window if isinstance(sliding_window, tuple) else (sliding_window, sliding_window)
        if int(left) < 0 or int(right) < 0:
            return False
        if not causal and int(right) != 0:
            return False
        if int(query.shape[1]) != int(key.shape[1]):
            return False
    return True


def _run_segmented_gpu_sdpa(
    query: Array,
    key: Array,
    value: Array,
    q_segment_ids: Array,
    kv_segment_ids: Array,
    *,
    softmax_scale: float | None,
    causal: bool,
    sliding_window: tuple[int, int] | None,
    padding_only: bool,
) -> Array:
    """O(N)-memory GPU attention for long-context 2D padding / packed segment masks.

    Right-padded (including all-valid) ``padding_only`` masks route to cuDNN
    ``PADDING_CAUSAL``/``PADDING`` (~1,500 TFLOPS on B300); left-padded or
    multi-document packed masks route through ``kernel_registry`` to TileLang
    ``flash_attention`` when TVM-FFI TileLang support is available (falling back
    to Triton, then XLA) with native segment IDs without ever materializing an
    O(S^2) 4D boolean mask.
    """
    from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

    flash_impl = None
    if has_tilelang_ffi_support():
        try:
            flash_impl = kernel_registry.get("flash_attention", platform=Platform.TILELANG, backend=Backend.GPU)
        except ValueError:
            flash_impl = None
    if flash_impl is None:
        try:
            flash_impl = kernel_registry.get("flash_attention", platform=Platform.TRITON, backend=Backend.GPU)
        except ValueError:
            flash_impl = kernel_registry.get("flash_attention", platform=Platform.XLA, backend=Backend.ANY)

    def _segmented_flash_branch(args):
        q_, k_, v_, qs_, kvs_ = args
        return flash_impl(
            query=q_,
            key=k_,
            value=v_,
            softmax_scale=softmax_scale,
            causal=causal,
            sliding_window=sliding_window,
            q_segment_ids=qs_,
            kv_segment_ids=kvs_,
        ).astype(q_.dtype)

    if padding_only and _is_cudnn_eligible(
        query,
        key,
        value,
        attention_mask=None,
        bias=None,
        sliding_window=sliding_window,
        cum_seqlens_q=None,
        cum_seqlens_k=None,
        causal=causal,
    ):
        q_valid = q_segment_ids >= 0
        is_right_padded = jnp.all(q_segment_ids == kv_segment_ids) & jnp.all(q_valid[:, :-1] | (~q_valid[:, 1:]))

        def _cudnn_branch(args):
            q_, k_, v_, qs_, _ = args
            seqlens = jnp.sum(qs_ >= 0, axis=-1, dtype=jnp.int32)
            out = jax.nn.dot_product_attention(
                query=q_,
                key=k_,
                value=v_,
                scale=softmax_scale,
                is_causal=causal,
                local_window_size=sliding_window,
                query_seq_lengths=seqlens,
                key_value_seq_lengths=seqlens,
                implementation="cudnn",
            )
            return jnp.where((qs_ >= 0)[:, :, None, None], out, jnp.zeros((), dtype=out.dtype)).astype(q_.dtype)

        return jax.lax.cond(
            is_right_padded,
            _cudnn_branch,
            _segmented_flash_branch,
            (query, key, value, q_segment_ids, kv_segment_ids),
        )

    return _segmented_flash_branch((query, key, value, q_segment_ids, kv_segment_ids))


@kernel_registry.register("scaled_dot_product_attention", Platform.CUDA, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def scaled_dot_product_attention(
    query: Float[Array, "batch seq_len num_q_heads head_dim"],
    key: Float[Array, "batch kv_len num_kv_heads head_dim"],
    value: Float[Array, "batch kv_len num_kv_heads head_dim"],
    attention_mask: Bool[Array, "batch num_heads_or_1 seq_len kv_len"] | None = None,
    bias: Float[Array, "batch num_heads seq_len kv_len"] | None = None,
    init_bias: Callable[[], Float[Array, "batch num_heads seq_len kv_len"]] | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    sliding_window: int | tuple[int, int] | None = None,
    cum_seqlens_q: Int[Array, "batch"] | None = None,
    cum_seqlens_k: Int[Array, "batch"] | None = None,
    fwd_params: FwdParams | None = None,
    bwd_params: BwdParams | None = None,
) -> Float[Array, "batch seq_len num_q_heads head_dim"]:
    """Compute scaled dot-product attention using cuDNN FlashAttention on NVIDIA GPUs."""
    _ = fwd_params, bwd_params
    if bias is None and init_bias is not None:
        bias = init_bias()
    if isinstance(sliding_window, int):
        sliding_window = (max(sliding_window - 1, 0), max(sliding_window - 1, 0))
    use_cudnn = _is_cudnn_eligible(
        query,
        key,
        value,
        attention_mask,
        bias,
        sliding_window,
        cum_seqlens_q,
        cum_seqlens_k,
        causal=causal,
    )
    if use_cudnn and _should_use_block_causal_cudnn(
        query,
        key,
        attention_mask,
        bias,
        sliding_window,
        cum_seqlens_q,
        cum_seqlens_k,
        causal=causal,
    ):
        return _block_causal_cudnn_sdpa(
            query,
            key,
            value,
            softmax_scale=softmax_scale,
        )
    if not use_cudnn and (
        query.dtype in (jnp.bfloat16, jnp.float16)
        and key.dtype == query.dtype
        and value.dtype == query.dtype
        and query.ndim == 4
        and key.ndim == 4
        and value.ndim == 4
        and int(query.shape[0]) > 0
        and int(query.shape[1]) > 0
        and int(key.shape[1]) > 0
        and int(query.shape[-1]) == int(key.shape[-1]) == int(value.shape[-1])
        and int(query.shape[-1]) > 128
        and attention_mask is None
        and cum_seqlens_q is None
        and cum_seqlens_k is None
    ):
        from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

        flash_impl = None
        try:
            from ejkernel.kernels._cute.flash_attention._sm100_fa4 import is_cute_fa4_eligible

            cute_ok = is_cute_fa4_eligible(
                dtype=query.dtype,
                head_dim_qk=int(query.shape[-1]),
                head_dim_v=int(value.shape[-1]),
                num_heads=int(query.shape[2]),
                num_kv_heads=int(key.shape[2]),
                attention_mask=attention_mask,
                bias=bias,
                sliding_window=sliding_window,
            )
        except Exception:
            cute_ok = False
        if cute_ok:
            try:
                flash_impl = kernel_registry.get("flash_attention", platform=Platform.CUTE, backend=Backend.GPU)
            except ValueError:
                flash_impl = None
        if flash_impl is None and has_tilelang_ffi_support():
            try:
                flash_impl = kernel_registry.get("flash_attention", platform=Platform.TILELANG, backend=Backend.GPU)
            except ValueError:
                flash_impl = None
        if flash_impl is None:
            try:
                flash_impl = kernel_registry.get("flash_attention", platform=Platform.TRITON, backend=Backend.GPU)
            except ValueError:
                flash_impl = None
        if flash_impl is not None:
            return flash_impl(
                query=query,
                key=key,
                value=value,
                bias=bias,
                softmax_scale=softmax_scale,
                causal=causal,
                sliding_window=sliding_window,
            )
    return jax.nn.dot_product_attention(
        query=query,
        key=key,
        value=value,
        mask=attention_mask,
        bias=bias,
        scale=softmax_scale,
        is_causal=causal,
        local_window_size=sliding_window,
        key_value_seq_lengths=cum_seqlens_k,
        query_seq_lengths=cum_seqlens_q,
        implementation="cudnn" if use_cudnn else "xla",
    )


__all__ = ("_run_segmented_gpu_sdpa", "scaled_dot_product_attention")
