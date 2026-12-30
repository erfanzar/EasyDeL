#!/usr/bin/env python3
"""Shared benchmark helpers and registry for ejkernel operations.

This module backs the per-operation benchmark CLIs.  It defines:

- ``OpBenchmarkSpec``: a dataclass capturing everything needed to benchmark one
  kernel operation (the callable, input generator, config sweep, and wrappers).
- ``_cfgs_*`` factories: each returns the list of configuration dicts (the
  parameter sweep) for one operation, optionally truncated by an environment
  variable.
- ``_gen_*`` / ``_make_*`` factories: each turns a single config dict into the
  positional input tuple passed to the operation under test.
- ``_*_wrapper`` factories: each adapts an operation's calling convention
  (injecting ``platform``, marking static kwargs, unwrapping tuple outputs, or
  adding surrounding producer/consumer work) for the benchmark harness.
- ``SPECS``: the registry mapping operation names to their ``OpBenchmarkSpec``.
- ``run_benchmark``: the entry point that resolves a spec, builds the
  platform-specific callables, runs the timing loop, and saves a plot.

It fits into the package as the single source of truth for how each ejkernel
operation is exercised in benchmarks, so individual benchmark scripts only need
to call ``run_benchmark(<op_name>)``.
"""

from __future__ import annotations

import importlib.util
import itertools
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from ejkernel.benchmarks import Benchmark
from ejkernel.kernels._pallas.tpu.quantized_matmul._packed_gemv import pack_int4_adjacent, pack_int4_split_k
from ejkernel.kernels._registry import Backend, kernel_registry
from ejkernel.modules import operations as ops
from ejkernel.modules.operations.configs import TopKConfig
from ejkernel.modules.operations.ragged_ssm2 import ragged_ssm2
from ejkernel.quantization import prepack_quantized_weights
from ejkernel.utils import make_dummy_rpa_inputs


@dataclass
class OpBenchmarkSpec:
    """Specification for a single operation benchmark.

    Encapsulates everything needed to benchmark a kernel operation: the
    operation callable, how to generate inputs, which configurations to
    sweep, and how to wrap the operation for each platform.

    Attributes:
        op_name: Human-readable name used for logging and plot filenames.
        algorithm: Registry key used to look up kernel implementations.
        op_fn: The operation callable to benchmark.
        input_generator: Factory that produces input tensors from a config dict.
        configs: List of configuration dicts defining the parameter sweep.
        static_kwargs: Argument names treated as compile-time constants.
        bench_bwd: Whether to also benchmark the backward pass.
        needs_platform: Whether the operation requires a ``platform`` argument.
        wrapper_factory: Optional factory to build a platform-specific wrapper
            around ``op_fn``.  When ``None``, the default wrapper is used.
    """

    op_name: str
    algorithm: str
    op_fn: Callable[..., Any]
    input_generator: Callable[[dict[str, Any]], tuple[Any, ...]]
    configs: list[dict[str, Any]]
    static_kwargs: list[str] | None = None
    bench_bwd: bool = False
    needs_platform: bool = True
    wrapper_factory: Callable[[Callable[..., Any], str], Callable[..., Any]] | None = None


def _default_dtype() -> jnp.dtype:
    """Return a sensible default dtype for the current JAX backend.

    Returns:
        ``bfloat16`` on TPU, ``float32`` on CPU, ``float16`` on GPU.
    """
    backend = jax.default_backend()
    if backend == "tpu":
        return jnp.bfloat16
    if backend == "cpu":
        return jnp.float32
    return jnp.float16


def _as_jax_dtype(dtype: Any) -> jnp.dtype:
    """Normalize string dtype names used in benchmark configs."""

    if dtype in ("bf16", "bfloat16"):
        return jnp.bfloat16
    if dtype in ("fp16", "float16", "f16"):
        return jnp.float16
    if dtype in ("fp32", "float32", "f32"):
        return jnp.float32
    return dtype


def _available_platforms(algorithm: str) -> list[str]:
    """List kernel platforms available for *algorithm* on the current backend.

    Filters out the ``triton`` platform when the triton package is not
    installed.

    Args:
        algorithm: Registry algorithm name (e.g. ``"flash_attention"``).

    Returns:
        Sorted, deduplicated list of platform name strings.
    """
    backend = Backend(jax.default_backend())
    platforms: list[str] = []
    for spec in kernel_registry.list_implementations(algorithm):
        if spec.backend not in (Backend.ANY, backend):
            continue
        platforms.append(spec.platform.value)
    if "triton" in platforms and importlib.util.find_spec("triton") is None:
        platforms = [p for p in platforms if p != "triton"]
    return sorted(set(platforms))


def _parse_platform_list(value: str | None) -> list[str]:
    """Parse a comma-or-space-separated platform string into a list.

    Args:
        value: Raw string such as ``"triton, cuda"`` or ``None``.

    Returns:
        List of non-empty platform name strings, or empty list if *value*
        is falsy.
    """
    if not value:
        return []
    return [item for item in value.replace(",", " ").split() if item]


def _ignored_platforms(extra: list[str] | None = None) -> set[str]:
    """Collect the set of platforms to skip during benchmarking.

    Reads ``EJKERNEL_BENCH_IGNORE_PLATFORMS`` from the environment and
    merges in any *extra* names supplied by the caller.

    Args:
        extra: Additional platform names to ignore.

    Returns:
        Lower-cased set of platform names to exclude.
    """
    env_value = os.getenv("EJKERNEL_BENCH_IGNORE_PLATFORMS")
    items = _parse_platform_list(env_value)
    if extra:
        items.extend(extra)
    return {item.lower() for item in items}


def _wrap_op(op_fn: Callable[..., Any], platform: str) -> Callable[..., Any]:
    """Wrap *op_fn* to inject ``platform`` and unwrap tuple outputs.

    Args:
        op_fn: The operation callable.
        platform: Platform name passed as a keyword argument.

    Returns:
        A wrapper that calls *op_fn* with ``platform=platform`` and returns
        the first element if the result is a tuple.
    """

    def _fn(*args):
        """Call the captured ``op_fn`` with ``platform`` and unwrap tuple results.

        Args:
            *args: Positional inputs forwarded unchanged to ``op_fn``.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the result itself.
        """
        out = op_fn(*args, platform=platform)
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _wrap_op_with_kwargs(op_fn: Callable[..., Any], platform: str, **fixed_kwargs) -> Callable[..., Any]:
    """Wrap *op_fn* with ``platform`` and additional fixed keyword arguments.

    Args:
        op_fn: The operation callable.
        platform: Platform name passed as a keyword argument.
        **fixed_kwargs: Extra keyword arguments forwarded on every call.

    Returns:
        A wrapper that calls *op_fn* with the given kwargs and unwraps
        tuple outputs.
    """

    def _fn(*args):
        """Call the captured ``op_fn`` with ``platform`` plus the fixed kwargs and unwrap tuples.

        Args:
            *args: Positional inputs forwarded unchanged to ``op_fn``.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the result itself.
        """
        out = op_fn(*args, platform=platform, **fixed_kwargs)
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _wrap_op_no_platform(op_fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap *op_fn* without injecting a platform, unwrapping tuple outputs.

    Args:
        op_fn: The operation callable.

    Returns:
        A wrapper that returns the first element when *op_fn* produces a tuple.
    """

    def _fn(*args):
        """Call the captured ``op_fn`` without a platform argument and unwrap tuple results.

        Args:
            *args: Positional inputs forwarded unchanged to ``op_fn``.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the result itself.
        """
        out = op_fn(*args)
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _wrap_attention_like(op_fn: Callable[..., Any], platform: str) -> Callable[..., Any]:
    """Wrap an attention-like op to accept positional (q, k, v, causal, sliding_window).

    Args:
        op_fn: An attention operation that takes keyword args for ``causal``,
            ``sliding_window``, and ``platform``.
        platform: Platform name injected on every call.

    Returns:
        A wrapper accepting ``(q, k, v, causal, sliding_window)`` positionally.
    """

    def _fn(q, k, v, causal, sliding_window):
        """Forward positional attention inputs to ``op_fn`` as kwargs and unwrap tuple results.

        Args:
            q: Query tensor.
            k: Key tensor.
            v: Value tensor.
            causal: Whether to apply a causal mask, passed as a keyword argument.
            sliding_window: Sliding-window span, passed as a keyword argument.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the attention output.
        """
        out = op_fn(q, k, v, causal=causal, sliding_window=sliding_window, platform=platform)
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _attention_registry_op(q, k, v, causal, sliding_window, *, platform: str):
    """Dispatch plain attention through the registry, bypassing the public wrapper.

    The public ``attention`` module operation does not accept a ``platform``
    argument, so this helper resolves the implementation directly from the
    kernel registry to force a specific platform during benchmarking.

    Args:
        q: Query tensor of shape ``(batch, seq, qheads, dim)``.
        k: Key tensor of shape ``(batch, seq, kvheads, dim)``.
        v: Value tensor of shape ``(batch, seq, kvheads, dim)``.
        causal: Whether to apply a causal mask.
        sliding_window: Optional ``(left, right)`` sliding-window span, or ``None``.
        platform: Platform name used to resolve the implementation in the registry.

    Returns:
        The attention output produced by the resolved kernel implementation.
    """
    backend = Backend(jax.default_backend())
    impl = kernel_registry.get("attention", platform=platform, backend=backend)
    return impl(q, k, v, causal=causal, sliding_window=sliding_window)


def _apply_native_sparse_op(query, key, value, block_indices, block_counts, block_size: int, *, platform: str):
    """Dispatch apply_native_sparse_attention through the kernel registry.

    Args:
        query, key, value: Attention inputs.
        block_indices: Selected block indices.
        block_counts: Number of selected blocks.
        block_size: Static block size.
        platform: Platform name used to resolve the implementation.

    Returns:
        The result of the resolved kernel implementation.
    """
    backend = Backend(jax.default_backend())
    impl = kernel_registry.get("apply_native_sparse_attention", platform=platform, backend=backend)
    softmax_scale = 1.0 / math.sqrt(query.shape[-1])
    return impl(query, key, value, block_indices, block_counts, block_size=block_size, softmax_scale=softmax_scale)


def _limit_configs(configs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Truncate *configs* to the limit set by ``EJKERNEL_BENCH_CONFIG_LIMIT``.

    When the environment variable is unset or not a positive integer the
    full list is returned unchanged.

    Args:
        configs: Full list of benchmark configuration dicts.

    Returns:
        Possibly truncated list of configurations.
    """
    limit = os.getenv("EJKERNEL_BENCH_CONFIG_LIMIT")
    if limit is None:
        return configs
    try:
        cap = int(limit)
    except ValueError:
        return configs
    if cap <= 0:
        return configs
    return configs[:cap]


def _grid(**options: list[Any]) -> list[dict[str, Any]]:
    """Build the Cartesian product of *options* as a list of config dicts.

    Args:
        **options: Mapping of parameter name to a list of values to sweep.

    Returns:
        List of dicts, one per combination in the Cartesian product.
    """
    if jax.default_backend() == "tpu" and "dtype" in options:
        options = {**options, "dtype": ["bf16"]}
    keys = list(options.keys())
    values = [options[k] for k in keys]
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*values)]


def _cfgs_mha():
    """Generate benchmark configs for multi-head attention operations."""
    configs = _grid(
        batch=[1, 2, 4],
        seq=[256, 512, 1024, 2048, 4096],
        qheads=[4, 8],
        kvheads=[4, 8],
        dim=[64, 128],
        causal=[False, True],
        sliding=[None, (256, 256)],
    )
    return _limit_configs(configs)


def _cfgs_blocksparse():
    """Generate benchmark configs for block-sparse attention."""
    configs = _grid(
        batch=[1, 2, 4],
        seq=[256, 512, 1024, 2048, 4096],
        qheads=[4, 8],
        kvheads=[4, 8],
        dim=[64, 128],
        causal=[True],
        sliding=[None, (128, 128), (256, 256)],
    )
    return _limit_configs(configs)


def _cfgs_native_sparse():
    """Generate benchmark configs for native sparse attention."""
    configs = []
    for base in _grid(
        batch=[1, 2, 4],
        seq=[256, 512, 1024],
        dim=[64, 128],
        block_counts=[8, 16, 32],
    ):
        for qheads, kvheads in ((16, 1), (32, 2)):
            configs.append({**base, "qheads": qheads, "kvheads": kvheads})
    return _limit_configs(configs)


def _cfgs_apply_native_sparse():
    """Generate benchmark configs for apply-native-sparse attention."""
    configs = _grid(
        batch=[1, 2, 4],
        seq=[256, 512, 1024],
        qheads=[4, 8],
        kvheads=[4, 8],
        dim=[64, 128],
        block_size=[16, 32],
        num_selected_blocks=[4, 8, 16],
    )
    return _limit_configs(configs)


def _cfgs_decode_attention():
    """Generate benchmark configs for paged decode attention."""
    configs = _grid(
        batch=[1, 2, 4, 8],
        qheads=[4, 8],
        kvheads=[4, 8],
        dim=[64, 128],
        page_size=[4, 8, 16],
        max_pages=[8, 16, 32],
    )
    return _limit_configs(configs)


def _cfgs_ragged_decode():
    """Generate benchmark configs for ragged decode attention."""
    configs = _grid(
        batch=[1, 2, 4],
        seq=[128, 256, 512, 1024],
        qheads=[4, 8],
        kvheads=[4, 8],
        dim=[64, 128],
    )
    return _limit_configs(configs)


def _cfgs_page_attention():
    """Generate benchmark configs for page attention."""
    configs = _grid(
        batch=[1, 2, 4, 8],
        qheads=[4, 8],
        kvheads=[4, 8],
        dim=[64, 128],
        block_size=[16, 32],
        pages_per_seq=[2, 4, 8],
    )
    return _limit_configs(configs)


def _cfgs_prefill_page_attention():
    """Generate benchmark configs for prefill page attention."""
    configs = _grid(
        qheads=[4, 8],
        kvheads=[4, 8],
        dim=[64, 128],
        chunk_size=[64, 128, 256],
        page_size=[16, 32],
        total_pages=[8, 16, 32],
    )
    return _limit_configs(configs)


def _cfgs_chunked_prefill():
    """Generate benchmark configs for chunked prefill paged decode."""
    configs = _grid(
        qheads=[4, 8],
        kvheads=[4, 8],
        dim=[64, 128],
        num_seqs=[2, 4, 8],
        q_len=[8, 16, 32],
        block_size=[16, 32],
        pages_per_seq=[2, 4],
    )
    return _limit_configs(configs)


def _cfgs_rpa_v2():
    """Generate benchmark configs for ragged page attention v2."""
    configs = _grid(
        num_seqs=[2, 4, 8],
        pages_per_seq=[2, 4],
        page_size=[8, 16, 32],
        qheads=[4, 8],
        kvheads=[2, 4],
        dim=[32, 64, 128],
    )
    return _limit_configs(configs)


def _cfgs_rpa_v3():
    """Generate benchmark configs for ragged page attention v3."""
    configs = _grid(
        num_seqs=[8],
        pages_per_seq=[128],
        page_size=[32, 64],
        qheads=[8],
        kvheads=[4],
        dim=[128],
        total_q=[2048],
    )
    return _limit_configs(configs)


def _cfgs_unified():
    """Generate hand-picked benchmark configs for unified attention."""
    return [
        {"num_seqs": 2, "qheads": 4, "kvheads": 2, "dim": 64, "block_size": 16, "kv_lens": [16, 12], "q_lens": [16, 12]},
        {
            "num_seqs": 4,
            "qheads": 8,
            "kvheads": 4,
            "dim": 64,
            "block_size": 16,
            "kv_lens": [32, 24, 28, 16],
            "q_lens": [32, 24, 28, 16],
        },
        {
            "num_seqs": 8,
            "qheads": 8,
            "kvheads": 4,
            "dim": 128,
            "block_size": 16,
            "kv_lens": [64, 48, 56, 32, 40, 44, 52, 36],
            "q_lens": [64, 48, 56, 32, 40, 44, 52, 36],
        },
    ]


def _cfgs_kernel_delta():
    """Generate benchmark configs for kernel delta attention."""
    configs = _grid(
        batch=[1, 2, 4],
        seq=[128, 256, 512],
        heads=[4, 8],
        dim=[64, 128],
    )
    return _limit_configs(configs)


def _cfgs_gdr():
    """Generate benchmark configs for gated delta rule."""
    configs = _grid(
        batch=[1, 2, 4],
        seq=[128, 256, 512, 1024],
        heads=[4, 8],
        dim=[64, 128],
    )
    return _limit_configs(configs)


def _cfgs_lightning():
    """Generate benchmark configs for lightning attention."""
    configs = _grid(
        batch=[1, 2, 4],
        seq=[256, 512, 1024],
        qheads=[4, 8],
        kvheads=[4, 8],
        dim=[64, 128],
        causal=[False, True],
        sliding=[None],
        layer_idx=[0, 6, 12],
        num_layers=[24],
    )
    return _limit_configs(configs)


def _cfgs_grouped_matmul():
    """Generate benchmark configs for grouped matrix multiplication."""
    configs = _grid(
        groups=[4, 8, 16],
        m_per_group=[32, 64],
        k=[64, 128, 256],
        n=[64, 128, 256],
    )
    return _limit_configs(configs)


def _cfgs_quantized_matmul():
    """Generate benchmark configs for quantized matrix multiplication."""
    configs = _grid(
        m=[
            # 128,
            # 512,
            # 2048,
            4096,
        ],
        k=[
            # 4096,
            8192,
        ],
        n=[
            # 128,
            # 512,
            # 1024,
            4096,
        ],
        mode=[
            "affine",
            "nf4",
            "mxfp4",
            "mxfp8",
            "nvfp4",
            "nvfp8",
        ],
        dtype=["bf16"],
    )
    return _limit_configs(configs)


def _cfgs_mean_pooling():
    """Generate benchmark configs for mean pooling."""
    configs = _grid(
        batch=[1, 2, 4, 8],
        seq=[256, 512, 1024, 2048],
        dim=[256, 512, 1024],
    )
    return _limit_configs(configs)


def _cfgs_fused_cross_entropy():
    """Generate benchmark configs for fused cross-entropy."""
    configs = _grid(
        batch=[1, 2, 4],
        seq=[128, 512],
        vocab=[4096, 16384],
        dtype=["fp16"],
        reduction=["mean"],
    )
    return _limit_configs(configs)


def _cfgs_fused_kl_divergence():
    """Generate benchmark configs for fused KL divergence."""
    configs = _grid(
        batch=[1, 2, 4],
        seq=[128, 512],
        vocab=[4096, 16384],
        dtype=["fp16"],
        reduction=["mean"],
        direction=["forward"],
    )
    return _limit_configs(configs)


def _cfgs_rwkv4():
    """Generate benchmark configs for RWKV-4 recurrence."""
    configs = _grid(
        batch=[1, 2, 4],
        seq=[128, 256, 512],
        chans=[256, 512],
    )
    return _limit_configs(configs)


def _cfgs_rwkv6():
    """Generate benchmark configs for RWKV-6 recurrence."""
    configs = _grid(
        batch=[1, 2, 4],
        seq=[128, 256, 512],
        heads=[4, 8],
        dim=[64, 128],
    )
    return _limit_configs(configs)


def _cfgs_rwkv7():
    """Generate benchmark configs for RWKV-7 recurrence."""
    configs = _grid(
        batch=[1, 2, 4],
        seq=[128, 256, 512],
        heads=[4, 8],
        dim=[64, 128],
    )
    return _limit_configs(configs)


def _cfgs_rwkv7_mul():
    """Generate benchmark configs for RWKV-7 multiplicative recurrence."""
    configs = _grid(
        batch=[1, 2, 4],
        seq=[128, 256, 512],
        heads=[4, 8],
        dim=[64, 128],
    )
    return _limit_configs(configs)


def _cfgs_state_space_v1():
    """Generate benchmark configs for state-space model v1 (Mamba-1)."""
    configs = _grid(
        batch=[1, 2, 4],
        seq=[128, 256, 512],
        intermediate_size=[64, 128, 256],
        ssm_state_size=[16, 32],
    )
    return _limit_configs(configs)


def _cfgs_state_space_v2():
    """Generate benchmark configs for state-space model v2 (Mamba-2)."""
    configs = _grid(
        batch=[1, 2, 4],
        seq=[128, 256, 512],
        heads=[4, 8],
        dim=[32, 64],
        ssm_state_size=[16, 32],
        n_groups=[1],
    )
    return _limit_configs(configs)


def _cfgs_deepseek():
    """Generate benchmark configs for DeepSeek sparse attention."""
    configs = _grid(
        batch=[1],
        seq=[128, 256, 512],
        qheads=[4, 8],
        kvheads=[2, 4],
        dim=[64, 128],
        latent=[128, 256],
        index_heads=[2, 4],
        index_dim=[64],
        index_topk=[32, 64, 128],
        causal=[True],
    )
    return _limit_configs(configs)


def _cfgs_flash_mla():
    """Generate benchmark configs for flash MLA."""
    configs = _grid(
        batch=[1, 2],
        seq=[128, 256, 512],
        qheads=[4, 8],
        kvheads=[2, 4],
        dim=[64, 128],
        latent=[128, 256],
        causal=[False, True],
        sliding=[None, 128],
    )
    return _limit_configs(configs)


def _cfgs_mla_ragged():
    """Generate benchmark configs for MLA ragged paged attention."""
    configs = _grid(
        num_seqs=[2, 4],
        pages_per_seq=[2, 4],
        page_size=[4, 8],
        qheads=[2, 4],
        nope_dim=[32, 64],
        pe_dim=[16, 32],
    )
    return _limit_configs(configs)


def _cfgs_rpa_turboquant():
    """Generate benchmark configs for TurboQuant ragged paged attention."""
    configs = _grid(
        num_seqs=[2, 4],
        pages_per_seq=[2, 4],
        page_size=[4, 8],
        qheads=[2, 4],
        kvheads=[1, 2],
        dim=[16, 32],
        qjl_dim=[16, 32],
    )
    return _limit_configs(configs)


def _cfgs_ragged_gdr():
    """Generate benchmark configs for ragged gated delta rule."""
    configs = _grid(
        num_requests=[2, 4, 8],
        tokens_per_request=[1, 4, 16],
        heads=[2, 4],
        dim=[16, 32, 64],
    )
    return _limit_configs(configs)


def _cfgs_gdr_high_padding():
    """Generate a high-T, mostly-padding GDR config."""
    configs = _grid(
        batch=[1],
        seq=[16384],
        valid=[128],
        heads=[1],
        dim=[8],
        chunk_size=[256],
        dtype=["bf16"],
    )
    return _limit_configs(configs)


def _cfgs_gdr_decode_fused():
    """Generate decode-like GDR configs with surrounding producer/consumer work."""
    configs = _grid(
        batch=[1],
        heads=[16],
        dim=[128],
        dtype=["bf16"],
    )
    return _limit_configs(configs)


def _cfgs_ragged_gdr_decode_fused():
    """Generate ragged decode-like GDR configs with surrounding work."""
    configs = _grid(
        num_tokens=[64],
        heads=[16],
        dim=[128],
        dtype=["bf16"],
    )
    return _limit_configs(configs)


def _cfgs_collective():
    """Generate benchmark configs for standalone collective APIs.

    Sizes span the latency-bound decode regime (16x2048 bf16 ~ 64 KiB) up to
    bandwidth-bound multi-MiB buffers.
    """
    configs = _grid(
        m=[16, 128, 1024],
        n=[2048, 8192],
    )
    return _limit_configs(configs)


def _cfgs_collective_matmul():
    """Generate benchmark configs for collective matmul APIs."""
    configs = _grid(
        m=[128, 512, 1024],
        k=[256, 512, 1024],
        n=[128, 512, 1024],
    )
    return _limit_configs(configs)


def _cfgs_grouped_matmul_v3():
    """Generate benchmark configs for grouped matrix multiplication v3."""
    configs = _grid(
        groups=[2, 4, 8],
        m_per_group=[32, 64],
        k=[64, 128],
        n=[64, 128],
        transpose_rhs=[False, True],
    )
    return _limit_configs(configs)


def _cfgs_channelwise_quantized_matmul():
    """Generate benchmark configs for the channelwise quantized matmul."""
    configs = _grid(
        m=[32, 1024],
        k=[2048],
        n=[4096],
        weight_bits=[8, 4],
        quantize_activations=[False, True],
    )
    return _limit_configs(configs)


def _cfgs_packed_int4_gemv():
    """Generate decode-shaped benchmark configs for the packed-int4 gemvs."""
    configs = _grid(
        m=[8, 32],
        k=[2048],
        n=[4096],
    )
    return _limit_configs(configs)


def _cfgs_grouped_matmul_quant():
    """Generate benchmark configs for the int8-code quantized grouped matmuls."""
    configs = _grid(
        groups=[8, 16],
        m_per_group=[32],
        k=[256, 512],
        n=[512],
    )
    return _limit_configs(configs)


def _cfgs_grouped_matmul_channelwise():
    """Exercise explicit W8A16, W4A16, W8A8, and W4A4 grouped matmuls."""
    configs = [
        dict(config, weight_bits=weight_bits, activation_bits=activation_bits, dtype="bfloat16")
        for config in _grid(groups=[8, 16], m_per_group=[32], k=[256, 512], n=[512])
        for weight_bits, activation_bits in ((8, 16), (4, 16), (8, 8), (4, 4))
    ]
    return _limit_configs(configs)


def _cfgs_sinkhorn_knopp():
    """Benchmark fp32 4-stream mHC projection at decode and prefill sizes."""
    # Assign dtype after _grid: its TPU override is inappropriate for mixer math.
    configs = [
        dict(config, dtype="float32")
        for config in _grid(batch=[1], seq=[8, 128, 1024], streams=[4], n_iters=[20], eps=[1e-6])
    ]
    return _limit_configs(configs)


def _cfgs_mhc_coefficients():
    """Benchmark fp32 4-stream mHC gates and mixer from decode to training token counts."""
    # Assign dtype after _grid: its TPU override is inappropriate for mixer math.
    configs = [
        dict(config, dtype="float32")
        for config in _grid(batch=[1], seq=[8, 128, 1024, 8192], hc_mult=[4], n_iters=[20], eps=[1e-6])
    ]
    return _limit_configs(configs)


def _gen_mhc_collapse_inputs(config: dict[str, Any]):
    """Residual streams ``[batch, seq, hc, width]`` plus the gate predictor of one mHC site."""
    batch, seq, hc, width = (
        config.get("batch", 1),
        config.get("seq", 4096),
        config.get("hc", 4),
        config.get("width", 1024),
    )
    mix = (2 + hc) * hc
    k_x, k_fn, k_base = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 3)
    x = jax.random.normal(k_x, (batch, seq, hc, width)).astype(_as_jax_dtype(config.get("dtype", "bfloat16")))
    fn = (jax.random.normal(k_fn, (mix, hc, width)) * 0.02).astype(_as_jax_dtype(config.get("fn_dtype", "float32")))
    base = jax.random.normal(k_base, (mix,)) * 0.1
    return x, fn, base, jnp.ones((3,), jnp.float32)


def _cfgs_mhc_collapse():
    """``[1, S, 4, 1024]`` bf16 streams with an fp32 and a bf16 predictor."""
    configs = [
        dict(config, dtype="bfloat16")
        for config in _grid(batch=[1], seq=[4096, 16384, 32768], hc=[4], width=[1024], fn_dtype=["float32", "bfloat16"])
    ]
    return _limit_configs(configs)


def _gen_mhc_expand_inputs(config: dict[str, Any]):
    """Streams, sub-layer output and fp32 gates (``post`` in ``(0, 2)``, row-stochastic ``comb``)."""
    batch, seq, hc, width = (
        config.get("batch", 1),
        config.get("seq", 4096),
        config.get("hc", 4),
        config.get("width", 1024),
    )
    dtype = _as_jax_dtype(config.get("dtype", "bfloat16"))
    k_x, k_o, k_p, k_c = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 4)
    x = jax.random.normal(k_x, (batch, seq, hc, width)).astype(dtype)
    out = jax.random.normal(k_o, (batch, seq, width)).astype(dtype)
    post = 2.0 * jax.nn.sigmoid(jax.random.normal(k_p, (batch, seq, hc)))
    comb = jax.nn.softmax(jax.random.normal(k_c, (batch, seq, hc, hc)), axis=-1)
    return x, out, post, comb


def _cfgs_mhc_expand():
    """``[1, S, 4, 1024]`` bf16 streams."""
    configs = [
        dict(config, dtype="bfloat16") for config in _grid(batch=[1], seq=[4096, 16384, 32768], hc=[4], width=[1024])
    ]
    return _limit_configs(configs)


def _cfgs_mhc_decode():
    """One device's decode block of GLM-5.3-Flash: 8 / 32 / 128 tokens of 4 x 4096 bf16 streams."""
    configs = [dict(config, dtype="bfloat16") for config in _grid(tokens=[8, 32, 128], hc=[4], width=[4096])]
    return _limit_configs(configs)


def _gen_mhc_decode_read_inputs(config: dict[str, Any]):
    """Generate fp32 logits, bf16-valued offsets / scales and flattened bf16 streams for the decode mHC read."""
    tokens, hc, width = config["tokens"], config["hc"], config["width"]
    mix = (2 + hc) * hc
    keys = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 4)
    logits = 2.5 * jax.random.normal(keys[0], (tokens, mix), dtype=jnp.float32)
    base = (0.5 * jax.random.normal(keys[1], (mix,), dtype=jnp.float32)).astype(jnp.bfloat16).astype(jnp.float32)
    scale = jnp.asarray([0.7, 1.3, 1.1], dtype=jnp.float32)
    streams = jax.random.normal(keys[2], (tokens, hc * width), dtype=_as_jax_dtype(config["dtype"]))
    return logits, base, scale, streams


def _gen_mhc_decode_write_inputs(config: dict[str, Any]):
    """Generate streams, a sub-layer output and the gate table the XLA read computes for those streams."""
    logits, base, scale, streams = _gen_mhc_decode_read_inputs(config)
    table, _ = ops.mhc_decode_read(logits, base, scale, streams, platform="xla")
    out = jax.random.normal(jax.random.PRNGKey(config.get("seed", 0) + 1), (streams.shape[0], config["width"]))
    return streams, out.astype(streams.dtype), table


def _mhc_decode_read_wrapper(op_fn: Callable[..., Any], platform: str):
    """Pin the platform for the decode mHC read; return the table and the collapse."""

    def _fn(logits, base, scale, streams):
        """Gate table and collapsed sub-layer input."""
        return op_fn(logits, base, scale, streams, platform=platform)

    return _fn


def _mhc_decode_write_wrapper(op_fn: Callable[..., Any], platform: str):
    """Pin the platform for the decode mHC residual write."""

    def _fn(streams, out, table):
        """New flattened streams."""
        return op_fn(streams, out, table, platform=platform)

    return _fn


def _cfgs_topk():
    """Router, DSA, and vocabulary/filter top-k workloads."""
    configs = [
        dict(rows=32, width=256, k=6, mode="values", dtype="float32"),
        dict(rows=32, width=2048, k=512, mode="values", dtype="float32"),
        *[dict(rows=32, width=129280, k=k, mode="values", dtype="float32") for k in (8, 20, 50)],
        dict(rows=32, width=129280, k=99, mode="filter", dtype="float32"),
    ]
    return _limit_configs(configs)


def _cfgs_fused_mlp():
    """Generate benchmark configs for the dense fused MLP block."""
    configs = _grid(
        m=[32, 512],
        k=[1024],
        i=[2048],
    )
    return _limit_configs(configs)


def _cfgs_fused_mlp_w4a4():
    """Generate decode-shaped benchmark configs for the fused W4A4 MLP."""
    configs = _grid(
        m=[8, 32],
        k=[1024],
        i=[2048],
    )
    return _limit_configs(configs)


def _cfgs_compressed_window_attention():
    """Generate prefill-shaped configs for compressed-window attention."""
    configs = _grid(
        batch=[1, 2],
        heads=[16],
        q_len=[64, 256],
        head_dim=[128],
        kv_len=[160, 320],
    )
    return _limit_configs(configs)


def _cfgs_relative_bias_attention():
    """Generate causal full & sliding configs for relative-bias + sink attention."""
    configs = _grid(
        batch=[1],
        seq_len=[1024, 4096],
        num_q_heads=[12],
        num_kv_heads=[4],
        head_dim=[128],
        d_rel=[16],
        rel_extent=[1024],
        sliding_window=[None, 1024],
    )
    return _limit_configs(configs)


def _cfgs_relative_bias_ragged_page_attention():
    """Generate Inkling 2 paged decode & mixed prefill configs for relative-bias RPA."""
    configs = _grid(
        num_seqs=[4, 8],
        pages_per_seq=[32, 128],
        page_size=[16],
        qheads=[12],
        kvheads=[2],
        dim=[128],
        d_rel=[16],
        rel_extent=[1024],
        total_q=[8, 64],
        sliding_window=[None, 1024],
    )
    return _limit_configs(configs)


def _cfgs_compressed_window_decode():
    """Generate decode-shaped configs for compressed-window attention."""
    configs = _grid(
        batch=[8, 32],
        heads=[16],
        q_len=[1],
        head_dim=[128],
        kv_len=[132, 256],
    )
    return _limit_configs(configs)


def _cfgs_fused_conv_decode():
    """Generate decode-shaped configs for the fused conv-state decode."""
    configs = _grid(
        slots=[8, 32],
        dim=[1024, 2048],
        d_conv=[4],
    )
    return _limit_configs(configs)


def _cfgs_ragged_causal_conv1d():
    """Generate decode-shaped configs for the ragged causal conv1d."""
    configs = _grid(
        num_requests=[8, 32],
        dim=[1024, 2048],
        d_conv=[4],
    )
    return _limit_configs(configs)


def _cfgs_gdr_grouped_decode():
    """Generate decode-shaped configs for grouped GDR single-step decode."""
    configs = _grid(
        batch=[8, 32],
        k_heads=[8],
        head_dim=[128],
        expand_ratio=[2],
        value_dim=[128],
    )
    return _limit_configs(configs)


def _cfgs_gdn_compute_schedule_v2():
    """Generate schedule-table configs spanning decode and prefill layouts."""
    configs = _grid(
        num_seqs=[8, 32],
        tokens_per_seq=[1, 16],
        chunk_size=[64],
    )
    return _limit_configs(configs)


def _cfgs_gdn_spec_window():
    """Generate decode-window configs for the GDN speculative state scan."""
    configs = _grid(
        batch=[8, 32],
        steps=[4],
        n_kq=[8],
        n_v=[16],
        d_k=[128],
        d_v=[128],
    )
    return _limit_configs(configs)


def _cfgs_ragged_gdr_v2():
    """Generate decode and prefill configs for ragged gated delta rule v2."""
    configs = [
        {"mode": "decode", "num_requests": 8},
        {"mode": "decode", "num_requests": 32},
        {"mode": "prefill", "prefill_tokens": 256},
    ]
    return _limit_configs(configs)


def _cfgs_ragged_kda():
    """Generate serving-shaped configs for ragged per-channel-decay KDA.

    The geometry is a GLM-5-Next KDA layer (16 heads, 128-wide keys and values) over a 128-slot recurrent-state
    pool: 128 single-token decode rows, one 2048-token prefill row, and 120 decode rows batched with a 1928-token
    prefill row (2048 tokens in both configs that carry a prefill row).
    """
    geometry = {"num_heads": 16, "head_dim": 128, "num_slots": 128}
    configs = [
        {"decode_rows": 128, "prefill_tokens": 0, **geometry},
        {"decode_rows": 0, "prefill_tokens": 2048, **geometry},
        {"decode_rows": 120, "prefill_tokens": 1928, **geometry},
    ]
    return _limit_configs(configs)


def _cfgs_ragged_kda_decode():
    """Generate serving-shaped configs for the per-row KDA decode step.

    The geometry is a GLM-5-Next KDA layer at tensor parallel 4 (16 heads, 128-wide keys and values): 128
    single-token rows over a 128-slot bf16 recurrent-state pool, once in the identity slot layout (row ``r`` owns
    slot ``r``; the TPU kernel updates those slots in place) and once with explicit, shuffled slots (gather and
    scatter around the kernel).
    """
    geometry = {"num_rows": 128, "num_heads": 16, "head_dim": 128, "num_slots": 128}
    configs = [
        {"identity_slots": True, **geometry},
        {"identity_slots": False, **geometry},
    ]
    return _limit_configs(configs)


def _rand_inputs(config: dict[str, Any], *shapes: tuple[int, ...], dtype: jnp.dtype | None = None):
    """Generate a list of random normal tensors with the given shapes.

    Args:
        config: Benchmark config dict; ``seed`` is read if present.
        *shapes: One shape tuple per desired output tensor.
        dtype: Element type; falls back to ``_default_dtype()``.

    Returns:
        List of JAX arrays, one per shape.
    """
    key = jax.random.PRNGKey(config.get("seed", 0))
    dtype = _default_dtype() if dtype is None else _as_jax_dtype(dtype)
    keys = jax.random.split(key, len(shapes))
    return [jax.random.normal(k, shape, dtype=dtype) for k, shape in zip(keys, shapes, strict=True)]


def _gen_mha_inputs(config: dict[str, Any]):
    """Generate random q, k, v tensors and attention flags for MHA benchmarks."""
    batch = config["batch"]
    seq = config["seq"]
    qh = config["qheads"]
    kvh = config.get("kvheads", qh)
    dim = config["dim"]
    dtype = config.get("dtype", _default_dtype())
    q, k, v = _rand_inputs(config, (batch, seq, qh, dim), (batch, seq, kvh, dim), (batch, seq, kvh, dim), dtype=dtype)
    return q, k, v, config["causal"], config["sliding"]


def _gen_blocksparse_inputs(config: dict[str, Any]):
    """Generate random inputs for block-sparse attention (heads-first layout)."""
    batch = config["batch"]
    seq = config["seq"]
    qh = config["qheads"]
    kvh = config.get("kvheads", qh)
    dim = config["dim"]
    dtype = config.get("dtype", _default_dtype())
    q, k, v = _rand_inputs(
        config,
        (batch, qh, seq, dim),
        (batch, kvh, seq, dim),
        (batch, kvh, seq, dim),
        dtype=dtype,
    )
    return q, k, v, config["causal"], config["sliding"]


def _gen_native_sparse_inputs(config: dict[str, Any]):
    """Generate random q, k, v tensors and block_counts for native sparse attention."""
    batch = config["batch"]
    seq = config["seq"]
    qh = config["qheads"]
    kvh = config.get("kvheads", qh)
    dim = config["dim"]
    block_size = config.get("block_size", 64)
    num_selected = min(config.get("block_counts", 16), (seq + block_size - 1) // block_size)
    dtype = config.get("dtype", _default_dtype())
    q, k, v = _rand_inputs(config, (batch, seq, qh, dim), (batch, seq, kvh, dim), (batch, seq, kvh, dim), dtype=dtype)
    num_blocks = (seq + block_size - 1) // block_size
    key = jax.random.PRNGKey(config.get("seed", 0) ^ 0x5A5A)
    block_indices = jax.random.randint(
        key,
        (batch, seq, kvh, num_selected),
        minval=0,
        maxval=num_blocks,
        dtype=jnp.int32,
    )
    block_counts = jnp.full((batch, seq, kvh), num_selected, dtype=jnp.int32)
    return q, k, v, block_indices, block_counts


def _gen_apply_native_sparse_inputs(config: dict[str, Any]):
    """Generate inputs for apply-native-sparse attention including block indices."""
    batch = config["batch"]
    seq = config["seq"]
    qh = config["qheads"]
    kvh = config.get("kvheads", qh)
    dim = config["dim"]
    block_size = config.get("block_size", 16)
    num_selected = config.get("num_selected_blocks", 4)
    dtype = _as_jax_dtype(config.get("dtype", _default_dtype()))
    q, k, v = _rand_inputs(config, (batch, seq, qh, dim), (batch, seq, kvh, dim), (batch, seq, kvh, dim), dtype=dtype)
    num_blocks = (seq + block_size - 1) // block_size
    key = jax.random.PRNGKey(config.get("seed", 0) ^ 0xA5A5)
    block_indices = jax.random.randint(
        key,
        (batch, seq, kvh, num_selected),
        minval=0,
        maxval=num_blocks,
        dtype=jnp.int32,
    )
    block_counts = jnp.full((batch, seq, kvh), num_selected, dtype=jnp.int32)
    return q, k, v, block_indices, block_counts, block_size


def _gen_decode_attention_inputs(config: dict[str, Any]):
    """Generate query, paged KV buffers, token map, and seq lengths for decode attention."""
    batch = config["batch"]
    heads = config["qheads"]
    kvh = config.get("kvheads", heads)
    dim = config["dim"]
    page_size = config.get("page_size", 4)
    max_pages = config.get("max_pages", 8)
    total_tokens = page_size * max_pages
    dtype = _as_jax_dtype(config.get("dtype", _default_dtype()))
    q, k_buf, v_buf = _rand_inputs(
        config,
        (batch, heads, dim),
        (total_tokens, kvh, dim),
        (total_tokens, kvh, dim),
        dtype=dtype,
    )
    req_to_tokens = jnp.tile(jnp.arange(max_pages, dtype=jnp.int32)[None, :], (batch, 1))
    seq_lens = jnp.full((batch,), total_tokens, dtype=jnp.int32)
    return q, k_buf, v_buf, req_to_tokens, seq_lens


def _gen_ragged_decode_inputs(config: dict[str, Any]):
    """Generate query, KV tensors, and sequence start/end for ragged decode attention."""
    batch = config["batch"]
    seq = config["seq"]
    heads = config["qheads"]
    kvh = config.get("kvheads", heads)
    dim = config["dim"]
    dtype = config.get("dtype", _default_dtype())
    q, k, v = _rand_inputs(config, (batch, heads, dim), (batch, seq, kvh, dim), (batch, seq, kvh, dim), dtype=dtype)
    seq_start = jnp.zeros((batch,), dtype=jnp.int32)
    seq_end = jnp.full((batch,), seq, dtype=jnp.int32)
    return q, k, v, seq_start, seq_end


def _gen_page_attention_inputs(config: dict[str, Any]):
    """Generate query, paged KV caches, context lengths, and block tables for page attention."""
    num_seqs = config["batch"]
    heads = config["qheads"]
    kvh = config.get("kvheads", heads)
    dim = config["dim"]
    block_size = config.get("block_size", 16)
    pages_per_seq = config.get("pages_per_seq", 4)
    num_blocks = num_seqs * pages_per_seq
    dtype = config.get("dtype", _default_dtype())
    query = jax.random.normal(jax.random.PRNGKey(config.get("seed", 0)), (num_seqs, heads, dim), dtype=dtype)
    key_cache = jax.random.normal(
        jax.random.PRNGKey(config.get("seed", 1)), (num_blocks, kvh, block_size, dim), dtype=dtype
    )
    value_cache = jax.random.normal(
        jax.random.PRNGKey(config.get("seed", 2)), (num_blocks, kvh, block_size, dim), dtype=dtype
    )
    context_lens = jnp.full((num_seqs,), block_size * pages_per_seq, dtype=jnp.int32)
    block_tables = jnp.arange(num_blocks, dtype=jnp.int32).reshape(num_seqs, pages_per_seq)
    return query, key_cache, value_cache, context_lens, block_tables


def _gen_prefill_page_attention_inputs(config: dict[str, Any]):
    """Generate query chunk, paged KV caches, context length, and page indices for prefill page attention."""
    chunk_size = config.get("chunk_size", 128)
    heads = config["qheads"]
    kvh = config.get("kvheads", heads)
    dim = config["dim"]
    page_size = config.get("page_size", 16)
    total_pages = config.get("total_pages", 8)
    dtype = config.get("dtype", _default_dtype())
    query = jax.random.normal(jax.random.PRNGKey(config.get("seed", 0)), (chunk_size, heads, dim), dtype=dtype)
    key_cache = jax.random.normal(
        jax.random.PRNGKey(config.get("seed", 1)), (kvh, total_pages, page_size, dim), dtype=dtype
    )
    value_cache = jax.random.normal(
        jax.random.PRNGKey(config.get("seed", 2)), (kvh, total_pages, page_size, dim), dtype=dtype
    )
    context_len = jnp.array([total_pages * page_size], dtype=jnp.int32)
    page_indices = jnp.arange(total_pages, dtype=jnp.int32)
    return query, key_cache, value_cache, context_len, page_indices


def _gen_chunked_prefill_inputs(config: dict[str, Any]):
    """Generate q/k/v, paged KV caches, KV lengths, block tables, and query offsets for chunked prefill."""
    num_seqs = config.get("num_seqs", 2)
    q_len = config.get("q_len", 8)
    heads = config["qheads"]
    kvh = config.get("kvheads", heads)
    dim = config["dim"]
    block_size = config.get("block_size", 16)
    pages_per_seq = config.get("pages_per_seq", 2)
    num_blocks = num_seqs * pages_per_seq
    total_tokens = num_seqs * q_len
    dtype = config.get("dtype", _default_dtype())
    q, k, v = _rand_inputs(
        config,
        (total_tokens, heads, dim),
        (total_tokens, kvh, dim),
        (total_tokens, kvh, dim),
        dtype=dtype,
    )
    key_cache = jax.random.normal(
        jax.random.PRNGKey(config.get("seed", 1)), (num_blocks, block_size, kvh, dim), dtype=dtype
    )
    value_cache = jax.random.normal(
        jax.random.PRNGKey(config.get("seed", 2)), (num_blocks, block_size, kvh, dim), dtype=dtype
    )
    kv_lens = jnp.full((num_seqs,), q_len, dtype=jnp.int32)
    block_tables = jnp.arange(num_blocks, dtype=jnp.int32).reshape(num_seqs, pages_per_seq)
    query_start_loc = jnp.arange(0, total_tokens + 1, q_len, dtype=jnp.int32)
    return q, k, v, key_cache, value_cache, kv_lens, block_tables, query_start_loc


def _make_kv_pages(num_pages: int, page_size: int, kv_heads: int, head_dim: int, seed: int, dtype: jnp.dtype):
    """Create interleaved KV page tensor of shape ``(num_pages, page_size, kv_heads*2, head_dim)``."""
    k = jax.random.normal(
        jax.random.PRNGKey(seed), (num_pages, page_size, kv_heads, head_dim), dtype=jnp.float32
    ).astype(dtype)
    v = jax.random.normal(
        jax.random.PRNGKey(seed ^ 0xA5A5), (num_pages, page_size, kv_heads, head_dim), dtype=jnp.float32
    ).astype(dtype)
    kv = jnp.stack([k, v], axis=3).reshape(num_pages, page_size, kv_heads * 2, head_dim)
    return kv


def _gen_rpa_v2_inputs(config: dict[str, Any]):
    """Generate inputs for ragged page attention v2 including KV pages and query offsets."""
    num_seqs = config.get("num_seqs", 2)
    pages_per_seq = config.get("pages_per_seq", 2)
    page_size = config.get("page_size", 8)
    kv_heads = config.get("kvheads", 2)
    q_heads = config.get("qheads", 4)
    head_dim = config.get("dim", 32)
    dtype = config.get("dtype", _default_dtype())
    num_pages = num_seqs * pages_per_seq

    context_lens = jnp.full((num_seqs,), page_size * pages_per_seq, dtype=jnp.int32)
    q_lens = context_lens
    query_start_loc = jnp.concatenate([jnp.array([0], dtype=jnp.int32), jnp.cumsum(q_lens, dtype=jnp.int32)])
    total_tokens = int(query_start_loc[-1])

    queries = jax.random.normal(
        jax.random.PRNGKey(config.get("seed", 0)), (total_tokens, q_heads, head_dim), dtype=jnp.float32
    ).astype(dtype)
    kv_pages = _make_kv_pages(num_pages, page_size, kv_heads, head_dim, seed=1, dtype=dtype)
    block_tables = jnp.arange(num_pages, dtype=jnp.int32).reshape(num_seqs, pages_per_seq)
    softmax_aux = jnp.zeros((q_heads,), dtype=jnp.float32)
    return queries, kv_pages, context_lens, block_tables, query_start_loc, num_seqs, softmax_aux


def _gen_rpa_v3_inputs(config: dict[str, Any]):
    """Generate inputs for ragged page attention v3 using the ``make_dummy_rpa_inputs`` helper."""
    inputs = make_dummy_rpa_inputs(
        rng_seed=config.get("seed", 0),
        num_seqs=config.get("num_seqs", 2),
        pages_per_seq=config.get("pages_per_seq", 2),
        page_size=config.get("page_size", 16),
        num_q_heads=config.get("qheads", 4),
        num_kv_heads=config.get("kvheads", 2),
        head_dim=config.get("dim", 64),
        kv_dtype=config.get("dtype", _default_dtype()),
        total_q=config.get("total_q", 8),
    )
    softmax_aux = jnp.zeros((inputs["queries"].shape[1],), dtype=jnp.float32)
    return (
        inputs["queries"],
        inputs["keys"],
        inputs["values"],
        inputs["kv_cache"],
        inputs["kv_lens"],
        inputs["block_tables"],
        inputs["query_start_loc"],
        inputs["distribution"],
        softmax_aux,
    )


def _make_unified_inputs(config: dict[str, Any]):
    """Generate queries, paged KV caches, lengths, block tables, and query offsets for unified attention."""
    num_seqs = config.get("num_seqs", 2)
    q_heads = config.get("qheads", 4)
    kv_heads = config.get("kvheads", 2)
    head_dim = config.get("dim", 64)
    block_size = config.get("block_size", 16)
    kv_lens = config.get("kv_lens", [16, 12])
    if len(kv_lens) != num_seqs:
        kv_lens = [kv_lens[0]] * num_seqs
    q_lens = config.get("q_lens", kv_lens)
    max_kv = max(kv_lens)
    max_blocks = (max_kv + block_size - 1) // block_size
    num_blocks = num_seqs * max_blocks

    block_tables = jnp.arange(num_blocks, dtype=jnp.int32).reshape(num_seqs, max_blocks)
    kv_lens_arr = jnp.array(kv_lens, dtype=jnp.int32)
    query_start = [0]
    for q in q_lens:
        query_start.append(query_start[-1] + int(q))
    query_start_loc = jnp.array(query_start, dtype=jnp.int32)
    total_tokens = int(query_start_loc[-1])

    dtype = config.get("dtype", _default_dtype())
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2, k3 = jax.random.split(key, 3)
    queries = jax.random.normal(k1, (total_tokens, q_heads, head_dim), dtype=jnp.float32).astype(dtype)
    key_cache = jax.random.normal(k2, (num_blocks, block_size, kv_heads, head_dim), dtype=jnp.float32).astype(dtype)
    value_cache = jax.random.normal(k3, (num_blocks, block_size, kv_heads, head_dim), dtype=jnp.float32).astype(dtype)
    return queries, key_cache, value_cache, kv_lens_arr, block_tables, query_start_loc


def _gen_grouped_matmul_inputs(config: dict[str, Any]):
    """Generate LHS, RHS, and group_sizes tensors for grouped matmul."""
    groups = config.get("groups", 4)
    m_per = config.get("m_per_group", 32)
    k = config.get("k", 64)
    n = config.get("n", 64)
    dtype = config.get("dtype", _default_dtype())
    m = groups * m_per
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2 = jax.random.split(key, 2)
    lhs = jax.random.normal(k1, (m, k), dtype=dtype)
    rhs = jax.random.normal(k2, (groups, k, n), dtype=dtype)
    group_sizes = jnp.full((groups,), m_per, dtype=jnp.int32)
    return lhs, rhs, group_sizes


def _gen_quantized_matmul_inputs(config: dict[str, Any]):
    """Generate activation, quantized weight, scales, biases, and mode for quantized matmul."""
    m = config.get("m", 64)
    k = config.get("k", 64)
    n = config.get("n", 64)
    mode = config.get("mode", "affine")
    dtype = _as_jax_dtype(config.get("dtype", _default_dtype()))
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2 = jax.random.split(key, 2)
    x = jax.random.normal(k1, (m, k), dtype=dtype)
    w = jax.random.normal(k2, (n, k), dtype=dtype)
    packed = prepack_quantized_weights(w, mode=mode)
    if mode == "affine":
        w_q, scales, biases = packed
    else:
        w_q, scales = packed
        biases = None
    return x, w_q, scales, biases, mode


def _gen_rwkv4_inputs(config: dict[str, Any]):
    """Generate w, u, k, v tensors for RWKV-4 WKV recurrence."""
    batch = config.get("batch", 2)
    seq = config.get("seq", 128)
    chans = config.get("chans", 256)
    dtype = config.get("dtype", _default_dtype())
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2, k3, k4 = jax.random.split(key, 4)
    w = jax.random.normal(k1, (chans,), dtype=jnp.float32).astype(dtype)
    u = jax.random.normal(k2, (chans,), dtype=jnp.float32).astype(dtype)
    k = jax.random.normal(k3, (batch, seq, chans), dtype=dtype)
    v = jax.random.normal(k4, (batch, seq, chans), dtype=dtype)
    return w, u, k, v


def _gen_rwkv6_inputs(config: dict[str, Any]):
    """Generate r, k, v, w, u tensors for RWKV-6 recurrence."""
    batch = config.get("batch", 2)
    seq = config.get("seq", 128)
    heads = config.get("heads", 4)
    dim = config.get("dim", 64)
    vdim = config.get("vdim", dim)
    dtype = config.get("dtype", _default_dtype())
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    r = jax.random.normal(k1, (batch, seq, heads, dim), dtype=dtype)
    k = jax.random.normal(k2, (batch, seq, heads, dim), dtype=dtype)
    v = jax.random.normal(k3, (batch, seq, heads, vdim), dtype=dtype)
    w = jax.random.normal(k4, (batch, seq, heads, dim), dtype=dtype)
    u = jax.random.normal(k5, (heads, dim), dtype=dtype)
    return r, k, v, w, u


def _gen_rwkv7_inputs(config: dict[str, Any]):
    """Generate r, w, k, v, a, b tensors for RWKV-7 recurrence."""
    batch = config.get("batch", 2)
    seq = config.get("seq", 128)
    heads = config.get("heads", 4)
    dim = config.get("dim", 64)
    vdim = config.get("vdim", dim)
    dtype = config.get("dtype", _default_dtype())
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    r = jax.random.normal(k1, (batch, seq, heads, dim), dtype=dtype)
    w = jax.random.normal(k2, (batch, seq, heads, dim), dtype=dtype)
    k = jax.random.normal(k3, (batch, seq, heads, dim), dtype=dtype)
    v = jax.random.normal(k4, (batch, seq, heads, vdim), dtype=dtype)
    a = jax.random.normal(k5, (batch, seq, heads, dim), dtype=dtype)
    b = jax.random.normal(k6, (batch, seq, heads, dim), dtype=dtype)
    return r, w, k, v, a, b


def _gen_rwkv7_mul_inputs(config: dict[str, Any]):
    """Generate r, w, k, v, kk, a tensors for RWKV-7 multiplicative recurrence."""
    batch = config.get("batch", 2)
    seq = config.get("seq", 128)
    heads = config.get("heads", 4)
    dim = config.get("dim", 64)
    vdim = config.get("vdim", dim)
    dtype = config.get("dtype", _default_dtype())
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    r = jax.random.normal(k1, (batch, seq, heads, dim), dtype=dtype)
    w = jax.random.normal(k2, (batch, seq, heads, dim), dtype=dtype)
    k = jax.random.normal(k3, (batch, seq, heads, dim), dtype=dtype)
    v = jax.random.normal(k4, (batch, seq, heads, vdim), dtype=dtype)
    kk = jax.random.normal(k5, (batch, seq, heads, dim), dtype=dtype)
    a = jax.random.normal(k6, (batch, seq, heads, dim), dtype=dtype)
    return r, w, k, v, kk, a


def _gen_state_space_v1_inputs(config: dict[str, Any]):
    """Generate hidden, A, B, C, D, dt tensors for state-space model v1."""
    batch = config.get("batch", 2)
    seq = config.get("seq", 128)
    inter = config.get("intermediate_size", 64)
    ssm = config.get("ssm_state_size", 16)
    dtype = config.get("dtype", _default_dtype())
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    hidden = jax.random.normal(k1, (batch, seq, inter), dtype=dtype)
    A = jax.random.normal(k2, (inter, ssm), dtype=jnp.float32).astype(dtype)
    B = jax.random.normal(k3, (batch, seq, ssm), dtype=dtype)
    C = jax.random.normal(k4, (batch, seq, ssm), dtype=dtype)
    D = jax.random.normal(k5, (inter,), dtype=jnp.float32).astype(dtype)
    dt = jax.random.normal(k6, (batch, seq, inter), dtype=dtype)
    return hidden, A, B, C, D, dt


def _gen_state_space_v2_inputs(config: dict[str, Any]):
    """Generate x, A, B, C, D, dt tensors for state-space model v2."""
    batch = config.get("batch", 2)
    seq = config.get("seq", 128)
    heads = config.get("heads", 4)
    dim = config.get("dim", 32)
    ssm = config.get("ssm_state_size", 16)
    n_groups = config.get("n_groups", 1)
    dtype = config.get("dtype", _default_dtype())
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    x = jax.random.normal(k1, (batch, seq, heads, dim), dtype=dtype)
    A = jax.random.normal(k2, (heads,), dtype=jnp.float32).astype(dtype)
    B = jax.random.normal(k3, (batch, seq, n_groups, ssm), dtype=dtype)
    C = jax.random.normal(k4, (batch, seq, n_groups, ssm), dtype=dtype)
    D = jax.random.normal(k5, (heads,), dtype=jnp.float32).astype(dtype)
    dt = jax.random.normal(jax.random.PRNGKey(config.get("seed", 6)), (batch, seq, heads), dtype=dtype)
    return x, A, B, C, D, dt


def _gen_deepseek_inputs(config: dict[str, Any]):
    """Generate query, compressed KV, MLA projections, and indexer tensors."""
    batch = config.get("batch", 1)
    seq = config.get("seq", 128)
    qheads = config.get("qheads", 4)
    kvheads = config.get("kvheads", qheads)
    dim = config.get("dim", 64)
    latent = config.get("latent", 128)
    index_heads = config.get("index_heads", 2)
    index_dim = config.get("index_dim", 64)
    index_topk = min(config.get("index_topk", 64), seq)
    causal = config.get("causal", True)
    dtype = config.get("dtype", _default_dtype())
    key = jax.random.PRNGKey(config.get("seed", 0))
    keys = jax.random.split(key, 7)
    query = jax.random.normal(keys[0], (batch, seq, qheads, dim), dtype=dtype)
    key_value = jax.random.normal(keys[1], (batch, seq, latent), dtype=dtype)
    w_kc = jax.random.normal(keys[2], (latent, kvheads, dim), dtype=dtype)
    w_vc = jax.random.normal(keys[3], (latent, kvheads, dim), dtype=dtype)
    query_index = jax.random.normal(keys[4], (batch, seq, index_heads, index_dim), dtype=dtype)
    key_index = jax.random.normal(keys[5], (batch, seq, index_dim), dtype=dtype)
    index_weights = jax.random.normal(keys[6], (batch, seq, index_heads), dtype=dtype)
    return query, key_value, w_kc, w_vc, query_index, key_index, index_weights, index_topk, causal


def _gen_flash_mla_inputs(config: dict[str, Any]):
    """Generate query, compressed KV, and MLA projection tensors."""
    batch = config.get("batch", 1)
    seq = config.get("seq", 128)
    qheads = config.get("qheads", 4)
    kvheads = config.get("kvheads", qheads)
    dim = config.get("dim", 64)
    latent = config.get("latent", 128)
    causal = config.get("causal", False)
    sliding = config.get("sliding", None)
    dtype = config.get("dtype", _default_dtype())
    query, key_value, w_kc, w_vc = _rand_inputs(
        config,
        (batch, seq, qheads, dim),
        (batch, seq, latent),
        (latent, kvheads, dim),
        (latent, kvheads, dim),
        dtype=dtype,
    )
    return query, key_value, w_kc, w_vc, causal, sliding


def _gen_mla_ragged_inputs(config: dict[str, Any]):
    """Generate packed MLA ragged paged-attention tensors."""
    num_seqs = config.get("num_seqs", 2)
    pages_per_seq = config.get("pages_per_seq", 2)
    page_size = config.get("page_size", 4)
    qheads = config.get("qheads", 2)
    nope_dim = config.get("nope_dim", 32)
    pe_dim = config.get("pe_dim", 16)
    total_tokens = num_seqs * page_size
    num_pages = num_seqs * pages_per_seq
    page_size_per_pack = max(page_size // 2, 1)
    kv_packing = 2
    cache_dim = 256
    dtype = config.get("dtype", _default_dtype())
    key = jax.random.PRNGKey(config.get("seed", 0))
    keys = jax.random.split(key, 5)
    queries_nope = jax.random.normal(keys[0], (total_tokens, qheads, nope_dim), dtype=dtype)
    queries_pe = jax.random.normal(keys[1], (total_tokens, qheads, pe_dim), dtype=dtype)
    keys_values = jax.random.normal(keys[2], (total_tokens, nope_dim), dtype=dtype)
    keys_pe = jax.random.normal(keys[3], (total_tokens, pe_dim), dtype=dtype)
    kv_cache = jax.random.normal(keys[4], (num_pages, page_size_per_pack, kv_packing, cache_dim), dtype=dtype)
    kv_lens = jnp.full((num_seqs,), page_size * pages_per_seq, dtype=jnp.int32)
    block_tables = jnp.arange(num_pages, dtype=jnp.int32)
    query_start_loc = jnp.arange(0, total_tokens + 1, page_size, dtype=jnp.int32)
    distribution = jnp.array([0, 0, num_seqs], dtype=jnp.int32)
    softmax_scale = 1.0 / math.sqrt(nope_dim + pe_dim)
    sliding_window = min(page_size * pages_per_seq, 64)
    logits_soft_cap = 8.0
    return (
        queries_nope,
        queries_pe,
        keys_values,
        keys_pe,
        kv_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        softmax_scale,
        sliding_window,
        logits_soft_cap,
    )


def _gen_rpa_v2_turboquant_inputs(config: dict[str, Any]):
    """Generate read-only TurboQuant RPA v2 inputs."""
    num_seqs = config.get("num_seqs", 2)
    pages_per_seq = config.get("pages_per_seq", 2)
    page_size = config.get("page_size", 4)
    qheads = config.get("qheads", 2)
    kvheads = config.get("kvheads", 1)
    dim = config.get("dim", 16)
    qjl_dim = config.get("qjl_dim", 16)
    num_pages = num_seqs * pages_per_seq
    total_tokens = num_seqs * max(page_size // 2, 1)
    packed_idx_dim = dim // 2
    packed_sign_dim = max(qjl_dim // 8, 1)
    dtype = config.get("dtype", _default_dtype())
    key = jax.random.PRNGKey(config.get("seed", 0))
    keys = jax.random.split(key, 6)
    queries = jax.random.normal(keys[0], (total_tokens, qheads, dim), dtype=dtype)
    key_indices = jax.random.randint(keys[1], (num_pages, page_size, kvheads, packed_idx_dim), 0, 256, dtype=jnp.uint8)
    key_signs = jax.random.randint(keys[2], (num_pages, page_size, kvheads, packed_sign_dim), 0, 256, dtype=jnp.uint8)
    value_indices = jax.random.randint(keys[3], (num_pages, page_size, kvheads, packed_idx_dim), 0, 256, dtype=jnp.uint8)
    key_norms = jnp.abs(jax.random.normal(keys[4], (num_pages, page_size, kvheads, 2), dtype=jnp.float32)).astype(dtype)
    key_norms = key_norms + jnp.asarray(0.1, dtype=dtype)
    value_norms = jnp.abs(jax.random.normal(keys[5], (num_pages, page_size, kvheads), dtype=jnp.float32)).astype(dtype)
    value_norms = value_norms + jnp.asarray(0.1, dtype=dtype)
    context_lens = jnp.full((num_seqs,), page_size * pages_per_seq, dtype=jnp.int32)
    block_tables = jnp.arange(num_pages, dtype=jnp.int32).reshape(num_seqs, pages_per_seq)
    tokens_per_seq = total_tokens // num_seqs
    query_start_loc = jnp.arange(0, total_tokens + 1, tokens_per_seq, dtype=jnp.int32)
    rotation = jnp.eye(dim, dtype=jnp.float32)
    qjl_projection = jax.random.normal(keys[0], (qjl_dim, dim), dtype=jnp.float32)
    key_codebook = jnp.linspace(-0.25, 0.25, 16, dtype=jnp.float32)
    value_codebook = jnp.linspace(-0.2, 0.2, 16, dtype=jnp.float32)
    softmax_aux = jnp.zeros((qheads,), dtype=jnp.float32)
    return (
        queries,
        key_indices,
        key_signs,
        key_norms,
        value_indices,
        value_norms,
        context_lens,
        block_tables,
        query_start_loc,
        jnp.array([num_seqs], dtype=jnp.int32),
        rotation,
        qjl_projection,
        key_codebook,
        value_codebook,
        softmax_aux,
        qjl_dim,
    )


def _gen_rpa_v3_turboquant_inputs(config: dict[str, Any]):
    """Generate fused-update TurboQuant RPA v3 inputs."""
    (
        queries,
        key_indices,
        key_signs,
        key_norms,
        value_indices,
        value_norms,
        context_lens,
        block_tables_matrix,
        query_start_loc,
        _num_seqs,
        rotation,
        qjl_projection,
        key_codebook,
        value_codebook,
        softmax_aux,
        qjl_dim,
    ) = _gen_rpa_v2_turboquant_inputs(config)
    kvheads = config.get("kvheads", 1)
    dim = config.get("dim", 16)
    dtype = config.get("dtype", _default_dtype())
    total_tokens = queries.shape[0]
    keys, values = _rand_inputs(config, (total_tokens, kvheads, dim), (total_tokens, kvheads, dim), dtype=dtype)
    distribution = jnp.array([0, 0, context_lens.shape[0]], dtype=jnp.int32)
    return (
        queries,
        keys,
        values,
        key_indices,
        key_signs,
        key_norms,
        value_indices,
        value_norms,
        context_lens,
        block_tables_matrix.reshape(-1),
        query_start_loc,
        distribution,
        rotation,
        qjl_projection,
        key_codebook,
        value_codebook,
        softmax_aux,
        qjl_dim,
    )


def _gen_ragged_gdr_inputs(config: dict[str, Any]):
    """Generate flat ragged gated-delta-rule inputs."""
    num_requests = config.get("num_requests", 2)
    tokens_per_request = config.get("tokens_per_request", 1)
    heads = config.get("heads", 2)
    dim = config.get("dim", 16)
    total_tokens = num_requests * tokens_per_request
    num_slots = num_requests + 2
    dtype = config.get("dtype", _default_dtype())
    key = jax.random.PRNGKey(config.get("seed", 0))
    keys = jax.random.split(key, 6)
    query = jax.random.normal(keys[0], (total_tokens, heads, dim), dtype=dtype)
    key_tensor = jax.random.normal(keys[1], (total_tokens, heads, dim), dtype=dtype)
    value = jax.random.normal(keys[2], (total_tokens, heads, dim), dtype=dtype)
    beta = jax.random.uniform(keys[3], (total_tokens, heads), minval=0.05, maxval=0.95, dtype=jnp.float32).astype(dtype)
    decay = (jax.random.normal(keys[4], (total_tokens, heads), dtype=jnp.float32) * 0.05 - 0.5).astype(dtype)
    recurrent_state = (jax.random.normal(keys[5], (num_slots, heads, dim, dim), dtype=jnp.float32) * 0.1).astype(
        jnp.float32
    )
    query_start_loc = jnp.arange(0, total_tokens + 1, tokens_per_request, dtype=jnp.int32)
    state_indices = jnp.arange(num_requests, dtype=jnp.int32)
    chunk_size = max(1, min(tokens_per_request, 64))
    use_qk_l2norm = True
    return (
        query,
        key_tensor,
        value,
        beta,
        decay,
        recurrent_state,
        query_start_loc,
        state_indices,
        chunk_size,
        use_qk_l2norm,
    )


def _gen_gdr_high_padding_inputs(config: dict[str, Any]):
    """Generate dense GDR inputs with a long padding tail marked by ``seg_ids=-1``."""
    batch = config.get("batch", 1)
    seq = config.get("seq", 16384)
    valid = config.get("valid", 128)
    heads = config.get("heads", 1)
    dim = config.get("dim", 8)
    dtype = _as_jax_dtype(config.get("dtype", _default_dtype()))
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    q = jax.random.normal(k1, (batch, seq, heads, dim), dtype=dtype)
    k = jax.random.normal(k2, (batch, seq, heads, dim), dtype=dtype)
    v = jax.random.normal(k3, (batch, seq, heads, dim), dtype=dtype)
    beta = jax.nn.sigmoid(jax.random.normal(k4, (batch, seq, heads), dtype=jnp.float32)).astype(dtype)
    decay = (jax.random.normal(k5, (batch, seq, heads), dtype=jnp.float32) * -0.01).astype(dtype)
    seg_ids = jnp.concatenate(
        [
            jnp.zeros((batch, valid), dtype=jnp.int32),
            -jnp.ones((batch, seq - valid), dtype=jnp.int32),
        ],
        axis=1,
    )
    chunk_size = int(config.get("chunk_size", 256))
    use_chunked = True
    return q, k, v, beta, decay, seg_ids, chunk_size, use_chunked


def _gen_gdr_decode_fused_inputs(config: dict[str, Any]):
    """Generate single-step GDR decode inputs plus surrounding-work operands."""
    batch = config.get("batch", 1)
    heads = config.get("heads", 16)
    dim = config.get("dim", 128)
    dtype = _as_jax_dtype(config.get("dtype", _default_dtype()))
    key = jax.random.PRNGKey(config.get("seed", 0))
    keys = jax.random.split(key, 7)
    q = jax.random.normal(keys[0], (batch, 1, heads, dim), dtype=dtype)
    k = jax.random.normal(keys[1], (batch, 1, heads, dim), dtype=dtype)
    v = jax.random.normal(keys[2], (batch, 1, heads, dim), dtype=dtype)
    beta_logits = jax.random.normal(keys[3], (batch, 1, heads), dtype=dtype)
    decay_raw = jax.random.normal(keys[4], (batch, 1, heads), dtype=dtype)
    state = (jax.random.normal(keys[5], (batch, heads, dim, dim), dtype=jnp.float32) * 0.01).astype(dtype)
    gate = jax.random.normal(keys[6], (batch, 1, heads, dim), dtype=dtype)
    return q, k, v, beta_logits, decay_raw, state, gate


def _gen_ragged_gdr_decode_fused_inputs(config: dict[str, Any]):
    """Generate ragged decode inputs plus surrounding-work operands."""
    num_tokens = config.get("num_tokens", 64)
    heads = config.get("heads", 16)
    dim = config.get("dim", 128)
    dtype = _as_jax_dtype(config.get("dtype", _default_dtype()))
    key = jax.random.PRNGKey(config.get("seed", 0))
    keys = jax.random.split(key, 7)
    q = jax.random.normal(keys[0], (num_tokens, heads, dim), dtype=dtype)
    k = jax.random.normal(keys[1], (num_tokens, heads, dim), dtype=dtype)
    v = jax.random.normal(keys[2], (num_tokens, heads, dim), dtype=dtype)
    beta_logits = jax.random.normal(keys[3], (num_tokens, heads), dtype=dtype)
    decay_raw = jax.random.normal(keys[4], (num_tokens, heads), dtype=dtype)
    recurrent_state = (jax.random.normal(keys[5], (num_tokens, heads, dim, dim), dtype=jnp.float32) * 0.01).astype(dtype)
    gate = jax.random.normal(keys[6], (num_tokens, heads, dim), dtype=dtype)
    query_start_loc = jnp.arange(num_tokens + 1, dtype=jnp.int32)
    state_indices = jnp.arange(num_tokens, dtype=jnp.int32)
    chunk_size = 1
    use_qk_l2norm = True
    return (
        q,
        k,
        v,
        beta_logits,
        decay_raw,
        recurrent_state,
        query_start_loc,
        state_indices,
        gate,
        chunk_size,
        use_qk_l2norm,
    )


def _gen_collective_inputs(config: dict[str, Any]):
    """Generate inputs for standalone collectives (all_reduce/all_gather/reduce_scatter)."""
    m = config.get("m", 128)
    n = config.get("n", 256)
    dtype = config.get("dtype", _default_dtype())
    (x,) = _rand_inputs(config, (m, n), dtype=dtype)
    return x, "__tp_dummy__"


def _gen_all_to_all_inputs(config: dict[str, Any]):
    """Generate inputs for the dense all-to-all collective."""
    m = config.get("m", 128)
    n = config.get("n", 256)
    dtype = config.get("dtype", _default_dtype())
    (x,) = _rand_inputs(config, (m, n), dtype=dtype)
    return (x,)


def _gen_ragged_gather_inputs(config: dict[str, Any]):
    """Generate inputs for the ragged row-gather."""
    m = config.get("m", 128)
    n = config.get("n", 256)
    dtype = config.get("dtype", _default_dtype())
    (x,) = _rand_inputs(config, (m, n), dtype=dtype)
    key = jax.random.PRNGKey(config.get("seed", 0) + 7)
    indices = jax.random.randint(key, (2 * m,), 0, m).astype(jnp.int32)
    return x, indices


def _gen_ragged_gather_reduce_inputs(config: dict[str, Any]):
    """Generate inputs for the weighted grouped gather-sum (top-k combine)."""
    m = config.get("m", 128)
    n = config.get("n", 256)
    k = config.get("reduce_group_size", 4)
    dtype = config.get("dtype", _default_dtype())
    (x,) = _rand_inputs(config, (m, n), dtype=dtype)
    key = jax.random.PRNGKey(config.get("seed", 0) + 11)
    k1, k2 = jax.random.split(key)
    indices = jax.random.randint(k1, (m * k,), 0, m).astype(jnp.int32)
    weights = jax.random.uniform(k2, (m * k,), dtype=dtype)
    return x, indices, weights, k


def _gen_all_gather_matmul_inputs(config: dict[str, Any]):
    """Generate inputs for all-gather matmul."""
    m = config.get("m", 128)
    k = config.get("k", 256)
    n = config.get("n", 128)
    dtype = config.get("dtype", _default_dtype())
    x, y = _rand_inputs(config, (m, k), (k, n), dtype=dtype)
    return x, y, "__tp_dummy__"


def _gen_reduce_scatter_matmul_inputs(config: dict[str, Any]):
    """Generate inputs for reduce-scatter matmul."""
    m = config.get("m", 128)
    k = config.get("k", 256)
    n = config.get("n", 128)
    dtype = config.get("dtype", _default_dtype())
    x, y = _rand_inputs(config, (m, k), (n, k), dtype=dtype)
    return x, y, "__tp_dummy__"


def _gen_grouped_matmul_v3_inputs(config: dict[str, Any]):
    """Generate grouped matmul v3 inputs with scale, bias, and residual output."""
    groups = config.get("groups", 2)
    m_per = config.get("m_per_group", 32)
    k = config.get("k", 64)
    n = config.get("n", 64)
    transpose_rhs = config.get("transpose_rhs", False)
    dtype = config.get("dtype", _default_dtype())
    m = groups * m_per
    key = jax.random.PRNGKey(config.get("seed", 0))
    keys = jax.random.split(key, 5)
    lhs = jax.random.normal(keys[0], (m, k), dtype=dtype)
    rhs_kn = jax.random.normal(keys[1], (groups, k, n), dtype=dtype)
    rhs = jnp.swapaxes(rhs_kn, 1, 2) if transpose_rhs else rhs_kn
    group_sizes = jnp.full((groups,), m_per, dtype=jnp.int32)
    rhs_scale = (jax.random.uniform(keys[2], (groups, 4, 1, n), dtype=jnp.float32) * 0.5 + 0.5).astype(dtype)
    rhs_bias = jax.random.normal(keys[3], (groups, 1, n), dtype=dtype) * jnp.asarray(0.05, dtype=dtype)
    existing_out = jax.random.normal(keys[4], (m, n), dtype=dtype) * jnp.asarray(0.05, dtype=dtype)
    return lhs, rhs, group_sizes, existing_out, rhs_scale, rhs_bias, transpose_rhs


def _gen_simple_seq_inputs(config: dict[str, Any]):
    """Generate a single random ``(batch, seq, dim)`` tensor for simple sequence ops."""
    batch = config.get("batch", 2)
    seq = config.get("seq", 128)
    dim = config.get("dim", 256)
    dtype = config.get("dtype", _default_dtype())
    x = jax.random.normal(jax.random.PRNGKey(config.get("seed", 0)), (batch, seq, dim), dtype=dtype)
    return (x,)


def _gen_fused_cross_entropy_inputs(config: dict[str, Any]):
    """Generate logits, integer targets, weights, and reduction mode for CE."""
    batch = config.get("batch", 2)
    seq = config.get("seq", 128)
    vocab = config.get("vocab", 4096)
    dtype = _as_jax_dtype(config.get("dtype", _default_dtype()))
    key = jax.random.PRNGKey(config.get("seed", 0))
    k_logits, k_targets = jax.random.split(key)
    logits = (jax.random.normal(k_logits, (batch, seq, vocab)) * 0.25).astype(dtype)
    targets = jax.random.randint(k_targets, (batch, seq), 0, vocab, dtype=jnp.int32)
    weights = jnp.ones((batch, seq), dtype=jnp.float32)
    return logits, targets, weights, config.get("reduction", "mean")


def _gen_fused_kl_divergence_inputs(config: dict[str, Any]):
    """Generate student logits, teacher logits, weights, reduction, and direction."""
    batch = config.get("batch", 2)
    seq = config.get("seq", 128)
    vocab = config.get("vocab", 4096)
    dtype = _as_jax_dtype(config.get("dtype", _default_dtype()))
    key = jax.random.PRNGKey(config.get("seed", 0))
    k_student, k_teacher = jax.random.split(key)
    student = (jax.random.normal(k_student, (batch, seq, vocab)) * 0.25).astype(dtype)
    teacher = (jax.random.normal(k_teacher, (batch, seq, vocab)) * 0.25).astype(dtype)
    weights = jnp.ones((batch, seq), dtype=jnp.float32)
    return student, teacher, weights, config.get("reduction", "mean"), config.get("direction", "forward")


def _gen_kernel_delta_inputs(config: dict[str, Any]):
    """Generate q, k, v, beta tensors for kernel delta attention."""
    batch = config.get("batch", 2)
    seq = config.get("seq", 128)
    heads = config.get("heads", 4)
    dim = config.get("dim", 64)
    vdim = config.get("vdim", dim)
    dtype = config.get("dtype", _default_dtype())
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2, k3, k4 = jax.random.split(key, 4)
    q = jax.random.normal(k1, (batch, seq, heads, dim), dtype=dtype)
    k = jax.random.normal(k2, (batch, seq, heads, dim), dtype=dtype)
    v = jax.random.normal(k3, (batch, seq, heads, vdim), dtype=dtype)
    beta = jax.random.uniform(k4, (batch, seq, heads), minval=0.0, maxval=1.0, dtype=jnp.float32)
    return q, k, v, beta


def _gen_gdr_inputs(config: dict[str, Any]):
    """Generate q, k, v, beta, decay tensors for gated delta rule."""
    batch = config.get("batch", 2)
    seq = config.get("seq", 128)
    heads = config.get("heads", 4)
    dim = config.get("dim", 64)
    dtype = config.get("dtype", _default_dtype())
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    q = jax.random.normal(k1, (batch, seq, heads, dim), dtype=dtype)
    k = jax.random.normal(k2, (batch, seq, heads, dim), dtype=dtype)
    v = jax.random.normal(k3, (batch, seq, heads, dim), dtype=dtype)
    beta = jax.nn.sigmoid(jax.random.normal(k4, (batch, seq, heads), dtype=jnp.float32))
    decay = jax.random.normal(k5, (batch, seq, heads), dtype=jnp.float32) * -0.01
    return q, k, v, beta, decay


def _gen_lightning_inputs(config: dict[str, Any]):
    """Generate q, k, v, layer_idx, num_layers for lightning attention."""
    q, k, v, _, _ = _gen_mha_inputs(config)
    layer_idx = config.get("layer_idx", 0)
    num_layers = config.get("num_layers", 24)
    return q, k, v, layer_idx, num_layers


def _gen_gla_inputs(config: dict[str, Any]):
    """Generate q, k, v tensors for gated linear attention."""
    q, k, v, _, _ = _gen_mha_inputs(config)
    return q, k, v


def _gen_recurrent_inputs(config: dict[str, Any]):
    """Generate q, k, v tensors for recurrent attention."""
    q, k, v, _, _ = _gen_mha_inputs(config)
    return q, k, v


def _gen_unified_inputs(config: dict[str, Any]):
    """Generate inputs for unified attention (delegates to ``_make_unified_inputs``)."""
    return _make_unified_inputs(config)


def _symmetric_channel_codes(key, k: int, n: int, qmax: float, dtype: jnp.dtype):
    """Quantize a random ``[k, n]`` weight to symmetric per-output-channel codes.

    Args:
        key: PRNG key for the dense weight draw.
        k: Contraction dimension.
        n: Output-channel dimension.
        qmax: Largest code magnitude (127 for int8, 7 for int4).
        dtype: Integer dtype of the returned codes.

    Returns:
        Tuple of ``(codes [k, n], scale [1, n] float32)``.
    """
    w = jax.random.normal(key, (k, n), dtype=jnp.float32)
    absmax = jnp.max(jnp.abs(w), axis=0, keepdims=True)
    scale = jnp.where(absmax == 0, 1.0, absmax / qmax).astype(jnp.float32)
    codes = jnp.clip(jnp.round(w / scale), -qmax, qmax).astype(dtype)
    return codes, scale


def _gen_channelwise_quantized_matmul_inputs(config: dict[str, Any]):
    """Generate activations, integer codes, channel scale, and the static quant flag."""
    m = config.get("m", 32)
    k = config.get("k", 2048)
    n = config.get("n", 4096)
    weight_bits = config.get("weight_bits", 8)
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2 = jax.random.split(key, 2)
    x = jax.random.normal(k1, (m, k), dtype=_default_dtype())
    qmax = 7.0 if weight_bits == 4 else 127.0
    wdtype = jnp.int4 if weight_bits == 4 else jnp.int8
    w_q, scale = _symmetric_channel_codes(k2, k, n, qmax, wdtype)
    return x, w_q, scale, bool(config.get("quantize_activations", False))


def _gen_packed_int4_gemv_inputs(config: dict[str, Any]):
    """Generate activations plus split-K packed int4 weights for the W4A16 gemv."""
    m = config.get("m", 8)
    k = config.get("k", 2048)
    n = config.get("n", 4096)
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2 = jax.random.split(key, 2)
    x = jax.random.normal(k1, (m, k), dtype=_default_dtype())
    codes, scale = _symmetric_channel_codes(k2, k, n, 7.0, jnp.int8)
    return x, pack_int4_split_k(codes), scale


def _gen_w4a4_gemv_inputs(config: dict[str, Any]):
    """Generate int4 activations plus adjacent-packed int4 weights for the W4A4 gemv."""
    m = config.get("m", 8)
    k = config.get("k", 2048)
    n = config.get("n", 4096)
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2 = jax.random.split(key, 2)
    x = jax.random.normal(k1, (m, k), dtype=jnp.float32)
    x_absmax = jnp.max(jnp.abs(x), axis=1, keepdims=True)
    x_scale = jnp.where(x_absmax == 0, 1.0, x_absmax / 7.0)
    x4 = jnp.clip(jnp.round(x / x_scale), -7, 7).astype(jnp.int4)
    codes, scale = _symmetric_channel_codes(k2, k, n, 7.0, jnp.int8)
    return x4, pack_int4_adjacent(codes), scale


def _gen_grouped_matmul_quant_inputs(config: dict[str, Any]):
    """Generate LHS, signed int8 (or int4) channelwise codes, scales, and group sizes."""
    groups = config.get("groups", 8)
    m_per = config.get("m_per_group", 32)
    k = config.get("k", 512)
    n = config.get("n", 512)
    m = groups * m_per
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2 = jax.random.split(key, 2)
    dtype = _as_jax_dtype(config.get("dtype", _default_dtype()))
    weight_bits = config.get("weight_bits", 8)
    bound = float(2 ** (weight_bits - 1) - 1)
    lhs = jax.random.normal(k1, (m, k), dtype=dtype)
    w = jax.random.normal(k2, (groups, k, n), dtype=jnp.float32)
    absmax = jnp.max(jnp.abs(w), axis=1, keepdims=True)
    scales = jnp.where(absmax == 0, 1.0, absmax / bound).astype(jnp.float32)
    codes = jnp.clip(jnp.round(w / scales), -bound, bound).astype(jnp.int4 if weight_bits == 4 else jnp.int8)
    group_sizes = jnp.full((groups,), m_per, dtype=jnp.int32)
    return lhs, codes, scales, group_sizes


def _gen_grouped_matmul_channelwise_inputs(config: dict[str, Any]):
    """Reuse channelwise weight quantization, appending static activation precision."""
    return (*_gen_grouped_matmul_quant_inputs(config), config["activation_bits"])


def _gen_mhc_coefficients_inputs(config: dict[str, Any]):
    """Generate fp32 projection logits, offsets and the three gate/mixer scales."""
    hc = config["hc_mult"]
    width = hc * (hc + 2)
    key_logits, key_base = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)))
    dtype = _as_jax_dtype(config["dtype"])
    logits = jax.random.normal(key_logits, (config["batch"], config["seq"], width), dtype=dtype)
    base = jax.random.normal(key_base, (width,), dtype=dtype) * 0.1
    scale = jnp.asarray([0.7, 1.3, 1.1], dtype=dtype)
    return logits, base, scale, hc, config["n_iters"], config["eps"]


def _gen_sinkhorn_knopp_inputs(config: dict[str, Any]):
    """Generate positive fp32 matrices; input construction is outside timed projection."""
    shape = (config["batch"], config["seq"], config["streams"], config["streams"])
    matrix = jax.random.uniform(
        jax.random.PRNGKey(config.get("seed", 0)),
        shape,
        dtype=_as_jax_dtype(config["dtype"]),
        minval=0.01,
        maxval=1.0,
    )
    return matrix, config["n_iters"], config["eps"]


def _gen_topk_inputs(config: dict[str, Any]):
    """Generate logits and either static k or traced per-row filter counts (1..k)."""
    rng = np.random.default_rng(config.get("seed", 0))
    operand = jnp.asarray(rng.normal(size=(config["rows"], config["width"])), _as_jax_dtype(config["dtype"]))
    if config["mode"] == "filter":
        per_row_k = jnp.asarray(rng.integers(1, config["k"] + 1, size=(config["rows"],)), jnp.int32)
        return operand, None, config["mode"], per_row_k
    return operand, config["k"], config["mode"], None


def _gen_fused_mlp_inputs(config: dict[str, Any]):
    """Generate activations and dense gate/up/down weights for the fused MLP."""
    m = config.get("m", 32)
    k = config.get("k", 1024)
    i = config.get("i", 2048)
    dtype = _default_dtype()
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x = jax.random.normal(k1, (m, k), dtype=dtype)
    w_gate = jax.random.normal(k2, (k, i), dtype=dtype) * 0.02
    w_up = jax.random.normal(k3, (k, i), dtype=dtype) * 0.02
    w_down = jax.random.normal(k4, (i, k), dtype=dtype) * 0.02
    return x, w_gate, w_up, w_down


def _gen_fused_mlp_bf16_inputs(config: dict[str, Any]):
    """Generate activations, the fused ``[k, 2i]`` gate_up weight, and the down weight."""
    m = config.get("m", 32)
    k = config.get("k", 1024)
    i = config.get("i", 2048)
    dtype = _default_dtype()
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2, k3 = jax.random.split(key, 3)
    x = jax.random.normal(k1, (m, k), dtype=dtype)
    gate_up = jax.random.normal(k2, (k, 2 * i), dtype=dtype) * 0.02
    w_down = jax.random.normal(k3, (i, k), dtype=dtype) * 0.02
    return x, gate_up, w_down


def _gen_fused_mlp_w4a4_inputs(config: dict[str, Any]):
    """Generate int4 activations plus adjacent-packed gate/up/down weights and scales."""
    m = config.get("m", 8)
    k = config.get("k", 1024)
    i = config.get("i", 2048)
    key = jax.random.PRNGKey(config.get("seed", 0))
    kx, kg, ku, kd = jax.random.split(key, 4)
    x = jax.random.normal(kx, (m, k), dtype=jnp.float32)
    x_absmax = jnp.max(jnp.abs(x), axis=1, keepdims=True)
    x_scale = jnp.where(x_absmax == 0, 1.0, x_absmax / 7.0)
    x4 = jnp.clip(jnp.round(x / x_scale), -7, 7).astype(jnp.int4)
    gate_codes, gate_scale = _symmetric_channel_codes(kg, k, i, 7.0, jnp.int8)
    up_codes, up_scale = _symmetric_channel_codes(ku, k, i, 7.0, jnp.int8)
    down_codes, down_scale = _symmetric_channel_codes(kd, i, k, 7.0, jnp.int8)
    return (
        x4,
        pack_int4_adjacent(gate_codes),
        pack_int4_adjacent(up_codes),
        pack_int4_adjacent(down_codes),
        gate_scale,
        up_scale,
        down_scale,
        x_scale,
    )


def _gen_compressed_window_inputs(config: dict[str, Any]):
    """Generate query, shared KV, additive bias, and per-head sinks for compressed-window attention."""
    batch = config.get("batch", 1)
    heads = config.get("heads", 16)
    q_len = config.get("q_len", 1)
    head_dim = config.get("head_dim", 128)
    kv_len = config.get("kv_len", 160)
    dtype = _default_dtype()
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2, k3, k4 = jax.random.split(key, 4)
    query = jax.random.normal(k1, (batch, heads, q_len, head_dim), dtype=dtype)
    kv = jax.random.normal(k2, (batch, kv_len, head_dim), dtype=dtype)
    bias = jax.random.normal(k3, (batch, q_len, kv_len), dtype=jnp.float32) * 0.5
    sinks = jax.random.normal(k4, (heads,), dtype=jnp.float32)
    return query, kv, bias, sinks


def _gen_relative_bias_attention_inputs(config: dict[str, Any]):
    """Generate Q/K/V, low-rank rel_states/rel_proj, and per-token sinks for relative-bias attention."""
    batch = config.get("batch", 1)
    seq_len = config.get("seq_len", 1024)
    num_q_heads = config.get("num_q_heads", 12)
    num_kv_heads = config.get("num_kv_heads", 4)
    head_dim = config.get("head_dim", 128)
    d_rel = config.get("d_rel", 16)
    rel_extent = config.get("rel_extent", 1024)
    sliding_window = config.get("sliding_window", None)
    dtype = _default_dtype()
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    query = jax.random.normal(k1, (batch, seq_len, num_q_heads, head_dim), dtype=dtype)
    k = jax.random.normal(k2, (batch, seq_len, num_kv_heads, head_dim), dtype=dtype)
    v = jax.random.normal(k3, (batch, seq_len, num_kv_heads, head_dim), dtype=dtype)
    rel_states = jax.random.normal(k4, (batch, seq_len, num_q_heads, d_rel), dtype=dtype) * 0.25
    rel_proj = jax.random.normal(k5, (d_rel, rel_extent), dtype=dtype) * 0.25
    sinks = jax.random.normal(k6, (batch, seq_len, num_q_heads), dtype=jnp.float32) * 0.1
    return query, k, v, rel_states, rel_proj, sinks, sliding_window


def _gen_relative_bias_rpa_inputs(config: dict[str, Any]):
    """Generate ragged paged inputs + relative-bias tensors + per-token sinks."""
    dtype = config.get("dtype", _default_dtype())
    inputs = make_dummy_rpa_inputs(
        rng_seed=config.get("seed", 0),
        num_seqs=config.get("num_seqs", 4),
        pages_per_seq=config.get("pages_per_seq", 32),
        page_size=config.get("page_size", 16),
        num_q_heads=config.get("qheads", 12),
        num_kv_heads=config.get("kvheads", 2),
        head_dim=config.get("dim", 128),
        kv_dtype=dtype,
        total_q=config.get("total_q", 8),
    )
    total_q, num_q_heads = inputs["queries"].shape[:2]
    d_rel = config.get("d_rel", 16)
    rel_extent = config.get("rel_extent", 1024)
    sliding_window = config.get("sliding_window", None)
    key = jax.random.PRNGKey(config.get("seed", 0) + 17)
    k1, k2, k3 = jax.random.split(key, 3)
    rel_states = jax.random.normal(k1, (total_q, num_q_heads, d_rel), dtype=dtype) * 0.25
    rel_proj = jax.random.normal(k2, (d_rel, rel_extent), dtype=dtype) * 0.25
    softmax_aux = jax.random.normal(k3, (total_q, num_q_heads), dtype=jnp.float32) * 0.1
    return (
        inputs["queries"],
        inputs["keys"],
        inputs["values"],
        inputs["kv_cache"],
        inputs["kv_lens"],
        inputs["block_tables"],
        inputs["query_start_loc"],
        inputs["distribution"],
        rel_states,
        rel_proj,
        softmax_aux,
        sliding_window,
    )


def _gen_fused_conv_decode_inputs(config: dict[str, Any]):
    """Generate conv state, new tokens, depthwise kernel, and the static window width."""
    slots = config.get("slots", 8)
    dim = config.get("dim", 1024)
    d_conv = config.get("d_conv", 4)
    dtype = _default_dtype()
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2, k3 = jax.random.split(key, 3)
    conv_state = jax.random.normal(k1, (slots, dim, d_conv), dtype=dtype)
    new_tokens = jax.random.normal(k2, (slots, dim), dtype=dtype)
    kernel = jax.random.normal(k3, (dim, d_conv), dtype=dtype) * 0.25
    return conv_state, new_tokens, kernel, d_conv


def _gen_ragged_causal_conv1d_inputs(config: dict[str, Any]):
    """Generate a decode-only ragged batch for the stateful causal conv1d."""
    num_requests = config.get("num_requests", 8)
    dim = config.get("dim", 1024)
    d_conv = config.get("d_conv", 4)
    dtype = _default_dtype()
    key = jax.random.PRNGKey(config.get("seed", 0))
    k1, k2, k3 = jax.random.split(key, 3)
    x = jax.random.normal(k1, (num_requests, dim), dtype=dtype)
    conv_state = jax.random.normal(k2, (num_requests, dim, d_conv), dtype=dtype)
    kernel = jax.random.normal(k3, (dim, d_conv), dtype=dtype) * 0.25
    query_start_loc = jnp.arange(num_requests + 1, dtype=jnp.int32)
    state_indices = jnp.arange(num_requests, dtype=jnp.int32)
    distribution = jnp.asarray([num_requests, num_requests, num_requests], dtype=jnp.int32)
    return x, conv_state, kernel, query_start_loc, state_indices, distribution, d_conv


def _gen_gdr_grouped_decode_inputs(config: dict[str, Any]):
    """Generate one grouped GDR decode step (grouped keys, expanded value heads)."""
    batch = config.get("batch", 8)
    k_heads = config.get("k_heads", 8)
    head_dim = config.get("head_dim", 128)
    expand_ratio = config.get("expand_ratio", 2)
    value_dim = config.get("value_dim", 128)
    v_heads = k_heads * expand_ratio
    dtype = _default_dtype()
    key = jax.random.PRNGKey(config.get("seed", 0))
    keys = jax.random.split(key, 6)
    query = jax.random.normal(keys[0], (batch, k_heads, head_dim), dtype=dtype)
    key_tensor = jax.random.normal(keys[1], (batch, k_heads, head_dim), dtype=dtype)
    value = jax.random.normal(keys[2], (batch, k_heads, expand_ratio, value_dim), dtype=dtype)
    beta = jax.nn.sigmoid(jax.random.normal(keys[3], (batch, k_heads, expand_ratio), dtype=jnp.float32)).astype(dtype)
    decay = (jax.random.normal(keys[4], (batch, k_heads, expand_ratio), dtype=jnp.float32) * -0.01).astype(dtype)
    recurrent_state = jax.random.normal(keys[5], (batch, v_heads, head_dim, value_dim), dtype=jnp.float32) * 0.05
    return query, key_tensor, value, beta, decay, recurrent_state


def _gen_gdn_compute_schedule_v2_inputs(config: dict[str, Any]):
    """Generate ragged offsets plus static budgets for the GDN v2 schedule table."""
    num_seqs = config.get("num_seqs", 8)
    tokens_per_seq = config.get("tokens_per_seq", 1)
    chunk_size = config.get("chunk_size", 64)
    total_tokens = num_seqs * tokens_per_seq
    query_start_loc = jnp.arange(0, total_tokens + 1, tokens_per_seq, dtype=jnp.int32)
    decode_tokens = jnp.asarray(num_seqs if tokens_per_seq == 1 else 0, dtype=jnp.int32)
    num_valid_seqs = jnp.asarray(num_seqs, dtype=jnp.int32)
    return query_start_loc, decode_tokens, num_valid_seqs, total_tokens, chunk_size


def _gen_gdn_spec_window_inputs(config: dict[str, Any]):
    """Generate a speculative decode window batch for the GDN state scan."""
    batch = config.get("batch", 8)
    steps = config.get("steps", 4)
    n_kq = config.get("n_kq", 8)
    n_v = config.get("n_v", 16)
    d_k = config.get("d_k", 128)
    d_v = config.get("d_v", 128)
    qkv_dim = 2 * n_kq * d_k + n_v * d_v
    dtype = _default_dtype()
    key = jax.random.PRNGKey(config.get("seed", 0))
    keys = jax.random.split(key, 5)
    mixed_qkv = jax.random.normal(keys[0], (batch, steps, qkv_dim), dtype=dtype) * 0.3
    b = jax.random.normal(keys[1], (batch, steps, n_v), dtype=dtype)
    a = jax.random.normal(keys[2], (batch, steps, n_v), dtype=dtype)
    a_log = jax.random.normal(keys[3], (n_v,), dtype=jnp.float32) * 0.1
    dt_bias = jnp.ones((n_v,), dtype=jnp.float32)
    step_valid = jnp.ones((batch, steps), dtype=bool)
    recurrent_state = jax.random.normal(keys[4], (batch, n_v, d_k, d_v), dtype=jnp.float32) * 0.05
    return mixed_qkv, b, a, a_log, dt_bias, step_valid, recurrent_state, n_kq, n_v, d_k, d_v


def _gen_ragged_gdr_v2_inputs(config: dict[str, Any]):
    """Generate a decode or prefill ragged batch for gated delta rule v2.

    ``mode="decode"`` packs ``num_requests`` single-token sequences
    (``distribution=[n, n, n]``); ``mode="prefill"`` packs one
    ``prefill_tokens``-long sequence (``distribution=[0, 1, 1]``).
    """
    mode = config.get("mode", "decode")
    n_kq = config.get("n_kq", 8)
    n_v = config.get("n_v", 16)
    d_k = config.get("d_k", 128)
    d_v = config.get("d_v", 128)
    chunk_size = config.get("chunk_size", 64)
    if mode == "decode":
        num_requests = config.get("num_requests", 8)
        total_tokens = num_requests
        query_start_loc = jnp.arange(num_requests + 1, dtype=jnp.int32)
        distribution = jnp.asarray([num_requests, num_requests, num_requests], dtype=jnp.int32)
    else:
        num_requests = 1
        total_tokens = config.get("prefill_tokens", 256)
        query_start_loc = jnp.asarray([0, total_tokens], dtype=jnp.int32)
        distribution = jnp.asarray([0, 1, 1], dtype=jnp.int32)
    qkv_dim = 2 * n_kq * d_k + n_v * d_v
    dtype = _default_dtype()
    key = jax.random.PRNGKey(config.get("seed", 0))
    keys = jax.random.split(key, 5)
    mixed_qkv = jax.random.normal(keys[0], (total_tokens, qkv_dim), dtype=dtype) * 0.3
    b = jax.random.normal(keys[1], (total_tokens, n_v), dtype=dtype)
    a = jax.random.normal(keys[2], (total_tokens, n_v), dtype=dtype)
    recurrent_state = jax.random.normal(keys[3], (num_requests, n_v, d_k, d_v), dtype=jnp.float32) * 0.05
    a_log = jax.random.normal(keys[4], (n_v,), dtype=jnp.float32) * 0.1
    dt_bias = jnp.ones((n_v,), dtype=jnp.float32)
    state_indices = jnp.arange(num_requests, dtype=jnp.int32)
    has_initial_state = jnp.ones((num_requests,), dtype=bool)
    return (
        mixed_qkv,
        b,
        a,
        recurrent_state,
        a_log,
        dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        has_initial_state,
        n_kq,
        n_v,
        d_k,
        d_v,
        chunk_size,
    )


def _gen_ragged_kda_inputs(config: dict[str, Any]):
    """Generate a serving-shaped ragged batch for per-channel-decay KDA.

    The flat token stream holds ``decode_rows`` single-token rows followed by one ``prefill_tokens``-long row; either
    part may be absent. Rows own distinct, shuffled slots of a ``num_slots``-slot fp32 state pool, so the explicit
    ``state_indices`` gather/scatter path is measured. Decode rows continue from their slot's state, while the
    prefill row is a fresh request (``has_initial_state=False``). Log-decays follow the safe-gate form
    ``decay_lower_bound * sigmoid(z)``, so they lie in ``[decay_lower_bound, 0)``.

    Args:
        config: Benchmark config. Reads ``decode_rows``, ``prefill_tokens``, ``num_heads``, ``head_dim`` (key and
            value width), ``num_slots``, ``chunk_size``, ``decay_lower_bound`` (a float) and ``seed``.

    Returns:
        ``(query, key, value, beta, decay, recurrent_state, query_start_loc, state_indices, has_initial_state,
        chunk_size, decay_lower_bound)``; the last two are static options.
    """
    decode_rows = config.get("decode_rows", 128)
    prefill_tokens = config.get("prefill_tokens", 0)
    num_heads = config.get("num_heads", 16)
    head_dim = config.get("head_dim", 128)
    num_slots = config.get("num_slots", 128)
    chunk_size = config.get("chunk_size", 64)
    decay_lower_bound = config.get("decay_lower_bound", -5.0)
    row_lens = [1] * decode_rows + ([prefill_tokens] if prefill_tokens else [])
    num_rows = len(row_lens)
    total_tokens = sum(row_lens)
    dtype = _default_dtype()
    key = jax.random.PRNGKey(config.get("seed", 0))
    keys = jax.random.split(key, 7)
    token_shape = (total_tokens, num_heads, head_dim)
    query = jax.random.normal(keys[0], token_shape, dtype=dtype)
    key_tensor = jax.random.normal(keys[1], token_shape, dtype=dtype)
    value = jax.random.normal(keys[2], token_shape, dtype=dtype)
    beta = jax.nn.sigmoid(jax.random.normal(keys[3], (total_tokens, num_heads), dtype=jnp.float32))
    decay = decay_lower_bound * jax.nn.sigmoid(jax.random.normal(keys[4], token_shape, dtype=jnp.float32))
    recurrent_state = jax.random.normal(keys[5], (num_slots, num_heads, head_dim, head_dim), dtype=jnp.float32) * 0.05
    query_start_loc = jnp.asarray(np.concatenate([[0], np.cumsum(row_lens)]), dtype=jnp.int32)
    state_indices = jax.random.permutation(keys[6], num_slots)[:num_rows].astype(jnp.int32)
    has_initial_state = jnp.asarray([True] * decode_rows + [False] * (num_rows - decode_rows))
    return (
        query,
        key_tensor,
        value,
        beta,
        decay,
        recurrent_state,
        query_start_loc,
        state_indices,
        has_initial_state,
        chunk_size,
        decay_lower_bound,
    )


def _gen_ragged_kda_decode_inputs(config: dict[str, Any]):
    """Generate one decode token per row for the per-row KDA decode step.

    Every row carries one token and continues from its slot's state (``valid`` and ``has_initial_state`` all
    set), over a bf16 recurrent-state pool as in eSurge serving. ``state_indices`` holds distinct, shuffled slots;
    with ``identity_slots`` the wrapper passes ``None`` instead (row ``r`` owns slot ``r``). Log-decays follow the
    safe-gate form ``-5 * sigmoid(z)``, so they lie in ``[-5, 0)``.

    Args:
        config: Benchmark config. Reads ``num_rows``, ``num_heads``, ``head_dim`` (key and value width),
            ``num_slots`` (at least ``num_rows``), ``identity_slots`` and ``seed``.

    Returns:
        ``(query, key, value, beta, decay, recurrent_state, state_indices, valid, has_initial_state,
        identity_slots)``; the last one is a static option.
    """
    num_rows = config.get("num_rows", 128)
    num_heads = config.get("num_heads", 16)
    head_dim = config.get("head_dim", 128)
    num_slots = config.get("num_slots", 128)
    dtype = _default_dtype()
    keys = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 7)
    token_shape = (num_rows, num_heads, head_dim)
    query = jax.random.normal(keys[0], token_shape, dtype=dtype)
    key_tensor = jax.random.normal(keys[1], token_shape, dtype=dtype)
    value = jax.random.normal(keys[2], token_shape, dtype=dtype)
    beta = jax.nn.sigmoid(jax.random.normal(keys[3], (num_rows, num_heads), dtype=jnp.float32))
    decay = -5.0 * jax.nn.sigmoid(jax.random.normal(keys[4], token_shape, dtype=jnp.float32))
    state_shape = (num_slots, num_heads, head_dim, head_dim)
    recurrent_state = (jax.random.normal(keys[5], state_shape, dtype=jnp.float32) * 0.05).astype(jnp.bfloat16)
    state_indices = jax.random.permutation(keys[6], num_slots)[:num_rows].astype(jnp.int32)
    valid = jnp.ones((num_rows,), dtype=jnp.bool_)
    has_initial_state = jnp.ones((num_rows,), dtype=jnp.bool_)
    return (
        query,
        key_tensor,
        value,
        beta,
        decay,
        recurrent_state,
        state_indices,
        valid,
        has_initial_state,
        bool(config.get("identity_slots", True)),
    )


def _build_algorithms(
    spec: OpBenchmarkSpec,
    *,
    ignore_platforms: set[str] | None = None,
) -> dict[str, Callable[..., Any]]:
    """Build a mapping of platform name to wrapped callable for benchmarking.

    Args:
        spec: The benchmark specification to derive algorithms from.
        ignore_platforms: Set of platform names (lower-cased) to exclude.

    Returns:
        Dict mapping each available platform name to its wrapped operation callable.
    """
    platforms = _available_platforms(spec.algorithm)
    if ignore_platforms:
        platforms = [platform for platform in platforms if platform.lower() not in ignore_platforms]
    if not platforms:
        return {}
    algorithms: dict[str, Callable[..., Any]] = {}
    for platform in platforms:
        if spec.wrapper_factory is not None:
            fn = spec.wrapper_factory(spec.op_fn, platform)
        elif spec.needs_platform:
            fn = _wrap_op(spec.op_fn, platform)
        else:
            fn = _wrap_op_no_platform(spec.op_fn)
        algorithms[platform] = fn
    return algorithms


def run_benchmark(op_name: str, *, ignore_platforms: list[str] | None = None) -> int:
    """Run the full benchmark suite for the given operation.

    Looks up the ``OpBenchmarkSpec`` from the ``SPECS`` registry, builds
    platform-specific callables, and executes the benchmark with warmup
    and timing iterations.  Results are printed and a plot is saved to
    ``benchmark_plots/<op_name>``.

    Args:
        op_name: Name of the operation as registered in ``SPECS``.
        ignore_platforms: Additional platforms to skip.

    Returns:
        0 on success, 1 if the spec is missing or no implementations are found.
    """
    spec = SPECS.get(op_name)
    if spec is None:
        print(f"No benchmark spec registered for {op_name}")
        return 1

    algorithms = _build_algorithms(spec, ignore_platforms=_ignored_platforms(ignore_platforms))
    if not algorithms:
        print(f"No implementations found for {spec.algorithm} on this backend.")
        return 1

    bench = Benchmark(
        algorithms=algorithms,
        configs=spec.configs,
        input_generator=spec.input_generator,
        warmup=5,
        iterations=30,
        bench_bwd=spec.bench_bwd,
        static_kwargs=spec.static_kwargs,
        unpack_inputs=True,
    )

    bench.run(verbose=True)
    bench.plot(f"benchmark_plots/{spec.op_name}")
    return 0


def _quantized_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap a quantized matmul op to accept ``mode`` positionally and inject ``platform``."""

    def _fn(x, w, scales, biases, mode):
        """Call the quantized matmul ``op_fn`` with ``mode`` and ``platform`` kwargs and unwrap tuples.

        Args:
            x: Activation tensor.
            w: Quantized weight tensor.
            scales: Per-group dequantization scales.
            biases: Per-group dequantization biases.
            mode: Quantization mode, passed as a keyword argument.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the matmul result.
        """
        out = op_fn(x, w, scales, biases, mode=mode, platform=platform)
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _lightning_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap a lightning attention op to pass ``layer_idx``, ``num_layers``, and ``platform`` as kwargs."""

    def _fn(q, k, v, layer_idx, num_layers):
        """Call the lightning attention ``op_fn`` with layer metadata and ``platform`` kwargs, unwrapping tuples.

        Args:
            q: Query tensor.
            k: Key tensor.
            v: Value tensor.
            layer_idx: Index of the current layer, passed as a keyword argument.
            num_layers: Total number of layers, passed as a keyword argument.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the attention output.
        """
        out = op_fn(q, k, v, layer_idx=layer_idx, num_layers=num_layers, platform=platform)
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _grouped_matmul_channelwise_wrapper(op_fn: Callable[..., Any], platform: str):
    """Force the platform and static activation precision, with bf16 output."""

    def _fn(lhs, codes, scales, group_sizes, activation_bits):
        """Multiply grouped activations by signed codes, then apply channel scales."""
        return op_fn(
            lhs,
            codes,
            scales,
            group_sizes,
            activation_bits=activation_bits,
            preferred_element_type=jnp.bfloat16,
            platform=platform,
        )

    return _fn


def _mhc_coefficients_wrapper(op_fn: Callable[..., Any], platform: str):
    """Pin platform and static settings; return every output so backward covers all three."""

    def _fn(logits, base, scale, hc_mult, n_iters, eps):
        """Concatenate read gates, write gates and the flattened mixer into one array."""
        pre, post, mixer = op_fn(logits, base, scale, hc_mult=hc_mult, n_iters=n_iters, eps=eps, platform=platform)
        return jnp.concatenate([pre, post, mixer.reshape(*mixer.shape[:-2], -1)], axis=-1)

    return _fn


def _mhc_collapse_wrapper(op_fn: Callable[..., Any], platform: str):
    """Pin the platform; return every output (fp32) so the backward covers gates and collapse."""

    def _fn(x, fn, base, scale):
        """Concatenate ``post``, the flattened ``comb`` and ``collapsed`` into one fp32 array."""
        post, comb, collapsed = op_fn(x, fn, base, scale, platform=platform)
        flat = comb.reshape(*comb.shape[:-2], -1)
        return jnp.concatenate([post, flat, collapsed.astype(jnp.float32)], axis=-1)

    return _fn


def _mhc_expand_wrapper(op_fn: Callable[..., Any], platform: str):
    """Pin the platform for the mHC residual write."""

    def _fn(x, out, post, comb):
        """New streams for the given gates."""
        return op_fn(x, out, post, comb, platform=platform)

    return _fn


def _sinkhorn_knopp_wrapper(op_fn: Callable[..., Any], platform: str):
    """Keep iteration count and denominator epsilon static for each platform."""

    def _fn(matrix, n_iters, eps):
        """Project positive matrices with identical row/column normalization math."""
        return op_fn(matrix, n_iters=n_iters, eps=eps, platform=platform)

    return _fn


def _topk_wrapper(op_fn: Callable[..., Any], platform: str):
    """Pin top-k's config (its public API has no platform keyword).

    Values mode measures the value output, like the registry's other tuple
    operations; returning an array lets Benchmark synchronize correctly.
    Filter mode returns the whole filtered input. The Pallas implementation
    explicitly delegates dynamic-k filtering to XLA, so that row is not a
    fused Pallas measurement.
    """
    cfg = TopKConfig(platform=platform, backend="any" if platform == "xla" else jax.default_backend())

    def _fn(operand, k, mode, per_row_k):
        """Run static-k values or dynamic per-row filtering with finite fill."""
        out = op_fn(
            operand,
            per_row_k if mode == "filter" else k,
            mode=mode,
            mask_fill=float(jnp.finfo(operand.dtype).min),
            cfg=cfg,
        )
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _grouped_matmul_v2_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap a grouped matmul op to enable v2 mode and inject ``platform``."""

    def _fn(lhs, rhs, group_sizes):
        """Call the grouped matmul ``op_fn`` with ``use_v2=True`` and ``platform`` kwargs, unwrapping tuples.

        Args:
            lhs: Left-hand operand tensor.
            rhs: Right-hand operand tensor.
            group_sizes: Per-group row counts defining the ragged grouping.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the matmul result.
        """
        out = op_fn(lhs, rhs, group_sizes, use_v2=True, platform=platform)
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _apply_native_sparse_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap selected-block sparse attention with a static block size."""

    def _fn(query, key, value, block_indices, block_counts, block_size):
        """Forward all selected-block sparse attention inputs to ``op_fn`` and unwrap tuple results.

        Args:
            query: Query tensor.
            key: Key tensor.
            value: Value tensor.
            block_indices: Per-query indices of the selected key/value blocks.
            block_counts: Number of selected blocks per query.
            block_size: Static block size for the selected-attention kernel.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the attention output.
        """
        out = op_fn(query, key, value, block_indices, block_counts, block_size, platform=platform)
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _native_sparse_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap native sparse attention with explicit block indices and platform."""

    def _fn(query, key, value, block_indices, block_counts):
        """Call native sparse attention with a computed softmax scale and platform-specific block counts.

        Derives the softmax scale from the head dimension, and on the ``triton`` platform replaces the
        per-query ``block_counts`` tensor with a static block count read from ``block_indices``.

        Args:
            query: Query tensor whose last dimension sets the softmax scale.
            key: Key tensor.
            value: Value tensor.
            block_indices: Per-query indices of the selected key/value blocks.
            block_counts: Number of selected blocks per query (overridden on triton).

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the attention output.
        """
        softmax_scale = 1.0 / math.sqrt(query.shape[-1])
        block_counts_arg = int(block_indices.shape[-1]) if platform == "triton" else block_counts
        out = op_fn(
            query,
            key,
            value,
            None,
            None,
            block_indices,
            block_counts_arg,
            softmax_scale=softmax_scale,
            platform=platform,
        )
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _page_attention_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap page attention with a static maximum context length."""

    def _fn(query, key_cache, value_cache, context_lens, block_tables):
        """Call paged attention, supplying a static ``max_context_len`` on the triton platform.

        On ``triton`` the maximum context length is derived from the paged KV-cache block size times the
        number of blocks per sequence; other platforms infer it internally.

        Args:
            query: Decode query tensor.
            key_cache: Paged key cache.
            value_cache: Paged value cache.
            context_lens: Per-sequence context lengths.
            block_tables: Per-sequence page tables mapping logical to physical blocks.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the attention output.
        """
        kwargs = {"platform": platform}
        if platform == "triton":
            kwargs["max_context_len"] = key_cache.shape[2] * block_tables.shape[1]
        out = op_fn(query, key_cache, value_cache, context_lens, block_tables, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _registry_wrapper(algorithm: str):
    """Build a wrapper factory that dispatches directly through the registry."""

    def _factory(_op_fn: Callable[..., Any], platform: str):
        """Build a benchmark callable that resolves ``algorithm`` from the registry for ``platform``.

        The public ``_op_fn`` is ignored; the implementation is fetched directly from the registry so a
        specific platform can be forced during benchmarking.

        Args:
            _op_fn: Unused public operation callable (kept for the wrapper-factory signature).
            platform: Platform name used to resolve the implementation in the registry.

        Returns:
            A callable that dispatches positional inputs through the resolved registry implementation.
        """

        def _fn(*args):
            """Resolve the registry implementation for the current backend and call it, unwrapping tuples.

            Args:
                *args: Positional inputs forwarded to the resolved implementation.

            Returns:
                The first element when the implementation returns a tuple, otherwise the result itself.
            """
            backend = Backend(jax.default_backend())
            impl = kernel_registry.get(algorithm, platform=platform, backend=backend)
            out = impl(*args)
            return out[0] if isinstance(out, tuple) else out

        return _fn

    return _factory


def _deepseek_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap DeepSeek attention with static top-k and causal arguments."""

    def _fn(query, key_value, w_kc, w_vc, query_index, key_index, index_weights, index_topk, causal):
        """Call DeepSeek attention forwarding ``index_topk``, ``causal``, and ``platform`` as kwargs.

        Args:
            query: Query tensor.
            key_value: Joint key/value latent tensor.
            w_kc: Key up-projection (decompression) weight.
            w_vc: Value up-projection (decompression) weight.
            query_index: Per-query sparse index tensor.
            key_index: Per-key sparse index tensor.
            index_weights: Weights applied to the sparse indices.
            index_topk: Static number of selected indices per query.
            causal: Whether to apply a causal mask.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the attention output.
        """
        out = op_fn(
            query,
            key_value,
            w_kc,
            w_vc,
            query_index,
            key_index,
            index_weights,
            index_topk=index_topk,
            causal=causal,
            platform=platform,
        )
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _flash_mla_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap flash MLA with static causal and sliding-window knobs."""

    def _fn(query, key_value, w_kc, w_vc, causal, sliding_window):
        """Call flash MLA forwarding ``causal``, ``sliding_window``, and ``platform`` as kwargs.

        Args:
            query: Query tensor.
            key_value: Joint key/value latent tensor.
            w_kc: Key up-projection (decompression) weight.
            w_vc: Value up-projection (decompression) weight.
            causal: Whether to apply a causal mask.
            sliding_window: Sliding-window span, or ``None`` for full attention.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the attention output.
        """
        out = op_fn(
            query,
            key_value,
            w_kc,
            w_vc,
            causal=causal,
            sliding_window=sliding_window,
            platform=platform,
        )
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _mla_ragged_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap MLA ragged paged attention with public static knobs."""

    def _fn(
        queries_nope,
        queries_pe,
        keys_values,
        keys_pe,
        kv_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        softmax_scale,
        sliding_window,
        logits_soft_cap,
    ):
        """Call MLA ragged paged attention, forwarding scalar knobs and ``platform`` as kwargs.

        Args:
            queries_nope: Non-positional (NoPE) query component.
            queries_pe: Positional (RoPE) query component.
            keys_values: Compressed key/value latent tensor.
            keys_pe: Positional (RoPE) key component.
            kv_cache: Paged KV cache.
            kv_lens: Per-sequence KV lengths.
            block_tables: Per-sequence page tables.
            query_start_loc: Ragged query start offsets.
            distribution: Sequence distribution metadata for the ragged layout.
            softmax_scale: Attention softmax scale, passed as a keyword argument.
            sliding_window: Sliding-window span, passed as a keyword argument.
            logits_soft_cap: Logit soft-cap value, passed as a keyword argument.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the attention output.
        """
        out = op_fn(
            queries_nope,
            queries_pe,
            keys_values,
            keys_pe,
            kv_cache,
            kv_lens,
            block_tables,
            query_start_loc,
            distribution,
            softmax_scale=softmax_scale,
            sliding_window=sliding_window,
            logits_soft_cap=logits_soft_cap,
            platform=platform,
        )
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _rpa_v2_turboquant_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap TurboQuant RPA v2 with static QJL dimension."""

    def _fn(
        queries,
        key_indices,
        key_signs,
        key_norms,
        value_indices,
        value_norms,
        context_lens,
        block_tables,
        query_start_loc,
        num_seqs,
        rotation,
        qjl_projection,
        key_codebook,
        value_codebook,
        softmax_aux,
        qjl_dim,
    ):
        """Call TurboQuant RPA v2, forwarding the static ``qjl_dim`` and ``platform`` as kwargs.

        Args:
            queries: Decode query tensor.
            key_indices: Quantized key codebook indices.
            key_signs: Sign bits for the quantized keys.
            key_norms: Per-block key norms for dequantization.
            value_indices: Quantized value codebook indices.
            value_norms: Per-block value norms for dequantization.
            context_lens: Per-sequence context lengths.
            block_tables: Per-sequence page tables.
            query_start_loc: Ragged query start offsets.
            num_seqs: Number of sequences in the batch.
            rotation: TurboQuant rotation matrix.
            qjl_projection: QJL projection matrix.
            key_codebook: Codebook used to reconstruct keys.
            value_codebook: Codebook used to reconstruct values.
            softmax_aux: Auxiliary softmax state.
            qjl_dim: Static QJL projection dimension, passed as a keyword argument.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the attention output.
        """
        out = op_fn(
            queries,
            key_indices,
            key_signs,
            key_norms,
            value_indices,
            value_norms,
            context_lens,
            block_tables,
            query_start_loc,
            num_seqs,
            rotation,
            qjl_projection,
            key_codebook,
            value_codebook,
            softmax_aux,
            qjl_dim=qjl_dim,
            platform=platform,
        )
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _rpa_v3_turboquant_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap TurboQuant RPA v3 with static QJL dimension."""

    def _fn(
        queries,
        keys,
        values,
        key_indices,
        key_signs,
        key_norms,
        value_indices,
        value_norms,
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        rotation,
        qjl_projection,
        key_codebook,
        value_codebook,
        softmax_aux,
        qjl_dim,
    ):
        """Call TurboQuant RPA v3, forwarding the static ``qjl_dim`` and ``platform`` as kwargs.

        Args:
            queries: Decode query tensor.
            keys: Newly written key tensor for the current step.
            values: Newly written value tensor for the current step.
            key_indices: Quantized key codebook indices.
            key_signs: Sign bits for the quantized keys.
            key_norms: Per-block key norms for dequantization.
            value_indices: Quantized value codebook indices.
            value_norms: Per-block value norms for dequantization.
            kv_lens: Per-sequence KV lengths.
            block_tables: Per-sequence page tables.
            query_start_loc: Ragged query start offsets.
            distribution: Sequence distribution metadata for the ragged layout.
            rotation: TurboQuant rotation matrix.
            qjl_projection: QJL projection matrix.
            key_codebook: Codebook used to reconstruct keys.
            value_codebook: Codebook used to reconstruct values.
            softmax_aux: Auxiliary softmax state.
            qjl_dim: Static QJL projection dimension, passed as a keyword argument.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the attention output.
        """
        out = op_fn(
            queries,
            keys,
            values,
            key_indices,
            key_signs,
            key_norms,
            value_indices,
            value_norms,
            kv_lens,
            block_tables,
            query_start_loc,
            distribution,
            rotation,
            qjl_projection,
            key_codebook,
            value_codebook,
            softmax_aux,
            qjl_dim=qjl_dim,
            platform=platform,
        )
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _ragged_gdr_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap ragged gated delta rule with static execution knobs."""

    def _fn(
        query,
        key,
        value,
        beta,
        decay,
        recurrent_state,
        query_start_loc,
        state_indices,
        chunk_size,
        use_qk_l2norm,
    ):
        """Call ragged gated delta rule, forwarding ``chunk_size``, ``use_qk_l2norm``, and ``platform``.

        Args:
            query: Ragged-packed query tensor.
            key: Ragged-packed key tensor.
            value: Ragged-packed value tensor.
            beta: Per-step beta gating tensor.
            decay: Per-step decay tensor.
            recurrent_state: Carried recurrent state across sequences.
            query_start_loc: Ragged query start offsets.
            state_indices: Per-sequence indices into the recurrent state.
            chunk_size: Static chunk size for the chunked recurrence.
            use_qk_l2norm: Whether to L2-normalize queries and keys.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the operation output.
        """
        out = op_fn(
            query,
            key,
            value,
            beta,
            decay,
            recurrent_state,
            query_start_loc,
            state_indices,
            chunk_size=chunk_size,
            use_qk_l2norm=use_qk_l2norm,
            platform=platform,
        )
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _gdr_high_padding_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap GDR with segment ids and static chunking for high-padding cases."""

    def _fn(query, key, value, beta, decay, seg_ids, chunk_size, use_chunked):
        """Call gated delta rule with a per-call config carrying the chunk size and platform.

        Builds a ``GatedDeltaRuleConfig`` from ``chunk_size`` and ``platform`` and forwards the segment
        ids and ``use_chunked`` flag to exercise the high-padding (segmented) code path.

        Args:
            query: Query tensor.
            key: Key tensor.
            value: Value tensor.
            beta: Per-step beta gating tensor.
            decay: Per-step decay tensor.
            seg_ids: Segment ids delimiting sequences within the padded batch.
            chunk_size: Static chunk size placed into the config.
            use_chunked: Whether to use the chunked (vs. recurrent) implementation.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the operation output.
        """
        cfg = ops.GatedDeltaRuleConfig(chunk_size=chunk_size, platform=platform, backend="any")
        out = op_fn(
            query,
            key,
            value,
            beta,
            decay,
            seg_ids,
            use_chunked=use_chunked,
            cfg=cfg,
            platform=platform,
        )
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _gdr_decode_fused_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap single-step GDR with producer and consumer work around the op."""
    del op_fn

    def _fn(query, key, value, beta_logits, decay_raw, recurrent_state, gate):
        """Run single-step GDR decode with surrounding producer and consumer work.

        Reconstructs ``beta``/``decay`` from raw logits, applies tanh/sigmoid projections to the inputs
        (producer work), dispatches the ``gated_delta_rule`` registry implementation, then gates the
        output and adds a state summary (consumer work) so the benchmark captures end-to-end cost.

        Args:
            query: Raw query tensor (tanh-projected before the op).
            key: Raw key tensor (tanh-projected before the op).
            value: Raw value tensor (gated before the op).
            beta_logits: Logits mapped through sigmoid to produce ``beta``.
            decay_raw: Raw decay mapped through softplus to produce ``decay``.
            recurrent_state: Initial recurrent state passed to the op.
            gate: Gate tensor applied to value and output.

        Returns:
            The gated decode output plus a broadcast summary of the updated recurrent state.
        """
        beta = jax.nn.sigmoid(beta_logits)
        decay = -jax.nn.softplus(decay_raw) * jnp.asarray(0.01, dtype=decay_raw.dtype)
        projected_query = jnp.tanh(query)
        projected_key = jnp.tanh(key)
        projected_value = value * jax.nn.sigmoid(gate)
        backend = Backend(jax.default_backend())
        impl = kernel_registry.get("gated_delta_rule", platform=platform, backend=backend)
        out, new_state = impl(
            projected_query,
            projected_key,
            projected_value,
            beta,
            decay,
            initial_state=recurrent_state,
        )
        state_summary = jnp.mean(new_state, axis=2)[:, None, :, :]
        return out * jax.nn.sigmoid(gate) + state_summary

    return _fn


def _ragged_gdr_decode_fused_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap ragged decode GDR with producer and consumer work around the op."""

    def _fn(
        query,
        key,
        value,
        beta_logits,
        decay_raw,
        recurrent_state,
        query_start_loc,
        state_indices,
        gate,
        chunk_size,
        use_qk_l2norm,
    ):
        """Run ragged decode GDR with surrounding producer and consumer work.

        Reconstructs ``beta``/``decay`` from raw logits, applies tanh/sigmoid projections to the inputs
        (producer work), calls the ragged decode ``op_fn``, then gates the output and adds a per-sequence
        state summary (consumer work) so the benchmark captures end-to-end cost.

        Args:
            query: Raw query tensor (tanh-projected before the op).
            key: Raw key tensor (tanh-projected before the op).
            value: Raw value tensor (gated before the op).
            beta_logits: Logits mapped through sigmoid to produce ``beta``.
            decay_raw: Raw decay mapped through softplus to produce ``decay``.
            recurrent_state: Carried recurrent state across sequences.
            query_start_loc: Ragged query start offsets.
            state_indices: Per-sequence indices into the recurrent state.
            gate: Gate tensor applied to value and output.
            chunk_size: Static chunk size for the chunked recurrence.
            use_qk_l2norm: Whether to L2-normalize queries and keys.

        Returns:
            The gated decode output plus a per-sequence summary of the updated recurrent state.
        """
        beta = jax.nn.sigmoid(beta_logits)
        decay = -jax.nn.softplus(decay_raw) * jnp.asarray(0.01, dtype=decay_raw.dtype)
        projected_query = jnp.tanh(query)
        projected_key = jnp.tanh(key)
        projected_value = value * jax.nn.sigmoid(gate)
        output, new_state = op_fn(
            projected_query,
            projected_key,
            projected_value,
            beta,
            decay,
            recurrent_state,
            query_start_loc,
            state_indices,
            chunk_size=chunk_size,
            use_qk_l2norm=use_qk_l2norm,
            platform=platform,
        )
        state_summary = jnp.mean(new_state[state_indices], axis=2)
        return output * jax.nn.sigmoid(gate) + state_summary

    return _fn


def _collective_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap a standalone collective with a static dummy axis."""

    def _fn(x, axis_name):
        """Call the collective ``op_fn`` with a static ``axis_name`` and ``platform``.

        Args:
            x: Operand tensor (partials or shard, depending on the op).
            axis_name: Static mesh axis name for the collective.

        Returns:
            The collective result.
        """
        return op_fn(x, axis_name, platform=platform)

    return _fn


def _all_to_all_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap all-to-all in a shard_map over all local devices."""
    from jax import shard_map
    from jax.sharding import Mesh, PartitionSpec

    mesh = Mesh(np.array(jax.devices()), axis_names=("bench",))

    def _fn(x):
        """Run the all-to-all across the local-device mesh axis.

        Args:
            x: Operand tensor, sharded on its trailing axis for the exchange.

        Returns:
            The exchanged tensor (sharded on the leading axis).
        """
        inner = shard_map(
            lambda v: op_fn(v, "bench", split_axis=0, concat_axis=1, platform=platform),
            mesh=mesh,
            in_specs=(PartitionSpec(None, "bench"),),
            out_specs=PartitionSpec("bench", None),
            check_vma=False,
        )
        return inner(x)

    return _fn


def _cfgs_shared_expert_w8a8():
    """Serving-shaped configs: GLM-5.3-Flash's folded shared expert per chip at ep4 x tp4 (8 rows) and at tp1."""
    configs = [
        {"rows": 8, "hidden": 4096, "inter": 512},
        {"rows": 32, "hidden": 4096, "inter": 512},
        {"rows": 8, "hidden": 4096, "inter": 2048},
    ]
    return _limit_configs(configs)


def _gen_shared_expert_w8a8_inputs(config: dict[str, Any]):
    """Generate bf16 rows, int8 gate/up and down codes and float32 per-channel scales.

    Args:
        config: Benchmark config. Reads ``rows``, ``hidden``, ``inter`` and ``seed``.

    Returns:
        ``(rows, gate_up_codes, gate_up_scales, down_codes, down_scales)``.
    """
    r, h, inter = config.get("rows", 8), config.get("hidden", 4096), config.get("inter", 512)
    keys = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 5)
    rows = jax.random.normal(keys[0], (r, h), dtype=jnp.float32).astype(jnp.bfloat16)
    gate_up = jax.random.randint(keys[1], (h, 2 * inter), -127, 128, dtype=jnp.int32).astype(jnp.int8)
    down = jax.random.randint(keys[2], (inter, h), -127, 128, dtype=jnp.int32).astype(jnp.int8)
    gate_up_scales = jax.random.uniform(keys[3], (1, 2 * inter), jnp.float32, 1e-5, 3e-4)
    down_scales = jax.random.uniform(keys[4], (1, h), jnp.float32, 1e-5, 3e-4)
    return rows, gate_up, gate_up_scales, down, down_scales


def _shared_expert_w8a8_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap the shared expert with a static platform and GLM's clamped SwiGLU combine."""

    def _fn(rows, gate_up_codes, gate_up_scales, down_codes, down_scales):
        """Run the W8A8 shared expert.

        Args:
            rows: Input rows.
            gate_up_codes: Gate/up codes.
            gate_up_scales: Gate/up scales.
            down_codes: Down codes.
            down_scales: Down scales.

        Returns:
            float32 output rows.
        """
        return op_fn(
            rows,
            gate_up_codes,
            gate_up_scales,
            down_codes,
            down_scales,
            activation="clamped_swiglu",
            act_params=(10.0,),
            platform=platform,
        )

    return _fn


def _ragged_gather_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap the ragged gather with a static platform."""

    def _fn(x, indices):
        """Gather rows of ``x`` by ``indices``.

        Args:
            x: Source table.
            indices: Row indices.

        Returns:
            The gathered rows.
        """
        return op_fn(x, indices, platform=platform)

    return _fn


def _ragged_gather_reduce_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap the grouped gather-sum with static group size and platform."""

    def _fn(x, indices, weights, reduce_group_size):
        """Weighted grouped gather-sum of ``x`` rows.

        Args:
            x: Source table.
            indices: Flat slot indices.
            weights: Per-slot weights.
            reduce_group_size: Slots summed per output row.

        Returns:
            The combined rows.
        """
        return op_fn(x, indices, weights, reduce_group_size=reduce_group_size, platform=platform)

    return _fn


def _all_gather_matmul_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap all-gather matmul with a static dummy axis."""

    def _fn(x, y, axis_name):
        """Call the all-gather matmul ``op_fn`` with a static ``axis_name`` and ``platform``.

        Args:
            x: Left-hand operand sharded along the collective axis.
            y: Right-hand operand tensor.
            axis_name: Static mesh axis name over which to all-gather.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the matmul result.
        """
        out = op_fn(x, y, axis_name, platform=platform)
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _reduce_scatter_matmul_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap reduce-scatter matmul with a static dummy axis."""

    def _fn(x, y, axis_name):
        """Call the reduce-scatter matmul ``op_fn`` with a static ``axis_name`` and ``platform``.

        Args:
            x: Left-hand operand tensor.
            y: Right-hand operand tensor.
            axis_name: Static mesh axis name over which to reduce-scatter.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the matmul result.
        """
        out = op_fn(x, y, axis_name, platform=platform)
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _grouped_matmul_v3_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap grouped matmul v3 with scale, bias, residual, and transpose inputs."""

    def _fn(lhs, rhs, group_sizes, existing_out, rhs_scale, rhs_bias, transpose_rhs):
        """Call grouped matmul v3, forwarding accumulation, quantization, and transpose options.

        Args:
            lhs: Left-hand operand tensor.
            rhs: Right-hand operand tensor.
            group_sizes: Per-group row counts defining the ragged grouping.
            existing_out: Output tensor to accumulate into.
            rhs_scale: Per-group dequantization scale for ``rhs``.
            rhs_bias: Per-group dequantization bias for ``rhs``.
            transpose_rhs: Whether ``rhs`` is provided transposed.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the matmul result.
        """
        out = op_fn(
            lhs,
            rhs,
            group_sizes,
            existing_out=existing_out,
            rhs_scale=rhs_scale,
            rhs_bias=rhs_bias,
            transpose_rhs=transpose_rhs,
            use_v3=True,
            platform=platform,
        )
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _fused_cross_entropy_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap fused CE with static reduction and platform."""

    def _fn(logits, targets, weights, reduction):
        """Call fused cross-entropy with a static ``reduction`` and ``platform`` and return the loss.

        Args:
            logits: Unnormalized prediction logits.
            targets: Integer target labels.
            weights: Per-token loss weights / mask.
            reduction: Static reduction mode, passed as a keyword argument.

        Returns:
            The ``loss`` attribute of the result when present, otherwise its first tuple element.
        """
        out = op_fn(logits, targets, weights, reduction=reduction, platform=platform)
        return out.loss if hasattr(out, "loss") else out[0]

    return _fn


def _fused_kl_divergence_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap fused KL with static reduction/direction and platform."""

    def _fn(student, teacher, weights, reduction, direction):
        """Call fused KL divergence with a static ``reduction``/``direction`` and ``platform``.

        Args:
            student: Student logits or log-probabilities.
            teacher: Teacher logits or log-probabilities.
            weights: Per-token loss weights / mask.
            reduction: Static reduction mode, passed as a keyword argument.
            direction: Static KL direction (forward/reverse), passed as a keyword argument.

        Returns:
            The ``loss`` attribute of the result when present, otherwise the result itself.
        """
        out = op_fn(student, teacher, weights, reduction=reduction, direction=direction, platform=platform)
        return out.loss if hasattr(out, "loss") else out

    return _fn


def _channelwise_qmm_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap channelwise quantized matmul with a static activation-quant flag."""
    del platform

    def _fn(x, w_q, channel_scale, quantize_activations):
        """Call the channelwise quantized matmul with the static quant flag.

        Args:
            x: Activation tensor.
            w_q: Integer weight codes.
            channel_scale: Per-output-channel scale.
            quantize_activations: Static flag enabling the integer-dot prefill path.

        Returns:
            The matmul output.
        """
        return op_fn(x, w_q, channel_scale, quantize_activations=quantize_activations)

    return _fn


def _compressed_window_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap compressed-window attention/decode with a static platform."""

    def _fn(query, kv, bias, softmax_aux):
        """Call the compressed-window op on the positional forward inputs.

        Args:
            query: Query tensor ``[batch, heads, q_len, head_dim]``.
            kv: Shared key/value tensor ``[batch, kv_len, head_dim]``.
            bias: Additive bias / mask ``[batch, q_len, kv_len]``.
            softmax_aux: Per-head sink logits.

        Returns:
            The first element when ``op_fn`` returns a tuple, otherwise the attention output.
        """
        out = op_fn(query, kv, bias, softmax_aux, platform=platform)
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _relative_bias_attention_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap relative_bias_attention with static platform and sliding_window."""

    def _fn(query, key, value, rel_states, rel_proj, softmax_aux, sliding_window):
        return op_fn(
            query,
            key,
            value,
            rel_states,
            rel_proj,
            softmax_aux,
            causal=True,
            sliding_window=sliding_window,
            platform=platform,
        )

    return _fn


def _relative_bias_rpa_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap relative_bias_ragged_page_attention with static platform and sliding_window."""

    def _fn(
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        rel_states,
        rel_proj,
        softmax_aux,
        sliding_window,
    ):
        out, _ = op_fn(
            queries,
            keys,
            values,
            kv_cache,
            kv_lens,
            block_tables,
            query_start_loc,
            distribution,
            rel_states,
            rel_proj,
            softmax_aux,
            sliding_window=sliding_window,
            platform=platform,
        )
        return out

    return _fn


def _fused_conv_decode_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap fused conv decode with static window width and output dtype."""

    def _fn(conv_state, new_tokens, kernel, d_conv):
        """Run one fused conv-state decode step.

        Args:
            conv_state: Rolling conv state ``[slots, dim, d_conv]``.
            new_tokens: Newest token activations ``[slots, dim]``.
            kernel: Depthwise conv kernel ``[dim, d_conv]``.
            d_conv: Static conv window width.

        Returns:
            The updated conv state (first tuple element).
        """
        out = op_fn(
            conv_state,
            new_tokens,
            kernel,
            output_dtype=new_tokens.dtype,
            activation="silu",
            d_conv=d_conv,
            platform=platform,
        )
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _ragged_causal_conv1d_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap the ragged causal conv1d with static window width and platform."""

    def _fn(x, conv_state, kernel, query_start_loc, state_indices, distribution, d_conv):
        """Run the stateful ragged causal conv1d.

        Args:
            x: Packed token activations ``[total_tokens, dim]``.
            conv_state: Per-slot conv state ``[num_slots, dim, d_conv]``.
            kernel: Depthwise conv kernel ``[dim, d_conv]``.
            query_start_loc: Ragged query start offsets.
            state_indices: Per-sequence indices into the conv state.
            distribution: ``(decode_end, prefill_end, total)`` request layout.
            d_conv: Static conv window width.

        Returns:
            The conv output (first tuple element).
        """
        out = op_fn(
            x,
            conv_state,
            kernel,
            query_start_loc,
            state_indices,
            distribution,
            d_conv=d_conv,
            apply_silu=True,
            platform=platform,
        )
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _gdn_compute_schedule_v2_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap the GDN v2 schedule builder (XLA-only, no platform argument)."""
    del platform

    def _fn(query_start_loc, decode_tokens, num_valid_seqs, max_tokens, chunk_size):
        """Build the GDN v2 work-descriptor table.

        Args:
            query_start_loc: Ragged query start offsets.
            decode_tokens: Number of single-token decode requests at the head.
            num_valid_seqs: Number of live sequences.
            max_tokens: Static token budget sizing the table.
            chunk_size: Static recurrence chunk size.

        Returns:
            The schedule table (first tuple element).
        """
        out = op_fn(query_start_loc, decode_tokens, num_valid_seqs, max_tokens, chunk_size)
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _gdn_spec_window_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap the GDN speculative-window state scan with static head geometry."""

    def _fn(mixed_qkv, b, a, A_log, dt_bias, step_valid, recurrent_state, n_kq, n_v, d_k, d_v):
        """Run the speculative-window state scan.

        Args:
            mixed_qkv: Fused QKV rows ``[batch, steps, qkv_dim]``.
            b: Beta gate logits ``[batch, steps, n_v]``.
            a: Decay logits ``[batch, steps, n_v]``.
            A_log: Per-head log-decay parameters.
            dt_bias: Per-head dt bias.
            step_valid: Per-step validity mask.
            recurrent_state: Entry recurrent state ``[batch, n_v, d_k, d_v]``.
            n_kq: Static number of key/query heads.
            n_v: Static number of value heads.
            d_k: Static key head dim.
            d_v: Static value head dim.

        Returns:
            The stacked per-step states.
        """
        out = op_fn(
            mixed_qkv,
            b,
            a,
            A_log,
            dt_bias,
            step_valid,
            recurrent_state,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            platform=platform,
        )
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _ragged_gdr_v2_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap ragged gated delta rule v2 with static head geometry and chunking."""

    def _fn(
        mixed_qkv,
        b,
        a,
        recurrent_state,
        A_log,
        dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        has_initial_state,
        n_kq,
        n_v,
        d_k,
        d_v,
        chunk_size,
    ):
        """Run ragged gated delta rule v2 over a packed decode/prefill batch.

        Args:
            mixed_qkv: Fused QKV rows ``[total_tokens, qkv_dim]``.
            b: Beta gate logits ``[total_tokens, n_v]``.
            a: Decay logits ``[total_tokens, n_v]``.
            recurrent_state: Per-slot recurrent state pool.
            A_log: Per-head log-decay parameters.
            dt_bias: Per-head dt bias.
            query_start_loc: Ragged query start offsets.
            state_indices: Per-sequence indices into the state pool.
            distribution: ``(decode_end, prefill_end, total)`` request layout.
            has_initial_state: Per-sequence carried-state mask.
            n_kq: Static number of key/query heads.
            n_v: Static number of value heads.
            d_k: Static key head dim.
            d_v: Static value head dim.
            chunk_size: Static recurrence chunk size.

        Returns:
            The updated recurrent state (first tuple element).
        """
        out = op_fn(
            mixed_qkv,
            b,
            a,
            recurrent_state,
            A_log,
            dt_bias,
            query_start_loc,
            state_indices,
            distribution,
            has_initial_state,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            chunk_size=chunk_size,
            platform=platform,
        )
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _ragged_kda_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap ragged per-channel-decay KDA with static chunking, decay bound and platform."""

    def _fn(
        query,
        key,
        value,
        beta,
        decay,
        recurrent_state,
        query_start_loc,
        state_indices,
        has_initial_state,
        chunk_size,
        decay_lower_bound,
    ):
        """Run ragged KDA over a packed decode/prefill batch.

        The op returns ``(out, new_recurrent_state)``, but ``Benchmark`` synchronizes on a single array. Returning
        only ``out`` would leave the pool update unread, so a compiler could drop it from the timed program. One
        element of the new pool is therefore added to the output, which keeps the pool update reachable from the
        result. The pool is not donated here, so XLA may copy it first and the timed program can cost more than the
        in-place update the server performs.

        Args:
            query: Post-conv queries ``[total_tokens, num_heads, head_dim]``.
            key: Post-conv keys, shaped like ``query``.
            value: Post-conv values ``[total_tokens, num_heads, v_dim]``.
            beta: Write strengths ``[total_tokens, num_heads]``.
            decay: Per-channel log-decay, shaped like ``query``.
            recurrent_state: State pool ``[num_slots, num_heads, head_dim, v_dim]``.
            query_start_loc: Cumulative row offsets ``[num_rows + 1]``.
            state_indices: Pool slot of every row ``[num_rows]``.
            has_initial_state: Per-row flags; ``False`` rows start from a zero state.
            chunk_size: Static chunk length of the multi-token path.
            decay_lower_bound: Static promised lower bound of every log-decay.

        Returns:
            The fp32 output ``[total_tokens, num_heads, v_dim]`` plus one element of the updated pool.
        """
        out, new_state = op_fn(
            query,
            key,
            value,
            beta,
            decay,
            recurrent_state,
            query_start_loc,
            state_indices,
            has_initial_state,
            chunk_size=chunk_size,
            decay_lower_bound=decay_lower_bound,
            platform=platform,
        )
        return out + new_state[0, 0, 0, 0].astype(out.dtype)

    return _fn


def _ragged_kda_decode_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap the per-row KDA decode step with the static slot layout and platform."""

    def _fn(
        query,
        key,
        value,
        beta,
        decay,
        recurrent_state,
        state_indices,
        valid,
        has_initial_state,
        identity_slots,
    ):
        """Run one KDA decode step for every row.

        As in :func:`_ragged_kda_wrapper`, one element of the new pool is added to the output so that the pool
        update stays reachable from the result ``Benchmark`` synchronizes on. The pool is not donated here, so XLA
        copies it before the in-place TPU kernel and the timed program can cost more than the donated update the
        server runs.

        Args:
            query: Post-conv queries ``[num_rows, num_heads, head_dim]``.
            key: Post-conv keys, shaped like ``query``.
            value: Post-conv values ``[num_rows, num_heads, v_dim]``.
            beta: Write strengths ``[num_rows, num_heads]``.
            decay: Per-channel log-decay, shaped like ``query``.
            recurrent_state: State pool ``[num_slots, num_heads, head_dim, v_dim]``.
            state_indices: Pool slot of every row ``[num_rows]`` (unused with ``identity_slots``).
            valid: Rows that advance ``[num_rows]``.
            has_initial_state: Per-row flags; ``False`` rows start from a zero state.
            identity_slots: Static; pass ``state_indices=None`` (row ``r`` owns slot ``r``).

        Returns:
            The fp32 output ``[num_rows, num_heads, v_dim]`` plus one element of the updated pool.
        """
        out, new_state = op_fn(
            query,
            key,
            value,
            beta,
            decay,
            recurrent_state,
            None if identity_slots else state_indices,
            valid,
            has_initial_state,
            platform=platform,
        )
        return out + new_state[0, 0, 0, 0].astype(out.dtype)

    return _fn


def _cfgs_ragged_kda_conv_decode():
    """Generate serving-shaped configs for the fused KDA decode step (conv windows, conv, L2 norm, recurrence).

    One device's share of GLM-5.3-Flash at ep4 x tp4 (32 decode tokens, 4 heads, 128-wide keys and values, 32 slots in
    the identity slot layout), and a GLM-5-Next KDA layer at tensor parallel 4 (128 tokens, 16 heads, shuffled slots).
    """
    configs = [
        {"num_tokens": 32, "num_heads": 4, "head_dim": 128, "num_slots": 32, "identity_slots": True},
        {"num_tokens": 128, "num_heads": 16, "head_dim": 128, "num_slots": 128, "identity_slots": False},
    ]
    return _limit_configs(configs)


def _gen_ragged_kda_conv_decode_inputs(config: dict[str, Any]):
    """Generate one decode token per row for the fused KDA decode step.

    Every token advances its own slot from its carried windows and state (bf16 pools, as in eSurge serving).

    Args:
        config: Benchmark config. Reads ``num_tokens``, ``num_heads``, ``head_dim`` (key and value width),
            ``num_slots`` (at least ``num_tokens``), ``identity_slots`` and ``seed``.

    Returns:
        ``(query, key, value, beta, decay, wq, wk, wv, q_pool, k_pool, v_pool, recurrent_state, token_slots,
        token_init)``.
    """
    num_tokens = config.get("num_tokens", 32)
    num_heads = config.get("num_heads", 4)
    head_dim = config.get("head_dim", 128)
    num_slots = config.get("num_slots", 32)
    d_conv = 4
    dim = num_heads * head_dim
    dtype = _default_dtype()
    keys = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 9)
    query = jax.random.normal(keys[0], (num_tokens, dim), dtype=dtype)
    key_tensor = jax.random.normal(keys[1], (num_tokens, dim), dtype=dtype)
    value = jax.random.normal(keys[2], (num_tokens, dim), dtype=dtype)
    beta = jax.nn.sigmoid(jax.random.normal(keys[3], (num_tokens, num_heads), dtype=jnp.float32)).astype(dtype)
    decay = -5.0 * jax.nn.sigmoid(jax.random.normal(keys[4], (num_tokens, num_heads, head_dim), dtype=jnp.float32))
    weights = tuple(
        (0.5 * jax.random.normal(k, (dim, d_conv), dtype=jnp.float32)).astype(dtype)
        for k in jax.random.split(keys[5], 3)
    )
    pools = tuple(
        jax.random.normal(k, (num_slots, dim, d_conv), dtype=jnp.float32).astype(jnp.bfloat16)
        for k in jax.random.split(keys[6], 3)
    )
    state_shape = (num_slots, num_heads, head_dim, head_dim)
    recurrent_state = (jax.random.normal(keys[7], state_shape, dtype=jnp.float32) * 0.05).astype(jnp.bfloat16)
    if config.get("identity_slots", True):
        token_slots = jnp.arange(num_tokens, dtype=jnp.int32)
    else:
        token_slots = jax.random.permutation(keys[8], num_slots)[:num_tokens].astype(jnp.int32)
    token_init = jnp.ones((num_tokens,), dtype=jnp.bool_)
    return (query, key_tensor, value, beta, decay, *weights, *pools, recurrent_state, token_slots, token_init)


def _ragged_kda_conv_decode_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap the fused KDA decode step with the platform (conv weights and pools passed as separate arrays)."""

    def _fn(query, key, value, beta, decay, wq, wk, wv, cq, ck, cv, recurrent_state, token_slots, token_init):
        """Run one fused KDA decode step; one element of two updated pools is added so the writes stay reachable."""
        out, pools = op_fn(
            query,
            key,
            value,
            beta,
            decay,
            (wq, wk, wv),
            (cq, ck, cv),
            recurrent_state,
            token_slots,
            token_init,
            platform=platform,
        )
        return out + pools[0][0, 0, 0].astype(out.dtype) + pools[3][0, 0, 0, 0].astype(out.dtype)

    return _fn


def _cfgs_ragged_short_conv_decode():
    """Generate serving-shaped configs for single-token ragged short conv decode.

    Covers Inkling 2 Mini static residual short conv (``C=2304, d_conv=4``) and
    dynamic per-head short conv (``C=1024, H=8, d_conv=4`` and TP=4 ``C=256, H=2``).
    """
    configs = [
        {"num_tokens": 32, "channels": 2304, "num_heads": 0, "max_slots": 256, "d_conv": 4},
        {"num_tokens": 128, "channels": 2304, "num_heads": 0, "max_slots": 256, "d_conv": 4},
        {"num_tokens": 32, "channels": 1024, "num_heads": 8, "max_slots": 256, "d_conv": 4},
        {"num_tokens": 128, "channels": 256, "num_heads": 2, "max_slots": 256, "d_conv": 4},
    ]
    return _limit_configs(configs)


def _gen_ragged_short_conv_decode_inputs(config: dict[str, Any]):
    """Generate inputs for ``ragged_short_conv_decode``."""
    num_tokens = config.get("num_tokens", 32)
    channels = config.get("channels", 2304)
    num_heads = config.get("num_heads", 0)
    max_slots = max(config.get("max_slots", 256), num_tokens)
    d_conv = config.get("d_conv", 4)
    dtype = _default_dtype()
    keys = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 6)
    x = jax.random.normal(keys[0], (num_tokens, channels), dtype=dtype)
    conv_state = jax.random.normal(keys[1], (max_slots, channels, d_conv), dtype=dtype)
    token_slots = jax.random.permutation(keys[2], max_slots)[:num_tokens].astype(jnp.int32)
    weight = (0.5 * jax.random.normal(keys[3], (channels, d_conv), dtype=jnp.float32)).astype(dtype)
    dynamic_weight = (
        (0.5 * jax.random.normal(keys[4], (num_tokens, num_heads, d_conv), dtype=jnp.float32)).astype(dtype)
        if num_heads > 0
        else None
    )
    residual_scale = (0.5 * jax.random.normal(keys[5], (channels,), dtype=jnp.float32)).astype(dtype)
    return (x, conv_state, token_slots, weight, dynamic_weight, residual_scale)


def _ragged_short_conv_decode_wrapper(op_fn: Callable[..., Any], platform: str):
    """Wrap ``ragged_short_conv_decode`` with the benchmark platform."""

    def _fn(x, conv_state, token_slots, weight, dynamic_weight, residual_scale):
        out, updated_state = op_fn(
            x,
            conv_state,
            token_slots,
            weight,
            dynamic_weight=dynamic_weight,
            residual_scale=residual_scale,
            platform=platform,
        )
        return out + updated_state[0, 0, 0].astype(out.dtype)

    return _fn


SPECS: dict[str, OpBenchmarkSpec] = {
    "all_gather": OpBenchmarkSpec(
        op_name="all_gather",
        algorithm="all_gather",
        op_fn=ops.all_gather,
        input_generator=_gen_collective_inputs,
        configs=_cfgs_collective(),
        wrapper_factory=_collective_wrapper,
        static_kwargs=["axis_name"],
    ),
    "all_to_all": OpBenchmarkSpec(
        op_name="all_to_all",
        algorithm="all_to_all",
        op_fn=ops.all_to_all,
        input_generator=_gen_all_to_all_inputs,
        configs=_cfgs_collective(),
        wrapper_factory=_all_to_all_wrapper,
    ),
    "ragged_gather": OpBenchmarkSpec(
        op_name="ragged_gather",
        algorithm="ragged_gather",
        op_fn=ops.ragged_gather,
        input_generator=_gen_ragged_gather_inputs,
        configs=_cfgs_collective(),
        wrapper_factory=_ragged_gather_wrapper,
    ),
    "shared_expert_w8a8": OpBenchmarkSpec(
        op_name="shared_expert_w8a8",
        algorithm="shared_expert_w8a8",
        op_fn=ops.shared_expert_w8a8,
        input_generator=_gen_shared_expert_w8a8_inputs,
        configs=_cfgs_shared_expert_w8a8(),
        wrapper_factory=_shared_expert_w8a8_wrapper,
    ),
    "ragged_gather_reduce": OpBenchmarkSpec(
        op_name="ragged_gather_reduce",
        algorithm="ragged_gather_reduce",
        op_fn=ops.ragged_gather_reduce,
        input_generator=_gen_ragged_gather_reduce_inputs,
        configs=_cfgs_collective(),
        wrapper_factory=_ragged_gather_reduce_wrapper,
        static_kwargs=["reduce_group_size"],
    ),
    "all_reduce": OpBenchmarkSpec(
        op_name="all_reduce",
        algorithm="all_reduce",
        op_fn=ops.all_reduce,
        input_generator=_gen_collective_inputs,
        configs=_cfgs_collective(),
        wrapper_factory=_collective_wrapper,
        static_kwargs=["axis_name"],
    ),
    "reduce_scatter": OpBenchmarkSpec(
        op_name="reduce_scatter",
        algorithm="reduce_scatter",
        op_fn=ops.reduce_scatter,
        input_generator=_gen_collective_inputs,
        configs=_cfgs_collective(),
        wrapper_factory=_collective_wrapper,
        static_kwargs=["axis_name"],
    ),
    "all_gather_matmul": OpBenchmarkSpec(
        op_name="all_gather_matmul",
        algorithm="all_gather_matmul",
        op_fn=ops.all_gather_matmul,
        input_generator=_gen_all_gather_matmul_inputs,
        configs=_cfgs_collective_matmul(),
        wrapper_factory=_all_gather_matmul_wrapper,
        static_kwargs=["axis_name"],
    ),
    "attention": OpBenchmarkSpec(
        op_name="attention",
        algorithm="attention",
        op_fn=_attention_registry_op,
        input_generator=_gen_mha_inputs,
        configs=_cfgs_mha(),
        static_kwargs=["causal", "sliding_window"],
        wrapper_factory=_wrap_attention_like,
    ),
    "flash_attention": OpBenchmarkSpec(
        op_name="flash_attention",
        algorithm="flash_attention",
        op_fn=ops.flash_attention,
        input_generator=_gen_mha_inputs,
        configs=_cfgs_mha(),
        static_kwargs=["causal", "sliding_window"],
        wrapper_factory=_wrap_attention_like,
    ),
    "scaled_dot_product_attention": OpBenchmarkSpec(
        op_name="scaled_dot_product_attention",
        algorithm="scaled_dot_product_attention",
        op_fn=ops.scaled_dot_product_attention,
        input_generator=_gen_mha_inputs,
        configs=_cfgs_mha(),
        static_kwargs=["causal", "sliding_window"],
        wrapper_factory=_wrap_attention_like,
    ),
    "blocksparse_attention": OpBenchmarkSpec(
        op_name="blocksparse_attention",
        algorithm="blocksparse_attention",
        op_fn=ops.blocksparse_attention,
        input_generator=_gen_blocksparse_inputs,
        configs=_cfgs_blocksparse(),
        static_kwargs=["causal", "sliding_window"],
        wrapper_factory=_wrap_attention_like,
    ),
    "native_sparse_attention": OpBenchmarkSpec(
        op_name="native_sparse_attention",
        algorithm="native_sparse_attention",
        op_fn=ops.native_sparse_attention,
        input_generator=_gen_native_sparse_inputs,
        configs=_cfgs_native_sparse(),
        wrapper_factory=_native_sparse_wrapper,
    ),
    "apply_native_sparse_attention": OpBenchmarkSpec(
        op_name="apply_native_sparse_attention",
        algorithm="apply_native_sparse_attention",
        op_fn=_apply_native_sparse_op,
        input_generator=_gen_apply_native_sparse_inputs,
        configs=_cfgs_apply_native_sparse(),
        wrapper_factory=_apply_native_sparse_wrapper,
        static_kwargs=["block_size"],
    ),
    "decode_attention": OpBenchmarkSpec(
        op_name="decode_attention",
        algorithm="decode_attention",
        op_fn=ops.decode_attention,
        input_generator=_gen_decode_attention_inputs,
        configs=_cfgs_decode_attention(),
    ),
    "deepseek_attn": OpBenchmarkSpec(
        op_name="deepseek_attn",
        algorithm="deepseek_attn",
        op_fn=ops.deepseek_attn,
        input_generator=_gen_deepseek_inputs,
        configs=_cfgs_deepseek(),
        wrapper_factory=_deepseek_wrapper,
        static_kwargs=["index_topk", "causal"],
        bench_bwd=True,
    ),
    "flash_mla": OpBenchmarkSpec(
        op_name="flash_mla",
        algorithm="flash_mla",
        op_fn=ops.flash_mla,
        input_generator=_gen_flash_mla_inputs,
        configs=_cfgs_flash_mla(),
        wrapper_factory=_flash_mla_wrapper,
        static_kwargs=["causal", "sliding_window"],
        bench_bwd=True,
    ),
    "ragged_decode_attention": OpBenchmarkSpec(
        op_name="ragged_decode_attention",
        algorithm="ragged_decode_attention",
        op_fn=ops.ragged_decode_attention,
        input_generator=_gen_ragged_decode_inputs,
        configs=_cfgs_ragged_decode(),
    ),
    "page_attention": OpBenchmarkSpec(
        op_name="page_attention",
        algorithm="page_attention",
        op_fn=ops.page_attention,
        input_generator=_gen_page_attention_inputs,
        configs=_cfgs_page_attention(),
        wrapper_factory=_page_attention_wrapper,
    ),
    "prefill_page_attention": OpBenchmarkSpec(
        op_name="prefill_page_attention",
        algorithm="prefill_page_attention",
        op_fn=ops.prefill_page_attention,
        input_generator=_gen_prefill_page_attention_inputs,
        configs=_cfgs_prefill_page_attention(),
    ),
    "chunked_prefill_paged_decode": OpBenchmarkSpec(
        op_name="chunked_prefill_paged_decode",
        algorithm="chunked_prefill_paged_decode",
        op_fn=ops.chunked_prefill_paged_decode,
        input_generator=_gen_chunked_prefill_inputs,
        configs=_cfgs_chunked_prefill(),
    ),
    "ragged_page_attention_v2": OpBenchmarkSpec(
        op_name="ragged_page_attention_v2",
        algorithm="ragged_page_attention_v2",
        op_fn=ops.ragged_page_attention_v2,
        input_generator=_gen_rpa_v2_inputs,
        configs=_cfgs_rpa_v2(),
    ),
    "ragged_page_attention_v3": OpBenchmarkSpec(
        op_name="ragged_page_attention_v3",
        algorithm="ragged_page_attention_v3",
        op_fn=ops.ragged_page_attention_v3,
        input_generator=_gen_rpa_v3_inputs,
        configs=_cfgs_rpa_v3(),
    ),
    "ragged_page_attention_v2_turboquant": OpBenchmarkSpec(
        op_name="ragged_page_attention_v2_turboquant",
        algorithm="ragged_page_attention_v2_turboquant",
        op_fn=ops.ragged_page_attention_v2_turboquant,
        input_generator=_gen_rpa_v2_turboquant_inputs,
        configs=_cfgs_rpa_turboquant(),
        wrapper_factory=_rpa_v2_turboquant_wrapper,
        static_kwargs=["qjl_dim"],
    ),
    "ragged_page_attention_v3_turboquant": OpBenchmarkSpec(
        op_name="ragged_page_attention_v3_turboquant",
        algorithm="ragged_page_attention_v3_turboquant",
        op_fn=ops.ragged_page_attention_v3_turboquant,
        input_generator=_gen_rpa_v3_turboquant_inputs,
        configs=_cfgs_rpa_turboquant(),
        wrapper_factory=_rpa_v3_turboquant_wrapper,
        static_kwargs=["qjl_dim"],
    ),
    "unified_attention": OpBenchmarkSpec(
        op_name="unified_attention",
        algorithm="unified_attention",
        op_fn=ops.unified_attention,
        input_generator=_gen_unified_inputs,
        configs=_cfgs_unified(),
    ),
    "multi_latent_ragged_page_attention": OpBenchmarkSpec(
        op_name="multi_latent_ragged_page_attention",
        algorithm="multi_latent_ragged_page_attention",
        op_fn=ops.multi_latent_ragged_page_attention,
        input_generator=_gen_mla_ragged_inputs,
        configs=_cfgs_mla_ragged(),
        wrapper_factory=_mla_ragged_wrapper,
        static_kwargs=["softmax_scale", "sliding_window", "logits_soft_cap"],
    ),
    "multi_latent_ragged_page_attention_v2": OpBenchmarkSpec(
        op_name="multi_latent_ragged_page_attention_v2",
        algorithm="multi_latent_ragged_page_attention_v2",
        op_fn=ops.multi_latent_ragged_page_attention_v2,
        input_generator=_gen_mla_ragged_inputs,
        configs=_cfgs_mla_ragged(),
        wrapper_factory=_mla_ragged_wrapper,
        static_kwargs=["softmax_scale", "sliding_window", "logits_soft_cap"],
    ),
    "gla_attention": OpBenchmarkSpec(
        op_name="gla_attention",
        algorithm="gla",
        op_fn=ops.gla_attention,
        input_generator=_gen_gla_inputs,
        configs=_cfgs_mha(),
    ),
    "kda": OpBenchmarkSpec(
        op_name="kda",
        algorithm="kda",
        op_fn=ops.kernel_delta_attention,
        input_generator=_gen_kernel_delta_inputs,
        configs=_cfgs_kernel_delta(),
        wrapper_factory=_registry_wrapper("kda"),
    ),
    "recurrent_attention": OpBenchmarkSpec(
        op_name="recurrent_attention",
        algorithm="recurrent",
        op_fn=ops.recurrent_attention,
        input_generator=_gen_recurrent_inputs,
        configs=_cfgs_mha(),
    ),
    "kernel_delta_attention": OpBenchmarkSpec(
        op_name="kernel_delta_attention",
        algorithm="kernel_delta_attention",
        op_fn=ops.kernel_delta_attention,
        input_generator=_gen_kernel_delta_inputs,
        configs=_cfgs_kernel_delta(),
    ),
    "gated_delta_rule": OpBenchmarkSpec(
        op_name="gated_delta_rule",
        algorithm="gated_delta_rule",
        op_fn=ops.gated_delta_rule,
        input_generator=_gen_gdr_inputs,
        configs=_cfgs_gdr(),
        bench_bwd=True,
    ),
    "gated_delta_rule_high_padding": OpBenchmarkSpec(
        op_name="gated_delta_rule_high_padding",
        algorithm="gated_delta_rule",
        op_fn=ops.gated_delta_rule,
        input_generator=_gen_gdr_high_padding_inputs,
        configs=_cfgs_gdr_high_padding(),
        wrapper_factory=_gdr_high_padding_wrapper,
        static_kwargs=["chunk_size", "use_chunked"],
    ),
    "gated_delta_rule_decode_fused": OpBenchmarkSpec(
        op_name="gated_delta_rule_decode_fused",
        algorithm="gated_delta_rule",
        op_fn=ops.gated_delta_rule,
        input_generator=_gen_gdr_decode_fused_inputs,
        configs=_cfgs_gdr_decode_fused(),
        wrapper_factory=_gdr_decode_fused_wrapper,
    ),
    "lightning_attention": OpBenchmarkSpec(
        op_name="lightning_attention",
        algorithm="lightning_attn",
        op_fn=ops.lightning_attention,
        input_generator=_gen_lightning_inputs,
        configs=_cfgs_lightning(),
        wrapper_factory=_lightning_wrapper,
        static_kwargs=["layer_idx", "num_layers"],
    ),
    "ring_attention": OpBenchmarkSpec(
        op_name="ring_attention",
        algorithm="ring_attention",
        op_fn=ops.ring_attention,
        input_generator=_gen_mha_inputs,
        configs=_cfgs_mha(),
        static_kwargs=["causal", "sliding_window"],
        wrapper_factory=_wrap_attention_like,
    ),
    "grouped_matmul": OpBenchmarkSpec(
        op_name="grouped_matmul",
        algorithm="grouped_matmul",
        op_fn=ops.grouped_matmul,
        input_generator=_gen_grouped_matmul_inputs,
        configs=_cfgs_grouped_matmul(),
    ),
    "grouped_matmulv2": OpBenchmarkSpec(
        op_name="grouped_matmulv2",
        algorithm="grouped_matmulv2",
        op_fn=ops.grouped_matmul,
        input_generator=_gen_grouped_matmul_inputs,
        configs=_cfgs_grouped_matmul(),
        wrapper_factory=_grouped_matmul_v2_wrapper,
    ),
    "grouped_matmulv3": OpBenchmarkSpec(
        op_name="grouped_matmulv3",
        algorithm="grouped_matmulv3",
        op_fn=ops.grouped_matmul,
        input_generator=_gen_grouped_matmul_v3_inputs,
        configs=_cfgs_grouped_matmul_v3(),
        wrapper_factory=_grouped_matmul_v3_wrapper,
        static_kwargs=["transpose_rhs"],
    ),
    "quantized_matmul": OpBenchmarkSpec(
        op_name="quantized_matmul",
        algorithm="quantized_matmul",
        op_fn=ops.quantized_matmul,
        input_generator=_gen_quantized_matmul_inputs,
        configs=_cfgs_quantized_matmul(),
        wrapper_factory=_quantized_wrapper,
        static_kwargs=["mode"],
        bench_bwd=True,
    ),
    "mhc_coefficients": OpBenchmarkSpec(
        op_name="mhc_coefficients",
        algorithm="mhc_coefficients",
        op_fn=ops.mhc_coefficients,
        input_generator=_gen_mhc_coefficients_inputs,
        configs=_cfgs_mhc_coefficients(),
        wrapper_factory=_mhc_coefficients_wrapper,
        static_kwargs=["hc_mult", "n_iters", "eps"],
        bench_bwd=True,
    ),
    "mhc_collapse": OpBenchmarkSpec(
        op_name="mhc_collapse",
        algorithm="mhc_collapse",
        op_fn=ops.mhc_collapse,
        input_generator=_gen_mhc_collapse_inputs,
        configs=_cfgs_mhc_collapse(),
        wrapper_factory=_mhc_collapse_wrapper,
        bench_bwd=True,
    ),
    "mhc_expand": OpBenchmarkSpec(
        op_name="mhc_expand",
        algorithm="mhc_expand",
        op_fn=ops.mhc_expand,
        input_generator=_gen_mhc_expand_inputs,
        configs=_cfgs_mhc_expand(),
        wrapper_factory=_mhc_expand_wrapper,
        bench_bwd=True,
    ),
    "mhc_decode_read": OpBenchmarkSpec(
        op_name="mhc_decode_read",
        algorithm="mhc_decode_read",
        op_fn=ops.mhc_decode_read,
        input_generator=_gen_mhc_decode_read_inputs,
        configs=_cfgs_mhc_decode(),
        wrapper_factory=_mhc_decode_read_wrapper,
    ),
    "mhc_decode_write": OpBenchmarkSpec(
        op_name="mhc_decode_write",
        algorithm="mhc_decode_write",
        op_fn=ops.mhc_decode_write,
        input_generator=_gen_mhc_decode_write_inputs,
        configs=_cfgs_mhc_decode(),
        wrapper_factory=_mhc_decode_write_wrapper,
    ),
    "sinkhorn_knopp": OpBenchmarkSpec(
        op_name="sinkhorn_knopp",
        algorithm="sinkhorn_knopp",
        op_fn=ops.sinkhorn_knopp,
        input_generator=_gen_sinkhorn_knopp_inputs,
        configs=_cfgs_sinkhorn_knopp(),
        wrapper_factory=_sinkhorn_knopp_wrapper,
        static_kwargs=["n_iters", "eps"],
        bench_bwd=True,
    ),
    "topk": OpBenchmarkSpec(
        op_name="topk",
        algorithm="topk",
        op_fn=ops.topk,
        input_generator=_gen_topk_inputs,
        configs=_cfgs_topk(),
        wrapper_factory=_topk_wrapper,
        static_kwargs=["k", "mode"],
    ),
    "mean_pooling": OpBenchmarkSpec(
        op_name="mean_pooling",
        algorithm="mean_pooling",
        op_fn=ops.mean_pooling,
        input_generator=_gen_simple_seq_inputs,
        configs=_cfgs_mean_pooling(),
    ),
    "fused_cross_entropy": OpBenchmarkSpec(
        op_name="fused_cross_entropy",
        algorithm="fused_cross_entropy",
        op_fn=ops.fused_cross_entropy,
        input_generator=_gen_fused_cross_entropy_inputs,
        configs=_cfgs_fused_cross_entropy(),
        wrapper_factory=_fused_cross_entropy_wrapper,
        static_kwargs=["reduction"],
        bench_bwd=True,
    ),
    "fused_kl_divergence": OpBenchmarkSpec(
        op_name="fused_kl_divergence",
        algorithm="fused_kl_divergence",
        op_fn=ops.fused_kl_divergence,
        input_generator=_gen_fused_kl_divergence_inputs,
        configs=_cfgs_fused_kl_divergence(),
        wrapper_factory=_fused_kl_divergence_wrapper,
        static_kwargs=["reduction", "direction"],
        bench_bwd=True,
    ),
    "rwkv4": OpBenchmarkSpec(
        op_name="rwkv4",
        algorithm="rwkv4",
        op_fn=ops.rwkv4,
        input_generator=_gen_rwkv4_inputs,
        configs=_cfgs_rwkv4(),
    ),
    "rwkv6": OpBenchmarkSpec(
        op_name="rwkv6",
        algorithm="rwkv6",
        op_fn=ops.rwkv6,
        input_generator=_gen_rwkv6_inputs,
        configs=_cfgs_rwkv6(),
    ),
    "rwkv7": OpBenchmarkSpec(
        op_name="rwkv7",
        algorithm="rwkv7",
        op_fn=ops.rwkv7,
        input_generator=_gen_rwkv7_inputs,
        configs=_cfgs_rwkv7(),
    ),
    "rwkv7_mul": OpBenchmarkSpec(
        op_name="rwkv7_mul",
        algorithm="rwkv7_mul",
        op_fn=ops.rwkv7_mul,
        input_generator=_gen_rwkv7_mul_inputs,
        configs=_cfgs_rwkv7_mul(),
    ),
    "ragged_gated_delta_rule": OpBenchmarkSpec(
        op_name="ragged_gated_delta_rule",
        algorithm="ragged_gated_delta_rule",
        op_fn=ops.ragged_gated_delta_rule,
        input_generator=_gen_ragged_gdr_inputs,
        configs=_cfgs_ragged_gdr(),
        wrapper_factory=_ragged_gdr_wrapper,
        static_kwargs=["chunk_size", "use_qk_l2norm"],
    ),
    "ragged_gated_delta_rule_decode_fused": OpBenchmarkSpec(
        op_name="ragged_gated_delta_rule_decode_fused",
        algorithm="ragged_gated_delta_rule",
        op_fn=ops.ragged_gated_delta_rule,
        input_generator=_gen_ragged_gdr_decode_fused_inputs,
        configs=_cfgs_ragged_gdr_decode_fused(),
        wrapper_factory=_ragged_gdr_decode_fused_wrapper,
        static_kwargs=["chunk_size", "use_qk_l2norm"],
    ),
    "reduce_scatter_matmul": OpBenchmarkSpec(
        op_name="reduce_scatter_matmul",
        algorithm="reduce_scatter_matmul",
        op_fn=ops.reduce_scatter_matmul,
        input_generator=_gen_reduce_scatter_matmul_inputs,
        configs=_cfgs_collective_matmul(),
        wrapper_factory=_reduce_scatter_matmul_wrapper,
        static_kwargs=["axis_name"],
    ),
    "state_space_v1": OpBenchmarkSpec(
        op_name="state_space_v1",
        algorithm="state_space_v1",
        op_fn=ops.state_space_v1,
        input_generator=_gen_state_space_v1_inputs,
        configs=_cfgs_state_space_v1(),
    ),
    "mamba1": OpBenchmarkSpec(
        op_name="mamba1",
        algorithm="mamba1",
        op_fn=ops.state_space_v1,
        input_generator=_gen_state_space_v1_inputs,
        configs=_cfgs_state_space_v1(),
        wrapper_factory=_registry_wrapper("mamba1"),
    ),
    "ssm1": OpBenchmarkSpec(
        op_name="ssm1",
        algorithm="ssm1",
        op_fn=ops.state_space_v1,
        input_generator=_gen_state_space_v1_inputs,
        configs=_cfgs_state_space_v1(),
        wrapper_factory=_registry_wrapper("ssm1"),
    ),
    "state_space_v2": OpBenchmarkSpec(
        op_name="state_space_v2",
        algorithm="state_space_v2",
        op_fn=ops.state_space_v2,
        input_generator=_gen_state_space_v2_inputs,
        configs=_cfgs_state_space_v2(),
    ),
    "mamba2": OpBenchmarkSpec(
        op_name="mamba2",
        algorithm="mamba2",
        op_fn=ops.state_space_v2,
        input_generator=_gen_state_space_v2_inputs,
        configs=_cfgs_state_space_v2(),
        wrapper_factory=_registry_wrapper("mamba2"),
    ),
    "ssm2": OpBenchmarkSpec(
        op_name="ssm2",
        algorithm="ssm2",
        op_fn=ops.state_space_v2,
        input_generator=_gen_state_space_v2_inputs,
        configs=_cfgs_state_space_v2(),
        wrapper_factory=_registry_wrapper("ssm2"),
    ),
    "channelwise_quantized_matmul": OpBenchmarkSpec(
        op_name="channelwise_quantized_matmul",
        algorithm="channelwise_quantized_matmul",
        op_fn=ops.channelwise_quantized_matmul,
        input_generator=_gen_channelwise_quantized_matmul_inputs,
        configs=_cfgs_channelwise_quantized_matmul(),
        wrapper_factory=_channelwise_qmm_wrapper,
        static_kwargs=["quantize_activations"],
    ),
    "packed_int4_gemv": OpBenchmarkSpec(
        op_name="packed_int4_gemv",
        algorithm="packed_int4_gemv",
        op_fn=ops.channelwise_quantized_matmul,
        input_generator=_gen_packed_int4_gemv_inputs,
        configs=_cfgs_packed_int4_gemv(),
        wrapper_factory=_registry_wrapper("packed_int4_gemv"),
    ),
    "w4a4_gemv": OpBenchmarkSpec(
        op_name="w4a4_gemv",
        algorithm="w4a4_gemv",
        op_fn=ops.channelwise_quantized_matmul,
        input_generator=_gen_w4a4_gemv_inputs,
        configs=_cfgs_packed_int4_gemv(),
        wrapper_factory=_registry_wrapper("w4a4_gemv"),
    ),
    "grouped_matmul_channelwise": OpBenchmarkSpec(
        op_name="grouped_matmul_channelwise",
        algorithm="grouped_matmul_channelwise",
        op_fn=ops.grouped_matmul_channelwise,
        input_generator=_gen_grouped_matmul_channelwise_inputs,
        configs=_cfgs_grouped_matmul_channelwise(),
        wrapper_factory=_grouped_matmul_channelwise_wrapper,
        static_kwargs=["activation_bits"],
    ),
    "grouped_matmul_quant": OpBenchmarkSpec(
        op_name="grouped_matmul_quant",
        algorithm="grouped_matmul_quant",
        op_fn=ops.grouped_matmul,
        input_generator=_gen_grouped_matmul_quant_inputs,
        configs=_cfgs_grouped_matmul_quant(),
        wrapper_factory=_registry_wrapper("grouped_matmul_quant"),
    ),
    "grouped_matmul_w8a8": OpBenchmarkSpec(
        op_name="grouped_matmul_w8a8",
        algorithm="grouped_matmul_w8a8",
        op_fn=ops.grouped_matmul_w8a8,
        input_generator=_gen_grouped_matmul_quant_inputs,
        configs=_cfgs_grouped_matmul_quant(),
        needs_platform=False,
    ),
    "fused_mlp": OpBenchmarkSpec(
        op_name="fused_mlp",
        algorithm="fused_mlp",
        op_fn=ops.fused_mlp,
        input_generator=_gen_fused_mlp_inputs,
        configs=_cfgs_fused_mlp(),
        bench_bwd=True,
    ),
    "fused_mlp_bf16": OpBenchmarkSpec(
        op_name="fused_mlp_bf16",
        algorithm="fused_mlp_bf16",
        op_fn=ops.fused_mlp,
        input_generator=_gen_fused_mlp_bf16_inputs,
        configs=_cfgs_fused_mlp(),
        wrapper_factory=_registry_wrapper("fused_mlp_bf16"),
    ),
    "fused_mlp_w4a4": OpBenchmarkSpec(
        op_name="fused_mlp_w4a4",
        algorithm="fused_mlp_w4a4",
        op_fn=ops.fused_mlp,
        input_generator=_gen_fused_mlp_w4a4_inputs,
        configs=_cfgs_fused_mlp_w4a4(),
        wrapper_factory=_registry_wrapper("fused_mlp_w4a4"),
    ),
    "compressed_window_attention": OpBenchmarkSpec(
        op_name="compressed_window_attention",
        algorithm="compressed_window_attention",
        op_fn=ops.compressed_window_attention,
        input_generator=_gen_compressed_window_inputs,
        configs=_cfgs_compressed_window_attention(),
        wrapper_factory=_compressed_window_wrapper,
        bench_bwd=True,
    ),
    "compressed_window_decode": OpBenchmarkSpec(
        op_name="compressed_window_decode",
        algorithm="compressed_window_decode",
        op_fn=ops.compressed_window_decode,
        input_generator=_gen_compressed_window_inputs,
        configs=_cfgs_compressed_window_decode(),
        wrapper_factory=_compressed_window_wrapper,
    ),
    "fused_conv_decode": OpBenchmarkSpec(
        op_name="fused_conv_decode",
        algorithm="fused_conv_decode",
        op_fn=ops.fused_conv_decode,
        input_generator=_gen_fused_conv_decode_inputs,
        configs=_cfgs_fused_conv_decode(),
        wrapper_factory=_fused_conv_decode_wrapper,
        static_kwargs=["d_conv"],
    ),
    "ragged_causal_conv1d": OpBenchmarkSpec(
        op_name="ragged_causal_conv1d",
        algorithm="ragged_causal_conv1d",
        op_fn=ops.ragged_causal_conv1d,
        input_generator=_gen_ragged_causal_conv1d_inputs,
        configs=_cfgs_ragged_causal_conv1d(),
        wrapper_factory=_ragged_causal_conv1d_wrapper,
        static_kwargs=["d_conv"],
    ),
    "gated_delta_rule_grouped_decode": OpBenchmarkSpec(
        op_name="gated_delta_rule_grouped_decode",
        algorithm="gated_delta_rule_grouped_decode",
        op_fn=ops.gated_delta_rule_grouped_decode,
        input_generator=_gen_gdr_grouped_decode_inputs,
        configs=_cfgs_gdr_grouped_decode(),
    ),
    "gdn_compute_schedule_v2": OpBenchmarkSpec(
        op_name="gdn_compute_schedule_v2",
        algorithm="gdn_compute_schedule_v2",
        op_fn=ops.gdn_compute_schedule_v2,
        input_generator=_gen_gdn_compute_schedule_v2_inputs,
        configs=_cfgs_gdn_compute_schedule_v2(),
        wrapper_factory=_gdn_compute_schedule_v2_wrapper,
        static_kwargs=["max_tokens", "chunk_size"],
    ),
    "gdn_spec_window_states": OpBenchmarkSpec(
        op_name="gdn_spec_window_states",
        algorithm="gdn_spec_window_states",
        op_fn=ops.gdn_spec_window_states,
        input_generator=_gen_gdn_spec_window_inputs,
        configs=_cfgs_gdn_spec_window(),
        wrapper_factory=_gdn_spec_window_wrapper,
        static_kwargs=["n_kq", "n_v", "d_k", "d_v"],
    ),
    "ragged_gated_delta_rule_v2": OpBenchmarkSpec(
        op_name="ragged_gated_delta_rule_v2",
        algorithm="ragged_gated_delta_rule_v2",
        op_fn=ops.ragged_gated_delta_rule_v2,
        input_generator=_gen_ragged_gdr_v2_inputs,
        configs=_cfgs_ragged_gdr_v2(),
        wrapper_factory=_ragged_gdr_v2_wrapper,
        static_kwargs=["n_kq", "n_v", "d_k", "d_v", "chunk_size"],
    ),
    "ragged_kda": OpBenchmarkSpec(
        op_name="ragged_kda",
        algorithm="ragged_kda",
        op_fn=ops.ragged_kda,
        input_generator=_gen_ragged_kda_inputs,
        configs=_cfgs_ragged_kda(),
        wrapper_factory=_ragged_kda_wrapper,
        static_kwargs=["chunk_size", "decay_lower_bound"],
    ),
    "ragged_kda_decode": OpBenchmarkSpec(
        op_name="ragged_kda_decode",
        algorithm="ragged_kda_decode",
        op_fn=ops.ragged_kda_decode,
        input_generator=_gen_ragged_kda_decode_inputs,
        configs=_cfgs_ragged_kda_decode(),
        wrapper_factory=_ragged_kda_decode_wrapper,
        static_kwargs=["identity_slots"],
    ),
    "ragged_kda_conv_decode": OpBenchmarkSpec(
        op_name="ragged_kda_conv_decode",
        algorithm="ragged_kda_conv_decode",
        op_fn=ops.ragged_kda_conv_decode,
        input_generator=_gen_ragged_kda_conv_decode_inputs,
        configs=_cfgs_ragged_kda_conv_decode(),
        wrapper_factory=_ragged_kda_conv_decode_wrapper,
    ),
    "ragged_short_conv_decode": OpBenchmarkSpec(
        op_name="ragged_short_conv_decode",
        algorithm="ragged_short_conv_decode",
        op_fn=ops.ragged_short_conv_decode,
        input_generator=_gen_ragged_short_conv_decode_inputs,
        configs=_cfgs_ragged_short_conv_decode(),
        wrapper_factory=_ragged_short_conv_decode_wrapper,
    ),
    "relative_bias_attention": OpBenchmarkSpec(
        op_name="relative_bias_attention",
        algorithm="relative_bias_attention",
        op_fn=ops.relative_bias_attention,
        input_generator=_gen_relative_bias_attention_inputs,
        configs=_cfgs_relative_bias_attention(),
        wrapper_factory=_relative_bias_attention_wrapper,
        static_kwargs=["sliding_window"],
        bench_bwd=True,
    ),
    "relative_bias_ragged_page_attention": OpBenchmarkSpec(
        op_name="relative_bias_ragged_page_attention",
        algorithm="relative_bias_ragged_page_attention",
        op_fn=ops.relative_bias_ragged_page_attention,
        input_generator=_gen_relative_bias_rpa_inputs,
        configs=_cfgs_relative_bias_ragged_page_attention(),
        wrapper_factory=_relative_bias_rpa_wrapper,
        static_kwargs=["sliding_window"],
    ),
}


def _cfgs_causal_conv1d():
    return [
        {"batch": 2, "seq": 512, "dim": 256, "width": 4, "dilation": 1},
        {"batch": 4, "seq": 1024, "dim": 512, "width": 4, "dilation": 1},
    ]


def _gen_causal_conv1d_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 3)
    x = jax.random.normal(k1, (config["batch"], config["seq"], config["dim"]), dtype=dtype)
    weight = jax.random.normal(k2, (config["dim"], config["width"]), dtype=dtype)
    bias = jax.random.normal(k3, (config["dim"],), dtype=dtype)
    return (x, weight, bias)


def _cfgs_alibi_blockwise_attention():
    return [
        {"batch": 2, "q_len": 256, "kv_len": 256, "qheads": 8, "kvheads": 8, "dim": 64},
        {"batch": 2, "q_len": 512, "kv_len": 512, "qheads": 16, "kvheads": 4, "dim": 128},
    ]


def _gen_alibi_blockwise_attention_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 3)
    q = jax.random.normal(k1, (config["batch"], config["q_len"], config["qheads"], config["dim"]), dtype=dtype)
    k = jax.random.normal(k2, (config["batch"], config["kv_len"], config["kvheads"], config["dim"]), dtype=dtype)
    v = jax.random.normal(k3, (config["batch"], config["kv_len"], config["kvheads"], config["dim"]), dtype=dtype)
    slopes = jnp.asarray([2.0 ** (-8.0 * (i + 1) / config["qheads"]) for i in range(config["qheads"])], jnp.float32)
    return (q, k, v, slopes)


def _alibi_blockwise_wrapper(op_fn: Callable[..., Any], platform: str):
    def _fn(q, k, v, slopes):
        return op_fn(q, k, v, alibi_slopes=slopes, causal=True, platform=platform)

    return _fn


def _cfgs_packed_compressed_window_attention():
    return [
        {"batch": 2, "heads": 8, "seq": 256, "entries": 64, "dim": 64, "k": 16, "window": 64},
        {"batch": 2, "heads": 16, "seq": 512, "entries": 128, "dim": 128, "k": 32, "window": 128},
    ]


def _gen_packed_compressed_window_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    b, h, s, ent, d, k = (
        config["batch"],
        config["heads"],
        config["seq"],
        config["entries"],
        config["dim"],
        config["k"],
    )
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 4)
    q = jax.random.normal(k1, (b, h, s, d), dtype=dtype)
    kv = jax.random.normal(k2, (b, s + ent, d), dtype=dtype)
    sinks = jax.random.normal(k3, (h,), dtype=jnp.float32) * 0.1
    token_valid = jnp.ones((b, s), dtype=jnp.bool_)
    q_seg = (jnp.arange(s, dtype=jnp.int32)[None, :] // max(1, s // 2)) * jnp.ones((b, 1), dtype=jnp.int32)
    entry_topk = jax.random.randint(k4, (b, s, k), 0, ent, dtype=jnp.int32)
    return (q, kv, sinks, token_valid, q_seg, entry_topk, config["window"])


def _packed_compressed_window_wrapper(op_fn: Callable[..., Any], platform: str):
    def _fn(q, kv, sinks, token_valid, q_seg, entry_topk, window):
        return op_fn(
            q,
            kv,
            sinks,
            token_valid,
            q_segment_ids=q_seg,
            entry_topk=entry_topk,
            window=window,
            platform=platform,
        )

    return _fn


def _cfgs_sparse_selected_attention():
    return [
        {"batch": 1, "seq": 512, "heads": 8, "kv_heads": 8, "dim": 128, "v_dim": 128},
        {"batch": 1, "seq": 1024, "heads": 16, "kv_heads": 4, "dim": 128, "v_dim": 128},
    ]


def _gen_sparse_selected_attention_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    b, s, h, hkv, dk, dv = (
        config["batch"],
        config["seq"],
        config["heads"],
        config["kv_heads"],
        config["dim"],
        config["v_dim"],
    )
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 3)
    q = jax.random.normal(k1, (b, s, h, dk), dtype=dtype)
    k = jax.random.normal(k2, (b, s, hkv, dk), dtype=dtype)
    v = jax.random.normal(k3, (b, s, hkv, dv), dtype=dtype)
    qi = jnp.arange(s)[:, None]
    ki = jnp.arange(s)[None, :]
    mask = jnp.broadcast_to(((ki <= qi) & (ki >= qi - 128))[None, :, :], (b, s, s))
    return (q, k, v, mask)


def _cfgs_kda_chunk_local():
    return [
        {"batch": 2, "chunks": 8, "heads": 8, "chunk_size": 64, "dim": 128},
    ]


def _gen_kda_chunk_local_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    shape = (config["batch"], config["chunks"], config["heads"], config["chunk_size"], config["dim"])
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 4)
    k_beta = jax.random.normal(k1, shape, dtype=dtype)
    key = jax.random.normal(k2, shape, dtype=dtype)
    query = jax.random.normal(k3, shape, dtype=dtype)
    g = -jnp.abs(jax.random.normal(k4, shape, dtype=jnp.float32)) * 0.05
    g_cumsum = jnp.cumsum(g, axis=-2)
    return (k_beta, key, query, g_cumsum)


def _tuple_first_wrapper(op_fn: Callable[..., Any], platform: str):
    def _fn(*args):
        out = op_fn(*args, platform=platform)
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _cfgs_paged_pool_topk():
    return [
        {"rows": 64, "heads": 8, "dim": 128, "pages": 64, "pools_per_page": 16, "seqs": 8, "k": 32},
    ]


def _gen_paged_pool_topk_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    rows, h, d = config["rows"], config["heads"], config["dim"]
    pages, ppp, seqs, k = config["pages"], config["pools_per_page"], config["seqs"], config["k"]
    pages_per_seq = pages // seqs
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 3)
    query = jax.random.normal(k1, (rows, h, d), dtype=dtype)
    head_weights = jax.random.normal(k2, (rows, h), dtype=jnp.float32) * 0.1
    pool_pages = jax.random.normal(k3, (pages, ppp, d), dtype=dtype)
    block_tables = jnp.arange(seqs * pages_per_seq, dtype=jnp.int32).reshape(seqs, pages_per_seq)
    seq_ids = jnp.arange(rows, dtype=jnp.int32) % seqs
    num_pools = jnp.full((rows,), pages_per_seq * ppp, dtype=jnp.int32)
    return (query, head_weights, pool_pages, block_tables, seq_ids, num_pools, k, float(d**-0.5))


def _paged_pool_topk_wrapper(op_fn: Callable[..., Any], platform: str):
    def _fn(query, head_weights, pool_pages, block_tables, seq_ids, num_pools, k, sm_scale):
        return op_fn(
            query,
            head_weights,
            pool_pages,
            block_tables,
            seq_ids,
            num_pools,
            k=k,
            sm_scale=sm_scale,
            platform=platform,
        )

    return _fn


def _cfgs_direct_moe_decode():
    return [
        {"tokens": 1, "hidden": 2688, "inter": 1856, "experts": 128, "k": 6, "activation": "relu2"},
        {"tokens": 4, "hidden": 2688, "inter": 1856, "experts": 128, "k": 6, "activation": "relu2"},
        {"tokens": 1, "hidden": 4096, "inter": 1536, "experts": 128, "k": 8, "activation": "swiglu"},
        {"tokens": 32, "hidden": 2048, "inter": 512, "experts": 512, "k": 10, "activation": "swiglu"},
    ]


def _gen_direct_moe_decode_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    t = config["tokens"]
    h = config["hidden"]
    inter = config["inter"]
    e = config["experts"]
    k = config["k"]
    act = config.get("activation", "swiglu")
    n_up = 2 * inter if act in ("swiglu", "geglu") else inter
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 5)
    x = jax.random.normal(k1, (t, h), dtype=dtype)
    topk_ids = jax.random.randint(k2, (t, k), 0, e, dtype=jnp.int32)
    topk_weights = jax.nn.softmax(jax.random.normal(k3, (t, k), dtype=jnp.float32), axis=-1)
    w_up = jax.random.normal(k4, (e, h, n_up), dtype=dtype) * 0.02
    w_down = jax.random.normal(k5, (e, inter, h), dtype=dtype) * 0.02
    return (x, topk_ids, topk_weights, w_up, w_down, act)


def _direct_moe_decode_wrapper(op_fn: Callable[..., Any], platform: str):
    def _fn(x, topk_ids, topk_weights, w_up, w_down, activation):
        return op_fn(x, topk_ids, topk_weights, w_up, w_down, activation=activation, platform=platform)

    return _fn


def _cfgs_ragged_ssm2():
    return [
        {
            "num_seqs": 8,
            "tokens_per_seq": 1,
            "num_heads": 16,
            "head_dim": 64,
            "ssm_state_size": 128,
            "n_groups": 8,
            "d_conv": 4,
            "is_decode": True,
        },
        {
            "num_seqs": 4,
            "tokens_per_seq": 64,
            "num_heads": 16,
            "head_dim": 64,
            "ssm_state_size": 128,
            "n_groups": 8,
            "d_conv": 4,
            "is_decode": False,
        },
    ]


def _gen_ragged_ssm2_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    num_seqs = int(config["num_seqs"])
    tokens_per_seq = int(config["tokens_per_seq"])
    num_tokens = num_seqs * tokens_per_seq
    num_heads = int(config["num_heads"])
    head_dim = int(config["head_dim"])
    ssm_state_size = int(config["ssm_state_size"])
    n_groups = int(config["n_groups"])
    d_conv = int(config["d_conv"])
    is_decode = bool(config["is_decode"])

    inter = num_heads * head_dim
    conv_dim = inter + 2 * n_groups * ssm_state_size
    num_slots = num_seqs + 2

    keys = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 11)
    conv_in = jax.random.normal(keys[0], (num_tokens, conv_dim), dtype=dtype) * 0.2
    dt_raw = jax.random.normal(keys[1], (num_tokens, num_heads), dtype=dtype) * 0.2
    gate = jax.random.normal(keys[2], (num_tokens, inter), dtype=dtype) * 0.2
    conv_state = jax.random.normal(keys[3], (num_slots, conv_dim, d_conv), dtype=dtype) * 0.1
    ssm_state = jax.random.normal(keys[4], (num_slots, num_heads, head_dim, ssm_state_size), dtype=dtype) * 0.1
    conv_weight = jax.random.normal(keys[5], (conv_dim, d_conv), dtype=dtype) * 0.1
    conv_bias = jax.random.normal(keys[6], (conv_dim,), dtype=dtype) * 0.05
    a_log = jax.random.uniform(keys[7], (num_heads,), minval=-2.0, maxval=0.5, dtype=jnp.float32)
    d_skip = jax.random.normal(keys[8], (num_heads,), dtype=jnp.float32) * 0.5
    dt_bias = jax.random.normal(keys[9], (num_heads,), dtype=jnp.float32) * 0.1
    norm_weight = jnp.ones((inter,), dtype=jnp.float32)
    query_start_loc = jnp.arange(num_seqs + 1, dtype=jnp.int32) * tokens_per_seq
    state_indices = jnp.arange(num_seqs, dtype=jnp.int32)
    distribution = jnp.array([num_seqs if is_decode else 0, num_seqs, num_seqs], dtype=jnp.int32)
    return (
        conv_in,
        dt_raw,
        gate,
        conv_state,
        ssm_state,
        conv_weight,
        conv_bias,
        a_log,
        d_skip,
        dt_bias,
        norm_weight,
        query_start_loc,
        state_indices,
        distribution,
        n_groups,
        head_dim,
        ssm_state_size,
        d_conv,
        is_decode,
    )


def _ragged_ssm2_wrapper(op_fn: Callable[..., Any], platform: str):
    def _fn(
        conv_in,
        dt_raw,
        gate,
        conv_state,
        ssm_state,
        conv_weight,
        conv_bias,
        a_log,
        d_skip,
        dt_bias,
        norm_weight,
        query_start_loc,
        state_indices,
        distribution,
        n_groups,
        head_dim,
        ssm_state_size,
        d_conv,
        is_decode,
    ):
        return op_fn(
            conv_in,
            dt_raw,
            gate,
            conv_state,
            ssm_state,
            conv_weight,
            conv_bias,
            a_log,
            d_skip,
            dt_bias,
            norm_weight,
            query_start_loc,
            state_indices,
            distribution,
            n_groups=n_groups,
            head_dim=head_dim,
            ssm_state_size=ssm_state_size,
            d_conv=d_conv,
            is_decode=is_decode,
            platform=platform,
        )[0]

    return _fn


def _cfgs_moe_local_ffn():
    return [
        {"tokens": 1024, "hidden": 512, "inter": 512, "experts": 8, "k": 2},
    ]


def _gen_moe_local_ffn_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    t, h, inter, e, k = config["tokens"], config["hidden"], config["inter"], config["experts"], config["k"]
    k1, k2, k3, k4, k5, k6 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 6)
    x = jax.random.normal(k1, (t, h), dtype=dtype)
    weights = jax.nn.softmax(jax.random.normal(k2, (t, k), dtype=jnp.float32), axis=-1)
    experts = jax.random.randint(k3, (t, k), 0, e, dtype=jnp.int32)
    w_gate = jax.random.normal(k4, (e, h, inter), dtype=dtype) * 0.02
    w_up = jax.random.normal(k5, (e, h, inter), dtype=dtype) * 0.02
    w_down = jax.random.normal(k6, (e, inter, h), dtype=dtype) * 0.02
    return (x, weights, experts, w_gate, w_up, w_down)


def _cfgs_moe_row_gather():
    return [
        {"src_rows": 1024, "rows": 2048, "hidden": 512, "k": 4},
    ]


def _gen_moe_row_gather_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    k1, k2 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 2)
    x = jax.random.normal(k1, (config["src_rows"], config["hidden"]), dtype=dtype)
    indices = jax.random.randint(k2, (config["rows"],), 0, config["src_rows"], dtype=jnp.int32)
    return (x, indices)


def _gen_moe_row_gather_quantized_inputs(config: dict[str, Any]):
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 3)
    codes = jax.random.randint(k1, (config["src_rows"], config["hidden"]), -127, 127, dtype=jnp.int8)
    scale = jnp.abs(jax.random.normal(k2, (config["src_rows"],), dtype=jnp.float32)) + 1e-3
    indices = jax.random.randint(k3, (config["rows"],), 0, config["src_rows"], dtype=jnp.int32)
    return (codes, scale, indices)


def _gen_moe_row_gather_sum_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 3)
    y = jax.random.normal(k1, (config["rows"], config["hidden"]), dtype=dtype)
    indices = jax.random.randint(k2, (config["src_rows"], config["k"]), 0, config["rows"], dtype=jnp.int32)
    weights = jax.nn.softmax(jax.random.normal(k3, (config["src_rows"], config["k"]), dtype=jnp.float32), axis=-1)
    return (y, indices, weights)


def _gen_moe_row_gather_sum_packed_inputs(config: dict[str, Any]):
    from ejkernel.kernels._xla.moe_row_gather._xla_impl import pack_rows_paired

    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 3)
    hidden = max(256, (config["hidden"] // 256) * 256)
    pair_width = 256
    y = jax.random.normal(k1, (config["rows"], hidden), dtype=jnp.bfloat16)
    packed = pack_rows_paired(y, pair_width)
    indices = jax.random.randint(k2, (config["src_rows"], config["k"]), 0, config["rows"], dtype=jnp.int32)
    weights = jax.nn.softmax(jax.random.normal(k3, (config["src_rows"], config["k"]), dtype=jnp.float32), axis=-1)
    return (packed, indices, weights, hidden, pair_width)


def _moe_row_gather_sum_packed_wrapper(op_fn: Callable[..., Any], platform: str):
    def _fn(packed, indices, weights, hidden, pair_width):
        return op_fn(packed, indices, weights, hidden, pair_width, platform=platform)

    return _fn


def _gen_moe_row_scatter_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    k1, k2 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 2)
    tokens = int(config["src_rows"])
    k = int(config["k"])
    num_out_rows = tokens * k
    x = jax.random.normal(k1, (tokens, int(config["hidden"])), dtype=dtype)
    dst_indices = jax.random.permutation(k2, num_out_rows).astype(jnp.int32).reshape(tokens, k)
    return (x, dst_indices, num_out_rows)


def _moe_row_scatter_wrapper(op_fn: Callable[..., Any], platform: str):
    def _fn(x, dst_indices, num_out_rows):
        return op_fn(x, dst_indices, num_out_rows, platform=platform)[0]

    return _fn


def _cfgs_moe_group_topk_select():
    return [
        {"tokens": 128, "experts": 128, "k": 6, "n_group": 1, "topk_group": 1},
        {"tokens": 4096, "experts": 256, "k": 8, "n_group": 8, "topk_group": 4},
    ]


def _gen_moe_group_topk_select_inputs(config: dict[str, Any]):
    k1, k2 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 2)
    gate_logits = jax.random.normal(k1, (int(config["tokens"]), int(config["experts"])), dtype=jnp.float32)
    bias = jax.random.normal(k2, (int(config["experts"]),), dtype=jnp.float32) * 0.05
    return (
        gate_logits,
        bias,
        int(config["k"]),
        int(config["n_group"]),
        int(config["topk_group"]),
    )


def _moe_group_topk_select_wrapper(op_fn: Callable[..., Any], platform: str):
    def _fn(gate_logits, bias, k, n_group, topk_group):
        return op_fn(
            gate_logits,
            bias,
            k=k,
            n_group=n_group,
            topk_group=topk_group,
            platform=platform,
        )[0]

    return _fn


def _cfgs_moe_route_sort():
    return [
        {"pairs": 768, "num_experts": 128},
        {"pairs": 12288, "num_experts": 128},
    ]


def _gen_moe_route_sort_inputs(config: dict[str, Any]):
    k1 = jax.random.PRNGKey(config.get("seed", 0))
    num_experts = int(config["num_experts"])
    sort_keys = jax.random.randint(k1, (int(config["pairs"]),), 0, num_experts + 1, dtype=jnp.int32)
    return (sort_keys, num_experts)


def _moe_route_sort_wrapper(op_fn: Callable[..., Any], platform: str):
    def _fn(sort_keys, num_experts):
        return op_fn(sort_keys, num_experts, platform=platform)[0]

    return _fn


def _cfgs_dsa_gather_attention():
    return [
        {"batch": 1, "seq": 256, "heads": 8, "dim": 128, "kpool": 16, "num_selected": 8},
    ]


def _gen_dsa_gather_attention_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    b, s, h, d, kpool, nsel = (
        config["batch"],
        config["seq"],
        config["heads"],
        config["dim"],
        config["kpool"],
        config["num_selected"],
    )
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 3)
    q = jax.random.normal(k1, (b, s, h, d), dtype=dtype)
    latent = jax.random.normal(k2, (b, s, d), dtype=dtype)
    indices = jax.random.randint(k3, (b, s, nsel), 0, max(1, s // kpool), dtype=jnp.int32)
    return (q, latent, indices, kpool)


def _dsa_gather_attention_wrapper(op_fn: Callable[..., Any], platform: str):
    def _fn(q, latent, indices, kpool):
        return op_fn(q, latent, indices, kpool=kpool, platform=platform)

    return _fn


def _cfgs_dsa_sparse_attention():
    return [
        {"batch": 1, "heads": 8, "seq": 512, "dim": 128, "kpool": 16},
    ]


def _gen_dsa_sparse_attention_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    b, h, s, d, kpool = config["batch"], config["heads"], config["seq"], config["dim"], config["kpool"]
    num_pools = s // kpool
    k1, k2 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 2)
    q = jax.random.normal(k1, (b, h, s, d), dtype=dtype)
    latent = jax.random.normal(k2, (b, s, d), dtype=dtype)
    qi = (jnp.arange(s)[:, None] // kpool) >= jnp.arange(num_pools)[None, :]
    pool_mask = jnp.broadcast_to(qi[None, :, :], (b, s, num_pools))
    return (q, latent, pool_mask, kpool)


def _dsa_sparse_attention_wrapper(op_fn: Callable[..., Any], platform: str):
    def _fn(q, latent, pool_mask, kpool):
        return op_fn(q, latent, pool_mask, kpool=kpool, platform=platform)

    return _fn


def _cfgs_dual_stream_attention():
    return [
        {"batch": 1, "qheads": 8, "kvheads": 2, "seq": 256, "dim": 128, "sliding_window": 128},
    ]


def _gen_dual_stream_attention_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    b, hq, hkv, s, d = config["batch"], config["qheads"], config["kvheads"], config["seq"], config["dim"]
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 5)
    q = jax.random.normal(k1, (b, hq, s, d), dtype=dtype)
    kg = jax.random.normal(k2, (b, hkv, s, d), dtype=dtype)
    vg = jax.random.normal(k3, (b, hkv, s, d), dtype=dtype)
    kl = jax.random.normal(k4, (b, hkv, s, d), dtype=dtype)
    vl = jax.random.normal(k5, (b, hkv, s, d), dtype=dtype)
    return (q, kg, vg, kl, vl, config["sliding_window"])


def _dual_stream_attention_wrapper(op_fn: Callable[..., Any], platform: str):
    def _fn(q, kg, vg, kl, vl, sliding_window):
        return op_fn(q, kg, vg, kl, vl, sliding_window=sliding_window, platform=platform)

    return _fn


def _cfgs_dual_stream_rpa():
    return [
        {"num_seqs": 4, "pages_per_seq": 16, "page_size": 16, "qheads": 8, "kvheads": 2, "dim": 128, "total_q": 8},
    ]


def _gen_dual_stream_rpa_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    inputs = make_dummy_rpa_inputs(
        rng_seed=config.get("seed", 0),
        num_seqs=config["num_seqs"],
        pages_per_seq=config["pages_per_seq"],
        page_size=config["page_size"],
        num_q_heads=config["qheads"],
        num_kv_heads=config["kvheads"],
        head_dim=config["dim"],
        kv_dtype=dtype,
        total_q=config["total_q"],
    )
    return (
        inputs["queries"],
        inputs["keys"],
        inputs["values"],
        inputs["kv_cache"],
        inputs["kv_cache"],
        inputs["kv_lens"],
        inputs["block_tables"],
        inputs["kv_lens"],
        inputs["block_tables"],
        inputs["query_start_loc"],
        inputs["distribution"],
    )


def _cfgs_fused_cakld_tv():
    return [
        {"rows": 256, "vocab": 4096},
    ]


def _gen_fused_cakld_tv_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    k1, k2 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 2)
    student = jax.random.normal(k1, (config["rows"], config["vocab"]), dtype=dtype)
    teacher = jax.random.normal(k2, (config["rows"], config["vocab"]), dtype=dtype)
    return (student, teacher)


def _fused_cakld_tv_wrapper(op_fn: Callable[..., Any], platform: str):
    def _fn(student, teacher):
        out = op_fn(student, teacher, platform=platform)
        return out.loss if hasattr(out, "loss") else out

    return _fn


def _cfgs_fused_renyi_entropy():
    return [
        {"rows": 256, "vocab": 4096},
    ]


def _gen_fused_renyi_entropy_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    logits = jax.random.normal(jax.random.PRNGKey(config.get("seed", 0)), (config["rows"], config["vocab"]), dtype=dtype)
    return (logits,)


def _fused_renyi_entropy_wrapper(op_fn: Callable[..., Any], platform: str):
    def _fn(logits):
        out = op_fn(logits, platform=platform)
        return out.loss if hasattr(out, "loss") else out

    return _fn


def _cfgs_indexer_scores():
    return [
        {"batch": 1, "heads": 16, "seq": 512, "entries": 256, "dim": 128},
    ]


def _gen_indexer_scores_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    b, h, s, ent, d = config["batch"], config["heads"], config["seq"], config["entries"], config["dim"]
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 3)
    q = jax.random.normal(k1, (b, h, s, d), dtype=dtype)
    k = jax.random.normal(k2, (b, ent, d), dtype=dtype)
    w = jax.random.normal(k3, (b, h, s, 1), dtype=jnp.float32)
    return (q, k, w)


def _cfgs_kda_chunk():
    return [
        {"batch": 2, "heads": 8, "seq": 256, "dim": 128},
    ]


def _gen_kda_chunk_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    b, h, s, d = config["batch"], config["heads"], config["seq"], config["dim"]
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 5)
    q = jax.random.normal(k1, (b, h, s, d), dtype=dtype)
    k = jax.random.normal(k2, (b, h, s, d), dtype=dtype)
    v = jax.random.normal(k3, (b, h, s, d), dtype=dtype)
    beta = jax.nn.sigmoid(jax.random.normal(k4, (b, h, s), dtype=jnp.float32))
    decay = -jnp.abs(jax.random.normal(k5, (b, h, s, d), dtype=jnp.float32)) * 0.05
    return (q, k, v, beta, decay)


def _cfgs_mhc_prefill():
    return [
        {"tokens": 256, "hc": 4, "width": 512},
    ]


def _gen_mhc_prefill_project_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    t, hc, w = config["tokens"], config["hc"], config["width"]
    mix = (2 + hc) * hc
    k1, k2 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 2)
    streams = jax.random.normal(k1, (t, hc * w), dtype=dtype)
    fn = jax.random.normal(k2, (mix, hc * w), dtype=dtype) * 0.02
    return (streams, fn)


def _gen_mhc_prefill_read_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    t, hc, w = config["tokens"], config["hc"], config["width"]
    mix = (2 + hc) * hc
    stats_rows = ops.mhc_prefill_stats_rows(hc)
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 3)
    stats = jax.random.normal(k1, (stats_rows, t), dtype=jnp.float32)
    stats = stats.at[mix].set(jnp.abs(stats[mix]) + 1.0)
    base = jax.random.normal(k2, (mix,), dtype=jnp.float32) * 0.1
    scale = jnp.ones((3,), dtype=jnp.float32) * 0.1
    streams = jax.random.normal(k3, (t, hc * w), dtype=dtype)
    return (stats, base, scale, streams, hc * w)


def _mhc_prefill_read_wrapper(op_fn: Callable[..., Any], platform: str):
    def _fn(stats, base, scale, streams, global_width):
        out = op_fn(stats, base, scale, streams, global_width=global_width, platform=platform)
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _gen_mhc_prefill_write_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    t, hc, w = config["tokens"], config["hc"], config["width"]
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 3)
    streams = jax.random.normal(k1, (t, hc * w), dtype=dtype)
    out = jax.random.normal(k2, (t, w), dtype=dtype)
    table = jax.random.normal(k3, (t, 128), dtype=jnp.float32) * 0.05
    return (streams, out, table)


def _cfgs_moe_decode_fused_w8a8():
    return [
        {"tokens": 16, "hidden": 512, "inter": 512, "experts": 8, "k": 2},
    ]


def _gen_moe_decode_fused_w8a8_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    t, h, inter, e, k = config["tokens"], config["hidden"], config["inter"], config["experts"], config["k"]
    keys = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 6)
    x = jax.random.normal(keys[0], (t, h), dtype=dtype)
    expert_ids = jax.random.randint(keys[1], (t, k), 0, e, dtype=jnp.int32)
    combine_weights = jax.nn.softmax(jax.random.normal(keys[2], (t, k), dtype=jnp.float32), axis=-1)
    gate_codes = jax.random.randint(keys[3], (e, h, inter), -127, 127, dtype=jnp.int8)
    up_codes = jax.random.randint(keys[4], (e, h, inter), -127, 127, dtype=jnp.int8)
    down_codes = jax.random.randint(keys[5], (e, inter, h), -127, 127, dtype=jnp.int8)
    gate_scales = jnp.ones((e, 1, inter), dtype=jnp.float32) * 0.01
    up_scales = jnp.ones((e, 1, inter), dtype=jnp.float32) * 0.01
    down_scales = jnp.ones((e, 1, h), dtype=jnp.float32) * 0.01
    control = jnp.asarray([0, e, t], dtype=jnp.int32)
    return (
        x,
        expert_ids,
        combine_weights,
        gate_codes,
        gate_scales,
        up_codes,
        up_scales,
        down_codes,
        down_scales,
        control,
    )


def _cfgs_ragged_gdn_conv_decode():
    return [
        {"num_tokens": 16, "num_slots": 32, "n_kq": 4, "n_v": 8, "d_k": 64, "d_v": 64, "d_conv": 4},
    ]


def _gen_ragged_gdn_conv_decode_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    nt, ns = config["num_tokens"], config["num_slots"]
    n_kq, n_v, d_k, d_v, d_conv = config["n_kq"], config["n_v"], config["d_k"], config["d_v"], config["d_conv"]
    conv_dim = 2 * n_kq * d_k + n_v * d_v
    keys = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 7)
    conv_input = jax.random.normal(keys[0], (nt, conv_dim), dtype=dtype)
    b_raw = jax.random.normal(keys[1], (nt, n_v), dtype=dtype)
    a_raw = jax.random.normal(keys[2], (nt, n_v), dtype=dtype)
    conv_weight = jax.random.normal(keys[3], (conv_dim, d_conv), dtype=dtype)
    conv_pool = jax.random.normal(keys[4], (ns, conv_dim, d_conv), dtype=dtype)
    recurrent_pool = jax.random.normal(keys[5], (ns, n_v, d_k, d_v), dtype=jnp.float32)
    a_log = jax.random.normal(keys[6], (n_v,), dtype=jnp.float32)
    dt_bias = jnp.zeros((n_v,), dtype=jnp.float32)
    token_slots = jnp.arange(nt, dtype=jnp.int32)
    token_init = jnp.zeros((nt,), dtype=jnp.bool_)
    return (
        conv_input,
        b_raw,
        a_raw,
        conv_weight,
        conv_pool,
        recurrent_pool,
        a_log,
        dt_bias,
        token_slots,
        token_init,
        n_kq,
        n_v,
        d_k,
        d_v,
    )


def _ragged_gdn_conv_decode_wrapper(_op_fn: Callable[..., Any], platform: str):
    def _fn(
        conv_input,
        b_raw,
        a_raw,
        conv_weight,
        conv_pool,
        recurrent_pool,
        a_log,
        dt_bias,
        token_slots,
        token_init,
        n_kq,
        n_v,
        d_k,
        d_v,
    ):
        impl = kernel_registry.get("ragged_gdn_conv_decode", platform=platform, backend="any")
        out = impl(
            conv_input,
            b_raw,
            a_raw,
            conv_weight,
            conv_pool,
            recurrent_pool,
            a_log,
            dt_bias,
            token_slots,
            token_init,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
        )
        return out[0] if isinstance(out, tuple) else out

    return _fn


def _cfgs_ragged_kda_short():
    return [
        {"num_seqs": 8, "heads": 4, "dim": 64, "short_row_max": 4},
    ]


def _gen_ragged_kda_short_inputs(config: dict[str, Any]):
    from ejkernel.kernels._xla.ragged_kda._xla_impl import plan_rows

    dtype = _default_dtype()
    ns, h, d, w = config["num_seqs"], config["heads"], config["dim"], config["short_row_max"]
    nt = ns * 2
    keys = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 6)
    out = jnp.zeros((nt, h, d), dtype=jnp.float32)
    recurrent_pool = jax.random.normal(keys[0], (ns, h, d, d), dtype=jnp.float32)
    query = jax.random.normal(keys[1], (nt, h, d), dtype=dtype)
    key = jax.random.normal(keys[2], (nt, h, d), dtype=dtype)
    value = jax.random.normal(keys[3], (nt, h, d), dtype=dtype)
    beta = jax.nn.sigmoid(jax.random.normal(keys[4], (nt, h), dtype=jnp.float32))
    decay = -jnp.abs(jax.random.normal(keys[5], (nt, h, d), dtype=jnp.float32)) * 0.05
    qsl = jnp.arange(0, nt + 1, 2, dtype=jnp.int32)
    state_indices = jnp.arange(ns, dtype=jnp.int32)
    plan = plan_rows(qsl, state_indices, jnp.int32(ns), short_row_max=w)
    return (out, (None, None, None, recurrent_pool), query, key, value, beta, decay, plan, w)


def _ragged_kda_short_wrapper(_op_fn: Callable[..., Any], platform: str):
    def _fn(out, pools, query, key, value, beta, decay, plan, short_row_max):
        impl = kernel_registry.get("ragged_kda_short", platform=platform, backend="any")
        res = impl(
            out,
            pools,
            query=query,
            key=key,
            value=value,
            beta=beta,
            decay=decay,
            weights=None,
            plan=plan,
            short_row_max=short_row_max,
            use_qk_l2norm=True,
        )
        return res[0] if isinstance(res, tuple) else res

    return _fn


def _cfgs_gated_residual_mix_mean():
    return [
        {"rows": 4096, "hc": 4, "hidden": 2048},
        {"rows": 4096, "hc": 4, "hidden": 2560},
    ]


def _gen_gated_residual_mix_mean_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    rows, hc, hidden = config["rows"], config["hc"], config["hidden"]
    k0, k1 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 2)
    up_logits = jax.random.normal(k0, (rows, hc * hidden), dtype=dtype)
    normed = jax.random.normal(k1, (rows, hc * hidden), dtype=dtype)
    return (up_logits, normed)


def _cfgs_gated_residual_inject():
    return [
        {"rows": 4096, "hc": 4, "hidden": 2048},
        {"rows": 4096, "hc": 4, "hidden": 2560},
    ]


def _gen_gated_residual_inject_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    rows, hc, hidden = config["rows"], config["hc"], config["hidden"]
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 3)
    hyper = jax.random.normal(k0, (rows, hc * hidden), dtype=dtype)
    sublayer = jax.random.normal(k1, (rows, hidden), dtype=dtype)
    weights = 2.0 * jax.nn.sigmoid(jax.random.normal(k2, (rows, hc), dtype=dtype))
    return (hyper, sublayer, weights)


def _cfgs_gated_residual_inject_rms_norm():
    return [
        {"rows": 4096, "hc": 4, "hidden": 2048},
        {"rows": 4096, "hc": 4, "hidden": 2560},
    ]


def _gen_gated_residual_inject_rms_norm_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    rows, hc, hidden = config["rows"], config["hc"], config["hidden"]
    k0, k1, k2, k3 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 4)
    hyper = jax.random.normal(k0, (rows, hc * hidden), dtype=dtype)
    sublayer = jax.random.normal(k1, (rows, hidden), dtype=dtype)
    weights = 2.0 * jax.nn.sigmoid(jax.random.normal(k2, (rows, hc), dtype=dtype))
    norm_weight = jax.random.normal(k3, (hc * hidden,), dtype=dtype)
    return (hyper, sublayer, weights, norm_weight)


def _cfgs_rms_norm():
    return [
        {"rows": 4096, "dim": 2688},
        {"rows": 64, "dim": 4096},
    ]


def _gen_rms_norm_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    rows, dim = config["rows"], config["dim"]
    k0, k1 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 2)
    x = jax.random.normal(k0, (rows, dim), dtype=dtype)
    w = jax.random.normal(k1, (dim,), dtype=dtype)
    return (x, w)


def _cfgs_rms_norm_gated():
    return [
        {"rows": 4096, "dim": 4096},
        {"rows": 64, "dim": 4096},
    ]


def _gen_rms_norm_gated_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    rows, dim = config["rows"], config["dim"]
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 3)
    x = jax.random.normal(k0, (rows, dim), dtype=dtype)
    gate = jax.random.normal(k1, (rows, dim), dtype=dtype)
    w = jax.random.normal(k2, (dim,), dtype=dtype)
    return (x, gate, w)


def _cfgs_compressed_window_extend():
    return [
        {
            "slots": 64,
            "active_slots": 8,
            "heads": 32,
            "block": 64,
            "head_dim": 512,
            "token_kv_len": 192,
            "max_entries": 2048,
            "k_sel": 512,
        },
        {
            "slots": 64,
            "active_slots": 64,
            "heads": 32,
            "block": 64,
            "head_dim": 512,
            "token_kv_len": 192,
            "max_entries": 2048,
            "k_sel": 512,
        },
    ]


def _gen_compressed_window_extend_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    s = config["slots"]
    active = config["active_slots"]
    h = config["heads"]
    blk = config["block"]
    d = config["head_dim"]
    l_tok = config["token_kv_len"]
    e_max = config["max_entries"]
    k_sel = config["k_sel"]
    keys = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 4)
    query = jax.random.normal(keys[0], (s, h, blk, d), dtype=dtype) * 0.25
    token_keys = jax.random.normal(keys[1], (s, l_tok, d), dtype=dtype) * 0.25
    entries = jax.random.normal(keys[2], (s, e_max, d), dtype=dtype) * 0.25
    sinks = jax.random.normal(keys[3], (h,), dtype=jnp.float32) * 0.5
    token_bias = jnp.zeros((s, blk, l_tok), dtype=jnp.float32)
    top_k = jnp.broadcast_to(jnp.arange(k_sel, dtype=jnp.int32)[None, None, :] % e_max, (s, blk, k_sel))
    valid = jnp.broadcast_to((jnp.arange(s, dtype=jnp.int32) < active)[:, None], (s, blk))
    return (query, token_keys, token_bias, sinks, entries, top_k, valid)


def _compressed_window_extend_wrapper(op_fn: Callable[..., Any], platform: str) -> Callable[..., Any]:
    def _fn(query, token_keys, token_bias, sinks, entries, top_k, valid):
        return op_fn(
            query,
            token_keys,
            token_bias,
            sinks,
            entries=entries,
            top_k=top_k,
            valid=valid,
            platform=platform,
        )

    return _fn


def _cfgs_qsa_paged_attention():
    return [
        {
            "total_tokens": 16,
            "num_seqs": 4,
            "pages_per_seq": 8,
            "page_size": 16,
            "num_q_heads": 16,
            "num_kv_heads": 2,
            "head_dim": 128,
            "compress_ratio": 16,
            "num_sel_blocks": 4,
        },
    ]


def _gen_qsa_paged_attention_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    tq = config["total_tokens"]
    ns = config["num_seqs"]
    pps = config["pages_per_seq"]
    ps = config["page_size"]
    hq = config["num_q_heads"]
    hkv = config["num_kv_heads"]
    hd = config["head_dim"]
    cr = config["compress_ratio"]
    nsel = config["num_sel_blocks"]
    num_pages = ns * pps
    kv_packing = 2 if jnp.dtype(dtype).itemsize == 2 else 1
    hd_pad = ((hd + 127) // 128) * 128
    keys = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 2)
    queries = jax.random.normal(keys[0], (tq, hq, hd), dtype=dtype)
    kv_pages = jax.random.normal(keys[1], (num_pages, ps, (hkv * 2) // kv_packing, kv_packing, hd_pad), dtype=dtype)
    block_tables = jnp.arange(num_pages, dtype=jnp.int32).reshape(ns, pps)
    block_ids = jnp.broadcast_to(jnp.arange(nsel, dtype=jnp.int32)[None, :], (tq, nsel))
    req_ids = (jnp.arange(tq, dtype=jnp.int32) % ns).astype(jnp.int32)
    logical_positions = jnp.full((tq,), min(pps * ps - 1, (nsel + 1) * cr - 1), dtype=jnp.int32)
    valid = jnp.ones((tq,), dtype=jnp.bool_)
    return (queries, kv_pages, block_tables, block_ids, req_ids, logical_positions, valid, cr)


def _qsa_paged_attention_wrapper(op_fn: Callable[..., Any], platform: str) -> Callable[..., Any]:
    def _fn(queries, kv_pages, block_tables, block_ids, req_ids, logical_positions, valid, compress_ratio):
        return op_fn(
            queries,
            kv_pages,
            block_tables,
            block_ids,
            req_ids,
            logical_positions,
            valid,
            compress_ratio=compress_ratio,
            platform=platform,
        )

    return _fn


def _cfgs_qsa_block_sparse_attention():
    return [
        {
            "batch": 1,
            "seq_len": 2048,
            "num_heads": 16,
            "num_kv_heads": 2,
            "head_dim": 256,
            "block_size": 4,
            "k_blocks": 128,
            "tail_width": 3,
        },
        {
            "batch": 1,
            "seq_len": 4096,
            "num_heads": 24,
            "num_kv_heads": 2,
            "head_dim": 256,
            "block_size": 4,
            "k_blocks": 256,
            "tail_width": 3,
        },
    ]


def _gen_qsa_block_sparse_attention_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    b = config["batch"]
    s = config["seq_len"]
    hq = config["num_heads"]
    hkv = config["num_kv_heads"]
    d = config["head_dim"]
    bs = config["block_size"]
    kb = config["k_blocks"]
    tw = config["tail_width"]
    keys = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 4)
    query = jax.random.normal(keys[0], (b, s, hq, d), dtype=dtype)
    key = jax.random.normal(keys[1], (b, s, hkv, d), dtype=dtype)
    value = jax.random.normal(keys[2], (b, s, hkv, d), dtype=dtype)
    num_blocks = s // bs
    q_idx = jnp.arange(s, dtype=jnp.int32)
    raw_blk = jnp.arange(kb, dtype=jnp.int32)[None, :]
    blk_ok = (raw_blk + 1) * bs - 1 <= q_idx[:, None]
    block_starts = jnp.where(blk_ok, (raw_blk % max(1, num_blocks)) * bs, -1)
    block_starts = jnp.broadcast_to(block_starts[None, None, :, :], (b, 1, s, kb))
    selected_scores = jax.random.normal(keys[3], (b, 1, s, kb), dtype=jnp.float32) * 0.1
    tail_base = (q_idx // bs) * bs
    tail_cand = tail_base[:, None] + jnp.arange(tw, dtype=jnp.int32)[None, :]
    tail_indices = jnp.where(tail_cand <= q_idx[:, None], tail_cand, -1)
    tail_indices = jnp.broadcast_to(tail_indices[None, None, :, :], (b, 1, s, tw))
    return (query, key, value, block_starts, selected_scores, tail_indices, bs)


def _qsa_block_sparse_attention_wrapper(op_fn: Callable[..., Any], platform: str) -> Callable[..., Any]:
    def _fn(query, key, value, block_starts, selected_scores, tail_indices, block_size):
        return op_fn(
            query,
            key,
            value,
            block_starts,
            selected_scores,
            tail_indices,
            block_size=block_size,
            causal=True,
            platform=platform,
        )

    return _fn


def _cfgs_qsa_block_topk_select():
    return [
        {
            "batch": 1,
            "seq_len": 2048,
            "num_heads": 4,
            "head_dim": 128,
            "block_size": 4,
            "k_pick": 128,
        },
        {
            "batch": 1,
            "seq_len": 4096,
            "num_heads": 4,
            "head_dim": 256,
            "block_size": 4,
            "k_pick": 256,
        },
    ]


def _gen_qsa_block_topk_select_inputs(config: dict[str, Any]):
    b = config["batch"]
    s = config["seq_len"]
    h = config["num_heads"]
    d = config["head_dim"]
    bs = config["block_size"]
    k_pick = config["k_pick"]
    p = s // bs
    keys = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 2)
    q_roped = jax.random.normal(keys[0], (b, s, h, d), dtype=jnp.float32)
    block_keys = jax.random.normal(keys[1], (b, p, d), dtype=jnp.float32)
    complete = jnp.ones((b, p), dtype=jnp.bool_)
    block_end = jnp.broadcast_to((jnp.arange(p, dtype=jnp.int32) * bs + (bs - 1))[None, :], (b, p))
    q_idx = jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32)[None, :], (b, s))
    q_valid = jnp.ones((b, s), dtype=jnp.bool_)
    return (q_roped, block_keys, complete, block_end, q_idx, q_valid, k_pick)


def _qsa_block_topk_select_wrapper(op_fn: Callable[..., Any], platform: str) -> Callable[..., Any]:
    def _fn(q_roped, block_keys, complete, block_end, q_idx, q_valid, k_pick):
        return op_fn(
            q_roped,
            block_keys,
            complete,
            block_end,
            q_idx,
            q_valid,
            k_pick=k_pick,
            platform=platform,
        )

    return _fn


def _cfgs_row_permute():
    return [
        {"rows": 2048, "width": 512, "num_runs": 16},
    ]


def _gen_row_permute_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    rows, width, num_runs = config["rows"], config["width"], config["num_runs"]
    x = jax.random.normal(jax.random.PRNGKey(config.get("seed", 0)), (rows, width), dtype=dtype)
    step = rows // num_runs
    src = jnp.arange(0, rows, step, dtype=jnp.int32)
    dst = src[::-1]
    length = jnp.full((num_runs,), step, dtype=jnp.int32)
    runs = jnp.stack([src, dst, length], axis=-1)
    return (x, runs)


def _cfgs_sparse_mla_rpa():
    return [
        {
            "num_seqs": 4,
            "pages_per_seq": 8,
            "page_size": 16,
            "qheads": 8,
            "kv_latent": 128,
            "qk_pe": 64,
            "num_selected": 16,
        },
    ]


def _gen_sparse_mla_rpa_inputs(config: dict[str, Any]):
    dtype = _default_dtype()
    ns, pps, ps = config["num_seqs"], config["pages_per_seq"], config["page_size"]
    hq, d_lat, d_pe, nsel = config["qheads"], config["kv_latent"], config["qk_pe"], config["num_selected"]
    nt = ns
    num_pages = ns * pps
    packing = 2 if jnp.dtype(dtype).itemsize == 2 else 1
    kv_dim_padded = ((d_lat + d_pe + 127) // 128) * 128
    keys = jax.random.split(jax.random.PRNGKey(config.get("seed", 0)), 5)
    q_nope = jax.random.normal(keys[0], (nt, hq, d_lat), dtype=dtype)
    q_pe = jax.random.normal(keys[1], (nt, hq, d_pe), dtype=dtype)
    kv = jax.random.normal(keys[2], (nt, d_lat), dtype=dtype)
    k_pe = jax.random.normal(keys[3], (nt, d_pe), dtype=dtype)
    kv_cache = jax.random.normal(keys[4], (num_pages, ps // packing, packing, kv_dim_padded), dtype=dtype)
    kv_lens = jnp.full((ns,), pps * ps, dtype=jnp.int32)
    block_tables = jnp.arange(num_pages, dtype=jnp.int32)
    qsl = jnp.arange(ns + 1, dtype=jnp.int32)
    dist = jnp.asarray([ns, ns, ns], dtype=jnp.int32)
    selected = jnp.broadcast_to(jnp.arange(nsel, dtype=jnp.int32)[None, :], (nt, nsel))
    return (q_nope, q_pe, kv, k_pe, kv_cache, kv_lens, block_tables, qsl, dist, selected)


SPECS.update(
    {
        "alibi_blockwise_attention": OpBenchmarkSpec(
            op_name="alibi_blockwise_attention",
            algorithm="alibi_blockwise_attention",
            op_fn=ops.alibi_blockwise_attention,
            input_generator=_gen_alibi_blockwise_attention_inputs,
            configs=_cfgs_alibi_blockwise_attention(),
            wrapper_factory=_alibi_blockwise_wrapper,
            bench_bwd=True,
        ),
        "causal_conv1d": OpBenchmarkSpec(
            op_name="causal_conv1d",
            algorithm="causal_conv1d",
            op_fn=ops.causal_conv1d,
            input_generator=_gen_causal_conv1d_inputs,
            configs=_cfgs_causal_conv1d(),
            bench_bwd=True,
        ),
        "compressed_window_extend": OpBenchmarkSpec(
            op_name="compressed_window_extend",
            algorithm="compressed_window_extend",
            op_fn=ops.compressed_window_extend,
            input_generator=_gen_compressed_window_extend_inputs,
            configs=_cfgs_compressed_window_extend(),
            wrapper_factory=_compressed_window_extend_wrapper,
        ),
        "direct_moe_decode": OpBenchmarkSpec(
            op_name="direct_moe_decode",
            algorithm="direct_moe_decode",
            op_fn=ops.direct_moe_decode,
            input_generator=_gen_direct_moe_decode_inputs,
            configs=_cfgs_direct_moe_decode(),
            wrapper_factory=_direct_moe_decode_wrapper,
            static_kwargs=["activation"],
        ),
        "dsa_gather_attention": OpBenchmarkSpec(
            op_name="dsa_gather_attention",
            algorithm="dsa_gather_attention",
            op_fn=ops.dsa_gather_attention,
            input_generator=_gen_dsa_gather_attention_inputs,
            configs=_cfgs_dsa_gather_attention(),
            wrapper_factory=_dsa_gather_attention_wrapper,
            static_kwargs=["kpool"],
        ),
        "dsa_sparse_attention": OpBenchmarkSpec(
            op_name="dsa_sparse_attention",
            algorithm="dsa_sparse_attention",
            op_fn=ops.dsa_sparse_attention,
            input_generator=_gen_dsa_sparse_attention_inputs,
            configs=_cfgs_dsa_sparse_attention(),
            wrapper_factory=_dsa_sparse_attention_wrapper,
            static_kwargs=["kpool"],
        ),
        "dual_stream_attention": OpBenchmarkSpec(
            op_name="dual_stream_attention",
            algorithm="dual_stream_attention",
            op_fn=ops.dual_stream_attention,
            input_generator=_gen_dual_stream_attention_inputs,
            configs=_cfgs_dual_stream_attention(),
            wrapper_factory=_dual_stream_attention_wrapper,
            static_kwargs=["sliding_window"],
        ),
        "dual_stream_ragged_page_attention": OpBenchmarkSpec(
            op_name="dual_stream_ragged_page_attention",
            algorithm="dual_stream_ragged_page_attention",
            op_fn=ops.dual_stream_ragged_page_attention,
            input_generator=_gen_dual_stream_rpa_inputs,
            configs=_cfgs_dual_stream_rpa(),
            wrapper_factory=_tuple_first_wrapper,
        ),
        "fused_cakld_tv": OpBenchmarkSpec(
            op_name="fused_cakld_tv",
            algorithm="fused_cakld_tv",
            op_fn=ops.fused_cakld_tv,
            input_generator=_gen_fused_cakld_tv_inputs,
            configs=_cfgs_fused_cakld_tv(),
            wrapper_factory=_fused_cakld_tv_wrapper,
            bench_bwd=True,
        ),
        "fused_renyi_entropy": OpBenchmarkSpec(
            op_name="fused_renyi_entropy",
            algorithm="fused_renyi_entropy",
            op_fn=ops.fused_renyi_entropy,
            input_generator=_gen_fused_renyi_entropy_inputs,
            configs=_cfgs_fused_renyi_entropy(),
            wrapper_factory=_fused_renyi_entropy_wrapper,
            bench_bwd=True,
        ),
        "indexer_scores": OpBenchmarkSpec(
            op_name="indexer_scores",
            algorithm="indexer_scores",
            op_fn=ops.indexer_scores,
            input_generator=_gen_indexer_scores_inputs,
            configs=_cfgs_indexer_scores(),
            bench_bwd=True,
        ),
        "kda_chunk": OpBenchmarkSpec(
            op_name="kda_chunk",
            algorithm="kda_chunk",
            op_fn=ops.kda_chunk,
            input_generator=_gen_kda_chunk_inputs,
            configs=_cfgs_kda_chunk(),
            wrapper_factory=_tuple_first_wrapper,
            bench_bwd=True,
        ),
        "kda_chunk_local": OpBenchmarkSpec(
            op_name="kda_chunk_local",
            algorithm="kda_chunk_local",
            op_fn=ops.kda_chunk_local,
            input_generator=_gen_kda_chunk_local_inputs,
            configs=_cfgs_kda_chunk_local(),
            wrapper_factory=_tuple_first_wrapper,
            bench_bwd=True,
        ),
        "mhc_prefill_project": OpBenchmarkSpec(
            op_name="mhc_prefill_project",
            algorithm="mhc_prefill_project",
            op_fn=ops.mhc_prefill_project,
            input_generator=_gen_mhc_prefill_project_inputs,
            configs=_cfgs_mhc_prefill(),
        ),
        "mhc_prefill_read": OpBenchmarkSpec(
            op_name="mhc_prefill_read",
            algorithm="mhc_prefill_read",
            op_fn=ops.mhc_prefill_read,
            input_generator=_gen_mhc_prefill_read_inputs,
            configs=_cfgs_mhc_prefill(),
            wrapper_factory=_mhc_prefill_read_wrapper,
            static_kwargs=["global_width"],
        ),
        "mhc_prefill_write": OpBenchmarkSpec(
            op_name="mhc_prefill_write",
            algorithm="mhc_prefill_write",
            op_fn=ops.mhc_prefill_write,
            input_generator=_gen_mhc_prefill_write_inputs,
            configs=_cfgs_mhc_prefill(),
        ),
        "moe_decode_fused_w8a8": OpBenchmarkSpec(
            op_name="moe_decode_fused_w8a8",
            algorithm="moe_decode_fused_w8a8",
            op_fn=ops.moe_decode_fused_w8a8,
            input_generator=_gen_moe_decode_fused_w8a8_inputs,
            configs=_cfgs_moe_decode_fused_w8a8(),
        ),
        "moe_local_ffn": OpBenchmarkSpec(
            op_name="moe_local_ffn",
            algorithm="moe_local_ffn",
            op_fn=ops.moe_local_ffn,
            input_generator=_gen_moe_local_ffn_inputs,
            configs=_cfgs_moe_local_ffn(),
            bench_bwd=True,
        ),
        "moe_group_topk_select": OpBenchmarkSpec(
            op_name="moe_group_topk_select",
            algorithm="moe_group_topk_select",
            op_fn=ops.moe_group_topk_select,
            input_generator=_gen_moe_group_topk_select_inputs,
            configs=_cfgs_moe_group_topk_select(),
            wrapper_factory=_moe_group_topk_select_wrapper,
            static_kwargs=["k", "n_group", "topk_group"],
        ),
        "moe_route_sort": OpBenchmarkSpec(
            op_name="moe_route_sort",
            algorithm="moe_route_sort",
            op_fn=ops.moe_route_sort,
            input_generator=_gen_moe_route_sort_inputs,
            configs=_cfgs_moe_route_sort(),
            wrapper_factory=_moe_route_sort_wrapper,
            static_kwargs=["num_experts"],
        ),
        "moe_row_gather": OpBenchmarkSpec(
            op_name="moe_row_gather",
            algorithm="moe_row_gather",
            op_fn=ops.moe_row_gather,
            input_generator=_gen_moe_row_gather_inputs,
            configs=_cfgs_moe_row_gather(),
            wrapper_factory=_tuple_first_wrapper,
        ),
        "moe_row_gather_quantized": OpBenchmarkSpec(
            op_name="moe_row_gather_quantized",
            algorithm="moe_row_gather_quantized",
            op_fn=ops.moe_row_gather_quantized,
            input_generator=_gen_moe_row_gather_quantized_inputs,
            configs=_cfgs_moe_row_gather(),
            wrapper_factory=_tuple_first_wrapper,
        ),
        "moe_row_gather_sum": OpBenchmarkSpec(
            op_name="moe_row_gather_sum",
            algorithm="moe_row_gather_sum",
            op_fn=ops.moe_row_gather_sum,
            input_generator=_gen_moe_row_gather_sum_inputs,
            configs=_cfgs_moe_row_gather(),
        ),
        "moe_row_gather_sum_packed": OpBenchmarkSpec(
            op_name="moe_row_gather_sum_packed",
            algorithm="moe_row_gather_sum_packed",
            op_fn=ops.moe_row_gather_sum_packed,
            input_generator=_gen_moe_row_gather_sum_packed_inputs,
            configs=_cfgs_moe_row_gather(),
            wrapper_factory=_moe_row_gather_sum_packed_wrapper,
            static_kwargs=["hidden", "pair_width"],
        ),
        "moe_row_scatter": OpBenchmarkSpec(
            op_name="moe_row_scatter",
            algorithm="moe_row_scatter",
            op_fn=ops.moe_row_scatter,
            input_generator=_gen_moe_row_scatter_inputs,
            configs=_cfgs_moe_row_gather(),
            wrapper_factory=_moe_row_scatter_wrapper,
            static_kwargs=["num_out_rows"],
        ),
        "packed_compressed_window_attention": OpBenchmarkSpec(
            op_name="packed_compressed_window_attention",
            algorithm="packed_compressed_window_attention",
            op_fn=ops.packed_compressed_window_attention,
            input_generator=_gen_packed_compressed_window_inputs,
            configs=_cfgs_packed_compressed_window_attention(),
            wrapper_factory=_packed_compressed_window_wrapper,
            static_kwargs=["window"],
            bench_bwd=True,
        ),
        "paged_pool_topk": OpBenchmarkSpec(
            op_name="paged_pool_topk",
            algorithm="paged_pool_topk",
            op_fn=ops.paged_pool_topk,
            input_generator=_gen_paged_pool_topk_inputs,
            configs=_cfgs_paged_pool_topk(),
            wrapper_factory=_paged_pool_topk_wrapper,
            static_kwargs=["k", "sm_scale"],
        ),
        "qsa_block_sparse_attention": OpBenchmarkSpec(
            op_name="qsa_block_sparse_attention",
            algorithm="qsa_block_sparse_attention",
            op_fn=ops.qsa_block_sparse_attention,
            input_generator=_gen_qsa_block_sparse_attention_inputs,
            configs=_cfgs_qsa_block_sparse_attention(),
            wrapper_factory=_qsa_block_sparse_attention_wrapper,
            static_kwargs=["block_size"],
            bench_bwd=True,
        ),
        "qsa_block_topk_select": OpBenchmarkSpec(
            op_name="qsa_block_topk_select",
            algorithm="qsa_block_topk_select",
            op_fn=ops.qsa_block_topk_select,
            input_generator=_gen_qsa_block_topk_select_inputs,
            configs=_cfgs_qsa_block_topk_select(),
            wrapper_factory=_qsa_block_topk_select_wrapper,
            static_kwargs=["k_pick"],
            bench_bwd=True,
        ),
        "qsa_paged_attention": OpBenchmarkSpec(
            op_name="qsa_paged_attention",
            algorithm="qsa_paged_attention",
            op_fn=ops.qsa_paged_attention,
            input_generator=_gen_qsa_paged_attention_inputs,
            configs=_cfgs_qsa_paged_attention(),
            wrapper_factory=_qsa_paged_attention_wrapper,
            static_kwargs=["compress_ratio"],
        ),
        "ragged_gdn_conv_decode": OpBenchmarkSpec(
            op_name="ragged_gdn_conv_decode",
            algorithm="ragged_gdn_conv_decode",
            op_fn=ops.ragged_gated_delta_rule_v2,
            input_generator=_gen_ragged_gdn_conv_decode_inputs,
            configs=_cfgs_ragged_gdn_conv_decode(),
            wrapper_factory=_ragged_gdn_conv_decode_wrapper,
            static_kwargs=["n_kq", "n_v", "d_k", "d_v"],
        ),
        "ragged_kda_short": OpBenchmarkSpec(
            op_name="ragged_kda_short",
            algorithm="ragged_kda_short",
            op_fn=ops.ragged_kda,
            input_generator=_gen_ragged_kda_short_inputs,
            configs=_cfgs_ragged_kda_short(),
            wrapper_factory=_ragged_kda_short_wrapper,
            static_kwargs=["short_row_max"],
        ),
        "ragged_ssm2": OpBenchmarkSpec(
            op_name="ragged_ssm2",
            algorithm="ragged_ssm2",
            op_fn=ragged_ssm2,
            input_generator=_gen_ragged_ssm2_inputs,
            configs=_cfgs_ragged_ssm2(),
            wrapper_factory=_ragged_ssm2_wrapper,
            static_kwargs=["n_groups", "head_dim", "ssm_state_size", "d_conv", "is_decode"],
        ),
        "gated_residual_inject": OpBenchmarkSpec(
            op_name="gated_residual_inject",
            algorithm="gated_residual_inject",
            op_fn=ops.gated_residual_inject,
            input_generator=_gen_gated_residual_inject_inputs,
            configs=_cfgs_gated_residual_inject(),
            bench_bwd=True,
        ),
        "gated_residual_inject_rms_norm": OpBenchmarkSpec(
            op_name="gated_residual_inject_rms_norm",
            algorithm="gated_residual_inject_rms_norm",
            op_fn=ops.gated_residual_inject_rms_norm,
            input_generator=_gen_gated_residual_inject_rms_norm_inputs,
            configs=_cfgs_gated_residual_inject_rms_norm(),
            bench_bwd=True,
        ),
        "gated_residual_mix_mean": OpBenchmarkSpec(
            op_name="gated_residual_mix_mean",
            algorithm="gated_residual_mix_mean",
            op_fn=ops.gated_residual_mix_mean,
            input_generator=_gen_gated_residual_mix_mean_inputs,
            configs=_cfgs_gated_residual_mix_mean(),
            bench_bwd=True,
        ),
        "rms_norm": OpBenchmarkSpec(
            op_name="rms_norm",
            algorithm="rms_norm",
            op_fn=ops.rms_norm,
            input_generator=_gen_rms_norm_inputs,
            configs=_cfgs_rms_norm(),
            bench_bwd=True,
        ),
        "rms_norm_gated": OpBenchmarkSpec(
            op_name="rms_norm_gated",
            algorithm="rms_norm_gated",
            op_fn=ops.rms_norm_gated,
            input_generator=_gen_rms_norm_gated_inputs,
            configs=_cfgs_rms_norm_gated(),
            bench_bwd=True,
        ),
        "row_permute": OpBenchmarkSpec(
            op_name="row_permute",
            algorithm="row_permute",
            op_fn=ops.row_permute,
            input_generator=_gen_row_permute_inputs,
            configs=_cfgs_row_permute(),
        ),
        "sparse_multi_latent_ragged_page_attention": OpBenchmarkSpec(
            op_name="sparse_multi_latent_ragged_page_attention",
            algorithm="sparse_multi_latent_ragged_page_attention",
            op_fn=ops.sparse_multi_latent_ragged_page_attention,
            input_generator=_gen_sparse_mla_rpa_inputs,
            configs=_cfgs_sparse_mla_rpa(),
            wrapper_factory=_tuple_first_wrapper,
        ),
        "sparse_selected_attention": OpBenchmarkSpec(
            op_name="sparse_selected_attention",
            algorithm="sparse_selected_attention",
            op_fn=ops.sparse_selected_attention,
            input_generator=_gen_sparse_selected_attention_inputs,
            configs=_cfgs_sparse_selected_attention(),
            bench_bwd=True,
        ),
    }
)
