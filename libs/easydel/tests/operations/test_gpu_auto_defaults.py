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

"""Array-free contract tests for automatic GPU defaults while preserving TPU/CPU behavior."""

from __future__ import annotations

import json
from contextlib import nullcontext
from copy import copy
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from easydel.inference.esurge.config import eSurgeRuntimeConfig
from easydel.inference.esurge.engine import bootstrap
from easydel.infra.base_config import EasyDeLBaseConfig
from easydel.infra.mixins import generation
from easydel.infra.mixins.generation import EasyGenerationMixin
from easydel.infra.utils import AttnMaskDetail, AttnMaskType
from easydel.layers.attention import _flexible, _unified
from easydel.layers.attention._flexible import AttentionMechanisms, FlexibleAttentionModule
from easydel.layers.moe._moe_module import resolve_moe_defer_tp_reduce
from easydel.modules.auto import AutoEasyDeLModelForCausalLM
from easydel.modules.auto.auto_modeling import PreTrainedLoading
from easydel.operations import AttentionOutput, OperationMetadata, OperationRegistry
from easydel.operations.kernels import (
    _compressed_window_common as cw_common,
)
from easydel.operations.kernels import (
    inference_gdn,
    ragged_kda_decode,
    ragged_kda_rank_major,
    ragged_page_attention,
)
from easydel.operations.kernels import (
    multi_latent_ragged_page_attention as mlrpa,
)
from easydel.operations.kernels import (
    scaled_dot_product_attention as sdpa_mod,
)
from ejkernel.modules.operations.configs import (
    BaseOperationConfig,
    RaggedGatedDeltaRuleV2Config,
    RaggedKDAConvDecodeConfig,
    RaggedPageAttentionv3TurboQuantConfig,
    SparseMultiLatentRaggedPageAttentionConfig,
)
from jax import numpy as jnp
from jax.sharding import PartitionSpec as Ps
from spectrax import common_types as ct

pytestmark = pytest.mark.cpu_ok


class _ShapeOnly:
    """Array-free descriptor carrying only shape/dtype metadata."""

    def __init__(self, shape: tuple[int, ...], dtype=jnp.bfloat16):
        self.shape = shape
        self.dtype = jnp.dtype(dtype)
        self.ndim = len(shape)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _ShapeOnly(tuple(shape), self.dtype)

    def astype(self, dtype):
        return _ShapeOnly(self.shape, dtype)


# ---------------------------------------------------------------------------
# P0 #1: EasyDeLBaseConfig.platform, resolve_ejkernel_platform, RaggedGDN
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["gpu", "tpu", "cpu"])
def test_base_config_platform_defaults_to_jax_on_all_backends(backend):
    cfg = EasyDeLBaseConfig(backend=backend)
    assert cfg.platform == "jax"


@pytest.mark.parametrize("explicit", ["triton", "tilelang", "pallas", "xla"])
def test_base_config_honors_explicit_platform_on_gpu(explicit):
    cfg = EasyDeLBaseConfig(backend="gpu", platform=explicit)
    assert cfg.platform == explicit


def test_resolve_ejkernel_platform_treats_jax_auto_none_as_auto_detect(monkeypatch):
    monkeypatch.delenv("FORCE_NATIVE_RUNTIME", raising=False)
    for meta_plat in (None, "jax", "auto", "JAX", "AUTO"):
        meta = OperationMetadata(runtime_dtype=jnp.bfloat16, platform=meta_plat, require_mesh=False)
        op = OperationRegistry.create("fused_mlp", meta)
        assert op.resolve_ejkernel_platform() is None
        assert op.resolve_ejkernel_platform(cfg=BaseOperationConfig(platform="auto")) is None
        assert op.resolve_ejkernel_platform(cfg={"platform": "jax"}) is None
        assert op.resolve_ejkernel_platform(explicit_platform="auto") is None
        assert op.resolve_ejkernel_platform(explicit_platform="jax") is None
        assert op.resolve_ejkernel_platform(explicit_platform="tilelang") == "tilelang"
        assert op.resolve_ejkernel_platform(cfg=BaseOperationConfig(platform="triton")) == "triton"

    meta_triton = OperationMetadata(runtime_dtype=jnp.bfloat16, platform="triton", require_mesh=False)
    op_triton = OperationRegistry.create("fused_mlp", meta_triton)
    assert op_triton.resolve_ejkernel_platform() == "triton"
    assert op_triton.resolve_ejkernel_platform(explicit_platform="auto") is None
    assert op_triton.resolve_ejkernel_platform(explicit_platform="xla") == "xla"


def test_ragged_gdn_resolve_runtime_auto_detects_jax_and_honors_explicit(monkeypatch):
    monkeypatch.delenv("FORCE_NATIVE_RUNTIME", raising=False)

    def _make_op(meta_platform, op_cfg=None):
        meta = SimpleNamespace(
            mesh=None,
            platform=meta_platform,
            get_operation_config=lambda _name: op_cfg,
        )
        return inference_gdn.RaggedGatedDeltaRule(meta)

    for default_plat in (None, "jax", "auto"):
        op = _make_op(default_plat)
        _, _, _, resolved = op._resolve_runtime(None, None, None)
        assert resolved is None

    for explicit in ("triton", "tilelang", "xla"):
        op = _make_op(explicit)
        _, _, _, resolved = op._resolve_runtime(None, None, None)
        assert resolved == explicit

    op_jax = _make_op("jax", RaggedGatedDeltaRuleV2Config(platform="triton"))
    _, _, cfg, resolved = op_jax._resolve_runtime(None, None, None)
    assert cfg.platform == "triton"
    assert resolved is None

    _, _, _, explicit_override = op_jax._resolve_runtime(None, None, None, platform="tilelang")
    assert explicit_override == "tilelang"

    _, _, _, auto_override = op_jax._resolve_runtime(None, None, None, platform="jax")
    assert auto_override == "auto"

    monkeypatch.setenv("FORCE_NATIVE_RUNTIME", "1")
    _, _, _, forced = op_jax._resolve_runtime(None, None, None, platform="tilelang")
    assert forced == "xla"


# ---------------------------------------------------------------------------
# P0 #2: GPU SDPA -> blocksparse routing & MLA auto performer on GPU
# ---------------------------------------------------------------------------


def test_flexible_attention_routes_gpu_sdpa_special_cases_to_blocksparse(monkeypatch):
    monkeypatch.setattr(_flexible, "_attention_mesh_context", lambda _cfg: nullcontext())
    monkeypatch.setattr(_flexible.jax, "default_backend", lambda: "gpu")

    calls: list[str] = []

    class _StubOp:
        def __init__(self, name: str):
            self.name = name
            self.metadata = SimpleNamespace(runtime_dtype=np.float32)

        def get_impl_name(self):
            return self.name

        def __call__(self, **kwargs):
            calls.append(self.name)
            return AttentionOutput(attention_outputs=np.zeros((1, 4, 2, kwargs["value"].shape[-1]), dtype=np.float32))

    monkeypatch.setattr(
        _flexible,
        "resolve_operation",
        lambda name, *args, **kwargs: _StubOp(str(name)),
    )

    module = object.__new__(FlexibleAttentionModule)
    for attr, val in {
        "config": SimpleNamespace(output_attentions=False),
        "metadata": SimpleNamespace(runtime_dtype=np.float32, runtime_softmax_dtype=np.float32),
        "impl": _StubOp("sdpa"),
        "impl_decode": None,
        "_requires_cache": False,
        "deterministic": True,
        "dropout_prob": 0.0,
        "softmax_scale": 1.0,
    }.items():
        object.__setattr__(module, attr, val)

    q = np.zeros((1, 4, 2, 16), dtype=np.float32)
    k = np.zeros((1, 4, 2, 16), dtype=np.float32)
    v = np.zeros((1, 4, 2, 16), dtype=np.float32)
    v_asym = np.zeros((1, 4, 2, 8), dtype=np.float32)

    # Standard MHA/GQA stays on SDPA (cuDNN).
    module(q, k, v, mode=None)
    assert calls[-1] == "sdpa"

    # Zero softcap is disabled -> stays on SDPA.
    module(q, k, v, mode=None, logits_soft_cap=0.0)
    assert calls[-1] == "sdpa"

    # Softcap -> blocksparse (TileLang GPU).
    module(q, k, v, mode=None, logits_soft_cap=30.0)
    assert calls[-1] == "blocksparse"

    # Sinks -> blocksparse.
    module(q, k, v, mode=None, softmax_aux=np.zeros((2,), dtype=np.float32))
    assert calls[-1] == "blocksparse"

    # Asymmetric Q/V dims (MLA) -> blocksparse.
    module(q, k, v_asym, mode=None)
    assert calls[-1] == "blocksparse"

    # Non-GPU backends stay on SDPA.
    monkeypatch.setattr(_flexible.jax, "default_backend", lambda: "tpu")
    module(q, k, v_asym, mode=None, logits_soft_cap=30.0)
    assert calls[-1] == "sdpa"


def test_sdpa_direct_delegates_to_blocksparse_on_gpu_for_softcap_sinks_and_asymmetric(monkeypatch):
    monkeypatch.setattr(sdpa_mod.jax, "default_backend", lambda: "gpu")
    delegated: list[dict] = []

    class _BlockSparseSpy:
        def __call__(self, **kwargs):
            delegated.append(kwargs)
            return AttentionOutput(attention_outputs=_ShapeOnly(kwargs["value"].shape, jnp.bfloat16))

    orig_create = OperationRegistry.create
    monkeypatch.setattr(
        OperationRegistry,
        "create",
        classmethod(
            lambda cls, name, metadata, **kw: (
                _BlockSparseSpy() if name == "blocksparse" else orig_create(name, metadata, **kw)
            )
        ),
    )

    op = sdpa_mod.ScaledDotProductAttn(SimpleNamespace(runtime_dtype=jnp.bfloat16))
    q = _ShapeOnly((1, 8, 4, 192), jnp.bfloat16)
    k = _ShapeOnly((1, 8, 4, 192), jnp.bfloat16)
    v_same = _ShapeOnly((1, 8, 4, 192), jnp.bfloat16)
    v_asym = _ShapeOnly((1, 8, 4, 128), jnp.bfloat16)

    op.forward_native(q, k, v_same, logits_soft_cap=50.0)
    op.forward_native(q, k, v_same, softmax_aux=_ShapeOnly((4,), jnp.float32))
    op.forward_native(q, k, v_asym)
    assert len(delegated) == 3
    assert delegated[0]["logits_soft_cap"] == 50.0
    assert delegated[1]["softmax_aux"] is not None
    assert delegated[2]["value"].shape[-1] == 128


def test_unified_attention_mla_auto_selects_blocksparse_on_gpu_only(monkeypatch):
    captured: list[tuple[object, object]] = []

    def _fake_performer(*, base_config, attn_mechanism, **kwargs):
        captured.append((attn_mechanism, base_config.attn_dtype))
        return SimpleNamespace(attn_mechanism=attn_mechanism, attn_dtype=base_config.attn_dtype)

    monkeypatch.setattr(_unified, "FlexibleAttentionModule", _fake_performer)

    layer = object.__new__(_unified.UnifiedAttention)
    object.__setattr__(layer, "attention_type", "mla")
    object.__setattr__(layer, "q_head_dim", 192)
    object.__setattr__(layer, "head_dim", 128)

    base = SimpleNamespace(
        attn_mechanism="auto",
        mla_attn_mechanism="auto",
        mla_attn_dtype=None,
        mla_attn_softmax_dtype=None,
        attn_dtype=jnp.float32,
        attention_dropout=0.0,
        rope_scaling=None,
    )

    # GPU + auto -> blocksparse + auto dtype (bfloat16), without mutating caller config.
    monkeypatch.setattr(_unified.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(_flexible.jax, "default_backend", lambda: "gpu")
    layer._create_attention_performer(base, rngs=None)
    assert captured[-1] == (AttentionMechanisms.BLOCKSPARSE, jnp.bfloat16)
    assert base.attn_dtype == jnp.float32

    # GPU + explicit mla_attn_dtype -> keeps explicit dtype.
    base_explicit_dtype = copy(base)
    base_explicit_dtype.mla_attn_dtype = jnp.float32
    layer._create_attention_performer(base_explicit_dtype, rngs=None)
    assert captured[-1] == (AttentionMechanisms.BLOCKSPARSE, jnp.float32)

    # GPU + explicit attn_mechanism="vanilla" -> leaves attn_mechanism=None so FlexibleAttention uses vanilla.
    base_vanilla = copy(base)
    base_vanilla.attn_mechanism = "vanilla"
    layer._create_attention_performer(base_vanilla, rngs=None)
    assert captured[-1][0] is None

    # TPU + auto -> leaves attn_mechanism=None (unchanged TPU path).
    monkeypatch.setattr(_unified.jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(_flexible.jax, "default_backend", lambda: "tpu")
    layer._create_attention_performer(base, rngs=None)
    assert captured[-1][0] is None


# ---------------------------------------------------------------------------
# P0 #3 & #4: eSurge GPU auto-selection for MLA/DSA and Llama-4 chunked attn
# ---------------------------------------------------------------------------


class _HostConfig(SimpleNamespace):
    def get_text_config(self):
        return self


class _HostModel(EasyGenerationMixin):
    def __init__(self, **cfg_kwargs):
        cfg_kwargs.setdefault("attn_mechanism", "unified_attention")
        cfg_kwargs.setdefault("num_attention_heads", 8)
        self.config = _HostConfig(**cfg_kwargs)
        self.graphdef = self.config
        self.graphstate = object()
        self.graphother = object()

    def new_graphdef(self, *, recursive_update=False, **updates):
        assert recursive_update
        cfg = copy(self.config)
        cfg.__dict__.update(updates)
        return cfg

    def merge_module(self, graphdef, graphstate, graphother):
        model = copy(self)
        model.config = model.graphdef = graphdef
        model.graphstate = graphstate
        model.graphother = graphother
        return model


def test_esurge_bootstrap_gpu_mla_auto_switches_to_mlrpa_v2_while_honoring_explicit(monkeypatch):
    monkeypatch.setattr(bootstrap.jax, "default_backend", lambda: "gpu")

    def _fake_load(**kwargs):
        mech = kwargs["config_kwargs"]["attn_mechanism"]
        return _HostModel(attn_mechanism=mech, kv_lora_rank=512, qk_rope_head_dim=64, num_attention_heads=128)

    monkeypatch.setattr(AutoEasyDeLModelForCausalLM, "from_pretrained", _fake_load)

    # Auto (user did NOT pass attn_mechanism) -> switches to multi_latent_ragged_page_attention_v2!
    auto_loaded = bootstrap._load_model(
        "dummy-mla",
        loading_kwargs=PreTrainedLoading.coerce_config({"pretrained_model_name_or_path": "dummy-mla"}),
        runtime_config=eSurgeRuntimeConfig.coerce_config({}),
        data_parallelism_axis="dp",
        dtype=None,
    )
    assert auto_loaded.config.attn_mechanism == "multi_latent_ragged_page_attention_v2"
    assert auto_loaded.config.mla_attn_mechanism == "multi_latent_ragged_page_attention_v2"

    # Explicit attn_mechanism="unified_attention" -> honored!
    explicit_loaded = bootstrap._load_model(
        "dummy-mla",
        loading_kwargs=PreTrainedLoading.coerce_config(
            {
                "pretrained_model_name_or_path": "dummy-mla",
                "config_kwargs": {"attn_mechanism": "unified_attention"},
            }
        ),
        runtime_config=eSurgeRuntimeConfig.coerce_config({}),
        data_parallelism_axis="dp",
        dtype=None,
    )
    assert explicit_loaded.config.attn_mechanism == "unified_attention"


def test_esurge_bootstrap_and_mixin_gpu_chunked_attention_auto_selects_rpa_v3(monkeypatch, tmp_path):
    monkeypatch.setattr(bootstrap.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(generation, "_resolve_backend_for_esurge", lambda _cfg: "gpu")

    # 1. Local config.json pre-load detection (Llama-4)
    local_dir = tmp_path / "llama4_ckpt"
    local_dir.mkdir()
    (local_dir / "config.json").write_text(
        json.dumps({"model_type": "llama4", "text_config": {"model_type": "llama4_text", "attention_chunk_size": 8192}}),
        encoding="utf-8",
    )
    seen_initial: list[object] = []

    def _fake_load_local(**kwargs):
        mech = kwargs["config_kwargs"]["attn_mechanism"]
        seen_initial.append(mech)
        return _HostModel(attn_mechanism=mech, model_type="llama4_text", attention_chunk_size=8192)

    monkeypatch.setattr(AutoEasyDeLModelForCausalLM, "from_pretrained", _fake_load_local)
    loaded_local = bootstrap._load_model(
        str(local_dir),
        loading_kwargs=PreTrainedLoading.coerce_config({"pretrained_model_name_or_path": str(local_dir)}),
        runtime_config=eSurgeRuntimeConfig.coerce_config({}),
        data_parallelism_axis="dp",
        dtype=None,
    )
    assert seen_initial == [AttentionMechanisms.RAGGED_PAGE_ATTENTION_V3]
    assert loaded_local.config.attn_mechanism == AttentionMechanisms.RAGGED_PAGE_ATTENTION_V3

    # 2. Remote/non-local post-load detection via AttnMaskType.CHUNK / attention_chunk_size
    def _fake_load_remote(**kwargs):
        mech = kwargs["config_kwargs"]["attn_mechanism"]
        return _HostModel(
            attn_mechanism=mech,
            get_mask_details=lambda: {0: AttnMaskDetail(mask_type=AttnMaskType.CHUNK, size=8192, chunks=8192)},
        )

    monkeypatch.setattr(AutoEasyDeLModelForCausalLM, "from_pretrained", _fake_load_remote)
    loaded_remote = bootstrap._load_model(
        "remote/llama4",
        loading_kwargs=PreTrainedLoading.coerce_config({"pretrained_model_name_or_path": "remote/llama4"}),
        runtime_config=eSurgeRuntimeConfig.coerce_config({}),
        data_parallelism_axis="dp",
        dtype=None,
    )
    assert loaded_remote.config.attn_mechanism == "ragged_page_attention_v3"
    assert loaded_remote.config.decode_attn_mechanism == "ragged_page_attention_v3"

    # 3. Preloaded model via EasyGenerationMixin._esurge_target_attention
    preloaded_llama4 = _HostModel(attn_mechanism="sdpa", model_type="llama4_text", attention_chunk_size=8192)
    compat = preloaded_llama4.esurge_compatible_model
    assert compat.config.attn_mechanism == "ragged_page_attention_v3"
    assert compat.config.decode_attn_mechanism == "ragged_page_attention_v3"

    # Non-chunked standard model on GPU still selects unified_attention.
    preloaded_std = _HostModel(attn_mechanism="sdpa", model_type="llama")
    assert preloaded_std.esurge_compatible_model.config.attn_mechanism == "unified_attention"


# ---------------------------------------------------------------------------
# P1 #7: MultiLatentRaggedPageAttnV2 & sparse MLA pass cfg=None on GPU
# ---------------------------------------------------------------------------


def test_mlrpa_v2_and_sparse_pass_cfg_none_on_gpu_when_unconfigured(monkeypatch):
    monkeypatch.delenv("FORCE_NATIVE_RUNTIME", raising=False)
    monkeypatch.setattr(mlrpa.jax, "shard_map", lambda fn, **kwargs: fn)
    monkeypatch.setattr(mlrpa.jnp, "asarray", lambda value, dtype=None: value)
    monkeypatch.setattr(mlrpa.jnp, "array", lambda value, dtype=None: value)

    seen_dense_cfgs: list[object] = []
    seen_sparse_cfgs: list[object] = []

    def _dense_spy(*args, cfg=None, **kwargs):
        seen_dense_cfgs.append(cfg)
        return _ShapeOnly((2, 4, 4)), _ShapeOnly((2, 2, 1, 6))

    def _sparse_spy(*args, cfg=None, **kwargs):
        seen_sparse_cfgs.append(cfg)
        return _ShapeOnly((2, 4, 4)), _ShapeOnly((2, 2, 1, 6))

    monkeypatch.setattr(mlrpa.MultiLatentRaggedPageAttnV2, "_kernel_function", staticmethod(_dense_spy))
    monkeypatch.setattr(mlrpa, "sparse_multi_latent_ragged_page_attention", _sparse_spy)

    mesh = SimpleNamespace(shape={"tp": 1})
    resolver = SimpleNamespace(resolve=lambda axes, **kwargs: Ps(*([None] * len(axes))))
    metadata = SimpleNamespace(
        mesh=mesh,
        runtime_sharding_resolver=SimpleNamespace(with_mesh=lambda _mesh: resolver),
        get_operation_config=lambda _name: None,
    )
    op = mlrpa.MultiLatentRaggedPageAttnV2(metadata)
    q = _ShapeOnly((2, 4, 4), jnp.bfloat16)
    qpe = _ShapeOnly((2, 4, 2), jnp.bfloat16)
    kv = _ShapeOnly((2, 4), jnp.bfloat16)
    kpe = _ShapeOnly((2, 2), jnp.bfloat16)
    cache = SimpleNamespace(kv_pages=_ShapeOnly((2, 2, 1, 6), jnp.bfloat16), metadata=None)
    sched = SimpleNamespace(
        request_distribution=(0, 1, 1),
        context_lens=_ShapeOnly((1,), jnp.int32),
        pages_tables=_ShapeOnly((1, 1), jnp.int32),
        query_start_loc=_ShapeOnly((2,), jnp.int32),
    )

    # GPU default -> cfg=None for both dense and sparse MLA so Executor uses heuristic_cfg_gpu().
    monkeypatch.setattr(mlrpa.jax, "default_backend", lambda: "gpu")
    op.forward_core(q, qpe, kv, kpe, cache, sched)
    op.forward_core(q, qpe, kv, kpe, cache, sched, sparse_selected=_ShapeOnly((2, 2), jnp.int32))
    assert seen_dense_cfgs[-1] is None
    assert seen_sparse_cfgs[-1] is None

    # TPU default -> unchanged explicit TPU configs.
    monkeypatch.setattr(mlrpa.jax, "default_backend", lambda: "tpu")
    op.forward_core(q, qpe, kv, kpe, cache, sched)
    op.forward_core(q, qpe, kv, kpe, cache, sched, sparse_selected=_ShapeOnly((2, 2), jnp.int32))
    assert seen_dense_cfgs[-1] is not None
    assert seen_dense_cfgs[-1].platform == "pallas"
    assert isinstance(seen_sparse_cfgs[-1], SparseMultiLatentRaggedPageAttentionConfig)
    assert seen_sparse_cfgs[-1].num_queries_per_block == 16


# ---------------------------------------------------------------------------
# P1 #8: resolve_moe_defer_tp_reduce enables chunked default on GPU + TPU
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend,expected", [("tpu", True), ("gpu", True), ("cpu", False)])
def test_resolve_moe_defer_tp_reduce_chunked_default(monkeypatch, backend, expected):
    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    assert resolve_moe_defer_tp_reduce(None, path="chunked", blockers=(), ep_size=1) is expected
    assert resolve_moe_defer_tp_reduce(False, path="chunked", blockers=(), ep_size=1) is False


# ---------------------------------------------------------------------------
# P1 #10: _forward_v3_turboquant platform resolution on GPU vs TPU
# ---------------------------------------------------------------------------


def test_rpa_v3_turboquant_uses_auto_platform_on_gpu_and_xla_on_tpu(monkeypatch):
    import ejkernel.modules as ej_modules

    monkeypatch.delenv("FORCE_NATIVE_RUNTIME", raising=False)
    captured_platforms: list[object] = []

    def _tq_spy(*args, platform=None, **kwargs):
        captured_platforms.append(platform)
        return tuple(_ShapeOnly((1,)) for _ in range(6))

    monkeypatch.setattr(ej_modules, "ragged_page_attention_v3_turboquant", _tq_spy)
    resolver = SimpleNamespace(resolve=lambda axes, **kwargs: Ps(*([None] * len(axes))))

    def _run(backend: str, op_cfg=None):
        monkeypatch.setattr(ragged_page_attention.jax, "default_backend", lambda: backend)
        monkeypatch.setattr(
            "easydel.operations.kernels._paged_common.jax.default_backend",
            lambda: backend,
        )
        meta = SimpleNamespace(
            mesh=None,
            runtime_sharding_resolver=SimpleNamespace(with_mesh=lambda _m: resolver),
            get_operation_config=lambda _name: op_cfg,
        )
        op = ragged_page_attention.RaggedPageAttnV3(meta)
        view = SimpleNamespace(
            constants=SimpleNamespace(
                rotation_matrix=_ShapeOnly((16, 16)),
                qjl_projection=_ShapeOnly((16, 16)),
                key_codebook=_ShapeOnly((16,)),
                value_codebook=_ShapeOnly((16,)),
                qjl_dim=16,
            ),
            metadata=SimpleNamespace(
                turboquant_config=SimpleNamespace(bits=4),
                data_parallel_size=1,
                kv_head_shards=1,
            ),
            key_indices_pages=_ShapeOnly((2, 16, 2, 8), jnp.uint8),
            key_signs_pages=_ShapeOnly((2, 16, 2, 2), jnp.uint8),
            key_norms_pages=_ShapeOnly((2, 16, 2, 2), jnp.bfloat16),
            value_indices_pages=_ShapeOnly((2, 16, 2, 8), jnp.uint8),
            value_norms_pages=_ShapeOnly((2, 16, 2), jnp.bfloat16),
        )
        sched = SimpleNamespace(
            request_distribution=_ShapeOnly((3,), jnp.int32),
            context_lens=_ShapeOnly((1,), jnp.int32),
            pages_tables=_ShapeOnly((1, 1), jnp.int32),
            query_start_loc=_ShapeOnly((2,), jnp.int32),
        )
        op._forward_v3_turboquant(
            _ShapeOnly((2, 4, 16)),
            _ShapeOnly((2, 2, 16)),
            _ShapeOnly((2, 2, 16)),
            view,
            sched,
        )

    _run("gpu")
    assert captured_platforms[-1] == "auto"

    _run("gpu", RaggedPageAttentionv3TurboQuantConfig(platform="xla"))
    assert captured_platforms[-1] == "xla"

    _run("tpu")
    assert captured_platforms[-1] == "xla"

    _run("cpu")
    assert captured_platforms[-1] == "xla"


# ---------------------------------------------------------------------------
# P2 #12, #13, #16: KDA rank-major fused_decode, CompressedWindow GPU shard_map,
# and KDA conv decode TileLang eligibility
# ---------------------------------------------------------------------------


def test_kda_rank_major_defaults_fused_decode_true_on_gpu(monkeypatch):
    seen_fused: list[bool] = []

    def _fake_kda_rows_forward(*, fused_decode=False, cache_view, **kwargs):
        seen_fused.append(fused_decode)
        return _ShapeOnly((4, 2, 8)), cache_view

    monkeypatch.setattr(ragged_kda_rank_major, "kda_rows_forward", _fake_kda_rows_forward)
    monkeypatch.setattr(ragged_kda_rank_major.jax, "shard_map", lambda fn, **kwargs: fn)
    monkeypatch.setattr(ragged_kda_rank_major.jnp, "asarray", lambda x, dtype=None: x)
    monkeypatch.setattr(ragged_kda_rank_major.jnp, "zeros", lambda shape, dtype=None: _ShapeOnly(shape, dtype))
    monkeypatch.setattr(
        ragged_kda_rank_major,
        "KDACacheView",
        lambda **kw: SimpleNamespace(**kw),
    )

    class _FakeKDAOp(ragged_kda_rank_major.RaggedKDAOp):
        def __init__(self, metadata):
            self.metadata = metadata

        def resolve_head_axis(self, *_args, **_kwargs):
            return None

    monkeypatch.setattr(
        ragged_kda_rank_major.OperationRegistry,
        "create",
        classmethod(lambda cls, name, meta, **kw: _FakeKDAOp(meta)),
    )

    from easydel.infra.sharding import AxisPolicy, RuntimeShardingResolver

    resolver = RuntimeShardingResolver(AxisPolicy())
    meta = SimpleNamespace(
        mesh=SimpleNamespace(shape={"dp": 2}),
        runtime_sharding_resolver=resolver,
        runtime_dtype=jnp.bfloat16,
        runtime_softmax_dtype=jnp.float32,
        sequence_axis_name="sp",
        platform="jax",
        backend="gpu",
        axis_policy=AxisPolicy(),
        operation_configs=None,
    )
    view = SimpleNamespace(
        q_conv_state=_ShapeOnly((4, 16, 4)),
        k_conv_state=_ShapeOnly((4, 16, 4)),
        v_conv_state=_ShapeOnly((4, 16, 4)),
        recurrent_state=_ShapeOnly((4, 2, 8, 8)),
        metadata=None,
        layer_index=0,
        update_kda_states=lambda *args: view,
    )

    class _SliceableQsl(_ShapeOnly):
        def __getitem__(self, _idx):
            return _ShapeOnly((3,), jnp.int32)

    kwargs = dict(
        query=_ShapeOnly((2, 4, 16)),
        key=_ShapeOnly((2, 4, 16)),
        value=_ShapeOnly((2, 4, 16)),
        beta=_ShapeOnly((2, 4, 2)),
        decay=_ShapeOnly((2, 4, 2, 8)),
        conv_kernels=(_ShapeOnly((16, 4)), _ShapeOnly((16, 4)), _ShapeOnly((16, 4))),
        cache_view=view,
        query_start_loc=_SliceableQsl((2, 3), jnp.int32),
        metadata=meta,
    )

    monkeypatch.setattr(ragged_kda_rank_major.jax, "default_backend", lambda: "gpu")
    ragged_kda_rank_major.kda_ragged_rows_rank_major_forward(**kwargs)
    assert seen_fused[-1] is True

    ragged_kda_rank_major.kda_ragged_rows_rank_major_forward(**kwargs, fused_decode=False)
    assert seen_fused[-1] is False

    monkeypatch.setattr(ragged_kda_rank_major.jax, "default_backend", lambda: "tpu")
    ragged_kda_rank_major.kda_ragged_rows_rank_major_forward(**kwargs)
    assert seen_fused[-1] is False


@pytest.mark.parametrize(
    "backend,platform,expect_sharded",
    [
        ("tpu", None, True),
        ("gpu", None, True),
        ("gpu", "tilelang", True),
        ("gpu", "xla", False),
        ("tpu", "xla", False),
        ("cpu", None, False),
    ],
)
def test_compressed_window_head_parallel_shard_map_supports_multigpu(monkeypatch, backend, platform, expect_sharded):
    monkeypatch.setattr(cw_common.jax, "default_backend", lambda: backend)
    mesh = SimpleNamespace(size=4, shape={"tp": 4})
    resolver = SimpleNamespace(
        resolve=lambda axes, **kwargs: Ps("tp" if axes == [ct.HEAD] else None),
    )
    meta = SimpleNamespace(
        mesh=mesh,
        runtime_sharding_resolver=SimpleNamespace(with_mesh=lambda _m: resolver),
    )
    result = cw_common.head_parallel_shard_map(meta, mode=ct.MODE_TRAIN, platform=platform, batch=2, num_heads=16)
    if expect_sharded:
        assert result["mesh"] is mesh
        assert result["out_specs"] == Ps(None, "tp", None, None)
    else:
        assert result == {}


def test_kda_conv_decode_eligibility_uses_tilelang_validator_on_gpu(monkeypatch):
    monkeypatch.delenv("FORCE_NATIVE_RUNTIME", raising=False)
    monkeypatch.setattr(ragged_kda_decode, "has_tilelang_ffi_support", lambda: True)

    class _FakeJaxArray(_ShapeOnly):
        pass

    monkeypatch.setattr(ragged_kda_decode.jax, "Array", _FakeJaxArray)

    # Shape valid for TileLang (head_dim=192 <= 256, d_conv=12 <= 16, fp16 state),
    # but rejected by Triton (head_dim > 128, d_conv > 8, fp16 state).
    num_heads, head_dim, d_conv = 4, 192, 12
    q = _FakeJaxArray((8, num_heads * head_dim), jnp.bfloat16)
    k = _FakeJaxArray((8, num_heads * head_dim), jnp.bfloat16)
    v = _FakeJaxArray((8, num_heads * head_dim), jnp.bfloat16)
    beta = _FakeJaxArray((8, num_heads), jnp.bfloat16)
    decay = _FakeJaxArray((8, num_heads, head_dim), jnp.bfloat16)
    weights = tuple(_FakeJaxArray((num_heads * head_dim, d_conv), jnp.bfloat16) for _ in range(3))
    pools = tuple(_FakeJaxArray((16, num_heads * head_dim, d_conv), jnp.bfloat16) for _ in range(3))
    state = _FakeJaxArray((16, num_heads, head_dim, head_dim), jnp.float16)

    meta_auto = SimpleNamespace(
        backend="gpu",
        platform="jax",
        mesh=None,
        get_operation_config=lambda _name: None,
    )
    op_auto = ragged_kda_decode.RaggedKDAConvDecodeOp(meta_auto)
    assert (
        op_auto.fused_kernel_unsupported_reason(
            q, k, v, beta, decay, weights, pools, state, conv_dtype=jnp.bfloat16, head_axis=None
        )
        is None
    )

    # Explicit triton config still checks Triton limits and rejects head_dim=192.
    meta_triton = SimpleNamespace(
        backend="gpu",
        platform="jax",
        mesh=None,
        get_operation_config=lambda _name: RaggedKDAConvDecodeConfig(platform="triton"),
    )
    op_triton = ragged_kda_decode.RaggedKDAConvDecodeOp(meta_triton)
    reason = op_triton.fused_kernel_unsupported_reason(
        q, k, v, beta, decay, weights, pools, state, conv_dtype=jnp.bfloat16, head_axis=None
    )
    assert reason is not None
    assert "128" in reason
