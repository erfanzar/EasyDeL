---
name: add-easydel-model
description: Add or update an EasyDeL model family, task head, configuration, registry entry, HF weight conversion via reform_param, or module test under libs/easydel/easydel/modules. Use for model zoo directories, AutoEasyDeLModel loading, TaskType registration, fused projection layout integration, hybrid/sparse cache wiring, or model tests.
---

# Skill: Add Or Update An EasyDeL Model

This is a specialization of `.agents/skills/run-research/SKILL.md`.

Load and follow `run-research` first. This skill covers the model-zoo contracts under `libs/easydel/easydel/modules`.

## First Reads

Read these authoritative code surfaces before editing:

- `WORKSPACE.md`
- `libs/easydel/pyproject.toml`
- `libs/easydel/easydel/infra/base_config.py`
- `libs/easydel/easydel/infra/base_module.py`
- `libs/easydel/easydel/infra/factory.py`
- `libs/easydel/easydel/infra/mixins/bridge.py`
- `libs/easydel/easydel/infra/mixins/operation_cache.py`
- `libs/easydel/easydel/caching/hybrid/cache.py` (`HybridCache`, `ParallelHybridCacheView`)
- `libs/easydel/easydel/modules/__init__.py`
- `libs/easydel/easydel/modules/_base/` (`causal_lm_module.py`, `sequence_classification_module.py`,
  `embedding_module.py`, `vision_language_module.py`, etc.)
- `libs/easydel/easydel/modules/auto/auto_modeling.py`
- `libs/easydel/easydel/layers/__init__.py` and the core reusable layer surfaces under `libs/easydel/easydel/layers/`:
  - `libs/easydel/easydel/layers/attention/{_unified.py,_flexible.py,_decoder_base.py,_dsa.py,_compressed_window.py}`
  - `libs/easydel/easydel/layers/linears/{_linear.py,_linear_moe.py,_linear_quantized.py,_grouped.py}`
  - `libs/easydel/easydel/layers/rotary/{_rotary.py,_modules.py,_compute_fns.py,_configs.py}`
  - `libs/easydel/easydel/layers/norms/_norms.py` (`RMSNorm`, `RMSNormGated`, `ExpertRMSNorm`)
  - `libs/easydel/easydel/layers/moe/{_moe_module.py,_routing.py,_experts.py}` (`BaseMoeModule`, `TopKRouter`,
    `GatedMoEExperts`)
  - `libs/easydel/easydel/layers/residual/{_gated.py,_manifold.py,_attention.py,_orthogonal.py}` (`GatedResidual`,
    `ManifoldHyperConnection`, `BlockAttentionResidual`, `OrthogonalResidualGate`)
  - `libs/easydel/easydel/layers/layouts/{_builders.py,_dense.py,_moe.py,_reform.py}`
  - `libs/easydel/easydel/layers/embeddings/{_embeddings.py,_vision.py}`
  - `libs/easydel/easydel/layers/linear_attention/{_conv_state.py,_depthwise_conv.py,_kda.py,_masking.py,_short_conv.py}`
    (including `ChannelMajorConv1D` in `_depthwise_conv.py`)
  - `libs/easydel/easydel/layers/mlp.py` (`GatedMLP`, `UngatedMLP`, MLP helpers)
- `.agents/skills/add-easydel-layer/SKILL.md` (load whenever a model needs a new reusable capability or shared-layer
  extension)
- `libs/easydel/docs/infra/elarge_model.md` (when wiring into eLarge)

Note: `libs/easydel/docs/infra/adding_models.md` still shows older 5D sharding and manual `get_partition_rules()`
examples — treat `infra/base_config.py`, `infra/base_module.py`, and modern model modules below as authoritative.

Open an adjacent exemplar matching the architecture:

- Dense causal LM: `libs/easydel/easydel/modules/qwen3/{qwen3_configuration.py,modeling_qwen3.py,__init__.py}` +
  `libs/easydel/tests/modules/spmd/test_qwen3.py`
- Hybrid / linear attention (GDN):
  `libs/easydel/easydel/modules/qwen3_next/{qwen3_next_configuration.py,modeling_qwen3_next.py}` (uses
  `RaggedGatedDeltaRule` from `libs/easydel/easydel/operations/kernels/inference_gdn.py`)
- Sparse attention (DSA):
  `libs/easydel/easydel/modules/glm5_next/{glm5_next_configuration.py,modeling_glm5_next.py}` (uses
  `DeepSeekSparseAttention` and `dsa_segment_pool_scope`)

## Reuse & Extend `easydel/layers/` — Never Fork Core Primitives

Non-negotiable contract for every model addition or update:

- **Inspect `libs/easydel/easydel/layers/` FIRST** before writing any layer class in `modeling_<family>.py`. Check
  whether `UnifiedAttention` / `DeepSeekSparseAttention`, `ParallelLinear` / `ColumnParallelLinear` /
  `RowParallelLinear`, `ParallelMoELinear` / `BaseMoeModule` / `TopKRouter` / `GatedMoEExperts`, `get_rope` /
  `RotaryEmbedding`, `RMSNorm` / `RMSNormGated` / `ExpertRMSNorm`, `Embed`, `GatedResidual` /
  `ManifoldHyperConnection` / `BlockAttentionResidual` / `OrthogonalResidualGate`, `ChannelMajorConv1D`,
  `BaseCausalLMModule` (standard `lm_head` / `compute_lm_logits` / `apply_lm_head`), fused layouts (`layouts/`), and
  `GatedMLP` / `UngatedMLP` (`mlp.py`) already cover the primitive or can be cleanly extended.
- **NEVER write model-local forks of core primitives inside `modeling_<family>.py`.** Do not add `<Model>RotaryEmbedding`,
  `<Model>Linear*`, `<Model>LMHead`, `<Model>RMSNorm`, ad-hoc per-expert norm forks, custom `<Model>MLP` /
  `<Model>TopKRouter` / `<Model>Experts` duplicates, custom 100+ line `shard_map` MoE grouped-matmul / routing loops,
  custom attention loops, custom channel-major conv1d wrappers, or model-local residual gate forks. Always consume shared
  primitives (`config.get_basic_rope(...)` / `get_rope`, `ParallelLinear` / `ColumnParallelLinear` /
  `RowParallelLinear`, `BaseCausalLMModule`'s standard `lm_head` / chunked-loss path, `GatedMLP` / `UngatedMLP`,
  `BaseMoeModule.moe_call(...)` + `TopKRouter` + `GatedMoEExperts` / `ParallelMoELinear`, `UnifiedAttention`,
  `ChannelMajorConv1D`, `RMSNorm` / `ExpertRMSNorm`, and `OrthogonalResidualGate` / `easydel/layers/residual/`).
- **Extend shared layers instead of duplicating them.** When a new architecture genuinely needs a new option (e.g.,
  on-the-fly or interleaved RoPE, `output_dtype` / FP32-accumulating `ParallelLinear`, a `post_expert_norm` hook in
  `BaseMoeModule`, or a new residual gate or norm variant), load `.agents/skills/add-easydel-layer/SKILL.md` and
  **extend the shared layer in `libs/easydel/easydel/layers/`** cleanly — backward-compatible and default-off,
  preserving quantization, LoRA (`eLoRA`), fused layouts, logical sharding, gradient checkpointing / remat, and
  cold-import safety — then consume it from `modeling_<family>.py`.
- **Keep `modeling_<family>.py` thin and declarative.** Model files must focus strictly on architecture wiring,
  decoder/block composition, config-to-layer plumbing, and HF `reform_param` / key-rule glue.

## Required Surfaces

A new model family needs:

- `libs/easydel/easydel/modules/<family>/<family>_configuration.py` with `@register_config("<model_type>")`
- `libs/easydel/easydel/modules/<family>/modeling_<family>.py` with `@register_module(TaskType.<task>, ...)`
- `libs/easydel/easydel/modules/<family>/__init__.py`
- **Registration in `libs/easydel/easydel/modules/__init__.py`** (import and add to `__all__` — without this,
  `@register_config` and `@register_module` never execute when `AutoEasyDeLModel*` resolves model types)
- Task heads subclassing the matching base under `libs/easydel/easydel/modules/_base/` (e.g., `BaseCausalLMModule`,
  `BaseSequenceClassificationModule`, `BaseEmbeddingModule`) and declaring `_config_class`, `_model_type`, and
  `_task_type`
- Tests under `libs/easydel/tests/modules/spmd/test_<family>.py` (and `libs/easydel/tests/modules/mpmd/` when adding a
  pipelineable layer stack)

Use `TaskType`, `register_config`, and `register_module` from `libs/easydel/easydel/infra/factory.py`. Never add a side
registry or bypass `AutoEasyDeLModel*`.

## Conversion And HF Compatibility

Individual models do **not** implement `from_torch` or `to_torch`:

- PyTorch export is centralized in `EasyDeLBaseModule.to_torch` (`libs/easydel/easydel/infra/base_module.py`).
- PyTorch import lives in `EasyBridgeMixin._from_torch_pretrained` (`libs/easydel/easydel/infra/mixins/bridge.py`).
- Models hook custom weight remapping, transposes, or projection fusion into `EasyDeLBaseModule._get_reform_param` by
  defining `@property def reform_param` on the relevant submodules (e.g., `GatedMLP.reform_param` in
  `libs/easydel/easydel/layers/mlp.py`, `GatedMoEExperts.reform_param` in `libs/easydel/easydel/layers/moe/_experts.py`,
  `Qwen3NextLinearAttentionLayout.reform_param` in `modeling_qwen3_next.py`) and reusing built-in helpers in
  `libs/easydel/easydel/layers/layouts/_reform.py` (e.g., `pretransposed_weight_reform_param`,
  `gate_up_fusion_reform_param`, `qkv_fusion_reform_param`, `moe_gate_up_fusion_reform_param`).
- **NEVER override `EasyDeLBaseModule._get_reform_param()` with a model-local mixin.** Always express weight conversion
  through submodule `@property def reform_param` and built-in `_reform.py` helpers; if a genuinely new export/import
  semantic is missing, extend `StateDictConverter` (`libs/easydel/easydel/utils/parameters_transformation.py`) rather
  than bypassing it per model.
- For vendor Hub checkpoint key renaming (e.g., mapping alternative prefix/module names), declare
  `checkpoint_key_rules: ClassVar[KeyRuleSet]` using `libs/easydel/easydel/utils/checkpoint_keys.py` on the model class
  instead of ad-hoc key-rewriting hooks.
- Add or update coverage in `libs/easydel/tests/modules/test_conversion_roundtrip.py` (`DENSE_MODELS`, `MOE_MODELS`,
  `SSM_MODELS`, `ROUNDTRIP_MODELS`, `KNOWN_GAPS`) and verify tensor names, shapes, transposes, fused packing, and
  dtypes on real tensors.

When the model uses fused QKV, fused gate/up, fused MoE experts, quantized linears, or pre-quantized checkpoint
formats, also load `.agents/skills/quantization-layout/SKILL.md`.

## Architecture, Pipeline & Cache Contracts

- **6-axis sharding:** use EasyDeL's 6-axis convention `("pp", "dp", "fsdp", "ep", "tp", "sp")` via `EasyDeLBaseConfig`,
  `PartitionAxis`, and `spectrax.sharding` (`.agents/skills/spectrax-sharding/SKILL.md`). Reuse and extend shared
  layers in `libs/easydel/easydel/layers/` rather than writing model-local sharding or compute helpers.
- **Layer stack, remat & MPMD PP:** wire decoder stacks through `EasyDeLLayerStackMixin` (`assign_layer_stage`,
  `scan_layers`, `auto_remat`, `checkpoint_name` in `infra/base_module.py`) so gradient checkpointing, scanned layers,
  and MPMD pipeline parallelism work cleanly.
- **Cache & mask alignment:** for sliding-window, hybrid, linear-attention, or sparse models, keep `config.layer_types`
  and `config.get_mask_details()` consistent with the cache config and attention operations (mismatches fail silently
  or surface as distant shape errors; see `.agents/skills/debug-easydel-cache/SKILL.md`).
- **Modular caching & eSurge serving compatibility (required for every new model):**
  - **NEVER add a new model-local `BaseCache` subclass outside `libs/easydel/easydel/caching/`.** Use shared
    `HybridCache` / `ParallelHybridCacheView` + `libs/easydel/easydel/infra/mixins/operation_cache.py` (letting
    registered operations declare cache views instead of bespoke `init_cache` overrides).
  - Decorate every `*ForCausalLM` head with `@register_module(...)`, accept `past_key_values`, `cache_metadata`,
    `position_ids`, and `apply_lm_head` in `forward(...)` on every `CAUSAL_LM` / `IMAGE_TEXT_TO_TEXT` / `ANY_TO_ANY`
    head, and accept all `libs/easydel/easydel/inference/esurge/runners/model_runner.py` kwargs (`max_cache_tokens`,
    `layer_indices`, `num_hidden_layers_override`) in any `create_ragged_page_cache_config` or
    `create_unified_attention_cache_config` override.
  - **NEVER write Python `for ... in range(width)` + `jnp.stack` conv unrolls** in `modules/` (O(`width`) compile/HBM
    OOM cliff on serving buckets) — use `OperationRegistry.create("ragged_causal_conv1d", ...)` and
    `recurrent_state_indices` slot indexing.
- **NEVER hard-code `AttentionMechanisms.VANILLA` / `"vanilla"` or clear `impl_decode = None` in decoder/text
  attention:** always respect `config.attn_mechanism` and decode dispatch via `FlexibleAttentionModule` /
  `UnifiedAttention`. Only short fixed-grid vision encoders or tiny-`q_len` draft cross-attention (e.g.,
  `libs/easydel/easydel/modules/gemma4_assistant/modeling_gemma4_assistant.py`) may ever justify `VANILLA`.
- **NEVER materialize `[B, (H,) L, L]` distance, relative-bias, or dense mask tensors in `modeling_*.py`:** if an
  architecture needs custom attention features (per-token sinks, relative bias, custom gating), implement a tiled
  `O(BQ * BKV)` kernel in `libs/ejkernel/` (mandatory `Platform.XLA`, `Backend.ANY` fallback + accelerator kernel;
  `.agents/skills/add-ejkernel-kernel/SKILL.md`) plus a registered `OperationImpl` in
  `libs/easydel/easydel/operations/kernels/` (`.agents/skills/port-ejkernel-to-easydel-operation/SKILL.md`) per Golden
  Rule #7.
- **Long-context & SP/TP scaling invariants (required for every new decoder model):**
  - Confirm zero `O(L^2)` arrays at `L=131072` via `jax.eval_shape` / jaxpr inspection.
  - Use packed `q_positions` / `kv_positions` (and segment masks) rather than bare `jnp.arange(q_len)` on packed inputs.
  - Keep convolutions SP-safe and length-preserving (no `L + k - 1` sequence padding that breaks `sp` divisibility).
  - Preserve `float32` logits on chunked `lm_head` paths when configured, and handle `tp` divisibility of `vocab_size`.
- Derive vocabulary-sensitive dimensions from tensors when present, preserve public output containers/shapes, and keep
  attention softmax in `attn_softmax_dtype` (default `float32`).

## Verification

Model tests execute JAX numerics and must run on an accelerator (TPU shown; GPU:
`JAX_PLATFORMS=cuda,cpu JAX_PLATFORM_NAME=gpu`). A CPU run is not validation — without an accelerator, report the
change as unverified on hardware:

```bash
env -u XLA_FLAGS ENABLE_DISTRIBUTED_INIT=0 JAX_PLATFORMS=tpu,cpu JAX_PLATFORM_NAME=tpu \
  uv run pytest libs/easydel/tests/modules/spmd/test_<family>.py

env -u XLA_FLAGS ENABLE_DISTRIBUTED_INIT=0 JAX_PLATFORMS=tpu,cpu JAX_PLATFORM_NAME=tpu \
  uv run pytest libs/easydel/tests/modules/test_conversion_roundtrip.py -k <family>
```

When touching decoder layer stacks or pipeline stage assignment, also verify MPMD coverage:

```bash
env -u XLA_FLAGS ENABLE_DISTRIBUTED_INIT=0 JAX_PLATFORMS=tpu,cpu JAX_PLATFORM_NAME=tpu \
  uv run pytest libs/easydel/tests/modules/test_pipeline_stage_constructor_coverage.py \
                libs/easydel/tests/modules/mpmd/test_<family>.py

uv run lint-imports
```

When also extending a shared layer under `libs/easydel/easydel/layers/`, run the cold-import safety guard
(`libs/easydel/tests/layers/test_import_safety.py`, `cpu_ok`) and matching layer tests per
`.agents/skills/add-easydel-layer/SKILL.md`.

For every new decoder model, also run the pure-AST CPU hygiene gates
(`libs/easydel/tests/infra/test_long_context_hygiene.py` and
`libs/easydel/tests/inference/esurge/test_model_esurge_contracts.py`, both `cpu_ok`) plus a long-context scaling check
(`jax.eval_shape` / jaxpr inspection at `L=131072`) confirming no `O(L^2)` tensors, packed `q_positions` /
`kv_positions`, SP-safe length-preserving convs, chunked `lm_head` `float32` logit preservation, and `vocab_size` `tp`
divisibility.

Do not claim training or serving readiness from constructor-only tests. For eLarge training or eSurge serving claims,
also load `.agents/skills/train-elarge/SKILL.md` or `.agents/skills/debug-esurge/SKILL.md`.
