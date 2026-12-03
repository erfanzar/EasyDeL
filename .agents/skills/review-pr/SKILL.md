---
name: review-pr
description: High-signal correctness review for EasyDeL pull requests or branch diffs. Use when asked to review a PR, review uncommitted changes, or audit a branch for bugs, package-boundary violations, testing-policy violations, or release/commit hygiene before merge.
---

# Skill: Review PR

Provide a high-signal correctness review. Report only grounded bugs, broken contracts, package-boundary violations, or
concrete testing/release-policy violations. Avoid style nits and speculative concerns.

## Required Context

1. Read `WORKSPACE.md`.
2. Identify changed files via `git diff --name-only` or `gh pr diff --name-only`.
3. Read each touched package's `pyproject.toml` (plus `libs/surgecore/Cargo.toml` for `surgecore`) and docs under
   `libs/<package>/docs/` or `libs/<package>/README.md` (`eray` and `surgecore` have `README.md`, not `docs/`).
4. For testing-policy questions, read `.agents/skills/test-workspace/SKILL.md`.
5. For sharding, mesh, or pipeline-parallel diffs, also apply `.agents/skills/distributed-review/SKILL.md`.
6. For operational changes, read `.agents/ops/OPS.md`.

## Early Stop (GitHub PRs)

```bash
gh pr view <PR> --json state,isDraft,title,body,author,comments
```

Stop if the PR is closed, draft, clearly trivial, or already reviewed and no re-review was requested. Always review
agent-authored PRs when the user asks.

## Review Strategy (Scale To Diff Size)

- **Small / localized diffs** (1–5 files in a single subsystem): perform one focused pass checking both compliance and
  runtime correctness directly; do not spawn a heavy multi-agent fan-out.
- **Large / cross-subsystem PRs**: split into parallel passes where supported (context gathering, contract/policy
  compliance, bug hunting, and independent confirmation of proposed findings; add `.agents/skills/distributed-review/SKILL.md`
  when sharding/PP is touched). If parallel workers are unavailable, run the compliance and bug passes sequentially with
  separate notes and confirm every finding against live source before reporting.

## What To Flag

Flag only issues grounded in code, tests, or repo contracts:

- **Layering violations**: any of `spectrax`, `ejkernel`, `eformer`, `eray`, `surgecore`, or `eyvan` importing `easydel`
  or each other (`[tool.importlinter]`, plus `libs/eyvan/.importlinter` for eyvan internals).
- **Registry / API bypasses**: `easydel` changes bypassing model/trainer/operation/cache/sharding/conversion registries.
- **New `os.environ` knobs**: new env vars added instead of config dataclasses, ContextVars, or explicit setters.
- **Trainer contract drift**: missing either `@Registry.register("trainer-arguments", ...)` or
  `@Registry.register("trainer", ...)`, placing registered trainers in `_LAZY_EXPORTS` instead of eager imports in
  `libs/easydel/easydel/trainers/__init__.py`, or `TrainingArguments` changes missing
  `libs/easydel/easydel/infra/elarge/types/training.py` or `test_training_arguments_save_load_roundtrip.py` coverage.
- **Remote / GCS path bugs**: raw `pathlib.Path` used on GCS/remote URIs instead of `ePath` or
  `libs/spectrax/spectrax/serialization/_fs.py`.
- **Kernel parity gaps**: hardware kernel changes lacking a `Platform.XLA` (`Backend.ANY`) fallback or parity path.
- **Decoder `VANILLA` attention & `O(L^2)` scaling violations**: any decoder/text attention in `modeling_*.py` that
  hard-codes `AttentionMechanisms.VANILLA` / `"vanilla"`, clears `impl_decode = None`, or materializes
  `[B, (H,) L, L]` distance, relative-bias, or dense mask tensors instead of adding a tiled `O(BQ * BKV)` kernel in
  `libs/ejkernel/` (`Platform.XLA` fallback + accelerator kernel) + registered `OperationImpl` in
  `libs/easydel/easydel/operations/kernels/` per Golden Rule #7 (only short fixed-grid vision encoders or tiny-`q_len`
  draft cross-attention like `gemma4_assistant` may ever justify `VANILLA`). For new decoder models, also flag missing
  long-context scaling invariants: `O(L^2)` arrays at `L=131072` under `jax.eval_shape` / jaxpr inspection, non-packed
  `jnp.arange` positions instead of `q_positions` / `kv_positions`, `L + k - 1` conv padding breaking `sp`
  divisibility, broken chunked `lm_head` `float32` logit preservation, or `vocab_size` `tp`-divisibility bugs.
- **eSurge & `surgecore` regressions**: stale cache shapes, accidental MTP enablement, broken DP/KV-page placement
  (including `libs/surgecore/src/engine/dp.rs` and `payload.rs`), Rust `cargo fmt`/`clippy`/`test` failures, stale
  `Cargo.lock`, broken `abi3-py311` wheel builds, or releasing an `easydel` pin before the matching sibling is on PyPI.
- **Model eSurge & modular cache contract violations**: unregistered `*ForCausalLM` heads, registered `CAUSAL_LM` /
  `IMAGE_TEXT_TO_TEXT` / `ANY_TO_ANY` heads missing `(past_key_values, cache_metadata, position_ids, apply_lm_head)` in
  `forward(...)`, `create_{ragged_page,unified_attention}_cache_config` overrides dropping kwargs passed by
  `libs/easydel/easydel/inference/esurge/runners/model_runner.py` (`max_cache_tokens`, `layer_indices`,
  `num_hidden_layers_override`), Python `for ... in range(width)` + `jnp.stack` conv unrolls (use
  `ragged_causal_conv1d`), or new model-local `BaseCache` subclasses outside `libs/easydel/easydel/caching/` instead
  of `HybridCache` / `ParallelHybridCacheView` + `libs/easydel/easydel/infra/mixins/operation_cache.py` (enforced by
  `libs/easydel/tests/inference/esurge/test_model_esurge_contracts.py`).
- **Testing-policy violations**: computation tests marked `@pytest.mark.cpu_ok` to evade `conftest.py`'s CPU guard,
  computation claims backed only by CPU runs (must be stated as unverified on hardware), or weak tests asserting private
  helpers, incidental log strings, or tautologies.
- **Release / hygiene violations**: manual version or pin edits (must use `scripts/release.sh`), out-of-sync `uv.lock`,
  or self-credit trailers (`Co-Authored-By`, `Generated with`).

Do not flag mere style preferences, speculative perf concerns, or trivial lint issues unless lint review was requested.

## Verification

Run the cheapest relevant checks after identifying likely issues:

```bash
uv run lint-imports
uv lock --check   # when any pyproject.toml changed
env -u XLA_FLAGS ENABLE_DISTRIBUTED_INIT=0 JAX_PLATFORMS=tpu,cpu JAX_PLATFORM_NAME=tpu \
  uv run pytest <focused-test-path>
```

When `libs/surgecore` is touched, also verify Rust and CPU tests:

```bash
(cd libs/surgecore && cargo fmt --check)
(cd libs/surgecore && PYO3_PYTHON=$(uv run which python) cargo clippy --locked --all-targets -- -D warnings)
(cd libs/surgecore && PYO3_PYTHON=$(uv run which python) cargo test --locked && cargo test --locked --no-default-features)
ENABLE_DISTRIBUTED_INIT=0 JAX_PLATFORMS=cpu uv run pytest libs/surgecore/tests
```

Computation tests run on the accelerator only (GPU: `JAX_PLATFORMS=cuda,cpu JAX_PLATFORM_NAME=gpu`); the CPU trio is
for non-computation tests (`eray`, `surgecore`, `eyvan`, parsers, config/CLI). Without an accelerator, report
computation claims as **unverified on hardware** — never substitute a CPU run.

## Output

Lead with findings ordered by severity. Each finding needs:

- file and line
- why it is a real bug or contract violation
- the relevant rule or code path
- the smallest credible fix direction

If there are no findings, state that clearly and list residual risk (such as hardware checks not run).
