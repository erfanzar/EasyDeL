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

"""eSurge serving parity for DeepSeek-V4.1 on the shared compressed-window cache (computation test).

Drives the real ``eSurgeRunner`` + engine core (same harness as ``test_deepseek_v4_serving.py``) against a tiny
fp32 DeepSeek-V4.1 with ratio-2 and ratio-1 layers, cross-layer KV sharing (2 KV sources), index sharing and a
candidate source. Every engine token must equal the argmax of a teacher-forced stateless forward of that request's
sequence (the stateless forward is itself pinned to DeepSeek's reference by ``modules/spmd/test_deepseek_v41.py``).

Covered: packed multi-request serving at different prompt lengths, chunked prefill resuming open compression
groups, requests finishing at different times, freed-slot reuse, deterministic repeat. ``index_topk`` and the
candidate budget cover every reachable entry here: a truncating top-k over exact relu-zero ties orders
backend-dependently between the dense and gathered paths, which is not a portable parity target. Real truncating
selection on the cached path is covered by ``test_cached_decode_matches_stateless``.
"""

from __future__ import annotations

import gc
import os

os.environ.setdefault("ENABLE_DISTRIBUTED_INIT", "0")

import easydel as ed
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx
from easydel.inference.esurge.runners import eSurgeRunner
from easydel.inference.sampling_params import SamplingParams
from easydel.modules.deepseek_v41 import DeepseekV41Config

try:
    from ._common import make_core_for_runner, served_request
except ImportError:  # standalone `python test_x.py`
    from _common import make_core_for_runner, served_request

VOCAB = 256
MAX_NEW_TOKENS = 16
_REFERENCE_PAD_LEN = 64
TEXT_PROMPTS = (
    [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5],
    [10, 11, 12, 13, 14],
)


def _make_tiny_v41():
    cfg = DeepseekV41Config(
        vocab_size=VOCAB,
        hidden_size=64,
        num_hidden_layers=6,
        num_nextn_predict_layers=1,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        qk_rope_head_dim=8,
        q_lora_rank=32,
        o_groups=2,
        o_lora_rank=16,
        moe_intermediate_size=32,
        n_routed_experts=8,
        num_experts_per_tok=2,
        compress_ratios=[0, 2, 2, 1, 1, 1, 0],
        kv_source_layer_ids=[1, 3],
        index_source_layer_ids=[1, 3, 5],
        candidate_source_layer_id=3,
        candidate_topk_blocks=64,
        candidate_block_size=2,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=128,
        hc_mult=2,
        hc_sinkhorn_iters=5,
        sliding_window=8,
        rms_norm_eps=1e-6,
        engram_layer_ids=[],
        dspark_target_layer_ids=[3, 4, 5],
        dspark_noise_token_id=VOCAB - 1,
        image_token_id=VOCAB - 2,
        max_position_embeddings=512,
        initializer_range=0.2,
    )
    cfg.moe_force_xla_gmm = True
    cfg.fsdp_is_ep_bound = False
    cfg.attn_dtype = jnp.float32
    cfg.kvdtype = jnp.float32
    _, module_class = ed.get_modules_by_type("deepseek_v41", ed.TaskType.CAUSAL_LM)
    # HIGHEST: on TPU an fp32 matmul at default precision is a single bf16 MXU pass, so the packed decode and the
    # dense reference would compare two bf16-floor computations of different shapes (gaps ~1e-2..1, not a bug).
    model = module_class(
        config=cfg,
        rngs=spx.Rngs(0),
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
    )
    model.eval()
    return model


class _ServingHarness:
    def __init__(
        self,
        model,
        *,
        long_prefill_token_threshold: int | None = None,
        max_num_batched_tokens: int = 64,
        max_num_seqs: int = 2,
        min_token_pad: int = 16,
    ):
        self.runner = eSurgeRunner(
            model=model,
            hbm_utilization=0.02,
            page_size=16,
            max_cache_tokens=2048,
            max_model_len=128,
            max_num_batched_tokens=max_num_batched_tokens,
            min_input_pad=1,
            min_token_pad=min_token_pad,
            max_num_seqs=max_num_seqs,
            max_num_seq_buckets=[max_num_seqs],
            async_scheduling=False,
            use_aot_forward=False,
            verbose=False,
            enable_overlap_execution=False,
            enable_sampler_metrics=False,
        )
        self.runner.compile(max_num_batched_tokens=max_num_batched_tokens)
        self.scheduler = make_core_for_runner(
            self.runner,
            max_num_batched_tokens=max_num_batched_tokens,
            enable_prefix_caching=True,  # the compressed-window guard must force this off
            async_scheduling=False,
            long_prefill_token_threshold=long_prefill_token_threshold,
        )
        self._req_counter = 0

    def generate_greedy(self, request_specs: list[dict]) -> list[list[int]]:
        requests = []
        for spec in request_specs:
            req = served_request(
                request_id=f"req-{self._req_counter}",
                prompt_token_ids=list(spec["prompt_token_ids"]),
                sampling_params=SamplingParams(
                    max_tokens=int(spec.get("max_tokens", MAX_NEW_TOKENS)), temperature=0.0, ignore_eos=True
                ),
                eos_token_id=None,
            )
            self._req_counter += 1
            requests.append(req)
            self.scheduler.add_request(req)
        for _ in range(64 * len(requests)):
            scheduler_output = self.scheduler.schedule()
            output = self.runner.execute_model(scheduler_output)
            self.scheduler.commit(scheduler_output, output)
            if all(r.is_finished() for r in requests):
                break
        else:
            raise AssertionError("generation did not finish within the step budget")
        outputs = [list(r.output_token_ids) for r in requests]
        for spec, toks in zip(request_specs, outputs, strict=True):
            assert len(toks) == int(spec.get("max_tokens", MAX_NEW_TOKENS))
        return outputs

    def close(self) -> None:
        self.runner.shutdown()
        self.runner.executor_manager.kv_pages = None
        self.runner = None
        self.scheduler = None
        gc.collect()


def _assert_matches_stateless_reference(model, prompt_ids, generated_ids, *, tie_tolerance: float = 5e-4) -> None:
    from easydel.utils.inference_mode import set_inference_mode

    full = [*prompt_ids, *generated_ids]
    padded = full + [0] * (_REFERENCE_PAD_LEN - len(full))
    ids = jnp.asarray([padded], dtype=jnp.int32)
    with model.mesh, set_inference_mode():
        logits = np.asarray(
            model(input_ids=ids, position_ids=jnp.arange(_REFERENCE_PAD_LEN, dtype=jnp.int32)[None, :]).logits.astype(
                jnp.float32
            )
        )[0]
    assert np.isfinite(logits[: len(full)]).all()
    n_prompt = len(prompt_ids)
    mismatches = []
    for step, token in enumerate(generated_ids):
        row = logits[n_prompt + step - 1]
        gap = float(row.max() - row[int(token)])
        if int(row.argmax()) != int(token) and gap > tie_tolerance:
            mismatches.append((step, int(token), int(row.argmax()), gap))
    assert not mismatches, f"eSurge diverged from the stateless forward (step, engine, ref, gap): {mismatches}"


@pytest.fixture(scope="module")
def tiny_v41_model():
    return _make_tiny_v41()


def test_deepseek_v41_esurge_greedy_parity_and_slot_lifecycle(tiny_v41_model):
    model = tiny_v41_model
    harness = _ServingHarness(model)
    try:
        assert harness.scheduler.enable_prefix_caching is False
        from easydel.caching.compressed_window import SharedCompressedWindowCache

        assert isinstance(harness.runner.executor_manager.kv_pages, SharedCompressedWindowCache)
        served = harness.generate_greedy([{"prompt_token_ids": p} for p in TEXT_PROMPTS])
        assert len({tuple(s) for s in served}) == 2 and all(len(set(s)) > 1 for s in served), served
        for prompt, generated in zip(TEXT_PROMPTS, served, strict=True):
            _assert_matches_stateless_reference(model, list(prompt), generated)

        skew = [
            {"prompt_token_ids": TEXT_PROMPTS[0], "max_tokens": 6},
            {"prompt_token_ids": TEXT_PROMPTS[1], "max_tokens": 18},
        ]
        skew_served = harness.generate_greedy(skew)
        for spec, generated in zip(skew, skew_served, strict=True):
            _assert_matches_stateless_reference(model, list(spec["prompt_token_ids"]), generated)
        assert skew_served[1][:MAX_NEW_TOKENS] == served[1]

        wave_prompts = ([42, 7, 99, 5], [23, 55, 8, 13, 21, 34, 2])
        wave_served = harness.generate_greedy([{"prompt_token_ids": list(p)} for p in wave_prompts])
        for prompt, generated in zip(wave_prompts, wave_served, strict=True):
            _assert_matches_stateless_reference(model, list(prompt), generated)

        repeated = harness.generate_greedy([{"prompt_token_ids": p} for p in TEXT_PROMPTS])
        assert repeated == served
    finally:
        harness.close()


def test_deepseek_v41_esurge_chunked_prefill_parity(tiny_v41_model):
    """Chunks of 3 tokens split ratio-2 groups across scheduler steps; open-group state must carry over."""
    model = tiny_v41_model
    harness = _ServingHarness(model, long_prefill_token_threshold=3)
    try:
        served = harness.generate_greedy([{"prompt_token_ids": p} for p in TEXT_PROMPTS])
        for prompt, generated in zip(TEXT_PROMPTS, served, strict=True):
            _assert_matches_stateless_reference(model, list(prompt), generated)
    finally:
        harness.close()


def test_deepseek_v41_esurge_mixed_decode_and_prefill_chunks_parity(tiny_v41_model):
    """Continuous batching mixing 1-token decode slots and multi-token prefill slots matches stateless reference."""
    model = tiny_v41_model
    harness = _ServingHarness(model, max_num_batched_tokens=128, max_num_seqs=8)
    try:
        wave1_prompts = [
            [(3 * i + 7) % (VOCAB - 4) + 1 for i in range(33)],
            [(5 * i + 11) % (VOCAB - 4) + 1 for i in range(29)],
            [(7 * i + 13) % (VOCAB - 4) + 1 for i in range(31)],
            [(11 * i + 17) % (VOCAB - 4) + 1 for i in range(27)],
        ]
        wave2_prompts = [
            [(13 * i + 19) % (VOCAB - 4) + 1 for i in range(35)],
            [(17 * i + 23) % (VOCAB - 4) + 1 for i in range(37)],
        ]
        all_reqs = []
        for p in wave1_prompts:
            req = served_request(
                request_id=f"mix-w1-{harness._req_counter}",
                prompt_token_ids=list(p),
                sampling_params=SamplingParams(max_tokens=8, temperature=0.0, ignore_eos=True),
                eos_token_id=None,
            )
            harness._req_counter += 1
            harness.scheduler.add_request(req)
            all_reqs.append((p, req))

        # Prefill wave1 in bucket 128 (_multi_slot_chunks) and run 2 decode steps.
        for _ in range(3):
            out_sched = harness.scheduler.schedule()
            out_exec = harness.runner.execute_model(out_sched)
            harness.scheduler.commit(out_sched, out_exec)

        # Inject wave2 mid-decode -> bucket 128 mixes 4 decode slots + 2 prefill slots
        # (_mixed_decode_and_prefill_chunks across sliding, KV-source, shared-topk, and candidate layers).
        for p in wave2_prompts:
            req = served_request(
                request_id=f"mix-w2-{harness._req_counter}",
                prompt_token_ids=list(p),
                sampling_params=SamplingParams(max_tokens=8, temperature=0.0, ignore_eos=True),
                eos_token_id=None,
            )
            harness._req_counter += 1
            harness.scheduler.add_request(req)
            all_reqs.append((p, req))

        for _ in range(128):
            out_sched = harness.scheduler.schedule()
            out_exec = harness.runner.execute_model(out_sched)
            harness.scheduler.commit(out_sched, out_exec)
            if all(r.is_finished() for _, r in all_reqs):
                break
        else:
            raise AssertionError("mixed decode+prefill generation did not finish within step budget")

        for prompt, req in all_reqs:
            generated = list(req.output_token_ids)
            assert len(generated) == 8
            _assert_matches_stateless_reference(model, list(prompt), generated)
    finally:
        harness.close()


def test_deepseek_v41_esurge_single_slot_ced_compact_tail_parity(tiny_v41_model):
    """Regression: ``max_num_seqs=1`` compiling ``T=2`` triggers CED ``compact_len=1`` (``_single_col``)
    with full-width ``shared['topk']`` / ``shared['candidates']`` ``[1, 2, w]``; ``_single_col`` must slice column 0.

    Also exercises ``_skip_tail``, ``_compact_tail`` (``n_live=1``, ``col_offset=1`` at ``p=[4, 5]`` with ``reach=15``
    on a 20-token prompt chunked at 2 tokens/step), and ``_full_tail`` at runtime with full greedy parity.
    """
    model = tiny_v41_model
    prompt = [3 + (i * 7) % (VOCAB - 8) for i in range(20)]
    harness = _ServingHarness(
        model,
        long_prefill_token_threshold=2,
        max_num_batched_tokens=16,
        max_num_seqs=1,
        min_token_pad=1,
    )
    try:
        served = harness.generate_greedy([{"prompt_token_ids": prompt}])
        _assert_matches_stateless_reference(model, prompt, served[0])
    finally:
        harness.close()


def _poison_cache_view(
    view,
    *,
    rng: np.random.Generator,
    slots_to_poison: tuple[int, ...],
    include_stream_state: bool,
    cache_position_value: int = 99,
):
    if view is None:
        return None
    updates = {}
    for name in ("window_kv", "compressed_kv", "index_k"):
        arr = getattr(view, name)
        if arr is None:
            continue
        buf = np.asarray(arr, dtype=np.float32).copy()
        for s in slots_to_poison:
            junk = rng.standard_normal(buf[s].shape).astype(np.float32) * 1e3
            junk[..., ::4] = np.nan
            buf[s] = junk
        updates[name] = jnp.asarray(buf, dtype=arr.dtype)
    if include_stream_state:
        for name in ("compressor_kv_state", "compressor_score_state"):
            arr = getattr(view, name)
            if arr is None:
                continue
            buf = np.asarray(arr, dtype=np.float32).copy()
            for s in slots_to_poison:
                buf[s] = np.nan
            updates[name] = jnp.asarray(buf, dtype=arr.dtype)
        pos = np.asarray(view.cache_position, dtype=np.int32).copy()
        for s in slots_to_poison:
            pos[s] = cache_position_value
        updates["cache_position"] = jnp.asarray(pos, dtype=view.cache_position.dtype)
    return view.replace(**updates)


def test_deepseek_v41_esurge_poisoned_stale_cache_parity(tiny_v41_model):
    """Poisoned physical cache buffers (garbage + NaN on Slot 0) must never leak across reset_slots or prefill/decode."""
    model = tiny_v41_model
    harness = _ServingHarness(model, max_num_batched_tokens=64, max_num_seqs=2, min_token_pad=16)
    try:
        rng = np.random.default_rng(12345)
        cache = harness.runner.executor_manager.kv_pages

        # Phase 1: poison all slots with NaN + garbage, then verify reset_slots clears every buffer cleanly.
        poisoned_all = type(cache)(
            views=[
                _poison_cache_view(v, rng=rng, slots_to_poison=(0, 1), include_stream_state=True) for v in cache.views
            ]
        )
        cleaned = poisoned_all.reset_slots(np.asarray([0, 1], dtype=np.int32))
        for view in cleaned.views:
            if view is None:
                continue
            for name in ("window_kv", "compressed_kv", "index_k", "compressor_kv_state", "compressor_score_state"):
                arr = getattr(view, name)
                if arr is not None:
                    assert np.all(np.asarray(arr, dtype=np.float32) == 0.0)
            assert np.all(np.asarray(view.cache_position, dtype=np.int32) == 0)

        # Phase 2: poison Slot 0's physical buffers WITHOUT reset_slots (Slot 1 clean zeros), relying strictly on
        # stream_state_only reset + kernel masking during packed B=2 prefill + decode.
        poisoned_slot0 = type(cleaned)(
            views=[
                _poison_cache_view(v, rng=rng, slots_to_poison=(0,), include_stream_state=True) for v in cleaned.views
            ]
        )
        harness.runner.executor_manager.kv_pages = poisoned_slot0

        prompts = [
            [3 + (i * 5) % (VOCAB - 8) for i in range(32)],
            [7 + (i * 11) % (VOCAB - 8) for i in range(24)],
        ]
        served = harness.generate_greedy([{"prompt_token_ids": p} for p in prompts])
        for prompt, generated in zip(prompts, served, strict=True):
            _assert_matches_stateless_reference(model, prompt, generated)
    finally:
        harness.close()


def test_deepseek_v41_esurge_zero_gather_decode_inactive_and_poisoned_slots_parity(tiny_v41_model):
    """Zero-gather GPU decode (``_single_col`` -> ``_decode`` -> ``compressed_window_extend`` BLK=1) matches
    stateless reference for B=1 and B=4 active requests inside an 8-slot cache with NaN-poisoned inactive slots.

    Exercises both ``total == 1`` / decode-twin ``_single_col(out_width=1)`` and ``1 < total <= sliding_window``
    single-column ``_single_col(out_width=total)`` across sliding, KV-source, shared-topk, and candidate layers.
    """
    model = tiny_v41_model
    harness = _ServingHarness(model, max_num_batched_tokens=64, max_num_seqs=8, min_token_pad=1)
    try:
        rng = np.random.default_rng(67890)
        cache = harness.runner.executor_manager.kv_pages

        # Phase 1: B=1 active in 8-slot cache; poison inactive slots 1..7 (keeping cache_position=0) and poison
        # active slot 0's physical buffers to verify zero NaN leakage across unwritten ring/entry/inactive slots.
        poisoned_b1 = type(cache)(
            views=[
                _poison_cache_view(
                    v,
                    rng=rng,
                    slots_to_poison=tuple(range(8)),
                    include_stream_state=True,
                    cache_position_value=0,
                )
                for v in cache.views
            ]
        )
        harness.runner.executor_manager.kv_pages = poisoned_b1
        prompt_b1 = [5 + (i * 13) % (VOCAB - 8) for i in range(19)]
        served_b1 = harness.generate_greedy([{"prompt_token_ids": prompt_b1, "max_tokens": MAX_NEW_TOKENS}])
        _assert_matches_stateless_reference(model, prompt_b1, served_b1[0])
        for view in harness.runner.executor_manager.kv_pages.views:
            if view is not None:
                pos = np.asarray(view.cache_position, dtype=np.int32)
                assert int(np.sum(pos > 0)) <= 1, f"inactive slots mutated during B=1 decode: {pos}"

        # Phase 2: B=4 staggered requests inside 8 slots with all 8 slots starting NaN-poisoned; active count drops
        # 4 -> 3 -> 2 -> 1 as requests finish at different steps, hitting T=4, 2, 1 decode buckets.
        cleaned = harness.runner.executor_manager.kv_pages.reset_slots(np.arange(8, dtype=np.int32))
        poisoned_b4 = type(cleaned)(
            views=[
                _poison_cache_view(
                    v,
                    rng=rng,
                    slots_to_poison=tuple(range(8)),
                    include_stream_state=True,
                    cache_position_value=0,
                )
                for v in cleaned.views
            ]
        )
        harness.runner.executor_manager.kv_pages = poisoned_b4
        specs_b4 = [
            {"prompt_token_ids": [3 + (i * 3) % (VOCAB - 8) for i in range(9)], "max_tokens": 6},
            {"prompt_token_ids": [7 + (i * 5) % (VOCAB - 8) for i in range(13)], "max_tokens": 10},
            {"prompt_token_ids": [11 + (i * 7) % (VOCAB - 8) for i in range(17)], "max_tokens": 14},
            {"prompt_token_ids": [17 + (i * 11) % (VOCAB - 8) for i in range(21)], "max_tokens": 18},
        ]
        served_b4 = harness.generate_greedy(specs_b4)
        for spec, generated in zip(specs_b4, served_b4, strict=True):
            _assert_matches_stateless_reference(model, list(spec["prompt_token_ids"]), generated)
        for view in harness.runner.executor_manager.kv_pages.views:
            if view is not None:
                pos = np.asarray(view.cache_position, dtype=np.int32)
                assert int(np.sum(pos > 0)) <= 4, f"inactive slots mutated during B=4 decode: {pos}"
    finally:
        harness.close()
