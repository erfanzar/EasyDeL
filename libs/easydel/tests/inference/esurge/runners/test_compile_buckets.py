# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import OrderedDict

import numpy as np
import pytest
from easydel.inference.esurge.runners.execution_manager import ExecutionManager
from easydel.inference.esurge.runners.executors.compile_orchestrator import CompileOrchestrator
from easydel.inference.esurge.runners.executors.sampler_executor import SamplerRuntime
from easydel.inference.esurge.runners.model_runner import eSurgeRunner
from easydel.inference.esurge.runners.window_planner import WindowPlanner


def test_explicit_oversized_request_bucket_keeps_exact_runtime_cap():
    buckets = WindowPlanner.init_seq_buckets(
        user_buckets=[32],
        max_num_seqs=16,
        min_input_pad=16,
    )

    assert buckets == [16, 32]
    planner = WindowPlanner(num_tokens_paddings=[16], max_num_seq_buckets=buckets)
    assert planner.get_current_bucket(16) == 16


class _SpmdMesh:
    is_mpmd = False


class _MpmdMesh:
    is_mpmd = True


class _Model:
    mesh = _SpmdMesh()


class _MpmdModel:
    mesh = _MpmdMesh()


def test_spmd_compile_prepares_full_bucket_grid():
    manager = ExecutionManager.__new__(ExecutionManager)
    manager.model = _Model()
    manager.use_aot_forward = False
    manager.min_input_pad = 4
    manager._sampler_min_input_pad = 1
    manager._model_num_tokens_paddings = []

    model_step_calls: list[tuple[int, int]] = []
    sampler_calls: list[int] = []

    manager._compile_model_step_variant = lambda **kwargs: model_step_calls.append(
        (int(kwargs["num_tokens"]), int(kwargs["padded_num_reqs"]))
    )
    manager._compile_sampler_variant = lambda **kwargs: sampler_calls.append(int(kwargs["padded_num_reqs"]))
    warm_calls: list[dict] = []
    manager._warm_step_programs = lambda **kwargs: warm_calls.append(kwargs)

    ExecutionManager.compile(
        manager,
        num_tokens_paddings=[4, 8, 16],
        num_reqs_max_model_len=8,
        max_pages_per_req=1,
        max_num_reqs=8,
        metadata=object(),
        num_reqs_paddings=[4, 8],
        prune_infeasible_pairs=True,
    )

    assert model_step_calls == [(4, 4), (8, 8), (16, 8)]
    assert manager._spmd_model_req_bucket_by_tokens == {4: 4, 8: 8, 16: 8}
    assert sampler_calls == [1, 2, 4, 8]
    assert manager._model_num_tokens_paddings == [4, 8, 16]
    # Every (logits bucket, sampler bucket) pair the canonical SPMD grid allows is warmed.
    assert warm_calls == [{"logits_buckets": [4, 8], "sampler_buckets": [1, 2, 4, 8]}]


def test_mpmd_compile_prepares_fused_split_and_sampler_buckets():
    manager = ExecutionManager.__new__(ExecutionManager)
    manager.model = _MpmdModel()
    manager.use_aot_forward = False
    manager.min_input_pad = 4
    manager._sampler_min_input_pad = 1
    manager._model_num_tokens_paddings = []

    fused_calls: list[tuple[int, int]] = []
    backbone_calls: list[tuple[int, bool]] = []
    lm_head_calls: list[int] = []
    sampler_calls: list[int] = []

    class _ModelExecutor:
        supports_pipeline_model_step = True
        pipeline_runtime = object()

    manager._model_executor = _ModelExecutor()
    manager._compile_pipeline_model_step_variant = lambda **kwargs: fused_calls.append(
        (int(kwargs["num_tokens"]), int(kwargs["padded_num_reqs"]))
    )
    manager._compile_backbone_variant = lambda **kwargs: backbone_calls.append(
        (int(kwargs["num_tokens"]), bool(kwargs["use_pipeline_runtime"]))
    )
    manager._compile_lm_head_variant = lambda **kwargs: lm_head_calls.append(int(kwargs["padded_num_reqs"]))
    manager._compile_sampler_variant = lambda **kwargs: sampler_calls.append(int(kwargs["padded_num_reqs"]))
    warm_calls: list[dict] = []
    manager._warm_step_programs = lambda **kwargs: warm_calls.append(kwargs)

    ExecutionManager.compile(
        manager,
        num_tokens_paddings=[4, 8, 16],
        num_reqs_max_model_len=8,
        max_pages_per_req=1,
        max_num_reqs=8,
        metadata=object(),
        num_reqs_paddings=[4, 8],
        prune_infeasible_pairs=True,
    )

    assert fused_calls == [(4, 4), (4, 8), (8, 8)]
    assert backbone_calls == [(4, False), (4, True), (8, False), (8, True), (16, False), (16, True)]
    assert lm_head_calls == [4, 8]
    assert sampler_calls == [1, 2, 4, 8]
    # A fused PP step may size its logits to a sampler bucket, so those are logits buckets too.
    assert warm_calls == [{"logits_buckets": [1, 2, 4, 8], "sampler_buckets": [1, 2, 4, 8]}]


def test_backbone_trace_mode_is_determined_by_the_cache_key():
    """Callers compiling the same backbone bucket must agree on the layout.

    ``_backbone_cache_key`` omits ``padded_num_reqs`` on purpose - that is
    what keeps the compile cache linear in the bucket count - so whatever
    selects the traced decode/prefill layout has to be recoverable from the
    key. ``CompileOrchestrator`` asks with ``padded_num_reqs = num_tokens``
    under the PP runtime and ``max_num_reqs`` otherwise, while ``compile()``
    forwards the live request bucket. Deriving the mode from the caller's
    value instead lets whichever compiles first pin a layout the other
    silently reuses.
    """
    from easydel.inference.esurge.runners.executors.model_executor import ModelStepExecutor

    executor = ModelStepExecutor.__new__(ModelStepExecutor)
    executor.max_num_reqs = 8

    # PP runtime: the request bucket IS the token bucket, so always decode.
    assert executor._backbone_decode_only(4, use_pipeline_runtime=True)
    assert executor._backbone_decode_only(16, use_pipeline_runtime=True)

    # Direct dispatch serves mixed prefill windows at the conservative
    # max_num_reqs bucket, so only the matching token bucket is pure decode.
    assert not executor._backbone_decode_only(4, use_pipeline_runtime=False)
    assert not executor._backbone_decode_only(16, use_pipeline_runtime=False)
    assert executor._backbone_decode_only(8, use_pipeline_runtime=False)


def test_fused_pp_runtime_logits_bucket_respects_model_min_input_pad():
    manager = ExecutionManager.__new__(ExecutionManager)
    manager.min_input_pad = 4

    assert manager._pipeline_model_logits_bucket(padded_num_reqs=4, sampler_padded_num_reqs=1) == 4
    assert manager._pipeline_model_logits_bucket(padded_num_reqs=8, sampler_padded_num_reqs=2) == 4
    assert manager._pipeline_model_logits_bucket(padded_num_reqs=8, sampler_padded_num_reqs=8) == 8


@pytest.mark.parametrize(
    ("scheduled", "active", "expected"),
    [
        pytest.param([1, 1, 1, 1], [True, True, True, True], True, id="every-row-one-token"),
        pytest.param([1, 0, 1, 0], [True, False, True, False], True, id="idle-rows-hold-nothing"),
        pytest.param([1, 1, 0, 5], [True, True, False, False], True, id="rows-past-the-last-live-one-are-zeroed"),
        pytest.param([1, 3, 1, 0], [True, False, True, False], False, id="idle-row-before-a-live-one-holds-three"),
        pytest.param([1, 2, 1, 1], [True, True, True, True], False, id="prompt-chunk"),
        pytest.param([0, 0, 0, 0], [False, False, False, False], False, id="idle-window"),
        pytest.param([1, 1, 1, 1, 1], [True, True, True, True, True], False, id="live-row-past-the-window"),
    ],
)
def test_decode_only_window_covers_every_row_the_builder_packs(scheduled, active, expected):
    """The pure-decode program promises at most one token in every row the batch builder packs: each row up to the last
    live one, live or not (rows after it are zeroed)."""
    assert (
        ExecutionManager._is_decode_only_window(
            scheduled_full_cpu=np.array(scheduled, dtype=np.int32),
            active_mask_full_cpu=np.array(active, dtype=np.bool_),
            padded_num_reqs=4,
        )
        is expected
    )


def test_pure_decode_pairs_follow_the_single_token_queries():
    """A request bucket's decode pair gets a pure-decode program beyond the decode-layout ratio, and within it only
    when its general trace asked for the single-token promise."""
    pairs = [(64, 4), (64, 32), (256, 4), (256, 32)]
    # (64, 4) is beyond DECODE_LAYOUT_MAX_TOKENS_PER_REQ (64 > 4 x 4); (64, 32) is within it.
    assert CompileOrchestrator._decode_layout_pairs(pairs, [4, 32]) == [(64, 4)]
    asked = frozenset({(64, 32), (256, 32)})
    assert CompileOrchestrator._decode_layout_pairs(pairs, [4, 32], asked) == [(64, 4), (64, 32)]


def test_decode_layout_pairs_retains_single_token_twins_when_prune_infeasible_pairs_false():
    """When prune_infeasible_pairs=False maps every token bucket to max_num_reqs, pure-decode twins must still be
    retained for every token bucket < max_num_reqs serving runtime request buckets, deduplicated."""
    model_compile_pairs = [(16, 256), (32, 256), (64, 256), (128, 256), (256, 256), (512, 256)]
    reqs_padds = [4, 8, 16, 32, 64, 128, 256]
    single_token_pairs = frozenset(model_compile_pairs)

    # All runtime request buckets <= 16 deduplicate onto (16, 256); 512 > max_num_reqs is not pure decode.
    assert CompileOrchestrator._decode_layout_pairs(model_compile_pairs, reqs_padds, single_token_pairs) == [
        (16, 256),
        (32, 256),
        (64, 256),
        (128, 256),
        (256, 256),
    ]
    # Standard models that never query single_token_rows need no extra twins within traces_decode_layout.
    assert CompileOrchestrator._decode_layout_pairs(model_compile_pairs, reqs_padds) == []


def test_spmd_compile_without_pruning_compiles_decode_twins_for_small_token_buckets():
    """Default async_scheduling=True (prune_infeasible_pairs=False) must still compile model_step_decode twins for
    token buckets below max_num_reqs when the model records single_token_pairs."""
    manager = ExecutionManager.__new__(ExecutionManager)
    manager.model = _Model()
    manager.use_aot_forward = False
    manager.min_input_pad = 16
    manager._sampler_min_input_pad = 1
    manager._model_num_tokens_paddings = []

    general_calls: list[tuple[int, int]] = []
    decode_calls: list[tuple[int, int]] = []

    class _SingleTokenExecutor:
        def __init__(self):
            self.single_token_pairs: set[tuple[int, int]] = set()

        @staticmethod
        def _prefer_replicated_residual() -> bool:
            return False

    executor = _SingleTokenExecutor()
    manager._model_executor = executor

    def _compile_variant(**kwargs):
        pair = (int(kwargs["num_tokens"]), int(kwargs["padded_num_reqs"]))
        if kwargs.get("decode_layout", False):
            decode_calls.append(pair)
        else:
            general_calls.append(pair)
            executor.single_token_pairs.add(pair)

    manager._compile_model_step_variant = _compile_variant
    manager._compile_sampler_variant = lambda **kwargs: None
    manager._warm_step_programs = lambda **kwargs: None

    ExecutionManager.compile(
        manager,
        num_tokens_paddings=[16, 32, 64, 128, 256],
        num_reqs_max_model_len=128,
        max_pages_per_req=1,
        max_num_reqs=128,
        metadata=object(),
        num_reqs_paddings=[16, 32, 64, 128],
        prune_infeasible_pairs=False,
    )

    assert general_calls == [(16, 128), (32, 128), (64, 128), (128, 128), (256, 128)]
    assert decode_calls == [(16, 128), (32, 128), (64, 128), (128, 128)]


def _bare_executor(*, single_token_pairs=(), compiled=()):
    from easydel.inference.esurge.runners.executors.model_executor import ModelStepExecutor

    executor = ModelStepExecutor.__new__(ModelStepExecutor)
    executor.use_aot_forward = True
    executor._uses_mpmd_mesh = lambda: False
    executor._single_token_pairs = set(single_token_pairs)
    executor._cache = OrderedDict(((*pair, kind, "aot"), object()) for *pair, kind in compiled)
    return executor


def test_pure_decode_windows_run_the_pure_decode_program_when_compiled():
    general, decode = (32, 32, "model_step", "aot"), (32, 32, "model_step_decode", "aot")
    # Never asked: the general program (traced under the decode layout) serves pure-decode windows.
    executor = _bare_executor(compiled=[(32, 32, "model_step")])
    assert executor.has_decode_model_step(32, 32)
    assert executor.model_step_key(32, 32, decode_only=True) == general
    # Asked: pure-decode windows need their own program, and run it once compiled.
    executor = _bare_executor(single_token_pairs=[(32, 32)], compiled=[(32, 32, "model_step")])
    assert not executor.has_decode_model_step(32, 32)
    assert executor.model_step_key(32, 32, decode_only=True) == general
    executor = _bare_executor(
        single_token_pairs=[(32, 32)], compiled=[(32, 32, "model_step"), (32, 32, "model_step_decode")]
    )
    assert executor.has_decode_model_step(32, 32)
    assert executor.model_step_key(32, 32, decode_only=True) == decode
    assert executor.model_step_key(32, 32, decode_only=False) == general
    # Beyond the ratio the general program keeps the general layout: pure-decode windows always need their own.
    executor = _bare_executor(compiled=[(64, 4, "model_step")])
    assert not executor.has_decode_model_step(64, 4)


def test_window_emits_token_accepts_unpadded_request_vectors():
    assert ExecutionManager._window_emits_token(
        scheduled_full_cpu=np.array([1, 1, 1, 1], dtype=np.int32),
        active_mask_full_cpu=np.array([True, True, True, False], dtype=np.bool_),
        req_num_tokens_full_cpu=np.array([2, 2, 2, 2], dtype=np.int32),
        num_computed_tokens_cpu=np.array([1, 1, 1], dtype=np.int32),
        padded_num_reqs=4,
    )


def test_compact_sampler_window_masks_rows_missing_unpadded_cpu_state():
    runtime = SamplerRuntime.__new__(SamplerRuntime)
    runtime._sampler_min_input_pad = 1
    runtime.max_num_reqs = 4
    runtime._sampler_gather_positions_cpu = np.zeros((4,), dtype=np.int32)
    runtime._sampler_sampling_seeds_cpu = np.zeros((4,), dtype=np.int32)
    runtime._sampler_scatter_positions_cpu = np.zeros((4,), dtype=np.int32)
    runtime._sampler_window_row_indices_cpu = np.zeros((4,), dtype=np.int32)
    runtime._sampler_scheduled_cpu = np.zeros((4,), dtype=np.int32)
    runtime._sampler_seq_lens_cpu = np.zeros((4,), dtype=np.int32)
    runtime._sampler_active_mask_cpu = np.zeros((4,), dtype=np.bool_)
    runtime._sampler_temperature_cpu = np.ones((4,), dtype=np.float32)
    runtime._sampler_top_p_cpu = np.ones((4,), dtype=np.float32)
    runtime._sampler_top_k_cpu = np.zeros((4,), dtype=np.int32)
    runtime._sampler_min_p_cpu = np.zeros((4,), dtype=np.float32)
    runtime._sampler_frequency_penalties_cpu = np.zeros((4,), dtype=np.float32)
    runtime._sampler_presence_penalties_cpu = np.zeros((4,), dtype=np.float32)
    runtime._sampler_repetition_penalties_cpu = np.ones((4,), dtype=np.float32)

    sample_count, sampler_padded_num_reqs, total_tokens = runtime._prepare_compact_sampler_window(
        padded_num_reqs=4,
        scheduled_full_cpu=np.array([1, 1, 1, 1], dtype=np.int32),
        active_mask_full_cpu=np.array([True, True, True, True], dtype=np.bool_),
        window_row_indices_cpu=np.array([10, 11, 12], dtype=np.int32),
        num_computed_tokens_cpu=np.array([4, 5, 6], dtype=np.int32),
        temperature_cpu=np.ones((4,), dtype=np.float32),
        top_p_cpu=np.ones((4,), dtype=np.float32),
        top_k_cpu=np.zeros((4,), dtype=np.int32),
        min_p_cpu=np.zeros((4,), dtype=np.float32),
        frequency_penalties_cpu=np.zeros((4,), dtype=np.float32),
        presence_penalties_cpu=np.zeros((4,), dtype=np.float32),
        repetition_penalties_cpu=np.ones((4,), dtype=np.float32),
    )

    assert sample_count == 3
    assert sampler_padded_num_reqs == 4
    assert total_tokens == 3
    np.testing.assert_array_equal(runtime._sampler_gather_positions_cpu, np.array([0, 1, 2, 0], dtype=np.int32))
    np.testing.assert_array_equal(runtime._sampler_active_mask_cpu, np.array([True, True, True, False]))
    np.testing.assert_array_equal(runtime._sampler_seq_lens_cpu, np.array([5, 6, 7, 0], dtype=np.int32))


def test_runtime_bucket_validation_rejects_missing_spmd_bucket():
    manager = ExecutionManager.__new__(ExecutionManager)
    manager.model = _Model()

    class _ModelExecutor:
        @staticmethod
        def has_model_step(num_tokens: int, padded_num_reqs: int) -> bool:
            return False

    class _SamplerExecutor:
        @staticmethod
        def cache_key(*, padded_num_reqs: int, greedy: bool = False) -> tuple[int, int, str, str]:
            variant = "sampler_greedy" if greedy else "sampler"
            return (0, int(padded_num_reqs), variant, "jit")

        @staticmethod
        def has(key: tuple[int, int, str, str]) -> bool:
            return True

    manager._model_executor = _ModelExecutor()
    manager._sampler_executor = _SamplerExecutor()

    with pytest.raises(RuntimeError, match="Missing precompiled eSurge bucket"):
        manager._require_precompiled_variants(
            num_tokens=16,
            padded_num_reqs=8,
            sampler_padded_num_reqs=4,
        )


def test_runtime_bucket_validation_accepts_precompiled_mpmd_split_bucket():
    manager = ExecutionManager.__new__(ExecutionManager)
    manager.model = _MpmdModel()

    class _ModelExecutor:
        supports_pipeline_model_step = False

        @staticmethod
        def has_model_step(num_tokens: int, padded_num_reqs: int) -> bool:
            return False

        @staticmethod
        def has_backbone(num_tokens: int, *, use_pipeline_runtime: bool = True) -> bool:
            return int(num_tokens) == 16 and bool(use_pipeline_runtime)

        @staticmethod
        def has_lm_head(padded_num_reqs: int) -> bool:
            return int(padded_num_reqs) == 8

    class _SamplerExecutor:
        @staticmethod
        def cache_key(*, padded_num_reqs: int, greedy: bool = False) -> tuple[int, int, str, str]:
            variant = "sampler_greedy" if greedy else "sampler"
            return (0, int(padded_num_reqs), variant, "jit")

        @staticmethod
        def has(key: tuple[int, int, str, str]) -> bool:
            return key in {
                (0, 4, "sampler", "jit"),
                (0, 4, "sampler_greedy", "jit"),
            }

    manager._model_executor = _ModelExecutor()
    manager._sampler_executor = _SamplerExecutor()

    manager._require_precompiled_variants(
        num_tokens=16,
        padded_num_reqs=8,
        sampler_padded_num_reqs=4,
        use_pipeline_runtime=True,
    )


_LADDER = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]


def _bare_runner(*, data_parallel_size, compiled):
    """An eSurgeRunner shell whose ``compile`` records the token buckets it hands to the execution manager."""

    class _ExecutionManager:
        @staticmethod
        def compile(**kwargs):
            compiled.append(list(kwargs["num_tokens_paddings"]))

    class _Metadata:
        pass

    metadata = _Metadata()
    if data_parallel_size is not None:
        metadata.data_parallel_size = data_parallel_size
    runner = eSurgeRunner.__new__(eSurgeRunner)
    runner.num_tokens_paddings = list(_LADDER)
    runner.metadata = metadata
    runner.executor_manager = _ExecutionManager()
    runner.num_reqs_max_model_len = 32
    runner.max_pages_per_req = 1
    runner.max_num_reqs = 32
    runner.active_num_seq_buckets = [32]
    runner._allow_sparse_window_packing = False
    runner.drafter = None
    runner.num_draft_tokens = 0
    runner._precompile_vlm_vision_helpers = lambda **kwargs: None
    runner._precompile_draft_schedule_variants = lambda: None
    runner._precompile_draft_in_verify_variants = lambda: None
    runner._precompile_whole_block_drafter = lambda: None
    runner._measure_step_times = lambda num_tokens_paddings: None
    return runner


@pytest.mark.parametrize(
    ("data_parallel_size", "budget", "largest"),
    [
        pytest.param(None, 2048, 2048, id="no-dp-size"),
        pytest.param(1, 2048, 2048, id="dp1"),
        pytest.param(4, 2048, 8192, id="dp4"),
        pytest.param(4, 1500, 8192, id="dp4-budget-between-buckets"),
        pytest.param(16, 2048, 16384, id="dp16-past-the-ladder"),
    ],
)
def test_compile_reaches_the_token_budget_times_the_dp_size(data_parallel_size, budget, largest):
    """Rank-major SPMD DP: every rank scheduler gets the whole budget and a step runs its busiest rank's tokens times
    the DP size, so the compiled buckets must reach the smallest bucket >= budget x DP size (or the ladder's end)."""
    compiled: list[list[int]] = []
    _bare_runner(data_parallel_size=data_parallel_size, compiled=compiled).compile(max_num_batched_tokens=budget)
    assert compiled == [[bucket for bucket in _LADDER if bucket <= largest]]


def test_gpu_sub16_token_bucket_ladder_and_tpu_cpu_preservation():
    """GPU defaults to the compact sub-16 ladder [1, 4, 8, 16, ...], while TPU/CPU stay floored at 16."""
    gpu_auto = eSurgeRunner._build_token_paddings(
        backend="gpu",
        max_num_seqs=64,
        max_model_len=128,
        max_token_size=128,
        min_token_pad=None,
        seq_buckets=[16, 32, 64],
    )
    assert gpu_auto == [1, 4, 8, 16, 32, 64, 128]

    # Explicit min_token_pad=1 keeps full power-of-two [1, 2, 4, 8, ...]; explicit 16 disables sub-16.
    assert eSurgeRunner._build_token_paddings(
        backend="gpu",
        max_num_seqs=64,
        max_model_len=64,
        max_token_size=64,
        min_token_pad=1,
        seq_buckets=[16, 32, 64],
    ) == [1, 2, 4, 8, 16, 32, 64]
    assert eSurgeRunner._build_token_paddings(
        backend="gpu",
        max_num_seqs=64,
        max_model_len=64,
        max_token_size=64,
        min_token_pad=16,
        seq_buckets=[16, 32, 64],
    ) == [16, 32, 64]

    # Explicit sequence bucket 2 or DP=2 retains bucket 2 cleanly.
    assert eSurgeRunner._build_token_paddings(
        backend="gpu",
        max_num_seqs=2,
        max_model_len=32,
        max_token_size=32,
        min_token_pad=None,
        seq_buckets=[2],
    ) == [1, 2, 4, 8, 16, 32]
    assert eSurgeRunner._build_token_paddings(
        backend="gpu",
        max_num_seqs=64,
        max_model_len=64,
        max_token_size=64,
        min_token_pad=None,
        seq_buckets=[16, 32, 64],
        uses_spmd_dp=True,
        dp_size=2,
    ) == [2, 4, 8, 16, 32, 64]

    # TPU and CPU preserve the 16-token floor even when min_token_pad < 16 is requested.
    for non_gpu in ("tpu", "cpu"):
        assert eSurgeRunner._build_token_paddings(
            backend=non_gpu,
            max_num_seqs=64,
            max_model_len=128,
            max_token_size=128,
            min_token_pad=None,
            seq_buckets=[16, 32, 64],
        ) == [16, 32, 64, 128]
        assert eSurgeRunner._build_token_paddings(
            backend=non_gpu,
            max_num_seqs=64,
            max_model_len=128,
            max_token_size=128,
            min_token_pad=1,
            seq_buckets=[16, 32, 64],
        ) == [16, 32, 64, 128]


def test_gpu_sub16_runtime_token_selection_and_spec_bucket_safety():
    """SPMD GPU selects 1/4/8 below min_input_pad=16 while protecting higher req buckets and TPU/MPMD."""
    ladder = [1, 4, 8, 16, 20, 32, 64]
    seq_buckets = [16, 32, 64]

    gpu_runner = eSurgeRunner.__new__(eSurgeRunner)
    gpu_runner.num_tokens_paddings = ladder
    gpu_runner.max_num_seq_buckets = seq_buckets
    gpu_runner.active_num_seq_buckets = seq_buckets
    gpu_runner._allow_sub_request_token_buckets = True
    gpu_runner.window_planner = WindowPlanner(num_tokens_paddings=ladder, max_num_seq_buckets=seq_buckets)

    # Lowest request bucket (16): B=1->1, B=2..4->4, B=5..8->8, B=9..16->16.
    assert gpu_runner._select_token_bucket(1, 16) == 1
    assert gpu_runner._select_token_bucket(2, 16) == 4
    assert gpu_runner._select_token_bucket(4, 16) == 4
    assert gpu_runner._select_token_bucket(5, 16) == 8
    assert gpu_runner._select_token_bucket(8, 16) == 8
    assert gpu_runner._select_token_bucket(9, 16) == 16
    assert gpu_runner._select_token_bucket(16, 16) == 16

    # Higher request bucket (32): keeps request-bucket floor so B=17..20 does NOT pick spec bucket 20.
    assert gpu_runner._select_token_bucket(17, 32) == 32
    assert gpu_runner._select_token_bucket(20, 32) == 32
    assert gpu_runner._select_token_bucket(32, 32) == 32

    # TPU / CPU / MPMD (_allow_sub_request_token_buckets=False): stays floored at padded_num_reqs.
    gpu_runner._allow_sub_request_token_buckets = False
    for tokens in (1, 4, 8, 16):
        assert gpu_runner._select_token_bucket(tokens, 16) == 16


def test_decode_layout_pairs_includes_sub_request_gpu_buckets_when_single_token_queried():
    """Sub-16 GPU token buckets get model_step_decode twins for recurrent/Mamba/GDN/KDA models, not pure attention."""
    model_compile_pairs = [(1, 64), (4, 64), (8, 64), (16, 64), (32, 64), (64, 64), (128, 64)]
    reqs_padds = [16, 32, 64]

    # Pure attention/MoE models (empty single_token_pairs): 0 extra decode twins.
    assert CompileOrchestrator._decode_layout_pairs(model_compile_pairs, reqs_padds) == []

    # Recurrent/Mamba/GDN/KDA models querying single_token_rows: decode twins include (1, 64), (4, 64), (8, 64).
    asked = frozenset(model_compile_pairs)
    assert CompileOrchestrator._decode_layout_pairs(model_compile_pairs, reqs_padds, asked) == [
        (1, 64),
        (4, 64),
        (8, 64),
        (16, 64),
        (32, 64),
        (64, 64),
    ]

    # Also verify pruned SPMD grid (prune_infeasible_pairs=True -> sub-16 pairs use min_reqs_padd=16).
    pruned_pairs = [(1, 16), (4, 16), (8, 16), (16, 16), (32, 32), (64, 64), (128, 64)]
    assert CompileOrchestrator._decode_layout_pairs(pruned_pairs, reqs_padds, frozenset(pruned_pairs)) == [
        (1, 16),
        (4, 16),
        (8, 16),
        (16, 16),
        (32, 32),
        (64, 64),
    ]


def test_decode_layout_pairs_includes_intermediate_token_buckets_with_sparse_seq_buckets():
    """Intermediate token buckets <= max(reqs_padds) (e.g. T=2, T=16) must get decode twins when reqs_padds is sparse."""
    model_compile_pairs = [(1, 64), (2, 64), (4, 64), (8, 64), (16, 64), (32, 64), (64, 64), (128, 64)]
    sparse_reqs = [1, 4, 8, 32, 64]

    # Pure attention/MoE models never query single_token_rows -> 0 extra decode twins.
    assert CompileOrchestrator._decode_layout_pairs(model_compile_pairs, sparse_reqs) == []

    # Hybrid/recurrent models querying single_token_rows -> (2, 64) and (16, 64) MUST be included!
    asked = frozenset(model_compile_pairs)
    assert CompileOrchestrator._decode_layout_pairs(model_compile_pairs, sparse_reqs, asked) == [
        (1, 64),
        (2, 64),
        (4, 64),
        (8, 64),
        (16, 64),
        (32, 64),
        (64, 64),
    ]

    # Pruned sparse grid also retains intermediate decode twins without dropping T=2 or T=16.
    pruned_sparse = [(1, 1), (2, 1), (4, 4), (8, 8), (16, 8), (32, 32), (64, 64), (128, 64)]
    assert CompileOrchestrator._decode_layout_pairs(pruned_sparse, sparse_reqs, frozenset(pruned_sparse)) == [
        (1, 1),
        (2, 1),
        (4, 4),
        (8, 8),
        (16, 8),
        (32, 32),
        (64, 64),
    ]
