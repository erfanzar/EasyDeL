# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Regression tests for tqdm/CR log folding and Spot capacity-loss lifecycle transitions."""

from __future__ import annotations

import io
import typing as tp
from dataclasses import dataclass, field

from eyvan.records import (
    CallableExecution,
    CapacityClass,
    ResourceGang,
    ResourceVector,
    WorkloadCapacityRequest,
    WorkloadCapacitySummary,
    WorkloadDefinition,
    WorkloadPoolProgress,
    WorkloadProgress,
    WorkloadProgressPhase,
    WorkloadRecord,
    WorkloadSetup,
    WorkloadState,
)
from eyvan.sdk.client.callables import _CallableProgressRenderer
from eyvan.sdk.follow import WorkloadFollower
from eyvan.sdk.job_receipt import JobTerminalOutput
from eyvan.sdk.log_format import fold_log_line, parse_tqdm_progress


def test_fold_log_line_collapses_carriage_return_tqdm_blob() -> None:
    raw = (
        "Fetching 33 files:   0%|          | 0/33 [00:00<?, ?it/s]\r"
        "Fetching 33 files:   3%|▎         | 1/33 [00:08<04:46,  8.97s/it]\r"
        "Fetching 33 files: 100%|██████████| 33/33 [00:30<00:00,  1.09it/s]\n"
    )
    folded = fold_log_line(raw)
    assert folded == "Fetching 33 files: 100%|██████████| 33/33 [00:30<00:00,  1.09it/s]"
    parsed = parse_tqdm_progress(folded)
    assert parsed is not None
    assert parsed.label == "Fetching 33 files"
    assert parsed.percent == 100


def test_fold_log_line_collapses_pre_stripped_concatenated_tqdm_frames() -> None:
    raw = (
        "Applying MoE Transformations:   0%|          | 0/1336 [00:00<?, ?it/s]"
        "Applying MoE Transformations: 100%|██████████| 1336/1336 [00:00<00:00, 190467.34it/s]"
    )
    folded = fold_log_line(raw)
    assert folded == "Applying MoE Transformations: 100%|██████████| 1336/1336 [00:00<00:00, 190467.34it/s]"


def test_fold_log_line_preserves_ansi_colors_indentation_and_non_tqdm_percentages() -> None:
    colored = "\x1b[33m(15:41:19 spectrax-sharding)\x1b[0m sharding changed"
    assert fold_log_line(colored) == colored
    assert fold_log_line("\x1b[2K\x1b[1A  indented line\r\n") == "  indented line"
    metrics = "step 10 | train_acc: 50% | val_acc: 60%"
    assert fold_log_line(metrics) == metrics
    assert parse_tqdm_progress(metrics) is None


def test_tty_output_line_redraws_sequential_tqdm_ticks_and_settles_cleanly() -> None:
    stream = io.StringIO()
    output = JobTerminalOutput(stream=stream, force_terminal=True, environment={"TERM": "xterm-256color"})

    output.output_line(
        "(Worker pid=8772, 10.130.0.76) Fetching 33 files:   3%|▎         | 1/33",
        progress_key="(Worker pid=8772, 10.130.0.76) Fetching 33 files",
        progress_complete=False,
    )
    assert output._live is not None
    assert output._live_progress_key == "(Worker pid=8772, 10.130.0.76) Fetching 33 files"

    output.output_line(
        "(Worker pid=8772, 10.130.0.76) Fetching 33 files: 100%|██████████| 33/33",
        progress_key="(Worker pid=8772, 10.130.0.76) Fetching 33 files",
        progress_complete=True,
    )
    assert output._live is None
    assert output._live_progress_key is None

    output.output_line("(Worker pid=8772, 10.130.0.76) Model ready")
    rendered = stream.getvalue()
    assert "Fetching 33 files: 100%|" in rendered
    assert "Model ready" in rendered
    # Progress bar settlement must never prepend waiting-spinner markers onto job output.
    assert "• (Worker" not in rendered
    assert "✓ (Worker" not in rendered


@dataclass
class _ScriptedClient:
    progress_by_call: list[WorkloadProgress]
    pages: dict[str, dict[str, tp.Any]]
    _progress_idx: int = field(default=0, init=False)

    def get_workload_progress(self, _workload_id: str) -> WorkloadProgress:
        index = min(self._progress_idx, len(self.progress_by_call) - 1)
        self._progress_idx += 1
        return self.progress_by_call[index]

    def workload_log_page(self, _workload_id: str, *, after: str = "", limit: int = 200) -> dict[str, tp.Any]:
        del limit
        return self.pages.get(after, {"records": [], "next_cursor": after})


def _workload(
    state: WorkloadState,
    *,
    attempt: int = 1,
    capacity_class: CapacityClass = CapacityClass.SPOT,
    setup: WorkloadSetup | None = None,
) -> WorkloadRecord:
    return WorkloadRecord(
        id="wl-spot-test",
        org_id="acme",
        project_id="research",
        spec=WorkloadDefinition(
            name="env.launch",
            execution=CallableExecution(
                artifact_uri="file:///tmp/a",
                sha256="a" * 64,
                python="3.13",
            ),
            gang=ResourceGang(per_replica=ResourceVector(tpu=8)),
            provider="gcp",
            accelerator_type="v6e-8",
            capacity_class=capacity_class,
            required_executor="eyvan-native",
            worker_count=1,
            setup=setup,
        ),
        state=state,
        attempt=attempt,
        created_by="erfan",
    )


def _progress(
    phase: WorkloadProgressPhase,
    workload_state: WorkloadState,
    *,
    ready_workers: int = 1,
    lost_workers: int = 0,
    waiting_workers: int = 0,
) -> WorkloadProgress:
    return WorkloadProgress(
        workload_id="wl-spot-test",
        workload_state=workload_state,
        phase=phase,
        scheduling_reason=None,
        failure_reason=None,
        request=WorkloadCapacityRequest(
            cells=1,
            workers_per_cell=1,
            resources_per_cell=ResourceVector(tpu=8),
            total_resources=ResourceVector(tpu=8),
        ),
        pool=WorkloadPoolProgress(
            id="research-us-central2-b-v6e-8",
            fleet_name="research-us-central2-b",
            node_type="v6e-8",
            provider="gcp",
            provider_project="project-a",
            region="us-central2",
            zone="us-central2-b",
            accelerator_type="v6e-8",
            capacity_class=CapacityClass.SPOT,
        ),
        capacity=WorkloadCapacitySummary(
            active_cells=ready_workers,
            active_workers=ready_workers,
            ready_cells=ready_workers,
            ready_workers=ready_workers,
            requesting_cells=0,
            requesting_workers=0,
            waiting_cells=waiting_workers,
            waiting_workers=waiting_workers,
            provisioning_cells=0,
            provisioning_workers=0,
            lost_cells=lost_workers,
            lost_workers=lost_workers,
            observed_tpu_vms=None,
        ),
        retry=None,
    )


def test_callable_renderer_folds_tqdm_and_explains_spot_loss_and_requeue() -> None:
    """Reproduces the live Spot-preemption transcript: clean tqdm, no orphaned 0/1, clear requeue note."""

    tqdm_blob = (
        "Fetching 33 files:   0%|          | 0/33 [00:00<?, ?it/s]\r"
        "Fetching 33 files:   3%|▎         | 1/33 [00:08<04:46,  8.97s/it]\r"
        "Fetching 33 files: 100%|██████████| 33/33 [00:30<00:00,  1.09it/s]"
    )
    client = _ScriptedClient(
        progress_by_call=[
            _progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING, ready_workers=1),
            _progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING, ready_workers=0, lost_workers=1),
            _progress(
                WorkloadProgressPhase.WAITING_FOR_CAPACITY, WorkloadState.PENDING, ready_workers=0, waiting_workers=1
            ),
        ],
        pages={
            "": {
                "records": [
                    {"message": tqdm_blob, "rank": 0, "pid": 8772, "host": "10.130.0.76"},
                ],
                "next_cursor": "c1",
            },
            "c1": {"records": [], "next_cursor": "c1"},
        },
    )
    emitted: list[str] = []
    renderer = _CallableProgressRenderer(
        client=client,  # type: ignore[arg-type]
        output=JobTerminalOutput(writer=emitted.append),
        queue_admission_recorder=None,
    )

    renderer(_workload(WorkloadState.RUNNING, attempt=1))
    renderer(_workload(WorkloadState.RUNNING, attempt=1))
    renderer(_workload(WorkloadState.PENDING, attempt=2))

    assert emitted == [
        "Eyvan: running | v6e-8 x 1 worker | us-central2-b",
        "(Worker pid=8772, 10.130.0.76) Fetching 33 files: 100%|██████████| 33/33 [00:30<00:00,  1.09it/s]",
        "Eyvan: running | v6e-8 x 1 worker | us-central2-b",
        "  0/1 workers ready | 1 worker unreachable (checking health)",
        "Eyvan: Spot capacity lost on attempt 1; re-queuing as attempt 2",
        "Eyvan: queued | v6e-8 x 1 worker | us-central2-b",
        "  0/1 workers ready | queued in GCP's capacity queue",
    ]


def test_callable_renderer_re_enables_setup_folding_on_attempt_2() -> None:
    """After Spot capacity loss restarts attempt 2, its setup chatter must fold behind SETTING UP again."""

    easydel_setup = WorkloadSetup(script="echo 'easydel setup: start'\necho 'easydel setup: done'\n")
    client = _ScriptedClient(
        progress_by_call=[
            _progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING, ready_workers=1),
            _progress(
                WorkloadProgressPhase.WAITING_FOR_CAPACITY, WorkloadState.PENDING, ready_workers=0, waiting_workers=1
            ),
            _progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING, ready_workers=1),
        ],
        pages={
            "": {
                "records": [
                    {"message": "eyvan: setup step started (a1)", "rank": 0, "pid": 100, "host": "10.0.0.1"},
                    {"message": "easydel setup: done", "rank": 0, "pid": 100, "host": "10.0.0.1"},
                    {"message": "eyvan: setup step complete (a1)", "rank": 0, "pid": 100, "host": "10.0.0.1"},
                    {"message": "attempt-1 output", "rank": 0, "pid": 101, "host": "10.0.0.1"},
                ],
                "next_cursor": "c1",
            },
            "c1": {
                "records": [],
                "next_cursor": "c1",
            },
            "c2": {
                "records": [
                    {"message": "eyvan: setup step started (a2)", "rank": 0, "pid": 200, "host": "10.0.0.2"},
                    {"message": "Downloading torch wheel...", "rank": 0, "pid": 200, "host": "10.0.0.2"},
                ],
                "next_cursor": "c3",
            },
        },
    )
    emitted: list[str] = []
    renderer = _CallableProgressRenderer(
        client=client,  # type: ignore[arg-type]
        output=JobTerminalOutput(writer=emitted.append),
        queue_admission_recorder=None,
    )

    renderer(_workload(WorkloadState.RUNNING, attempt=1, setup=easydel_setup))
    renderer(_workload(WorkloadState.PENDING, attempt=2, setup=easydel_setup))
    # Simulate fresh attempt cursor reset when attempt 2 starts logging.
    client.pages["c1"] = {"records": [], "next_cursor": "", "attempt_changed": True}
    client.pages[""] = client.pages["c2"]
    renderer(_workload(WorkloadState.RUNNING, attempt=2, setup=easydel_setup))

    assert "(Worker pid=101, 10.0.0.1) attempt-1 output" in emitted
    assert "Eyvan: Spot capacity lost on attempt 1; re-queuing as attempt 2" in emitted
    assert "Downloading torch wheel..." not in "\n".join(emitted)
    assert any("Eyvan: setting up" in line for line in emitted)


def test_callable_renderer_preserves_attempt_2_running_banner_on_delayed_attempt_changed() -> None:
    """When attempt_changed arrives during attempt 2's first RUNNING poll, RUNNING precedes attempt-2 output."""

    easydel_setup = WorkloadSetup(script="echo 'easydel setup: start'\necho 'easydel setup: done'\n")
    client = _ScriptedClient(
        progress_by_call=[
            _progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING, ready_workers=1),
            _progress(
                WorkloadProgressPhase.WAITING_FOR_CAPACITY, WorkloadState.PENDING, ready_workers=0, waiting_workers=1
            ),
            _progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING, ready_workers=1),
        ],
        pages={
            "": {
                "records": [
                    {"message": "eyvan: setup step started (a1)", "rank": 0, "pid": 100, "host": "10.0.0.1"},
                    {"message": "eyvan: setup step complete (a1)", "rank": 0, "pid": 100, "host": "10.0.0.1"},
                    {"message": "attempt-1 output", "rank": 0, "pid": 101, "host": "10.0.0.1"},
                ],
                "next_cursor": "c1",
            },
            "c1": {
                "records": [],
                "next_cursor": "c1",
            },
            "c2": {
                "records": [
                    {"message": "eyvan: setup step started (a2)", "rank": 0, "pid": 200, "host": "10.0.0.2"},
                    {"message": "eyvan: setup step complete (a2)", "rank": 0, "pid": 200, "host": "10.0.0.2"},
                    {"message": "attempt-2 output", "rank": 0, "pid": 201, "host": "10.0.0.2"},
                ],
                "next_cursor": "c3",
            },
            "c3": {
                "records": [],
                "next_cursor": "c3",
            },
        },
    )
    emitted: list[str] = []
    renderer = _CallableProgressRenderer(
        client=client,  # type: ignore[arg-type]
        output=JobTerminalOutput(writer=emitted.append),
        queue_admission_recorder=None,
    )

    renderer(_workload(WorkloadState.RUNNING, attempt=1, setup=easydel_setup))
    renderer(_workload(WorkloadState.PENDING, attempt=2, setup=easydel_setup))
    # Simulate delayed attempt_changed arriving on the first RUNNING poll for attempt 2.
    client.pages["c1"] = {"records": [], "next_cursor": "", "attempt_changed": True}
    client.pages[""] = client.pages["c2"]
    renderer(_workload(WorkloadState.RUNNING, attempt=2, setup=easydel_setup))

    requeue_idx = emitted.index("Eyvan: Spot capacity lost on attempt 1; re-queuing as attempt 2")
    after_requeue = emitted[requeue_idx + 1 :]
    running_idx = after_requeue.index("Eyvan: running | v6e-8 x 1 worker | us-central2-b")
    output_idx = after_requeue.index("(Worker pid=201, 10.0.0.2) attempt-2 output")
    assert running_idx < output_idx


def test_workload_follower_folds_tqdm_on_both_structured_and_plain_logs() -> None:
    tqdm_blob = (
        "Loading weights:   0%|          | 0/10\r"
        "Loading weights:  50%|█████     | 5/10\r"
        "Loading weights: 100%|██████████| 10/10"
    )

    class _StructuredTransport:
        def request(self, method: str, path: str, *, params=None, json=None, headers=None):
            del method, json, headers
            if path.endswith("/log-page"):
                if params and params.get("after") == "c1":
                    return {"records": [], "next_cursor": "c1"}
                return {
                    "records": [{"message": tqdm_blob, "rank": 0, "pid": 42, "host": "10.0.0.1"}],
                    "next_cursor": "c1",
                }
            raise AssertionError(path)

    structured_out: list[str] = []
    follower = WorkloadFollower(client=_StructuredTransport(), write=structured_out.append)  # type: ignore[arg-type]
    follower._drain("wl-1", bounded=True, terminal=False)
    assert structured_out == ["Loading weights: 100%|██████████| 10/10"]

    class _PlainTransport:
        def request(self, method: str, path: str, *, params=None, json=None, headers=None):
            del method, path, params, json, headers
            return f"{tqdm_blob}\ndone\n"

    plain_out: list[str] = []
    plain_follower = WorkloadFollower(client=_PlainTransport(), write=plain_out.append)  # type: ignore[arg-type]
    plain_follower._drain_plain_logs("wl-1", terminal=True)
    assert plain_out == ["Loading weights: 100%|██████████| 10/10", "done"]
