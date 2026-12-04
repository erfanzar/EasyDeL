# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Per-job setup output folds behind a live SETTING UP spinner while preserving failure logs."""

from __future__ import annotations

import io
import typing as tp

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
from eyvan.worker.runtime import dependency_entry

_BRAILLE_SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

_EASYDEL_SETUP = WorkloadSetup(
    script="#!/usr/bin/env bash\necho 'easydel setup: starting'\necho 'easydel setup: done'\n",
    args=("--accelerator", "tpu"),
)


def _workload(
    state: WorkloadState,
    *,
    setup: WorkloadSetup | None = _EASYDEL_SETUP,
    failure_reason: str | None = None,
) -> WorkloadRecord:
    return WorkloadRecord(
        id="wl-setup-1",
        org_id="acme",
        project_id="research",
        spec=WorkloadDefinition(
            name="__main__.launch",
            execution=CallableExecution(
                artifact_uri="file:///callable.pkl",
                sha256="0" * 64,
                result_uri="file:///result.pkl",
                python="3.13",
            ),
            gang=ResourceGang(per_replica=ResourceVector(tpu=8)),
            provider="gcp",
            accelerator_type="v6e-8",
            capacity_class=CapacityClass.SPOT,
            required_executor="eyvan-native",
            worker_count=1,
            setup=setup,
        ),
        state=state,
        failure_reason=failure_reason,
        created_by="alice",
    )


def _progress(
    phase: WorkloadProgressPhase,
    state: WorkloadState,
    *,
    workers_per_cell: int = 1,
    ready_workers: int = 1,
) -> WorkloadProgress:
    return WorkloadProgress(
        workload_id="wl-setup-1",
        workload_state=state,
        phase=phase,
        scheduling_reason=None,
        failure_reason=None,
        request=WorkloadCapacityRequest(
            cells=1,
            workers_per_cell=workers_per_cell,
            resources_per_cell=ResourceVector(tpu=8),
            total_resources=ResourceVector(tpu=8),
        ),
        pool=WorkloadPoolProgress(
            id="research-us-central1-c-v6e-8",
            fleet_name="research-us-central1-c",
            node_type="v6e-8",
            provider="gcp",
            provider_project="project-a",
            region="us-central1",
            zone="us-central1-c",
            accelerator_type="v6e-8",
            capacity_class=CapacityClass.SPOT,
        ),
        capacity=WorkloadCapacitySummary(
            active_cells=1,
            active_workers=workers_per_cell,
            ready_cells=1,
            ready_workers=ready_workers,
            requesting_cells=0,
            requesting_workers=0,
            waiting_cells=0,
            waiting_workers=0,
            provisioning_cells=0,
            provisioning_workers=0,
            lost_cells=0,
            lost_workers=0,
        ),
        retry=None,
    )


class _ScriptedClient:
    """Serve scripted progress observations and log pages to _CallableProgressRenderer."""

    def __init__(
        self,
        progress_by_call: tp.Sequence[WorkloadProgress],
        pages: tp.Mapping[str, dict[str, tp.Any]],
    ) -> None:
        self._progress = list(progress_by_call)
        self._pages = dict(pages)

    def get_workload_progress(self, workload_id: str) -> WorkloadProgress:
        assert workload_id == "wl-setup-1"
        return self._progress.pop(0) if len(self._progress) > 1 else self._progress[0]

    def workload_log_page(self, workload_id: str, *, after: str = "", limit: int = 200) -> dict[str, tp.Any]:
        assert workload_id == "wl-setup-1"
        return self._pages.get(after, {"records": [], "next_cursor": after})


def _rec(message: str, *, rank: int = 0, pid: int = 8850, host: str = "10.0.0.1") -> dict[str, tp.Any]:
    return {"rank": rank, "pid": pid, "host": host, "message": message}


def test_legacy_worker_easydel_setup_folds_behind_spinner_and_keeps_user_output() -> None:
    """Existing TPU workers emit 'eyvan: running setup step' + 'easydel setup: done'; fold cleanly."""

    available_pages: dict[str, dict[str, tp.Any]] = {
        "": {
            "records": [
                _rec("eyvan: running setup step (eee2d4afd43f)", pid=8844),
                _rec("easydel setup: host installing EasyDeL at abc for tpu"),
                _rec("Downloading libtpu (211.1MiB)", pid=8936),
                _rec(" + jax==0.11.2", pid=8936),
            ],
            "next_cursor": "c1",
        },
    }
    client = _ScriptedClient(
        progress_by_call=[
            _progress(WorkloadProgressPhase.DISPATCHING, WorkloadState.DISPATCHING),
            _progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING),
            _progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING),
        ],
        pages=available_pages,
    )
    emitted: list[str] = []
    renderer = _CallableProgressRenderer(
        client=client,  # type: ignore[arg-type]
        output=JobTerminalOutput(writer=emitted.append),
        queue_admission_recorder=None,
    )

    renderer(_workload(WorkloadState.DISPATCHING))
    assert emitted == [
        "Eyvan: dispatching | v6e-8 x 1 worker | us-central1-c",
        "  starting native workers",
        "Eyvan: setting up | v6e-8 x 1 worker | us-central1-c",
        "  setting up EasyDeL",
    ]

    # Setup is still running when the control plane flips to RUNNING: hold RUNNING until setup finishes.
    client._pages["c1"] = {
        "records": [_rec("   Compiling surgecore v0.0.1", pid=9509)],
        "next_cursor": "c2",
    }
    renderer(_workload(WorkloadState.RUNNING))
    assert not any("Eyvan: running" in line for line in emitted)
    assert not any("Compiling surgecore" in line for line in emitted)

    # Setup completes and user output arrives: RUNNING lands right before user stdout without redundant summary.
    client._pages["c2"] = {
        "records": [
            _rec("easydel setup: easydel 0.4.0", pid=10873),
            _rec("easydel setup: done"),
            _rec("[TpuDevice(id=0)]", pid=11000),
        ],
        "next_cursor": "c3",
    }
    renderer(_workload(WorkloadState.RUNNING))
    renderer(_workload(WorkloadState.SUCCEEDED))

    assert emitted == [
        "Eyvan: dispatching | v6e-8 x 1 worker | us-central1-c",
        "  starting native workers",
        "Eyvan: setting up | v6e-8 x 1 worker | us-central1-c",
        "  setting up EasyDeL",
        "Eyvan: running | v6e-8 x 1 worker | us-central1-c",
        "(Worker pid=11000, 10.0.0.1) [TpuDevice(id=0)]",
        "Eyvan: succeeded",
    ]


def test_partial_worker_running_state_still_reports_ready_fraction() -> None:
    """When fewer than all requested workers are ready during RUNNING, surface the count."""

    client = _ScriptedClient(
        progress_by_call=[
            _progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING, workers_per_cell=2, ready_workers=1)
        ],
        pages={"": {"records": [], "next_cursor": ""}},
    )
    emitted: list[str] = []
    renderer = _CallableProgressRenderer(
        client=client,  # type: ignore[arg-type]
        output=JobTerminalOutput(writer=emitted.append),
        queue_admission_recorder=None,
    )

    renderer(_workload(WorkloadState.RUNNING, setup=None))
    assert emitted == [
        "Eyvan: running | v6e-8 x 2 workers | us-central1-c",
        "  1/2 workers ready",
    ]


def test_tty_spinner_renders_setting_up_in_place_and_settles_with_checkmark() -> None:
    """On a TTY, SETTING UP updates in place and replaces the spinner glyph with ✓ before RUNNING."""

    client = _ScriptedClient(
        progress_by_call=[
            _progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING),
            _progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING),
        ],
        pages={
            "": {
                "records": [
                    _rec("eyvan: setup step started (eee2d4afd43f)", pid=8844),
                    _rec("easydel setup: building shared base environment"),
                    _rec("Downloading pyarrow (52.5MiB)", pid=8936),
                ],
                "next_cursor": "c1",
            },
            "c1": {
                "records": [
                    _rec("easydel setup: done"),
                    _rec("eyvan: setup step complete (eee2d4afd43f)", pid=8844),
                    _rec("[TpuDevice(id=0)]", pid=11000),
                ],
                "next_cursor": "c2",
            },
        },
    )
    stream = io.StringIO()
    output = JobTerminalOutput(stream=stream, force_terminal=True, environment={"TERM": "xterm-256color"})
    renderer = _CallableProgressRenderer(
        client=client,  # type: ignore[arg-type]
        output=output,
        queue_admission_recorder=None,
    )

    renderer(_workload(WorkloadState.RUNNING))
    renderer(_workload(WorkloadState.RUNNING))
    renderer(_workload(WorkloadState.SUCCEEDED))
    output.settle()

    rendered = stream.getvalue()
    assert "SETTING UP" in rendered
    assert "setting up EasyDeL" in rendered
    assert "✓" in rendered
    assert "Downloading pyarrow" not in rendered
    assert "easydel setup:" not in rendered
    assert "setup step started" not in rendered
    assert "setup step complete" not in rendered
    assert "workload is running" not in rendered
    assert "[TpuDevice(id=0)]" in rendered
    # The final settled SETTING UP frame before RUNNING carries ✓ rather than a frozen spinner glyph.
    running_index = rendered.index("RUNNING")
    settled_setting_up = rendered[rendered.rindex("SETTING UP", 0, running_index) - 20 : running_index]
    assert "✓" in settled_setting_up
    assert not any(glyph in settled_setting_up for glyph in _BRAILLE_SPINNER_FRAMES)
    assert rendered.index("setting up EasyDeL") < running_index < rendered.index("[TpuDevice(id=0)]")


def test_framed_custom_setup_uses_generic_spinner_label() -> None:
    """New workers frame any custom SetupScript with started/complete markers."""

    custom_setup = WorkloadSetup(script="#!/usr/bin/env bash\npip install foo\n")
    client = _ScriptedClient(
        progress_by_call=[
            _progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING),
            _progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING),
        ],
        pages={
            "": {
                "records": [
                    _rec("eyvan: setup step started (abcdef123456)"),
                    _rec("Collecting foo"),
                ],
                "next_cursor": "c1",
            },
            "c1": {
                "records": [
                    _rec("Successfully installed foo-1.0"),
                    _rec("eyvan: setup step complete (abcdef123456)"),
                    _rec("hello from job"),
                ],
                "next_cursor": "c2",
            },
        },
    )
    emitted: list[str] = []
    renderer = _CallableProgressRenderer(
        client=client,  # type: ignore[arg-type]
        output=JobTerminalOutput(writer=emitted.append),
        queue_admission_recorder=None,
    )

    renderer(_workload(WorkloadState.RUNNING, setup=custom_setup))
    renderer(_workload(WorkloadState.RUNNING, setup=custom_setup))
    renderer(_workload(WorkloadState.SUCCEEDED, setup=custom_setup))

    assert "  setting up environment" in emitted
    assert not any("Collecting foo" in line or "Successfully installed" in line for line in emitted)
    assert "(Worker pid=8850, 10.0.0.1) hello from job" in emitted


def test_legacy_worker_custom_setup_without_end_marker_never_swallows_user_output() -> None:
    """An old worker running a non-EasyDeL script passes output through so user stdout is never hidden."""

    custom_setup = WorkloadSetup(script="#!/usr/bin/env bash\necho custom-setup\n")
    client = _ScriptedClient(
        progress_by_call=[_progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING)],
        pages={
            "": {
                "records": [
                    _rec("eyvan: running setup step (abcdef123456)"),
                    _rec("custom-setup"),
                    _rec("user output"),
                ],
                "next_cursor": "c1",
            },
        },
    )
    emitted: list[str] = []
    renderer = _CallableProgressRenderer(
        client=client,  # type: ignore[arg-type]
        output=JobTerminalOutput(writer=emitted.append),
        queue_admission_recorder=None,
    )

    renderer(_workload(WorkloadState.RUNNING, setup=custom_setup))
    renderer(_workload(WorkloadState.SUCCEEDED, setup=custom_setup))

    assert "(Worker pid=8850, 10.0.0.1) custom-setup" in emitted
    assert "(Worker pid=8850, 10.0.0.1) user output" in emitted


def test_setup_failure_flushes_buffered_tail_and_omission_hint() -> None:
    """When setup fails, the terminal receives the buffered setup tail plus a full-logs hint."""

    records = [
        _rec("eyvan: setup step started (eee2d4afd43f)"),
        _rec("easydel setup: building base"),
        *(_rec(f"Downloading pkg-{idx}") for idx in range(100)),
        _rec("error: could not compile surgecore"),
        _rec("eyvan: the setup step exited with status 1"),
    ]
    client = _ScriptedClient(
        progress_by_call=[_progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING)],
        pages={"": {"records": records, "next_cursor": "c1"}},
    )
    emitted: list[str] = []
    renderer = _CallableProgressRenderer(
        client=client,  # type: ignore[arg-type]
        output=JobTerminalOutput(writer=emitted.append),
        queue_admission_recorder=None,
    )

    renderer(_workload(WorkloadState.RUNNING))
    renderer(_workload(WorkloadState.FAILED, failure_reason="setup failed"))

    assert any("earlier setup lines omitted; run 'eyvan workload logs wl-setup-1'" in line for line in emitted)
    assert any("error: could not compile surgecore" in line for line in emitted)
    assert any("eyvan: the setup step exited with status 1" in line for line in emitted)
    assert emitted.index("(Worker pid=8850, 10.0.0.1) error: could not compile surgecore") < emitted.index(
        "Eyvan: failed"
    )


def test_terminal_failure_mid_setup_flushes_buffered_output() -> None:
    """If a worker dies mid-setup (e.g. OOM/SIGKILL) before printing an exit status, still flush setup logs."""

    client = _ScriptedClient(
        progress_by_call=[_progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING)],
        pages={
            "": {
                "records": [
                    _rec("eyvan: setup step started (eee2d4afd43f)"),
                    _rec("easydel setup: compiling rust crate"),
                    _rec("Compiling surgecore v0.0.1"),
                ],
                "next_cursor": "c1",
            },
        },
    )
    emitted: list[str] = []
    renderer = _CallableProgressRenderer(
        client=client,  # type: ignore[arg-type]
        output=JobTerminalOutput(writer=emitted.append),
        queue_admission_recorder=None,
    )

    renderer(_workload(WorkloadState.RUNNING))
    assert not any("Compiling surgecore" in line for line in emitted)

    renderer(_workload(WorkloadState.FAILED, failure_reason="killed"))
    assert any("Compiling surgecore v0.0.1" in line for line in emitted)
    assert emitted.index("(Worker pid=8850, 10.0.0.1) Compiling surgecore v0.0.1") < emitted.index("Eyvan: failed")


def test_multirank_gang_folds_straggler_setup_while_showing_ready_rank_output() -> None:
    """Rank 0 finishing setup early prints its user lines while rank 1's remaining setup stays folded."""

    client = _ScriptedClient(
        progress_by_call=[
            _progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING),
            _progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING),
        ],
        pages={
            "": {
                "records": [
                    _rec("eyvan: setup step started (eee2d4afd43f)", rank=0, pid=100, host="10.0.0.1"),
                    _rec("eyvan: setup step started (eee2d4afd43f)", rank=1, pid=200, host="10.0.0.2"),
                    _rec("easydel setup: installing", rank=0, pid=100, host="10.0.0.1"),
                    _rec("easydel setup: installing", rank=1, pid=200, host="10.0.0.2"),
                ],
                "next_cursor": "c1",
            },
            "c1": {
                "records": [
                    _rec("easydel setup: done", rank=0, pid=100, host="10.0.0.1"),
                    _rec("eyvan: setup step complete (eee2d4afd43f)", rank=0, pid=100, host="10.0.0.1"),
                    _rec("rank 0 ready", rank=0, pid=100, host="10.0.0.1"),
                    _rec("Downloading extra-pkg", rank=1, pid=200, host="10.0.0.2"),
                    _rec("easydel setup: done", rank=1, pid=200, host="10.0.0.2"),
                    _rec("eyvan: setup step complete (eee2d4afd43f)", rank=1, pid=200, host="10.0.0.2"),
                    _rec("rank 1 ready", rank=1, pid=200, host="10.0.0.2"),
                ],
                "next_cursor": "c2",
            },
        },
    )
    emitted: list[str] = []
    renderer = _CallableProgressRenderer(
        client=client,  # type: ignore[arg-type]
        output=JobTerminalOutput(writer=emitted.append),
        queue_admission_recorder=None,
    )

    renderer(_workload(WorkloadState.RUNNING))
    renderer(_workload(WorkloadState.RUNNING))
    renderer(_workload(WorkloadState.SUCCEEDED))

    assert not any("Downloading extra-pkg" in line or "easydel setup:" in line for line in emitted)
    assert "(Worker pid=100, 10.0.0.1) rank 0 ready" in emitted
    assert "(Worker pid=200, 10.0.0.2) rank 1 ready" in emitted


def test_multirank_setup_failure_preserves_failing_rank_lines_and_does_not_reemit_spinner() -> None:
    """Healthy rank chatter never evicts the failing rank's error, and failure stops SETTING UP."""

    records = [
        _rec("eyvan: setup step started (eee2d4afd43f)", rank=0, pid=100, host="10.0.0.1"),
        _rec("eyvan: setup step started (eee2d4afd43f)", rank=1, pid=200, host="10.0.0.2"),
        _rec("rank0-root-cause: missing wheel", rank=0, pid=100, host="10.0.0.1"),
        *(_rec(f"rank1-chatter-{idx}", rank=1, pid=200, host="10.0.0.2") for idx in range(120)),
        _rec("eyvan: the setup step exited with status 1", rank=0, pid=100, host="10.0.0.1"),
    ]
    client = _ScriptedClient(
        progress_by_call=[_progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING)],
        pages={"": {"records": records, "next_cursor": "c1"}},
    )
    emitted: list[str] = []
    renderer = _CallableProgressRenderer(
        client=client,  # type: ignore[arg-type]
        output=JobTerminalOutput(writer=emitted.append),
        queue_admission_recorder=None,
    )

    renderer(_workload(WorkloadState.RUNNING))
    renderer(_workload(WorkloadState.FAILED, failure_reason="setup failed"))

    assert "(Worker pid=100, 10.0.0.1) rank0-root-cause: missing wheel" in emitted
    # SETTING UP must never reappear after rank 0's setup failure was printed.
    failure_idx = emitted.index("(Worker pid=100, 10.0.0.1) eyvan: the setup step exited with status 1")
    assert not any("Eyvan: setting up" in line for line in emitted[failure_idx:])


def test_legacy_immediate_done_setup_does_not_leak_into_later_user_failure() -> None:
    """A legacy setup that finishes immediately must not leave stale setup lines in the failure buffer."""

    client = _ScriptedClient(
        progress_by_call=[_progress(WorkloadProgressPhase.RUNNING, WorkloadState.RUNNING)],
        pages={
            "": {
                "records": [
                    _rec("eyvan: running setup step (eee2d4afd43f)"),
                    _rec("easydel setup: done"),
                    _rec("user-code-crash"),
                ],
                "next_cursor": "c1",
            },
        },
    )
    emitted: list[str] = []
    renderer = _CallableProgressRenderer(
        client=client,  # type: ignore[arg-type]
        output=JobTerminalOutput(writer=emitted.append),
        queue_admission_recorder=None,
    )

    # Setup=None forces the _pending_legacy path.
    renderer(_workload(WorkloadState.RUNNING, setup=None))
    renderer(_workload(WorkloadState.FAILED, setup=None, failure_reason="runtime error"))

    assert "(Worker pid=8850, 10.0.0.1) user-code-crash" in emitted
    assert not any("easydel setup: done" in line for line in emitted)


def test_follower_collapses_setup_for_run_but_preserves_raw_logs_for_workload_logs() -> None:
    """`eyvan run` collapses setup behind a spinner; `eyvan workload logs --follow` keeps raw lines."""

    class _Plane:
        def __init__(self) -> None:
            self._states = [
                _workload(WorkloadState.RUNNING).model_dump(mode="json"),
                _workload(WorkloadState.SUCCEEDED).model_dump(mode="json"),
            ]
            self._pages = {
                "": {
                    "attempt": 1,
                    "attempt_changed": False,
                    "records": [
                        _rec("eyvan: setup step started (eee2d4afd43f)"),
                        _rec("easydel setup: installing"),
                        _rec("Downloading libtpu (211.1MiB)"),
                        _rec("easydel setup: done"),
                        _rec("eyvan: setup step complete (eee2d4afd43f)"),
                        _rec("training step 1"),
                    ],
                    "next_cursor": "c1",
                    "unavailable": False,
                    "detail": "",
                    "truncated_ranks": [],
                    "expected_ranks": 1,
                },
                "c1": {
                    "attempt": 1,
                    "attempt_changed": False,
                    "records": [],
                    "next_cursor": "c1",
                    "unavailable": False,
                    "detail": "",
                    "truncated_ranks": [],
                    "expected_ranks": 1,
                },
            }

        def request(self, method: str, path: str, *, params=None, json=None, headers=None):
            del method, json, headers
            if path.endswith("/log-page"):
                cursor = "" if params is None else str(params.get("after", ""))
                return self._pages[cursor]
            return self._states.pop(0) if len(self._states) > 1 else self._states[0]

    run_out: list[str] = []
    WorkloadFollower(
        client=_Plane(),
        output=JobTerminalOutput(writer=run_out.append),
        write=run_out.append,
        sleep=lambda _s: None,
        collapse_setup=True,
    ).follow("wl-setup-1")
    assert "Downloading libtpu (211.1MiB)" not in run_out
    assert "  setting up EasyDeL" in run_out
    assert "training step 1" in run_out
    assert run_out.index("Eyvan: running") < run_out.index("training step 1")

    raw_out: list[str] = []
    WorkloadFollower(
        client=_Plane(),
        output=JobTerminalOutput(writer=raw_out.append),
        write=raw_out.append,
        sleep=lambda _s: None,
        collapse_setup=False,
    ).follow("wl-setup-1")
    assert "Downloading libtpu (211.1MiB)" in raw_out
    assert "training step 1" in raw_out


def test_dependency_entry_emits_framed_setup_start_and_complete_markers(tmp_path, capfd) -> None:
    """The worker setup wrapper frames setup output with explicit start and complete markers."""

    env_dir = tmp_path / "env"
    (env_dir / "bin").mkdir(parents=True)
    setup = dependency_entry.SetupStep(script="echo setup-body\n", args=())

    dependency_entry._run_setup(env_dir, setup, env_root=tmp_path)

    captured = capfd.readouterr()
    assert f"eyvan: setup step started ({setup.identity[:12]})" in captured.err
    assert f"eyvan: setup step complete ({setup.identity[:12]})" in captured.err
    assert "setup-body" in captured.out
