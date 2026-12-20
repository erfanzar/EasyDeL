# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Iteration can tune one approved trial, not invent workloads or disclose their inputs."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from eyvan import records as rec
from eyvan.server.api.research_runner import iteration_prompt
from eyvan.server.service._research_helpers import evaluate_iteration_outcome, iteration_variant, research_job
from eyvan.server.service.errors import InputError


def _spec() -> rec.JsonDocument:
    return {
        "name": "trial",
        "execution": {"kind": "command", "command": "train --endpoint https://private.test --data dataset-1"},
        "backend_options": {
            "hyperparameters": {"learning_rate": 0.003, "seed": 1},
            "data": {"seed": 1, "learning_rate": 0.003},
            "endpoint": "https://private.test",
            "flags": [1],
        },
        "environment": {"TOKEN_VALUE": "private-value"},
        "secret_mounts": {"PRIVATE_MOUNT": "gcp-secret://p/secret-one"},
    }


def _plan(*specs: rec.JsonDocument) -> rec.ResearchPlanRecord:
    return rec.ResearchPlanRecord(
        id="rp_0123456789abcdef",
        subject="alice",
        org_id="org",
        project_id="project",
        title="private-title",
        goal="Authorization: Bearer private-token",
        jobs=tuple(research_job({"spec": spec}, round_index=0) for spec in specs),
        budget=rec.ResearchBudget(max_jobs=6, max_chip_hours=1, max_wall_seconds=600),
        iterate=True,
        state="running",
    )


def _evaluate(plan: rec.ResearchPlanRecord, *specs: rec.JsonDocument):
    notes: list[rec.ResearchNote] = []
    jobs = [{"name": "next", "spec": spec} for spec in specs]
    result = evaluate_iteration_outcome(plan, {"jobs": jobs}, rec.utcnow(), plan.current_round + 1, 2, notes)
    return result, notes


@pytest.mark.parametrize(
    "change",
    [
        {"execution": {"kind": "command", "command": "train --endpoint https://other.test --data dataset-1"}},
        {"execution": {"kind": "command", "command": "train --learning-rate $(other)"}},
        {"dependencies": ["package==2"]},
        {"workspace": {"uri": "gs://other/workspace", "sha256": "0" * 64}},
        {"environment": {"TOKEN_VALUE": "other"}},
        {"secret_mounts": {}},
        {"secret_mounts": {"PRIVATE_MOUNT": "gcp-secret://p/secret-two"}},
        {"named_assets": ["other-dataset"]},
        {"metadata": {"learning_rate": "0.01"}},
        {"max_retries": 1},
        {"estimated_duration_seconds": 7200},
        {"gang": {"replicas": 2}},
        {"intra_band_priority": 100},
        {"can_submit_children": True},
    ],
)
def test_iteration_rejects_changes_outside_the_approved_trial(change: rec.JsonDocument) -> None:
    result, notes = _evaluate(_plan(_spec()), _spec() | change)
    assert result["state"] == "finished" and "jobs" not in result
    assert any(note.kind == "rejected" for note in notes)


@pytest.mark.parametrize(
    "change",
    [
        {"endpoint": "https://other.test"},
        {"data": {"seed": 2, "learning_rate": 0.003}},
        {"data": {"seed": 1, "learning_rate": 0.005}},
        {"flags": [True]},  # Python equality alone would treat this as unchanged.
        {"hyperparameters": {"learning_rate": "0.001", "seed": 1}},
        {"hyperparameters": {"learning_rate": "$(other)", "seed": 1}},
        {"hyperparameters": {"learning_rate": 0.001, "seed": True}},
        {"hyperparameters": {"learning_rate": 0.001, "seed": 2.5}},
        {"hyperparameters": {"learning_rate": float("inf"), "seed": 1}},
        {"hyperparameters": {"learning_rate": -0.5, "seed": 1}},
        {"hyperparameters": {"learning_rate": 0.003, "seed": 1, "max_steps": 20}},
        {"hyperparameters": {"learning_rate": 0.003, "seed": 1, "dropout": 0.2}},
        {"hyperparameters": {"seed": 1}},
    ],
)
def test_only_existing_typed_hyperparameter_paths_are_mutable(change: rec.JsonDocument) -> None:
    spec = _spec()
    options = spec["backend_options"]
    assert isinstance(options, dict)
    options.update(change)
    result, notes = _evaluate(_plan(_spec()), spec)
    assert result["state"] == "finished" and "jobs" not in result
    assert any(note.kind == "rejected" for note in notes)


def test_approved_names_and_numbers_are_not_placeholders_in_commands() -> None:
    spec = _spec() | {"execution": {"kind": "command", "command": "trial --learning-rate 0.003"}}
    changed = {"name": "other", "execution": {"kind": "command", "command": "other --learning-rate 0.001"}}
    result, _ = _evaluate(_plan(spec), spec | changed)
    assert "jobs" not in result


def test_no_cross_candidate_mount_transfer_or_union_even_with_safe_changes() -> None:
    first = _spec()
    second = _spec() | {
        "execution": {"kind": "command", "command": "another-training-script"},
        "secret_mounts": {"SECOND": "gcp-secret://p/secret-two"},
    }
    transferred = first | {"secret_mounts": second["secret_mounts"]}
    combined = first | {
        "secret_mounts": {"PRIVATE_MOUNT": "gcp-secret://p/secret-one", "SECOND": "gcp-secret://p/secret-two"}
    }
    accepted = deepcopy(second)
    accepted["name"] = "lower-lr"
    options = accepted["backend_options"]
    assert isinstance(options, dict)
    options["hyperparameters"] = {"learning_rate": 0.001, "seed": 2}
    plan = _plan(first, second)
    result, notes = _evaluate(plan, transferred, combined, accepted)
    assert result["jobs"] == (*plan.jobs, rec.ResearchJob(name="next", spec=accepted, round=1))
    assert sum(note.kind == "rejected" for note in notes) == 2
    assert plan.jobs[1].spec == second


def test_previous_round_is_not_an_approval() -> None:
    plan = _plan(_spec())
    later = _spec() | {"execution": {"kind": "command", "command": "other"}}
    job = research_job({"spec": later}, round_index=1)
    plan = plan.model_copy(update={"jobs": (*plan.jobs, job), "current_round": 1})
    result, _ = _evaluate(plan, later)
    assert "jobs" not in result
    with pytest.raises(InputError):
        iteration_variant(plan, {"name": "trial", "base_index": 1})


@pytest.mark.parametrize(
    "extra",
    [
        {"base_index": False},
        {"base_index": -1},
        {"hyperparameters": {"learning_rate": "$(other)"}},
        {"hyperparameters": {"seed": False}},
        {"hyperparameters": {"dropout": 0.1}},
        {"hyperparameters": {"data.seed": 3}},
        {"spec": _spec()},
    ],
)
def test_provider_cannot_smuggle_overrides_into_a_variant(extra: rec.JsonDocument) -> None:
    plan = _plan(_spec())
    with pytest.raises(InputError):
        iteration_variant(plan, {"name": "trial", "base_index": 0, **extra})
    assert plan.jobs[0].spec == _spec()


def test_rename_only_preserves_the_selected_job_even_with_conflicting_mount_names() -> None:
    spec = _spec()
    other = spec | {"secret_mounts": {"PRIVATE_MOUNT": "gcp-secret://p/other"}}
    plan = _plan(spec, other)
    proposal = iteration_variant(plan, {"name": "repeat", "base_index": 0})
    result = evaluate_iteration_outcome(plan, {"jobs": [proposal]}, rec.utcnow(), 1, 1, [])
    assert result["jobs"][-1].spec == spec | {"name": "repeat"}
    assert plan.jobs[0].spec == spec


def test_extra_authority_fields_are_not_accepted_on_a_proposed_job() -> None:
    plan = _plan(_spec())
    proposal = {"name": "repeat", "spec": _spec(), "subject": "other", "budget": {"max_jobs": 64}}
    result = evaluate_iteration_outcome(plan, {"jobs": [proposal]}, rec.utcnow(), 1, 1, [])
    assert "jobs" not in result


def test_prompt_is_a_numeric_projection_not_a_redacted_workload_or_log() -> None:
    plan = _plan(_spec())
    summary = [
        {
            "index": 0,
            "name": "private-name",
            "state": "succeeded",
            "spec": _spec(),
            "failure_reason": "private-log",
            "error": "private-error",
            "loss": {"final": 0.25, "points": ["private-log"]},
            "progress": {
                "message": "private-log",
                "metrics": {"loss": 0.25, "private-metric": 42, "accuracy": "private"},
            },
        }
    ]
    text = iteration_prompt(plan, summary)
    assert not any(token in text.lower() for token in ("private", "secret", "mount", "bearer", "dataset-1"))
    [trial] = json.loads(text)["jobs"]
    assert trial["state"] == "succeeded" and trial["loss"]["final"] == 0.25
    assert trial["progress"]["metrics"] == {"loss": 0.25}
    assert trial["index"] == 0 and trial["hyperparameters"] == {"learning_rate": 0.003, "seed": 1}
