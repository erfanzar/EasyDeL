// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

/**
 * Events a project webhook can receive. The plane has no endpoint that lists them, so these names are
 * copied from the audit writers under eyvan/server/controller and eyvan/server/service/_control_plane.
 * Only events recorded with both an organization and a project are ever delivered to a webhook
 * (`_deliver_one` in eyvan/server/controller/webhook_delivery.py), so fleet-wide cell and pool events
 * are left out on purpose.
 */
export const WEBHOOK_EVENT_GROUPS: ReadonlyArray<readonly [title: string, events: readonly string[]]> = [
  [
    "Workload finished",
    [
      "workload.succeeded",
      "workload.failed",
      "workload.lost",
      "workload.cancelled",
      "workload.cancelled_after_loss",
      "workload.succeeded_during_reclaim",
      "workload.failed_during_reclaim",
      "workload.retry_denied",
      "workload.queue_admission_denied",
      "workload.cross_region_transfer_banned",
    ],
  ],
  [
    "Workload progress",
    [
      "workload.submitted",
      "workload.approval_held",
      "workload.approved",
      "workload.dispatched",
      "workload.progress_stalled",
      "workload.checkpoint_saved",
      "workload.checkpoint_failed",
    ],
  ],
  [
    "Interruptions and retries",
    [
      "workload.preempted",
      "workload.reclaim_requested",
      "workload.reclaimed",
      "workload.recovery_queued",
      "workload.capacity_recovery_queued",
      "workload.failure_retry_queued",
      "lease.quarantined",
    ],
  ],
  ["Budget and policy", ["budget.threshold_crossed", "budget.updated", "policy.updated", "quota.updated"]],
  [
    "Inference",
    [
      "inference_deployment.created",
      "inference_deployment.updated",
      "inference_deployment.scaled",
      "inference_deployment.paused",
      "inference_deployment.resumed",
      "inference_deployment.deleted",
      "inference_replica.interruption_detected",
    ],
  ],
  [
    "Workflows, evaluations and access",
    ["workflow.launched", "evaluation.launched", "artifact.quarantined", "grant.issued", "grant.revoked"],
  ],
];

const LISTED = new Set(WEBHOOK_EVENT_GROUPS.flatMap(([, events]) => events));
export const isListedEvent = (name: string): boolean => LISTED.has(name);
