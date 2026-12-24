// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { formatDurationSeconds, formatSpend } from "../lib/format";
import type { EvalKickoffRequest, EvaluationPreflight } from "../types";

const count = (n: number) => Number.isSafeInteger(n) && n >= 0;
const flag = (value: boolean | null) => value === null || typeof value === "boolean";
const transfers = { allow: "Allow", warn: "Warn", ban: "Ban" };

// The transport checks scope and correlation. Only display verified, structured fields, never server prose.
export function matchesEvaluation(body: EvalKickoffRequest, report: EvaluationPreflight) {
  const { hardware, eligibility, locality, estimated_cost: cost, estimated_cost_with_retries: total } = report;
  return (
    report.submitted === false &&
    report.target === (body.live_endpoint ? "live_endpoint" : "workflow") &&
    report.inference_workflow_id === (body.inference_workflow_id ?? null) &&
    report.inference_version === (body.inference_version ?? null) &&
    Array.isArray(report.benchmarks) &&
    report.benchmarks.length === body.benchmarks.length &&
    body.benchmarks.every((task, i) => task === report.benchmarks[i]) &&
    hardware?.fleet === body.fleet &&
    hardware.shape === body.shape &&
    hardware.pods === body.pods &&
    hardware.zone === (body.zone ?? null) &&
    typeof eligibility?.approval_required === "boolean" &&
    flag(eligibility.placeable_now) &&
    (eligibility.requires_preemption === undefined || typeof eligibility.requires_preemption === "boolean") &&
    count(locality?.named_asset_count) &&
    count(locality.preferred_cell_count) &&
    typeof locality.cross_region_transfer_policy === "string" &&
    Object.hasOwn(transfers, locality.cross_region_transfer_policy) &&
    count(report.max_retries) &&
    count(report.estimated_duration_seconds) &&
    report.estimated_duration_seconds > 0 &&
    flag(report.budget_blocked) &&
    (cost === null
      ? total === null && report.budget_blocked === null
      : Number.isFinite(cost) && cost >= 0 && total !== null && Number.isFinite(total) && total >= cost)
  );
}

const status = (value?: boolean | null) => (value == null ? "Unknown" : value ? "Yes" : "No");
const price = (value: number | null) => (value === null ? "Unknown" : formatSpend(value));

export function EvaluationReview({ report }: { report: EvaluationPreflight }) {
  const { eligibility, locality, max_retries: retries } = report;
  const assets = locality.named_asset_count;
  const cells = locality.preferred_cell_count;
  return (
    <div aria-label="Server preflight" role="group">
      <h3>Eligibility</h3>
      <ul className="ei-review-facts">
        <li>Can start now: {status(eligibility.placeable_now)}</li>
        <li>Approval required: {status(eligibility.approval_required)}</li>
        <li>Requires preemption: {status(eligibility.requires_preemption)}</li>
        <li>Budget blocked: {status(report.budget_blocked)}</li>
      </ul>
      <h3>Locality</h3>
      <ul className="ei-review-facts">
        <li>
          {assets} named {assets === 1 ? "asset" : "assets"}
        </li>
        <li>
          {cells} preferred {cells === 1 ? "cell" : "cells"}
        </li>
        <li>
          Cross-region transfers: {transfers[locality.cross_region_transfer_policy]}
          {locality.cross_region_transfer_policy === "ban" && " (checked at dispatch)"}
        </li>
      </ul>
      <h3>Estimated cost (USD)</h3>
      <ul className="ei-review-facts">
        <li>
          One attempt ({formatDurationSeconds(report.estimated_duration_seconds)}): {price(report.estimated_cost)}
        </li>
        <li>
          With {retries} {retries === 1 ? "retry" : "retries"}: {price(report.estimated_cost_with_retries)}
        </li>
      </ul>
      <p>
        Highest matching pool rate for the estimated duration. This snapshot does not reserve capacity or cap spending.
      </p>
    </div>
  );
}
