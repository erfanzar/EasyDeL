// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Clock, RotateCcw, Square } from "lucide-react";
import { useEffect, useState } from "react";

import { formatDateTime } from "../lib/format";
import type { ReclaimPolicy } from "../types";

const DEFAULT_RECLAIM_GRACE_SECONDS = 600;
const URGENT_THRESHOLD_SECONDS = 60;

export function formatReclaimCountdown(remainingMs: number): string {
  if (!Number.isFinite(remainingMs) || remainingMs <= 0) return "0s";
  const totalSeconds = Math.ceil(remainingMs / 1000);
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  if (hours > 0) return `${hours}h ${String(minutes).padStart(2, "0")}m ${String(seconds).padStart(2, "0")}s`;
  if (minutes > 0) return `${minutes}m ${String(seconds).padStart(2, "0")}s`;
  return `${seconds}s`;
}

export const reclaimPolicyLabel = (policy?: ReclaimPolicy | null): string | null =>
  policy === "requeue" ? "Auto-resume elsewhere" : policy === "stop" ? "Stop after checkpoint" : null;

function useDeadlineState(deadlineAt: string) {
  const parsed = deadlineAt ? Date.parse(deadlineAt) : Number.NaN;
  const deadlineMs = Number.isFinite(parsed) ? parsed : null;
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    setNow(Date.now());
    if (deadlineMs === null || Date.now() >= deadlineMs) return;
    const timer = globalThis.setInterval(() => {
      const current = Date.now();
      setNow(current);
      if (current >= deadlineMs) globalThis.clearInterval(timer);
    }, 1000);
    return () => globalThis.clearInterval(timer);
  }, [deadlineMs]);

  if (deadlineMs === null) return null;
  const remainingMs = Math.max(0, deadlineMs - now);
  const remainingSec = remainingMs / 1000;
  const expired = remainingMs <= 0;
  return {
    remainingSec,
    expired,
    urgent: !expired && remainingSec <= URGENT_THRESHOLD_SECONDS,
    countdown: formatReclaimCountdown(remainingMs),
  };
}

export interface ReclaimBannerProps {
  deadlineAt: string;
  requestedBy?: string | null;
  policy?: ReclaimPolicy | null;
  role?: "victim" | "waiting";
  reason?: string | null;
  graceSeconds?: number;
}

export function ReclaimBanner({
  deadlineAt,
  requestedBy,
  policy,
  role = "victim",
  reason,
  graceSeconds = DEFAULT_RECLAIM_GRACE_SECONDS,
}: ReclaimBannerProps) {
  const state = useDeadlineState(deadlineAt);
  if (!state) return null;
  const { remainingSec, expired, urgent, countdown } = state;
  const totalWindowSec = Math.max(graceSeconds > 0 ? graceSeconds : DEFAULT_RECLAIM_GRACE_SECONDS, remainingSec, 1);
  const remainingPct = expired ? 0 : Math.max(0, Math.min(100, Math.round((remainingSec / totalWindowSec) * 100)));
  const policyText = reclaimPolicyLabel(policy);
  const isVictim = role === "victim";
  const headline =
    role === "waiting"
      ? expired
        ? "Reclaim window elapsed · scheduling shortly"
        : `Reclaiming borrowed capacity · ${countdown} remaining`
      : expired
        ? "Reclaim deadline reached · finalizing release"
        : `Reclaiming · ${countdown} remaining`;

  return (
    <div
      className={`reclaim-banner${isVictim && (urgent || expired) ? " reclaim-banner-urgent" : ""}${role === "waiting" && expired ? " reclaim-banner-ready" : ""}${role === "waiting" ? " reclaim-banner-waiting" : ""}`}
      role="status"
      aria-live="off"
      data-testid="reclaim-banner"
    >
      <div className="reclaim-banner-top">
        <span className="reclaim-banner-icon" aria-hidden="true">
          <Clock size={15} />
        </span>
        <div className="reclaim-banner-copy">
          <strong className="reclaim-banner-headline">{headline}</strong>
          <div className="reclaim-banner-meta">
            {requestedBy && (
              <span>
                Requested by <strong className="monospace">{requestedBy}</strong>
              </span>
            )}
            {reason && <span className="reclaim-banner-reason">{reason}</span>}
            <span>Deadline {formatDateTime(deadlineAt)}</span>
          </div>
        </div>
        {policyText && (
          <span
            className={`reclaim-policy-chip${policy === "stop" ? " reclaim-policy-stop" : " reclaim-policy-requeue"}`}
          >
            {policy === "stop" ? <Square size={11} aria-hidden="true" /> : <RotateCcw size={11} aria-hidden="true" />}
            {policyText}
          </span>
        )}
      </div>
      <div
        className="reclaim-progress-track"
        role="progressbar"
        aria-label="Reclaim checkpoint window remaining"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={remainingPct}
      >
        {remainingPct > 0 && (
          <span
            className={`reclaim-progress-fill${isVictim && urgent ? " reclaim-progress-urgent" : ""}`}
            style={{ width: `${remainingPct}%` }}
          />
        )}
      </div>
    </div>
  );
}

export interface ReclaimBadgeProps {
  deadlineAt: string;
  requestedBy?: string | null;
  policy?: ReclaimPolicy | null;
  role?: "victim" | "waiting";
  showPolicy?: boolean;
}

export function ReclaimBadge({
  deadlineAt,
  requestedBy,
  policy,
  role = "victim",
  showPolicy = false,
}: ReclaimBadgeProps) {
  const state = useDeadlineState(deadlineAt);
  if (!state) return null;
  const { expired, urgent, countdown } = state;
  const policyText = reclaimPolicyLabel(policy);
  const label =
    role === "waiting"
      ? expired
        ? "Reclaim ready"
        : `Waiting reclaim · ${countdown}`
      : `Reclaiming · ${expired ? "0s" : countdown}`;
  const tooltip = [
    role === "waiting"
      ? "Waiting for borrowed capacity to checkpoint and release"
      : "Graceful checkpoint reclaim active",
    requestedBy ? `Requested by ${requestedBy}` : null,
    policyText,
    `Deadline ${formatDateTime(deadlineAt)}`,
  ]
    .filter(Boolean)
    .join(" · ");
  const badgeTone =
    role === "waiting"
      ? expired
        ? " reclaim-badge-ready"
        : " reclaim-badge-waiting"
      : urgent || expired
        ? " reclaim-badge-urgent"
        : "";

  return (
    <span className="reclaim-badge-group">
      <span className={`reclaim-badge${badgeTone}`} title={tooltip} data-testid="reclaim-badge">
        <Clock size={11} aria-hidden="true" />
        <span>{label}</span>
      </span>
      {showPolicy && policyText && (
        <span
          className={`reclaim-policy-inline${policy === "stop" ? " reclaim-policy-stop" : " reclaim-policy-requeue"}`}
        >
          {policyText}
        </span>
      )}
    </span>
  );
}
