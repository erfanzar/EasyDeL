// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { useEffect, useRef, useState } from "react";
import { apiClient, type EyvanApiClient } from "../api/client";
import * as U from "../components/ui";
import { formatDateTime, titleCase } from "../lib/format";
import type { DeviceObservation, WorkloadDeviceMetrics } from "../types";

const quantity = (n: number | null, unit: string) => (n === null ? "Unknown" : `${n}${unit}`);
const flag = (value: boolean | null) => (value === null ? "Unknown" : value ? "Yes" : "No");
const memory = (bytes: number | null) => {
  if (bytes === null) return "Unknown";
  if (bytes < 2 ** 20) return `${bytes.toLocaleString()} B`;
  const gib = bytes >= 2 ** 30;
  return `${Number((bytes / (gib ? 2 ** 30 : 2 ** 20)).toFixed(2))} ${gib ? "GiB" : "MiB"}`;
};

const sampleTime = (at: string | null) => (at ? formatDateTime(at) : "Unknown");
const FIELD_LABELS: Record<string, string> = {
  available: "Available",
  duty_cycle_percent: "Duty cycle",
  hbm_used_bytes: "HBM used",
  hbm_total_bytes: "HBM total",
  power_watts: "Power",
  temperature_celsius: "Temperature",
  throttled: "Throttled",
  errors: "Errors",
};

type Bucket = DeviceObservation["series"][number];
const bucketColumns = [
  U.col<Bucket>("bucket", "Interval", (_, i) => i + 1),
  U.col<Bucket>("samples", "Samples", (point) => point?.samples ?? "Gap"),
  U.col<Bucket>("duty", "Duty cycle", (point) => (point ? quantity(point.duty_cycle_percent, "%") : "-")),
  U.col<Bucket>("memory", "HBM used", (point) => (point ? memory(point.hbm_used_bytes) : "-")),
];

function DeviceReadings({ device }: { device: DeviceObservation }) {
  const { latest, series, reasons } = device;
  return (
    <article className="device-readings">
      <h3>
        {device.platform.toUpperCase()} {device.device_id}
      </h3>
      {U.kvList(
        [
          ["Cell", device.cell_id, true],
          ["Host", device.host_id, true],
          ["Source", device.source],
          ["Last sample", sampleTime(device.latest_at)],
        ],
        "definition-grid",
      )}
      {device.stale && (
        <p className="panel-note">
          <strong>Stale. The device may have changed since this reading.</strong>
        </p>
      )}
      {U.kvGrid("run-stats", [
        ["Available", flag(latest.available)],
        ["Duty cycle", quantity(latest.duty_cycle_percent, "%")],
        ["HBM used / total", `${memory(latest.hbm_used_bytes)} / ${memory(latest.hbm_total_bytes)}`],
        ["Power", quantity(latest.power_watts, " W")],
        ["Temperature", quantity(latest.temperature_celsius, " °C")],
        ["Throttled", flag(latest.throttled)],
        ["Errors", latest.errors ?? "Unknown"],
      ])}
      {Object.entries(reasons).map(([field, reason]) => (
        <p key={field} className="panel-note">
          {FIELD_LABELS[field] ?? titleCase(field)}: {reason}
        </p>
      ))}
      {series.length > 0 && (
        <details>
          <summary>History, {U.plural(series.filter((point) => point === null).length, "gap")}</summary>
          {U.tbl(series, bucketColumns, (_, i) => String(i))}
        </details>
      )}
    </article>
  );
}

interface DeviceMetricsProps {
  workloadId: string;
  attempt?: number;
  loadMetrics?: EyvanApiClient["getWorkloadDeviceMetrics"];
  guard?: <T>(request: () => Promise<T>) => Promise<T>;
}

export function DeviceMetricsPanel({
  workloadId,
  attempt,
  loadMetrics = apiClient.getWorkloadDeviceMetrics,
  guard,
}: DeviceMetricsProps) {
  const [result, setResult] = useState<"idle" | "loading" | "failed" | WorkloadDeviceMetrics>("idle");
  const pending = useRef<AbortController | null>(null);
  useEffect(() => () => pending.current?.abort(), []);
  const page = typeof result === "string" ? null : result;
  const nextOffset = page?.next_offset;

  async function load(offset = 0) {
    if (pending.current) return;
    const ctrl = new AbortController();
    pending.current = ctrl;
    setResult("loading");
    // A continuation must not follow a retry into another attempt. Refresh starts over.
    const query = { attempt: offset ? page?.attempt : attempt, offset, end_at: offset ? page?.as_of : undefined };
    const request = () => loadMetrics(workloadId, query, ctrl.signal);
    try {
      const next = await (guard ? guard(request) : request());
      if (!ctrl.signal.aborted) setResult(next);
    } catch {
      if (!ctrl.signal.aborted) setResult("failed");
    } finally {
      pending.current = null;
    }
  }

  return (
    <U.RegionPanel
      title="Device metrics"
      ariaLabel="Device metrics"
      subtitle={`What the workers measured on ${attempt === undefined ? "the current attempt" : `attempt ${attempt}`}`}
      actions={U.btn(`${page ? "Refresh" : result === "failed" ? "Retry" : "Load"} device metrics`, () => void load(), {
        dis: result === "loading",
      })}
    >
      {result === "loading" && (
        <p className="panel-note" role="status">
          Loading device metrics…
        </p>
      )}
      {result === "failed" && (
        <p className="panel-note" role="alert">
          Could not read device metrics. Check access and retry.
        </p>
      )}
      {page && (
        <>
          <div role="status">
            {U.kvList(
              [
                ["Data", titleCase(page.state)],
                ["Attempt", page.attempt],
                ["As of", sampleTime(page.as_of)],
                ["Latest sample", sampleTime(page.latest_at)],
              ],
              "definition-grid",
            )}
          </div>
          {page.reason && <p className="panel-note">{page.reason}</p>}
          {page.devices.length === 0 ? (
            U.note("No device samples in this window.")
          ) : (
            <>
              <p className="panel-note">
                Covers {page.window_s} seconds in {page.bucket_s}-second intervals. A gap means no samples. Unknown
                means the value was not reported; it does not mean zero. Host ranks are cell-local, not global.
              </p>
              {page.devices.map((device) => (
                <DeviceReadings
                  key={JSON.stringify([device.cell_id, device.host_id, device.device_id])}
                  device={device}
                />
              ))}
            </>
          )}
          {nextOffset != null && U.btn("Next devices", () => void load(nextOffset))}
        </>
      )}
    </U.RegionPanel>
  );
}
