// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { useEffect, useRef, useState } from "react";
import { apiClient, type EyvanApiClient } from "../api/client";
import * as U from "../components/ui";
import type { DeviceObservation, WorkloadDeviceMetrics } from "../types";

const quantity = (n: number | null, unit: string) => (n === null ? "Unknown" : `${n}${unit}`);
const flag = (value: boolean | null) => (value === null ? "Unknown" : value ? "Yes" : "No");
const memory = (bytes: number | null) => {
  if (bytes === null) return "Unknown";
  if (bytes < 2 ** 20) return `${bytes.toLocaleString()} B`;
  const gib = bytes >= 2 ** 30;
  return `${Number((bytes / (gib ? 2 ** 30 : 2 ** 20)).toFixed(2))} ${gib ? "GiB" : "MiB"}`;
};

type Bucket = DeviceObservation["series"][number];
const bucketColumns = [
  U.col<Bucket>("bucket", "Bucket", (_, i) => i + 1),
  U.col<Bucket>("samples", "Samples", (point) => point?.samples ?? "Gap"),
  U.col<Bucket>("duty", "Duty cycle", (point) => (point ? quantity(point.duty_cycle_percent, "%") : "—")),
  U.col<Bucket>("memory", "HBM used", (point) => (point ? memory(point.hbm_used_bytes) : "—")),
];

function DeviceReadings({ device }: { device: DeviceObservation }) {
  const { latest, series, reasons } = device;
  return (
    <article>
      <h3>
        {device.cell_id} · {device.host_id} · {device.platform} {device.device_id}
      </h3>
      <p className="panel-note">
        Source: {device.source} · Last sample: {device.latest_at ?? "Unknown"}
        {device.stale && <strong> · Stale — last reading may no longer reflect device activity</strong>}
      </p>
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
          {field.replaceAll("_", " ")}: {reason}
        </p>
      ))}
      {series.length > 0 && (
        <details>
          <summary>Bucket history · {U.plural(series.filter((point) => point === null).length, "gap")}</summary>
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
      subtitle={`Archived worker observations for ${attempt === undefined ? "the current attempt" : `attempt ${attempt}`}. Scheduler allocation is not measured activity.`}
      actions={U.btn(`${page ? "Refresh" : result === "failed" ? "Retry" : "Load"} device metrics`, () => void load(), {
        dis: result === "loading",
      })}
    >
      {result === "loading" && <p role="status">Loading device metrics…</p>}
      {result === "failed" && <p role="alert">Could not read device metrics. Check access and retry.</p>}
      {page && (
        <>
          <p role="status">
            <strong>{page.state}</strong> · Attempt {page.attempt} · As of {page.as_of} · Latest sample:{" "}
            {page.latest_at ?? "Unknown"}
          </p>
          {page.reason && <p className="panel-note">{page.reason}</p>}
          {page.devices.length === 0 ? (
            U.note("No device samples in this window.")
          ) : (
            <>
              <p className="panel-note">
                {page.window_s}s window · {page.bucket_s}s buckets. A gap means no samples. Unknown means a value was
                not reported, not zero. Unsupported fields cannot be measured by this source. Host ranks are cell-local,
                not global.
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
