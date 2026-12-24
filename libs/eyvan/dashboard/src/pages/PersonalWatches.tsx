// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Bell, RefreshCw } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import type { EyvanApiClient } from "../api/client";
import * as S from "../components/ui";
import { formatDateTime } from "../lib/format";
import { eventLabel } from "../lib/status";
import { usePolledResource } from "../lib/usePolledResource";
import type { CamelScope, WatchDeliveryAction, WorkloadWatch } from "../types";
import "../styles/personal-watches.css";

export interface WatchAccess {
  client: Pick<
    EyvanApiClient,
    "listWatches" | "createWatch" | "changeWatchDelivery" | "stopWatch" | "listWatchAlerts" | "acknowledgeAlert"
  >;
  subject: string;
  canWrite: boolean;
  guard: <T>(request: () => Promise<T>) => Promise<T>;
}

type WatchProps = WatchAccess & CamelScope & { workloadId?: string; onOpenWorkload?: (id: string) => void };

// A scope change must discard even the first render of the previous inbox and its retry keys.
export function PersonalWatches(props: WatchProps) {
  const { subject, orgId, projectId, workloadId, canWrite } = props;
  return <WatchList key={JSON.stringify([subject, orgId, projectId, workloadId, canWrite])} {...props} />;
}

// Serialize page appends and explicit writes against the current snapshot. Never show transport
// details: the error body may contain sensitive delivery-provider diagnostics.
function useInboxPage<T>(load: (signal: AbortSignal) => Promise<T>, guard: WatchAccess["guard"]) {
  const { data, loading, error, reload, setData } = usePolledResource(load, { keepPreviousData: false });
  const pending = useRef<AbortController | null>(null);
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState("");
  useEffect(() => () => pending.current?.abort(), []);

  async function update(message: string, action: (page: T, signal: AbortSignal) => Promise<T>) {
    if (!data || loading || pending.current) return;
    const ctrl = new AbortController();
    pending.current = ctrl;
    setBusy(true);
    setFailure("");
    try {
      const page = await guard(() => action(data, ctrl.signal));
      if (!ctrl.signal.aborted) setData(page);
    } catch {
      if (!ctrl.signal.aborted) setFailure(message);
    } finally {
      pending.current = null;
      if (!ctrl.signal.aborted) setBusy(false);
    }
  }
  function refresh() {
    setFailure("");
    reload();
  }
  return { data, busy: busy || loading, error, failure, refresh, update };
}

const date = (value: string) => (Number.isFinite(Date.parse(value)) ? formatDateTime(value) : "Unknown");
/** Only well-formed workload signals are shown; anything else reads as a plain workload event. */
function signalNames(signals: string[]): string[] {
  const known = [...new Set(signals.filter((s) => /^workload\.[a-z][a-z0-9_.-]{0,80}$/.test(s)))];
  return known.length ? known : ["Workload event"];
}
const deliveryTone = {
  inbox: "healthy",
  ready: "healthy",
  retrying: "queued",
  muted: "cancelled",
  dead_letter: "failed",
  sending: "activating",
  stopped: "cancelled",
};

function WatchList(props: WatchProps) {
  const { client, guard, canWrite, orgId, projectId, workloadId, onOpenWorkload } = props;
  const scope = { orgId, projectId };
  const [destination, setDestination] = useState("inbox");
  const keys = useRef(new Map<string, string>());
  const [expanded, setExpanded] = useState<string>();
  const load = useCallback(
    (signal: AbortSignal) => guard(() => client.listWatches({ orgId, projectId }, workloadId, undefined, signal)),
    [client, guard, orgId, projectId, workloadId],
  );
  const { data, busy, error, failure, refresh, update } = useInboxPage(load, guard);
  const watches = data?.watches.filter((w) => w.active && (!workloadId || w.workload_id === workloadId));
  const approved = data?.destination_ids.includes(destination);

  const create = () => {
    if (!workloadId || !canWrite || !approved) return;
    void update("Could not confirm watch creation. Retry with the same destination.", async (page, signal) => {
      const key =
        keys.current.get(destination) ?? crypto.randomUUID?.() ?? crypto.getRandomValues(new Uint32Array(4)).join("-");
      keys.current.set(destination, key);
      const watch = await client.createWatch(scope, workloadId, destination, key, signal);
      if (watch.workload_id !== workloadId || watch.destination_id !== destination) throw new Error("Watch mismatch");
      keys.current.delete(destination);
      return { ...page, watches: [watch, ...page.watches.filter((w) => w.watch_id !== watch.watch_id)] };
    });
  };
  const more = () =>
    update("Could not load more watches. Try again.", async (page, signal) => {
      if (!page.next_cursor) return page;
      const next = await client.listWatches(scope, workloadId, page.next_cursor, signal);
      const rows = new Map([...page.watches, ...next.watches].map((w) => [w.watch_id, w]));
      return { ...next, watches: [...rows.values()] };
    });
  const change = (watch: WorkloadWatch, action: WatchDeliveryAction | "stop") =>
    update("Could not confirm this change. Refresh watches before trying again.", async (page, signal) => {
      const id = watch.watch_id;
      const result =
        action === "stop"
          ? await client.stopWatch(scope, id, signal)
          : await client.changeWatchDelivery(scope, id, action, signal);
      if (
        result.watch_id !== id ||
        result.workload_id !== watch.workload_id ||
        result.destination_id !== watch.destination_id
      )
        throw new Error("Watch mismatch");
      return { ...page, watches: page.watches.map((w) => (w.watch_id === id ? result : w)) };
    });

  return (
    <S.Panel
      title="Alerts"
      icon={S.ico(Bell, 16)}
      subtitle={`Your active watches in ${orgId}/${projectId}. Stopping a watch does not stop the workload.`}
      actions={S.uiBtn(RefreshCw, "Refresh watches", refresh, "ghost-sm", busy)}
    >
      {data && workloadId && canWrite && (
        <div className="personal-watch-row">
          <label className="field">
            Destination
            <select
              autoComplete="off"
              value={approved ? destination : ""}
              disabled={busy}
              onChange={(e) => setDestination(e.target.value)}
            >
              {!approved && (
                <option value="" disabled>
                  Choose an approved destination
                </option>
              )}
              {data.destination_ids.map((id) => (
                <option key={id} value={id}>
                  {id}
                </option>
              ))}
            </select>
          </label>
          {S.uiBtn(Bell, "Create watch", create, "primary-sm", busy || !approved)}
          <span className="muted">New workload events for 7 days</span>
        </div>
      )}
      {error && (
        <p className="panel-note" role="alert">
          Could not load your watches. Refresh to try again.
        </p>
      )}
      {failure && (
        <p className="panel-note" role="alert">
          {failure}
        </p>
      )}
      {!data && busy && S.note("Loading watches…")}
      {watches?.length === 0 && S.note("No active watches here.")}
      {watches?.map((watch) => {
        const { watch_id: id, workload_id: job, delivery, destination_id: target } = watch;
        const { status, next_attempt_at: retryAt } = delivery;
        const open = expanded === id;
        const muted = status === "muted";
        const external = target !== "inbox" && status !== "stopped";
        return (
          <div key={id}>
            <div className="personal-watch-row">
              <div className="personal-watch-details">
                {!workloadId &&
                  (onOpenWorkload ? S.uiBtn(null, job, () => onOpenWorkload(job), "text") : <strong>{job}</strong>)}
                <strong>{target}</strong>
                {S.statusPill(deliveryTone[status], status.replaceAll("_", " "))}
                {delivery.attempts > 0 && <span className="muted">Delivery attempts: {delivery.attempts}</span>}
                <span className="muted">Expires {date(watch.expires_at)}</span>
                {retryAt && <span className="muted">Next attempt {date(retryAt)}</span>}
              </div>
              {S.uiBtn(
                null,
                open ? "Hide alerts" : "View alerts",
                () => setExpanded(open ? undefined : id),
                "sm",
                busy,
              )}
              {canWrite &&
                external &&
                status === "dead_letter" &&
                S.uiBtn(null, "Retry delivery", () => change(watch, "retry"), "sm", busy)}
              {canWrite &&
                external &&
                S.uiBtn(
                  null,
                  muted ? "Unmute delivery" : "Mute delivery",
                  () => change(watch, muted ? "unmute" : "mute"),
                  "ghost-sm",
                  busy,
                )}
              {canWrite && S.uiBtn(null, "Stop watch", () => change(watch, "stop"), "ghost-sm", busy)}
            </div>
            {open && <Alerts {...props} watchId={id} workloadId={job} />}
          </div>
        );
      })}
      {data?.next_cursor && (
        <div className="personal-watch-row">{S.uiBtn(null, "Load more watches", more, "sm", busy)}</div>
      )}
    </S.Panel>
  );
}

function Alerts({ client, guard, canWrite, orgId, projectId, watchId, workloadId }: WatchProps & { watchId: string }) {
  const read = useCallback(
    async (signal: AbortSignal, cursor?: string) => {
      const page = await client.listWatchAlerts({ orgId, projectId }, watchId, cursor, signal);
      if (page.watch_id !== watchId || page.workload_id !== workloadId) throw new Error("Alert scope mismatch");
      return page;
    },
    [client, orgId, projectId, watchId, workloadId],
  );
  const load = useCallback((signal: AbortSignal) => guard(() => read(signal)), [guard, read]);
  const { data, busy, error, failure, refresh, update } = useInboxPage(load, guard);
  const more = () =>
    update("Could not load more alerts. Try again.", async (page, signal) => {
      if (!page.next_cursor) return page;
      const next = await read(signal, page.next_cursor);
      return { ...next, alerts: [...page.alerts, ...next.alerts] };
    });
  const acknowledge = (id: string) =>
    update("Could not confirm acknowledgment. Try again.", async (page, signal) => {
      const ack = await client.acknowledgeAlert({ orgId, projectId }, id, signal);
      if (ack.alert_id !== id || !ack.acknowledged) throw new Error("Invalid acknowledgment");
      return { ...page, alerts: page.alerts.map((a) => (a.alert_id === id ? { ...a, acknowledged: true } : a)) };
    });

  return (
    <div className="personal-watch-alerts">
      <div className="personal-watch-row">
        <strong>Personal inbox</strong>
        <span className="muted">Delivery does not acknowledge an alert.</span>
        {S.uiBtn(RefreshCw, "Refresh alerts", refresh, "ghost-sm", busy)}
      </div>
      {error && (
        <p className="panel-note" role="alert">
          Could not load alerts. Refresh watches to check expiry or missing history.
        </p>
      )}
      {failure && (
        <p className="panel-note" role="alert">
          {failure}
        </p>
      )}
      {!data && busy && S.note("Loading alerts…")}
      {data?.alerts.length === 0 && S.note("No alerts on this page.")}
      {data?.alerts.map((a) => (
        <div className="personal-watch-row" key={a.alert_id}>
          <div className="personal-watch-details">
            <time>{date(a.timestamp)}</time>
            {signalNames(a.signals).map((name) => (
              <strong key={name} title={name}>
                {eventLabel(name)}
              </strong>
            ))}
            {a.attempt !== null && <span>Attempt {a.attempt}</span>}
            {a.signals.includes("workload.resumed") && <span>Execution resumed, restore not verified</span>}
          </div>
          {a.acknowledged ? (
            <span>Acknowledged</span>
          ) : canWrite ? (
            S.uiBtn(null, "Acknowledge", () => acknowledge(a.alert_id), "sm", busy)
          ) : (
            <span>Not acknowledged</span>
          )}
        </div>
      ))}
      {data?.next_cursor && (
        <div className="personal-watch-row">{S.uiBtn(null, "Load more alerts", more, "sm", busy)}</div>
      )}
    </div>
  );
}
