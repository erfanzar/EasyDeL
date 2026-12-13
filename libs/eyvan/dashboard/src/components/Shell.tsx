// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";

import type { AuthIdentity } from "../auth/oidc";
import type { Route, Section, SectionAvailability } from "../routing";
import type { ControlPlaneHealth, EffectiveProjectScope } from "../types";
import * as U from "./ui";

const RAIL_STORAGE_KEY = "eyvan.rail.collapsed";
const THEME_STORAGE_KEY = "eyvan.theme";

interface ShellProps {
  route: Route;
  mobileNavigationOpen: boolean;
  onMobileNavigationChange: (open: boolean) => void;
  onNavigate: (section: Section) => void;
  onSubmit: () => void;
  onRefresh?: () => void;
  counts?: Partial<Record<Section, number>>;
  sectionAvailability: SectionAvailability;
  health?: ControlPlaneHealth;
  live?: boolean;
  identity?: AuthIdentity;
  scopes: EffectiveProjectScope[];
  selectedScope?: EffectiveProjectScope;
  onScopeChange: (scope: EffectiveProjectScope) => void;
  onLogout?: () => void;
  assistantDock?: ReactNode;
  assistantOpen?: boolean;
  assistantWidth?: number;
  onToggleAssistant?: () => void;
  children: ReactNode;
}

const NAVIGATION: ReadonlyArray<readonly [Section, string, Ic.LucideIcon]> = [
  ["overview", "Overview", Ic.LayoutDashboard],
  ["workloads", "Workloads", Ic.ClipboardList],
  ["workflows", "Workflows", Ic.Workflow],
  ["inference", "Inference", Ic.Radio],
  ["evaluations", "Evaluations", Ic.Target],
  ["runs", "Runs", Ic.ChartNoAxesCombined],
  ["experiments", "Experiments", Ic.Trophy],
  ["research", "Research", Ic.FlaskConical],
  ["fleet", "Fleet", Ic.ServerCog],
  ["capacity", "Quota & capacity", Ic.Gauge],
  ["billing", "Billing", Ic.Receipt],
  ["budgets", "Budgets & policies", Ic.CircleDollarSign],
  ["audit", "Audit events", Ic.Activity],
  ["settings", "Settings", Ic.Settings],
];
const SECTION_TITLES: Record<Section, string> = {
  ...Object.fromEntries(NAVIGATION.map(([s, l]) => [s, l])),
  overview: "Operations overview",
  assistant: "Assistant",
} as Record<Section, string>;
const DETAIL_TITLES: Partial<Record<Section, string>> = {
  runs: "Run detail",
  workflows: "Workflow",
  experiments: "Experiment",
  research: "Research plan",
};

const storage = (key: string, value?: string): string | null => {
  try {
    if (value !== undefined) globalThis.localStorage?.setItem(key, value);
    return globalThis.localStorage?.getItem(key) ?? null;
  } catch {
    return null;
  }
};
const scopeKey = (s: EffectiveProjectScope) => JSON.stringify([s.orgId, s.projectId]);
const scopeLabel = (s: EffectiveProjectScope) => s.displayName || `${s.orgId}/${s.projectId}`;
const routeDetailId = (r: Route): string | undefined =>
  "workloadId" in r
    ? r.workloadId
    : "workflowId" in r
      ? r.workflowId
      : "compareIds" in r
        ? `${r.compareIds.length} runs`
        : "runId" in r
          ? r.runId
          : "experimentId" in r
            ? r.experimentId
            : "planId" in r
              ? r.planId
              : undefined;

export function Shell({
  route,
  mobileNavigationOpen,
  onMobileNavigationChange,
  onNavigate,
  onSubmit,
  onRefresh,
  counts,
  sectionAvailability,
  health,
  live,
  identity,
  scopes,
  selectedScope,
  onScopeChange,
  onLogout,
  assistantDock,
  assistantOpen = false,
  assistantWidth,
  onToggleAssistant,
  children,
}: ShellProps) {
  const drawerRef = useRef<HTMLElement>(null),
    navRef = useRef<HTMLElement>(null);
  const [collapsed, setCollapsed] = useState(() => storage(RAIL_STORAGE_KEY) === "1");
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    const saved = storage(THEME_STORAGE_KEY);
    if (saved === "light" || saved === "dark") return saved;
    return typeof document !== "undefined" && document.documentElement.dataset.theme === "light" ? "light" : "dark";
  });

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    storage(THEME_STORAGE_KEY, theme);
    const meta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');
    if (meta) meta.content = theme === "light" ? "#f7f8fa" : "#06070b";
  }, [theme]);
  useEffect(() => void storage(RAIL_STORAGE_KEY, collapsed ? "1" : "0"), [collapsed]);
  useEffect(() => {
    if (!mobileNavigationOpen) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onMobileNavigationChange(false);
    globalThis.addEventListener("keydown", onKey);
    drawerRef.current?.querySelector<HTMLButtonElement>("button.sidebar-close")?.focus();
    return () => globalThis.removeEventListener("keydown", onKey);
  }, [mobileNavigationOpen, onMobileNavigationChange]);
  useEffect(() => {
    const active = navRef.current?.querySelector<HTMLElement>(".nav-item-active");
    if (active && typeof active.scrollIntoView === "function")
      active.scrollIntoView({ inline: "nearest", block: "nearest" });
  }, [route.section]);

  const detailId = routeDetailId(route);
  const heading = detailId
    ? "compareIds" in route
      ? "Compare runs"
      : (DETAIL_TITLES[route.section] ?? "Workload detail")
    : SECTION_TITLES[route.section];
  const connected = health?.status === "ok";
  const healthDetail = live
    ? "Live -- updating as changes commit"
    : health
      ? `${health.service} reported ${health.status}`
      : "Awaiting health response";
  const initials =
    identity?.displayName
      .split(/\s+/)
      .slice(0, 2)
      .map((p) => p[0]?.toUpperCase())
      .join("") || "ME";
  const profileBody = (
    <>
      <span className="avatar" aria-hidden="true">
        {initials}
      </span>
      <span className="rail-label">
        <strong>{identity?.displayName ?? (onLogout ? "Authenticated user" : "Unauthenticated")}</strong>
        <small>{identity?.detail ?? (onLogout ? "OIDC session" : "No identity")}</small>
      </span>
    </>
  );

  return (
    <div
      className={U.cx("app-shell", assistantOpen && Boolean(assistantDock) && "app-shell-docked")}
      style={assistantWidth ? ({ "--dock-width": `${assistantWidth}px` } as CSSProperties) : undefined}
    >
      {mobileNavigationOpen &&
        U.rb(null, () => onMobileNavigationChange(false), "drawer-scrim", { aria: "Close navigation" })}
      <aside
        className={U.cx("sidebar", mobileNavigationOpen && "sidebar-open", collapsed && "sidebar-collapsed")}
        ref={drawerRef}
        aria-label="Primary navigation"
      >
        <div className="brand-row">
          <span className="brand-mark" aria-hidden="true">
            <Ic.Boxes size={13} strokeWidth={2} />
          </span>
          <span className="brand-name rail-label">Eyvan</span>
          <button
            className="icon-button rail-toggle"
            type="button"
            aria-label={collapsed ? "Expand navigation" : "Collapse navigation"}
            aria-pressed={collapsed}
            title={collapsed ? "Expand navigation" : "Collapse navigation"}
            onClick={() => setCollapsed((c) => !c)}
          >
            <Ic.PanelLeft size={15} strokeWidth={1.6} />
          </button>
          {U.btn(null, () => onMobileNavigationChange(false), {
            v: "i",
            cls: "sidebar-close",
            icon: Ic.X,
            size: 16,
            tip: "Close navigation",
          })}
        </div>

        <div className="environment-switcher">
          <span
            className={U.cx("environment-dot", identity?.mode === "demo" && "environment-dot-demo")}
            aria-hidden="true"
          />
          <label>
            <small>Project scope</small>
            <select
              aria-label="Project scope"
              title={selectedScope ? scopeLabel(selectedScope) : "Project scope"}
              value={selectedScope ? scopeKey(selectedScope) : ""}
              disabled={scopes.length < 2}
              onChange={(e) => {
                const scope = scopes.find((c) => scopeKey(c) === e.target.value);
                if (scope) onScopeChange(scope);
              }}
            >
              {!selectedScope && <option value="">Authority pending</option>}
              {scopes.map((s) => (
                <option key={scopeKey(s)} value={scopeKey(s)}>
                  {scopeLabel(s)}
                  {!s.enabled ? " (disabled - history only)" : ""}
                </option>
              ))}
            </select>
          </label>
        </div>

        <nav className="sidebar-nav" ref={navRef}>
          <span className="nav-label">Control plane</span>
          {NAVIGATION.filter(([s]) => sectionAvailability[s] !== false).map(([section, label, Icon]) => {
            const count = counts?.[section],
              active = route.section === section;
            return (
              <button
                key={section}
                className={U.cx("nav-item", active && "nav-item-active")}
                type="button"
                title={label}
                aria-current={active ? "page" : undefined}
                onClick={() => {
                  onNavigate(section);
                  onMobileNavigationChange(false);
                }}
              >
                <Icon size={15} strokeWidth={1.7} aria-hidden="true" />
                <span className="rail-label">{label}</span>
                {count !== undefined && (
                  <span className={U.cx("nav-count rail-label", count === 0 && "nav-count-zero")} aria-hidden="true">
                    {count}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <div className="system-health" title={healthDetail}>
            <span className={U.cx("health-indicator", !connected && "health-indicator-pending")} aria-hidden="true" />
            <span className="rail-label">
              <strong>
                {connected
                  ? "Control plane connected"
                  : health?.status === "demo"
                    ? "Demo mode"
                    : "Checking control plane"}
              </strong>
              <small>{healthDetail}</small>
            </span>
          </div>
          {onLogout ? (
            U.rb(profileBody, onLogout, "profile-button", {
              iconR: Ic.LogOut,
              size: 14,
              aria: `Sign out ${identity?.displayName ?? "current user"}`,
              title: `${identity?.displayName ?? "Authenticated user"} — Sign out`,
            })
          ) : (
            <div
              className="profile-button profile-static"
              title={identity ? `${identity.displayName} (${identity.detail})` : "Unauthenticated"}
            >
              {profileBody}
            </div>
          )}
        </div>
      </aside>

      <div className={U.cx("main-column", collapsed && "main-collapsed")}>
        <header className="topbar">
          {U.btn(null, () => onMobileNavigationChange(true), {
            v: "i",
            cls: "mobile-menu",
            icon: Ic.Menu,
            size: 18,
            tip: "Open navigation",
          })}
          <nav className="page-title" aria-label="Breadcrumb">
            <h1>{heading}</h1>
            {detailId && (
              <>
                <Ic.ChevronRight size={13} strokeWidth={1.7} aria-hidden="true" />
                <span className="crumb-target" title={detailId}>
                  {detailId}
                </span>
              </>
            )}
          </nav>
          <div className="topbar-actions">
            {U.btn(null, () => setTheme((v) => (v === "dark" ? "light" : "dark")), {
              v: "i",
              icon: theme === "dark" ? Ic.Sun : Ic.Moon,
              size: 14,
              aria: "Toggle theme",
              pressed: theme === "light",
              title: theme === "dark" ? "Switch to light theme" : "Switch to dark theme",
            })}
            {onToggleAssistant && (
              <button
                id="assistant-dock-toggle"
                className={U.cx("button button-secondary dock-toggle", assistantOpen && "dock-toggle-active")}
                type="button"
                aria-label="Assistant"
                aria-pressed={assistantOpen}
                aria-controls="assistant-dock"
                aria-keyshortcuts="Control+J Meta+J"
                title="Assistant (Ctrl/⌘+J)"
                onClick={onToggleAssistant}
              >
                {U.ico(Ic.Sparkles, 14)}
                <span className="button-label">Assistant</span>
              </button>
            )}
            {onRefresh &&
              U.btn(<span className="button-label">Refresh</span>, onRefresh, {
                icon: Ic.RefreshCw,
                size: 14,
                aria: "Refresh",
                title: "Refresh dashboard",
              })}
            {identity?.capabilities.submitWorkloads && (
              <button
                className="button button-primary"
                type="button"
                aria-label="Submit workload"
                title="Submit workload"
                onClick={onSubmit}
              >
                <Ic.Plus size={14} strokeWidth={2} aria-hidden="true" />
                <span className="button-label">Submit workload</span>
              </button>
            )}
          </div>
        </header>
        <main className="page-content">{children}</main>
      </div>
      {assistantDock}
    </div>
  );
}
