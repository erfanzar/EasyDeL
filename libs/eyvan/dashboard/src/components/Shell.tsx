// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";

import type { AuthIdentity } from "../auth/oidc";
import type { Route, Section, SectionAvailability } from "../routing";
import type { ControlPlaneFault, ControlPlaneHealth, EffectiveProjectScope } from "../types";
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
  /** Problems per section, never totals: a badge means something there needs a person. */
  counts?: Partial<Record<Section, number>>;
  sectionAvailability: SectionAvailability;
  health?: ControlPlaneHealth;
  fault?: ControlPlaneFault;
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

const NAVIGATION: ReadonlyArray<{
  group: string;
  links: ReadonlyArray<readonly [Section, string, Ic.LucideIcon]>;
}> = [
  {
    group: "Workspace",
    links: [
      ["overview", "Overview", Ic.LayoutDashboard],
      ["workloads", "Workloads", Ic.ClipboardList],
      ["workflows", "Workflows", Ic.Workflow],
      ["inference", "Inference", Ic.Radio],
      ["evaluations", "Evaluations", Ic.Target],
    ],
  },
  {
    group: "Analysis",
    links: [
      ["runs", "Runs", Ic.ChartNoAxesCombined],
      ["experiments", "Experiments", Ic.Trophy],
      ["research", "Research plans", Ic.FlaskConical],
    ],
  },
  {
    group: "Infrastructure",
    links: [
      ["fleet", "Fleet", Ic.ServerCog],
      ["capacity", "Quota & capacity", Ic.Gauge],
    ],
  },
  {
    group: "Administration",
    links: [
      ["billing", "Billing", Ic.Receipt],
      ["budgets", "Budgets & policies", Ic.CircleDollarSign],
      ["audit", "Audit events", Ic.Activity],
      ["team", "Team", Ic.Users],
      ["settings", "Settings", Ic.Settings],
    ],
  },
];
const SECTION_TITLES: Record<Section, string> = {
  ...Object.fromEntries(NAVIGATION.flatMap(({ links }) => links.map(([s, l]) => [s, l]))),
  assistant: "Assistant",
} as Record<Section, string>;
const DETAIL_TITLES: Partial<Record<Section, string>> = {
  inference: "Inference deployment",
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
function connectionState(health?: ControlPlaneHealth, fault?: ControlPlaneFault, live?: boolean) {
  if (fault === "unreachable")
    return {
      label: "Can't reach control plane",
      detail: "The last refresh got no answer",
      dot: "health-indicator-down",
    };
  if (fault === "degraded")
    return {
      label: "Degraded",
      detail: "The control plane answered the last refresh with an error",
      dot: "health-indicator-pending",
    };
  if (!health) return { label: "Connecting", detail: "Awaiting health response", dot: "health-indicator-pending" };
  if (health.status === "demo")
    return { label: "Demo mode", detail: "Showing sample data", dot: "health-indicator-pending" };
  if (health.status !== "ok")
    return {
      label: "Degraded",
      detail: `${health.service} reported ${health.status}`,
      dot: "health-indicator-pending",
    };
  return { label: "Connected", detail: live ? "Live updates enabled" : "Refreshes every 30 seconds", dot: undefined };
}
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
            : "deploymentId" in r
              ? r.deploymentId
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
  fault,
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
    if (meta) meta.content = theme === "light" ? "#f3f4f6" : "#181c22";
  }, [theme]);
  useEffect(() => void storage(RAIL_STORAGE_KEY, collapsed ? "1" : "0"), [collapsed]);
  useEffect(() => {
    if (!mobileNavigationOpen) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onMobileNavigationChange(false);
    const desktop = globalThis.matchMedia?.("(min-width: 901px)");
    const close = () => onMobileNavigationChange(false);
    desktop?.addEventListener("change", close);
    globalThis.addEventListener("keydown", onKey);
    drawerRef.current?.querySelector<HTMLButtonElement>("button.sidebar-close")?.focus();
    return () => {
      globalThis.removeEventListener("keydown", onKey);
      desktop?.removeEventListener("change", close);
    };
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
  const connection = connectionState(health, fault, live);
  const initials =
    identity?.displayName
      .split(/\s+/)
      .slice(0, 2)
      .map((p) => p[0]?.toUpperCase())
      .join("") || "ME";
  const pageHasTitle =
    !detailId &&
    [
      "overview",
      "workloads",
      "workflows",
      "inference",
      "evaluations",
      "runs",
      "experiments",
      "research",
      "audit",
    ].includes(route.section);
  const projectSwitcher = (
    <div className="environment-switcher">
      <label>
        <Ic.FolderClosed size={17} aria-hidden="true" />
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
  );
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
            <Ic.Boxes size={26} strokeWidth={1.7} />
          </span>
          <span className="brand-name rail-label">Eyvan</span>
          {U.btn(null, () => setCollapsed((c) => !c), {
            v: "i",
            cls: "rail-toggle",
            icon: Ic.PanelLeft,
            size: 15,
            pressed: collapsed,
            tip: collapsed ? "Expand navigation" : "Collapse navigation",
          })}
          {U.btn(null, () => onMobileNavigationChange(false), {
            v: "i",
            cls: "sidebar-close",
            icon: Ic.X,
            size: 16,
            tip: "Close navigation",
          })}
        </div>

        {mobileNavigationOpen && projectSwitcher}
        <nav className="sidebar-nav" ref={navRef}>
          {NAVIGATION.map(({ group, links }) => {
            const visible = links.filter(([s]) => sectionAvailability[s] !== false);
            return visible.length ? (
              <div key={group} role="group" aria-label={group}>
                <span className="nav-label">{group}</span>
                {visible.map(([section, label, Icon]) => {
                  const count = counts?.[section] ?? 0,
                    active = route.section === section;
                  return (
                    <button
                      key={section}
                      className={U.cx("nav-item", active && "nav-item-active")}
                      type="button"
                      title={count > 0 ? `${label}: ${U.plural(count, "problem")}` : label}
                      aria-current={active ? "page" : undefined}
                      onClick={() => {
                        onNavigate(section);
                        onMobileNavigationChange(false);
                      }}
                    >
                      <Icon size={17} strokeWidth={1.7} aria-hidden="true" />
                      <span className="rail-label">{label}</span>
                      {count > 0 && (
                        <span className="nav-count rail-label" aria-hidden="true">
                          {count}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            ) : null;
          })}
        </nav>

        <div className="sidebar-footer">
          <div className="system-health" title={connection.detail}>
            <span className={U.cx("health-indicator", connection.dot)} aria-hidden="true" />
            <span className="rail-label">
              <strong>{connection.label}</strong>
            </span>
          </div>
          {onLogout ? (
            U.rb(profileBody, onLogout, "profile-button", {
              iconR: Ic.LogOut,
              size: 16,
              aria: `Sign out ${identity?.displayName ?? "current user"}`,
              title: `${identity?.displayName ?? "Authenticated user"} - Sign out`,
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

      <div inert={mobileNavigationOpen} className={U.cx("main-column", collapsed && "main-collapsed")}>
        <header className="topbar">
          {U.btn(null, () => onMobileNavigationChange(true), {
            v: "i",
            cls: "mobile-menu",
            icon: Ic.Menu,
            size: 18,
            tip: "Open navigation",
          })}
          <nav className="page-title" aria-label="Breadcrumb">
            {!mobileNavigationOpen && projectSwitcher}
            {detailId && <h1>{heading}</h1>}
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
              size: 16,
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
                {U.ico(Ic.Sparkles, 16)}
                <span className="button-label">Assistant</span>
              </button>
            )}
            {onRefresh &&
              U.btn(<span className="button-label">Refresh</span>, onRefresh, {
                icon: Ic.RefreshCw,
                size: 16,
                aria: "Refresh",
                title: "Refresh dashboard",
              })}
            {identity?.capabilities.submitWorkloads &&
              !(pageHasTitle && route.section === "workloads") &&
              U.btn(<span className="button-label">Submit workload</span>, onSubmit, {
                icon: Ic.Plus,
                size: 16,
                tip: "Submit workload",
                cls: "submit-workload",
              })}
          </div>
        </header>
        <main className="page-content">
          {!detailId && !pageHasTitle && <U.PageHeading title={heading} />}
          {children}
        </main>
      </div>
      {assistantDock}
    </div>
  );
}
