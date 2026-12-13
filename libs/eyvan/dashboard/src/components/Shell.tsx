// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  Activity,
  Boxes,
  ChartNoAxesCombined,
  ChevronRight,
  CircleDollarSign,
  ClipboardList,
  FlaskConical,
  Gauge,
  LayoutDashboard,
  LogOut,
  Menu,
  Moon,
  PanelLeft,
  Plus,
  Radio,
  Receipt,
  RefreshCw,
  ServerCog,
  Settings,
  Sparkles,
  Sun,
  Target,
  Trophy,
  Workflow,
  X,
} from "lucide-react";
import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";

import type { AuthIdentity } from "../auth/oidc";
import type { Route, Section, SectionAvailability } from "../routing";
import type { ControlPlaneHealth, EffectiveProjectScope } from "../types";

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

const NAVIGATION: Array<{ section: Section; label: string; icon: typeof LayoutDashboard }> = [
  { section: "overview", label: "Overview", icon: LayoutDashboard },
  { section: "workloads", label: "Workloads", icon: ClipboardList },
  { section: "workflows", label: "Workflows", icon: Workflow },
  { section: "inference", label: "Inference", icon: Radio },
  { section: "evaluations", label: "Evaluations", icon: Target },
  { section: "runs", label: "Runs", icon: ChartNoAxesCombined },
  { section: "experiments", label: "Experiments", icon: Trophy },
  { section: "research", label: "Research", icon: FlaskConical },
  { section: "fleet", label: "Fleet", icon: ServerCog },
  { section: "capacity", label: "Quota & capacity", icon: Gauge },
  { section: "billing", label: "Billing", icon: Receipt },
  { section: "budgets", label: "Budgets & policies", icon: CircleDollarSign },
  { section: "audit", label: "Audit events", icon: Activity },
  { section: "settings", label: "Settings", icon: Settings },
];

const SECTION_TITLES: Record<Section, string> = {
  overview: "Operations overview",
  workloads: "Workloads",
  workflows: "Workflows",
  inference: "Inference",
  evaluations: "Evaluations",
  runs: "Runs",
  experiments: "Experiments",
  research: "Research",
  fleet: "Fleet",
  capacity: "Quota & capacity",
  billing: "Billing",
  budgets: "Budgets & policies",
  audit: "Audit events",
  assistant: "Assistant",
  settings: "Settings",
};

const DETAIL_TITLES: Partial<Record<Section, string>> = {
  runs: "Run detail",
  workflows: "Workflow",
  experiments: "Experiment",
  research: "Research plan",
};

function readStorage(key: string): string | null {
  try {
    return globalThis.localStorage?.getItem(key) ?? null;
  } catch {
    return null;
  }
}

function writeStorage(key: string, value: string): void {
  try {
    globalThis.localStorage?.setItem(key, value);
  } catch {
    // Ignore storage errors in private mode.
  }
}

function scopeKey(scope: EffectiveProjectScope): string {
  return JSON.stringify([scope.orgId, scope.projectId]);
}

function scopeLabel(scope: EffectiveProjectScope): string {
  return scope.displayName || `${scope.orgId}/${scope.projectId}`;
}

function routeDetailId(route: Route): string | undefined {
  if ("workloadId" in route) return route.workloadId;
  if ("workflowId" in route) return route.workflowId;
  if ("compareIds" in route) return `${route.compareIds.length} runs`;
  if ("runId" in route) return route.runId;
  if ("experimentId" in route) return route.experimentId;
  if ("planId" in route) return route.planId;
  return undefined;
}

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
  const drawerRef = useRef<HTMLElement>(null);
  const navRef = useRef<HTMLElement>(null);
  const [collapsed, setCollapsed] = useState(() => readStorage(RAIL_STORAGE_KEY) === "1");
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    const saved = readStorage(THEME_STORAGE_KEY);
    if (saved === "light" || saved === "dark") return saved;
    return typeof document !== "undefined" && document.documentElement.dataset.theme === "light" ? "light" : "dark";
  });

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    writeStorage(THEME_STORAGE_KEY, theme);
    const metaTheme = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');
    if (metaTheme) metaTheme.content = theme === "light" ? "#f7f8fa" : "#06070b";
  }, [theme]);

  useEffect(() => writeStorage(RAIL_STORAGE_KEY, collapsed ? "1" : "0"), [collapsed]);

  useEffect(() => {
    if (!mobileNavigationOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onMobileNavigationChange(false);
    };
    globalThis.addEventListener("keydown", onKeyDown);
    drawerRef.current?.querySelector<HTMLButtonElement>("button.sidebar-close")?.focus();
    return () => globalThis.removeEventListener("keydown", onKeyDown);
  }, [mobileNavigationOpen, onMobileNavigationChange]);

  useEffect(() => {
    const activeItem = navRef.current?.querySelector<HTMLElement>(".nav-item-active");
    if (activeItem && typeof activeItem.scrollIntoView === "function") {
      activeItem.scrollIntoView({ inline: "nearest", block: "nearest" });
    }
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
      .map((part) => part[0]?.toUpperCase())
      .join("") || "ME";
  const shellStyle = assistantWidth ? ({ "--dock-width": `${assistantWidth}px` } as CSSProperties) : undefined;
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
    <div className={`app-shell ${assistantOpen && assistantDock ? "app-shell-docked" : ""}`} style={shellStyle}>
      {mobileNavigationOpen && (
        <button
          className="drawer-scrim"
          type="button"
          aria-label="Close navigation"
          onClick={() => onMobileNavigationChange(false)}
        />
      )}
      <aside
        className={`sidebar ${mobileNavigationOpen ? "sidebar-open" : ""} ${collapsed ? "sidebar-collapsed" : ""}`}
        ref={drawerRef}
        aria-label="Primary navigation"
      >
        <div className="brand-row">
          <span className="brand-mark" aria-hidden="true">
            <Boxes size={13} strokeWidth={2} />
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
            <PanelLeft size={15} strokeWidth={1.6} />
          </button>
          <button
            className="icon-button sidebar-close"
            type="button"
            aria-label="Close navigation"
            title="Close navigation"
            onClick={() => onMobileNavigationChange(false)}
          >
            <X size={16} />
          </button>
        </div>

        <div className="environment-switcher">
          <span
            className={`environment-dot ${identity?.mode === "demo" ? "environment-dot-demo" : ""}`}
            aria-hidden="true"
          />
          <label>
            <small>Project scope</small>
            <select
              aria-label="Project scope"
              title={selectedScope ? scopeLabel(selectedScope) : "Project scope"}
              value={selectedScope ? scopeKey(selectedScope) : ""}
              disabled={scopes.length < 2}
              onChange={(event) => {
                const scope = scopes.find((candidate) => scopeKey(candidate) === event.target.value);
                if (scope) onScopeChange(scope);
              }}
            >
              {!selectedScope && <option value="">Authority pending</option>}
              {scopes.map((scope) => {
                const key = scopeKey(scope);
                return (
                  <option key={key} value={key}>
                    {scopeLabel(scope)}
                    {!scope.enabled ? " (disabled - history only)" : ""}
                  </option>
                );
              })}
            </select>
          </label>
        </div>

        <nav className="sidebar-nav" ref={navRef}>
          <span className="nav-label">Control plane</span>
          {NAVIGATION.filter(({ section }) => sectionAvailability[section] !== false).map(
            ({ section, label, icon: Icon }) => {
              const count = counts?.[section];
              const active = route.section === section;
              return (
                <button
                  key={section}
                  className={`nav-item ${active ? "nav-item-active" : ""}`}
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
                    <span className={`nav-count rail-label${count === 0 ? " nav-count-zero" : ""}`} aria-hidden="true">
                      {count}
                    </span>
                  )}
                </button>
              );
            },
          )}
        </nav>

        <div className="sidebar-footer">
          <div className="system-health" title={healthDetail}>
            <span className={`health-indicator ${connected ? "" : "health-indicator-pending"}`} aria-hidden="true" />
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
            <button
              className="profile-button"
              type="button"
              aria-label={`Sign out ${identity?.displayName ?? "current user"}`}
              title={`${identity?.displayName ?? "Authenticated user"} — Sign out`}
              onClick={onLogout}
            >
              {profileBody}
              <LogOut size={14} aria-hidden="true" />
            </button>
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

      <div className={`main-column ${collapsed ? "main-collapsed" : ""}`}>
        <header className="topbar">
          <button
            className="icon-button mobile-menu"
            type="button"
            aria-label="Open navigation"
            title="Open navigation"
            onClick={() => onMobileNavigationChange(true)}
          >
            <Menu size={18} />
          </button>
          <nav className="page-title" aria-label="Breadcrumb">
            <h1>{heading}</h1>
            {detailId && (
              <>
                <ChevronRight size={13} strokeWidth={1.7} aria-hidden="true" />
                <span className="crumb-target" title={detailId}>
                  {detailId}
                </span>
              </>
            )}
          </nav>
          <div className="topbar-actions">
            <button
              className="icon-button"
              type="button"
              aria-label="Toggle theme"
              aria-pressed={theme === "light"}
              title={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
              onClick={() => setTheme((v) => (v === "dark" ? "light" : "dark"))}
            >
              {theme === "dark" ? <Sun size={14} aria-hidden="true" /> : <Moon size={14} aria-hidden="true" />}
            </button>
            {onToggleAssistant && (
              <button
                id="assistant-dock-toggle"
                className={`button button-secondary dock-toggle ${assistantOpen ? "dock-toggle-active" : ""}`}
                type="button"
                aria-label="Assistant"
                aria-pressed={assistantOpen}
                aria-controls="assistant-dock"
                aria-keyshortcuts="Control+J Meta+J"
                title="Assistant (Ctrl/⌘+J)"
                onClick={onToggleAssistant}
              >
                <Sparkles size={14} aria-hidden="true" />
                <span className="button-label">Assistant</span>
              </button>
            )}
            {onRefresh && (
              <button
                className="button button-secondary"
                type="button"
                aria-label="Refresh"
                title="Refresh dashboard"
                onClick={onRefresh}
              >
                <RefreshCw size={14} aria-hidden="true" />
                <span className="button-label">Refresh</span>
              </button>
            )}
            {identity?.capabilities.submitWorkloads && (
              <button
                className="button button-primary"
                type="button"
                aria-label="Submit workload"
                title="Submit workload"
                onClick={onSubmit}
              >
                <Plus size={14} strokeWidth={2} aria-hidden="true" />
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
