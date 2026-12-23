// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { SelectOpt } from "../components/ui";

/** What each role may do, following `_ROLE_PERMISSIONS` in eyvan/server/service/authz.py. */
const ROLES: ReadonlyArray<readonly [id: string, name: string, can: string]> = [
  ["project_viewer", "Viewer", "read only"],
  ["project_submitter", "Submitter", "submit jobs, but not browse the project"],
  ["project_operator", "Operator", "read, submit, and cancel or retry jobs"],
  ["project_admin", "Project admin", "operator, plus budgets, policies, webhooks and roles"],
  ["org_admin", "Organization admin", "project admin in every project, plus the organization's own machines"],
  ["fleet_admin", "Fleet admin", "full control of every organization, user and machine"],
];

export const DEFAULT_ROLE = "project_viewer";
export const ROLE_OPTIONS: readonly SelectOpt[] = ROLES.map(([id, name, can]) => [id, `${name}: ${can}`] as const);

/** The plain name of a role; a role this build does not know keeps its raw name. */
export const roleName = (role: string): string => ROLES.find(([id]) => id === role)?.[1] ?? role;
export const isProjectRole = (role: string): boolean => role.startsWith("project_");
