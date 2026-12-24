// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { LucideIcon } from "lucide-react";
import type { ReactNode } from "react";

import "../styles/governance.css";
import { empty } from "./ui";

/** An empty state that carries the one action that fills it. */
export const EmptyWithAction = (p: { title: string; detail: string; icon?: LucideIcon; children?: ReactNode }) => (
  <div className="empty-with-action">
    {empty(p.title, p.detail, p.icon)}
    {p.children}
  </div>
);
