// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { EasyDeLWorkflowMode, WorkflowRecord } from "../../types";

export const WORKFLOW_MODES: ReadonlyArray<readonly [EasyDeLWorkflowMode, string]> = [
  ["sft", "SFT"],
  ["preference", "Preference"],
  ["online_rl", "Online RL"],
  ["agent_flow", "AgentFlow"],
  ["distillation", "Distillation"],
  ["reward", "Reward"],
  ["eval", "Evaluation"],
  ["serve", "Serve"],
  ["custom", "Custom"],
];

export const workflowModeLabel = (mode: EasyDeLWorkflowMode): string =>
  WORKFLOW_MODES.find(([id]) => id === mode)?.[1] ?? mode;

/** What a workflow does, naming the trainer only when it says more than the mode already does. */
export const workflowTypeLabel = ({ mode, trainer_type }: Pick<WorkflowRecord, "mode" | "trainer_type">): string =>
  trainer_type && trainer_type !== mode ? `${workflowModeLabel(mode)} (${trainer_type})` : workflowModeLabel(mode);
