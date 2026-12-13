// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { EasyDeLSubmitStudio } from "./EasyDeLSubmitStudio";
import { SubmitWorkloadModalCore, type SubmitWorkloadModalProps } from "./SubmitWorkloadModalCore";

export type { EasyDeLSubmitBridge, EditingWorkflowContext, SubmitWorkloadModalProps } from "./SubmitWorkloadModalCore";

export function SubmitWorkloadModal(props: SubmitWorkloadModalProps) {
  return <SubmitWorkloadModalCore {...props} StudioComponent={EasyDeLSubmitStudio} />;
}
