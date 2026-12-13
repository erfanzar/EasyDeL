// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Static Rust host execution daemon for Eyvan native TPU/GPU/CPU worker nodes.

pub use eyvan_common::{auth, redact};

pub mod executor;
pub mod interruption_watcher;
pub mod local_process;
pub mod log_records;
pub mod models;
pub mod server;
pub mod stage_executor;
pub mod systemd_transient;
