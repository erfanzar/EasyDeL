// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Shared auth, redaction, bounded HTTP/metadata, path, and signal primitives
//! used across `eyvan-gateway`, `eyvan-tracker`, and `eyvan-native-worker`.

pub mod auth;
pub mod http;
pub mod path;
pub mod redact;
pub mod signal;
