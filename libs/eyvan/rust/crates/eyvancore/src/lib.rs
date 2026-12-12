// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `eyvancore`: optional native Rust scheduler accelerator for Eyvan.
//!
//! The pure-Rust modules ([`decimal`], [`sha256`], [`tpu_chips`], [`models`], [`scheduler`])
//! compile and test cleanly with `--no-default-features` without linking Python.
//! Enabling the `python` feature exposes the PyO3 extension module `eyvancore._native`,
//! which extracts scheduling snapshots once per pass and releases the GIL via `py.detach`.

pub mod decimal;
pub mod models;
pub mod scheduler;
pub mod sha256;
pub mod tpu_chips;

#[cfg(feature = "python")]
mod python;
