// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The `eyvancore._native` PyO3 extension module (`abi3-py311`).

use pyo3::prelude::*;

mod bridge;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    bridge::register(m)?;
    Ok(())
}
