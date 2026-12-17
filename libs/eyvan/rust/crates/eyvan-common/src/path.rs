// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Shared path expansion and multi-layer percent-decoded traversal validation.

use std::path::PathBuf;

use percent_encoding::percent_decode_str;

/// Expand a leading `~` or `~/` using `HOME`.
pub fn expand_tilde(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    } else if path == "~" {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home);
        }
    }
    PathBuf::from(path)
}

/// Reject `..` path traversal across every scheme, including single- and
/// multi-encoded forms (`%2e%2e`, `%252e%252e`, `%2f`, `%5c`) and NUL bytes.
pub fn contains_parent_traversal(location: &str) -> bool {
    let mut current = location
        .split(['?', '#'])
        .next()
        .unwrap_or(location)
        .to_string();
    for _ in 0..4 {
        if current.contains('\0') {
            return true;
        }
        if current.split(['/', '\\']).any(|seg| seg == "..") {
            return true;
        }
        let decoded = percent_decode_str(&current)
            .decode_utf8_lossy()
            .into_owned();
        if decoded == current {
            break;
        }
        current = decoded;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_encoded_parent_traversal() {
        assert!(contains_parent_traversal("/a/../b"));
        assert!(contains_parent_traversal(
            "https://example.com/%2e%2e/secret"
        ));
        assert!(contains_parent_traversal(
            "https://example.com/%252e%252e/secret"
        ));
        assert!(contains_parent_traversal("https://example.com/a%5c..%5cb"));
        assert!(!contains_parent_traversal("https://example.com/a/b?q=.."));
    }
}
