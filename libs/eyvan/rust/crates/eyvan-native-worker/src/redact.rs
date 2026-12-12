// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Redaction of Eyvan secret capability tokens and explicit secret values.
//!
//! Mirrors `eyvan.secrets.redact_secret_material`: matches
//! `(?<![A-Za-z0-9_-])eyvs1\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+(?![A-Za-z0-9_-])`
//! and replaces every occurrence with `<redacted secret>`.

pub const SECRET_REDACTION: &str = "<redacted secret>";

fn is_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

/// Remove Eyvan secret capability tokens (`eyvs1.<a.b>`) from `value`.
pub fn redact_secret_material(value: &str) -> String {
    redact_secret_material_with(value, &[])
}

/// Remove Eyvan secret capability tokens and any explicit secret values from `value`.
pub fn redact_secret_material_with(value: &str, secrets: &[&str]) -> String {
    let bytes = value.as_bytes();
    let mut out = String::with_capacity(value.len());
    let mut i = 0usize;
    let prefix = b"eyvs1.";

    while i < bytes.len() {
        let boundary_ok = i == 0 || !is_token_char(bytes[i - 1]);
        if boundary_ok && bytes[i..].starts_with(prefix) {
            let seg1_start = i + prefix.len();
            let mut j = seg1_start;
            while j < bytes.len() && is_token_char(bytes[j]) {
                j += 1;
            }
            if j > seg1_start && j < bytes.len() && bytes[j] == b'.' {
                let seg2_start = j + 1;
                let mut k = seg2_start;
                while k < bytes.len() && is_token_char(bytes[k]) {
                    k += 1;
                }
                let end_ok = k == bytes.len() || !is_token_char(bytes[k]);
                if k > seg2_start && end_ok {
                    out.push_str(SECRET_REDACTION);
                    i = k;
                    continue;
                }
            }
        }
        // Advance one UTF-8 scalar cleanly.
        let ch = value[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    if !secrets.is_empty() {
        let mut unique: Vec<&str> = secrets.iter().copied().filter(|s| !s.is_empty()).collect();
        unique.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        unique.dedup();
        for secret in unique {
            out = out.replace(secret, SECRET_REDACTION);
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_capability_tokens_with_exact_boundaries() {
        let input = "token=eyvs1.abc_123.def-456 ok";
        assert_eq!(redact_secret_material(input), "token=<redacted secret> ok");

        // Preceded by token char -> not matched (mirrors negative lookbehind)
        let prefixed = "xeyvs1.abc.def";
        assert_eq!(redact_secret_material(prefixed), prefixed);

        // Missing second segment -> not matched
        let incomplete = "eyvs1.onlyone";
        assert_eq!(redact_secret_material(incomplete), incomplete);
    }

    #[test]
    fn redacts_explicit_secrets_longest_first() {
        let out = redact_secret_material_with("val=foobar and foo", &["foo", "foobar"]);
        assert_eq!(out, "val=<redacted secret> and <redacted secret>");
    }
}
