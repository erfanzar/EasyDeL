// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Redaction of Eyvan secret capability tokens, explicit secret values, and URL userinfo.

use url::Url;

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

/// Strip `user:pass@` userinfo from a URL before logging or returning diagnostics.
pub fn redact_url_userinfo(raw: &str) -> String {
    let Ok(mut parsed) = Url::parse(raw) else {
        return redact_secret_material(raw);
    };
    if !parsed.username().is_empty() || parsed.password().is_some() {
        let _ = parsed.set_username("");
        let _ = parsed.set_password(None);
    }
    redact_secret_material(parsed.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_tokens_secrets_and_url_userinfo() {
        assert_eq!(
            redact_secret_material("token=eyvs1.abc_123.def-456 ok"),
            "token=<redacted secret> ok"
        );
        assert_eq!(redact_secret_material("xeyvs1.abc.def"), "xeyvs1.abc.def");
        assert_eq!(redact_secret_material("eyvs1.onlyone"), "eyvs1.onlyone");
        assert_eq!(
            redact_secret_material_with("val=foobar and foo", &["foo", "foobar"]),
            "val=<redacted secret> and <redacted secret>"
        );
        assert_eq!(
            redact_url_userinfo("https://user:pass@example.com/v1/test"),
            "https://example.com/v1/test"
        );
    }
}
