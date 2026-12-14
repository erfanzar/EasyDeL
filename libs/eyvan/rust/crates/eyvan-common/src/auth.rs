// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Constant-time bearer credential verification, SHA-256 hex encoding, and token helpers.

use axum::http::header::AUTHORIZATION;
use axum::http::HeaderMap;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

/// Format bytes as lowercase hexadecimal without `fmt::Write` overhead.
pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Compute raw 32-byte SHA-256 digest over `bytes` without allocating.
#[inline]
pub fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// Compute lowercase hex SHA-256 over `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex_encode(&sha256_bytes(bytes))
}

/// Decode a 64-char ASCII hex SHA-256 string (case-insensitive) into 32 raw bytes.
pub fn decode_sha256_hex(hex: &str) -> Option<[u8; 32]> {
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let nibble = |b: u8| -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    };
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (nibble(bytes[i * 2])? << 4) | nibble(bytes[i * 2 + 1])?;
    }
    Some(out)
}

/// Constant-time comparison of two byte slices (length mismatch returns `false`).
#[inline]
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && bool::from(a.ct_eq(b))
}

/// Validate lowercase 64-char SHA-256 hex digest.
pub fn is_lowercase_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Constant-time bearer credential checker operating on raw HTTP header bytes
/// so non-ASCII caller headers always yield `false` (HTTP 401) rather than 500.
#[derive(Clone)]
pub struct BearerAuthenticator {
    expected_header: Vec<u8>,
    expected_header_hash: [u8; 32],
    expected_token_hash: [u8; 32],
}

impl BearerAuthenticator {
    pub fn new(secret: &str) -> Result<Self, String> {
        if secret.trim().is_empty() {
            return Err("bearer secret must be non-empty".to_string());
        }
        let expected_header = format!("Bearer {secret}").into_bytes();
        let expected_header_hash: [u8; 32] = Sha256::digest(&expected_header).into();
        let expected_token_hash: [u8; 32] = Sha256::digest(secret.as_bytes()).into();
        Ok(Self {
            expected_header,
            expected_header_hash,
            expected_token_hash,
        })
    }

    /// Strict raw-byte comparison against `b"Bearer <secret>"`.
    pub fn verify_bytes(&self, presented: &[u8]) -> bool {
        let presented_hash: [u8; 32] = Sha256::digest(presented).into();
        let hash_match = bool::from(presented_hash.ct_eq(&self.expected_header_hash));
        let raw_match = bool::from(presented.ct_eq(&self.expected_header));
        hash_match && raw_match
    }

    /// Verify strict `Authorization: Bearer <secret>` header bytes.
    pub fn verify_headers(&self, headers: &HeaderMap) -> bool {
        headers
            .get(AUTHORIZATION)
            .is_some_and(|v| self.verify_bytes(v.as_bytes()))
    }

    /// Verify case-insensitive `Bearer <token>` header using constant-time SHA-256 comparison.
    pub fn verify_bearer_header_ci(&self, headers: &HeaderMap) -> bool {
        let supplied_header = headers
            .get(AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let (scheme, supplied) = supplied_header.split_once(' ').unwrap_or(("", ""));
        let supplied_hash: [u8; 32] = Sha256::digest(supplied.as_bytes()).into();
        let valid_token = bool::from(supplied_hash.ct_eq(&self.expected_token_hash));
        scheme.eq_ignore_ascii_case("bearer") && valid_token
    }
}

/// Extract a presented API key from `Authorization: Bearer ...` or `x-api-key` without allocating.
pub fn extract_presented_api_key(headers: &HeaderMap) -> Option<&str> {
    if let Some(auth_str) = headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        let trimmed = auth_str.trim();
        if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("bearer ") {
            let token = trimmed[7..].trim();
            if !token.is_empty() {
                return Some(token);
            }
        }
    }
    headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn bearer_strict_and_ci_checks() {
        assert!(BearerAuthenticator::new("").is_err());
        assert!(BearerAuthenticator::new("   ").is_err());
        let auth = BearerAuthenticator::new("synthetic-worker-secret").unwrap();

        let mut ok = HeaderMap::new();
        ok.insert(
            AUTHORIZATION,
            HeaderValue::from_static("Bearer synthetic-worker-secret"),
        );
        assert!(auth.verify_headers(&ok));
        assert!(auth.verify_bearer_header_ci(&ok));

        let mut lower = HeaderMap::new();
        lower.insert(
            AUTHORIZATION,
            HeaderValue::from_static("bearer synthetic-worker-secret"),
        );
        assert!(!auth.verify_headers(&lower));
        assert!(auth.verify_bearer_header_ci(&lower));

        let mut latin1 = HeaderMap::new();
        latin1.insert(
            AUTHORIZATION,
            HeaderValue::from_bytes(b"Bearer w\xf6rker-secret").unwrap(),
        );
        assert!(!auth.verify_headers(&latin1));
        assert!(!auth.verify_bearer_header_ci(&latin1));
        assert!(!auth.verify_headers(&HeaderMap::new()));
    }

    #[test]
    fn extracts_bearer_or_x_api_key() {
        let mut h = HeaderMap::new();
        h.insert("x-api-key", HeaderValue::from_static("  synth-key  "));
        assert_eq!(extract_presented_api_key(&h), Some("synth-key"));
        h.insert(AUTHORIZATION, HeaderValue::from_static("BEARER tok-123"));
        assert_eq!(extract_presented_api_key(&h), Some("tok-123"));
    }
}
