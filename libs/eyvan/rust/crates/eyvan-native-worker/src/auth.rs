// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Constant-time Bearer token verification for Eyvan native worker endpoints.

use axum::http::header::AUTHORIZATION;
use axum::http::HeaderMap;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

/// Constant-time bearer credential checker.
///
/// Operates directly on raw HTTP header bytes so caller-supplied non-ASCII
/// headers always answer `false` (HTTP 401) rather than failing UTF-8 decoding
/// with a 500 error.
#[derive(Clone)]
pub struct BearerAuthenticator {
    expected_header: Vec<u8>,
    expected_hash: [u8; 32],
}

impl BearerAuthenticator {
    pub fn new(secret: &str) -> Result<Self, String> {
        if secret.trim().is_empty() {
            return Err("native worker requires a non-empty bearer secret".to_string());
        }
        let expected_header = format!("Bearer {secret}").into_bytes();
        let expected_hash: [u8; 32] = Sha256::digest(&expected_header).into();
        Ok(Self {
            expected_header,
            expected_hash,
        })
    }

    pub fn verify_bytes(&self, presented: &[u8]) -> bool {
        let presented_hash: [u8; 32] = Sha256::digest(presented).into();
        let hash_match = bool::from(presented_hash.ct_eq(&self.expected_hash));
        let raw_match = bool::from(presented.ct_eq(&self.expected_header));
        hash_match && raw_match
    }

    pub fn verify_headers(&self, headers: &HeaderMap) -> bool {
        let Some(value) = headers.get(AUTHORIZATION) else {
            return false;
        };
        self.verify_bytes(value.as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn rejects_empty_secret() {
        assert!(BearerAuthenticator::new("").is_err());
        assert!(BearerAuthenticator::new("   ").is_err());
    }

    #[test]
    fn verifies_exact_bearer_and_rejects_non_ascii() {
        let auth = BearerAuthenticator::new("synthetic-worker-secret").unwrap();
        let mut ok_headers = HeaderMap::new();
        ok_headers.insert(
            AUTHORIZATION,
            HeaderValue::from_static("Bearer synthetic-worker-secret"),
        );
        assert!(auth.verify_headers(&ok_headers));

        let mut wrong_headers = HeaderMap::new();
        wrong_headers.insert(AUTHORIZATION, HeaderValue::from_static("Bearer wrong"));
        assert!(!auth.verify_headers(&wrong_headers));

        let mut latin1_headers = HeaderMap::new();
        // Raw latin-1 non-ASCII bytes ("Bearer w\xf6rker-secret")
        latin1_headers.insert(
            AUTHORIZATION,
            HeaderValue::from_bytes(b"Bearer w\xf6rker-secret").unwrap(),
        );
        assert!(!auth.verify_headers(&latin1_headers));
        assert!(!auth.verify_headers(&HeaderMap::new()));
    }
}
