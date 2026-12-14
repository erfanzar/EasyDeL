// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Shared rustls HTTP clients, link-local metadata client, bounded stream readers,
//! and standard Axum JSON error responses.

use std::time::Duration;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use reqwest::redirect::Policy;
use reqwest::Client;
use serde::Serialize;

/// Error returned when reading a bounded HTTP response body.
#[derive(Debug)]
pub enum BoundedReadError {
    SizeLimit,
    Transport(reqwest::Error),
}

/// Build a `rustls-tls` HTTP client that disables redirects and bypasses proxies
/// (for link-local metadata services and internal control-plane RPCs).
pub fn build_direct_http_client(
    connect_timeout: Option<Duration>,
    timeout: Option<Duration>,
) -> Result<Client, reqwest::Error> {
    let mut b = Client::builder().no_proxy().redirect(Policy::none());
    if let Some(ct) = connect_timeout {
        b = b.connect_timeout(ct);
    }
    if let Some(t) = timeout {
        b = b.timeout(t);
    }
    b.build()
}

/// Build a `rustls-tls` HTTP client that refuses redirects with a request timeout.
pub fn build_no_redirect_http_client(timeout: Duration) -> Result<Client, reqwest::Error> {
    Client::builder()
        .redirect(Policy::none())
        .timeout(timeout)
        .build()
}

/// Read an HTTP response body into memory with a strict upper byte bound.
pub async fn read_bounded_response(
    mut response: reqwest::Response,
    max_bytes: usize,
) -> Result<Vec<u8>, BoundedReadError> {
    if response
        .content_length()
        .is_some_and(|len| len > max_bytes as u64)
    {
        return Err(BoundedReadError::SizeLimit);
    }
    let init_cap = response
        .content_length()
        .map_or(0, |l| (l as usize).min(max_bytes).min(1024 * 1024));
    let mut out = Vec::with_capacity(init_cap);
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(BoundedReadError::Transport)?
    {
        if out.len().saturating_add(chunk.len()) > max_bytes {
            return Err(BoundedReadError::SizeLimit);
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

/// Raw link-local metadata HTTP response carrying the `Metadata-Flavor` header.
#[derive(Debug, Clone)]
pub struct MetadataResponse {
    pub status: u16,
    pub body: Vec<u8>,
    pub metadata_flavor: Option<String>,
}

impl MetadataResponse {
    pub fn has_google_metadata_flavor(&self) -> bool {
        self.metadata_flavor.as_deref() == Some("Google")
    }
}

/// Direct link-local metadata client (`.no_proxy()`, `Policy::none()`, bounded body reads).
#[derive(Clone)]
pub struct LinkLocalMetadataClient {
    client: Client,
}

impl LinkLocalMetadataClient {
    pub fn new(timeout: Option<Duration>) -> Result<Self, reqwest::Error> {
        Ok(Self {
            client: build_direct_http_client(None, timeout)?,
        })
    }

    pub async fn request(
        &self,
        method: reqwest::Method,
        url: &str,
        headers: &[(&str, &str)],
        timeout: Option<Duration>,
        max_bytes: usize,
    ) -> Result<MetadataResponse, BoundedReadError> {
        let mut req = self.client.request(method, url);
        if let Some(t) = timeout {
            req = req.timeout(t);
        }
        for &(k, v) in headers {
            req = req.header(k, v);
        }
        let resp = req.send().await.map_err(BoundedReadError::Transport)?;
        let status = resp.status().as_u16();
        let metadata_flavor = resp
            .headers()
            .get("Metadata-Flavor")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string());
        let body = read_bounded_response(resp, max_bytes).await?;
        Ok(MetadataResponse {
            status,
            body,
            metadata_flavor,
        })
    }
}

/// Standard JSON error payload `{"detail": ..., "code": ...}` with Axum `IntoResponse`.
#[derive(Debug, Clone, Serialize)]
pub struct JsonErrorBody {
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

#[derive(Debug, Clone)]
pub struct JsonError {
    pub status: StatusCode,
    pub detail: String,
    pub code: Option<String>,
}

impl JsonError {
    pub fn new(status: StatusCode, detail: impl Into<String>, code: Option<&str>) -> Self {
        Self {
            status,
            detail: detail.into(),
            code: code.map(str::to_string),
        }
    }
}

impl IntoResponse for JsonError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(JsonErrorBody {
                detail: self.detail,
                code: self.code,
            }),
        )
            .into_response()
    }
}
