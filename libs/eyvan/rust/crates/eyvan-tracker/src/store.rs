// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Object-store readers for local filesystems and GCS JSON API.
//!
//! Mirrors `eyvan/track/_store.py` and `eyvan/track/_gcs.py`:
//! - Strict key validation refusing path traversal.
//! - Local filesystem reads using `O_NOFOLLOW`/`O_NONBLOCK` and regular-file checks.
//! - GCS HTTP JSON API reads with `rustls-tls`, disabled redirects, bounded
//!   streaming reads (`MAX_OBJECT_BYTES = 256 MiB`), ADC / GCE metadata token
//!   caching with proactive refresh, and credential-free error messages.

use std::collections::HashSet;
use std::ffi::CString;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::{FromRawFd, RawFd};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use percent_encoding::{percent_decode_str, utf8_percent_encode, AsciiSet, CONTROLS};
use reqwest::redirect::Policy;
use reqwest::Client;
use serde_json::Value;
use tokio::sync::Mutex;
use url::Url;

pub const MAX_OBJECT_BYTES: usize = 256 * 1024 * 1024;

const DEFAULT_API_ROOT: &str = "https://storage.googleapis.com";
const DEFAULT_METADATA_URL: &str =
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token";
const DEFAULT_OAUTH_TOKEN_URL: &str = "https://oauth2.googleapis.com/token";

// Match Python `urllib.parse.quote(s, safe='')` / `safe='/'` (unreserved: A-Z a-z 0-9 - . _ ~).
const PATH_ENCODE_SET: &AsciiSet = &CONTROLS
    .add(b' ')
    .add(b'!')
    .add(b'"')
    .add(b'#')
    .add(b'$')
    .add(b'%')
    .add(b'&')
    .add(b'\'')
    .add(b'(')
    .add(b')')
    .add(b'*')
    .add(b'+')
    .add(b',')
    .add(b'/')
    .add(b':')
    .add(b';')
    .add(b'<')
    .add(b'=')
    .add(b'>')
    .add(b'?')
    .add(b'@')
    .add(b'[')
    .add(b'\\')
    .add(b']')
    .add(b'^')
    .add(b'`')
    .add(b'{')
    .add(b'|')
    .add(b'}');

const PREFIX_ENCODE_SET: &AsciiSet = &PATH_ENCODE_SET.remove(b'/');

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreError {
    InvalidUri(String),
    InvalidKey(String),
    NotFound,
    SizeLimit,
    Io(String),
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StoreError::InvalidUri(msg) => f.write_str(msg),
            StoreError::InvalidKey(msg) => f.write_str(msg),
            StoreError::NotFound => f.write_str("tracking object not found"),
            StoreError::SizeLimit => f.write_str("tracking object exceeds the byte limit"),
            StoreError::Io(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for StoreError {}

pub fn validate_key(key: &str, allow_empty: bool) -> Result<String, StoreError> {
    if key.is_empty() && allow_empty {
        return Ok(String::new());
    }
    let stripped = key.trim_end_matches('/');
    if stripped.is_empty()
        || stripped.starts_with('/')
        || stripped.contains('\\')
        || stripped.contains('\0')
    {
        return Err(StoreError::InvalidKey("invalid store key".into()));
    }
    let parts: Vec<&str> = stripped.split('/').collect();
    if parts
        .iter()
        .any(|p| p.is_empty() || *p == "." || *p == "..")
    {
        return Err(StoreError::InvalidKey("invalid store key".into()));
    }
    Ok(parts.join("/"))
}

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

/// Resolve a path like Python's `Path.expanduser().resolve()` even when leaf dirs do not exist yet.
fn resolve_path(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("/"))
            .join(path)
    };
    if let Ok(canon) = std::fs::canonicalize(&abs) {
        return canon;
    }
    // Walk ancestors until we find one that exists and can be canonicalized.
    let mut existing = abs.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while let Some(parent) = existing.parent() {
        if let Some(name) = existing.file_name() {
            tail.push(name.to_os_string());
        }
        existing = parent;
        if let Ok(mut canon) = std::fs::canonicalize(existing) {
            for comp in tail.into_iter().rev() {
                canon.push(comp);
            }
            return normalize_lexical(&canon);
        }
    }
    normalize_lexical(&abs)
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct LocalTrackingStore {
    directory: PathBuf,
    root_uri: String,
}

impl LocalTrackingStore {
    pub fn new(directory: impl AsRef<Path>) -> Result<Self, StoreError> {
        let expanded = expand_tilde(&directory.as_ref().to_string_lossy());
        let resolved = resolve_path(&expanded);
        let root_uri = Url::from_file_path(&resolved)
            .map_err(|_| {
                StoreError::InvalidUri("could not build file:// URI for local store".into())
            })?
            .to_string();
        Ok(Self {
            directory: resolved,
            root_uri,
        })
    }

    pub fn root(&self) -> &str {
        &self.root_uri
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    fn open_parent(&self, parts: &[&str]) -> Result<OwnedFd, StoreError> {
        let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW;
        let root_c = CString::new(self.directory.as_os_str().as_bytes())
            .map_err(|_| StoreError::Io("invalid directory path".into()))?;
        let mut fd = unsafe { libc::open(root_c.as_ptr(), flags) };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::NotFound {
                return Err(StoreError::NotFound);
            }
            return Err(StoreError::Io(
                "could not open tracking store directory (symlinks are not allowed)".into(),
            ));
        }
        for &part in parts {
            let part_c = CString::new(part.as_bytes())
                .map_err(|_| StoreError::InvalidKey("invalid store key".into()))?;
            let child = unsafe { libc::openat(fd, part_c.as_ptr(), flags) };
            unsafe { libc::close(fd) };
            if child < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::NotFound {
                    return Err(StoreError::NotFound);
                }
                return Err(StoreError::Io(
                    "could not read tracking object (symlinks are not allowed)".into(),
                ));
            }
            fd = child;
        }
        Ok(OwnedFd(fd))
    }

    fn read_at(parent: RawFd, name: &str, max_bytes: usize) -> Result<Vec<u8>, StoreError> {
        let name_c = CString::new(name.as_bytes())
            .map_err(|_| StoreError::InvalidKey("invalid store key".into()))?;
        let fd = unsafe {
            libc::openat(
                parent,
                name_c.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK,
            )
        };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::NotFound {
                return Err(StoreError::NotFound);
            }
            return Err(StoreError::Io(
                "could not read tracking object (symlinks are not allowed)".into(),
            ));
        }
        let mut file = unsafe { File::from_raw_fd(fd) };
        let meta = file
            .metadata()
            .map_err(|_| StoreError::Io("could not stat tracking object".into()))?;
        if !meta.file_type().is_file() {
            return Err(StoreError::Io(
                "tracking object is not a regular file".into(),
            ));
        }
        if meta.len() > max_bytes as u64 {
            return Err(StoreError::SizeLimit);
        }
        let cap = (meta.len() as usize).min(max_bytes).min(1024 * 1024);
        let mut output = Vec::with_capacity(cap);
        let mut limited = (&mut file).take((max_bytes as u64).saturating_add(1));
        limited
            .read_to_end(&mut output)
            .map_err(|_| StoreError::Io("could not read tracking object".into()))?;
        if output.len() > max_bytes {
            return Err(StoreError::SizeLimit);
        }
        Ok(output)
    }

    pub fn get_bounded(&self, key: &str, max_bytes: usize) -> Result<Vec<u8>, StoreError> {
        let normalized = validate_key(key, false)?;
        let parts: Vec<&str> = normalized.split('/').collect();
        let (leaf, parents) = parts
            .split_last()
            .ok_or_else(|| StoreError::InvalidKey("invalid store key".into()))?;
        let parent_fd = self.open_parent(parents)?;
        Self::read_at(parent_fd.0, leaf, max_bytes)
    }

    pub fn get(&self, key: &str) -> Result<Vec<u8>, StoreError> {
        self.get_bounded(key, MAX_OBJECT_BYTES)
    }

    pub fn list(&self, prefix: &str) -> Result<Vec<String>, StoreError> {
        let normalized = validate_key(prefix, true)?;
        let parts: Vec<&str> = if normalized.is_empty() {
            Vec::new()
        } else {
            normalized.split('/').collect()
        };
        let parent_fd = match self.open_parent(&parts) {
            Ok(fd) => fd,
            Err(StoreError::NotFound) => return Ok(Vec::new()),
            Err(e) => return Err(e),
        };
        let mut keys = Vec::new();
        walk_dir_fd(parent_fd.0, &normalized, &mut keys)?;
        keys.sort();
        Ok(keys)
    }
}

struct OwnedFd(RawFd);

impl Drop for OwnedFd {
    fn drop(&mut self) {
        unsafe {
            libc::close(self.0);
        }
    }
}

fn walk_dir_fd(parent_fd: RawFd, relative: &str, keys: &mut Vec<String>) -> Result<(), StoreError> {
    // Duplicate fd so fdopendir takes ownership of the dup while parent_fd stays valid.
    let dup_fd = unsafe { libc::dup(parent_fd) };
    if dup_fd < 0 {
        return Err(StoreError::Io(
            "could not list tracking objects (symlinks are not allowed)".into(),
        ));
    }
    let dir = unsafe { libc::fdopendir(dup_fd) };
    if dir.is_null() {
        unsafe { libc::close(dup_fd) };
        return Err(StoreError::Io(
            "could not list tracking objects (symlinks are not allowed)".into(),
        ));
    }

    struct DirGuard(*mut libc::DIR);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            unsafe { libc::closedir(self.0) };
        }
    }
    let _guard = DirGuard(dir);

    loop {
        let entry = unsafe { libc::readdir(dir) };
        if entry.is_null() {
            break;
        }
        let name_cstr = unsafe { std::ffi::CStr::from_ptr((*entry).d_name.as_ptr()) };
        let name = match name_cstr.to_str() {
            Ok(s) => s,
            Err(_) => continue,
        };
        if name == "." || name == ".." || name.starts_with(".tmp-") {
            continue;
        }
        let key = if relative.is_empty() {
            name.to_owned()
        } else {
            format!("{relative}/{name}")
        };

        // Check entry type via fstatat(..., AT_SYMLINK_NOFOLLOW) so symlinks are never followed
        // and filesystems returning DT_UNKNOWN are handled accurately.
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            libc::fstatat(
                parent_fd,
                name_cstr.as_ptr(),
                &mut st,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if rc != 0 {
            continue;
        }
        let file_type = st.st_mode & libc::S_IFMT;
        if file_type == libc::S_IFREG {
            keys.push(key);
        } else if file_type == libc::S_IFDIR {
            let child = unsafe {
                libc::openat(
                    parent_fd,
                    name_cstr.as_ptr(),
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW,
                )
            };
            if child < 0 {
                return Err(StoreError::Io(
                    "could not list tracking objects (symlinks are not allowed)".into(),
                ));
            }
            let owned = OwnedFd(child);
            walk_dir_fd(owned.0, &key, keys)?;
        }
    }
    Ok(())
}

struct CachedToken {
    token: String,
    expires_at: Instant,
}

impl fmt::Debug for CachedToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CachedToken")
            .field("token", &"[REDACTED]")
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

#[derive(Clone)]
pub enum GcsAuthMode {
    /// Standard ADC authorized_user file if present, otherwise GCE metadata server.
    Default,
    /// Fixed bearer token (used in offline tests).
    Static(String),
}

impl fmt::Debug for GcsAuthMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GcsAuthMode::Default => f.write_str("GcsAuthMode::Default"),
            GcsAuthMode::Static(_) => f.write_str("GcsAuthMode::Static([REDACTED])"),
        }
    }
}

pub type GcsTransportFn = Arc<
    dyn Fn(&str, &str, &[(String, String)], Option<&[u8]>) -> Result<(u16, Vec<u8>), StoreError>
        + Send
        + Sync,
>;

#[derive(Clone)]
pub struct GcsTrackingStore {
    bucket: String,
    prefix: String,
    root_uri: String,
    api_root: String,
    metadata_url: String,
    oauth_token_url: String,
    auth: GcsAuthMode,
    client: Client,
    metadata_client: Client,
    transport: Option<GcsTransportFn>,
    token_cache: Arc<Mutex<Option<CachedToken>>>,
}

impl fmt::Debug for GcsTrackingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GcsTrackingStore")
            .field("root_uri", &self.root_uri)
            .finish()
    }
}

fn is_valid_bucket(bucket: &str) -> bool {
    let b = bucket.as_bytes();
    if b.len() < 3 || b.len() > 222 {
        return false;
    }
    let edge_ok = |c: u8| c.is_ascii_lowercase() || c.is_ascii_digit();
    if !edge_ok(b[0]) || !edge_ok(b[b.len() - 1]) {
        return false;
    }
    b[1..b.len() - 1]
        .iter()
        .all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, b'.' | b'_' | b'-'))
}

impl GcsTrackingStore {
    pub fn new(uri: &str) -> Result<Self, StoreError> {
        Self::with_endpoints(
            uri,
            DEFAULT_API_ROOT.to_owned(),
            DEFAULT_METADATA_URL.to_owned(),
            DEFAULT_OAUTH_TOKEN_URL.to_owned(),
            GcsAuthMode::Default,
        )
    }

    pub fn with_endpoints(
        uri: &str,
        api_root: String,
        metadata_url: String,
        oauth_token_url: String,
        auth: GcsAuthMode,
    ) -> Result<Self, StoreError> {
        // Parse directly without WHATWG URL dot-segment normalization so `gs://bucket/../x`
        // is rejected rather than silently normalized to `gs://bucket/x`.
        let rest = uri.strip_prefix("gs://").ok_or_else(|| {
            StoreError::InvalidUri(
                "tracking GCS URI must be gs://bucket with an optional relative prefix".into(),
            )
        })?;
        if rest.contains('?') || rest.contains('#') {
            return Err(StoreError::InvalidUri(
                "tracking GCS URI must be gs://bucket with an optional relative prefix".into(),
            ));
        }
        let (authority, raw_path) = match rest.split_once('/') {
            Some((a, p)) => (a, p),
            None => (rest, ""),
        };
        if !is_valid_bucket(authority) {
            return Err(StoreError::InvalidUri(
                "tracking GCS URI must be gs://bucket with an optional relative prefix".into(),
            ));
        }
        let bucket = authority;
        let decoded_path = percent_decode_str(raw_path)
            .decode_utf8()
            .map_err(|_| StoreError::InvalidUri("invalid UTF-8 in GCS URI path".into()))?;
        let raw_prefix = decoded_path.trim_start_matches('/');
        let prefix = validate_key(raw_prefix, true)?;
        let root_uri = if prefix.is_empty() {
            format!("gs://{bucket}")
        } else {
            let encoded = utf8_percent_encode(&prefix, PREFIX_ENCODE_SET).to_string();
            format!("gs://{bucket}/{encoded}")
        };
        let client = Client::builder()
            .redirect(Policy::none())
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|_| StoreError::Io("could not construct GCS HTTP client".into()))?;
        let metadata_client = Client::builder()
            .redirect(Policy::none())
            .no_proxy()
            .timeout(Duration::from_secs(10))
            .build()
            .map_err(|_| StoreError::Io("could not construct metadata HTTP client".into()))?;
        Ok(Self {
            bucket: bucket.to_owned(),
            prefix,
            root_uri,
            api_root: api_root.trim_end_matches('/').to_owned(),
            metadata_url,
            oauth_token_url,
            auth,
            client,
            metadata_client,
            transport: None,
            token_cache: Arc::new(Mutex::new(None)),
        })
    }

    pub fn with_transport(mut self, transport: GcsTransportFn) -> Self {
        self.transport = Some(transport);
        self
    }

    async fn http_get(
        &self,
        url: &str,
        headers: &[(String, String)],
        max_bytes: usize,
        use_metadata_client: bool,
    ) -> Result<(u16, Vec<u8>), StoreError> {
        if let Some(ref tr) = self.transport {
            let (status, body) = tr("GET", url, headers, None)?;
            if body.len() > max_bytes {
                return Err(StoreError::SizeLimit);
            }
            return Ok((status, body));
        }
        let http_client = if use_metadata_client {
            &self.metadata_client
        } else {
            &self.client
        };
        let mut req = http_client.get(url);
        for (k, v) in headers {
            req = req.header(k.as_str(), v.as_str());
        }
        let resp = req
            .send()
            .await
            .map_err(|_| StoreError::Io("tracking GCS HTTP request failed".into()))?;
        let status = resp.status().as_u16();
        let body = Self::read_bounded_response(resp, max_bytes).await?;
        Ok((status, body))
    }

    pub fn root(&self) -> &str {
        &self.root_uri
    }

    fn object_name(&self, key: &str) -> Result<String, StoreError> {
        let normalized = validate_key(key, false)?;
        Ok(if self.prefix.is_empty() {
            normalized
        } else {
            format!("{}/{}", self.prefix, normalized)
        })
    }

    async fn read_bounded_response(
        mut response: reqwest::Response,
        max_bytes: usize,
    ) -> Result<Vec<u8>, StoreError> {
        if let Some(len) = response.content_length() {
            if len > max_bytes as u64 {
                return Err(StoreError::SizeLimit);
            }
        }
        let mut out = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| StoreError::Io("tracking GCS HTTP request failed".into()))?
        {
            if out.len().saturating_add(chunk.len()) > max_bytes {
                return Err(StoreError::SizeLimit);
            }
            out.extend_from_slice(&chunk);
        }
        Ok(out)
    }

    async fn access_token(&self) -> Result<String, StoreError> {
        if let GcsAuthMode::Static(ref tok) = self.auth {
            if tok.is_empty() || tok.contains('\r') || tok.contains('\n') {
                return Err(StoreError::Io(
                    "could not obtain a tracking GCS access token".into(),
                ));
            }
            return Ok(tok.clone());
        }
        let mut guard = self.token_cache.lock().await;
        let now = Instant::now();
        if let Some(ref cached) = *guard {
            if now < cached.expires_at {
                return Ok(cached.token.clone());
            }
        }
        let (token, expires_in) = match self.try_adc_authorized_user_token().await {
            Ok(Some(pair)) => pair,
            _ => self.fetch_metadata_token().await?,
        };
        if token.is_empty() || token.contains('\r') || token.contains('\n') {
            return Err(StoreError::Io(
                "could not obtain a tracking GCS access token".into(),
            ));
        }
        let margin = 60.0f64.min(expires_in / 10.0);
        let ttl = (expires_in - margin).max(1.0);
        *guard = Some(CachedToken {
            token: token.clone(),
            expires_at: now + Duration::from_secs_f64(ttl),
        });
        Ok(token)
    }

    async fn try_adc_authorized_user_token(&self) -> Result<Option<(String, f64)>, StoreError> {
        if self.transport.is_some() {
            return Ok(None);
        }
        let adc_path = std::env::var_os("GOOGLE_APPLICATION_CREDENTIALS")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|h| {
                    PathBuf::from(h).join(".config/gcloud/application_default_credentials.json")
                })
            });
        let path = match adc_path {
            Some(p) if p.is_file() => p,
            _ => return Ok(None),
        };
        let content = std::fs::read_to_string(&path)
            .map_err(|_| StoreError::Io("could not obtain a tracking GCS access token".into()))?;
        let parsed: Value = serde_json::from_str(&content)
            .map_err(|_| StoreError::Io("could not obtain a tracking GCS access token".into()))?;
        if parsed.get("type").and_then(Value::as_str) != Some("authorized_user") {
            return Ok(None);
        }
        let client_id = parsed
            .get("client_id")
            .and_then(Value::as_str)
            .ok_or_else(|| StoreError::Io("could not obtain a tracking GCS access token".into()))?;
        let client_secret = parsed
            .get("client_secret")
            .and_then(Value::as_str)
            .ok_or_else(|| StoreError::Io("could not obtain a tracking GCS access token".into()))?;
        let refresh_token = parsed
            .get("refresh_token")
            .and_then(Value::as_str)
            .ok_or_else(|| StoreError::Io("could not obtain a tracking GCS access token".into()))?;
        let form = [
            ("grant_type", "refresh_token"),
            ("client_id", client_id),
            ("client_secret", client_secret),
            ("refresh_token", refresh_token),
        ];
        let resp = self
            .client
            .post(&self.oauth_token_url)
            .form(&form)
            .send()
            .await
            .map_err(|_| StoreError::Io("tracking GCS HTTP request failed".into()))?;
        if resp.status().as_u16() != 200 {
            return Err(StoreError::Io(format!(
                "tracking GCS token refresh returned HTTP {}",
                resp.status().as_u16()
            )));
        }
        let body = Self::read_bounded_response(resp, 1024 * 1024).await?;
        let record: Value = serde_json::from_slice(&body)
            .map_err(|_| StoreError::Io("could not obtain a tracking GCS access token".into()))?;
        let access_token = record
            .get("access_token")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| StoreError::Io("could not obtain a tracking GCS access token".into()))?
            .to_owned();
        let expires_in = record
            .get("expires_in")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(3600.0);
        Ok(Some((access_token, expires_in)))
    }

    async fn fetch_metadata_token(&self) -> Result<(String, f64), StoreError> {
        let headers = [("Metadata-Flavor".to_owned(), "Google".to_owned())];
        let (status, body) = self
            .http_get(&self.metadata_url, &headers, 1024 * 1024, true)
            .await?;
        if status != 200 {
            return Err(StoreError::Io(format!(
                "tracking GCS metadata token request returned HTTP {status}"
            )));
        }
        let record: Value = serde_json::from_slice(&body).map_err(|_| {
            StoreError::Io(
                "tracking GCS metadata service returned an invalid token response".into(),
            )
        })?;
        let token = record
            .get("access_token")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                StoreError::Io(
                    "tracking GCS metadata service returned an invalid token response".into(),
                )
            })?
            .to_owned();
        let expires_in = record
            .get("expires_in")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| {
                StoreError::Io(
                    "tracking GCS metadata service returned an invalid token response".into(),
                )
            })?;
        Ok((token, expires_in))
    }

    pub async fn get_bounded(&self, key: &str, max_bytes: usize) -> Result<Vec<u8>, StoreError> {
        let name = self.object_name(key)?;
        let token = self.access_token().await?;
        let bucket_enc = utf8_percent_encode(&self.bucket, PATH_ENCODE_SET);
        let name_enc = utf8_percent_encode(&name, PATH_ENCODE_SET);
        let url = format!(
            "{}/storage/v1/b/{bucket_enc}/o/{name_enc}?alt=media",
            self.api_root
        );
        let headers = [("Authorization".to_owned(), format!("Bearer {token}"))];
        let (status, body) = self.http_get(&url, &headers, max_bytes, false).await?;
        if status == 404 {
            return Err(StoreError::NotFound);
        }
        if status != 200 {
            return Err(StoreError::Io(format!(
                "tracking GCS download returned HTTP {status}"
            )));
        }
        Ok(body)
    }

    pub async fn get(&self, key: &str) -> Result<Vec<u8>, StoreError> {
        self.get_bounded(key, MAX_OBJECT_BYTES).await
    }

    pub async fn list(&self, prefix: &str) -> Result<Vec<String>, StoreError> {
        let relative = validate_key(prefix, true)?;
        let root_prefix = if self.prefix.is_empty() {
            String::new()
        } else {
            format!("{}/", self.prefix)
        };
        let object_prefix = if relative.is_empty() {
            root_prefix.clone()
        } else {
            format!("{root_prefix}{relative}/")
        };
        let bucket_enc = utf8_percent_encode(&self.bucket, PATH_ENCODE_SET).to_string();
        let mut keys = HashSet::new();
        let mut page_token = String::new();
        let mut seen_tokens = HashSet::new();

        loop {
            let token = self.access_token().await?;
            let query_str = {
                let mut query = form_urlencoded::Serializer::new(String::new());
                query.append_pair("prefix", &object_prefix);
                if !page_token.is_empty() {
                    query.append_pair("pageToken", &page_token);
                }
                query.finish()
            };
            let url = format!("{}/storage/v1/b/{bucket_enc}/o?{query_str}", self.api_root);
            let headers = [("Authorization".to_owned(), format!("Bearer {token}"))];
            let (status, body) = self
                .http_get(&url, &headers, MAX_OBJECT_BYTES, false)
                .await?;
            if status != 200 {
                return Err(StoreError::Io(format!(
                    "tracking GCS listing returned HTTP {status}"
                )));
            }
            let record: Value = serde_json::from_slice(&body).map_err(|_| {
                StoreError::Io("tracking GCS listing returned an invalid response".into())
            })?;
            let obj = record.as_object().ok_or_else(|| {
                StoreError::Io("tracking GCS listing returned an invalid response".into())
            })?;
            if let Some(items_val) = obj.get("items") {
                let items = items_val.as_array().ok_or_else(|| {
                    StoreError::Io("tracking GCS listing returned an invalid response".into())
                })?;
                for item in items {
                    let name = item
                        .as_object()
                        .and_then(|m| m.get("name"))
                        .and_then(Value::as_str);
                    let Some(name) = name else {
                        continue;
                    };
                    if !name.starts_with(&object_prefix) || name.ends_with('/') {
                        continue;
                    }
                    let key = &name[root_prefix.len()..];
                    if let Ok(norm) = validate_key(key, false) {
                        keys.insert(norm);
                    }
                }
            }
            let next_token = match obj.get("nextPageToken") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(s)) => s.clone(),
                _ => {
                    return Err(StoreError::Io(
                        "tracking GCS listing returned an invalid response".into(),
                    ))
                }
            };
            if next_token.is_empty() {
                let mut sorted: Vec<String> = keys.into_iter().collect();
                sorted.sort();
                return Ok(sorted);
            }
            if !seen_tokens.insert(next_token.clone()) {
                return Err(StoreError::Io(
                    "tracking GCS listing returned an invalid response".into(),
                ));
            }
            page_token = next_token;
        }
    }
}

#[derive(Debug, Clone)]
pub enum TrackingStore {
    Local(LocalTrackingStore),
    Gcs(GcsTrackingStore),
}

impl TrackingStore {
    pub fn from_uri(uri: &str) -> Result<Self, StoreError> {
        let value = uri.trim();
        if value.is_empty() {
            return Err(StoreError::InvalidUri(
                "tracking store URI must be a non-empty string".into(),
            ));
        }
        if value.starts_with("gs://") {
            return Ok(TrackingStore::Gcs(GcsTrackingStore::new(value)?));
        }
        if value.starts_with("file://") {
            let parsed = Url::parse(value)
                .map_err(|_| StoreError::InvalidUri("invalid file:// tracking URI".into()))?;
            let host = parsed.host_str().unwrap_or("");
            if !host.is_empty() && host != "localhost" {
                return Err(StoreError::InvalidUri(
                    "file:// tracking URIs must be local".into(),
                ));
            }
            let decoded = percent_decode_str(parsed.path())
                .decode_utf8()
                .map_err(|_| StoreError::InvalidUri("invalid file:// tracking URI".into()))?;
            return Ok(TrackingStore::Local(LocalTrackingStore::new(
                decoded.as_ref(),
            )?));
        }
        if value.contains("://") {
            return Err(StoreError::InvalidUri(
                "unsupported tracking store URI scheme; use gs://, file:// or a path".into(),
            ));
        }
        Ok(TrackingStore::Local(LocalTrackingStore::new(value)?))
    }

    pub fn root(&self) -> &str {
        match self {
            TrackingStore::Local(s) => s.root(),
            TrackingStore::Gcs(s) => s.root(),
        }
    }

    pub async fn list(&self, prefix: &str) -> Result<Vec<String>, StoreError> {
        match self {
            TrackingStore::Local(s) => {
                let store = s.clone();
                let pref = prefix.to_owned();
                tokio::task::spawn_blocking(move || store.list(&pref))
                    .await
                    .map_err(|_| StoreError::Io("store list task failed".into()))?
            }
            TrackingStore::Gcs(s) => s.list(prefix).await,
        }
    }

    pub async fn get(&self, key: &str) -> Result<Vec<u8>, StoreError> {
        self.get_bounded(key, MAX_OBJECT_BYTES).await
    }

    pub async fn get_bounded(&self, key: &str, max_bytes: usize) -> Result<Vec<u8>, StoreError> {
        match self {
            TrackingStore::Local(s) => {
                let store = s.clone();
                let k = key.to_owned();
                tokio::task::spawn_blocking(move || store.get_bounded(&k, max_bytes))
                    .await
                    .map_err(|_| StoreError::Io("store get task failed".into()))?
            }
            TrackingStore::Gcs(s) => s.get_bounded(key, max_bytes).await,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_key_and_gcs_uri() {
        assert_eq!(
            validate_key("org/project/a/", false).unwrap(),
            "org/project/a"
        );
        assert_eq!(validate_key("", true).unwrap(), "");
        assert!(validate_key("", false).is_err());
        assert!(validate_key("../escape", false).is_err());
        assert!(validate_key("/abs", false).is_err());
        assert!(validate_key("a//b", false).is_err());

        assert!(GcsTrackingStore::new("gs://").is_err());
        assert!(GcsTrackingStore::new("gs://user:pass@bucket/root").is_err());
        assert!(GcsTrackingStore::new("gs://bucket/../x").is_err());
        let gcs = GcsTrackingStore::new("gs://my-bucket/tracking/").unwrap();
        assert_eq!(gcs.root(), "gs://my-bucket/tracking");

        let auth_dbg = format!("{:?}", GcsAuthMode::Static("synthetic-secret-token".into()));
        assert!(!auth_dbg.contains("synthetic-secret-token"));
        let tok_dbg = format!(
            "{:?}",
            CachedToken {
                token: "synthetic-cached-token".into(),
                expires_at: Instant::now(),
            }
        );
        assert!(!tok_dbg.contains("synthetic-cached-token"));
    }

    #[test]
    fn test_local_store_symlink_and_tmp_skip() {
        let dir =
            std::env::temp_dir().join(format!("eyvan-tracker-store-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("org/project")).unwrap();
        std::fs::write(dir.join("org/project/a.txt"), b"hello").unwrap();
        std::fs::write(dir.join("org/project/.tmp-123"), b"ignored").unwrap();
        let target = dir.join("outside.txt");
        std::fs::write(&target, b"secret").unwrap();
        std::os::unix::fs::symlink(&target, dir.join("org/project/link.txt")).unwrap();

        let store = LocalTrackingStore::new(&dir).unwrap();
        assert_eq!(
            store.list("org/project").unwrap(),
            vec!["org/project/a.txt"]
        );
        assert_eq!(store.get("org/project/a.txt").unwrap(), b"hello");
        assert!(store.get("org/project/link.txt").is_err());
        assert!(matches!(
            store.get_bounded("org/project/a.txt", 3),
            Err(StoreError::SizeLimit)
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
