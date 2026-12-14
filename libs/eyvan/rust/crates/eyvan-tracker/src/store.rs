// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Object-store readers for local filesystems and GCS JSON API.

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

use eyvan_common::http::{
    build_direct_http_client, build_no_redirect_http_client, read_bounded_response,
    BoundedReadError,
};
pub use eyvan_common::path::expand_tilde;
use percent_encoding::{percent_decode_str, utf8_percent_encode, AsciiSet, NON_ALPHANUMERIC};
use reqwest::Client;
use serde_json::Value;
use tokio::sync::Mutex;
use url::Url;

pub const MAX_OBJECT_BYTES: usize = 256 * 1024 * 1024;

const DEFAULT_API_ROOT: &str = "https://storage.googleapis.com";
const DEFAULT_METADATA_URL: &str =
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token";
const DEFAULT_OAUTH_TOKEN_URL: &str = "https://oauth2.googleapis.com/token";
const INVALID_GCS_URI_MSG: &str =
    "tracking GCS URI must be gs://bucket with an optional relative prefix";
const TOKEN_ERR_MSG: &str = "could not obtain a tracking GCS access token";
const LIST_ERR_MSG: &str = "tracking GCS listing returned an invalid response";

const PATH_ENCODE_SET: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'-')
    .remove(b'.')
    .remove(b'_')
    .remove(b'~');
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
            StoreError::InvalidUri(m) | StoreError::InvalidKey(m) | StoreError::Io(m) => {
                f.write_str(m)
            }
            StoreError::NotFound => f.write_str("tracking object not found"),
            StoreError::SizeLimit => f.write_str("tracking object exceeds the byte limit"),
        }
    }
}

impl std::error::Error for StoreError {}

fn map_bounded_read_err(err: BoundedReadError) -> StoreError {
    match err {
        BoundedReadError::SizeLimit => StoreError::SizeLimit,
        BoundedReadError::Transport(_) => StoreError::Io("tracking GCS HTTP request failed".into()),
    }
}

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
        .any(|p| p.is_empty() || matches!(*p, "." | ".."))
    {
        return Err(StoreError::InvalidKey("invalid store key".into()));
    }
    Ok(parts.join("/"))
}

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
    let mut existing = abs.as_path();
    let mut tail = Vec::new();
    while let Some(parent) = existing.parent() {
        if let Some(name) = existing.file_name() {
            tail.push(name.to_os_string());
        }
        existing = parent;
        if let Ok(mut canon) = std::fs::canonicalize(existing) {
            canon.extend(tail.into_iter().rev());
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
        let resolved = resolve_path(&expand_tilde(&directory.as_ref().to_string_lossy()));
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

    fn map_open_err(msg: &str) -> StoreError {
        if std::io::Error::last_os_error().kind() == std::io::ErrorKind::NotFound {
            StoreError::NotFound
        } else {
            StoreError::Io(msg.into())
        }
    }

    fn open_parent(&self, parts: &[&str]) -> Result<OwnedFd, StoreError> {
        let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW;
        let root_c = CString::new(self.directory.as_os_str().as_bytes())
            .map_err(|_| StoreError::Io("invalid directory path".into()))?;
        let mut fd = unsafe { libc::open(root_c.as_ptr(), flags) };
        if fd < 0 {
            return Err(Self::map_open_err(
                "could not open tracking store directory (symlinks are not allowed)",
            ));
        }
        for &part in parts {
            let part_c = CString::new(part.as_bytes())
                .map_err(|_| StoreError::InvalidKey("invalid store key".into()))?;
            let child = unsafe { libc::openat(fd, part_c.as_ptr(), flags) };
            unsafe { libc::close(fd) };
            if child < 0 {
                return Err(Self::map_open_err(
                    "could not read tracking object (symlinks are not allowed)",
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
            return Err(Self::map_open_err(
                "could not read tracking object (symlinks are not allowed)",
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
        let mut output = Vec::with_capacity((meta.len() as usize).min(max_bytes).min(1024 * 1024));
        (&mut file)
            .take((max_bytes as u64).saturating_add(1))
            .read_to_end(&mut output)
            .map_err(|_| StoreError::Io("could not read tracking object".into()))?;
        if output.len() > max_bytes {
            Err(StoreError::SizeLimit)
        } else {
            Ok(output)
        }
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
        unsafe { libc::close(self.0) };
    }
}

fn walk_dir_fd(parent_fd: RawFd, relative: &str, keys: &mut Vec<String>) -> Result<(), StoreError> {
    let symlink_err =
        || StoreError::Io("could not list tracking objects (symlinks are not allowed)".into());
    let dup_fd = unsafe { libc::dup(parent_fd) };
    if dup_fd < 0 {
        return Err(symlink_err());
    }
    let dir = unsafe { libc::fdopendir(dup_fd) };
    if dir.is_null() {
        unsafe { libc::close(dup_fd) };
        return Err(symlink_err());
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
        let Ok(name) = name_cstr.to_str() else {
            continue;
        };
        if name == "." || name == ".." || name.starts_with(".tmp-") {
            continue;
        }
        let key = if relative.is_empty() {
            name.to_owned()
        } else {
            format!("{relative}/{name}")
        };
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe {
            libc::fstatat(
                parent_fd,
                name_cstr.as_ptr(),
                &mut st,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        } != 0
        {
            continue;
        }
        match st.st_mode & libc::S_IFMT {
            libc::S_IFREG => keys.push(key),
            libc::S_IFDIR => {
                let child = unsafe {
                    libc::openat(
                        parent_fd,
                        name_cstr.as_ptr(),
                        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW,
                    )
                };
                if child < 0 {
                    return Err(symlink_err());
                }
                walk_dir_fd(OwnedFd(child).0, &key, keys)?;
            }
            _ => {}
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
    Default,
    Static(String),
}

impl fmt::Debug for GcsAuthMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            GcsAuthMode::Default => "GcsAuthMode::Default",
            GcsAuthMode::Static(_) => "GcsAuthMode::Static([REDACTED])",
        })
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
    let edge = |c: u8| c.is_ascii_lowercase() || c.is_ascii_digit();
    (3..=222).contains(&b.len())
        && edge(b[0])
        && edge(b[b.len() - 1])
        && b[1..b.len() - 1]
            .iter()
            .all(|&c| edge(c) || matches!(c, b'.' | b'_' | b'-'))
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
        let rest = uri
            .strip_prefix("gs://")
            .ok_or_else(|| StoreError::InvalidUri(INVALID_GCS_URI_MSG.into()))?;
        if rest.contains('?') || rest.contains('#') {
            return Err(StoreError::InvalidUri(INVALID_GCS_URI_MSG.into()));
        }
        let (bucket, raw_path) = rest.split_once('/').unwrap_or((rest, ""));
        if !is_valid_bucket(bucket) {
            return Err(StoreError::InvalidUri(INVALID_GCS_URI_MSG.into()));
        }
        let decoded_path = percent_decode_str(raw_path)
            .decode_utf8()
            .map_err(|_| StoreError::InvalidUri("invalid UTF-8 in GCS URI path".into()))?;
        let prefix = validate_key(decoded_path.trim_start_matches('/'), true)?;
        let root_uri = if prefix.is_empty() {
            format!("gs://{bucket}")
        } else {
            format!(
                "gs://{bucket}/{}",
                utf8_percent_encode(&prefix, PREFIX_ENCODE_SET)
            )
        };
        let client = build_no_redirect_http_client(Duration::from_secs(30))
            .map_err(|_| StoreError::Io("could not construct GCS HTTP client".into()))?;
        let metadata_client = build_direct_http_client(None, Some(Duration::from_secs(10)))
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
        use_metadata: bool,
    ) -> Result<(u16, Vec<u8>), StoreError> {
        if let Some(ref tr) = self.transport {
            let (status, body) = tr("GET", url, headers, None)?;
            return if body.len() > max_bytes {
                Err(StoreError::SizeLimit)
            } else {
                Ok((status, body))
            };
        }
        let mut req = if use_metadata {
            &self.metadata_client
        } else {
            &self.client
        }
        .get(url);
        for (k, v) in headers {
            req = req.header(k.as_str(), v.as_str());
        }
        let resp = req
            .send()
            .await
            .map_err(|_| StoreError::Io("tracking GCS HTTP request failed".into()))?;
        let status = resp.status().as_u16();
        Ok((
            status,
            read_bounded_response(resp, max_bytes)
                .await
                .map_err(map_bounded_read_err)?,
        ))
    }

    pub fn root(&self) -> &str {
        &self.root_uri
    }

    fn object_name(&self, key: &str) -> Result<String, StoreError> {
        let normalized = validate_key(key, false)?;
        Ok(if self.prefix.is_empty() {
            normalized
        } else {
            format!("{}/{normalized}", self.prefix)
        })
    }

    async fn access_token(&self) -> Result<String, StoreError> {
        if let GcsAuthMode::Static(ref tok) = self.auth {
            if tok.is_empty() || tok.contains('\r') || tok.contains('\n') {
                return Err(StoreError::Io(TOKEN_ERR_MSG.into()));
            }
            return Ok(tok.clone());
        }
        let mut guard = self.token_cache.lock().await;
        let now = Instant::now();
        if let Some(ref c) = *guard {
            if now < c.expires_at {
                return Ok(c.token.clone());
            }
        }
        let (token, expires_in) = match self.try_adc_authorized_user_token().await {
            Ok(Some(pair)) => pair,
            _ => self.fetch_metadata_token().await?,
        };
        if token.is_empty() || token.contains('\r') || token.contains('\n') {
            return Err(StoreError::Io(TOKEN_ERR_MSG.into()));
        }
        let ttl = (expires_in - 60.0f64.min(expires_in / 10.0)).max(1.0);
        *guard = Some(CachedToken {
            token: token.clone(),
            expires_at: now + Duration::from_secs_f64(ttl),
        });
        Ok(token)
    }

    fn parse_token_json(
        body: &[u8],
        default_ttl: Option<f64>,
        msg: &str,
    ) -> Result<(String, f64), StoreError> {
        let bad = || StoreError::Io(msg.into());
        let record: Value = serde_json::from_slice(body).map_err(|_| bad())?;
        let token = record
            .get("access_token")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(bad)?
            .to_owned();
        let ttl = record
            .get("expires_in")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .or(default_ttl)
            .ok_or_else(bad)?;
        Ok((token, ttl))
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
        let Some(path) = adc_path.filter(|p| p.is_file()) else {
            return Ok(None);
        };
        let err = || StoreError::Io(TOKEN_ERR_MSG.into());
        let parsed: Value =
            serde_json::from_str(&std::fs::read_to_string(&path).map_err(|_| err())?)
                .map_err(|_| err())?;
        if parsed.get("type").and_then(Value::as_str) != Some("authorized_user") {
            return Ok(None);
        }
        let req = |k: &str| parsed.get(k).and_then(Value::as_str).ok_or_else(err);
        let form = [
            ("grant_type", "refresh_token"),
            ("client_id", req("client_id")?),
            ("client_secret", req("client_secret")?),
            ("refresh_token", req("refresh_token")?),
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
        let body = read_bounded_response(resp, 1024 * 1024)
            .await
            .map_err(map_bounded_read_err)?;
        Ok(Some(Self::parse_token_json(
            &body,
            Some(3600.0),
            TOKEN_ERR_MSG,
        )?))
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
        Self::parse_token_json(
            &body,
            None,
            "tracking GCS metadata service returned an invalid token response",
        )
    }

    pub async fn get_bounded(&self, key: &str, max_bytes: usize) -> Result<Vec<u8>, StoreError> {
        let name = self.object_name(key)?;
        let token = self.access_token().await?;
        let url = format!(
            "{}/storage/v1/b/{}/o/{}?alt=media",
            self.api_root,
            utf8_percent_encode(&self.bucket, PATH_ENCODE_SET),
            utf8_percent_encode(&name, PATH_ENCODE_SET)
        );
        let headers = [("Authorization".to_owned(), format!("Bearer {token}"))];
        let (status, body) = self.http_get(&url, &headers, max_bytes, false).await?;
        match status {
            200 => Ok(body),
            404 => Err(StoreError::NotFound),
            _ => Err(StoreError::Io(format!(
                "tracking GCS download returned HTTP {status}"
            ))),
        }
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
        let bad = || StoreError::Io(LIST_ERR_MSG.into());

        loop {
            let token = self.access_token().await?;
            let qs = {
                let mut q = form_urlencoded::Serializer::new(String::new());
                q.append_pair("prefix", &object_prefix);
                if !page_token.is_empty() {
                    q.append_pair("pageToken", &page_token);
                }
                q.finish()
            };
            let url = format!("{}/storage/v1/b/{bucket_enc}/o?{qs}", self.api_root);
            let headers = [("Authorization".to_owned(), format!("Bearer {token}"))];
            let (status, body) = self
                .http_get(&url, &headers, MAX_OBJECT_BYTES, false)
                .await?;
            if status != 200 {
                return Err(StoreError::Io(format!(
                    "tracking GCS listing returned HTTP {status}"
                )));
            }
            let record: Value = serde_json::from_slice(&body).map_err(|_| bad())?;
            let obj = record.as_object().ok_or_else(bad)?;
            if let Some(items_val) = obj.get("items") {
                for item in items_val.as_array().ok_or_else(bad)? {
                    let Some(name) = item
                        .as_object()
                        .and_then(|m| m.get("name"))
                        .and_then(Value::as_str)
                    else {
                        continue;
                    };
                    if name.starts_with(&object_prefix) && !name.ends_with('/') {
                        if let Ok(norm) = validate_key(&name[root_prefix.len()..], false) {
                            keys.insert(norm);
                        }
                    }
                }
            }
            let next_token = match obj.get("nextPageToken") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(s)) => s.clone(),
                _ => return Err(bad()),
            };
            if next_token.is_empty() {
                let mut sorted: Vec<String> = keys.into_iter().collect();
                sorted.sort();
                return Ok(sorted);
            }
            if !seen_tokens.insert(next_token.clone()) {
                return Err(bad());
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
                expires_at: Instant::now()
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
