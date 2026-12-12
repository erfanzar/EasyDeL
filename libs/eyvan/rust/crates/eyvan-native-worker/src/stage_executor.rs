// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Managed cell-asset staging with strict allowlist, bounded streaming,
//! fsynced resume checkpoints, disk read-back SHA-256 verification, and
//! quarantine on digest mismatch.
//!
//! Mirrors `eyvan.worker.runtime.stage_executor.LocalAssetStageExecutor`.

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use futures_util::StreamExt;
use percent_encoding::percent_decode_str;
use reqwest::header::{CONTENT_LENGTH, RANGE};
use reqwest::StatusCode;
use sha2::{Digest, Sha256};

use crate::models::{
    hex_encode, is_lowercase_sha256_hex, sha256_hex, CellStageVerdict, MAX_STAGE_DETAIL_LENGTH,
};

pub const STAGE_DIRECTORY_ENVIRONMENT: &str = "EYVAN_CELL_STAGE_DIR";
pub const STAGE_SOURCES_ENVIRONMENT: &str = "EYVAN_CELL_STAGE_SOURCES";
pub const CHUNK_BYTES: usize = 1 << 20;
const REDIRECT_REFUSED_MARKER: &str = "stage redirect refused by source allowlist";
const MAX_STAGE_REDIRECTS: usize = 10;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetStageResult {
    pub verdict: CellStageVerdict,
    pub size_bytes: u64,
    pub digest: Option<String>,
    pub detail: String,
    pub path: Option<String>,
}

impl AssetStageResult {
    pub fn ok(
        size_bytes: u64,
        digest: Option<String>,
        detail: impl Into<String>,
        path: Option<String>,
    ) -> Self {
        Self {
            verdict: CellStageVerdict::Ok,
            size_bytes,
            digest,
            detail: truncate_detail(detail.into()),
            path,
        }
    }

    pub fn refused(detail: impl Into<String>) -> Self {
        Self {
            verdict: CellStageVerdict::Refused,
            size_bytes: 0,
            digest: None,
            detail: truncate_detail(detail.into()),
            path: None,
        }
    }

    pub fn inconclusive(detail: impl Into<String>) -> Self {
        Self {
            verdict: CellStageVerdict::Inconclusive,
            size_bytes: 0,
            digest: None,
            detail: truncate_detail(detail.into()),
            path: None,
        }
    }
}

fn truncate_detail(detail: String) -> String {
    if detail.chars().count() <= MAX_STAGE_DETAIL_LENGTH {
        detail
    } else {
        detail.chars().take(MAX_STAGE_DETAIL_LENGTH).collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetReference {
    pub raw: String,
    pub scheme: String,
    pub location: String,
    pub expected_digest: Option<String>,
}

#[derive(Debug, Clone)]
pub enum StageError {
    Refused(String),
    Inconclusive(String),
}

/// Parse `EYVAN_CELL_STAGE_SOURCES` (whitespace- or comma-separated).
/// Empty by default (refuses all sources).
pub fn parse_stage_sources(raw: &str) -> Vec<String> {
    let set: BTreeSet<String> = raw
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    set.into_iter().collect()
}

/// Parse a named asset reference into scheme, location, and optional integrity digest.
pub fn parse_asset_reference(asset: &str) -> Result<AssetReference, String> {
    if asset.is_empty() || asset.trim().is_empty() || asset != asset.trim() {
        return Err("a named asset must be a non-empty trimmed string".to_string());
    }
    if asset.contains('\0') {
        return Err("a named asset must not contain NUL bytes".to_string());
    }
    let (location, expected_digest) = match asset.rsplit_once('#') {
        Some((loc, frag)) if !loc.is_empty() => {
            if let Some(hex) = parse_integrity_fragment(frag) {
                (loc.to_string(), Some(format!("sha256:{hex}")))
            } else {
                (asset.to_string(), None)
            }
        }
        _ => (asset.to_string(), None),
    };

    if let Some((raw_scheme, rest)) = split_uri_scheme(&location) {
        let scheme = raw_scheme.to_ascii_lowercase();
        if scheme == "file" {
            let path_part = rest.strip_prefix("//").unwrap_or(rest);
            // Strip authority if present (file://localhost/path or file:///path)
            let raw_path = if rest.starts_with("//") {
                if let Some(idx) = path_part.find('/') {
                    &path_part[idx..]
                } else {
                    ""
                }
            } else {
                path_part
            };
            let decoded = percent_decode_str(raw_path)
                .decode_utf8_lossy()
                .into_owned();
            return Ok(AssetReference {
                raw: asset.to_string(),
                scheme: "file".to_string(),
                location: decoded,
                expected_digest,
            });
        }
        return Ok(AssetReference {
            raw: asset.to_string(),
            scheme,
            location,
            expected_digest,
        });
    }

    Ok(AssetReference {
        raw: asset.to_string(),
        scheme: "file".to_string(),
        location,
        expected_digest,
    })
}

fn parse_integrity_fragment(fragment: &str) -> Option<&str> {
    let rest = fragment
        .strip_prefix("sha256=")
        .or_else(|| fragment.strip_prefix("sha256:"))?;
    if is_lowercase_sha256_hex(rest) {
        Some(rest)
    } else {
        None
    }
}

fn split_uri_scheme(input: &str) -> Option<(&str, &str)> {
    let colon = input.find(':')?;
    let scheme = &input[..colon];
    let bytes = scheme.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_alphabetic() {
        return None;
    }
    if !bytes[1..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        return None;
    }
    Some((scheme, &input[colon + 1..]))
}

/// Boundary-aware prefix match matching `stage_executor._within_prefix`.
pub fn within_prefix(asset: &str, prefix: &str) -> bool {
    if asset == prefix {
        return true;
    }
    if prefix.ends_with('/') {
        asset.starts_with(prefix)
    } else {
        asset
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with('/'))
    }
}

/// Reject `..` path traversal across every scheme (`file`, `http`, `https`, etc.),
/// including single- and multi-encoded forms like `%2e%2e`, `%252e%252e`, and `%2f`/`%5c`.
fn contains_parent_traversal(location: &str) -> bool {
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

fn classify_reqwest_stage_error(
    err: &reqwest::Error,
    raw_asset: &str,
    context: &str,
) -> StageError {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(cur) = source {
        let msg = cur.to_string();
        if msg.contains(REDIRECT_REFUSED_MARKER) {
            return StageError::Refused(format!("asset {raw_asset:?}: {msg}"));
        }
        source = cur.source();
    }
    StageError::Inconclusive(format!("asset {raw_asset:?} {context}: {err}"))
}

/// Compute a collision-free, filesystem-safe asset key matching `stage_executor._asset_key`.
pub fn asset_key(asset: &str) -> String {
    let fingerprint = &sha256_hex(asset.as_bytes())[..32];
    let before_hash = asset.split('#').next().unwrap_or(asset);
    let raw_name = before_hash
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or("");
    let mut sanitized = String::with_capacity(raw_name.len());
    let mut prev_dash = false;
    for ch in raw_name.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
            sanitized.push(ch);
            prev_dash = false;
        } else if !prev_dash {
            sanitized.push('-');
            prev_dash = true;
        }
    }
    let tail_start = sanitized.len().saturating_sub(48);
    let tail = sanitized[tail_start..].trim_matches('-');
    if tail.is_empty() {
        fingerprint.to_string()
    } else {
        format!("{fingerprint}-{tail}")
    }
}

fn validate_cell_directory(cell_id: &str) -> Result<&str, String> {
    if cell_id.is_empty() || cell_id.trim().is_empty() || cell_id != cell_id.trim() {
        return Err("a cell ID must be a non-empty trimmed string".to_string());
    }
    if cell_id.contains('\0')
        || cell_id.contains('/')
        || cell_id.contains('\\')
        || matches!(cell_id, "." | "..")
    {
        return Err("a cell ID must not contain path separators".to_string());
    }
    Ok(cell_id)
}

pub fn create_private_dir_all(path: &Path) -> std::io::Result<()> {
    let mut missing = Vec::new();
    let mut cursor = path;
    while !cursor.exists() {
        missing.push(cursor.to_path_buf());
        match cursor.parent() {
            Some(parent) if parent != cursor => cursor = parent,
            _ => break,
        }
    }
    for dir in missing.into_iter().rev() {
        match fs::create_dir(&dir) {
            Ok(()) => {
                fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))?;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

/// Read back every byte from disk and compute `sha256:<64 hex>`.
fn digest_file(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; CHUNK_BYTES];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("sha256:{}", hex_encode(&hasher.finalize())))
}

/// Validate a local file path has NO symlinks at any intermediate or final component.
fn validate_real_local_file_path(reference: &AssetReference) -> Result<PathBuf, StageError> {
    let path = Path::new(&reference.location);
    if !path.is_absolute() {
        return Err(StageError::Refused(format!(
            "asset {:?} must name an absolute path",
            reference.raw
        )));
    }
    let mut walked = PathBuf::new();
    for component in path.components() {
        match component {
            Component::RootDir => walked.push("/"),
            Component::Normal(part) => {
                walked.push(part);
                match fs::symlink_metadata(&walked) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() {
                            return Err(StageError::Refused(format!(
                                "asset {:?} is reached through the symbolic link {}; only real files can be staged",
                                reference.raw,
                                walked.display()
                            )));
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                        return Err(StageError::Refused(format!(
                            "asset {:?} does not exist on this host",
                            reference.raw
                        )));
                    }
                    Err(err) => {
                        return Err(StageError::Inconclusive(format!(
                            "could not read asset {:?}: {err}",
                            reference.raw
                        )));
                    }
                }
            }
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(StageError::Refused(format!(
                    "asset {:?} must not traverse out of its declared source",
                    reference.raw
                )));
            }
            Component::Prefix(_) => {
                return Err(StageError::Refused(format!(
                    "asset {:?} has an unsupported path prefix",
                    reference.raw
                )));
            }
        }
    }
    let meta = fs::symlink_metadata(&walked).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            StageError::Refused(format!(
                "asset {:?} does not exist on this host",
                reference.raw
            ))
        } else {
            StageError::Inconclusive(format!("could not read asset {:?}: {err}", reference.raw))
        }
    })?;
    if !meta.file_type().is_file() {
        return Err(StageError::Refused(format!(
            "asset {:?} is not a regular file; only files can be staged",
            reference.raw
        )));
    }
    Ok(walked)
}

#[derive(Debug)]
struct AssetPaths {
    published: PathBuf,
    partial: PathBuf,
    quarantined: PathBuf,
}

#[derive(Clone)]
pub struct LocalAssetStageExecutor {
    root: PathBuf,
    allowed_prefixes: Vec<String>,
    http_client: reqwest::Client,
}

impl LocalAssetStageExecutor {
    pub fn new(root: PathBuf, allowed_prefixes: Vec<String>) -> Result<Self, String> {
        if !root.is_absolute() {
            return Err("a cell stage root must be an absolute path".to_string());
        }
        let cleaned: BTreeSet<String> = allowed_prefixes
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        let allowed_prefixes: Vec<String> = cleaned.into_iter().collect();
        let redirect_prefixes = allowed_prefixes.clone();
        let redirect_policy = reqwest::redirect::Policy::custom(move |attempt| {
            if attempt.previous().len() >= MAX_STAGE_REDIRECTS {
                return attempt.error(format!("{REDIRECT_REFUSED_MARKER}: too many redirects"));
            }
            let target_str = attempt.url().as_str().to_string();
            let scheme_ok = matches!(attempt.url().scheme(), "http" | "https");
            let prefix_ok = redirect_prefixes
                .iter()
                .any(|prefix| within_prefix(&target_str, prefix));
            if !scheme_ok || !prefix_ok || contains_parent_traversal(&target_str) {
                return attempt.error(format!(
                    "{REDIRECT_REFUSED_MARKER}: redirect target {target_str:?} is outside declared sources"
                ));
            }
            attempt.follow()
        });
        let http_client = reqwest::Client::builder()
            .timeout(Duration::from_secs(300))
            .redirect(redirect_policy)
            .build()
            .map_err(|e| format!("could not build staging HTTP client: {e}"))?;
        Ok(Self {
            root,
            allowed_prefixes,
            http_client,
        })
    }

    /// Build from `EYVAN_CELL_STAGE_DIR` / `EYVAN_CELL_STAGE_SOURCES`, returning
    /// `None` when no source prefixes are declared (empty allowlist = off switch -> 501).
    pub fn from_environment(default_root: PathBuf) -> Result<Option<Self>, String> {
        let raw_sources = std::env::var(STAGE_SOURCES_ENVIRONMENT).unwrap_or_default();
        let allowed = parse_stage_sources(&raw_sources);
        if allowed.is_empty() {
            return Ok(None);
        }
        let root_str = std::env::var(STAGE_DIRECTORY_ENVIRONMENT)
            .ok()
            .filter(|s| !s.trim().is_empty());
        let root_path = match root_str {
            Some(s) => PathBuf::from(s),
            None => default_root,
        };
        let resolved = if root_path.is_absolute() {
            root_path
        } else {
            std::env::current_dir()
                .map_err(|e| format!("cannot resolve stage root: {e}"))?
                .join(root_path)
        };
        Ok(Some(Self::new(resolved, allowed)?))
    }

    pub fn allowed_prefixes(&self) -> &[String] {
        &self.allowed_prefixes
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn paths(&self, cell_id: &str, asset: &str) -> Result<AssetPaths, String> {
        let cell_dir = validate_cell_directory(cell_id)?;
        let cell_root = self.root.join(cell_dir);
        let key = asset_key(asset);
        Ok(AssetPaths {
            published: cell_root.join("assets").join(&key),
            partial: cell_root.join("partial").join(format!("{key}.part")),
            quarantined: cell_root.join("quarantine").join(&key),
        })
    }

    fn resolve_reference(&self, asset: &str) -> Result<AssetReference, StageError> {
        let reference = parse_asset_reference(asset).map_err(StageError::Refused)?;
        if !self
            .allowed_prefixes
            .iter()
            .any(|prefix| within_prefix(asset, prefix))
        {
            return Err(StageError::Refused(format!(
                "asset {asset:?} matches no declared stage source on this host; set {STAGE_SOURCES_ENVIRONMENT} to the prefixes this fleet may fetch"
            )));
        }
        if contains_parent_traversal(asset) || contains_parent_traversal(&reference.location) {
            return Err(StageError::Refused(format!(
                "asset {asset:?} must not traverse out of its declared source"
            )));
        }
        if !matches!(reference.scheme.as_str(), "file" | "http" | "https") {
            return Err(StageError::Refused(format!(
                "this host cannot fetch {}:// assets",
                reference.scheme
            )));
        }
        Ok(reference)
    }

    async fn source_size(&self, reference: &AssetReference) -> Result<u64, StageError> {
        match reference.scheme.as_str() {
            "file" => {
                let path = validate_real_local_file_path(reference)?;
                let meta = fs::metadata(&path).map_err(|err| {
                    if err.kind() == std::io::ErrorKind::NotFound {
                        StageError::Refused(format!(
                            "asset {:?} does not exist on this host",
                            reference.raw
                        ))
                    } else {
                        StageError::Inconclusive(format!(
                            "could not read asset {:?}: {err}",
                            reference.raw
                        ))
                    }
                })?;
                Ok(meta.len())
            }
            "http" | "https" => {
                let response = self
                    .http_client
                    .head(&reference.location)
                    .send()
                    .await
                    .map_err(|err| {
                        classify_reqwest_stage_error(&err, &reference.raw, "could not be reached")
                    })?;
                let status = response.status();
                if status.as_u16() >= 400 {
                    return Err(classify_http_error(status, &reference.raw));
                }
                let header = response
                    .headers()
                    .get(CONTENT_LENGTH)
                    .and_then(|v| v.to_str().ok())
                    .map(str::trim);
                match header.and_then(|s| s.parse::<u64>().ok()) {
                    Some(len) => Ok(len),
                    None => Err(StageError::Refused(format!(
                        "asset {:?} declares no content length, so the fetch cannot be bounded",
                        reference.raw
                    ))),
                }
            }
            other => Err(StageError::Refused(format!(
                "this host cannot fetch {other}:// assets"
            ))),
        }
    }

    pub async fn measure(&self, cell_id: &str, asset: &str, max_bytes: u64) -> AssetStageResult {
        let reference = match self.resolve_reference(asset) {
            Ok(r) => r,
            Err(StageError::Refused(d)) => return AssetStageResult::refused(d),
            Err(StageError::Inconclusive(d)) => return AssetStageResult::inconclusive(d),
        };
        let paths = match self.paths(cell_id, asset) {
            Ok(p) => p,
            Err(d) => return AssetStageResult::refused(d),
        };
        if paths.published.is_file() {
            match fs::metadata(&paths.published) {
                Ok(meta) => {
                    return AssetStageResult::ok(
                        meta.len(),
                        None,
                        format!(
                            "already staged on this host; this cell may admit {max_bytes} bytes"
                        ),
                        Some(paths.published.to_string_lossy().into_owned()),
                    );
                }
                Err(err) => {
                    return AssetStageResult::inconclusive(format!(
                        "could not inspect staged asset: {err}"
                    ));
                }
            }
        }
        match self.source_size(&reference).await {
            Ok(declared) => AssetStageResult::ok(
                declared,
                None,
                format!("the source declares {declared} bytes; this cell may admit {max_bytes}"),
                None,
            ),
            Err(StageError::Refused(d)) => AssetStageResult::refused(d),
            Err(StageError::Inconclusive(d)) => AssetStageResult::inconclusive(d),
        }
    }

    pub async fn stage(&self, cell_id: &str, asset: &str, max_bytes: u64) -> AssetStageResult {
        let reference = match self.resolve_reference(asset) {
            Ok(r) => r,
            Err(StageError::Refused(d)) => return AssetStageResult::refused(d),
            Err(StageError::Inconclusive(d)) => return AssetStageResult::inconclusive(d),
        };
        let paths = match self.paths(cell_id, asset) {
            Ok(p) => p,
            Err(d) => return AssetStageResult::refused(d),
        };
        if paths.published.is_file() {
            return self.verify_published(
                &reference,
                &paths,
                max_bytes,
                "already staged on this host",
            );
        }
        self.fetch(&reference, &paths, max_bytes).await
    }

    pub fn evict(&self, cell_id: &str, asset: &str) -> AssetStageResult {
        let paths = match self.paths(cell_id, asset) {
            Ok(p) => p,
            Err(d) => return AssetStageResult::refused(d),
        };
        let mut freed: u64 = 0;
        for path in [&paths.published, &paths.partial, &paths.quarantined] {
            if !path.exists() {
                continue;
            }
            match fs::metadata(path) {
                Ok(meta) => freed = freed.saturating_add(meta.len()),
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => {
                    return AssetStageResult::inconclusive(format!(
                        "could not remove {asset:?}: {err}"
                    ));
                }
            }
            if let Err(err) = fs::remove_file(path) {
                if err.kind() != std::io::ErrorKind::NotFound {
                    return AssetStageResult::inconclusive(format!(
                        "could not remove {asset:?}: {err}"
                    ));
                }
            }
        }
        AssetStageResult::ok(freed, None, format!("removed {freed} bytes"), None)
    }

    fn verify_published(
        &self,
        reference: &AssetReference,
        paths: &AssetPaths,
        max_bytes: u64,
        detail: &str,
    ) -> AssetStageResult {
        let observed = match fs::metadata(&paths.published) {
            Ok(m) => m.len(),
            Err(err) => {
                return AssetStageResult::inconclusive(format!("could not read staged file: {err}"))
            }
        };
        if observed > max_bytes {
            return AssetStageResult::refused(format!(
                "asset holds {observed} bytes; this cell may admit {max_bytes}"
            ));
        }
        let digest = match digest_file(&paths.published) {
            Ok(d) => d,
            Err(err) => {
                return AssetStageResult::inconclusive(format!("could not hash staged file: {err}"))
            }
        };
        if let Some(ref expected) = reference.expected_digest {
            if expected != &digest {
                return self.quarantine(reference, &paths.published, paths, &digest);
            }
        }
        AssetStageResult::ok(
            observed,
            Some(digest),
            detail,
            Some(paths.published.to_string_lossy().into_owned()),
        )
    }

    async fn fetch(
        &self,
        reference: &AssetReference,
        paths: &AssetPaths,
        max_bytes: u64,
    ) -> AssetStageResult {
        let declared = match self.source_size(reference).await {
            Ok(size) => size,
            Err(StageError::Refused(d)) => return AssetStageResult::refused(d),
            Err(StageError::Inconclusive(d)) => return AssetStageResult::inconclusive(d),
        };
        if declared > max_bytes {
            return AssetStageResult::refused(format!(
                "asset needs {declared} bytes; this cell may admit {max_bytes}"
            ));
        }
        if let Some(parent) = paths.partial.parent() {
            if let Err(err) = create_private_dir_all(parent) {
                return AssetStageResult::inconclusive(format!(
                    "could not create partial dir: {err}"
                ));
            }
        }
        if let Some(parent) = paths.published.parent() {
            if let Err(err) = create_private_dir_all(parent) {
                return AssetStageResult::inconclusive(format!(
                    "could not create assets dir: {err}"
                ));
            }
        }
        let mut resume = if paths.partial.is_file() {
            fs::metadata(&paths.partial).map(|m| m.len()).unwrap_or(0)
        } else {
            0
        };
        if resume > declared {
            resume = 0;
        }
        let written = if resume == declared && declared > 0 {
            declared
        } else {
            match self
                .transfer(reference, &paths.partial, resume, max_bytes)
                .await
            {
                Ok(n) => n,
                Err(StageError::Refused(d)) => return AssetStageResult::refused(d),
                Err(StageError::Inconclusive(d)) => return AssetStageResult::inconclusive(d),
            }
        };

        if written > max_bytes {
            let _ = fs::remove_file(&paths.partial);
            return AssetStageResult::refused(format!(
                "asset exceeded the {max_bytes} byte bound it was admitted under"
            ));
        }
        if written != declared {
            return AssetStageResult::inconclusive(format!(
                "transferred {written} of {declared} bytes; the partial copy is resumable"
            ));
        }
        let digest = match digest_file(&paths.partial) {
            Ok(d) => d,
            Err(err) => {
                return AssetStageResult::inconclusive(format!(
                    "could not verify transferred bytes on disk: {err}"
                ));
            }
        };
        if let Some(ref expected) = reference.expected_digest {
            if expected != &digest {
                return self.quarantine(reference, &paths.partial, paths, &digest);
            }
        }
        if let Err(err) = fs::rename(&paths.partial, &paths.published) {
            return AssetStageResult::inconclusive(format!(
                "could not publish staged asset: {err}"
            ));
        }
        AssetStageResult::ok(
            written,
            Some(digest),
            "staged",
            Some(paths.published.to_string_lossy().into_owned()),
        )
    }

    async fn transfer(
        &self,
        reference: &AssetReference,
        partial: &Path,
        offset: u64,
        max_bytes: u64,
    ) -> Result<u64, StageError> {
        match reference.scheme.as_str() {
            "file" => self.transfer_file(reference, partial, offset, max_bytes),
            "http" | "https" => {
                self.transfer_http(reference, partial, offset, max_bytes)
                    .await
            }
            other => Err(StageError::Refused(format!(
                "this host cannot fetch {other}:// assets"
            ))),
        }
    }

    fn transfer_file(
        &self,
        reference: &AssetReference,
        partial: &Path,
        offset: u64,
        max_bytes: u64,
    ) -> Result<u64, StageError> {
        let src_path = validate_real_local_file_path(reference)?;
        let mut src = File::open(&src_path).map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                StageError::Refused(format!(
                    "asset {:?} does not exist on this host",
                    reference.raw
                ))
            } else {
                StageError::Inconclusive(format!("could not open asset {:?}: {err}", reference.raw))
            }
        })?;
        src.seek(SeekFrom::Start(offset)).map_err(|err| {
            StageError::Inconclusive(format!("could not seek asset {:?}: {err}", reference.raw))
        })?;
        if offset > 0 && !partial.is_file() {
            return Err(StageError::Inconclusive(
                "the source resumed a transfer this host holds no partial copy of".to_string(),
            ));
        }
        let mut dst = open_partial_for_write(partial, offset)?;
        let mut written = offset;
        let mut buf = vec![0u8; CHUNK_BYTES];
        let copy_res: std::io::Result<()> = (|| {
            loop {
                let n = src.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                dst.write_all(&buf[..n])?;
                written = written.saturating_add(n as u64);
                if written > max_bytes {
                    break;
                }
            }
            Ok(())
        })();
        // Always flush & fsync resume point before propagating any failure.
        let sync_res = dst.flush().and_then(|()| dst.sync_all());
        copy_res
            .map_err(|err| StageError::Inconclusive(format!("asset transfer failed: {err}")))?;
        sync_res.map_err(|err| {
            StageError::Inconclusive(format!("could not fsync partial asset: {err}"))
        })?;
        Ok(written)
    }

    async fn transfer_http(
        &self,
        reference: &AssetReference,
        partial: &Path,
        offset: u64,
        max_bytes: u64,
    ) -> Result<u64, StageError> {
        let mut req = self.http_client.get(&reference.location);
        if offset > 0 {
            req = req.header(RANGE, format!("bytes={offset}-"));
        }
        let response = req
            .send()
            .await
            .map_err(|err| classify_reqwest_stage_error(&err, &reference.raw, "transfer failed"))?;
        let status = response.status();
        if status.as_u16() >= 400 {
            return Err(classify_http_error(status, &reference.raw));
        }
        let started_offset = if status == StatusCode::PARTIAL_CONTENT {
            offset
        } else {
            0
        };
        if started_offset > 0 && !partial.is_file() {
            return Err(StageError::Inconclusive(
                "the source resumed a transfer this host holds no partial copy of".to_string(),
            ));
        }
        let mut dst = open_partial_for_write(partial, started_offset)?;
        let mut written = started_offset;
        let mut stream = response.bytes_stream();
        let mut stream_err: Option<String> = None;

        while let Some(item) = stream.next().await {
            match item {
                Ok(chunk) => {
                    if let Err(err) = dst.write_all(&chunk) {
                        stream_err = Some(format!("could not write partial asset: {err}"));
                        break;
                    }
                    written = written.saturating_add(chunk.len() as u64);
                    if written > max_bytes {
                        break;
                    }
                }
                Err(err) => {
                    stream_err = Some(format!("asset {:?} transfer failed: {err}", reference.raw));
                    break;
                }
            }
        }
        // Flush and fsync resume checkpoint unconditionally before propagating error.
        let sync_res = dst.flush().and_then(|()| dst.sync_all());
        if let Some(msg) = stream_err {
            return Err(StageError::Inconclusive(msg));
        }
        sync_res.map_err(|err| {
            StageError::Inconclusive(format!("could not fsync partial asset: {err}"))
        })?;
        Ok(written)
    }

    fn quarantine(
        &self,
        reference: &AssetReference,
        source: &Path,
        paths: &AssetPaths,
        observed_digest: &str,
    ) -> AssetStageResult {
        if let Some(parent) = paths.quarantined.parent() {
            if let Err(err) = create_private_dir_all(parent) {
                return AssetStageResult::inconclusive(format!(
                    "could not create quarantine directory: {err}"
                ));
            }
        }
        if let Err(err) = fs::rename(source, &paths.quarantined) {
            return AssetStageResult::inconclusive(format!(
                "could not quarantine corrupt asset: {err}"
            ));
        }
        let expected = reference.expected_digest.as_deref().unwrap_or("");
        AssetStageResult::refused(format!(
            "asset declared {expected} and observed {observed_digest}; the bytes were quarantined at {} and not served",
            paths.quarantined.display()
        ))
    }
}

fn open_partial_for_write(partial: &Path, offset: u64) -> Result<File, StageError> {
    let mut file = if offset > 0 {
        OpenOptions::new().read(true).write(true).open(partial)
    } else {
        OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(partial)
    }
    .map_err(|err| StageError::Inconclusive(format!("could not open partial file: {err}")))?;
    file.seek(SeekFrom::Start(offset))
        .and_then(|_| file.set_len(offset))
        .map_err(|err| {
            StageError::Inconclusive(format!("could not prepare partial file: {err}"))
        })?;
    Ok(file)
}

fn classify_http_error(status: StatusCode, raw: &str) -> StageError {
    let code = status.as_u16();
    if (400..500).contains(&code) {
        StageError::Refused(format!("asset {raw:?} was rejected with HTTP {code}"))
    } else {
        StageError::Inconclusive(format!("asset {raw:?} could not be read: HTTP {code}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let mut bytes = [0u8; 8];
        getrandom::fill(&mut bytes).unwrap();
        let base = fs::canonicalize(std::env::temp_dir()).unwrap_or_else(|_| std::env::temp_dir());
        let dir = base.join(format!("eyvan-stage-test-{label}-{}", hex_encode(&bytes)));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn stages_verifies_quarantines_and_enforces_allowlist_and_symlinks() {
        let tmp = unique_temp_dir("full");
        let assets_dir = tmp.join("assets");
        let outside_dir = tmp.join("outside");
        let disk_dir = tmp.join("worker-disk");
        fs::create_dir_all(&assets_dir).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();

        let payload = b"eyvan-staged-dataset-payload-0123456789";
        let good_file = assets_dir.join("shard.bin");
        fs::write(&good_file, payload).unwrap();

        let outside_file = outside_dir.join("secret.bin");
        fs::write(&outside_file, b"forbidden").unwrap();
        symlink(&outside_dir, assets_dir.join("linkdir")).unwrap();

        let stager = LocalAssetStageExecutor::new(
            disk_dir.clone(),
            vec![assets_dir.to_string_lossy().into_owned()],
        )
        .unwrap();

        // 1. Measure + Stage + Evict happy path
        let expected_digest = format!("sha256:{}", sha256_hex(payload));
        let asset_with_hash = format!("{}#{}", good_file.display(), expected_digest);
        let m = stager.measure("cell-a", &asset_with_hash, 1024).await;
        assert_eq!(m.verdict, CellStageVerdict::Ok);
        assert_eq!(m.size_bytes, payload.len() as u64);

        let s = stager.stage("cell-a", &asset_with_hash, 1024).await;
        assert_eq!(s.verdict, CellStageVerdict::Ok);
        assert_eq!(s.size_bytes, payload.len() as u64);
        assert_eq!(s.digest.as_deref(), Some(expected_digest.as_str()));
        assert!(Path::new(s.path.as_deref().unwrap()).is_file());

        // 2. Evict removes bytes
        let e = stager.evict("cell-a", &asset_with_hash);
        assert_eq!(e.verdict, CellStageVerdict::Ok);
        assert!(!Path::new(s.path.as_deref().unwrap()).exists());

        // 3. Outside allowlist refused
        let denied = stager
            .stage("cell-a", &outside_file.to_string_lossy(), 1024)
            .await;
        assert_eq!(denied.verdict, CellStageVerdict::Refused);
        assert!(denied.detail.contains("matches no declared stage source"));

        // 4. Traversal out of prefix refused
        let traversal = format!("{}/../outside/secret.bin", assets_dir.display());
        let trav_res = stager.stage("cell-a", &traversal, 1024).await;
        assert_eq!(trav_res.verdict, CellStageVerdict::Refused);
        assert!(trav_res
            .detail
            .contains("traverse out of its declared source"));

        // 5. Intermediate symlink refused
        let via_link = assets_dir.join("linkdir").join("secret.bin");
        let link_res = stager
            .stage("cell-a", &via_link.to_string_lossy(), 1024)
            .await;
        assert_eq!(link_res.verdict, CellStageVerdict::Refused);
        assert!(link_res.detail.contains("symbolic link"));

        // 6. Byte bound enforced
        let too_big = stager
            .stage("cell-a", &good_file.to_string_lossy(), 5)
            .await;
        assert_eq!(too_big.verdict, CellStageVerdict::Refused);

        // 7. Digest mismatch quarantines instead of publishing or deleting
        let bad_hash = format!("{}#sha256:{}", good_file.display(), "0".repeat(64));
        let quar = stager.stage("cell-a", &bad_hash, 1024).await;
        assert_eq!(quar.verdict, CellStageVerdict::Refused);
        assert!(quar.detail.contains("quarantined"));
        let quarantine_dir = disk_dir.join("cell-a").join("quarantine");
        let quarantined_files: Vec<_> = fs::read_dir(&quarantine_dir)
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert_eq!(quarantined_files.len(), 1);
        assert_eq!(fs::read(quarantined_files[0].path()).unwrap(), payload);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn within_prefix_requires_segment_boundary() {
        assert!(within_prefix("/data/public/a.bin", "/data/public"));
        assert!(!within_prefix("/data/publicly/a.bin", "/data/public"));
        assert!(within_prefix(
            "https://cdn.example.com/a",
            "https://cdn.example.com"
        ));
        assert!(!within_prefix(
            "https://cdn.example.com-evil/a",
            "https://cdn.example.com"
        ));
    }

    #[tokio::test]
    async fn refuses_percent_encoded_traversal_on_http_and_file_assets() {
        let tmp = unique_temp_dir("pct-trav");
        let disk_dir = tmp.join("disk");
        let stager = LocalAssetStageExecutor::new(
            disk_dir,
            vec!["https://cdn.example.com/assets".to_string()],
        )
        .unwrap();

        for bad in [
            "https://cdn.example.com/assets/%2e%2e/secret.bin",
            "https://cdn.example.com/assets/%2E%2E/secret.bin",
            "https://cdn.example.com/assets/%252e%252e/secret.bin",
            "https://cdn.example.com/assets/..%2fsecret.bin",
            "https://cdn.example.com/assets/..%5csecret.bin",
        ] {
            let res = stager.measure("cell-a", bad, 1024).await;
            assert_eq!(
                res.verdict,
                CellStageVerdict::Refused,
                "expected refusal for {bad}"
            );
            assert!(res.detail.contains("traverse out of its declared source"));
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
