// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Managed cell-asset staging with strict allowlist, bounded streaming,
//! fsynced resume checkpoints, disk read-back SHA-256 verification, and quarantine.

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use crate::executor::sanitize_slug;
#[cfg(test)]
use crate::models::hex_encode;
use crate::models::{
    is_lowercase_sha256_hex, sha256_file_hex, sha256_hex, CellStageVerdict, MAX_STAGE_DETAIL_LENGTH,
};
use eyvan_common::path::contains_parent_traversal;
use futures_util::StreamExt;
use percent_encoding::percent_decode_str;
use reqwest::header::{CONTENT_LENGTH, RANGE};
use reqwest::StatusCode;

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
    fn build(
        verdict: CellStageVerdict,
        size_bytes: u64,
        digest: Option<String>,
        detail: impl Into<String>,
        path: Option<String>,
    ) -> Self {
        let d = detail.into();
        let detail = if d.chars().count() <= MAX_STAGE_DETAIL_LENGTH {
            d
        } else {
            d.chars().take(MAX_STAGE_DETAIL_LENGTH).collect()
        };
        Self {
            verdict,
            size_bytes,
            digest,
            detail,
            path,
        }
    }
    pub fn ok(
        size: u64,
        digest: Option<String>,
        detail: impl Into<String>,
        path: Option<String>,
    ) -> Self {
        Self::build(CellStageVerdict::Ok, size, digest, detail, path)
    }
    pub fn refused(detail: impl Into<String>) -> Self {
        Self::build(CellStageVerdict::Refused, 0, None, detail, None)
    }
    pub fn inconclusive(detail: impl Into<String>) -> Self {
        Self::build(CellStageVerdict::Inconclusive, 0, None, detail, None)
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

fn refused(m: impl Into<String>) -> StageError {
    StageError::Refused(m.into())
}
fn inconclusive(m: impl Into<String>) -> StageError {
    StageError::Inconclusive(m.into())
}

impl From<StageError> for AssetStageResult {
    fn from(err: StageError) -> Self {
        match err {
            StageError::Refused(d) => Self::refused(d),
            StageError::Inconclusive(d) => Self::inconclusive(d),
        }
    }
}

pub fn parse_stage_sources(raw: &str) -> Vec<String> {
    raw.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

pub fn parse_asset_reference(asset: &str) -> Result<AssetReference, String> {
    if asset.is_empty() || asset.trim().is_empty() || asset != asset.trim() {
        return Err("a named asset must be a non-empty trimmed string".into());
    }
    if asset.contains('\0') {
        return Err("a named asset must not contain NUL bytes".into());
    }
    let (location, expected_digest) = match asset.rsplit_once('#') {
        Some((loc, frag)) if !loc.is_empty() => match frag
            .strip_prefix("sha256=")
            .or_else(|| frag.strip_prefix("sha256:"))
            .filter(|h| is_lowercase_sha256_hex(h))
        {
            Some(hex) => (loc.to_string(), Some(format!("sha256:{hex}"))),
            None => (asset.to_string(), None),
        },
        _ => (asset.to_string(), None),
    };
    if let Some((raw_scheme, rest)) = split_uri_scheme(&location) {
        let scheme = raw_scheme.to_ascii_lowercase();
        let location = if scheme == "file" {
            let p = rest.strip_prefix("//").unwrap_or(rest);
            let raw_path = if rest.starts_with("//") {
                p.find('/').map_or("", |i| &p[i..])
            } else {
                p
            };
            percent_decode_str(raw_path)
                .decode_utf8_lossy()
                .into_owned()
        } else {
            location
        };
        return Ok(AssetReference {
            raw: asset.into(),
            scheme,
            location,
            expected_digest,
        });
    }
    Ok(AssetReference {
        raw: asset.into(),
        scheme: "file".into(),
        location,
        expected_digest,
    })
}

fn split_uri_scheme(input: &str) -> Option<(&str, &str)> {
    let (scheme, rest) = input.split_once(':')?;
    let b = scheme.as_bytes();
    let ok = !b.is_empty()
        && b[0].is_ascii_alphabetic()
        && b[1..]
            .iter()
            .all(|&c| c.is_ascii_alphanumeric() || matches!(c, b'+' | b'-' | b'.'));
    ok.then_some((scheme, rest))
}

pub fn within_prefix(asset: &str, prefix: &str) -> bool {
    asset == prefix
        || if prefix.ends_with('/') {
            asset.starts_with(prefix)
        } else {
            asset
                .strip_prefix(prefix)
                .is_some_and(|r| r.starts_with('/'))
        }
}

fn classify_reqwest_stage_error(err: &reqwest::Error, raw: &str, ctx: &str) -> StageError {
    let mut src: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(cur) = src {
        let msg = cur.to_string();
        if msg.contains(REDIRECT_REFUSED_MARKER) {
            return refused(format!("asset {raw:?}: {msg}"));
        }
        src = cur.source();
    }
    inconclusive(format!("asset {raw:?} {ctx}: {err}"))
}

pub fn asset_key(asset: &str) -> String {
    let fp = &sha256_hex(asset.as_bytes())[..32];
    let raw_name = asset
        .split('#')
        .next()
        .unwrap_or(asset)
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or("");
    let sanitized = sanitize_slug(raw_name);
    let tail = sanitized[sanitized.len().saturating_sub(48)..].trim_matches('-');
    if tail.is_empty() {
        fp.into()
    } else {
        format!("{fp}-{tail}")
    }
}

fn validate_cell_directory(cell_id: &str) -> Result<&str, String> {
    if cell_id.is_empty() || cell_id.trim().is_empty() || cell_id != cell_id.trim() {
        return Err("a cell ID must be a non-empty trimmed string".into());
    }
    if cell_id.contains(['\0', '/', '\\']) || matches!(cell_id, "." | "..") {
        return Err("a cell ID must not contain path separators".into());
    }
    Ok(cell_id)
}

pub fn create_private_dir_all(path: &Path) -> std::io::Result<()> {
    let mut missing = Vec::new();
    let mut cursor = path;
    while !cursor.exists() {
        missing.push(cursor.to_path_buf());
        match cursor.parent() {
            Some(p) if p != cursor => cursor = p,
            _ => break,
        }
    }
    for dir in missing.into_iter().rev() {
        match fs::create_dir(&dir) {
            Ok(()) => fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))?,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn digest_file(path: &Path) -> std::io::Result<String> {
    Ok(format!("sha256:{}", sha256_file_hex(path)?))
}

fn map_local_io_err(raw: &str, err: std::io::Error) -> StageError {
    if err.kind() == std::io::ErrorKind::NotFound {
        refused(format!("asset {raw:?} does not exist on this host"))
    } else {
        inconclusive(format!("could not read asset {raw:?}: {err}"))
    }
}

fn validate_real_local_file_path(r: &AssetReference) -> Result<(PathBuf, u64), StageError> {
    let path = Path::new(&r.location);
    if !path.is_absolute() {
        return Err(refused(format!(
            "asset {:?} must name an absolute path",
            r.raw
        )));
    }
    let mut walked = PathBuf::new();
    let mut last_meta = None;
    for comp in path.components() {
        match comp {
            Component::RootDir => walked.push("/"),
            Component::Normal(part) => {
                walked.push(part);
                let meta =
                    fs::symlink_metadata(&walked).map_err(|e| map_local_io_err(&r.raw, e))?;
                if meta.file_type().is_symlink() {
                    return Err(refused(format!(
                        "asset {:?} is reached through the symbolic link {}; only real files can be staged",
                        r.raw, walked.display()
                    )));
                }
                last_meta = Some(meta);
            }
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(refused(format!(
                    "asset {:?} must not traverse out of its declared source",
                    r.raw
                )))
            }
            Component::Prefix(_) => {
                return Err(refused(format!(
                    "asset {:?} has an unsupported path prefix",
                    r.raw
                )))
            }
        }
    }
    let meta = match last_meta {
        Some(m) => m,
        None => fs::symlink_metadata(&walked).map_err(|e| map_local_io_err(&r.raw, e))?,
    };
    if !meta.file_type().is_file() {
        return Err(refused(format!(
            "asset {:?} is not a regular file; only files can be staged",
            r.raw
        )));
    }
    Ok((walked, meta.len()))
}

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
            return Err("a cell stage root must be an absolute path".into());
        }
        let allowed_prefixes: Vec<String> = allowed_prefixes
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let redirect_prefixes = allowed_prefixes.clone();
        let policy = reqwest::redirect::Policy::custom(move |attempt| {
            if attempt.previous().len() >= MAX_STAGE_REDIRECTS {
                return attempt.error(format!("{REDIRECT_REFUSED_MARKER}: too many redirects"));
            }
            let target = attempt.url().as_str();
            let ok = matches!(attempt.url().scheme(), "http" | "https")
                && redirect_prefixes.iter().any(|p| within_prefix(target, p))
                && !contains_parent_traversal(target);
            if !ok {
                let msg = format!("{REDIRECT_REFUSED_MARKER}: redirect target {target:?} is outside declared sources");
                return attempt.error(msg);
            }
            attempt.follow()
        });
        let http_client = reqwest::Client::builder()
            .timeout(Duration::from_secs(300))
            .redirect(policy)
            .build()
            .map_err(|e| format!("could not build staging HTTP client: {e}"))?;
        Ok(Self {
            root,
            allowed_prefixes,
            http_client,
        })
    }

    pub fn from_environment(default_root: PathBuf) -> Result<Option<Self>, String> {
        let allowed =
            parse_stage_sources(&std::env::var(STAGE_SOURCES_ENVIRONMENT).unwrap_or_default());
        if allowed.is_empty() {
            return Ok(None);
        }
        let root_path = std::env::var(STAGE_DIRECTORY_ENVIRONMENT)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map_or(default_root, PathBuf::from);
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

    fn paths(&self, cell_id: &str, asset: &str) -> Result<AssetPaths, StageError> {
        let cell_root = self
            .root
            .join(validate_cell_directory(cell_id).map_err(StageError::Refused)?);
        let key = asset_key(asset);
        Ok(AssetPaths {
            published: cell_root.join("assets").join(&key),
            partial: cell_root.join("partial").join(format!("{key}.part")),
            quarantined: cell_root.join("quarantine").join(&key),
        })
    }

    fn resolve_reference(&self, asset: &str) -> Result<AssetReference, StageError> {
        let r = parse_asset_reference(asset).map_err(StageError::Refused)?;
        if !self
            .allowed_prefixes
            .iter()
            .any(|p| within_prefix(asset, p))
        {
            return Err(refused(format!(
                "asset {asset:?} matches no declared stage source on this host; set {STAGE_SOURCES_ENVIRONMENT} to the prefixes this fleet may fetch"
            )));
        }
        if contains_parent_traversal(asset) || contains_parent_traversal(&r.location) {
            return Err(refused(format!(
                "asset {asset:?} must not traverse out of its declared source"
            )));
        }
        if !matches!(r.scheme.as_str(), "file" | "http" | "https") {
            return Err(refused(format!(
                "this host cannot fetch {}:// assets",
                r.scheme
            )));
        }
        Ok(r)
    }

    async fn source_size(&self, r: &AssetReference) -> Result<u64, StageError> {
        match r.scheme.as_str() {
            "file" => Ok(validate_real_local_file_path(r)?.1),
            "http" | "https" => {
                let resp = self
                    .http_client
                    .head(&r.location)
                    .send()
                    .await
                    .map_err(|e| {
                        classify_reqwest_stage_error(&e, &r.raw, "could not be reached")
                    })?;
                if resp.status().as_u16() >= 400 {
                    return Err(classify_http_error(resp.status(), &r.raw));
                }
                resp.headers()
                    .get(CONTENT_LENGTH)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.trim().parse().ok())
                    .ok_or_else(|| {
                        refused(format!(
                            "asset {:?} declares no content length, so the fetch cannot be bounded",
                            r.raw
                        ))
                    })
            }
            other => Err(refused(format!("this host cannot fetch {other}:// assets"))),
        }
    }

    pub async fn measure(&self, cell_id: &str, asset: &str, max_bytes: u64) -> AssetStageResult {
        self.measure_inner(cell_id, asset, max_bytes)
            .await
            .unwrap_or_else(Into::into)
    }

    async fn measure_inner(
        &self,
        cell_id: &str,
        asset: &str,
        max_bytes: u64,
    ) -> Result<AssetStageResult, StageError> {
        let r = self.resolve_reference(asset)?;
        let paths = self.paths(cell_id, asset)?;
        if paths.published.is_file() {
            let meta = fs::metadata(&paths.published)
                .map_err(|e| inconclusive(format!("could not inspect staged asset: {e}")))?;
            let msg = format!("already staged on this host; this cell may admit {max_bytes} bytes");
            return Ok(AssetStageResult::ok(
                meta.len(),
                None,
                msg,
                Some(paths.published.to_string_lossy().into_owned()),
            ));
        }
        let declared = self.source_size(&r).await?;
        Ok(AssetStageResult::ok(
            declared,
            None,
            format!("the source declares {declared} bytes; this cell may admit {max_bytes}"),
            None,
        ))
    }

    pub async fn stage(&self, cell_id: &str, asset: &str, max_bytes: u64) -> AssetStageResult {
        self.stage_inner(cell_id, asset, max_bytes)
            .await
            .unwrap_or_else(Into::into)
    }

    async fn stage_inner(
        &self,
        cell_id: &str,
        asset: &str,
        max_bytes: u64,
    ) -> Result<AssetStageResult, StageError> {
        let r = self.resolve_reference(asset)?;
        let paths = self.paths(cell_id, asset)?;
        if paths.published.is_file() {
            return self.verify_published(&r, &paths, max_bytes, "already staged on this host");
        }
        let declared = self.source_size(&r).await?;
        if declared > max_bytes {
            return Err(refused(format!(
                "asset needs {declared} bytes; this cell may admit {max_bytes}"
            )));
        }
        for parent in [paths.partial.parent(), paths.published.parent()]
            .into_iter()
            .flatten()
        {
            create_private_dir_all(parent)
                .map_err(|e| inconclusive(format!("could not create stage dir: {e}")))?;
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
        } else if r.scheme == "file" {
            self.transfer_file(&r, &paths.partial, resume, max_bytes)?
        } else {
            self.transfer_http(&r, &paths.partial, resume, max_bytes)
                .await?
        };
        if written > max_bytes {
            let _ = fs::remove_file(&paths.partial);
            return Err(refused(format!(
                "asset exceeded the {max_bytes} byte bound it was admitted under"
            )));
        }
        if written != declared {
            return Err(inconclusive(format!(
                "transferred {written} of {declared} bytes; the partial copy is resumable"
            )));
        }
        let digest = digest_file(&paths.partial).map_err(|e| {
            inconclusive(format!("could not verify transferred bytes on disk: {e}"))
        })?;
        if r.expected_digest.as_ref().is_some_and(|exp| exp != &digest) {
            return Ok(self.quarantine(&r, &paths.partial, &paths, &digest));
        }
        fs::rename(&paths.partial, &paths.published)
            .map_err(|e| inconclusive(format!("could not publish staged asset: {e}")))?;
        Ok(AssetStageResult::ok(
            written,
            Some(digest),
            "staged",
            Some(paths.published.to_string_lossy().into_owned()),
        ))
    }

    pub fn evict(&self, cell_id: &str, asset: &str) -> AssetStageResult {
        let paths = match self.paths(cell_id, asset) {
            Ok(p) => p,
            Err(e) => return e.into(),
        };
        let mut freed = 0u64;
        for path in [&paths.published, &paths.partial, &paths.quarantined] {
            if !path.exists() {
                continue;
            }
            match fs::metadata(path) {
                Ok(m) => freed = freed.saturating_add(m.len()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => {
                    return AssetStageResult::inconclusive(format!(
                        "could not remove {asset:?}: {e}"
                    ))
                }
            }
            if let Err(e) = fs::remove_file(path) {
                if e.kind() != std::io::ErrorKind::NotFound {
                    return AssetStageResult::inconclusive(format!(
                        "could not remove {asset:?}: {e}"
                    ));
                }
            }
        }
        AssetStageResult::ok(freed, None, format!("removed {freed} bytes"), None)
    }

    fn verify_published(
        &self,
        r: &AssetReference,
        paths: &AssetPaths,
        max_bytes: u64,
        detail: &str,
    ) -> Result<AssetStageResult, StageError> {
        let observed = fs::metadata(&paths.published)
            .map_err(|e| inconclusive(format!("could not read staged file: {e}")))?
            .len();
        if observed > max_bytes {
            return Err(refused(format!(
                "asset holds {observed} bytes; this cell may admit {max_bytes}"
            )));
        }
        let digest = digest_file(&paths.published)
            .map_err(|e| inconclusive(format!("could not hash staged file: {e}")))?;
        if r.expected_digest.as_ref().is_some_and(|exp| exp != &digest) {
            return Ok(self.quarantine(r, &paths.published, paths, &digest));
        }
        Ok(AssetStageResult::ok(
            observed,
            Some(digest),
            detail,
            Some(paths.published.to_string_lossy().into_owned()),
        ))
    }

    fn transfer_file(
        &self,
        r: &AssetReference,
        partial: &Path,
        offset: u64,
        max_bytes: u64,
    ) -> Result<u64, StageError> {
        let (src_path, _) = validate_real_local_file_path(r)?;
        let mut src = File::open(&src_path).map_err(|e| map_local_io_err(&r.raw, e))?;
        src.seek(SeekFrom::Start(offset))
            .map_err(|e| inconclusive(format!("could not seek asset {:?}: {e}", r.raw)))?;
        let mut dst = open_partial_for_write(partial, offset)?;
        let mut written = offset;
        let mut buf = [0u8; 64 * 1024];
        let copy_res: std::io::Result<()> = (|| {
            while written <= max_bytes {
                let n = src.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                dst.write_all(&buf[..n])?;
                written = written.saturating_add(n as u64);
            }
            Ok(())
        })();
        let sync_res = dst.flush().and_then(|()| dst.sync_all());
        copy_res.map_err(|e| inconclusive(format!("asset transfer failed: {e}")))?;
        sync_res.map_err(|e| inconclusive(format!("could not fsync partial asset: {e}")))?;
        Ok(written)
    }

    async fn transfer_http(
        &self,
        r: &AssetReference,
        partial: &Path,
        offset: u64,
        max_bytes: u64,
    ) -> Result<u64, StageError> {
        let mut req = self.http_client.get(&r.location);
        if offset > 0 {
            req = req.header(RANGE, format!("bytes={offset}-"));
        }
        let resp = req
            .send()
            .await
            .map_err(|e| classify_reqwest_stage_error(&e, &r.raw, "transfer failed"))?;
        if resp.status().as_u16() >= 400 {
            return Err(classify_http_error(resp.status(), &r.raw));
        }
        let start = if resp.status() == StatusCode::PARTIAL_CONTENT {
            offset
        } else {
            0
        };
        let mut dst = open_partial_for_write(partial, start)?;
        let mut written = start;
        let mut stream = resp.bytes_stream();
        let mut stream_err = None;
        while let Some(item) = stream.next().await {
            match item {
                Ok(chunk) => {
                    if let Err(e) = dst.write_all(&chunk) {
                        stream_err = Some(format!("could not write partial asset: {e}"));
                        break;
                    }
                    written = written.saturating_add(chunk.len() as u64);
                    if written > max_bytes {
                        break;
                    }
                }
                Err(e) => {
                    stream_err = Some(format!("asset {:?} transfer failed: {e}", r.raw));
                    break;
                }
            }
        }
        let sync_res = dst.flush().and_then(|()| dst.sync_all());
        if let Some(msg) = stream_err {
            return Err(inconclusive(msg));
        }
        sync_res.map_err(|e| inconclusive(format!("could not fsync partial asset: {e}")))?;
        Ok(written)
    }

    fn quarantine(
        &self,
        r: &AssetReference,
        source: &Path,
        paths: &AssetPaths,
        observed: &str,
    ) -> AssetStageResult {
        if let Some(p) = paths.quarantined.parent() {
            if let Err(e) = create_private_dir_all(p) {
                return AssetStageResult::inconclusive(format!(
                    "could not create quarantine directory: {e}"
                ));
            }
        }
        if let Err(e) = fs::rename(source, &paths.quarantined) {
            return AssetStageResult::inconclusive(format!(
                "could not quarantine corrupt asset: {e}"
            ));
        }
        let expected = r.expected_digest.as_deref().unwrap_or("");
        AssetStageResult::refused(format!(
            "asset declared {expected} and observed {observed}; the bytes were quarantined at {} and not served",
            paths.quarantined.display()
        ))
    }
}

fn open_partial_for_write(partial: &Path, offset: u64) -> Result<File, StageError> {
    if offset > 0 && !partial.is_file() {
        return Err(inconclusive(
            "the source resumed a transfer this host holds no partial copy of",
        ));
    }
    let mut file = if offset > 0 {
        OpenOptions::new().read(true).write(true).open(partial)
    } else {
        OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(partial)
    }
    .map_err(|e| inconclusive(format!("could not open partial file: {e}")))?;
    file.seek(SeekFrom::Start(offset))
        .and_then(|_| file.set_len(offset))
        .map_err(|e| inconclusive(format!("could not prepare partial file: {e}")))?;
    Ok(file)
}

fn classify_http_error(status: StatusCode, raw: &str) -> StageError {
    let code = status.as_u16();
    if (400..500).contains(&code) {
        refused(format!("asset {raw:?} was rejected with HTTP {code}"))
    } else {
        inconclusive(format!("asset {raw:?} could not be read: HTTP {code}"))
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

        let e = stager.evict("cell-a", &asset_with_hash);
        assert_eq!(e.verdict, CellStageVerdict::Ok);
        assert!(!Path::new(s.path.as_deref().unwrap()).exists());

        let denied = stager
            .stage("cell-a", &outside_file.to_string_lossy(), 1024)
            .await;
        assert_eq!(denied.verdict, CellStageVerdict::Refused);
        assert!(denied.detail.contains("matches no declared stage source"));

        let traversal = format!("{}/../outside/secret.bin", assets_dir.display());
        let trav_res = stager.stage("cell-a", &traversal, 1024).await;
        assert_eq!(trav_res.verdict, CellStageVerdict::Refused);
        assert!(trav_res
            .detail
            .contains("traverse out of its declared source"));

        let via_link = assets_dir.join("linkdir").join("secret.bin");
        let link_res = stager
            .stage("cell-a", &via_link.to_string_lossy(), 1024)
            .await;
        assert_eq!(link_res.verdict, CellStageVerdict::Refused);
        assert!(link_res.detail.contains("symbolic link"));

        let too_big = stager
            .stage("cell-a", &good_file.to_string_lossy(), 5)
            .await;
        assert_eq!(too_big.verdict, CellStageVerdict::Refused);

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
