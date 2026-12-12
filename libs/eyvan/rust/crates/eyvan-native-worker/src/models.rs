// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Wire models and cryptographic/time helpers matching Eyvan's Python worker protocol.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

/// Exact ceiling from `eyvan.records.MAX_CELL_STAGE_ASSET_LENGTH`.
pub const MAX_CELL_STAGE_ASSET_LENGTH: usize = 512;
pub const MAX_IDEMPOTENCY_KEY_LENGTH: usize = 256;
pub const MAX_FENCING_TOKEN_LENGTH: usize = 512;
pub const MAX_STAGE_DETAIL_LENGTH: usize = 2048;

/// Format bytes as lowercase hexadecimal.
pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Compute lowercase hex SHA-256 over a byte slice.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex_encode(&digest)
}

/// Return the current UTC timestamp in ISO-8601 / RFC-3339 format.
pub fn utcnow_iso() -> String {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_string())
}

/// Validate `eyvan._internal.correlation_ids.CORRELATION_ID_WIRE_PATTERN`.
pub fn is_valid_correlation_id(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.is_empty() || bytes.len() > 128 {
        return false;
    }
    if !bytes[0].is_ascii_alphanumeric() {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'-'))
}

/// Validate lowercase `sha256:<64 hex>` or bare `<64 hex>`.
pub fn is_lowercase_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeWorkerHealth {
    pub status: String,
    pub runtime: String,
}

impl Default for NativeWorkerHealth {
    fn default() -> Self {
        Self {
            status: "ok".to_string(),
            runtime: "native-worker".to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentBuild {
    pub version: String,
    pub origin: String,
    pub origin_detail: String,
    pub source_digest: Option<String>,
    pub digest_detail: String,
    pub file_count: usize,
    pub python: String,
    pub platform: String,
}

impl AgentBuild {
    /// Compute the running native binary's build identity once at startup.
    pub fn for_current_binary() -> Self {
        let (source_digest, digest_detail, file_count) = match std::env::current_exe() {
            Ok(exe_path) => match hash_file_streaming(&exe_path) {
                Ok(hex) => (Some(format!("sha256:{hex}")), String::new(), 1),
                Err(err) => (None, format!("native binary could not be hashed: {err}"), 0),
            },
            Err(err) => (
                None,
                format!("could not resolve native binary path: {err}"),
                0,
            ),
        };
        Self {
            version: env!("CARGO_PKG_VERSION").to_string(),
            origin: "native-binary".to_string(),
            origin_detail: "eyvan-native-worker static Rust binary".to_string(),
            source_digest,
            digest_detail,
            file_count,
            python: "none (rust)".to_string(),
            platform: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
        }
    }
}

fn hash_file_streaming(path: &std::path::Path) -> std::io::Result<String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_encode(&hasher.finalize()))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MutationModel {
    pub idempotency_key: String,
    pub generation: u64,
    pub fencing_token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation_id: Option<String>,
}

impl MutationModel {
    pub fn validate(&self) -> Result<(), String> {
        if self.idempotency_key.is_empty()
            || self.idempotency_key.len() > MAX_IDEMPOTENCY_KEY_LENGTH
        {
            return Err(format!(
                "mutation.idempotency_key must be between 1 and {MAX_IDEMPOTENCY_KEY_LENGTH} characters"
            ));
        }
        if self.fencing_token.is_empty() || self.fencing_token.len() > MAX_FENCING_TOKEN_LENGTH {
            return Err(format!(
                "mutation.fencing_token must be between 1 and {MAX_FENCING_TOKEN_LENGTH} characters"
            ));
        }
        if let Some(ref cid) = self.correlation_id {
            if !is_valid_correlation_id(cid) {
                return Err("mutation.correlation_id does not match wire pattern".to_string());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkloadRequest {
    pub mutation: MutationModel,
    pub spec: Map<String, Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkloadMutationRequest {
    pub mutation: MutationModel,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointRequest {
    pub mutation: MutationModel,
    pub hook: String,
    #[serde(default)]
    pub output_uri: Option<String>,
}

impl CheckpointRequest {
    pub fn validate(&self) -> Result<(), String> {
        self.mutation.validate()?;
        if self.hook.is_empty() {
            return Err("checkpoint hook must be non-empty".to_string());
        }
        Ok(())
    }
}

fn default_grace_seconds() -> u32 {
    600
}

fn default_reclaim_policy() -> String {
    "requeue".to_string()
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReclaimNoticeRequest {
    pub mutation: MutationModel,
    pub reason: String,
    #[serde(default)]
    pub requested_by: Option<String>,
    #[serde(default)]
    pub deadline_at: Option<String>,
    #[serde(default)]
    pub deadline_epoch_s: Option<f64>,
    #[serde(default = "default_grace_seconds")]
    pub grace_seconds: u32,
    #[serde(default = "default_reclaim_policy")]
    pub policy: String,
    #[serde(default)]
    pub checkpoint_uri: Option<String>,
    #[serde(default)]
    pub workload_id: Option<String>,
}

impl ReclaimNoticeRequest {
    pub fn validate(&self) -> Result<(), String> {
        self.mutation.validate()?;
        if self.reason.is_empty() || self.reason.len() > 500 {
            return Err("reclaim notice reason must be between 1 and 500 characters".to_string());
        }
        if let Some(ref requested_by) = self.requested_by {
            if requested_by.len() > 256 {
                return Err("reclaim notice requested_by exceeds 256 characters".to_string());
            }
        }
        if let Some(ref deadline_at) = self.deadline_at {
            if deadline_at.len() > 128 {
                return Err("reclaim notice deadline_at exceeds 128 characters".to_string());
            }
        }
        if let Some(epoch) = self.deadline_epoch_s {
            if !epoch.is_finite() || epoch < 0.0 {
                return Err("reclaim notice deadline_epoch_s must be finite and >= 0".to_string());
            }
        }
        if self.grace_seconds < 1 || self.grace_seconds > 86_400 {
            return Err("reclaim notice grace_seconds must be between 1 and 86400".to_string());
        }
        if self.policy != "requeue" && self.policy != "stop" {
            return Err("reclaim notice policy must be 'requeue' or 'stop'".to_string());
        }
        if let Some(ref uri) = self.checkpoint_uri {
            if uri.len() > 2048 {
                return Err("reclaim notice checkpoint_uri exceeds 2048 characters".to_string());
            }
        }
        if let Some(ref wl) = self.workload_id {
            if wl.len() > 96 {
                return Err("reclaim notice workload_id exceeds 96 characters".to_string());
            }
        }
        Ok(())
    }

    pub fn notice_payload(&self) -> Map<String, Value> {
        let mut map = Map::new();
        map.insert("reason".to_string(), Value::String(self.reason.clone()));
        map.insert(
            "requested_by".to_string(),
            self.requested_by
                .clone()
                .map(Value::String)
                .unwrap_or(Value::Null),
        );
        map.insert(
            "deadline_at".to_string(),
            self.deadline_at
                .clone()
                .map(Value::String)
                .unwrap_or(Value::Null),
        );
        map.insert(
            "deadline_epoch_s".to_string(),
            self.deadline_epoch_s
                .and_then(serde_json::Number::from_f64)
                .map(Value::Number)
                .unwrap_or(Value::Null),
        );
        map.insert(
            "grace_seconds".to_string(),
            Value::Number(self.grace_seconds.into()),
        );
        map.insert("policy".to_string(), Value::String(self.policy.clone()));
        map.insert(
            "checkpoint_uri".to_string(),
            self.checkpoint_uri
                .clone()
                .map(Value::String)
                .unwrap_or(Value::Null),
        );
        map.insert(
            "workload_id".to_string(),
            self.workload_id
                .clone()
                .map(Value::String)
                .unwrap_or(Value::Null),
        );
        map
    }
}

fn default_exec_timeout() -> f64 {
    30.0
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecRequest {
    pub command: Vec<String>,
    #[serde(default = "default_exec_timeout")]
    pub timeout_s: f64,
    #[serde(default)]
    pub runtime_rank: Option<u32>,
}

impl ExecRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.command.is_empty() {
            return Err("exec command must contain at least one element".to_string());
        }
        if !self.timeout_s.is_finite() || self.timeout_s <= 0.0 || self.timeout_s > 600.0 {
            return Err("exec timeout_s must be finite, > 0, and <= 600".to_string());
        }
        if let Some(rank) = self.runtime_rank {
            if rank > 9_999 {
                return Err("exec runtime_rank must be <= 9999".to_string());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ExecutionWorkloadStatus {
    Pending,
    Submitted,
    Running,
    Checkpointing,
    Stopping,
    Stopped,
    Succeeded,
    Failed,
    Lost,
    NotFound,
    Indeterminate,
}

impl ExecutionWorkloadStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "PENDING",
            Self::Submitted => "SUBMITTED",
            Self::Running => "RUNNING",
            Self::Checkpointing => "CHECKPOINTING",
            Self::Stopping => "STOPPING",
            Self::Stopped => "STOPPED",
            Self::Succeeded => "SUCCEEDED",
            Self::Failed => "FAILED",
            Self::Lost => "LOST",
            Self::NotFound => "NOT_FOUND",
            Self::Indeterminate => "INDETERMINATE",
        }
    }

    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Succeeded | Self::Failed | Self::Stopped | Self::Lost
        )
    }

    pub fn is_final(self) -> bool {
        self.is_terminal() || self == Self::Indeterminate
    }

    pub fn is_collectable(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Stopped)
    }

    pub fn from_wire_str(raw: &str) -> Option<Self> {
        match raw {
            "PENDING" => Some(Self::Pending),
            "SUBMITTED" => Some(Self::Submitted),
            "RUNNING" => Some(Self::Running),
            "CHECKPOINTING" => Some(Self::Checkpointing),
            "STOPPING" => Some(Self::Stopping),
            "STOPPED" => Some(Self::Stopped),
            "SUCCEEDED" => Some(Self::Succeeded),
            "FAILED" => Some(Self::Failed),
            "LOST" => Some(Self::Lost),
            "NOT_FOUND" => Some(Self::NotFound),
            "INDETERMINATE" => Some(Self::Indeterminate),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionWorkloadObservation {
    pub remote_id: String,
    pub status: ExecutionWorkloadStatus,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadReference {
    pub remote_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointUriResponse {
    pub remote_id: String,
    pub checkpoint_uri: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CellStageAction {
    Measure,
    Stage,
    Evict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CellStageVerdict {
    Ok,
    Refused,
    Inconclusive,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeStageActionRequest {
    pub action: CellStageAction,
    pub asset: String,
    pub max_bytes: u64,
}

impl NativeStageActionRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.asset.is_empty() || self.asset.len() > MAX_CELL_STAGE_ASSET_LENGTH {
            return Err(format!(
                "a staged asset must be between 1 and {MAX_CELL_STAGE_ASSET_LENGTH} characters"
            ));
        }
        if self.asset != self.asset.trim() {
            return Err("a staged asset must be trimmed".to_string());
        }
        if self.asset.contains('\0') {
            return Err("a staged asset must not contain NUL bytes".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellStageActionResult {
    pub asset: String,
    pub action: CellStageAction,
    pub verdict: CellStageVerdict,
    pub size_bytes: u64,
    pub digest: Option<String>,
    pub detail: String,
    pub path: Option<String>,
}

fn default_log_page_limit() -> usize {
    200
}

#[derive(Debug, Clone, Deserialize)]
pub struct LogPageQuery {
    #[serde(default)]
    pub after: String,
    #[serde(default = "default_log_page_limit")]
    pub limit: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ErrorBody {
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}
