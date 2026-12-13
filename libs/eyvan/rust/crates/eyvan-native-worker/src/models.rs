// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Wire models and cryptographic/time helpers matching Eyvan's Python worker protocol.

use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

pub use eyvan_common::auth::{hex_encode, is_lowercase_sha256_hex, sha256_hex};
pub use eyvan_common::http::JsonErrorBody as ErrorBody;

pub const MAX_CELL_STAGE_ASSET_LENGTH: usize = 512;
pub const MAX_IDEMPOTENCY_KEY_LENGTH: usize = 256;
pub const MAX_FENCING_TOKEN_LENGTH: usize = 512;
pub const MAX_STAGE_DETAIL_LENGTH: usize = 2048;

pub fn utcnow_iso() -> String {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_string())
}

/// Stream a file from disk with a stack-allocated 64 KiB buffer and return lowercase SHA-256 hex.
pub fn sha256_file_hex(path: &Path) -> std::io::Result<String> {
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

pub fn is_valid_correlation_id(value: &str) -> bool {
    let b = value.as_bytes();
    !b.is_empty()
        && b.len() <= 128
        && b[0].is_ascii_alphanumeric()
        && b[1..]
            .iter()
            .all(|&c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b':' | b'-'))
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
    pub fn for_current_binary() -> Self {
        let (source_digest, digest_detail, file_count) = match std::env::current_exe() {
            Ok(p) => match sha256_file_hex(&p) {
                Ok(hex) => (Some(format!("sha256:{hex}")), String::new(), 1),
                Err(e) => (None, format!("native binary could not be hashed: {e}"), 0),
            },
            Err(e) => (
                None,
                format!("could not resolve native binary path: {e}"),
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
            return Err(format!("mutation.idempotency_key must be between 1 and {MAX_IDEMPOTENCY_KEY_LENGTH} characters"));
        }
        if self.fencing_token.is_empty() || self.fencing_token.len() > MAX_FENCING_TOKEN_LENGTH {
            return Err(format!("mutation.fencing_token must be between 1 and {MAX_FENCING_TOKEN_LENGTH} characters"));
        }
        if self
            .correlation_id
            .as_deref()
            .is_some_and(|c| !is_valid_correlation_id(c))
        {
            return Err("mutation.correlation_id does not match wire pattern".to_string());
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

const fn def_grace() -> u32 {
    600
}
fn def_reclaim_policy() -> String {
    "requeue".to_string()
}
const fn def_exec_timeout() -> f64 {
    30.0
}
const fn def_log_limit() -> usize {
    200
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
    #[serde(default = "def_grace")]
    pub grace_seconds: u32,
    #[serde(default = "def_reclaim_policy")]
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
        for (val, lim, name) in [
            (&self.requested_by, 256, "requested_by"),
            (&self.deadline_at, 128, "deadline_at"),
            (&self.checkpoint_uri, 2048, "checkpoint_uri"),
            (&self.workload_id, 96, "workload_id"),
        ] {
            if val.as_ref().is_some_and(|s| s.len() > lim) {
                return Err(format!("reclaim notice {name} exceeds {lim} characters"));
            }
        }
        if self
            .deadline_epoch_s
            .is_some_and(|e| !e.is_finite() || e < 0.0)
        {
            return Err("reclaim notice deadline_epoch_s must be finite and >= 0".to_string());
        }
        if !(1..=86_400).contains(&self.grace_seconds) {
            return Err("reclaim notice grace_seconds must be between 1 and 86400".to_string());
        }
        if !matches!(self.policy.as_str(), "requeue" | "stop") {
            return Err("reclaim notice policy must be 'requeue' or 'stop'".to_string());
        }
        Ok(())
    }

    pub fn notice_payload(&self) -> Map<String, Value> {
        json!({
            "reason": self.reason,
            "requested_by": self.requested_by,
            "deadline_at": self.deadline_at,
            "deadline_epoch_s": self.deadline_epoch_s,
            "grace_seconds": self.grace_seconds,
            "policy": self.policy,
            "checkpoint_uri": self.checkpoint_uri,
            "workload_id": self.workload_id,
        })
        .as_object()
        .cloned()
        .unwrap_or_default()
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecRequest {
    pub command: Vec<String>,
    #[serde(default = "def_exec_timeout")]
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
        if self.runtime_rank.is_some_and(|r| r > 9_999) {
            return Err("exec runtime_rank must be <= 9999".to_string());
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
    const TABLE: &[(Self, &'static str)] = &[
        (Self::Pending, "PENDING"),
        (Self::Submitted, "SUBMITTED"),
        (Self::Running, "RUNNING"),
        (Self::Checkpointing, "CHECKPOINTING"),
        (Self::Stopping, "STOPPING"),
        (Self::Stopped, "STOPPED"),
        (Self::Succeeded, "SUCCEEDED"),
        (Self::Failed, "FAILED"),
        (Self::Lost, "LOST"),
        (Self::NotFound, "NOT_FOUND"),
        (Self::Indeterminate, "INDETERMINATE"),
    ];

    pub fn as_str(&self) -> &'static str {
        Self::TABLE
            .iter()
            .find_map(|&(st, s)| (st == *self).then_some(s))
            .unwrap_or("INDETERMINATE")
    }
    pub fn from_wire_str(raw: &str) -> Option<Self> {
        Self::TABLE
            .iter()
            .find_map(|&(st, s)| (s == raw).then_some(st))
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

#[derive(Debug, Clone, Deserialize)]
pub struct LogPageQuery {
    #[serde(default)]
    pub after: String,
    #[serde(default = "def_log_limit")]
    pub limit: usize,
}
