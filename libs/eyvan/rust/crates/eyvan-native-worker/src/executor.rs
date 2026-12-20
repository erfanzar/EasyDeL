// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Shared execution backend trait, durable state/fencing primitives, atomic I/O,
//! and workload environment validation.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::future::Future;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::pin::Pin;

use serde_json::{json, Map, Value};
use thiserror::Error;

use crate::log_records::LogPage;
use crate::models::{
    hex_encode, sha256_hex, utcnow_iso, ExecutionWorkloadObservation, ExecutionWorkloadStatus,
    MutationModel,
};
use crate::stage_executor::create_private_dir_all;

pub const RECLAIM_NOTICE_PATH_ENV: &str = "EYVAN_RECLAIM_NOTICE_PATH";
pub const CHECKPOINT_RECEIPT_PATH_ENV: &str = "EYVAN_CHECKPOINT_RECEIPT_PATH";
pub const CROSS_REGION_TRANSFER_BANNED_EXIT_CODE: i32 = 95;
pub const CROSS_REGION_TRANSFER_BANNED_MARKER: &str = "EYVAN_CROSS_REGION_TRANSFER_BANNED:";
pub const CROSS_REGION_TRANSFER_BANNED_REASON: &str = "cross-region-transfer-banned";

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

#[derive(Debug, Error)]
pub enum ExecutorError {
    #[error("{0}")]
    StaleMutation(String),
    #[error("{0}")]
    InvalidConfig(String),
    #[error("{0}")]
    LogsUnavailable(String),
    #[error("{0}")]
    Unsupported(String),
    #[error("{0}")]
    Internal(String),
}

pub fn bad_cfg(msg: impl Into<String>) -> ExecutorError {
    ExecutorError::InvalidConfig(msg.into())
}

pub fn stale(msg: impl Into<String>) -> ExecutorError {
    ExecutorError::StaleMutation(msg.into())
}

pub fn internal(msg: impl Into<String>) -> ExecutorError {
    ExecutorError::Internal(msg.into())
}

pub fn setsid_pre_exec() -> std::io::Result<()> {
    if unsafe { libc::setsid() } == -1 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

pub fn sanitize_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '-') {
            out.push(ch);
            prev_dash = false;
        } else if !prev_dash {
            out.push('-');
            prev_dash = true;
        }
    }
    out
}

pub fn record_bool(r: &Map<String, Value>, k: &str) -> bool {
    r.get(k).and_then(Value::as_bool).unwrap_or(false)
}

pub fn record_nonempty_str<'a>(r: &'a Map<String, Value>, k: &str) -> Option<&'a str> {
    r.get(k).and_then(Value::as_str).filter(|s| !s.is_empty())
}

pub trait ExecutionBackend: Send + Sync {
    fn submit<'a>(
        &'a self,
        spec: Map<String, Value>,
        context: MutationModel,
    ) -> BoxFuture<'a, Result<String, ExecutorError>>;
    fn status(&self, remote_id: &str) -> Result<ExecutionWorkloadObservation, ExecutorError>;
    fn stop<'a>(
        &'a self,
        remote_id: &'a str,
        context: MutationModel,
    ) -> BoxFuture<'a, Result<(), ExecutorError>>;
    fn retire<'a>(
        &'a self,
        remote_id: &'a str,
        context: MutationModel,
    ) -> BoxFuture<'a, Result<(), ExecutorError>>;
    fn checkpoint<'a>(
        &'a self,
        remote_id: &'a str,
        hook: &'a str,
        output_uri: Option<&'a str>,
        context: MutationModel,
    ) -> BoxFuture<'a, Result<String, ExecutorError>>;
    fn notify_reclaim(
        &self,
        remote_id: &str,
        notice: Map<String, Value>,
        grace_s: u32,
        context: MutationModel,
    ) -> Result<(), ExecutorError>;
    fn read_checkpoint_uri(&self, remote_id: &str) -> Option<String>;
    fn logs(&self, remote_id: &str) -> Result<String, ExecutorError>;
    fn log_page(
        &self,
        remote_id: &str,
        after: &str,
        limit: usize,
    ) -> Result<LogPage, ExecutorError>;
    fn process_status(&self, remote_id: &str) -> Result<Value, ExecutorError>;
    fn exec_in_workload<'a>(
        &'a self,
        remote_id: &'a str,
        command: Vec<String>,
        timeout_s: f64,
    ) -> BoxFuture<'a, Result<Value, ExecutorError>>;
    fn shutdown<'a>(&'a self) -> BoxFuture<'a, ()>;
}

pub fn record_hash_name(id: &str) -> String {
    sha256_hex(id.as_bytes())
}

pub fn random_token_hex(byte_len: usize) -> String {
    let mut bytes = vec![0u8; byte_len];
    let _ = getrandom::fill(&mut bytes);
    hex_encode(&bytes)
}

pub fn json_object(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(m) => m,
        _ => Map::new(),
    }
}

pub fn init_private_dirs(dirs: &[&Path], label: &str) -> Result<(), ExecutorError> {
    for dir in dirs {
        create_private_dir_all(dir)
            .map_err(|e| internal(format!("could not create {label}: {e}")))?;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

pub fn supersede_timing() -> (f64, f64) {
    let read_f64 = |key: &str, def: f64, min: f64| {
        std::env::var(key)
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(def)
            .max(min)
    };
    (
        read_f64("EYVAN_SUPERSEDE_WAIT_TIMEOUT_S", 300.0, 0.1),
        read_f64("EYVAN_SUPERSEDE_POLL_S", 0.1, 0.01),
    )
}

/// Advisory `flock` RAII guard with owner-only `0600` lock files.
pub struct FileLock {
    file: File,
}

impl FileLock {
    pub fn acquire_exclusive(path: &Path) -> Result<Self, ExecutorError> {
        Self::acquire(path, libc::LOCK_EX)
    }
    pub fn acquire_shared(path: &Path) -> Result<Self, ExecutorError> {
        Self::acquire(path, libc::LOCK_SH)
    }
    fn acquire(path: &Path, op: libc::c_int) -> Result<Self, ExecutorError> {
        if let Some(p) = path.parent() {
            create_private_dir_all(p)
                .map_err(|e| internal(format!("could not create lock dir: {e}")))?;
        }
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .mode(0o600)
            .open(path)
            .map_err(|e| internal(format!("could not open lock file: {e}")))?;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
        if unsafe { libc::flock(file.as_raw_fd(), op) } != 0 {
            return Err(internal(format!(
                "flock failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(Self { file })
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) };
    }
}

#[derive(Clone)]
pub struct DurableStateStore {
    jobs_dir: PathBuf,
    workloads_dir: PathBuf,
}

pub struct FencePredecessor {
    pub generation: u64,
    pub fencing_token: String,
    pub remote_id: String,
}

impl FencePredecessor {
    pub fn supersede_context(&self, workload_id: &str, new_generation: u64) -> MutationModel {
        MutationModel {
            idempotency_key: format!("supersede:{workload_id}:{new_generation}"),
            generation: self.generation,
            fencing_token: self.fencing_token.clone(),
            correlation_id: None,
        }
    }
}

pub enum FenceInspection {
    AlreadyOwned,
    Claim {
        predecessor: Option<FencePredecessor>,
    },
}

impl DurableStateStore {
    pub fn new(jobs_dir: PathBuf, workloads_dir: PathBuf) -> Self {
        Self {
            jobs_dir,
            workloads_dir,
        }
    }
    pub fn record_path(&self, id: &str) -> PathBuf {
        self.jobs_dir.join(format!("{}.json", record_hash_name(id)))
    }
    pub fn record_lock_path(&self, id: &str) -> PathBuf {
        self.jobs_dir.join(format!("{}.lock", record_hash_name(id)))
    }
    pub fn retire_stop_lock_path(&self, id: &str) -> PathBuf {
        self.jobs_dir
            .join(format!("{}.retire-stop.lock", record_hash_name(id)))
    }
    pub fn workload_fence_path(&self, wid: &str) -> PathBuf {
        self.workloads_dir
            .join(format!("{}.json", record_hash_name(wid)))
    }
    pub fn workload_fence_lock_path(&self, wid: &str) -> PathBuf {
        self.workloads_dir
            .join(format!("{}.lock", record_hash_name(wid)))
    }

    pub fn read_record_locked(
        &self,
        remote_id: &str,
    ) -> Result<Option<Map<String, Value>>, ExecutorError> {
        let _lock = FileLock::acquire_exclusive(&self.record_lock_path(remote_id))?;
        load_json_object(&self.record_path(remote_id))
    }

    pub fn mutate_record_locked<F>(
        &self,
        remote_id: &str,
        mutate: F,
    ) -> Result<Option<Map<String, Value>>, ExecutorError>
    where
        F: FnOnce(&mut Map<String, Value>),
    {
        let _lock = FileLock::acquire_exclusive(&self.record_lock_path(remote_id))?;
        let path = self.record_path(remote_id);
        let Some(mut record) = load_json_object(&path)? else {
            return Ok(None);
        };
        mutate(&mut record);
        record.insert("updated_at".into(), Value::String(utcnow_iso()));
        atomic_write_json(&path, &record, 0o600)?;
        Ok(Some(record))
    }

    pub fn inspect_workload_fence(
        &self,
        wid: &str,
        remote_id: &str,
        ctx: &MutationModel,
    ) -> Result<FenceInspection, ExecutorError> {
        let Some(curr) = load_json_object(&self.workload_fence_path(wid))? else {
            return Ok(FenceInspection::Claim { predecessor: None });
        };
        let invalid = || {
            stale(format!(
                "logical workload {wid:?} has an invalid persisted fence"
            ))
        };
        let gen = curr
            .get("generation")
            .and_then(Value::as_u64)
            .ok_or_else(invalid)?;
        let token = record_nonempty_str(&curr, "fencing_token").ok_or_else(invalid)?;
        let owner = record_nonempty_str(&curr, "remote_id").ok_or_else(invalid)?;
        if ctx.generation < gen {
            return Err(stale(format!(
                "generation {} is older than logical workload {wid:?} generation {gen}",
                ctx.generation
            )));
        }
        if ctx.generation == gen {
            if token != ctx.fencing_token {
                return Err(stale(format!(
                    "fencing token does not own logical workload {wid:?} generation {gen}"
                )));
            }
            if owner != remote_id {
                return Err(stale(format!("submission {remote_id:?} does not own logical workload {wid:?} generation {gen}")));
            }
            return Ok(FenceInspection::AlreadyOwned);
        }
        Ok(FenceInspection::Claim {
            predecessor: Some(FencePredecessor {
                generation: gen,
                fencing_token: token.to_string(),
                remote_id: owner.to_string(),
            }),
        })
    }

    pub fn write_workload_fence(
        &self,
        wid: &str,
        remote_id: &str,
        ctx: &MutationModel,
        predecessor: Option<FencePredecessor>,
    ) -> Result<(), ExecutorError> {
        let mut fence = json_object(json!({
            "workload_id": wid, "generation": ctx.generation, "fencing_token": ctx.fencing_token,
            "remote_id": remote_id, "updated_at": utcnow_iso(),
        }));
        if let Some(p) = predecessor {
            fence.insert("predecessor".into(), json!({"generation": p.generation, "fencing_token": p.fencing_token, "remote_id": p.remote_id}));
        }
        atomic_write_json(&self.workload_fence_path(wid), &fence, 0o600)
    }
}

pub struct ParsedSubmission {
    pub entrypoint: String,
    pub environment: BTreeMap<String, String>,
    pub remote_id: String,
    pub metadata: Map<String, Value>,
    pub workload_id: Option<String>,
    pub stop_grace_s: Option<f64>,
}

pub fn parse_submission_spec(
    spec: &Map<String, Value>,
    ctx: &MutationModel,
    label: &str,
    strict_identifiers: bool,
) -> Result<ParsedSubmission, ExecutorError> {
    let entrypoint = spec
        .get("entrypoint")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| bad_cfg(format!("{label} workloads require a non-empty entrypoint")))?
        .to_string();
    validate_gang(spec, label)?;
    let environment = extract_spec_environment(spec, label, strict_identifiers)?;
    let remote_id = match spec.get("submission_id") {
        None | Some(Value::Null) => ctx.idempotency_key.trim().to_string(),
        Some(Value::String(s)) => s.trim().to_string(),
        Some(_) => return Err(bad_cfg(format!("{label} submission ID must be a string"))),
    };
    if remote_id.is_empty() {
        return Err(bad_cfg(format!("{label} submission ID must be non-empty")));
    }
    let metadata = match spec.get("metadata") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(m)) => m.clone(),
        Some(_) => {
            return Err(bad_cfg(format!(
                "{label} workload metadata must be a mapping"
            )))
        }
    };
    let workload_id = match metadata.get("eyvan_workload_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
        Some(_) => {
            return Err(bad_cfg(format!(
                "{label} eyvan_workload_id must be a non-empty string"
            )))
        }
    };
    let stop_grace_s = spec
        .get("stop_grace_s")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v > 0.0);
    Ok(ParsedSubmission {
        entrypoint,
        environment,
        remote_id,
        metadata,
        workload_id,
        stop_grace_s,
    })
}

pub fn record_env_map(record: &Map<String, Value>) -> BTreeMap<String, String> {
    record
        .get("environment")
        .and_then(Value::as_object)
        .map(|m| {
            m.iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                .collect()
        })
        .unwrap_or_default()
}

pub fn record_status(record: &Map<String, Value>) -> Option<ExecutionWorkloadStatus> {
    record
        .get("status")
        .and_then(Value::as_str)
        .and_then(ExecutionWorkloadStatus::from_wire_str)
}

pub fn build_diagnostic_env(
    source_env: &BTreeMap<String, String>,
    remote_id: &str,
) -> BTreeMap<String, String> {
    let mut env = without_distributed_topology_overrides(source_env);
    for (k, v) in source_env {
        if k == "EYVAN_HOST_REGION" || k.starts_with("EYVAN_CROSS_REGION_") {
            env.insert(k.clone(), v.clone());
        }
    }
    env.insert("EYVAN_SOURCE_JOB_ID".into(), remote_id.to_string());
    env
}

pub(crate) fn checkpoint_rank(env: &BTreeMap<String, String>) -> Option<u64> {
    ["EYVAN_DISTRIBUTED_PROCESS_ID", "JAX_PROCESS_ID"]
        .into_iter()
        .find_map(|key| env.get(key)?.trim().parse::<u64>().ok())
}

pub(crate) fn rank_uri(output_uri: Option<&str>, sub: Option<&str>, rank: Option<u64>) -> String {
    let Some(uri) = output_uri.filter(|s| !s.is_empty()) else {
        return String::new();
    };
    let trimmed = uri.trim_end_matches('/');
    match (sub, rank) {
        (Some(s), Some(r)) => format!("{trimmed}/{s}/rank-{r}"),
        (Some(s), None) => format!("{trimmed}/{s}"),
        (None, Some(r)) => format!("{trimmed}/rank-{r}"),
        (None, None) => uri.to_string(),
    }
}

pub fn build_checkpoint_spec(
    hook: &str,
    idem_key: &str,
    remote_id: &str,
    env: BTreeMap<String, String>,
) -> Map<String, Value> {
    json_object(json!({
        "entrypoint": hook, "submission_id": idem_key, "environment": env,
        "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
        "metadata": {"eyvan_operation": "checkpoint", "eyvan_source_job_id": remote_id},
    }))
}

pub fn atomic_write_bytes(path: &Path, bytes: &[u8], mode: u32) -> Result<(), ExecutorError> {
    let parent = path
        .parent()
        .ok_or_else(|| internal("atomic write path has no parent"))?;
    create_private_dir_all(parent).map_err(|e| internal(format!("could not create dir: {e}")))?;
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("record");
    let tmp = parent.join(format!(".{name}.{}", random_token_hex(8)));
    let res: std::io::Result<()> = (|| {
        let mut f = OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(mode)
            .open(&tmp)?;
        f.set_permissions(fs::Permissions::from_mode(mode))?;
        f.write_all(bytes)?;
        f.flush()?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, path)?;
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
        Ok(())
    })();
    if let Err(err) = res {
        let _ = fs::remove_file(&tmp);
        return Err(internal(format!(
            "atomic write to {} failed: {err}",
            path.display()
        )));
    }
    Ok(())
}

pub fn atomic_write_json(
    path: &Path,
    value: &Map<String, Value>,
    mode: u32,
) -> Result<(), ExecutorError> {
    let sorted: BTreeMap<&String, &Value> = value.iter().collect();
    let encoded =
        serde_json::to_vec(&sorted).map_err(|e| internal(format!("JSON encode failed: {e}")))?;
    atomic_write_bytes(path, &encoded, mode)
}

pub fn load_json_object(path: &Path) -> Result<Option<Map<String, Value>>, ExecutorError> {
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(internal(format!("could not read {}: {e}", path.display()))),
    };
    let v: Value = serde_json::from_str(&raw)
        .map_err(|e| internal(format!("invalid JSON in {}: {e}", path.display())))?;
    match v {
        Value::Object(m) => Ok(Some(m)),
        _ => Err(internal(format!(
            "execution record {} is not a JSON object",
            path.display()
        ))),
    }
}

pub fn read_checkpoint_receipt_uri(path: &Path) -> Option<String> {
    let doc: Value = serde_json::from_str(&fs::read_to_string(path).ok()?).ok()?;
    let uri = doc.as_object()?.get("checkpoint_uri")?.as_str()?.trim();
    (!uri.is_empty()).then(|| uri.to_string())
}

/// Wrap a `/bin/sh -c` workload entrypoint so the outer POSIX shell catches
/// `SIGUSR1` with a no-op trap instead of terminating immediately.
///
/// Shells that do not implicitly `exec` simple commands (notably Debian/Ubuntu
/// `dash`) otherwise die on `killpg(pgid, SIGUSR1)` / `systemctl kill --signal=SIGUSR1`
/// before the foreground workload finishes writing its checkpoint receipt.
/// Because a caught trap (`:`) is reset to `SIG_DFL` across `exec()`, child
/// processes without a `SIGUSR1` handler keep normal default termination while
/// workloads installing a handler receive `SIGUSR1` cleanly.
pub fn wrap_reclaim_safe_shell_entrypoint(entrypoint: &str) -> String {
    format!("trap ':' USR1; {entrypoint}")
}

pub fn resolve_checkpoint_uri(
    record: Option<&Map<String, Value>>,
    default_receipt: PathBuf,
) -> Option<String> {
    let receipt = if let Some(rec) = record {
        if let Some(s) = rec
            .get("checkpoint_uri")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(s.to_string());
        }
        rec.get("receipt_path")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or(default_receipt)
    } else {
        default_receipt
    };
    read_checkpoint_receipt_uri(&receipt)
}

pub fn is_valid_shell_identifier(name: &str) -> bool {
    let b = name.as_bytes();
    !b.is_empty()
        && (b[0].is_ascii_alphabetic() || b[0] == b'_')
        && b[1..]
            .iter()
            .all(|&c| c.is_ascii_alphanumeric() || c == b'_')
}

pub fn validate_strict_env_entry(name: &str, val: &str, prefix: &str) -> Result<(), ExecutorError> {
    if !is_valid_shell_identifier(name) {
        return Err(bad_cfg(format!(
            "{prefix}environment variable names must be valid shell identifiers"
        )));
    }
    if val.contains(['\0', '\n', '\r']) {
        return Err(bad_cfg(format!(
            "{prefix}environment variable {name:?} must not contain a newline"
        )));
    }
    Ok(())
}

pub fn validate_gang(spec: &Map<String, Value>, label: &str) -> Result<(), ExecutorError> {
    let gang = spec.get("gang").and_then(Value::as_object).ok_or_else(|| {
        bad_cfg(format!(
            "{label} workloads require a gang resource contract"
        ))
    })?;
    let replicas = gang
        .get("replicas")
        .and_then(Value::as_i64)
        .ok_or_else(|| bad_cfg(format!("{label} gang replicas must be an integer")))?;
    if replicas != 1 {
        return Err(bad_cfg(format!(
            "{label} execution supports exactly one replica"
        )));
    }
    if !gang.get("per_replica").is_some_and(Value::is_object) {
        return Err(bad_cfg(format!(
            "{label} gang per_replica resources must be a mapping"
        )));
    }
    if let Some(topo) = gang.get("required_topology").filter(|v| !v.is_null()) {
        let obj = topo
            .as_object()
            .ok_or_else(|| bad_cfg(format!("{label} required topology must be a mapping")))?;
        if !obj.is_empty() {
            return Err(bad_cfg(format!(
                "{label} execution does not support topology constraints"
            )));
        }
    }
    Ok(())
}

pub fn extract_spec_environment(
    spec: &Map<String, Value>,
    label: &str,
    strict_identifiers: bool,
) -> Result<BTreeMap<String, String>, ExecutorError> {
    let mut legacy = None;
    if let Some(rt_val) = spec.get("runtime_env").filter(|v| !v.is_null()) {
        let rt = rt_val
            .as_object()
            .ok_or_else(|| bad_cfg(format!("{label} runtime_env must be a mapping")))?;
        if let Some(first) = rt.keys().filter(|k| k.as_str() != "env_vars").min() {
            return Err(bad_cfg(format!(
                "{label} execution does not support runtime_env field {first:?}"
            )));
        }
        if let Some(v) = rt.get("env_vars").filter(|v| !v.is_null()) {
            legacy = Some(v.as_object().ok_or_else(|| {
                bad_cfg(format!("{label} environment variables must be a mapping"))
            })?);
        }
    }
    let neutral =
        match spec.get("environment").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => Some(v.as_object().ok_or_else(|| {
                bad_cfg(format!("{label} environment variables must be a mapping"))
            })?),
        };

    let mut result = BTreeMap::new();
    let prefix = format!("{label} ");
    for map in [legacy, neutral].into_iter().flatten() {
        for (name, raw_val) in map {
            let val = raw_val.as_str().ok_or_else(|| {
                bad_cfg(format!(
                    "{label} environment variable {name:?} must have a string value"
                ))
            })?;
            if strict_identifiers {
                validate_strict_env_entry(name, val, &prefix)?;
            } else if name.is_empty() || name != name.trim() {
                return Err(bad_cfg(format!(
                    "{label} environment variable names must be non-empty strings"
                )));
            }
            result.insert(name.clone(), val.to_string());
        }
    }
    result
        .entry("EYVAN_REPLICA_INDEX".into())
        .or_insert_with(|| "0".into());
    result
        .entry("EYVAN_REPLICA_COUNT".into())
        .or_insert_with(|| "1".into());
    Ok(result)
}

pub fn is_distributed_topology_environment_name(name: &str) -> bool {
    const NAMES: &[&str] = &[
        "EYVAN_DISTRIBUTED_PROCESS_COUNT",
        "EYVAN_DISTRIBUTED_PROCESS_ID",
        "EYVAN_HOST_REGION",
        "EYVAN_JAX_CLUSTER_DETECTION",
        "EYVAN_JAX_MULTIHOST",
        "EYVAN_REPLICA_COUNT",
        "EYVAN_REPLICA_INDEX",
        "GCE_METADATA_IP",
        "JAX_COORDINATOR_ADDRESS",
        "JAX_COORDINATOR_BIND_ADDRESS",
        "JAX_COORDINATOR_PORT",
        "JAX_LOCAL_DEVICE_IDS",
        "JAX_PARTITION_INDEX",
        "JAX_PROCESS_COUNT",
        "JAX_PROCESS_ID",
        "JAX_PROCESS_INDEX",
        "JAX_SLICE_INDEX",
        "MEGASCALE_COORDINATOR_ADDRESS",
        "MEGASCALE_NUM_SLICES",
        "MEGASCALE_SLICE_ID",
        "TPU_PROCESS_ADDRESSES",
        "TPU_SKIP_MDS_QUERY",
        "TPU_WORKER_HOSTNAMES",
        "TPU_WORKER_ID",
    ];
    NAMES.contains(&name)
        || name.starts_with("EYVAN_CROSS_REGION_")
        || name.starts_with("EYVAN_JAX_")
        || name.starts_with("MEGASCALE_")
}

pub fn without_distributed_topology_overrides(
    env: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    env.iter()
        .filter(|(k, _)| !is_distributed_topology_environment_name(k))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

pub fn validate_record_fence(
    remote_id: &str,
    record: &Map<String, Value>,
    ctx: &MutationModel,
    label: &str,
) -> Result<(), ExecutorError> {
    let gen = record
        .get("generation")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            stale(format!(
                "{label} {remote_id:?} has an invalid persisted generation"
            ))
        })?;
    let tok = record
        .get("fencing_token")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            stale(format!(
                "fencing token does not own {label} {remote_id:?} generation {gen}"
            ))
        })?;
    if gen != ctx.generation {
        return Err(stale(format!(
            "generation {} does not own {label} {remote_id:?} generation {gen}",
            ctx.generation
        )));
    }
    if tok != ctx.fencing_token {
        return Err(stale(format!(
            "fencing token does not own {label} {remote_id:?} generation {gen}"
        )));
    }
    Ok(())
}

pub fn extract_cross_region_ban_detail(tail: &str) -> Option<String> {
    tail.lines().rev().find_map(|line| {
        let idx = line.find(CROSS_REGION_TRANSFER_BANNED_MARKER)?;
        let cleaned: String = line[idx + CROSS_REGION_TRANSFER_BANNED_MARKER.len()..]
            .trim()
            .replace(['\r', '\n'], " ")
            .chars()
            .take(400)
            .collect();
        Some(if cleaned.is_empty() {
            CROSS_REGION_TRANSFER_BANNED_MARKER.into()
        } else {
            cleaned
        })
    })
}

pub fn format_cross_region_ban_message(tail: Option<&str>) -> String {
    match tail.and_then(extract_cross_region_ban_detail) {
        Some(detail) => format!("{CROSS_REGION_TRANSFER_BANNED_REASON}: {detail}"),
        None => format!("{CROSS_REGION_TRANSFER_BANNED_REASON}: workload terminated with exit code {CROSS_REGION_TRANSFER_BANNED_EXIT_CODE}"),
    }
}

pub fn rewrite_workload_entrypoint(
    entrypoint: &str,
    callable_shim: Option<&Path>,
    python_bin: Option<&str>,
) -> String {
    const CONTROL: &[&str] = &["&", "&&", "|", "|&", ";", ";;", "(", ")"];
    if let Some(shim) = callable_shim {
        if let Some(mut parts) = shlex::split(entrypoint) {
            let plain = !parts.iter().any(|p| CONTROL.contains(&p.as_str())) && parts.len() >= 3;
            if plain {
                if let Some(i) = (0..parts.len() - 2).find(|&i| {
                    parts[i + 1] == "-m" && parts[i + 2] == "eyvan.worker.runtime.callable_worker"
                }) {
                    if parts[i] == "python" {
                        if let Some(py) = python_bin {
                            parts[i] = py.to_string();
                        }
                    }
                    parts.remove(i + 1);
                    parts[i + 1] = shim.to_string_lossy().into_owned();
                    if let Ok(joined) = shlex::try_join(parts.iter().map(String::as_str)) {
                        return joined;
                    }
                }
            }
        }
    }
    if let (Some(py), Some(rest)) = (python_bin, entrypoint.strip_prefix("python ")) {
        if let Ok(quoted) = shlex::try_quote(py) {
            return format!("{quoted} {rest}");
        }
    }
    entrypoint.to_string()
}

pub fn scrubbed_inherited_env() -> HashMap<String, String> {
    std::env::vars()
        .filter(|(k, _)| !k.starts_with("EYVAN_"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_callable_worker_invocation_to_shim() {
        let shim = Path::new("/opt/eyvan-native/callable_shim.py");
        let cmd = "python -m eyvan.worker.runtime.callable_worker --sha256 abc --python 3.12 --uri file:///tmp/a.pkl";
        let rewritten = rewrite_workload_entrypoint(cmd, Some(shim), Some("/usr/bin/python3"));
        assert_eq!(
            rewritten,
            "/usr/bin/python3 /opt/eyvan-native/callable_shim.py --sha256 abc --python 3.12 --uri file:///tmp/a.pkl"
        );
    }

    #[test]
    fn preserves_plain_shell_commands() {
        let shim = Path::new("/opt/eyvan-native/callable_shim.py");
        let cmd = "echo hello && sleep 1";
        assert_eq!(rewrite_workload_entrypoint(cmd, Some(shim), None), cmd);
    }
}
