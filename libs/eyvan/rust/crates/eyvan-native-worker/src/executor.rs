// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Shared execution backend trait, fencing primitives, durable atomic I/O,
//! and workload environment validation.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::future::Future;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::Path;
use std::pin::Pin;

use serde_json::{Map, Value};
use thiserror::Error;

use crate::log_records::LogPage;
use crate::models::{hex_encode, sha256_hex, ExecutionWorkloadObservation, MutationModel};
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
        if let Some(parent) = path.parent() {
            create_private_dir_all(parent)
                .map_err(|e| ExecutorError::Internal(format!("could not create lock dir: {e}")))?;
        }
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .mode(0o600)
            .open(path)
            .map_err(|e| ExecutorError::Internal(format!("could not open lock file: {e}")))?;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
        let rc = unsafe { libc::flock(file.as_raw_fd(), op) };
        if rc != 0 {
            return Err(ExecutorError::Internal(format!(
                "flock failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(Self { file })
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        unsafe {
            libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

/// Atomically write UTF-8 text to `path` with explicit file permissions and fsync.
pub fn atomic_write_bytes(path: &Path, bytes: &[u8], mode: u32) -> Result<(), ExecutorError> {
    let parent = path
        .parent()
        .ok_or_else(|| ExecutorError::Internal("atomic write path has no parent".to_string()))?;
    create_private_dir_all(parent)
        .map_err(|e| ExecutorError::Internal(format!("could not create dir: {e}")))?;
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("record");
    let tmp_path = parent.join(format!(".{file_name}.{}", random_token_hex(8)));
    let write_result: std::io::Result<()> = (|| {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(mode)
            .open(&tmp_path)?;
        file.set_permissions(fs::Permissions::from_mode(mode))?;
        file.write_all(bytes)?;
        file.flush()?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, path)?;
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
        Ok(())
    })();
    if let Err(err) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(ExecutorError::Internal(format!(
            "atomic write to {} failed: {err}",
            path.display()
        )));
    }
    Ok(())
}

/// Atomically write a JSON object with `0600` (or explicit) permissions.
pub fn atomic_write_json(
    path: &Path,
    value: &Map<String, Value>,
    mode: u32,
) -> Result<(), ExecutorError> {
    // Canonical sorted-key compact JSON matching Python's `sort_keys=True, separators=(",", ":")`.
    let sorted: BTreeMap<&String, &Value> = value.iter().collect();
    let encoded = serde_json::to_vec(&sorted)
        .map_err(|e| ExecutorError::Internal(format!("JSON encode failed: {e}")))?;
    atomic_write_bytes(path, &encoded, mode)
}

/// Load a JSON object from disk, returning `None` if the file does not exist.
pub fn load_json_object(path: &Path) -> Result<Option<Map<String, Value>>, ExecutorError> {
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(ExecutorError::Internal(format!(
                "could not read {}: {err}",
                path.display()
            )));
        }
    };
    let parsed: Value = serde_json::from_str(&raw)
        .map_err(|e| ExecutorError::Internal(format!("invalid JSON in {}: {e}", path.display())))?;
    match parsed {
        Value::Object(map) => Ok(Some(map)),
        _ => Err(ExecutorError::Internal(format!(
            "execution record {} is not a JSON object",
            path.display()
        ))),
    }
}

/// Read a workload-acknowledged checkpoint URI from a receipt JSON file.
pub fn read_checkpoint_receipt_uri(path: &Path) -> Option<String> {
    let raw = fs::read_to_string(path).ok()?;
    let doc: Value = serde_json::from_str(&raw).ok()?;
    let uri = doc.as_object()?.get("checkpoint_uri")?.as_str()?.trim();
    if uri.is_empty() {
        None
    } else {
        Some(uri.to_string())
    }
}

/// Validate a valid POSIX shell identifier for environment variable names.
pub fn is_valid_shell_identifier(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    if !(bytes[0].is_ascii_alphabetic() || bytes[0] == b'_') {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Validate `spec.gang` matching `local_process._validate_gang` / `systemd_transient._validate_gang`.
pub fn validate_gang(spec: &Map<String, Value>, label: &str) -> Result<(), ExecutorError> {
    let Some(gang) = spec.get("gang").and_then(Value::as_object) else {
        return Err(ExecutorError::InvalidConfig(format!(
            "{label} workloads require a gang resource contract"
        )));
    };
    let Some(replicas_val) = gang.get("replicas") else {
        return Err(ExecutorError::InvalidConfig(format!(
            "{label} gang replicas must be an integer"
        )));
    };
    let Some(replicas) = replicas_val.as_i64() else {
        return Err(ExecutorError::InvalidConfig(format!(
            "{label} gang replicas must be an integer"
        )));
    };
    if replicas != 1 {
        return Err(ExecutorError::InvalidConfig(format!(
            "{label} execution supports exactly one replica"
        )));
    }
    if !gang.get("per_replica").is_some_and(Value::is_object) {
        return Err(ExecutorError::InvalidConfig(format!(
            "{label} gang per_replica resources must be a mapping"
        )));
    }
    if let Some(topo) = gang.get("required_topology") {
        if !topo.is_null() {
            let Some(obj) = topo.as_object() else {
                return Err(ExecutorError::InvalidConfig(format!(
                    "{label} required topology must be a mapping"
                )));
            };
            if !obj.is_empty() {
                return Err(ExecutorError::InvalidConfig(format!(
                    "{label} execution does not support topology constraints"
                )));
            }
        }
    }
    Ok(())
}

/// Extract & validate `runtime_env.env_vars` merged below `environment`.
pub fn extract_spec_environment(
    spec: &Map<String, Value>,
    label: &str,
    strict_identifiers: bool,
) -> Result<BTreeMap<String, String>, ExecutorError> {
    let runtime_env = match spec.get("runtime_env") {
        None | Some(Value::Null) => None,
        Some(Value::Object(map)) => Some(map),
        Some(_) => {
            return Err(ExecutorError::InvalidConfig(format!(
                "{label} runtime_env must be a mapping"
            )));
        }
    };
    let mut legacy_env: Option<&Map<String, Value>> = None;
    if let Some(rt) = runtime_env {
        let mut unsupported: Vec<&String> =
            rt.keys().filter(|k| k.as_str() != "env_vars").collect();
        unsupported.sort();
        if let Some(first) = unsupported.first() {
            return Err(ExecutorError::InvalidConfig(format!(
                "{label} execution does not support runtime_env field {first:?}"
            )));
        }
        match rt.get("env_vars") {
            None | Some(Value::Null) => {}
            Some(Value::Object(m)) => legacy_env = Some(m),
            Some(_) => {
                return Err(ExecutorError::InvalidConfig(format!(
                    "{label} environment variables must be a mapping"
                )));
            }
        }
    }
    let neutral_env = match spec.get("environment") {
        None | Some(Value::Null) => None,
        Some(Value::Object(m)) => Some(m),
        Some(_) => {
            return Err(ExecutorError::InvalidConfig(format!(
                "{label} environment variables must be a mapping"
            )));
        }
    };

    let mut result = BTreeMap::new();
    for map in [legacy_env, neutral_env].into_iter().flatten() {
        for (name, raw_val) in map {
            if strict_identifiers {
                if !is_valid_shell_identifier(name) {
                    return Err(ExecutorError::InvalidConfig(format!(
                        "{label} environment variable names must be valid shell identifiers"
                    )));
                }
            } else if name.is_empty() || name != name.trim() {
                return Err(ExecutorError::InvalidConfig(format!(
                    "{label} environment variable names must be non-empty strings"
                )));
            }
            let Some(val) = raw_val.as_str() else {
                return Err(ExecutorError::InvalidConfig(format!(
                    "{label} environment variable {name:?} must have a string value"
                )));
            };
            if strict_identifiers
                && (val.contains('\n') || val.contains('\r') || val.contains('\0'))
            {
                return Err(ExecutorError::InvalidConfig(format!(
                    "{label} environment variable {name:?} must not contain a newline"
                )));
            }
            result.insert(name.clone(), val.to_string());
        }
    }
    result
        .entry("EYVAN_REPLICA_INDEX".to_string())
        .or_insert_with(|| "0".to_string());
    result
        .entry("EYVAN_REPLICA_COUNT".to_string())
        .or_insert_with(|| "1".to_string());
    Ok(result)
}

/// Exact port of `eyvan.worker.distributed_environment.is_distributed_topology_environment_name`.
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

/// Validate a persisted `(generation, fencing_token)` fence against `context`.
pub fn validate_record_fence(
    remote_id: &str,
    record: &Map<String, Value>,
    context: &MutationModel,
    label: &str,
) -> Result<(), ExecutorError> {
    let Some(generation) = record.get("generation").and_then(Value::as_u64) else {
        return Err(ExecutorError::StaleMutation(format!(
            "{label} {remote_id:?} has an invalid persisted generation"
        )));
    };
    let Some(token) = record.get("fencing_token").and_then(Value::as_str) else {
        return Err(ExecutorError::StaleMutation(format!(
            "fencing token does not own {label} {remote_id:?} generation {generation}"
        )));
    };
    if generation != context.generation {
        return Err(ExecutorError::StaleMutation(format!(
            "generation {} does not own {label} {remote_id:?} generation {generation}",
            context.generation
        )));
    }
    if token != context.fencing_token {
        return Err(ExecutorError::StaleMutation(format!(
            "fencing token does not own {label} {remote_id:?} generation {generation}"
        )));
    }
    Ok(())
}

/// Extract the cross-region ban marker detail from log tail text.
pub fn extract_cross_region_ban_detail(tail: &str) -> Option<String> {
    for line in tail.lines().rev() {
        if let Some(idx) = line.find(CROSS_REGION_TRANSFER_BANNED_MARKER) {
            let raw = line[idx + CROSS_REGION_TRANSFER_BANNED_MARKER.len()..].trim();
            let cleaned: String = raw.replace(['\r', '\n'], " ").chars().take(400).collect();
            return Some(if cleaned.is_empty() {
                CROSS_REGION_TRANSFER_BANNED_MARKER.to_string()
            } else {
                cleaned
            });
        }
    }
    None
}

pub fn format_cross_region_ban_message(tail: Option<&str>) -> String {
    if let Some(detail) = tail.and_then(extract_cross_region_ban_detail) {
        format!("{CROSS_REGION_TRANSFER_BANNED_REASON}: {detail}")
    } else {
        format!(
            "{CROSS_REGION_TRANSFER_BANNED_REASON}: workload terminated with exit code {CROSS_REGION_TRANSFER_BANNED_EXIT_CODE}"
        )
    }
}

/// Rewrite `-m eyvan.worker.runtime.callable_worker` into `<callable_shim>` when configured,
/// and bind bare `python` to `python_bin` if provided.
pub fn rewrite_workload_entrypoint(
    entrypoint: &str,
    callable_shim: Option<&Path>,
    python_bin: Option<&str>,
) -> String {
    const CONTROL_TOKENS: &[&str] = &["&", "&&", "|", "|&", ";", ";;", "(", ")"];
    if let Some(shim) = callable_shim {
        if let Some(mut parts) = shlex::split(entrypoint) {
            let has_shell_control = parts.iter().any(|p| CONTROL_TOKENS.contains(&p.as_str()));
            if !has_shell_control && parts.len() >= 3 {
                let mut rewritten = false;
                let mut i = 0;
                while i + 2 < parts.len() {
                    if parts[i + 1] == "-m"
                        && parts[i + 2] == "eyvan.worker.runtime.callable_worker"
                    {
                        if parts[i] == "python" {
                            if let Some(py) = python_bin {
                                parts[i] = py.to_string();
                            }
                        }
                        parts.remove(i + 1); // remove "-m"
                        parts[i + 1] = shim.to_string_lossy().into_owned();
                        rewritten = true;
                        break;
                    }
                    i += 1;
                }
                if rewritten {
                    if let Ok(joined) = shlex::try_join(parts.iter().map(String::as_str)) {
                        return joined;
                    }
                }
            }
        }
    }
    if let Some(py) = python_bin {
        if let Some(rest) = entrypoint.strip_prefix("python ") {
            if let Ok(quoted_py) = shlex::try_quote(py) {
                return format!("{quoted_py} {rest}");
            }
        }
    }
    entrypoint.to_string()
}

/// Inherited environment stripped of every `EYVAN_*` variable so native-worker
/// secrets and host configuration can never leak into workload child processes.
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
