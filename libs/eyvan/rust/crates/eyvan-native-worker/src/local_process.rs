// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Portable POSIX process-group execution backend (`LocalProcessExecutor`).
//!
//! Works identically on macOS and Linux:
//! - Launches each workload inside a dedicated session & process group (`setsid`)
//!   with scrubbed inherited environment (zero `EYVAN_*` leakage).
//! - Supervises each live child asynchronously without spawning a heavyweight
//!   Python supervisor process per workload.
//! - Enforces logical workload fencing (`generation` / `fencing_token` /
//!   `remote_id`) and supersedes predecessor attempts atomically.
//! - Guarantees zero orphan child processes on stop, retire, crash, or daemon
//!   shutdown (`killpg` TERM -> KILL + full group quiescence verification + reap).
//! - Supports `log-page` (`b<byte_offset>` cursors), `process-status`
//!   introspection, diagnostic `exec`, `reclaim-notice` (`SIGUSR1` + atomic
//!   notice JSON), and `checkpoint-uri` receipt reading.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};
use tokio::process::Command;
use tokio::sync::{mpsc, Notify};

use crate::executor::{
    atomic_write_json, extract_spec_environment, format_cross_region_ban_message, load_json_object,
    random_token_hex, read_checkpoint_receipt_uri, record_hash_name, rewrite_workload_entrypoint,
    scrubbed_inherited_env, validate_gang, validate_record_fence,
    without_distributed_topology_overrides, BoxFuture, ExecutionBackend, ExecutorError, FileLock,
    CHECKPOINT_RECEIPT_PATH_ENV, CROSS_REGION_TRANSFER_BANNED_EXIT_CODE,
    CROSS_REGION_TRANSFER_BANNED_REASON, RECLAIM_NOTICE_PATH_ENV,
};
use crate::log_records::{LogPage, LogRecord, LogStream};
use crate::models::{
    utcnow_iso, ExecutionWorkloadObservation, ExecutionWorkloadStatus, MutationModel,
};
use crate::redact::redact_secret_material;
use crate::stage_executor::create_private_dir_all;

const LOCAL_LOG_PAGE_MAX_BYTES: usize = 8 * 1024 * 1024;
const CROSS_REGION_BAN_LOG_TAIL_BYTES: u64 = 64 * 1024;
const DEFAULT_STOP_GRACE_S: f64 = 30.0;

#[derive(Debug)]
enum StopSignal {
    Stop,
    Reclaim { grace_s: u32 },
    ForceKill,
}

struct LiveProcessHandle {
    pid: u32,
    stop_tx: mpsc::UnboundedSender<StopSignal>,
    done: Arc<Notify>,
}

pub struct LocalProcessExecutor {
    state_dir: PathBuf,
    jobs_dir: PathBuf,
    logs_dir: PathBuf,
    workloads_dir: PathBuf,
    notices_dir: PathBuf,
    callable_shim: Option<PathBuf>,
    python_bin: Option<String>,
    live: Arc<Mutex<HashMap<String, LiveProcessHandle>>>,
}

impl LocalProcessExecutor {
    pub fn new(
        state_dir: PathBuf,
        callable_shim: Option<PathBuf>,
        python_bin: Option<String>,
    ) -> Result<Self, ExecutorError> {
        let jobs_dir = state_dir.join("jobs");
        let logs_dir = state_dir.join("logs");
        let workloads_dir = state_dir.join("workloads");
        let notices_dir = state_dir.join("notices");
        for dir in [
            &state_dir,
            &jobs_dir,
            &logs_dir,
            &workloads_dir,
            &notices_dir,
        ] {
            create_private_dir_all(dir)
                .map_err(|e| ExecutorError::Internal(format!("could not create state dir: {e}")))?;
            let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
        }
        Ok(Self {
            state_dir,
            jobs_dir,
            logs_dir,
            workloads_dir,
            notices_dir,
            callable_shim,
            python_bin,
            live: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    fn record_path(&self, remote_id: &str) -> PathBuf {
        self.jobs_dir
            .join(format!("{}.json", record_hash_name(remote_id)))
    }

    fn record_lock_path(&self, remote_id: &str) -> PathBuf {
        self.jobs_dir
            .join(format!("{}.lock", record_hash_name(remote_id)))
    }

    fn log_path(&self, remote_id: &str) -> PathBuf {
        self.logs_dir
            .join(format!("{}.log", record_hash_name(remote_id)))
    }

    fn workload_fence_path(&self, workload_id: &str) -> PathBuf {
        self.workloads_dir
            .join(format!("{}.json", record_hash_name(workload_id)))
    }

    fn workload_fence_lock_path(&self, workload_id: &str) -> PathBuf {
        self.workloads_dir
            .join(format!("{}.lock", record_hash_name(workload_id)))
    }

    fn notice_paths(&self, remote_id: &str) -> (PathBuf, PathBuf) {
        let hash = record_hash_name(remote_id);
        (
            self.notices_dir.join(format!("{hash}.reclaim.json")),
            self.notices_dir.join(format!("{hash}.checkpoint.json")),
        )
    }

    pub fn live_count(&self) -> usize {
        self.live.lock().map(|m| m.len()).unwrap_or(0)
    }

    fn read_record_locked(
        &self,
        remote_id: &str,
    ) -> Result<Option<Map<String, Value>>, ExecutorError> {
        let _lock = FileLock::acquire_exclusive(&self.record_lock_path(remote_id))?;
        load_json_object(&self.record_path(remote_id))
    }

    fn mutate_record_locked<F>(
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
        record.insert("updated_at".to_string(), Value::String(utcnow_iso()));
        atomic_write_json(&path, &record, 0o600)?;
        Ok(Some(record))
    }

    async fn claim_logical_workload(
        &self,
        workload_id: &str,
        remote_id: &str,
        context: &MutationModel,
    ) -> Result<(), ExecutorError> {
        let fence_path = self.workload_fence_path(workload_id);
        let predecessor = {
            let current = load_json_object(&fence_path)?;
            if let Some(curr) = current {
                let gen = curr
                    .get("generation")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        ExecutorError::StaleMutation(format!(
                            "logical workload {workload_id:?} has an invalid persisted fence"
                        ))
                    })?;
                let token = curr
                    .get("fencing_token")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ExecutorError::StaleMutation(format!(
                            "logical workload {workload_id:?} has an invalid persisted fence"
                        ))
                    })?;
                let owner_remote =
                    curr.get("remote_id")
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            ExecutorError::StaleMutation(format!(
                                "logical workload {workload_id:?} has an invalid persisted fence"
                            ))
                        })?;
                if context.generation < gen {
                    return Err(ExecutorError::StaleMutation(format!(
                        "generation {} is older than logical workload {workload_id:?} generation {gen}",
                        context.generation
                    )));
                }
                if context.generation == gen {
                    if token != context.fencing_token {
                        return Err(ExecutorError::StaleMutation(format!(
                            "fencing token does not own logical workload {workload_id:?} generation {gen}"
                        )));
                    }
                    if owner_remote != remote_id {
                        return Err(ExecutorError::StaleMutation(format!(
                            "submission {remote_id:?} does not own logical workload {workload_id:?} generation {gen}"
                        )));
                    }
                    return Ok(());
                }
                Some((gen, token.to_string(), owner_remote.to_string()))
            } else {
                None
            }
        };

        if let Some((pred_gen, pred_token, pred_remote_id)) = &predecessor {
            self.retire_inner(
                pred_remote_id,
                MutationModel {
                    idempotency_key: format!("supersede:{workload_id}:{}", context.generation),
                    generation: *pred_gen,
                    fencing_token: pred_token.clone(),
                    correlation_id: None,
                },
            )
            .await?;
        }

        let mut fence = Map::new();
        fence.insert(
            "workload_id".to_string(),
            Value::String(workload_id.to_string()),
        );
        fence.insert(
            "generation".to_string(),
            Value::Number(context.generation.into()),
        );
        fence.insert(
            "fencing_token".to_string(),
            Value::String(context.fencing_token.clone()),
        );
        fence.insert(
            "remote_id".to_string(),
            Value::String(remote_id.to_string()),
        );
        if let Some((pred_gen, pred_token, pred_remote_id)) = predecessor {
            fence.insert(
                "predecessor".to_string(),
                json!({
                    "generation": pred_gen,
                    "fencing_token": pred_token,
                    "remote_id": pred_remote_id,
                }),
            );
        }
        fence.insert("updated_at".to_string(), Value::String(utcnow_iso()));
        atomic_write_json(&fence_path, &fence, 0o600)?;
        Ok(())
    }

    async fn submit_inner(
        &self,
        spec: Map<String, Value>,
        context: MutationModel,
    ) -> Result<String, ExecutorError> {
        let entrypoint = spec
            .get("entrypoint")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                ExecutorError::InvalidConfig(
                    "native-local workloads require a non-empty entrypoint".to_string(),
                )
            })?
            .to_string();
        validate_gang(&spec, "native-local")?;
        let mut environment = extract_spec_environment(&spec, "native-local", false)?;
        let runtime_env_dir = std::env::var("EYVAN_RUNTIME_ENV_DIR")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                self.state_dir
                    .join("runtime-envs")
                    .to_string_lossy()
                    .into_owned()
            });
        environment
            .entry("EYVAN_RUNTIME_ENV_DIR".to_string())
            .or_insert(runtime_env_dir);
        let workspace_dir = std::env::var("EYVAN_WORKSPACE_DIR")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                self.state_dir
                    .join("workspaces")
                    .to_string_lossy()
                    .into_owned()
            });
        environment
            .entry("EYVAN_WORKSPACE_DIR".to_string())
            .or_insert(workspace_dir);

        let remote_id = match spec.get("submission_id") {
            None | Some(Value::Null) => context.idempotency_key.trim().to_string(),
            Some(Value::String(s)) => s.trim().to_string(),
            Some(_) => {
                return Err(ExecutorError::InvalidConfig(
                    "native-local submission ID must be a string".to_string(),
                ));
            }
        };
        if remote_id.is_empty() {
            return Err(ExecutorError::InvalidConfig(
                "native-local submission ID must be non-empty".to_string(),
            ));
        }

        let metadata = match spec.get("metadata") {
            None | Some(Value::Null) => Map::new(),
            Some(Value::Object(m)) => m.clone(),
            Some(_) => {
                return Err(ExecutorError::InvalidConfig(
                    "native-local workload metadata must be a JSON object".to_string(),
                ));
            }
        };
        let workload_id = match metadata.get("eyvan_workload_id") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
            Some(_) => {
                return Err(ExecutorError::InvalidConfig(
                    "native-local eyvan_workload_id must be a non-empty string".to_string(),
                ));
            }
        };

        // Pre-check existing record fence BEFORE advancing logical workload fence.
        if let Some(existing) = self.read_record_locked(&remote_id)? {
            validate_record_fence(&remote_id, &existing, &context, "local execution")?;
        }

        // Hold logical workload lock across fence claim + record publication.
        let _workload_lock = if let Some(ref wid) = workload_id {
            let lock = FileLock::acquire_exclusive(&self.workload_fence_lock_path(wid))?;
            self.claim_logical_workload(wid, &remote_id, &context)
                .await?;
            Some(lock)
        } else {
            None
        };

        let record_path = self.record_path(&remote_id);
        let log_path = self.log_path(&remote_id);
        let (notice_path, receipt_path) = self.notice_paths(&remote_id);
        environment
            .entry(RECLAIM_NOTICE_PATH_ENV.to_string())
            .or_insert_with(|| notice_path.to_string_lossy().into_owned());
        environment
            .entry(CHECKPOINT_RECEIPT_PATH_ENV.to_string())
            .or_insert_with(|| receipt_path.to_string_lossy().into_owned());

        let stop_grace_s = spec
            .get("stop_grace_s")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0);

        let _rec_lock = FileLock::acquire_exclusive(&self.record_lock_path(&remote_id))?;
        if let Some(existing) = load_json_object(&record_path)? {
            validate_record_fence(&remote_id, &existing, &context, "local execution")?;
            return Ok(remote_id);
        }

        let now = utcnow_iso();
        let worker_token = random_token_hex(18);
        let mut record = Map::new();
        record.insert("remote_id".to_string(), Value::String(remote_id.clone()));
        record.insert(
            "status".to_string(),
            Value::String(ExecutionWorkloadStatus::Pending.as_str().to_string()),
        );
        record.insert(
            "message".to_string(),
            Value::String("waiting for native-local worker".to_string()),
        );
        record.insert(
            "generation".to_string(),
            Value::Number(context.generation.into()),
        );
        record.insert(
            "fencing_token".to_string(),
            Value::String(context.fencing_token.clone()),
        );
        record.insert(
            "idempotency_key".to_string(),
            Value::String(context.idempotency_key.clone()),
        );
        record.insert("entrypoint".to_string(), Value::String(entrypoint.clone()));
        record.insert(
            "environment".to_string(),
            Value::Object(
                environment
                    .iter()
                    .map(|(k, v)| (k.clone(), Value::String(v.clone())))
                    .collect(),
            ),
        );
        record.insert("metadata".to_string(), Value::Object(metadata));
        record.insert("worker_token".to_string(), Value::String(worker_token));
        record.insert("stop_requested".to_string(), Value::Bool(false));
        record.insert("reclaim_notified".to_string(), Value::Bool(false));
        record.insert("exit_code".to_string(), Value::Null);
        record.insert("created_at".to_string(), Value::String(now.clone()));
        record.insert("updated_at".to_string(), Value::String(now.clone()));
        record.insert("started_at".to_string(), Value::Null);
        record.insert("finished_at".to_string(), Value::Null);
        record.insert(
            "log_path".to_string(),
            Value::String(log_path.to_string_lossy().into_owned()),
        );
        record.insert(
            "notice_path".to_string(),
            Value::String(notice_path.to_string_lossy().into_owned()),
        );
        record.insert(
            "receipt_path".to_string(),
            Value::String(receipt_path.to_string_lossy().into_owned()),
        );
        record.insert("command_pid".to_string(), Value::Null);
        record.insert("group_quiescent".to_string(), Value::Bool(false));
        record.insert(
            "stop_grace_s".to_string(),
            stop_grace_s
                .and_then(serde_json::Number::from_f64)
                .map(Value::Number)
                .unwrap_or(Value::Null),
        );
        record.insert("checkpoint_uri".to_string(), Value::Null);
        atomic_write_json(&record_path, &record, 0o600)?;

        // Prepare private 0600 log file from birth.
        if let Some(parent) = log_path.parent() {
            create_private_dir_all(parent)
                .map_err(|e| ExecutorError::Internal(format!("could not create log dir: {e}")))?;
        }
        let log_file = OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(&log_path)
            .map_err(|e| ExecutorError::Internal(format!("could not open log file: {e}")))?;
        let _ = log_file.set_permissions(fs::Permissions::from_mode(0o600));
        let log_stderr = log_file
            .try_clone()
            .map_err(|e| ExecutorError::Internal(format!("could not clone log fd: {e}")))?;

        let effective_entrypoint = rewrite_workload_entrypoint(
            &entrypoint,
            self.callable_shim.as_deref(),
            self.python_bin.as_deref(),
        );
        let mut child_env = scrubbed_inherited_env();
        child_env.insert("PYTHONUNBUFFERED".to_string(), "1".to_string());
        for (k, v) in &environment {
            child_env.insert(k.clone(), v.clone());
        }

        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c")
            .arg(&effective_entrypoint)
            .env_clear()
            .envs(&child_env)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_stderr));

        // Create a fresh session & process group (`pgid == sid == child.pid`)
        // so signaling `-pgid` cleanly reaches every background child.
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }

        let child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                record.insert(
                    "status".to_string(),
                    Value::String(ExecutionWorkloadStatus::Failed.as_str().to_string()),
                );
                record.insert(
                    "message".to_string(),
                    Value::String(format!("failed to launch native-local worker: {err}")),
                );
                record.insert("finished_at".to_string(), Value::String(utcnow_iso()));
                record.insert("updated_at".to_string(), Value::String(utcnow_iso()));
                record.insert("group_quiescent".to_string(), Value::Bool(true));
                let _ = atomic_write_json(&record_path, &record, 0o600);
                return Err(ExecutorError::Internal(format!(
                    "failed to launch native-local worker: {err}"
                )));
            }
        };

        let pid = child.id().ok_or_else(|| {
            ExecutorError::Internal("spawned child exited before PID observation".to_string())
        })?;
        record.insert(
            "status".to_string(),
            Value::String(ExecutionWorkloadStatus::Running.as_str().to_string()),
        );
        record.insert(
            "message".to_string(),
            Value::String("native-local command is running".to_string()),
        );
        record.insert("command_pid".to_string(), Value::Number(pid.into()));
        record.insert("started_at".to_string(), Value::String(utcnow_iso()));
        record.insert("updated_at".to_string(), Value::String(utcnow_iso()));
        atomic_write_json(&record_path, &record, 0o600)?;

        let (stop_tx, stop_rx) = mpsc::unbounded_channel();
        let done = Arc::new(Notify::new());
        {
            let mut guard = self.live.lock().unwrap();
            guard.insert(
                remote_id.clone(),
                LiveProcessHandle {
                    pid,
                    stop_tx,
                    done: Arc::clone(&done),
                },
            );
        }

        // Spawn async supervisor that owns the child, forwards signals, quiesces
        // the entire process group, reaps the child, and removes the live handle.
        let sup_remote_id = remote_id.clone();
        let sup_record_path = record_path.clone();
        let sup_lock_path = self.record_lock_path(&remote_id);
        let sup_log_path = log_path.clone();
        let sup_receipt_path = receipt_path.clone();
        let sup_live = Arc::clone(&self.live);
        let sup_done = Arc::clone(&done);
        let default_grace = stop_grace_s.unwrap_or(DEFAULT_STOP_GRACE_S);

        tokio::spawn(async move {
            supervise_local_child(
                sup_remote_id,
                pid,
                child,
                stop_rx,
                sup_record_path,
                sup_lock_path,
                sup_log_path,
                sup_receipt_path,
                default_grace,
                sup_live,
                sup_done,
            )
            .await;
        });

        Ok(remote_id)
    }

    async fn stop_inner(
        &self,
        remote_id: &str,
        context: MutationModel,
    ) -> Result<(), ExecutorError> {
        let Some(record) = self.read_record_locked(remote_id)? else {
            return Ok(());
        };
        validate_record_fence(remote_id, &record, &context, "local execution")?;
        let status = parse_persisted_status(&record)?;
        if status.is_terminal() {
            return Ok(());
        }
        self.mutate_record_locked(remote_id, |rec| {
            rec.insert("stop_requested".to_string(), Value::Bool(true));
            rec.insert(
                "message".to_string(),
                Value::String("native-local stop requested".to_string()),
            );
        })?;
        let tx = self
            .live
            .lock()
            .unwrap()
            .get(remote_id)
            .map(|h| h.stop_tx.clone());
        if let Some(tx) = tx {
            let _ = tx.send(StopSignal::Stop);
        }
        Ok(())
    }

    async fn retire_inner(
        &self,
        remote_id: &str,
        context: MutationModel,
    ) -> Result<(), ExecutorError> {
        let Some(record) = self.read_record_locked(remote_id)? else {
            return Ok(());
        };
        validate_record_fence(remote_id, &record, &context, "local execution")?;
        self.stop_inner(remote_id, context).await?;

        let timeout_s = std::env::var("EYVAN_SUPERSEDE_WAIT_TIMEOUT_S")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(300.0)
            .max(0.1);
        let poll_s = std::env::var("EYVAN_SUPERSEDE_POLL_S")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(0.1)
            .max(0.01);

        let deadline = Instant::now() + Duration::from_secs_f64(timeout_s);
        let done_notify = self
            .live
            .lock()
            .unwrap()
            .get(remote_id)
            .map(|h| Arc::clone(&h.done));

        while Instant::now() < deadline {
            let obs = self.status(remote_id)?;
            if obs.status.is_terminal() {
                return Ok(());
            }
            if obs.status == ExecutionWorkloadStatus::Indeterminate {
                break;
            }
            if let Some(ref notify) = done_notify {
                let _ = tokio::time::timeout(
                    Duration::from_secs_f64(poll_s.min(0.05)),
                    notify.notified(),
                )
                .await;
            } else {
                tokio::time::sleep(Duration::from_secs_f64(poll_s.min(0.05))).await;
            }
        }

        // Escalate to SIGKILL on timeout
        let tx = self
            .live
            .lock()
            .unwrap()
            .get(remote_id)
            .map(|h| h.stop_tx.clone());
        if let Some(tx) = tx {
            let _ = tx.send(StopSignal::ForceKill);
            if let Some(ref notify) = done_notify {
                let _ = tokio::time::timeout(Duration::from_secs(3), notify.notified()).await;
            }
        }
        let final_obs = self.status(remote_id)?;
        if final_obs.status.is_terminal() {
            return Ok(());
        }
        let _ = self.mutate_record_locked(remote_id, |rec| {
            rec.insert("stop_requested".to_string(), Value::Bool(true));
            rec.insert(
                "status".to_string(),
                Value::String(ExecutionWorkloadStatus::Indeterminate.as_str().to_string()),
            );
            rec.insert(
                "message".to_string(),
                Value::String(
                    "native-local retirement timed out; workload ownership is ambiguous"
                        .to_string(),
                ),
            );
            rec.insert("finished_at".to_string(), Value::String(utcnow_iso()));
        });
        Err(ExecutorError::Internal(format!(
            "cannot safely retire native-local execution {remote_id:?} before its timeout"
        )))
    }
}

#[allow(clippy::too_many_arguments)]
async fn supervise_local_child(
    remote_id: String,
    pid: u32,
    mut child: tokio::process::Child,
    mut stop_rx: mpsc::UnboundedReceiver<StopSignal>,
    record_path: PathBuf,
    lock_path: PathBuf,
    log_path: PathBuf,
    receipt_path: PathBuf,
    default_grace_s: f64,
    live: Arc<Mutex<HashMap<String, LiveProcessHandle>>>,
    done: Arc<Notify>,
) {
    let mut stop_requested = false;
    let mut reclaim_signaled = false;
    let mut escalated = false;
    let mut grace_deadline: Option<tokio::time::Instant> = None;

    let exit_status = loop {
        if let Some(deadline) = grace_deadline {
            tokio::select! {
                res = child.wait() => break res,
                Some(sig) = stop_rx.recv() => {
                    handle_stop_signal(
                        pid,
                        sig,
                        &mut stop_requested,
                        &mut reclaim_signaled,
                        &mut escalated,
                        &mut grace_deadline,
                        default_grace_s,
                    );
                }
                () = tokio::time::sleep_until(deadline) => {
                    let _ = killpg_safe(pid, libc::SIGKILL);
                    break child.wait().await;
                }
            }
        } else {
            tokio::select! {
                res = child.wait() => break res,
                Some(sig) = stop_rx.recv() => {
                    handle_stop_signal(
                        pid,
                        sig,
                        &mut stop_requested,
                        &mut reclaim_signaled,
                        &mut escalated,
                        &mut grace_deadline,
                        default_grace_s,
                    );
                }
            }
        }
    };

    // Ensure no background descendants survive in the process group.
    let pgid = pid;
    let quiescent = tokio::task::spawn_blocking(move || {
        quiesce_process_group(pgid, Duration::from_millis(250))
    })
    .await
    .unwrap_or(false);

    let exit_code: Option<i32> = match exit_status {
        Ok(status) => status.code().or_else(|| status.signal().map(|sig| -sig)),
        Err(_) => None,
    };

    let acknowledged_uri = read_checkpoint_receipt_uri(&receipt_path);

    if let Ok(_lock) = FileLock::acquire_exclusive(&lock_path) {
        if let Ok(Some(mut record)) = load_json_object(&record_path) {
            let stopped = stop_requested
                || reclaim_signaled
                || record
                    .get("stop_requested")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
            let final_status = if !quiescent {
                ExecutionWorkloadStatus::Indeterminate
            } else if stopped {
                ExecutionWorkloadStatus::Stopped
            } else if exit_code == Some(0) {
                ExecutionWorkloadStatus::Succeeded
            } else {
                ExecutionWorkloadStatus::Failed
            };
            let message = if !quiescent {
                "native-local command group did not quiesce".to_string()
            } else if stopped {
                "native-local command was stopped".to_string()
            } else if exit_code == Some(0) {
                "native-local command completed".to_string()
            } else if exit_code == Some(CROSS_REGION_TRANSFER_BANNED_EXIT_CODE) {
                let tail = read_log_tail(&log_path, CROSS_REGION_BAN_LOG_TAIL_BYTES);
                format_cross_region_ban_message(tail.as_deref())
            } else {
                format!(
                    "native-local command exited with code {}",
                    exit_code.map_or_else(|| "unknown".to_string(), |c| c.to_string())
                )
            };
            record.insert(
                "status".to_string(),
                Value::String(final_status.as_str().to_string()),
            );
            record.insert("message".to_string(), Value::String(message));
            if let Some(uri) = acknowledged_uri {
                record.insert("checkpoint_uri".to_string(), Value::String(uri));
            }
            record.insert(
                "exit_code".to_string(),
                exit_code
                    .map(|c| Value::Number(c.into()))
                    .unwrap_or(Value::Null),
            );
            record.insert("finished_at".to_string(), Value::String(utcnow_iso()));
            record.insert("updated_at".to_string(), Value::String(utcnow_iso()));
            record.insert("group_quiescent".to_string(), Value::Bool(quiescent));
            let _ = atomic_write_json(&record_path, &record, 0o600);
        }
    }

    if let Ok(mut guard) = live.lock() {
        guard.remove(&remote_id);
    }
    done.notify_waiters();
}

fn handle_stop_signal(
    pid: u32,
    sig: StopSignal,
    stop_requested: &mut bool,
    reclaim_signaled: &mut bool,
    escalated: &mut bool,
    grace_deadline: &mut Option<tokio::time::Instant>,
    default_grace_s: f64,
) {
    *stop_requested = true;
    match sig {
        StopSignal::ForceKill => {
            let _ = killpg_safe(pid, libc::SIGKILL);
            *grace_deadline = Some(tokio::time::Instant::now());
        }
        StopSignal::Reclaim { grace_s } => {
            *reclaim_signaled = true;
            let _ = killpg_safe(pid, libc::SIGUSR1);
            *grace_deadline =
                Some(tokio::time::Instant::now() + Duration::from_secs(u64::from(grace_s.max(1))));
        }
        StopSignal::Stop => {
            let _ = killpg_safe(pid, libc::SIGTERM);
            if *reclaim_signaled && !*escalated {
                *escalated = true;
                let bounded = tokio::time::Instant::now() + Duration::from_secs(2);
                *grace_deadline = Some(grace_deadline.map(|d| d.min(bounded)).unwrap_or(bounded));
            } else if grace_deadline.is_none() {
                // Bound interactive stop grace cleanly while still honoring fast TERM exits.
                let grace = default_grace_s.clamp(0.25, 30.0);
                *grace_deadline =
                    Some(tokio::time::Instant::now() + Duration::from_secs_f64(grace));
            }
        }
    }
}

fn killpg_safe(pgid: u32, signal: libc::c_int) -> bool {
    if pgid == 0 {
        return false;
    }
    let Ok(pgid_i32) = libc::pid_t::try_from(pgid) else {
        return false;
    };
    unsafe { libc::killpg(pgid_i32, signal) == 0 }
}

fn process_group_exists_kernel(pgid: u32) -> bool {
    if pgid == 0 {
        return false;
    }
    let Ok(pgid_i32) = libc::pid_t::try_from(pgid) else {
        return false;
    };
    let rc = unsafe { libc::killpg(pgid_i32, 0) };
    if rc == 0 {
        return true;
    }
    let err = std::io::Error::last_os_error();
    err.raw_os_error() != Some(libc::ESRCH)
}

/// Inspect live non-zombie PIDs belonging to `pgid`.
pub fn process_group_live_pids(pgid: u32) -> Option<Vec<u32>> {
    if pgid == 0 || !process_group_exists_kernel(pgid) {
        return Some(Vec::new());
    }
    #[cfg(target_os = "linux")]
    {
        if let Some(pids) = linux_proc_group_live_pids(pgid) {
            return Some(pids);
        }
    }
    match std::process::Command::new("ps")
        .args(["-axo", "pid=,pgid=,stat="])
        .output()
    {
        Ok(output) if output.status.success() => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let mut pids = Vec::new();
            for line in stdout.lines() {
                let mut parts = line.split_whitespace();
                let (Some(p_str), Some(g_str), Some(stat_str)) =
                    (parts.next(), parts.next(), parts.next())
                else {
                    continue;
                };
                if let (Ok(p), Ok(g)) = (p_str.parse::<u32>(), g_str.parse::<u32>()) {
                    if g == pgid && !stat_str.starts_with('Z') {
                        pids.push(p);
                    }
                }
            }
            pids.sort_unstable();
            Some(pids)
        }
        _ => {
            // When `ps` is unavailable (e.g. restricted sandbox without setuid ps),
            // rely directly on kernel `killpg(pgid, 0)` liveness.
            if process_group_exists_kernel(pgid) {
                Some(vec![pgid])
            } else {
                Some(Vec::new())
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn linux_proc_group_live_pids(target_pgid: u32) -> Option<Vec<u32>> {
    let entries = fs::read_dir("/proc").ok()?;
    let mut pids = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let Ok(pid) = name_str.parse::<u32>() else {
            continue;
        };
        let Ok(stat) = fs::read_to_string(entry.path().join("stat")) else {
            continue;
        };
        let Some((_, suffix)) = stat.rsplit_once(')') else {
            continue;
        };
        let mut fields = suffix.split_whitespace();
        // field 0 = state, field 1 = ppid, field 2 = pgrp
        let state = fields.next().unwrap_or("");
        let _ppid = fields.next();
        let pgrp = fields.next().and_then(|s| s.parse::<u32>().ok());
        if pgrp == Some(target_pgid) && state != "Z" {
            pids.push(pid);
        }
    }
    pids.sort_unstable();
    Some(pids)
}

fn group_has_live_members(pgid: u32) -> bool {
    match process_group_live_pids(pgid) {
        Some(pids) => !pids.is_empty(),
        // Conservative fail-closed: unknown liveness is not quiescence.
        None => true,
    }
}

/// TERM -> KILL an owned process group and verify no executable member remains.
pub fn quiesce_process_group(pgid: u32, grace: Duration) -> bool {
    if !group_has_live_members(pgid) {
        return true;
    }
    for (sig, wait) in [
        (libc::SIGTERM, grace),
        (libc::SIGKILL, Duration::from_secs(2)),
    ] {
        let _ = killpg_safe(pgid, sig);
        let deadline = Instant::now() + wait;
        while Instant::now() < deadline {
            if !group_has_live_members(pgid) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    !group_has_live_members(pgid)
}

fn parse_persisted_status(
    record: &Map<String, Value>,
) -> Result<ExecutionWorkloadStatus, ExecutorError> {
    let raw = record
        .get("status")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            ExecutorError::Internal("local execution has no persisted status".to_string())
        })?;
    ExecutionWorkloadStatus::from_wire_str(raw).ok_or_else(|| {
        ExecutorError::Internal(format!(
            "local execution has unsupported persisted status {raw:?}"
        ))
    })
}

const MAX_EXEC_OUTPUT_BYTES: u64 = 8 * 1024 * 1024;

fn read_log_tail(log_path: &Path, max_bytes: u64) -> Option<String> {
    let mut file = File::open(log_path).ok()?;
    let size = file.metadata().ok()?.len();
    let start = size.saturating_sub(max_bytes);
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut buf = Vec::new();
    file.take(max_bytes).read_to_end(&mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

async fn read_bounded_pipe<R>(pipe: Option<R>, max_bytes: u64) -> Vec<u8>
where
    R: tokio::io::AsyncRead + Unpin,
{
    use tokio::io::AsyncReadExt;
    let Some(mut pipe) = pipe else {
        return Vec::new();
    };
    let mut buf = Vec::new();
    let _ = (&mut pipe).take(max_bytes).read_to_end(&mut buf).await;
    // Drain any excess bytes in a tiny reusable buffer so a verbose child never
    // blocks on OS pipe backpressure while daemon memory remains strictly capped.
    let mut discard = [0u8; 16 * 1024];
    loop {
        match pipe.read(&mut discard).await {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
    }
    buf
}

fn parse_local_log_cursor(after: &str) -> Result<u64, String> {
    if after.is_empty() {
        return Ok(0);
    }
    let Some(digits) = after.strip_prefix('b') else {
        return Err(format!("invalid local log cursor {after:?}"));
    };
    let valid_canonical = digits == "0"
        || (!digits.is_empty()
            && (b'1'..=b'9').contains(&digits.as_bytes()[0])
            && digits.bytes().all(|b| b.is_ascii_digit()));
    if !valid_canonical {
        return Err(format!("invalid local log cursor {after:?}"));
    }
    digits
        .parse::<u64>()
        .map_err(|_| format!("invalid local log cursor {after:?}"))
}

fn trim_incomplete_utf8_tail(data: &[u8]) -> &[u8] {
    if data.is_empty() {
        return data;
    }
    let end = data.len();
    let mut idx = end - 1;
    let mut continuations = 0;
    while continuations < 3 && (data[idx] & 0xC0) == 0x80 {
        if idx == 0 {
            return data;
        }
        idx -= 1;
        continuations += 1;
    }
    let lead = data[idx];
    if lead < 0x80 {
        return data;
    }
    let expected = if (lead & 0xE0) == 0xC0 {
        2
    } else if (lead & 0xF0) == 0xE0 {
        3
    } else if (lead & 0xF8) == 0xF0 {
        4
    } else {
        return data;
    };
    if end - idx < expected && idx > 0 {
        &data[..idx]
    } else {
        data
    }
}

fn strip_line_ending(raw: &[u8], force_split: bool) -> &[u8] {
    if let Some(stripped) = raw.strip_suffix(b"\r\n") {
        stripped
    } else if let Some(stripped) = raw.strip_suffix(b"\n") {
        stripped
    } else if force_split {
        raw
    } else {
        let mut end = raw.len();
        while end > 0 && matches!(raw[end - 1], b'\r' | b'\n') {
            end -= 1;
        }
        &raw[..end]
    }
}

impl ExecutionBackend for LocalProcessExecutor {
    fn submit<'a>(
        &'a self,
        spec: Map<String, Value>,
        context: MutationModel,
    ) -> BoxFuture<'a, Result<String, ExecutorError>> {
        Box::pin(self.submit_inner(spec, context))
    }

    fn status(&self, remote_id: &str) -> Result<ExecutionWorkloadObservation, ExecutorError> {
        let Some(record) = self.read_record_locked(remote_id)? else {
            return Ok(ExecutionWorkloadObservation {
                remote_id: remote_id.to_string(),
                status: ExecutionWorkloadStatus::NotFound,
                message: "local execution is absent".to_string(),
            });
        };
        let status = parse_persisted_status(&record)?;
        let mut message = record
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if status == ExecutionWorkloadStatus::Failed
            && record.get("exit_code").and_then(Value::as_i64)
                == Some(i64::from(CROSS_REGION_TRANSFER_BANNED_EXIT_CODE))
            && !message.starts_with(&format!("{CROSS_REGION_TRANSFER_BANNED_REASON}:"))
        {
            let log_path = record
                .get("log_path")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| self.log_path(remote_id));
            let tail = read_log_tail(&log_path, CROSS_REGION_BAN_LOG_TAIL_BYTES);
            message = format_cross_region_ban_message(tail.as_deref());
        }
        Ok(ExecutionWorkloadObservation {
            remote_id: remote_id.to_string(),
            status,
            message,
        })
    }

    fn stop<'a>(
        &'a self,
        remote_id: &'a str,
        context: MutationModel,
    ) -> BoxFuture<'a, Result<(), ExecutorError>> {
        Box::pin(self.stop_inner(remote_id, context))
    }

    fn retire<'a>(
        &'a self,
        remote_id: &'a str,
        context: MutationModel,
    ) -> BoxFuture<'a, Result<(), ExecutorError>> {
        Box::pin(self.retire_inner(remote_id, context))
    }

    fn checkpoint<'a>(
        &'a self,
        remote_id: &'a str,
        hook: &'a str,
        output_uri: Option<&'a str>,
        context: MutationModel,
    ) -> BoxFuture<'a, Result<String, ExecutorError>> {
        let remote_id_owned = remote_id.to_string();
        let hook_owned = hook.to_string();
        let output_uri_owned = output_uri.map(str::to_string);
        Box::pin(async move {
            if hook_owned.trim().is_empty() {
                return Err(ExecutorError::InvalidConfig(
                    "native-local checkpoint hook must be non-empty".to_string(),
                ));
            }
            let Some(source) = self.read_record_locked(&remote_id_owned)? else {
                return Err(ExecutorError::Internal(format!(
                    "local execution {remote_id_owned:?} is absent"
                )));
            };
            validate_record_fence(&remote_id_owned, &source, &context, "local execution")?;
            let mut spec = Map::new();
            spec.insert("entrypoint".to_string(), Value::String(hook_owned));
            spec.insert(
                "submission_id".to_string(),
                Value::String(context.idempotency_key.clone()),
            );
            spec.insert(
                "environment".to_string(),
                json!({
                    "EYVAN_SOURCE_JOB_ID": remote_id_owned,
                    "EYVAN_CHECKPOINT_URI": output_uri_owned.unwrap_or_default(),
                }),
            );
            spec.insert(
                "gang".to_string(),
                json!({"replicas": 1, "per_replica": {"cpu": 1}}),
            );
            spec.insert(
                "metadata".to_string(),
                json!({"eyvan_operation": "checkpoint", "eyvan_source_job_id": remote_id_owned}),
            );
            self.submit_inner(spec, context).await
        })
    }

    fn notify_reclaim(
        &self,
        remote_id: &str,
        notice: Map<String, Value>,
        grace_s: u32,
        context: MutationModel,
    ) -> Result<(), ExecutorError> {
        let Some(record) = self.read_record_locked(remote_id)? else {
            return Ok(());
        };
        validate_record_fence(remote_id, &record, &context, "local execution")?;
        if parse_persisted_status(&record)?.is_terminal() {
            return Ok(());
        }
        let (default_notice_path, _) = self.notice_paths(remote_id);
        let notice_path = record
            .get("notice_path")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or(default_notice_path);
        atomic_write_json(&notice_path, &notice, 0o600)?;

        let effective_grace = grace_s.max(1);
        self.mutate_record_locked(remote_id, |rec| {
            rec.insert(
                "stop_grace_s".to_string(),
                serde_json::Number::from_f64(f64::from(effective_grace))
                    .map(Value::Number)
                    .unwrap_or(Value::Null),
            );
            rec.insert("reclaim_notified".to_string(), Value::Bool(true));
            rec.insert("stop_requested".to_string(), Value::Bool(true));
            rec.insert(
                "message".to_string(),
                Value::String("native-local graceful reclaim notice delivered".to_string()),
            );
        })?;
        let tx = self
            .live
            .lock()
            .unwrap()
            .get(remote_id)
            .map(|h| h.stop_tx.clone());
        if let Some(tx) = tx {
            let _ = tx.send(StopSignal::Reclaim {
                grace_s: effective_grace,
            });
        }
        Ok(())
    }

    fn read_checkpoint_uri(&self, remote_id: &str) -> Option<String> {
        let (_, default_receipt_path) = self.notice_paths(remote_id);
        let receipt_path = if let Ok(Some(record)) = self.read_record_locked(remote_id) {
            if let Some(stored) = record.get("checkpoint_uri").and_then(Value::as_str) {
                let trimmed = stored.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
            record
                .get("receipt_path")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
                .unwrap_or(default_receipt_path)
        } else {
            default_receipt_path
        };
        read_checkpoint_receipt_uri(&receipt_path)
    }

    fn logs(&self, remote_id: &str) -> Result<String, ExecutorError> {
        let log_path = self.log_path(remote_id);
        match fs::read(&log_path) {
            Ok(bytes) => Ok(String::from_utf8_lossy(&bytes).into_owned()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
            Err(err) => Err(ExecutorError::LogsUnavailable(format!(
                "could not read local workload log: {err}"
            ))),
        }
    }

    fn log_page(
        &self,
        remote_id: &str,
        after: &str,
        limit: usize,
    ) -> Result<LogPage, ExecutorError> {
        let Some(record) = self.read_record_locked(remote_id)? else {
            return Ok(LogPage::unavailable("no durable execution record"));
        };
        let mut offset = match parse_local_log_cursor(after) {
            Ok(off) => off,
            Err(detail) => return Ok(LogPage::unavailable(detail)),
        };
        let pid = record
            .get("command_pid")
            .and_then(Value::as_i64)
            .filter(|&p| p > 0);
        let is_terminal = parse_persisted_status(&record)?.is_terminal();
        let max_lines = limit.max(1);
        let log_path = self.log_path(remote_id);

        let mut file = match File::open(&log_path) {
            Ok(f) => f,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                if offset > 0 {
                    return Ok(LogPage::unavailable("local workload log file is missing"));
                }
                return Ok(LogPage::empty(after));
            }
            Err(err) => {
                return Ok(LogPage::unavailable(format!(
                    "could not read local workload log: {err}"
                )));
            }
        };
        let size = match file.metadata() {
            Ok(m) => m.len(),
            Err(err) => {
                return Ok(LogPage::unavailable(format!(
                    "could not stat local workload log: {err}"
                )));
            }
        };
        if offset > size {
            return Ok(LogPage::unavailable(format!(
                "local log cursor {after:?} exceeds log size ({size} bytes)"
            )));
        }
        if offset == size {
            return Ok(LogPage::empty(after));
        }
        if let Err(err) = file.seek(SeekFrom::Start(offset)) {
            return Ok(LogPage::unavailable(format!(
                "could not seek local workload log: {err}"
            )));
        }

        // Read at most LOCAL_LOG_PAGE_MAX_BYTES + 2 bytes (2-byte lookahead for boundary newline).
        let read_cap = ((size - offset) as usize).min(LOCAL_LOG_PAGE_MAX_BYTES + 2);
        let mut buf = vec![0u8; read_cap];
        let mut total_read = 0usize;
        while total_read < read_cap {
            match file.read(&mut buf[total_read..]) {
                Ok(0) => break,
                Ok(n) => total_read += n,
                Err(err) => {
                    return Ok(LogPage::unavailable(format!(
                        "could not read local workload log: {err}"
                    )));
                }
            }
        }
        buf.truncate(total_read);

        let mut records = Vec::new();
        let mut pos = 0usize;
        let mut bytes_used = 0usize;

        while records.len() < max_lines && bytes_used < LOCAL_LOG_PAGE_MAX_BYTES && pos < buf.len()
        {
            let remaining_budget = LOCAL_LOG_PAGE_MAX_BYTES - bytes_used;
            let slice_end = (pos + remaining_budget).min(buf.len());
            let window = &buf[pos..slice_end];
            if window.is_empty() {
                break;
            }
            let mut raw_len = match window.iter().position(|&b| b == b'\n') {
                Some(nl) => nl + 1,
                None => window.len(),
            };
            let mut force_split = false;
            if window[raw_len - 1] != b'\n' {
                let at_eof = offset + raw_len as u64 >= size;
                if at_eof {
                    if !is_terminal {
                        break;
                    }
                } else if !records.is_empty() {
                    break;
                } else {
                    let peek_start = pos + raw_len;
                    let peek = &buf[peek_start..buf.len().min(peek_start + 2)];
                    if window[raw_len - 1] == b'\r' && peek.starts_with(b"\n") {
                        raw_len += 1;
                    } else if peek.starts_with(b"\r\n") {
                        raw_len += 2;
                    } else if peek.starts_with(b"\n") {
                        raw_len += 1;
                    } else {
                        let trimmed = trim_incomplete_utf8_tail(&buf[pos..pos + raw_len]);
                        raw_len = trimmed.len();
                        if raw_len > 1 && buf[pos + raw_len - 1] == b'\r' {
                            raw_len -= 1;
                        }
                        force_split = true;
                    }
                }
            }
            let raw_line = &buf[pos..pos + raw_len];
            offset += raw_len as u64;
            pos += raw_len;
            bytes_used += raw_len;
            let payload = strip_line_ending(raw_line, force_split);
            records.push(LogRecord {
                message: String::from_utf8_lossy(payload).into_owned(),
                stream: LogStream::Unknown,
                timestamp: None,
                cursor: format!("b{offset}"),
                rank: 0,
                pid,
                host: None,
            });
            if force_split {
                break;
            }
        }

        let next_cursor = records
            .last()
            .map(|r| r.cursor.clone())
            .unwrap_or_else(|| after.to_string());
        Ok(LogPage {
            records,
            next_cursor,
            unavailable: false,
            detail: String::new(),
            truncated_ranks: Vec::new(),
        })
    }

    fn process_status(&self, remote_id: &str) -> Result<Value, ExecutorError> {
        let Some(record) = self.read_record_locked(remote_id)? else {
            return Ok(json!({
                "remote_id": remote_id,
                "observed": false,
                "detail": "no durable execution record",
            }));
        };
        let status = parse_persisted_status(&record)?;
        let main_pid = record
            .get("command_pid")
            .and_then(Value::as_u64)
            .and_then(|p| u32::try_from(p).ok())
            .filter(|&p| p > 0);
        let pids: Option<Vec<u32>> = match main_pid {
            Some(pgid) if !status.is_terminal() => process_group_live_pids(pgid),
            Some(_) => Some(Vec::new()),
            None => None,
        };
        let process_count = pids.as_ref().map(Vec::len);
        Ok(json!({
            "remote_id": remote_id,
            "observed": true,
            "status": status.as_str(),
            "main_pid": main_pid,
            "process_group": main_pid,
            "pids": pids,
            "process_count": process_count,
            "detail": "",
        }))
    }

    fn exec_in_workload<'a>(
        &'a self,
        remote_id: &'a str,
        command: Vec<String>,
        timeout_s: f64,
    ) -> BoxFuture<'a, Result<Value, ExecutorError>> {
        let remote_id_owned = remote_id.to_string();
        Box::pin(async move {
            if command.is_empty() {
                return Err(ExecutorError::InvalidConfig(
                    "exec requires a command".to_string(),
                ));
            }
            let Some(source) = self.read_record_locked(&remote_id_owned)? else {
                return Err(ExecutorError::Internal(format!(
                    "local execution {remote_id_owned:?} is absent"
                )));
            };
            let source_env: BTreeMap<String, String> = source
                .get("environment")
                .and_then(Value::as_object)
                .map(|m| {
                    m.iter()
                        .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                        .collect()
                })
                .unwrap_or_default();
            let mut exec_env = without_distributed_topology_overrides(&source_env);
            for (k, v) in &source_env {
                if k == "EYVAN_HOST_REGION" || k.starts_with("EYVAN_CROSS_REGION_") {
                    exec_env.insert(k.clone(), v.clone());
                }
            }
            exec_env.insert("EYVAN_SOURCE_JOB_ID".to_string(), remote_id_owned.clone());

            let mut full_env = scrubbed_inherited_env();
            for (k, v) in exec_env {
                full_env.insert(k, v);
            }

            let mut cmd = Command::new(&command[0]);
            cmd.args(&command[1..])
                .env_clear()
                .envs(&full_env)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            unsafe {
                cmd.pre_exec(|| {
                    if libc::setsid() == -1 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }

            let mut child = cmd.spawn().map_err(|e| {
                ExecutorError::Internal(format!("could not spawn exec command: {e}"))
            })?;
            let child_pid = child.id().unwrap_or(0);
            let stdout_pipe = child.stdout.take();
            let stderr_pipe = child.stderr.take();

            let stdout_task =
                tokio::spawn(
                    async move { read_bounded_pipe(stdout_pipe, MAX_EXEC_OUTPUT_BYTES).await },
                );
            let stderr_task =
                tokio::spawn(
                    async move { read_bounded_pipe(stderr_pipe, MAX_EXEC_OUTPUT_BYTES).await },
                );

            let budget = Duration::from_secs_f64(timeout_s.clamp(0.1, 600.0));
            let timed_out;
            let exit_code: i32;
            match tokio::time::timeout(budget, child.wait()).await {
                Ok(Ok(status)) => {
                    timed_out = false;
                    exit_code = status
                        .code()
                        .or_else(|| status.signal().map(|s| 128 + s))
                        .unwrap_or(1);
                }
                Ok(Err(err)) => {
                    if child_pid > 0 {
                        let _ = tokio::task::spawn_blocking(move || {
                            quiesce_process_group(child_pid, Duration::from_millis(50))
                        })
                        .await;
                    }
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    stdout_task.abort();
                    stderr_task.abort();
                    let _ = stdout_task.await;
                    let _ = stderr_task.await;
                    return Err(ExecutorError::Internal(format!("exec wait failed: {err}")));
                }
                Err(_) => {
                    timed_out = true;
                    if child_pid > 0 {
                        let _ = tokio::task::spawn_blocking(move || {
                            quiesce_process_group(child_pid, Duration::from_millis(100))
                        })
                        .await;
                    }
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    exit_code = 124;
                }
            }
            // Quiesce any lingering background children spawned by the diagnostic command.
            if child_pid > 0 {
                let _ = tokio::task::spawn_blocking(move || {
                    quiesce_process_group(child_pid, Duration::from_millis(50))
                })
                .await;
            }
            let out_bytes = match tokio::time::timeout(Duration::from_secs(1), stdout_task).await {
                Ok(Ok(b)) => b,
                _ => Vec::new(),
            };
            let err_bytes = match tokio::time::timeout(Duration::from_secs(1), stderr_task).await {
                Ok(Ok(b)) => b,
                _ => Vec::new(),
            };
            let stdout = redact_secret_material(&String::from_utf8_lossy(&out_bytes));
            let mut stderr = redact_secret_material(&String::from_utf8_lossy(&err_bytes));
            if timed_out && stderr.is_empty() {
                stderr = format!("exec command timed out after {timeout_s}s");
            }
            Ok(json!({
                "remote_id": remote_id_owned,
                "unit_name": Value::Null,
                "command": command,
                "exit_code": exit_code,
                "stdout": stdout,
                "stderr": stderr,
            }))
        })
    }

    fn shutdown<'a>(&'a self) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            let handles: Vec<(u32, mpsc::UnboundedSender<StopSignal>, Arc<Notify>)> = {
                let guard = self.live.lock().unwrap();
                guard
                    .values()
                    .map(|h| (h.pid, h.stop_tx.clone(), Arc::clone(&h.done)))
                    .collect()
            };
            for (_, tx, _) in &handles {
                let _ = tx.send(StopSignal::ForceKill);
            }
            for (pid, _, done) in handles {
                let _ = tokio::time::timeout(Duration::from_secs(3), done.notified()).await;
                let _ = tokio::task::spawn_blocking(move || {
                    quiesce_process_group(pid, Duration::from_millis(100))
                })
                .await;
            }
        })
    }
}

impl Drop for LocalProcessExecutor {
    fn drop(&mut self) {
        if let Ok(guard) = self.live.lock() {
            for handle in guard.values() {
                let _ = killpg_safe(handle.pid, libc::SIGKILL);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_dir(label: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("eyvan-local-proc-{label}-{}", random_token_hex(6)));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn base_spec(entrypoint: &str, id: &str) -> Map<String, Value> {
        let v = json!({
            "entrypoint": entrypoint,
            "submission_id": id,
            "environment": {},
            "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
            "metadata": {"eyvan_workload_id": id},
        });
        v.as_object().unwrap().clone()
    }

    fn ctx(key: &str, gen: u64, tok: &str) -> MutationModel {
        MutationModel {
            idempotency_key: key.to_string(),
            generation: gen,
            fencing_token: tok.to_string(),
            correlation_id: None,
        }
    }

    #[tokio::test]
    async fn local_process_runs_logs_pages_introspects_execs_and_leaves_zero_orphans() {
        let tmp = unique_dir("lifecycle");
        let exec = LocalProcessExecutor::new(tmp.clone(), None, None).unwrap();

        // 1. Short job completes + log_page resumes incrementally
        let id = exec
            .submit(
                base_spec("printf 'line1\\nline2\\nline3\\n'", "job-1"),
                ctx("k1", 1, "t1"),
            )
            .await
            .unwrap();
        assert_eq!(id, "job-1");
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if exec.status("job-1").unwrap().status == ExecutionWorkloadStatus::Succeeded {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(
            exec.status("job-1").unwrap().status,
            ExecutionWorkloadStatus::Succeeded
        );
        assert_eq!(exec.logs("job-1").unwrap(), "line1\nline2\nline3\n");

        let p1 = exec.log_page("job-1", "", 2).unwrap();
        assert!(!p1.unavailable);
        assert_eq!(p1.records.len(), 2);
        assert_eq!(p1.records[0].message, "line1");
        assert_eq!(p1.records[1].message, "line2");
        let p2 = exec.log_page("job-1", &p1.next_cursor, 10).unwrap();
        assert_eq!(p2.records.len(), 1);
        assert_eq!(p2.records[0].message, "line3");

        // 2. Background descendant job gets completely reaped on stop/retire (zero orphans!)
        let pid_file = tmp.join("bg.pid");
        let cmd = format!("sleep 60 & echo $! > {}; sleep 60", pid_file.display());
        let bg_id = exec
            .submit(base_spec(&cmd, "job-bg"), ctx("k2", 1, "t2"))
            .await
            .unwrap();
        let wait_pid = Instant::now() + Duration::from_secs(5);
        while Instant::now() < wait_pid && !pid_file.exists() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let child_pid: u32 = fs::read_to_string(&pid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert!(child_pid > 0);

        // process_status observes live PIDs
        let ps = exec.process_status(&bg_id).unwrap();
        assert_eq!(ps["observed"], Value::Bool(true));
        assert!(ps["process_count"].as_u64().unwrap() >= 1);

        // exec runs diagnostic command beside workload
        let ex = exec
            .exec_in_workload(
                &bg_id,
                vec![
                    "/bin/sh".into(),
                    "-c".into(),
                    "echo $EYVAN_SOURCE_JOB_ID".into(),
                ],
                5.0,
            )
            .await
            .unwrap();
        assert_eq!(ex["exit_code"], json!(0));
        assert_eq!(ex["stdout"].as_str().unwrap().trim(), "job-bg");

        // retire kills entire process group including background `sleep 60`
        exec.retire(&bg_id, ctx("k2-retire", 1, "t2"))
            .await
            .unwrap();
        assert_eq!(
            exec.status(&bg_id).unwrap().status,
            ExecutionWorkloadStatus::Stopped
        );
        assert_eq!(exec.live_count(), 0);
        // Verify grandchild PID is truly dead (kill(pid, 0) fails with ESRCH)
        let alive = unsafe { libc::kill(child_pid as libc::pid_t, 0) == 0 };
        assert!(
            !alive,
            "grandchild process {child_pid} leaked after retire!"
        );

        exec.shutdown().await;
        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn read_log_tail_and_exec_pipe_are_strictly_bounded() {
        let tmp = std::env::temp_dir().join(format!("eyvan-local-bound-{}", random_token_hex(6)));
        fs::create_dir_all(&tmp).unwrap();

        let log_file = tmp.join("growing.log");
        fs::write(&log_file, "abcdefghij0123456789").unwrap();
        let tail = read_log_tail(&log_file, 10).unwrap();
        assert_eq!(tail, "0123456789");
        assert!(tail.len() <= 10);

        // Verify read_bounded_pipe caps memory strictly at max_bytes while draining excess
        let data = vec![b'A'; 4096];
        let captured = read_bounded_pipe(Some(std::io::Cursor::new(data)), 128).await;
        assert_eq!(captured.len(), 128);

        let _ = fs::remove_dir_all(&tmp);
    }
}
