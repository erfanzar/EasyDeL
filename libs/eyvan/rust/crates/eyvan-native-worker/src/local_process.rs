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
    atomic_write_json, bad_cfg, build_checkpoint_spec, build_diagnostic_env, checkpoint_rank,
    format_cross_region_ban_message, init_private_dirs, internal, json_object, load_json_object,
    parse_submission_spec, random_token_hex, rank_uri, read_checkpoint_receipt_uri, record_bool,
    record_env_map, record_hash_name, record_nonempty_str, record_status, resolve_checkpoint_uri,
    rewrite_workload_entrypoint, scrubbed_inherited_env, setsid_pre_exec, supersede_timing,
    validate_record_fence, wrap_reclaim_safe_shell_entrypoint, BoxFuture, DurableStateStore,
    ExecutionBackend, ExecutorError, FenceInspection, FileLock, CHECKPOINT_RECEIPT_PATH_ENV,
    CROSS_REGION_TRANSFER_BANNED_EXIT_CODE, CROSS_REGION_TRANSFER_BANNED_REASON,
    RECLAIM_NOTICE_PATH_ENV,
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
const MAX_EXEC_OUTPUT_BYTES: u64 = 8 * 1024 * 1024;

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
    store: DurableStateStore,
    logs_dir: PathBuf,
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
        init_private_dirs(
            &[
                state_dir.as_path(),
                jobs_dir.as_path(),
                logs_dir.as_path(),
                workloads_dir.as_path(),
                notices_dir.as_path(),
            ],
            "state dir",
        )?;
        Ok(Self {
            state_dir,
            store: DurableStateStore::new(jobs_dir, workloads_dir),
            logs_dir,
            notices_dir,
            callable_shim,
            python_bin,
            live: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    fn log_path(&self, remote_id: &str) -> PathBuf {
        self.logs_dir
            .join(format!("{}.log", record_hash_name(remote_id)))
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

    fn live_signal_tx(&self, remote_id: &str) -> Option<mpsc::UnboundedSender<StopSignal>> {
        self.live
            .lock()
            .unwrap()
            .get(remote_id)
            .map(|h| h.stop_tx.clone())
    }

    async fn claim_logical_workload(
        &self,
        workload_id: &str,
        remote_id: &str,
        context: &MutationModel,
    ) -> Result<(), ExecutorError> {
        let FenceInspection::Claim { predecessor } =
            self.store
                .inspect_workload_fence(workload_id, remote_id, context)?
        else {
            return Ok(());
        };
        if let Some(ref pred) = predecessor {
            self.retire_inner(
                &pred.remote_id,
                pred.supersede_context(workload_id, context.generation),
            )
            .await?;
        }
        self.store
            .write_workload_fence(workload_id, remote_id, context, predecessor)
    }

    async fn submit_inner(
        &self,
        spec: Map<String, Value>,
        context: MutationModel,
    ) -> Result<String, ExecutorError> {
        let mut parsed = parse_submission_spec(&spec, &context, "native-local", false)?;
        for (env_key, subdir) in [
            ("EYVAN_RUNTIME_ENV_DIR", "runtime-envs"),
            ("EYVAN_WORKSPACE_DIR", "workspaces"),
        ] {
            let default_dir = std::env::var(env_key)
                .ok()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| self.state_dir.join(subdir).to_string_lossy().into_owned());
            parsed
                .environment
                .entry(env_key.to_string())
                .or_insert(default_dir);
        }

        let remote_id = parsed.remote_id;
        if let Some(existing) = self.store.read_record_locked(&remote_id)? {
            validate_record_fence(&remote_id, &existing, &context, "local execution")?;
        }
        let _workload_lock = if let Some(ref wid) = parsed.workload_id {
            let lock = FileLock::acquire_exclusive(&self.store.workload_fence_lock_path(wid))?;
            self.claim_logical_workload(wid, &remote_id, &context)
                .await?;
            Some(lock)
        } else {
            None
        };

        let record_path = self.store.record_path(&remote_id);
        let log_path = self.log_path(&remote_id);
        let (notice_path, receipt_path) = self.notice_paths(&remote_id);
        parsed
            .environment
            .entry(RECLAIM_NOTICE_PATH_ENV.into())
            .or_insert_with(|| notice_path.to_string_lossy().into_owned());
        parsed
            .environment
            .entry(CHECKPOINT_RECEIPT_PATH_ENV.into())
            .or_insert_with(|| receipt_path.to_string_lossy().into_owned());

        let _rec_lock = FileLock::acquire_exclusive(&self.store.record_lock_path(&remote_id))?;
        if let Some(existing) = load_json_object(&record_path)? {
            validate_record_fence(&remote_id, &existing, &context, "local execution")?;
            return Ok(remote_id);
        }

        let now = utcnow_iso();
        let mut record = json_object(json!({
            "remote_id": remote_id,
            "status": ExecutionWorkloadStatus::Pending.as_str(),
            "message": "waiting for native-local worker",
            "generation": context.generation,
            "fencing_token": context.fencing_token,
            "idempotency_key": context.idempotency_key,
            "entrypoint": parsed.entrypoint,
            "environment": parsed.environment,
            "metadata": parsed.metadata,
            "worker_token": random_token_hex(18),
            "stop_requested": false,
            "reclaim_notified": false,
            "exit_code": Value::Null,
            "created_at": now,
            "updated_at": now,
            "started_at": Value::Null,
            "finished_at": Value::Null,
            "log_path": log_path.to_string_lossy(),
            "notice_path": notice_path.to_string_lossy(),
            "receipt_path": receipt_path.to_string_lossy(),
            "command_pid": Value::Null,
            "group_quiescent": false,
            "stop_grace_s": parsed.stop_grace_s,
            "checkpoint_uri": Value::Null,
        }));
        atomic_write_json(&record_path, &record, 0o600)?;

        let log_file = {
            if let Some(parent) = log_path.parent() {
                create_private_dir_all(parent)
                    .map_err(|e| internal(format!("could not create log dir: {e}")))?;
            }
            let f = OpenOptions::new()
                .create(true)
                .append(true)
                .mode(0o600)
                .open(&log_path)
                .map_err(|e| internal(format!("could not open log file: {e}")))?;
            let _ = f.set_permissions(fs::Permissions::from_mode(0o600));
            f
        };
        let log_stderr = log_file
            .try_clone()
            .map_err(|e| internal(format!("could not clone log fd: {e}")))?;

        let effective = rewrite_workload_entrypoint(
            &parsed.entrypoint,
            self.callable_shim.as_deref(),
            self.python_bin.as_deref(),
        );
        let mut child_env = scrubbed_inherited_env();
        child_env.insert("PYTHONUNBUFFERED".into(), "1".into());
        child_env.extend(parsed.environment);

        let wrapped = wrap_reclaim_safe_shell_entrypoint(&effective);
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", &wrapped])
            .env_clear()
            .envs(&child_env)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_stderr));
        // Create a fresh session & process group (`pgid == sid == child.pid`).
        unsafe {
            cmd.pre_exec(setsid_pre_exec);
        }

        let child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                let ts = utcnow_iso();
                let msg = format!("failed to launch native-local worker: {err}");
                record.extend([
                    (
                        "status".into(),
                        Value::String(ExecutionWorkloadStatus::Failed.as_str().into()),
                    ),
                    ("message".into(), Value::String(msg.clone())),
                    ("finished_at".into(), Value::String(ts.clone())),
                    ("updated_at".into(), Value::String(ts)),
                    ("group_quiescent".into(), Value::Bool(true)),
                ]);
                let _ = atomic_write_json(&record_path, &record, 0o600);
                return Err(internal(msg));
            }
        };

        let pid = child
            .id()
            .ok_or_else(|| internal("spawned child exited before PID observation"))?;
        let ts = utcnow_iso();
        record.extend([
            (
                "status".into(),
                Value::String(ExecutionWorkloadStatus::Running.as_str().into()),
            ),
            (
                "message".into(),
                Value::String("native-local command is running".into()),
            ),
            ("command_pid".into(), Value::Number(pid.into())),
            ("started_at".into(), Value::String(ts.clone())),
            ("updated_at".into(), Value::String(ts)),
        ]);
        atomic_write_json(&record_path, &record, 0o600)?;

        let (stop_tx, stop_rx) = mpsc::unbounded_channel();
        let done = Arc::new(Notify::new());
        self.live.lock().unwrap().insert(
            remote_id.clone(),
            LiveProcessHandle {
                pid,
                stop_tx,
                done: Arc::clone(&done),
            },
        );

        let sup = SuperviseContext {
            remote_id: remote_id.clone(),
            pid,
            record_path,
            lock_path: self.store.record_lock_path(&remote_id),
            log_path,
            receipt_path,
            default_grace_s: parsed.stop_grace_s.unwrap_or(DEFAULT_STOP_GRACE_S),
            live: Arc::clone(&self.live),
            done,
        };
        tokio::spawn(supervise_local_child(sup, child, stop_rx));
        Ok(remote_id)
    }

    async fn stop_inner(
        &self,
        remote_id: &str,
        context: MutationModel,
    ) -> Result<(), ExecutorError> {
        let Some(record) = self.store.read_record_locked(remote_id)? else {
            return Ok(());
        };
        validate_record_fence(remote_id, &record, &context, "local execution")?;
        if parse_persisted_status(&record)?.is_terminal() {
            return Ok(());
        }
        self.store.mutate_record_locked(remote_id, |rec| {
            rec.insert("stop_requested".into(), Value::Bool(true));
            rec.insert(
                "message".into(),
                Value::String("native-local stop requested".into()),
            );
        })?;
        if let Some(tx) = self.live_signal_tx(remote_id) {
            let _ = tx.send(StopSignal::Stop);
        }
        Ok(())
    }

    async fn retire_inner(
        &self,
        remote_id: &str,
        context: MutationModel,
    ) -> Result<(), ExecutorError> {
        let Some(record) = self.store.read_record_locked(remote_id)? else {
            return Ok(());
        };
        validate_record_fence(remote_id, &record, &context, "local execution")?;
        self.stop_inner(remote_id, context).await?;

        let (timeout_s, poll_s) = supersede_timing();
        let deadline = Instant::now() + Duration::from_secs_f64(timeout_s);
        let done_notify = self
            .live
            .lock()
            .unwrap()
            .get(remote_id)
            .map(|h| Arc::clone(&h.done));

        while Instant::now() < deadline {
            let st = self.status(remote_id)?.status;
            if st.is_terminal() {
                return Ok(());
            }
            if st == ExecutionWorkloadStatus::Indeterminate {
                break;
            }
            let wait = Duration::from_secs_f64(poll_s.min(0.05));
            match done_notify {
                Some(ref n) => {
                    let _ = tokio::time::timeout(wait, n.notified()).await;
                }
                None => tokio::time::sleep(wait).await,
            }
        }
        if let Some(tx) = self.live_signal_tx(remote_id) {
            let _ = tx.send(StopSignal::ForceKill);
            if let Some(ref n) = done_notify {
                let _ = tokio::time::timeout(Duration::from_secs(3), n.notified()).await;
            }
        }
        if self.status(remote_id)?.status.is_terminal() {
            return Ok(());
        }
        let _ = self.store.mutate_record_locked(remote_id, |rec| {
            rec.extend([
                ("stop_requested".into(), Value::Bool(true)),
                (
                    "status".into(),
                    Value::String(ExecutionWorkloadStatus::Indeterminate.as_str().into()),
                ),
                (
                    "message".into(),
                    Value::String(
                        "native-local retirement timed out; workload ownership is ambiguous".into(),
                    ),
                ),
                ("finished_at".into(), Value::String(utcnow_iso())),
            ]);
        });
        Err(internal(format!(
            "cannot safely retire native-local execution {remote_id:?} before its timeout"
        )))
    }
}

struct SuperviseContext {
    remote_id: String,
    pid: u32,
    record_path: PathBuf,
    lock_path: PathBuf,
    log_path: PathBuf,
    receipt_path: PathBuf,
    default_grace_s: f64,
    live: Arc<Mutex<HashMap<String, LiveProcessHandle>>>,
    done: Arc<Notify>,
}

#[derive(Default)]
struct StopState {
    stop_requested: bool,
    reclaim_signaled: bool,
    escalated: bool,
    grace_deadline: Option<tokio::time::Instant>,
}

impl StopState {
    fn apply(&mut self, pid: u32, sig: StopSignal, default_grace_s: f64) {
        self.stop_requested = true;
        match sig {
            StopSignal::ForceKill => {
                let _ = killpg_safe(pid, libc::SIGKILL);
                self.grace_deadline = Some(tokio::time::Instant::now());
            }
            StopSignal::Reclaim { grace_s } => {
                self.reclaim_signaled = true;
                let _ = killpg_safe(pid, libc::SIGUSR1);
                self.grace_deadline = Some(
                    tokio::time::Instant::now() + Duration::from_secs(u64::from(grace_s.max(1))),
                );
            }
            StopSignal::Stop => {
                let _ = killpg_safe(pid, libc::SIGTERM);
                if self.reclaim_signaled && !self.escalated {
                    self.escalated = true;
                    let bounded = tokio::time::Instant::now() + Duration::from_secs(2);
                    self.grace_deadline =
                        Some(self.grace_deadline.map_or(bounded, |d| d.min(bounded)));
                } else if self.grace_deadline.is_none() {
                    let grace = default_grace_s.clamp(0.25, 30.0);
                    self.grace_deadline =
                        Some(tokio::time::Instant::now() + Duration::from_secs_f64(grace));
                }
            }
        }
    }
}

async fn quiesce_bg(pid: u32, grace_ms: u64) -> bool {
    if pid == 0 {
        return true;
    }
    tokio::task::spawn_blocking(move || quiesce_process_group(pid, Duration::from_millis(grace_ms)))
        .await
        .unwrap_or(false)
}

async fn supervise_local_child(
    ctx: SuperviseContext,
    mut child: tokio::process::Child,
    mut stop_rx: mpsc::UnboundedReceiver<StopSignal>,
) {
    let mut state = StopState::default();
    let exit_status = loop {
        if let Some(deadline) = state.grace_deadline {
            tokio::select! {
                res = child.wait() => break res,
                Some(sig) = stop_rx.recv() => state.apply(ctx.pid, sig, ctx.default_grace_s),
                () = tokio::time::sleep_until(deadline) => {
                    let _ = killpg_safe(ctx.pid, libc::SIGKILL);
                    break child.wait().await;
                }
            }
        } else {
            tokio::select! {
                res = child.wait() => break res,
                Some(sig) = stop_rx.recv() => state.apply(ctx.pid, sig, ctx.default_grace_s),
            }
        }
    };

    let quiescent = quiesce_bg(ctx.pid, 250).await;
    let exit_code = exit_status
        .ok()
        .and_then(|s| s.code().or_else(|| s.signal().map(|sig| -sig)));
    let acknowledged_uri = read_checkpoint_receipt_uri(&ctx.receipt_path);

    if let Ok(_lock) = FileLock::acquire_exclusive(&ctx.lock_path) {
        if let Ok(Some(mut record)) = load_json_object(&ctx.record_path) {
            let stopped = state.stop_requested
                || state.reclaim_signaled
                || record_bool(&record, "stop_requested");
            let (final_status, message) = if !quiescent {
                (
                    ExecutionWorkloadStatus::Indeterminate,
                    "native-local command group did not quiesce".into(),
                )
            } else if stopped {
                (
                    ExecutionWorkloadStatus::Stopped,
                    "native-local command was stopped".into(),
                )
            } else if exit_code == Some(0) {
                (
                    ExecutionWorkloadStatus::Succeeded,
                    "native-local command completed".into(),
                )
            } else if exit_code == Some(CROSS_REGION_TRANSFER_BANNED_EXIT_CODE) {
                let tail = read_log_tail(&ctx.log_path, CROSS_REGION_BAN_LOG_TAIL_BYTES);
                (
                    ExecutionWorkloadStatus::Failed,
                    format_cross_region_ban_message(tail.as_deref()),
                )
            } else {
                (
                    ExecutionWorkloadStatus::Failed,
                    format!(
                        "native-local command exited with code {}",
                        exit_code.map_or_else(|| "unknown".into(), |c| c.to_string())
                    ),
                )
            };
            let ts = utcnow_iso();
            record.extend([
                ("status".into(), Value::String(final_status.as_str().into())),
                ("message".into(), Value::String(message)),
                (
                    "exit_code".into(),
                    exit_code.map_or(Value::Null, |c| Value::Number(c.into())),
                ),
                ("finished_at".into(), Value::String(ts.clone())),
                ("updated_at".into(), Value::String(ts)),
                ("group_quiescent".into(), Value::Bool(quiescent)),
            ]);
            if let Some(uri) = acknowledged_uri {
                record.insert("checkpoint_uri".into(), Value::String(uri));
            }
            let _ = atomic_write_json(&ctx.record_path, &record, 0o600);
        }
    }

    if let Ok(mut guard) = ctx.live.lock() {
        guard.remove(&ctx.remote_id);
    }
    ctx.done.notify_waiters();
}

fn killpg_safe(pgid: u32, signal: libc::c_int) -> bool {
    pgid != 0
        && libc::pid_t::try_from(pgid)
            .ok()
            .is_some_and(|p| unsafe { libc::killpg(p, signal) == 0 })
}

fn process_group_exists_kernel(pgid: u32) -> bool {
    let Ok(pgid_i32) = libc::pid_t::try_from(pgid) else {
        return false;
    };
    if pgid_i32 == 0 {
        return false;
    }
    if unsafe { libc::killpg(pgid_i32, 0) == 0 } {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
}

/// Inspect live non-zombie PIDs belonging to `pgid`.
pub fn process_group_live_pids(pgid: u32) -> Option<Vec<u32>> {
    if pgid == 0 || !process_group_exists_kernel(pgid) {
        return Some(Vec::new());
    }
    #[cfg(target_os = "linux")]
    if let Some(pids) = linux_proc_group_live_pids(pgid) {
        return Some(pids);
    }
    match std::process::Command::new("ps")
        .args(["-axo", "pid=,pgid=,stat="])
        .output()
    {
        Ok(output) if output.status.success() => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let mut pids: Vec<u32> = stdout
                .lines()
                .filter_map(|line| {
                    let mut parts = line.split_whitespace();
                    let p = parts.next()?.parse::<u32>().ok()?;
                    let g = parts.next()?.parse::<u32>().ok()?;
                    let stat = parts.next()?;
                    (g == pgid && !stat.starts_with('Z')).then_some(p)
                })
                .collect();
            pids.sort_unstable();
            Some(pids)
        }
        _ => Some(if process_group_exists_kernel(pgid) {
            vec![pgid]
        } else {
            Vec::new()
        }),
    }
}

#[cfg(target_os = "linux")]
fn linux_proc_group_live_pids(target_pgid: u32) -> Option<Vec<u32>> {
    let mut pids: Vec<u32> = fs::read_dir("/proc")
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let pid = entry.file_name().to_str()?.parse::<u32>().ok()?;
            let stat = fs::read_to_string(entry.path().join("stat")).ok()?;
            let (_, suffix) = stat.rsplit_once(')')?;
            let mut fields = suffix.split_whitespace();
            let state = fields.next()?;
            let _ppid = fields.next()?;
            let pgrp = fields.next()?.parse::<u32>().ok()?;
            (pgrp == target_pgid && state != "Z").then_some(pid)
        })
        .collect();
    pids.sort_unstable();
    Some(pids)
}

fn group_has_live_members(pgid: u32) -> bool {
    process_group_live_pids(pgid).is_none_or(|pids| !pids.is_empty())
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
    if let Some(st) = record_status(record) {
        return Ok(st);
    }
    Err(internal(
        match record.get("status").and_then(Value::as_str) {
            None => "local execution has no persisted status".into(),
            Some(raw) => format!("local execution has unsupported persisted status {raw:?}"),
        },
    ))
}

fn read_log_tail(log_path: &Path, max_bytes: u64) -> Option<String> {
    let mut file = File::open(log_path).ok()?;
    let size = file.metadata().ok()?.len();
    file.seek(SeekFrom::Start(size.saturating_sub(max_bytes)))
        .ok()?;
    let mut buf = Vec::with_capacity(size.min(max_bytes) as usize);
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
    // Drain excess bytes so a verbose child never blocks on pipe backpressure.
    let mut discard = [0u8; 16 * 1024];
    while matches!(pipe.read(&mut discard).await, Ok(n) if n > 0) {}
    buf
}

fn parse_local_log_cursor(after: &str) -> Result<u64, String> {
    if after.is_empty() {
        return Ok(0);
    }
    let digits = after
        .strip_prefix('b')
        .ok_or_else(|| format!("invalid local log cursor {after:?}"))?;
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
    let expected = if lead < 0x80 {
        return data;
    } else if (lead & 0xE0) == 0xC0 {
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
    if let Some(stripped) = raw
        .strip_suffix(b"\r\n")
        .or_else(|| raw.strip_suffix(b"\n"))
    {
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

/// Read up to `max_additional` bytes from `file` into `buf`, returning `true` if EOF was reached.
fn read_chunk_into(
    file: &mut File,
    buf: &mut Vec<u8>,
    max_additional: usize,
) -> std::io::Result<bool> {
    if max_additional == 0 {
        return Ok(false);
    }
    let start = buf.len();
    buf.resize(start + max_additional, 0);
    let mut filled = 0usize;
    while filled < max_additional {
        match file.read(&mut buf[start + filled..start + max_additional]) {
            Ok(0) => {
                buf.truncate(start + filled);
                return Ok(true);
            }
            Ok(n) => filled += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => {
                buf.truncate(start + filled);
                return Err(err);
            }
        }
    }
    Ok(false)
}

async fn collect_pipe_task(task: tokio::task::JoinHandle<Vec<u8>>) -> Vec<u8> {
    tokio::time::timeout(Duration::from_secs(1), task)
        .await
        .ok()
        .and_then(Result::ok)
        .unwrap_or_default()
}

fn read_log_page_file(
    path: &Path,
    after: &str,
    mut offset: u64,
    pid: Option<i64>,
    is_terminal: bool,
    limit: usize,
) -> Result<LogPage, String> {
    let max_lines = limit.max(1);
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return if offset > 0 {
                Err("local workload log file is missing".into())
            } else {
                Ok(LogPage::empty(after))
            };
        }
        Err(e) => return Err(format!("could not read local workload log: {e}")),
    };
    let size = file
        .metadata()
        .map_err(|e| format!("could not stat local workload log: {e}"))?
        .len();
    if offset > size {
        return Err(format!(
            "local log cursor {after:?} exceeds log size ({size} bytes)"
        ));
    }
    if offset == size {
        return Ok(LogPage::empty(after));
    }
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("could not seek local workload log: {e}"))?;

    let read_cap = ((size - offset) as usize).min(LOCAL_LOG_PAGE_MAX_BYTES + 2);
    let mut chunk_size = max_lines
        .saturating_mul(256)
        .clamp(16 * 1024, 64 * 1024)
        .min(read_cap);
    let mut buf = Vec::with_capacity(chunk_size);
    let mut eof = false;
    let mut records = Vec::with_capacity(max_lines.min(256));
    let mut pos = 0usize;
    let mut used = 0usize;
    while records.len() < max_lines && used < LOCAL_LOG_PAGE_MAX_BYTES {
        let rem = LOCAL_LOG_PAGE_MAX_BYTES - used;
        let needed_end = (pos + rem + 2).min(read_cap);
        let slice_end = (pos + rem).min(buf.len());
        let nl = buf[pos..slice_end].iter().position(|&b| b == b'\n');
        if nl.is_none() && !eof && buf.len() < needed_end {
            let to_read = chunk_size.min(needed_end - buf.len());
            eof = read_chunk_into(&mut file, &mut buf, to_read)
                .map_err(|e| format!("could not read local workload log: {e}"))?;
            chunk_size = (chunk_size * 2).min(512 * 1024);
            continue;
        }
        let window = &buf[pos..slice_end];
        if window.is_empty() {
            break;
        }
        let mut raw_len = nl.map_or(window.len(), |i| i + 1);
        let mut force_split = false;
        if window[raw_len - 1] != b'\n' {
            if offset + raw_len as u64 >= size {
                if !is_terminal {
                    break;
                }
            } else if !records.is_empty() {
                break;
            } else {
                let peek = &buf[pos + raw_len..buf.len().min(pos + raw_len + 2)];
                if (window[raw_len - 1] == b'\r' && peek.starts_with(b"\n"))
                    || peek.starts_with(b"\n")
                {
                    raw_len += 1;
                } else if peek.starts_with(b"\r\n") {
                    raw_len += 2;
                } else {
                    raw_len = trim_incomplete_utf8_tail(&buf[pos..pos + raw_len]).len();
                    if raw_len > 1 && buf[pos + raw_len - 1] == b'\r' {
                        raw_len -= 1;
                    }
                    force_split = true;
                }
            }
        }
        let payload = strip_line_ending(&buf[pos..pos + raw_len], force_split);
        offset += raw_len as u64;
        pos += raw_len;
        used += raw_len;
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
        .map_or_else(|| after.to_string(), |r| r.cursor.clone());
    Ok(LogPage {
        records,
        next_cursor,
        unavailable: false,
        detail: String::new(),
        truncated_ranks: Vec::new(),
    })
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
        let Some(record) = self.store.read_record_locked(remote_id)? else {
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
            let log_path = record_nonempty_str(&record, "log_path")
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
        Box::pin(async move {
            if hook_owned.trim().is_empty() {
                return Err(bad_cfg("native-local checkpoint hook must be non-empty"));
            }
            let Some(source) = self.store.read_record_locked(&remote_id_owned)? else {
                return Err(internal(format!(
                    "local execution {remote_id_owned:?} is absent"
                )));
            };
            validate_record_fence(&remote_id_owned, &source, &context, "local execution")?;
            let rank = checkpoint_rank(&record_env_map(&source));
            let env = BTreeMap::from([
                ("EYVAN_SOURCE_JOB_ID".into(), remote_id_owned.clone()),
                (
                    "EYVAN_CHECKPOINT_URI".into(),
                    rank_uri(output_uri, None, rank),
                ),
            ]);
            let spec =
                build_checkpoint_spec(&hook_owned, &context.idempotency_key, &remote_id_owned, env);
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
        let Some(record) = self.store.read_record_locked(remote_id)? else {
            return Ok(());
        };
        validate_record_fence(remote_id, &record, &context, "local execution")?;
        if parse_persisted_status(&record)?.is_terminal() {
            return Ok(());
        }
        let notice_path = record_nonempty_str(&record, "notice_path")
            .map(PathBuf::from)
            .unwrap_or_else(|| self.notice_paths(remote_id).0);
        atomic_write_json(&notice_path, &notice, 0o600)?;

        let effective_grace = grace_s.max(1);
        self.store.mutate_record_locked(remote_id, |rec| {
            rec.extend([
                (
                    "stop_grace_s".into(),
                    serde_json::Number::from_f64(f64::from(effective_grace))
                        .map_or(Value::Null, Value::Number),
                ),
                ("reclaim_notified".into(), Value::Bool(true)),
                ("stop_requested".into(), Value::Bool(true)),
                (
                    "message".into(),
                    Value::String("native-local graceful reclaim notice delivered".into()),
                ),
            ]);
        })?;
        if let Some(tx) = self.live_signal_tx(remote_id) {
            let _ = tx.send(StopSignal::Reclaim {
                grace_s: effective_grace,
            });
        }
        Ok(())
    }

    fn read_checkpoint_uri(&self, remote_id: &str) -> Option<String> {
        let (_, default_receipt_path) = self.notice_paths(remote_id);
        let record = self.store.read_record_locked(remote_id).ok().flatten();
        resolve_checkpoint_uri(record.as_ref(), default_receipt_path)
    }

    fn logs(&self, remote_id: &str) -> Result<String, ExecutorError> {
        match fs::read(self.log_path(remote_id)) {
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
        let Some(record) = self.store.read_record_locked(remote_id)? else {
            return Ok(LogPage::unavailable("no durable execution record"));
        };
        let offset = match parse_local_log_cursor(after) {
            Ok(off) => off,
            Err(detail) => return Ok(LogPage::unavailable(detail)),
        };
        let pid = record
            .get("command_pid")
            .and_then(Value::as_i64)
            .filter(|&p| p > 0);
        let is_terminal = parse_persisted_status(&record)?.is_terminal();
        Ok(read_log_page_file(
            &self.log_path(remote_id),
            after,
            offset,
            pid,
            is_terminal,
            limit,
        )
        .unwrap_or_else(LogPage::unavailable))
    }

    fn process_status(&self, remote_id: &str) -> Result<Value, ExecutorError> {
        let Some(record) = self.store.read_record_locked(remote_id)? else {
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
        let pids = match main_pid {
            Some(pgid) if !status.is_terminal() => process_group_live_pids(pgid),
            Some(_) => Some(Vec::new()),
            None => None,
        };
        Ok(json!({
            "remote_id": remote_id,
            "observed": true,
            "status": status.as_str(),
            "main_pid": main_pid,
            "process_group": main_pid,
            "process_count": pids.as_ref().map(Vec::len),
            "pids": pids,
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
                return Err(bad_cfg("exec requires a command"));
            }
            let Some(source) = self.store.read_record_locked(&remote_id_owned)? else {
                return Err(internal(format!(
                    "local execution {remote_id_owned:?} is absent"
                )));
            };
            let mut full_env = scrubbed_inherited_env();
            full_env.extend(build_diagnostic_env(
                &record_env_map(&source),
                &remote_id_owned,
            ));

            let mut cmd = Command::new(&command[0]);
            cmd.args(&command[1..])
                .env_clear()
                .envs(&full_env)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            unsafe {
                cmd.pre_exec(setsid_pre_exec);
            }

            let mut child = cmd
                .spawn()
                .map_err(|e| internal(format!("could not spawn exec command: {e}")))?;
            let child_pid = child.id().unwrap_or(0);
            let out_pipe = child.stdout.take();
            let err_pipe = child.stderr.take();
            let stdout_task =
                tokio::spawn(
                    async move { read_bounded_pipe(out_pipe, MAX_EXEC_OUTPUT_BYTES).await },
                );
            let stderr_task =
                tokio::spawn(
                    async move { read_bounded_pipe(err_pipe, MAX_EXEC_OUTPUT_BYTES).await },
                );

            let budget = Duration::from_secs_f64(timeout_s.clamp(0.1, 600.0));
            let (timed_out, exit_code) = match tokio::time::timeout(budget, child.wait()).await {
                Ok(Ok(st)) => (
                    false,
                    st.code()
                        .or_else(|| st.signal().map(|s| 128 + s))
                        .unwrap_or(1),
                ),
                Ok(Err(err)) => {
                    let _ = quiesce_bg(child_pid, 50).await;
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    stdout_task.abort();
                    stderr_task.abort();
                    let _ = (stdout_task.await, stderr_task.await);
                    return Err(internal(format!("exec wait failed: {err}")));
                }
                Err(_) => {
                    let _ = quiesce_bg(child_pid, 100).await;
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    (true, 124)
                }
            };
            let _ = quiesce_bg(child_pid, 50).await;
            let out_bytes = collect_pipe_task(stdout_task).await;
            let err_bytes = collect_pipe_task(stderr_task).await;
            let stdout = redact_secret_material(&String::from_utf8_lossy(&out_bytes));
            let mut stderr = redact_secret_material(&String::from_utf8_lossy(&err_bytes));
            if timed_out && stderr.is_empty() {
                stderr = format!("exec command timed out after {timeout_s}s");
            }
            Ok(json!({
                "remote_id": remote_id_owned, "unit_name": Value::Null,
                "command": command, "exit_code": exit_code, "stdout": stdout, "stderr": stderr,
            }))
        })
    }

    fn shutdown<'a>(&'a self) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            let handles: Vec<(u32, mpsc::UnboundedSender<StopSignal>, Arc<Notify>)> = self
                .live
                .lock()
                .unwrap()
                .values()
                .map(|h| (h.pid, h.stop_tx.clone(), Arc::clone(&h.done)))
                .collect();
            for (_, tx, _) in &handles {
                let _ = tx.send(StopSignal::ForceKill);
            }
            for (pid, _, done) in handles {
                let _ = tokio::time::timeout(Duration::from_secs(3), done.notified()).await;
                let _ = quiesce_bg(pid, 100).await;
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
        json_object(json!({
            "entrypoint": entrypoint,
            "submission_id": id,
            "environment": {},
            "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
            "metadata": {"eyvan_workload_id": id},
        }))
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
    async fn local_checkpoint_scopes_output_without_inheriting_source_env() {
        let tmp = unique_dir("checkpoint");
        let exec = LocalProcessExecutor::new(tmp.clone(), None, None).unwrap();
        let base = Some("gs://bucket/ckpt/");
        let ranked = json!({
            "EYVAN_DISTRIBUTED_PROCESS_ID": "0",
            "JAX_PROCESS_ID": "7",
            "JAX_COORDINATOR_ADDRESS": "host:1234",
            "SOURCE_ONLY": "private",
        });
        for (key, source_env, output, expected) in [
            ("rank0", ranked.clone(), base, "gs://bucket/ckpt/rank-0"),
            (
                "rank1",
                json!({"JAX_PROCESS_ID": "1"}),
                base,
                "gs://bucket/ckpt/rank-1",
            ),
            ("single", json!({}), base, "gs://bucket/ckpt/"),
            ("missing", ranked.clone(), None, ""),
            ("empty", ranked, Some(""), ""),
        ] {
            let mut spec = base_spec(":", &format!("source-{key}"));
            spec.insert("environment".into(), source_env);
            let source = exec.submit(spec, ctx(key, 1, "token")).await.unwrap();
            let hook = exec
                .checkpoint(
                    &source,
                    ":",
                    output,
                    ctx(&format!("hook-{key}"), 1, "token"),
                )
                .await
                .unwrap();
            let env = record_env_map(&exec.store.read_record_locked(&hook).unwrap().unwrap());
            assert_eq!(env["EYVAN_SOURCE_JOB_ID"], source);
            assert_eq!(env["EYVAN_CHECKPOINT_URI"], expected, "{key}");
            assert!(!env.contains_key("EYVAN_DISTRIBUTED_PROCESS_ID"));
            assert!(!env.contains_key("JAX_PROCESS_ID"));
            assert!(!env.contains_key("JAX_COORDINATOR_ADDRESS"));
            assert!(!env.contains_key("SOURCE_ONLY"));
        }
        exec.shutdown().await;
        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn local_checkpoint_rejects_stale_source_fence_before_submission() {
        let tmp = unique_dir("checkpoint-fence");
        let exec = LocalProcessExecutor::new(tmp.clone(), None, None).unwrap();
        let source = exec
            .submit(base_spec(":", "source"), ctx("submit", 1, "token"))
            .await
            .unwrap();
        for stale in [ctx("hook", 2, "token"), ctx("hook", 1, "wrong")] {
            assert!(matches!(
                exec.checkpoint(&source, ":", None, stale).await,
                Err(ExecutorError::StaleMutation(_))
            ));
        }
        assert!(exec.store.read_record_locked("hook").unwrap().is_none());
        exec.shutdown().await;
        let _ = fs::remove_dir_all(&tmp);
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

    #[tokio::test]
    async fn reclaim_sigusr1_lets_child_flush_checkpoint_under_non_exec_shell() {
        let tmp = std::env::temp_dir().join(format!("eyvan-local-reclaim-{}", random_token_hex(6)));
        fs::create_dir_all(&tmp).unwrap();
        let exec = LocalProcessExecutor::new(tmp.clone(), None, None).unwrap();

        let ready = tmp.join("ready.flag");
        let py_script = format!(
            "import json, os, signal, time; \
             from pathlib import Path; \
             got = False\n\
             def h(_s, _f):\n    global got\n    got = True\n\
             signal.signal(signal.SIGUSR1, h)\n\
             Path({:?}).write_text('ready')\n\
             deadline = time.monotonic() + 10.0\n\
             while not got and time.monotonic() < deadline:\n    time.sleep(0.02)\n\
             assert got\n\
             time.sleep(0.15)\n\
             Path(os.environ['EYVAN_CHECKPOINT_RECEIPT_PATH']).write_text(json.dumps({{'checkpoint_uri': 'gs://example-bucket/ckpt-shell-wrap'}}))\n",
            ready.to_string_lossy()
        );
        // Compound command forces `/bin/sh` to remain alive as parent (matching Linux `dash`).
        let cmd = format!(":; python3 -c '{}'; :", py_script.replace('\'', "'\"'\"'"));
        let rid = exec
            .submit(base_spec(&cmd, "job-reclaim-wrap"), ctx("kr-1", 1, "tr-1"))
            .await
            .unwrap();

        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && !ready.exists() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(ready.exists(), "child did not reach ready state");

        let mut notice = Map::new();
        notice.insert("reason".into(), json!("spot-reclaim"));
        exec.notify_reclaim(&rid, notice, 30, ctx("kr-notice", 1, "tr-1"))
            .unwrap();

        let stop_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < stop_deadline {
            if exec.status(&rid).unwrap().status == ExecutionWorkloadStatus::Stopped {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert_eq!(
            exec.status(&rid).unwrap().status,
            ExecutionWorkloadStatus::Stopped
        );
        assert_eq!(
            exec.read_checkpoint_uri(&rid).as_deref(),
            Some("gs://example-bucket/ckpt-shell-wrap")
        );

        exec.shutdown().await;
        let _ = fs::remove_dir_all(&tmp);
    }
}
