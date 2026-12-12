// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Production Linux `systemd-run` / `systemctl` / `journalctl` transient-service
//! execution backend.
//!
//! Mirrors `eyvan.worker.runtime.systemd_transient.SystemdTransientServiceExecutor`.
//! Every external system call (`systemd-run`, `systemctl`, `journalctl`, boot ID,
//! cgroup PIDs) travels through an injectable trait boundary so the full state
//! machine is unit-tested on both macOS and Linux.

use std::collections::BTreeMap;
use std::fs;
use std::os::fd::AsRawFd;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};

use crate::executor::{
    atomic_write_bytes, atomic_write_json, extract_spec_environment,
    format_cross_region_ban_message, is_valid_shell_identifier, load_json_object,
    read_checkpoint_receipt_uri, record_hash_name, rewrite_workload_entrypoint, validate_gang,
    validate_record_fence, without_distributed_topology_overrides, BoxFuture, ExecutionBackend,
    ExecutorError, FileLock, CHECKPOINT_RECEIPT_PATH_ENV, CROSS_REGION_TRANSFER_BANNED_EXIT_CODE,
    CROSS_REGION_TRANSFER_BANNED_REASON, RECLAIM_NOTICE_PATH_ENV,
};
use crate::log_records::{parse_journal_json, parse_journal_json_with_host, LogPage};
use crate::models::{
    sha256_hex, utcnow_iso, ExecutionWorkloadObservation, ExecutionWorkloadStatus, MutationModel,
};
use crate::redact::redact_secret_material;
use crate::stage_executor::create_private_dir_all;

const OUTPUT_SUPPRESSED: &str = "output suppressed for secret-bearing execution";
const UNRECOVERABLE_INDETERMINATE_FIELD: &str = "indeterminate_unrecoverable";
const RECOVERABLE_CGROUP_INDETERMINATE: &str =
    "cannot observe systemd workload cgroup before completion";
const RETIRE_KEY_INCARNATION_WINDOW: i64 = 8;
const INLINE_SETUP_LIMIT_BYTES: usize = 1024;
const FAILURE_JOURNAL_LINES: usize = 40;
const FAILURE_EXCERPT_LIMIT: usize = 240;
const MAX_SYSTEMD_OUTPUT_BYTES: usize = 8 * 1024 * 1024;
const MAX_SYSTEMD_STDERR_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Default)]
pub struct SystemdCommandResult {
    pub returncode: i32,
    pub stdout: String,
    pub stderr: String,
}

pub trait SystemdCommandRunner: Send + Sync {
    fn run(&self, args: &[String]) -> SystemdCommandResult;

    fn run_with_timeout(&self, args: &[String], _timeout: Duration) -> SystemdCommandResult {
        self.run(args)
    }

    fn run_journal_page(
        &self,
        args: &[String],
        _max_lines: usize,
        _max_bytes: usize,
    ) -> SystemdCommandResult {
        self.run(args)
    }
}

pub trait BootIdReader: Send + Sync {
    fn read_boot_id(&self) -> Option<String>;
}

pub trait CgroupPidsReader: Send + Sync {
    fn read_cgroup_pids(&self, control_group: &str) -> Option<Vec<i64>>;
}

pub struct RealSystemdCommandRunner {
    timeout: Duration,
}

struct ChildReapGuard {
    child: Option<Child>,
    pid: u32,
}

impl ChildReapGuard {
    fn new(child: Child) -> Self {
        let pid = child.id();
        Self {
            child: Some(child),
            pid,
        }
    }

    fn kill_and_reap(&mut self) {
        if let Some(mut child) = self.child.take() {
            if self.pid > 0 {
                unsafe {
                    libc::killpg(self.pid as libc::pid_t, libc::SIGKILL);
                }
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    fn wait_until(&mut self, deadline: Instant) -> Option<i32> {
        let child = self.child.as_mut()?;
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    self.child = None;
                    return Some(status.code().unwrap_or(1));
                }
                Ok(None) => {
                    if Instant::now() >= deadline {
                        self.kill_and_reap();
                        return None;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(_) => {
                    self.kill_and_reap();
                    return Some(127);
                }
            }
        }
    }
}

impl Drop for ChildReapGuard {
    fn drop(&mut self) {
        self.kill_and_reap();
    }
}

fn set_nonblocking(fd: libc::c_int) {
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFL);
        if flags >= 0 {
            libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
        }
    }
}

impl RealSystemdCommandRunner {
    pub fn new(timeout: Duration) -> Self {
        Self { timeout }
    }

    fn run_bounded(
        &self,
        args: &[String],
        timeout: Duration,
        max_lines: Option<usize>,
        max_bytes: usize,
    ) -> SystemdCommandResult {
        if args.is_empty() {
            return SystemdCommandResult {
                returncode: 127,
                stdout: String::new(),
                stderr: "empty systemd command".to_string(),
            };
        }
        let mut cmd = Command::new(&args[0]);
        cmd.args(&args[1..])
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
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                return SystemdCommandResult {
                    returncode: 127,
                    stdout: String::new(),
                    stderr: err.to_string(),
                };
            }
        };
        let mut stdout_pipe = child.stdout.take();
        let mut stderr_pipe = child.stderr.take();
        if let Some(ref p) = stdout_pipe {
            set_nonblocking(p.as_raw_fd());
        }
        if let Some(ref p) = stderr_pipe {
            set_nonblocking(p.as_raw_fd());
        }
        let mut guard = ChildReapGuard::new(child);

        let deadline = Instant::now() + timeout.max(Duration::from_millis(10));
        let mut out_buf: Vec<u8> = Vec::new();
        let mut err_buf: Vec<u8> = Vec::new();
        let mut scanned = 0usize;
        let mut lines = 0usize;
        let mut chunk = [0u8; 64 * 1024];

        while stdout_pipe.is_some() || stderr_pipe.is_some() {
            let now = Instant::now();
            if now >= deadline {
                guard.kill_and_reap();
                return SystemdCommandResult {
                    returncode: 127,
                    stdout: String::new(),
                    stderr: if max_lines.is_some() {
                        "journalctl page read timed out".to_string()
                    } else {
                        "systemd command timed out".to_string()
                    },
                };
            }
            let remaining_ms =
                (deadline - now).as_millis().min(i32::MAX as u128).max(1) as libc::c_int;

            let mut poll_fds: Vec<libc::pollfd> = Vec::with_capacity(2);
            let mut tags: Vec<u8> = Vec::with_capacity(2);
            if let Some(ref p) = stdout_pipe {
                poll_fds.push(libc::pollfd {
                    fd: p.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                });
                tags.push(0);
            }
            if let Some(ref p) = stderr_pipe {
                poll_fds.push(libc::pollfd {
                    fd: p.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                });
                tags.push(1);
            }
            let rc = unsafe {
                libc::poll(
                    poll_fds.as_mut_ptr(),
                    poll_fds.len() as libc::nfds_t,
                    remaining_ms,
                )
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                guard.kill_and_reap();
                return SystemdCommandResult {
                    returncode: 127,
                    stdout: String::new(),
                    stderr: format!("poll failed: {err}"),
                };
            }
            if rc == 0 {
                continue;
            }

            for (idx, pfd) in poll_fds.iter().enumerate() {
                if pfd.revents == 0 {
                    continue;
                }
                let is_stdout = tags[idx] == 0;
                loop {
                    let n = unsafe {
                        libc::read(pfd.fd, chunk.as_mut_ptr() as *mut libc::c_void, chunk.len())
                    };
                    if n > 0 {
                        let data = &chunk[..n as usize];
                        if is_stdout {
                            if let Some(line_limit) = max_lines {
                                out_buf.extend_from_slice(data);
                                while let Some(rel) =
                                    out_buf[scanned..].iter().position(|&b| b == b'\n')
                                {
                                    scanned += rel + 1;
                                    lines += 1;
                                    if lines >= line_limit.max(1) {
                                        if scanned > max_bytes {
                                            guard.kill_and_reap();
                                            return SystemdCommandResult {
                                                returncode: 127,
                                                stdout: String::new(),
                                                stderr: "journalctl page exceeds byte limit"
                                                    .to_string(),
                                            };
                                        }
                                        guard.kill_and_reap();
                                        return SystemdCommandResult {
                                            returncode: 0,
                                            stdout: String::from_utf8_lossy(&out_buf[..scanned])
                                                .into_owned(),
                                            stderr: String::new(),
                                        };
                                    }
                                }
                                if out_buf.len() > max_bytes {
                                    guard.kill_and_reap();
                                    return SystemdCommandResult {
                                        returncode: 127,
                                        stdout: String::new(),
                                        stderr: "journalctl page exceeds byte limit".to_string(),
                                    };
                                }
                            } else if out_buf.len() < max_bytes {
                                let take = (max_bytes - out_buf.len()).min(data.len());
                                out_buf.extend_from_slice(&data[..take]);
                            }
                        } else {
                            err_buf.extend_from_slice(data);
                            if err_buf.len() > MAX_SYSTEMD_STDERR_BYTES {
                                let drop_n = err_buf.len() - MAX_SYSTEMD_STDERR_BYTES;
                                err_buf.drain(..drop_n);
                            }
                        }
                    } else if n == 0 {
                        if is_stdout {
                            stdout_pipe = None;
                        } else {
                            stderr_pipe = None;
                        }
                        break;
                    } else {
                        let err = std::io::Error::last_os_error();
                        if err.kind() == std::io::ErrorKind::WouldBlock {
                            break;
                        }
                        if err.kind() == std::io::ErrorKind::Interrupted {
                            continue;
                        }
                        if is_stdout {
                            stdout_pipe = None;
                        } else {
                            stderr_pipe = None;
                        }
                        break;
                    }
                }
            }
        }

        let Some(returncode) = guard.wait_until(deadline) else {
            return SystemdCommandResult {
                returncode: 127,
                stdout: String::new(),
                stderr: if max_lines.is_some() {
                    "journalctl page read timed out".to_string()
                } else {
                    "systemd command timed out".to_string()
                },
            };
        };
        SystemdCommandResult {
            returncode,
            stdout: String::from_utf8_lossy(&out_buf).into_owned(),
            stderr: String::from_utf8_lossy(&err_buf).into_owned(),
        }
    }
}

impl SystemdCommandRunner for RealSystemdCommandRunner {
    fn run(&self, args: &[String]) -> SystemdCommandResult {
        self.run_bounded(args, self.timeout, None, MAX_SYSTEMD_OUTPUT_BYTES)
    }

    fn run_with_timeout(&self, args: &[String], timeout: Duration) -> SystemdCommandResult {
        self.run_bounded(args, timeout, None, MAX_SYSTEMD_OUTPUT_BYTES)
    }

    fn run_journal_page(
        &self,
        args: &[String],
        max_lines: usize,
        max_bytes: usize,
    ) -> SystemdCommandResult {
        self.run_bounded(args, self.timeout, Some(max_lines.max(1)), max_bytes)
    }
}

pub struct ProcBootIdReader;

impl BootIdReader for ProcBootIdReader {
    fn read_boot_id(&self) -> Option<String> {
        let text = fs::read_to_string("/proc/sys/kernel/random/boot_id").ok()?;
        let trimmed = text.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    }
}

pub struct SysfsCgroupPidsReader;

impl CgroupPidsReader for SysfsCgroupPidsReader {
    fn read_cgroup_pids(&self, control_group: &str) -> Option<Vec<i64>> {
        if !control_group.starts_with('/') {
            return None;
        }
        let parts: Vec<&str> = control_group.split('/').filter(|s| !s.is_empty()).collect();
        if parts.is_empty() || parts.iter().any(|p| matches!(*p, "." | "..")) {
            return None;
        }
        let mut path = PathBuf::from("/sys/fs/cgroup");
        for part in parts {
            path.push(part);
        }
        path.push("cgroup.procs");
        let contents = fs::read_to_string(&path).ok()?;
        let mut pids = Vec::new();
        for line in contents.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let pid = trimmed.parse::<i64>().ok()?;
            pids.push(pid);
        }
        Some(pids)
    }
}

/// Deterministic systemd transient unit name matching `systemd_transient.systemd_unit_name`.
pub fn systemd_unit_name(remote_id: &str) -> Result<String, ExecutorError> {
    let trimmed = remote_id.trim();
    if trimmed.is_empty() {
        return Err(ExecutorError::InvalidConfig(
            "systemd submission ID must be a non-empty string".to_string(),
        ));
    }
    let mut normalized = String::with_capacity(trimmed.len());
    let mut prev_dash = false;
    for ch in trimmed.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '-') {
            normalized.push(ch);
            prev_dash = false;
        } else if !prev_dash {
            normalized.push('-');
            prev_dash = true;
        }
    }
    let trimmed_norm = normalized.trim_matches(['.', '-']);
    let base = if trimmed_norm.is_empty() {
        "workload"
    } else {
        let cap: String = trimmed_norm.chars().take(48).collect();
        let stripped = cap.trim_end_matches(['.', '-']);
        if stripped.is_empty() {
            "workload"
        } else {
            // Re-slice safely up to stripped len
            &trimmed_norm[..stripped.len()]
        }
    };
    let digest = &sha256_hex(remote_id.as_bytes())[..16];
    Ok(format!("eyvan-{base}-{digest}.service"))
}

/// Encode a value for systemd `EnvironmentFile=` quoting rules.
pub fn encode_systemd_env_value(value: &str) -> String {
    let needs_quotes = value.starts_with('\'')
        || value.starts_with('"')
        || value.contains('\\')
        || value != value.trim_matches([' ', '\t']);
    if !needs_quotes {
        return value.to_string();
    }
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        if matches!(ch, '\\' | '"' | '$' | '`') {
            out.push('\\');
        }
        out.push(ch);
    }
    out.push('"');
    out
}

/// Double `$` for systemd `ExecStart=` argv so PID 1 does not expand `$VAR`.
pub fn escape_systemd_exec_arg(value: &str) -> String {
    value.replace('$', "$$")
}

fn parse_systemctl_properties(payload: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for line in payload.lines() {
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.to_string(), v.to_string());
        }
    }
    map
}

fn is_definitive_unloadable_unit(props: &BTreeMap<String, String>) -> bool {
    let active = props
        .get("ActiveState")
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if matches!(active.as_str(), "failed" | "inactive") {
        return true;
    }
    if active != "active" {
        return false;
    }
    let substate = props
        .get("SubState")
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if substate != "exited" {
        return false;
    }
    let result = props
        .get("Result")
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let code = props
        .get("ExecMainCode")
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let status = props.get("ExecMainStatus").map(|s| s.trim()).unwrap_or("");
    result == "success" && matches!(code.as_str(), "1" | "exited") && status == "0"
}

fn is_systemd_lifecycle_line(line: &str) -> bool {
    if line.starts_with("Started /")
        || line.starts_with("Starting /")
        || line.starts_with("Stopped /")
        || line.starts_with("Stopping /")
    {
        return true;
    }
    if let Some((first, rest)) = line.split_once(' ') {
        if matches!(first, "Started" | "Starting" | "Stopped" | "Stopping")
            && rest
                .split_whitespace()
                .next()
                .is_some_and(|w| w.ends_with(".service"))
        {
            return true;
        }
        if first.ends_with(".service:")
            && (rest.starts_with("Main process exited")
                || rest.starts_with("Failed with result")
                || rest.starts_with("Deactivated")
                || rest.starts_with("Consumed")
                || rest.starts_with("Scheduled restart"))
        {
            return true;
        }
    }
    false
}

fn looks_like_exception_line(line: &str) -> bool {
    let Some((prefix, _)) = line.split_once(':') else {
        return false;
    };
    if prefix.is_empty() {
        return false;
    }
    let bytes = prefix.as_bytes();
    if !(bytes[0].is_ascii_alphabetic() || bytes[0] == b'_') {
        return false;
    }
    if !bytes[1..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
    {
        return false;
    }
    prefix.ends_with("Error")
        || prefix.ends_with("Exception")
        || prefix.ends_with("Interrupt")
        || prefix.ends_with("Exit")
        || prefix.ends_with("Timeout")
}

fn contains_exception_anywhere(line: &str) -> bool {
    line.contains("Error:") || line.contains("Exception:")
}

fn extract_failure_excerpt(tail: &str) -> Option<String> {
    let lines: Vec<&str> = tail
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !is_systemd_lifecycle_line(s))
        .collect();
    if lines.is_empty() {
        return None;
    }
    let chosen = lines
        .iter()
        .rev()
        .find(|l| looks_like_exception_line(l))
        .or_else(|| lines.iter().rev().find(|l| contains_exception_anywhere(l)))
        .or_else(|| lines.last())
        .copied()?;
    let truncated: String = chosen.chars().take(FAILURE_EXCERPT_LIMIT).collect();
    if truncated.is_empty() {
        None
    } else {
        Some(truncated)
    }
}

fn record_secret_bearing(record: &Map<String, Value>) -> bool {
    if let Some(flag) = record.get("secret_bearing") {
        if flag.as_bool() == Some(true) || (!flag.is_null() && !flag.is_boolean()) {
            return true;
        }
    }
    contains_secret_scaffolding(&Value::Object(record.clone()))
}

fn contains_secret_scaffolding(value: &Value) -> bool {
    match value {
        Value::Object(map) => map
            .iter()
            .any(|(k, v)| k.starts_with("EYVAN_SECRET_") || contains_secret_scaffolding(v)),
        Value::Array(arr) => arr.iter().any(contains_secret_scaffolding),
        _ => false,
    }
}

fn secret_safe_message(message: &str, suppress: bool) -> String {
    if !suppress {
        return redact_secret_material(message);
    }
    if message
        .to_ascii_lowercase()
        .starts_with(&format!("{CROSS_REGION_TRANSFER_BANNED_REASON}:"))
    {
        return format!(
            "{CROSS_REGION_TRANSFER_BANNED_REASON}: workload exited with code {CROSS_REGION_TRANSFER_BANNED_EXIT_CODE} (details redacted because secret mounts are active)"
        );
    }
    OUTPUT_SUPPRESSED.to_string()
}

#[derive(Debug, Clone)]
pub struct SystemdConfig {
    pub state_dir: PathBuf,
    pub use_exit_type_cgroup: bool,
    pub workload_user: Option<String>,
    pub workload_group: Option<String>,
    pub workload_directory: Option<PathBuf>,
    pub base_environment: BTreeMap<String, String>,
    pub callable_shim: Option<PathBuf>,
    pub python_bin: Option<String>,
    pub local_host_override: Option<String>,
}

#[derive(Clone)]
pub struct SystemdTransientServiceExecutor {
    jobs_dir: PathBuf,
    workloads_dir: PathBuf,
    env_dir: PathBuf,
    setup_dir: PathBuf,
    notices_dir: PathBuf,
    use_exit_type_cgroup: bool,
    workload_user: Option<String>,
    workload_group: Option<String>,
    workload_directory: Option<PathBuf>,
    base_environment: BTreeMap<String, String>,
    callable_shim: Option<PathBuf>,
    python_bin: Option<String>,
    local_host_override: Option<String>,
    runner: Arc<dyn SystemdCommandRunner>,
    boot_id_reader: Arc<dyn BootIdReader>,
    cgroup_pids_reader: Arc<dyn CgroupPidsReader>,
}

impl SystemdTransientServiceExecutor {
    pub fn new(config: SystemdConfig) -> Result<Self, ExecutorError> {
        Self::with_seams(
            config,
            Arc::new(RealSystemdCommandRunner::new(Duration::from_secs(30))),
            Arc::new(ProcBootIdReader),
            Arc::new(SysfsCgroupPidsReader),
        )
    }

    pub fn with_seams(
        config: SystemdConfig,
        runner: Arc<dyn SystemdCommandRunner>,
        boot_id_reader: Arc<dyn BootIdReader>,
        cgroup_pids_reader: Arc<dyn CgroupPidsReader>,
    ) -> Result<Self, ExecutorError> {
        for (name, val) in &config.base_environment {
            if !is_valid_shell_identifier(name) {
                return Err(ExecutorError::InvalidConfig(
                    "systemd base environment variable names must be valid shell identifiers"
                        .to_string(),
                ));
            }
            if val.contains('\0') || val.contains('\n') || val.contains('\r') {
                return Err(ExecutorError::InvalidConfig(format!(
                    "systemd base environment variable {name:?} must be a NUL- and newline-free string"
                )));
            }
        }
        let jobs_dir = config.state_dir.join("jobs");
        let workloads_dir = config.state_dir.join("workloads");
        let env_dir = config.state_dir.join("env");
        let setup_dir = config.state_dir.join("setup");
        let notices_dir = config.state_dir.join("notices");
        for dir in [&config.state_dir, &jobs_dir, &workloads_dir, &env_dir] {
            create_private_dir_all(dir).map_err(|e| {
                ExecutorError::Internal(format!("could not create systemd dir: {e}"))
            })?;
            let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
        }
        Ok(Self {
            jobs_dir,
            workloads_dir,
            env_dir,
            setup_dir,
            notices_dir,
            use_exit_type_cgroup: config.use_exit_type_cgroup,
            workload_user: config.workload_user,
            workload_group: config.workload_group,
            workload_directory: config.workload_directory,
            base_environment: config.base_environment,
            callable_shim: config.callable_shim,
            python_bin: config.python_bin,
            local_host_override: config.local_host_override,
            runner,
            boot_id_reader,
            cgroup_pids_reader,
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

    fn retire_stop_lock_path(&self, remote_id: &str) -> PathBuf {
        self.jobs_dir
            .join(format!("{}.retire-stop.lock", record_hash_name(remote_id)))
    }

    fn workload_fence_path(&self, workload_id: &str) -> PathBuf {
        self.workloads_dir
            .join(format!("{}.json", record_hash_name(workload_id)))
    }

    fn workload_fence_lock_path(&self, workload_id: &str) -> PathBuf {
        self.workloads_dir
            .join(format!("{}.lock", record_hash_name(workload_id)))
    }

    fn env_file_path(&self, remote_id: &str) -> PathBuf {
        self.env_dir
            .join(format!("{}.env", record_hash_name(remote_id)))
    }

    fn notice_file_paths(&self, remote_id: &str) -> (PathBuf, PathBuf, u32) {
        let digest = record_hash_name(remote_id);
        if let Some(ref wd) = self.workload_directory {
            if wd.is_dir()
                && !wd
                    .symlink_metadata()
                    .map(|m| m.file_type().is_symlink())
                    .unwrap_or(true)
            {
                let dir = wd.join(".eyvan-notices");
                return (
                    dir.join(format!("{digest}.reclaim.json")),
                    dir.join(format!("{digest}.checkpoint.json")),
                    0o644,
                );
            }
        }
        (
            self.notices_dir.join(format!("{digest}.reclaim.json")),
            self.notices_dir.join(format!("{digest}.checkpoint.json")),
            0o600,
        )
    }

    fn setup_file_path(&self, remote_id: &str) -> (PathBuf, u32) {
        let filename = format!("{}.json", record_hash_name(remote_id));
        if let Some(ref wd) = self.workload_directory {
            if wd.is_dir()
                && !wd
                    .symlink_metadata()
                    .map(|m| m.file_type().is_symlink())
                    .unwrap_or(true)
            {
                return (wd.join(".eyvan-setup").join(filename), 0o644);
            }
        }
        (self.setup_dir.join(filename), 0o600)
    }

    fn write_env_file(
        &self,
        remote_id: &str,
        env: &BTreeMap<String, String>,
    ) -> Result<(), ExecutorError> {
        let mut lines = String::new();
        for (name, val) in env {
            if !is_valid_shell_identifier(name) {
                return Err(ExecutorError::InvalidConfig(
                    "environment variable names must be valid shell identifiers".to_string(),
                ));
            }
            if val.contains('\0') || val.contains('\n') || val.contains('\r') {
                return Err(ExecutorError::InvalidConfig(format!(
                    "environment variable {name:?} must be a NUL- and newline-free string"
                )));
            }
            lines.push_str(name);
            lines.push('=');
            lines.push_str(&encode_systemd_env_value(val));
            lines.push('\n');
        }
        atomic_write_bytes(&self.env_file_path(remote_id), lines.as_bytes(), 0o600)
    }

    fn stage_large_setup_if_needed(
        &self,
        remote_id: &str,
        entrypoint: &str,
    ) -> Result<String, ExecutorError> {
        let Some(mut parts) = shlex::split(entrypoint) else {
            return Ok(entrypoint.to_string());
        };
        const SHELL_CONTROL: &[&str] = &["&", "&&", "|", "|&", ";", ";;", "(", ")"];
        if parts.iter().any(|p| SHELL_CONTROL.contains(&p.as_str())) {
            return Ok(entrypoint.to_string());
        }
        let mut options_start = None;
        for (idx, part) in parts.iter().enumerate() {
            if part == "--" {
                break;
            }
            if idx >= 2 && parts[idx - 1] == "-m" && part == "eyvan.worker.runtime.dependency_entry"
            {
                options_start = Some(idx + 1);
                break;
            }
            if idx >= 1 && part.ends_with("/dependency_entry.py") {
                options_start = Some(idx + 1);
                break;
            }
        }
        let Some(mut cursor) = options_start else {
            return Ok(entrypoint.to_string());
        };
        while cursor < parts.len() && parts[cursor] != "--" {
            if parts[cursor] == "--require" {
                cursor += 2;
                continue;
            }
            if parts[cursor].starts_with("--require=") {
                cursor += 1;
                continue;
            }
            let found = if parts[cursor] == "--setup" && cursor + 1 < parts.len() {
                Some((cursor, cursor + 2, parts[cursor + 1].clone()))
            } else {
                parts[cursor]
                    .strip_prefix("--setup=")
                    .map(|payload| (cursor, cursor + 1, payload.to_string()))
            };
            if let Some((start, end, payload)) = found {
                if payload.contains('%') || payload.len() > INLINE_SETUP_LIMIT_BYTES {
                    let (setup_path, mode) = self.setup_file_path(remote_id);
                    atomic_write_bytes(&setup_path, payload.as_bytes(), mode)?;
                    let replacement = vec![
                        "--setup-file".to_string(),
                        setup_path.to_string_lossy().into_owned(),
                    ];
                    parts.splice(start..end, replacement);
                    if let Ok(joined) = shlex::try_join(parts.iter().map(String::as_str)) {
                        return Ok(joined);
                    }
                }
                return Ok(entrypoint.to_string());
            }
            cursor += 1;
        }
        Ok(entrypoint.to_string())
    }

    fn show_unit(
        &self,
        unit_name: &str,
    ) -> (UnitOutcome, Option<BTreeMap<String, String>>, String) {
        let args: Vec<String> = [
            "systemctl",
            "show",
            "--no-pager",
            "--property=LoadState",
            "--property=ActiveState",
            "--property=SubState",
            "--property=Result",
            "--property=ExecMainCode",
            "--property=ExecMainStatus",
            "--property=ControlGroup",
            "--property=MainPID",
            unit_name,
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let res = self.runner.run(&args);
        let props = parse_systemctl_properties(&res.stdout);
        let detail = redact_secret_material(res.stderr.trim());
        if props.get("LoadState").map(String::as_str) == Some("not-found") || res.returncode == 4 {
            return (
                UnitOutcome::Missing,
                None,
                if detail.is_empty() {
                    "systemd unit is absent".to_string()
                } else {
                    detail
                },
            );
        }
        if res.returncode != 0 {
            return (
                UnitOutcome::Unavailable,
                None,
                if detail.is_empty() {
                    "systemctl show did not return a loaded unit".to_string()
                } else {
                    detail
                },
            );
        }
        if props.get("LoadState").map(String::as_str) != Some("loaded") {
            if is_definitive_unloadable_unit(&props) {
                return (UnitOutcome::Present, Some(props), detail);
            }
            return (
                UnitOutcome::Unavailable,
                None,
                if detail.is_empty() {
                    "systemctl show did not return a loaded unit".to_string()
                } else {
                    detail
                },
            );
        }
        (UnitOutcome::Present, Some(props), detail)
    }

    fn read_failure_journal(&self, unit_name: &str) -> Option<String> {
        let args = vec![
            "journalctl".to_string(),
            "--no-pager".to_string(),
            "--output=cat".to_string(),
            format!("--unit={unit_name}"),
            format!("--lines={FAILURE_JOURNAL_LINES}"),
        ];
        let res = self.runner.run(&args);
        if res.returncode != 0 {
            return None;
        }
        Some(redact_secret_material(&res.stdout))
    }

    fn status_from_properties(
        &self,
        record: &Map<String, Value>,
        props: &BTreeMap<String, String>,
    ) -> (ExecutionWorkloadStatus, String) {
        let active = props
            .get("ActiveState")
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        let substate = props
            .get("SubState")
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        let result = props
            .get("Result")
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        let main_status = props.get("ExecMainStatus").map(|s| s.trim()).unwrap_or("");
        let stop_requested = record
            .get("stop_requested")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let reclaim_notified = record
            .get("reclaim_notified")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let exit_type_cgroup = record
            .get("exit_type_cgroup")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        match active.as_str() {
            "activating" => (
                ExecutionWorkloadStatus::Pending,
                "systemd service is starting".to_string(),
            ),
            "active" | "reloading" => {
                if substate == "exited" {
                    if !exit_type_cgroup {
                        let control_group =
                            props.get("ControlGroup").map(String::as_str).unwrap_or("");
                        if !control_group.is_empty() {
                            match self.cgroup_pids_reader.read_cgroup_pids(control_group) {
                                Some(pids) if !pids.is_empty() => {
                                    return (
                                        ExecutionWorkloadStatus::Running,
                                        "systemd service still has workload cgroup processes"
                                            .to_string(),
                                    );
                                }
                                Some(_) => {}
                                None => {
                                    return (
                                        ExecutionWorkloadStatus::Indeterminate,
                                        RECOVERABLE_CGROUP_INDETERMINATE.to_string(),
                                    );
                                }
                            }
                        }
                    }
                    if reclaim_notified {
                        return (
                            ExecutionWorkloadStatus::Stopped,
                            "systemd service exited after graceful reclaim notice".to_string(),
                        );
                    }
                    return (
                        ExecutionWorkloadStatus::Succeeded,
                        "systemd service completed successfully".to_string(),
                    );
                }
                (
                    ExecutionWorkloadStatus::Running,
                    "systemd service is running".to_string(),
                )
            }
            "deactivating" => (
                ExecutionWorkloadStatus::Running,
                "systemd service is stopping".to_string(),
            ),
            "inactive" => {
                if stop_requested {
                    return (
                        ExecutionWorkloadStatus::Stopped,
                        "systemd service stopped by Eyvan".to_string(),
                    );
                }
                if main_status == CROSS_REGION_TRANSFER_BANNED_EXIT_CODE.to_string() {
                    return self.cross_region_banned(record);
                }
                if reclaim_notified {
                    return (
                        ExecutionWorkloadStatus::Stopped,
                        "systemd service exited after graceful reclaim notice".to_string(),
                    );
                }
                if matches!(result.as_str(), "" | "success") && matches!(main_status, "" | "0") {
                    return self.failed_with_excerpt(
                        record,
                        "systemd service became inactive before Eyvan observed completion",
                    );
                }
                self.failed_with_excerpt(
                    record,
                    &format!(
                        "systemd service exited with result {}",
                        if result.is_empty() {
                            "unknown"
                        } else {
                            &result
                        }
                    ),
                )
            }
            "failed" => {
                if stop_requested {
                    return (
                        ExecutionWorkloadStatus::Stopped,
                        "systemd service stopped by Eyvan".to_string(),
                    );
                }
                if main_status == CROSS_REGION_TRANSFER_BANNED_EXIT_CODE.to_string() {
                    return self.cross_region_banned(record);
                }
                if reclaim_notified {
                    return (
                        ExecutionWorkloadStatus::Stopped,
                        "systemd service exited after graceful reclaim notice".to_string(),
                    );
                }
                self.failed_with_excerpt(
                    record,
                    &format!(
                        "systemd service failed with result {}",
                        if result.is_empty() {
                            "unknown"
                        } else {
                            &result
                        }
                    ),
                )
            }
            other => (
                ExecutionWorkloadStatus::Indeterminate,
                format!(
                    "systemd service reported unexpected ActiveState={}",
                    if other.is_empty() { "missing" } else { other }
                ),
            ),
        }
    }

    fn cross_region_banned(
        &self,
        record: &Map<String, Value>,
    ) -> (ExecutionWorkloadStatus, String) {
        if record_secret_bearing(record) {
            return (
                ExecutionWorkloadStatus::Failed,
                format!(
                    "{CROSS_REGION_TRANSFER_BANNED_REASON}: workload exited with code {CROSS_REGION_TRANSFER_BANNED_EXIT_CODE} (details redacted because secret mounts are active)"
                ),
            );
        }
        let tail = record
            .get("unit_name")
            .and_then(Value::as_str)
            .and_then(|u| self.read_failure_journal(u));
        (
            ExecutionWorkloadStatus::Failed,
            format_cross_region_ban_message(tail.as_deref()),
        )
    }

    fn failed_with_excerpt(
        &self,
        record: &Map<String, Value>,
        base_message: &str,
    ) -> (ExecutionWorkloadStatus, String) {
        let excerpt = record
            .get("unit_name")
            .and_then(Value::as_str)
            .and_then(|u| self.read_failure_journal(u))
            .and_then(|tail| extract_failure_excerpt(&tail));
        match excerpt {
            Some(ex) => (
                ExecutionWorkloadStatus::Failed,
                format!("{base_message}; worker output ended with: {ex}"),
            ),
            None => (ExecutionWorkloadStatus::Failed, base_message.to_string()),
        }
    }

    fn cleanup_terminal_files(&self, remote_id: &str, record: &mut Map<String, Value>) {
        let status = record
            .get("status")
            .and_then(Value::as_str)
            .and_then(ExecutionWorkloadStatus::from_wire_str);
        if status.is_some_and(ExecutionWorkloadStatus::is_terminal) {
            let _ = fs::remove_file(self.env_file_path(remote_id));
            let (setup_path, _) = self.setup_file_path(remote_id);
            let _ = fs::remove_file(setup_path);
            record.insert("environment_collected".to_string(), Value::Bool(true));
        }
        if status.is_some_and(ExecutionWorkloadStatus::is_collectable)
            && record.get("unit_collected").and_then(Value::as_bool) != Some(true)
        {
            if let Some(unit) = record.get("unit_name").and_then(Value::as_str) {
                let stop = self.runner.run(&[
                    "systemctl".into(),
                    "stop".into(),
                    "--no-pager".into(),
                    unit.into(),
                ]);
                let reset = self.runner.run(&[
                    "systemctl".into(),
                    "reset-failed".into(),
                    "--no-pager".into(),
                    unit.into(),
                ]);
                if matches!(stop.returncode, 0 | 4) && matches!(reset.returncode, 0 | 4) {
                    record.insert("unit_collected".to_string(), Value::Bool(true));
                    record.remove("unit_collection_error");
                }
            }
        }
    }

    fn set_status(
        record: &mut Map<String, Value>,
        status: ExecutionWorkloadStatus,
        message: String,
    ) {
        let prev = record
            .get("status")
            .and_then(Value::as_str)
            .and_then(ExecutionWorkloadStatus::from_wire_str);
        record.insert(
            "status".to_string(),
            Value::String(status.as_str().to_string()),
        );
        record.insert("message".to_string(), Value::String(message));
        if status != ExecutionWorkloadStatus::Indeterminate {
            record.remove(UNRECOVERABLE_INDETERMINATE_FIELD);
        }
        if status == ExecutionWorkloadStatus::Running
            && record.get("started_at").is_none_or(Value::is_null)
        {
            record.insert("started_at".to_string(), Value::String(utcnow_iso()));
        }
        if status.is_final() && !prev.is_some_and(ExecutionWorkloadStatus::is_final) {
            record.insert("finished_at".to_string(), Value::String(utcnow_iso()));
        }
        record.insert("updated_at".to_string(), Value::String(utcnow_iso()));
    }

    fn stop_locked(&self, remote_id: &str, context: &MutationModel) -> Result<(), ExecutorError> {
        let record_path = self.record_path(remote_id);
        let unit_name = {
            let _lock = FileLock::acquire_exclusive(&self.record_lock_path(remote_id))?;
            let Some(mut record) = load_json_object(&record_path)? else {
                return Ok(());
            };
            validate_record_fence(remote_id, &record, context, "systemd execution")?;
            let status = record
                .get("status")
                .and_then(Value::as_str)
                .and_then(ExecutionWorkloadStatus::from_wire_str)
                .unwrap_or(ExecutionWorkloadStatus::Indeterminate);
            if status.is_terminal() {
                self.cleanup_terminal_files(remote_id, &mut record);
                atomic_write_json(&record_path, &record, 0o600)?;
                return Ok(());
            }
            let Some(unit) = record
                .get("unit_name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
            else {
                Self::set_status(
                    &mut record,
                    ExecutionWorkloadStatus::Indeterminate,
                    "systemd execution record has no unit name".to_string(),
                );
                record.insert(
                    UNRECOVERABLE_INDETERMINATE_FIELD.to_string(),
                    Value::Bool(true),
                );
                atomic_write_json(&record_path, &record, 0o600)?;
                return Err(ExecutorError::Internal(format!(
                    "cannot safely stop ambiguous systemd execution {remote_id:?}"
                )));
            };
            record.insert("stop_requested".to_string(), Value::Bool(true));
            record.insert(
                "message".to_string(),
                Value::String("systemd stop requested by Eyvan".to_string()),
            );
            record.insert("updated_at".to_string(), Value::String(utcnow_iso()));
            atomic_write_json(&record_path, &record, 0o600)?;
            unit
        };

        let res = self.runner.run(&[
            "systemctl".into(),
            "stop".into(),
            "--no-pager".into(),
            unit_name.clone(),
        ]);

        // Clear any stale unrecoverable flag before re-deriving post-stop status.
        {
            let _lock = FileLock::acquire_exclusive(&self.record_lock_path(remote_id))?;
            if let Some(mut current) = load_json_object(&record_path)? {
                if current.get("status").and_then(Value::as_str)
                    == Some(ExecutionWorkloadStatus::Indeterminate.as_str())
                {
                    current.remove(UNRECOVERABLE_INDETERMINATE_FIELD);
                    atomic_write_json(&record_path, &current, 0o600)?;
                }
            }
        }

        let observed = self.status(remote_id)?;
        let (outcome, _, _) = self.show_unit(&unit_name);
        let runtime_gone = outcome == UnitOutcome::Missing;
        if res.returncode == 0
            && runtime_gone
            && observed.status == ExecutionWorkloadStatus::Indeterminate
        {
            let _lock = FileLock::acquire_exclusive(&self.record_lock_path(remote_id))?;
            if let Some(mut current) = load_json_object(&record_path)? {
                validate_record_fence(remote_id, &current, context, "systemd execution")?;
                Self::set_status(
                    &mut current,
                    ExecutionWorkloadStatus::Stopped,
                    "systemd stop completed before collection".to_string(),
                );
                self.cleanup_terminal_files(remote_id, &mut current);
                atomic_write_json(&record_path, &current, 0o600)?;
            }
            return Ok(());
        }
        if observed.status == ExecutionWorkloadStatus::Indeterminate && !runtime_gone {
            return Err(ExecutorError::Internal(format!(
                "cannot safely verify that systemd execution {remote_id:?} stopped"
            )));
        }
        if res.returncode != 0 && !observed.status.is_terminal() && !runtime_gone {
            return Err(ExecutorError::Internal(format!(
                "systemctl stop failed for {remote_id:?}: {}",
                redact_secret_material(res.stderr.trim())
            )));
        }
        Ok(())
    }

    fn retire_sync(&self, remote_id: &str, context: &MutationModel) -> Result<(), ExecutorError> {
        let record_path = self.record_path(remote_id);
        let incarnation: i64 = {
            let _lock = FileLock::acquire_exclusive(&self.record_lock_path(remote_id))?;
            let Some(mut record) = load_json_object(&record_path)? else {
                return Ok(());
            };
            validate_record_fence(remote_id, &record, context, "systemd execution")?;
            let inc = record
                .get("incarnation")
                .and_then(Value::as_i64)
                .unwrap_or(0);
            let mut retire_keys = record
                .get("retire_keys")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            if let Some(bound_inc) = retire_keys
                .get(&context.idempotency_key)
                .and_then(Value::as_i64)
            {
                if bound_inc != inc {
                    return Ok(());
                }
            }
            retire_keys.insert(context.idempotency_key.clone(), Value::Number(inc.into()));
            record.insert("retire_keys".to_string(), Value::Object(retire_keys));
            atomic_write_json(&record_path, &record, 0o600)?;
            inc
        };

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

        loop {
            let obs = self.status(remote_id)?;
            if obs.status.is_terminal() {
                let _lock = FileLock::acquire_exclusive(&self.record_lock_path(remote_id))?;
                if let Some(mut record) = load_json_object(&record_path)? {
                    validate_record_fence(remote_id, &record, context, "systemd execution")?;
                    if record
                        .get("incarnation")
                        .and_then(Value::as_i64)
                        .unwrap_or(0)
                        != incarnation
                    {
                        return Ok(());
                    }
                    self.cleanup_terminal_files(remote_id, &mut record);
                    record.insert("retired".to_string(), Value::Bool(true));
                    atomic_write_json(&record_path, &record, 0o600)?;
                }
                return Ok(());
            }
            {
                let _retire_lock =
                    FileLock::acquire_exclusive(&self.retire_stop_lock_path(remote_id))?;
                let _ = self.stop_locked(remote_id, context);
            }
            if Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_secs_f64(poll_s));
        }

        let _lock = FileLock::acquire_exclusive(&self.record_lock_path(remote_id))?;
        if let Some(mut record) = load_json_object(&record_path)? {
            if record
                .get("incarnation")
                .and_then(Value::as_i64)
                .unwrap_or(0)
                != incarnation
            {
                return Ok(());
            }
            Self::set_status(
                &mut record,
                ExecutionWorkloadStatus::Indeterminate,
                "systemd retirement timed out; workload ownership is ambiguous".to_string(),
            );
            atomic_write_json(&record_path, &record, 0o600)?;
        }
        Err(ExecutorError::Internal(format!(
            "cannot safely retire systemd execution {remote_id:?} before its timeout"
        )))
    }

    fn submit_sync(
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
                    "native-systemd workloads require a non-empty entrypoint".to_string(),
                )
            })?
            .to_string();
        validate_gang(&spec, "native-systemd")?;
        let spec_env = extract_spec_environment(&spec, "native-systemd", true)?;
        let secret_bearing = spec_env.keys().any(|k| k.starts_with("EYVAN_SECRET_"));
        let durable_env: BTreeMap<String, String> = spec_env
            .iter()
            .filter(|(k, _)| !k.starts_with("EYVAN_SECRET_"))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();

        let remote_id = match spec.get("submission_id") {
            None | Some(Value::Null) => context.idempotency_key.trim().to_string(),
            Some(Value::String(s)) => s.trim().to_string(),
            Some(_) => {
                return Err(ExecutorError::InvalidConfig(
                    "native-systemd submission ID must be a string".to_string(),
                ));
            }
        };
        if remote_id.is_empty() {
            return Err(ExecutorError::InvalidConfig(
                "native-systemd submission ID must be non-empty".to_string(),
            ));
        }

        let metadata = match spec.get("metadata") {
            None | Some(Value::Null) => Map::new(),
            Some(Value::Object(m)) => m.clone(),
            Some(_) => {
                return Err(ExecutorError::InvalidConfig(
                    "native-systemd workload metadata must be a mapping".to_string(),
                ));
            }
        };
        let workload_id = match metadata.get("eyvan_workload_id") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
            Some(_) => {
                return Err(ExecutorError::InvalidConfig(
                    "native-systemd eyvan_workload_id must be a non-empty string".to_string(),
                ));
            }
        };

        let record_path = self.record_path(&remote_id);
        {
            let _lock = FileLock::acquire_exclusive(&self.record_lock_path(&remote_id))?;
            if let Some(existing) = load_json_object(&record_path)? {
                validate_record_fence(&remote_id, &existing, &context, "systemd execution")?;
                if existing.get("retired").and_then(Value::as_bool) != Some(true) {
                    return Ok(remote_id);
                }
            }
        }

        let _wl_lock = if let Some(ref wid) = workload_id {
            let lock = FileLock::acquire_exclusive(&self.workload_fence_lock_path(wid))?;
            self.claim_logical_workload_sync(wid, &remote_id, &context)?;
            Some(lock)
        } else {
            None
        };

        let _retire_lock = FileLock::acquire_exclusive(&self.retire_stop_lock_path(&remote_id))?;
        let _rec_lock = FileLock::acquire_exclusive(&self.record_lock_path(&remote_id))?;

        let existing = load_json_object(&record_path)?;
        if let Some(ref ex) = existing {
            validate_record_fence(&remote_id, ex, &context, "systemd execution")?;
            if ex.get("retired").and_then(Value::as_bool) != Some(true) {
                return Ok(remote_id);
            }
        }

        let next_incarnation = existing
            .as_ref()
            .map(|e| e.get("incarnation").and_then(Value::as_i64).unwrap_or(0) + 1)
            .unwrap_or(0);
        let mut retire_keys = Map::new();
        if let Some(old_keys) = existing
            .as_ref()
            .and_then(|e| e.get("retire_keys"))
            .and_then(Value::as_object)
        {
            for (k, v) in old_keys {
                if k != &context.idempotency_key {
                    if let Some(inc) = v.as_i64() {
                        if inc > next_incarnation - RETIRE_KEY_INCARNATION_WINDOW {
                            retire_keys.insert(k.clone(), Value::Number(inc.into()));
                        }
                    }
                }
            }
        }

        let unit_name = systemd_unit_name(&remote_id)?;
        let boot_id = self.boot_id_reader.read_boot_id();
        let now = utcnow_iso();

        let mut record = Map::new();
        record.insert("remote_id".to_string(), Value::String(remote_id.clone()));
        record.insert("unit_name".to_string(), Value::String(unit_name.clone()));
        record.insert(
            "status".to_string(),
            Value::String(ExecutionWorkloadStatus::Pending.as_str().to_string()),
        );
        record.insert(
            "message".to_string(),
            Value::String("waiting for systemd transient service".to_string()),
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
        record.insert(
            "incarnation".to_string(),
            Value::Number(next_incarnation.into()),
        );
        record.insert("retire_keys".to_string(), Value::Object(retire_keys));
        record.insert("entrypoint".to_string(), Value::String(entrypoint.clone()));
        record.insert(
            "environment".to_string(),
            Value::Object(
                durable_env
                    .iter()
                    .map(|(k, v)| (k.clone(), Value::String(v.clone())))
                    .collect(),
            ),
        );
        record.insert("metadata".to_string(), Value::Object(metadata));
        record.insert("secret_bearing".to_string(), Value::Bool(secret_bearing));
        record.insert(
            "exit_type_cgroup".to_string(),
            Value::Bool(self.use_exit_type_cgroup),
        );
        record.insert(
            "boot_id".to_string(),
            boot_id.map(Value::String).unwrap_or(Value::Null),
        );
        record.insert("stop_requested".to_string(), Value::Bool(false));
        record.insert("reclaim_notified".to_string(), Value::Bool(false));
        record.insert("created_at".to_string(), Value::String(now.clone()));
        record.insert("updated_at".to_string(), Value::String(now));
        record.insert("started_at".to_string(), Value::Null);
        record.insert("finished_at".to_string(), Value::Null);
        atomic_write_json(&record_path, &record, 0o600)?;

        // Prepare EnvironmentFile (merged base_environment below spec_env + notice/receipt paths).
        // Ephemeral 0600 file carries EYVAN_SECRET_* for the running service and is removed on
        // terminal cleanup; the durable JSON record above holds only `durable_env`.
        let mut launch_env = self.base_environment.clone();
        for (k, v) in &spec_env {
            launch_env.insert(k.clone(), v.clone());
        }
        let (notice_path, receipt_path, _) = self.notice_file_paths(&remote_id);
        launch_env
            .entry(RECLAIM_NOTICE_PATH_ENV.to_string())
            .or_insert_with(|| notice_path.to_string_lossy().into_owned());
        launch_env
            .entry(CHECKPOINT_RECEIPT_PATH_ENV.to_string())
            .or_insert_with(|| receipt_path.to_string_lossy().into_owned());
        self.write_env_file(&remote_id, &launch_env)?;

        let rewritten = rewrite_workload_entrypoint(
            &entrypoint,
            self.callable_shim.as_deref(),
            self.python_bin.as_deref(),
        );
        let staged_entrypoint = self.stage_large_setup_if_needed(&remote_id, &rewritten)?;

        let mut args = vec![
            "systemd-run".to_string(),
            "--quiet".to_string(),
            "--no-block".to_string(),
            format!("--unit={unit_name}"),
            format!("--description=Eyvan workload {unit_name}"),
            "--service-type=exec".to_string(),
        ];
        if self.use_exit_type_cgroup {
            args.push("--property=ExitType=cgroup".to_string());
        }
        args.push("--property=RemainAfterExit=yes".to_string());
        args.push("--property=KillMode=control-group".to_string());
        if let Some(grace) = spec
            .get("stop_grace_s")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            args.push(format!("--property=TimeoutStopSec={}", grace as u64));
        }
        args.push("--property=StandardOutput=journal".to_string());
        args.push("--property=StandardError=journal".to_string());
        args.push("--property=LimitMEMLOCK=infinity".to_string());
        args.push("--property=LimitNOFILE=100000".to_string());
        args.push("--property=NoNewPrivileges=yes".to_string());
        args.push(format!(
            "--property=EnvironmentFile={}",
            self.env_file_path(&remote_id).display()
        ));
        if let Some(ref user) = self.workload_user {
            args.push(format!("--property=User={user}"));
        }
        if let Some(ref group) = self.workload_group {
            args.push(format!("--property=Group={group}"));
        }
        if let Some(ref wd) = self.workload_directory {
            args.push(format!("--property=WorkingDirectory={}", wd.display()));
        }
        args.push("/bin/sh".to_string());
        args.push("-c".to_string());
        args.push(escape_systemd_exec_arg(&staged_entrypoint));

        let res = self.runner.run(&args);
        if res.returncode == 0 {
            return Ok(remote_id);
        }

        let (outcome, _, detail) = self.show_unit(&unit_name);
        let launch_detail = if secret_bearing {
            OUTPUT_SUPPRESSED.to_string()
        } else {
            let err_txt = res.stderr.trim();
            if !err_txt.is_empty() {
                redact_secret_material(err_txt)
            } else if !detail.is_empty() {
                detail
            } else {
                "systemd-run failed".to_string()
            }
        };
        match outcome {
            UnitOutcome::Missing => {
                Self::set_status(
                    &mut record,
                    ExecutionWorkloadStatus::Failed,
                    format!("failed to launch systemd service: {launch_detail}"),
                );
                self.cleanup_terminal_files(&remote_id, &mut record);
                atomic_write_json(&record_path, &record, 0o600)?;
                Err(ExecutorError::Internal(format!(
                    "failed to launch systemd execution {remote_id:?}: {launch_detail}"
                )))
            }
            UnitOutcome::Unavailable => {
                Self::set_status(
                    &mut record,
                    ExecutionWorkloadStatus::Indeterminate,
                    format!("cannot determine whether systemd service launched: {launch_detail}"),
                );
                atomic_write_json(&record_path, &record, 0o600)?;
                Err(ExecutorError::Internal(format!(
                    "failed to launch systemd execution {remote_id:?}: {launch_detail}"
                )))
            }
            UnitOutcome::Present => {
                record.insert("updated_at".to_string(), Value::String(utcnow_iso()));
                atomic_write_json(&record_path, &record, 0o600)?;
                Ok(remote_id)
            }
        }
    }

    fn claim_logical_workload_sync(
        &self,
        workload_id: &str,
        remote_id: &str,
        context: &MutationModel,
    ) -> Result<(), ExecutorError> {
        let path = self.workload_fence_path(workload_id);
        let mut predecessor: Option<(u64, String, String)> = None;
        if let Some(current) = load_json_object(&path)? {
            let gen = current
                .get("generation")
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    ExecutorError::StaleMutation(format!(
                        "logical workload {workload_id:?} has an invalid persisted fence"
                    ))
                })?;
            let token = current
                .get("fencing_token")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    ExecutorError::StaleMutation(format!(
                        "logical workload {workload_id:?} has an invalid persisted fence"
                    ))
                })?;
            let owner = current
                .get("remote_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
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
                if owner != remote_id {
                    return Err(ExecutorError::StaleMutation(format!(
                        "submission {remote_id:?} does not own logical workload {workload_id:?} generation {gen}"
                    )));
                }
                return Ok(());
            }
            predecessor = Some((gen, token.to_string(), owner.to_string()));
        }
        if let Some((pred_gen, pred_token, pred_remote)) = &predecessor {
            self.retire_sync(
                pred_remote,
                &MutationModel {
                    idempotency_key: format!("supersede:{workload_id}:{}", context.generation),
                    generation: *pred_gen,
                    fencing_token: pred_token.clone(),
                    correlation_id: None,
                },
            )?;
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
        if let Some((pred_gen, pred_token, pred_remote)) = predecessor {
            fence.insert(
                "predecessor".to_string(),
                json!({
                    "generation": pred_gen,
                    "fencing_token": pred_token,
                    "remote_id": pred_remote,
                }),
            );
        }
        fence.insert("updated_at".to_string(), Value::String(utcnow_iso()));
        atomic_write_json(&path, &fence, 0o600)?;
        Ok(())
    }

    async fn retire_async(
        &self,
        remote_id: String,
        context: MutationModel,
    ) -> Result<(), ExecutorError> {
        let this = self.clone();
        let rid = remote_id.clone();
        let ctx_init = context.clone();
        let incarnation_opt: Option<i64> = tokio::task::spawn_blocking(move || {
            let record_path = this.record_path(&rid);
            let _lock = FileLock::acquire_exclusive(&this.record_lock_path(&rid))?;
            let Some(mut record) = load_json_object(&record_path)? else {
                return Ok::<Option<i64>, ExecutorError>(None);
            };
            validate_record_fence(&rid, &record, &ctx_init, "systemd execution")?;
            let inc = record
                .get("incarnation")
                .and_then(Value::as_i64)
                .unwrap_or(0);
            let mut retire_keys = record
                .get("retire_keys")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            if let Some(bound_inc) = retire_keys
                .get(&ctx_init.idempotency_key)
                .and_then(Value::as_i64)
            {
                if bound_inc != inc {
                    return Ok(None);
                }
            }
            retire_keys.insert(ctx_init.idempotency_key.clone(), Value::Number(inc.into()));
            record.insert("retire_keys".to_string(), Value::Object(retire_keys));
            atomic_write_json(&record_path, &record, 0o600)?;
            Ok(Some(inc))
        })
        .await
        .map_err(|err| ExecutorError::Internal(format!("systemd retire init failed: {err}")))??;

        let Some(incarnation) = incarnation_opt else {
            return Ok(());
        };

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

        loop {
            let this_step = self.clone();
            let rid_step = remote_id.clone();
            let ctx_step = context.clone();
            let done = tokio::task::spawn_blocking(move || {
                let record_path = this_step.record_path(&rid_step);
                let obs = this_step.status(&rid_step)?;
                if obs.status.is_terminal() {
                    let _lock =
                        FileLock::acquire_exclusive(&this_step.record_lock_path(&rid_step))?;
                    if let Some(mut record) = load_json_object(&record_path)? {
                        validate_record_fence(&rid_step, &record, &ctx_step, "systemd execution")?;
                        if record
                            .get("incarnation")
                            .and_then(Value::as_i64)
                            .unwrap_or(0)
                            != incarnation
                        {
                            return Ok::<bool, ExecutorError>(true);
                        }
                        this_step.cleanup_terminal_files(&rid_step, &mut record);
                        record.insert("retired".to_string(), Value::Bool(true));
                        atomic_write_json(&record_path, &record, 0o600)?;
                    }
                    return Ok(true);
                }
                {
                    let _retire_lock =
                        FileLock::acquire_exclusive(&this_step.retire_stop_lock_path(&rid_step))?;
                    let _ = this_step.stop_locked(&rid_step, &ctx_step);
                }
                Ok(false)
            })
            .await
            .map_err(|err| {
                ExecutorError::Internal(format!("systemd retire step failed: {err}"))
            })??;

            if done {
                return Ok(());
            }
            if Instant::now() >= deadline {
                break;
            }
            tokio::time::sleep(Duration::from_secs_f64(poll_s)).await;
        }

        let this_timeout = self.clone();
        let rid_timeout = remote_id.clone();
        tokio::task::spawn_blocking(move || {
            let record_path = this_timeout.record_path(&rid_timeout);
            let _lock = FileLock::acquire_exclusive(&this_timeout.record_lock_path(&rid_timeout))?;
            if let Some(mut record) = load_json_object(&record_path)? {
                if record
                    .get("incarnation")
                    .and_then(Value::as_i64)
                    .unwrap_or(0)
                    != incarnation
                {
                    return Ok::<(), ExecutorError>(());
                }
                Self::set_status(
                    &mut record,
                    ExecutionWorkloadStatus::Indeterminate,
                    "systemd retirement timed out; workload ownership is ambiguous".to_string(),
                );
                atomic_write_json(&record_path, &record, 0o600)?;
            }
            Err(ExecutorError::Internal(format!(
                "cannot safely retire systemd execution {rid_timeout:?} before its timeout"
            )))
        })
        .await
        .map_err(|err| ExecutorError::Internal(format!("systemd retire finalize failed: {err}")))?
    }

    fn checkpoint_sync(
        &self,
        remote_id: &str,
        hook: &str,
        output_uri: Option<&str>,
        context: MutationModel,
    ) -> Result<String, ExecutorError> {
        if hook.trim().is_empty() {
            return Err(ExecutorError::InvalidConfig(
                "native-systemd checkpoint hook must be non-empty".to_string(),
            ));
        }
        let source = {
            let _lock = FileLock::acquire_exclusive(&self.record_lock_path(remote_id))?;
            let Some(src) = load_json_object(&self.record_path(remote_id))? else {
                return Err(ExecutorError::Internal(format!(
                    "systemd execution {remote_id:?} is absent"
                )));
            };
            validate_record_fence(remote_id, &src, &context, "systemd execution")?;
            if src.get("status").and_then(Value::as_str)
                == Some(ExecutionWorkloadStatus::Indeterminate.as_str())
            {
                return Err(ExecutorError::Internal(format!(
                    "cannot checkpoint ambiguous systemd execution {remote_id:?}"
                )));
            }
            src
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
        let mut env = without_distributed_topology_overrides(&source_env);
        for (k, v) in &source_env {
            if k == "EYVAN_HOST_REGION" || k.starts_with("EYVAN_CROSS_REGION_") {
                env.insert(k.clone(), v.clone());
            }
        }
        let rank = checkpoint_rank(&source_env);
        if let Some(r) = rank {
            env.insert("EYVAN_CHECKPOINT_RANK".to_string(), r.to_string());
        }
        env.insert("EYVAN_SOURCE_JOB_ID".to_string(), remote_id.to_string());
        env.insert(
            "EYVAN_CHECKPOINT_URI".to_string(),
            rank_checkpoint_uri(output_uri, rank),
        );
        env.insert(
            "EYVAN_CHECKPOINT_BASE_URI".to_string(),
            output_uri.unwrap_or("").to_string(),
        );
        env.insert(
            "EYVAN_PROFILE_URI".to_string(),
            rank_profile_uri(output_uri, rank),
        );
        let mut spec = Map::new();
        spec.insert("entrypoint".to_string(), Value::String(hook.to_string()));
        spec.insert(
            "submission_id".to_string(),
            Value::String(context.idempotency_key.clone()),
        );
        spec.insert(
            "environment".to_string(),
            Value::Object(
                env.into_iter()
                    .map(|(k, v)| (k, Value::String(v)))
                    .collect(),
            ),
        );
        spec.insert(
            "gang".to_string(),
            json!({"replicas": 1, "per_replica": {"cpu": 1}}),
        );
        spec.insert(
            "metadata".to_string(),
            json!({"eyvan_operation": "checkpoint", "eyvan_source_job_id": remote_id}),
        );
        self.submit_sync(spec, context)
    }

    fn exec_in_workload_sync(
        &self,
        remote_id: &str,
        command: Vec<String>,
        timeout_s: f64,
    ) -> Result<Value, ExecutorError> {
        if command.is_empty() {
            return Err(ExecutorError::InvalidConfig(
                "exec requires a command".to_string(),
            ));
        }
        let source = {
            let _lock = FileLock::acquire_exclusive(&self.record_lock_path(remote_id))?;
            load_json_object(&self.record_path(remote_id))?
        };
        let Some(source) = source else {
            return Err(ExecutorError::Internal(format!(
                "systemd execution {remote_id:?} is absent"
            )));
        };
        let unit_name = source.get("unit_name").and_then(Value::as_str);
        if record_secret_bearing(&source) {
            return Ok(json!({
                "remote_id": remote_id,
                "unit_name": unit_name,
                "command": [],
                "exit_code": Value::Null,
                "stdout": "",
                "stderr": "",
                "output_suppressed": true,
            }));
        }
        let source_env: BTreeMap<String, String> = source
            .get("environment")
            .and_then(Value::as_object)
            .map(|m| {
                m.iter()
                    .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                    .collect()
            })
            .unwrap_or_default();
        let mut env = without_distributed_topology_overrides(&source_env);
        for (k, v) in &source_env {
            if k == "EYVAN_HOST_REGION" || k.starts_with("EYVAN_CROSS_REGION_") {
                env.insert(k.clone(), v.clone());
            }
        }
        env.insert("EYVAN_SOURCE_JOB_ID".to_string(), remote_id.to_string());
        if let Some(cg) = source
            .get("control_group")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            env.insert("EYVAN_SOURCE_CONTROL_GROUP".to_string(), cg.to_string());
        }

        let bounded_timeout_s = timeout_s.clamp(0.1, 600.0);
        let mut invocation = vec![
            "systemd-run".to_string(),
            "--quiet".to_string(),
            "--pipe".to_string(),
            "--collect".to_string(),
            "--wait".to_string(),
            format!(
                "--property=RuntimeMaxSec={}",
                (bounded_timeout_s as u64).max(1)
            ),
        ];
        for (k, v) in &env {
            invocation.push(format!("--setenv={k}={v}"));
        }
        invocation.push("--".to_string());
        for part in &command {
            invocation.push(escape_systemd_exec_arg(part));
        }
        let res = self.runner.run_with_timeout(
            &invocation,
            Duration::from_secs_f64(bounded_timeout_s + 15.0),
        );
        Ok(json!({
            "remote_id": remote_id,
            "unit_name": unit_name,
            "command": command,
            "exit_code": res.returncode,
            "stdout": redact_secret_material(&res.stdout),
            "stderr": redact_secret_material(&res.stderr),
        }))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnitOutcome {
    Present,
    Missing,
    Unavailable,
}

fn checkpoint_rank(env: &BTreeMap<String, String>) -> Option<u64> {
    for key in ["EYVAN_DISTRIBUTED_PROCESS_ID", "JAX_PROCESS_ID"] {
        if let Some(raw) = env.get(key) {
            if let Ok(rank) = raw.trim().parse::<u64>() {
                return Some(rank);
            }
        }
    }
    None
}

fn rank_checkpoint_uri(output_uri: Option<&str>, rank: Option<u64>) -> String {
    let Some(uri) = output_uri.filter(|s| !s.is_empty()) else {
        return String::new();
    };
    match rank {
        Some(r) => format!("{}/rank-{r}", uri.trim_end_matches('/')),
        None => uri.to_string(),
    }
}

fn rank_profile_uri(output_uri: Option<&str>, rank: Option<u64>) -> String {
    let Some(uri) = output_uri.filter(|s| !s.is_empty()) else {
        return String::new();
    };
    let base = format!("{}/profiles", uri.trim_end_matches('/'));
    match rank {
        Some(r) => format!("{base}/rank-{r}"),
        None => base,
    }
}

fn parse_optional_i64(value: Option<&String>) -> Option<i64> {
    value.and_then(|s| s.trim().parse::<i64>().ok())
}

impl ExecutionBackend for SystemdTransientServiceExecutor {
    fn submit<'a>(
        &'a self,
        spec: Map<String, Value>,
        context: MutationModel,
    ) -> BoxFuture<'a, Result<String, ExecutorError>> {
        let this = self.clone();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || this.submit_sync(spec, context))
                .await
                .map_err(|err| {
                    ExecutorError::Internal(format!("systemd submit task failed: {err}"))
                })?
        })
    }

    fn status(&self, remote_id: &str) -> Result<ExecutionWorkloadObservation, ExecutorError> {
        let record_path = self.record_path(remote_id);
        let _lock = FileLock::acquire_exclusive(&self.record_lock_path(remote_id))?;
        let Some(mut record) = load_json_object(&record_path)? else {
            return Ok(ExecutionWorkloadObservation {
                remote_id: remote_id.to_string(),
                status: ExecutionWorkloadStatus::NotFound,
                message: "systemd execution is absent".to_string(),
            });
        };

        let suppress = record_secret_bearing(&record);
        let persisted_status = record
            .get("status")
            .and_then(Value::as_str)
            .and_then(ExecutionWorkloadStatus::from_wire_str);
        let Some(current_status) = persisted_status else {
            let msg = if suppress {
                OUTPUT_SUPPRESSED.to_string()
            } else {
                "invalid durable record: missing or unsupported status".to_string()
            };
            Self::set_status(
                &mut record,
                ExecutionWorkloadStatus::Indeterminate,
                msg.clone(),
            );
            atomic_write_json(&record_path, &record, 0o600)?;
            return Ok(ExecutionWorkloadObservation {
                remote_id: remote_id.to_string(),
                status: ExecutionWorkloadStatus::Indeterminate,
                message: msg,
            });
        };
        let current_msg = secret_safe_message(
            record.get("message").and_then(Value::as_str).unwrap_or(""),
            suppress,
        );
        if current_status.is_terminal() {
            self.cleanup_terminal_files(remote_id, &mut record);
            atomic_write_json(&record_path, &record, 0o600)?;
            return Ok(ExecutionWorkloadObservation {
                remote_id: remote_id.to_string(),
                status: current_status,
                message: current_msg,
            });
        }
        let unrecoverable = record
            .get(UNRECOVERABLE_INDETERMINATE_FIELD)
            .and_then(Value::as_bool)
            == Some(true);
        if current_status == ExecutionWorkloadStatus::Indeterminate && unrecoverable {
            return Ok(ExecutionWorkloadObservation {
                remote_id: remote_id.to_string(),
                status: current_status,
                message: current_msg,
            });
        }

        // Boot ID change proves transient systemd service was lost on reboot.
        if let Some(recorded_boot) = record
            .get("boot_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            if let Some(current_boot) = self.boot_id_reader.read_boot_id() {
                if current_boot != recorded_boot {
                    let msg =
                        "host boot ID changed; transient systemd service was lost".to_string();
                    Self::set_status(&mut record, ExecutionWorkloadStatus::Lost, msg.clone());
                    self.cleanup_terminal_files(remote_id, &mut record);
                    atomic_write_json(&record_path, &record, 0o600)?;
                    return Ok(ExecutionWorkloadObservation {
                        remote_id: remote_id.to_string(),
                        status: ExecutionWorkloadStatus::Lost,
                        message: msg,
                    });
                }
            }
        }

        let Some(unit_name) = record
            .get("unit_name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
        else {
            let msg = "systemd execution record has no unit name".to_string();
            Self::set_status(
                &mut record,
                ExecutionWorkloadStatus::Indeterminate,
                msg.clone(),
            );
            record.insert(
                UNRECOVERABLE_INDETERMINATE_FIELD.to_string(),
                Value::Bool(true),
            );
            atomic_write_json(&record_path, &record, 0o600)?;
            return Ok(ExecutionWorkloadObservation {
                remote_id: remote_id.to_string(),
                status: ExecutionWorkloadStatus::Indeterminate,
                message: msg,
            });
        };

        let (outcome, props, detail) = self.show_unit(&unit_name);
        match outcome {
            UnitOutcome::Missing => {
                let msg =
                    "systemd service disappeared before a terminal state was recorded".to_string();
                Self::set_status(
                    &mut record,
                    ExecutionWorkloadStatus::Indeterminate,
                    msg.clone(),
                );
                record.insert(
                    UNRECOVERABLE_INDETERMINATE_FIELD.to_string(),
                    Value::Bool(true),
                );
                let _ = fs::remove_file(self.env_file_path(remote_id));
                let (setup_path, _) = self.setup_file_path(remote_id);
                let _ = fs::remove_file(setup_path);
                atomic_write_json(&record_path, &record, 0o600)?;
                Ok(ExecutionWorkloadObservation {
                    remote_id: remote_id.to_string(),
                    status: ExecutionWorkloadStatus::Indeterminate,
                    message: secret_safe_message(&msg, suppress),
                })
            }
            UnitOutcome::Unavailable => {
                let msg = if suppress {
                    OUTPUT_SUPPRESSED.to_string()
                } else {
                    format!(
                        "cannot observe systemd service: {}",
                        redact_secret_material(&detail)
                    )
                };
                Self::set_status(
                    &mut record,
                    ExecutionWorkloadStatus::Indeterminate,
                    msg.clone(),
                );
                atomic_write_json(&record_path, &record, 0o600)?;
                Ok(ExecutionWorkloadObservation {
                    remote_id: remote_id.to_string(),
                    status: ExecutionWorkloadStatus::Indeterminate,
                    message: msg,
                })
            }
            UnitOutcome::Present => {
                let props = props.unwrap_or_default();
                let (new_status, raw_msg) = self.status_from_properties(&record, &props);
                let msg = secret_safe_message(&raw_msg, suppress);
                Self::set_status(&mut record, new_status, msg.clone());
                if new_status.is_terminal()
                    && record.get("checkpoint_uri").is_none_or(Value::is_null)
                {
                    let (_, receipt_path, _) = self.notice_file_paths(remote_id);
                    if let Some(uri) = read_checkpoint_receipt_uri(&receipt_path) {
                        record.insert("checkpoint_uri".to_string(), Value::String(uri));
                    }
                }
                if new_status == ExecutionWorkloadStatus::Running || new_status.is_terminal() {
                    let _ = fs::remove_file(self.env_file_path(remote_id));
                }
                self.cleanup_terminal_files(remote_id, &mut record);
                atomic_write_json(&record_path, &record, 0o600)?;
                Ok(ExecutionWorkloadObservation {
                    remote_id: remote_id.to_string(),
                    status: new_status,
                    message: msg,
                })
            }
        }
    }

    fn stop<'a>(
        &'a self,
        remote_id: &'a str,
        context: MutationModel,
    ) -> BoxFuture<'a, Result<(), ExecutorError>> {
        let this = self.clone();
        let rid = remote_id.to_string();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                let _retire_lock = FileLock::acquire_exclusive(&this.retire_stop_lock_path(&rid))?;
                this.stop_locked(&rid, &context)
            })
            .await
            .map_err(|err| ExecutorError::Internal(format!("systemd stop task failed: {err}")))?
        })
    }

    fn retire<'a>(
        &'a self,
        remote_id: &'a str,
        context: MutationModel,
    ) -> BoxFuture<'a, Result<(), ExecutorError>> {
        let this = self.clone();
        let rid = remote_id.to_string();
        Box::pin(async move { this.retire_async(rid, context).await })
    }

    fn checkpoint<'a>(
        &'a self,
        remote_id: &'a str,
        hook: &'a str,
        output_uri: Option<&'a str>,
        context: MutationModel,
    ) -> BoxFuture<'a, Result<String, ExecutorError>> {
        let this = self.clone();
        let rid = remote_id.to_string();
        let hook_s = hook.to_string();
        let out_uri = output_uri.map(str::to_string);
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                this.checkpoint_sync(&rid, &hook_s, out_uri.as_deref(), context)
            })
            .await
            .map_err(|err| {
                ExecutorError::Internal(format!("systemd checkpoint task failed: {err}"))
            })?
        })
    }

    fn notify_reclaim(
        &self,
        remote_id: &str,
        notice: Map<String, Value>,
        grace_s: u32,
        context: MutationModel,
    ) -> Result<(), ExecutorError> {
        let record_path = self.record_path(remote_id);
        let (notice_path, _, notice_mode) = self.notice_file_paths(remote_id);
        let unit_name = {
            let _lock = FileLock::acquire_exclusive(&self.record_lock_path(remote_id))?;
            let Some(mut record) = load_json_object(&record_path)? else {
                return Ok(());
            };
            validate_record_fence(remote_id, &record, &context, "systemd execution")?;
            let status = record
                .get("status")
                .and_then(Value::as_str)
                .and_then(ExecutionWorkloadStatus::from_wire_str);
            if status.is_some_and(ExecutionWorkloadStatus::is_terminal) {
                return Ok(());
            }
            let Some(unit) = record
                .get("unit_name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
            else {
                return Ok(());
            };
            atomic_write_json(&notice_path, &notice, notice_mode)?;
            record.insert("reclaim_notified".to_string(), Value::Bool(true));
            record.insert(
                "stop_grace_s".to_string(),
                Value::Number(grace_s.max(1).into()),
            );
            record.insert(
                "message".to_string(),
                Value::String("systemd graceful reclaim notice delivered".to_string()),
            );
            record.insert("updated_at".to_string(), Value::String(utcnow_iso()));
            atomic_write_json(&record_path, &record, 0o600)?;
            unit
        };
        let _ = self.runner.run(&[
            "systemctl".into(),
            "kill".into(),
            "--signal=SIGUSR1".into(),
            "--kill-who=all".into(),
            unit_name,
        ]);
        Ok(())
    }

    fn read_checkpoint_uri(&self, remote_id: &str) -> Option<String> {
        if let Ok(Some(record)) = load_json_object(&self.record_path(remote_id)) {
            if let Some(stored) = record.get("checkpoint_uri").and_then(Value::as_str) {
                let trimmed = stored.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
        let (_, receipt_path, _) = self.notice_file_paths(remote_id);
        read_checkpoint_receipt_uri(&receipt_path)
    }

    fn logs(&self, remote_id: &str) -> Result<String, ExecutorError> {
        let unit_name = {
            let _lock = FileLock::acquire_exclusive(&self.record_lock_path(remote_id))?;
            let Some(record) = load_json_object(&self.record_path(remote_id))? else {
                return Ok(String::new());
            };
            if record_secret_bearing(&record) {
                return Ok(String::new());
            }
            let Some(unit) = record
                .get("unit_name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
            else {
                return Ok(String::new());
            };
            unit
        };
        let res = self.runner.run(&[
            "journalctl".into(),
            "--no-pager".into(),
            "--output=cat".into(),
            format!("--unit={unit_name}"),
        ]);
        if res.returncode != 0 {
            let detail = redact_secret_material(res.stderr.trim());
            let suffix = if detail.is_empty() {
                "journalctl failed".to_string()
            } else {
                detail
            };
            return Err(ExecutorError::LogsUnavailable(format!(
                "cannot read systemd journal for unit {unit_name:?}: {suffix}"
            )));
        }
        Ok(redact_secret_material(&res.stdout))
    }

    fn log_page(
        &self,
        remote_id: &str,
        after: &str,
        limit: usize,
    ) -> Result<LogPage, ExecutorError> {
        let unit_name = {
            let _lock = FileLock::acquire_exclusive(&self.record_lock_path(remote_id))?;
            let Some(record) = load_json_object(&self.record_path(remote_id))? else {
                return Ok(LogPage::unavailable("no durable execution record"));
            };
            if record_secret_bearing(&record) {
                return Ok(LogPage::unavailable(OUTPUT_SUPPRESSED));
            }
            let Some(unit) = record
                .get("unit_name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
            else {
                return Ok(LogPage::unavailable("execution record has no unit"));
            };
            unit
        };

        let max_lines = limit.max(1);
        let mut args = vec![
            "journalctl".to_string(),
            "--no-pager".to_string(),
            "--output=json".to_string(),
            "--all".to_string(),
            format!("--unit={unit_name}"),
            format!("--lines={max_lines}"),
        ];
        if !after.is_empty() {
            args.push(format!("--after-cursor={after}"));
            args.push("--lines=all".to_string());
        }
        let res = if after.is_empty() {
            self.runner.run(&args)
        } else {
            self.runner
                .run_journal_page(&args, max_lines, MAX_SYSTEMD_OUTPUT_BYTES)
        };
        if res.returncode != 0 {
            let detail = redact_secret_material(res.stderr.trim());
            return Ok(LogPage::unavailable(if detail.is_empty() {
                "journalctl failed".to_string()
            } else {
                detail
            }));
        }
        let bounded: String = res
            .stdout
            .lines()
            .take(max_lines)
            .collect::<Vec<_>>()
            .join("\n");
        let redacted = redact_secret_material(&bounded);
        if let Some(ref host_override) = self.local_host_override {
            let opt = if host_override.is_empty() {
                None
            } else {
                Some(host_override.as_str())
            };
            Ok(parse_journal_json_with_host(&redacted, 0, opt))
        } else {
            Ok(parse_journal_json(&redacted, 0))
        }
    }

    fn process_status(&self, remote_id: &str) -> Result<Value, ExecutorError> {
        let record = {
            let _lock = FileLock::acquire_exclusive(&self.record_lock_path(remote_id))?;
            load_json_object(&self.record_path(remote_id))?
        };
        let Some(record) = record else {
            return Ok(json!({
                "remote_id": remote_id,
                "observed": false,
                "detail": "no durable execution record",
            }));
        };
        if record_secret_bearing(&record) {
            return Ok(json!({
                "remote_id": remote_id,
                "observed": false,
                "detail": OUTPUT_SUPPRESSED,
                "output_suppressed": true,
            }));
        }
        let Some(unit_name) = record
            .get("unit_name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            return Ok(json!({
                "remote_id": remote_id,
                "observed": false,
                "detail": "execution record has no unit",
            }));
        };
        let (outcome, props, detail) = self.show_unit(unit_name);
        if outcome != UnitOutcome::Present {
            let label = match outcome {
                UnitOutcome::Missing => "missing",
                UnitOutcome::Unavailable => "unavailable",
                UnitOutcome::Present => "present",
            };
            return Ok(json!({
                "remote_id": remote_id,
                "unit_name": unit_name,
                "observed": false,
                "detail": if detail.is_empty() { format!("systemd unit is {label}") } else { detail },
            }));
        }
        let props = props.unwrap_or_default();
        let control_group = props.get("ControlGroup").cloned().unwrap_or_default();
        let pids = if control_group.is_empty() {
            None
        } else {
            self.cgroup_pids_reader.read_cgroup_pids(&control_group)
        };
        let process_count = pids.as_ref().map(Vec::len);
        Ok(json!({
            "remote_id": remote_id,
            "unit_name": unit_name,
            "observed": true,
            "active_state": props.get("ActiveState").cloned().unwrap_or_default(),
            "sub_state": props.get("SubState").cloned().unwrap_or_default(),
            "result": props.get("Result").cloned().unwrap_or_default(),
            "main_pid": parse_optional_i64(props.get("MainPID")),
            "exec_main_status": parse_optional_i64(props.get("ExecMainStatus")),
            "control_group": control_group,
            "pids": pids,
            "process_count": process_count,
            "detail": redact_secret_material(&detail),
        }))
    }

    fn exec_in_workload<'a>(
        &'a self,
        remote_id: &'a str,
        command: Vec<String>,
        timeout_s: f64,
    ) -> BoxFuture<'a, Result<Value, ExecutorError>> {
        let this = self.clone();
        let rid = remote_id.to_string();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                this.exec_in_workload_sync(&rid, command, timeout_s)
            })
            .await
            .map_err(|err| ExecutorError::Internal(format!("systemd exec task failed: {err}")))?
        })
    }

    fn shutdown<'a>(&'a self) -> BoxFuture<'a, ()> {
        Box::pin(async {})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::random_token_hex;
    use std::collections::HashMap;
    use std::sync::Mutex;

    struct FakeSystemd {
        units: Mutex<HashMap<String, BTreeMap<String, String>>>,
        journal_json: Mutex<HashMap<String, Vec<String>>>,
        journal_cat: Mutex<HashMap<String, String>>,
        fail_journal: Mutex<bool>,
        commands: Mutex<Vec<Vec<String>>>,
    }

    impl FakeSystemd {
        fn new() -> Self {
            Self {
                units: Mutex::new(HashMap::new()),
                journal_json: Mutex::new(HashMap::new()),
                journal_cat: Mutex::new(HashMap::new()),
                fail_journal: Mutex::new(false),
                commands: Mutex::new(Vec::new()),
            }
        }
    }

    impl SystemdCommandRunner for FakeSystemd {
        fn run(&self, args: &[String]) -> SystemdCommandResult {
            self.commands.lock().unwrap().push(args.to_vec());
            match args.first().map(String::as_str) {
                Some("systemd-run") => {
                    if args.iter().any(|a| a == "--wait") {
                        return SystemdCommandResult {
                            returncode: 0,
                            stdout: "exec-ok\n".to_string(),
                            stderr: String::new(),
                        };
                    }
                    if let Some(unit) = args.iter().find_map(|a| a.strip_prefix("--unit=")) {
                        let mut props = BTreeMap::new();
                        props.insert("LoadState".into(), "loaded".into());
                        props.insert("ActiveState".into(), "active".into());
                        props.insert("SubState".into(), "running".into());
                        props.insert("Result".into(), "success".into());
                        props.insert("ExecMainCode".into(), "0".into());
                        props.insert("ExecMainStatus".into(), "0".into());
                        props.insert("ControlGroup".into(), "/eyvan.slice/job".into());
                        props.insert("MainPID".into(), "4242".into());
                        self.units.lock().unwrap().insert(unit.to_string(), props);
                    }
                    SystemdCommandResult::default()
                }
                Some("systemctl") => match args.get(1).map(String::as_str) {
                    Some("show") => {
                        let unit = args.last().unwrap();
                        if let Some(props) = self.units.lock().unwrap().get(unit) {
                            let stdout = props
                                .iter()
                                .map(|(k, v)| format!("{k}={v}"))
                                .collect::<Vec<_>>()
                                .join("\n");
                            SystemdCommandResult {
                                returncode: 0,
                                stdout,
                                stderr: String::new(),
                            }
                        } else {
                            SystemdCommandResult {
                                returncode: 4,
                                stdout: "LoadState=not-found\n".to_string(),
                                stderr: "Unit not found".to_string(),
                            }
                        }
                    }
                    Some("stop") => {
                        let unit = args.last().unwrap();
                        if let Some(props) = self.units.lock().unwrap().get_mut(unit) {
                            props.insert("ActiveState".into(), "inactive".into());
                            props.insert("SubState".into(), "dead".into());
                        }
                        SystemdCommandResult::default()
                    }
                    Some("reset-failed") | Some("kill") => SystemdCommandResult::default(),
                    _ => SystemdCommandResult::default(),
                },
                Some("journalctl") => {
                    if *self.fail_journal.lock().unwrap() {
                        return SystemdCommandResult {
                            returncode: 1,
                            stdout: String::new(),
                            stderr: "journal daemon offline".to_string(),
                        };
                    }
                    let unit = args
                        .iter()
                        .find_map(|a| a.strip_prefix("--unit="))
                        .unwrap_or("");
                    if args.iter().any(|a| a == "--output=json") {
                        let after = args.iter().find_map(|a| a.strip_prefix("--after-cursor="));
                        let lines = self
                            .journal_json
                            .lock()
                            .unwrap()
                            .get(unit)
                            .cloned()
                            .unwrap_or_default();
                        let start = if let Some(cur) = after {
                            lines
                                .iter()
                                .position(|l| l.contains(&format!("\"__CURSOR\":\"{cur}\"")))
                                .map(|i| i + 1)
                                .unwrap_or(0)
                        } else {
                            0
                        };
                        SystemdCommandResult {
                            returncode: 0,
                            stdout: lines[start..].join("\n"),
                            stderr: String::new(),
                        }
                    } else {
                        let body = self
                            .journal_cat
                            .lock()
                            .unwrap()
                            .get(unit)
                            .cloned()
                            .unwrap_or_default();
                        SystemdCommandResult {
                            returncode: 0,
                            stdout: body,
                            stderr: String::new(),
                        }
                    }
                }
                _ => SystemdCommandResult {
                    returncode: 127,
                    stdout: String::new(),
                    stderr: "unknown cmd".to_string(),
                },
            }
        }
    }

    struct StaticBootId(Mutex<String>);
    impl BootIdReader for StaticBootId {
        fn read_boot_id(&self) -> Option<String> {
            Some(self.0.lock().unwrap().clone())
        }
    }

    struct StaticCgroupPids(Mutex<Option<Vec<i64>>>);
    impl CgroupPidsReader for StaticCgroupPids {
        fn read_cgroup_pids(&self, _cg: &str) -> Option<Vec<i64>> {
            self.0.lock().unwrap().clone()
        }
    }

    #[tokio::test]
    async fn systemd_executor_full_lifecycle_journal_pagination_cgroup_and_boot_loss() {
        let tmp = std::env::temp_dir().join(format!("eyvan-systemd-test-{}", random_token_hex(6)));
        fs::create_dir_all(&tmp).unwrap();

        let fake = Arc::new(FakeSystemd::new());
        let boot = Arc::new(StaticBootId(Mutex::new("boot-1".to_string())));
        let pids = Arc::new(StaticCgroupPids(Mutex::new(Some(vec![4242, 4243]))));

        let exec = SystemdTransientServiceExecutor::with_seams(
            SystemdConfig {
                state_dir: tmp.clone(),
                use_exit_type_cgroup: false,
                workload_user: None,
                workload_group: None,
                workload_directory: None,
                base_environment: BTreeMap::new(),
                callable_shim: None,
                python_bin: None,
                local_host_override: Some(String::new()),
            },
            fake.clone(),
            boot.clone(),
            pids.clone(),
        )
        .unwrap();

        let spec = json!({
            "entrypoint": "python train.py --lr $LR",
            "submission_id": "sd-job-1",
            "environment": {"LR": "1e-4", "JAX_COORDINATOR_ADDRESS": "192.0.2.10:12345"},
            "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
            "metadata": {"eyvan_workload_id": "sd-job-1"},
        })
        .as_object()
        .unwrap()
        .clone();
        let ctx = MutationModel {
            idempotency_key: "sd-k1".to_string(),
            generation: 1,
            fencing_token: "tok-1".to_string(),
            correlation_id: None,
        };

        let remote_id = exec.submit(spec, ctx.clone()).await.unwrap();
        assert_eq!(remote_id, "sd-job-1");
        let unit = systemd_unit_name(&remote_id).unwrap();

        // Verify `$LR` was escaped to `$$LR` in systemd-run argv
        let launch_cmd = fake.commands.lock().unwrap()[0].clone();
        assert_eq!(launch_cmd.last().unwrap(), "python train.py --lr $$LR");

        // Status RUNNING + process_status reports cgroup PIDs
        assert_eq!(
            exec.status(&remote_id).unwrap().status,
            ExecutionWorkloadStatus::Running
        );
        let ps = exec.process_status(&remote_id).unwrap();
        assert_eq!(ps["observed"], json!(true));
        assert_eq!(ps["main_pid"], json!(4242));
        assert_eq!(ps["pids"], json!([4242, 4243]));
        assert_eq!(ps["process_count"], json!(2));

        // Unreadable cgroup keeps pids=null (never [])
        *pids.0.lock().unwrap() = None;
        let ps_unreadable = exec.process_status(&remote_id).unwrap();
        assert_eq!(ps_unreadable["pids"], Value::Null);
        assert_eq!(ps_unreadable["process_count"], Value::Null);

        // Structured journalctl -o json pagination with cursor resume
        fake.journal_json.lock().unwrap().insert(
            unit.clone(),
            vec![
                r#"{"MESSAGE":"step 1","PRIORITY":"6","__CURSOR":"cur-1","__REALTIME_TIMESTAMP":"1700000001000000","_PID":"4242","_HOSTNAME":"tpu-vm-0"}"#.into(),
                r#"{"MESSAGE":"warn 2","PRIORITY":"4","__CURSOR":"cur-2","__REALTIME_TIMESTAMP":"1700000002000000","_PID":"4242","_HOSTNAME":"tpu-vm-0"}"#.into(),
            ],
        );
        let page1 = exec.log_page(&remote_id, "", 1).unwrap();
        assert_eq!(page1.records.len(), 1);
        assert_eq!(page1.records[0].message, "step 1");
        assert_eq!(
            page1.records[0].stream,
            crate::log_records::LogStream::Stdout
        );
        assert_eq!(page1.next_cursor, "cur-1");

        let page2 = exec.log_page(&remote_id, &page1.next_cursor, 5).unwrap();
        assert_eq!(page2.records.len(), 1);
        assert_eq!(page2.records[0].message, "warn 2");
        assert_eq!(
            page2.records[0].stream,
            crate::log_records::LogStream::Stderr
        );

        // Journal transport failure surfaces as typed LogsUnavailable (HTTP 503)
        *fake.fail_journal.lock().unwrap() = true;
        assert!(matches!(
            exec.logs(&remote_id),
            Err(ExecutorError::LogsUnavailable(_))
        ));
        *fake.fail_journal.lock().unwrap() = false;

        // Diagnostic exec invokes systemd-run --wait without JAX_COORDINATOR_ADDRESS
        let ex = exec
            .exec_in_workload(&remote_id, vec!["ps".into(), "-ef".into()], 15.0)
            .await
            .unwrap();
        assert_eq!(ex["exit_code"], json!(0));
        assert_eq!(ex["stdout"], json!("exec-ok\n"));
        let exec_cmd = fake.commands.lock().unwrap().last().unwrap().clone();
        assert!(!exec_cmd
            .iter()
            .any(|a| a.contains("JAX_COORDINATOR_ADDRESS")));
        assert!(exec_cmd
            .iter()
            .any(|a| a == "--setenv=EYVAN_SOURCE_JOB_ID=sd-job-1"));

        // Reclaim notice writes file + sends SIGUSR1
        let mut notice = Map::new();
        notice.insert("reason".into(), json!("spot preempt"));
        exec.notify_reclaim(&remote_id, notice, 30, ctx.clone())
            .unwrap();
        assert!(fake
            .commands
            .lock()
            .unwrap()
            .last()
            .unwrap()
            .contains(&"--signal=SIGUSR1".to_string()));

        // Stop & verify STOPPED
        exec.stop(&remote_id, ctx).await.unwrap();
        assert_eq!(
            exec.status(&remote_id).unwrap().status,
            ExecutionWorkloadStatus::Stopped
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn systemd_executor_handles_boot_loss_setup_staging_secret_suppression_exit_95_and_stale_fence(
    ) {
        let tmp =
            std::env::temp_dir().join(format!("eyvan-systemd-edge-test-{}", random_token_hex(6)));
        fs::create_dir_all(&tmp).unwrap();

        let fake = Arc::new(FakeSystemd::new());
        let boot = Arc::new(StaticBootId(Mutex::new("boot-a".to_string())));
        let pids = Arc::new(StaticCgroupPids(Mutex::new(Some(vec![100]))));

        let exec = SystemdTransientServiceExecutor::with_seams(
            SystemdConfig {
                state_dir: tmp.clone(),
                use_exit_type_cgroup: false,
                workload_user: None,
                workload_group: None,
                workload_directory: None,
                base_environment: BTreeMap::new(),
                callable_shim: None,
                python_bin: None,
                local_host_override: Some(String::new()),
            },
            fake.clone(),
            boot.clone(),
            pids.clone(),
        )
        .unwrap();

        // 1) Setup staging when `dependency_entry --setup` contains `%` + secret-bearing suppression
        let secret_spec = json!({
            "entrypoint": "python -m eyvan.worker.runtime.dependency_entry --setup '{\"pct\": \"100%\"}' -- echo ok",
            "submission_id": "sd-secret-1",
            "environment": {
                "NORMAL_VAR": "ok",
                "EYVAN_SECRET_API_KEY": "eyvs1.supersecret.value123"
            },
            "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
            "metadata": {"eyvan_workload_id": "sd-secret-1"},
        })
        .as_object()
        .unwrap()
        .clone();
        let ctx1 = MutationModel {
            idempotency_key: "k-s1".to_string(),
            generation: 2,
            fencing_token: "tok-2".to_string(),
            correlation_id: None,
        };
        let rid = exec.submit(secret_spec, ctx1.clone()).await.unwrap();
        let unit = systemd_unit_name(&rid).unwrap();

        // `--setup` containing `%` must be staged into `--setup-file`
        let launch_cmd = fake.commands.lock().unwrap().last().unwrap().clone();
        assert!(
            launch_cmd.last().unwrap().contains("--setup-file"),
            "expected --setup-file staging in: {:?}",
            launch_cmd.last()
        );

        // Durable record must NOT contain EYVAN_SECRET_API_KEY, while ephemeral env file MUST
        let durable_record_text = fs::read_to_string(exec.record_path(&rid)).unwrap();
        assert!(!durable_record_text.contains("supersecret"));
        let env_file_text = fs::read_to_string(exec.env_file_path(&rid)).unwrap();
        assert!(env_file_text.contains("EYVAN_SECRET_API_KEY"));

        // Secret-bearing workload returns empty logs() and unavailable suppressed log_page()
        fake.journal_cat
            .lock()
            .unwrap()
            .insert(unit.clone(), "leaked eyvs1.supersecret.value123".into());
        assert_eq!(exec.logs(&rid).unwrap(), "");
        let suppressed_page = exec.log_page(&rid, "", 10).unwrap();
        assert!(suppressed_page.unavailable);
        assert!(suppressed_page.records.is_empty());
        assert!(suppressed_page.detail.contains("suppressed"));

        // Stale mutation generation returns StaleMutation
        let stale_ctx = MutationModel {
            idempotency_key: "k-stale".to_string(),
            generation: 1,
            fencing_token: "tok-1".to_string(),
            correlation_id: None,
        };
        assert!(matches!(
            exec.stop(&rid, stale_ctx).await,
            Err(ExecutorError::StaleMutation(_))
        ));

        // Boot ID change + missing unit => LOST and cleans up ephemeral env/setup files
        fake.units.lock().unwrap().remove(&unit);
        *boot.0.lock().unwrap() = "boot-b".to_string();
        let lost_obs = exec.status(&rid).unwrap();
        assert_eq!(lost_obs.status, ExecutionWorkloadStatus::Lost);
        assert!(!exec.env_file_path(&rid).exists());

        // 2) Exit-95 cross-region transfer ban detection on failed unit
        let ban_spec = json!({
            "entrypoint": "echo fail",
            "submission_id": "sd-ban-1",
            "environment": {},
            "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
            "metadata": {"eyvan_workload_id": "sd-ban-1"},
        })
        .as_object()
        .unwrap()
        .clone();
        let ban_id = exec.submit(ban_spec, ctx1).await.unwrap();
        let ban_unit = systemd_unit_name(&ban_id).unwrap();
        {
            let mut units = fake.units.lock().unwrap();
            let props = units.get_mut(&ban_unit).unwrap();
            props.insert("ActiveState".into(), "failed".into());
            props.insert("SubState".into(), "failed".into());
            props.insert("Result".into(), "exit-code".into());
            props.insert("ExecMainCode".into(), "exited".into());
            props.insert("ExecMainStatus".into(), "95".into());
        }
        fake.journal_cat.lock().unwrap().insert(
            ban_unit.clone(),
            "EYVAN_CROSS_REGION_TRANSFER_BANNED: bucket gs://far-bucket is in us-east1".into(),
        );
        let ban_obs = exec.status(&ban_id).unwrap();
        assert_eq!(ban_obs.status, ExecutionWorkloadStatus::Failed);
        assert!(
            ban_obs
                .message
                .contains(CROSS_REGION_TRANSFER_BANNED_REASON)
                && ban_obs.message.contains("gs://far-bucket"),
            "unexpected message: {}",
            ban_obs.message
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn real_systemd_command_runner_enforces_timeout_line_cap_and_byte_cap() {
        // 1) Timeout kills hung subprocess group promptly
        let fast_runner = RealSystemdCommandRunner::new(Duration::from_millis(150));
        let start = Instant::now();
        let timed_out = fast_runner.run(&[
            "/bin/sh".to_string(),
            "-c".to_string(),
            "sleep 30".to_string(),
        ]);
        assert_eq!(timed_out.returncode, 127);
        assert!(timed_out.stderr.contains("timed out"));
        assert!(
            start.elapsed() < Duration::from_secs(3),
            "timeout took too long: {:?}",
            start.elapsed()
        );

        // 2) Bounded journal page stops after `max_lines` and terminates producer cleanly
        let page_runner = RealSystemdCommandRunner::new(Duration::from_secs(5));
        let paged = page_runner.run_journal_page(
            &[
                "/bin/sh".to_string(),
                "-c".to_string(),
                "i=0; while [ $i -lt 50000 ]; do echo line-$i; i=$((i+1)); done".to_string(),
            ],
            3,
            MAX_SYSTEMD_OUTPUT_BYTES,
        );
        assert_eq!(paged.returncode, 0);
        let lines: Vec<&str> = paged.stdout.lines().collect();
        assert_eq!(lines, vec!["line-0", "line-1", "line-2"]);

        // 3) Journal page byte cap refuses oversized lines without buffering unbounded memory
        let capped = page_runner.run_journal_page(
            &[
                "/bin/sh".to_string(),
                "-c".to_string(),
                "printf '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\\n'".to_string(),
            ],
            5,
            32,
        );
        assert_eq!(capped.returncode, 127);
        assert!(capped.stderr.contains("exceeds byte limit"));
    }

    #[test]
    fn blocking_systemd_calls_do_not_starve_two_worker_tokio_runtime() {
        struct SlowRunner;
        impl SystemdCommandRunner for SlowRunner {
            fn run(&self, _args: &[String]) -> SystemdCommandResult {
                std::thread::sleep(Duration::from_millis(250));
                SystemdCommandResult::default()
            }
        }

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let tmp = std::env::temp_dir()
                .join(format!("eyvan-systemd-starve-test-{}", random_token_hex(6)));
            fs::create_dir_all(&tmp).unwrap();
            let exec = Arc::new(
                SystemdTransientServiceExecutor::with_seams(
                    SystemdConfig {
                        state_dir: tmp.clone(),
                        use_exit_type_cgroup: false,
                        workload_user: None,
                        workload_group: None,
                        workload_directory: None,
                        base_environment: BTreeMap::new(),
                        callable_shim: None,
                        python_bin: None,
                        local_host_override: Some(String::new()),
                    },
                    Arc::new(SlowRunner),
                    Arc::new(StaticBootId(Mutex::new("boot-1".to_string()))),
                    Arc::new(StaticCgroupPids(Mutex::new(Some(vec![])))),
                )
                .unwrap(),
            );

            // Launch 4 concurrent blocking submits (more than 2 Tokio worker threads)
            let mut handles = Vec::new();
            for idx in 0..4 {
                let e = Arc::clone(&exec);
                handles.push(tokio::spawn(async move {
                    let spec = json!({
                        "entrypoint": "echo hi",
                        "submission_id": format!("starve-{idx}"),
                        "environment": {},
                        "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
                        "metadata": {"eyvan_workload_id": format!("starve-{idx}")},
                    })
                    .as_object()
                    .unwrap()
                    .clone();
                    let ctx = MutationModel {
                        idempotency_key: format!("k-starve-{idx}"),
                        generation: 1,
                        fencing_token: "tok-1".to_string(),
                        correlation_id: None,
                    };
                    e.submit(spec, ctx).await.unwrap()
                }));
            }
            tokio::task::yield_now().await;

            // A lightweight async probe (equivalent to /healthz) must complete immediately (<100ms),
            // proving worker threads are never blocked by the 4 x 250ms SlowRunner calls.
            let probe_start = Instant::now();
            let probe = tokio::spawn(async { 200u16 }).await.unwrap();
            assert_eq!(probe, 200);
            assert!(
                probe_start.elapsed() < Duration::from_millis(100),
                "Tokio runtime was starved: probe took {:?}",
                probe_start.elapsed()
            );

            for h in handles {
                let _ = h.await.unwrap();
            }
            let _ = fs::remove_dir_all(&tmp);
        });
    }
}
