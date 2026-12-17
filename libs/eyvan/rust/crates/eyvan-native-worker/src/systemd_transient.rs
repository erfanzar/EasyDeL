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
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};

use crate::executor::{
    atomic_write_bytes, atomic_write_json, bad_cfg, build_checkpoint_spec, build_diagnostic_env,
    format_cross_region_ban_message, init_private_dirs, internal, json_object, load_json_object,
    parse_submission_spec, read_checkpoint_receipt_uri, record_bool, record_env_map,
    record_hash_name, record_nonempty_str, record_status, resolve_checkpoint_uri,
    rewrite_workload_entrypoint, sanitize_slug, setsid_pre_exec, supersede_timing,
    validate_record_fence, validate_strict_env_entry, wrap_reclaim_safe_shell_entrypoint,
    BoxFuture, DurableStateStore, ExecutionBackend, ExecutorError, FenceInspection, FileLock,
    CHECKPOINT_RECEIPT_PATH_ENV, CROSS_REGION_TRANSFER_BANNED_EXIT_CODE,
    CROSS_REGION_TRANSFER_BANNED_REASON, RECLAIM_NOTICE_PATH_ENV,
};
use crate::log_records::{parse_journal_json, parse_journal_json_with_host, LogPage};
use crate::models::{
    sha256_hex, utcnow_iso, ExecutionWorkloadObservation, ExecutionWorkloadStatus, MutationModel,
};
use crate::redact::redact_secret_material;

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

impl SystemdCommandResult {
    fn error(stderr: impl Into<String>) -> Self {
        Self {
            returncode: 127,
            stdout: String::new(),
            stderr: stderr.into(),
        }
    }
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
                Ok(None) if Instant::now() >= deadline => {
                    self.kill_and_reap();
                    return None;
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(10)),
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
            return SystemdCommandResult::error("empty systemd command");
        }
        let mut cmd = Command::new(&args[0]);
        cmd.args(&args[1..])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        unsafe {
            cmd.pre_exec(setsid_pre_exec);
        }
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => return SystemdCommandResult::error(err.to_string()),
        };
        let mut pipes = [
            child.stdout.take().map(Pipe::Out),
            child.stderr.take().map(Pipe::Err),
        ];
        for fd in pipes.iter().flatten().map(Pipe::fd) {
            set_nonblocking(fd);
        }
        let mut guard = ChildReapGuard::new(child);
        let timeout_msg = if max_lines.is_some() {
            "journalctl page read timed out"
        } else {
            "systemd command timed out"
        };
        let deadline = Instant::now() + timeout.max(Duration::from_millis(10));
        let mut out_buf = Vec::new();
        let mut err_buf = Vec::new();
        let mut scanned = 0usize;
        let mut lines = 0usize;
        let mut chunk = [0u8; 64 * 1024];

        while pipes[0].is_some() || pipes[1].is_some() {
            let now = Instant::now();
            if now >= deadline {
                guard.kill_and_reap();
                return SystemdCommandResult::error(timeout_msg);
            }
            let remaining_ms =
                (deadline - now).as_millis().clamp(1, i32::MAX as u128) as libc::c_int;
            let mut pfds = [libc::pollfd {
                fd: -1,
                events: 0,
                revents: 0,
            }; 2];
            let mut slots = [0usize; 2];
            let mut nfds = 0usize;
            for (slot, pipe) in pipes.iter().enumerate() {
                if let Some(p) = pipe {
                    pfds[nfds] = libc::pollfd {
                        fd: p.fd(),
                        events: libc::POLLIN,
                        revents: 0,
                    };
                    slots[nfds] = slot;
                    nfds += 1;
                }
            }
            let rc = unsafe { libc::poll(pfds.as_mut_ptr(), nfds as libc::nfds_t, remaining_ms) };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                guard.kill_and_reap();
                return SystemdCommandResult::error(format!("poll failed: {err}"));
            }
            if rc == 0 {
                continue;
            }
            for idx in 0..nfds {
                if pfds[idx].revents == 0 {
                    continue;
                }
                let slot = slots[idx];
                loop {
                    let n =
                        unsafe { libc::read(pfds[idx].fd, chunk.as_mut_ptr().cast(), chunk.len()) };
                    if n > 0 {
                        let data = &chunk[..n as usize];
                        if slot == 0 {
                            if let Some(limit) = max_lines {
                                out_buf.extend_from_slice(data);
                                while let Some(rel) =
                                    out_buf[scanned..].iter().position(|&b| b == b'\n')
                                {
                                    scanned += rel + 1;
                                    lines += 1;
                                    if lines >= limit.max(1) {
                                        guard.kill_and_reap();
                                        return if scanned > max_bytes {
                                            SystemdCommandResult::error(
                                                "journalctl page exceeds byte limit",
                                            )
                                        } else {
                                            SystemdCommandResult {
                                                returncode: 0,
                                                stdout: String::from_utf8_lossy(
                                                    &out_buf[..scanned],
                                                )
                                                .into_owned(),
                                                stderr: String::new(),
                                            }
                                        };
                                    }
                                }
                                if out_buf.len() > max_bytes {
                                    guard.kill_and_reap();
                                    return SystemdCommandResult::error(
                                        "journalctl page exceeds byte limit",
                                    );
                                }
                            } else if out_buf.len() < max_bytes {
                                out_buf.extend_from_slice(
                                    &data[..(max_bytes - out_buf.len()).min(data.len())],
                                );
                            }
                        } else {
                            err_buf.extend_from_slice(data);
                            if err_buf.len() > MAX_SYSTEMD_STDERR_BYTES {
                                err_buf.drain(..err_buf.len() - MAX_SYSTEMD_STDERR_BYTES);
                            }
                        }
                    } else if n < 0 {
                        match std::io::Error::last_os_error().kind() {
                            std::io::ErrorKind::WouldBlock => break,
                            std::io::ErrorKind::Interrupted => continue,
                            _ => {
                                pipes[slot] = None;
                                break;
                            }
                        }
                    } else {
                        pipes[slot] = None;
                        break;
                    }
                }
            }
        }
        let Some(returncode) = guard.wait_until(deadline) else {
            return SystemdCommandResult::error(timeout_msg);
        };
        SystemdCommandResult {
            returncode,
            stdout: String::from_utf8_lossy(&out_buf).into_owned(),
            stderr: String::from_utf8_lossy(&err_buf).into_owned(),
        }
    }
}

enum Pipe {
    Out(std::process::ChildStdout),
    Err(std::process::ChildStderr),
}

impl Pipe {
    fn fd(&self) -> libc::c_int {
        match self {
            Pipe::Out(p) => p.as_raw_fd(),
            Pipe::Err(p) => p.as_raw_fd(),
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
        (!trimmed.is_empty()).then(|| trimmed.to_string())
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
        parts.iter().for_each(|p| path.push(p));
        path.push("cgroup.procs");
        let contents = fs::read_to_string(&path).ok()?;
        contents
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(|l| l.parse::<i64>().ok())
            .collect()
    }
}

pub fn systemd_unit_name(remote_id: &str) -> Result<String, ExecutorError> {
    let trimmed = remote_id.trim();
    if trimmed.is_empty() {
        return Err(bad_cfg("systemd submission ID must be a non-empty string"));
    }
    let normalized = sanitize_slug(trimmed);
    let trimmed_norm = normalized.trim_matches(['.', '-']);
    let end = trimmed_norm
        .char_indices()
        .nth(48)
        .map_or(trimmed_norm.len(), |(i, _)| i);
    let base = match trimmed_norm[..end].trim_end_matches(['.', '-']) {
        "" => "workload",
        s => s,
    };
    Ok(format!(
        "eyvan-{base}-{}.service",
        &sha256_hex(remote_id.as_bytes())[..16]
    ))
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
    payload
        .lines()
        .filter_map(|line| line.split_once('='))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn prop_lower(props: &BTreeMap<String, String>, key: &str) -> String {
    props
        .get(key)
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default()
}

fn is_definitive_unloadable_unit(props: &BTreeMap<String, String>) -> bool {
    let active = prop_lower(props, "ActiveState");
    if matches!(active.as_str(), "failed" | "inactive") {
        return true;
    }
    active == "active"
        && prop_lower(props, "SubState") == "exited"
        && prop_lower(props, "Result") == "success"
        && matches!(prop_lower(props, "ExecMainCode").as_str(), "1" | "exited")
        && props
            .get("ExecMainStatus")
            .map(String::as_str)
            .map(str::trim)
            == Some("0")
}

fn is_systemd_lifecycle_line(line: &str) -> bool {
    if line.starts_with("Started /")
        || line.starts_with("Starting /")
        || line.starts_with("Stopped /")
        || line.starts_with("Stopping /")
    {
        return true;
    }
    let Some((first, rest)) = line.split_once(' ') else {
        return false;
    };
    (matches!(first, "Started" | "Starting" | "Stopped" | "Stopping")
        && rest
            .split_whitespace()
            .next()
            .is_some_and(|w| w.ends_with(".service")))
        || (first.ends_with(".service:")
            && (rest.starts_with("Main process exited")
                || rest.starts_with("Failed with result")
                || rest.starts_with("Deactivated")
                || rest.starts_with("Consumed")
                || rest.starts_with("Scheduled restart")))
}

fn looks_like_exception_line(line: &str) -> bool {
    let Some((prefix, _)) = line.split_once(':') else {
        return false;
    };
    let bytes = prefix.as_bytes();
    !bytes.is_empty()
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
        && (prefix.ends_with("Error")
            || prefix.ends_with("Exception")
            || prefix.ends_with("Interrupt")
            || prefix.ends_with("Exit")
            || prefix.ends_with("Timeout"))
}

fn extract_failure_excerpt(tail: &str) -> Option<String> {
    let lines: Vec<&str> = tail
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !is_systemd_lifecycle_line(s))
        .collect();
    let chosen = lines
        .iter()
        .rev()
        .find(|l| looks_like_exception_line(l))
        .or_else(|| {
            lines
                .iter()
                .rev()
                .find(|l| l.contains("Error:") || l.contains("Exception:"))
        })
        .or_else(|| lines.last())
        .copied()?;
    let truncated: String = chosen.chars().take(FAILURE_EXCERPT_LIMIT).collect();
    (!truncated.is_empty()).then_some(truncated)
}

fn map_contains_secret_scaffolding(map: &Map<String, Value>) -> bool {
    map.iter()
        .any(|(k, v)| k.starts_with("EYVAN_SECRET_") || value_contains_secret_scaffolding(v))
}

fn value_contains_secret_scaffolding(value: &Value) -> bool {
    match value {
        Value::Object(map) => map_contains_secret_scaffolding(map),
        Value::Array(arr) => arr.iter().any(value_contains_secret_scaffolding),
        _ => false,
    }
}

fn record_secret_bearing(record: &Map<String, Value>) -> bool {
    if let Some(flag) = record.get("secret_bearing") {
        if flag.as_bool() == Some(true) || (!flag.is_null() && !flag.is_boolean()) {
            return true;
        }
    }
    map_contains_secret_scaffolding(record)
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

fn record_unit_name(record: &Map<String, Value>) -> Option<&str> {
    record_nonempty_str(record, "unit_name")
}

fn record_incarnation(record: &Map<String, Value>) -> i64 {
    record
        .get("incarnation")
        .and_then(Value::as_i64)
        .unwrap_or(0)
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
    store: DurableStateStore,
    env_dir: PathBuf,
    setup_dir: PathBuf,
    notices_dir: PathBuf,
    cfg: Arc<SystemdConfig>,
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
            validate_strict_env_entry(name, val, "systemd base ")?;
        }
        let jobs_dir = config.state_dir.join("jobs");
        let workloads_dir = config.state_dir.join("workloads");
        let env_dir = config.state_dir.join("env");
        let setup_dir = config.state_dir.join("setup");
        let notices_dir = config.state_dir.join("notices");
        init_private_dirs(
            &[
                config.state_dir.as_path(),
                jobs_dir.as_path(),
                workloads_dir.as_path(),
                env_dir.as_path(),
            ],
            "systemd dir",
        )?;
        Ok(Self {
            store: DurableStateStore::new(jobs_dir, workloads_dir),
            env_dir,
            setup_dir,
            notices_dir,
            cfg: Arc::new(config),
            runner,
            boot_id_reader,
            cgroup_pids_reader,
        })
    }

    #[cfg(test)]
    fn record_path(&self, remote_id: &str) -> PathBuf {
        self.store.record_path(remote_id)
    }

    fn env_file_path(&self, remote_id: &str) -> PathBuf {
        self.env_dir
            .join(format!("{}.env", record_hash_name(remote_id)))
    }

    fn workload_dir_subdir(&self, subdir: &str, fallback: &Path) -> (PathBuf, u32) {
        if let Some(ref wd) = self.cfg.workload_directory {
            if wd.is_dir()
                && !wd
                    .symlink_metadata()
                    .map_or(true, |m| m.file_type().is_symlink())
            {
                return (wd.join(subdir), 0o644);
            }
        }
        (fallback.to_path_buf(), 0o600)
    }

    fn notice_file_paths(&self, remote_id: &str) -> (PathBuf, PathBuf, u32) {
        let digest = record_hash_name(remote_id);
        let (dir, mode) = self.workload_dir_subdir(".eyvan-notices", &self.notices_dir);
        (
            dir.join(format!("{digest}.reclaim.json")),
            dir.join(format!("{digest}.checkpoint.json")),
            mode,
        )
    }

    fn setup_file_path(&self, remote_id: &str) -> (PathBuf, u32) {
        let (dir, mode) = self.workload_dir_subdir(".eyvan-setup", &self.setup_dir);
        (
            dir.join(format!("{}.json", record_hash_name(remote_id))),
            mode,
        )
    }

    fn write_env_file(
        &self,
        remote_id: &str,
        env: &BTreeMap<String, String>,
    ) -> Result<(), ExecutorError> {
        let mut lines = String::new();
        for (name, val) in env {
            validate_strict_env_entry(name, val, "")?;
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
        const SHELL_CONTROL: &[&str] = &["&", "&&", "|", "|&", ";", ";;", "(", ")"];
        let Some(mut parts) = shlex::split(entrypoint) else {
            return Ok(entrypoint.to_string());
        };
        if parts.iter().any(|p| SHELL_CONTROL.contains(&p.as_str())) {
            return Ok(entrypoint.to_string());
        }
        let mut options_start = None;
        for (idx, part) in parts.iter().enumerate() {
            if part == "--" {
                break;
            }
            if (idx >= 2
                && parts[idx - 1] == "-m"
                && part == "eyvan.worker.runtime.dependency_entry")
                || (idx >= 1 && part.ends_with("/dependency_entry.py"))
            {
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
                    parts.splice(
                        start..end,
                        [
                            "--setup-file".to_string(),
                            setup_path.to_string_lossy().into_owned(),
                        ],
                    );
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

    fn run_cmd(&self, args: &[&str]) -> SystemdCommandResult {
        let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
        self.runner.run(&owned)
    }

    fn show_unit(
        &self,
        unit_name: &str,
    ) -> (UnitOutcome, Option<BTreeMap<String, String>>, String) {
        let res = self.run_cmd(&[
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
        ]);
        let props = parse_systemctl_properties(&res.stdout);
        let detail = redact_secret_material(res.stderr.trim());
        let msg = |def: &str| {
            if detail.is_empty() {
                def.to_string()
            } else {
                detail.clone()
            }
        };
        if props.get("LoadState").map(String::as_str) == Some("not-found") || res.returncode == 4 {
            return (UnitOutcome::Missing, None, msg("systemd unit is absent"));
        }
        if res.returncode != 0
            || (props.get("LoadState").map(String::as_str) != Some("loaded")
                && !is_definitive_unloadable_unit(&props))
        {
            return (
                UnitOutcome::Unavailable,
                None,
                msg("systemctl show did not return a loaded unit"),
            );
        }
        (UnitOutcome::Present, Some(props), detail)
    }

    fn read_failure_journal(&self, unit_name: &str) -> Option<String> {
        let unit = format!("--unit={unit_name}");
        let lines = format!("--lines={FAILURE_JOURNAL_LINES}");
        let res = self.run_cmd(&["journalctl", "--no-pager", "--output=cat", &unit, &lines]);
        (res.returncode == 0).then(|| redact_secret_material(&res.stdout))
    }

    fn status_from_properties(
        &self,
        record: &Map<String, Value>,
        props: &BTreeMap<String, String>,
    ) -> (ExecutionWorkloadStatus, String) {
        let active = prop_lower(props, "ActiveState");
        let substate = prop_lower(props, "SubState");
        let result = prop_lower(props, "Result");
        let main_status = props.get("ExecMainStatus").map_or("", |s| s.trim());
        let stop_req = record_bool(record, "stop_requested");
        let reclaim = record_bool(record, "reclaim_notified");
        let exit_cg = record_bool(record, "exit_type_cgroup");

        match active.as_str() {
            "activating" => (
                ExecutionWorkloadStatus::Pending,
                "systemd service is starting".into(),
            ),
            "active" | "reloading" => {
                if substate != "exited" {
                    return (
                        ExecutionWorkloadStatus::Running,
                        "systemd service is running".into(),
                    );
                }
                if !exit_cg {
                    let cg = props.get("ControlGroup").map_or("", String::as_str);
                    if !cg.is_empty() {
                        match self.cgroup_pids_reader.read_cgroup_pids(cg) {
                            Some(pids) if !pids.is_empty() => {
                                return (
                                    ExecutionWorkloadStatus::Running,
                                    "systemd service still has workload cgroup processes".into(),
                                )
                            }
                            Some(_) => {}
                            None => {
                                return (
                                    ExecutionWorkloadStatus::Indeterminate,
                                    RECOVERABLE_CGROUP_INDETERMINATE.into(),
                                )
                            }
                        }
                    }
                }
                if reclaim {
                    (
                        ExecutionWorkloadStatus::Stopped,
                        "systemd service exited after graceful reclaim notice".into(),
                    )
                } else {
                    (
                        ExecutionWorkloadStatus::Succeeded,
                        "systemd service completed successfully".into(),
                    )
                }
            }
            "deactivating" => (
                ExecutionWorkloadStatus::Running,
                "systemd service is stopping".into(),
            ),
            "inactive" | "failed" => {
                if stop_req {
                    return (
                        ExecutionWorkloadStatus::Stopped,
                        "systemd service stopped by Eyvan".into(),
                    );
                }
                if main_status == CROSS_REGION_TRANSFER_BANNED_EXIT_CODE.to_string() {
                    return self.cross_region_banned(record);
                }
                if reclaim {
                    return (
                        ExecutionWorkloadStatus::Stopped,
                        "systemd service exited after graceful reclaim notice".into(),
                    );
                }
                if active == "inactive"
                    && matches!(result.as_str(), "" | "success")
                    && matches!(main_status, "" | "0")
                {
                    return self.failed_with_excerpt(
                        record,
                        "systemd service became inactive before Eyvan observed completion",
                    );
                }
                let verb = if active == "inactive" {
                    "exited"
                } else {
                    "failed"
                };
                let label = if result.is_empty() {
                    "unknown"
                } else {
                    &result
                };
                self.failed_with_excerpt(
                    record,
                    &format!("systemd service {verb} with result {label}"),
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
                format!("{CROSS_REGION_TRANSFER_BANNED_REASON}: workload exited with code {CROSS_REGION_TRANSFER_BANNED_EXIT_CODE} (details redacted because secret mounts are active)"),
            );
        }
        let tail = record_unit_name(record).and_then(|u| self.read_failure_journal(u));
        (
            ExecutionWorkloadStatus::Failed,
            format_cross_region_ban_message(tail.as_deref()),
        )
    }

    fn failed_with_excerpt(
        &self,
        record: &Map<String, Value>,
        base: &str,
    ) -> (ExecutionWorkloadStatus, String) {
        let ex = record_unit_name(record)
            .and_then(|u| self.read_failure_journal(u))
            .and_then(|t| extract_failure_excerpt(&t));
        let msg = match ex {
            Some(ex) => format!("{base}; worker output ended with: {ex}"),
            None => base.to_string(),
        };
        (ExecutionWorkloadStatus::Failed, msg)
    }

    fn cleanup_terminal_files(&self, remote_id: &str, record: &mut Map<String, Value>) {
        let status = record_status(record);
        if status.is_some_and(ExecutionWorkloadStatus::is_terminal) {
            let _ = fs::remove_file(self.env_file_path(remote_id));
            let _ = fs::remove_file(self.setup_file_path(remote_id).0);
            record.insert("environment_collected".into(), Value::Bool(true));
        }
        if status.is_some_and(ExecutionWorkloadStatus::is_collectable)
            && !record_bool(record, "unit_collected")
        {
            if let Some(unit) = record_unit_name(record).map(str::to_string) {
                let stop = self.run_cmd(&["systemctl", "stop", "--no-pager", &unit]);
                let reset = self.run_cmd(&["systemctl", "reset-failed", "--no-pager", &unit]);
                if matches!(stop.returncode, 0 | 4) && matches!(reset.returncode, 0 | 4) {
                    record.insert("unit_collected".into(), Value::Bool(true));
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
        let prev = record_status(record);
        let now = utcnow_iso();
        record.insert("status".into(), Value::String(status.as_str().into()));
        record.insert("message".into(), Value::String(message));
        if status != ExecutionWorkloadStatus::Indeterminate {
            record.remove(UNRECOVERABLE_INDETERMINATE_FIELD);
        }
        if status == ExecutionWorkloadStatus::Running
            && record.get("started_at").is_none_or(Value::is_null)
        {
            record.insert("started_at".into(), Value::String(now.clone()));
        }
        if status.is_final() && !prev.is_some_and(ExecutionWorkloadStatus::is_final) {
            record.insert("finished_at".into(), Value::String(now.clone()));
        }
        record.insert("updated_at".into(), Value::String(now));
    }

    fn commit_status(
        &self,
        remote_id: &str,
        record: &mut Map<String, Value>,
        status: ExecutionWorkloadStatus,
        msg: String,
        flags: u8,
    ) -> Result<ExecutionWorkloadObservation, ExecutorError> {
        Self::set_status(record, status, msg.clone());
        if flags & 1 != 0 {
            record.insert(UNRECOVERABLE_INDETERMINATE_FIELD.into(), Value::Bool(true));
        }
        if flags & 2 != 0 {
            self.cleanup_terminal_files(remote_id, record);
        }
        atomic_write_json(&self.store.record_path(remote_id), record, 0o600)?;
        Ok(ExecutionWorkloadObservation {
            remote_id: remote_id.to_string(),
            status,
            message: msg,
        })
    }

    fn stop_locked(&self, remote_id: &str, context: &MutationModel) -> Result<(), ExecutorError> {
        let record_path = self.store.record_path(remote_id);
        let unit_name = {
            let _lock = FileLock::acquire_exclusive(&self.store.record_lock_path(remote_id))?;
            let Some(mut record) = load_json_object(&record_path)? else {
                return Ok(());
            };
            validate_record_fence(remote_id, &record, context, "systemd execution")?;
            if record_status(&record).is_some_and(ExecutionWorkloadStatus::is_terminal) {
                self.cleanup_terminal_files(remote_id, &mut record);
                atomic_write_json(&record_path, &record, 0o600)?;
                return Ok(());
            }
            let Some(unit) = record_unit_name(&record).map(str::to_string) else {
                self.commit_status(
                    remote_id,
                    &mut record,
                    ExecutionWorkloadStatus::Indeterminate,
                    "systemd execution record has no unit name".into(),
                    1,
                )?;
                return Err(internal(format!(
                    "cannot safely stop ambiguous systemd execution {remote_id:?}"
                )));
            };
            record.extend([
                ("stop_requested".into(), Value::Bool(true)),
                (
                    "message".into(),
                    Value::String("systemd stop requested by Eyvan".into()),
                ),
                ("updated_at".into(), Value::String(utcnow_iso())),
            ]);
            atomic_write_json(&record_path, &record, 0o600)?;
            unit
        };

        let res = self.run_cmd(&["systemctl", "stop", "--no-pager", &unit_name]);
        {
            let _lock = FileLock::acquire_exclusive(&self.store.record_lock_path(remote_id))?;
            if let Some(mut cur) = load_json_object(&record_path)? {
                if record_status(&cur) == Some(ExecutionWorkloadStatus::Indeterminate) {
                    cur.remove(UNRECOVERABLE_INDETERMINATE_FIELD);
                    atomic_write_json(&record_path, &cur, 0o600)?;
                }
            }
        }
        let observed = self.status(remote_id)?;
        let runtime_gone = self.show_unit(&unit_name).0 == UnitOutcome::Missing;
        if res.returncode == 0
            && runtime_gone
            && observed.status == ExecutionWorkloadStatus::Indeterminate
        {
            let _lock = FileLock::acquire_exclusive(&self.store.record_lock_path(remote_id))?;
            if let Some(mut cur) = load_json_object(&record_path)? {
                validate_record_fence(remote_id, &cur, context, "systemd execution")?;
                self.commit_status(
                    remote_id,
                    &mut cur,
                    ExecutionWorkloadStatus::Stopped,
                    "systemd stop completed before collection".into(),
                    2,
                )?;
            }
            return Ok(());
        }
        if observed.status == ExecutionWorkloadStatus::Indeterminate && !runtime_gone {
            return Err(internal(format!(
                "cannot safely verify that systemd execution {remote_id:?} stopped"
            )));
        }
        if res.returncode != 0 && !observed.status.is_terminal() && !runtime_gone {
            return Err(internal(format!(
                "systemctl stop failed for {remote_id:?}: {}",
                redact_secret_material(res.stderr.trim())
            )));
        }
        Ok(())
    }

    fn retire_init(
        &self,
        remote_id: &str,
        context: &MutationModel,
    ) -> Result<Option<i64>, ExecutorError> {
        let record_path = self.store.record_path(remote_id);
        let _lock = FileLock::acquire_exclusive(&self.store.record_lock_path(remote_id))?;
        let Some(mut record) = load_json_object(&record_path)? else {
            return Ok(None);
        };
        validate_record_fence(remote_id, &record, context, "systemd execution")?;
        let inc = record_incarnation(&record);
        let mut retire_keys = record
            .get("retire_keys")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        if retire_keys
            .get(&context.idempotency_key)
            .and_then(Value::as_i64)
            .is_some_and(|b| b != inc)
        {
            return Ok(None);
        }
        retire_keys.insert(context.idempotency_key.clone(), Value::Number(inc.into()));
        record.insert("retire_keys".into(), Value::Object(retire_keys));
        atomic_write_json(&record_path, &record, 0o600)?;
        Ok(Some(inc))
    }

    fn retire_poll_once(
        &self,
        remote_id: &str,
        context: &MutationModel,
        incarnation: i64,
    ) -> Result<bool, ExecutorError> {
        let record_path = self.store.record_path(remote_id);
        if self.status(remote_id)?.status.is_terminal() {
            let _lock = FileLock::acquire_exclusive(&self.store.record_lock_path(remote_id))?;
            if let Some(mut record) = load_json_object(&record_path)? {
                validate_record_fence(remote_id, &record, context, "systemd execution")?;
                if record_incarnation(&record) != incarnation {
                    return Ok(true);
                }
                self.cleanup_terminal_files(remote_id, &mut record);
                record.insert("retired".into(), Value::Bool(true));
                atomic_write_json(&record_path, &record, 0o600)?;
            }
            return Ok(true);
        }
        let _retire_lock =
            FileLock::acquire_exclusive(&self.store.retire_stop_lock_path(remote_id))?;
        let _ = self.stop_locked(remote_id, context);
        Ok(false)
    }

    fn retire_mark_timed_out(
        &self,
        remote_id: &str,
        incarnation: i64,
    ) -> Result<(), ExecutorError> {
        let record_path = self.store.record_path(remote_id);
        let _lock = FileLock::acquire_exclusive(&self.store.record_lock_path(remote_id))?;
        if let Some(mut record) = load_json_object(&record_path)? {
            if record_incarnation(&record) != incarnation {
                return Ok(());
            }
            Self::set_status(
                &mut record,
                ExecutionWorkloadStatus::Indeterminate,
                "systemd retirement timed out; workload ownership is ambiguous".into(),
            );
            atomic_write_json(&record_path, &record, 0o600)?;
        }
        Err(ExecutorError::Internal(format!(
            "cannot safely retire systemd execution {remote_id:?} before its timeout"
        )))
    }

    fn retire_sync(&self, remote_id: &str, context: &MutationModel) -> Result<(), ExecutorError> {
        let Some(inc) = self.retire_init(remote_id, context)? else {
            return Ok(());
        };
        let (timeout_s, poll_s) = supersede_timing();
        let deadline = Instant::now() + Duration::from_secs_f64(timeout_s);
        loop {
            if self.retire_poll_once(remote_id, context, inc)? {
                return Ok(());
            }
            if Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_secs_f64(poll_s));
        }
        self.retire_mark_timed_out(remote_id, inc)
    }

    async fn retire_async(
        &self,
        remote_id: String,
        context: MutationModel,
    ) -> Result<(), ExecutorError> {
        let this = self.clone();
        let rid = remote_id.clone();
        let ctx = context.clone();
        let Some(inc) =
            spawn_exec("systemd retire init", move || this.retire_init(&rid, &ctx)).await?
        else {
            return Ok(());
        };
        let (timeout_s, poll_s) = supersede_timing();
        let deadline = Instant::now() + Duration::from_secs_f64(timeout_s);
        loop {
            let this = self.clone();
            let rid = remote_id.clone();
            let ctx = context.clone();
            if spawn_exec("systemd retire step", move || {
                this.retire_poll_once(&rid, &ctx, inc)
            })
            .await?
            {
                return Ok(());
            }
            if Instant::now() >= deadline {
                break;
            }
            tokio::time::sleep(Duration::from_secs_f64(poll_s)).await;
        }
        let this = self.clone();
        spawn_exec("systemd retire finalize", move || {
            this.retire_mark_timed_out(&remote_id, inc)
        })
        .await
    }

    fn claim_logical_workload_sync(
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
            self.retire_sync(
                &pred.remote_id,
                &pred.supersede_context(workload_id, context.generation),
            )?;
        }
        self.store
            .write_workload_fence(workload_id, remote_id, context, predecessor)
    }

    fn submit_sync(
        &self,
        spec: Map<String, Value>,
        context: MutationModel,
    ) -> Result<String, ExecutorError> {
        let parsed = parse_submission_spec(&spec, &context, "native-systemd", true)?;
        let secret_bearing = parsed
            .environment
            .keys()
            .any(|k| k.starts_with("EYVAN_SECRET_"));
        let durable_env: BTreeMap<&String, &String> = parsed
            .environment
            .iter()
            .filter(|(k, _)| !k.starts_with("EYVAN_SECRET_"))
            .collect();
        let remote_id = parsed.remote_id;
        let record_path = self.store.record_path(&remote_id);

        if let Some(existing) = self.store.read_record_locked(&remote_id)? {
            validate_record_fence(&remote_id, &existing, &context, "systemd execution")?;
            if existing.get("retired").and_then(Value::as_bool) != Some(true) {
                return Ok(remote_id);
            }
        }

        let _wl_lock = if let Some(ref wid) = parsed.workload_id {
            let lock = FileLock::acquire_exclusive(&self.store.workload_fence_lock_path(wid))?;
            self.claim_logical_workload_sync(wid, &remote_id, &context)?;
            Some(lock)
        } else {
            None
        };

        let _retire_lock =
            FileLock::acquire_exclusive(&self.store.retire_stop_lock_path(&remote_id))?;
        let _rec_lock = FileLock::acquire_exclusive(&self.store.record_lock_path(&remote_id))?;

        let existing = load_json_object(&record_path)?;
        if let Some(ref ex) = existing {
            validate_record_fence(&remote_id, ex, &context, "systemd execution")?;
            if ex.get("retired").and_then(Value::as_bool) != Some(true) {
                return Ok(remote_id);
            }
        }

        let next_incarnation = existing.as_ref().map_or(0, |e| record_incarnation(e) + 1);
        let mut retire_keys = Map::new();
        if let Some(old_keys) = existing
            .as_ref()
            .and_then(|e| e.get("retire_keys"))
            .and_then(Value::as_object)
        {
            for (k, v) in old_keys {
                if k != &context.idempotency_key {
                    if let Some(inc) = v
                        .as_i64()
                        .filter(|&i| i > next_incarnation - RETIRE_KEY_INCARNATION_WINDOW)
                    {
                        retire_keys.insert(k.clone(), Value::Number(inc.into()));
                    }
                }
            }
        }

        let unit_name = systemd_unit_name(&remote_id)?;
        let boot_id = self.boot_id_reader.read_boot_id();
        let now = utcnow_iso();
        let mut record = json_object(json!({
            "remote_id": remote_id,
            "unit_name": unit_name,
            "status": ExecutionWorkloadStatus::Pending.as_str(),
            "message": "waiting for systemd transient service",
            "generation": context.generation,
            "fencing_token": context.fencing_token,
            "idempotency_key": context.idempotency_key,
            "incarnation": next_incarnation,
            "retire_keys": retire_keys,
            "entrypoint": parsed.entrypoint,
            "environment": durable_env,
            "metadata": parsed.metadata,
            "secret_bearing": secret_bearing,
            "exit_type_cgroup": self.cfg.use_exit_type_cgroup,
            "boot_id": boot_id,
            "stop_requested": false,
            "reclaim_notified": false,
            "created_at": now,
            "updated_at": now,
            "started_at": Value::Null,
            "finished_at": Value::Null,
        }));
        atomic_write_json(&record_path, &record, 0o600)?;

        // Ephemeral 0600 EnvironmentFile carries EYVAN_SECRET_* for the running
        // service and is deleted on Running/terminal cleanup; durable record holds only `durable_env`.
        let mut launch_env = self.cfg.base_environment.clone();
        launch_env.extend(parsed.environment);
        let (notice_path, receipt_path, _) = self.notice_file_paths(&remote_id);
        launch_env
            .entry(RECLAIM_NOTICE_PATH_ENV.to_string())
            .or_insert_with(|| notice_path.to_string_lossy().into_owned());
        launch_env
            .entry(CHECKPOINT_RECEIPT_PATH_ENV.to_string())
            .or_insert_with(|| receipt_path.to_string_lossy().into_owned());
        self.write_env_file(&remote_id, &launch_env)?;

        let rewritten = rewrite_workload_entrypoint(
            &parsed.entrypoint,
            self.cfg.callable_shim.as_deref(),
            self.cfg.python_bin.as_deref(),
        );
        let staged_entrypoint = self.stage_large_setup_if_needed(&remote_id, &rewritten)?;

        let mut args: Vec<String> = [
            "systemd-run",
            "--quiet",
            "--no-block",
            &format!("--unit={unit_name}"),
            &format!("--description=Eyvan workload {unit_name}"),
            "--service-type=exec",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        if self.cfg.use_exit_type_cgroup {
            args.push("--property=ExitType=cgroup".into());
        }
        args.extend(
            [
                "--property=RemainAfterExit=yes",
                "--property=KillMode=control-group",
            ]
            .into_iter()
            .map(String::from),
        );
        if let Some(grace) = parsed.stop_grace_s {
            args.push(format!("--property=TimeoutStopSec={}", grace as u64));
        }
        args.extend(
            [
                "--property=StandardOutput=journal",
                "--property=StandardError=journal",
                "--property=LimitMEMLOCK=infinity",
                "--property=LimitNOFILE=100000",
                "--property=NoNewPrivileges=yes",
            ]
            .into_iter()
            .map(String::from),
        );
        args.push(format!(
            "--property=EnvironmentFile={}",
            self.env_file_path(&remote_id).display()
        ));
        if let Some(ref u) = self.cfg.workload_user {
            args.push(format!("--property=User={u}"));
        }
        if let Some(ref g) = self.cfg.workload_group {
            args.push(format!("--property=Group={g}"));
        }
        if let Some(ref wd) = self.cfg.workload_directory {
            args.push(format!("--property=WorkingDirectory={}", wd.display()));
        }
        let wrapped_entrypoint = wrap_reclaim_safe_shell_entrypoint(&staged_entrypoint);
        args.extend([
            "/bin/sh".into(),
            "-c".into(),
            escape_systemd_exec_arg(&wrapped_entrypoint),
        ]);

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
                "systemd-run failed".into()
            }
        };
        match outcome {
            UnitOutcome::Present => {
                record.insert("updated_at".into(), Value::String(utcnow_iso()));
                atomic_write_json(&record_path, &record, 0o600)?;
                Ok(remote_id)
            }
            UnitOutcome::Missing | UnitOutcome::Unavailable => {
                let (st, msg, flags) = if outcome == UnitOutcome::Missing {
                    (
                        ExecutionWorkloadStatus::Failed,
                        format!("failed to launch systemd service: {launch_detail}"),
                        2,
                    )
                } else {
                    (
                        ExecutionWorkloadStatus::Indeterminate,
                        format!(
                            "cannot determine whether systemd service launched: {launch_detail}"
                        ),
                        0,
                    )
                };
                self.commit_status(&remote_id, &mut record, st, msg, flags)?;
                Err(internal(format!(
                    "failed to launch systemd execution {remote_id:?}: {launch_detail}"
                )))
            }
        }
    }

    fn checkpoint_sync(
        &self,
        remote_id: &str,
        hook: &str,
        output_uri: Option<&str>,
        context: MutationModel,
    ) -> Result<String, ExecutorError> {
        if hook.trim().is_empty() {
            return Err(bad_cfg("native-systemd checkpoint hook must be non-empty"));
        }
        let Some(source) = self.store.read_record_locked(remote_id)? else {
            return Err(internal(format!(
                "systemd execution {remote_id:?} is absent"
            )));
        };
        validate_record_fence(remote_id, &source, &context, "systemd execution")?;
        if record_status(&source) == Some(ExecutionWorkloadStatus::Indeterminate) {
            return Err(internal(format!(
                "cannot checkpoint ambiguous systemd execution {remote_id:?}"
            )));
        }
        let source_env = record_env_map(&source);
        let mut env = build_diagnostic_env(&source_env, remote_id);
        let rank = checkpoint_rank(&source_env);
        if let Some(r) = rank {
            env.insert("EYVAN_CHECKPOINT_RANK".into(), r.to_string());
        }
        env.extend([
            (
                "EYVAN_CHECKPOINT_URI".into(),
                rank_uri(output_uri, None, rank),
            ),
            (
                "EYVAN_CHECKPOINT_BASE_URI".into(),
                output_uri.unwrap_or("").into(),
            ),
            (
                "EYVAN_PROFILE_URI".into(),
                rank_uri(output_uri, Some("profiles"), rank),
            ),
        ]);
        let spec = build_checkpoint_spec(hook, &context.idempotency_key, remote_id, env);
        self.submit_sync(spec, context)
    }

    fn exec_in_workload_sync(
        &self,
        remote_id: &str,
        command: Vec<String>,
        timeout_s: f64,
    ) -> Result<Value, ExecutorError> {
        if command.is_empty() {
            return Err(bad_cfg("exec requires a command"));
        }
        let Some(source) = self.store.read_record_locked(remote_id)? else {
            return Err(internal(format!(
                "systemd execution {remote_id:?} is absent"
            )));
        };
        let unit_name = source.get("unit_name").and_then(Value::as_str);
        if record_secret_bearing(&source) {
            return Ok(json!({
                "remote_id": remote_id, "unit_name": unit_name, "command": [],
                "exit_code": Value::Null, "stdout": "", "stderr": "", "output_suppressed": true,
            }));
        }
        let mut env = build_diagnostic_env(&record_env_map(&source), remote_id);
        if let Some(cg) = record_nonempty_str(&source, "control_group") {
            env.insert("EYVAN_SOURCE_CONTROL_GROUP".into(), cg.into());
        }
        let bounded_timeout_s = timeout_s.clamp(0.1, 600.0);
        let mut invocation: Vec<String> = [
            "systemd-run",
            "--quiet",
            "--pipe",
            "--collect",
            "--wait",
            &format!(
                "--property=RuntimeMaxSec={}",
                (bounded_timeout_s as u64).max(1)
            ),
        ]
        .into_iter()
        .map(String::from)
        .collect();
        invocation.extend(env.iter().map(|(k, v)| format!("--setenv={k}={v}")));
        invocation.push("--".into());
        invocation.extend(command.iter().map(|part| escape_systemd_exec_arg(part)));
        let res = self.runner.run_with_timeout(
            &invocation,
            Duration::from_secs_f64(bounded_timeout_s + 15.0),
        );
        Ok(json!({
            "remote_id": remote_id, "unit_name": unit_name, "command": command,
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
    ["EYVAN_DISTRIBUTED_PROCESS_ID", "JAX_PROCESS_ID"]
        .into_iter()
        .find_map(|key| env.get(key)?.trim().parse::<u64>().ok())
}

fn rank_uri(output_uri: Option<&str>, sub: Option<&str>, rank: Option<u64>) -> String {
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

fn parse_optional_i64(value: Option<&String>) -> Option<i64> {
    value.and_then(|s| s.trim().parse::<i64>().ok())
}

async fn spawn_exec<T, F>(label: &'static str, f: F) -> Result<T, ExecutorError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, ExecutorError> + Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| ExecutorError::Internal(format!("{label} failed: {e}")))?
}

impl ExecutionBackend for SystemdTransientServiceExecutor {
    fn submit<'a>(
        &'a self,
        spec: Map<String, Value>,
        context: MutationModel,
    ) -> BoxFuture<'a, Result<String, ExecutorError>> {
        let this = self.clone();
        Box::pin(spawn_exec("systemd submit task", move || {
            this.submit_sync(spec, context)
        }))
    }

    fn status(&self, remote_id: &str) -> Result<ExecutionWorkloadObservation, ExecutorError> {
        let record_path = self.store.record_path(remote_id);
        let _lock = FileLock::acquire_exclusive(&self.store.record_lock_path(remote_id))?;
        let obs = |status: ExecutionWorkloadStatus, message: String| ExecutionWorkloadObservation {
            remote_id: remote_id.to_string(),
            status,
            message,
        };
        let Some(mut record) = load_json_object(&record_path)? else {
            return Ok(obs(
                ExecutionWorkloadStatus::NotFound,
                "systemd execution is absent".into(),
            ));
        };
        let suppress = record_secret_bearing(&record);
        let Some(current_status) = record_status(&record) else {
            let msg = if suppress {
                OUTPUT_SUPPRESSED
            } else {
                "invalid durable record: missing or unsupported status"
            }
            .to_string();
            return self.commit_status(
                remote_id,
                &mut record,
                ExecutionWorkloadStatus::Indeterminate,
                msg,
                0,
            );
        };
        let current_msg = secret_safe_message(
            record.get("message").and_then(Value::as_str).unwrap_or(""),
            suppress,
        );
        if current_status.is_terminal() {
            self.cleanup_terminal_files(remote_id, &mut record);
            atomic_write_json(&record_path, &record, 0o600)?;
            return Ok(obs(current_status, current_msg));
        }
        if current_status == ExecutionWorkloadStatus::Indeterminate
            && record_bool(&record, UNRECOVERABLE_INDETERMINATE_FIELD)
        {
            return Ok(obs(current_status, current_msg));
        }
        if let Some(rec_boot) = record_nonempty_str(&record, "boot_id") {
            if self
                .boot_id_reader
                .read_boot_id()
                .is_some_and(|cur| cur != rec_boot)
            {
                return self.commit_status(
                    remote_id,
                    &mut record,
                    ExecutionWorkloadStatus::Lost,
                    "host boot ID changed; transient systemd service was lost".into(),
                    2,
                );
            }
        }
        let Some(unit_name) = record_unit_name(&record).map(str::to_string) else {
            return self.commit_status(
                remote_id,
                &mut record,
                ExecutionWorkloadStatus::Indeterminate,
                "systemd execution record has no unit name".into(),
                1,
            );
        };

        let (outcome, props, detail) = self.show_unit(&unit_name);
        match outcome {
            UnitOutcome::Missing => {
                let msg =
                    "systemd service disappeared before a terminal state was recorded".to_string();
                let _ = fs::remove_file(self.env_file_path(remote_id));
                let _ = fs::remove_file(self.setup_file_path(remote_id).0);
                self.commit_status(
                    remote_id,
                    &mut record,
                    ExecutionWorkloadStatus::Indeterminate,
                    msg.clone(),
                    1,
                )?;
                Ok(obs(
                    ExecutionWorkloadStatus::Indeterminate,
                    secret_safe_message(&msg, suppress),
                ))
            }
            UnitOutcome::Unavailable => {
                let msg = if suppress {
                    OUTPUT_SUPPRESSED.into()
                } else {
                    format!(
                        "cannot observe systemd service: {}",
                        redact_secret_material(&detail)
                    )
                };
                self.commit_status(
                    remote_id,
                    &mut record,
                    ExecutionWorkloadStatus::Indeterminate,
                    msg,
                    0,
                )
            }
            UnitOutcome::Present => {
                let (new_status, raw_msg) =
                    self.status_from_properties(&record, &props.unwrap_or_default());
                let msg = secret_safe_message(&raw_msg, suppress);
                if new_status.is_terminal()
                    && record.get("checkpoint_uri").is_none_or(Value::is_null)
                {
                    if let Some(uri) =
                        read_checkpoint_receipt_uri(&self.notice_file_paths(remote_id).1)
                    {
                        record.insert("checkpoint_uri".into(), Value::String(uri));
                    }
                }
                if new_status == ExecutionWorkloadStatus::Running || new_status.is_terminal() {
                    let _ = fs::remove_file(self.env_file_path(remote_id));
                }
                self.commit_status(remote_id, &mut record, new_status, msg, 2)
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
        Box::pin(spawn_exec("systemd stop task", move || {
            let _retire_lock =
                FileLock::acquire_exclusive(&this.store.retire_stop_lock_path(&rid))?;
            this.stop_locked(&rid, &context)
        }))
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
        Box::pin(spawn_exec("systemd checkpoint task", move || {
            this.checkpoint_sync(&rid, &hook_s, out_uri.as_deref(), context)
        }))
    }

    fn notify_reclaim(
        &self,
        remote_id: &str,
        notice: Map<String, Value>,
        grace_s: u32,
        context: MutationModel,
    ) -> Result<(), ExecutorError> {
        let record_path = self.store.record_path(remote_id);
        let (notice_path, _, notice_mode) = self.notice_file_paths(remote_id);
        let unit_name = {
            let _lock = FileLock::acquire_exclusive(&self.store.record_lock_path(remote_id))?;
            let Some(mut record) = load_json_object(&record_path)? else {
                return Ok(());
            };
            validate_record_fence(remote_id, &record, &context, "systemd execution")?;
            if record_status(&record).is_some_and(ExecutionWorkloadStatus::is_terminal) {
                return Ok(());
            }
            let Some(unit) = record_unit_name(&record).map(str::to_string) else {
                return Ok(());
            };
            atomic_write_json(&notice_path, &notice, notice_mode)?;
            record.insert("reclaim_notified".into(), Value::Bool(true));
            record.insert("stop_grace_s".into(), Value::Number(grace_s.max(1).into()));
            record.insert(
                "message".into(),
                Value::String("systemd graceful reclaim notice delivered".into()),
            );
            record.insert("updated_at".into(), Value::String(utcnow_iso()));
            atomic_write_json(&record_path, &record, 0o600)?;
            unit
        };
        let _ = self.run_cmd(&[
            "systemctl",
            "kill",
            "--signal=SIGUSR1",
            "--kill-who=all",
            &unit_name,
        ]);
        Ok(())
    }

    fn read_checkpoint_uri(&self, remote_id: &str) -> Option<String> {
        let (_, receipt_path, _) = self.notice_file_paths(remote_id);
        let record = load_json_object(&self.store.record_path(remote_id))
            .ok()
            .flatten();
        resolve_checkpoint_uri(record.as_ref(), receipt_path)
    }

    fn logs(&self, remote_id: &str) -> Result<String, ExecutorError> {
        let Some(record) = self.store.read_record_locked(remote_id)? else {
            return Ok(String::new());
        };
        if record_secret_bearing(&record) {
            return Ok(String::new());
        }
        let Some(unit_name) = record_unit_name(&record).map(str::to_string) else {
            return Ok(String::new());
        };
        let unit = format!("--unit={unit_name}");
        let res = self.run_cmd(&["journalctl", "--no-pager", "--output=cat", &unit]);
        if res.returncode != 0 {
            let detail = redact_secret_material(res.stderr.trim());
            let suffix = if detail.is_empty() {
                "journalctl failed"
            } else {
                &detail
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
        let Some(record) = self.store.read_record_locked(remote_id)? else {
            return Ok(LogPage::unavailable("no durable execution record"));
        };
        if record_secret_bearing(&record) {
            return Ok(LogPage::unavailable(OUTPUT_SUPPRESSED));
        }
        let Some(unit_name) = record_unit_name(&record).map(str::to_string) else {
            return Ok(LogPage::unavailable("execution record has no unit"));
        };
        let max_lines = limit.max(1);
        let mut args = vec![
            "journalctl".into(),
            "--no-pager".into(),
            "--output=json".into(),
            "--all".into(),
            format!("--unit={unit_name}"),
            format!("--lines={max_lines}"),
        ];
        if !after.is_empty() {
            args.push(format!("--after-cursor={after}"));
            args.push("--lines=all".into());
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
                "journalctl failed".into()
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
        if let Some(ref host_override) = self.cfg.local_host_override {
            let opt = (!host_override.is_empty()).then_some(host_override.as_str());
            Ok(parse_journal_json_with_host(&redacted, 0, opt))
        } else {
            Ok(parse_journal_json(&redacted, 0))
        }
    }

    fn process_status(&self, remote_id: &str) -> Result<Value, ExecutorError> {
        let Some(record) = self.store.read_record_locked(remote_id)? else {
            return Ok(
                json!({"remote_id": remote_id, "observed": false, "detail": "no durable execution record"}),
            );
        };
        if record_secret_bearing(&record) {
            return Ok(
                json!({"remote_id": remote_id, "observed": false, "detail": OUTPUT_SUPPRESSED, "output_suppressed": true}),
            );
        }
        let Some(unit_name) = record_unit_name(&record) else {
            return Ok(
                json!({"remote_id": remote_id, "observed": false, "detail": "execution record has no unit"}),
            );
        };
        let (outcome, props, detail) = self.show_unit(unit_name);
        if outcome != UnitOutcome::Present {
            let label = if outcome == UnitOutcome::Missing {
                "missing"
            } else {
                "unavailable"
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
        let pids = (!control_group.is_empty())
            .then(|| self.cgroup_pids_reader.read_cgroup_pids(&control_group))
            .flatten();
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
            "process_count": pids.as_ref().map(Vec::len),
            "pids": pids,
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
        Box::pin(spawn_exec("systemd exec task", move || {
            this.exec_in_workload_sync(&rid, command, timeout_s)
        }))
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
                _ => SystemdCommandResult::error("unknown cmd"),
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

        let spec = json_object(json!({
            "entrypoint": "python train.py --lr $LR",
            "submission_id": "sd-job-1",
            "environment": {"LR": "1e-4", "JAX_COORDINATOR_ADDRESS": "192.0.2.10:12345"},
            "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
            "metadata": {"eyvan_workload_id": "sd-job-1"},
        }));
        let ctx = MutationModel {
            idempotency_key: "sd-k1".to_string(),
            generation: 1,
            fencing_token: "tok-1".to_string(),
            correlation_id: None,
        };

        let remote_id = exec.submit(spec, ctx.clone()).await.unwrap();
        assert_eq!(remote_id, "sd-job-1");
        let unit = systemd_unit_name(&remote_id).unwrap();

        // Verify `$LR` was escaped to `$$LR` and the shell wraps SIGUSR1 safely in systemd-run argv
        let launch_cmd = fake.commands.lock().unwrap()[0].clone();
        assert_eq!(
            launch_cmd.last().unwrap(),
            "trap ':' USR1; python train.py --lr $$LR"
        );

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
        let secret_spec = json_object(json!({
            "entrypoint": "python -m eyvan.worker.runtime.dependency_entry --setup '{\"pct\": \"100%\"}' -- echo ok",
            "submission_id": "sd-secret-1",
            "environment": {
                "NORMAL_VAR": "ok",
                "EYVAN_SECRET_API_KEY": "eyvs1.supersecret.value123"
            },
            "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
            "metadata": {"eyvan_workload_id": "sd-secret-1"},
        }));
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
        let ban_spec = json_object(json!({
            "entrypoint": "echo fail",
            "submission_id": "sd-ban-1",
            "environment": {},
            "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
            "metadata": {"eyvan_workload_id": "sd-ban-1"},
        }));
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
                    let spec = json_object(json!({
                        "entrypoint": "echo hi",
                        "submission_id": format!("starve-{idx}"),
                        "environment": {},
                        "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
                        "metadata": {"eyvan_workload_id": format!("starve-{idx}")},
                    }));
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
