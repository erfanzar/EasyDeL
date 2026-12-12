// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! CLI entrypoint for `eyvan-native-worker`.

use std::collections::BTreeMap;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::Parser;
use serde_json::Value;

use eyvan_native_worker::auth::BearerAuthenticator;
use eyvan_native_worker::executor::{is_valid_shell_identifier, ExecutionBackend};
use eyvan_native_worker::local_process::LocalProcessExecutor;
use eyvan_native_worker::models::AgentBuild;
use eyvan_native_worker::server::{build_router, AppState};
use eyvan_native_worker::stage_executor::{parse_stage_sources, LocalAssetStageExecutor};
use eyvan_native_worker::systemd_transient::{SystemdConfig, SystemdTransientServiceExecutor};

const DEFAULT_WORKLOAD_DIRECTORY: &str = "/var/lib/eyvan/workload";

#[derive(Parser, Debug)]
#[command(
    name = "eyvan-native-worker",
    version,
    about = "Run an Eyvan native execution worker (static Rust host daemon)"
)]
struct Args {
    /// Listen address (falls back to EYVAN_NATIVE_WORKER_HOST, then 0.0.0.0).
    #[arg(long)]
    host: Option<String>,

    /// Listen TCP port (falls back to EYVAN_NATIVE_WORKER_PORT, then 8100).
    #[arg(long)]
    port: Option<u16>,

    /// Durable execution state directory (falls back to EYVAN_NATIVE_WORKER_STATE_DIR).
    #[arg(long)]
    state_dir: Option<PathBuf>,

    /// Bearer authentication secret (mutually exclusive with --secret-file; falls back to EYVAN_NATIVE_WORKER_SECRET).
    #[arg(long)]
    secret: Option<String>,

    /// One-use file containing the bearer secret; unlinked immediately after read.
    #[arg(long)]
    secret_file: Option<PathBuf>,

    /// JSON file containing operator-owned fleet workload environment variables (--systemd-transient only).
    #[arg(long)]
    runtime_env_file: Option<PathBuf>,

    /// Execute workloads as cgroup-contained transient systemd services (Linux production mode).
    #[arg(long)]
    systemd_transient: bool,

    /// Optional path to stdlib-only Python callable_shim.py for cloudpickle callable workloads.
    #[arg(long)]
    callable_shim: Option<PathBuf>,

    /// Optional explicit Python interpreter path used when rewriting bare `python` invocations.
    #[arg(long)]
    python_bin: Option<String>,

    /// Optional directory override for managed cell staging (falls back to EYVAN_CELL_STAGE_DIR).
    #[arg(long)]
    stage_dir: Option<PathBuf>,

    /// Optional comma/whitespace-separated stage source allowlist override (falls back to EYVAN_CELL_STAGE_SOURCES).
    #[arg(long)]
    stage_sources: Option<String>,

    /// Mutual TLS mode (falls back to EYVAN_MUTUAL_TLS_MODE, default off).
    #[arg(long)]
    mtls_mode: Option<String>,

    /// Mutual TLS trust bundle path (falls back to EYVAN_MUTUAL_TLS_TRUST_BUNDLE).
    #[arg(long)]
    mtls_trust_bundle: Option<String>,

    /// Mutual TLS certificate path (falls back to EYVAN_MUTUAL_TLS_CERTIFICATE).
    #[arg(long)]
    mtls_certificate: Option<String>,

    /// Mutual TLS private key path (falls back to EYVAN_MUTUAL_TLS_PRIVATE_KEY).
    #[arg(long)]
    mtls_private_key: Option<String>,
}

fn env_bool(name: &str, default: bool) -> Result<bool, String> {
    let Ok(val) = std::env::var(name) else {
        return Ok(default);
    };
    match val.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(format!("{name} must be a boolean value")),
    }
}

fn load_runtime_environment(path: &Path) -> Result<BTreeMap<String, String>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("could not read native worker runtime environment file: {e}"))?;
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("could not read native worker runtime environment file: {e}"))?;
    let Some(obj) = val.as_object() else {
        return Err("native worker runtime environment must be a mapping".to_string());
    };
    let mut out = BTreeMap::new();
    for (k, v) in obj {
        if !is_valid_shell_identifier(k) {
            return Err(format!(
                "native worker runtime environment is invalid: {k:?} is not a valid shell identifier"
            ));
        }
        let Some(s) = v.as_str() else {
            return Err(format!(
                "native worker runtime environment is invalid: {k:?} must be a string"
            ));
        };
        if s.contains('\0') || s.contains('\n') || s.contains('\r') {
            return Err(format!(
                "native worker runtime environment is invalid: {k:?} contains forbidden characters"
            ));
        }
        out.insert(k.clone(), s.to_string());
    }
    Ok(out)
}

fn base_systemd_environment(runtime_env: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let workload_directory = std::env::var("EYVAN_NATIVE_WORKLOAD_DIRECTORY")
        .unwrap_or_else(|_| DEFAULT_WORKLOAD_DIRECTORY.to_string());
    let workload_user = std::env::var("EYVAN_NATIVE_WORKLOAD_USER")
        .unwrap_or_else(|_| "eyvan-workload".to_string());
    let mut env = BTreeMap::new();
    env.insert(
        "TPU_LOG_DIR".to_string(),
        std::env::var("TPU_LOG_DIR").unwrap_or_else(|_| format!("{workload_directory}/tpu_logs")),
    );
    for (k, v) in runtime_env {
        env.insert(k.clone(), v.clone());
    }
    env.insert("HOME".to_string(), workload_directory.clone());
    env.insert("LOGNAME".to_string(), workload_user.clone());
    env.insert(
        "PATH".to_string(),
        std::env::var("PATH").unwrap_or_else(|_| {
            "/opt/eyvan-native/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
                .to_string()
        }),
    );
    env.insert("USER".to_string(), workload_user);
    env.insert(
        "VIRTUAL_ENV".to_string(),
        std::env::var("VIRTUAL_ENV").unwrap_or_else(|_| "/opt/eyvan-native/venv".to_string()),
    );
    env.insert(
        "XDG_CACHE_HOME".to_string(),
        std::env::var("XDG_CACHE_HOME").unwrap_or_else(|_| format!("{workload_directory}/.cache")),
    );
    env
}

fn default_state_dir(systemd_transient: bool) -> PathBuf {
    let primary = if systemd_transient {
        std::env::var("EYVAN_SYSTEMD_RUNTIME_DIR").ok()
    } else {
        std::env::var("EYVAN_LOCAL_RUNTIME_DIR").ok()
    };
    if let Some(dir) = primary.filter(|s| !s.trim().is_empty()) {
        return PathBuf::from(dir);
    }
    if let Ok(agent_dir) = std::env::var("EYVAN_AGENT_STATE_DIR") {
        if !agent_dir.trim().is_empty() {
            return PathBuf::from(agent_dir).join(if systemd_transient {
                "systemd-runtime"
            } else {
                "runtime"
            });
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home)
        .join(".local")
        .join("state")
        .join("eyvan")
        .join(if systemd_transient {
            "systemd-runtime"
        } else {
            "runtime"
        })
}

fn resolve_stager(args: &Args) -> Result<Option<Arc<LocalAssetStageExecutor>>, String> {
    let workload_directory = std::env::var("EYVAN_NATIVE_WORKLOAD_DIRECTORY")
        .unwrap_or_else(|_| DEFAULT_WORKLOAD_DIRECTORY.to_string());
    let default_root = PathBuf::from(&workload_directory).join("stages");

    if let Some(ref raw_sources) = args.stage_sources {
        let allowed = parse_stage_sources(raw_sources);
        if allowed.is_empty() {
            return Ok(None);
        }
        let root = args
            .stage_dir
            .clone()
            .or_else(|| {
                std::env::var("EYVAN_CELL_STAGE_DIR")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from)
            })
            .unwrap_or(default_root);
        let abs = if root.is_absolute() {
            root
        } else {
            std::env::current_dir()
                .map_err(|e| format!("cannot resolve stage dir: {e}"))?
                .join(root)
        };
        return Ok(Some(Arc::new(LocalAssetStageExecutor::new(abs, allowed)?)));
    }

    let env_stager = if let Some(ref explicit_dir) = args.stage_dir {
        let raw_sources = std::env::var("EYVAN_CELL_STAGE_SOURCES").unwrap_or_default();
        let allowed = parse_stage_sources(&raw_sources);
        if allowed.is_empty() {
            None
        } else {
            let abs = if explicit_dir.is_absolute() {
                explicit_dir.clone()
            } else {
                std::env::current_dir()
                    .map_err(|e| format!("cannot resolve stage dir: {e}"))?
                    .join(explicit_dir)
            };
            Some(LocalAssetStageExecutor::new(abs, allowed)?)
        }
    } else {
        LocalAssetStageExecutor::from_environment(default_root)?
    };
    Ok(env_stager.map(Arc::new))
}

fn main() -> ExitCode {
    let args = Args::parse();

    let host = args
        .host
        .clone()
        .or_else(|| {
            std::env::var("EYVAN_NATIVE_WORKER_HOST")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or_else(|| "0.0.0.0".to_string());
    let port: u16 = match args.port {
        Some(p) if p > 0 => p,
        Some(_) => {
            eprintln!("error: --port must be between 1 and 65535");
            return ExitCode::from(2);
        }
        None => match std::env::var("EYVAN_NATIVE_WORKER_PORT") {
            Ok(raw) if !raw.trim().is_empty() => match raw.trim().parse::<u16>() {
                Ok(p) if p > 0 => p,
                _ => {
                    eprintln!("error: EYVAN_NATIVE_WORKER_PORT must be between 1 and 65535");
                    return ExitCode::from(2);
                }
            },
            _ => 8100,
        },
    };

    if args.secret.is_some() && args.secret_file.is_some() {
        eprintln!("error: set only one of --secret or --secret-file");
        return ExitCode::from(2);
    }

    let mtls_mode = args
        .mtls_mode
        .clone()
        .or_else(|| std::env::var("EYVAN_MUTUAL_TLS_MODE").ok())
        .unwrap_or_else(|| "off".to_string())
        .trim()
        .to_ascii_lowercase();
    if mtls_mode != "off" {
        eprintln!(
            "error: unsupported --mtls-mode {mtls_mode:?} in this standalone build (place TLS terminator or use off)"
        );
        return ExitCode::from(2);
    }
    let _ = (
        &args.mtls_trust_bundle,
        &args.mtls_certificate,
        &args.mtls_private_key,
    );

    let systemd_exit_type_cgroup = match env_bool("EYVAN_SYSTEMD_EXIT_TYPE_CGROUP", false) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::from(2);
        }
    };

    // Read secret before constructing tokio runtime and scrub env var immediately.
    let env_secret = std::env::var("EYVAN_NATIVE_WORKER_SECRET").ok();
    // Safe: single-threaded before tokio runtime startup.
    unsafe {
        std::env::remove_var("EYVAN_NATIVE_WORKER_SECRET");
    }

    let secret = if let Some(ref secret_path) = args.secret_file {
        let contents = match fs::read_to_string(secret_path) {
            Ok(s) => s.trim().to_string(),
            Err(err) => {
                eprintln!("error: could not read --secret-file: {err}");
                return ExitCode::from(2);
            }
        };
        if let Err(err) = fs::remove_file(secret_path) {
            eprintln!(
                "warning: could not remove native worker secret file {}: {err}",
                secret_path.display()
            );
        }
        Some(contents)
    } else {
        args.secret.clone().or(env_secret)
    };

    let Some(secret) = secret.filter(|s| !s.trim().is_empty()) else {
        eprintln!(
            "error: a native worker requires a bearer credential: pass --secret, --secret-file, or set EYVAN_NATIVE_WORKER_SECRET"
        );
        return ExitCode::from(2);
    };

    let auth = match BearerAuthenticator::new(&secret) {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::from(2);
        }
    };

    let runtime_env = if let Some(ref path) = args.runtime_env_file {
        if !args.systemd_transient {
            eprintln!("error: native worker runtime environment requires --systemd-transient");
            return ExitCode::from(2);
        }
        match load_runtime_environment(path) {
            Ok(env) => env,
            Err(msg) => {
                eprintln!("error: {msg}");
                return ExitCode::from(2);
            }
        }
    } else {
        BTreeMap::new()
    };

    let state_dir = args
        .state_dir
        .clone()
        .or_else(|| {
            std::env::var("EYVAN_NATIVE_WORKER_STATE_DIR")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| default_state_dir(args.systemd_transient));

    let stager = match resolve_stager(&args) {
        Ok(s) => s,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::from(2);
        }
    };

    let executor: Arc<dyn ExecutionBackend> = if args.systemd_transient {
        let base_environment = base_systemd_environment(&runtime_env);
        let workload_user = std::env::var("EYVAN_NATIVE_WORKLOAD_USER")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| Some("eyvan-workload".to_string()));
        let workload_group = std::env::var("EYVAN_NATIVE_WORKLOAD_GROUP")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| Some("eyvan-workload".to_string()));
        let workload_directory = PathBuf::from(
            std::env::var("EYVAN_NATIVE_WORKLOAD_DIRECTORY")
                .unwrap_or_else(|_| DEFAULT_WORKLOAD_DIRECTORY.to_string()),
        );
        match SystemdTransientServiceExecutor::new(SystemdConfig {
            state_dir,
            use_exit_type_cgroup: systemd_exit_type_cgroup,
            workload_user,
            workload_group,
            workload_directory: Some(workload_directory),
            base_environment,
            callable_shim: args.callable_shim.clone(),
            python_bin: args.python_bin.clone(),
            local_host_override: None,
        }) {
            Ok(exec) => Arc::new(exec),
            Err(err) => {
                eprintln!("error: failed to initialize systemd executor: {err}");
                return ExitCode::from(1);
            }
        }
    } else {
        match LocalProcessExecutor::new(
            state_dir,
            args.callable_shim.clone(),
            args.python_bin.clone(),
        ) {
            Ok(exec) => Arc::new(exec),
            Err(err) => {
                eprintln!("error: failed to initialize local process executor: {err}");
                return ExitCode::from(1);
            }
        }
    };

    let bind_addr: SocketAddr = match format!("{host}:{port}").parse() {
        Ok(a) => a,
        Err(err) => {
            eprintln!("error: invalid bind address {host}:{port}: {err}");
            return ExitCode::from(2);
        }
    };

    let build = AgentBuild::for_current_binary();
    let app_state = AppState {
        auth,
        build,
        executor: Arc::clone(&executor),
        stager,
    };

    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("error: failed to start async runtime: {err}");
            return ExitCode::from(1);
        }
    };

    let exit_result = runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(bind_addr)
            .await
            .map_err(|e| format!("could not bind {bind_addr}: {e}"))?;
        let app = build_router(app_state);
        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown_signal())
            .await
            .map_err(|e| format!("server failed: {e}"))?;
        executor.shutdown().await;
        Ok::<(), String>(())
    });

    match exit_result {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(1)
        }
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
}
