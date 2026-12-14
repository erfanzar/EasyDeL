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
use eyvan_common::signal::shutdown_signal;
use serde_json::Value;

use eyvan_native_worker::auth::BearerAuthenticator;
use eyvan_native_worker::executor::{validate_strict_env_entry, ExecutionBackend};
use eyvan_native_worker::local_process::LocalProcessExecutor;
use eyvan_native_worker::models::AgentBuild;
use eyvan_native_worker::server::{build_router, AppState};
use eyvan_native_worker::stage_executor::{parse_stage_sources, LocalAssetStageExecutor};
use eyvan_native_worker::systemd_transient::{SystemdConfig, SystemdTransientServiceExecutor};

const DEFAULT_WORKLOAD_DIR: &str = "/var/lib/eyvan/workload";

#[derive(Parser, Debug)]
#[command(
    name = "eyvan-native-worker",
    version,
    about = "Run an Eyvan native execution worker (static Rust host daemon)"
)]
struct Args {
    #[arg(long)]
    host: Option<String>,
    #[arg(long)]
    port: Option<u16>,
    #[arg(long)]
    state_dir: Option<PathBuf>,
    #[arg(long)]
    secret: Option<String>,
    #[arg(long)]
    secret_file: Option<PathBuf>,
    #[arg(long)]
    runtime_env_file: Option<PathBuf>,
    #[arg(long)]
    systemd_transient: bool,
    #[arg(long)]
    callable_shim: Option<PathBuf>,
    #[arg(long)]
    python_bin: Option<String>,
    #[arg(long)]
    stage_dir: Option<PathBuf>,
    #[arg(long)]
    stage_sources: Option<String>,
    #[arg(long)]
    mtls_mode: Option<String>,
    #[arg(long)]
    mtls_trust_bundle: Option<String>,
    #[arg(long)]
    mtls_certificate: Option<String>,
    #[arg(long)]
    mtls_private_key: Option<String>,
}

fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|s| !s.trim().is_empty())
}

fn env_bool(name: &str, default: bool) -> Result<bool, String> {
    match std::env::var(name) {
        Err(_) => Ok(default),
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Ok(true),
            "0" | "false" | "no" | "off" => Ok(false),
            _ => Err(format!("{name} must be a boolean value")),
        },
    }
}

fn load_runtime_environment(path: &Path) -> Result<BTreeMap<String, String>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("could not read native worker runtime environment file: {e}"))?;
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("could not read native worker runtime environment file: {e}"))?;
    let obj = val
        .as_object()
        .ok_or("native worker runtime environment must be a mapping")?;
    let mut out = BTreeMap::new();
    for (k, v) in obj {
        let s = v.as_str().ok_or_else(|| {
            format!("native worker runtime environment is invalid: {k:?} must be a string")
        })?;
        validate_strict_env_entry(k, s, "native worker runtime ").map_err(|e| e.to_string())?;
        out.insert(k.clone(), s.to_string());
    }
    Ok(out)
}

fn base_systemd_environment(runtime_env: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let wd = std::env::var("EYVAN_NATIVE_WORKLOAD_DIRECTORY")
        .unwrap_or_else(|_| DEFAULT_WORKLOAD_DIR.to_string());
    let user = std::env::var("EYVAN_NATIVE_WORKLOAD_USER")
        .unwrap_or_else(|_| "eyvan-workload".to_string());
    let mut env = BTreeMap::from([(
        "TPU_LOG_DIR".into(),
        std::env::var("TPU_LOG_DIR").unwrap_or_else(|_| format!("{wd}/tpu_logs")),
    )]);
    env.extend(runtime_env.iter().map(|(k, v)| (k.clone(), v.clone())));
    for (k, v) in [
        ("HOME", wd.clone()),
        ("LOGNAME", user.clone()),
        ("PATH", std::env::var("PATH").unwrap_or_else(|_| "/opt/eyvan-native/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin".into())),
        ("USER", user),
        ("VIRTUAL_ENV", std::env::var("VIRTUAL_ENV").unwrap_or_else(|_| "/opt/eyvan-native/venv".into())),
        ("XDG_CACHE_HOME", std::env::var("XDG_CACHE_HOME").unwrap_or_else(|_| format!("{wd}/.cache"))),
    ] {
        env.insert(k.into(), v);
    }
    env
}

fn default_state_dir(systemd: bool) -> PathBuf {
    let (sub, key) = if systemd {
        ("systemd-runtime", "EYVAN_SYSTEMD_RUNTIME_DIR")
    } else {
        ("runtime", "EYVAN_LOCAL_RUNTIME_DIR")
    };
    if let Some(dir) = env_nonempty(key) {
        return PathBuf::from(dir);
    }
    if let Some(agent) = env_nonempty("EYVAN_AGENT_STATE_DIR") {
        return PathBuf::from(agent).join(sub);
    }
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into()))
        .join(".local/state/eyvan")
        .join(sub)
}

fn resolve_stager(args: &Args) -> Result<Option<Arc<LocalAssetStageExecutor>>, String> {
    let default_root = PathBuf::from(
        std::env::var("EYVAN_NATIVE_WORKLOAD_DIRECTORY")
            .unwrap_or_else(|_| DEFAULT_WORKLOAD_DIR.to_string()),
    )
    .join("stages");
    if args.stage_sources.is_none() && args.stage_dir.is_none() {
        return Ok(LocalAssetStageExecutor::from_environment(default_root)?.map(Arc::new));
    }
    let allowed = parse_stage_sources(
        &args
            .stage_sources
            .clone()
            .unwrap_or_else(|| std::env::var("EYVAN_CELL_STAGE_SOURCES").unwrap_or_default()),
    );
    if allowed.is_empty() {
        return Ok(None);
    }
    let root = args
        .stage_dir
        .clone()
        .or_else(|| env_nonempty("EYVAN_CELL_STAGE_DIR").map(PathBuf::from))
        .unwrap_or(default_root);
    let abs = if root.is_absolute() {
        root
    } else {
        std::env::current_dir()
            .map_err(|e| format!("cannot resolve stage dir: {e}"))?
            .join(root)
    };
    Ok(Some(Arc::new(LocalAssetStageExecutor::new(abs, allowed)?)))
}

fn run() -> Result<(), (u8, String)> {
    let args = Args::parse();
    let cfg_err = |msg: String| (2u8, msg);
    let run_err = |msg: String| (1u8, msg);

    let host = args
        .host
        .clone()
        .or_else(|| env_nonempty("EYVAN_NATIVE_WORKER_HOST"))
        .unwrap_or_else(|| "0.0.0.0".into());
    let port: u16 = match args.port {
        Some(p) if p > 0 => p,
        Some(_) => return Err(cfg_err("--port must be between 1 and 65535".into())),
        None => match env_nonempty("EYVAN_NATIVE_WORKER_PORT") {
            Some(raw) => raw
                .trim()
                .parse::<u16>()
                .ok()
                .filter(|&p| p > 0)
                .ok_or_else(|| {
                    cfg_err("EYVAN_NATIVE_WORKER_PORT must be between 1 and 65535".into())
                })?,
            None => 8100,
        },
    };
    if args.secret.is_some() && args.secret_file.is_some() {
        return Err(cfg_err("set only one of --secret or --secret-file".into()));
    }
    let mtls_mode = args
        .mtls_mode
        .clone()
        .or_else(|| std::env::var("EYVAN_MUTUAL_TLS_MODE").ok())
        .unwrap_or_else(|| "off".into())
        .trim()
        .to_ascii_lowercase();
    if mtls_mode != "off" {
        return Err(cfg_err(format!("unsupported --mtls-mode {mtls_mode:?} in this standalone build (place TLS terminator or use off)")));
    }
    let _ = (
        &args.mtls_trust_bundle,
        &args.mtls_certificate,
        &args.mtls_private_key,
    );
    let systemd_exit_type_cgroup =
        env_bool("EYVAN_SYSTEMD_EXIT_TYPE_CGROUP", false).map_err(cfg_err)?;

    let env_secret = std::env::var("EYVAN_NATIVE_WORKER_SECRET").ok();
    unsafe {
        std::env::remove_var("EYVAN_NATIVE_WORKER_SECRET");
    }

    let secret = if let Some(ref path) = args.secret_file {
        let contents = fs::read_to_string(path)
            .map_err(|e| cfg_err(format!("could not read --secret-file: {e}")))?
            .trim()
            .to_string();
        if let Err(e) = fs::remove_file(path) {
            eprintln!(
                "warning: could not remove native worker secret file {}: {e}",
                path.display()
            );
        }
        Some(contents)
    } else {
        args.secret.clone().or(env_secret)
    };
    let secret = secret.filter(|s| !s.trim().is_empty()).ok_or_else(|| {
        cfg_err("a native worker requires a bearer credential: pass --secret, --secret-file, or set EYVAN_NATIVE_WORKER_SECRET".into())
    })?;
    let auth = BearerAuthenticator::new(&secret).map_err(cfg_err)?;

    let runtime_env = match args.runtime_env_file {
        Some(ref path) if args.systemd_transient => {
            load_runtime_environment(path).map_err(cfg_err)?
        }
        Some(_) => {
            return Err(cfg_err(
                "native worker runtime environment requires --systemd-transient".into(),
            ))
        }
        None => BTreeMap::new(),
    };
    let state_dir = args
        .state_dir
        .clone()
        .or_else(|| env_nonempty("EYVAN_NATIVE_WORKER_STATE_DIR").map(PathBuf::from))
        .unwrap_or_else(|| default_state_dir(args.systemd_transient));
    let stager = resolve_stager(&args).map_err(cfg_err)?;

    let executor: Arc<dyn ExecutionBackend> = if args.systemd_transient {
        let wd = PathBuf::from(
            std::env::var("EYVAN_NATIVE_WORKLOAD_DIRECTORY")
                .unwrap_or_else(|_| DEFAULT_WORKLOAD_DIR.into()),
        );
        Arc::new(
            SystemdTransientServiceExecutor::new(SystemdConfig {
                state_dir,
                use_exit_type_cgroup: systemd_exit_type_cgroup,
                workload_user: env_nonempty("EYVAN_NATIVE_WORKLOAD_USER")
                    .or_else(|| Some("eyvan-workload".into())),
                workload_group: env_nonempty("EYVAN_NATIVE_WORKLOAD_GROUP")
                    .or_else(|| Some("eyvan-workload".into())),
                workload_directory: Some(wd),
                base_environment: base_systemd_environment(&runtime_env),
                callable_shim: args.callable_shim.clone(),
                python_bin: args.python_bin.clone(),
                local_host_override: None,
            })
            .map_err(|e| run_err(format!("failed to initialize systemd executor: {e}")))?,
        )
    } else {
        Arc::new(
            LocalProcessExecutor::new(
                state_dir,
                args.callable_shim.clone(),
                args.python_bin.clone(),
            )
            .map_err(|e| run_err(format!("failed to initialize local process executor: {e}")))?,
        )
    };

    let bind_addr: SocketAddr = format!("{host}:{port}")
        .parse()
        .map_err(|e| cfg_err(format!("invalid bind address {host}:{port}: {e}")))?;
    let app_state = AppState {
        auth,
        build: AgentBuild::for_current_binary(),
        executor: Arc::clone(&executor),
        stager,
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| run_err(format!("failed to start async runtime: {e}")))?;
    runtime
        .block_on(async move {
            let listener = tokio::net::TcpListener::bind(bind_addr)
                .await
                .map_err(|e| format!("could not bind {bind_addr}: {e}"))?;
            axum::serve(listener, build_router(app_state))
                .with_graceful_shutdown(shutdown_signal())
                .await
                .map_err(|e| format!("server failed: {e}"))?;
            executor.shutdown().await;
            Ok::<(), String>(())
        })
        .map_err(run_err)
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err((code, msg)) => {
            eprintln!("error: {msg}");
            ExitCode::from(code)
        }
    }
}
