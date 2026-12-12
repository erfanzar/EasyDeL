// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Structured log records, journald JSON parsing, and DR-0002 cursor codec.
//!
//! Matches `eyvan.worker.runtime.log_records` wire shapes and validation rules.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::net::UdpSocket;
use std::sync::OnceLock;

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use time::OffsetDateTime;

pub const LOG_CURSOR_PREFIX: &str = "eyvan-log-v2.";
pub const LOG_CURSOR_VERSION: u64 = 2;
pub const LOG_CURSOR_MAX_BYTES: usize = 16 * 1024 * 1024;
pub const LOG_CURSOR_MAX_ENTRIES: usize = 10_000;
pub const LOG_CURSOR_MAX_VALUE_BYTES: usize = 8 * 1024 * 1024;

pub const CURSOR_KIND_WORKLOAD_LOG: &str = "workload-log";
pub const CURSOR_MODE_LIVE: &str = "live";
pub const CURSOR_MODE_ARCHIVE: &str = "archive";
pub const LOG_CURSOR_V2_EMISSION_ENV: &str = "EYVAN_LOG_CURSOR_V2_EMISSION_ENABLED";

pub const CURSOR_MALFORMED: &str = "cursor_malformed";
pub const CURSOR_TOO_LARGE: &str = "cursor_too_large";
pub const CURSOR_LEAF_TOO_LARGE: &str = "cursor_leaf_too_large";
pub const CURSOR_TOO_MANY_POSITIONS: &str = "cursor_too_many_positions";
pub const CURSOR_DUPLICATE_KEY: &str = "cursor_duplicate_key";
pub const CURSOR_UNKNOWN_FIELD: &str = "cursor_unknown_field";
pub const CURSOR_MISSING_FIELD: &str = "cursor_missing_field";
pub const CURSOR_UNSUPPORTED_VERSION: &str = "cursor_unsupported_version";
pub const CURSOR_UNKNOWN_KIND: &str = "cursor_unknown_kind";
pub const CURSOR_UNKNOWN_MODE: &str = "cursor_unknown_mode";
pub const CURSOR_INVALID_ATTEMPT: &str = "cursor_invalid_attempt";
pub const CURSOR_INVALID_RANK: &str = "cursor_invalid_rank";
pub const CURSOR_DUPLICATE_RANK: &str = "cursor_duplicate_rank";
pub const CURSOR_INVALID_POSITION: &str = "cursor_invalid_position";
pub const CURSOR_RESET_REQUIRED: &str = "cursor_reset_required";
pub const CURSOR_ATTEMPT_CHANGED: &str = "cursor_attempt_changed";
pub const CURSOR_TOPOLOGY_CHANGED: &str = "cursor_topology_changed";
pub const CURSOR_KIND_MISMATCH: &str = "cursor_kind_mismatch";
pub const CURSOR_MODE_MISMATCH: &str = "cursor_mode_mismatch";
pub const CURSOR_WORKLOAD_MISMATCH: &str = "cursor_workload_mismatch";
pub const CURSOR_UNKNOWN_RANK: &str = "cursor_unknown_rank";

const ROUTINE_UNIT_LINES: &[&str] = &[
    "Started ",
    "Starting ",
    "Stopped ",
    "Stopping ",
    "Finished ",
    "Deactivated successfully",
    "Consumed ",
];

const ROUTINE_PROCESS_LINES: &[&str] = &[
    "PyTorch was not found. Models won't be available and only tokenizers, configuration and file/data utilities can be used.",
    "please install `torch` (cpu) if you want to use `AutoEasyDeLModel*.from_torch_pretrained`",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LogStream {
    Stdout,
    Stderr,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogRecord {
    pub message: String,
    pub stream: LogStream,
    pub timestamp: Option<String>,
    pub cursor: String,
    pub rank: i64,
    pub pid: Option<i64>,
    pub host: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogPage {
    pub records: Vec<LogRecord>,
    pub next_cursor: String,
    pub unavailable: bool,
    pub detail: String,
    pub truncated_ranks: Vec<i64>,
}

impl LogPage {
    pub fn empty(next_cursor: impl Into<String>) -> Self {
        Self {
            records: Vec::new(),
            next_cursor: next_cursor.into(),
            unavailable: false,
            detail: String::new(),
            truncated_ranks: Vec::new(),
        }
    }

    pub fn unavailable(detail: impl Into<String>) -> Self {
        Self {
            records: Vec::new(),
            next_cursor: String::new(),
            unavailable: true,
            detail: detail.into(),
            truncated_ranks: Vec::new(),
        }
    }
}

/// Map a journald `PRIORITY` string or integer to a `LogStream`.
pub fn stream_for_priority(priority: Option<&Value>) -> LogStream {
    let text = match priority {
        Some(Value::String(s)) => s.trim().to_string(),
        Some(Value::Number(n)) => n.to_string(),
        _ => return LogStream::Unknown,
    };
    match text.as_str() {
        "0" | "1" | "2" | "3" | "4" => LogStream::Stderr,
        "5" | "6" | "7" => LogStream::Stdout,
        _ => LogStream::Unknown,
    }
}

fn contains_unit_chatter(message: &str) -> bool {
    let mut search = message;
    while let Some(pos) = search.find(".service: ") {
        let after = &search[pos + ".service: ".len()..];
        if ROUTINE_UNIT_LINES
            .iter()
            .any(|prefix| after.starts_with(prefix.trim()))
        {
            return true;
        }
        search = after;
    }
    false
}

fn is_routine_unit_chatter(entry: &serde_json::Map<String, Value>) -> bool {
    let identifier = entry
        .get("SYSLOG_IDENTIFIER")
        .or_else(|| entry.get("_COMM"))
        .and_then(Value::as_str);
    if identifier != Some("systemd") {
        return false;
    }
    let message = entry.get("MESSAGE").and_then(Value::as_str).unwrap_or("");
    ROUTINE_UNIT_LINES.iter().any(|p| message.starts_with(p)) || contains_unit_chatter(message)
}

fn local_worker_address() -> Option<&'static str> {
    static CACHE: OnceLock<Option<String>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
            // Routing-table probe only (UDP connect sends zero packets).
            socket.connect("192.0.2.1:80").ok()?;
            let ip = socket.local_addr().ok()?.ip().to_string();
            if ip.is_empty() {
                None
            } else {
                Some(ip)
            }
        })
        .as_deref()
}

/// Format journald `__REALTIME_TIMESTAMP` (microseconds since Unix epoch) as ISO-8601 UTC.
pub fn microseconds_to_iso(value: Option<&Value>) -> Option<String> {
    let raw = match value? {
        Value::String(s) => s.trim().to_string(),
        Value::Number(n) => n.to_string(),
        _ => return None,
    };
    let micros: i128 = raw.parse().ok()?;
    let dt = OffsetDateTime::from_unix_timestamp_nanos(micros.checked_mul(1_000)?).ok()?;
    let year = dt.year();
    let month = dt.month() as u8;
    let day = dt.day();
    let hour = dt.hour();
    let minute = dt.minute();
    let second = dt.second();
    let subsec_micros = dt.microsecond();
    if subsec_micros == 0 {
        Some(format!(
            "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}+00:00"
        ))
    } else {
        Some(format!(
            "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{subsec_micros:06}+00:00"
        ))
    }
}

fn optional_i64(value: Option<&Value>) -> Option<i64> {
    match value? {
        Value::Number(n) => n.as_i64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// Parse `journalctl --output=json` output into a `LogPage`, matching
/// `eyvan.worker.runtime.log_records.parse_journal_json`.
pub fn parse_journal_json(payload: &str, rank: i64) -> LogPage {
    parse_journal_json_with_host(payload, rank, local_worker_address())
}

/// Parse `journalctl --output=json` output with an explicit local host override
/// (used by deterministic unit tests).
pub fn parse_journal_json_with_host(
    payload: &str,
    rank: i64,
    local_host_override: Option<&str>,
) -> LogPage {
    let mut records = Vec::new();
    let mut cursor = String::new();

    for line in payload.lines() {
        let stripped = line.trim();
        if stripped.is_empty() {
            continue;
        }
        let parsed: Value = match serde_json::from_str(stripped) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let Some(entry) = parsed.as_object() else {
            continue;
        };
        let message = match entry.get("MESSAGE") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(arr)) => {
                let bytes: Vec<u8> = arr
                    .iter()
                    .filter_map(|v| v.as_u64().and_then(|n| u8::try_from(n).ok()))
                    .collect();
                String::from_utf8_lossy(&bytes).into_owned()
            }
            _ => continue,
        };
        if let Some(c) = entry.get("__CURSOR") {
            cursor = match c {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
        }
        if is_routine_unit_chatter(entry) {
            continue;
        }
        if ROUTINE_PROCESS_LINES.contains(&message.as_str()) {
            continue;
        }
        let entry_cursor = entry
            .get("__CURSOR")
            .map(|c| match c {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            })
            .unwrap_or_default();
        let host = local_host_override.map(str::to_string).or_else(|| {
            entry
                .get("_HOSTNAME")
                .and_then(Value::as_str)
                .map(str::to_string)
        });

        records.push(LogRecord {
            message,
            stream: stream_for_priority(entry.get("PRIORITY")),
            timestamp: microseconds_to_iso(entry.get("__REALTIME_TIMESTAMP")),
            cursor: entry_cursor,
            rank,
            pid: optional_i64(entry.get("_PID")),
            host,
        });
    }

    LogPage {
        records,
        next_cursor: cursor,
        unavailable: false,
        detail: String::new(),
        truncated_ranks: Vec::new(),
    }
}

// --------------------------------------------------------------------------- DR-0002 cursor codec

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CursorPosition {
    pub rank: u64,
    pub cursor: String,
    pub cell: String,
    pub local: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CursorContext {
    pub kind: String,
    pub mode: String,
    pub attempt: Option<u64>,
    pub workload: String,
    pub topology: String,
    pub ranks: Option<Vec<u64>>,
}

impl Default for CursorContext {
    fn default() -> Self {
        Self {
            kind: CURSOR_KIND_WORKLOAD_LOG.to_string(),
            mode: CURSOR_MODE_LIVE.to_string(),
            attempt: None,
            workload: String::new(),
            topology: String::new(),
            ranks: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CursorResume {
    pub positions: Vec<CursorPosition>,
    pub attempt: Option<u64>,
    pub version: u64,
    pub bound: bool,
    pub kind: String,
    pub mode: String,
    pub workload: String,
    pub topology: String,
    pub missing_ranks: Vec<u64>,
}

impl CursorResume {
    pub fn cursors_map(&self) -> BTreeMap<u64, String> {
        self.positions
            .iter()
            .map(|p| (p.rank, p.cursor.clone()))
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CursorOutcome {
    Fresh,
    Resume(CursorResume),
    Invalid {
        reason: &'static str,
        detail: String,
    },
    Incompatible {
        reason: &'static str,
        detail: String,
    },
}

/// Custom JSON value parser that rejects duplicate object keys (matching
/// `log_records._reject_duplicate_keys`).
#[derive(Debug, Clone)]
enum StrictJson {
    Null,
    Bool,
    Int(i64),
    Uint(u64),
    Float,
    Str(String),
    Arr(Vec<StrictJson>),
    Obj(Vec<(String, StrictJson)>),
}

impl<'de> Deserialize<'de> for StrictJson {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct StrictVisitor;

        impl<'de> Visitor<'de> for StrictVisitor {
            type Value = StrictJson;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a strict JSON value without duplicate object keys")
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(StrictJson::Null)
            }

            fn visit_bool<E: de::Error>(self, _v: bool) -> Result<Self::Value, E> {
                Ok(StrictJson::Bool)
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(StrictJson::Int(v))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(StrictJson::Uint(v))
            }

            fn visit_f64<E: de::Error>(self, _v: f64) -> Result<Self::Value, E> {
                Ok(StrictJson::Float)
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(StrictJson::Str(v.to_string()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(StrictJson::Str(v))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = Vec::new();
                while let Some(elem) = seq.next_element()? {
                    items.push(elem);
                }
                Ok(StrictJson::Arr(items))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut seen = BTreeSet::new();
                let mut entries = Vec::new();
                while let Some((k, v)) = map.next_entry::<String, StrictJson>()? {
                    if !seen.insert(k.clone()) {
                        return Err(de::Error::custom(format!("DUPLICATE_KEY:{k}")));
                    }
                    entries.push((k, v));
                }
                Ok(StrictJson::Obj(entries))
            }
        }

        deserializer.deserialize_any(StrictVisitor)
    }
}

impl StrictJson {
    fn as_u64_strict(&self) -> Option<u64> {
        match self {
            StrictJson::Uint(v) => Some(*v),
            StrictJson::Int(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            StrictJson::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

fn is_canonical_decimal(text: &str) -> bool {
    if text == "0" {
        return true;
    }
    let bytes = text.as_bytes();
    !bytes.is_empty()
        && (b'1'..=b'9').contains(&bytes[0])
        && bytes[1..].iter().all(|b| b.is_ascii_digit())
}

fn has_legacy_rank_prefix(s: &str) -> bool {
    let Some(eq) = s.find('=') else {
        return false;
    };
    eq > 0 && s[..eq].bytes().all(|b| b.is_ascii_digit())
}

fn has_legacy_nested_leaf(s: &str) -> bool {
    let Some(colon) = s.find(':') else {
        return false;
    };
    is_canonical_decimal(&s[..colon])
}

/// Encode per-rank cursors into a deterministic DR-0002 v2 base64url cursor.
pub fn encode_log_cursor(
    positions: &[CursorPosition],
    context: Option<&CursorContext>,
    bound: bool,
) -> Result<String, String> {
    let mut live: Vec<&CursorPosition> = Vec::new();
    let mut seen = BTreeSet::new();
    let mut total = 0usize;
    for item in positions {
        if item.cursor.is_empty() {
            continue;
        }
        let size = item.cursor.len();
        if size > LOG_CURSOR_MAX_VALUE_BYTES {
            return Err("structured log backend cursor exceeds the size limit".to_string());
        }
        total += size;
        if total > LOG_CURSOR_MAX_BYTES {
            return Err("structured log cursor exceeds the size limit".to_string());
        }
        if !seen.insert(item.rank) {
            return Err("structured log cursor ranks must be unique".to_string());
        }
        live.push(item);
    }
    if live.len() > LOG_CURSOR_MAX_ENTRIES {
        return Err("structured log cursor exceeds the entry limit".to_string());
    }
    if live.is_empty() {
        return Ok(String::new());
    }
    live.sort_by_key(|item| item.rank);

    let default_ctx = CursorContext::default();
    let ctx = context.unwrap_or(&default_ctx);

    let raw = if !bound {
        let mut doc = serde_json::Map::new();
        doc.insert(
            "version".to_string(),
            Value::Number(LOG_CURSOR_VERSION.into()),
        );
        doc.insert(
            "attempt".to_string(),
            Value::Number(ctx.attempt.unwrap_or(0).into()),
        );
        let cursors: Vec<Value> = live
            .iter()
            .map(|item| {
                Value::Array(vec![
                    Value::Number(item.rank.into()),
                    Value::String(item.cursor.clone()),
                ])
            })
            .collect();
        doc.insert("cursors".to_string(), Value::Array(cursors));
        serde_json::to_vec(&Value::Object(doc)).map_err(|e| e.to_string())?
    } else {
        let Some(attempt) = ctx.attempt else {
            return Err("a bound structured log cursor requires an attempt".to_string());
        };
        if ctx.kind != CURSOR_KIND_WORKLOAD_LOG {
            return Err(format!("unknown structured log cursor kind {:?}", ctx.kind));
        }
        if ctx.mode != CURSOR_MODE_LIVE && ctx.mode != CURSOR_MODE_ARCHIVE {
            return Err(format!("unknown structured log cursor mode {:?}", ctx.mode));
        }
        let mut doc = serde_json::Map::new();
        doc.insert("v".to_string(), Value::Number(LOG_CURSOR_VERSION.into()));
        doc.insert("kind".to_string(), Value::String(ctx.kind.clone()));
        doc.insert("attempt".to_string(), Value::Number(attempt.into()));
        doc.insert("topology".to_string(), Value::String(ctx.topology.clone()));
        doc.insert("mode".to_string(), Value::String(ctx.mode.clone()));
        doc.insert("workload".to_string(), Value::String(ctx.workload.clone()));
        let entries: Vec<Value> = live
            .iter()
            .map(|item| {
                let mut pos = serde_json::Map::new();
                pos.insert("rank".to_string(), Value::Number(item.rank.into()));
                pos.insert("cursor".to_string(), Value::String(item.cursor.clone()));
                if !item.cell.is_empty() {
                    pos.insert("cell".to_string(), Value::String(item.cell.clone()));
                }
                if let Some(local) = item.local {
                    pos.insert("local".to_string(), Value::Number(local.into()));
                }
                Value::Object(pos)
            })
            .collect();
        doc.insert("positions".to_string(), Value::Array(entries));
        serde_json::to_vec(&Value::Object(doc)).map_err(|e| e.to_string())?
    };

    let encoded = URL_SAFE_NO_PAD.encode(raw);
    let result = format!("{LOG_CURSOR_PREFIX}{encoded}");
    if result.len() > LOG_CURSOR_MAX_BYTES {
        return Err("structured log cursor exceeds the size limit".to_string());
    }
    Ok(result)
}

/// Decode a log cursor into an explicit DR-0002 `CursorOutcome`.
pub fn decode_log_cursor(value: &str, expected: Option<&CursorContext>) -> CursorOutcome {
    if value.is_empty() {
        return CursorOutcome::Fresh;
    }
    if value.len() > LOG_CURSOR_MAX_BYTES {
        return CursorOutcome::Invalid {
            reason: CURSOR_TOO_LARGE,
            detail: "log cursor exceeds the size limit".to_string(),
        };
    }
    let outcome = if let Some(encoded) = value.strip_prefix(LOG_CURSOR_PREFIX) {
        decode_v2_cursor(encoded)
    } else {
        decode_v1_cursor(value, expected)
    };
    match outcome {
        CursorOutcome::Resume(resume) => bind_cursor(resume, expected),
        other => other,
    }
}

fn check_keys(
    entries: &[(String, StrictJson)],
    allowed: &[&str],
    required: &[&str],
) -> Option<CursorOutcome> {
    let present: BTreeSet<&str> = entries.iter().map(|(k, _)| k.as_str()).collect();
    let unknown: Vec<&str> = present
        .iter()
        .copied()
        .filter(|k| !allowed.contains(k))
        .collect();
    if !unknown.is_empty() {
        return Some(CursorOutcome::Invalid {
            reason: CURSOR_UNKNOWN_FIELD,
            detail: format!(
                "log cursor carries unknown field(s): {}",
                unknown.join(", ")
            ),
        });
    }
    let missing: Vec<&str> = required
        .iter()
        .copied()
        .filter(|k| !present.contains(k))
        .collect();
    if !missing.is_empty() {
        return Some(CursorOutcome::Invalid {
            reason: CURSOR_MISSING_FIELD,
            detail: format!("log cursor is missing field(s): {}", missing.join(", ")),
        });
    }
    None
}

fn get_field<'a>(entries: &'a [(String, StrictJson)], key: &str) -> Option<&'a StrictJson> {
    entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn decode_v2_cursor(encoded: &str) -> CursorOutcome {
    if encoded.len() > LOG_CURSOR_MAX_BYTES - LOG_CURSOR_PREFIX.len() {
        return CursorOutcome::Invalid {
            reason: CURSOR_TOO_LARGE,
            detail: "log cursor exceeds the size limit".to_string(),
        };
    }
    let trimmed = encoded.trim_end_matches('=');
    let raw = match URL_SAFE_NO_PAD.decode(trimmed) {
        Ok(b) => b,
        Err(_) => {
            return CursorOutcome::Invalid {
                reason: CURSOR_MALFORMED,
                detail: "log cursor is not valid base64url".to_string(),
            };
        }
    };
    if raw.len() > LOG_CURSOR_MAX_BYTES {
        return CursorOutcome::Invalid {
            reason: CURSOR_TOO_LARGE,
            detail: "log cursor exceeds the size limit".to_string(),
        };
    }
    let document: StrictJson = match serde_json::from_slice(&raw) {
        Ok(doc) => doc,
        Err(err) => {
            let msg = err.to_string();
            if let Some(idx) = msg.find("DUPLICATE_KEY:") {
                let key = msg[idx + "DUPLICATE_KEY:".len()..]
                    .split_whitespace()
                    .next()
                    .unwrap_or("");
                return CursorOutcome::Invalid {
                    reason: CURSOR_DUPLICATE_KEY,
                    detail: format!("log cursor repeats the key {key:?}"),
                };
            }
            return CursorOutcome::Invalid {
                reason: CURSOR_MALFORMED,
                detail: "log cursor does not contain a JSON document".to_string(),
            };
        }
    };
    let StrictJson::Obj(entries) = document else {
        return CursorOutcome::Invalid {
            reason: CURSOR_MALFORMED,
            detail: "log cursor document is not an object".to_string(),
        };
    };
    let has_v = get_field(&entries, "v").is_some();
    let has_version = get_field(&entries, "version").is_some();
    if has_v && has_version {
        return CursorOutcome::Invalid {
            reason: CURSOR_MALFORMED,
            detail: "log cursor declares two schema versions at once".to_string(),
        };
    }
    if has_v {
        decode_bound_envelope(&entries)
    } else if has_version {
        decode_draft_envelope(&entries)
    } else {
        CursorOutcome::Invalid {
            reason: CURSOR_UNSUPPORTED_VERSION,
            detail: "log cursor document declares no version".to_string(),
        }
    }
}

fn decode_bound_envelope(entries: &[(String, StrictJson)]) -> CursorOutcome {
    const ALLOWED: &[&str] = &[
        "v",
        "kind",
        "attempt",
        "topology",
        "mode",
        "workload",
        "positions",
    ];
    const REQUIRED: &[&str] = &["v", "kind", "attempt", "mode", "positions"];
    if let Some(err) = check_keys(entries, ALLOWED, REQUIRED) {
        return err;
    }
    if get_field(entries, "v").and_then(StrictJson::as_u64_strict) != Some(LOG_CURSOR_VERSION) {
        return CursorOutcome::Invalid {
            reason: CURSOR_UNSUPPORTED_VERSION,
            detail: "log cursor version is not supported".to_string(),
        };
    }
    let Some(kind) = get_field(entries, "kind").and_then(StrictJson::as_str) else {
        return CursorOutcome::Invalid {
            reason: CURSOR_UNKNOWN_KIND,
            detail: "log cursor kind is not a known journal kind".to_string(),
        };
    };
    if kind != CURSOR_KIND_WORKLOAD_LOG {
        return CursorOutcome::Invalid {
            reason: CURSOR_UNKNOWN_KIND,
            detail: format!("log cursor kind {kind:?} is not a known journal kind"),
        };
    }
    let Some(mode) = get_field(entries, "mode").and_then(StrictJson::as_str) else {
        return CursorOutcome::Invalid {
            reason: CURSOR_UNKNOWN_MODE,
            detail: "log cursor mode is not a known read mode".to_string(),
        };
    };
    if mode != CURSOR_MODE_LIVE && mode != CURSOR_MODE_ARCHIVE {
        return CursorOutcome::Invalid {
            reason: CURSOR_UNKNOWN_MODE,
            detail: format!("log cursor mode {mode:?} is not a known read mode"),
        };
    }
    let Some(attempt) = get_field(entries, "attempt").and_then(StrictJson::as_u64_strict) else {
        return CursorOutcome::Invalid {
            reason: CURSOR_INVALID_ATTEMPT,
            detail: "log cursor attempt must be a non-negative integer".to_string(),
        };
    };
    let topology = match get_field(entries, "topology") {
        None => String::new(),
        Some(StrictJson::Str(s)) => s.clone(),
        Some(_) => {
            return CursorOutcome::Invalid {
                reason: CURSOR_MALFORMED,
                detail: "log cursor topology and workload must be strings".to_string(),
            };
        }
    };
    let workload = match get_field(entries, "workload") {
        None => String::new(),
        Some(StrictJson::Str(s)) => s.clone(),
        Some(_) => {
            return CursorOutcome::Invalid {
                reason: CURSOR_MALFORMED,
                detail: "log cursor topology and workload must be strings".to_string(),
            };
        }
    };
    let Some(StrictJson::Arr(raw_positions)) = get_field(entries, "positions") else {
        return CursorOutcome::Invalid {
            reason: CURSOR_MALFORMED,
            detail: "log cursor positions must be a list".to_string(),
        };
    };
    if raw_positions.len() > LOG_CURSOR_MAX_ENTRIES {
        return CursorOutcome::Invalid {
            reason: CURSOR_TOO_MANY_POSITIONS,
            detail: "log cursor exceeds the entry limit".to_string(),
        };
    }
    let mut positions = Vec::with_capacity(raw_positions.len());
    let mut seen = BTreeSet::new();
    for item in raw_positions {
        let StrictJson::Obj(pos_entries) = item else {
            return CursorOutcome::Invalid {
                reason: CURSOR_INVALID_POSITION,
                detail: "log cursor position is not an object".to_string(),
            };
        };
        if let Some(err) = check_keys(
            pos_entries,
            &["rank", "cursor", "cell", "local"],
            &["rank", "cursor"],
        ) {
            return err;
        }
        let Some(rank) = get_field(pos_entries, "rank").and_then(StrictJson::as_u64_strict) else {
            return CursorOutcome::Invalid {
                reason: CURSOR_INVALID_RANK,
                detail: "log cursor rank is not a non-negative integer".to_string(),
            };
        };
        if !seen.insert(rank) {
            return CursorOutcome::Invalid {
                reason: CURSOR_DUPLICATE_RANK,
                detail: format!("log cursor names rank {rank} twice"),
            };
        }
        let Some(cursor) = get_field(pos_entries, "cursor")
            .and_then(StrictJson::as_str)
            .filter(|s| !s.is_empty())
        else {
            return CursorOutcome::Invalid {
                reason: CURSOR_INVALID_POSITION,
                detail: format!("log cursor for rank {rank} is not a non-empty string"),
            };
        };
        if cursor.len() > LOG_CURSOR_MAX_VALUE_BYTES {
            return CursorOutcome::Invalid {
                reason: CURSOR_LEAF_TOO_LARGE,
                detail: format!("log cursor for rank {rank} exceeds the leaf size limit"),
            };
        }
        let cell = match get_field(pos_entries, "cell") {
            None => String::new(),
            Some(StrictJson::Str(s)) => s.clone(),
            Some(_) => {
                return CursorOutcome::Invalid {
                    reason: CURSOR_INVALID_POSITION,
                    detail: format!("log cursor cell for rank {rank} is not a string"),
                };
            }
        };
        let local = match get_field(pos_entries, "local") {
            None | Some(StrictJson::Null) => None,
            Some(v) => match v.as_u64_strict() {
                Some(n) => Some(n),
                None => {
                    return CursorOutcome::Invalid {
                        reason: CURSOR_INVALID_RANK,
                        detail: format!("log cursor local rank for rank {rank} is not valid"),
                    };
                }
            },
        };
        positions.push(CursorPosition {
            rank,
            cursor: cursor.to_string(),
            cell,
            local,
        });
    }
    CursorOutcome::Resume(CursorResume {
        positions,
        attempt: Some(attempt),
        version: LOG_CURSOR_VERSION,
        bound: true,
        kind: kind.to_string(),
        mode: mode.to_string(),
        workload,
        topology,
        missing_ranks: Vec::new(),
    })
}

fn decode_draft_envelope(entries: &[(String, StrictJson)]) -> CursorOutcome {
    const KEYS: &[&str] = &["version", "attempt", "cursors"];
    if let Some(err) = check_keys(entries, KEYS, KEYS) {
        return err;
    }
    if get_field(entries, "version").and_then(StrictJson::as_u64_strict) != Some(LOG_CURSOR_VERSION)
    {
        return CursorOutcome::Invalid {
            reason: CURSOR_UNSUPPORTED_VERSION,
            detail: "log cursor version is not supported".to_string(),
        };
    }
    let Some(attempt) = get_field(entries, "attempt").and_then(StrictJson::as_u64_strict) else {
        return CursorOutcome::Invalid {
            reason: CURSOR_INVALID_ATTEMPT,
            detail: "log cursor attempt must be a non-negative integer".to_string(),
        };
    };
    let Some(StrictJson::Arr(raw_entries)) = get_field(entries, "cursors") else {
        return CursorOutcome::Invalid {
            reason: CURSOR_MALFORMED,
            detail: "log cursor entries must be a list".to_string(),
        };
    };
    if raw_entries.len() > LOG_CURSOR_MAX_ENTRIES {
        return CursorOutcome::Invalid {
            reason: CURSOR_TOO_MANY_POSITIONS,
            detail: "log cursor exceeds the entry limit".to_string(),
        };
    }
    let mut positions = Vec::with_capacity(raw_entries.len());
    let mut seen = BTreeSet::new();
    for entry in raw_entries {
        let StrictJson::Arr(pair) = entry else {
            return CursorOutcome::Invalid {
                reason: CURSOR_INVALID_POSITION,
                detail: "log cursor entry is not a [rank, cursor] pair".to_string(),
            };
        };
        if pair.len() != 2 {
            return CursorOutcome::Invalid {
                reason: CURSOR_INVALID_POSITION,
                detail: "log cursor entry is not a [rank, cursor] pair".to_string(),
            };
        }
        let Some(rank) = pair[0].as_u64_strict() else {
            return CursorOutcome::Invalid {
                reason: CURSOR_INVALID_RANK,
                detail: "log cursor rank is not a non-negative integer".to_string(),
            };
        };
        if !seen.insert(rank) {
            return CursorOutcome::Invalid {
                reason: CURSOR_DUPLICATE_RANK,
                detail: format!("log cursor names rank {rank} twice"),
            };
        }
        let Some(cursor) = pair[1].as_str().filter(|s| !s.is_empty()) else {
            return CursorOutcome::Invalid {
                reason: CURSOR_INVALID_POSITION,
                detail: format!("log cursor for rank {rank} is not a non-empty string"),
            };
        };
        if cursor.len() > LOG_CURSOR_MAX_VALUE_BYTES {
            return CursorOutcome::Invalid {
                reason: CURSOR_LEAF_TOO_LARGE,
                detail: format!("log cursor for rank {rank} exceeds the leaf size limit"),
            };
        }
        positions.push(CursorPosition {
            rank,
            cursor: cursor.to_string(),
            cell: String::new(),
            local: None,
        });
    }
    CursorOutcome::Resume(CursorResume {
        positions,
        attempt: Some(attempt),
        version: LOG_CURSOR_VERSION,
        bound: false,
        kind: String::new(),
        mode: String::new(),
        workload: String::new(),
        topology: String::new(),
        missing_ranks: Vec::new(),
    })
}

fn decode_v1_cursor(value: &str, expected: Option<&CursorContext>) -> CursorOutcome {
    let Some((attempt_text, remainder)) = value.split_once(':') else {
        return CursorOutcome::Invalid {
            reason: CURSOR_MALFORMED,
            detail: "log cursor carries no attempt".to_string(),
        };
    };
    if !is_canonical_decimal(attempt_text) {
        return CursorOutcome::Invalid {
            reason: CURSOR_INVALID_ATTEMPT,
            detail: format!("log cursor attempt {attempt_text:?} is not a decimal integer"),
        };
    }
    let Ok(attempt) = attempt_text.parse::<u64>() else {
        return CursorOutcome::Invalid {
            reason: CURSOR_INVALID_ATTEMPT,
            detail: "log cursor attempt exceeds integer limit".to_string(),
        };
    };
    if remainder.is_empty() {
        return CursorOutcome::Resume(CursorResume {
            positions: Vec::new(),
            attempt: Some(attempt),
            version: 1,
            bound: false,
            kind: String::new(),
            mode: String::new(),
            workload: String::new(),
            topology: String::new(),
            missing_ranks: Vec::new(),
        });
    }
    if !has_legacy_rank_prefix(remainder) {
        if remainder.len() > LOG_CURSOR_MAX_VALUE_BYTES {
            return CursorOutcome::Invalid {
                reason: CURSOR_LEAF_TOO_LARGE,
                detail: "log cursor exceeds the leaf size limit".to_string(),
            };
        }
        return CursorOutcome::Resume(CursorResume {
            positions: vec![CursorPosition {
                rank: 0,
                cursor: remainder.to_string(),
                cell: String::new(),
                local: None,
            }],
            attempt: Some(attempt),
            version: 1,
            bound: false,
            kind: String::new(),
            mode: String::new(),
            workload: String::new(),
            topology: String::new(),
            missing_ranks: Vec::new(),
        });
    }
    let pieces: Vec<&str> = remainder.split('|').collect();
    if pieces.len() > LOG_CURSOR_MAX_ENTRIES {
        return CursorOutcome::Invalid {
            reason: CURSOR_TOO_MANY_POSITIONS,
            detail: "log cursor exceeds the entry limit".to_string(),
        };
    }
    let mut positions = Vec::with_capacity(pieces.len());
    let mut seen = BTreeSet::new();
    for piece in pieces {
        let Some((rank_text, cursor)) = piece.split_once('=') else {
            return CursorOutcome::Invalid {
                reason: CURSOR_RESET_REQUIRED,
                detail: format!("legacy log cursor piece {piece:?} is not rank=cursor"),
            };
        };
        if cursor.is_empty() || !is_canonical_decimal(rank_text) {
            return CursorOutcome::Invalid {
                reason: CURSOR_RESET_REQUIRED,
                detail: format!("legacy log cursor piece {piece:?} is not rank=cursor"),
            };
        }
        if has_legacy_nested_leaf(cursor) || cursor.starts_with(LOG_CURSOR_PREFIX) {
            return CursorOutcome::Invalid {
                reason: CURSOR_RESET_REQUIRED,
                detail: format!("legacy log cursor nests a cursor at rank {rank_text}"),
            };
        }
        if cursor.len() > LOG_CURSOR_MAX_VALUE_BYTES {
            return CursorOutcome::Invalid {
                reason: CURSOR_LEAF_TOO_LARGE,
                detail: "log cursor exceeds the leaf size limit".to_string(),
            };
        }
        let Ok(rank) = rank_text.parse::<u64>() else {
            return CursorOutcome::Invalid {
                reason: CURSOR_INVALID_RANK,
                detail: "log cursor rank exceeds integer limit".to_string(),
            };
        };
        if !seen.insert(rank) {
            return CursorOutcome::Invalid {
                reason: CURSOR_DUPLICATE_RANK,
                detail: format!("legacy log cursor names rank {rank} twice"),
            };
        }
        positions.push(CursorPosition {
            rank,
            cursor: cursor.to_string(),
            cell: String::new(),
            local: None,
        });
    }
    if positions.len() > 1 {
        let Some(expected_ranks) = expected.and_then(|ctx| ctx.ranks.as_ref()) else {
            return CursorOutcome::Invalid {
                reason: CURSOR_RESET_REQUIRED,
                detail:
                    "a multi-rank legacy log cursor is reversible only against a known rank set"
                        .to_string(),
            };
        };
        let expected_set: BTreeSet<u64> = expected_ranks.iter().copied().collect();
        if seen != expected_set {
            return CursorOutcome::Incompatible {
                reason: CURSOR_RESET_REQUIRED,
                detail: "legacy log cursor rank set does not match this attempt's ranks"
                    .to_string(),
            };
        }
    }
    CursorOutcome::Resume(CursorResume {
        positions,
        attempt: Some(attempt),
        version: 1,
        bound: false,
        kind: String::new(),
        mode: String::new(),
        workload: String::new(),
        topology: String::new(),
        missing_ranks: Vec::new(),
    })
}

fn bind_cursor(mut resume: CursorResume, expected: Option<&CursorContext>) -> CursorOutcome {
    let Some(expected) = expected else {
        return CursorOutcome::Resume(resume);
    };
    if !resume.kind.is_empty() && !expected.kind.is_empty() && resume.kind != expected.kind {
        return CursorOutcome::Incompatible {
            reason: CURSOR_KIND_MISMATCH,
            detail: format!("log cursor was minted for kind {:?}", resume.kind),
        };
    }
    if !resume.mode.is_empty() && !expected.mode.is_empty() && resume.mode != expected.mode {
        return CursorOutcome::Incompatible {
            reason: CURSOR_MODE_MISMATCH,
            detail: format!("log cursor was minted for the {:?} read mode", resume.mode),
        };
    }
    if !resume.workload.is_empty()
        && !expected.workload.is_empty()
        && resume.workload != expected.workload
    {
        return CursorOutcome::Incompatible {
            reason: CURSOR_WORKLOAD_MISMATCH,
            detail: format!("log cursor was minted for workload {:?}", resume.workload),
        };
    }
    if !resume.topology.is_empty()
        && !expected.topology.is_empty()
        && resume.topology != expected.topology
    {
        return CursorOutcome::Incompatible {
            reason: CURSOR_TOPOLOGY_CHANGED,
            detail: "log cursor was minted for a different attempt topology".to_string(),
        };
    }
    if let (Some(ra), Some(ea)) = (resume.attempt, expected.attempt) {
        if ra != ea {
            return CursorOutcome::Incompatible {
                reason: CURSOR_ATTEMPT_CHANGED,
                detail: format!("log cursor belongs to attempt {ra}"),
            };
        }
    }
    if let Some(ref ranks) = expected.ranks {
        let allowed: BTreeSet<u64> = ranks.iter().copied().collect();
        let present: BTreeSet<u64> = resume.positions.iter().map(|p| p.rank).collect();
        let unknown: Vec<String> = present
            .difference(&allowed)
            .map(ToString::to_string)
            .collect();
        if !unknown.is_empty() {
            return CursorOutcome::Incompatible {
                reason: CURSOR_UNKNOWN_RANK,
                detail: format!(
                    "log cursor names rank(s) outside this attempt: {}",
                    unknown.join(", ")
                ),
            };
        }
        resume.missing_ranks = allowed.difference(&present).copied().collect();
    }
    CursorOutcome::Resume(resume)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_journald_json_and_filters_chatter() {
        let payload = concat!(
            r#"{"MESSAGE":"Started Eyvan workload.","SYSLOG_IDENTIFIER":"systemd","PRIORITY":"6","__CURSOR":"c0","__REALTIME_TIMESTAMP":"1700000000000000","_PID":"1","_HOSTNAME":"node-a"}"#,
            "\n",
            r#"{"MESSAGE":"step 1 loss=0.42","PRIORITY":"6","__CURSOR":"c1","__REALTIME_TIMESTAMP":"1700000001250000","_PID":"4242","_HOSTNAME":"node-a"}"#,
            "\n",
            r#"{"MESSAGE":[101,114,114,255],"PRIORITY":"3","__CURSOR":"c2","__REALTIME_TIMESTAMP":"1700000002000000","_PID":"4242","_HOSTNAME":"node-a"}"#,
            "\n",
            "{truncated line"
        );
        let page = parse_journal_json_with_host(payload, 0, None);
        assert!(!page.unavailable);
        assert_eq!(page.next_cursor, "c2");
        assert_eq!(page.records.len(), 2);
        assert_eq!(page.records[0].message, "step 1 loss=0.42");
        assert_eq!(page.records[0].stream, LogStream::Stdout);
        assert_eq!(page.records[0].pid, Some(4242));
        assert_eq!(page.records[0].host.as_deref(), Some("node-a"));
        assert_eq!(
            page.records[0].timestamp.as_deref(),
            Some("2023-11-14T22:13:21.250000+00:00")
        );
        assert_eq!(page.records[1].stream, LogStream::Stderr);
        assert_eq!(page.records[1].cursor, "c2");
        assert!(page.records[1].message.starts_with("err"));
    }

    #[test]
    fn roundtrips_bound_and_draft_v2_cursors_and_rejects_duplicates() {
        let ctx = CursorContext {
            attempt: Some(2),
            workload: "wl-1".to_string(),
            topology: "topo-a".to_string(),
            ranks: Some(vec![0, 1]),
            ..Default::default()
        };
        let pos = vec![
            CursorPosition {
                rank: 0,
                cursor: "s=aaa".to_string(),
                cell: "cell-0".to_string(),
                local: Some(0),
            },
            CursorPosition {
                rank: 1,
                cursor: "s=bbb".to_string(),
                cell: "cell-0".to_string(),
                local: Some(1),
            },
        ];
        let encoded = encode_log_cursor(&pos, Some(&ctx), true).unwrap();
        assert!(encoded.starts_with(LOG_CURSOR_PREFIX));
        match decode_log_cursor(&encoded, Some(&ctx)) {
            CursorOutcome::Resume(r) => {
                assert!(r.bound);
                assert_eq!(r.attempt, Some(2));
                assert_eq!(r.positions.len(), 2);
                assert!(r.missing_ranks.is_empty());
            }
            other => panic!("unexpected outcome: {other:?}"),
        }

        // Duplicate key injection must be rejected
        let dup_json = r#"{"version":2,"attempt":1,"attempt":9,"cursors":[[0,"s=a"]]}"#;
        let dup_cursor = format!(
            "{LOG_CURSOR_PREFIX}{}",
            URL_SAFE_NO_PAD.encode(dup_json.as_bytes())
        );
        match decode_log_cursor(&dup_cursor, None) {
            CursorOutcome::Invalid { reason, .. } => assert_eq!(reason, CURSOR_DUPLICATE_KEY),
            other => panic!("expected duplicate key rejection, got {other:?}"),
        }
    }
}
