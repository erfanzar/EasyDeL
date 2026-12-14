// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Structured log records, journald JSON parsing, and DR-0002 cursor codec.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::net::UdpSocket;
use std::sync::OnceLock;

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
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

pub fn stream_for_priority(priority: Option<&Value>) -> LogStream {
    let level = match priority {
        Some(Value::String(s)) => s.trim().parse::<u8>().ok(),
        Some(Value::Number(n)) => n.as_u64().and_then(|v| u8::try_from(v).ok()),
        _ => None,
    };
    match level {
        Some(0..=4) => LogStream::Stderr,
        Some(5..=7) => LogStream::Stdout,
        _ => LogStream::Unknown,
    }
}

fn is_routine_unit_chatter(entry: &serde_json::Map<String, Value>) -> bool {
    let ident = entry
        .get("SYSLOG_IDENTIFIER")
        .or_else(|| entry.get("_COMM"))
        .and_then(Value::as_str);
    if ident != Some("systemd") {
        return false;
    }
    let msg = entry.get("MESSAGE").and_then(Value::as_str).unwrap_or("");
    if ROUTINE_UNIT_LINES.iter().any(|p| msg.starts_with(p)) {
        return true;
    }
    let mut rest = msg;
    while let Some(pos) = rest.find(".service: ") {
        rest = &rest[pos + ".service: ".len()..];
        if ROUTINE_UNIT_LINES
            .iter()
            .any(|p| rest.starts_with(p.trim()))
        {
            return true;
        }
    }
    false
}

fn local_worker_address() -> Option<&'static str> {
    static CACHE: OnceLock<Option<String>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let sock = UdpSocket::bind("0.0.0.0:0").ok()?;
            sock.connect("192.0.2.1:80").ok()?;
            let ip = sock.local_addr().ok()?.ip().to_string();
            (!ip.is_empty()).then_some(ip)
        })
        .as_deref()
}

pub fn microseconds_to_iso(value: Option<&Value>) -> Option<String> {
    let micros: i128 = match value? {
        Value::String(s) => s.trim().parse().ok()?,
        Value::Number(n) => n
            .as_i64()
            .map(i128::from)
            .or_else(|| n.as_u64().map(i128::from))?,
        _ => return None,
    };
    let dt = OffsetDateTime::from_unix_timestamp_nanos(micros.checked_mul(1_000)?).ok()?;
    let y = dt.year();
    let mo = dt.month() as u8;
    let d = dt.day();
    let h = dt.hour();
    let mi = dt.minute();
    let s = dt.second();
    let us = dt.microsecond();
    Some(if us == 0 {
        format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}+00:00")
    } else {
        format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{us:06}+00:00")
    })
}

fn optional_i64(value: Option<&Value>) -> Option<i64> {
    match value? {
        Value::Number(n) => n.as_i64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

pub fn parse_journal_json(payload: &str, rank: i64) -> LogPage {
    parse_journal_json_with_host(payload, rank, local_worker_address())
}

pub fn parse_journal_json_with_host(
    payload: &str,
    rank: i64,
    local_host_override: Option<&str>,
) -> LogPage {
    let mut records = Vec::new();
    let mut cursor = String::new();
    for line in payload.lines().map(str::trim).filter(|s| !s.is_empty()) {
        let Ok(Value::Object(entry)) = serde_json::from_str::<Value>(line) else {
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
        let entry_cursor = entry
            .get("__CURSOR")
            .map(|c| match c {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            })
            .unwrap_or_default();
        if entry.contains_key("__CURSOR") {
            cursor = entry_cursor.clone();
        }
        if is_routine_unit_chatter(&entry) || ROUTINE_PROCESS_LINES.contains(&message.as_str()) {
            continue;
        }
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
            kind: CURSOR_KIND_WORKLOAD_LOG.into(),
            mode: CURSOR_MODE_LIVE.into(),
            attempt: None,
            workload: String::new(),
            topology: String::new(),
            ranks: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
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

#[derive(Debug, Clone)]
enum StrictJson {
    Null,
    Other,
    Int(i64),
    Uint(u64),
    Str(String),
    Arr(Vec<StrictJson>),
    Obj(Vec<(String, StrictJson)>),
}

impl<'de> Deserialize<'de> for StrictJson {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = StrictJson;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("strict JSON")
            }
            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(StrictJson::Null)
            }
            fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
                Ok(StrictJson::Other)
            }
            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(StrictJson::Other)
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(StrictJson::Int(v))
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(StrictJson::Uint(v))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(StrictJson::Str(v.into()))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(StrictJson::Str(v))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = Vec::new();
                while let Some(el) = seq.next_element()? {
                    items.push(el);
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
        d.deserialize_any(V)
    }
}

impl StrictJson {
    fn as_u64(&self) -> Option<u64> {
        match self {
            StrictJson::Uint(v) => Some(*v),
            StrictJson::Int(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            StrictJson::Str(s) => Some(s),
            _ => None,
        }
    }
}

fn is_canonical_decimal(text: &str) -> bool {
    text == "0"
        || (!text.is_empty()
            && (b'1'..=b'9').contains(&text.as_bytes()[0])
            && text.as_bytes()[1..].iter().all(u8::is_ascii_digit))
}

pub fn encode_log_cursor(
    positions: &[CursorPosition],
    context: Option<&CursorContext>,
    bound: bool,
) -> Result<String, String> {
    let mut live = Vec::new();
    let mut seen = BTreeSet::new();
    let mut total = 0usize;
    for item in positions {
        if item.cursor.is_empty() {
            continue;
        }
        if item.cursor.len() > LOG_CURSOR_MAX_VALUE_BYTES {
            return Err("structured log backend cursor exceeds the size limit".into());
        }
        total += item.cursor.len();
        if total > LOG_CURSOR_MAX_BYTES {
            return Err("structured log cursor exceeds the size limit".into());
        }
        if !seen.insert(item.rank) {
            return Err("structured log cursor ranks must be unique".into());
        }
        live.push(item);
    }
    if live.len() > LOG_CURSOR_MAX_ENTRIES {
        return Err("structured log cursor exceeds the entry limit".into());
    }
    if live.is_empty() {
        return Ok(String::new());
    }
    live.sort_by_key(|i| i.rank);

    let default_ctx = CursorContext::default();
    let ctx = context.unwrap_or(&default_ctx);
    let doc = if !bound {
        let cursors: Vec<Value> = live.iter().map(|i| json!([i.rank, i.cursor])).collect();
        json!({ "version": LOG_CURSOR_VERSION, "attempt": ctx.attempt.unwrap_or(0), "cursors": cursors })
    } else {
        let attempt = ctx
            .attempt
            .ok_or("a bound structured log cursor requires an attempt")?;
        if ctx.kind != CURSOR_KIND_WORKLOAD_LOG {
            return Err(format!("unknown structured log cursor kind {:?}", ctx.kind));
        }
        if !matches!(ctx.mode.as_str(), CURSOR_MODE_LIVE | CURSOR_MODE_ARCHIVE) {
            return Err(format!("unknown structured log cursor mode {:?}", ctx.mode));
        }
        let entries: Vec<Value> = live
            .iter()
            .map(|i| {
                let mut p = serde_json::Map::new();
                p.insert("rank".into(), json!(i.rank));
                p.insert("cursor".into(), json!(i.cursor));
                if !i.cell.is_empty() {
                    p.insert("cell".into(), json!(i.cell));
                }
                if let Some(l) = i.local {
                    p.insert("local".into(), json!(l));
                }
                Value::Object(p)
            })
            .collect();
        json!({
            "v": LOG_CURSOR_VERSION, "kind": ctx.kind, "attempt": attempt,
            "topology": ctx.topology, "mode": ctx.mode, "workload": ctx.workload, "positions": entries,
        })
    };
    let raw = serde_json::to_vec(&doc).map_err(|e| e.to_string())?;
    let res = format!("{LOG_CURSOR_PREFIX}{}", URL_SAFE_NO_PAD.encode(raw));
    if res.len() > LOG_CURSOR_MAX_BYTES {
        Err("structured log cursor exceeds the size limit".into())
    } else {
        Ok(res)
    }
}

enum CursorFail {
    Invalid(&'static str, String),
    Incompatible(&'static str, String),
}
type CursorResult<T> = Result<T, CursorFail>;
fn inv(reason: &'static str, detail: impl Into<String>) -> CursorFail {
    CursorFail::Invalid(reason, detail.into())
}
fn incompat(reason: &'static str, detail: impl Into<String>) -> CursorFail {
    CursorFail::Incompatible(reason, detail.into())
}
fn ensure_inv(ok: bool, reason: &'static str, detail: impl Into<String>) -> CursorResult<()> {
    if ok {
        Ok(())
    } else {
        Err(inv(reason, detail))
    }
}

pub fn decode_log_cursor(value: &str, expected: Option<&CursorContext>) -> CursorOutcome {
    if value.is_empty() {
        return CursorOutcome::Fresh;
    }
    if value.len() > LOG_CURSOR_MAX_BYTES {
        return CursorOutcome::Invalid {
            reason: CURSOR_TOO_LARGE,
            detail: "log cursor exceeds the size limit".into(),
        };
    }
    let dec = match value.strip_prefix(LOG_CURSOR_PREFIX) {
        Some(encoded) => decode_v2_cursor(encoded),
        None => decode_v1_cursor(value, expected),
    };
    match dec.and_then(|r| bind_cursor(r, expected)) {
        Ok(r) => CursorOutcome::Resume(r),
        Err(CursorFail::Invalid(reason, detail)) => CursorOutcome::Invalid { reason, detail },
        Err(CursorFail::Incompatible(reason, detail)) => {
            CursorOutcome::Incompatible { reason, detail }
        }
    }
}

fn check_keys(
    entries: &[(String, StrictJson)],
    allowed: &[&str],
    required: &[&str],
) -> CursorResult<()> {
    let present: BTreeSet<&str> = entries.iter().map(|(k, _)| k.as_str()).collect();
    let unknown: Vec<&str> = present
        .iter()
        .copied()
        .filter(|k| !allowed.contains(k))
        .collect();
    ensure_inv(
        unknown.is_empty(),
        CURSOR_UNKNOWN_FIELD,
        format!(
            "log cursor carries unknown field(s): {}",
            unknown.join(", ")
        ),
    )?;
    let missing: Vec<&str> = required
        .iter()
        .copied()
        .filter(|k| !present.contains(k))
        .collect();
    ensure_inv(
        missing.is_empty(),
        CURSOR_MISSING_FIELD,
        format!("log cursor is missing field(s): {}", missing.join(", ")),
    )
}

fn field<'a>(entries: &'a [(String, StrictJson)], key: &str) -> Option<&'a StrictJson> {
    entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn opt_str_field(
    entries: &[(String, StrictJson)],
    key: &str,
    reason: &'static str,
    msg: &str,
) -> CursorResult<String> {
    match field(entries, key) {
        None => Ok(String::new()),
        Some(StrictJson::Str(s)) => Ok(s.clone()),
        Some(_) => Err(inv(reason, msg)),
    }
}

fn req_arr<'a>(
    entries: &'a [(String, StrictJson)],
    key: &str,
    msg: &str,
) -> CursorResult<&'a [StrictJson]> {
    let Some(StrictJson::Arr(items)) = field(entries, key) else {
        return Err(inv(CURSOR_MALFORMED, msg));
    };
    ensure_inv(
        items.len() <= LOG_CURSOR_MAX_ENTRIES,
        CURSOR_TOO_MANY_POSITIONS,
        "log cursor exceeds the entry limit",
    )?;
    Ok(items)
}

fn validate_rank_and_leaf(
    rank: Option<u64>,
    cursor: Option<&str>,
    seen: &mut BTreeSet<u64>,
) -> CursorResult<(u64, String)> {
    let rank = rank.ok_or_else(|| {
        inv(
            CURSOR_INVALID_RANK,
            "log cursor rank is not a non-negative integer",
        )
    })?;
    ensure_inv(
        seen.insert(rank),
        CURSOR_DUPLICATE_RANK,
        format!("log cursor names rank {rank} twice"),
    )?;
    let cursor = cursor.filter(|s| !s.is_empty()).ok_or_else(|| {
        inv(
            CURSOR_INVALID_POSITION,
            format!("log cursor for rank {rank} is not a non-empty string"),
        )
    })?;
    ensure_inv(
        cursor.len() <= LOG_CURSOR_MAX_VALUE_BYTES,
        CURSOR_LEAF_TOO_LARGE,
        format!("log cursor for rank {rank} exceeds the leaf size limit"),
    )?;
    Ok((rank, cursor.to_string()))
}

fn decode_v2_cursor(encoded: &str) -> CursorResult<CursorResume> {
    ensure_inv(
        encoded.len() <= LOG_CURSOR_MAX_BYTES - LOG_CURSOR_PREFIX.len(),
        CURSOR_TOO_LARGE,
        "log cursor exceeds the size limit",
    )?;
    let raw = URL_SAFE_NO_PAD
        .decode(encoded.trim_end_matches('='))
        .map_err(|_| inv(CURSOR_MALFORMED, "log cursor is not valid base64url"))?;
    ensure_inv(
        raw.len() <= LOG_CURSOR_MAX_BYTES,
        CURSOR_TOO_LARGE,
        "log cursor exceeds the size limit",
    )?;
    let doc: StrictJson = serde_json::from_slice(&raw).map_err(|err| {
        let msg = err.to_string();
        if let Some(idx) = msg.find("DUPLICATE_KEY:") {
            let key = msg[idx + "DUPLICATE_KEY:".len()..]
                .split_whitespace()
                .next()
                .unwrap_or("");
            inv(
                CURSOR_DUPLICATE_KEY,
                format!("log cursor repeats the key {key:?}"),
            )
        } else {
            inv(
                CURSOR_MALFORMED,
                "log cursor does not contain a JSON document",
            )
        }
    })?;
    let StrictJson::Obj(entries) = doc else {
        return Err(inv(
            CURSOR_MALFORMED,
            "log cursor document is not an object",
        ));
    };
    match (
        field(&entries, "v").is_some(),
        field(&entries, "version").is_some(),
    ) {
        (true, true) => Err(inv(
            CURSOR_MALFORMED,
            "log cursor declares two schema versions at once",
        )),
        (true, false) => decode_bound_envelope(&entries),
        (false, true) => decode_draft_envelope(&entries),
        (false, false) => Err(inv(
            CURSOR_UNSUPPORTED_VERSION,
            "log cursor document declares no version",
        )),
    }
}

fn decode_header(entries: &[(String, StrictJson)], ver_key: &str) -> CursorResult<u64> {
    let ver_ok = field(entries, ver_key).and_then(StrictJson::as_u64) == Some(LOG_CURSOR_VERSION);
    ensure_inv(
        ver_ok,
        CURSOR_UNSUPPORTED_VERSION,
        "log cursor version is not supported",
    )?;
    field(entries, "attempt")
        .and_then(StrictJson::as_u64)
        .ok_or_else(|| {
            inv(
                CURSOR_INVALID_ATTEMPT,
                "log cursor attempt must be a non-negative integer",
            )
        })
}

fn decode_bound_envelope(entries: &[(String, StrictJson)]) -> CursorResult<CursorResume> {
    check_keys(
        entries,
        &[
            "v",
            "kind",
            "attempt",
            "topology",
            "mode",
            "workload",
            "positions",
        ],
        &["v", "kind", "attempt", "mode", "positions"],
    )?;
    let attempt = decode_header(entries, "v")?;
    let kind = field(entries, "kind")
        .and_then(StrictJson::as_str)
        .ok_or_else(|| {
            inv(
                CURSOR_UNKNOWN_KIND,
                "log cursor kind is not a known journal kind",
            )
        })?;
    ensure_inv(
        kind == CURSOR_KIND_WORKLOAD_LOG,
        CURSOR_UNKNOWN_KIND,
        format!("log cursor kind {kind:?} is not a known journal kind"),
    )?;
    let mode = field(entries, "mode")
        .and_then(StrictJson::as_str)
        .ok_or_else(|| {
            inv(
                CURSOR_UNKNOWN_MODE,
                "log cursor mode is not a known read mode",
            )
        })?;
    ensure_inv(
        matches!(mode, CURSOR_MODE_LIVE | CURSOR_MODE_ARCHIVE),
        CURSOR_UNKNOWN_MODE,
        format!("log cursor mode {mode:?} is not a known read mode"),
    )?;
    let topology = opt_str_field(
        entries,
        "topology",
        CURSOR_MALFORMED,
        "log cursor topology and workload must be strings",
    )?;
    let workload = opt_str_field(
        entries,
        "workload",
        CURSOR_MALFORMED,
        "log cursor topology and workload must be strings",
    )?;
    let raw_positions = req_arr(entries, "positions", "log cursor positions must be a list")?;
    let mut positions = Vec::with_capacity(raw_positions.len());
    let mut seen = BTreeSet::new();
    for item in raw_positions {
        let StrictJson::Obj(pe) = item else {
            return Err(inv(
                CURSOR_INVALID_POSITION,
                "log cursor position is not an object",
            ));
        };
        check_keys(
            pe,
            &["rank", "cursor", "cell", "local"],
            &["rank", "cursor"],
        )?;
        let (rank, cursor) = validate_rank_and_leaf(
            field(pe, "rank").and_then(StrictJson::as_u64),
            field(pe, "cursor").and_then(StrictJson::as_str),
            &mut seen,
        )?;
        let cell = opt_str_field(
            pe,
            "cell",
            CURSOR_INVALID_POSITION,
            &format!("log cursor cell for rank {rank} is not a string"),
        )?;
        let local = match field(pe, "local") {
            None | Some(StrictJson::Null) => None,
            Some(v) => Some(v.as_u64().ok_or_else(|| {
                inv(
                    CURSOR_INVALID_RANK,
                    format!("log cursor local rank for rank {rank} is not valid"),
                )
            })?),
        };
        positions.push(CursorPosition {
            rank,
            cursor,
            cell,
            local,
        });
    }
    Ok(CursorResume {
        positions,
        attempt: Some(attempt),
        version: LOG_CURSOR_VERSION,
        bound: true,
        kind: kind.into(),
        mode: mode.into(),
        workload,
        topology,
        missing_ranks: Vec::new(),
    })
}

fn decode_draft_envelope(entries: &[(String, StrictJson)]) -> CursorResult<CursorResume> {
    const KEYS: &[&str] = &["version", "attempt", "cursors"];
    check_keys(entries, KEYS, KEYS)?;
    let attempt = decode_header(entries, "version")?;
    let raw = req_arr(entries, "cursors", "log cursor entries must be a list")?;
    let mut positions = Vec::with_capacity(raw.len());
    let mut seen = BTreeSet::new();
    for entry in raw {
        let StrictJson::Arr(pair) = entry else {
            return Err(inv(
                CURSOR_INVALID_POSITION,
                "log cursor entry is not a [rank, cursor] pair",
            ));
        };
        ensure_inv(
            pair.len() == 2,
            CURSOR_INVALID_POSITION,
            "log cursor entry is not a [rank, cursor] pair",
        )?;
        let (rank, cursor) = validate_rank_and_leaf(pair[0].as_u64(), pair[1].as_str(), &mut seen)?;
        positions.push(CursorPosition {
            rank,
            cursor,
            cell: String::new(),
            local: None,
        });
    }
    Ok(CursorResume {
        positions,
        attempt: Some(attempt),
        version: LOG_CURSOR_VERSION,
        ..Default::default()
    })
}

fn decode_v1_cursor(value: &str, expected: Option<&CursorContext>) -> CursorResult<CursorResume> {
    let (att_s, rem) = value
        .split_once(':')
        .ok_or_else(|| inv(CURSOR_MALFORMED, "log cursor carries no attempt"))?;
    ensure_inv(
        is_canonical_decimal(att_s),
        CURSOR_INVALID_ATTEMPT,
        format!("log cursor attempt {att_s:?} is not a decimal integer"),
    )?;
    let attempt = att_s.parse::<u64>().map_err(|_| {
        inv(
            CURSOR_INVALID_ATTEMPT,
            "log cursor attempt exceeds integer limit",
        )
    })?;
    let make = |positions| {
        Ok(CursorResume {
            positions,
            attempt: Some(attempt),
            version: 1,
            ..Default::default()
        })
    };
    if rem.is_empty() {
        return make(Vec::new());
    }
    let has_rank = rem
        .split_once('=')
        .is_some_and(|(lhs, _)| !lhs.is_empty() && lhs.bytes().all(|b| b.is_ascii_digit()));
    if !has_rank {
        ensure_inv(
            rem.len() <= LOG_CURSOR_MAX_VALUE_BYTES,
            CURSOR_LEAF_TOO_LARGE,
            "log cursor exceeds the leaf size limit",
        )?;
        return make(vec![CursorPosition {
            rank: 0,
            cursor: rem.into(),
            cell: String::new(),
            local: None,
        }]);
    }
    let pieces: Vec<&str> = rem.split('|').collect();
    ensure_inv(
        pieces.len() <= LOG_CURSOR_MAX_ENTRIES,
        CURSOR_TOO_MANY_POSITIONS,
        "log cursor exceeds the entry limit",
    )?;
    let mut positions = Vec::with_capacity(pieces.len());
    let mut seen = BTreeSet::new();
    for piece in pieces {
        let Some((rk_s, cursor)) = piece
            .split_once('=')
            .filter(|(r, c)| !c.is_empty() && is_canonical_decimal(r))
        else {
            return Err(inv(
                CURSOR_RESET_REQUIRED,
                format!("legacy log cursor piece {piece:?} is not rank=cursor"),
            ));
        };
        let nested = cursor
            .split_once(':')
            .is_some_and(|(p, _)| is_canonical_decimal(p))
            || cursor.starts_with(LOG_CURSOR_PREFIX);
        ensure_inv(
            !nested,
            CURSOR_RESET_REQUIRED,
            format!("legacy log cursor nests a cursor at rank {rk_s}"),
        )?;
        ensure_inv(
            cursor.len() <= LOG_CURSOR_MAX_VALUE_BYTES,
            CURSOR_LEAF_TOO_LARGE,
            "log cursor exceeds the leaf size limit",
        )?;
        let rank = rk_s
            .parse::<u64>()
            .map_err(|_| inv(CURSOR_INVALID_RANK, "log cursor rank exceeds integer limit"))?;
        ensure_inv(
            seen.insert(rank),
            CURSOR_DUPLICATE_RANK,
            format!("legacy log cursor names rank {rank} twice"),
        )?;
        positions.push(CursorPosition {
            rank,
            cursor: cursor.into(),
            cell: String::new(),
            local: None,
        });
    }
    if positions.len() > 1 {
        let exp = expected.and_then(|c| c.ranks.as_ref()).ok_or_else(|| {
            inv(
                CURSOR_RESET_REQUIRED,
                "a multi-rank legacy log cursor is reversible only against a known rank set",
            )
        })?;
        if seen != exp.iter().copied().collect::<BTreeSet<_>>() {
            return Err(incompat(
                CURSOR_RESET_REQUIRED,
                "legacy log cursor rank set does not match this attempt's ranks",
            ));
        }
    }
    make(positions)
}

fn bind_cursor(
    mut resume: CursorResume,
    expected: Option<&CursorContext>,
) -> CursorResult<CursorResume> {
    let Some(exp) = expected else {
        return Ok(resume);
    };
    for (got, want, reason, detail) in [
        (
            &resume.kind,
            &exp.kind,
            CURSOR_KIND_MISMATCH,
            format!("log cursor was minted for kind {:?}", resume.kind),
        ),
        (
            &resume.mode,
            &exp.mode,
            CURSOR_MODE_MISMATCH,
            format!("log cursor was minted for the {:?} read mode", resume.mode),
        ),
        (
            &resume.workload,
            &exp.workload,
            CURSOR_WORKLOAD_MISMATCH,
            format!("log cursor was minted for workload {:?}", resume.workload),
        ),
        (
            &resume.topology,
            &exp.topology,
            CURSOR_TOPOLOGY_CHANGED,
            "log cursor was minted for a different attempt topology".into(),
        ),
    ] {
        if !got.is_empty() && !want.is_empty() && got != want {
            return Err(incompat(reason, detail));
        }
    }
    if let (Some(ra), Some(ea)) = (resume.attempt, exp.attempt) {
        if ra != ea {
            return Err(incompat(
                CURSOR_ATTEMPT_CHANGED,
                format!("log cursor belongs to attempt {ra}"),
            ));
        }
    }
    if let Some(ref ranks) = exp.ranks {
        let allowed: BTreeSet<u64> = ranks.iter().copied().collect();
        let present: BTreeSet<u64> = resume.positions.iter().map(|p| p.rank).collect();
        let unknown: Vec<String> = present
            .difference(&allowed)
            .map(ToString::to_string)
            .collect();
        if !unknown.is_empty() {
            return Err(incompat(
                CURSOR_UNKNOWN_RANK,
                format!(
                    "log cursor names rank(s) outside this attempt: {}",
                    unknown.join(", ")
                ),
            ));
        }
        resume.missing_ranks = allowed.difference(&present).copied().collect();
    }
    Ok(resume)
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
