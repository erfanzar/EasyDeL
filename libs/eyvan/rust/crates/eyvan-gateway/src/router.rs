// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Pure prefix-cache locality index and composite load/KV-aware replica router.
//!
//! Bit-exact port of `eyvan/domain/inference_router.py`.

use std::collections::{HashMap, HashSet};

use blake2::digest::consts::{U4, U8};
use blake2::{Blake2b, Digest};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Maximum number of prefix chunks hashed per prompt (matches Python `MAX_PREFIX_CHUNKS`).
pub const MAX_PREFIX_CHUNKS: usize = 512;

type Blake2b8 = Blake2b<U8>;
type Blake2b4 = Blake2b<U4>;

/// Extract text blocks from OpenAI or Anthropic message/system `content` fields.
fn extract_text_blocks(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let mut parts: Vec<&str> = Vec::new();
            for item in items {
                match item {
                    Value::String(s) => parts.push(s.as_str()),
                    Value::Object(map) => {
                        if let Some(Value::String(text)) = map.get("text") {
                            parts.push(text.as_str());
                        } else if let Some(Value::String(input_text)) = map.get("input_text") {
                            parts.push(input_text.as_str());
                        }
                    }
                    _ => {}
                }
            }
            parts.join("\n")
        }
        Value::Object(map) => match map.get("text") {
            Some(Value::String(text)) => text.clone(),
            _ => String::new(),
        },
        _ => String::new(),
    }
}

/// Convert an optional JSON value using Python's `str(val or default)` semantics.
fn python_str_or_default(val: Option<&Value>, default: &str) -> String {
    match val {
        None | Some(Value::Null) => default.to_string(),
        Some(Value::String(s)) => {
            if s.is_empty() {
                default.to_string()
            } else {
                s.clone()
            }
        }
        Some(Value::Bool(b)) => {
            if *b {
                "True".to_string()
            } else {
                default.to_string()
            }
        }
        Some(Value::Number(n)) => {
            if let Some(i) = n.as_i64() {
                if i == 0 {
                    default.to_string()
                } else {
                    i.to_string()
                }
            } else if let Some(u) = n.as_u64() {
                if u == 0 {
                    default.to_string()
                } else {
                    u.to_string()
                }
            } else if let Some(f) = n.as_f64() {
                if f == 0.0 {
                    default.to_string()
                } else {
                    format_python_float(f)
                }
            } else {
                n.to_string()
            }
        }
        Some(Value::Array(arr)) => {
            if arr.is_empty() {
                default.to_string()
            } else {
                val.map_or_else(|| default.to_string(), Value::to_string)
            }
        }
        Some(Value::Object(obj)) => {
            if obj.is_empty() {
                default.to_string()
            } else {
                val.map_or_else(|| default.to_string(), Value::to_string)
            }
        }
    }
}

/// Format a finite `f64` to match Python's `json.dumps` / `repr(float)` output.
///
/// CPython's `PyOS_double_to_string(..., 'r', ...)` uses shortest round-trip digits
/// and switches to scientific notation iff `0 < |v| < 1e-4` or `|v| >= 1e16`.
fn format_python_float(v: f64) -> String {
    if !v.is_finite() {
        return "null".to_string();
    }
    if v == 0.0 {
        return if v.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        };
    }

    let raw = serde_json::to_string(&v).unwrap_or_else(|_| v.to_string());
    let (neg, unsigned) = match raw.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, raw.as_str()),
    };
    let (mantissa, base_exp) = match unsigned.find(['e', 'E']) {
        Some(idx) => {
            let exp: i32 = unsigned[idx + 1..].parse().unwrap_or(0);
            (&unsigned[..idx], exp)
        }
        None => (unsigned, 0),
    };

    let (raw_digits, frac_len): (String, i32) = match mantissa.find('.') {
        Some(dot) => {
            let mut s = String::with_capacity(mantissa.len() - 1);
            s.push_str(&mantissa[..dot]);
            s.push_str(&mantissa[dot + 1..]);
            (s, (mantissa.len() - dot - 1) as i32)
        }
        None => (mantissa.to_string(), 0),
    };

    let trimmed_leading = raw_digits.trim_start_matches('0');
    let sig_digits = trimmed_leading.trim_end_matches('0');
    if sig_digits.is_empty() {
        return if neg {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        };
    }
    let trailing_zeros = (trimmed_leading.len() - sig_digits.len()) as i32;
    let lowest_digit_exp = base_exp - frac_len + trailing_zeros;
    let sci_exp = lowest_digit_exp + (sig_digits.len() as i32) - 1;

    let mut out = String::with_capacity(sig_digits.len() + 12);
    if neg {
        out.push('-');
    }

    if !(-4..16).contains(&sci_exp) {
        let mut chars = sig_digits.chars();
        if let Some(first) = chars.next() {
            out.push(first);
        }
        let rest = chars.as_str();
        if !rest.is_empty() {
            out.push('.');
            out.push_str(rest);
        }
        out.push('e');
        if sci_exp < 0 {
            out.push('-');
        } else {
            out.push('+');
        }
        let abs_exp = sci_exp.unsigned_abs();
        use std::fmt::Write as _;
        let _ = write!(out, "{abs_exp:02}");
        return out;
    }

    let int_digits = sci_exp + 1;
    if int_digits <= 0 {
        out.push_str("0.");
        for _ in 0..(-int_digits) {
            out.push('0');
        }
        out.push_str(sig_digits);
    } else if (int_digits as usize) >= sig_digits.len() {
        out.push_str(sig_digits);
        for _ in 0..(int_digits as usize - sig_digits.len()) {
            out.push('0');
        }
        out.push_str(".0");
    } else {
        let split = int_digits as usize;
        out.push_str(&sig_digits[..split]);
        out.push('.');
        out.push_str(&sig_digits[split..]);
    }
    out
}

/// Escape a JSON string matching Python's `json.dumps(..., ensure_ascii=True)`.
fn write_python_json_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if (c as u32) <= 0x7e => out.push(c),
            c => {
                use std::fmt::Write as _;
                let code = c as u32;
                if code <= 0xFFFF {
                    let _ = write!(out, "\\u{code:04x}");
                } else {
                    let adj = code - 0x10000;
                    let hi = 0xD800 + (adj >> 10);
                    let lo = 0xDC00 + (adj & 0x3FF);
                    let _ = write!(out, "\\u{hi:04x}\\u{lo:04x}");
                }
            }
        }
    }
    out.push('"');
}

/// Serialize a JSON value identically to Python `json.dumps(v, sort_keys=True, separators=(",", ":"))`.
fn write_python_json(val: &Value, out: &mut String) {
    match val {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                use std::fmt::Write as _;
                let _ = write!(out, "{i}");
            } else if let Some(u) = n.as_u64() {
                use std::fmt::Write as _;
                let _ = write!(out, "{u}");
            } else if let Some(f) = n.as_f64() {
                out.push_str(&format_python_float(f));
            } else {
                out.push_str(&n.to_string());
            }
        }
        Value::String(s) => write_python_json_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_python_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            // `serde_json::Map` without `preserve_order` is a BTreeMap sorted by UTF-8 bytes,
            // which matches Unicode code-point order (`sort_keys=True` in Python).
            // Sort explicitly by key slice to stay resilient even if `preserve_order` is ever enabled.
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            out.push('{');
            for (idx, (k, v)) in entries.into_iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_python_json_string(k, out);
                out.push(':');
                write_python_json(v, out);
            }
            out.push('}');
        }
    }
}

/// Extract a deterministic prompt prefix string from OpenAI or Anthropic payloads.
///
/// Exact parity with `eyvan.domain.inference_router.extract_canonical_prefix`.
pub fn extract_canonical_prefix(payload: &Value) -> String {
    let Some(obj) = payload.as_object() else {
        return String::new();
    };
    let mut segments: Vec<String> = Vec::new();

    if let Some(system) = obj.get("system") {
        if !system.is_null() {
            let sys_txt = extract_text_blocks(system);
            if !sys_txt.is_empty() {
                segments.push(format!("system\x1f{sys_txt}"));
            }
        }
    }

    if let Some(Value::String(instructions)) = obj.get("instructions") {
        if !instructions.is_empty() {
            segments.push(format!("instructions\x1f{instructions}"));
        }
    }

    if let Some(tools @ Value::Array(items)) = obj.get("tools") {
        if !items.is_empty() {
            let mut dumped = String::from("tools\x1f");
            write_python_json(tools, &mut dumped);
            segments.push(dumped);
        }
    }

    if let Some(Value::Array(messages)) = obj.get("messages") {
        for msg in messages {
            let Some(msg_map) = msg.as_object() else {
                continue;
            };
            let role = python_str_or_default(msg_map.get("role"), "");
            let text = msg_map
                .get("content")
                .map_or_else(String::new, extract_text_blocks);
            segments.push(format!("{role}\x1f{text}"));
        }
    }

    if let Some(prompt) = obj.get("prompt") {
        match prompt {
            Value::String(s) if !s.is_empty() => {
                segments.push(format!("prompt\x1f{s}"));
            }
            Value::Array(items) if !items.is_empty() => {
                if let Value::String(first) = &items[0] {
                    if !first.is_empty() {
                        segments.push(format!("prompt\x1f{first}"));
                    }
                }
            }
            _ => {}
        }
    }

    if let Some(inp) = obj.get("input") {
        if !inp.is_null() {
            match inp {
                Value::String(s) if !s.is_empty() => {
                    segments.push(format!("input\x1f{s}"));
                }
                Value::Array(items) => {
                    for item in items {
                        match item {
                            Value::String(s) => {
                                segments.push(format!("input\x1f{s}"));
                            }
                            Value::Object(item_map) => {
                                let role = python_str_or_default(item_map.get("role"), "input");
                                let text = item_map
                                    .get("content")
                                    .map_or_else(String::new, extract_text_blocks);
                                if !text.is_empty() {
                                    segments.push(format!("{role}\x1f{text}"));
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
    }

    segments.join("\x1e")
}

/// Compute chained 64-bit BLAKE2b chunk hashes over `text` sliced by Unicode scalar count.
///
/// Exact parity with `eyvan.domain.inference_router.compute_prefix_chunk_hashes`.
pub fn compute_prefix_chunk_hashes(
    text: &str,
    chunk_chars: usize,
    max_chunks: usize,
) -> Vec<[u8; 8]> {
    if text.is_empty() || chunk_chars == 0 || max_chunks == 0 {
        return Vec::new();
    }

    let mut hashes: Vec<[u8; 8]> = Vec::new();
    let mut prev: Option<[u8; 8]> = None;
    let mut chars = text.char_indices().peekable();
    let mut chunks_emitted = 0usize;

    while chunks_emitted < max_chunks {
        let Some(&(start_byte, _)) = chars.peek() else {
            break;
        };
        let mut count = 0usize;
        let mut end_byte = text.len();
        while count < chunk_chars {
            if let Some((idx, ch)) = chars.next() {
                end_byte = idx + ch.len_utf8();
                count += 1;
            } else {
                break;
            }
        }
        let chunk_bytes = &text.as_bytes()[start_byte..end_byte];
        let mut hasher = Blake2b8::new();
        if let Some(p) = prev {
            hasher.update(p);
        }
        hasher.update(chunk_bytes);
        let digest_bytes = hasher.finalize();
        let mut digest = [0u8; 8];
        digest.copy_from_slice(&digest_bytes);
        hashes.push(digest);
        prev = Some(digest);
        chunks_emitted += 1;
    }

    hashes
}

#[derive(Debug)]
struct PrefixSlot {
    key: [u8; 8],
    replicas: HashMap<String, f64>,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Bounded O(1) LRU + TTL prefix-cache index mapping chained prompt chunks to replicas.
///
/// Exact parity with `eyvan.domain.inference_router.PrefixLocalityIndex`, backed by a
/// safe slab doubly-linked list with slot reuse and full cleanup on churn.
#[derive(Debug)]
pub struct PrefixLocalityIndex {
    ttl_s: f64,
    max_entries: usize,
    slots: Vec<Option<PrefixSlot>>,
    free_slots: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    key_to_slot: HashMap<[u8; 8], usize>,
    replica_keys: HashMap<String, HashSet<[u8; 8]>>,
}

impl PrefixLocalityIndex {
    /// Construct a new bounded prefix index matching Python's floor clamps (`ttl_s >= 1.0`, `max_entries >= 64`).
    pub fn new(ttl_s: f64, max_entries: usize) -> Self {
        let clamped_ttl = if ttl_s.is_finite() {
            ttl_s.max(1.0)
        } else {
            1.0
        };
        Self {
            ttl_s: clamped_ttl,
            max_entries: max_entries.max(64),
            slots: Vec::new(),
            free_slots: Vec::new(),
            head: None,
            tail: None,
            key_to_slot: HashMap::new(),
            replica_keys: HashMap::new(),
        }
    }

    pub fn ttl_s(&self) -> f64 {
        self.ttl_s
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn len(&self) -> usize {
        self.key_to_slot.len()
    }

    pub fn is_empty(&self) -> bool {
        self.key_to_slot.is_empty()
    }

    fn detach(&mut self, idx: usize) {
        let (prev, next) = {
            let slot = self.slots[idx].as_ref().expect("slot must exist");
            (slot.prev, slot.next)
        };
        if let Some(p) = prev {
            if let Some(ps) = self.slots[p].as_mut() {
                ps.next = next;
            }
        } else {
            self.head = next;
        }
        if let Some(n) = next {
            if let Some(ns) = self.slots[n].as_mut() {
                ns.prev = prev;
            }
        } else {
            self.tail = prev;
        }
        if let Some(slot) = self.slots[idx].as_mut() {
            slot.prev = None;
            slot.next = None;
        }
    }

    fn push_back(&mut self, idx: usize) {
        let old_tail = self.tail;
        if let Some(t) = old_tail {
            if let Some(ts) = self.slots[t].as_mut() {
                ts.next = Some(idx);
            }
        } else {
            self.head = Some(idx);
        }
        if let Some(slot) = self.slots[idx].as_mut() {
            slot.prev = old_tail;
            slot.next = None;
        }
        self.tail = Some(idx);
    }

    fn move_to_end(&mut self, idx: usize) {
        if self.tail == Some(idx) {
            return;
        }
        self.detach(idx);
        self.push_back(idx);
    }

    fn alloc_slot(&mut self, key: [u8; 8]) -> usize {
        let slot = PrefixSlot {
            key,
            replicas: HashMap::new(),
            prev: None,
            next: None,
        };
        if let Some(idx) = self.free_slots.pop() {
            self.slots[idx] = Some(slot);
            idx
        } else {
            let idx = self.slots.len();
            self.slots.push(Some(slot));
            idx
        }
    }

    fn remove_slot(&mut self, idx: usize) -> PrefixSlot {
        self.detach(idx);
        let slot = self.slots[idx].take().expect("slot must exist");
        self.key_to_slot.remove(&slot.key);
        self.free_slots.push(idx);
        if self.key_to_slot.is_empty() {
            // Reclaim slab storage completely once empty so churn never leaks memory.
            self.slots.clear();
            self.slots.shrink_to_fit();
            self.free_slots.clear();
            self.free_slots.shrink_to_fit();
            self.key_to_slot.shrink_to_fit();
            self.replica_keys.shrink_to_fit();
        }
        slot
    }

    fn evict_if_needed(&mut self) {
        while self.key_to_slot.len() > self.max_entries {
            let Some(oldest_idx) = self.head else {
                break;
            };
            let oldest = self.remove_slot(oldest_idx);
            for replica_id in oldest.replicas.keys() {
                if let Some(keys) = self.replica_keys.get_mut(replica_id) {
                    keys.remove(&oldest.key);
                    if keys.is_empty() {
                        self.replica_keys.remove(replica_id);
                    }
                }
            }
        }
    }

    /// Record that `replica_id` has cached/served `chunk_hashes` at timestamp `now`.
    pub fn record_route(&mut self, chunk_hashes: &[[u8; 8]], replica_id: &str, now: f64) {
        if chunk_hashes.is_empty() || replica_id.is_empty() {
            return;
        }
        for &key in chunk_hashes {
            let idx = if let Some(&existing_idx) = self.key_to_slot.get(&key) {
                self.move_to_end(existing_idx);
                existing_idx
            } else {
                let new_idx = self.alloc_slot(key);
                self.key_to_slot.insert(key, new_idx);
                self.push_back(new_idx);
                new_idx
            };
            if let Some(slot) = self.slots[idx].as_mut() {
                slot.replicas.insert(replica_id.to_string(), now);
            }
            self.replica_keys
                .entry(replica_id.to_string())
                .or_default()
                .insert(key);
        }
        self.evict_if_needed();
    }

    /// Return longest-prefix match fraction in `[0.0, 1.0]` per eligible replica.
    pub fn match_fractions(
        &mut self,
        chunk_hashes: &[[u8; 8]],
        eligible_replicas: &[String],
        now: f64,
    ) -> HashMap<String, f64> {
        let total = chunk_hashes.len();
        if total == 0 || eligible_replicas.is_empty() {
            return eligible_replicas
                .iter()
                .map(|rid| (rid.clone(), 0.0))
                .collect();
        }

        let mut active: HashSet<String> = eligible_replicas.iter().cloned().collect();
        let mut matched_counts: HashMap<String, usize> =
            active.iter().map(|rid| (rid.clone(), 0usize)).collect();
        let cutoff = now - self.ttl_s;

        for (idx, &key) in chunk_hashes.iter().enumerate() {
            if active.is_empty() {
                break;
            }
            let Some(&slot_idx) = self.key_to_slot.get(&key) else {
                break;
            };
            self.move_to_end(slot_idx);
            let mut still_matching: HashSet<String> = HashSet::new();
            let mut expired: Vec<String> = Vec::new();
            if let Some(slot) = self.slots[slot_idx].as_ref() {
                for rid in &active {
                    if let Some(&touched) = slot.replicas.get(rid) {
                        if touched < cutoff {
                            expired.push(rid.clone());
                        } else {
                            matched_counts.insert(rid.clone(), idx + 1);
                            still_matching.insert(rid.clone());
                        }
                    }
                }
            }
            if !expired.is_empty() {
                if let Some(slot) = self.slots[slot_idx].as_mut() {
                    for rid in &expired {
                        slot.replicas.remove(rid);
                    }
                }
                for rid in &expired {
                    let should_remove_replica = if let Some(keys) = self.replica_keys.get_mut(rid) {
                        keys.remove(&key);
                        keys.is_empty()
                    } else {
                        false
                    };
                    if should_remove_replica {
                        self.replica_keys.remove(rid);
                    }
                }
            }
            active = still_matching;
        }

        let inv_total = 1.0_f64 / (total as f64);
        eligible_replicas
            .iter()
            .map(|rid| {
                let count = matched_counts.get(rid).copied().unwrap_or(0);
                (rid.clone(), (count as f64) * inv_total)
            })
            .collect()
    }

    /// Remove every prefix entry held by `replica_id` (called on drain/termination).
    pub fn invalidate_replica(&mut self, replica_id: &str) -> usize {
        let Some(keys) = self.replica_keys.remove(replica_id) else {
            return 0;
        };
        if keys.is_empty() {
            return 0;
        }
        let mut removed = 0usize;
        for key in keys {
            if let Some(&slot_idx) = self.key_to_slot.get(&key) {
                let should_remove_node = if let Some(slot) = self.slots[slot_idx].as_mut() {
                    if slot.replicas.remove(replica_id).is_some() {
                        removed += 1;
                    }
                    slot.replicas.is_empty()
                } else {
                    false
                };
                if should_remove_node {
                    let _ = self.remove_slot(slot_idx);
                }
            }
        }
        removed
    }

    /// Return the number of tracked prefix chunks currently associated with `replica_id`.
    pub fn replica_cached_chunks(&self, replica_id: &str) -> usize {
        self.replica_keys.get(replica_id).map_or(0, HashSet::len)
    }

    /// Return all replica IDs currently referenced by this index.
    pub fn tracked_replicas(&self) -> Vec<String> {
        self.replica_keys.keys().cloned().collect()
    }
}

/// Weights and thresholds for composite replica routing.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct RouterScoringWeights {
    pub weight_prefix_hit: f64,
    pub weight_load: f64,
    pub weight_kv_pressure: f64,
    pub weight_ttft: f64,
    pub kv_soft_limit: f64,
    pub preemption_warn_penalty: f64,
    pub idle_bonus: f64,
}

impl Default for RouterScoringWeights {
    fn default() -> Self {
        Self {
            weight_prefix_hit: 0.45,
            weight_load: 0.30,
            weight_kv_pressure: 0.20,
            weight_ttft: 0.05,
            kv_soft_limit: 0.85,
            preemption_warn_penalty: 0.35,
            idle_bonus: 0.05,
        }
    }
}

/// Immutable view of one eligible replica for a routing decision.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplicaRoutingCandidate {
    pub replica_id: String,
    pub endpoint_url: String,
    #[serde(default)]
    pub is_preemption_warn: bool,
    #[serde(default)]
    pub running_requests: i64,
    #[serde(default)]
    pub waiting_requests: i64,
    #[serde(default)]
    pub router_inflight: i64,
    #[serde(default = "default_capacity_seqs")]
    pub capacity_seqs: i64,
    #[serde(default)]
    pub kv_cache_utilization: Option<f64>,
    #[serde(default)]
    pub ttft_ms_ewma: Option<f64>,
}

const fn default_capacity_seqs() -> i64 {
    32
}

/// Scored replica returned in preference order by [`rank_replicas`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RankedReplica {
    pub replica_id: String,
    pub endpoint_url: String,
    pub score: f64,
    pub prefix_hit_fraction: f64,
    pub effective_load: f64,
    pub kv_pressure: f64,
}

fn median_f64(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

/// Round to 6 decimal places using round-half-to-even (matching Python `round(x, 6)`).
fn round_half_to_even_6(val: f64) -> f64 {
    if !val.is_finite() {
        return val;
    }
    let rounded = (val * 1_000_000.0).round_ties_even() / 1_000_000.0;
    if rounded == 0.0 {
        0.0
    } else {
        rounded
    }
}

/// Score and rank eligible replicas balancing prefix locality, load, KV pressure, and TTFT.
///
/// Exact parity with `eyvan.domain.inference_router.rank_replicas`.
pub fn rank_replicas(
    candidates: &[ReplicaRoutingCandidate],
    prefix_hits: Option<&HashMap<String, f64>>,
    weights: Option<RouterScoringWeights>,
    tie_break_seed: i64,
) -> Vec<RankedReplica> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let w = weights.unwrap_or_default();

    let ttft_values: Vec<f64> = candidates
        .iter()
        .filter_map(|c| c.ttft_ms_ewma)
        .filter(|&v| v > 0.0)
        .collect();
    let ttft_ref = if ttft_values.is_empty() {
        100.0
    } else {
        100.0_f64.max(median_f64(ttft_values))
    };

    let mut ranked: Vec<(f64, u32, RankedReplica)> = Vec::with_capacity(candidates.len());
    for c in candidates {
        let raw_hit = prefix_hits
            .and_then(|m| m.get(&c.replica_id).copied())
            .unwrap_or(0.0);
        let p_hit = raw_hit.clamp(0.0, 1.0);
        let inflight = c.running_requests.max(c.router_inflight);
        let cap = c.capacity_seqs.max(1);
        let load = (((inflight + c.waiting_requests.max(0)) as f64) / (cap as f64)).min(1.5);

        let kv_raw = match c.kv_cache_utilization {
            None => 0.0,
            Some(v) => v.clamp(0.0, 1.0),
        };
        let kv_excess = (kv_raw - w.kv_soft_limit).max(0.0);
        let kv_pen = kv_raw + 2.0 * (kv_excess * kv_excess);

        let ttft_norm = match c.ttft_ms_ewma {
            Some(v) if v > 0.0 && v.is_finite() => (v / ttft_ref).min(1.0),
            _ => 0.0,
        };

        let is_idle = inflight == 0 && c.waiting_requests == 0;
        let score = w.weight_prefix_hit * p_hit
            - w.weight_load * load
            - w.weight_kv_pressure * kv_pen
            - w.weight_ttft * ttft_norm
            + if is_idle { w.idle_bonus } else { 0.0 }
            - if c.is_preemption_warn {
                w.preemption_warn_penalty
            } else {
                0.0
            };

        let mut tie_hasher = Blake2b4::new();
        tie_hasher.update(format!("{tie_break_seed}:{}", c.replica_id).as_bytes());
        let tie_digest = tie_hasher.finalize();
        let tie = u32::from_be_bytes([tie_digest[0], tie_digest[1], tie_digest[2], tie_digest[3]]);

        ranked.push((
            round_half_to_even_6(score),
            tie,
            RankedReplica {
                replica_id: c.replica_id.clone(),
                endpoint_url: c.endpoint_url.clone(),
                score,
                prefix_hit_fraction: p_hit,
                effective_load: load,
                kv_pressure: kv_pen,
            },
        ));
    }

    ranked.sort_by(|a, b| {
        let score_ord = (-a.0).total_cmp(&(-b.0));
        if score_ord != std::cmp::Ordering::Equal {
            score_ord
        } else {
            a.1.cmp(&b.1)
        }
    });
    ranked.into_iter().map(|item| item.2).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonical_prefix_and_chunks_work_for_openai_and_anthropic() {
        let payload = json!({
            "system": [{"type": "text", "text": "You are helpful."}],
            "tools": [{"type": "function", "function": {"name": "calc", "parameters": {"b": 1, "a": "café"}}}],
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": [{"input_text": "Hi"}]}
            ]
        });
        let prefix = extract_canonical_prefix(&payload);
        assert!(prefix.starts_with("system\x1fYou are helpful.\x1etools\x1f"));
        assert!(prefix.contains(r#""a":"caf\u00e9","b":1"#));
        assert!(prefix.ends_with("\x1euser\x1fHello\x1eassistant\x1fHi"));

        let hashes = compute_prefix_chunk_hashes(&prefix, 32, MAX_PREFIX_CHUNKS);
        assert!(hashes.len() >= 3);
    }

    #[test]
    fn prefix_locality_lru_ttl_and_invalidation_bound_memory() {
        let mut idx = PrefixLocalityIndex::new(60.0, 64);
        let hashes: Vec<[u8; 8]> = (0u64..80).map(u64::to_be_bytes).collect();
        idx.record_route(&hashes, "r1", 100.0);
        assert_eq!(idx.len(), 64);
        assert_eq!(idx.replica_cached_chunks("r1"), 64);

        // TTL expiration removes stale hit
        let hits_fresh = idx.match_fractions(&hashes[16..20], &["r1".to_string()], 120.0);
        assert!((hits_fresh["r1"] - 1.0).abs() < 1e-12);
        let hits_stale = idx.match_fractions(&hashes[16..20], &["r1".to_string()], 200.0);
        assert_eq!(hits_stale["r1"], 0.0);

        // Invalidation clears everything
        idx.record_route(&hashes[0..10], "r2", 210.0);
        assert!(idx.invalidate_replica("r2") == 10);
        assert_eq!(idx.replica_cached_chunks("r2"), 0);
    }

    #[test]
    fn rank_replicas_prefers_hot_then_spills_under_kv_pressure() {
        let mut hits = HashMap::new();
        hits.insert("r1".to_string(), 0.9);
        hits.insert("r2".to_string(), 0.0);

        let ranked = rank_replicas(
            &[
                ReplicaRoutingCandidate {
                    replica_id: "r1".to_string(),
                    endpoint_url: "http://198.51.100.10:8000".to_string(),
                    is_preemption_warn: false,
                    running_requests: 4,
                    waiting_requests: 0,
                    router_inflight: 0,
                    capacity_seqs: 32,
                    kv_cache_utilization: Some(0.40),
                    ttft_ms_ewma: None,
                },
                ReplicaRoutingCandidate {
                    replica_id: "r2".to_string(),
                    endpoint_url: "http://198.51.100.11:8000".to_string(),
                    is_preemption_warn: false,
                    running_requests: 0,
                    waiting_requests: 0,
                    router_inflight: 0,
                    capacity_seqs: 32,
                    kv_cache_utilization: Some(0.10),
                    ttft_ms_ewma: None,
                },
            ],
            Some(&hits),
            None,
            0,
        );
        assert_eq!(ranked[0].replica_id, "r1");

        let ranked_spill = rank_replicas(
            &[
                ReplicaRoutingCandidate {
                    replica_id: "r1".to_string(),
                    endpoint_url: "http://198.51.100.10:8000".to_string(),
                    is_preemption_warn: false,
                    running_requests: 32,
                    waiting_requests: 16,
                    router_inflight: 0,
                    capacity_seqs: 32,
                    kv_cache_utilization: Some(0.98),
                    ttft_ms_ewma: None,
                },
                ReplicaRoutingCandidate {
                    replica_id: "r2".to_string(),
                    endpoint_url: "http://198.51.100.11:8000".to_string(),
                    is_preemption_warn: false,
                    running_requests: 0,
                    waiting_requests: 0,
                    router_inflight: 0,
                    capacity_seqs: 32,
                    kv_cache_utilization: Some(0.10),
                    ttft_ms_ewma: None,
                },
            ],
            Some(&hits),
            None,
            0,
        );
        assert_eq!(ranked_spill[0].replica_id, "r2");
    }
}
