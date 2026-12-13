// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Strict boundary validation for all 8 tracking streams.

use std::collections::{BTreeSet, HashMap, HashSet};

use serde_json::{json, Map, Number, Value};

use crate::bigint::BigInt;
use crate::format::{
    decode_value, for_each_segment_line_with_limits, is_allowed_media_type, validate_metric_key,
    validate_sha256, FormatError, EPISODE_KINDS, FINISH_STATUSES, FORMAT_VERSION,
    MAX_COMPRESSED_SEGMENT_BYTES, MAX_HIST_BINS, MAX_SEGMENT_BYTES, MAX_SEGMENT_LINE_BYTES,
    MAX_SEGMENT_RECORDS, META_OPS, STREAM_COMPLETIONS, STREAM_EPISODES, STREAM_HIST, STREAM_MEDIA,
    STREAM_META, STREAM_ROLLOUTS, STREAM_TABLES,
};

pub const MAX_BLOB_BYTES: u64 = 64 * 1024 * 1024;
pub const DROP_KEYS: &[&str] = &["keys", "rate", "invalid", "queue"];
pub const VALID_VISIBILITIES: &[&str] = &["private", "shared", "team"];

pub fn is_phase3_stream(stream: &str) -> bool {
    matches!(
        stream,
        STREAM_ROLLOUTS | STREAM_COMPLETIONS | STREAM_TABLES | STREAM_MEDIA
    )
}

fn err(msg: &str) -> FormatError {
    FormatError(msg.into())
}

fn json_obj(v: Value) -> Map<String, Value> {
    match v {
        Value::Object(m) => m,
        _ => Map::new(),
    }
}

fn to_json_str<T: serde::Serialize>(val: &T) -> Result<String, FormatError> {
    serde_json::to_string(val).map_err(|e| FormatError(e.to_string()))
}

pub fn finite(value: &Value) -> Result<f64, FormatError> {
    value
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| err("expected a finite number"))
}

pub fn finite_value(value: &Value) -> Result<Value, FormatError> {
    Number::from_f64(finite(value)?)
        .map(Value::Number)
        .ok_or_else(|| err("expected a finite number"))
}

pub fn parse_bigint(value: &Value) -> Result<BigInt, FormatError> {
    match value {
        Value::Number(n) => {
            BigInt::parse_json_int(n.as_str()).ok_or_else(|| err("expected an integer"))
        }
        _ => Err(err("expected an integer")),
    }
}

pub fn count_i64(value: &Value) -> Result<i64, FormatError> {
    let bi = parse_bigint(value)?;
    if bi.is_negative() {
        return Err(err("expected a nonnegative integer"));
    }
    bi.to_i64()
        .ok_or_else(|| err("integer exceeds index range"))
}

pub fn signed_i64(value: &Value) -> Result<i64, FormatError> {
    parse_bigint(value)?
        .to_i64()
        .ok_or_else(|| err("integer outside permitted range"))
}

pub fn nonneg_bigint(value: &Value) -> Result<BigInt, FormatError> {
    let bi = parse_bigint(value)?;
    if bi.is_negative() {
        Err(err("integer outside permitted range"))
    } else {
        Ok(bi)
    }
}

fn opt_bigint_value(value: &Value, nonneg: bool) -> Result<Value, FormatError> {
    if value.is_null() {
        return Ok(Value::Null);
    }
    let bi = if nonneg {
        nonneg_bigint(value)?
    } else {
        parse_bigint(value)?
    };
    Ok(Value::Number(bi.to_json_number()))
}

pub fn bounded_text(value: &Value, max_chars: usize) -> Result<Option<String>, FormatError> {
    match value {
        Value::Null => Ok(None),
        Value::String(s) if s.chars().count() <= max_chars => Ok(Some(s.clone())),
        _ => Err(err("invalid text field")),
    }
}

pub fn required_string(value: &Value, max_chars: Option<usize>) -> Result<String, FormatError> {
    match value {
        Value::String(s) if max_chars.is_none_or(|lim| s.chars().count() <= lim) => Ok(s.clone()),
        _ => Err(err("invalid text field")),
    }
}

fn opt_bool(value: &Value, msg: &str) -> Result<Value, FormatError> {
    match value {
        Value::Null | Value::Bool(_) => Ok(value.clone()),
        _ => Err(err(msg)),
    }
}

fn req_metric_key(record: &Map<String, Value>) -> Result<&str, FormatError> {
    validate_metric_key(
        record["key"]
            .as_str()
            .ok_or_else(|| err("invalid metric or axis name"))?,
    )
}

fn metric_map<F>(obj: &Map<String, Value>, mut f: F) -> Result<Map<String, Value>, FormatError>
where
    F: FnMut(&Value) -> Result<Value, FormatError>,
{
    let mut out = Map::with_capacity(obj.len());
    for (k, v) in obj {
        validate_metric_key(k)?;
        out.insert(k.clone(), f(v)?);
    }
    Ok(out)
}

pub fn axes(value: &Value) -> Result<Map<String, Value>, FormatError> {
    metric_map(
        value
            .as_object()
            .ok_or_else(|| err("axes must be an object"))?,
        finite_value,
    )
}

pub fn encoded(value: &Value) -> Result<Value, FormatError> {
    if let Some(s) = value.as_str() {
        decode_value(value)?;
        return Ok(Value::String(s.to_owned()));
    }
    finite_value(value)
}

pub fn blob_ref(value: &Value) -> Result<Value, FormatError> {
    let obj = value
        .as_object()
        .ok_or_else(|| err("incomplete blob reference"))?;
    let sha = obj
        .get("sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| err("incomplete blob reference"))?;
    let ct = obj
        .get("content_type")
        .and_then(Value::as_str)
        .filter(|c| is_allowed_media_type(c))
        .ok_or_else(|| err("unsupported media content type"))?;
    let bytes_val = obj
        .get("bytes")
        .ok_or_else(|| err("incomplete blob reference"))?;
    validate_sha256(sha)?;
    let bytes_n = count_i64(bytes_val)?;
    if (bytes_n as u64) > MAX_BLOB_BYTES {
        return Err(err("blob bytes exceeds maximum"));
    }
    Ok(json!({ "sha256": sha, "content_type": ct, "bytes": bytes_n }))
}

fn require_fields(record: &Map<String, Value>, fields: &[&str]) -> Result<(), FormatError> {
    if fields.iter().all(|f| record.contains_key(*f)) {
        Ok(())
    } else {
        Err(err("incomplete tracking record"))
    }
}

fn check_nested_json_finite(value: &Value) -> Result<(), FormatError> {
    match value {
        Value::Number(n) => {
            let s = n.as_str();
            if (s.contains('.') || s.contains('e') || s.contains('E'))
                && !n.as_f64().is_some_and(f64::is_finite)
            {
                return Err(err("non-finite nested float"));
            }
            Ok(())
        }
        Value::Array(items) => items.iter().try_for_each(check_nested_json_finite),
        Value::Object(map) => map.values().try_for_each(check_nested_json_finite),
        _ => Ok(()),
    }
}

#[derive(Debug, Clone)]
pub enum ValidatedRecord {
    Meta {
        t: f64,
        op: String,
        payload_json: String,
    },
    Histogram {
        key: String,
        step: i64,
        t: f64,
        axes_json: String,
        payload_json: String,
    },
    Episode {
        step: Option<i64>,
        t: f64,
        axes_json: String,
        payload_json: String,
    },
    Content {
        step: Option<i64>,
        t: f64,
        record: Map<String, Value>,
        payload_json: String,
    },
}

#[derive(Debug, Clone)]
pub struct ScalarRecordRow {
    pub step: i64,
    pub t: f64,
    pub axes_json: Option<String>,
}

impl ScalarRecordRow {
    #[inline]
    pub fn axes_str(&self) -> &str {
        self.axes_json.as_deref().unwrap_or("{}")
    }
}

#[derive(Debug, Clone)]
pub struct ScalarMetricSeries {
    pub metric: String,
    pub points: Vec<(u32, Option<f64>)>,
    pub latest_finite: Option<(i64, i64, f64)>,
}

#[derive(Debug, Clone)]
pub struct DecodedScalarSegment {
    pub records: Vec<ScalarRecordRow>,
    pub series: Vec<ScalarMetricSeries>,
    pub min_t: Option<f64>,
    pub max_t: Option<f64>,
    pub min_step: Option<i64>,
    pub max_step: Option<i64>,
    pub axes_keys: Vec<String>,
}

/// Zero-`Value`, metric-interned streaming decoder for `scalars` segments.
pub fn decode_and_validate_scalar_segment(
    data: &[u8],
) -> Result<DecodedScalarSegment, FormatError> {
    let mut builder = ScalarSegmentBuilder::new();
    for_each_segment_line_with_limits(
        data,
        MAX_COMPRESSED_SEGMENT_BYTES,
        MAX_SEGMENT_BYTES,
        MAX_SEGMENT_LINE_BYTES,
        MAX_SEGMENT_RECORDS,
        |line_number, text| {
            let line_err = || FormatError(format!("corrupt tracking segment line {line_number}"));
            if let Some(res) = try_parse_scalar_line_fast(text, &mut builder) {
                return res.map_err(|_| line_err());
            }
            let Value::Object(map) = serde_json::from_str::<Value>(text).map_err(|_| line_err())?
            else {
                return Err(line_err());
            };
            validate_scalar_into_builder(&map, &mut builder).map_err(|_| line_err())
        },
    )?;
    Ok(builder.finish())
}

#[inline]
fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

#[inline]
fn scan_plain_str<'a>(text: &'a str, b: &[u8], i: usize) -> Option<(&'a str, usize)> {
    if b.get(i) != Some(&b'"') {
        return None;
    }
    let start = i + 1;
    let mut j = start;
    while j < b.len() {
        match b[j] {
            b'"' => return Some((&text[start..j], j + 1)),
            b'\\' | 0..=0x1f => return None,
            _ => j += 1,
        }
    }
    None
}

#[inline]
fn scan_digits(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    i
}

#[inline]
fn scan_finite_f64(text: &str, b: &[u8], mut i: usize) -> Option<(f64, usize)> {
    let start = i;
    if b.get(i) == Some(&b'-') {
        i += 1;
    }
    match b.get(i).copied() {
        Some(b'0') => {
            i += 1;
            if b.get(i).is_some_and(u8::is_ascii_digit) {
                return None;
            }
        }
        Some(b'1'..=b'9') => i = scan_digits(b, i + 1),
        _ => return None,
    }
    if b.get(i) == Some(&b'.') {
        i += 1;
        if !b.get(i).is_some_and(u8::is_ascii_digit) {
            return None;
        }
        i = scan_digits(b, i + 1);
    }
    if matches!(b.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(b.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        if !b.get(i).is_some_and(u8::is_ascii_digit) {
            return None;
        }
        i = scan_digits(b, i + 1);
    }
    let v = text[start..i].parse::<f64>().ok()?;
    v.is_finite().then_some((v, i))
}

#[inline]
fn scan_nonneg_i64(b: &[u8], mut i: usize) -> Option<(i64, usize)> {
    let first = *b.get(i)?;
    if first == b'0' {
        i += 1;
        let bad = b
            .get(i)
            .is_some_and(|c| c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E'));
        return (!bad).then_some((0, i));
    }
    if !(b'1'..=b'9').contains(&first) {
        return None;
    }
    let mut val = u64::from(first - b'0');
    i += 1;
    while i < b.len() && b[i].is_ascii_digit() {
        val = val.checked_mul(10)?.checked_add(u64::from(b[i] - b'0'))?;
        if val > i64::MAX as u64 {
            return None;
        }
        i += 1;
    }
    if b.get(i).is_some_and(|c| matches!(c, b'.' | b'e' | b'E')) {
        return None;
    }
    Some((val as i64, i))
}

#[inline]
fn scan_plain_object<'a, F>(text: &'a str, b: &[u8], i: usize, mut on_entry: F) -> Option<usize>
where
    F: FnMut(&'a str, usize) -> Option<usize>,
{
    if b.get(i) != Some(&b'{') {
        return None;
    }
    let mut i = skip_ws(b, i + 1);
    if b.get(i) == Some(&b'}') {
        return Some(i + 1);
    }
    loop {
        let (key, next) = scan_plain_str(text, b, i)?;
        i = skip_ws(b, next);
        if b.get(i) != Some(&b':') {
            return None;
        }
        i = skip_ws(b, on_entry(key, skip_ws(b, i + 1))?);
        match b.get(i) {
            Some(&b',') => i = skip_ws(b, i + 1),
            Some(&b'}') => return Some(i + 1),
            _ => return None,
        }
    }
}

fn try_parse_scalar_line_fast(
    text: &str,
    builder: &mut ScalarSegmentBuilder,
) -> Option<Result<(), FormatError>> {
    let b = text.as_bytes();
    let mut step = None;
    let mut t = None;
    let mut has_values = false;
    let mut axes_entries: Vec<(&str, f64)> = Vec::new();
    let mut semantic_err: Option<FormatError> = None;

    let end = scan_plain_object(text, b, skip_ws(b, 0), |key, i| match key {
        "step" => {
            let (v, next) = scan_nonneg_i64(b, i)?;
            step = Some(v);
            Some(next)
        }
        "t" => {
            let (v, next) = scan_finite_f64(text, b, i)?;
            t = Some(v);
            Some(next)
        }
        "v" if !has_values => {
            has_values = true;
            builder.line_scratch.clear();
            scan_plain_object(text, b, i, |mk, vi| {
                let (val_opt, next) = if b.get(vi) == Some(&b'"') {
                    let (s, next) = scan_plain_str(text, b, vi)?;
                    if !matches!(s, "nan" | "inf" | "-inf") {
                        semantic_err = Some(err("unsupported encoded metric value"));
                        return None;
                    }
                    (None, next)
                } else {
                    let (v, next) = scan_finite_f64(text, b, vi)?;
                    (Some(v), next)
                };
                match builder.intern_metric_str(mk) {
                    Ok(idx) => {
                        builder.line_scratch.push((idx, val_opt));
                        Some(next)
                    }
                    Err(e) => {
                        semantic_err = Some(e);
                        None
                    }
                }
            })
        }
        "x" => {
            axes_entries.clear();
            scan_plain_object(text, b, i, |ak, vi| {
                if validate_metric_key(ak).is_err() {
                    semantic_err = Some(err("invalid metric or axis name"));
                    return None;
                }
                let (v, next) = scan_finite_f64(text, b, vi)?;
                if let Some(slot) = axes_entries.iter_mut().find(|(k, _)| *k == ak) {
                    slot.1 = v;
                } else {
                    axes_entries.push((ak, v));
                }
                Some(next)
            })
        }
        _ => None,
    });
    if let Some(e) = semantic_err {
        return Some(Err(e));
    }
    let (Some(end), Some(step), Some(t)) = (end, step, t) else {
        return None;
    };
    if !has_values || skip_ws(b, end) != b.len() {
        return None;
    }
    let axes_json = if axes_entries.is_empty() {
        None
    } else {
        if axes_entries.len() > 1 {
            axes_entries.sort_unstable_by_key(|(k, _)| *k);
        }
        builder.axes_buf.clear();
        builder.axes_buf.push(b'{');
        for (idx, (k, v)) in axes_entries.into_iter().enumerate() {
            if !builder.axes_keys.contains(k) {
                builder.axes_keys.insert(k.to_owned());
            }
            if idx > 0 {
                builder.axes_buf.push(b',');
            }
            builder.axes_buf.push(b'"');
            builder.axes_buf.extend_from_slice(k.as_bytes());
            builder.axes_buf.extend_from_slice(b"\":");
            serde_json::to_writer(&mut builder.axes_buf, &v).ok()?;
        }
        builder.axes_buf.push(b'}');
        Some(std::str::from_utf8(&builder.axes_buf).ok()?.to_owned())
    };
    builder.commit_line(step, t, axes_json);
    Some(Ok(()))
}

fn validate_scalar_into_builder(
    record: &Map<String, Value>,
    builder: &mut ScalarSegmentBuilder,
) -> Result<(), FormatError> {
    let t = finite(
        record
            .get("t")
            .ok_or_else(|| err("expected a finite number"))?,
    )?;
    let step = count_i64(
        record
            .get("step")
            .ok_or_else(|| err("expected a nonnegative integer"))?,
    )?;
    let values_obj = record
        .get("v")
        .and_then(Value::as_object)
        .ok_or_else(|| err("scalar values and axes must be objects"))?;
    builder.line_scratch.clear();
    for (k, v) in values_obj {
        let idx = builder.intern_metric_str(k)?;
        let fv = decode_value(v)?;
        builder
            .line_scratch
            .push((idx, fv.is_finite().then_some(fv)));
    }
    let axes_json = match record.get("x").map(axes).transpose()? {
        Some(m) if !m.is_empty() => {
            for k in m.keys() {
                if !builder.axes_keys.contains(k) {
                    builder.axes_keys.insert(k.clone());
                }
            }
            Some(to_json_str(&m)?)
        }
        _ => None,
    };
    builder.commit_line(step, t, axes_json);
    Ok(())
}

struct ScalarSegmentBuilder {
    records: Vec<ScalarRecordRow>,
    metric_to_idx: HashMap<String, usize>,
    metrics: Vec<String>,
    series_pts: Vec<Vec<(u32, Option<f64>)>>,
    line_scratch: Vec<(usize, Option<f64>)>,
    axes_buf: Vec<u8>,
    axes_keys: BTreeSet<String>,
    min_t: Option<f64>,
    max_t: Option<f64>,
    min_step: Option<i64>,
    max_step: Option<i64>,
}

impl ScalarSegmentBuilder {
    fn new() -> Self {
        Self {
            records: Vec::with_capacity(64),
            metric_to_idx: HashMap::new(),
            metrics: Vec::new(),
            series_pts: Vec::new(),
            line_scratch: Vec::with_capacity(32),
            axes_buf: Vec::with_capacity(64),
            axes_keys: BTreeSet::new(),
            min_t: None,
            max_t: None,
            min_step: None,
            max_step: None,
        }
    }

    #[inline]
    fn intern_metric_str(&mut self, key: &str) -> Result<usize, FormatError> {
        if let Some(&idx) = self.metric_to_idx.get(key) {
            return Ok(idx);
        }
        validate_metric_key(key)?;
        let idx = self.metrics.len();
        let owned = key.to_owned();
        self.metrics.push(owned.clone());
        self.metric_to_idx.insert(owned, idx);
        self.series_pts.push(Vec::with_capacity(64));
        Ok(idx)
    }

    fn commit_line(&mut self, step: i64, t: f64, axes_json: Option<String>) {
        let line_u32 = self.records.len() as u32;
        self.records.push(ScalarRecordRow { step, t, axes_json });
        self.min_t = Some(self.min_t.map_or(t, |cur| cur.min(t)));
        self.max_t = Some(self.max_t.map_or(t, |cur| cur.max(t)));
        self.min_step = Some(self.min_step.map_or(step, |cur| cur.min(step)));
        self.max_step = Some(self.max_step.map_or(step, |cur| cur.max(step)));
        for &(m_idx, val_opt) in &self.line_scratch {
            let pts = &mut self.series_pts[m_idx];
            if let Some(last) = pts.last_mut().filter(|l| l.0 == line_u32) {
                last.1 = val_opt;
            } else {
                pts.push((line_u32, val_opt));
            }
        }
    }

    fn finish(mut self) -> DecodedScalarSegment {
        let mut order: Vec<usize> = (0..self.metrics.len()).collect();
        order.sort_by(|&a, &b| self.metrics[a].cmp(&self.metrics[b]));
        let series = order
            .into_iter()
            .filter_map(|idx| {
                let metric = std::mem::take(&mut self.metrics[idx]);
                let points = std::mem::take(&mut self.series_pts[idx]);
                if points.is_empty() {
                    return None;
                }
                let mut latest_finite: Option<(i64, i64, f64)> = None;
                for &(line_u32, val_opt) in &points {
                    if let Some(fv) = val_opt {
                        let line = i64::from(line_u32);
                        let step = self.records[line_u32 as usize].step;
                        if latest_finite.is_none_or(|(ps, pl, _)| (step, line) >= (ps, pl)) {
                            latest_finite = Some((step, line, fv));
                        }
                    }
                }
                Some(ScalarMetricSeries {
                    metric,
                    points,
                    latest_finite,
                })
            })
            .collect();
        DecodedScalarSegment {
            records: self.records,
            series,
            min_t: self.min_t,
            max_t: self.max_t,
            min_step: self.min_step,
            max_step: self.max_step,
            axes_keys: self.axes_keys.into_iter().collect(),
        }
    }
}

pub fn validate_records(
    stream: &str,
    records: Vec<Map<String, Value>>,
) -> Result<Vec<ValidatedRecord>, FormatError> {
    let mut out = Vec::with_capacity(records.len());
    for record in records {
        match stream {
            STREAM_META => {
                if let Some(meta) = validate_meta(&record)? {
                    out.push(meta);
                }
            }
            STREAM_HIST => out.push(validate_histogram(&record)?),
            STREAM_EPISODES => out.push(validate_episode(&record)?),
            STREAM_ROLLOUTS | STREAM_COMPLETIONS | STREAM_TABLES | STREAM_MEDIA => {
                out.push(validate_phase3(stream, &record)?);
            }
            _ => return Err(err("unknown tracking stream")),
        }
    }
    Ok(out)
}

fn validate_meta(record: &Map<String, Value>) -> Result<Option<ValidatedRecord>, FormatError> {
    let t = finite(
        record
            .get("t")
            .ok_or_else(|| err("expected a finite number"))?,
    )?;
    let op = record
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| err("metadata operation must be a string"))?;
    if !META_OPS.contains(&op) {
        return Ok(None);
    }
    match op {
        "start" => {
            if let Some(fmt_val) = record.get("fmt") {
                let ok = matches!(fmt_val, Value::Number(n) if BigInt::parse_json_int(n.as_str()).map_or_else(
                    || n.as_f64() == Some(FORMAT_VERSION as f64),
                    |bi| bi.to_i64() == Some(FORMAT_VERSION),
                ));
                if !ok {
                    return Err(err("unsupported tracking format version"));
                }
            }
            if ["name", "group", "workload_id", "owner", "experiment"]
                .iter()
                .any(|f| {
                    record
                        .get(*f)
                        .is_some_and(|v| !v.is_null() && !v.is_string())
                })
            {
                return Err(err("invalid run identity metadata"));
            }
            if record
                .get("visibility")
                .filter(|v| !v.is_null())
                .is_some_and(|v| !v.as_str().is_some_and(|s| VALID_VISIBILITIES.contains(&s)))
            {
                return Err(err("invalid run visibility metadata"));
            }
            if record
                .get("tags")
                .is_some_and(|v| !v.as_array().is_some_and(|l| l.iter().all(Value::is_string)))
            {
                return Err(err("run tags must be strings"));
            }
        }
        "config" | "summary" if !record.get(op).is_some_and(Value::is_object) => {
            return Err(FormatError(format!("{op} must be an object")));
        }
        "finish"
            if !record
                .get("status")
                .and_then(Value::as_str)
                .is_some_and(|s| FINISH_STATUSES.contains(&s)) =>
        {
            return Err(err("invalid terminal run status"));
        }
        "stats" => {
            for field in ["records", "spilled"] {
                count_i64(
                    record
                        .get(field)
                        .ok_or_else(|| err("expected a nonnegative integer"))?,
                )?;
            }
            let drops = record
                .get("dropped")
                .and_then(Value::as_object)
                .ok_or_else(|| err("dropped stats must be an object"))?;
            for &key in DROP_KEYS {
                if let Some(v) = drops.get(key) {
                    count_i64(v)?;
                }
            }
        }
        _ => {}
    }
    let mut normalized = record.clone();
    normalized.insert(
        "t".into(),
        Value::Number(Number::from_f64(t).ok_or_else(|| err("non-finite t"))?),
    );
    let val = Value::Object(normalized);
    check_nested_json_finite(&val)?;
    Ok(Some(ValidatedRecord::Meta {
        t,
        op: op.to_owned(),
        payload_json: to_json_str(&val)?,
    }))
}

fn validate_histogram(record: &Map<String, Value>) -> Result<ValidatedRecord, FormatError> {
    require_fields(
        record,
        &[
            "key",
            "step",
            "t",
            "edges",
            "counts",
            "n",
            "under",
            "over",
            "nonfinite",
            "min",
            "max",
            "mean",
            "std",
        ],
    )?;
    let key = req_metric_key(record)?;
    let step = count_i64(&record["step"])?;
    let t = finite(&record["t"])?;
    let raw_edges = record["edges"]
        .as_array()
        .ok_or_else(|| err("invalid histogram bins"))?;
    let raw_counts = record["counts"]
        .as_array()
        .filter(|a| !a.is_empty() && a.len() <= MAX_HIST_BINS)
        .ok_or_else(|| err("invalid histogram bins"))?;
    if raw_edges.len() != raw_counts.len() + 1 {
        return Err(err("histogram edges and counts do not match"));
    }
    let edges: Vec<f64> = raw_edges.iter().map(finite).collect::<Result<_, _>>()?;
    if edges.windows(2).any(|p| p[0] >= p[1]) {
        return Err(err("histogram edges must increase strictly"));
    }
    let counts: Vec<BigInt> = raw_counts
        .iter()
        .map(nonneg_bigint)
        .collect::<Result<_, _>>()?;
    let n = nonneg_bigint(&record["n"])?;
    if n != counts.iter().fold(BigInt::zero(), |acc, c| acc.add(c)) {
        return Err(err("histogram n differs from sum of counts"));
    }
    let opt_f = |f: &str| {
        (!record[f].is_null())
            .then(|| finite(&record[f]))
            .transpose()
    };
    let min_v = opt_f("min")?;
    let max_v = opt_f("max")?;
    let mean_v = opt_f("mean")?;
    let std_v = opt_f("std")?;
    if std_v.is_some_and(|s| s < 0.0) {
        return Err(err("histogram standard deviation is negative"));
    }
    if min_v.zip(max_v).is_some_and(|(mn, mx)| mn > mx) {
        return Err(err("histogram minimum exceeds maximum"));
    }
    let axes_map = record.get("x").map(axes).transpose()?.unwrap_or_default();
    let axes_json = to_json_str(&axes_map)?;
    let norm = json!({
        "key": key, "step": step, "t": t, "edges": edges,
        "counts": counts.into_iter().map(|c| Value::Number(c.to_json_number())).collect::<Vec<_>>(),
        "n": n.to_json_number(),
        "under": nonneg_bigint(&record["under"])?.to_json_number(),
        "over": nonneg_bigint(&record["over"])?.to_json_number(),
        "nonfinite": nonneg_bigint(&record["nonfinite"])?.to_json_number(),
        "min": min_v, "max": max_v, "mean": mean_v, "std": std_v, "x": axes_map,
    });
    Ok(ValidatedRecord::Histogram {
        key: key.to_owned(),
        step,
        t,
        axes_json,
        payload_json: to_json_str(&norm)?,
    })
}

fn validate_episode(record: &Map<String, Value>) -> Result<ValidatedRecord, FormatError> {
    require_fields(
        record,
        &[
            "t",
            "step",
            "ret",
            "length",
            "success",
            "kind",
            "actor",
            "env",
            "seed",
            "policy_version",
            "learner_version",
            "checkpoint",
            "x",
            "extra",
        ],
    )?;
    let kind = record["kind"]
        .as_str()
        .filter(|k| EPISODE_KINDS.contains(k))
        .ok_or_else(|| err("invalid episode kind"))?;
    let success = opt_bool(
        &record["success"],
        "episode success must be boolean or null",
    )?;
    let extra_obj = record["extra"]
        .as_object()
        .filter(|m| m.len() <= 32)
        .ok_or_else(|| err("episode extra must contain at most 32 keys"))?;
    let t = finite(&record["t"])?;
    let step = (!record["step"].is_null())
        .then(|| signed_i64(&record["step"]))
        .transpose()?;
    let axes_map = axes(&record["x"])?;
    let axes_json = to_json_str(&axes_map)?;
    let norm = json!({
        "t": t, "step": step, "ret": encoded(&record["ret"])?, "kind": kind, "success": success,
        "length": opt_bigint_value(&record["length"], false)?,
        "seed": opt_bigint_value(&record["seed"], false)?,
        "policy_version": opt_bigint_value(&record["policy_version"], true)?,
        "learner_version": opt_bigint_value(&record["learner_version"], true)?,
        "actor": bounded_text(&record["actor"], 64)?,
        "env": bounded_text(&record["env"], 128)?,
        "checkpoint": bounded_text(&record["checkpoint"], 256)?,
        "x": axes_map, "extra": metric_map(extra_obj, encoded)?,
    });
    Ok(ValidatedRecord::Episode {
        step,
        t,
        axes_json,
        payload_json: to_json_str(&norm)?,
    })
}

fn validate_phase3(
    stream: &str,
    record: &Map<String, Value>,
) -> Result<ValidatedRecord, FormatError> {
    require_fields(record, &["t", "step"])?;
    let t = finite(&record["t"])?;
    let step = (!record["step"].is_null())
        .then(|| count_i64(&record["step"]))
        .transpose()?;
    let mut norm = json_obj(json!({ "t": t, "step": step }));
    match stream {
        STREAM_ROLLOUTS => validate_rollout_fields(record, &mut norm)?,
        STREAM_COMPLETIONS => validate_completion_fields(record, &mut norm)?,
        STREAM_TABLES => validate_table_fields(record, &mut norm)?,
        STREAM_MEDIA => validate_media_fields(record, &mut norm)?,
        _ => return Err(err("unknown phase3 stream")),
    }
    let payload_json = to_json_str(&norm)?;
    Ok(ValidatedRecord::Content {
        step,
        t,
        record: norm,
        payload_json,
    })
}

fn validate_rollout_fields(
    record: &Map<String, Value>,
    out: &mut Map<String, Value>,
) -> Result<(), FormatError> {
    require_fields(
        record,
        &[
            "episode_id",
            "actor",
            "env",
            "kind",
            "policy_version",
            "length",
            "tracks",
            "ret",
            "video",
            "fps",
            "x",
        ],
    )?;
    let length = count_i64(&record["length"])?;
    if !(1..=10_000).contains(&length) {
        return Err(err("integer outside permitted range"));
    }
    let len_u = length as usize;
    let tracks_obj = record["tracks"]
        .as_object()
        .filter(|m| m.len() <= 32)
        .ok_or_else(|| err("rollout tracks must be an object with at most 32 tracks"))?;
    let tracks_norm = metric_map(tracks_obj, |raw_vals| {
        let list = raw_vals
            .as_array()
            .filter(|a| a.len() == len_u)
            .ok_or_else(|| err("track length does not match rollout length"))?;
        Ok(Value::Array(
            list.iter()
                .map(|v| {
                    if v.is_null() {
                        Ok(Value::Null)
                    } else {
                        encoded(v)
                    }
                })
                .collect::<Result<_, _>>()?,
        ))
    })?;
    let actions_val = match record.get("actions").filter(|v| !v.is_null()) {
        None => Value::Null,
        Some(v) => {
            let list = v
                .as_array()
                .filter(|a| a.len() == len_u)
                .ok_or_else(|| err("action length does not match rollout length"))?;
            Value::Array(
                list.iter()
                    .map(|i| opt_bigint_value(i, false))
                    .collect::<Result<_, _>>()?,
            )
        }
    };
    let action_names_val = match record.get("action_names").filter(|v| !v.is_null()) {
        None => Value::Null,
        Some(v) => {
            let list = v
                .as_array()
                .filter(|a| a.len() <= 256)
                .ok_or_else(|| err("invalid action names"))?;
            Value::Array(
                list.iter()
                    .map(|i| required_string(i, None).map(Value::String))
                    .collect::<Result<_, _>>()?,
            )
        }
    };
    let kind = record["kind"]
        .as_str()
        .filter(|k| EPISODE_KINDS.contains(k))
        .ok_or_else(|| err("invalid rollout kind"))?;
    let fps_val = if record["fps"].is_null() {
        Value::Null
    } else {
        let f = finite(&record["fps"])?;
        if f <= 0.0 {
            return Err(err("fps must be positive"));
        }
        Value::Number(Number::from_f64(f).expect("finite"))
    };
    out.extend(json_obj(json!({
        "episode_id": required_string(&record["episode_id"], Some(128))?,
        "actor": bounded_text(&record["actor"], 64)?,
        "env": bounded_text(&record["env"], 128)?,
        "kind": kind,
        "policy_version": opt_bigint_value(&record["policy_version"], true)?,
        "length": length, "tracks": tracks_norm, "actions": actions_val, "action_names": action_names_val,
        "ret": if record["ret"].is_null() { Value::Null } else { finite_value(&record["ret"])? },
        "video": if record["video"].is_null() { Value::Null } else { blob_ref(&record["video"])? },
        "fps": fps_val, "x": axes(&record["x"])?,
    })));
    Ok(())
}

fn validate_completion_fields(
    record: &Map<String, Value>,
    out: &mut Map<String, Value>,
) -> Result<(), FormatError> {
    require_fields(
        record,
        &["group", "prompt", "answer", "policy_version", "responses"],
    )?;
    let raw_responses = record["responses"]
        .as_array()
        .filter(|a| !a.is_empty() && a.len() <= 64)
        .ok_or_else(|| err("completion groups require 1 through 64 responses"))?;
    let mut responses = Vec::with_capacity(raw_responses.len());
    for item in raw_responses {
        let obj = item
            .as_object()
            .ok_or_else(|| err("completion response must be an object"))?;
        require_fields(
            obj,
            &[
                "text",
                "rewards",
                "reward",
                "advantage",
                "tokens",
                "kl",
                "truncated",
            ],
        )?;
        let rewards_obj = obj["rewards"]
            .as_object()
            .ok_or_else(|| err("reward components must be an object"))?;
        responses.push(json!({
            "text": required_string(&obj["text"], Some(32_768))?,
            "rewards": metric_map(rewards_obj, encoded)?,
            "reward": encoded(&obj["reward"])?,
            "advantage": encoded(&obj["advantage"])?,
            "tokens": opt_bigint_value(&obj["tokens"], true)?,
            "kl": if obj["kl"].is_null() { Value::Null } else { finite_value(&obj["kl"])? },
            "truncated": opt_bool(&obj["truncated"], "truncated must be boolean or null")?,
        }));
    }
    out.extend(json_obj(json!({
        "group": required_string(&record["group"], Some(128))?,
        "prompt": required_string(&record["prompt"], Some(32_768))?,
        "answer": if record["answer"].is_null() { Value::Null } else { Value::String(required_string(&record["answer"], None)?) },
        "policy_version": opt_bigint_value(&record["policy_version"], true)?,
        "responses": responses,
    })));
    Ok(())
}

fn validate_table_cell(value: &Value) -> Result<Value, FormatError> {
    match value {
        Value::Object(_) => blob_ref(value),
        Value::Null | Value::Bool(_) => Ok(value.clone()),
        Value::String(_) => Ok(Value::String(required_string(value, Some(4096))?)),
        Value::Number(n) => {
            if BigInt::parse_json_int(n.as_str()).is_none() {
                finite(value)?;
            }
            Ok(value.clone())
        }
        Value::Array(_) => Err(err("unsupported table cell type")),
    }
}

fn validate_table_fields(
    record: &Map<String, Value>,
    out: &mut Map<String, Value>,
) -> Result<(), FormatError> {
    require_fields(record, &["key", "columns", "rows"])?;
    let key = req_metric_key(record)?;
    let raw_cols = record["columns"]
        .as_array()
        .filter(|a| !a.is_empty() && a.len() <= 64)
        .ok_or_else(|| err("tables require 1 through 64 columns"))?;
    let mut columns = Vec::with_capacity(raw_cols.len());
    let mut seen = HashSet::with_capacity(raw_cols.len());
    for col in raw_cols {
        let s = required_string(col, Some(128))?;
        if s.is_empty() || !seen.insert(s.clone()) {
            return Err(err(if s.is_empty() {
                "empty table column"
            } else {
                "duplicate table columns"
            }));
        }
        columns.push(Value::String(s));
    }
    let raw_rows = record["rows"]
        .as_array()
        .filter(|a| a.len() <= 1000)
        .ok_or_else(|| err("tables allow at most 1000 rows"))?;
    let rows = raw_rows
        .iter()
        .map(|row| {
            let cells = row
                .as_array()
                .filter(|a| a.len() == columns.len())
                .ok_or_else(|| err("table row width does not match columns"))?;
            Ok(Value::Array(
                cells
                    .iter()
                    .map(validate_table_cell)
                    .collect::<Result<_, _>>()?,
            ))
        })
        .collect::<Result<Vec<_>, FormatError>>()?;
    out.insert("key".into(), Value::String(key.to_owned()));
    out.insert("columns".into(), Value::Array(columns));
    out.insert("rows".into(), Value::Array(rows));
    Ok(())
}

fn validate_media_fields(
    record: &Map<String, Value>,
    out: &mut Map<String, Value>,
) -> Result<(), FormatError> {
    require_fields(record, &["key", "blob", "caption"])?;
    out.insert(
        "key".into(),
        Value::String(req_metric_key(record)?.to_owned()),
    );
    out.insert("blob".into(), blob_ref(&record["blob"])?);
    out.insert(
        "caption".into(),
        bounded_text(&record["caption"], 1024)?.map_or(Value::Null, Value::String),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    fn gz(raw: &str) -> Vec<u8> {
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(raw.as_bytes()).unwrap();
        enc.finish().unwrap()
    }

    #[test]
    fn test_scalar_streaming_decoder_edge_cases() {
        let payload = concat!(
            r#"{"step":-0,"t":1.0,"v":{"z":1.0,"a":2.0,"a":"nan"},"x":{"frames":16}}"#,
            "\n",
            r#"{"step":1,"t":2.0,"v":{"drop_me":9.0},"v":{"a":3.5,"z":"inf"}}"#,
            "\n",
            r#"{"step":2,"t":3.25,"v":{"a":4.5,"z":-1.25},"x":{"frames":32,"tokens":64}}"#,
            "\n"
        );
        let seg = decode_and_validate_scalar_segment(&gz(payload)).unwrap();
        assert_eq!(seg.records.len(), 3);
        assert_eq!(seg.records[0].step, 0);
        assert_eq!(seg.records[1].step, 1);
        assert_eq!(seg.records[2].step, 2);
        assert_eq!(seg.records[1].axes_str(), "{}");
        assert_eq!(
            seg.records[2].axes_str(),
            r#"{"frames":32.0,"tokens":64.0}"#
        );
        assert_eq!(seg.axes_keys, vec!["frames", "tokens"]);
        assert_eq!(seg.series.len(), 2);
        assert_eq!(seg.series[0].metric, "a");
        assert_eq!(
            seg.series[0].points,
            vec![(0, None), (1, Some(3.5)), (2, Some(4.5))]
        );
        assert_eq!(seg.series[0].latest_finite, Some((2, 2, 4.5)));
        assert_eq!(seg.series[1].metric, "z");
        assert_eq!(
            seg.series[1].points,
            vec![(0, Some(1.0)), (1, None), (2, Some(-1.25))]
        );
        assert_eq!(seg.series[1].latest_finite, Some((2, 2, -1.25)));

        for bad in [
            r#"{"step":1.5,"t":1.0,"v":{"a":1.0}}"#,
            r#"{"step":-1,"t":1.0,"v":{"a":1.0}}"#,
            r#"{"step":0,"t":1.0,"v":{"a":"bad"}}"#,
            r#"{"step":0,"t":1.0,"v":{"":1.0}}"#,
            r#"{"step":0,"t":1.0,"v":{"a":01}}"#,
            r#"{"step":0,"t":1.0,"v":{"a":1.}}"#,
        ] {
            assert!(
                decode_and_validate_scalar_segment(&gz(bad)).is_err(),
                "{bad}"
            );
        }
    }
}
