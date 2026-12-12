// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Strict boundary validation for all 8 tracking streams.
//!
//! Matches `eyvan/track/tracker/index.py::_validate_records`, `records.py`,
//! and `phase3_records.py` down to exact bounds, integer vs float checks,
//! Unicode character-count ceilings, and additive-field tolerance.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;

use serde::de::{self, Deserialize, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, Visitor};
use serde_json::{Map, Number, Value};

use crate::bigint::BigInt;
use crate::format::{
    decode_value, for_each_segment_line_with_limits, is_allowed_media_type, validate_metric_key,
    validate_sha256, FormatError, EPISODE_KINDS, FINISH_STATUSES, FORMAT_VERSION,
    MAX_COMPRESSED_SEGMENT_BYTES, MAX_HIST_BINS, MAX_SEGMENT_BYTES, MAX_SEGMENT_LINE_BYTES,
    MAX_SEGMENT_RECORDS, META_OPS, STREAM_COMPLETIONS, STREAM_EPISODES, STREAM_HIST, STREAM_MEDIA,
    STREAM_META, STREAM_ROLLOUTS, STREAM_SCALARS, STREAM_TABLES,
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

pub fn finite(value: &Value) -> Result<f64, FormatError> {
    match value {
        Value::Number(n) => {
            let v = n
                .as_f64()
                .ok_or_else(|| FormatError("expected a finite number".into()))?;
            if v.is_finite() {
                Ok(v)
            } else {
                Err(FormatError("expected a finite number".into()))
            }
        }
        _ => Err(FormatError("expected a finite number".into())),
    }
}

pub fn finite_value(value: &Value) -> Result<Value, FormatError> {
    let f = finite(value)?;
    Ok(Value::Number(Number::from_f64(f).ok_or_else(|| {
        FormatError("expected a finite number".into())
    })?))
}

/// Parse a strict JSON integer (no `.`, no `e`/`E`, not boolean).
pub fn parse_bigint(value: &Value) -> Result<BigInt, FormatError> {
    match value {
        Value::Number(n) => BigInt::parse_json_int(n.as_str())
            .ok_or_else(|| FormatError("expected an integer".into())),
        _ => Err(FormatError("expected an integer".into())),
    }
}

pub fn count_i64(value: &Value) -> Result<i64, FormatError> {
    let bi = parse_bigint(value)?;
    if bi.is_negative() {
        return Err(FormatError("expected a nonnegative integer".into()));
    }
    bi.to_i64()
        .ok_or_else(|| FormatError("integer exceeds index range".into()))
}

pub fn signed_i64(value: &Value) -> Result<i64, FormatError> {
    let bi = parse_bigint(value)?;
    bi.to_i64()
        .ok_or_else(|| FormatError("integer outside permitted range".into()))
}

pub fn nonneg_bigint(value: &Value) -> Result<BigInt, FormatError> {
    let bi = parse_bigint(value)?;
    if bi.is_negative() {
        return Err(FormatError("integer outside permitted range".into()));
    }
    Ok(bi)
}

pub fn bounded_text(value: &Value, max_chars: usize) -> Result<Option<String>, FormatError> {
    match value {
        Value::Null => Ok(None),
        Value::String(s) => {
            if s.chars().count() > max_chars {
                return Err(FormatError("invalid text field".into()));
            }
            Ok(Some(s.clone()))
        }
        _ => Err(FormatError("invalid text field".into())),
    }
}

pub fn required_string(value: &Value, max_chars: Option<usize>) -> Result<String, FormatError> {
    match value {
        Value::String(s) => {
            if let Some(limit) = max_chars {
                if s.chars().count() > limit {
                    return Err(FormatError("invalid text field".into()));
                }
            }
            Ok(s.clone())
        }
        _ => Err(FormatError("invalid text field".into())),
    }
}

pub fn axes(value: &Value) -> Result<Map<String, Value>, FormatError> {
    let obj = value
        .as_object()
        .ok_or_else(|| FormatError("axes must be an object".into()))?;
    let mut out = Map::with_capacity(obj.len());
    for (k, v) in obj {
        validate_metric_key(k)?;
        out.insert(k.clone(), finite_value(v)?);
    }
    Ok(out)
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
        .ok_or_else(|| FormatError("incomplete blob reference".into()))?;
    let sha = obj
        .get("sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| FormatError("incomplete blob reference".into()))?;
    let ct = obj
        .get("content_type")
        .and_then(Value::as_str)
        .ok_or_else(|| FormatError("unsupported media content type".into()))?;
    let bytes_val = obj
        .get("bytes")
        .ok_or_else(|| FormatError("incomplete blob reference".into()))?;
    if !is_allowed_media_type(ct) {
        return Err(FormatError("unsupported media content type".into()));
    }
    validate_sha256(sha)?;
    let bytes_n = count_i64(bytes_val)?;
    if (bytes_n as u64) > MAX_BLOB_BYTES {
        return Err(FormatError("blob bytes exceeds maximum".into()));
    }
    let mut out = Map::new();
    out.insert("sha256".into(), Value::String(sha.to_owned()));
    out.insert("content_type".into(), Value::String(ct.to_owned()));
    out.insert("bytes".into(), Value::Number(Number::from(bytes_n)));
    Ok(Value::Object(out))
}

fn require_fields<'a>(
    record: &'a Map<String, Value>,
    fields: &[&str],
) -> Result<&'a Map<String, Value>, FormatError> {
    for &field in fields {
        if !record.contains_key(field) {
            return Err(FormatError("incomplete tracking record".into()));
        }
    }
    Ok(record)
}

/// Reject any floating-point literal in nested JSON that would overflow to `inf`
/// in Python's `json.loads` + `json.dumps(..., allow_nan=False)`.
fn check_nested_json_finite(value: &Value) -> Result<(), FormatError> {
    match value {
        Value::Number(n) => {
            let s = n.as_str();
            if (s.contains('.') || s.contains('e') || s.contains('E'))
                && !n.as_f64().is_some_and(f64::is_finite)
            {
                return Err(FormatError("non-finite nested float".into()));
            }
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                check_nested_json_finite(item)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            for v in map.values() {
                check_nested_json_finite(v)?;
            }
            Ok(())
        }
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
    Scalar {
        step: i64,
        t: f64,
        values: Vec<(String, f64)>,
        axes_json: String,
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

/// Compact, metric-interned representation of a validated `scalars` segment.
///
/// Built in parallel on worker threads so metric names are validated and allocated
/// once per segment (instead of once per scalar cell) and series are ordered by
/// `metric` for sequential clustered inserts into `scalars(segment, metric, line)`.
#[derive(Debug, Clone)]
pub struct ScalarRecordRow {
    pub step: i64,
    pub t: f64,
    pub axes_json: String,
}

#[derive(Debug, Clone)]
pub struct ScalarMetricSeries {
    pub metric: String,
    /// `(line_idx, finite_value)` in strictly ascending `line_idx` order.
    pub points: Vec<(u32, Option<f64>)>,
    /// Latest finite `(step, line, value)` in this segment for `latest_scalars`.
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
            let mut de = serde_json::Deserializer::from_str(text);
            ScalarLineSeed {
                builder: &mut builder,
            }
            .deserialize(&mut de)
            .map_err(|_| FormatError(format!("corrupt tracking segment line {line_number}")))?;
            de.end()
                .map_err(|_| FormatError(format!("corrupt tracking segment line {line_number}")))?;
            Ok(())
        },
    )?;
    Ok(builder.finish())
}

const ARBITRARY_PRECISION_KEY: &str = "$serde_json::private::Number";

struct ScalarSegmentBuilder {
    records: Vec<ScalarRecordRow>,
    metric_to_idx: HashMap<String, usize>,
    metrics: Vec<String>,
    series_pts: Vec<Vec<(u32, Option<f64>)>>,
    line_scratch: Vec<(usize, Option<f64>)>,
    axes_keys: BTreeSet<String>,
    min_t: Option<f64>,
    max_t: Option<f64>,
    min_step: Option<i64>,
    max_step: Option<i64>,
}

impl ScalarSegmentBuilder {
    fn new() -> Self {
        Self {
            records: Vec::new(),
            metric_to_idx: HashMap::new(),
            metrics: Vec::new(),
            series_pts: Vec::new(),
            line_scratch: Vec::new(),
            axes_keys: BTreeSet::new(),
            min_t: None,
            max_t: None,
            min_step: None,
            max_step: None,
        }
    }

    fn intern_metric(&mut self, key: Cow<'_, str>) -> Result<usize, FormatError> {
        if let Some(&idx) = self.metric_to_idx.get(key.as_ref()) {
            return Ok(idx);
        }
        validate_metric_key(key.as_ref())?;
        let idx = self.metrics.len();
        let owned = key.into_owned();
        self.metrics.push(owned.clone());
        self.metric_to_idx.insert(owned, idx);
        self.series_pts.push(Vec::new());
        Ok(idx)
    }

    fn finish(self) -> DecodedScalarSegment {
        let mut order: Vec<usize> = (0..self.metrics.len()).collect();
        order.sort_by(|&a, &b| self.metrics[a].cmp(&self.metrics[b]));

        let mut metrics = self.metrics;
        let mut series_pts = self.series_pts;
        let mut series = Vec::with_capacity(order.len());
        for idx in order {
            let metric = std::mem::take(&mut metrics[idx]);
            let points = std::mem::take(&mut series_pts[idx]);
            if points.is_empty() {
                continue;
            }
            let mut latest_finite: Option<(i64, i64, f64)> = None;
            for &(line_u32, val_opt) in &points {
                if let Some(fv) = val_opt {
                    let line = i64::from(line_u32);
                    let step = self.records[line_u32 as usize].step;
                    let replace = latest_finite.is_none_or(|(ps, pl, _)| (step, line) >= (ps, pl));
                    if replace {
                        latest_finite = Some((step, line, fv));
                    }
                }
            }
            series.push(ScalarMetricSeries {
                metric,
                points,
                latest_finite,
            });
        }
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

fn extract_raw_number<'de, A: MapAccess<'de>>(mut map: A) -> Result<Cow<'de, str>, A::Error> {
    let key: Option<Cow<'de, str>> = map.next_key()?;
    if key.as_deref() != Some(ARBITRARY_PRECISION_KEY) {
        return Err(de::Error::custom("expected JSON number"));
    }
    let val: Cow<'de, str> = map.next_value()?;
    if map.next_key::<IgnoredAny>()?.is_some() {
        return Err(de::Error::custom("unexpected trailing key"));
    }
    Ok(val)
}

struct StrictFinite(f64);

impl<'de> Deserialize<'de> for StrictFinite {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = StrictFinite;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a finite number")
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(StrictFinite(v as f64))
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(StrictFinite(v as f64))
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                if v.is_finite() {
                    Ok(StrictFinite(v))
                } else {
                    Err(E::custom("expected a finite number"))
                }
            }
            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                let raw = extract_raw_number(map)?;
                let v = raw
                    .parse::<f64>()
                    .map_err(|_| de::Error::custom("expected a finite number"))?;
                if v.is_finite() {
                    Ok(StrictFinite(v))
                } else {
                    Err(de::Error::custom("expected a finite number"))
                }
            }
        }
        deserializer.deserialize_any(V)
    }
}

struct StrictCountI64(i64);

impl<'de> Deserialize<'de> for StrictCountI64 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = StrictCountI64;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a nonnegative 64-bit integer")
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                if v >= 0 {
                    Ok(StrictCountI64(v))
                } else {
                    Err(E::custom("expected a nonnegative integer"))
                }
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                if v <= i64::MAX as u64 {
                    Ok(StrictCountI64(v as i64))
                } else {
                    Err(E::custom("integer exceeds index range"))
                }
            }
            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                let raw = extract_raw_number(map)?;
                let digits = if let Some(rest) = raw.strip_prefix('-') {
                    if rest.is_empty() || !rest.bytes().all(|b| b == b'0') {
                        return Err(de::Error::custom("expected a nonnegative integer"));
                    }
                    return Ok(StrictCountI64(0));
                } else {
                    raw.as_ref()
                };
                if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(de::Error::custom("expected a nonnegative integer"));
                }
                let v = digits
                    .parse::<i64>()
                    .map_err(|_| de::Error::custom("integer exceeds index range"))?;
                Ok(StrictCountI64(v))
            }
        }
        deserializer.deserialize_any(V)
    }
}

struct DecodedMetricVal(Option<f64>);

impl<'de> Deserialize<'de> for DecodedMetricVal {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = DecodedMetricVal;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a finite number or encoded nonfinite string")
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(DecodedMetricVal(Some(v as f64)))
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(DecodedMetricVal(Some(v as f64)))
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                if v.is_finite() {
                    Ok(DecodedMetricVal(Some(v)))
                } else {
                    Err(E::custom("non-finite JSON number"))
                }
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                match v {
                    "nan" | "inf" | "-inf" => Ok(DecodedMetricVal(None)),
                    _ => Err(E::custom("unsupported encoded metric value")),
                }
            }
            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                let raw = extract_raw_number(map)?;
                let v = raw
                    .parse::<f64>()
                    .map_err(|_| de::Error::custom("non-finite JSON number"))?;
                if v.is_finite() {
                    Ok(DecodedMetricVal(Some(v)))
                } else {
                    Err(de::Error::custom("non-finite JSON number"))
                }
            }
        }
        deserializer.deserialize_any(V)
    }
}

struct ScalarValuesSeed<'a> {
    builder: &'a mut ScalarSegmentBuilder,
}

impl<'de, 'a> DeserializeSeed<'de> for ScalarValuesSeed<'a> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        struct V<'a> {
            builder: &'a mut ScalarSegmentBuilder,
        }
        impl<'de, 'a> Visitor<'de> for V<'a> {
            type Value = ();
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("scalar values object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                self.builder.line_scratch.clear();
                while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                    let val = map.next_value::<DecodedMetricVal>()?;
                    let idx = self.builder.intern_metric(key).map_err(de::Error::custom)?;
                    self.builder.line_scratch.push((idx, val.0));
                }
                Ok(())
            }
        }
        deserializer.deserialize_map(V {
            builder: self.builder,
        })
    }
}

struct ScalarAxesMap(BTreeMap<String, f64>);

impl<'de> Deserialize<'de> for ScalarAxesMap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = ScalarAxesMap;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("scalar axes object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = BTreeMap::new();
                while let Some((k, v)) = map.next_entry::<Cow<'de, str>, StrictFinite>()? {
                    validate_metric_key(k.as_ref()).map_err(de::Error::custom)?;
                    out.insert(k.into_owned(), v.0);
                }
                Ok(ScalarAxesMap(out))
            }
        }
        deserializer.deserialize_map(V)
    }
}

struct ScalarLineSeed<'a> {
    builder: &'a mut ScalarSegmentBuilder,
}

impl<'de, 'a> DeserializeSeed<'de> for ScalarLineSeed<'a> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        struct V<'a> {
            builder: &'a mut ScalarSegmentBuilder,
        }
        impl<'de, 'a> Visitor<'de> for V<'a> {
            type Value = ();
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a scalar record object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut step: Option<i64> = None;
                let mut t: Option<f64> = None;
                let mut has_values = false;
                let mut axes_map: Option<BTreeMap<String, f64>> = None;
                while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                    match key.as_ref() {
                        "step" => step = Some(map.next_value::<StrictCountI64>()?.0),
                        "t" => t = Some(map.next_value::<StrictFinite>()?.0),
                        "v" => {
                            map.next_value_seed(ScalarValuesSeed {
                                builder: self.builder,
                            })?;
                            has_values = true;
                        }
                        "x" => axes_map = Some(map.next_value::<ScalarAxesMap>()?.0),
                        _ => {
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                let step = step.ok_or_else(|| de::Error::missing_field("step"))?;
                let t = t.ok_or_else(|| de::Error::missing_field("t"))?;
                if !has_values {
                    return Err(de::Error::missing_field("v"));
                }
                let axes_json = match axes_map {
                    None => "{}".to_owned(),
                    Some(m) if m.is_empty() => "{}".to_owned(),
                    Some(m) => {
                        for k in m.keys() {
                            if !self.builder.axes_keys.contains(k) {
                                self.builder.axes_keys.insert(k.clone());
                            }
                        }
                        serde_json::to_string(&m).map_err(de::Error::custom)?
                    }
                };
                let line_u32 = self.builder.records.len() as u32;
                self.builder
                    .records
                    .push(ScalarRecordRow { step, t, axes_json });
                self.builder.min_t = Some(self.builder.min_t.map_or(t, |cur| cur.min(t)));
                self.builder.max_t = Some(self.builder.max_t.map_or(t, |cur| cur.max(t)));
                self.builder.min_step =
                    Some(self.builder.min_step.map_or(step, |cur| cur.min(step)));
                self.builder.max_step =
                    Some(self.builder.max_step.map_or(step, |cur| cur.max(step)));
                for &(m_idx, val_opt) in &self.builder.line_scratch {
                    let pts = &mut self.builder.series_pts[m_idx];
                    if let Some(last) = pts.last_mut() {
                        if last.0 == line_u32 {
                            last.1 = val_opt;
                            continue;
                        }
                    }
                    pts.push((line_u32, val_opt));
                }
                Ok(())
            }
        }
        deserializer.deserialize_map(V {
            builder: self.builder,
        })
    }
}

pub fn validate_records(
    stream: &str,
    records: Vec<Map<String, Value>>,
) -> Result<Vec<ValidatedRecord>, FormatError> {
    let mut out = Vec::with_capacity(records.len());
    for record in records {
        match stream {
            STREAM_SCALARS => out.push(validate_scalar(&record)?),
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
            _ => return Err(FormatError("unknown tracking stream".into())),
        }
    }
    Ok(out)
}

fn validate_scalar(record: &Map<String, Value>) -> Result<ValidatedRecord, FormatError> {
    let t = finite(
        record
            .get("t")
            .ok_or_else(|| FormatError("expected a finite number".into()))?,
    )?;
    let step = count_i64(
        record
            .get("step")
            .ok_or_else(|| FormatError("expected a nonnegative integer".into()))?,
    )?;
    let values_obj = record
        .get("v")
        .and_then(Value::as_object)
        .ok_or_else(|| FormatError("scalar values and axes must be objects".into()))?;
    let axes_map = match record.get("x") {
        Some(v) => axes(v)?,
        None => Map::new(),
    };
    let mut values = Vec::with_capacity(values_obj.len());
    for (k, v) in values_obj {
        validate_metric_key(k)?;
        values.push((k.clone(), decode_value(v)?));
    }
    let axes_json =
        serde_json::to_string(&Value::Object(axes_map)).map_err(|e| FormatError(e.to_string()))?;
    Ok(ValidatedRecord::Scalar {
        step,
        t,
        values,
        axes_json,
    })
}

fn validate_meta(record: &Map<String, Value>) -> Result<Option<ValidatedRecord>, FormatError> {
    let t = finite(
        record
            .get("t")
            .ok_or_else(|| FormatError("expected a finite number".into()))?,
    )?;
    let op = record
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| FormatError("metadata operation must be a string".into()))?;
    if !META_OPS.contains(&op) {
        return Ok(None);
    }
    match op {
        "start" => {
            if let Some(fmt_val) = record.get("fmt") {
                let ok = match fmt_val {
                    Value::Number(n) => {
                        if let Some(bi) = BigInt::parse_json_int(n.as_str()) {
                            bi.to_i64() == Some(FORMAT_VERSION)
                        } else {
                            n.as_f64() == Some(FORMAT_VERSION as f64)
                        }
                    }
                    _ => false,
                };
                if !ok {
                    return Err(FormatError("unsupported tracking format version".into()));
                }
            }
            for field in ["name", "group", "workload_id", "owner", "experiment"] {
                if let Some(val) = record.get(field) {
                    if !val.is_null() && !val.is_string() {
                        return Err(FormatError("invalid run identity metadata".into()));
                    }
                }
            }
            if let Some(vis) = record.get("visibility") {
                if !vis.is_null() {
                    let s = vis
                        .as_str()
                        .ok_or_else(|| FormatError("invalid run visibility metadata".into()))?;
                    if !VALID_VISIBILITIES.contains(&s) {
                        return Err(FormatError("invalid run visibility metadata".into()));
                    }
                }
            }
            if let Some(tags) = record.get("tags") {
                let list = tags
                    .as_array()
                    .ok_or_else(|| FormatError("run tags must be strings".into()))?;
                if !list.iter().all(Value::is_string) {
                    return Err(FormatError("run tags must be strings".into()));
                }
            }
        }
        "config" | "summary" => {
            if !record.get(op).is_some_and(Value::is_object) {
                return Err(FormatError(format!("{op} must be an object")));
            }
        }
        "finish" => {
            let status = record
                .get("status")
                .and_then(Value::as_str)
                .ok_or_else(|| FormatError("invalid terminal run status".into()))?;
            if !FINISH_STATUSES.contains(&status) {
                return Err(FormatError("invalid terminal run status".into()));
            }
        }
        "stats" => {
            count_i64(
                record
                    .get("records")
                    .ok_or_else(|| FormatError("expected a nonnegative integer".into()))?,
            )?;
            count_i64(
                record
                    .get("spilled")
                    .ok_or_else(|| FormatError("expected a nonnegative integer".into()))?,
            )?;
            let drops = record
                .get("dropped")
                .and_then(Value::as_object)
                .ok_or_else(|| FormatError("dropped stats must be an object".into()))?;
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
        Value::Number(Number::from_f64(t).ok_or_else(|| FormatError("non-finite t".into()))?),
    );
    let val = Value::Object(normalized);
    check_nested_json_finite(&val)?;
    let payload_json = serde_json::to_string(&val).map_err(|e| FormatError(e.to_string()))?;
    Ok(Some(ValidatedRecord::Meta {
        t,
        op: op.to_owned(),
        payload_json,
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
    let key = record["key"]
        .as_str()
        .ok_or_else(|| FormatError("invalid metric or axis name".into()))?;
    validate_metric_key(key)?;
    let step = count_i64(&record["step"])?;
    let t = finite(&record["t"])?;

    let raw_edges = record["edges"]
        .as_array()
        .ok_or_else(|| FormatError("invalid histogram bins".into()))?;
    let raw_counts = record["counts"]
        .as_array()
        .ok_or_else(|| FormatError("invalid histogram bins".into()))?;
    if raw_counts.is_empty() || raw_counts.len() > MAX_HIST_BINS {
        return Err(FormatError("invalid histogram bins".into()));
    }
    if raw_edges.len() != raw_counts.len() + 1 {
        return Err(FormatError(
            "histogram edges and counts do not match".into(),
        ));
    }
    let mut edges = Vec::with_capacity(raw_edges.len());
    for v in raw_edges {
        edges.push(finite(v)?);
    }
    for pair in edges.windows(2) {
        if pair[0] >= pair[1] {
            return Err(FormatError("histogram edges must increase strictly".into()));
        }
    }
    let mut counts = Vec::with_capacity(raw_counts.len());
    let mut sum = BigInt::zero();
    for v in raw_counts {
        let c = nonneg_bigint(v)?;
        sum = sum.add(&c);
        counts.push(c);
    }
    let n = nonneg_bigint(&record["n"])?;
    if n != sum {
        return Err(FormatError("histogram n differs from sum of counts".into()));
    }
    let under = nonneg_bigint(&record["under"])?;
    let over = nonneg_bigint(&record["over"])?;
    let nonfinite = nonneg_bigint(&record["nonfinite"])?;

    let opt_finite = |field: &str| -> Result<Option<f64>, FormatError> {
        let v = &record[field];
        if v.is_null() {
            Ok(None)
        } else {
            Ok(Some(finite(v)?))
        }
    };
    let min_v = opt_finite("min")?;
    let max_v = opt_finite("max")?;
    let mean_v = opt_finite("mean")?;
    let std_v = opt_finite("std")?;
    if let Some(s) = std_v {
        if s < 0.0 {
            return Err(FormatError(
                "histogram standard deviation is negative".into(),
            ));
        }
    }
    if let (Some(mn), Some(mx)) = (min_v, max_v) {
        if mn > mx {
            return Err(FormatError("histogram minimum exceeds maximum".into()));
        }
    }
    let axes_map = match record.get("x") {
        Some(v) => axes(v)?,
        None => Map::new(),
    };
    let axes_json = serde_json::to_string(&Value::Object(axes_map.clone()))
        .map_err(|e| FormatError(e.to_string()))?;

    let opt_f_val = |v: Option<f64>| -> Value {
        v.and_then(Number::from_f64)
            .map(Value::Number)
            .unwrap_or(Value::Null)
    };
    let mut norm = Map::new();
    norm.insert("key".into(), Value::String(key.to_owned()));
    norm.insert("step".into(), Value::Number(Number::from(step)));
    norm.insert(
        "t".into(),
        Value::Number(Number::from_f64(t).expect("finite")),
    );
    norm.insert(
        "edges".into(),
        Value::Array(
            edges
                .into_iter()
                .map(|e| Value::Number(Number::from_f64(e).expect("finite")))
                .collect(),
        ),
    );
    norm.insert(
        "counts".into(),
        Value::Array(
            counts
                .into_iter()
                .map(|c| Value::Number(c.to_json_number()))
                .collect(),
        ),
    );
    norm.insert("n".into(), Value::Number(n.to_json_number()));
    norm.insert("under".into(), Value::Number(under.to_json_number()));
    norm.insert("over".into(), Value::Number(over.to_json_number()));
    norm.insert(
        "nonfinite".into(),
        Value::Number(nonfinite.to_json_number()),
    );
    norm.insert("min".into(), opt_f_val(min_v));
    norm.insert("max".into(), opt_f_val(max_v));
    norm.insert("mean".into(), opt_f_val(mean_v));
    norm.insert("std".into(), opt_f_val(std_v));
    norm.insert("x".into(), Value::Object(axes_map));
    let payload_json =
        serde_json::to_string(&Value::Object(norm)).map_err(|e| FormatError(e.to_string()))?;

    Ok(ValidatedRecord::Histogram {
        key: key.to_owned(),
        step,
        t,
        axes_json,
        payload_json,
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
        .ok_or_else(|| FormatError("invalid episode kind".into()))?;
    if !EPISODE_KINDS.contains(&kind) {
        return Err(FormatError("invalid episode kind".into()));
    }
    let success = match &record["success"] {
        Value::Null => None,
        Value::Bool(b) => Some(*b),
        _ => {
            return Err(FormatError(
                "episode success must be boolean or null".into(),
            ))
        }
    };
    let extra_obj = record["extra"]
        .as_object()
        .ok_or_else(|| FormatError("episode extra must contain at most 32 keys".into()))?;
    if extra_obj.len() > 32 {
        return Err(FormatError(
            "episode extra must contain at most 32 keys".into(),
        ));
    }
    let mut extra_norm = Map::with_capacity(extra_obj.len());
    for (k, v) in extra_obj {
        validate_metric_key(k)?;
        extra_norm.insert(k.clone(), encoded(v)?);
    }

    let t = finite(&record["t"])?;
    let step = if record["step"].is_null() {
        None
    } else {
        Some(signed_i64(&record["step"])?)
    };
    let ret = encoded(&record["ret"])?;
    let opt_int = |field: &str, nonneg: bool| -> Result<Value, FormatError> {
        let v = &record[field];
        if v.is_null() {
            return Ok(Value::Null);
        }
        let bi = if nonneg {
            nonneg_bigint(v)?
        } else {
            parse_bigint(v)?
        };
        Ok(Value::Number(bi.to_json_number()))
    };
    let length = opt_int("length", false)?;
    let seed = opt_int("seed", false)?;
    let policy_version = opt_int("policy_version", true)?;
    let learner_version = opt_int("learner_version", true)?;
    let actor = bounded_text(&record["actor"], 64)?;
    let env = bounded_text(&record["env"], 128)?;
    let checkpoint = bounded_text(&record["checkpoint"], 256)?;
    let axes_map = axes(&record["x"])?;
    let axes_json = serde_json::to_string(&Value::Object(axes_map.clone()))
        .map_err(|e| FormatError(e.to_string()))?;

    let mut norm = Map::new();
    norm.insert(
        "t".into(),
        Value::Number(Number::from_f64(t).expect("finite")),
    );
    norm.insert(
        "step".into(),
        step.map(|s| Value::Number(Number::from(s)))
            .unwrap_or(Value::Null),
    );
    norm.insert("ret".into(), ret);
    norm.insert("kind".into(), Value::String(kind.to_owned()));
    norm.insert(
        "success".into(),
        success.map(Value::Bool).unwrap_or(Value::Null),
    );
    norm.insert("length".into(), length);
    norm.insert("seed".into(), seed);
    norm.insert("policy_version".into(), policy_version);
    norm.insert("learner_version".into(), learner_version);
    norm.insert(
        "actor".into(),
        actor.map(Value::String).unwrap_or(Value::Null),
    );
    norm.insert("env".into(), env.map(Value::String).unwrap_or(Value::Null));
    norm.insert(
        "checkpoint".into(),
        checkpoint.map(Value::String).unwrap_or(Value::Null),
    );
    norm.insert("x".into(), Value::Object(axes_map));
    norm.insert("extra".into(), Value::Object(extra_norm));
    let payload_json =
        serde_json::to_string(&Value::Object(norm)).map_err(|e| FormatError(e.to_string()))?;

    Ok(ValidatedRecord::Episode {
        step,
        t,
        axes_json,
        payload_json,
    })
}

fn validate_phase3(
    stream: &str,
    record: &Map<String, Value>,
) -> Result<ValidatedRecord, FormatError> {
    require_fields(record, &["t", "step"])?;
    let t = finite(&record["t"])?;
    let step = if record["step"].is_null() {
        None
    } else {
        Some(count_i64(&record["step"])?)
    };

    let mut norm = Map::new();
    norm.insert(
        "t".into(),
        Value::Number(Number::from_f64(t).expect("finite")),
    );
    norm.insert(
        "step".into(),
        step.map(|s| Value::Number(Number::from(s)))
            .unwrap_or(Value::Null),
    );

    match stream {
        STREAM_ROLLOUTS => validate_rollout_fields(record, &mut norm)?,
        STREAM_COMPLETIONS => validate_completion_fields(record, &mut norm)?,
        STREAM_TABLES => validate_table_fields(record, &mut norm)?,
        STREAM_MEDIA => validate_media_fields(record, &mut norm)?,
        _ => return Err(FormatError("unknown phase3 stream".into())),
    }

    let payload_json = serde_json::to_string(&Value::Object(norm.clone()))
        .map_err(|e| FormatError(e.to_string()))?;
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
        return Err(FormatError("integer outside permitted range".into()));
    }
    let length_usize = length as usize;
    let tracks_obj = record["tracks"].as_object().ok_or_else(|| {
        FormatError("rollout tracks must be an object with at most 32 tracks".into())
    })?;
    if tracks_obj.len() > 32 {
        return Err(FormatError(
            "rollout tracks must be an object with at most 32 tracks".into(),
        ));
    }
    let mut tracks_norm = Map::with_capacity(tracks_obj.len());
    for (name, raw_vals) in tracks_obj {
        validate_metric_key(name)?;
        let list = raw_vals
            .as_array()
            .ok_or_else(|| FormatError("track length does not match rollout length".into()))?;
        if list.len() != length_usize {
            return Err(FormatError(
                "track length does not match rollout length".into(),
            ));
        }
        let mut vals = Vec::with_capacity(length_usize);
        for v in list {
            if v.is_null() {
                vals.push(Value::Null);
            } else {
                vals.push(encoded(v)?);
            }
        }
        tracks_norm.insert(name.clone(), Value::Array(vals));
    }

    let actions_val = match record.get("actions") {
        None | Some(Value::Null) => Value::Null,
        Some(v) => {
            let list = v
                .as_array()
                .ok_or_else(|| FormatError("action length does not match rollout length".into()))?;
            if list.len() != length_usize {
                return Err(FormatError(
                    "action length does not match rollout length".into(),
                ));
            }
            let mut acts = Vec::with_capacity(length_usize);
            for item in list {
                if item.is_null() {
                    acts.push(Value::Null);
                } else {
                    acts.push(Value::Number(parse_bigint(item)?.to_json_number()));
                }
            }
            Value::Array(acts)
        }
    };

    let action_names_val = match record.get("action_names") {
        None | Some(Value::Null) => Value::Null,
        Some(v) => {
            let list = v
                .as_array()
                .ok_or_else(|| FormatError("invalid action names".into()))?;
            if list.len() > 256 {
                return Err(FormatError("invalid action names".into()));
            }
            let mut names = Vec::with_capacity(list.len());
            for item in list {
                names.push(Value::String(required_string(item, None)?));
            }
            Value::Array(names)
        }
    };

    let kind = record["kind"]
        .as_str()
        .ok_or_else(|| FormatError("invalid rollout kind".into()))?;
    if !EPISODE_KINDS.contains(&kind) {
        return Err(FormatError("invalid rollout kind".into()));
    }
    let fps_val = if record["fps"].is_null() {
        Value::Null
    } else {
        let f = finite(&record["fps"])?;
        if f <= 0.0 {
            return Err(FormatError("fps must be positive".into()));
        }
        Value::Number(Number::from_f64(f).expect("finite"))
    };
    let ret_val = if record["ret"].is_null() {
        Value::Null
    } else {
        finite_value(&record["ret"])?
    };
    let video_val = if record["video"].is_null() {
        Value::Null
    } else {
        blob_ref(&record["video"])?
    };
    let policy_version_val = if record["policy_version"].is_null() {
        Value::Null
    } else {
        Value::Number(nonneg_bigint(&record["policy_version"])?.to_json_number())
    };

    out.insert(
        "episode_id".into(),
        Value::String(required_string(&record["episode_id"], Some(128))?),
    );
    out.insert(
        "actor".into(),
        bounded_text(&record["actor"], 64)?
            .map(Value::String)
            .unwrap_or(Value::Null),
    );
    out.insert(
        "env".into(),
        bounded_text(&record["env"], 128)?
            .map(Value::String)
            .unwrap_or(Value::Null),
    );
    out.insert("kind".into(), Value::String(kind.to_owned()));
    out.insert("policy_version".into(), policy_version_val);
    out.insert("length".into(), Value::Number(Number::from(length)));
    out.insert("tracks".into(), Value::Object(tracks_norm));
    out.insert("actions".into(), actions_val);
    out.insert("action_names".into(), action_names_val);
    out.insert("ret".into(), ret_val);
    out.insert("video".into(), video_val);
    out.insert("fps".into(), fps_val);
    out.insert("x".into(), Value::Object(axes(&record["x"])?));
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
        .ok_or_else(|| FormatError("completion groups require 1 through 64 responses".into()))?;
    if raw_responses.is_empty() || raw_responses.len() > 64 {
        return Err(FormatError(
            "completion groups require 1 through 64 responses".into(),
        ));
    }
    let mut responses = Vec::with_capacity(raw_responses.len());
    for item in raw_responses {
        let obj = item
            .as_object()
            .ok_or_else(|| FormatError("completion response must be an object".into()))?;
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
            .ok_or_else(|| FormatError("reward components must be an object".into()))?;
        let mut rewards_norm = Map::with_capacity(rewards_obj.len());
        for (k, v) in rewards_obj {
            validate_metric_key(k)?;
            rewards_norm.insert(k.clone(), encoded(v)?);
        }
        let truncated_val = match &obj["truncated"] {
            Value::Null => Value::Null,
            Value::Bool(b) => Value::Bool(*b),
            _ => return Err(FormatError("truncated must be boolean or null".into())),
        };
        let tokens_val = if obj["tokens"].is_null() {
            Value::Null
        } else {
            Value::Number(nonneg_bigint(&obj["tokens"])?.to_json_number())
        };
        let kl_val = if obj["kl"].is_null() {
            Value::Null
        } else {
            finite_value(&obj["kl"])?
        };
        let mut resp = Map::new();
        resp.insert(
            "text".into(),
            Value::String(required_string(&obj["text"], Some(32_768))?),
        );
        resp.insert("rewards".into(), Value::Object(rewards_norm));
        resp.insert("reward".into(), encoded(&obj["reward"])?);
        resp.insert("advantage".into(), encoded(&obj["advantage"])?);
        resp.insert("tokens".into(), tokens_val);
        resp.insert("kl".into(), kl_val);
        resp.insert("truncated".into(), truncated_val);
        responses.push(Value::Object(resp));
    }

    let answer_val = if record["answer"].is_null() {
        Value::Null
    } else {
        Value::String(required_string(&record["answer"], None)?)
    };
    let policy_version_val = if record["policy_version"].is_null() {
        Value::Null
    } else {
        Value::Number(nonneg_bigint(&record["policy_version"])?.to_json_number())
    };
    out.insert(
        "group".into(),
        Value::String(required_string(&record["group"], Some(128))?),
    );
    out.insert(
        "prompt".into(),
        Value::String(required_string(&record["prompt"], Some(32_768))?),
    );
    out.insert("answer".into(), answer_val);
    out.insert("policy_version".into(), policy_version_val);
    out.insert("responses".into(), Value::Array(responses));
    Ok(())
}

fn validate_table_cell(value: &Value) -> Result<Value, FormatError> {
    match value {
        Value::Object(_) => blob_ref(value),
        Value::Null | Value::Bool(_) => Ok(value.clone()),
        Value::String(_) => Ok(Value::String(required_string(value, Some(4096))?)),
        Value::Number(n) => {
            if BigInt::parse_json_int(n.as_str()).is_some() {
                // Keep exact arbitrary-precision integers untouched.
                Ok(value.clone())
            } else {
                // Verify finite float and preserve exact JSON representation.
                finite(value)?;
                Ok(value.clone())
            }
        }
        Value::Array(_) => Err(FormatError("unsupported table cell type".into())),
    }
}

fn validate_table_fields(
    record: &Map<String, Value>,
    out: &mut Map<String, Value>,
) -> Result<(), FormatError> {
    require_fields(record, &["key", "columns", "rows"])?;
    let key = record["key"]
        .as_str()
        .ok_or_else(|| FormatError("invalid metric or axis name".into()))?;
    validate_metric_key(key)?;
    let raw_cols = record["columns"]
        .as_array()
        .ok_or_else(|| FormatError("tables require 1 through 64 columns".into()))?;
    if raw_cols.is_empty() || raw_cols.len() > 64 {
        return Err(FormatError("tables require 1 through 64 columns".into()));
    }
    let mut columns = Vec::with_capacity(raw_cols.len());
    let mut seen = std::collections::HashSet::with_capacity(raw_cols.len());
    for col in raw_cols {
        let s = required_string(col, Some(128))?;
        if s.is_empty() {
            return Err(FormatError("empty table column".into()));
        }
        if !seen.insert(s.clone()) {
            return Err(FormatError("duplicate table columns".into()));
        }
        columns.push(Value::String(s));
    }
    let raw_rows = record["rows"]
        .as_array()
        .ok_or_else(|| FormatError("tables allow at most 1000 rows".into()))?;
    if raw_rows.len() > 1000 {
        return Err(FormatError("tables allow at most 1000 rows".into()));
    }
    let mut rows = Vec::with_capacity(raw_rows.len());
    for row in raw_rows {
        let cells = row
            .as_array()
            .ok_or_else(|| FormatError("table row width does not match columns".into()))?;
        if cells.len() != columns.len() {
            return Err(FormatError("table row width does not match columns".into()));
        }
        let mut norm_cells = Vec::with_capacity(cells.len());
        for cell in cells {
            norm_cells.push(validate_table_cell(cell)?);
        }
        rows.push(Value::Array(norm_cells));
    }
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
    let key = record["key"]
        .as_str()
        .ok_or_else(|| FormatError("invalid metric or axis name".into()))?;
    validate_metric_key(key)?;
    let blob = blob_ref(&record["blob"])?;
    let caption = bounded_text(&record["caption"], 1024)?;
    out.insert("key".into(), Value::String(key.to_owned()));
    out.insert("blob".into(), blob);
    out.insert(
        "caption".into(),
        caption.map(Value::String).unwrap_or(Value::Null),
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
        // -0 step accepted as 0; duplicate keys in "v" keep last value (including finite->nan);
        // duplicate top-level "v" replaces earlier "v"; metrics sorted alphabetically.
        let payload = concat!(
            r#"{"step":-0,"t":1.0,"v":{"z":1.0,"a":2.0,"a":"nan"},"x":{"frames":16}}"#,
            "\n",
            r#"{"step":1,"t":2.0,"v":{"drop_me":9.0},"v":{"a":3.5,"z":"inf"}}"#,
            "\n"
        );
        let seg = decode_and_validate_scalar_segment(&gz(payload)).unwrap();
        assert_eq!(seg.records.len(), 2);
        assert_eq!(seg.records[0].step, 0);
        assert_eq!(seg.records[1].step, 1);
        assert_eq!(seg.axes_keys, vec!["frames"]);
        assert_eq!(seg.series.len(), 2);
        assert_eq!(seg.series[0].metric, "a");
        assert_eq!(seg.series[0].points, vec![(0, None), (1, Some(3.5))]);
        assert_eq!(seg.series[0].latest_finite, Some((1, 1, 3.5)));
        assert_eq!(seg.series[1].metric, "z");
        assert_eq!(seg.series[1].points, vec![(0, Some(1.0)), (1, None)]);
        assert_eq!(seg.series[1].latest_finite, Some((0, 0, 1.0)));

        // Non-integer step, negative step, invalid metric key, or unknown string rejected.
        assert!(
            decode_and_validate_scalar_segment(&gz(r#"{"step":1.5,"t":1.0,"v":{"a":1.0}}"#))
                .is_err()
        );
        assert!(
            decode_and_validate_scalar_segment(&gz(r#"{"step":-1,"t":1.0,"v":{"a":1.0}}"#))
                .is_err()
        );
        assert!(
            decode_and_validate_scalar_segment(&gz(r#"{"step":0,"t":1.0,"v":{"a":"bad"}}"#))
                .is_err()
        );
        assert!(
            decode_and_validate_scalar_segment(&gz(r#"{"step":0,"t":1.0,"v":{"":1.0}}"#)).is_err()
        );
    }
}
