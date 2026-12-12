// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Numerically stable histogram, episode, and completion aggregation math.
//!
//! Mirrors `eyvan/track/tracker/aggregates.py` and `phase3.py::extract_prompt_preview`,
//! including Shewchuk exact floating-point summation (`fsum`), overflow-safe
//! scaled means and standard deviations, type-7 percentiles, natural sorting,
//! and arbitrary-precision integer lag handling.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

use serde_json::{Map, Number, Value};

use crate::bigint::BigInt;

/// Exact floating-point summation matching Python's `math.fsum` (Shewchuk algorithm).
pub fn fsum<I: IntoIterator<Item = f64>>(iter: I) -> f64 {
    let mut partials: Vec<f64> = Vec::new();
    for mut x in iter {
        if !x.is_finite() {
            // Fall back to direct sum for non-finite inputs.
            return partials.into_iter().fold(x, |a, b| a + b);
        }
        let mut i = 0usize;
        for j in 0..partials.len() {
            let mut y = partials[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[i] = lo;
                i += 1;
            }
            x = hi;
        }
        partials.truncate(i);
        partials.push(x);
    }
    // Exact final rounding matching CPython's math_fsum.
    let mut n = partials.len();
    let mut hi = 0.0f64;
    if n > 0 {
        n -= 1;
        hi = partials[n];
        while n > 0 {
            let x = hi;
            n -= 1;
            let y = partials[n];
            hi = x + y;
            let yr = hi - x;
            let lo = y - yr;
            if lo != 0.0 {
                // Halfway tie-breaking to even if there are lower non-zero partials.
                if n > 0
                    && ((lo < 0.0 && partials[n - 1] < 0.0) || (lo > 0.0 && partials[n - 1] > 0.0))
                {
                    let y2 = lo * 2.0;
                    let x2 = hi + y2;
                    if y2 == x2 - hi {
                        hi = x2;
                    }
                }
                break;
            }
        }
    }
    hi
}

/// Compute a finite mean without overflowing intermediate sums (exact parity with `aggregates.py::mean`).
pub fn mean(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let scale = values.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    if !scale.is_finite() {
        return None;
    }
    if scale == 0.0 {
        return Some(0.0);
    }
    let normalized = fsum(values.iter().map(|&v| v / scale)) / (values.len() as f64);
    let result = if normalized == 0.0 {
        // Scaling can underflow a tiny residual after large values cancel (e.g. [MAX, -MAX, 3e-100]).
        let direct = fsum(values.iter().copied()) / (values.len() as f64);
        if direct.is_finite() {
            direct
        } else {
            return None;
        }
    } else {
        scale * normalized
    };
    if result.is_finite() {
        Some(result)
    } else {
        None
    }
}

/// Compute a mean over arbitrary-precision integers (returns `None` if any integer overflows `f64`).
pub fn mean_bigints(values: &[BigInt]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut floats = Vec::with_capacity(values.len());
    for v in values {
        floats.push(v.to_finite_f64()?);
    }
    mean(&floats)
}

/// Type-seven (linear interpolated) percentile matching `aggregates.py::percentile`.
pub fn percentile(values: &[f64], q: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    let position = ((ordered.len() - 1) as f64) * q;
    let lower = position.floor() as usize;
    let fraction = position - (lower as f64);
    let upper = (lower + 1).min(ordered.len() - 1);
    let left = ordered[lower];
    let right = ordered[upper];
    let scale = left.abs().max(right.abs());
    if !scale.is_finite() {
        return None;
    }
    if scale == 0.0 {
        return Some(0.0);
    }
    let normalized = fsum([left / scale * (1.0 - fraction), right / scale * fraction]);
    let result = scale * normalized;
    if result.is_finite() {
        Some(result)
    } else {
        None
    }
}

pub fn percentile_bigints(values: &[BigInt], q: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut floats = Vec::with_capacity(values.len());
    for v in values {
        floats.push(v.to_finite_f64()?);
    }
    percentile(&floats, q)
}

pub fn population_std(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let scale = values.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    if !scale.is_finite() {
        return None;
    }
    if scale == 0.0 {
        return Some(0.0);
    }
    let normalized: Vec<f64> = values.iter().map(|&v| v / scale).collect();
    let average = mean(&normalized)?;
    let sq_diffs: Vec<f64> = normalized.iter().map(|&v| (v - average).powi(2)).collect();
    let variance = mean(&sq_diffs)?;
    let result = scale * variance.sqrt();
    if result.is_finite() {
        Some(result)
    } else {
        None
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum NaturalPart {
    Text(String),
    Number(BigInt),
}

impl Ord for NaturalPart {
    fn cmp(&self, other: &Self) -> Ordering {
        // Matches Python `(0, str)` < `(1, int)`.
        match (self, other) {
            (NaturalPart::Text(a), NaturalPart::Text(b)) => a.cmp(b),
            (NaturalPart::Number(a), NaturalPart::Number(b)) => a.cmp(b),
            (NaturalPart::Text(_), NaturalPart::Number(_)) => Ordering::Less,
            (NaturalPart::Number(_), NaturalPart::Text(_)) => Ordering::Greater,
        }
    }
}

impl PartialOrd for NaturalPart {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Natural sort comparison matching `aggregates.py::natural_key` (`None` sorts after all strings).
pub fn cmp_natural_opt(a: Option<&str>, b: Option<&str>) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Greater,
        (Some(_), None) => Ordering::Less,
        (Some(sa), Some(sb)) => {
            let pa = natural_parts(sa);
            let pb = natural_parts(sb);
            pa.cmp(&pb).then_with(|| sa.cmp(sb))
        }
    }
}

fn natural_parts(s: &str) -> Vec<NaturalPart> {
    // Matches Python `re.split(r"(\d+)", value)`: always alternates text, digits, text, ...
    let mut parts = Vec::new();
    let mut chars = s.char_indices().peekable();
    let mut text_start = 0usize;
    while let Some(&(idx, ch)) = chars.peek() {
        if ch.is_ascii_digit() {
            parts.push(NaturalPart::Text(s[text_start..idx].to_owned()));
            let num_start = idx;
            while let Some(&(_, c)) = chars.peek() {
                if c.is_ascii_digit() {
                    chars.next();
                } else {
                    break;
                }
            }
            let num_end = chars.peek().map_or(s.len(), |&(i, _)| i);
            let bi = BigInt::parse_json_int(&s[num_start..num_end]).unwrap_or_else(BigInt::zero);
            parts.push(NaturalPart::Number(bi));
            text_start = num_end;
        } else {
            chars.next();
        }
    }
    parts.push(NaturalPart::Text(s[text_start..].to_owned()));
    parts
}

/// Helper to convert finite `f64` to JSON `Value` (or `Null` if None/non-finite).
pub fn opt_f64_value(v: Option<f64>) -> Value {
    v.filter(|x| x.is_finite())
        .and_then(Number::from_f64)
        .map(Value::Number)
        .unwrap_or(Value::Null)
}

pub fn f64_value(v: f64) -> Value {
    Number::from_f64(v)
        .map(Value::Number)
        .unwrap_or(Value::Null)
}

/// Round to 3 decimal places using Python's round-half-to-even (`round(x, 3)`).
pub fn round_3(x: f64) -> f64 {
    (x * 1000.0).round_ties_even() / 1000.0
}

/// Resolve axis value for histogram/episode records (`step`, `time`, or custom `x[name]`).
pub fn resolve_axis(
    step: Option<i64>,
    t: f64,
    axes: &Map<String, Value>,
    x: &str,
) -> Option<AxisValue> {
    if x == "step" {
        step.map(AxisValue::Int)
    } else if x == "time" {
        Some(AxisValue::Float(t))
    } else {
        axes.get(x).and_then(Value::as_f64).map(AxisValue::Float)
    }
}

#[derive(Debug, Clone, Copy)]
pub enum AxisValue {
    Int(i64),
    Float(f64),
}

impl AxisValue {
    pub fn as_f64(self) -> f64 {
        match self {
            AxisValue::Int(i) => i as f64,
            AxisValue::Float(f) => f,
        }
    }

    pub fn to_json(self) -> Value {
        match self {
            AxisValue::Int(i) => Value::Number(Number::from(i)),
            AxisValue::Float(f) => f64_value(f),
        }
    }
}

impl PartialEq for AxisValue {
    fn eq(&self, other: &Self) -> bool {
        self.as_f64() == other.as_f64()
    }
}

impl Eq for AxisValue {}

impl PartialOrd for AxisValue {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for AxisValue {
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_f64().total_cmp(&other.as_f64())
    }
}

#[derive(Debug, Clone)]
pub struct HistColumnInput {
    pub step: i64,
    pub attempt: i64,
    pub display_x: AxisValue,
    pub edges: Vec<f64>,
    pub counts: Vec<f64>,
    pub n: Value,
    pub under: Value,
    pub over: Value,
    pub nonfinite: Value,
    pub min: Value,
    pub max: Value,
    pub mean: Value,
    pub std: Value,
}

/// Rebin selected histogram snapshots onto a common grid (`aggregates.py::histogram_grid`).
pub fn histogram_grid(columns: &[HistColumnInput], bins: usize) -> (Vec<f64>, Vec<Value>) {
    if columns.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut lo = columns
        .iter()
        .map(|c| c.edges[0])
        .fold(f64::INFINITY, f64::min);
    let mut hi = columns
        .iter()
        .map(|c| *c.edges.last().unwrap())
        .fold(f64::NEG_INFINITY, f64::max);
    if lo == hi {
        lo -= 0.5;
        hi += 0.5;
    }
    let bins_f = bins as f64;
    let grid: Vec<f64> = (0..=bins)
        .map(|i| {
            let frac = (i as f64) / bins_f;
            fsum([lo * (1.0 - frac), hi * frac])
        })
        .collect();

    let mut result = Vec::with_capacity(columns.len());
    for row in columns {
        let mut counts = vec![0.0f64; bins];
        for idx in 0..row.counts.len() {
            let count = row.counts[idx];
            if count == 0.0 {
                continue;
            }
            let left = row.edges[idx];
            let right = row.edges[idx + 1];
            let scale = left.abs().max(right.abs()).max(1.0);
            let width = right / scale - left / scale;
            // bisect_right(grid, left)
            let br = grid.partition_point(|&g| g <= left);
            let start = br.saturating_sub(1);
            // bisect_left(grid, right)
            let bl = grid.partition_point(|&g| g < right);
            let stop = bins.min(bl);
            for i in start..stop {
                let overlap = right.min(grid[i + 1]) / scale - left.max(grid[i]) / scale;
                if overlap > 0.0 {
                    counts[i] += count * (overlap / width);
                }
            }
        }
        let mut obj = Map::new();
        obj.insert("step".into(), Value::Number(Number::from(row.step)));
        obj.insert("attempt".into(), Value::Number(Number::from(row.attempt)));
        obj.insert("n".into(), row.n.clone());
        obj.insert("under".into(), row.under.clone());
        obj.insert("over".into(), row.over.clone());
        obj.insert("nonfinite".into(), row.nonfinite.clone());
        obj.insert("min".into(), row.min.clone());
        obj.insert("max".into(), row.max.clone());
        obj.insert("mean".into(), row.mean.clone());
        obj.insert("std".into(), row.std.clone());
        obj.insert("x".into(), row.display_x.to_json());
        obj.insert(
            "counts".into(),
            Value::Array(counts.into_iter().map(f64_value).collect()),
        );
        result.push(Value::Object(obj));
    }
    (grid, result)
}

#[derive(Debug, Clone)]
pub struct EpisodeRow {
    pub t: f64,
    pub step: Option<i64>,
    /// Finite `f64`, or `None` when encoded as `"nan"`/`"inf"`/`"-inf"`.
    pub ret_finite: Option<f64>,
    pub ret_is_str: bool,
    pub length: Option<BigInt>,
    pub success: Option<bool>,
    pub kind: String,
    pub actor: Option<String>,
    pub env: Option<String>,
    pub policy_version: Option<BigInt>,
    pub learner_version: Option<BigInt>,
    pub checkpoint: Option<String>,
    pub x: Map<String, Value>,
    pub attempt: i64,
    pub rank: i64,
    pub writer: String,
    pub seq: i64,
    pub line: i64,
    pub replayed: bool,
}

impl EpisodeRow {
    pub fn lag(&self) -> Option<BigInt> {
        match (&self.policy_version, &self.learner_version) {
            (Some(pv), Some(lv)) => Some(lv.sub(pv)),
            _ => None,
        }
    }

    pub fn from_json_row(
        payload: &str,
        attempt: i64,
        rank: i64,
        writer: String,
        seq: i64,
        line: i64,
        replayed: bool,
    ) -> Option<Self> {
        let obj: Map<String, Value> = serde_json::from_str(payload).ok()?;
        let t = obj.get("t")?.as_f64()?;
        let step = obj.get("step").and_then(Value::as_i64);
        let (ret_finite, ret_is_str) = match obj.get("ret") {
            Some(Value::Number(n)) => (n.as_f64().filter(|v| v.is_finite()), false),
            Some(Value::String(_)) => (None, true),
            _ => (None, false),
        };
        let parse_opt_bi = |field: &str| -> Option<BigInt> {
            obj.get(field)
                .and_then(Value::as_number)
                .and_then(|n| BigInt::parse_json_int(n.as_str()))
        };
        let length = parse_opt_bi("length");
        let policy_version = parse_opt_bi("policy_version");
        let learner_version = parse_opt_bi("learner_version");
        let success = obj.get("success").and_then(Value::as_bool);
        let kind = obj.get("kind")?.as_str()?.to_owned();
        let actor = obj.get("actor").and_then(Value::as_str).map(str::to_owned);
        let env = obj.get("env").and_then(Value::as_str).map(str::to_owned);
        let checkpoint = obj
            .get("checkpoint")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let x = obj
            .get("x")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        Some(Self {
            t,
            step,
            ret_finite,
            ret_is_str,
            length,
            success,
            kind,
            actor,
            env,
            policy_version,
            learner_version,
            checkpoint,
            x,
            attempt,
            rank,
            writer,
            seq,
            line,
            replayed,
        })
    }
}

pub fn cmp_episode_order(a: &EpisodeRow, b: &EpisodeRow) -> Ordering {
    a.t.total_cmp(&b.t)
        .then_with(|| a.attempt.cmp(&b.attempt))
        .then_with(|| a.seq.cmp(&b.seq))
        .then_with(|| a.line.cmp(&b.line))
        .then_with(|| a.writer.cmp(&b.writer))
        .then_with(|| a.rank.cmp(&b.rank))
}

fn success_rate(rows: &[&EpisodeRow]) -> Option<f64> {
    let vals: Vec<f64> = rows
        .iter()
        .filter_map(|r| r.success.map(|b| if b { 1.0 } else { 0.0 }))
        .collect();
    mean(&vals)
}

/// Contiguous episode curve buckets (`aggregates.py::curve_buckets`).
pub fn curve_buckets(rows: &[&EpisodeRow], metric: &str, x: &str, points: usize) -> Vec<Value> {
    let mut ordered: Vec<(AxisValue, &EpisodeRow)> = rows
        .iter()
        .filter_map(|&r| resolve_axis(r.step, r.t, &r.x, x).map(|ax| (ax, r)))
        .collect();
    ordered.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| cmp_episode_order(a.1, b.1)));
    let n = ordered.len();
    let b = points.min(n);
    let mut buckets = Vec::with_capacity(b);
    for i in 0..b {
        let start = i * n / b;
        let end = (i + 1) * n / b;
        let selected = &ordered[start..end];
        let records: Vec<&EpisodeRow> = selected.iter().map(|&(_, r)| r).collect();
        let xs_f: Vec<f64> = selected.iter().map(|&(ax, _)| ax.as_f64()).collect();
        let x_min = selected.iter().map(|&(ax, _)| ax).min().unwrap();
        let x_max = selected.iter().map(|&(ax, _)| ax).max().unwrap();

        let (m_mean, m_min, m_max, p5, p25, p50, p75, p95) = if metric == "return" {
            let vals: Vec<f64> = records.iter().filter_map(|r| r.ret_finite).collect();
            let mn = vals.iter().copied().min_by(f64::total_cmp);
            let mx = vals.iter().copied().max_by(f64::total_cmp);
            (
                opt_f64_value(mean(&vals)),
                opt_f64_value(mn),
                opt_f64_value(mx),
                opt_f64_value(percentile(&vals, 0.05)),
                opt_f64_value(percentile(&vals, 0.25)),
                opt_f64_value(percentile(&vals, 0.50)),
                opt_f64_value(percentile(&vals, 0.75)),
                opt_f64_value(percentile(&vals, 0.95)),
            )
        } else {
            let vals: Vec<BigInt> = records.iter().filter_map(|r| r.length.clone()).collect();
            let mn = vals
                .iter()
                .min()
                .map(|v| Value::Number(v.to_json_number()))
                .unwrap_or(Value::Null);
            let mx = vals
                .iter()
                .max()
                .map(|v| Value::Number(v.to_json_number()))
                .unwrap_or(Value::Null);
            (
                opt_f64_value(mean_bigints(&vals)),
                mn,
                mx,
                opt_f64_value(percentile_bigints(&vals, 0.05)),
                opt_f64_value(percentile_bigints(&vals, 0.25)),
                opt_f64_value(percentile_bigints(&vals, 0.50)),
                opt_f64_value(percentile_bigints(&vals, 0.75)),
                opt_f64_value(percentile_bigints(&vals, 0.95)),
            )
        };

        let mut obj = Map::new();
        obj.insert("x".into(), opt_f64_value(mean(&xs_f)));
        obj.insert("x_min".into(), x_min.to_json());
        obj.insert("x_max".into(), x_max.to_json());
        obj.insert("count".into(), Value::Number(Number::from(records.len())));
        obj.insert("mean".into(), m_mean);
        obj.insert("min".into(), m_min);
        obj.insert("max".into(), m_max);
        obj.insert("p5".into(), p5);
        obj.insert("p25".into(), p25);
        obj.insert("p50".into(), p50);
        obj.insert("p75".into(), p75);
        obj.insert("p95".into(), p95);
        obj.insert("success_rate".into(), opt_f64_value(success_rate(&records)));
        buckets.push(Value::Object(obj));
    }
    buckets
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum EvalGroupKey {
    Checkpoint(String),
    PolicyVersion(BigInt),
    Step(Option<i64>),
}

/// Eval group aggregation matching `aggregates.py::eval_groups`.
pub fn eval_groups(rows: &[&EpisodeRow]) -> Vec<Value> {
    let mut groups: HashMap<EvalGroupKey, Vec<&EpisodeRow>> = HashMap::new();
    for &row in rows {
        if row.kind != "eval" {
            continue;
        }
        let key = if let Some(ref ckpt) = row.checkpoint {
            EvalGroupKey::Checkpoint(ckpt.clone())
        } else if let Some(ref pv) = row.policy_version {
            EvalGroupKey::PolicyVersion(pv.clone())
        } else {
            EvalGroupKey::Step(row.step)
        };
        groups.entry(key).or_default().push(row);
    }

    struct GroupEntry {
        step: Option<i64>,
        policy_version: Option<BigInt>,
        checkpoint: Option<String>,
        count: usize,
        mean_return: Option<f64>,
        std_return: Option<f64>,
        min_return: Option<f64>,
        max_return: Option<f64>,
        success_rate: Option<f64>,
        mean_length: Option<f64>,
        first_t: f64,
        best: bool,
    }

    let mut entries: Vec<GroupEntry> = groups
        .into_values()
        .map(|episodes| {
            let first = *episodes
                .iter()
                .min_by(|a, b| cmp_episode_order(a, b))
                .unwrap();
            let rets: Vec<f64> = episodes.iter().filter_map(|r| r.ret_finite).collect();
            let lengths: Vec<BigInt> = episodes.iter().filter_map(|r| r.length.clone()).collect();
            GroupEntry {
                step: first.step,
                policy_version: first.policy_version.clone(),
                checkpoint: first.checkpoint.clone(),
                count: episodes.len(),
                mean_return: mean(&rets),
                std_return: population_std(&rets),
                min_return: rets.iter().copied().min_by(f64::total_cmp),
                max_return: rets.iter().copied().max_by(f64::total_cmp),
                success_rate: success_rate(&episodes),
                mean_length: mean_bigints(&lengths),
                first_t: first.t,
                best: false,
            }
        })
        .collect();

    // Sort by (nullable(step), nullable(policy_version), nullable(checkpoint)) where None < Some.
    entries.sort_by(|a, b| {
        a.step
            .cmp(&b.step)
            .then_with(|| a.policy_version.cmp(&b.policy_version))
            .then_with(|| a.checkpoint.cmp(&b.checkpoint))
    });

    if !entries.is_empty() {
        let mut best_idx = 0usize;
        for i in 1..entries.len() {
            let cur = &entries[i];
            let best = &entries[best_idx];
            let cur_is_none = cur.mean_return.is_none();
            let best_is_none = best.mean_return.is_none();
            let ord = cur_is_none
                .cmp(&best_is_none)
                .then_with(|| {
                    let c = -(cur.mean_return.unwrap_or(0.0));
                    let b = -(best.mean_return.unwrap_or(0.0));
                    c.total_cmp(&b)
                })
                .then_with(|| cur.first_t.total_cmp(&best.first_t));
            if ord == Ordering::Less {
                best_idx = i;
            }
        }
        entries[best_idx].best = true;
    }

    entries
        .into_iter()
        .map(|e| {
            let mut obj = Map::new();
            obj.insert(
                "checkpoint".into(),
                e.checkpoint.map(Value::String).unwrap_or(Value::Null),
            );
            obj.insert(
                "policy_version".into(),
                e.policy_version
                    .map(|v| Value::Number(v.to_json_number()))
                    .unwrap_or(Value::Null),
            );
            obj.insert(
                "step".into(),
                e.step
                    .map(|s| Value::Number(Number::from(s)))
                    .unwrap_or(Value::Null),
            );
            obj.insert("count".into(), Value::Number(Number::from(e.count)));
            obj.insert("mean_return".into(), opt_f64_value(e.mean_return));
            obj.insert("std_return".into(), opt_f64_value(e.std_return));
            obj.insert("min_return".into(), opt_f64_value(e.min_return));
            obj.insert("max_return".into(), opt_f64_value(e.max_return));
            obj.insert("success_rate".into(), opt_f64_value(e.success_rate));
            obj.insert("mean_length".into(), opt_f64_value(e.mean_length));
            obj.insert("first_t".into(), f64_value(e.first_t));
            obj.insert("best".into(), Value::Bool(e.best));
            Value::Object(obj)
        })
        .collect()
}

/// Breakdown aggregation matching `aggregates.py::breakdown`.
pub fn breakdown(rows: &[&EpisodeRow], kind: &str, last: usize) -> Map<String, Value> {
    let mut actors: HashMap<Option<String>, Vec<&EpisodeRow>> = HashMap::new();
    let mut envs: HashMap<Option<String>, Vec<&EpisodeRow>> = HashMap::new();
    for &row in rows {
        if row.kind == kind {
            actors.entry(row.actor.clone()).or_default().push(row);
            envs.entry(row.env.clone()).or_default().push(row);
        }
    }

    let mut actor_keys: Vec<Option<String>> = actors.keys().cloned().collect();
    actor_keys.sort_by(|a, b| cmp_natural_opt(a.as_deref(), b.as_deref()));

    let mut actor_result = Vec::with_capacity(actor_keys.len());
    for actor in actor_keys {
        let mut all_rows = actors.remove(&actor).unwrap();
        let total_count = all_rows.len();
        all_rows.sort_by(|a, b| cmp_episode_order(a, b));
        let start = total_count.saturating_sub(last);
        let window = &all_rows[start..];
        let rets: Vec<f64> = window.iter().filter_map(|r| r.ret_finite).collect();
        let lengths: Vec<BigInt> = window.iter().filter_map(|r| r.length.clone()).collect();
        let lags: Vec<BigInt> = window.iter().filter_map(|r| r.lag()).collect();
        let latest = *window.last().unwrap();

        let mut obj = Map::new();
        obj.insert(
            "actor".into(),
            actor.map(Value::String).unwrap_or(Value::Null),
        );
        obj.insert("count".into(), Value::Number(Number::from(total_count)));
        obj.insert("window".into(), Value::Number(Number::from(window.len())));
        obj.insert("mean_return".into(), opt_f64_value(mean(&rets)));
        obj.insert("p50_return".into(), opt_f64_value(percentile(&rets, 0.5)));
        obj.insert("last_return".into(), opt_f64_value(latest.ret_finite));
        obj.insert("mean_length".into(), opt_f64_value(mean_bigints(&lengths)));
        obj.insert("success_rate".into(), opt_f64_value(success_rate(window)));
        obj.insert("mean_lag".into(), opt_f64_value(mean_bigints(&lags)));
        obj.insert(
            "max_lag".into(),
            lags.iter()
                .max()
                .map(|v| Value::Number(v.to_json_number()))
                .unwrap_or(Value::Null),
        );
        obj.insert("last_t".into(), f64_value(latest.t));
        actor_result.push(Value::Object(obj));
    }

    let mut env_keys: Vec<Option<String>> = envs.keys().cloned().collect();
    env_keys.sort_by(|a, b| cmp_natural_opt(a.as_deref(), b.as_deref()));

    let mut env_result = Vec::with_capacity(env_keys.len());
    for env in env_keys {
        let env_rows = envs.remove(&env).unwrap();
        let rets: Vec<f64> = env_rows.iter().filter_map(|r| r.ret_finite).collect();
        let mut obj = Map::new();
        obj.insert("env".into(), env.map(Value::String).unwrap_or(Value::Null));
        obj.insert("count".into(), Value::Number(Number::from(env_rows.len())));
        obj.insert("mean_return".into(), opt_f64_value(mean(&rets)));
        obj.insert(
            "success_rate".into(),
            opt_f64_value(success_rate(&env_rows)),
        );
        env_result.push(Value::Object(obj));
    }

    let train_lags: Vec<BigInt> = rows
        .iter()
        .filter(|r| r.kind == "train")
        .filter_map(|r| r.lag())
        .collect();
    let mut counts = vec![0usize; 16];
    let mut over = 0usize;
    let mut negative = 0usize;
    let sixteen = BigInt::from_i64(16);
    for lag in &train_lags {
        if lag.is_negative() {
            negative += 1;
        } else if *lag >= sixteen {
            over += 1;
        } else if let Some(idx) = lag.to_i64() {
            counts[idx as usize] += 1;
        }
    }
    let mut lag_obj = Map::new();
    lag_obj.insert(
        "counts".into(),
        Value::Array(
            counts
                .into_iter()
                .map(|c| Value::Number(Number::from(c)))
                .collect(),
        ),
    );
    lag_obj.insert("over".into(), Value::Number(Number::from(over)));
    lag_obj.insert("negative".into(), Value::Number(Number::from(negative)));
    lag_obj.insert(
        "count".into(),
        Value::Number(Number::from(train_lags.len())),
    );
    lag_obj.insert(
        "p50".into(),
        opt_f64_value(percentile_bigints(&train_lags, 0.5)),
    );
    lag_obj.insert(
        "p95".into(),
        opt_f64_value(percentile_bigints(&train_lags, 0.95)),
    );
    lag_obj.insert(
        "max".into(),
        train_lags
            .iter()
            .max()
            .map(|v| Value::Number(v.to_json_number()))
            .unwrap_or(Value::Null),
    );

    let mut out = Map::new();
    out.insert("actors".into(), Value::Array(actor_result));
    out.insert("envs".into(), Value::Array(env_result));
    out.insert("lag".into(), Value::Object(lag_obj));
    out.insert("evals".into(), Value::Array(eval_groups(rows)));
    out
}

/// Collapse whitespace and truncate to `max_len` Unicode chars with `…`, matching `phase3.py::_collapse_preview`.
fn collapse_preview(text: &str, max_len: usize) -> String {
    let mut cleaned = String::new();
    let mut in_ws = false;
    for ch in text.trim().chars() {
        if ch.is_whitespace() {
            if !in_ws {
                cleaned.push(' ');
                in_ws = true;
            }
        } else {
            cleaned.push(ch);
            in_ws = false;
        }
    }
    if cleaned.chars().count() <= max_len {
        return cleaned;
    }
    let take = max_len.saturating_sub(1);
    let prefix: String = cleaned.chars().take(take).collect();
    format!("{}…", prefix.trim_end())
}

fn extract_openai_user_text(prompt: &str) -> Option<String> {
    let stripped = prompt.trim();
    if !(stripped.starts_with('[') || stripped.starts_with('{')) {
        return None;
    }
    let parsed: Value = serde_json::from_str(stripped).ok()?;
    let messages = match &parsed {
        Value::Object(map) => map.get("messages")?.as_array()?,
        Value::Array(arr) => arr,
        _ => return None,
    };
    let mut last_user: Option<String> = None;
    for item in messages {
        let obj = match item.as_object() {
            Some(o) => o,
            None => continue,
        };
        let role = obj
            .get("role")
            .and_then(|v| match v {
                Value::String(s) => Some(s.trim().to_ascii_lowercase()),
                _ => None,
            })
            .unwrap_or_default();
        if role != "user" {
            continue;
        }
        match obj.get("content") {
            Some(Value::String(s)) if !s.trim().is_empty() => {
                last_user = Some(s.clone());
            }
            Some(Value::Array(parts)) => {
                let texts: Vec<&str> = parts
                    .iter()
                    .filter_map(|p| p.as_object()?.get("text")?.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .collect();
                if !texts.is_empty() {
                    last_user = Some(texts.join("\n"));
                }
            }
            _ => {}
        }
    }
    last_user
}

fn extract_chat_template_user_text(prompt: &str) -> Option<String> {
    // 1. ChatML: `<|im_start|>user[ \t]*\n?([\s\S]*?)(?:<|im_end|>|$)`
    if let Some(m) = find_last_delimited(prompt, "<|im_start|>user", "<|im_end|>", true, false) {
        return Some(m);
    }
    // 2. Llama3: `<|start_header_id|>user<|end_header_id|>\s*([\s\S]*?)(?:<|eot_id|>|$)`
    if let Some(m) = find_last_delimited(
        prompt,
        "<|start_header_id|>user<|end_header_id|>",
        "<|eot_id|>",
        false,
        true,
    ) {
        return Some(m);
    }
    // 3. Gemma: `<start_of_turn>user[ \t]*\n?([\s\S]*?)(?:<end_of_turn>|$)`
    if let Some(m) =
        find_last_delimited(prompt, "<start_of_turn>user", "<end_of_turn>", true, false)
    {
        return Some(m);
    }
    None
}

fn find_last_delimited(
    prompt: &str,
    start_marker: &str,
    end_marker: &str,
    trim_horiz_and_opt_lf: bool,
    trim_leading_ws: bool,
) -> Option<String> {
    let mut pos = 0usize;
    let mut last_match: Option<String> = None;
    while let Some(rel) = prompt[pos..].find(start_marker) {
        let mut body_start = pos + rel + start_marker.len();
        if trim_horiz_and_opt_lf {
            let bytes = prompt.as_bytes();
            while body_start < bytes.len()
                && (bytes[body_start] == b' ' || bytes[body_start] == b'\t')
            {
                body_start += 1;
            }
            if body_start < bytes.len() && bytes[body_start] == b'\n' {
                body_start += 1;
            }
        } else if trim_leading_ws {
            let trimmed = prompt[body_start..].trim_start();
            body_start = prompt.len() - trimmed.len();
        }
        if let Some(end_rel) = prompt[body_start..].find(end_marker) {
            let body_end = body_start + end_rel;
            last_match = Some(prompt[body_start..body_end].to_owned());
            pos = body_end + end_marker.len();
        } else {
            last_match = Some(prompt[body_start..].to_owned());
            break;
        }
    }
    last_match
}

fn extract_role_transcript_user_text(prompt: &str) -> Option<String> {
    let normalized = prompt.replace("\r\n", "\n").replace('\r', "\n");
    let lines: Vec<&str> = normalized.split('\n').collect();
    if lines.len() < 3 {
        return None;
    }
    let first = lines[0].trim().to_ascii_lowercase();
    if !matches!(first.as_str(), "system" | "developer" | "user") {
        return None;
    }
    let mut boundaries: Vec<(usize, &str)> = Vec::new();
    let mut in_tools = false;
    let mut in_fence = false;
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower.contains("<tools>") {
            in_tools = true;
        }
        if lower.contains("</tools>") {
            in_tools = false;
            continue;
        }
        if in_tools {
            continue;
        }
        if matches!(
            trimmed,
            "system" | "developer" | "user" | "assistant" | "tool"
        ) {
            boundaries.push((idx, trimmed));
        }
    }
    if boundaries.len() < 2 {
        return None;
    }
    let mut last_user: Option<String> = None;
    for (i, &(line_idx, role)) in boundaries.iter().enumerate() {
        if role != "user" {
            continue;
        }
        let end_idx = if i + 1 < boundaries.len() {
            boundaries[i + 1].0
        } else {
            lines.len()
        };
        let body = lines[line_idx + 1..end_idx].join("\n");
        let trimmed = body.trim();
        if !trimmed.is_empty() {
            last_user = Some(trimmed.to_owned());
        }
    }
    last_user
}

fn strip_tools_blocks(prompt: &str) -> String {
    // Case-insensitive `<tools>...</tools>` removal (non-greedy).
    let lower = prompt.to_ascii_lowercase();
    let mut out = String::with_capacity(prompt.len());
    let mut pos = 0usize;
    while let Some(rel_start) = lower[pos..].find("<tools>") {
        let start = pos + rel_start;
        let search_from = start + "<tools>".len();
        if let Some(rel_end) = lower[search_from..].find("</tools>") {
            out.push_str(&prompt[pos..start]);
            pos = search_from + rel_end + "</tools>".len();
        } else {
            break;
        }
    }
    out.push_str(&prompt[pos..]);
    out
}

/// Exact port of `phase3.py::extract_prompt_preview`.
pub fn extract_prompt_preview(prompt: &str, max_len: usize) -> String {
    if prompt.is_empty() {
        return String::new();
    }
    let candidate = extract_openai_user_text(prompt)
        .or_else(|| extract_chat_template_user_text(prompt))
        .or_else(|| extract_role_transcript_user_text(prompt))
        .unwrap_or_else(|| strip_tools_blocks(prompt));
    collapse_preview(&candidate, max_len)
}

/// Compute completion group summary fields matching `phase3.py::completion_summary`.
pub fn completion_summary(
    record: &Map<String, Value>,
    id: &str,
    attempt: i64,
    rank: i64,
    replayed: bool,
) -> Map<String, Value> {
    let responses = record
        .get("responses")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let rewards: Vec<f64> = responses
        .iter()
        .filter_map(|r| r.get("reward")?.as_f64().filter(|v| v.is_finite()))
        .collect();
    let std = population_std(&rewards);
    let pass_vals: Vec<f64> = rewards
        .iter()
        .map(|&v| if v > 0.0 { 1.0 } else { 0.0 })
        .collect();
    let token_vals: Vec<BigInt> = responses
        .iter()
        .filter_map(|r| {
            r.get("tokens")?
                .as_number()
                .and_then(|n| BigInt::parse_json_int(n.as_str()))
        })
        .collect();
    let truncated = responses
        .iter()
        .filter(|r| r.get("truncated").and_then(Value::as_bool) == Some(true))
        .count();
    let full_prompt = record.get("prompt").and_then(Value::as_str).unwrap_or("");
    let prompt_trunc: String = full_prompt.chars().take(300).collect();

    let mut out = Map::new();
    out.insert("id".into(), Value::String(id.to_owned()));
    out.insert(
        "group".into(),
        record.get("group").cloned().unwrap_or(Value::Null),
    );
    out.insert(
        "step".into(),
        record.get("step").cloned().unwrap_or(Value::Null),
    );
    out.insert("t".into(), record.get("t").cloned().unwrap_or(Value::Null));
    out.insert("attempt".into(), Value::Number(Number::from(attempt)));
    out.insert("rank".into(), Value::Number(Number::from(rank)));
    out.insert("replayed".into(), Value::Bool(replayed));
    out.insert("prompt".into(), Value::String(prompt_trunc));
    out.insert(
        "prompt_preview".into(),
        Value::String(extract_prompt_preview(full_prompt, 240)),
    );
    out.insert("k".into(), Value::Number(Number::from(responses.len())));
    out.insert("mean_reward".into(), opt_f64_value(mean(&rewards)));
    out.insert("std_reward".into(), opt_f64_value(std));
    out.insert("pass_rate".into(), opt_f64_value(mean(&pass_vals)));
    out.insert(
        "zero_variance".into(),
        Value::Bool(std.is_some_and(|s| s < 1e-8)),
    );
    out.insert(
        "mean_tokens".into(),
        opt_f64_value(mean_bigints(&token_vals)),
    );
    out.insert("truncated".into(), Value::Number(Number::from(truncated)));
    out
}

/// Bucket distinct completion steps matching `phase3.py::completion_stats`.
pub fn completion_stats_buckets(
    by_step: &BTreeMap<i64, Vec<Map<String, Value>>>,
    points: usize,
) -> Vec<Value> {
    let steps: Vec<i64> = by_step.keys().copied().collect();
    let n = steps.len();
    let b = points.min(n);
    let mut buckets = Vec::with_capacity(b);
    for i in 0..b {
        let selected = &steps[i * n / b..(i + 1) * n / b];
        let mut groups: Vec<&Map<String, Value>> = Vec::new();
        for &s in selected {
            if let Some(gs) = by_step.get(&s) {
                for g in gs {
                    groups.push(g);
                }
            }
        }
        let mut responses: Vec<&Map<String, Value>> = Vec::new();
        for g in &groups {
            if let Some(Value::Array(stats)) = g.get("_stats") {
                for st in stats {
                    if let Some(obj) = st.as_object() {
                        responses.push(obj);
                    }
                }
            }
        }
        let mut component_set = std::collections::BTreeSet::<String>::new();
        for resp in &responses {
            if let Some(Value::Object(rw)) = resp.get("rewards") {
                for k in rw.keys() {
                    component_set.insert(k.clone());
                }
            }
        }
        let rewards: Vec<f64> = responses
            .iter()
            .filter_map(|r| r.get("reward")?.as_f64().filter(|v| v.is_finite()))
            .collect();
        let zv_vals: Vec<f64> = groups
            .iter()
            .map(|g| {
                if g.get("zero_variance").and_then(Value::as_bool) == Some(true) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let token_vals: Vec<BigInt> = responses
            .iter()
            .filter_map(|r| {
                r.get("tokens")?
                    .as_number()
                    .and_then(|n| BigInt::parse_json_int(n.as_str()))
            })
            .collect();
        let trunc_vals: Vec<f64> = responses
            .iter()
            .filter_map(|r| {
                r.get("truncated")?
                    .as_bool()
                    .map(|v| if v { 1.0 } else { 0.0 })
            })
            .collect();
        let mut components = Map::new();
        for comp in component_set {
            let comp_vals: Vec<f64> = responses
                .iter()
                .filter_map(|r| {
                    r.get("rewards")?
                        .as_object()?
                        .get(&comp)?
                        .as_f64()
                        .filter(|v| v.is_finite())
                })
                .collect();
            components.insert(comp, opt_f64_value(mean(&comp_vals)));
        }

        let mut obj = Map::new();
        obj.insert("step".into(), Value::Number(Number::from(selected[0])));
        obj.insert("groups".into(), Value::Number(Number::from(groups.len())));
        obj.insert("mean_reward".into(), opt_f64_value(mean(&rewards)));
        obj.insert("zero_variance_frac".into(), opt_f64_value(mean(&zv_vals)));
        obj.insert(
            "mean_tokens".into(),
            opt_f64_value(mean_bigints(&token_vals)),
        );
        obj.insert("truncated_frac".into(), opt_f64_value(mean(&trunc_vals)));
        obj.insert("components".into(), Value::Object(components));
        buckets.push(Value::Object(obj));
    }
    buckets
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mean_extreme_and_cancellation_residual() {
        assert_eq!(mean(&[f64::MAX, f64::MAX, f64::MAX]), Some(f64::MAX));
        let res = mean(&[f64::MAX, -f64::MAX, 3e-100]).unwrap();
        assert_eq!(res, 1e-100);
        assert_eq!(population_std(&[1e308, -1e308]), Some(1e308));
    }

    #[test]
    fn test_natural_sort_and_prompt_preview() {
        let mut items = vec![Some("actor 10"), None, Some("actor 2"), Some("actor 1")];
        items.sort_by(|a, b| cmp_natural_opt(*a, *b));
        assert_eq!(
            items,
            vec![Some("actor 1"), Some("actor 2"), Some("actor 10"), None]
        );

        let qwen = "system\nReasoning effort is set to xhigh.\n<tools>\n{\"a\":1}\n</tools>\nuser\nProve p^2 - 1 is divisible by 24.\nassistant\n<think>\n";
        assert_eq!(
            extract_prompt_preview(qwen, 240),
            "Prove p^2 - 1 is divisible by 24."
        );
        let openai =
            r#"[{"role":"system","content":"sys"},{"role":"user","content":"Fix Queue.pop()."}]"#;
        assert_eq!(extract_prompt_preview(openai, 240), "Fix Queue.pop().");
    }
}
