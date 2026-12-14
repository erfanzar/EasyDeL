// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Numerically stable histogram, episode, and completion aggregation math.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde_json::{json, Map, Number, Value};

use crate::bigint::BigInt;

/// Exact floating-point summation matching Python's `math.fsum` (Shewchuk algorithm).
pub fn fsum<I: IntoIterator<Item = f64>>(iter: I) -> f64 {
    let mut partials: Vec<f64> = Vec::new();
    for mut x in iter {
        if !x.is_finite() {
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
            let lo = y - (hi - x);
            if lo != 0.0 {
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

/// Overflow-safe finite mean (`aggregates.py::mean`).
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
    let norm = fsum(values.iter().map(|&v| v / scale)) / (values.len() as f64);
    let res = if norm == 0.0 {
        fsum(values.iter().copied()) / (values.len() as f64)
    } else {
        scale * norm
    };
    res.is_finite().then_some(res)
}

fn bigints_to_floats(values: &[BigInt]) -> Option<Vec<f64>> {
    (!values.is_empty()).then(|| values.iter().map(BigInt::to_finite_f64).collect())?
}

pub fn mean_bigints(values: &[BigInt]) -> Option<f64> {
    mean(&bigints_to_floats(values)?)
}

fn percentile_sorted(ordered: &[f64], q: f64) -> Option<f64> {
    if ordered.is_empty() {
        return None;
    }
    let pos = ((ordered.len() - 1) as f64) * q;
    let lo = pos.floor() as usize;
    let frac = pos - (lo as f64);
    let (l, r) = (ordered[lo], ordered[(lo + 1).min(ordered.len() - 1)]);
    let scale = l.abs().max(r.abs());
    if !scale.is_finite() {
        return None;
    }
    if scale == 0.0 {
        return Some(0.0);
    }
    let res = scale * fsum([l / scale * (1.0 - frac), r / scale * frac]);
    res.is_finite().then_some(res)
}

pub fn percentile(values: &[f64], q: f64) -> Option<f64> {
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    percentile_sorted(&ordered, q)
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
    let norm: Vec<f64> = values.iter().map(|&v| v / scale).collect();
    let avg = mean(&norm)?;
    let sq: Vec<f64> = norm.iter().map(|&v| (v - avg).powi(2)).collect();
    let res = scale * mean(&sq)?.sqrt();
    res.is_finite().then_some(res)
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum NaturalPart<'a> {
    Text(&'a str),
    Number(BigInt),
}

pub fn cmp_natural_opt(a: Option<&str>, b: Option<&str>) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Greater,
        (Some(_), None) => Ordering::Less,
        (Some(sa), Some(sb)) => natural_parts(sa)
            .cmp(&natural_parts(sb))
            .then_with(|| sa.cmp(sb)),
    }
}

fn natural_parts(s: &str) -> Vec<NaturalPart<'_>> {
    let mut parts = Vec::new();
    let mut chars = s.char_indices().peekable();
    let mut text_start = 0usize;
    while let Some(&(idx, ch)) = chars.peek() {
        if ch.is_ascii_digit() {
            parts.push(NaturalPart::Text(&s[text_start..idx]));
            while chars.peek().is_some_and(|&(_, c)| c.is_ascii_digit()) {
                chars.next();
            }
            let num_end = chars.peek().map_or(s.len(), |&(i, _)| i);
            parts.push(NaturalPart::Number(
                BigInt::parse_json_int(&s[idx..num_end]).unwrap_or_else(BigInt::zero),
            ));
            text_start = num_end;
        } else {
            chars.next();
        }
    }
    parts.push(NaturalPart::Text(&s[text_start..]));
    parts
}

pub fn opt_f64_value(v: Option<f64>) -> Value {
    v.filter(|x| x.is_finite())
        .and_then(Number::from_f64)
        .map_or(Value::Null, Value::Number)
}

pub fn f64_value(v: f64) -> Value {
    Number::from_f64(v).map_or(Value::Null, Value::Number)
}

pub fn round_3(x: f64) -> f64 {
    (x * 1000.0).round_ties_even() / 1000.0
}

pub fn resolve_axis(
    step: Option<i64>,
    t: f64,
    axes: &Map<String, Value>,
    x: &str,
) -> Option<AxisValue> {
    match x {
        "step" => step.map(AxisValue::Int),
        "time" => Some(AxisValue::Float(t)),
        _ => axes.get(x).and_then(Value::as_f64).map(AxisValue::Float),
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
    pub meta: [Value; 8], // n, under, over, nonfinite, min, max, mean, std
}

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
    let grid: Vec<f64> = (0..=bins)
        .map(|i| {
            let frac = (i as f64) / (bins as f64);
            fsum([lo * (1.0 - frac), hi * frac])
        })
        .collect();

    let result = columns
        .iter()
        .map(|row| {
            let mut counts = vec![0.0f64; bins];
            for (idx, &count) in row.counts.iter().enumerate() {
                if count == 0.0 {
                    continue;
                }
                let (left, right) = (row.edges[idx], row.edges[idx + 1]);
                let scale = left.abs().max(right.abs()).max(1.0);
                let width = right / scale - left / scale;
                let start = grid.partition_point(|&g| g <= left).saturating_sub(1);
                let stop = bins.min(grid.partition_point(|&g| g < right));
                for i in start..stop {
                    let overlap = right.min(grid[i + 1]) / scale - left.max(grid[i]) / scale;
                    if overlap > 0.0 {
                        counts[i] += count * (overlap / width);
                    }
                }
            }
            json!({
                "step": row.step, "attempt": row.attempt,
                "n": row.meta[0], "under": row.meta[1], "over": row.meta[2], "nonfinite": row.meta[3],
                "min": row.meta[4], "max": row.meta[5], "mean": row.meta[6], "std": row.meta[7],
                "x": row.display_x.to_json(),
                "counts": counts.into_iter().map(f64_value).collect::<Vec<_>>(),
            })
        })
        .collect();
    (grid, result)
}

#[derive(Debug, Clone)]
pub struct EpisodeRow {
    pub t: f64,
    pub step: Option<i64>,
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
        Some(
            self.learner_version
                .as_ref()?
                .sub(self.policy_version.as_ref()?),
        )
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
        let (ret_finite, ret_is_str) = match obj.get("ret") {
            Some(Value::Number(n)) => (n.as_f64().filter(|v| v.is_finite()), false),
            Some(Value::String(_)) => (None, true),
            _ => (None, false),
        };
        let parse_bi = |f: &str| {
            obj.get(f)
                .and_then(Value::as_number)
                .and_then(|n| BigInt::parse_json_int(n.as_str()))
        };
        let opt_str = |f: &str| obj.get(f).and_then(Value::as_str).map(str::to_owned);
        Some(Self {
            t: obj.get("t")?.as_f64()?,
            step: obj.get("step").and_then(Value::as_i64),
            ret_finite,
            ret_is_str,
            length: parse_bi("length"),
            success: obj.get("success").and_then(Value::as_bool),
            kind: opt_str("kind")?,
            actor: opt_str("actor"),
            env: opt_str("env"),
            policy_version: parse_bi("policy_version"),
            learner_version: parse_bi("learner_version"),
            checkpoint: opt_str("checkpoint"),
            x: obj
                .get("x")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default(),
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
    a.t.total_cmp(&b.t).then_with(|| {
        (a.attempt, a.seq, a.line, &a.writer, a.rank)
            .cmp(&(b.attempt, b.seq, b.line, &b.writer, b.rank))
    })
}

fn success_rate(rows: &[&EpisodeRow]) -> Option<f64> {
    let vals: Vec<f64> = rows
        .iter()
        .filter_map(|r| r.success.map(|b| f64::from(u8::from(b))))
        .collect();
    mean(&vals)
}

fn quantiles_from_floats(mut vals: Vec<f64>) -> [Value; 5] {
    vals.sort_by(f64::total_cmp);
    [0.05, 0.25, 0.50, 0.75, 0.95].map(|q| opt_f64_value(percentile_sorted(&vals, q)))
}

fn opt_bi_json(v: Option<&BigInt>) -> Value {
    v.map_or(Value::Null, |b| Value::Number(b.to_json_number()))
}

pub fn curve_buckets(rows: &[&EpisodeRow], metric: &str, x: &str, points: usize) -> Vec<Value> {
    let mut ordered: Vec<(AxisValue, &EpisodeRow)> = rows
        .iter()
        .filter_map(|&r| resolve_axis(r.step, r.t, &r.x, x).map(|ax| (ax, r)))
        .collect();
    ordered.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| cmp_episode_order(a.1, b.1)));
    let n = ordered.len();
    let b = points.min(n);
    (0..b)
        .map(|i| {
            let sel = &ordered[i * n / b..(i + 1) * n / b];
            let recs: Vec<&EpisodeRow> = sel.iter().map(|&(_, r)| r).collect();
            let xs_f: Vec<f64> = sel.iter().map(|&(ax, _)| ax.as_f64()).collect();
            let x_min = sel.iter().map(|&(ax, _)| ax).min().unwrap();
            let x_max = sel.iter().map(|&(ax, _)| ax).max().unwrap();
            let (m_mean, m_min, m_max, qs) = if metric == "return" {
                let vals: Vec<f64> = recs.iter().filter_map(|r| r.ret_finite).collect();
                let mn = vals.iter().copied().min_by(f64::total_cmp);
                let mx = vals.iter().copied().max_by(f64::total_cmp);
                let avg = mean(&vals);
                (
                    opt_f64_value(avg),
                    opt_f64_value(mn),
                    opt_f64_value(mx),
                    quantiles_from_floats(vals),
                )
            } else {
                let vals: Vec<BigInt> = recs.iter().filter_map(|r| r.length.clone()).collect();
                let (mn, mx) = (
                    opt_bi_json(vals.iter().min()),
                    opt_bi_json(vals.iter().max()),
                );
                let (avg, qs) = match bigints_to_floats(&vals) {
                    Some(flts) => (opt_f64_value(mean(&flts)), quantiles_from_floats(flts)),
                    None => (Value::Null, std::array::from_fn(|_| Value::Null)),
                };
                (avg, mn, mx, qs)
            };
            json!({
                "x": opt_f64_value(mean(&xs_f)), "x_min": x_min.to_json(), "x_max": x_max.to_json(),
                "count": recs.len(), "mean": m_mean, "min": m_min, "max": m_max,
                "p5": qs[0], "p25": qs[1], "p50": qs[2], "p75": qs[3], "p95": qs[4],
                "success_rate": opt_f64_value(success_rate(&recs)),
            })
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum EvalGroupKey {
    Checkpoint(String),
    PolicyVersion(BigInt),
    Step(Option<i64>),
}

pub fn eval_groups(rows: &[&EpisodeRow]) -> Vec<Value> {
    let mut groups: HashMap<EvalGroupKey, Vec<&EpisodeRow>> = HashMap::new();
    for &row in rows.iter().filter(|r| r.kind == "eval") {
        let key = if let Some(ref ckpt) = row.checkpoint {
            EvalGroupKey::Checkpoint(ckpt.clone())
        } else if let Some(ref pv) = row.policy_version {
            EvalGroupKey::PolicyVersion(pv.clone())
        } else {
            EvalGroupKey::Step(row.step)
        };
        groups.entry(key).or_default().push(row);
    }

    let mut entries: Vec<_> = groups
        .into_values()
        .map(|eps| {
            let first = *eps.iter().min_by(|a, b| cmp_episode_order(a, b)).unwrap();
            let rets: Vec<f64> = eps.iter().filter_map(|r| r.ret_finite).collect();
            let lens: Vec<BigInt> = eps.iter().filter_map(|r| r.length.clone()).collect();
            let mean_ret = mean(&rets);
            let obj = json!({
                "checkpoint": first.checkpoint,
                "policy_version": opt_bi_json(first.policy_version.as_ref()),
                "step": first.step, "count": eps.len(),
                "mean_return": opt_f64_value(mean_ret),
                "std_return": opt_f64_value(population_std(&rets)),
                "min_return": opt_f64_value(rets.iter().copied().min_by(f64::total_cmp)),
                "max_return": opt_f64_value(rets.iter().copied().max_by(f64::total_cmp)),
                "success_rate": opt_f64_value(success_rate(&eps)),
                "mean_length": opt_f64_value(mean_bigints(&lens)),
                "first_t": f64_value(first.t), "best": false,
            });
            (
                (
                    first.step,
                    first.policy_version.clone(),
                    first.checkpoint.clone(),
                ),
                mean_ret,
                first.t,
                obj,
            )
        })
        .collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    if let Some((best_idx, _)) = entries.iter().enumerate().min_by(|(_, a), (_, b)| {
        a.1.is_none()
            .cmp(&b.1.is_none())
            .then_with(|| (-a.1.unwrap_or(0.0)).total_cmp(&(-b.1.unwrap_or(0.0))))
            .then_with(|| a.2.total_cmp(&b.2))
    }) {
        entries[best_idx].3["best"] = Value::Bool(true);
    }
    entries.into_iter().map(|(_, _, _, v)| v).collect()
}

pub fn breakdown(rows: &[&EpisodeRow], kind: &str, last: usize) -> Map<String, Value> {
    let mut actors: HashMap<Option<String>, Vec<&EpisodeRow>> = HashMap::new();
    let mut envs: HashMap<Option<String>, Vec<&EpisodeRow>> = HashMap::new();
    for &row in rows.iter().filter(|r| r.kind == kind) {
        actors.entry(row.actor.clone()).or_default().push(row);
        envs.entry(row.env.clone()).or_default().push(row);
    }

    let mut actor_keys: Vec<Option<String>> = actors.keys().cloned().collect();
    actor_keys.sort_by(|a, b| cmp_natural_opt(a.as_deref(), b.as_deref()));
    let actor_result: Vec<Value> = actor_keys
        .into_iter()
        .map(|actor| {
            let mut all_rows = actors.remove(&actor).unwrap();
            let total_count = all_rows.len();
            all_rows.sort_by(|a, b| cmp_episode_order(a, b));
            let window = &all_rows[total_count.saturating_sub(last)..];
            let rets: Vec<f64> = window.iter().filter_map(|r| r.ret_finite).collect();
            let lens: Vec<BigInt> = window.iter().filter_map(|r| r.length.clone()).collect();
            let lags: Vec<BigInt> = window.iter().filter_map(|r| r.lag()).collect();
            let latest = *window.last().unwrap();
            json!({
                "actor": actor, "count": total_count, "window": window.len(),
                "mean_return": opt_f64_value(mean(&rets)),
                "p50_return": opt_f64_value(percentile(&rets, 0.5)),
                "last_return": opt_f64_value(latest.ret_finite),
                "mean_length": opt_f64_value(mean_bigints(&lens)),
                "success_rate": opt_f64_value(success_rate(window)),
                "mean_lag": opt_f64_value(mean_bigints(&lags)),
                "max_lag": opt_bi_json(lags.iter().max()),
                "last_t": f64_value(latest.t),
            })
        })
        .collect();

    let mut env_keys: Vec<Option<String>> = envs.keys().cloned().collect();
    env_keys.sort_by(|a, b| cmp_natural_opt(a.as_deref(), b.as_deref()));
    let env_result: Vec<Value> = env_keys
        .into_iter()
        .map(|env| {
            let env_rows = envs.remove(&env).unwrap();
            let rets: Vec<f64> = env_rows.iter().filter_map(|r| r.ret_finite).collect();
            json!({
                "env": env, "count": env_rows.len(),
                "mean_return": opt_f64_value(mean(&rets)),
                "success_rate": opt_f64_value(success_rate(&env_rows)),
            })
        })
        .collect();

    let train_lags: Vec<BigInt> = rows
        .iter()
        .filter(|r| r.kind == "train")
        .filter_map(|r| r.lag())
        .collect();
    let mut counts = [0usize; 16];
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
    let lag_floats = bigints_to_floats(&train_lags).map(|mut v| {
        v.sort_by(f64::total_cmp);
        v
    });
    match json!({
        "actors": actor_result, "envs": env_result, "evals": eval_groups(rows),
        "lag": {
            "counts": counts, "over": over, "negative": negative, "count": train_lags.len(),
            "p50": opt_f64_value(lag_floats.as_deref().and_then(|v| percentile_sorted(v, 0.5))),
            "p95": opt_f64_value(lag_floats.as_deref().and_then(|v| percentile_sorted(v, 0.95))),
            "max": opt_bi_json(train_lags.iter().max()),
        },
    }) {
        Value::Object(m) => m,
        _ => Map::new(),
    }
}

fn collapse_preview(text: &str, max_len: usize) -> String {
    let mut cleaned = String::with_capacity(text.len().min(max_len * 4));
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
    let prefix: String = cleaned.chars().take(max_len.saturating_sub(1)).collect();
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
    let mut last_user = None;
    for obj in messages.iter().filter_map(Value::as_object) {
        if !obj
            .get("role")
            .and_then(Value::as_str)
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("user"))
        {
            continue;
        }
        match obj.get("content") {
            Some(Value::String(s)) if !s.trim().is_empty() => last_user = Some(s.clone()),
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

fn find_last_delimited(
    prompt: &str,
    start_m: &str,
    end_m: &str,
    trim_horiz_lf: bool,
    trim_ws: bool,
) -> Option<String> {
    let mut pos = 0usize;
    let mut last = None;
    let bytes = prompt.as_bytes();
    while let Some(rel) = prompt[pos..].find(start_m) {
        let mut s = pos + rel + start_m.len();
        if trim_horiz_lf {
            while s < bytes.len() && matches!(bytes[s], b' ' | b'\t') {
                s += 1;
            }
            if bytes.get(s) == Some(&b'\n') {
                s += 1;
            }
        } else if trim_ws {
            s = prompt.len() - prompt[s..].trim_start().len();
        }
        if let Some(end_rel) = prompt[s..].find(end_m) {
            last = Some(prompt[s..s + end_rel].to_owned());
            pos = s + end_rel + end_m.len();
        } else {
            last = Some(prompt[s..].to_owned());
            break;
        }
    }
    last
}

fn extract_chat_template_user_text(prompt: &str) -> Option<String> {
    [
        ("<|im_start|>user", "<|im_end|>", true, false),
        (
            "<|start_header_id|>user<|end_header_id|>",
            "<|eot_id|>",
            false,
            true,
        ),
        ("<start_of_turn>user", "<end_of_turn>", true, false),
    ]
    .into_iter()
    .find_map(|(s, e, h, w)| find_last_delimited(prompt, s, e, h, w))
}

fn extract_role_transcript_user_text(prompt: &str) -> Option<String> {
    let normalized = prompt.replace("\r\n", "\n").replace('\r', "\n");
    let lines: Vec<&str> = normalized.split('\n').collect();
    if lines.len() < 3
        || !matches!(
            lines[0].trim().to_ascii_lowercase().as_str(),
            "system" | "developer" | "user"
        )
    {
        return None;
    }
    let mut boundaries = Vec::new();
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
        if !in_tools
            && matches!(
                trimmed,
                "system" | "developer" | "user" | "assistant" | "tool"
            )
        {
            boundaries.push((idx, trimmed));
        }
    }
    if boundaries.len() < 2 {
        return None;
    }
    let mut last_user = None;
    for (i, &(line_idx, role)) in boundaries.iter().enumerate() {
        if role == "user" {
            let end_idx = boundaries.get(i + 1).map_or(lines.len(), |b| b.0);
            let body = lines[line_idx + 1..end_idx].join("\n");
            let trimmed = body.trim();
            if !trimmed.is_empty() {
                last_user = Some(trimmed.to_owned());
            }
        }
    }
    last_user
}

fn strip_tools_blocks(prompt: &str) -> String {
    let lower = prompt.to_ascii_lowercase();
    let mut out = String::with_capacity(prompt.len());
    let mut pos = 0usize;
    while let Some(rel_start) = lower[pos..].find("<tools>") {
        let start = pos + rel_start;
        let search_from = start + "<tools>".len();
        let Some(rel_end) = lower[search_from..].find("</tools>") else {
            break;
        };
        out.push_str(&prompt[pos..start]);
        pos = search_from + rel_end + "</tools>".len();
    }
    out.push_str(&prompt[pos..]);
    out
}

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

fn extract_response_stats<'a, I>(responses: I) -> (Vec<f64>, Vec<BigInt>, usize, Vec<f64>)
where
    I: IntoIterator<Item = &'a Map<String, Value>>,
{
    let mut rewards = Vec::new();
    let mut tokens = Vec::new();
    let mut trunc_count = 0usize;
    let mut trunc_vals = Vec::new();
    for r in responses {
        if let Some(v) = r
            .get("reward")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
        {
            rewards.push(v);
        }
        if let Some(bi) = r
            .get("tokens")
            .and_then(Value::as_number)
            .and_then(|n| BigInt::parse_json_int(n.as_str()))
        {
            tokens.push(bi);
        }
        if let Some(b) = r.get("truncated").and_then(Value::as_bool) {
            trunc_count += usize::from(b);
            trunc_vals.push(f64::from(u8::from(b)));
        }
    }
    (rewards, tokens, trunc_count, trunc_vals)
}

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
        .map_or(&[][..], Vec::as_slice);
    let (rewards, token_vals, truncated, _) =
        extract_response_stats(responses.iter().filter_map(Value::as_object));
    let std = population_std(&rewards);
    let pass_vals: Vec<f64> = rewards
        .iter()
        .map(|&v| f64::from(u8::from(v > 0.0)))
        .collect();
    let full_prompt = record.get("prompt").and_then(Value::as_str).unwrap_or("");
    let f = |k: &str| record.get(k).cloned().unwrap_or(Value::Null);
    match json!({
        "id": id, "group": f("group"), "step": f("step"), "t": f("t"),
        "attempt": attempt, "rank": rank, "replayed": replayed,
        "prompt": full_prompt.chars().take(300).collect::<String>(),
        "prompt_preview": extract_prompt_preview(full_prompt, 240),
        "k": responses.len(), "mean_reward": opt_f64_value(mean(&rewards)),
        "std_reward": opt_f64_value(std), "pass_rate": opt_f64_value(mean(&pass_vals)),
        "zero_variance": std.is_some_and(|s| s < 1e-8),
        "mean_tokens": opt_f64_value(mean_bigints(&token_vals)), "truncated": truncated,
    }) {
        Value::Object(m) => m,
        _ => Map::new(),
    }
}

pub fn completion_stats_buckets(
    by_step: &BTreeMap<i64, Vec<Map<String, Value>>>,
    points: usize,
) -> Vec<Value> {
    let steps: Vec<i64> = by_step.keys().copied().collect();
    let n = steps.len();
    let b = points.min(n);
    (0..b)
        .map(|i| {
            let selected = &steps[i * n / b..(i + 1) * n / b];
            let groups: Vec<&Map<String, Value>> = selected
                .iter()
                .filter_map(|s| by_step.get(s))
                .flatten()
                .collect();
            let responses: Vec<&Map<String, Value>> = groups
                .iter()
                .filter_map(|g| g.get("_stats")?.as_array())
                .flatten()
                .filter_map(Value::as_object)
                .collect();
            let (rewards, token_vals, _, trunc_vals) =
                extract_response_stats(responses.iter().copied());
            let zv_vals: Vec<f64> = groups
                .iter()
                .map(|g| {
                    f64::from(u8::from(
                        g.get("zero_variance").and_then(Value::as_bool) == Some(true),
                    ))
                })
                .collect();
            let comp_set: BTreeSet<&str> = responses
                .iter()
                .filter_map(|r| r.get("rewards")?.as_object())
                .flat_map(|rw| rw.keys().map(String::as_str))
                .collect();
            let components: Map<String, Value> = comp_set
                .into_iter()
                .map(|comp| {
                    let vals: Vec<f64> = responses
                        .iter()
                        .filter_map(|r| {
                            r.get("rewards")?
                                .as_object()?
                                .get(comp)?
                                .as_f64()
                                .filter(|v| v.is_finite())
                        })
                        .collect();
                    (comp.to_owned(), opt_f64_value(mean(&vals)))
                })
                .collect();
            json!({
                "step": selected[0], "groups": groups.len(),
                "mean_reward": opt_f64_value(mean(&rewards)),
                "zero_variance_frac": opt_f64_value(mean(&zv_vals)),
                "mean_tokens": opt_f64_value(mean_bigints(&token_vals)),
                "truncated_frac": opt_f64_value(mean(&trunc_vals)),
                "components": components,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mean_extreme_and_cancellation_residual() {
        assert_eq!(mean(&[f64::MAX, f64::MAX, f64::MAX]), Some(f64::MAX));
        assert_eq!(mean(&[f64::MAX, -f64::MAX, 3e-100]).unwrap(), 1e-100);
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
