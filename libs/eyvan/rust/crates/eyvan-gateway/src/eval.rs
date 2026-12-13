// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Stdin/stdout differential parity evaluator (`eyvan-gateway --eval-router-stdin`).
//!
//! Allows Python differential tests to feed thousands of randomized OpenAI/Anthropic
//! payloads, prefix-index sessions, replica candidate sets, and SSRF test vectors
//! through the compiled Rust binary in a single process invocation and assert exact
//! bitwise/floating parity with `eyvan/domain/inference_router.py`.

use std::collections::HashMap;
use std::io::{self, Read, Write};

use serde::Deserialize;
use serde_json::{json, Value};

use crate::router::{
    compute_prefix_chunk_hashes, extract_canonical_prefix, rank_replicas, PrefixLocalityIndex,
    ReplicaRoutingCandidate, RouterScoringWeights, MAX_PREFIX_CHUNKS,
};
use crate::ssrf::validate_and_pin_endpoint;

#[derive(Debug, Deserialize)]
struct BatchArgs {
    items: Vec<Value>,
}

#[derive(Debug, Deserialize)]
struct ExtractCanonicalPrefixArgs {
    payload: Value,
}

#[derive(Debug, Deserialize)]
struct ComputePrefixChunkHashesArgs {
    text: String,
    #[serde(default = "default_chunk_chars")]
    chunk_chars: usize,
    #[serde(default = "default_max_chunks")]
    max_chunks: usize,
}

#[derive(Debug, Deserialize)]
struct RankReplicasArgs {
    candidates: Vec<ReplicaRoutingCandidate>,
    #[serde(default)]
    prefix_hits: Option<HashMap<String, f64>>,
    #[serde(default)]
    weights: Option<RouterScoringWeights>,
    #[serde(default)]
    tie_break_seed: i64,
}

#[derive(Debug, Deserialize)]
struct PrefixIndexSessionArgs {
    #[serde(default = "default_ttl_s")]
    ttl_s: f64,
    #[serde(default = "default_max_entries")]
    max_entries: usize,
    actions: Vec<Value>,
}

#[derive(Debug, Deserialize)]
struct ValidateSsrfArgs {
    endpoint_url: String,
    #[serde(default)]
    pinned_cell_ip: Option<String>,
    #[serde(default)]
    allow_loopback: bool,
}

#[derive(Debug, Deserialize)]
struct RecordRouteArgs {
    hashes_hex: Vec<String>,
    replica_id: String,
    now: f64,
}

#[derive(Debug, Deserialize)]
struct MatchFractionsArgs {
    hashes_hex: Vec<String>,
    eligible_replicas: Vec<String>,
    now: f64,
}

#[derive(Debug, Deserialize)]
struct ReplicaIdArgs {
    replica_id: String,
}

const fn default_chunk_chars() -> usize {
    256
}

const fn default_max_chunks() -> usize {
    MAX_PREFIX_CHUNKS
}

const fn default_ttl_s() -> f64 {
    300.0
}

const fn default_max_entries() -> usize {
    50_000
}

fn encode_hex_8(bytes: &[u8; 8]) -> String {
    let mut out = String::with_capacity(16);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn decode_hex_8(s: &str) -> Result<[u8; 8], String> {
    if s.len() != 16 {
        return Err(format!("expected 16 hex chars, got {}", s.len()));
    }
    let mut out = [0u8; 8];
    for (idx, slot) in out.iter_mut().enumerate() {
        let byte = u8::from_str_radix(&s[idx * 2..idx * 2 + 2], 16)
            .map_err(|e| format!("invalid hex byte: {e}"))?;
        *slot = byte;
    }
    Ok(out)
}

fn eval_prefix_action(index: &mut PrefixLocalityIndex, raw: Value) -> Result<Value, String> {
    let action = raw
        .get("action")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing string field `action`".to_string())?
        .to_string();
    match action.as_str() {
        "record_route" => {
            let args: RecordRouteArgs =
                serde_json::from_value(raw).map_err(|e| format!("invalid record_route: {e}"))?;
            let hashes: Vec<[u8; 8]> = args
                .hashes_hex
                .iter()
                .map(|h| decode_hex_8(h))
                .collect::<Result<Vec<_>, _>>()?;
            index.record_route(&hashes, &args.replica_id, args.now);
            Ok(json!({ "len": index.len() }))
        }
        "match_fractions" => {
            let args: MatchFractionsArgs =
                serde_json::from_value(raw).map_err(|e| format!("invalid match_fractions: {e}"))?;
            let hashes: Vec<[u8; 8]> = args
                .hashes_hex
                .iter()
                .map(|h| decode_hex_8(h))
                .collect::<Result<Vec<_>, _>>()?;
            let fractions = index.match_fractions(&hashes, &args.eligible_replicas, args.now);
            Ok(json!({ "fractions": fractions }))
        }
        "invalidate_replica" => {
            let args: ReplicaIdArgs = serde_json::from_value(raw)
                .map_err(|e| format!("invalid invalidate_replica: {e}"))?;
            let removed = index.invalidate_replica(&args.replica_id);
            Ok(json!({ "removed": removed, "len": index.len() }))
        }
        "replica_cached_chunks" => {
            let args: ReplicaIdArgs = serde_json::from_value(raw)
                .map_err(|e| format!("invalid replica_cached_chunks: {e}"))?;
            let count = index.replica_cached_chunks(&args.replica_id);
            Ok(json!({ "count": count }))
        }
        "len" => Ok(json!({ "len": index.len() })),
        other => Err(format!("unknown prefix index action `{other}`")),
    }
}

/// Dispatch one evaluator command from parsed JSON without internally-tagged serde
/// buffering, so workspace-unified `serde_json/arbitrary_precision` keeps `f64`
/// deserialization exact.
fn eval_value(raw: Value) -> Result<Value, String> {
    let op = raw
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing string field `op`".to_string())?
        .to_string();
    match op.as_str() {
        "batch" => {
            let args: BatchArgs =
                serde_json::from_value(raw).map_err(|e| format!("invalid batch: {e}"))?;
            let mut results = Vec::with_capacity(args.items.len());
            for item in args.items {
                results.push(eval_value(item)?);
            }
            Ok(json!({ "results": results }))
        }
        "extract_canonical_prefix" => {
            let args: ExtractCanonicalPrefixArgs = serde_json::from_value(raw)
                .map_err(|e| format!("invalid extract_canonical_prefix: {e}"))?;
            let prefix = extract_canonical_prefix(&args.payload);
            Ok(json!({ "prefix": prefix }))
        }
        "compute_prefix_chunk_hashes" => {
            let args: ComputePrefixChunkHashesArgs = serde_json::from_value(raw)
                .map_err(|e| format!("invalid compute_prefix_chunk_hashes: {e}"))?;
            let hashes = compute_prefix_chunk_hashes(&args.text, args.chunk_chars, args.max_chunks);
            let hashes_hex: Vec<String> = hashes.iter().map(encode_hex_8).collect();
            Ok(json!({ "hashes_hex": hashes_hex }))
        }
        "rank_replicas" => {
            let args: RankReplicasArgs =
                serde_json::from_value(raw).map_err(|e| format!("invalid rank_replicas: {e}"))?;
            let ranked = rank_replicas(
                &args.candidates,
                args.prefix_hits.as_ref(),
                args.weights,
                args.tie_break_seed,
            );
            Ok(json!({ "ranked": ranked }))
        }
        "prefix_index_session" => {
            let args: PrefixIndexSessionArgs = serde_json::from_value(raw)
                .map_err(|e| format!("invalid prefix_index_session: {e}"))?;
            let mut index = PrefixLocalityIndex::new(args.ttl_s, args.max_entries);
            let mut results = Vec::with_capacity(args.actions.len());
            for act in args.actions {
                results.push(eval_prefix_action(&mut index, act)?);
            }
            Ok(json!({ "results": results }))
        }
        "validate_ssrf" => {
            let args: ValidateSsrfArgs =
                serde_json::from_value(raw).map_err(|e| format!("invalid validate_ssrf: {e}"))?;
            match validate_and_pin_endpoint(
                &args.endpoint_url,
                args.pinned_cell_ip.as_deref(),
                args.allow_loopback,
            ) {
                Ok(endpoint) => Ok(json!({ "ok": true, "endpoint": endpoint })),
                Err(error) => Ok(json!({ "ok": false, "error": error })),
            }
        }
        other => Err(format!("unknown eval op `{other}`")),
    }
}

/// Read JSON command(s) from stdin, evaluate them, and emit JSON to stdout.
pub fn run_eval_stdin() -> Result<(), Box<dyn std::error::Error>> {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let cmd: Value = serde_json::from_str(&input)?;
    let out = eval_value(cmd).map_err(io::Error::other)?;
    let mut stdout = io::stdout().lock();
    serde_json::to_writer(&mut stdout, &out)?;
    stdout.write_all(b"\n")?;
    stdout.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_handles_float_fields_under_workspace_serde_features() {
        let input = json!({
            "op": "batch",
            "items": [
                {
                    "op": "rank_replicas",
                    "candidates": [
                        {
                            "replica_id": "r-1",
                            "endpoint_url": "http://198.51.100.10:8001",
                            "is_preemption_warn": false,
                            "running_requests": 1,
                            "waiting_requests": 0,
                            "router_inflight": 1,
                            "capacity_seqs": 16,
                            "kv_cache_utilization": 0.25,
                            "ttft_ms_ewma": 42.5
                        }
                    ],
                    "prefix_hits": { "r-1": 0.75 },
                    "weights": {
                        "weight_prefix_hit": 0.55,
                        "weight_load": 0.25,
                        "weight_kv_pressure": 0.15,
                        "weight_ttft": 0.05,
                        "kv_soft_limit": 0.85,
                        "preemption_warn_penalty": 0.5,
                        "idle_bonus": 0.05
                    },
                    "tie_break_seed": 7
                },
                {
                    "op": "prefix_index_session",
                    "ttl_s": 30.0,
                    "max_entries": 16,
                    "actions": [
                        {
                            "action": "record_route",
                            "hashes_hex": ["0123456789abcdef"],
                            "replica_id": "r-1",
                            "now": 100.25
                        },
                        {
                            "action": "match_fractions",
                            "hashes_hex": ["0123456789abcdef"],
                            "eligible_replicas": ["r-1"],
                            "now": 101.5
                        },
                        { "action": "len" }
                    ]
                }
            ]
        });
        let raw_json = serde_json::to_string(&input).expect("serialize");
        let parsed: Value = serde_json::from_str(&raw_json).expect("parse");
        let result = eval_value(parsed).expect("eval_value must succeed");
        let items = result["results"].as_array().expect("results array");
        assert_eq!(items.len(), 2);
        assert_eq!(items[0]["ranked"][0]["replica_id"], "r-1");
        assert_eq!(items[1]["results"][1]["fractions"]["r-1"], 1.0);
        assert_eq!(items[1]["results"][2]["len"], 1);
    }
}
