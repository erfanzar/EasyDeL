// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Stdin/stdout differential parity evaluator (`eyvan-gateway --eval-router-stdin`).

use std::collections::HashMap;
use std::io::{self, Read, Write};

use eyvan_common::auth::hex_encode;
use serde::de::DeserializeOwned;
use serde_json::{json, Value};

use crate::router::{
    compute_prefix_chunk_hashes, extract_canonical_prefix, rank_replicas, PrefixLocalityIndex,
    ReplicaRoutingCandidate, RouterScoringWeights, MAX_PREFIX_CHUNKS,
};
use crate::ssrf::validate_and_pin_endpoint;

fn req_field<T: DeserializeOwned>(raw: &Value, key: &str) -> Result<T, String> {
    let val = raw
        .get(key)
        .ok_or_else(|| format!("missing field `{key}`"))?;
    serde_json::from_value(val.clone()).map_err(|e| format!("invalid field `{key}`: {e}"))
}

fn opt_field<T: DeserializeOwned>(raw: &Value, key: &str, default: T) -> Result<T, String> {
    match raw.get(key) {
        Some(v) if !v.is_null() => {
            serde_json::from_value(v.clone()).map_err(|e| format!("invalid field `{key}`: {e}"))
        }
        _ => Ok(default),
    }
}

fn decode_hashes(raw: &Value) -> Result<Vec<[u8; 8]>, String> {
    let hexes: Vec<String> = req_field(raw, "hashes_hex")?;
    hexes
        .iter()
        .map(|s| {
            if s.len() != 16 {
                return Err(format!("expected 16 hex chars, got {}", s.len()));
            }
            let mut out = [0u8; 8];
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16)
                    .map_err(|e| format!("invalid hex byte: {e}"))?;
            }
            Ok(out)
        })
        .collect()
}

fn eval_prefix_action(index: &mut PrefixLocalityIndex, raw: Value) -> Result<Value, String> {
    match raw
        .get("action")
        .and_then(Value::as_str)
        .ok_or("missing string field `action`")?
    {
        "record_route" => {
            index.record_route(
                &decode_hashes(&raw)?,
                &req_field::<String>(&raw, "replica_id")?,
                req_field(&raw, "now")?,
            );
            Ok(json!({ "len": index.len() }))
        }
        "match_fractions" => {
            let eligible: Vec<String> = req_field(&raw, "eligible_replicas")?;
            let fractions =
                index.match_fractions(&decode_hashes(&raw)?, &eligible, req_field(&raw, "now")?);
            Ok(json!({ "fractions": fractions }))
        }
        "invalidate_replica" => {
            let removed = index.invalidate_replica(&req_field::<String>(&raw, "replica_id")?);
            Ok(json!({ "removed": removed, "len": index.len() }))
        }
        "replica_cached_chunks" => {
            let rid: String = req_field(&raw, "replica_id")?;
            Ok(json!({ "count": index.replica_cached_chunks(&rid) }))
        }
        "len" => Ok(json!({ "len": index.len() })),
        other => Err(format!("unknown prefix index action `{other}`")),
    }
}

/// Dispatch one evaluator command from parsed JSON without internally-tagged serde
/// buffering, keeping `f64` deserialization exact under `serde_json/arbitrary_precision`.
fn eval_value(raw: Value) -> Result<Value, String> {
    match raw
        .get("op")
        .and_then(Value::as_str)
        .ok_or("missing string field `op`")?
    {
        "batch" => {
            let items: Vec<Value> = req_field(&raw, "items")?;
            let results: Vec<Value> = items
                .into_iter()
                .map(eval_value)
                .collect::<Result<_, _>>()?;
            Ok(json!({ "results": results }))
        }
        "extract_canonical_prefix" => {
            let payload = raw
                .get("payload")
                .ok_or("invalid extract_canonical_prefix: missing payload")?;
            Ok(json!({ "prefix": extract_canonical_prefix(payload) }))
        }
        "compute_prefix_chunk_hashes" => {
            let text: String = req_field(&raw, "text")?;
            let hashes = compute_prefix_chunk_hashes(
                &text,
                opt_field(&raw, "chunk_chars", 256)?,
                opt_field(&raw, "max_chunks", MAX_PREFIX_CHUNKS)?,
            );
            Ok(json!({ "hashes_hex": hashes.iter().map(|h| hex_encode(h)).collect::<Vec<_>>() }))
        }
        "rank_replicas" => {
            let candidates: Vec<ReplicaRoutingCandidate> = req_field(&raw, "candidates")?;
            let prefix_hits: Option<HashMap<String, f64>> = opt_field(&raw, "prefix_hits", None)?;
            let weights: Option<RouterScoringWeights> = opt_field(&raw, "weights", None)?;
            let ranked = rank_replicas(
                &candidates,
                prefix_hits.as_ref(),
                weights,
                opt_field(&raw, "tie_break_seed", 0)?,
            );
            Ok(json!({ "ranked": ranked }))
        }
        "prefix_index_session" => {
            let mut index = PrefixLocalityIndex::new(
                opt_field(&raw, "ttl_s", 300.0)?,
                opt_field(&raw, "max_entries", 50_000)?,
            );
            let actions: Vec<Value> = req_field(&raw, "actions")?;
            let results: Vec<Value> = actions
                .into_iter()
                .map(|a| eval_prefix_action(&mut index, a))
                .collect::<Result<_, _>>()?;
            Ok(json!({ "results": results }))
        }
        "validate_ssrf" => {
            let url: String = req_field(&raw, "endpoint_url")?;
            let pinned: Option<String> = opt_field(&raw, "pinned_cell_ip", None)?;
            match validate_and_pin_endpoint(
                &url,
                pinned.as_deref(),
                opt_field(&raw, "allow_loopback", false)?,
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
    let out = eval_value(serde_json::from_str(&input)?).map_err(io::Error::other)?;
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
                    "candidates": [{
                        "replica_id": "r-1",
                        "endpoint_url": "http://198.51.100.10:8001",
                        "is_preemption_warn": false,
                        "running_requests": 1,
                        "waiting_requests": 0,
                        "router_inflight": 1,
                        "capacity_seqs": 16,
                        "kv_cache_utilization": 0.25,
                        "ttft_ms_ewma": 42.5
                    }],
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
                        { "action": "record_route", "hashes_hex": ["0123456789abcdef"], "replica_id": "r-1", "now": 100.25 },
                        { "action": "match_fractions", "hashes_hex": ["0123456789abcdef"], "eligible_replicas": ["r-1"], "now": 101.5 },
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
