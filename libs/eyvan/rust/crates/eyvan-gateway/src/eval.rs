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
#[serde(tag = "op", rename_all = "snake_case")]
enum EvalCommand {
    Batch {
        items: Vec<EvalCommand>,
    },
    ExtractCanonicalPrefix {
        payload: Value,
    },
    ComputePrefixChunkHashes {
        text: String,
        #[serde(default = "default_chunk_chars")]
        chunk_chars: usize,
        #[serde(default = "default_max_chunks")]
        max_chunks: usize,
    },
    RankReplicas {
        candidates: Vec<ReplicaRoutingCandidate>,
        #[serde(default)]
        prefix_hits: Option<HashMap<String, f64>>,
        #[serde(default)]
        weights: Option<RouterScoringWeights>,
        #[serde(default)]
        tie_break_seed: i64,
    },
    PrefixIndexSession {
        #[serde(default = "default_ttl_s")]
        ttl_s: f64,
        #[serde(default = "default_max_entries")]
        max_entries: usize,
        actions: Vec<PrefixIndexAction>,
    },
    ValidateSsrf {
        endpoint_url: String,
        #[serde(default)]
        pinned_cell_ip: Option<String>,
        #[serde(default)]
        allow_loopback: bool,
    },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
enum PrefixIndexAction {
    RecordRoute {
        hashes_hex: Vec<String>,
        replica_id: String,
        now: f64,
    },
    MatchFractions {
        hashes_hex: Vec<String>,
        eligible_replicas: Vec<String>,
        now: f64,
    },
    InvalidateReplica {
        replica_id: String,
    },
    ReplicaCachedChunks {
        replica_id: String,
    },
    Len,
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

fn eval_one(cmd: EvalCommand) -> Result<Value, String> {
    match cmd {
        EvalCommand::Batch { items } => {
            let mut results = Vec::with_capacity(items.len());
            for item in items {
                results.push(eval_one(item)?);
            }
            Ok(json!({ "results": results }))
        }
        EvalCommand::ExtractCanonicalPrefix { payload } => {
            let prefix = extract_canonical_prefix(&payload);
            Ok(json!({ "prefix": prefix }))
        }
        EvalCommand::ComputePrefixChunkHashes {
            text,
            chunk_chars,
            max_chunks,
        } => {
            let hashes = compute_prefix_chunk_hashes(&text, chunk_chars, max_chunks);
            let hashes_hex: Vec<String> = hashes.iter().map(encode_hex_8).collect();
            Ok(json!({ "hashes_hex": hashes_hex }))
        }
        EvalCommand::RankReplicas {
            candidates,
            prefix_hits,
            weights,
            tie_break_seed,
        } => {
            let ranked = rank_replicas(&candidates, prefix_hits.as_ref(), weights, tie_break_seed);
            Ok(json!({ "ranked": ranked }))
        }
        EvalCommand::PrefixIndexSession {
            ttl_s,
            max_entries,
            actions,
        } => {
            let mut index = PrefixLocalityIndex::new(ttl_s, max_entries);
            let mut results = Vec::with_capacity(actions.len());
            for act in actions {
                match act {
                    PrefixIndexAction::RecordRoute {
                        hashes_hex,
                        replica_id,
                        now,
                    } => {
                        let hashes: Vec<[u8; 8]> = hashes_hex
                            .iter()
                            .map(|h| decode_hex_8(h))
                            .collect::<Result<Vec<_>, _>>()?;
                        index.record_route(&hashes, &replica_id, now);
                        results.push(json!({ "len": index.len() }));
                    }
                    PrefixIndexAction::MatchFractions {
                        hashes_hex,
                        eligible_replicas,
                        now,
                    } => {
                        let hashes: Vec<[u8; 8]> = hashes_hex
                            .iter()
                            .map(|h| decode_hex_8(h))
                            .collect::<Result<Vec<_>, _>>()?;
                        let fractions = index.match_fractions(&hashes, &eligible_replicas, now);
                        results.push(json!({ "fractions": fractions }));
                    }
                    PrefixIndexAction::InvalidateReplica { replica_id } => {
                        let removed = index.invalidate_replica(&replica_id);
                        results.push(json!({ "removed": removed, "len": index.len() }));
                    }
                    PrefixIndexAction::ReplicaCachedChunks { replica_id } => {
                        let count = index.replica_cached_chunks(&replica_id);
                        results.push(json!({ "count": count }));
                    }
                    PrefixIndexAction::Len => {
                        results.push(json!({ "len": index.len() }));
                    }
                }
            }
            Ok(json!({ "results": results }))
        }
        EvalCommand::ValidateSsrf {
            endpoint_url,
            pinned_cell_ip,
            allow_loopback,
        } => match validate_and_pin_endpoint(
            &endpoint_url,
            pinned_cell_ip.as_deref(),
            allow_loopback,
        ) {
            Ok(endpoint) => Ok(json!({ "ok": true, "endpoint": endpoint })),
            Err(error) => Ok(json!({ "ok": false, "error": error })),
        },
    }
}

/// Read JSON command(s) from stdin, evaluate them, and emit JSON to stdout.
pub fn run_eval_stdin() -> Result<(), Box<dyn std::error::Error>> {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let cmd: EvalCommand = serde_json::from_str(&input)?;
    let out = eval_one(cmd).map_err(io::Error::other)?;
    let mut stdout = io::stdout().lock();
    serde_json::to_writer(&mut stdout, &out)?;
    stdout.write_all(b"\n")?;
    stdout.flush()?;
    Ok(())
}
