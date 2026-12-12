// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! On-disk segment format, path validation, and bounded gzip NDJSON codec.
//!
//! Mirrors `eyvan/track/_format.py` so segments written by the Python SDK and
//! indexed by `eyvan-tracker` agree on every path, filename, size limit, and
//! non-finite encoding.

use std::fmt;
use std::io::{BufRead, BufReader, Read, Write};

use flate2::read::MultiGzDecoder;
use flate2::write::GzEncoder;
use flate2::{Compression, GzBuilder};
use serde_json::{Map, Number, Value};

pub const FORMAT_VERSION: i64 = 1;

pub const STREAM_META: &str = "meta";
pub const STREAM_SCALARS: &str = "scalars";
pub const STREAM_HIST: &str = "hist";
pub const STREAM_EPISODES: &str = "episodes";
pub const STREAM_ROLLOUTS: &str = "rollouts";
pub const STREAM_COMPLETIONS: &str = "completions";
pub const STREAM_TABLES: &str = "tables";
pub const STREAM_MEDIA: &str = "media";

pub const STREAMS: &[&str] = &[
    STREAM_META,
    STREAM_SCALARS,
    STREAM_HIST,
    STREAM_EPISODES,
    STREAM_ROLLOUTS,
    STREAM_COMPLETIONS,
    STREAM_TABLES,
    STREAM_MEDIA,
];

pub const BLOB_DIR: &str = "blobs";

pub const MEDIA_TYPES: &[(&str, &str)] = &[
    ("image/png", "png"),
    ("image/jpeg", "jpg"),
    ("image/gif", "gif"),
    ("image/webp", "webp"),
    ("video/mp4", "mp4"),
    ("video/webm", "webm"),
    ("audio/wav", "wav"),
    ("audio/mpeg", "mp3"),
    ("audio/ogg", "ogg"),
];

pub const EPISODE_KINDS: &[&str] = &["train", "eval"];
pub const MAX_HIST_BINS: usize = 512;

pub const META_START: &str = "start";
pub const META_CONFIG: &str = "config";
pub const META_SUMMARY: &str = "summary";
pub const META_STATS: &str = "stats";
pub const META_FINISH: &str = "finish";
pub const META_OPS: &[&str] = &[
    META_START,
    META_CONFIG,
    META_SUMMARY,
    META_STATS,
    META_FINISH,
];

pub const FINISH_STATUSES: &[&str] = &["finished", "failed", "aborted"];

pub const SEGMENT_SUFFIX: &str = ".ndjson.gz";
pub const MAX_COMPRESSED_SEGMENT_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_SEGMENT_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_SEGMENT_LINE_BYTES: usize = MAX_SEGMENT_BYTES;
pub const MAX_SEGMENT_RECORDS: usize = 1_000_000;
pub const MAX_ATTEMPT: u32 = 9999;
pub const MAX_RANK: u32 = 9999;
pub const MAX_SEQ: u32 = 99_999_999;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatError(pub String);

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for FormatError {}

pub fn is_allowed_media_type(content_type: &str) -> bool {
    MEDIA_TYPES.iter().any(|(mime, _)| *mime == content_type)
}

pub fn validate_run_id(run_id: &str) -> Result<&str, FormatError> {
    let bytes = run_id.as_bytes();
    if bytes.is_empty() || bytes.len() > 128 || run_id == "." || run_id == ".." {
        return Err(FormatError("invalid run id".into()));
    }
    if !bytes[0].is_ascii_alphanumeric() {
        return Err(FormatError("invalid run id".into()));
    }
    if !bytes[1..]
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(FormatError("invalid run id".into()));
    }
    Ok(run_id)
}

pub fn validate_stream(stream: &str) -> Result<&str, FormatError> {
    let bytes = stream.as_bytes();
    if bytes.is_empty() || bytes.len() > 32 {
        return Err(FormatError("invalid stream name".into()));
    }
    if !bytes[0].is_ascii_lowercase() {
        return Err(FormatError("invalid stream name".into()));
    }
    if !bytes[1..]
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_')
    {
        return Err(FormatError("invalid stream name".into()));
    }
    Ok(stream)
}

pub fn validate_sha256(digest: &str) -> Result<&str, FormatError> {
    let bytes = digest.as_bytes();
    if bytes.len() != 64
        || !bytes
            .iter()
            .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
    {
        return Err(FormatError(
            "blob digest must be 64 lowercase hex characters".into(),
        ));
    }
    Ok(digest)
}

pub fn validate_metric_key(key: &str) -> Result<&str, FormatError> {
    let bytes = key.as_bytes();
    if bytes.is_empty() || bytes.len() > 128 {
        return Err(FormatError("invalid metric or axis name".into()));
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'/' | b'-'))
    {
        return Err(FormatError("invalid metric or axis name".into()));
    }
    Ok(key)
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SegmentName {
    pub attempt: u32,
    pub rank: u32,
    pub writer: String,
    pub seq: u32,
}

impl SegmentName {
    pub fn new(attempt: u32, rank: u32, writer: String, seq: u32) -> Result<Self, FormatError> {
        if attempt > MAX_ATTEMPT {
            return Err(FormatError("segment attempt out of range".into()));
        }
        if rank > MAX_RANK {
            return Err(FormatError("segment rank out of range".into()));
        }
        if seq > MAX_SEQ {
            return Err(FormatError("segment seq out of range".into()));
        }
        if writer.len() != 12
            || !writer
                .bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
        {
            return Err(FormatError(
                "segment writer must be 12 lowercase hex characters".into(),
            ));
        }
        Ok(Self {
            attempt,
            rank,
            writer,
            seq,
        })
    }

    pub fn filename(&self) -> String {
        format!(
            "a{:04}-r{:04}-{}-{:08}{}",
            self.attempt, self.rank, self.writer, self.seq, SEGMENT_SUFFIX
        )
    }

    pub fn parse(filename: &str) -> Option<Self> {
        let stem = filename.strip_suffix(SEGMENT_SUFFIX)?;
        // Expected: aDDDD-rDDDD-HHHHHHHHHHHH-DDDDDDDD => 1+4+1+1+4+1+12+1+8 = 33 bytes
        if stem.len() != 33 {
            return None;
        }
        let b = stem.as_bytes();
        if b[0] != b'a' || b[5] != b'-' || b[6] != b'r' || b[11] != b'-' || b[24] != b'-' {
            return None;
        }
        let attempt_s = &stem[1..5];
        let rank_s = &stem[7..11];
        let writer_s = &stem[12..24];
        let seq_s = &stem[25..33];
        if !attempt_s.bytes().all(|c| c.is_ascii_digit())
            || !rank_s.bytes().all(|c| c.is_ascii_digit())
            || !seq_s.bytes().all(|c| c.is_ascii_digit())
            || !writer_s
                .bytes()
                .all(|c| c.is_ascii_digit() || matches!(c, b'a'..=b'f'))
        {
            return None;
        }
        let attempt: u32 = attempt_s.parse().ok()?;
        let rank: u32 = rank_s.parse().ok()?;
        let seq: u32 = seq_s.parse().ok()?;
        Self::new(attempt, rank, writer_s.to_owned(), seq).ok()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentIdentity {
    pub org: String,
    pub project: String,
    pub run: String,
    pub stream: String,
    pub name: SegmentName,
}

pub fn segment_identity(key: &str) -> Option<SegmentIdentity> {
    let mut parts = key.split('/');
    let org = parts.next()?;
    let project = parts.next()?;
    let run = parts.next()?;
    let stream = parts.next()?;
    let filename = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    if !STREAMS.contains(&stream) {
        return None;
    }
    validate_run_id(org).ok()?;
    validate_run_id(project).ok()?;
    validate_run_id(run).ok()?;
    let name = SegmentName::parse(filename)?;
    Some(SegmentIdentity {
        org: org.to_owned(),
        project: project.to_owned(),
        run: run.to_owned(),
        stream: stream.to_owned(),
        name,
    })
}

pub fn segment_key(run_id: &str, stream: &str, name: &SegmentName) -> Result<String, FormatError> {
    Ok(format!(
        "{}/{}/{}",
        validate_run_id(run_id)?,
        validate_stream(stream)?,
        name.filename()
    ))
}

pub fn blob_key(run_id: &str, digest: &str) -> Result<String, FormatError> {
    Ok(format!(
        "{}/{}/{}",
        validate_run_id(run_id)?,
        BLOB_DIR,
        validate_sha256(digest)?
    ))
}

pub fn encode_value(value: f64) -> Value {
    if value.is_nan() {
        Value::String("nan".into())
    } else if value.is_infinite() {
        Value::String(if value > 0.0 { "inf" } else { "-inf" }.into())
    } else {
        Value::Number(Number::from_f64(value).expect("finite f64"))
    }
}

pub fn decode_value(raw: &Value) -> Result<f64, FormatError> {
    match raw {
        Value::Number(n) => {
            let v = n
                .as_f64()
                .ok_or_else(|| FormatError("number out of f64 range".into()))?;
            if v.is_finite() {
                Ok(v)
            } else {
                Err(FormatError("non-finite JSON number".into()))
            }
        }
        Value::String(s) => match s.as_str() {
            "nan" => Ok(f64::NAN),
            "inf" => Ok(f64::INFINITY),
            "-inf" => Ok(f64::NEG_INFINITY),
            _ => Err(FormatError("unsupported encoded metric value".into())),
        },
        _ => Err(FormatError("unsupported encoded metric value".into())),
    }
}

pub fn encode_segment(records: &[Value]) -> Result<Vec<u8>, FormatError> {
    let mut payload = Vec::new();
    for record in records {
        let line = serde_json::to_string(record).map_err(|e| FormatError(e.to_string()))?;
        payload.extend_from_slice(line.as_bytes());
        payload.push(b'\n');
    }
    let mut encoder: GzEncoder<Vec<u8>> = GzBuilder::new()
        .mtime(0)
        .write(Vec::new(), Compression::default());
    encoder
        .write_all(&payload)
        .map_err(|e| FormatError(e.to_string()))?;
    encoder.finish().map_err(|e| FormatError(e.to_string()))
}

/// Read up to `limit` bytes (inclusive of delimiter `\n`) from `reader`.
/// Returns `Ok(bytes_read)`. If a line exceeds `limit`, stops after reading `limit + 1` bytes.
fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    limit: usize,
) -> std::io::Result<usize> {
    buf.clear();
    let max_read = limit.saturating_add(1);
    let mut read_total = 0usize;
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Ok(read_total);
        }
        let remaining = max_read - read_total;
        let slice = if available.len() > remaining {
            &available[..remaining]
        } else {
            available
        };
        if let Some(pos) = slice.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            buf.extend_from_slice(&slice[..take]);
            reader.consume(take);
            read_total += take;
            return Ok(read_total);
        }
        let take = slice.len();
        buf.extend_from_slice(slice);
        reader.consume(take);
        read_total += take;
        if read_total >= max_read {
            return Ok(read_total);
        }
    }
}

/// Stream bounded gzip NDJSON lines, invoking `on_line(line_number, text)` for each non-empty line.
pub fn for_each_segment_line_with_limits<F>(
    data: &[u8],
    max_compressed: usize,
    max_decompressed: usize,
    max_line: usize,
    max_records: usize,
    mut on_line: F,
) -> Result<(), FormatError>
where
    F: FnMut(usize, &str) -> Result<(), FormatError>,
{
    if data.len() > max_compressed {
        return Err(FormatError(
            "tracking segment exceeds the compressed byte limit".into(),
        ));
    }
    if data.is_empty() {
        return Ok(());
    }
    let decoder = MultiGzDecoder::new(data);
    let mut reader = BufReader::with_capacity(64 * 1024, decoder);
    let mut line_buf = Vec::new();
    let mut total: usize = 0;
    let mut line_number: usize = 0;
    let mut record_count: usize = 0;

    loop {
        let budget = max_line.min(max_decompressed.saturating_sub(total));
        let n = read_line_bounded(&mut reader, &mut line_buf, budget)
            .map_err(|_| FormatError("corrupt tracking segment".into()))?;
        if n == 0 {
            break;
        }
        line_number += 1;
        total = total.saturating_add(n);
        if total > max_decompressed {
            return Err(FormatError(
                "tracking segment exceeds the decompressed byte limit".into(),
            ));
        }
        if n > max_line {
            return Err(FormatError(
                "tracking segment exceeds the line byte limit".into(),
            ));
        }
        let text = std::str::from_utf8(&line_buf)
            .map_err(|_| FormatError("corrupt tracking segment".into()))?;
        if text.trim().is_empty() {
            continue;
        }
        if record_count >= max_records {
            return Err(FormatError(
                "tracking segment exceeds the record count limit".into(),
            ));
        }
        on_line(line_number, text)?;
        record_count += 1;
    }
    // Verify no trailing non-gzip garbage left unread in the input slice.
    let mut probe = [0u8; 1];
    if reader
        .read(&mut probe)
        .map_err(|_| FormatError("corrupt tracking segment".into()))?
        != 0
    {
        return Err(FormatError("corrupt tracking segment".into()));
    }
    Ok(())
}

/// Decode a bounded gzip NDJSON segment with strict ceilings matching `_format.py`.
pub fn decode_segment(data: &[u8]) -> Result<Vec<Map<String, Value>>, FormatError> {
    decode_segment_with_limits(
        data,
        MAX_COMPRESSED_SEGMENT_BYTES,
        MAX_SEGMENT_BYTES,
        MAX_SEGMENT_LINE_BYTES,
        MAX_SEGMENT_RECORDS,
    )
}

pub fn decode_segment_with_limits(
    data: &[u8],
    max_compressed: usize,
    max_decompressed: usize,
    max_line: usize,
    max_records: usize,
) -> Result<Vec<Map<String, Value>>, FormatError> {
    let mut records = Vec::new();
    for_each_segment_line_with_limits(
        data,
        max_compressed,
        max_decompressed,
        max_line,
        max_records,
        |line_number, text| {
            let value: Value = serde_json::from_str(text)
                .map_err(|_| FormatError(format!("corrupt tracking segment line {line_number}")))?;
            match value {
                Value::Object(map) => {
                    records.push(map);
                    Ok(())
                }
                _ => Err(FormatError(format!(
                    "tracking segment line {line_number} is not a JSON object"
                ))),
            }
        },
    )?;
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_segment_name_and_identity() {
        let name = SegmentName::parse("a0001-r0000-bbbbbbbbbbbb-00000042.ndjson.gz").unwrap();
        assert_eq!(name.attempt, 1);
        assert_eq!(name.rank, 0);
        assert_eq!(name.writer, "bbbbbbbbbbbb");
        assert_eq!(name.seq, 42);
        assert_eq!(
            name.filename(),
            "a0001-r0000-bbbbbbbbbbbb-00000042.ndjson.gz"
        );
        assert!(SegmentName::parse("not-a-segment.json").is_none());
        assert!(SegmentName::parse("a0001-r0000-BBBBBBBBBBBB-00000000.ndjson.gz").is_none());

        let id =
            segment_identity("org/project/run/scalars/a0001-r0000-bbbbbbbbbbbb-00000000.ndjson.gz")
                .unwrap();
        assert_eq!(id.org, "org");
        assert_eq!(id.project, "project");
        assert_eq!(id.run, "run");
        assert_eq!(id.stream, "scalars");
        assert!(segment_identity(
            "org/project/run/blobs/a0001-r0000-bbbbbbbbbbbb-00000000.ndjson.gz"
        )
        .is_none());
        assert!(segment_identity(
            "org/project/run/histograms/a0001-r0000-bbbbbbbbbbbb-00000000.ndjson.gz"
        )
        .is_none());
    }

    #[test]
    fn test_decode_concatenated_gzip_and_limits() {
        let mut part1 = encode_segment(&[json!({"a": 1, "u": "x\u{2028}y"})]).unwrap();
        let part2 = encode_segment(&[json!({"b": 2})]).unwrap();
        part1.extend_from_slice(&part2);
        let decoded = decode_segment(&part1).unwrap();
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0]["u"], "x\u{2028}y");
        assert_eq!(decoded[1]["b"], json!(2));

        // Corrupt trailing bytes fail
        let mut bad = part2.clone();
        bad.extend_from_slice(b"trailing garbage");
        assert!(decode_segment(&bad).is_err());

        // Decompressed ceiling enforced
        let payload = encode_segment(&[json!({"s": "a".repeat(200)})]).unwrap();
        assert!(decode_segment_with_limits(&payload, 1024, 100, 100, 100).is_err());
        // Record ceiling enforced
        let two = encode_segment(&[json!({"a": 1}), json!({"a": 2})]).unwrap();
        assert!(decode_segment_with_limits(&two, 1024, 1024, 1024, 1).is_err());
    }
}
