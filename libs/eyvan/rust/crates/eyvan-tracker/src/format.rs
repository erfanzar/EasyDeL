// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! On-disk segment format, path validation, and bounded gzip NDJSON codec.

use std::fmt;
use std::io::{BufRead, BufReader, Read, Write};

use eyvan_common::auth::is_lowercase_sha256_hex;
use flate2::bufread::MultiGzDecoder;
use flate2::write::GzEncoder;
use flate2::{Compression, GzBuilder};
use serde_json::{Map, Value};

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
pub const MEDIA_TYPES: &[&str] = &[
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
    "video/mp4",
    "video/webm",
    "audio/wav",
    "audio/mpeg",
    "audio/ogg",
];
pub const EPISODE_KINDS: &[&str] = &["train", "eval"];
pub const MAX_HIST_BINS: usize = 512;
pub const META_OPS: &[&str] = &["start", "config", "summary", "stats", "finish"];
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
    MEDIA_TYPES.contains(&content_type)
}

fn is_lower_hex_byte(b: u8) -> bool {
    b.is_ascii_digit() || matches!(b, b'a'..=b'f')
}

pub fn validate_run_id(run_id: &str) -> Result<&str, FormatError> {
    let b = run_id.as_bytes();
    let ok = !b.is_empty()
        && b.len() <= 128
        && !matches!(run_id, "." | "..")
        && b[0].is_ascii_alphanumeric()
        && b[1..]
            .iter()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'));
    if ok {
        Ok(run_id)
    } else {
        Err(FormatError("invalid run id".into()))
    }
}

pub fn validate_sha256(digest: &str) -> Result<&str, FormatError> {
    if is_lowercase_sha256_hex(digest) {
        Ok(digest)
    } else {
        Err(FormatError(
            "blob digest must be 64 lowercase hex characters".into(),
        ))
    }
}

#[inline]
pub fn validate_metric_key(key: &str) -> Result<&str, FormatError> {
    let b = key.as_bytes();
    if !b.is_empty()
        && b.len() <= 128
        && b.iter()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'/' | b'-'))
    {
        Ok(key)
    } else {
        Err(FormatError("invalid metric or axis name".into()))
    }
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
        if writer.len() != 12 || !writer.bytes().all(is_lower_hex_byte) {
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
            "a{:04}-r{:04}-{}-{:08}{SEGMENT_SUFFIX}",
            self.attempt, self.rank, self.writer, self.seq
        )
    }

    pub fn parse(filename: &str) -> Option<Self> {
        let stem = filename.strip_suffix(SEGMENT_SUFFIX)?;
        let b = stem.as_bytes();
        if b.len() != 33
            || b[0] != b'a'
            || b[5] != b'-'
            || b[6] != b'r'
            || b[11] != b'-'
            || b[24] != b'-'
        {
            return None;
        }
        let attempt_s = &stem[1..5];
        let rank_s = &stem[7..11];
        let writer_s = &stem[12..24];
        let seq_s = &stem[25..33];
        if [attempt_s, rank_s, seq_s]
            .iter()
            .any(|s| !s.bytes().all(|c| c.is_ascii_digit()))
            || !writer_s.bytes().all(is_lower_hex_byte)
        {
            return None;
        }
        Self::new(
            attempt_s.parse().ok()?,
            rank_s.parse().ok()?,
            writer_s.to_owned(),
            seq_s.parse().ok()?,
        )
        .ok()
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
    if parts.next().is_some() || !STREAMS.contains(&stream) {
        return None;
    }
    validate_run_id(org).ok()?;
    validate_run_id(project).ok()?;
    validate_run_id(run).ok()?;
    Some(SegmentIdentity {
        org: org.to_owned(),
        project: project.to_owned(),
        run: run.to_owned(),
        stream: stream.to_owned(),
        name: SegmentName::parse(filename)?,
    })
}

pub fn blob_key(run_id: &str, digest: &str) -> Result<String, FormatError> {
    Ok(format!(
        "{}/{BLOB_DIR}/{}",
        validate_run_id(run_id)?,
        validate_sha256(digest)?
    ))
}

pub fn decode_value(raw: &Value) -> Result<f64, FormatError> {
    match raw {
        Value::Number(n) => n
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| FormatError("non-finite JSON number".into())),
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
        serde_json::to_writer(&mut payload, record).map_err(|e| FormatError(e.to_string()))?;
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
        let slice = &available[..available.len().min(max_read - read_total)];
        if let Some(pos) = slice.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            buf.extend_from_slice(&slice[..take]);
            reader.consume(take);
            return Ok(read_total + take);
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
    let mut reader = BufReader::with_capacity(128 * 1024, MultiGzDecoder::new(data));
    let mut line_buf = Vec::with_capacity(4096);
    let mut total = 0usize;
    let mut line_number = 0usize;
    let mut record_count = 0usize;
    let corrupt = || FormatError("corrupt tracking segment".into());

    loop {
        let budget = max_line.min(max_decompressed.saturating_sub(total));
        let n = read_line_bounded(&mut reader, &mut line_buf, budget).map_err(|_| corrupt())?;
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
        let text = std::str::from_utf8(&line_buf).map_err(|_| corrupt())?;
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
    if reader.read(&mut probe).map_err(|_| corrupt())? != 0 {
        return Err(corrupt());
    }
    Ok(())
}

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
        let part1 = encode_segment(&[json!({"step": 1, "t": 1.0, "v": {"a": 1}})]).unwrap();
        let part2 = encode_segment(&[json!({"step": 2, "t": 2.0, "v": {"a": 2}})]).unwrap();
        let mut combined = part1;
        combined.extend_from_slice(&part2);
        let decoded = decode_segment(&combined).unwrap();
        assert_eq!(decoded.len(), 2);

        let mut garbage = combined.clone();
        garbage.extend_from_slice(b"not-gzip");
        assert!(decode_segment(&garbage).is_err());

        assert!(decode_segment_with_limits(&combined, 10, 1024, 1024, 10).is_err());
        assert!(decode_segment_with_limits(&combined, 1024, 10, 1024, 10).is_err());
        assert!(decode_segment_with_limits(&combined, 1024, 1024, 10, 10).is_err());
        assert!(decode_segment_with_limits(&combined, 1024, 1024, 1024, 1).is_err());
    }
}
