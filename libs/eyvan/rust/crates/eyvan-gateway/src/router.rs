// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Pure prefix-cache locality index, streaming request-meta extractor, and composite
//! load/KV-aware replica router. Bit-exact port of `eyvan/domain/inference_router.py`.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt::{self, Write as _};
use std::sync::Arc;

use blake2::digest::consts::{U4, U8};
use blake2::{Blake2b, Digest};
use serde::de::{self, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use smallvec::SmallVec;

/// Maximum number of prefix chunks hashed per prompt (matches Python `MAX_PREFIX_CHUNKS`).
pub const MAX_PREFIX_CHUNKS: usize = 512;

type Blake2b8 = Blake2b<U8>;
type Blake2b4 = Blake2b<U4>;

const NUMBER_TOKEN: &str = "$serde_json::private::Number";
const NONE: usize = usize::MAX;

/// Format a finite `f64` to match Python's `json.dumps` / `repr(float)` output.
fn format_python_float(v: f64) -> String {
    if !v.is_finite() {
        return "null".into();
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    let raw = serde_json::to_string(&v).unwrap_or_else(|_| v.to_string());
    let (neg, unsigned) = raw
        .strip_prefix('-')
        .map_or((false, raw.as_str()), |r| (true, r));
    let (mantissa, base_exp) = unsigned.find(['e', 'E']).map_or((unsigned, 0), |i| {
        (&unsigned[..i], unsigned[i + 1..].parse().unwrap_or(0))
    });
    let (raw_digits, frac_len) = mantissa.find('.').map_or_else(
        || (mantissa.to_string(), 0),
        |d| {
            (
                format!("{}{}", &mantissa[..d], &mantissa[d + 1..]),
                (mantissa.len() - d - 1) as i32,
            )
        },
    );
    let trimmed = raw_digits.trim_start_matches('0');
    let sig = trimmed.trim_end_matches('0');
    if sig.is_empty() {
        return if neg { "-0.0" } else { "0.0" }.into();
    }
    let sci_exp = (base_exp - frac_len + (trimmed.len() - sig.len()) as i32) + sig.len() as i32 - 1;
    let mut out = String::with_capacity(sig.len() + 12);
    if neg {
        out.push('-');
    }
    if !(-4..16).contains(&sci_exp) {
        let (first, rest) = sig.split_at(1);
        out.push_str(first);
        if !rest.is_empty() {
            out.push('.');
            out.push_str(rest);
        }
        let _ = write!(
            out,
            "e{}{:02}",
            if sci_exp < 0 { '-' } else { '+' },
            sci_exp.unsigned_abs()
        );
    } else if sci_exp < 0 {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', (-(sci_exp + 1)) as usize));
        out.push_str(sig);
    } else if (sci_exp + 1) as usize >= sig.len() {
        out.push_str(sig);
        out.extend(std::iter::repeat_n('0', (sci_exp + 1) as usize - sig.len()));
        out.push_str(".0");
    } else {
        let (hi, lo) = sig.split_at((sci_exp + 1) as usize);
        out.push_str(hi);
        out.push('.');
        out.push_str(lo);
    }
    out
}

fn format_truthy_number(n: &serde_json::Number) -> Option<String> {
    if let Some(i) = n.as_i64() {
        (i != 0).then(|| i.to_string())
    } else if let Some(u) = n.as_u64() {
        (u != 0).then(|| u.to_string())
    } else if let Some(f) = n.as_f64() {
        (f != 0.0).then(|| format_python_float(f))
    } else {
        Some(n.to_string())
    }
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
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if (c as u32) <= 0x7e => out.push(c),
            c if (c as u32) <= 0xFFFF => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => {
                let adj = c as u32 - 0x10000;
                let _ = write!(
                    out,
                    "\\u{:04x}\\u{:04x}",
                    0xD800 + (adj >> 10),
                    0xDC00 + (adj & 0x3FF)
                );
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
                let _ = write!(out, "{i}");
            } else if let Some(u) = n.as_u64() {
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

// ---------------------------------------------------------------------------
// Single-source streaming request-meta & canonical-prefix extractor
// ---------------------------------------------------------------------------

/// Extracted routing metadata from an OpenAI or Anthropic inference request body.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ParsedRequestMeta {
    pub requested_model: Option<String>,
    pub wants_stream: bool,
    pub canonical_prefix: String,
}

/// Extract a deterministic prompt prefix string from a parsed OpenAI/Anthropic JSON `Value`.
pub fn extract_canonical_prefix(payload: &Value) -> String {
    payload
        .deserialize_any(RootMetaVisitor)
        .map_or_else(|_| String::new(), |m| m.canonical_prefix)
}

/// Parse `model`, `stream`, and `canonical_prefix` directly from raw JSON bytes without
/// allocating a full `serde_json::Value` DOM tree (unknown keys skipped zero-alloc).
pub fn parse_request_meta_streaming(
    body_bytes: &[u8],
) -> Result<ParsedRequestMeta, serde_json::Error> {
    if body_bytes.is_empty() {
        return Ok(ParsedRequestMeta::default());
    }
    let mut de = serde_json::Deserializer::from_slice(body_bytes);
    let meta = de.deserialize_any(RootMetaVisitor)?;
    de.end()?;
    Ok(meta)
}

fn push_seg(buf: &mut String, role: &str, text: &str) {
    if !buf.is_empty() {
        buf.push('\x1e');
    }
    buf.push_str(role);
    buf.push('\x1f');
    buf.push_str(text);
}

macro_rules! ign {
    ($d:expr, bool) => {
        fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
            Ok($d)
        }
    };
    ($d:expr, num) => {
        fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
            Ok($d)
        }
        fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
            Ok($d)
        }
        fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
            Ok($d)
        }
    };
    ($d:expr, str) => {
        fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
            Ok($d)
        }
    };
    ($d:expr, unit) => {
        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok($d)
        }
    };
    ($d:expr, seq) => {
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            while seq.next_element::<IgnoredAny>()?.is_some() {}
            Ok($d)
        }
    };
    ($d:expr, map) => {
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
            Ok($d)
        }
    };
}

macro_rules! json_visitor {
    ($name:ident <$lt:lifetime> ($inner:ty), $default:expr, [$($i:ident),*], { $($methods:item)* }) => {
        struct $name<$lt>($inner);
        impl<$lt> Deserialize<$lt> for $name<$lt> {
            fn deserialize<D: Deserializer<$lt>>(d: D) -> Result<Self, D::Error> {
                struct V;
                impl<$lt> Visitor<$lt> for V {
                    type Value = $name<$lt>;
                    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                        f.write_str("JSON value")
                    }
                    $($methods)*
                    $(ign!($default, $i);)*
                }
                d.deserialize_any(V)
            }
        }
    };
    ($name:ident($inner:ty), $default:expr, [$($i:ident),*], { $($methods:item)* }) => {
        struct $name($inner);
        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                struct V;
                impl<'de> Visitor<'de> for V {
                    type Value = $name;
                    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                        f.write_str("JSON value")
                    }
                    $($methods)*
                    $(ign!($default, $i);)*
                }
                d.deserialize_any(V)
            }
        }
    };
}

json_visitor!(
    OptStr<'de>(Option<Cow<'de, str>>),
    OptStr(None),
    [bool, num, unit, seq, map],
    {
        fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
            Ok(OptStr(Some(Cow::Borrowed(v))))
        }
        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(OptStr(Some(Cow::Owned(v.to_owned()))))
        }
    }
);

json_visitor!(OptBool(bool), OptBool(false), [num, str, unit, seq, map], {
    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
        Ok(OptBool(v))
    }
});

json_visitor!(RoleField<'de>(Option<Cow<'de, str>>), RoleField(None), [unit], {
    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
        Ok(RoleField((!v.is_empty()).then_some(Cow::Borrowed(v))))
    }
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(RoleField((!v.is_empty()).then(|| Cow::Owned(v.to_owned()))))
    }
    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
        Ok(RoleField(v.then_some(Cow::Borrowed("True"))))
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        Ok(RoleField((v != 0).then(|| Cow::Owned(v.to_string()))))
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        Ok(RoleField((v != 0).then(|| Cow::Owned(v.to_string()))))
    }
    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
        Ok(RoleField((v != 0.0).then(|| Cow::Owned(format_python_float(v)))))
    }
    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        let v = Value::deserialize(de::value::SeqAccessDeserializer::new(seq))?;
        Ok(RoleField(
            v.as_array()
                .is_some_and(|a| !a.is_empty())
                .then(|| Cow::Owned(v.to_string())),
        ))
    }
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        let v = Value::deserialize(de::value::MapAccessDeserializer::new(map))?;
        Ok(RoleField(match &v {
            Value::Number(n) => format_truthy_number(n).map(Cow::Owned),
            Value::Object(m) if !m.is_empty() => Some(Cow::Owned(v.to_string())),
            _ => None,
        }))
    }
});

json_visitor!(
    ContentBlock<'de>(Option<Cow<'de, str>>),
    ContentBlock(None),
    [bool, num, unit, seq],
    {
        fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
            Ok(ContentBlock(Some(Cow::Borrowed(v))))
        }
        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(ContentBlock(Some(Cow::Owned(v.to_owned()))))
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut text = None;
            let mut input_text = None;
            while let Some(key) = map.next_key::<&str>()? {
                match key {
                    "text" => text = map.next_value::<OptStr<'de>>()?.0,
                    "input_text" => input_text = map.next_value::<OptStr<'de>>()?.0,
                    _ => {
                        let _ = map.next_value::<IgnoredAny>()?;
                    }
                }
            }
            Ok(ContentBlock(text.or(input_text)))
        }
    }
);

json_visitor!(
    TextBlocks<'de>(Cow<'de, str>),
    TextBlocks(Cow::Borrowed("")),
    [bool, num, unit],
    {
        fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
            Ok(TextBlocks(Cow::Borrowed(v)))
        }
        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(TextBlocks(Cow::Owned(v.to_owned())))
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut out = String::new();
            let mut first = true;
            while let Some(ContentBlock(item)) = seq.next_element::<ContentBlock<'de>>()? {
                if let Some(t) = item {
                    if !first {
                        out.push('\n');
                    }
                    first = false;
                    out.push_str(&t);
                }
            }
            Ok(TextBlocks(Cow::Owned(out)))
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut text = Cow::Borrowed("");
            while let Some(key) = map.next_key::<&str>()? {
                if key == "text" {
                    text = map.next_value::<OptStr<'de>>()?.0.unwrap_or(Cow::Borrowed(""));
                } else {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
            Ok(TextBlocks(text))
        }
    }
);

json_visitor!(
    PromptField<'de>(Option<Cow<'de, str>>),
    PromptField(None),
    [bool, num, unit, map],
    {
        fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
            Ok(PromptField((!v.is_empty()).then_some(Cow::Borrowed(v))))
        }
        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(PromptField((!v.is_empty()).then(|| Cow::Owned(v.to_owned()))))
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let first = seq
                .next_element::<OptStr<'de>>()?
                .and_then(|f| f.0)
                .filter(|s| !s.is_empty());
            while seq.next_element::<IgnoredAny>()?.is_some() {}
            Ok(PromptField(first))
        }
    }
);

/// Unified item visitor for both `messages` (`IS_INPUT = false`) and `input` (`IS_INPUT = true`).
struct SeqItem<'de, const IS_INPUT: bool>(Option<(Cow<'de, str>, Cow<'de, str>)>);
impl<'de, const IS_INPUT: bool> Deserialize<'de> for SeqItem<'de, IS_INPUT> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V<const IS_INPUT: bool>;
        impl<'de, const IS_INPUT: bool> Visitor<'de> for V<IS_INPUT> {
            type Value = SeqItem<'de, IS_INPUT>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("seq item")
            }
            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(SeqItem(
                    IS_INPUT.then_some((Cow::Borrowed("input"), Cow::Borrowed(v))),
                ))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(SeqItem(IS_INPUT.then(|| {
                    (Cow::Borrowed("input"), Cow::Owned(v.to_owned()))
                })))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut role = None;
                let mut text = Cow::Borrowed("");
                while let Some(key) = map.next_key::<&str>()? {
                    match key {
                        NUMBER_TOKEN => {
                            let _ = map.next_value::<IgnoredAny>()?;
                            return Ok(SeqItem(None));
                        }
                        "role" => role = map.next_value::<RoleField<'de>>()?.0,
                        "content" => text = map.next_value::<TextBlocks<'de>>()?.0,
                        _ => {
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                if IS_INPUT && text.is_empty() {
                    return Ok(SeqItem(None));
                }
                Ok(SeqItem(Some((
                    role.unwrap_or(Cow::Borrowed(if IS_INPUT { "input" } else { "" })),
                    text,
                ))))
            }
            ign!(SeqItem(None), bool);
            ign!(SeqItem(None), num);
            ign!(SeqItem(None), unit);
            ign!(SeqItem(None), seq);
        }
        d.deserialize_any(V::<IS_INPUT>)
    }
}

/// Unified sequence visitor for both `messages` (`IS_INPUT = false`) and `input` (`IS_INPUT = true`).
struct SeqField<const IS_INPUT: bool>(String);
impl<'de, const IS_INPUT: bool> Deserialize<'de> for SeqField<IS_INPUT> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V<const IS_INPUT: bool>;
        impl<'de, const IS_INPUT: bool> Visitor<'de> for V<IS_INPUT> {
            type Value = SeqField<IS_INPUT>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("seq field")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                let mut out = String::new();
                if IS_INPUT && !v.is_empty() {
                    push_seg(&mut out, "input", v);
                }
                Ok(SeqField(out))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = String::new();
                while let Some(SeqItem(item)) = seq.next_element::<SeqItem<'de, IS_INPUT>>()? {
                    if let Some((role, text)) = item {
                        push_seg(&mut out, &role, &text);
                    }
                }
                Ok(SeqField(out))
            }
            ign!(SeqField(String::new()), bool);
            ign!(SeqField(String::new()), num);
            ign!(SeqField(String::new()), unit);
            ign!(SeqField(String::new()), map);
        }
        d.deserialize_any(V::<IS_INPUT>)
    }
}

struct RootMetaVisitor;
impl<'de> Visitor<'de> for RootMetaVisitor {
    type Value = ParsedRequestMeta;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("JSON request body")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut requested_model = None;
        let mut wants_stream = false;
        let mut slots: [Option<String>; 6] = Default::default(); // system, instructions, tools, messages, prompt, input

        while let Some(key) = map.next_key::<&str>()? {
            match key {
                "model" => {
                    requested_model = map
                        .next_value::<OptStr<'de>>()?
                        .0
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty());
                }
                "stream" => wants_stream = map.next_value::<OptBool>()?.0,
                "system" => {
                    let t = map.next_value::<TextBlocks<'de>>()?.0;
                    slots[0] = (!t.is_empty()).then(|| format!("system\x1f{t}"));
                }
                "instructions" => {
                    slots[1] = map
                        .next_value::<OptStr<'de>>()?
                        .0
                        .filter(|s| !s.is_empty())
                        .map(|s| format!("instructions\x1f{s}"));
                }
                "tools" => {
                    let val: Value = map.next_value()?;
                    if matches!(&val, Value::Array(items) if !items.is_empty()) {
                        let mut dumped = String::from("tools\x1f");
                        write_python_json(&val, &mut dumped);
                        slots[2] = Some(dumped);
                    }
                }
                "messages" => {
                    let m = map.next_value::<SeqField<false>>()?.0;
                    slots[3] = (!m.is_empty()).then_some(m);
                }
                "prompt" => {
                    slots[4] = map
                        .next_value::<PromptField<'de>>()?
                        .0
                        .map(|s| format!("prompt\x1f{s}"));
                }
                "input" => {
                    let i = map.next_value::<SeqField<true>>()?.0;
                    slots[5] = (!i.is_empty()).then_some(i);
                }
                _ => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }

        let canonical_prefix = if slots[0].is_none()
            && slots[1].is_none()
            && slots[2].is_none()
            && slots[4].is_none()
            && slots[5].is_none()
        {
            slots[3].take().unwrap_or_default()
        } else {
            let mut out = String::new();
            for seg in slots.into_iter().flatten() {
                if !out.is_empty() {
                    out.push('\x1e');
                }
                out.push_str(&seg);
            }
            out
        };

        Ok(ParsedRequestMeta {
            requested_model,
            wants_stream,
            canonical_prefix,
        })
    }
    ign!(ParsedRequestMeta::default(), bool);
    ign!(ParsedRequestMeta::default(), num);
    ign!(ParsedRequestMeta::default(), str);
    ign!(ParsedRequestMeta::default(), unit);
    ign!(ParsedRequestMeta::default(), seq);
}

/// Compute chained 64-bit BLAKE2b chunk hashes over `text` sliced by Unicode scalar count.
pub fn compute_prefix_chunk_hashes(
    text: &str,
    chunk_chars: usize,
    max_chunks: usize,
) -> Vec<[u8; 8]> {
    let mut out = Vec::new();
    hash_prefix_chunks_into(text, chunk_chars, max_chunks, |d| out.push(d));
    out
}

pub(crate) fn hash_prefix_chunks_into(
    text: &str,
    chunk_chars: usize,
    max_chunks: usize,
    mut emit: impl FnMut([u8; 8]),
) {
    if text.is_empty() || chunk_chars == 0 || max_chunks == 0 {
        return;
    }
    let mut prev: Option<[u8; 8]> = None;
    let mut hash_chunk = |chunk_bytes: &[u8]| {
        let mut h = Blake2b8::new();
        if let Some(p) = prev {
            h.update(p);
        }
        h.update(chunk_bytes);
        let digest: [u8; 8] = h.finalize().into();
        prev = Some(digest);
        emit(digest);
    };

    if text.is_ascii() {
        for chunk in text.as_bytes().chunks(chunk_chars).take(max_chunks) {
            hash_chunk(chunk);
        }
        return;
    }

    let mut chars = text.char_indices().peekable();
    for _ in 0..max_chunks {
        let Some(&(start, _)) = chars.peek() else {
            break;
        };
        let mut end = text.len();
        for _ in 0..chunk_chars {
            match chars.next() {
                Some((idx, ch)) => end = idx + ch.len_utf8(),
                None => break,
            }
        }
        hash_chunk(&text.as_bytes()[start..end]);
    }
}

#[derive(Debug)]
struct PrefixSlot {
    key: [u8; 8],
    replicas: HashMap<Arc<str>, f64>,
    prev: usize,
    next: usize,
}

/// Bounded O(1) LRU + TTL prefix-cache index mapping chained prompt chunks to replicas.
#[derive(Debug)]
pub struct PrefixLocalityIndex {
    ttl_s: f64,
    max_entries: usize,
    slots: Vec<Option<PrefixSlot>>,
    free_slots: Vec<usize>,
    head: usize,
    tail: usize,
    key_to_slot: HashMap<[u8; 8], usize>,
    replica_keys: HashMap<Arc<str>, HashSet<[u8; 8]>>,
}

impl PrefixLocalityIndex {
    pub fn new(ttl_s: f64, max_entries: usize) -> Self {
        Self {
            ttl_s: if ttl_s.is_finite() {
                ttl_s.max(1.0)
            } else {
                1.0
            },
            max_entries: max_entries.max(64),
            slots: Vec::new(),
            free_slots: Vec::new(),
            head: NONE,
            tail: NONE,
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

    fn slot_mut(&mut self, idx: usize) -> &mut PrefixSlot {
        self.slots[idx].as_mut().expect("slot must exist")
    }

    fn detach(&mut self, idx: usize) {
        let (prev, next) = {
            let s = self.slot_mut(idx);
            let p = (s.prev, s.next);
            s.prev = NONE;
            s.next = NONE;
            p
        };
        if prev != NONE {
            self.slot_mut(prev).next = next;
        } else {
            self.head = next;
        }
        if next != NONE {
            self.slot_mut(next).prev = prev;
        } else {
            self.tail = prev;
        }
    }

    fn push_back(&mut self, idx: usize) {
        let old_tail = self.tail;
        if old_tail != NONE {
            self.slot_mut(old_tail).next = idx;
        } else {
            self.head = idx;
        }
        let s = self.slot_mut(idx);
        s.prev = old_tail;
        s.next = NONE;
        self.tail = idx;
    }

    fn move_to_end(&mut self, idx: usize) {
        if self.tail != idx {
            self.detach(idx);
            self.push_back(idx);
        }
    }

    fn remove_slot(&mut self, idx: usize) -> PrefixSlot {
        self.detach(idx);
        let slot = self.slots[idx].take().expect("slot must exist");
        self.key_to_slot.remove(&slot.key);
        self.free_slots.push(idx);
        if self.key_to_slot.is_empty() {
            self.slots.clear();
            self.slots.shrink_to_fit();
            self.free_slots.clear();
            self.free_slots.shrink_to_fit();
            self.key_to_slot.shrink_to_fit();
            self.replica_keys.shrink_to_fit();
        }
        slot
    }

    fn remove_replica_key(&mut self, rid: &str, key: &[u8; 8]) {
        if let Some(keys) = self.replica_keys.get_mut(rid) {
            keys.remove(key);
            if keys.is_empty() {
                self.replica_keys.remove(rid);
            }
        }
    }

    /// Record that `replica_id` has cached/served `chunk_hashes` at timestamp `now`.
    pub fn record_route(&mut self, chunk_hashes: &[[u8; 8]], replica_id: &str, now: f64) {
        if chunk_hashes.is_empty() || replica_id.is_empty() {
            return;
        }
        let rid: Arc<str> = self
            .replica_keys
            .get_key_value(replica_id)
            .map_or_else(|| Arc::from(replica_id), |(k, _)| Arc::clone(k));
        let keys_entry = self.replica_keys.entry(Arc::clone(&rid)).or_default();
        keys_entry.reserve(chunk_hashes.len());
        for &key in chunk_hashes {
            keys_entry.insert(key);
        }
        for &key in chunk_hashes {
            let idx = if let Some(&existing) = self.key_to_slot.get(&key) {
                self.move_to_end(existing);
                existing
            } else {
                let slot = PrefixSlot {
                    key,
                    replicas: HashMap::new(),
                    prev: NONE,
                    next: NONE,
                };
                let new_idx = if let Some(free) = self.free_slots.pop() {
                    self.slots[free] = Some(slot);
                    free
                } else {
                    self.slots.push(Some(slot));
                    self.slots.len() - 1
                };
                self.key_to_slot.insert(key, new_idx);
                self.push_back(new_idx);
                new_idx
            };
            self.slot_mut(idx).replicas.insert(Arc::clone(&rid), now);
        }
        while self.key_to_slot.len() > self.max_entries && self.head != NONE {
            let oldest = self.remove_slot(self.head);
            for rid in oldest.replicas.keys() {
                self.remove_replica_key(rid, &oldest.key);
            }
        }
    }

    /// Zero-allocation prefix-match lookup writing hit fractions directly into `out`.
    pub fn match_fractions_into(
        &mut self,
        chunk_hashes: &[[u8; 8]],
        eligible_ids: &[&str],
        out: &mut [f64],
        now: f64,
    ) {
        debug_assert_eq!(eligible_ids.len(), out.len());
        out.fill(0.0);
        let total = chunk_hashes.len();
        let n = eligible_ids.len();
        if total == 0 || n == 0 {
            return;
        }

        let mut active: SmallVec<[usize; 32]> = (0..n).collect();
        let cutoff = now - self.ttl_s;
        let inv_total = 1.0_f64 / (total as f64);
        let mut expired: SmallVec<[usize; 8]> = SmallVec::new();

        for (chunk_idx, &key) in chunk_hashes.iter().enumerate() {
            if active.is_empty() {
                break;
            }
            let Some(&slot_idx) = self.key_to_slot.get(&key) else {
                break;
            };
            self.move_to_end(slot_idx);
            expired.clear();
            let mut next_len = 0usize;
            if let Some(slot) = self.slots[slot_idx].as_ref() {
                for pos in 0..active.len() {
                    let r_idx = active[pos];
                    if let Some(&touched) = slot.replicas.get(eligible_ids[r_idx]) {
                        if touched < cutoff {
                            expired.push(r_idx);
                        } else {
                            out[r_idx] = ((chunk_idx + 1) as f64) * inv_total;
                            active[next_len] = r_idx;
                            next_len += 1;
                        }
                    }
                }
            }
            active.truncate(next_len);
            if !expired.is_empty() {
                let slot = self.slot_mut(slot_idx);
                for &r_idx in &expired {
                    slot.replicas.remove(eligible_ids[r_idx]);
                }
                for &r_idx in &expired {
                    self.remove_replica_key(eligible_ids[r_idx], &key);
                }
            }
        }
    }

    pub fn match_fractions(
        &mut self,
        chunk_hashes: &[[u8; 8]],
        eligible_replicas: &[String],
        now: f64,
    ) -> HashMap<String, f64> {
        let ids: Vec<&str> = eligible_replicas.iter().map(String::as_str).collect();
        let mut fracs = vec![0.0_f64; ids.len()];
        self.match_fractions_into(chunk_hashes, &ids, &mut fracs, now);
        eligible_replicas
            .iter()
            .zip(fracs)
            .map(|(rid, f)| (rid.clone(), f))
            .collect()
    }

    pub fn invalidate_replica(&mut self, replica_id: &str) -> usize {
        let Some(keys) = self.replica_keys.remove(replica_id) else {
            return 0;
        };
        let mut removed = 0usize;
        for key in keys {
            if let Some(&slot_idx) = self.key_to_slot.get(&key) {
                let empty = self.slots[slot_idx].as_mut().is_some_and(|slot| {
                    removed += usize::from(slot.replicas.remove(replica_id).is_some());
                    slot.replicas.is_empty()
                });
                if empty {
                    let _ = self.remove_slot(slot_idx);
                }
            }
        }
        removed
    }

    pub fn replica_cached_chunks(&self, replica_id: &str) -> usize {
        self.replica_keys.get(replica_id).map_or(0, HashSet::len)
    }

    pub fn tracked_replicas(&self) -> Vec<Arc<str>> {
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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RankedReplica {
    pub replica_id: String,
    pub endpoint_url: String,
    pub score: f64,
    pub prefix_hit_fraction: f64,
    pub effective_load: f64,
    pub kv_pressure: f64,
}

pub(crate) fn median_ttft_ref(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 100.0;
    }
    values.sort_by(f64::total_cmp);
    let n = values.len();
    let med = if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) * 0.5
    };
    100.0_f64.max(med)
}

#[inline]
pub(crate) fn tie_break_hash(seed: i64, replica_id: &str) -> u32 {
    let mut buf = itoa::Buffer::new();
    let mut h = Blake2b4::new();
    h.update(buf.format(seed).as_bytes());
    h.update(b":");
    h.update(replica_id.as_bytes());
    u32::from_be_bytes(h.finalize().into())
}

pub(crate) struct ScoreInput<'a> {
    pub replica_id: &'a str,
    pub p_hit: f64,
    pub running: i64,
    pub waiting: i64,
    pub inflight_router: i64,
    pub capacity_seqs: i64,
    pub kv_util: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub is_preemption_warn: bool,
}

#[inline]
pub(crate) fn score_replica_metrics(
    i: &ScoreInput<'_>,
    ttft_ref: f64,
    w: RouterScoringWeights,
    seed: i64,
) -> (f64, u32, f64, f64, f64) {
    let p_hit = i.p_hit.clamp(0.0, 1.0);
    let inflight = i.running.max(i.inflight_router);
    let load = (((inflight + i.waiting.max(0)) as f64) / (i.capacity_seqs.max(1) as f64)).min(1.5);
    let kv_raw = i.kv_util.map_or(0.0, |v| v.clamp(0.0, 1.0));
    let kv_excess = (kv_raw - w.kv_soft_limit).max(0.0);
    let kv_pen = kv_raw + 2.0 * kv_excess * kv_excess;
    let ttft_norm = i
        .ttft_ms
        .filter(|&v| v > 0.0 && v.is_finite())
        .map_or(0.0, |v| (v / ttft_ref).min(1.0));
    let score = w.weight_prefix_hit * p_hit
        - w.weight_load * load
        - w.weight_kv_pressure * kv_pen
        - w.weight_ttft * ttft_norm
        + if inflight == 0 && i.waiting == 0 {
            w.idle_bonus
        } else {
            0.0
        }
        - if i.is_preemption_warn {
            w.preemption_warn_penalty
        } else {
            0.0
        };
    let rounded = if score.is_finite() {
        let r = (score * 1_000_000.0).round_ties_even() / 1_000_000.0;
        if r == 0.0 {
            0.0
        } else {
            r
        }
    } else {
        score
    };
    (
        rounded,
        tie_break_hash(seed, i.replica_id),
        score,
        load,
        kv_pen,
    )
}

/// Score and rank eligible replicas balancing prefix locality, load, KV pressure, and TTFT.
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
    let mut ttft_vals: SmallVec<[f64; 16]> = candidates
        .iter()
        .filter_map(|c| c.ttft_ms_ewma.filter(|&v| v > 0.0))
        .collect();
    let ttft_ref = median_ttft_ref(&mut ttft_vals);

    let mut ranked: Vec<(f64, u32, RankedReplica)> = candidates
        .iter()
        .map(|c| {
            let p_hit = prefix_hits
                .and_then(|m| m.get(&c.replica_id).copied())
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            let input = ScoreInput {
                replica_id: &c.replica_id,
                p_hit,
                running: c.running_requests,
                waiting: c.waiting_requests,
                inflight_router: c.router_inflight,
                capacity_seqs: c.capacity_seqs,
                kv_util: c.kv_cache_utilization,
                ttft_ms: c.ttft_ms_ewma,
                is_preemption_warn: c.is_preemption_warn,
            };
            let (rounded, tie, score, load, kv_pen) =
                score_replica_metrics(&input, ttft_ref, w, tie_break_seed);
            (
                rounded,
                tie,
                RankedReplica {
                    replica_id: c.replica_id.clone(),
                    endpoint_url: c.endpoint_url.clone(),
                    score,
                    prefix_hit_fraction: p_hit,
                    effective_load: load,
                    kv_pressure: kv_pen,
                },
            )
        })
        .collect();

    ranked.sort_by(|a, b| (-a.0).total_cmp(&(-b.0)).then_with(|| a.1.cmp(&b.1)));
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
        assert!(compute_prefix_chunk_hashes(&prefix, 32, MAX_PREFIX_CHUNKS).len() >= 3);
    }

    #[test]
    fn streaming_request_meta_matches_value_extraction() {
        let payloads = [
            json!({
                "model": "  qwen3-8b ",
                "stream": true,
                "temperature": 0.7,
                "messages": [
                    {"role": "system", "content": "Be terse."},
                    {"role": "user", "content": "Explain Rust."}
                ]
            }),
            json!({
                "messages": [{"role": 0, "content": {"text": "obj"}}, {"role": true, "content": ["a", {"input_text": "b"}]}, 42, "skip-me", {}],
                "tools": [{"type": "function", "x": 1e-5, "y": "café"}],
                "instructions": "follow",
                "system": [{"text": "sys1"}, {"input_text": "sys2"}],
                "prompt": ["hello", "ignored"],
                "input": ["raw", 7, {"role": "developer", "content": "dev"}, {"role": "", "content": "empty-role"}, {"role": "x", "content": ""}]
            }),
            json!({"input": "plain-input", "prompt": "plain-prompt", "stream": "not-a-bool", "model": ""}),
            json!([1, 2, 3]),
            json!(42),
            json!(null),
        ];
        for p in &payloads {
            let bytes = serde_json::to_vec(p).unwrap();
            let streamed = parse_request_meta_streaming(&bytes).unwrap();
            assert_eq!(streamed.canonical_prefix, extract_canonical_prefix(p));
        }
        assert!(parse_request_meta_streaming(b"{bad json").is_err());
        assert_eq!(
            parse_request_meta_streaming(b"").unwrap(),
            ParsedRequestMeta::default()
        );
    }

    #[test]
    fn prefix_locality_lru_ttl_and_invalidation_bound_memory() {
        let mut idx = PrefixLocalityIndex::new(60.0, 64);
        let hashes: Vec<[u8; 8]> = (0u64..80).map(u64::to_be_bytes).collect();
        idx.record_route(&hashes, "r1", 100.0);
        assert_eq!(idx.len(), 64);
        assert_eq!(idx.replica_cached_chunks("r1"), 64);

        let hits_fresh = idx.match_fractions(&hashes[16..20], &["r1".to_string()], 120.0);
        assert!((hits_fresh["r1"] - 1.0).abs() < 1e-12);
        let hits_stale = idx.match_fractions(&hashes[16..20], &["r1".to_string()], 200.0);
        assert_eq!(hits_stale["r1"], 0.0);

        idx.record_route(&hashes[0..10], "r2", 210.0);
        assert_eq!(idx.invalidate_replica("r2"), 10);
        assert_eq!(idx.replica_cached_chunks("r2"), 0);
    }

    #[test]
    fn rank_replicas_prefers_hot_then_spills_under_kv_pressure() {
        let mut hits = HashMap::new();
        hits.insert("r1".to_string(), 0.9);
        hits.insert("r2".to_string(), 0.0);
        let make = |id: &str, ip: &str, run, wait, kv| ReplicaRoutingCandidate {
            replica_id: id.to_string(),
            endpoint_url: format!("http://{ip}:8000"),
            is_preemption_warn: false,
            running_requests: run,
            waiting_requests: wait,
            router_inflight: 0,
            capacity_seqs: 32,
            kv_cache_utilization: Some(kv),
            ttft_ms_ewma: None,
        };
        let r1 = rank_replicas(
            &[
                make("r1", "198.51.100.10", 4, 0, 0.40),
                make("r2", "198.51.100.11", 0, 0, 0.10),
            ],
            Some(&hits),
            None,
            0,
        );
        assert_eq!(r1[0].replica_id, "r1");
        let r2 = rank_replicas(
            &[
                make("r1", "198.51.100.10", 32, 16, 0.98),
                make("r2", "198.51.100.11", 0, 0, 0.10),
            ],
            Some(&hits),
            None,
            0,
        );
        assert_eq!(r2[0].replica_id, "r2");
    }
}
