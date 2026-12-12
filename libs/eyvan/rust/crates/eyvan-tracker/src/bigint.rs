// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Lightweight arbitrary-precision signed integer for exact JSON integer parity.
//!
//! Python tracking records allow unbounded integers in table cells, episode
//! lengths/seeds/versions, and completion token counts (e.g. `10**400`). This
//! module preserves exact comparisons, sums, differences, and JSON rendering
//! without pulling in a heavy bignum dependency.

use std::cmp::Ordering;
use std::fmt;

const BASE: u64 = 1_000_000_000;
const BASE_DIGITS: usize = 9;

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct BigInt {
    neg: bool,
    /// Little-endian base-10^9 limbs; empty iff value is zero.
    limbs: Vec<u32>,
}

impl BigInt {
    pub fn zero() -> Self {
        Self {
            neg: false,
            limbs: Vec::new(),
        }
    }

    pub fn from_i64(value: i64) -> Self {
        if value == 0 {
            return Self::zero();
        }
        let neg = value < 0;
        let mag = value.unsigned_abs();
        Self::from_u64_with_sign(neg, mag)
    }

    pub fn from_u64(value: u64) -> Self {
        Self::from_u64_with_sign(false, value)
    }

    fn from_u64_with_sign(neg: bool, mut mag: u64) -> Self {
        if mag == 0 {
            return Self::zero();
        }
        let mut limbs = Vec::new();
        while mag > 0 {
            limbs.push((mag % BASE) as u32);
            mag /= BASE;
        }
        Self { neg, limbs }
    }

    /// Parse a strict JSON integer token (`-?[0-9]+`, no leading `+`, no dot/exponent).
    pub fn parse_json_int(s: &str) -> Option<Self> {
        if s.is_empty() {
            return None;
        }
        let (neg, digits) = if let Some(rest) = s.strip_prefix('-') {
            (true, rest)
        } else {
            (false, s)
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let trimmed = digits.trim_start_matches('0');
        if trimmed.is_empty() {
            return Some(Self::zero());
        }
        let mut limbs = Vec::with_capacity(trimmed.len().div_ceil(BASE_DIGITS));
        let bytes = trimmed.as_bytes();
        let mut end = bytes.len();
        while end > 0 {
            let start = end.saturating_sub(BASE_DIGITS);
            let mut chunk: u32 = 0;
            for &b in &bytes[start..end] {
                chunk = chunk * 10 + u32::from(b - b'0');
            }
            limbs.push(chunk);
            end = start;
        }
        Some(Self { neg, limbs })
    }

    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    pub fn is_negative(&self) -> bool {
        self.neg && !self.limbs.is_empty()
    }

    pub fn to_i64(&self) -> Option<i64> {
        if self.limbs.is_empty() {
            return Some(0);
        }
        if self.limbs.len() > 3 {
            return None;
        }
        let mut acc: u128 = 0;
        for &limb in self.limbs.iter().rev() {
            acc = acc * u128::from(BASE) + u128::from(limb);
        }
        if self.neg {
            if acc == (i64::MAX as u128) + 1 {
                Some(i64::MIN)
            } else if acc <= i64::MAX as u128 {
                Some(-(acc as i64))
            } else {
                None
            }
        } else if acc <= i64::MAX as u128 {
            Some(acc as i64)
        } else {
            None
        }
    }

    /// Convert to a finite `f64` using correctly-rounded decimal parsing.
    /// Returns `None` if the magnitude overflows `f64::MAX` (matching Python `OverflowError`).
    pub fn to_finite_f64(&self) -> Option<f64> {
        if self.is_zero() {
            return Some(0.0);
        }
        if let Some(i) = self.to_i64() {
            return Some(i as f64);
        }
        // Any value >= 10^310 definitely overflows f64::MAX (~1.79769e308).
        if self.limbs.len() > 36 {
            return None;
        }
        let s = self.to_string();
        let val = s.parse::<f64>().ok()?;
        if val.is_finite() {
            Some(val)
        } else {
            None
        }
    }

    pub fn to_json_number(&self) -> serde_json::Number {
        if let Some(i) = self.to_i64() {
            return serde_json::Number::from(i);
        }
        serde_json::from_str::<serde_json::Number>(&self.to_string())
            .expect("BigInt decimal string is always a valid JSON number")
    }

    pub fn add(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.clone();
        }
        if other.is_zero() {
            return self.clone();
        }
        if self.neg == other.neg {
            Self {
                neg: self.neg,
                limbs: add_mag(&self.limbs, &other.limbs),
            }
        } else {
            match cmp_mag(&self.limbs, &other.limbs) {
                Ordering::Equal => Self::zero(),
                Ordering::Greater => Self {
                    neg: self.neg,
                    limbs: sub_mag(&self.limbs, &other.limbs),
                },
                Ordering::Less => Self {
                    neg: other.neg,
                    limbs: sub_mag(&other.limbs, &self.limbs),
                },
            }
        }
    }

    pub fn sub(&self, other: &Self) -> Self {
        if other.is_zero() {
            return self.clone();
        }
        let negated = Self {
            neg: !other.neg,
            limbs: other.limbs.clone(),
        };
        self.add(&negated)
    }
}

fn cmp_mag(a: &[u32], b: &[u32]) -> Ordering {
    match a.len().cmp(&b.len()) {
        Ordering::Equal => {
            for (x, y) in a.iter().rev().zip(b.iter().rev()) {
                match x.cmp(y) {
                    Ordering::Equal => continue,
                    ord => return ord,
                }
            }
            Ordering::Equal
        }
        ord => ord,
    }
}

fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let max_len = a.len().max(b.len());
    let mut out = Vec::with_capacity(max_len + 1);
    let mut carry: u64 = 0;
    for i in 0..max_len {
        let sum = u64::from(*a.get(i).unwrap_or(&0)) + u64::from(*b.get(i).unwrap_or(&0)) + carry;
        if sum >= BASE {
            out.push((sum - BASE) as u32);
            carry = 1;
        } else {
            out.push(sum as u32);
            carry = 0;
        }
    }
    if carry > 0 {
        out.push(carry as u32);
    }
    out
}

/// Assumes `a >= b`.
fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow: i64 = 0;
    for (i, &ai) in a.iter().enumerate() {
        let mut diff = i64::from(ai) - i64::from(*b.get(i).unwrap_or(&0)) - borrow;
        if diff < 0 {
            diff += BASE as i64;
            borrow = 1;
        } else {
            borrow = 0;
        }
        out.push(diff as u32);
    }
    while out.last() == Some(&0) {
        out.pop();
    }
    out
}

impl Ord for BigInt {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.is_negative(), other.is_negative()) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => cmp_mag(&self.limbs, &other.limbs),
            (true, true) => cmp_mag(&other.limbs, &self.limbs),
        }
    }
}

impl PartialOrd for BigInt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.limbs.is_empty() {
            return f.write_str("0");
        }
        if self.neg {
            f.write_str("-")?;
        }
        let mut iter = self.limbs.iter().rev();
        if let Some(first) = iter.next() {
            write!(f, "{first}")?;
        }
        for limb in iter {
            write!(f, "{limb:09}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bigint_roundtrip_and_arithmetic() {
        let big = BigInt::parse_json_int(&format!("1{}", "0".repeat(400))).unwrap();
        let neg_big = BigInt::parse_json_int(&format!("-1{}", "0".repeat(400))).unwrap();
        assert_eq!(big.to_string(), format!("1{}", "0".repeat(400)));
        assert_eq!(neg_big.to_string(), format!("-1{}", "0".repeat(400)));
        assert_eq!(big.add(&neg_big), BigInt::zero());
        assert_eq!(big.sub(&BigInt::zero()), big);
        assert_eq!(BigInt::zero().sub(&big), neg_big);
        assert!(neg_big < BigInt::zero());
        assert!(BigInt::zero() < big);
        assert_eq!(big.to_finite_f64(), None);
        assert_eq!(big.to_json_number().as_str(), big.to_string());

        let a = BigInt::from_i64(i64::MIN);
        assert_eq!(a.to_i64(), Some(i64::MIN));
        assert_eq!(a.to_string(), i64::MIN.to_string());
        assert_eq!(BigInt::parse_json_int("1.5"), None);
        assert_eq!(BigInt::parse_json_int("1e5"), None);
        assert_eq!(BigInt::parse_json_int("-0"), Some(BigInt::zero()));
    }
}
