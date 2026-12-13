// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Lightweight arbitrary-precision signed integer for exact JSON integer parity.

use std::cmp::Ordering;
use std::fmt;

const BASE: u64 = 1_000_000_000;
const BASE_DIGITS: usize = 9;

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct BigInt {
    neg: bool,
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
        let mut mag = value.unsigned_abs();
        if mag == 0 {
            return Self::zero();
        }
        let mut limbs = Vec::new();
        while mag > 0 {
            limbs.push((mag % BASE) as u32);
            mag /= BASE;
        }
        Self {
            neg: value < 0,
            limbs,
        }
    }

    /// Parse a strict JSON integer token (`-?[0-9]+`, no leading `+`, no dot/exponent).
    pub fn parse_json_int(s: &str) -> Option<Self> {
        let (neg, digits) = s.strip_prefix('-').map_or((false, s), |r| (true, r));
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let trimmed = digits.trim_start_matches('0');
        if trimmed.is_empty() {
            return Some(Self::zero());
        }
        let bytes = trimmed.as_bytes();
        let mut limbs = Vec::with_capacity(bytes.len().div_ceil(BASE_DIGITS));
        let mut end = bytes.len();
        while end > 0 {
            let start = end.saturating_sub(BASE_DIGITS);
            let chunk = bytes[start..end]
                .iter()
                .fold(0u32, |a, &b| a * 10 + u32::from(b - b'0'));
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
        let acc = self
            .limbs
            .iter()
            .rev()
            .fold(0u128, |a, &l| a * u128::from(BASE) + u128::from(l));
        if self.neg {
            if acc == (i64::MAX as u128) + 1 {
                Some(i64::MIN)
            } else {
                i64::try_from(acc).ok().map(|v| -v)
            }
        } else {
            i64::try_from(acc).ok()
        }
    }

    /// Convert to finite `f64` using correctly-rounded decimal parsing (`None` on overflow).
    pub fn to_finite_f64(&self) -> Option<f64> {
        if let Some(i) = self.to_i64() {
            return Some(i as f64);
        }
        if self.limbs.len() > 36 {
            return None;
        }
        self.to_string()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
    }

    pub fn to_json_number(&self) -> serde_json::Number {
        if let Some(i) = self.to_i64() {
            return serde_json::Number::from(i);
        }
        serde_json::from_str(&self.to_string())
            .expect("BigInt decimal string is a valid JSON number")
    }

    pub fn add(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.clone();
        }
        if other.is_zero() {
            return self.clone();
        }
        if self.neg == other.neg {
            return Self {
                neg: self.neg,
                limbs: add_mag(&self.limbs, &other.limbs),
            };
        }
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

    pub fn sub(&self, other: &Self) -> Self {
        if other.is_zero() {
            return self.clone();
        }
        self.add(&Self {
            neg: !other.neg,
            limbs: other.limbs.clone(),
        })
    }
}

fn cmp_mag(a: &[u32], b: &[u32]) -> Ordering {
    a.len()
        .cmp(&b.len())
        .then_with(|| a.iter().rev().cmp(b.iter().rev()))
}

fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n + 1);
    let mut carry = 0u64;
    for i in 0..n {
        let sum = u64::from(*a.get(i).unwrap_or(&0)) + u64::from(*b.get(i).unwrap_or(&0)) + carry;
        carry = u64::from(sum >= BASE);
        out.push((sum - carry * BASE) as u32);
    }
    if carry > 0 {
        out.push(carry as u32);
    }
    out
}

fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = 0i64;
    for (i, &ai) in a.iter().enumerate() {
        let diff = i64::from(ai) - i64::from(*b.get(i).unwrap_or(&0)) - borrow;
        borrow = i64::from(diff < 0);
        out.push((diff + borrow * BASE as i64) as u32);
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
        assert_eq!(
            BigInt::parse_json_int("-9223372036854775808")
                .unwrap()
                .to_i64(),
            Some(i64::MIN)
        );
        assert!(BigInt::parse_json_int("1.0").is_none());
        assert!(BigInt::parse_json_int("+5").is_none());
        assert_eq!(BigInt::parse_json_int("-0").unwrap(), BigInt::zero());
    }
}
